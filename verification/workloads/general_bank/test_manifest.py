# SPDX-License-Identifier: Apache-2.0
"""Integrity, zero-binary-bloat, CPU recipe, and GPU execution tests for General Bank."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import duckdb
import pytest

BANK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BANK_DIR.parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import one_select  # noqa: E402
from verification.workloads.general_bank.recipes import (  # noqa: E402
    SYNTHETIC_RECIPES,
    list_recipes,
    materialize_dataset,
    resolve_recipe,
)
from verification.workloads.general_bank.run import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SCHEMA_PATH,
    load_and_validate_manifest,
    run_general_bank,
)

FORBIDDEN_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".duckdb",
        ".db",
        ".tzdb",
        ".tzdl",
        ".parquet",
        ".vortex",
        ".gz",
        ".zst",
        ".lz4",
        ".tar",
        ".zip",
        ".bin",
        ".arrow",
        ".so",
        ".dylib",
        ".dll",
        ".pyc",
        ".wal",
    }
)


def test_manifest_schema_integrity_and_sql_files() -> None:
    """Validate manifest.jsonl against schema.json, unique IDs, LF-only single-SELECT SQL."""
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False

    entries = load_and_validate_manifest(DEFAULT_MANIFEST_PATH, DEFAULT_SCHEMA_PATH, BANK_DIR)
    assert len(entries) >= 12, f"Expected at least 12 seed entries, got {len(entries)}"

    # Ensure r000_seed covers all 8 synthetic adversarial recipes.
    seed_entries = [e for e in entries if e["round_id"] == "r000_seed"]
    covered_recipes = {e["dataset_recipe"] for e in seed_entries}
    missing_recipes = set(SYNTHETIC_RECIPES.keys()) - covered_recipes
    assert not missing_recipes, f"r000_seed missing synthetic recipes: {sorted(missing_recipes)}"

    # Verify every synthetic manifest entry resolves cleanly against core or round recipes.
    for entry in entries:
        if entry["tier"] == "synthetic":
            rid = str(entry["round_id"])
            rec = str(entry["dataset_recipe"])
            available = list_recipes(bank_dir=BANK_DIR, round_id=rid)
            assert rec in available, f"Entry {entry['id']} recipe {rec!r} unresolved for {rid!r}"
            resolved = resolve_recipe(rec, bank_dir=BANK_DIR, round_id=rid)
            assert resolved.name == rec

    # Verify every SQL file is pure LF, non-empty, and parses as a single SELECT/WITH query.
    parser_con = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        for entry in entries:
            sql_file = BANK_DIR / str(entry["sql_path"])
            raw = sql_file.read_bytes()
            assert b"\r" not in raw, f"CR byte found in {sql_file}"
            sql_text = raw.decode("utf-8").strip()
            assert sql_text, f"Empty SQL file: {sql_file}"
            one_select(parser_con, sql_text)
    finally:
        parser_con.close()


def test_zero_binary_files_in_general_bank() -> None:
    """Enforce zero binary bloat inside verification/workloads/general_bank/."""
    for path in BANK_DIR.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        assert path.suffix.lower() not in FORBIDDEN_BINARY_SUFFIXES, (
            f"Forbidden binary file checked into general_bank: {path}"
        )
        raw = path.read_bytes()
        assert b"\x00" not in raw, f"NUL byte detected in non-binary general_bank file: {path}"
        assert b"\r" not in raw, f"CR byte detected in general_bank file: {path}"
        assert len(raw) <= 512 * 1024, f"File exceeds 512 KiB text limit: {path} ({len(raw)} bytes)"


def test_r000_seed_synthetic_recipes_cpu_oracle_determinism(tmp_path: Path) -> None:
    """Verify every r000_seed recipe materializes cleanly and produces non-empty CPU oracle results."""
    entries = load_and_validate_manifest(DEFAULT_MANIFEST_PATH, DEFAULT_SCHEMA_PATH, BANK_DIR)
    seed_entries = [e for e in entries if e["round_id"] == "r000_seed"]
    built = {}
    for entry in seed_entries:
        recipe = str(entry["dataset_recipe"])
        if recipe not in built:
            built[recipe] = materialize_dataset(
                "synthetic", recipe, tmp_path / recipe, device="cpu"
            )
        ds = built[recipe]
        sql = (BANK_DIR / str(entry["sql_path"])).read_text(encoding="utf-8").strip()
        con = duckdb.connect(str(ds.oracle_db), read_only=True, config={"threads": "2"})
        try:
            rows = con.execute(sql).fetchall()
            assert len(rows) > 0, f"Seed query {entry['id']} returned 0 rows on CPU oracle"
        finally:
            con.close()


def test_declarative_round_sql_and_py_recipes_self_test(tmp_path: Path) -> None:
    """Self-test per-round declarative .sql & .py recipe discovery, schema validation, and determinism."""
    bank = tmp_path / "bank"
    round_dir = bank / "rounds" / "r999_self_test"
    recipes_dir = round_dir / "recipes"
    recipes_dir.mkdir(parents=True)

    # 1. Pure-text deterministic declarative SQL recipe.
    (recipes_dir / "synth_decl_sql.sql").write_text(
        "CREATE TABLE items AS\n"
        "SELECT i::BIGINT AS id, (i % 7)::INTEGER AS grp, (i * 1.5)::DOUBLE AS val\n"
        "FROM range(0, 128) t(i);\n",
        encoding="utf-8",
    )

    # 2. Per-round Python recipes.py exporting RECIPES dict.
    (round_dir / "recipes.py").write_text(
        "from pathlib import Path\n"
        "import duckdb\n"
        "from verification.workloads.general_bank.recipes import MaterializedDataset\n"
        "\n"
        "def _build_py_recipe(work_dir: Path, _device: str) -> MaterializedDataset:\n"
        "    db = work_dir / 'synth_decl_py.duckdb'\n"
        "    con = duckdb.connect(str(db), config={'threads': '2'})\n"
        "    try:\n"
        "        con.execute('CREATE TABLE py_t AS SELECT i::BIGINT AS x FROM range(0, 64) t(i)')\n"
        "        con.execute('CHECKPOINT')\n"
        "    finally:\n"
        "        con.close()\n"
        "    return MaterializedDataset('synthetic', 'synth_decl_py', db, db)\n"
        "\n"
        "RECIPES = {'synth_decl_py': _build_py_recipe}\n",
        encoding="utf-8",
    )

    # 3. Graduated query files + manifest.jsonl referencing both per-round recipes.
    (round_dir / "q01_sql_recipe.sql").write_text(
        "SELECT grp, COUNT(*) AS cnt, SUM(val) AS s FROM items GROUP BY grp ORDER BY grp\n",
        encoding="utf-8",
    )
    (round_dir / "q02_py_recipe.sql").write_text(
        "SELECT COUNT(*) AS cnt, SUM(x) AS s FROM py_t\n",
        encoding="utf-8",
    )
    manifest_entries = [
        {
            "id": "r999_sql_01",
            "round_id": "r999_self_test",
            "tier": "synthetic",
            "dataset_recipe": "synth_decl_sql",
            "family": "agg_grouped",
            "sql_path": "rounds/r999_self_test/q01_sql_recipe.sql",
            "oracle": "duckdb_cpu",
            "compare_mode": "exact",
            "must_execute_on_gpu": True,
            "tags": ["declarative_sql"],
            "promoted_at": "2026-12-23",
        },
        {
            "id": "r999_py_02",
            "round_id": "r999_self_test",
            "tier": "synthetic",
            "dataset_recipe": "synth_decl_py",
            "family": "agg_ungrouped",
            "sql_path": "rounds/r999_self_test/q02_py_recipe.sql",
            "oracle": "duckdb_cpu",
            "compare_mode": "exact",
            "must_execute_on_gpu": True,
            "tags": ["round_py"],
            "promoted_at": "2026-12-23",
        },
    ]
    manifest_path = bank / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(e) for e in manifest_entries) + "\n",
        encoding="utf-8",
    )

    loaded = load_and_validate_manifest(manifest_path, DEFAULT_SCHEMA_PATH, bank)
    assert len(loaded) == 2

    discovered = list_recipes(bank_dir=bank, round_id="r999_self_test")
    assert "synth_decl_sql" in discovered
    assert discovered["synth_decl_sql"].source_kind == "round_sql"
    assert "synth_decl_py" in discovered
    assert discovered["synth_decl_py"].source_kind == "round_py"
    assert "zipf_join_skew" in discovered

    # Determinism: two independent materializations yield identical query results.
    ds1 = materialize_dataset(
        "synthetic", "synth_decl_sql", tmp_path / "run1", bank_dir=bank, round_id="r999_self_test"
    )
    ds2 = materialize_dataset(
        "synthetic", "synth_decl_sql", tmp_path / "run2", bank_dir=bank, round_id="r999_self_test"
    )
    q1 = (round_dir / "q01_sql_recipe.sql").read_text(encoding="utf-8")
    con1 = duckdb.connect(str(ds1.oracle_db), read_only=True, config={"threads": "2"})
    con2 = duckdb.connect(str(ds2.oracle_db), read_only=True, config={"threads": "2"})
    try:
        rows1 = con1.execute(q1).fetchall()
        rows2 = con2.execute(q1).fetchall()
        assert rows1 == rows2
        assert len(rows1) == 7
    finally:
        con1.close()
        con2.close()

    ds_py = materialize_dataset(
        "synthetic", "synth_decl_py", tmp_path / "run_py", bank_dir=bank, round_id="r999_self_test"
    )
    con_py = duckdb.connect(str(ds_py.oracle_db), read_only=True, config={"threads": "2"})
    try:
        assert con_py.execute((round_dir / "q02_py_recipe.sql").read_text(encoding="utf-8")).fetchall() == [
            (64, 2016)
        ]
    finally:
        con_py.close()

    # Negative check: unresolved recipe fails schema/manifest validation cleanly.
    bad_manifest = bank / "bad_manifest.jsonl"
    bad_entry = dict(manifest_entries[0], id="r999_bad_03", dataset_recipe="nonexistent_recipe")
    bad_manifest.write_text(json.dumps(bad_entry) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown synthetic dataset_recipe"):
        load_and_validate_manifest(bad_manifest, DEFAULT_SCHEMA_PATH, bank)


@pytest.mark.parametrize("disable_spec", [False, True])
def test_r000_seed_synthetic_bank_gpu_parity(disable_spec: bool) -> None:
    """Run all 12 r000_seed synthetic queries on TenzzaDB GPU vs DuckDB CPU oracle."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU device required to execute general_bank GPU parity gate")

    results = run_general_bank(
        device=device,
        tier="synthetic",
        round_id="r000_seed",
        disable_specializations=disable_spec,
    )
    assert len(results) == 12
    failures = [r for r in results if r.status != "PASS"]
    assert not failures, f"General bank GPU failures (disable_spec={disable_spec}): {failures}"
