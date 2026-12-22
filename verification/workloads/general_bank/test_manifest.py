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
    materialize_dataset,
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
