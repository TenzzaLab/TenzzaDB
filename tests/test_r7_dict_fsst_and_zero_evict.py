# SPDX-License-Identifier: Apache-2.0
"""Regression tests for:
1. Unified first-class O(|dict|) TENZZA_VNATIVE_SEG_DICT_FSST support across regex ops
   (REGEXP_MATCHES, REGEXP_EXTRACT, REGEXP_REPLACE), string transforms & fused chains
   (LEFT, RIGHT, LOWER, UPPER, TRIM, SUBSTRING), LIKE/ILIKE predicates, INNER/LEFT/SEMI/ANTI
   joins, multi-segment high-NDV COUNT(DISTINCT), and LOWER(wide_col) GROUP BY (both headroom-
   aware A3 pre-agg and O(C log C) geometric chunked merge).
2. General-path (TENZZA_DISABLE_SPECIALIZATIONS=1) zero-eviction architecture: Tier-1.5
   detachable soft-cache reclaim, bounded COL_FIXED_COMP promotion + general CompressedReader
   in bytecode VM, deferred IndexedStoreRef key materialization on high-NDV (int, wide_varchar)
   GROUP BY ... ORDER BY ... LIMIT K (no FatalException), compile == enqueue == reuse == 0,
   and eviction_count == 0.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="R7 DICT_FSST and zero-eviction suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]}\nexpected={expected[:10]}"
    )
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for ci, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(ev):
                    assert math.isnan(av), f"{ctx}: row {idx} col {ci}: {av!r} != NaN"
                else:
                    assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                        f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                    )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _create_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    schemas: list[tuple[str, str]] = []
    try:
        for tbl in tables:
            cols = ref.execute(f"DESCRIBE {tbl}").fetchall()
            col_defs = ", ".join(
                f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
            )
            schemas.append((tbl, col_defs))
    finally:
        ref.close()

    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        for tbl, col_defs in schemas:
            sh.execute(f"CREATE TABLE {tbl} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_companion_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 16384
) -> Path:
    _create_shell_db(shell_db, ref_db, [table_name])
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


def _build_dict_fsst_dataset(db_path: Path, n_rows: int = 196_608) -> None:
    """Create a multi-RG dataset with wide repetitive VARCHAR columns that compact to
    DICT_FSST on GPU (including NULLs, empty strings, surrounding whitespace, mixed case,
    and UTF-8 characters), plus COL_FIXED_COMP columns (RLE, FOR+BitPacking) and a join
    dimension table."""
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE catalog_logs AS
            SELECT
                i::BIGINT AS row_id,
                ((i // 16) * 10000000007 + 13)::BIGINT AS rle_i64,
                (TIMESTAMP '2024-03-01 00:00:00' + INTERVAL (i * 11) SECOND)::TIMESTAMP AS event_ts,
                (i % 64)::INTEGER AS region_key,
                (i % 2048)::INTEGER AS grp_mid,
                CASE WHEN i % 29 = 0 THEN NULL ELSE ((i * 7) % 1000)::INTEGER END AS opt_score,
                CASE
                    WHEN i % 83 = 0 THEN NULL
                    WHEN i % 41 = 0 THEN ''
                    WHEN i % 31 = 0 THEN
                        '  https://portal' || (i % 16)::VARCHAR || '.example.org/Utf8-Caf\u00e9-'
                        || (i % 8000)::VARCHAR || '/items/' || repeat('alpha_segment_', 9) || '  '
                    WHEN i % 17 = 0 THEN
                        'https://NeedleHost' || (i % 12)::VARCHAR || '.example.net/catalog/prod-'
                        || (i % 14000)::VARCHAR || '/' || repeat('beta_token_', 10)
                    ELSE
                        'https://cdn' || (i % 24)::VARCHAR || '.example.com/articles/view-'
                        || (i % 22000)::VARCHAR || '/' || repeat('shared_payload_', 9)
                END AS wide_path,
                CASE
                    WHEN i % 79 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN ''
                    ELSE
                        'https://ref' || (i % 20)::VARCHAR || '.example.io/search/q='
                        || (i % 18000)::VARCHAR || '&p=' || repeat('query_chunk_', 9)
                END AS wide_src
            FROM range({n_rows}) t(i);

            CREATE TABLE dim_paths AS
            SELECT DISTINCT wide_path, (length(wide_path) % 19)::INTEGER AS path_rank
            FROM catalog_logs
            WHERE wide_path IS NOT NULL AND (row_id % 17 = 0)
            ORDER BY wide_path
            LIMIT 320;

            CHECKPOINT;
            """
        )
    finally:
        con.close()


def _copy_dim_to_shell(shell_db: Path, ref_db: Path) -> None:
    con = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        con.execute(f"ATTACH '{ref_db}' AS src (READ_ONLY)")
        con.execute("CREATE TABLE dim_paths AS SELECT * FROM src.dim_paths")
        con.execute("DETACH src")
        con.execute("CHECKPOINT")
    finally:
        con.close()


@pytest.fixture(scope="module")
def dict_fsst_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("r7_dict_fsst")
    ref_db = base / "ref.duckdb"
    shell_db = base / "shell.duckdb"
    _build_dict_fsst_dataset(ref_db)
    _export_companion_tzdb(ref_db, shell_db, "catalog_logs", _GPU_DEVICE, rg_size=16384)
    _copy_dim_to_shell(shell_db, ref_db)
    return ref_db, shell_db


def _run_cpu_queries(ref_db: Path, queries: dict[str, str]) -> dict[str, list[tuple[Any, ...]]]:
    cpu = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        return {name: cpu.execute(sql).fetchall() for name, sql in queries.items()}
    finally:
        cpu.close()


def _assert_gpu_parity(
    ref_db: Path,
    shell_db: Path,
    queries: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool = False,
) -> None:
    expected = _run_cpu_queries(ref_db, queries)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", require_native=True, device=_GPU_DEVICE, cpu_threads=2)
    try:
        ev_before = int(tenzza.storage_stats(con).get("eviction_count", 0))
        for name, sql in queries.items():
            actual = con.execute(sql).fetchall()
            _assert_rows_equal(actual, expected[name], f"{name} (disable_spec={disable_spec})")
        st = tenzza.storage_stats(con)
        ev_delta = int(st.get("eviction_count", 0)) - ev_before
        assert ev_delta == 0, (
            f"Expected 0 evictions (disable_spec={disable_spec}), got delta={ev_delta} ({st})"
        )
    finally:
        con.close()


@pytest.mark.parametrize("disable_spec", [False, True])
def test_dict_fsst_regex_and_predicate_parity(
    dict_fsst_fixture: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    ref_db, shell_db = dict_fsst_fixture
    queries = {
        "regexp_matches_cs": """
            SELECT COUNT(*), COUNT(wide_path), SUM(region_key)
            FROM catalog_logs
            WHERE regexp_matches(wide_path, 'NeedleHost[0-9]+\\.example\\.net/catalog/prod-[0-9]+')
        """,
        "regexp_matches_ci": """
            SELECT COUNT(*), SUM(region_key)
            FROM catalog_logs
            WHERE regexp_matches(wide_path, '(?i)needlehost(1|3|5)\\.example')
        """,
        "regexp_extract_group1": """
            SELECT
                regexp_extract(wide_path, 'https://([A-Za-z0-9]+)\\.example', 1) AS host_tok,
                COUNT(*) AS cnt
            FROM catalog_logs
            GROUP BY 1
            ORDER BY cnt DESC, host_tok ASC NULLS LAST
            LIMIT 20
        """,
        "regexp_replace_global": """
            SELECT
                LEFT(regexp_replace(wide_path, 'example\\.(com|net|org)', 'tenzza.\\1', 'g'), 48) AS rewritten,
                COUNT(*) AS cnt
            FROM catalog_logs
            WHERE region_key < 8
            GROUP BY 1
            ORDER BY cnt DESC, rewritten ASC NULLS LAST
            LIMIT 20
        """,
        "like_and_not_like": """
            SELECT
                COUNT(*) FILTER (WHERE wide_path LIKE '%NeedleHost%'),
                COUNT(*) FILTER (WHERE wide_path NOT LIKE '%NeedleHost%'),
                COUNT(*) FILTER (WHERE wide_path ILIKE '%utf8-caf\u00e9%'),
                COUNT(*) FILTER (WHERE contains(wide_src, 'query_chunk_'))
            FROM catalog_logs
        """,
    }
    _assert_gpu_parity(ref_db, shell_db, queries, monkeypatch, disable_spec=disable_spec)


@pytest.mark.parametrize("disable_spec", [False, True])
def test_dict_fsst_transforms_and_fused_chains_parity(
    dict_fsst_fixture: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    ref_db, shell_db = dict_fsst_fixture
    queries = {
        "left_right_substr_trim": """
            SELECT
                LEFT(TRIM(wide_path), 24) AS p_left,
                RIGHT(TRIM(wide_path), 14) AS p_right,
                SUBSTRING(TRIM(wide_path), 9, 12) AS p_mid,
                COUNT(*) AS cnt
            FROM catalog_logs
            WHERE region_key < 12
            GROUP BY 1, 2, 3
            ORDER BY cnt DESC, p_left ASC NULLS LAST, p_right ASC NULLS LAST
            LIMIT 25
        """,
        "fused_lower_trim_group_by": """
            SELECT
                LOWER(TRIM(wide_path)) AS norm_path,
                COUNT(*) AS cnt,
                SUM(region_key) AS s_reg
            FROM catalog_logs
            GROUP BY 1
            ORDER BY cnt DESC, norm_path ASC NULLS LAST
            LIMIT 20
        """,
        "fused_upper_left_length": """
            SELECT
                region_key,
                COUNT(*) FILTER (WHERE LENGTH(LOWER(TRIM(wide_path))) > 120) AS long_cnt,
                MIN(UPPER(LEFT(TRIM(wide_src), 16))) AS min_src_prefix,
                MAX(UPPER(RIGHT(wide_src, 12))) AS max_src_suffix
            FROM catalog_logs
            GROUP BY region_key
            ORDER BY region_key
        """,
    }
    _assert_gpu_parity(ref_db, shell_db, queries, monkeypatch, disable_spec=disable_spec)


@pytest.mark.parametrize("disable_spec", [False, True])
def test_dict_fsst_join_probe_parity(
    dict_fsst_fixture: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    ref_db, shell_db = dict_fsst_fixture
    queries = {
        "inner_join_dict_fsst": """
            SELECT d.path_rank, COUNT(*) AS cnt, SUM(l.region_key) AS sum_reg
            FROM catalog_logs l
            INNER JOIN dim_paths d ON l.wide_path = d.wide_path
            GROUP BY d.path_rank
            ORDER BY d.path_rank
        """,
        "left_join_dict_fsst": """
            SELECT
                CASE WHEN d.path_rank IS NULL THEN -1 ELSE d.path_rank END AS rk,
                COUNT(*) AS cnt,
                COUNT(l.wide_path) AS non_null_paths
            FROM catalog_logs l
            LEFT JOIN dim_paths d ON l.wide_path = d.wide_path
            GROUP BY 1
            ORDER BY 1
        """,
        "semi_join_dict_fsst": """
            SELECT region_key, COUNT(*) AS cnt
            FROM catalog_logs l
            WHERE EXISTS (
                SELECT 1 FROM dim_paths d WHERE d.wide_path = l.wide_path
            )
            GROUP BY region_key
            ORDER BY region_key
        """,
        "anti_join_dict_fsst": """
            SELECT
                COUNT(*) AS total_unmatched,
                COUNT(wide_path) AS non_null_unmatched,
                SUM(region_key) AS sum_reg
            FROM catalog_logs l
            WHERE NOT EXISTS (
                SELECT 1 FROM dim_paths d WHERE d.wide_path = l.wide_path
            )
        """,
    }
    _assert_gpu_parity(ref_db, shell_db, queries, monkeypatch, disable_spec=disable_spec)


@pytest.mark.parametrize("disable_spec", [False, True])
def test_dict_fsst_count_distinct_parity(
    dict_fsst_fixture: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    ref_db, shell_db = dict_fsst_fixture
    queries = {
        "ungrouped_distinct": """
            SELECT
                COUNT(DISTINCT wide_path) AS d_path,
                COUNT(DISTINCT wide_src) AS d_src,
                COUNT(*) AS n_rows
            FROM catalog_logs
        """,
        "low_g_grouped_distinct": """
            SELECT
                region_key,
                COUNT(DISTINCT wide_path) AS d_path,
                COUNT(DISTINCT wide_src) AS d_src
            FROM catalog_logs
            GROUP BY region_key
            ORDER BY region_key
        """,
        "high_g_grouped_distinct": """
            SELECT
                grp_mid,
                COUNT(DISTINCT wide_path) AS d_path,
                COUNT(*) AS cnt
            FROM catalog_logs
            GROUP BY grp_mid
            ORDER BY d_path DESC, grp_mid ASC
            LIMIT 25
        """,
        "filtered_and_empty_distinct": """
            SELECT
                COUNT(DISTINCT wide_path) FILTER (WHERE region_key < 10) AS d_filt,
                COUNT(DISTINCT wide_path) FILTER (WHERE region_key < 0) AS d_empty
            FROM catalog_logs
        """,
    }
    _assert_gpu_parity(ref_db, shell_db, queries, monkeypatch, disable_spec=disable_spec)


_SUBPROC_DISABLE_SPEC_SCRIPT = r"""
import ctypes as ct
import json
import os
from pathlib import Path
import sys

project_root = Path(sys.argv[1])
shell_db = Path(sys.argv[2])
device = sys.argv[3]
queries = json.loads(sys.argv[4])

for p in (str(project_root), str(project_root / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza

class _JitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]

def _find_engine_so(root: Path) -> Path:
    for cand in (
        root / "build" / "engine" / "libtenzza_engine.so",
        root / "engine" / "build" / "libtenzza_engine.so",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("libtenzza_engine.so not found")

con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", require_native=True, device=device, cpu_threads=2)
try:
    results = {}
    for name, sql in queries.items():
        rows = con.execute(sql).fetchall()
        results[name] = [[(str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v) for v in r] for r in rows]
    sstats = tenzza.storage_stats(con)
finally:
    con.close()

lib = ct.CDLL(str(_find_engine_so(project_root)))
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
jst = _JitStats()
rc = lib.tenzza_expr_jit_stats(ct.byref(jst))
assert rc == 0, f"tenzza_expr_jit_stats failed: {rc}"

payload = {
    "results": results,
    "storage_stats": sstats,
    "jit_stats": {
        "compile_succeeded": int(jst.compile_succeeded),
        "compile_failed": int(jst.compile_failed),
        "async_enqueued": int(jst.async_enqueued),
        "cache_hits": int(jst.cache_hits),
        "resident_modules": int(jst.resident_modules),
    },
}
print(json.dumps(payload))
"""


def test_disable_specializations_zero_evict_zero_jit_and_no_fatal(
    dict_fsst_fixture: tuple[Path, Path],
) -> None:
    """Verify under TENZZA_DISABLE_SPECIALIZATIONS=1 + bounded VRAM budget:
    - compile == 0 && enqueue == 0 && reuse == 0
    - eviction_count == 0
    - General bytecode VM reads COL_FIXED_COMP directly (including mixed VARCHAR+FIXED_COMP
      and VARCHAR-output CASE expressions) without permanent store bloat.
    - High-NDV (int, wide_varchar) GROUP BY ... ORDER BY c DESC LIMIT 10 executes cleanly
      with deferred IndexedStoreRef key materialization and ZERO FatalException.
    """
    ref_db, shell_db = dict_fsst_fixture
    queries = {
        "high_ndv_int_wide_varchar_top10": """
            SELECT region_key, wide_path, COUNT(*) AS c
            FROM catalog_logs
            GROUP BY region_key, wide_path
            ORDER BY c DESC, region_key ASC, wide_path ASC NULLS LAST
            LIMIT 10
        """,
        "lower_wide_varchar_top10": """
            SELECT LOWER(wide_path) AS lp, COUNT(*) AS c
            FROM catalog_logs
            GROUP BY 1
            ORDER BY c DESC, lp ASC NULLS LAST
            LIMIT 10
        """,
        "general_vm_fixed_comp_and_varchar": """
            SELECT
                EXTRACT(hour FROM event_ts)::INTEGER AS hr,
                COUNT(*) FILTER (WHERE opt_score IS NOT NULL AND (rle_i64 % 3 = 0) AND wide_path LIKE '%example%') AS matched,
                COUNT(*) FILTER (WHERE CASE WHEN (region_key % 2 = 0) THEN wide_path ELSE wide_src END IS NOT NULL) AS non_null_choice
            FROM catalog_logs
            GROUP BY 1
            ORDER BY 1
        """,
        "general_vm_varchar_output_over_fixed_comp": """
            SELECT
                CASE
                    WHEN (region_key % 4 = 0) AND opt_score > 500 THEN 'high_even'
                    WHEN opt_score IS NULL THEN 'missing'
                    ELSE 'other'
                END AS cls,
                COUNT(*) AS cnt,
                SUM(rle_i64 % 97) AS s_mod
            FROM catalog_logs
            GROUP BY 1
            ORDER BY 1
        """,
        "distinct_and_join_general": """
            SELECT
                d.path_rank,
                COUNT(*) AS cnt,
                COUNT(DISTINCT l.wide_src) AS d_src
            FROM catalog_logs l
            INNER JOIN dim_paths d ON l.wide_path = d.wide_path
            GROUP BY d.path_rank
            ORDER BY d.path_rank
        """,
    }

    expected_raw = _run_cpu_queries(ref_db, queries)
    expected = {
        name: [
            [(str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v) for v in r]
            for r in rows
        ]
        for name, rows in expected_raw.items()
    }

    env = os.environ.copy()
    env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    env["TENZZA_VRAM_BUDGET_MB"] = "2048"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _SUBPROC_DISABLE_SPEC_SCRIPT,
            str(PROJECT_ROOT),
            str(shell_db),
            str(_GPU_DEVICE),
            json.dumps(queries),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"DISABLE_SPEC=1 subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    data = json.loads(lines[-1])
    for name in queries:
        actual_rows = [tuple(r) for r in data["results"][name]]
        exp_rows = [tuple(r) for r in expected[name]]
        _assert_rows_equal(actual_rows, exp_rows, f"DISABLE_SPEC=1 {name}")

    jit = data["jit_stats"]
    assert jit["compile_succeeded"] == 0, f"Expected compile == 0 under DISABLE_SPEC=1: {jit}"
    assert jit["compile_failed"] == 0, f"Expected compile_failed == 0 under DISABLE_SPEC=1: {jit}"
    assert jit["async_enqueued"] == 0, f"Expected enqueue == 0 under DISABLE_SPEC=1: {jit}"
    assert jit["cache_hits"] == 0, f"Expected reuse == 0 under DISABLE_SPEC=1: {jit}"
    assert jit["resident_modules"] == 0, f"Expected 0 JIT modules under DISABLE_SPEC=1: {jit}"

    sstats = data["storage_stats"]
    assert int(sstats.get("eviction_count", 0)) == 0, (
        f"Expected 0 evictions under DISABLE_SPEC=1 + 2048 MiB budget: {sstats}"
    )
