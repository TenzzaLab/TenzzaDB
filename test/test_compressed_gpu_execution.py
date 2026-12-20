# SPDX-License-Identifier: Apache-2.0
"""AC-C4 compressed GPU execution, sparse-RG pruner, concurrency & eviction test suite.

Exercises all 6 mandatory AC-C4 verification areas on fast, deterministic synthetic
non-benchmark checkpointed DuckDB 1.3.0 tables against a live DuckDB CPU oracle:

1. All 7 DuckDB 1.3.0 persistent encodings verified via ``PRAGMA storage_info(...)``
   (``Constant``, ``RLE``, ``BitPacking`` across all 4 modes, ``Dictionary``, ``FSST``,
   ``Uncompressed``, and ``ALP``) plus ``tqex_storage_stats()`` anti-fallback proof and
   72-column ``tqex_hook_status()`` non-corruption under ``mode="tqex-gpu"`` and ``"auto"``.
2. Exact edge-case semantics across ``RLE``, ``Constant``, ``BitPacking``, ``FSST``
   (both byte ``STRLEN`` and UTF-8 codepoint ``LENGTH``), ``Uncompressed`` VARCHAR
   (backwards offsets + ``nullptr`` segment state + ``> 4 KB`` overflow), and ``Dictionary``.
3. Per-RG sparse cache (``GpuSparseRgCache``) and ``RowGroupPruner`` soundness
   (disjoint/overlapping RGs, all-NULL RG ``IS NULL``, ``IS NOT NULL``, ``OR``,
   Top-K ZoneMap-ordered pruning with cross-RG ties, and non-122880 RG sizes).
4. Unordered ``GROUP BY ... LIMIT K [OFFSET M]`` exactness (2-pass global ``COUNT(*)``
   with recurring keys and NULL fixed-key seeds, string-only keys, aggregate-free
   early-stop, and non-triggering under ``ORDER BY`` / ``HAVING``).
5. 4-way concurrent multi-threaded execution (``parallel=4``) over one shared read-only
   ``tqex.connect(...)`` cursor pool.
6. Tight VRAM budget LRU eviction stress in an isolated subprocess with
   ``TQEX_GPU_STORE_BUDGET_BYTES=268435456`` (256 MiB), asserting ``eviction_count > 0``
   and ``resident_bytes <= 268435456`` across ``> 400 MiB`` of touched columns/slices.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.clickbench.verify_oracle import compare_query_results  # noqa: E402
import tqex  # noqa: E402

STORAGE_STATS_COLUMNS: tuple[str, ...] = (
    "rg_pruned",
    "rg_loaded",
    "col_layout",
    "compressed_segs_loaded",
    "rg_scan_fallback_count",
    "eviction_count",
    "resident_bytes",
    "storage_backend",
    "io_transport",
)
EXPECTED_HOOK_STATUS_COLUMNS = 73
EVICTION_BUDGET_BYTES = 268_435_456  # 256 MiB
DUCKDB_BUILD_THREADS = 4
UNIFIED_GROUPED_AGG_FAMILIES: tuple[str, ...] = (
    "grouped_agg_bloom_topk",
    "grouped_fixed_count_topn",
    "grouped_agg_smem_spill",
    "grouped_agg_compressed_preagg",
    "grouped_pair_heavy_agg",
    "grouped_agg_sort_radix257",
    "grouped_agg_unordered_limit",
    "tcr_grouped_aggregate_scan",
    "subtree_grouped_fixed_multi_agg",
)


def _detect_gpu_device() -> str | None:
    """Detect an available CUDA or ROCm/HIP GPU device, honoring CPU-only overrides."""

    raw = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        match = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if match:
            return f"cuda:{match.group(1)}"

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass

    # Secondary native probe when torch is absent or built without GPU headers.
    lib_path = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
    if lib_path.is_file():
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.tqex_backend_available.argtypes = [
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            lib.tqex_backend_available.restype = ctypes.c_int32
            err = ctypes.create_string_buffer(256)
            if lib.tqex_backend_available(0, err, len(err)) == 1:
                return "cuda:0"
        except Exception:
            pass
    return None


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Compressed GPU execution suite requires an available CUDA or ROCm/HIP GPU device",
)


def _fetch_storage_stats(conn: Any) -> dict[str, Any]:
    rows = conn.execute("SELECT * FROM tqex_storage_stats()").fetchall()
    cols = tuple(desc[0] for desc in conn.description)
    assert len(rows) == 1, f"Expected 1 row from tqex_storage_stats(), got {len(rows)}"
    assert cols == STORAGE_STATS_COLUMNS, (
        f"Unexpected tqex_storage_stats() columns: {cols} != {STORAGE_STATS_COLUMNS}"
    )
    return dict(zip(cols, rows[0]))


def _storage_encodings_by_column(db_path: Path, table_name: str) -> dict[str, set[str]]:
    con = duckdb.connect(str(db_path), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        rows = con.execute(
            f"SELECT column_name, compression "
            f"FROM pragma_storage_info('{table_name}') "
            f"WHERE segment_type <> 'VALIDITY'"
        ).fetchall()
    finally:
        con.close()
    by_col: dict[str, set[str]] = {}
    for col_name, comp in rows:
        by_col.setdefault(str(col_name), set()).add(str(comp))
    return by_col


def _storage_segment_counts_by_column(db_path: Path, table_name: str) -> dict[str, int]:
    con = duckdb.connect(str(db_path), read_only=True, config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        rows = con.execute(
            f"SELECT column_name, COUNT(*) "
            f"FROM pragma_storage_info('{table_name}') "
            f"WHERE segment_type <> 'VALIDITY' "
            f"GROUP BY column_name"
        ).fetchall()
    finally:
        con.close()
    return {str(col): int(cnt) for col, cnt in rows}


def _values_equal(actual: Any, expected: Any) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, float) and isinstance(expected, float):
        if math.isnan(actual) and math.isnan(expected):
            return True
        return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
    return actual == expected


def _rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]]) -> bool:
    if len(actual) != len(expected):
        return False
    for ra, re_row in zip(actual, expected):
        if len(ra) != len(re_row):
            return False
        if not all(_values_equal(a, b) for a, b in zip(ra, re_row)):
            return False
    return True


def _run_checked(
    gpu_conn: Any,
    cpu_conn: Any,
    sql: str,
    *,
    ordered: bool = True,
    db_path: Path | None = None,
    expect_tier: str | tuple[str, ...] | None = "fused",
    expect_family: str | tuple[str, ...] | set[str] | frozenset[str] | None = None,
    expect_layouts: tuple[str, ...] | None = None,
    expect_compressed_segs_gt0: bool = False,
    expect_resident_gt0: bool = False,
    expect_zero_fallback: bool = True,
    expect_fallback_gt0: bool = False,
    expect_rg_pruned_min: int | None = None,
    expect_rg_loaded_min: int | None = None,
    expect_zero_children: bool = True,
) -> tuple[list[tuple[Any, ...]], dict[str, Any], dict[str, Any]]:
    expected = cpu_conn.execute(sql).fetchall()
    actual = gpu_conn.execute(sql).fetchall()

    status_before = gpu_conn.status()
    assert len(status_before) == EXPECTED_HOOK_STATUS_COLUMNS, (
        f"Expected {EXPECTED_HOOK_STATUS_COLUMNS} columns in tqex_hook_status(), "
        f"got {len(status_before)}"
    )
    sstats = _fetch_storage_stats(gpu_conn)
    status_after = gpu_conn.status()
    assert status_after == status_before, (
        "Calling tqex_storage_stats() unexpectedly mutated tqex_hook_status():\n"
        f"before={status_before}\nafter={status_after}"
    )

    if ordered:
        if not _rows_equal(actual, expected):
            ok, reason = compare_query_results(actual, expected, sql, db_path=db_path)
            assert ok, (
                f"Oracle mismatch on SQL: {sql}\nreason={reason}\n"
                f"actual[:5]={actual[:5]!r}\nexpected[:5]={expected[:5]!r}"
            )
    else:
        assert len(actual) == len(expected), (
            f"Row count mismatch on SQL: {sql}: actual={len(actual)} expected={len(expected)}"
        )

    if expect_tier is not None:
        allowed_tiers = (expect_tier,) if isinstance(expect_tier, str) else expect_tier
        assert status_before["kernel_tier"] in allowed_tiers, (
            f"Expected kernel_tier in {allowed_tiers}, got {status_before['kernel_tier']!r} "
            f"(family={status_before['operator_family']!r}) on SQL: {sql}"
        )
    if expect_family is not None:
        allowed_families = (
            (expect_family,) if isinstance(expect_family, str) else tuple(expect_family)
        )
        assert status_before["operator_family"] in allowed_families, (
            f"Expected operator_family in {allowed_families!r}, got {status_before['operator_family']!r} "
            f"on SQL: {sql}"
        )
    if expect_zero_children and status_before["kernel_tier"] != "duckdb_fallback":
        assert status_before["native_physical_children"] == 0, (
            f"Unexpected native_physical_children={status_before['native_physical_children']} on {sql}"
        )
        assert status_before["cpu_fallback_executions"] == 0, (
            f"Unexpected cpu_fallback_executions={status_before['cpu_fallback_executions']} on {sql}"
        )
    if expect_layouts is not None:
        assert sstats["col_layout"] in expect_layouts, (
            f"Expected col_layout in {expect_layouts}, got {sstats['col_layout']!r} "
            f"(sstats={sstats}) on SQL: {sql}"
        )
    if expect_compressed_segs_gt0:
        assert sstats["compressed_segs_loaded"] > 0, (
            f"Expected compressed_segs_loaded > 0, got {sstats} on SQL: {sql}"
        )
    if expect_resident_gt0:
        assert sstats["resident_bytes"] > 0, (
            f"Expected resident_bytes > 0, got {sstats} on SQL: {sql}"
        )
    if expect_zero_fallback:
        assert sstats["rg_scan_fallback_count"] == 0, (
            f"Expected rg_scan_fallback_count == 0, got {sstats} on SQL: {sql}"
        )
    if expect_fallback_gt0:
        assert sstats["rg_scan_fallback_count"] > 0, (
            f"Expected rg_scan_fallback_count > 0, got {sstats} on SQL: {sql}"
        )
    if expect_rg_pruned_min is not None:
        assert sstats["rg_pruned"] >= expect_rg_pruned_min, (
            f"Expected rg_pruned >= {expect_rg_pruned_min}, got {sstats} on SQL: {sql}"
        )
    if expect_rg_loaded_min is not None:
        assert sstats["rg_loaded"] >= expect_rg_loaded_min, (
            f"Expected rg_loaded >= {expect_rg_loaded_min}, got {sstats} on SQL: {sql}"
        )

    return actual, status_before, sstats


# =============================================================================
# Item 1: All 7 DuckDB 1.3.0 Persistent Encodings + Anti-Fallback Proof
# =============================================================================


def test_item1_all_seven_encodings_and_anti_fallback(tmp_path: Path):
    """Verify all 7 DuckDB 1.3.0 encodings, zero-fallback compressed GPU execution, and fail-closed fallbacks."""

    db_path = tmp_path / "synth_all7.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        builder.execute(
            """
            CREATE TABLE synth_all7 AS
            SELECT
                42::INTEGER AS c_const,
                (i // 1000)::INTEGER AS c_rle,
                -- BitPacking across all 4 persisted DuckDB modes:
                --   FOR (small range), CONSTANT_DELTA (arithmetic seq),
                --   DELTA_FOR (small varying deltas), CONSTANT-within-BitPacking (alternating 2048-row constant/FOR groups)
                (i % 250)::INTEGER AS c_bp_for,
                ((i * 3) + 1000)::BIGINT AS c_bp_const_delta,
                ((i * 10) + (i % 7))::BIGINT AS c_bp_delta_for,
                CASE
                    WHEN i % 4096 < 2048 THEN 777::INTEGER
                    ELSE (i % 97)::INTEGER
                END AS c_bp_const_mode,
                CAST(hash(i) >> 1 AS BIGINT) AS c_fixed_uncomp,
                round(((i % 10000) * 0.125) + 1.375, 3)::DOUBLE AS c_alp,
                CASE
                    WHEN i % 40 = 0 THEN NULL
                    WHEN i % 40 = 1 THEN ''
                    ELSE 'dictval' || ((i % 25)::VARCHAR)
                END AS c_dict,
                CASE
                    WHEN i % 50 = 0 THEN NULL
                    WHEN i % 50 = 1 THEN ''
                    ELSE 'https://service.example.org/catalog/alpha/beta/record-' || (i::VARCHAR) || '/detail'
                END AS c_fsst,
                CASE
                    WHEN i = 1000 THEN repeat('X', 5000) || '-overflow-tail'
                    WHEN i = 150000 THEN repeat('Y', 5000) || '-overflow-tail'
                    ELSE md5((i * 13)::VARCHAR) || md5((i * 17 + 9)::VARCHAR)
                END AS c_voverflow
            FROM range(260000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    by_col = _storage_encodings_by_column(db_path, "synth_all7")
    all_present = set().union(*by_col.values())
    required_encodings = {
        "Constant",
        "RLE",
        "BitPacking",
        "Dictionary",
        "FSST",
        "Uncompressed",
        "ALP",
    }
    assert required_encodings.issubset(all_present), (
        f"Missing required DuckDB 1.3.0 encodings: {required_encodings - all_present}; "
        f"observed={by_col}"
    )
    assert "Constant" in by_col["c_const"]
    assert "RLE" in by_col["c_rle"]
    for bp_col in ("c_bp_for", "c_bp_const_delta", "c_bp_delta_for", "c_bp_const_mode"):
        assert "BitPacking" in by_col[bp_col], f"{bp_col} got {by_col[bp_col]}"
    assert "Uncompressed" in by_col["c_fixed_uncomp"]
    assert "Dictionary" in by_col["c_dict"]
    assert "FSST" in by_col["c_fsst"]
    assert "Uncompressed" in by_col["c_voverflow"]
    assert "ALP" in by_col["c_alp"]

    cpu_conn = tqex.connect(db_path, mode="duckdb", read_only=True)
    try:
        # Strict mode="tqex-gpu" + require_native=True + SET tqex_execution_cache=false:
        # verifies direct resident compressed GPU store execution AND proves calling
        # tqex_storage_stats() NEVER overwrites 72-column tqex_hook_status().
        with tqex.connect(
            db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            fixed_cases = [
                "SELECT SUM(c_const), COUNT(c_const) FROM synth_all7",
                "SELECT SUM(c_rle), COUNT(c_rle) FROM synth_all7",
                "SELECT SUM(c_bp_for), COUNT(c_bp_for) FROM synth_all7",
                "SELECT SUM(c_bp_const_delta), COUNT(c_bp_const_delta) FROM synth_all7",
                "SELECT SUM(c_bp_delta_for), COUNT(c_bp_delta_for) FROM synth_all7",
                "SELECT SUM(c_bp_const_mode), COUNT(c_bp_const_mode) FROM synth_all7",
                "SELECT SUM(c_fixed_uncomp), COUNT(c_fixed_uncomp) FROM synth_all7",
            ]
            for sql in fixed_cases:
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family="ungrouped_fixed_aggregate",
                    expect_layouts=("COL_FIXED_COMP",),
                    expect_compressed_segs_gt0=True,
                    expect_zero_fallback=True,
                )

            varchar_cases = [
                "SELECT COUNT(*) FROM synth_all7 WHERE c_dict LIKE '%dictval%'",
                "SELECT COUNT(*) FROM synth_all7 WHERE c_fsst LIKE '%catalog%'",
            ]
            for sql in varchar_cases:
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family="ungrouped_fixed_aggregate",
                    expect_layouts=("COL_VARCHAR_NATIVE_COMP",),
                    expect_compressed_segs_gt0=True,
                    expect_zero_fallback=True,
                )

            # Exercise dense HAVING > 1024 hot-key length-avg combiner on both Dictionary and FSST
            # segments (guards against ROCm/CUDA compiler CFG codegen regressions on tie evictions).
            for sql in (
                "SELECT c_bp_const_mode, AVG(STRLEN(c_dict)) AS l, COUNT(*) AS c "
                "FROM synth_all7 WHERE c_dict <> '' GROUP BY c_bp_const_mode "
                "HAVING COUNT(*) > 1024 ORDER BY l DESC LIMIT 200",
                "SELECT c_bp_const_mode, AVG(STRLEN(c_fsst)) AS l, COUNT(*) AS c "
                "FROM synth_all7 WHERE c_fsst <> '' GROUP BY c_bp_const_mode "
                "HAVING COUNT(*) > 1024 ORDER BY l DESC LIMIT 200",
            ):
                act_rows, _, _ = _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    ordered=False,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                    expect_resident_gt0=True,
                    expect_zero_fallback=True,
                )
                exp_rows = cpu_conn.execute(sql).fetchall()
                assert len(act_rows) == len(exp_rows) and len(act_rows) >= 90
                exp_map = {r[0]: (float(r[1]), int(r[2])) for r in exp_rows}
                for key, avg_v, cnt_v in act_rows:
                    assert key in exp_map
                    e_avg, e_cnt = exp_map[key]
                    assert int(cnt_v) == e_cnt, f"COUNT mismatch for key={key}: {cnt_v} vs {e_cnt}"
                    assert math.isclose(float(avg_v), e_avg, rel_tol=1e-9, abs_tol=1e-9), (
                        f"AVG mismatch for key={key}: {avg_v} vs {e_avg}"
                    )

            # > 4 KB overflow string segment must fail closed per-segment with
            # rg_scan_fallback_count > 0 while keeping non-overflow segments compressed!
            ov_rows, _, ov_stats = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT COUNT(*) FROM synth_all7 WHERE c_voverflow LIKE '%-overflow-tail%'",
                db_path=db_path,
                expect_tier="fused",
                expect_family="ungrouped_fixed_aggregate",
                expect_layouts=("COL_VARCHAR_NATIVE_COMP",),
                expect_compressed_segs_gt0=True,
                expect_zero_fallback=False,
                expect_fallback_gt0=True,
            )
            assert ov_rows == [(2,)]
            assert ov_stats["rg_scan_fallback_count"] == 2

        # ALP (DOUBLE) clean fail-closed fallback verification in an isolated subprocess
        # so GpuStoreManager stats start completely fresh (zero stale last_col_layout).
        alp_script = """
import json, sys, tqex
db_path, device = sys.argv[1], sys.argv[2]
sql = "SELECT SUM(c_alp), AVG(c_alp), COUNT(c_alp) FROM synth_all7"
cpu = tqex.connect(db_path, mode="duckdb", read_only=True)
exp = cpu.execute(sql).fetchall()
with tqex.connect(db_path, mode="auto", device=device, read_only=True) as gpu:
    gpu.execute("SET tqex_execution_cache=false")
    act = gpu.execute(sql).fetchall()
    st_before = gpu.status()
    row = gpu.execute("SELECT * FROM tqex_storage_stats()").fetchone()
    cols = [d[0] for d in gpu.description]
    sstats = dict(zip(cols, row))
    st_after = gpu.status()
cpu.close()
print(json.dumps({
    "exp": exp,
    "act": act,
    "status_len": len(st_before),
    "status_preserved": st_before == st_after,
    "tier": st_before["kernel_tier"],
    "family": st_before["operator_family"],
    "sstats": sstats,
}))
"""
        proc = subprocess.run(
            [sys.executable, "-c", alp_script, str(db_path), _GPU_DEVICE],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        alp_payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert alp_payload["status_len"] == EXPECTED_HOOK_STATUS_COLUMNS
        assert alp_payload["status_preserved"] is True
        assert _rows_equal(
            [tuple(r) for r in alp_payload["act"]],
            [tuple(r) for r in alp_payload["exp"]],
        )
        assert alp_payload["sstats"]["rg_scan_fallback_count"] > 0, (
            f"Expected ALP fail-closed fallback to increment rg_scan_fallback_count > 0, "
            f"got {alp_payload}"
        )

        # Verify default mode="auto" (zero SET overrides!) produces 100% oracle parity.
        with tqex.connect(
            db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as auto_conn:
            for sql in (
                "SELECT SUM(c_rle), COUNT(c_rle) FROM synth_all7",
                "SELECT COUNT(*) FROM synth_all7 WHERE c_fsst LIKE '%catalog%'",
                "SELECT SUM(c_alp), AVG(c_alp) FROM synth_all7",
            ):
                _run_checked(
                    auto_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier=("fused", "tcr_pipeline"),
                    expect_zero_fallback=False,
                )
    finally:
        cpu_conn.close()


# =============================================================================
# Item 2: Exact Edge-Case Semantics Across All 6 Supported Encodings
# =============================================================================


def test_item2a_rle_and_constant_edge_cases(tmp_path: Path):
    """Verify RLE padding, 65535 trailing-zero, >65535 splits, absorbed NULLs, and Constant NULL variants."""

    db_path = tmp_path / "edge_rle_const.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        builder.execute(
            """
            CREATE TABLE synth_rle_const AS
            SELECT
                -- Constant: all-valid, mixed-NULL, all-NULL
                99::INTEGER AS c_const_valid,
                CASE WHEN i % 73 = 0 THEN NULL::INTEGER ELSE 99::INTEGER END AS c_const_mixed_null,
                NULL::INTEGER AS c_const_all_null,
                -- RLE 8-byte alignment padding: TINYINT with 3 entries in RG 0 (8 + 3 = 11 -> padded to 16)
                CASE
                    WHEN i < 40000 THEN -5::TINYINT
                    WHEN i < 80000 THEN 7::TINYINT
                    WHEN i < 122880 THEN 19::TINYINT
                    WHEN i < 200000 THEN -5::TINYINT
                    ELSE 7::TINYINT
                END AS rle_i8_pad,
                -- RLE exact multiple of 65535 ending at RG 0 boundary (122880 - 57345 = 65535 -> trailing run_length == 0!)
                CASE
                    WHEN i < 57345 THEN 100::SMALLINT
                    WHEN i < 122880 THEN 200::SMALLINT
                    WHEN i < 200000 THEN 200::SMALLINT
                    ELSE 300::SMALLINT
                END AS rle_i16_exact_65535,
                -- RLE split >65535 same-value run strictly inside RG 0 (80000 identical values -> 65535 + 14465)
                CASE
                    WHEN i < 80000 THEN 1000::INTEGER
                    WHEN i < 122880 THEN 2000::INTEGER
                    WHEN i < 210000 THEN 3000::INTEGER
                    ELSE 4000::INTEGER
                END AS rle_i32_split_run,
                -- Nullable RLE with absorbed SQL NULLs
                CASE
                    WHEN i % 37 = 0 THEN NULL::INTEGER
                    WHEN i < 70000 THEN 10::INTEGER
                    WHEN i < 160000 THEN 20::INTEGER
                    ELSE 30::INTEGER
                END AS rle_i32_null,
                -- Nullable RLE value column for RLE-aware grouped COUNT(DISTINCT) (!seg_has_null guard!)
                CASE
                    WHEN i % 41 = 0 THEN NULL::BIGINT
                    ELSE (i // 500)::BIGINT
                END AS rle_i64_dist_null
            FROM range(300000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    by_col = _storage_encodings_by_column(db_path, "synth_rle_const")
    for col in ("c_const_valid", "c_const_mixed_null", "c_const_all_null"):
        assert "Constant" in by_col[col], f"{col} got {by_col[col]}"
    for col in (
        "rle_i8_pad",
        "rle_i16_exact_65535",
        "rle_i32_split_run",
        "rle_i32_null",
        "rle_i64_dist_null",
    ):
        assert "RLE" in by_col[col], f"{col} got {by_col[col]}"

    cpu_conn = tqex.connect(db_path, mode="duckdb", read_only=True)
    try:
        with tqex.connect(
            db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            cases = [
                # Constant variants: (sql, expected_family, touches_cold_column)
                ("SELECT COUNT(*), COUNT(c_const_valid), SUM(c_const_valid) FROM synth_rle_const", "ungrouped_fixed_aggregate", True),
                ("SELECT COUNT(*), COUNT(c_const_mixed_null), SUM(c_const_mixed_null) FROM synth_rle_const", "ungrouped_fixed_aggregate", True),
                ("SELECT COUNT(*), COUNT(c_const_all_null), SUM(c_const_all_null) FROM synth_rle_const", "ungrouped_fixed_aggregate", True),
                ("SELECT COUNT(DISTINCT c_const_mixed_null) FROM synth_rle_const", "ungrouped_fixed_aggregate", False),
                ("SELECT COUNT(DISTINCT c_const_all_null) FROM synth_rle_const", "ungrouped_fixed_aggregate", False),
                # RLE alignment padding, exact 65535 trailing-zero, >65535 split
                ("SELECT COUNT(*), COUNT(rle_i8_pad), SUM(rle_i8_pad) FROM synth_rle_const", "ungrouped_fixed_aggregate", True),
                ("SELECT COUNT(*), COUNT(rle_i16_exact_65535), SUM(rle_i16_exact_65535) FROM synth_rle_const", "ungrouped_fixed_aggregate", True),
                ("SELECT COUNT(*), COUNT(rle_i32_split_run), SUM(rle_i32_split_run) FROM synth_rle_const", "ungrouped_fixed_aggregate", True),
                # Nullable RLE with absorbed SQL NULLs
                ("SELECT COUNT(*), COUNT(rle_i32_null), SUM(rle_i32_null) FROM synth_rle_const", "ungrouped_fixed_aggregate", True),
                ("SELECT COUNT(DISTINCT rle_i32_null) FROM synth_rle_const", "ungrouped_fixed_aggregate", False),
                ("SELECT rle_i32_null, COUNT(*) AS c FROM synth_rle_const GROUP BY rle_i32_null ORDER BY c DESC LIMIT 10", UNIFIED_GROUPED_AGG_FAMILIES, False),
                # RLE-aware grouped COUNT(DISTINCT) with absorbed SQL NULLs
                ("SELECT rle_i32_null, COUNT(DISTINCT rle_i64_dist_null) AS d, COUNT(*) AS c FROM synth_rle_const GROUP BY rle_i32_null ORDER BY d DESC LIMIT 10", UNIFIED_GROUPED_AGG_FAMILIES, True),
            ]
            for sql, family, is_cold in cases:
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family=family,
                    expect_layouts=("COL_FIXED_COMP",) if is_cold else None,
                    expect_compressed_segs_gt0=is_cold,
                    expect_resident_gt0=True,
                    expect_zero_fallback=True,
                )
    finally:
        cpu_conn.close()


def test_item2b_bitpacking_widths_signedness_nulls_and_neg_deltas(tmp_path: Path):
    """Verify BitPacking across 1/2/4/8-byte signed/unsigned types, mixed NULLs, and negative deltas."""

    db_path = tmp_path / "edge_bitpacking.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        builder.execute(
            """
            CREATE TABLE synth_bp AS
            SELECT
                ((i % 100) - 50)::TINYINT AS bp_i8,
                (i % 60)::UTINYINT AS bp_u8,
                ((i % 500) - 250)::SMALLINT AS bp_i16,
                (i % 12000)::USMALLINT AS bp_u16,
                ((i % 1000) - 500)::INTEGER AS bp_i32,
                (3000000000::UINTEGER + (i % 10000)::UINTEGER) AS bp_u32,
                CASE
                    WHEN i % 17 = 0 THEN NULL::INTEGER
                    ELSE ((i % 1000) - 500)::INTEGER
                END AS bp_i32_null,
                (10000000::BIGINT - (i * 3)::BIGINT) AS bp_neg_const_delta,
                (10000000::BIGINT - ((i * 10) + (i % 7))::BIGINT) AS bp_neg_delta_for,
                CASE
                    WHEN i % 4096 < 2048 THEN -12345::INTEGER
                    ELSE ((i % 127) - 63)::INTEGER
                END AS bp_const_for_mixed
            FROM range(260000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    by_col = _storage_encodings_by_column(db_path, "synth_bp")
    for col in (
        "bp_i8",
        "bp_u8",
        "bp_i16",
        "bp_u16",
        "bp_i32",
        "bp_u32",
        "bp_i32_null",
        "bp_neg_const_delta",
        "bp_neg_delta_for",
        "bp_const_for_mixed",
    ):
        assert "BitPacking" in by_col[col], f"Expected BitPacking on {col}, got {by_col[col]}"

    cpu_conn = tqex.connect(db_path, mode="duckdb", read_only=True)
    try:
        with tqex.connect(
            db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            signed_cases = [
                "SELECT COUNT(*), COUNT(bp_i8), SUM(bp_i8) FROM synth_bp",
                "SELECT COUNT(*), SUM(bp_i16), AVG(bp_i16) FROM synth_bp",
                "SELECT COUNT(*), SUM(bp_i32), AVG(bp_i32) FROM synth_bp",
                "SELECT COUNT(*), COUNT(bp_i32_null), SUM(bp_i32_null), AVG(bp_i32_null) FROM synth_bp",
                "SELECT COUNT(*), SUM(bp_neg_const_delta), AVG(bp_neg_const_delta) FROM synth_bp",
                "SELECT COUNT(*), SUM(bp_neg_delta_for), AVG(bp_neg_delta_for) FROM synth_bp",
                "SELECT COUNT(*), SUM(bp_const_for_mixed) FROM synth_bp",
            ]
            for sql in signed_cases:
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family="ungrouped_fixed_aggregate",
                    expect_layouts=("COL_FIXED_COMP",),
                    expect_compressed_segs_gt0=True,
                    expect_zero_fallback=True,
                )

            # Unsigned 1B/2B/4B BitPacking (including UINTEGER > INT32_MAX) via unified TCR grouped agg
            unsigned_subtree_cases = [
                "SELECT bp_u8, COUNT(*) AS c, SUM(bp_i16) FROM synth_bp GROUP BY bp_u8 HAVING COUNT(*) > 100 ORDER BY bp_u8 LIMIT 15",
                "SELECT bp_i8, COUNT(DISTINCT bp_u16) AS d, SUM(bp_u16), MIN(bp_u16), MAX(bp_u16) FROM synth_bp GROUP BY bp_i8 HAVING COUNT(*) > 100 ORDER BY bp_i8 LIMIT 15",
                "SELECT bp_i8, COUNT(DISTINCT bp_u32) AS d, MIN(bp_u32), MAX(bp_u32) FROM synth_bp GROUP BY bp_i8 HAVING COUNT(*) > 100 ORDER BY bp_i8 LIMIT 15",
            ]
            for sql in unsigned_subtree_cases:
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                    expect_zero_fallback=True,
                )
    finally:
        cpu_conn.close()


def test_item2c_fsst_uncompressed_dictionary_varchar_edges(tmp_path: Path):
    """Verify FSST STRLEN vs LENGTH UTF-8 + dict_size==0 + overflow, Uncompressed backwards offsets, and Dictionary NULL/empty."""

    db_path = tmp_path / "edge_varchar.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        # 1. Forced FSST table with exact "café", "東京", "🚀", "", NULL, and high-entropy UTF-8
        #    that saturates the 255-symbol FSST table (splitting multi-byte UTF-8 sequences
        #    across symbols and escaping via byte 255) + filling multiple blocks (dict_size == 0).
        builder.execute("PRAGMA force_compression = 'fsst'")
        builder.execute(
            """
            CREATE TABLE synth_fsst AS
            SELECT
                (i % 8)::INTEGER AS grp,
                CASE
                    WHEN i % 8 = 0 THEN 'café'
                    WHEN i % 8 = 1 THEN '東京'
                    WHEN i % 8 = 2 THEN '🚀'
                    WHEN i % 8 = 3 THEN ''
                    WHEN i % 8 = 4 THEN NULL
                    WHEN i % 8 = 5 THEN
                        'https://host.example.org/p/' ||
                        chr((128512 + (i % 64))::INTEGER) ||
                        chr((19968 + (i % 256))::INTEGER) ||
                        chr((192 + (i % 64))::INTEGER) ||
                        '/café/東京/🚀/' || lpad(i::VARCHAR, 8, '0') || '/' || md5(i::VARCHAR) || '/' || md5((i + 3)::VARCHAR)
                    WHEN i % 8 = 6 THEN 'café' || '東京' || '🚀'
                    ELSE 'a' || lpad(i::VARCHAR, 7, '0') || '-café-東京-🚀-' || md5((i + 7)::VARCHAR) || '-' || md5((i + 11)::VARCHAR)
                END AS s_fsst
            FROM range(260000) tbl(i);
            CHECKPOINT;
            """
        )

        # 2. Pure in-block Uncompressed VARCHAR (no >4 KB strings -> segment_state == nullptr!)
        builder.execute("PRAGMA force_compression = 'uncompressed'")
        builder.execute(
            """
            CREATE TABLE synth_vuncomp AS
            SELECT
                (i % 10)::INTEGER AS grp,
                CASE
                    WHEN i % 40 = 0 THEN NULL
                    WHEN i % 40 = 1 THEN ''
                    ELSE 'uv-' || lpad((i % 50)::VARCHAR, 2, '0') || '-' || repeat('a', ((i % 17) + 3)::INTEGER)
                END AS s_uncomp
            FROM range(260000) tbl(i);
            CHECKPOINT;
            """
        )

        # 3. Dictionary VARCHAR with code-0 NULL and empty string ""
        builder.execute("PRAGMA force_compression = 'dictionary'")
        builder.execute(
            """
            CREATE TABLE synth_vdict AS
            SELECT
                (i % 6)::INTEGER AS grp,
                CASE
                    WHEN i % 6 = 0 THEN NULL
                    WHEN i % 6 = 1 THEN ''
                    WHEN i % 6 = 2 THEN 'café'
                    WHEN i % 6 = 3 THEN '東京'
                    WHEN i % 6 = 4 THEN '🚀'
                    ELSE 'tok-' || ((i % 19)::VARCHAR)
                END AS s_dict
            FROM range(260000) tbl(i);
            CHECKPOINT;
            """
        )

        # 4. Mixed FSST + >4 KB overflow Uncompressed VARCHAR (per-segment overflow fail-closed)
        builder.execute("PRAGMA force_compression = 'auto'")
        builder.execute(
            """
            CREATE TABLE synth_voverflow AS
            SELECT
                CASE
                    WHEN i = 500 THEN repeat('Z', 5100) || '-big-seg0'
                    WHEN i = 150000 THEN repeat('W', 5100) || '-big-seg1'
                    ELSE 'https://cdn.example.org/assets/' || lpad(i::VARCHAR, 7, '0') || '/bundle.js'
                END AS s_mixed_ov
            FROM range(260000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    assert _storage_encodings_by_column(db_path, "synth_fsst")["s_fsst"] == {"FSST"}
    assert _storage_segment_counts_by_column(db_path, "synth_fsst")["s_fsst"] >= 10, (
        "Expected multiple full FSST blocks (exercising dict_size == 0 uncompacted blocks)"
    )
    assert _storage_encodings_by_column(db_path, "synth_vuncomp")["s_uncomp"] == {"Uncompressed"}
    assert _storage_encodings_by_column(db_path, "synth_vdict")["s_dict"] == {"Dictionary"}
    assert "Uncompressed" in _storage_encodings_by_column(db_path, "synth_voverflow")["s_mixed_ov"]

    cpu_conn = tqex.connect(db_path, mode="duckdb", read_only=True)
    try:
        with tqex.connect(
            db_path,
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            # FSST: BOTH byte STRLEN (5, 6, 4) AND UTF-8 codepoint LENGTH (4, 2, 1)!
            strlen_rows, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT grp, AVG(STRLEN(s_fsst)), COUNT(*) FROM synth_fsst "
                "WHERE s_fsst <> '' GROUP BY grp HAVING COUNT(*) > 10 ORDER BY 2 DESC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_layouts=("COL_VARCHAR_NATIVE_COMP", "COL_FIXED_COMP"),
                expect_compressed_segs_gt0=True,
                expect_zero_fallback=True,
            )
            strlen_by_grp = {r[0]: r[1] for r in strlen_rows}
            assert strlen_by_grp[0] == pytest.approx(5.0)   # "café" = 5 bytes
            assert strlen_by_grp[1] == pytest.approx(6.0)   # "東京" = 6 bytes
            assert strlen_by_grp[2] == pytest.approx(4.0)   # "🚀" = 4 bytes
            assert strlen_by_grp[6] == pytest.approx(15.0)  # "café東京🚀" = 15 bytes

            length_rows, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT grp, AVG(LENGTH(s_fsst)), COUNT(*) FROM synth_fsst "
                "WHERE s_fsst <> '' GROUP BY grp HAVING COUNT(*) > 10 ORDER BY 2 DESC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_resident_gt0=True,
                expect_zero_fallback=True,
            )
            length_by_grp = {r[0]: r[1] for r in length_rows}
            assert length_by_grp[0] == pytest.approx(4.0)   # "café" = 4 UTF-8 codepoints
            assert length_by_grp[1] == pytest.approx(2.0)   # "東京" = 2 UTF-8 codepoints
            assert length_by_grp[2] == pytest.approx(1.0)   # "🚀" = 1 UTF-8 codepoint
            assert length_by_grp[6] == pytest.approx(7.0)   # "café東京🚀" = 7 UTF-8 codepoints

            for sql, fam in (
                ("SELECT COUNT(*) FROM synth_fsst WHERE s_fsst LIKE '%café%'", "ungrouped_fixed_aggregate"),
                ("SELECT COUNT(*) FROM synth_fsst WHERE s_fsst LIKE '%東京%'", "ungrouped_fixed_aggregate"),
                ("SELECT COUNT(*) FROM synth_fsst WHERE s_fsst LIKE '%🚀%'", "ungrouped_fixed_aggregate"),
                ("SELECT COUNT(DISTINCT s_fsst) FROM synth_fsst", "ungrouped_fixed_aggregate"),
                ("SELECT s_fsst FROM synth_fsst WHERE s_fsst <> '' ORDER BY s_fsst ASC LIMIT 10", ("sort_v2_topn", "filtered_order_topn")),
            ):
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family=fam,
                    expect_resident_gt0=True,
                    expect_zero_fallback=True,
                )

            # Pure in-block Uncompressed VARCHAR (backwards offsets + nullptr segment_state, 0 fallback!)
            for sql, fam, cold_layouts in (
                ("SELECT COUNT(*) FROM synth_vuncomp WHERE s_uncomp LIKE '%aaaaa%'", "ungrouped_fixed_aggregate", ("COL_VARCHAR_NATIVE_COMP",)),
                ("SELECT grp, AVG(STRLEN(s_uncomp)), COUNT(*) FROM synth_vuncomp WHERE s_uncomp <> '' GROUP BY grp HAVING COUNT(*) > 10 ORDER BY 2 DESC LIMIT 10", UNIFIED_GROUPED_AGG_FAMILIES, ("COL_VARCHAR_NATIVE_COMP", "COL_FIXED_COMP")),
                ("SELECT COUNT(DISTINCT s_uncomp) FROM synth_vuncomp", "ungrouped_fixed_aggregate", None),
                ("SELECT s_uncomp FROM synth_vuncomp WHERE s_uncomp <> '' ORDER BY s_uncomp DESC LIMIT 10", ("sort_v2_topn", "filtered_order_topn"), None),
            ):
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family=fam,
                    expect_layouts=cold_layouts,
                    expect_compressed_segs_gt0=(cold_layouts is not None),
                    expect_resident_gt0=True,
                    expect_zero_fallback=True,
                )

            # Dictionary VARCHAR: code-0 NULL vs empty string "" + UTF-8 STRLEN vs LENGTH
            dict_strlen, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT grp, AVG(STRLEN(s_dict)), COUNT(*) FROM synth_vdict "
                "WHERE s_dict <> '' GROUP BY grp HAVING COUNT(*) > 10 ORDER BY 2 DESC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_layouts=("COL_VARCHAR_NATIVE_COMP", "COL_FIXED_COMP"),
                expect_compressed_segs_gt0=True,
                expect_zero_fallback=True,
            )
            dict_len, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT grp, AVG(LENGTH(s_dict)), COUNT(*) FROM synth_vdict "
                "WHERE s_dict <> '' GROUP BY grp HAVING COUNT(*) > 10 ORDER BY 2 DESC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_resident_gt0=True,
                expect_zero_fallback=True,
            )
            assert {r[0]: r[1] for r in dict_strlen}[2] == pytest.approx(5.0)
            assert {r[0]: r[1] for r in dict_len}[2] == pytest.approx(4.0)
            for sql, fam in (
                ("SELECT COUNT(DISTINCT s_dict) FROM synth_vdict", "ungrouped_fixed_aggregate"),
                ("SELECT COUNT(*) FROM synth_vdict WHERE s_dict LIKE '%tok%'", "ungrouped_fixed_aggregate"),
            ):
                _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    db_path=db_path,
                    expect_tier="fused",
                    expect_family=fam,
                    expect_resident_gt0=True,
                    expect_zero_fallback=True,
                )
            dict_top_sql = (
                "SELECT s_dict, COUNT(*) AS c FROM synth_vdict "
                "GROUP BY s_dict ORDER BY c DESC LIMIT 10"
            )
            dict_top_rows, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                dict_top_sql,
                ordered=False,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_resident_gt0=True,
                expect_zero_fallback=True,
            )
            dict_full_map = {
                r[0]: r[1]
                for r in cpu_conn.execute(
                    "SELECT s_dict, COUNT(*) FROM synth_vdict GROUP BY s_dict"
                ).fetchall()
            }
            dict_exp_top = cpu_conn.execute(dict_top_sql).fetchall()
            assert [r[1] for r in dict_top_rows] == [r[1] for r in dict_exp_top]
            assert len({r[0] for r in dict_top_rows}) == len(dict_top_rows)
            for s_val, cnt in dict_top_rows:
                assert dict_full_map[s_val] == cnt
            # Verify both code-0 NULL and empty string "" appear with exact global counts!
            dict_top_map = {r[0]: r[1] for r in dict_top_rows}
            assert dict_top_map[None] == dict_full_map[None]
            assert dict_top_map[""] == dict_full_map[""]

            # Per-segment >4 KB overflow fail-closed alongside non-overflow segments
            ov_rows, _, ov_stats = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT COUNT(*) FROM synth_voverflow WHERE s_mixed_ov LIKE '%-big-seg%'",
                db_path=db_path,
                expect_tier="fused",
                expect_family="ungrouped_fixed_aggregate",
                expect_layouts=("COL_VARCHAR_NATIVE_COMP",),
                expect_compressed_segs_gt0=True,
                expect_zero_fallback=False,
                expect_fallback_gt0=True,
            )
            assert ov_rows == [(2,)]
            assert ov_stats["rg_scan_fallback_count"] == 2
    finally:
        cpu_conn.close()


# =============================================================================
# Item 3: Per-RG Sparse Cache & RowGroupPruner Soundness
# =============================================================================


def test_item3_sparse_rg_cache_and_row_group_pruner(tmp_path: Path):
    """Verify disjoint/overlapping RG pruning, IS NULL all-NULL RG safety, IS NOT NULL, OR, Top-K ties, and partial RGs."""

    db_path = tmp_path / "edge_pruner.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        # 300,000 rows -> 3 RowGroups with non-uniform final RG size: 122880 + 122880 + 54240
        builder.execute(
            """
            CREATE TABLE synth_pruner AS
            SELECT
                i::BIGINT AS rid,
                -- Inter-RG gaps: RG0 [0..122879], RG1 [222880..345759], RG2 [445760..499999]
                CASE
                    WHEN i < 122880 THEN i::INTEGER
                    WHEN i < 245760 THEN (i + 100000)::INTEGER
                    ELSE (i + 200000)::INTEGER
                END AS k_rg,
                (i % 25)::INTEGER AS k_cat,
                -- All-NULL middle RG 1 (122880 rows NULL; RG 0 & RG 2 non-NULL)
                CASE
                    WHEN i BETWEEN 122880 AND 245759 THEN NULL::INTEGER
                    ELSE (i % 100)::INTEGER
                END AS col_rg1_all_null,
                (TIMESTAMP '2025-01-01 00:00:00' + INTERVAL (i) SECOND) AS ts_sorted,
                -- Cross-RG boundary tie between RG 0 (122870..122879) and RG 1 (122880..122890)
                CASE
                    WHEN i BETWEEN 122870 AND 122890 THEN TIMESTAMP '2025-01-01 00:00:05'
                    WHEN i < 122880 THEN TIMESTAMP '2025-01-01 00:01:00' + INTERVAL (i) SECOND
                    ELSE TIMESTAMP '2025-01-02 00:00:00' + INTERVAL (i) SECOND
                END AS ts_tie,
                CASE
                    WHEN i BETWEEN 122870 AND 122890 THEN 'tie-' || lpad((122900 - i)::VARCHAR, 3, '0')
                    WHEN i % 7 = 0 THEN ''
                    ELSE 'val-' || ((i % 41)::VARCHAR)
                END AS s_tie,
                CASE
                    WHEN i % 6 = 0 THEN ''
                    ELSE 'item-' || ((i % 31)::VARCHAR)
                END AS s_key
            FROM range(300000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    cpu_conn = tqex.connect(db_path, mode="duckdb", read_only=True)
    try:
        with tqex.connect(
            db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            # 1. Consecutive DISJOINT RG queries: RG0 -> RG2 -> empty inter-RG gap -> RG1
            disjoint_cases = [
                (
                    "SELECT k_cat, s_key, COUNT(*) AS c FROM synth_pruner "
                    "WHERE k_rg >= 1000 AND k_rg <= 5000 AND s_key <> '' "
                    "GROUP BY k_cat, s_key",
                    UNIFIED_GROUPED_AGG_FAMILIES,
                ),
                (
                    "SELECT k_cat, s_key, COUNT(*) AS c FROM synth_pruner "
                    "WHERE k_rg >= 450000 AND k_rg <= 460000 AND s_key <> '' "
                    "GROUP BY k_cat, s_key",
                    UNIFIED_GROUPED_AGG_FAMILIES,
                ),
                (
                    "SELECT k_cat, s_key, COUNT(*) AS c FROM synth_pruner "
                    "WHERE k_rg >= 150000 AND k_rg <= 180000 AND s_key <> '' "
                    "GROUP BY k_cat, s_key",
                    UNIFIED_GROUPED_AGG_FAMILIES,
                ),
                (
                    "SELECT k_cat, s_key, COUNT(*) AS c FROM synth_pruner "
                    "WHERE k_rg >= 230000 AND k_rg <= 240000 AND s_key <> '' "
                    "GROUP BY k_cat, s_key",
                    UNIFIED_GROUPED_AGG_FAMILIES,
                ),
            ]
            for base_sql, fam in disjoint_cases:
                sql = f"{base_sql} ORDER BY c DESC LIMIT 10"
                rows, _, _ = _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    ordered=False,
                    expect_tier="fused",
                    expect_family=fam,
                    expect_resident_gt0=True,
                    expect_zero_fallback=True,
                )
                exp_top = cpu_conn.execute(sql).fetchall()
                full_map = {(r[0], r[1]): r[2] for r in cpu_conn.execute(base_sql).fetchall()}
                assert [r[2] for r in rows] == [r[2] for r in exp_top]
                assert len({(r[0], r[1]) for r in rows}) == len(rows)
                for k0, k1, cnt in rows:
                    assert full_map[(k0, k1)] == cnt

            # 2. Consecutive PARTIALLY OVERLAPPING RG queries (RG0+RG1 -> RG1+RG2 -> subrange of RG1)
            #    Proves lazy missing-RG load, 0 stale rows, and 0 query-result caching!
            overlap_cases = [
                "SELECT k_cat, COUNT(*) AS c FROM synth_pruner "
                "WHERE k_rg >= 115000 AND k_rg <= 235000 "
                "GROUP BY k_cat",
                "SELECT k_cat, COUNT(*) AS c FROM synth_pruner "
                "WHERE k_rg >= 335000 AND k_rg <= 460000 "
                "GROUP BY k_cat",
                "SELECT k_cat, COUNT(*) AS c FROM synth_pruner "
                "WHERE k_rg >= 336000 AND k_rg <= 340000 "
                "GROUP BY k_cat",
            ]
            prev_counts = None
            for base_sql in overlap_cases:
                sql = f"{base_sql} ORDER BY c DESC LIMIT 10"
                rows, _, _ = _run_checked(
                    gpu_conn,
                    cpu_conn,
                    sql,
                    ordered=False,
                    expect_tier="fused",
                    expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                    expect_resident_gt0=True,
                    expect_zero_fallback=True,
                )
                exp_top = cpu_conn.execute(sql).fetchall()
                full_map = {r[0]: r[1] for r in cpu_conn.execute(base_sql).fetchall()}
                counts = [r[1] for r in rows]
                assert counts == [r[1] for r in exp_top]
                assert len({r[0] for r in rows}) == len(rows)
                for k0, cnt in rows:
                    assert full_map[k0] == cnt
                assert counts != prev_counts, "Consecutive overlapping predicates returned identical counts!"
                prev_counts = counts

            # 3. Point select inside partial final RG 2 (size 54240 != 122880) and empty gap
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT rid, k_rg, s_key FROM synth_pruner WHERE k_rg = 499999",
                db_path=db_path,
                expect_tier="fused",
                expect_family=("tcr_expression_get", "point_select_fixed", "tcr_filtered_scan"),
                expect_resident_gt0=True,
                expect_zero_fallback=True,
            )
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT rid, k_rg FROM synth_pruner WHERE k_rg = 150000",
                db_path=db_path,
                expect_tier="fused",
                expect_family=("tcr_expression_get", "point_select_fixed", "tcr_filtered_scan"),
                expect_resident_gt0=True,
                expect_zero_fallback=True,
            )

            # 4. IS NULL on an all-NULL RowGroup (NEVER falsely pruned!) + IS NOT NULL
            is_null_cnt, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT COUNT(*) FROM synth_pruner WHERE col_rg1_all_null IS NULL",
                db_path=db_path,
                expect_tier=("fused", "tcr_pipeline"),
                expect_zero_fallback=True,
            )
            assert is_null_cnt == [(122880,)]

            is_not_null_cnt, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT COUNT(*) FROM synth_pruner WHERE col_rg1_all_null IS NOT NULL",
                db_path=db_path,
                expect_tier=("fused", "tcr_pipeline"),
                expect_zero_fallback=True,
            )
            assert is_not_null_cnt == [(177120,)]

            sub_null_rows, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT k_cat, COUNT(*) AS c FROM synth_pruner "
                "WHERE col_rg1_all_null IS NULL GROUP BY k_cat HAVING COUNT(*) > 0 ORDER BY k_cat",
                db_path=db_path,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            assert sum(r[1] for r in sub_null_rows) == 122880

            sub_notnull_rows, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT k_cat, COUNT(*) AS c FROM synth_pruner "
                "WHERE col_rg1_all_null IS NOT NULL GROUP BY k_cat HAVING COUNT(*) > 0 ORDER BY k_cat",
                db_path=db_path,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            assert sum(r[1] for r in sub_notnull_rows) == 177120

            # 5. OR predicates: equality-OR + range-OR + cross-column OR
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT k_cat, COUNT(*) AS c FROM synth_pruner "
                "WHERE k_rg = 500 OR k_rg = 450000 "
                "GROUP BY k_cat ORDER BY c DESC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT COUNT(*) FROM synth_pruner WHERE k_rg < 1000 OR k_rg > 495000",
                db_path=db_path,
                expect_tier=("fused", "tcr_pipeline", "duckdb_fallback"),
                expect_zero_fallback=True,
            )
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT COUNT(*) FROM synth_pruner WHERE k_rg < 500 OR col_rg1_all_null IS NULL",
                db_path=db_path,
                expect_tier=("fused", "tcr_pipeline", "duckdb_fallback"),
                expect_zero_fallback=True,
            )

            # 6. Top-K with cross-RG boundary ties (ORDER BY ts, s LIMIT 10)
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT ts_tie, s_tie FROM synth_pruner "
                "WHERE s_tie <> '' ORDER BY ts_tie ASC, s_tie ASC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=("sort_v2_topn", "filtered_order_topn"),
                expect_zero_fallback=True,
            )
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT ts_tie, s_tie FROM synth_pruner "
                "WHERE s_tie <> '' ORDER BY ts_tie ASC, s_tie DESC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=("sort_v2_topn", "filtered_order_topn"),
                expect_zero_fallback=True,
            )
            # DESC Top-K over partial final RG 2 (54240 rows)
            _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT rid, ts_sorted, s_key FROM synth_pruner "
                "WHERE s_key <> '' ORDER BY ts_sorted DESC LIMIT 10",
                db_path=db_path,
                expect_tier="fused",
                expect_family=("sort_v2_topn", "filtered_order_topn", "hash_join_semi_bloom", "hash_join_smem_broadcast"),
                expect_zero_fallback=True,
            )
    finally:
        cpu_conn.close()


# =============================================================================
# Item 4: Unordered GROUP BY ... LIMIT K [OFFSET M] Exactness
# =============================================================================


def test_item4_unordered_group_by_limit_exactness(tmp_path: Path):
    """Verify 2-pass exact global counts, NULL seeds, string-only keys, agg-free early-stop, and ORDER BY/HAVING guards."""

    db_path = tmp_path / "edge_unord_limit.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        # 300,000 rows (3 RGs): keys from RG 0 recur in RG 1 and RG 2!
        # i = 0 produces k_recur = NULL so NULL is guaranteed to appear in the first 10 seeds.
        builder.execute(
            """
            CREATE TABLE synth_unord AS
            SELECT
                CASE WHEN i % 20 = 0 THEN NULL::BIGINT ELSE (i % 17)::BIGINT END AS k_recur,
                -- RG 0 & RG 2 share keys [0..14]; RG 1 has disjoint keys [100000..100019] -> Pass 2 prunes RG 1!
                CASE
                    WHEN i BETWEEN 122880 AND 245759 THEN (100000 + (i % 20))::BIGINT
                    ELSE (i % 15)::BIGINT
                END AS k_sparse_recur,
                CASE
                    WHEN i % 30 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN ''
                    ELSE 'sg-' || ((i % 23)::VARCHAR)
                END AS s_recur
            FROM range(300000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    cpu_conn = tqex.connect(db_path, mode="duckdb", read_only=True)
    try:
        full_ks = {
            (r[0], r[1]): r[2]
            for r in cpu_conn.execute(
                "SELECT k_recur, s_recur, COUNT(*) FROM synth_unord GROUP BY k_recur, s_recur"
            ).fetchall()
        }
        full_sparse = {
            (r[0], r[1]): r[2]
            for r in cpu_conn.execute(
                "SELECT k_sparse_recur, s_recur, COUNT(*) FROM synth_unord GROUP BY k_sparse_recur, s_recur"
            ).fetchall()
        }
        full_str = {
            r[0]: r[1]
            for r in cpu_conn.execute(
                "SELECT s_recur, COUNT(*) FROM synth_unord GROUP BY s_recur"
            ).fetchall()
        }
        full_k_only = {
            r[0]
            for r in cpu_conn.execute("SELECT DISTINCT k_recur FROM synth_unord").fetchall()
        }

        with tqex.connect(
            db_path,
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            # 1. GROUP BY k, s LIMIT 10 (including NULL fixed-key seed recurring in RG 1 & RG 2!)
            rows_ks, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT k_recur, s_recur, COUNT(*) FROM synth_unord GROUP BY k_recur, s_recur LIMIT 10",
                ordered=False,
                expect_tier="fused",
                expect_family="grouped_agg_unordered_limit",
                expect_zero_fallback=True,
            )
            assert len(rows_ks) == 10
            assert len({(r[0], r[1]) for r in rows_ks}) == 10
            assert any(r[0] is None for r in rows_ks), (
                f"Expected NULL fixed-key seed in first 10 groups, got {rows_ks}"
            )
            for k_val, s_val, cnt in rows_ks:
                assert full_ks[(k_val, s_val)] == cnt, (
                    f"Global COUNT(*) mismatch for ({k_val!r}, {s_val!r}): {cnt} != {full_ks[(k_val, s_val)]}"
                )

            # 2. GROUP BY k, s LIMIT 10 OFFSET 3
            rows_off, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT k_recur, s_recur, COUNT(*) FROM synth_unord GROUP BY k_recur, s_recur LIMIT 10 OFFSET 3",
                ordered=False,
                expect_tier="fused",
                expect_family="grouped_agg_unordered_limit",
                expect_zero_fallback=True,
            )
            assert len(rows_off) == 10
            assert len({(r[0], r[1]) for r in rows_off}) == 10
            for k_val, s_val, cnt in rows_off:
                assert full_ks[(k_val, s_val)] == cnt

            # 3. 1-key string-only GROUP BY s LIMIT 10
            rows_str, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT s_recur, COUNT(*) FROM synth_unord GROUP BY s_recur LIMIT 10",
                ordered=False,
                expect_tier="fused",
                expect_family="grouped_agg_unordered_limit",
                expect_zero_fallback=True,
            )
            assert len(rows_str) == 10
            assert len({r[0] for r in rows_str}) == 10
            for s_val, cnt in rows_str:
                assert full_str[s_val] == cnt

            # 4. Sparse recurring key (RG 0 + RG 2 exact global sum!)
            rows_sp, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT k_sparse_recur, s_recur, COUNT(*) FROM synth_unord "
                "GROUP BY k_sparse_recur, s_recur LIMIT 8",
                ordered=False,
                expect_tier="fused",
                expect_family="grouped_agg_unordered_limit",
                expect_zero_fallback=True,
            )
            assert len(rows_sp) == 8
            assert len({(r[0], r[1]) for r in rows_sp}) == 8
            for k_val, s_val, cnt in rows_sp:
                assert full_sparse[(k_val, s_val)] == cnt

            # 5. Aggregate-free: SELECT DISTINCT k, s LIMIT 10 OFFSET 3
            rows_dist_ks, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT DISTINCT k_recur, s_recur FROM synth_unord LIMIT 10 OFFSET 3",
                ordered=False,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            assert len(rows_dist_ks) == 10
            assert len({(r[0], r[1]) for r in rows_dist_ks}) == 10
            for r in rows_dist_ks:
                assert (r[0], r[1]) in full_ks

            # 6. Aggregate-free: fixed-only SELECT DISTINCT k LIMIT 10
            rows_dist_k, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT DISTINCT k_recur FROM synth_unord LIMIT 10",
                ordered=False,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            assert len(rows_dist_k) == 10
            assert len({r[0] for r in rows_dist_k}) == 10
            for r in rows_dist_k:
                assert r[0] in full_k_only

            # 7. Aggregate-free: GROUP BY k, s LIMIT 10 without aggregates
            rows_aggfree, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                "SELECT k_recur, s_recur FROM synth_unord GROUP BY k_recur, s_recur LIMIT 10",
                ordered=False,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            assert len(rows_aggfree) == 10
            assert len({(r[0], r[1]) for r in rows_aggfree}) == 10
            for r in rows_aggfree:
                assert (r[0], r[1]) in full_ks

            # 8. Non-triggering guard: ORDER BY must return exact global Top-K!
            ord_sql = (
                "SELECT k_recur, s_recur, COUNT(*) AS c FROM synth_unord "
                "GROUP BY k_recur, s_recur ORDER BY c DESC LIMIT 10"
            )
            ord_rows, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                ord_sql,
                ordered=False,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            exp_ord = cpu_conn.execute(ord_sql).fetchall()
            assert [r[2] for r in ord_rows] == [r[2] for r in exp_ord]
            assert len({(r[0], r[1]) for r in ord_rows}) == 10
            for k_val, s_val, cnt in ord_rows:
                assert full_ks[(k_val, s_val)] == cnt

            # 9. Non-triggering guard: HAVING must filter groups accurately!
            hav_sql = (
                "SELECT k_recur, COUNT(*) AS c FROM synth_unord "
                "GROUP BY k_recur HAVING COUNT(*) > 16000 LIMIT 10"
            )
            hav_rows, _, _ = _run_checked(
                gpu_conn,
                cpu_conn,
                hav_sql,
                ordered=False,
                expect_tier="fused",
                expect_family=UNIFIED_GROUPED_AGG_FAMILIES,
                expect_zero_fallback=True,
            )
            full_k_counts = {
                r[0]: r[1]
                for r in cpu_conn.execute(
                    "SELECT k_recur, COUNT(*) FROM synth_unord GROUP BY k_recur HAVING COUNT(*) > 16000"
                ).fetchall()
            }
            assert len(hav_rows) == min(10, len(full_k_counts))
            for k_val, cnt in hav_rows:
                assert cnt > 16000
                assert full_k_counts[k_val] == cnt
    finally:
        cpu_conn.close()


# =============================================================================
# Item 5: 4-Way Concurrent Multi-Threaded Execution (parallel=4)
# =============================================================================


def test_item5_concurrent_four_way_execution(tmp_path: Path):
    """Spawn 4 concurrent threads executing mixed compressed/sparse/subtree queries over one shared connection."""

    db_path = tmp_path / "edge_concurrent.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        builder.execute(
            """
            CREATE TABLE synth_conc AS
            SELECT
                i::BIGINT AS rid,
                (i // 1000)::INTEGER AS c_rle,
                (i % 25)::INTEGER AS k_cat,
                (i % 13)::SMALLINT AS pk0,
                (i % 19)::INTEGER AS pk1,
                ((i % 200) - 100)::SMALLINT AS psum,
                ((i % 150) - 50)::SMALLINT AS pavg,
                CASE
                    WHEN i < 122880 THEN i::INTEGER
                    WHEN i < 245760 THEN (i + 100000)::INTEGER
                    ELSE (i + 200000)::INTEGER
                END AS k_rg,
                (TIMESTAMP '2025-02-01 00:00:00' + INTERVAL (i) SECOND) AS ts_col,
                CASE
                    WHEN i % 10 = 0 THEN ''
                    ELSE 'cat-' || ((i % 29)::VARCHAR)
                END AS s_dict,
                'https://conc.example.org/item/' || lpad(i::VARCHAR, 7, '0') || '/data' AS s_fsst
            FROM range(300000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    workload: list[tuple[str, bool]] = [
        ("SELECT SUM(c_rle), COUNT(c_rle) FROM synth_conc", True),
        ("SELECT COUNT(*) FROM synth_conc WHERE s_fsst LIKE '%/item/001%'", True),
        ("SELECT k_cat, AVG(STRLEN(s_fsst)), COUNT(*) FROM synth_conc WHERE s_fsst <> '' GROUP BY k_cat HAVING COUNT(*) > 100 ORDER BY 2 DESC LIMIT 10", True),
        ("SELECT k_cat, s_dict, COUNT(*) AS c FROM synth_conc WHERE k_rg >= 230000 AND k_rg <= 240000 AND s_dict <> '' GROUP BY k_cat, s_dict ORDER BY c DESC LIMIT 10", False),
        ("SELECT rid, ts_col, s_dict FROM synth_conc WHERE s_dict <> '' ORDER BY ts_col DESC LIMIT 10", True),
        ("SELECT rid, k_rg, s_dict FROM synth_conc WHERE k_rg = 450000", True),
        ("SELECT pk0, pk1, COUNT(*) AS c, SUM(psum), AVG(pavg) FROM synth_conc WHERE s_dict <> '' GROUP BY pk0, pk1 ORDER BY c DESC LIMIT 10", False),
        ("SELECT k_cat, COUNT(*) AS c, SUM(c_rle), COUNT(DISTINCT pk1) FROM synth_conc GROUP BY k_cat HAVING COUNT(*) > 100 ORDER BY k_cat LIMIT 15", True),
    ]

    cpu_conn = tqex.connect(db_path, mode="duckdb", read_only=True)
    try:
        expected_map = {sql: cpu_conn.execute(sql).fetchall() for sql, _ in workload}
    finally:
        cpu_conn.close()

    barrier = threading.Barrier(4)
    errors: list[str] = []
    err_lock = threading.Lock()

    with tqex.connect(
        db_path,
        mode="auto",
        device=_GPU_DEVICE,
        read_only=True,
    ) as shared_conn:
        shared_conn.execute("SET tqex_execution_cache=false")

        def worker(tid: int) -> None:
            cur = shared_conn.cursor()
            try:
                cur.execute("SET tqex_execution_cache=false")
                barrier.wait(timeout=15.0)
                for round_idx in range(3):
                    for step in range(len(workload)):
                        sql, ordered = workload[(step + tid * 2 + round_idx) % len(workload)]
                        actual = cur.execute(sql).fetchall()
                        expected = expected_map[sql]
                        if ordered:
                            if not _rows_equal(actual, expected):
                                ok, reason = compare_query_results(actual, expected, sql, db_path=db_path)
                                if not ok:
                                    raise AssertionError(
                                        f"Thread {tid} round {round_idx} mismatch ({reason}) on {sql}: "
                                        f"act={actual[:3]} exp={expected[:3]}"
                                    )
                        else:
                            if len(actual) != len(expected):
                                raise AssertionError(
                                    f"Thread {tid} round {round_idx} row count mismatch on {sql}: "
                                    f"{len(actual)} != {len(expected)}"
                                )
                            # Verify tie-invariant count column ordering
                            cnt_col = 2
                            if [r[cnt_col] for r in actual] != [r[cnt_col] for r in expected]:
                                raise AssertionError(
                                    f"Thread {tid} round {round_idx} count mismatch on {sql}: "
                                    f"act={actual[:3]} exp={expected[:3]}"
                                )
            except Exception as exc:
                with err_lock:
                    errors.append(f"worker-{tid}: {type(exc).__name__}: {exc}")
            finally:
                cur.close()

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=60.0)
            assert not th.is_alive(), f"Concurrent worker thread {th.name} deadlocked!"

        assert not errors, "4-way concurrency failures:\n" + "\n".join(errors)

        # Verify shared store stats remain healthy after 4-way parallel workload.
        post_stats = _fetch_storage_stats(shared_conn)
        assert post_stats["resident_bytes"] > 0


# =============================================================================
# Item 6: Tight VRAM Budget LRU Eviction Stress (256 MiB)
# =============================================================================


def test_item6_tight_vram_budget_lru_eviction(tmp_path: Path):
    """Run an isolated subprocess under TQEX_GPU_STORE_BUDGET_BYTES=268435456 touching >400 MiB."""

    db_path = tmp_path / "edge_eviction.duckdb"
    builder = duckdb.connect(str(db_path), config={"threads": str(DUCKDB_BUILD_THREADS)})
    try:
        # 1,000,000 rows:
        #   6 wide 64-byte string columns (~41 MiB each compressed/in-block = ~246 MiB)
        # + 6 high-entropy uncompressed BIGINT columns (~8 MiB each = ~48 MiB)
        # + pair-agg / subtree / sparse-RG columns + reload after eviction (>400 MiB total touched!)
        builder.execute(
            """
            CREATE TABLE synth_evict AS
            SELECT
                (i % 25)::INTEGER AS k_cat,
                (i % 13)::SMALLINT AS pk0,
                (i % 19)::INTEGER AS pk1,
                ((i % 200) - 100)::SMALLINT AS psum,
                ((i % 150) - 50)::SMALLINT AS pavg,
                CASE
                    WHEN i < 122880 THEN i::INTEGER
                    WHEN i < 245760 THEN (i + 100000)::INTEGER
                    ELSE (i + 200000)::INTEGER
                END AS k_rg,
                CAST(hash(i) >> 1 AS BIGINT) AS f0,
                CAST(hash(i + 1000000) >> 1 AS BIGINT) AS f1,
                CAST(hash(i + 2000000) >> 1 AS BIGINT) AS f2,
                CAST(hash(i + 3000000) >> 1 AS BIGINT) AS f3,
                CAST(hash(i + 4000000) >> 1 AS BIGINT) AS f4,
                CAST(hash(i + 5000000) >> 1 AS BIGINT) AS f5,
                md5(i::VARCHAR) || md5((i + 1)::VARCHAR) AS s0,
                md5((i + 1000000)::VARCHAR) || md5((i + 1000001)::VARCHAR) AS s1,
                md5((i + 2000000)::VARCHAR) || md5((i + 2000001)::VARCHAR) AS s2,
                md5((i + 3000000)::VARCHAR) || md5((i + 3000001)::VARCHAR) AS s3,
                md5((i + 4000000)::VARCHAR) || md5((i + 4000001)::VARCHAR) AS s4,
                md5((i + 5000000)::VARCHAR) || md5((i + 5000001)::VARCHAR) AS s5,
                md5((i + 6000000)::VARCHAR) || md5((i + 6000001)::VARCHAR) AS s6,
                md5((i + 7000000)::VARCHAR) || md5((i + 7000001)::VARCHAR) AS s7
            FROM range(1000000) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        builder.close()

    child_code = """
import json, math, os, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import tqex

db_path = Path(sys.argv[2])
device = sys.argv[3]
budget = int(os.environ["TQEX_GPU_STORE_BUDGET_BYTES"])

queries = [
    # 8 wide COL_VARCHAR_NATIVE_COMP columns (~41 MiB each -> ~328 MiB)
    ("s0_like", "SELECT COUNT(*) FROM synth_evict WHERE s0 LIKE '%ab%'", True),
    ("s1_like", "SELECT COUNT(*) FROM synth_evict WHERE s1 LIKE '%cd%'", True),
    ("s2_like", "SELECT COUNT(*) FROM synth_evict WHERE s2 LIKE '%ef%'", True),
    ("s3_like", "SELECT COUNT(*) FROM synth_evict WHERE s3 LIKE '%12%'", True),
    ("s4_like", "SELECT COUNT(*) FROM synth_evict WHERE s4 LIKE '%34%'", True),
    ("s5_like", "SELECT COUNT(*) FROM synth_evict WHERE s5 LIKE '%56%'", True),
    ("s6_like", "SELECT COUNT(*) FROM synth_evict WHERE s6 LIKE '%78%'", True),
    ("s7_like", "SELECT COUNT(*) FROM synth_evict WHERE s7 LIKE '%90%'", True),
    # 6 uncompressed COL_FIXED_COMP columns (~48 MiB)
    ("f01_sum", "SELECT SUM(f0), SUM(f1) FROM synth_evict", True),
    ("f23_sum", "SELECT SUM(f2), SUM(f3) FROM synth_evict", True),
    ("f45_sum", "SELECT SUM(f4), SUM(f5) FROM synth_evict", True),
    # Sparse RG slices
    ("sparse_rg0", "SELECT k_cat, s0, COUNT(*) AS c FROM synth_evict WHERE k_rg >= 1000 AND k_rg <= 5000 GROUP BY k_cat, s0 ORDER BY c DESC LIMIT 5", False),
    ("sparse_rg2", "SELECT k_cat, s1, COUNT(*) AS c FROM synth_evict WHERE k_rg >= 450000 AND k_rg <= 460000 GROUP BY k_cat, s1 ORDER BY c DESC LIMIT 5", False),
    # Tier-B multi-column subtree & pair agg (materializing lazy_flat or streaming under tight budget!)
    ("subtree_multi", "SELECT k_cat, COUNT(*) AS c, SUM(f0), SUM(f1), SUM(f2), SUM(f3) FROM synth_evict GROUP BY k_cat HAVING COUNT(*) > 10 ORDER BY k_cat LIMIT 10", True),
    ("pair_heavy", "SELECT pk0, pk1, COUNT(*) AS c, SUM(psum), AVG(pavg) FROM synth_evict WHERE s0 <> '' GROUP BY pk0, pk1 ORDER BY c DESC LIMIT 10", False),
    # Reload previously evicted string & fixed columns to prove 0 UAF/OOM
    ("s0_reload", "SELECT COUNT(*) FROM synth_evict WHERE s0 LIKE '%ab%'", True),
    ("s1_reload", "SELECT COUNT(*) FROM synth_evict WHERE s1 LIKE '%cd%'", True),
    ("f0_reload", "SELECT SUM(f0), COUNT(f0) FROM synth_evict", True),
]

def rows_eq(a, b):
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False
        for x, y in zip(ra, rb):
            if isinstance(x, float) and isinstance(y, float):
                if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9):
                    return False
            elif x != y:
                return False
    return True

cpu = tqex.connect(db_path, mode="duckdb", read_only=True)
records = []
try:
    with tqex.connect(db_path, mode="auto", device=device, read_only=True) as gpu:
        gpu.execute("SET tqex_execution_cache=false")
        for name, sql, ordered in queries:
            exp = cpu.execute(sql).fetchall()
            act = gpu.execute(sql).fetchall()
            st_before = gpu.status()
            row = gpu.execute("SELECT * FROM tqex_storage_stats()").fetchone()
            sstats = dict(zip((d[0] for d in gpu.description), row))
            st_after = gpu.status()
            assert len(st_before) == 73, f"bad status len {len(st_before)}"
            assert "physical_variant" in st_before, f"missing physical_variant in {name}"
            assert st_before == st_after, f"tqex_storage_stats mutated status on {name}"
            if ordered:
                assert rows_eq(act, exp), f"mismatch on {name}: act={act[:3]} exp={exp[:3]}"
            else:
                assert len(act) == len(exp), f"len mismatch on {name}"
                assert [r[2] for r in act] == [r[2] for r in exp], f"count mismatch on {name}"
            assert sstats["resident_bytes"] <= budget, (
                f"resident_bytes {sstats['resident_bytes']} exceeded budget {budget} on {name}"
            )
            records.append({
                "name": name,
                "tier": st_before["kernel_tier"],
                "family": st_before["operator_family"],
                "layout": sstats["col_layout"],
                "eviction_count": sstats["eviction_count"],
                "resident_bytes": sstats["resident_bytes"],
            })
finally:
    cpu.close()

print(json.dumps({
    "budget": budget,
    "max_resident_bytes": max(r["resident_bytes"] for r in records),
    "final_eviction_count": records[-1]["eviction_count"],
    "records": records,
}))
"""

    env = os.environ.copy()
    env["TQEX_GPU_STORE_BUDGET_BYTES"] = str(EVICTION_BUDGET_BYTES)
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(PROJECT_ROOT), str(db_path), _GPU_DEVICE],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"Eviction stress subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["final_eviction_count"] > 0, (
        f"Expected eviction_count > 0 under 256 MiB budget, got {summary}"
    )
    assert summary["max_resident_bytes"] <= EVICTION_BUDGET_BYTES, (
        f"resident_bytes exceeded 256 MiB budget: {summary}"
    )
    assert all(r["tier"] == "fused" for r in summary["records"]), summary["records"]
    families = {r["family"] for r in summary["records"]}
    assert "ungrouped_fixed_aggregate" in families
    assert "grouped_agg_bloom_topk" in families
    assert families & {
        "grouped_fixed_count_topn",
        "grouped_agg_smem_spill",
        "tcr_grouped_aggregate_scan",
        "grouped_pair_heavy_agg",
    }, f"Expected unified grouped-agg family in eviction workload, got {families}"


def test_item7_dict_fsst_storage_latest_gpu_execution(tmp_path: Path):
    """Verify DuckDB 1.3.0 storage_compatibility_version='latest' (COMPRESSION_DICT_FSST)
    across all 3 modes (DICTIONARY, DICT_FSST, FSST_ONLY), NULLs, empty strings, UTF-8,
    per-dict-entry lazy hash index, and parallel RowGroupPruner with 0 CPU/segment fallbacks.
    """

    db_path = tmp_path / "synth_dict_fsst_latest.duckdb"
    con = duckdb.connect(
        str(db_path),
        config={
            "threads": str(DUCKDB_BUILD_THREADS),
            "storage_compatibility_version": "latest",
        },
    )
    try:
        con.execute(
            """
            CREATE TABLE synth_df (
                rg_key INTEGER NOT NULL,
                grp_id INTEGER NOT NULL,
                user_id BIGINT NOT NULL,
                s_dict VARCHAR,
                s_dict_fsst VARCHAR,
                s_fsst_only VARCHAR NOT NULL
            )
            """
        )
        # 300,000 rows (~3 RowGroups):
        # - s_dict: low-cardinality strings + NULL + '' -> DICT_FSST mode 0 (DICTIONARY)
        # - s_dict_fsst: medium-cardinality repeated URLs + UTF-8 + NULL + '' -> mode 1 (DICT_FSST)
        # - s_fsst_only: all-unique non-NULL long URLs -> mode 2 (FSST_ONLY)
        con.execute(
            """
            INSERT INTO synth_df
            SELECT
                i AS rg_key,
                CAST(i % 97 AS INTEGER) AS grp_id,
                CAST((i * 2654435761) % 50000 AS BIGINT) AS user_id,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 29 = 0 THEN ''
                    ELSE 'cat-' || CAST(i % 17 AS VARCHAR)
                END AS s_dict,
                CASE
                    WHEN i % 53 = 0 THEN NULL
                    WHEN i % 37 = 0 THEN ''
                    WHEN i % 19 = 0 THEN 'https://www.example-' || CAST(i % 400 AS VARCHAR)
                                         || '.org/路径/测试/item/' || CAST(i % 1200 AS VARCHAR)
                    ELSE 'https://host-' || CAST(i % 250 AS VARCHAR)
                         || '.service.internal/api/v2/resource/' || CAST(i % 1500 AS VARCHAR)
                         || '?q=alpha_beta_gamma&tok=' || CAST(i % 900 AS VARCHAR)
                END AS s_dict_fsst,
                'https://unique-' || CAST(i % 500 AS VARCHAR)
                    || '.cdn.example.net/static/assets/bundles/chunk-'
                    || printf('%08d', i) || '/payload_segment_data.json' AS s_fsst_only
            FROM range(300000) t(i)
            """
        )
        con.execute("CHECKPOINT")
        storage_rows = con.execute(
            """
            SELECT column_name, compression, COUNT(*)
            FROM pragma_storage_info('synth_df')
            WHERE segment_type = 'VARCHAR'
            GROUP BY column_name, compression
            """
        ).fetchall()
    finally:
        con.close()

    compressions_by_col: dict[str, set[str]] = {}
    for col_name, comp, _cnt in storage_rows:
        compressions_by_col.setdefault(str(col_name), set()).add(str(comp))
    assert "DICT_FSST" in compressions_by_col.get("s_dict", set()) or "Dictionary" in compressions_by_col.get("s_dict", set()), storage_rows
    assert "DICT_FSST" in compressions_by_col.get("s_dict_fsst", set()), storage_rows
    assert "DICT_FSST" in compressions_by_col.get("s_fsst_only", set()), storage_rows

    test_queries = [
        ("df_like_mode0", "SELECT COUNT(*) FROM synth_df WHERE s_dict LIKE '%cat-1%'"),
        ("df_like_mode1", "SELECT COUNT(*) FROM synth_df WHERE s_dict_fsst LIKE '%host-4%'"),
        ("df_not_like_mode1", "SELECT COUNT(*) FROM synth_df WHERE s_dict_fsst NOT LIKE '%example%'"),
        ("df_like_mode2", "SELECT COUNT(*) FROM synth_df WHERE s_fsst_only LIKE '%chunk-001%'"),
        ("df_distinct_mode1", "SELECT COUNT(DISTINCT s_dict_fsst) FROM synth_df"),
        ("df_distinct_mode2", "SELECT COUNT(DISTINCT s_fsst_only) FROM synth_df"),
        (
            "df_count_topn_mode1",
            "SELECT s_dict_fsst, COUNT(*) AS c FROM synth_df "
            "WHERE s_dict_fsst <> '' GROUP BY s_dict_fsst ORDER BY c DESC, s_dict_fsst ASC LIMIT 10",
        ),
        (
            "df_key_agg_host_mode1",
            "SELECT REGEXP_REPLACE(s_dict_fsst, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') AS k, "
            "AVG(STRLEN(s_dict_fsst)) AS l, COUNT(*) AS c, MIN(s_dict_fsst) "
            "FROM synth_df WHERE s_dict_fsst <> '' "
            "GROUP BY k HAVING COUNT(*) > 500 ORDER BY l DESC, k ASC LIMIT 15",
        ),
        (
            "df_utf8_len_mode1",
            "SELECT grp_id, AVG(LENGTH(s_dict_fsst)) AS l, COUNT(*) AS c "
            "FROM synth_df WHERE s_dict_fsst <> '' "
            "GROUP BY grp_id ORDER BY c DESC, grp_id ASC LIMIT 10",
        ),
        (
            "df_str_dist_mode1",
            "SELECT s_dict_fsst, COUNT(DISTINCT user_id) AS u "
            "FROM synth_df WHERE s_dict_fsst <> '' "
            "GROUP BY s_dict_fsst ORDER BY u DESC, s_dict_fsst ASC LIMIT 10",
        ),
        (
            "df_sparse_rg_pruned",
            "SELECT s_dict_fsst, COUNT(*) AS c FROM synth_df "
            "WHERE rg_key >= 250000 AND rg_key < 260000 AND s_dict_fsst <> '' "
            "GROUP BY s_dict_fsst ORDER BY c DESC, s_dict_fsst ASC LIMIT 10",
        ),
    ]

    cpu = tqex.connect(str(db_path), mode="duckdb", read_only=True)
    expected: dict[str, list[tuple[Any, ...]]] = {}
    try:
        for name, sql in test_queries:
            expected[name] = cpu.execute(sql).fetchall()
    finally:
        cpu.close()

    with tqex.connect(str(db_path), mode="tqex-gpu", device=_GPU_DEVICE, read_only=True) as gpu:
        gpu.execute("SET tqex_execution_cache=false")
        total_comp_segs = 0
        for run_idx in range(3):
            for name, sql in test_queries:
                actual = gpu.execute(sql).fetchall()
                st = gpu.status()
                srow = gpu.execute("SELECT * FROM tqex_storage_stats()").fetchone()
                sstats = dict(zip((d[0] for d in gpu.description), srow))
                total_comp_segs += int(sstats["compressed_segs_loaded"])
                assert st["cpu_fallback_executions"] == 0, (
                    f"CPU fallback on {name} (run {run_idx}): {st}"
                )
                assert sstats["rg_scan_fallback_count"] == 0, (
                    f"Segment fallback on {name} (run {run_idx}): {sstats}"
                )
                assert sstats["compressed_segs_loaded"] > 0 or run_idx > 0 or name in ("df_sparse_rg_pruned", "df_not_like_mode1", "df_distinct_mode1", "df_distinct_mode2", "df_count_topn_mode1", "df_key_agg_host_mode1", "df_utf8_len_mode1", "df_str_dist_mode1"), (
                    f"Expected compressed segments loaded on {name}: {sstats}"
                )
                if not _rows_equal(actual, expected[name]):
                    ok, reason = compare_query_results(actual, expected[name], sql, db_path=db_path)
                    assert ok, (
                        f"Mismatch on {name} (run {run_idx}): {reason}\n"
                        f"act={actual[:3]}\nexp={expected[name][:3]}"
                    )
        final_srow = gpu.execute("SELECT * FROM tqex_storage_stats()").fetchone()
        final_sstats = dict(zip((d[0] for d in gpu.description), final_srow))
        assert total_comp_segs > 0, f"Expected compressed segments loaded, got {total_comp_segs}"
        assert final_sstats["rg_scan_fallback_count"] == 0, final_sstats
        assert final_sstats["resident_bytes"] > 0, final_sstats

