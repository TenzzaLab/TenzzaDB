# SPDX-License-Identifier: Apache-2.0
"""SQL + C ABI parity & concurrency suite for Gather 3-bug-chain fixes & GpuColumnStore shared_mutex:
  1. Non-null SQL queries (ORDER BY ... LIMIT K, joins, projections on .tzdb & DuckDB tables)
     genuinely execute null-free gather kernels with 0 fallbacks, 0 evictions, query_live_bytes == 0.
  2. Null-bearing & LEFT JOIN sentinel queries (allow_null_sentinel = true) emit exact SQL NULLs.
  3. Wide multi-column GatherTable (16 fixed + 4 VARCHAR columns) batches fixed gathers onto a
     single post-table stream fence and uses single-pass VARCHAR gather with 0 VRAM leaks.
  4. Multi-threaded concurrent GpuColumnStore read queries execute cleanly under std::shared_mutex.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import sys

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tenzza._probe import detect_gpu_device  # noqa: E402

ENGINE_LIB = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"

_GATHER_STATS_QUERY_PREFIX = 0x545A475300000000
_STAT_NULL_FREE_FIXED_LAUNCHES = 1
_STAT_NULL_FREE_COMP_LAUNCHES = 2
_STAT_NULL_FREE_STORE_FIXED_LAUNCHES = 3
_STAT_VARCHAR_STORE_META_PASSES = 5
_STAT_VARCHAR_STORE_MODE_B_FAST_COPIES = 6
_STAT_VARCHAR_FLAT_META_PASSES = 7
_STAT_VARCHAR_FLAT_MODE_B_FAST_COPIES = 8
_STAT_BATCH_ENQUEUES = 9
_STAT_BATCH_FLUSHES = 10


class _TenzzaColumnView(ctypes.Structure):
    _fields_ = [
        ("d_data", ctypes.c_void_p),
        ("d_offs", ctypes.c_void_p),
        ("d_lens", ctypes.c_void_p),
        ("d_valid_bits", ctypes.c_void_p),
        ("row_count", ctypes.c_uint64),
        ("byte_count", ctypes.c_uint64),
        ("dtype", ctypes.c_int32),
        ("storage_kind", ctypes.c_int32),
        ("has_nulls", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("store_table_hash", ctypes.c_uint64),
        ("store_table_rows", ctypes.c_uint64),
        ("store_col_idx", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
        ("d_indexed_row_ids", ctypes.c_void_p),
        ("indexed_allow_null_sentinel", ctypes.c_uint8),
        ("_pad3", ctypes.c_uint8 * 7),
        ("d_dict_codes", ctypes.c_void_p),
        ("dict_cardinality", ctypes.c_uint32),
        ("dict_is_canonical", ctypes.c_uint8),
        ("dict_is_sorted_lex", ctypes.c_uint8),
        ("nested_num_children", ctypes.c_uint16),
        ("nested_children", ctypes.c_void_p),
        ("d_dict_valid_bits", ctypes.c_void_p),
        ("fixed_vec_dim", ctypes.c_uint32),
        ("fixed_vec_elem_dtype", ctypes.c_int32),
        ("nested_schema_hash", ctypes.c_uint64),
        ("_reserved_m2", ctypes.c_uint64),
    ]


class _TenzzaMemoryArbitratorStats(ctypes.Structure):
    _fields_ = [
        ("total_vram_bytes", ctypes.c_uint64),
        ("effective_budget_bytes", ctypes.c_uint64),
        ("store_live_bytes", ctypes.c_uint64),
        ("store_pinned_bytes", ctypes.c_uint64),
        ("query_live_bytes", ctypes.c_uint64),
        ("query_peak_bytes", ctypes.c_uint64),
        ("query_pool_cached_bytes", ctypes.c_uint64),
        ("scratch_live_bytes", ctypes.c_uint64),
        ("host_spill_live_bytes", ctypes.c_uint64),
        ("host_spill_peak_bytes", ctypes.c_uint64),
        ("spill_out_bytes_total", ctypes.c_uint64),
        ("spill_in_bytes_total", ctypes.c_uint64),
        ("driver_alloc_count", ctypes.c_uint64),
        ("slab_reuse_count", ctypes.c_uint64),
        ("reclaim_tier1_count", ctypes.c_uint64),
        ("reclaim_tier2_count", ctypes.c_uint64),
        ("reclaim_tier3_spill_count", ctypes.c_uint64),
        ("unified_memory", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
    ]


def _load_engine_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(ENGINE_LIB))
    lib.tenzza_prim_gather.argtypes = [
        ctypes.POINTER(_TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.POINTER(_TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_prim_gather.restype = ctypes.c_int32
    lib.tenzza_mem_arbitrator_stats.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(_TenzzaMemoryArbitratorStats),
    ]
    lib.tenzza_mem_arbitrator_stats.restype = ctypes.c_int32
    return lib


def _gather_stat(lib: ctypes.CDLL, metric_id: int) -> int:
    src = _TenzzaColumnView(dtype=3, storage_kind=0, row_count=0)
    dst = _TenzzaColumnView(dtype=3, storage_kind=0, row_count=0)
    dst._reserved_m2 = _GATHER_STATS_QUERY_PREFIX | metric_id
    rc = lib.tenzza_prim_gather(ctypes.byref(src), None, 0, 0, ctypes.byref(dst), 0)
    assert rc == 0
    return int(dst._reserved_m2)


def _query_live_bytes(lib: ctypes.CDLL) -> int:
    stats = _TenzzaMemoryArbitratorStats()
    rc = lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(stats))
    assert rc == 0
    return int(stats.query_live_bytes)


def _assert_clean_gpu_exec(con, lib: ctypes.CDLL, evictions_before: int) -> None:
    st = tenzza.status(con)
    assert st["cpu_fallback_executions"] == 0, f"Unexpected CPU fallback: {st}"
    storage = tenzza.storage_stats(con)
    assert storage["eviction_count"] == evictions_before, (
        f"Unexpected eviction: before={evictions_before}, after={storage}"
    )
    assert _query_live_bytes(lib) == 0, "VRAM leak: query_live_bytes != 0"


def _build_wide_fixture_db(db_path: Path, n_rows: int = 80_000) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE wide_nonnull AS
            SELECT
                CAST(i AS BIGINT) AS k0,
                CAST((i * 17) % 10000 AS INTEGER) AS f1,
                CAST((i * 31) % 5000 AS INTEGER) AS f2,
                CAST((i * 7) % 120 AS SMALLINT) AS f3,
                CAST((i % 19) AS TINYINT) AS f4,
                CAST((i * 3) AS BIGINT) AS f5,
                CAST((i * 5) % 997 AS BIGINT) AS f6,
                CAST((i % 251) AS INTEGER) AS f7,
                CAST((i * 13) % 4093 AS INTEGER) AS f8,
                CAST(((i % 1000) * 0.5) AS DOUBLE) AS f9,
                CAST(((i % 500) * 0.25) AS FLOAT) AS f10,
                DATE '2024-01-01' + CAST((i % 365) AS INTEGER) AS f11,
                CAST((i % 2 = 0) AS BOOLEAN) AS f12,
                CAST((i * 11) % 8191 AS BIGINT) AS f13,
                CAST((i * 23) % 16381 AS INTEGER) AS f14,
                CAST((i * 29) % 32749 AS INTEGER) AS f15,
                CASE WHEN i % 13 = 0 THEN '' ELSE 'tag_' || CAST(i % 97 AS VARCHAR) END AS s0,
                'payload_long_prefix_' || CAST(i % 503 AS VARCHAR) || '_suffix_abcdef' AS s1,
                'utf8_\u4e2d\u6587_' || CAST(i % 211 AS VARCHAR) AS s2,
                CASE WHEN i % 5 = 0 THEN 'short' ELSE 'medium_length_string_' || CAST(i % 131 AS VARCHAR) END AS s3
            FROM range({n_rows}) t(i)
            """
        )
        con.execute(
            f"""
            CREATE TABLE wide_nullable AS
            SELECT
                CAST(i AS BIGINT) AS k0,
                CASE WHEN i % 7 = 0 THEN NULL ELSE CAST((i * 13) % 5000 AS INTEGER) END AS n1,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST((i * 3) AS BIGINT) END AS n2,
                CASE WHEN i % 9 = 0 THEN NULL ELSE CAST(((i % 300) * 0.5) AS DOUBLE) END AS n3,
                CASE
                    WHEN i % 5 = 0 THEN NULL
                    WHEN i % 8 = 0 THEN ''
                    ELSE 'null_str_' || CAST(i % 173 AS VARCHAR) || '_tail_0123456789'
                END AS ns0
            FROM range({n_rows}) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE dim_lookup AS
            SELECT
                CAST(i * 2 AS BIGINT) AS dk,
                CAST(i * 100 AS BIGINT) AS dval,
                CASE WHEN i % 4 = 0 THEN NULL ELSE 'dim_label_' || CAST(i % 64 AS VARCHAR) || '_ext' END AS dstr
            FROM range(25000) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _create_companion_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    """Create a 0-row DuckDB catalog shell matching ref_db schemas for companion .tzdb files."""
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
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
    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        for tbl, col_defs in schemas:
            shell.execute(f"CREATE TABLE {tbl} ({col_defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()


@pytest.mark.parametrize("disable_spec", [False, True])
def test_sql_null_free_wide_gather_and_left_join_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    db_path = tmp_path / f"gather_ds{int(disable_spec)}.db"
    tzdb_shell_dir = tmp_path / f"tzdb_shell_ds{int(disable_spec)}"
    tzdb_shell_dir.mkdir(parents=True, exist_ok=True)
    shell_nonnull_db = tzdb_shell_dir / "wide_nonnull.db"
    tzdb_nonnull = tzdb_shell_dir / "wide_nonnull.tzdb"
    shell_nullable_db = tzdb_shell_dir / "wide_nullable.db"
    tzdb_nullable = tzdb_shell_dir / "wide_nullable.tzdb"
    _build_wide_fixture_db(db_path, n_rows=60_000)
    _create_companion_shell_db(shell_nonnull_db, db_path, ["wide_nonnull"])
    _create_companion_shell_db(shell_nullable_db, db_path, ["wide_nullable"])

    q_wide_filter = """
        SELECT k0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15,
               s0, s1, s2, s3
        FROM wide_nonnull
        WHERE f1 > 2000 AND f3 < 100 AND k0 < 4000
    """
    q_wide_topn = """
        SELECT k0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15,
               s0, s1, s2, s3
        FROM wide_nonnull
        WHERE f1 > 2000 AND f3 < 100
        ORDER BY f2 DESC, k0 ASC
        LIMIT 250
    """
    # Exercises Mode B single-pass .tzdb VARCHAR gather when ORDER BY requires flat VARCHAR key.
    q_wide_topn_str_sort = """
        SELECT k0, f1, s0, s1, s2, s3
        FROM wide_nonnull
        WHERE f1 > 2000 AND f3 < 100
        ORDER BY s0 DESC, k0 ASC
        LIMIT 250
    """
    q_wide_distinct = """
        SELECT DISTINCT k0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15,
               s0, s1, s2, s3
        FROM wide_nonnull
        WHERE f1 > 2000 AND f3 < 100 AND k0 < 2000
    """
    q_inner_join = """
        SELECT w.k0, w.f1, w.f2, w.f3, w.f4, w.f5, w.f6, w.f7, w.f8, w.f9, w.f10, w.f11,
               w.f12, w.f13, w.f14, w.f15, w.s0, w.s1, w.s2, w.s3, d.dval
        FROM wide_nonnull w
        INNER JOIN dim_lookup d ON w.k0 = d.dk
        WHERE w.f1 < 1500
        ORDER BY w.k0 ASC
        LIMIT 300
    """
    q_left_join_duck = """
        SELECT w.k0, w.n1, w.n2, w.n3, w.ns0, d.dk, d.dval, d.dstr
        FROM wide_nullable w
        LEFT JOIN dim_lookup d ON w.k0 = d.dk
        WHERE w.k0 < 6000
        ORDER BY w.k0 ASC
        LIMIT 400
    """
    q_nullable_topn = """
        SELECT k0, n1, n2, n3, ns0
        FROM wide_nullable
        WHERE k0 < 6000
        ORDER BY k0 ASC
        LIMIT 400
    """

    ref_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        exp_wide_filter = sorted(ref_con.execute(q_wide_filter).fetchall())
        exp_wide_topn = ref_con.execute(q_wide_topn).fetchall()
        exp_wide_topn_str_sort = ref_con.execute(q_wide_topn_str_sort).fetchall()
        exp_wide_distinct = sorted(ref_con.execute(q_wide_distinct).fetchall())
        exp_inner_join = ref_con.execute(q_inner_join).fetchall()
        exp_lj = ref_con.execute(q_left_join_duck).fetchall()
        exp_nullable_topn = ref_con.execute(q_nullable_topn).fetchall()
    finally:
        ref_con.close()

    lib = _load_engine_lib()
    con = tenzza.connect(str(db_path), mode="gpu", device=device)
    try:
        if disable_spec:
            con.execute("SET tenzza_disable_specializations = true")
        else:
            con.execute("SET tenzza_disable_specializations = false")

        # Export companion .tzdb files for true GPU resident .tzdb execution.
        con.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'wide_nonnull', 'SELECT * FROM wide_nonnull', 'auto')",
            [str(tzdb_nonnull)],
        ).fetchall()
        con.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'wide_nullable', 'SELECT * FROM wide_nullable', 'auto')",
            [str(tzdb_nullable)],
        ).fetchall()

        evictions_before = int(tenzza.storage_stats(con)["eviction_count"])
        nf_before = (
            _gather_stat(lib, _STAT_NULL_FREE_FIXED_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_COMP_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_STORE_FIXED_LAUNCHES)
        )
        enq_before = _gather_stat(lib, _STAT_BATCH_ENQUEUES)
        fl_before = _gather_stat(lib, _STAT_BATCH_FLUSHES)

        # 1) Non-null wide 20-column (16 fixed + 4 VARCHAR) filtered projection, TopN & DISTINCT
        assert sorted(con.execute(q_wide_filter).fetchall()) == exp_wide_filter
        assert con.execute(q_wide_topn).fetchall() == exp_wide_topn
        assert sorted(con.execute(q_wide_distinct).fetchall()) == exp_wide_distinct
        _assert_clean_gpu_exec(con, lib, evictions_before)

        # 2) Non-null INNER JOIN projecting 16 fixed + 4 VARCHAR columns
        assert con.execute(q_inner_join).fetchall() == exp_inner_join
        _assert_clean_gpu_exec(con, lib, evictions_before)

        nf_after_duck = (
            _gather_stat(lib, _STAT_NULL_FREE_FIXED_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_COMP_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_STORE_FIXED_LAUNCHES)
        )
        enq_after_duck = _gather_stat(lib, _STAT_BATCH_ENQUEUES)
        fl_after_duck = _gather_stat(lib, _STAT_BATCH_FLUSHES)
        assert nf_after_duck > nf_before, (
            "Expected OP3 null-free fixed gather kernels to fire from DuckDB-backed SQL"
        )
        assert fl_after_duck > fl_before, (
            "Expected table-batched fixed gather flushes on wide 20-column table"
        )
        assert enq_after_duck - enq_before >= 16, (
            f"Expected >=16 fixed columns batched asynchronously, got {enq_after_duck - enq_before}"
        )
        assert (enq_after_duck - enq_before) >= 4 * (fl_after_duck - fl_before), (
            f"Expected multi-column batching ratio >= 4x, got enqueues={enq_after_duck - enq_before}, "
            f"flushes={fl_after_duck - fl_before}"
        )

        # 3) Null-bearing & LEFT JOIN sentinel queries (allow_null_sentinel = true) emit exact NULLs
        got_lj = con.execute(q_left_join_duck).fetchall()
        assert got_lj == exp_lj
        assert any(r[5] is None for r in got_lj), "Expected unmatched LEFT JOIN NULL sentinels"
        assert any(r[1] is None for r in got_lj), "Expected source NULLs preserved"
        assert any(r[4] is None for r in got_lj), "Expected source VARCHAR NULLs preserved"
        assert any(r[7] is None for r in got_lj), "Expected build VARCHAR NULLs preserved"
        _assert_clean_gpu_exec(con, lib, evictions_before)
    finally:
        con.close()

    # 4) Companion .tzdb non-null wide 20-column GPU resident execution
    tz_con = tenzza.connect(str(shell_nonnull_db), read_only=True, mode="gpu", device=device)
    try:
        if disable_spec:
            tz_con.execute("SET tenzza_disable_specializations = true")
        else:
            tz_con.execute("SET tenzza_disable_specializations = false")
        ev_tz = int(tenzza.storage_stats(tz_con)["eviction_count"])
        nf_tz_before = (
            _gather_stat(lib, _STAT_NULL_FREE_FIXED_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_COMP_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_STORE_FIXED_LAUNCHES)
        )
        enq_tz_before = _gather_stat(lib, _STAT_BATCH_ENQUEUES)
        fl_tz_before = _gather_stat(lib, _STAT_BATCH_FLUSHES)
        vs_fast_tz_before = _gather_stat(lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)
        assert sorted(tz_con.execute(q_wide_filter).fetchall()) == exp_wide_filter
        assert tz_con.execute(q_wide_topn).fetchall() == exp_wide_topn
        assert sorted(tz_con.execute(q_wide_distinct).fetchall()) == exp_wide_distinct
        assert tz_con.execute(q_wide_topn_str_sort).fetchall() == exp_wide_topn_str_sort
        _assert_clean_gpu_exec(tz_con, lib, ev_tz)
        nf_tz_after = (
            _gather_stat(lib, _STAT_NULL_FREE_FIXED_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_COMP_LAUNCHES)
            + _gather_stat(lib, _STAT_NULL_FREE_STORE_FIXED_LAUNCHES)
        )
        enq_tz_after = _gather_stat(lib, _STAT_BATCH_ENQUEUES)
        fl_tz_after = _gather_stat(lib, _STAT_BATCH_FLUSHES)
        vs_fast_tz_after = _gather_stat(lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)
        assert nf_tz_after > nf_tz_before, (
            "Expected OP3 null-free fixed gather kernels to fire on companion .tzdb SQL"
        )
        assert fl_tz_after > fl_tz_before, (
            "Expected table-batched fixed gather flushes on companion .tzdb wide table"
        )
        assert enq_tz_after - enq_tz_before >= 16, (
            f"Expected >=16 fixed columns batched on .tzdb, got {enq_tz_after - enq_tz_before}"
        )
        assert vs_fast_tz_after > vs_fast_tz_before, (
            "Expected Mode B single-pass VARCHAR fast copies on companion .tzdb SQL"
        )
    finally:
        tz_con.close()

    # 5) Companion .tzdb nullable table preserves exact SQL NULLs
    tz_null_con = tenzza.connect(str(shell_nullable_db), read_only=True, mode="gpu", device=device)
    try:
        if disable_spec:
            tz_null_con.execute("SET tenzza_disable_specializations = true")
        else:
            tz_null_con.execute("SET tenzza_disable_specializations = false")
        ev_tzn = int(tenzza.storage_stats(tz_null_con)["eviction_count"])
        got_tzn = tz_null_con.execute(q_nullable_topn).fetchall()
        assert got_tzn == exp_nullable_topn
        assert any(r[1] is None for r in got_tzn)
        assert any(r[4] is None for r in got_tzn)
        _assert_clean_gpu_exec(tz_null_con, lib, ev_tzn)

        # 6) Verify flat & store-ref VARCHAR single-pass Mode B counters advanced cleanly
        flat_meta = _gather_stat(lib, _STAT_VARCHAR_FLAT_META_PASSES)
        flat_fast = _gather_stat(lib, _STAT_VARCHAR_FLAT_MODE_B_FAST_COPIES)
        store_meta = _gather_stat(lib, _STAT_VARCHAR_STORE_META_PASSES)
        store_fast = _gather_stat(lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)
        assert (flat_meta + store_meta) > 0
        assert flat_fast <= flat_meta
        assert store_fast <= store_meta
    finally:
        tz_null_con.close()


@pytest.mark.parametrize("disable_spec", [False, True])
def test_concurrent_gpu_column_store_shared_mutex_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """Stress concurrent multi-threaded GpuColumnStore reads under std::shared_mutex."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    db_path = tmp_path / f"shared_mu_src_ds{int(disable_spec)}.db"
    shell_dir = tmp_path / f"shared_mu_tzdb_ds{int(disable_spec)}"
    shell_dir.mkdir(parents=True, exist_ok=True)
    shell_db = shell_dir / "wide_nonnull.db"
    tzdb_path = shell_dir / "wide_nonnull.tzdb"
    _build_wide_fixture_db(db_path, n_rows=50_000)
    _create_companion_shell_db(shell_db, db_path, ["wide_nonnull"])

    queries = [
        """
        SELECT f3, COUNT(*) AS c, SUM(f5) AS s
        FROM wide_nonnull
        WHERE f1 > 1000
        GROUP BY f3
        ORDER BY f3 ASC
        """,
        """
        SELECT k0, f1, f2, f5, f6, f9, s0, s1
        FROM wide_nonnull
        WHERE f4 < 10
        ORDER BY f2 DESC, k0 ASC
        LIMIT 100
        """,
        """
        SELECT s0, COUNT(*) AS c, MIN(f6) AS mn, MAX(f8) AS mx
        FROM wide_nonnull
        GROUP BY s0
        ORDER BY c DESC, s0 ASC
        LIMIT 30
        """,
        """
        SELECT k0 + 1 AS k0p, f7, f8, f13, f14, f15, s2, s3
        FROM wide_nonnull
        WHERE f7 >= 100 AND f12
        ORDER BY k0 DESC
        LIMIT 80
        """,
    ]

    ref_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected = [ref_con.execute(q).fetchall() for q in queries]
    finally:
        ref_con.close()

    lib = _load_engine_lib()
    # Export companion .tzdb and warm GpuColumnStore once before launching concurrent readers.
    setup_con = tenzza.connect(str(db_path), mode="gpu", device=device)
    try:
        setup_con.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'wide_nonnull', 'SELECT * FROM wide_nonnull', 'auto')",
            [str(tzdb_path)],
        ).fetchall()
    finally:
        setup_con.close()

    warm_con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        warm_con.execute("SELECT COUNT(*), SUM(f1), SUM(f5) FROM wide_nonnull").fetchall()
        evictions_before = int(tenzza.storage_stats(warm_con)["eviction_count"])
    finally:
        warm_con.close()

    def _worker(worker_id: int) -> None:
        wcon = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
        try:
            if disable_spec:
                wcon.execute("SET tenzza_disable_specializations = true")
            else:
                wcon.execute("SET tenzza_disable_specializations = false")
            for step in range(8):
                qidx = (worker_id + step) % len(queries)
                got = wcon.execute(queries[qidx]).fetchall()
                assert got == expected[qidx], f"Mismatch in worker={worker_id} step={step} qidx={qidx}"
                st = tenzza.status(wcon)
                assert st["cpu_fallback_executions"] == 0, f"Unexpected fallback: {st}"
        finally:
            wcon.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_worker, wid) for wid in range(8)]
        for fut in futs:
            fut.result()

    check_con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        storage = tenzza.storage_stats(check_con)
        assert storage["eviction_count"] == evictions_before, (
            f"Unexpected eviction during concurrent reads: before={evictions_before}, after={storage}"
        )
        assert storage["resident_bytes"] > 0
    finally:
        check_con.close()
    assert _query_live_bytes(lib) == 0


@pytest.mark.parametrize("disable_spec", [False, True])
def test_gather_table_over_64_fixed_columns_chunking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """Verify >64 fixed columns (72 fixed + 2 VARCHAR) chunk cleanly across kMaxBatchColumns=64."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    num_fixed = 72
    n_rows = 8_192
    db_path = tmp_path / f"wide72_ds{int(disable_spec)}.db"
    shell_dir = tmp_path / f"wide72_tzdb_ds{int(disable_spec)}"
    shell_dir.mkdir(parents=True, exist_ok=True)
    shell_db = shell_dir / "wide72.db"
    tzdb_path = shell_dir / "wide72.tzdb"

    # Mix integer/float/bool widths and put NULLs on chunk-boundary columns (0, 63, 64, 71).
    fixed_exprs: list[str] = []
    for c in range(num_fixed):
        if c in (0, 63, 64, 71):
            expr = f"CASE WHEN i % {5 + (c % 7)} = 0 THEN NULL ELSE CAST(i * {c + 1} AS BIGINT) END AS c{c}"
        elif c % 5 == 0:
            expr = f"CAST((i + {c}) % 100 AS TINYINT) AS c{c}"
        elif c % 5 == 1:
            expr = f"CAST((i * 3 + {c}) % 10000 AS SMALLINT) AS c{c}"
        elif c % 5 == 2:
            expr = f"CAST((i * 7 + {c}) % 100000 AS INTEGER) AS c{c}"
        elif c % 5 == 3:
            expr = f"CAST(((i + {c}) % 500) * 0.25 AS DOUBLE) AS c{c}"
        else:
            expr = f"CAST((i * 11 + {c}) AS BIGINT) AS c{c}"
        fixed_exprs.append(expr)

    col_names = [f"c{c}" for c in range(num_fixed)] + ["s0", "s1"]
    select_list = ", ".join(col_names)

    setup_duck = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup_duck.execute(
            f"""
            CREATE TABLE wide72 AS
            SELECT
                {", ".join(fixed_exprs)},
                'str72_' || CAST(i % 97 AS VARCHAR) AS s0,
                CASE WHEN i % 9 = 0 THEN NULL ELSE 'payload_72col_' || CAST(i % 131 AS VARCHAR) END AS s1
            FROM range({n_rows}) t(i)
            """
        )
        setup_duck.execute("CHECKPOINT")
    finally:
        setup_duck.close()
    _create_companion_shell_db(shell_db, db_path, ["wide72"])

    q_filter = f"""
        SELECT {select_list}
        FROM wide72
        WHERE (c2 + c4) > 15000 AND c1 < 5000
    """
    q_topn = f"""
        SELECT c0 + 0 AS c0, {", ".join(col_names[1:])}
        FROM wide72
        WHERE c2 > 1000
        ORDER BY c4 DESC, c2 ASC
        LIMIT 200
    """
    ref_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        exp_filter = sorted(
            ref_con.execute(q_filter).fetchall(),
            key=lambda r: (r[4], r[2], r[1]),
        )
        exp_topn = ref_con.execute(q_topn).fetchall()
    finally:
        ref_con.close()

    lib = _load_engine_lib()
    con = tenzza.connect(str(db_path), mode="gpu", device=device)
    try:
        con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        con.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'wide72', 'SELECT * FROM wide72', 'auto')",
            [str(tzdb_path)],
        ).fetchall()

        ev_before = int(tenzza.storage_stats(con)["eviction_count"])
        enq_before = _gather_stat(lib, _STAT_BATCH_ENQUEUES)
        fl_before = _gather_stat(lib, _STAT_BATCH_FLUSHES)

        got_duck_filter = sorted(
            con.execute(q_filter).fetchall(),
            key=lambda r: (r[4], r[2], r[1]),
        )
        assert got_duck_filter == exp_filter
        got_duck_topn = con.execute(q_topn).fetchall()
        assert got_duck_topn == exp_topn
        assert any(r[0] is None for r in got_duck_filter)
        assert any(r[63] is None for r in got_duck_filter)
        assert any(r[64] is None for r in got_duck_filter)
        assert any(r[71] is None for r in got_duck_filter)
        _assert_clean_gpu_exec(con, lib, ev_before)

        assert _gather_stat(lib, _STAT_BATCH_ENQUEUES) - enq_before >= num_fixed
        assert _gather_stat(lib, _STAT_BATCH_FLUSHES) - fl_before >= 2
    finally:
        con.close()

    tz_con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        tz_con.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        ev_tz = int(tenzza.storage_stats(tz_con)["eviction_count"])
        enq_tz = _gather_stat(lib, _STAT_BATCH_ENQUEUES)
        fl_tz = _gather_stat(lib, _STAT_BATCH_FLUSHES)

        got_tz_filter = sorted(
            tz_con.execute(q_filter).fetchall(),
            key=lambda r: (r[4], r[2], r[1]),
        )
        assert got_tz_filter == exp_filter
        got_tz_topn = tz_con.execute(q_topn).fetchall()
        assert got_tz_topn == exp_topn
        _assert_clean_gpu_exec(tz_con, lib, ev_tz)
        assert _gather_stat(lib, _STAT_BATCH_ENQUEUES) - enq_tz >= num_fixed
        assert _gather_stat(lib, _STAT_BATCH_FLUSHES) - fl_tz >= 2
    finally:
        tz_con.close()


@pytest.mark.parametrize("disable_spec", [False, True])
def test_concurrent_gpu_column_store_shared_mutex_readers_and_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """Stress GpuStoreManager::mu (std::shared_mutex) under concurrent SQL readers + store writers/invalidations."""
    device = detect_gpu_device()
    if device is None:
        pytest.skip("GPU required")

    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    db_path = tmp_path / f"rw_mu_src_ds{int(disable_spec)}.db"
    shell_dir = tmp_path / f"rw_mu_tzdb_ds{int(disable_spec)}"
    shell_dir.mkdir(parents=True, exist_ok=True)
    shell_db = shell_dir / "wide_nonnull.db"
    tzdb_path = shell_dir / "wide_nonnull.tzdb"
    _build_wide_fixture_db(db_path, n_rows=40_000)
    _create_companion_shell_db(shell_db, db_path, ["wide_nonnull"])

    q_read = """
        SELECT k0, f1, f2, f5, f9, s0, s1
        FROM wide_nonnull
        WHERE f1 > 2000 AND f3 < 80
        ORDER BY f2 DESC, k0 ASC
        LIMIT 120
    """
    ref_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected = ref_con.execute(q_read).fetchall()
    finally:
        ref_con.close()

    lib = _load_engine_lib()
    lib.tenzza_storage_column_store_api.argtypes = []
    lib.tenzza_storage_column_store_api.restype = ctypes.c_void_p
    api_ptr = lib.tenzza_storage_column_store_api()
    assert api_ptr
    vtable = ctypes.cast(api_ptr, ctypes.POINTER(ctypes.c_void_p))

    class _ColKey(ctypes.Structure):
        _fields_ = [
            ("table_hash", ctypes.c_uint64),
            ("row_count", ctypes.c_uint64),
            ("col_idx", ctypes.c_uint32),
            ("_pad", ctypes.c_uint32),
        ]

    upload_fixed = ctypes.CFUNCTYPE(
        ctypes.c_int,
        _ColKey,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(vtable[1])
    invalidate_table = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)
    )(vtable[18])

    setup_con = tenzza.connect(str(db_path), mode="gpu", device=device)
    try:
        setup_con.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'wide_nonnull', 'SELECT * FROM wide_nonnull', 'auto')",
            [str(tzdb_path)],
        ).fetchall()
    finally:
        setup_con.close()

    warm_con = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
    try:
        warm_con.execute("SELECT COUNT(*), SUM(f1) FROM wide_nonnull").fetchall()
    finally:
        warm_con.close()

    writer_hashes = [0x5040_5257_0000_0001 + int(disable_spec) * 16 + i for i in range(2)]
    payload_arr = (ctypes.c_int64 * 4096)(*range(4096))

    def _sql_reader(wid: int) -> None:
        rcon = tenzza.connect(str(shell_db), read_only=True, mode="gpu", device=device)
        try:
            rcon.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            for _ in range(8):
                got = rcon.execute(q_read).fetchall()
                assert got == expected, f"SQL reader {wid} mismatch under concurrent writer stress"
                st = tenzza.status(rcon)
                assert st["cpu_fallback_executions"] == 0, f"Unexpected fallback: {st}"
        finally:
            rcon.close()

    def _store_writer(wid: int) -> None:
        thash = writer_hashes[wid]
        freed = ctypes.c_uint64(0)
        ck = _ColKey(table_hash=thash, row_count=4096, col_idx=0, _pad=0)
        for _ in range(24):
            assert upload_fixed(ck, ctypes.byref(payload_arr), 8, None, 4096, 0) == 0
            assert invalidate_table(thash, ctypes.byref(freed)) == 0

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_sql_reader, i) for i in range(4)] + [
                pool.submit(_store_writer, j) for j in range(2)
            ]
            for fut in futs:
                fut.result()
    finally:
        freed = ctypes.c_uint64(0)
        for thash in writer_hashes:
            invalidate_table(thash, ctypes.byref(freed))
    assert _query_live_bytes(lib) == 0
