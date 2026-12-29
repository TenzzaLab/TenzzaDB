# SPDX-License-Identifier: Apache-2.0
"""Comprehensive E2E tests for the GPU-Based Scheduler (GpuScheduler) & Dual-Scheduler."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_gpu_device() -> str | None:
    configured = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if configured.startswith(("cuda:", "gpu:")):
        return configured
    if configured == "cpu":
        return None
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


def _base_env(env_overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    env.pop("TENZZA_SCHEDULER", None)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return env


def _run_isolated_python(
    code: str,
    env_overrides: dict[str, str | None] | None = None,
    timeout: int = 180,
):
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=_base_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _create_rich_tzdb(tmp_path: Path, row_count: int = 368_640) -> tuple[Path, Path, Path]:
    """Creates a multi-RG .tzdb table + DuckDB reference DB + companion shell DB."""
    import tenzza

    ref_db = tmp_path / "rich_ref.duckdb"
    shell_db = tmp_path / "rich_shell.duckdb"
    tzdb_path = tmp_path / "rich_shell.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE facts AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CASE WHEN i % 37 = 0 THEN NULL ELSE CAST(i % 64 AS INTEGER) END AS grp,
                CASE WHEN i >= 12000 AND i < 14000 AND (i % 5 = 0) THEN 7 ELSE CAST((i % 1000) + 100 AS INTEGER) END AS sel_k,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((((i * 2654435761) % 2000001) - 1000000) AS BIGINT) END AS amt_i64,
                CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((CAST(1 AS UBIGINT) << 58) + CAST(i % 10000 AS UBIGINT) AS UBIGINT) END AS amt_u64,
                CASE WHEN i % 29 = 0 THEN NULL ELSE CAST(((i % 5000) - 2500) / 100.0 AS DECIMAL(12, 2)) END AS amt_dec,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 53 = 0 THEN CAST('-0.0' AS FLOAT)
                    WHEN i % 59 = 0 THEN CAST('0.0' AS FLOAT)
                    WHEN i % 97 = 0 THEN CAST('NaN' AS FLOAT)
                    ELSE CAST((i % 40) - 20 AS FLOAT) / 4.0::FLOAT
                END AS amt_f32,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    WHEN i % 61 = 0 THEN CAST('-0.0' AS DOUBLE)
                    WHEN i % 67 = 0 THEN CAST('0.0' AS DOUBLE)
                    WHEN i % 101 = 0 THEN CAST('NaN' AS DOUBLE)
                    ELSE CAST((i % 50) - 25 AS DOUBLE) / 2.0
                END AS amt_f64,
                DATE '2020-01-01' + CAST(((i * 17) % 1000) AS INTEGER) AS dt,
                TIMESTAMP '2022-01-01 00:00:00' + to_seconds(CAST(((i * 31) % 86400) AS BIGINT)) AS ts
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute(
            """
            CREATE TABLE facts (
                id BIGINT,
                grp INTEGER,
                sel_k INTEGER,
                amt_i64 BIGINT,
                amt_u64 UBIGINT,
                amt_dec DECIMAL(12, 2),
                amt_f32 FLOAT,
                amt_f64 DOUBLE,
                dt DATE,
                ts TIMESTAMP
            );
            CHECKPOINT;
            """
        )
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'facts', 'SELECT * FROM facts', 'zstd')",
            [str(tzdb_path)],
        ).fetchone()
        assert row is not None and row[0] == row_count
    finally:
        writer.close()

    return ref_db, shell_db, tzdb_path


def _create_dense_coalesce_tzdb(tmp_path: Path, row_count: int = 491_520) -> tuple[Path, Path]:
    """Creates a 4-RG (64 sub-page) CONTIGUOUS_INNER .tzdb table guaranteeing dense coalesced I/O."""
    import tenzza

    ref_db = tmp_path / "dense_ref.duckdb"
    shell_db = tmp_path / "dense_shell.duckdb"
    tzdb_path = tmp_path / "dense_shell.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE facts_dense AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 32 AS INTEGER) AS grp,
                CAST(((i * 2654435761) % 2000001) - 1000000 AS BIGINT) AS val
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute("CREATE TABLE facts_dense (id BIGINT, grp INTEGER, val BIGINT); CHECKPOINT;")
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'facts_dense', 'SELECT * FROM facts_dense', 'none')",
            [str(tzdb_path)],
        ).fetchone()
        assert row is not None and row[0] == row_count
    finally:
        writer.close()

    return ref_db, shell_db


def _create_sip_dbs(tmp_path: Path, row_count: int = 200_000) -> tuple[Path, Path]:
    """Creates a multi-RG .tzdb probe table + DuckDB dimension tables for SIP joins."""
    import tenzza

    ref_db = tmp_path / "sip_ref.duckdb"
    shell_db = tmp_path / "sip_shell.duckdb"
    tzdb_path = tmp_path / "sip_shell.tzdb"

    dim_ddl = """
        CREATE TABLE dim_sel AS
        SELECT CAST(i AS BIGINT) AS k, CAST(i * 10 AS BIGINT) AS dpay, CAST(i % 8 AS INTEGER) AS dgrp
        FROM range(10000, 10500) t(i);

        CREATE TABLE dim_dup AS
        SELECT * FROM (
            VALUES
                (CAST(100 AS BIGINT), CAST(11 AS BIGINT)),
                (CAST(100 AS BIGINT), CAST(22 AS BIGINT)),
                (CAST(200 AS BIGINT), CAST(33 AS BIGINT)),
                (CAST(NULL AS BIGINT), CAST(44 AS BIGINT)),
                (CAST(300 AS BIGINT), CAST(55 AS BIGINT)),
                (CAST(300 AS BIGINT), CAST(66 AS BIGINT))
        ) v(k, dpay);

        CREATE TABLE dim_empty (k BIGINT, dpay BIGINT);

        CREATE TABLE dim_null_pay AS
        SELECT * FROM (
            VALUES
                (CAST(100 AS BIGINT), CAST(10 AS BIGINT)),
                (CAST(200 AS BIGINT), CAST(NULL AS BIGINT)),
                (CAST(300 AS BIGINT), CAST(30 AS BIGINT))
        ) v(k, dpay);

        CREATE TABLE dim_flt AS
        SELECT * FROM (
            VALUES
                (CAST('-0.0' AS DOUBLE), CAST(100 AS BIGINT)),
                (CAST('1.5' AS DOUBLE), CAST(200 AS BIGINT)),
                (CAST('NaN' AS DOUBLE), CAST(300 AS BIGINT)),
                (CAST(NULL AS DOUBLE), CAST(400 AS BIGINT))
        ) v(fk, dpay);
    """

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE probe AS
            SELECT
                CASE WHEN i % 50 = 0 THEN NULL ELSE CAST(i AS BIGINT) END AS pk,
                CAST(i % 32 AS INTEGER) AS pgrp,
                CAST(((i * 3) % 1000) + (i % 32) * 7 AS BIGINT) AS pval,
                CASE
                    WHEN i % 40 = 0 THEN NULL
                    WHEN i % 200 = 1 THEN CAST('0.0' AS DOUBLE)
                    WHEN i % 200 = 2 THEN CAST('-0.0' AS DOUBLE)
                    WHEN i % 200 = 3 THEN CAST('1.5' AS DOUBLE)
                    WHEN i % 200 = 4 THEN CAST('NaN' AS DOUBLE)
                    ELSE CAST((i % 100) + 10 AS DOUBLE)
                END AS pfk
            FROM range({row_count}) t(i);
            {dim_ddl}
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute("CREATE TABLE probe (pk BIGINT, pgrp INTEGER, pval BIGINT, pfk DOUBLE);")
        shell.execute(dim_ddl)
        shell.execute("CHECKPOINT;")
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'probe', 'SELECT * FROM probe', 'zstd')",
            [str(tzdb_path)],
        ).fetchone()
        assert row is not None and row[0] == row_count
    finally:
        writer.close()

    return ref_db, shell_db


def _create_ooc_spill_db(tmp_path: Path, row_count: int = 12_000_000, ndv: int = 1_200_000) -> tuple[Path, Path]:
    """Creates a 12M-row (>192 MiB raw), 1.2M-group .tzdb table exceeding 256 MiB budget."""
    import tenzza

    ref_db = tmp_path / "ooc_ref.duckdb"
    shell_db = tmp_path / "ooc_shell.duckdb"
    tzdb_path = tmp_path / "ooc_shell.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE ooc_big AS
            SELECT
                CAST((i * 104729) % {ndv} AS BIGINT) AS k,
                CAST((i % 1000) - 500 AS BIGINT) AS v
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute("CREATE TABLE ooc_big (k BIGINT, v BIGINT); CHECKPOINT;")
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'ooc_big', 'SELECT * FROM ooc_big', 'none')",
            [str(tzdb_path)],
        ).fetchone()
        assert row is not None and row[0] == row_count
    finally:
        writer.close()

    return ref_db, shell_db


_COMMON_HELPER_SNIPPET = r'''
import ctypes, math, pathlib

class _ArbStats(ctypes.Structure):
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

def query_live_vram_bytes(device_id: int = 0) -> int:
    eng_path = None
    for line in pathlib.Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace").splitlines():
        if "libtenzza_engine.so" in line:
            eng_path = line.split()[-1]
            break
    assert eng_path is not None, "libtenzza_engine.so not loaded"
    lib = ctypes.CDLL(eng_path)
    fn = lib.tenzza_mem_arbitrator_stats
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(_ArbStats)]
    fn.restype = ctypes.c_int32
    st = _ArbStats()
    rc = fn(device_id, ctypes.byref(st))
    assert rc == 0, f"tenzza_mem_arbitrator_stats rc={rc}"
    return int(st.query_live_bytes)

def _norm_val(v):
    if isinstance(v, float):
        if math.isnan(v):
            return ("nan",)
        if v == 0.0:
            return ("num", 0.0)
        return ("num", round(v, 7))
    return ("val", v)

def assert_rows_equal(actual, expected, ordered: bool = False, label: str = ""):
    assert len(actual) == len(expected), f"[{label}] row count {len(actual)} != {len(expected)}"
    def sort_key(row):
        out = []
        for c in row:
            if c is None:
                out.append((0, 0, ""))
            elif isinstance(c, float) and math.isnan(c):
                out.append((2, 0, "nan"))
            elif isinstance(c, (int, float)):
                out.append((1, float(c), ""))
            else:
                out.append((1, 0, str(c)))
        return tuple(out)
    a_rows = list(actual) if ordered else sorted(actual, key=sort_key)
    e_rows = list(expected) if ordered else sorted(expected, key=sort_key)
    for idx, (ar, er) in enumerate(zip(a_rows, e_rows)):
        assert len(ar) == len(er), f"[{label}] row {idx} arity mismatch"
        for col_i, (av, ev) in enumerate(zip(ar, er)):
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(av) and math.isnan(ev):
                    continue
                assert math.isclose(av, ev, rel_tol=1e-7, abs_tol=1e-7), (
                    f"[{label}] row {idx} col {col_i}: {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"[{label}] row {idx} col {col_i}: {av!r} != {ev!r}"
'''


@pytest.mark.parametrize("ds_flag", ["0", "1"])
def test_gpu_scheduler_scan_agg_selective_dense_types_and_ds_parity(tmp_path, ds_flag):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db, _ = _create_rich_tzdb(tmp_path, row_count=368_640)
    dense_ref_db, dense_shell_db = _create_dense_coalesce_tzdb(tmp_path, row_count=491_520)

    script = f"""
{_COMMON_HELPER_SNIPPET}
import duckdb, tenzza

ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
gpu_con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="gpu", read_only=True, cpu_threads=4)
cpu_con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="cpu", read_only=True, cpu_threads=4)
dense_ref_con = duckdb.connect({str(dense_ref_db)!r}, read_only=True)
dense_gpu_con = tenzza.connect({str(dense_shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="gpu", read_only=True, cpu_threads=4)
dense_cpu_con = tenzza.connect({str(dense_shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="cpu", read_only=True, cpu_threads=4)

queries = [
    ("pure_count_star_with_col", "SELECT COUNT(*), COUNT(id) FROM facts", False, False, False),
    ("selective_filter_agg",
     "SELECT COUNT(*), COUNT(amt_i64), SUM(amt_i64), MIN(amt_i64), MAX(amt_i64), AVG(amt_i64) FROM facts WHERE sel_k = 7",
     False, True, False),
    ("dense_grouped_int_dec",
     \"\"\"SELECT grp, COUNT(*), COUNT(amt_i64), SUM(amt_i64), AVG(amt_i64), MIN(amt_i64), MAX(amt_i64),
               SUM(amt_dec), AVG(amt_dec), MIN(amt_dec), MAX(amt_dec)
        FROM facts WHERE id >= 0 GROUP BY grp\"\"\",
     False, False, True),
    ("dense_grouped_flt_temporal",
     \"\"\"SELECT grp, COUNT(*), SUM(amt_f64), AVG(amt_f64), MIN(amt_f32), MAX(amt_f32),
               MIN(dt), MAX(ts)
        FROM facts WHERE id >= 0 GROUP BY grp\"\"\",
     False, False, True),
    ("ubigint_minmax_count",
     "SELECT grp, COUNT(amt_u64), MIN(amt_u64), MAX(amt_u64) FROM facts WHERE grp IN (1, 2, 3, 4) GROUP BY grp",
     False, False, False),
    ("between_and_e3_filter",
     "SELECT grp, COUNT(*), SUM(amt_i64) FROM facts WHERE id BETWEEN 10000 AND 80000 AND (amt_i64 + grp) > 2000 AND (grp = 5 OR grp = 6 OR grp = 7) GROUP BY grp",
     False, False, False),
    ("is_null_filter",
     "SELECT COUNT(*), SUM(id) FROM facts WHERE grp IS NULL",
     False, False, False),
    ("zero_match_runtime_ungrouped",
     "SELECT COUNT(*), COUNT(amt_i64), SUM(amt_i64), MIN(amt_i64) FROM facts WHERE sel_k = 8",
     False, True, False),
    ("zero_match_runtime_grouped",
     "SELECT grp, COUNT(*), SUM(amt_i64) FROM facts WHERE sel_k = 8 GROUP BY grp",
     False, True, False),
    ("float_nan_negzero_group_key",
     "SELECT amt_f32, COUNT(*) FROM facts GROUP BY amt_f32",
     False, False, False),
    ("double_nan_negzero_group_key",
     "SELECT amt_f64, COUNT(*) FROM facts GROUP BY amt_f64",
     False, False, False),
    ("post_agg_proj_topn",
     "SELECT grp, SUM(amt_i64) * 2 AS s2, COUNT(*) AS c FROM facts WHERE grp IS NOT NULL GROUP BY grp ORDER BY SUM(amt_i64) DESC LIMIT 10",
     True, False, False),
    ("multi_key_group_by_in_set",
     "SELECT grp, sel_k, COUNT(*), SUM(amt_i64) FROM facts WHERE sel_k IN (7, 100, 101) GROUP BY grp, sel_k",
     False, False, False),
]

try:
    for q_idx, (name, sql, ordered, expect_skip, expect_dense) in enumerate(queries, start=1):
        ref_rows = ref_con.execute(sql).fetchall()
        gpu_rows = gpu_con.execute(sql).fetchall()
        cpu_rows = cpu_con.execute(sql).fetchall()
        st = tenzza.scheduler_stats(gpu_con)
        assert st.active_scheduler == "gpu", (name, st)
        assert st.gpu_fallback_to_cpu_count == 0, (name, st)
        assert st.gpu_queries_executed == q_idx, (name, q_idx, st)
        assert st.waves_executed > 0, (name, st)
        assert st.io_transport in {{"io_uring", "pread", "gds", "metal_uma"}}, (name, st)
        if expect_skip:
            assert st.subpages_skipped > 0, (name, st)
        if expect_dense:
            assert st.subpages_read > 0, (name, st)
        assert_rows_equal(gpu_rows, ref_rows, ordered=ordered, label=f"gpu_vs_duckdb:{{name}}")
        assert_rows_equal(gpu_rows, cpu_rows, ordered=ordered, label=f"gpu_vs_cpu:{{name}}")

    # Dedicated 4-RG (64 sub-page) CONTIGUOUS_INNER dense scan proving coalesced_ios > 0.
    dense_sql = "SELECT grp, COUNT(*), SUM(val), MIN(val), MAX(val) FROM facts_dense WHERE id >= 1 GROUP BY grp"
    d_ref = dense_ref_con.execute(dense_sql).fetchall()
    d_gpu = dense_gpu_con.execute(dense_sql).fetchall()
    d_cpu = dense_cpu_con.execute(dense_sql).fetchall()
    d_st = tenzza.scheduler_stats(dense_gpu_con)
    assert d_st.active_scheduler == "gpu", d_st
    assert d_st.gpu_fallback_to_cpu_count == 0, d_st
    assert d_st.waves_executed > 0, d_st
    assert d_st.io_transport in {{"io_uring", "pread", "gds", "metal_uma"}}, d_st
    assert d_st.subpages_read >= 32, d_st
    assert d_st.coalesced_ios > 0, d_st
    assert_rows_equal(d_gpu, d_ref, label="dense_coalesce:gpu_vs_duckdb")
    assert_rows_equal(d_gpu, d_cpu, label="dense_coalesce:gpu_vs_cpu")
    assert query_live_vram_bytes(0) == 0
finally:
    ref_con.close()
    gpu_con.close()
    cpu_con.close()
    dense_ref_con.close()
    dense_gpu_con.close()
    dense_cpu_con.close()
print("SCAN_AGG_PARITY_OK")
"""
    res = _run_isolated_python(script, env_overrides={"TENZZA_DIRECT_STORAGE": ds_flag})
    assert res.returncode == 0, f"DS={ds_flag} stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "SCAN_AGG_PARITY_OK" in res.stdout


def test_gpu_scheduler_sip_joins_all_kinds_and_edge_cases(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db = _create_sip_dbs(tmp_path, row_count=200_000)

    script = f"""
{_COMMON_HELPER_SNIPPET}
import duckdb, tenzza

ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
gpu_con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="gpu", read_only=True, cpu_threads=4)

gpu_sip_queries = [
    ("inner_fused_sel",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval), SUM(d.dpay) FROM probe p JOIN dim_sel d ON p.pk = d.k GROUP BY p.pgrp",
     True),
    ("inner_bare_sel",
     "SELECT p.pk, p.pval, d.dpay FROM probe p JOIN dim_sel d ON p.pk = d.k",
     True),
    ("semi_fused_sel",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval) FROM probe p SEMI JOIN dim_sel d ON p.pk = d.k GROUP BY p.pgrp",
     True),
    ("semi_bare_sel",
     "SELECT p.pk, p.pval FROM probe p SEMI JOIN dim_sel d ON p.pk = d.k",
     True),
    ("anti_fused_sel",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval) FROM probe p ANTI JOIN dim_sel d ON p.pk = d.k GROUP BY p.pgrp",
     False),
    ("left_fused_sel",
     "SELECT p.pgrp, COUNT(*), COUNT(d.dpay), SUM(p.pval), SUM(d.dpay) FROM probe p LEFT JOIN dim_sel d ON p.pk = d.k GROUP BY p.pgrp",
     False),
    ("dup_and_null_keys_inner_agg",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval), SUM(d.dpay) FROM probe p JOIN dim_dup d ON p.pk = d.k GROUP BY p.pgrp",
     True),
    ("dup_and_null_keys_inner_bare",
     "SELECT p.pk, p.pval, d.dpay FROM probe p JOIN dim_dup d ON p.pk = d.k",
     True),
    ("empty_build_inner_agg",
     "SELECT COUNT(*), SUM(p.pval) FROM probe p JOIN (SELECT k, dpay FROM dim_sel WHERE dpay < 0) d ON p.pk = d.k",
     True),
    ("empty_build_inner_bare",
     "SELECT p.pk, d.dpay FROM probe p JOIN (SELECT k, dpay FROM dim_sel WHERE dpay < 0) d ON p.pk = d.k",
     True),
    ("empty_build_semi_agg",
     "SELECT COUNT(*), SUM(p.pval) FROM probe p SEMI JOIN (SELECT k, dpay FROM dim_sel WHERE dpay < 0) d ON p.pk = d.k",
     True),
    ("empty_build_anti_agg",
     "SELECT COUNT(*), SUM(p.pval) FROM probe p ANTI JOIN (SELECT k, dpay FROM dim_sel WHERE dpay < 0) d ON p.pk = d.k",
     False),
    ("empty_build_left_agg",
     "SELECT COUNT(*), COUNT(d.dpay), SUM(p.pval), SUM(d.dpay) FROM probe p LEFT JOIN (SELECT k, dpay FROM dim_sel WHERE dpay < 0) d ON p.pk = d.k",
     False),
    ("float_negzero_nan_join",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval) FROM probe p JOIN dim_flt d ON p.pfk = d.fk GROUP BY p.pgrp",
     False),
    ("inner_probe_1_nonkey_pred",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval), SUM(d.dpay) FROM probe p JOIN dim_sel d ON p.pk = d.k WHERE p.pval > 100 GROUP BY p.pgrp",
     True),
    ("inner_probe_2_nonkey_preds",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval), SUM(d.dpay) FROM probe p JOIN dim_sel d ON p.pk = d.k WHERE p.pval > 100 AND p.pgrp IN (1, 2, 3) GROUP BY p.pgrp",
     True),
    ("inner_probe_e3_nonkey_pred",
     "SELECT p.pgrp, COUNT(*), SUM(p.pval), SUM(d.dpay) FROM probe p JOIN dim_sel d ON p.pk = d.k WHERE (p.pval + p.pgrp) > 200 GROUP BY p.pgrp",
     True),
    ("bare_probe_2_nonkey_preds",
     "SELECT p.pk, p.pval, d.dpay FROM probe p JOIN dim_sel d ON p.pk = d.k WHERE p.pval > 100 AND p.pgrp IN (1, 2, 3)",
     True),
]

try:
    for q_idx, (name, sql, expect_skip) in enumerate(gpu_sip_queries, start=1):
        ref_rows = ref_con.execute(sql).fetchall()
        gpu_rows = gpu_con.execute(sql).fetchall()
        st = tenzza.scheduler_stats(gpu_con)
        assert st.active_scheduler == "gpu", (name, st)
        assert st.gpu_fallback_to_cpu_count == 0, (name, st)
        assert st.gpu_queries_executed == q_idx, (name, q_idx, st)
        assert st.waves_executed > 0, (name, st)
        assert st.io_transport in {{"io_uring", "pread", "gds", "metal_uma"}}, (name, st)
        if expect_skip:
            assert st.subpages_skipped > 0, (name, st)
        assert_rows_equal(gpu_rows, ref_rows, label=f"sip:{{name}}")

    # NULL build payload in fused SIP agg MUST fall back cleanly to CpuScheduler with exact parity.
    null_pay_sql = "SELECT p.pgrp, COUNT(*), COUNT(d.dpay), SUM(d.dpay) FROM probe p JOIN dim_null_pay d ON p.pk = d.k GROUP BY p.pgrp"
    ref_np = ref_con.execute(null_pay_sql).fetchall()
    gpu_np = gpu_con.execute(null_pay_sql).fetchall()
    assert_rows_equal(gpu_np, ref_np, label="sip:null_build_payload_fallback")
    st_np = tenzza.scheduler_stats(gpu_con)
    assert st_np.active_scheduler == "cpu", st_np
    assert st_np.gpu_fallback_to_cpu_count >= 1, st_np
    assert "[OWNER:" in st_np.last_fallback_reason, st_np
    assert query_live_vram_bytes(0) == 0
finally:
    ref_con.close()
    gpu_con.close()
print("SIP_JOINS_OK")
"""
    res = _run_isolated_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "SIP_JOINS_OK" in res.stdout


@pytest.mark.parametrize("sched_policy", ["gpu", "auto"])
def test_gpu_scheduler_ooc_256mb_spill_agg_gpu_and_auto(tmp_path, sched_policy):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db = _create_ooc_spill_db(tmp_path, row_count=12_000_000, ndv=1_200_000)

    script = f"""
{_COMMON_HELPER_SNIPPET}
import duckdb, tenzza

ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler={sched_policy!r}, read_only=True, cpu_threads=4)
sql = "SELECT k, COUNT(*) AS cnt, SUM(v) AS sv, MIN(v) AS mnv, MAX(v) AS mxv FROM ooc_big GROUP BY k"

try:
    gpu_rows = con.execute(sql).fetchall()
    st = tenzza.scheduler_stats(con)
    assert st.scheduler_policy == {sched_policy!r}, st
    assert st.active_scheduler == "gpu", st
    assert st.gpu_fallback_to_cpu_count == 0, st
    assert st.waves_executed > 0, st
    assert st.io_transport in {{"io_uring", "pread", "gds", "metal_uma"}}, st
    assert st.spill_bytes > 0, st
    assert st.unspill_bytes > 0, st
    assert query_live_vram_bytes(0) == 0

    ref_rows = ref_con.execute(sql).fetchall()
    assert len(gpu_rows) == len(ref_rows) == 1_200_000
    gpu_map = {{r[0]: r[1:] for r in gpu_rows}}
    for r in ref_rows:
        assert gpu_map.get(r[0]) == r[1:], (r[0], gpu_map.get(r[0]), r[1:])

    # Also verify ScanAgg OVERFLOW -> SpillAgg runtime escalation on a 2-agg high-NDV query.
    esc_sql = "SELECT k, COUNT(*) AS cnt, SUM(v) AS sv FROM ooc_big GROUP BY k"
    esc_rows = con.execute(esc_sql).fetchall()
    st_esc = tenzza.scheduler_stats(con)
    assert st_esc.active_scheduler == "gpu", st_esc
    assert st_esc.gpu_fallback_to_cpu_count == 0, st_esc
    assert st_esc.gpu_queries_executed == 2, st_esc
    assert st_esc.waves_executed > 0, st_esc
    assert st_esc.spill_bytes > 0, st_esc
    assert st_esc.unspill_bytes > 0, st_esc
    assert len(esc_rows) == 1_200_000
    assert query_live_vram_bytes(0) == 0
finally:
    ref_con.close()
    con.close()
print("OOC_SPILL_OK")
"""
    res = _run_isolated_python(
        script,
        env_overrides={"TENZZA_VRAM_BUDGET_MB": "256"},
        timeout=240,
    )
    assert res.returncode == 0, f"policy={sched_policy} stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "OOC_SPILL_OK" in res.stdout


def test_gpu_scheduler_uj1_mid_session_switch_window_required_and_invalid_recovery(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db = _create_ooc_spill_db(tmp_path, row_count=12_000_000, ndv=1_200_000)

    script = f"""
{_COMMON_HELPER_SNIPPET}
import duckdb, tenzza

ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="auto", read_only=True, cpu_threads=4)
try:
    # 1. Cold OOC query under 'auto' (scans both k & v: >192 MiB > 128 MiB headroom) routes to GpuScheduler.
    r_auto = con.execute("SELECT COUNT(*), SUM(k), SUM(v) FROM ooc_big").fetchall()
    r_ref = ref_con.execute("SELECT COUNT(*), SUM(k), SUM(v) FROM ooc_big").fetchall()
    assert_rows_equal(r_auto, r_ref, label="uj1:auto_ooc")
    st1 = tenzza.scheduler_stats(con)
    assert st1.scheduler_policy == "auto", st1
    assert st1.active_scheduler == "gpu", st1
    assert st1.gpu_fallback_to_cpu_count == 0, st1
    assert st1.waves_executed > 0, st1

    # 2. Mid-session switch to 'cpu' runs on CpuScheduler with identical rows.
    con.execute("SET tenzza_scheduler = 'cpu'")
    r_cpu = con.execute("SELECT COUNT(*), SUM(v) FROM ooc_big WHERE k < 1000").fetchall()
    r_cpu_ref = ref_con.execute("SELECT COUNT(*), SUM(v) FROM ooc_big WHERE k < 1000").fetchall()
    assert_rows_equal(r_cpu, r_cpu_ref, label="uj1:cpu_switch")
    st2 = tenzza.scheduler_stats(con)
    assert st2.scheduler_policy == "cpu", st2
    assert st2.active_scheduler == "cpu", st2

    # 3. 'gpu' + tenzza_required=true on WINDOW query succeeds natively via CpuScheduler fallback.
    con.execute("SET tenzza_scheduler = 'gpu'")
    con.execute("SET tenzza_required = true")
    win_sql = "SELECT k, SUM(v) OVER (PARTITION BY k) AS sv FROM ooc_big WHERE k < 50 ORDER BY k, sv LIMIT 25"
    r_win = con.execute(win_sql).fetchall()
    r_win_ref = ref_con.execute(win_sql).fetchall()
    assert_rows_equal(r_win, r_win_ref, ordered=True, label="uj1:window_required")
    t_st = tenzza.status(con)
    st3 = tenzza.scheduler_stats(con)
    assert t_st.selected_engine == "tenzza", t_st
    assert t_st.cpu_fallback_executions == 0, t_st
    assert st3.active_scheduler == "cpu", st3
    assert st3.gpu_fallback_to_cpu_count >= 1, st3
    assert st3.last_fallback_reason.startswith("[OWNER:"), st3

    # 4. Invalid setting raises InvalidInputException and preserves prior 'gpu' policy.
    try:
        con.execute("SET tenzza_scheduler = 'turbo'")
        raise AssertionError("expected InvalidInputException")
    except duckdb.InvalidInputException as exc:
        assert "invalid tenzza_scheduler 'turbo'" in str(exc), str(exc)

    r_rec = con.execute("SELECT COUNT(*), SUM(v) FROM ooc_big WHERE k < 1000").fetchall()
    assert_rows_equal(r_rec, r_cpu_ref, label="uj1:post_invalid_recovery")
    st4 = tenzza.scheduler_stats(con)
    assert st4.scheduler_policy == "gpu", st4
    assert st4.active_scheduler == "gpu", st4
finally:
    ref_con.close()
    con.close()
print("UJ1_OK")
"""
    res = _run_isolated_python(script, env_overrides={"TENZZA_VRAM_BUDGET_MB": "256"}, timeout=240)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "UJ1_OK" in res.stdout


def test_gpu_scheduler_prepare_execute_mode_switch(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db, _ = _create_rich_tzdb(tmp_path, row_count=368_640)

    script = f"""
{_COMMON_HELPER_SNIPPET}
import duckdb, tenzza

ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="cpu", read_only=True, cpu_threads=4)
try:
    sql = "SELECT grp, COUNT(*), SUM(amt_i64) FROM facts WHERE sel_k = 7 GROUP BY grp"
    expected = ref_con.execute(sql).fetchall()
    con.execute("PREPARE pq AS " + sql)

    r_cpu = con.execute("EXECUTE pq").fetchall()
    assert_rows_equal(r_cpu, expected, label="prep:cpu1")
    st1 = tenzza.scheduler_stats(con)
    assert st1.active_scheduler == "cpu", st1

    con.execute("SET tenzza_scheduler = 'gpu'")
    r_gpu = con.execute("EXECUTE pq").fetchall()
    assert_rows_equal(r_gpu, expected, label="prep:gpu")
    st2 = tenzza.scheduler_stats(con)
    assert st2.active_scheduler == "gpu", st2
    assert st2.gpu_fallback_to_cpu_count == 0, st2
    assert st2.waves_executed > 0, st2

    con.execute("SET tenzza_scheduler = 'cpu'")
    r_cpu2 = con.execute("EXECUTE pq").fetchall()
    assert_rows_equal(r_cpu2, expected, label="prep:cpu2")
    st3 = tenzza.scheduler_stats(con)
    assert st3.active_scheduler == "cpu", st3
finally:
    ref_con.close()
    con.close()
print("PREPARE_SWITCH_OK")
"""
    res = _run_isolated_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "PREPARE_SWITCH_OK" in res.stdout


def test_gpu_scheduler_interrupt_cancellation_and_recovery(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    _, shell_db = _create_ooc_spill_db(tmp_path, row_count=12_000_000, ndv=1_200_000)

    script = f"""
{_COMMON_HELPER_SNIPPET}
import threading, time, duckdb, tenzza

con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="gpu", read_only=True, cpu_threads=4)
try:
    # Warm up engine handle & confirm baseline execution works.
    assert con.execute("SELECT COUNT(*) FROM ooc_big WHERE k = 1").fetchone()[0] > 0

    cancelled = False
    for delay in (0.005, 0.015, 0.03, 0.06, 0.001):
        timer = threading.Timer(delay, con.interrupt)
        timer.start()
        try:
            con.execute("SELECT k, COUNT(*), SUM(v), MIN(v), MAX(v) FROM ooc_big GROUP BY k").fetchall()
        except duckdb.InterruptException:
            cancelled = True
            break
        finally:
            timer.cancel()

    assert cancelled, "Expected con.interrupt() to cancel running GpuScheduler query"
    assert query_live_vram_bytes(0) == 0

    # Immediate next-query recovery on the same connection must succeed cleanly on GpuScheduler.
    cnt = con.execute("SELECT COUNT(k), SUM(v) FROM ooc_big").fetchone()
    assert cnt[0] == 12_000_000
    st = tenzza.scheduler_stats(con)
    assert st.active_scheduler == "gpu", st
    assert st.gpu_fallback_to_cpu_count == 0, st
    assert query_live_vram_bytes(0) == 0
finally:
    con.close()
print("CANCEL_RECOVERY_OK")
"""
    res = _run_isolated_python(script, env_overrides={"TENZZA_VRAM_BUDGET_MB": "256"}, timeout=180)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "CANCEL_RECOVERY_OK" in res.stdout


def test_gpu_scheduler_concurrent_4_threads_and_clean_exit(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db = _create_sip_dbs(tmp_path, row_count=200_000)

    script = f"""
{_COMMON_HELPER_SNIPPET}
import threading, duckdb, tenzza

ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
workloads = [
    ("scan_agg", "SELECT pgrp, COUNT(*), SUM(pval) FROM probe WHERE pval > 100 GROUP BY pgrp"),
    ("sip_inner", "SELECT p.pgrp, COUNT(*), SUM(p.pval) FROM probe p JOIN dim_sel d ON p.pk = d.k GROUP BY p.pgrp"),
    ("sip_left", "SELECT p.pgrp, COUNT(*), SUM(d.dpay) FROM probe p LEFT JOIN dim_sel d ON p.pk = d.k GROUP BY p.pgrp"),
    ("topn_agg", "SELECT pgrp, SUM(pval) AS s FROM probe GROUP BY pgrp ORDER BY SUM(pval) DESC LIMIT 8"),
]
expected = {{name: ref_con.execute(sql).fetchall() for name, sql in workloads}}
ref_con.close()

barrier = threading.Barrier(4)
errors = []
err_lock = threading.Lock()

def worker(tid: int):
    try:
        with tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="gpu", read_only=True, cpu_threads=2) as con:
            barrier.wait(timeout=30)
            for it in range(5):
                name, sql = workloads[(tid + it) % len(workloads)]
                rows = con.execute(sql).fetchall()
                assert_rows_equal(rows, expected[name], ordered=(name == "topn_agg"), label=f"t{{tid}}:{{it}}:{{name}}")
                st = tenzza.scheduler_stats(con)
                assert st.active_scheduler == "gpu", (tid, it, st)
                assert st.gpu_fallback_to_cpu_count == 0, (tid, it, st)
                assert st.waves_executed > 0, (tid, it, st)
                assert st.io_transport in {{"io_uring", "pread", "gds", "metal_uma"}}, (tid, it, st)
    except Exception as exc:  # noqa: BLE001
        with err_lock:
            errors.append(f"thread {{tid}}: {{exc!r}}")

threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join(timeout=120)
    assert not t.is_alive(), "concurrent worker timed out"

assert not errors, "concurrent errors:\\n" + "\\n".join(errors)
assert query_live_vram_bytes(0) == 0
print("CONCURRENT_4T_CLEAN_EXIT_OK")
"""
    res = _run_isolated_python(script, timeout=180)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "CONCURRENT_4T_CLEAN_EXIT_OK" in res.stdout


def _create_tight_vram_switch_db(
    tmp_path: Path, row_count: int = 16_000_000
) -> tuple[Path, Path]:
    """Creates a multi-column high-entropy .tzdb table reproducing 512 MiB auto->cpu->gpu reclaim."""
    import tenzza

    ref_db = tmp_path / "tight_ref.duckdb"
    shell_db = tmp_path / "tight_shell.duckdb"
    tzdb_path = tmp_path / "tight_shell.tight_facts.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE tight_facts AS
            SELECT
                CAST(i % 64 AS INTEGER) AS grp,
                CASE
                    WHEN (i % 122880) < 7680 AND (i % 16) = 0 THEN 7::INTEGER
                    ELSE CAST(100 + ((i * 2654435761) & 65535) AS INTEGER)
                END AS sel_k,
                CAST((hash(i + 1) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p0,
                CAST((hash(i + 2) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p1,
                CAST((hash(i + 3) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p2,
                CAST((hash(i + 4) & 72057594037927935::UBIGINT)::BIGINT - 36028797018963968 AS BIGINT) AS p3
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute(
            """
            CREATE TABLE tight_facts (
                grp INTEGER,
                sel_k INTEGER,
                p0 BIGINT,
                p1 BIGINT,
                p2 BIGINT,
                p3 BIGINT
            );
            CHECKPOINT;
            """
        )
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'tight_facts', 'SELECT * FROM tight_facts', 'none')",
            [str(tzdb_path)],
        ).fetchone()
        assert row is not None and row[0] == row_count
    finally:
        writer.close()

    return ref_db, shell_db


def test_gpu_scheduler_tight_vram_512mb_auto_cpu_gpu_reclaim_and_readable_fallback(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db = _create_tight_vram_switch_db(tmp_path, row_count=16_000_000)

    switch_script = f"""
{_COMMON_HELPER_SNIPPET}
import duckdb, tenzza

sql_dense = (
    "SELECT grp, COUNT(*) AS cnt, SUM(p0) AS s0, SUM(p1) AS s1, SUM(p2) AS s2, SUM(p3) AS s3 "
    "FROM tight_facts GROUP BY grp"
)
sql_sel = (
    "SELECT grp, COUNT(*) AS cnt, SUM(p0) AS s0, SUM(p1) AS s1, SUM(p2) AS s2, SUM(p3) AS s3 "
    "FROM tight_facts WHERE sel_k = 7 GROUP BY grp"
)
ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
exp_dense = ref_con.execute(sql_dense).fetchall()
exp_sel = ref_con.execute(sql_sel).fetchall()
ref_con.close()

con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="auto", read_only=True, cpu_threads=4)
try:
    # 1. Cold 'auto' routes OOC query to GpuScheduler with zero resident column-store cache.
    r_auto = con.execute(sql_dense).fetchall()
    assert_rows_equal(r_auto, exp_dense, label="512mb:cold_auto")
    st1 = tenzza.scheduler_stats(con)
    ss1 = tenzza.storage_stats(con)
    assert st1.scheduler_policy == "auto", st1
    assert st1.active_scheduler == "gpu", st1
    assert st1.waves_executed > 0, st1
    assert st1.gpu_fallback_to_cpu_count == 0, st1
    assert ss1["resident_bytes"] == 0, ss1

    # 2. Switch to 'cpu' -> loads unpinned columns into GpuColumnStore, filling most of 512 MiB budget.
    con.execute("SET tenzza_scheduler = 'cpu'")
    assert_rows_equal(con.execute(sql_sel).fetchall(), exp_sel, label="512mb:cpu_fill")
    st2 = tenzza.scheduler_stats(con)
    ss2 = tenzza.storage_stats(con)
    assert st2.scheduler_policy == "cpu", st2
    assert st2.active_scheduler == "cpu", st2
    assert ss2["resident_bytes"] > (256 << 20), ss2

    # 3. Switch BACK to 'gpu' (direct SQL): must reclaim unpinned cache and succeed on GpuScheduler.
    con.execute("SET tenzza_scheduler = 'gpu'")
    r_gpu = con.execute(sql_dense).fetchall()
    assert_rows_equal(r_gpu, exp_dense, label="512mb:gpu_direct_reclaim")
    st3 = tenzza.scheduler_stats(con)
    ss3 = tenzza.storage_stats(con)
    assert st3.scheduler_policy == "gpu", st3
    assert st3.active_scheduler == "gpu", st3
    assert st3.waves_executed > 0, st3
    assert st3.gpu_fallback_to_cpu_count == 0, st3
    assert st3.last_fallback_reason == "", st3
    assert ss3["resident_bytes"] < ss2["resident_bytes"], (ss3, ss2)
    assert ss3["eviction_count"] > ss2["eviction_count"], (ss3, ss2)

    # 4. Re-fill store via 'cpu', then PREPARE/EXECUTE under 'gpu' -> also reclaims cleanly.
    con.execute("SET tenzza_scheduler = 'cpu'")
    con.execute("PREPARE p_tight AS " + sql_sel)
    assert_rows_equal(con.execute("EXECUTE p_tight").fetchall(), exp_sel, label="512mb:prep_cpu_refill")
    ss4 = tenzza.storage_stats(con)
    assert ss4["resident_bytes"] > (256 << 20), ss4

    con.execute("SET tenzza_scheduler = 'gpu'")
    r_gpu2 = con.execute("EXECUTE p_tight").fetchall()
    assert_rows_equal(r_gpu2, exp_sel, label="512mb:prep_gpu_reclaim")
    st5 = tenzza.scheduler_stats(con)
    ss5 = tenzza.storage_stats(con)
    assert st5.active_scheduler == "gpu", st5
    assert st5.waves_executed > 0, st5
    assert st5.gpu_fallback_to_cpu_count == 0, st5
    assert st5.last_fallback_reason == "", st5
    assert ss5["resident_bytes"] < ss4["resident_bytes"], (ss5, ss4)
    assert ss5["eviction_count"] > ss4["eviction_count"], (ss5, ss4)
    assert query_live_vram_bytes(0) == 0
finally:
    con.close()
print("TIGHT_512MB_SWITCH_RECLAIM_OK")
"""
    res = _run_isolated_python(
        switch_script,
        env_overrides={"TENZZA_VRAM_BUDGET_MB": "512"},
        timeout=240,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "TIGHT_512MB_SWITCH_RECLAIM_OK" in res.stdout

    # 5. Verify readable symbolic fallback reason (no raw scan_agg_rc_-N) on forced bounds failure.
    fallback_script = f"""
{_COMMON_HELPER_SNIPPET}
import duckdb, tenzza

sql = (
    "SELECT grp, COUNT(*) AS cnt, SUM(p0) AS s0, SUM(p1) AS s1, SUM(p2) AS s2, SUM(p3) AS s3 "
    "FROM tight_facts GROUP BY grp"
)
ref_con = duckdb.connect({str(ref_db)!r}, read_only=True)
expected = ref_con.execute(sql).fetchall()
ref_con.close()

con = tenzza.connect({str(shell_db)!r}, mode="auto", device={gpu_device!r}, scheduler="gpu", read_only=True, cpu_threads=4)
try:
    rows = con.execute(sql).fetchall()
    assert_rows_equal(rows, expected, label="8mb:readable_fallback_parity")
    st = tenzza.scheduler_stats(con)
    assert st.gpu_fallback_to_cpu_count >= 1, st
    assert st.last_fallback_reason.startswith("[OWNER:AQE_RUNTIME] "), st
    assert "_rc_-" not in st.last_fallback_reason, st
    assert "scan_agg_rc_" not in st.last_fallback_reason, st
    assert (
        "vram_headroom_or_chunk_bounds" in st.last_fallback_reason
        or "device_oom" in st.last_fallback_reason
    ), st
finally:
    con.close()
print("READABLE_FALLBACK_REASON_OK")
"""
    res_fb = _run_isolated_python(
        fallback_script,
        env_overrides={"TENZZA_VRAM_BUDGET_MB": "8"},
        timeout=240,
    )
    assert res_fb.returncode == 0, f"stdout:\n{res_fb.stdout}\nstderr:\n{res_fb.stderr}"
    assert "READABLE_FALLBACK_REASON_OK" in res_fb.stdout
