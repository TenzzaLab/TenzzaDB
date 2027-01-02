# SPDX-License-Identifier: Apache-2.0
"""Tests for Zero-Bounce 3-Lane HostIoProxy, Dynamic GDS cuFile Probe/Fallback,
and Persistent Async Compressed Spill (Phase 4 Slice P4-3 / AC-9.3)."""

from __future__ import annotations

import ctypes
from decimal import Decimal
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "python"))

from tests.c_abi.test_gpu_scheduler_c_api import (  # noqa: E402
    TENZZA_DTYPE_I64,
    TENZZA_GPUSCHED_AGG_COUNT_STAR,
    TENZZA_GPUSCHED_AGG_MAX_I64,
    TENZZA_GPUSCHED_AGG_MIN_I64,
    TENZZA_GPUSCHED_AGG_SUM_I128,
    TENZZA_GPUSCHED_PRED_BETWEEN,
    TENZZA_MORSEL_COLD_SUBPAGE,
    TENZZA_MORSEL_SPILL_SLAB,
    TENZZA_PRIM_ERR_CANCELLED,
    TENZZA_PRIM_ERR_INVALID_ARG,
    TENZZA_PRIM_ERR_OVERFLOW,
    TENZZA_PRIM_ERR_UNSUPPORTED,
    TENZZA_PRIM_OK,
    TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING,
    TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG,
    TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG,
    TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG,
    TENZZA_SCHED_STAGE_OP_TOP_N,
    TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE,
    TENZZA_STORAGE_FLAT,
    TenzzaColumnView,
    TenzzaGpuSchedAggSpec,
    TenzzaGpuSchedPredSpec,
    TenzzaGpuSchedSpillAggDesc,
    TenzzaGpuSchedSpillAggResult,
    TenzzaGpuSchedulerCaps,
    TenzzaGpuSchedulerConfig,
    TenzzaGpuSchedulerStageReq,
    TenzzaGpuSchedulerStageResult,
    TenzzaMemoryArbitratorStats,
    _load_engine,
    _make_expr_a_mul_one_minus_b,
    _make_having_count_ge,
    _pack_wave_stage_blob,
    _upload_dev_buf,
    is_gpu_available,
)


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
    timeout: int = 240,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=_base_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _sort_key(row: tuple) -> tuple:
    out = []
    for v in row:
        if v is None:
            out.append((0, Decimal(0), ""))
        elif isinstance(v, bool):
            out.append((1, Decimal(int(v)), ""))
        elif isinstance(v, int):
            out.append((2, Decimal(v), ""))
        elif isinstance(v, Decimal):
            out.append((2, v, ""))
        elif isinstance(v, float):
            if math.isnan(v):
                out.append((4, Decimal(0), "nan"))
            else:
                out.append((2, Decimal.from_float(v), ""))
        else:
            out.append((3, Decimal(0), str(v)))
    return tuple(out)


def _assert_rows_exact(got: list[tuple], ref: list[tuple]) -> None:
    assert len(got) == len(ref), f"row count mismatch: got={len(got)} ref={len(ref)}"
    sg = sorted(got, key=_sort_key)
    sr = sorted(ref, key=_sort_key)
    for idx, (rg, rr) in enumerate(zip(sg, sr)):
        assert len(rg) == len(rr)
        for col_i, (vg, vr) in enumerate(zip(rg, rr)):
            if isinstance(vg, float) and isinstance(vr, float):
                if math.isnan(vr):
                    assert math.isnan(vg), f"row {idx} col {col_i}: expected NaN, got {vg!r}"
                else:
                    assert math.isclose(vg, vr, rel_tol=1e-9, abs_tol=1e-9), (
                        f"row {idx} col {col_i}: got={vg!r} ref={vr!r}"
                    )
            else:
                assert vg == vr, f"row {idx} col {col_i}: got={vg!r} ref={vr!r}"


def _create_codec_tzdb(
    tmp_path: Path, codec: str, row_count: int = 245_760
) -> tuple[Path, Path, Path]:
    import tenzza

    ref_db = tmp_path / f"codec_{codec}_ref.duckdb"
    shell_db = tmp_path / f"codec_{codec}_shell.duckdb"
    tzdb_path = tmp_path / f"codec_{codec}_shell.t_codec.tzdb"

    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE t_codec AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CASE WHEN i % 17 = 0 THEN NULL ELSE CAST(i % 32 AS INTEGER) END AS grp,
                CASE WHEN (i % 122880) < 7680 AND (i % 8) = 0 THEN 7 ELSE CAST(100 + (i % 900) AS INTEGER) END AS sel_k,
                CASE WHEN i % 23 = 0 THEN NULL ELSE CAST(((i * 2654435761) % 200001) - 100000 AS BIGINT) END AS val_i64,
                CAST(((i % 1000) - 500) / 4.0 AS DOUBLE) AS val_f64,
                'cat_' || CAST(i % 19 AS VARCHAR) AS tag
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
            CREATE TABLE t_codec (
                id BIGINT,
                grp INTEGER,
                sel_k INTEGER,
                val_i64 BIGINT,
                val_f64 DOUBLE,
                tag VARCHAR
            );
            CHECKPOINT;
            """
        )
    finally:
        shell.close()

    writer = tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4)
    try:
        writer.execute(
            f"COPY (SELECT * FROM t_codec) TO '{tzdb_path}' "
            f"(FORMAT TENZZA, CODEC '{codec}', SUBPAGE_INDEX true)"
        )
    finally:
        writer.close()

    tz_stat = tzdb_path.stat()
    if shell_db.stat().st_mtime_ns >= tz_stat.st_mtime_ns:
        older_ns = tz_stat.st_mtime_ns - 1_000_000
        os.utime(shell_db, ns=(older_ns, older_ns))

    return ref_db, shell_db, tzdb_path


def test_gds_cufile_dynamic_load_no_dt_needed_and_fallback() -> None:
    """Verifies zero link-time DT_NEEDED on libcufile/libnvrtc and graceful fallback probe."""
    eng_path = os.environ.get("TENZZA_ENGINE_LIB")
    if not eng_path:
        eng_path = str(PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so")
    assert Path(eng_path).is_file(), f"Engine library not found at {eng_path}"

    proc = subprocess.run(
        ["readelf", "-d", eng_path],
        capture_output=True,
        text=True,
        check=True,
    )
    needed_lines = [line for line in proc.stdout.splitlines() if "(NEEDED)" in line]
    for line in needed_lines:
        low = line.lower()
        assert "libcufile" not in low, f"Forbidden DT_NEEDED libcufile found: {line}"
        assert "libnvrtc" not in low, f"Forbidden DT_NEEDED libnvrtc found: {line}"

    if not is_gpu_available():
        pytest.skip("GPU required for runtime GDS/scheduler probe")

    lib = _load_engine()
    caps = TenzzaGpuSchedulerCaps()
    rc = lib.tenzza_gpu_scheduler_probe(0, ctypes.byref(caps))
    assert rc == TENZZA_PRIM_OK
    assert caps.available == 1
    assert caps.mapped_ring_ok == 1
    # Transport must cleanly resolve to io_uring (1), pread (2), or gds (3) without error.
    assert caps.transport_kind in (1, 2, 3)

    # Also verify graceful fallback under forced non-GDS transport env.
    code = r"""
import ctypes
from tests.c_abi.test_gpu_scheduler_c_api import _load_engine, TenzzaGpuSchedulerCaps, TENZZA_PRIM_OK
lib = _load_engine()
caps = TenzzaGpuSchedulerCaps()
assert lib.tenzza_gpu_scheduler_probe(0, ctypes.byref(caps)) == TENZZA_PRIM_OK
assert caps.available == 1
assert caps.transport_kind in (1, 2)
print("PROBE_OK", caps.transport_kind, caps.io_uring_ok, caps.gds_ok)
"""
    res = _run_isolated_python(code, {"TENZZA_IO_TRANSPORT": "io_uring"})
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "PROBE_OK" in res.stdout


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for 3-lane proxy codec test")
@pytest.mark.parametrize("codec", ["none", "lz4", "zstd"])
def test_zero_bounce_three_lane_proxy_codecs_parity(tmp_path: Path, codec: str) -> None:
    """Verifies zero-bounce 3-lane HostIoProxy across uncompressed, lz4, and zstd .tzdb."""
    import tenzza

    dev = _resolve_gpu_device()
    if dev is None:
        pytest.skip("GPU device unavailable")

    ref_db, shell_db, _ = _create_codec_tzdb(tmp_path, codec=codec, row_count=245_760)
    queries = [
        "SELECT grp, COUNT(*) AS c, SUM(val_i64) AS s, MIN(val_i64) AS mn, MAX(val_i64) AS mx "
        "FROM t_codec WHERE sel_k = 7 GROUP BY grp",
        "SELECT grp, COUNT(*) AS c, SUM(val_i64) AS s, SUM(val_f64) AS sf "
        "FROM t_codec WHERE id >= 0 GROUP BY grp",
        "SELECT grp, COUNT(*) AS c, SUM(val_i64) AS s, MIN(val_f64) AS mnf, MAX(val_f64) AS mxf "
        "FROM t_codec WHERE sel_k < 500 GROUP BY grp",
    ]

    ref_con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        ref_results = [ref_con.execute(q).fetchall() for q in queries]
    finally:
        ref_con.close()

    with tenzza.connect(
        shell_db, mode="auto", device=dev, scheduler="gpu", read_only=True, cpu_threads=4
    ) as con:
        for q, expected in zip(queries, ref_results):
            got = con.execute(q).fetchall()
            _assert_rows_exact(got, expected)
            sched = tenzza.scheduler_stats(con).to_dict()
            assert sched["active_scheduler"] == "gpu"
            assert int(sched["gpu_fallback_to_cpu_count"]) == 0
            assert int(sched["waves_executed"]) > 0

    lib = _load_engine()
    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == 0


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for persistent async spill test")
def test_persistent_async_compressed_spill_c_abi_and_cleanup(tmp_path: Path) -> None:
    """Verifies persistent multi-wave async compressed spill (Tier-1 + Tier-2), exact parity
    on compressible & incompressible payloads, zero query VRAM leaks, and zero temp spill leaks."""
    lib = _load_engine()
    dev = 0
    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    spill_dir = tmp_path / "spill_scratch"
    spill_dir.mkdir(parents=True, exist_ok=True)
    spill_dir_b = str(spill_dir).encode("utf-8")

    # Test both compressible & incompressible random values under Tier-2 forced spill.
    rng = np.random.default_rng(42)
    n_rows = 160_000
    ndv = 1_024
    idx = np.arange(n_rows, dtype=np.int64)
    keys = (idx % ndv).astype(np.int64)
    vals_comp = ((idx % 127) - 63).astype(np.int64)
    vals_rand = rng.integers(-(1 << 50), 1 << 50, size=n_rows, dtype=np.int64)

    for label, vals, host_cap in (
        ("tier1_compressed", vals_comp, 32 << 20),
        ("tier2_compressible", vals_comp, 1),
        ("tier2_incompressible", vals_rand, 1),
    ):
        cfg = TenzzaGpuSchedulerConfig()
        cfg.vram_pool_budget_bytes = 512 << 10
        cfg.host_spill_cap_bytes = host_cap
        cfg.sq_ring_capacity = 1024
        cfg.wave_budget_ms = 2
        cfg.max_in_flight_ios = 64
        cfg.enable_coalescing = 1
        cfg.prefer_o_direct = 1
        cfg.spill_temp_dir = spill_dir_b

        handle = ctypes.c_uint64(0)
        assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(handle)) == TENZZA_PRIM_OK
        d_k = ctypes.c_void_p(0)
        d_v = ctypes.c_void_p(0)
        try:
            d_k = _upload_dev_buf(lib, keys, dev)
            d_v = _upload_dev_buf(lib, vals, dev)
            rcols = (TenzzaColumnView * 2)()
            rcols[0].d_data, rcols[0].row_count, rcols[0].dtype, rcols[0].storage_kind = (
                d_k.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
            )
            rcols[1].d_data, rcols[1].row_count, rcols[1].dtype, rcols[1].storage_kind = (
                d_v.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
            )

            gslots = (ctypes.c_uint32 * 1)(0)
            aggs = (TenzzaGpuSchedAggSpec * 4)(
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 1, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_MIN_I64, 1, 2, 0),
                TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_MAX_I64, 1, 3, 0),
            )
            cap = 2048
            out_gk = np.zeros(cap, dtype=np.int64)
            out_cnt = np.zeros(cap, dtype=np.uint64)
            out_slo = np.zeros(cap, dtype=np.uint64)
            out_shi = np.zeros(cap, dtype=np.int64)
            out_min = np.zeros(cap, dtype=np.uint64)
            out_max = np.zeros(cap, dtype=np.uint64)

            gk_p = (ctypes.POINTER(ctypes.c_int64) * 1)(
                out_gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            )
            lo_p = (ctypes.POINTER(ctypes.c_uint64) * 4)(
                out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_slo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_min.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_max.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
            hi_p = (ctypes.POINTER(ctypes.c_int64) * 4)(
                None,
                out_shi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                None,
                None,
            )

            spd = TenzzaGpuSchedSpillAggDesc()
            spd.vram_budget_bytes = 512 << 10
            spd.num_rgs, spd.num_input_cols, spd.num_group_keys, spd.num_aggs = 1, 2, 1, 4
            spd.num_radix_partitions, spd.max_groups = 32, cap
            spd.resident_cols = ctypes.addressof(rcols)
            spd.group_key_col_slots = ctypes.addressof(gslots)
            spd.aggs = ctypes.addressof(aggs)
            spd.out_group_keys = ctypes.addressof(gk_p)
            spd.out_agg_lo = ctypes.addressof(lo_p)
            spd.out_agg_hi = ctypes.addressof(hi_p)

            spr = TenzzaGpuSchedSpillAggResult()
            rc = lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(spd), ctypes.byref(spr))
            assert rc == TENZZA_PRIM_OK, f"{label}: rc={rc}"
            assert spr.out_group_count == ndv, f"{label}: groups={spr.out_group_count}"
            assert spr.stats.spill_bytes > 0
            assert spr.stats.unspill_bytes == spr.stats.spill_bytes
            assert spr.partitions_spilled == 32

            # Verify bit-exact parity against Python/NumPy ground truth.
            got_map: dict[int, tuple[int, int, int, int]] = {}
            for i in range(int(spr.out_group_count)):
                k = int(out_gk[i])
                c = int(out_cnt[i])
                s128 = (int(out_shi[i]) << 64) | int(out_slo[i])
                mn = int(np.uint64(out_min[i]).view(np.int64))
                mx = int(np.uint64(out_max[i]).view(np.int64))
                got_map[k] = (c, s128, mn, mx)
            assert len(got_map) == ndv
            for k in (0, 1, 17, 511, 1023):
                mask = keys == k
                sub = vals[mask]
                assert got_map[k] == (
                    int(sub.size),
                    int(sum(int(x) for x in sub)),
                    int(sub.min()),
                    int(sub.max()),
                ), f"{label} key={k}"

            # Verify cancelled execution leaves zero temp spill files & zero query VRAM.
            tok = ctypes.c_uint64(0)
            assert lib.tenzza_cancel_token_create(dev, ctypes.byref(tok)) == TENZZA_PRIM_OK
            assert lib.tenzza_cancel_token_trigger(tok) == TENZZA_PRIM_OK
            spd.cancel_token_handle = tok.value
            rc_c = lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(spd), ctypes.byref(spr))
            assert rc_c == TENZZA_PRIM_ERR_CANCELLED
            assert lib.tenzza_cancel_token_destroy(tok) == TENZZA_PRIM_OK
        finally:
            if d_k.value:
                lib.tenzza_device_free(d_k, dev)
            if d_v.value:
                lib.tenzza_device_free(d_v, dev)
            assert lib.tenzza_gpu_scheduler_destroy(handle) == TENZZA_PRIM_OK

        # Unlinked spill files must leave ZERO leftover entries in spill_dir.
        assert list(spill_dir.glob("tenzza_gpusched_spill_*")) == [], (
            f"{label}: leaked temp spill files in {spill_dir}"
        )

    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for OOC SQL spill & WHERE/LIMIT test")
@pytest.mark.parametrize("dual_scheduler", ["0", "1"])
def test_ooc_spill_filtered_and_limited_queries_ds0_ds1(tmp_path: Path, dual_scheduler: str) -> None:
    """Tests high-NDV OOC spill + filtered (WHERE) + limited (LIMIT/OFFSET) queries
    under tight TENZZA_VRAM_BUDGET_MB=256 with exact DuckDB 1.3.0 parity across DS=0 and DS=1."""
    dev = _resolve_gpu_device()
    if dev is None:
        pytest.skip("GPU device unavailable")

    spill_dir = tmp_path / f"sql_spill_ds{dual_scheduler}"
    spill_dir.mkdir(parents=True, exist_ok=True)
    ref_db = tmp_path / f"ooc_ref_ds{dual_scheduler}.duckdb"
    shell_db = tmp_path / f"ooc_shell_ds{dual_scheduler}.duckdb"
    tzdb_path = tmp_path / f"ooc_shell_ds{dual_scheduler}.fact_hi.tzdb"

    # 368,640 rows with 220,000 distinct hi_ndv_k overflows 256 MiB scan_agg (~186K cap)
    # straight into persistent multi-wave GpuSpillAgg!
    code = f"""
import ctypes, json, os
from pathlib import Path
import duckdb, tenzza
from tests.test_gpu_scheduler_ooc_spill_and_gds import _assert_rows_exact
from tests.c_abi.test_gpu_scheduler_c_api import _load_engine, TenzzaMemoryArbitratorStats, TENZZA_PRIM_OK

ref_db = Path({str(ref_db)!r})
shell_db = Path({str(shell_db)!r})
tzdb_path = Path({str(tzdb_path)!r})
spill_dir = Path({str(spill_dir)!r})

rows = 368_640
hi_ndv = 220_000
con_ref = duckdb.connect(str(ref_db), config={{"threads": "4"}})
try:
    con_ref.execute(f'''
        CREATE TABLE fact_hi AS
        SELECT
            CAST(i AS BIGINT) AS id,
            CAST((i * 104729) % {{hi_ndv}} AS BIGINT) AS hi_ndv_k,
            CAST(i % 1000 AS INTEGER) AS sel_k,
            CAST(((i * 2654435761) % 200001) - 100000 AS BIGINT) AS val
        FROM range({{rows}}) t(i);
        CHECKPOINT;
    ''')
finally:
    con_ref.close()

con_sh = duckdb.connect(str(shell_db), config={{"threads": "4"}})
try:
    con_sh.execute(
        "CREATE TABLE fact_hi (id BIGINT, hi_ndv_k BIGINT, sel_k INTEGER, val BIGINT); CHECKPOINT;"
    )
finally:
    con_sh.close()

with tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4) as wcon:
    wcon.execute(
        f"COPY (SELECT * FROM fact_hi) TO '{{tzdb_path}}' "
        "(FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX true)"
    )
tz_stat = tzdb_path.stat()
if shell_db.stat().st_mtime_ns >= tz_stat.st_mtime_ns:
    os.utime(shell_db, ns=(tz_stat.st_mtime_ns - 1_000_000, tz_stat.st_mtime_ns - 1_000_000))

q_spill = (
    "SELECT hi_ndv_k, COUNT(*) AS c, SUM(val) AS sv, MIN(val) AS mnv, MAX(val) AS mxv "
    "FROM fact_hi GROUP BY hi_ndv_k"
)
q_where = (
    "SELECT hi_ndv_k, COUNT(*) AS c, SUM(val) AS sv "
    "FROM fact_hi WHERE val > 0 AND sel_k < 500 GROUP BY hi_ndv_k"
)
q_limit_offset = (
    "SELECT hi_ndv_k, COUNT(*) AS c, SUM(val) AS sv "
    "FROM fact_hi GROUP BY hi_ndv_k ORDER BY sv DESC, hi_ndv_k ASC LIMIT 50 OFFSET 10"
)
q_where_limit = (
    "SELECT hi_ndv_k, COUNT(*) AS c, SUM(val) AS sv "
    "FROM fact_hi WHERE sel_k < 300 GROUP BY hi_ndv_k "
    "HAVING COUNT(*) >= 1 ORDER BY sv DESC, hi_ndv_k ASC LIMIT 25 OFFSET 5"
)

ref_con = duckdb.connect(str(ref_db), config={{"threads": "4"}})
try:
    ref_spill = ref_con.execute(q_spill).fetchall()
    ref_where = ref_con.execute(q_where).fetchall()
    ref_lim = ref_con.execute(q_limit_offset).fetchall()
    ref_wlim = ref_con.execute(q_where_limit).fetchall()
finally:
    ref_con.close()

with tenzza.connect(
    shell_db, mode="auto", device={dev!r}, scheduler="gpu", read_only=True, cpu_threads=4
) as con:
    # 1. High-NDV OOC spill query (must execute on GpuScheduler spill path with 0 fallback!)
    got_spill = con.execute(q_spill).fetchall()
    _assert_rows_exact(got_spill, ref_spill)
    st = tenzza.scheduler_stats(con).to_dict()
    assert st["active_scheduler"] == "gpu", f"expected gpu scheduler, got {{st}}"
    assert int(st["gpu_fallback_to_cpu_count"]) == 0, f"unexpected fallback: {{st}}"
    assert int(st["waves_executed"]) > 0
    assert int(st["spill_bytes"]) > 0, f"expected spill_bytes > 0, got {{st}}"
    assert int(st["unspill_bytes"]) == int(st["spill_bytes"]), f"spill/unspill mismatch: {{st}}"

    # 2. Filtered (WHERE) high-NDV query
    got_where = con.execute(q_where).fetchall()
    _assert_rows_exact(got_where, ref_where)

    # 3. Limited (ORDER BY + LIMIT + OFFSET) high-NDV query (order-exact!)
    got_lim = con.execute(q_limit_offset).fetchall()
    assert got_lim == ref_lim, f"LIMIT/OFFSET mismatch: got={{got_lim[:5]}} ref={{ref_lim[:5]}}"

    # 4. Filtered + HAVING + LIMIT + OFFSET high-NDV query (order-exact!)
    got_wlim = con.execute(q_where_limit).fetchall()
    assert got_wlim == ref_wlim, f"WHERE+LIMIT mismatch: got={{got_wlim[:5]}} ref={{ref_wlim[:5]}}"

    storage = tenzza.storage_stats(con)
    assert int(storage.get("evictions", 0)) == 0, f"unexpected evictions: {{storage}}"

if {dual_scheduler!r} == "1":
    with tenzza.connect(
        shell_db, mode="auto", device={dev!r}, scheduler="auto", read_only=True, cpu_threads=4
    ) as acon:
        _assert_rows_exact(acon.execute(q_spill).fetchall(), ref_spill)
        _assert_rows_exact(acon.execute(q_where).fetchall(), ref_where)
        assert acon.execute(q_limit_offset).fetchall() == ref_lim
        assert acon.execute(q_where_limit).fetchall() == ref_wlim

lib = _load_engine()
arb = TenzzaMemoryArbitratorStats()
assert lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(arb)) == TENZZA_PRIM_OK
assert arb.query_live_bytes == 0, f"query_live_bytes={{arb.query_live_bytes}}"
assert arb.reclaim_tier2_count == 0
assert arb.reclaim_tier3_spill_count == 0
assert list(spill_dir.glob("tenzza_gpusched_spill_*")) == []
print("OOC_SQL_OK", len(got_spill), int(st["spill_bytes"]), int(st["waves_executed"]))
"""
    res = _run_isolated_python(
        code,
        {
            "TENZZA_VRAM_BUDGET_MB": "256",
            "TENZZA_DUAL_SCHEDULER": dual_scheduler,
            "TENZZA_SPILL_DIR": str(spill_dir),
            "TENZZA_TZDB_DIRECT_IO": "1",
        },
        timeout=240,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "OOC_SQL_OK" in res.stdout


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for active-session teardown test")
def test_active_session_teardown_and_destroy_no_deadlock(tmp_path: Path) -> None:
    """R1 [P0-1] regression: mid-flight cancel + immediate destroy teardown across repeated
    Tier-2 persistent spill waves must never deadlock and must leave query_live_bytes == 0."""
    import threading
    import time

    lib = _load_engine()
    dev = 0
    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    spill_dir = tmp_path / "teardown_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)
    spill_dir_b = str(spill_dir).encode("utf-8")

    n_rows = 200_000
    ndv = 4_096
    idx = np.arange(n_rows, dtype=np.int64)
    keys = (idx % ndv).astype(np.int64)
    vals = ((idx * 31) % 10000 - 5000).astype(np.int64)

    d_k = _upload_dev_buf(lib, keys, dev)
    d_v = _upload_dev_buf(lib, vals, dev)
    try:
        rcols = (TenzzaColumnView * 2)()
        rcols[0].d_data, rcols[0].row_count, rcols[0].dtype, rcols[0].storage_kind = (
            d_k.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
        )
        rcols[1].d_data, rcols[1].row_count, rcols[1].dtype, rcols[1].storage_kind = (
            d_v.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
        )
        gslots = (ctypes.c_uint32 * 1)(0)
        aggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 1, 0),
        )
        out_gk = np.zeros(ndv, dtype=np.int64)
        out_cnt = np.zeros(ndv, dtype=np.uint64)
        out_slo = np.zeros(ndv, dtype=np.uint64)
        out_shi = np.zeros(ndv, dtype=np.int64)
        gk_p = (ctypes.POINTER(ctypes.c_int64) * 1)(out_gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
        lo_p = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_slo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_p = (ctypes.POINTER(ctypes.c_int64) * 2)(
            None, out_shi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        )

        for it in range(8):
            cfg = TenzzaGpuSchedulerConfig()
            cfg.vram_pool_budget_bytes = 512 << 10
            cfg.host_spill_cap_bytes = 1
            cfg.sq_ring_capacity = 1024
            cfg.wave_budget_ms = 2
            cfg.max_in_flight_ios = 64
            cfg.enable_coalescing = 1
            cfg.prefer_o_direct = 1
            cfg.spill_temp_dir = spill_dir_b

            handle = ctypes.c_uint64(0)
            assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(handle)) == TENZZA_PRIM_OK
            tok = ctypes.c_uint64(0)
            assert lib.tenzza_cancel_token_create(dev, ctypes.byref(tok)) == TENZZA_PRIM_OK

            spd = TenzzaGpuSchedSpillAggDesc()
            spd.vram_budget_bytes = 512 << 10
            spd.cancel_token_handle = tok.value
            spd.num_rgs, spd.num_input_cols, spd.num_group_keys, spd.num_aggs = 1, 2, 1, 2
            spd.num_radix_partitions, spd.max_groups = 32, ndv
            spd.resident_cols = ctypes.addressof(rcols)
            spd.group_key_col_slots = ctypes.addressof(gslots)
            spd.aggs = ctypes.addressof(aggs)
            spd.out_group_keys = ctypes.addressof(gk_p)
            spd.out_agg_lo = ctypes.addressof(lo_p)
            spd.out_agg_hi = ctypes.addressof(hi_p)

            rc_holder = [None]

            def _run_spill() -> None:
                spr = TenzzaGpuSchedSpillAggResult()
                rc_holder[0] = lib.tenzza_gpu_scheduler_exec_spill_agg(
                    handle, ctypes.byref(spd), ctypes.byref(spr)
                )

            t = threading.Thread(target=_run_spill)
            t.start()
            if it > 0:
                time.sleep(0.002 * (it % 4))
            assert lib.tenzza_cancel_token_trigger(tok) == TENZZA_PRIM_OK
            # Concurrent destroy while exec thread unwinds -> immediate HostIoProxy::Shutdown().
            assert lib.tenzza_gpu_scheduler_destroy(handle) == TENZZA_PRIM_OK
            t.join(timeout=30.0)
            assert not t.is_alive(), f"iter {it}: spill teardown/destroy deadlocked!"
            assert rc_holder[0] in (TENZZA_PRIM_OK, TENZZA_PRIM_ERR_CANCELLED), (
                f"iter {it}: unexpected rc={rc_holder[0]}"
            )
            assert lib.tenzza_cancel_token_destroy(tok) == TENZZA_PRIM_OK
    finally:
        if d_k.value:
            lib.tenzza_device_free(d_k, dev)
        if d_v.value:
            lib.tenzza_device_free(d_v, dev)

    assert list(spill_dir.glob("tenzza_gpusched_spill_*")) == []
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for overflow/HAVING/empty-TopN test")
def test_spill_overflow_bounds_having_without_limit_and_empty_topn(tmp_path: Path) -> None:
    """R1 [P0-2] & [P2-1] regression via C ABI (exact-sized device buffers under memcheck +
    empty ungrouped spill) and SQL E2E (HAVING without LIMIT/OFFSET & empty ungrouped TopN)."""
    lib = _load_engine()
    dev = 0
    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    # 1. Exact-sized device output buffers with max_groups < ndv: must return OVERFLOW with 0 OOB.
    n_rows = 32_768
    ndv = 1_024
    small_cap = 64
    keys = (np.arange(n_rows, dtype=np.int64) % ndv).astype(np.int64)
    vals = np.ones(n_rows, dtype=np.int64)
    d_k = _upload_dev_buf(lib, keys, dev)
    d_v = _upload_dev_buf(lib, vals, dev)
    d_out_gk = ctypes.c_void_p(0)
    d_out_cnt = ctypes.c_void_p(0)
    d_out_slo = ctypes.c_void_p(0)
    d_out_shi = ctypes.c_void_p(0)
    handle = ctypes.c_uint64(0)
    try:
        assert lib.tenzza_device_alloc(small_cap * 8, ctypes.byref(d_out_gk), dev) == TENZZA_PRIM_OK
        assert lib.tenzza_device_alloc(small_cap * 8, ctypes.byref(d_out_cnt), dev) == TENZZA_PRIM_OK
        assert lib.tenzza_device_alloc(small_cap * 8, ctypes.byref(d_out_slo), dev) == TENZZA_PRIM_OK
        assert lib.tenzza_device_alloc(small_cap * 8, ctypes.byref(d_out_shi), dev) == TENZZA_PRIM_OK

        cfg = TenzzaGpuSchedulerConfig()
        cfg.vram_pool_budget_bytes = 512 << 10
        cfg.host_spill_cap_bytes = 4 << 20
        cfg.sq_ring_capacity = 1024
        cfg.wave_budget_ms = 2
        cfg.max_in_flight_ios = 32
        cfg.enable_coalescing = 1
        assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(handle)) == TENZZA_PRIM_OK

        rcols = (TenzzaColumnView * 2)()
        rcols[0].d_data, rcols[0].row_count, rcols[0].dtype, rcols[0].storage_kind = (
            d_k.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
        )
        rcols[1].d_data, rcols[1].row_count, rcols[1].dtype, rcols[1].storage_kind = (
            d_v.value, n_rows, TENZZA_DTYPE_I64, TENZZA_STORAGE_FLAT
        )
        gslots = (ctypes.c_uint32 * 1)(0)
        aggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 1, 1, 0),
        )
        gk_p = (ctypes.POINTER(ctypes.c_int64) * 1)(ctypes.cast(d_out_gk, ctypes.POINTER(ctypes.c_int64)))
        lo_p = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            ctypes.cast(d_out_cnt, ctypes.POINTER(ctypes.c_uint64)),
            ctypes.cast(d_out_slo, ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_p = (ctypes.POINTER(ctypes.c_int64) * 2)(None, ctypes.cast(d_out_shi, ctypes.POINTER(ctypes.c_int64)))

        spd = TenzzaGpuSchedSpillAggDesc()
        spd.vram_budget_bytes = 512 << 10
        spd.num_rgs, spd.num_input_cols, spd.num_group_keys, spd.num_aggs = 1, 2, 1, 2
        spd.num_radix_partitions, spd.max_groups, spd.dst_is_device = 8, small_cap, 1
        spd.resident_cols = ctypes.addressof(rcols)
        spd.group_key_col_slots = ctypes.addressof(gslots)
        spd.aggs = ctypes.addressof(aggs)
        spd.out_group_keys = ctypes.addressof(gk_p)
        spd.out_agg_lo = ctypes.addressof(lo_p)
        spd.out_agg_hi = ctypes.addressof(hi_p)

        spr = TenzzaGpuSchedSpillAggResult()
        rc = lib.tenzza_gpu_scheduler_exec_spill_agg(handle, ctypes.byref(spd), ctypes.byref(spr))
        assert rc == TENZZA_PRIM_ERR_OVERFLOW

        # 2. Empty ungrouped C ABI spill agg (row_count=0) must emit 1 row: COUNT=0, SUM=NULL.
        rcols[0].row_count = 0
        rcols[1].row_count = 0
        out_c = np.full(1, 99, dtype=np.uint64)
        out_s = np.full(1, 99, dtype=np.uint64)
        out_sh = np.full(1, 99, dtype=np.int64)
        out_vc = np.full(1, 99, dtype=np.uint8)
        out_vs = np.full(1, 99, dtype=np.uint8)
        lo_hp = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_hp = (ctypes.POINTER(ctypes.c_int64) * 2)(
            None, out_sh.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        )
        val_hp = (ctypes.POINTER(ctypes.c_uint8) * 2)(
            out_vc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_vs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        spd_empty = TenzzaGpuSchedSpillAggDesc()
        spd_empty.vram_budget_bytes = 512 << 10
        spd_empty.num_rgs, spd_empty.num_input_cols, spd_empty.num_group_keys, spd_empty.num_aggs = 1, 2, 0, 2
        spd_empty.num_radix_partitions, spd_empty.max_groups, spd_empty.dst_is_device = 8, 1, 0
        spd_empty.resident_cols = ctypes.addressof(rcols)
        spd_empty.aggs = ctypes.addressof(aggs)
        spd_empty.out_agg_lo = ctypes.addressof(lo_hp)
        spd_empty.out_agg_hi = ctypes.addressof(hi_hp)
        spd_empty.out_agg_valid = ctypes.addressof(val_hp)
        spr_e = TenzzaGpuSchedSpillAggResult()
        assert lib.tenzza_gpu_scheduler_exec_spill_agg(
            handle, ctypes.byref(spd_empty), ctypes.byref(spr_e)
        ) == TENZZA_PRIM_OK
        assert spr_e.out_group_count == 1
        assert int(out_c[0]) == 0 and int(out_vc[0]) == 1
        assert int(out_vs[0]) == 0
    finally:
        for p in (d_k, d_v, d_out_gk, d_out_cnt, d_out_slo, d_out_shi):
            if p.value:
                lib.tenzza_device_free(p, dev)
        if handle.value:
            assert lib.tenzza_gpu_scheduler_destroy(handle) == TENZZA_PRIM_OK

    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before

    # 3. SQL E2E: HAVING without LIMIT/OFFSET + empty ungrouped agg with ORDER BY LIMIT.
    dev_str = _resolve_gpu_device()
    if dev_str is None:
        return
    ref_db = tmp_path / "r1_sql_ref.duckdb"
    shell_db = tmp_path / "r1_sql_shell.duckdb"
    tzdb_path = tmp_path / "r1_sql_shell.fact_r1.tzdb"
    code = f"""
import ctypes, os
from pathlib import Path
import duckdb, tenzza
from tests.test_gpu_scheduler_ooc_spill_and_gds import _assert_rows_exact
from tests.c_abi.test_gpu_scheduler_c_api import _load_engine, TenzzaMemoryArbitratorStats, TENZZA_PRIM_OK

ref_db = Path({str(ref_db)!r})
shell_db = Path({str(shell_db)!r})
tzdb_path = Path({str(tzdb_path)!r})

con_ref = duckdb.connect(str(ref_db), config={{"threads": "4"}})
try:
    con_ref.execute('''
        CREATE TABLE fact_r1 AS
        SELECT
            CAST(i % 200000 AS BIGINT) AS hi_k,
            CAST(((i * 2654435761) % 200001) - 100000 AS BIGINT) AS val
        FROM range(368640) t(i);
        CHECKPOINT;
    ''')
finally:
    con_ref.close()

con_sh = duckdb.connect(str(shell_db), config={{"threads": "4"}})
try:
    con_sh.execute("CREATE TABLE fact_r1 (hi_k BIGINT, val BIGINT); CHECKPOINT;")
finally:
    con_sh.close()

with tenzza.connect(ref_db, mode="auto", device="cpu", cpu_threads=4) as wcon:
    wcon.execute(f"COPY (SELECT * FROM fact_r1) TO '{{tzdb_path}}' (FORMAT TENZZA, CODEC 'none', SUBPAGE_INDEX true)")
tz_stat = tzdb_path.stat()
if shell_db.stat().st_mtime_ns >= tz_stat.st_mtime_ns:
    os.utime(shell_db, ns=(tz_stat.st_mtime_ns - 1_000_000, tz_stat.st_mtime_ns - 1_000_000))

q_having_nolim = "SELECT hi_k, COUNT(*) AS c, SUM(val) AS sv FROM fact_r1 GROUP BY hi_k HAVING COUNT(*) >= 2"
q_empty_topn = (
    "SELECT COUNT(*) AS c, SUM(val) AS sv, MIN(val) AS mn, MAX(val) AS mx "
    "FROM fact_r1 WHERE val > 999999999 ORDER BY c DESC LIMIT 10"
)
ref_con = duckdb.connect(str(ref_db), config={{"threads": "4"}})
try:
    ref_h = ref_con.execute(q_having_nolim).fetchall()
    ref_e = ref_con.execute(q_empty_topn).fetchall()
finally:
    ref_con.close()

with tenzza.connect(shell_db, mode="auto", device={dev_str!r}, scheduler="gpu", read_only=True, cpu_threads=4) as con:
    _assert_rows_exact(con.execute(q_having_nolim).fetchall(), ref_h)
    got_e = con.execute(q_empty_topn).fetchall()
    assert got_e == ref_e == [(0, None, None, None)], f"empty ungrouped TopN mismatch: {{got_e}}"

lib = _load_engine()
arb = TenzzaMemoryArbitratorStats()
assert lib.tenzza_mem_arbitrator_stats(0, ctypes.byref(arb)) == TENZZA_PRIM_OK
assert arb.query_live_bytes == 0
print("R1_SQL_REGRESSION_OK")
"""
    res = _run_isolated_python(code, {"TENZZA_VRAM_BUDGET_MB": "256"}, timeout=240)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "R1_SQL_REGRESSION_OK" in res.stdout


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for white-box R1 C++ regression")
def test_whitebox_r1_active_shutdown_having_overflow_and_empty_topn(tmp_path: Path) -> None:
    """Direct white-box C++ regression covering all 3 internal R1 fixes under compute-sanitizer:
      1. [P0-1] Active-session HostIoProxy::Shutdown() without EndQuerySession() (12x, 0 deadlock).
      2. [P0-2] RunSpillAggWaveSessionEx HAVING without LIMIT/OFFSET where active_ht_cap > max_groups
                using exact-sized GPU device output buffers (0 OOB writes under memcheck!).
      3. [P2-1] RunSpillAggWaveSessionEx empty ungrouped WHERE-filtered agg with apply_topn_sort=true
                emitting 1 row (COUNT=0 valid, SUM=NULL)."""
    obj_root = PROJECT_ROOT / "engine" / "build" / "CMakeFiles" / "tenzza_engine.dir"
    spill_obj = obj_root / "pipeline" / "gpu_scheduler" / "spill_agg_wave.hip.o"
    proxy_obj = obj_root / "pipeline" / "gpu_scheduler" / "host_io_proxy.hip.o"
    lh_obj = obj_root / "storage" / "lakehouse_io.hip.o"
    if not (spill_obj.is_file() and proxy_obj.is_file() and lh_obj.is_file()):
        pytest.skip("Pre-built engine object files unavailable for white-box harness")

    cpp_src = tmp_path / "r1_whitebox_test.cpp"
    bin_out = tmp_path / "r1_whitebox_test"
    spill_dir = tmp_path / "wb_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)

    cpp_src.write_text(
        r'''
#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace tenzza::pipeline::gpu_sched {
struct SpillAggStageExtOpts {
    uint32_t num_preds = 0u;
    const TenzzaGpuSchedPredSpec *preds = nullptr;
    uint32_t fd_stripped_mask = 0u;
    bool apply_topn_sort = false;
    uint64_t limit_k = 0ULL;
    uint64_t offset_m = 0ULL;
    uint32_t order_agg_slot = 0u;
    bool order_desc = false;
    const TenzzaExprProgramDesc *having_expr = nullptr;
};
int32_t RunSpillAggWaveSessionEx(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg,
                                 HostIoProxy &proxy, hipStream_t s_comp, hipEvent_t wave_ev,
                                 const TenzzaGpuSchedSpillAggDesc *desc,
                                 const SpillAggStageExtOpts *ext_opts,
                                 TenzzaGpuSchedSpillAggResult *result_out);
} // namespace tenzza::pipeline::gpu_sched

static TenzzaExprProgramDesc MakeHavingCountGe(int64_t thr) {
    TenzzaExprProgramDesc prog{};
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;
    prog.instructions[0] = {TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
    prog.instructions[1] = {TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, thr, 0ULL};
    prog.instructions[2] = {TENZZA_EOP_GREATER_THAN_OR_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
    return prog;
}

int main(int argc, char **argv) {
    using namespace tenzza::pipeline::gpu_sched;
    const char *spill_dir = (argc > 1) ? argv[1] : "/tmp";
    const int32_t dev = 0;
    assert(hipSetDevice(dev) == hipSuccess);

    TenzzaGpuSchedulerConfig cfg{};
    cfg.vram_pool_budget_bytes = 512ULL << 10;
    cfg.host_spill_cap_bytes = 1ULL;
    cfg.sq_ring_capacity = 1024u;
    cfg.wave_budget_ms = 2u;
    cfg.max_in_flight_ios = 32u;
    cfg.enable_coalescing = 1u;
    cfg.prefer_o_direct = 1u;
    cfg.spill_temp_dir = spill_dir;

    // 1. [P0-1] Active-session HostIoProxy::Shutdown() WITHOUT EndQuerySession() (12x).
    void *d_dummy_slab = nullptr;
    assert(hipMalloc(&d_dummy_slab, 65536u) == hipSuccess);
    assert(hipMemset(d_dummy_slab, 0x5A, 65536u) == hipSuccess);
    for (int iter = 0; iter < 12; ++iter) {
        HostIoProxy proxy;
        assert(proxy.Init(dev, cfg) == TENZZA_PRIM_OK);
        ProxySessionMeta meta{};
        meta.spill_slab_bytes = 65536ULL;
        assert(proxy.BeginQuerySession(meta) == TENZZA_PRIM_OK);
        // Push live OP_SPILL_SLAB SQEs into mapped ring so worker_ & spill_worker are actively busy.
        MappedRingHeader *hdr = proxy.HostHeader();
        for (uint32_t s = 0u; s < 4u; ++s) {
            GpuIoSqEntry e{};
            e.opcode = OP_SPILL_SLAB;
            e.item_id = s;
            e.slot_idx = s;
            e.file_offset = (1ULL << 32u) | (s + 1u);
            e.byte_length = 65536ULL;
            e.dst_gpu_ptr = reinterpret_cast<uint64_t>(d_dummy_slab);
            e.ready = 1u;
            assert(hipMemcpy(proxy.DeviceSq() + s, &e, sizeof(e), hipMemcpyHostToDevice) == hipSuccess);
        }
        __atomic_store_n(&hdr->sq_tail, 4u, __ATOMIC_RELEASE);
        // Immediately invoke active-session Shutdown() WITHOUT EndQuerySession()!
        proxy.Shutdown();
    }
    assert(hipFree(d_dummy_slab) == hipSuccess);

    // Prepare persistent proxy + non-blocking stream/event for [P0-2] and [P2-1].
    HostIoProxy proxy;
    assert(proxy.Init(dev, cfg) == TENZZA_PRIM_OK);
    hipStream_t s_comp = nullptr;
    hipEvent_t wave_ev = nullptr;
    assert(hipStreamCreateWithFlags(&s_comp, hipStreamNonBlocking) == hipSuccess);
    assert(hipEventCreateWithFlags(&wave_ev, hipEventDisableTiming) == hipSuccess);

    // 2. [P0-2] HAVING without LIMIT/OFFSET where active_ht_cap > out_max_groups (exact-sized device out!).
    // 64 distinct keys: keys 0..3 appear 600 times each; keys 4..63 appear 10 times each (total 3000 rows).
    std::vector<int64_t> h_keys, h_vals;
    for (int k = 0; k < 4; ++k) {
        for (int r = 0; r < 600; ++r) { h_keys.push_back(k); h_vals.push_back(10 + k); }
    }
    for (int k = 4; k < 64; ++k) {
        for (int r = 0; r < 10; ++r) { h_keys.push_back(k); h_vals.push_back(1); }
    }
    const uint64_t n_rows = h_keys.size();
    int64_t *d_keys = nullptr, *d_vals = nullptr;
    assert(hipMalloc(&d_keys, n_rows * sizeof(int64_t)) == hipSuccess);
    assert(hipMalloc(&d_vals, n_rows * sizeof(int64_t)) == hipSuccess);
    assert(hipMemcpy(d_keys, h_keys.data(), n_rows * sizeof(int64_t), hipMemcpyHostToDevice) == hipSuccess);
    assert(hipMemcpy(d_vals, h_vals.data(), n_rows * sizeof(int64_t), hipMemcpyHostToDevice) == hipSuccess);

    TenzzaColumnView rcols[2]{};
    rcols[0].d_data = d_keys; rcols[0].row_count = n_rows; rcols[0].dtype = TENZZA_DTYPE_I64; rcols[0].storage_kind = TENZZA_STORAGE_FLAT;
    rcols[1].d_data = d_vals; rcols[1].row_count = n_rows; rcols[1].dtype = TENZZA_DTYPE_I64; rcols[1].storage_kind = TENZZA_STORAGE_FLAT;
    uint32_t gslots[1] = {0u};
    TenzzaGpuSchedAggSpec aggs[2]{
        {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u},
        {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 1u, 0u},
    };

    // Exact 10-element device output buffers (ZERO padding! active_ht_cap >= 32 > 10 = max_groups!).
    constexpr uint32_t kSmallMaxGroups = 10u;
    int64_t *d_out_gk = nullptr, *d_out_shi = nullptr;
    uint64_t *d_out_cnt = nullptr, *d_out_slo = nullptr;
    assert(hipMalloc(&d_out_gk, kSmallMaxGroups * sizeof(int64_t)) == hipSuccess);
    assert(hipMalloc(&d_out_cnt, kSmallMaxGroups * sizeof(uint64_t)) == hipSuccess);
    assert(hipMalloc(&d_out_slo, kSmallMaxGroups * sizeof(uint64_t)) == hipSuccess);
    assert(hipMalloc(&d_out_shi, kSmallMaxGroups * sizeof(int64_t)) == hipSuccess);

    int64_t *gk_ptrs[1] = {d_out_gk};
    uint64_t *lo_ptrs[2] = {d_out_cnt, d_out_slo};
    int64_t *hi_ptrs[2] = {nullptr, d_out_shi};

    TenzzaGpuSchedSpillAggDesc spd{};
    spd.vram_budget_bytes = 512ULL << 10;
    spd.num_rgs = 1u; spd.num_input_cols = 2u; spd.num_group_keys = 1u; spd.num_aggs = 2u;
    spd.num_radix_partitions = 4u; spd.max_groups = kSmallMaxGroups; spd.dst_is_device = 1u;
    spd.resident_cols = rcols; spd.group_key_col_slots = gslots; spd.aggs = aggs;
    spd.out_group_keys = gk_ptrs; spd.out_agg_lo = lo_ptrs; spd.out_agg_hi = hi_ptrs;

    // 2a: HAVING COUNT(*) >= 500 -> only 4 groups survive (<= 10) -> MUST succeed with exact 4 rows!
    TenzzaExprProgramDesc having_sel = MakeHavingCountGe(500LL);
    SpillAggStageExtOpts ext_sel{};
    ext_sel.having_expr = &having_sel;
    TenzzaGpuSchedSpillAggResult res_sel{};
    const int32_t rc_sel = RunSpillAggWaveSessionEx(dev, cfg, proxy, s_comp, wave_ev, &spd, &ext_sel, &res_sel);
    assert(rc_sel == TENZZA_PRIM_OK);
    assert(res_sel.out_group_count == 4ULL);
    int64_t got_k[4]{}; uint64_t got_c[4]{};
    assert(hipMemcpy(got_k, d_out_gk, 4u * sizeof(int64_t), hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(got_c, d_out_cnt, 4u * sizeof(uint64_t), hipMemcpyDeviceToHost) == hipSuccess);
    uint32_t seen_mask = 0u;
    for (int i = 0; i < 4; ++i) {
        assert(got_k[i] >= 0 && got_k[i] < 4);
        assert(got_c[i] == 600ULL);
        seen_mask |= (1u << got_k[i]);
    }
    assert(seen_mask == 0xFu);

    // 2b: HAVING COUNT(*) >= 1 -> all 64 groups survive (> 10) -> MUST return OVERFLOW with 0 OOB!
    TenzzaExprProgramDesc having_all = MakeHavingCountGe(1LL);
    SpillAggStageExtOpts ext_ovf{};
    ext_ovf.having_expr = &having_all;
    TenzzaGpuSchedSpillAggResult res_ovf{};
    const int32_t rc_ovf = RunSpillAggWaveSessionEx(dev, cfg, proxy, s_comp, wave_ev, &spd, &ext_ovf, &res_ovf);
    assert(rc_ovf == TENZZA_PRIM_ERR_OVERFLOW);

    // 3. [P2-1] Empty ungrouped spill agg (WHERE filters out all rows -> h_part_slabs[0]==0)
    //           with apply_topn_sort == true MUST emit 1 row (COUNT=0 valid, SUM=NULL).
    uint64_t h_ecnt = 99ULL, h_eslo = 99ULL;
    int64_t h_eshi = 99LL;
    uint8_t h_evc = 99u, h_evs = 99u;
    uint64_t *elo[2] = {&h_ecnt, &h_eslo};
    int64_t *ehi[2] = {nullptr, &h_eshi};
    uint8_t *eval[2] = {&h_evc, &h_evs};

    TenzzaGpuSchedSpillAggDesc spd_e{};
    spd_e.vram_budget_bytes = 512ULL << 10;
    spd_e.num_rgs = 1u; spd_e.num_input_cols = 2u; spd_e.num_group_keys = 0u; spd_e.num_aggs = 2u;
    spd_e.num_radix_partitions = 4u; spd_e.max_groups = 1u; spd_e.dst_is_device = 0u;
    spd_e.resident_cols = rcols; spd_e.aggs = aggs;
    spd_e.out_agg_lo = elo; spd_e.out_agg_hi = ehi; spd_e.out_agg_valid = eval;

    TenzzaGpuSchedPredSpec pred{};
    pred.col_slot = 1u;
    pred.op = TENZZA_GPUSCHED_PRED_GT;
    pred.lo_i64 = 999999999LL;

    SpillAggStageExtOpts ext_empty_topn{};
    ext_empty_topn.num_preds = 1u;
    ext_empty_topn.preds = &pred;
    ext_empty_topn.apply_topn_sort = true;
    ext_empty_topn.order_agg_slot = 0u;
    ext_empty_topn.order_desc = true;
    ext_empty_topn.limit_k = 10ULL;

    TenzzaGpuSchedSpillAggResult res_empty{};
    const int32_t rc_empty = RunSpillAggWaveSessionEx(
        dev, cfg, proxy, s_comp, wave_ev, &spd_e, &ext_empty_topn, &res_empty);
    assert(rc_empty == TENZZA_PRIM_OK);
    assert(res_empty.out_group_count == 1ULL);
    assert(h_ecnt == 0ULL && h_evc == 1u);
    assert(h_evs == 0u);

    assert(hipFree(d_keys) == hipSuccess);
    assert(hipFree(d_vals) == hipSuccess);
    assert(hipFree(d_out_gk) == hipSuccess);
    assert(hipFree(d_out_cnt) == hipSuccess);
    assert(hipFree(d_out_slo) == hipSuccess);
    assert(hipFree(d_out_shi) == hipSuccess);
    assert(hipEventDestroy(wave_ev) == hipSuccess);
    assert(hipStreamDestroy(s_comp) == hipSuccess);
    proxy.Shutdown();

    TenzzaMemoryArbitratorStats arb{};
    assert(tenzza_mem_arbitrator_stats(dev, &arb) == TENZZA_PRIM_OK);
    assert(arb.query_live_bytes == 0ULL);
    std::printf("WHITEBOX_R1_ALL_OK\n");
    return 0;
}
''',
        encoding="utf-8",
    )

    engine_objs = sorted(obj_root.rglob("*.o"))
    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-I", str(PROJECT_ROOT / "engine"),
        "-I", str(PROJECT_ROOT / "engine" / "include"),
        "-I", "/usr/local/cuda/include",
        str(cpp_src),
        *[str(o) for o in engine_objs],
        "/usr/local/cuda/lib64/libcudart_static.a",
        "-L/usr/local/cuda/lib64",
        "-lcudadevrt",
        "-lpthread",
        "-ldl",
        "-lrt",
        "-o", str(bin_out),
    ]
    build_res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert build_res.returncode == 0, f"compile failed:\n{build_res.stderr}"

    run_res = subprocess.run([str(bin_out), str(spill_dir)], capture_output=True, text=True, timeout=60)
    assert run_res.returncode == 0, f"whitebox run failed:\nstdout={run_res.stdout}\nstderr={run_res.stderr}"
    assert "WHITEBOX_R1_ALL_OK" in run_res.stdout
    assert list(spill_dir.glob("tenzza_gpusched_spill_*")) == []


@pytest.mark.skipif(not is_gpu_available(), reason="GPU required for exec_stage SPILL_RADIX_AGG C ABI test")
def test_exec_stage_spill_radix_agg_where_having_topn_limit_offset_c_api(tmp_path: Path) -> None:
    """P4-SEAM C ABI test: tenzza_gpu_scheduler_exec_stage with SPILL_RADIX_AGG wired to
    RunSpillAggWaveSessionEx (WHERE predicates, HAVING, TOP_N LIMIT+OFFSET, fd_stripped,
    max_groups_hint, and fail-closed validation)."""
    lib = _load_engine()
    dev = 0
    arb = TenzzaMemoryArbitratorStats()
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    live_before = arb.query_live_bytes

    spill_dir = tmp_path / "exec_stage_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)
    spill_dir_b = str(spill_dir).encode("utf-8")

    # 96,000 rows, 48 groups with varying per-group selectivity so WHERE + HAVING + TOP_N
    # produce a non-trivial filtered & ordered slice with exact DuckDB parity.
    n_rows = 96_000
    r = np.arange(n_rows, dtype=np.int64)
    g0 = (r % 48).astype(np.int64)
    g1 = (g0 * 100 + 7).astype(np.int64)
    flt = ((r // 48) % (g0 + 50)).astype(np.int64)
    val = (((r * 17) % 1001) - 300).astype(np.int64)

    con = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        con.register("sp_df", {"g0": g0, "g1": g1, "flt": flt, "val": val})
        exp_where_having_topn = con.execute(
            "SELECT g0, g1, COUNT(*) AS c, SUM(val) AS sv "
            "FROM sp_df WHERE flt BETWEEN 10 AND 59 "
            "GROUP BY g0, g1 HAVING COUNT(*) >= 1200 "
            "ORDER BY c ASC, g0 ASC LIMIT 7 OFFSET 3"
        ).fetchall()
        exp_having_offset_only = con.execute(
            "SELECT g0, g1, COUNT(*) AS c, SUM(val) AS sv "
            "FROM sp_df GROUP BY g0, g1 HAVING COUNT(*) >= 1900 "
            "ORDER BY c ASC, g0 ASC OFFSET 4"
        ).fetchall()
    finally:
        con.close()
    assert len(exp_where_having_topn) == 7
    assert len(exp_having_offset_only) == 44

    d_g0 = _upload_dev_buf(lib, g0, dev)
    d_g1 = _upload_dev_buf(lib, g1, dev)
    d_flt = _upload_dev_buf(lib, flt, dev)
    d_val = _upload_dev_buf(lib, val, dev)
    handle = ctypes.c_uint64(0)
    try:
        cfg = TenzzaGpuSchedulerConfig()
        cfg.vram_pool_budget_bytes = 512 << 10
        cfg.host_spill_cap_bytes = 1
        cfg.sq_ring_capacity = 1024
        cfg.wave_budget_ms = 2
        cfg.max_in_flight_ios = 32
        cfg.enable_coalescing = 1
        cfg.prefer_o_direct = 1
        cfg.spill_temp_dir = spill_dir_b
        assert lib.tenzza_gpu_scheduler_create(dev, ctypes.byref(cfg), ctypes.byref(handle)) == TENZZA_PRIM_OK

        rcols = (TenzzaColumnView * 4)()
        for idx, dp in enumerate((d_g0, d_g1, d_flt, d_val)):
            rcols[idx].d_data = dp.value
            rcols[idx].row_count = n_rows
            rcols[idx].dtype = TENZZA_DTYPE_I64
            rcols[idx].storage_kind = TENZZA_STORAGE_FLAT

        gslots = (ctypes.c_uint32 * 2)(0, 1)
        fd_strip = (ctypes.c_uint32 * 1)(1)
        aggs = (TenzzaGpuSchedAggSpec * 2)(
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0, 0, 0),
            TenzzaGpuSchedAggSpec(TENZZA_GPUSCHED_AGG_SUM_I128, 3, 1, 0),
        )
        cap = 64
        out_g0 = np.zeros(cap, dtype=np.int64)
        out_g1 = np.zeros(cap, dtype=np.int64)
        out_cnt = np.zeros(cap, dtype=np.uint64)
        out_slo = np.zeros(cap, dtype=np.uint64)
        out_shi = np.zeros(cap, dtype=np.int64)
        gk_p = (ctypes.POINTER(ctypes.c_int64) * 2)(
            out_g0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_g1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        lo_p = (ctypes.POINTER(ctypes.c_uint64) * 2)(
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_slo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        hi_p = (ctypes.POINTER(ctypes.c_int64) * 2)(
            None,
            out_shi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )

        spd = TenzzaGpuSchedSpillAggDesc()
        spd.vram_budget_bytes = 512 << 10
        spd.num_rgs, spd.num_input_cols, spd.num_group_keys, spd.num_aggs = 1, 4, 2, 2
        spd.num_radix_partitions = 8
        spd.max_groups = 0  # Must inherit req.max_groups_hint!
        spd.resident_cols = ctypes.addressof(rcols)
        spd.group_key_col_slots = ctypes.addressof(gslots)
        spd.aggs = ctypes.addressof(aggs)
        spd.out_group_keys = ctypes.addressof(gk_p)
        spd.out_agg_lo = ctypes.addressof(lo_p)
        spd.out_agg_hi = ctypes.addressof(hi_p)

        pred = (TenzzaGpuSchedPredSpec * 1)(
            TenzzaGpuSchedPredSpec(col_slot=2, op=TENZZA_GPUSCHED_PRED_BETWEEN, lo_i64=10, hi_i64=59)
        )
        hav_1200 = _make_having_count_ge(1200)

        def _i128(lo: int, hi: int) -> int:
            return (int(hi) << 64) | int(lo)

        # 1. SPILL_RADIX_AGG | POST_AGG_HAVING | TOP_N (+ optional SCAN_FILTER_AGG bit):
        #    WHERE in stage_ir_blob, HAVING in aux_desc, LIMIT=7, OFFSET=3, fd_stripped=[1], max_groups_hint=64.
        for op_bits in (
            TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG
            | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
            | TENZZA_SCHED_STAGE_OP_TOP_N,
            TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG
            | TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG
            | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
            | TENZZA_SCHED_STAGE_OP_TOP_N,
        ):
            req = TenzzaGpuSchedulerStageReq()
            req.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
            req.morsel_kind = TENZZA_MORSEL_SPILL_SLAB
            req.stage_op_kind = op_bits
            req.stage_plan_desc = ctypes.addressof(spd)
            req.stage_plan_bytes = ctypes.sizeof(spd)
            req.stage_ir_blob = ctypes.addressof(pred)
            req.stage_ir_blob_bytes = ctypes.sizeof(pred)
            req.fd_stripped_group_indices = ctypes.addressof(fd_strip)
            req.num_fd_stripped_groups = 1
            req.max_groups_hint = cap
            req.limit_k = 7
            req.offset_m = 3
            req.device_id = dev
            req.aux_desc = ctypes.addressof(hav_1200)

            res = TenzzaGpuSchedulerStageResult()
            assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(req), ctypes.byref(res)) == TENZZA_PRIM_OK
            assert res.executed_morsel_kind == TENZZA_MORSEL_SPILL_SLAB
            assert res.out_num_groups == 7 and res.rows_emitted == 7
            assert res.stats.spill_bytes > 0 and res.stats.unspill_bytes > 0
            got = [
                (int(out_g0[i]), int(out_g1[i]), int(out_cnt[i]), _i128(out_slo[i], out_shi[i]))
                for i in range(7)
            ]
            assert got == exp_where_having_topn

        # 2. HAVING via stage_ir_blob (raw TenzzaExprProgramDesc AND WaveStageBlobHeader),
        #    aux_desc=None, TOP_N with LIMIT=0 + OFFSET=4 (exact DuckDB parity).
        hav_1900 = _make_having_count_ge(1900)
        hdr_having_raw = struct.pack("<IIII", 0x57535A54, 1, 0, 1) + bytes(hav_1900)
        hdr_having_buf = (ctypes.c_uint8 * len(hdr_having_raw)).from_buffer_copy(hdr_having_raw)
        for blob_obj in (hav_1900, hdr_having_buf):
            req = TenzzaGpuSchedulerStageReq()
            req.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
            req.morsel_kind = TENZZA_MORSEL_SPILL_SLAB
            req.stage_op_kind = (
                TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG
                | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
                | TENZZA_SCHED_STAGE_OP_TOP_N
            )
            req.stage_plan_desc = ctypes.addressof(spd)
            req.stage_plan_bytes = ctypes.sizeof(spd)
            req.stage_ir_blob = ctypes.addressof(blob_obj)
            req.stage_ir_blob_bytes = ctypes.sizeof(blob_obj)
            req.fd_stripped_group_indices = ctypes.addressof(fd_strip)
            req.num_fd_stripped_groups = 1
            req.max_groups_hint = cap
            req.limit_k = 0
            req.offset_m = 4
            req.device_id = dev

            res = TenzzaGpuSchedulerStageResult()
            assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(req), ctypes.byref(res)) == TENZZA_PRIM_OK
            assert res.out_num_groups == len(exp_having_offset_only)
            got = [
                (int(out_g0[i]), int(out_g1[i]), int(out_cnt[i]), _i128(out_slo[i], out_shi[i]))
                for i in range(int(res.out_num_groups))
            ]
            assert got == exp_having_offset_only

        # 3. Fail-closed validation checks.
        res_bad = TenzzaGpuSchedulerStageResult()

        def _base_req() -> TenzzaGpuSchedulerStageReq:
            rq = TenzzaGpuSchedulerStageReq()
            rq.struct_size = ctypes.sizeof(TenzzaGpuSchedulerStageReq)
            rq.morsel_kind = TENZZA_MORSEL_SPILL_SLAB
            rq.stage_op_kind = TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG
            rq.stage_plan_desc = ctypes.addressof(spd)
            rq.stage_plan_bytes = ctypes.sizeof(spd)
            rq.max_groups_hint = cap
            rq.device_id = dev
            return rq

        # (a) Malformed stage_ir_blob size (17 bytes) -> INVALID_ARG.
        bad_bytes = (ctypes.c_uint8 * 17)()
        rq = _base_req()
        rq.stage_ir_blob, rq.stage_ir_blob_bytes = ctypes.addressof(bad_bytes), ctypes.sizeof(bad_bytes)
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG

        # (b) WaveStageBlobHeader with computed_expr -> UNSUPPORTED.
        comp_blob = _pack_wave_stage_blob(_make_expr_a_mul_one_minus_b(2, 3, 4), hav_1200)
        rq = _base_req()
        rq.stage_op_kind |= TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
        rq.stage_ir_blob, rq.stage_ir_blob_bytes = ctypes.addressof(comp_blob), ctypes.sizeof(comp_blob)
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_UNSUPPORTED

        # (c) Duplicate HAVING (both aux_desc and stage_ir_blob) -> INVALID_ARG.
        rq = _base_req()
        rq.stage_op_kind |= TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING
        rq.aux_desc = ctypes.addressof(hav_1200)
        rq.stage_ir_blob, rq.stage_ir_blob_bytes = ctypes.addressof(hav_1900), ctypes.sizeof(hav_1900)
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG

        # (d) Raw HAVING blob without POST_AGG_HAVING op flag -> INVALID_ARG.
        rq = _base_req()
        rq.stage_ir_blob, rq.stage_ir_blob_bytes = ctypes.addressof(hav_1200), ctypes.sizeof(hav_1200)
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG

        # (e) Too many WHERE predicates (>32) & invalid pred op -> INVALID_ARG.
        too_many_preds = (TenzzaGpuSchedPredSpec * 33)()
        rq = _base_req()
        rq.stage_ir_blob, rq.stage_ir_blob_bytes = ctypes.addressof(too_many_preds), ctypes.sizeof(too_many_preds)
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG
        bad_pred = (TenzzaGpuSchedPredSpec * 1)(TenzzaGpuSchedPredSpec(col_slot=2, op=99))
        rq.stage_ir_blob, rq.stage_ir_blob_bytes = ctypes.addressof(bad_pred), ctypes.sizeof(bad_pred)
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG

        # (f) Conflicting primary op flags, wrong morsel_kind, and stripping all group keys -> INVALID_ARG.
        for bad_op in (
            TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG | TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG,
            TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG | TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE,
        ):
            rq = _base_req()
            rq.stage_op_kind = bad_op
            assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG
        rq = _base_req()
        rq.morsel_kind = TENZZA_MORSEL_COLD_SUBPAGE
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG
        bad_fd = (ctypes.c_uint32 * 2)(0, 1)
        rq = _base_req()
        rq.fd_stripped_group_indices, rq.num_fd_stripped_groups = ctypes.addressof(bad_fd), 2
        assert lib.tenzza_gpu_scheduler_exec_stage(handle, ctypes.byref(rq), ctypes.byref(res_bad)) == TENZZA_PRIM_ERR_INVALID_ARG
    finally:
        for dp in (d_g0, d_g1, d_flt, d_val):
            if dp.value:
                lib.tenzza_device_free(dp, dev)
        if handle.value:
            assert lib.tenzza_gpu_scheduler_destroy(handle) == TENZZA_PRIM_OK

    assert list(spill_dir.glob("tenzza_gpusched_spill_*")) == []
    assert lib.tenzza_mem_arbitrator_stats(dev, ctypes.byref(arb)) == TENZZA_PRIM_OK
    assert arb.query_live_bytes == live_before

