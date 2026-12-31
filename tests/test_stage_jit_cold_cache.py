# SPDX-License-Identifier: Apache-2.0
"""Slice J5 test suite: StageIR non-blocking async compile, E3 cold fallback,
complexity & timeout circuit breakers, telemetry monotonicity/quiescence,
multi-threaded concurrent cold/warm/clear stress, and rapid process-exit teardown.
"""

from __future__ import annotations

import ctypes as ct
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests.c_abi import test_expr_e3_e4_c_api as vm  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    try:
        from tenzza._probe import detect_gpu_device, find_engine_library

        if find_engine_library() is None:
            return None
        return detect_gpu_device()
    except Exception:
        return None


_GPU_DEVICE = _detect_gpu_device()
_REQUIRES_GPU = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="StageIR cold/async/circuit-breaker GPU tests require a built native engine and GPU",
)

HIT_EXECUTED = 0
MISS_ENQUEUED = 1
UNAVAILABLE = 2
COMPILE_FAILED = -20
I64 = vm.TENZZA_DTYPE_I64


class TenzzaExprJitStats(ct.Structure):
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


def _resolve_engine_lib() -> Path:
    env_lib = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if env_lib:
        return Path(env_lib).expanduser().resolve()
    name = "libtenzza_engine.dylib" if sys.platform == "darwin" else "libtenzza_engine.so"
    return PROJECT_ROOT / "engine" / "build" / name


@pytest.fixture(scope="module")
def jit_lib() -> ct.CDLL:
    assert "torch" not in sys.modules, "test module must never import torch"
    lib_path = _resolve_engine_lib()
    if not lib_path.is_file():
        pytest.skip(f"Missing {lib_path}; build native engine first")
    lib = ct.CDLL(str(lib_path))
    col_ptr = ct.POINTER(vm.TenzzaColumnView)
    prog_ptr = ct.POINTER(vm.TenzzaExprProgramDesc)
    u64_ptr = ct.POINTER(ct.c_uint64)

    vm_sig = [prog_ptr, col_ptr, ct.c_uint32, ct.c_void_p, ct.c_uint32, col_ptr, ct.c_int32]
    lib.tenzza_expr_eval_vm.argtypes = vm_sig
    lib.tenzza_expr_eval_vm.restype = ct.c_int32
    lib.tenzza_expr_eval_microtile.argtypes = vm_sig
    lib.tenzza_expr_eval_microtile.restype = ct.c_int32
    lib.tenzza_expr_jit_compute_signature.argtypes = [
        prog_ptr, col_ptr, ct.c_uint32, ct.c_int32, u64_ptr, u64_ptr,
    ]
    lib.tenzza_expr_jit_compute_signature.restype = ct.c_int32
    lib.tenzza_expr_jit_eval.argtypes = [
        prog_ptr, col_ptr, ct.c_uint32, ct.c_void_p, ct.c_uint32, ct.c_uint8, col_ptr, ct.c_int32,
    ]
    lib.tenzza_expr_jit_eval.restype = ct.c_int32
    lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(TenzzaExprJitStats)]
    lib.tenzza_expr_jit_stats.restype = ct.c_int32
    lib.tenzza_expr_jit_clear_cache.argtypes = []
    lib.tenzza_expr_jit_clear_cache.restype = None
    return lib


@pytest.fixture
def gpu(jit_lib: ct.CDLL):
    rt = vm.GpuRuntime(jit_lib)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


def _stats(lib: ct.CDLL) -> TenzzaExprJitStats:
    st = TenzzaExprJitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(st)) == vm.TENZZA_EXPR_OK
    return st


def _wait_quiescent(lib: ct.CDLL, timeout_s: float = 30.0) -> TenzzaExprJitStats:
    deadline = time.monotonic() + timeout_s
    while True:
        st = _stats(lib)
        if (st.compile_succeeded + st.compile_failed) >= st.async_enqueued:
            return st
        assert time.monotonic() < deadline, (
            f"JIT worker failed to reach quiescence: "
            f"ok={st.compile_succeeded} fail={st.compile_failed} enq={st.async_enqueued}"
        )
        time.sleep(0.01)


def _build_poly_program(num_adds: int, scale: int, offset: int) -> vm.TenzzaExprProgramDesc:
    """Builds a structurally distinct I64 program based on `num_adds` (>= 1)."""
    instrs = [
        vm._instr(vm.TENZZA_EOP_COLUMN, 0, I64, src0=0),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 1, I64, imm_i64=scale),
        vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, I64, 0, 1, flags=vm.FLAG_CHECKED),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 3, I64, imm_i64=offset),
    ]
    cur = 2
    for step in range(num_adds):
        dst = 4 + (step % 10)
        instrs.append(vm._instr(vm.TENZZA_EOP_ADD, dst, I64, cur, 3, flags=vm.FLAG_CHECKED))
        cur = dst
    return vm._build_program(instrs, output_reg=cur, output_dtype=I64, num_inputs=1)


def _build_wide_col_sum_program(num_cols: int) -> vm.TenzzaExprProgramDesc:
    """Builds c0 + c1 + ... + c_{num_cols-1} (2*num_cols - 1 instructions, <= 64 for <= 32 cols)."""
    assert 2 <= num_cols <= 32
    instrs = [vm._instr(vm.TENZZA_EOP_COLUMN, 0, I64, src0=0)]
    for ci in range(1, num_cols):
        instrs.append(vm._instr(vm.TENZZA_EOP_COLUMN, 1, I64, src0=ci))
        instrs.append(vm._instr(vm.TENZZA_EOP_ADD, 0, I64, 0, 1))
    return vm._build_program(instrs, output_reg=0, output_dtype=I64, num_inputs=num_cols)


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}"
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


def _run_isolated_python(
    script: str,
    env_overrides: dict[str, str | None],
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    env = os.environ.copy()
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_s,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed with rc={proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(
        f"Missing RESULT_JSON line in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def _build_wide_and_deep_db(db_path: Path, n_rows: int = 4096) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        col_exprs = ", ".join(
            f"((i * {k + 3} + {k * 7}) % 97)::BIGINT AS c{k}" for k in range(28)
        )
        con.execute(
            f"""
            CREATE TABLE stage_j5_t AS
            SELECT
                i::BIGINT AS id,
                (i % 13)::INTEGER AS g1,
                (i % 7)::INTEGER AS g2,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ((i % 100) - 40)::BIGINT END AS a,
                CASE WHEN i % 29 = 0 THEN NULL ELSE (((i * 7) % 100) - 30)::BIGINT END AS b,
                CASE WHEN i % 31 = 0 THEN NULL ELSE ((i * 11) % 60)::BIGINT END AS c,
                {col_exprs}
            FROM range({n_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def _make_deep_agg_expr(seed: int) -> str:
    """Constructs a single ~40-instruction SQL arithmetic expression (<= 64 per program).
    Combining 4 distinct copies in one SELECT SUM(...) pushes total StageIR instructions > 128.
    """
    terms = [
        f"((a * {seed + k} + b * {seed + k + 1}) - (c * {k + 2}))"
        for k in range(1, 7)
    ]
    return " + ".join(terms)


def test_j5_oracle_queries_cpu_sanity(tmp_path: Path) -> None:
    """Pure-CPU DuckDB 1.3.0 sanity check for wide (>24 cols) & deep (>128 instrs) queries."""
    db_path = tmp_path / "j5_cpu_sanity.duckdb"
    _build_wide_and_deep_db(db_path, n_rows=256)
    wide_sum = " + ".join(f"c{k}" for k in range(26))
    deep_aggs = ", ".join(f"SUM({_make_deep_agg_expr(s * 5)}) AS s{s}" for s in range(4))

    con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        r_wide = con.execute(f"SELECT id, ({wide_sum}) AS w FROM stage_j5_t ORDER BY id LIMIT 16").fetchall()
        r_deep = con.execute(f"SELECT {deep_aggs} FROM stage_j5_t WHERE a > -35").fetchall()
        assert len(r_wide) == 16
        assert len(r_deep) == 1 and all(v is not None for v in r_deep[0])
    finally:
        con.close()


@_REQUIRES_GPU
def test_j5_c_abi_nonblocking_cold_e3_fallback_and_warm_hit(
    jit_lib: ct.CDLL, gpu: vm.GpuRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default async mode: cold miss returns < 200ms (0ms compile stall), falls back cleanly
    to E3 VM with exact parity, then warm hit increments cache_hits with 0 recompiles."""
    monkeypatch.delenv("TENZZA_JIT_SYNC_COMPILE", raising=False)
    monkeypatch.delenv("TENZZA_E5_SYNC_COMPILE", raising=False)
    monkeypatch.delenv("TENZZA_JIT_SYNC", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    jit_lib.tenzza_expr_jit_clear_cache()
    assert _stats(jit_lib).resident_modules == 0

    values = np.arange(-512, 512, dtype=np.int64)
    valid = np.ones(len(values), dtype=bool)
    valid[[0, 63, 64, 511]] = False
    src = vm._upload_fixed_col(gpu, values, I64, valid)
    prog = _build_poly_program(num_adds=3, scale=5, offset=11)
    expected = values * 5 + 33

    before = _stats(jit_lib)
    dst_cold = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
    t0 = time.perf_counter()
    rc_cold = jit_lib.tenzza_expr_jit_eval(
        ct.byref(prog), ct.byref(src), 1, None, 0, 0, ct.byref(dst_cold[0]), 0
    )
    cold_ms = (time.perf_counter() - t0) * 1000.0
    if rc_cold == UNAVAILABLE and _stats(jit_lib).rtc_available == 0:
        pytest.skip("Runtime compiler unavailable")
    assert rc_cold == MISS_ENQUEUED
    assert cold_ms < 200.0, f"Cold async dispatch stalled: {cold_ms:.2f} ms"

    # Immediate E3 VM fallback on cold miss produces bit-exact output.
    dst_e3 = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
    assert vm._eval_engine(jit_lib, "E3", prog, [src], dst_e3[0]) == vm.TENZZA_EXPR_OK
    got_e3 = gpu.download(dst_e3[1], len(values), np.int64)
    np.testing.assert_array_equal(got_e3[valid], expected[valid])

    # Wait for background worker to finish compiling and verify quiescence + warm hit.
    st_warm = _wait_quiescent(jit_lib)
    assert st_warm.compile_succeeded >= before.compile_succeeded + 1
    assert st_warm.compile_failed == before.compile_failed
    assert st_warm.resident_modules >= 1
    assert st_warm.total_compile_us > before.total_compile_us

    dst_hit = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
    rc_hit = jit_lib.tenzza_expr_jit_eval(
        ct.byref(prog), ct.byref(src), 1, None, 0, 0, ct.byref(dst_hit[0]), 0
    )
    assert rc_hit == HIT_EXECUTED
    got_hit = gpu.download(dst_hit[1], len(values), np.int64)
    np.testing.assert_array_equal(got_hit[valid], expected[valid])

    st_after = _stats(jit_lib)
    assert st_after.cache_hits == st_warm.cache_hits + 1
    assert st_after.compile_succeeded == st_warm.compile_succeeded


@_REQUIRES_GPU
def test_j5_complexity_circuit_breaker_gt24_cols_and_gt128_instrs(
    jit_lib: ct.CDLL,
    gpu: vm.GpuRuntime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify >24 active columns and >128 StageIR instructions cleanly decline without
    enqueuing to NVRTC, fall back to E3 VM / base operators, and preserve exact DuckDB parity.
    """
    monkeypatch.delenv("TENZZA_JIT_SYNC_COMPILE", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_JIT_MAX_ACTIVE_COLS", raising=False)
    monkeypatch.delenv("TENZZA_JIT_MAX_INSTRS", raising=False)

    # 1. C ABI: 26 active columns (> 24 hard cap) -> UNAVAILABLE, 0 enqueues, E3 exact parity.
    jit_lib.tenzza_expr_jit_clear_cache()
    n_rows = 256
    n_cols = 26
    col_arrays = [np.arange(n_rows, dtype=np.int64) * (k + 1) + k for k in range(n_cols)]
    col_views = (vm.TenzzaColumnView * n_cols)(
        *[vm._upload_fixed_col(gpu, arr, I64) for arr in col_arrays]
    )
    wide_prog = _build_wide_col_sum_program(n_cols)
    expected_wide = sum(col_arrays)

    st_before = _stats(jit_lib)
    sig_lo, sig_hi = ct.c_uint64(), ct.c_uint64()
    assert (
        jit_lib.tenzza_expr_jit_compute_signature(
            ct.byref(wide_prog), col_views, n_cols, I64, ct.byref(sig_lo), ct.byref(sig_hi)
        )
        == UNAVAILABLE
    )

    dst_jit = vm._alloc_fixed_dst(gpu, n_rows, I64, 8)
    for block_flag in (0, 1):
        rc = jit_lib.tenzza_expr_jit_eval(
            ct.byref(wide_prog), col_views, n_cols, None, 0, block_flag, ct.byref(dst_jit[0]), 0
        )
        assert rc == UNAVAILABLE

    # Even if env tries to raise cap above 24, hard cap <= 24 MUST still reject 26 columns.
    monkeypatch.setenv("TENZZA_JIT_MAX_ACTIVE_COLS", "64")
    rc_clamped = jit_lib.tenzza_expr_jit_eval(
        ct.byref(wide_prog), col_views, n_cols, None, 0, 1, ct.byref(dst_jit[0]), 0
    )
    assert rc_clamped == UNAVAILABLE
    monkeypatch.delenv("TENZZA_JIT_MAX_ACTIVE_COLS", raising=False)

    st_after = _stats(jit_lib)
    assert st_after.cache_misses == st_before.cache_misses
    assert st_after.async_enqueued == st_before.async_enqueued
    assert st_after.compile_succeeded == st_before.compile_succeeded
    assert st_after.compile_failed == st_before.compile_failed

    # E3 VM fallback evaluates the 26-column sum with bit-exact parity.
    dst_e3 = vm._alloc_fixed_dst(gpu, n_rows, I64, 8)
    assert vm._eval_engine(jit_lib, "E3", wide_prog, list(col_views), dst_e3[0]) == vm.TENZZA_EXPR_OK
    np.testing.assert_array_equal(gpu.download(dst_e3[1], n_rows, np.int64), expected_wide)

    # 2. Env-tunable tightening below hard caps (e.g. TENZZA_JIT_MAX_ACTIVE_COLS=2,
    #    TENZZA_JIT_MAX_INSTRS=4) declines an otherwise eligible 4-col / 7-instr program with 0 enqueue.
    small_cols = 4
    small_prog = _build_wide_col_sum_program(small_cols)
    monkeypatch.setenv("TENZZA_JIT_MAX_ACTIVE_COLS", "2")
    st_t0 = _stats(jit_lib)
    assert (
        jit_lib.tenzza_expr_jit_eval(
            ct.byref(small_prog), col_views, small_cols, None, 0, 1, ct.byref(dst_jit[0]), 0
        )
        == UNAVAILABLE
    )
    assert _stats(jit_lib).async_enqueued == st_t0.async_enqueued
    monkeypatch.delenv("TENZZA_JIT_MAX_ACTIVE_COLS", raising=False)

    monkeypatch.setenv("TENZZA_JIT_MAX_INSTRS", "4")
    assert (
        jit_lib.tenzza_expr_jit_eval(
            ct.byref(small_prog), col_views, small_cols, None, 0, 1, ct.byref(dst_jit[0]), 0
        )
        == UNAVAILABLE
    )
    assert _stats(jit_lib).async_enqueued == st_t0.async_enqueued
    monkeypatch.delenv("TENZZA_JIT_MAX_INSTRS", raising=False)

    # 3. Full SQL end-to-end: >24 active cols (project/filter/agg) AND >128 total StageIR instrs
    #    (4 deep aggregate expressions in one fused agg stage) -> 0 wasted enqueues, exact parity.
    import tenzza

    db_path = tmp_path / "j5_complexity.duckdb"
    _build_wide_and_deep_db(db_path, n_rows=2048)

    wide_sum = " + ".join(f"c{k}" for k in range(26))
    deep_aggs = ", ".join(f"SUM({_make_deep_agg_expr(s * 5)}) AS s{s}" for s in range(4))
    queries = {
        "wide_proj_26cols": (
            f"SELECT id, ({wide_sum}) AS w FROM stage_j5_t ORDER BY id LIMIT 64"
        ),
        "wide_filter_26cols": (
            f"SELECT COUNT(*) FROM stage_j5_t WHERE ({wide_sum}) > 1100"
        ),
        "wide_agg_26cols": (
            f"SELECT g1, SUM({wide_sum}) AS sw FROM stage_j5_t GROUP BY g1 ORDER BY g1"
        ),
        "deep_ungrouped_gt128_instrs": (
            f"SELECT {deep_aggs} FROM stage_j5_t WHERE a > -35 AND b < 60"
        ),
        "deep_grouped_gt128_instrs": (
            f"SELECT g2, {deep_aggs} FROM stage_j5_t WHERE a > -35 GROUP BY g2 ORDER BY g2"
        ),
    }

    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: cpu_con.execute(sql).fetchall() for name, sql in queries.items()}
    finally:
        cpu_con.close()

    monkeypatch.setenv("TENZZA_E5_FUSED_AGG_MIN_ROWS", "500")
    jit_lib.tenzza_expr_jit_clear_cache()
    st_sql_before = _stats(jit_lib)

    gpu_con = tenzza.connect(
        str(db_path), mode="gpu", device=str(_GPU_DEVICE), read_only=True,
        require_native=True, cpu_threads=2,
    )
    try:
        for name, sql in queries.items():
            actual = gpu_con.execute(sql).fetchall()
            _assert_rows_equal(actual, expected[name], name)
        st_sql_after = _wait_quiescent(jit_lib)
        # Every over-budget stage (>24 cols or >128 instrs) must decline cleanly without
        # triggering compile failures (filter sub-predicates like `a > -35` may stay within cap).
        assert st_sql_after.compile_failed == st_sql_before.compile_failed
        assert (
            st_sql_after.compile_succeeded + st_sql_after.compile_failed
        ) >= st_sql_after.async_enqueued
    finally:
        gpu_con.close()


@_REQUIRES_GPU
def test_j5_sql_all_stage_paths_cold_nonblocking_and_warm_reuse(tmp_path: Path) -> None:
    """End-to-end cold async (< 200ms) -> warm hit verification across EXPR_PROJECT,
    FILTER_BITMASK, AGG_UNGROUPED, AGG_GROUPED, and TOPN_BLOCK with empty disk cache."""
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "j5_sql_all_paths.duckdb"
    jit_cache_dir = tmp_path / "empty_jit_cache"
    jit_cache_dir.mkdir(parents=True, exist_ok=True)
    n_rows = 36_000
    _build_wide_and_deep_db(db_path, n_rows=n_rows)

    queries = {
        "expr_project": (
            "SELECT id, ((a * 7 + b * 3) - (c * 5) + COALESCE(a, 11) * 2) AS v "
            "FROM stage_j5_t ORDER BY id LIMIT 32"
        ),
        "filter_bitmask": (
            "SELECT id, a, b FROM stage_j5_t "
            "WHERE a > -10 AND b < 45 AND (c >= 10 OR a >= 20) AND g1 = 3 "
            "ORDER BY id"
        ),
        "agg_ungrouped": (
            "SELECT COUNT(*), SUM(a * 3 + b * 2 - c) FROM stage_j5_t WHERE a > -20 AND b < 50"
        ),
        "agg_grouped": (
            "SELECT g1, g2, COUNT(*), SUM(a + b), MIN(c), MAX(c) "
            "FROM stage_j5_t WHERE a >= -25 GROUP BY g1, g2 ORDER BY g1, g2"
        ),
        "topn_block": (
            "SELECT id, a, b FROM stage_j5_t WHERE a IS NOT NULL "
            "ORDER BY a DESC, b ASC, id ASC LIMIT 25"
        ),
    }

    cpu_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: cpu_con.execute(sql).fetchall() for name, sql in queries.items()}
    finally:
        cpu_con.close()

    script = f"""
import ctypes as ct
import json
import sys
import time
from pathlib import Path

for p in ({str(PROJECT_ROOT)!r}, {str(PROJECT_ROOT / "python")!r}):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza
from tenzza._probe import find_engine_library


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


lib = ct.CDLL(str(find_engine_library()))
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32

def read_st():
    s = _JitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(s)) == 0
    return s

queries = {json.dumps(queries)}
con = tenzza.connect({str(db_path)!r}, mode="gpu", device={device!r}, read_only=True, require_native=True, cpu_threads=2)
try:
    # Warm up one-time CUDA primary context, ScratchArenaPool, & libnvrtc loader (0 StageIR
    # compiles) before timing cold-miss StageIR queries so we measure pure cold-dispatch latency.
    assert con.execute("SELECT SUM(id) FROM stage_j5_t").fetchall() == [({n_rows * (n_rows - 1) // 2},)]
    st_pre = read_st()
    assert st_pre.async_enqueued == 0 and st_pre.resident_modules == 0, (
        st_pre.async_enqueued,
        st_pre.resident_modules,
    )

    cold_res = {{}}
    cold_ms = {{}}
    for name, sql in queries.items():
        t0 = time.perf_counter()
        cold_res[name] = con.execute(sql).fetchall()
        cold_ms[name] = (time.perf_counter() - t0) * 1000.0
    st_status_cold = tenzza.status(con)

    # Wait for background compiles across multiple StageIR paths to reach exact quiescence.
    jit_cache_dir = Path({str(jit_cache_dir)!r})
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        s = read_st()
        if s.async_enqueued >= 3 and (s.compile_succeeded + s.compile_failed) >= s.async_enqueued and s.resident_modules >= 3:
            break
        time.sleep(0.02)
    st_mid = read_st()
    bins_mid = sorted(p.name for p in jit_cache_dir.rglob("*.bin"))

    warm_res = {{name: con.execute(sql).fetchall() for name, sql in queries.items()}}
    st_warm = read_st()
    st_status_warm = tenzza.status(con)
finally:
    con.close()

print("RESULT_JSON:" + json.dumps({{
    "cold_res": cold_res,
    "warm_res": warm_res,
    "cold_ms": cold_ms,
    "bins_mid": bins_mid,
    "cold_fallback": int(st_status_cold["cpu_fallback_executions"]),
    "warm_fallback": int(st_status_warm["cpu_fallback_executions"]),
    "mid": {{
        "hits": int(st_mid.cache_hits),
        "misses": int(st_mid.cache_misses),
        "enq": int(st_mid.async_enqueued),
        "ok": int(st_mid.compile_succeeded),
        "fail": int(st_mid.compile_failed),
        "res": int(st_mid.resident_modules),
    }},
    "warm": {{
        "hits": int(st_warm.cache_hits),
        "misses": int(st_warm.cache_misses),
        "enq": int(st_warm.async_enqueued),
        "ok": int(st_warm.compile_succeeded),
        "fail": int(st_warm.compile_failed),
        "res": int(st_warm.resident_modules),
    }},
}}))
"""
    out = _run_isolated_python(
        script,
        {
            "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1000",
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(jit_cache_dir),
            "TENZZA_JIT_SYNC_COMPILE": None,
            "TENZZA_E5_SYNC_COMPILE": None,
            "TENZZA_JIT_SYNC": None,
            "TENZZA_FORCE_VARIANT": None,
            "TENZZA_DISABLE_SPECIALIZATIONS": None,
        },
    )
    assert out["cold_fallback"] == 0, out
    assert out["warm_fallback"] == 0, out
    for name in queries:
        assert out["cold_ms"][name] < 200.0, (
            f"Cold async {name} stalled: {out['cold_ms'][name]:.2f} ms"
        )
        _assert_rows_equal([tuple(r) for r in out["cold_res"][name]], expected[name], f"cold:{name}")
        _assert_rows_equal([tuple(r) for r in out["warm_res"][name]], expected[name], f"warm:{name}")

    assert out["mid"]["ok"] >= 3, out["mid"]
    assert out["mid"]["res"] >= 3, out["mid"]
    assert out["mid"]["fail"] == 0, out["mid"]
    assert (out["mid"]["ok"] + out["mid"]["fail"]) >= out["mid"]["enq"], out["mid"]
    assert any(n.startswith("e5filt_") for n in out["bins_mid"]), out["bins_mid"]
    assert sum(n.startswith("e5agg_") for n in out["bins_mid"]) >= 2, out["bins_mid"]
    assert out["warm"]["hits"] >= out["mid"]["hits"] + 3, (
        f"Expected >= 3 warm cache_hits across StageIR paths: mid={out['mid']} warm={out['warm']}"
    )
    assert out["warm"]["ok"] == out["mid"]["ok"], (
        f"Warm rerun unexpectedly recompiled: mid={out['mid']} warm={out['warm']}"
    )


@_REQUIRES_GPU
def test_j5_compile_timeout_and_circuit_breaker_quiescence(tmp_path: Path) -> None:
    """Verify full circuit-breaker lifecycle & env parser safety:
    1. Warm HIT_MEM & HIT_DISK modules still execute while breaker is OPEN.
    2. OPEN -> HALF-OPEN failed probe re-opens breaker with a refreshed cooldown.
    3. OPEN -> HALF-OPEN -> CLOSED recovery after cooldown once compile time is within budget.
    4. Invalid/zero/negative env values (-1, 0, abc) parse safely without crash/wraparound.
    """
    disk_dir = tmp_path / "cb_disk_cache"
    disk_dir.mkdir(parents=True, exist_ok=True)

    # Phase 0: Pre-populate a real on-disk binary for p_disk (n_adds=11) under normal timeout.
    prewarm_script = f"""
import ctypes as ct
import json
import sys
import numpy as np

for p in ({str(PROJECT_ROOT)!r}, {str(PROJECT_ROOT / "python")!r}):
    if p not in sys.path:
        sys.path.insert(0, p)

from tests.c_abi import test_expr_e3_e4_c_api as vm
from tenzza._probe import find_engine_library

lib = ct.CDLL(str(find_engine_library()))
col_p = ct.POINTER(vm.TenzzaColumnView)
prog_p = ct.POINTER(vm.TenzzaExprProgramDesc)
lib.tenzza_expr_jit_eval.argtypes = [prog_p, col_p, ct.c_uint32, ct.c_void_p, ct.c_uint32, ct.c_uint8, col_p, ct.c_int32]
lib.tenzza_expr_jit_eval.restype = ct.c_int32

def make_prog(n_adds):
    ins = [
        vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 1, vm.TENZZA_DTYPE_I64, imm_i64=3),
        vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, vm.TENZZA_DTYPE_I64, 0, 1, flags=vm.FLAG_CHECKED),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I64, imm_i64=7),
    ]
    cur = 2
    for i in range(n_adds):
        dst = 4 + (i % 10)
        ins.append(vm._instr(vm.TENZZA_EOP_ADD, dst, vm.TENZZA_DTYPE_I64, cur, 3, flags=vm.FLAG_CHECKED))
        cur = dst
    return vm._build_program(ins, output_reg=cur, output_dtype=vm.TENZZA_DTYPE_I64, num_inputs=1)

rt = vm.GpuRuntime(lib)
try:
    vals = np.arange(128, dtype=np.int64)
    src = vm._upload_fixed_col(rt, vals, vm.TENZZA_DTYPE_I64)
    dst = vm._alloc_fixed_dst(rt, len(vals), vm.TENZZA_DTYPE_I64, 8)
    p_disk = make_prog(11)
    rc = lib.tenzza_expr_jit_eval(ct.byref(p_disk), ct.byref(src), 1, None, 0, 1, ct.byref(dst[0]), 0)
finally:
    rt.free_all()
print("RESULT_JSON:" + json.dumps({{"rc": rc}}))
"""
    pre = _run_isolated_python(
        prewarm_script,
        {
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(disk_dir),
            "TENZZA_JIT_COMPILE_TIMEOUT_MS": "5000",
            "TENZZA_JIT_SYNC_COMPILE": None,
            "TENZZA_FORCE_VARIANT": None,
        },
    )
    assert pre["rc"] == HIT_EXECUTED
    assert list(disk_dir.rglob("*.bin")), "Expected prewarmed disk .bin for HIT_DISK test"

    # Phase 1: Full OPEN / warm HIT_MEM + HIT_DISK / HALF-OPEN fail refresh / HALF-OPEN -> CLOSED
    # recovery + invalid/zero/negative env parsing in a fresh isolated process.
    script = f"""
import ctypes as ct
import json
import os
import sys
import time
import numpy as np

for p in ({str(PROJECT_ROOT)!r}, {str(PROJECT_ROOT / "python")!r}):
    if p not in sys.path:
        sys.path.insert(0, p)

from tests.c_abi import test_expr_e3_e4_c_api as vm
from tenzza._probe import find_engine_library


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


lib = ct.CDLL(str(find_engine_library()))
col_p = ct.POINTER(vm.TenzzaColumnView)
prog_p = ct.POINTER(vm.TenzzaExprProgramDesc)
lib.tenzza_expr_eval_vm.argtypes = [prog_p, col_p, ct.c_uint32, ct.c_void_p, ct.c_uint32, col_p, ct.c_int32]
lib.tenzza_expr_eval_vm.restype = ct.c_int32
lib.tenzza_expr_jit_eval.argtypes = [prog_p, col_p, ct.c_uint32, ct.c_void_p, ct.c_uint32, ct.c_uint8, col_p, ct.c_int32]
lib.tenzza_expr_jit_eval.restype = ct.c_int32
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_expr_jit_clear_cache.argtypes = []
lib.tenzza_expr_jit_clear_cache.restype = None

def read_st():
    s = _JitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(s)) == 0
    return s

def wait_q():
    deadline = time.monotonic() + 20.0
    while True:
        s = read_st()
        if (s.compile_succeeded + s.compile_failed) >= s.async_enqueued:
            return s
        assert time.monotonic() < deadline
        time.sleep(0.01)

def make_prog(n_adds):
    ins = [
        vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_I64, src0=0),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 1, vm.TENZZA_DTYPE_I64, imm_i64=3),
        vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, vm.TENZZA_DTYPE_I64, 0, 1, flags=vm.FLAG_CHECKED),
        vm._instr(vm.TENZZA_EOP_CONSTANT, 3, vm.TENZZA_DTYPE_I64, imm_i64=7),
    ]
    cur = 2
    for i in range(n_adds):
        dst = 4 + (i % 10)
        ins.append(vm._instr(vm.TENZZA_EOP_ADD, dst, vm.TENZZA_DTYPE_I64, cur, 3, flags=vm.FLAG_CHECKED))
        cur = dst
    return vm._build_program(ins, output_reg=cur, output_dtype=vm.TENZZA_DTYPE_I64, num_inputs=1)

def dump(s):
    return [int(s.cache_hits), int(s.compile_succeeded), int(s.compile_failed), int(s.async_enqueued), int(s.resident_modules)]

rt = vm.GpuRuntime(lib)
try:
    vals = np.arange(128, dtype=np.int64)
    src = vm._upload_fixed_col(rt, vals, vm.TENZZA_DTYPE_I64)
    dst = vm._alloc_fixed_dst(rt, len(vals), vm.TENZZA_DTYPE_I64, 8)

    # First verify invalid/negative/zero env values parse safely without crash or wraparound:
    for bad_val in ("-1", "abc", ""):
        os.environ["TENZZA_JIT_COMPILE_TIMEOUT_MS"] = bad_val
        os.environ["TENZZA_JIT_CIRCUIT_BREAKER_THRESHOLD"] = bad_val
        os.environ["TENZZA_JIT_CIRCUIT_BREAKER_COOLDOWN_MS"] = bad_val
        os.environ["TENZZA_JIT_MAX_ACTIVE_COLS"] = bad_val
        os.environ["TENZZA_JIT_MAX_INSTRS"] = bad_val
        p_env = make_prog(1)
        rc_env = lib.tenzza_expr_jit_eval(ct.byref(p_env), ct.byref(src), 1, None, 0, 1, ct.byref(dst[0]), 0)
        assert rc_env == 0, f"bad_val={{bad_val!r}} gave rc={{rc_env}}"
        assert np.array_equal(rt.download(dst[1], len(vals), np.int64), vals * 3 + 7)

    # Zero timeout disables timeout; zero active-cols cap declines cleanly with 0 enqueue.
    os.environ["TENZZA_JIT_COMPILE_TIMEOUT_MS"] = "0"
    os.environ["TENZZA_JIT_CIRCUIT_BREAKER_THRESHOLD"] = "0"
    os.environ["TENZZA_JIT_CIRCUIT_BREAKER_COOLDOWN_MS"] = "0"
    os.environ["TENZZA_JIT_MAX_ACTIVE_COLS"] = "0"
    os.environ["TENZZA_JIT_MAX_INSTRS"] = "128"
    p_zero = make_prog(12)
    rc_zero_cap = lib.tenzza_expr_jit_eval(ct.byref(p_zero), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    assert rc_zero_cap == 2, rc_zero_cap
    os.environ.pop("TENZZA_JIT_MAX_ACTIVE_COLS", None)
    os.environ.pop("TENZZA_JIT_MAX_INSTRS", None)
    # With timeout=0 & threshold=0, compiling a brand-new shape succeeds cleanly (0 == disabled).
    rc_zero_to = lib.tenzza_expr_jit_eval(ct.byref(p_zero), ct.byref(src), 1, None, 0, 1, ct.byref(dst[0]), 0)
    assert rc_zero_to == 0, rc_zero_to
    assert np.array_equal(rt.download(dst[1], len(vals), np.int64), vals * 3 + 84)

    # Pre-warm p_mem (n_adds=1) into in-memory LRU (already compiled above!).
    # Now activate aggressive timeout=1ms, threshold=2, cooldown=400ms (do NOT call clear_cache
    # so disk cache stays active for HIT_DISK verification!).
    os.environ["TENZZA_JIT_COMPILE_TIMEOUT_MS"] = "1"
    os.environ["TENZZA_JIT_CIRCUIT_BREAKER_THRESHOLD"] = "2"
    os.environ["TENZZA_JIT_CIRCUIT_BREAKER_COOLDOWN_MS"] = "400"

    st0 = wait_q()

    # Slow compile #1 -> non-blocking miss, background timeout records compile_failed += 1.
    p1 = make_prog(2)
    t0 = time.perf_counter()
    rc1 = lib.tenzza_expr_jit_eval(ct.byref(p1), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    ms1 = (time.perf_counter() - t0) * 1000.0
    st1 = wait_q()

    # Repeat p1 -> hits negative cache (COMPILE_FAILED) without re-enqueuing.
    rc1_rep = lib.tenzza_expr_jit_eval(ct.byref(p1), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)

    # Slow compile #2 -> trips circuit breaker OPEN (threshold=2).
    p2 = make_prog(4)
    rc2 = lib.tenzza_expr_jit_eval(ct.byref(p2), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    st2 = wait_q()

    # While circuit breaker is OPEN:
    # (a1) Cold p3 declines immediately (UNAVAILABLE, 0 new enqueues), E3 fallback exact.
    p3 = make_prog(6)
    t3 = time.perf_counter()
    rc3 = lib.tenzza_expr_jit_eval(ct.byref(p3), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    ms3 = (time.perf_counter() - t3) * 1000.0
    st3 = read_st()
    dst_e3 = vm._alloc_fixed_dst(rt, len(vals), vm.TENZZA_DTYPE_I64, 8)
    assert vm._eval_engine(lib, "E3", p3, [src], dst_e3[0]) == vm.TENZZA_EXPR_OK
    assert np.array_equal(rt.download(dst_e3[1], len(vals), np.int64), vals * 3 + 42)

    # (a2) Warm HIT_MEM (p_mem) STILL executes while breaker is OPEN!
    p_mem = make_prog(1)
    rc_warm_mem = lib.tenzza_expr_jit_eval(ct.byref(p_mem), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    assert np.array_equal(rt.download(dst[1], len(vals), np.int64), vals * 3 + 7)
    st_after_mem = read_st()

    # (a3) Warm HIT_DISK (p_disk, n_adds=11, NOT in memory yet!) STILL loads from disk & executes
    # while breaker is OPEN without triggering NVRTC!
    p_disk = make_prog(11)
    rc_warm_disk = lib.tenzza_expr_jit_eval(ct.byref(p_disk), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    assert np.array_equal(rt.download(dst[1], len(vals), np.int64), vals * 3 + 77)
    st_after_disk = read_st()

    # (b) Failed half-open probe: wait past 400ms cooldown with timeout STILL 1ms ->
    # p4 is admitted as half-open probe, times out, and re-opens breaker with a FRESH 400ms cooldown!
    time.sleep(0.50)
    p4 = make_prog(7)
    rc4_probe_fail = lib.tenzza_expr_jit_eval(ct.byref(p4), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    st4 = wait_q()

    # Immediately submit p5 right after failed probe -> MUST be rejected (UNAVAILABLE, 0 new enqueues)
    # proving the failed half-open probe refreshed circuit_open_until!
    p5 = make_prog(8)
    rc5_reopened = lib.tenzza_expr_jit_eval(ct.byref(p5), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    st5 = read_st()

    # (c) OPEN -> HALF-OPEN -> CLOSED recovery: restore normal 5000ms timeout, wait past 400ms cooldown,
    # submit p6 (half-open probe succeeds and closes breaker), then IMMEDIATELY submit p7 (no sleep!)
    # and verify p7 also compiles & executes (breaker is CLOSED)!
    os.environ["TENZZA_JIT_COMPILE_TIMEOUT_MS"] = "5000"
    time.sleep(0.50)
    p6 = make_prog(9)
    rc6_probe_ok = lib.tenzza_expr_jit_eval(ct.byref(p6), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    st6 = wait_q()
    rc6_hit = lib.tenzza_expr_jit_eval(ct.byref(p6), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    assert np.array_equal(rt.download(dst[1], len(vals), np.int64), vals * 3 + 63)

    p7 = make_prog(10)
    rc7_closed = lib.tenzza_expr_jit_eval(ct.byref(p7), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    st7 = wait_q()
    rc7_hit = lib.tenzza_expr_jit_eval(ct.byref(p7), ct.byref(src), 1, None, 0, 0, ct.byref(dst[0]), 0)
    assert np.array_equal(rt.download(dst[1], len(vals), np.int64), vals * 3 + 70)

    lib.tenzza_expr_jit_clear_cache()
    st_cleared = read_st()
finally:
    rt.free_all()

print("RESULT_JSON:" + json.dumps({{
    "st0": dump(st0),
    "rc1": rc1, "ms1": ms1, "rc1_rep": rc1_rep, "st1": dump(st1),
    "rc2": rc2, "st2": dump(st2),
    "rc3": rc3, "ms3": ms3, "st3": dump(st3),
    "rc_warm_mem": rc_warm_mem, "st_after_mem": dump(st_after_mem),
    "rc_warm_disk": rc_warm_disk, "st_after_disk": dump(st_after_disk),
    "rc4_probe_fail": rc4_probe_fail, "st4": dump(st4),
    "rc5_reopened": rc5_reopened, "st5": dump(st5),
    "rc6_probe_ok": rc6_probe_ok, "rc6_hit": rc6_hit, "st6": dump(st6),
    "rc7_closed": rc7_closed, "rc7_hit": rc7_hit, "st7": dump(st7),
    "cleared_res": int(st_cleared.resident_modules),
}}))
"""
    out = _run_isolated_python(
        script,
        {
            "TENZZA_JIT_DISK_CACHE": "1",
            "TENZZA_JIT_DISK_CACHE_DIR": str(disk_dir),
            "TENZZA_JIT_SYNC_COMPILE": None,
            "TENZZA_FORCE_VARIANT": None,
        },
    )
    # dump = [hits, compile_ok, compile_fail, async_enq, resident]
    h0, ok0, f0, e0, _ = out["st0"]
    assert ok0 >= 1 and f0 == 0 and (ok0 + f0) >= e0, out

    # Slow #1 & #2 trip breaker OPEN
    assert out["rc1"] == MISS_ENQUEUED and out["ms1"] < 200.0
    assert out["rc1_rep"] == COMPILE_FAILED
    assert out["st1"][1:4] == [ok0, f0 + 1, e0 + 1], out
    assert out["rc2"] == MISS_ENQUEUED
    assert out["st2"][1:4] == [ok0, f0 + 2, e0 + 2], out

    # OPEN: cold p3 declines with 0 new enqueues, while warm HIT_MEM & HIT_DISK STILL succeed!
    assert out["rc3"] == UNAVAILABLE and out["ms3"] < 50.0, out
    assert out["st3"][1:4] == [ok0, f0 + 2, e0 + 2], out
    assert out["rc_warm_mem"] == HIT_EXECUTED, out
    assert out["st_after_mem"][0] == out["st3"][0] + 1, out
    assert out["st_after_mem"][1:4] == [ok0, f0 + 2, e0 + 2], out
    assert out["rc_warm_disk"] == HIT_EXECUTED, out
    assert out["st_after_disk"][0] == out["st_after_mem"][0] + 1, out
    assert out["st_after_disk"][1:4] == [ok0, f0 + 2, e0 + 2], out

    # HALF-OPEN failed probe re-opens breaker with fresh cooldown (p5 rejected immediately!)
    assert out["rc4_probe_fail"] == MISS_ENQUEUED, out
    assert out["st4"][1:4] == [ok0, f0 + 3, e0 + 3], out
    assert out["rc5_reopened"] == UNAVAILABLE, out
    assert out["st5"][1:4] == [ok0, f0 + 3, e0 + 3], out

    # HALF-OPEN -> CLOSED recovery: p6 probe succeeds, then p7 immediately enqueues & compiles!
    assert out["rc6_probe_ok"] == MISS_ENQUEUED and out["rc6_hit"] == HIT_EXECUTED, out
    assert out["st6"][1:4] == [ok0 + 1, f0 + 3, e0 + 4], out
    assert out["rc7_closed"] == MISS_ENQUEUED and out["rc7_hit"] == HIT_EXECUTED, out
    assert out["st7"][1:4] == [ok0 + 2, f0 + 3, e0 + 5], out
    assert out["cleared_res"] == 0


@_REQUIRES_GPU
def test_j5_multithreaded_concurrent_cold_warm_clear_stress(
    jit_lib: ct.CDLL, gpu: vm.GpuRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6 worker threads hammering identical & distinct expressions concurrently:
    Part A checks strict telemetry monotonicity, dedup, exact parity, and quiescence.
    Part B interleaves concurrent clear_cache() calls and verifies zero crashes, exact parity,
    and post-drain quiescence (compile_succeeded + compile_failed >= async_enqueued)."""
    monkeypatch.delenv("TENZZA_JIT_SYNC_COMPILE", raising=False)
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    n_rows = 256
    n_threads = 6
    values = np.arange(-128, 128, dtype=np.int64)
    valid = np.ones(n_rows, dtype=bool)
    valid[[0, 63, 64, 255]] = False

    # Pre-allocate per-thread GPU input/output buffers on main thread so all workers share
    # strictly disjoint device buffers (zero data races on GPU memory!).
    thread_inputs = [vm._upload_fixed_col(gpu, values, I64, valid) for _ in range(n_threads)]
    thread_outputs = [vm._alloc_fixed_dst(gpu, n_rows, I64, 8) for _ in range(n_threads)]
    shapes = [(1, 3, 5), (2, 7, 11), (4, 2, 9)]  # 3 distinct structural IR shapes

    # --- Part A: Strict monotonicity + dedup + exact parity (no clear during run) ---
    jit_lib.tenzza_expr_jit_clear_cache()
    base_st = _wait_quiescent(jit_lib)
    if base_st.rtc_available == 0:
        pytest.skip("Runtime compiler unavailable")

    stop_obs = threading.Event()
    errors: list[str] = []
    err_lock = threading.Lock()
    barrier_a = threading.Barrier(n_threads)

    def record_err(msg: str) -> None:
        with err_lock:
            errors.append(msg)

    def observer() -> None:
        prev = _stats(jit_lib)
        while not stop_obs.is_set():
            cur = _stats(jit_lib)
            for field in (
                "cache_hits",
                "cache_misses",
                "async_enqueued",
                "compile_succeeded",
                "compile_failed",
                "evictions",
                "total_compile_us",
            ):
                pv = getattr(prev, field)
                cv = getattr(cur, field)
                if cv < pv:
                    record_err(f"Non-monotonic telemetry field {field}: {cv} < {pv}")
                if cv > (1 << 60):
                    record_err(f"Wraparound/negative telemetry field {field}: {cv}")
            prev = cur
            time.sleep(0.002)

    def worker_a(tid: int) -> None:
        src = thread_inputs[tid]
        dst_view, dst_data, _ = thread_outputs[tid]
        barrier_a.wait()
        try:
            for it in range(12):
                # First 4 iterations hammer the EXACT same shape across all 6 threads (dedup!).
                shape_idx = 0 if it < 4 else ((tid + it) % len(shapes))
                n_adds, base_scale, base_off = shapes[shape_idx]
                scale = base_scale + (it % 3)
                off = base_off + tid
                prog = _build_poly_program(n_adds, scale, off)
                expected = values * scale + off * n_adds

                block_flag = 1 if (it == 4 and tid == 0) else 0
                rc = jit_lib.tenzza_expr_jit_eval(
                    ct.byref(prog), ct.byref(src), 1, None, 0, block_flag, ct.byref(dst_view), 0
                )
                if rc == HIT_EXECUTED:
                    got = gpu.download(dst_data, n_rows, np.int64)
                    if not np.array_equal(got[valid], expected[valid]):
                        record_err(f"Part A JIT parity mismatch tid={tid} it={it}")
                elif rc in (MISS_ENQUEUED, UNAVAILABLE):
                    erc = vm._eval_engine(jit_lib, "E3", prog, [src], dst_view)
                    if erc != vm.TENZZA_EXPR_OK:
                        record_err(f"Part A E3 fallback failed rc={erc} tid={tid} it={it}")
                    else:
                        got = gpu.download(dst_data, n_rows, np.int64)
                        if not np.array_equal(got[valid], expected[valid]):
                            record_err(f"Part A E3 parity mismatch tid={tid} it={it}")
                else:
                    record_err(f"Part A unexpected jit rc={rc} tid={tid} it={it}")
        except Exception as exc:
            record_err(f"Part A exception tid={tid}: {exc!r}")

    obs_th = threading.Thread(target=observer)
    obs_th.start()
    workers_a = [threading.Thread(target=worker_a, args=(t,)) for t in range(n_threads)]
    for th in workers_a:
        th.start()
    for th in workers_a:
        th.join()
    stop_obs.set()
    obs_th.join()

    assert not errors, f"Part A stress errors: {errors[:5]}"
    end_a = _wait_quiescent(jit_lib)
    compiled_delta = end_a.compile_succeeded - base_st.compile_succeeded
    assert 1 <= compiled_delta <= len(shapes), (
        f"Expected deduped compiles in [1, {len(shapes)}], got {compiled_delta}"
    )
    assert end_a.compile_failed == base_st.compile_failed
    assert (end_a.compile_succeeded + end_a.compile_failed) >= end_a.async_enqueued

    # --- Part B: Concurrent cold + warm + clear_cache() storm ---
    stop_clear = threading.Event()
    barrier_b = threading.Barrier(n_threads)

    def clearer() -> None:
        while not stop_clear.is_set():
            jit_lib.tenzza_expr_jit_clear_cache()
            time.sleep(0.015)

    def worker_b(tid: int) -> None:
        src = thread_inputs[tid]
        dst_view, dst_data, _ = thread_outputs[tid]
        barrier_b.wait()
        try:
            for it in range(10):
                n_adds, base_scale, base_off = shapes[(tid + it) % len(shapes)]
                scale = base_scale + it
                off = base_off + tid
                prog = _build_poly_program(n_adds, scale, off)
                expected = values * scale + off * n_adds
                block_flag = 1 if ((tid + it) % 4 == 0) else 0
                rc = jit_lib.tenzza_expr_jit_eval(
                    ct.byref(prog), ct.byref(src), 1, None, 0, block_flag, ct.byref(dst_view), 0
                )
                if rc == HIT_EXECUTED:
                    got = gpu.download(dst_data, n_rows, np.int64)
                    if not np.array_equal(got[valid], expected[valid]):
                        record_err(f"Part B JIT parity mismatch tid={tid} it={it}")
                elif rc in (MISS_ENQUEUED, UNAVAILABLE, COMPILE_FAILED):
                    erc = vm._eval_engine(jit_lib, "E3", prog, [src], dst_view)
                    if erc != vm.TENZZA_EXPR_OK:
                        record_err(f"Part B E3 fallback failed rc={erc}")
                    else:
                        got = gpu.download(dst_data, n_rows, np.int64)
                        if not np.array_equal(got[valid], expected[valid]):
                            record_err(f"Part B E3 parity mismatch tid={tid} it={it}")
                else:
                    record_err(f"Part B unexpected rc={rc} tid={tid} it={it}")
        except Exception as exc:
            record_err(f"Part B exception tid={tid}: {exc!r}")

    clear_th = threading.Thread(target=clearer)
    clear_th.start()
    workers_b = [threading.Thread(target=worker_b, args=(t,)) for t in range(n_threads)]
    for th in workers_b:
        th.start()
    for th in workers_b:
        th.join()
    stop_clear.set()
    clear_th.join()

    assert not errors, f"Part B stress errors: {errors[:5]}"
    end_b = _wait_quiescent(jit_lib)
    assert (end_b.compile_succeeded + end_b.compile_failed) >= end_b.async_enqueued
    jit_lib.tenzza_expr_jit_clear_cache()
    assert _stats(jit_lib).resident_modules == 0


@_REQUIRES_GPU
def test_j5_rapid_cold_miss_process_exit_teardown_10_subprocesses(tmp_path: Path) -> None:
    """Rapid cold-miss burst followed by immediate sys.exit(0) across 10 subprocesses
    must produce 0 crashes (SIGSEGV/SIGABRT) and 0 hangs."""
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "j5_teardown.duckdb"
    _build_wide_and_deep_db(db_path, n_rows=2048)

    subproc_script = r"""
import sys

project_root = sys.argv[1]
db_path = sys.argv[2]
device = sys.argv[3]
trial = int(sys.argv[4])

for p in (project_root, project_root + "/python"):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2)
# Enqueue distinct StageIR shapes (EXPR_PROJECT, FILTER_BITMASK, AGG_UNGROUPED, AGG_GROUPED, TOPN_BLOCK)
# and exit immediately while background NVRTC worker is mid-compilation.
queries = [
    f"SELECT id, ((a * {trial + 2} + b * 3) - c) FROM stage_j5_t ORDER BY id LIMIT 16",
    f"SELECT id, a FROM stage_j5_t WHERE a > {trial - 20} AND b < 45 AND g1 = {trial % 7} ORDER BY id",
    f"SELECT COUNT(*), SUM(a * 2 + b * 3 - c) FROM stage_j5_t WHERE a > -15",
    f"SELECT g1, COUNT(*), SUM(a + c), MAX(b) FROM stage_j5_t WHERE b < 50 GROUP BY g1",
    f"SELECT id, a, b FROM stage_j5_t WHERE a IS NOT NULL ORDER BY a DESC, b ASC, id ASC LIMIT 20",
]
for sql in queries:
    _ = con.execute(sql).fetchall()
con.close()
sys.exit(0)
"""
    env = os.environ.copy()
    env["TENZZA_JIT_DISK_CACHE"] = "0"
    env["TENZZA_E5_FUSED_AGG_MIN_ROWS"] = "500"
    for k in (
        "TENZZA_DISABLE_SPECIALIZATIONS",
        "TENZZA_JIT_SYNC_COMPILE",
        "TENZZA_E5_SYNC_COMPILE",
        "TENZZA_JIT_SYNC",
        "TENZZA_FORCE_VARIANT",
    ):
        env.pop(k, None)

    for trial in range(10):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                subproc_script,
                str(PROJECT_ROOT),
                str(db_path),
                device,
                str(trial),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        elapsed_s = time.perf_counter() - t0
        assert proc.returncode == 0, (
            f"Rapid exit teardown trial {trial} failed with rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert elapsed_s < 5.0, (
            f"Rapid exit teardown trial {trial} stalled during exit: {elapsed_s:.3f}s >= 5.0s"
        )
