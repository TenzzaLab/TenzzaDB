"""M7.1 JIT dispatch, cache reuse and fixed-width E3/E4 parity."""

import ctypes as ct
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

from tests.c_abi import test_expr_e3_e4_c_api as vm

REPO_ROOT = Path(__file__).resolve().parents[2]


def _engine_library_name() -> str:
    if sys.platform == "darwin":
        return "libtenzza_engine.dylib"
    if sys.platform.startswith("win"):
        return "tenzza_engine.dll"
    return "libtenzza_engine.so"


def _resolve_engine_lib() -> Path:
    env_lib = os.environ.get("TENZZA_ENGINE_LIBRARY", "").strip()
    if env_lib:
        return Path(env_lib).expanduser().resolve()
    return REPO_ROOT / "engine" / "build" / _engine_library_name()


ENGINE_LIB = _resolve_engine_lib()


@pytest.fixture(scope="module")
def expr_lib() -> ct.CDLL:
    assert "torch" not in sys.modules, "test module must never import torch"
    if not ENGINE_LIB.is_file():
        pytest.skip(f"Missing {ENGINE_LIB}; build native library first")
    lib = ct.CDLL(str(ENGINE_LIB))
    sig = [
        ct.POINTER(vm.TenzzaExprProgramDesc),
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_uint32,
        ct.c_void_p,
        ct.c_uint32,
        ct.POINTER(vm.TenzzaColumnView),
        ct.c_int32,
    ]
    lib.tenzza_expr_eval_vm.argtypes = sig
    lib.tenzza_expr_eval_vm.restype = ct.c_int32
    lib.tenzza_expr_eval_microtile.argtypes = sig
    lib.tenzza_expr_eval_microtile.restype = ct.c_int32
    return lib


@pytest.fixture
def gpu(expr_lib: ct.CDLL):
    rt = vm.GpuRuntime(expr_lib)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


HIT_EXECUTED = 0
MISS_ENQUEUED = 1
UNAVAILABLE = 2
COMPILE_FAILED = -20
I64 = vm.TENZZA_DTYPE_I64
F64 = vm.TENZZA_DTYPE_F64
FLAG_DISABLE_SPECIALIZATIONS = 1 << 2
TENZZA_AGG_OK = 0
TENZZA_AGG_VARIANT_AUTO = 0
TENZZA_AGG_OP_COUNT_STAR = 0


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


class TenzzaTableDesc(ct.Structure):
    _fields_ = [
        ("num_cols", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("row_count", ct.c_uint64),
        ("cols", ct.POINTER(vm.TenzzaColumnView)),
    ]


class TenzzaAggKeySpec(ct.Structure):
    _fields_ = [
        ("col_idx", ct.c_uint32),
        ("is_expr", ct.c_uint8),
        ("collation_is_non_binary", ct.c_uint8),
        ("seg_has_null", ct.c_uint8),
        ("_pad", ct.c_uint8),
        ("expr_program_or_null", ct.POINTER(vm.TenzzaExprProgramDesc)),
        ("d_rle_run_lengths_or_null", ct.c_void_p),
        ("rle_num_runs", ct.c_uint64),
    ]


class TenzzaAggSpec(ct.Structure):
    _fields_ = [
        ("agg_op", ct.c_int32),
        ("value_col_idx", ct.c_uint32),
        ("distinct_tier_hint", ct.c_int32),
        ("collation_is_non_binary", ct.c_uint8),
        ("has_filter_mask", ct.c_uint8),
        ("has_expr_input", ct.c_uint8),
        ("val_transform", ct.c_uint8),
        ("d_filter_bitmask_or_null", ct.c_void_p),
        ("expr_input_or_null", ct.POINTER(vm.TenzzaExprProgramDesc)),
    ]


class TenzzaAggPlanDesc(ct.Structure):
    _fields_ = [
        ("variant_hint", ct.c_int32),
        ("num_keys", ct.c_uint32),
        ("num_aggs", ct.c_uint32),
        ("order_by_agg_idx", ct.c_uint32),
        ("order_desc", ct.c_uint8),
        ("has_limit", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
        ("limit_k", ct.c_uint64),
        ("offset_m", ct.c_uint64),
        ("ndv_hint", ct.c_uint64),
        ("vram_budget_bytes", ct.c_uint64),
        ("partition_bits", ct.c_uint32),
        ("tile_rows", ct.c_uint32),
        ("keys", ct.POINTER(TenzzaAggKeySpec)),
        ("aggs", ct.POINTER(TenzzaAggSpec)),
        ("d_global_filter_bitmask_or_null", ct.c_void_p),
    ]


class TenzzaAggResultDesc(ct.Structure):
    _fields_ = [
        ("out_num_groups", ct.c_uint64),
        ("capacity_groups", ct.c_uint64),
        ("executed_variant", ct.c_int32),
        ("spill_triggered", ct.c_uint32),
        ("partitions_processed", ct.c_uint32),
        ("_pad", ct.c_uint32),
        ("peak_scratch_bytes", ct.c_uint64),
        ("d_rep_row_ids_out", ct.c_void_p),
        ("out_key_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("out_agg_cols", ct.POINTER(vm.TenzzaColumnView)),
    ]


@pytest.fixture(scope="module")
def jit(expr_lib):
    assert ct.sizeof(TenzzaExprJitStats) == 64
    column = ct.POINTER(vm.TenzzaColumnView)
    prefix = [ct.POINTER(vm.TenzzaExprProgramDesc), column, ct.c_uint32]
    word = ct.POINTER(ct.c_uint64)
    expr_lib.tenzza_expr_jit_compute_signature.argtypes = prefix + [ct.c_int32, word, word]
    expr_lib.tenzza_expr_jit_compute_signature.restype = ct.c_int32
    expr_lib.tenzza_expr_jit_eval.argtypes = prefix + [
        ct.c_void_p, ct.c_uint32, ct.c_uint8, column, ct.c_int32,
    ]
    expr_lib.tenzza_expr_jit_eval.restype = ct.c_int32
    expr_lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(TenzzaExprJitStats)]
    expr_lib.tenzza_expr_jit_stats.restype = ct.c_int32
    expr_lib.tenzza_expr_jit_clear_cache.argtypes = []
    expr_lib.tenzza_expr_jit_clear_cache.restype = None
    expr_lib.tenzza_runtime_set_disable_specializations_thread.argtypes = [ct.c_uint32]
    expr_lib.tenzza_runtime_set_disable_specializations_thread.restype = ct.c_uint32
    expr_lib.tenzza_runtime_get_disable_specializations_thread.argtypes = []
    expr_lib.tenzza_runtime_get_disable_specializations_thread.restype = ct.c_uint32
    expr_lib.tenzza_agg_eval.argtypes = [
        ct.POINTER(TenzzaTableDesc),
        ct.POINTER(TenzzaAggPlanDesc),
        ct.POINTER(TenzzaAggResultDesc),
        ct.c_int32,
    ]
    expr_lib.tenzza_agg_eval.restype = ct.c_int32
    return expr_lib


def _stats(lib):
    stats = TenzzaExprJitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(stats)) == vm.TENZZA_EXPR_OK
    return stats


@pytest.fixture
def cold(jit, gpu):
    jit.tenzza_expr_jit_clear_cache()
    try:
        assert _stats(jit).resident_modules == 0
        yield jit
    finally:
        jit.tenzza_expr_jit_clear_cache()


def _signature(lib, program, src):
    low, high = ct.c_uint64(), ct.c_uint64()
    status = lib.tenzza_expr_jit_compute_signature(
        ct.byref(program), ct.byref(src), 1, program.output_dtype, ct.byref(low), ct.byref(high)
    )
    assert status == vm.TENZZA_EXPR_OK
    return low.value, high.value


def _affine(scale, offset, dtype=I64):
    encode = vm._f64_to_i64 if dtype == F64 else int
    checked = vm.FLAG_CHECKED if dtype == I64 else 0
    return vm._build_program(
        [
            vm._instr(vm.TENZZA_EOP_COLUMN, 0, dtype, src0=0),
            vm._instr(vm.TENZZA_EOP_CONSTANT, 1, dtype, imm_i64=encode(scale)),
            vm._instr(vm.TENZZA_EOP_MULTIPLY, 2, dtype, 0, 1, flags=checked),
            vm._instr(vm.TENZZA_EOP_CONSTANT, 3, dtype, imm_i64=encode(offset)),
            vm._instr(vm.TENZZA_EOP_ADD, 4, dtype, 2, 3, flags=checked),
        ],
        output_reg=4, output_dtype=dtype, num_inputs=1,
    )


def _dispatch(lib, program, src, dst, *, block=False):
    status = lib.tenzza_expr_jit_eval(
        ct.byref(program), ct.byref(src), 1, None, 0, int(block), ct.byref(dst), 0
    )
    assert status != COMPILE_FAILED, "RTC compilation failed for an eligible program"
    return status


def _require_rtc(lib, status):
    if status == UNAVAILABLE:
        assert _stats(lib).rtc_available == 0, "Eligible flat program rejected with RTC available"
        pytest.skip("Runtime compiler unavailable")


def _check_output(gpu, output, expected, valid):
    dst, data, bits = output
    assert dst.d_data == data and dst.d_valid_bits == bits
    assert dst.row_count == len(expected)
    words = gpu.download(bits, (len(expected) + 63) // 64, np.uint64)
    np.testing.assert_array_equal(words, vm._pack_valid_bits(valid))
    actual = gpu.download(data, len(expected), expected.dtype)
    np.testing.assert_array_equal(actual[valid], expected[valid])
    if expected.dtype == np.float64:
        finite = valid & np.isfinite(expected)
        np.testing.assert_array_equal(actual[finite].view(np.uint64), expected[finite].view(np.uint64))


def _references(lib, gpu, program, src, expected, valid, status=vm.TENZZA_EXPR_OK):
    for engine in ("E3", "E4"):
        output = vm._alloc_fixed_dst(gpu, src.row_count, program.output_dtype, 8)
        assert vm._eval_engine(lib, engine, program, [src], output[0]) == status, engine
        if status == vm.TENZZA_EXPR_OK:
            _check_output(gpu, output, expected, valid)


def test_signature_ignores_literals_and_identifiers_but_preserves_structure(jit):
    src = vm._make_col_view(dtype=I64, row_count=129)
    original = _signature(jit, _affine(3, 7), src)
    src.store_table_hash = 91827
    src.store_col_idx = 11
    changed = _affine(-99, 1234)
    assert _signature(jit, changed, src) == original
    changed.instructions[4].opcode = vm.TENZZA_EOP_SUBTRACT
    assert _signature(jit, changed, src) != original
    src.has_nulls = 1
    assert _signature(jit, _affine(3, 7), src) != original


def test_nonblocking_miss_then_hit_and_literal_reuse(cold, gpu, record_property):
    values = np.arange(-128, 129, dtype=np.int64)
    valid = np.ones(len(values), dtype=bool)
    valid[[0, 63, 64, 255]] = False
    src = vm._upload_fixed_col(gpu, values, I64, valid)
    program = _affine(3, 7)
    output = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
    before = _stats(cold)
    start = time.perf_counter_ns()
    status = _dispatch(cold, program, src, output[0])
    elapsed = time.perf_counter_ns() - start
    record_property("cold_dispatch_us", elapsed / 1000)
    _require_rtc(cold, status)
    assert status == MISS_ENQUEUED
    assert gpu.download(output[1], values.nbytes, np.uint8).tolist() == [0xCC] * values.nbytes
    assert np.all(gpu.download(output[2], (len(values) + 63) // 64, np.uint64) == np.iinfo(np.uint64).max)
    queued = _stats(cold)
    assert queued.cache_misses == before.cache_misses + 1
    assert queued.async_enqueued == before.async_enqueued + 1
    expected = values * 3 + 7
    _references(cold, gpu, program, src, expected, valid)

    deadline = time.monotonic() + 30
    while True:
        status = _dispatch(cold, program, src, output[0])
        if status == HIT_EXECUTED:
            break
        assert status == MISS_ENQUEUED
        assert time.monotonic() < deadline, "Async module never became ready"
        time.sleep(0.005)
    _check_output(gpu, output, expected, valid)
    hot = _stats(cold)
    assert hot.compile_succeeded == before.compile_succeeded + 1
    assert hot.compile_failed == before.compile_failed
    assert hot.async_enqueued == before.async_enqueued + 1
    assert hot.resident_modules == 1
    assert hot.cache_hits == before.cache_hits + 1

    for scale, offset in [(-99, 1234), (3, 7)]:
        changed = _affine(scale, offset)
        assert _signature(cold, changed, src) == _signature(cold, program, src)
        fresh = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
        assert _dispatch(cold, changed, src, fresh[0]) == HIT_EXECUTED
        expected = values * scale + offset
        _check_output(gpu, fresh, expected, valid)
        _references(cold, gpu, changed, src, expected, valid)
    after = _stats(cold)
    assert after.cache_hits == hot.cache_hits + 2
    assert after.cache_misses == hot.cache_misses
    assert after.async_enqueued == hot.async_enqueued
    assert after.compile_succeeded == hot.compile_succeeded
    assert after.resident_modules == 1
    cold.tenzza_expr_jit_clear_cache()
    assert _stats(cold).resident_modules == 0


def test_checked_overflow_obeys_runtime_null_mask(cold, gpu):
    values = np.arange(129, dtype=np.int64)
    values[-1] = np.iinfo(np.int64).max
    program = _affine(1, 1)
    for masked in (True, False, True):
        valid = np.ones(len(values), dtype=bool)
        valid[0] = False
        valid[-1] = not masked
        src = vm._upload_fixed_col(gpu, values, I64, valid)
        output = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
        status = _dispatch(cold, program, src, output[0], block=True)
        _require_rtc(cold, status)
        wanted = HIT_EXECUTED if masked else vm.TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE
        assert status == wanted
        expected = np.arange(129, dtype=np.int64) + 1
        _references(cold, gpu, program, src, expected, valid, wanted)
        if masked:
            _check_output(gpu, output, expected, valid)


def test_f64_ieee_parity_and_runtime_constants(cold, gpu):
    values = np.array([np.nan, np.inf, -np.inf, -0.0, 0.0, 1 + 2**-27, 1e-310])
    src = vm._upload_fixed_col(gpu, values, F64)
    valid = np.ones(len(values), dtype=bool)
    for index, (scale, offset) in enumerate([(1 - 2**-27, -1.0), (0.5, -0.0)]):
        program = _affine(scale, offset, F64)
        output = vm._alloc_fixed_dst(gpu, len(values), F64, 8)
        status = _dispatch(cold, program, src, output[0], block=index == 0)
        _require_rtc(cold, status)
        assert status == HIT_EXECUTED
        expected = values * scale + offset
        _check_output(gpu, output, expected, valid)
        _references(cold, gpu, program, src, expected, valid)


def test_varchar_output_declines_without_enqueue(cold, gpu):
    src = vm._upload_varchar_col(gpu, ["abc", None])
    program = vm._build_program(
        [vm._instr(vm.TENZZA_EOP_COLUMN, 0, vm.TENZZA_DTYPE_VARCHAR)],
        output_reg=0, output_dtype=vm.TENZZA_DTYPE_VARCHAR, num_inputs=1,
        flags=vm.PROG_FLAG_VARCHAR,
    )
    dst = vm._alloc_varchar_dst(gpu, 2, 3)[0]
    before = _stats(cold)
    assert _dispatch(cold, program, src, dst) == UNAVAILABLE
    assert _stats(cold).async_enqueued == before.async_enqueued


def _run_grouped_count_star_agg(lib, gpu, keys_np):
    key_col = vm._upload_fixed_col(gpu, keys_np, I64)
    in_cols = (vm.TenzzaColumnView * 1)(key_col)
    table = TenzzaTableDesc()
    table.num_cols = 1
    table.row_count = len(keys_np)
    table.cols = in_cols

    key_spec = TenzzaAggKeySpec()
    key_spec.col_idx = 0
    agg_spec = TenzzaAggSpec()
    agg_spec.agg_op = TENZZA_AGG_OP_COUNT_STAR

    plan = TenzzaAggPlanDesc()
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO
    plan.num_keys = 1
    plan.num_aggs = 1
    plan.order_by_agg_idx = 0xFFFFFFFF
    plan.keys = ct.pointer(key_spec)
    plan.aggs = ct.pointer(agg_spec)

    cap = 64
    out_key_view, out_key_data, _ = vm._alloc_fixed_dst(gpu, cap, I64, 8)
    out_agg_view, out_agg_data, _ = vm._alloc_fixed_dst(gpu, cap, I64, 8)
    out_keys = (vm.TenzzaColumnView * 1)(out_key_view)
    out_aggs = (vm.TenzzaColumnView * 1)(out_agg_view)
    d_rep_ids = gpu.alloc(cap * 4, fill_byte=0)

    res = TenzzaAggResultDesc()
    res.capacity_groups = cap
    res.d_rep_row_ids_out = d_rep_ids
    res.out_key_cols = out_keys
    res.out_agg_cols = out_aggs

    status = lib.tenzza_agg_eval(ct.byref(table), ct.byref(plan), ct.byref(res), 0)
    assert status == TENZZA_AGG_OK
    g = int(res.out_num_groups)
    got_keys = gpu.download(out_key_data, g, np.int64)
    got_cnts = gpu.download(out_agg_data, g, np.int64)
    return dict(zip(got_keys.tolist(), got_cnts.tolist()))


def test_disable_specializations_program_flag_and_thread_policy(cold, gpu, monkeypatch):
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    assert (vm.PROG_FLAG_INT128 & FLAG_DISABLE_SPECIALIZATIONS) == 0
    assert (vm.PROG_FLAG_VARCHAR & FLAG_DISABLE_SPECIALIZATIONS) == 0

    values = np.arange(-1024, 1024, dtype=np.int64)
    valid = np.ones(len(values), dtype=bool)
    valid[[0, 63, 64, 1023]] = False
    expected = values * 3 + 7
    src = vm._upload_fixed_col(gpu, values, I64, valid)

    # (a) Per-program flag TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS (1 << 2):
    #     JIT returns UNAVAILABLE, E3 VM succeeds with exact output & 0 JIT activity,
    #     and bit 2 does NOT trigger USES_INT128 (which E3 rejects with UNSUPPORTED).
    flagged = _affine(3, 7)
    flagged.flags = FLAG_DISABLE_SPECIALIZATIONS
    before_a = _stats(cold)
    out_jit_a = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
    assert _dispatch(cold, flagged, src, out_jit_a[0], block=True) == UNAVAILABLE
    out_vm_a = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
    assert vm._eval_engine(cold, "E3", flagged, [src], out_vm_a[0]) == vm.TENZZA_EXPR_OK
    _check_output(gpu, out_vm_a, expected, valid)
    after_a = _stats(cold)
    assert after_a.cache_hits == before_a.cache_hits
    assert after_a.cache_misses == before_a.cache_misses
    assert after_a.async_enqueued == before_a.async_enqueued
    assert after_a.compile_succeeded == before_a.compile_succeeded
    assert after_a.resident_modules == 0

    # (b) Thread-local policy tenzza_runtime_set_disable_specializations_thread(1):
    #     JIT returns UNAVAILABLE, E3 VM & tenzza_agg_eval incur 0 JIT activity,
    #     another thread reads 0, and restoring 0 re-enables JIT cleanly.
    plain = _affine(3, 7)
    assert cold.tenzza_runtime_get_disable_specializations_thread() == 0
    prev = cold.tenzza_runtime_set_disable_specializations_thread(1)
    try:
        assert prev == 0
        assert cold.tenzza_runtime_get_disable_specializations_thread() == 1

        other_thread_vals = []

        def _probe_other_thread():
            other_thread_vals.append(cold.tenzza_runtime_get_disable_specializations_thread())

        t = threading.Thread(target=_probe_other_thread)
        t.start()
        t.join()
        assert other_thread_vals == [0]

        before_b = _stats(cold)
        out_jit_b = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
        assert _dispatch(cold, plain, src, out_jit_b[0], block=True) == UNAVAILABLE

        out_vm_b = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
        assert vm._eval_engine(cold, "E3", plain, [src], out_vm_b[0]) == vm.TENZZA_EXPR_OK
        _check_output(gpu, out_vm_b, expected, valid)

        agg_keys = np.tile(np.arange(16, dtype=np.int64), 125_000)
        got_groups = _run_grouped_count_star_agg(cold, gpu, agg_keys)
        assert got_groups == {k: 125_000 for k in range(16)}

        after_b = _stats(cold)
        assert after_b.cache_hits == before_b.cache_hits
        assert after_b.cache_misses == before_b.cache_misses
        assert after_b.async_enqueued == before_b.async_enqueued
        assert after_b.compile_succeeded == before_b.compile_succeeded
        assert after_b.resident_modules == 0
    finally:
        restored_prev = cold.tenzza_runtime_set_disable_specializations_thread(0)
    assert restored_prev == 1
    assert cold.tenzza_runtime_get_disable_specializations_thread() == 0

    out_reenabled = vm._alloc_fixed_dst(gpu, len(values), I64, 8)
    status = _dispatch(cold, plain, src, out_reenabled[0], block=True)
    _require_rtc(cold, status)
    assert status == HIT_EXECUTED
    _check_output(gpu, out_reenabled, expected, valid)
    reenabled_stats = _stats(cold)
    assert reenabled_stats.resident_modules >= 1
    assert (
        reenabled_stats.compile_succeeded > after_b.compile_succeeded
        or reenabled_stats.cache_hits > after_b.cache_hits
    )
