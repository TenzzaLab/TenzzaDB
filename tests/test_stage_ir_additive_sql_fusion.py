# SPDX-License-Identifier: Apache-2.0
"""Phase 4 Slice P4-5 End-to-End Additive StageIR SQL Fusion & Transient Carrier Suite.

Verifies all P4-5 deliverables (`AC-9.1`) in both direct C ABI (`ctypes`) and real SQL
via `tenzza.connect` against DuckDB 1.3.0 (in BOTH `DS=0` and `DS=1`):
1. `tenzza_stage_exec_post_agg_topk`: fail-closed validation, HAVING-only, HAVING +
   ORDER BY + BlockTopK (`LIMIT`/`OFFSET`, `ASC`/`DESC`, `NULLS FIRST`/`NULLS LAST`,
   empty inputs, 0-surviving HAVING, `OFFSET >= surviving`, `out_cols` materialization).
2. `tenzza_stage_exec_hash_build`: fail-closed validation, empty input, NULL keys,
   duplicate keys (`DEDUP_KEYS` on/off), fused filter + computed key expr, caller HT
   buffers, SIP Bloom bitset, and capacity overflow (`TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE`).
3. `tenzza_stage_exec_multi_sink`: fail-closed validation, empty input, single-pass
   ROLLUP/CUBE/GROUPING SETS with shared filter & pre-sink exprs, NULL keys, negative
   values, and `TENZZA_EXPR_ERR_BUFFER_TOO_SMALL` retry.
4. `TENZZA_STORAGE_FIXED_DICT_TRANSIENT` (=9) and `TENZZA_STORAGE_TRANSIENT_RLE` (=10,
   both `d_lens` and `d_offs`) carriers across PostAggTopk, HashBuild, and MultiSink.
5. Real SQL end-to-end parity in `DS=0` and `DS=1` with 0 CPU fallbacks, 0 evictions,
   `query_live_bytes == 0`, `store_pinned_bytes == 0`, and 0 Tier-2/JIT leaks under `DS=1`.
"""

from __future__ import annotations

import ctypes as ct
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tests.c_abi import test_expr_e3_e4_c_api as vm  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402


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

        return detect_gpu_device() if find_engine_library() is not None else None
    except Exception:
        return None


_GPU_DEVICE = _detect_gpu_device()
_DEV_ID = int(_GPU_DEVICE.split(":")[1]) if _GPU_DEVICE and ":" in _GPU_DEVICE else 0
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="P4-5 additive StageIR SQL fusion suite requires a built native engine and GPU",
)

# Storage kinds & flags (from tenzza_types.h, tenzza_sort_api.h, tenzza_agg_api.h, tenzza_expr_api.h)
TENZZA_STORAGE_FIXED_DICT_TRANSIENT = 9
TENZZA_STORAGE_TRANSIENT_RLE = 10

TENZZA_EXPR_ERR_BUFFER_TOO_SMALL = -8

TENZZA_ORDER_ASC = 0
TENZZA_ORDER_DESC = 1
TENZZA_ORDER_NULLS_FIRST = 0
TENZZA_ORDER_NULLS_LAST = 2

TENZZA_STAGE_POST_AGG_FLAG_NONE = 0
TENZZA_STAGE_POST_AGG_FLAG_HAS_LIMIT = 1 << 0
TENZZA_STAGE_POST_AGG_FLAG_STABLE_TIEBREAK = 1 << 1
TENZZA_STAGE_POST_AGG_FLAG_DISABLE_SPECIALIZATIONS = 1 << 2

TENZZA_STAGE_HASH_BUILD_FLAG_NONE = 0
TENZZA_STAGE_HASH_BUILD_FLAG_DEDUP_KEYS = 1 << 0
TENZZA_STAGE_HASH_BUILD_FLAG_BUILD_BLOOM = 1 << 1
TENZZA_STAGE_HASH_BUILD_FLAG_DISABLE_SPECIALIZATIONS = 1 << 2

TENZZA_STAGE_MULTI_SINK_FLAG_NONE = 0
TENZZA_STAGE_MULTI_SINK_FLAG_ROLLUP = 1 << 0
TENZZA_STAGE_MULTI_SINK_FLAG_CUBE = 1 << 1
TENZZA_STAGE_MULTI_SINK_FLAG_DISABLE_SPECIALIZATIONS = 1 << 2

TENZZA_AGG_OP_COUNT_STAR = 0
TENZZA_AGG_OP_COUNT = 1
TENZZA_AGG_OP_SUM_I128 = 2
TENZZA_AGG_OP_SUM_F64 = 3
TENZZA_AGG_OP_AVG = 4
TENZZA_AGG_OP_MIN = 5
TENZZA_AGG_OP_MAX = 6

_BANNED_DS1_TOKENS = (
    "expr.e5_jit",
    "sort.tiny_alu_topn",
    "join.partitioned_zeromat",
    "zeromat",
    "agg.a1_block_smem",
    "agg.a2_direct_array",
    "agg.a3_compressed_preagg",
    "agg.l2_radix_bitmask_distinct",
    "join.j1_smem_broadcast",
    "join.j4_semi_bloom",
    "str.short_key128",
)


class _MemArbStats(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("unified_memory", ct.c_uint8), ("_pad", ct.c_uint8 * 7)]


class _TenzzaAggKeySpec(ct.Structure):
    _fields_ = [
        ("col_idx", ct.c_uint32),
        ("is_expr", ct.c_uint8),
        ("collation_is_non_binary", ct.c_uint8),
        ("seg_has_null", ct.c_uint8),
        ("_pad", ct.c_uint8),
        ("expr_program_or_null", ct.c_void_p),
        ("d_rle_run_lengths_or_null", ct.c_void_p),
        ("rle_num_runs", ct.c_uint64),
    ]


class _TenzzaAggSpec(ct.Structure):
    _fields_ = [
        ("agg_op", ct.c_int32),
        ("value_col_idx", ct.c_uint32),
        ("distinct_tier_hint", ct.c_int32),
        ("collation_is_non_binary", ct.c_uint8),
        ("has_filter_mask", ct.c_uint8),
        ("has_expr_input", ct.c_uint8),
        ("val_transform", ct.c_uint8),
        ("d_filter_bitmask_or_null", ct.c_void_p),
        ("expr_input_or_null", ct.c_void_p),
    ]


class _TenzzaAggPlanDesc(ct.Structure):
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
        ("keys", ct.POINTER(_TenzzaAggKeySpec)),
        ("aggs", ct.POINTER(_TenzzaAggSpec)),
        ("d_global_filter_bitmask_or_null", ct.c_void_p),
    ]


class _TenzzaAggResultDesc(ct.Structure):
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


class TenzzaStagePostAggTopkDesc(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("input_group_count", ct.c_uint64),
        ("num_input_cols", ct.c_uint32),
        ("num_order_keys", ct.c_uint32),
        ("input_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("having_expr_or_null", ct.POINTER(vm.TenzzaExprProgramDesc)),
        ("order_key_col_indices", ct.POINTER(ct.c_uint32)),
        ("order_key_flags", ct.POINTER(ct.c_uint32)),
        ("order_key_exprs_or_null", ct.POINTER(ct.POINTER(vm.TenzzaExprProgramDesc))),
        ("d_in_valid_bits_or_null", ct.c_void_p),
        ("limit_k", ct.c_uint64),
        ("offset_m", ct.c_uint64),
        ("stream", ct.c_void_p),
        ("device_id", ct.c_int32),
        ("num_out_cols", ct.c_uint32),
        ("d_out_row_ids", ct.c_void_p),
        ("out_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("reserved", ct.c_uint64 * 4),
    ]


class TenzzaStagePostAggTopkResult(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("status", ct.c_int32),
        ("rows_after_having", ct.c_uint64),
        ("out_row_count", ct.c_uint64),
        ("d_out_row_ids", ct.c_void_p),
        ("out_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("num_out_cols", ct.c_uint32),
        ("flags_out", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class TenzzaStageHashBuildDesc(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("row_count", ct.c_uint64),
        ("num_input_cols", ct.c_uint32),
        ("num_key_cols", ct.c_uint32),
        ("num_payload_cols", ct.c_uint32),
        ("_pad0", ct.c_uint32),
        ("input_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("d_in_filter_bits_or_null", ct.c_void_p),
        ("filter_expr_or_null", ct.POINTER(vm.TenzzaExprProgramDesc)),
        ("key_col_indices", ct.POINTER(ct.c_uint32)),
        ("key_exprs_or_null", ct.POINTER(ct.POINTER(vm.TenzzaExprProgramDesc))),
        ("payload_col_indices", ct.POINTER(ct.c_uint32)),
        ("ht_capacity", ct.c_uint64),
        ("d_ht_keys_buf", ct.c_void_p),
        ("d_ht_vals_buf", ct.c_void_p),
        ("d_ht_next_buf", ct.c_void_p),
        ("d_bloom_bits_out", ct.c_void_p),
        ("bloom_num_bits", ct.c_uint64),
        ("ht_handle_in", ct.c_uint64),
        ("stream", ct.c_void_p),
        ("device_id", ct.c_int32),
        ("_pad1", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class TenzzaStageHashBuildResult(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("status", ct.c_int32),
        ("ht_handle_out", ct.c_uint64),
        ("inserted_rows_out", ct.c_uint64),
        ("unique_keys_out", ct.c_uint64),
        ("ht_capacity_out", ct.c_uint64),
        ("max_chain_out", ct.c_uint32),
        ("flags_out", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class TenzzaStageMultiSinkItem(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("grouping_key_bitmask", ct.c_uint64),
        ("grouping_id", ct.c_uint64),
        ("sink_plan_desc", ct.c_void_p),
        ("sink_plan_bytes", ct.c_uint64),
        ("sink_out_buf", ct.c_void_p),
        ("sink_out_cap_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 2),
    ]


class TenzzaStageMultiSinkDesc(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("row_count", ct.c_uint64),
        ("num_input_cols", ct.c_uint32),
        ("num_sinks", ct.c_uint32),
        ("input_cols", ct.POINTER(vm.TenzzaColumnView)),
        ("d_in_filter_bits_or_null", ct.c_void_p),
        ("filter_expr_or_null", ct.POINTER(vm.TenzzaExprProgramDesc)),
        ("shared_exprs_or_null", ct.POINTER(ct.POINTER(vm.TenzzaExprProgramDesc))),
        ("num_shared_exprs", ct.c_uint32),
        ("_pad0", ct.c_uint32),
        ("sinks", ct.POINTER(TenzzaStageMultiSinkItem)),
        ("stream", ct.c_void_p),
        ("device_id", ct.c_int32),
        ("_pad1", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class TenzzaStageMultiSinkResult(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("status", ct.c_int32),
        ("rows_processed", ct.c_uint64),
        ("total_groups_out", ct.c_uint64),
        ("per_sink_groups_out_or_null", ct.POINTER(ct.c_uint64)),
        ("completed_sinks", ct.c_uint32),
        ("flags_out", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


def _engine_lib_path() -> Path:
    for env_key in ("TENZZA_ENGINE_LIB", "TENZZA_ENGINE_LIBRARY"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
    name = "libtenzza_engine.dylib" if sys.platform == "darwin" else "libtenzza_engine.so"
    return PROJECT_ROOT / "engine" / "build" / name


def _load_engine() -> ct.CDLL:
    lib = ct.CDLL(str(_engine_lib_path()))
    lib.tenzza_mem_arbitrator_stats.argtypes = [ct.c_int32, ct.POINTER(_MemArbStats)]
    lib.tenzza_mem_arbitrator_stats.restype = ct.c_int32
    lib.tenzza_stage_exec_post_agg_topk.argtypes = [
        ct.POINTER(TenzzaStagePostAggTopkDesc),
        ct.POINTER(TenzzaStagePostAggTopkResult),
    ]
    lib.tenzza_stage_exec_post_agg_topk.restype = ct.c_int32
    lib.tenzza_stage_exec_hash_build.argtypes = [
        ct.POINTER(TenzzaStageHashBuildDesc),
        ct.POINTER(TenzzaStageHashBuildResult),
    ]
    lib.tenzza_stage_exec_hash_build.restype = ct.c_int32
    lib.tenzza_stage_exec_multi_sink.argtypes = [
        ct.POINTER(TenzzaStageMultiSinkDesc),
        ct.POINTER(TenzzaStageMultiSinkResult),
    ]
    lib.tenzza_stage_exec_multi_sink.restype = ct.c_int32
    return lib


def _arb_live_and_pinned(lib: ct.CDLL, device_id: int = _DEV_ID) -> tuple[int, int]:
    st = _MemArbStats()
    assert lib.tenzza_mem_arbitrator_stats(device_id, ct.byref(st)) == 0
    return int(st.u[4]), int(st.u[3])


def _make_cmp_const_program(col_idx: int, col_dtype: int, cmp_op: int, const_i64: int) -> vm.TenzzaExprProgramDesc:
    prog = vm.TenzzaExprProgramDesc()
    prog.num_instructions = 3
    prog.output_reg = 2
    prog.output_dtype = vm.TENZZA_DTYPE_BOOL
    prog.num_inputs = col_idx + 1
    prog.max_live_regs = 3
    # r0 = col[col_idx]
    prog.instructions[0].opcode = vm.TENZZA_EOP_COLUMN
    prog.instructions[0].dst_reg = 0
    prog.instructions[0].src0_reg = col_idx
    prog.instructions[0].result_type = col_dtype
    # r1 = const
    prog.instructions[1].opcode = vm.TENZZA_EOP_CONSTANT
    prog.instructions[1].dst_reg = 1
    prog.instructions[1].result_type = col_dtype
    prog.instructions[1].imm_i64 = int(const_i64)
    # r2 = r0 <op> r1
    prog.instructions[2].opcode = cmp_op
    prog.instructions[2].dst_reg = 2
    prog.instructions[2].src0_reg = 0
    prog.instructions[2].src1_reg = 1
    prog.instructions[2].result_type = vm.TENZZA_DTYPE_BOOL
    return prog


def _make_linear_expr_program(col_idx: int, col_dtype: int, mul_c: int, add_c: int) -> vm.TenzzaExprProgramDesc:
    prog = vm.TenzzaExprProgramDesc()
    prog.num_instructions = 5
    prog.output_reg = 4
    prog.output_dtype = col_dtype
    prog.num_inputs = col_idx + 1
    prog.max_live_regs = 5
    prog.instructions[0].opcode = vm.TENZZA_EOP_COLUMN
    prog.instructions[0].dst_reg = 0
    prog.instructions[0].src0_reg = col_idx
    prog.instructions[0].result_type = col_dtype
    prog.instructions[1].opcode = vm.TENZZA_EOP_CONSTANT
    prog.instructions[1].dst_reg = 1
    prog.instructions[1].result_type = col_dtype
    prog.instructions[1].imm_i64 = int(mul_c)
    prog.instructions[2].opcode = vm.TENZZA_EOP_MULTIPLY
    prog.instructions[2].dst_reg = 2
    prog.instructions[2].src0_reg = 0
    prog.instructions[2].src1_reg = 1
    prog.instructions[2].result_type = col_dtype
    prog.instructions[3].opcode = vm.TENZZA_EOP_CONSTANT
    prog.instructions[3].dst_reg = 3
    prog.instructions[3].result_type = col_dtype
    prog.instructions[3].imm_i64 = int(add_c)
    prog.instructions[4].opcode = vm.TENZZA_EOP_ADD
    prog.instructions[4].dst_reg = 4
    prog.instructions[4].src0_reg = 2
    prog.instructions[4].src1_reg = 3
    prog.instructions[4].result_type = col_dtype
    return prog


def _alloc_out_view(gpu: EngineGpuMemory, dtype: int, row_count: int, elem_bytes: int) -> vm.TenzzaColumnView:
    d_data = gpu.alloc(max(1, row_count) * elem_bytes, fill_byte=0)
    words = max(1, (row_count + 63) // 64)
    d_valid = gpu.alloc(words * 8, fill_byte=0xFF)
    return vm._make_col_view(
        dtype=dtype, row_count=row_count, data=d_data, valid_bits=d_valid, has_nulls=1
    )


def _download_nullable_i64(gpu: EngineGpuMemory, view: vm.TenzzaColumnView) -> list[int | None]:
    n = int(view.row_count)
    if n == 0:
        return []
    vals = gpu.download(int(view.d_data), n, np.int64)
    if view.has_nulls and view.d_valid_bits:
        words = gpu.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64)
        valid = vm._unpack_valid_bits(words, n)
        return [int(vals[i]) if valid[i] else None for i in range(n)]
    return [int(v) for v in vals]


def _download_nullable_i32(gpu: EngineGpuMemory, view: vm.TenzzaColumnView) -> list[int | None]:
    n = int(view.row_count)
    if n == 0:
        return []
    vals = gpu.download(int(view.d_data), n, np.int32)
    if view.has_nulls and view.d_valid_bits:
        words = gpu.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64)
        valid = vm._unpack_valid_bits(words, n)
        return [int(vals[i]) if valid[i] else None for i in range(n)]
    return [int(v) for v in vals]


def _download_nullable_i128(gpu: EngineGpuMemory, view: vm.TenzzaColumnView) -> list[int | None]:
    n = int(view.row_count)
    if n == 0:
        return []
    raw = gpu.download(int(view.d_data), n, vm._i128_dtype())
    vals = [vm._pair_to_i128(int(raw["lo"][i]), int(raw["hi"][i])) for i in range(n)]
    if view.has_nulls and view.d_valid_bits:
        words = gpu.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64)
        valid = vm._unpack_valid_bits(words, n)
        return [vals[i] if valid[i] else None for i in range(n)]
    return vals


def _download_nullable_f64(gpu: EngineGpuMemory, view: vm.TenzzaColumnView) -> list[float | None]:
    n = int(view.row_count)
    if n == 0:
        return []
    vals = gpu.download(int(view.d_data), n, np.float64)
    if view.has_nulls and view.d_valid_bits:
        words = gpu.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64)
        valid = vm._unpack_valid_bits(words, n)
        return [float(vals[i]) if valid[i] else None for i in range(n)]
    return [float(v) for v in vals]


def _val_eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) and math.isinf(b):
            return (a > 0) == (b > 0)
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return a == b if not isinstance(a, Decimal) else (isinstance(b, Decimal) and a == b)


def _norm_sort_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(
        (0, 0, "")
        if v is None
        else (
            (2, 0, "nan")
            if isinstance(v, float) and math.isnan(v)
            else ((1, 0.0 if v == 0.0 else v, "") if isinstance(v, float) else (1, v, ""))
        )
        for v in row
    )


def _assert_rows_eq(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for i, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {i} width {len(ar)} != {len(er)}"
        for c, (av, ev) in enumerate(zip(ar, er)):
            assert _val_eq(av, ev), f"{ctx}: row {i} col {c}: actual={av!r} != expected={ev!r}"


def _variant_tokens(st: dict[str, Any]) -> list[str]:
    toks: list[str] = []
    for k in ("physical_variant", "operator_family", "primary_variant"):
        v = st.get(k)
        if isinstance(v, str) and v:
            toks.extend(s.strip() for s in v.split(",") if s.strip())
    ev = st.get("executed_variants")
    if isinstance(ev, (list, tuple)):
        toks.extend(str(x) for x in ev if x)
    elif isinstance(ev, str) and ev:
        toks.extend(s.strip() for s in ev.split(",") if s.strip())
    return toks


def _assert_ds1_clean(st: dict[str, Any], ctx: str) -> None:
    toks = _variant_tokens(st)
    for tok in toks:
        low = tok.lower()
        for bad in _BANNED_DS1_TOKENS:
            assert bad not in low, f"{ctx}: DS=1 leaked banned token {tok!r} (all={toks})"


# ============================================================================
# Part 1: Direct C ABI Tests (Fail-Closed, PostAggTopk, HashBuild, MultiSink,
#         and FIXED_DICT_TRANSIENT / TRANSIENT_RLE Carriers)
# ============================================================================


def test_c_abi_fail_closed_validation() -> None:
    """All 3 additive StageIR entrypoints validate struct_size, NULL pointers, DS flag, and bad args."""
    assert ct.sizeof(TenzzaStagePostAggTopkDesc) == 152
    assert ct.sizeof(TenzzaStagePostAggTopkResult) == 80
    assert ct.sizeof(TenzzaStageHashBuildDesc) == 184
    assert ct.sizeof(TenzzaStageHashBuildResult) == 80
    assert ct.sizeof(TenzzaStageMultiSinkItem) == 72
    assert ct.sizeof(TenzzaStageMultiSinkDesc) == 120
    assert ct.sizeof(TenzzaStageMultiSinkResult) == 72

    lib = _load_engine()

    # PostAggTopk fail-closed checks
    p_res = TenzzaStagePostAggTopkResult()
    assert lib.tenzza_stage_exec_post_agg_topk(None, ct.byref(p_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
    assert p_res.struct_size == 80 and p_res.status == vm.TENZZA_EXPR_ERR_INVALID_ARG
    p_desc = TenzzaStagePostAggTopkDesc(struct_size=12, device_id=_DEV_ID)
    assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
    assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), None) == vm.TENZZA_EXPR_ERR_INVALID_ARG
    p_desc = TenzzaStagePostAggTopkDesc(
        struct_size=ct.sizeof(TenzzaStagePostAggTopkDesc),
        flags=TENZZA_STAGE_POST_AGG_FLAG_DISABLE_SPECIALIZATIONS,
        device_id=_DEV_ID,
    )
    assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_ERR_UNSUPPORTED
    assert p_res.status == vm.TENZZA_EXPR_ERR_UNSUPPORTED

    # HashBuild fail-closed checks
    h_res = TenzzaStageHashBuildResult()
    assert lib.tenzza_stage_exec_hash_build(None, ct.byref(h_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
    assert h_res.struct_size == 80 and h_res.status == vm.TENZZA_EXPR_ERR_INVALID_ARG
    h_desc = TenzzaStageHashBuildDesc(struct_size=4, device_id=_DEV_ID)
    assert lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
    h_desc = TenzzaStageHashBuildDesc(
        struct_size=ct.sizeof(TenzzaStageHashBuildDesc),
        flags=TENZZA_STAGE_HASH_BUILD_FLAG_DISABLE_SPECIALIZATIONS,
        device_id=_DEV_ID,
    )
    assert lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res)) == vm.TENZZA_EXPR_ERR_UNSUPPORTED
    # Unaligned bloom bit count -> INVALID_ARG
    h_desc = TenzzaStageHashBuildDesc(
        struct_size=ct.sizeof(TenzzaStageHashBuildDesc),
        num_key_cols=1,
        bloom_num_bits=17,
        device_id=_DEV_ID,
    )
    assert lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG

    # MultiSink fail-closed checks
    m_res = TenzzaStageMultiSinkResult()
    assert lib.tenzza_stage_exec_multi_sink(None, ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
    assert m_res.struct_size == 72 and m_res.status == vm.TENZZA_EXPR_ERR_INVALID_ARG
    m_desc = TenzzaStageMultiSinkDesc(struct_size=8, device_id=_DEV_ID)
    assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
    m_desc = TenzzaStageMultiSinkDesc(
        struct_size=ct.sizeof(TenzzaStageMultiSinkDesc),
        flags=TENZZA_STAGE_MULTI_SINK_FLAG_DISABLE_SPECIALIZATIONS,
        device_id=_DEV_ID,
    )
    assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_UNSUPPORTED
    m_desc = TenzzaStageMultiSinkDesc(struct_size=ct.sizeof(TenzzaStageMultiSinkDesc), num_sinks=0, device_id=_DEV_ID)
    assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG

    live, pinned = _arb_live_and_pinned(lib)
    assert live == 0 and pinned == 0


def test_c_abi_post_agg_topk_and_having() -> None:
    """Direct C ABI execution of PostAgg + HAVING + ORDER BY + BlockTopK (incl. empty/0-match/OFFSET)."""
    lib = _load_engine()
    gpu = EngineGpuMemory(lib, _DEV_ID)
    try:
        # 1. Empty input (N = 0)
        p_desc = TenzzaStagePostAggTopkDesc(
            struct_size=ct.sizeof(TenzzaStagePostAggTopkDesc),
            flags=TENZZA_STAGE_POST_AGG_FLAG_HAS_LIMIT,
            input_group_count=0,
            limit_k=5,
            offset_m=0,
            device_id=_DEV_ID,
        )
        p_res = TenzzaStagePostAggTopkResult()
        assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_OK
        assert p_res.rows_after_having == 0 and p_res.out_row_count == 0

        # Build 64 grouped rows with NULLs, ties, and negative sums
        n = 64
        keys = np.array([(i % 16) - 6 for i in range(n)], dtype=np.int32)
        key_valid = np.array([i % 9 != 0 for i in range(n)], dtype=np.bool_)
        sums = np.array([((i * 17) % 41) - 20 for i in range(n)], dtype=np.int64)
        sum_valid = np.array([i % 11 != 0 for i in range(n)], dtype=np.bool_)

        in_views = (vm.TenzzaColumnView * 2)(
            vm._upload_fixed_col(gpu, keys, vm.TENZZA_DTYPE_I32, key_valid),
            vm._upload_fixed_col(gpu, sums, vm.TENZZA_DTYPE_I64, sum_valid),
        )

        # 2. HAVING filters 100% of groups (sum > 1000)
        prog_none = _make_cmp_const_program(1, vm.TENZZA_DTYPE_I64, vm.TENZZA_EOP_GREATER_THAN, 1000)
        d_ids = gpu.alloc(n * 4)
        out_views = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, n, 4),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, n, 8),
        )
        p_desc = TenzzaStagePostAggTopkDesc(
            struct_size=ct.sizeof(TenzzaStagePostAggTopkDesc),
            flags=TENZZA_STAGE_POST_AGG_FLAG_HAS_LIMIT,
            input_group_count=n,
            num_input_cols=2,
            num_order_keys=0,
            input_cols=in_views,
            having_expr_or_null=ct.pointer(prog_none),
            limit_k=10,
            offset_m=0,
            device_id=_DEV_ID,
            num_out_cols=2,
            d_out_row_ids=d_ids,
            out_cols=out_views,
        )
        p_res = TenzzaStagePostAggTopkResult()
        assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_OK
        assert p_res.rows_after_having == 0 and p_res.out_row_count == 0
        assert out_views[0].row_count == 0 and out_views[1].row_count == 0

        # 3. Fused HAVING (sum >= -5) + ORDER BY (sum DESC NULLS LAST, key ASC NULLS FIRST) LIMIT 9 OFFSET 4
        prog_ge = _make_cmp_const_program(1, vm.TENZZA_DTYPE_I64, vm.TENZZA_EOP_GREATER_THAN_OR_EQUAL, -5)
        kidx = (ct.c_uint32 * 2)(1, 0)
        kflags = (ct.c_uint32 * 2)(
            TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST,
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST,
        )
        out_views = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, 9, 4),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, 9, 8),
        )
        p_desc = TenzzaStagePostAggTopkDesc(
            struct_size=ct.sizeof(TenzzaStagePostAggTopkDesc),
            flags=TENZZA_STAGE_POST_AGG_FLAG_HAS_LIMIT | TENZZA_STAGE_POST_AGG_FLAG_STABLE_TIEBREAK,
            input_group_count=n,
            num_input_cols=2,
            num_order_keys=2,
            input_cols=in_views,
            having_expr_or_null=ct.pointer(prog_ge),
            order_key_col_indices=kidx,
            order_key_flags=kflags,
            limit_k=9,
            offset_m=4,
            device_id=_DEV_ID,
            num_out_cols=2,
            d_out_row_ids=d_ids,
            out_cols=out_views,
        )
        p_res = TenzzaStagePostAggTopkResult()
        assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_OK

        # Python reference with exact SQL NULLS LAST / NULLS FIRST + stable tie-break
        surviving = [
            (i, int(keys[i]) if key_valid[i] else None, int(sums[i]) if sum_valid[i] else None)
            for i in range(n)
            if sum_valid[i] and int(sums[i]) >= -5
        ]
        assert p_res.rows_after_having == len(surviving)
        surviving.sort(
            key=lambda r: (
                (1, 0) if r[2] is None else (0, -r[2]),
                (0, 0) if r[1] is None else (1, r[1]),
                r[0],
            )
        )
        exp_slice = surviving[4 : 4 + 9]
        assert p_res.out_row_count == len(exp_slice)
        got_ids = gpu.download(d_ids, int(p_res.out_row_count), np.uint32).tolist()
        assert got_ids == [r[0] for r in exp_slice]
        assert _download_nullable_i32(gpu, out_views[0]) == [r[1] for r in exp_slice]
        assert _download_nullable_i64(gpu, out_views[1]) == [r[2] for r in exp_slice]

        # 4. OFFSET >= surviving, LIMIT 0, and OFFSET without HAS_LIMIT flag (P2-2)
        p_desc.offset_m = len(surviving) + 5
        assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_OK
        assert p_res.rows_after_having == len(surviving) and p_res.out_row_count == 0
        p_desc.offset_m = 0
        p_desc.limit_k = 0
        assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_OK
        assert p_res.rows_after_having == len(surviving) and p_res.out_row_count == 0
        off_only_out = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, len(surviving), 4),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, len(surviving), 8),
        )
        p_desc.flags = TENZZA_STAGE_POST_AGG_FLAG_STABLE_TIEBREAK
        p_desc.offset_m = 5
        p_desc.limit_k = 0
        p_desc.out_cols = off_only_out
        assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_OK
        assert p_res.rows_after_having == len(surviving) and p_res.out_row_count == len(surviving) - 5
        assert gpu.download(d_ids, int(p_res.out_row_count), np.uint32).tolist() == [r[0] for r in surviving[5:]]
        assert _download_nullable_i64(gpu, off_only_out[1]) == [r[2] for r in surviving[5:]]
    finally:
        gpu.free_all()

    live, pinned = _arb_live_and_pinned(lib)
    assert live == 0 and pinned == 0


def test_c_abi_hash_build_and_bloom() -> None:
    """Direct C ABI HashBuild: empty, NULL keys, duplicates, filter+key expr, Bloom, and overflow."""
    lib = _load_engine()
    gpu = EngineGpuMemory(lib, _DEV_ID)
    try:
        # 1. Empty input (row_count == 0)
        kidx1 = (ct.c_uint32 * 1)(0)
        empty_in = (vm.TenzzaColumnView * 1)(vm._make_col_view(dtype=vm.TENZZA_DTYPE_I32, row_count=0))
        d_bloom = gpu.alloc(128, fill_byte=0xAA)
        h_desc = TenzzaStageHashBuildDesc(
            struct_size=ct.sizeof(TenzzaStageHashBuildDesc),
            flags=TENZZA_STAGE_HASH_BUILD_FLAG_BUILD_BLOOM,
            row_count=0,
            num_input_cols=1,
            num_key_cols=1,
            input_cols=empty_in,
            key_col_indices=kidx1,
            ht_capacity=64,
            d_bloom_bits_out=d_bloom,
            bloom_num_bits=1024,
            device_id=_DEV_ID,
        )
        h_res = TenzzaStageHashBuildResult()
        assert lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res)) == vm.TENZZA_EXPR_OK
        assert h_res.inserted_rows_out == 0 and h_res.unique_keys_out == 0
        assert np.all(gpu.download(d_bloom, 32, np.uint32) == 0)

        # 2. Filtered + computed key expression (k * 2 + 1) + duplicates + NULLs + caller HT + Bloom
        n = 128
        raw_k = np.array([(i % 20) - 5 for i in range(n)], dtype=np.int32)
        k_valid = np.array([i % 7 != 0 for i in range(n)], dtype=np.bool_)
        filt_col = np.array([i % 3 for i in range(n)], dtype=np.int32)
        in_views = (vm.TenzzaColumnView * 2)(
            vm._upload_fixed_col(gpu, raw_k, vm.TENZZA_DTYPE_I32, k_valid),
            vm._upload_fixed_col(gpu, filt_col, vm.TENZZA_DTYPE_I32, None),
        )
        prog_f = _make_cmp_const_program(1, vm.TENZZA_DTYPE_I32, vm.TENZZA_EOP_GREATER_THAN, 0)
        prog_k = _make_linear_expr_program(0, vm.TENZZA_DTYPE_I32, 2, 1)
        k_progs = (ct.POINTER(vm.TenzzaExprProgramDesc) * 1)(ct.pointer(prog_k))

        cap = 256
        d_keys = gpu.alloc(cap * 8)
        d_vals = gpu.alloc(cap * 4)
        d_next = gpu.alloc(n * 4)
        h_desc = TenzzaStageHashBuildDesc(
            struct_size=ct.sizeof(TenzzaStageHashBuildDesc),
            flags=TENZZA_STAGE_HASH_BUILD_FLAG_BUILD_BLOOM,
            row_count=n,
            num_input_cols=2,
            num_key_cols=1,
            input_cols=in_views,
            filter_expr_or_null=ct.pointer(prog_f),
            key_col_indices=kidx1,
            key_exprs_or_null=k_progs,
            ht_capacity=cap,
            d_ht_keys_buf=d_keys,
            d_ht_vals_buf=d_vals,
            d_ht_next_buf=d_next,
            d_bloom_bits_out=d_bloom,
            bloom_num_bits=1024,
            device_id=_DEV_ID,
        )
        assert lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res)) == vm.TENZZA_EXPR_OK

        active_keys = [int(raw_k[i]) * 2 + 1 for i in range(n) if filt_col[i] > 0 and k_valid[i]]
        assert h_res.inserted_rows_out == len(active_keys)
        assert h_res.unique_keys_out == len(set(active_keys))
        assert h_res.max_chain_out >= 1
        bloom_words = gpu.download(d_bloom, 32, np.uint32)
        assert int(np.count_nonzero(bloom_words)) > 0

        # Verify DEDUP_KEYS counts inserted_rows == unique_keys
        h_desc.flags = TENZZA_STAGE_HASH_BUILD_FLAG_DEDUP_KEYS
        h_desc.d_ht_keys_buf = None
        h_desc.d_ht_vals_buf = None
        h_desc.d_ht_next_buf = None
        h_desc.d_bloom_bits_out = None
        h_desc.bloom_num_bits = 0
        h_desc.ht_capacity = 0
        assert lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res)) == vm.TENZZA_EXPR_OK
        assert h_res.inserted_rows_out == len(set(active_keys))
        assert h_res.unique_keys_out == len(set(active_keys))

        # 3. Capacity overflow -> TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE (-5)
        h_desc.ht_capacity = 4
        rc_ovf = lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res))
        assert rc_ovf == vm.TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE
        assert h_res.status == vm.TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE
    finally:
        gpu.free_all()

    live, pinned = _arb_live_and_pinned(lib)
    assert live == 0 and pinned == 0


def test_c_abi_multi_sink_rollup_cube_grouping_sets() -> None:
    """Direct C ABI MultiSink: empty input, CUBE 4-sink, shared filter+expr, and BUFFER_TOO_SMALL retry."""
    lib = _load_engine()
    gpu = EngineGpuMemory(lib, _DEV_ID)
    try:
        # Prepare 256 rows with NULL keys, negative values, and shared expr (col 3 = v * 2 + 3)
        n = 256
        a_col = np.array([(i % 5) - 2 for i in range(n)], dtype=np.int32)
        a_val = np.array([i % 13 != 0 for i in range(n)], dtype=np.bool_)
        b_col = np.array([(i % 4) - 1 for i in range(n)], dtype=np.int32)
        b_val = np.array([i % 17 != 0 for i in range(n)], dtype=np.bool_)
        v_col = np.array([((i * 19) % 200) - 90 for i in range(n)], dtype=np.int64)
        v_val = np.array([i % 11 != 0 for i in range(n)], dtype=np.bool_)

        in_views = (vm.TenzzaColumnView * 3)(
            vm._upload_fixed_col(gpu, a_col, vm.TENZZA_DTYPE_I32, a_val),
            vm._upload_fixed_col(gpu, b_col, vm.TENZZA_DTYPE_I32, b_val),
            vm._upload_fixed_col(gpu, v_col, vm.TENZZA_DTYPE_I64, v_val),
        )
        # Shared expr appends column index 3 = v * 2 + 3; shared filter keeps v >= -40
        prog_shared = _make_linear_expr_program(2, vm.TENZZA_DTYPE_I64, 2, 3)
        shared_arr = (ct.POINTER(vm.TenzzaExprProgramDesc) * 1)(ct.pointer(prog_shared))
        prog_filt = _make_cmp_const_program(2, vm.TENZZA_DTYPE_I64, vm.TENZZA_EOP_GREATER_THAN_OR_EQUAL, -40)

        # 4 CUBE sinks: (a, b), (a), (b), ()
        sink_key_cols = [(0, 1), (0,), (1,), ()]
        agg_specs = (_TenzzaAggSpec * 4)(
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=3),
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=2),
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=2),
        )

        def _run_multi(row_cnt: int, cap_for_grouped: int, use_shared: bool) -> tuple[int, list[int], list[list[tuple[Any, ...]]]]:
            plans = (_TenzzaAggPlanDesc * 4)()
            results = (_TenzzaAggResultDesc * 4)()
            items = (TenzzaStageMultiSinkItem * 4)()
            key_spec_arrays = []
            out_key_arrays = []
            out_agg_arrays = []
            for si, kcols in enumerate(sink_key_cols):
                cap = 1 if not kcols else cap_for_grouped
                ks = (_TenzzaAggKeySpec * max(1, len(kcols)))()
                for ki, ci in enumerate(kcols):
                    ks[ki].col_idx = ci
                key_spec_arrays.append(ks)
                plans[si].num_keys = len(kcols)
                plans[si].num_aggs = 4
                plans[si].keys = ks if kcols else None
                plans[si].aggs = agg_specs

                ok = (vm.TenzzaColumnView * max(1, len(kcols)))()
                for ki in range(len(kcols)):
                    ok[ki] = _alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, cap, 4)
                out_key_arrays.append(ok)
                oa = (vm.TenzzaColumnView * 4)(
                    _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, cap, 8),
                    _alloc_out_view(gpu, vm.TENZZA_DTYPE_I128, cap, 16),
                    _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, cap, 8),
                    _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, cap, 8),
                )
                out_agg_arrays.append(oa)

                results[si].capacity_groups = cap
                results[si].out_key_cols = ok if kcols else None
                results[si].out_agg_cols = oa

                km = 0
                for ci in kcols:
                    km |= 1 << ci
                items[si].struct_size = ct.sizeof(TenzzaStageMultiSinkItem)
                items[si].grouping_key_bitmask = km
                items[si].sink_plan_desc = ct.addressof(plans[si])
                items[si].sink_plan_bytes = ct.sizeof(_TenzzaAggPlanDesc)
                items[si].sink_out_buf = ct.addressof(results[si])
                items[si].sink_out_cap_bytes = ct.sizeof(_TenzzaAggResultDesc)

            ps_groups = (ct.c_uint64 * 4)()
            m_desc = TenzzaStageMultiSinkDesc(
                struct_size=ct.sizeof(TenzzaStageMultiSinkDesc),
                flags=TENZZA_STAGE_MULTI_SINK_FLAG_CUBE,
                row_count=row_cnt,
                num_input_cols=3,
                num_sinks=4,
                input_cols=in_views,
                filter_expr_or_null=ct.pointer(prog_filt) if use_shared else None,
                shared_exprs_or_null=shared_arr if use_shared else None,
                num_shared_exprs=1 if use_shared else 0,
                sinks=items,
                device_id=_DEV_ID,
            )
            m_res = TenzzaStageMultiSinkResult(per_sink_groups_out_or_null=ps_groups)
            rc = lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res))
            sink_rows: list[list[tuple[Any, ...]]] = []
            if rc == vm.TENZZA_EXPR_OK:
                assert m_res.completed_sinks == 4
                assert m_res.total_groups_out == sum(int(ps_groups[i]) for i in range(4))
                if row_cnt > 0:
                    assert (m_res.flags_out & 1) == 1, f"Expected StageIR MultiSink fast path, got flags_out={m_res.flags_out}"
                for si, kcols in enumerate(sink_key_cols):
                    ng = int(results[si].out_num_groups)
                    assert ng == int(ps_groups[si])
                    k_lists = [_download_nullable_i32(gpu, out_key_arrays[si][ki]) for ki in range(len(kcols))]
                    c_list = _download_nullable_i64(gpu, out_agg_arrays[si][0])
                    s_list = _download_nullable_i128(gpu, out_agg_arrays[si][1])
                    mn_list = _download_nullable_i64(gpu, out_agg_arrays[si][2])
                    mx_list = _download_nullable_i64(gpu, out_agg_arrays[si][3])
                    rows = [
                        tuple([k_lists[ki][r] for ki in range(len(kcols))] + [c_list[r], s_list[r], mn_list[r], mx_list[r]])
                        for r in range(ng)
                    ]
                    sink_rows.append(sorted(rows, key=_norm_sort_key))
            return rc, [int(results[i].out_num_groups) for i in range(4)], sink_rows

        # 1. Empty input (row_count == 0): grouped sinks emit 0, ungrouped sink emits 1 (COUNT=0, SUM/MIN/MAX=NULL)
        rc0, gs0, rows0 = _run_multi(0, 8, True)
        assert rc0 == vm.TENZZA_EXPR_OK
        assert gs0 == [0, 0, 0, 1]
        assert rows0[3] == [(0, None, None, None)]

        # 2. Intentionally tiny capacity -> BUFFER_TOO_SMALL reporting required group counts
        rc_small, gs_req, _ = _run_multi(n, 2, True)
        assert rc_small == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL
        assert gs_req[0] > 2

        # 3. Retry with sufficient capacity -> exact parity vs DuckDB 1.3.0!
        rc_ok, gs_ok, got_sinks = _run_multi(n, max(64, max(gs_req)), True)
        assert rc_ok == vm.TENZZA_EXPR_OK

        # Verify against DuckDB 1.3.0 in-memory oracle
        ora = duckdb.connect(":memory:", config={"threads": "2"})
        try:
            ora.execute("CREATE TABLE t (a INTEGER, b INTEGER, v BIGINT)")
            ora.executemany(
                "INSERT INTO t VALUES (?, ?, ?)",
                [
                    (
                        int(a_col[i]) if a_val[i] else None,
                        int(b_col[i]) if b_val[i] else None,
                        int(v_col[i]) if v_val[i] else None,
                    )
                    for i in range(n)
                ],
            )
            sqls = [
                "SELECT a, b, COUNT(*), SUM(v * 2 + 3), MIN(v), MAX(v) FROM t WHERE v >= -40 GROUP BY a, b",
                "SELECT a, COUNT(*), SUM(v * 2 + 3), MIN(v), MAX(v) FROM t WHERE v >= -40 GROUP BY a",
                "SELECT b, COUNT(*), SUM(v * 2 + 3), MIN(v), MAX(v) FROM t WHERE v >= -40 GROUP BY b",
                "SELECT COUNT(*), SUM(v * 2 + 3), MIN(v), MAX(v) FROM t WHERE v >= -40",
            ]
            for si, sql in enumerate(sqls):
                exp = sorted(ora.execute(sql).fetchall(), key=_norm_sort_key)
                _assert_rows_eq(got_sinks[si], exp, f"c_abi_multi_sink[{si}]")
        finally:
            ora.close()
    finally:
        gpu.free_all()

    live, pinned = _arb_live_and_pinned(lib)
    assert live == 0 and pinned == 0


def test_c_abi_multi_sink_r2_p0_regressions() -> None:
    """R2 P0 regressions: duplicate key cols in a sub-sink fallback cleanly & invalid out_cols fail closed."""
    lib = _load_engine()
    gpu = EngineGpuMemory(lib, _DEV_ID)
    try:
        n = 64
        a_col = np.array([(i % 7) - 3 for i in range(n)], dtype=np.int32)
        a_val = np.array([i % 11 != 0 for i in range(n)], dtype=np.bool_)
        v_col = np.array([((i * 13) % 100) - 40 for i in range(n)], dtype=np.int64)
        in_views = (vm.TenzzaColumnView * 2)(
            vm._upload_fixed_col(gpu, a_col, vm.TENZZA_DTYPE_I32, a_val),
            vm._upload_fixed_col(gpu, v_col, vm.TENZZA_DTYPE_I64, None),
        )
        aggs = (_TenzzaAggSpec * 2)(
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
        )

        # P0-1: Duplicate key columns [0, 0] in sink 0 alongside ungrouped sink 1 -> clean fallback + exact parity
        dup_ks = (_TenzzaAggKeySpec * 2)(_TenzzaAggKeySpec(col_idx=0), _TenzzaAggKeySpec(col_idx=0))
        plans = (_TenzzaAggPlanDesc * 2)(
            _TenzzaAggPlanDesc(num_keys=2, num_aggs=2, keys=dup_ks, aggs=aggs),
            _TenzzaAggPlanDesc(num_keys=0, num_aggs=2, keys=None, aggs=aggs),
        )
        ok0 = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, 32, 4),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, 32, 4),
        )
        oa0 = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, 32, 8),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I128, 32, 16),
        )
        oa1 = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, 1, 8),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I128, 1, 16),
        )
        sres = (_TenzzaAggResultDesc * 2)(
            _TenzzaAggResultDesc(capacity_groups=32, out_key_cols=ok0, out_agg_cols=oa0),
            _TenzzaAggResultDesc(capacity_groups=1, out_key_cols=None, out_agg_cols=oa1),
        )
        items = (TenzzaStageMultiSinkItem * 2)(
            TenzzaStageMultiSinkItem(
                struct_size=ct.sizeof(TenzzaStageMultiSinkItem),
                grouping_key_bitmask=1,
                sink_plan_desc=ct.addressof(plans[0]),
                sink_plan_bytes=ct.sizeof(_TenzzaAggPlanDesc),
                sink_out_buf=ct.addressof(sres[0]),
                sink_out_cap_bytes=ct.sizeof(_TenzzaAggResultDesc),
            ),
            TenzzaStageMultiSinkItem(
                struct_size=ct.sizeof(TenzzaStageMultiSinkItem),
                grouping_key_bitmask=0,
                sink_plan_desc=ct.addressof(plans[1]),
                sink_plan_bytes=ct.sizeof(_TenzzaAggPlanDesc),
                sink_out_buf=ct.addressof(sres[1]),
                sink_out_cap_bytes=ct.sizeof(_TenzzaAggResultDesc),
            ),
        )
        ps_groups = (ct.c_uint64 * 2)()
        m_desc = TenzzaStageMultiSinkDesc(
            struct_size=ct.sizeof(TenzzaStageMultiSinkDesc),
            flags=TENZZA_STAGE_MULTI_SINK_FLAG_ROLLUP,
            row_count=n,
            num_input_cols=2,
            num_sinks=2,
            input_cols=in_views,
            sinks=items,
            device_id=_DEV_ID,
        )
        m_res = TenzzaStageMultiSinkResult(per_sink_groups_out_or_null=ps_groups)
        assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_OK
        assert m_res.completed_sinks == 2
        got_dup = sorted(
            zip(
                _download_nullable_i32(gpu, ok0[0]),
                _download_nullable_i32(gpu, ok0[1]),
                _download_nullable_i64(gpu, oa0[0]),
                _download_nullable_i128(gpu, oa0[1]),
            ),
            key=_norm_sort_key,
        )
        by_a: dict[int | None, list[int]] = {}
        for i in range(n):
            k = int(a_col[i]) if a_val[i] else None
            by_a.setdefault(k, []).append(int(v_col[i]))
        exp_dup = sorted([(k, k, len(vs), sum(vs)) for k, vs in by_a.items()], key=_norm_sort_key)
        _assert_rows_eq(got_dup, exp_dup, "multi_sink_dup_key_cols")
        assert _download_nullable_i64(gpu, oa1[0]) == [n]
        assert _download_nullable_i128(gpu, oa1[1]) == [int(np.sum(v_col))]

        # P0-2: Invalid out_agg_cols / out_key_cols (NULL d_data or non-FLAT storage_kind) -> INVALID_ARG fail-closed
        saved_agg_ptr = oa0[0].d_data
        oa0[0].d_data = None
        assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
        assert m_res.status == vm.TENZZA_EXPR_ERR_INVALID_ARG
        oa0[0].d_data = saved_agg_ptr

        oa0[0].storage_kind = TENZZA_STORAGE_FIXED_DICT_TRANSIENT
        assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
        assert m_res.status == vm.TENZZA_EXPR_ERR_INVALID_ARG
        oa0[0].storage_kind = vm.TENZZA_STORAGE_FLAT

        saved_key_ptr = ok0[1].d_data
        ok0[1].d_data = None
        assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
        assert m_res.status == vm.TENZZA_EXPR_ERR_INVALID_ARG
        ok0[1].d_data = saved_key_ptr

        ok0[1].storage_kind = TENZZA_STORAGE_TRANSIENT_RLE
        assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_ERR_INVALID_ARG
        assert m_res.status == vm.TENZZA_EXPR_ERR_INVALID_ARG
        ok0[1].storage_kind = vm.TENZZA_STORAGE_FLAT
    finally:
        gpu.free_all()

    live, pinned = _arb_live_and_pinned(lib)
    assert live == 0 and pinned == 0


def test_c_abi_transient_fixed_dict_and_rle_carriers() -> None:
    """TENZZA_STORAGE_FIXED_DICT_TRANSIENT (=9) and TENZZA_STORAGE_TRANSIENT_RLE (=10, d_lens & d_offs)."""
    lib = _load_engine()
    gpu = EngineGpuMemory(lib, _DEV_ID)
    try:
        # Build logical 60-row table encoded via transient carriers:
        # col 0: FIXED_DICT_TRANSIENT I32 (dict with a NULL entry + row-level NULL bitmask)
        # col 1: TRANSIENT_RLE (d_lens) I64 (runs with negative values + NULL run)
        # col 2: TRANSIENT_RLE (d_offs) F64 (exclusive run end offsets + row-level NULL bitmask)
        dict_vals = np.array([-30, 10, 0, 45, 70], dtype=np.int32)
        dict_valid = np.array([True, True, False, True, True], dtype=np.bool_)
        codes = np.array([i % 5 for i in range(60)], dtype=np.uint32)
        row_valid0 = np.array([i % 13 != 0 for i in range(60)], dtype=np.bool_)
        exp_c0 = [int(dict_vals[codes[i]]) if (dict_valid[codes[i]] and row_valid0[i]) else None for i in range(60)]

        rle_vals1 = np.array([-100, 25, 0, 80, -15, 200], dtype=np.int64)
        rle_dval1 = np.array([True, True, False, True, True, True], dtype=np.bool_)
        rle_lens1 = np.array([10, 12, 8, 10, 10, 10], dtype=np.uint32)
        exp_c1: list[int | None] = []
        for val, ok, ln in zip(rle_vals1, rle_dval1, rle_lens1):
            exp_c1.extend([int(val) if ok else None] * int(ln))

        rle_vals2 = np.array([-2.5, 1.25, 9.5, 0.0], dtype=np.float64)
        rle_offs2 = np.array([15, 30, 45, 60], dtype=np.uint32)
        row_valid2 = np.array([i % 11 != 0 for i in range(60)], dtype=np.bool_)
        exp_c2: list[float | None] = []
        prev_o = 0
        for val, end_o in zip(rle_vals2, rle_offs2):
            for idx in range(prev_o, int(end_o)):
                exp_c2.append(float(val) if row_valid2[idx] else None)
            prev_o = int(end_o)

        v0 = vm.TenzzaColumnView()
        v0.d_data = gpu.upload(dict_vals)
        v0.d_dict_codes = gpu.upload(codes)
        v0.d_dict_valid_bits = gpu.upload(vm._pack_valid_bits(dict_valid))
        v0.d_valid_bits = gpu.upload(vm._pack_valid_bits(row_valid0))
        v0.dict_cardinality = len(dict_vals)
        v0.row_count = 60
        v0.dtype = vm.TENZZA_DTYPE_I32
        v0.storage_kind = TENZZA_STORAGE_FIXED_DICT_TRANSIENT
        v0.has_nulls = 1

        v1 = vm.TenzzaColumnView()
        v1.d_data = gpu.upload(rle_vals1)
        v1.d_lens = gpu.upload(rle_lens1)
        v1.d_dict_valid_bits = gpu.upload(vm._pack_valid_bits(rle_dval1))
        v1.dict_cardinality = len(rle_vals1)
        v1.row_count = 60
        v1.dtype = vm.TENZZA_DTYPE_I64
        v1.storage_kind = TENZZA_STORAGE_TRANSIENT_RLE
        v1.has_nulls = 1

        v2 = vm.TenzzaColumnView()
        v2.d_data = gpu.upload(rle_vals2)
        v2.d_offs = gpu.upload(rle_offs2)
        v2.d_valid_bits = gpu.upload(vm._pack_valid_bits(row_valid2))
        v2.dict_cardinality = len(rle_vals2)
        v2.row_count = 60
        v2.dtype = vm.TENZZA_DTYPE_F64
        v2.storage_kind = TENZZA_STORAGE_TRANSIENT_RLE
        v2.has_nulls = 1

        in_views = (vm.TenzzaColumnView * 3)(v0, v1, v2)

        # A. Materialize & Top-K via PostAggTopk (HAVING col1 >= -20 ORDER BY col1 DESC, col0 ASC LIMIT 12)
        prog_h = _make_cmp_const_program(1, vm.TENZZA_DTYPE_I64, vm.TENZZA_EOP_GREATER_THAN_OR_EQUAL, -20)
        kidx = (ct.c_uint32 * 2)(1, 0)
        kflags = (ct.c_uint32 * 2)(
            TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST,
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST,
        )
        out_cols = (vm.TenzzaColumnView * 3)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, 12, 4),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, 12, 8),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_F64, 12, 8),
        )
        p_desc = TenzzaStagePostAggTopkDesc(
            struct_size=ct.sizeof(TenzzaStagePostAggTopkDesc),
            flags=TENZZA_STAGE_POST_AGG_FLAG_HAS_LIMIT | TENZZA_STAGE_POST_AGG_FLAG_STABLE_TIEBREAK,
            input_group_count=60,
            num_input_cols=3,
            num_order_keys=2,
            input_cols=in_views,
            having_expr_or_null=ct.pointer(prog_h),
            order_key_col_indices=kidx,
            order_key_flags=kflags,
            limit_k=12,
            offset_m=0,
            device_id=_DEV_ID,
            num_out_cols=3,
            out_cols=out_cols,
        )
        p_res = TenzzaStagePostAggTopkResult()
        assert lib.tenzza_stage_exec_post_agg_topk(ct.byref(p_desc), ct.byref(p_res)) == vm.TENZZA_EXPR_OK

        surv = [(i, exp_c0[i], exp_c1[i], exp_c2[i]) for i in range(60) if exp_c1[i] is not None and exp_c1[i] >= -20]
        surv.sort(
            key=lambda r: (
                (1, 0) if r[2] is None else (0, -r[2]),
                (0, 0) if r[1] is None else (1, r[1]),
                r[0],
            )
        )
        exp12 = surv[:12]
        assert p_res.out_row_count == 12
        assert _download_nullable_i32(gpu, out_cols[0]) == [r[1] for r in exp12]
        assert _download_nullable_i64(gpu, out_cols[1]) == [r[2] for r in exp12]
        _assert_rows_eq(
            [(v,) for v in _download_nullable_f64(gpu, out_cols[2])],
            [(r[3],) for r in exp12],
            "transient_rle_offs_f64",
        )

        # B. HashBuild directly over FIXED_DICT_TRANSIENT + TRANSIENT_RLE composite keys
        hb_kidx = (ct.c_uint32 * 2)(0, 1)
        h_desc = TenzzaStageHashBuildDesc(
            struct_size=ct.sizeof(TenzzaStageHashBuildDesc),
            flags=TENZZA_STAGE_HASH_BUILD_FLAG_DEDUP_KEYS,
            row_count=60,
            num_input_cols=3,
            num_key_cols=2,
            input_cols=in_views,
            key_col_indices=hb_kidx,
            device_id=_DEV_ID,
        )
        h_res = TenzzaStageHashBuildResult()
        assert lib.tenzza_stage_exec_hash_build(ct.byref(h_desc), ct.byref(h_res)) == vm.TENZZA_EXPR_OK
        exp_pairs = {(exp_c0[i], exp_c1[i]) for i in range(60) if exp_c0[i] is not None and exp_c1[i] is not None}
        assert h_res.unique_keys_out == len(exp_pairs)

        # C. MultiSink directly over FIXED_DICT_TRANSIENT key & TRANSIENT_RLE value
        ks0 = (_TenzzaAggKeySpec * 1)(_TenzzaAggKeySpec(col_idx=0))
        aggs = (_TenzzaAggSpec * 2)(
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
            _TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
        )
        plans = (_TenzzaAggPlanDesc * 2)(
            _TenzzaAggPlanDesc(num_keys=1, num_aggs=2, keys=ks0, aggs=aggs),
            _TenzzaAggPlanDesc(num_keys=0, num_aggs=2, keys=None, aggs=aggs),
        )
        ok0 = (vm.TenzzaColumnView * 1)(_alloc_out_view(gpu, vm.TENZZA_DTYPE_I32, 16, 4))
        oa0 = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, 16, 8),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I128, 16, 16),
        )
        oa1 = (vm.TenzzaColumnView * 2)(
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I64, 1, 8),
            _alloc_out_view(gpu, vm.TENZZA_DTYPE_I128, 1, 16),
        )
        sres = (_TenzzaAggResultDesc * 2)(
            _TenzzaAggResultDesc(capacity_groups=16, out_key_cols=ok0, out_agg_cols=oa0),
            _TenzzaAggResultDesc(capacity_groups=1, out_key_cols=None, out_agg_cols=oa1),
        )
        sitems = (TenzzaStageMultiSinkItem * 2)(
            TenzzaStageMultiSinkItem(
                struct_size=ct.sizeof(TenzzaStageMultiSinkItem),
                grouping_key_bitmask=1,
                sink_plan_desc=ct.addressof(plans[0]),
                sink_plan_bytes=ct.sizeof(_TenzzaAggPlanDesc),
                sink_out_buf=ct.addressof(sres[0]),
                sink_out_cap_bytes=ct.sizeof(_TenzzaAggResultDesc),
            ),
            TenzzaStageMultiSinkItem(
                struct_size=ct.sizeof(TenzzaStageMultiSinkItem),
                grouping_key_bitmask=0,
                sink_plan_desc=ct.addressof(plans[1]),
                sink_plan_bytes=ct.sizeof(_TenzzaAggPlanDesc),
                sink_out_buf=ct.addressof(sres[1]),
                sink_out_cap_bytes=ct.sizeof(_TenzzaAggResultDesc),
            ),
        )
        m_desc = TenzzaStageMultiSinkDesc(
            struct_size=ct.sizeof(TenzzaStageMultiSinkDesc),
            flags=TENZZA_STAGE_MULTI_SINK_FLAG_ROLLUP,
            row_count=60,
            num_input_cols=3,
            num_sinks=2,
            input_cols=in_views,
            sinks=sitems,
            device_id=_DEV_ID,
        )
        m_res = TenzzaStageMultiSinkResult()
        assert lib.tenzza_stage_exec_multi_sink(ct.byref(m_desc), ct.byref(m_res)) == vm.TENZZA_EXPR_OK
        got_g0 = sorted(
            zip(_download_nullable_i32(gpu, ok0[0]), _download_nullable_i64(gpu, oa0[0]), _download_nullable_i128(gpu, oa0[1])),
            key=_norm_sort_key,
        )
        exp_by_k: dict[int | None, list[int | None]] = {}
        for k, v in zip(exp_c0, exp_c1):
            exp_by_k.setdefault(k, []).append(v)
        exp_g0 = sorted(
            [
                (k, len(vs), sum(x for x in vs if x is not None) if any(x is not None for x in vs) else None)
                for k, vs in exp_by_k.items()
            ],
            key=_norm_sort_key,
        )
        _assert_rows_eq(got_g0, exp_g0, "transient_carrier_multisink_grouped")
        assert _download_nullable_i64(gpu, oa1[0]) == [60]
        assert _download_nullable_i128(gpu, oa1[1]) == [sum(x for x in exp_c1 if x is not None)]
    finally:
        gpu.free_all()

    live, pinned = _arb_live_and_pinned(lib)
    assert live == 0 and pinned == 0


# ============================================================================
# Part 2: End-to-End SQL Parity Tests vs DuckDB 1.3.0 (DS=0 & DS=1)
# ============================================================================


@pytest.fixture(scope="module")
def sql_fusion_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("p4_5_additive_sql")
    db_path = base / "p4_5_main.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE sales AS SELECT
                i::BIGINT AS id,
                CASE WHEN i % 29 = 0 THEN NULL ELSE ((i % 9) - 4)::INTEGER END AS a,
                CASE WHEN i % 31 = 0 THEN NULL ELSE ((i % 7) - 3)::INTEGER END AS b,
                CASE WHEN i % 37 = 0 THEN NULL ELSE ((i % 5) - 2)::INTEGER END AS c,
                CASE WHEN i % 23 = 0 THEN NULL ELSE 'grp_' || LPAD((i % 24)::VARCHAR, 2, '0') END AS s_key,
                (i % 64)::INTEGER AS k,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (((i * 13) % 500) - 220)::BIGINT END AS v,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (((i * 7) % 200) - 80) * 0.25 END AS fval
            FROM range(8192) t(i);

            CREATE TABLE sales_empty AS SELECT * FROM sales WHERE 1 = 0;

            CREATE TABLE dim_filt AS SELECT
                i::INTEGER AS k,
                (i % 4)::INTEGER AS flag,
                ((i * 3) % 17)::INTEGER AS grp,
                (i * 11 - 100)::BIGINT AS w
            FROM range(128) t(i);

            CREATE TABLE dim_dup AS SELECT
                CASE WHEN i % 15 = 0 THEN NULL ELSE (i % 48)::INTEGER END AS k,
                (i % 3)::INTEGER AS flag,
                (i * 5 + 1)::BIGINT AS w
            FROM range(192) t(i);

            CREATE TABLE dim_empty (k INTEGER, flag INTEGER, grp INTEGER, w BIGINT);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _run_sql_parity(
    db_path: Path,
    queries: list[tuple[str, str, bool]],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TENZZA_JIT_SYNC_COMPILE", "1")
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
    finally:
        oracle.close()

    lib = _load_engine()
    con = tenzza.connect(
        str(db_path), mode="gpu", device=_GPU_DEVICE, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        ev0 = int(tenzza.storage_stats(con).get("eviction_count", 0))
        for name, sql, ordered in queries:
            got = con.execute(sql).fetchall()
            st = tenzza.status(con)
            assert st.get("selected_engine") == "tenzza", f"[DS={int(disable_spec)}] {name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
            ev1 = int(tenzza.storage_stats(con).get("eviction_count", 0))
            assert ev1 == ev0, f"[DS={int(disable_spec)}] {name}: eviction {ev0} -> {ev1}"
            if disable_spec:
                _assert_ds1_clean(st, f"[DS=1] {name}")
            act = got if ordered else sorted(got, key=_norm_sort_key)
            exp = expected[name] if ordered else sorted(expected[name], key=_norm_sort_key)
            _assert_rows_eq(act, exp, f"[DS={int(disable_spec)}] {name}")
    finally:
        con.close()

    live, pinned = _arb_live_and_pinned(lib)
    assert live == 0, f"[DS={int(disable_spec)}] query_live_bytes={live} != 0"
    assert pinned == 0, f"[DS={int(disable_spec)}] store_pinned_bytes={pinned} != 0"


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_sql_post_agg_having_topk_parity(
    sql_fusion_db: Path, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQL grouped agg + HAVING + ORDER BY ... LIMIT K OFFSET M parity in DS=0 and DS=1."""
    queries = [
        (
            "having_topk_i32_key",
            "SELECT a, COUNT(*) AS cnt, SUM(v) AS sv, AVG(fval) AS af "
            "FROM sales GROUP BY a HAVING SUM(v) > -50000 AND COUNT(*) > 100 "
            "ORDER BY sv DESC NULLS LAST, a ASC NULLS FIRST LIMIT 5 OFFSET 2",
            True,
        ),
        (
            "having_topk_multi_key",
            "SELECT a, b, COUNT(*) AS cnt, SUM(v) AS sv "
            "FROM sales GROUP BY a, b HAVING COUNT(*) >= 80 "
            "ORDER BY sv ASC NULLS LAST, a DESC NULLS LAST, b ASC NULLS FIRST LIMIT 12 OFFSET 3",
            True,
        ),
        (
            "having_topk_varchar_key",
            "SELECT s_key, COUNT(*) AS cnt, SUM(v) AS sv "
            "FROM sales GROUP BY s_key HAVING COUNT(*) > 50 "
            "ORDER BY sv DESC NULLS LAST, s_key ASC NULLS LAST LIMIT 8 OFFSET 1",
            True,
        ),
        (
            "having_zero_surviving",
            "SELECT a, SUM(v) AS sv FROM sales GROUP BY a HAVING SUM(v) > 999999999 "
            "ORDER BY sv DESC LIMIT 5",
            True,
        ),
        (
            "having_offset_past_end",
            "SELECT a, COUNT(*) AS cnt FROM sales GROUP BY a HAVING COUNT(*) > 10 "
            "ORDER BY cnt DESC, a ASC LIMIT 5 OFFSET 999",
            True,
        ),
        (
            "having_limit_zero",
            "SELECT a, SUM(v) AS sv FROM sales GROUP BY a HAVING COUNT(*) > 10 "
            "ORDER BY sv DESC LIMIT 0",
            True,
        ),
    ]
    _run_sql_parity(sql_fusion_db, queries, disable_spec, monkeypatch)


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_sql_hash_build_filtered_expr_key_join_parity(
    sql_fusion_db: Path, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQL filtered / expression-key JOIN build parity in DS=0 and DS=1."""
    queries = [
        (
            "join_filtered_build_inner",
            "SELECT d.grp, COUNT(*), SUM(s.v + d.w) "
            "FROM sales s JOIN (SELECT k, grp, w FROM dim_filt WHERE flag > 0) d ON s.k = d.k "
            "GROUP BY d.grp",
            False,
        ),
        (
            "join_expr_key_build_inner",
            "SELECT d.grp, COUNT(*), SUM(s.v + d.w) "
            "FROM sales s JOIN dim_filt d ON s.k = d.k + 1 "
            "GROUP BY d.grp",
            False,
        ),
        (
            "join_filtered_expr_key_dup_null",
            "SELECT s.a, COUNT(*), SUM(s.v + d.w) "
            "FROM sales s JOIN (SELECT k, w FROM dim_dup WHERE flag >= 1) d ON s.k = d.k * 2 "
            "GROUP BY s.a",
            False,
        ),
        (
            "join_filtered_left_empty_build",
            "SELECT s.a, COUNT(*), SUM(COALESCE(d.w, 0)) "
            "FROM sales s LEFT JOIN dim_empty d ON s.k = d.k + 1 "
            "GROUP BY s.a",
            False,
        ),
        (
            "join_filtered_semi",
            "SELECT s.a, COUNT(*), SUM(s.v) "
            "FROM sales s WHERE EXISTS (SELECT 1 FROM dim_dup d WHERE d.flag > 0 AND d.k = s.k) "
            "GROUP BY s.a",
            False,
        ),
    ]
    _run_sql_parity(sql_fusion_db, queries, disable_spec, monkeypatch)


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_sql_multi_sink_rollup_cube_grouping_sets_parity(
    sql_fusion_db: Path, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQL ROLLUP / CUBE / GROUPING SETS (+ GROUPING(), NULL keys, empty table, HAVING+TopK)."""
    queries = [
        (
            "rollup_3key_full",
            "SELECT a, b, c, GROUPING(a, b, c) AS gid, COUNT(*), COUNT(v), SUM(v), AVG(fval), MIN(v), MAX(v) "
            "FROM sales GROUP BY ROLLUP(a, b, c)",
            False,
        ),
        (
            "cube_2key_grouping",
            "SELECT a, b, GROUPING(a) AS ga, GROUPING(b) AS gb, COUNT(*), SUM(v), AVG(v), MIN(v), MAX(v) "
            "FROM sales GROUP BY CUBE(a, b)",
            False,
        ),
        (
            "grouping_sets_nested",
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(*), SUM(v) "
            "FROM sales GROUP BY GROUPING SETS ((a, b), (a), ())",
            False,
        ),
        (
            "grouping_sets_disjoint",
            "SELECT a, b, GROUPING(a) AS ga, GROUPING(b) AS gb, COUNT(*), SUM(v) "
            "FROM sales GROUP BY GROUPING SETS ((a), (b), ())",
            False,
        ),
        (
            "rollup_filtered_having_topk",
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(*) AS cnt, SUM(v) AS sv "
            "FROM sales WHERE v > -100 GROUP BY ROLLUP(a, b) "
            "HAVING COUNT(*) >= 100 ORDER BY sv DESC NULLS LAST, gid ASC, a ASC NULLS FIRST, b ASC NULLS FIRST "
            "LIMIT 10 OFFSET 2",
            True,
        ),
        (
            "rollup_empty_table",
            "SELECT a, b, GROUPING(a, b) AS gid, COUNT(*), SUM(v) "
            "FROM sales_empty GROUP BY ROLLUP(a, b)",
            False,
        ),
    ]
    _run_sql_parity(sql_fusion_db, queries, disable_spec, monkeypatch)
