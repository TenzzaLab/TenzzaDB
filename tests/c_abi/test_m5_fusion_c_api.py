# SPDX-License-Identifier: Apache-2.0
"""Direct pure-ctypes C ABI tests for Milestone M5 4-Axis Fusion, Zero-Mat,
L2-Radix Bitmask Distinct, TinyAlu Top-N & ShortStrKey128.

Zero LibTorch / PyTorch imports; all GPU memory goes through ``EngineGpuMemory``.
All direct DuckDB oracle connections pass ``config={"threads": "2"}``.
Covers:
  1. All 5 new M5 C ABI exports & frozen ABI struct sizes / enums:
     - tenzza_expr_eval_tiny_alu
     - tenzza_agg_l2_radix_bitmask_eval (TenzzaBitmaskDistinctHint == 32B)
     - tenzza_join_partitioned_zeromat_eval (TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT)
     - tenzza_sort_tiny_alu_topn
     - tenzza_string_pack_short_key128
  2. tenzza_expr_eval_tiny_alu: arithmetic, Granlund-Montgomery const div/mod,
     Markstein F64 const div, nested CASE WHEN, COALESCE, AND/OR 3-valued NULLs,
     EXTRACT(YEAR/MONTH/DAY/DOW/WEEK) + DATE_TRUNC, DECIMAL64 constant div,
     d_filter_bits_or_null masking, and clean TENZZA_ERR_UNSUPPORTED on VARCHAR.
  3. tenzza_string_pack_short_key128: ASCII, multi-byte UTF-8, empty string,
     embedded '\\0' bytes, NULL sentinel (0xFF), exact lexicographical total order
     vs Python bytes sort, filter-mask short check, and all_short==0 on 16B strings.
  4. tenzza_sort_tiny_alu_topn: single-key & multi-key tie-breakers (DESC + ASC,
     NULLS FIRST / NULLS LAST, limit + offset, inline expression sort key, filter mask)
     verified against NumPy / DuckDB Oracle.
  5. tenzza_agg_l2_radix_bitmask_eval: 64-bit span (span=17 with negative min_val),
     256-bit span (span=200), multiple aggs (COUNT(*), SUM, COUNT(DISTINCT)),
     all-NULL groups, high-cardinality G=50,000 L2-radix partitioning, and
     out-of-range / invalid hint defensive TENZZA_AGG_ERR_UNSUPPORTED return.
  6. tenzza_join_partitioned_zeromat_eval: broadcast INNER + SEMI + MARK and
     partitioned (TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT) join-agg sinks
     including empty build / empty probe tables.
"""

from __future__ import annotations

import ctypes
import datetime
from pathlib import Path
import struct
import sys
from typing import Any

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tenzza._probe import find_engine_library, is_gpu_available  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen M5 Pure-C11 Constants & Enums
# ---------------------------------------------------------------------------

TENZZA_OK = 0
TENZZA_ERR_INVALID_ARG = -1
TENZZA_ERR_UNSUPPORTED = -2

TENZZA_EXPR_OK = 0
TENZZA_EXPR_ERR_UNSUPPORTED = -2

TENZZA_AGG_OK = 0
TENZZA_AGG_ERR_UNSUPPORTED = -2
TENZZA_AGG_ERR_BUFFER_TOO_SMALL = -7

TENZZA_JOIN_OK = 0
TENZZA_JOIN_ERR_UNSUPPORTED = -2
TENZZA_JOIN_ERR_BUFFER_TOO_SMALL = -7

TENZZA_SORT_OK = 0
TENZZA_SORT_ERR_UNSUPPORTED = -2

TENZZA_DTYPE_I8 = 0
TENZZA_DTYPE_I16 = 1
TENZZA_DTYPE_I32 = 2
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_U8 = 4
TENZZA_DTYPE_U16 = 5
TENZZA_DTYPE_U32 = 6
TENZZA_DTYPE_U64 = 7
TENZZA_DTYPE_F32 = 8
TENZZA_DTYPE_F64 = 9
TENZZA_DTYPE_BOOL = 10
TENZZA_DTYPE_VARCHAR = 11
TENZZA_DTYPE_I128 = 12

TENZZA_STORAGE_FLAT = 0

TENZZA_ORDER_ASC = 0
TENZZA_ORDER_DESC = 1
TENZZA_ORDER_NULLS_FIRST = 0
TENZZA_ORDER_NULLS_LAST = 2

TENZZA_EXPR_MAX_PROGRAM_BYTES = 2048
TENZZA_EXPR_MAX_INSTRUCTIONS = 64
TENZZA_EXPR_MAX_CONST_STRINGS = 16
TENZZA_EXPR_CONST_STRING_POOL_BYTES = 256
EXPR_UNUSED_REG = 0xFF
EXPR_FLAG_CONST_NULL = 1
EXPR_FLAG_CHECKED = 2

# Expression opcodes (tenzza_expr_api.h)
TENZZA_EOP_COLUMN = 1
TENZZA_EOP_CONSTANT = 2
TENZZA_EOP_ADD = 3
TENZZA_EOP_SUBTRACT = 4
TENZZA_EOP_MULTIPLY = 5
TENZZA_EOP_DIVIDE = 6
TENZZA_EOP_EQUAL = 7
TENZZA_EOP_NOT_EQUAL = 8
TENZZA_EOP_LESS_THAN = 9
TENZZA_EOP_LESS_THAN_OR_EQUAL = 10
TENZZA_EOP_GREATER_THAN = 11
TENZZA_EOP_GREATER_THAN_OR_EQUAL = 12
TENZZA_EOP_AND = 13
TENZZA_EOP_OR = 14
TENZZA_EOP_NOT = 15
TENZZA_EOP_CAST = 16
TENZZA_EOP_CASE_WHEN = 17
TENZZA_EOP_EXTRACT_YEAR = 18
TENZZA_EOP_DATE_TRUNC_MINUTE = 19
TENZZA_EOP_EXTRACT_MINUTE = 20
TENZZA_EOP_COALESCE = 25
TENZZA_EOP_INT_DIV = 27
TENZZA_EOP_MOD = 28
TENZZA_EOP_STRING_SLICE_LIT = 32
TENZZA_EOP_IS_NULL = 35
TENZZA_EOP_IS_NOT_NULL = 36
TENZZA_EOP_DATE_TRUNC_HOUR = 40
TENZZA_EOP_DATE_TRUNC_DAY = 41
TENZZA_EOP_EXTRACT_DAY = 48
TENZZA_EOP_EXTRACT_MONTH = 49
TENZZA_EOP_EXTRACT_DOW = 51
TENZZA_EOP_EXTRACT_WEEK = 53
TENZZA_EOP_DECIMAL_DIV = 86

# Agg enums (tenzza_agg_api.h)
TENZZA_AGG_VARIANT_AUTO = 0
TENZZA_AGG_VARIANT_A0_TREE_RLE = 1
TENZZA_AGG_VARIANT_A4_GLOBAL_HASH = 5
TENZZA_AGG_VARIANT_L2_RADIX = 10
TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT = 11

TENZZA_AGG_OP_COUNT_STAR = 0
TENZZA_AGG_OP_COUNT = 1
TENZZA_AGG_OP_SUM_I128 = 2
TENZZA_AGG_OP_SUM_F64 = 3
TENZZA_AGG_OP_MIN = 5
TENZZA_AGG_OP_MAX = 6
TENZZA_AGG_OP_COUNT_DISTINCT = 7

# Join enums & plan flags (tenzza_join_api.h)
TENZZA_JOIN_INNER = 0
TENZZA_JOIN_LEFT = 1
TENZZA_JOIN_SEMI = 4
TENZZA_JOIN_ANTI = 5
TENZZA_JOIN_MARK = 6

TENZZA_JOIN_CMP_EQ = 0
TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT = 0x08

M5_EXPORTED_SYMBOLS: tuple[str, ...] = (
    "tenzza_expr_eval_tiny_alu",
    "tenzza_agg_l2_radix_bitmask_eval",
    "tenzza_join_partitioned_zeromat_eval",
    "tenzza_sort_tiny_alu_topn",
    "tenzza_string_pack_short_key128",
)

I128_NP_DTYPE = np.dtype([("lo", "<u8"), ("hi", "<i8")])


# ---------------------------------------------------------------------------
# Frozen Pure-C11 Struct Mirrors
# ---------------------------------------------------------------------------


class TenzzaColumnView(ctypes.Structure):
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


class TenzzaTableDesc(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("row_count", ctypes.c_uint64),
        ("cols", ctypes.POINTER(TenzzaColumnView)),
    ]


class TenzzaExprInstr(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("dst_reg", ctypes.c_uint8),
        ("src0_reg", ctypes.c_uint8),
        ("src1_reg", ctypes.c_uint8),
        ("src2_reg", ctypes.c_uint8),
        ("result_type", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("aux_u8", ctypes.c_uint8),
        ("imm_i64", ctypes.c_int64),
        ("imm_u64", ctypes.c_uint64),
    ]


class TenzzaExprStringLit(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
    ]


class TenzzaExprProgramDesc(ctypes.Structure):
    _fields_ = [
        ("num_instructions", ctypes.c_uint16),
        ("output_reg", ctypes.c_uint8),
        ("output_dtype", ctypes.c_uint8),
        ("num_inputs", ctypes.c_uint8),
        ("max_live_regs", ctypes.c_uint8),
        ("num_string_lits", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("string_pool_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("string_lits", TenzzaExprStringLit * TENZZA_EXPR_MAX_CONST_STRINGS),
        ("string_pool", ctypes.c_uint8 * TENZZA_EXPR_CONST_STRING_POOL_BYTES),
        ("instructions", TenzzaExprInstr * TENZZA_EXPR_MAX_INSTRUCTIONS),
    ]


class TenzzaAggKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("is_expr", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("expr_program_or_null", ctypes.POINTER(TenzzaExprProgramDesc)),
        ("d_rle_run_lengths_or_null", ctypes.c_void_p),
        ("rle_num_runs", ctypes.c_uint64),
    ]


class TenzzaAggSpec(ctypes.Structure):
    _fields_ = [
        ("agg_op", ctypes.c_int32),
        ("value_col_idx", ctypes.c_uint32),
        ("distinct_tier_hint", ctypes.c_int32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("has_filter_mask", ctypes.c_uint8),
        ("has_expr_input", ctypes.c_uint8),
        ("val_transform", ctypes.c_uint8),
        ("d_filter_bitmask_or_null", ctypes.c_void_p),
        ("expr_input_or_null", ctypes.POINTER(TenzzaExprProgramDesc)),
    ]


class TenzzaAggPlanDesc(ctypes.Structure):
    _fields_ = [
        ("variant_hint", ctypes.c_int32),
        ("num_keys", ctypes.c_uint32),
        ("num_aggs", ctypes.c_uint32),
        ("order_by_agg_idx", ctypes.c_uint32),
        ("order_desc", ctypes.c_uint8),
        ("has_limit", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("ndv_hint", ctypes.c_uint64),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("partition_bits", ctypes.c_uint32),
        ("tile_rows", ctypes.c_uint32),
        ("keys", ctypes.POINTER(TenzzaAggKeySpec)),
        ("aggs", ctypes.POINTER(TenzzaAggSpec)),
        ("d_global_filter_bitmask_or_null", ctypes.c_void_p),
    ]


class TenzzaAggResultDesc(ctypes.Structure):
    _fields_ = [
        ("out_num_groups", ctypes.c_uint64),
        ("capacity_groups", ctypes.c_uint64),
        ("executed_variant", ctypes.c_int32),
        ("spill_triggered", ctypes.c_uint32),
        ("partitions_processed", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("peak_scratch_bytes", ctypes.c_uint64),
        ("d_rep_row_ids_out", ctypes.c_void_p),
        ("out_key_cols", ctypes.POINTER(TenzzaColumnView)),
        ("out_agg_cols", ctypes.POINTER(TenzzaColumnView)),
    ]


class TenzzaBitmaskDistinctHint(ctypes.Structure):
    _fields_ = [
        ("min_val", ctypes.c_int64),
        ("max_val", ctypes.c_int64),
        ("agg_index", ctypes.c_uint32),
        ("max_span", ctypes.c_uint16),
        ("is_signed", ctypes.c_uint8),
        ("stats_verified", ctypes.c_uint8),
        ("flags", ctypes.c_uint64),
    ]


class TenzzaJoinKeySpec(ctypes.Structure):
    _fields_ = [
        ("build_col_idx", ctypes.c_uint32),
        ("probe_col_idx", ctypes.c_uint32),
        ("is_not_distinct_from", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("cmp_op", ctypes.c_uint8),
        ("has_expr_key", ctypes.c_uint8),
        ("build_expr_or_null", ctypes.c_void_p),
        ("probe_expr_or_null", ctypes.c_void_p),
    ]


class TenzzaJoinPlanDesc(ctypes.Structure):
    _fields_ = [
        ("join_kind", ctypes.c_int32),
        ("variant_hint", ctypes.c_int32),
        ("num_keys", ctypes.c_uint32),
        ("is_not_distinct_from_mask", ctypes.c_uint32),
        ("skew_chain_threshold", ctypes.c_uint32),
        ("partition_bits", ctypes.c_uint32),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("max_output_pairs", ctypes.c_uint64),
        ("keys", ctypes.POINTER(TenzzaJoinKeySpec)),
        ("residual_expr_or_null", ctypes.c_void_p),
        ("bloom_pushdown_or_null", ctypes.c_void_p),
        ("enable_zero_mat_agg_sink", ctypes.c_uint8),
        ("plan_flags", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
        ("chained_agg_plan_or_null", ctypes.POINTER(TenzzaAggPlanDesc)),
    ]


class TenzzaSortKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("order_flags", ctypes.c_uint32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("use_exact_lex_dict", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class TenzzaSortPlanDesc(ctypes.Structure):
    _fields_ = [
        ("num_keys", ctypes.c_uint32),
        ("stable_tiebreak", ctypes.c_uint8),
        ("has_limit", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("keys", ctypes.POINTER(TenzzaSortKeySpec)),
    ]


# ---------------------------------------------------------------------------
# Fixtures & Helper Utilities
# ---------------------------------------------------------------------------


def _load_engine() -> ctypes.CDLL:
    lib_path = find_engine_library()
    if lib_path is None:
        pytest.skip("libtenzza_engine shared library not found")
    lib = ctypes.CDLL(str(lib_path))

    for sym in M5_EXPORTED_SYMBOLS:
        if not hasattr(lib, sym):
            pytest.skip(f"M5 symbol {sym} not yet built into {lib_path.name}")

    lib.tenzza_expr_eval_tiny_alu.argtypes = [
        ctypes.POINTER(TenzzaExprProgramDesc),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_expr_eval_tiny_alu.restype = ctypes.c_int32

    lib.tenzza_string_pack_short_key128.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tenzza_string_pack_short_key128.restype = ctypes.c_int32

    lib.tenzza_sort_tiny_alu_topn.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaSortPlanDesc),
        ctypes.POINTER(ctypes.POINTER(TenzzaExprProgramDesc)),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    ]
    lib.tenzza_sort_tiny_alu_topn.restype = ctypes.c_int32

    lib.tenzza_agg_l2_radix_bitmask_eval.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaAggPlanDesc),
        ctypes.POINTER(TenzzaBitmaskDistinctHint),
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaAggResultDesc),
        ctypes.c_int32,
    ]
    lib.tenzza_agg_l2_radix_bitmask_eval.restype = ctypes.c_int32

    lib.tenzza_join_partitioned_zeromat_eval.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaJoinPlanDesc),
        ctypes.POINTER(TenzzaAggPlanDesc),
        ctypes.POINTER(TenzzaAggResultDesc),
        ctypes.c_int32,
    ]
    lib.tenzza_join_partitioned_zeromat_eval.restype = ctypes.c_int32

    return lib


@pytest.fixture()
def gpu_ctx():
    if not is_gpu_available(0):
        pytest.skip("No GPU available for M5 C ABI tests")
    lib = _load_engine()
    mem = EngineGpuMemory(lib, device_id=0)
    try:
        yield lib, mem
    finally:
        mem.free_all()


def _pack_bitmask(mask: np.ndarray) -> np.ndarray:
    n = len(mask)
    nwords = (n + 63) // 64
    words = np.zeros(max(1, nwords), dtype=np.uint64)
    for i, bit in enumerate(mask):
        if bool(bit):
            words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return words


def _unpack_bitmask(words: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        out[i] = bool((int(words[i >> 6]) >> (i & 63)) & 1)
    return out


def _upload_fixed_col(
    mem: EngineGpuMemory,
    arr: np.ndarray,
    dtype_code: int,
    valid_mask: np.ndarray | None = None,
) -> TenzzaColumnView:
    c_arr = np.ascontiguousarray(arr)
    view = TenzzaColumnView()
    view.d_data = mem.upload(c_arr) if len(c_arr) > 0 else 0
    view.row_count = len(c_arr)
    view.byte_count = c_arr.nbytes
    view.dtype = dtype_code
    view.storage_kind = TENZZA_STORAGE_FLAT
    if valid_mask is not None and len(c_arr) > 0:
        view.d_valid_bits = mem.upload(_pack_bitmask(valid_mask))
        view.has_nulls = 0 if bool(np.all(valid_mask)) else 1
    else:
        view.d_valid_bits = 0
        view.has_nulls = 0
    return view


def _alloc_fixed_out_col(
    mem: EngineGpuMemory,
    n: int,
    elem_bytes: int,
    dtype_code: int,
) -> TenzzaColumnView:
    view = TenzzaColumnView()
    view.d_data = mem.alloc(max(1, n * elem_bytes), fill_byte=0)
    nwords = max(1, (n + 63) // 64)
    view.d_valid_bits = mem.alloc(nwords * 8, fill_byte=0xFF)
    view.row_count = n
    view.byte_count = n * elem_bytes
    view.dtype = dtype_code
    view.storage_kind = TENZZA_STORAGE_FLAT
    view.has_nulls = 0
    return view


def _upload_bytes_varchar_col(
    mem: EngineGpuMemory,
    values: list[bytes | None],
) -> TenzzaColumnView:
    n = len(values)
    offs = np.zeros(n + 1, dtype=np.uint32)
    lens = np.zeros(n, dtype=np.uint32)
    valid = np.ones(n, dtype=np.bool_)
    buf = bytearray()
    for i, item in enumerate(values):
        offs[i] = len(buf)
        if item is None:
            valid[i] = False
            lens[i] = 0
        else:
            buf.extend(item)
            lens[i] = len(item)
    offs[n] = len(buf)

    raw = np.frombuffer(bytes(buf), dtype=np.uint8) if buf else np.zeros(1, dtype=np.uint8)
    view = TenzzaColumnView()
    view.d_data = mem.upload(raw)
    view.d_offs = mem.upload(offs)
    view.d_lens = mem.upload(lens)
    view.d_valid_bits = mem.upload(_pack_bitmask(valid)) if not np.all(valid) else 0
    view.row_count = n
    view.byte_count = len(buf)
    view.dtype = TENZZA_DTYPE_VARCHAR
    view.storage_kind = TENZZA_STORAGE_FLAT
    view.has_nulls = 0 if bool(np.all(valid)) else 1
    return view


def _download_valid(mem: EngineGpuMemory, view: TenzzaColumnView, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    if not view.d_valid_bits:
        return np.ones(n, dtype=np.bool_)
    nwords = (n + 63) // 64
    words = mem.download(view.d_valid_bits, nwords, np.uint64)
    return _unpack_bitmask(words, n)


def _decode_i128_array(arr: np.ndarray) -> list[int]:
    return [(int(hi) << 64) | int(lo) for lo, hi in arr]


def _make_instr(
    opcode: int,
    dst: int,
    s0: int = EXPR_UNUSED_REG,
    s1: int = EXPR_UNUSED_REG,
    s2: int = EXPR_UNUSED_REG,
    result_type: int = TENZZA_DTYPE_I64,
    flags: int = 0,
    aux_u8: int = 0,
    imm_i64: int = 0,
    imm_u64: int = 0,
) -> TenzzaExprInstr:
    ins = TenzzaExprInstr()
    ins.opcode = opcode
    ins.dst_reg = dst
    ins.src0_reg = s0
    ins.src1_reg = s1
    ins.src2_reg = s2
    ins.result_type = result_type
    ins.flags = flags
    ins.aux_u8 = aux_u8
    ins.imm_i64 = imm_i64
    ins.imm_u64 = imm_u64
    return ins


def _make_prog(
    instrs: list[TenzzaExprInstr],
    output_reg: int,
    output_dtype: int,
    num_inputs: int,
    max_live_regs: int,
    flags: int = 0,
) -> TenzzaExprProgramDesc:
    prog = TenzzaExprProgramDesc()
    prog.num_instructions = len(instrs)
    prog.output_reg = output_reg
    prog.output_dtype = output_dtype
    prog.num_inputs = num_inputs
    prog.max_live_regs = max_live_regs
    prog.flags = flags
    for i, ins in enumerate(instrs):
        prog.instructions[i] = ins
    return prog


def _f64_to_i64_bits(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


def _c_trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


# ---------------------------------------------------------------------------
# 1. ABI Surface & Struct Size Lock Verification (CPU-safe)
# ---------------------------------------------------------------------------


def test_m5_struct_sizes_and_abi_exports() -> None:
    assert ctypes.sizeof(TenzzaBitmaskDistinctHint) == 32
    assert ctypes.sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES
    assert TENZZA_AGG_VARIANT_L2_RADIX == 10
    assert TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT == 11
    assert TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT == 0x08

    lib_path = find_engine_library()
    if lib_path is None:
        pytest.skip("libtenzza_engine shared library not found")
    lib = ctypes.CDLL(str(lib_path))
    missing = [sym for sym in M5_EXPORTED_SYMBOLS if not hasattr(lib, sym)]
    assert not missing, f"Missing M5 C ABI exports in {lib_path.name}: {missing}"


# ---------------------------------------------------------------------------
# 2. tenzza_expr_eval_tiny_alu Tests
# ---------------------------------------------------------------------------


def test_tiny_alu_arithmetic_const_div_and_f64_div(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    n = 512
    rng = np.random.default_rng(501)
    a = rng.integers(-5000, 5000, size=n, dtype=np.int64)
    b = rng.integers(-200, 200, size=n, dtype=np.int64)
    va = np.ones(n, dtype=np.bool_)
    vb = np.ones(n, dtype=np.bool_)
    va[::17] = False
    vb[::23] = False

    # Program 1: ((a * 3 - b) // 7) + ((a % -5))
    c_a = _upload_fixed_col(mem, a, TENZZA_DTYPE_I64, va)
    c_b = _upload_fixed_col(mem, b, TENZZA_DTYPE_I64, vb)
    inputs = (TenzzaColumnView * 2)(c_a, c_b)
    instrs = [
        _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_COLUMN, 1, s0=1, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 2, result_type=TENZZA_DTYPE_I64, imm_i64=3),
        _make_instr(TENZZA_EOP_MULTIPLY, 3, s0=0, s1=2, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_SUBTRACT, 3, s0=3, s1=1, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 4, result_type=TENZZA_DTYPE_I64, imm_i64=7),
        _make_instr(TENZZA_EOP_INT_DIV, 5, s0=3, s1=4, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 6, result_type=TENZZA_DTYPE_I64, imm_i64=-5),
        _make_instr(TENZZA_EOP_MOD, 7, s0=0, s1=6, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_ADD, 0, s0=5, s1=7, result_type=TENZZA_DTYPE_I64),
    ]
    prog = _make_prog(instrs, output_reg=0, output_dtype=TENZZA_DTYPE_I64, num_inputs=2, max_live_regs=8)
    dst = _alloc_fixed_out_col(mem, n, 8, TENZZA_DTYPE_I64)
    rc = lib.tenzza_expr_eval_tiny_alu(ctypes.byref(prog), inputs, 2, None, ctypes.byref(dst), 0)
    assert rc == TENZZA_EXPR_OK
    mem.sync()

    got_vals = mem.download(dst.d_data, n, np.int64)
    got_valid = _download_valid(mem, dst, n)
    for i in range(n):
        exp_ok = bool(va[i] and vb[i])
        assert bool(got_valid[i]) == exp_ok, f"row {i} validity mismatch"
        if exp_ok:
            ai, bi = int(a[i]), int(b[i])
            q1 = _c_trunc_div(ai * 3 - bi, 7)
            q2 = _c_trunc_div(ai, -5)
            rem = ai - q2 * (-5)
            assert int(got_vals[i]) == q1 + rem, f"row {i} value mismatch"

    # Program 2: F64 Markstein constant division (x / 100.0)
    xf = rng.uniform(-1e4, 1e4, size=n).astype(np.float64)
    c_x = _upload_fixed_col(mem, xf, TENZZA_DTYPE_F64, va)
    in_f = (TenzzaColumnView * 1)(c_x)
    finstrs = [
        _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_F64),
        _make_instr(
            TENZZA_EOP_CONSTANT, 1, result_type=TENZZA_DTYPE_F64, imm_i64=_f64_to_i64_bits(100.0)
        ),
        _make_instr(TENZZA_EOP_DIVIDE, 2, s0=0, s1=1, result_type=TENZZA_DTYPE_F64),
    ]
    fprog = _make_prog(finstrs, output_reg=2, output_dtype=TENZZA_DTYPE_F64, num_inputs=1, max_live_regs=3)
    fdst = _alloc_fixed_out_col(mem, n, 8, TENZZA_DTYPE_F64)
    rc = lib.tenzza_expr_eval_tiny_alu(ctypes.byref(fprog), in_f, 1, None, ctypes.byref(fdst), 0)
    assert rc == TENZZA_EXPR_OK
    mem.sync()
    got_f = mem.download(fdst.d_data, n, np.float64)
    got_fv = _download_valid(mem, fdst, n)
    assert np.array_equal(got_fv, va)
    np.testing.assert_allclose(got_f[va], xf[va] / 100.0, rtol=1e-12, atol=0.0)


def test_tiny_alu_nested_case_and_3valued_null_logic(gpu_ctx) -> None:
    lib, mem = gpu_ctx

    # Full 3x3 truth table for SQL AND & OR over {True, False, NULL}
    tri = [True, False, None]
    lhs_vals = np.array([1 if x else 0 for x in tri for _ in tri], dtype=np.uint8)
    lhs_valid = np.array([x is not None for x in tri for _ in tri], dtype=np.bool_)
    rhs_vals = np.array([1 if y else 0 for _ in tri for y in tri], dtype=np.uint8)
    rhs_valid = np.array([y is not None for _ in tri for y in tri], dtype=np.bool_)
    n = len(lhs_vals)

    c0 = _upload_fixed_col(mem, lhs_vals, TENZZA_DTYPE_BOOL, lhs_valid)
    c1 = _upload_fixed_col(mem, rhs_vals, TENZZA_DTYPE_BOOL, rhs_valid)
    inputs = (TenzzaColumnView * 2)(c0, c1)

    for op_code, is_and in ((TENZZA_EOP_AND, True), (TENZZA_EOP_OR, False)):
        instrs = [
            _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_BOOL),
            _make_instr(TENZZA_EOP_COLUMN, 1, s0=1, result_type=TENZZA_DTYPE_BOOL),
            _make_instr(op_code, 2, s0=0, s1=1, result_type=TENZZA_DTYPE_BOOL),
        ]
        prog = _make_prog(instrs, output_reg=2, output_dtype=TENZZA_DTYPE_BOOL, num_inputs=2, max_live_regs=3)
        dst = _alloc_fixed_out_col(mem, n, 1, TENZZA_DTYPE_BOOL)
        rc = lib.tenzza_expr_eval_tiny_alu(ctypes.byref(prog), inputs, 2, None, ctypes.byref(dst), 0)
        assert rc == TENZZA_EXPR_OK
        mem.sync()
        gv = mem.download(dst.d_data, n, np.uint8)
        gm = _download_valid(mem, dst, n)
        for idx in range(n):
            a = None if not lhs_valid[idx] else bool(lhs_vals[idx])
            b = None if not rhs_valid[idx] else bool(rhs_vals[idx])
            if is_and:
                if a is False or b is False:
                    exp = False
                elif a is True and b is True:
                    exp = True
                else:
                    exp = None
            else:
                if a is True or b is True:
                    exp = True
                elif a is False and b is False:
                    exp = False
                else:
                    exp = None
            got = None if not gm[idx] else bool(gv[idx])
            assert got == exp, f"3VL {'AND' if is_and else 'OR'}({a}, {b}): got {got}, expected {exp}"

    # Nested CASE WHEN x > 10 THEN 100 ELSE (CASE WHEN x < 0 THEN -1 ELSE COALESCE(y, 42) END) END
    m = 64
    x = np.array([(i - 20) for i in range(m)], dtype=np.int64)
    y = np.array([i * 10 for i in range(m)], dtype=np.int64)
    vx = np.ones(m, dtype=np.bool_)
    vy = np.ones(m, dtype=np.bool_)
    vx[::7] = False
    vy[::3] = False
    cx = _upload_fixed_col(mem, x, TENZZA_DTYPE_I64, vx)
    cy = _upload_fixed_col(mem, y, TENZZA_DTYPE_I64, vy)
    in2 = (TenzzaColumnView * 2)(cx, cy)
    cinstrs = [
        _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_COLUMN, 1, s0=1, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 2, result_type=TENZZA_DTYPE_I64, imm_i64=42),
        _make_instr(TENZZA_EOP_COALESCE, 2, s0=1, s1=2, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 3, result_type=TENZZA_DTYPE_I64, imm_i64=0),
        _make_instr(TENZZA_EOP_LESS_THAN, 4, s0=0, s1=3, result_type=TENZZA_DTYPE_BOOL),
        _make_instr(TENZZA_EOP_CONSTANT, 5, result_type=TENZZA_DTYPE_I64, imm_i64=-1),
        _make_instr(TENZZA_EOP_CASE_WHEN, 2, s0=4, s1=5, s2=2, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 6, result_type=TENZZA_DTYPE_I64, imm_i64=10),
        _make_instr(TENZZA_EOP_GREATER_THAN, 7, s0=0, s1=6, result_type=TENZZA_DTYPE_BOOL),
        _make_instr(TENZZA_EOP_CONSTANT, 6, result_type=TENZZA_DTYPE_I64, imm_i64=100),
        _make_instr(TENZZA_EOP_CASE_WHEN, 0, s0=7, s1=6, s2=2, result_type=TENZZA_DTYPE_I64),
    ]
    cprog = _make_prog(cinstrs, output_reg=0, output_dtype=TENZZA_DTYPE_I64, num_inputs=2, max_live_regs=8)
    cdst = _alloc_fixed_out_col(mem, m, 8, TENZZA_DTYPE_I64)
    rc = lib.tenzza_expr_eval_tiny_alu(ctypes.byref(cprog), in2, 2, None, ctypes.byref(cdst), 0)
    assert rc == TENZZA_EXPR_OK
    mem.sync()
    got = mem.download(cdst.d_data, m, np.int64)
    got_v = _download_valid(mem, cdst, m)
    for i in range(m):
        assert bool(got_v[i]) is True
        if vx[i] and x[i] > 10:
            exp = 100
        elif vx[i] and x[i] < 0:
            exp = -1
        else:
            exp = int(y[i]) if vy[i] else 42
        assert int(got[i]) == exp


def test_tiny_alu_temporal_extract_and_date_trunc(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    dates_py = [
        datetime.date(1969, 12, 31),
        datetime.date(1970, 1, 1),
        datetime.date(2000, 2, 29),
        datetime.date(2024, 1, 1),
        datetime.date(2024, 12, 31),
        datetime.date(2026, 7, 4),
    ]
    epoch = datetime.date(1970, 1, 1)
    days = np.array([(d - epoch).days for d in dates_py], dtype=np.int32)
    valid = np.array([True, True, True, True, True, False], dtype=np.bool_)
    n = len(days)

    c_date = _upload_fixed_col(mem, days, TENZZA_DTYPE_I32, valid)
    inputs = (TenzzaColumnView * 1)(c_date)

    con = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        con.execute("CREATE TABLE dt_ref (id INTEGER, d DATE)")
        for i, d in enumerate(dates_py):
            con.execute("INSERT INTO dt_ref VALUES (?, ?)", [i, None if not valid[i] else d])

        for op_code, sql_fn in (
            (TENZZA_EOP_EXTRACT_YEAR, "EXTRACT(YEAR FROM d)"),
            (TENZZA_EOP_EXTRACT_MONTH, "EXTRACT(MONTH FROM d)"),
            (TENZZA_EOP_EXTRACT_DAY, "EXTRACT(DAY FROM d)"),
            (TENZZA_EOP_EXTRACT_DOW, "EXTRACT(DOW FROM d)"),
            (TENZZA_EOP_EXTRACT_WEEK, "EXTRACT(WEEK FROM d)"),
        ):
            instrs = [
                _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_I32),
                _make_instr(op_code, 1, s0=0, result_type=TENZZA_DTYPE_I64),
            ]
            prog = _make_prog(instrs, output_reg=1, output_dtype=TENZZA_DTYPE_I64, num_inputs=1, max_live_regs=2)
            dst = _alloc_fixed_out_col(mem, n, 8, TENZZA_DTYPE_I64)
            rc = lib.tenzza_expr_eval_tiny_alu(ctypes.byref(prog), inputs, 1, None, ctypes.byref(dst), 0)
            assert rc == TENZZA_EXPR_OK
            mem.sync()
            gv = mem.download(dst.d_data, n, np.int64)
            gm = _download_valid(mem, dst, n)
            expected = [r[0] for r in con.execute(f"SELECT {sql_fn} FROM dt_ref ORDER BY id").fetchall()]
            for i in range(n):
                got = None if not gm[i] else int(gv[i])
                assert got == expected[i], f"{sql_fn} row {i}: got {got}, expected {expected[i]}"

        # DATE_TRUNC('hour', ts) and DATE_TRUNC('minute', ts) on TIMESTAMP (I64 microseconds)
        ts_us = np.array(
            [
                0,
                3661_123456,
                -1_000_000,
                1719923456_789000,
            ],
            dtype=np.int64,
        )
        m = len(ts_us)
        c_ts = _upload_fixed_col(mem, ts_us, TENZZA_DTYPE_I64, None)
        ts_in = (TenzzaColumnView * 1)(c_ts)
        con.execute("CREATE TABLE ts_ref (id INTEGER, ts TIMESTAMP)")
        for i, us in enumerate(ts_us):
            con.execute("INSERT INTO ts_ref VALUES (?, make_timestamp(?))", [i, int(us)])

        for op_code, unit, sql_expr in (
            (TENZZA_EOP_DATE_TRUNC_MINUTE, "minute", "epoch_us(DATE_TRUNC('minute', ts))"),
            (TENZZA_EOP_DATE_TRUNC_HOUR, "hour", "epoch_us(DATE_TRUNC('hour', ts))"),
            (TENZZA_EOP_DATE_TRUNC_DAY, "day", "CAST(DATE_TRUNC('day', ts) AS DATE) - DATE '1970-01-01'"),
        ):
            instrs = [
                _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_I64),
                _make_instr(op_code, 1, s0=0, result_type=TENZZA_DTYPE_I64),
            ]
            prog = _make_prog(instrs, output_reg=1, output_dtype=TENZZA_DTYPE_I64, num_inputs=1, max_live_regs=2)
            dst = _alloc_fixed_out_col(mem, m, 8, TENZZA_DTYPE_I64)
            rc = lib.tenzza_expr_eval_tiny_alu(ctypes.byref(prog), ts_in, 1, None, ctypes.byref(dst), 0)
            assert rc == TENZZA_EXPR_OK
            dst_vm = _alloc_fixed_out_col(mem, m, 8, TENZZA_DTYPE_I64)
            rc_vm = lib.tenzza_expr_eval_vm(ctypes.byref(prog), ts_in, 1, None, 0, ctypes.byref(dst_vm), 0)
            assert rc_vm == TENZZA_EXPR_OK
            mem.sync()
            gv = mem.download(dst.d_data, m, np.int64)
            gv_vm = mem.download(dst_vm.d_data, m, np.int64)
            expected = [
                int(r[0])
                for r in con.execute(f"SELECT {sql_expr} FROM ts_ref ORDER BY id").fetchall()
            ]
            assert gv.tolist() == gv_vm.tolist(), f"DATE_TRUNC({unit}) TinyAlu vs E3 VM mismatch"
            assert gv.tolist() == expected, f"DATE_TRUNC({unit}) mismatch"
    finally:
        con.close()


def test_tiny_alu_decimal64_const_div_and_filter_and_unsupported(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    n = 128
    vals = np.array([(i - 64) * 137 for i in range(n)], dtype=np.int64)
    valid = np.ones(n, dtype=np.bool_)
    valid[::11] = False
    fmask_bool = np.array([(i % 2) == 0 for i in range(n)], dtype=np.bool_)
    d_fmask = mem.upload(_pack_bitmask(fmask_bool))

    c0 = _upload_fixed_col(mem, vals, TENZZA_DTYPE_I64, valid)
    inputs = (TenzzaColumnView * 1)(c0)

    # DECIMAL64 constant div: scale=2, width=18, divisor=7
    instrs = [
        _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 1, result_type=TENZZA_DTYPE_I64, imm_i64=7),
        _make_instr(
            TENZZA_EOP_DECIMAL_DIV,
            2,
            s0=0,
            s1=1,
            result_type=TENZZA_DTYPE_I64,
            aux_u8=18,
            imm_i64=2,
        ),
    ]
    prog = _make_prog(instrs, output_reg=2, output_dtype=TENZZA_DTYPE_I64, num_inputs=1, max_live_regs=3)
    dst = _alloc_fixed_out_col(mem, n, 8, TENZZA_DTYPE_I64)
    rc = lib.tenzza_expr_eval_tiny_alu(
        ctypes.byref(prog), inputs, 1, ctypes.c_void_p(d_fmask), ctypes.byref(dst), 0
    )
    assert rc == TENZZA_EXPR_OK
    mem.sync()
    gv = mem.download(dst.d_data, n, np.int64)
    gm = _download_valid(mem, dst, n)
    for i in range(n):
        if not fmask_bool[i] or not valid[i]:
            assert not bool(gm[i]), f"row {i} should be NULL when masked or NULL input"
        else:
            assert bool(gm[i])
            assert int(gv[i]) == _c_trunc_div(int(vals[i]) * 100, 7)

    # Filter bitmask with BOOL output: inactive rows emit False
    binstrs = [
        _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 1, result_type=TENZZA_DTYPE_I64, imm_i64=0),
        _make_instr(TENZZA_EOP_GREATER_THAN, 2, s0=0, s1=1, result_type=TENZZA_DTYPE_BOOL),
    ]
    bprog = _make_prog(binstrs, output_reg=2, output_dtype=TENZZA_DTYPE_BOOL, num_inputs=1, max_live_regs=3)
    bdst = _alloc_fixed_out_col(mem, n, 1, TENZZA_DTYPE_BOOL)
    rc = lib.tenzza_expr_eval_tiny_alu(
        ctypes.byref(bprog), inputs, 1, ctypes.c_void_p(d_fmask), ctypes.byref(bdst), 0
    )
    assert rc == TENZZA_EXPR_OK
    mem.sync()
    bgv = mem.download(bdst.d_data, n, np.uint8)
    bgm = _download_valid(mem, bdst, n)
    for i in range(n):
        if not fmask_bool[i]:
            assert int(bgv[i]) == 0
        elif not valid[i]:
            assert not bool(bgm[i])
        else:
            assert bool(bgm[i]) and (bool(bgv[i]) == (vals[i] > 0))

    # Unsupported VARCHAR opcode must return TENZZA_ERR_UNSUPPORTED (-2) cleanly
    vcol = _upload_bytes_varchar_col(mem, [b"alpha", b"beta"])
    vin = (TenzzaColumnView * 1)(vcol)
    vinstrs = [
        _make_instr(TENZZA_EOP_STRING_SLICE_LIT, 0, s0=0, result_type=TENZZA_DTYPE_VARCHAR),
    ]
    vprog = _make_prog(
        vinstrs,
        output_reg=0,
        output_dtype=TENZZA_DTYPE_VARCHAR,
        num_inputs=1,
        max_live_regs=1,
        flags=2,
    )
    vdst = _alloc_fixed_out_col(mem, 2, 8, TENZZA_DTYPE_VARCHAR)
    rc = lib.tenzza_expr_eval_tiny_alu(ctypes.byref(vprog), vin, 1, None, ctypes.byref(vdst), 0)
    assert rc == TENZZA_ERR_UNSUPPORTED


# ---------------------------------------------------------------------------
# 3. tenzza_string_pack_short_key128 Tests
# ---------------------------------------------------------------------------


def test_short_key128_order_utf8_embedded_nul_and_nulls(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    samples: list[bytes | None] = [
        b"z",
        None,
        b"a\x00",
        b"a",
        b"a\x00b",
        b"a\x00\x00",
        b"",
        b"\x00",
        b"\x00\x00",
        b"ab",
        b"0123456789abcde",  # exact 15 bytes
        b"0123456789abcd",   # 14 bytes
        "caf\u00e9".encode("utf-8"),
        "\u65e5\u672c\u8a9e".encode("utf-8"),  # 9 UTF-8 bytes
        "\U0001f680".encode("utf-8"),          # 4 UTF-8 bytes
        None,
    ]
    n = len(samples)
    str_view = _upload_bytes_varchar_col(mem, samples)
    d_hi = mem.alloc(n * 8, fill_byte=0)
    d_lo = mem.alloc(n * 8, fill_byte=0)
    all_short = ctypes.c_uint8(0)

    rc = lib.tenzza_string_pack_short_key128(
        ctypes.byref(str_view),
        None,
        ctypes.c_void_p(d_hi),
        ctypes.c_void_p(d_lo),
        ctypes.byref(all_short),
        0,
    )
    assert rc == TENZZA_OK
    mem.sync()
    assert int(all_short.value) == 1

    hi = mem.download(d_hi, n, np.uint64)
    lo = mem.download(d_lo, n, np.uint64)

    # Verify exact bit layout for every row
    for i, s in enumerate(samples):
        if s is None:
            assert int(hi[i]) == 0xFFFFFFFFFFFFFFFF
            assert int(lo[i]) == 0xFFFFFFFFFFFFFFFF
            assert (int(lo[i]) & 0xFF) == 0xFF
        else:
            padded = s + b"\x00" * (15 - len(s))
            exp_hi = int.from_bytes(padded[:8], "big")
            exp_lo = (int.from_bytes(padded[8:15], "big") << 8) | len(s)
            assert int(hi[i]) == exp_hi, f"row {i} ({s!r}) hi mismatch"
            assert int(lo[i]) == exp_lo, f"row {i} ({s!r}) lo mismatch"

    # Verify exact lexicographical total order (NULLs sort strictly last)
    gpu_order = sorted(range(n), key=lambda i: (int(hi[i]), int(lo[i])))
    py_order = sorted(range(n), key=lambda i: (samples[i] is None, b"" if samples[i] is None else samples[i]))
    assert [samples[i] for i in gpu_order] == [samples[i] for i in py_order]


def test_short_key128_overflow_16byte_and_filter_mask(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    samples: list[bytes | None] = [
        b"short",
        b"0123456789abcdef",  # 16 bytes -> overflows 15-byte inline limit!
        b"ok",
        None,
    ]
    n = len(samples)
    str_view = _upload_bytes_varchar_col(mem, samples)
    d_hi = mem.alloc(n * 8, fill_byte=0)
    d_lo = mem.alloc(n * 8, fill_byte=0)
    all_short = ctypes.c_uint8(1)

    rc = lib.tenzza_string_pack_short_key128(
        ctypes.byref(str_view),
        None,
        ctypes.c_void_p(d_hi),
        ctypes.c_void_p(d_lo),
        ctypes.byref(all_short),
        0,
    )
    assert rc == TENZZA_OK
    mem.sync()
    assert int(all_short.value) == 0, "16-byte active string must set h_all_short_out == 0"

    # Masking out the 16-byte row via d_filter_bits_or_null should allow all_short == 1
    fmask = np.array([True, False, True, True], dtype=np.bool_)
    d_fmask = mem.upload(_pack_bitmask(fmask))
    all_short2 = ctypes.c_uint8(0)
    rc2 = lib.tenzza_string_pack_short_key128(
        ctypes.byref(str_view),
        ctypes.c_void_p(d_fmask),
        ctypes.c_void_p(d_hi),
        ctypes.c_void_p(d_lo),
        ctypes.byref(all_short2),
        0,
    )
    assert rc2 == TENZZA_OK
    mem.sync()
    assert int(all_short2.value) == 1


# ---------------------------------------------------------------------------
# 4. tenzza_sort_tiny_alu_topn Tests
# ---------------------------------------------------------------------------


def test_sort_tiny_alu_topn_multikey_and_inline_expr(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    n = 1024
    rng = np.random.default_rng(504)
    k0 = rng.integers(-10, 10, size=n, dtype=np.int64)  # many ties!
    k1 = rng.integers(-500, 500, size=n, dtype=np.int64)
    v0 = np.ones(n, dtype=np.bool_)
    v1 = np.ones(n, dtype=np.bool_)
    v0[::19] = False
    v1[::29] = False

    c0 = _upload_fixed_col(mem, k0, TENZZA_DTYPE_I64, v0)
    c1 = _upload_fixed_col(mem, k1, TENZZA_DTYPE_I64, v1)
    cols = (TenzzaColumnView * 2)(c0, c1)
    tbl = TenzzaTableDesc(num_cols=2, row_count=n, cols=cols)

    # Case A: Multi-key bare Top-N: k0 DESC NULLS LAST, k1 ASC NULLS FIRST, LIMIT 15 OFFSET 5
    ks = (TenzzaSortKeySpec * 2)()
    ks[0].col_idx = 0
    ks[0].order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST
    ks[1].col_idx = 1
    ks[1].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST

    limit_k = 15
    offset_m = 5
    plan = TenzzaSortPlanDesc(
        num_keys=2,
        stable_tiebreak=1,
        has_limit=1,
        limit_k=limit_k,
        offset_m=offset_m,
        keys=ks,
    )
    d_out_ids = mem.alloc(limit_k * 4, fill_byte=0)
    h_count = ctypes.c_uint64(0)
    rc = lib.tenzza_sort_tiny_alu_topn(
        ctypes.byref(tbl),
        ctypes.byref(plan),
        None,
        None,
        ctypes.c_void_p(d_out_ids),
        ctypes.byref(h_count),
        0,
    )
    assert rc == TENZZA_SORT_OK
    mem.sync()
    assert int(h_count.value) == limit_k
    got_ids = mem.download(d_out_ids, limit_k, np.uint32).tolist()

    def _ref_key_bare(i: int):
        a_key = (1, 0) if not v0[i] else (0, -int(k0[i]))  # DESC NULLS LAST
        b_key = (0, 0) if not v1[i] else (1, int(k1[i]))   # ASC NULLS FIRST
        return (a_key, b_key, i)

    exp_ids = sorted(range(n), key=_ref_key_bare)[offset_m : offset_m + limit_k]
    got_pairs = [(None if not v0[i] else int(k0[i]), None if not v1[i] else int(k1[i])) for i in got_ids]
    exp_pairs = [(None if not v0[i] else int(k0[i]), None if not v1[i] else int(k1[i])) for i in exp_ids]
    assert got_pairs == exp_pairs

    # Case B: Inline TinyAlu expression sort key (k0 * 7 - k1) DESC NULLS FIRST + bare k1 ASC NULLS LAST
    # plus d_filter_bitmask_or_null
    fmask = np.array([(i % 3) != 0 for i in range(n)], dtype=np.bool_)
    d_fmask = mem.upload(_pack_bitmask(fmask))
    einstrs = [
        _make_instr(TENZZA_EOP_COLUMN, 0, s0=0, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_CONSTANT, 1, result_type=TENZZA_DTYPE_I64, imm_i64=7),
        _make_instr(TENZZA_EOP_MULTIPLY, 2, s0=0, s1=1, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_COLUMN, 3, s0=1, result_type=TENZZA_DTYPE_I64),
        _make_instr(TENZZA_EOP_SUBTRACT, 4, s0=2, s1=3, result_type=TENZZA_DTYPE_I64),
    ]
    eprog = _make_prog(einstrs, output_reg=4, output_dtype=TENZZA_DTYPE_I64, num_inputs=2, max_live_regs=5)
    prog_arr = (ctypes.POINTER(TenzzaExprProgramDesc) * 2)()
    prog_arr[0] = ctypes.pointer(eprog)
    prog_arr[1] = ctypes.POINTER(TenzzaExprProgramDesc)()  # NULL -> bare col_idx

    ks2 = (TenzzaSortKeySpec * 2)()
    ks2[0].col_idx = 0
    ks2[0].order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST
    ks2[1].col_idx = 1
    ks2[1].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST
    plan2 = TenzzaSortPlanDesc(
        num_keys=2,
        stable_tiebreak=1,
        has_limit=1,
        limit_k=12,
        offset_m=3,
        keys=ks2,
    )
    d_out2 = mem.alloc(12 * 4, fill_byte=0)
    h_cnt2 = ctypes.c_uint64(0)
    rc2 = lib.tenzza_sort_tiny_alu_topn(
        ctypes.byref(tbl),
        ctypes.byref(plan2),
        prog_arr,
        ctypes.c_void_p(d_fmask),
        ctypes.c_void_p(d_out2),
        ctypes.byref(h_cnt2),
        0,
    )
    assert rc2 == TENZZA_SORT_OK
    mem.sync()
    assert int(h_cnt2.value) == 12
    got_ids2 = mem.download(d_out2, 12, np.uint32).tolist()
    assert all(bool(fmask[i]) for i in got_ids2), "filtered-out row appeared in Top-N result"

    def _ref_key_expr(i: int):
        expr_v = None if not (v0[i] and v1[i]) else (int(k0[i]) * 7 - int(k1[i]))
        a_key = (0, 0) if expr_v is None else (1, -expr_v)  # DESC NULLS FIRST
        b_key = (1, 0) if not v1[i] else (0, int(k1[i]))    # ASC NULLS LAST
        return (a_key, b_key, i)

    active = [i for i in range(n) if fmask[i]]
    exp_ids2 = sorted(active, key=_ref_key_expr)[3:15]
    got_t2 = [
        (None if not (v0[i] and v1[i]) else int(k0[i]) * 7 - int(k1[i]), None if not v1[i] else int(k1[i]))
        for i in got_ids2
    ]
    exp_t2 = [
        (None if not (v0[i] and v1[i]) else int(k0[i]) * 7 - int(k1[i]), None if not v1[i] else int(k1[i]))
        for i in exp_ids2
    ]
    assert got_t2 == exp_t2


# ---------------------------------------------------------------------------
# 5. tenzza_agg_l2_radix_bitmask_eval Tests
# ---------------------------------------------------------------------------


def _run_l2_bitmask_agg(
    lib: ctypes.CDLL,
    mem: EngineGpuMemory,
    key_arr: np.ndarray,
    dcol_arr: np.ndarray,
    dcol_valid: np.ndarray,
    val_arr: np.ndarray,
    val_valid: np.ndarray,
    min_val: int,
    max_val: int,
    max_span: int,
    cap_groups: int,
    stats_verified: int = 1,
    is_signed: int = 1,
) -> tuple[int, dict[int, tuple[int, int | None, int]]]:
    n = len(key_arr)
    c_k = _upload_fixed_col(mem, key_arr, TENZZA_DTYPE_I64, None)
    c_d = _upload_fixed_col(mem, dcol_arr, TENZZA_DTYPE_I64, dcol_valid)
    c_v = _upload_fixed_col(mem, val_arr, TENZZA_DTYPE_I64, val_valid)
    cols = (TenzzaColumnView * 3)(c_k, c_d, c_v)
    tbl = TenzzaTableDesc(num_cols=3, row_count=n, cols=cols)

    ks = (TenzzaAggKeySpec * 1)()
    ks[0].col_idx = 0

    aggs = (TenzzaAggSpec * 3)()
    aggs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR
    aggs[1].agg_op = TENZZA_AGG_OP_SUM_I128
    aggs[1].value_col_idx = 2
    aggs[2].agg_op = TENZZA_AGG_OP_COUNT_DISTINCT
    aggs[2].value_col_idx = 1

    plan = TenzzaAggPlanDesc()
    plan.variant_hint = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT
    plan.num_keys = 1
    plan.num_aggs = 3
    plan.order_by_agg_idx = 0xFFFFFFFF
    plan.ndv_hint = cap_groups
    plan.keys = ks
    plan.aggs = aggs

    hint = TenzzaBitmaskDistinctHint(
        min_val=min_val,
        max_val=max_val,
        agg_index=2,
        max_span=max_span,
        is_signed=is_signed,
        stats_verified=stats_verified,
        flags=0,
    )

    out_k = (TenzzaColumnView * 1)(_alloc_fixed_out_col(mem, cap_groups, 8, TENZZA_DTYPE_I64))
    out_a = (TenzzaColumnView * 3)(
        _alloc_fixed_out_col(mem, cap_groups, 8, TENZZA_DTYPE_I64),
        _alloc_fixed_out_col(mem, cap_groups, 16, TENZZA_DTYPE_I128),
        _alloc_fixed_out_col(mem, cap_groups, 8, TENZZA_DTYPE_I64),
    )
    d_reps = mem.alloc(cap_groups * 4, fill_byte=0)
    res = TenzzaAggResultDesc()
    res.capacity_groups = cap_groups
    res.d_rep_row_ids_out = d_reps
    res.out_key_cols = out_k
    res.out_agg_cols = out_a

    rc = lib.tenzza_agg_l2_radix_bitmask_eval(
        ctypes.byref(tbl),
        ctypes.byref(plan),
        ctypes.byref(hint),
        1,
        ctypes.byref(res),
        0,
    )
    mem.sync()
    if rc != TENZZA_AGG_OK:
        return rc, {}

    g = int(res.out_num_groups)
    gk = mem.download(out_k[0].d_data, g, np.int64)
    g_cnt = mem.download(out_a[0].d_data, g, np.int64)
    g_sum_raw = mem.download(out_a[1].d_data, g, I128_NP_DTYPE)
    g_sum_v = _download_valid(mem, out_a[1], g)
    g_sum = _decode_i128_array(g_sum_raw)
    g_cd = mem.download(out_a[2].d_data, g, np.int64)

    out: dict[int, tuple[int, int | None, int]] = {}
    for i in range(g):
        out[int(gk[i])] = (
            int(g_cnt[i]),
            None if not g_sum_v[i] else int(g_sum[i]),
            int(g_cd[i]),
        )
    return rc, out


def test_agg_l2_radix_bitmask_64b_negative_min_and_all_null_group(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    rng = np.random.default_rng(505)
    n = 8192
    keys = rng.integers(0, 64, size=n, dtype=np.int64)
    # span=17 with negative min_val=-10, max_val=6
    dcol = rng.integers(-10, 7, size=n, dtype=np.int64)
    dvalid = rng.random(n) > 0.15
    vals = rng.integers(-1000, 1000, size=n, dtype=np.int64)
    vvalid = rng.random(n) > 0.10

    # Force group 0 to be all-NULL in both dcol and vals
    g0 = keys == 0
    dvalid[g0] = False
    vvalid[g0] = False

    rc, got = _run_l2_bitmask_agg(
        lib, mem, keys, dcol, dvalid, vals, vvalid, min_val=-10, max_val=6, max_span=64, cap_groups=128
    )
    assert rc == TENZZA_AGG_OK

    exp_cnt: dict[int, int] = {}
    exp_sum: dict[int, int | None] = {}
    exp_set: dict[int, set[int]] = {}
    for i in range(n):
        k = int(keys[i])
        exp_cnt[k] = exp_cnt.get(k, 0) + 1
        exp_set.setdefault(k, set())
        if dvalid[i]:
            exp_set[k].add(int(dcol[i]))
        if vvalid[i]:
            exp_sum[k] = (exp_sum.get(k) or 0) + int(vals[i])
        else:
            exp_sum.setdefault(k, None)

    assert set(got.keys()) == set(exp_cnt.keys())
    for k in exp_cnt:
        assert got[k] == (exp_cnt[k], exp_sum[k], len(exp_set[k])), f"group {k} mismatch"
    if 0 in exp_cnt:
        assert got[0][1] is None and got[0][2] == 0


def test_agg_l2_radix_bitmask_256b_and_high_card_50k_groups(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    rng = np.random.default_rng(506)
    g_target = 50_000
    n = 150_000
    keys = np.concatenate(
        [np.arange(g_target, dtype=np.int64), rng.integers(0, g_target, size=n - g_target, dtype=np.int64)]
    )
    # span=200 -> 256-bit per-group bitmask
    dcol = rng.integers(1000, 1200, size=n, dtype=np.int64)
    dvalid = rng.random(n) > 0.1
    vals = rng.integers(1, 50, size=n, dtype=np.int64)
    vvalid = np.ones(n, dtype=np.bool_)

    rc, got = _run_l2_bitmask_agg(
        lib,
        mem,
        keys,
        dcol,
        dvalid,
        vals,
        vvalid,
        min_val=1000,
        max_val=1199,
        max_span=256,
        cap_groups=65536,
    )
    assert rc == TENZZA_AGG_OK
    assert len(got) == g_target

    # Spot-check against DuckDB SQL Oracle for exact parity across all 50,000 groups
    con = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        con.register(
            "t",
            {
                "k": keys,
                "d": np.where(dvalid, dcol, None),
                "v": vals,
            },
        )
        rows = con.execute(
            "SELECT k, COUNT(*), SUM(v), COUNT(DISTINCT d) FROM t GROUP BY k"
        ).fetchall()
    finally:
        con.close()

    assert len(rows) == len(got)
    for k, cnt, s, cd in rows:
        assert got[int(k)] == (int(cnt), int(s), int(cd)), f"high-card group {k} mismatch"


def test_agg_l2_radix_bitmask_defensive_unsupported_guards(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    keys = np.array([1, 2, 1, 2], dtype=np.int64)
    dcol = np.array([10, 20, 10, 999], dtype=np.int64)
    valid = np.ones(4, dtype=np.bool_)
    vals = np.array([1, 2, 3, 4], dtype=np.int64)

    # 1. stats_verified == 0 must return TENZZA_AGG_ERR_UNSUPPORTED
    rc_unverified, _ = _run_l2_bitmask_agg(
        lib, mem, keys, dcol, valid, vals, valid, min_val=0, max_val=63, max_span=64, cap_groups=16, stats_verified=0
    )
    assert rc_unverified == TENZZA_AGG_ERR_UNSUPPORTED

    # 2. Invalid max_span (512 > 256) must return TENZZA_AGG_ERR_UNSUPPORTED
    rc_bad_span, _ = _run_l2_bitmask_agg(
        lib, mem, keys, dcol, valid, vals, valid, min_val=0, max_val=500, max_span=512, cap_groups=16, stats_verified=1
    )
    assert rc_bad_span == TENZZA_AGG_ERR_UNSUPPORTED

    # 3. Span exceeding declared max_span (max_val - min_val >= 64) must return TENZZA_AGG_ERR_UNSUPPORTED
    rc_range, _ = _run_l2_bitmask_agg(
        lib, mem, keys, dcol, valid, vals, valid, min_val=0, max_val=100, max_span=64, cap_groups=16, stats_verified=1
    )
    assert rc_range == TENZZA_AGG_ERR_UNSUPPORTED

    # 4. Runtime value outside [min_val, max_val] (dcol contains 999 > 63) must defensively return UNSUPPORTED
    rc_runtime_oor, _ = _run_l2_bitmask_agg(
        lib, mem, keys, dcol, valid, vals, valid, min_val=0, max_val=63, max_span=64, cap_groups=16, stats_verified=1
    )
    assert rc_runtime_oor == TENZZA_AGG_ERR_UNSUPPORTED


# ---------------------------------------------------------------------------
# 6. tenzza_join_partitioned_zeromat_eval Tests
# ---------------------------------------------------------------------------


def _run_join_zeromat(
    lib: ctypes.CDLL,
    mem: EngineGpuMemory,
    build_k: np.ndarray,
    build_v: np.ndarray,
    probe_k: np.ndarray,
    probe_g: np.ndarray,
    probe_v: np.ndarray,
    join_kind: int,
    plan_flags: int,
    grouped: bool,
    cap_groups: int = 256,
) -> tuple[int, dict[int, tuple[int, int | None]]]:
    # Combined column layout: [0..B-1] = build (0=k, 1=v), [B..B+P-1] = probe (2=k, 3=g, 4=v)
    b_cols = (TenzzaColumnView * 2)(
        _upload_fixed_col(mem, build_k, TENZZA_DTYPE_I64, None),
        _upload_fixed_col(mem, build_v, TENZZA_DTYPE_I64, None),
    )
    b_tbl = TenzzaTableDesc(num_cols=2, row_count=len(build_k), cols=b_cols)

    p_cols = (TenzzaColumnView * 3)(
        _upload_fixed_col(mem, probe_k, TENZZA_DTYPE_I64, None),
        _upload_fixed_col(mem, probe_g, TENZZA_DTYPE_I64, None),
        _upload_fixed_col(mem, probe_v, TENZZA_DTYPE_I64, None),
    )
    p_tbl = TenzzaTableDesc(num_cols=3, row_count=len(probe_k), cols=p_cols)

    jkeys = (TenzzaJoinKeySpec * 1)()
    jkeys[0].build_col_idx = 0
    jkeys[0].probe_col_idx = 0
    jkeys[0].cmp_op = TENZZA_JOIN_CMP_EQ

    akeys = (TenzzaAggKeySpec * 1)()
    akeys[0].col_idx = 3  # probe_g

    aggs = (TenzzaAggSpec * 2)()
    aggs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR
    aggs[1].agg_op = TENZZA_AGG_OP_SUM_I128
    aggs[1].value_col_idx = 4 if join_kind in (TENZZA_JOIN_SEMI, TENZZA_JOIN_ANTI, TENZZA_JOIN_MARK) else 1

    agg_plan = TenzzaAggPlanDesc()
    agg_plan.variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH if grouped else TENZZA_AGG_VARIANT_A0_TREE_RLE
    agg_plan.num_keys = 1 if grouped else 0
    agg_plan.num_aggs = 2
    agg_plan.order_by_agg_idx = 0xFFFFFFFF
    agg_plan.ndv_hint = cap_groups if grouped else 1
    agg_plan.keys = akeys if grouped else None
    agg_plan.aggs = aggs

    join_plan = TenzzaJoinPlanDesc()
    join_plan.join_kind = join_kind
    join_plan.num_keys = 1
    join_plan.keys = jkeys
    join_plan.enable_zero_mat_agg_sink = 1
    join_plan.plan_flags = plan_flags
    join_plan.chained_agg_plan_or_null = ctypes.pointer(agg_plan)

    eff_cap = cap_groups if grouped else 1
    out_k = (TenzzaColumnView * 1)(_alloc_fixed_out_col(mem, eff_cap, 8, TENZZA_DTYPE_I64))
    out_a = (TenzzaColumnView * 2)(
        _alloc_fixed_out_col(mem, eff_cap, 8, TENZZA_DTYPE_I64),
        _alloc_fixed_out_col(mem, eff_cap, 16, TENZZA_DTYPE_I128),
    )
    agg_res = TenzzaAggResultDesc()
    agg_res.capacity_groups = eff_cap
    agg_res.out_key_cols = out_k if grouped else None
    agg_res.out_agg_cols = out_a

    rc = lib.tenzza_join_partitioned_zeromat_eval(
        ctypes.byref(b_tbl),
        ctypes.byref(p_tbl),
        ctypes.byref(join_plan),
        ctypes.byref(agg_plan),
        ctypes.byref(agg_res),
        0,
    )
    mem.sync()
    if rc != TENZZA_JOIN_OK:
        return rc, {}

    g = int(agg_res.out_num_groups)
    cnts = mem.download(out_a[0].d_data, g, np.int64) if g > 0 else np.zeros(0, dtype=np.int64)
    sums_raw = mem.download(out_a[1].d_data, g, I128_NP_DTYPE) if g > 0 else np.zeros(0, dtype=I128_NP_DTYPE)
    sums_v = _download_valid(mem, out_a[1], g)
    sums = _decode_i128_array(sums_raw)

    result: dict[int, tuple[int, int | None]] = {}
    if not grouped:
        if g > 0:
            result[0] = (int(cnts[0]), None if not sums_v[0] else int(sums[0]))
    else:
        gkeys = mem.download(out_k[0].d_data, g, np.int64) if g > 0 else np.zeros(0, dtype=np.int64)
        for i in range(g):
            result[int(gkeys[i])] = (int(cnts[i]), None if not sums_v[i] else int(sums[i]))
    return rc, result


def test_join_partitioned_zeromat_broadcast_inner_semi_mark(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    rng = np.random.default_rng(507)
    nb, np_rows = 256, 4096
    bk = np.arange(nb, dtype=np.int64) * 2
    bv = rng.integers(1, 100, size=nb, dtype=np.int64)
    pk = rng.integers(0, nb * 3, size=np_rows, dtype=np.int64)
    pg = rng.integers(0, 16, size=np_rows, dtype=np.int64)
    pv = rng.integers(1, 50, size=np_rows, dtype=np.int64)

    build_map = {int(bk[i]): int(bv[i]) for i in range(nb)}

    # 1. Broadcast INNER grouped join-agg
    rc_in, got_in = _run_join_zeromat(
        lib, mem, bk, bv, pk, pg, pv, join_kind=TENZZA_JOIN_INNER, plan_flags=0, grouped=True
    )
    assert rc_in == TENZZA_JOIN_OK
    exp_in: dict[int, list[int]] = {}
    for i in range(np_rows):
        k = int(pk[i])
        if k in build_map:
            exp_in.setdefault(int(pg[i]), []).append(build_map[k])
    assert got_in == {g: (len(vs), sum(vs)) for g, vs in exp_in.items()}

    # 2. Broadcast SEMI grouped join-agg
    rc_semi, got_semi = _run_join_zeromat(
        lib, mem, bk, bv, pk, pg, pv, join_kind=TENZZA_JOIN_SEMI, plan_flags=0, grouped=True
    )
    assert rc_semi == TENZZA_JOIN_OK
    exp_semi: dict[int, list[int]] = {}
    for i in range(np_rows):
        if int(pk[i]) in build_map:
            exp_semi.setdefault(int(pg[i]), []).append(int(pv[i]))
    assert got_semi == {g: (len(vs), sum(vs)) for g, vs in exp_semi.items()}

    # 3. Broadcast MARK ungrouped join-agg (emits all probe rows for MARK or clean UNSUPPORTED)
    rc_mark, got_mark = _run_join_zeromat(
        lib, mem, bk, bv, pk, pg, pv, join_kind=TENZZA_JOIN_MARK, plan_flags=0, grouped=False
    )
    assert rc_mark in (TENZZA_JOIN_OK, TENZZA_JOIN_ERR_UNSUPPORTED)
    if rc_mark == TENZZA_JOIN_OK:
        assert got_mark[0] == (np_rows, int(np.sum(pv)))


def test_join_partitioned_zeromat_partitioned_flag_and_empty_tables(gpu_ctx) -> None:
    lib, mem = gpu_ctx
    rng = np.random.default_rng(508)
    nb, np_rows = 20_000, 40_000
    bk = np.arange(nb, dtype=np.int64)
    bv = rng.integers(1, 20, size=nb, dtype=np.int64)
    pk = rng.integers(0, nb * 2, size=np_rows, dtype=np.int64)
    pg = rng.integers(0, 32, size=np_rows, dtype=np.int64)
    pv = rng.integers(1, 10, size=np_rows, dtype=np.int64)

    rc, got = _run_join_zeromat(
        lib,
        mem,
        bk,
        bv,
        pk,
        pg,
        pv,
        join_kind=TENZZA_JOIN_INNER,
        plan_flags=TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT,
        grouped=True,
        cap_groups=64,
    )
    assert rc == TENZZA_JOIN_OK
    exp: dict[int, list[int]] = {}
    for i in range(np_rows):
        k = int(pk[i])
        if k < nb:
            exp.setdefault(int(pg[i]), []).append(int(bv[k]))
    assert got == {g: (len(vs), sum(vs)) for g, vs in exp.items()}

    # Empty build table -> 0 groups (grouped) and (0, None) (ungrouped)
    empty_i64 = np.zeros(0, dtype=np.int64)
    rc_eb, got_eb = _run_join_zeromat(
        lib,
        mem,
        empty_i64,
        empty_i64,
        pk[:64],
        pg[:64],
        pv[:64],
        join_kind=TENZZA_JOIN_INNER,
        plan_flags=TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT,
        grouped=True,
    )
    assert rc_eb == TENZZA_JOIN_OK and got_eb == {}

    # Empty probe table -> 0 groups (grouped)
    rc_ep, got_ep = _run_join_zeromat(
        lib,
        mem,
        bk[:64],
        bv[:64],
        empty_i64,
        empty_i64,
        empty_i64,
        join_kind=TENZZA_JOIN_INNER,
        plan_flags=TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT,
        grouped=True,
    )
    assert rc_ep == TENZZA_JOIN_OK and got_ep == {}


def test_agg_l2_radix_bitmask_packed16_sum_i128_carry_and_join_flags(gpu_ctx) -> None:
    """Regression test for P0-1 (packed16 64->128-bit SUM carry) and P1-5 (join plan_flags)."""
    lib, mem = gpu_ctx
    n = 16384
    keys = (np.arange(n, dtype=np.int64) % 128).astype(np.int64)
    dcol = (np.arange(n, dtype=np.int64) % 37).astype(np.int64)
    # Mix +1, -1, and +/-1e9 in every group so lo wraps across 0 and tests carry propagation!
    vals = np.where((np.arange(n) // 128) % 2 == 0, 1000000001, -1000000001).astype(np.int32)
    vals[0] = 42  # group 0 gets net +42 instead of 0

    c_k = _upload_fixed_col(mem, keys, TENZZA_DTYPE_I64, None)
    c_d = _upload_fixed_col(mem, dcol, TENZZA_DTYPE_I64, None)
    c_v = _upload_fixed_col(mem, vals, TENZZA_DTYPE_I32, None)
    cols = (TenzzaColumnView * 3)(c_k, c_d, c_v)
    tbl = TenzzaTableDesc(num_cols=3, row_count=n, cols=cols)

    ks = (TenzzaAggKeySpec * 1)()
    ks[0].col_idx = 0

    aggs = (TenzzaAggSpec * 2)()
    aggs[0].agg_op = TENZZA_AGG_OP_SUM_I128
    aggs[0].value_col_idx = 2
    aggs[1].agg_op = TENZZA_AGG_OP_COUNT_DISTINCT
    aggs[1].value_col_idx = 1

    plan = TenzzaAggPlanDesc()
    plan.variant_hint = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT
    plan.num_keys = 1
    plan.num_aggs = 2
    plan.order_by_agg_idx = 0xFFFFFFFF
    plan.ndv_hint = 256
    plan.keys = ks
    plan.aggs = aggs

    hint = TenzzaBitmaskDistinctHint(
        min_val=0, max_val=36, agg_index=1, max_span=64, is_signed=1, stats_verified=1, flags=0
    )

    cap = 256
    out_k = (TenzzaColumnView * 1)(_alloc_fixed_out_col(mem, cap, 8, TENZZA_DTYPE_I64))
    out_a = (TenzzaColumnView * 2)(
        _alloc_fixed_out_col(mem, cap, 16, TENZZA_DTYPE_I128),
        _alloc_fixed_out_col(mem, cap, 8, TENZZA_DTYPE_I64),
    )
    res = TenzzaAggResultDesc()
    res.capacity_groups = cap
    res.d_rep_row_ids_out = None  # Explicitly activates use_packed16 path
    res.out_key_cols = out_k
    res.out_agg_cols = out_a

    rc = lib.tenzza_agg_l2_radix_bitmask_eval(
        ctypes.byref(tbl), ctypes.byref(plan), ctypes.byref(hint), 1, ctypes.byref(res), 0
    )
    mem.sync()
    assert rc == TENZZA_AGG_OK
    g = int(res.out_num_groups)
    assert g == 128
    gk = mem.download(out_k[0].d_data, g, np.int64)
    g_sum = _decode_i128_array(mem.download(out_a[0].d_data, g, I128_NP_DTYPE))
    g_cd = mem.download(out_a[1].d_data, g, np.int64)
    got = {int(gk[i]): (int(g_sum[i]), int(g_cd[i])) for i in range(g)}
    for k in range(128):
        mask = keys == k
        exp_sum = int(vals[mask].astype(np.int64).sum())
        exp_cd = len(set(int(x) for x in dcol[mask]))
        assert got[k] == (exp_sum, exp_cd), f"group {k}: got {got[k]} != ({exp_sum}, {exp_cd})"

    # P1-5: unknown plan_flags must fail closed with TENZZA_JOIN_ERR_UNSUPPORTED
    bk = np.arange(32, dtype=np.int64)
    bv = np.arange(32, dtype=np.int64)
    pk = np.arange(64, dtype=np.int64) % 32
    pg = np.arange(64, dtype=np.int64) % 4
    pv = np.arange(64, dtype=np.int64)
    rc_bad, _ = _run_join_zeromat(
        lib, mem, bk, bv, pk, pg, pv, join_kind=TENZZA_JOIN_INNER, plan_flags=0x80, grouped=True
    )
    assert rc_bad == TENZZA_JOIN_ERR_UNSUPPORTED
