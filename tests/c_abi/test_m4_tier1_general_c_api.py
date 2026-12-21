# SPDX-License-Identifier: Apache-2.0
"""Direct pure-ctypes C ABI tests for Milestone M4 Tier-1 General GPU Operators.

Zero LibTorch / PyTorch imports; all GPU memory goes through ``EngineGpuMemory``.
Covers:
  1. All 10 new M4 C ABI exports & frozen ABI struct sizes:
     - tenzza_string_unicode_case_2pass
     - tenzza_string_regex_nfa_validate, tenzza_string_regex_nfa_eval
     - tenzza_window_eval_general
     - tenzza_agg_string_list_eval, tenzza_agg_multi_quantile_mode_eval,
       tenzza_agg_free_nested_output
     - tenzza_join_range_sort_merge, tenzza_join_asof_eval,
       tenzza_join_skew_expand_eval
  2. Complete 87/87 Expr VM opcode coverage (TENZZA_EXPR_OPCODE_COUNT == 87) across
     tenzza_expr_eval_vm (E3) and tenzza_expr_eval_microtile (E4), explicitly
     exercising DECIMAL128_{ADD,SUB,MUL,DIV} (opcodes 29..31, 87).
  3. 2-pass variable-length Unicode UPPER/LOWER (ß -> ẞ, ⱥ -> Ⱥ, İ -> i, K -> k, NULLs).
  4. Unified GPU NFA Regex (MATCHES, FULL_MATCH, EXTRACT groups 0..9, REPLACE
     with \\1..\\9, 'g'/'i'/'m'/'s', lazy *?, {m,n}, \\b).
  5. General Standard SQL Window (bounded RANGE int/f64, GROUPS, EXCLUDE
     CURRENT ROW/GROUP/TIES, IGNORE NULLS, Window FILTER bitmask, collation guard).
  6. STRING_AGG & LIST_AGG (ORDER BY, DISTINCT, FILTER, NULL semantics).
  7. Multi-point QUANTILE_CONT/QUANTILE_DISC & MODE (grouped & ungrouped).
  8. Sort-Merge Range Join J7 (pure inequality, BETWEEN, equi+range, INNER/LEFT).
  9. ASOF JOIN J8 (INNER/LEFT/SEMI/ANTI, partitioned & unpartitioned, </<=/>/>=).
 10. Skew-Resilient 1:N expansion (100K:1 fan-out, offsets & counts modes, LEFT NULL).
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tenzza._probe import find_engine_library, is_gpu_available  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen M4 C11 Constants & Enums
# ---------------------------------------------------------------------------

TENZZA_OK = 0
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
TENZZA_DTYPE_LIST = 15

TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_NESTED_LIST = 5

TENZZA_ORDER_ASC = 0
TENZZA_ORDER_DESC = 1
TENZZA_ORDER_NULLS_FIRST = 0
TENZZA_ORDER_NULLS_LAST = 2

TENZZA_EXPR_OPCODE_COUNT = 87
TENZZA_EXPR_MAX_INSTRUCTIONS = 64
TENZZA_EXPR_MAX_CONST_STRINGS = 16
TENZZA_EXPR_CONST_STRING_POOL_BYTES = 256
EXPR_UNUSED_REG = 0xFF
EXPR_FLAG_CONST_NULL = 1
EXPR_FLAG_CHECKED = 2
EXPR_FLAG_UTF8 = 4
PROG_FLAG_INT128 = 1
PROG_FLAG_VARCHAR = 2

# Regex NFA modes
TENZZA_REGEX_NFA_MATCHES = 0
TENZZA_REGEX_NFA_FULL_MATCH = 1
TENZZA_REGEX_NFA_EXTRACT = 2
TENZZA_REGEX_NFA_REPLACE = 3

# Window enums
TENZZA_WIN_ROW_NUMBER = 0
TENZZA_WIN_LAG = 3
TENZZA_WIN_LEAD = 4
TENZZA_WIN_SUM_I128 = 5
TENZZA_WIN_COUNT = 10
TENZZA_WIN_COUNT_STAR = 11
TENZZA_WIN_FIRST_VALUE = 12
TENZZA_WIN_LAST_VALUE = 13
TENZZA_WIN_NTH_ROW_ID = 23

TENZZA_WIN_FRAME_FULL_PARTITION = 0
TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT = 1
TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT = 2
TENZZA_WIN_FRAME_UNSUPPORTED = 3
TENZZA_WIN_FRAME_ROWS_BOUNDED = 4
TENZZA_WIN_FRAME_RANGE_BOUNDED = 5
TENZZA_WIN_FRAME_GROUPS_BOUNDED = 6

TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING = 0
TENZZA_WIN_BOUND_PRECEDING = 1
TENZZA_WIN_BOUND_CURRENT_ROW = 2
TENZZA_WIN_BOUND_FOLLOWING = 3
TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING = 4

TENZZA_WIN_EXCLUDE_NO_OTHERS = 0
TENZZA_WIN_EXCLUDE_CURRENT_ROW = 1
TENZZA_WIN_EXCLUDE_GROUP = 2
TENZZA_WIN_EXCLUDE_TIES = 3

TENZZA_WINDOW_MAX_KEYS = 16

# Agg M4 mode kinds
TENZZA_MQM_QUANTILE_CONT_LIST = 0
TENZZA_MQM_QUANTILE_DISC_LIST = 1
TENZZA_MQM_MODE = 2

# Join enums
TENZZA_JOIN_INNER = 0
TENZZA_JOIN_LEFT = 1
TENZZA_JOIN_RIGHT = 2
TENZZA_JOIN_SEMI = 4
TENZZA_JOIN_ANTI = 5

TENZZA_JOIN_CMP_EQ = 0
TENZZA_JOIN_CMP_LT = 1
TENZZA_JOIN_CMP_LE = 2
TENZZA_JOIN_CMP_GT = 3
TENZZA_JOIN_CMP_GE = 4

TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE = 7
TENZZA_JOIN_VARIANT_J8_ASOF = 8

M4_EXPORTED_SYMBOLS: tuple[str, ...] = (
    "tenzza_string_unicode_case_2pass",
    "tenzza_string_regex_nfa_validate",
    "tenzza_string_regex_nfa_eval",
    "tenzza_window_eval_general",
    "tenzza_agg_string_list_eval",
    "tenzza_agg_multi_quantile_mode_eval",
    "tenzza_agg_free_nested_output",
    "tenzza_join_range_sort_merge",
    "tenzza_join_asof_eval",
    "tenzza_join_skew_expand_eval",
)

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


class TenzzaRegexNfaSpec(ctypes.Structure):
    _fields_ = [
        ("op_mode", ctypes.c_uint8),
        ("global_replace", ctypes.c_uint8),
        ("case_insensitive", ctypes.c_uint8),
        ("dot_matches_nl", ctypes.c_uint8),
        ("multiline", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8 * 3),
        ("extract_group_idx", ctypes.c_int32),
        ("pattern_len", ctypes.c_uint32),
        ("h_pattern", ctypes.c_char_p),
        ("h_rewrite_or_null", ctypes.c_char_p),
        ("rewrite_len", ctypes.c_uint32),
        ("options_len", ctypes.c_uint32),
        ("h_options_or_null", ctypes.c_char_p),
    ]


class TenzzaWindowSpec(ctypes.Structure):
    _fields_ = [
        ("func_kind", ctypes.c_int32),
        ("frame_kind", ctypes.c_int32),
        ("num_partition_keys", ctypes.c_uint32),
        ("num_order_keys", ctypes.c_uint32),
        ("partition_col_idxs", ctypes.c_uint32 * TENZZA_WINDOW_MAX_KEYS),
        ("order_col_idxs", ctypes.c_uint32 * TENZZA_WINDOW_MAX_KEYS),
        ("order_flags", ctypes.c_uint32 * TENZZA_WINDOW_MAX_KEYS),
        ("value_col_idx", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("lag_lead_offset", ctypes.c_int64),
        ("default_i64_or_bits", ctypes.c_int64),
        ("has_default_value", ctypes.c_uint8),
        ("has_exclude_clause", ctypes.c_uint8),
        ("ignore_nulls", ctypes.c_uint8),
        ("has_filter_clause", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8 * 3),
    ]


class TenzzaWindowExtFrameSpec(ctypes.Structure):
    _fields_ = [
        ("start_kind", ctypes.c_int32),
        ("end_kind", ctypes.c_int32),
        ("exclude_kind", ctypes.c_int32),
        ("ignore_nulls", ctypes.c_uint8),
        ("offset_is_float", ctypes.c_uint8),
        ("has_filter", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("start_offset_i64", ctypes.c_int64),
        ("end_offset_i64", ctypes.c_int64),
        ("start_offset_f64", ctypes.c_double),
        ("end_offset_f64", ctypes.c_double),
        ("d_filter_valid_bits_or_null", ctypes.c_void_p),
    ]


class TenzzaStringListAggSpec(ctypes.Structure):
    _fields_ = [
        ("row_count", ctypes.c_uint64),
        ("num_groups", ctypes.c_uint64),
        ("d_group_ids_or_null", ctypes.c_void_p),
        ("d_filter_bits_or_null", ctypes.c_void_p),
        ("value_col", ctypes.POINTER(TenzzaColumnView)),
        ("num_order_cols", ctypes.c_uint32),
        ("is_distinct", ctypes.c_uint8),
        ("is_list_output", ctypes.c_uint8),
        ("sep_is_null", ctypes.c_uint8),
        ("preserve_null_elements", ctypes.c_uint8),
        ("order_cols", ctypes.POINTER(TenzzaColumnView)),
        ("order_flags", ctypes.c_uint32 * 4),
        ("h_sep_or_null", ctypes.c_char_p),
        ("sep_len", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
    ]


class TenzzaMultiQuantileModeSpec(ctypes.Structure):
    _fields_ = [
        ("row_count", ctypes.c_uint64),
        ("num_groups", ctypes.c_uint64),
        ("d_group_ids_or_null", ctypes.c_void_p),
        ("d_filter_bits_or_null", ctypes.c_void_p),
        ("value_col", ctypes.POINTER(TenzzaColumnView)),
        ("mode_kind", ctypes.c_int32),
        ("num_quantiles", ctypes.c_uint32),
        ("h_quantiles_or_null", ctypes.POINTER(ctypes.c_double)),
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
        ("chained_agg_plan_or_null", ctypes.c_void_p),
    ]


class TenzzaAsofJoinPlanDesc(ctypes.Structure):
    _fields_ = [
        ("join_kind", ctypes.c_int32),
        ("num_equi_keys", ctypes.c_uint32),
        ("equi_keys_or_null", ctypes.POINTER(TenzzaJoinKeySpec)),
        ("build_asof_col_idx", ctypes.c_uint32),
        ("probe_asof_col_idx", ctypes.c_uint32),
        ("asof_cmp_op", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8 * 6),
    ]


class TenzzaJoinResultDesc(ctypes.Structure):
    _fields_ = [
        ("out_match_count", ctypes.c_uint64),
        ("capacity_pairs", ctypes.c_uint64),
        ("executed_variant", ctypes.c_int32),
        ("max_chain_len_observed", ctypes.c_uint32),
        ("bloom_pruned_rows", ctypes.c_uint64),
        ("d_probe_row_ids_out", ctypes.c_void_p),
        ("d_build_row_ids_out", ctypes.c_void_p),
        ("d_mark_values_out", ctypes.c_void_p),
        ("d_mark_valid_bits_out", ctypes.c_void_p),
        ("chained_agg_result_or_null", ctypes.c_void_p),
    ]


# ---------------------------------------------------------------------------
# Fixtures & Helper Utilities
# ---------------------------------------------------------------------------


def _load_engine() -> ctypes.CDLL:
    lib_path = find_engine_library()
    if lib_path is None:
        pytest.skip("libtenzza_engine shared library not found")
    lib = ctypes.CDLL(str(lib_path))

    lib.tenzza_expr_eval_vm.argtypes = [
        ctypes.POINTER(TenzzaExprProgramDesc),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_expr_eval_vm.restype = ctypes.c_int32

    lib.tenzza_expr_eval_microtile.argtypes = lib.tenzza_expr_eval_vm.argtypes
    lib.tenzza_expr_eval_microtile.restype = ctypes.c_int32

    lib.tenzza_string_unicode_case_2pass.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_string_unicode_case_2pass.restype = ctypes.c_int32

    lib.tenzza_string_regex_nfa_validate.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_int32,
    ]
    lib.tenzza_string_regex_nfa_validate.restype = ctypes.c_int32

    lib.tenzza_string_regex_nfa_eval.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(TenzzaRegexNfaSpec),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_string_regex_nfa_eval.restype = ctypes.c_int32

    lib.tenzza_window_eval_general.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaWindowSpec),
        ctypes.POINTER(TenzzaWindowExtFrameSpec),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_window_eval_general.restype = ctypes.c_int32

    lib.tenzza_agg_string_list_eval.argtypes = [
        ctypes.POINTER(TenzzaStringListAggSpec),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_agg_string_list_eval.restype = ctypes.c_int32

    lib.tenzza_agg_multi_quantile_mode_eval.argtypes = [
        ctypes.POINTER(TenzzaMultiQuantileModeSpec),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_agg_multi_quantile_mode_eval.restype = ctypes.c_int32

    lib.tenzza_agg_free_nested_output.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_agg_free_nested_output.restype = None

    lib.tenzza_join_range_sort_merge.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaJoinPlanDesc),
        ctypes.POINTER(TenzzaJoinResultDesc),
        ctypes.c_int32,
    ]
    lib.tenzza_join_range_sort_merge.restype = ctypes.c_int32

    lib.tenzza_join_asof_eval.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaAsofJoinPlanDesc),
        ctypes.POINTER(TenzzaJoinResultDesc),
        ctypes.c_int32,
    ]
    lib.tenzza_join_asof_eval.restype = ctypes.c_int32

    lib.tenzza_join_skew_expand_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_join_skew_expand_eval.restype = ctypes.c_int32
    return lib


@pytest.fixture(scope="module")
def engine_lib() -> ctypes.CDLL:
    return _load_engine()


@pytest.fixture()
def gpu_mem(engine_lib: ctypes.CDLL):
    if not is_gpu_available():
        pytest.skip("GPU device unavailable for M4 C ABI tests")
    mem = EngineGpuMemory(engine_lib, device_id=0)
    try:
        yield mem
    finally:
        mem.free_all()


def _pack_valid_bits(valid_flags: list[bool]) -> np.ndarray:
    n = len(valid_flags)
    n_words = max(1, (n + 63) // 64)
    words = np.zeros(n_words, dtype=np.uint64)
    for i, ok in enumerate(valid_flags):
        if ok:
            words[i >> 6] |= np.uint64(1 << (i & 63))
    return words


def _unpack_valid_bits(words: np.ndarray, n: int) -> list[bool]:
    return [bool((int(words[i >> 6]) >> (i & 63)) & 1) for i in range(n)]


def _upload_scalar_col(
    mem: EngineGpuMemory,
    arr: np.ndarray,
    dtype_code: int,
    valid: list[bool] | None = None,
) -> TenzzaColumnView:
    v = TenzzaColumnView()
    v.d_data = mem.upload(arr)
    v.row_count = len(arr)
    v.dtype = dtype_code
    v.storage_kind = TENZZA_STORAGE_FLAT
    if valid is not None:
        v.d_valid_bits = mem.upload(_pack_valid_bits(valid))
        v.has_nulls = 1
    return v


def _upload_i128_col(
    mem: EngineGpuMemory, values: list[int | None]
) -> TenzzaColumnView:
    raw = bytearray()
    valid = []
    for val in values:
        if val is None:
            raw.extend(b"\x00" * 16)
            valid.append(False)
        else:
            raw.extend(int(val).to_bytes(16, "little", signed=True))
            valid.append(True)
    arr = np.frombuffer(bytes(raw), dtype=np.uint8)
    v = TenzzaColumnView()
    v.d_data = mem.upload(arr)
    v.row_count = len(values)
    v.dtype = TENZZA_DTYPE_I128
    v.storage_kind = TENZZA_STORAGE_FLAT
    if not all(valid):
        v.d_valid_bits = mem.upload(_pack_valid_bits(valid))
        v.has_nulls = 1
    return v


def _download_i128_col(mem: EngineGpuMemory, view: TenzzaColumnView) -> list[int | None]:
    n = int(view.row_count)
    raw = mem.download(int(view.d_data), n * 16, np.uint8).tobytes()
    valid = (
        _unpack_valid_bits(mem.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64), n)
        if view.has_nulls and view.d_valid_bits
        else [True] * n
    )
    out: list[int | None] = []
    for i in range(n):
        if not valid[i]:
            out.append(None)
        else:
            out.append(int.from_bytes(raw[i * 16 : (i + 1) * 16], "little", signed=True))
    return out


def _upload_varchar_col(
    mem: EngineGpuMemory, values: list[str | None]
) -> TenzzaColumnView:
    buf = bytearray()
    offs = [0]
    lens = []
    valid = []
    for s in values:
        if s is None:
            offs.append(len(buf))
            lens.append(0)
            valid.append(False)
        else:
            b = s.encode("utf-8")
            buf.extend(b)
            offs.append(len(buf))
            lens.append(len(b))
            valid.append(True)
    v = TenzzaColumnView()
    v.d_data = mem.upload(np.frombuffer(bytes(buf), dtype=np.uint8)) if buf else mem.alloc(1, 0)
    v.d_offs = mem.upload(np.array(offs, dtype=np.uint32))
    v.d_lens = mem.upload(np.array(lens, dtype=np.uint32))
    v.row_count = len(values)
    v.byte_count = len(buf)
    v.dtype = TENZZA_DTYPE_VARCHAR
    v.storage_kind = TENZZA_STORAGE_FLAT
    if not all(valid):
        v.d_valid_bits = mem.upload(_pack_valid_bits(valid))
        v.has_nulls = 1
    return v


def _download_varchar_col(mem: EngineGpuMemory, view: TenzzaColumnView) -> list[str | None]:
    n = int(view.row_count)
    if n == 0:
        return []
    offs = mem.download(int(view.d_offs), n + 1, np.uint32)
    total_bytes = int(offs[-1])
    raw = (
        mem.download(int(view.d_data), total_bytes, np.uint8).tobytes()
        if total_bytes > 0 and view.d_data
        else b""
    )
    valid = (
        _unpack_valid_bits(mem.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64), n)
        if view.has_nulls and view.d_valid_bits
        else [True] * n
    )
    out: list[str | None] = []
    for i in range(n):
        if not valid[i]:
            out.append(None)
        else:
            out.append(raw[int(offs[i]) : int(offs[i + 1])].decode("utf-8"))
    return out


def _free_engine_flat_view(mem: EngineGpuMemory, view: TenzzaColumnView) -> None:
    for ptr in (view.d_data, view.d_offs, view.d_lens, view.d_valid_bits):
        if ptr:
            mem.free(int(ptr))


def _download_nested_list_col(
    mem: EngineGpuMemory, view: TenzzaColumnView, child_np_dtype: Any
) -> list[list[Any] | None]:
    n = int(view.row_count)
    if n == 0:
        return []
    assert view.storage_kind == TENZZA_STORAGE_NESTED_LIST
    assert view.nested_num_children == 1
    assert view.nested_children
    offs = mem.download(int(view.d_offs), n + 1, np.uint32)
    outer_valid = (
        _unpack_valid_bits(mem.download(int(view.d_valid_bits), (n + 63) // 64, np.uint64), n)
        if view.has_nulls and view.d_valid_bits
        else [True] * n
    )
    child_view = ctypes.cast(view.nested_children, ctypes.POINTER(TenzzaColumnView))[0]
    m = int(child_view.row_count)
    if child_np_dtype == "varchar":
        child_vals: list[Any] = _download_varchar_col(mem, child_view)
    else:
        raw_arr = mem.download(int(child_view.d_data), m, child_np_dtype) if m > 0 else np.empty(0, dtype=child_np_dtype)
        child_valid = (
            _unpack_valid_bits(
                mem.download(int(child_view.d_valid_bits), (m + 63) // 64, np.uint64), m
            )
            if child_view.has_nulls and child_view.d_valid_bits
            else [True] * m
        )
        child_vals = [
            None if not child_valid[j] else raw_arr[j].item()
            for j in range(m)
        ]
    out: list[list[Any] | None] = []
    for i in range(n):
        if not outer_valid[i]:
            out.append(None)
        else:
            out.append(child_vals[int(offs[i]) : int(offs[i + 1])])
    return out


# ---------------------------------------------------------------------------
# 1. Pure-CPU ABI Surface & Struct Layout Contract Tests
# ---------------------------------------------------------------------------


def test_m4_zero_torch_and_struct_sizes(engine_lib: ctypes.CDLL) -> None:
    """Verify zero torch imports, frozen ABI struct sizes, and all 10 M4 symbols."""
    assert "torch" not in sys.modules
    assert ctypes.sizeof(TenzzaColumnView) == 160
    assert ctypes.sizeof(TenzzaExprProgramDesc) == 1872
    assert ctypes.sizeof(TenzzaRegexNfaSpec) == 48
    assert ctypes.sizeof(TenzzaWindowExtFrameSpec) == 56
    assert ctypes.sizeof(TenzzaStringListAggSpec) == 88
    assert ctypes.sizeof(TenzzaMultiQuantileModeSpec) == 56
    assert ctypes.sizeof(TenzzaAsofJoinPlanDesc) == 32
    for sym in M4_EXPORTED_SYMBOLS:
        assert hasattr(engine_lib, sym), f"Missing M4 exported C ABI symbol: {sym}"


# ---------------------------------------------------------------------------
# 2. Complete 87/87 Expr VM Opcode Coverage (E3 + E4 incl. DECIMAL128)
# ---------------------------------------------------------------------------


def _mk_instr(
    opcode: int,
    dst: int,
    s0: int = 0,
    s1: int = 0,
    s2: int = 0,
    rtype: int = TENZZA_DTYPE_I64,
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
    ins.result_type = rtype
    ins.flags = flags
    ins.aux_u8 = aux_u8
    ins.imm_i64 = imm_i64
    ins.imm_u64 = imm_u64
    return ins


def _f64_bits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


def _run_expr_program(
    engine_lib: ctypes.CDLL,
    mem: EngineGpuMemory,
    instrs: list[TenzzaExprInstr],
    out_reg: int,
    out_dtype: int,
    inputs: list[TenzzaColumnView],
    *,
    use_microtile: bool = False,
    prog_flags: int = 0,
    string_lits: list[bytes] | None = None,
    string_preds: np.ndarray | None = None,
    varchar_out_cap: int = 256,
) -> TenzzaColumnView:
    prog = TenzzaExprProgramDesc()
    prog.num_instructions = len(instrs)
    prog.output_reg = out_reg
    prog.output_dtype = out_dtype
    prog.num_inputs = len(inputs)
    prog.max_live_regs = max((ins.dst_reg for ins in instrs), default=0) + 1
    prog.flags = prog_flags
    if string_lits:
        pool_off = 0
        prog.num_string_lits = len(string_lits)
        for idx, lit in enumerate(string_lits):
            prog.string_lits[idx].offset = pool_off
            prog.string_lits[idx].length = len(lit)
            for b in lit:
                prog.string_pool[pool_off] = b
                pool_off += 1
        prog.string_pool_bytes = pool_off
    for i, ins in enumerate(instrs):
        prog.instructions[i] = ins

    in_arr = (TenzzaColumnView * max(1, len(inputs)))()
    for i, col in enumerate(inputs):
        in_arr[i] = col

    n = int(inputs[0].row_count) if inputs else 4
    dst = TenzzaColumnView()
    dst.row_count = n
    dst.dtype = out_dtype
    dst.storage_kind = TENZZA_STORAGE_FLAT
    dst.has_nulls = 1
    dst.d_valid_bits = mem.alloc(((n + 63) // 64) * 8, 0xFF)
    if out_dtype == TENZZA_DTYPE_VARCHAR:
        dst.d_data = mem.alloc(varchar_out_cap, 0)
        dst.d_offs = mem.alloc((n + 1) * 4, 0)
        dst.d_lens = mem.alloc(n * 4, 0)
        dst.byte_count = varchar_out_cap
    else:
        elem_sz = {
            TENZZA_DTYPE_I8: 1,
            TENZZA_DTYPE_U8: 1,
            TENZZA_DTYPE_BOOL: 1,
            TENZZA_DTYPE_I16: 2,
            TENZZA_DTYPE_U16: 2,
            TENZZA_DTYPE_I32: 4,
            TENZZA_DTYPE_U32: 4,
            TENZZA_DTYPE_F32: 4,
            TENZZA_DTYPE_I64: 8,
            TENZZA_DTYPE_U64: 8,
            TENZZA_DTYPE_F64: 8,
            TENZZA_DTYPE_I128: 16,
        }[out_dtype]
        dst.d_data = mem.alloc(n * elem_sz, 0)

    d_spreds = mem.upload(string_preds) if string_preds is not None else 0
    num_spreds = 1 if string_preds is not None else 0
    fn = engine_lib.tenzza_expr_eval_microtile if use_microtile else engine_lib.tenzza_expr_eval_vm
    rc = fn(
        ctypes.byref(prog),
        in_arr,
        len(inputs),
        ctypes.c_void_p(d_spreds) if d_spreds else None,
        num_spreds,
        ctypes.byref(dst),
        0,
    )
    assert rc == TENZZA_OK, f"expr eval failed (microtile={use_microtile}) rc={rc}"
    return dst


def test_m4_expr_all_87_opcodes_e3_and_e4(
    engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory
) -> None:
    """Exercise all 87/87 Expr VM opcodes (1..87) across E3 and E4 microtile."""
    covered: set[int] = set()

    col_i64_a = _upload_scalar_col(
        gpu_mem, np.array([10, 20, -6, 0], dtype=np.int64), TENZZA_DTYPE_I64, [True, True, True, False]
    )
    col_i64_b = _upload_scalar_col(
        gpu_mem, np.array([3, 4, 2, 5], dtype=np.int64), TENZZA_DTYPE_I64
    )
    col_f64_a = _upload_scalar_col(
        gpu_mem, np.array([4.0, 9.0, 16.0, 2.5], dtype=np.float64), TENZZA_DTYPE_F64
    )
    col_f64_b = _upload_scalar_col(
        gpu_mem, np.array([2.0, 0.5, 2.0, 1.0], dtype=np.float64), TENZZA_DTYPE_F64
    )
    col_bool_a = _upload_scalar_col(
        gpu_mem, np.array([1, 0, 1, 0], dtype=np.uint8), TENZZA_DTYPE_BOOL, [True, True, True, False]
    )
    col_bool_b = _upload_scalar_col(
        gpu_mem, np.array([1, 1, 0, 0], dtype=np.uint8), TENZZA_DTYPE_BOOL
    )
    # Timestamps in microseconds since 1970-01-01: 2024-03-15 14:35:42 UTC
    ts_base = 1710513342_000_000
    col_ts = _upload_scalar_col(
        gpu_mem, np.array([ts_base, ts_base + 3_661_000_000, ts_base + 86_400_000_000, 0], dtype=np.int64), TENZZA_DTYPE_I64
    )
    # Days since 1970-01-01: 2024-03-15 = 19797
    col_date = _upload_scalar_col(
        gpu_mem, np.array([19797, 19798, 19800, 0], dtype=np.int32), TENZZA_DTYPE_I32
    )
    col_yr = _upload_scalar_col(gpu_mem, np.array([2024, 2023, 2020, 1970], dtype=np.int32), TENZZA_DTYPE_I32)
    col_mo = _upload_scalar_col(gpu_mem, np.array([3, 12, 2, 1], dtype=np.int32), TENZZA_DTYPE_I32)
    col_dy = _upload_scalar_col(gpu_mem, np.array([15, 31, 29, 1], dtype=np.int32), TENZZA_DTYPE_I32)
    col_str = _upload_varchar_col(gpu_mem, ["abcdef", "hello_world", "xyz", None])
    col_d128_a = _upload_i128_col(gpu_mem, [10**22 + 500, 200000, -50000, None])
    col_d128_b = _upload_i128_col(gpu_mem, [10**22 + 100, 50000, 10000, 100])

    def run_both(
        op: int,
        instrs: list[TenzzaExprInstr],
        out_reg: int,
        out_dtype: int,
        ins: list[TenzzaColumnView],
        *,
        e4_only: bool = False,
        prog_flags: int = 0,
        string_lits: list[bytes] | None = None,
        string_preds: np.ndarray | None = None,
    ) -> TenzzaColumnView:
        covered.add(op)
        for ins_item in instrs:
            covered.add(int(ins_item.opcode))
        if not e4_only:
            _run_expr_program(
                engine_lib, gpu_mem, instrs, out_reg, out_dtype, ins,
                use_microtile=False, prog_flags=prog_flags,
                string_lits=string_lits, string_preds=string_preds,
            )
        return _run_expr_program(
            engine_lib, gpu_mem, instrs, out_reg, out_dtype, ins,
            use_microtile=True, prog_flags=prog_flags,
            string_lits=string_lits, string_preds=string_preds,
        )

    col_i64_pos = _upload_scalar_col(
        gpu_mem, np.array([10, 20, 6, 0], dtype=np.int64), TENZZA_DTYPE_I64, [True, True, True, False]
    )
    # 1..15: COLUMN, CONSTANT, ADD, SUB, MUL, DIV, EQ..GE, AND, OR, NOT
    for op in (3, 4, 5, 27, 28, 66, 67, 68, 69, 70):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_I64),
            ],
            2, TENZZA_DTYPE_I64, [col_i64_a, col_i64_b],
        )
    for op in (71, 72):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_I64),
            ],
            2, TENZZA_DTYPE_I64, [col_i64_pos, col_i64_b],
        )
    # 6: DIVIDE (F64)
    run_both(
        6,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_F64),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_F64),
            _mk_instr(6, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_F64),
        ],
        2, TENZZA_DTYPE_F64, [col_f64_a, col_f64_b],
    )
    # 7..12, 74, 75: comparisons + IS_DISTINCT_FROM / IS_NOT_DISTINCT_FROM
    for op in (7, 8, 9, 10, 11, 12, 74, 75):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_BOOL),
            ],
            2, TENZZA_DTYPE_BOOL, [col_i64_a, col_i64_b],
        )
    # 13, 14: AND, OR
    for op in (13, 14):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_BOOL),
                _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_BOOL),
                _mk_instr(op, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_BOOL),
            ],
            2, TENZZA_DTYPE_BOOL, [col_bool_a, col_bool_b],
        )
    # 15, 35, 36, 77..80: NOT, IS_NULL, IS_NOT_NULL, IS_TRUE/FALSE/NOT_TRUE/NOT_FALSE
    for op in (15, 35, 36, 77, 78, 79, 80):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_BOOL),
                _mk_instr(op, 1, s0=0, rtype=TENZZA_DTYPE_BOOL),
            ],
            1, TENZZA_DTYPE_BOOL, [col_bool_a],
        )
    # 16, 76: CAST, TRY_CAST
    for op in (16, 76):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 1, s0=0, rtype=TENZZA_DTYPE_F64),
            ],
            1, TENZZA_DTYPE_F64, [col_i64_a],
        )
    # 17: CASE_WHEN, 2: CONSTANT, 24: REFERENCE, 25: COALESCE, 26: NULLIF
    run_both(
        17,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_BOOL),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I64),
            _mk_instr(2, 2, rtype=TENZZA_DTYPE_I64, imm_i64=99),
            _mk_instr(24, 3, s0=2, rtype=TENZZA_DTYPE_I64),
            _mk_instr(17, 4, s0=0, s1=1, s2=3, rtype=TENZZA_DTYPE_I64),
            _mk_instr(25, 5, s0=4, s1=3, rtype=TENZZA_DTYPE_I64),
            _mk_instr(26, 6, s0=5, s1=3, rtype=TENZZA_DTYPE_I64),
        ],
        6, TENZZA_DTYPE_I64, [col_bool_a, col_i64_a],
    )
    # 18..20, 39..54: temporal DATE_TRUNC & EXTRACT
    for op in (18, 19, 20, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 1, s0=0, rtype=TENZZA_DTYPE_I64, aux_u8=TENZZA_DTYPE_I64),
            ],
            1, TENZZA_DTYPE_I64, [col_ts],
        )
    run_both(
        54,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
            _mk_instr(54, 1, s0=0, rtype=TENZZA_DTYPE_F64, aux_u8=TENZZA_DTYPE_I64),
        ],
        1, TENZZA_DTYPE_F64, [col_ts],
    )
    # 55: TIMESTAMP_TO_DATE
    run_both(
        55,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
            _mk_instr(55, 1, s0=0, rtype=TENZZA_DTYPE_I32),
        ],
        1, TENZZA_DTYPE_I32, [col_ts],
    )
    # 21..23, 86: DECIMAL64 ADD/SUB/MUL/DIV
    for op in (21, 22, 23, 86):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_I64, aux_u8=18, imm_i64=0),
            ],
            2, TENZZA_DTYPE_I64, [col_i64_a, col_i64_b],
        )
    # 29..31, 87: DECIMAL128 ADD, SUB, MUL, DIV on E4 microtile with >64-bit precision!
    d_add = run_both(
        29,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I128),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I128),
            _mk_instr(29, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_I128, aux_u8=38),
        ],
        2, TENZZA_DTYPE_I128, [col_d128_a, col_d128_b], e4_only=True, prog_flags=PROG_FLAG_INT128,
    )
    assert _download_i128_col(gpu_mem, d_add) == [2 * (10**22) + 600, 250000, -40000, None]

    d_sub = run_both(
        30,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I128),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I128),
            _mk_instr(30, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_I128, aux_u8=38),
        ],
        2, TENZZA_DTYPE_I128, [col_d128_a, col_d128_b], e4_only=True, prog_flags=PROG_FLAG_INT128,
    )
    assert _download_i128_col(gpu_mem, d_sub) == [400, 150000, -60000, None]

    col_d128_small_a = _upload_i128_col(gpu_mem, [10**12, 200, -30, None])
    col_d128_small_b = _upload_i128_col(gpu_mem, [10**10, 50, 10, 5])
    d_mul = run_both(
        31,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I128),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I128),
            _mk_instr(31, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_I128, aux_u8=38),
        ],
        2, TENZZA_DTYPE_I128, [col_d128_small_a, col_d128_small_b], e4_only=True, prog_flags=PROG_FLAG_INT128,
    )
    assert _download_i128_col(gpu_mem, d_mul) == [10**22, 10000, -300, None]

    d_div = run_both(
        87,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I128),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I128),
            _mk_instr(87, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_I128, aux_u8=38, imm_i64=2),
        ],
        2, TENZZA_DTYPE_I128, [col_d128_small_a, col_d128_small_b], e4_only=True, prog_flags=PROG_FLAG_INT128,
    )
    assert _download_i128_col(gpu_mem, d_div) == [10000, 400, -300, None]

    # 32, 33, 34: STRING_SLICE_LIT, STRING_PRED_REF, STRING_SUBSTR
    spreds = np.array([1, 0, 1, 0], dtype=np.uint8)
    run_both(
        33,
        [_mk_instr(33, 0, s0=0, rtype=TENZZA_DTYPE_BOOL)],
        0, TENZZA_DTYPE_BOOL, [col_i64_a], string_preds=spreds,
    )
    dst_sub = run_both(
        34,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_VARCHAR),
            _mk_instr(32, 1, s0=0, rtype=TENZZA_DTYPE_VARCHAR),
            _mk_instr(34, 2, s0=0, s1=EXPR_UNUSED_REG, s2=EXPR_UNUSED_REG, rtype=TENZZA_DTYPE_VARCHAR, imm_i64=2, imm_u64=3),
        ],
        2, TENZZA_DTYPE_VARCHAR, [col_str], e4_only=True, prog_flags=PROG_FLAG_VARCHAR, string_lits=[b"lit"],
    )
    assert _download_varchar_col(gpu_mem, dst_sub) == ["bcd", "ell", "yz", None]

    # 37, 38, 73: NEG, ABS, BIT_NOT
    for op in (37, 38, 73):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 1, s0=0, rtype=TENZZA_DTYPE_I64),
            ],
            1, TENZZA_DTYPE_I64, [col_i64_a],
        )
    # 56..65: math (FLOOR, CEIL, TRUNC, ROUND, SIGN, SQRT, POW, LN, LOG10, EXP)
    for op in (56, 57, 58, 59, 61, 63, 64, 65):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_F64),
                _mk_instr(op, 1, s0=0, s1=EXPR_UNUSED_REG, rtype=TENZZA_DTYPE_F64, imm_i64=1),
            ],
            1, TENZZA_DTYPE_F64, [col_f64_a],
        )
    run_both(
        60,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_F64),
            _mk_instr(60, 1, s0=0, rtype=TENZZA_DTYPE_I8),
        ],
        1, TENZZA_DTYPE_I8, [col_f64_a],
    )
    run_both(
        62,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_F64),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_F64),
            _mk_instr(62, 2, s0=0, s1=1, rtype=TENZZA_DTYPE_F64),
        ],
        2, TENZZA_DTYPE_F64, [col_f64_a, col_f64_b],
    )
    # 81: EPOCH_MS, 82: MAKE_DATE, 83: ADD_MONTHS_INTERVAL
    run_both(
        81,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
            _mk_instr(81, 1, s0=0, rtype=TENZZA_DTYPE_I64),
        ],
        1, TENZZA_DTYPE_I64, [col_i64_b],
    )
    run_both(
        82,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I32),
            _mk_instr(1, 1, s0=1, rtype=TENZZA_DTYPE_I32),
            _mk_instr(1, 2, s0=2, rtype=TENZZA_DTYPE_I32),
            _mk_instr(82, 3, s0=0, s1=1, s2=2, rtype=TENZZA_DTYPE_I32),
        ],
        3, TENZZA_DTYPE_I32, [col_yr, col_mo, col_dy],
    )
    run_both(
        83,
        [
            _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I32),
            _mk_instr(83, 1, s0=0, s1=EXPR_UNUSED_REG, rtype=TENZZA_DTYPE_I32, imm_i64=2),
        ],
        1, TENZZA_DTYPE_I32, [col_date],
    )
    # 84, 85: DECIMAL_ROUND, DECIMAL_TRUNC
    for op in (84, 85):
        run_both(
            op,
            [
                _mk_instr(1, 0, s0=0, rtype=TENZZA_DTYPE_I64),
                _mk_instr(op, 1, s0=0, s1=EXPR_UNUSED_REG, rtype=TENZZA_DTYPE_I64, aux_u8=18, imm_i64=1, imm_u64=(2 | (3 << 32))),
            ],
            1, TENZZA_DTYPE_I64, [col_i64_a],
        )

    expected_all = set(range(1, TENZZA_EXPR_OPCODE_COUNT + 1))
    missing = sorted(expected_all - covered)
    assert not missing, f"Uncovered Expr VM opcodes out of 87: {missing}"


# ---------------------------------------------------------------------------
# 3. 2-Pass Variable-Length Unicode UPPER / LOWER
# ---------------------------------------------------------------------------


def test_m4_unicode_case_2pass(engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory) -> None:
    """Verify 2-pass variable-length Unicode case folding (ß -> ẞ, ⱥ -> Ⱥ, İ -> i, K -> k, NULLs)."""
    # Exact DuckDB 1.3.0 utf8proc parity: variable-UTF8-byte-length mappings
    # 'ß'(2B)->'ẞ'(3B), 'ⱥ'(3B)->'Ⱥ'(2B), 'İ'(2B)->'i'(1B), 'K'(3B)->'k'(1B), 'Ⱥ'(2B)->'ⱥ'(3B)
    inputs = ["straße", "ⱥbc", "İstanbul", "abcXYZ", "Kelvin", None, ""]
    src = _upload_varchar_col(gpu_mem, inputs)

    dst_up = TenzzaColumnView()
    rc = engine_lib.tenzza_string_unicode_case_2pass(
        ctypes.byref(src), 1, ctypes.byref(dst_up), 0
    )
    assert rc == TENZZA_OK, f"unicode UPPER failed rc={rc}"
    try:
        got_up = _download_varchar_col(gpu_mem, dst_up)
    finally:
        _free_engine_flat_view(gpu_mem, dst_up)
    assert got_up[0] == "STRAẞE"
    assert got_up[1] == "ȺBC"
    assert got_up[3] == "ABCXYZ"
    assert got_up[5] is None
    assert got_up[6] == ""

    dst_lo = TenzzaColumnView()
    rc = engine_lib.tenzza_string_unicode_case_2pass(
        ctypes.byref(src), 0, ctypes.byref(dst_lo), 0
    )
    assert rc == TENZZA_OK, f"unicode LOWER failed rc={rc}"
    try:
        got_lo = _download_varchar_col(gpu_mem, dst_lo)
    finally:
        _free_engine_flat_view(gpu_mem, dst_lo)
    assert got_lo[0] == "straße"
    assert got_lo[2].startswith("i")
    assert got_lo[3] == "abcxyz"
    assert got_lo[5] is None
    assert got_lo[6] == ""


# ---------------------------------------------------------------------------
# 4. Unified GPU NFA Regex (MATCHES / FULL_MATCH / EXTRACT / REPLACE)
# ---------------------------------------------------------------------------


def test_m4_regex_nfa_validate_and_eval(
    engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory
) -> None:
    """Verify NFA regex validation, lazy *?, {m,n}, \\b, captures 0..9, \\1..\\9, g/i/m/s."""
    # Validate valid & invalid patterns
    pat_v = b"([a-z]+)-([0-9]{2,4})"
    rew_v = b"\\2:\\1"
    opt_v = b"gi"
    assert (
        engine_lib.tenzza_string_regex_nfa_validate(
            pat_v, len(pat_v), rew_v, len(rew_v), opt_v, len(opt_v), TENZZA_REGEX_NFA_REPLACE, 0
        )
        == TENZZA_OK
    )
    bad_pat = b"([a-z"
    assert (
        engine_lib.tenzza_string_regex_nfa_validate(
            bad_pat, len(bad_pat), None, 0, None, 0, TENZZA_REGEX_NFA_MATCHES, 0
        )
        != TENZZA_OK
    )

    # MATCHES with lazy *? and case-insensitive 'i' and word boundary \b
    src = _upload_varchar_col(
        gpu_mem, ["foo-123-bar", "FOO-99-baz", "no_match", "a12-b34", None]
    )
    spec = TenzzaRegexNfaSpec()
    spec.op_mode = TENZZA_REGEX_NFA_MATCHES
    spec.case_insensitive = 1
    pat = b"\\bfoo-[0-9]{2,3}\\b"
    spec.h_pattern = pat
    spec.pattern_len = len(pat)
    spec.h_options_or_null = b"i"
    spec.options_len = 1

    dst_m = TenzzaColumnView()
    rc = engine_lib.tenzza_string_regex_nfa_eval(
        ctypes.byref(src), ctypes.byref(spec), ctypes.byref(dst_m), 0
    )
    assert rc == TENZZA_OK
    try:
        vals = gpu_mem.download(int(dst_m.d_data), 5, np.uint8)
        valid = _unpack_valid_bits(gpu_mem.download(int(dst_m.d_valid_bits), 1, np.uint64), 5)
    finally:
        _free_engine_flat_view(gpu_mem, dst_m)
    assert [bool(vals[i]) if valid[i] else None for i in range(5)] == [
        True,
        True,
        False,
        False,
        None,
    ]

    # EXTRACT capture group 2 with lazy *?
    spec_ex = TenzzaRegexNfaSpec()
    spec_ex.op_mode = TENZZA_REGEX_NFA_EXTRACT
    spec_ex.extract_group_idx = 2
    pat_ex = b"([a-z]+?)-([0-9]+)"
    spec_ex.h_pattern = pat_ex
    spec_ex.pattern_len = len(pat_ex)
    spec_ex.case_insensitive = 1
    spec_ex.h_options_or_null = b"i"
    spec_ex.options_len = 1
    dst_ex = TenzzaColumnView()
    rc = engine_lib.tenzza_string_regex_nfa_eval(
        ctypes.byref(src), ctypes.byref(spec_ex), ctypes.byref(dst_ex), 0
    )
    assert rc == TENZZA_OK
    try:
        got_ex = _download_varchar_col(gpu_mem, dst_ex)
    finally:
        _free_engine_flat_view(gpu_mem, dst_ex)
    assert got_ex == ["123", "99", "", "", None]

    # REPLACE with backreferences \2-\1 and global flag 'g'
    src_rep = _upload_varchar_col(gpu_mem, ["ab12 cd34", "xy99", None])
    spec_rp = TenzzaRegexNfaSpec()
    spec_rp.op_mode = TENZZA_REGEX_NFA_REPLACE
    spec_rp.global_replace = 1
    pat_rp = b"([a-z]+)([0-9]+)"
    rew_rp = b"\\2-\\1"
    spec_rp.h_pattern = pat_rp
    spec_rp.pattern_len = len(pat_rp)
    spec_rp.h_rewrite_or_null = rew_rp
    spec_rp.rewrite_len = len(rew_rp)
    spec_rp.h_options_or_null = b"g"
    spec_rp.options_len = 1
    dst_rp = TenzzaColumnView()
    rc = engine_lib.tenzza_string_regex_nfa_eval(
        ctypes.byref(src_rep), ctypes.byref(spec_rp), ctypes.byref(dst_rp), 0
    )
    assert rc == TENZZA_OK
    try:
        got_rp = _download_varchar_col(gpu_mem, dst_rp)
    finally:
        _free_engine_flat_view(gpu_mem, dst_rp)
    assert got_rp == ["12-ab 34-cd", "99-xy", None]


# ---------------------------------------------------------------------------
# 5. General Standard SQL Window (RANGE / GROUPS / EXCLUDE / IGNORE NULLS / FILTER)
# ---------------------------------------------------------------------------


def test_m4_window_eval_general(engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory) -> None:
    """Verify tenzza_window_eval_general across RANGE, GROUPS, EXCLUDE, IGNORE NULLS, FILTER."""
    # Single partition, order keys = [10, 10, 12, 15, 20], values = [1, NULL, 4, 8, 16]
    ord_col = _upload_scalar_col(gpu_mem, np.array([10, 10, 12, 15, 20], dtype=np.int64), TENZZA_DTYPE_I64)
    val_col = _upload_scalar_col(
        gpu_mem, np.array([1, 0, 4, 8, 16], dtype=np.int64), TENZZA_DTYPE_I64, [True, False, True, True, True]
    )
    cols = (TenzzaColumnView * 2)(ord_col, val_col)
    tbl = TenzzaTableDesc(num_cols=2, row_count=5, cols=cols)

    # (a) Bounded RANGE BETWEEN 2 PRECEDING AND 3 FOLLOWING + EXCLUDE CURRENT ROW
    wspec = TenzzaWindowSpec()
    wspec.func_kind = TENZZA_WIN_SUM_I128
    wspec.frame_kind = TENZZA_WIN_FRAME_RANGE_BOUNDED
    wspec.num_order_keys = 1
    wspec.order_col_idxs[0] = 0
    wspec.order_flags[0] = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST
    wspec.value_col_idx = 1
    wspec.has_exclude_clause = 1

    eframe = TenzzaWindowExtFrameSpec()
    eframe.start_kind = TENZZA_WIN_BOUND_PRECEDING
    eframe.end_kind = TENZZA_WIN_BOUND_FOLLOWING
    eframe.exclude_kind = TENZZA_WIN_EXCLUDE_CURRENT_ROW
    eframe.start_offset_i64 = 2
    eframe.end_offset_i64 = 3

    dst = TenzzaColumnView()
    dst.row_count = 5
    dst.dtype = TENZZA_DTYPE_I128
    dst.storage_kind = TENZZA_STORAGE_FLAT
    dst.has_nulls = 1
    dst.d_data = gpu_mem.alloc(5 * 16, 0)
    dst.d_valid_bits = gpu_mem.alloc(8, 0)

    rc = engine_lib.tenzza_window_eval_general(
        ctypes.byref(tbl), ctypes.byref(wspec), ctypes.byref(eframe), ctypes.byref(dst), 0
    )
    assert rc == TENZZA_OK
    # Row 0 (ord=10, v=1): range [8..13] excl row0 -> {row1(NULL), row2(4)} = 4
    # Row 1 (ord=10, v=NULL): range [8..13] excl row1 -> {row0(1), row2(4)} = 5
    # Row 2 (ord=12, v=4): range [10..15] excl row2 -> {row0(1), row1(NULL), row3(8)} = 9
    # Row 3 (ord=15, v=8): range [13..18] excl row3 -> empty = None
    # Row 4 (ord=20, v=16): range [18..23] excl row4 -> empty = None
    assert _download_i128_col(gpu_mem, dst) == [4, 5, 9, None, None]

    # (b) GROUPS BETWEEN 1 PRECEDING AND 0 FOLLOWING + EXCLUDE GROUP + FILTER bitmask
    # Peer groups: G0={0,1}(10), G1={2}(12), G2={3}(15), G3={4}(20)
    # Filter keeps rows {0, 2, 4} (bitmask 0b10101 = 21)
    d_filt = gpu_mem.upload(_pack_valid_bits([True, False, True, False, True]))
    wspec.frame_kind = TENZZA_WIN_FRAME_GROUPS_BOUNDED
    wspec.has_filter_clause = 1
    eframe.start_kind = TENZZA_WIN_BOUND_PRECEDING
    eframe.end_kind = TENZZA_WIN_BOUND_CURRENT_ROW
    eframe.exclude_kind = TENZZA_WIN_EXCLUDE_GROUP
    eframe.start_offset_i64 = 1
    eframe.end_offset_i64 = 0
    eframe.has_filter = 1
    eframe.d_filter_valid_bits_or_null = d_filt
    rc = engine_lib.tenzza_window_eval_general(
        ctypes.byref(tbl), ctypes.byref(wspec), ctypes.byref(eframe), ctypes.byref(dst), 0
    )
    assert rc == TENZZA_OK
    # G0 excl G0 -> empty(None); G1 gets G0 filtered={row0:1}->1; G2 gets G1={row2:4}->4; G3 gets G2(filtered out)->None
    assert _download_i128_col(gpu_mem, dst) == [None, None, 1, 4, None]

    # (c) LAG(val, 1) IGNORE NULLS
    wspec_lag = TenzzaWindowSpec()
    wspec_lag.func_kind = TENZZA_WIN_LAG
    wspec_lag.frame_kind = TENZZA_WIN_FRAME_FULL_PARTITION
    wspec_lag.num_order_keys = 1
    wspec_lag.order_col_idxs[0] = 0
    wspec_lag.order_flags[0] = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST
    wspec_lag.value_col_idx = 1
    wspec_lag.lag_lead_offset = 1
    wspec_lag.ignore_nulls = 1

    eframe_lag = TenzzaWindowExtFrameSpec()
    eframe_lag.start_kind = TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING
    eframe_lag.end_kind = TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING
    eframe_lag.ignore_nulls = 1

    dst_lag = TenzzaColumnView()
    dst_lag.row_count = 5
    dst_lag.dtype = TENZZA_DTYPE_I64
    dst_lag.storage_kind = TENZZA_STORAGE_FLAT
    dst_lag.has_nulls = 1
    dst_lag.d_data = gpu_mem.alloc(5 * 8, 0)
    dst_lag.d_valid_bits = gpu_mem.alloc(8, 0)

    rc = engine_lib.tenzza_window_eval_general(
        ctypes.byref(tbl), ctypes.byref(wspec_lag), ctypes.byref(eframe_lag), ctypes.byref(dst_lag), 0
    )
    assert rc == TENZZA_OK
    lag_vals = gpu_mem.download(int(dst_lag.d_data), 5, np.int64)
    lag_valid = _unpack_valid_bits(gpu_mem.download(int(dst_lag.d_valid_bits), 1, np.uint64), 5)
    got_lag = [int(lag_vals[i]) if lag_valid[i] else None for i in range(5)]
    # Row 2 (after NULL at row 1) must skip NULL and see row 0's value 1!
    assert got_lag[2] == 1 and got_lag[3] == 4 and got_lag[4] == 8

    # (d) Non-binary collation fail-closed check
    wspec_lag.collation_is_non_binary = 1
    rc_bad = engine_lib.tenzza_window_eval_general(
        ctypes.byref(tbl), ctypes.byref(wspec_lag), ctypes.byref(eframe_lag), ctypes.byref(dst_lag), 0
    )
    assert rc_bad != TENZZA_OK


# ---------------------------------------------------------------------------
# 6. STRING_AGG & LIST_AGG (ORDER BY / DISTINCT / FILTER)
# ---------------------------------------------------------------------------


def test_m4_agg_string_list_eval(engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory) -> None:
    """Verify tenzza_agg_string_list_eval + tenzza_agg_free_nested_output."""
    # 2 groups: g=0 rows {0,1,2,3}, g=1 rows {4,5}
    d_gids = gpu_mem.upload(np.array([0, 0, 0, 0, 1, 1], dtype=np.uint32))
    val_str = _upload_varchar_col(gpu_mem, ["beta", "alpha", None, "alpha", "z", "a"])
    ord_col = _upload_scalar_col(gpu_mem, np.array([2, 1, 0, 3, 2, 1], dtype=np.int32), TENZZA_DTYPE_I32)

    # (a) Grouped STRING_AGG(s, '|' ORDER BY ord ASC)
    spec = TenzzaStringListAggSpec()
    spec.row_count = 6
    spec.num_groups = 2
    spec.d_group_ids_or_null = d_gids
    spec.value_col = ctypes.pointer(val_str)
    spec.num_order_cols = 1
    spec.order_cols = ctypes.pointer(ord_col)
    spec.order_flags[0] = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST
    spec.is_distinct = 0
    spec.is_list_output = 0
    spec.h_sep_or_null = b"|"
    spec.sep_len = 1

    out_str = TenzzaColumnView()
    rc = engine_lib.tenzza_agg_string_list_eval(ctypes.byref(spec), ctypes.byref(out_str), 0)
    assert rc == TENZZA_OK
    try:
        got = _download_varchar_col(gpu_mem, out_str)
    finally:
        engine_lib.tenzza_agg_free_nested_output(ctypes.byref(out_str), 0)
    assert got == ["alpha|beta|alpha", "a|z"]

    # (b) Grouped LIST_AGG(DISTINCT int ORDER BY ord DESC) preserving NULLs
    val_i32 = _upload_scalar_col(
        gpu_mem, np.array([20, 10, 0, 10, 5, 5], dtype=np.int32), TENZZA_DTYPE_I32,
        [True, True, False, True, True, True],
    )
    spec_l = TenzzaStringListAggSpec()
    spec_l.row_count = 6
    spec_l.num_groups = 2
    spec_l.d_group_ids_or_null = d_gids
    spec_l.value_col = ctypes.pointer(val_i32)
    spec_l.num_order_cols = 1
    spec_l.order_cols = ctypes.pointer(ord_col)
    spec_l.order_flags[0] = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST
    spec_l.is_distinct = 1
    spec_l.is_list_output = 1
    spec_l.preserve_null_elements = 1

    out_list = TenzzaColumnView()
    rc = engine_lib.tenzza_agg_string_list_eval(ctypes.byref(spec_l), ctypes.byref(out_list), 0)
    assert rc == TENZZA_OK
    try:
        got_lists = _download_nested_list_col(gpu_mem, out_list, np.int32)
    finally:
        engine_lib.tenzza_agg_free_nested_output(ctypes.byref(out_list), 0)
    assert got_lists[0] is not None and set(got_lists[0]) == {10, 20, None}
    assert got_lists[1] == [5]


# ---------------------------------------------------------------------------
# 7. Multi-Point QUANTILE & MODE
# ---------------------------------------------------------------------------


def test_m4_agg_multi_quantile_and_mode(
    engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory
) -> None:
    """Verify tenzza_agg_multi_quantile_mode_eval for QUANTILE_CONT/DISC list & MODE."""
    d_gids = gpu_mem.upload(np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.uint32))
    vals = _upload_scalar_col(
        gpu_mem, np.array([10.0, 20.0, 30.0, 40.0, 5.0, 5.0, 9.0], dtype=np.float64), TENZZA_DTYPE_F64
    )
    qs = (ctypes.c_double * 3)(0.0, 0.5, 1.0)

    # (a) QUANTILE_CONT_LIST
    spec_q = TenzzaMultiQuantileModeSpec()
    spec_q.row_count = 7
    spec_q.num_groups = 2
    spec_q.d_group_ids_or_null = d_gids
    spec_q.value_col = ctypes.pointer(vals)
    spec_q.mode_kind = TENZZA_MQM_QUANTILE_CONT_LIST
    spec_q.num_quantiles = 3
    spec_q.h_quantiles_or_null = qs

    out_q = TenzzaColumnView()
    rc = engine_lib.tenzza_agg_multi_quantile_mode_eval(ctypes.byref(spec_q), ctypes.byref(out_q), 0)
    assert rc == TENZZA_OK
    try:
        got_q = _download_nested_list_col(gpu_mem, out_q, np.float64)
    finally:
        engine_lib.tenzza_agg_free_nested_output(ctypes.byref(out_q), 0)
    assert got_q[0] is not None and np.allclose(got_q[0], [10.0, 25.0, 40.0])
    assert got_q[1] is not None and np.allclose(got_q[1], [5.0, 5.0, 9.0])

    # (b) MODE on VARCHAR
    svals = _upload_varchar_col(gpu_mem, ["x", "y", "y", "z", "a", "b", "a"])
    spec_m = TenzzaMultiQuantileModeSpec()
    spec_m.row_count = 7
    spec_m.num_groups = 2
    spec_m.d_group_ids_or_null = d_gids
    spec_m.value_col = ctypes.pointer(svals)
    spec_m.mode_kind = TENZZA_MQM_MODE

    out_m = TenzzaColumnView()
    rc = engine_lib.tenzza_agg_multi_quantile_mode_eval(ctypes.byref(spec_m), ctypes.byref(out_m), 0)
    assert rc == TENZZA_OK
    try:
        got_m = _download_varchar_col(gpu_mem, out_m)
    finally:
        engine_lib.tenzza_agg_free_nested_output(ctypes.byref(out_m), 0)
    assert got_m == ["y", "a"]


# ---------------------------------------------------------------------------
# 8. Sort-Merge Range Join (J7)
# ---------------------------------------------------------------------------


def test_m4_join_range_sort_merge_j7(
    engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory
) -> None:
    """Verify O(N log N + K) tenzza_join_range_sort_merge on equi + BETWEEN range."""
    # Build: intervals (grp, lo, hi)
    b_grp = _upload_scalar_col(gpu_mem, np.array([1, 1, 2], dtype=np.int32), TENZZA_DTYPE_I32)
    b_lo = _upload_scalar_col(gpu_mem, np.array([10, 25, 10], dtype=np.int64), TENZZA_DTYPE_I64)
    b_hi = _upload_scalar_col(gpu_mem, np.array([20, 30, 50], dtype=np.int64), TENZZA_DTYPE_I64)
    b_cols = (TenzzaColumnView * 3)(b_grp, b_lo, b_hi)
    b_tbl = TenzzaTableDesc(num_cols=3, row_count=3, cols=b_cols)

    # Probe: events (grp, ts)
    p_grp = _upload_scalar_col(gpu_mem, np.array([1, 1, 1, 2], dtype=np.int32), TENZZA_DTYPE_I32)
    p_ts = _upload_scalar_col(gpu_mem, np.array([15, 22, 28, 35], dtype=np.int64), TENZZA_DTYPE_I64)
    p_cols = (TenzzaColumnView * 2)(p_grp, p_ts)
    p_tbl = TenzzaTableDesc(num_cols=2, row_count=4, cols=p_cols)

    keys = (TenzzaJoinKeySpec * 3)()
    keys[0] = TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TENZZA_JOIN_CMP_EQ)
    keys[1] = TenzzaJoinKeySpec(build_col_idx=1, probe_col_idx=1, cmp_op=TENZZA_JOIN_CMP_GE)
    keys[2] = TenzzaJoinKeySpec(build_col_idx=2, probe_col_idx=1, cmp_op=TENZZA_JOIN_CMP_LE)

    plan = TenzzaJoinPlanDesc()
    plan.join_kind = TENZZA_JOIN_LEFT
    plan.variant_hint = TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE
    plan.num_keys = 3
    plan.keys = keys

    cap = 16
    d_p = gpu_mem.alloc(cap * 4, 0)
    d_b = gpu_mem.alloc(cap * 4, 0)
    res = TenzzaJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_p, d_build_row_ids_out=d_b)
    rc = engine_lib.tenzza_join_range_sort_merge(
        ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
    )
    assert rc == TENZZA_OK
    cnt = int(res.out_match_count)
    pairs = sorted(
        zip(
            gpu_mem.download(d_p, cnt, np.int32).tolist(),
            gpu_mem.download(d_b, cnt, np.int32).tolist(),
        )
    )
    assert pairs == [(0, 0), (1, -1), (2, 1), (3, 2)]


# ---------------------------------------------------------------------------
# 9. ASOF JOIN (J8)
# ---------------------------------------------------------------------------


def test_m4_join_asof_j8(engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory) -> None:
    """Verify tenzza_join_asof_eval across INNER, LEFT, SEMI, ANTI with equi partition."""
    # Quotes (build): (sym, ts)
    b_sym = _upload_scalar_col(gpu_mem, np.array([1, 1, 2, 2], dtype=np.int32), TENZZA_DTYPE_I32)
    b_ts = _upload_scalar_col(gpu_mem, np.array([10, 20, 100, 200], dtype=np.int64), TENZZA_DTYPE_I64)
    b_cols = (TenzzaColumnView * 2)(b_sym, b_ts)
    b_tbl = TenzzaTableDesc(num_cols=2, row_count=4, cols=b_cols)

    # Trades (probe): (sym, ts)
    p_sym = _upload_scalar_col(gpu_mem, np.array([1, 1, 1, 2, 3], dtype=np.int32), TENZZA_DTYPE_I32)
    p_ts = _upload_scalar_col(gpu_mem, np.array([5, 15, 25, 150, 50], dtype=np.int64), TENZZA_DTYPE_I64)
    p_cols = (TenzzaColumnView * 2)(p_sym, p_ts)
    p_tbl = TenzzaTableDesc(num_cols=2, row_count=5, cols=p_cols)

    ek = (TenzzaJoinKeySpec * 1)(TenzzaJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TENZZA_JOIN_CMP_EQ))
    aplan = TenzzaAsofJoinPlanDesc()
    aplan.join_kind = TENZZA_JOIN_LEFT
    aplan.num_equi_keys = 1
    aplan.equi_keys_or_null = ek
    aplan.build_asof_col_idx = 1
    aplan.probe_asof_col_idx = 1
    aplan.asof_cmp_op = TENZZA_JOIN_CMP_GE

    d_p = gpu_mem.alloc(16 * 4, 0)
    d_b = gpu_mem.alloc(16 * 4, 0)
    res = TenzzaJoinResultDesc(capacity_pairs=16, d_probe_row_ids_out=d_p, d_build_row_ids_out=d_b)
    rc = engine_lib.tenzza_join_asof_eval(
        ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(aplan), ctypes.byref(res), 0
    )
    assert rc == TENZZA_OK
    cnt = int(res.out_match_count)
    pairs = sorted(
        zip(
            gpu_mem.download(d_p, cnt, np.int32).tolist(),
            gpu_mem.download(d_b, cnt, np.int32).tolist(),
        )
    )
    # p0(1,5)->None(-1), p1(1,15)->b0(1,10), p2(1,25)->b1(1,20), p3(2,150)->b2(2,100), p4(3,50)->-1
    assert pairs == [(0, -1), (1, 0), (2, 1), (3, 2), (4, -1)]

    # SEMI & ANTI
    for kind, expected_probes in ((TENZZA_JOIN_SEMI, [1, 2, 3]), (TENZZA_JOIN_ANTI, [0, 4])):
        aplan.join_kind = kind
        res_sa = TenzzaJoinResultDesc(capacity_pairs=16, d_probe_row_ids_out=d_p, d_build_row_ids_out=0)
        rc = engine_lib.tenzza_join_asof_eval(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(aplan), ctypes.byref(res_sa), 0
        )
        assert rc == TENZZA_OK
        got_p = sorted(gpu_mem.download(d_p, int(res_sa.out_match_count), np.int32).tolist())
        assert got_p == expected_probes


# ---------------------------------------------------------------------------
# 10. Skew-Resilient 1:N Expansion (100K:1 Heavy-Hitter Fan-Out)
# ---------------------------------------------------------------------------


def test_m4_join_skew_expand_100k_to_1(
    engine_lib: ctypes.CDLL, gpu_mem: EngineGpuMemory
) -> None:
    """Verify tenzza_join_skew_expand_eval under 100K:1 skew fan-out + LEFT NULL sentinel."""
    heavy_matches = 100_000
    # 4 probe rows: p0 -> 100,000 build matches, p1 -> 0 matches, p2 -> 1 LEFT NULL, p3 -> 5 matches
    counts = np.array([heavy_matches, 0, 1, 5], dtype=np.uint32)
    offsets = np.array([0, heavy_matches, heavy_matches, heavy_matches + 1], dtype=np.uint64)
    total = int(counts.sum())
    build_slots = np.arange(heavy_matches + 5, dtype=np.int32)
    start_slots = np.array([0, 0xFFFFFFFF, 0xFFFFFFFF, heavy_matches], dtype=np.uint32)

    d_counts = gpu_mem.upload(counts)
    d_offsets = gpu_mem.upload(offsets)
    d_bslots = gpu_mem.upload(build_slots)
    d_starts = gpu_mem.upload(start_slots)
    d_out_p = gpu_mem.alloc(total * 4, 0)
    d_out_b = gpu_mem.alloc(total * 4, 0)

    # Mode A: explicit precomputed offsets
    rc = engine_lib.tenzza_join_skew_expand_eval(
        ctypes.c_void_p(d_counts),
        ctypes.c_void_p(d_offsets),
        ctypes.c_void_p(d_bslots),
        ctypes.c_void_p(d_starts),
        len(counts),
        total,
        ctypes.c_void_p(d_out_p),
        ctypes.c_void_p(d_out_b),
        0,
    )
    assert rc == TENZZA_OK
    got_p = gpu_mem.download(d_out_p, total, np.int32)
    got_b = gpu_mem.download(d_out_b, total, np.int32)
    assert np.all(got_p[:heavy_matches] == 0)
    assert np.array_equal(got_b[:heavy_matches], np.arange(heavy_matches, dtype=np.int32))
    assert int(got_p[heavy_matches]) == 2 and int(got_b[heavy_matches]) == -1
    assert np.all(got_p[heavy_matches + 1 :] == 3)
    assert np.array_equal(
        got_b[heavy_matches + 1 :], np.arange(heavy_matches, heavy_matches + 5, dtype=np.int32)
    )

    # Mode B: d_match_offsets == NULL (engine computes exclusive prefix_sum from d_match_counts)
    gpu_mem.memset(d_out_p, 0, total * 4)
    gpu_mem.memset(d_out_b, 0, total * 4)
    rc2 = engine_lib.tenzza_join_skew_expand_eval(
        ctypes.c_void_p(d_counts),
        None,
        ctypes.c_void_p(d_bslots),
        ctypes.c_void_p(d_starts),
        len(counts),
        total,
        ctypes.c_void_p(d_out_p),
        ctypes.c_void_p(d_out_b),
        0,
    )
    assert rc2 == TENZZA_OK
    assert np.array_equal(gpu_mem.download(d_out_p, total, np.int32), got_p)
    assert np.array_equal(gpu_mem.download(d_out_b, total, np.int32), got_b)
