# SPDX-License-Identifier: Apache-2.0
"""Comprehensive DuckDB 1.3.0 oracle and zero-LibTorch ctypes test suite for
core GPU hash joins (J1 SMEM Broadcast, J2 Lock-Free Chained Probe, J3 Radix
Partitioned), all 8 SQL join kinds, heterogeneous string encodings, computed
keys, residual predicates, Blocked Bloom pushdown, and multi-way chained star /
snowflake pipelines with zero-materialization Probe->Expr->Agg sinks.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import duckdb
import numpy as np
import pytest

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

# TenzzaJoinStatus
TENZZA_JOIN_OK = 0
TENZZA_JOIN_ERR_INVALID_ARG = -1
TENZZA_JOIN_ERR_UNSUPPORTED = -2
TENZZA_JOIN_ERR_NON_BINARY_COLLATION = -3
TENZZA_JOIN_ERR_DEVICE_ALLOC = -4
TENZZA_JOIN_SINGLE_MULTI_MATCH = -5
TENZZA_JOIN_ERR_KERNEL_LAUNCH = -6
TENZZA_JOIN_ERR_BUFFER_TOO_SMALL = -7
TENZZA_JOIN_ERR_EXPR_OVERFLOW = -8

# TenzzaJoinKind
TENZZA_JOIN_INNER = 0
TENZZA_JOIN_LEFT = 1
TENZZA_JOIN_RIGHT = 2
TENZZA_JOIN_FULL = 3
TENZZA_JOIN_SEMI = 4
TENZZA_JOIN_ANTI = 5
TENZZA_JOIN_MARK = 6
TENZZA_JOIN_SINGLE = 7

# TenzzaJoinVariant
TENZZA_JOIN_VARIANT_AUTO = 0
TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST = 1
TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE = 2
TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED = 3
TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM = 4

# TenzzaJoinRangeOp
TENZZA_JOIN_CMP_EQ = 0
TENZZA_JOIN_CMP_LT = 1

# TenzzaDType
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

# TenzzaColumnStorageKind
TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_FIXED_COMP_REF = 1
TENZZA_STORAGE_VARCHAR_NATIVE_REF = 2
TENZZA_STORAGE_VARCHAR_DICT_REF = 3

# TenzzaAggOpKind
TENZZA_AGG_OP_COUNT_STAR = 0
TENZZA_AGG_OP_COUNT = 1
TENZZA_AGG_OP_SUM_I128 = 2
TENZZA_AGG_OP_SUM_F64 = 3
TENZZA_AGG_OP_AVG = 4
TENZZA_AGG_OP_MIN = 5
TENZZA_AGG_OP_MAX = 6

# TenzzaExprOp
TENZZA_EOP_COLUMN = 1
TENZZA_EOP_CONSTANT = 2
TENZZA_EOP_ADD = 3
TENZZA_EOP_SUBTRACT = 4
TENZZA_EOP_MULTIPLY = 5
TENZZA_EOP_EQUAL = 7
TENZZA_EOP_LESS_THAN = 9
TENZZA_EOP_GREATER_THAN = 11
TENZZA_EOP_AND = 13
TENZZA_EOP_CAST = 16

I128_NP_DTYPE = np.dtype([("lo", "<u8"), ("hi", "<i8")])


# ---------------------------------------------------------------------------
# C ABI Struct Definitions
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
    _fields_ = [("offset", ctypes.c_uint16), ("length", ctypes.c_uint16)]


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
        ("string_lits", TenzzaExprStringLit * 16),
        ("string_pool", ctypes.c_uint8 * 256),
        ("instructions", TenzzaExprInstr * 64),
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


class TenzzaJoinKeySpec(ctypes.Structure):
    _fields_ = [
        ("build_col_idx", ctypes.c_uint32),
        ("probe_col_idx", ctypes.c_uint32),
        ("is_not_distinct_from", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("cmp_op", ctypes.c_uint8),
        ("has_expr_key", ctypes.c_uint8),
        ("build_expr_or_null", ctypes.POINTER(TenzzaExprProgramDesc)),
        ("probe_expr_or_null", ctypes.POINTER(TenzzaExprProgramDesc)),
    ]


class TenzzaJoinBloomFilterHandle(ctypes.Structure):
    _fields_ = [
        ("d_bloom_words", ctypes.c_void_p),
        ("num_blocks", ctypes.c_uint64),
        ("build_row_count", ctypes.c_uint64),
        ("has_i64_zonemap", ctypes.c_uint8),
        ("bloom_fp_pct", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
        ("min_i64", ctypes.c_int64),
        ("max_i64", ctypes.c_int64),
        ("device_id", ctypes.c_int32),
        ("_pad2", ctypes.c_uint32),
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
        ("residual_expr_or_null", ctypes.POINTER(TenzzaExprProgramDesc)),
        ("bloom_pushdown_or_null", ctypes.POINTER(TenzzaJoinBloomFilterHandle)),
        ("enable_zero_mat_agg_sink", ctypes.c_uint8),
        ("plan_flags", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
        ("chained_agg_plan_or_null", ctypes.POINTER(TenzzaAggPlanDesc)),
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
        ("chained_agg_result_or_null", ctypes.POINTER(TenzzaAggResultDesc)),
    ]


# Resident Column Store structs for heterogeneous Dict / LocalDict / FSST upload tests
class TenzzaColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class TenzzaVarcharNativeSegInput(ctypes.Structure):
    _fields_ = [
        ("row_start", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("encoding", ctypes.c_int32),
        ("bit_width", ctypes.c_uint8),
        ("has_symtable", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("valid_kind", ctypes.c_uint8),
        ("num_entries", ctypes.c_uint32),
        ("empty_code", ctypes.c_uint32),
        ("packed_bytes", ctypes.c_uint32),
        ("packed_ptr", ctypes.c_void_p),
        ("idx_count", ctypes.c_uint32),
        ("bytes_len", ctypes.c_uint32),
        ("idx_ptr", ctypes.c_void_p),
        ("bytes_ptr", ctypes.c_void_p),
        ("fsst_sym_table", ctypes.c_void_p),
        ("fsst_sym_len", ctypes.c_void_p),
        ("fsst_sym_utf8_len", ctypes.c_void_p),
        ("fsst_sym_has_nl", ctypes.c_void_p),
        ("valid_bytes", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("valid_bits_ptr", ctypes.c_void_p),
    ]


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaTableDesc) == 24
assert ctypes.sizeof(TenzzaExprProgramDesc) == 1872
assert ctypes.sizeof(TenzzaJoinKeySpec) == 32
assert ctypes.sizeof(TenzzaJoinBloomFilterHandle) == 56
assert ctypes.sizeof(TenzzaJoinPlanDesc) == 80
assert ctypes.sizeof(TenzzaJoinResultDesc) == 72
assert ctypes.sizeof(TenzzaAggKeySpec) == 32
assert ctypes.sizeof(TenzzaAggSpec) == 32
assert ctypes.sizeof(TenzzaAggPlanDesc) == 88
assert ctypes.sizeof(TenzzaAggResultDesc) == 64


# ---------------------------------------------------------------------------
# GPU Runtime Helper (backed by libtenzza_engine.{so,dylib,dll} portable device C ABI)
# ---------------------------------------------------------------------------


class GpuRuntime:
    def __init__(self, engine_lib_path: Path) -> None:
        if not engine_lib_path.is_file():
            pytest.skip(f"{engine_lib_path.name} not built at {engine_lib_path}")
        self.engine = ctypes.CDLL(str(engine_lib_path), mode=ctypes.RTLD_LOCAL)
        self._bind_join_symbols()
        self._bind_runtime_symbols()

    def _bind_join_symbols(self) -> None:
        self.engine.tenzza_join_abi_version.argtypes = []
        self.engine.tenzza_join_abi_version.restype = ctypes.c_uint32

        self.engine.tenzza_join_core_eval.argtypes = [
            ctypes.POINTER(TenzzaTableDesc),
            ctypes.POINTER(TenzzaTableDesc),
            ctypes.POINTER(TenzzaJoinPlanDesc),
            ctypes.POINTER(TenzzaJoinResultDesc),
            ctypes.c_int32,
        ]
        self.engine.tenzza_join_core_eval.restype = ctypes.c_int32

        self.engine.tenzza_join_chained_probe.argtypes = [
            ctypes.POINTER(TenzzaTableDesc),
            ctypes.c_uint32,
            ctypes.POINTER(TenzzaTableDesc),
            ctypes.POINTER(TenzzaJoinPlanDesc),
            ctypes.POINTER(TenzzaJoinResultDesc),
            ctypes.c_int32,
        ]
        self.engine.tenzza_join_chained_probe.restype = ctypes.c_int32

        self.engine.tenzza_storage_column_store_api.argtypes = []
        self.engine.tenzza_storage_column_store_api.restype = ctypes.c_void_p

    def _bind_runtime_symbols(self) -> None:
        from tests.c_abi.engine_mem import bind_engine_device_abi

        bind_engine_device_abi(self.engine)

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p(0)
        rc = self.engine.tenzza_device_alloc(max(1, int(nbytes)), ctypes.byref(ptr), 0)
        assert rc == 0, f"tenzza_device_alloc({nbytes}) failed rc={rc}"
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            rc = self.engine.tenzza_device_free(ctypes.c_void_p(ptr), 0)
            assert rc == 0, f"tenzza_device_free failed rc={rc}"

    def memset(self, ptr: int, byte_val: int, nbytes: int) -> None:
        if nbytes > 0:
            rc = self.engine.tenzza_device_memset(
                ctypes.c_void_p(ptr), int(byte_val), int(nbytes), 0
            )
            assert rc == 0, f"tenzza_device_memset failed rc={rc}"

    def upload(self, arr: np.ndarray) -> int:
        c_arr = np.ascontiguousarray(arr)
        ptr = self.alloc(c_arr.nbytes)
        if c_arr.nbytes > 0:
            rc = self.engine.tenzza_memcpy_h2d(
                ctypes.c_void_p(ptr), ctypes.c_void_p(c_arr.ctypes.data), c_arr.nbytes, 0
            )
            assert rc == 0, f"tenzza_memcpy_h2d failed rc={rc}"
        return ptr

    def download(self, ptr: int, count: int, dtype) -> np.ndarray:
        out = np.empty(count, dtype=dtype)
        if out.nbytes > 0:
            rc = self.engine.tenzza_memcpy_d2h(
                ctypes.c_void_p(out.ctypes.data), ctypes.c_void_p(ptr), out.nbytes, 0
            )
            assert rc == 0, f"tenzza_memcpy_d2h failed rc={rc}"
        return out


class AllocPool:
    def __init__(self, gpu: GpuRuntime) -> None:
        self.gpu = gpu
        self._ptrs: list[int] = []

    def alloc(self, nbytes: int, fill_byte: int | None = None) -> int:
        p = self.gpu.alloc(nbytes)
        self._ptrs.append(p)
        if fill_byte is not None and nbytes > 0:
            self.gpu.memset(p, fill_byte, nbytes)
        return p

    def upload(self, arr: np.ndarray) -> int:
        p = self.gpu.upload(arr)
        self._ptrs.append(p)
        return p

    def close(self) -> None:
        for p in reversed(self._ptrs):
            self.gpu.free(p)
        self._ptrs.clear()

    def __enter__(self) -> AllocPool:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def pack_validity(valid_bools: np.ndarray | list[bool]) -> np.ndarray:
    b = np.asarray(valid_bools, dtype=np.bool_)
    n = b.size
    nwords = (n + 63) // 64
    if nwords == 0:
        return np.empty(0, dtype=np.uint64)
    padded = np.zeros(nwords * 64, dtype=np.uint8)
    padded[:n] = b.astype(np.uint8)
    return np.packbits(padded, bitorder="little").view(np.uint64).copy()


def unpack_validity(words: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.bool_)
    bits = np.unpackbits(np.asarray(words, dtype=np.uint64).view(np.uint8), bitorder="little")
    return bits[:n].astype(np.bool_)


def assert_tail_bits_zero(words: np.ndarray, n: int) -> None:
    if n == 0:
        return
    rem = n & 63
    if rem != 0:
        last = int(words[-1])
        assert (last & ~((1 << rem) - 1)) == 0, f"dirty tail bits: 0x{last:016x} for n={n}"


def make_fixed_col(pool: AllocPool, arr: np.ndarray, dtype: int, valid: np.ndarray | None = None) -> TenzzaColumnView:
    d_data = pool.upload(arr) if len(arr) > 0 else 0
    d_vb = 0
    has_nulls = 0
    if valid is not None and len(arr) > 0:
        d_vb = pool.upload(pack_validity(valid))
        has_nulls = 1
    return TenzzaColumnView(
        d_data=ctypes.c_void_p(d_data) if d_data else None,
        d_offs=None,
        d_lens=None,
        d_valid_bits=ctypes.c_void_p(d_vb) if d_vb else None,
        row_count=len(arr),
        byte_count=0,
        dtype=dtype,
        storage_kind=TENZZA_STORAGE_FLAT,
        has_nulls=has_nulls,
    )


def make_flat_varchar_col(pool: AllocPool, rows: list[str | None]) -> TenzzaColumnView:
    n = len(rows)
    chunks: list[bytes] = []
    offs = np.zeros(n + 1, dtype=np.uint32)
    lens = np.zeros(n, dtype=np.uint32)
    valid = np.ones(n, dtype=np.bool_)
    cur = 0
    for i, s in enumerate(rows):
        offs[i] = cur
        if s is None:
            valid[i] = False
            lens[i] = 0
        else:
            b = s.encode("utf-8")
            chunks.append(b)
            lens[i] = len(b)
            cur += len(b)
    offs[n] = cur
    buf = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    d_data = pool.upload(buf) if len(buf) > 0 else 0
    d_off = pool.upload(offs) if n > 0 else 0
    d_len = pool.upload(lens) if n > 0 else 0
    has_nulls = 0 if np.all(valid) else 1
    d_vb = pool.upload(pack_validity(valid)) if has_nulls and n > 0 else 0
    return TenzzaColumnView(
        d_data=ctypes.c_void_p(d_data) if d_data else None,
        d_offs=ctypes.c_void_p(d_off) if d_off else None,
        d_lens=ctypes.c_void_p(d_len) if d_len else None,
        d_valid_bits=ctypes.c_void_p(d_vb) if d_vb else None,
        row_count=n,
        byte_count=cur,
        dtype=TENZZA_DTYPE_VARCHAR,
        storage_kind=TENZZA_STORAGE_FLAT,
        has_nulls=has_nulls,
    )


def make_table(cols: list[TenzzaColumnView], row_count: int) -> tuple[TenzzaTableDesc, object]:
    arr = (TenzzaColumnView * len(cols))(*cols)
    return TenzzaTableDesc(num_cols=len(cols), _pad=0, row_count=row_count, cols=arr), arr


def make_expr_program(
    instrs: list[TenzzaExprInstr],
    output_reg: int,
    output_dtype: int,
    num_inputs: int,
    max_live_regs: int = 8,
    collation_non_binary: int = 0,
) -> TenzzaExprProgramDesc:
    p = TenzzaExprProgramDesc()
    p.num_instructions = len(instrs)
    p.output_reg = output_reg
    p.output_dtype = output_dtype
    p.num_inputs = num_inputs
    p.max_live_regs = max_live_regs
    p.collation_is_non_binary = collation_non_binary
    for i, ins in enumerate(instrs):
        p.instructions[i] = ins
    return p


def float64_from_bits(bits: int) -> np.float64:
    return np.frombuffer(struct.pack("<Q", bits), dtype=np.float64)[0]


def i128_array_to_pyints(arr: np.ndarray) -> list[int]:
    return [(int(r["hi"]) << 64) + int(r["lo"]) for r in arr]


def _pyints_to_i128_array(vals: list[int]) -> np.ndarray:
    arr = np.empty(len(vals), dtype=I128_NP_DTYPE)
    for i, v in enumerate(vals):
        lo = v & 0xFFFFFFFFFFFFFFFF
        hi = v >> 64
        arr[i]["lo"] = np.uint64(lo)
        arr[i]["hi"] = np.int64(hi)
    return arr


# Exact Python mirror of join_key_codec.hpp SplitMix64 + BloomBlockInsert for single I64 key
def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _splitmix64(x: int) -> int:
    x = _u64(x + 0x9E3779B97F4A7C15)
    x = _u64((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9)
    x = _u64((x ^ (x >> 27)) * 0x94D049BB133111EB)
    return _u64(x ^ (x >> 31))


def _combine_hash64(seed: int, v: int) -> int:
    return _splitmix64(_u64(seed ^ _u64(v + 0x9E3779B97F4A7C15 + _u64(seed << 6) + (seed >> 2))))


def build_i64_bloom_host(vals: np.ndarray, valid: np.ndarray | None, num_blocks: int = 16):
    words = np.zeros(num_blocks * 16, dtype=np.uint32)
    valid_vals = []
    for i, v in enumerate(vals):
        if valid is not None and not bool(valid[i]):
            continue
        iv = int(v)
        valid_vals.append(iv)
        h = _combine_hash64(0x243F6A8885A308D3, _splitmix64(_u64(iv)))
        if h == 0:
            h = 1
        blk = h % num_blocks
        h2 = _splitmix64(h ^ 0xA24BAED4963EE407)
        for bit in (h & 511, (h >> 16) & 511, h2 & 511, (h2 >> 16) & 511):
            words[blk * 16 + (bit >> 5)] |= np.uint32(1 << (bit & 31))
    mn = min(valid_vals) if valid_vals else 0
    mx = max(valid_vals) if valid_vals else 0
    return words, mn, mx, len(valid_vals) > 0


# Native resident compressed VARCHAR helpers (LocalDict, FSST, GlobalDict)
def _pack_u32_bitpacked(vals: list[int], bit_width: int) -> np.ndarray:
    n = len(vals)
    if bit_width == 0 or n == 0:
        return np.zeros(0, dtype=np.uint8)
    n_words = ((n + 31) // 32) * bit_width
    words = np.zeros(n_words, dtype=np.uint32)
    mask = (1 << bit_width) - 1 if bit_width < 32 else 0xFFFFFFFF
    for i, v in enumerate(vals):
        v_masked = int(v) & mask
        bit_pos = i * bit_width
        w_idx = bit_pos >> 5
        b_in_w = bit_pos & 31
        words[w_idx] |= np.uint32((v_masked << b_in_w) & 0xFFFFFFFF)
        if b_in_w + bit_width > 32:
            words[w_idx + 1] |= np.uint32(v_masked >> (32 - b_in_w))
    return words.view(np.uint8).copy()


def _encode_local_dict_seg(row_start: int, rows: list[str | None]):
    uniq: dict[str, int] = {}
    entries: list[bytes] = [b""]  # code 0 = NULL sentinel
    empty_code = 0xFFFFFFFF
    codes: list[int] = []
    valid = []
    for s in rows:
        if s is None:
            valid.append(False)
            codes.append(0)
        else:
            valid.append(True)
            if s not in uniq:
                cid = len(entries)
                uniq[s] = cid
                entries.append(s.encode("utf-8"))
                if s == "":
                    empty_code = cid
            codes.append(uniq[s])
    bw = max(1, (len(entries) - 1).bit_length())
    packed = _pack_u32_bitpacked(codes, bw)
    # Backwards byte pool: entry e ends at bytes_len - idx[e] .. bytes_len - idx[e-1]
    idx = np.zeros(len(entries), dtype=np.uint32)
    total_b = sum(len(e) for e in entries)
    pool = bytearray(total_b)
    cur = 0
    for e, eb in enumerate(entries):
        cur += len(eb)
        idx[e] = cur
        if eb:
            pool[total_b - cur : total_b - cur + len(eb)] = eb
    bytes_arr = np.frombuffer(bytes(pool), dtype=np.uint8).copy() if total_b > 0 else np.zeros(1, np.uint8)
    vb = pack_validity(valid)
    seg = TenzzaVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = len(rows)
    seg.encoding = 0  # LOCAL_DICT
    seg.bit_width = bw
    seg.has_symtable = 0
    seg.seg_has_null = 1
    seg.valid_kind = 2  # BITMASK
    seg.num_entries = len(entries)
    seg.empty_code = empty_code
    seg.packed_bytes = len(packed)
    seg.packed_ptr = packed.ctypes.data
    seg.idx_count = len(idx)
    seg.bytes_len = total_b
    seg.idx_ptr = idx.ctypes.data
    seg.bytes_ptr = bytes_arr.ctypes.data
    seg.valid_bytes = vb.nbytes
    seg.valid_bits_ptr = vb.ctypes.data
    return seg, (packed, idx, bytes_arr, vb)


def _encode_fsst_seg(row_start: int, rows: list[str | None], syms: list[bytes]):
    sym_table = np.zeros(256, dtype=np.uint64)
    sym_len = np.zeros(256, dtype=np.uint8)
    sym_utf8 = np.zeros(256, dtype=np.uint8)
    sym_nl = np.zeros(4, dtype=np.uint64)
    for code, sb in enumerate(syms):
        assert 1 <= len(sb) <= 8 and code < 255
        w = 0
        for j, b in enumerate(sb):
            w |= int(b) << (8 * j)
        sym_table[code] = w
        sym_len[code] = len(sb)
        sym_utf8[code] = sum(1 for b in sb if (b & 0xC0) != 0x80)
        if b"\n" in sb:
            sym_nl[code >> 6] |= np.uint64(1 << (code & 63))

    def compress_one(raw: bytes) -> bytes:
        out = bytearray()
        i = 0
        while i < len(raw):
            matched = -1
            for code, sb in enumerate(syms):
                if raw.startswith(sb, i):
                    matched = code
                    break
            if matched >= 0:
                out.append(matched)
                i += len(syms[matched])
            else:
                out.append(255)
                out.append(raw[i])
                i += 1
        return bytes(out)

    c_rows: list[bytes] = []
    clens: list[int] = []
    valid = []
    for s in rows:
        if s is None:
            valid.append(False)
            c_rows.append(b"")
            clens.append(0)
        else:
            valid.append(True)
            cb = compress_one(s.encode("utf-8"))
            c_rows.append(cb)
            clens.append(len(cb))
    bw = max(1, max(clens, default=0).bit_length())
    packed = _pack_u32_bitpacked(clens, bw)
    total_b = sum(clens)
    # Backwards compressed bytes pool for FSST native segment
    pool = bytearray(total_b)
    cur = 0
    for cb in c_rows:
        if cb:
            cur += len(cb)
            pool[total_b - cur : total_b - cur + len(cb)] = cb
    bytes_arr = np.frombuffer(bytes(pool), dtype=np.uint8).copy() if total_b > 0 else np.zeros(1, np.uint8)
    vb = pack_validity(valid)
    seg = TenzzaVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = len(rows)
    seg.encoding = 1  # FSST
    seg.bit_width = bw
    seg.has_symtable = 1 if syms else 0
    seg.seg_has_null = 1
    seg.valid_kind = 2  # BITMASK
    seg.packed_bytes = len(packed)
    seg.packed_ptr = packed.ctypes.data
    seg.bytes_len = total_b
    seg.bytes_ptr = bytes_arr.ctypes.data
    seg.fsst_sym_table = sym_table.ctypes.data
    seg.fsst_sym_len = sym_len.ctypes.data
    seg.fsst_sym_utf8_len = sym_utf8.ctypes.data
    seg.fsst_sym_has_nl = sym_nl.ctypes.data
    seg.valid_bytes = vb.nbytes
    seg.valid_bits_ptr = vb.ctypes.data
    return seg, (packed, bytes_arr, sym_table, sym_len, sym_utf8, sym_nl, vb)


def _get_store_fns(gpu: GpuRuntime):
    """Extracts clear_all, upload_varchar_native_comp, and dict_builder_* from TenzzaColumnStoreAPI."""
    api_ptr = gpu.engine.tenzza_storage_column_store_api()
    assert api_ptr
    # Exact 27-slot TenzzaColumnStoreAPI indices (engine/include/tenzza_storage_api.h):
    # 0:has_col, 1:upload_fixed, 2:upload_varchar_flat, 3:upload_varchar_comp, 4:clear_all,
    # 5:resident_bytes, 6:dict_builder_create, 7:push_dict_seg, 8:push_fsst_seg,
    # 9:push_flat_rows, 10:mark_nulls, 11:finish, 12:destroy,
    # 13:upload_fixed_comp, 14:upload_varchar_native_comp
    fn_ptrs = (ctypes.c_void_p * 27).from_address(api_ptr)
    clear_all = ctypes.CFUNCTYPE(None)(fn_ptrs[4])
    dict_create = ctypes.CFUNCTYPE(ctypes.c_void_p, TenzzaColKey, ctypes.c_uint64)(fn_ptrs[6])
    dict_push_flat = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )(fn_ptrs[9])
    dict_mark_nulls = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64
    )(fn_ptrs[10])
    dict_finish = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(fn_ptrs[11])
    dict_destroy = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(fn_ptrs[12])
    upload_vnative = ctypes.CFUNCTYPE(
        ctypes.c_int,
        TenzzaColKey,
        ctypes.POINTER(TenzzaVarcharNativeSegInput),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(fn_ptrs[14])
    return {
        "clear_all": clear_all,
        "upload_fixed_comp_ptr": fn_ptrs[13],
        "upload_vnative": upload_vnative,
        "dict_create": dict_create,
        "dict_push_flat": dict_push_flat,
        "dict_mark_nulls": dict_mark_nulls,
        "dict_finish": dict_finish,
        "dict_destroy": dict_destroy,
    }


def _upload_global_dict_col(store, table_hash: int, col_idx: int, rows: list[str | None]) -> TenzzaColumnView:
    n = len(rows)
    ck = TenzzaColKey(table_hash=table_hash, row_count=n, col_idx=col_idx, _pad=0)
    b = store["dict_create"](ck, n)
    assert b
    try:
        chunks = []
        ends = [0]
        ne_rids = []
        null_rids = []
        empty_cnt = 0
        cur = 0
        for i, s in enumerate(rows):
            if s is None:
                null_rids.append(i)
            elif s == "":
                empty_cnt += 1
            else:
                eb = s.encode("utf-8")
                chunks.append(eb)
                cur += len(eb)
                ends.append(cur)
                ne_rids.append(i)
        if ne_rids:
            buf = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
            ends_arr = np.array(ends, dtype=np.uint32)
            rids_arr = np.array(ne_rids, dtype=np.uint32)
            rc = store["dict_push_flat"](
                b, buf.ctypes.data, len(buf), ends_arr.ctypes.data, rids_arr.ctypes.data, len(ne_rids)
            )
            assert rc == 0
        if null_rids or empty_cnt:
            nr = np.array(null_rids, dtype=np.uint32)
            rc = store["dict_mark_nulls"](
                b, nr.ctypes.data if len(nr) else 0, len(nr), empty_cnt
            )
            assert rc == 0
        assert store["dict_finish"](b) == 0
    finally:
        store["dict_destroy"](b)
    return TenzzaColumnView(
        row_count=n,
        dtype=TENZZA_DTYPE_VARCHAR,
        storage_kind=TENZZA_STORAGE_VARCHAR_DICT_REF,
        has_nulls=1 if any(s is None for s in rows) else 0,
        store_table_hash=table_hash,
        store_table_rows=n,
        store_col_idx=col_idx,
    )




def make_gpu_runtime() -> GpuRuntime:
    return GpuRuntime(ENGINE_LIB)
