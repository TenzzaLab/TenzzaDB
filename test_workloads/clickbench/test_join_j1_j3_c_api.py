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
from pathlib import Path
import re
import struct
import subprocess
import sys

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# TqexHashJoinV2Status
TQEX_JOIN_OK = 0
TQEX_JOIN_ERR_INVALID_ARG = -1
TQEX_JOIN_ERR_UNSUPPORTED = -2
TQEX_JOIN_ERR_NON_BINARY_COLLATION = -3
TQEX_JOIN_ERR_DEVICE_ALLOC = -4
TQEX_JOIN_SINGLE_MULTI_MATCH = -5
TQEX_JOIN_ERR_KERNEL_LAUNCH = -6
TQEX_JOIN_ERR_BUFFER_TOO_SMALL = -7
TQEX_JOIN_ERR_EXPR_OVERFLOW = -8

# TqexJoinKind
TQEX_JOIN_INNER = 0
TQEX_JOIN_LEFT = 1
TQEX_JOIN_RIGHT = 2
TQEX_JOIN_FULL = 3
TQEX_JOIN_SEMI = 4
TQEX_JOIN_ANTI = 5
TQEX_JOIN_MARK = 6
TQEX_JOIN_SINGLE = 7

# TqexJoinVariant
TQEX_JOIN_VARIANT_AUTO = 0
TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST = 1
TQEX_JOIN_VARIANT_J2_CHAINED_PROBE = 2
TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED = 3
TQEX_JOIN_VARIANT_J4_SEMI_BLOOM = 4

# TqexJoinRangeOp
TQEX_JOIN_CMP_EQ = 0
TQEX_JOIN_CMP_LT = 1

# TqexTcrDType
TQEX_TCR_I8 = 0
TQEX_TCR_I16 = 1
TQEX_TCR_I32 = 2
TQEX_TCR_I64 = 3
TQEX_TCR_U8 = 4
TQEX_TCR_U16 = 5
TQEX_TCR_U32 = 6
TQEX_TCR_U64 = 7
TQEX_TCR_F32 = 8
TQEX_TCR_F64 = 9
TQEX_TCR_BOOL = 10
TQEX_TCR_VARCHAR = 11
TQEX_TCR_I128 = 12

# TqexTcrStorageKind
TQEX_TCR_STORAGE_FLAT = 0
TQEX_TCR_STORAGE_FIXED_COMP_REF = 1
TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF = 2
TQEX_TCR_STORAGE_VARCHAR_DICT_REF = 3

# TqexGroupAggOpKind
TQEX_GAGG_OP_COUNT_STAR = 0
TQEX_GAGG_OP_COUNT = 1
TQEX_GAGG_OP_SUM_I128 = 2
TQEX_GAGG_OP_SUM_F64 = 3
TQEX_GAGG_OP_AVG = 4
TQEX_GAGG_OP_MIN = 5
TQEX_GAGG_OP_MAX = 6

# TqexExprOp
TQEX_EOP_COLUMN = 1
TQEX_EOP_CONSTANT = 2
TQEX_EOP_ADD = 3
TQEX_EOP_SUBTRACT = 4
TQEX_EOP_MULTIPLY = 5
TQEX_EOP_EQUAL = 7
TQEX_EOP_LESS_THAN = 9
TQEX_EOP_GREATER_THAN = 11
TQEX_EOP_AND = 13
TQEX_EOP_CAST = 16

I128_NP_DTYPE = np.dtype([("lo", "<u8"), ("hi", "<i8")])


# ---------------------------------------------------------------------------
# C ABI Struct Definitions
# ---------------------------------------------------------------------------


class TqexTcrColumnView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("lengths", ctypes.c_void_p),
        ("valid_bits", ctypes.c_void_p),
        ("row_count", ctypes.c_uint64),
        ("byte_count", ctypes.c_uint64),
        ("dtype", ctypes.c_int32),
        ("storage_kind", ctypes.c_int32),
        ("has_nulls", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("ref_table_hash", ctypes.c_uint64),
        ("ref_table_rows", ctypes.c_uint64),
        ("ref_col_idx", ctypes.c_uint32),
        ("_pad2", ctypes.c_uint32),
    ]


class TqexTcrTableDesc(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("row_count", ctypes.c_uint64),
        ("cols", ctypes.POINTER(TqexTcrColumnView)),
    ]


class TqexExprInstr(ctypes.Structure):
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


class TqexExprStringLit(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_uint16), ("length", ctypes.c_uint16)]


class TqexExprProgramDesc(ctypes.Structure):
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
        ("string_lits", TqexExprStringLit * 16),
        ("string_pool", ctypes.c_uint8 * 256),
        ("instructions", TqexExprInstr * 64),
    ]


class TqexGroupKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("is_expr", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("expr_program_or_null", ctypes.POINTER(TqexExprProgramDesc)),
        ("d_rle_run_lengths_or_null", ctypes.c_void_p),
        ("rle_num_runs", ctypes.c_uint64),
    ]


class TqexGroupAggSpec(ctypes.Structure):
    _fields_ = [
        ("agg_op", ctypes.c_int32),
        ("value_col_idx", ctypes.c_uint32),
        ("distinct_tier_hint", ctypes.c_int32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("has_filter_mask", ctypes.c_uint8),
        ("has_expr_input", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("d_filter_bitmask_or_null", ctypes.c_void_p),
        ("expr_input_or_null", ctypes.POINTER(TqexExprProgramDesc)),
    ]


class TqexGroupAggPlanDesc(ctypes.Structure):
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
        ("keys", ctypes.POINTER(TqexGroupKeySpec)),
        ("aggs", ctypes.POINTER(TqexGroupAggSpec)),
        ("d_global_filter_bitmask_or_null", ctypes.c_void_p),
    ]


class TqexGroupAggResultDesc(ctypes.Structure):
    _fields_ = [
        ("out_num_groups", ctypes.c_uint64),
        ("capacity_groups", ctypes.c_uint64),
        ("executed_variant", ctypes.c_int32),
        ("spill_triggered", ctypes.c_uint32),
        ("partitions_processed", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("peak_scratch_bytes", ctypes.c_uint64),
        ("d_rep_row_ids_out", ctypes.c_void_p),
        ("out_key_cols", ctypes.POINTER(TqexTcrColumnView)),
        ("out_agg_cols", ctypes.POINTER(TqexTcrColumnView)),
    ]


class TqexJoinKeySpec(ctypes.Structure):
    _fields_ = [
        ("build_col_idx", ctypes.c_uint32),
        ("probe_col_idx", ctypes.c_uint32),
        ("is_not_distinct_from", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("cmp_op", ctypes.c_uint8),
        ("has_expr_key", ctypes.c_uint8),
        ("build_expr_or_null", ctypes.POINTER(TqexExprProgramDesc)),
        ("probe_expr_or_null", ctypes.POINTER(TqexExprProgramDesc)),
    ]


class TqexJoinBloomFilterHandle(ctypes.Structure):
    _fields_ = [
        ("d_bloom_words", ctypes.c_void_p),
        ("num_blocks", ctypes.c_uint64),
        ("build_row_count", ctypes.c_uint64),
        ("has_i64_zonemap", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("min_i64", ctypes.c_int64),
        ("max_i64", ctypes.c_int64),
        ("device_id", ctypes.c_int32),
        ("_pad2", ctypes.c_uint32),
    ]


class TqexJoinPlanDesc(ctypes.Structure):
    _fields_ = [
        ("join_kind", ctypes.c_int32),
        ("variant_hint", ctypes.c_int32),
        ("num_keys", ctypes.c_uint32),
        ("is_not_distinct_from_mask", ctypes.c_uint32),
        ("skew_chain_threshold", ctypes.c_uint32),
        ("partition_bits", ctypes.c_uint32),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("max_output_pairs", ctypes.c_uint64),
        ("keys", ctypes.POINTER(TqexJoinKeySpec)),
        ("residual_expr_or_null", ctypes.POINTER(TqexExprProgramDesc)),
        ("bloom_pushdown_or_null", ctypes.POINTER(TqexJoinBloomFilterHandle)),
        ("enable_zero_mat_agg_sink", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("chained_agg_plan_or_null", ctypes.POINTER(TqexGroupAggPlanDesc)),
    ]


class TqexJoinResultDesc(ctypes.Structure):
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
        ("chained_agg_result_or_null", ctypes.POINTER(TqexGroupAggResultDesc)),
    ]


# Resident Column Store structs for heterogeneous Dict / LocalDict / FSST upload tests
class ColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class TqexVarcharNativeSegInput(ctypes.Structure):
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


assert ctypes.sizeof(TqexTcrColumnView) == 88
assert ctypes.sizeof(TqexTcrTableDesc) == 24
assert ctypes.sizeof(TqexExprProgramDesc) == 1872
assert ctypes.sizeof(TqexJoinKeySpec) == 32
assert ctypes.sizeof(TqexJoinBloomFilterHandle) == 56
assert ctypes.sizeof(TqexJoinPlanDesc) == 80
assert ctypes.sizeof(TqexJoinResultDesc) == 72
assert ctypes.sizeof(TqexGroupKeySpec) == 32
assert ctypes.sizeof(TqexGroupAggSpec) == 32
assert ctypes.sizeof(TqexGroupAggPlanDesc) == 88
assert ctypes.sizeof(TqexGroupAggResultDesc) == 64


# ---------------------------------------------------------------------------
# GPU Runtime Helper (resolves exact libcudart / libamdhip64 linked via ldd)
# ---------------------------------------------------------------------------


class GpuRuntime:
    MEMCPY_H2D = 1
    MEMCPY_D2H = 2

    def __init__(self, fast_lib_path: Path) -> None:
        if not fast_lib_path.is_file():
            pytest.skip(f"libtqex_rocm_fast.so not built at {fast_lib_path}")
        self.fast = ctypes.CDLL(str(fast_lib_path), mode=ctypes.RTLD_LOCAL)
        self._bind_join_symbols()
        self.rt, self._prefix = self._load_matching_gpu_runtime(fast_lib_path)
        self._bind_runtime_symbols()

    def _bind_join_symbols(self) -> None:
        self.fast.tqex_hash_join_v2_abi_version_v1.argtypes = []
        self.fast.tqex_hash_join_v2_abi_version_v1.restype = ctypes.c_uint32

        self.fast.tqex_hash_join_v2_core_eval_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexJoinPlanDesc),
            ctypes.POINTER(TqexJoinResultDesc),
            ctypes.c_int32,
        ]
        self.fast.tqex_hash_join_v2_core_eval_v1.restype = ctypes.c_int32

        self.fast.tqex_hash_join_v2_chained_probe_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.c_uint32,
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexJoinPlanDesc),
            ctypes.POINTER(TqexJoinResultDesc),
            ctypes.c_int32,
        ]
        self.fast.tqex_hash_join_v2_chained_probe_v1.restype = ctypes.c_int32

        self.fast.tqex_gpu_column_store_v1.argtypes = []
        self.fast.tqex_gpu_column_store_v1.restype = ctypes.c_void_p

    @staticmethod
    def _load_matching_gpu_runtime(fast_lib_path: Path) -> tuple[ctypes.CDLL, str]:
        ldd_out = subprocess.check_output(["ldd", str(fast_lib_path)], text=True, errors="replace")
        for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
            for line in ldd_out.splitlines():
                if needle in line:
                    m = re.search(r"=>\s+(\S+)", line)
                    if m and Path(m.group(1)).is_file():
                        return ctypes.CDLL(m.group(1), mode=ctypes.RTLD_LOCAL), prefix
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
        for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
            for line in maps_text.splitlines():
                parts = line.split()
                if len(parts) >= 6 and needle in parts[-1] and Path(parts[-1]).is_file():
                    return ctypes.CDLL(parts[-1], mode=ctypes.RTLD_LOCAL), prefix
        raise RuntimeError("Could not resolve linked libcudart.so or libamdhip64.so")

    def _bind_runtime_symbols(self) -> None:
        p = self._prefix
        self._malloc = getattr(self.rt, f"{p}Malloc")
        self._malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._malloc.restype = ctypes.c_int

        self._free = getattr(self.rt, f"{p}Free")
        self._free.argtypes = [ctypes.c_void_p]
        self._free.restype = ctypes.c_int

        self._memcpy = getattr(self.rt, f"{p}Memcpy")
        self._memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self._memcpy.restype = ctypes.c_int

        self._memset = getattr(self.rt, f"{p}Memset")
        self._memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self._memset.restype = ctypes.c_int

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p(0)
        rc = self._malloc(ctypes.byref(ptr), max(1, int(nbytes)))
        assert rc == 0, f"{self._prefix}Malloc({nbytes}) failed rc={rc}"
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            rc = self._free(ctypes.c_void_p(ptr))
            assert rc == 0, f"{self._prefix}Free failed rc={rc}"

    def memset(self, ptr: int, byte_val: int, nbytes: int) -> None:
        if nbytes > 0:
            rc = self._memset(ctypes.c_void_p(ptr), int(byte_val), int(nbytes))
            assert rc == 0, f"{self._prefix}Memset failed rc={rc}"

    def upload(self, arr: np.ndarray) -> int:
        c_arr = np.ascontiguousarray(arr)
        ptr = self.alloc(c_arr.nbytes)
        if c_arr.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(ptr), ctypes.c_void_p(c_arr.ctypes.data), c_arr.nbytes, self.MEMCPY_H2D
            )
            assert rc == 0, f"{self._prefix}Memcpy H2D failed rc={rc}"
        return ptr

    def download(self, ptr: int, count: int, dtype) -> np.ndarray:
        out = np.empty(count, dtype=dtype)
        if out.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(out.ctypes.data), ctypes.c_void_p(ptr), out.nbytes, self.MEMCPY_D2H
            )
            assert rc == 0, f"{self._prefix}Memcpy D2H failed rc={rc}"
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


def make_fixed_col(pool: AllocPool, arr: np.ndarray, dtype: int, valid: np.ndarray | None = None) -> TqexTcrColumnView:
    d_data = pool.upload(arr) if len(arr) > 0 else 0
    d_vb = 0
    has_nulls = 0
    if valid is not None and len(arr) > 0:
        d_vb = pool.upload(pack_validity(valid))
        has_nulls = 1
    return TqexTcrColumnView(
        data=ctypes.c_void_p(d_data) if d_data else None,
        offsets=None,
        lengths=None,
        valid_bits=ctypes.c_void_p(d_vb) if d_vb else None,
        row_count=len(arr),
        byte_count=0,
        dtype=dtype,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=has_nulls,
    )


def make_flat_varchar_col(pool: AllocPool, rows: list[str | None]) -> TqexTcrColumnView:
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
    return TqexTcrColumnView(
        data=ctypes.c_void_p(d_data) if d_data else None,
        offsets=ctypes.c_void_p(d_off) if d_off else None,
        lengths=ctypes.c_void_p(d_len) if d_len else None,
        valid_bits=ctypes.c_void_p(d_vb) if d_vb else None,
        row_count=n,
        byte_count=cur,
        dtype=TQEX_TCR_VARCHAR,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=has_nulls,
    )


def make_table(cols: list[TqexTcrColumnView], row_count: int) -> tuple[TqexTcrTableDesc, object]:
    arr = (TqexTcrColumnView * len(cols))(*cols)
    return TqexTcrTableDesc(num_cols=len(cols), _pad=0, row_count=row_count, cols=arr), arr


def make_expr_program(
    instrs: list[TqexExprInstr],
    output_reg: int,
    output_dtype: int,
    num_inputs: int,
    max_live_regs: int = 8,
    collation_non_binary: int = 0,
) -> TqexExprProgramDesc:
    p = TqexExprProgramDesc()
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
    seg = TqexVarcharNativeSegInput()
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
    seg = TqexVarcharNativeSegInput()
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
    """Extracts clear_all, upload_varchar_native_comp, and dict_builder_* from GpuColumnStoreAPI."""
    api_ptr = gpu.fast.tqex_gpu_column_store_v1()
    assert api_ptr
    # Function pointer indices in GpuColumnStoreAPI (native/include/tqex_gpu_column_store_c_api.h):
    # 0:has_col, 1:upload_fixed, 2:upload_varchar_flat, 3:upload_varchar_comp, 4:clear_all,
    # 5:resident_bytes, 6:dict_builder_create, 7:push_dict_seg, 8:push_fsst_seg,
    # 9:push_flat_rows, 10:mark_nulls, 11:finish, 12:destroy, ...
    # 30:upload_fixed_comp, 31:upload_varchar_native_comp
    fn_ptrs = (ctypes.c_void_p * 42).from_address(api_ptr)
    clear_all = ctypes.CFUNCTYPE(None)(fn_ptrs[4])
    dict_create = ctypes.CFUNCTYPE(ctypes.c_void_p, ColKey, ctypes.c_uint64)(fn_ptrs[6])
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
        ColKey,
        ctypes.POINTER(TqexVarcharNativeSegInput),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(fn_ptrs[31])
    return {
        "clear_all": clear_all,
        "upload_vnative": upload_vnative,
        "dict_create": dict_create,
        "dict_push_flat": dict_push_flat,
        "dict_mark_nulls": dict_mark_nulls,
        "dict_finish": dict_finish,
        "dict_destroy": dict_destroy,
    }


def _upload_global_dict_col(store, table_hash: int, col_idx: int, rows: list[str | None]) -> TqexTcrColumnView:
    n = len(rows)
    ck = ColKey(table_hash=table_hash, row_count=n, col_idx=col_idx, _pad=0)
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
    return TqexTcrColumnView(
        row_count=n,
        dtype=TQEX_TCR_VARCHAR,
        storage_kind=TQEX_TCR_STORAGE_VARCHAR_DICT_REF,
        has_nulls=1 if any(s is None for s in rows) else 0,
        ref_table_hash=table_hash,
        ref_table_rows=n,
        ref_col_idx=col_idx,
    )


@pytest.fixture(scope="module")
def gpu() -> GpuRuntime:
    return GpuRuntime(FAST_GPU_LIB)


# ---------------------------------------------------------------------------
# 0. Zero-LibTorch Subprocess Isolation & ABI Checks
# ---------------------------------------------------------------------------


def test_zero_libtorch_isolation_and_abi_version(gpu: GpuRuntime) -> None:
    assert gpu.fast.tqex_hash_join_v2_abi_version_v1() == 1
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "lib.tqex_hash_join_v2_abi_version_v1.argtypes = []; "
        "lib.tqex_hash_join_v2_abi_version_v1.restype = ctypes.c_uint32; "
        "assert lib.tqex_hash_join_v2_abi_version_v1() == 1; "
        "assert hasattr(lib, 'tqex_hash_join_v2_core_eval_v1'); "
        "assert hasattr(lib, 'tqex_hash_join_v2_chained_probe_v1'); "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtqex_libtorch.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtqex_rocm_fast.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_fail_closed_non_binary_collation_and_validation(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        b_col = make_flat_varchar_col(pool, ["alpha", "beta"])
        p_col = make_flat_varchar_col(pool, ["beta", "gamma"])
        bt, _bk = make_table([b_col], 2)
        pt, _pk = make_table([p_col], 2)

        d_po = pool.alloc(16 * 4)
        d_bo = pool.alloc(16 * 4)
        res = TqexJoinResultDesc(
            capacity_pairs=16, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
        )

        # 1. collation_is_non_binary = 1 on key -> TQEX_JOIN_ERR_NON_BINARY_COLLATION (-3)
        ks = (TqexJoinKeySpec * 1)(
            TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0, collation_is_non_binary=1)
        )
        plan = TqexJoinPlanDesc(
            join_kind=TQEX_JOIN_INNER, variant_hint=TQEX_JOIN_VARIANT_AUTO, num_keys=1, keys=ks
        )
        rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TQEX_JOIN_ERR_NON_BINARY_COLLATION

        # 2. collation_is_non_binary = 1 on residual expr -> -3
        ks[0].collation_is_non_binary = 0
        bad_prog = make_expr_program(
            [TqexExprInstr(opcode=TQEX_EOP_CONSTANT, dst_reg=0, result_type=TQEX_TCR_BOOL, imm_i64=1)],
            output_reg=0,
            output_dtype=TQEX_TCR_BOOL,
            num_inputs=2,
            collation_non_binary=1,
        )
        plan.residual_expr_or_null = ctypes.pointer(bad_prog)
        rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TQEX_JOIN_ERR_NON_BINARY_COLLATION

        # 3. Buffer too small -> TQEX_JOIN_ERR_BUFFER_TOO_SMALL (-7) with exact required count
        plan.residual_expr_or_null = None
        small_res = TqexJoinResultDesc(
            capacity_pairs=0, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
        )
        rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(small_res), 0
        )
        assert rc == TQEX_JOIN_ERR_BUFFER_TOO_SMALL
        assert small_res.out_match_count == 1

        # 4. Unsupported range cmp_op on core hash join -> TQEX_JOIN_ERR_UNSUPPORTED (-2)
        ks[0].cmp_op = TQEX_JOIN_CMP_LT
        rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
            ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TQEX_JOIN_ERR_UNSUPPORTED


# ---------------------------------------------------------------------------
# 1. ALL 8 SQL Join Kinds Across J1, J2, J3 vs DuckDB 1.3.0 Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
        TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_all_8_join_kinds_vs_duckdb_oracle(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build has duplicates (key 10 twice, key 20 thrice), unique key 30, unmatched 40, and NULL
        b_vals = [10, 10, 20, 20, 20, 30, 40, None, 50]
        # Probe has matching dup keys, unique match 30, unmatched 99 & 100, and NULLs
        p_vals = [10, 20, 30, 99, None, 10, 100, None, 50]

        con.execute("CREATE TABLE b(bid INT, k BIGINT)")
        con.executemany("INSERT INTO b VALUES (?, ?)", [(i, v) for i, v in enumerate(b_vals)])
        con.execute("CREATE TABLE p(pid INT, k BIGINT)")
        con.executemany("INSERT INTO p VALUES (?, ?)", [(i, v) for i, v in enumerate(p_vals)])

        b_np = np.array([0 if v is None else v for v in b_vals], dtype=np.int64)
        b_v = np.array([v is not None for v in b_vals], dtype=np.bool_)
        p_np = np.array([0 if v is None else v for v in p_vals], dtype=np.int64)
        p_v = np.array([v is not None for v in p_vals], dtype=np.bool_)

        with AllocPool(gpu) as pool:
            bc = make_fixed_col(pool, b_np, TQEX_TCR_I64, b_v)
            pc = make_fixed_col(pool, p_np, TQEX_TCR_I64, p_v)
            bt, _bk = make_table([bc], len(b_vals))
            pt, _pk = make_table([pc], len(p_vals))

            cap = 256
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)
            d_mv = pool.alloc(len(p_vals), fill_byte=0xAA)
            d_mvb = pool.alloc(((len(p_vals) + 63) // 64) * 8, fill_byte=0xFF)
            ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            def run_join(kind: int, build_tbl=bt, probe_tbl=pt):
                plan = TqexJoinPlanDesc(
                    join_kind=kind, variant_hint=variant_hint, num_keys=1, keys=ks
                )
                res = TqexJoinResultDesc(
                    capacity_pairs=cap,
                    d_probe_row_ids_out=d_po,
                    d_build_row_ids_out=d_bo,
                    d_mark_values_out=d_mv,
                    d_mark_valid_bits_out=d_mvb,
                )
                rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(build_tbl),
                    ctypes.byref(probe_tbl),
                    ctypes.byref(plan),
                    ctypes.byref(res),
                    0,
                )
                return rc, res

            def get_pairs(res: TqexJoinResultDesc) -> list[tuple[int, int]]:
                cnt = int(res.out_match_count)
                if cnt == 0:
                    return []
                po = gpu.download(d_po, cnt, np.int32)
                bo = gpu.download(d_bo, cnt, np.int32)
                return sorted((int(po[i]), int(bo[i])) for i in range(cnt))

            # 1. INNER
            rc, res = run_join(TQEX_JOIN_INNER)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            assert res.max_chain_len_observed >= 3
            exp = sorted(con.execute("SELECT p.pid, b.bid FROM p INNER JOIN b ON p.k = b.k").fetchall())
            assert get_pairs(res) == exp

            # 2. LEFT
            rc, res = run_join(TQEX_JOIN_LEFT)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            exp = sorted(
                (r[0], -1 if r[1] is None else r[1])
                for r in con.execute("SELECT p.pid, b.bid FROM p LEFT JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp

            # 3. RIGHT
            rc, res = run_join(TQEX_JOIN_RIGHT)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            exp = sorted(
                (-1 if r[0] is None else r[0], r[1])
                for r in con.execute("SELECT p.pid, b.bid FROM p RIGHT JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp

            # 4. FULL
            rc, res = run_join(TQEX_JOIN_FULL)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            exp = sorted(
                (-1 if r[0] is None else r[0], -1 if r[1] is None else r[1])
                for r in con.execute("SELECT p.pid, b.bid FROM p FULL JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp

            # 5. SEMI
            rc, res = run_join(TQEX_JOIN_SEMI)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            got_semi = get_pairs(res)
            exp_pids = sorted(r[0] for r in con.execute("SELECT p.pid FROM p SEMI JOIN b ON p.k = b.k").fetchall())
            assert [p for p, _ in got_semi] == exp_pids
            for p_id, b_id in got_semi:
                assert b_id >= 0 and p_vals[p_id] == b_vals[b_id]

            # 6. ANTI
            rc, res = run_join(TQEX_JOIN_ANTI)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            exp_anti = sorted(
                (r[0], -1) for r in con.execute("SELECT p.pid FROM p ANTI JOIN b ON p.k = b.k").fetchall()
            )
            assert get_pairs(res) == exp_anti

            # 7a. MARK (build HAS NULL)
            rc, res = run_join(TQEX_JOIN_MARK)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            assert res.out_match_count == len(p_vals)
            mv = gpu.download(d_mv, len(p_vals), np.uint8)
            mw = gpu.download(d_mvb, (len(p_vals) + 63) // 64, np.uint64)
            assert_tail_bits_zero(mw, len(p_vals))
            mv_valid = unpack_validity(mw, len(p_vals))
            got_mark = [None if not mv_valid[i] else bool(mv[i]) for i in range(len(p_vals))]
            exp_mark = [
                r[1] for r in con.execute("SELECT p.pid, p.k IN (SELECT k FROM b) FROM p ORDER BY p.pid").fetchall()
            ]
            assert got_mark == exp_mark

            # 7b. MARK (build WITHOUT NULL -> unmatched non-NULL probe rows MUST be False!)
            b_nonull_vals = [10, 20, 30, 50]
            b_nn_col = make_fixed_col(pool, np.array(b_nonull_vals, np.int64), TQEX_TCR_I64)
            bt_nn, _bnnk = make_table([b_nn_col], len(b_nonull_vals))
            rc, res = run_join(TQEX_JOIN_MARK, build_tbl=bt_nn)
            assert rc == TQEX_JOIN_OK
            mv = gpu.download(d_mv, len(p_vals), np.uint8)
            mw = gpu.download(d_mvb, (len(p_vals) + 63) // 64, np.uint64)
            assert_tail_bits_zero(mw, len(p_vals))
            mv_valid = unpack_validity(mw, len(p_vals))
            got_mark = [None if not mv_valid[i] else bool(mv[i]) for i in range(len(p_vals))]
            exp_mark = [
                r[1]
                for r in con.execute(
                    "SELECT p.pid, p.k IN (SELECT k FROM b WHERE k IS NOT NULL) FROM p ORDER BY p.pid"
                ).fetchall()
            ]
            assert got_mark == exp_mark

            # 8a. SINGLE (0 or 1 match -> succeeds, matches DuckDB scalar subquery)
            rc, res = run_join(TQEX_JOIN_SINGLE, build_tbl=bt_nn)
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            con.execute("CREATE OR REPLACE TABLE b_uniq(bid INT, k BIGINT)")
            con.executemany("INSERT INTO b_uniq VALUES (?, ?)", [(i, v) for i, v in enumerate(b_nonull_vals)])
            exp_single = sorted(
                (r[0], -1 if r[1] is None else r[1])
                for r in con.execute(
                    "SELECT p.pid, (SELECT b_uniq.bid FROM b_uniq WHERE b_uniq.k = p.k) FROM p"
                ).fetchall()
            )
            assert get_pairs(res) == exp_single

            # 8b. SINGLE (> 1 match -> MUST return TQEX_JOIN_SINGLE_MULTI_MATCH == -5!)
            rc, res = run_join(TQEX_JOIN_SINGLE, build_tbl=bt)
            assert rc == TQEX_JOIN_SINGLE_MULTI_MATCH
            with pytest.raises(duckdb.InvalidInputException):
                con.execute("SELECT p.pid, (SELECT b.bid FROM b WHERE b.k = p.k) FROM p").fetchall()
    finally:
        con.close()


def test_empty_build_and_empty_probe_all_8_kinds(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        nonempty = make_fixed_col(pool, np.array([1, 2, 3], dtype=np.int64), TQEX_TCR_I64)
        empty = make_fixed_col(pool, np.empty(0, dtype=np.int64), TQEX_TCR_I64)
        t_ne, _k1 = make_table([nonempty], 3)
        t_em, _k2 = make_table([empty], 0)

        d_po = pool.alloc(16 * 4)
        d_bo = pool.alloc(16 * 4)
        d_mv = pool.alloc(8, fill_byte=0xAA)
        d_mvb = pool.alloc(8, fill_byte=0x00)
        ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

        # Empty build, non-empty probe
        for kind, exp_cnt in [
            (TQEX_JOIN_INNER, 0),
            (TQEX_JOIN_SEMI, 0),
            (TQEX_JOIN_RIGHT, 0),
            (TQEX_JOIN_LEFT, 3),
            (TQEX_JOIN_FULL, 3),
            (TQEX_JOIN_ANTI, 3),
            (TQEX_JOIN_SINGLE, 3),
            (TQEX_JOIN_MARK, 3),
        ]:
            plan = TqexJoinPlanDesc(join_kind=kind, variant_hint=TQEX_JOIN_VARIANT_AUTO, num_keys=1, keys=ks)
            res = TqexJoinResultDesc(
                capacity_pairs=16,
                d_probe_row_ids_out=d_po,
                d_build_row_ids_out=d_bo,
                d_mark_values_out=d_mv,
                d_mark_valid_bits_out=d_mvb,
            )
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(t_em), ctypes.byref(t_ne), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            assert res.out_match_count == exp_cnt
            if kind == TQEX_JOIN_MARK:
                mv = gpu.download(d_mv, 3, np.uint8)
                mw = gpu.download(d_mvb, 1, np.uint64)
                assert_tail_bits_zero(mw, 3)
                assert list(mv) == [0, 0, 0]
                assert list(unpack_validity(mw, 3)) == [True, True, True]
            elif exp_cnt == 3:
                po = list(gpu.download(d_po, 3, np.int32))
                bo = list(gpu.download(d_bo, 3, np.int32))
                assert sorted(zip(po, bo)) == [(0, -1), (1, -1), (2, -1)]

        # Non-empty build, empty probe
        for kind, exp_cnt in [
            (TQEX_JOIN_INNER, 0),
            (TQEX_JOIN_LEFT, 0),
            (TQEX_JOIN_SEMI, 0),
            (TQEX_JOIN_ANTI, 0),
            (TQEX_JOIN_MARK, 0),
            (TQEX_JOIN_SINGLE, 0),
            (TQEX_JOIN_RIGHT, 3),
            (TQEX_JOIN_FULL, 3),
        ]:
            plan = TqexJoinPlanDesc(join_kind=kind, variant_hint=TQEX_JOIN_VARIANT_AUTO, num_keys=1, keys=ks)
            res = TqexJoinResultDesc(capacity_pairs=16, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(t_ne), ctypes.byref(t_em), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            assert res.out_match_count == exp_cnt
            if exp_cnt == 3:
                po = list(gpu.download(d_po, 3, np.int32))
                bo = list(gpu.download(d_bo, 3, np.int32))
                assert sorted(zip(po, bo)) == [(-1, 0), (-1, 1), (-1, 2)]


# ---------------------------------------------------------------------------
# 2. Multi-Key Mixed (I64 + F64(NaN/-0.0) + VARCHAR) & IS NOT DISTINCT FROM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
        TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_multi_key_mixed_nan_negzero_varchar_and_ndf(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        nan_a = float64_from_bits(0x7FF8000000000000)
        nan_b = float64_from_bits(0xFFF8000000001234)  # distinct NaN payload!

        # Long strings with identical 8-byte prefix ("prefix00...") test Stage-3 exact byte eq!
        b_i64 = [1, 1, 2, 3, None, 4, 5]
        b_f64 = [-0.0, nan_a, 3.5, math.inf, 1.0, 2.5, 0.0]
        b_str = [
            "prefix00_alpha_long",
            "caf\u00e9",
            "prefix00_beta_long",
            "",
            "null_key",
            None,
            "prefix00_gamma_long",
        ]

        p_i64 = [1, 1, 2, 3, None, 4, 5, 1]
        p_f64 = [+0.0, nan_b, 3.5, math.inf, 1.0, 2.5, -0.0, +0.0]
        p_str = [
            "prefix00_alpha_long",
            "caf\u00e9",
            "prefix00_beta_DIFF",  # differs only after 8-byte prefix!
            "",
            "null_key",
            None,
            "prefix00_gamma_long",
            "prefix00_alpha_long",
        ]

        con.execute("CREATE TABLE bm(bid INT, k0 BIGINT, k1 DOUBLE, k2 VARCHAR)")
        con.executemany(
            "INSERT INTO bm VALUES (?, ?, ?, ?)",
            [(i, b_i64[i], float(b_f64[i]), b_str[i]) for i in range(len(b_i64))],
        )
        con.execute("CREATE TABLE pm(pid INT, k0 BIGINT, k1 DOUBLE, k2 VARCHAR)")
        con.executemany(
            "INSERT INTO pm VALUES (?, ?, ?, ?)",
            [(i, p_i64[i], float(p_f64[i]), p_str[i]) for i in range(len(p_i64))],
        )

        with AllocPool(gpu) as pool:
            b_c0 = make_fixed_col(
                pool,
                np.array([0 if v is None else v for v in b_i64], np.int64),
                TQEX_TCR_I64,
                np.array([v is not None for v in b_i64], np.bool_),
            )
            b_c1 = make_fixed_col(pool, np.array(b_f64, np.float64), TQEX_TCR_F64)
            b_c2 = make_flat_varchar_col(pool, b_str)
            bt, _bk = make_table([b_c0, b_c1, b_c2], len(b_i64))

            p_c0 = make_fixed_col(
                pool,
                np.array([0 if v is None else v for v in p_i64], np.int64),
                TQEX_TCR_I64,
                np.array([v is not None for v in p_i64], np.bool_),
            )
            p_c1 = make_fixed_col(pool, np.array(p_f64, np.float64), TQEX_TCR_F64)
            p_c2 = make_flat_varchar_col(pool, p_str)
            pt, _pk = make_table([p_c0, p_c1, p_c2], len(p_i64))

            cap = 128
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)

            # Standard equi-join (NULL != NULL, NaN == NaN, -0.0 == +0.0)
            ks = (TqexJoinKeySpec * 3)(
                TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0),
                TqexJoinKeySpec(build_col_idx=1, probe_col_idx=1),
                TqexJoinKeySpec(build_col_idx=2, probe_col_idx=2),
            )
            plan = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_INNER, variant_hint=variant_hint, num_keys=3, keys=ks
            )
            res = TqexJoinResultDesc(
                capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
            )
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK and res.executed_variant == variant_hint
            cnt = int(res.out_match_count)
            got = sorted(
                zip(
                    gpu.download(d_po, cnt, np.int32).tolist(),
                    gpu.download(d_bo, cnt, np.int32).tolist(),
                )
            )
            exp = sorted(
                con.execute(
                    "SELECT pm.pid, bm.bid FROM pm INNER JOIN bm "
                    "ON pm.k0 = bm.k0 AND pm.k1 = bm.k1 AND pm.k2 = bm.k2"
                ).fetchall()
            )
            assert got == exp

            # IS NOT DISTINCT FROM on k0 (via spec flag) & k2 (via mask bit 2) -> NULL == NULL!
            ks_ndf = (TqexJoinKeySpec * 3)(
                TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0, is_not_distinct_from=1),
                TqexJoinKeySpec(build_col_idx=1, probe_col_idx=1),
                TqexJoinKeySpec(build_col_idx=2, probe_col_idx=2),
            )
            plan_ndf = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_INNER,
                variant_hint=variant_hint,
                num_keys=3,
                is_not_distinct_from_mask=(1 << 2),
                keys=ks_ndf,
            )
            res_ndf = TqexJoinResultDesc(
                capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
            )
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan_ndf), ctypes.byref(res_ndf), 0
            )
            assert rc == TQEX_JOIN_OK
            cnt = int(res_ndf.out_match_count)
            got_ndf = sorted(
                zip(
                    gpu.download(d_po, cnt, np.int32).tolist(),
                    gpu.download(d_bo, cnt, np.int32).tolist(),
                )
            )
            exp_ndf = sorted(
                con.execute(
                    "SELECT pm.pid, bm.bid FROM pm INNER JOIN bm "
                    "ON pm.k0 IS NOT DISTINCT FROM bm.k0 AND pm.k1 = bm.k1 "
                    "AND pm.k2 IS NOT DISTINCT FROM bm.k2"
                ).fetchall()
            )
            assert got_ndf == exp_ndf
            assert (4, 4) in got_ndf and (5, 5) in got_ndf
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 3. Heterogeneous String Encodings (Flat vs GlobalDict vs LocalDict vs FSST)
# ---------------------------------------------------------------------------


def test_heterogeneous_string_encodings_flat_dict_localdict_fsst(gpu: GpuRuntime) -> None:
    store = _get_store_fns(gpu)
    store["clear_all"]()
    con = duckdb.connect(config={"threads": "4"})
    try:
        b_rows = [
            "https://example.com/a",
            "https://example.com/b",
            "caf\u00e9-long-token",
            "",
            None,
            "https://example.com/a",
            "prefix00_unique",
        ]
        p_rows = [
            "https://example.com/b",
            "",
            None,
            "https://example.com/a",
            "missing-key",
            "caf\u00e9-long-token",
        ]
        con.execute("CREATE TABLE bs(bid INT, s VARCHAR)")
        con.executemany("INSERT INTO bs VALUES (?, ?)", [(i, v) for i, v in enumerate(b_rows)])
        con.execute("CREATE TABLE ps(pid INT, s VARCHAR)")
        con.executemany("INSERT INTO ps VALUES (?, ?)", [(i, v) for i, v in enumerate(p_rows)])
        exp_inner = sorted(con.execute("SELECT ps.pid, bs.bid FROM ps INNER JOIN bs ON ps.s = bs.s").fetchall())
        exp_ndf = sorted(
            con.execute("SELECT ps.pid, bs.bid FROM ps INNER JOIN bs ON ps.s IS NOT DISTINCT FROM bs.s").fetchall()
        )

        # Upload FSST single-seg native column for build
        fsst_syms = [b"https://", b"example.", b".com/", b"caf", b"\xc3\xa9", b"prefix00"]
        seg_fsst, _k_fsst = _encode_fsst_seg(0, b_rows, fsst_syms)
        ck_fsst = ColKey(table_hash=0xBEEF1001, row_count=len(b_rows), col_idx=0, _pad=0)
        assert store["upload_vnative"](ck_fsst, ctypes.byref(seg_fsst), 1, len(b_rows), 1) == 0
        v_fsst = TqexTcrColumnView(
            row_count=len(b_rows),
            dtype=TQEX_TCR_VARCHAR,
            storage_kind=TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
            ref_table_hash=0xBEEF1001,
            ref_table_rows=len(b_rows),
            ref_col_idx=0,
        )

        # Upload LocalDict single-seg native column for probe
        seg_ld, _k_ld = _encode_local_dict_seg(0, p_rows)
        ck_ld = ColKey(table_hash=0xBEEF1002, row_count=len(p_rows), col_idx=0, _pad=0)
        assert store["upload_vnative"](ck_ld, ctypes.byref(seg_ld), 1, len(p_rows), 1) == 0
        v_ld = TqexTcrColumnView(
            row_count=len(p_rows),
            dtype=TQEX_TCR_VARCHAR,
            storage_kind=TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
            ref_table_hash=0xBEEF1002,
            ref_table_rows=len(p_rows),
            ref_col_idx=0,
        )

        # Upload GlobalDict column for probe
        v_gdict = _upload_global_dict_col(store, 0xBEEF1003, 0, p_rows)

        # Upload multi-segment mixed native column (LocalDict + FSST) for build
        seg_m0, _km0 = _encode_local_dict_seg(0, b_rows[:3])
        seg_m1, _km1 = _encode_fsst_seg(3, b_rows[3:], fsst_syms)
        segs_m = (TqexVarcharNativeSegInput * 2)(seg_m0, seg_m1)
        ck_mix = ColKey(table_hash=0xBEEF1004, row_count=len(b_rows), col_idx=0, _pad=0)
        assert store["upload_vnative"](ck_mix, segs_m, 2, len(b_rows), 1) == 0
        v_mix = TqexTcrColumnView(
            row_count=len(b_rows),
            dtype=TQEX_TCR_VARCHAR,
            storage_kind=TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
            ref_table_hash=0xBEEF1004,
            ref_table_rows=len(b_rows),
            ref_col_idx=0,
        )

        with AllocPool(gpu) as pool:
            v_flat_p = make_flat_varchar_col(pool, p_rows)
            d_po = pool.alloc(128 * 4)
            d_bo = pool.alloc(128 * 4)

            pairs_to_test = [
                ("FSST_vs_Flat", v_fsst, v_flat_p),
                ("FSST_vs_LocalDict", v_fsst, v_ld),
                ("FSST_vs_GlobalDict", v_fsst, v_gdict),
                ("MixedMultiSeg_vs_GlobalDict", v_mix, v_gdict),
            ]
            for _label, bc, pc in pairs_to_test:
                bt, _bk = make_table([bc], len(b_rows))
                pt, _pk = make_table([pc], len(p_rows))
                for ndf, expected in ((0, exp_inner), (1, exp_ndf)):
                    ks = (TqexJoinKeySpec * 1)(
                        TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0, is_not_distinct_from=ndf)
                    )
                    plan = TqexJoinPlanDesc(
                        join_kind=TQEX_JOIN_INNER,
                        variant_hint=TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
                        num_keys=1,
                        keys=ks,
                    )
                    res = TqexJoinResultDesc(
                        capacity_pairs=128, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
                    )
                    rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                        ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                    )
                    assert rc == TQEX_JOIN_OK
                    cnt = int(res.out_match_count)
                    got = sorted(
                        zip(
                            gpu.download(d_po, cnt, np.int32).tolist(),
                            gpu.download(d_bo, cnt, np.int32).tolist(),
                        )
                    )
                    assert got == expected
    finally:
        store["clear_all"]()
        con.close()


# ---------------------------------------------------------------------------
# 4. Residual Non-Equi Predicate, Overflow, Computed Expr Keys, & Bloom Pushdown
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
        TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_residual_predicate_and_overflow_and_bloom_pushdown(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build: (col0=k, col1=bv); Probe: (col0=k, col1=pv)
        # Combined cols for residual: [0]=b.k, [1]=b.bv, [2]=p.k, [3]=p.pv
        b_k = np.array([10, 10, 10, 20, 20, 30], dtype=np.int64)
        b_v = np.array([5, 15, 25, 10, 50, 100], dtype=np.int64)
        p_k = np.array([10, 20, 30, 5, 999, 10], dtype=np.int64)
        p_v = np.array([20, 30, 50, 10, 10, 10], dtype=np.int64)

        con.execute("CREATE TABLE br(bid INT, k BIGINT, bv BIGINT)")
        con.executemany("INSERT INTO br VALUES (?, ?, ?)", [(i, int(b_k[i]), int(b_v[i])) for i in range(len(b_k))])
        con.execute("CREATE TABLE pr(pid INT, k BIGINT, pv BIGINT)")
        con.executemany("INSERT INTO pr VALUES (?, ?, ?)", [(i, int(p_k[i]), int(p_v[i])) for i in range(len(p_k))])

        # Residual predicate: b.bv < p.pv  (col[1] < col[3])
        res_prog = make_expr_program(
            [
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TQEX_TCR_I64),
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TQEX_TCR_I64),
                TqexExprInstr(
                    opcode=TQEX_EOP_LESS_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_BOOL
                ),
            ],
            output_reg=2,
            output_dtype=TQEX_TCR_BOOL,
            num_inputs=4,
        )

        bloom_words, mn, mx, has_zm = build_i64_bloom_host(b_k, None, num_blocks=8)

        with AllocPool(gpu) as pool:
            bt, _bk = make_table(
                [make_fixed_col(pool, b_k, TQEX_TCR_I64), make_fixed_col(pool, b_v, TQEX_TCR_I64)],
                len(b_k),
            )
            pt, _pk = make_table(
                [make_fixed_col(pool, p_k, TQEX_TCR_I64), make_fixed_col(pool, p_v, TQEX_TCR_I64)],
                len(p_k),
            )
            d_bwords = pool.upload(bloom_words)
            bloom_h = TqexJoinBloomFilterHandle(
                d_bloom_words=d_bwords,
                num_blocks=8,
                build_row_count=len(b_k),
                has_i64_zonemap=1 if has_zm else 0,
                min_i64=mn,
                max_i64=mx,
                device_id=0,
            )

            d_po = pool.alloc(128 * 4)
            d_bo = pool.alloc(128 * 4)
            ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            for kind, sql in [
                (TQEX_JOIN_INNER, "SELECT pr.pid, br.bid FROM pr INNER JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TQEX_JOIN_LEFT, "SELECT pr.pid, br.bid FROM pr LEFT JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TQEX_JOIN_RIGHT, "SELECT pr.pid, br.bid FROM pr RIGHT JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TQEX_JOIN_SEMI, "SELECT pr.pid, 0 FROM pr SEMI JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
                (TQEX_JOIN_ANTI, "SELECT pr.pid, -1 FROM pr ANTI JOIN br ON pr.k = br.k AND br.bv < pr.pv"),
            ]:
                plan = TqexJoinPlanDesc(
                    join_kind=kind,
                    variant_hint=variant_hint,
                    num_keys=1,
                    keys=ks,
                    residual_expr_or_null=ctypes.pointer(res_prog),
                    bloom_pushdown_or_null=ctypes.pointer(bloom_h),
                )
                res = TqexJoinResultDesc(
                    capacity_pairs=128, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
                )
                rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TQEX_JOIN_OK
                assert res.bloom_pruned_rows >= 2  # keys 5 (<10) and 999 (>30) pruned!
                cnt = int(res.out_match_count)
                got = sorted(
                    zip(
                        gpu.download(d_po, cnt, np.int32).tolist(),
                        gpu.download(d_bo, cnt, np.int32).tolist(),
                    )
                )
                exp = sorted(
                    (-1 if r[0] is None else r[0], -1 if r[1] is None else r[1])
                    for r in con.execute(sql).fetchall()
                )
                if kind == TQEX_JOIN_SEMI:
                    assert [p for p, _ in got] == [p for p, _ in exp]
                else:
                    assert got == exp

            # Residual checked I64 overflow -> TQEX_JOIN_ERR_EXPR_OVERFLOW (-8)!
            b_ov = np.array([10], dtype=np.int64)
            b_big = np.array([np.iinfo(np.int64).max], dtype=np.int64)
            p_ov = np.array([10], dtype=np.int64)
            p_one = np.array([1], dtype=np.int64)
            bt_ov, _k1 = make_table(
                [make_fixed_col(pool, b_ov, TQEX_TCR_I64), make_fixed_col(pool, b_big, TQEX_TCR_I64)], 1
            )
            pt_ov, _k2 = make_table(
                [make_fixed_col(pool, p_ov, TQEX_TCR_I64), make_fixed_col(pool, p_one, TQEX_TCR_I64)], 1
            )
            ovf_prog = make_expr_program(
                [
                    TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TQEX_TCR_I64),
                    TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TQEX_TCR_I64),
                    TqexExprInstr(
                        opcode=TQEX_EOP_ADD, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_I64, flags=2
                    ),
                    TqexExprInstr(opcode=TQEX_EOP_CONSTANT, dst_reg=3, result_type=TQEX_TCR_I64, imm_i64=0),
                    TqexExprInstr(
                        opcode=TQEX_EOP_GREATER_THAN,
                        dst_reg=4,
                        src0_reg=2,
                        src1_reg=3,
                        result_type=TQEX_TCR_BOOL,
                    ),
                ],
                output_reg=4,
                output_dtype=TQEX_TCR_BOOL,
                num_inputs=4,
            )
            plan_ov = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_INNER,
                variant_hint=variant_hint,
                num_keys=1,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(ovf_prog),
            )
            res_ov = TqexJoinResultDesc(
                capacity_pairs=16, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
            )
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(bt_ov), ctypes.byref(pt_ov), ctypes.byref(plan_ov), ctypes.byref(res_ov), 0
            )
            assert rc == TQEX_JOIN_ERR_EXPR_OVERFLOW
    finally:
        con.close()


def test_computed_expr_join_key_vs_duckdb(gpu: GpuRuntime) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Join on (probe.x * 2 + 1) = build.y
        b_y = np.array([3, 7, 11, 15, 21], dtype=np.int64)
        p_x = np.array([1, 2, 3, 5, 7, 10], dtype=np.int64)
        con.execute("CREATE TABLE be(bid INT, y BIGINT)")
        con.executemany("INSERT INTO be VALUES (?, ?)", [(i, int(v)) for i, v in enumerate(b_y)])
        con.execute("CREATE TABLE pe(pid INT, x BIGINT)")
        con.executemany("INSERT INTO pe VALUES (?, ?)", [(i, int(v)) for i, v in enumerate(p_x)])

        probe_key_expr = make_expr_program(
            [
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TQEX_TCR_I64),
                TqexExprInstr(opcode=TQEX_EOP_CONSTANT, dst_reg=1, result_type=TQEX_TCR_I64, imm_i64=2),
                TqexExprInstr(
                    opcode=TQEX_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_I64
                ),
                TqexExprInstr(opcode=TQEX_EOP_CONSTANT, dst_reg=3, result_type=TQEX_TCR_I64, imm_i64=1),
                TqexExprInstr(
                    opcode=TQEX_EOP_ADD, dst_reg=4, src0_reg=2, src1_reg=3, result_type=TQEX_TCR_I64
                ),
            ],
            output_reg=4,
            output_dtype=TQEX_TCR_I64,
            num_inputs=1,
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table([make_fixed_col(pool, b_y, TQEX_TCR_I64)], len(b_y))
            pt, _pk = make_table([make_fixed_col(pool, p_x, TQEX_TCR_I64)], len(p_x))
            d_po = pool.alloc(64 * 4)
            d_bo = pool.alloc(64 * 4)
            ks = (TqexJoinKeySpec * 1)(
                TqexJoinKeySpec(
                    build_col_idx=0,
                    probe_col_idx=0,
                    has_expr_key=1,
                    build_expr_or_null=None,
                    probe_expr_or_null=ctypes.pointer(probe_key_expr),
                )
            )
            plan = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_INNER, variant_hint=TQEX_JOIN_VARIANT_J2_CHAINED_PROBE, num_keys=1, keys=ks
            )
            res = TqexJoinResultDesc(
                capacity_pairs=64, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
            )
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            cnt = int(res.out_match_count)
            got = sorted(
                zip(
                    gpu.download(d_po, cnt, np.int32).tolist(),
                    gpu.download(d_bo, cnt, np.int32).tolist(),
                )
            )
            exp = sorted(
                con.execute("SELECT pe.pid, be.bid FROM pe INNER JOIN be ON (pe.x * 2 + 1) = be.y").fetchall()
            )
            assert got == exp
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 5. J1 Direct-Bucket SMEM (2,500 rows) & J3 Large Scale Bounded Partitioning
# ---------------------------------------------------------------------------


def test_j1_2500_rows_smem_and_j3_large_scale_parity(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(42042)
    con = duckdb.connect(config={"threads": "4"})
    try:
        # 2,500 build rows (> 1024, <= 4096) exercises J1 2048-bucket SMEM broadcast path!
        b_k = rng.integers(0, 2200, size=2500, dtype=np.int64)
        p_k = rng.integers(0, 3000, size=12000, dtype=np.int64)

        con.execute("CREATE TABLE bs2(bid INT, k BIGINT)")
        con.execute("CREATE TABLE ps2(pid INT, k BIGINT)")
        con.register("b_df", {"bid": np.arange(len(b_k), dtype=np.int32), "k": b_k})
        con.register("p_df", {"pid": np.arange(len(p_k), dtype=np.int32), "k": p_k})
        con.execute("INSERT INTO bs2 SELECT bid, k FROM b_df")
        con.execute("INSERT INTO ps2 SELECT pid, k FROM p_df")

        exp_cnt, exp_sum = con.execute(
            "SELECT COUNT(*), SUM(CAST(ps2.pid AS BIGINT) * 10000 + bs2.bid) "
            "FROM ps2 INNER JOIN bs2 ON ps2.k = bs2.k"
        ).fetchone()

        with AllocPool(gpu) as pool:
            bt, _bk = make_table([make_fixed_col(pool, b_k, TQEX_TCR_I64)], len(b_k))
            pt, _pk = make_table([make_fixed_col(pool, p_k, TQEX_TCR_I64)], len(p_k))
            cap = int(exp_cnt) + 1024
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)
            ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            for vh, pbits in (
                (TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST, 0),
                (TQEX_JOIN_VARIANT_J2_CHAINED_PROBE, 0),
                (TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED, 6),
            ):
                plan = TqexJoinPlanDesc(
                    join_kind=TQEX_JOIN_INNER,
                    variant_hint=vh,
                    num_keys=1,
                    partition_bits=pbits,
                    keys=ks,
                )
                res = TqexJoinResultDesc(
                    capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo
                )
                rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TQEX_JOIN_OK
                assert res.executed_variant == vh
                assert res.out_match_count == exp_cnt
                po = gpu.download(d_po, exp_cnt, np.int32).astype(np.int64)
                bo = gpu.download(d_bo, exp_cnt, np.int32).astype(np.int64)
                assert int((po * 10000 + bo).sum()) == int(exp_sum)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 6. Zero-Materialization Probe->Expr->Agg Sink (J1/J2/J3 + 4-Way Star Chained!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_hint",
    [
        TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
        TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_zero_mat_probe_expr_agg_ungrouped_and_grouped(gpu: GpuRuntime, variant_hint: int) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build: [0]=k (I64), [1]=cat (I32), [2]=weight (I64)
        # Probe: [3]=k (I64), [4]=qty (I64), [5]=price (F64)
        b_k = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        b_cat = np.array([10, 20, 10, 30, 20], dtype=np.int32)
        b_w = np.array([2, 3, 5, 7, 11], dtype=np.int64)

        rng = np.random.default_rng(777)
        n_p = 400
        p_k = rng.integers(1, 7, size=n_p, dtype=np.int64)  # key 6 unmatched
        p_qty = rng.integers(-50, 200, size=n_p, dtype=np.int64)
        p_price = rng.uniform(1.0, 50.0, size=n_p).astype(np.float64)

        con.execute("CREATE TABLE zb(k BIGINT, cat INT, w BIGINT)")
        con.execute("CREATE TABLE zp(k BIGINT, qty BIGINT, price DOUBLE)")
        con.register("zb_df", {"k": b_k, "cat": b_cat, "w": b_w})
        con.register("zp_df", {"k": p_k, "qty": p_qty, "price": p_price})
        con.execute("INSERT INTO zb SELECT * FROM zb_df")
        con.execute("INSERT INTO zp SELECT * FROM zp_df")

        # Agg input expr: b.w * p.qty  (combined cols [2] * [4])
        mul_expr = make_expr_program(
            [
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=2, result_type=TQEX_TCR_I64),
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=4, result_type=TQEX_TCR_I64),
                TqexExprInstr(
                    opcode=TQEX_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_I64
                ),
            ],
            output_reg=2,
            output_dtype=TQEX_TCR_I64,
            num_inputs=6,
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table(
                [
                    make_fixed_col(pool, b_k, TQEX_TCR_I64),
                    make_fixed_col(pool, b_cat, TQEX_TCR_I32),
                    make_fixed_col(pool, b_w, TQEX_TCR_I64),
                ],
                len(b_k),
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, p_k, TQEX_TCR_I64),
                    make_fixed_col(pool, p_qty, TQEX_TCR_I64),
                    make_fixed_col(pool, p_price, TQEX_TCR_F64),
                ],
                n_p,
            )

            # Grouped by zb.cat (combined col 1): COUNT(*), SUM_I128(b.w * p.qty), SUM_F64(p.price), MIN(p.qty), MAX(p.qty)
            g_cap = 16
            d_kout = pool.alloc(g_cap * 4)
            d_kvb = pool.alloc(8)
            d_a0 = pool.alloc(g_cap * 8)
            d_a1 = pool.alloc(g_cap * 16)
            d_a2 = pool.alloc(g_cap * 8)
            d_a3 = pool.alloc(g_cap * 8)
            d_a4 = pool.alloc(g_cap * 8)
            d_avb = [pool.alloc(8) for _ in range(5)]

            out_kcols = (TqexTcrColumnView * 1)(
                TqexTcrColumnView(data=d_kout, valid_bits=d_kvb, dtype=TQEX_TCR_I32)
            )
            out_acols = (TqexTcrColumnView * 5)(
                TqexTcrColumnView(data=d_a0, valid_bits=d_avb[0], dtype=TQEX_TCR_I64),
                TqexTcrColumnView(data=d_a1, valid_bits=d_avb[1], dtype=TQEX_TCR_I128),
                TqexTcrColumnView(data=d_a2, valid_bits=d_avb[2], dtype=TQEX_TCR_F64),
                TqexTcrColumnView(data=d_a3, valid_bits=d_avb[3], dtype=TQEX_TCR_I64),
                TqexTcrColumnView(data=d_a4, valid_bits=d_avb[4], dtype=TQEX_TCR_I64),
            )
            g_keys = (TqexGroupKeySpec * 1)(TqexGroupKeySpec(col_idx=1))
            g_aggs = (TqexGroupAggSpec * 5)(
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_COUNT_STAR),
                TqexGroupAggSpec(
                    agg_op=TQEX_GAGG_OP_SUM_I128,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(mul_expr),
                ),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_SUM_F64, value_col_idx=5),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_MIN, value_col_idx=4),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_MAX, value_col_idx=4),
            )
            agg_plan = TqexGroupAggPlanDesc(num_keys=1, num_aggs=5, keys=g_keys, aggs=g_aggs)
            agg_res = TqexGroupAggResultDesc(
                capacity_groups=g_cap, out_key_cols=out_kcols, out_agg_cols=out_acols
            )

            ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))
            plan = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_INNER,
                variant_hint=variant_hint,
                num_keys=1,
                keys=ks,
                enable_zero_mat_agg_sink=1,
                chained_agg_plan_or_null=ctypes.pointer(agg_plan),
            )
            # Zero-materialization: d_probe_row_ids_out and d_build_row_ids_out are NULL!
            res = TqexJoinResultDesc(
                capacity_pairs=0,
                d_probe_row_ids_out=None,
                d_build_row_ids_out=None,
                chained_agg_result_or_null=ctypes.pointer(agg_res),
            )
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            assert res.executed_variant == variant_hint
            ng = int(agg_res.out_num_groups)
            assert ng == 3

            got_k = gpu.download(d_kout, ng, np.int32).tolist()
            got_c = gpu.download(d_a0, ng, np.int64).tolist()
            got_s128 = i128_array_to_pyints(gpu.download(d_a1, ng, I128_NP_DTYPE))
            got_sf64 = gpu.download(d_a2, ng, np.float64).tolist()
            got_mn = gpu.download(d_a3, ng, np.int64).tolist()
            got_mx = gpu.download(d_a4, ng, np.int64).tolist()
            got_map = {
                got_k[i]: (got_c[i], got_s128[i], got_sf64[i], got_mn[i], got_mx[i])
                for i in range(ng)
            }

            exp_rows = con.execute(
                "SELECT zb.cat, COUNT(*), SUM(zb.w * zp.qty), SUM(zp.price), MIN(zp.qty), MAX(zp.qty) "
                "FROM zp INNER JOIN zb ON zp.k = zb.k GROUP BY zb.cat"
            ).fetchall()
            assert len(exp_rows) == ng
            for cat, ec, es128, esf64, emn, emx in exp_rows:
                gc, gs128, gsf64, gmn, gmx = got_map[cat]
                assert gc == ec
                assert gs128 == int(es128)
                assert math.isclose(gsf64, esf64, rel_tol=1e-11, abs_tol=1e-9)
                assert gmn == emn
                assert gmx == emx
    finally:
        con.close()


def test_j2_4way_star_chained_probe_with_zero_mat_agg_sink(gpu: GpuRuntime) -> None:
    con = duckdb.connect(config={"threads": "4"})
    try:
        rng = np.random.default_rng(202612)
        # 4 dimension build tables (each 2 cols: [key, attr]) -> combined indices:
        #   dim0: [0]=d0_k (I64), [1]=region (VARCHAR)
        #   dim1: [2]=d1_k (I64), [3]=mult1 (I64)
        #   dim2: [4]=d2_k (I64), [5]=bonus2 (I64)
        #   dim3: [6]=d3_k (I64), [7]=rate3 (F64)
        # Probe fact table (6 cols):
        #   fact: [8]=fk0, [9]=fk1, [10]=fk2, [11]=fk3, [12]=amount (I64), [13]=score (F64)
        d0_k = np.arange(1, 9, dtype=np.int64)
        d0_reg = ["NORTH", "SOUTH", "EAST", "WEST", "NORTH", "SOUTH", "EAST", "WEST"]
        d1_k = np.arange(1, 11, dtype=np.int64)
        d1_m = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.int64)
        d2_k = np.arange(1, 7, dtype=np.int64)
        d2_b = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
        d3_k = np.arange(1, 6, dtype=np.int64)
        d3_r = np.array([1.25, 1.5, 2.0, 0.75, 1.1], dtype=np.float64)

        n_fact = 5000
        fk0 = rng.integers(1, 11, size=n_fact, dtype=np.int64)
        fk1 = rng.integers(1, 13, size=n_fact, dtype=np.int64)
        fk2 = rng.integers(1, 9, size=n_fact, dtype=np.int64)
        fk3 = rng.integers(1, 7, size=n_fact, dtype=np.int64)
        amt = rng.integers(1, 500, size=n_fact, dtype=np.int64)
        score = rng.uniform(0.5, 100.0, size=n_fact).astype(np.float64)

        con.execute("CREATE TABLE d0(k BIGINT, reg VARCHAR)")
        con.executemany("INSERT INTO d0 VALUES (?, ?)", [(int(d0_k[i]), d0_reg[i]) for i in range(len(d0_k))])
        con.execute("CREATE TABLE d1(k BIGINT, m BIGINT)")
        con.executemany("INSERT INTO d1 VALUES (?, ?)", [(int(d1_k[i]), int(d1_m[i])) for i in range(len(d1_k))])
        con.execute("CREATE TABLE d2(k BIGINT, b BIGINT)")
        con.executemany("INSERT INTO d2 VALUES (?, ?)", [(int(d2_k[i]), int(d2_b[i])) for i in range(len(d2_k))])
        con.execute("CREATE TABLE d3(k BIGINT, r DOUBLE)")
        con.executemany("INSERT INTO d3 VALUES (?, ?)", [(int(d3_k[i]), float(d3_r[i])) for i in range(len(d3_k))])
        con.register(
            "fact_df",
            {"fk0": fk0, "fk1": fk1, "fk2": fk2, "fk3": fk3, "amt": amt, "score": score},
        )
        con.execute("CREATE TABLE fact AS SELECT * FROM fact_df")

        # Computed revenue expr over combined cols: fact.amt * d1.m + d2.b  (col[12]*col[3] + col[5])
        rev_expr = make_expr_program(
            [
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=12, result_type=TQEX_TCR_I64),
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TQEX_TCR_I64),
                TqexExprInstr(
                    opcode=TQEX_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_I64
                ),
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=3, src0_reg=5, result_type=TQEX_TCR_I64),
                TqexExprInstr(
                    opcode=TQEX_EOP_ADD, dst_reg=4, src0_reg=2, src1_reg=3, result_type=TQEX_TCR_I64
                ),
            ],
            output_reg=4,
            output_dtype=TQEX_TCR_I64,
            num_inputs=14,
        )
        # Computed weighted score expr: fact.score * d3.r  (col[13] * col[7])
        wscore_expr = make_expr_program(
            [
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=13, result_type=TQEX_TCR_F64),
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=7, result_type=TQEX_TCR_F64),
                TqexExprInstr(
                    opcode=TQEX_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_F64
                ),
            ],
            output_reg=2,
            output_dtype=TQEX_TCR_F64,
            num_inputs=14,
        )

        with AllocPool(gpu) as pool:
            t0, _k0 = make_table(
                [make_fixed_col(pool, d0_k, TQEX_TCR_I64), make_flat_varchar_col(pool, d0_reg)], len(d0_k)
            )
            t1, _k1 = make_table(
                [make_fixed_col(pool, d1_k, TQEX_TCR_I64), make_fixed_col(pool, d1_m, TQEX_TCR_I64)],
                len(d1_k),
            )
            t2, _k2 = make_table(
                [make_fixed_col(pool, d2_k, TQEX_TCR_I64), make_fixed_col(pool, d2_b, TQEX_TCR_I64)],
                len(d2_k),
            )
            t3, _k3 = make_table(
                [make_fixed_col(pool, d3_k, TQEX_TCR_I64), make_fixed_col(pool, d3_r, TQEX_TCR_F64)],
                len(d3_k),
            )
            build_arr = (TqexTcrTableDesc * 4)(t0, t1, t2, t3)

            fact_tbl, _kf = make_table(
                [
                    make_fixed_col(pool, fk0, TQEX_TCR_I64),
                    make_fixed_col(pool, fk1, TQEX_TCR_I64),
                    make_fixed_col(pool, fk2, TQEX_TCR_I64),
                    make_fixed_col(pool, fk3, TQEX_TCR_I64),
                    make_fixed_col(pool, amt, TQEX_TCR_I64),
                    make_fixed_col(pool, score, TQEX_TCR_F64),
                ],
                n_fact,
            )

            # Group by d0.reg (VARCHAR, combined col 1)!
            g_cap = 16
            d_kchars = pool.alloc(1024)
            d_koffs = pool.alloc((g_cap + 1) * 4)
            d_klens = pool.alloc(g_cap * 4)
            d_kvb = pool.alloc(8)
            d_cnt = pool.alloc(g_cap * 8)
            d_rev = pool.alloc(g_cap * 16)
            d_wsc = pool.alloc(g_cap * 8)
            d_avb = [pool.alloc(8) for _ in range(3)]

            out_kcols = (TqexTcrColumnView * 1)(
                TqexTcrColumnView(
                    data=d_kchars,
                    offsets=d_koffs,
                    lengths=d_klens,
                    valid_bits=d_kvb,
                    byte_count=1024,
                    dtype=TQEX_TCR_VARCHAR,
                )
            )
            out_acols = (TqexTcrColumnView * 3)(
                TqexTcrColumnView(data=d_cnt, valid_bits=d_avb[0], dtype=TQEX_TCR_I64),
                TqexTcrColumnView(data=d_rev, valid_bits=d_avb[1], dtype=TQEX_TCR_I128),
                TqexTcrColumnView(data=d_wsc, valid_bits=d_avb[2], dtype=TQEX_TCR_F64),
            )
            g_keys = (TqexGroupKeySpec * 1)(TqexGroupKeySpec(col_idx=1))
            g_aggs = (TqexGroupAggSpec * 3)(
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_COUNT_STAR),
                TqexGroupAggSpec(
                    agg_op=TQEX_GAGG_OP_SUM_I128,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(rev_expr),
                ),
                TqexGroupAggSpec(
                    agg_op=TQEX_GAGG_OP_SUM_F64,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(wscore_expr),
                ),
            )
            agg_plan = TqexGroupAggPlanDesc(num_keys=1, num_aggs=3, keys=g_keys, aggs=g_aggs)
            agg_res = TqexGroupAggResultDesc(
                capacity_groups=g_cap, out_key_cols=out_kcols, out_agg_cols=out_acols
            )

            ks_list = [
                (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=s))
                for s in range(4)
            ]
            stage_plans = (TqexJoinPlanDesc * 4)(
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, num_keys=1, keys=ks_list[0]),
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, num_keys=1, keys=ks_list[1]),
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, num_keys=1, keys=ks_list[2]),
                TqexJoinPlanDesc(
                    join_kind=TQEX_JOIN_INNER,
                    num_keys=1,
                    keys=ks_list[3],
                    enable_zero_mat_agg_sink=1,
                    chained_agg_plan_or_null=ctypes.pointer(agg_plan),
                ),
            )
            res = TqexJoinResultDesc(
                capacity_pairs=0,
                d_probe_row_ids_out=None,
                d_build_row_ids_out=None,
                chained_agg_result_or_null=ctypes.pointer(agg_res),
            )
            rc = gpu.fast.tqex_hash_join_v2_chained_probe_v1(
                build_arr, 4, ctypes.byref(fact_tbl), stage_plans, ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            assert res.executed_variant == TQEX_JOIN_VARIANT_J2_CHAINED_PROBE
            ng = int(agg_res.out_num_groups)
            assert ng == 4

            offs = gpu.download(d_koffs, ng + 1, np.uint32)
            raw_chars = gpu.download(d_kchars, int(offs[ng]), np.uint8).tobytes()
            got_regs = [raw_chars[int(offs[i]) : int(offs[i + 1])].decode("utf-8") for i in range(ng)]
            got_cnt = gpu.download(d_cnt, ng, np.int64).tolist()
            got_rev = i128_array_to_pyints(gpu.download(d_rev, ng, I128_NP_DTYPE))
            got_wsc = gpu.download(d_wsc, ng, np.float64).tolist()
            got_map = {got_regs[i]: (got_cnt[i], got_rev[i], got_wsc[i]) for i in range(ng)}

            exp_rows = con.execute(
                "SELECT d0.reg, COUNT(*), SUM(fact.amt * d1.m + d2.b), SUM(fact.score * d3.r) "
                "FROM fact "
                "INNER JOIN d0 ON fact.fk0 = d0.k "
                "INNER JOIN d1 ON fact.fk1 = d1.k "
                "INNER JOIN d2 ON fact.fk2 = d2.k "
                "INNER JOIN d3 ON fact.fk3 = d3.k "
                "GROUP BY d0.reg"
            ).fetchall()
            assert len(exp_rows) == ng
            assert res.out_match_count == sum(r[1] for r in exp_rows)
            for reg, ec, erev, ewsc in exp_rows:
                gc, grev, gwsc = got_map[reg]
                assert gc == ec
                assert grev == int(erev)
                assert math.isclose(gwsc, ewsc, rel_tol=1e-10, abs_tol=1e-8)
    finally:
        con.close()


def _pyints_to_i128_array(vals: list[int]) -> np.ndarray:
    arr = np.empty(len(vals), dtype=I128_NP_DTYPE)
    for i, v in enumerate(vals):
        lo = v & 0xFFFFFFFFFFFFFFFF
        hi = v >> 64
        arr[i]["lo"] = np.uint64(lo)
        arr[i]["hi"] = np.int64(hi)
    return arr


def test_zero_mat_ungrouped_nonempty_and_empty_join_agg(gpu: GpuRuntime) -> None:
    """Verifies ungrouped (num_keys=0) zero-mat agg sink (COUNT*, COUNT, SUM_I128,
    SUM_F64, AVG, MIN, MAX) on both matching joins and 0-match / empty-build joins."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        b_k = np.array([10, 20, 30], dtype=np.int64)
        p_k = np.array([10, 20, 20, 99], dtype=np.int64)
        p_val_i64 = np.array([100, 0, -40, 999], dtype=np.int64)
        p_val_valid = np.array([True, False, True, True], dtype=np.bool_)  # row 1 has NULL value!
        p_val_f64 = np.array([1.5, 0.0, 2.5, 99.0], dtype=np.float64)

        con.execute("CREATE TABLE ub(k BIGINT)")
        con.executemany("INSERT INTO ub VALUES (?)", [(int(v),) for v in b_k])
        con.execute("CREATE TABLE up(k BIGINT, vi BIGINT, vf DOUBLE)")
        con.executemany(
            "INSERT INTO up VALUES (?, ?, ?)",
            [
                (int(p_k[i]), None if not p_val_valid[i] else int(p_val_i64[i]), None if not p_val_valid[i] else float(p_val_f64[i]))
                for i in range(len(p_k))
            ],
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table([make_fixed_col(pool, b_k, TQEX_TCR_I64)], len(b_k))
            bt_nomatch, _bkn = make_table(
                [make_fixed_col(pool, np.array([777, 888], dtype=np.int64), TQEX_TCR_I64)], 2
            )
            bt_empty, _bke = make_table(
                [make_fixed_col(pool, np.empty(0, dtype=np.int64), TQEX_TCR_I64)], 0
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, p_k, TQEX_TCR_I64),
                    make_fixed_col(pool, p_val_i64, TQEX_TCR_I64, p_val_valid),
                    make_fixed_col(pool, p_val_f64, TQEX_TCR_F64, p_val_valid),
                ],
                len(p_k),
            )

            # Combined cols: [0]=ub.k, [1]=up.k, [2]=up.vi, [3]=up.vf
            d_outs = [
                pool.alloc(8),   # COUNT(*) -> I64
                pool.alloc(8),   # COUNT(up.vi) -> I64
                pool.alloc(16),  # SUM_I128(up.vi) -> I128
                pool.alloc(8),   # SUM_F64(up.vf) -> F64
                pool.alloc(8),   # AVG(up.vf) -> F64
                pool.alloc(8),   # MIN(up.vi) -> I64
                pool.alloc(8),   # MAX(up.vi) -> I64
            ]
            d_vbs = [pool.alloc(8, fill_byte=0xAA) for _ in range(7)]
            out_acols = (TqexTcrColumnView * 7)(
                TqexTcrColumnView(data=d_outs[0], valid_bits=d_vbs[0], dtype=TQEX_TCR_I64),
                TqexTcrColumnView(data=d_outs[1], valid_bits=d_vbs[1], dtype=TQEX_TCR_I64),
                TqexTcrColumnView(data=d_outs[2], valid_bits=d_vbs[2], dtype=TQEX_TCR_I128),
                TqexTcrColumnView(data=d_outs[3], valid_bits=d_vbs[3], dtype=TQEX_TCR_F64),
                TqexTcrColumnView(data=d_outs[4], valid_bits=d_vbs[4], dtype=TQEX_TCR_F64),
                TqexTcrColumnView(data=d_outs[5], valid_bits=d_vbs[5], dtype=TQEX_TCR_I64),
                TqexTcrColumnView(data=d_outs[6], valid_bits=d_vbs[6], dtype=TQEX_TCR_I64),
            )
            g_aggs = (TqexGroupAggSpec * 7)(
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_COUNT_STAR),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_COUNT, value_col_idx=2),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_SUM_I128, value_col_idx=2),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_SUM_F64, value_col_idx=3),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_AVG, value_col_idx=3),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_MIN, value_col_idx=2),
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_MAX, value_col_idx=2),
            )
            agg_plan = TqexGroupAggPlanDesc(num_keys=0, num_aggs=7, keys=None, aggs=g_aggs)
            ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            def run_ungrouped(build_tbl):
                agg_res = TqexGroupAggResultDesc(capacity_groups=1, out_key_cols=None, out_agg_cols=out_acols)
                plan = TqexJoinPlanDesc(
                    join_kind=TQEX_JOIN_INNER,
                    variant_hint=TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
                    num_keys=1,
                    keys=ks,
                    enable_zero_mat_agg_sink=1,
                    chained_agg_plan_or_null=ctypes.pointer(agg_plan),
                )
                res = TqexJoinResultDesc(
                    capacity_pairs=0,
                    d_probe_row_ids_out=None,
                    d_build_row_ids_out=None,
                    chained_agg_result_or_null=ctypes.pointer(agg_res),
                )
                rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(build_tbl), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TQEX_JOIN_OK
                assert agg_res.out_num_groups == 1
                valids = []
                for vb_ptr in d_vbs:
                    w = gpu.download(vb_ptr, 1, np.uint64)
                    assert_tail_bits_zero(w, 1)
                    valids.append(bool(unpack_validity(w, 1)[0]))
                vals = [
                    int(gpu.download(d_outs[0], 1, np.int64)[0]),
                    int(gpu.download(d_outs[1], 1, np.int64)[0]),
                    i128_array_to_pyints(gpu.download(d_outs[2], 1, I128_NP_DTYPE))[0],
                    float(gpu.download(d_outs[3], 1, np.float64)[0]),
                    float(gpu.download(d_outs[4], 1, np.float64)[0]),
                    int(gpu.download(d_outs[5], 1, np.int64)[0]),
                    int(gpu.download(d_outs[6], 1, np.int64)[0]),
                ]
                return [vals[i] if valids[i] else None for i in range(7)]

            # Case 1: non-empty matching join (3 matched rows, 2 non-null values)
            got = run_ungrouped(bt)
            exp = list(
                con.execute(
                    "SELECT COUNT(*), COUNT(up.vi), SUM(up.vi), SUM(up.vf), AVG(up.vf), MIN(up.vi), MAX(up.vi) "
                    "FROM up INNER JOIN ub ON up.k = ub.k"
                ).fetchone()
            )
            assert got[0] == exp[0] and got[1] == exp[1] and got[2] == int(exp[2])
            assert math.isclose(got[3], exp[3], rel_tol=1e-12)
            assert math.isclose(got[4], exp[4], rel_tol=1e-12)
            assert got[5] == exp[5] and got[6] == exp[6]

            # Case 2 & 3: 0-match join AND empty-build join -> 1 group with COUNT*=0, COUNT=0, others NULL!
            for zero_bt in (bt_nomatch, bt_empty):
                got_empty = run_ungrouped(zero_bt)
                assert got_empty == [0, 0, None, None, None, None, None]
    finally:
        con.close()


def test_chained_3way_snowflake_and_single_multi_match(gpu: GpuRuntime) -> None:
    """Tests 3-way snowflake chained join (stage 1 probes via dim0, stage 2 probes via dim1)
    and SINGLE multi-match (-5) propagation inside tqex_hash_join_v2_chained_probe_v1."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        # dim0: [0]=k0, [1]=fk1   (combined cols 0, 1)
        # dim1: [0]=k1, [1]=fk2   (combined cols 2, 3)
        # dim2: [0]=k2, [1]=tag   (combined cols 4, 5)
        # fact: [0]=fk0, [1]=val  (combined cols 6, 7)
        # Snowflake probe_col_idx convention:
        #   < fact.num_cols (2): reads fact[probe_col_idx]
        #   >= fact.num_cols (2): reads earlier build cols[probe_col_idx - 2]
        #     stage 0: probe_col_idx = 0 -> fact.fk0
        #     stage 1: probe_col_idx = 2 + 1 = 3 -> dim0.fk1
        #     stage 2: probe_col_idx = 2 + 3 = 5 -> dim1.fk2
        d0_k0 = np.array([1, 2, 3, 4], dtype=np.int64)
        d0_fk1 = np.array([10, 20, 30, 99], dtype=np.int64)
        d1_k1 = np.array([10, 20, 30], dtype=np.int64)
        d1_fk2 = np.array([100, 200, 100], dtype=np.int64)
        d2_k2 = np.array([100, 200], dtype=np.int64)
        d2_tag = np.array([7, 13], dtype=np.int64)
        f_fk0 = np.array([1, 2, 3, 4, 5, 1, 2], dtype=np.int64)
        f_val = np.array([10, 20, 30, 40, 50, 60, 70], dtype=np.int64)

        con.execute("CREATE TABLE s_d0(k0 BIGINT, fk1 BIGINT)")
        con.executemany("INSERT INTO s_d0 VALUES (?, ?)", list(zip(d0_k0.tolist(), d0_fk1.tolist())))
        con.execute("CREATE TABLE s_d1(k1 BIGINT, fk2 BIGINT)")
        con.executemany("INSERT INTO s_d1 VALUES (?, ?)", list(zip(d1_k1.tolist(), d1_fk2.tolist())))
        con.execute("CREATE TABLE s_d2(k2 BIGINT, tag BIGINT)")
        con.executemany("INSERT INTO s_d2 VALUES (?, ?)", list(zip(d2_k2.tolist(), d2_tag.tolist())))
        con.execute("CREATE TABLE s_f(fid INT, fk0 BIGINT, val BIGINT)")
        con.executemany(
            "INSERT INTO s_f VALUES (?, ?, ?)",
            [(i, int(f_fk0[i]), int(f_val[i])) for i in range(len(f_fk0))],
        )

        # Agg expr: fact.val * dim2.tag (combined cols [7] * [5])
        mul_expr = make_expr_program(
            [
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=7, result_type=TQEX_TCR_I64),
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=5, result_type=TQEX_TCR_I64),
                TqexExprInstr(
                    opcode=TQEX_EOP_MULTIPLY, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_I64
                ),
            ],
            output_reg=2,
            output_dtype=TQEX_TCR_I64,
            num_inputs=8,
        )

        with AllocPool(gpu) as pool:
            t0, _k0 = make_table(
                [make_fixed_col(pool, d0_k0, TQEX_TCR_I64), make_fixed_col(pool, d0_fk1, TQEX_TCR_I64)], 4
            )
            t1, _k1 = make_table(
                [make_fixed_col(pool, d1_k1, TQEX_TCR_I64), make_fixed_col(pool, d1_fk2, TQEX_TCR_I64)], 3
            )
            t2, _k2 = make_table(
                [make_fixed_col(pool, d2_k2, TQEX_TCR_I64), make_fixed_col(pool, d2_tag, TQEX_TCR_I64)], 2
            )
            tf, _kf = make_table(
                [make_fixed_col(pool, f_fk0, TQEX_TCR_I64), make_fixed_col(pool, f_val, TQEX_TCR_I64)],
                len(f_fk0),
            )
            builds = (TqexTcrTableDesc * 3)(t0, t1, t2)

            ks0 = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))  # fact.fk0
            ks1 = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=3))  # dim0.fk1
            ks2 = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=5))  # dim1.fk2

            d_gk = pool.alloc(8 * 8)
            d_gkvb = pool.alloc(8)
            d_gcnt = pool.alloc(8 * 8)
            d_gsum = pool.alloc(8 * 16)
            d_avb = [pool.alloc(8), pool.alloc(8)]
            out_kcols = (TqexTcrColumnView * 1)(
                TqexTcrColumnView(data=d_gk, valid_bits=d_gkvb, dtype=TQEX_TCR_I64)
            )
            out_acols = (TqexTcrColumnView * 2)(
                TqexTcrColumnView(data=d_gcnt, valid_bits=d_avb[0], dtype=TQEX_TCR_I64),
                TqexTcrColumnView(data=d_gsum, valid_bits=d_avb[1], dtype=TQEX_TCR_I128),
            )
            g_keys = (TqexGroupKeySpec * 1)(TqexGroupKeySpec(col_idx=5))  # group by dim2.tag
            g_aggs = (TqexGroupAggSpec * 2)(
                TqexGroupAggSpec(agg_op=TQEX_GAGG_OP_COUNT_STAR),
                TqexGroupAggSpec(
                    agg_op=TQEX_GAGG_OP_SUM_I128,
                    has_expr_input=1,
                    expr_input_or_null=ctypes.pointer(mul_expr),
                ),
            )
            agg_plan = TqexGroupAggPlanDesc(num_keys=1, num_aggs=2, keys=g_keys, aggs=g_aggs)
            agg_res = TqexGroupAggResultDesc(capacity_groups=8, out_key_cols=out_kcols, out_agg_cols=out_acols)

            stage_plans = (TqexJoinPlanDesc * 3)(
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, num_keys=1, keys=ks0),
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, num_keys=1, keys=ks1),
                TqexJoinPlanDesc(
                    join_kind=TQEX_JOIN_INNER,
                    num_keys=1,
                    keys=ks2,
                    enable_zero_mat_agg_sink=1,
                    chained_agg_plan_or_null=ctypes.pointer(agg_plan),
                ),
            )
            res = TqexJoinResultDesc(
                capacity_pairs=0,
                d_probe_row_ids_out=None,
                d_build_row_ids_out=None,
                chained_agg_result_or_null=ctypes.pointer(agg_res),
            )
            rc = gpu.fast.tqex_hash_join_v2_chained_probe_v1(
                builds, 3, ctypes.byref(tf), stage_plans, ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            ng = int(agg_res.out_num_groups)
            got_k = gpu.download(d_gk, ng, np.int64).tolist()
            got_c = gpu.download(d_gcnt, ng, np.int64).tolist()
            got_s = i128_array_to_pyints(gpu.download(d_gsum, ng, I128_NP_DTYPE))
            got_map = {got_k[i]: (got_c[i], got_s[i]) for i in range(ng)}
            exp = {
                r[0]: (r[1], int(r[2]))
                for r in con.execute(
                    "SELECT s_d2.tag, COUNT(*), SUM(s_f.val * s_d2.tag) "
                    "FROM s_f INNER JOIN s_d0 ON s_f.fk0 = s_d0.k0 "
                    "INNER JOIN s_d1 ON s_d0.fk1 = s_d1.k1 "
                    "INNER JOIN s_d2 ON s_d1.fk2 = s_d2.k2 "
                    "GROUP BY s_d2.tag"
                ).fetchall()
            }
            assert got_map == exp

            # Now test SINGLE multi-match (-5) inside chained_probe when dim2 has duplicate key 100!
            t2_dup, _k2d = make_table(
                [
                    make_fixed_col(pool, np.array([100, 100, 200], dtype=np.int64), TQEX_TCR_I64),
                    make_fixed_col(pool, np.array([7, 8, 13], dtype=np.int64), TQEX_TCR_I64),
                ],
                3,
            )
            builds_dup = (TqexTcrTableDesc * 3)(t0, t1, t2_dup)
            d_po = pool.alloc(32 * 4)
            d_bo = pool.alloc(32 * 4)
            sp_single = (TqexJoinPlanDesc * 3)(
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, num_keys=1, keys=ks0),
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, num_keys=1, keys=ks1),
                TqexJoinPlanDesc(join_kind=TQEX_JOIN_SINGLE, num_keys=1, keys=ks2),
            )
            res_s = TqexJoinResultDesc(capacity_pairs=32, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            rc_s = gpu.fast.tqex_hash_join_v2_chained_probe_v1(
                builds_dup, 3, ctypes.byref(tf), sp_single, ctypes.byref(res_s), 0
            )
            assert rc_s == TQEX_JOIN_SINGLE_MULTI_MATCH
    finally:
        con.close()


@pytest.mark.parametrize(
    "variant_hint",
    [
        TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
        TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_mixed_i128_bool_f32_nan_negzero_keys_vs_duckdb(gpu: GpuRuntime, variant_hint: int) -> None:
    """Tests mixed 3-key join across I128 (large +/- >64-bit), BOOL, and F32 (NaN/-0.0/+inf)."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        big_pos = (1 << 90) + 123456789
        big_neg = -((1 << 95) + 987654321)
        b_rows = [
            (big_pos, True, 0.0),
            (big_neg, False, float("nan")),
            (big_pos, True, float("inf")),
            (0, False, -0.0),
            (None, True, 1.0),
        ]
        p_rows = [
            (big_pos, True, -0.0),        # matches row 0 (-0.0 == +0.0)
            (big_neg, False, float("nan")),  # matches row 1 (NaN == NaN)
            (big_pos, False, 0.0),        # BOOL mismatch
            (big_pos, True, float("inf")),   # matches row 2
            (0, False, 0.0),              # matches row 3
            (None, True, 1.0),            # NULL key -> matches only under NDF
        ]
        con.execute("CREATE TABLE mb(bid INT, k0 HUGEINT, k1 BOOLEAN, k2 FLOAT)")
        con.executemany("INSERT INTO mb VALUES (?, ?, ?, ?)", [(i, *r) for i, r in enumerate(b_rows)])
        con.execute("CREATE TABLE mp(pid INT, k0 HUGEINT, k1 BOOLEAN, k2 FLOAT)")
        con.executemany("INSERT INTO mp VALUES (?, ?, ?, ?)", [(i, *r) for i, r in enumerate(p_rows)])

        with AllocPool(gpu) as pool:
            b_k0 = _pyints_to_i128_array([0 if r[0] is None else r[0] for r in b_rows])
            b_k0v = np.array([r[0] is not None for r in b_rows], dtype=np.bool_)
            b_k1 = np.array([1 if r[1] else 0 for r in b_rows], dtype=np.uint8)
            b_k2 = np.array([r[2] for r in b_rows], dtype=np.float32)

            p_k0 = _pyints_to_i128_array([0 if r[0] is None else r[0] for r in p_rows])
            p_k0v = np.array([r[0] is not None for r in p_rows], dtype=np.bool_)
            p_k1 = np.array([1 if r[1] else 0 for r in p_rows], dtype=np.uint8)
            p_k2 = np.array([r[2] for r in p_rows], dtype=np.float32)

            bt, _bk = make_table(
                [
                    make_fixed_col(pool, b_k0, TQEX_TCR_I128, b_k0v),
                    make_fixed_col(pool, b_k1, TQEX_TCR_BOOL),
                    make_fixed_col(pool, b_k2, TQEX_TCR_F32),
                ],
                len(b_rows),
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, p_k0, TQEX_TCR_I128, p_k0v),
                    make_fixed_col(pool, p_k1, TQEX_TCR_BOOL),
                    make_fixed_col(pool, p_k2, TQEX_TCR_F32),
                ],
                len(p_rows),
            )
            d_po = pool.alloc(64 * 4)
            d_bo = pool.alloc(64 * 4)

            for ndf_mask, sql in [
                (
                    0,
                    "SELECT mp.pid, mb.bid FROM mp INNER JOIN mb "
                    "ON mp.k0 = mb.k0 AND mp.k1 = mb.k1 AND mp.k2 = mb.k2",
                ),
                (
                    0b111,
                    "SELECT mp.pid, mb.bid FROM mp INNER JOIN mb "
                    "ON mp.k0 IS NOT DISTINCT FROM mb.k0 "
                    "AND mp.k1 IS NOT DISTINCT FROM mb.k1 "
                    "AND mp.k2 IS NOT DISTINCT FROM mb.k2",
                ),
            ]:
                ks = (TqexJoinKeySpec * 3)(
                    TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0),
                    TqexJoinKeySpec(build_col_idx=1, probe_col_idx=1),
                    TqexJoinKeySpec(build_col_idx=2, probe_col_idx=2),
                )
                plan = TqexJoinPlanDesc(
                    join_kind=TQEX_JOIN_INNER,
                    variant_hint=variant_hint,
                    num_keys=3,
                    is_not_distinct_from_mask=ndf_mask,
                    keys=ks,
                )
                res = TqexJoinResultDesc(capacity_pairs=64, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
                rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
                )
                assert rc == TQEX_JOIN_OK
                cnt = int(res.out_match_count)
                got = sorted(
                    zip(gpu.download(d_po, cnt, np.int32).tolist(), gpu.download(d_bo, cnt, np.int32).tolist())
                )
                assert got == sorted(con.execute(sql).fetchall())
    finally:
        con.close()


def test_auto_variant_selection_and_j3_tight_vram_budget(gpu: GpuRuntime) -> None:
    """Verifies AUTO chooses J1 for <=4096 rows, J2 for >4096 with ample VRAM budget,
    and J3_RADIX_PARTITIONED when vram_budget_bytes is tight."""
    rng = np.random.default_rng(314159)
    b_small = rng.integers(0, 1000, size=500, dtype=np.int64)
    b_big = rng.integers(0, 4000, size=5000, dtype=np.int64)
    p_k = rng.integers(0, 4500, size=2000, dtype=np.int64)

    con = duckdb.connect(config={"threads": "4"})
    try:
        con.register("bb_df", {"k": b_big})
        con.register("pp_df", {"k": p_k})
        exp_cnt = con.execute("SELECT COUNT(*) FROM pp_df INNER JOIN bb_df ON pp_df.k = bb_df.k").fetchone()[0]

        with AllocPool(gpu) as pool:
            bt_s, _ks = make_table([make_fixed_col(pool, b_small, TQEX_TCR_I64)], len(b_small))
            bt_b, _kb = make_table([make_fixed_col(pool, b_big, TQEX_TCR_I64)], len(b_big))
            pt, _kp = make_table([make_fixed_col(pool, p_k, TQEX_TCR_I64)], len(p_k))
            cap = int(exp_cnt) + 4096
            d_po = pool.alloc(cap * 4)
            d_bo = pool.alloc(cap * 4)
            ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

            # 1. Small build -> AUTO selects J1
            plan1 = TqexJoinPlanDesc(join_kind=TQEX_JOIN_INNER, variant_hint=TQEX_JOIN_VARIANT_AUTO, num_keys=1, keys=ks)
            res1 = TqexJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            assert (
                gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(bt_s), ctypes.byref(pt), ctypes.byref(plan1), ctypes.byref(res1), 0
                )
                == TQEX_JOIN_OK
            )
            assert res1.executed_variant == TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST

            # 2. Big build, generous budget -> AUTO selects J2
            plan2 = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_INNER,
                variant_hint=TQEX_JOIN_VARIANT_AUTO,
                num_keys=1,
                vram_budget_bytes=1 << 28,
                keys=ks,
            )
            res2 = TqexJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            assert (
                gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(bt_b), ctypes.byref(pt), ctypes.byref(plan2), ctypes.byref(res2), 0
                )
                == TQEX_JOIN_OK
            )
            assert res2.executed_variant == TQEX_JOIN_VARIANT_J2_CHAINED_PROBE
            assert res2.out_match_count == exp_cnt

            # 3. Big build, tight VRAM budget -> AUTO selects J3_RADIX_PARTITIONED with identical count!
            plan3 = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_INNER,
                variant_hint=TQEX_JOIN_VARIANT_AUTO,
                num_keys=1,
                vram_budget_bytes=65536,
                keys=ks,
            )
            res3 = TqexJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_po, d_build_row_ids_out=d_bo)
            assert (
                gpu.fast.tqex_hash_join_v2_core_eval_v1(
                    ctypes.byref(bt_b), ctypes.byref(pt), ctypes.byref(plan3), ctypes.byref(res3), 0
                )
                == TQEX_JOIN_OK
            )
            assert res3.executed_variant == TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED
            assert res3.out_match_count == exp_cnt
    finally:
        con.close()


@pytest.mark.parametrize(
    "variant_hint",
    [
        TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
        TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ],
)
def test_mark_join_residual_null_semantics_vs_duckdb(gpu: GpuRuntime, variant_hint: int) -> None:
    """Verifies 3-valued MARK join semantics when residual predicate evaluates to NULL."""
    con = duckdb.connect(config={"threads": "4"})
    try:
        # Build: key 10 has (lim=NULL, lim=100); key 20 has (lim=NULL); key 30 has (lim=5)
        b_k = [10, 10, 20, 30]
        b_lim = [None, 100, None, 5]
        # Probe:
        #   0: (k=10, v=50) -> matches (10, 100) => TRUE
        #   1: (k=10, v=200) -> (10, NULL) is NULL, (10, 100) is FALSE => NULL
        #   2: (k=20, v=50) -> (20, NULL) is NULL => NULL
        #   3: (k=30, v=50) -> (30, 5) is FALSE => FALSE
        #   4: (k=99, v=50) -> no equi match, build has no NULL key => FALSE
        p_k = [10, 10, 20, 30, 99]
        p_v = [50, 200, 50, 50, 50]

        con.execute("CREATE TABLE mrb(k BIGINT, lim BIGINT)")
        con.executemany("INSERT INTO mrb VALUES (?, ?)", list(zip(b_k, b_lim)))
        con.execute("CREATE TABLE mrp(pid INT, k BIGINT, v BIGINT)")
        con.executemany("INSERT INTO mrp VALUES (?, ?, ?)", [(i, p_k[i], p_v[i]) for i in range(len(p_k))])

        # Residual: probe.v < build.lim -> combined col[3] < col[1]
        res_prog = make_expr_program(
            [
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=3, result_type=TQEX_TCR_I64),
                TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=1, result_type=TQEX_TCR_I64),
                TqexExprInstr(
                    opcode=TQEX_EOP_LESS_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_BOOL
                ),
            ],
            output_reg=2,
            output_dtype=TQEX_TCR_BOOL,
            num_inputs=4,
        )

        with AllocPool(gpu) as pool:
            bt, _bk = make_table(
                [
                    make_fixed_col(pool, np.array(b_k, dtype=np.int64), TQEX_TCR_I64),
                    make_fixed_col(
                        pool,
                        np.array([0 if x is None else x for x in b_lim], dtype=np.int64),
                        TQEX_TCR_I64,
                        np.array([x is not None for x in b_lim], dtype=np.bool_),
                    ),
                ],
                len(b_k),
            )
            pt, _pk = make_table(
                [
                    make_fixed_col(pool, np.array(p_k, dtype=np.int64), TQEX_TCR_I64),
                    make_fixed_col(pool, np.array(p_v, dtype=np.int64), TQEX_TCR_I64),
                ],
                len(p_k),
            )
            d_mv = pool.alloc(len(p_k), fill_byte=0xAA)
            d_mvb = pool.alloc(8, fill_byte=0xFF)
            ks = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))
            plan = TqexJoinPlanDesc(
                join_kind=TQEX_JOIN_MARK,
                variant_hint=variant_hint,
                num_keys=1,
                keys=ks,
                residual_expr_or_null=ctypes.pointer(res_prog),
            )
            res = TqexJoinResultDesc(
                capacity_pairs=0,
                d_mark_values_out=d_mv,
                d_mark_valid_bits_out=d_mvb,
            )
            rc = gpu.fast.tqex_hash_join_v2_core_eval_v1(
                ctypes.byref(bt), ctypes.byref(pt), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            mv = gpu.download(d_mv, len(p_k), np.uint8)
            mw = gpu.download(d_mvb, 1, np.uint64)
            assert_tail_bits_zero(mw, len(p_k))
            mvalid = unpack_validity(mw, len(p_k))
            got = [None if not mvalid[i] else bool(mv[i]) for i in range(len(p_k))]
            # Exact DuckDB 1.3.0 MARK-join 3-valued ANY semantics:
            # mrp.v < ANY (SELECT mrb.lim FROM mrb WHERE mrb.k = mrp.k)
            exp = [
                r[1]
                for r in con.execute(
                    "SELECT mrp.pid, mrp.v < ANY (SELECT mrb.lim FROM mrb WHERE mrb.k = mrp.k) "
                    "FROM mrp ORDER BY mrp.pid"
                ).fetchall()
            ]
            assert exp == [True, None, None, False, False]
            assert got == exp
    finally:
        con.close()
