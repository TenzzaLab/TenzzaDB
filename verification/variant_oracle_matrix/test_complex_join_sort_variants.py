# SPDX-License-Identifier: Apache-2.0
"""DuckDB 1.3.0 Differential Oracle Matrix (AC-A7) for Specialized Joins (J4/J5/J6) & Multi-Key Sort/TopN.

Covers:
  - J4 (SEMI / ANTI / MARK / INNER / LEFT): full duplicate build chains with key-level non-equi
    predicates and inline residual ExprProgram (including 3rd-duplicate match), 3-valued SQL MARK
    logic, L2 Blocked Bloom + signed-int ZoneMap pushdown (verifying bloom_pruned_rows > 0 and
    zero false negatives), multi-key VARCHAR+INT Bloom, and fail-closed non-binary collation.
  - J5 (Range / NLJ): Sort-Range binary search (<, <=, >, >=, !=) on I64 & F64 (with NaN, +Inf,
    -Inf, -0.0, +0.0, NULL) + 0-key GPU NESTED_LOOP_JOIN with residual ExprProgram across
    INNER/LEFT/SEMI/ANTI/MARK/SINGLE (including TQEX_JOIN_SINGLE_MULTI_MATCH == -5).
  - J6 (Skew Warp-Coop): extreme skew (250+ duplicate build rows on a hot key) verifying
    max_chain_len_observed >= 200, exact match multiset parity vs DuckDB 1.3.0, IS NOT DISTINCT FROM,
    and zero-overrun TQEX_JOIN_ERR_BUFFER_TOO_SMALL (-7) reporting exact out_match_count.
  - Multi-key GPU Sort & Bounded TopN (LIMIT + OFFSET): mixed I64 DESC NULLS FIRST, F64 ASC NULLS
    LAST (NaN/+Inf/-Inf/-0.0/+0.0/NULL), DECIMAL(38,s)/I128 ASC, exact-lex dict VARCHAR, and raw
    VARCHAR (>7-byte shared prefixes, 7-vs-8-byte prefixes, empty string, NULL), plus fail-closed
    non-binary collation.
  - Post-merge cross-variant parity smoke test between J1/J2/J3/J6 when core_eval_v1 is exported.
  - Fresh-subprocess zero-LibTorch isolation test ("torch" not in sys.modules and
    "libtqex_libtorch.so" absent from /proc/self/maps).
"""

from __future__ import annotations

import ctypes
from decimal import Decimal
import math
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any, Sequence

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# ---------------------------------------------------------------------------
# Pure-C ABI Constants & ctypes Layouts
# ---------------------------------------------------------------------------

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
TQEX_TCR_STORAGE_FLAT = 0

# TqexTcrOrderFlags
TQEX_TCR_ORDER_ASC = 0
TQEX_TCR_ORDER_DESC = 1
TQEX_TCR_ORDER_NULLS_FIRST = 0
TQEX_TCR_ORDER_NULLS_LAST = 2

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
TQEX_JOIN_VARIANT_J5_RANGE_NLJ = 5
TQEX_JOIN_VARIANT_J6_SKEW_COOP = 6

# TqexJoinRangeOp
TQEX_JOIN_CMP_EQ = 0
TQEX_JOIN_CMP_LT = 1
TQEX_JOIN_CMP_LE = 2
TQEX_JOIN_CMP_GT = 3
TQEX_JOIN_CMP_GE = 4
TQEX_JOIN_CMP_NEQ = 5

# TqexSortV2Status
TQEX_SORT_V2_ABI_VERSION = 1
TQEX_SORT_OK = 0
TQEX_SORT_ERR_INVALID_ARG = -1
TQEX_SORT_ERR_UNSUPPORTED = -2
TQEX_SORT_ERR_NON_BINARY_COLLATION = -3

# TqexExprOp
TQEX_EXPR_MAX_INSTRUCTIONS = 64
TQEX_EXPR_MAX_CONST_STRINGS = 16
TQEX_EXPR_CONST_STRING_POOL_BYTES = 256

TQEX_EOP_COLUMN = 1
TQEX_EOP_CONSTANT = 2
TQEX_EOP_ADD = 3
TQEX_EOP_SUBTRACT = 4
TQEX_EOP_EQUAL = 7
TQEX_EOP_NOT_EQUAL = 8
TQEX_EOP_LESS_THAN = 9
TQEX_EOP_GREATER_THAN = 11
TQEX_EOP_AND = 13

I128_NP_DTYPE = np.dtype([("lo", "<u8"), ("hi", "<i8")])
MEMCPY_H2D = 1
MEMCPY_D2H = 2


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
        ("indexed_row_ids", ctypes.c_void_p),
        ("indexed_allow_null_sentinel", ctypes.c_uint8),
        ("_pad3", ctypes.c_uint8 * 7),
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
    _fields_ = [
        ("offset", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
    ]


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
        ("string_lits", TqexExprStringLit * TQEX_EXPR_MAX_CONST_STRINGS),
        ("string_pool", ctypes.c_uint8 * TQEX_EXPR_CONST_STRING_POOL_BYTES),
        ("instructions", TqexExprInstr * TQEX_EXPR_MAX_INSTRUCTIONS),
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
        ("chained_agg_plan_or_null", ctypes.c_void_p),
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
        ("chained_agg_result_or_null", ctypes.c_void_p),
    ]


class TqexSortKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("order_flags", ctypes.c_uint32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("use_exact_lex_dict", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class TqexSortPlanDesc(ctypes.Structure):
    _fields_ = [
        ("num_keys", ctypes.c_uint32),
        ("stable_tiebreak", ctypes.c_uint8),
        ("has_limit", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("keys", ctypes.POINTER(TqexSortKeySpec)),
    ]


assert ctypes.sizeof(TqexTcrColumnView) == 104
assert ctypes.sizeof(TqexTcrTableDesc) == 24
assert ctypes.sizeof(TqexJoinKeySpec) == 32
assert ctypes.sizeof(TqexJoinBloomFilterHandle) == 56
assert ctypes.sizeof(TqexJoinPlanDesc) == 80
assert ctypes.sizeof(TqexJoinResultDesc) == 72
assert ctypes.sizeof(TqexSortKeySpec) == 12
assert ctypes.sizeof(TqexSortPlanDesc) == 32


# ---------------------------------------------------------------------------
# Zero-LibTorch GPU Runtime Loader (Resolves Exact libcudart / libamdhip64 via ldd)
# ---------------------------------------------------------------------------


def _resolve_linked_gpu_runtime(fast_lib: Path) -> tuple[ctypes.CDLL, str]:
    """Resolve the exact libcudart.so.13 / libamdhip64.so linked by libtqex_rocm_fast.so."""
    try:
        proc = subprocess.run(
            ["ldd", str(fast_lib)],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
                for line in proc.stdout.splitlines():
                    if needle in line and "=>" in line:
                        rhs = line.split("=>", 1)[1].strip().split()[0]
                        if rhs and Path(rhs).is_file():
                            return ctypes.CDLL(rhs, mode=ctypes.RTLD_LOCAL), prefix
    except OSError:
        pass

    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
        for line in maps_text.splitlines():
            parts = line.split()
            if len(parts) >= 6 and needle in parts[-1] and Path(parts[-1]).is_file():
                return ctypes.CDLL(parts[-1], mode=ctypes.RTLD_LOCAL), prefix

    raise RuntimeError(f"Could not locate linked libcudart or libamdhip64 for {fast_lib}")


class GpuCtx:
    """Zero-LibTorch ctypes harness for libtqex_rocm_fast.so join & sort v2 C ABIs."""

    def __init__(self, fast_lib: Path) -> None:
        if not fast_lib.is_file():
            pytest.skip(f"libtqex_rocm_fast.so not built at {fast_lib}")
        self.fast = ctypes.CDLL(str(fast_lib), mode=ctypes.RTLD_LOCAL)
        self.rt, self.prefix = _resolve_linked_gpu_runtime(fast_lib)
        self._ptrs: list[int] = []
        self._bind_runtime()
        self._bind_fast_symbols()

    def _bind_runtime(self) -> None:
        p = self.prefix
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

        self._sync = getattr(self.rt, f"{p}DeviceSynchronize")
        self._sync.argtypes = []
        self._sync.restype = ctypes.c_int

    def _bind_fast_symbols(self) -> None:
        self.fast.tqex_hash_join_v2_build_bloom_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexJoinKeySpec),
            ctypes.c_uint32,
            ctypes.POINTER(TqexJoinBloomFilterHandle),
            ctypes.c_int32,
        ]
        self.fast.tqex_hash_join_v2_build_bloom_v1.restype = ctypes.c_int32

        self.fast.tqex_hash_join_v2_destroy_bloom_v1.argtypes = [
            ctypes.POINTER(TqexJoinBloomFilterHandle),
        ]
        self.fast.tqex_hash_join_v2_destroy_bloom_v1.restype = ctypes.c_int32

        self.fast.tqex_hash_join_v2_spec_eval_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexJoinPlanDesc),
            ctypes.POINTER(TqexJoinResultDesc),
            ctypes.c_int32,
        ]
        self.fast.tqex_hash_join_v2_spec_eval_v1.restype = ctypes.c_int32

        self.fast.tqex_sort_v2_abi_version_v1.argtypes = []
        self.fast.tqex_sort_v2_abi_version_v1.restype = ctypes.c_uint32

        self.fast.tqex_sort_v2_multi_key_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexSortPlanDesc),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
        ]
        self.fast.tqex_sort_v2_multi_key_v1.restype = ctypes.c_int32

        if hasattr(self.fast, "tqex_hash_join_v2_core_eval_v1"):
            self.fast.tqex_hash_join_v2_core_eval_v1.argtypes = [
                ctypes.POINTER(TqexTcrTableDesc),
                ctypes.POINTER(TqexTcrTableDesc),
                ctypes.POINTER(TqexJoinPlanDesc),
                ctypes.POINTER(TqexJoinResultDesc),
                ctypes.c_int32,
            ]
            self.fast.tqex_hash_join_v2_core_eval_v1.restype = ctypes.c_int32

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p(0)
        rc = self._malloc(ctypes.byref(ptr), max(1, int(nbytes)))
        assert rc == 0, f"{self.prefix}Malloc({nbytes}) failed: {rc}"
        addr = int(ptr.value)
        self._ptrs.append(addr)
        return addr

    def upload(self, arr: np.ndarray) -> int:
        c = np.ascontiguousarray(arr)
        addr = self.alloc(max(1, int(c.nbytes)))
        if c.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(addr), ctypes.c_void_p(int(c.ctypes.data)), int(c.nbytes), MEMCPY_H2D
            )
            assert rc == 0, f"{self.prefix}Memcpy H2D failed: {rc}"
        return addr

    def download(self, addr: int, count: int, dtype: Any) -> np.ndarray:
        out = np.empty(count, dtype=dtype)
        if out.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_void_p(addr),
                int(out.nbytes),
                MEMCPY_D2H,
            )
            assert rc == 0, f"{self.prefix}Memcpy D2H failed: {rc}"
        return out

    def free_all(self) -> None:
        self._sync()
        while self._ptrs:
            self._free(ctypes.c_void_p(self._ptrs.pop()))


@pytest.fixture()
def gpu() -> GpuCtx:
    ctx = GpuCtx(FAST_GPU_LIB)
    try:
        yield ctx
    finally:
        ctx.free_all()


# ---------------------------------------------------------------------------
# Column Packing & Helper Utilities
# ---------------------------------------------------------------------------


def _pack_valid_bits(valid_flags: Sequence[bool]) -> np.ndarray:
    n = len(valid_flags)
    nwords = (n + 63) // 64
    words = np.zeros(max(1, nwords), dtype=np.uint64)
    for i, ok in enumerate(valid_flags):
        if ok:
            words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return words


def _unpack_valid_bits(words: np.ndarray, n: int) -> list[bool]:
    return [bool((int(words[i >> 6]) >> (i & 63)) & 1) for i in range(n)]


def _make_fixed_col(
    gpu: GpuCtx,
    values: Sequence[Any],
    tcr_dtype: int,
    np_dtype: Any,
) -> TqexTcrColumnView:
    n = len(values)
    valid_flags = [v is not None for v in values]
    has_nulls = not all(valid_flags)
    raw = np.array([0 if v is None else v for v in values], dtype=np_dtype)
    d_data = gpu.upload(raw)
    d_valid = gpu.upload(_pack_valid_bits(valid_flags)) if has_nulls else 0
    return TqexTcrColumnView(
        data=d_data,
        offsets=0,
        lengths=0,
        valid_bits=d_valid,
        row_count=n,
        byte_count=raw.nbytes,
        dtype=tcr_dtype,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=1 if has_nulls else 0,
    )


def _make_i128_col(gpu: GpuCtx, values: Sequence[int | None]) -> TqexTcrColumnView:
    n = len(values)
    valid_flags = [v is not None for v in values]
    has_nulls = not all(valid_flags)
    arr = np.zeros(n, dtype=I128_NP_DTYPE)
    for i, v in enumerate(values):
        if v is None:
            continue
        u128 = v & ((1 << 128) - 1)
        lo = u128 & ((1 << 64) - 1)
        hi_u = (u128 >> 64) & ((1 << 64) - 1)
        hi = hi_u - (1 << 64) if hi_u >= (1 << 63) else hi_u
        arr[i] = (lo, hi)
    d_data = gpu.upload(arr)
    d_valid = gpu.upload(_pack_valid_bits(valid_flags)) if has_nulls else 0
    return TqexTcrColumnView(
        data=d_data,
        offsets=0,
        lengths=0,
        valid_bits=d_valid,
        row_count=n,
        byte_count=arr.nbytes,
        dtype=TQEX_TCR_I128,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=1 if has_nulls else 0,
    )


def _make_varchar_col(gpu: GpuCtx, values: Sequence[str | bytes | None]) -> TqexTcrColumnView:
    n = len(values)
    valid_flags = [v is not None for v in values]
    has_nulls = not all(valid_flags)
    offsets = np.zeros(n + 1, dtype=np.uint32)
    lengths = np.zeros(n, dtype=np.uint32)
    chunks: list[bytes] = []
    cur = 0
    for i, v in enumerate(values):
        offsets[i] = cur
        if v is None:
            lengths[i] = 0
            continue
        b = v if isinstance(v, bytes) else v.encode("utf-8")
        chunks.append(b)
        lengths[i] = len(b)
        cur += len(b)
    offsets[n] = cur
    buf = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    d_chars = gpu.upload(buf) if buf.size > 0 else gpu.alloc(1)
    d_offs = gpu.upload(offsets)
    d_lens = gpu.upload(lengths)
    d_valid = gpu.upload(_pack_valid_bits(valid_flags)) if has_nulls else 0
    return TqexTcrColumnView(
        data=d_chars,
        offsets=d_offs,
        lengths=d_lens,
        valid_bits=d_valid,
        row_count=n,
        byte_count=cur,
        dtype=TQEX_TCR_VARCHAR,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=1 if has_nulls else 0,
    )


def _make_table(cols: Sequence[TqexTcrColumnView], row_count: int) -> tuple[TqexTcrTableDesc, Any]:
    arr_t = TqexTcrColumnView * len(cols)
    arr = arr_t(*cols)
    desc = TqexTcrTableDesc(num_cols=len(cols), row_count=row_count, cols=arr)
    return desc, arr


def _make_expr_program(
    instrs: Sequence[TqexExprInstr], output_reg: int, num_inputs: int, max_live_regs: int = 8
) -> TqexExprProgramDesc:
    prog = TqexExprProgramDesc()
    prog.num_instructions = len(instrs)
    prog.output_reg = output_reg
    prog.output_dtype = TQEX_TCR_BOOL
    prog.num_inputs = num_inputs
    prog.max_live_regs = max_live_regs
    for idx, ins in enumerate(instrs):
        prog.instructions[idx] = ins
    return prog


def _duckdb_connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(config={"threads": "4"})


# ---------------------------------------------------------------------------
# Test 1: J4 SEMI / ANTI / MARK with Duplicate Build Chains + Non-Equi Residual + Bloom/ZoneMap
# ---------------------------------------------------------------------------


def test_j4_duplicate_chain_non_equi_residual_and_bloom_pushdown(gpu: GpuCtx) -> None:
    # Build table: key 10 has 3 duplicates where ONLY the 3rd duplicate satisfies:
    #   (build.tag != probe.tag) AND (build.score > probe.min_score)
    # Also includes key 20 (all dupes fail residual), key 30 (only 2nd dup passes), key 40 (NULL score).
    build_k = [10, 10, 10, 20, 20, 30, 30, 40, 50]
    build_tag = [1, 1, 2, 5, 5, 7, 8, 9, 3]
    build_score = [50, 999, 200, 10, 20, 15, 300, None, 100]

    # Probe table includes:
    # - row 0: k=10, tag=1, min_score=100 -> dup0 fails (tag=1, score=50), dup1 fails (tag=1), dup2 MATCHES!
    # - row 1: k=20, tag=5, min_score=100 -> all dups fail
    # - row 2: k=30, tag=7, min_score=50  -> dup0 fails (tag=7, score=15), dup1 MATCHES!
    # - row 3: k=40, tag=1, min_score=50  -> build.score is NULL -> residual is UNKNOWN (NULL in MARK, false in SEMI, kept in ANTI)
    # - row 4: k=-999 (below ZoneMap min_i64=10 -> pruned!)
    # - row 5: k=9999 (above ZoneMap max_i64=50 -> pruned!)
    # - row 6..25: in-range non-matching keys (11..19, 21..29, 31..32 -> pruned by Blocked Bloom!)
    # - row 26: k=None (NULL key)
    # - row 27: k=50, tag=4, min_score=50 -> MATCHES build row 8!
    probe_k = [10, 20, 30, 40, -999, 9999] + [11 + i for i in range(9)] + [21 + i for i in range(9)] + [31, 32, None, 50]
    probe_tag = [1, 5, 7, 1, 0, 0] + [0] * 20 + [0, 4]
    probe_min_score = [100, 100, 50, 50, 0, 0] + [0] * 20 + [0, 50]
    n_build = len(build_k)
    n_probe = len(probe_k)

    # Residual ExprProgram over combined (build[0..2], probe[3..5]):
    #   r0 = build.score (col 2), r1 = probe.min_score (col 5), r2 = (r0 > r1)
    # Combined with key-level non-equi key: probe.tag != build.tag (TQEX_JOIN_CMP_NEQ).
    residual = _make_expr_program(
        [
            TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=2, result_type=TQEX_TCR_I64),
            TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=5, result_type=TQEX_TCR_I64),
            TqexExprInstr(
                opcode=TQEX_EOP_GREATER_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_BOOL
            ),
        ],
        output_reg=2,
        num_inputs=6,
    )

    b_cols = [
        _make_fixed_col(gpu, build_k, TQEX_TCR_I64, np.int64),
        _make_fixed_col(gpu, build_tag, TQEX_TCR_I64, np.int64),
        _make_fixed_col(gpu, build_score, TQEX_TCR_I64, np.int64),
    ]
    p_cols = [
        _make_fixed_col(gpu, probe_k, TQEX_TCR_I64, np.int64),
        _make_fixed_col(gpu, probe_tag, TQEX_TCR_I64, np.int64),
        _make_fixed_col(gpu, probe_min_score, TQEX_TCR_I64, np.int64),
    ]
    b_tbl, _b_arr = _make_table(b_cols, n_build)
    p_tbl, _p_arr = _make_table(p_cols, n_probe)

    keys = (TqexJoinKeySpec * 2)(
        TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TQEX_JOIN_CMP_EQ),
        TqexJoinKeySpec(build_col_idx=1, probe_col_idx=1, cmp_op=TQEX_JOIN_CMP_NEQ),
    )

    # Build L2 Blocked Bloom + ZoneMap over keys (automatically hashes equi-key subset).
    bloom = TqexJoinBloomFilterHandle()
    rc = gpu.fast.tqex_hash_join_v2_build_bloom_v1(
        ctypes.byref(b_tbl), keys, 2, ctypes.byref(bloom), 0
    )
    assert rc == TQEX_JOIN_OK
    assert bloom.d_bloom_words
    assert bloom.num_blocks >= 16
    assert bloom.has_i64_zonemap == 1
    assert bloom.min_i64 == 10
    assert bloom.max_i64 == 50

    try:
        # DuckDB 1.3.0 Oracle reference
        con = _duckdb_connect()
        try:
            con.execute("CREATE TABLE b(bid INT, k BIGINT, tag BIGINT, score BIGINT)")
            con.execute("CREATE TABLE p(pid INT, k BIGINT, tag BIGINT, min_score BIGINT)")
            con.executemany(
                "INSERT INTO b VALUES (?, ?, ?, ?)",
                [(i, build_k[i], build_tag[i], build_score[i]) for i in range(n_build)],
            )
            con.executemany(
                "INSERT INTO p VALUES (?, ?, ?, ?)",
                [(i, probe_k[i], probe_tag[i], probe_min_score[i]) for i in range(n_probe)],
            )
            expected_semi = [
                r[0]
                for r in con.execute(
                    """
                    SELECT p.pid FROM p SEMI JOIN b
                    ON p.k = b.k AND p.tag != b.tag AND b.score > p.min_score
                    ORDER BY p.pid
                    """
                ).fetchall()
            ]
            expected_anti = [
                r[0]
                for r in con.execute(
                    """
                    SELECT p.pid FROM p ANTI JOIN b
                    ON p.k = b.k AND p.tag != b.tag AND b.score > p.min_score
                    ORDER BY p.pid
                    """
                ).fetchall()
            ]
            expected_inner = sorted(
                con.execute(
                    """
                    SELECT p.pid, b.bid FROM p INNER JOIN b
                    ON p.k = b.k AND p.tag != b.tag AND b.score > p.min_score
                    """
                ).fetchall()
            )
            expected_left = sorted(
                con.execute(
                    """
                    SELECT p.pid, COALESCE(b.bid, -1) FROM p LEFT JOIN b
                    ON p.k = b.k AND p.tag != b.tag AND b.score > p.min_score
                    """
                ).fetchall()
            )
        finally:
            con.close()

        assert expected_semi == [0, 2, 27]

        d_p_out = gpu.alloc(n_probe * n_build * 4)
        d_b_out = gpu.alloc(n_probe * n_build * 4)
        d_mark_v = gpu.alloc(n_probe)
        d_mark_bits = gpu.alloc(((n_probe + 63) // 64) * 8)

        # 1) SEMI with Bloom + ZoneMap pushdown
        plan = TqexJoinPlanDesc(
            join_kind=TQEX_JOIN_SEMI,
            variant_hint=TQEX_JOIN_VARIANT_J4_SEMI_BLOOM,
            num_keys=2,
            keys=keys,
            residual_expr_or_null=ctypes.pointer(residual),
            bloom_pushdown_or_null=ctypes.pointer(bloom),
        )
        res = TqexJoinResultDesc(
            capacity_pairs=n_probe * n_build,
            d_probe_row_ids_out=d_p_out,
            d_build_row_ids_out=d_b_out,
        )
        rc = gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TQEX_JOIN_OK
        assert res.executed_variant == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM
        assert res.bloom_pruned_rows >= 20, f"expected >=20 pruned rows, got {res.bloom_pruned_rows}"
        got_semi = sorted(gpu.download(d_p_out, int(res.out_match_count), np.int32).tolist())
        assert got_semi == expected_semi

        # 2) ANTI with Bloom + ZoneMap pushdown
        plan.join_kind = TQEX_JOIN_ANTI
        rc = gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TQEX_JOIN_OK
        assert res.bloom_pruned_rows >= 20
        got_anti = sorted(gpu.download(d_p_out, int(res.out_match_count), np.int32).tolist())
        assert got_anti == expected_anti

        # 3) MARK with 3-valued SQL logic (row 0/2/27 -> True, row 3 -> NULL via NULL score, row 26 -> NULL via NULL key)
        plan.join_kind = TQEX_JOIN_MARK
        mark_res = TqexJoinResultDesc(
            d_mark_values_out=d_mark_v,
            d_mark_valid_bits_out=d_mark_bits,
        )
        rc = gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(mark_res), 0
        )
        assert rc == TQEX_JOIN_OK
        assert mark_res.out_match_count == n_probe
        assert mark_res.bloom_pruned_rows >= 20
        m_vals = gpu.download(d_mark_v, n_probe, np.uint8).tolist()
        m_valid = _unpack_valid_bits(
            gpu.download(d_mark_bits, (n_probe + 63) // 64, np.uint64), n_probe
        )
        for pid in range(n_probe):
            if pid in (0, 2, 27):
                assert m_valid[pid] is True and m_vals[pid] == 1
            elif pid in (3, 26):
                assert m_valid[pid] is False, f"row {pid} should be SQL NULL in MARK join"
            else:
                assert m_valid[pid] is True and m_vals[pid] == 0

        # 4) INNER & LEFT with Bloom + ZoneMap pushdown
        for kind, expected in ((TQEX_JOIN_INNER, expected_inner), (TQEX_JOIN_LEFT, expected_left)):
            plan.join_kind = kind
            rc = gpu.fast.tqex_hash_join_v2_spec_eval_v1(
                ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
            )
            assert rc == TQEX_JOIN_OK
            assert res.bloom_pruned_rows >= 20
            cnt = int(res.out_match_count)
            got = sorted(
                zip(
                    gpu.download(d_p_out, cnt, np.int32).tolist(),
                    gpu.download(d_b_out, cnt, np.int32).tolist(),
                )
            )
            assert got == expected
    finally:
        rc = gpu.fast.tqex_hash_join_v2_destroy_bloom_v1(ctypes.byref(bloom))
        assert rc == TQEX_JOIN_OK
        assert bloom.d_bloom_words is None


def test_j4_varchar_bloom_and_non_binary_collation_fail_closed(gpu: GpuCtx) -> None:
    b_strs = ["alpha", "beta", "gamma", "shared_prefix_0001"]
    p_strs = ["alpha", "miss_a", "miss_b", "miss_c", "shared_prefix_0001", "shared_prefix_0002", None]
    b_tbl, _ba = _make_table([_make_varchar_col(gpu, b_strs)], len(b_strs))
    p_tbl, _pa = _make_table([_make_varchar_col(gpu, p_strs)], len(p_strs))

    # Non-binary collation MUST fail closed on both build_bloom_v1 and spec_eval_v1.
    bad_key = (TqexJoinKeySpec * 1)(
        TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0, collation_is_non_binary=1)
    )
    bad_bloom = TqexJoinBloomFilterHandle()
    assert (
        gpu.fast.tqex_hash_join_v2_build_bloom_v1(
            ctypes.byref(b_tbl), bad_key, 1, ctypes.byref(bad_bloom), 0
        )
        == TQEX_JOIN_ERR_NON_BINARY_COLLATION
    )
    bad_plan = TqexJoinPlanDesc(
        join_kind=TQEX_JOIN_SEMI,
        variant_hint=TQEX_JOIN_VARIANT_J4_SEMI_BLOOM,
        num_keys=1,
        keys=bad_key,
    )
    bad_res = TqexJoinResultDesc()
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(bad_plan), ctypes.byref(bad_res), 0
        )
        == TQEX_JOIN_ERR_NON_BINARY_COLLATION
    )

    # Binary VARCHAR Bloom pushdown verifies pruning & exact matches.
    ok_key = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))
    bloom = TqexJoinBloomFilterHandle()
    assert (
        gpu.fast.tqex_hash_join_v2_build_bloom_v1(
            ctypes.byref(b_tbl), ok_key, 1, ctypes.byref(bloom), 0
        )
        == TQEX_JOIN_OK
    )
    try:
        assert bloom.has_i64_zonemap == 0
        d_p_out = gpu.alloc(len(p_strs) * 4)
        plan = TqexJoinPlanDesc(
            join_kind=TQEX_JOIN_SEMI,
            variant_hint=TQEX_JOIN_VARIANT_J4_SEMI_BLOOM,
            num_keys=1,
            keys=ok_key,
            bloom_pushdown_or_null=ctypes.pointer(bloom),
        )
        res = TqexJoinResultDesc(capacity_pairs=len(p_strs), d_probe_row_ids_out=d_p_out)
        assert (
            gpu.fast.tqex_hash_join_v2_spec_eval_v1(
                ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
            )
            == TQEX_JOIN_OK
        )
        assert res.bloom_pruned_rows >= 3
        got = sorted(gpu.download(d_p_out, int(res.out_match_count), np.int32).tolist())
        assert got == [0, 4]
    finally:
        assert gpu.fast.tqex_hash_join_v2_destroy_bloom_v1(ctypes.byref(bloom)) == TQEX_JOIN_OK


# ---------------------------------------------------------------------------
# Test 2: J5 Non-Equi Sort-Range (<, <=, >, >=, !=) + 0-Key GPU NLJ + SINGLE (-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmp_op", "sql_op"),
    [
        (TQEX_JOIN_CMP_LT, "<"),
        (TQEX_JOIN_CMP_LE, "<="),
        (TQEX_JOIN_CMP_GT, ">"),
        (TQEX_JOIN_CMP_GE, ">="),
        (TQEX_JOIN_CMP_NEQ, "!="),
    ],
)
def test_j5_sort_range_i64_and_f64_vs_duckdb(gpu: GpuCtx, cmp_op: int, sql_op: str) -> None:
    probe_vals = [-5.0, -0.0, 0.0, 2.5, float("inf"), float("-inf"), float("nan"), None]
    build_vals = [float("-inf"), -1.0, 0.0, 2.5, 10.0, float("inf"), float("nan"), None]
    p_tbl, _pa = _make_table([_make_fixed_col(gpu, probe_vals, TQEX_TCR_F64, np.float64)], len(probe_vals))
    b_tbl, _ba = _make_table([_make_fixed_col(gpu, build_vals, TQEX_TCR_F64, np.float64)], len(build_vals))

    con = _duckdb_connect()
    try:
        con.execute("CREATE TABLE p(pid INT, a DOUBLE)")
        con.execute("CREATE TABLE b(bid INT, b DOUBLE)")
        con.executemany("INSERT INTO p VALUES (?, ?)", list(enumerate(probe_vals)))
        con.executemany("INSERT INTO b VALUES (?, ?)", list(enumerate(build_vals)))
        expected = sorted(
            con.execute(f"SELECT p.pid, b.bid FROM p INNER JOIN b ON p.a {sql_op} b.b").fetchall()
        )
    finally:
        con.close()

    key = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=cmp_op))
    cap = len(probe_vals) * len(build_vals)
    d_p_out = gpu.alloc(cap * 4)
    d_b_out = gpu.alloc(cap * 4)
    plan = TqexJoinPlanDesc(
        join_kind=TQEX_JOIN_INNER,
        variant_hint=TQEX_JOIN_VARIANT_J5_RANGE_NLJ,
        num_keys=1,
        keys=key,
    )
    res = TqexJoinResultDesc(
        capacity_pairs=cap, d_probe_row_ids_out=d_p_out, d_build_row_ids_out=d_b_out
    )
    rc = gpu.fast.tqex_hash_join_v2_spec_eval_v1(
        ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
    )
    assert rc == TQEX_JOIN_OK
    assert res.executed_variant == TQEX_JOIN_VARIANT_J5_RANGE_NLJ
    cnt = int(res.out_match_count)
    got = sorted(
        zip(
            gpu.download(d_p_out, cnt, np.int32).tolist(),
            gpu.download(d_b_out, cnt, np.int32).tolist(),
        )
    )
    assert got == expected


def test_j5_zero_key_nlj_and_single_multi_match(gpu: GpuCtx) -> None:
    # 0-key GPU NESTED_LOOP_JOIN with residual: (build.y + probe.x) > 100
    build_y = [10, 50, 95, None]
    probe_x = [1, 10, 55, 100, None]
    b_tbl, _ba = _make_table([_make_fixed_col(gpu, build_y, TQEX_TCR_I64, np.int64)], len(build_y))
    p_tbl, _pa = _make_table([_make_fixed_col(gpu, probe_x, TQEX_TCR_I64, np.int64)], len(probe_x))

    # Combined inputs: col 0 = build.y, col 1 = probe.x
    residual = _make_expr_program(
        [
            TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TQEX_TCR_I64),
            TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=1, result_type=TQEX_TCR_I64),
            TqexExprInstr(opcode=TQEX_EOP_ADD, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_I64),
            TqexExprInstr(opcode=TQEX_EOP_CONSTANT, dst_reg=3, result_type=TQEX_TCR_I64, imm_i64=100),
            TqexExprInstr(
                opcode=TQEX_EOP_GREATER_THAN, dst_reg=4, src0_reg=2, src1_reg=3, result_type=TQEX_TCR_BOOL
            ),
        ],
        output_reg=4,
        num_inputs=2,
    )

    con = _duckdb_connect()
    try:
        con.execute("CREATE TABLE b(bid INT, y BIGINT)")
        con.execute("CREATE TABLE p(pid INT, x BIGINT)")
        con.executemany("INSERT INTO b VALUES (?, ?)", list(enumerate(build_y)))
        con.executemany("INSERT INTO p VALUES (?, ?)", list(enumerate(probe_x)))
        expected_left = sorted(
            con.execute(
                "SELECT p.pid, COALESCE(b.bid, -1) FROM p LEFT JOIN b ON (b.y + p.x) > 100"
            ).fetchall()
        )
        expected_anti = [
            r[0]
            for r in con.execute(
                "SELECT p.pid FROM p WHERE NOT EXISTS (SELECT 1 FROM b WHERE (b.y + p.x) > 100) ORDER BY p.pid"
            ).fetchall()
        ]
    finally:
        con.close()

    cap = len(probe_x) * len(build_y) + len(probe_x)
    d_p_out = gpu.alloc(cap * 4)
    d_b_out = gpu.alloc(cap * 4)

    # LEFT NLJ
    plan = TqexJoinPlanDesc(
        join_kind=TQEX_JOIN_LEFT,
        variant_hint=TQEX_JOIN_VARIANT_J5_RANGE_NLJ,
        num_keys=0,
        residual_expr_or_null=ctypes.pointer(residual),
    )
    res = TqexJoinResultDesc(
        capacity_pairs=cap, d_probe_row_ids_out=d_p_out, d_build_row_ids_out=d_b_out
    )
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_OK
    )
    assert res.executed_variant == TQEX_JOIN_VARIANT_J5_RANGE_NLJ
    cnt = int(res.out_match_count)
    got_left = sorted(
        zip(
            gpu.download(d_p_out, cnt, np.int32).tolist(),
            gpu.download(d_b_out, cnt, np.int32).tolist(),
        )
    )
    assert got_left == expected_left

    # ANTI NLJ
    plan.join_kind = TQEX_JOIN_ANTI
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_OK
    )
    assert sorted(gpu.download(d_p_out, int(res.out_match_count), np.int32).tolist()) == expected_anti

    # SINGLE NLJ multi-match (probe row 3 with x=100 matches y=10, 50, 95 -> 3 matches -> -5!)
    plan.join_kind = TQEX_JOIN_SINGLE
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_SINGLE_MULTI_MATCH
    )

    # SINGLE NLJ with at most 1 match per probe row (x in [1, 10, None] -> 0, 1, 0 matches -> OK!)
    probe_single_ok = [1, 10, None]
    p_ok_tbl, _poka = _make_table(
        [_make_fixed_col(gpu, probe_single_ok, TQEX_TCR_I64, np.int64)], len(probe_single_ok)
    )
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_ok_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_OK
    )
    cnt = int(res.out_match_count)
    got_single = sorted(
        zip(
            gpu.download(d_p_out, cnt, np.int32).tolist(),
            gpu.download(d_b_out, cnt, np.int32).tolist(),
        )
    )
    assert got_single == [(0, -1), (1, 2), (2, -1)]


# ---------------------------------------------------------------------------
# Test 3: J6 Extreme Skew Warp-Coop (250+ duplicate build rows) + Buffer-Too-Small
# ---------------------------------------------------------------------------


def test_j6_extreme_skew_warp_coop_and_buffer_guard(gpu: GpuCtx) -> None:
    hot_dups = 256
    build_k = [777] * hot_dups + [10, 10, 20, 30, 40, None]
    probe_k = [777, 10, 777, 99, 777, 20, 777, None, 30, 777]
    b_tbl, _ba = _make_table([_make_fixed_col(gpu, build_k, TQEX_TCR_I64, np.int64)], len(build_k))
    p_tbl, _pa = _make_table([_make_fixed_col(gpu, probe_k, TQEX_TCR_I64, np.int64)], len(probe_k))
    key = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

    con = _duckdb_connect()
    try:
        con.execute("CREATE TABLE b(bid INT, k BIGINT)")
        con.execute("CREATE TABLE p(pid INT, k BIGINT)")
        con.executemany("INSERT INTO b VALUES (?, ?)", list(enumerate(build_k)))
        con.executemany("INSERT INTO p VALUES (?, ?)", list(enumerate(probe_k)))
        expected_inner = sorted(
            con.execute("SELECT p.pid, b.bid FROM p INNER JOIN b ON p.k = b.k").fetchall()
        )
        expected_full = sorted(
            con.execute(
                "SELECT COALESCE(p.pid, -1), COALESCE(b.bid, -1) FROM p FULL OUTER JOIN b ON p.k = b.k"
            ).fetchall()
        )
        expected_ndf = sorted(
            con.execute(
                "SELECT p.pid, b.bid FROM p INNER JOIN b ON p.k IS NOT DISTINCT FROM b.k"
            ).fetchall()
        )
    finally:
        con.close()

    # 1) Buffer-too-small check: zero overrun + exact out_match_count reported.
    tiny_p = gpu.alloc(16 * 4)
    tiny_b = gpu.alloc(16 * 4)
    plan = TqexJoinPlanDesc(
        join_kind=TQEX_JOIN_INNER,
        variant_hint=TQEX_JOIN_VARIANT_J6_SKEW_COOP,
        num_keys=1,
        skew_chain_threshold=64,
        keys=key,
    )
    tiny_res = TqexJoinResultDesc(
        capacity_pairs=16, d_probe_row_ids_out=tiny_p, d_build_row_ids_out=tiny_b
    )
    rc = gpu.fast.tqex_hash_join_v2_spec_eval_v1(
        ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(tiny_res), 0
    )
    assert rc == TQEX_JOIN_ERR_BUFFER_TOO_SMALL
    assert tiny_res.out_match_count == len(expected_inner)
    assert tiny_res.max_chain_len_observed >= hot_dups

    # 2) Exact INNER & FULL skew warp-cooperative join vs DuckDB 1.3.0.
    cap = len(expected_full) + 16
    d_p_out = gpu.alloc(cap * 4)
    d_b_out = gpu.alloc(cap * 4)
    for kind, expected in ((TQEX_JOIN_INNER, expected_inner), (TQEX_JOIN_FULL, expected_full)):
        plan.join_kind = kind
        res = TqexJoinResultDesc(
            capacity_pairs=cap, d_probe_row_ids_out=d_p_out, d_build_row_ids_out=d_b_out
        )
        rc = gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        assert rc == TQEX_JOIN_OK
        assert res.executed_variant == TQEX_JOIN_VARIANT_J6_SKEW_COOP
        assert res.max_chain_len_observed >= hot_dups
        cnt = int(res.out_match_count)
        got = sorted(
            zip(
                gpu.download(d_p_out, cnt, np.int32).tolist(),
                gpu.download(d_b_out, cnt, np.int32).tolist(),
            )
        )
        assert got == expected

    # 3) IS NOT DISTINCT FROM (NULL == NULL) under J6
    plan.join_kind = TQEX_JOIN_INNER
    plan.is_not_distinct_from_mask = 1
    res = TqexJoinResultDesc(
        capacity_pairs=cap, d_probe_row_ids_out=d_p_out, d_build_row_ids_out=d_b_out
    )
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_OK
    )
    cnt = int(res.out_match_count)
    got_ndf = sorted(
        zip(
            gpu.download(d_p_out, cnt, np.int32).tolist(),
            gpu.download(d_b_out, cnt, np.int32).tolist(),
        )
    )
    assert got_ndf == expected_ndf


# ---------------------------------------------------------------------------
# Test 4: General Multi-Key GPU Sort & Bounded TopN (Mixed Types + Long VARCHAR)
# ---------------------------------------------------------------------------


def test_multi_key_gpu_sort_and_topn_mixed_types_vs_duckdb(gpu: GpuCtx) -> None:
    assert gpu.fast.tqex_sort_v2_abi_version_v1() == TQEX_SORT_V2_ABI_VERSION

    # Mixed adversarial dataset covering:
    # - k0: I64 DESC NULLS FIRST (includes None, INT64_MIN, INT64_MAX, ties)
    # - k1: F64 ASC NULLS LAST (includes -Inf, -1.5, -0.0, +0.0, +1.5, +Inf, NaN, None)
    # - k2: DECIMAL(38,2) / I128 ASC NULLS LAST (values exceeding INT64_MAX & negative)
    # - k3: VARCHAR ASC NULLS FIRST (>7-byte shared prefixes, 7-vs-8-byte prefix, "", None)
    huge_pos = 10**25 + 12345
    huge_neg = -(10**25 + 99999)
    rows: list[tuple[int | None, float | None, int | None, str | None]] = [
        (10, float("nan"), 100, "abcdefg_0002"),
        (10, float("inf"), 100, "abcdefg_0001"),
        (10, float("-inf"), 100, "abcdefg"),
        (10, 0.0, huge_pos, "abcdefg_0001"),
        (10, -0.0, huge_neg, "abcdefg_0000"),
        (10, -0.0, huge_neg, "abcdefg"),
        (10, 0.0, huge_neg, None),
        (10, 0.0, huge_neg, ""),
        (10, None, 0, "z"),
        (None, 1.0, 5, "prefix_123456789_b"),
        (None, 1.0, 5, "prefix_123456789_a"),
        (None, 1.0, None, "prefix_123456789_a"),
        (-(1 << 63), -0.0, 0, "abcdefg_tail_2"),
        (-(1 << 63), 0.0, 0, "abcdefg_tail_1"),
        ((1 << 63) - 1, 1.5, 42, "hello"),
        (10, float("nan"), 100, "abcdefg_0001"),
        (10, float("nan"), 100, "abcdefg_0001"),  # exact duplicate -> tests stable_tiebreak!
    ]
    n = len(rows)

    c0 = _make_fixed_col(gpu, [r[0] for r in rows], TQEX_TCR_I64, np.int64)
    c1 = _make_fixed_col(gpu, [r[1] for r in rows], TQEX_TCR_F64, np.float64)
    c2 = _make_i128_col(gpu, [r[2] for r in rows])
    c3 = _make_varchar_col(gpu, [r[3] for r in rows])
    tbl, _tarr = _make_table([c0, c1, c2, c3], n)

    # DuckDB 1.3.0 Oracle reference (tie-breaking on rid mirrors stable_tiebreak=1)
    con = _duckdb_connect()
    try:
        con.execute("CREATE TABLE t(rid INT, k0 BIGINT, k1 DOUBLE, k2 HUGEINT, k3 VARCHAR)")
        con.executemany(
            "INSERT INTO t VALUES (?, ?, ?, CAST(? AS HUGEINT), ?)",
            [(i, r[0], r[1], None if r[2] is None else str(r[2]), r[3]) for i, r in enumerate(rows)],
        )
        expected_full = [
            r[0]
            for r in con.execute(
                """
                SELECT rid FROM t
                ORDER BY
                    k0 DESC NULLS FIRST,
                    k1 ASC NULLS LAST,
                    k2 ASC NULLS LAST,
                    k3 ASC NULLS FIRST,
                    rid ASC
                """
            ).fetchall()
        ]
    finally:
        con.close()

    keys = (TqexSortKeySpec * 4)(
        TqexSortKeySpec(col_idx=0, order_flags=TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_FIRST),
        TqexSortKeySpec(col_idx=1, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST),
        TqexSortKeySpec(col_idx=2, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST),
        TqexSortKeySpec(col_idx=3, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST),
    )

    # 1) Full Sort
    d_out = gpu.alloc(n * 4)
    h_cnt = ctypes.c_uint64(0)
    plan = TqexSortPlanDesc(num_keys=4, stable_tiebreak=1, has_limit=0, keys=keys)
    assert (
        gpu.fast.tqex_sort_v2_multi_key_v1(
            ctypes.byref(tbl), ctypes.byref(plan), d_out, ctypes.byref(h_cnt), 0
        )
        == TQEX_SORT_OK
    )
    assert h_cnt.value == n
    assert gpu.download(d_out, n, np.uint32).tolist() == expected_full

    # 2) Bounded TopN (LIMIT + OFFSET slices, including edge slices)
    for limit_k, offset_m in ((5, 0), (5, 4), (10, 12), (5, n), (0, 3)):
        plan_topn = TqexSortPlanDesc(
            num_keys=4,
            stable_tiebreak=1,
            has_limit=1,
            limit_k=limit_k,
            offset_m=offset_m,
            keys=keys,
        )
        d_slice = gpu.alloc(max(1, limit_k) * 4)
        h_slice = ctypes.c_uint64(0)
        assert (
            gpu.fast.tqex_sort_v2_multi_key_v1(
                ctypes.byref(tbl), ctypes.byref(plan_topn), d_slice, ctypes.byref(h_slice), 0
            )
            == TQEX_SORT_OK
        )
        expected_slice = expected_full[offset_m : offset_m + limit_k]
        assert h_slice.value == len(expected_slice)
        if expected_slice:
            assert gpu.download(d_slice, len(expected_slice), np.uint32).tolist() == expected_slice

    # 3) Non-binary collation fail-closed guard
    bad_keys = (TqexSortKeySpec * 4)(*keys)
    bad_keys[3].collation_is_non_binary = 1
    bad_plan = TqexSortPlanDesc(num_keys=4, stable_tiebreak=1, has_limit=0, keys=bad_keys)
    assert (
        gpu.fast.tqex_sort_v2_multi_key_v1(
            ctypes.byref(tbl), ctypes.byref(bad_plan), d_out, ctypes.byref(h_cnt), 0
        )
        == TQEX_SORT_ERR_NON_BINARY_COLLATION
    )


def test_multi_key_gpu_sort_lsd_radix_short_varchar_and_exact_lex_dict(gpu: GpuCtx) -> None:
    # Exercises the fast LSD Radix path (fixed I64 nullable + short <=7-byte VARCHAR + exact-lex dict).
    short_strs = ["beta", "alpha", "alpha\x00", "alpha", None, "", "a123456", "a123455"]
    dict_codes = [3, 1, 2, 1, 0, 4, 2, 2]
    i64_keys = [100, None, 100, 100, -5, 100, None, 100]
    n = len(short_strs)

    c_i64 = _make_fixed_col(gpu, i64_keys, TQEX_TCR_I64, np.int64)
    c_str = _make_varchar_col(gpu, short_strs)
    c_dict = _make_fixed_col(gpu, dict_codes, TQEX_TCR_U32, np.uint32)
    tbl, _tarr = _make_table([c_i64, c_str, c_dict], n)

    keys = (TqexSortKeySpec * 3)(
        TqexSortKeySpec(col_idx=0, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST),
        TqexSortKeySpec(col_idx=1, order_flags=TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_FIRST),
        TqexSortKeySpec(
            col_idx=2,
            order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST,
            use_exact_lex_dict=1,
        ),
    )

    # Verify byte-wise DESC order directly (including embedded NUL byte)
    def _cmp_rows(a: int, b: int) -> int:
        va, vb = i64_keys[a], i64_keys[b]
        if (va is None) != (vb is None):
            return 1 if va is None else -1
        if va is not None and va != vb:
            return -1 if va < vb else 1
        sa, sb = short_strs[a], short_strs[b]
        if (sa is None) != (sb is None):
            return -1 if sa is None else 1
        if sa is not None and sa != sb:
            ba, bb = sa.encode("utf-8"), sb.encode("utf-8")
            return -1 if ba > bb else 1
        if dict_codes[a] != dict_codes[b]:
            return -1 if dict_codes[a] < dict_codes[b] else 1
        return -1 if a < b else (1 if a > b else 0)

    from functools import cmp_to_key

    expected = sorted(range(n), key=cmp_to_key(_cmp_rows))

    d_out = gpu.alloc(n * 4)
    h_cnt = ctypes.c_uint64(0)
    plan = TqexSortPlanDesc(num_keys=3, stable_tiebreak=1, has_limit=0, keys=keys)
    assert (
        gpu.fast.tqex_sort_v2_multi_key_v1(
            ctypes.byref(tbl), ctypes.byref(plan), d_out, ctypes.byref(h_cnt), 0
        )
        == TQEX_SORT_OK
    )
    assert h_cnt.value == n
    assert gpu.download(d_out, n, np.uint32).tolist() == expected


def test_j4_empty_build_and_sort_empty_single_small_types(gpu: GpuCtx) -> None:
    # Empty build table MARK join: even NULL probe key must produce valid FALSE (not NULL).
    b_empty_tbl, _bea = _make_table([_make_fixed_col(gpu, [], TQEX_TCR_I64, np.int64)], 0)
    p_vals = [10, None, 20]
    p_tbl, _pa = _make_table([_make_fixed_col(gpu, p_vals, TQEX_TCR_I64, np.int64)], len(p_vals))
    key = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

    d_mv = gpu.alloc(len(p_vals))
    d_mb = gpu.alloc(8)
    plan = TqexJoinPlanDesc(
        join_kind=TQEX_JOIN_MARK,
        variant_hint=TQEX_JOIN_VARIANT_J4_SEMI_BLOOM,
        num_keys=1,
        keys=key,
    )
    res = TqexJoinResultDesc(d_mark_values_out=d_mv, d_mark_valid_bits_out=d_mb)
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_empty_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_OK
    )
    assert res.out_match_count == len(p_vals)
    assert gpu.download(d_mv, len(p_vals), np.uint8).tolist() == [0, 0, 0]
    assert _unpack_valid_bits(gpu.download(d_mb, 1, np.uint64), len(p_vals)) == [True, True, True]

    # Empty & 1-row Sort + F32/BOOL/I8/U16 mixed types.
    h_cnt = ctypes.c_uint64(99)
    skey1 = (TqexSortKeySpec * 1)(TqexSortKeySpec(col_idx=0, order_flags=TQEX_TCR_ORDER_ASC))
    splan1 = TqexSortPlanDesc(num_keys=1, stable_tiebreak=1, has_limit=0, keys=skey1)
    assert (
        gpu.fast.tqex_sort_v2_multi_key_v1(
            ctypes.byref(b_empty_tbl), ctypes.byref(splan1), 0, ctypes.byref(h_cnt), 0
        )
        == TQEX_SORT_OK
    )
    assert h_cnt.value == 0

    b_col = _make_fixed_col(gpu, [1, 0, 1, 0, None], TQEX_TCR_BOOL, np.uint8)
    f_col = _make_fixed_col(
        gpu, [float("nan"), -0.0, float("inf"), 0.0, -3.5], TQEX_TCR_F32, np.float32
    )
    i8_col = _make_fixed_col(gpu, [10, -5, 10, -10, 0], TQEX_TCR_I8, np.int8)
    small_tbl, _sta = _make_table([b_col, f_col, i8_col], 5)
    skeys = (TqexSortKeySpec * 3)(
        TqexSortKeySpec(col_idx=0, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST),
        TqexSortKeySpec(col_idx=1, order_flags=TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_FIRST),
        TqexSortKeySpec(col_idx=2, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST),
    )
    d_out = gpu.alloc(5 * 4)
    splan3 = TqexSortPlanDesc(num_keys=3, stable_tiebreak=1, has_limit=0, keys=skeys)
    assert (
        gpu.fast.tqex_sort_v2_multi_key_v1(
            ctypes.byref(small_tbl), ctypes.byref(splan3), d_out, ctypes.byref(h_cnt), 0
        )
        == TQEX_SORT_OK
    )
    assert h_cnt.value == 5
    # Group FALSE (rows 1,3): f32 -0.0 == +0.0, tiebreak by i8 ASC (-10 < -5) -> [3, 1]
    # Group TRUE (rows 0,2): f32 DESC (NaN > +Inf) -> [0, 2]
    # Group NULL (row 4): NULLS LAST -> [4]
    assert gpu.download(d_out, 5, np.uint32).tolist() == [3, 1, 0, 2, 4]


def test_j5_sort_range_all_join_kinds_i64_vs_duckdb(gpu: GpuCtx) -> None:
    probe_a = [5, 10, 20, 30, None]
    build_b = [10, 15, 25, None]
    p_tbl, _pa = _make_table([_make_fixed_col(gpu, probe_a, TQEX_TCR_I64, np.int64)], len(probe_a))
    b_tbl, _ba = _make_table([_make_fixed_col(gpu, build_b, TQEX_TCR_I64, np.int64)], len(build_b))
    key_ge = (TqexJoinKeySpec * 1)(
        TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0, cmp_op=TQEX_JOIN_CMP_GE)
    )

    con = _duckdb_connect()
    try:
        con.execute("CREATE TABLE p(pid INT, a BIGINT)")
        con.execute("CREATE TABLE b(bid INT, b BIGINT)")
        con.executemany("INSERT INTO p VALUES (?, ?)", list(enumerate(probe_a)))
        con.executemany("INSERT INTO b VALUES (?, ?)", list(enumerate(build_b)))
        exp_left = sorted(
            con.execute("SELECT p.pid, COALESCE(b.bid, -1) FROM p LEFT JOIN b ON p.a >= b.b").fetchall()
        )
        exp_right = sorted(
            con.execute("SELECT COALESCE(p.pid, -1), b.bid FROM p RIGHT JOIN b ON p.a >= b.b").fetchall()
        )
        exp_full = sorted(
            con.execute(
                "SELECT COALESCE(p.pid, -1), COALESCE(b.bid, -1) FROM p FULL OUTER JOIN b ON p.a >= b.b"
            ).fetchall()
        )
        exp_semi = [
            r[0] for r in con.execute("SELECT p.pid FROM p SEMI JOIN b ON p.a >= b.b ORDER BY p.pid").fetchall()
        ]
        exp_anti = [
            r[0] for r in con.execute("SELECT p.pid FROM p ANTI JOIN b ON p.a >= b.b ORDER BY p.pid").fetchall()
        ]
    finally:
        con.close()

    cap = len(probe_a) * len(build_b) + len(probe_a) + len(build_b)
    d_p = gpu.alloc(cap * 4)
    d_b = gpu.alloc(cap * 4)
    for kind, expected in (
        (TQEX_JOIN_LEFT, exp_left),
        (TQEX_JOIN_RIGHT, exp_right),
        (TQEX_JOIN_FULL, exp_full),
    ):
        plan = TqexJoinPlanDesc(
            join_kind=kind, variant_hint=TQEX_JOIN_VARIANT_J5_RANGE_NLJ, num_keys=1, keys=key_ge
        )
        res = TqexJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_p, d_build_row_ids_out=d_b)
        assert (
            gpu.fast.tqex_hash_join_v2_spec_eval_v1(
                ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
            )
            == TQEX_JOIN_OK
        )
        cnt = int(res.out_match_count)
        got = sorted(
            zip(gpu.download(d_p, cnt, np.int32).tolist(), gpu.download(d_b, cnt, np.int32).tolist())
        )
        assert got == expected

    for kind, expected in ((TQEX_JOIN_SEMI, exp_semi), (TQEX_JOIN_ANTI, exp_anti)):
        plan = TqexJoinPlanDesc(
            join_kind=kind, variant_hint=TQEX_JOIN_VARIANT_J5_RANGE_NLJ, num_keys=1, keys=key_ge
        )
        res = TqexJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_p, d_build_row_ids_out=d_b)
        assert (
            gpu.fast.tqex_hash_join_v2_spec_eval_v1(
                ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
            )
            == TQEX_JOIN_OK
        )
        assert sorted(gpu.download(d_p, int(res.out_match_count), np.int32).tolist()) == expected

    # MARK with NULL on build side: p.a=5 (< all non-null build, but build has NULL -> UNKNOWN!),
    # p.a in {10, 20, 30} -> TRUE (valid=1, val=1), p.a=None -> UNKNOWN (valid=0).
    d_mv = gpu.alloc(len(probe_a))
    d_mb = gpu.alloc(8)
    mplan = TqexJoinPlanDesc(
        join_kind=TQEX_JOIN_MARK, variant_hint=TQEX_JOIN_VARIANT_J5_RANGE_NLJ, num_keys=1, keys=key_ge
    )
    mres = TqexJoinResultDesc(d_mark_values_out=d_mv, d_mark_valid_bits_out=d_mb)
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(mplan), ctypes.byref(mres), 0
        )
        == TQEX_JOIN_OK
    )
    assert gpu.download(d_mv, len(probe_a), np.uint8).tolist() == [0, 1, 1, 1, 0]
    assert _unpack_valid_bits(gpu.download(d_mb, 1, np.uint64), len(probe_a)) == [
        False,
        True,
        True,
        True,
        False,
    ]


def test_j6_multiblock_skew_300_dups_and_multi_key_10k_sort_vs_duckdb(gpu: GpuCtx) -> None:
    # Multi-block J6 warp-coop skew: 2048 probe rows hitting a hot key with 300 build duplicates.
    rng = np.random.default_rng(42)
    hot_dups = 300
    build_k = [999] * hot_dups + list(range(100))
    build_v = list(range(hot_dups)) + list(range(100))
    probe_k = [999 if (i % 64 == 0) else int(rng.integers(0, 150)) for i in range(2048)]
    probe_min_v = [295 if (i % 64 == 0) else 50 for i in range(2048)]

    b_tbl, _ba = _make_table(
        [
            _make_fixed_col(gpu, build_k, TQEX_TCR_I64, np.int64),
            _make_fixed_col(gpu, build_v, TQEX_TCR_I64, np.int64),
        ],
        len(build_k),
    )
    p_tbl, _pa = _make_table(
        [
            _make_fixed_col(gpu, probe_k, TQEX_TCR_I64, np.int64),
            _make_fixed_col(gpu, probe_min_v, TQEX_TCR_I64, np.int64),
        ],
        len(probe_k),
    )
    key = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))
    # Residual: build.v (col 1) >= probe.min_v (col 3) -> using (build.v > probe.min_v)
    residual = _make_expr_program(
        [
            TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=1, result_type=TQEX_TCR_I64),
            TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=1, src0_reg=3, result_type=TQEX_TCR_I64),
            TqexExprInstr(
                opcode=TQEX_EOP_GREATER_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_BOOL
            ),
        ],
        output_reg=2,
        num_inputs=4,
    )

    con = _duckdb_connect()
    try:
        con.execute("CREATE TABLE b(bid INT, k BIGINT, v BIGINT)")
        con.execute("CREATE TABLE p(pid INT, k BIGINT, min_v BIGINT)")
        con.executemany("INSERT INTO b VALUES (?, ?, ?)", [(i, build_k[i], build_v[i]) for i in range(len(build_k))])
        con.executemany(
            "INSERT INTO p VALUES (?, ?, ?)", [(i, probe_k[i], probe_min_v[i]) for i in range(len(probe_k))]
        )
        expected_pairs = sorted(
            con.execute(
                "SELECT p.pid, b.bid FROM p INNER JOIN b ON p.k = b.k AND b.v > p.min_v"
            ).fetchall()
        )
    finally:
        con.close()

    cap = len(expected_pairs) + 64
    d_p = gpu.alloc(cap * 4)
    d_b = gpu.alloc(cap * 4)
    plan = TqexJoinPlanDesc(
        join_kind=TQEX_JOIN_INNER,
        variant_hint=TQEX_JOIN_VARIANT_J6_SKEW_COOP,
        num_keys=1,
        skew_chain_threshold=64,
        keys=key,
        residual_expr_or_null=ctypes.pointer(residual),
    )
    res = TqexJoinResultDesc(capacity_pairs=cap, d_probe_row_ids_out=d_p, d_build_row_ids_out=d_b)
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_OK
    )
    assert res.max_chain_len_observed >= hot_dups
    cnt = int(res.out_match_count)
    got = sorted(
        zip(gpu.download(d_p, cnt, np.int32).tolist(), gpu.download(d_b, cnt, np.int32).tolist())
    )
    assert got == expected_pairs

    # SINGLE under J6 skew -> must return TQEX_JOIN_SINGLE_MULTI_MATCH (-5).
    plan.join_kind = TQEX_JOIN_SINGLE
    assert (
        gpu.fast.tqex_hash_join_v2_spec_eval_v1(
            ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0
        )
        == TQEX_JOIN_SINGLE_MULTI_MATCH
    )

    # 4,096-row mixed-type GPU Sort + TopN (LIMIT 50 OFFSET 137) vs DuckDB 1.3.0.
    n_sort = 4096
    k0_vals = [None if (i % 19 == 0) else int(rng.integers(-50, 50)) for i in range(n_sort)]
    f_pool = [-float("inf"), -2.5, -0.0, 0.0, 2.5, float("inf"), float("nan"), None]
    k1_vals = [f_pool[int(rng.integers(0, len(f_pool)))] for _ in range(n_sort)]
    k2_vals = [
        None if (i % 23 == 0) else (int(rng.integers(-10, 10)) * (10**22) + int(rng.integers(-500, 500)))
        for i in range(n_sort)
    ]
    k3_vals = [
        None if (i % 29 == 0) else f"long_shared_prefix_{int(rng.integers(0, 64)):03d}_{i % 7}"
        for i in range(n_sort)
    ]

    s_tbl, _sta = _make_table(
        [
            _make_fixed_col(gpu, k0_vals, TQEX_TCR_I64, np.int64),
            _make_fixed_col(gpu, k1_vals, TQEX_TCR_F64, np.float64),
            _make_i128_col(gpu, k2_vals),
            _make_varchar_col(gpu, k3_vals),
        ],
        n_sort,
    )
    skeys = (TqexSortKeySpec * 4)(
        TqexSortKeySpec(col_idx=0, order_flags=TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_FIRST),
        TqexSortKeySpec(col_idx=1, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST),
        TqexSortKeySpec(col_idx=2, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST),
        TqexSortKeySpec(col_idx=3, order_flags=TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST),
    )

    con = _duckdb_connect()
    try:
        con.execute("CREATE TABLE s(rid INT, k0 BIGINT, k1 DOUBLE, k2 HUGEINT, k3 VARCHAR)")
        con.executemany(
            "INSERT INTO s VALUES (?, ?, ?, CAST(? AS HUGEINT), ?)",
            [
                (i, k0_vals[i], k1_vals[i], None if k2_vals[i] is None else str(k2_vals[i]), k3_vals[i])
                for i in range(n_sort)
            ],
        )
        expected_topn = [
            r[0]
            for r in con.execute(
                """
                SELECT rid FROM s
                ORDER BY
                    k0 DESC NULLS FIRST,
                    k1 ASC NULLS LAST,
                    k2 ASC NULLS LAST,
                    k3 ASC NULLS FIRST,
                    rid ASC
                LIMIT 50 OFFSET 137
                """
            ).fetchall()
        ]
    finally:
        con.close()

    d_topn = gpu.alloc(50 * 4)
    h_cnt = ctypes.c_uint64(0)
    splan = TqexSortPlanDesc(
        num_keys=4, stable_tiebreak=1, has_limit=1, limit_k=50, offset_m=137, keys=skeys
    )
    assert (
        gpu.fast.tqex_sort_v2_multi_key_v1(
            ctypes.byref(s_tbl), ctypes.byref(splan), d_topn, ctypes.byref(h_cnt), 0
        )
        == TQEX_SORT_OK
    )
    assert h_cnt.value == 50
    assert gpu.download(d_topn, 50, np.uint32).tolist() == expected_topn


# ---------------------------------------------------------------------------
# Test 5: Post-Merge Cross-Variant Parity (J1 / J2 / J3 / J6) When core_eval_v1 Exists
# ---------------------------------------------------------------------------


def test_post_merge_cross_variant_join_parity_j1_j2_j3_j6(gpu: GpuCtx) -> None:
    if not hasattr(gpu.fast, "tqex_hash_join_v2_core_eval_v1"):
        pytest.skip("tqex_hash_join_v2_core_eval_v1 not present (pre-merge worktree)")

    build_k = [10, 20, 20, 30, 40, 50, 50, 50, None]
    probe_k = [20, 50, 10, 99, 50, None, 30]
    b_tbl, _ba = _make_table([_make_fixed_col(gpu, build_k, TQEX_TCR_I64, np.int64)], len(build_k))
    p_tbl, _pa = _make_table([_make_fixed_col(gpu, probe_k, TQEX_TCR_I64, np.int64)], len(probe_k))
    key = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))

    cap = len(build_k) * len(probe_k)
    d_p_out = gpu.alloc(cap * 4)
    d_b_out = gpu.alloc(cap * 4)

    def _run_variant(variant: int, use_core: bool) -> list[tuple[int, int]]:
        plan = TqexJoinPlanDesc(
            join_kind=TQEX_JOIN_INNER,
            variant_hint=variant,
            num_keys=1,
            skew_chain_threshold=2,
            keys=key,
        )
        res = TqexJoinResultDesc(
            capacity_pairs=cap, d_probe_row_ids_out=d_p_out, d_build_row_ids_out=d_b_out
        )
        fn = (
            gpu.fast.tqex_hash_join_v2_core_eval_v1
            if use_core
            else gpu.fast.tqex_hash_join_v2_spec_eval_v1
        )
        rc = fn(ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0)
        assert rc == TQEX_JOIN_OK
        cnt = int(res.out_match_count)
        return sorted(
            zip(
                gpu.download(d_p_out, cnt, np.int32).tolist(),
                gpu.download(d_b_out, cnt, np.int32).tolist(),
            )
        )

    ref_j6 = _run_variant(TQEX_JOIN_VARIANT_J6_SKEW_COOP, use_core=False)
    for core_var in (
        TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST,
        TQEX_JOIN_VARIANT_J2_CHAINED_PROBE,
        TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED,
    ):
        assert _run_variant(core_var, use_core=True) == ref_j6


# ---------------------------------------------------------------------------
# Test 6: Fresh-Subprocess Zero-LibTorch Isolation Guard
# ---------------------------------------------------------------------------


def test_zero_libtorch_isolation_subprocess() -> None:
    if not FAST_GPU_LIB.is_file():
        pytest.skip(f"libtqex_rocm_fast.so not built at {FAST_GPU_LIB}")

    script = f"""
import ctypes, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from verification.variant_oracle_matrix.test_complex_join_sort_variants import (
    FAST_GPU_LIB, GpuCtx, TQEX_JOIN_OK, TQEX_JOIN_SEMI, TQEX_JOIN_VARIANT_J4_SEMI_BLOOM,
    TQEX_SORT_OK, TQEX_TCR_I64, TQEX_TCR_ORDER_ASC, TqexJoinBloomFilterHandle,
    TqexJoinKeySpec, TqexJoinPlanDesc, TqexJoinResultDesc, TqexSortKeySpec, TqexSortPlanDesc,
    _make_fixed_col, _make_table,
)
import numpy as np

gpu = GpuCtx(FAST_GPU_LIB)
try:
    b_tbl, _ba = _make_table([_make_fixed_col(gpu, [10, 20, 30], TQEX_TCR_I64, np.int64)], 3)
    p_tbl, _pa = _make_table([_make_fixed_col(gpu, [20, 99, 10], TQEX_TCR_I64, np.int64)], 3)
    key = (TqexJoinKeySpec * 1)(TqexJoinKeySpec(build_col_idx=0, probe_col_idx=0))
    bloom = TqexJoinBloomFilterHandle()
    assert gpu.fast.tqex_hash_join_v2_build_bloom_v1(ctypes.byref(b_tbl), key, 1, ctypes.byref(bloom), 0) == TQEX_JOIN_OK
    d_p = gpu.alloc(16)
    plan = TqexJoinPlanDesc(join_kind=TQEX_JOIN_SEMI, variant_hint=TQEX_JOIN_VARIANT_J4_SEMI_BLOOM,
                            num_keys=1, keys=key, bloom_pushdown_or_null=ctypes.pointer(bloom))
    res = TqexJoinResultDesc(capacity_pairs=4, d_probe_row_ids_out=d_p)
    assert gpu.fast.tqex_hash_join_v2_spec_eval_v1(ctypes.byref(b_tbl), ctypes.byref(p_tbl), ctypes.byref(plan), ctypes.byref(res), 0) == TQEX_JOIN_OK
    assert gpu.fast.tqex_hash_join_v2_destroy_bloom_v1(ctypes.byref(bloom)) == TQEX_JOIN_OK

    skey = (TqexSortKeySpec * 1)(TqexSortKeySpec(col_idx=0, order_flags=TQEX_TCR_ORDER_ASC))
    splan = TqexSortPlanDesc(num_keys=1, stable_tiebreak=1, has_limit=0, keys=skey)
    d_s = gpu.alloc(16)
    h_cnt = ctypes.c_uint64(0)
    assert gpu.fast.tqex_sort_v2_multi_key_v1(ctypes.byref(p_tbl), ctypes.byref(splan), d_s, ctypes.byref(h_cnt), 0) == TQEX_SORT_OK
    assert h_cnt.value == 3

    assert "torch" not in sys.modules, "PyTorch must never be imported!"
    maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    assert "libtqex_libtorch.so" not in maps, "libtqex_libtorch.so must never be loaded!"
finally:
    gpu.free_all()
print("ZERO_LIBTORCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_LIBTORCH_OK" in proc.stdout
