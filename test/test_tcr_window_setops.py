# SPDX-License-Identifier: Apache-2.0
"""Comprehensive DuckDB 1.3.0 oracle & zero-LibTorch test suite for native TCR
window functions (TcrWindow), SQL bag/set operations (TcrSetOps), and composable
filter/projection in libtqex_rocm_fast.so.

Strictly zero PyTorch / LibTorch imports; resolves the exact GPU runtime library
linked by native/build/libtqex_rocm_fast.so via ldd.
"""

from __future__ import annotations

from collections import Counter
import ctypes
import math
from pathlib import Path
import struct
import subprocess
import sys

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# ---------------------------------------------------------------------------
# C ABI Constants (frozen native/include/tqex_tcr_ra_c_api.h & companions)
# ---------------------------------------------------------------------------

TQEX_TCR_RA_ABI_VERSION = 1
TQEX_TCR_RA_MAX_KEYS = 16

# TqexTcrRaStatus
TQEX_TCR_RA_OK = 0
TQEX_TCR_RA_ERR_INVALID_ARG = -1
TQEX_TCR_RA_ERR_UNSUPPORTED_OP = -2
TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME = -3
TQEX_TCR_RA_ERR_NON_BINARY_COLLATION = -4
TQEX_TCR_RA_ERR_DEVICE_ALLOC = -5
TQEX_TCR_RA_ERR_KERNEL_LAUNCH = -6
TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL = -7

# TqexTcrWindowFunc
TQEX_WIN_ROW_NUMBER = 0
TQEX_WIN_RANK = 1
TQEX_WIN_DENSE_RANK = 2
TQEX_WIN_LAG = 3
TQEX_WIN_LEAD = 4
TQEX_WIN_SUM_I128 = 5
TQEX_WIN_SUM_F64 = 6
TQEX_WIN_AVG = 7
TQEX_WIN_MIN = 8
TQEX_WIN_MAX = 9
TQEX_WIN_COUNT = 10
TQEX_WIN_COUNT_STAR = 11

# TqexTcrWindowFrameKind
TQEX_WIN_FRAME_FULL_PARTITION = 0
TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT = 1
TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT = 2
TQEX_WIN_FRAME_UNSUPPORTED = 3

# TqexTcrSetOpKind
TQEX_SETOP_UNION = 0
TQEX_SETOP_UNION_ALL = 1
TQEX_SETOP_INTERSECT = 2
TQEX_SETOP_INTERSECT_ALL = 3
TQEX_SETOP_EXCEPT = 4
TQEX_SETOP_EXCEPT_ALL = 5

# TqexTcrOrderFlags
TQEX_TCR_ORDER_ASC = 0
TQEX_TCR_ORDER_DESC = 1
TQEX_TCR_ORDER_NULLS_FIRST = 0
TQEX_TCR_ORDER_NULLS_LAST = 2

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

# TqexExprOp (subset needed for filter predicate tests)
TQEX_EOP_COLUMN = 1
TQEX_EOP_CONSTANT = 2
TQEX_EOP_GREATER_THAN = 11
TQEX_EOP_LESS_THAN = 9
TQEX_EOP_AND = 13

I128_NP_DTYPE = np.dtype([("lo", "<u8"), ("hi", "<i8")])


# ---------------------------------------------------------------------------
# ctypes Struct Layouts matching Frozen C11 Headers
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


class TqexTcrWindowSpec(ctypes.Structure):
    _fields_ = [
        ("func_kind", ctypes.c_int32),
        ("frame_kind", ctypes.c_int32),
        ("num_partition_keys", ctypes.c_uint32),
        ("num_order_keys", ctypes.c_uint32),
        ("partition_col_idxs", ctypes.c_uint32 * TQEX_TCR_RA_MAX_KEYS),
        ("order_col_idxs", ctypes.c_uint32 * TQEX_TCR_RA_MAX_KEYS),
        ("order_flags", ctypes.c_uint32 * TQEX_TCR_RA_MAX_KEYS),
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


class TqexTcrSetOpSpec(ctypes.Structure):
    _fields_ = [
        ("setop_kind", ctypes.c_int32),
        ("num_cols", ctypes.c_uint32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
    ]


class TqexTcrSetOpResult(ctypes.Structure):
    _fields_ = [
        ("out_row_count", ctypes.c_uint64),
        ("capacity_rows", ctypes.c_uint64),
        ("d_out_side", ctypes.c_void_p),
        ("d_out_row_ids", ctypes.c_void_p),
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


assert ctypes.sizeof(TqexTcrColumnView) == 104
assert ctypes.sizeof(TqexTcrTableDesc) == 24
assert ctypes.sizeof(TqexTcrWindowSpec) == 240
assert ctypes.sizeof(TqexTcrSetOpSpec) == 16
assert ctypes.sizeof(TqexTcrSetOpResult) == 32
assert ctypes.sizeof(TqexExprInstr) == 24
assert ctypes.sizeof(TqexExprProgramDesc) == 1872


# ---------------------------------------------------------------------------
# Zero-LibTorch GPU Runtime Loader (exact ldd-resolved libcudart / libamdhip64)
# ---------------------------------------------------------------------------


class GpuRuntime:
    """Thin ctypes wrapper resolving the exact GPU runtime linked by libtqex_rocm_fast.so."""

    MEMCPY_H2D = 1
    MEMCPY_D2H = 2

    def __init__(self, fast_lib_path: Path) -> None:
        if not fast_lib_path.is_file():
            pytest.skip(f"libtqex_rocm_fast.so not built at {fast_lib_path}")
        self.fast = ctypes.CDLL(str(fast_lib_path), mode=ctypes.RTLD_LOCAL)
        self._bind_ra_symbols()
        self.rt, self._prefix = self._load_linked_gpu_runtime(fast_lib_path)
        self._bind_runtime_symbols()

    def _bind_ra_symbols(self) -> None:
        self.fast.tqex_tcr_ra_abi_version_v1.argtypes = []
        self.fast.tqex_tcr_ra_abi_version_v1.restype = ctypes.c_uint32

        self.fast.tqex_tcr_window_eval_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexTcrWindowSpec),
            ctypes.POINTER(TqexTcrColumnView),
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_window_eval_v1.restype = ctypes.c_int32

        self.fast.tqex_tcr_setop_eval_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexTcrSetOpSpec),
            ctypes.POINTER(TqexTcrSetOpResult),
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_setop_eval_v1.restype = ctypes.c_int32

        self.fast.tqex_tcr_ra_filter_project_v1.argtypes = [
            ctypes.POINTER(TqexTcrTableDesc),
            ctypes.POINTER(TqexExprProgramDesc),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_ra_filter_project_v1.restype = ctypes.c_int32

    @staticmethod
    def _load_linked_gpu_runtime(fast_lib_path: Path) -> tuple[ctypes.CDLL, str]:
        ldd_out = subprocess.check_output(["ldd", str(fast_lib_path)], text=True)
        for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
            for line in ldd_out.splitlines():
                if needle in line and "=>" in line:
                    rhs = line.split("=>", 1)[1].strip().split()[0]
                    if Path(rhs).is_file():
                        return ctypes.CDLL(rhs, mode=ctypes.RTLD_LOCAL), prefix
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
        for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
            for line in maps_text.splitlines():
                tokens = line.split()
                if len(tokens) >= 6 and needle in tokens[-1]:
                    return ctypes.CDLL(tokens[-1], mode=ctypes.RTLD_LOCAL), prefix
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
        assert rc == 0, f"{self._prefix}Malloc({nbytes}) failed: {rc}"
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            rc = self._free(ctypes.c_void_p(ptr))
            assert rc == 0, f"{self._prefix}Free failed: {rc}"

    def memset(self, ptr: int, byte_val: int, nbytes: int) -> None:
        if nbytes > 0:
            rc = self._memset(ctypes.c_void_p(ptr), int(byte_val), int(nbytes))
            assert rc == 0, f"{self._prefix}Memset failed: {rc}"

    def upload(self, arr: np.ndarray) -> int:
        c_arr = np.ascontiguousarray(arr)
        ptr = self.alloc(c_arr.nbytes)
        if c_arr.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(ptr),
                ctypes.c_void_p(c_arr.ctypes.data),
                c_arr.nbytes,
                self.MEMCPY_H2D,
            )
            assert rc == 0, f"{self._prefix}Memcpy H2D failed: {rc}"
        return ptr

    def download(self, ptr: int, count: int, dtype) -> np.ndarray:
        out = np.empty(count, dtype=dtype)
        if out.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_void_p(ptr),
                out.nbytes,
                self.MEMCPY_D2H,
            )
            assert rc == 0, f"{self._prefix}Memcpy D2H failed: {rc}"
        return out


class AllocPool:
    """Scoped device buffer pool for leak-free GPU test allocations."""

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


# ---------------------------------------------------------------------------
# Encoding, Validity Bitmask, Column Upload, & DuckDB Oracle Helpers
# ---------------------------------------------------------------------------


def pack_validity(valid_bools: np.ndarray) -> np.ndarray:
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
        tail_mask = (1 << rem) - 1
        assert (int(words[-1]) & ~tail_mask) == 0


def float64_from_bits(bits: int) -> np.float64:
    return np.frombuffer(struct.pack("<Q", bits), dtype=np.float64)[0]


def float64_to_i64_bits(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


def float32_to_i64_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def pyints_to_i128_array(vals: list[int]) -> np.ndarray:
    arr = np.empty(len(vals), dtype=I128_NP_DTYPE)
    mask64 = (1 << 64) - 1
    for i, v in enumerate(vals):
        lo = v & mask64
        hi = v >> 64
        arr[i]["lo"] = lo
        arr[i]["hi"] = hi
    return arr


def i128_array_to_pyints(arr: np.ndarray) -> list[int]:
    return [(int(r["hi"]) << 64) + int(r["lo"]) for r in arr]


def upload_fixed_col(
    pool: AllocPool, arr: np.ndarray, dtype: int, valid: np.ndarray | None = None
) -> TqexTcrColumnView:
    n = len(arr)
    d_data = pool.upload(arr) if n > 0 else 0
    d_valid = 0
    has_nulls = 0
    if valid is not None and n > 0:
        v_arr = np.asarray(valid, dtype=np.bool_)
        d_valid = pool.upload(pack_validity(v_arr))
        has_nulls = 0 if bool(np.all(v_arr)) else 1
    return TqexTcrColumnView(
        data=ctypes.c_void_p(d_data) if d_data else None,
        offsets=None,
        lengths=None,
        valid_bits=ctypes.c_void_p(d_valid) if d_valid else None,
        row_count=n,
        byte_count=0,
        dtype=dtype,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=has_nulls,
    )


def upload_varchar_col(pool: AllocPool, values: list[str | None]) -> TqexTcrColumnView:
    n = len(values)
    offsets = np.empty(n + 1, dtype=np.uint32)
    valid = np.empty(n, dtype=np.bool_)
    chunks: list[bytes] = []
    pos = 0
    for i, s in enumerate(values):
        offsets[i] = pos
        if s is None:
            valid[i] = False
        else:
            valid[i] = True
            b = s.encode("utf-8")
            chunks.append(b)
            pos += len(b)
    offsets[n] = pos
    raw = b"".join(chunks)
    d_chars = pool.upload(np.frombuffer(raw, dtype=np.uint8)) if len(raw) > 0 else 0
    d_offs = pool.upload(offsets) if n > 0 else 0
    has_nulls = 0 if (n == 0 or bool(np.all(valid))) else 1
    d_valid = pool.upload(pack_validity(valid)) if (n > 0 and has_nulls) else 0
    return TqexTcrColumnView(
        data=ctypes.c_void_p(d_chars) if d_chars else None,
        offsets=ctypes.c_void_p(d_offs) if d_offs else None,
        lengths=None,
        valid_bits=ctypes.c_void_p(d_valid) if d_valid else None,
        row_count=n,
        byte_count=len(raw),
        dtype=TQEX_TCR_VARCHAR,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=has_nulls,
    )


def make_table(cols: list[TqexTcrColumnView], row_count: int) -> tuple[TqexTcrTableDesc, ctypes.Array]:
    arr = (TqexTcrColumnView * len(cols))(*cols)
    tbl = TqexTcrTableDesc(
        num_cols=len(cols),
        _pad=0,
        row_count=row_count,
        cols=arr if len(cols) > 0 else None,
    )
    return tbl, arr


def make_window_spec(
    func_kind: int,
    frame_kind: int = TQEX_WIN_FRAME_FULL_PARTITION,
    part_cols: list[int] | None = None,
    order_cols: list[int] | None = None,
    order_flags: list[int] | None = None,
    value_col_idx: int = 0,
    lag_lead_offset: int = 1,
    has_default_value: int = 0,
    default_i64_or_bits: int = 0,
    has_exclude_clause: int = 0,
    ignore_nulls: int = 0,
    has_filter_clause: int = 0,
    collation_is_non_binary: int = 0,
) -> TqexTcrWindowSpec:
    spec = TqexTcrWindowSpec()
    spec.func_kind = func_kind
    spec.frame_kind = frame_kind
    part_cols = part_cols or []
    order_cols = order_cols or []
    order_flags = order_flags or [0] * len(order_cols)
    spec.num_partition_keys = len(part_cols)
    spec.num_order_keys = len(order_cols)
    for i, c in enumerate(part_cols):
        spec.partition_col_idxs[i] = c
    for i, c in enumerate(order_cols):
        spec.order_col_idxs[i] = c
    for i, f in enumerate(order_flags):
        spec.order_flags[i] = f
    spec.value_col_idx = value_col_idx
    spec.lag_lead_offset = lag_lead_offset
    spec.has_default_value = has_default_value
    spec.default_i64_or_bits = default_i64_or_bits
    spec.has_exclude_clause = has_exclude_clause
    spec.ignore_nulls = ignore_nulls
    spec.has_filter_clause = has_filter_clause
    spec.collation_is_non_binary = collation_is_non_binary
    return spec


def run_window(
    gpu: GpuRuntime,
    pool: AllocPool,
    table: TqexTcrTableDesc,
    spec: TqexTcrWindowSpec,
    out_dtype: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    n = int(table.row_count)
    if out_dtype == TQEX_TCR_I128:
        np_dt = I128_NP_DTYPE
        itemsize = 16
    elif out_dtype == TQEX_TCR_I64:
        np_dt = np.int64
        itemsize = 8
    elif out_dtype == TQEX_TCR_F64:
        np_dt = np.float64
        itemsize = 8
    elif out_dtype == TQEX_TCR_F32:
        np_dt = np.float32
        itemsize = 4
    elif out_dtype == TQEX_TCR_I32:
        np_dt = np.int32
        itemsize = 4
    else:
        raise ValueError(f"Unsupported test out_dtype {out_dtype}")

    nwords = (n + 63) // 64
    d_out = pool.alloc(max(1, n * itemsize), fill_byte=0xAA) if n > 0 else 0
    d_vout = pool.alloc(max(1, nwords * 8), fill_byte=0xFF) if n > 0 else 0
    dst = TqexTcrColumnView(
        data=ctypes.c_void_p(d_out) if d_out else None,
        offsets=None,
        lengths=None,
        valid_bits=ctypes.c_void_p(d_vout) if d_vout else None,
        row_count=n,
        byte_count=0,
        dtype=out_dtype,
        storage_kind=TQEX_TCR_STORAGE_FLAT,
        has_nulls=0,
    )
    rc = gpu.fast.tqex_tcr_window_eval_v1(ctypes.byref(table), ctypes.byref(spec), ctypes.byref(dst), 0)
    assert rc == TQEX_TCR_RA_OK, f"tqex_tcr_window_eval_v1 failed with {rc}"
    assert dst.row_count == n
    if n == 0:
        return np.empty(0, dtype=np_dt), np.empty(0, dtype=np.bool_), int(dst.has_nulls)
    vals = gpu.download(d_out, n, np_dt)
    vwords = gpu.download(d_vout, nwords, np.uint64)
    assert_tail_bits_zero(vwords, n)
    valid = unpack_validity(vwords, n)
    assert int(dst.has_nulls) == (0 if bool(np.all(valid)) else 1)
    return vals, valid, int(dst.has_nulls)


def canonical_scalar_key(v):
    """Canonical Python key for comparing bags/rows with NaN==NaN, -0.0==+0.0, NULL==NULL."""
    if v is None:
        return ("NULL", 0)
    if isinstance(v, float):
        if math.isnan(v):
            return ("F", "NaN")
        return ("F", 0.0 if v == 0.0 else v)
    return ("V", v)


def assert_nullable_list_equal(
    got_vals: np.ndarray,
    got_valid: np.ndarray,
    expected: list,
    is_float: bool = False,
    is_i128: bool = False,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    assert len(got_vals) == len(expected)
    assert len(got_valid) == len(expected)
    decoded = i128_array_to_pyints(got_vals) if is_i128 else got_vals
    for i, exp in enumerate(expected):
        if exp is None:
            assert not bool(got_valid[i]), f"row {i}: expected NULL, got valid value {decoded[i]}"
        else:
            assert bool(got_valid[i]), f"row {i}: expected {exp!r}, got NULL"
            if is_float:
                g = float(decoded[i])
                e = float(exp)
                if math.isnan(e):
                    assert math.isnan(g), f"row {i}: expected NaN, got {g}"
                elif math.isinf(e):
                    assert g == e, f"row {i}: expected {e}, got {g}"
                else:
                    assert math.isclose(g, e, rel_tol=rtol, abs_tol=atol), (
                        f"row {i}: expected {e}, got {g}"
                    )
            else:
                assert int(decoded[i]) == int(exp), f"row {i}: expected {exp}, got {decoded[i]}"


@pytest.fixture(scope="module")
def gpu() -> GpuRuntime:
    return GpuRuntime(FAST_GPU_LIB)


@pytest.fixture(scope="module")
def con() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(config={"threads": "4"})
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# 1. ABI Version & Zero-LibTorch Subprocess Isolation
# ---------------------------------------------------------------------------


def test_ra_abi_version_and_zero_libtorch_subprocess(gpu: GpuRuntime) -> None:
    assert gpu.fast.tqex_tcr_ra_abi_version_v1() == TQEX_TCR_RA_ABI_VERSION

    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "lib.tqex_tcr_ra_abi_version_v1.argtypes = []; "
        "lib.tqex_tcr_ra_abi_version_v1.restype = ctypes.c_uint32; "
        "assert lib.tqex_tcr_ra_abi_version_v1() == 1; "
        "assert hasattr(lib, 'tqex_tcr_window_eval_v1'); "
        "assert hasattr(lib, 'tqex_tcr_setop_eval_v1'); "
        "assert hasattr(lib, 'tqex_tcr_ra_filter_project_v1'); "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtqex_libtorch.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtqex_rocm_fast.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 2. TcrWindow Fail-Closed Checks (ALL 5 Mandatory Guards)
# ---------------------------------------------------------------------------


def test_window_fail_closed_all_five_guards(gpu: GpuRuntime) -> None:
    with AllocPool(gpu) as pool:
        c0 = upload_fixed_col(pool, np.array([1, 2, 3], dtype=np.int64), TQEX_TCR_I64)
        tbl, _keep = make_table([c0], 3)
        d_out = pool.alloc(3 * 8)
        dst = TqexTcrColumnView(
            data=ctypes.c_void_p(d_out),
            row_count=3,
            dtype=TQEX_TCR_I64,
            storage_kind=TQEX_TCR_STORAGE_FLAT,
        )

        # 1. TQEX_WIN_FRAME_UNSUPPORTED
        spec1 = make_window_spec(TQEX_WIN_COUNT_STAR, frame_kind=TQEX_WIN_FRAME_UNSUPPORTED)
        assert (
            gpu.fast.tqex_tcr_window_eval_v1(ctypes.byref(tbl), ctypes.byref(spec1), ctypes.byref(dst), 0)
            == TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME
        )

        # 2. has_exclude_clause != 0
        spec2 = make_window_spec(
            TQEX_WIN_SUM_F64, frame_kind=TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, has_exclude_clause=1
        )
        assert (
            gpu.fast.tqex_tcr_window_eval_v1(ctypes.byref(tbl), ctypes.byref(spec2), ctypes.byref(dst), 0)
            == TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME
        )

        # 3. ignore_nulls != 0 (both aggregate & LAG)
        spec3 = make_window_spec(
            TQEX_WIN_LAG, frame_kind=TQEX_WIN_FRAME_FULL_PARTITION, value_col_idx=0, ignore_nulls=1
        )
        assert (
            gpu.fast.tqex_tcr_window_eval_v1(ctypes.byref(tbl), ctypes.byref(spec3), ctypes.byref(dst), 0)
            == TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME
        )

        # 4. has_filter_clause != 0
        spec4 = make_window_spec(
            TQEX_WIN_COUNT, frame_kind=TQEX_WIN_FRAME_FULL_PARTITION, value_col_idx=0, has_filter_clause=1
        )
        assert (
            gpu.fast.tqex_tcr_window_eval_v1(ctypes.byref(tbl), ctypes.byref(spec4), ctypes.byref(dst), 0)
            == TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME
        )

        # 5. collation_is_non_binary != 0
        spec5 = make_window_spec(
            TQEX_WIN_ROW_NUMBER, frame_kind=TQEX_WIN_FRAME_FULL_PARTITION, collation_is_non_binary=1
        )
        assert (
            gpu.fast.tqex_tcr_window_eval_v1(ctypes.byref(tbl), ctypes.byref(spec5), ctypes.byref(dst), 0)
            == TQEX_TCR_RA_ERR_NON_BINARY_COLLATION
        )


# ---------------------------------------------------------------------------
# 3. TcrWindow: ALL 12 Functions x ALL 3 Frame Modes vs DuckDB 1.3.0 Oracle
# ---------------------------------------------------------------------------


def test_window_all_12_functions_and_3_frames_vs_duckdb(
    gpu: GpuRuntime, con: duckdb.DuckDBPyConnection
) -> None:
    # Shuffled input with ties in ORDER BY, NULL values, all-NULL partition (p=3),
    # NULL partition key (p=None), and NULL order key to verify exact inverse scatter
    # and distinct ROWS vs RANGE vs FULL_PARTITION framing.
    rows = [
        # (rid, p, ord_k, val_i64, val_f64)
        (0, 2, 20, 100, 10.5),
        (1, 1, 10, 5, 1.5),
        (2, 2, 10, 50, 5.0),
        (3, 1, 20, 7, 2.5),
        (4, 3, 10, None, None),
        (5, 1, 20, 13, 4.5),     # tie with rid=3 on (p=1, ord_k=20)
        (6, 2, 20, None, None),  # tie with rid=0 on (p=2, ord_k=20), NULL value
        (7, 1, 30, 20, 8.0),
        (8, 3, 20, None, None),  # all-NULL partition p=3
        (9, None, 10, 11, 3.0),  # NULL partition key
        (10, None, 10, 19, 7.0), # tie inside NULL partition
        (11, 2, 20, 40, 4.0),    # 3-way tie on (p=2, ord_k=20)
        (12, 1, None, 2, 0.5),   # NULL order key inside p=1
        (13, 1, None, 3, 1.0),   # tied NULL order key inside p=1
        (14, None, 20, None, None),
    ]
    n = len(rows)

    con.execute("CREATE OR REPLACE TEMP TABLE w_test (rid INT, p BIGINT, ord_k BIGINT, vi BIGINT, vf DOUBLE)")
    con.executemany("INSERT INTO w_test VALUES (?, ?, ?, ?, ?)", rows)

    p_arr = np.array([0 if r[1] is None else r[1] for r in rows], dtype=np.int64)
    p_val = np.array([r[1] is not None for r in rows], dtype=np.bool_)
    o_arr = np.array([0 if r[2] is None else r[2] for r in rows], dtype=np.int64)
    o_val = np.array([r[2] is not None for r in rows], dtype=np.bool_)
    vi_arr = np.array([0 if r[3] is None else r[3] for r in rows], dtype=np.int64)
    vi_val = np.array([r[3] is not None for r in rows], dtype=np.bool_)
    vf_arr = np.array([0.0 if r[4] is None else r[4] for r in rows], dtype=np.float64)
    vf_val = np.array([r[4] is not None for r in rows], dtype=np.bool_)

    # Use explicit deterministic tie-break `rid ASC` ONLY for order-sensitive functions
    # (ROW_NUMBER, LAG, LEAD, ROWS frame) because GPU sort preserves input row order `rid ASC`.
    order_flags_list = [
        (TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST, "ASC NULLS FIRST"),
        (TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_LAST, "DESC NULLS LAST"),
    ]

    with AllocPool(gpu) as pool:
        cols = [
            upload_fixed_col(pool, p_arr, TQEX_TCR_I64, p_val),
            upload_fixed_col(pool, o_arr, TQEX_TCR_I64, o_val),
            upload_fixed_col(pool, vi_arr, TQEX_TCR_I64, vi_val),
            upload_fixed_col(pool, vf_arr, TQEX_TCR_F64, vf_val),
        ]
        tbl, _keep = make_table(cols, n)

        for oflag, sql_ord in order_flags_list:
            # 1-3: ROW_NUMBER, RANK, DENSE_RANK
            for fn_enum, sql_expr in (
                (TQEX_WIN_ROW_NUMBER, f"ROW_NUMBER() OVER (PARTITION BY p ORDER BY ord_k {sql_ord}, rid ASC)"),
                (TQEX_WIN_RANK, f"RANK() OVER (PARTITION BY p ORDER BY ord_k {sql_ord})"),
                (TQEX_WIN_DENSE_RANK, f"DENSE_RANK() OVER (PARTITION BY p ORDER BY ord_k {sql_ord})"),
            ):
                spec = make_window_spec(
                    fn_enum,
                    frame_kind=TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT,
                    part_cols=[0],
                    order_cols=[1],
                    order_flags=[oflag],
                )
                vals, valid, has_nulls = run_window(gpu, pool, tbl, spec, TQEX_TCR_I64)
                assert has_nulls == 0
                exp = [r[0] for r in con.execute(f"SELECT {sql_expr} FROM w_test ORDER BY rid").fetchall()]
                assert_nullable_list_equal(vals, valid, exp)

            # 4-5: LAG & LEAD (with NULL default AND with explicit default value, I64 and F64)
            for fn_enum, sql_fn, offset in (
                (TQEX_WIN_LAG, "LAG", 1),
                (TQEX_WIN_LAG, "LAG", 2),
                (TQEX_WIN_LEAD, "LEAD", 1),
                (TQEX_WIN_LEAD, "LEAD", 2),
            ):
                # Without default (out-of-partition -> SQL NULL)
                spec_null = make_window_spec(
                    fn_enum,
                    frame_kind=TQEX_WIN_FRAME_FULL_PARTITION,
                    part_cols=[0],
                    order_cols=[1],
                    order_flags=[oflag],
                    value_col_idx=2,
                    lag_lead_offset=offset,
                    has_default_value=0,
                )
                vals, valid, _ = run_window(gpu, pool, tbl, spec_null, TQEX_TCR_I64)
                exp = [
                    r[0]
                    for r in con.execute(
                        f"SELECT {sql_fn}(vi, {offset}) OVER (PARTITION BY p ORDER BY ord_k {sql_ord}, rid ASC) "
                        "FROM w_test ORDER BY rid"
                    ).fetchall()
                ]
                assert_nullable_list_equal(vals, valid, exp)

                # With integer default (-999)
                spec_def = make_window_spec(
                    fn_enum,
                    frame_kind=TQEX_WIN_FRAME_FULL_PARTITION,
                    part_cols=[0],
                    order_cols=[1],
                    order_flags=[oflag],
                    value_col_idx=2,
                    lag_lead_offset=offset,
                    has_default_value=1,
                    default_i64_or_bits=-999,
                )
                vals_d, valid_d, _ = run_window(gpu, pool, tbl, spec_def, TQEX_TCR_I64)
                exp_d = [
                    r[0]
                    for r in con.execute(
                        f"SELECT {sql_fn}(vi, {offset}, -999) OVER (PARTITION BY p ORDER BY ord_k {sql_ord}, rid ASC) "
                        "FROM w_test ORDER BY rid"
                    ).fetchall()
                ]
                assert_nullable_list_equal(vals_d, valid_d, exp_d)

                # With F64 default (-12.75)
                spec_fdef = make_window_spec(
                    fn_enum,
                    frame_kind=TQEX_WIN_FRAME_FULL_PARTITION,
                    part_cols=[0],
                    order_cols=[1],
                    order_flags=[oflag],
                    value_col_idx=3,
                    lag_lead_offset=offset,
                    has_default_value=1,
                    default_i64_or_bits=float64_to_i64_bits(-12.75),
                )
                vals_f, valid_f, _ = run_window(gpu, pool, tbl, spec_fdef, TQEX_TCR_F64)
                exp_f = [
                    r[0]
                    for r in con.execute(
                        f"SELECT {sql_fn}(vf, {offset}, -12.75::DOUBLE) "
                        f"OVER (PARTITION BY p ORDER BY ord_k {sql_ord}, rid ASC) "
                        "FROM w_test ORDER BY rid"
                    ).fetchall()
                ]
                assert_nullable_list_equal(vals_f, valid_f, exp_f, is_float=True)

            # 6-12: ALL 7 Aggregates x ALL 3 Frame Modes!
            frame_configs = [
                (
                    TQEX_WIN_FRAME_FULL_PARTITION,
                    f"ORDER BY ord_k {sql_ord}, rid ASC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
                ),
                (
                    TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT,
                    f"ORDER BY ord_k {sql_ord}, rid ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
                ),
                (
                    TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT,
                    f"ORDER BY ord_k {sql_ord} RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
                ),
            ]

            agg_results_by_fn_frame: dict[tuple[int, int], list] = {}
            for fn_enum, val_idx, out_dt, sql_agg, sql_cast, is_flt, is_128 in (
                (TQEX_WIN_SUM_I128, 2, TQEX_TCR_I128, "SUM(vi)", "::HUGEINT", False, True),
                (TQEX_WIN_SUM_F64, 3, TQEX_TCR_F64, "SUM(vf)", "::DOUBLE", True, False),
                (TQEX_WIN_AVG, 3, TQEX_TCR_F64, "AVG(vf)", "::DOUBLE", True, False),
                (TQEX_WIN_MIN, 2, TQEX_TCR_I64, "MIN(vi)", "", False, False),
                (TQEX_WIN_MAX, 2, TQEX_TCR_I64, "MAX(vi)", "", False, False),
                (TQEX_WIN_COUNT, 2, TQEX_TCR_I64, "COUNT(vi)", "", False, False),
                (TQEX_WIN_COUNT_STAR, 0, TQEX_TCR_I64, "COUNT(*)", "", False, False),
            ):
                for frame_kind, sql_frame in frame_configs:
                    spec = make_window_spec(
                        fn_enum,
                        frame_kind=frame_kind,
                        part_cols=[0],
                        order_cols=[1],
                        order_flags=[oflag],
                        value_col_idx=val_idx,
                    )
                    vals, valid, _ = run_window(gpu, pool, tbl, spec, out_dt)
                    exp = [
                        r[0]
                        for r in con.execute(
                            f"SELECT ({sql_agg} OVER (PARTITION BY p {sql_frame})){sql_cast} "
                            "FROM w_test ORDER BY rid"
                        ).fetchall()
                    ]
                    assert_nullable_list_equal(vals, valid, exp, is_float=is_flt, is_i128=is_128)
                    decoded = i128_array_to_pyints(vals) if is_128 else vals.tolist()
                    agg_results_by_fn_frame[(fn_enum, frame_kind)] = [
                        decoded[i] if valid[i] else None for i in range(n)
                    ]

            # Explicitly verify ROWS != RANGE on tied ORDER BY rows!
            for fn_enum in (
                TQEX_WIN_SUM_I128,
                TQEX_WIN_SUM_F64,
                TQEX_WIN_AVG,
                TQEX_WIN_COUNT,
                TQEX_WIN_COUNT_STAR,
            ):
                rows_res = agg_results_by_fn_frame[(fn_enum, TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT)]
                range_res = agg_results_by_fn_frame[(fn_enum, TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT)]
                full_res = agg_results_by_fn_frame[(fn_enum, TQEX_WIN_FRAME_FULL_PARTITION)]
                assert rows_res != range_res, f"Expected ROWS != RANGE for func {fn_enum}"
                assert range_res != full_res, f"Expected RANGE != FULL_PARTITION for func {fn_enum}"


def test_window_nan_neg_zero_null_partitioning_and_i128_carry(
    gpu: GpuRuntime, con: duckdb.DuckDBPyConnection
) -> None:
    nan1 = float64_from_bits(0x7FF8000000000000)
    nan2 = float64_from_bits(0xFFF8000000000042)
    nan3 = float64_from_bits(0x7FF8123456789ABC)

    # Partition key contains distinct NaN bit patterns, -0.0, +0.0, +Inf, and NULLs.
    p_vals = np.array([nan1, -0.0, 0.0, nan2, 0.0, np.inf, nan3, 0.0], dtype=np.float64)
    p_valid = np.array([True, True, True, True, False, True, True, False], dtype=np.bool_)
    o_vals = np.array([nan2, -0.0, +0.0, nan1, 1.0, 1.0, np.inf, 1.0], dtype=np.float64)
    # Huge I64 values that overflow signed 64-bit when summed!
    big = (1 << 62) + 12345
    v_vals = np.array([big, big, big, big, big, 7, big, big], dtype=np.int64)
    n = len(p_vals)

    with AllocPool(gpu) as pool:
        cols = [
            upload_fixed_col(pool, p_vals, TQEX_TCR_F64, p_valid),
            upload_fixed_col(pool, o_vals, TQEX_TCR_F64),
            upload_fixed_col(pool, v_vals, TQEX_TCR_I64),
        ]
        tbl, _keep = make_table(cols, n)

        # FULL_PARTITION SUM_I128:
        #   - NaN partition = rows {0, 3, 6} -> 3 * big
        #   - 0.0 partition (-0.0 == +0.0) = rows {1, 2} -> 2 * big
        #   - NULL partition = rows {4, 7} -> 2 * big
        #   - +Inf partition = row {5} -> 7
        spec_sum = make_window_spec(
            TQEX_WIN_SUM_I128,
            frame_kind=TQEX_WIN_FRAME_FULL_PARTITION,
            part_cols=[0],
            value_col_idx=2,
        )
        vals, valid, has_nulls = run_window(gpu, pool, tbl, spec_sum, TQEX_TCR_I128)
        assert has_nulls == 0
        expected_sum = [3 * big, 2 * big, 2 * big, 3 * big, 2 * big, 7, 3 * big, 2 * big]
        assert_nullable_list_equal(vals, valid, expected_sum, is_i128=True)

        # RANK() within NaN partition ordered by o_vals ASC:
        #   row 6 (+Inf) -> rank 1; rows 0 & 3 (nan2 == nan1 > +Inf) -> rank 2!
        # Within 0.0 partition ordered by o_vals ASC:
        #   rows 1 (-0.0) & 2 (+0.0) are peers -> both rank 1!
        spec_rank = make_window_spec(
            TQEX_WIN_RANK,
            frame_kind=TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT,
            part_cols=[0],
            order_cols=[1],
            order_flags=[TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST],
        )
        rvals, rvalid, _ = run_window(gpu, pool, tbl, spec_rank, TQEX_TCR_I64)
        assert_nullable_list_equal(rvals, rvalid, [2, 1, 1, 2, 1, 1, 1, 1])

        # MIN / MAX on F64 with NaN > +Inf verified against DuckDB 1.3.0
        con.execute("CREATE OR REPLACE TEMP TABLE w_nan (rid INT, p DOUBLE, x DOUBLE)")
        con.executemany(
            "INSERT INTO w_nan VALUES (?, ?, ?)",
            [
                (i, None if not p_valid[i] else float(p_vals[i]), float(o_vals[i]))
                for i in range(n)
            ],
        )
        for fn_enum, sql_fn in ((TQEX_WIN_MIN, "MIN"), (TQEX_WIN_MAX, "MAX")):
            spec_mm = make_window_spec(
                fn_enum,
                frame_kind=TQEX_WIN_FRAME_FULL_PARTITION,
                part_cols=[0],
                value_col_idx=1,
            )
            mm_vals, mm_valid, _ = run_window(gpu, pool, tbl, spec_mm, TQEX_TCR_F64)
            exp_mm = [
                r[0]
                for r in con.execute(
                    f"SELECT {sql_fn}(x) OVER (PARTITION BY p) FROM w_nan ORDER BY rid"
                ).fetchall()
            ]
            assert_nullable_list_equal(mm_vals, mm_valid, exp_mm, is_float=True)


def test_window_empty_single_varchar_partition_and_scale(
    gpu: GpuRuntime, con: duckdb.DuckDBPyConnection
) -> None:
    with AllocPool(gpu) as pool:
        # Empty input
        c_empty = upload_fixed_col(pool, np.empty(0, dtype=np.int64), TQEX_TCR_I64)
        t_empty, _k0 = make_table([c_empty], 0)
        spec_e = make_window_spec(TQEX_WIN_ROW_NUMBER, part_cols=[0], order_cols=[0])
        v_e, m_e, hn_e = run_window(gpu, pool, t_empty, spec_e, TQEX_TCR_I64)
        assert len(v_e) == 0 and len(m_e) == 0 and hn_e == 0

        # Single row + no partition/order keys
        c_one = upload_fixed_col(pool, np.array([42], dtype=np.int64), TQEX_TCR_I64)
        t_one, _k1 = make_table([c_one], 1)
        spec_1 = make_window_spec(TQEX_WIN_AVG, frame_kind=TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, value_col_idx=0)
        v_1, m_1, hn_1 = run_window(gpu, pool, t_one, spec_1, TQEX_TCR_F64)
        assert_nullable_list_equal(v_1, m_1, [42.0], is_float=True)
        assert hn_1 == 0

        # Multi-key VARCHAR + I64 partition with 4,097 rows (non-multiple of 64 to stress tail bits)
        rng = np.random.default_rng(4401)
        n = 4097
        vocab = [None, "", "alpha", "beta", "gamma", "delta"]
        p_str = [vocab[int(i)] for i in rng.integers(0, len(vocab), size=n)]
        ord_i = rng.integers(0, 12, size=n, dtype=np.int64)
        val_i = rng.integers(-500, 500, size=n, dtype=np.int64)
        val_mask = rng.random(n) > 0.15

        con.execute("CREATE OR REPLACE TEMP TABLE w_big (rid INT, ps VARCHAR, ok BIGINT, vi BIGINT)")
        con.executemany(
            "INSERT INTO w_big VALUES (?, ?, ?, ?)",
            [(i, p_str[i], int(ord_i[i]), int(val_i[i]) if val_mask[i] else None) for i in range(n)],
        )

        cols = [
            upload_varchar_col(pool, p_str),
            upload_fixed_col(pool, ord_i, TQEX_TCR_I64),
            upload_fixed_col(pool, val_i, TQEX_TCR_I64, val_mask),
        ]
        t_big, _kb = make_table(cols, n)

        spec_rng = make_window_spec(
            TQEX_WIN_SUM_I128,
            frame_kind=TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT,
            part_cols=[0],
            order_cols=[1],
            order_flags=[TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST],
            value_col_idx=2,
        )
        got_v, got_m, _ = run_window(gpu, pool, t_big, spec_rng, TQEX_TCR_I128)
        exp_rng = [
            r[0]
            for r in con.execute(
                "SELECT (SUM(vi) OVER (PARTITION BY ps ORDER BY ok ASC NULLS FIRST "
                "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW))::HUGEINT FROM w_big ORDER BY rid"
            ).fetchall()
        ]
        assert_nullable_list_equal(got_v, got_m, exp_rng, is_i128=True)


# ---------------------------------------------------------------------------
# 4. TcrSetOps: ALL 6 Set Ops, Mixed Types, Multiplicities, Fail-Closed & Buffer Probe
# ---------------------------------------------------------------------------


def _eval_setop_rows(
    gpu: GpuRuntime,
    pool: AllocPool,
    lhs_tbl: TqexTcrTableDesc,
    rhs_tbl: TqexTcrTableDesc,
    lhs_rows: list[tuple],
    rhs_rows: list[tuple],
    setop_kind: int,
    num_cols: int,
) -> list[tuple]:
    spec = TqexTcrSetOpSpec(setop_kind=setop_kind, num_cols=num_cols, collation_is_non_binary=0)
    cap = max(1, int(lhs_tbl.row_count) + int(rhs_tbl.row_count))
    d_side = pool.alloc(cap, fill_byte=0xEE)
    d_ids = pool.alloc(cap * 4, fill_byte=0xEE)
    res = TqexTcrSetOpResult(
        out_row_count=0,
        capacity_rows=cap,
        d_out_side=ctypes.c_void_p(d_side),
        d_out_row_ids=ctypes.c_void_p(d_ids),
    )
    rc = gpu.fast.tqex_tcr_setop_eval_v1(
        ctypes.byref(lhs_tbl), ctypes.byref(rhs_tbl), ctypes.byref(spec), ctypes.byref(res), 0
    )
    assert rc == TQEX_TCR_RA_OK, f"setop_kind={setop_kind} failed with {rc}"
    out_n = int(res.out_row_count)
    if out_n == 0:
        return []
    sides = gpu.download(d_side, out_n, np.uint8)
    ids = gpu.download(d_ids, out_n, np.uint32)
    out_rows = []
    for s, idx in zip(sides.tolist(), ids.tolist()):
        assert s in (0, 1)
        out_rows.append(lhs_rows[idx] if s == 0 else rhs_rows[idx])
    return out_rows


def _rows_to_canonical_counter(rows: list[tuple]) -> Counter:
    return Counter(tuple(canonical_scalar_key(x) for x in row) for row in rows)


def test_setops_all_6_mixed_types_and_bag_multiplicities_vs_duckdb(
    gpu: GpuRuntime, con: duckdb.DuckDBPyConnection
) -> None:
    nan_a = float(float64_from_bits(0x7FF8000000000000))
    nan_b = float(float64_from_bits(0xFFF8000000000099))
    nan_c = float(float64_from_bits(0x7FF8ABCDEF012345))

    # Multi-column mixed types: (I64, F64, VARCHAR, BOOL)
    # Explicit multiplicity cases:
    #   row A = (10, -0.0/+0.0, "foo", True):     c_L = 3, c_R = 2 -> INTERSECT ALL=2, EXCEPT ALL=1
    #   row B = (20, NaN, "bar", False):          c_L = 1, c_R = 4 -> INTERSECT ALL=1, EXCEPT ALL=0
    #   row C = (None, None, None, None):         c_L = 3, c_R = 2 -> INTERSECT ALL=2, EXCEPT ALL=1
    #   row D = (30, 1.5, "", True):              c_L = 2, c_R = 0 -> INTERSECT ALL=0, EXCEPT ALL=2
    #   row E = (40, -inf, "rhs_only", False):    c_L = 0, c_R = 3 -> INTERSECT ALL=0, EXCEPT ALL=0
    #   row F = (50, +inf, "caf\u00e9", True):    c_L = 2, c_R = 2 -> INTERSECT ALL=2, EXCEPT ALL=0
    lhs_rows = [
        (10, -0.0, "foo", True),
        (20, nan_a, "bar", False),
        (None, None, None, None),
        (30, 1.5, "", True),
        (10, +0.0, "foo", True),
        (50, float("inf"), "caf\u00e9", True),
        (None, None, None, None),
        (10, -0.0, "foo", True),
        (30, 1.5, "", True),
        (None, None, None, None),
        (50, float("inf"), "caf\u00e9", True),
    ]
    rhs_rows = [
        (20, nan_b, "bar", False),
        (10, +0.0, "foo", True),
        (40, float("-inf"), "rhs_only", False),
        (20, nan_c, "bar", False),
        (None, None, None, None),
        (50, float("inf"), "caf\u00e9", True),
        (20, nan_a, "bar", False),
        (40, float("-inf"), "rhs_only", False),
        (10, -0.0, "foo", True),
        (20, nan_b, "bar", False),
        (None, None, None, None),
        (40, float("-inf"), "rhs_only", False),
        (50, float("inf"), "caf\u00e9", True),
    ]

    con.execute("CREATE OR REPLACE TEMP TABLE s_lhs (a BIGINT, b DOUBLE, c VARCHAR, d BOOLEAN)")
    con.execute("CREATE OR REPLACE TEMP TABLE s_rhs (a BIGINT, b DOUBLE, c VARCHAR, d BOOLEAN)")
    con.executemany("INSERT INTO s_lhs VALUES (?, ?, ?, ?)", lhs_rows)
    con.executemany("INSERT INTO s_rhs VALUES (?, ?, ?, ?)", rhs_rows)

    def upload_side(pool: AllocPool, side_rows: list[tuple]):
        c0 = upload_fixed_col(
            pool,
            np.array([0 if r[0] is None else r[0] for r in side_rows], dtype=np.int64),
            TQEX_TCR_I64,
            np.array([r[0] is not None for r in side_rows], dtype=np.bool_),
        )
        c1 = upload_fixed_col(
            pool,
            np.array([0.0 if r[1] is None else r[1] for r in side_rows], dtype=np.float64),
            TQEX_TCR_F64,
            np.array([r[1] is not None for r in side_rows], dtype=np.bool_),
        )
        c2 = upload_varchar_col(pool, [r[2] for r in side_rows])
        c3 = upload_fixed_col(
            pool,
            np.array([0 if r[3] is None else (1 if r[3] else 0) for r in side_rows], dtype=np.uint8),
            TQEX_TCR_BOOL,
            np.array([r[3] is not None for r in side_rows], dtype=np.bool_),
        )
        return make_table([c0, c1, c2, c3], len(side_rows))

    with AllocPool(gpu) as pool:
        lhs_tbl, _kl = upload_side(pool, lhs_rows)
        rhs_tbl, _kr = upload_side(pool, rhs_rows)

        for kind, sql_op in (
            (TQEX_SETOP_UNION, "UNION"),
            (TQEX_SETOP_UNION_ALL, "UNION ALL"),
            (TQEX_SETOP_INTERSECT, "INTERSECT"),
            (TQEX_SETOP_INTERSECT_ALL, "INTERSECT ALL"),
            (TQEX_SETOP_EXCEPT, "EXCEPT"),
            (TQEX_SETOP_EXCEPT_ALL, "EXCEPT ALL"),
        ):
            got = _eval_setop_rows(gpu, pool, lhs_tbl, rhs_tbl, lhs_rows, rhs_rows, kind, 4)
            exp = con.execute(f"SELECT * FROM s_lhs {sql_op} SELECT * FROM s_rhs").fetchall()
            got_bag = _rows_to_canonical_counter(got)
            exp_bag = _rows_to_canonical_counter(exp)
            assert got_bag == exp_bag, f"{sql_op} mismatch:\n got={got_bag}\n exp={exp_bag}"

            # Explicit bag multiplicity sanity checks
            key_a = tuple(canonical_scalar_key(x) for x in (10, 0.0, "foo", True))
            key_b = tuple(canonical_scalar_key(x) for x in (20, float("nan"), "bar", False))
            key_c = tuple(canonical_scalar_key(x) for x in (None, None, None, None))
            if kind == TQEX_SETOP_INTERSECT_ALL:
                assert got_bag[key_a] == 2
                assert got_bag[key_b] == 1
                assert got_bag[key_c] == 2
            elif kind == TQEX_SETOP_EXCEPT_ALL:
                assert got_bag[key_a] == 1
                assert got_bag[key_b] == 0
                assert got_bag[key_c] == 1

        # Buffer-too-small size-probe contract (capacity=0 & capacity=req-1)
        spec_ia = TqexTcrSetOpSpec(setop_kind=TQEX_SETOP_INTERSECT_ALL, num_cols=4, collation_is_non_binary=0)
        res_probe = TqexTcrSetOpResult(out_row_count=0, capacity_rows=0, d_out_side=None, d_out_row_ids=None)
        rc_probe = gpu.fast.tqex_tcr_setop_eval_v1(
            ctypes.byref(lhs_tbl), ctypes.byref(rhs_tbl), ctypes.byref(spec_ia), ctypes.byref(res_probe), 0
        )
        assert rc_probe == TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL
        assert res_probe.out_row_count == 7  # 2 (A) + 1 (B) + 2 (C) + 2 (F) = 7

        # Partial capacity (6 < 7) also fails with BUFFER_TOO_SMALL and reports exact 7
        d_s = pool.alloc(6)
        d_i = pool.alloc(6 * 4)
        res_small = TqexTcrSetOpResult(
            out_row_count=0, capacity_rows=6, d_out_side=ctypes.c_void_p(d_s), d_out_row_ids=ctypes.c_void_p(d_i)
        )
        rc_small = gpu.fast.tqex_tcr_setop_eval_v1(
            ctypes.byref(lhs_tbl), ctypes.byref(rhs_tbl), ctypes.byref(spec_ia), ctypes.byref(res_small), 0
        )
        assert rc_small == TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL
        assert res_small.out_row_count == 7


def test_setops_fail_closed_and_empty_sides_and_i128(
    gpu: GpuRuntime, con: duckdb.DuckDBPyConnection
) -> None:
    with AllocPool(gpu) as pool:
        c_i64 = upload_fixed_col(pool, np.array([1, 2, 1], dtype=np.int64), TQEX_TCR_I64)
        c_f64 = upload_fixed_col(pool, np.array([1.0, 2.0, 1.0], dtype=np.float64), TQEX_TCR_F64)
        t1, _k1 = make_table([c_i64], 3)
        t2, _k2 = make_table([c_f64], 3)
        t_two, _k3 = make_table([c_i64, c_f64], 3)
        res = TqexTcrSetOpResult(out_row_count=0, capacity_rows=0, d_out_side=None, d_out_row_ids=None)

        # Non-binary collation fail-closed
        sp_nb = TqexTcrSetOpSpec(setop_kind=TQEX_SETOP_UNION, num_cols=1, collation_is_non_binary=1)
        assert (
            gpu.fast.tqex_tcr_setop_eval_v1(ctypes.byref(t1), ctypes.byref(t1), ctypes.byref(sp_nb), ctypes.byref(res), 0)
            == TQEX_TCR_RA_ERR_NON_BINARY_COLLATION
        )

        # Dtype mismatch fail-closed
        sp_ok = TqexTcrSetOpSpec(setop_kind=TQEX_SETOP_INTERSECT, num_cols=1, collation_is_non_binary=0)
        assert (
            gpu.fast.tqex_tcr_setop_eval_v1(ctypes.byref(t1), ctypes.byref(t2), ctypes.byref(sp_ok), ctypes.byref(res), 0)
            == TQEX_TCR_RA_ERR_UNSUPPORTED_OP
        )

        # Column count mismatch fail-closed
        assert (
            gpu.fast.tqex_tcr_setop_eval_v1(ctypes.byref(t1), ctypes.byref(t_two), ctypes.byref(sp_ok), ctypes.byref(res), 0)
            == TQEX_TCR_RA_ERR_UNSUPPORTED_OP
        )

        # Empty rhs with non-empty lhs across all 6 ops
        c_empty = upload_fixed_col(pool, np.empty(0, dtype=np.int64), TQEX_TCR_I64)
        t_empty, _ke = make_table([c_empty], 0)
        lhs_list = [(1,), (2,), (1,)]
        assert _rows_to_canonical_counter(_eval_setop_rows(gpu, pool, t1, t_empty, lhs_list, [], TQEX_SETOP_UNION, 1)) == _rows_to_canonical_counter([(1,), (2,)])
        assert _rows_to_canonical_counter(_eval_setop_rows(gpu, pool, t1, t_empty, lhs_list, [], TQEX_SETOP_UNION_ALL, 1)) == _rows_to_canonical_counter(lhs_list)
        assert _eval_setop_rows(gpu, pool, t1, t_empty, lhs_list, [], TQEX_SETOP_INTERSECT, 1) == []
        assert _eval_setop_rows(gpu, pool, t1, t_empty, lhs_list, [], TQEX_SETOP_INTERSECT_ALL, 1) == []
        assert _rows_to_canonical_counter(_eval_setop_rows(gpu, pool, t1, t_empty, lhs_list, [], TQEX_SETOP_EXCEPT, 1)) == _rows_to_canonical_counter([(1,), (2,)])
        assert _rows_to_canonical_counter(_eval_setop_rows(gpu, pool, t1, t_empty, lhs_list, [], TQEX_SETOP_EXCEPT_ALL, 1)) == _rows_to_canonical_counter(lhs_list)

        # I128 set op parity (values exceeding 64-bit signed range)
        huge_a = (1 << 90) + 7
        huge_b = -(1 << 95) - 3
        l_i128 = [huge_a, huge_b, huge_a]
        r_i128 = [huge_a, huge_a, 0]
        cl = upload_fixed_col(pool, pyints_to_i128_array(l_i128), TQEX_TCR_I128)
        cr = upload_fixed_col(pool, pyints_to_i128_array(r_i128), TQEX_TCR_I128)
        tl128, _kl128 = make_table([cl], len(l_i128))
        tr128, _kr128 = make_table([cr], len(r_i128))
        got_ia = _eval_setop_rows(gpu, pool, tl128, tr128, [(x,) for x in l_i128], [(x,) for x in r_i128], TQEX_SETOP_INTERSECT_ALL, 1)
        assert Counter(got_ia) == Counter([(huge_a,), (huge_a,)])
        got_ea = _eval_setop_rows(gpu, pool, tl128, tr128, [(x,) for x in l_i128], [(x,) for x in r_i128], TQEX_SETOP_EXCEPT_ALL, 1)
        assert Counter(got_ea) == Counter([(huge_b,)])

        # Scale test: 5,000 rows per side vs DuckDB 1.3.0
        rng = np.random.default_rng(4402)
        la = rng.integers(0, 600, size=5000, dtype=np.int64)
        lb = rng.integers(0, 5, size=5000, dtype=np.int32)
        ra = rng.integers(0, 600, size=5000, dtype=np.int64)
        rb = rng.integers(0, 5, size=5000, dtype=np.int32)
        con.execute("CREATE OR REPLACE TEMP TABLE s_big_l (a BIGINT, b INT)")
        con.execute("CREATE OR REPLACE TEMP TABLE s_big_r (a BIGINT, b INT)")
        l_tuples = [(int(x), int(y)) for x, y in zip(la, lb)]
        r_tuples = [(int(x), int(y)) for x, y in zip(ra, rb)]
        con.executemany("INSERT INTO s_big_l VALUES (?, ?)", l_tuples)
        con.executemany("INSERT INTO s_big_r VALUES (?, ?)", r_tuples)

        tl_big, _klb = make_table([upload_fixed_col(pool, la, TQEX_TCR_I64), upload_fixed_col(pool, lb, TQEX_TCR_I32)], 5000)
        tr_big, _krb = make_table([upload_fixed_col(pool, ra, TQEX_TCR_I64), upload_fixed_col(pool, rb, TQEX_TCR_I32)], 5000)
        for kind, sql_op in (
            (TQEX_SETOP_UNION, "UNION"),
            (TQEX_SETOP_INTERSECT_ALL, "INTERSECT ALL"),
            (TQEX_SETOP_EXCEPT_ALL, "EXCEPT ALL"),
        ):
            got_b = _eval_setop_rows(gpu, pool, tl_big, tr_big, l_tuples, r_tuples, kind, 2)
            exp_b = con.execute(f"SELECT * FROM s_big_l {sql_op} SELECT * FROM s_big_r").fetchall()
            assert Counter(got_b) == Counter(exp_b)


# ---------------------------------------------------------------------------
# 5. Composable Filter/Projection Stage (tqex_tcr_ra_filter_project_v1)
# ---------------------------------------------------------------------------


def test_ra_filter_project_with_vm_and_null_semantics(
    gpu: GpuRuntime, con: duckdb.DuckDBPyConnection
) -> None:
    c0_vals = np.array([5, 15, 25, 12, 30, 8, 20, 100], dtype=np.int64)
    c0_valid = np.array([True, True, False, True, True, True, True, True], dtype=np.bool_)
    c1_vals = np.array([10.0, 20.0, 5.0, 60.0, 40.0, 1.0, 0.0, 49.5], dtype=np.float64)
    c1_valid = np.array([True, True, True, True, True, True, False, True], dtype=np.bool_)
    n = len(c0_vals)

    con.execute("CREATE OR REPLACE TEMP TABLE fp_t (rid INT, a BIGINT, b DOUBLE)")
    con.executemany(
        "INSERT INTO fp_t VALUES (?, ?, ?)",
        [
            (i, int(c0_vals[i]) if c0_valid[i] else None, float(c1_vals[i]) if c1_valid[i] else None)
            for i in range(n)
        ],
    )

    # Program: (col0 > 10) AND (col1 < 50.0) -> BOOL in reg 6
    prog = TqexExprProgramDesc()
    prog.num_instructions = 7
    prog.output_reg = 6
    prog.output_dtype = TQEX_TCR_BOOL
    prog.num_inputs = 2
    prog.max_live_regs = 7
    prog.instructions[0] = TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=0, src0_reg=0, result_type=TQEX_TCR_I64)
    prog.instructions[1] = TqexExprInstr(opcode=TQEX_EOP_CONSTANT, dst_reg=1, result_type=TQEX_TCR_I64, imm_i64=10)
    prog.instructions[2] = TqexExprInstr(opcode=TQEX_EOP_GREATER_THAN, dst_reg=2, src0_reg=0, src1_reg=1, result_type=TQEX_TCR_BOOL)
    prog.instructions[3] = TqexExprInstr(opcode=TQEX_EOP_COLUMN, dst_reg=3, src0_reg=1, result_type=TQEX_TCR_F64)
    prog.instructions[4] = TqexExprInstr(
        opcode=TQEX_EOP_CONSTANT, dst_reg=4, result_type=TQEX_TCR_F64, imm_i64=float64_to_i64_bits(50.0)
    )
    prog.instructions[5] = TqexExprInstr(opcode=TQEX_EOP_LESS_THAN, dst_reg=5, src0_reg=3, src1_reg=4, result_type=TQEX_TCR_BOOL)
    prog.instructions[6] = TqexExprInstr(opcode=TQEX_EOP_AND, dst_reg=6, src0_reg=2, src1_reg=5, result_type=TQEX_TCR_BOOL)

    with AllocPool(gpu) as pool:
        cols = [
            upload_fixed_col(pool, c0_vals, TQEX_TCR_I64, c0_valid),
            upload_fixed_col(pool, c1_vals, TQEX_TCR_F64, c1_valid),
        ]
        tbl, _keep = make_table(cols, n)
        d_out_ids = pool.alloc(n * 4)
        proj = (ctypes.c_uint32 * 2)(0, 1)
        out_cnt = ctypes.c_uint64(0)

        # With filter predicate
        rc = gpu.fast.tqex_tcr_ra_filter_project_v1(
            ctypes.byref(tbl), ctypes.byref(prog), proj, 2, ctypes.c_void_p(d_out_ids), ctypes.byref(out_cnt), 0
        )
        assert rc == TQEX_TCR_RA_OK
        got_ids = gpu.download(d_out_ids, int(out_cnt.value), np.uint32).tolist()
        exp_ids = [r[0] for r in con.execute("SELECT rid FROM fp_t WHERE a > 10 AND b < 50.0 ORDER BY rid").fetchall()]
        assert got_ids == exp_ids == [1, 4, 7]

        # Without filter predicate (NULL -> all rows survive)
        rc_all = gpu.fast.tqex_tcr_ra_filter_project_v1(
            ctypes.byref(tbl), None, proj, 2, ctypes.c_void_p(d_out_ids), ctypes.byref(out_cnt), 0
        )
        assert rc_all == TQEX_TCR_RA_OK
        assert int(out_cnt.value) == n
        assert gpu.download(d_out_ids, n, np.uint32).tolist() == list(range(n))

        # Fail-closed non-binary collation
        prog.collation_is_non_binary = 1
        rc_nb = gpu.fast.tqex_tcr_ra_filter_project_v1(
            ctypes.byref(tbl), ctypes.byref(prog), proj, 2, ctypes.c_void_p(d_out_ids), ctypes.byref(out_cnt), 0
        )
        assert rc_nb == TQEX_TCR_RA_ERR_NON_BINARY_COLLATION

        # Fail-closed non-BOOL predicate output dtype
        prog.collation_is_non_binary = 0
        prog.output_dtype = TQEX_TCR_I64
        rc_dt = gpu.fast.tqex_tcr_ra_filter_project_v1(
            ctypes.byref(tbl), ctypes.byref(prog), proj, 2, ctypes.c_void_p(d_out_ids), ctypes.byref(out_cnt), 0
        )
        assert rc_dt == TQEX_TCR_RA_ERR_UNSUPPORTED_OP

        # Empty input table -> out_count = 0, OK
        t_empty, _ke = make_table([upload_fixed_col(pool, np.empty(0, dtype=np.int64), TQEX_TCR_I64)], 0)
        out_cnt_e = ctypes.c_uint64(99)
        assert (
            gpu.fast.tqex_tcr_ra_filter_project_v1(
                ctypes.byref(t_empty), None, None, 0, None, ctypes.byref(out_cnt_e), 0
            )
            == TQEX_TCR_RA_OK
        )
        assert out_cnt_e.value == 0


def test_window_i128_minmax_and_lag_lead_zero_neg_offsets(
    gpu: GpuRuntime, con: duckdb.DuckDBPyConnection
) -> None:
    p = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    o = np.array([10, 20, 20, 5, 10], dtype=np.int64)
    v_ints = [-(1 << 80), (1 << 85), 42, (1 << 90), -(1 << 90)]
    v_valid = np.array([True, True, False, True, True], dtype=np.bool_)
    f32_vals = np.array([1.25, -2.5, 0.0, 3.5, 4.0], dtype=np.float32)

    with AllocPool(gpu) as pool:
        cols = [
            upload_fixed_col(pool, p, TQEX_TCR_I64),
            upload_fixed_col(pool, o, TQEX_TCR_I64),
            upload_fixed_col(pool, pyints_to_i128_array(v_ints), TQEX_TCR_I128, v_valid),
            upload_fixed_col(pool, f32_vals, TQEX_TCR_F32),
        ]
        tbl, _keep = make_table(cols, len(p))

        # I128 MIN / MAX across ROWS vs RANGE vs FULL_PARTITION
        con.execute("CREATE OR REPLACE TEMP TABLE w128 (rid INT, p BIGINT, o BIGINT, v HUGEINT)")
        con.executemany(
            "INSERT INTO w128 VALUES (?, ?, ?, ?)",
            [(i, int(p[i]), int(o[i]), v_ints[i] if v_valid[i] else None) for i in range(len(p))],
        )
        for fn_enum, sql_fn in ((TQEX_WIN_MIN, "MIN"), (TQEX_WIN_MAX, "MAX")):
            for fk, sql_frame in (
                (TQEX_WIN_FRAME_FULL_PARTITION, "ORDER BY o ASC, rid ASC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING"),
                (TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT, "ORDER BY o ASC, rid ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"),
                (TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT, "ORDER BY o ASC RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"),
            ):
                spec = make_window_spec(fn_enum, frame_kind=fk, part_cols=[0], order_cols=[1], value_col_idx=2)
                vals, valid, _ = run_window(gpu, pool, tbl, spec, TQEX_TCR_I128)
                exp = [
                    r[0]
                    for r in con.execute(
                        f"SELECT {sql_fn}(v) OVER (PARTITION BY p {sql_frame}) FROM w128 ORDER BY rid"
                    ).fetchall()
                ]
                assert_nullable_list_equal(vals, valid, exp, is_i128=True)

        # LAG offset=0 (identity) and LAG offset=-1 (same as LEAD 1) on F32 with default
        spec_lag0 = make_window_spec(
            TQEX_WIN_LAG, part_cols=[0], order_cols=[1], value_col_idx=3, lag_lead_offset=0
        )
        v0, m0, _ = run_window(gpu, pool, tbl, spec_lag0, TQEX_TCR_F32)
        assert_nullable_list_equal(v0, m0, f32_vals.tolist(), is_float=True, rtol=1e-6, atol=1e-6)

        spec_lag_neg1 = make_window_spec(
            TQEX_WIN_LAG,
            part_cols=[0],
            order_cols=[1],
            value_col_idx=3,
            lag_lead_offset=-1,
            has_default_value=1,
            default_i64_or_bits=float32_to_i64_bits(-7.5),
        )
        vn, mn, _ = run_window(gpu, pool, tbl, spec_lag_neg1, TQEX_TCR_F32)
        assert_nullable_list_equal(vn, mn, [-2.5, 0.0, -7.5, 4.0, -7.5], is_float=True, rtol=1e-6, atol=1e-6)


def test_setops_all_13_dtypes_wide_13col_table(gpu: GpuRuntime) -> None:
    # Verifies multi-column SetOps across all 13 TqexTcrDType variants simultaneously (<= 16 cols).
    f32_nan1 = np.frombuffer(struct.pack("<I", 0x7FC00000), dtype=np.float32)[0]
    f32_nan2 = np.frombuffer(struct.pack("<I", 0xFFC00123), dtype=np.float32)[0]
    f64_nan1 = float64_from_bits(0x7FF8000000000000)
    f64_nan2 = float64_from_bits(0xFFF8000000000007)

    with AllocPool(gpu) as pool:
        def build_wide(nan32, nan64, neg_zero: bool, extra_row: bool):
            z32 = np.float32(-0.0) if neg_zero else np.float32(+0.0)
            z64 = np.float64(-0.0) if neg_zero else np.float64(+0.0)
            n = 3 if extra_row else 2
            cols = [
                upload_fixed_col(pool, np.array([-5, 10, 99][:n], dtype=np.int8), TQEX_TCR_I8),
                upload_fixed_col(pool, np.array([-500, 1000, 999][:n], dtype=np.int16), TQEX_TCR_I16),
                upload_fixed_col(pool, np.array([-50000, 100000, 9][:n], dtype=np.int32), TQEX_TCR_I32),
                upload_fixed_col(pool, np.array([-5, 10, 9][:n], dtype=np.int64), TQEX_TCR_I64),
                upload_fixed_col(pool, np.array([1, 2, 3][:n], dtype=np.uint8), TQEX_TCR_U8),
                upload_fixed_col(pool, np.array([10, 20, 30][:n], dtype=np.uint16), TQEX_TCR_U16),
                upload_fixed_col(pool, np.array([100, 200, 300][:n], dtype=np.uint32), TQEX_TCR_U32),
                upload_fixed_col(pool, np.array([1000, 2000, 3000][:n], dtype=np.uint64), TQEX_TCR_U64),
                upload_fixed_col(pool, np.array([nan32, z32, np.float32(1.0)][:n], dtype=np.float32), TQEX_TCR_F32),
                upload_fixed_col(pool, np.array([nan64, z64, np.float64(1.0)][:n], dtype=np.float64), TQEX_TCR_F64),
                upload_fixed_col(pool, np.array([1, 0, 1][:n], dtype=np.uint8), TQEX_TCR_BOOL),
                upload_varchar_col(pool, ["ok", None, "extra"][:n]),
                upload_fixed_col(pool, pyints_to_i128_array([(1 << 80), -(1 << 80), 7][:n]), TQEX_TCR_I128),
            ]
            return make_table(cols, n)

        tl, _kl = build_wide(f32_nan1, f64_nan1, neg_zero=True, extra_row=True)
        tr, _kr = build_wide(f32_nan2, f64_nan2, neg_zero=False, extra_row=False)

        # Row 0 (distinct NaN payloads) and Row 1 (-0.0 vs +0.0 & NULL VARCHAR) must match!
        # Row 2 exists only on lhs.
        l_tags = [("row0",), ("row1",), ("row2_lhs_only",)]
        r_tags = [("row0",), ("row1",)]
        assert Counter(_eval_setop_rows(gpu, pool, tl, tr, l_tags, r_tags, TQEX_SETOP_INTERSECT, 13)) == Counter(
            [("row0",), ("row1",)]
        )
        assert Counter(_eval_setop_rows(gpu, pool, tl, tr, l_tags, r_tags, TQEX_SETOP_EXCEPT, 13)) == Counter(
            [("row2_lhs_only",)]
        )
        assert Counter(_eval_setop_rows(gpu, pool, tl, tr, l_tags, r_tags, TQEX_SETOP_UNION, 13)) == Counter(
            [("row0",), ("row1",), ("row2_lhs_only",)]
        )
