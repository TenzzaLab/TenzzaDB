# SPDX-License-Identifier: Apache-2.0
"""Direct ctypes verification suite for native TCR primitives 6-10 in libtqex_rocm_fast.so.

Strictly zero LibTorch / PyTorch imports; allocates device buffers via the exact
GPU runtime (libcudart / libamdhip64) dynamically linked by libtqex_rocm_fast.so.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# Status codes (TqexTcrStatus)
TQEX_TCR_OK = 0
TQEX_TCR_ERR_INVALID_ARG = -1
TQEX_TCR_ERR_UNSUPPORTED_DTYPE = -2
TQEX_TCR_ERR_DEVICE_ALLOC = -3
TQEX_TCR_ERR_KERNEL_LAUNCH = -4
TQEX_TCR_ERR_OVERFLOW = -5
TQEX_TCR_ERR_EMPTY_OR_BOUNDS = -6

# DTypes (TqexTcrDType)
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

# Storage kinds (TqexTcrStorageKind)
TQEX_TCR_STORAGE_FLAT = 0
TQEX_TCR_STORAGE_FIXED_COMP_REF = 1

# Agg kinds (TqexTcrAggKind)
TQEX_TCR_AGG_COUNT = 0
TQEX_TCR_AGG_SUM = 1
TQEX_TCR_AGG_MIN = 2
TQEX_TCR_AGG_MAX = 3
TQEX_TCR_AGG_SUM_I128 = 4

# Binary search modes (TqexTcrBinarySearchMode)
TQEX_TCR_BSEARCH_LOWER_BOUND = 0
TQEX_TCR_BSEARCH_UPPER_BOUND = 1
TQEX_TCR_BSEARCH_BUCKETIZE_RIGHT = 2

# Elementwise ops (TqexTcrElementwiseOp)
TQEX_TCR_EW_WHERE = 0
TQEX_TCR_EW_ARANGE = 1
TQEX_TCR_EW_CAT = 2
TQEX_TCR_EW_FILL = 3
TQEX_TCR_EW_VALIDITY_AND = 4
TQEX_TCR_EW_VALIDITY_OR = 5
TQEX_TCR_EW_VALIDITY_NOT = 6

NP_DTYPE_BY_TCR = {
    TQEX_TCR_I8: np.int8,
    TQEX_TCR_I16: np.int16,
    TQEX_TCR_I32: np.int32,
    TQEX_TCR_I64: np.int64,
    TQEX_TCR_U8: np.uint8,
    TQEX_TCR_U16: np.uint16,
    TQEX_TCR_U32: np.uint32,
    TQEX_TCR_U64: np.uint64,
    TQEX_TCR_F32: np.float32,
    TQEX_TCR_F64: np.float64,
    TQEX_TCR_BOOL: np.uint8,
}

I128_NP_DTYPE = np.dtype([("lo", "<u8"), ("hi", "<i8")])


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


class TqexTcrI128(ctypes.Structure):
    _fields_ = [
        ("lo", ctypes.c_uint64),
        ("hi", ctypes.c_int64),
    ]


assert ctypes.sizeof(TqexTcrColumnView) == 88
assert ctypes.sizeof(TqexTcrI128) == 16


class GpuRuntime:
    """Thin ctypes wrapper around libcudart or libamdhip64 without PyTorch."""

    MEMCPY_H2D = 1
    MEMCPY_D2H = 2

    def __init__(self, fast_lib_path: Path) -> None:
        if not fast_lib_path.is_file():
            pytest.skip(f"libtqex_rocm_fast.so not built at {fast_lib_path}")
        self.fast = ctypes.CDLL(str(fast_lib_path), mode=ctypes.RTLD_LOCAL)
        self._bind_tcr_symbols()
        self.rt, self._prefix = self._load_matching_gpu_runtime()
        self._bind_runtime_symbols()

    def _bind_tcr_symbols(self) -> None:
        p_col = ctypes.POINTER(TqexTcrColumnView)
        self.fast.tqex_tcr_rle_unique_v1.argtypes = [
            p_col,
            p_col,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_rle_unique_v1.restype = ctypes.c_int32

        self.fast.tqex_tcr_binary_search_v1.argtypes = [
            p_col,
            p_col,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_binary_search_v1.restype = ctypes.c_int32

        self.fast.tqex_tcr_repeat_interleave_v1.argtypes = [
            p_col,
            ctypes.c_void_p,
            ctypes.c_uint64,
            p_col,
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_repeat_interleave_v1.restype = ctypes.c_int32

        self.fast.tqex_tcr_reduce_by_key_v1.argtypes = [
            p_col,
            p_col,
            ctypes.c_int32,
            p_col,
            p_col,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_reduce_by_key_v1.restype = ctypes.c_int32

        self.fast.tqex_tcr_histogram_scatter_v1.argtypes = [
            ctypes.c_void_p,
            p_col,
            ctypes.c_uint64,
            ctypes.c_uint32,
            p_col,
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_histogram_scatter_v1.restype = ctypes.c_int32

        self.fast.tqex_tcr_elementwise_where_v1.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p,
            p_col,
            p_col,
            ctypes.c_int64,
            ctypes.c_int64,
            p_col,
            ctypes.c_int32,
        ]
        self.fast.tqex_tcr_elementwise_where_v1.restype = ctypes.c_int32

    @staticmethod
    def _load_matching_gpu_runtime() -> tuple[ctypes.CDLL, str]:
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
        for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
            for line in maps_text.splitlines():
                parts = line.split()
                if len(parts) >= 6 and needle in parts[-1]:
                    return ctypes.CDLL(parts[-1], mode=ctypes.RTLD_LOCAL), prefix
        for fallback, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
            try:
                return ctypes.CDLL(fallback, mode=ctypes.RTLD_LOCAL), prefix
            except OSError:
                continue
        raise RuntimeError("Could not locate libcudart.so or libamdhip64.so")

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
        assert rc == 0, f"{self._prefix}Malloc({nbytes}) failed with code {rc}"
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            rc = self._free(ctypes.c_void_p(ptr))
            assert rc == 0, f"{self._prefix}Free failed with code {rc}"

    def memset(self, ptr: int, byte_val: int, nbytes: int) -> None:
        if nbytes > 0:
            rc = self._memset(ctypes.c_void_p(ptr), int(byte_val), int(nbytes))
            assert rc == 0, f"{self._prefix}Memset failed with code {rc}"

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
            assert rc == 0, f"{self._prefix}Memcpy H2D failed with code {rc}"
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
            assert rc == 0, f"{self._prefix}Memcpy D2H failed with code {rc}"
        return out


class AllocPool:
    """Tracks device allocations within one test for leak-free cleanup."""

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


def pack_validity(valid_bools: np.ndarray) -> np.ndarray:
    """Pack boolean validity array (True=valid, False=NULL) into LSB-first uint64 words."""
    b = np.asarray(valid_bools, dtype=np.bool_)
    n = b.size
    nwords = (n + 63) // 64
    if nwords == 0:
        return np.empty(0, dtype=np.uint64)
    padded = np.zeros(nwords * 64, dtype=np.uint8)
    padded[:n] = b.astype(np.uint8)
    packed_bytes = np.packbits(padded, bitorder="little")
    return packed_bytes.view(np.uint64).copy()


def unpack_validity(words: np.ndarray, n: int) -> np.ndarray:
    """Unpack LSB-first uint64 validity words into boolean array of length n."""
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
        last_word = int(words[-1])
        assert (last_word & ~tail_mask) == 0, f"dirty tail bits: 0x{last_word:016x} for n={n}"


def make_col_view(
    data_ptr: int,
    row_count: int,
    dtype: int,
    valid_ptr: int = 0,
    has_nulls: int = 0,
    storage_kind: int = TQEX_TCR_STORAGE_FLAT,
) -> TqexTcrColumnView:
    return TqexTcrColumnView(
        data=ctypes.c_void_p(data_ptr),
        offsets=None,
        lengths=None,
        valid_bits=ctypes.c_void_p(valid_ptr) if valid_ptr else None,
        row_count=row_count,
        byte_count=0,
        dtype=dtype,
        storage_kind=storage_kind,
        has_nulls=has_nulls,
    )


def i128_array_to_pyints(arr: np.ndarray) -> list[int]:
    return [(int(row["hi"]) << 64) + int(row["lo"]) for row in arr]


def float32_from_bits(bits: int) -> np.float32:
    return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]


def float64_from_bits(bits: int) -> np.float64:
    return np.frombuffer(struct.pack("<Q", bits), dtype=np.float64)[0]


def duckdb_float_order_key(x: float) -> tuple[int, float]:
    if math.isnan(x):
        return (1, 0.0)
    return (0, 0.0 if x == 0.0 else x)


@pytest.fixture(scope="module")
def gpu() -> GpuRuntime:
    return GpuRuntime(FAST_GPU_LIB)


# ---------------------------------------------------------------------------
# 0. Zero-LibTorch Process Isolation Audit
# ---------------------------------------------------------------------------


def test_zero_libtorch_isolation(gpu: GpuRuntime) -> None:
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "assert hasattr(lib, 'tqex_tcr_rle_unique_v1'); "
        "assert hasattr(lib, 'tqex_tcr_reduce_by_key_v1'); "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtqex_libtorch.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtqex_rocm_fast.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 6. tqex_tcr_rle_unique_v1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tcr_dt",
    [TQEX_TCR_I32, TQEX_TCR_U32, TQEX_TCR_I64, TQEX_TCR_U64, TQEX_TCR_F32, TQEX_TCR_F64],
)
def test_rle_unique_empty_and_single(gpu: GpuRuntime, tcr_dt: int) -> None:
    np_dt = NP_DTYPE_BY_TCR[tcr_dt]
    with AllocPool(gpu) as pool:
        # Empty input
        k_in = make_col_view(0, 0, tcr_dt)
        k_out = make_col_view(0, 0, tcr_dt)
        n_runs = ctypes.c_uint64(999)
        rc = gpu.fast.tqex_tcr_rle_unique_v1(
            ctypes.byref(k_in), ctypes.byref(k_out), None, ctypes.byref(n_runs), 0
        )
        assert rc == TQEX_TCR_OK
        assert n_runs.value == 0
        assert k_out.row_count == 0
        assert k_out.has_nulls == 0

        # Single element
        vals = np.array([42], dtype=np_dt)
        d_in = pool.upload(vals)
        d_out = pool.alloc(vals.nbytes)
        d_len = pool.alloc(4)
        d_vout = pool.alloc(8, fill_byte=0xFF)
        k_in = make_col_view(d_in, 1, tcr_dt)
        k_out = make_col_view(d_out, 1, tcr_dt, valid_ptr=d_vout)
        rc = gpu.fast.tqex_tcr_rle_unique_v1(
            ctypes.byref(k_in), ctypes.byref(k_out), ctypes.c_void_p(d_len), ctypes.byref(n_runs), 0
        )
        assert rc == TQEX_TCR_OK
        assert n_runs.value == 1
        assert k_out.row_count == 1
        assert k_out.has_nulls == 0
        np.testing.assert_array_equal(gpu.download(d_out, 1, np_dt), vals)
        np.testing.assert_array_equal(gpu.download(d_len, 1, np.uint32), np.array([1], np.uint32))
        vwords = gpu.download(d_vout, 1, np.uint64)
        assert_tail_bits_zero(vwords, 1)
        assert int(vwords[0]) == 1


def test_rle_unique_float_canonical_nan_and_neg_zero(gpu: GpuRuntime) -> None:
    # Distinct NaN bit patterns (+qNaN, -qNaN, custom payload NaN) and -0.0 / +0.0
    f32_vals = np.array(
        [
            -np.inf,
            -np.inf,
            -2.5,
            -0.0,
            +0.0,
            -0.0,
            1.25,
            np.inf,
            float32_from_bits(0x7FC00000),
            float32_from_bits(0xFFC00001),
            float32_from_bits(0x7FC01234),
        ],
        dtype=np.float32,
    )
    f64_vals = np.array(
        [
            -np.inf,
            -0.0,
            +0.0,
            3.5,
            3.5,
            np.inf,
            float64_from_bits(0x7FF8000000000000),
            float64_from_bits(0xFFF8000000000001),
            float64_from_bits(0x7FF8123456789ABC),
        ],
        dtype=np.float64,
    )
    for tcr_dt, vals, exp_lens in (
        (TQEX_TCR_F32, f32_vals, [2, 1, 3, 1, 1, 3]),
        (TQEX_TCR_F64, f64_vals, [1, 2, 2, 1, 3]),
    ):
        np_dt = NP_DTYPE_BY_TCR[tcr_dt]
        with AllocPool(gpu) as pool:
            d_in = pool.upload(vals)
            d_out = pool.alloc(vals.nbytes)
            d_len = pool.alloc(len(vals) * 4)
            k_in = make_col_view(d_in, len(vals), tcr_dt)
            k_out = make_col_view(d_out, len(vals), tcr_dt)
            n_runs = ctypes.c_uint64(0)
            rc = gpu.fast.tqex_tcr_rle_unique_v1(
                ctypes.byref(k_in), ctypes.byref(k_out), ctypes.c_void_p(d_len), ctypes.byref(n_runs), 0
            )
            assert rc == TQEX_TCR_OK
            assert n_runs.value == len(exp_lens)
            out_keys = gpu.download(d_out, n_runs.value, np_dt)
            out_lens = gpu.download(d_len, n_runs.value, np.uint32)
            np.testing.assert_array_equal(out_lens, np.array(exp_lens, dtype=np.uint32))
            assert math.isnan(float(out_keys[-1]))
            # Verify -0.0/+0.0 run canonicalized to +0.0 (positive sign bit)
            zero_idx = 2 if tcr_dt == TQEX_TCR_F32 else 1
            assert float(out_keys[zero_idx]) == 0.0
            assert not math.copysign(1.0, float(out_keys[zero_idx])) < 0.0


def test_rle_unique_nullable_keys_and_large_100k(gpu: GpuRuntime) -> None:
    # Small nullable keys with garbage data inside NULL slots
    keys = np.array([999, -777, 12345, 0, 0, 10, 10, 10, -1], dtype=np.int64)
    valid = np.array([False, False, False, True, True, True, True, True, False], dtype=np.bool_)
    with AllocPool(gpu) as pool:
        d_in = pool.upload(keys)
        d_vin = pool.upload(pack_validity(valid))
        d_out = pool.alloc(keys.nbytes)
        d_vout = pool.alloc(8, fill_byte=0xFF)
        d_len = pool.alloc(len(keys) * 4)
        k_in = make_col_view(d_in, len(keys), TQEX_TCR_I64, valid_ptr=d_vin, has_nulls=1)
        k_out = make_col_view(d_out, len(keys), TQEX_TCR_I64, valid_ptr=d_vout)
        n_runs = ctypes.c_uint64(0)
        rc = gpu.fast.tqex_tcr_rle_unique_v1(
            ctypes.byref(k_in), ctypes.byref(k_out), ctypes.c_void_p(d_len), ctypes.byref(n_runs), 0
        )
        assert rc == TQEX_TCR_OK
        assert n_runs.value == 4
        assert k_out.has_nulls == 1
        out_k = gpu.download(d_out, 4, np.int64)
        out_l = gpu.download(d_len, 4, np.uint32)
        vwords = gpu.download(d_vout, 1, np.uint64)
        assert_tail_bits_zero(vwords, 4)
        out_v = unpack_validity(vwords, 4)
        np.testing.assert_array_equal(out_v, np.array([False, True, True, False]))
        np.testing.assert_array_equal(out_l, np.array([3, 2, 3, 1], dtype=np.uint32))
        assert out_k[1] == 0 and out_k[2] == 10

    # Large 131,072-row sorted I64 test with NULL prefix + valid runs
    rng = np.random.default_rng(2026)
    n_groups = 2500
    run_lens = rng.integers(1, 105, size=n_groups, dtype=np.uint32)
    run_vals = np.arange(-1250, -1250 + n_groups, dtype=np.int64) * 3
    expanded_vals = np.repeat(run_vals, run_lens)
    null_prefix = 517
    full_vals = np.concatenate([rng.integers(-999, 999, size=null_prefix, dtype=np.int64), expanded_vals])
    full_valid = np.concatenate([np.zeros(null_prefix, dtype=np.bool_), np.ones(len(expanded_vals), dtype=np.bool_)])
    n = len(full_vals)
    assert n > 100_000
    with AllocPool(gpu) as pool:
        d_in = pool.upload(full_vals)
        d_vin = pool.upload(pack_validity(full_valid))
        d_out = pool.alloc(full_vals.nbytes)
        nwords = (n + 63) // 64
        d_vout = pool.alloc(nwords * 8, fill_byte=0xFF)
        d_len = pool.alloc(n * 4)
        k_in = make_col_view(d_in, n, TQEX_TCR_I64, valid_ptr=d_vin, has_nulls=1)
        k_out = make_col_view(d_out, n, TQEX_TCR_I64, valid_ptr=d_vout)
        n_runs = ctypes.c_uint64(0)
        rc = gpu.fast.tqex_tcr_rle_unique_v1(
            ctypes.byref(k_in), ctypes.byref(k_out), ctypes.c_void_p(d_len), ctypes.byref(n_runs), 0
        )
        assert rc == TQEX_TCR_OK
        assert n_runs.value == n_groups + 1
        assert k_out.has_nulls == 1
        out_k = gpu.download(d_out, n_runs.value, np.int64)
        out_l = gpu.download(d_len, n_runs.value, np.uint32)
        out_words = gpu.download(d_vout, (n_runs.value + 63) // 64, np.uint64)
        assert_tail_bits_zero(out_words, n_runs.value)
        out_v = unpack_validity(out_words, n_runs.value)
        assert not out_v[0]
        assert np.all(out_v[1:])
        assert out_l[0] == null_prefix
        np.testing.assert_array_equal(out_k[1:], run_vals)
        np.testing.assert_array_equal(out_l[1:], run_lens)


# ---------------------------------------------------------------------------
# 7a. tqex_tcr_binary_search_v1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tcr_dt",
    [TQEX_TCR_I32, TQEX_TCR_U32, TQEX_TCR_I64, TQEX_TCR_U64],
)
def test_binary_search_integers_and_100k(gpu: GpuRuntime, tcr_dt: int) -> None:
    np_dt = NP_DTYPE_BY_TCR[tcr_dt]
    rng = np.random.default_rng(700 + tcr_dt)
    low = 0 if tcr_dt in (TQEX_TCR_U32, TQEX_TCR_U64) else -50_000
    hay = np.sort(rng.integers(low, 50_000, size=105_000, dtype=np_dt))
    needles = rng.integers(low, 50_000, size=120_000, dtype=np_dt)
    if tcr_dt in (TQEX_TCR_I32, TQEX_TCR_I64):
        needles[0] = np.iinfo(np_dt).min
        needles[1] = np.iinfo(np_dt).max
    else:
        needles[0] = 0
        needles[1] = np.iinfo(np_dt).max

    with AllocPool(gpu) as pool:
        d_hay = pool.upload(hay)
        d_ned = pool.upload(needles)
        d_out = pool.alloc(len(needles) * 4)
        v_hay = make_col_view(d_hay, len(hay), tcr_dt)
        v_ned = make_col_view(d_ned, len(needles), tcr_dt)
        for mode, side in (
            (TQEX_TCR_BSEARCH_LOWER_BOUND, "left"),
            (TQEX_TCR_BSEARCH_UPPER_BOUND, "right"),
            (TQEX_TCR_BSEARCH_BUCKETIZE_RIGHT, "right"),
        ):
            rc = gpu.fast.tqex_tcr_binary_search_v1(
                ctypes.byref(v_hay), ctypes.byref(v_ned), mode, ctypes.c_void_p(d_out), 0
            )
            assert rc == TQEX_TCR_OK
            got = gpu.download(d_out, len(needles), np.uint32)
            exp = np.searchsorted(hay, needles, side=side).astype(np.uint32)
            np.testing.assert_array_equal(got, exp)

        # Empty haystack -> all zeros
        v_empty = make_col_view(0, 0, tcr_dt)
        rc = gpu.fast.tqex_tcr_binary_search_v1(
            ctypes.byref(v_empty), ctypes.byref(v_ned), TQEX_TCR_BSEARCH_LOWER_BOUND, ctypes.c_void_p(d_out), 0
        )
        assert rc == TQEX_TCR_OK
        np.testing.assert_array_equal(gpu.download(d_out, len(needles), np.uint32), np.zeros(len(needles), np.uint32))

        # Empty needles -> OK no-op
        rc = gpu.fast.tqex_tcr_binary_search_v1(
            ctypes.byref(v_hay), ctypes.byref(v_empty), TQEX_TCR_BSEARCH_UPPER_BOUND, None, 0
        )
        assert rc == TQEX_TCR_OK


@pytest.mark.parametrize("tcr_dt", [TQEX_TCR_F32, TQEX_TCR_F64])
def test_binary_search_float_duckdb_total_order(gpu: GpuRuntime, tcr_dt: int) -> None:
    np_dt = NP_DTYPE_BY_TCR[tcr_dt]
    nan_a = float32_from_bits(0x7FC00000) if tcr_dt == TQEX_TCR_F32 else float64_from_bits(0x7FF8000000000000)
    nan_b = float32_from_bits(0xFFC00042) if tcr_dt == TQEX_TCR_F32 else float64_from_bits(0xFFF8000000000042)
    hay = np.array([-np.inf, -5.0, -0.0, +0.0, 2.5, np.inf, np.inf, nan_a, nan_b], dtype=np_dt)
    needles = np.array([-np.inf, -10.0, -0.0, +0.0, 2.5, 3.0, np.inf, nan_a, nan_b], dtype=np_dt)

    hay_keys = [duckdb_float_order_key(float(x)) for x in hay]
    exp_lo = []
    exp_hi = []
    for x in needles:
        k = duckdb_float_order_key(float(x))
        exp_lo.append(sum(1 for hk in hay_keys if hk < k))
        exp_hi.append(sum(1 for hk in hay_keys if hk <= k))

    with AllocPool(gpu) as pool:
        d_hay = pool.upload(hay)
        d_ned = pool.upload(needles)
        d_out = pool.alloc(len(needles) * 4)
        v_hay = make_col_view(d_hay, len(hay), tcr_dt)
        v_ned = make_col_view(d_ned, len(needles), tcr_dt)
        for mode, exp in (
            (TQEX_TCR_BSEARCH_LOWER_BOUND, exp_lo),
            (TQEX_TCR_BSEARCH_UPPER_BOUND, exp_hi),
            (TQEX_TCR_BSEARCH_BUCKETIZE_RIGHT, exp_hi),
        ):
            rc = gpu.fast.tqex_tcr_binary_search_v1(
                ctypes.byref(v_hay), ctypes.byref(v_ned), mode, ctypes.c_void_p(d_out), 0
            )
            assert rc == TQEX_TCR_OK
            got = gpu.download(d_out, len(needles), np.uint32)
            np.testing.assert_array_equal(got, np.array(exp, dtype=np.uint32))


# ---------------------------------------------------------------------------
# 7b. tqex_tcr_repeat_interleave_v1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tcr_dt",
    [TQEX_TCR_I32, TQEX_TCR_U32, TQEX_TCR_I64, TQEX_TCR_U64, TQEX_TCR_F32, TQEX_TCR_F64, TQEX_TCR_BOOL],
)
def test_repeat_interleave_all_dtypes_and_nulls(gpu: GpuRuntime, tcr_dt: int) -> None:
    np_dt = NP_DTYPE_BY_TCR[tcr_dt]
    if tcr_dt == TQEX_TCR_BOOL:
        src = np.array([0, 1, 0, 1, 1, 0, 1], dtype=np.uint8)
    else:
        src = np.array([10, 20, 30, 40, 50, 60, 70], dtype=np_dt)
    # Includes leading zero, middle zeros, and trailing zero
    reps = np.array([0, 3, 0, 1, 0, 4, 0], dtype=np.uint32)
    src_valid = np.array([False, True, False, False, True, True, False], dtype=np.bool_)
    total_out = int(reps.sum())
    exp_vals = np.repeat(src, reps)
    exp_valid = np.repeat(src_valid, reps)

    with AllocPool(gpu) as pool:
        d_src = pool.upload(src)
        d_vsrc = pool.upload(pack_validity(src_valid))
        d_reps = pool.upload(reps)
        d_dst = pool.alloc(exp_vals.nbytes)
        d_vdst = pool.alloc(8, fill_byte=0xFF)
        v_src = make_col_view(d_src, len(src), tcr_dt, valid_ptr=d_vsrc, has_nulls=1)
        v_dst = make_col_view(d_dst, total_out, tcr_dt, valid_ptr=d_vdst)

        rc = gpu.fast.tqex_tcr_repeat_interleave_v1(
            ctypes.byref(v_src), ctypes.c_void_p(d_reps), total_out, ctypes.byref(v_dst), 0
        )
        assert rc == TQEX_TCR_OK
        assert v_dst.row_count == total_out
        assert v_dst.has_nulls == 1
        np.testing.assert_array_equal(gpu.download(d_dst, total_out, np_dt), exp_vals)
        vwords = gpu.download(d_vdst, 1, np.uint64)
        assert_tail_bits_zero(vwords, total_out)
        np.testing.assert_array_equal(unpack_validity(vwords, total_out), exp_valid)

        # Out-of-bounds total_out_rows > sum(repeats) -> error
        rc_oob = gpu.fast.tqex_tcr_repeat_interleave_v1(
            ctypes.byref(v_src), ctypes.c_void_p(d_reps), total_out + 1, ctypes.byref(v_dst), 0
        )
        assert rc_oob == TQEX_TCR_ERR_EMPTY_OR_BOUNDS

        # Zero output rows -> OK
        rc_zero = gpu.fast.tqex_tcr_repeat_interleave_v1(
            ctypes.byref(v_src), ctypes.c_void_p(d_reps), 0, ctypes.byref(v_dst), 0
        )
        assert rc_zero == TQEX_TCR_OK
        assert v_dst.row_count == 0
        assert v_dst.has_nulls == 0


def test_repeat_interleave_large_100k(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(2027)
    src_n = 35_000
    src = rng.integers(-10_000_000, 10_000_000, size=src_n, dtype=np.int64)
    src_valid = rng.random(src_n) > 0.15
    reps = rng.integers(0, 8, size=src_n, dtype=np.uint32)
    total_out = int(reps.sum())
    assert total_out > 100_000

    with AllocPool(gpu) as pool:
        d_src = pool.upload(src)
        d_vsrc = pool.upload(pack_validity(src_valid))
        d_reps = pool.upload(reps)
        d_dst = pool.alloc(total_out * 8)
        nwords = (total_out + 63) // 64
        d_vdst = pool.alloc(nwords * 8, fill_byte=0xFF)
        v_src = make_col_view(d_src, src_n, TQEX_TCR_I64, valid_ptr=d_vsrc, has_nulls=1)
        v_dst = make_col_view(d_dst, total_out, TQEX_TCR_I64, valid_ptr=d_vdst)
        rc = gpu.fast.tqex_tcr_repeat_interleave_v1(
            ctypes.byref(v_src), ctypes.c_void_p(d_reps), total_out, ctypes.byref(v_dst), 0
        )
        assert rc == TQEX_TCR_OK
        assert v_dst.row_count == total_out
        np.testing.assert_array_equal(gpu.download(d_dst, total_out, np.int64), np.repeat(src, reps))
        vwords = gpu.download(d_vdst, nwords, np.uint64)
        assert_tail_bits_zero(vwords, total_out)
        np.testing.assert_array_equal(unpack_validity(vwords, total_out), np.repeat(src_valid, reps))


# ---------------------------------------------------------------------------
# 8. tqex_tcr_reduce_by_key_v1
# ---------------------------------------------------------------------------


def test_reduce_by_key_empty(gpu: GpuRuntime) -> None:
    k_in = make_col_view(0, 0, TQEX_TCR_I64)
    v_in = make_col_view(0, 0, TQEX_TCR_I64)
    k_out = make_col_view(0, 0, TQEX_TCR_I64)
    a_out = make_col_view(0, 0, TQEX_TCR_I128)
    ng = ctypes.c_uint64(123)
    rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
        ctypes.byref(k_in),
        ctypes.byref(v_in),
        TQEX_TCR_AGG_SUM_I128,
        ctypes.byref(k_out),
        ctypes.byref(a_out),
        ctypes.byref(ng),
        0,
    )
    assert rc == TQEX_TCR_OK
    assert ng.value == 0
    assert k_out.row_count == 0
    assert a_out.row_count == 0


def test_reduce_by_key_count_sum_and_all_null_groups(gpu: GpuRuntime) -> None:
    # Sorted keys with NULL group, normal group, all-NULL-values group, and canonical float group
    keys = np.array([777, -999, 10, 10, 10, 20, 20, 30, 30, 30], dtype=np.int64)
    k_valid = np.array([False, False, True, True, True, True, True, True, True, True], dtype=np.bool_)
    vals = np.array([5, 7, 100, 999, -25, 111, 222, 4, 8, 12], dtype=np.int64)
    v_valid = np.array([True, False, True, False, True, False, False, True, True, True], dtype=np.bool_)
    n = len(keys)

    with AllocPool(gpu) as pool:
        d_k = pool.upload(keys)
        d_kv = pool.upload(pack_validity(k_valid))
        d_v = pool.upload(vals)
        d_vv = pool.upload(pack_validity(v_valid))
        d_uk = pool.alloc(n * 8)
        d_ukv = pool.alloc(8, fill_byte=0xFF)
        d_av = pool.alloc(n * 8)
        d_avv = pool.alloc(8, fill_byte=0xFF)

        col_k = make_col_view(d_k, n, TQEX_TCR_I64, valid_ptr=d_kv, has_nulls=1)
        col_v = make_col_view(d_v, n, TQEX_TCR_I64, valid_ptr=d_vv, has_nulls=1)
        col_uk = make_col_view(d_uk, n, TQEX_TCR_I64, valid_ptr=d_ukv)
        col_av = make_col_view(d_av, n, TQEX_TCR_I64, valid_ptr=d_avv)
        ng = ctypes.c_uint64(0)

        # COUNT: all-NULL group -> 0 AND valid!
        rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k),
            ctypes.byref(col_v),
            TQEX_TCR_AGG_COUNT,
            ctypes.byref(col_uk),
            ctypes.byref(col_av),
            ctypes.byref(ng),
            0,
        )
        assert rc == TQEX_TCR_OK
        assert ng.value == 4
        assert col_uk.has_nulls == 1
        assert col_av.has_nulls == 0
        np.testing.assert_array_equal(unpack_validity(gpu.download(d_ukv, 1, np.uint64), 4), [False, True, True, True])
        np.testing.assert_array_equal(gpu.download(d_uk, 4, np.int64)[1:], [10, 20, 30])
        np.testing.assert_array_equal(gpu.download(d_av, 4, np.int64), [1, 2, 0, 3])
        np.testing.assert_array_equal(unpack_validity(gpu.download(d_avv, 1, np.uint64), 4), [True, True, True, True])

        # COUNT(*) with values=None
        rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k), None, TQEX_TCR_AGG_COUNT, ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0
        )
        assert rc == TQEX_TCR_OK
        assert ng.value == 4
        np.testing.assert_array_equal(gpu.download(d_av, 4, np.int64), [2, 3, 2, 3])

        # SUM (I64): all-NULL group (key=20) -> NULL in valid_bits!
        rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k),
            ctypes.byref(col_v),
            TQEX_TCR_AGG_SUM,
            ctypes.byref(col_uk),
            ctypes.byref(col_av),
            ctypes.byref(ng),
            0,
        )
        assert rc == TQEX_TCR_OK
        assert ng.value == 4
        assert col_av.has_nulls == 1
        out_sum = gpu.download(d_av, 4, np.int64)
        out_sv = unpack_validity(gpu.download(d_avv, 1, np.uint64), 4)
        np.testing.assert_array_equal(out_sv, [True, True, False, True])
        assert out_sum[0] == 5 and out_sum[1] == 75 and out_sum[3] == 24


def test_reduce_by_key_sum_i128_overflow_free(gpu: GpuRuntime) -> None:
    i64_max = (1 << 63) - 1
    i64_min = -(1 << 63)
    # Group 0: INT64_MAX * 1000
    # Group 1: INT64_MIN * 1000
    # Group 2: INT64_MAX * 500 + INT64_MIN * 500 = -500
    # Group 3: all-NULL (200 rows) -> NULL
    k0 = np.full(1000, 1, dtype=np.int64)
    v0 = np.full(1000, i64_max, dtype=np.int64)
    m0 = np.ones(1000, dtype=np.bool_)

    k1 = np.full(1000, 2, dtype=np.int64)
    v1 = np.full(1000, i64_min, dtype=np.int64)
    m1 = np.ones(1000, dtype=np.bool_)

    k2 = np.full(1000, 3, dtype=np.int64)
    v2 = np.empty(1000, dtype=np.int64)
    v2[0::2] = i64_max
    v2[1::2] = i64_min
    m2 = np.ones(1000, dtype=np.bool_)

    k3 = np.full(200, 4, dtype=np.int64)
    v3 = np.full(200, i64_max, dtype=np.int64)
    m3 = np.zeros(200, dtype=np.bool_)

    keys = np.concatenate([k0, k1, k2, k3])
    vals = np.concatenate([v0, v1, v2, v3])
    val_valid = np.concatenate([m0, m1, m2, m3])
    n = len(keys)

    with AllocPool(gpu) as pool:
        d_k = pool.upload(keys)
        d_v = pool.upload(vals)
        d_vv = pool.upload(pack_validity(val_valid))
        d_uk = pool.alloc(n * 8)
        d_av = pool.alloc(n * 16)
        d_avv = pool.alloc(8, fill_byte=0xFF)

        col_k = make_col_view(d_k, n, TQEX_TCR_I64)
        col_v = make_col_view(d_v, n, TQEX_TCR_I64, valid_ptr=d_vv, has_nulls=1)
        col_uk = make_col_view(d_uk, n, TQEX_TCR_I64)
        col_av = make_col_view(d_av, n, TQEX_TCR_I128, valid_ptr=d_avv)
        ng = ctypes.c_uint64(0)

        rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k),
            ctypes.byref(col_v),
            TQEX_TCR_AGG_SUM_I128,
            ctypes.byref(col_uk),
            ctypes.byref(col_av),
            ctypes.byref(ng),
            0,
        )
        assert rc == TQEX_TCR_OK
        assert ng.value == 4
        assert col_av.has_nulls == 1
        np.testing.assert_array_equal(gpu.download(d_uk, 4, np.int64), [1, 2, 3, 4])
        got_128 = i128_array_to_pyints(gpu.download(d_av, 4, I128_NP_DTYPE))
        got_v = unpack_validity(gpu.download(d_avv, 1, np.uint64), 4)
        np.testing.assert_array_equal(got_v, [True, True, True, False])
        assert got_128[0] == i64_max * 1000
        assert got_128[1] == i64_min * 1000
        assert got_128[2] == (i64_max * 500) + (i64_min * 500)


@pytest.mark.parametrize("tcr_dt", [TQEX_TCR_F32, TQEX_TCR_F64])
def test_reduce_by_key_minmax_nan_gt_inf_and_neg_zero(gpu: GpuRuntime, tcr_dt: int) -> None:
    np_dt = NP_DTYPE_BY_TCR[tcr_dt]
    nan_pos = float32_from_bits(0x7FC00000) if tcr_dt == TQEX_TCR_F32 else float64_from_bits(0x7FF8000000000000)
    nan_neg = float32_from_bits(0xFFC00007) if tcr_dt == TQEX_TCR_F32 else float64_from_bits(0xFFF8000000000007)

    # Keys themselves also exercise -0.0 == +0.0 and NaN == NaN grouping!
    keys = np.array(
        [-0.0, +0.0, -0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, nan_pos, nan_neg],
        dtype=np_dt,
    )
    vals = np.array(
        [1.0, np.inf, nan_neg, -np.inf, -0.0, nan_pos, 99.0, 5.0, 6.0, np.inf, nan_pos],
        dtype=np_dt,
    )
    val_valid = np.array(
        [True, True, True, True, True, True, False, False, False, True, True],
        dtype=np.bool_,
    )
    n = len(keys)
    eb = np.dtype(np_dt).itemsize

    with AllocPool(gpu) as pool:
        d_k = pool.upload(keys)
        d_v = pool.upload(vals)
        d_vv = pool.upload(pack_validity(val_valid))
        d_uk = pool.alloc(n * eb)
        d_av = pool.alloc(n * eb)
        d_avv = pool.alloc(8, fill_byte=0xFF)

        col_k = make_col_view(d_k, n, tcr_dt)
        col_v = make_col_view(d_v, n, tcr_dt, valid_ptr=d_vv, has_nulls=1)
        col_uk = make_col_view(d_uk, n, tcr_dt)
        col_av = make_col_view(d_av, n, tcr_dt, valid_ptr=d_avv)
        ng = ctypes.c_uint64(0)

        # MIN
        rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k), ctypes.byref(col_v), TQEX_TCR_AGG_MIN,
            ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0,
        )
        assert rc == TQEX_TCR_OK
        assert ng.value == 5
        uk = gpu.download(d_uk, 5, np_dt)
        out_min = gpu.download(d_av, 5, np_dt)
        min_v = unpack_validity(gpu.download(d_avv, 1, np.uint64), 5)
        assert float(uk[0]) == 0.0 and math.isnan(float(uk[4]))
        np.testing.assert_array_equal(min_v, [True, True, True, False, True])
        assert float(out_min[0]) == 1.0
        assert float(out_min[1]) == -math.inf
        assert math.isnan(float(out_min[2]))
        assert float(out_min[4]) == math.inf  # +Inf < NaN

        # MAX
        rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k), ctypes.byref(col_v), TQEX_TCR_AGG_MAX,
            ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0,
        )
        assert rc == TQEX_TCR_OK
        assert ng.value == 5
        out_max = gpu.download(d_av, 5, np_dt)
        max_v = unpack_validity(gpu.download(d_avv, 1, np.uint64), 5)
        np.testing.assert_array_equal(max_v, [True, True, True, False, True])
        assert math.isnan(float(out_max[0]))  # NaN > +Inf > 1.0
        assert float(out_max[1]) == 0.0 and not (math.copysign(1.0, float(out_max[1])) < 0.0)
        assert math.isnan(float(out_max[2]))
        assert math.isnan(float(out_max[4]))  # NaN > +Inf


def test_reduce_by_key_large_100k_all_aggs(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(2028)
    n = 120_000
    n_groups = 1500
    keys = np.sort(rng.integers(0, n_groups, size=n, dtype=np.int32))
    vals_i64 = rng.integers(-(1 << 60), 1 << 60, size=n, dtype=np.int64)
    vals_f64 = rng.normal(0.0, 100.0, size=n).astype(np.float64)
    val_valid = rng.random(n) > 0.1
    # Force one group to be 100% NULL
    forced_null_key = int(keys[n // 2])
    val_valid[keys == forced_null_key] = False

    uniq_k, start_idx = np.unique(keys, return_index=True)
    end_idx = np.append(start_idx[1:], n)
    exp_cnt = np.empty(len(uniq_k), dtype=np.int64)
    exp_sum128 = []
    exp_sumf = np.empty(len(uniq_k), dtype=np.float64)
    exp_min = np.empty(len(uniq_k), dtype=np.int64)
    exp_max = np.empty(len(uniq_k), dtype=np.int64)
    exp_valid = np.empty(len(uniq_k), dtype=np.bool_)
    for g, (s, e) in enumerate(zip(start_idx, end_idx)):
        mask = val_valid[s:e]
        exp_cnt[g] = int(mask.sum())
        if exp_cnt[g] == 0:
            exp_valid[g] = False
            exp_sum128.append(0)
            exp_sumf[g] = 0.0
            exp_min[g] = 0
            exp_max[g] = 0
        else:
            exp_valid[g] = True
            vi = vals_i64[s:e][mask]
            vf = vals_f64[s:e][mask]
            exp_sum128.append(sum(int(x) for x in vi))
            exp_sumf[g] = float(vf.sum())
            exp_min[g] = int(vi.min())
            exp_max[g] = int(vi.max())

    g_words = (len(uniq_k) + 63) // 64
    with AllocPool(gpu) as pool:
        d_k = pool.upload(keys)
        d_vi = pool.upload(vals_i64)
        d_vf = pool.upload(vals_f64)
        d_vv = pool.upload(pack_validity(val_valid))
        d_uk = pool.alloc(n * 4)
        d_out16 = pool.alloc(n * 16)
        d_outv = pool.alloc(((n + 63) // 64) * 8, fill_byte=0xFF)

        col_k = make_col_view(d_k, n, TQEX_TCR_I32)
        col_vi = make_col_view(d_vi, n, TQEX_TCR_I64, valid_ptr=d_vv, has_nulls=1)
        col_vf = make_col_view(d_vf, n, TQEX_TCR_F64, valid_ptr=d_vv, has_nulls=1)
        col_uk = make_col_view(d_uk, n, TQEX_TCR_I32)
        ng = ctypes.c_uint64(0)

        # COUNT
        col_av = make_col_view(d_out16, n, TQEX_TCR_I64, valid_ptr=d_outv)
        assert gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k), ctypes.byref(col_vi), TQEX_TCR_AGG_COUNT,
            ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0,
        ) == TQEX_TCR_OK
        assert ng.value == len(uniq_k)
        np.testing.assert_array_equal(gpu.download(d_uk, ng.value, np.int32), uniq_k)
        np.testing.assert_array_equal(gpu.download(d_out16, ng.value, np.int64), exp_cnt)

        # SUM_I128
        col_av = make_col_view(d_out16, n, TQEX_TCR_I128, valid_ptr=d_outv)
        assert gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k), ctypes.byref(col_vi), TQEX_TCR_AGG_SUM_I128,
            ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0,
        ) == TQEX_TCR_OK
        got_v = unpack_validity(gpu.download(d_outv, g_words, np.uint64), ng.value)
        np.testing.assert_array_equal(got_v, exp_valid)
        got_128 = i128_array_to_pyints(gpu.download(d_out16, ng.value, I128_NP_DTYPE))
        for g in range(ng.value):
            if exp_valid[g]:
                assert got_128[g] == exp_sum128[g]

        # SUM (F64)
        col_av = make_col_view(d_out16, n, TQEX_TCR_F64, valid_ptr=d_outv)
        assert gpu.fast.tqex_tcr_reduce_by_key_v1(
            ctypes.byref(col_k), ctypes.byref(col_vf), TQEX_TCR_AGG_SUM,
            ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0,
        ) == TQEX_TCR_OK
        got_f = gpu.download(d_out16, ng.value, np.float64)
        np.testing.assert_allclose(got_f[exp_valid], exp_sumf[exp_valid], rtol=1e-11, atol=1e-9)

        # MIN / MAX (I64)
        for kind, exp in ((TQEX_TCR_AGG_MIN, exp_min), (TQEX_TCR_AGG_MAX, exp_max)):
            col_av = make_col_view(d_out16, n, TQEX_TCR_I64, valid_ptr=d_outv)
            assert gpu.fast.tqex_tcr_reduce_by_key_v1(
                ctypes.byref(col_k), ctypes.byref(col_vi), kind,
                ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0,
            ) == TQEX_TCR_OK
            got = gpu.download(d_out16, ng.value, np.int64)
            np.testing.assert_array_equal(got[exp_valid], exp[exp_valid])


# ---------------------------------------------------------------------------
# 9. tqex_tcr_histogram_scatter_v1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_bins", [0, 17, 256, 4096])
@pytest.mark.parametrize("out_dt", [TQEX_TCR_U64, TQEX_TCR_U32])
def test_histogram_bincount_bounds_and_large(gpu: GpuRuntime, num_bins: int, out_dt: int) -> None:
    np_dt = NP_DTYPE_BY_TCR[out_dt]
    rng = np.random.default_rng(900 + num_bins + out_dt)
    n = 110_000 if num_bins > 0 else 10
    bins = rng.integers(0, max(1, num_bins) + 50, size=n, dtype=np.uint32)
    bins[0] = 0xFFFFFFFF  # extreme out-of-range bin ID

    with AllocPool(gpu) as pool:
        d_bins = pool.upload(bins)
        eb = np.dtype(np_dt).itemsize
        d_out = pool.alloc(max(1, num_bins) * eb, fill_byte=0xAA) if num_bins > 0 else 0
        v_out = make_col_view(d_out, num_bins, out_dt)
        rc = gpu.fast.tqex_tcr_histogram_scatter_v1(
            ctypes.c_void_p(d_bins), None, n, num_bins, ctypes.byref(v_out), 0
        )
        assert rc == TQEX_TCR_OK
        assert v_out.row_count == num_bins
        if num_bins > 0:
            got = gpu.download(d_out, num_bins, np_dt)
            in_range = bins[bins < num_bins]
            exp = np.bincount(in_range, minlength=num_bins).astype(np_dt)
            np.testing.assert_array_equal(got, exp)


def test_histogram_scatter_add_i64_u64_f64_with_nulls_and_empty(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(955)
    n = 105_000
    num_bins = 64  # High atomic contention (~1,600 updates per bin)
    bins = rng.integers(0, num_bins + 8, size=n, dtype=np.uint32)
    valid = rng.random(n) > 0.2

    for tcr_dt, weights in (
        (TQEX_TCR_I64, rng.integers(-10_000, 10_000, size=n, dtype=np.int64)),
        (TQEX_TCR_U64, rng.integers(0, 100_000, size=n, dtype=np.uint64)),
        (TQEX_TCR_F64, rng.normal(0.0, 5.0, size=n).astype(np.float64)),
    ):
        np_dt = NP_DTYPE_BY_TCR[tcr_dt]
        with AllocPool(gpu) as pool:
            d_bins = pool.upload(bins)
            d_w = pool.upload(weights)
            d_wv = pool.upload(pack_validity(valid))
            d_out = pool.alloc(num_bins * 8, fill_byte=0x7F)
            v_w = make_col_view(d_w, n, tcr_dt, valid_ptr=d_wv, has_nulls=1)
            v_out = make_col_view(d_out, num_bins, tcr_dt)

            rc = gpu.fast.tqex_tcr_histogram_scatter_v1(
                ctypes.c_void_p(d_bins), ctypes.byref(v_w), n, num_bins, ctypes.byref(v_out), 0
            )
            assert rc == TQEX_TCR_OK
            assert v_out.row_count == num_bins
            got = gpu.download(d_out, num_bins, np_dt)

            keep = (bins < num_bins) & valid
            if tcr_dt == TQEX_TCR_F64:
                exp = np.zeros(num_bins, dtype=np.float64)
                np.add.at(exp, bins[keep], weights[keep])
                np.testing.assert_allclose(got, exp, rtol=1e-11, atol=1e-9)
            else:
                exp = np.zeros(num_bins, dtype=np_dt)
                np.add.at(exp, bins[keep], weights[keep])
                np.testing.assert_array_equal(got, exp)

            # Empty rows with non-empty bins -> cleanly zeroed output
            v_w_empty = make_col_view(0, 0, tcr_dt)
            rc_e = gpu.fast.tqex_tcr_histogram_scatter_v1(
                None, ctypes.byref(v_w_empty), 0, num_bins, ctypes.byref(v_out), 0
            )
            assert rc_e == TQEX_TCR_OK
            np.testing.assert_array_equal(gpu.download(d_out, num_bins, np_dt), np.zeros(num_bins, np_dt))


# ---------------------------------------------------------------------------
# 10. tqex_tcr_elementwise_where_v1 (all 7 ops)
# ---------------------------------------------------------------------------


def test_elementwise_where_with_validity_100k(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1001)
    n = 100_077  # Non-multiple of 64 to exercise tail masking
    cond = rng.integers(0, 2, size=n, dtype=np.uint8)
    lhs = rng.integers(-1_000_000, 1_000_000, size=n, dtype=np.int64)
    rhs = rng.integers(-1_000_000, 1_000_000, size=n, dtype=np.int64)
    lhs_v = rng.random(n) > 0.25
    rhs_v = rng.random(n) > 0.25
    nwords = (n + 63) // 64

    with AllocPool(gpu) as pool:
        d_cond = pool.upload(cond)
        d_l = pool.upload(lhs)
        d_r = pool.upload(rhs)
        d_lv = pool.upload(pack_validity(lhs_v))
        d_rv = pool.upload(pack_validity(rhs_v))
        d_dst = pool.alloc(n * 8)
        d_dv = pool.alloc(nwords * 8, fill_byte=0xFF)

        v_l = make_col_view(d_l, n, TQEX_TCR_I64, valid_ptr=d_lv, has_nulls=1)
        v_r = make_col_view(d_r, n, TQEX_TCR_I64, valid_ptr=d_rv, has_nulls=1)
        v_dst = make_col_view(d_dst, n, TQEX_TCR_I64, valid_ptr=d_dv)

        rc = gpu.fast.tqex_tcr_elementwise_where_v1(
            TQEX_TCR_EW_WHERE,
            ctypes.c_void_p(d_cond),
            ctypes.byref(v_l),
            ctypes.byref(v_r),
            0,
            0,
            ctypes.byref(v_dst),
            0,
        )
        assert rc == TQEX_TCR_OK
        assert v_dst.row_count == n
        assert v_dst.has_nulls == 1
        np.testing.assert_array_equal(
            gpu.download(d_dst, n, np.int64), np.where(cond != 0, lhs, rhs)
        )
        words = gpu.download(d_dv, nwords, np.uint64)
        assert_tail_bits_zero(words, n)
        np.testing.assert_array_equal(unpack_validity(words, n), np.where(cond != 0, lhs_v, rhs_v))


@pytest.mark.parametrize(
    "tcr_dt,start,step",
    [
        (TQEX_TCR_I32, -500, 3),
        (TQEX_TCR_I32, 1000, -2),
        (TQEX_TCR_U32, 7, 5),
        (TQEX_TCR_I64, -(1 << 40), 17),
        (TQEX_TCR_U64, 1 << 35, 11),
    ],
)
def test_elementwise_arange_100k(gpu: GpuRuntime, tcr_dt: int, start: int, step: int) -> None:
    np_dt = NP_DTYPE_BY_TCR[tcr_dt]
    n = 100_013
    eb = np.dtype(np_dt).itemsize
    nwords = (n + 63) // 64
    with AllocPool(gpu) as pool:
        d_dst = pool.alloc(n * eb)
        d_dv = pool.alloc(nwords * 8, fill_byte=0x00)
        v_dst = make_col_view(d_dst, n, tcr_dt, valid_ptr=d_dv)
        rc = gpu.fast.tqex_tcr_elementwise_where_v1(
            TQEX_TCR_EW_ARANGE, None, None, None, start, step, ctypes.byref(v_dst), 0
        )
        assert rc == TQEX_TCR_OK
        assert v_dst.has_nulls == 0
        got = gpu.download(d_dst, n, np_dt)
        exp = (np.int64(start) + np.arange(n, dtype=np.int64) * np.int64(step)).astype(np_dt)
        np.testing.assert_array_equal(got, exp)
        words = gpu.download(d_dv, nwords, np.uint64)
        assert_tail_bits_zero(words, n)
        assert np.all(unpack_validity(words, n))


def test_elementwise_cat_unaligned_and_100k(gpu: GpuRuntime) -> None:
    rng = np.random.default_rng(1002)
    n1 = 60_067  # Deliberately non-multiple of 64
    n2 = 55_071
    total = n1 + n2
    lhs = rng.integers(-5000, 5000, size=n1, dtype=np.int32)
    rhs = rng.integers(-5000, 5000, size=n2, dtype=np.int32)
    lhs_v = rng.random(n1) > 0.3
    nwords = (total + 63) // 64

    with AllocPool(gpu) as pool:
        d_l = pool.upload(lhs)
        d_r = pool.upload(rhs)
        d_lv = pool.upload(pack_validity(lhs_v))
        d_dst = pool.alloc(total * 4)
        d_dv = pool.alloc(nwords * 8, fill_byte=0xFF)

        # Mixed: lhs has valid_bits, rhs is all-valid (valid_bits=None)
        v_l = make_col_view(d_l, n1, TQEX_TCR_I32, valid_ptr=d_lv, has_nulls=1)
        v_r = make_col_view(d_r, n2, TQEX_TCR_I32)
        v_dst = make_col_view(d_dst, total, TQEX_TCR_I32, valid_ptr=d_dv)

        rc = gpu.fast.tqex_tcr_elementwise_where_v1(
            TQEX_TCR_EW_CAT, None, ctypes.byref(v_l), ctypes.byref(v_r), 0, 0, ctypes.byref(v_dst), 0
        )
        assert rc == TQEX_TCR_OK
        assert v_dst.row_count == total
        assert v_dst.has_nulls == 1
        np.testing.assert_array_equal(gpu.download(d_dst, total, np.int32), np.concatenate([lhs, rhs]))
        words = gpu.download(d_dv, nwords, np.uint64)
        assert_tail_bits_zero(words, total)
        exp_v = np.concatenate([lhs_v, np.ones(n2, dtype=np.bool_)])
        np.testing.assert_array_equal(unpack_validity(words, total), exp_v)


def test_elementwise_fill_scalar_and_bitcast_floats(gpu: GpuRuntime) -> None:
    n = 100_005
    f32_target = np.float32(-123.625)
    f32_bits = int(struct.unpack("<I", struct.pack("<f", float(f32_target)))[0])
    f64_target = np.float64(math.pi)
    f64_bits = int(struct.unpack("<q", struct.pack("<d", float(f64_target)))[0])

    cases = [
        (TQEX_TCR_I32, -42, np.int32(-42)),
        (TQEX_TCR_I64, -(1 << 50), np.int64(-(1 << 50))),
        (TQEX_TCR_BOOL, 7, np.uint8(1)),
        (TQEX_TCR_F32, f32_bits, f32_target),
        (TQEX_TCR_F64, f64_bits, f64_target),
    ]
    for tcr_dt, scalar_a, expected_val in cases:
        np_dt = NP_DTYPE_BY_TCR[tcr_dt]
        eb = np.dtype(np_dt).itemsize
        with AllocPool(gpu) as pool:
            d_dst = pool.alloc(n * eb)
            v_dst = make_col_view(d_dst, n, tcr_dt)
            rc = gpu.fast.tqex_tcr_elementwise_where_v1(
                TQEX_TCR_EW_FILL, None, None, None, scalar_a, 0, ctypes.byref(v_dst), 0
            )
            assert rc == TQEX_TCR_OK
            got = gpu.download(d_dst, n, np_dt)
            np.testing.assert_array_equal(got, np.full(n, expected_val, dtype=np_dt))


@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 130, 100_005])
def test_elementwise_validity_and_or_not(gpu: GpuRuntime, n: int) -> None:
    rng = np.random.default_rng(1010 + n)
    lhs_v = rng.random(n) > 0.4
    rhs_v = rng.random(n) > 0.6
    nwords = (n + 63) // 64

    with AllocPool(gpu) as pool:
        if n == 0:
            v_l = make_col_view(0, 0, TQEX_TCR_BOOL)
            v_r = make_col_view(0, 0, TQEX_TCR_BOOL)
            v_dst = make_col_view(0, 0, TQEX_TCR_BOOL)
            for op in (TQEX_TCR_EW_VALIDITY_AND, TQEX_TCR_EW_VALIDITY_OR, TQEX_TCR_EW_VALIDITY_NOT):
                rc = gpu.fast.tqex_tcr_elementwise_where_v1(
                    op, None, ctypes.byref(v_l), ctypes.byref(v_r), 0, 0, ctypes.byref(v_dst), 0
                )
                assert rc == TQEX_TCR_OK
                assert v_dst.row_count == 0
                assert v_dst.has_nulls == 0
            return

        # Deliberately pollute input tail bits with 1s to verify strict output masking
        lw = pack_validity(lhs_v)
        rw = pack_validity(rhs_v)
        if (n & 63) != 0:
            dirty = ~((1 << (n & 63)) - 1) & 0xFFFFFFFFFFFFFFFF
            lw[-1] = np.uint64(int(lw[-1]) | dirty)
            rw[-1] = np.uint64(int(rw[-1]) | dirty)

        d_lv = pool.upload(lw)
        d_rv = pool.upload(rw)
        d_dv = pool.alloc(nwords * 8, fill_byte=0xFF)
        v_l = make_col_view(0, n, TQEX_TCR_BOOL, valid_ptr=d_lv, has_nulls=1)
        v_r = make_col_view(0, n, TQEX_TCR_BOOL, valid_ptr=d_rv, has_nulls=1)
        v_dst = make_col_view(0, n, TQEX_TCR_BOOL, valid_ptr=d_dv)

        for op, exp in (
            (TQEX_TCR_EW_VALIDITY_AND, lhs_v & rhs_v),
            (TQEX_TCR_EW_VALIDITY_OR, lhs_v | rhs_v),
            (TQEX_TCR_EW_VALIDITY_NOT, ~lhs_v),
        ):
            rc = gpu.fast.tqex_tcr_elementwise_where_v1(
                op,
                None,
                ctypes.byref(v_l),
                None if op == TQEX_TCR_EW_VALIDITY_NOT else ctypes.byref(v_r),
                0,
                0,
                ctypes.byref(v_dst),
                0,
            )
            assert rc == TQEX_TCR_OK
            assert v_dst.row_count == n
            words = gpu.download(d_dv, nwords, np.uint64)
            assert_tail_bits_zero(words, n)
            np.testing.assert_array_equal(unpack_validity(words, n), exp)
            assert v_dst.has_nulls == (0 if np.all(exp) else 1)


def test_error_handling_and_multithread_arena_pool(gpu: GpuRuntime) -> None:
    # Reject invalid args, non-flat storage, unsupported dtypes
    bad_storage = make_col_view(0, 0, TQEX_TCR_I64, storage_kind=TQEX_TCR_STORAGE_FIXED_COMP_REF)
    good_empty = make_col_view(0, 0, TQEX_TCR_I64)
    out_u64 = ctypes.c_uint64(0)
    assert gpu.fast.tqex_tcr_rle_unique_v1(
        ctypes.byref(bad_storage), ctypes.byref(good_empty), None, ctypes.byref(out_u64), 0
    ) == TQEX_TCR_ERR_INVALID_ARG
    varchar_col = make_col_view(0, 0, TQEX_TCR_VARCHAR)
    assert gpu.fast.tqex_tcr_rle_unique_v1(
        ctypes.byref(varchar_col), ctypes.byref(varchar_col), None, ctypes.byref(out_u64), 0
    ) == TQEX_TCR_ERR_UNSUPPORTED_DTYPE
    assert gpu.fast.tqex_tcr_binary_search_v1(
        ctypes.byref(good_empty), ctypes.byref(good_empty), 99, None, 0
    ) == TQEX_TCR_ERR_INVALID_ARG
    assert gpu.fast.tqex_tcr_elementwise_where_v1(
        99, None, None, None, 0, 0, ctypes.byref(good_empty), 0
    ) == TQEX_TCR_ERR_INVALID_ARG

    # Multi-threaded execution stress (exercises ScratchArenaPool + TQEX_LOCK_ORDER_STRICT=1)
    def worker(seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = 16_384
        keys = np.sort(rng.integers(0, 128, size=n, dtype=np.int64))
        vals = rng.integers(-1000, 1000, size=n, dtype=np.int64)
        with AllocPool(gpu) as pool:
            d_k = pool.upload(keys)
            d_v = pool.upload(vals)
            d_uk = pool.alloc(n * 8)
            d_av = pool.alloc(n * 16)
            col_k = make_col_view(d_k, n, TQEX_TCR_I64)
            col_v = make_col_view(d_v, n, TQEX_TCR_I64)
            col_uk = make_col_view(d_uk, n, TQEX_TCR_I64)
            col_av = make_col_view(d_av, n, TQEX_TCR_I128)
            ng = ctypes.c_uint64(0)
            rc = gpu.fast.tqex_tcr_reduce_by_key_v1(
                ctypes.byref(col_k), ctypes.byref(col_v), TQEX_TCR_AGG_SUM_I128,
                ctypes.byref(col_uk), ctypes.byref(col_av), ctypes.byref(ng), 0,
            )
            assert rc == TQEX_TCR_OK
            got_sum = sum(i128_array_to_pyints(gpu.download(d_av, ng.value, I128_NP_DTYPE)))
            assert got_sum == int(vals.sum())

    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in [ex.submit(worker, 5000 + i) for i in range(8)]:
            fut.result()
