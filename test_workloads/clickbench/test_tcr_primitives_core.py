# SPDX-License-Identifier: Apache-2.0
"""Comprehensive zero-LibTorch ctypes tests for native TCR primitives 1-5."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import struct
import subprocess
import sys
from typing import Iterable

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# Status codes from native/include/tqex_tcr_primitives_c_api.h
TQEX_TCR_OK = 0
TQEX_TCR_ERR_INVALID_ARG = -1
TQEX_TCR_ERR_UNSUPPORTED_DTYPE = -2
TQEX_TCR_ERR_DEVICE_ALLOC = -3
TQEX_TCR_ERR_KERNEL_LAUNCH = -4
TQEX_TCR_ERR_OVERFLOW = -5
TQEX_TCR_ERR_EMPTY_OR_BOUNDS = -6

# DType enum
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

# Storage kinds
TQEX_TCR_STORAGE_FLAT = 0
TQEX_TCR_STORAGE_FIXED_COMP_REF = 1

# Order flags
TQEX_TCR_ORDER_ASC = 0
TQEX_TCR_ORDER_DESC = 1
TQEX_TCR_ORDER_NULLS_FIRST = 0
TQEX_TCR_ORDER_NULLS_LAST = 2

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
    ]


assert ctypes.sizeof(TqexTcrColumnView) == 88


def _find_loaded_gpu_runtime() -> tuple[ctypes.CDLL, str]:
    """Bind to the exact GPU runtime shared library already mapped by libtqex_rocm_fast.so."""
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    for line in maps_text.splitlines():
        cols = line.split(maxsplit=5)
        if len(cols) < 6:
            continue
        mapped_path = cols[5].strip()
        if "libcudart.so" in mapped_path and Path(mapped_path).is_file():
            return ctypes.CDLL(mapped_path), "cuda"
        if "libamdhip64.so" in mapped_path and Path(mapped_path).is_file():
            return ctypes.CDLL(mapped_path), "hip"
    for cand in (
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so",
    ):
        try:
            return ctypes.CDLL(cand), "cuda"
        except OSError:
            continue
    for cand in ("libamdhip64.so",):
        try:
            return ctypes.CDLL(cand), "hip"
        except OSError:
            continue
    raise RuntimeError("Could not locate GPU runtime library (libcudart or libamdhip64)")


class GpuRuntime:
    """Minimal zero-LibTorch GPU memory helper backed by libcudart / libamdhip64."""

    def __init__(self, rt_lib: ctypes.CDLL, backend: str) -> None:
        self.lib = rt_lib
        self.backend = backend
        prefix = "hip" if backend == "hip" else "cuda"

        self._malloc = getattr(rt_lib, f"{prefix}Malloc")
        self._malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._malloc.restype = ctypes.c_int

        self._free = getattr(rt_lib, f"{prefix}Free")
        self._free.argtypes = [ctypes.c_void_p]
        self._free.restype = ctypes.c_int

        self._memcpy = getattr(rt_lib, f"{prefix}Memcpy")
        self._memcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self._memcpy.restype = ctypes.c_int

        self._memset = getattr(rt_lib, f"{prefix}Memset")
        self._memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self._memset.restype = ctypes.c_int

        self._get_device_count = getattr(rt_lib, f"{prefix}GetDeviceCount")
        self._get_device_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._get_device_count.restype = ctypes.c_int

        self._sync = getattr(rt_lib, f"{prefix}DeviceSynchronize")
        self._sync.argtypes = []
        self._sync.restype = ctypes.c_int

        self._ptrs: list[int] = []

    def device_count(self) -> int:
        cnt = ctypes.c_int(0)
        rc = self._get_device_count(ctypes.byref(cnt))
        return cnt.value if rc == 0 else 0

    def alloc(self, nbytes: int, fill_byte: int | None = None) -> int:
        alloc_size = max(1, int(nbytes))
        ptr = ctypes.c_void_p(0)
        rc = self._malloc(ctypes.byref(ptr), alloc_size)
        assert rc == 0, f"GPU malloc({alloc_size}) failed with rc={rc}"
        addr = int(ptr.value)
        self._ptrs.append(addr)
        if fill_byte is not None:
            rc = self._memset(ctypes.c_void_p(addr), int(fill_byte), alloc_size)
            assert rc == 0, f"GPU memset failed with rc={rc}"
        return addr

    def upload(self, arr: np.ndarray) -> int:
        contig = np.ascontiguousarray(arr)
        nbytes = int(contig.nbytes)
        addr = self.alloc(max(1, nbytes))
        if nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(addr),
                ctypes.c_void_p(int(contig.ctypes.data)),
                nbytes,
                MEMCPY_H2D,
            )
            assert rc == 0, f"GPU H2D memcpy({nbytes}) failed with rc={rc}"
        return addr

    def download(self, addr: int, shape: tuple[int, ...] | int, dtype: np.dtype) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        nbytes = int(out.nbytes)
        if nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_void_p(addr),
                nbytes,
                MEMCPY_D2H,
            )
            assert rc == 0, f"GPU D2H memcpy({nbytes}) failed with rc={rc}"
        return out

    def free_all(self) -> None:
        self._sync()
        while self._ptrs:
            addr = self._ptrs.pop()
            self._free(ctypes.c_void_p(addr))


def _pack_valid_bits(valid_bools: np.ndarray) -> np.ndarray:
    n = len(valid_bools)
    num_words = (n + 63) // 64
    words = np.zeros(max(1, num_words), dtype=np.uint64)
    for i, flag in enumerate(valid_bools):
        if bool(flag):
            words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return words[:num_words] if num_words > 0 else np.zeros(0, dtype=np.uint64)


def _unpack_valid_bits(words: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        out[i] = bool((int(words[i >> 6]) >> (i & 63)) & 1)
    return out


def _float32_canon_key(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0:
        return 0xFFFFFFFF
    if (bits & 0x7FFFFFFF) == 0:
        bits = 0
    mask = 0xFFFFFFFF if (bits & 0x80000000) else 0x80000000
    return bits ^ mask


def _float64_canon_key(val: float) -> int:
    bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    if (bits & 0x7FF0000000000000) == 0x7FF0000000000000 and (
        bits & 0x000FFFFFFFFFFFFF
    ) != 0:
        return 0xFFFFFFFFFFFFFFFF
    if (bits & 0x7FFFFFFFFFFFFFFF) == 0:
        bits = 0
    mask = 0xFFFFFFFFFFFFFFFF if (bits & 0x8000000000000000) else 0x8000000000000000
    return bits ^ mask


def _ref_sort_order(
    values: np.ndarray,
    valid: np.ndarray | None,
    payloads: np.ndarray,
    desc: bool,
    nulls_last: bool,
    is_f32: bool = False,
    is_f64: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(values)
    items = []
    for i in range(n):
        is_null = False if valid is None else (not bool(valid[i]))
        if is_null:
            null_rank = 1 if nulls_last else 0
            val_rank = 0
        else:
            null_rank = 0 if nulls_last else 1
            if is_f32:
                k = _float32_canon_key(float(values[i]))
            elif is_f64:
                k = _float64_canon_key(float(values[i]))
            else:
                k = int(values[i])
            val_rank = -k if desc else k
        items.append((null_rank, val_rank, i, is_null, values[i], int(payloads[i])))
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    out_vals = np.empty(n, dtype=values.dtype)
    out_valid = np.empty(n, dtype=np.bool_)
    out_pay = np.empty(n, dtype=np.uint32)
    for pos, item in enumerate(items):
        out_valid[pos] = not item[3]
        out_vals[pos] = 0 if item[3] else item[4]
        out_pay[pos] = item[5]
    return out_vals, out_valid, out_pay


@pytest.fixture(scope="module")
def tcr_lib():
    if not FAST_GPU_LIB.is_file():
        pytest.skip(f"libtqex_rocm_fast.so not built at {FAST_GPU_LIB}")
    lib = ctypes.CDLL(str(FAST_GPU_LIB))

    lib.tqex_tcr_primitives_abi_version_v1.argtypes = []
    lib.tqex_tcr_primitives_abi_version_v1.restype = ctypes.c_uint32

    lib.tqex_tcr_gather_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
    ]
    lib.tqex_tcr_gather_v1.restype = ctypes.c_int32

    lib.tqex_tcr_select_nonzero_v1.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    ]
    lib.tqex_tcr_select_nonzero_v1.restype = ctypes.c_int32

    lib.tqex_tcr_prefix_sum_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
    ]
    lib.tqex_tcr_prefix_sum_v1.restype = ctypes.c_int32

    lib.tqex_tcr_radix_sort_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tqex_tcr_radix_sort_v1.restype = ctypes.c_int32

    lib.tqex_tcr_merge_sort_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tqex_tcr_merge_sort_v1.restype = ctypes.c_int32

    return lib


@pytest.fixture()
def gpu(tcr_lib):
    rt_lib, backend = _find_loaded_gpu_runtime()
    rt = GpuRuntime(rt_lib, backend)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


def _make_col_view(
    *,
    dtype: int,
    row_count: int,
    data: int | None = None,
    offsets: int | None = None,
    lengths: int | None = None,
    valid_bits: int | None = None,
    byte_count: int = 0,
    has_nulls: int = 0,
    storage_kind: int = TQEX_TCR_STORAGE_FLAT,
) -> TqexTcrColumnView:
    v = TqexTcrColumnView()
    v.data = data
    v.offsets = offsets
    v.lengths = lengths
    v.valid_bits = valid_bits
    v.row_count = row_count
    v.byte_count = byte_count
    v.dtype = dtype
    v.storage_kind = storage_kind
    v.has_nulls = has_nulls
    return v


def test_abi_version_and_zero_libtorch_loaded(tcr_lib):
    assert tcr_lib.tqex_tcr_primitives_abi_version_v1() == 1
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "lib.tqex_tcr_primitives_abi_version_v1.restype = ctypes.c_uint32; "
        "assert lib.tqex_tcr_primitives_abi_version_v1() == 1; "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtqex_libtorch.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtqex_rocm_fast.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


FIXED_DTYPE_CASES = [
    (TQEX_TCR_I8, np.int8),
    (TQEX_TCR_I16, np.int16),
    (TQEX_TCR_I32, np.int32),
    (TQEX_TCR_I64, np.int64),
    (TQEX_TCR_U8, np.uint8),
    (TQEX_TCR_U16, np.uint16),
    (TQEX_TCR_U32, np.uint32),
    (TQEX_TCR_U64, np.uint64),
    (TQEX_TCR_F32, np.float32),
    (TQEX_TCR_F64, np.float64),
    (TQEX_TCR_BOOL, np.uint8),
]


@pytest.mark.parametrize("tcr_dtype,np_dtype", FIXED_DTYPE_CASES)
def test_gather_fixed_all_dtypes(tcr_lib, gpu, tcr_dtype, np_dtype):
    rng = np.random.default_rng(100 + tcr_dtype)
    for src_n, out_n in [(0, 0), (1, 1), (17, 65), (2048, 100_003)]:
        if tcr_dtype == TQEX_TCR_BOOL:
            src_arr = rng.integers(0, 2, size=src_n, dtype=np.uint8)
        elif np.issubdtype(np_dtype, np.floating):
            src_arr = rng.normal(size=src_n).astype(np_dtype)
        else:
            info = np.iinfo(np_dtype)
            lo = max(int(info.min), -(1 << 30))
            hi = min(int(info.max), (1 << 30))
            src_arr = rng.integers(lo, hi, size=src_n, dtype=np_dtype)
            if src_n >= 2:
                src_arr[0] = info.min
                src_arr[1] = info.max

        idx_arr = (
            rng.integers(0, src_n, size=out_n, dtype=np.int32)
            if out_n > 0
            else np.empty(0, dtype=np.int32)
        )

        d_src = gpu.upload(src_arr) if src_n > 0 else 0
        d_idx = gpu.upload(idx_arr) if out_n > 0 else 0
        d_dst = gpu.alloc(max(1, out_n * np.dtype(np_dtype).itemsize), fill_byte=0xAA)
        num_words = (out_n + 63) // 64
        d_valid = gpu.alloc(max(1, num_words * 8), fill_byte=0x55) if num_words > 0 else 0

        src_v = _make_col_view(dtype=tcr_dtype, row_count=src_n, data=d_src or None)
        dst_v = _make_col_view(
            dtype=tcr_dtype,
            row_count=0,
            data=d_dst if out_n > 0 else None,
            valid_bits=d_valid or None,
        )

        rc = tcr_lib.tqex_tcr_gather_v1(
            ctypes.byref(src_v),
            ctypes.c_void_p(d_idx),
            out_n,
            0,
            ctypes.byref(dst_v),
            0,
        )
        assert rc == TQEX_TCR_OK
        assert dst_v.row_count == out_n
        assert dst_v.has_nulls == 0

        if out_n > 0:
            got = gpu.download(d_dst, out_n, np_dtype)
            expected = src_arr[idx_arr]
            np.testing.assert_array_equal(got, expected)
            got_words = gpu.download(d_valid, num_words, np.uint64)
            got_valid = _unpack_valid_bits(got_words, out_n)
            assert bool(np.all(got_valid))
            # Verify tail bits beyond out_n are strictly zeroed.
            tail = out_n & 63
            if tail != 0:
                assert (int(got_words[-1]) >> tail) == 0


def test_gather_or_null_sentinels_and_source_bitmask(tcr_lib, gpu):
    rng = np.random.default_rng(42)
    src_n = 1024
    out_n = 100_005
    src_arr = rng.integers(-10_000_000, 10_000_000, size=src_n, dtype=np.int64)
    src_valid = rng.random(src_n) > 0.2
    src_words = _pack_valid_bits(src_valid)

    # Mix valid indices, negative sentinels, and >= src_n OOB indices.
    idx_arr = rng.integers(-64, src_n + 64, size=out_n, dtype=np.int32)
    idx_arr[0] = -1
    idx_arr[63] = src_n
    idx_arr[64] = -999999

    d_src = gpu.upload(src_arr)
    d_src_valid = gpu.upload(src_words)
    d_idx = gpu.upload(idx_arr)
    d_dst = gpu.alloc(out_n * 8, fill_byte=0xFF)
    out_words = (out_n + 63) // 64
    d_dst_valid = gpu.alloc(out_words * 8, fill_byte=0xFF)

    src_v = _make_col_view(
        dtype=TQEX_TCR_I64,
        row_count=src_n,
        data=d_src,
        valid_bits=d_src_valid,
        has_nulls=1,
    )
    dst_v = _make_col_view(
        dtype=TQEX_TCR_I64,
        row_count=0,
        data=d_dst,
        valid_bits=d_dst_valid,
    )

    # Strict mode rejects out-of-bounds/negative indices cleanly.
    rc_strict = tcr_lib.tqex_tcr_gather_v1(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 0, ctypes.byref(dst_v), 0
    )
    assert rc_strict == TQEX_TCR_ERR_EMPTY_OR_BOUNDS

    # gather_or_null turns negative/OOB/source-NULL rows into NULL + 0 value.
    rc = tcr_lib.tqex_tcr_gather_v1(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
    )
    assert rc == TQEX_TCR_OK
    assert dst_v.row_count == out_n
    assert dst_v.has_nulls == 1

    got_vals = gpu.download(d_dst, out_n, np.int64)
    got_words = gpu.download(d_dst_valid, out_words, np.uint64)
    got_valid = _unpack_valid_bits(got_words, out_n)

    in_bounds = (idx_arr >= 0) & (idx_arr < src_n)
    safe_idx = np.where(in_bounds, idx_arr, 0)
    exp_valid = in_bounds & src_valid[safe_idx]
    exp_vals = np.where(exp_valid, src_arr[safe_idx], 0)

    np.testing.assert_array_equal(got_valid, exp_valid)
    np.testing.assert_array_equal(got_vals, exp_vals)
    assert (int(got_words[-1]) >> (out_n & 63)) == 0

    # Empty source with allow_null_sentinel=1 yields all-NULL output.
    empty_src = _make_col_view(dtype=TQEX_TCR_I64, row_count=0, data=None)
    small_idx = np.array([-1, 0, 5], dtype=np.int32)
    d_small_idx = gpu.upload(small_idx)
    d_small_dst = gpu.alloc(3 * 8, fill_byte=0x77)
    d_small_vb = gpu.alloc(8, fill_byte=0xFF)
    small_dst = _make_col_view(
        dtype=TQEX_TCR_I64, row_count=0, data=d_small_dst, valid_bits=d_small_vb
    )
    rc_empty_src = tcr_lib.tqex_tcr_gather_v1(
        ctypes.byref(empty_src),
        ctypes.c_void_p(d_small_idx),
        3,
        1,
        ctypes.byref(small_dst),
        0,
    )
    assert rc_empty_src == TQEX_TCR_OK
    assert small_dst.row_count == 3
    assert small_dst.has_nulls == 1
    np.testing.assert_array_equal(gpu.download(d_small_dst, 3, np.int64), [0, 0, 0])
    assert int(gpu.download(d_small_vb, 1, np.uint64)[0]) == 0


def _build_varchar_buffers(strings: Iterable[str | None]):
    raw_list = list(strings)
    offsets = np.zeros(len(raw_list) + 1, dtype=np.uint32)
    lengths = np.zeros(len(raw_list), dtype=np.uint32)
    valid = np.zeros(len(raw_list), dtype=np.bool_)
    chunks: list[bytes] = []
    cur = 0
    for i, s in enumerate(raw_list):
        offsets[i] = cur
        if s is not None:
            b = s.encode("utf-8")
            chunks.append(b)
            lengths[i] = len(b)
            valid[i] = True
            cur += len(b)
    offsets[len(raw_list)] = cur
    char_bytes = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    return char_bytes, offsets, lengths, valid


@pytest.mark.parametrize("use_src_lengths", [False, True])
def test_gather_varchar_empty_null_utf8_and_large(tcr_lib, gpu, use_src_lengths):
    vocab = [
        "",
        "a",
        "alpha-beta",
        None,
        "utf8-\u00e9\u2603-\u4e2d\u6587",
        "x" * 137,
        "",
        None,
        "tenzza-native-tcr-string",
    ]
    chars, offsets, lengths, src_valid = _build_varchar_buffers(vocab)
    d_chars = gpu.upload(chars)
    d_off = gpu.upload(offsets)
    d_len = gpu.upload(lengths) if use_src_lengths else 0
    d_src_vb = gpu.upload(_pack_valid_bits(src_valid))

    src_v = _make_col_view(
        dtype=TQEX_TCR_VARCHAR,
        row_count=len(vocab),
        data=d_chars,
        offsets=d_off,
        lengths=d_len or None,
        valid_bits=d_src_vb,
        byte_count=int(chars.nbytes),
        has_nulls=1,
    )

    # 1. Empty gather (out_count == 0)
    d_empty_off = gpu.alloc(4, fill_byte=0xFF)
    dst_empty = _make_col_view(
        dtype=TQEX_TCR_VARCHAR, row_count=99, offsets=d_empty_off, byte_count=99
    )
    rc0 = tcr_lib.tqex_tcr_gather_v1(
        ctypes.byref(src_v), None, 0, 1, ctypes.byref(dst_empty), 0
    )
    assert rc0 == TQEX_TCR_OK
    assert dst_empty.row_count == 0
    assert dst_empty.byte_count == 0
    assert dst_empty.has_nulls == 0
    assert int(gpu.download(d_empty_off, 1, np.uint32)[0]) == 0

    # 2. Large gather (100,009 rows) with negative sentinels, empty strings, and source NULLs
    rng = np.random.default_rng(77 + int(use_src_lengths))
    out_n = 100_009
    idx_arr = rng.integers(-2, len(vocab) + 1, size=out_n, dtype=np.int32)
    idx_arr[0] = 0  # valid empty string
    idx_arr[1] = 3  # source NULL
    idx_arr[2] = -1  # negative sentinel
    idx_arr[3] = 4  # UTF-8 string

    expected_strings: list[str | None] = []
    total_exp_bytes = 0
    for idx in idx_arr:
        if idx < 0 or idx >= len(vocab) or vocab[int(idx)] is None:
            expected_strings.append(None)
        else:
            s = vocab[int(idx)]
            expected_strings.append(s)
            total_exp_bytes += len(s.encode("utf-8"))

    d_idx = gpu.upload(idx_arr)
    d_dst_chars = gpu.alloc(max(1, total_exp_bytes), fill_byte=0xCC)
    d_dst_off = gpu.alloc((out_n + 1) * 4, fill_byte=0xFF)
    d_dst_len = gpu.alloc(out_n * 4, fill_byte=0xFF)
    out_words = (out_n + 63) // 64
    d_dst_vb = gpu.alloc(out_words * 8, fill_byte=0xFF)

    dst_v = _make_col_view(
        dtype=TQEX_TCR_VARCHAR,
        row_count=0,
        data=d_dst_chars,
        offsets=d_dst_off,
        lengths=d_dst_len,
        valid_bits=d_dst_vb,
    )
    rc = tcr_lib.tqex_tcr_gather_v1(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
    )
    assert rc == TQEX_TCR_OK
    assert dst_v.row_count == out_n
    assert dst_v.byte_count == total_exp_bytes
    assert dst_v.has_nulls == 1

    got_off = gpu.download(d_dst_off, out_n + 1, np.uint32)
    got_len = gpu.download(d_dst_len, out_n, np.uint32)
    got_chars = gpu.download(d_dst_chars, total_exp_bytes, np.uint8).tobytes()
    got_vb = _unpack_valid_bits(gpu.download(d_dst_vb, out_words, np.uint64), out_n)

    exp_chars, exp_off, exp_len, exp_vb = _build_varchar_buffers(expected_strings)
    np.testing.assert_array_equal(got_off, exp_off)
    np.testing.assert_array_equal(got_len, exp_len)
    np.testing.assert_array_equal(got_vb, exp_vb)
    assert got_chars == exp_chars.tobytes()

    # Spot-check decoded strings at key indices.
    assert bool(got_vb[0]) and got_chars[got_off[0] : got_off[1]] == b""
    assert not bool(got_vb[1]) and got_off[1] == got_off[2]
    assert not bool(got_vb[2]) and got_off[2] == got_off[3]
    assert got_chars[got_off[3] : got_off[4]].decode("utf-8") == vocab[4]


def test_select_nonzero_flags_bitmask_and_combined(tcr_lib, gpu):
    # Empty input
    out_cnt = ctypes.c_uint64(12345)
    rc0 = tcr_lib.tqex_tcr_select_nonzero_v1(None, None, 0, None, ctypes.byref(out_cnt), 0)
    assert rc0 == TQEX_TCR_OK
    assert out_cnt.value == 0

    # Single element: 0 and nonzero (255)
    for flag_val in (0, 255):
        d_f = gpu.upload(np.array([flag_val], dtype=np.uint8))
        d_out = gpu.alloc(4)
        cnt = ctypes.c_uint64(99)
        rc = tcr_lib.tqex_tcr_select_nonzero_v1(
            ctypes.c_void_p(d_f), None, 1, ctypes.c_void_p(d_out), ctypes.byref(cnt), 0
        )
        assert rc == TQEX_TCR_OK
        assert cnt.value == (1 if flag_val else 0)
        if flag_val:
            assert int(gpu.download(d_out, 1, np.uint32)[0]) == 0

    # Large flags array (150,003 rows) with arbitrary nonzero byte values
    rng = np.random.default_rng(123)
    n = 150_003
    flags = np.where(rng.random(n) < 0.37, rng.integers(1, 256, size=n), 0).astype(np.uint8)
    d_flags = gpu.upload(flags)
    d_out = gpu.alloc(n * 4)
    cnt = ctypes.c_uint64(0)
    rc = tcr_lib.tqex_tcr_select_nonzero_v1(
        ctypes.c_void_p(d_flags), None, n, ctypes.c_void_p(d_out), ctypes.byref(cnt), 0
    )
    assert rc == TQEX_TCR_OK
    exp_f = np.flatnonzero(flags).astype(np.uint32)
    assert cnt.value == len(exp_f)
    np.testing.assert_array_equal(gpu.download(d_out, cnt.value, np.uint32), exp_f)

    # Large LSB-first validity bitmask (150,003 rows)
    mask_bool = rng.random(n) < 0.61
    mask_words = _pack_valid_bits(mask_bool)
    d_mask = gpu.upload(mask_words)
    cnt_m = ctypes.c_uint64(0)
    rc_m = tcr_lib.tqex_tcr_select_nonzero_v1(
        None, ctypes.c_void_p(d_mask), n, ctypes.c_void_p(d_out), ctypes.byref(cnt_m), 0
    )
    assert rc_m == TQEX_TCR_OK
    exp_m = np.flatnonzero(mask_bool).astype(np.uint32)
    assert cnt_m.value == len(exp_m)
    np.testing.assert_array_equal(gpu.download(d_out, cnt_m.value, np.uint32), exp_m)

    # Combined flags AND bitmask
    cnt_both = ctypes.c_uint64(0)
    rc_both = tcr_lib.tqex_tcr_select_nonzero_v1(
        ctypes.c_void_p(d_flags),
        ctypes.c_void_p(d_mask),
        n,
        ctypes.c_void_p(d_out),
        ctypes.byref(cnt_both),
        0,
    )
    assert rc_both == TQEX_TCR_OK
    exp_both = np.flatnonzero((flags != 0) & mask_bool).astype(np.uint32)
    assert cnt_both.value == len(exp_both)
    np.testing.assert_array_equal(gpu.download(d_out, cnt_both.value, np.uint32), exp_both)


PREFIX_DTYPE_CASES = [
    (TQEX_TCR_I32, np.int32),
    (TQEX_TCR_U32, np.uint32),
    (TQEX_TCR_I64, np.int64),
    (TQEX_TCR_U64, np.uint64),
    (TQEX_TCR_F64, np.float64),
]


@pytest.mark.parametrize("tcr_dtype,np_dtype", PREFIX_DTYPE_CASES)
@pytest.mark.parametrize("exclusive", [0, 1])
def test_prefix_sum_unsegmented_and_segmented(tcr_lib, gpu, tcr_dtype, np_dtype, exclusive):
    rng = np.random.default_rng(300 + tcr_dtype * 7 + exclusive)

    # Empty & single element
    for n in (0, 1):
        arr = np.array([7], dtype=np_dtype) if n == 1 else np.empty(0, dtype=np_dtype)
        d_src = gpu.upload(arr) if n > 0 else 0
        d_dst = gpu.alloc(max(1, n * np.dtype(np_dtype).itemsize), fill_byte=0xEE)
        src_v = _make_col_view(dtype=tcr_dtype, row_count=n, data=d_src or None)
        dst_v = _make_col_view(dtype=tcr_dtype, row_count=0, data=d_dst if n > 0 else None)
        rc = tcr_lib.tqex_tcr_prefix_sum_v1(
            ctypes.byref(src_v), None, exclusive, ctypes.byref(dst_v), 0
        )
        assert rc == TQEX_TCR_OK
        assert dst_v.row_count == n
        if n == 1:
            got = gpu.download(d_dst, 1, np_dtype)
            assert got[0] == (0 if exclusive else 7)

    # Large unsegmented (120,003 rows)
    n = 120_003
    if np.issubdtype(np_dtype, np.floating):
        src_arr = rng.integers(-50, 51, size=n).astype(np_dtype) * 0.25
    elif np.issubdtype(np_dtype, np.signedinteger):
        src_arr = rng.integers(-100, 101, size=n, dtype=np_dtype)
    else:
        src_arr = rng.integers(0, 100, size=n, dtype=np_dtype)

    d_src = gpu.upload(src_arr)
    d_dst = gpu.alloc(n * np.dtype(np_dtype).itemsize)
    src_v = _make_col_view(dtype=tcr_dtype, row_count=n, data=d_src)
    dst_v = _make_col_view(dtype=tcr_dtype, row_count=0, data=d_dst)
    rc = tcr_lib.tqex_tcr_prefix_sum_v1(
        ctypes.byref(src_v), None, exclusive, ctypes.byref(dst_v), 0
    )
    assert rc == TQEX_TCR_OK
    assert dst_v.row_count == n
    got = gpu.download(d_dst, n, np_dtype)
    inc = np.cumsum(src_arr, dtype=np_dtype)
    exp = np.concatenate([np.zeros(1, dtype=np_dtype), inc[:-1]]) if exclusive else inc
    if np.issubdtype(np_dtype, np.floating):
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_array_equal(got, exp)

    # Large segmented scan (> 500 segments to catch any 8-bit segment-id wraparound)
    heads = np.zeros(n, dtype=np.uint8)
    seg_starts = np.linspace(0, n - 1, num=613, dtype=np.int64)
    heads[seg_starts] = 1
    heads[seg_starts[1::3]] = 5  # nonzero byte values other than 1
    # Also test nullable masking: NULL rows carry large sentinel values that must contribute 0
    valid_bool = rng.random(n) > 0.15
    src_masked_in = src_arr.copy()
    src_masked_in[~valid_bool] = 9999

    d_src_m = gpu.upload(src_masked_in)
    d_vb_in = gpu.upload(_pack_valid_bits(valid_bool))
    d_vb_out = gpu.alloc(((n + 63) // 64) * 8, fill_byte=0xFF)
    d_heads = gpu.upload(heads)
    src_mv = _make_col_view(
        dtype=tcr_dtype, row_count=n, data=d_src_m, valid_bits=d_vb_in, has_nulls=0
    )
    dst_mv = _make_col_view(
        dtype=tcr_dtype, row_count=0, data=d_dst, valid_bits=d_vb_out
    )
    rc_seg = tcr_lib.tqex_tcr_prefix_sum_v1(
        ctypes.byref(src_mv), ctypes.c_void_p(d_heads), exclusive, ctypes.byref(dst_mv), 0
    )
    assert rc_seg == TQEX_TCR_OK
    assert dst_mv.row_count == n
    assert dst_mv.has_nulls == 1

    got_seg = gpu.download(d_dst, n, np_dtype)
    eff = np.where(valid_bool, src_masked_in, np_dtype(0))
    exp_seg = np.empty(n, dtype=np_dtype)
    starts_list = list(np.flatnonzero(heads != 0))
    if not starts_list or starts_list[0] != 0:
        starts_list = [0] + starts_list
    starts_list.append(n)
    for s, e in zip(starts_list[:-1], starts_list[1:]):
        chunk_inc = np.cumsum(eff[s:e], dtype=np_dtype)
        if exclusive:
            exp_seg[s:e] = np.concatenate([np.zeros(1, dtype=np_dtype), chunk_inc[:-1]])
        else:
            exp_seg[s:e] = chunk_inc
    if np.issubdtype(np_dtype, np.floating):
        np.testing.assert_allclose(got_seg, exp_seg, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_array_equal(got_seg, exp_seg)
    got_vb_out = _unpack_valid_bits(
        gpu.download(d_vb_out, (n + 63) // 64, np.uint64), n
    )
    np.testing.assert_array_equal(got_vb_out, valid_bool)


SORT_DTYPE_CASES = [
    (TQEX_TCR_I32, np.int32),
    (TQEX_TCR_U32, np.uint32),
    (TQEX_TCR_I64, np.int64),
    (TQEX_TCR_U64, np.uint64),
    (TQEX_TCR_F32, np.float32),
    (TQEX_TCR_F64, np.float64),
]

ORDER_FLAG_CASES = [
    (TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST, False, False),
    (TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_LAST, False, True),
    (TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_FIRST, True, False),
    (TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_LAST, True, True),
]


def _make_special_sort_inputs(tcr_dtype: int, np_dtype) -> tuple[np.ndarray, np.ndarray]:
    if tcr_dtype == TQEX_TCR_F32:
        qnan_pos = np.frombuffer(struct.pack("<I", 0x7FC00000), dtype=np.float32)[0]
        qnan_neg = np.frombuffer(struct.pack("<I", 0xFFC01234), dtype=np.float32)[0]
        vals = np.array(
            [
                np.float32(3.5),
                qnan_pos,
                np.float32(-0.0),
                np.float32(np.inf),
                np.float32(-np.inf),
                np.float32(0.0),
                np.float32(-1.25),
                qnan_neg,
                np.float32(999.0),  # NULL lane
                np.float32(-0.0),
                np.float32(0.0),
                np.float32(-999.0),  # NULL lane
                np.float32(np.finfo(np.float32).smallest_subnormal),
                np.float32(-np.finfo(np.float32).smallest_subnormal),
            ],
            dtype=np.float32,
        )
        valid = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1], dtype=np.bool_)
        return vals, valid
    if tcr_dtype == TQEX_TCR_F64:
        qnan_pos = np.frombuffer(struct.pack("<Q", 0x7FF8000000000000), dtype=np.float64)[0]
        qnan_neg = np.frombuffer(struct.pack("<Q", 0xFFF800000000ABCD), dtype=np.float64)[0]
        vals = np.array(
            [
                np.float64(1e300),
                qnan_pos,
                np.float64(-0.0),
                np.float64(np.inf),
                np.float64(-np.inf),
                np.float64(0.0),
                np.float64(-1e300),
                qnan_neg,
                np.float64(42.0),  # NULL lane
                np.float64(-0.0),
                np.float64(0.0),
                np.float64(-42.0),  # NULL lane
                np.float64(np.finfo(np.float64).smallest_subnormal),
                np.float64(-np.finfo(np.float64).smallest_subnormal),
            ],
            dtype=np.float64,
        )
        valid = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1], dtype=np.bool_)
        return vals, valid

    info = np.iinfo(np_dtype)
    if np.issubdtype(np_dtype, np.signedinteger):
        vals = np.array(
            [0, info.max, -1, info.min, 42, -42, 0, 777, -1, info.max, info.min, 888],
            dtype=np_dtype,
        )
    else:
        vals = np.array(
            [0, info.max, 1, 42, 0, info.max, 100, 777, 1, 42, info.max - 1, 888],
            dtype=np_dtype,
        )
    valid = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0], dtype=np.bool_)
    return vals, valid


def _assert_sorted_equal(
    got_vals: np.ndarray,
    exp_vals: np.ndarray,
    got_valid: np.ndarray,
    exp_valid: np.ndarray,
    got_pay: np.ndarray | None,
    exp_pay: np.ndarray | None,
    is_float: bool,
) -> None:
    np.testing.assert_array_equal(got_valid, exp_valid)
    if got_pay is not None and exp_pay is not None:
        np.testing.assert_array_equal(got_pay, exp_pay)
    if is_float:
        for i in range(len(exp_vals)):
            if not exp_valid[i]:
                assert got_vals[i] == 0.0
            elif math.isnan(float(exp_vals[i])):
                assert math.isnan(float(got_vals[i]))
            else:
                assert float(got_vals[i]) == float(exp_vals[i])
    else:
        np.testing.assert_array_equal(got_vals, exp_vals)


@pytest.mark.parametrize("algo", ["radix", "merge"])
@pytest.mark.parametrize("tcr_dtype,np_dtype", SORT_DTYPE_CASES)
@pytest.mark.parametrize("order_flags,desc,nulls_last", ORDER_FLAG_CASES)
def test_sort_special_values_and_null_ordering(
    tcr_lib, gpu, algo, tcr_dtype, np_dtype, order_flags, desc, nulls_last
):
    sort_fn = (
        tcr_lib.tqex_tcr_radix_sort_v1 if algo == "radix" else tcr_lib.tqex_tcr_merge_sort_v1
    )
    vals, valid = _make_special_sort_inputs(tcr_dtype, np_dtype)
    n = len(vals)
    payloads = (np.arange(n, dtype=np.uint32) * 10 + 7).astype(np.uint32)
    is_f32 = tcr_dtype == TQEX_TCR_F32
    is_f64 = tcr_dtype == TQEX_TCR_F64

    exp_vals, exp_valid, exp_pay = _ref_sort_order(
        vals, valid, payloads, desc=desc, nulls_last=nulls_last, is_f32=is_f32, is_f64=is_f64
    )

    d_k_in = gpu.upload(vals)
    d_vb_in = gpu.upload(_pack_valid_bits(valid))
    d_v_in = gpu.upload(payloads)
    d_k_out = gpu.alloc(vals.nbytes, fill_byte=0xAA)
    num_words = (n + 63) // 64
    d_vb_out = gpu.alloc(num_words * 8, fill_byte=0x55)
    d_v_out = gpu.alloc(payloads.nbytes, fill_byte=0xCC)

    k_in = _make_col_view(
        dtype=tcr_dtype, row_count=n, data=d_k_in, valid_bits=d_vb_in, has_nulls=1
    )
    k_out = _make_col_view(
        dtype=tcr_dtype, row_count=0, data=d_k_out, valid_bits=d_vb_out
    )

    rc = sort_fn(
        ctypes.byref(k_in),
        ctypes.c_void_p(d_v_in),
        order_flags,
        ctypes.byref(k_out),
        ctypes.c_void_p(d_v_out),
        0,
    )
    assert rc == TQEX_TCR_OK
    assert k_out.row_count == n
    assert k_out.has_nulls == 1

    got_vals = gpu.download(d_k_out, n, np_dtype)
    got_words = gpu.download(d_vb_out, num_words, np.uint64)
    got_valid = _unpack_valid_bits(got_words, n)
    got_pay = gpu.download(d_v_out, n, np.uint32)
    _assert_sorted_equal(
        got_vals, exp_vals, got_valid, exp_valid, got_pay, exp_pay, is_f32 or is_f64
    )

    # Also test implicit argsort (d_vals_in = None, d_vals_out != None)
    _, _, exp_idx = _ref_sort_order(
        vals,
        valid,
        np.arange(n, dtype=np.uint32),
        desc=desc,
        nulls_last=nulls_last,
        is_f32=is_f32,
        is_f64=is_f64,
    )
    rc_arg = sort_fn(
        ctypes.byref(k_in),
        None,
        order_flags,
        ctypes.byref(k_out),
        ctypes.c_void_p(d_v_out),
        0,
    )
    assert rc_arg == TQEX_TCR_OK
    np.testing.assert_array_equal(gpu.download(d_v_out, n, np.uint32), exp_idx)

    # Keys-only mode (d_vals_in = None, d_vals_out = None) + in-place aliasing
    d_k_ip = gpu.upload(vals)
    d_vb_ip = gpu.upload(_pack_valid_bits(valid))
    k_ip_in = _make_col_view(
        dtype=tcr_dtype, row_count=n, data=d_k_ip, valid_bits=d_vb_ip, has_nulls=1
    )
    k_ip_out = _make_col_view(
        dtype=tcr_dtype, row_count=0, data=d_k_ip, valid_bits=d_vb_ip
    )
    rc_ip = sort_fn(ctypes.byref(k_ip_in), None, order_flags, ctypes.byref(k_ip_out), None, 0)
    assert rc_ip == TQEX_TCR_OK
    _assert_sorted_equal(
        gpu.download(d_k_ip, n, np_dtype),
        exp_vals,
        _unpack_valid_bits(gpu.download(d_vb_ip, num_words, np.uint64), n),
        exp_valid,
        None,
        None,
        is_f32 or is_f64,
    )


@pytest.mark.parametrize("algo", ["radix", "merge"])
def test_sort_empty_single_all_null_and_no_null(tcr_lib, gpu, algo):
    sort_fn = (
        tcr_lib.tqex_tcr_radix_sort_v1 if algo == "radix" else tcr_lib.tqex_tcr_merge_sort_v1
    )

    # Empty
    k_in = _make_col_view(dtype=TQEX_TCR_I64, row_count=0)
    k_out = _make_col_view(dtype=TQEX_TCR_I64, row_count=99, has_nulls=1)
    assert sort_fn(ctypes.byref(k_in), None, 0, ctypes.byref(k_out), None, 0) == TQEX_TCR_OK
    assert k_out.row_count == 0
    assert k_out.has_nulls == 0

    # Single element
    d_k1 = gpu.upload(np.array([-42], dtype=np.int64))
    d_o1 = gpu.alloc(8)
    d_v1 = gpu.alloc(4)
    k1_in = _make_col_view(dtype=TQEX_TCR_I64, row_count=1, data=d_k1)
    k1_out = _make_col_view(dtype=TQEX_TCR_I64, row_count=0, data=d_o1)
    assert (
        sort_fn(
            ctypes.byref(k1_in),
            None,
            TQEX_TCR_ORDER_DESC,
            ctypes.byref(k1_out),
            ctypes.c_void_p(d_v1),
            0,
        )
        == TQEX_TCR_OK
    )
    assert int(gpu.download(d_o1, 1, np.int64)[0]) == -42
    assert int(gpu.download(d_v1, 1, np.uint32)[0]) == 0

    # All NULLs
    n = 131
    d_ka = gpu.upload(np.arange(n, dtype=np.int64))
    d_vba = gpu.upload(np.zeros((n + 63) // 64, dtype=np.uint64))
    d_va = gpu.upload(np.arange(1000, 1000 + n, dtype=np.uint32))
    d_koa = gpu.alloc(n * 8, fill_byte=0xFF)
    d_vboa = gpu.alloc(((n + 63) // 64) * 8, fill_byte=0xFF)
    d_voa = gpu.alloc(n * 4)
    ka_in = _make_col_view(dtype=TQEX_TCR_I64, row_count=n, data=d_ka, valid_bits=d_vba)
    ka_out = _make_col_view(dtype=TQEX_TCR_I64, row_count=0, data=d_koa, valid_bits=d_vboa)
    assert (
        sort_fn(
            ctypes.byref(ka_in),
            ctypes.c_void_p(d_va),
            TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_LAST,
            ctypes.byref(ka_out),
            ctypes.c_void_p(d_voa),
            0,
        )
        == TQEX_TCR_OK
    )
    assert ka_out.has_nulls == 1
    np.testing.assert_array_equal(gpu.download(d_koa, n, np.int64), np.zeros(n, dtype=np.int64))
    np.testing.assert_array_equal(
        gpu.download(d_voa, n, np.uint32), np.arange(1000, 1000 + n, dtype=np.uint32)
    )
    assert not bool(np.any(_unpack_valid_bits(gpu.download(d_vboa, (n + 63) // 64, np.uint64), n)))

    # Bitmask present but ALL valid (no NULLs)
    d_vball = gpu.upload(_pack_valid_bits(np.ones(n, dtype=np.bool_)))
    kall_in = _make_col_view(dtype=TQEX_TCR_I64, row_count=n, data=d_ka, valid_bits=d_vball)
    kall_out = _make_col_view(dtype=TQEX_TCR_I64, row_count=0, data=d_koa, valid_bits=d_vboa)
    assert (
        sort_fn(
            ctypes.byref(kall_in),
            None,
            TQEX_TCR_ORDER_DESC,
            ctypes.byref(kall_out),
            None,
            0,
        )
        == TQEX_TCR_OK
    )
    assert kall_out.has_nulls == 0
    np.testing.assert_array_equal(
        gpu.download(d_koa, n, np.int64), np.arange(n - 1, -1, -1, dtype=np.int64)
    )
    assert bool(np.all(_unpack_valid_bits(gpu.download(d_vboa, (n + 63) // 64, np.uint64), n)))


@pytest.mark.parametrize("order_flags,desc,nulls_last", ORDER_FLAG_CASES)
def test_radix_and_merge_sort_agree_large_f64(tcr_lib, gpu, order_flags, desc, nulls_last):
    rng = np.random.default_rng(900 + order_flags)
    n = 110_007
    vals = rng.normal(scale=1e5, size=n).astype(np.float64)
    # Inject special values and duplicate values across the array.
    vals[0:200] = np.nan
    vals[200:400] = np.inf
    vals[400:600] = -np.inf
    vals[600:900] = -0.0
    vals[900:1200] = 0.0
    vals[1200:2500] = 17.5
    rng.shuffle(vals)
    valid = rng.random(n) > 0.12
    payloads = np.arange(n, dtype=np.uint32)

    d_k_in = gpu.upload(vals)
    d_vb_in = gpu.upload(_pack_valid_bits(valid))
    d_v_in = gpu.upload(payloads)

    num_words = (n + 63) // 64
    d_rk = gpu.alloc(vals.nbytes)
    d_rvb = gpu.alloc(num_words * 8)
    d_rv = gpu.alloc(payloads.nbytes)
    d_mk = gpu.alloc(vals.nbytes)
    d_mvb = gpu.alloc(num_words * 8)
    d_mv = gpu.alloc(payloads.nbytes)

    k_in = _make_col_view(
        dtype=TQEX_TCR_F64, row_count=n, data=d_k_in, valid_bits=d_vb_in, has_nulls=1
    )
    rk_out = _make_col_view(dtype=TQEX_TCR_F64, row_count=0, data=d_rk, valid_bits=d_rvb)
    mk_out = _make_col_view(dtype=TQEX_TCR_F64, row_count=0, data=d_mk, valid_bits=d_mvb)

    rc_r = tcr_lib.tqex_tcr_radix_sort_v1(
        ctypes.byref(k_in),
        ctypes.c_void_p(d_v_in),
        order_flags,
        ctypes.byref(rk_out),
        ctypes.c_void_p(d_rv),
        0,
    )
    rc_m = tcr_lib.tqex_tcr_merge_sort_v1(
        ctypes.byref(k_in),
        ctypes.c_void_p(d_v_in),
        order_flags,
        ctypes.byref(mk_out),
        ctypes.c_void_p(d_mv),
        0,
    )
    assert rc_r == TQEX_TCR_OK
    assert rc_m == TQEX_TCR_OK
    assert rk_out.row_count == n and mk_out.row_count == n
    assert rk_out.has_nulls == 1 and mk_out.has_nulls == 1

    r_pay = gpu.download(d_rv, n, np.uint32)
    m_pay = gpu.download(d_mv, n, np.uint32)
    r_vb = _unpack_valid_bits(gpu.download(d_rvb, num_words, np.uint64), n)
    m_vb = _unpack_valid_bits(gpu.download(d_mvb, num_words, np.uint64), n)
    r_keys = gpu.download(d_rk, n, np.float64)
    m_keys = gpu.download(d_mk, n, np.float64)

    # Both sorts must produce identical stable permutation and validity bitmask.
    np.testing.assert_array_equal(r_pay, m_pay)
    np.testing.assert_array_equal(r_vb, m_vb)

    # Verify monotonicity of non-null region under canonical float64 ordering.
    n_null = int(np.sum(~valid))
    n_valid = n - n_null
    if nulls_last:
        assert bool(np.all(r_vb[:n_valid])) and not bool(np.any(r_vb[n_valid:]))
        non_null_keys = r_keys[:n_valid]
        non_null_mkeys = m_keys[:n_valid]
    else:
        assert not bool(np.any(r_vb[:n_null])) and bool(np.all(r_vb[n_null:]))
        non_null_keys = r_keys[n_null:]
        non_null_mkeys = m_keys[n_null:]

    assert np.array_equal(np.isnan(non_null_keys), np.isnan(non_null_mkeys))
    finite_mask = ~np.isnan(non_null_keys)
    np.testing.assert_array_equal(non_null_keys[finite_mask], non_null_mkeys[finite_mask])

    # Vectorized canonical key ordering check across all 96K+ non-null rows.
    bits = non_null_keys.view(np.uint64)
    is_nan = ((bits & np.uint64(0x7FF0000000000000)) == np.uint64(0x7FF0000000000000)) & (
        (bits & np.uint64(0x000FFFFFFFFFFFFF)) != np.uint64(0)
    )
    bits_norm = np.where((bits & np.uint64(0x7FFFFFFFFFFFFFFF)) == 0, np.uint64(0), bits)
    sign_mask = np.where(
        (bits_norm & np.uint64(0x8000000000000000)) != 0,
        np.uint64(0xFFFFFFFFFFFFFFFF),
        np.uint64(0x8000000000000000),
    )
    canon = np.where(is_nan, np.uint64(0xFFFFFFFFFFFFFFFF), bits_norm ^ sign_mask)
    if desc:
        assert bool(np.all(canon[:-1] >= canon[1:]))
    else:
        assert bool(np.all(canon[:-1] <= canon[1:]))


def test_invalid_args_fail_closed(tcr_lib, gpu):
    d_buf = gpu.alloc(64)
    d_idx = gpu.upload(np.array([0, 1], dtype=np.int32))
    v_i32 = _make_col_view(dtype=TQEX_TCR_I32, row_count=2, data=d_buf)
    v_i64 = _make_col_view(dtype=TQEX_TCR_I64, row_count=2, data=d_buf)
    v_i128 = _make_col_view(dtype=TQEX_TCR_I128, row_count=2, data=d_buf)
    v_i8 = _make_col_view(dtype=TQEX_TCR_I8, row_count=2, data=d_buf)
    v_nonflat = _make_col_view(
        dtype=TQEX_TCR_I32,
        row_count=2,
        data=d_buf,
        storage_kind=TQEX_TCR_STORAGE_FIXED_COMP_REF,
    )

    # Gather fail-closed checks
    assert tcr_lib.tqex_tcr_gather_v1(None, ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i32), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_gather_v1(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, None, 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_gather_v1(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i64), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_gather_v1(ctypes.byref(v_i128), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i128), 0) == TQEX_TCR_ERR_UNSUPPORTED_DTYPE
    assert tcr_lib.tqex_tcr_gather_v1(ctypes.byref(v_nonflat), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i32), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_gather_v1(ctypes.byref(v_i32), None, 2, 0, ctypes.byref(v_i32), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_gather_v1(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i32), -1) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_gather_v1(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i32), 999) == TQEX_TCR_ERR_INVALID_ARG

    # Select nonzero fail-closed checks
    cnt = ctypes.c_uint64(0)
    assert tcr_lib.tqex_tcr_select_nonzero_v1(ctypes.c_void_p(d_buf), None, 2, ctypes.c_void_p(d_buf), None, 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_select_nonzero_v1(None, None, 2, ctypes.c_void_p(d_buf), ctypes.byref(cnt), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_select_nonzero_v1(ctypes.c_void_p(d_buf), None, 2, None, ctypes.byref(cnt), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_select_nonzero_v1(ctypes.c_void_p(d_buf), None, 2, ctypes.c_void_p(d_buf), ctypes.byref(cnt), -1) == TQEX_TCR_ERR_INVALID_ARG

    # Prefix sum fail-closed checks
    assert tcr_lib.tqex_tcr_prefix_sum_v1(None, None, 0, ctypes.byref(v_i32), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_prefix_sum_v1(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i64), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_prefix_sum_v1(ctypes.byref(v_i8), None, 0, ctypes.byref(v_i8), 0) == TQEX_TCR_ERR_UNSUPPORTED_DTYPE
    assert tcr_lib.tqex_tcr_prefix_sum_v1(ctypes.byref(v_nonflat), None, 0, ctypes.byref(v_i32), 0) == TQEX_TCR_ERR_INVALID_ARG
    assert tcr_lib.tqex_tcr_prefix_sum_v1(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i32), -1) == TQEX_TCR_ERR_INVALID_ARG

    # Radix & merge sort fail-closed checks
    for sort_fn in (tcr_lib.tqex_tcr_radix_sort_v1, tcr_lib.tqex_tcr_merge_sort_v1):
        assert sort_fn(None, None, 0, ctypes.byref(v_i32), None, 0) == TQEX_TCR_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i64), None, 0) == TQEX_TCR_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i8), None, 0, ctypes.byref(v_i8), None, 0) == TQEX_TCR_ERR_UNSUPPORTED_DTYPE
        assert sort_fn(ctypes.byref(v_i32), ctypes.c_void_p(d_buf), 0, ctypes.byref(v_i32), None, 0) == TQEX_TCR_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i32), None, 0x4, ctypes.byref(v_i32), None, 0) == TQEX_TCR_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_nonflat), None, 0, ctypes.byref(v_i32), None, 0) == TQEX_TCR_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i32), None, -1) == TQEX_TCR_ERR_INVALID_ARG
