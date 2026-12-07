# SPDX-License-Identifier: Apache-2.0
"""Pure ctypes zero-LibTorch tests for String Engine S3 (Base-257 Radix) & S5 (Bloom Top-K)."""

from __future__ import annotations

from collections import Counter
import ctypes
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# Status codes from native/include/tqex_string_engine_c_api.h
TQEX_STRING_OK = 0
TQEX_STRING_ERR_INVALID_ARG = -1
TQEX_STRING_ERR_UNSUPPORTED_OP = -2
TQEX_STRING_ERR_NON_BINARY_COLLATION = -3
TQEX_STRING_ERR_DEVICE_ALLOC = -4
TQEX_STRING_ERR_KERNEL_LAUNCH = -5
TQEX_STRING_ERR_BUFFER_TOO_SMALL = -6

# DType & storage enums from native/include/tqex_tcr_primitives_c_api.h
TQEX_TCR_I64 = 3
TQEX_TCR_VARCHAR = 11
TQEX_TCR_STORAGE_FLAT = 0
TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF = 2

MEMCPY_H2D = 1
MEMCPY_D2H = 2

RADIX_257 = 257
RADIX_BYTES = 7
MAX_RADIX257_KEY = RADIX_257**RADIX_BYTES - 1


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


class TqexStringBloomTopKResult(ctypes.Structure):
    _fields_ = [
        ("h_winner_row_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("h_winner_counts", ctypes.POINTER(ctypes.c_uint64)),
        ("capacity", ctypes.c_uint32),
        ("out_count", ctypes.c_uint32),
        ("limit_k", ctypes.c_uint32),
        ("offset_m", ctypes.c_uint32),
    ]


assert ctypes.sizeof(TqexTcrColumnView) == 88
assert ctypes.sizeof(TqexStringBloomTopKResult) == 32


def _find_loaded_gpu_runtime() -> tuple[ctypes.CDLL, str]:
    """Bind to the exact GPU runtime shared library mapped by libtqex_rocm_fast.so."""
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


def _pack_bitmask(bools: np.ndarray) -> np.ndarray:
    arr = np.asarray(bools, dtype=np.bool_)
    n = len(arr)
    num_words = (n + 63) // 64
    if num_words == 0:
        return np.zeros(0, dtype=np.uint64)
    padded = np.zeros(num_words * 64, dtype=np.uint8)
    padded[:n] = arr.astype(np.uint8)
    packed_bytes = np.packbits(padded, bitorder="little")
    return packed_bytes.view(np.uint64).copy()


def _upload_varchar_col(
    gpu: GpuRuntime,
    rows: list[bytes | None],
    *,
    pass_lengths: bool = True,
    force_null_data_when_empty: bool = False,
) -> tuple[TqexTcrColumnView, list[bytes | None]]:
    n = len(rows)
    offsets = np.empty(n + 1, dtype=np.uint32)
    lengths = np.empty(n, dtype=np.uint32)
    valid = np.empty(n, dtype=np.bool_)
    chunks: list[bytes] = []
    pos = 0
    has_nulls = False
    for i, item in enumerate(rows):
        offsets[i] = pos
        if item is None:
            valid[i] = False
            lengths[i] = 0
            has_nulls = True
        else:
            valid[i] = True
            lengths[i] = len(item)
            chunks.append(item)
            pos += len(item)
    offsets[n] = pos
    flat_bytes = b"".join(chunks)

    if pos > 0:
        d_data = gpu.upload(np.frombuffer(flat_bytes, dtype=np.uint8))
    elif force_null_data_when_empty:
        d_data = None
    else:
        d_data = gpu.alloc(1)
    d_offsets = gpu.upload(offsets) if n > 0 else None
    d_lengths = gpu.upload(lengths) if (pass_lengths and n > 0) else None
    d_valid = gpu.upload(_pack_bitmask(valid)) if has_nulls else None

    view = TqexTcrColumnView()
    view.data = d_data
    view.offsets = d_offsets
    view.lengths = d_lengths
    view.valid_bits = d_valid
    view.row_count = n
    view.byte_count = pos
    view.dtype = TQEX_TCR_VARCHAR
    view.storage_kind = TQEX_TCR_STORAGE_FLAT
    view.has_nulls = 1 if has_nulls else 0
    return view, rows


def _ref_radix257(b: bytes) -> int:
    key = 0
    for k in range(RADIX_BYTES):
        digit = (b[k] + 1) if k < len(b) else 0
        key = key * RADIX_257 + digit
    return key


def _ref_prefix64(b: bytes) -> int:
    pfx = 0
    for k in range(min(8, len(b))):
        pfx |= b[k] << (56 - 8 * k)
    return pfx


def _ref_compare(a: bytes | None, b: bytes | None) -> int:
    if a is None and b is None:
        return 0
    if a is None:
        return -1
    if b is None:
        return 1
    if a < b:
        return -1
    if a > b:
        return 1
    return 0


def _ref_bloom_topk(
    rows: list[bytes | None],
    filt: np.ndarray | None,
    limit_k: int,
    offset_m: int,
) -> list[tuple[bytes, int]]:
    cnt: Counter[bytes] = Counter()
    for i, val in enumerate(rows):
        if val is None:
            continue
        if filt is not None and not bool(filt[i]):
            continue
        cnt[val] += 1
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    if limit_k <= 0 or offset_m >= len(ranked):
        return []
    return ranked[offset_m : offset_m + limit_k]


@pytest.fixture(scope="module")
def str_lib():
    if not FAST_GPU_LIB.is_file():
        pytest.skip(f"libtqex_rocm_fast.so not built at {FAST_GPU_LIB}")
    lib = ctypes.CDLL(str(FAST_GPU_LIB))

    lib.tqex_string_radix257_keys_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tqex_string_radix257_keys_v1.restype = ctypes.c_int32

    lib.tqex_string_radix257_compare_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tqex_string_radix257_compare_v1.restype = ctypes.c_int32

    lib.tqex_string_bloom_topk_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.POINTER(TqexStringBloomTopKResult),
        ctypes.c_int32,
    ]
    lib.tqex_string_bloom_topk_v1.restype = ctypes.c_int32

    return lib


@pytest.fixture()
def gpu(str_lib):
    rt_lib, backend = _find_loaded_gpu_runtime()
    rt = GpuRuntime(rt_lib, backend)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


def test_zero_libtorch_subprocess_isolation(str_lib):
    """Ensure libtqex_rocm_fast.so exports S3 & S5 with zero LibTorch dependency."""
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "assert hasattr(lib, 'tqex_string_radix257_keys_v1'); "
        "assert hasattr(lib, 'tqex_string_radix257_compare_v1'); "
        "assert hasattr(lib, 'tqex_string_bloom_topk_v1'); "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtqex_libtorch.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtqex_rocm_fast.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


@pytest.mark.parametrize("pass_lengths", [True, False])
def test_s3_radix257_boundary_lengths_and_exact_flag(str_lib, gpu, pass_lengths):
    """Validate Base-257 keys, Prefix64, and h_all_exact_7byte_out across lengths 0..64."""
    short_rows: list[bytes | None] = [
        b"",
        b"a",
        b"abcdef",
        b"abcdefg",
        b"\xff" * 7,
        None,
        b"\x00",
        b"\x00" * 7,
    ]
    view_short, _ = _upload_varchar_col(gpu, short_rows, pass_lengths=pass_lengths)
    d_r257 = gpu.alloc(len(short_rows) * 8)
    d_pfx64 = gpu.alloc(len(short_rows) * 8)
    h_exact = ctypes.c_uint8(0)

    rc = str_lib.tqex_string_radix257_keys_v1(
        ctypes.byref(view_short),
        0,
        ctypes.c_void_p(d_r257),
        ctypes.c_void_p(d_pfx64),
        ctypes.byref(h_exact),
        0,
    )
    assert rc == TQEX_STRING_OK
    assert h_exact.value == 1

    got_r257 = gpu.download(d_r257, len(short_rows), np.uint64)
    got_pfx64 = gpu.download(d_pfx64, len(short_rows), np.uint64)
    for i, s in enumerate(short_rows):
        if s is None:
            assert int(got_r257[i]) == 0
            assert int(got_pfx64[i]) == 0
        else:
            exp_r = _ref_radix257(s)
            exp_p = _ref_prefix64(s)
            assert int(got_r257[i]) == exp_r
            assert int(got_pfx64[i]) == exp_p
            assert exp_r <= MAX_RADIX257_KEY < (1 << 63)

    # Now include boundary lengths 8, 9, and 64 -> h_all_exact_7byte_out must be 0.
    mixed_rows: list[bytes | None] = [
        b"",
        b"x",
        b"123456",
        b"1234567",
        b"12345678",
        b"123456789",
        bytes((i * 17) & 0xFF for i in range(64)),
        None,
    ]
    view_mixed, _ = _upload_varchar_col(gpu, mixed_rows, pass_lengths=pass_lengths)
    d_r257_m = gpu.alloc(len(mixed_rows) * 8)
    d_pfx64_m = gpu.alloc(len(mixed_rows) * 8)
    h_exact_m = ctypes.c_uint8(1)

    rc = str_lib.tqex_string_radix257_keys_v1(
        ctypes.byref(view_mixed),
        0,
        ctypes.c_void_p(d_r257_m),
        ctypes.c_void_p(d_pfx64_m),
        ctypes.byref(h_exact_m),
        0,
    )
    assert rc == TQEX_STRING_OK
    assert h_exact_m.value == 0

    got_r257_m = gpu.download(d_r257_m, len(mixed_rows), np.uint64)
    got_pfx64_m = gpu.download(d_pfx64_m, len(mixed_rows), np.uint64)
    for i, s in enumerate(mixed_rows):
        exp_r = 0 if s is None else _ref_radix257(s)
        exp_p = 0 if s is None else _ref_prefix64(s)
        assert int(got_r257_m[i]) == exp_r
        assert int(got_pfx64_m[i]) == exp_p

    # Optional d_prefix64_out_or_null == None must also succeed cleanly.
    h_exact_null_pfx = ctypes.c_uint8(1)
    rc = str_lib.tqex_string_radix257_keys_v1(
        ctypes.byref(view_mixed),
        0,
        ctypes.c_void_p(d_r257_m),
        None,
        ctypes.byref(h_exact_null_pfx),
        0,
    )
    assert rc == TQEX_STRING_OK
    assert h_exact_null_pfx.value == 0

    # Empty column (row_count == 0) must set h_all_exact_7byte_out = 1.
    empty_view, _ = _upload_varchar_col(gpu, [], pass_lengths=pass_lengths)
    h_exact_empty = ctypes.c_uint8(0)
    rc = str_lib.tqex_string_radix257_keys_v1(
        ctypes.byref(empty_view), 0, None, None, ctypes.byref(h_exact_empty), 0
    )
    assert rc == TQEX_STRING_OK
    assert h_exact_empty.value == 1

    # All-empty-string column with data == NULL and byte_count == 0.
    all_empty_view, _ = _upload_varchar_col(
        gpu, [b""] * 12, pass_lengths=pass_lengths, force_null_data_when_empty=True
    )
    d_r257_e = gpu.alloc(12 * 8, fill_byte=0xAA)
    h_exact_e = ctypes.c_uint8(0)
    rc = str_lib.tqex_string_radix257_keys_v1(
        ctypes.byref(all_empty_view), 0, ctypes.c_void_p(d_r257_e), None, ctypes.byref(h_exact_e), 0
    )
    assert rc == TQEX_STRING_OK
    assert h_exact_e.value == 1
    assert np.all(gpu.download(d_r257_e, 12, np.uint64) == 0)


def test_s3_radix257_embedded_nul_and_prefix64_monotonicity(str_lib, gpu):
    """Verify strict Base-257 order with embedded NUL bytes and Prefix64 monotonicity."""
    ordered_short: list[bytes] = [
        b"",
        b"\x00",
        b"\x00\x00",
        b"\x00\x00\x00",
        b"\x00\x00\x00\x00\x00\x00\x00",
        b"\x00\x00a",
        b"\x00a",
        b"\x00a\x00",
        b"\x01",
        b"a",
        b"a\x00",
        b"a\x00\x00",
        b"aa",
        b"ab",
        b"\x7f",
        b"\x80",
        b"\xfe",
        b"\xff",
        b"\xff\x00",
        b"\xff" * 7,
    ]
    assert ordered_short == sorted(ordered_short)
    view, _ = _upload_varchar_col(gpu, list(ordered_short))
    d_r257 = gpu.alloc(len(ordered_short) * 8)
    d_pfx64 = gpu.alloc(len(ordered_short) * 8)
    h_exact = ctypes.c_uint8(0)

    rc = str_lib.tqex_string_radix257_keys_v1(
        ctypes.byref(view), 0, ctypes.c_void_p(d_r257), ctypes.c_void_p(d_pfx64), ctypes.byref(h_exact), 0
    )
    assert rc == TQEX_STRING_OK
    assert h_exact.value == 1

    keys = gpu.download(d_r257, len(ordered_short), np.uint64)
    pfx = gpu.download(d_pfx64, len(ordered_short), np.uint64)
    for i in range(len(ordered_short) - 1):
        assert int(keys[i]) < int(keys[i + 1]), f"Failed strict Base-257 order at {i}"
        assert int(pfx[i]) <= int(pfx[i + 1]), f"Failed Prefix64 monotonicity at {i}"

    # Randomized Prefix64 & Base-257 monotonicity over arbitrary lengths 0..64 with NUL & high bytes.
    rng = np.random.default_rng(202603)
    alphabet = np.array([0, 1, 2, 48, 49, 97, 98, 127, 128, 254, 255], dtype=np.uint8)
    rand_strings: list[bytes] = []
    for _ in range(512):
        length = int(rng.choice([0, 1, 2, 6, 7, 8, 9, 16, 64]))
        s = bytes(rng.choice(alphabet, size=length).tolist())
        rand_strings.append(s)
    rand_strings.sort()

    view_r, _ = _upload_varchar_col(gpu, list(rand_strings))
    d_r257_r = gpu.alloc(len(rand_strings) * 8)
    d_pfx64_r = gpu.alloc(len(rand_strings) * 8)
    h_exact_r = ctypes.c_uint8(1)
    rc = str_lib.tqex_string_radix257_keys_v1(
        ctypes.byref(view_r),
        0,
        ctypes.c_void_p(d_r257_r),
        ctypes.c_void_p(d_pfx64_r),
        ctypes.byref(h_exact_r),
        0,
    )
    assert rc == TQEX_STRING_OK
    assert h_exact_r.value == 0
    keys_r = gpu.download(d_r257_r, len(rand_strings), np.uint64)
    pfx_r = gpu.download(d_pfx64_r, len(rand_strings), np.uint64)
    assert bool(np.all(keys_r[:-1] <= keys_r[1:]))
    assert bool(np.all(pfx_r[:-1] <= pfx_r[1:]))


@pytest.mark.parametrize("pass_lengths", [True, False])
def test_s3_radix257_compare_exact_ties_and_nulls(str_lib, gpu, pass_lengths):
    """Validate exact pairwise comparison on 8-byte prefix ties, embedded NUL, high bytes, NULLs."""
    rows: list[bytes | None] = [
        None,                             # 0
        b"",                              # 1
        b"\x00",                          # 2
        b"\x00\x00",                      # 3
        b"\x00a",                         # 4
        b"abcdefg",                       # 5  (len 7)
        b"abcdefg\x00",                   # 6  (len 8, same Prefix64 as 5)
        b"abcdefg\x01",                   # 7  (len 8)
        b"abcdefgh",                      # 8  (len 8)
        b"abcdefgh\x00",                  # 9  (len 9, same Prefix64 as 8)
        b"abcdefgh1",                     # 10 (len 9)
        b"abcdefgh2",                     # 11 (len 9)
        b"abcdefgh1",                     # 12 (duplicate of 10 at distinct row id)
        b"abcdefgh\x7f",                  # 13
        b"abcdefgh\x80",                  # 14
        b"Z" * 63 + b"a",                 # 15 (len 64)
        b"Z" * 63 + b"b",                 # 16 (len 64)
        b"Z" * 64 + b"\x00",              # 17 (len 65)
        None,                             # 18 (second NULL)
    ]
    view, _ = _upload_varchar_col(gpu, rows, pass_lengths=pass_lengths)

    # Exhaustive all-pairs comparison (19 x 19 = 361 pairs).
    n = len(rows)
    a_ids = np.repeat(np.arange(n, dtype=np.uint32), n)
    b_ids = np.tile(np.arange(n, dtype=np.uint32), n)
    pair_count = len(a_ids)

    d_a = gpu.upload(a_ids)
    d_b = gpu.upload(b_ids)
    d_cmp = gpu.alloc(pair_count)

    rc = str_lib.tqex_string_radix257_compare_v1(
        ctypes.byref(view),
        ctypes.c_void_p(d_a),
        ctypes.c_void_p(d_b),
        pair_count,
        0,
        ctypes.c_void_p(d_cmp),
        0,
    )
    assert rc == TQEX_STRING_OK
    got = gpu.download(d_cmp, pair_count, np.int8)
    expected = np.array(
        [_ref_compare(rows[int(a)], rows[int(b)]) for a, b in zip(a_ids, b_ids)],
        dtype=np.int8,
    )
    np.testing.assert_array_equal(got, expected)

    # Zero-pair compare must be a clean no-op.
    assert (
        str_lib.tqex_string_radix257_compare_v1(ctypes.byref(view), None, None, 0, 0, None, 0)
        == TQEX_STRING_OK
    )


def test_s3_fail_closed_collation_and_invalid_args(str_lib, gpu):
    """Verify mandatory non-binary collation guard and fail-closed invalid-arg checks for S3."""
    view, _ = _upload_varchar_col(gpu, [b"alpha", b"beta"])
    d_r257 = gpu.alloc(16)
    d_a = gpu.upload(np.array([0, 1], dtype=np.uint32))
    d_b = gpu.upload(np.array([1, 0], dtype=np.uint32))
    d_cmp = gpu.alloc(2)
    h_exact = ctypes.c_uint8(0)

    # Mandatory collation guard (non-zero must fail closed with NON_BINARY_COLLATION).
    for non_bin in (1, 2, 255):
        assert (
            str_lib.tqex_string_radix257_keys_v1(
                ctypes.byref(view),
                non_bin,
                ctypes.c_void_p(d_r257),
                None,
                ctypes.byref(h_exact),
                0,
            )
            == TQEX_STRING_ERR_NON_BINARY_COLLATION
        )
        assert (
            str_lib.tqex_string_radix257_compare_v1(
                ctypes.byref(view),
                ctypes.c_void_p(d_a),
                ctypes.c_void_p(d_b),
                2,
                non_bin,
                ctypes.c_void_p(d_cmp),
                0,
            )
            == TQEX_STRING_ERR_NON_BINARY_COLLATION
        )

    # Invalid arguments fail closed.
    bad_dtype = TqexTcrColumnView()
    bad_dtype.dtype = TQEX_TCR_I64
    bad_dtype.storage_kind = TQEX_TCR_STORAGE_FLAT

    bad_storage = TqexTcrColumnView()
    bad_storage.dtype = TQEX_TCR_VARCHAR
    bad_storage.storage_kind = TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF

    assert str_lib.tqex_string_radix257_keys_v1(None, 0, ctypes.c_void_p(d_r257), None, ctypes.byref(h_exact), 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_radix257_keys_v1(ctypes.byref(view), 0, ctypes.c_void_p(d_r257), None, None, 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_radix257_keys_v1(ctypes.byref(view), 0, None, None, ctypes.byref(h_exact), 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_radix257_keys_v1(ctypes.byref(bad_dtype), 0, ctypes.c_void_p(d_r257), None, ctypes.byref(h_exact), 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_radix257_keys_v1(ctypes.byref(bad_storage), 0, ctypes.c_void_p(d_r257), None, ctypes.byref(h_exact), 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_radix257_keys_v1(ctypes.byref(view), 0, ctypes.c_void_p(d_r257), None, ctypes.byref(h_exact), -1) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_radix257_keys_v1(ctypes.byref(view), 0, ctypes.c_void_p(d_r257), None, ctypes.byref(h_exact), 999) == TQEX_STRING_ERR_INVALID_ARG

    # Out-of-bounds row ID in compare_v1.
    d_oob = gpu.upload(np.array([0, 99], dtype=np.uint32))
    assert (
        str_lib.tqex_string_radix257_compare_v1(
            ctypes.byref(view),
            ctypes.c_void_p(d_oob),
            ctypes.c_void_p(d_b),
            2,
            0,
            ctypes.c_void_p(d_cmp),
            0,
        )
        == TQEX_STRING_ERR_INVALID_ARG
    )


def _run_bloom_topk(
    str_lib,
    view: TqexTcrColumnView,
    *,
    filter_ptr: int | None = None,
    collation_is_non_binary: int = 0,
    limit_k: int = 10,
    offset_m: int = 0,
    capacity: int | None = None,
    device_id: int = 0,
) -> tuple[int, np.ndarray, np.ndarray, int]:
    cap = limit_k if capacity is None else capacity
    h_rids = np.zeros(max(1, cap), dtype=np.uint32)
    h_cnts = np.zeros(max(1, cap), dtype=np.uint64)
    res = TqexStringBloomTopKResult()
    res.h_winner_row_ids = h_rids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if cap > 0 else None
    res.h_winner_counts = h_cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if cap > 0 else None
    res.capacity = cap
    res.out_count = 0
    res.limit_k = limit_k
    res.offset_m = offset_m

    rc = str_lib.tqex_string_bloom_topk_v1(
        ctypes.byref(view),
        ctypes.c_void_p(filter_ptr) if filter_ptr is not None else None,
        collation_is_non_binary,
        ctypes.byref(res),
        device_id,
    )
    out_n = int(res.out_count)
    return rc, h_rids[: min(out_n, cap)].copy(), h_cnts[: min(out_n, cap)].copy(), out_n


def test_s5_bloom_topk_zipf_100k(str_lib, gpu):
    """Validate S5 Bloom Top-K on 100K Zipf-skewed strings with heavy hitters & singletons."""
    rng = np.random.default_rng(7711)
    n_rows = 100_000
    # 150 heavy-hitter vocabulary entries (including short, empty, NUL, and long 48B strings)
    # plus ~50K rare singletons to exercise Level 1 L2 Blocked Bloom singleton filtering.
    heavy_vocab: list[bytes] = [
        b"",
        b"\x00",
        b"\x00\x00",
        b"shared8_alpha_heavy",
        b"shared8_beta_heavy",
    ]
    for i in range(145):
        if i % 5 == 0:
            heavy_vocab.append(f"longpfx_same0123456789_{i:04d}_tail_payload".encode("ascii"))
        else:
            heavy_vocab.append(f"tok_{i:03d}".encode("ascii"))

    # Zipf weights for heavy hitters occupying ~55% of rows; remaining ~45% are unique singletons.
    ranks = np.arange(1, len(heavy_vocab) + 1, dtype=np.float64)
    probs = (1.0 / np.power(ranks, 1.15))
    probs /= probs.sum()
    n_heavy_rows = 55_000
    heavy_choices = rng.choice(len(heavy_vocab), size=n_heavy_rows, p=probs)

    rows: list[bytes | None] = [heavy_vocab[int(idx)] for idx in heavy_choices]
    for j in range(n_rows - n_heavy_rows):
        rows.append(f"singleton_{j:06d}".encode("ascii"))
    perm = rng.permutation(n_rows)
    rows = [rows[int(p)] for p in perm]

    view, _ = _upload_varchar_col(gpu, rows, pass_lengths=True)

    for limit_k, offset_m in [(20, 0), (100, 0), (15, 10), (25, 80)]:
        rc, rids, cnts, out_n = _run_bloom_topk(
            str_lib, view, limit_k=limit_k, offset_m=offset_m
        )
        assert rc == TQEX_STRING_OK
        expected = _ref_bloom_topk(rows, None, limit_k, offset_m)
        assert out_n == len(expected)
        got = [(rows[int(r)], int(c)) for r, c in zip(rids, cnts)]
        assert got == expected


def test_s5_bloom_topk_uniform_high_cardinality_exact_fallback(str_lib, gpu):
    """Prove guaranteed exact fallback when heavy-hitter count < limit_k + offset_m."""
    rng = np.random.default_rng(9922)
    n_rows = 100_000

    # Case 1: 100% unique uniform high-cardinality strings (0 heavy hitters!).
    # Mix in strings with identical 8-byte prefix 'aaaaaaaa' to stress exact lex tie-breaking.
    rows_all_unique: list[bytes | None] = []
    for i in range(400):
        rows_all_unique.append(f"aaaaaaaa_{i:05d}_suffix".encode("ascii"))
    for i in range(n_rows - 400):
        rows_all_unique.append(f"u{i:07d}_val".encode("ascii"))
    perm = rng.permutation(n_rows)
    rows_all_unique = [rows_all_unique[int(p)] for p in perm]

    view_u, _ = _upload_varchar_col(gpu, rows_all_unique, pass_lengths=False)
    for limit_k, offset_m in [(20, 0), (15, 10), (10, 395)]:
        rc, rids, cnts, out_n = _run_bloom_topk(
            str_lib, view_u, limit_k=limit_k, offset_m=offset_m
        )
        assert rc == TQEX_STRING_OK
        expected = _ref_bloom_topk(rows_all_unique, None, limit_k, offset_m)
        assert out_n == len(expected)
        got = [(rows_all_unique[int(r)], int(c)) for r, c in zip(rids, cnts)]
        assert got == expected

    # Case 2: Only 5 heavy hitters (count >= 2) + 20,000 unique singletons, asking for K=15, M=3.
    # Level 1 heavy_count (5) < target_k (18) -> must fall back to full exact table!
    rows_sparse: list[bytes | None] = (
        [b"zz_heavy_1"] * 12
        + [b"zz_heavy_2"] * 9
        + [b"zz_heavy_3"] * 5
        + [b"zz_heavy_4"] * 5
        + [b"zz_heavy_5"] * 2
        + [f"s_{i:06d}".encode("ascii") for i in range(20_000)]
    )
    perm2 = rng.permutation(len(rows_sparse))
    rows_sparse = [rows_sparse[int(p)] for p in perm2]
    view_s, _ = _upload_varchar_col(gpu, rows_sparse, pass_lengths=True)

    rc, rids, cnts, out_n = _run_bloom_topk(str_lib, view_s, limit_k=15, offset_m=3)
    assert rc == TQEX_STRING_OK
    expected2 = _ref_bloom_topk(rows_sparse, None, 15, 3)
    assert out_n == len(expected2)
    got2 = [(rows_sparse[int(r)], int(c)) for r, c in zip(rids, cnts)]
    assert got2 == expected2


@pytest.mark.parametrize("pass_lengths", [True, False])
def test_s5_bloom_topk_exact_lex_ties_and_edge_strings(str_lib, gpu, pass_lengths):
    """Verify deterministic (count DESC, exact unsigned-byte lex ASC) tie breaking & OFFSET."""
    # All entries in tier_a have count == 6; tier_b have count == 2; tier_c have count == 1.
    tier_a = [
        b"",
        b"\x00",
        b"\x00\x00",
        b"\x00a",
        b"abcdefg",
        b"abcdefg\x00",
        b"abcdefgh",
        b"abcdefgh\x00",
        b"abcdefgh1",
        b"abcdefgh2",
        b"abcdefgh\x7f",
        b"abcdefgh\x80",
        b"Q" * 63 + b"a",
        b"Q" * 63 + b"b",
    ]
    tier_b = [b"tie_b_2", b"tie_b_1", b"tie_b_0"]
    tier_c = [b"solo_z", b"solo_a", b"solo_\x00"]

    rows: list[bytes | None] = []
    for s in reversed(tier_a):
        rows.extend([s] * 6)
    for s in tier_b:
        rows.extend([s] * 2)
    rows.extend(tier_c)

    rng = np.random.default_rng(4242)
    perm = rng.permutation(len(rows))
    rows = [rows[int(p)] for p in perm]
    view, _ = _upload_varchar_col(gpu, rows, pass_lengths=pass_lengths)

    total_distinct = len(tier_a) + len(tier_b) + len(tier_c)
    for limit_k, offset_m in [
        (5, 0),
        (8, 6),
        (total_distinct, 0),
        (10, total_distinct - 3),
        (5, total_distinct),
        (5, total_distinct + 100),
    ]:
        rc, rids, cnts, out_n = _run_bloom_topk(
            str_lib, view, limit_k=limit_k, offset_m=offset_m
        )
        assert rc == TQEX_STRING_OK
        expected = _ref_bloom_topk(rows, None, limit_k, offset_m)
        assert out_n == len(expected)
        got = [(rows[int(r)], int(c)) for r, c in zip(rids, cnts)]
        assert got == expected


def test_s5_bloom_topk_filter_bitmask_and_nulls(str_lib, gpu):
    """Verify NULL skipping via valid_bits and row filtering via d_filter_bitmask_or_null."""
    rng = np.random.default_rng(5150)
    n_rows = 40_000
    vocab = [f"cat_{i:03d}".encode("ascii") for i in range(80)]
    vocab[0] = b"filtered_out_top_group"
    vocab[1] = b"surviving_heavy_group"

    rows: list[bytes | None] = []
    filt = np.ones(n_rows, dtype=np.bool_)
    for i in range(n_rows):
        if i % 5 == 0:
            rows.append(None)
        elif i < 6_000:
            rows.append(vocab[0])
            filt[i] = False  # Filter out all occurrences of vocab[0]
        elif i < 10_000:
            rows.append(vocab[1])
            filt[i] = (i % 2 == 0)
        else:
            idx = int(rng.integers(2, len(vocab)))
            rows.append(vocab[idx])
            filt[i] = bool(rng.integers(0, 2))

    view, _ = _upload_varchar_col(gpu, rows, pass_lengths=True)
    d_filt = gpu.upload(_pack_bitmask(filt))

    rc, rids, cnts, out_n = _run_bloom_topk(
        str_lib, view, filter_ptr=d_filt, limit_k=25, offset_m=5
    )
    assert rc == TQEX_STRING_OK
    expected = _ref_bloom_topk(rows, filt, 25, 5)
    assert out_n == len(expected)
    for r, c, (exp_s, exp_c) in zip(rids, cnts, expected):
        rid = int(r)
        assert rows[rid] is not None
        assert bool(filt[rid]) is True
        assert rows[rid] == exp_s
        assert int(c) == exp_c

    # All-zero filter bitmask -> out_count == 0.
    d_zero_filt = gpu.upload(_pack_bitmask(np.zeros(n_rows, dtype=np.bool_)))
    rc, _, _, out_n = _run_bloom_topk(
        str_lib, view, filter_ptr=d_zero_filt, limit_k=10, offset_m=0
    )
    assert rc == TQEX_STRING_OK
    assert out_n == 0

    # All-NULL column -> out_count == 0.
    all_null_view, _ = _upload_varchar_col(gpu, [None] * 128)
    rc, _, _, out_n = _run_bloom_topk(str_lib, all_null_view, limit_k=10, offset_m=0)
    assert rc == TQEX_STRING_OK
    assert out_n == 0


def test_s5_fail_closed_collation_and_edge_cases(str_lib, gpu):
    """Verify collation fail-closed, BUFFER_TOO_SMALL, single-group, empty, and invalid args."""
    rows: list[bytes | None] = [b"a", b"b", b"c", b"a", b"b", b"d", b"e"]
    view, _ = _upload_varchar_col(gpu, rows)

    # Mandatory non-binary collation guard.
    for non_bin in (1, 7, 255):
        rc, _, _, _ = _run_bloom_topk(
            str_lib, view, collation_is_non_binary=non_bin, limit_k=5, offset_m=0
        )
        assert rc == TQEX_STRING_ERR_NON_BINARY_COLLATION

    # Buffer too small fails closed without overflowing and reports required out_count.
    rc, _, _, needed = _run_bloom_topk(str_lib, view, limit_k=5, offset_m=0, capacity=2)
    assert rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL
    assert needed == 5

    # limit_k == 0 and empty column -> OK with out_count == 0.
    rc, _, _, out_n = _run_bloom_topk(str_lib, view, limit_k=0, offset_m=0, capacity=0)
    assert rc == TQEX_STRING_OK and out_n == 0

    empty_view, _ = _upload_varchar_col(gpu, [])
    rc, _, _, out_n = _run_bloom_topk(str_lib, empty_view, limit_k=10, offset_m=0)
    assert rc == TQEX_STRING_OK and out_n == 0

    # Single distinct empty-string group with data == NULL and byte_count == 0.
    single_empty_view, _ = _upload_varchar_col(
        gpu, [b""] * 37, force_null_data_when_empty=True
    )
    rc, rids, cnts, out_n = _run_bloom_topk(str_lib, single_empty_view, limit_k=5, offset_m=0)
    assert rc == TQEX_STRING_OK
    assert out_n == 1
    assert 0 <= int(rids[0]) < 37
    assert int(cnts[0]) == 37

    # Invalid argument checks.
    bad_dtype = TqexTcrColumnView()
    bad_dtype.dtype = TQEX_TCR_I64
    bad_dtype.storage_kind = TQEX_TCR_STORAGE_FLAT
    res = TqexStringBloomTopKResult()
    res.limit_k = 5
    res.capacity = 5
    assert str_lib.tqex_string_bloom_topk_v1(None, None, 0, ctypes.byref(res), 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_bloom_topk_v1(ctypes.byref(view), None, 0, None, 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_bloom_topk_v1(ctypes.byref(bad_dtype), None, 0, ctypes.byref(res), 0) == TQEX_STRING_ERR_INVALID_ARG
    assert str_lib.tqex_string_bloom_topk_v1(ctypes.byref(view), None, 0, ctypes.byref(res), 0) == TQEX_STRING_ERR_INVALID_ARG  # null host bufs with capacity>0
    rc, _, _, _ = _run_bloom_topk(str_lib, view, limit_k=5, device_id=-1)
    assert rc == TQEX_STRING_ERR_INVALID_ARG
    rc, _, _, _ = _run_bloom_topk(str_lib, view, limit_k=5, device_id=999)
    assert rc == TQEX_STRING_ERR_INVALID_ARG


def test_s5_bloom_topk_dynamic_ht_growth_and_prefix_collision_ties(str_lib, gpu):
    """Stress Bloom-mode Level 2 hash-table dynamic doubling and massive 16B-prefix tie-bands."""
    rng = np.random.default_rng(13579)

    # 12,000 distinct heavy hitters (count in {2, 3, 4}) exceeds init_ht_cap=4096, forcing
    # dynamic Level 2 hash-table doubling while preserving exact counts.
    rows: list[bytes | None] = []
    for i in range(12_000):
        cnt = 2 + (i % 3)
        s = f"heavy_{i:05d}_p".encode("ascii")
        rows.extend([s] * cnt)
    # Add 2,000 strings sharing an identical 16-byte prefix at the exact top count=7
    # to verify Base-257 tie-band retention and exact MergeSort tail tie-breaking.
    for i in range(2_000):
        s = f"identical_pfx16_{i:05d}_end".encode("ascii")
        rows.extend([s] * 7)
    perm = rng.permutation(len(rows))
    rows = [rows[int(p)] for p in perm]

    view, _ = _upload_varchar_col(gpu, rows, pass_lengths=True)
    for limit_k, offset_m in [(25, 0), (30, 1985), (20, 2005)]:
        rc, rids, cnts, out_n = _run_bloom_topk(
            str_lib, view, limit_k=limit_k, offset_m=offset_m
        )
        assert rc == TQEX_STRING_OK
        expected = _ref_bloom_topk(rows, None, limit_k, offset_m)
        assert out_n == len(expected)
        got = [(rows[int(r)], int(c)) for r, c in zip(rids, cnts)]
        assert got == expected


def test_s3_s5_random_compare_10k_and_oob_span_fail_closed(str_lib, gpu):
    """Verify 10K randomized S3 compare pairs and OOB/inverted offset fail-closed for S3 & S5."""
    rng = np.random.default_rng(884422)
    alphabet = np.array([0, 1, 48, 65, 97, 127, 128, 255], dtype=np.uint8)
    pool: list[bytes | None] = []
    for i in range(500):
        if i % 13 == 0:
            pool.append(None)
        else:
            length = int(rng.choice([0, 1, 6, 7, 8, 9, 16, 64]))
            if i % 4 == 0 and length >= 9:
                tail = bytes(rng.choice(alphabet, size=length - 8).tolist())
                pool.append(b"same8pfx" + tail)
            else:
                pool.append(bytes(rng.choice(alphabet, size=length).tolist()))

    view, _ = _upload_varchar_col(gpu, pool, pass_lengths=False)
    a_ids = rng.integers(0, len(pool), size=10_000, dtype=np.uint32)
    b_ids = rng.integers(0, len(pool), size=10_000, dtype=np.uint32)
    d_a = gpu.upload(a_ids)
    d_b = gpu.upload(b_ids)
    d_cmp = gpu.alloc(10_000)

    rc = str_lib.tqex_string_radix257_compare_v1(
        ctypes.byref(view),
        ctypes.c_void_p(d_a),
        ctypes.c_void_p(d_b),
        10_000,
        0,
        ctypes.c_void_p(d_cmp),
        0,
    )
    assert rc == TQEX_STRING_OK
    got = gpu.download(d_cmp, 10_000, np.int8)
    expected = np.array(
        [_ref_compare(pool[int(a)], pool[int(b)]) for a, b in zip(a_ids, b_ids)],
        dtype=np.int8,
    )
    np.testing.assert_array_equal(got, expected)

    # Corrupted span (off + len > byte_count) must fail closed in S3 keys, S3 compare, and S5.
    bad_data = gpu.upload(np.frombuffer(b"abcd", dtype=np.uint8))
    bad_offsets = gpu.upload(np.array([0, 2, 10], dtype=np.uint32))  # row 1 ends at 10 > byte_count=4
    bad_view = TqexTcrColumnView()
    bad_view.data = bad_data
    bad_view.offsets = bad_offsets
    bad_view.lengths = None
    bad_view.valid_bits = None
    bad_view.row_count = 2
    bad_view.byte_count = 4
    bad_view.dtype = TQEX_TCR_VARCHAR
    bad_view.storage_kind = TQEX_TCR_STORAGE_FLAT

    d_r257 = gpu.alloc(16)
    h_exact = ctypes.c_uint8(0)
    assert (
        str_lib.tqex_string_radix257_keys_v1(
            ctypes.byref(bad_view), 0, ctypes.c_void_p(d_r257), None, ctypes.byref(h_exact), 0
        )
        == TQEX_STRING_ERR_INVALID_ARG
    )
    d_p0 = gpu.upload(np.array([0], dtype=np.uint32))
    d_p1 = gpu.upload(np.array([1], dtype=np.uint32))
    d_c1 = gpu.alloc(1)
    assert (
        str_lib.tqex_string_radix257_compare_v1(
            ctypes.byref(bad_view),
            ctypes.c_void_p(d_p0),
            ctypes.c_void_p(d_p1),
            1,
            0,
            ctypes.c_void_p(d_c1),
            0,
        )
        == TQEX_STRING_ERR_INVALID_ARG
    )
    rc_s5, _, _, _ = _run_bloom_topk(str_lib, bad_view, limit_k=2, offset_m=0)
    assert rc_s5 == TQEX_STRING_ERR_INVALID_ARG

