# SPDX-License-Identifier: Apache-2.0
"""Comprehensive zero-LibTorch ctypes tests for native tensor primitives 1-5."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
ENGINE_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"

# Status codes from engine/include/tenzza_primitives_api.h
TENZZA_PRIM_OK = 0
TENZZA_PRIM_ERR_INVALID_ARG = -1
TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE = -2
TENZZA_PRIM_ERR_DEVICE_ALLOC = -3
TENZZA_PRIM_ERR_KERNEL_LAUNCH = -4
TENZZA_PRIM_ERR_OVERFLOW = -5
TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS = -6

# DType enum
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

# Storage kinds
TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_FIXED_COMP_REF = 1
TENZZA_STORAGE_VARCHAR_NATIVE_REF = 2
TENZZA_STORAGE_VARCHAR_DICT_REF = 3

# Internal telemetry / batch / probe tags carried in TenzzaColumnView::_reserved_m2
_GATHER_STATS_QUERY_PREFIX = 0x545A475300000000
_GATHER_VARCHAR_PROBE_PREFIX = 0x545A565000000000
_GATHER_VARCHAR_PROBE_REQ_TAG = 0x545A565200000000
_GATHER_BATCH_START_TAG = 0x545A474200000000
_GATHER_BATCH_ACTIVE_PREFIX = 0x545A474100000000
_GATHER_BATCH_FLUSH_PREFIX = 0x545A474600000000
_GATHER_TAG_MASK = 0xFFFFFFFF00000000

_STAT_NULL_FREE_FIXED_LAUNCHES = 1
_STAT_NULL_FREE_COMP_LAUNCHES = 2
_STAT_NULL_FREE_STORE_FIXED_LAUNCHES = 3
_STAT_NULLABLE_FIXED_LAUNCHES = 4
_STAT_VARCHAR_STORE_META_PASSES = 5
_STAT_VARCHAR_STORE_MODE_B_FAST_COPIES = 6
_STAT_VARCHAR_FLAT_META_PASSES = 7
_STAT_VARCHAR_FLAT_MODE_B_FAST_COPIES = 8
_STAT_BATCH_ENQUEUES = 9
_STAT_BATCH_FLUSHES = 10
_STAT_RESET_ALL = 0xFFFF

# Order flags
TENZZA_ORDER_ASC = 0
TENZZA_ORDER_DESC = 1
TENZZA_ORDER_NULLS_FIRST = 0
TENZZA_ORDER_NULLS_LAST = 2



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


assert ctypes.sizeof(TenzzaColumnView) == 160


from tests.c_abi.engine_mem import EngineGpuMemory as GpuRuntime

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
def prim_lib():
    if not ENGINE_LIB.is_file():
        pytest.skip(f"libtenzza_engine.so not built at {ENGINE_LIB}")
    lib = ctypes.CDLL(str(ENGINE_LIB))

    lib.tenzza_prim_abi_version.argtypes = []
    lib.tenzza_prim_abi_version.restype = ctypes.c_uint32

    lib.tenzza_prim_gather.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_prim_gather.restype = ctypes.c_int32

    lib.tenzza_prim_select_nonzero.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    ]
    lib.tenzza_prim_select_nonzero.restype = ctypes.c_int32

    lib.tenzza_prim_prefix_sum.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_prim_prefix_sum.restype = ctypes.c_int32

    lib.tenzza_prim_radix_sort.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_prim_radix_sort.restype = ctypes.c_int32

    lib.tenzza_prim_merge_sort.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_prim_merge_sort.restype = ctypes.c_int32

    return lib


@pytest.fixture()
def gpu(prim_lib):
    rt = GpuRuntime(prim_lib)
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
    storage_kind: int = TENZZA_STORAGE_FLAT,
) -> TenzzaColumnView:
    v = TenzzaColumnView()
    v.d_data = data
    v.d_offs = offsets
    v.d_lens = lengths
    v.d_valid_bits = valid_bits
    v.row_count = row_count
    v.byte_count = byte_count
    v.dtype = dtype
    v.storage_kind = storage_kind
    v.has_nulls = has_nulls
    return v


def test_abi_version_and_zero_libtorch_loaded(prim_lib):
    assert prim_lib.tenzza_prim_abi_version() == 1
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(ENGINE_LIB)!r}); "
        "lib.tenzza_prim_abi_version.restype = ctypes.c_uint32; "
        "assert lib.tenzza_prim_abi_version() == 1; "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtorch_cpu.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtenzza_engine.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


FIXED_DTYPE_CASES = [
    (TENZZA_DTYPE_I8, np.int8),
    (TENZZA_DTYPE_I16, np.int16),
    (TENZZA_DTYPE_I32, np.int32),
    (TENZZA_DTYPE_I64, np.int64),
    (TENZZA_DTYPE_U8, np.uint8),
    (TENZZA_DTYPE_U16, np.uint16),
    (TENZZA_DTYPE_U32, np.uint32),
    (TENZZA_DTYPE_U64, np.uint64),
    (TENZZA_DTYPE_F32, np.float32),
    (TENZZA_DTYPE_F64, np.float64),
    (TENZZA_DTYPE_BOOL, np.uint8),
]


@pytest.mark.parametrize("col_dtype,np_dtype", FIXED_DTYPE_CASES)
def test_gather_fixed_all_dtypes(prim_lib, gpu, col_dtype, np_dtype):
    rng = np.random.default_rng(100 + col_dtype)
    for src_n, out_n in [(0, 0), (1, 1), (17, 65), (2048, 100_003)]:
        if col_dtype == TENZZA_DTYPE_BOOL:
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

        src_v = _make_col_view(dtype=col_dtype, row_count=src_n, data=d_src or None)
        dst_v = _make_col_view(
            dtype=col_dtype,
            row_count=0,
            data=d_dst if out_n > 0 else None,
            valid_bits=d_valid or None,
        )

        rc = prim_lib.tenzza_prim_gather(
            ctypes.byref(src_v),
            ctypes.c_void_p(d_idx),
            out_n,
            0,
            ctypes.byref(dst_v),
            0,
        )
        assert rc == TENZZA_PRIM_OK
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


def test_gather_or_null_sentinels_and_source_bitmask(prim_lib, gpu):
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
        dtype=TENZZA_DTYPE_I64,
        row_count=src_n,
        data=d_src,
        valid_bits=d_src_valid,
        has_nulls=1,
    )
    dst_v = _make_col_view(
        dtype=TENZZA_DTYPE_I64,
        row_count=0,
        data=d_dst,
        valid_bits=d_dst_valid,
    )

    # Strict mode rejects out-of-bounds/negative indices cleanly.
    rc_strict = prim_lib.tenzza_prim_gather(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 0, ctypes.byref(dst_v), 0
    )
    assert rc_strict == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS

    # gather_or_null turns negative/OOB/source-NULL rows into NULL + 0 value.
    rc = prim_lib.tenzza_prim_gather(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
    )
    assert rc == TENZZA_PRIM_OK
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
    empty_src = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=None)
    small_idx = np.array([-1, 0, 5], dtype=np.int32)
    d_small_idx = gpu.upload(small_idx)
    d_small_dst = gpu.alloc(3 * 8, fill_byte=0x77)
    d_small_vb = gpu.alloc(8, fill_byte=0xFF)
    small_dst = _make_col_view(
        dtype=TENZZA_DTYPE_I64, row_count=0, data=d_small_dst, valid_bits=d_small_vb
    )
    rc_empty_src = prim_lib.tenzza_prim_gather(
        ctypes.byref(empty_src),
        ctypes.c_void_p(d_small_idx),
        3,
        1,
        ctypes.byref(small_dst),
        0,
    )
    assert rc_empty_src == TENZZA_PRIM_OK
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
def test_gather_varchar_empty_null_utf8_and_large(prim_lib, gpu, use_src_lengths):
    vocab = [
        "",
        "a",
        "alpha-beta",
        None,
        "utf8-\u00e9\u2603-\u4e2d\u6587",
        "x" * 137,
        "",
        None,
        "tenzza-native-gpu-string",
    ]
    chars, offsets, lengths, src_valid = _build_varchar_buffers(vocab)
    d_chars = gpu.upload(chars)
    d_off = gpu.upload(offsets)
    d_len = gpu.upload(lengths) if use_src_lengths else 0
    d_src_vb = gpu.upload(_pack_valid_bits(src_valid))

    src_v = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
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
        dtype=TENZZA_DTYPE_VARCHAR, row_count=99, offsets=d_empty_off, byte_count=99
    )
    rc0 = prim_lib.tenzza_prim_gather(
        ctypes.byref(src_v), None, 0, 1, ctypes.byref(dst_empty), 0
    )
    assert rc0 == TENZZA_PRIM_OK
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
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=0,
        data=d_dst_chars,
        offsets=d_dst_off,
        lengths=d_dst_len,
        valid_bits=d_dst_vb,
    )
    rc = prim_lib.tenzza_prim_gather(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
    )
    assert rc == TENZZA_PRIM_OK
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


def test_select_nonzero_flags_bitmask_and_combined(prim_lib, gpu):
    # Empty input
    out_cnt = ctypes.c_uint64(12345)
    rc0 = prim_lib.tenzza_prim_select_nonzero(None, None, 0, None, ctypes.byref(out_cnt), 0)
    assert rc0 == TENZZA_PRIM_OK
    assert out_cnt.value == 0

    # Single element: 0 and nonzero (255)
    for flag_val in (0, 255):
        d_f = gpu.upload(np.array([flag_val], dtype=np.uint8))
        d_out = gpu.alloc(4)
        cnt = ctypes.c_uint64(99)
        rc = prim_lib.tenzza_prim_select_nonzero(
            ctypes.c_void_p(d_f), None, 1, ctypes.c_void_p(d_out), ctypes.byref(cnt), 0
        )
        assert rc == TENZZA_PRIM_OK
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
    rc = prim_lib.tenzza_prim_select_nonzero(
        ctypes.c_void_p(d_flags), None, n, ctypes.c_void_p(d_out), ctypes.byref(cnt), 0
    )
    assert rc == TENZZA_PRIM_OK
    exp_f = np.flatnonzero(flags).astype(np.uint32)
    assert cnt.value == len(exp_f)
    np.testing.assert_array_equal(gpu.download(d_out, cnt.value, np.uint32), exp_f)

    # Large LSB-first validity bitmask (150,003 rows)
    mask_bool = rng.random(n) < 0.61
    mask_words = _pack_valid_bits(mask_bool)
    d_mask = gpu.upload(mask_words)
    cnt_m = ctypes.c_uint64(0)
    rc_m = prim_lib.tenzza_prim_select_nonzero(
        None, ctypes.c_void_p(d_mask), n, ctypes.c_void_p(d_out), ctypes.byref(cnt_m), 0
    )
    assert rc_m == TENZZA_PRIM_OK
    exp_m = np.flatnonzero(mask_bool).astype(np.uint32)
    assert cnt_m.value == len(exp_m)
    np.testing.assert_array_equal(gpu.download(d_out, cnt_m.value, np.uint32), exp_m)

    # Combined flags AND bitmask
    cnt_both = ctypes.c_uint64(0)
    rc_both = prim_lib.tenzza_prim_select_nonzero(
        ctypes.c_void_p(d_flags),
        ctypes.c_void_p(d_mask),
        n,
        ctypes.c_void_p(d_out),
        ctypes.byref(cnt_both),
        0,
    )
    assert rc_both == TENZZA_PRIM_OK
    exp_both = np.flatnonzero((flags != 0) & mask_bool).astype(np.uint32)
    assert cnt_both.value == len(exp_both)
    np.testing.assert_array_equal(gpu.download(d_out, cnt_both.value, np.uint32), exp_both)


PREFIX_DTYPE_CASES = [
    (TENZZA_DTYPE_I32, np.int32),
    (TENZZA_DTYPE_U32, np.uint32),
    (TENZZA_DTYPE_I64, np.int64),
    (TENZZA_DTYPE_U64, np.uint64),
    (TENZZA_DTYPE_F64, np.float64),
]


@pytest.mark.parametrize("col_dtype,np_dtype", PREFIX_DTYPE_CASES)
@pytest.mark.parametrize("exclusive", [0, 1])
def test_prefix_sum_unsegmented_and_segmented(prim_lib, gpu, col_dtype, np_dtype, exclusive):
    rng = np.random.default_rng(300 + col_dtype * 7 + exclusive)

    # Empty & single element
    for n in (0, 1):
        arr = np.array([7], dtype=np_dtype) if n == 1 else np.empty(0, dtype=np_dtype)
        d_src = gpu.upload(arr) if n > 0 else 0
        d_dst = gpu.alloc(max(1, n * np.dtype(np_dtype).itemsize), fill_byte=0xEE)
        src_v = _make_col_view(dtype=col_dtype, row_count=n, data=d_src or None)
        dst_v = _make_col_view(dtype=col_dtype, row_count=0, data=d_dst if n > 0 else None)
        rc = prim_lib.tenzza_prim_prefix_sum(
            ctypes.byref(src_v), None, exclusive, ctypes.byref(dst_v), 0
        )
        assert rc == TENZZA_PRIM_OK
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
    src_v = _make_col_view(dtype=col_dtype, row_count=n, data=d_src)
    dst_v = _make_col_view(dtype=col_dtype, row_count=0, data=d_dst)
    rc = prim_lib.tenzza_prim_prefix_sum(
        ctypes.byref(src_v), None, exclusive, ctypes.byref(dst_v), 0
    )
    assert rc == TENZZA_PRIM_OK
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
        dtype=col_dtype, row_count=n, data=d_src_m, valid_bits=d_vb_in, has_nulls=0
    )
    dst_mv = _make_col_view(
        dtype=col_dtype, row_count=0, data=d_dst, valid_bits=d_vb_out
    )
    rc_seg = prim_lib.tenzza_prim_prefix_sum(
        ctypes.byref(src_mv), ctypes.c_void_p(d_heads), exclusive, ctypes.byref(dst_mv), 0
    )
    assert rc_seg == TENZZA_PRIM_OK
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
    (TENZZA_DTYPE_I32, np.int32),
    (TENZZA_DTYPE_U32, np.uint32),
    (TENZZA_DTYPE_I64, np.int64),
    (TENZZA_DTYPE_U64, np.uint64),
    (TENZZA_DTYPE_F32, np.float32),
    (TENZZA_DTYPE_F64, np.float64),
]

ORDER_FLAG_CASES = [
    (TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST, False, False),
    (TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST, False, True),
    (TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST, True, False),
    (TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST, True, True),
]


def _make_special_sort_inputs(col_dtype: int, np_dtype) -> tuple[np.ndarray, np.ndarray]:
    if col_dtype == TENZZA_DTYPE_F32:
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
    if col_dtype == TENZZA_DTYPE_F64:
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
@pytest.mark.parametrize("col_dtype,np_dtype", SORT_DTYPE_CASES)
@pytest.mark.parametrize("order_flags,desc,nulls_last", ORDER_FLAG_CASES)
def test_sort_special_values_and_null_ordering(
    prim_lib, gpu, algo, col_dtype, np_dtype, order_flags, desc, nulls_last
):
    sort_fn = (
        prim_lib.tenzza_prim_radix_sort if algo == "radix" else prim_lib.tenzza_prim_merge_sort
    )
    vals, valid = _make_special_sort_inputs(col_dtype, np_dtype)
    n = len(vals)
    payloads = (np.arange(n, dtype=np.uint32) * 10 + 7).astype(np.uint32)
    is_f32 = col_dtype == TENZZA_DTYPE_F32
    is_f64 = col_dtype == TENZZA_DTYPE_F64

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
        dtype=col_dtype, row_count=n, data=d_k_in, valid_bits=d_vb_in, has_nulls=1
    )
    k_out = _make_col_view(
        dtype=col_dtype, row_count=0, data=d_k_out, valid_bits=d_vb_out
    )

    rc = sort_fn(
        ctypes.byref(k_in),
        ctypes.c_void_p(d_v_in),
        order_flags,
        ctypes.byref(k_out),
        ctypes.c_void_p(d_v_out),
        0,
    )
    assert rc == TENZZA_PRIM_OK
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
    assert rc_arg == TENZZA_PRIM_OK
    np.testing.assert_array_equal(gpu.download(d_v_out, n, np.uint32), exp_idx)

    # Keys-only mode (d_vals_in = None, d_vals_out = None) + in-place aliasing
    d_k_ip = gpu.upload(vals)
    d_vb_ip = gpu.upload(_pack_valid_bits(valid))
    k_ip_in = _make_col_view(
        dtype=col_dtype, row_count=n, data=d_k_ip, valid_bits=d_vb_ip, has_nulls=1
    )
    k_ip_out = _make_col_view(
        dtype=col_dtype, row_count=0, data=d_k_ip, valid_bits=d_vb_ip
    )
    rc_ip = sort_fn(ctypes.byref(k_ip_in), None, order_flags, ctypes.byref(k_ip_out), None, 0)
    assert rc_ip == TENZZA_PRIM_OK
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
def test_sort_empty_single_all_null_and_no_null(prim_lib, gpu, algo):
    sort_fn = (
        prim_lib.tenzza_prim_radix_sort if algo == "radix" else prim_lib.tenzza_prim_merge_sort
    )

    # Empty
    k_in = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0)
    k_out = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=99, has_nulls=1)
    assert sort_fn(ctypes.byref(k_in), None, 0, ctypes.byref(k_out), None, 0) == TENZZA_PRIM_OK
    assert k_out.row_count == 0
    assert k_out.has_nulls == 0

    # Single element
    d_k1 = gpu.upload(np.array([-42], dtype=np.int64))
    d_o1 = gpu.alloc(8)
    d_v1 = gpu.alloc(4)
    k1_in = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=1, data=d_k1)
    k1_out = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_o1)
    assert (
        sort_fn(
            ctypes.byref(k1_in),
            None,
            TENZZA_ORDER_DESC,
            ctypes.byref(k1_out),
            ctypes.c_void_p(d_v1),
            0,
        )
        == TENZZA_PRIM_OK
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
    ka_in = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_ka, valid_bits=d_vba)
    ka_out = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_koa, valid_bits=d_vboa)
    assert (
        sort_fn(
            ctypes.byref(ka_in),
            ctypes.c_void_p(d_va),
            TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST,
            ctypes.byref(ka_out),
            ctypes.c_void_p(d_voa),
            0,
        )
        == TENZZA_PRIM_OK
    )
    assert ka_out.has_nulls == 1
    np.testing.assert_array_equal(gpu.download(d_koa, n, np.int64), np.zeros(n, dtype=np.int64))
    np.testing.assert_array_equal(
        gpu.download(d_voa, n, np.uint32), np.arange(1000, 1000 + n, dtype=np.uint32)
    )
    assert not bool(np.any(_unpack_valid_bits(gpu.download(d_vboa, (n + 63) // 64, np.uint64), n)))

    # Bitmask present but ALL valid (no NULLs)
    d_vball = gpu.upload(_pack_valid_bits(np.ones(n, dtype=np.bool_)))
    kall_in = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_ka, valid_bits=d_vball)
    kall_out = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_koa, valid_bits=d_vboa)
    assert (
        sort_fn(
            ctypes.byref(kall_in),
            None,
            TENZZA_ORDER_DESC,
            ctypes.byref(kall_out),
            None,
            0,
        )
        == TENZZA_PRIM_OK
    )
    assert kall_out.has_nulls == 0
    np.testing.assert_array_equal(
        gpu.download(d_koa, n, np.int64), np.arange(n - 1, -1, -1, dtype=np.int64)
    )
    assert bool(np.all(_unpack_valid_bits(gpu.download(d_vboa, (n + 63) // 64, np.uint64), n)))


@pytest.mark.parametrize("order_flags,desc,nulls_last", ORDER_FLAG_CASES)
def test_radix_and_merge_sort_agree_large_f64(prim_lib, gpu, order_flags, desc, nulls_last):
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
        dtype=TENZZA_DTYPE_F64, row_count=n, data=d_k_in, valid_bits=d_vb_in, has_nulls=1
    )
    rk_out = _make_col_view(dtype=TENZZA_DTYPE_F64, row_count=0, data=d_rk, valid_bits=d_rvb)
    mk_out = _make_col_view(dtype=TENZZA_DTYPE_F64, row_count=0, data=d_mk, valid_bits=d_mvb)

    rc_r = prim_lib.tenzza_prim_radix_sort(
        ctypes.byref(k_in),
        ctypes.c_void_p(d_v_in),
        order_flags,
        ctypes.byref(rk_out),
        ctypes.c_void_p(d_rv),
        0,
    )
    rc_m = prim_lib.tenzza_prim_merge_sort(
        ctypes.byref(k_in),
        ctypes.c_void_p(d_v_in),
        order_flags,
        ctypes.byref(mk_out),
        ctypes.c_void_p(d_mv),
        0,
    )
    assert rc_r == TENZZA_PRIM_OK
    assert rc_m == TENZZA_PRIM_OK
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


def test_invalid_args_fail_closed(prim_lib, gpu):
    d_buf = gpu.alloc(64)
    d_idx = gpu.upload(np.array([0, 1], dtype=np.int32))
    v_i32 = _make_col_view(dtype=TENZZA_DTYPE_I32, row_count=2, data=d_buf)
    v_i64 = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=2, data=d_buf)
    v_i128 = _make_col_view(dtype=TENZZA_DTYPE_I128, row_count=2, data=d_buf)
    v_store_i128 = _make_col_view(
        dtype=TENZZA_DTYPE_I128,
        row_count=2,
        data=d_buf,
        storage_kind=TENZZA_STORAGE_FIXED_COMP_REF,
    )
    v_bad_dtype = _make_col_view(dtype=99, row_count=2, data=d_buf)
    v_i8 = _make_col_view(dtype=TENZZA_DTYPE_I8, row_count=2, data=d_buf)
    v_nonflat = _make_col_view(
        dtype=TENZZA_DTYPE_I32,
        row_count=2,
        data=d_buf,
        storage_kind=TENZZA_STORAGE_FIXED_COMP_REF,
    )

    # Gather fail-closed checks (flat I128 is supported; store_ref I128 and invalid dtype fail closed)
    assert prim_lib.tenzza_prim_gather(None, ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i32), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, None, 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i64), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_store_i128), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i128), 0) == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_bad_dtype), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_bad_dtype), 0) == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_nonflat), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_i32), None, 2, 0, ctypes.byref(v_i32), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i32), -1) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_gather(ctypes.byref(v_i32), ctypes.c_void_p(d_idx), 2, 0, ctypes.byref(v_i32), 999) == TENZZA_PRIM_ERR_INVALID_ARG

    # Select nonzero fail-closed checks
    cnt = ctypes.c_uint64(0)
    assert prim_lib.tenzza_prim_select_nonzero(ctypes.c_void_p(d_buf), None, 2, ctypes.c_void_p(d_buf), None, 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_select_nonzero(None, None, 2, ctypes.c_void_p(d_buf), ctypes.byref(cnt), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_select_nonzero(ctypes.c_void_p(d_buf), None, 2, None, ctypes.byref(cnt), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_select_nonzero(ctypes.c_void_p(d_buf), None, 2, ctypes.c_void_p(d_buf), ctypes.byref(cnt), -1) == TENZZA_PRIM_ERR_INVALID_ARG

    # Prefix sum fail-closed checks
    assert prim_lib.tenzza_prim_prefix_sum(None, None, 0, ctypes.byref(v_i32), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_prefix_sum(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i64), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_prefix_sum(ctypes.byref(v_i8), None, 0, ctypes.byref(v_i8), 0) == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE
    assert prim_lib.tenzza_prim_prefix_sum(ctypes.byref(v_nonflat), None, 0, ctypes.byref(v_i32), 0) == TENZZA_PRIM_ERR_INVALID_ARG
    assert prim_lib.tenzza_prim_prefix_sum(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i32), -1) == TENZZA_PRIM_ERR_INVALID_ARG

    # Radix & merge sort fail-closed checks
    for sort_fn in (prim_lib.tenzza_prim_radix_sort, prim_lib.tenzza_prim_merge_sort):
        assert sort_fn(None, None, 0, ctypes.byref(v_i32), None, 0) == TENZZA_PRIM_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i64), None, 0) == TENZZA_PRIM_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i8), None, 0, ctypes.byref(v_i8), None, 0) == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE
        assert sort_fn(ctypes.byref(v_i32), ctypes.c_void_p(d_buf), 0, ctypes.byref(v_i32), None, 0) == TENZZA_PRIM_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i32), None, 0x4, ctypes.byref(v_i32), None, 0) == TENZZA_PRIM_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_nonflat), None, 0, ctypes.byref(v_i32), None, 0) == TENZZA_PRIM_ERR_INVALID_ARG
        assert sort_fn(ctypes.byref(v_i32), None, 0, ctypes.byref(v_i32), None, -1) == TENZZA_PRIM_ERR_INVALID_ARG


def _query_gather_stat(prim_lib, metric_id: int) -> int:
    src = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0)
    dst = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0)
    dst._reserved_m2 = _GATHER_STATS_QUERY_PREFIX | (metric_id & 0xFFFFFFFF)
    rc = prim_lib.tenzza_prim_gather(ctypes.byref(src), None, 0, 0, ctypes.byref(dst), 0)
    assert rc == TENZZA_PRIM_OK
    return int(dst._reserved_m2)


class _TenzzaColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _TenzzaVarcharNativeSegInput(ctypes.Structure):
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


@pytest.mark.parametrize("use_src_lengths", [False, True])
@pytest.mark.parametrize("with_dst_lens", [True, False])
def test_gather_varchar_flat_mode_a_b_single_pass(prim_lib, gpu, use_src_lengths, with_dst_lens):
    vocab = [
        "",
        "s",
        "short-15-bytes!",
        None,
        "longer-than-16-bytes-warp-cooperative-copy-path",
        "utf8-\u00e9\u2603-\u4e2d\u6587-" + ("z" * 48),
        "",
        None,
        "x" * 193,
    ]
    chars, offsets, lengths, src_valid = _build_varchar_buffers(vocab)
    d_chars = gpu.upload(chars)
    d_off = gpu.upload(offsets)
    d_len = gpu.upload(lengths) if use_src_lengths else 0
    d_src_vb = gpu.upload(_pack_valid_bits(src_valid))

    src_v = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=len(vocab),
        data=d_chars,
        offsets=d_off,
        lengths=d_len or None,
        valid_bits=d_src_vb,
        byte_count=int(chars.nbytes),
        has_nulls=1,
    )

    rng = np.random.default_rng(314 + int(use_src_lengths) * 10 + int(with_dst_lens))
    out_n = 4099
    idx_arr = rng.integers(-2, len(vocab) + 1, size=out_n, dtype=np.int32)
    idx_arr[0] = 0
    idx_arr[1] = 3
    idx_arr[2] = -1
    idx_arr[3] = 4
    idx_arr[4] = 5

    exp_strs: list[str | None] = []
    for idx in idx_arr:
        if idx < 0 or idx >= len(vocab) or vocab[int(idx)] is None:
            exp_strs.append(None)
        else:
            exp_strs.append(vocab[int(idx)])
    exp_chars, exp_off, exp_len, exp_vb = _build_varchar_buffers(exp_strs)
    total_exp_bytes = int(exp_chars.nbytes)

    d_idx = gpu.upload(idx_arr)
    d_dst_off = gpu.alloc((out_n + 1) * 4, fill_byte=0xEE)
    d_dst_len = gpu.alloc(out_n * 4, fill_byte=0xEE) if with_dst_lens else 0
    out_words = (out_n + 63) // 64
    d_dst_vb = gpu.alloc(out_words * 8, fill_byte=0xEE)

    meta_before = _query_gather_stat(prim_lib, _STAT_VARCHAR_FLAT_META_PASSES)
    fast_before = _query_gather_stat(prim_lib, _STAT_VARCHAR_FLAT_MODE_B_FAST_COPIES)

    # Mode A (explicit opt-in via _GATHER_VARCHAR_PROBE_REQ_TAG): probe exact byte_count &
    # populate offsets/lengths/valid_bits
    dst_v = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=0,
        data=None,
        offsets=d_dst_off,
        lengths=d_dst_len or None,
        valid_bits=d_dst_vb,
        byte_count=0,
    )
    dst_v._reserved_m2 = _GATHER_VARCHAR_PROBE_REQ_TAG
    rc_a = prim_lib.tenzza_prim_gather(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
    )
    assert rc_a == TENZZA_PRIM_OK
    assert dst_v.row_count == out_n
    assert dst_v.byte_count == total_exp_bytes
    assert dst_v.has_nulls == 1
    assert (dst_v._reserved_m2 & _GATHER_TAG_MASK) == _GATHER_VARCHAR_PROBE_PREFIX

    # Undersized Mode B fails closed with exact required byte_count and keeps probe token alive.
    d_small = gpu.alloc(max(1, total_exp_bytes - 1))
    dst_v.d_data = d_small
    dst_v.byte_count = total_exp_bytes - 1
    rc_small = prim_lib.tenzza_prim_gather(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
    )
    assert rc_small == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS
    assert dst_v.byte_count == total_exp_bytes

    # Full Mode B consumes probe token and executes 0 duplicate meta/prefix-sum passes.
    d_dst_chars = gpu.alloc(max(1, total_exp_bytes), fill_byte=0xAA)
    dst_v.d_data = d_dst_chars
    dst_v.byte_count = total_exp_bytes
    rc_b = prim_lib.tenzza_prim_gather(
        ctypes.byref(src_v), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
    )
    assert rc_b == TENZZA_PRIM_OK
    assert dst_v.row_count == out_n
    assert dst_v.byte_count == total_exp_bytes
    assert dst_v.has_nulls == 1
    assert dst_v._reserved_m2 == 0

    meta_after = _query_gather_stat(prim_lib, _STAT_VARCHAR_FLAT_META_PASSES)
    fast_after = _query_gather_stat(prim_lib, _STAT_VARCHAR_FLAT_MODE_B_FAST_COPIES)
    assert meta_after - meta_before == 1
    assert fast_after - fast_before == 1

    got_off = gpu.download(d_dst_off, out_n + 1, np.uint32)
    got_chars = gpu.download(d_dst_chars, total_exp_bytes, np.uint8).tobytes()
    got_words = gpu.download(d_dst_vb, out_words, np.uint64)
    got_vb = _unpack_valid_bits(got_words, out_n)
    np.testing.assert_array_equal(got_off, exp_off)
    if with_dst_lens:
        np.testing.assert_array_equal(gpu.download(d_dst_len, out_n, np.uint32), exp_len)
    np.testing.assert_array_equal(got_vb, exp_vb)
    assert (int(got_words[-1]) >> (out_n & 63)) == 0
    assert got_chars == exp_chars.tobytes()


@pytest.mark.parametrize("with_dst_lens", [True, False])
def test_gather_varchar_store_ref_mode_b_single_pass(prim_lib, gpu, with_dst_lens):
    prim_lib.tenzza_storage_column_store_api.argtypes = []
    prim_lib.tenzza_storage_column_store_api.restype = ctypes.c_void_p
    api_ptr = prim_lib.tenzza_storage_column_store_api()
    assert api_ptr

    # TenzzaColumnStoreAPI slots: 14 = upload_varchar_native_comp, 18 = invalidate_table
    vtable = ctypes.cast(api_ptr, ctypes.POINTER(ctypes.c_void_p))
    upload_vnative = ctypes.CFUNCTYPE(
        ctypes.c_int,
        _TenzzaColKey,
        ctypes.POINTER(_TenzzaVarcharNativeSegInput),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(vtable[14])
    invalidate_table = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)
    )(vtable[18])

    # Multi-RG (3 segments): RG0 non-null, RG1 nullable w/ empty & UTF-8 & long strings, RG2 mixed.
    seg_rows_list: list[list[str | None]] = [
        ["" if i % 7 == 0 else f"rg0_row_{i:04d}_" + ("a" * (i % 29)) for i in range(128)],
        [
            None if i % 5 == 0 else ("" if i % 9 == 0 else f"rg1_\u4e2d\u6587_{i}_" + ("b" * (i % 41)))
            for i in range(128)
        ],
        [
            None if i % 11 == 0 else ("tiny" if i % 3 == 0 else "warp-coop-segment-two-" + ("c" * (24 + (i % 64))))
            for i in range(128)
        ],
    ]
    all_rows = [s for seg in seg_rows_list for s in seg]
    total_rows = len(all_rows)
    table_hash = 0x5040_5445_5354_0001 + int(with_dst_lens)

    seg_inputs = (_TenzzaVarcharNativeSegInput * len(seg_rows_list))()
    keepalive = []
    row_start = 0
    for s_idx, seg_strings in enumerate(seg_rows_list):
        c_bytes, c_offs, _, c_valid = _build_varchar_buffers(seg_strings)
        has_null = not bool(np.all(c_valid))
        v_words = _pack_valid_bits(c_valid) if has_null else np.zeros(0, dtype=np.uint64)
        keepalive.extend([c_bytes, c_offs, v_words])
        seg_inputs[s_idx] = _TenzzaVarcharNativeSegInput(
            row_start=row_start,
            row_count=len(seg_strings),
            encoding=3,  # TENZZA_VNATIVE_SEG_FALLBACK_FLAT
            bit_width=0,
            has_symtable=0,
            seg_has_null=1 if has_null else 0,
            valid_kind=2 if has_null else 0,  # BITMASK : ALL_VALID
            num_entries=0,
            empty_code=0xFFFFFFFF,
            packed_bytes=0,
            packed_ptr=None,
            idx_count=len(seg_strings) + 1,
            bytes_len=int(c_bytes.nbytes),
            idx_ptr=c_offs.ctypes.data,
            bytes_ptr=c_bytes.ctypes.data if c_bytes.nbytes > 0 else None,
            valid_bytes=int(v_words.nbytes),
            valid_bits_ptr=v_words.ctypes.data if has_null else None,
        )
        row_start += len(seg_strings)

    ck = _TenzzaColKey(table_hash=table_hash, row_count=total_rows, col_idx=0, _pad=0)
    assert upload_vnative(ck, seg_inputs, len(seg_rows_list), total_rows, 1) == 0

    try:
        src_ref = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=total_rows,
            storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
        )
        src_ref.store_table_hash = table_hash
        src_ref.store_table_rows = total_rows
        src_ref.store_col_idx = 0

        # 1) Indexed gather with negative sentinels, NULLs, empty strings, across all 3 RGs.
        rng = np.random.default_rng(9001 + int(with_dst_lens))
        out_n = 1029
        idx_arr = rng.integers(-4, total_rows + 2, size=out_n, dtype=np.int32)
        idx_arr[0] = 0       # RG0 empty string
        idx_arr[1] = 128     # RG1 NULL
        idx_arr[2] = -1      # negative sentinel
        idx_arr[3] = 260     # RG2 long string
        d_idx = gpu.upload(idx_arr)

        exp_strs = [
            None if (int(i) < 0 or int(i) >= total_rows) else all_rows[int(i)] for i in idx_arr
        ]
        exp_chars, exp_off, exp_len, exp_vb = _build_varchar_buffers(exp_strs)
        total_exp_bytes = int(exp_chars.nbytes)

        d_dst_off = gpu.alloc((out_n + 1) * 4, fill_byte=0xDD)
        d_dst_len = gpu.alloc(out_n * 4, fill_byte=0xDD) if with_dst_lens else 0
        out_words = (out_n + 63) // 64
        d_dst_vb = gpu.alloc(out_words * 8, fill_byte=0xDD)

        meta_before = _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_META_PASSES)
        fast_before = _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)

        dst_v = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=None,
            offsets=d_dst_off,
            lengths=d_dst_len or None,
            valid_bits=d_dst_vb,
            byte_count=0,
        )
        dst_v._reserved_m2 = _GATHER_VARCHAR_PROBE_REQ_TAG
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
            )
            == TENZZA_PRIM_OK
        )
        assert dst_v.byte_count == total_exp_bytes
        assert dst_v.has_nulls == 1
        assert (dst_v._reserved_m2 & _GATHER_TAG_MASK) == _GATHER_VARCHAR_PROBE_PREFIX

        # Undersized Mode B reports exact byte_count without dropping the probe token.
        d_small = gpu.alloc(max(1, total_exp_bytes - 1))
        dst_v.d_data = d_small
        dst_v.byte_count = total_exp_bytes - 1
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
            )
            == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS
        )
        assert dst_v.byte_count == total_exp_bytes

        # Full Mode B reuses Mode A's precomputed offsets/lengths (0 duplicate meta passes).
        d_dst_chars = gpu.alloc(max(1, total_exp_bytes), fill_byte=0xAA)
        dst_v.d_data = d_dst_chars
        dst_v.byte_count = total_exp_bytes
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
            )
            == TENZZA_PRIM_OK
        )
        assert dst_v.row_count == out_n
        assert dst_v.byte_count == total_exp_bytes
        assert dst_v.has_nulls == 1
        assert dst_v._reserved_m2 == 0

        meta_after = _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_META_PASSES)
        fast_after = _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)
        assert meta_after - meta_before == 1
        assert fast_after - fast_before == 1

        got_off = gpu.download(d_dst_off, out_n + 1, np.uint32)
        got_chars = gpu.download(d_dst_chars, total_exp_bytes, np.uint8).tobytes()
        got_words = gpu.download(d_dst_vb, out_words, np.uint64)
        got_vb = _unpack_valid_bits(got_words, out_n)
        np.testing.assert_array_equal(got_off, exp_off)
        if with_dst_lens:
            np.testing.assert_array_equal(gpu.download(d_dst_len, out_n, np.uint32), exp_len)
        np.testing.assert_array_equal(got_vb, exp_vb)
        assert (int(got_words[-1]) >> (out_n & 63)) == 0
        assert got_chars == exp_chars.tobytes()

        # 2) Direct single-call Mode B (_reserved_m2 == 0) remains 100% backward-compatible.
        d_seq_off = gpu.alloc((total_rows + 1) * 4, fill_byte=0xFF)
        d_seq_vb = gpu.alloc(((total_rows + 63) // 64) * 8, fill_byte=0xFF)
        exp_all_chars, exp_all_off, _, exp_all_vb = _build_varchar_buffers(all_rows)
        d_seq_chars = gpu.alloc(max(1, int(exp_all_chars.nbytes)), fill_byte=0x77)
        dst_direct = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=d_seq_chars,
            offsets=d_seq_off,
            lengths=None,
            valid_bits=d_seq_vb,
            byte_count=int(exp_all_chars.nbytes),
        )
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), None, total_rows, 0, ctypes.byref(dst_direct), 0
            )
            == TENZZA_PRIM_OK
        )
        assert dst_direct.byte_count == int(exp_all_chars.nbytes)
        np.testing.assert_array_equal(
            gpu.download(d_seq_off, total_rows + 1, np.uint32), exp_all_off
        )
        np.testing.assert_array_equal(
            _unpack_valid_bits(gpu.download(d_seq_vb, (total_rows + 63) // 64, np.uint64), total_rows),
            exp_all_vb,
        )
        assert gpu.download(d_seq_chars, int(exp_all_chars.nbytes), np.uint8).tobytes() == exp_all_chars.tobytes()
    finally:
        freed = ctypes.c_uint64(0)
        invalidate_table(table_hash, ctypes.byref(freed))


def test_gather_fixed_null_free_and_batched_single_fence(prim_lib, gpu):
    rng = np.random.default_rng(2026)
    src_n = 2048
    out_n = 4099
    idx_valid = rng.integers(0, src_n, size=out_n, dtype=np.int32)
    d_idx = gpu.upload(idx_valid)

    # 1) Null-free fixed gather (d_dst_valid == None, d_src_valid == None, allow_null_sentinel == 0)
    nf_before = _query_gather_stat(prim_lib, _STAT_NULL_FREE_FIXED_LAUNCHES)
    enq_before = _query_gather_stat(prim_lib, _STAT_BATCH_ENQUEUES)
    fl_before = _query_gather_stat(prim_lib, _STAT_BATCH_FLUSHES)

    src_arrays = [rng.integers(-1_000_000, 1_000_000, size=src_n, dtype=np.int64) for _ in range(16)]
    d_srcs = [gpu.upload(a) for a in src_arrays]
    d_dsts = [gpu.alloc(out_n * 8, fill_byte=0xCC) for _ in range(16)]

    active_token = 0
    for c in range(16):
        sv = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=src_n, data=d_srcs[c])
        dv = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_dsts[c], valid_bits=None)
        dv._reserved_m2 = _GATHER_BATCH_START_TAG if active_token == 0 else active_token
        rc = prim_lib.tenzza_prim_gather(
            ctypes.byref(sv), ctypes.c_void_p(d_idx), out_n, 0, ctypes.byref(dv), 0
        )
        assert rc == TENZZA_PRIM_OK
        assert (dv._reserved_m2 & _GATHER_TAG_MASK) == _GATHER_BATCH_ACTIVE_PREFIX
        active_token = int(dv._reserved_m2)

    dummy_src = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0)
    flush_dst = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0)
    flush_dst._reserved_m2 = _GATHER_BATCH_FLUSH_PREFIX | (active_token & 0xFFFFFFFF)
    assert (
        prim_lib.tenzza_prim_gather(
            ctypes.byref(dummy_src), None, 0, 0, ctypes.byref(flush_dst), 0
        )
        == TENZZA_PRIM_OK
    )
    assert int(flush_dst._reserved_m2) == 0  # 0 columns had NULLs

    assert _query_gather_stat(prim_lib, _STAT_NULL_FREE_FIXED_LAUNCHES) - nf_before == 16
    assert _query_gather_stat(prim_lib, _STAT_BATCH_ENQUEUES) - enq_before == 16
    assert _query_gather_stat(prim_lib, _STAT_BATCH_FLUSHES) - fl_before == 1

    for c in range(16):
        np.testing.assert_array_equal(gpu.download(d_dsts[c], out_n, np.int64), src_arrays[c][idx_valid])

    # 2) Mixed batch with nullable + sentinel columns checks exact per-column has_nulls bitmask & zero tail bits
    idx_sent = idx_valid.copy()
    idx_sent[0] = -1
    idx_sent[-1] = -1
    d_idx_sent = gpu.upload(idx_sent)
    out_words = (out_n + 63) // 64
    d_vb0 = gpu.alloc(out_words * 8, fill_byte=0xFF)
    d_vb1 = gpu.alloc(out_words * 8, fill_byte=0xFF)
    d_out0 = gpu.alloc(out_n * 8, fill_byte=0x55)
    d_out1 = gpu.alloc(out_n * 8, fill_byte=0x55)

    # Col 0: non-null indices (valid_bits allocated, has_nulls == 0); Col 1: sentinel indices (has_nulls == 1)
    sv0 = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=src_n, data=d_srcs[0])
    dv0 = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_out0, valid_bits=d_vb0)
    dv0._reserved_m2 = _GATHER_BATCH_START_TAG
    assert (
        prim_lib.tenzza_prim_gather(
            ctypes.byref(sv0), ctypes.c_void_p(d_idx), out_n, 0, ctypes.byref(dv0), 0
        )
        == TENZZA_PRIM_OK
    )
    tok = int(dv0._reserved_m2)

    sv1 = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=src_n, data=d_srcs[1])
    dv1 = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_out1, valid_bits=d_vb1)
    dv1._reserved_m2 = tok
    assert (
        prim_lib.tenzza_prim_gather(
            ctypes.byref(sv1), ctypes.c_void_p(d_idx_sent), out_n, 1, ctypes.byref(dv1), 0
        )
        == TENZZA_PRIM_OK
    )

    flush2 = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0)
    flush2._reserved_m2 = _GATHER_BATCH_FLUSH_PREFIX | (tok & 0xFFFFFFFF)
    assert (
        prim_lib.tenzza_prim_gather(
            ctypes.byref(dummy_src), None, 0, 0, ctypes.byref(flush2), 0
        )
        == TENZZA_PRIM_OK
    )
    assert int(flush2._reserved_m2) == 0b10  # bit 0 == 0, bit 1 == 1

    w0 = gpu.download(d_vb0, out_words, np.uint64)
    w1 = gpu.download(d_vb1, out_words, np.uint64)
    assert (int(w0[-1]) >> (out_n & 63)) == 0
    assert (int(w1[-1]) >> (out_n & 63)) == 0
    assert bool(np.all(_unpack_valid_bits(w0, out_n)))
    got_v1 = _unpack_valid_bits(w1, out_n)
    assert not bool(got_v1[0]) and not bool(got_v1[-1])
    assert bool(np.all(got_v1[1:-1]))


def _bind_column_store_vnative_api(prim_lib):
    prim_lib.tenzza_storage_column_store_api.argtypes = []
    prim_lib.tenzza_storage_column_store_api.restype = ctypes.c_void_p
    api_ptr = prim_lib.tenzza_storage_column_store_api()
    assert api_ptr
    vtable = ctypes.cast(api_ptr, ctypes.POINTER(ctypes.c_void_p))
    upload_vnative = ctypes.CFUNCTYPE(
        ctypes.c_int,
        _TenzzaColKey,
        ctypes.POINTER(_TenzzaVarcharNativeSegInput),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
    )(vtable[14])
    invalidate_table = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)
    )(vtable[18])
    return upload_vnative, invalidate_table


def _upload_vnative_rows(upload_vnative, table_hash: int, col_idx: int, rows: list[str | None]) -> None:
    c_bytes, c_offs, _, c_valid = _build_varchar_buffers(rows)
    has_null = not bool(np.all(c_valid))
    v_words = _pack_valid_bits(c_valid) if has_null else np.zeros(0, dtype=np.uint64)
    seg_inputs = (_TenzzaVarcharNativeSegInput * 1)()
    seg_inputs[0] = _TenzzaVarcharNativeSegInput(
        row_start=0,
        row_count=len(rows),
        encoding=3,  # TENZZA_VNATIVE_SEG_FALLBACK_FLAT
        bit_width=0,
        has_symtable=0,
        seg_has_null=1 if has_null else 0,
        valid_kind=2 if has_null else 0,
        num_entries=0,
        empty_code=0xFFFFFFFF,
        packed_bytes=0,
        packed_ptr=None,
        idx_count=len(rows) + 1,
        bytes_len=int(c_bytes.nbytes),
        idx_ptr=c_offs.ctypes.data,
        bytes_ptr=c_bytes.ctypes.data if c_bytes.nbytes > 0 else None,
        valid_bytes=int(v_words.nbytes),
        valid_bits_ptr=v_words.ctypes.data if has_null else None,
    )
    ck = _TenzzaColKey(table_hash=table_hash, row_count=len(rows), col_idx=col_idx, _pad=0)
    assert upload_vnative(ck, seg_inputs, 1, len(rows), 1 if has_null else 0) == 0


def test_gather_varchar_mode_a_unopted_and_zero_byte_reuse(prim_lib, gpu):
    """Unopted-in Mode A (_reserved_m2 == 0) and zero-byte Mode A never leave stale probe tokens."""
    vocab: list[str | None] = [
        "",
        None,
        "tiny",
        "long-warp-coop-payload-exceeding-16-bytes-for-reuse-check",
        "utf8-\u4e2d\u6587-reused-buffer-test",
    ]
    chars, offsets, lengths, src_valid = _build_varchar_buffers(vocab)
    d_chars = gpu.upload(chars)
    d_off = gpu.upload(offsets)
    d_len = gpu.upload(lengths)
    d_src_vb = gpu.upload(_pack_valid_bits(src_valid))

    src_flat = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=len(vocab),
        data=d_chars,
        offsets=d_off,
        lengths=d_len,
        valid_bits=d_src_vb,
        byte_count=int(chars.nbytes),
        has_nulls=1,
    )

    out_n = 131
    out_words = (out_n + 63) // 64
    idx_zero = np.array([0 if i % 3 == 0 else (1 if i % 3 == 1 else -1) for i in range(out_n)], dtype=np.int32)
    idx_v1 = np.array([2 if i % 2 == 0 else 0 for i in range(out_n)], dtype=np.int32)
    idx_v2 = np.array(
        [-1 if i % 5 == 0 else (3 if i % 4 == 0 else (4 if i % 3 == 0 else (1 if i % 7 == 0 else 0)))
         for i in range(out_n)],
        dtype=np.int32,
    )
    exp_v2_strs = [None if (int(i) < 0 or vocab[int(i)] is None) else vocab[int(i)] for i in idx_v2]
    exp_v2_chars, exp_v2_off, exp_v2_len, exp_v2_vb = _build_varchar_buffers(exp_v2_strs)
    bytes_v1 = sum(len(vocab[int(i)].encode("utf-8")) for i in idx_v1 if vocab[int(i)] is not None)
    bytes_v2 = int(exp_v2_chars.nbytes)
    assert bytes_v1 > 0 and bytes_v2 > bytes_v1

    d_idx = gpu.upload(idx_zero)
    d_dst_off = gpu.alloc((out_n + 1) * 4, fill_byte=0xEE)
    d_dst_len = gpu.alloc(out_n * 4, fill_byte=0xEE)
    d_dst_vb = gpu.alloc(out_words * 8, fill_byte=0xEE)
    d_dst_chars = gpu.alloc(bytes_v2, fill_byte=0xAA)

    def _overwrite_idx(arr: np.ndarray) -> None:
        c_arr = np.ascontiguousarray(arr, dtype=np.int32)
        assert (
            gpu.engine.tenzza_memcpy_h2d(
                ctypes.c_void_p(d_idx), ctypes.c_void_p(c_arr.ctypes.data), c_arr.nbytes, 0
            )
            == 0
        )

    def _exercise_source(src_view: TenzzaColumnView, fast_metric: int) -> None:
        # 1) total_bytes == 0 with unopted-in (_reserved_m2 == 0) AND opted-in (_reserved_m2 == TZVR)
        _overwrite_idx(idx_zero)
        for req_tag in (0, _GATHER_VARCHAR_PROBE_REQ_TAG):
            dst_v = _make_col_view(
                dtype=TENZZA_DTYPE_VARCHAR,
                row_count=0,
                data=None,
                offsets=d_dst_off,
                lengths=d_dst_len,
                valid_bits=d_dst_vb,
                byte_count=0,
            )
            dst_v._reserved_m2 = req_tag
            rc = prim_lib.tenzza_prim_gather(
                ctypes.byref(src_view), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
            )
            assert rc == TENZZA_PRIM_OK
            assert dst_v.byte_count == 0
            assert dst_v.has_nulls == 1
            assert dst_v._reserved_m2 == 0

        # 2) total_bytes > 0 abandoned Mode A with _reserved_m2 == 0 -> mutate d_idx in-place
        #    with longer strings + -1 sentinels -> reuse exact same dst_v for Mode B.
        _overwrite_idx(idx_v1)
        dst_v = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=None,
            offsets=d_dst_off,
            lengths=d_dst_len,
            valid_bits=d_dst_vb,
            byte_count=0,
        )
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_view), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
            )
            == TENZZA_PRIM_OK
        )
        assert dst_v.byte_count == bytes_v1
        assert dst_v._reserved_m2 == 0  # untouched when unopted-in

        fast_before = _query_gather_stat(prim_lib, fast_metric)
        _overwrite_idx(idx_v2)
        dst_v.d_data = d_dst_chars
        dst_v.byte_count = bytes_v2
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_view), ctypes.c_void_p(d_idx), out_n, 1, ctypes.byref(dst_v), 0
            )
            == TENZZA_PRIM_OK
        )
        assert dst_v.row_count == out_n
        assert dst_v.byte_count == bytes_v2
        assert dst_v.has_nulls == 1
        assert dst_v._reserved_m2 == 0
        assert _query_gather_stat(prim_lib, fast_metric) == fast_before

        got_off = gpu.download(d_dst_off, out_n + 1, np.uint32)
        got_len = gpu.download(d_dst_len, out_n, np.uint32)
        got_words = gpu.download(d_dst_vb, out_words, np.uint64)
        got_chars = gpu.download(d_dst_chars, bytes_v2, np.uint8).tobytes()
        np.testing.assert_array_equal(got_off, exp_v2_off)
        np.testing.assert_array_equal(got_len, exp_v2_len)
        np.testing.assert_array_equal(_unpack_valid_bits(got_words, out_n), exp_v2_vb)
        assert (int(got_words[-1]) >> (out_n & 63)) == 0
        assert got_chars == exp_v2_chars.tobytes()

    _exercise_source(src_flat, _STAT_VARCHAR_FLAT_MODE_B_FAST_COPIES)

    upload_vnative, invalidate_table = _bind_column_store_vnative_api(prim_lib)
    table_hash = 0x5040_5445_5354_0100
    _upload_vnative_rows(upload_vnative, table_hash, 0, vocab)
    try:
        src_ref = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=len(vocab),
            storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
        )
        src_ref.store_table_hash = table_hash
        src_ref.store_table_rows = len(vocab)
        src_ref.store_col_idx = 0
        _exercise_source(src_ref, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)
    finally:
        freed = ctypes.c_uint64(0)
        invalidate_table(table_hash, ctypes.byref(freed))


def test_gather_varchar_store_ref_probe_cache_rejects_invalidated_entry(prim_lib, gpu):
    """StoreRef weak_ptr identity rejects stale Mode A tokens after InvalidateTable + re-upload."""
    upload_vnative, invalidate_table = _bind_column_store_vnative_api(prim_lib)
    table_hash = 0x5040_5445_5354_0101
    n_rows = 259
    rows_v1: list[str | None] = [
        None if i % 9 == 0 else ("" if i % 11 == 0 else f"s{i % 10}") for i in range(n_rows)
    ]
    rows_v2: list[str | None] = [
        None if i % 7 == 0 else f"reloaded_longer_payload_{i:04d}_" + ("Q" * (32 + (i % 48)))
        for i in range(n_rows)
    ]

    idx_arr = np.array([(i * 5) % n_rows if i % 13 != 0 else -1 for i in range(n_rows)], dtype=np.int32)
    exp_v1_strs = [None if int(i) < 0 else rows_v1[int(i)] for i in idx_arr]
    exp_v2_strs = [None if int(i) < 0 else rows_v2[int(i)] for i in idx_arr]
    exp_v1_chars, _, _, _ = _build_varchar_buffers(exp_v1_strs)
    exp_v2_chars, exp_v2_off, exp_v2_len, exp_v2_vb = _build_varchar_buffers(exp_v2_strs)
    bytes_v1 = int(exp_v1_chars.nbytes)
    bytes_v2 = int(exp_v2_chars.nbytes)
    assert 0 < bytes_v1 < bytes_v2

    d_idx = gpu.upload(idx_arr)
    d_dst_off = gpu.alloc((n_rows + 1) * 4, fill_byte=0xDD)
    d_dst_len = gpu.alloc(n_rows * 4, fill_byte=0xDD)
    out_words = (n_rows + 63) // 64
    d_dst_vb = gpu.alloc(out_words * 8, fill_byte=0xDD)
    d_buf_small = gpu.alloc(bytes_v1, fill_byte=0xCC)
    d_buf_large = gpu.alloc(bytes_v2, fill_byte=0xBB)

    src_ref = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=n_rows,
        storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF,
        has_nulls=1,
    )
    src_ref.store_table_hash = table_hash
    src_ref.store_table_rows = n_rows
    src_ref.store_col_idx = 0

    try:
        # Subcase A: Undersized Mode B after InvalidateTable + re-upload -> fails closed with bytes_v2, 0 OOB.
        _upload_vnative_rows(upload_vnative, table_hash, 0, rows_v1)
        dst_a = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=None,
            offsets=d_dst_off,
            lengths=d_dst_len,
            valid_bits=d_dst_vb,
            byte_count=0,
        )
        dst_a._reserved_m2 = _GATHER_VARCHAR_PROBE_REQ_TAG
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), ctypes.c_void_p(d_idx), n_rows, 1, ctypes.byref(dst_a), 0
            )
            == TENZZA_PRIM_OK
        )
        assert dst_a.byte_count == bytes_v1
        assert (dst_a._reserved_m2 & _GATHER_TAG_MASK) == _GATHER_VARCHAR_PROBE_PREFIX

        freed = ctypes.c_uint64(0)
        assert invalidate_table(table_hash, ctypes.byref(freed)) == 0
        _upload_vnative_rows(upload_vnative, table_hash, 0, rows_v2)

        fast_before = _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)
        dst_a.d_data = d_buf_small
        dst_a.byte_count = bytes_v1
        rc_stale_small = prim_lib.tenzza_prim_gather(
            ctypes.byref(src_ref), ctypes.c_void_p(d_idx), n_rows, 1, ctypes.byref(dst_a), 0
        )
        assert rc_stale_small == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS
        assert dst_a.byte_count == bytes_v2
        assert dst_a._reserved_m2 == 0
        assert _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES) == fast_before

        # Subcase B: Adequately sized Mode B with stale token -> rejects weak_ptr, returns exact v2 strings.
        assert invalidate_table(table_hash, ctypes.byref(freed)) == 0
        _upload_vnative_rows(upload_vnative, table_hash, 0, rows_v1)
        dst_b = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=None,
            offsets=d_dst_off,
            lengths=d_dst_len,
            valid_bits=d_dst_vb,
            byte_count=0,
        )
        dst_b._reserved_m2 = _GATHER_VARCHAR_PROBE_REQ_TAG
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), ctypes.c_void_p(d_idx), n_rows, 1, ctypes.byref(dst_b), 0
            )
            == TENZZA_PRIM_OK
        )
        assert (dst_b._reserved_m2 & _GATHER_TAG_MASK) == _GATHER_VARCHAR_PROBE_PREFIX

        assert invalidate_table(table_hash, ctypes.byref(freed)) == 0
        _upload_vnative_rows(upload_vnative, table_hash, 0, rows_v2)

        fast_before_b = _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES)
        dst_b.d_data = d_buf_large
        dst_b.byte_count = bytes_v2
        assert (
            prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), ctypes.c_void_p(d_idx), n_rows, 1, ctypes.byref(dst_b), 0
            )
            == TENZZA_PRIM_OK
        )
        assert dst_b.row_count == n_rows
        assert dst_b.byte_count == bytes_v2
        assert dst_b._reserved_m2 == 0
        assert _query_gather_stat(prim_lib, _STAT_VARCHAR_STORE_MODE_B_FAST_COPIES) == fast_before_b

        np.testing.assert_array_equal(gpu.download(d_dst_off, n_rows + 1, np.uint32), exp_v2_off)
        np.testing.assert_array_equal(gpu.download(d_dst_len, n_rows, np.uint32), exp_v2_len)
        got_words = gpu.download(d_dst_vb, out_words, np.uint64)
        np.testing.assert_array_equal(_unpack_valid_bits(got_words, n_rows), exp_v2_vb)
        assert (int(got_words[-1]) >> (n_rows & 63)) == 0
        assert gpu.download(d_buf_large, bytes_v2, np.uint8).tobytes() == exp_v2_chars.tobytes()
    finally:
        freed = ctypes.c_uint64(0)
        invalidate_table(table_hash, ctypes.byref(freed))


def test_gpu_store_shared_mutex_concurrent_reader_writer_invalidation(prim_lib, gpu):
    """Stress GpuStoreManager::mu (std::shared_mutex) under concurrent readers + writers/invalidations."""
    upload_vnative, invalidate_table = _bind_column_store_vnative_api(prim_lib)
    hash_static = 0x5040_5445_5354_0201
    hash_churn = 0x5040_5445_5354_0202
    n_rows = 128

    rows_static: list[str | None] = [
        None if i % 8 == 0 else f"static_row_{i:03d}_payload_abcdef" for i in range(n_rows)
    ]
    rows_gen0: list[str | None] = [
        None if i % 6 == 0 else f"g0_{i:03d}" for i in range(n_rows)
    ]
    rows_gen1: list[str | None] = [
        None if i % 5 == 0 else f"gen1_extended_payload_{i:03d}_" + ("Z" * 24) for i in range(n_rows)
    ]

    exp_static_chars, _, _, _ = _build_varchar_buffers(rows_static)
    exp_g0_chars, _, _, _ = _build_varchar_buffers(rows_gen0)
    exp_g1_chars, _, _, _ = _build_varchar_buffers(rows_gen1)
    max_bytes = max(int(exp_static_chars.nbytes), int(exp_g0_chars.nbytes), int(exp_g1_chars.nbytes))
    out_words = (n_rows + 63) // 64

    _upload_vnative_rows(upload_vnative, hash_static, 0, rows_static)
    _upload_vnative_rows(upload_vnative, hash_churn, 0, rows_gen0)

    # Pre-allocate per-reader buffers on main thread (EngineGpuMemory._ptrs is single-threaded).
    num_readers = 4
    reader_bufs = [
        (
            gpu.alloc((n_rows + 1) * 4),
            gpu.alloc(n_rows * 4),
            gpu.alloc(out_words * 8),
            gpu.alloc(max_bytes),
        )
        for _ in range(num_readers)
    ]

    def _run_reader(rid: int, target_hash: int, expect_set: set[bytes], allow_evicted: bool) -> None:
        d_off, d_len, d_vb, d_chars = reader_bufs[rid]
        src_ref = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=n_rows,
            storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF,
            has_nulls=1,
        )
        src_ref.store_table_hash = target_hash
        src_ref.store_table_rows = n_rows
        src_ref.store_col_idx = 0
        for _ in range(18):
            dst_v = _make_col_view(
                dtype=TENZZA_DTYPE_VARCHAR,
                row_count=0,
                data=None,
                offsets=d_off,
                lengths=d_len,
                valid_bits=d_vb,
                byte_count=0,
            )
            dst_v._reserved_m2 = _GATHER_VARCHAR_PROBE_REQ_TAG
            rc_a = prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), None, n_rows, 0, ctypes.byref(dst_v), 0
            )
            if rc_a == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS:
                assert allow_evicted
                continue
            assert rc_a == TENZZA_PRIM_OK
            dst_v.d_data = d_chars
            dst_v.byte_count = max_bytes
            rc_b = prim_lib.tenzza_prim_gather(
                ctypes.byref(src_ref), None, n_rows, 0, ctypes.byref(dst_v), 0
            )
            if rc_b == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS:
                assert allow_evicted
                continue
            assert rc_b == TENZZA_PRIM_OK
            assert dst_v._reserved_m2 == 0
            got = gpu.download(d_chars, int(dst_v.byte_count), np.uint8).tobytes()
            assert got in expect_set

    def _run_writer(wid: int) -> None:
        freed = ctypes.c_uint64(0)
        for step in range(16):
            if step % 2 == 0:
                assert invalidate_table(hash_churn, ctypes.byref(freed)) == 0
            rows = rows_gen0 if ((step + wid) % 2 == 0) else rows_gen1
            _upload_vnative_rows(upload_vnative, hash_churn, 0, rows)

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(_run_reader, 0, hash_static, {exp_static_chars.tobytes()}, False),
                pool.submit(_run_reader, 1, hash_static, {exp_static_chars.tobytes()}, False),
                pool.submit(
                    _run_reader,
                    2,
                    hash_churn,
                    {exp_g0_chars.tobytes(), exp_g1_chars.tobytes()},
                    True,
                ),
                pool.submit(
                    _run_reader,
                    3,
                    hash_churn,
                    {exp_g0_chars.tobytes(), exp_g1_chars.tobytes()},
                    True,
                ),
                pool.submit(_run_writer, 0),
                pool.submit(_run_writer, 1),
            ]
            for fut in futs:
                fut.result()
    finally:
        freed = ctypes.c_uint64(0)
        invalidate_table(hash_static, ctypes.byref(freed))
        invalidate_table(hash_churn, ctypes.byref(freed))
