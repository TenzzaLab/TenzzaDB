# SPDX-License-Identifier: Apache-2.0
"""C ABI unit tests for Lakehouse 3-tier GPU I/O and GPU-native Parquet inner page decoder.

Exercises ``tenzza_lakehouse_io_{probe_transport,read_batch,release_fd}`` and
``tenzza_parquet_decode_page_batch`` (DEF_LEVELS_RLE V1/V2, PLAIN fixed/bool/FLBA/VARCHAR,
RLE_DICTIONARY fixed + VARCHAR flat + VARCHAR emit_dict_codes_only, DELTA_BINARY_PACKED,
and BYTE_STREAM_SPLIT) via ``ctypes`` against pure-Python Parquet reference encoders.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import os
from pathlib import Path
import random
import struct
import sys

import numpy as np
import pytest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from engine_mem import EngineGpuMemory

PROJECT_ROOT = THIS_DIR.parents[1]
ENGINE_LIB_PATH = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"

# TenzzaStatus (engine/include/tenzza_version.h)
TENZZA_OK = 0
TENZZA_ERR_INVALID_ARG = -1
TENZZA_ERR_UNSUPPORTED = -2
TENZZA_ERR_EMPTY_OR_BOUNDS = -6
TENZZA_ERR_BUFFER_TOO_SMALL = -7
TENZZA_ERR_CORRUPT_INPUT = -9

# TenzzaDType (engine/include/tenzza_types.h)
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

# TenzzaParquetInnerEncoding (engine/include/tenzza_storage_api.h)
TENZZA_PQ_ENC_PLAIN = 0
TENZZA_PQ_ENC_RLE_DICTIONARY = 1
TENZZA_PQ_ENC_DELTA_BINARY_PACKED = 2
TENZZA_PQ_ENC_BYTE_STREAM_SPLIT = 3

# Page / Column flags
PQ_PAGE_FLAG_HAS_NULLS = 1 << 0
PQ_PAGE_FLAG_IS_V2_DEF = 1 << 1
PQ_PAGE_FLAG_IS_FLBA = 1 << 2
PQ_COL_FLAG_EMIT_DICT_CODES_ONLY = 1 << 0


class TenzzaLakehouseIoReadReq(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("file_offset", ctypes.c_uint64),
        ("byte_length", ctypes.c_uint64),
        ("d_dst_buf", ctypes.c_void_p),
    ]


class TenzzaParquetPageDecodeReq(ctypes.Structure):
    _fields_ = [
        ("d_page_bytes", ctypes.c_void_p),
        ("d_def_bytes", ctypes.c_void_p),
        ("page_byte_len", ctypes.c_uint32),
        ("def_byte_len", ctypes.c_uint32),
        ("num_values", ctypes.c_uint32),
        ("row_offset", ctypes.c_uint32),
        ("encoding", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("physical_byte_width", ctypes.c_uint16),
        ("dict_bit_width", ctypes.c_uint16),
        ("reserved", ctypes.c_uint64),
    ]


class TenzzaParquetColDecodeOut(ctypes.Structure):
    _fields_ = [
        ("d_out_data", ctypes.c_void_p),
        ("d_out_valid_bits", ctypes.c_void_p),
        ("d_out_offsets", ctypes.c_void_p),
        ("d_out_lengths", ctypes.c_void_p),
        ("d_dict_bytes", ctypes.c_void_p),
        ("total_rows", ctypes.c_uint64),
        ("dict_byte_len", ctypes.c_uint32),
        ("dict_num_values", ctypes.c_uint32),
        ("dst_dtype", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("out_data_cap_bytes", ctypes.c_uint64),
        ("h_out_null_count", ctypes.POINTER(ctypes.c_uint64)),
    ]


assert ctypes.sizeof(TenzzaLakehouseIoReadReq) == 32
assert ctypes.sizeof(TenzzaParquetPageDecodeReq) == 48
assert ctypes.sizeof(TenzzaParquetColDecodeOut) == 80


# =============================================================================
# Pure-Python Parquet Reference Encoders (Zero External Dependencies)
# =============================================================================


def encode_uleb128(value: int) -> bytes:
    assert value >= 0
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def encode_zigzag_uleb128(value: int) -> bytes:
    zz = ((-value) * 2) - 1 if value < 0 else value * 2
    return encode_uleb128(zz)


def bitpack_values(values: list[int], bit_width: int) -> bytes:
    """Packs `len(values)` (multiple of 8) LSB-first `bit_width`-bit unsigned integers."""
    assert len(values) % 8 == 0
    if bit_width == 0:
        return b""
    total_bits = len(values) * bit_width
    out = bytearray((total_bits + 7) // 8)
    bit_pos = 0
    mask = (1 << bit_width) - 1
    for v in values:
        u = int(v) & mask
        rem = bit_width
        while rem > 0:
            byte_idx = bit_pos >> 3
            shift = bit_pos & 7
            take = min(rem, 8 - shift)
            out[byte_idx] |= (u & ((1 << take) - 1)) << shift
            u >>= take
            bit_pos += take
            rem -= take
    return bytes(out)


def encode_rle_bp_hybrid(values: list[int], bit_width: int, mode: str = "mixed") -> bytes:
    """Encodes unsigned values into Parquet RLE/Bit-Packed hybrid payload (without length prefix)."""
    if not values:
        return b""
    if bit_width == 0:
        return b""
    byte_width = (bit_width + 7) // 8
    out = bytearray()

    if mode == "rle":
        i = 0
        n = len(values)
        while i < n:
            v = values[i]
            j = i + 1
            while j < n and values[j] == v:
                j += 1
            run_len = j - i
            out.extend(encode_uleb128(run_len << 1))
            out.extend(int(v).to_bytes(byte_width, "little"))
            i = j
        return bytes(out)

    if mode == "bp":
        padded = list(values)
        while len(padded) % 8 != 0:
            padded.append(0)
        num_groups = len(padded) // 8
        out.extend(encode_uleb128((num_groups << 1) | 1))
        out.extend(bitpack_values(padded, bit_width))
        return bytes(out)

    # Mixed mode: emit RLE for runs >= 8 and bit-packed groups for irregular spans.
    i = 0
    n = len(values)
    while i < n:
        v = values[i]
        j = i + 1
        while j < n and values[j] == v:
            j += 1
        if j - i >= 8:
            run_len = j - i
            out.extend(encode_uleb128(run_len << 1))
            out.extend(int(v).to_bytes(byte_width, "little"))
            i = j
        else:
            bp_vals: list[int] = []
            while i < n:
                v2 = values[i]
                k = i + 1
                while k < n and values[k] == v2:
                    k += 1
                if k - i >= 8 and len(bp_vals) > 0 and (len(bp_vals) % 8 == 0):
                    break
                bp_vals.append(values[i])
                i += 1
            while len(bp_vals) % 8 != 0:
                bp_vals.append(0)
            num_groups = len(bp_vals) // 8
            out.extend(encode_uleb128((num_groups << 1) | 1))
            out.extend(bitpack_values(bp_vals, bit_width))
    return bytes(out)


def encode_def_levels(valid_mask: list[bool], *, is_v2: bool = False, mode: str = "mixed") -> bytes:
    bits = [1 if v else 0 for v in valid_mask]
    raw = encode_rle_bp_hybrid(bits, 1, mode=mode)
    if is_v2:
        return raw
    return struct.pack("<I", len(raw)) + raw


def pack_expected_valid_bits(valid_mask: list[bool]) -> np.ndarray:
    n = len(valid_mask)
    words = np.zeros((n + 63) // 64, dtype=np.uint64)
    for idx, ok in enumerate(valid_mask):
        if ok:
            words[idx >> 6] |= np.uint64(1) << np.uint64(idx & 63)
    return words


def encode_plain_bool(values: list[bool]) -> bytes:
    out = bytearray((len(values) + 7) // 8)
    for idx, v in enumerate(values):
        if v:
            out[idx >> 3] |= 1 << (idx & 7)
    return bytes(out)


def encode_flba_be_signed(val: int, width: int) -> bytes:
    return int(val).to_bytes(width, byteorder="big", signed=True)


def encode_plain_varchar(strings: list[bytes]) -> bytes:
    out = bytearray()
    for s in strings:
        out.extend(struct.pack("<I", len(s)))
        out.extend(s)
    return bytes(out)


def encode_rle_dict_page(
    indices: list[int], bit_width: int, *, include_header_byte: bool = True, mode: str = "mixed"
) -> bytes:
    payload = encode_rle_bp_hybrid(indices, bit_width, mode=mode)
    if include_header_byte:
        return bytes([bit_width]) + payload
    return payload


def encode_delta_binary_packed(
    values: list[int],
    *,
    block_size: int = 128,
    miniblocks_per_block: int = 4,
    wrap_bits: int = 64,
) -> bytes:
    """Exact Apache Parquet DELTA_BINARY_PACKED encoder supporting signed/negative deltas."""
    assert block_size % 128 == 0
    assert block_size % miniblocks_per_block == 0
    vals_per_mb = block_size // miniblocks_per_block
    assert vals_per_mb % 32 == 0
    mask = (1 << wrap_bits) - 1
    sign_bit = 1 << (wrap_bits - 1)

    def to_signed(u: int) -> int:
        u &= mask
        return u - (1 << wrap_bits) if (u & sign_bit) else u

    out = bytearray()
    out.extend(encode_uleb128(block_size))
    out.extend(encode_uleb128(miniblocks_per_block))
    out.extend(encode_uleb128(len(values)))
    first_val = to_signed(values[0]) if values else 0
    out.extend(encode_zigzag_uleb128(first_val))

    if len(values) <= 1:
        return bytes(out)

    deltas = [to_signed(values[i] - values[i - 1]) for i in range(1, len(values))]
    pos = 0
    while pos < len(deltas):
        block = deltas[pos : pos + block_size]
        min_delta = min(block)
        out.extend(encode_zigzag_uleb128(min_delta))

        rel = [(d - min_delta) & mask for d in block]
        mb_bitwidths: list[int] = []
        mb_chunks: list[list[int]] = []
        for mb in range(miniblocks_per_block):
            start = mb * vals_per_mb
            if start >= len(rel):
                mb_bitwidths.append(0)
                mb_chunks.append([])
            else:
                chunk = rel[start : start + vals_per_mb]
                bw = max((v.bit_length() for v in chunk), default=0)
                mb_bitwidths.append(bw)
                padded = list(chunk) + [0] * (vals_per_mb - len(chunk))
                mb_chunks.append(padded)

        out.extend(bytes(mb_bitwidths))
        for bw, chunk in zip(mb_bitwidths, mb_chunks):
            if chunk:
                out.extend(bitpack_values(chunk, bw))
        pos += block_size
    return bytes(out)


def encode_byte_stream_split(elements: list[bytes], width: int) -> bytes:
    n = len(elements)
    out = bytearray(n * width)
    for idx, elem in enumerate(elements):
        assert len(elem) == width
        for b in range(width):
            out[b * n + idx] = elem[b]
    return bytes(out)


def i128_to_lo_hi(val: int) -> tuple[int, int]:
    u = val & ((1 << 128) - 1)
    lo = u & ((1 << 64) - 1)
    hi_u = u >> 64
    hi = hi_u - (1 << 64) if hi_u >= (1 << 63) else hi_u
    return lo, hi


# =============================================================================
# Engine Loader & Fixtures
# =============================================================================


def _load_engine() -> ctypes.CDLL:
    if not ENGINE_LIB_PATH.exists():
        pytest.skip(f"Native engine not built at {ENGINE_LIB_PATH}")
    lib = ctypes.CDLL(str(ENGINE_LIB_PATH))

    lib.tenzza_lakehouse_io_probe_transport.argtypes = [ctypes.c_int32]
    lib.tenzza_lakehouse_io_probe_transport.restype = ctypes.c_int32

    lib.tenzza_lakehouse_io_read_batch.argtypes = [
        ctypes.POINTER(TenzzaLakehouseIoReadReq),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.tenzza_lakehouse_io_read_batch.restype = ctypes.c_int32

    lib.tenzza_lakehouse_io_release_fd.argtypes = [ctypes.c_int32]
    lib.tenzza_lakehouse_io_release_fd.restype = None

    lib.tenzza_parquet_decode_page_batch.argtypes = [
        ctypes.POINTER(TenzzaParquetPageDecodeReq),
        ctypes.c_uint32,
        ctypes.POINTER(TenzzaParquetColDecodeOut),
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_parquet_decode_page_batch.restype = ctypes.c_int32
    return lib


@pytest.fixture(scope="module")
def engine_lib() -> ctypes.CDLL:
    return _load_engine()


@pytest.fixture()
def gpu_mem(engine_lib: ctypes.CDLL):
    mem = EngineGpuMemory(engine_lib, device_id=0)
    if mem.device_count() <= 0:
        pytest.skip("No visible GPU device")
    try:
        yield mem
    finally:
        mem.free_all()


def _upload_bytes(mem: EngineGpuMemory, data: bytes) -> int:
    if not data:
        return 0
    arr = np.frombuffer(data, dtype=np.uint8)
    return mem.upload(arr)


# =============================================================================
# Part 1: Lakehouse 3-Tier Direct GPU I/O C ABI Tests
# =============================================================================


@pytest.mark.parametrize("mode", ["pread", "io_uring", "auto", "gds"])
def test_lakehouse_probe_and_release_fd(engine_lib, monkeypatch, capfd, tmp_path, mode):
    monkeypatch.setenv("TENZZA_IO_TRANSPORT", mode)
    capfd.readouterr()
    tier = engine_lib.tenzza_lakehouse_io_probe_transport(0)
    assert capfd.readouterr().err == ""
    assert tier in (0, 1, 2)
    if mode == "pread":
        assert tier == 0
    assert engine_lib.tenzza_lakehouse_io_probe_transport(-1) == TENZZA_ERR_INVALID_ARG

    # release_fd must be safe on valid, repeated, and negative fds.
    p = tmp_path / "sample.bin"
    p.write_bytes(b"hello tenzza lakehouse")
    fd = os.open(p, os.O_RDONLY)
    try:
        engine_lib.tenzza_lakehouse_io_release_fd(fd)
        engine_lib.tenzza_lakehouse_io_release_fd(fd)
    finally:
        os.close(fd)
    engine_lib.tenzza_lakehouse_io_release_fd(-1)


@pytest.mark.parametrize("mode", ["pread", "io_uring", "auto"])
def test_lakehouse_read_batch_multi_wave_reuse_and_concurrency(
    engine_lib, gpu_mem, monkeypatch, tmp_path, mode
):
    monkeypatch.setenv("TENZZA_IO_TRANSPORT", mode)

    # Create a 10 MiB deterministic file (> 8 MiB slab size) to exercise multi-slab + >128 ranges.
    rng = np.random.default_rng(2026)
    file_size = 10 * 1024 * 1024 + 137
    payload = rng.integers(0, 256, size=file_size, dtype=np.uint8).tobytes()
    path = tmp_path / "multi_slab.bin"
    path.write_bytes(payload)

    fd = os.open(path, os.O_RDONLY)
    try:
        # 1) 200 scatter-gather unaligned ranges (> kDepth=128) in a single batch.
        num_reqs = 200
        py_rng = random.Random(42)
        spans: list[tuple[int, int]] = []
        total_out = 0
        for _ in range(num_reqs):
            length = py_rng.randint(17, 13000)
            off = py_rng.randint(0, file_size - length)
            spans.append((off, length))
            total_out += length

        d_dst = gpu_mem.alloc(total_out)
        req_arr = (TenzzaLakehouseIoReadReq * num_reqs)()
        dst_cursor = 0
        expected = bytearray(total_out)
        for i, (off, length) in enumerate(spans):
            req_arr[i] = TenzzaLakehouseIoReadReq(fd, 0, off, length, d_dst + dst_cursor)
            expected[dst_cursor : dst_cursor + length] = payload[off : off + length]
            dst_cursor += length

        # Execute twice to exercise persistent ring / io_uring / PreadPool reuse.
        for _ in range(2):
            used = ctypes.c_int32(-1)
            rc = engine_lib.tenzza_lakehouse_io_read_batch(
                req_arr, num_reqs, None, ctypes.byref(used), 0
            )
            assert rc == TENZZA_OK
            assert used.value in (0, 1, 2)
            got = gpu_mem.download(d_dst, total_out, np.uint8).tobytes()
            assert got == bytes(expected)

        # 2) Large single read > 9 MiB spanning multiple 8 MiB ring slabs.
        big_off = 513
        big_len = 9 * 1024 * 1024 + 4099
        d_big = gpu_mem.alloc(big_len)
        big_req = (TenzzaLakehouseIoReadReq * 1)(
            TenzzaLakehouseIoReadReq(fd, 0, big_off, big_len, d_big)
        )
        used = ctypes.c_int32(-1)
        rc = engine_lib.tenzza_lakehouse_io_read_batch(big_req, 1, None, ctypes.byref(used), 0)
        assert rc == TENZZA_OK
        got_big = gpu_mem.download(d_big, big_len, np.uint8).tobytes()
        assert got_big == payload[big_off : big_off + big_len]

        # 3) Concurrent multi-threaded callers sharing persistent pools.
        def _worker(seed: int) -> None:
            local_mem = EngineGpuMemory(engine_lib, device_id=0)
            try:
                lrng = random.Random(seed)
                n_r = 32
                l_spans = []
                l_tot = 0
                for _ in range(n_r):
                    ln = lrng.randint(100, 8192)
                    of = lrng.randint(0, file_size - ln)
                    l_spans.append((of, ln))
                    l_tot += ln
                d_buf = local_mem.alloc(l_tot)
                reqs = (TenzzaLakehouseIoReadReq * n_r)()
                exp = bytearray(l_tot)
                pos = 0
                for idx, (of, ln) in enumerate(l_spans):
                    reqs[idx] = TenzzaLakehouseIoReadReq(fd, 0, of, ln, d_buf + pos)
                    exp[pos : pos + ln] = payload[of : of + ln]
                    pos += ln
                t_used = ctypes.c_int32(-1)
                rc_w = engine_lib.tenzza_lakehouse_io_read_batch(
                    reqs, n_r, None, ctypes.byref(t_used), 0
                )
                assert rc_w == TENZZA_OK
                assert local_mem.download(d_buf, l_tot, np.uint8).tobytes() == bytes(exp)
            finally:
                local_mem.free_all()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_worker, 100 + w) for w in range(4)]
            for fut in futs:
                fut.result()

        # 4) Bounds / error handling.
        eof_req = (TenzzaLakehouseIoReadReq * 1)(
            TenzzaLakehouseIoReadReq(fd, 0, file_size - 16, 64, d_dst)
        )
        assert (
            engine_lib.tenzza_lakehouse_io_read_batch(eof_req, 1, None, None, 0)
            == TENZZA_ERR_EMPTY_OR_BOUNDS
        )
        assert engine_lib.tenzza_lakehouse_io_read_batch(None, 0, None, None, 0) == TENZZA_OK
        assert (
            engine_lib.tenzza_lakehouse_io_read_batch(eof_req, 1, None, None, -1)
            == TENZZA_ERR_INVALID_ARG
        )
    finally:
        engine_lib.tenzza_lakehouse_io_release_fd(fd)
        os.close(fd)


# =============================================================================
# Part 2: GPU-Native Parquet Inner Page Decoder C ABI Tests
# =============================================================================


@pytest.mark.parametrize(
    "dst_dtype,np_dtype,phys_width",
    [
        (TENZZA_DTYPE_I8, np.int8, 1),
        (TENZZA_DTYPE_I8, np.int8, 4),  # Parquet INT32 -> I8 narrowing
        (TENZZA_DTYPE_I16, np.int16, 2),
        (TENZZA_DTYPE_I16, np.int16, 4),  # Parquet INT32 -> I16 narrowing
        (TENZZA_DTYPE_U8, np.uint8, 4),  # Parquet INT32 -> U8 narrowing
        (TENZZA_DTYPE_U16, np.uint16, 4),  # Parquet INT32 -> U16 narrowing
        (TENZZA_DTYPE_I32, np.int32, 4),
        (TENZZA_DTYPE_U32, np.uint32, 4),
        (TENZZA_DTYPE_I64, np.int64, 8),
        (TENZZA_DTYPE_U64, np.uint64, 8),
        (TENZZA_DTYPE_F32, np.float32, 4),
        (TENZZA_DTYPE_F64, np.float64, 8),
    ],
)
def test_parquet_plain_fixed_and_narrowing(
    engine_lib, gpu_mem, dst_dtype, np_dtype, phys_width
):
    page_sizes = [17, 131, 519]
    total_rows = sum(page_sizes)
    rng = np.random.default_rng(100 + dst_dtype * 13 + phys_width)

    if np.issubdtype(np_dtype, np.floating):
        expected = rng.standard_normal(total_rows).astype(np_dtype)
    elif np.issubdtype(np_dtype, np.signedinteger):
        info = np.iinfo(np_dtype)
        lo = max(int(info.min), -(1 << 30))
        hi = min(int(info.max), (1 << 30))
        expected = rng.integers(lo, hi, size=total_rows, dtype=np.int64).astype(np_dtype)
    else:
        info = np.iinfo(np_dtype)
        hi = min(int(info.max), (1 << 30))
        expected = rng.integers(0, hi, size=total_rows, dtype=np.uint64).astype(np_dtype)

    reqs = (TenzzaParquetPageDecodeReq * len(page_sizes))()
    offset = 0
    for idx, n in enumerate(page_sizes):
        chunk = expected[offset : offset + n]
        if phys_width == 4 and chunk.dtype.itemsize < 4:
            if np.issubdtype(np_dtype, np.signedinteger):
                raw_bytes = chunk.astype(np.int32).tobytes()
            else:
                raw_bytes = chunk.astype(np.uint32).tobytes()
        else:
            raw_bytes = chunk.tobytes()
        d_page = _upload_bytes(gpu_mem, raw_bytes)
        reqs[idx] = TenzzaParquetPageDecodeReq(
            d_page_bytes=d_page,
            d_def_bytes=0,
            page_byte_len=len(raw_bytes),
            def_byte_len=0,
            num_values=n,
            row_offset=offset,
            encoding=TENZZA_PQ_ENC_PLAIN,
            flags=0,
            physical_byte_width=phys_width,
            dict_bit_width=0,
            reserved=0,
        )
        offset += n

    elem_bytes = np.dtype(np_dtype).itemsize
    d_out = gpu_mem.alloc(total_rows * elem_bytes, fill_byte=0xAA)
    valid_words = (total_rows + 63) // 64
    d_valid = gpu_mem.alloc(valid_words * 8, fill_byte=0)
    null_cnt = ctypes.c_uint64(999)

    col_out = TenzzaParquetColDecodeOut(
        d_out_data=d_out,
        d_out_valid_bits=d_valid,
        d_out_offsets=0,
        d_out_lengths=0,
        d_dict_bytes=0,
        total_rows=total_rows,
        dict_byte_len=0,
        dict_num_values=0,
        dst_dtype=dst_dtype,
        flags=0,
        out_data_cap_bytes=total_rows * elem_bytes,
        h_out_null_count=ctypes.pointer(null_cnt),
    )

    rc = engine_lib.tenzza_parquet_decode_page_batch(
        reqs, len(page_sizes), ctypes.byref(col_out), None, 0
    )
    assert rc == TENZZA_OK
    assert null_cnt.value == 0
    got = gpu_mem.download(d_out, total_rows, np_dtype)
    np.testing.assert_array_equal(got, expected)
    got_valid = gpu_mem.download(d_valid, valid_words, np.uint64)
    np.testing.assert_array_equal(got_valid, pack_expected_valid_bits([True] * total_rows))


def test_parquet_plain_bool_and_flba_decimals(engine_lib, gpu_mem):
    # 1) PLAIN BOOL with V1 nulls across unaligned multi-page counts.
    rng = random.Random(77)
    total_rows = 213
    valid = [rng.random() > 0.25 for _ in range(total_rows)]
    vals = [bool(rng.randint(0, 1)) if ok else False for ok in valid]
    splits = [(0, 67), (67, 73), (140, 73)]

    reqs = (TenzzaParquetPageDecodeReq * len(splits))()
    for i, (off, n) in enumerate(splits):
        p_valid = valid[off : off + n]
        p_non_null = [vals[off + j] for j in range(n) if p_valid[j]]
        page_bytes = encode_plain_bool(p_non_null)
        def_bytes = encode_def_levels(p_valid, is_v2=(i % 2 == 1), mode="mixed")
        reqs[i] = TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, page_bytes),
            d_def_bytes=_upload_bytes(gpu_mem, def_bytes),
            page_byte_len=len(page_bytes),
            def_byte_len=len(def_bytes),
            num_values=n,
            row_offset=off,
            encoding=TENZZA_PQ_ENC_PLAIN,
            flags=PQ_PAGE_FLAG_HAS_NULLS | (PQ_PAGE_FLAG_IS_V2_DEF if i % 2 == 1 else 0),
            physical_byte_width=1,
            dict_bit_width=0,
            reserved=0,
        )

    d_out = gpu_mem.alloc(total_rows, fill_byte=0xFF)
    valid_words = (total_rows + 63) // 64
    d_valid = gpu_mem.alloc(valid_words * 8)
    null_cnt = ctypes.c_uint64(0)
    col_out = TenzzaParquetColDecodeOut(
        d_out_data=d_out,
        d_out_valid_bits=d_valid,
        total_rows=total_rows,
        dst_dtype=TENZZA_DTYPE_BOOL,
        out_data_cap_bytes=total_rows,
        h_out_null_count=ctypes.pointer(null_cnt),
    )
    rc = engine_lib.tenzza_parquet_decode_page_batch(
        reqs, len(splits), ctypes.byref(col_out), None, 0
    )
    assert rc == TENZZA_OK
    assert null_cnt.value == sum(1 for ok in valid if not ok)
    got_bool = gpu_mem.download(d_out, total_rows, np.uint8)
    expected_bool = np.array([1 if (ok and v) else 0 for ok, v in zip(valid, vals)], dtype=np.uint8)
    np.testing.assert_array_equal(got_bool, expected_bool)
    np.testing.assert_array_equal(
        gpu_mem.download(d_valid, valid_words, np.uint64), pack_expected_valid_bits(valid)
    )

    # 2) FLBA big-endian signed decimals sign-extended to I32, I64, and I128.
    flba_cases = [
        (TENZZA_DTYPE_I32, 3, [0, 1, -1, 123456, -8388608, 8388607, -42]),
        (TENZZA_DTYPE_I64, 6, [0, -1, 1, -(1 << 47), (1 << 47) - 1, -99999999999]),
        (
            TENZZA_DTYPE_I128,
            12,
            [0, -1, 1, -(1 << 95), (1 << 95) - 1, -1234567890123456789012345678],
        ),
        (
            TENZZA_DTYPE_I128,
            16,
            [0, -1, 1, -(1 << 127), (1 << 127) - 1, -(1 << 70) + 12345],
        ),
    ]
    for dst_dtype, flba_width, raw_vals in flba_cases:
        n = len(raw_vals)
        valid_f = [i % 3 != 1 for i in range(n)]
        non_null_bytes = b"".join(
            encode_flba_be_signed(raw_vals[i], flba_width) for i in range(n) if valid_f[i]
        )
        def_bytes = encode_def_levels(valid_f, is_v2=True, mode="bp")
        req = (TenzzaParquetPageDecodeReq * 1)(
            TenzzaParquetPageDecodeReq(
                d_page_bytes=_upload_bytes(gpu_mem, non_null_bytes),
                d_def_bytes=_upload_bytes(gpu_mem, def_bytes),
                page_byte_len=len(non_null_bytes),
                def_byte_len=len(def_bytes),
                num_values=n,
                row_offset=0,
                encoding=TENZZA_PQ_ENC_PLAIN,
                flags=PQ_PAGE_FLAG_HAS_NULLS | PQ_PAGE_FLAG_IS_V2_DEF | PQ_PAGE_FLAG_IS_FLBA,
                physical_byte_width=flba_width,
            )
        )
        elem_w = 4 if dst_dtype == TENZZA_DTYPE_I32 else (8 if dst_dtype == TENZZA_DTYPE_I64 else 16)
        d_f_out = gpu_mem.alloc(n * elem_w, fill_byte=0x55)
        nc = ctypes.c_uint64(0)
        co = TenzzaParquetColDecodeOut(
            d_out_data=d_f_out,
            total_rows=n,
            dst_dtype=dst_dtype,
            out_data_cap_bytes=n * elem_w,
            h_out_null_count=ctypes.pointer(nc),
        )
        assert (
            engine_lib.tenzza_parquet_decode_page_batch(req, 1, ctypes.byref(co), None, 0)
            == TENZZA_OK
        )
        assert nc.value == sum(1 for ok in valid_f if not ok)
        if dst_dtype == TENZZA_DTYPE_I32:
            got = gpu_mem.download(d_f_out, n, np.int32)
            exp = np.array([raw_vals[i] if valid_f[i] else 0 for i in range(n)], dtype=np.int32)
            np.testing.assert_array_equal(got, exp)
        elif dst_dtype == TENZZA_DTYPE_I64:
            got = gpu_mem.download(d_f_out, n, np.int64)
            exp = np.array([raw_vals[i] if valid_f[i] else 0 for i in range(n)], dtype=np.int64)
            np.testing.assert_array_equal(got, exp)
        else:
            raw = gpu_mem.download(d_f_out, n * 16, np.uint8).tobytes()
            for i in range(n):
                lo, hi = struct.unpack_from("<Qq", raw, i * 16)
                exp_lo, exp_hi = i128_to_lo_hi(raw_vals[i] if valid_f[i] else 0)
                assert (lo, hi) == (exp_lo, exp_hi)


def test_parquet_def_levels_large_tile_and_all_null_pages(engine_lib, gpu_mem):
    # Exercises >2048-row tile boundary, all-null page, all-valid page, V1 & V2 def streams.
    rng = random.Random(202612)
    p0_valid = [rng.random() > 0.35 for _ in range(2503)]  # crosses 2048-row tile boundary
    p1_valid = [False] * 79  # all-NULL page (page_byte_len == 0)
    p2_valid = [True] * 113  # all-valid fast path (d_def_bytes == NULL)
    p3_valid = [i % 2 == 0 for i in range(197)]  # bit-packed alternating V2
    pages_valid = [p0_valid, p1_valid, p2_valid, p3_valid]
    all_valid = [v for pv in pages_valid for v in pv]
    total_rows = len(all_valid)

    vals = [rng.randint(-1_000_000, 1_000_000) for _ in range(total_rows)]
    reqs = (TenzzaParquetPageDecodeReq * 4)()
    offset = 0
    for idx, pv in enumerate(pages_valid):
        n = len(pv)
        nn_vals = np.array([vals[offset + j] for j in range(n) if pv[j]], dtype=np.int32)
        p_bytes = nn_vals.tobytes()
        if idx == 2:
            d_def = 0
            def_len = 0
            flags = 0
        else:
            is_v2 = idx in (1, 3)
            mode = "rle" if idx == 1 else ("bp" if idx == 3 else "mixed")
            def_bytes = encode_def_levels(pv, is_v2=is_v2, mode=mode)
            d_def = _upload_bytes(gpu_mem, def_bytes)
            def_len = len(def_bytes)
            flags = PQ_PAGE_FLAG_HAS_NULLS | (PQ_PAGE_FLAG_IS_V2_DEF if is_v2 else 0)
        reqs[idx] = TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, p_bytes),
            d_def_bytes=d_def,
            page_byte_len=len(p_bytes),
            def_byte_len=def_len,
            num_values=n,
            row_offset=offset,
            encoding=TENZZA_PQ_ENC_PLAIN,
            flags=flags,
            physical_byte_width=4,
        )
        offset += n

    d_out = gpu_mem.alloc(total_rows * 4, fill_byte=0xEE)
    valid_words = (total_rows + 63) // 64
    d_valid = gpu_mem.alloc(valid_words * 8, fill_byte=0x77)
    nc = ctypes.c_uint64(0)
    col_out = TenzzaParquetColDecodeOut(
        d_out_data=d_out,
        d_out_valid_bits=d_valid,
        total_rows=total_rows,
        dst_dtype=TENZZA_DTYPE_I32,
        out_data_cap_bytes=total_rows * 4,
        h_out_null_count=ctypes.pointer(nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(reqs, 4, ctypes.byref(col_out), None, 0)
        == TENZZA_OK
    )
    assert nc.value == sum(1 for ok in all_valid if not ok)
    got = gpu_mem.download(d_out, total_rows, np.int32)
    exp = np.array([vals[i] if all_valid[i] else 0 for i in range(total_rows)], dtype=np.int32)
    np.testing.assert_array_equal(got, exp)
    np.testing.assert_array_equal(
        gpu_mem.download(d_valid, valid_words, np.uint64), pack_expected_valid_bits(all_valid)
    )


def test_parquet_plain_varchar_and_buffer_overflow(engine_lib, gpu_mem):
    strings = [
        b"",
        b"alpha",
        None,
        "日本語UTF8".encode("utf-8"),
        b"tenzza_lakehouse_parquet_decoder_0123456789" * 3,
        None,
        b"",
        b"omega",
    ] * 17
    total_rows = len(strings)
    splits = [(0, 41), (41, 53), (94, total_rows - 94)]

    reqs = (TenzzaParquetPageDecodeReq * len(splits))()
    for i, (off, n) in enumerate(splits):
        sl = strings[off : off + n]
        p_valid = [s is not None for s in sl]
        p_bytes = encode_plain_varchar([s for s in sl if s is not None])
        def_bytes = encode_def_levels(p_valid, is_v2=(i == 1), mode="mixed")
        reqs[i] = TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, p_bytes),
            d_def_bytes=_upload_bytes(gpu_mem, def_bytes),
            page_byte_len=len(p_bytes),
            def_byte_len=len(def_bytes),
            num_values=n,
            row_offset=off,
            encoding=TENZZA_PQ_ENC_PLAIN,
            flags=PQ_PAGE_FLAG_HAS_NULLS | (PQ_PAGE_FLAG_IS_V2_DEF if i == 1 else 0),
        )

    expected_concat = b"".join(s for s in strings if s is not None)
    expected_lens = np.array([len(s) if s is not None else 0 for s in strings], dtype=np.uint32)
    expected_offs = np.zeros(total_rows + 1, dtype=np.uint32)
    np.cumsum(expected_lens, out=expected_offs[1:])

    d_data = gpu_mem.alloc(len(expected_concat) + 16, fill_byte=0xCC)
    d_offs = gpu_mem.alloc((total_rows + 1) * 4)
    d_lens = gpu_mem.alloc(total_rows * 4)
    valid_words = (total_rows + 63) // 64
    d_valid = gpu_mem.alloc(valid_words * 8)
    nc = ctypes.c_uint64(0)

    # First check strict overflow detection when cap is 1 byte too small.
    small_out = TenzzaParquetColDecodeOut(
        d_out_data=d_data,
        d_out_valid_bits=d_valid,
        d_out_offsets=d_offs,
        d_out_lengths=d_lens,
        total_rows=total_rows,
        dst_dtype=TENZZA_DTYPE_VARCHAR,
        out_data_cap_bytes=len(expected_concat) - 1,
        h_out_null_count=ctypes.pointer(nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(
            reqs, len(splits), ctypes.byref(small_out), None, 0
        )
        == TENZZA_ERR_BUFFER_TOO_SMALL
    )
    # Canary check: buffer must remain completely untouched on overflow.
    assert gpu_mem.download(d_data, len(expected_concat) + 16, np.uint8).tobytes() == (
        b"\xcc" * (len(expected_concat) + 16)
    )

    # Now provide exact capacity and verify bit-exact decode.
    ok_out = TenzzaParquetColDecodeOut(
        d_out_data=d_data,
        d_out_valid_bits=d_valid,
        d_out_offsets=d_offs,
        d_out_lengths=d_lens,
        total_rows=total_rows,
        dst_dtype=TENZZA_DTYPE_VARCHAR,
        out_data_cap_bytes=len(expected_concat),
        h_out_null_count=ctypes.pointer(nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(
            reqs, len(splits), ctypes.byref(ok_out), None, 0
        )
        == TENZZA_OK
    )
    assert nc.value == sum(1 for s in strings if s is None)
    np.testing.assert_array_equal(gpu_mem.download(d_offs, total_rows + 1, np.uint32), expected_offs)
    np.testing.assert_array_equal(gpu_mem.download(d_lens, total_rows, np.uint32), expected_lens)
    assert gpu_mem.download(d_data, len(expected_concat), np.uint8).tobytes() == expected_concat


def test_parquet_rle_dictionary_fixed_and_varchar_modes(engine_lib, gpu_mem):
    rng = random.Random(314159)

    # 1) Fixed I64 dictionary with mixed runs, bit_width=9, NULLs, and pre-parsed vs in-page bw.
    dict_vals = np.array([rng.randint(-(1 << 50), (1 << 50)) for _ in range(300)], dtype=np.int64)
    d_dict = _upload_bytes(gpu_mem, dict_vals.tobytes())

    total_rows = 410
    valid = [rng.random() > 0.2 for _ in range(total_rows)]
    codes = [rng.randint(0, len(dict_vals) - 1) if ok else 0 for ok in valid]
    # Inject a long RLE run of identical codes to exercise mixed RLE + bit-packed decoding.
    for j in range(50, 95):
        if valid[j]:
            codes[j] = 17

    p0_valid = valid[:200]
    p1_valid = valid[200:]
    p0_codes = [codes[i] for i in range(200) if valid[i]]
    p1_codes = [codes[200 + i] for i in range(210) if valid[200 + i]]
    bw = 9
    p0_bytes = encode_rle_dict_page(p0_codes, bw, include_header_byte=True, mode="mixed")
    p1_bytes = encode_rle_dict_page(p1_codes, bw, include_header_byte=False, mode="bp")
    p0_def = encode_def_levels(p0_valid, is_v2=False, mode="mixed")
    p1_def = encode_def_levels(p1_valid, is_v2=True, mode="rle")

    reqs = (TenzzaParquetPageDecodeReq * 2)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, p0_bytes),
            d_def_bytes=_upload_bytes(gpu_mem, p0_def),
            page_byte_len=len(p0_bytes),
            def_byte_len=len(p0_def),
            num_values=200,
            row_offset=0,
            encoding=TENZZA_PQ_ENC_RLE_DICTIONARY,
            flags=PQ_PAGE_FLAG_HAS_NULLS,
            physical_byte_width=8,
            dict_bit_width=0,
        ),
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, p1_bytes),
            d_def_bytes=_upload_bytes(gpu_mem, p1_def),
            page_byte_len=len(p1_bytes),
            def_byte_len=len(p1_def),
            num_values=210,
            row_offset=200,
            encoding=TENZZA_PQ_ENC_RLE_DICTIONARY,
            flags=PQ_PAGE_FLAG_HAS_NULLS | PQ_PAGE_FLAG_IS_V2_DEF,
            physical_byte_width=8,
            dict_bit_width=bw,
        ),
    )
    d_out = gpu_mem.alloc(total_rows * 8, fill_byte=0x99)
    valid_words = (total_rows + 63) // 64
    d_valid = gpu_mem.alloc(valid_words * 8)
    nc = ctypes.c_uint64(0)
    col_out = TenzzaParquetColDecodeOut(
        d_out_data=d_out,
        d_out_valid_bits=d_valid,
        d_dict_bytes=d_dict,
        total_rows=total_rows,
        dict_byte_len=dict_vals.nbytes,
        dict_num_values=len(dict_vals),
        dst_dtype=TENZZA_DTYPE_I64,
        out_data_cap_bytes=total_rows * 8,
        h_out_null_count=ctypes.pointer(nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(reqs, 2, ctypes.byref(col_out), None, 0)
        == TENZZA_OK
    )
    assert nc.value == sum(1 for ok in valid if not ok)
    exp = np.array([dict_vals[codes[i]] if valid[i] else 0 for i in range(total_rows)], dtype=np.int64)
    np.testing.assert_array_equal(gpu_mem.download(d_out, total_rows, np.int64), exp)

    # 2) VARCHAR RLE_DICTIONARY with emit_dict_codes_only (ZERO string materialization).
    str_dict = [b"east", b"west", b"north", b"south", b"", b"central-region"]
    str_dict_bytes = encode_plain_varchar(str_dict)
    d_str_dict = _upload_bytes(gpu_mem, str_dict_bytes)
    n_s = 155
    s_valid = [rng.random() > 0.15 for _ in range(n_s)]
    s_codes = [rng.randint(0, len(str_dict) - 1) if ok else 0 for ok in s_valid]
    s_nn_codes = [s_codes[i] for i in range(n_s) if s_valid[i]]
    s_page = encode_rle_dict_page(s_nn_codes, 3, include_header_byte=True, mode="mixed")
    s_def = encode_def_levels(s_valid, is_v2=False, mode="mixed")

    req_s = (TenzzaParquetPageDecodeReq * 1)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, s_page),
            d_def_bytes=_upload_bytes(gpu_mem, s_def),
            page_byte_len=len(s_page),
            def_byte_len=len(s_def),
            num_values=n_s,
            row_offset=0,
            encoding=TENZZA_PQ_ENC_RLE_DICTIONARY,
            flags=PQ_PAGE_FLAG_HAS_NULLS,
        )
    )
    d_codes_out = gpu_mem.alloc(n_s * 4, fill_byte=0xFF)
    s_vwords = (n_s + 63) // 64
    d_s_valid = gpu_mem.alloc(s_vwords * 8)
    s_nc = ctypes.c_uint64(0)
    co_codes = TenzzaParquetColDecodeOut(
        d_out_data=0,
        d_out_valid_bits=d_s_valid,
        d_out_offsets=d_codes_out,
        d_out_lengths=0,
        d_dict_bytes=0,
        total_rows=n_s,
        dict_byte_len=0,
        dict_num_values=len(str_dict),
        dst_dtype=TENZZA_DTYPE_VARCHAR,
        flags=PQ_COL_FLAG_EMIT_DICT_CODES_ONLY,
        out_data_cap_bytes=0,
        h_out_null_count=ctypes.pointer(s_nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(req_s, 1, ctypes.byref(co_codes), None, 0)
        == TENZZA_OK
    )
    assert s_nc.value == sum(1 for ok in s_valid if not ok)
    np.testing.assert_array_equal(
        gpu_mem.download(d_codes_out, n_s, np.uint32),
        np.array([s_codes[i] if s_valid[i] else 0 for i in range(n_s)], dtype=np.uint32),
    )
    np.testing.assert_array_equal(
        gpu_mem.download(d_s_valid, s_vwords, np.uint64), pack_expected_valid_bits(s_valid)
    )

    # 3) Mixed RLE_DICTIONARY page + PLAIN fallback page materialized to flat VARCHAR.
    plain_extra = [b"fallback-0", None, b"fallback-2", b""]
    p_plain_valid = [s is not None for s in plain_extra]
    p_plain_bytes = encode_plain_varchar([s for s in plain_extra if s is not None])
    p_plain_def = encode_def_levels(p_plain_valid, is_v2=True, mode="bp")

    total_m = n_s + len(plain_extra)
    reqs_m = (TenzzaParquetPageDecodeReq * 2)(
        req_s[0],
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, p_plain_bytes),
            d_def_bytes=_upload_bytes(gpu_mem, p_plain_def),
            page_byte_len=len(p_plain_bytes),
            def_byte_len=len(p_plain_def),
            num_values=len(plain_extra),
            row_offset=n_s,
            encoding=TENZZA_PQ_ENC_PLAIN,
            flags=PQ_PAGE_FLAG_HAS_NULLS | PQ_PAGE_FLAG_IS_V2_DEF,
        ),
    )
    exp_strs = [str_dict[s_codes[i]] if s_valid[i] else None for i in range(n_s)] + plain_extra
    exp_concat = b"".join(s for s in exp_strs if s is not None)
    exp_lens = np.array([len(s) if s is not None else 0 for s in exp_strs], dtype=np.uint32)
    exp_offs = np.zeros(total_m + 1, dtype=np.uint32)
    np.cumsum(exp_lens, out=exp_offs[1:])

    d_m_data = gpu_mem.alloc(len(exp_concat))
    d_m_offs = gpu_mem.alloc((total_m + 1) * 4)
    d_m_lens = gpu_mem.alloc(total_m * 4)
    m_nc = ctypes.c_uint64(0)
    co_mat = TenzzaParquetColDecodeOut(
        d_out_data=d_m_data,
        d_out_offsets=d_m_offs,
        d_out_lengths=d_m_lens,
        d_dict_bytes=d_str_dict,
        total_rows=total_m,
        dict_byte_len=len(str_dict_bytes),
        dict_num_values=len(str_dict),
        dst_dtype=TENZZA_DTYPE_VARCHAR,
        flags=0,
        out_data_cap_bytes=len(exp_concat),
        h_out_null_count=ctypes.pointer(m_nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(reqs_m, 2, ctypes.byref(co_mat), None, 0)
        == TENZZA_OK
    )
    assert m_nc.value == sum(1 for s in exp_strs if s is None)
    np.testing.assert_array_equal(gpu_mem.download(d_m_offs, total_m + 1, np.uint32), exp_offs)
    np.testing.assert_array_equal(gpu_mem.download(d_m_lens, total_m, np.uint32), exp_lens)
    assert gpu_mem.download(d_m_data, len(exp_concat), np.uint8).tobytes() == exp_concat

    # 4) Single-entry dictionary (bit_width == 0 in page byte 0).
    single_dict = np.array([424242], dtype=np.int32)
    bw0_page = bytes([0])
    req0 = (TenzzaParquetPageDecodeReq * 1)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, bw0_page),
            page_byte_len=1,
            num_values=37,
            row_offset=0,
            encoding=TENZZA_PQ_ENC_RLE_DICTIONARY,
            physical_byte_width=4,
        )
    )
    d_out0 = gpu_mem.alloc(37 * 4)
    co0 = TenzzaParquetColDecodeOut(
        d_out_data=d_out0,
        d_dict_bytes=_upload_bytes(gpu_mem, single_dict.tobytes()),
        total_rows=37,
        dict_byte_len=4,
        dict_num_values=1,
        dst_dtype=TENZZA_DTYPE_I32,
        out_data_cap_bytes=37 * 4,
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(req0, 1, ctypes.byref(co0), None, 0)
        == TENZZA_OK
    )
    np.testing.assert_array_equal(
        gpu_mem.download(d_out0, 37, np.int32), np.full(37, 424242, dtype=np.int32)
    )


def test_parquet_delta_binary_packed_signed_and_partial_blocks(engine_lib, gpu_mem):
    # 1) INT64 with negative deltas, constant (bw=0) miniblock, multi-block + partial final block + NULLs.
    rng = random.Random(9001)
    p0_vals: list[int] = [1_000_000_000_000]
    # 32-element constant stride (-7) -> tests bw=0 miniblock!
    for _ in range(32):
        p0_vals.append(p0_vals[-1] - 7)
    # 180 values with signed positive/negative spikes crossing 0 and large magnitudes.
    for k in range(180):
        delta = rng.randint(-(1 << 40), (1 << 40)) if k % 5 == 0 else rng.randint(-500, 500)
        p0_vals.append(p0_vals[-1] + delta)
    # Partial final block (total 213 non-null values = 1 + 128 + 84 -> block 2 uses only 3 of 4 miniblocks).
    p0_valid = []
    p0_full_expected = []
    it = iter(p0_vals)
    for idx in range(275):
        if idx % 5 == 2 and len(p0_valid) - sum(p0_valid) < (275 - len(p0_vals)):
            p0_valid.append(False)
            p0_full_expected.append(0)
        else:
            v = next(it, None)
            if v is not None:
                p0_valid.append(True)
                p0_full_expected.append(v)
            else:
                p0_valid.append(False)
                p0_full_expected.append(0)
    # Append remaining if any
    for v in it:
        p0_valid.append(True)
        p0_full_expected.append(v)

    p0_page = encode_delta_binary_packed(
        p0_vals, block_size=128, miniblocks_per_block=4, wrap_bits=64
    )
    p0_def = encode_def_levels(p0_valid, is_v2=True, mode="mixed")

    # Page 1: single-value DELTA_BINARY_PACKED page (total_value_count == 1, 0 blocks, no nulls).
    p1_vals = [-987654321012345]
    p1_page = encode_delta_binary_packed(p1_vals, block_size=128, miniblocks_per_block=4, wrap_bits=64)

    total_rows = len(p0_valid) + 1
    reqs = (TenzzaParquetPageDecodeReq * 2)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, p0_page),
            d_def_bytes=_upload_bytes(gpu_mem, p0_def),
            page_byte_len=len(p0_page),
            def_byte_len=len(p0_def),
            num_values=len(p0_valid),
            row_offset=0,
            encoding=TENZZA_PQ_ENC_DELTA_BINARY_PACKED,
            flags=PQ_PAGE_FLAG_HAS_NULLS | PQ_PAGE_FLAG_IS_V2_DEF,
            physical_byte_width=8,
        ),
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, p1_page),
            page_byte_len=len(p1_page),
            num_values=1,
            row_offset=len(p0_valid),
            encoding=TENZZA_PQ_ENC_DELTA_BINARY_PACKED,
            flags=0,
            physical_byte_width=8,
        ),
    )

    d_out = gpu_mem.alloc(total_rows * 8, fill_byte=0x77)
    valid_words = (total_rows + 63) // 64
    d_valid = gpu_mem.alloc(valid_words * 8)
    nc = ctypes.c_uint64(0)
    col_out = TenzzaParquetColDecodeOut(
        d_out_data=d_out,
        d_out_valid_bits=d_valid,
        total_rows=total_rows,
        dst_dtype=TENZZA_DTYPE_I64,
        out_data_cap_bytes=total_rows * 8,
        h_out_null_count=ctypes.pointer(nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(reqs, 2, ctypes.byref(col_out), None, 0)
        == TENZZA_OK
    )
    all_valid = p0_valid + [True]
    assert nc.value == sum(1 for ok in all_valid if not ok)
    exp = np.array(p0_full_expected + p1_vals, dtype=np.int64)
    np.testing.assert_array_equal(gpu_mem.download(d_out, total_rows, np.int64), exp)

    # 2) INT32 DELTA_BINARY_PACKED narrowed to I16 (block_size=256, 8 miniblocks, negative deltas).
    i16_vals = [rng.randint(-32000, 32000) for _ in range(310)]
    i16_page = encode_delta_binary_packed(
        i16_vals, block_size=256, miniblocks_per_block=8, wrap_bits=32
    )
    req16 = (TenzzaParquetPageDecodeReq * 1)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, i16_page),
            page_byte_len=len(i16_page),
            num_values=len(i16_vals),
            row_offset=0,
            encoding=TENZZA_PQ_ENC_DELTA_BINARY_PACKED,
            physical_byte_width=4,
        )
    )
    d_out16 = gpu_mem.alloc(len(i16_vals) * 2)
    co16 = TenzzaParquetColDecodeOut(
        d_out_data=d_out16,
        total_rows=len(i16_vals),
        dst_dtype=TENZZA_DTYPE_I16,
        out_data_cap_bytes=len(i16_vals) * 2,
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(req16, 1, ctypes.byref(co16), None, 0)
        == TENZZA_OK
    )
    np.testing.assert_array_equal(
        gpu_mem.download(d_out16, len(i16_vals), np.int16), np.array(i16_vals, dtype=np.int16)
    )


@pytest.mark.parametrize(
    "dst_dtype,np_dtype,width",
    [
        (TENZZA_DTYPE_I16, np.int16, 2),
        (TENZZA_DTYPE_I32, np.int32, 4),
        (TENZZA_DTYPE_F32, np.float32, 4),
        (TENZZA_DTYPE_I64, np.int64, 8),
        (TENZZA_DTYPE_F64, np.float64, 8),
    ],
)
def test_parquet_byte_stream_split_fixed_and_nulls(engine_lib, gpu_mem, dst_dtype, np_dtype, width):
    rng = np.random.default_rng(700 + dst_dtype * 7)
    total_rows = 295
    valid = [bool(x) for x in (rng.random(total_rows) > 0.2)]
    if np.issubdtype(np_dtype, np.floating):
        raw_vals = rng.standard_normal(total_rows).astype(np_dtype)
        raw_vals[0] = np_dtype(-0.0)
        raw_vals[1] = np_dtype(np.inf)
        raw_vals[2] = np_dtype(-np.inf)
    else:
        info = np.iinfo(np_dtype)
        raw_vals = rng.integers(
            max(int(info.min), -(1 << 30)),
            min(int(info.max), (1 << 30)),
            size=total_rows,
            dtype=np.int64,
        ).astype(np_dtype)

    splits = [(0, 103), (103, total_rows - 103)]
    reqs = (TenzzaParquetPageDecodeReq * 2)()
    for i, (off, n) in enumerate(splits):
        pv = valid[off : off + n]
        nn_elems = [raw_vals[off + j].tobytes() for j in range(n) if pv[j]]
        bss_bytes = encode_byte_stream_split(nn_elems, width)
        def_bytes = encode_def_levels(pv, is_v2=(i == 1), mode="mixed")
        reqs[i] = TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, bss_bytes),
            d_def_bytes=_upload_bytes(gpu_mem, def_bytes),
            page_byte_len=len(bss_bytes),
            def_byte_len=len(def_bytes),
            num_values=n,
            row_offset=off,
            encoding=TENZZA_PQ_ENC_BYTE_STREAM_SPLIT,
            flags=PQ_PAGE_FLAG_HAS_NULLS | (PQ_PAGE_FLAG_IS_V2_DEF if i == 1 else 0),
            physical_byte_width=width,
        )

    d_out = gpu_mem.alloc(total_rows * width, fill_byte=0x33)
    valid_words = (total_rows + 63) // 64
    d_valid = gpu_mem.alloc(valid_words * 8)
    nc = ctypes.c_uint64(0)
    col_out = TenzzaParquetColDecodeOut(
        d_out_data=d_out,
        d_out_valid_bits=d_valid,
        total_rows=total_rows,
        dst_dtype=dst_dtype,
        out_data_cap_bytes=total_rows * width,
        h_out_null_count=ctypes.pointer(nc),
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(reqs, 2, ctypes.byref(col_out), None, 0)
        == TENZZA_OK
    )
    assert nc.value == sum(1 for ok in valid if not ok)
    got_bytes = gpu_mem.download(d_out, total_rows * width, np.uint8).tobytes()
    exp_arr = np.array([raw_vals[i] if valid[i] else np_dtype(0) for i in range(total_rows)], dtype=np_dtype)
    assert got_bytes == exp_arr.tobytes()


def test_parquet_byte_stream_split_i128_and_flba(engine_lib, gpu_mem):
    vals = [0, -1, 1, (1 << 100) + 123456789, -(1 << 120) - 987654321, (1 << 127) - 1, -(1 << 127)]
    n = len(vals)
    # FLBA 16B big-endian BYTE_STREAM_SPLIT -> I128
    flba_elems = [encode_flba_be_signed(v, 16) for v in vals]
    bss_bytes = encode_byte_stream_split(flba_elems, 16)
    req = (TenzzaParquetPageDecodeReq * 1)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, bss_bytes),
            page_byte_len=len(bss_bytes),
            num_values=n,
            row_offset=0,
            encoding=TENZZA_PQ_ENC_BYTE_STREAM_SPLIT,
            flags=PQ_PAGE_FLAG_IS_FLBA,
            physical_byte_width=16,
        )
    )
    d_out = gpu_mem.alloc(n * 16)
    co = TenzzaParquetColDecodeOut(
        d_out_data=d_out,
        total_rows=n,
        dst_dtype=TENZZA_DTYPE_I128,
        out_data_cap_bytes=n * 16,
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(req, 1, ctypes.byref(co), None, 0)
        == TENZZA_OK
    )
    raw = gpu_mem.download(d_out, n * 16, np.uint8).tobytes()
    for i, v in enumerate(vals):
        lo, hi = struct.unpack_from("<Qq", raw, i * 16)
        assert (lo, hi) == i128_to_lo_hi(v)


def test_parquet_decode_error_guards(engine_lib, gpu_mem):
    # 1) Invalid device / null col_out / fixed buffer too small.
    co = TenzzaParquetColDecodeOut(total_rows=4, dst_dtype=TENZZA_DTYPE_I32, out_data_cap_bytes=8)
    assert engine_lib.tenzza_parquet_decode_page_batch(None, 0, None, None, 0) == TENZZA_ERR_INVALID_ARG
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(None, 0, ctypes.byref(co), None, -1)
        == TENZZA_ERR_INVALID_ARG
    )

    dummy_page = _upload_bytes(gpu_mem, np.arange(4, dtype=np.int32).tobytes())
    req = (TenzzaParquetPageDecodeReq * 1)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=dummy_page,
            page_byte_len=16,
            num_values=4,
            row_offset=0,
            encoding=TENZZA_PQ_ENC_PLAIN,
            physical_byte_width=4,
        )
    )
    co.d_out_data = gpu_mem.alloc(16)
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(req, 1, ctypes.byref(co), None, 0)
        == TENZZA_ERR_BUFFER_TOO_SMALL
    )

    # 2) Corrupt dictionary index out of bounds (>= dict_num_values).
    bad_dict_page = encode_rle_dict_page([0, 1, 9], 4, include_header_byte=True, mode="bp")
    bad_req = (TenzzaParquetPageDecodeReq * 1)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=_upload_bytes(gpu_mem, bad_dict_page),
            page_byte_len=len(bad_dict_page),
            num_values=3,
            row_offset=0,
            encoding=TENZZA_PQ_ENC_RLE_DICTIONARY,
            physical_byte_width=4,
        )
    )
    co_bad = TenzzaParquetColDecodeOut(
        d_out_data=gpu_mem.alloc(12),
        d_dict_bytes=_upload_bytes(gpu_mem, np.array([10, 20], dtype=np.int32).tobytes()),
        total_rows=3,
        dict_byte_len=8,
        dict_num_values=2,
        dst_dtype=TENZZA_DTYPE_I32,
        out_data_cap_bytes=12,
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(bad_req, 1, ctypes.byref(co_bad), None, 0)
        == TENZZA_ERR_CORRUPT_INPUT
    )

    # 3) Unsupported encoding/dtype pair (DELTA_BINARY_PACKED on F64).
    unsup_req = (TenzzaParquetPageDecodeReq * 1)(
        TenzzaParquetPageDecodeReq(
            d_page_bytes=dummy_page,
            page_byte_len=16,
            num_values=2,
            row_offset=0,
            encoding=TENZZA_PQ_ENC_DELTA_BINARY_PACKED,
            physical_byte_width=8,
        )
    )
    co_unsup = TenzzaParquetColDecodeOut(
        d_out_data=gpu_mem.alloc(16),
        total_rows=2,
        dst_dtype=TENZZA_DTYPE_F64,
        out_data_cap_bytes=16,
    )
    assert (
        engine_lib.tenzza_parquet_decode_page_batch(unsup_req, 1, ctypes.byref(co_unsup), None, 0)
        == TENZZA_ERR_UNSUPPORTED
    )
