"""C ABI tests for batched GPU outer block decompression (libtenzza_engine.so).

Covers probe & TenzzaColumnStoreAPI wiring, NONE / SNAPPY / LZ4_RAW correctness
(all tag encodings, overlapping RLE copies, 128-page batches, 1 MB pages, mixed
codecs, empty pages), all 4 host/device I/O placement modes + custom streams,
strict fail-closed adversarial bounds checks with canary guard verification,
and optional ZSTD/GZIP nvCOMP runtime behavior.
"""

from __future__ import annotations

import ctypes
import concurrent.futures
import gzip
import os
from pathlib import Path
import random
import struct
import tempfile
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENGINE_LIB_PATH = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"

# TenzzaBlockCodecKind
TENZZA_CODEC_NONE = 0
TENZZA_CODEC_SNAPPY = 1
TENZZA_CODEC_LZ4_RAW = 2
TENZZA_CODEC_ZSTD = 3
TENZZA_CODEC_GZIP = 4

# TenzzaCodecStatus
TENZZA_CODEC_OK = 0
TENZZA_CODEC_ERR_INVALID_ARG = -1
TENZZA_CODEC_ERR_UNSUPPORTED = -2
TENZZA_CODEC_ERR_CORRUPT_INPUT = -3
TENZZA_CODEC_ERR_OUTPUT_OVERFLOW = -4
TENZZA_CODEC_ERR_DEVICE = -5

# TenzzaCodecCaps
TENZZA_CODEC_CAP_NONE = 0
TENZZA_CODEC_CAP_SNAPPY = 1 << 0
TENZZA_CODEC_CAP_LZ4_RAW = 1 << 1
TENZZA_CODEC_CAP_ZSTD = 1 << 2
TENZZA_CODEC_CAP_GZIP = 1 << 3

# TenzzaCodecBatchFlags
TENZZA_CODEC_FLAG_HOST_IO = 0
TENZZA_CODEC_FLAG_SRC_DEVICE = 1 << 0
TENZZA_CODEC_FLAG_DST_DEVICE = 1 << 1


class TenzzaCodecPageDesc(ctypes.Structure):
    _fields_ = [
        ("src_offset", ctypes.c_uint64),
        ("dst_offset", ctypes.c_uint64),
        ("compressed_bytes", ctypes.c_uint32),
        ("expected_uncompressed_bytes", ctypes.c_uint32),
        ("codec", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class TenzzaColumnStoreAPI(ctypes.Structure):
    # Exact 27-slot pure storage vtable in engine/include/tenzza_storage_api.h.
    _fields_ = [
        ("has_col", ctypes.c_void_p),                    # [0]
        ("upload_fixed", ctypes.c_void_p),               # [1]
        ("upload_varchar_flat", ctypes.c_void_p),        # [2]
        ("upload_varchar_comp", ctypes.c_void_p),        # [3]
        ("clear_all", ctypes.c_void_p),                  # [4]
        ("resident_bytes", ctypes.c_void_p),             # [5]
        ("dict_builder_create", ctypes.c_void_p),        # [6]
        ("dict_builder_push_dict_seg", ctypes.c_void_p), # [7]
        ("dict_builder_push_fsst_seg", ctypes.c_void_p), # [8]
        ("dict_builder_push_flat_rows", ctypes.c_void_p),# [9]
        ("dict_builder_mark_nulls", ctypes.c_void_p),    # [10]
        ("dict_builder_finish", ctypes.c_void_p),        # [11]
        ("dict_builder_destroy", ctypes.c_void_p),       # [12]
        ("upload_fixed_comp", ctypes.c_void_p),          # [13]
        ("upload_varchar_native_comp", ctypes.c_void_p), # [14]
        ("get_storage_stats", ctypes.c_void_p),          # [15]
        ("gpu_decompress_batch", ctypes.c_void_p),       # [16]
        ("arena_pool_stats", ctypes.c_void_p),           # [17]
        ("invalidate_table", ctypes.c_void_p),           # [18]
        ("evict_to_free", ctypes.c_void_p),              # [19]
        ("set_table_pinned", ctypes.c_void_p),           # [20]
        ("pinned_bytes", ctypes.c_void_p),               # [21]
        ("warmup_runtime", ctypes.c_void_p),             # [22]
        ("upload_tzdb_fixed_col", ctypes.c_void_p),      # [23]
        ("upload_tzdb_varchar_col", ctypes.c_void_p),    # [24]
        ("upload_tzdb_fixed_stream", ctypes.c_void_p),   # [25]
        ("upload_tzdb_varchar_stream", ctypes.c_void_p), # [26]
    ]


assert ctypes.sizeof(TenzzaColumnStoreAPI) == 27 * ctypes.sizeof(ctypes.c_void_p)


DECOMPRESS_BATCH_ARGTYPES = [
    ctypes.POINTER(TenzzaCodecPageDesc),
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_int32),
]

DECOMPRESS_BATCH_CFUNCTYPE = ctypes.CFUNCTYPE(ctypes.c_int32, *DECOMPRESS_BATCH_ARGTYPES)


# =============================================================================
# Pure-Python Reference Snappy & LZ4_RAW Block Encoders (Zero External Deps)
# =============================================================================


def snappy_encode_varint(value: int) -> bytes:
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


def snappy_emit_literal(lit: bytes, force_extra_bytes: int | None = None) -> bytes:
    n = len(lit)
    assert n >= 1
    n_minus_1 = n - 1
    out = bytearray()
    if force_extra_bytes is None:
        if n_minus_1 < 60:
            out.append(n_minus_1 << 2)
        elif n_minus_1 < (1 << 8):
            out.append(60 << 2)
            out.append(n_minus_1)
        elif n_minus_1 < (1 << 16):
            out.append(61 << 2)
            out.extend(struct.pack("<H", n_minus_1))
        elif n_minus_1 < (1 << 24):
            out.append(62 << 2)
            out.extend(struct.pack("<I", n_minus_1)[:3])
        else:
            out.append(63 << 2)
            out.extend(struct.pack("<I", n_minus_1))
    else:
        assert force_extra_bytes in (1, 2, 3, 4)
        out.append((59 + force_extra_bytes) << 2)
        out.extend(struct.pack("<I", n_minus_1)[:force_extra_bytes])
    out.extend(lit)
    return bytes(out)


def snappy_emit_copy_1(length: int, offset: int) -> bytes:
    assert 4 <= length <= 11
    assert 1 <= offset <= 2047
    tag = 1 | ((length - 4) << 2) | ((offset >> 8) << 5)
    return bytes([tag, offset & 0xFF])


def snappy_emit_copy_2(length: int, offset: int) -> bytes:
    assert 1 <= length <= 64
    assert 1 <= offset <= 65535
    tag = 2 | ((length - 1) << 2)
    return bytes([tag]) + struct.pack("<H", offset)


def snappy_emit_copy_4(length: int, offset: int) -> bytes:
    assert 1 <= length <= 64
    assert 1 <= offset <= 0xFFFFFFFF
    tag = 3 | ((length - 1) << 2)
    return bytes([tag]) + struct.pack("<I", offset)


def snappy_compress(data: bytes) -> bytes:
    """Fast pure-Python Snappy block compressor supporting arbitrary inputs."""
    n = len(data)
    out = bytearray(snappy_encode_varint(n))
    if n == 0:
        return bytes(out)

    mv = memoryview(data)
    table: dict[bytes, int] = {}
    pos = 0
    lit_start = 0
    miss_streak = 0

    while pos + 4 <= n:
        key = data[pos : pos + 4]
        cand = table.get(key)
        table[key] = pos
        if cand is not None and pos > cand:
            offset = pos - cand
            # Extend match (including overlapping RLE matches).
            match_len = 0
            while pos + match_len < n and data[cand + match_len] == data[pos + match_len]:
                match_len += 1
            if match_len >= 4:
                if pos > lit_start:
                    out.extend(snappy_emit_literal(bytes(mv[lit_start:pos])))
                rem = match_len
                while rem > 0:
                    if offset <= 2047 and 4 <= rem <= 11:
                        out.extend(snappy_emit_copy_1(rem, offset))
                        rem = 0
                    elif offset <= 65535:
                        chunk = min(64, rem)
                        out.extend(snappy_emit_copy_2(chunk, offset))
                        rem -= chunk
                    else:
                        chunk = min(64, rem)
                        out.extend(snappy_emit_copy_4(chunk, offset))
                        rem -= chunk
                pos += match_len
                lit_start = pos
                miss_streak = 0
                continue
        miss_streak += 1
        pos += 1 + (miss_streak >> 5)

    if lit_start < n:
        out.extend(snappy_emit_literal(bytes(mv[lit_start:n])))
    return bytes(out)


def lz4_raw_emit_sequence(
    literals: bytes, match_offset: int | None = None, match_len: int | None = None
) -> bytes:
    lit_len = len(literals)
    lit_nib = min(15, lit_len)
    if match_offset is None:
        assert match_len is None
        match_nib = 0
    else:
        assert match_len is not None and match_len >= 4
        assert 1 <= match_offset <= 65535
        match_nib = min(15, match_len - 4)

    out = bytearray([(lit_nib << 4) | match_nib])
    if lit_len >= 15:
        rem = lit_len - 15
        while rem >= 255:
            out.append(255)
            rem -= 255
        out.append(rem)
    out.extend(literals)

    if match_offset is not None:
        assert match_len is not None
        out.extend(struct.pack("<H", match_offset))
        if match_len - 4 >= 15:
            rem = (match_len - 4) - 15
            while rem >= 255:
                out.append(255)
                rem -= 255
            out.append(rem)
    return bytes(out)


def lz4_raw_compress(data: bytes) -> bytes:
    """Fast pure-Python LZ4 raw block compressor (Parquet LZ4_RAW format)."""
    n = len(data)
    if n == 0:
        return b""

    out = bytearray()
    table: dict[bytes, int] = {}
    pos = 0
    lit_start = 0
    miss_streak = 0
    match_limit = max(0, n - 5)

    while pos + 4 <= match_limit:
        key = data[pos : pos + 4]
        cand = table.get(key)
        table[key] = pos
        if cand is not None and 0 < (pos - cand) <= 65535:
            offset = pos - cand
            # Quick check for constant RLE run (offset == 1) to stay fast on 1 MB runs.
            if offset == 1 and data[pos] == data[cand]:
                b = data[cand]
                end_pos = pos + 4
                while end_pos < match_limit and data[end_pos] == b:
                    end_pos += 1
                match_len = end_pos - pos
            else:
                match_len = 0
                while (
                    pos + match_len < match_limit
                    and data[cand + match_len] == data[pos + match_len]
                ):
                    match_len += 1
            if match_len >= 4:
                out.extend(lz4_raw_emit_sequence(data[lit_start:pos], offset, match_len))
                pos += match_len
                lit_start = pos
                miss_streak = 0
                continue
        miss_streak += 1
        pos += 1 + (miss_streak >> 5)

    # Final literal-only sequence (LZ4 raw block has no match at end).
    out.extend(lz4_raw_emit_sequence(data[lit_start:n]))
    return bytes(out)


# =============================================================================
# Library Loading & Batch Helpers
# =============================================================================


@pytest.fixture(scope="module")
def codec_lib():
    if not ENGINE_LIB_PATH.is_file():
        pytest.skip(f"Fast GPU shared library not built: {ENGINE_LIB_PATH}")
    lib = ctypes.CDLL(str(ENGINE_LIB_PATH))
    lib.tenzza_codec_probe.argtypes = []
    lib.tenzza_codec_probe.restype = ctypes.c_uint32
    lib.tenzza_codec_decompress_batch.argtypes = DECOMPRESS_BATCH_ARGTYPES
    lib.tenzza_codec_decompress_batch.restype = ctypes.c_int32
    lib.tenzza_storage_column_store_api.argtypes = []
    lib.tenzza_storage_column_store_api.restype = ctypes.POINTER(TenzzaColumnStoreAPI)
    lib.tenzza_device_alloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]
    lib.tenzza_device_alloc.restype = ctypes.c_int32
    lib.tenzza_device_free.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.tenzza_device_free.restype = ctypes.c_int32
    lib.tenzza_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    lib.tenzza_memcpy_h2d.restype = ctypes.c_int32
    lib.tenzza_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    lib.tenzza_memcpy_d2h.restype = ctypes.c_int32
    lib.tenzza_device_memset.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32]
    lib.tenzza_device_memset.restype = ctypes.c_int32
    lib.tenzza_device_sync.argtypes = [ctypes.c_int32]
    lib.tenzza_device_sync.restype = ctypes.c_int32

    caps = lib.tenzza_codec_probe()
    if caps == TENZZA_CODEC_CAP_NONE:
        pytest.skip("No active GPU available for GPU codec tests")
    return lib


def run_host_batch(
    lib,
    entries: list[tuple[int, bytes, int]],
    *,
    gap_bytes: int = 0,
    canary_byte: int = 0xA5,
    pass_optional_outs: bool = True,
    fn=None,
) -> tuple[int, list[bytes], list[int], list[int], bytes]:
    """Run a host-IO batch with optional canary guard gaps around every output slot."""
    num_pages = len(entries)
    src_buf = bytearray()
    pages_arr = (TenzzaCodecPageDesc * max(1, num_pages))()
    dst_offsets: list[int] = []
    dst_cursor = gap_bytes

    for i, (codec, comp, exp_len) in enumerate(entries):
        src_off = len(src_buf)
        src_buf.extend(comp)
        dst_offsets.append(dst_cursor)
        pages_arr[i] = TenzzaCodecPageDesc(
            src_offset=src_off,
            dst_offset=dst_cursor,
            compressed_bytes=len(comp),
            expected_uncompressed_bytes=exp_len,
            codec=codec,
            flags=0,
        )
        dst_cursor += exp_len + gap_bytes

    dst_total = dst_cursor if num_pages > 0 else 0
    src_raw = (ctypes.c_uint8 * max(1, len(src_buf))).from_buffer_copy(
        bytes(src_buf) if len(src_buf) > 0 else b"\x00"
    )
    dst_init = bytes([canary_byte]) * max(1, dst_total)
    dst_raw = (ctypes.c_uint8 * max(1, dst_total)).from_buffer_copy(dst_init)

    actual_arr = (ctypes.c_uint32 * max(1, num_pages))()
    status_arr = (ctypes.c_int32 * max(1, num_pages))()

    call_fn = fn if fn is not None else lib.tenzza_codec_decompress_batch
    rc = call_fn(
        pages_arr if num_pages > 0 else None,
        num_pages,
        ctypes.addressof(src_raw) if len(src_buf) > 0 else None,
        len(src_buf),
        ctypes.addressof(dst_raw) if dst_total > 0 else None,
        dst_total,
        TENZZA_CODEC_FLAG_HOST_IO,
        None,
        actual_arr if pass_optional_outs and num_pages > 0 else None,
        status_arr if pass_optional_outs and num_pages > 0 else None,
    )

    dst_bytes = bytes(dst_raw)[:dst_total]
    outputs = [
        dst_bytes[dst_offsets[i] : dst_offsets[i] + entries[i][2]] for i in range(num_pages)
    ]
    actuals = [int(actual_arr[i]) for i in range(num_pages)]
    statuses = [int(status_arr[i]) for i in range(num_pages)]
    return int(rc), outputs, actuals, statuses, dst_bytes

def _dev_alloc_bytes(lib: ctypes.CDLL, payload: bytes) -> ctypes.c_void_p:
    ptr = ctypes.c_void_p(0)
    assert lib.tenzza_device_alloc(max(1, len(payload)), ctypes.byref(ptr), 0) == 0
    if payload:
        src = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        assert lib.tenzza_memcpy_h2d(ptr, ctypes.addressof(src), len(payload), 0) == 0
    return ptr


def _dev_alloc_filled(lib: ctypes.CDLL, nbytes: int, fill_val: int) -> ctypes.c_void_p:
    ptr = ctypes.c_void_p(0)
    assert lib.tenzza_device_alloc(max(1, nbytes), ctypes.byref(ptr), 0) == 0
    if nbytes:
        assert lib.tenzza_device_memset(ptr, fill_val, nbytes, 0) == 0
    return ptr


def _dev_read_bytes(lib: ctypes.CDLL, ptr: ctypes.c_void_p, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    out = (ctypes.c_uint8 * nbytes)()
    assert lib.tenzza_memcpy_d2h(ctypes.addressof(out), ptr, nbytes, 0) == 0
    return bytes(out)

# =============================================================================
# 1. Probe, C ABI Wiring & Target Isolation Tests
# =============================================================================


def test_probe_and_column_store_api_wiring(codec_lib):
    caps = codec_lib.tenzza_codec_probe()
    assert (caps & TENZZA_CODEC_CAP_SNAPPY) != 0
    assert (caps & TENZZA_CODEC_CAP_LZ4_RAW) != 0

    api_ptr = codec_lib.tenzza_storage_column_store_api()
    assert bool(api_ptr)
    api = api_ptr.contents
    assert api.gpu_decompress_batch is not None
    assert api.gpu_decompress_batch != 0

    direct_addr = ctypes.cast(codec_lib.tenzza_codec_decompress_batch, ctypes.c_void_p).value
    assert api.gpu_decompress_batch == direct_addr

    # Invoke via TenzzaColumnStoreAPI::gpu_decompress_batch function pointer.
    via_api = DECOMPRESS_BATCH_CFUNCTYPE(api.gpu_decompress_batch)
    payload = b"hello gpu codec through TenzzaColumnStoreAPI!" * 16
    rc, outputs, actuals, statuses, _ = run_host_batch(
        codec_lib,
        [(TENZZA_CODEC_SNAPPY, snappy_compress(payload), len(payload))],
        fn=via_api,
    )
    assert rc == TENZZA_CODEC_OK
    assert statuses == [TENZZA_CODEC_OK]
    assert actuals == [len(payload)]
    assert outputs == [payload]

    # Verify arena_pool_stats slot [17] is wired and zero LibTorch is mapped.
    assert api.arena_pool_stats is not None and api.arena_pool_stats != 0
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    assert "libtorch" not in maps_text


# =============================================================================
# 2. Snappy Comprehensive Correctness Tests
# =============================================================================


def test_snappy_all_tag_types_literals_copies_and_rle(codec_lib):
    rng = random.Random(20260401)
    entries: list[tuple[int, bytes, int]] = []
    expected_outputs: list[bytes] = []

    # (a) Literal lengths 1..1000 covering inline (1..60) and extended (61..1000) tags.
    for lit_len in (1, 2, 15, 59, 60, 61, 64, 255, 256, 257, 300, 1000):
        plain = rng.randbytes(lit_len)
        comp = snappy_encode_varint(lit_len) + snappy_emit_literal(plain)
        entries.append((TENZZA_CODEC_SNAPPY, comp, lit_len))
        expected_outputs.append(plain)

    # (b) Explicit 1-, 2-, 3-, and 4-byte extended literal length encodings (codes 60..63).
    for extra_bytes in (1, 2, 3, 4):
        plain = rng.randbytes(37)
        comp = snappy_encode_varint(len(plain)) + snappy_emit_literal(
            plain, force_extra_bytes=extra_bytes
        )
        entries.append((TENZZA_CODEC_SNAPPY, comp, len(plain)))
        expected_outputs.append(plain)

    # (c) 1-byte offset copy (tag type 1, len 4..11, high 3 offset bits exercised via offset=1800).
    prefix_1800 = rng.randbytes(1800)
    plain_c1 = prefix_1800 + prefix_1800[0:11] + prefix_1800[1796:1800]
    comp_c1 = (
        snappy_encode_varint(len(plain_c1))
        + snappy_emit_literal(prefix_1800)
        + snappy_emit_copy_1(11, 1800)
        + snappy_emit_copy_1(4, 15)
    )
    entries.append((TENZZA_CODEC_SNAPPY, comp_c1, len(plain_c1)))
    expected_outputs.append(plain_c1)

    # (d) 2-byte offset copy (tag type 2, len 1..64, large 16-bit offset=40000).
    prefix_40k = rng.randbytes(40000)
    plain_c2 = prefix_40k + prefix_40k[0:64] + prefix_40k[100:101]
    comp_c2 = (
        snappy_encode_varint(len(plain_c2))
        + snappy_emit_literal(prefix_40k)
        + snappy_emit_copy_2(64, 40000)
        + snappy_emit_copy_2(1, 39964)
    )
    entries.append((TENZZA_CODEC_SNAPPY, comp_c2, len(plain_c2)))
    expected_outputs.append(plain_c2)

    # (e) 4-byte offset copy (tag type 3, offset=70000 > 65535).
    prefix_70k = rng.randbytes(70000)
    plain_c4 = prefix_70k + prefix_70k[0:64] + prefix_70k[1234:1244]
    comp_c4 = (
        snappy_encode_varint(len(plain_c4))
        + snappy_emit_literal(prefix_70k)
        + snappy_emit_copy_4(64, 70000)
        + snappy_emit_copy_4(10, 70064 - 1234)
    )
    entries.append((TENZZA_CODEC_SNAPPY, comp_c4, len(plain_c4)))
    expected_outputs.append(plain_c4)

    # (f) Overlapping RLE copies: offset=1 (tag1 & tag2), offset=3, offset=7.
    plain_rle1 = b"X" * 75
    comp_rle1 = (
        snappy_encode_varint(len(plain_rle1))
        + snappy_emit_literal(b"X")
        + snappy_emit_copy_1(10, 1)
        + snappy_emit_copy_2(64, 1)
    )
    entries.append((TENZZA_CODEC_SNAPPY, comp_rle1, len(plain_rle1)))
    expected_outputs.append(plain_rle1)

    plain_rle3 = (b"ABC" * 20)[:53]
    comp_rle3 = (
        snappy_encode_varint(len(plain_rle3))
        + snappy_emit_literal(b"ABC")
        + snappy_emit_copy_2(50, 3)
    )
    entries.append((TENZZA_CODEC_SNAPPY, comp_rle3, len(plain_rle3)))
    expected_outputs.append(plain_rle3)

    plain_rle7 = (b"0123456" * 10)[:70]
    comp_rle7 = (
        snappy_encode_varint(len(plain_rle7))
        + snappy_emit_literal(b"0123456")
        + snappy_emit_copy_4(63, 7)
    )
    entries.append((TENZZA_CODEC_SNAPPY, comp_rle7, len(plain_rle7)))
    expected_outputs.append(plain_rle7)

    # (g) Empty 0-byte Snappy page (varint 0).
    entries.append((TENZZA_CODEC_SNAPPY, b"\x00", 0))
    expected_outputs.append(b"")

    rc, outputs, actuals, statuses, _ = run_host_batch(codec_lib, entries)
    assert rc == TENZZA_CODEC_OK
    assert statuses == [TENZZA_CODEC_OK] * len(entries)
    assert actuals == [len(x) for x in expected_outputs]
    assert outputs == expected_outputs


def test_snappy_128_page_batch_and_mixed_codecs(codec_lib):
    rng = random.Random(20260402)

    # 128-page pure Snappy batch with varied compressibility & lengths.
    snappy_entries = []
    snappy_expected = []
    for i in range(128):
        if i == 0:
            plain = b""
        elif i % 4 == 0:
            plain = bytes([i & 0xFF]) * (17 + i * 31)
        elif i % 4 == 1:
            unit = f"row-{i}-payload|".encode("ascii")
            plain = (unit * (1 + (i % 50)))[: 25 + i * 19]
        elif i % 4 == 2:
            plain = rng.randbytes(1 + i * 29)
        else:
            plain = rng.randbytes(64) + (b"repeat_block_" * 30) + rng.randbytes(300)
        snappy_entries.append((TENZZA_CODEC_SNAPPY, snappy_compress(plain), len(plain)))
        snappy_expected.append(plain)

    rc, outputs, actuals, statuses, _ = run_host_batch(codec_lib, snappy_entries)
    assert rc == TENZZA_CODEC_OK
    assert statuses == [TENZZA_CODEC_OK] * 128
    assert actuals == [len(x) for x in snappy_expected]
    assert outputs == snappy_expected

    # Mixed batch: NONE + SNAPPY + LZ4_RAW + empty 0-byte pages in a single call.
    mixed_plain = [
        b"",
        b"",
        b"",
        rng.randbytes(513),
        b"alpha-beta-gamma-" * 80,
        rng.randbytes(4096) + b"Z" * 1024 + rng.randbytes(512),
        b"exact-none-copy-1234567890" * 20,
        b"Q" * 2048,
        b"abcde" * 333,
    ]
    mixed_codecs = [
        TENZZA_CODEC_NONE,
        TENZZA_CODEC_SNAPPY,
        TENZZA_CODEC_LZ4_RAW,
        TENZZA_CODEC_NONE,
        TENZZA_CODEC_SNAPPY,
        TENZZA_CODEC_LZ4_RAW,
        TENZZA_CODEC_NONE,
        TENZZA_CODEC_SNAPPY,
        TENZZA_CODEC_LZ4_RAW,
    ]
    mixed_entries = []
    for codec, plain in zip(mixed_codecs, mixed_plain):
        if codec == TENZZA_CODEC_NONE:
            comp = plain
        elif codec == TENZZA_CODEC_SNAPPY:
            comp = snappy_compress(plain)
        else:
            comp = lz4_raw_compress(plain)
        mixed_entries.append((codec, comp, len(plain)))

    # Also test optional out_actual_bytes=NULL, out_page_status=NULL.
    rc, outputs, _, _, _ = run_host_batch(
        codec_lib, mixed_entries, pass_optional_outs=False
    )
    assert rc == TENZZA_CODEC_OK
    assert outputs == mixed_plain


# =============================================================================
# 3. LZ4_RAW Comprehensive Correctness Tests (incl. 128 Pages & 1 MB Pages)
# =============================================================================


def test_lz4_raw_all_lengths_rle_128_pages_and_1mb_pages(codec_lib):
    rng = random.Random(20260403)
    entries: list[tuple[int, bytes, int]] = []
    expected_outputs: list[bytes] = []

    # (a) Empty 0-byte LZ4_RAW page.
    entries.append((TENZZA_CODEC_LZ4_RAW, b"", 0))
    expected_outputs.append(b"")

    # (b) Literal-only blocks across length boundaries (<15, ==15, >=270, >=1000).
    for lit_len in (1, 14, 15, 16, 269, 270, 271, 600, 2000):
        plain = rng.randbytes(lit_len)
        comp = lz4_raw_emit_sequence(plain)
        entries.append((TENZZA_CODEC_LZ4_RAW, comp, lit_len))
        expected_outputs.append(plain)

    # (c) Short & long matches across length boundaries (4, 18, 19, 273, 274, 275, 1000).
    for match_len in (4, 18, 19, 20, 273, 274, 275, 1000):
        seed_block = rng.randbytes(max(64, match_len))
        tail = b"TAIL!"
        plain = seed_block + seed_block[:match_len] + tail
        comp = lz4_raw_emit_sequence(seed_block, len(seed_block), match_len) + lz4_raw_emit_sequence(
            tail
        )
        entries.append((TENZZA_CODEC_LZ4_RAW, comp, len(plain)))
        expected_outputs.append(plain)

    # (d) Overlapping RLE matches: offset=1 (short & 4096B cooperative fill), offset=4, offset=5.
    for offset, pattern, match_len in (
        (1, b"R", 25),
        (1, b"K", 4096),
        (4, b"WXYZ", 120),
        (5, b"12345", 513),
    ):
        tail = b"END"
        plain = bytearray(pattern)
        for _ in range(match_len):
            plain.append(plain[-offset])
        plain.extend(tail)
        comp = lz4_raw_emit_sequence(pattern, offset, match_len) + lz4_raw_emit_sequence(tail)
        entries.append((TENZZA_CODEC_LZ4_RAW, comp, len(plain)))
        expected_outputs.append(bytes(plain))

    rc, outputs, actuals, statuses, _ = run_host_batch(codec_lib, entries)
    assert rc == TENZZA_CODEC_OK
    assert statuses == [TENZZA_CODEC_OK] * len(entries)
    assert actuals == [len(x) for x in expected_outputs]
    assert outputs == expected_outputs

    # (e) 128-page LZ4_RAW batch.
    batch128 = []
    expected128 = []
    for i in range(128):
        if i % 3 == 0:
            plain = (f"seg_{i}_".encode("ascii") * (10 + i))[: 32 + i * 23]
        elif i % 3 == 1:
            plain = bytes([(i * 7) & 0xFF]) * (1 + i * 40)
        else:
            plain = rng.randbytes(16 + i * 17)
        batch128.append((TENZZA_CODEC_LZ4_RAW, lz4_raw_compress(plain), len(plain)))
        expected128.append(plain)

    rc, outputs, actuals, statuses, _ = run_host_batch(codec_lib, batch128)
    assert rc == TENZZA_CODEC_OK
    assert statuses == [TENZZA_CODEC_OK] * 128
    assert actuals == [len(x) for x in expected128]
    assert outputs == expected128

    # (f) 1 MiB random page + 1 MiB highly-compressible page (both LZ4_RAW & SNAPPY).
    one_mb = 1 << 20
    rand_1mb = rng.randbytes(one_mb)
    comp_1mb = (b"0123456789ABCDEF" * 16 + b"\x00" * 768) * (one_mb // 1024)
    assert len(comp_1mb) == one_mb

    large_entries = [
        (TENZZA_CODEC_LZ4_RAW, lz4_raw_compress(rand_1mb), one_mb),
        (TENZZA_CODEC_LZ4_RAW, lz4_raw_compress(comp_1mb), one_mb),
        (TENZZA_CODEC_SNAPPY, snappy_compress(rand_1mb), one_mb),
        (TENZZA_CODEC_SNAPPY, snappy_compress(comp_1mb), one_mb),
    ]
    large_expected = [rand_1mb, comp_1mb, rand_1mb, comp_1mb]
    rc, outputs, actuals, statuses, _ = run_host_batch(codec_lib, large_entries)
    assert rc == TENZZA_CODEC_OK
    assert statuses == [TENZZA_CODEC_OK] * 4
    assert actuals == [one_mb] * 4
    assert outputs == large_expected


# =============================================================================
# 4. All 4 I/O Placement Modes & Custom GPU Stream Tests
# =============================================================================


def test_io_placement_modes_and_custom_stream(codec_lib):
    rng = random.Random(20260404)
    plain_pages = [
        rng.randbytes(4096),
        b"repeating-stream-pattern-" * 400,
        b"M" * 2048 + rng.randbytes(512) + b"N" * 2048,
        b"",
    ]
    codecs = [TENZZA_CODEC_NONE, TENZZA_CODEC_SNAPPY, TENZZA_CODEC_LZ4_RAW, TENZZA_CODEC_SNAPPY]
    comp_pages = [
        plain_pages[0],
        snappy_compress(plain_pages[1]),
        lz4_raw_compress(plain_pages[2]),
        snappy_compress(plain_pages[3]),
    ]

    canary_size = 64
    canary_val = 0x5A
    src_bytes = b"".join(comp_pages)

    pages_arr = (TenzzaCodecPageDesc * len(plain_pages))()
    src_cursor = 0
    dst_cursor = canary_size
    dst_slices: list[tuple[int, int]] = []
    for i, (codec, comp, plain) in enumerate(zip(codecs, comp_pages, plain_pages)):
        pages_arr[i] = TenzzaCodecPageDesc(
            src_offset=src_cursor,
            dst_offset=dst_cursor,
            compressed_bytes=len(comp),
            expected_uncompressed_bytes=len(plain),
            codec=codec,
            flags=0,
        )
        src_cursor += len(comp)
        dst_slices.append((dst_cursor, dst_cursor + len(plain)))
        dst_cursor += len(plain) + canary_size
    dst_total = dst_cursor

    # Use portable default stream (NULL) + tenzza_device_sync(0) (works with static CUDA/ROCm/Metal runtime).
    custom_stream = None
    src_host_buf = (ctypes.c_uint8 * len(src_bytes)).from_buffer_copy(src_bytes)
    src_dev_ptr = _dev_alloc_bytes(codec_lib, src_bytes)
    try:
        for io_flags in (
            TENZZA_CODEC_FLAG_HOST_IO,
            TENZZA_CODEC_FLAG_DST_DEVICE,
            TENZZA_CODEC_FLAG_SRC_DEVICE,
            TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
        ):
            src_is_dev = (io_flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0
            dst_is_dev = (io_flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0

            dst_dev_ptr = ctypes.c_void_p(0)
            if dst_is_dev:
                dst_dev_ptr = _dev_alloc_filled(codec_lib, dst_total, canary_val)
                dst_ptr = dst_dev_ptr.value
            else:
                dst_host_buf = (ctypes.c_uint8 * dst_total).from_buffer_copy(
                    bytes([canary_val]) * dst_total
                )
                dst_ptr = ctypes.addressof(dst_host_buf)

            try:
                src_ptr = src_dev_ptr.value if src_is_dev else ctypes.addressof(src_host_buf)
                actual_arr = (ctypes.c_uint32 * len(plain_pages))()
                status_arr = (ctypes.c_int32 * len(plain_pages))()

                rc = codec_lib.tenzza_codec_decompress_batch(
                    pages_arr,
                    len(plain_pages),
                    src_ptr,
                    len(src_bytes),
                    dst_ptr,
                    dst_total,
                    io_flags,
                    custom_stream,
                    actual_arr,
                    status_arr,
                )
                assert rc == TENZZA_CODEC_OK, f"Failed for io_flags={io_flags}"
                assert codec_lib.tenzza_device_sync(0) == 0
                assert [status_arr[i] for i in range(len(plain_pages))] == [TENZZA_CODEC_OK] * len(
                    plain_pages
                )
                assert [actual_arr[i] for i in range(len(plain_pages))] == [len(p) for p in plain_pages]

                result_bytes = (
                    _dev_read_bytes(codec_lib, dst_dev_ptr, dst_total)
                    if dst_is_dev
                    else bytes(dst_host_buf)
                )
                # Verify every page slice and every canary guard region.
                prev_end = 0
                for (start, end), expected in zip(dst_slices, plain_pages):
                    assert result_bytes[prev_end:start] == bytes([canary_val]) * (start - prev_end)
                    assert result_bytes[start:end] == expected
                    prev_end = end
                assert result_bytes[prev_end:dst_total] == bytes([canary_val]) * (dst_total - prev_end)
            finally:
                if dst_dev_ptr.value:
                    codec_lib.tenzza_device_free(dst_dev_ptr, 0)
    finally:
        codec_lib.tenzza_device_free(src_dev_ptr, 0)


# =============================================================================
# 5. Adversarial Fail-Closed Bounds Tests (Host IO + Device-to-Device VRAM)
# =============================================================================


def _adversarial_cases() -> list[tuple[str, int, bytes, int, int]]:
    """Returns (name, codec, malformed_compressed, expected_uncomp_bytes, expected_err)."""
    cases: list[tuple[str, int, bytes, int, int]] = []

    # --- SNAPPY malformed inputs ---
    # 1. Truncated Snappy varint (empty input and incomplete multi-byte varint)
    cases.append(("snappy_empty_varint", TENZZA_CODEC_SNAPPY, b"", 8, TENZZA_CODEC_ERR_CORRUPT_INPUT))
    cases.append(
        ("snappy_truncated_varint", TENZZA_CODEC_SNAPPY, b"\x80\x80", 8, TENZZA_CODEC_ERR_CORRUPT_INPUT)
    )
    # 2. 32-bit overflowing Snappy varint
    cases.append(
        (
            "snappy_overflow_varint",
            TENZZA_CODEC_SNAPPY,
            b"\xff\xff\xff\xff\x10",
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 3. Snappy varint > expected_uncompressed_bytes
    cases.append(
        (
            "snappy_varint_gt_expected",
            TENZZA_CODEC_SNAPPY,
            snappy_compress(b"A" * 32),
            16,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    # 4. Snappy varint < expected_uncompressed_bytes
    cases.append(
        (
            "snappy_varint_lt_expected",
            TENZZA_CODEC_SNAPPY,
            snappy_compress(b"A" * 8),
            16,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 5. Truncated Snappy literal (inline + 4-byte extended overflow 0xFFFFFFFF + 1)
    cases.append(
        (
            "snappy_truncated_lit",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(20) + bytes([(19 << 2)]) + b"12345",
            20,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    cases.append(
        (
            "snappy_ext4_lit_overflow",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(16) + bytes([(63 << 2), 0xFF, 0xFF, 0xFF, 0xFF]) + b"abcd",
            16,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 6. Snappy literal overflowing dst_end
    cases.append(
        (
            "snappy_lit_overflow_dst",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(10) + snappy_emit_literal(b"123456") + snappy_emit_literal(b"abcdef"),
            10,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    # 7. Snappy copy offset == 0 (tag types 1, 2, 3)
    cases.append(
        (
            "snappy_copy1_offset0",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCD") + bytes([0x01, 0x00]),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    cases.append(
        (
            "snappy_copy2_offset0",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCD") + bytes([0x0E, 0x00, 0x00]),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    cases.append(
        (
            "snappy_copy4_offset0",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8)
            + snappy_emit_literal(b"ABCD")
            + bytes([0x0F, 0x00, 0x00, 0x00, 0x00]),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 8. Snappy copy offset > dst_pos (tag types 1, 2, 3)
    cases.append(
        (
            "snappy_copy1_offset_gt_dst",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCD") + snappy_emit_copy_1(4, 5),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    cases.append(
        (
            "snappy_copy2_offset_gt_dst",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCD") + snappy_emit_copy_2(4, 50),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    cases.append(
        (
            "snappy_copy4_offset_gt_dst",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCD") + snappy_emit_copy_4(4, 100000),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 9. Snappy copy overflowing dst_end (tag types 1, 2, 3)
    cases.append(
        (
            "snappy_copy1_overflow_dst",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCDEF") + snappy_emit_copy_1(4, 2),
            8,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    cases.append(
        (
            "snappy_copy2_overflow_dst",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCDEF") + snappy_emit_copy_2(10, 2),
            8,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    cases.append(
        (
            "snappy_copy4_overflow_dst",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCDEF") + snappy_emit_copy_4(10, 2),
            8,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    # 10. Snappy truncated copy offset & under-decoded stream
    cases.append(
        (
            "snappy_copy2_truncated",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(8) + snappy_emit_literal(b"ABCD") + bytes([0x0E, 0x01]),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    cases.append(
        (
            "snappy_under_decoded",
            TENZZA_CODEC_SNAPPY,
            snappy_encode_varint(12) + snappy_emit_literal(b"ABCD"),
            12,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )

    # --- LZ4_RAW malformed inputs ---
    # 1. Truncated LZ4 literal (inline + extended 0xFF chain)
    cases.append(
        ("lz4_truncated_lit", TENZZA_CODEC_LZ4_RAW, bytes([0x80]) + b"123", 8, TENZZA_CODEC_ERR_CORRUPT_INPUT)
    )
    cases.append(
        (
            "lz4_truncated_ext_lit",
            TENZZA_CODEC_LZ4_RAW,
            bytes([0xF0, 0xFF, 0xFF, 0x05]) + b"short",
            600,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 2. LZ4 literal overflowing dst_end
    cases.append(
        (
            "lz4_lit_overflow_dst",
            TENZZA_CODEC_LZ4_RAW,
            lz4_raw_emit_sequence(b"0123456789ABCDEF"),
            8,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    # 3. LZ4 truncated 2-byte offset
    cases.append(
        (
            "lz4_truncated_offset",
            TENZZA_CODEC_LZ4_RAW,
            bytes([0x40]) + b"ABCD" + bytes([0x01]),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 4. LZ4 offset == 0
    cases.append(
        (
            "lz4_offset0",
            TENZZA_CODEC_LZ4_RAW,
            bytes([0x40]) + b"ABCD" + struct.pack("<H", 0),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 5. LZ4 offset > dst_pos
    cases.append(
        (
            "lz4_offset_gt_dst",
            TENZZA_CODEC_LZ4_RAW,
            bytes([0x40]) + b"ABCD" + struct.pack("<H", 5),
            8,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    # 6. LZ4 match overflowing dst_end (inline + extended 0xFF chain)
    cases.append(
        (
            "lz4_match_overflow_dst",
            TENZZA_CODEC_LZ4_RAW,
            bytes([0x45]) + b"ABCD" + struct.pack("<H", 2),
            8,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    cases.append(
        (
            "lz4_ext_match_overflow_dst",
            TENZZA_CODEC_LZ4_RAW,
            bytes([0x4F]) + b"ABCD" + struct.pack("<H", 1) + bytes([0xFF, 0xFF, 0x00]),
            20,
            TENZZA_CODEC_ERR_OUTPUT_OVERFLOW,
        )
    )
    # 7. LZ4 truncated extended match length & under-decoded stream
    cases.append(
        (
            "lz4_truncated_ext_match",
            TENZZA_CODEC_LZ4_RAW,
            bytes([0x4F]) + b"ABCD" + struct.pack("<H", 1) + bytes([0xFF]),
            400,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )
    cases.append(
        (
            "lz4_under_decoded",
            TENZZA_CODEC_LZ4_RAW,
            lz4_raw_emit_sequence(b"ABCD"),
            12,
            TENZZA_CODEC_ERR_CORRUPT_INPUT,
        )
    )

    # --- NONE length mismatch ---
    cases.append(("none_overflow", TENZZA_CODEC_NONE, b"12345678", 4, TENZZA_CODEC_ERR_OUTPUT_OVERFLOW))
    cases.append(("none_underflow", TENZZA_CODEC_NONE, b"1234", 8, TENZZA_CODEC_ERR_CORRUPT_INPUT))
    return cases


def test_adversarial_fail_closed_host_and_device_with_canaries(codec_lib):
    valid_left = b"LEFT_NEIGHBOR_MUST_SURVIVE_" * 8
    valid_right = b"RIGHT_NEIGHBOR_MUST_SURVIVE_" * 9
    left_comp = snappy_compress(valid_left)
    right_comp = lz4_raw_compress(valid_right)
    canary_gap = 64
    canary_val = 0xA5

    cases = _adversarial_cases()

    # 1. Run every adversarial case in HOST_IO mode surrounded by valid neighbors & canaries.
    for name, bad_codec, bad_comp, bad_exp, expected_err in cases:
        entries = [
            (TENZZA_CODEC_SNAPPY, left_comp, len(valid_left)),
            (bad_codec, bad_comp, bad_exp),
            (TENZZA_CODEC_LZ4_RAW, right_comp, len(valid_right)),
        ]
        rc, outputs, actuals, statuses, raw_dst = run_host_batch(
            codec_lib, entries, gap_bytes=canary_gap, canary_byte=canary_val
        )
        assert rc == expected_err, f"{name}: got rc={rc}, expected {expected_err}"
        assert statuses[0] == TENZZA_CODEC_OK, f"{name}: left neighbor status={statuses[0]}"
        assert statuses[1] == expected_err, f"{name}: bad page status={statuses[1]}"
        assert statuses[2] == TENZZA_CODEC_OK, f"{name}: right neighbor status={statuses[2]}"
        assert actuals[0] == len(valid_left)
        assert actuals[1] == 0
        assert actuals[2] == len(valid_right)
        assert outputs[0] == valid_left, f"{name}: left neighbor corrupted"
        assert outputs[2] == valid_right, f"{name}: right neighbor corrupted"

        # Verify ALL 4 canary guard bands (prefix, gap1, gap2, suffix) are untouched!
        c0_end = canary_gap
        p0_end = c0_end + len(valid_left)
        c1_end = p0_end + canary_gap
        p1_end = c1_end + bad_exp
        c2_end = p1_end + canary_gap
        p2_end = c2_end + len(valid_right)
        c3_end = p2_end + canary_gap
        sentinel = bytes([canary_val]) * canary_gap
        assert raw_dst[0:c0_end] == sentinel, f"{name}: prefix canary corrupted"
        assert raw_dst[p0_end:c1_end] == sentinel, f"{name}: gap1 canary corrupted"
        assert raw_dst[p1_end:c2_end] == sentinel, f"{name}: gap2 canary corrupted"
        assert raw_dst[p2_end:c3_end] == sentinel, f"{name}: suffix canary corrupted"

    # 2. Also run every adversarial case in pure DEVICE-TO-DEVICE VRAM mode with VRAM canaries!
    for name, bad_codec, bad_comp, bad_exp, expected_err in cases:
        src_blob = left_comp + bad_comp + right_comp
        src_dev = _dev_alloc_bytes(codec_lib, src_blob)

        p0_off = canary_gap
        p1_off = p0_off + len(valid_left) + canary_gap
        p2_off = p1_off + bad_exp + canary_gap
        dst_total = p2_off + len(valid_right) + canary_gap
        dst_dev = _dev_alloc_filled(codec_lib, dst_total, canary_val)
        try:
            pages_arr = (TenzzaCodecPageDesc * 3)(
                TenzzaCodecPageDesc(0, p0_off, len(left_comp), len(valid_left), TENZZA_CODEC_SNAPPY, 0),
                TenzzaCodecPageDesc(
                    len(left_comp), p1_off, len(bad_comp), bad_exp, bad_codec, 0
                ),
                TenzzaCodecPageDesc(
                    len(left_comp) + len(bad_comp),
                    p2_off,
                    len(right_comp),
                    len(valid_right),
                    TENZZA_CODEC_LZ4_RAW,
                    0,
                ),
            )
            actual_arr = (ctypes.c_uint32 * 3)()
            status_arr = (ctypes.c_int32 * 3)()
            rc = codec_lib.tenzza_codec_decompress_batch(
                pages_arr,
                3,
                src_dev.value,
                len(src_blob),
                dst_dev.value,
                dst_total,
                TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
                None,
                actual_arr,
                status_arr,
            )
            assert rc == expected_err, f"device:{name}: got rc={rc}, expected {expected_err}"
            assert [status_arr[0], status_arr[1], status_arr[2]] == [
                TENZZA_CODEC_OK,
                expected_err,
                TENZZA_CODEC_OK,
            ]
            assert [actual_arr[0], actual_arr[1], actual_arr[2]] == [
                len(valid_left),
                0,
                len(valid_right),
            ]
            raw_vram = _dev_read_bytes(codec_lib, dst_dev, dst_total)
            sentinel = bytes([canary_val]) * canary_gap
            assert raw_vram[0:p0_off] == sentinel, f"device:{name}: prefix VRAM canary corrupted"
            assert (
                raw_vram[p0_off : p0_off + len(valid_left)] == valid_left
            ), f"device:{name}: left VRAM page corrupted"
            assert (
                raw_vram[p0_off + len(valid_left) : p1_off] == sentinel
            ), f"device:{name}: gap1 VRAM canary corrupted"
            assert (
                raw_vram[p1_off + bad_exp : p2_off] == sentinel
            ), f"device:{name}: gap2 VRAM canary corrupted"
            assert (
                raw_vram[p2_off : p2_off + len(valid_right)] == valid_right
            ), f"device:{name}: right VRAM page corrupted"
            assert (
                raw_vram[p2_off + len(valid_right) : dst_total] == sentinel
            ), f"device:{name}: suffix VRAM canary corrupted"
        finally:
            codec_lib.tenzza_device_free(dst_dev, 0)
            codec_lib.tenzza_device_free(src_dev, 0)

    # 3. Verify GPU context remains 100% healthy for subsequent valid batches.
    rng = random.Random(20260405)
    follow_entries = []
    follow_expected = []
    for i in range(32):
        plain = rng.randbytes(100 + i * 37) + b"HEALTH_OK_" * 20
        codec = TENZZA_CODEC_SNAPPY if (i % 2 == 0) else TENZZA_CODEC_LZ4_RAW
        comp = snappy_compress(plain) if codec == TENZZA_CODEC_SNAPPY else lz4_raw_compress(plain)
        follow_entries.append((codec, comp, len(plain)))
        follow_expected.append(plain)

    rc, outputs, actuals, statuses, _ = run_host_batch(codec_lib, follow_entries)
    assert rc == TENZZA_CODEC_OK
    assert statuses == [TENZZA_CODEC_OK] * 32
    assert actuals == [len(x) for x in follow_expected]
    assert outputs == follow_expected


# =============================================================================
# 6. Host Pre-Validation, Overflow Guards & ZSTD/GZIP Runtime Behavior Tests
# =============================================================================


def test_host_prevalidation_and_overflow_guards(codec_lib):
    buf = (ctypes.c_uint8 * 64)()
    out_buf = (ctypes.c_uint8 * 64)()

    # num_pages == 0 succeeds cleanly.
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            None, 0, None, 0, None, 0, TENZZA_CODEC_FLAG_HOST_IO, None, None, None
        )
        == TENZZA_CODEC_OK
    )

    # pages == NULL with num_pages > 0 -> INVALID_ARG.
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            None, 1, ctypes.addressof(buf), 64, ctypes.addressof(out_buf), 64, 0, None, None, None
        )
        == TENZZA_CODEC_ERR_INVALID_ARG
    )

    # Invalid io_flags bits -> INVALID_ARG.
    valid_page = (TenzzaCodecPageDesc * 1)(
        TenzzaCodecPageDesc(0, 0, 4, 4, TENZZA_CODEC_NONE, 0)
    )
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            valid_page, 1, ctypes.addressof(buf), 64, ctypes.addressof(out_buf), 64, 1 << 5, None, None, None
        )
        == TENZZA_CODEC_ERR_INVALID_ARG
    )

    # Non-zero reserved page flags -> INVALID_ARG.
    bad_flags = (TenzzaCodecPageDesc * 1)(TenzzaCodecPageDesc(0, 0, 4, 4, TENZZA_CODEC_NONE, 1))
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            bad_flags, 1, ctypes.addressof(buf), 64, ctypes.addressof(out_buf), 64, 0, None, None, None
        )
        == TENZZA_CODEC_ERR_INVALID_ARG
    )

    # 64-bit src_offset + compressed_bytes wraparound -> INVALID_ARG.
    src_wrap = (TenzzaCodecPageDesc * 1)(
        TenzzaCodecPageDesc((1 << 64) - 8, 0, 16, 16, TENZZA_CODEC_NONE, 0)
    )
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            src_wrap, 1, ctypes.addressof(buf), 64, ctypes.addressof(out_buf), 64, 0, None, None, None
        )
        == TENZZA_CODEC_ERR_INVALID_ARG
    )

    # 64-bit dst_offset + expected_uncompressed_bytes wraparound -> INVALID_ARG.
    dst_wrap = (TenzzaCodecPageDesc * 1)(
        TenzzaCodecPageDesc(0, (1 << 64) - 8, 16, 16, TENZZA_CODEC_NONE, 0)
    )
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            dst_wrap, 1, ctypes.addressof(buf), 64, ctypes.addressof(out_buf), 64, 0, None, None, None
        )
        == TENZZA_CODEC_ERR_INVALID_ARG
    )

    # src_offset + compressed_bytes > src_total_bytes -> INVALID_ARG.
    src_oob = (TenzzaCodecPageDesc * 1)(TenzzaCodecPageDesc(60, 0, 8, 8, TENZZA_CODEC_NONE, 0))
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            src_oob, 1, ctypes.addressof(buf), 64, ctypes.addressof(out_buf), 64, 0, None, None, None
        )
        == TENZZA_CODEC_ERR_INVALID_ARG
    )

    # dst_offset + expected_uncompressed_bytes > dst_total_bytes -> INVALID_ARG.
    dst_oob = (TenzzaCodecPageDesc * 1)(TenzzaCodecPageDesc(0, 60, 8, 8, TENZZA_CODEC_NONE, 0))
    assert (
        codec_lib.tenzza_codec_decompress_batch(
            dst_oob, 1, ctypes.addressof(buf), 64, ctypes.addressof(out_buf), 64, 0, None, None, None
        )
        == TENZZA_CODEC_ERR_INVALID_ARG
    )

    # Unknown codec enum -> UNSUPPORTED.
    rc, _, actuals, statuses, _ = run_host_batch(codec_lib, [(99, b"abcd", 4)])
    assert rc == TENZZA_CODEC_ERR_UNSUPPORTED
    assert statuses == [TENZZA_CODEC_ERR_UNSUPPORTED]
    assert actuals == [0]


def test_zstd_and_gzip_runtime_support_or_graceful_unsupported(codec_lib):
    caps = codec_lib.tenzza_codec_probe()
    payload = b"Outer block codec optional nvcomp check payload! " * 64
    gzip_blob = gzip.compress(payload)
    # Minimal placeholder ZSTD frame header when checking unsupported fail-closed behavior.
    zstd_placeholder = b"\x28\xb5\x2f\xfd\x00\x00\x01\x00\x00"

    if (caps & TENZZA_CODEC_CAP_GZIP) == 0:
        rc, _, actuals, statuses, _ = run_host_batch(
            codec_lib, [(TENZZA_CODEC_GZIP, gzip_blob, len(payload))]
        )
        assert rc == TENZZA_CODEC_ERR_UNSUPPORTED
        assert statuses == [TENZZA_CODEC_ERR_UNSUPPORTED]
        assert actuals == [0]

        # Also verify mixed valid SNAPPY + unsupported GZIP preserves valid page and fails closed.
        snappy_blob = snappy_compress(payload)
        rc, outputs, actuals, statuses, _ = run_host_batch(
            codec_lib,
            [
                (TENZZA_CODEC_SNAPPY, snappy_blob, len(payload)),
                (TENZZA_CODEC_GZIP, gzip_blob, len(payload)),
            ],
        )
        assert rc == TENZZA_CODEC_ERR_UNSUPPORTED
        assert statuses == [TENZZA_CODEC_OK, TENZZA_CODEC_ERR_UNSUPPORTED]
        assert actuals == [len(payload), 0]
        assert outputs[0] == payload
    else:
        rc, outputs, actuals, statuses, _ = run_host_batch(
            codec_lib, [(TENZZA_CODEC_GZIP, gzip_blob, len(payload))]
        )
        assert rc == TENZZA_CODEC_OK
        assert statuses == [TENZZA_CODEC_OK]
        assert actuals == [len(payload)]
        assert outputs == [payload]

    if (caps & TENZZA_CODEC_CAP_ZSTD) == 0:
        rc, _, actuals, statuses, _ = run_host_batch(
            codec_lib, [(TENZZA_CODEC_ZSTD, zstd_placeholder, 16)]
        )
        assert rc == TENZZA_CODEC_ERR_UNSUPPORTED
        assert statuses == [TENZZA_CODEC_ERR_UNSUPPORTED]
        assert actuals == [0]
    else:
        zstd_mod = pytest.importorskip("zstandard")
        zstd_blob = zstd_mod.ZstdCompressor().compress(payload)
        rc, outputs, actuals, statuses, _ = run_host_batch(
            codec_lib, [(TENZZA_CODEC_ZSTD, zstd_blob, len(payload))]
        )
        assert rc == TENZZA_CODEC_OK
        assert statuses == [TENZZA_CODEC_OK]
        assert actuals == [len(payload)]
        assert outputs == [payload]


def test_sparse_source_out_of_order_dst_and_multithreaded_pool(codec_lib):
    rng = random.Random(20260406)
    p0 = rng.randbytes(1024) + b"SP0_" * 64
    p1 = b"SP1_REPEAT_" * 200
    c0 = snappy_compress(p0)
    c1 = lz4_raw_compress(p1)

    # Sparse host src_buf with > 1 MiB gap triggers compact H2D staging path;
    # reversed dst_offset order triggers non-contiguous host D2H path with sentinel preservation.
    gap_src = (1 << 20) + 4096
    src_blob = c0 + (b"\x00" * gap_src) + c1
    canary_val = 0xCC
    canary_gap = 32
    dst_off_1 = canary_gap
    dst_off_0 = dst_off_1 + len(p1) + canary_gap
    dst_total = dst_off_0 + len(p0) + canary_gap

    pages_arr = (TenzzaCodecPageDesc * 2)(
        TenzzaCodecPageDesc(0, dst_off_0, len(c0), len(p0), TENZZA_CODEC_SNAPPY, 0),
        TenzzaCodecPageDesc(len(c0) + gap_src, dst_off_1, len(c1), len(p1), TENZZA_CODEC_LZ4_RAW, 0),
    )
    src_raw = (ctypes.c_uint8 * len(src_blob)).from_buffer_copy(src_blob)
    dst_raw = (ctypes.c_uint8 * dst_total).from_buffer_copy(bytes([canary_val]) * dst_total)
    actual_arr = (ctypes.c_uint32 * 2)()
    status_arr = (ctypes.c_int32 * 2)()

    rc = codec_lib.tenzza_codec_decompress_batch(
        pages_arr,
        2,
        ctypes.addressof(src_raw),
        len(src_blob),
        ctypes.addressof(dst_raw),
        dst_total,
        TENZZA_CODEC_FLAG_HOST_IO,
        None,
        actual_arr,
        status_arr,
    )
    assert rc == TENZZA_CODEC_OK
    assert [status_arr[0], status_arr[1]] == [TENZZA_CODEC_OK, TENZZA_CODEC_OK]
    assert [actual_arr[0], actual_arr[1]] == [len(p0), len(p1)]
    out_bytes = bytes(dst_raw)
    sentinel = bytes([canary_val]) * canary_gap
    assert out_bytes[0:dst_off_1] == sentinel
    assert out_bytes[dst_off_1 : dst_off_1 + len(p1)] == p1
    assert out_bytes[dst_off_1 + len(p1) : dst_off_0] == sentinel
    assert out_bytes[dst_off_0 : dst_off_0 + len(p0)] == p0
    assert out_bytes[dst_off_0 + len(p0) : dst_total] == sentinel

    # Concurrent 8-thread stress (exceeds 4-slot pool to exercise private fallback cleanly).
    def worker(tid: int) -> None:
        local_rng = random.Random(9000 + tid)
        for rep in range(6):
            a = local_rng.randbytes(300 + tid * 19 + rep * 7)
            b = (f"thr{tid}_rep{rep}_".encode("ascii") * 40)[: 512 + tid * 13]
            c = bytes([(tid + rep) & 0xFF]) * 777
            entries = [
                (TENZZA_CODEC_SNAPPY, snappy_compress(a), len(a)),
                (TENZZA_CODEC_LZ4_RAW, lz4_raw_compress(b), len(b)),
                (TENZZA_CODEC_NONE, c, len(c)),
            ]
            w_rc, w_out, w_act, w_st, _ = run_host_batch(codec_lib, entries)
            assert w_rc == TENZZA_CODEC_OK
            assert w_st == [TENZZA_CODEC_OK, TENZZA_CODEC_OK, TENZZA_CODEC_OK]
            assert w_act == [len(a), len(b), len(c)]
            assert w_out == [a, b, c]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(worker, t) for t in range(8)]
        for f in futs:
            f.result()


def test_real_duckdb_parquet_snappy_and_lz4_raw_cross_verify(codec_lib):
    """Cross-verify GPU SNAPPY and LZ4_RAW decoders against real DuckDB Parquet pages."""
    duckdb = pytest.importorskip("duckdb")

    def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
        res, shift = 0, 0
        while True:
            b = buf[pos]
            pos += 1
            res |= (b & 0x7F) << shift
            if not (b & 0x80):
                return res, pos
            shift += 7

    def zigzag_decode(n: int) -> int:
        return (n >> 1) ^ -(n & 1)

    def skip_thrift_field(buf: bytes, pos: int, ftype: int) -> int:
        if ftype in (1, 2):
            return pos
        if ftype == 3:
            return pos + 1
        if ftype in (4, 5, 6):
            _, pos = read_varint(buf, pos)
            return pos
        if ftype == 7:
            return pos + 8
        if ftype == 8:
            n, pos = read_varint(buf, pos)
            return pos + n
        if ftype in (9, 10):
            b = buf[pos]
            pos += 1
            size = (b >> 4) & 0xF
            et = b & 0xF
            if size == 15:
                size, pos = read_varint(buf, pos)
            for _ in range(size):
                pos = skip_thrift_field(buf, pos, et)
            return pos
        if ftype == 12:
            while True:
                b = buf[pos]
                pos += 1
                if b == 0:
                    return pos
                delta = (b >> 4) & 0xF
                ft = b & 0xF
                if delta == 0:
                    _, pos = read_varint(buf, pos)
                pos = skip_thrift_field(buf, pos, ft)
        raise AssertionError(f"Unsupported Thrift compact field type {ftype}")

    def parse_page_header(buf: bytes, pos: int) -> tuple[dict[int, int], int]:
        fid = 0
        fields: dict[int, int] = {}
        while True:
            b = buf[pos]
            pos += 1
            if b == 0:
                break
            delta = (b >> 4) & 0xF
            ft = b & 0xF
            if delta == 0:
                raw_fid, pos = read_varint(buf, pos)
                fid = zigzag_decode(raw_fid)
            else:
                fid += delta
            if ft == 5 and fid in (1, 2, 3):
                v, pos = read_varint(buf, pos)
                fields[fid] = zigzag_decode(v)
            else:
                pos = skip_thrift_field(buf, pos, ft)
        return fields, pos

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        con = duckdb.connect()
        con.execute(
            "CREATE TABLE t AS SELECT i::BIGINT AS k, "
            "('payload_' || (i % 23)::VARCHAR || '_' || repeat('a', (i % 35)::INT)) AS s "
            "FROM range(40000) r(i)"
        )
        extracted: dict[str, list[tuple[bytes, int]]] = {}
        for comp_name in ("UNCOMPRESSED", "SNAPPY", "LZ4_RAW"):
            pq = td_path / f"{comp_name}.parquet"
            con.execute(f"COPY t TO '{pq}' (FORMAT PARQUET, COMPRESSION {comp_name})")
            raw = pq.read_bytes()
            meta = con.execute(
                f"SELECT data_page_offset, dictionary_page_offset, total_compressed_size "
                f"FROM parquet_metadata('{pq}')"
            ).fetchall()
            pages: list[tuple[bytes, int]] = []
            for data_off, dict_off, comp_sz in meta:
                start = dict_off if dict_off is not None else data_off
                end = start + comp_sz
                pos = start
                while pos < end:
                    hdr, pos = parse_page_header(raw, pos)
                    uncomp_sz = hdr[2]
                    comp_page_sz = hdr[3]
                    pages.append((raw[pos : pos + comp_page_sz], uncomp_sz))
                    pos += comp_page_sz
            extracted[comp_name] = pages

        ref_pages = [p[0] for p in extracted["UNCOMPRESSED"]]
        assert len(ref_pages) >= 2
        for comp_name, codec_id in (("SNAPPY", TENZZA_CODEC_SNAPPY), ("LZ4_RAW", TENZZA_CODEC_LZ4_RAW)):
            comp_pages = extracted[comp_name]
            assert len(comp_pages) == len(ref_pages)
            entries = [(codec_id, comp, uncomp_sz) for comp, uncomp_sz in comp_pages]
            rc, outputs, actuals, statuses, _ = run_host_batch(codec_lib, entries)
            assert rc == TENZZA_CODEC_OK
            assert statuses == [TENZZA_CODEC_OK] * len(entries)
            assert actuals == [len(r) for r in ref_pages]
            assert outputs == ref_pages

