# SPDX-License-Identifier: Apache-2.0
"""Comprehensive byte-exact unit, fuzz, fail-closed, and throughput tests for the
in-tree portable RFC 8878 GPU-parallel Zstd decompressor (`tqex_gpu_decompress_batch_v1`).
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import time
from typing import Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_GPU_LIB = REPO_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# TqexBlockCodecKind
TQEX_CODEC_NONE = 0
TQEX_CODEC_SNAPPY = 1
TQEX_CODEC_LZ4_RAW = 2
TQEX_CODEC_ZSTD = 3
TQEX_CODEC_GZIP = 4
TQEX_CODEC_RANS_32 = 5
TQEX_CODEC_LZ4_RANS = 6

# TqexGpuCodecStatus
TQEX_CODEC_OK = 0
TQEX_CODEC_ERR_INVALID_ARG = -1
TQEX_CODEC_ERR_UNSUPPORTED = -2
TQEX_CODEC_ERR_CORRUPT_INPUT = -3
TQEX_CODEC_ERR_OUTPUT_OVERFLOW = -4
TQEX_CODEC_ERR_DEVICE = -5

# TqexGpuCodecCaps
TQEX_CODEC_CAP_ZSTD = 1 << 2

# TqexGpuCodecBatchFlags
TQEX_CODEC_FLAG_HOST_IO = 0
TQEX_CODEC_FLAG_SRC_DEVICE = 1 << 0
TQEX_CODEC_FLAG_DST_DEVICE = 1 << 1


class TqexGpuCodecPageDesc(ctypes.Structure):
    _fields_ = [
        ("src_offset", ctypes.c_uint64),
        ("dst_offset", ctypes.c_uint64),
        ("compressed_bytes", ctypes.c_uint32),
        ("expected_uncompressed_bytes", ctypes.c_uint32),
        ("codec", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class TqexGpuCodecCompressPageDesc(ctypes.Structure):
    _fields_ = [
        ("src_offset", ctypes.c_uint64),
        ("dst_offset", ctypes.c_uint64),
        ("uncompressed_bytes", ctypes.c_uint32),
        ("max_compressed_bytes", ctypes.c_uint32),
        ("codec", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class _ZstdInBuffer(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


class _ZstdOutBuffer(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


class LibZstdRef:
    """Reference CPU Zstd compressor/decompressor backed by system libzstd.so.1."""

    ZSTD_c_compressionLevel = 100
    ZSTD_c_windowLog = 101
    ZSTD_c_contentSizeFlag = 200
    ZSTD_c_checksumFlag = 201
    ZSTD_e_end = 2

    def __init__(self) -> None:
        lib = None
        for name in ("libzstd.so.1", "libzstd.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            pytest.skip("libzstd.so.1 not available for Zstd test vector generation")
        self.lib = lib
        self.lib.ZSTD_createCCtx.restype = ctypes.c_void_p
        self.lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
        self.lib.ZSTD_CCtx_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.ZSTD_CCtx_reset.restype = ctypes.c_size_t
        self.lib.ZSTD_CCtx_setParameter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.ZSTD_CCtx_setParameter.restype = ctypes.c_size_t
        self.lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        self.lib.ZSTD_isError.restype = ctypes.c_uint
        self.lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        self.lib.ZSTD_compressBound.restype = ctypes.c_size_t
        self.lib.ZSTD_compress2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.lib.ZSTD_compress2.restype = ctypes.c_size_t
        self.lib.ZSTD_compressStream2.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZstdOutBuffer),
            ctypes.POINTER(_ZstdInBuffer),
            ctypes.c_int,
        ]
        self.lib.ZSTD_compressStream2.restype = ctypes.c_size_t
        self.lib.ZSTD_decompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.lib.ZSTD_decompress.restype = ctypes.c_size_t

    def compress(
        self,
        data: bytes,
        *,
        level: int = 3,
        window_log: int = 0,
        checksum: bool = False,
        content_size: bool = True,
        streaming: bool = False,
    ) -> bytes:
        cctx = self.lib.ZSTD_createCCtx()
        assert cctx
        try:
            for p, v in (
                (self.ZSTD_c_compressionLevel, int(level)),
                (self.ZSTD_c_windowLog, int(window_log)),
                (self.ZSTD_c_contentSizeFlag, 1 if content_size else 0),
                (self.ZSTD_c_checksumFlag, 1 if checksum else 0),
            ):
                rc = self.lib.ZSTD_CCtx_setParameter(cctx, p, v)
                assert not self.lib.ZSTD_isError(rc), f"ZSTD param {p}={v} failed"

            bound = max(64, int(self.lib.ZSTD_compressBound(len(data))) + 64)
            out_buf = ctypes.create_string_buffer(bound)
            src_buf = ctypes.create_string_buffer(data, max(1, len(data)))

            if streaming:
                # Streaming mode without pledged src size forces Single_Segment_Flag=0
                # and emits an explicit Window_Descriptor byte (plus no FCS when content_size=False).
                in_b = _ZstdInBuffer(ctypes.addressof(src_buf), len(data), 0)
                out_b = _ZstdOutBuffer(ctypes.addressof(out_buf), bound, 0)
                while True:
                    rem = self.lib.ZSTD_compressStream2(
                        cctx, ctypes.byref(out_b), ctypes.byref(in_b), self.ZSTD_e_end
                    )
                    assert not self.lib.ZSTD_isError(rem), "ZSTD_compressStream2 failed"
                    if rem == 0:
                        break
                comp = out_buf.raw[: out_b.pos]
            else:
                clen = self.lib.ZSTD_compress2(
                    cctx, out_buf, bound, src_buf if data else None, len(data)
                )
                assert not self.lib.ZSTD_isError(clen), "ZSTD_compress2 failed"
                comp = out_buf.raw[:clen]
            return comp
        finally:
            self.lib.ZSTD_freeCCtx(cctx)

    def decompress(self, comp: bytes, expected_len: int) -> bytes:
        dst = ctypes.create_string_buffer(max(1, expected_len))
        rc = self.lib.ZSTD_decompress(dst, expected_len, comp, len(comp))
        assert not self.lib.ZSTD_isError(rc), "Reference libzstd decompress failed"
        assert rc == expected_len
        return dst.raw[:expected_len]


class CodecGpuHarness:
    """Thin ctypes wrapper for libtqex_rocm_fast.so codec C API + linked GPU runtime."""

    MEMCPY_H2D = 1
    MEMCPY_D2H = 2

    def __init__(self, lib_path: Path) -> None:
        if not lib_path.is_file():
            pytest.skip(f"libtqex_rocm_fast.so not built at {lib_path}")
        self.fast = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_LOCAL)
        self.fast.tqex_gpu_codec_probe_v1.argtypes = []
        self.fast.tqex_gpu_codec_probe_v1.restype = ctypes.c_uint32

        self.fast.tqex_gpu_decompress_batch_v1.argtypes = [
            ctypes.POINTER(TqexGpuCodecPageDesc),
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
        self.fast.tqex_gpu_decompress_batch_v1.restype = ctypes.c_int32

        self.fast.tqex_gpu_compress_batch_v1.argtypes = [
            ctypes.POINTER(TqexGpuCodecCompressPageDesc),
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
        self.fast.tqex_gpu_compress_batch_v1.restype = ctypes.c_int32

        self.rt, self.prefix = self._load_linked_runtime(lib_path)
        self.malloc = getattr(self.rt, f"{self.prefix}Malloc")
        self.malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.malloc.restype = ctypes.c_int

        self.free = getattr(self.rt, f"{self.prefix}Free")
        self.free.argtypes = [ctypes.c_void_p]
        self.free.restype = ctypes.c_int

        self.memcpy = getattr(self.rt, f"{self.prefix}Memcpy")
        self.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.memcpy.restype = ctypes.c_int

        self.device_sync = getattr(self.rt, f"{self.prefix}DeviceSynchronize")
        self.device_sync.argtypes = []
        self.device_sync.restype = ctypes.c_int

    @staticmethod
    def _load_linked_runtime(lib_path: Path) -> tuple[ctypes.CDLL, str]:
        ldd_out = subprocess.check_output(["ldd", str(lib_path)], text=True)
        for needle, prefix in (("libcudart.so", "cuda"), ("libamdhip64.so", "hip")):
            for line in ldd_out.splitlines():
                if needle in line and "=>" in line:
                    rhs = line.split("=>", 1)[1].strip().split()[0]
                    if Path(rhs).is_file():
                        return ctypes.CDLL(rhs, mode=ctypes.RTLD_LOCAL), prefix
        pytest.skip("Neither libcudart.so nor libamdhip64.so found via ldd")

    def alloc_device(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        rc = self.malloc(ctypes.byref(ptr), max(1, nbytes))
        assert rc == 0, f"{self.prefix}Malloc({nbytes}) failed: {rc}"
        return ptr

    def free_device(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self.free(ptr)

    def h2d(self, d_ptr: ctypes.c_void_p, data: bytes) -> None:
        if not data:
            return
        buf = ctypes.create_string_buffer(data, len(data))
        rc = self.memcpy(d_ptr, buf, len(data), self.MEMCPY_H2D)
        assert rc == 0, f"{self.prefix}Memcpy H2D failed: {rc}"

    def d2h(self, d_ptr: ctypes.c_void_p, nbytes: int) -> bytes:
        if nbytes == 0:
            return b""
        buf = ctypes.create_string_buffer(nbytes)
        rc = self.memcpy(buf, d_ptr, nbytes, self.MEMCPY_D2H)
        assert rc == 0, f"{self.prefix}Memcpy D2H failed: {rc}"
        return buf.raw[:nbytes]

    def decompress_batch(
        self,
        items: Sequence[tuple[bytes, int, int]],
        *,
        io_flags: int = TQEX_CODEC_FLAG_HOST_IO,
        sentinel_pad: int = 32,
    ) -> tuple[int, list[bytes], list[int], list[int], bool]:
        """Decompress list of (compressed_bytes, expected_len, codec).
        Returns (overall_rc, outputs, actual_bytes_list, page_status_list, sentinels_intact).
        """
        n = len(items)
        descs = (TqexGpuCodecPageDesc * n)()
        src_chunks = bytearray()
        dst_total = 0
        dst_slices: list[tuple[int, int]] = []
        sentinel = 0xA5

        for i, (comp, exp_len, codec) in enumerate(items):
            src_off = len(src_chunks)
            src_chunks.extend(comp)
            if sentinel_pad > 0:
                dst_total += sentinel_pad
            dst_off = dst_total
            dst_total += exp_len
            dst_slices.append((dst_off, exp_len))

            descs[i].src_offset = src_off
            descs[i].dst_offset = dst_off
            descs[i].compressed_bytes = len(comp)
            descs[i].expected_uncompressed_bytes = exp_len
            descs[i].codec = codec
            descs[i].flags = 0

        if sentinel_pad > 0:
            dst_total += sentinel_pad

        src_bytes = bytes(src_chunks)
        h_src = ctypes.create_string_buffer(src_bytes, max(1, len(src_bytes)))
        h_dst = ctypes.create_string_buffer(bytes([sentinel]) * max(1, dst_total), max(1, dst_total))

        src_dev = (io_flags & TQEX_CODEC_FLAG_SRC_DEVICE) != 0
        dst_dev = (io_flags & TQEX_CODEC_FLAG_DST_DEVICE) != 0
        d_src = None
        d_dst = None

        try:
            if src_dev:
                d_src = self.alloc_device(len(src_bytes))
                self.h2d(d_src, src_bytes)
                src_ptr = d_src
            else:
                src_ptr = ctypes.cast(h_src, ctypes.c_void_p) if len(src_bytes) > 0 else None

            if dst_dev:
                d_dst = self.alloc_device(dst_total)
                self.h2d(d_dst, bytes([sentinel]) * dst_total)
                dst_ptr = d_dst
            else:
                dst_ptr = ctypes.cast(h_dst, ctypes.c_void_p) if dst_total > 0 else None

            out_actual = (ctypes.c_uint32 * n)()
            out_status = (ctypes.c_int32 * n)()

            rc = self.fast.tqex_gpu_decompress_batch_v1(
                descs,
                n,
                src_ptr,
                len(src_bytes),
                dst_ptr,
                dst_total,
                io_flags,
                None,
                out_actual,
                out_status,
            )

            raw_dst = self.d2h(d_dst, dst_total) if dst_dev else h_dst.raw[:dst_total]
            outputs = [raw_dst[off : off + ln] for off, ln in dst_slices]

            # Verify every sentinel gap byte outside [off, off + ln) is untouched.
            sentinels_ok = True
            if sentinel_pad > 0 and dst_total > 0:
                cursor = 0
                for off, ln in dst_slices:
                    if raw_dst[cursor:off] != bytes([sentinel]) * (off - cursor):
                        sentinels_ok = False
                    cursor = off + ln
                if raw_dst[cursor:dst_total] != bytes([sentinel]) * (dst_total - cursor):
                    sentinels_ok = False

            return (
                int(rc),
                outputs,
                [int(out_actual[i]) for i in range(n)],
                [int(out_status[i]) for i in range(n)],
                sentinels_ok,
            )
        finally:
            if d_src is not None:
                self.free_device(d_src)
            if d_dst is not None:
                self.free_device(d_dst)


@pytest.fixture(scope="module")
def zstd_ref() -> LibZstdRef:
    return LibZstdRef()


@pytest.fixture(scope="module")
def gpu_codec() -> CodecGpuHarness:
    h = CodecGpuHarness(FAST_GPU_LIB)
    caps = h.fast.tqex_gpu_codec_probe_v1()
    if caps == 0:
        pytest.skip("No active GPU device available")
    return h


def _make_skippable_frame(payload: bytes, magic_low: int = 0) -> bytes:
    assert 0 <= magic_low <= 15
    return struct.pack("<II", 0x184D2A50 + magic_low, len(payload)) + payload


def _make_raw_block_frame(data: bytes, *, with_checksum: bool = False) -> bytes:
    """Hand-crafted RFC 8878 single-frame containing a Raw_Block (Block_Type=0)."""
    assert len(data) <= 131072
    # FHD: fcs_flag=2 (4-byte FCS), single_seg=1, checksum optional
    fhd = (2 << 6) | (1 << 5) | ((1 << 2) if with_checksum else 0)
    bh = (len(data) << 3) | (0 << 1) | 1  # last_block=1, type=0 (Raw)
    out = bytearray(struct.pack("<IBI", 0xFD2FB528, fhd, len(data)))
    out.extend(bytes([bh & 0xFF, (bh >> 8) & 0xFF, (bh >> 16) & 0xFF]))
    out.extend(data)
    if with_checksum:
        out.extend(b"\x11\x22\x33\x44")
    return bytes(out)


def _make_rle_block_frame(byte_val: int, count: int) -> bytes:
    """Hand-crafted RFC 8878 single-frame containing an RLE_Block (Block_Type=1)."""
    assert 1 <= count <= 131072
    fhd = (2 << 6) | (1 << 5)
    bh = (count << 3) | (1 << 1) | 1  # last_block=1, type=1 (RLE)
    out = bytearray(struct.pack("<IBI", 0xFD2FB528, fhd, count))
    out.extend(bytes([bh & 0xFF, (bh >> 8) & 0xFF, (bh >> 16) & 0xFF]))
    out.append(byte_val & 0xFF)
    return bytes(out)


def _make_rle_literals_noseq_frame(byte_val: int, count: int) -> bytes:
    """Hand-crafted RFC 8878 Compressed_Block with RLE_Literals_Block + num_seq=0."""
    assert 32 <= count <= 4095
    # Literals header: lit_type=1 (RLE), size_fmt=1 (12-bit regen, 2-byte header)
    lh0 = 1 | (1 << 2) | ((count & 0x0F) << 4)
    lh1 = (count >> 4) & 0xFF
    blk = bytes([lh0, lh1, byte_val & 0xFF, 0x00])  # num_seq = 0
    fhd = (2 << 6) | (1 << 5)
    bh = (len(blk) << 3) | (2 << 1) | 1  # last_block=1, type=2 (Compressed)
    out = bytearray(struct.pack("<IBI", 0xFD2FB528, fhd, count))
    out.extend(bytes([bh & 0xFF, (bh >> 8) & 0xFF, (bh >> 16) & 0xFF]))
    out.extend(blk)
    return bytes(out)


def _make_structured_payload(kind: str, size: int, rng: random.Random) -> bytes:
    if size == 0:
        return b""
    if kind == "zeros":
        return b"\x00" * size
    if kind == "single_char":
        return b"a" * size
    if kind == "periodic3":
        return (b"abc" * ((size // 3) + 1))[:size]
    if kind == "periodic7":
        return (b"0123456" * ((size // 7) + 1))[:size]
    if kind == "periodic65":
        pat = bytes((i * 13 + 7) & 0xFF for i in range(65))
        return (pat * ((size // 65) + 1))[:size]
    if kind == "random":
        return rng.randbytes(size)
    if kind == "urls":
        hosts = [
            b"https://docs.example.org/v2/api/query?tenant=",
            b"https://cdn.static-assets.net/img/2026/12/item_",
            b"https://search.internal.local/records/detail?id=",
            b"https://metrics.cloud.io/clusters/node-42/shard=",
        ]
        out = bytearray()
        idx = 0
        while len(out) < size:
            h = hosts[idx % len(hosts)]
            out.extend(h)
            out.extend(f"{idx % 997}&p={(idx * 37) % 10000}&ok=1\n".encode("ascii"))
            idx += 1
        return bytes(out[:size])
    if kind == "utf8":
        phrases = [
            "TenzzaDB GPU decompression RFC 8878 — café naïve résumé 東京 データベース 压缩测试 🚀\n",
            "Row-group columnar storage with Zstandard Huffman + FSE sequences: αβγδ ∑∏∫\n",
            "Repeat-offset pattern ABCDEFGH ABCDEFGH WXYZ1234 WXYZ1234 00000000 11111111\n",
        ]
        out = bytearray()
        i = 0
        while len(out) < size:
            out.extend(phrases[i % len(phrases)].encode("utf-8"))
            i += 1
        return bytes(out[:size])
    if kind == "structs":
        out = bytearray()
        i = 0
        while len(out) < size:
            out.extend(struct.pack("<QIdhBB", 1_700_000_000 + (i // 4), i % 257, math.sin(i * 0.01), i % 13, i & 7, 1))
            i += 1
        return bytes(out[:size])
    if kind == "mixed_blocks":
        # Forces mixed Raw, RLE, Compressed, Treeless, and Repeat-FSE blocks in a single frame.
        out = bytearray()
        parts = [
            _make_structured_payload("urls", 40_000, rng),
            b"Z" * 35_000,
            rng.randbytes(30_000),
            _make_structured_payload("urls", 70_000, rng),
            _make_structured_payload("periodic3", 45_000, rng),
            _make_structured_payload("utf8", 60_000, rng),
        ]
        for part in parts:
            out.extend(part)
        while len(out) < size:
            out.extend(parts[len(out) % len(parts)])
        return bytes(out[:size])
    raise ValueError(kind)


def test_probe_reports_zstd_capability(gpu_codec: CodecGpuHarness) -> None:
    caps = gpu_codec.fast.tqex_gpu_codec_probe_v1()
    assert (caps & TQEX_CODEC_CAP_ZSTD) != 0, f"Expected TQEX_CODEC_CAP_ZSTD in caps=0x{caps:x}"


def test_rfc8878_handcrafted_and_skippable_frames(
    gpu_codec: CodecGpuHarness, zstd_ref: LibZstdRef
) -> None:
    rng = random.Random(101)
    cases: list[tuple[bytes, bytes]] = []

    # Hand-crafted Raw block (with and without checksum), RLE block, RLE literals + 0 seq.
    raw_pay = rng.randbytes(4096)
    cases.append((_make_raw_block_frame(raw_pay, with_checksum=False), raw_pay))
    cases.append((_make_raw_block_frame(raw_pay, with_checksum=True), raw_pay))
    cases.append((_make_rle_block_frame(0x5A, 70_000), b"\x5a" * 70_000))
    cases.append((_make_rle_literals_noseq_frame(0x33, 2000), b"\x33" * 2000))

    # Verify our non-checksum handcrafted frames against reference libzstd too.
    assert zstd_ref.decompress(cases[0][0], len(cases[0][1])) == cases[0][1]
    assert zstd_ref.decompress(cases[2][0], len(cases[2][1])) == cases[2][1]
    assert zstd_ref.decompress(cases[3][0], len(cases[3][1])) == cases[3][1]

    # Leading & trailing skippable frames + concatenated multi-frame stream.
    p1 = _make_structured_payload("urls", 12_345, rng)
    p2 = _make_structured_payload("utf8", 23_456, rng)
    c1 = zstd_ref.compress(p1, level=3, checksum=True)
    c2 = zstd_ref.compress(p2, level=6, checksum=False, streaming=True, window_log=17)
    with_skips = (
        _make_skippable_frame(b"skip-head-0", 0)
        + _make_skippable_frame(b"", 15)
        + c1
        + _make_skippable_frame(b"skip-mid", 7)
        + c2
        + _make_skippable_frame(b"skip-tail", 3)
    )
    assert zstd_ref.decompress(with_skips, len(p1) + len(p2)) == p1 + p2
    cases.append((with_skips, p1 + p2))

    # Empty frame (0 bytes uncompressed) with and without checksum & skippable frame.
    c_empty = zstd_ref.compress(b"", level=3, checksum=False)
    c_empty_chk = zstd_ref.compress(b"", level=3, checksum=True)
    cases.append((c_empty, b""))
    cases.append((_make_skippable_frame(b"hdr", 2) + c_empty_chk, b""))

    batch = [(comp, len(raw), TQEX_CODEC_ZSTD) for comp, raw in cases]
    rc, outs, actuals, statuses, sentinels_ok = gpu_codec.decompress_batch(batch)
    assert rc == TQEX_CODEC_OK, f"rc={rc}, statuses={statuses}"
    assert sentinels_ok
    for i, (_, expected) in enumerate(cases):
        assert statuses[i] == TQEX_CODEC_OK
        assert actuals[i] == len(expected)
        assert outs[i] == expected


@pytest.mark.parametrize("level", [1, 3, 6, 9])
def test_zstd_levels_sizes_and_patterns_byte_exact(
    gpu_codec: CodecGpuHarness, zstd_ref: LibZstdRef, level: int
) -> None:
    rng = random.Random(2026 + level)
    sizes = [0, 1, 2, 3, 5, 6, 17, 63, 64, 65, 255, 256, 1024, 4096, 65536, 131072, 131073, 262144, 524288]
    kinds = ["single_char", "periodic3", "periodic7", "periodic65", "urls", "utf8", "structs", "random", "mixed_blocks"]

    cases: list[tuple[bytes, bytes]] = []
    for sz in sizes:
        kind = kinds[sz % len(kinds)]
        raw = _make_structured_payload(kind, sz, rng)
        comp = zstd_ref.compress(raw, level=level, checksum=(sz % 2 == 1))
        cases.append((comp, raw))

    # Explicit high-coverage patterns at 64 KiB and 256 KiB (multi-block Treeless & Repeat FSE).
    for kind in ("single_char", "periodic3", "periodic65", "urls", "utf8", "structs", "random", "mixed_blocks"):
        raw = _make_structured_payload(kind, 100_000 if kind == "single_char" else 196_608, rng)
        comp = zstd_ref.compress(raw, level=level, window_log=19, streaming=True, content_size=False)
        cases.append((comp, raw))

    batch = [(comp, len(raw), TQEX_CODEC_ZSTD) for comp, raw in cases]
    rc, outs, actuals, statuses, sentinels_ok = gpu_codec.decompress_batch(batch)
    assert rc == TQEX_CODEC_OK, f"level={level} failed: rc={rc}, statuses={statuses}"
    assert sentinels_ok
    for i, (_, expected) in enumerate(cases):
        assert statuses[i] == TQEX_CODEC_OK, f"case {i} status={statuses[i]}"
        assert actuals[i] == len(expected)
        assert outs[i] == expected, f"Mismatch on level={level}, case={i}, len={len(expected)}"


@pytest.mark.parametrize("window_log", [10, 14, 17, 19, 20])
def test_zstd_window_logs_and_streaming_headers(
    gpu_codec: CodecGpuHarness, zstd_ref: LibZstdRef, window_log: int
) -> None:
    rng = random.Random(7700 + window_log)
    raw = _make_structured_payload("mixed_blocks", 512 * 1024, rng)
    c_stream_nofcs = zstd_ref.compress(
        raw, level=6, window_log=window_log, checksum=True, content_size=False, streaming=True
    )
    c_single_fcs = zstd_ref.compress(
        raw, level=6, window_log=window_log, checksum=False, content_size=True, streaming=False
    )
    batch = [
        (c_stream_nofcs, len(raw), TQEX_CODEC_ZSTD),
        (c_single_fcs, len(raw), TQEX_CODEC_ZSTD),
    ]
    rc, outs, actuals, statuses, sentinels_ok = gpu_codec.decompress_batch(batch)
    assert rc == TQEX_CODEC_OK, f"windowLog={window_log} failed: rc={rc}, statuses={statuses}"
    assert sentinels_ok
    assert actuals == [len(raw), len(raw)]
    assert outs[0] == raw
    assert outs[1] == raw


@pytest.mark.parametrize(
    "io_flags",
    [
        TQEX_CODEC_FLAG_HOST_IO,
        TQEX_CODEC_FLAG_SRC_DEVICE,
        TQEX_CODEC_FLAG_DST_DEVICE,
        TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
    ],
)
def test_zstd_all_io_flag_combinations_and_mixed_codecs(
    gpu_codec: CodecGpuHarness, zstd_ref: LibZstdRef, io_flags: int
) -> None:
    rng = random.Random(9001 + io_flags)
    p_none = _make_structured_payload("random", 8192, rng)
    p_zstd1 = _make_structured_payload("urls", 65536, rng)
    p_zstd2 = _make_structured_payload("periodic3", 30000, rng)
    p_zstd3 = _make_structured_payload("utf8", 150_000, rng)

    # Also compress one page with GPU LZ4_RAW to test mixed ZSTD + LZ4_RAW + NONE in one batch!
    p_lz4_raw = _make_structured_payload("structs", 32768, rng)
    cdesc = TqexGpuCodecCompressPageDesc(0, 0, len(p_lz4_raw), len(p_lz4_raw) + 256, TQEX_CODEC_LZ4_RAW, 0)
    h_in = ctypes.create_string_buffer(p_lz4_raw, len(p_lz4_raw))
    h_out = ctypes.create_string_buffer(len(p_lz4_raw) + 256)
    c_len = ctypes.c_uint32(0)
    c_st = ctypes.c_int32(0)
    crc = gpu_codec.fast.tqex_gpu_compress_batch_v1(
        ctypes.byref(cdesc), 1, h_in, len(p_lz4_raw), h_out, len(h_out), TQEX_CODEC_FLAG_HOST_IO,
        None, ctypes.byref(c_len), ctypes.byref(c_st)
    )
    assert crc == TQEX_CODEC_OK and c_st.value == TQEX_CODEC_OK
    comp_lz4 = h_out.raw[: c_len.value]

    batch = [
        (p_none, len(p_none), TQEX_CODEC_NONE),
        (zstd_ref.compress(p_zstd1, level=3), len(p_zstd1), TQEX_CODEC_ZSTD),
        (comp_lz4, len(p_lz4_raw), TQEX_CODEC_LZ4_RAW),
        (zstd_ref.compress(p_zstd2, level=6, checksum=True), len(p_zstd2), TQEX_CODEC_ZSTD),
        (zstd_ref.compress(p_zstd3, level=9, streaming=True, window_log=17), len(p_zstd3), TQEX_CODEC_ZSTD),
    ]
    expected = [p_none, p_zstd1, p_lz4_raw, p_zstd2, p_zstd3]

    rc, outs, actuals, statuses, sentinels_ok = gpu_codec.decompress_batch(batch, io_flags=io_flags)
    assert rc == TQEX_CODEC_OK, f"io_flags={io_flags} failed: rc={rc}, statuses={statuses}"
    assert sentinels_ok
    for i, exp in enumerate(expected):
        assert statuses[i] == TQEX_CODEC_OK
        assert actuals[i] == len(exp)
        assert outs[i] == exp


def test_zstd_randomized_fuzz_128_pages(
    gpu_codec: CodecGpuHarness, zstd_ref: LibZstdRef
) -> None:
    rng = random.Random(20261214)
    kinds = ["zeros", "single_char", "periodic3", "periodic7", "periodic65", "urls", "utf8", "structs", "random", "mixed_blocks"]
    cases: list[tuple[bytes, bytes]] = []

    for i in range(128):
        kind = kinds[rng.randrange(len(kinds))]
        if i < 24:
            sz = rng.randint(0, 512)
        elif i < 96:
            sz = rng.randint(513, 65536)
        else:
            sz = rng.randint(65537, 220_000)
        raw = _make_structured_payload(kind, sz, rng)
        level = rng.choice([1, 2, 3, 5, 6, 9, 12])
        wlog = rng.choice([0, 12, 15, 17, 19, 20])
        streaming = rng.choice([False, True])
        checksum = rng.choice([False, True])
        csize = rng.choice([False, True])
        comp = zstd_ref.compress(
            raw,
            level=level,
            window_log=wlog,
            checksum=checksum,
            content_size=csize,
            streaming=streaming,
        )
        cases.append((comp, raw))

    batch = [(comp, len(raw), TQEX_CODEC_ZSTD) for comp, raw in cases]
    rc, outs, actuals, statuses, sentinels_ok = gpu_codec.decompress_batch(batch)
    assert rc == TQEX_CODEC_OK, f"Fuzz batch failed: rc={rc}, bad={[(i, s) for i, s in enumerate(statuses) if s != 0]}"
    assert sentinels_ok
    for i, (_, exp) in enumerate(cases):
        assert actuals[i] == len(exp)
        assert outs[i] == exp, f"Fuzz mismatch on page {i} (len={len(exp)})"


def test_zstd_fail_closed_corrupt_truncated_overflow_and_dict(
    gpu_codec: CodecGpuHarness, zstd_ref: LibZstdRef
) -> None:
    rng = random.Random(4242)
    raw = _make_structured_payload("urls", 16384, rng)
    valid = zstd_ref.compress(raw, level=3, checksum=True)
    valid_nofcs = zstd_ref.compress(raw, level=3, content_size=False, streaming=True, window_log=17)

    # 1. Empty compressed input -> CORRUPT_INPUT
    rc, _, _, sts, ok = gpu_codec.decompress_batch([(b"", 0, TQEX_CODEC_ZSTD)])
    assert rc == TQEX_CODEC_ERR_CORRUPT_INPUT and sts == [TQEX_CODEC_ERR_CORRUPT_INPUT] and ok

    # 2. Bad magic -> CORRUPT_INPUT
    bad_magic = b"\x00\x01\x02\x03" + valid[4:]
    rc, _, _, sts, ok = gpu_codec.decompress_batch([(bad_magic, len(raw), TQEX_CODEC_ZSTD)])
    assert rc == TQEX_CODEC_ERR_CORRUPT_INPUT and ok

    # 3. Non-zero Dictionary_ID -> UNSUPPORTED
    dict_frame = struct.pack("<IBBI", 0xFD2FB528, (1 << 5) | 1, 0x77, 0) + b"\x01\x00\x00"
    rc, _, _, sts, ok = gpu_codec.decompress_batch([(dict_frame, 0, TQEX_CODEC_ZSTD)])
    assert rc == TQEX_CODEC_ERR_UNSUPPORTED and sts == [TQEX_CODEC_ERR_UNSUPPORTED] and ok

    # 4. Reserved bit set in Frame_Header_Descriptor -> CORRUPT_INPUT
    bad_fhd = bytearray(valid)
    bad_fhd[4] |= (1 << 3)
    rc, _, _, sts, ok = gpu_codec.decompress_batch([(bytes(bad_fhd), len(raw), TQEX_CODEC_ZSTD)])
    assert rc == TQEX_CODEC_ERR_CORRUPT_INPUT and ok

    # 5. Reserved Block_Type = 3 -> CORRUPT_INPUT
    res_blk = struct.pack("<IBI", 0xFD2FB528, (2 << 6) | (1 << 5), 16) + bytes([(3 << 1) | 1, 0, 0])
    rc, _, _, sts, ok = gpu_codec.decompress_batch([(res_blk, 16, TQEX_CODEC_ZSTD)])
    assert rc == TQEX_CODEC_ERR_CORRUPT_INPUT and ok

    # 6. Output overflow (expected_uncompressed_bytes smaller than actual, both with & without FCS)
    rc, _, _, sts, ok = gpu_codec.decompress_batch([
        (valid, len(raw) - 1, TQEX_CODEC_ZSTD),
        (valid_nofcs, len(raw) - 64, TQEX_CODEC_ZSTD),
    ])
    assert rc == TQEX_CODEC_ERR_OUTPUT_OVERFLOW
    assert sts == [TQEX_CODEC_ERR_OUTPUT_OVERFLOW, TQEX_CODEC_ERR_OUTPUT_OVERFLOW]
    assert ok, "Sentinel bytes overwritten on OUTPUT_OVERFLOW!"

    # 7. Underflow (expected_uncompressed_bytes larger than actual) -> CORRUPT_INPUT
    rc, _, _, sts, ok = gpu_codec.decompress_batch([
        (valid, len(raw) + 1, TQEX_CODEC_ZSTD),
        (valid_nofcs, len(raw) + 16, TQEX_CODEC_ZSTD),
    ])
    assert rc == TQEX_CODEC_ERR_CORRUPT_INPUT
    assert sts == [TQEX_CODEC_ERR_CORRUPT_INPUT, TQEX_CODEC_ERR_CORRUPT_INPUT]
    assert ok

    # 8. Truncated prefixes at multiple offsets -> never OOB, always CORRUPT_INPUT
    trunc_batch = []
    for cut in (1, 3, 4, 5, 6, 8, 12, len(valid) // 2, len(valid) - 5, len(valid) - 1):
        if 0 < cut < len(valid):
            trunc_batch.append((valid[:cut], len(raw), TQEX_CODEC_ZSTD))
    rc, _, _, sts, ok = gpu_codec.decompress_batch(trunc_batch)
    assert rc == TQEX_CODEC_ERR_CORRUPT_INPUT
    assert all(s == TQEX_CODEC_ERR_CORRUPT_INPUT for s in sts)
    assert ok

    # 9. Partial-error batch: valid page + corrupt page + valid page -> valid pages decoded, sentinels intact
    rc, outs, actuals, sts, ok = gpu_codec.decompress_batch([
        (valid, len(raw), TQEX_CODEC_ZSTD),
        (valid[:-2], len(raw), TQEX_CODEC_ZSTD),
        (valid_nofcs, len(raw), TQEX_CODEC_ZSTD),
    ])
    assert rc == TQEX_CODEC_ERR_CORRUPT_INPUT
    assert sts == [TQEX_CODEC_OK, TQEX_CODEC_ERR_CORRUPT_INPUT, TQEX_CODEC_OK]
    assert actuals == [len(raw), 0, len(raw)]
    assert outs[0] == raw and outs[2] == raw
    assert ok


def test_zstd_500_page_batched_throughput(
    gpu_codec: CodecGpuHarness, zstd_ref: LibZstdRef
) -> None:
    rng = random.Random(500)
    num_pages = 500
    page_bytes = 65536  # 64 KiB TZDB micro-block size (32 MiB total uncompressed)

    # Create diverse realistic pages (URLs, UTF-8 text, structs, periodic strings).
    templates = [
        _make_structured_payload("urls", page_bytes, rng),
        _make_structured_payload("utf8", page_bytes, rng),
        _make_structured_payload("structs", page_bytes, rng),
        _make_structured_payload("periodic7", page_bytes, rng),
    ]
    comp_templates = [zstd_ref.compress(t, level=3) for t in templates]

    descs = (TqexGpuCodecPageDesc * num_pages)()
    src_buf = bytearray()
    dst_total = num_pages * page_bytes
    for i in range(num_pages):
        ct = comp_templates[i % len(comp_templates)]
        descs[i].src_offset = len(src_buf)
        descs[i].dst_offset = i * page_bytes
        descs[i].compressed_bytes = len(ct)
        descs[i].expected_uncompressed_bytes = page_bytes
        descs[i].codec = TQEX_CODEC_ZSTD
        descs[i].flags = 0
        src_buf.extend(ct)

    src_bytes = bytes(src_buf)
    d_src = gpu_codec.alloc_device(len(src_bytes))
    d_dst = gpu_codec.alloc_device(dst_total)
    try:
        gpu_codec.h2d(d_src, src_bytes)
        flags = TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE

        # Warmup call (populates ZstdScratchPool & GPU code objects).
        rc = gpu_codec.fast.tqex_gpu_decompress_batch_v1(
            descs, num_pages, d_src, len(src_bytes), d_dst, dst_total, flags, None, None, None
        )
        assert rc == TQEX_CODEC_OK

        # Verify byte-exact output on ALL 500 pages!
        decoded_all = gpu_codec.d2h(d_dst, dst_total)
        for i in range(num_pages):
            exp = templates[i % len(templates)]
            got = decoded_all[i * page_bytes : (i + 1) * page_bytes]
            assert got == exp, f"500-page benchmark mismatch at page {i}"

        # Timed steady-state GPU VRAM->VRAM decompression loop.
        iters = 20
        gpu_codec.device_sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            rc = gpu_codec.fast.tqex_gpu_decompress_batch_v1(
                descs, num_pages, d_src, len(src_bytes), d_dst, dst_total, flags, None, None, None
            )
            assert rc == TQEX_CODEC_OK
        gpu_codec.device_sync()
        dt = time.perf_counter() - t0
        total_gb = (dst_total * iters) / 1e9
        gb_s = total_gb / dt
        print(
            f"\n[GPU-Zstd Benchmark] 500 x 64 KiB ({dst_total / (1 << 20):.1f} MiB/batch, "
            f"ratio={dst_total / len(src_bytes):.2f}x): {gb_s:.2f} GB/s ({dt * 1000 / iters:.2f} ms/batch)"
        )
        assert gb_s > 0.5, f"Unexpectedly slow GPU Zstd decompression: {gb_s:.2f} GB/s"
    finally:
        gpu_codec.free_device(d_src)
        gpu_codec.free_device(d_dst)
