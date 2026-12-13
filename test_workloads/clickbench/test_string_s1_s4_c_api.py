# SPDX-License-Identifier: Apache-2.0
"""Zero-LibTorch ctypes tests for String Engine Layers S1 (compressed) & S4 (lex dict LUT)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable

import duckdb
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

# DType enum from native/include/tqex_tcr_primitives_c_api.h
TQEX_TCR_I32 = 2
TQEX_TCR_I64 = 3
TQEX_TCR_U8 = 4
TQEX_TCR_U32 = 6
TQEX_TCR_U64 = 7
TQEX_TCR_BOOL = 10
TQEX_TCR_VARCHAR = 11

# Storage kinds
TQEX_TCR_STORAGE_FLAT = 0
TQEX_TCR_STORAGE_FIXED_COMP_REF = 1
TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF = 2

# Native compressed VARCHAR segment encodings & validity kinds
TQEX_VNATIVE_SEG_LOCAL_DICT = 0
TQEX_VNATIVE_SEG_FSST = 1
TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK = 2
TQEX_VNATIVE_SEG_FALLBACK_FLAT = 3

TQEX_VALID_ALL_VALID = 0
TQEX_VALID_ALL_NULL = 1
TQEX_VALID_BITMASK = 2

# String engine op kinds
TQEX_STR_OP_EQ = 0
TQEX_STR_OP_NEQ = 1
TQEX_STR_OP_LT = 2
TQEX_STR_OP_LE = 3
TQEX_STR_OP_GT = 4
TQEX_STR_OP_GE = 5
TQEX_STR_OP_CONTAINS = 6
TQEX_STR_OP_PREFIX = 7
TQEX_STR_OP_SUFFIX = 8
TQEX_STR_OP_LIKE_MULTI_PERCENT = 9
TQEX_STR_OP_STRLEN_BYTES = 10
TQEX_STR_OP_LENGTH_UTF8 = 11
TQEX_STR_OP_SUBSTRING_UTF8 = 12
TQEX_STR_OP_HOST_EXTRACT = 13
TQEX_STR_OP_RADIX257_KEY = 14
TQEX_STR_OP_HASH64 = 16

TQEX_STRING_LIKE_MAX_SEGMENTS = 16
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


class TqexLikePatternDesc(ctypes.Structure):
    _fields_ = [
        ("pattern_bytes", ctypes.c_void_p),
        ("total_pattern_bytes", ctypes.c_uint32),
        ("num_segments", ctypes.c_uint32),
        ("seg_offsets", ctypes.c_uint32 * TQEX_STRING_LIKE_MAX_SEGMENTS),
        ("seg_lengths", ctypes.c_uint32 * TQEX_STRING_LIKE_MAX_SEGMENTS),
        ("wildcard_mask", ctypes.c_void_p),
        ("anchored_start", ctypes.c_uint8),
        ("anchored_end", ctypes.c_uint8),
        ("negated", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 4),
    ]


class TqexStringSliceDesc(ctypes.Structure):
    _fields_ = [
        ("start_pos", ctypes.c_int64),
        ("slice_len", ctypes.c_int64),
        ("is_utf8", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
    ]


class TqexDelimitedCaptureSpec(ctypes.Structure):
    _fields_ = [
        ("num_prefixes", ctypes.c_uint8),
        ("prefix_lens", ctypes.c_uint8 * 4),
        ("prefixes", (ctypes.c_uint8 * 32) * 4),
        ("opt_prefix_len", ctypes.c_uint8),
        ("opt_prefix", ctypes.c_uint8 * 16),
        ("stop_char", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
    ]


def _make_capture_spec(prefixes: list[bytes], opt_prefix: bytes, stop_char: bytes) -> TqexDelimitedCaptureSpec:
    spec = TqexDelimitedCaptureSpec()
    spec.num_prefixes = len(prefixes)
    for i, pref in enumerate(prefixes):
        spec.prefix_lens[i] = len(pref)
        for j, b in enumerate(pref):
            spec.prefixes[i][j] = b
    spec.opt_prefix_len = len(opt_prefix)
    for j, b in enumerate(opt_prefix):
        spec.opt_prefix[j] = b
    spec.stop_char = stop_char[0]
    spec.flags = 0
    return spec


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
assert ctypes.sizeof(TqexLikePatternDesc) == 160
assert ctypes.sizeof(TqexStringSliceDesc) == 24
assert ctypes.sizeof(ColKey) == 24
assert ctypes.sizeof(TqexVarcharNativeSegInput) == 112

CLEAR_ALL_FN = ctypes.CFUNCTYPE(None)
UPLOAD_VNATIVE_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ColKey,
    ctypes.POINTER(TqexVarcharNativeSegInput),
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_int32,
)


class GpuColumnStoreAPIPrefix(ctypes.Structure):
    _fields_ = [(f"fn_{i}", ctypes.c_void_p) for i in range(32)]


def _find_loaded_gpu_runtime() -> tuple[ctypes.CDLL, str]:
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
    for cand in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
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
        sz = max(1, int(nbytes))
        ptr = ctypes.c_void_p(0)
        rc = self._malloc(ctypes.byref(ptr), sz)
        assert rc == 0, f"GPU malloc({sz}) failed rc={rc}"
        addr = int(ptr.value)
        self._ptrs.append(addr)
        if fill_byte is not None:
            rc = self._memset(ctypes.c_void_p(addr), int(fill_byte), sz)
            assert rc == 0, f"GPU memset failed rc={rc}"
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
            assert rc == 0, f"GPU H2D memcpy({nbytes}) failed rc={rc}"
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
            assert rc == 0, f"GPU D2H memcpy({nbytes}) failed rc={rc}"
        return out

    def free_all(self) -> None:
        self._sync()
        while self._ptrs:
            self._free(ctypes.c_void_p(self._ptrs.pop()))


def _pack_valid_bits(valid_bools: Iterable[bool]) -> np.ndarray:
    arr = [bool(v) for v in valid_bools]
    n = len(arr)
    num_words = (n + 63) // 64
    words = np.zeros(max(1, num_words), dtype=np.uint64)
    for i, flag in enumerate(arr):
        if flag:
            words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return words[:num_words] if num_words > 0 else np.zeros(0, dtype=np.uint64)


def _unpack_valid_bits(words: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        out[i] = bool((int(words[i >> 6]) >> (i & 63)) & 1)
    return out


def _assert_trailing_valid_bits_zero(words: np.ndarray, n: int) -> None:
    tail = n & 63
    if tail != 0 and len(words) > 0:
        assert (int(words[-1]) >> tail) == 0


def _bitpack_u32(vals: list[int], bit_width: int) -> np.ndarray:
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
    return words.view(np.uint8)


def _build_flat_varchar(gpu: GpuRuntime, strings: list[str | None], with_lengths: bool = False):
    n = len(strings)
    offsets = np.zeros(n + 1, dtype=np.uint32)
    lengths = np.zeros(n, dtype=np.uint32)
    valid = [s is not None for s in strings]
    chunks: list[bytes] = []
    cur = 0
    for i, s in enumerate(strings):
        offsets[i] = cur
        if s is not None:
            b = s.encode("utf-8")
            chunks.append(b)
            lengths[i] = len(b)
            cur += len(b)
    offsets[n] = cur
    raw = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    d_chars = gpu.upload(raw) if raw.nbytes > 0 else 0
    d_off = gpu.upload(offsets)
    d_len = gpu.upload(lengths) if with_lengths else 0
    has_nulls = any(not v for v in valid)
    d_vb = gpu.upload(_pack_valid_bits(valid)) if has_nulls else 0
    view = TqexTcrColumnView()
    view.data = d_chars or None
    view.offsets = d_off
    view.lengths = d_len or None
    view.valid_bits = d_vb or None
    view.row_count = n
    view.byte_count = int(raw.nbytes)
    view.dtype = TQEX_TCR_VARCHAR
    view.storage_kind = TQEX_TCR_STORAGE_FLAT
    view.has_nulls = 1 if has_nulls else 0
    return view


def _encode_local_dict_seg(row_start: int, strings: list[str | None]):
    """Builds a real TQEX_VNATIVE_SEG_LOCAL_DICT segment (code 0=NULL, backwards byte pool)."""
    uniq: list[bytes] = []
    code_map: dict[bytes, int] = {}
    empty_code = 0xFFFFFFFF
    codes: list[int] = []
    valid = [s is not None for s in strings]
    for s in strings:
        if s is None:
            codes.append(0)
            continue
        b = s.encode("utf-8")
        if b not in code_map:
            code = len(uniq) + 1
            code_map[b] = code
            uniq.append(b)
            if len(b) == 0:
                empty_code = code
        codes.append(code_map[b])

    num_entries = len(uniq) + 1
    idx = np.zeros(num_entries, dtype=np.uint32)
    cur = 0
    for c_idx, b in enumerate(uniq, start=1):
        cur += len(b)
        idx[c_idx] = cur
    total_bytes = cur
    pool = np.zeros(total_bytes, dtype=np.uint8)
    for c_idx, b in enumerate(uniq, start=1):
        end_off = int(idx[c_idx])
        if len(b) > 0:
            pool[total_bytes - end_off : total_bytes - end_off + len(b)] = np.frombuffer(
                b, dtype=np.uint8
            )

    max_code = max(codes) if codes else 0
    bit_width = max(1, max_code.bit_length()) if max_code > 0 else 1
    packed = _bitpack_u32(codes, bit_width)
    vwords = _pack_valid_bits(valid)

    seg = TqexVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = len(strings)
    seg.encoding = TQEX_VNATIVE_SEG_LOCAL_DICT
    seg.bit_width = bit_width
    seg.has_symtable = 0
    seg.seg_has_null = 1 if any(not v for v in valid) else 0
    seg.valid_kind = TQEX_VALID_BITMASK if seg.seg_has_null else TQEX_VALID_ALL_VALID
    seg.num_entries = num_entries
    seg.empty_code = empty_code
    seg.packed_bytes = int(packed.nbytes)
    seg.packed_ptr = int(packed.ctypes.data) if packed.nbytes > 0 else None
    seg.idx_count = num_entries
    seg.bytes_len = total_bytes
    seg.idx_ptr = int(idx.ctypes.data)
    seg.bytes_ptr = int(pool.ctypes.data) if total_bytes > 0 else None
    seg.valid_bytes = int(vwords.nbytes) if seg.seg_has_null else 0
    seg.valid_bits_ptr = int(vwords.ctypes.data) if seg.seg_has_null else None
    return seg, (packed, idx, pool, vwords)


def _encode_fsst_seg(row_start: int, strings: list[str | None], symbols: list[bytes]):
    """Builds a real TQEX_VNATIVE_SEG_FSST segment with 256-entry symbol tables + escapes."""
    assert len(symbols) <= 254
    sym_table = np.zeros(256, dtype=np.uint64)
    sym_len = np.zeros(256, dtype=np.uint8)
    sym_utf8 = np.zeros(256, dtype=np.uint8)
    sym_has_nl = np.zeros(4, dtype=np.uint64)
    for code, sb in enumerate(symbols):
        assert 1 <= len(sb) <= 8
        w = 0
        utf8_cnt = 0
        has_nl = False
        for k, byte in enumerate(sb):
            w |= byte << (8 * k)
            if (byte & 0xC0) != 0x80:
                utf8_cnt += 1
            if byte == ord("\n"):
                has_nl = True
        sym_table[code] = np.uint64(w)
        sym_len[code] = np.uint8(len(sb))
        sym_utf8[code] = np.uint8(utf8_cnt)
        if has_nl:
            sym_has_nl[code >> 6] |= np.uint64(1) << np.uint64(code & 63)

    # Greedy longest-match FSST encoder (emits escape 255 + literal byte on miss).
    sorted_syms = sorted(enumerate(symbols), key=lambda kv: -len(kv[1]))
    comp_rows: list[bytes] = []
    clens: list[int] = []
    valid = [s is not None for s in strings]
    for s in strings:
        if s is None or s == "":
            comp_rows.append(b"")
            clens.append(0)
            continue
        raw = s.encode("utf-8")
        out = bytearray()
        i = 0
        while i < len(raw):
            matched_code = None
            matched_len = 0
            for code, sb in sorted_syms:
                if raw.startswith(sb, i):
                    matched_code = code
                    matched_len = len(sb)
                    break
            if matched_code is not None:
                out.append(matched_code)
                i += matched_len
            else:
                out.append(255)
                out.append(raw[i])
                i += 1
        comp_rows.append(bytes(out))
        clens.append(len(out))

    total_cbytes = sum(clens)
    pool = np.zeros(total_cbytes, dtype=np.uint8)
    incl = 0
    for cb in comp_rows:
        incl += len(cb)
        if len(cb) > 0:
            pool[total_cbytes - incl : total_cbytes - incl + len(cb)] = np.frombuffer(
                cb, dtype=np.uint8
            )

    max_clen = max(clens) if clens else 0
    bit_width = max(1, max_clen.bit_length()) if max_clen > 0 else 0
    packed = _bitpack_u32(clens, bit_width)
    vwords = _pack_valid_bits(valid)

    seg = TqexVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = len(strings)
    seg.encoding = TQEX_VNATIVE_SEG_FSST
    seg.bit_width = bit_width
    seg.has_symtable = 1 if len(symbols) > 0 else 0
    seg.seg_has_null = 1 if any(not v for v in valid) else 0
    seg.valid_kind = TQEX_VALID_BITMASK if seg.seg_has_null else TQEX_VALID_ALL_VALID
    seg.packed_bytes = int(packed.nbytes)
    seg.packed_ptr = int(packed.ctypes.data) if packed.nbytes > 0 else None
    seg.bytes_len = total_cbytes
    seg.bytes_ptr = int(pool.ctypes.data) if total_cbytes > 0 else None
    seg.fsst_sym_table = int(sym_table.ctypes.data) if seg.has_symtable else None
    seg.fsst_sym_len = int(sym_len.ctypes.data) if seg.has_symtable else None
    seg.fsst_sym_utf8_len = int(sym_utf8.ctypes.data) if seg.has_symtable else None
    seg.fsst_sym_has_nl = int(sym_has_nl.ctypes.data) if seg.has_symtable else None
    seg.valid_bytes = int(vwords.nbytes) if seg.seg_has_null else 0
    seg.valid_bits_ptr = int(vwords.ctypes.data) if seg.seg_has_null else None
    return seg, (sym_table, sym_len, sym_utf8, sym_has_nl, packed, pool, vwords)


def _encode_uncomp_inblock_seg(row_start: int, strings: list[str | None]):
    n = len(strings)
    idx = np.zeros(n, dtype=np.uint32)
    valid = [s is not None for s in strings]
    enc_list = [b"" if s is None else s.encode("utf-8") for s in strings]
    cur = 0
    for i, b in enumerate(enc_list):
        cur += len(b)
        idx[i] = cur
    pool = np.zeros(cur, dtype=np.uint8)
    for i, b in enumerate(enc_list):
        end_off = int(idx[i])
        if len(b) > 0:
            pool[cur - end_off : cur - end_off + len(b)] = np.frombuffer(b, dtype=np.uint8)
    vwords = _pack_valid_bits(valid)

    seg = TqexVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = n
    seg.encoding = TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK
    seg.seg_has_null = 1 if any(not v for v in valid) else 0
    seg.valid_kind = TQEX_VALID_BITMASK if seg.seg_has_null else TQEX_VALID_ALL_VALID
    seg.idx_count = n
    seg.bytes_len = cur
    seg.idx_ptr = int(idx.ctypes.data) if n > 0 else None
    seg.bytes_ptr = int(pool.ctypes.data) if cur > 0 else None
    seg.valid_bytes = int(vwords.nbytes) if seg.seg_has_null else 0
    seg.valid_bits_ptr = int(vwords.ctypes.data) if seg.seg_has_null else None
    return seg, (idx, pool, vwords)


def _encode_fallback_flat_seg(row_start: int, strings: list[str | None]):
    n = len(strings)
    ends = np.zeros(n + 1, dtype=np.uint32)
    valid = [s is not None for s in strings]
    chunks: list[bytes] = []
    cur = 0
    for i, s in enumerate(strings):
        ends[i] = cur
        if s is not None:
            b = s.encode("utf-8")
            chunks.append(b)
            cur += len(b)
    ends[n] = cur
    pool = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    vwords = _pack_valid_bits(valid)

    seg = TqexVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = n
    seg.encoding = TQEX_VNATIVE_SEG_FALLBACK_FLAT
    seg.seg_has_null = 1 if any(not v for v in valid) else 0
    seg.valid_kind = TQEX_VALID_BITMASK if seg.seg_has_null else TQEX_VALID_ALL_VALID
    seg.idx_count = n + 1
    seg.bytes_len = int(pool.nbytes)
    seg.idx_ptr = int(ends.ctypes.data)
    seg.bytes_ptr = int(pool.ctypes.data) if pool.nbytes > 0 else None
    seg.valid_bytes = int(vwords.nbytes) if seg.seg_has_null else 0
    seg.valid_bits_ptr = int(vwords.ctypes.data) if seg.seg_has_null else None
    return seg, (ends, pool, vwords)


def _make_pattern(
    pat: bytes,
    *,
    segments: list[tuple[int, int]] | None = None,
    wmask: bytes | None = None,
    anchored_start: int = 0,
    anchored_end: int = 0,
    negated: int = 0,
    non_binary: int = 0,
):
    buf = np.frombuffer(pat, dtype=np.uint8).copy() if len(pat) > 0 else None
    wbuf = np.frombuffer(wmask, dtype=np.uint8).copy() if wmask is not None and len(wmask) > 0 else None
    desc = TqexLikePatternDesc()
    desc.pattern_bytes = int(buf.ctypes.data) if buf is not None else None
    desc.total_pattern_bytes = len(pat)
    if segments is not None:
        desc.num_segments = len(segments)
        for i, (off, ln) in enumerate(segments):
            desc.seg_offsets[i] = off
            desc.seg_lengths[i] = ln
    else:
        desc.num_segments = 0
    desc.wildcard_mask = int(wbuf.ctypes.data) if wbuf is not None else None
    desc.anchored_start = anchored_start
    desc.anchored_end = anchored_end
    desc.negated = negated
    desc.collation_is_non_binary = non_binary
    return desc, (buf, wbuf)


def _make_like_pattern(like_sql: str, *, negated: int = 0, non_binary: int = 0):
    """Compiles a SQL LIKE pattern ('%' and '_' single-byte wildcards) into TqexLikePatternDesc."""
    raw = like_sql.encode("utf-8")
    anchored_start = 0 if (len(raw) > 0 and raw[0] == ord("%")) else 1
    anchored_end = 0 if (len(raw) > 0 and raw[-1] == ord("%")) else 1
    segs: list[tuple[int, int]] = []
    i = 0
    while i < len(raw):
        if raw[i] == ord("%"):
            i += 1
            continue
        start = i
        while i < len(raw) and raw[i] != ord("%"):
            i += 1
        segs.append((start, i - start))
    wmask = bytes(1 if b == ord("_") else 0 for b in raw)
    return _make_pattern(
        raw,
        segments=segs,
        wmask=wmask if any(wmask) else None,
        anchored_start=anchored_start,
        anchored_end=anchored_end,
        negated=negated,
        non_binary=non_binary,
    )


def _ref_like_match(text_b: bytes, like_sql: str, negated: bool = False) -> bool:
    pat_b = like_sql.encode("utf-8")
    parts: list[bytes] = [b"^"]
    for b in pat_b:
        if b == ord("%"):
            parts.append(b".*")
        elif b == ord("_"):
            parts.append(b".")
        else:
            parts.append(re.escape(bytes([b])))
    parts.append(b"$")
    matched = re.match(b"".join(parts), text_b, flags=re.DOTALL) is not None
    return (not matched) if negated else matched


def _ref_host_extract(s: str) -> str:
    m = re.match(r"^https?://(?:www\.)?([^/]+)/[^\n]*\Z", s)
    return m.group(1) if m else s


def _download_varchar_bytes(gpu: GpuRuntime, dst: TqexTcrColumnView, d_chars: int, d_off: int, d_vb: int):
    n = int(dst.row_count)
    offs = gpu.download(d_off, n + 1, np.uint32)
    words = gpu.download(d_vb, (n + 63) // 64, np.uint64) if n > 0 else np.zeros(0, dtype=np.uint64)
    if n > 0:
        _assert_trailing_valid_bits_zero(words, n)
    valid = _unpack_valid_bits(words, n) if n > 0 else np.zeros(0, dtype=np.bool_)
    raw = gpu.download(d_chars, int(dst.byte_count), np.uint8).tobytes() if dst.byte_count > 0 else b""
    out: list[bytes | None] = []
    for i in range(n):
        out.append(None if not valid[i] else raw[int(offs[i]) : int(offs[i + 1])])
    return out


def _download_varchar_result(gpu: GpuRuntime, dst: TqexTcrColumnView, d_chars: int, d_off: int, d_vb: int):
    raw_items = _download_varchar_bytes(gpu, dst, d_chars, d_off, d_vb)
    return [None if b is None else b.decode("utf-8") for b in raw_items]


@pytest.fixture(scope="module")
def str_lib():
    if not FAST_GPU_LIB.is_file():
        pytest.skip(f"libtqex_rocm_fast.so not built at {FAST_GPU_LIB}")
    lib = ctypes.CDLL(str(FAST_GPU_LIB))

    lib.tqex_string_engine_abi_version_v1.argtypes = []
    lib.tqex_string_engine_abi_version_v1.restype = ctypes.c_uint32

    lib.tqex_string_eval_compressed_v1.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
        ctypes.POINTER(TqexLikePatternDesc),
        ctypes.POINTER(TqexStringSliceDesc),
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
    ]
    lib.tqex_string_eval_compressed_v1.restype = ctypes.c_int32

    lib.tqex_string_lex_dict_eval_v1.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
        ctypes.POINTER(TqexLikePatternDesc),
        ctypes.POINTER(TqexStringSliceDesc),
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
    ]
    lib.tqex_string_lex_dict_eval_v1.restype = ctypes.c_int32

    lib.tqex_string_eval_compressed_v2.argtypes = [
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
        ctypes.POINTER(TqexLikePatternDesc),
        ctypes.POINTER(TqexStringSliceDesc),
        ctypes.POINTER(TqexDelimitedCaptureSpec),
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
    ]
    lib.tqex_string_eval_compressed_v2.restype = ctypes.c_int32

    lib.tqex_string_lex_dict_eval_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
        ctypes.POINTER(TqexLikePatternDesc),
        ctypes.POINTER(TqexStringSliceDesc),
        ctypes.POINTER(TqexDelimitedCaptureSpec),
        ctypes.POINTER(TqexTcrColumnView),
        ctypes.c_int32,
    ]
    lib.tqex_string_lex_dict_eval_v2.restype = ctypes.c_int32

    lib.tqex_gpu_column_store_v1.argtypes = []
    lib.tqex_gpu_column_store_v1.restype = ctypes.POINTER(GpuColumnStoreAPIPrefix)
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


@pytest.fixture()
def store_api(str_lib):
    api_ptr = str_lib.tqex_gpu_column_store_v1()
    assert api_ptr
    api = api_ptr.contents
    clear_fn = CLEAR_ALL_FN(api.fn_4)
    upload_vnative_fn = UPLOAD_VNATIVE_FN(api.fn_31)
    try:
        yield upload_vnative_fn, clear_fn
    finally:
        clear_fn()


def test_abi_version_and_zero_libtorch_isolation(str_lib):
    assert str_lib.tqex_string_engine_abi_version_v1() == 1
    probe = (
        "import ctypes, sys; from pathlib import Path; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "lib.tqex_string_engine_abi_version_v1.restype = ctypes.c_uint32; "
        "assert lib.tqex_string_engine_abi_version_v1() == 1; "
        "assert 'torch' not in sys.modules; "
        "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtqex_libtorch.so' not in maps; "
        "assert 'libtorch' not in maps; "
        "assert 'libtqex_rocm_fast.so' in maps"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_non_binary_collation_fails_closed_s1_and_s4(str_lib, gpu):
    strings = ["alpha", "beta", "", None]
    flat_view = _build_flat_varchar(gpu, strings)
    d_out = gpu.alloc(16)
    d_vb = gpu.alloc(8)
    d_off = gpu.alloc(20)
    d_codes = gpu.upload(np.array([0, 1, 2, 3], dtype=np.uint32))

    dst_bool = TqexTcrColumnView(data=d_out, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
    dst_str = TqexTcrColumnView(data=d_out, offsets=d_off, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR)

    pat_bad, _keep1 = _make_pattern(b"alpha", non_binary=1)
    sl_bad = TqexStringSliceDesc(start_pos=1, slice_len=2, is_utf8=1, collation_is_non_binary=1)

    # S1 must fail closed on non-binary collation for predicates AND slices (even with empty views).
    for op in (
        TQEX_STR_OP_EQ,
        TQEX_STR_OP_LT,
        TQEX_STR_OP_CONTAINS,
        TQEX_STR_OP_LIKE_MULTI_PERCENT,
    ):
        rc = str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(flat_view), op, ctypes.byref(pat_bad), None, ctypes.byref(dst_bool), 0
        )
        assert rc == TQEX_STRING_ERR_NON_BINARY_COLLATION

    rc_sl = str_lib.tqex_string_eval_compressed_v1(
        ctypes.byref(flat_view),
        TQEX_STR_OP_SUBSTRING_UTF8,
        None,
        ctypes.byref(sl_bad),
        ctypes.byref(dst_str),
        0,
    )
    assert rc_sl == TQEX_STRING_ERR_NON_BINARY_COLLATION

    # S4 must fail closed on non-binary collation for order ops, predicate LUTs, and slice LUTs.
    dict_view = _build_flat_varchar(gpu, [None, "", "alpha", "beta"])
    for op in (TQEX_STR_OP_EQ, TQEX_STR_OP_GE, TQEX_STR_OP_CONTAINS, TQEX_STR_OP_LIKE_MULTI_PERCENT):
        rc = str_lib.tqex_string_lex_dict_eval_v1(
            ctypes.c_void_p(d_codes),
            4,
            ctypes.byref(dict_view),
            op,
            ctypes.byref(pat_bad),
            None,
            ctypes.byref(dst_bool),
            0,
        )
        assert rc == TQEX_STRING_ERR_NON_BINARY_COLLATION

    rc_s4_sl = str_lib.tqex_string_lex_dict_eval_v1(
        ctypes.c_void_p(d_codes),
        4,
        ctypes.byref(dict_view),
        TQEX_STR_OP_SUBSTRING_UTF8,
        None,
        ctypes.byref(sl_bad),
        ctypes.byref(dst_str),
        0,
    )
    assert rc_s4_sl == TQEX_STRING_ERR_NON_BINARY_COLLATION

    # Even with row_count == 0, non-binary collation must fail closed.
    rc_empty = str_lib.tqex_string_lex_dict_eval_v1(
        None, 0, ctypes.byref(dict_view), TQEX_STR_OP_EQ, ctypes.byref(pat_bad), None,
        ctypes.byref(dst_bool), 0
    )
    assert rc_empty == TQEX_STRING_ERR_NON_BINARY_COLLATION


def _sample_rich_corpus() -> list[str | None]:
    long_host = "a" * 95 + ".subdomain." + "b" * 95 + ".example.org"
    long_body = "prefix-" + ("xyz0123456789" * 7) + "-needle-end"
    return [
        None,
        "",
        "a",
        "alpha",
        "alpha_beta_gamma",
        "caf\u00e9",
        "a\u00e9\u4e2d\U0001f600z",
        "\U0001f680\U0001f525\u4e2d\u6587\u6d4b\u8bd5",
        "http://www.example.com/path/to/doc?k=1",
        "https://sub.domain.org/",
        "http://www./trailing",
        "http://www.x/y",
        "http://no-slash.example.net",
        "http://www.nlpath.com/line1\nline2",
        "http://nl\nhost.org/ok",
        "http:///empty-host",
        "ftp://files.example.org/archive.tar",
        f"https://www.{long_host}/deep/route/123",
        long_body,
        "prefix-" + ("Q" * 72) + "-mid-" + ("W" * 30) + "-suffix",
        "abbc",
        "aXc_bYd",
    ]


def _upload_mixed_native_column(upload_vnative_fn, table_hash: int, col_idx: int, rows: list[str | None]):
    """Splits rows across LocalDict, FSST, FSST(no symtable), UncompInblock, and FallbackFlat."""
    n = len(rows)
    # Deliberately choose unaligned (non-multiple-of-64) segment boundaries to stress bitmask packing.
    c1 = min(n, 71)
    c2 = min(n, c1 + 79)
    c3 = min(n, c2 + 11)  # empty/NULL-only FSST without symtable
    c4 = min(n, c3 + 43)

    seg0_rows = rows[:c1]
    seg1_rows = rows[c1:c2]
    seg2_rows = [None if (i % 2 == 0) else "" for i in range(c3 - c2)]
    # Replace rows[c2:c3] in-place so caller's expected list matches!
    rows[c2:c3] = seg2_rows
    seg3_rows = rows[c3:c4]
    seg4_rows = rows[c4:]

    # FSST symbol table intentionally includes multi-byte UTF-8, split UTF-8 bytes, '\n', and scheme tokens.
    fsst_syms = [
        b"http://",
        b"https://",
        b"www.",
        b"example.",
        b".com/",
        b"prefix-",
        b"xyz01234",
        b"a\xc3",          # splits 'é' (0xC3 0xA9) across symbol boundary!
        b"\xa9\xe4\xb8",   # continuation + partial CJK!
        b"\xad\xf0",       # partial emoji!
        b"\x9f\x98\x80",   # remaining emoji continuation bytes!
        b"\nline2",        # contains '\n' (tests sym_has_nl bitmask!)
        b"alpha",
        b"beta",
        b"gamma",
        b"subdom",
    ]

    segs: list[TqexVarcharNativeSegInput] = []
    keep_refs = []

    s0, k0 = _encode_local_dict_seg(0, seg0_rows)
    segs.append(s0)
    keep_refs.append(k0)
    if seg1_rows:
        s1, k1 = _encode_fsst_seg(c1, seg1_rows, fsst_syms)
        segs.append(s1)
        keep_refs.append(k1)
    if seg2_rows:
        s2, k2 = _encode_fsst_seg(c2, seg2_rows, [])
        segs.append(s2)
        keep_refs.append(k2)
    if seg3_rows:
        s3, k3 = _encode_uncomp_inblock_seg(c3, seg3_rows)
        segs.append(s3)
        keep_refs.append(k3)
    if seg4_rows:
        s4, k4 = _encode_fallback_flat_seg(c4, seg4_rows)
        segs.append(s4)
        keep_refs.append(k4)

    seg_arr = (TqexVarcharNativeSegInput * len(segs))(*segs)
    key = ColKey(table_hash=table_hash, row_count=n, col_idx=col_idx, _pad=0)
    rc = upload_vnative_fn(key, seg_arr, len(segs), n, 1)
    assert rc == 0, f"upload_varchar_native_comp failed rc={rc}"

    ref_view = TqexTcrColumnView()
    ref_view.dtype = TQEX_TCR_VARCHAR
    ref_view.storage_kind = TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF
    ref_view.row_count = n
    ref_view.has_nulls = 1
    ref_view.ref_table_hash = table_hash
    ref_view.ref_table_rows = n
    ref_view.ref_col_idx = col_idx
    return ref_view, keep_refs


@pytest.mark.parametrize("storage_mode", ["flat", "native_comp"])
def test_s1_predicates_lengths_host_and_substring(str_lib, gpu, store_api, storage_mode):
    upload_vnative_fn, _clear_fn = store_api
    base = _sample_rich_corpus()
    # Replicate corpus across 260 rows so every segment type gets every tricky string.
    rows: list[str | None] = [base[i % len(base)] for i in range(260)]

    if storage_mode == "flat":
        src_view = _build_flat_varchar(gpu, rows, with_lengths=True)
        _keep_store = None
    else:
        src_view, _keep_store = _upload_mixed_native_column(upload_vnative_fn, 0xA11CE5001, 0, rows)

    n = len(rows)
    nwords = (n + 63) // 64
    d_bool = gpu.alloc(n, fill_byte=0xAA)
    d_vb = gpu.alloc(nwords * 8, fill_byte=0x55)

    # 1. Exact binary comparison ops: EQ, NEQ, LT, LE, GT, GE
    cmp_targets = [b"", b"alpha", "caf\u00e9".encode("utf-8"), b"http://www.example.com/path/to/doc?k=1"]
    for target in cmp_targets:
        pat, _kp = _make_pattern(target)
        for op, py_fn in (
            (TQEX_STR_OP_EQ, lambda a, b: a == b),
            (TQEX_STR_OP_NEQ, lambda a, b: a != b),
            (TQEX_STR_OP_LT, lambda a, b: a < b),
            (TQEX_STR_OP_LE, lambda a, b: a <= b),
            (TQEX_STR_OP_GT, lambda a, b: a > b),
            (TQEX_STR_OP_GE, lambda a, b: a >= b),
        ):
            dst = TqexTcrColumnView(data=d_bool, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
            rc = str_lib.tqex_string_eval_compressed_v1(
                ctypes.byref(src_view), op, ctypes.byref(pat), None, ctypes.byref(dst), 0
            )
            assert rc == TQEX_STRING_OK
            assert dst.row_count == n
            assert dst.has_nulls == 1
            got = gpu.download(d_bool, n, np.uint8)
            got_w = gpu.download(d_vb, nwords, np.uint64)
            _assert_trailing_valid_bits_zero(got_w, n)
            got_v = _unpack_valid_bits(got_w, n)
            for i, s in enumerate(rows):
                if s is None:
                    assert not got_v[i] and got[i] == 0
                else:
                    assert got_v[i] and bool(got[i]) == py_fn(s.encode("utf-8"), target)

    # 2. CONTAINS / PREFIX / SUFFIX (including empty, UTF-8, wildcard '_', negated, and >64B KMP)
    long_needle = ("prefix-" + ("xyz0123456789" * 5)).encode("utf-8")  # 72 bytes (>64B -> KMP)
    long_wc_pat = b"prefix-" + (b"_" * 72) + b"-mid-"
    long_wc_mask = bytes(1 if b == ord("_") else 0 for b in long_wc_pat)

    pat_cases = [
        (TQEX_STR_OP_CONTAINS, b"example.com", None, 0, lambda b: b"example.com" in b),
        (TQEX_STR_OP_CONTAINS, b"example.com", None, 1, lambda b: b"example.com" not in b),
        (TQEX_STR_OP_CONTAINS, b"", None, 0, lambda b: True),
        (TQEX_STR_OP_CONTAINS, "\u4e2d\U0001f600".encode("utf-8"), None, 0, lambda b: "\u4e2d\U0001f600".encode("utf-8") in b),
        (TQEX_STR_OP_CONTAINS, b"a_c_b_d", bytes([0, 1, 0, 0, 0, 1, 0]), 0, lambda b: _ref_like_match(b, "%a_c_b_d%")),
        (TQEX_STR_OP_CONTAINS, long_needle, None, 0, lambda b: long_needle in b),
        (TQEX_STR_OP_CONTAINS, long_wc_pat, long_wc_mask, 0, lambda b: _ref_like_match(b, "%" + long_wc_pat.decode("ascii") + "%")),
        (TQEX_STR_OP_PREFIX, b"https://", None, 0, lambda b: b.startswith(b"https://")),
        (TQEX_STR_OP_PREFIX, b"http_//", bytes([0, 0, 0, 0, 1, 0, 0]), 0, lambda b: _ref_like_match(b, "http_//%")),
        (TQEX_STR_OP_PREFIX, b"https://", None, 1, lambda b: not b.startswith(b"https://")),
        (TQEX_STR_OP_SUFFIX, b".org/", None, 0, lambda b: b.endswith(b".org/")),
        (TQEX_STR_OP_SUFFIX, b"doc?k=_", bytes([0, 0, 0, 0, 0, 0, 1]), 0, lambda b: _ref_like_match(b, "%doc?k=_")),
        (TQEX_STR_OP_SUFFIX, b"end", None, 1, lambda b: not b.endswith(b"end")),
    ]
    for op, pbytes, wmask, neg, ref_fn in pat_cases:
        pat, _kp = _make_pattern(pbytes, wmask=wmask, negated=neg)
        dst = TqexTcrColumnView(data=d_bool, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
        rc = str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(src_view), op, ctypes.byref(pat), None, ctypes.byref(dst), 0
        )
        assert rc == TQEX_STRING_OK
        got = gpu.download(d_bool, n, np.uint8)
        got_v = _unpack_valid_bits(gpu.download(d_vb, nwords, np.uint64), n)
        for i, s in enumerate(rows):
            if s is None:
                assert not got_v[i] and got[i] == 0
            else:
                assert got_v[i] and bool(got[i]) == ref_fn(s.encode("utf-8"))

    # 3. Multi-% LIKE + '_' wildcards + NOT LIKE (short Shift-And & >64B KMP)
    like_cases = [
        ("%", 0),
        ("%", 1),
        ("", 0),
        ("alpha", 0),
        ("a_c_b_d", 0),
        ("http%www.%/%", 0),
        ("http%www.%/%", 1),
        ("%alpha%beta%gamma%", 0),
        ("prefix-%needle-end", 0),
        ("prefix-" + ("xyz0123456789" * 5) + "%-end", 0),
        ("%__%", 0),
        ("a%b%c", 0),
        ("%\u4e2d%\U0001f600%", 0),
    ]
    for like_sql, neg in like_cases:
        pat, _kp = _make_like_pattern(like_sql, negated=neg)
        dst = TqexTcrColumnView(data=d_bool, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
        rc = str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(src_view),
            TQEX_STR_OP_LIKE_MULTI_PERCENT,
            ctypes.byref(pat),
            None,
            ctypes.byref(dst),
            0,
        )
        assert rc == TQEX_STRING_OK
        got = gpu.download(d_bool, n, np.uint8)
        got_v = _unpack_valid_bits(gpu.download(d_vb, nwords, np.uint64), n)
        for i, s in enumerate(rows):
            if s is None:
                assert not got_v[i] and got[i] == 0
            else:
                exp = _ref_like_match(s.encode("utf-8"), like_sql, negated=bool(neg))
                assert got_v[i] and bool(got[i]) == exp, f"LIKE {like_sql!r} neg={neg} on {s!r}"

    # 4. STRLEN_BYTES vs LENGTH_UTF8 (I64 and U32)
    for out_dt, np_dt in ((TQEX_TCR_I64, np.int64), (TQEX_TCR_U32, np.uint32)):
        d_len_out = gpu.alloc(n * np.dtype(np_dt).itemsize, fill_byte=0xFF)
        for op in (TQEX_STR_OP_STRLEN_BYTES, TQEX_STR_OP_LENGTH_UTF8):
            dst = TqexTcrColumnView(data=d_len_out, valid_bits=d_vb, dtype=out_dt)
            rc = str_lib.tqex_string_eval_compressed_v1(
                ctypes.byref(src_view), op, None, None, ctypes.byref(dst), 0
            )
            assert rc == TQEX_STRING_OK
            assert dst.row_count == n
            got = gpu.download(d_len_out, n, np_dt)
            got_v = _unpack_valid_bits(gpu.download(d_vb, nwords, np.uint64), n)
            for i, s in enumerate(rows):
                if s is None:
                    assert not got_v[i] and int(got[i]) == 0
                else:
                    exp = len(s.encode("utf-8")) if op == TQEX_STR_OP_STRLEN_BYTES else len(s)
                    assert got_v[i] and int(got[i]) == exp, f"op={op} row={i} s={s!r}"

    # 5. HOST_EXTRACT (including buffer-too-small size probe!)
    d_off = gpu.alloc((n + 1) * 4, fill_byte=0xFF)
    d_lens = gpu.alloc(n * 4, fill_byte=0xFF)
    dst_probe = TqexTcrColumnView(
        data=None, offsets=d_off, lengths=d_lens, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR
    )
    rc_probe = str_lib.tqex_string_eval_compressed_v1(
        ctypes.byref(src_view), TQEX_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(dst_probe), 0
    )
    assert rc_probe == TQEX_STRING_ERR_BUFFER_TOO_SMALL
    req_bytes = int(dst_probe.byte_count)
    assert req_bytes > 0

    # Explicit insufficient capacity must also fail closed with BUFFER_TOO_SMALL.
    d_small = gpu.alloc(max(1, req_bytes - 1))
    dst_small = TqexTcrColumnView(
        data=d_small,
        offsets=d_off,
        valid_bits=d_vb,
        byte_count=req_bytes - 1,
        dtype=TQEX_TCR_VARCHAR,
    )
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(src_view), TQEX_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(dst_small), 0
        )
        == TQEX_STRING_ERR_BUFFER_TOO_SMALL
    )

    d_chars = gpu.alloc(req_bytes, fill_byte=0xCC)
    dst_host = TqexTcrColumnView(
        data=d_chars,
        offsets=d_off,
        lengths=d_lens,
        valid_bits=d_vb,
        byte_count=req_bytes,
        dtype=TQEX_TCR_VARCHAR,
    )
    rc_host = str_lib.tqex_string_eval_compressed_v1(
        ctypes.byref(src_view), TQEX_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(dst_host), 0
    )
    assert rc_host == TQEX_STRING_OK
    got_hosts = _download_varchar_result(gpu, dst_host, d_chars, d_off, d_vb)
    exp_hosts = [None if s is None else _ref_host_extract(s) for s in rows]
    assert got_hosts == exp_hosts

    # 6. SUBSTRING_UTF8 verified directly against DuckDB 1.3.0
    con = duckdb.connect(":memory:", config={"threads": "4"})
    slice_cases = [
        (1, 3, 1),
        (2, 2, 1),
        (0, 3, 1),
        (0, 1, 1),
        (-2, 2, 1),
        (-10, 5, 1),
        (-3, -1, 1),
        (0, -1, 1),
        (4, 0, 1),
        (1, 4, 0),
    ]
    d_sub_chars = gpu.alloc(max(1, sum(len(s.encode("utf-8")) for s in rows if s is not None) + 64))
    for start_pos, slice_len, is_utf8 in slice_cases:
        sl = TqexStringSliceDesc(
            start_pos=start_pos, slice_len=slice_len, is_utf8=is_utf8, collation_is_non_binary=0
        )
        dst_sub = TqexTcrColumnView(
            data=d_sub_chars, offsets=d_off, lengths=d_lens, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR
        )
        rc_sub = str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(src_view),
            TQEX_STR_OP_SUBSTRING_UTF8,
            None,
            ctypes.byref(sl),
            ctypes.byref(dst_sub),
            0,
        )
        assert rc_sub == TQEX_STRING_OK
        if is_utf8:
            got_sub = _download_varchar_result(gpu, dst_sub, d_sub_chars, d_off, d_vb)
            for i, s in enumerate(rows):
                if s is None:
                    assert got_sub[i] is None
                else:
                    if slice_len < 0:
                        exp = con.execute("SELECT substring(?, ?)", [s, start_pos]).fetchone()[0]
                    else:
                        exp = con.execute(
                            "SELECT substring(?, ?, ?)", [s, start_pos, slice_len]
                        ).fetchone()[0]
                    assert got_sub[i] == exp, (
                        f"SUBSTRING({s!r}, {start_pos}, {slice_len}) mode={storage_mode}: "
                        f"got {got_sub[i]!r} != {exp!r}"
                    )
        else:
            got_raw = _download_varchar_bytes(gpu, dst_sub, d_sub_chars, d_off, d_vb)
            for i, s in enumerate(rows):
                if s is None:
                    assert got_raw[i] is None
                else:
                    assert got_raw[i] == s.encode("utf-8")[0:4]


def test_s4_lex_dict_order_predicate_and_transform_luts(str_lib, gpu):
    # Build exact-lex sorted dictionary: 0 = NULL, 1 = "", 2..U-1 = sorted distinct strings by UTF-8 bytes.
    raw_distinct = sorted(
        {
            s
            for s in _sample_rich_corpus()
            if s is not None and s != ""
        }
        | {f"item_{i:04d}" for i in range(300)},
        key=lambda s: s.encode("utf-8"),
    )
    dict_entries: list[str | None] = [None, ""] + raw_distinct
    u = len(dict_entries)
    dict_view = _build_flat_varchar(gpu, dict_entries, with_lengths=False)

    # Large-scale 100,037 rows crossing 64-bit word and 256-thread block boundaries.
    rng = np.random.default_rng(2026)
    n = 100_037
    codes = rng.integers(0, u, size=n, dtype=np.uint32)
    codes[0] = 0  # NULL
    codes[1] = 1  # ""
    codes[2] = 2  # smallest non-empty
    codes[3] = u - 1  # largest entry
    d_codes = gpu.upload(codes)

    nwords = (n + 63) // 64
    d_bool = gpu.alloc(n, fill_byte=0xAA)
    d_vb = gpu.alloc(nwords * 8, fill_byte=0x55)

    # 1. Exact-lex order ops (O(log U) binary search + O(1)/row code compare)
    order_targets = [
        b"",
        dict_entries[2].encode("utf-8"),
        b"item_0150",
        b"item_0150_between",
        dict_entries[-1].encode("utf-8"),
        b"\xff\xff\xff",
    ]
    dict_bytes = [None if s is None else s.encode("utf-8") for s in dict_entries]

    for target in order_targets:
        pat, _kp = _make_pattern(target)
        for op, py_fn in (
            (TQEX_STR_OP_EQ, lambda a, b: a == b),
            (TQEX_STR_OP_NEQ, lambda a, b: a != b),
            (TQEX_STR_OP_LT, lambda a, b: a < b),
            (TQEX_STR_OP_LE, lambda a, b: a <= b),
            (TQEX_STR_OP_GT, lambda a, b: a > b),
            (TQEX_STR_OP_GE, lambda a, b: a >= b),
        ):
            dst = TqexTcrColumnView(data=d_bool, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
            rc = str_lib.tqex_string_lex_dict_eval_v1(
                ctypes.c_void_p(d_codes),
                n,
                ctypes.byref(dict_view),
                op,
                ctypes.byref(pat),
                None,
                ctypes.byref(dst),
                0,
            )
            assert rc == TQEX_STRING_OK
            assert dst.row_count == n
            assert dst.has_nulls == 1
            got = gpu.download(d_bool, n, np.uint8)
            got_w = gpu.download(d_vb, nwords, np.uint64)
            _assert_trailing_valid_bits_zero(got_w, n)
            got_v = _unpack_valid_bits(got_w, n)

            lut_exp = np.array(
                [0 if b is None else (1 if py_fn(b, target) else 0) for b in dict_bytes],
                dtype=np.uint8,
            )
            exp_vals = lut_exp[codes]
            exp_valid = codes != 0
            np.testing.assert_array_equal(got, exp_vals)
            np.testing.assert_array_equal(got_v, exp_valid)

    # 2. Bounded Predicate LUTs (CONTAINS, PREFIX, SUFFIX, LIKE_MULTI_PERCENT, NOT LIKE)
    pred_cases = [
        (TQEX_STR_OP_CONTAINS, _make_pattern(b"item_02", negated=0), lambda b: b"item_02" in b),
        (TQEX_STR_OP_CONTAINS, _make_pattern(b"item_02", negated=1), lambda b: b"item_02" not in b),
        (TQEX_STR_OP_PREFIX, _make_pattern(b"https://", negated=0), lambda b: b.startswith(b"https://")),
        (TQEX_STR_OP_SUFFIX, _make_pattern(b"99", negated=0), lambda b: b.endswith(b"99")),
        (
            TQEX_STR_OP_LIKE_MULTI_PERCENT,
            _make_like_pattern("http%www.%/%", negated=0),
            lambda b: _ref_like_match(b, "http%www.%/%", negated=False),
        ),
        (
            TQEX_STR_OP_LIKE_MULTI_PERCENT,
            _make_like_pattern("item_0_5%", negated=1),
            lambda b: _ref_like_match(b, "item_0_5%", negated=True),
        ),
        (
            TQEX_STR_OP_LIKE_MULTI_PERCENT,
            _make_like_pattern("prefix-" + ("xyz0123456789" * 5) + "%-end", negated=0),
            lambda b: _ref_like_match(b, "prefix-" + ("xyz0123456789" * 5) + "%-end", negated=False),
        ),
    ]
    for op, (pat, _kp), ref_fn in pred_cases:
        dst = TqexTcrColumnView(data=d_bool, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
        rc = str_lib.tqex_string_lex_dict_eval_v1(
            ctypes.c_void_p(d_codes),
            n,
            ctypes.byref(dict_view),
            op,
            ctypes.byref(pat),
            None,
            ctypes.byref(dst),
            0,
        )
        assert rc == TQEX_STRING_OK
        got = gpu.download(d_bool, n, np.uint8)
        got_v = _unpack_valid_bits(gpu.download(d_vb, nwords, np.uint64), n)
        lut_exp = np.array(
            [0 if b is None else (1 if ref_fn(b) else 0) for b in dict_bytes], dtype=np.uint8
        )
        np.testing.assert_array_equal(got, lut_exp[codes])
        np.testing.assert_array_equal(got_v, codes != 0)

    # 3. Bounded Length Transform LUTs: STRLEN_BYTES vs LENGTH_UTF8
    d_i64 = gpu.alloc(n * 8, fill_byte=0xFF)
    for op in (TQEX_STR_OP_STRLEN_BYTES, TQEX_STR_OP_LENGTH_UTF8):
        dst = TqexTcrColumnView(data=d_i64, valid_bits=d_vb, dtype=TQEX_TCR_I64)
        rc = str_lib.tqex_string_lex_dict_eval_v1(
            ctypes.c_void_p(d_codes),
            n,
            ctypes.byref(dict_view),
            op,
            None,
            None,
            ctypes.byref(dst),
            0,
        )
        assert rc == TQEX_STRING_OK
        got = gpu.download(d_i64, n, np.int64)
        got_v = _unpack_valid_bits(gpu.download(d_vb, nwords, np.uint64), n)
        lut_exp = np.array(
            [
                0
                if s is None
                else (len(s.encode("utf-8")) if op == TQEX_STR_OP_STRLEN_BYTES else len(s))
                for s in dict_entries
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(got, lut_exp[codes])
        np.testing.assert_array_equal(got_v, codes != 0)

    # 4. Bounded String Transform LUTs: HOST_EXTRACT & SUBSTRING_UTF8 (smaller sample for full string check)
    m = 517
    sub_codes = codes[:m]
    d_sub_codes = gpu.upload(sub_codes)
    mwords = (m + 63) // 64
    d_m_off = gpu.alloc((m + 1) * 4, fill_byte=0xFF)
    d_m_len = gpu.alloc(m * 4, fill_byte=0xFF)
    d_m_vb = gpu.alloc(mwords * 8, fill_byte=0x55)

    # HOST_EXTRACT size-probe + materialize
    dst_hp = TqexTcrColumnView(data=None, offsets=d_m_off, valid_bits=d_m_vb, dtype=TQEX_TCR_VARCHAR)
    rc_hp = str_lib.tqex_string_lex_dict_eval_v1(
        ctypes.c_void_p(d_sub_codes),
        m,
        ctypes.byref(dict_view),
        TQEX_STR_OP_HOST_EXTRACT,
        None,
        None,
        ctypes.byref(dst_hp),
        0,
    )
    assert rc_hp == TQEX_STRING_ERR_BUFFER_TOO_SMALL
    req_b = int(dst_hp.byte_count)
    d_m_chars = gpu.alloc(max(1, req_b), fill_byte=0xCC)
    dst_h = TqexTcrColumnView(
        data=d_m_chars,
        offsets=d_m_off,
        lengths=d_m_len,
        valid_bits=d_m_vb,
        byte_count=req_b,
        dtype=TQEX_TCR_VARCHAR,
    )
    assert (
        str_lib.tqex_string_lex_dict_eval_v1(
            ctypes.c_void_p(d_sub_codes),
            m,
            ctypes.byref(dict_view),
            TQEX_STR_OP_HOST_EXTRACT,
            None,
            None,
            ctypes.byref(dst_h),
            0,
        )
        == TQEX_STRING_OK
    )
    got_h = _download_varchar_result(gpu, dst_h, d_m_chars, d_m_off, d_m_vb)
    exp_h = [None if dict_entries[int(c)] is None else _ref_host_extract(dict_entries[int(c)]) for c in sub_codes]
    assert got_h == exp_h

    # SUBSTRING_UTF8 against DuckDB 1.3.0
    con = duckdb.connect(":memory:", config={"threads": "4"})
    d_sub_buf = gpu.alloc(max(1, req_b * 2 + 4096))
    for start_pos, slice_len in ((1, 3), (0, 3), (-2, 2), (-10, 5), (-3, -1), (2, 0)):
        sl = TqexStringSliceDesc(start_pos=start_pos, slice_len=slice_len, is_utf8=1)
        dst_s = TqexTcrColumnView(
            data=d_sub_buf, offsets=d_m_off, lengths=d_m_len, valid_bits=d_m_vb, dtype=TQEX_TCR_VARCHAR
        )
        rc_s = str_lib.tqex_string_lex_dict_eval_v1(
            ctypes.c_void_p(d_sub_codes),
            m,
            ctypes.byref(dict_view),
            TQEX_STR_OP_SUBSTRING_UTF8,
            None,
            ctypes.byref(sl),
            ctypes.byref(dst_s),
            0,
        )
        assert rc_s == TQEX_STRING_OK
        got_s = _download_varchar_result(gpu, dst_s, d_sub_buf, d_m_off, d_m_vb)
        for i, c in enumerate(sub_codes):
            orig = dict_entries[int(c)]
            if orig is None:
                assert got_s[i] is None
            else:
                if slice_len < 0:
                    exp = con.execute("SELECT substring(?, ?)", [orig, start_pos]).fetchone()[0]
                else:
                    exp = con.execute(
                        "SELECT substring(?, ?, ?)", [orig, start_pos, slice_len]
                    ).fetchone()[0]
                assert got_s[i] == exp


def test_s1_s4_edge_cases_and_fail_closed_validation(str_lib, gpu):
    # Empty input row_count == 0
    empty_flat = TqexTcrColumnView(dtype=TQEX_TCR_VARCHAR, storage_kind=TQEX_TCR_STORAGE_FLAT, row_count=0)
    d_off0 = gpu.alloc(4, fill_byte=0xFF)
    dst_v0 = TqexTcrColumnView(offsets=d_off0, dtype=TQEX_TCR_VARCHAR, row_count=99, byte_count=99, has_nulls=1)
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(empty_flat), TQEX_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(dst_v0), 0
        )
        == TQEX_STRING_OK
    )
    assert dst_v0.row_count == 0 and dst_v0.byte_count == 0 and dst_v0.has_nulls == 0
    assert int(gpu.download(d_off0, 1, np.uint32)[0]) == 0

    dict_null_only = _build_flat_varchar(gpu, [None])
    d_zeros = gpu.upload(np.zeros(17, dtype=np.uint32))
    d_out = gpu.alloc(64)
    d_vb = gpu.alloc(8, fill_byte=0xFF)
    pat, _kp = _make_pattern(b"abc")
    dst_b = TqexTcrColumnView(data=d_out, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
    assert (
        str_lib.tqex_string_lex_dict_eval_v1(
            ctypes.c_void_p(d_zeros),
            17,
            ctypes.byref(dict_null_only),
            TQEX_STR_OP_LT,
            ctypes.byref(pat),
            None,
            ctypes.byref(dst_b),
            0,
        )
        == TQEX_STRING_OK
    )
    assert dst_b.has_nulls == 1
    assert int(gpu.download(d_vb, 1, np.uint64)[0]) == 0

    # Out-of-bounds code in S4 fails closed cleanly
    d_oob = gpu.upload(np.array([0, 99], dtype=np.uint32))
    assert (
        str_lib.tqex_string_lex_dict_eval_v1(
            ctypes.c_void_p(d_oob),
            2,
            ctypes.byref(dict_null_only),
            TQEX_STR_OP_EQ,
            ctypes.byref(pat),
            None,
            ctypes.byref(dst_b),
            0,
        )
        == TQEX_STRING_ERR_INVALID_ARG
    )

    # Unsupported ops fail closed cleanly
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(empty_flat), TQEX_STR_OP_RADIX257_KEY, None, None, ctypes.byref(dst_b), 0
        )
        == TQEX_STRING_ERR_UNSUPPORTED_OP
    )
    assert (
        str_lib.tqex_string_lex_dict_eval_v1(
            None, 0, ctypes.byref(dict_null_only), TQEX_STR_OP_HASH64, None, None, ctypes.byref(dst_b), 0
        )
        == TQEX_STRING_ERR_UNSUPPORTED_OP
    )

    # Missing resident column key fails closed cleanly
    missing_ref = TqexTcrColumnView(
        dtype=TQEX_TCR_VARCHAR,
        storage_kind=TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF,
        row_count=10,
        ref_table_hash=0xDEADBEEF12345678,
        ref_table_rows=10,
        ref_col_idx=7,
    )
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(missing_ref), TQEX_STR_OP_STRLEN_BYTES, None, None,
            ctypes.byref(TqexTcrColumnView(data=d_out, dtype=TQEX_TCR_I64)), 0
        )
        == TQEX_STRING_ERR_INVALID_ARG
    )


def test_s1_native_comp_large_multitile(str_lib, gpu, store_api):
    """Stress-tests multi-tile LocalDict + FSST + Uncomp + Flat segments across 65,541 rows."""
    upload_vnative_fn, _clear_fn = store_api
    base = _sample_rich_corpus()
    n = 65_541
    rows: list[str | None] = [base[i % len(base)] for i in range(n)]

    # Partition into large multi-tile segments with unaligned boundaries.
    c1, c2, c3 = 20_003, 45_011, 55_019
    fsst_syms = [b"http://", b"https://", b"www.", b"example.", b".com/", b"\nline2", b"a\xc3", b"\xa9\xe4\xb8"]
    s0, k0 = _encode_local_dict_seg(0, rows[:c1])
    s1, k1 = _encode_fsst_seg(c1, rows[c1:c2], fsst_syms)
    s2, k2 = _encode_uncomp_inblock_seg(c2, rows[c2:c3])
    s3, k3 = _encode_fallback_flat_seg(c3, rows[c3:])
    _keep = (k0, k1, k2, k3)

    segs = (TqexVarcharNativeSegInput * 4)(s0, s1, s2, s3)
    key = ColKey(table_hash=0xBEEF202601, row_count=n, col_idx=3, _pad=0)
    assert upload_vnative_fn(key, segs, 4, n, 1) == 0

    ref_v = TqexTcrColumnView(
        dtype=TQEX_TCR_VARCHAR,
        storage_kind=TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF,
        row_count=n,
        has_nulls=1,
        ref_table_hash=0xBEEF202601,
        ref_table_rows=n,
        ref_col_idx=3,
    )
    nwords = (n + 63) // 64
    d_bool = gpu.alloc(n)
    d_i64 = gpu.alloc(n * 8)
    d_vb = gpu.alloc(nwords * 8)

    # Multi-% LIKE across all 65,541 compressed rows
    pat, _kp = _make_like_pattern("http%www.%/%", negated=0)
    dst_b = TqexTcrColumnView(data=d_bool, valid_bits=d_vb, dtype=TQEX_TCR_BOOL)
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(ref_v),
            TQEX_STR_OP_LIKE_MULTI_PERCENT,
            ctypes.byref(pat),
            None,
            ctypes.byref(dst_b),
            0,
        )
        == TQEX_STRING_OK
    )
    got_b = gpu.download(d_bool, n, np.uint8)
    got_w = gpu.download(d_vb, nwords, np.uint64)
    _assert_trailing_valid_bits_zero(got_w, n)
    got_v = _unpack_valid_bits(got_w, n)

    base_like = np.array(
        [0 if s is None else (1 if _ref_like_match(s.encode("utf-8"), "http%www.%/%") else 0) for s in base],
        dtype=np.uint8,
    )
    base_valid = np.array([s is not None for s in base], dtype=np.bool_)
    idx_mod = np.arange(n) % len(base)
    np.testing.assert_array_equal(got_b, base_like[idx_mod])
    np.testing.assert_array_equal(got_v, base_valid[idx_mod])

    # Exact UTF-8 codepoint LENGTH across all 65,541 compressed rows
    dst_l = TqexTcrColumnView(data=d_i64, valid_bits=d_vb, dtype=TQEX_TCR_I64)
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(ref_v), TQEX_STR_OP_LENGTH_UTF8, None, None, ctypes.byref(dst_l), 0
        )
        == TQEX_STRING_OK
    )
    got_l = gpu.download(d_i64, n, np.int64)
    base_ulen = np.array([0 if s is None else len(s) for s in base], dtype=np.int64)
    np.testing.assert_array_equal(got_l, base_ulen[idx_mod])

    # HOST_EXTRACT across all 65,541 compressed rows
    d_off = gpu.alloc((n + 1) * 4)
    dst_probe = TqexTcrColumnView(data=None, offsets=d_off, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR)
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(ref_v), TQEX_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(dst_probe), 0
        )
        == TQEX_STRING_ERR_BUFFER_TOO_SMALL
    )
    req_b = int(dst_probe.byte_count)
    d_chars = gpu.alloc(req_b)
    dst_h = TqexTcrColumnView(
        data=d_chars, offsets=d_off, valid_bits=d_vb, byte_count=req_b, dtype=TQEX_TCR_VARCHAR
    )
    assert (
        str_lib.tqex_string_eval_compressed_v1(
            ctypes.byref(ref_v), TQEX_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(dst_h), 0
        )
        == TQEX_STRING_OK
    )
    exp_hosts = [None if s is None else _ref_host_extract(s) for s in base]
    exp_tot = sum(0 if exp_hosts[i % len(base)] is None else len(exp_hosts[i % len(base)].encode("utf-8")) for i in range(n))
    assert int(dst_h.byte_count) == exp_tot
    offs = gpu.download(d_off, n + 1, np.uint32)
    raw = gpu.download(d_chars, req_b, np.uint8).tobytes()
    # Spot-check boundaries around every segment transition and start/end.
    for row_i in [0, 1, 2, c1 - 2, c1 - 1, c1, c1 + 1, c2 - 1, c2, c2 + 1, c3 - 1, c3, c3 + 1, n - 2, n - 1]:
        exp_s = exp_hosts[row_i % len(base)]
        if exp_s is None:
            assert int(offs[row_i + 1]) == int(offs[row_i])
        else:
            assert raw[int(offs[row_i]) : int(offs[row_i + 1])].decode("utf-8") == exp_s



def _v2_capture_corpus() -> list[str | None]:
    return [
        # Email patterns (^([^@]+)@.*$) including \n before/after delim, UTF-8, long capture
        "alice@example.com",
        "bob.smith@sub.org",
        "a\nb@domain.com",
        "alice@domain.com\ntrailing",
        "@empty_local_part",
        "caf\u00e9@host.net",
        "\u6771\u4eac@jp.example",
        "longuser_" + ("x" * 260) + "@bigdomain.example.org",
        # Leading-slash path patterns (^/([^/]+)/.*$)
        "/alpha/beta/gamma",
        "/seg\n1/tail",
        "/seg/tail\nline2",
        "//double_slash",
        "/\u6771\u4eac/\U0001f600/rest",
        # Prefix backtracking patterns (^a?b?([^/]+)/.*$)
        "a/x",
        "b/x",
        "ab/x",
        "abc/x",
        "ab/x\ny",
        "a\nb/x",
        "/leadslash",
        "ab\nc/tail",
        # FTP + opt_prefix backtrack (^ftp://(?:pub\.)?([^/]+)/.*$)
        "ftp://pub.mirror.org/file",
        "ftp://mirror.org/file",
        "ftp://pub./only_opt_prefix",
        "ftp://pub.a\nb/path",
        "ftp://pub.mirror.org/a\nb",
        "ftp://no_slash",
        # User-prefix pattern (^user:([^-]+)-.*$)
        "user:jdoe-admin",
        "user:caf\u00e9-role",
        "user:-empty",
        "user:a-b\nc",
        # Default URL patterns (also verifies NULL capture_spec -> default URL profile)
        "https://www.example.com/path",
        "http://www./opt_bt",
        "http://example.com/a\nb",
        # Non-matching, empty, NULL
        "plain_token",
        "",
        None,
    ]


def _v2_capture_cases():
    return [
        ("default_url_null_spec", None, r"^https?://(?:www\.)?([^/]+)/.*$"),
        ("email", _make_capture_spec([b""], b"", b"@"), r"^([^@]+)@.*$"),
        ("leading_slash", _make_capture_spec([b"/"], b"", b"/"), r"^/([^/]+)/.*$"),
        (
            "prefix_backtrack_ab",
            _make_capture_spec([b"ab", b"a", b"b", b""], b"", b"/"),
            r"^a?b?([^/]+)/.*$",
        ),
        (
            "ftp_opt_backtrack",
            _make_capture_spec([b"ftp://"], b"pub.", b"/"),
            r"^ftp://(?:pub\.)?([^/]+)/.*$",
        ),
        ("user_dash", _make_capture_spec([b"user:"], b"", b"-"), r"^user:([^-]+)-.*$"),
    ]


def _duckdb_regexp_replace_oracle(con, rows: list[str | None], pattern: str) -> list[str | None]:
    out: list[str | None] = []
    for s in rows:
        if s is None:
            out.append(None)
        else:
            out.append(con.execute(r"SELECT regexp_replace(?, ?, '\1')", [s, pattern]).fetchone()[0])
    return out


@pytest.mark.parametrize("storage_mode", ["flat", "native_comp"])
def test_s1_delimited_capture_v2_vs_duckdb(str_lib, gpu, store_api, storage_mode):
    upload_vnative_fn, _clear_fn = store_api
    assert ctypes.sizeof(TqexDelimitedCaptureSpec) == 152

    base = _v2_capture_corpus()
    # Replicate across 260 rows so native_comp exercises LOCAL_DICT, FSST, UNCOMP_INBLOCK, FALLBACK_FLAT
    rows: list[str | None] = [base[i % len(base)] for i in range(260)]
    if storage_mode == "flat":
        src_view = _build_flat_varchar(gpu, rows, with_lengths=True)
        _keep = None
    else:
        src_view, _keep = _upload_mixed_native_column(upload_vnative_fn, 0xA11CE5201, 0, rows)

    n = len(rows)
    nwords = (n + 63) // 64
    d_off = gpu.alloc((n + 1) * 4, fill_byte=0xFF)
    d_len = gpu.alloc(n * 4, fill_byte=0xFF)
    d_vb = gpu.alloc(nwords * 8, fill_byte=0x55)

    con = duckdb.connect(":memory:", config={"threads": "4"})
    for name, cspec, pattern in _v2_capture_cases():
        spec_ptr = ctypes.byref(cspec) if cspec is not None else None
        dst_probe = TqexTcrColumnView(
            data=None, offsets=d_off, lengths=d_len, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR
        )
        rc_p = str_lib.tqex_string_eval_compressed_v2(
            ctypes.byref(src_view),
            TQEX_STR_OP_HOST_EXTRACT,
            None,
            None,
            spec_ptr,
            ctypes.byref(dst_probe),
            0,
        )
        assert rc_p == TQEX_STRING_ERR_BUFFER_TOO_SMALL, f"mode={storage_mode} pat={name}: rc_p={rc_p}"
        req_bytes = int(dst_probe.byte_count)
        d_chars = gpu.alloc(max(1, req_bytes), fill_byte=0xCC)
        dst_out = TqexTcrColumnView(
            data=d_chars,
            offsets=d_off,
            lengths=d_len,
            valid_bits=d_vb,
            byte_count=req_bytes,
            dtype=TQEX_TCR_VARCHAR,
        )
        rc = str_lib.tqex_string_eval_compressed_v2(
            ctypes.byref(src_view),
            TQEX_STR_OP_HOST_EXTRACT,
            None,
            None,
            spec_ptr,
            ctypes.byref(dst_out),
            0,
        )
        assert rc == TQEX_STRING_OK, f"mode={storage_mode} pat={name}: rc={rc}"
        got = _download_varchar_result(gpu, dst_out, d_chars, d_off, d_vb)
        exp = _duckdb_regexp_replace_oracle(con, rows, pattern)
        assert got == exp, f"S1 v2 mismatch mode={storage_mode} pat={name}"

    # Invalid capture specs must fail closed with TQEX_STRING_ERR_INVALID_ARG
    invalid_specs = [
        _make_capture_spec([b""], b"", b"\n"),
        _make_capture_spec([b""], b"", bytes([0x80])),
        _make_capture_spec([b"ftp://"], b"a/b", b"/"),
    ]
    zero_pref = TqexDelimitedCaptureSpec()
    zero_pref.num_prefixes = 0
    zero_pref.stop_char = ord("/")
    invalid_specs.append(zero_pref)
    for bad in invalid_specs:
        dst_bad = TqexTcrColumnView(
            data=None, offsets=d_off, lengths=d_len, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR
        )
        rc_bad = str_lib.tqex_string_eval_compressed_v2(
            ctypes.byref(src_view),
            TQEX_STR_OP_HOST_EXTRACT,
            None,
            None,
            ctypes.byref(bad),
            ctypes.byref(dst_bad),
            0,
        )
        assert rc_bad == TQEX_STRING_ERR_INVALID_ARG


def test_s4_lex_dict_delimited_capture_v2_vs_duckdb(str_lib, gpu):
    corpus = _v2_capture_corpus()
    # S4 exact-lex dictionary layout: code 0 = NULL, code 1 = "", codes 2..U-1 = unique non-empty sorted
    uniq_ne = sorted({s for s in corpus if s is not None and s != ""}, key=lambda x: x.encode("utf-8"))
    dict_entries: list[str | None] = [None, ""] + uniq_ne
    s_to_code = {s: idx for idx, s in enumerate(dict_entries) if s is not None}
    codes_list = [0 if s is None else s_to_code[s] for s in corpus] * 8
    codes = np.array(codes_list, dtype=np.uint32)
    m = len(codes)

    dict_view = _build_flat_varchar(gpu, dict_entries, with_lengths=True)
    d_codes = gpu.upload(codes)
    mwords = (m + 63) // 64
    d_off = gpu.alloc((m + 1) * 4, fill_byte=0xFF)
    d_len = gpu.alloc(m * 4, fill_byte=0xFF)
    d_vb = gpu.alloc(mwords * 8, fill_byte=0x55)

    con = duckdb.connect(":memory:", config={"threads": "4"})
    expanded_rows = [dict_entries[int(c)] for c in codes]

    for name, cspec, pattern in _v2_capture_cases():
        spec_ptr = ctypes.byref(cspec) if cspec is not None else None
        dst_p = TqexTcrColumnView(
            data=None, offsets=d_off, lengths=d_len, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR
        )
        rc_p = str_lib.tqex_string_lex_dict_eval_v2(
            ctypes.c_void_p(d_codes),
            m,
            ctypes.byref(dict_view),
            TQEX_STR_OP_HOST_EXTRACT,
            None,
            None,
            spec_ptr,
            ctypes.byref(dst_p),
            0,
        )
        assert rc_p == TQEX_STRING_ERR_BUFFER_TOO_SMALL, f"S4 v2 probe pat={name}: rc={rc_p}"
        req_b = int(dst_p.byte_count)
        d_chars = gpu.alloc(max(1, req_b), fill_byte=0xCC)
        dst_out = TqexTcrColumnView(
            data=d_chars,
            offsets=d_off,
            lengths=d_len,
            valid_bits=d_vb,
            byte_count=req_b,
            dtype=TQEX_TCR_VARCHAR,
        )
        rc = str_lib.tqex_string_lex_dict_eval_v2(
            ctypes.c_void_p(d_codes),
            m,
            ctypes.byref(dict_view),
            TQEX_STR_OP_HOST_EXTRACT,
            None,
            None,
            spec_ptr,
            ctypes.byref(dst_out),
            0,
        )
        assert rc == TQEX_STRING_OK, f"S4 v2 eval pat={name}: rc={rc}"
        got = _download_varchar_result(gpu, dst_out, d_chars, d_off, d_vb)
        exp = _duckdb_regexp_replace_oracle(con, expanded_rows, pattern)
        assert got == exp, f"S4 v2 mismatch pat={name}"

    # Invalid capture spec must fail closed
    bad = _make_capture_spec([b""], b"", b"\n")
    dst_bad = TqexTcrColumnView(
        data=None, offsets=d_off, lengths=d_len, valid_bits=d_vb, dtype=TQEX_TCR_VARCHAR
    )
    assert (
        str_lib.tqex_string_lex_dict_eval_v2(
            ctypes.c_void_p(d_codes),
            m,
            ctypes.byref(dict_view),
            TQEX_STR_OP_HOST_EXTRACT,
            None,
            None,
            ctypes.byref(bad),
            ctypes.byref(dst_bad),
            0,
        )
        == TQEX_STRING_ERR_INVALID_ARG
    )
