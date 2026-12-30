# SPDX-License-Identifier: Apache-2.0
"""Comprehensive zero-LibTorch ctypes tests for OP4 S2 flat string engine polish.

Covers all OP4 deliverables and memcheck/synccheck edge cases:
  1. Streaming uint4 (__ldcs) + 4-byte 64-bit SWAR flat byte-stream scanner with
     CTA-tiled row offset windows in both tenzza_string_eval_flat and
     tenzza_string_eval_pred_bitmask, including unaligned uint4 base offsets (+1..+15),
     unaligned tail lengths, d_lens != nullptr (including gapped spans), cross-row
     boundary traps, ASCII ILIKE, negation, and multi-tile (>80 KB) byte streams.
  2. Warp-cooperative multi-segment LIKE / long-string (>256B..4096B) comparisons
     mixed with short/empty/NULL rows.
  3. ROCm-portable wave ballot bitmask packing & trailing-bit masking across
     non-64-aligned row counts (1, 7, 63, 64, 65, 127, 129, 255, 257, 513), all
     output modes (Overwrite, Intersect, Union), disjunctive/conjunctive multi-op,
     d_in_mask pushdown, in-place d_in_mask == d_out_mask aliasing, NULL vs '',
     and O(1) length-only empty-string predicates.
  4. 64-bit word + bswap64 comparisons (EQ/NEQ/LT/LE/GT/GE/PREFIX/SUFFIX),
     Radix-257 EncodePrefix64 & CompareStringsExact across lengths 0..64 with
     embedded NUL and high bytes (0x80..0xFF), and ReadU64Le Hash64 parity.
  5. CTA-tiled merge-path bulk copy (CopySpansByteCoalescedKernel) across all
     row-size regimes (single >20 KB row, <64 rows/tile, 64..512 mixed rows/tile,
     >512 tiny rows/tile) + 64-bit SWAR UTF-8 forward & single-pass reverse
     SUBSTRING / LEFT / RIGHT / LENGTH_UTF8 / STRLEN_BYTES on 1B/2B/3B/4B UTF-8
     codepoints straddling every 8-byte alignment offset 0..7.
  6. Dynamic 2-col & variable-arg string ops (CONTAINS_2COL, STRPOS_2COL,
     SUBSTRING_UTF8 incl. negative length, LEFT_UTF8, RIGHT_UTF8, LIKE_2COL,
     NOT_LIKE_2COL, ILIKE_2COL, NOT_ILIKE_2COL with escapes & '%' SWAR backtrack).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import re

import numpy as np
import pytest

from tests.c_abi.engine_mem import EngineGpuMemory as GpuRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"

# Status codes from engine/include/tenzza_string_api.h
TENZZA_STRING_OK = 0
TENZZA_STRING_ERR_INVALID_ARG = -1
TENZZA_STRING_ERR_UNSUPPORTED_OP = -2
TENZZA_STRING_ERR_NON_BINARY_COLLATION = -3

TENZZA_STRING_LIKE_MAX_SEGMENTS = 16

# Op kinds from engine/include/tenzza_string_api.h
TENZZA_STR_OP_EQ = 0
TENZZA_STR_OP_NEQ = 1
TENZZA_STR_OP_LT = 2
TENZZA_STR_OP_LE = 3
TENZZA_STR_OP_GT = 4
TENZZA_STR_OP_GE = 5
TENZZA_STR_OP_CONTAINS = 6
TENZZA_STR_OP_PREFIX = 7
TENZZA_STR_OP_SUFFIX = 8
TENZZA_STR_OP_LIKE_MULTI_PERCENT = 9
TENZZA_STR_OP_STRLEN_BYTES = 10
TENZZA_STR_OP_LENGTH_UTF8 = 11
TENZZA_STR_OP_SUBSTRING_UTF8 = 12
TENZZA_STR_OP_HASH64 = 16
TENZZA_STR_OP_TRIM_WS = 20
TENZZA_STR_OP_LEFT_UTF8 = 29
TENZZA_STR_OP_RIGHT_UTF8 = 30

# Dynamic string modes (dispatched via tenzza_string_concat)
TENZZA_STR_DYN_CONTAINS_2COL = 10
TENZZA_STR_DYN_STRPOS_2COL = 11
TENZZA_STR_DYN_SUBSTRING_UTF8 = 14
TENZZA_STR_DYN_LEFT_UTF8 = 15
TENZZA_STR_DYN_RIGHT_UTF8 = 16
TENZZA_STR_DYN_LIKE_2COL = 20
TENZZA_STR_DYN_NOT_LIKE_2COL = 21
TENZZA_STR_DYN_ILIKE_2COL = 22
TENZZA_STR_DYN_NOT_ILIKE_2COL = 23

# Mask flags for tenzza_string_eval_pred_bitmask
MASK_FLAG_OVERWRITE = 0x00
MASK_FLAG_INTERSECT = 0x01
MASK_FLAG_DISJUNCTIVE = 0x02
MASK_FLAG_UNION_OUT = 0x04

# DTypes & storage kinds
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_U64 = 7
TENZZA_DTYPE_BOOL = 10
TENZZA_DTYPE_VARCHAR = 11
TENZZA_STORAGE_FLAT = 0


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


class TenzzaLikePatternDesc(ctypes.Structure):
    _fields_ = [
        ("pattern_bytes", ctypes.c_void_p),
        ("total_pattern_bytes", ctypes.c_uint32),
        ("num_segments", ctypes.c_uint32),
        ("seg_offsets", ctypes.c_uint32 * TENZZA_STRING_LIKE_MAX_SEGMENTS),
        ("seg_lengths", ctypes.c_uint32 * TENZZA_STRING_LIKE_MAX_SEGMENTS),
        ("wildcard_mask", ctypes.c_void_p),
        ("anchored_start", ctypes.c_uint8),
        ("anchored_end", ctypes.c_uint8),
        ("negated", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("case_insensitive", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class TenzzaStringOpDesc(ctypes.Structure):
    _fields_ = [
        ("op_kind", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
        ("pattern", ctypes.POINTER(TenzzaLikePatternDesc)),
    ]


class TenzzaStringSliceDesc(ctypes.Structure):
    _fields_ = [
        ("start_pos", ctypes.c_int64),
        ("slice_len", ctypes.c_int64),
        ("is_utf8", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
    ]


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaStringSliceDesc) == 24
assert ctypes.sizeof(TenzzaStringOpDesc) == 16


def _pack_bits(flags: np.ndarray | list[bool]) -> np.ndarray:
    arr = np.asarray(flags, dtype=np.uint8)
    n = len(arr)
    nw = (n + 63) // 64
    if nw == 0:
        return np.zeros(0, dtype=np.uint64)
    padded = np.zeros(nw * 64, dtype=np.uint8)
    padded[:n] = arr
    return np.packbits(padded, bitorder="little").view(np.uint64).copy()


def _unpack_bits(words: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    raw = np.unpackbits(np.ascontiguousarray(words, dtype=np.uint64).view(np.uint8), bitorder="little")
    return raw[:n].astype(np.bool_)


def _assert_trailing_bits_zero(words: np.ndarray, n: int) -> None:
    rem = n & 63
    if rem != 0 and len(words) > 0:
        high = int(words[-1]) >> rem
        assert high == 0, f"Non-zero trailing bits in final mask word for n={n}: word=0x{int(words[-1]):016x}"


def _make_view(
    *,
    dtype: int,
    row_count: int,
    data: int | None = None,
    offsets: int | None = None,
    lengths: int | None = None,
    valid_bits: int | None = None,
    byte_count: int = 0,
    has_nulls: int = 0,
) -> TenzzaColumnView:
    v = TenzzaColumnView()
    v.d_data = data
    v.d_offs = offsets
    v.d_lens = lengths
    v.d_valid_bits = valid_bits
    v.row_count = row_count
    v.byte_count = byte_count
    v.dtype = dtype
    v.storage_kind = TENZZA_STORAGE_FLAT
    v.has_nulls = has_nulls
    return v


def _upload_varchar(
    gpu: GpuRuntime,
    rows: list[str | bytes | None],
    *,
    with_lengths: bool = True,
    omit_byte_count: bool = False,
    base_misalign: int = 0,
    gap_after_each: int = 0,
) -> tuple[TenzzaColumnView, np.ndarray]:
    """Upload flat VARCHAR column with optional base pointer misalignment and inter-row gaps."""
    n = len(rows)
    chunks: list[bytes] = []
    offsets = np.zeros(n + 1, dtype=np.uint32)
    lengths = np.zeros(n, dtype=np.uint32)
    valid = np.ones(n, dtype=np.bool_)
    pos = 0
    for i, item in enumerate(rows):
        offsets[i] = pos
        if item is None:
            valid[i] = False
            lengths[i] = 0
        else:
            b = item if isinstance(item, bytes) else item.encode("utf-8")
            chunks.append(b)
            lengths[i] = len(b)
            pos += len(b)
            if gap_after_each > 0:
                # Fill inter-row gap with sentinel bytes that would create false hits if read.
                chunks.append(b"X" * gap_after_each)
                pos += gap_after_each
    offsets[n] = pos
    raw = b"".join(chunks)

    if pos > 0:
        if base_misalign > 0:
            # Allocate exact-sized buffer with prefix bytes so d_data = base + base_misalign.
            # memcheck will immediately catch any out-of-bounds uint4 load past exact end!
            padded = (b"\xee" * base_misalign) + raw
            arr = np.frombuffer(padded, dtype=np.uint8).copy()
            d_base = gpu.upload(arr)
            d_chars = d_base + base_misalign
        else:
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
            d_chars = gpu.upload(arr)
    else:
        d_chars = None

    d_off = gpu.upload(offsets) if n > 0 else gpu.alloc(4, fill_byte=0)
    d_len = gpu.upload(lengths) if ((with_lengths or gap_after_each > 0) and n > 0) else None
    has_nulls = int(not bool(np.all(valid)))
    d_vb = gpu.upload(_pack_bits(valid)) if (has_nulls and n > 0) else None

    view = _make_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=n,
        data=d_chars,
        offsets=d_off,
        lengths=d_len,
        valid_bits=d_vb,
        byte_count=0 if (omit_byte_count and gap_after_each == 0 and not with_lengths) else pos,
        has_nulls=has_nulls,
    )
    return view, valid


def _upload_i64(gpu: GpuRuntime, vals: list[int | None]) -> TenzzaColumnView:
    n = len(vals)
    arr = np.zeros(n, dtype=np.int64)
    valid = np.ones(n, dtype=np.bool_)
    for i, x in enumerate(vals):
        if x is None:
            valid[i] = False
        else:
            arr[i] = int(x)
    has_nulls = int(not bool(np.all(valid)))
    d_data = gpu.upload(arr) if n > 0 else None
    d_vb = gpu.upload(_pack_bits(valid)) if (has_nulls and n > 0) else None
    return _make_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_data, valid_bits=d_vb, has_nulls=has_nulls)


def _make_lit_desc(
    lit: str | bytes,
    *,
    negated: int = 0,
    case_insensitive: int = 0,
    set_single_segment: bool = False,
) -> tuple[TenzzaLikePatternDesc, list[np.ndarray]]:
    raw = lit if isinstance(lit, bytes) else lit.encode("utf-8")
    keep: list[np.ndarray] = []
    desc = TenzzaLikePatternDesc()
    if len(raw) > 0:
        arr = np.frombuffer(raw, dtype=np.uint8).copy()
        keep.append(arr)
        desc.pattern_bytes = int(arr.ctypes.data)
    desc.total_pattern_bytes = len(raw)
    if set_single_segment and len(raw) > 0:
        desc.num_segments = 1
        desc.seg_offsets[0] = 0
        desc.seg_lengths[0] = len(raw)
    else:
        desc.num_segments = 0
    desc.negated = negated
    desc.case_insensitive = case_insensitive
    return desc, keep


def _make_like_desc(
    pattern: str,
    *,
    negated: int = 0,
    case_insensitive: int = 0,
) -> tuple[TenzzaLikePatternDesc, list[np.ndarray]]:
    anchored_start = 0 if pattern.startswith("%") else 1
    anchored_end = 0 if pattern.endswith("%") else 1
    pieces = [p for p in pattern.split("%") if len(p) > 0]
    pat_bytes = bytearray()
    wc_bytes = bytearray()
    seg_offs: list[int] = []
    seg_lens: list[int] = []
    any_wc = False
    for seg in pieces:
        seg_offs.append(len(pat_bytes))
        seg_raw = seg.encode("utf-8")
        seg_lens.append(len(seg_raw))
        for b in seg_raw:
            if b == ord("_"):
                pat_bytes.append(0)
                wc_bytes.append(1)
                any_wc = True
            else:
                pat_bytes.append(b)
                wc_bytes.append(0)
    keep: list[np.ndarray] = []
    desc = TenzzaLikePatternDesc()
    if len(pat_bytes) > 0:
        p_arr = np.frombuffer(bytes(pat_bytes), dtype=np.uint8).copy()
        keep.append(p_arr)
        desc.pattern_bytes = int(p_arr.ctypes.data)
        desc.total_pattern_bytes = len(pat_bytes)
        if any_wc:
            w_arr = np.frombuffer(bytes(wc_bytes), dtype=np.uint8).copy()
            keep.append(w_arr)
            desc.wildcard_mask = int(w_arr.ctypes.data)
    desc.num_segments = len(pieces)
    for idx, (o, l) in enumerate(zip(seg_offs, seg_lens)):
        desc.seg_offsets[idx] = o
        desc.seg_lengths[idx] = l
    desc.anchored_start = anchored_start
    desc.anchored_end = anchored_end
    desc.negated = negated
    desc.case_insensitive = case_insensitive
    return desc, keep


def _py_ascii_lower(b: bytes) -> bytes:
    return bytes((c | 0x20) if (65 <= c <= 90) else c for c in b)


def _py_like(val: bytes, pattern: str, *, negated: bool = False, ci: bool = False) -> bool:
    v = _py_ascii_lower(val) if ci else val
    p = _py_ascii_lower(pattern.encode("utf-8")) if ci else pattern.encode("utf-8")
    parts = [b"^"]
    for b in p:
        if b == ord("%"):
            parts.append(b".*")
        elif b == ord("_"):
            parts.append(b".")
        else:
            parts.append(re.escape(bytes([b])))
    parts.append(b"$")
    m = re.match(b"".join(parts), v, flags=re.DOTALL) is not None
    return (not m) if negated else m


def _py_substr_utf8(s: str, start_pos: int, slice_len: int) -> str:
    n = len(s)
    if n == 0 or slice_len == 0:
        return ""
    start0 = (start_pos - 1) if start_pos >= 0 else (n + start_pos)
    end0 = n if slice_len < 0 else (start0 + slice_len)
    s0 = max(0, min(n, start0))
    e0 = max(0, min(n, end0))
    return "" if e0 <= s0 else s[s0:e0]


def _py_duckdb_substr_dyn(s: str, start_pos: int, slice_len: int | None) -> str:
    """Exact DuckDB substring(s, start[, len]) including negative length."""
    n = len(s)
    if slice_len is None:
        return _py_substr_utf8(s, start_pos, -1)
    if slice_len == 0 or n == 0:
        return ""
    start0 = (start_pos - 1) if start_pos >= 0 else (n + start_pos)
    if slice_len < 0:
        end0 = start0
        start0 = start0 + slice_len
    else:
        end0 = start0 + slice_len
    s0 = max(0, min(n, start0))
    e0 = max(0, min(n, end0))
    return "" if e0 <= s0 else s[s0:e0]


def _py_left(s: str, n_arg: int) -> str:
    n = len(s)
    if n_arg >= 0:
        return s[: min(n, n_arg)]
    keep = n + n_arg
    return "" if keep <= 0 else s[:keep]


def _py_right(s: str, n_arg: int) -> str:
    n = len(s)
    if n_arg >= 0:
        return "" if n_arg == 0 else s[max(0, n - n_arg) :]
    drop = -n_arg
    return "" if drop >= n else s[drop:]


@pytest.fixture(scope="module")
def engine_lib():
    if not ENGINE_LIB.is_file():
        pytest.skip(f"libtenzza_engine.so not built at {ENGINE_LIB}")
    lib = ctypes.CDLL(str(ENGINE_LIB))
    lib.tenzza_string_eval_flat.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
        ctypes.POINTER(TenzzaLikePatternDesc),
        ctypes.POINTER(TenzzaStringSliceDesc),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_string_eval_flat.restype = ctypes.c_int32

    lib.tenzza_string_eval_pred_bitmask.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.POINTER(TenzzaStringOpDesc),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_int32,
    ]
    lib.tenzza_string_eval_pred_bitmask.restype = ctypes.c_int32

    lib.tenzza_string_radix257_keys.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tenzza_string_radix257_keys.restype = ctypes.c_int32

    lib.tenzza_string_radix257_compare.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tenzza_string_radix257_compare.restype = ctypes.c_int32

    lib.tenzza_string_concat.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_string_concat.restype = ctypes.c_int32
    return lib


@pytest.fixture()
def gpu(engine_lib):
    rt = GpuRuntime(engine_lib)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


def _eval_flat_bool(
    lib, gpu: GpuRuntime, src: TenzzaColumnView, op_kind: int, desc: TenzzaLikePatternDesc
) -> tuple[np.ndarray, np.ndarray]:
    n = int(src.row_count)
    d_out = gpu.alloc(max(1, n), fill_byte=0xA5)
    nw = (n + 63) // 64
    d_vb = gpu.alloc(max(1, nw * 8), fill_byte=0) if n > 0 else None
    dst = _make_view(dtype=TENZZA_DTYPE_BOOL, row_count=n, data=d_out, valid_bits=d_vb, byte_count=n)
    rc = lib.tenzza_string_eval_flat(ctypes.byref(src), op_kind, ctypes.byref(desc), None, ctypes.byref(dst), 0)
    assert rc == TENZZA_STRING_OK
    vals = gpu.download(d_out, n, np.uint8) if n > 0 else np.zeros(0, dtype=np.uint8)
    valid = _unpack_bits(gpu.download(d_vb, nw, np.uint64), n) if (d_vb and n > 0) else np.ones(n, dtype=np.bool_)
    return vals, valid


def _eval_flat_varchar(
    lib,
    gpu: GpuRuntime,
    src: TenzzaColumnView,
    op_kind: int,
    *,
    desc: TenzzaLikePatternDesc | None = None,
    slice_desc: TenzzaStringSliceDesc | None = None,
    max_bytes: int | None = None,
) -> list[bytes | None]:
    n = int(src.row_count)
    cap = max(1, max_bytes if max_bytes is not None else max(1, int(src.byte_count) + 64))
    d_chars = gpu.alloc(cap, fill_byte=0xCC)
    d_off = gpu.alloc((n + 1) * 4, fill_byte=0)
    nw = (n + 63) // 64
    d_vb = gpu.alloc(max(1, nw * 8), fill_byte=0) if n > 0 else None
    dst = _make_view(dtype=TENZZA_DTYPE_VARCHAR, row_count=n, data=d_chars, offsets=d_off, valid_bits=d_vb, byte_count=cap)
    rc = lib.tenzza_string_eval_flat(
        ctypes.byref(src),
        op_kind,
        ctypes.byref(desc) if desc is not None else None,
        ctypes.byref(slice_desc) if slice_desc is not None else None,
        ctypes.byref(dst),
        0,
    )
    assert rc == TENZZA_STRING_OK
    offs = gpu.download(d_off, n + 1, np.uint32)
    tb = int(dst.byte_count)
    assert int(offs[0]) == 0 and int(offs[n]) == tb
    raw = gpu.download(d_chars, tb, np.uint8).tobytes() if tb > 0 else b""
    valid = _unpack_bits(gpu.download(d_vb, nw, np.uint64), n) if (d_vb and n > 0) else np.ones(n, dtype=np.bool_)
    return [None if not bool(valid[i]) else raw[int(offs[i]) : int(offs[i + 1])] for i in range(n)]


def _free_dynamic_out(gpu: GpuRuntime, v: TenzzaColumnView) -> None:
    for ptr in (v.d_data, v.d_offs, v.d_lens, v.d_valid_bits):
        if ptr:
            gpu.free(int(ptr))


# ---------------------------------------------------------------------------
# 1. Unaligned uint4 SWAR Flat Scanner & Bitmask (Memcheck-Critical)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_misalign", [0, 1, 3, 7, 15])
@pytest.mark.parametrize("tail_len", [1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65])
def test_swar_unaligned_base_and_tail_memcheck(engine_lib, gpu, base_misalign, tail_len):
    """Test unaligned uint4 bases (+0..+15) and exact short/odd buffer tails for memcheck safety."""
    base = b"a" * max(0, tail_len - 4) + (b"XyZ!"[: min(4, tail_len)])
    assert len(base) == tail_len
    rows: list[bytes | None] = [base]
    src, valid = _upload_varchar(gpu, rows, with_lengths=True, base_misalign=base_misalign)

    for needle, ci in [(b"XyZ!", 0), (b"xyz!", 1), (b"Z", 0), (b"a", 0), (b"NOPE", 0)]:
        desc, _keep = _make_lit_desc(needle, case_insensitive=ci, set_single_segment=True)
        got_b, got_v = _eval_flat_bool(engine_lib, gpu, src, TENZZA_STR_OP_CONTAINS, desc)
        exp = (_py_ascii_lower(needle) in _py_ascii_lower(base)) if ci else (needle in base)
        assert bool(got_v[0]) is True
        assert bool(got_b[0]) == exp

        op = TenzzaStringOpDesc(op_kind=TENZZA_STR_OP_CONTAINS, pattern=ctypes.pointer(desc))
        d_mask = gpu.alloc(8, fill_byte=0xFF)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ctypes.byref(op), 1, None, ctypes.c_void_p(d_mask), MASK_FLAG_OVERWRITE, 0
        )
        assert rc == TENZZA_STRING_OK
        mw = gpu.download(d_mask, 1, np.uint64)
        _assert_trailing_bits_zero(mw, 1)
        assert bool(_unpack_bits(mw, 1)[0]) == exp


@pytest.mark.parametrize("with_lengths", [True, False])
@pytest.mark.parametrize("gap_after_each", [0, 3])
def test_swar_multitile_cross_row_and_gapped_spans(engine_lib, gpu, with_lengths, gap_after_each):
    """Multi-tile (>90 KB) SWAR flat scan: cross-row boundary traps, NULL/empty, ILIKE, negation, gaps."""
    rows: list[bytes | None] = [
        b"prefix_tok",
        b"en_suffix",  # cross-row trap: "tok" + "en_" = "token_" across rows 0 & 1!
        b"",
        None,
        b"exact_TOKEN_hit_here",
        b"a" * 300 + b"ToKeN_" + b"b" * 300,
    ]
    # Expand past 96 KB (3+ CTA tiles of 32 KB) with mixed short/long/empty/NULL rows.
    for i in range(900):
        if i % 37 == 0:
            rows.append(None)
        elif i % 29 == 0:
            rows.append(b"")
        elif i % 13 == 0:
            rows.append(f"row_{i}_prefix_token_mid_{i:04d}_".encode("ascii") + b"z" * (i % 97))
        elif i % 17 == 0:
            rows.append(f"ROW_{i}_MIXED_ToKeN_HIT_".encode("ascii") + b"Q" * (40 + (i % 80)))
        else:
            # Deliberate cross-row boundary trap on consecutive rows
            rows.append(b"abc_tok" if (i % 2 == 0) else b"en_def_" + b"m" * (50 + (i % 70)))

    src, valid = _upload_varchar(
        gpu, rows, with_lengths=with_lengths, base_misalign=5, gap_after_each=gap_after_each
    )
    n = len(rows)
    nw = (n + 63) // 64

    cases = [
        (TENZZA_STR_OP_CONTAINS, b"token_", 0, 0),
        (TENZZA_STR_OP_CONTAINS, b"token_", 1, 0),
        (TENZZA_STR_OP_CONTAINS, b"ToKeN_", 0, 1),
        (TENZZA_STR_OP_CONTAINS, b"ToKeN_", 1, 1),
        (TENZZA_STR_OP_CONTAINS, b"XXX", 0, 0),  # gap sentinel must NEVER match!
        (TENZZA_STR_OP_CONTAINS, b"z" * 40, 0, 0),
    ]
    for op_kind, needle, neg, ci in cases:
        desc, _keep = _make_lit_desc(needle, negated=neg, case_insensitive=ci, set_single_segment=True)
        got_b, got_v = _eval_flat_bool(engine_lib, gpu, src, op_kind, desc)
        np.testing.assert_array_equal(got_v, valid)

        op = TenzzaStringOpDesc(op_kind=op_kind, pattern=ctypes.pointer(desc))
        d_mask = gpu.alloc(nw * 8, fill_byte=0xFF)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ctypes.byref(op), 1, None, ctypes.c_void_p(d_mask), MASK_FLAG_OVERWRITE, 0
        )
        assert rc == TENZZA_STRING_OK
        mw = gpu.download(d_mask, nw, np.uint64)
        _assert_trailing_bits_zero(mw, n)
        got_m = _unpack_bits(mw, n)

        for i, item in enumerate(rows):
            if item is None:
                assert bool(got_m[i]) is False
                continue
            hit = (_py_ascii_lower(needle) in _py_ascii_lower(item)) if ci else (needle in item)
            exp = (not hit) if neg else hit
            assert bool(got_b[i]) == exp, f"eval_flat mismatch row={i} needle={needle!r} neg={neg} ci={ci}"
            assert bool(got_m[i]) == exp, f"bitmask mismatch row={i} needle={needle!r} neg={neg} ci={ci}"


# ---------------------------------------------------------------------------
# 2. Warp-Cooperative Multi-Segment LIKE on Long Strings (>=256B..4096B)
# ---------------------------------------------------------------------------


def test_warp_coop_long_string_multi_segment_like(engine_lib, gpu):
    """Exercise WarpCoopMatchMultiSegLikeDev with mixed short & 256B..4096B strings."""
    rows: list[bytes | None] = [
        None,
        b"",
        b"short_alpha_beta_gamma_end",
        b"A" * 300 + b"alpha" + b"B" * 400 + b"beta" + b"C" * 500 + b"gamma" + b"D" * 100,
        b"A" * 300 + b"alpha" + b"B" * 400 + b"gamma" + b"C" * 500 + b"beta" + b"D" * 100,
        b"alpha" + b"x" * 2048 + b"beta" + b"y" * 1500 + b"gamma",
        b"ALPHA" + b"x" * 600 + b"BeTa" + b"y" * 600 + b"GaMmA",
        b"alpha" + b"x" * 900 + b"beta" + b"y" * 900 + b"gamma_extra",
        b"head_alpha_" + b"q" * 512 + b"_beta_" + b"r" * 512 + b"_gamma",
    ]
    # Add 260 rows mixing lengths 0..3500 so warp blocks hold both short and long rows.
    for i in range(260):
        if i % 19 == 0:
            rows.append(None)
        elif i % 3 == 0:
            pad = b"p" * (260 + (i * 17) % 3000)
            mid = b"beta" if (i % 6 == 0) else b"bEta"
            rows.append(b"alpha" + pad + mid + b"z" * 40 + b"gamma")
        else:
            rows.append(f"short_{i}_alpha_beta".encode("ascii"))

    src, valid = _upload_varchar(gpu, rows, with_lengths=True)
    patterns = [
        ("%alpha%beta%gamma%", 0, 0),
        ("%alpha%beta%gamma%", 1, 0),
        ("%alpha%beta%gamma%", 0, 1),
        ("alpha%beta%gamma", 0, 0),
        ("alpha%beta%gamma", 0, 1),
        ("alpha%beta%gamma", 1, 1),
    ]
    for pat, neg, ci in patterns:
        desc, _keep = _make_like_desc(pat, negated=neg, case_insensitive=ci)
        got_b, got_v = _eval_flat_bool(engine_lib, gpu, src, TENZZA_STR_OP_LIKE_MULTI_PERCENT, desc)
        np.testing.assert_array_equal(got_v, valid)
        for i, item in enumerate(rows):
            if item is None:
                continue
            exp = _py_like(item, pat, negated=bool(neg), ci=bool(ci))
            assert bool(got_b[i]) == exp, f"row={i} pat={pat!r} neg={neg} ci={ci}"


# ---------------------------------------------------------------------------
# 3. Wave Ballot Bitmask Packing, Non-64 Tails, Output Modes, Aliasing & O(1) Empty
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 7, 63, 64, 65, 127, 129, 255, 257, 513])
def test_bitmask_non64_tails_modes_and_aliasing(engine_lib, gpu, n):
    """Verify ROCm-portable wave ballot packing, zeroed trailing bits, Overwrite/Intersect/Union, and aliasing."""
    rows: list[bytes | None] = []
    for i in range(n):
        r = i % 7
        if r == 0:
            rows.append(None)
        elif r == 1:
            rows.append(b"")
        elif r == 2:
            rows.append(b"hit_alpha_1")
        elif r == 3:
            rows.append(b"hit_beta_2")
        elif r == 4:
            rows.append(b"hit_alpha_beta_3")
        elif r == 5:
            rows.append(b"plain_row")
        else:
            rows.append(b"HIT_ALPHA_UPPER")

    src, _ = _upload_varchar(gpu, rows, with_lengths=True)
    nw = (n + 63) // 64
    in_bools = np.array([(i % 3 != 0) for i in range(n)], dtype=np.bool_)
    init_bools = np.array([(i % 5 == 0) for i in range(n)], dtype=np.bool_)
    in_words = _pack_bits(in_bools)
    init_words = _pack_bits(init_bools)
    d_in = gpu.upload(in_words)

    d1, _k1 = _make_lit_desc(b"alpha", set_single_segment=True)
    d2, _k2 = _make_lit_desc(b"beta", set_single_segment=True)
    d1_ci, _k3 = _make_lit_desc(b"alpha", case_insensitive=1, set_single_segment=True)
    d1_neg, _k4 = _make_lit_desc(b"alpha", negated=1, set_single_segment=True)

    # Single-op SWAR path: Overwrite, Intersect, Union, Negated, CI, and in-place d_in == d_out!
    for desc, neg, ci in [(d1, False, False), (d1_ci, False, True), (d1_neg, True, False)]:
        op = TenzzaStringOpDesc(op_kind=TENZZA_STR_OP_CONTAINS, pattern=ctypes.pointer(desc))
        exp_raw = np.array(
            [
                False
                if s is None
                else ((not ((b"alpha" in (_py_ascii_lower(s) if ci else s)))) if neg else (b"alpha" in (_py_ascii_lower(s) if ci else s)))
                for s in rows
            ],
            dtype=np.bool_,
        )
        # Overwrite with poisoned tail bits
        d_out = gpu.alloc(nw * 8, fill_byte=0xFF)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ctypes.byref(op), 1, ctypes.c_void_p(d_in), ctypes.c_void_p(d_out), MASK_FLAG_OVERWRITE, 0
        )
        assert rc == TENZZA_STRING_OK
        w = gpu.download(d_out, nw, np.uint64)
        _assert_trailing_bits_zero(w, n)
        np.testing.assert_array_equal(_unpack_bits(w, n), exp_raw & in_bools)

        # In-place aliasing: d_in_mask == d_out_mask under Overwrite!
        d_alias = gpu.upload(in_words)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ctypes.byref(op), 1, ctypes.c_void_p(d_alias), ctypes.c_void_p(d_alias), MASK_FLAG_OVERWRITE, 0
        )
        assert rc == TENZZA_STRING_OK
        wa = gpu.download(d_alias, nw, np.uint64)
        _assert_trailing_bits_zero(wa, n)
        np.testing.assert_array_equal(_unpack_bits(wa, n), exp_raw & in_bools)

        # Intersect
        d_inter = gpu.upload(init_words)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ctypes.byref(op), 1, ctypes.c_void_p(d_in), ctypes.c_void_p(d_inter), MASK_FLAG_INTERSECT, 0
        )
        assert rc == TENZZA_STRING_OK
        wi = gpu.download(d_inter, nw, np.uint64)
        _assert_trailing_bits_zero(wi, n)
        np.testing.assert_array_equal(_unpack_bits(wi, n), init_bools & exp_raw & in_bools)

        # Union
        d_uni = gpu.upload(init_words)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ctypes.byref(op), 1, ctypes.c_void_p(d_in), ctypes.c_void_p(d_uni), MASK_FLAG_UNION_OUT, 0
        )
        assert rc == TENZZA_STRING_OK
        wu = gpu.download(d_uni, nw, np.uint64)
        _assert_trailing_bits_zero(wu, n)
        np.testing.assert_array_equal(_unpack_bits(wu, n), init_bools | (exp_raw & in_bools))

    # Multi-op conjunction (AND) and disjunction (OR) via FlatMaskPredBitmaskKernel wave ballot!
    ops2 = (TenzzaStringOpDesc * 2)(
        TenzzaStringOpDesc(op_kind=TENZZA_STR_OP_CONTAINS, pattern=ctypes.pointer(d1)),
        TenzzaStringOpDesc(op_kind=TENZZA_STR_OP_CONTAINS, pattern=ctypes.pointer(d2)),
    )
    exp_a = np.array([False if s is None else (b"alpha" in s) for s in rows], dtype=np.bool_)
    exp_b = np.array([False if s is None else (b"beta" in s) for s in rows], dtype=np.bool_)
    for flags, exp in [
        (MASK_FLAG_OVERWRITE, exp_a & exp_b & in_bools),
        (MASK_FLAG_DISJUNCTIVE, (exp_a | exp_b) & in_bools),
    ]:
        d_out = gpu.alloc(nw * 8, fill_byte=0xFF)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ops2, 2, ctypes.c_void_p(d_in), ctypes.c_void_p(d_out), flags, 0
        )
        assert rc == TENZZA_STRING_OK
        w = gpu.download(d_out, nw, np.uint64)
        _assert_trailing_bits_zero(w, n)
        np.testing.assert_array_equal(_unpack_bits(w, n), exp)


@pytest.mark.parametrize("n", [1, 63, 65, 130])
def test_o1_empty_string_predicates_flat_and_bitmask(engine_lib, gpu, n):
    """Verify O(1) length-only empty-string predicates (NULL vs '' vs non-empty)."""
    rows: list[bytes | None] = [None if i % 4 == 0 else (b"" if i % 4 == 1 else f"v{i}".encode()) for i in range(n)]
    src, valid = _upload_varchar(gpu, rows, with_lengths=True)
    nw = (n + 63) // 64
    empty_desc, _ke = _make_lit_desc(b"")
    pct_desc, _kp = _make_like_desc("%")
    eq_like_desc, _kl = _make_like_desc("")
    not_pct_desc, _knp = _make_like_desc("%", negated=1)
    not_eq_like_desc, _knl = _make_like_desc("", negated=1)

    # Multi-segment empty LIKE_MULTI_PERCENT (num_segments=2, seg_lengths={0,0}, anchored both):
    # represents '%' (matches all non-NULL strings, NOT just len == 0).
    multi_empty_desc = TenzzaLikePatternDesc()
    multi_empty_desc.num_segments = 2
    multi_empty_desc.seg_offsets[0] = 0
    multi_empty_desc.seg_lengths[0] = 0
    multi_empty_desc.seg_offsets[1] = 0
    multi_empty_desc.seg_lengths[1] = 0
    multi_empty_desc.anchored_start = 1
    multi_empty_desc.anchored_end = 1
    multi_empty_desc.negated = 0

    not_multi_empty_desc = TenzzaLikePatternDesc()
    not_multi_empty_desc.num_segments = 2
    not_multi_empty_desc.seg_offsets[0] = 0
    not_multi_empty_desc.seg_lengths[0] = 0
    not_multi_empty_desc.seg_offsets[1] = 0
    not_multi_empty_desc.seg_lengths[1] = 0
    not_multi_empty_desc.anchored_start = 1
    not_multi_empty_desc.anchored_end = 1
    not_multi_empty_desc.negated = 1

    specs = [
        (TENZZA_STR_OP_EQ, empty_desc, lambda b: len(b) == 0),
        (TENZZA_STR_OP_NEQ, empty_desc, lambda b: len(b) != 0),
        (TENZZA_STR_OP_LT, empty_desc, lambda b: b < b""),
        (TENZZA_STR_OP_LE, empty_desc, lambda b: b <= b""),
        (TENZZA_STR_OP_GT, empty_desc, lambda b: b > b""),
        (TENZZA_STR_OP_GE, empty_desc, lambda b: b >= b""),
        (TENZZA_STR_OP_PREFIX, empty_desc, lambda b: True),
        (TENZZA_STR_OP_SUFFIX, empty_desc, lambda b: True),
        (TENZZA_STR_OP_CONTAINS, empty_desc, lambda b: True),
        (TENZZA_STR_OP_LIKE_MULTI_PERCENT, eq_like_desc, lambda b: len(b) == 0),
        (TENZZA_STR_OP_LIKE_MULTI_PERCENT, not_eq_like_desc, lambda b: len(b) != 0),
        (TENZZA_STR_OP_LIKE_MULTI_PERCENT, pct_desc, lambda b: True),
        (TENZZA_STR_OP_LIKE_MULTI_PERCENT, not_pct_desc, lambda b: False),
        (TENZZA_STR_OP_LIKE_MULTI_PERCENT, multi_empty_desc, lambda b: True),
        (TENZZA_STR_OP_LIKE_MULTI_PERCENT, not_multi_empty_desc, lambda b: False),
    ]
    for op_kind, desc, fn in specs:
        got_b, got_v = _eval_flat_bool(engine_lib, gpu, src, op_kind, desc)
        np.testing.assert_array_equal(got_v, valid)

        op = TenzzaStringOpDesc(op_kind=op_kind, pattern=ctypes.pointer(desc))
        d_out = gpu.alloc(nw * 8, fill_byte=0xFF)
        rc = engine_lib.tenzza_string_eval_pred_bitmask(
            ctypes.byref(src), ctypes.byref(op), 1, None, ctypes.c_void_p(d_out), MASK_FLAG_OVERWRITE, 0
        )
        assert rc == TENZZA_STRING_OK
        w = gpu.download(d_out, nw, np.uint64)
        _assert_trailing_bits_zero(w, n)
        got_m = _unpack_bits(w, n)
        for i, s in enumerate(rows):
            if s is None:
                assert bool(got_m[i]) is False
            else:
                exp = fn(s)
                assert bool(got_b[i]) == exp, f"flat empty pred op={op_kind} row={i}"
                assert bool(got_m[i]) == exp, f"bitmask empty pred op={op_kind} row={i}"


# ---------------------------------------------------------------------------
# 4. 64-Bit Word + bswap64 Comparisons, Radix257 & ReadU64Le Hash64
# ---------------------------------------------------------------------------


def test_word64_bswap_comparisons_radix257_and_hash64(engine_lib, gpu):
    """Test 64-bit word + bswap64 lex order, embedded NUL, high bytes, Radix257 & Hash64."""
    probe = b"01234567abcdefgh\x00\x7f\x80\xffXYZ0123456789"
    rows: list[bytes | None] = [
        None,
        b"",
        b"\x00",
        b"\x00\x00\x00\x00\x00\x00\x00\x00",
        b"\x00\x00\x00\x00\x00\x00\x00\x01",
        b"01234567",
        b"01234567abcdefgg",
        b"01234567abcdefgh",
        b"01234567abcdefgi",
        probe[:-1],
        probe,
        probe + b"\x00",
        probe + b"a",
        b"01234567abcdefgh\x00\x7f\x7f\xffXYZ0123456789",
        b"01234567abcdefgh\x00\x7f\x81\xffXYZ0123456789",
        b"01234567abcdefgh\x00\x80\x80\xffXYZ0123456789",
        b"\xff" * 8 + b"\x00" + b"\xff" * 17,
        b"\xff" * 8 + b"\x01" + b"\x00" * 17,
        b"01234567abcdefgh\x00\x7f\x80\xffXYZ0123456788",
        b"01234567abcdefgh\x00\x7f\x80\xffXYZ012345678:",
    ]
    src, valid = _upload_varchar(gpu, rows, with_lengths=True, base_misalign=3)
    desc, _kp = _make_lit_desc(probe)
    for op_kind, cmp_fn in [
        (TENZZA_STR_OP_EQ, lambda a, b: a == b),
        (TENZZA_STR_OP_NEQ, lambda a, b: a != b),
        (TENZZA_STR_OP_LT, lambda a, b: a < b),
        (TENZZA_STR_OP_LE, lambda a, b: a <= b),
        (TENZZA_STR_OP_GT, lambda a, b: a > b),
        (TENZZA_STR_OP_GE, lambda a, b: a >= b),
        (TENZZA_STR_OP_PREFIX, lambda a, b: a.startswith(b)),
        (TENZZA_STR_OP_SUFFIX, lambda a, b: a.endswith(b)),
    ]:
        got_b, got_v = _eval_flat_bool(engine_lib, gpu, src, op_kind, desc)
        np.testing.assert_array_equal(got_v, valid)
        for i, s in enumerate(rows):
            if s is not None:
                assert bool(got_b[i]) == cmp_fn(s, probe), f"op={op_kind} row={i}"

    # Radix-257 EncodePrefix64 & CompareStringsExact across all pairs
    n = len(rows)
    d_r257 = gpu.alloc(n * 8)
    d_pfx64 = gpu.alloc(n * 8)
    h_exact = ctypes.c_uint8(0)
    rc = engine_lib.tenzza_string_radix257_keys(
        ctypes.byref(src), 0, ctypes.c_void_p(d_r257), ctypes.c_void_p(d_pfx64), ctypes.byref(h_exact), 0
    )
    assert rc == TENZZA_STRING_OK
    assert h_exact.value == 0
    got_pfx = gpu.download(d_pfx64, n, np.uint64)
    for i, s in enumerate(rows):
        if s is None:
            assert int(got_pfx[i]) == 0
        else:
            exp_pfx = 0
            for k in range(min(8, len(s))):
                exp_pfx |= s[k] << (56 - 8 * k)
            assert int(got_pfx[i]) == exp_pfx, f"Prefix64 mismatch row={i}"

    pairs_a, pairs_b = [], []
    for i in range(n):
        for j in range(n):
            pairs_a.append(i)
            pairs_b.append(j)
    d_pa = gpu.upload(np.array(pairs_a, dtype=np.uint32))
    d_pb = gpu.upload(np.array(pairs_b, dtype=np.uint32))
    d_cmp = gpu.alloc(len(pairs_a))
    rc = engine_lib.tenzza_string_radix257_compare(
        ctypes.byref(src), ctypes.c_void_p(d_pa), ctypes.c_void_p(d_pb), len(pairs_a), 0, ctypes.c_void_p(d_cmp), 0
    )
    assert rc == TENZZA_STRING_OK
    got_cmp = gpu.download(d_cmp, len(pairs_a), np.int8)
    for idx, (ia, ib) in enumerate(zip(pairs_a, pairs_b)):
        a, b = rows[ia], rows[ib]
        if a is None and b is None:
            exp = 0
        elif a is None:
            exp = -1
        elif b is None:
            exp = 1
        else:
            exp = -1 if a < b else (1 if a > b else 0)
        assert int(got_cmp[idx]) == exp, f"radix compare mismatch ({ia}, {ib})"

    # Hash64 consistency across base alignments (ReadU64Le unaligned parity)
    src_aligned, _ = _upload_varchar(gpu, rows, with_lengths=True, base_misalign=0)
    hashes = []
    for v_in in (src_aligned, src):
        d_h = gpu.alloc(n * 8)
        d_vb = gpu.alloc(((n + 63) // 64) * 8)
        dst_h = _make_view(dtype=TENZZA_DTYPE_U64, row_count=n, data=d_h, valid_bits=d_vb, byte_count=n * 8)
        rc = engine_lib.tenzza_string_eval_flat(ctypes.byref(v_in), TENZZA_STR_OP_HASH64, None, None, ctypes.byref(dst_h), 0)
        assert rc == TENZZA_STRING_OK
        hashes.append(gpu.download(d_h, n, np.uint64))
    np.testing.assert_array_equal(hashes[0], hashes[1])
    non_null_h = [int(hashes[0][i]) for i, s in enumerate(rows) if s is not None]
    assert len(set(non_null_h)) == len(non_null_h), "Unexpected Hash64 collision on distinct test strings"


# ---------------------------------------------------------------------------
# 5. CTA-Tiled Merge-Path Bulk Copy + 64-Bit SWAR UTF-8 Slice / Length
# ---------------------------------------------------------------------------


def test_swar_utf8_alignment_and_cta_merge_path_regimes(engine_lib, gpu):
    """Test 64-bit SWAR UTF-8 forward/reverse slicing across offsets 0..7 and all CTA copy regimes."""
    # Part A: UTF-8 multi-byte chars straddling every 8-byte offset 0..7
    utf8_rows: list[str | None] = [None, "", "a", "é", "中", "🚀"]
    for pad_len in range(16):
        prefix = "a" * pad_len
        utf8_rows.append(prefix + "é中🚀z" + "b" * 12 + "日本語🎉" + "c" * 9)
        utf8_rows.append(prefix + "Жéüñ" * 4 + "世界🌍" * 3)

    # Part B: All 4 CTA-tiled merge-path copy regimes in CopySpansByteCoalescedKernel:
    # (1) Single huge >20 KB row spanning multiple 8 KB CTA tiles
    utf8_rows.append("HUGE_" + ("abcdefghij" * 2100) + "_END")
    # (2) <64 medium/large rows (~300B each)
    for i in range(40):
        utf8_rows.append(f"med_{i:02d}_" + ("xyé中" * 45) + f"_{i:02d}")
    # (3) 64..512 mixed short & >=256B long rows
    for i in range(160):
        if i % 11 == 0:
            utf8_rows.append(None)
        elif i % 13 == 0:
            utf8_rows.append("")
        elif i % 5 == 0:
            utf8_rows.append("LONG_" + ("0123456789abcdef" * 20) + f"_{i}")
        else:
            utf8_rows.append(f"s{i}é")
    # (4) >512 ultra-short 1..4B rows packed into a single 8 KB tile (tests >512 batching)
    for i in range(900):
        if i % 23 == 0:
            utf8_rows.append(None)
        elif i % 17 == 0:
            utf8_rows.append("")
        else:
            utf8_rows.append(("x", "ab", "é", "中", "🚀")[i % 5])

    src, valid = _upload_varchar(gpu, utf8_rows, with_lengths=True, base_misalign=3)
    n = len(utf8_rows)
    nw = (n + 63) // 64

    # LENGTH_UTF8 & STRLEN_BYTES
    for op_kind, fn in [
        (TENZZA_STR_OP_LENGTH_UTF8, lambda s: len(s)),
        (TENZZA_STR_OP_STRLEN_BYTES, lambda s: len(s.encode("utf-8"))),
    ]:
        d_out = gpu.alloc(n * 8)
        d_vb = gpu.alloc(nw * 8)
        dst = _make_view(dtype=TENZZA_DTYPE_I64, row_count=n, data=d_out, valid_bits=d_vb, byte_count=n * 8)
        rc = engine_lib.tenzza_string_eval_flat(ctypes.byref(src), op_kind, None, None, ctypes.byref(dst), 0)
        assert rc == TENZZA_STRING_OK
        got = gpu.download(d_out, n, np.int64)
        got_v = _unpack_bits(gpu.download(d_vb, nw, np.uint64), n)
        np.testing.assert_array_equal(got_v, valid)
        for i, s in enumerate(utf8_rows):
            if s is not None:
                assert int(got[i]) == fn(s), f"len op={op_kind} row={i}"

    # SUBSTRING_UTF8: positive, 0, negative start_pos, to-end & bounded slice_len
    total_src_bytes = int(src.byte_count) + 64
    for sp, sl in [(1, -1), (2, 10), (0, 5), (9, 7), (-1, 1), (-6, 4), (-12, -1), (-25, 15), (1000, 50)]:
        sd = TenzzaStringSliceDesc(start_pos=sp, slice_len=sl, is_utf8=1, collation_is_non_binary=0)
        got = _eval_flat_varchar(engine_lib, gpu, src, TENZZA_STR_OP_SUBSTRING_UTF8, slice_desc=sd, max_bytes=total_src_bytes)
        for i, s in enumerate(utf8_rows):
            exp = None if s is None else _py_substr_utf8(s, sp, sl).encode("utf-8")
            assert got[i] == exp, f"SUBSTRING({sp},{sl}) mismatch row={i}"

    # LEFT_UTF8 & RIGHT_UTF8 (positive, zero, negative)
    for op_kind, py_fn in [(TENZZA_STR_OP_LEFT_UTF8, _py_left), (TENZZA_STR_OP_RIGHT_UTF8, _py_right)]:
        for cnt in [0, 1, 7, 8, 9, 19, -1, -7, -8, -9, -100]:
            sd = TenzzaStringSliceDesc(start_pos=1, slice_len=cnt, is_utf8=1, collation_is_non_binary=0)
            got = _eval_flat_varchar(engine_lib, gpu, src, op_kind, slice_desc=sd, max_bytes=total_src_bytes)
            for i, s in enumerate(utf8_rows):
                exp = None if s is None else py_fn(s, cnt).encode("utf-8")
                assert got[i] == exp, f"op={op_kind} cnt={cnt} mismatch row={i}"


# ---------------------------------------------------------------------------
# 6. Dynamic 2-Col & Scalar Ops (SWAR FindNeedle / UTF-8 Slice / LIKE_2COL)
# ---------------------------------------------------------------------------


def test_dynamic_2col_and_scalar_swar_ops(engine_lib, gpu):
    """Test dynamic SWAR FindNeedleBytePosDev, UTF-8 SUBSTRING/LEFT/RIGHT, and LIKE_2COL."""
    hays: list[str | None] = [
        None,
        "",
        "hello world café 日本語 🚀🎉 end",
        "aaaaabbbbbcccccdddddeeeeefffff_NEEDLE_tail",
        "a" * 80 + "é中🚀" + "b" * 40 + "target_hit",
        "prefix_100%_escaped_a_b_c",
        "MixedCase_ALPHA_BeTa_GaMmA_1234567890",
        "abcédef中ghi🚀jkl",
    ]
    ndls: list[str | None] = [
        "x",
        "",
        "日本語",
        "NEEDLE",
        "target_hit",
        "100%",
        "alpha",
        "🚀",
    ]
    v_hay, _ = _upload_varchar(gpu, hays, with_lengths=True)
    v_ndl, _ = _upload_varchar(gpu, ndls, with_lengths=True)
    n = len(hays)

    # CONTAINS_2COL & STRPOS_2COL
    for mode in (TENZZA_STR_DYN_CONTAINS_2COL, TENZZA_STR_DYN_STRPOS_2COL):
        ins = (TenzzaColumnView * 2)(v_hay, v_ndl)
        dst = TenzzaColumnView()
        rc = engine_lib.tenzza_string_concat(ins, 2, mode, None, 0, 0, ctypes.byref(dst), 0)
        assert rc == TENZZA_STRING_OK
        try:
            nw = (n + 63) // 64
            valid = (
                _unpack_bits(gpu.download(int(dst.d_valid_bits), nw, np.uint64), n)
                if dst.d_valid_bits
                else np.ones(n, dtype=np.bool_)
            )
            if mode == TENZZA_STR_DYN_CONTAINS_2COL:
                got = gpu.download(int(dst.d_data), n, np.uint8)
                for i, (h, nd) in enumerate(zip(hays, ndls)):
                    if h is None or nd is None:
                        assert not bool(valid[i])
                    else:
                        assert bool(valid[i]) and bool(got[i]) == (nd in h)
            else:
                got = gpu.download(int(dst.d_data), n, np.int64)
                for i, (h, nd) in enumerate(zip(hays, ndls)):
                    if h is None or nd is None:
                        assert not bool(valid[i])
                    else:
                        idx = h.find(nd)
                        exp = (idx + 1) if idx >= 0 else 0
                        assert bool(valid[i]) and int(got[i]) == exp
        finally:
            _free_dynamic_out(gpu, dst)

    # Dynamic SUBSTRING_UTF8 (incl. negative start & negative length!) + LEFT_UTF8 + RIGHT_UTF8
    starts = [1, 1, -5, 10, -15, 0, 12, -3]
    lens = [3, 5, 4, -5, 10, 4, -8, -2]
    v_st = _upload_i64(gpu, starts)
    v_ln = _upload_i64(gpu, lens)
    ins3 = (TenzzaColumnView * 3)(v_hay, v_st, v_ln)
    dst_s = TenzzaColumnView()
    rc = engine_lib.tenzza_string_concat(ins3, 3, TENZZA_STR_DYN_SUBSTRING_UTF8, None, 0, 0, ctypes.byref(dst_s), 0)
    assert rc == TENZZA_STRING_OK
    try:
        offs = gpu.download(int(dst_s.d_offs), n + 1, np.uint32)
        tb = int(dst_s.byte_count)
        raw = gpu.download(int(dst_s.d_data), tb, np.uint8).tobytes() if tb > 0 else b""
        nw = (n + 63) // 64
        valid = (
            _unpack_bits(gpu.download(int(dst_s.d_valid_bits), nw, np.uint64), n)
            if dst_s.d_valid_bits
            else np.ones(n, dtype=np.bool_)
        )
        for i, (h, st, ln) in enumerate(zip(hays, starts, lens)):
            if h is None:
                assert not bool(valid[i])
            else:
                assert bool(valid[i])
                got_s = raw[int(offs[i]) : int(offs[i + 1])].decode("utf-8")
                assert got_s == _py_duckdb_substr_dyn(h, st, ln), f"dyn substr row={i}"
    finally:
        _free_dynamic_out(gpu, dst_s)

    for mode, py_fn in [(TENZZA_STR_DYN_LEFT_UTF8, _py_left), (TENZZA_STR_DYN_RIGHT_UTF8, _py_right)]:
        ins2 = (TenzzaColumnView * 2)(v_hay, v_st)
        dst_lr = TenzzaColumnView()
        rc = engine_lib.tenzza_string_concat(ins2, 2, mode, None, 0, 0, ctypes.byref(dst_lr), 0)
        assert rc == TENZZA_STRING_OK
        try:
            offs = gpu.download(int(dst_lr.d_offs), n + 1, np.uint32)
            tb = int(dst_lr.byte_count)
            raw = gpu.download(int(dst_lr.d_data), tb, np.uint8).tobytes() if tb > 0 else b""
            nw = (n + 63) // 64
            valid = (
                _unpack_bits(gpu.download(int(dst_lr.d_valid_bits), nw, np.uint64), n)
                if dst_lr.d_valid_bits
                else np.ones(n, dtype=np.bool_)
            )
            for i, (h, k) in enumerate(zip(hays, starts)):
                if h is None:
                    assert not bool(valid[i])
                else:
                    assert bool(valid[i])
                    assert raw[int(offs[i]) : int(offs[i + 1])].decode("utf-8") == py_fn(h, k)
        finally:
            _free_dynamic_out(gpu, dst_lr)

    # LIKE_2COL / NOT_LIKE_2COL / ILIKE_2COL / NOT_ILIKE_2COL (exercises SWAR MatchSqlLikeDev)
    pats: list[str | None] = [
        "%",
        "",
        "%café%🚀_ end",
        "%NEEDLE%tail",
        "a%target_hit",
        "%100!%%",
        "%alpha%beta%gamma%",
        "abc_def_ghi_jkl",
    ]
    escs: list[str | None] = ["!", "!", "!", "!", "!", "!", "!", "!"]
    v_pat, _ = _upload_varchar(gpu, pats, with_lengths=True)
    v_esc, _ = _upload_varchar(gpu, escs, with_lengths=True)
    ins_like = (TenzzaColumnView * 3)(v_hay, v_pat, v_esc)
    # Expected for LIKE_2COL (case-sensitive); non-ASCII pattern in ILIKE_2COL must fail closed.
    exp_like = [None, True, True, True, True, True, False, True]
    dst_non_ascii_ilike = TenzzaColumnView()
    rc_na = engine_lib.tenzza_string_concat(
        ins_like, 3, TENZZA_STR_DYN_ILIKE_2COL, None, 0, 0, ctypes.byref(dst_non_ascii_ilike), 0
    )
    _free_dynamic_out(gpu, dst_non_ascii_ilike)
    assert rc_na == TENZZA_STRING_ERR_UNSUPPORTED_OP

    for mode, expected in [(TENZZA_STR_DYN_LIKE_2COL, exp_like), (TENZZA_STR_DYN_NOT_LIKE_2COL, [None if x is None else (not x) for x in exp_like])]:
        dst_l = TenzzaColumnView()
        rc = engine_lib.tenzza_string_concat(ins_like, 3, mode, None, 0, 0, ctypes.byref(dst_l), 0)
        assert rc == TENZZA_STRING_OK
        try:
            got = gpu.download(int(dst_l.d_data), n, np.uint8)
            nw = (n + 63) // 64
            valid = (
                _unpack_bits(gpu.download(int(dst_l.d_valid_bits), nw, np.uint64), n)
                if dst_l.d_valid_bits
                else np.ones(n, dtype=np.bool_)
            )
            for i, e in enumerate(expected):
                if e is None:
                    assert not bool(valid[i])
                else:
                    assert bool(valid[i]) and bool(got[i]) == e, f"like_2col mode={mode} row={i}"
        finally:
            _free_dynamic_out(gpu, dst_l)

    # ASCII-only ILIKE_2COL / NOT_ILIKE_2COL (both hay and pat ASCII; non-ASCII fails closed above)
    ascii_hays: list[str | None] = [
        None,
        "",
        "hello WORLD 0123456789 end",
        "aaaaabbbbbcccccdddddeeeeefffff_NEEDLE_tail",
        "a" * 80 + "_mid_" + "b" * 40 + "target_hit",
        "prefix_100%_escaped_a_b_c",
        "MixedCase_ALPHA_BeTa_GaMmA_1234567890",
        "abc1def2ghi3jkl",
    ]
    ascii_pats = ["%", "", "%world%end", "%needle%TAIL", "a%TARGET_HIT", "%100!%%", "%alpha%beta%gamma%", "ABC_DEF_GHI_JKL"]
    v_ahay, _ = _upload_varchar(gpu, ascii_hays, with_lengths=True)
    v_apat, _ = _upload_varchar(gpu, ascii_pats, with_lengths=True)
    ins_ilike = (TenzzaColumnView * 3)(v_ahay, v_apat, v_esc)
    exp_ascii_ilike = [None, True, True, True, True, True, True, True]
    for mode, expected in [
        (TENZZA_STR_DYN_ILIKE_2COL, exp_ascii_ilike),
        (TENZZA_STR_DYN_NOT_ILIKE_2COL, [None if x is None else (not x) for x in exp_ascii_ilike]),
    ]:
        dst_il = TenzzaColumnView()
        rc = engine_lib.tenzza_string_concat(ins_ilike, 3, mode, None, 0, 0, ctypes.byref(dst_il), 0)
        assert rc == TENZZA_STRING_OK
        try:
            got = gpu.download(int(dst_il.d_data), n, np.uint8)
            nw = (n + 63) // 64
            valid = (
                _unpack_bits(gpu.download(int(dst_il.d_valid_bits), nw, np.uint64), n)
                if dst_il.d_valid_bits
                else np.ones(n, dtype=np.bool_)
            )
            for i, e in enumerate(expected):
                if e is None:
                    assert not bool(valid[i])
                else:
                    assert bool(valid[i]) and bool(got[i]) == e, f"ilike_2col mode={mode} row={i}"
        finally:
            _free_dynamic_out(gpu, dst_il)
