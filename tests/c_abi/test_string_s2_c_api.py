# SPDX-License-Identifier: Apache-2.0
"""Comprehensive zero-LibTorch ctypes tests for String Engine S2 flat byte-stream ops."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import subprocess
import sys

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"

# Status codes from engine/include/tenzza_string_api.h
TENZZA_STRING_OK = 0
TENZZA_STRING_ERR_INVALID_ARG = -1
TENZZA_STRING_ERR_UNSUPPORTED_OP = -2
TENZZA_STRING_ERR_NON_BINARY_COLLATION = -3
TENZZA_STRING_ERR_DEVICE_ALLOC = -4
TENZZA_STRING_ERR_KERNEL_LAUNCH = -5
TENZZA_STRING_ERR_BUFFER_TOO_SMALL = -6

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
TENZZA_STR_OP_HOST_EXTRACT = 13
TENZZA_STR_OP_RADIX257_KEY = 14
TENZZA_STR_OP_PREFIX64_KEY = 15
TENZZA_STR_OP_HASH64 = 16
TENZZA_STR_OP_BLOOM_TOPK_GROUP = 17

# DTypes & storage kinds from engine/include/tenzza_primitives_api.h
TENZZA_DTYPE_I32 = 2
TENZZA_DTYPE_I64 = 3
TENZZA_DTYPE_U32 = 6
TENZZA_DTYPE_U64 = 7
TENZZA_DTYPE_F32 = 8
TENZZA_DTYPE_BOOL = 10
TENZZA_DTYPE_VARCHAR = 11

TENZZA_STORAGE_FLAT = 0
TENZZA_STORAGE_VARCHAR_NATIVE_REF = 2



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
        ("_pad", ctypes.c_uint8 * 4),
    ]


class TenzzaStringSliceDesc(ctypes.Structure):
    _fields_ = [
        ("start_pos", ctypes.c_int64),
        ("slice_len", ctypes.c_int64),
        ("is_utf8", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
    ]


class TenzzaDelimitedCaptureSpec(ctypes.Structure):
    _fields_ = [
        ("num_prefixes", ctypes.c_uint8),
        ("prefix_lens", ctypes.c_uint8 * 4),
        ("prefixes", (ctypes.c_uint8 * 32) * 4),
        ("opt_prefix_len", ctypes.c_uint8),
        ("opt_prefix", ctypes.c_uint8 * 16),
        ("stop_char", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
    ]


def _make_capture_spec(prefixes: list[bytes], opt_prefix: bytes, stop_char: bytes) -> TenzzaDelimitedCaptureSpec:
    spec = TenzzaDelimitedCaptureSpec()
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


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaStringSliceDesc) == 24


from tests.c_abi.engine_mem import EngineGpuMemory as GpuRuntime

def _pack_valid_bits(valid_bools: np.ndarray) -> np.ndarray:
    n = len(valid_bools)
    num_words = (n + 63) // 64
    if num_words == 0:
        return np.zeros(0, dtype=np.uint64)
    padded = np.zeros(num_words * 64, dtype=np.uint8)
    padded[:n] = np.asarray(valid_bools, dtype=np.uint8)
    packed_bytes = np.packbits(padded, bitorder="little")
    return packed_bytes.view(np.uint64).copy()


def _unpack_valid_bits(words: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    bits = np.unpackbits(np.ascontiguousarray(words, dtype=np.uint64).view(np.uint8), bitorder="little")
    return bits[:n].astype(np.bool_)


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


def _upload_varchar(
    gpu: GpuRuntime,
    rows: list[str | bytes | None],
    *,
    with_lengths: bool = True,
    omit_byte_count: bool = False,
    omit_valid_if_all_valid: bool = False,
) -> tuple[TenzzaColumnView, np.ndarray]:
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
    offsets[n] = pos
    raw = b"".join(chunks)
    char_arr = np.frombuffer(raw, dtype=np.uint8).copy()

    d_chars = gpu.upload(char_arr) if pos > 0 else None
    d_off = gpu.upload(offsets) if n > 0 else gpu.alloc(4, fill_byte=0)
    d_len = gpu.upload(lengths) if (with_lengths and n > 0) else None
    has_nulls = int(not bool(np.all(valid)))
    if omit_valid_if_all_valid and has_nulls == 0:
        d_vb = None
    else:
        d_vb = gpu.upload(_pack_valid_bits(valid)) if n > 0 else None

    view = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=n,
        data=d_chars,
        offsets=d_off,
        lengths=d_len,
        valid_bits=d_vb,
        byte_count=0 if omit_byte_count else pos,
        has_nulls=has_nulls,
    )
    return view, valid


def _download_varchar(
    gpu: GpuRuntime,
    dst_v: TenzzaColumnView,
    d_chars: int,
    d_off: int,
    d_vb: int | None,
) -> list[bytes | None]:
    n = int(dst_v.row_count)
    offs = gpu.download(d_off, n + 1, np.uint32)
    total_b = int(dst_v.byte_count)
    assert int(offs[0]) == 0
    assert int(offs[n]) == total_b
    raw = gpu.download(d_chars, total_b, np.uint8).tobytes() if total_b > 0 else b""
    if d_vb is not None and n > 0:
        words = gpu.download(d_vb, (n + 63) // 64, np.uint64)
        valid = _unpack_valid_bits(words, n)
    else:
        valid = np.ones(n, dtype=np.bool_)
    out: list[bytes | None] = []
    for i in range(n):
        if not bool(valid[i]):
            out.append(None)
        else:
            out.append(raw[int(offs[i]) : int(offs[i + 1])])
    return out


def _make_literal_desc(
    literal: str | bytes,
    *,
    wildcard_positions: set[int] | None = None,
    negated: int = 0,
    collation_is_non_binary: int = 0,
    set_single_segment: bool = False,
) -> tuple[TenzzaLikePatternDesc, list[np.ndarray]]:
    raw = literal if isinstance(literal, bytes) else literal.encode("utf-8")
    keep: list[np.ndarray] = []
    pat_arr = np.frombuffer(raw, dtype=np.uint8).copy()
    keep.append(pat_arr)
    desc = TenzzaLikePatternDesc()
    desc.pattern_bytes = int(pat_arr.ctypes.data) if len(raw) > 0 else None
    desc.total_pattern_bytes = len(raw)
    if set_single_segment:
        desc.num_segments = 1
        desc.seg_offsets[0] = 0
        desc.seg_lengths[0] = len(raw)
    else:
        desc.num_segments = 0
    if wildcard_positions is not None:
        wc = np.zeros(len(raw), dtype=np.uint8)
        for idx in wildcard_positions:
            wc[idx] = 1
        keep.append(wc)
        desc.wildcard_mask = int(wc.ctypes.data) if len(raw) > 0 else None
    desc.negated = negated
    desc.collation_is_non_binary = collation_is_non_binary
    return desc, keep


def _make_like_desc(
    pattern: str,
    *,
    negated: int = 0,
    collation_is_non_binary: int = 0,
) -> tuple[TenzzaLikePatternDesc, list[np.ndarray]]:
    """Compile a SQL LIKE pattern with '%' and '_' wildcards into TenzzaLikePatternDesc."""
    anchored_start = 0 if pattern.startswith("%") else 1
    anchored_end = 0 if pattern.endswith("%") else 1
    pieces = [p for p in pattern.split("%") if len(p) > 0]
    assert len(pieces) <= TENZZA_STRING_LIKE_MAX_SEGMENTS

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
    desc.collation_is_non_binary = collation_is_non_binary
    return desc, keep


def _py_like_match(val: bytes, pattern: str, negated: bool = False) -> bool:
    """Exact byte-level SQL LIKE ground truth (binary collation, '_' = single byte)."""
    regex_parts = [b"^"]
    for ch in pattern.encode("utf-8"):
        if ch == ord("%"):
            regex_parts.append(b".*")
        elif ch == ord("_"):
            regex_parts.append(b".")
        else:
            regex_parts.append(re.escape(bytes([ch])))
    regex_parts.append(b"$")
    matched = re.match(b"".join(regex_parts), val, flags=re.DOTALL) is not None
    return (not matched) if negated else matched


def _py_duckdb_substring(s: str, start_pos: int, slice_len: int) -> str:
    n = len(s)
    if n == 0 or slice_len == 0:
        return ""
    start0 = (start_pos - 1) if start_pos >= 0 else (n + start_pos)
    if slice_len < 0:
        end0 = n
    else:
        end0 = start0 + slice_len
    s0 = max(0, min(n, start0))
    e0 = max(0, min(n, end0))
    return "" if e0 <= s0 else s[s0:e0]


def _py_duckdb_byte_slice(b: bytes, start_pos: int, slice_len: int) -> bytes:
    n = len(b)
    if n == 0 or slice_len == 0:
        return b""
    start0 = (start_pos - 1) if start_pos >= 0 else (n + start_pos)
    end0 = n if slice_len < 0 else (start0 + slice_len)
    s0 = max(0, min(n, start0))
    e0 = max(0, min(n, end0))
    return b"" if e0 <= s0 else b[s0:e0]


def _py_host_extract(s: str) -> str:
    m = re.match(r"^https?://(?:www\.)?([^/]+)/.*$", s)
    return m.group(1) if m else s


@pytest.fixture(scope="module")
def s2_lib():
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
    lib.tenzza_string_eval_flat_capture.argtypes = [
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
        ctypes.POINTER(TenzzaLikePatternDesc),
        ctypes.POINTER(TenzzaStringSliceDesc),
        ctypes.POINTER(TenzzaDelimitedCaptureSpec),
        ctypes.POINTER(TenzzaColumnView),
        ctypes.c_int32,
    ]
    lib.tenzza_string_eval_flat_capture.restype = ctypes.c_int32
    return lib


@pytest.fixture()
def gpu(s2_lib):
    rt = GpuRuntime(s2_lib)
    if rt.device_count() <= 0:
        pytest.skip("No GPU device available")
    try:
        yield rt
    finally:
        rt.free_all()


def _eval_bool_op(
    s2_lib,
    gpu: GpuRuntime,
    src_v: TenzzaColumnView,
    op_kind: int,
    desc: TenzzaLikePatternDesc,
    *,
    with_dst_valid: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    n = int(src_v.row_count)
    d_out = gpu.alloc(max(1, n), fill_byte=0xAA)
    out_words = (n + 63) // 64
    d_vb = gpu.alloc(max(1, out_words * 8), fill_byte=0x55) if (with_dst_valid and n > 0) else None
    dst_v = _make_col_view(dtype=TENZZA_DTYPE_BOOL, row_count=0, data=d_out, valid_bits=d_vb)
    rc = s2_lib.tenzza_string_eval_flat(
        ctypes.byref(src_v), op_kind, ctypes.byref(desc), None, ctypes.byref(dst_v), 0
    )
    assert rc == TENZZA_STRING_OK
    assert int(dst_v.row_count) == n
    vals = gpu.download(d_out, n, np.uint8).astype(np.bool_) if n > 0 else np.zeros(0, dtype=np.bool_)
    if d_vb is not None and n > 0:
        words = gpu.download(d_vb, out_words, np.uint64)
        valid = _unpack_valid_bits(words, n)
        # Verify unused tail bits in final word are strictly zeroed.
        rem = n & 63
        if rem != 0:
            assert (int(words[-1]) >> rem) == 0
    else:
        valid = np.ones(n, dtype=np.bool_)
    return vals, valid, int(dst_v.has_nulls)


def test_zero_libtorch_subprocess_isolation():
    """Verify libtenzza_engine.so exposes S2 and executes on GPU with zero LibTorch loaded."""
    if not ENGINE_LIB.is_file():
        pytest.skip(f"libtenzza_engine.so not built at {ENGINE_LIB}")
    probe = "\n".join(
        [
            "import ctypes, sys",
            "from pathlib import Path",
            f"lib = ctypes.CDLL({str(ENGINE_LIB)!r})",
            "fn = lib.tenzza_string_eval_flat",
            "fn.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]",
            "fn.restype = ctypes.c_int32",
            "assert fn(None, 6, None, None, None, 0) == -1",
            "class V(ctypes.Structure):",
            "    _fields_ = [('d',ctypes.c_void_p),('o',ctypes.c_void_p),('l',ctypes.c_void_p),"
            "('v',ctypes.c_void_p),('rc',ctypes.c_uint64),('bc',ctypes.c_uint64),"
            "('dt',ctypes.c_int32),('sk',ctypes.c_int32),('hn',ctypes.c_uint8),"
            "('p1',ctypes.c_uint8*7),('h',ctypes.c_uint64),('tr',ctypes.c_uint64),"
            "('ci',ctypes.c_uint32),('p2',ctypes.c_uint32),('idx',ctypes.c_void_p),('ns',ctypes.c_uint8),('p3',ctypes.c_uint8*7)]",
            "src = V(dt=11, sk=0, rc=0)",
            "dst = V(dt=3, sk=0, rc=0)",
            "rc = fn(ctypes.byref(src), 10, None, None, ctypes.byref(dst), 0)",
            "assert rc == 0",
            "assert 'torch' not in sys.modules",
            "maps = Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace')",
            "assert 'libtorch_cpu.so' not in maps",
            "assert 'libtorch' not in maps",
            "assert 'libtenzza_engine.so' in maps",
        ]
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_mandatory_non_binary_collation_fail_closed(s2_lib, gpu):
    src_v, _ = _upload_varchar(gpu, ["abc", "def"])
    d_bool = gpu.alloc(16)
    dst_bool = _make_col_view(dtype=TENZZA_DTYPE_BOOL, row_count=0, data=d_bool)

    for op_kind in (
        TENZZA_STR_OP_EQ,
        TENZZA_STR_OP_NEQ,
        TENZZA_STR_OP_LT,
        TENZZA_STR_OP_CONTAINS,
        TENZZA_STR_OP_PREFIX,
        TENZZA_STR_OP_SUFFIX,
    ):
        desc, _keep = _make_literal_desc("ab", collation_is_non_binary=1)
        rc = s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v), op_kind, ctypes.byref(desc), None, ctypes.byref(dst_bool), 0
        )
        assert rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION

    like_desc, _keep_l = _make_like_desc("%a%b%", collation_is_non_binary=1)
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v),
            TENZZA_STR_OP_LIKE_MULTI_PERCENT,
            ctypes.byref(like_desc),
            None,
            ctypes.byref(dst_bool),
            0,
        )
        == TENZZA_STRING_ERR_NON_BINARY_COLLATION
    )

    sl = TenzzaStringSliceDesc(start_pos=1, slice_len=2, is_utf8=1, collation_is_non_binary=1)
    d_off = gpu.alloc(16)
    d_chars = gpu.alloc(16)
    dst_str = _make_col_view(dtype=TENZZA_DTYPE_VARCHAR, row_count=0, data=d_chars, offsets=d_off)
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v),
            TENZZA_STR_OP_SUBSTRING_UTF8,
            None,
            ctypes.byref(sl),
            ctypes.byref(dst_str),
            0,
        )
        == TENZZA_STRING_ERR_NON_BINARY_COLLATION
    )

    # Collation guard must trigger even on 0-row inputs or null views.
    empty_v, _ = _upload_varchar(gpu, [])
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(empty_v),
            TENZZA_STR_OP_CONTAINS,
            ctypes.byref(like_desc),
            None,
            ctypes.byref(dst_bool),
            0,
        )
        == TENZZA_STRING_ERR_NON_BINARY_COLLATION
    )


@pytest.mark.parametrize("with_lengths", [True, False])
@pytest.mark.parametrize("omit_byte_count", [False, True])
def test_cross_row_boundary_traps(s2_lib, gpu, with_lengths, omit_byte_count):
    """Ensure contiguous char_arr Head+Tail + bucketize NEVER emits cross-row false positives."""
    # Basic boundary trap: "abc" + "def" -> char_arr = "abcdef"
    rows_basic = ["abc", "def"]
    src_v, exp_valid = _upload_varchar(
        gpu, rows_basic, with_lengths=with_lengths, omit_byte_count=omit_byte_count
    )

    for needle in ("cde", "cd", "bcde", "abcdef", "bcdef"):
        desc, _keep = _make_literal_desc(needle)
        got, valid, has_nulls = _eval_bool_op(s2_lib, gpu, src_v, TENZZA_STR_OP_CONTAINS, desc)
        assert not bool(np.any(got)), f"Cross-row false positive on CONTAINS {needle!r}: {got}"
        assert bool(np.all(valid))
        assert has_nulls == 0

    for pat in ("%cd%", "%bcde%", "%cde%", "%c_e%", "%_de%", "%bc_%", "%b%e%", "%c%d%"):
        desc, _keep = _make_like_desc(pat)
        got, valid, _ = _eval_bool_op(s2_lib, gpu, src_v, TENZZA_STR_OP_LIKE_MULTI_PERCENT, desc)
        assert not bool(np.any(got)), f"Cross-row false positive on LIKE {pat!r}: {got}"
        assert bool(np.all(valid))

    # Empty strings and NULLs interleaved between boundary-adjacent rows
    rows_tricky: list[str | None] = [
        "",
        "abc",
        "",
        None,
        "def",
        "cde",
        "",
        "ab",
        "c",
        "de",
        "f",
        "xxcdeyy",
    ]
    src_t, valid_t = _upload_varchar(
        gpu, rows_tricky, with_lengths=with_lengths, omit_byte_count=omit_byte_count
    )
    for needle in ("cde", "cd", "bcde", "def", "abc"):
        desc, _keep = _make_literal_desc(needle)
        got, got_valid, has_nulls = _eval_bool_op(s2_lib, gpu, src_t, TENZZA_STR_OP_CONTAINS, desc)
        exp = np.array(
            [(r is not None) and (needle in r) for r in rows_tricky], dtype=np.bool_
        )
        np.testing.assert_array_equal(got, exp)
        np.testing.assert_array_equal(got_valid, valid_t)
        assert has_nulls == 1

    # Also test boundary trap with single-byte '_' wildcards on CONTAINS and LIKE
    desc_wc, _keep_wc = _make_literal_desc("xde", wildcard_positions={0})
    got_wc, got_valid_wc, _ = _eval_bool_op(s2_lib, gpu, src_t, TENZZA_STR_OP_CONTAINS, desc_wc)
    exp_wc = np.array(
        [(r is not None) and _py_like_match(r.encode("utf-8"), "%_de%") for r in rows_tricky],
        dtype=np.bool_,
    )
    np.testing.assert_array_equal(got_wc, exp_wc)
    np.testing.assert_array_equal(got_valid_wc, valid_t)


def test_multi_percent_step_like_comprehensive(s2_lib, gpu):
    long_match = ("q" * 4200) + "pre" + ("w" * 1500) + "mid" + ("e" * 2000) + "end"
    long_no_match = ("q" * 4200) + "pre" + ("w" * 1500) + "miX" + ("e" * 2000) + "end"
    long_abc = ("z" * 5000) + "a" + ("z" * 3000) + "b" + ("z" * 2000) + "c" + ("z" * 500)
    rows: list[str | None] = [
        "",
        None,
        "a",
        "ab",
        "abc",
        "xxayybzzcww",
        "cba",
        "ababa",
        "abaaba",
        "abaXaba",
        "xxabababaxx",
        "ababaX",
        "premidend",
        "pre123mid456end",
        "premiden",
        "Xpremidend",
        "preend",
        "axb123cyd456e",
        "axbcyd",
        "axbcyde",
        "a_b%c_d%e",
        "ab",
        "123",
        "1234",
        long_match,
        long_no_match,
        long_abc,
        None,
        "",
    ]
    src_v, exp_valid = _upload_varchar(gpu, rows)

    patterns = [
        "%a%b%c%",
        "pre%mid%end",
        "%pre%mid%end%",
        "%aba%aba%",
        "a_b%c_d%e",
        "pre%end",
        "pre%",
        "%end",
        "abc",
        "a_c",
        "%_b_%",
        "___",
        "%___%",
        "_%_",
        "",
        "%",
        "%%",
        "%a%b%c%d%",
    ]
    for pat in patterns:
        for negated in (0, 1):
            desc, _keep = _make_like_desc(pat, negated=negated)
            got, got_valid, has_nulls = _eval_bool_op(
                s2_lib, gpu, src_v, TENZZA_STR_OP_LIKE_MULTI_PERCENT, desc
            )
            exp = np.array(
                [
                    False
                    if r is None
                    else _py_like_match(r.encode("utf-8"), pat, negated=bool(negated))
                    for r in rows
                ],
                dtype=np.bool_,
            )
            np.testing.assert_array_equal(
                got, exp, err_msg=f"Mismatch on LIKE {pat!r} negated={negated}"
            )
            np.testing.assert_array_equal(got_valid, exp_valid)
            assert has_nulls == 1

    # Long needle (> 256 bytes, exercises non-shared-memory fallback in byte-parallel prefilter)
    long_needle = "mid" + ("e" * 300)
    desc_long, _keep_l = _make_literal_desc(long_needle)
    got_l, _, _ = _eval_bool_op(s2_lib, gpu, src_v, TENZZA_STR_OP_CONTAINS, desc_long)
    exp_l = np.array([(r is not None) and (long_needle in r) for r in rows], dtype=np.bool_)
    np.testing.assert_array_equal(got_l, exp_l)

    # Max-segments (16 segments) ordered multi-% Step-Like
    max_seg_str = "-".join(f"s{i}" for i in range(TENZZA_STRING_LIKE_MAX_SEGMENTS))
    max_seg_pat = "%" + "%".join(f"s{i}" for i in range(TENZZA_STRING_LIKE_MAX_SEGMENTS)) + "%"
    src_m, _ = _upload_varchar(gpu, [max_seg_str, max_seg_str[:-2], None, ""])
    desc_m, _km = _make_like_desc(max_seg_pat)
    got_m, valid_m, _ = _eval_bool_op(s2_lib, gpu, src_m, TENZZA_STR_OP_LIKE_MULTI_PERCENT, desc_m)
    np.testing.assert_array_equal(got_m, np.array([True, False, False, False], dtype=np.bool_))
    np.testing.assert_array_equal(valid_m, np.array([True, True, False, True], dtype=np.bool_))


def test_lex_comparisons_prefix_suffix_and_empty_literal(s2_lib, gpu):
    rows: list[bytes | None] = [
        b"",
        None,
        b"a",
        b"ab",
        b"abc",
        b"abd",
        b"b",
        b"prefix_mid_suffix",
        b"prefix_only",
        b"only_suffix",
        b"\x00",
        b"\x7f",
        b"\x80",
        b"\xff",
        b"abc\x00",
        None,
    ]
    src_v, exp_valid = _upload_varchar(gpu, rows)

    for lit in (b"", b"abc", b"\x80", b"prefix", b"suffix"):
        op_fns = {
            TENZZA_STR_OP_EQ: lambda a, b: a == b,
            TENZZA_STR_OP_NEQ: lambda a, b: a != b,
            TENZZA_STR_OP_LT: lambda a, b: a < b,
            TENZZA_STR_OP_LE: lambda a, b: a <= b,
            TENZZA_STR_OP_GT: lambda a, b: a > b,
            TENZZA_STR_OP_GE: lambda a, b: a >= b,
            TENZZA_STR_OP_PREFIX: lambda a, b: a.startswith(b),
            TENZZA_STR_OP_SUFFIX: lambda a, b: a.endswith(b),
            TENZZA_STR_OP_CONTAINS: lambda a, b: b in a,
        }
        for op_kind, fn in op_fns.items():
            for negated in (0, 1):
                desc, _keep = _make_literal_desc(
                    lit, negated=negated, set_single_segment=(op_kind == TENZZA_STR_OP_PREFIX)
                )
                got, got_valid, has_nulls = _eval_bool_op(s2_lib, gpu, src_v, op_kind, desc)
                exp = np.array(
                    [
                        False
                        if r is None
                        else ((not fn(r, lit)) if negated else fn(r, lit))
                        for r in rows
                    ],
                    dtype=np.bool_,
                )
                np.testing.assert_array_equal(
                    got, exp, err_msg=f"op={op_kind} lit={lit!r} neg={negated}"
                )
                np.testing.assert_array_equal(got_valid, exp_valid)
                assert has_nulls == 1


@pytest.mark.parametrize(
    "out_dtype,np_dtype",
    [
        (TENZZA_DTYPE_I64, np.int64),
        (TENZZA_DTYPE_U64, np.uint64),
        (TENZZA_DTYPE_I32, np.int32),
        (TENZZA_DTYPE_U32, np.uint32),
    ],
)
def test_strlen_bytes_vs_length_utf8(s2_lib, gpu, out_dtype, np_dtype):
    rows: list[str | None] = [
        "",
        None,
        "ascii-only-1234567890",
        "caf\u00e9",
        "\u4e2d\u6587\u6d4b\u8bd5",
        "\U0001f600\U0001f680\U0001f389",
        "a\U0001f600\u4e2db\u00e9!",
        ("x" * 17) + "\u4e2d\U0001f600" + ("y" * 33),
        "A" * 5000,
        "\U0001f600" * 1500,
        None,
    ]
    src_v, exp_valid = _upload_varchar(gpu, rows)
    n = len(rows)
    out_words = (n + 63) // 64
    itemsize = np.dtype(np_dtype).itemsize

    for op_kind, exp_fn in (
        (TENZZA_STR_OP_STRLEN_BYTES, lambda s: len(s.encode("utf-8"))),
        (TENZZA_STR_OP_LENGTH_UTF8, lambda s: len(s)),
    ):
        d_out = gpu.alloc(n * itemsize, fill_byte=0xEE)
        d_vb = gpu.alloc(out_words * 8, fill_byte=0x55)
        dst_v = _make_col_view(dtype=out_dtype, row_count=0, data=d_out, valid_bits=d_vb)
        rc = s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v), op_kind, None, None, ctypes.byref(dst_v), 0
        )
        assert rc == TENZZA_STRING_OK
        assert int(dst_v.row_count) == n
        assert int(dst_v.has_nulls) == 1
        got = gpu.download(d_out, n, np_dtype)
        got_valid = _unpack_valid_bits(gpu.download(d_vb, out_words, np.uint64), n)
        exp = np.array([0 if r is None else exp_fn(r) for r in rows], dtype=np_dtype)
        np.testing.assert_array_equal(got, exp)
        np.testing.assert_array_equal(got_valid, exp_valid)


def test_substring_utf8_and_byte_slice_parity_with_duckdb(s2_lib, gpu):
    con = duckdb.connect(":memory:", config={"threads": "4"})
    rows: list[str | None] = [
        "",
        None,
        "abcdef",
        "a",
        "a\U0001f600\u4e2db",
        "\u4e2d\u6587\u6d4b\u8bd5\u5b57\u7b26\u4e32",
        "\U0001f600\U0001f680\U0001f389\U0001f525",
        "caf\u00e9-na\u00efve-\u041f\u0440\u0438\u0432\u0435\u0442",
        "z" * 4500,
        None,
    ]
    src_v, exp_valid = _upload_varchar(gpu, rows)
    n = len(rows)
    out_words = (n + 63) // 64
    max_cap = sum(len(r.encode("utf-8")) for r in rows if r is not None) + 64

    slice_cases = [
        (1, 3),
        (2, 3),
        (1, 1),
        (0, 3),
        (0, 2),
        (0, 1),
        (0, 0),
        (-1, 3),
        (-2, 2),
        (-5, 3),
        (-10, 3),
        (-10, 8),
        (-10, 100),
        (7, 3),
        (5000, 10),
        (2, 0),
        (1, -1),
        (2, -1),
        (0, -1),
        (-2, -1),
        (-100, -1),
        (100, -1),
        (4495, 20),
    ]

    # 1. UTF-8 codepoint slicing verified against BOTH Python AND live DuckDB 1.3.0
    for start_pos, slice_len in slice_cases:
        sl = TenzzaStringSliceDesc(
            start_pos=start_pos, slice_len=slice_len, is_utf8=1, collation_is_non_binary=0
        )
        d_chars = gpu.alloc(max_cap, fill_byte=0xCC)
        d_off = gpu.alloc((n + 1) * 4, fill_byte=0xFF)
        d_len = gpu.alloc(n * 4, fill_byte=0xFF)
        d_vb = gpu.alloc(out_words * 8, fill_byte=0x55)
        dst_v = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=d_chars,
            offsets=d_off,
            lengths=d_len,
            valid_bits=d_vb,
            byte_count=max_cap,
        )
        rc = s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v),
            TENZZA_STR_OP_SUBSTRING_UTF8,
            None,
            ctypes.byref(sl),
            ctypes.byref(dst_v),
            0,
        )
        assert rc == TENZZA_STRING_OK
        assert int(dst_v.row_count) == n
        assert int(dst_v.has_nulls) == 1

        got_bytes = _download_varchar(gpu, dst_v, d_chars, d_off, d_vb)
        got_lens = gpu.download(d_len, n, np.uint32)
        for i, r in enumerate(rows):
            if r is None:
                assert got_bytes[i] is None
                assert int(got_lens[i]) == 0
            else:
                if slice_len < 0:
                    duck = con.execute("SELECT substring(?, ?)", [r, start_pos]).fetchone()[0]
                else:
                    duck = con.execute(
                        "SELECT substring(?, ?, ?)", [r, start_pos, slice_len]
                    ).fetchone()[0]
                py_ref = _py_duckdb_substring(r, start_pos, slice_len)
                assert duck == py_ref
                assert got_bytes[i] == duck.encode("utf-8"), (
                    f"row={i} ({r!r}) start={start_pos} len={slice_len}: "
                    f"got={got_bytes[i]!r} exp={duck.encode('utf-8')!r}"
                )
                assert int(got_lens[i]) == len(got_bytes[i])

    # 2. Raw byte slicing (is_utf8 = 0)
    for start_pos, slice_len in ((1, 4), (0, 3), (-3, 2), (-10, 5), (2, -1), (1, 0)):
        sl = TenzzaStringSliceDesc(
            start_pos=start_pos, slice_len=slice_len, is_utf8=0, collation_is_non_binary=0
        )
        d_chars = gpu.alloc(max_cap, fill_byte=0xCC)
        d_off = gpu.alloc((n + 1) * 4, fill_byte=0xFF)
        d_vb = gpu.alloc(out_words * 8, fill_byte=0x55)
        dst_v = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=d_chars,
            offsets=d_off,
            valid_bits=d_vb,
        )
        rc = s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v),
            TENZZA_STR_OP_SUBSTRING_UTF8,
            None,
            ctypes.byref(sl),
            ctypes.byref(dst_v),
            0,
        )
        assert rc == TENZZA_STRING_OK
        got_bytes = _download_varchar(gpu, dst_v, d_chars, d_off, d_vb)
        for i, r in enumerate(rows):
            if r is None:
                assert got_bytes[i] is None
            else:
                exp_b = _py_duckdb_byte_slice(r.encode("utf-8"), start_pos, slice_len)
                assert got_bytes[i] == exp_b

    # 3. Buffer-too-small guard and 2-call sizing probe
    sl_all = TenzzaStringSliceDesc(start_pos=1, slice_len=-1, is_utf8=1, collation_is_non_binary=0)
    d_off = gpu.alloc((n + 1) * 4)
    d_tiny = gpu.alloc(4)
    dst_small = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR, row_count=0, data=d_tiny, offsets=d_off, byte_count=4
    )
    rc_small = s2_lib.tenzza_string_eval_flat(
        ctypes.byref(src_v),
        TENZZA_STR_OP_SUBSTRING_UTF8,
        None,
        ctypes.byref(sl_all),
        ctypes.byref(dst_small),
        0,
    )
    assert rc_small == TENZZA_STRING_ERR_BUFFER_TOO_SMALL
    expected_total = sum(len(r.encode("utf-8")) for r in rows if r is not None)
    assert int(dst_small.byte_count) == expected_total

    dst_probe = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR, row_count=0, data=None, offsets=d_off, byte_count=0
    )
    rc_probe = s2_lib.tenzza_string_eval_flat(
        ctypes.byref(src_v),
        TENZZA_STR_OP_SUBSTRING_UTF8,
        None,
        ctypes.byref(sl_all),
        ctypes.byref(dst_probe),
        0,
    )
    assert rc_probe == TENZZA_STRING_ERR_BUFFER_TOO_SMALL
    assert int(dst_probe.byte_count) == expected_total


def test_host_extract_and_hash64(s2_lib, gpu):
    con = duckdb.connect(":memory:", config={"threads": "4"})
    rows: list[str | None] = [
        "http://example.com/a/b",
        "https://www.sub.domain.org/path?q=1",
        "http://www./path",
        "https://example.com",
        "http://example.com/a\nb",
        "ftp://files.example.net/x",
        "plain-string-without-scheme",
        "",
        None,
        "http://example.com/a/b",
        "A" * 5000 + "1",
        "A" * 5000 + "2",
    ]
    src_v, exp_valid = _upload_varchar(gpu, rows)
    n = len(rows)
    out_words = (n + 63) // 64
    cap = sum(len(r.encode("utf-8")) for r in rows if r is not None) + 64

    # 1. HOST_EXTRACT verified against live DuckDB REGEXP_REPLACE
    d_chars = gpu.alloc(cap, fill_byte=0xCC)
    d_off = gpu.alloc((n + 1) * 4, fill_byte=0xFF)
    d_len = gpu.alloc(n * 4, fill_byte=0xFF)
    d_vb = gpu.alloc(out_words * 8, fill_byte=0x55)
    dst_host = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=0,
        data=d_chars,
        offsets=d_off,
        lengths=d_len,
        valid_bits=d_vb,
        byte_count=cap,
    )
    url_cspec = _make_capture_spec([b"https://", b"http://"], b"www.", b"/")
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v), TENZZA_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(dst_host), 0
        )
        == TENZZA_STRING_ERR_INVALID_ARG
    )
    rc = s2_lib.tenzza_string_eval_flat_capture(
        ctypes.byref(src_v), TENZZA_STR_OP_HOST_EXTRACT, None, None, ctypes.byref(url_cspec), ctypes.byref(dst_host), 0
    )
    assert rc == TENZZA_STRING_OK
    assert int(dst_host.row_count) == n
    assert int(dst_host.has_nulls) == 1
    got_hosts = _download_varchar(gpu, dst_host, d_chars, d_off, d_vb)
    for i, r in enumerate(rows):
        if r is None:
            assert got_hosts[i] is None
        else:
            duck = con.execute(
                r"SELECT regexp_replace(?, '^https?://(?:www\.)?([^/]+)/.*$', '\1')", [r]
            ).fetchone()[0]
            assert duck == _py_host_extract(r)
            assert got_hosts[i] == duck.encode("utf-8"), f"row={i} ({r!r}): got={got_hosts[i]!r} exp={duck!r}"

    # 2. HASH64 (both U64 and I64)
    for dt, np_dt in ((TENZZA_DTYPE_U64, np.uint64), (TENZZA_DTYPE_I64, np.int64)):
        d_h = gpu.alloc(n * 8, fill_byte=0xFF)
        d_hvb = gpu.alloc(out_words * 8, fill_byte=0x55)
        dst_h = _make_col_view(dtype=dt, row_count=0, data=d_h, valid_bits=d_hvb)
        rc_h = s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v), TENZZA_STR_OP_HASH64, None, None, ctypes.byref(dst_h), 0
        )
        assert rc_h == TENZZA_STRING_OK
        assert int(dst_h.row_count) == n
        assert int(dst_h.has_nulls) == 1
        hashes = gpu.download(d_h, n, np_dt)
        h_valid = _unpack_valid_bits(gpu.download(d_hvb, out_words, np.uint64), n)
        np.testing.assert_array_equal(h_valid, exp_valid)
        assert int(hashes[8]) == 0  # NULL -> 0
        assert int(hashes[0]) == int(hashes[9])  # identical strings -> identical hash
        assert int(hashes[0]) != 0  # non-null hash is non-zero
        assert int(hashes[10]) != int(hashes[11])  # 5KB strings differing only at last byte
        non_null_unique_inputs = {rows[i]: int(hashes[i]) for i in range(n) if rows[i] is not None}
        assert len(set(non_null_unique_inputs.values())) == len(non_null_unique_inputs)


def test_100k_row_stress_ground_truth(s2_lib, gpu):
    """100K+ row stress test verifying all S2 op families against Python ground truth."""
    rng = np.random.default_rng(20261207)
    n = 100_003

    vocab = [
        "",
        "abc",
        "def",
        "pre_alpha_mid_beta_end",
        "xxayybzzcww",
        "ababa",
        "abaaba",
        "aba-gap-aba",
        "a1b--c2d--e",
        "http://www.tenzza.io/v1/query",
        "https://alpha.example.org/docs/intro",
        "caf\u00e9-\u4e2d\u6587-\U0001f600",
        "z" * 4500 + "a" + "m" * 20 + "b" + "k" * 20 + "c",
        "plain_token_001",
    ]
    idx = rng.integers(0, len(vocab) + 1, size=n)
    rows: list[str | None] = [None if int(k) == len(vocab) else vocab[int(k)] for k in idx]
    # Inject explicit boundary-trap adjacency inside the 100K stream
    rows[1000] = "abc"
    rows[1001] = "def"
    rows[50000] = "abc"
    rows[50001] = ""
    rows[50002] = "def"

    src_v, exp_valid = _upload_varchar(gpu, rows)
    out_words = (n + 63) // 64

    # 1. CONTAINS boundary-trap needle ("cde") -> 0 matches across all 100K rows!
    desc_trap, _k0 = _make_literal_desc("cde")
    got_trap, got_v, has_nulls = _eval_bool_op(s2_lib, gpu, src_v, TENZZA_STR_OP_CONTAINS, desc_trap)
    assert not bool(np.any(got_trap))
    np.testing.assert_array_equal(got_v, exp_valid)
    assert has_nulls == 1

    # 2. CONTAINS real needle ("mid")
    desc_mid, _k1 = _make_literal_desc("mid")
    got_mid, _, _ = _eval_bool_op(s2_lib, gpu, src_v, TENZZA_STR_OP_CONTAINS, desc_mid)
    exp_mid = np.array([(r is not None) and ("mid" in r) for r in rows], dtype=np.bool_)
    np.testing.assert_array_equal(got_mid, exp_mid)

    # 3. Multi-% Step-Like patterns (unanchored, anchored, overlapping, wildcard, negated)
    for pat, neg in (
        ("%a%b%c%", 0),
        ("pre%mid%end", 0),
        ("%aba%aba%", 0),
        ("a_b%c_d%e", 0),
        ("%aba%aba%", 1),
    ):
        desc, _kp = _make_like_desc(pat, negated=neg)
        got, got_v, _ = _eval_bool_op(s2_lib, gpu, src_v, TENZZA_STR_OP_LIKE_MULTI_PERCENT, desc)
        exp = np.array(
            [
                False
                if r is None
                else _py_like_match(r.encode("utf-8"), pat, negated=bool(neg))
                for r in rows
            ],
            dtype=np.bool_,
        )
        np.testing.assert_array_equal(got, exp, err_msg=f"100K LIKE {pat!r} neg={neg}")
        np.testing.assert_array_equal(got_v, exp_valid)

    # 4. STRLEN_BYTES vs LENGTH_UTF8 across 100K rows
    d_blen = gpu.alloc(n * 8)
    d_ulen = gpu.alloc(n * 8)
    dst_blen = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_blen)
    dst_ulen = _make_col_view(dtype=TENZZA_DTYPE_I64, row_count=0, data=d_ulen)
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v), TENZZA_STR_OP_STRLEN_BYTES, None, None, ctypes.byref(dst_blen), 0
        )
        == TENZZA_STRING_OK
    )
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v), TENZZA_STR_OP_LENGTH_UTF8, None, None, ctypes.byref(dst_ulen), 0
        )
        == TENZZA_STRING_OK
    )
    got_blen = gpu.download(d_blen, n, np.int64)
    got_ulen = gpu.download(d_ulen, n, np.int64)
    exp_blen = np.array([0 if r is None else len(r.encode("utf-8")) for r in rows], dtype=np.int64)
    exp_ulen = np.array([0 if r is None else len(r) for r in rows], dtype=np.int64)
    np.testing.assert_array_equal(got_blen, exp_blen)
    np.testing.assert_array_equal(got_ulen, exp_ulen)

    # 5. SUBSTRING_UTF8 across 100K rows (negative start with UTF-8 multi-byte!)
    sl = TenzzaStringSliceDesc(start_pos=-5, slice_len=4, is_utf8=1, collation_is_non_binary=0)
    exp_subs = [None if r is None else _py_duckdb_substring(r, -5, 4).encode("utf-8") for r in rows]
    exp_sub_bytes = sum(len(x) for x in exp_subs if x is not None)
    d_sub_chars = gpu.alloc(max(1, exp_sub_bytes))
    d_sub_off = gpu.alloc((n + 1) * 4)
    d_sub_vb = gpu.alloc(out_words * 8)
    dst_sub = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR,
        row_count=0,
        data=d_sub_chars,
        offsets=d_sub_off,
        valid_bits=d_sub_vb,
        byte_count=exp_sub_bytes,
    )
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v),
            TENZZA_STR_OP_SUBSTRING_UTF8,
            None,
            ctypes.byref(sl),
            ctypes.byref(dst_sub),
            0,
        )
        == TENZZA_STRING_OK
    )
    assert int(dst_sub.byte_count) == exp_sub_bytes
    got_subs = _download_varchar(gpu, dst_sub, d_sub_chars, d_sub_off, d_sub_vb)
    assert got_subs == exp_subs


def test_empty_column_and_fail_closed_invalid_args(s2_lib, gpu):
    # 0-row inputs across ops
    empty_v, _ = _upload_varchar(gpu, [])
    d_bool = gpu.alloc(8)
    d_off = gpu.alloc(8, fill_byte=0xFF)
    desc, _k = _make_like_desc("%abc%")
    dst_b = _make_col_view(dtype=TENZZA_DTYPE_BOOL, row_count=99, data=d_bool)
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(empty_v),
            TENZZA_STR_OP_LIKE_MULTI_PERCENT,
            ctypes.byref(desc),
            None,
            ctypes.byref(dst_b),
            0,
        )
        == TENZZA_STRING_OK
    )
    assert int(dst_b.row_count) == 0
    assert int(dst_b.has_nulls) == 0

    sl = TenzzaStringSliceDesc(start_pos=1, slice_len=3, is_utf8=1, collation_is_non_binary=0)
    dst_s = _make_col_view(dtype=TENZZA_DTYPE_VARCHAR, row_count=99, offsets=d_off, byte_count=99)
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(empty_v),
            TENZZA_STR_OP_SUBSTRING_UTF8,
            None,
            ctypes.byref(sl),
            ctypes.byref(dst_s),
            0,
        )
        == TENZZA_STRING_OK
    )
    assert int(dst_s.row_count) == 0
    assert int(dst_s.byte_count) == 0
    assert int(gpu.download(d_off, 1, np.uint32)[0]) == 0

    # Invalid arguments & unsupported ops
    src_v, _ = _upload_varchar(gpu, ["hello"])
    dst_i32 = _make_col_view(dtype=TENZZA_DTYPE_I32, row_count=0, data=d_bool)
    dst_f32 = _make_col_view(dtype=TENZZA_DTYPE_F32, row_count=0, data=d_bool)
    src_nonflat = _make_col_view(
        dtype=TENZZA_DTYPE_VARCHAR, row_count=1, storage_kind=TENZZA_STORAGE_VARCHAR_NATIVE_REF
    )

    assert s2_lib.tenzza_string_eval_flat(None, TENZZA_STR_OP_CONTAINS, ctypes.byref(desc), None, ctypes.byref(dst_b), 0) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_v), TENZZA_STR_OP_CONTAINS, ctypes.byref(desc), None, None, 0) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_nonflat), TENZZA_STR_OP_CONTAINS, ctypes.byref(desc), None, ctypes.byref(dst_b), 0) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_v), TENZZA_STR_OP_CONTAINS, None, None, ctypes.byref(dst_b), 0) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_v), TENZZA_STR_OP_CONTAINS, ctypes.byref(desc), None, ctypes.byref(dst_i32), 0) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_v), TENZZA_STR_OP_STRLEN_BYTES, None, None, ctypes.byref(dst_f32), 0) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_v), TENZZA_STR_OP_SUBSTRING_UTF8, None, None, ctypes.byref(dst_s), 0) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_v), TENZZA_STR_OP_CONTAINS, ctypes.byref(desc), None, ctypes.byref(dst_b), -1) == TENZZA_STRING_ERR_INVALID_ARG
    assert s2_lib.tenzza_string_eval_flat(ctypes.byref(src_v), TENZZA_STR_OP_CONTAINS, ctypes.byref(desc), None, ctypes.byref(dst_b), 999) == TENZZA_STRING_ERR_INVALID_ARG

    # Unsupported ops owned by other layers
    for unsup in (TENZZA_STR_OP_RADIX257_KEY, TENZZA_STR_OP_PREFIX64_KEY, TENZZA_STR_OP_BLOOM_TOPK_GROUP, 999):
        assert (
            s2_lib.tenzza_string_eval_flat(
                ctypes.byref(src_v), unsup, None, None, ctypes.byref(dst_b), 0
            )
            == TENZZA_STRING_ERR_UNSUPPORTED_OP
        )

    # Too many segments (> 16)
    bad_like = TenzzaLikePatternDesc()
    bad_like.num_segments = TENZZA_STRING_LIKE_MAX_SEGMENTS + 1
    assert (
        s2_lib.tenzza_string_eval_flat(
            ctypes.byref(src_v),
            TENZZA_STR_OP_LIKE_MULTI_PERCENT,
            ctypes.byref(bad_like),
            None,
            ctypes.byref(dst_b),
            0,
        )
        == TENZZA_STRING_ERR_INVALID_ARG
    )


def test_s2_delimited_capture_v2_vs_duckdb(s2_lib, gpu):
    assert ctypes.sizeof(TenzzaDelimitedCaptureSpec) == 152
    con = duckdb.connect(":memory:", config={"threads": "4"})

    rows: list[str | None] = [
        "alice@example.com",
        "bob@sub.domain.org",
        "a\nb@domain.com",
        "alice@domain.com\nline2",
        "@leading_at",
        "caf\u00e9@host.net",
        "\u6771\u4eac@jp.example",
        "/alpha/beta/gamma",
        "/seg\n1/tail",
        "/seg/tail\nline2",
        "//empty_seg",
        "/\u6771\u4eac/\U0001f600/rest",
        "a/x",
        "b/x",
        "ab/x",
        "abc/x",
        "ab/x\ny",
        "a\nb/x",
        "/only_slash",
        "ftp://pub.mirror.org/file",
        "ftp://mirror.org/file",
        "ftp://pub./only_opt",
        "ftp://pub.a\nb/file",
        "ftp://pub.mirror.org/a\nb",
        "ftp://no_slash",
        "user:jdoe-admin",
        "user:caf\u00e9-role",
        "user:-empty",
        "https://www.example.com/a/b",
        "http://www./opt_bt",
        "http://example.com/a\nb",
        "plain-text",
        "",
        None,
        "A" * 1024 + "@tail.org",
    ]
    src_v, _exp_valid = _upload_varchar(gpu, rows)
    n = len(rows)
    out_words = (n + 63) // 64
    d_off = gpu.alloc((n + 1) * 4, fill_byte=0xFF)
    d_len = gpu.alloc(n * 4, fill_byte=0xFF)
    d_vb = gpu.alloc(out_words * 8, fill_byte=0x55)

    cases = [
        ("explicit_url_spec", _make_capture_spec([b"https://", b"http://"], b"www.", b"/"), r"^https?://(?:www\.)?([^/]+)/.*$"),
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

    for name, cspec, pattern in cases:
        spec_ptr = ctypes.byref(cspec) if cspec is not None else None
        dst_probe = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=0,
            offsets=d_off,
            lengths=d_len,
            valid_bits=d_vb,
            byte_count=0,
        )
        rc_p = s2_lib.tenzza_string_eval_flat_capture(
            ctypes.byref(src_v),
            TENZZA_STR_OP_HOST_EXTRACT,
            None,
            None,
            spec_ptr,
            ctypes.byref(dst_probe),
            0,
        )
        assert rc_p == TENZZA_STRING_ERR_BUFFER_TOO_SMALL, f"S2 v2 probe pat={name}: rc={rc_p}"
        req_bytes = int(dst_probe.byte_count)
        d_chars = gpu.alloc(max(1, req_bytes), fill_byte=0xCC)
        dst_out = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=d_chars,
            offsets=d_off,
            lengths=d_len,
            valid_bits=d_vb,
            byte_count=req_bytes,
        )
        rc = s2_lib.tenzza_string_eval_flat_capture(
            ctypes.byref(src_v),
            TENZZA_STR_OP_HOST_EXTRACT,
            None,
            None,
            spec_ptr,
            ctypes.byref(dst_out),
            0,
        )
        assert rc == TENZZA_STRING_OK, f"S2 v2 eval pat={name}: rc={rc}"
        assert int(dst_out.row_count) == n
        got = _download_varchar(gpu, dst_out, d_chars, d_off, d_vb)
        for i, r in enumerate(rows):
            if r is None:
                assert got[i] is None
            else:
                duck = con.execute(r"SELECT regexp_replace(?, ?, '\1')", [r, pattern]).fetchone()[0]
                assert got[i] == duck.encode("utf-8"), (
                    f"S2 v2 mismatch pat={name} row={i} ({r!r}): got={got[i]!r} exp={duck!r}"
                )

    # Invalid capture specs must fail closed with TENZZA_STRING_ERR_INVALID_ARG
    for bad in (
        _make_capture_spec([b""], b"", b"\n"),
        _make_capture_spec([b""], b"", bytes([0x80])),
        _make_capture_spec([b"ftp://"], b"a/b", b"/"),
    ):
        dst_bad = _make_col_view(
            dtype=TENZZA_DTYPE_VARCHAR,
            row_count=0,
            data=0,
            offsets=d_off,
            lengths=d_len,
            valid_bits=d_vb,
            byte_count=0,
        )
        assert (
            s2_lib.tenzza_string_eval_flat_capture(
                ctypes.byref(src_v),
                TENZZA_STR_OP_HOST_EXTRACT,
                None,
                None,
                ctypes.byref(bad),
                ctypes.byref(dst_bad),
                0,
            )
            == TENZZA_STRING_ERR_INVALID_ARG
        )
