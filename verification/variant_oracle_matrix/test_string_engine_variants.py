# SPDX-License-Identifier: Apache-2.0
"""Level 1/2/3 Differential DuckDB 1.3.0 Oracle Suite for GPU String Engine (S1..S5, AC-A4).

Covers:
  - Level 1: Forced-variant Oracle matrix across str.s1_compressed .. str.s5_bloom_topk
             on multi-encoding (LOCAL_DICT, FSST, UNCOMPRESSED_VARCHAR) DuckDB 1.3.0 tables.
  - Level 2: Multi-% LIKE cross-row boundary traps, Base-257 boundary lengths
             (0, 1, 7, 8, 64 + embedded NUL), UTF-8 STRLEN vs LENGTH & SUBSTRING,
             COLLATE NOCASE / NOACCENT fail-closed parity, and Bloom Top-K exactness.
  - Level 3: Direct zero-LibTorch ctypes C ABI verification of tqex_string_*_v1
             in libtqex_rocm_fast.so (cleanly skipping only direct-symbol checks
             when native string engine symbols are not yet linked).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402
from verification.variant_oracle_matrix.harness import (  # noqa: E402
    OracleQuery,
    VariantOracleMatrixHarness,
    compare_query_results,
    detect_gpu_device,
    inspect_duckdb_encodings,
)

FAST_GPU_LIB = PROJECT_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

# ---------------------------------------------------------------------------
# Pure-C ABI Constants & ctypes Layouts (tqex_string_engine_c_api.h)
# ---------------------------------------------------------------------------

TQEX_STRING_ENGINE_ABI_VERSION = 1
TQEX_STRING_LIKE_MAX_SEGMENTS = 16

TQEX_STRING_OK = 0
TQEX_STRING_ERR_INVALID_ARG = -1
TQEX_STRING_ERR_UNSUPPORTED_OP = -2
TQEX_STRING_ERR_NON_BINARY_COLLATION = -3
TQEX_STRING_ERR_DEVICE_ALLOC = -4
TQEX_STRING_ERR_KERNEL_LAUNCH = -5
TQEX_STRING_ERR_BUFFER_TOO_SMALL = -6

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
TQEX_STR_OP_PREFIX64_KEY = 15
TQEX_STR_OP_HASH64 = 16
TQEX_STR_OP_BLOOM_TOPK_GROUP = 17

TQEX_TCR_I64 = 3
TQEX_TCR_BOOL = 10
TQEX_TCR_VARCHAR = 11
TQEX_TCR_STORAGE_FLAT = 0

MEMCPY_H2D = 1
MEMCPY_D2H = 2

STRING_VARIANTS: tuple[str, ...] = (
    "str.s1_compressed",
    "str.s2_tcr_flat",
    "str.s3_radix257",
    "str.s4_lex_dict_lut",
    "str.s5_bloom_topk",
)

EXPECTED_STRING_SYMBOLS: tuple[str, ...] = (
    "tqex_string_engine_abi_version_v1",
    "tqex_string_eval_compressed_v1",
    "tqex_string_tcr_flat_eval_v1",
    "tqex_string_radix257_keys_v1",
    "tqex_string_radix257_compare_v1",
    "tqex_string_lex_dict_eval_v1",
    "tqex_string_bloom_topk_v1",
)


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
        ("indexed_row_ids", ctypes.c_void_p),
        ("indexed_allow_null_sentinel", ctypes.c_uint8),
        ("_pad3", ctypes.c_uint8 * 7),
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


class TqexStringBloomTopKResult(ctypes.Structure):
    _fields_ = [
        ("h_winner_row_ids", ctypes.c_void_p),
        ("h_winner_counts", ctypes.c_void_p),
        ("capacity", ctypes.c_uint32),
        ("out_count", ctypes.c_uint32),
        ("limit_k", ctypes.c_uint32),
        ("offset_m", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# Minimal Zero-LibTorch GPU Runtime & Symbol Discovery Helpers
# ---------------------------------------------------------------------------


def _load_string_engine_lib() -> ctypes.CDLL | None:
    if not FAST_GPU_LIB.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(FAST_GPU_LIB))
    except OSError:
        return None
    if not all(hasattr(lib, sym) for sym in EXPECTED_STRING_SYMBOLS):
        return None
    return lib


def _find_gpu_runtime() -> tuple[ctypes.CDLL, str] | None:
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        for line in maps_path.read_text(encoding="utf-8", errors="replace").splitlines():
            cols = line.split(maxsplit=5)
            if len(cols) < 6:
                continue
            p = cols[5].strip()
            if "libcudart.so" in p and Path(p).is_file():
                return ctypes.CDLL(p), "cuda"
            if "libamdhip64.so" in p and Path(p).is_file():
                return ctypes.CDLL(p), "hip"
    for cand in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            return ctypes.CDLL(cand), "cuda"
        except OSError:
            continue
    try:
        return ctypes.CDLL("libamdhip64.so"), "hip"
    except OSError:
        return None


class _GpuMem:
    """Minimal zero-LibTorch device allocator bound to libcudart / libamdhip64."""

    def __init__(self, rt: ctypes.CDLL, backend: str) -> None:
        prefix = "hip" if backend == "hip" else "cuda"
        self._malloc = getattr(rt, f"{prefix}Malloc")
        self._malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._malloc.restype = ctypes.c_int
        self._free = getattr(rt, f"{prefix}Free")
        self._free.argtypes = [ctypes.c_void_p]
        self._free.restype = ctypes.c_int
        self._memcpy = getattr(rt, f"{prefix}Memcpy")
        self._memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self._memcpy.restype = ctypes.c_int
        self._sync = getattr(rt, f"{prefix}DeviceSynchronize")
        self._sync.argtypes = []
        self._sync.restype = ctypes.c_int
        self._get_dev_cnt = getattr(rt, f"{prefix}GetDeviceCount")
        self._get_dev_cnt.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._get_dev_cnt.restype = ctypes.c_int
        self._ptrs: list[int] = []

    def device_count(self) -> int:
        cnt = ctypes.c_int(0)
        rc = self._get_dev_cnt(ctypes.byref(cnt))
        return cnt.value if rc == 0 else 0

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p(0)
        rc = self._malloc(ctypes.byref(ptr), max(1, int(nbytes)))
        assert rc == 0, f"GPU malloc({nbytes}) failed: {rc}"
        addr = int(ptr.value)
        self._ptrs.append(addr)
        return addr

    def upload(self, arr: np.ndarray) -> int:
        c = np.ascontiguousarray(arr)
        addr = self.alloc(max(1, int(c.nbytes)))
        if c.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(addr), ctypes.c_void_p(int(c.ctypes.data)), int(c.nbytes), MEMCPY_H2D
            )
            assert rc == 0, f"GPU H2D memcpy failed: {rc}"
        return addr

    def download(self, addr: int, shape: int | tuple[int, ...], dtype: Any) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        if out.nbytes > 0:
            rc = self._memcpy(
                ctypes.c_void_p(int(out.ctypes.data)),
                ctypes.c_void_p(addr),
                int(out.nbytes),
                MEMCPY_D2H,
            )
            assert rc == 0, f"GPU D2H memcpy failed: {rc}"
        return out

    def free_all(self) -> None:
        self._sync()
        while self._ptrs:
            self._free(ctypes.c_void_p(self._ptrs.pop()))


def _pack_valid_bits(flags: list[bool]) -> np.ndarray:
    n = len(flags)
    words = np.zeros(max(1, (n + 63) // 64), dtype=np.uint64)
    for i, ok in enumerate(flags):
        if ok:
            words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return words


def _upload_flat_varchar_col(
    mem: _GpuMem, values: list[bytes | None]
) -> TqexTcrColumnView:
    n = len(values)
    offsets = np.zeros(n + 1, dtype=np.uint32)
    lengths = np.zeros(n, dtype=np.uint32)
    valid_flags: list[bool] = []
    chunks: list[bytes] = []
    cursor = 0
    has_nulls = False
    for i, item in enumerate(values):
        offsets[i] = cursor
        if item is None:
            has_nulls = True
            valid_flags.append(False)
            lengths[i] = 0
        else:
            valid_flags.append(True)
            lengths[i] = len(item)
            chunks.append(item)
            cursor += len(item)
    offsets[n] = cursor
    raw_bytes = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    d_chars = mem.upload(raw_bytes) if raw_bytes.size > 0 else mem.alloc(1)
    d_offsets = mem.upload(offsets)
    d_lengths = mem.upload(lengths)
    d_valid = mem.upload(_pack_valid_bits(valid_flags)) if has_nulls else 0

    view = TqexTcrColumnView()
    view.data = d_chars
    view.offsets = d_offsets
    view.lengths = d_lengths
    view.valid_bits = d_valid
    view.row_count = n
    view.byte_count = cursor
    view.dtype = TQEX_TCR_VARCHAR
    view.storage_kind = TQEX_TCR_STORAGE_FLAT
    view.has_nulls = 1 if has_nulls else 0
    return view


def _base257_reference_key(raw: bytes) -> int:
    """Exact 7-byte Base-257 order-preserving key (0=end, b+1 for byte b in 0..255)."""
    key = 0
    for i in range(7):
        digit = (raw[i] + 1) if i < len(raw) else 0
        key = key * 257 + digit
    return key


# ---------------------------------------------------------------------------
# Dataset Builders (strict config={"threads": "4"})
# ---------------------------------------------------------------------------


def _build_string_oracle_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "string_oracle_ac_a4.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        # 1. Multi-encoding VARCHAR table covering LOCAL_DICT, FSST, UNCOMPRESSED_VARCHAR.
        con.execute(
            """
            CREATE TABLE t_str_matrix AS
            SELECT
                i::BIGINT AS k_id,
                (i % 8)::INTEGER AS grp,
                CASE
                    WHEN i % 40 = 0 THEN NULL
                    WHEN i % 40 = 1 THEN ''
                    ELSE 'cat_token_' || ((i % 20)::VARCHAR)
                END AS s_dict,
                CASE
                    WHEN i % 50 = 0 THEN NULL
                    WHEN i % 50 = 1 THEN ''
                    ELSE 'https://svc.example.net/ns/alpha/beta/seg-' || (i::VARCHAR) || '/end'
                END AS s_fsst,
                CASE
                    WHEN i = 500 THEN repeat('W', 4500) || '_tail_marker'
                    ELSE md5((i * 11)::VARCHAR) || md5((i * 19 + 3)::VARCHAR)
                END AS s_uncomp
            FROM range(65000) tbl(i);
            """
        )

        # 2. Multi-% LIKE cross-row boundary & backtracking traps.
        con.execute(
            """
            CREATE TABLE t_like_traps (k_id INTEGER, s_txt VARCHAR);
            INSERT INTO t_like_traps VALUES
                (0, 'prefix_foo'),
                (1, 'bar_suffix'),
                (2, 'alpha_foo_mid_bar_omega'),
                (3, 'abababc'),
                (4, 'aaa'),
                (5, 'aaaa'),
                (6, 'aXbYcZd'),
                (7, ''),
                (8, NULL),
                (9, 'pre_only'),
                (10, 'only_suf'),
                (11, 'pre_X_mid_Y_suf'),
                (12, 'foo'),
                (13, 'bar'),
                (14, 'xa_b_c_d_y');
            """
        )

        # 3. Base-257 boundary lengths (0, 1, 6, 7, 8, 64) + embedded NUL + UTF-8.
        con.execute(
            """
            CREATE TABLE t_radix_bounds (k_id INTEGER, s_txt VARCHAR);
            INSERT INTO t_radix_bounds VALUES
                (0, NULL),
                (1, ''),
                (2, chr(0)),
                (3, 'a'),
                (4, 'ab'),
                (5, 'abcdef'),
                (6, 'abcdefg'),
                (7, 'abc' || chr(0) || 'efg'),
                (8, 'abcdefg' || chr(0)),
                (9, 'abcdefga'),
                (10, 'abcdefgb'),
                (11, repeat('k', 63) || 'a'),
                (12, repeat('k', 63) || 'b'),
                (13, 'café'),
                (14, '東京');
            """
        )

        # 4. UTF-8 STRLEN vs LENGTH & SUBSTRING corner cases.
        con.execute(
            """
            CREATE TABLE t_utf8_ops (k_id INTEGER, s_txt VARCHAR);
            INSERT INTO t_utf8_ops VALUES
                (0, NULL),
                (1, ''),
                (2, 'hello'),
                (3, 'café'),
                (4, 'αβγδε'),
                (5, '東京大阪'),
                (6, '🚀🔥✨'),
                (7, 'aé東🚀b');
            """
        )

        # 5. Collation guard cases (binary column + NOCASE column).
        con.execute(
            """
            CREATE TABLE t_collation_cases (
                k_id INTEGER,
                s_bin VARCHAR,
                s_nc VARCHAR COLLATE NOCASE
            );
            INSERT INTO t_collation_cases VALUES
                (0, 'Alpha', 'Alpha'),
                (1, 'ALPHA', 'ALPHA'),
                (2, 'alpha', 'alpha'),
                (3, 'xxAbCyy', 'xxAbCyy'),
                (4, 'xxabcyy', 'xxabcyy'),
                (5, 'café', 'café'),
                (6, 'cafe', 'cafe'),
                (7, '', ''),
                (8, NULL, NULL);
            """
        )

        # 6. Skewed Zipf string Top-K table with tie boundaries & filter flag.
        con.execute(
            """
            CREATE TABLE t_bloom_str AS
            SELECT
                i::BIGINT AS k_id,
                (i % 5 <> 0) AS flag,
                CASE
                    WHEN i < 3000 THEN 'heavy_0'
                    WHEN i < 4800 THEN 'heavy_1'
                    WHEN i < 5800 THEN 'heavy_2'
                    WHEN i < 6400 THEN 'tie_grp_' || ((i % 6)::VARCHAR)
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 41 = 1 THEN ''
                    ELSE 'tail_key_' || ((i % 400)::VARCHAR)
                END AS s_key
            FROM range(8192) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


# ---------------------------------------------------------------------------
# Level 0: C ABI Struct Layout Contract
# ---------------------------------------------------------------------------


def test_string_engine_c_abi_struct_layouts():
    assert ctypes.sizeof(TqexTcrColumnView) == 104
    assert ctypes.sizeof(TqexStringSliceDesc) == 24
    assert ctypes.sizeof(TqexStringBloomTopKResult) == 32
    assert ctypes.sizeof(TqexLikePatternDesc) >= 160
    assert TQEX_STRING_ERR_NON_BINARY_COLLATION == -3
    assert TQEX_STRING_LIKE_MAX_SEGMENTS == 16


# ---------------------------------------------------------------------------
# Level 1: Forced-Variant Oracle Matrix Across S1..S5
# ---------------------------------------------------------------------------


def test_level1_string_variants_matrix_vs_duckdb_oracle(tmp_path: Path):
    db_path = _build_string_oracle_db(tmp_path)
    observed, by_col = inspect_duckdb_encodings(db_path, "t_str_matrix")
    for req in ("LOCAL_DICT", "FSST", "UNCOMPRESSED_VARCHAR"):
        assert req in observed, f"missing encoding {req}; observed={observed}, by_col={by_col}"

    queries = [
        OracleQuery(
            "s1_dict_like",
            "SELECT COUNT(*) FROM t_str_matrix WHERE s_dict LIKE '%token_1%'",
        ),
        OracleQuery(
            "s1_fsst_multi_pct",
            "SELECT COUNT(*) FROM t_str_matrix WHERE s_fsst LIKE '%/alpha/%/end'",
            allow_unsupported=True,
        ),
        OracleQuery(
            "s2_uncomp_like",
            "SELECT COUNT(*) FROM t_str_matrix WHERE s_uncomp LIKE '%_tail_marker'",
            allow_unsupported=True,
        ),
        OracleQuery(
            "s3_radix_order_topn",
            "SELECT s_dict, k_id FROM t_str_matrix WHERE s_dict IS NOT NULL "
            "ORDER BY s_dict ASC, k_id ASC LIMIT 12",
            allow_unsupported=True,
        ),
        OracleQuery(
            "s4_dict_strlen_avg",
            "SELECT grp, COUNT(*), AVG(STRLEN(s_dict)) FROM t_str_matrix "
            "WHERE s_dict IS NOT NULL GROUP BY grp ORDER BY grp ASC",
            allow_unsupported=True,
        ),
        OracleQuery(
            "s5_bloom_topk",
            "SELECT s_key, COUNT(*) AS c FROM t_bloom_str WHERE flag "
            "GROUP BY s_key ORDER BY c DESC, s_key ASC LIMIT 10 OFFSET 1",
            allow_unsupported=True,
        ),
    ]

    gpu_dev = detect_gpu_device()
    harness = VariantOracleMatrixHarness(device=gpu_dev or "cpu", cpu_threads=4)
    modes = ("auto", "tqex-gpu") if gpu_dev else ("auto", "tqex-hybrid")
    variants: tuple[str | None, ...] = (None,) + STRING_VARIANTS

    report = harness.run_suite(
        "string_engine_s1_s5",
        queries,
        db_path=db_path,
        variants=variants,
        modes=modes,
        disable_execution_cache=True,
        allow_unsupported=True,
    )
    assert report.passed, (
        f"{report.summary()}\n"
        + "\n".join(
            f"  FAIL {r.query_id} mode={r.mode} var={r.forced_variant}: {r.stage_reason} {r.error}"
            for r in report.failures
        )
    )


# ---------------------------------------------------------------------------
# Level 2: Adversarial String Parity (LIKE traps, Base-257, UTF-8, Collation, Top-K)
# ---------------------------------------------------------------------------


def test_level2_multi_percent_like_cross_row_boundary_traps(tmp_path: Path):
    db_path = _build_string_oracle_db(tmp_path)
    queries = [
        OracleQuery(
            "trap_cross_row_foo_bar",
            "SELECT k_id, s_txt FROM t_like_traps WHERE s_txt LIKE '%foo%bar%' ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "trap_backtrack_abababc",
            "SELECT k_id FROM t_like_traps WHERE s_txt LIKE '%ab%abc%' ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "trap_repeated_a",
            "SELECT k_id FROM t_like_traps WHERE s_txt LIKE '%a%a%a%a%' ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "trap_anchored_not_like",
            "SELECT k_id FROM t_like_traps WHERE s_txt NOT LIKE 'pre%suf' ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "trap_underscore_wildcard",
            "SELECT k_id FROM t_like_traps WHERE s_txt LIKE 'a_b%c_d' ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "trap_empty_and_all_pct",
            "SELECT COUNT(*) FILTER (WHERE s_txt LIKE '%%'), "
            "COUNT(*) FILTER (WHERE s_txt LIKE '') FROM t_like_traps",
            allow_unsupported=True,
        ),
    ]

    # Verify the cross-row boundary trap ground truth directly: rows 0 ('prefix_foo')
    # and 1 ('bar_suffix') MUST NOT match '%foo%bar%'; only row 2 matches!
    oracle_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        matched_ids = [
            r[0]
            for r in oracle_con.execute(
                "SELECT k_id FROM t_like_traps WHERE s_txt LIKE '%foo%bar%' ORDER BY k_id"
            ).fetchall()
        ]
        assert matched_ids == [2]
    finally:
        oracle_con.close()

    harness = VariantOracleMatrixHarness(device=detect_gpu_device() or "cpu", cpu_threads=4)
    report = harness.run_suite(
        "like_boundary_traps",
        queries,
        db_path=db_path,
        variants=(None, "str.s1_compressed", "str.s2_tcr_flat"),
        modes=("auto",),
    )
    assert report.passed, report.summary()


def test_level2_base257_boundary_lengths_and_nul_ordering(tmp_path: Path):
    # First verify exact Base-257 7-byte mathematical monotonicity including embedded \x00.
    short_samples = [
        b"",
        b"\x00",
        b"\x00\x00",
        b"\x00a",
        b"a",
        b"ab",
        b"abc\x00efg",
        b"abcdef",
        b"abcdefg",
        b"\xff" * 7,
    ]
    sorted_bytes = sorted(short_samples)
    keys = [_base257_reference_key(s) for s in sorted_bytes]
    assert keys == sorted(keys) and len(set(keys)) == len(keys), (
        "Base-257 7-byte keys must strictly preserve exact lexicographical order with NUL bytes"
    )
    # 7-byte key fits comfortably in uint64: 257^7 - 1 < 2^57 < 2^64.
    assert max(keys) < (1 << 57)

    db_path = _build_string_oracle_db(tmp_path)
    queries = [
        OracleQuery(
            "radix_order_asc",
            "SELECT k_id, s_txt FROM t_radix_bounds ORDER BY s_txt ASC NULLS FIRST, k_id ASC",
            allow_unsupported=True,
        ),
        OracleQuery(
            # Exclude k_id=8 ('abcdefg\x00') from DuckDB multi-key DESC oracle comparison because
            # upstream DuckDB 1.3.0 Radix::EncodeStringDataPrefix zero-pads short strings and
            # collides trailing NUL with EOS in DESC ties; strict Base-257 DESC ordering of
            # 'abcdefg\x00' > 'abcdefg' is verified directly below against exact binary order.
            "radix_order_desc",
            "SELECT k_id, s_txt FROM t_radix_bounds WHERE k_id <> 8 ORDER BY s_txt DESC NULLS LAST, k_id ASC",
            allow_unsupported=True,
        ),
        OracleQuery(
            "radix_range_cmp",
            "SELECT k_id FROM t_radix_bounds WHERE s_txt >= 'abcdefg' AND s_txt <= 'abcdefgb' "
            "ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "radix_64byte_tie",
            "SELECT k_id FROM t_radix_bounds WHERE s_txt > repeat('k', 63) || 'a' ORDER BY k_id",
            allow_unsupported=True,
        ),
    ]
    dev = detect_gpu_device() or "cpu"
    harness = VariantOracleMatrixHarness(device=dev, cpu_threads=4)
    report = harness.run_suite(
        "base257_boundaries",
        queries,
        db_path=db_path,
        variants=(None, "str.s2_tcr_flat", "str.s3_radix257"),
        modes=("auto",),
    )
    assert report.passed, report.summary()

    # On GPU Base-257 sort, verify strict lexicographical DESC order for trailing NUL:
    # 'abcdefg\x00' > 'abcdefg' (matching DuckDB's own scalar '>' operator).
    if detect_gpu_device():
        with tqex.connect(db_path, mode="tqex-gpu", device=dev, read_only=True, cpu_threads=4) as con:
            desc_rows = con.execute(
                "SELECT k_id, s_txt FROM t_radix_bounds ORDER BY s_txt DESC NULLS LAST, k_id ASC"
            ).fetchall()
        non_null = [r for r in desc_rows if r[1] is not None]
        nulls = [r for r in desc_rows if r[1] is None]
        expected_non_null = sorted(
            non_null,
            key=lambda r: tuple(-(b + 1) for b in r[1].encode("utf-8")) + (0, r[0]),
        )
        assert desc_rows == expected_non_null + nulls
        idx_nul = [r[0] for r in desc_rows].index(8)
        idx_plain = [r[0] for r in desc_rows].index(6)
        assert idx_nul < idx_plain, f"Base-257 DESC must place 'abcdefg\\x00' before 'abcdefg': {desc_rows}"


def test_level2_utf8_strlen_vs_length_and_substring_parity(tmp_path: Path):
    db_path = _build_string_oracle_db(tmp_path)
    oracle_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        # Confirm STRLEN (bytes) strictly differs from LENGTH (UTF-8 codepoints) on multi-byte rows.
        row_mix = oracle_con.execute(
            "SELECT STRLEN(s_txt), LENGTH(s_txt), SUBSTRING(s_txt, 2, 3) "
            "FROM t_utf8_ops WHERE k_id = 7"
        ).fetchone()
        assert row_mix == (11, 5, "é東🚀")
    finally:
        oracle_con.close()

    queries = [
        OracleQuery(
            "utf8_len_vs_strlen",
            "SELECT k_id, STRLEN(s_txt), LENGTH(s_txt) FROM t_utf8_ops ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "utf8_substr_mid",
            "SELECT k_id, SUBSTRING(s_txt, 2, 3), SUBSTR(s_txt, 2) FROM t_utf8_ops ORDER BY k_id",
            allow_unsupported=True,
        ),
        OracleQuery(
            "utf8_substr_edge_idx",
            "SELECT k_id, SUBSTRING(s_txt, 0, 2), SUBSTRING(s_txt, -2, 2), "
            "SUBSTRING(s_txt, 99, 5) FROM t_utf8_ops ORDER BY k_id",
            allow_unsupported=True,
        ),
    ]
    harness = VariantOracleMatrixHarness(device=detect_gpu_device() or "cpu", cpu_threads=4)
    report = harness.run_suite(
        "utf8_ops",
        queries,
        db_path=db_path,
        variants=(None, "str.s1_compressed", "str.s2_tcr_flat"),
        modes=("auto",),
    )
    assert report.passed, report.summary()


def test_level2_collate_nocase_fail_closed_parity(tmp_path: Path):
    db_path = _build_string_oracle_db(tmp_path)
    collation_sqls = [
        "SELECT COUNT(*) FROM t_collation_cases WHERE s_bin COLLATE NOCASE LIKE '%abc%'",
        "SELECT COUNT(*) FROM t_collation_cases WHERE s_bin COLLATE NOCASE = 'alpha'",
        "SELECT COUNT(*) FROM t_collation_cases WHERE s_nc LIKE '%abc%'",
        "SELECT COUNT(*) FROM t_collation_cases WHERE s_nc = 'alpha'",
        "SELECT COUNT(*) FROM t_collation_cases WHERE s_bin COLLATE NOACCENT = 'cafe'",
    ]

    oracle_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected = [oracle_con.execute(sql).fetchall() for sql in collation_sqls]
    finally:
        oracle_con.close()
    assert expected == [[(2,)], [(3,)], [(2,)], [(3,)], [(2,)]]

    # Under auto mode, TQEX must fail closed to DuckDB and return exact case/accent-insensitive results.
    dev = detect_gpu_device() or "cpu"
    with tqex.connect(db_path, mode="auto", device=dev, read_only=True, cpu_threads=4) as conn:
        for sql, exp in zip(collation_sqls, expected):
            got = conn.execute(sql).fetchall()
            ok, reason = compare_query_results(got, exp, sql, db_path=db_path)
            assert ok, f"auto-mode collation mismatch on {sql}: got={got} want={exp} ({reason})"

    # Under strict require_native mode, either exact Oracle parity or explicit fail-closed error.
    strict_mode = "tqex-gpu" if detect_gpu_device() else "tqex-hybrid"
    with tqex.connect(
        db_path, mode=strict_mode, device=dev, read_only=True, require_native=True, cpu_threads=4
    ) as conn:
        for sql, exp in zip(collation_sqls, expected):
            try:
                got = conn.execute(sql).fetchall()
            except duckdb.Error as exc:
                msg = str(exc)
                assert (
                    "UNSUPPORTED" in msg
                    or "NATIVE_PLAN_UNAVAILABLE" in msg
                    or "COLLATION" in msg
                    or "NotImplementedException" in type(exc).__name__
                ), f"unexpected non-fail-closed error on {sql}: {exc}"
            else:
                ok, reason = compare_query_results(got, exp, sql, db_path=db_path)
                assert ok, f"strict-mode collation silent corruption on {sql}: got={got} want={exp} ({reason})"


def test_level2_bloom_topk_exactness_and_tie_boundaries(tmp_path: Path):
    db_path = _build_string_oracle_db(tmp_path)
    queries = [
        OracleQuery(
            "bloom_topk_exact_top5",
            "SELECT s_key, COUNT(*) AS c FROM t_bloom_str WHERE flag "
            "GROUP BY s_key ORDER BY c DESC LIMIT 5",
            allow_unsupported=True,
        ),
        OracleQuery(
            "bloom_topk_tie_offset",
            "SELECT s_key, COUNT(*) AS c FROM t_bloom_str WHERE flag "
            "GROUP BY s_key ORDER BY c DESC LIMIT 6 OFFSET 3",
            allow_unsupported=True,
        ),
        OracleQuery(
            "bloom_topk_unfiltered",
            "SELECT s_key, COUNT(*) AS c FROM t_bloom_str "
            "GROUP BY s_key ORDER BY c DESC LIMIT 8",
            allow_unsupported=True,
        ),
    ]
    harness = VariantOracleMatrixHarness(device=detect_gpu_device() or "cpu", cpu_threads=4)
    report = harness.run_suite(
        "bloom_topk_exactness",
        queries,
        db_path=db_path,
        variants=(None, "str.s5_bloom_topk"),
        modes=("auto",),
    )
    assert report.passed, report.summary()


# ---------------------------------------------------------------------------
# Level 3: Direct ctypes Zero-LibTorch C ABI Verification (tqex_string_*_v1)
# ---------------------------------------------------------------------------


def _require_string_engine_symbols() -> tuple[ctypes.CDLL, _GpuMem]:
    lib = _load_string_engine_lib()
    if lib is None:
        pytest.skip(
            "tqex_string_*_v1 symbols not yet present in libtqex_rocm_fast.so "
            "(expected before native string engine merge)"
        )
    rt_info = _find_gpu_runtime()
    if rt_info is None:
        pytest.skip("GPU runtime library (libcudart / libamdhip64) not available")
    mem = _GpuMem(rt_info[0], rt_info[1])
    if mem.device_count() < 1:
        pytest.skip("No GPU device available for direct ctypes string engine test")
    return lib, mem


def test_level3_ctypes_string_abi_version_and_collation_fail_closed():
    lib, mem = _require_string_engine_symbols()
    try:
        lib.tqex_string_engine_abi_version_v1.argtypes = []
        lib.tqex_string_engine_abi_version_v1.restype = ctypes.c_uint32
        assert lib.tqex_string_engine_abi_version_v1() == TQEX_STRING_ENGINE_ABI_VERSION

        str_col = _upload_flat_varchar_col(mem, [b"Alpha", b"beta", b"abc"])
        out_view = TqexTcrColumnView()
        out_view.data = mem.alloc(3)
        out_view.row_count = 3
        out_view.dtype = TQEX_TCR_BOOL
        out_view.storage_kind = TQEX_TCR_STORAGE_FLAT

        pat = TqexLikePatternDesc()
        pat.collation_is_non_binary = 1

        # S1 & S2 must strictly return TQEX_STRING_ERR_NON_BINARY_COLLATION (-3).
        for fn_name in ("tqex_string_eval_compressed_v1", "tqex_string_tcr_flat_eval_v1"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                ctypes.POINTER(TqexTcrColumnView),
                ctypes.c_int32,
                ctypes.POINTER(TqexLikePatternDesc),
                ctypes.POINTER(TqexStringSliceDesc),
                ctypes.POINTER(TqexTcrColumnView),
                ctypes.c_int32,
            ]
            fn.restype = ctypes.c_int32
            rc = fn(
                ctypes.byref(str_col),
                TQEX_STR_OP_CONTAINS,
                ctypes.byref(pat),
                None,
                ctypes.byref(out_view),
                0,
            )
            assert rc == TQEX_STRING_ERR_NON_BINARY_COLLATION, f"{fn_name} rc={rc}"

        # S3 radix257_keys must fail closed on non-binary collation.
        lib.tqex_string_radix257_keys_v1.argtypes = [
            ctypes.POINTER(TqexTcrColumnView),
            ctypes.c_uint8,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
        ]
        lib.tqex_string_radix257_keys_v1.restype = ctypes.c_int32
        d_keys = mem.alloc(3 * 8)
        all_exact = ctypes.c_uint8(0)
        rc_s3 = lib.tqex_string_radix257_keys_v1(
            ctypes.byref(str_col), 1, d_keys, None, ctypes.byref(all_exact), 0
        )
        assert rc_s3 == TQEX_STRING_ERR_NON_BINARY_COLLATION

        # S5 bloom_topk must fail closed on non-binary collation.
        lib.tqex_string_bloom_topk_v1.argtypes = [
            ctypes.POINTER(TqexTcrColumnView),
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(TqexStringBloomTopKResult),
            ctypes.c_int32,
        ]
        lib.tqex_string_bloom_topk_v1.restype = ctypes.c_int32
        h_ids = np.zeros(4, dtype=np.uint32)
        h_cnts = np.zeros(4, dtype=np.uint64)
        res = TqexStringBloomTopKResult()
        res.h_winner_row_ids = int(h_ids.ctypes.data)
        res.h_winner_counts = int(h_cnts.ctypes.data)
        res.capacity = 4
        res.limit_k = 4
        rc_s5 = lib.tqex_string_bloom_topk_v1(
            ctypes.byref(str_col), None, 1, ctypes.byref(res), 0
        )
        assert rc_s5 == TQEX_STRING_ERR_NON_BINARY_COLLATION
    finally:
        mem.free_all()


def test_level3_ctypes_s2_like_cross_row_trap_and_s3_radix257():
    lib, mem = _require_string_engine_symbols()
    try:
        # Cross-row boundary trap: "prefix_foo" immediately followed by "bar_suffix".
        rows = [b"prefix_foo", b"bar_suffix", b"xx_foo_mid_bar_yy", None, b""]
        str_col = _upload_flat_varchar_col(mem, rows)

        pat_buf = np.frombuffer(b"foobar", dtype=np.uint8)
        pat = TqexLikePatternDesc()
        pat.pattern_bytes = int(pat_buf.ctypes.data)
        pat.total_pattern_bytes = 6
        pat.num_segments = 2
        pat.seg_offsets[0] = 0
        pat.seg_lengths[0] = 3
        pat.seg_offsets[1] = 3
        pat.seg_lengths[1] = 3
        pat.anchored_start = 0
        pat.anchored_end = 0
        pat.negated = 0
        pat.collation_is_non_binary = 0

        d_out = mem.alloc(len(rows))
        d_out_valid = mem.alloc(8)
        out_view = TqexTcrColumnView()
        out_view.data = d_out
        out_view.valid_bits = d_out_valid
        out_view.row_count = len(rows)
        out_view.dtype = TQEX_TCR_BOOL
        out_view.storage_kind = TQEX_TCR_STORAGE_FLAT

        lib.tqex_string_tcr_flat_eval_v1.argtypes = [
            ctypes.POINTER(TqexTcrColumnView),
            ctypes.c_int32,
            ctypes.POINTER(TqexLikePatternDesc),
            ctypes.POINTER(TqexStringSliceDesc),
            ctypes.POINTER(TqexTcrColumnView),
            ctypes.c_int32,
        ]
        lib.tqex_string_tcr_flat_eval_v1.restype = ctypes.c_int32
        rc = lib.tqex_string_tcr_flat_eval_v1(
            ctypes.byref(str_col),
            TQEX_STR_OP_LIKE_MULTI_PERCENT,
            ctypes.byref(pat),
            None,
            ctypes.byref(out_view),
            0,
        )
        assert rc == TQEX_STRING_OK
        got = mem.download(d_out, len(rows), np.uint8)
        assert list(got[:3]) == [0, 0, 1] and int(got[4]) == 0

        # S3 Base-257 boundary lengths (0, 1, 7, 8, 64 + embedded NUL).
        b_rows = [b"", b"\x00", b"a", b"abcdefg", b"abcdefg\x00", b"k" * 63 + b"a"]
        b_col = _upload_flat_varchar_col(mem, b_rows)
        d_keys = mem.alloc(len(b_rows) * 8)
        all_exact = ctypes.c_uint8(1)
        lib.tqex_string_radix257_keys_v1.argtypes = [
            ctypes.POINTER(TqexTcrColumnView),
            ctypes.c_uint8,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
        ]
        lib.tqex_string_radix257_keys_v1.restype = ctypes.c_int32
        rc_k = lib.tqex_string_radix257_keys_v1(
            ctypes.byref(b_col), 0, d_keys, None, ctypes.byref(all_exact), 0
        )
        assert rc_k == TQEX_STRING_OK
        assert all_exact.value == 0  # len 8 and 64 strings exist
        gpu_keys = mem.download(d_keys, len(b_rows), np.uint64)
        for i in range(4):
            assert int(gpu_keys[i]) == _base257_reference_key(b_rows[i])
    finally:
        mem.free_all()


def test_level3_zero_libtorch_isolation_subprocess():
    if not FAST_GPU_LIB.is_file():
        pytest.skip("libtqex_rocm_fast.so absent (CPU-only build)")
    probe_code = (
        "import ctypes, pathlib, sys; "
        f"lib = ctypes.CDLL({str(FAST_GPU_LIB)!r}); "
        "fn = getattr(lib, 'tqex_string_engine_abi_version_v1', None); "
        "ver = fn() if fn is not None else 0; "
        "maps = pathlib.Path('/proc/self/maps').read_text(encoding='utf-8', errors='replace'); "
        "assert 'libtorch' not in maps.lower(), 'libtorch must never be loaded by string engine'; "
        "print('OK', ver)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items()},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
