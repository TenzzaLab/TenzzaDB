# SPDX-License-Identifier: Apache-2.0
"""Pure-ctypes C ABI tests for OP5 general GPU Sort & Top-N polish.

Zero LibTorch / PyTorch imports; all GPU memory goes through ``EngineGpuMemory``.
Verifies:
  1. Exact bit-range tightened DoubleBuffer radix sort across ALL fixed dtypes
     (BOOL, I8, U8, I16, U16, I32, U32, F32, I64, U64, F64) with ASC/DESC,
     NULLS FIRST/LAST, -0.0/+0.0, NaN, +/-Inf, INT64_MIN/MAX, UINT64_MAX,
     and SC-19d double-buffer selector parity.
  2. Adjacent narrow fixed-key packing inside ``gpu_multi_key_sort.hip`` (mixed
     ASC/DESC, NULLS FIRST/LAST, nullable & non-null, <=64b packed & >64b split).
  3. Slimmer VARCHAR sort across all 4 length tiers (max_len == 0, <= 7, 8..12
     covering m=1..5 / sbits=9..41, and > 12 shared 7B & 12B prefixes) in both
     non-German (< 4096) and German (>= 4096) regimes.
  4. Single-pass block-level monotonic atomic threshold & SMEM Bitonic Top-K
     finalizer strictly obeying all 5 P1-4 invariants:
       - target = K + OFFSET (never bare K)
       - sparse filter bitmask (< target active rows/block) never over-tightens
       - == boundary ties retained for secondary keys & stable_tiebreak
       - torn-free NULL-tier handling (NULLS FIRST & NULLS LAST crossing rank)
       - compact_cap overflow fallback to exact 16-bit radix cascade
     plus <= 4096 SMEM finalizer vs > 4096 RunMultiKeySort & expr-filtered Top-K.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from tenzza._probe import find_engine_library, is_gpu_available  # noqa: E402
from tests.c_abi.engine_mem import EngineGpuMemory  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen Pure-C11 Constants & Struct Mirrors
# ---------------------------------------------------------------------------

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

TENZZA_STORAGE_FLAT = 0

TENZZA_ORDER_ASC = 0
TENZZA_ORDER_DESC = 1
TENZZA_ORDER_NULLS_FIRST = 0
TENZZA_ORDER_NULLS_LAST = 2

TENZZA_SORT_OK = 0

TENZZA_EXPR_MAX_INSTRUCTIONS = 64
TENZZA_EXPR_MAX_CONST_STRINGS = 16
TENZZA_EXPR_CONST_STRING_POOL_BYTES = 256
TENZZA_EOP_COLUMN = 1
TENZZA_EOP_CONSTANT = 2
TENZZA_EOP_ADD = 3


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


class TenzzaTableDesc(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("row_count", ctypes.c_uint64),
        ("cols", ctypes.POINTER(TenzzaColumnView)),
    ]


class TenzzaSortKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("order_flags", ctypes.c_uint32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("use_exact_lex_dict", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class TenzzaSortPlanDesc(ctypes.Structure):
    _fields_ = [
        ("num_keys", ctypes.c_uint32),
        ("stable_tiebreak", ctypes.c_uint8),
        ("has_limit", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("keys", ctypes.POINTER(TenzzaSortKeySpec)),
    ]


class TenzzaExprInstr(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("dst_reg", ctypes.c_uint8),
        ("src0_reg", ctypes.c_uint8),
        ("src1_reg", ctypes.c_uint8),
        ("src2_reg", ctypes.c_uint8),
        ("result_type", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("aux_u8", ctypes.c_uint8),
        ("imm_i64", ctypes.c_int64),
        ("imm_u64", ctypes.c_uint64),
    ]


class TenzzaExprStringLit(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
    ]


class TenzzaExprProgramDesc(ctypes.Structure):
    _fields_ = [
        ("num_instructions", ctypes.c_uint16),
        ("output_reg", ctypes.c_uint8),
        ("output_dtype", ctypes.c_uint8),
        ("num_inputs", ctypes.c_uint8),
        ("max_live_regs", ctypes.c_uint8),
        ("num_string_lits", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("string_pool_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("string_lits", TenzzaExprStringLit * TENZZA_EXPR_MAX_CONST_STRINGS),
        ("string_pool", ctypes.c_uint8 * TENZZA_EXPR_CONST_STRING_POOL_BYTES),
        ("instructions", TenzzaExprInstr * TENZZA_EXPR_MAX_INSTRUCTIONS),
    ]


assert ctypes.sizeof(TenzzaColumnView) == 160
assert ctypes.sizeof(TenzzaTableDesc) == 24
assert ctypes.sizeof(TenzzaSortKeySpec) == 12
assert ctypes.sizeof(TenzzaSortPlanDesc) == 32

_LIB_PATH = find_engine_library()
pytestmark = pytest.mark.skipif(
    _LIB_PATH is None or not is_gpu_available(),
    reason="OP5 C ABI tests require libtenzza_engine and an active GPU",
)


@pytest.fixture(scope="module")
def sort_lib() -> ctypes.CDLL:
    assert _LIB_PATH is not None
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.tenzza_sort_multi_key_filtered.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaSortPlanDesc),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    ]
    lib.tenzza_sort_multi_key_filtered.restype = ctypes.c_int32
    lib.tenzza_sort_multi_key_expr_filtered.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaSortPlanDesc),
        ctypes.POINTER(ctypes.POINTER(TenzzaExprProgramDesc)),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
    ]
    lib.tenzza_sort_multi_key_expr_filtered.restype = ctypes.c_int32
    return lib


# ---------------------------------------------------------------------------
# Helpers: Bitmask, Column Upload, Exact DuckDB Total-Order Oracle
# ---------------------------------------------------------------------------


def _pack_bitmask(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=np.bool_)
    n = m.shape[0]
    n_words = (n + 63) // 64
    words = np.zeros(max(1, n_words), dtype=np.uint64)
    padded = np.zeros(max(1, n_words) * 64, dtype=np.uint8)
    padded[:n] = m.astype(np.uint8)
    bits = padded.reshape(-1, 64)
    for b in range(64):
        words |= bits[:, b].astype(np.uint64) << np.uint64(b)
    return words


def _upload_fixed_col(
    mem: EngineGpuMemory,
    arr: np.ndarray,
    dtype_id: int,
    valid: np.ndarray | None = None,
) -> TenzzaColumnView:
    c_arr = np.ascontiguousarray(arr)
    d_data = mem.upload(c_arr)
    d_valid = mem.upload(_pack_bitmask(valid)) if valid is not None else 0
    v = TenzzaColumnView()
    v.d_data = d_data
    v.d_valid_bits = d_valid if valid is not None else None
    v.row_count = int(c_arr.shape[0])
    v.byte_count = int(c_arr.nbytes)
    v.dtype = int(dtype_id)
    v.storage_kind = TENZZA_STORAGE_FLAT
    v.has_nulls = 1 if valid is not None else 0
    return v


def _upload_varchar_col(
    mem: EngineGpuMemory,
    values: list[bytes | None],
    force_null_mask: bool = False,
) -> TenzzaColumnView:
    n = len(values)
    has_nulls = force_null_mask or any(x is None for x in values)
    valid = np.array([x is not None for x in values], dtype=np.bool_)
    chunks: list[bytes] = []
    offs = np.empty(n + 1, dtype=np.uint32)
    cur = 0
    for i, val in enumerate(values):
        offs[i] = cur
        if val is not None:
            chunks.append(val)
            cur += len(val)
    offs[n] = cur
    raw = b"".join(chunks)
    data_arr = np.frombuffer(raw, dtype=np.uint8) if raw else np.zeros(1, dtype=np.uint8)
    d_data = mem.upload(data_arr)
    d_offs = mem.upload(offs)
    d_valid = mem.upload(_pack_bitmask(valid)) if has_nulls else 0
    v = TenzzaColumnView()
    v.d_data = d_data
    v.d_offs = d_offs
    v.d_lens = None
    v.d_valid_bits = d_valid if has_nulls else None
    v.row_count = n
    v.byte_count = len(raw)
    v.dtype = TENZZA_DTYPE_VARCHAR
    v.storage_kind = TENZZA_STORAGE_FLAT
    v.has_nulls = 1 if has_nulls else 0
    return v


def _f32_total_order_key(x: float) -> int:
    f = float(np.float32(x))
    if math.isnan(f):
        return 0xFFFFFFFF
    if f == 0.0:
        return 0x80000000
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    return (bits ^ 0xFFFFFFFF) if (bits & 0x80000000) else (bits ^ 0x80000000)


def _f64_total_order_key(x: float) -> int:
    f = float(x)
    if math.isnan(f):
        return 0xFFFFFFFFFFFFFFFF
    if f == 0.0:
        return 0x8000000000000000
    bits = struct.unpack("<Q", struct.pack("<d", f))[0]
    return (
        (bits ^ 0xFFFFFFFFFFFFFFFF)
        if (bits & 0x8000000000000000)
        else (bits ^ 0x8000000000000000)
    )


class _DescBytes:
    __slots__ = ("b",)

    def __init__(self, b: bytes) -> None:
        self.b = b

    def __lt__(self, other: _DescBytes) -> bool:
        return self.b > other.b

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _DescBytes) and self.b == other.b


def _oracle_sort_rows(
    cols_data: list[tuple[int, Any, np.ndarray | None]],
    key_specs: list[tuple[int, int]],
    active_mask: np.ndarray | None = None,
    has_limit: bool = False,
    limit_k: int = 0,
    offset_m: int = 0,
    stable: bool = True,
) -> np.ndarray:
    n = len(cols_data[0][1])
    rows = (
        [i for i in range(n) if active_mask[i]]
        if active_mask is not None
        else list(range(n))
    )

    def row_key(r: int) -> tuple[Any, ...]:
        parts: list[Any] = []
        for cidx, flags in key_specs:
            dt, data, valid = cols_data[cidx]
            desc = (flags & TENZZA_ORDER_DESC) != 0
            nl = (flags & TENZZA_ORDER_NULLS_LAST) != 0
            is_null = (valid is not None and not valid[r]) or (
                dt == TENZZA_DTYPE_VARCHAR and data[r] is None
            )
            if is_null:
                tier = 1 if nl else 0
                parts.append((tier, 0))
                continue
            tier = 0 if nl else 1
            if dt == TENZZA_DTYPE_VARCHAR:
                val = _DescBytes(data[r]) if desc else data[r]
                parts.append((tier, val))
            elif dt == TENZZA_DTYPE_F32:
                k = _f32_total_order_key(float(data[r]))
                parts.append((tier, -k if desc else k))
            elif dt == TENZZA_DTYPE_F64:
                k = _f64_total_order_key(float(data[r]))
                parts.append((tier, -k if desc else k))
            else:
                v = int(data[r])
                parts.append((tier, -v if desc else v))
        if stable:
            parts.append(r)
        return tuple(parts)

    rows.sort(key=row_key)
    if has_limit:
        rows = rows[offset_m : offset_m + limit_k]
    return np.array(rows, dtype=np.uint32)


def _run_gpu_sort(
    lib: ctypes.CDLL,
    mem: EngineGpuMemory,
    views: list[TenzzaColumnView],
    key_specs: list[tuple[int, int]],
    active_mask: np.ndarray | None = None,
    has_limit: bool = False,
    limit_k: int = 0,
    offset_m: int = 0,
    stable: bool = True,
) -> np.ndarray:
    n = int(views[0].row_count)
    col_arr = (TenzzaColumnView * len(views))(*views)
    tbl = TenzzaTableDesc()
    tbl.num_cols = len(views)
    tbl.row_count = n
    tbl.cols = col_arr

    specs = (TenzzaSortKeySpec * len(key_specs))()
    for i, (cidx, flags) in enumerate(key_specs):
        specs[i].col_idx = cidx
        specs[i].order_flags = flags
        specs[i].collation_is_non_binary = 0
        specs[i].use_exact_lex_dict = 0

    plan = TenzzaSortPlanDesc()
    plan.num_keys = len(key_specs)
    plan.stable_tiebreak = 1 if stable else 0
    plan.has_limit = 1 if has_limit else 0
    plan.limit_k = int(limit_k)
    plan.offset_m = int(offset_m)
    plan.keys = specs

    d_mask = mem.upload(_pack_bitmask(active_mask)) if active_mask is not None else 0
    out_cap = max(1, int(limit_k) if has_limit else n)
    d_out = mem.alloc(out_cap * 4)
    h_cnt = ctypes.c_uint64(0)
    rc = lib.tenzza_sort_multi_key_filtered(
        ctypes.byref(tbl),
        ctypes.byref(plan),
        ctypes.c_void_p(d_mask) if d_mask else None,
        ctypes.c_void_p(d_out),
        ctypes.byref(h_cnt),
        0,
    )
    assert rc == TENZZA_SORT_OK, f"tenzza_sort_multi_key_filtered failed rc={rc}"
    cnt = int(h_cnt.value)
    if cnt == 0:
        return np.empty(0, dtype=np.uint32)
    return mem.download(d_out, cnt, np.uint32)


# ---------------------------------------------------------------------------
# 1. Exact Bit-Range Double-Buffer Radix Sort Across All Dtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 17, 1024])
def test_bit_range_double_buffer_all_dtypes(sort_lib: ctypes.CDLL, n: int) -> None:
    rng = np.random.default_rng(1000 + n)
    dtype_specs: list[tuple[int, np.ndarray]] = [
        (TENZZA_DTYPE_BOOL, rng.integers(0, 2, size=n, dtype=np.uint8)),
        (TENZZA_DTYPE_I8, rng.integers(-128, 128, size=n, dtype=np.int8)),
        (TENZZA_DTYPE_U8, rng.integers(0, 256, size=n, dtype=np.uint8)),
        (TENZZA_DTYPE_I16, rng.integers(-32768, 32768, size=n, dtype=np.int16)),
        (TENZZA_DTYPE_U16, rng.integers(0, 65536, size=n, dtype=np.uint16)),
        (TENZZA_DTYPE_I32, rng.integers(-(1 << 31), (1 << 31), size=n, dtype=np.int32)),
        (TENZZA_DTYPE_U32, rng.integers(0, 1 << 32, size=n, dtype=np.uint32)),
        (
            TENZZA_DTYPE_I64,
            rng.integers(-(1 << 62), 1 << 62, size=n, dtype=np.int64),
        ),
        (
            TENZZA_DTYPE_U64,
            rng.integers(0, (1 << 63) - 1, size=n, dtype=np.uint64),
        ),
        (TENZZA_DTYPE_F32, rng.standard_normal(n).astype(np.float32)),
        (TENZZA_DTYPE_F64, rng.standard_normal(n).astype(np.float64)),
    ]
    if n >= 17:
        dtype_specs[7][1][:4] = np.array(
            [-(1 << 63), (1 << 63) - 1, 0, -1], dtype=np.int64
        )
        dtype_specs[8][1][:3] = np.array(
            [0, (1 << 64) - 1, 1 << 63], dtype=np.uint64
        )
        f32_specials = np.array(
            [-0.0, +0.0, float("-inf"), float("+inf"), float("nan"), -0.0, float("nan")],
            dtype=np.float32,
        )
        dtype_specs[9][1][: len(f32_specials)] = f32_specials
        f64_specials = np.array(
            [+0.0, -0.0, float("nan"), float("+inf"), float("-inf"), -0.0, float("nan")],
            dtype=np.float64,
        )
        dtype_specs[10][1][: len(f64_specials)] = f64_specials

    valid_mask = (rng.random(n) > 0.2) if n > 1 else np.array([True], dtype=np.bool_)
    if n >= 17:
        valid_mask[0] = False
        valid_mask[1] = True

    mem = EngineGpuMemory(sort_lib, device_id=0)
    try:
        for dt, arr in dtype_specs:
            for nullable in (False, True):
                v_arr = valid_mask if nullable else None
                for flags in (
                    TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST,
                    TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST,
                ):
                    view = _upload_fixed_col(mem, arr, dt, v_arr)
                    got = _run_gpu_sort(sort_lib, mem, [view], [(0, flags)])
                    exp = _oracle_sort_rows([(dt, arr, v_arr)], [(0, flags)])
                    np.testing.assert_array_equal(
                        got, exp, err_msg=f"dt={dt} n={n} nullable={nullable} flags={flags}"
                    )
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 2. Adjacent Narrow Fixed-Key Packing Inside Engine
# ---------------------------------------------------------------------------


def test_adjacent_narrow_fixed_key_packing(sort_lib: ctypes.CDLL) -> None:
    n = 4096
    rng = np.random.default_rng(202605)
    c_bool = rng.integers(0, 2, size=n, dtype=np.uint8)
    c_i8 = rng.integers(-4, 5, size=n, dtype=np.int8)
    c_u16 = rng.integers(0, 12, size=n, dtype=np.uint16)
    c_i32 = rng.integers(-20, 21, size=n, dtype=np.int32)
    c_f32 = rng.choice(
        np.array([-0.0, +0.0, -1.5, 1.5, float("nan"), float("-inf")], dtype=np.float32),
        size=n,
    )
    c_i64 = rng.integers(-10, 11, size=n, dtype=np.int64)

    v_bool = rng.random(n) > 0.25
    v_i8 = rng.random(n) > 0.2
    v_u16 = rng.random(n) > 0.2
    v_i32 = rng.random(n) > 0.15
    v_f32 = rng.random(n) > 0.2
    v_i64 = rng.random(n) > 0.25

    mem = EngineGpuMemory(sort_lib, device_id=0)
    try:
        # Case A: 4 narrow nullable keys packing into 1 pass (2+9+17+33 = 61 <= 64 bits)
        cols_a = [
            (TENZZA_DTYPE_BOOL, c_bool, v_bool),
            (TENZZA_DTYPE_I8, c_i8, v_i8),
            (TENZZA_DTYPE_U16, c_u16, v_u16),
            (TENZZA_DTYPE_I32, c_i32, v_i32),
        ]
        views_a = [_upload_fixed_col(mem, a, dt, vm) for dt, a, vm in cols_a]
        specs_a = [
            (0, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST),
            (1, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
            (2, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST),
            (3, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST),
        ]
        got_a = _run_gpu_sort(sort_lib, mem, views_a, specs_a)
        exp_a = _oracle_sort_rows(cols_a, specs_a)
        np.testing.assert_array_equal(got_a, exp_a)

        # Case B: Mixed narrow + nullable I64 (65 bits, separate pass) + F32 + non-null I32
        cols_b = [
            (TENZZA_DTYPE_I8, c_i8, v_i8),
            (TENZZA_DTYPE_I64, c_i64, v_i64),
            (TENZZA_DTYPE_F32, c_f32, v_f32),
            (TENZZA_DTYPE_I32, c_i32, None),
            (TENZZA_DTYPE_I32, c_i32, None),
        ]
        views_b = [_upload_fixed_col(mem, a, dt, vm) for dt, a, vm in cols_b]
        specs_b = [
            (0, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST),
            (1, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST),
            (2, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
            (3, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST),
            (4, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
        ]
        got_b = _run_gpu_sort(sort_lib, mem, views_b, specs_b)
        exp_b = _oracle_sort_rows(cols_b, specs_b)
        np.testing.assert_array_equal(got_b, exp_b)

        # Case C: 2 nullable I32 (33 + 33 = 66 > 64 -> must stay 2 separate 33-bit passes)
        cols_c = [
            (TENZZA_DTYPE_I32, c_i32, v_i32),
            (TENZZA_DTYPE_I32, (c_i32 * -1).astype(np.int32), v_i8),
        ]
        views_c = [_upload_fixed_col(mem, a, dt, vm) for dt, a, vm in cols_c]
        specs_c = [
            (0, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST),
            (1, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
        ]
        got_c = _run_gpu_sort(sort_lib, mem, views_c, specs_c)
        exp_c = _oracle_sort_rows(cols_c, specs_c)
        np.testing.assert_array_equal(got_c, exp_c)
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 3. Slimmer VARCHAR Sort (max_len == 0, <= 7, 8..12, > 12; Non-German & German)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [512, 4608])
def test_slimmer_varchar_length_tiers(sort_lib: ctypes.CDLL, n: int) -> None:
    rng = np.random.default_rng(3000 + n)
    sec_i32 = rng.integers(-50, 51, size=n, dtype=np.int32)
    sec_v = rng.random(n) > 0.15

    # Tier 0: max_len == 0 (empty strings + NULLs)
    tier0: list[bytes | None] = [None if (i % 3 == 0) else b"" for i in range(n)]

    # Tier 1: max_len <= 7 (skip suffix5 & ResolveRuns), includes embedded NUL
    vocab1: list[bytes | None] = [
        None,
        b"",
        b"a",
        b"a\x00",
        b"ab",
        b"abcdef",
        b"abcdefg",
        b"abcdef\xff",
        b"zzzzzzz",
    ]
    tier1 = [vocab1[int(i)] for i in rng.integers(0, len(vocab1), size=n)]

    # Tier 2: exact max_len in {8, 9, 10, 11, 12} (exercises m=1..5, sbits=9..41, skips ResolveRuns)
    tier2_cases: list[tuple[int, list[bytes | None]]] = []
    for target_len in (8, 10, 12):
        pfx = b"same7__"
        vocab2: list[bytes | None] = [None, b"", pfx, b"other__"]
        for ch in (b"a", b"b", b"\x00", b"\xff"):
            for ln in range(8, target_len + 1):
                vocab2.append(pfx + ch * (ln - 7))
        tier2_cases.append(
            (target_len, [vocab2[int(i)] for i in rng.integers(0, len(vocab2), size=n)])
        )

    # Tier 3: max_len > 12 with shared 7B & 12B prefixes (triggers ResolveRuns p12)
    p12 = b"prefix_12_by"
    vocab3: list[bytes | None] = [
        None,
        b"",
        b"prefix_",
        p12,
        p12 + b"0",
        p12 + b"1",
        p12 + b"1_extra_long_tail_alpha",
        p12 + b"1_extra_long_tail_beta",
        p12 + b"\x00tail",
        p12 + b"\xfftail",
    ]
    tier3 = [vocab3[int(i)] for i in rng.integers(0, len(vocab3), size=n)]

    all_cases: list[tuple[str, list[bytes | None]]] = [
        ("max_len_0", tier0),
        ("max_len_7", tier1),
        *[(f"max_len_{tl}", arr) for tl, arr in tier2_cases],
        ("max_len_gt12", tier3),
    ]

    mem = EngineGpuMemory(sort_lib, device_id=0)
    try:
        v_sec = _upload_fixed_col(mem, sec_i32, TENZZA_DTYPE_I32, sec_v)
        for label, sdata in all_cases:
            v_str = _upload_varchar_col(mem, sdata, force_null_mask=True)
            for sflag in (
                TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST,
                TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST,
            ):
                specs = [
                    (0, sflag),
                    (1, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST),
                ]
                got = _run_gpu_sort(sort_lib, mem, [v_str, v_sec], specs)
                exp = _oracle_sort_rows(
                    [
                        (TENZZA_DTYPE_VARCHAR, sdata, None),
                        (TENZZA_DTYPE_I32, sec_i32, sec_v),
                    ],
                    specs,
                )
                np.testing.assert_array_equal(
                    got, exp, err_msg=f"{label} n={n} sflag={sflag}"
                )
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 4. Top-K Dynamic Monotonic Threshold & SMEM Bitonic Finalizer (All 5 P1-4 Invariants)
# ---------------------------------------------------------------------------


def test_topk_dynamic_threshold_and_smem_finalizer_invariants(sort_lib: ctypes.CDLL) -> None:
    n = 80_000  # > kTopKMinRows (65536)
    rng = np.random.default_rng(40505)

    k0 = rng.integers(100, 50_000, size=n, dtype=np.int64)
    # Plant exact boundary tie block right at rank K+OFFSET (~50):
    # 30 rows strictly < 50, 200 rows tied at 50!
    k0[:30] = np.arange(0, 30, dtype=np.int64)
    k0[30:230] = 50
    perm = rng.permutation(n)
    k0 = k0[perm]
    k1 = rng.integers(-1000, 1001, size=n, dtype=np.int32)

    mem = EngineGpuMemory(sort_lib, device_id=0)
    try:
        v_k0 = _upload_fixed_col(mem, k0, TENZZA_DTYPE_I64)
        v_k1 = _upload_fixed_col(mem, k1, TENZZA_DTYPE_I32)

        # Invariant 1 (target = K + OFFSET) & Invariant 3 (== boundary ties broken by k1 & stable_tiebreak)
        for flags0 in (
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST,
            TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST,
        ):
            specs = [
                (0, flags0),
                (1, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST),
            ]
            got = _run_gpu_sort(
                sort_lib, mem, [v_k0, v_k1], specs, has_limit=True, limit_k=25, offset_m=35
            )
            exp = _oracle_sort_rows(
                [(TENZZA_DTYPE_I64, k0, None), (TENZZA_DTYPE_I32, k1, None)],
                specs,
                has_limit=True,
                limit_k=25,
                offset_m=35,
            )
            np.testing.assert_array_equal(got, exp, err_msg=f"tie+offset flags0={flags0}")

        # Invariant 2: Sparse filter bitmask with < target active rows per CTA block,
        # and the globally smallest keys placed near the END of the array!
        k0_sparse = np.full(n, 1_000_000, dtype=np.int64)
        sparse_mask = np.zeros(n, dtype=np.bool_)
        # Put 2 active rows every 1024 rows in the first 70K rows (keys 500..1000)
        for pos in range(0, 70_000, 512):
            sparse_mask[pos] = True
            k0_sparse[pos] = 500 + (pos % 400)
        # Hide the true global top-60 rows inside the last 5,000 rows!
        for j in range(60):
            idx = 74_000 + j * 80
            sparse_mask[idx] = True
            k0_sparse[idx] = j // 3  # includes ties!
        v_sp0 = _upload_fixed_col(mem, k0_sparse, TENZZA_DTYPE_I64)
        specs_sp = [(0, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST), (1, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST)]
        got_sp = _run_gpu_sort(
            sort_lib,
            mem,
            [v_sp0, v_k1],
            specs_sp,
            active_mask=sparse_mask,
            has_limit=True,
            limit_k=20,
            offset_m=30,
        )
        exp_sp = _oracle_sort_rows(
            [(TENZZA_DTYPE_I64, k0_sparse, None), (TENZZA_DTYPE_I32, k1, None)],
            specs_sp,
            active_mask=sparse_mask,
            has_limit=True,
            limit_k=20,
            offset_m=30,
        )
        np.testing.assert_array_equal(got_sp, exp_sp)

        # Invariant 4: Torn-free NULL-tier handling crossing rank K + OFFSET (NULLS FIRST & LAST)
        # Include INT64_MIN (rk == 0ULL) alongside NULLs to verify NULL vs INT64_MIN separation!
        k0_null = k0.copy()
        k0_null[:25] = -(1 << 63)
        k0_null[25:50] = (1 << 63) - 1
        valid_cross = np.ones(n, dtype=np.bool_)
        valid_cross[100:140] = False  # 40 NULLs crossing target=60!
        v_kn = _upload_fixed_col(mem, k0_null, TENZZA_DTYPE_I64, valid_cross)
        for f0 in (
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST,
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST,
            TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST,
            TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST,
        ):
            specs_n = [(0, f0), (1, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST)]
            got_n = _run_gpu_sort(
                sort_lib, mem, [v_kn, v_k1], specs_n, has_limit=True, limit_k=30, offset_m=25
            )
            exp_n = _oracle_sort_rows(
                [(TENZZA_DTYPE_I64, k0_null, valid_cross), (TENZZA_DTYPE_I32, k1, None)],
                specs_n,
                has_limit=True,
                limit_k=30,
                offset_m=25,
            )
            np.testing.assert_array_equal(got_n, exp_n, err_msg=f"null_cross f0={f0}")

        # Invariant 5: Massive tie (all 80,000 rows tied on k0) forcing cascade / fallback
        k0_all_tie = np.full(n, 777, dtype=np.int64)
        v_tie = _upload_fixed_col(mem, k0_all_tie, TENZZA_DTYPE_I64)
        specs_t = [
            (0, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
            (1, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
        ]
        got_t = _run_gpu_sort(
            sort_lib, mem, [v_tie, v_k1], specs_t, has_limit=True, limit_k=20, offset_m=15
        )
        exp_t = _oracle_sort_rows(
            [(TENZZA_DTYPE_I64, k0_all_tie, None), (TENZZA_DTYPE_I32, k1, None)],
            specs_t,
            has_limit=True,
            limit_k=20,
            offset_m=15,
        )
        np.testing.assert_array_equal(got_t, exp_t)

        # F64 Top-K with -0.0, +0.0, -Inf, +Inf, NaN, NULL crossing boundary
        f64_arr = rng.standard_normal(n).astype(np.float64)
        f64_arr[:15] = float("-inf")
        f64_arr[15:30] = -0.0
        f64_arr[30:45] = +0.0
        f64_arr[45:60] = float("+inf")
        f64_arr[60:80] = float("nan")
        f64_valid = np.ones(n, dtype=np.bool_)
        f64_valid[80:105] = False
        v_f64 = _upload_fixed_col(mem, f64_arr, TENZZA_DTYPE_F64, f64_valid)
        for f0 in (
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST,
            TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST,
        ):
            specs_f = [(0, f0), (1, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST)]
            got_f = _run_gpu_sort(
                sort_lib, mem, [v_f64, v_k1], specs_f, has_limit=True, limit_k=25, offset_m=15
            )
            exp_f = _oracle_sort_rows(
                [(TENZZA_DTYPE_F64, f64_arr, f64_valid), (TENZZA_DTYPE_I32, k1, None)],
                specs_f,
                has_limit=True,
                limit_k=25,
                offset_m=15,
            )
            np.testing.assert_array_equal(got_f, exp_f, err_msg=f"f64_topk f0={f0}")

        # Large-K (> 4096 candidates -> RunMultiKeySort) vs Small-K (<= 4096 -> SMEM Bitonic finalizer)
        # on long shared-prefix VARCHAR (> 12B) + secondary key
        p12 = b"long_prefix_"
        svals: list[bytes | None] = [
            (p12 + f"{(i * 2654435761) & 0xFFFF:04x}_tail".encode())
            if (i % 500 != 0)
            else None
            for i in range(n)
        ]
        # Inject shared 12-byte prefix ties right at the bottom & top!
        for j in range(40):
            svals[j * 17] = b"0000000_same12_" + f"{40 - j:03d}".encode()
            svals[j * 17 + 1] = b"zzzzzzz_same12_" + f"{j:03d}".encode()
        v_str = _upload_varchar_col(mem, svals, force_null_mask=True)
        for lim, off, f0 in (
            (20, 10, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
            (20, 10, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST),
            (5000, 100, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
        ):
            specs_v = [(0, f0), (1, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST)]
            got_v = _run_gpu_sort(
                sort_lib, mem, [v_str, v_k1], specs_v, has_limit=True, limit_k=lim, offset_m=off
            )
            exp_v = _oracle_sort_rows(
                [(TENZZA_DTYPE_VARCHAR, svals, None), (TENZZA_DTYPE_I32, k1, None)],
                specs_v,
                has_limit=True,
                limit_k=lim,
                offset_m=off,
            )
            np.testing.assert_array_equal(got_v, exp_v, err_msg=f"vc_topk lim={lim} f0={f0}")
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 5. Expr-Filtered Top-K Dynamic Threshold Parity
# ---------------------------------------------------------------------------


def test_topk_expr_filtered_dynamic_threshold(sort_lib: ctypes.CDLL) -> None:
    n = 75_000
    rng = np.random.default_rng(50505)
    col0 = rng.integers(-5000, 5000, size=n, dtype=np.int64)
    valid0 = rng.random(n) > 0.1
    fmask = rng.random(n) > 0.6

    # Inline E3 program: col0 + 7 (I64)
    prog = TenzzaExprProgramDesc()
    prog.num_instructions = 3
    prog.output_reg = 2
    prog.output_dtype = TENZZA_DTYPE_I64
    prog.num_inputs = 1
    prog.max_live_regs = 3
    prog.instructions[0] = TenzzaExprInstr(TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 0, 0)
    prog.instructions[1] = TenzzaExprInstr(TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0, 0, 7, 0)
    prog.instructions[2] = TenzzaExprInstr(TENZZA_EOP_ADD, 2, 0, 1, 0, TENZZA_DTYPE_I64, 0, 0, 0, 0)

    mem = EngineGpuMemory(sort_lib, device_id=0)
    try:
        v0 = _upload_fixed_col(mem, col0, TENZZA_DTYPE_I64, valid0)
        col_arr = (TenzzaColumnView * 1)(v0)
        tbl = TenzzaTableDesc(1, 0, n, col_arr)

        spec = (TenzzaSortKeySpec * 1)()
        spec[0].col_idx = 0
        spec[0].order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST
        plan = TenzzaSortPlanDesc(1, 1, 1, (0, 0), 25, 15, spec)

        progs_arr = (ctypes.POINTER(TenzzaExprProgramDesc) * 1)(ctypes.pointer(prog))
        d_mask = mem.upload(_pack_bitmask(fmask))
        d_out = mem.alloc(25 * 4)
        h_cnt = ctypes.c_uint64(0)
        rc = sort_lib.tenzza_sort_multi_key_expr_filtered(
            ctypes.byref(tbl),
            ctypes.byref(plan),
            progs_arr,
            ctypes.c_void_p(d_mask),
            ctypes.c_void_p(d_out),
            ctypes.byref(h_cnt),
            0,
        )
        assert rc == TENZZA_SORT_OK, f"expr_filtered failed rc={rc}"
        got = mem.download(d_out, int(h_cnt.value), np.uint32)
        exp = _oracle_sort_rows(
            [(TENZZA_DTYPE_I64, col0 + 7, valid0)],
            [(0, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_FIRST)],
            active_mask=fmask,
            has_limit=True,
            limit_k=25,
            offset_m=15,
        )
        np.testing.assert_array_equal(got, exp)
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 6. Genuine compact_cap Overflow (> 1_048_576 Tied Rows) -> Radix Cascade Fallback
# ---------------------------------------------------------------------------


def test_topk_compact_cap_overflow_radix_cascade_fallback(sort_lib: ctypes.CDLL) -> None:
    """Exercise P1-4 Invariant #5 genuinely: > kTopKMaxCompactCap (1,048,576) rows tied
    at the boundary so TopKSinglePassDynThreshKernel overflows compact_cap and falls
    back cleanly to the exact 16-bit radix histogram-select cascade."""
    n = 1_150_000
    rng = np.random.default_rng(60606)

    k0 = np.full(n, 500, dtype=np.int64)
    # 15 strict winners (< 500), 1,100,000 rows tied at 500 (> 1,048,576 compact_cap!),
    # and 49,985 rows strictly > 500.
    k0[:15] = np.arange(0, 15, dtype=np.int64)
    k0[1_100_015:] = rng.integers(501, 100_000, size=n - 1_100_015, dtype=np.int64)
    perm = rng.permutation(n)
    k0 = k0[perm]
    k1 = rng.integers(-50_000, 50_001, size=n, dtype=np.int32)

    mem = EngineGpuMemory(sort_lib, device_id=0)
    try:
        v0 = _upload_fixed_col(mem, k0, TENZZA_DTYPE_I64)
        v1 = _upload_fixed_col(mem, k1, TENZZA_DTYPE_I32)
        specs = [
            (0, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
            (1, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST),
        ]
        got = _run_gpu_sort(
            sort_lib, mem, [v0, v1], specs, has_limit=True, limit_k=25, offset_m=20
        )

        # Fast exact vectorized NumPy oracle matching (k0 ASC, k1 DESC, row_id ASC)
        rids = np.arange(n, dtype=np.uint32)
        order = np.lexsort((rids, -k1.astype(np.int64), k0))
        exp = order[20:45].astype(np.uint32)
        np.testing.assert_array_equal(got, exp)
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 7. TopKSmemBitonicFinalizeKernel at Full P = 4096 (2049..4096 Candidates)
# ---------------------------------------------------------------------------


def test_topk_smem_bitonic_finalizer_at_p4096(sort_lib: ctypes.CDLL) -> None:
    """Exercise TopKSmemBitonicFinalizeKernel at P = 4096 across s_t0_bits[127] and
    s_pos[4095], covering both exact cand_cnt == 4096 (zero padding sentinels) and
    partial P = 4096 (limit_k = 2000, offset_m = 1000)."""
    n = 80_000
    rng = np.random.default_rng(70707)
    k1 = rng.integers(-10_000, 10_001, size=n, dtype=np.int32)

    mem = EngineGpuMemory(sort_lib, device_id=0)
    try:
        v1 = _upload_fixed_col(mem, k1, TENZZA_DTYPE_I32)

        # Case A: Exact cand_cnt == 4096 (20 NULLs + 20 rows < 100 + 4056 tied at 100)
        # Exercises s_t0_bits[0..127] and s_pos[0..4095] at exact full SMEM capacity.
        k0_exact = rng.integers(101, 500_000, size=n, dtype=np.int64)
        valid_exact = np.ones(n, dtype=np.bool_)
        k0_exact[:20] = 0
        valid_exact[:20] = False  # 20 NULLs
        k0_exact[20:40] = np.arange(1, 21, dtype=np.int64)  # 20 strict < 100
        k0_exact[40:4096] = 100  # 4056 tied at 100 -> total <= 100 is exact 4096!
        perm_a = rng.permutation(n)
        k0_exact = k0_exact[perm_a]
        valid_exact = valid_exact[perm_a]
        v0_a = _upload_fixed_col(mem, k0_exact, TENZZA_DTYPE_I64, valid_exact)

        for flags0 in (
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST,
            TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST,
        ):
            specs_a = [
                (0, flags0),
                (1, TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST),
            ]
            got_a = _run_gpu_sort(
                sort_lib, mem, [v0_a, v1], specs_a, has_limit=True, limit_k=50, offset_m=50
            )
            exp_a = _oracle_sort_rows(
                [(TENZZA_DTYPE_I64, k0_exact, valid_exact), (TENZZA_DTYPE_I32, k1, None)],
                specs_a,
                has_limit=True,
                limit_k=50,
                offset_m=50,
            )
            np.testing.assert_array_equal(got_a, exp_a, err_msg=f"p4096_exact flags0={flags0}")

        # Case B: limit_k = 2000, offset_m = 1000 (target = 3000 -> P = 4096 with padding)
        k0_part = rng.integers(0, 1_000_000, size=n, dtype=np.int64)
        valid_part = rng.random(n) > 0.01  # ~800 NULLs crossing rank 3000 under NULLS FIRST
        v0_b = _upload_fixed_col(mem, k0_part, TENZZA_DTYPE_I64, valid_part)
        specs_b = [
            (0, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_FIRST),
            (1, TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST),
        ]
        got_b = _run_gpu_sort(
            sort_lib, mem, [v0_b, v1], specs_b, has_limit=True, limit_k=2000, offset_m=1000
        )
        exp_b = _oracle_sort_rows(
            [(TENZZA_DTYPE_I64, k0_part, valid_part), (TENZZA_DTYPE_I32, k1, None)],
            specs_b,
            has_limit=True,
            limit_k=2000,
            offset_m=1000,
        )
        np.testing.assert_array_equal(got_b, exp_b)
    finally:
        mem.free_all()
