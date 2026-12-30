# SPDX-License-Identifier: Apache-2.0
"""Direct pure-ctypes C ABI tests for OP2 Grouped Agg & COUNT(DISTINCT) Polish.

Zero LibTorch / PyTorch imports; all GPU memory goes through ``EngineGpuMemory``.
Designed to be runnable directly AND under ``compute-sanitizer --tool memcheck`` /
``--tool synccheck`` with 0 errors.

Covers:
  1. ShortStrKey128 single-VARCHAR (<= 15B, NULL vs '', embedded NUL, 15B exact,
     16B overflow fallback to generic, binary collation fail-closed guard).
  2. ShortStrKey128 composite (VARCHAR <= 11B + nullable I32, 12B overflow fallback).
  3. Generic/VARCHAR A4 SMEM pre-agg (Tier 1 replicated <= 32, Tier 2 open-addressed
     <= 512) & fused multi-agg (medium NDV, MIN/MAX(VARCHAR), VAR_SAMP, SUM_I128
     overflow promotion past INT64_MAX/MIN).
  4. SmemComb* replicated combiner (num_groups <= 128) + narrow 64-bit SUM_I128/AVG
     carry/borrow promotion to 192-bit on unfused A4 path (forced via MIN(I128)).
  5. A5 radix-partitioned fused multi-agg (batched + single-partition fallback)
     across inline64, inline128, ShortStr128 (incl. >15B fallback), generic keys,
     and COUNT(DISTINCT).
  6. Fast partitioned COUNT(DISTINCT) across Mode 0, Mode 1 (16B AoS + warp dedup +
     INT64_MIN/MAX + F64 -0.0/+0.0/NaN + sampled part_ht_cap low & high density),
     Mode 2 (I128), Mode 3 (VARCHAR), and fused d_slot_gid lookup in A4.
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
# Frozen Pure-C11 ABI Constants & Struct Mirrors
# ---------------------------------------------------------------------------

TENZZA_AGG_OK = 0
TENZZA_AGG_ERR_NON_BINARY_COLLATION = -3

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

TENZZA_STORAGE_FLAT = 0

TENZZA_AGG_VARIANT_AUTO = 0
TENZZA_AGG_VARIANT_A4_GLOBAL_HASH = 5
TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED = 6

TENZZA_AGG_OP_COUNT_STAR = 0
TENZZA_AGG_OP_COUNT = 1
TENZZA_AGG_OP_SUM_I128 = 2
TENZZA_AGG_OP_SUM_F64 = 3
TENZZA_AGG_OP_AVG = 4
TENZZA_AGG_OP_MIN = 5
TENZZA_AGG_OP_MAX = 6
TENZZA_AGG_OP_COUNT_DISTINCT = 7
TENZZA_AGG_OP_VAR_SAMP = 8

TENZZA_AGG_DISTINCT_AUTO = 0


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


class TenzzaAggKeySpec(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("is_expr", ctypes.c_uint8),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("expr_program_or_null", ctypes.c_void_p),
        ("d_rle_run_lengths_or_null", ctypes.c_void_p),
        ("rle_num_runs", ctypes.c_uint64),
    ]


class TenzzaAggSpec(ctypes.Structure):
    _fields_ = [
        ("agg_op", ctypes.c_int32),
        ("value_col_idx", ctypes.c_uint32),
        ("distinct_tier_hint", ctypes.c_int32),
        ("collation_is_non_binary", ctypes.c_uint8),
        ("has_filter_mask", ctypes.c_uint8),
        ("has_expr_input", ctypes.c_uint8),
        ("val_transform", ctypes.c_uint8),
        ("d_filter_bitmask_or_null", ctypes.c_void_p),
        ("expr_input_or_null", ctypes.c_void_p),
    ]


class TenzzaAggPlanDesc(ctypes.Structure):
    _fields_ = [
        ("variant_hint", ctypes.c_int32),
        ("num_keys", ctypes.c_uint32),
        ("num_aggs", ctypes.c_uint32),
        ("order_by_agg_idx", ctypes.c_uint32),
        ("order_desc", ctypes.c_uint8),
        ("has_limit", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("limit_k", ctypes.c_uint64),
        ("offset_m", ctypes.c_uint64),
        ("ndv_hint", ctypes.c_uint64),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("partition_bits", ctypes.c_uint32),
        ("tile_rows", ctypes.c_uint32),
        ("keys", ctypes.POINTER(TenzzaAggKeySpec)),
        ("aggs", ctypes.POINTER(TenzzaAggSpec)),
        ("d_global_filter_bitmask_or_null", ctypes.c_void_p),
    ]


class TenzzaAggResultDesc(ctypes.Structure):
    _fields_ = [
        ("out_num_groups", ctypes.c_uint64),
        ("capacity_groups", ctypes.c_uint64),
        ("executed_variant", ctypes.c_int32),
        ("spill_triggered", ctypes.c_uint32),
        ("partitions_processed", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("peak_scratch_bytes", ctypes.c_uint64),
        ("d_rep_row_ids_out", ctypes.c_void_p),
        ("out_key_cols", ctypes.POINTER(TenzzaColumnView)),
        ("out_agg_cols", ctypes.POINTER(TenzzaColumnView)),
    ]


# ---------------------------------------------------------------------------
# Engine Loader & Marshaling Helpers
# ---------------------------------------------------------------------------

_ENGINE_LIB: ctypes.CDLL | None = None


def _get_engine() -> ctypes.CDLL:
    global _ENGINE_LIB
    if _ENGINE_LIB is not None:
        return _ENGINE_LIB
    if not is_gpu_available():
        pytest.skip("GPU unavailable")
    lib_path = find_engine_library()
    if not lib_path:
        pytest.skip("libtenzza_engine not built")
    lib = ctypes.CDLL(str(lib_path))
    lib.tenzza_agg_eval.argtypes = [
        ctypes.POINTER(TenzzaTableDesc),
        ctypes.POINTER(TenzzaAggPlanDesc),
        ctypes.POINTER(TenzzaAggResultDesc),
        ctypes.c_int32,
    ]
    lib.tenzza_agg_eval.restype = ctypes.c_int32
    _ENGINE_LIB = lib
    return lib


def _pack_valid_bits(valid: np.ndarray) -> np.ndarray:
    n = int(valid.shape[0])
    nwords = (n + 63) // 64
    words = np.zeros(max(1, nwords), dtype=np.uint64)
    idx = np.nonzero(valid)[0]
    for i in idx:
        words[int(i) >> 6] |= np.uint64(1) << np.uint64(int(i) & 63)
    return words


def _unpack_valid_bits(words: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        out[i] = bool((int(words[i >> 6]) >> (i & 63)) & 1)
    return out


def _upload_fixed_col(
    mem: EngineGpuMemory,
    arr: np.ndarray,
    dtype_code: int,
    valid: np.ndarray | None = None,
) -> TenzzaColumnView:
    v = TenzzaColumnView()
    v.row_count = int(arr.shape[0])
    v.dtype = dtype_code
    v.storage_kind = TENZZA_STORAGE_FLAT
    v.d_data = mem.upload(arr)
    if valid is not None and not bool(np.all(valid)):
        v.has_nulls = 1
        v.d_valid_bits = mem.upload(_pack_valid_bits(valid))
    else:
        v.has_nulls = 0
        v.d_valid_bits = None
    return v


def _upload_i128_col(
    mem: EngineGpuMemory,
    vals: list[int | None],
) -> TenzzaColumnView:
    n = len(vals)
    raw = bytearray(n * 16)
    valid = np.ones(n, dtype=bool)
    for i, x in enumerate(vals):
        if x is None:
            valid[i] = False
        else:
            lo = x & 0xFFFFFFFFFFFFFFFF
            hi = x >> 64
            struct.pack_into("<Qq", raw, i * 16, lo, hi)
    arr = np.frombuffer(raw, dtype=np.uint8)
    v = TenzzaColumnView()
    v.row_count = n
    v.dtype = TENZZA_DTYPE_I128
    v.storage_kind = TENZZA_STORAGE_FLAT
    v.d_data = mem.upload(arr)
    if not bool(np.all(valid)):
        v.has_nulls = 1
        v.d_valid_bits = mem.upload(_pack_valid_bits(valid))
    return v


def _upload_varchar_col(
    mem: EngineGpuMemory,
    vals: list[bytes | None],
) -> TenzzaColumnView:
    n = len(vals)
    offs = np.empty(n + 1, dtype=np.uint32)
    lens = np.empty(n, dtype=np.uint32)
    valid = np.ones(n, dtype=bool)
    chunks: list[bytes] = []
    cur = 0
    for i, b in enumerate(vals):
        offs[i] = cur
        if b is None:
            valid[i] = False
            lens[i] = 0
        else:
            lens[i] = len(b)
            chunks.append(b)
            cur += len(b)
    offs[n] = cur
    buf = np.frombuffer(b"".join(chunks), dtype=np.uint8) if cur > 0 else np.zeros(1, dtype=np.uint8)
    v = TenzzaColumnView()
    v.row_count = n
    v.byte_count = cur
    v.dtype = TENZZA_DTYPE_VARCHAR
    v.storage_kind = TENZZA_STORAGE_FLAT
    v.d_data = mem.upload(buf)
    v.d_offs = mem.upload(offs)
    v.d_lens = mem.upload(lens)
    if not bool(np.all(valid)):
        v.has_nulls = 1
        v.d_valid_bits = mem.upload(_pack_valid_bits(valid))
    return v


def _alloc_out_col(
    mem: EngineGpuMemory,
    cap: int,
    dtype_code: int,
    varchar_bytes: int = 1024 * 1024,
) -> TenzzaColumnView:
    v = TenzzaColumnView()
    v.row_count = cap
    v.dtype = dtype_code
    v.storage_kind = TENZZA_STORAGE_FLAT
    nwords = max(1, (cap + 63) // 64)
    v.d_valid_bits = mem.alloc(nwords * 8, fill_byte=0)
    if dtype_code == TENZZA_DTYPE_VARCHAR:
        v.byte_count = varchar_bytes
        v.d_data = mem.alloc(varchar_bytes, fill_byte=0)
        v.d_offs = mem.alloc((cap + 1) * 4, fill_byte=0)
        v.d_lens = mem.alloc(cap * 4, fill_byte=0)
    else:
        item_sz = {
            TENZZA_DTYPE_I8: 1,
            TENZZA_DTYPE_U8: 1,
            TENZZA_DTYPE_BOOL: 1,
            TENZZA_DTYPE_I16: 2,
            TENZZA_DTYPE_U16: 2,
            TENZZA_DTYPE_I32: 4,
            TENZZA_DTYPE_U32: 4,
            TENZZA_DTYPE_F32: 4,
            TENZZA_DTYPE_I64: 8,
            TENZZA_DTYPE_U64: 8,
            TENZZA_DTYPE_F64: 8,
            TENZZA_DTYPE_I128: 16,
        }[dtype_code]
        v.d_data = mem.alloc(cap * item_sz, fill_byte=0)
    return v


def _read_out_col(mem: EngineGpuMemory, view: TenzzaColumnView, n: int) -> list[Any]:
    nwords = max(1, (n + 63) // 64)
    valid = (
        _unpack_valid_bits(mem.download(int(view.d_valid_bits), nwords, np.uint64), n)
        if view.has_nulls and view.d_valid_bits
        else np.ones(n, dtype=bool)
    )
    if view.dtype == TENZZA_DTYPE_VARCHAR:
        offs = mem.download(int(view.d_offs), n + 1, np.uint32)
        total_b = int(offs[n])
        raw = mem.download(int(view.d_data), total_b, np.uint8).tobytes() if total_b > 0 else b""
        return [None if not valid[i] else raw[int(offs[i]) : int(offs[i + 1])] for i in range(n)]
    if view.dtype == TENZZA_DTYPE_I128:
        raw = mem.download(int(view.d_data), n * 16, np.uint8).tobytes()
        out: list[Any] = []
        for i in range(n):
            if not valid[i]:
                out.append(None)
            else:
                lo, hi = struct.unpack_from("<Qq", raw, i * 16)
                out.append((hi << 64) | lo)
        return out
    np_dt = {
        TENZZA_DTYPE_I8: np.int8,
        TENZZA_DTYPE_I16: np.int16,
        TENZZA_DTYPE_I32: np.int32,
        TENZZA_DTYPE_I64: np.int64,
        TENZZA_DTYPE_U8: np.uint8,
        TENZZA_DTYPE_U16: np.uint16,
        TENZZA_DTYPE_U32: np.uint32,
        TENZZA_DTYPE_U64: np.uint64,
        TENZZA_DTYPE_F32: np.float32,
        TENZZA_DTYPE_F64: np.float64,
    }[view.dtype]
    arr = mem.download(int(view.d_data), n, np_dt)
    return [None if not valid[i] else arr[i].item() for i in range(n)]


def _run_agg(
    lib: ctypes.CDLL,
    mem: EngineGpuMemory,
    cols: list[TenzzaColumnView],
    key_specs: list[TenzzaAggKeySpec],
    agg_specs: list[TenzzaAggSpec],
    out_agg_dtypes: list[int],
    cap_groups: int,
    *,
    variant: int = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
    ndv_hint: int = 0,
    vram_budget_bytes: int = 0,
    partition_bits: int = 0,
    expect_rc: int = TENZZA_AGG_OK,
) -> tuple[int, TenzzaAggResultDesc, list[list[Any]], list[list[Any]]]:
    col_arr = (TenzzaColumnView * len(cols))(*cols)
    tbl = TenzzaTableDesc(num_cols=len(cols), row_count=cols[0].row_count, cols=col_arr)
    k_arr = (TenzzaAggKeySpec * len(key_specs))(*key_specs)
    a_arr = (TenzzaAggSpec * len(agg_specs))(*agg_specs)

    plan = TenzzaAggPlanDesc()
    plan.variant_hint = variant
    plan.num_keys = len(key_specs)
    plan.num_aggs = len(agg_specs)
    plan.order_by_agg_idx = 0xFFFFFFFF
    plan.ndv_hint = ndv_hint
    plan.vram_budget_bytes = vram_budget_bytes
    plan.partition_bits = partition_bits
    plan.keys = k_arr
    plan.aggs = a_arr

    out_k = (TenzzaColumnView * len(key_specs))(
        *[_alloc_out_col(mem, cap_groups, cols[ks.col_idx].dtype) for ks in key_specs]
    )
    out_a = (TenzzaColumnView * len(agg_specs))(
        *[_alloc_out_col(mem, cap_groups, dt) for dt in out_agg_dtypes]
    )
    res = TenzzaAggResultDesc()
    res.capacity_groups = cap_groups
    res.out_key_cols = out_k
    res.out_agg_cols = out_a

    rc = int(lib.tenzza_agg_eval(ctypes.byref(tbl), ctypes.byref(plan), ctypes.byref(res), 0))
    mem.sync()
    assert rc == expect_rc, f"tenzza_agg_eval rc={rc}, expected={expect_rc}"
    if rc != TENZZA_AGG_OK:
        return rc, res, [], []
    ng = int(res.out_num_groups)
    k_vals = [_read_out_col(mem, out_k[i], ng) for i in range(len(key_specs))]
    a_vals = [_read_out_col(mem, out_a[i], ng) for i in range(len(agg_specs))]
    return rc, res, k_vals, a_vals


def _group_map(k_vals: list[list[Any]], a_vals: list[list[Any]]) -> dict[tuple[Any, ...], tuple[Any, ...]]:
    ng = len(k_vals[0]) if k_vals else 0
    out: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for i in range(ng):
        k = tuple(col[i] for col in k_vals)
        v = tuple(col[i] for col in a_vals)
        assert k not in out, f"Duplicate group key emitted: {k!r}"
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# 1. ShortStrKey128 Single-VARCHAR: NULL vs "", embedded NUL, 15B, 16B fallback
# ---------------------------------------------------------------------------


def test_short_str128_single_varchar_null_empty_boundary_and_overflow() -> None:
    lib = _get_engine()
    mem = EngineGpuMemory(lib)
    try:
        # Case A: <= 15B keys with NULL, "", embedded NUL, and exact 15B boundaries (pre-agg path)
        vocab = [
            None,
            b"",
            b"a",
            b"\x00",
            b"a\x00b",
            b"a\x00c",
            b"0123456789abcde",
            b"0123456789abcdf",
        ]
        n = 4096
        s_rows = [vocab[i % len(vocab)] for i in range(n)]
        v_rows = np.array([(i % 100) - 30 for i in range(n)], dtype=np.int64)
        v_valid = np.array([(i % 11) != 0 for i in range(n)], dtype=bool)

        cols = [
            _upload_varchar_col(mem, s_rows),
            _upload_fixed_col(mem, v_rows, TENZZA_DTYPE_I64, v_valid),
        ]
        ks = [TenzzaAggKeySpec(col_idx=0)]
        # Case A1: <= 15B keys WITHOUT VAR_SAMP so A4SmemPreAggInline128Kernel<*, true> executes!
        aggs_preagg = [
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=1),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=1),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=1),
        ]
        _, _, kv_pa, av_pa = _run_agg(
            lib,
            mem,
            cols,
            ks,
            aggs_preagg,
            [
                TENZZA_DTYPE_I64,
                TENZZA_DTYPE_I128,
                TENZZA_DTYPE_F64,
                TENZZA_DTYPE_I64,
                TENZZA_DTYPE_I64,
            ],
            cap_groups=64,
            ndv_hint=16,
        )
        got_pa = _group_map(kv_pa, av_pa)
        assert len(got_pa) == len(vocab)
        for key in vocab:
            idxs = [i for i, x in enumerate(s_rows) if x == key]
            nn = [int(v_rows[i]) for i in idxs if v_valid[i]]
            cstar, s128, avg, mn, mx = got_pa[(key,)]
            assert cstar == len(idxs)
            assert s128 == sum(nn)
            assert math.isclose(avg, sum(nn) / len(nn), rel_tol=1e-9)
            assert mn == min(nn)
            assert mx == max(nn)

        # Case A2: WITH VAR_SAMP so ShortStr128VarPass2Kernel also executes!
        aggs = aggs_preagg + [TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=1)]
        _, _, kv, av = _run_agg(
            lib,
            mem,
            cols,
            ks,
            aggs,
            [
                TENZZA_DTYPE_I64,
                TENZZA_DTYPE_I128,
                TENZZA_DTYPE_F64,
                TENZZA_DTYPE_I64,
                TENZZA_DTYPE_I64,
                TENZZA_DTYPE_F64,
            ],
            cap_groups=64,
            ndv_hint=16,
        )
        got = _group_map(kv, av)
        assert len(got) == len(vocab)
        for key in vocab:
            idxs = [i for i, x in enumerate(s_rows) if x == key]
            nn = [int(v_rows[i]) for i in idxs if v_valid[i]]
            cstar, s128, avg, mn, mx, vs = got[(key,)]
            assert cstar == len(idxs)
            assert s128 == sum(nn)
            assert math.isclose(avg, sum(nn) / len(nn), rel_tol=1e-9)
            assert mn == min(nn)
            assert mx == max(nn)
            mean = sum(nn) / len(nn)
            exp_var = sum((x - mean) ** 2 for x in nn) / (len(nn) - 1)
            assert math.isclose(vs, exp_var, rel_tol=1e-7)

        # Case B: 16-byte overflow late in table triggers d_str_overflow -> generic fallback
        s_ovf = list(s_rows)
        s_ovf[-2] = b"0123456789abcdef"  # 16 bytes
        s_ovf[-1] = b"0123456789abcdeg"  # 16 bytes
        cols_ovf = [
            _upload_varchar_col(mem, s_ovf),
            _upload_fixed_col(mem, v_rows, TENZZA_DTYPE_I64, v_valid),
        ]
        _, _, kv2, av2 = _run_agg(
            lib,
            mem,
            cols_ovf,
            ks,
            aggs[:3],
            [TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, TENZZA_DTYPE_F64],
            cap_groups=64,
            ndv_hint=16,
        )
        got2 = _group_map(kv2, av2)
        assert (b"0123456789abcdef",) in got2
        assert (b"0123456789abcdeg",) in got2
        assert got2[(b"0123456789abcdef",)][0] == 1
        assert got2[(b"0123456789abcdeg",)][0] == 1

        # Case C: Non-binary collation fail-closed guard
        ks_nonbin = [TenzzaAggKeySpec(col_idx=0, collation_is_non_binary=1)]
        _run_agg(
            lib,
            mem,
            cols,
            ks_nonbin,
            aggs[:1],
            [TENZZA_DTYPE_I64],
            cap_groups=64,
            expect_rc=TENZZA_AGG_ERR_NON_BINARY_COLLATION,
        )
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 2. ShortStrKey128 Composite (VARCHAR <= 11B + Non-Null I32 / Nullable I16) + 12B Overflow
# ---------------------------------------------------------------------------


def test_short_str128_composite_varchar_plus_fixed_and_overflow() -> None:
    lib = _get_engine()
    mem = EngineGpuMemory(lib)
    try:
        # Subtest A: VARCHAR <= 11B + NON-NULL I32 (exact 32 bits -> Mode 2 ShortStrKey128!)
        pairs_i32 = [
            (None, 0),
            (None, -2147483648),
            (b"", 0),
            (b"", 2147483647),
            (b"12345678901", -1),  # exact 11 bytes
            (b"12345678901", 42),
            (b"ab\x00cd", 7),
        ]
        n = 3500
        s_rows = [pairs_i32[i % len(pairs_i32)][0] for i in range(n)]
        k_i32 = np.array([pairs_i32[i % len(pairs_i32)][1] for i in range(n)], dtype=np.int32)
        metric = np.arange(1, n + 1, dtype=np.int64)

        cols_nn = [
            _upload_varchar_col(mem, s_rows),
            _upload_fixed_col(mem, k_i32, TENZZA_DTYPE_I32),
            _upload_fixed_col(mem, metric, TENZZA_DTYPE_I64),
        ]
        ks = [TenzzaAggKeySpec(col_idx=0), TenzzaAggKeySpec(col_idx=1)]
        aggs = [
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=2),
        ]
        _, _, kv_nn, av_nn = _run_agg(
            lib,
            mem,
            cols_nn,
            ks,
            aggs,
            [TENZZA_DTYPE_I64, TENZZA_DTYPE_I128],
            cap_groups=64,
            ndv_hint=16,
        )
        got_nn = _group_map(kv_nn, av_nn)
        assert len(got_nn) == len(pairs_i32)
        for p in pairs_i32:
            idxs = [i for i in range(n) if (s_rows[i], int(k_i32[i])) == p]
            assert got_nn[p] == (len(idxs), int(sum(metric[i] for i in idxs)))

        # 12-byte overflow triggers fallback to generic composite key (non-null I32)
        s_ovf_nn = list(s_rows)
        s_ovf_nn[-1] = b"123456789012"  # 12 bytes > 11B composite limit
        cols_nn_ovf = [
            _upload_varchar_col(mem, s_ovf_nn),
            _upload_fixed_col(mem, k_i32, TENZZA_DTYPE_I32),
            _upload_fixed_col(mem, metric, TENZZA_DTYPE_I64),
        ]
        _, _, kv_nn2, av_nn2 = _run_agg(
            lib,
            mem,
            cols_nn_ovf,
            ks,
            aggs,
            [TENZZA_DTYPE_I64, TENZZA_DTYPE_I128],
            cap_groups=64,
            ndv_hint=16,
        )
        got_nn2 = _group_map(kv_nn2, av_nn2)
        assert got_nn2[(b"123456789012", int(k_i32[-1]))] == (1, int(metric[-1]))

        # Subtest B: VARCHAR <= 11B + NULLABLE I16 (16 + 1 = 17 <= 32 bits -> Mode 2 ShortStrKey128!)
        pairs_i16 = [
            (None, None),
            (None, 0),
            (b"", None),
            (b"", 0),
            (b"12345678901", -32768),
            (b"12345678901", 32767),
            (b"ab\x00cd", 7),
        ]
        s_rows_b = [pairs_i16[i % len(pairs_i16)][0] for i in range(n)]
        k_i16 = np.array(
            [0 if pairs_i16[i % len(pairs_i16)][1] is None else pairs_i16[i % len(pairs_i16)][1] for i in range(n)],
            dtype=np.int16,
        )
        k_val = np.array([pairs_i16[i % len(pairs_i16)][1] is not None for i in range(n)], dtype=bool)
        cols_b = [
            _upload_varchar_col(mem, s_rows_b),
            _upload_fixed_col(mem, k_i16, TENZZA_DTYPE_I16, k_val),
            _upload_fixed_col(mem, metric, TENZZA_DTYPE_I64),
        ]
        _, _, kv_b, av_b = _run_agg(
            lib,
            mem,
            cols_b,
            ks,
            aggs,
            [TENZZA_DTYPE_I64, TENZZA_DTYPE_I128],
            cap_groups=64,
            ndv_hint=16,
        )
        got_b = _group_map(kv_b, av_b)
        assert len(got_b) == len(pairs_i16)
        for p in pairs_i16:
            idxs = [i for i in range(n) if (s_rows_b[i], None if not k_val[i] else int(k_i16[i])) == p]
            assert got_b[p] == (len(idxs), int(sum(metric[i] for i in idxs)))

        # 12-byte overflow triggers fallback to generic composite key (nullable I16)
        s_ovf_b = list(s_rows_b)
        s_ovf_b[-1] = b"123456789012"
        cols_b2 = [
            _upload_varchar_col(mem, s_ovf_b),
            _upload_fixed_col(mem, k_i16, TENZZA_DTYPE_I16, k_val),
            _upload_fixed_col(mem, metric, TENZZA_DTYPE_I64),
        ]
        _, _, kv_b2, av_b2 = _run_agg(
            lib,
            mem,
            cols_b2,
            ks,
            aggs,
            [TENZZA_DTYPE_I64, TENZZA_DTYPE_I128],
            cap_groups=64,
            ndv_hint=16,
        )
        got_b2 = _group_map(kv_b2, av_b2)
        last_k = (b"123456789012", None if not k_val[-1] else int(k_i16[-1]))
        assert got_b2[last_k] == (1, int(metric[-1]))
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 3. Generic/VARCHAR A4 SMEM Pre-Agg & Fused Multi-Agg + I128 Overflow
# ---------------------------------------------------------------------------


def test_a4_generic_smem_preagg_and_fused_multi_agg_and_i128_overflow() -> None:
    lib = _get_engine()
    mem = EngineGpuMemory(lib)
    try:
        # > 15B keys so generic path runs directly (bypasses ShortStr128):
        #  - (16, 16, False, False): A4SmemPreAggGenericKernel Tier-1 (4x replicated)
        #  - (180, 256, False, False): A4SmemPreAggGenericKernel Tier-2 (open-addressed)
        #  - (1400, 2048, False, False): A4InsertFusedMultiAggGenericKernel (256-slot SMEM cache)
        #  - (180, 256, True, False): GenericVarPass2Kernel
        #  - (1400, 2048, True, True): Generic 2-pass with MIN/MAX(VARCHAR) + VAR_SAMP
        cases = [
            (16, 16, False, False),
            (180, 256, False, False),
            (1400, 2048, False, False),
            (180, 256, True, False),
            (1400, 2048, True, True),
        ]
        for ndv, ndv_hint, with_var, with_vmm in cases:
            n = 6000
            keys_s = [
                None if (i % ndv == 0) else f"generic_long_key_prefix_{i % ndv:04d}".encode()
                for i in range(n)
            ]
            # Huge signed values that overflow int64 when summed per group!
            big_i64 = np.array(
                [4_000_000_000_000_000_000 if (i % ndv) % 2 == 0 else -4_000_000_000_000_000_000 for i in range(n)],
                dtype=np.int64,
            )
            f64_vals = np.array([float((i % 97) - 40) * 0.5 for i in range(n)], dtype=np.float64)
            vmm_vals = [f"vmm_{9999 - (i % 500):04d}".encode() if (i % 7 != 0) else None for i in range(n)]

            cols = [
                _upload_varchar_col(mem, keys_s),
                _upload_fixed_col(mem, big_i64, TENZZA_DTYPE_I64),
                _upload_fixed_col(mem, f64_vals, TENZZA_DTYPE_F64),
                _upload_varchar_col(mem, vmm_vals),
            ]
            ks = [TenzzaAggKeySpec(col_idx=0)]
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=2),
            ]
            out_dts = [
                TENZZA_DTYPE_I64,
                TENZZA_DTYPE_I128,
                TENZZA_DTYPE_F64,
                TENZZA_DTYPE_F64,
                TENZZA_DTYPE_F64,
            ]
            if with_var:
                aggs.append(TenzzaAggSpec(agg_op=TENZZA_AGG_OP_VAR_SAMP, value_col_idx=2))
                out_dts.append(TENZZA_DTYPE_F64)
            if with_vmm:
                aggs.append(TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=3))
                aggs.append(TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=3))
                out_dts.extend([TENZZA_DTYPE_VARCHAR, TENZZA_DTYPE_VARCHAR])

            _, _, kv, av = _run_agg(
                lib, mem, cols, ks, aggs, out_dts, cap_groups=ndv + 32, ndv_hint=ndv_hint
            )
            got = _group_map(kv, av)
            assert len(got) == ndv

            by_k: dict[bytes | None, list[int]] = {}
            for i, k in enumerate(keys_s):
                by_k.setdefault(k, []).append(i)
            for k, idxs in by_k.items():
                row = got[(k,)]
                xs = [float(f64_vals[i]) for i in idxs]
                m = sum(xs) / len(xs)
                assert row[0] == len(idxs)
                assert row[1] == sum(int(big_i64[i]) for i in idxs)
                assert math.isclose(row[2], m, rel_tol=1e-9, abs_tol=1e-9)
                assert math.isclose(row[3], min(xs), rel_tol=1e-9, abs_tol=1e-9)
                assert math.isclose(row[4], max(xs), rel_tol=1e-9, abs_tol=1e-9)
                col_pos = 5
                if with_var:
                    if len(idxs) >= 2:
                        ev = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
                        assert math.isclose(row[col_pos], ev, rel_tol=1e-7, abs_tol=1e-9)
                    col_pos += 1
                if with_vmm:
                    vs = [vmm_vals[i] for i in idxs if vmm_vals[i] is not None]
                    assert row[col_pos] == (min(vs) if vs else None)
                    assert row[col_pos + 1] == (max(vs) if vs else None)
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 4. SmemComb* Sub-Block Replication & 64-bit -> 192-bit Carry/Borrow Promotion
# ---------------------------------------------------------------------------


def test_smem_combiner_replicated_and_i128_overflow_unfused() -> None:
    lib = _get_engine()
    mem = EngineGpuMemory(lib)
    try:
        # Including MIN(I128) forces CanUseFusedInlineMultiAgg == false -> guarantees
        # A4AggregateRowsKernel + SmemCombSetup(..., num_groups) replicated path!
        for num_groups in (16, 96):
            n = 8192
            keys_i32 = np.array([i % num_groups for i in range(n)], dtype=np.int32)
            # Alternate huge positive & negative I64 values to stress carry AND borrow promotion
            s_i64 = np.array(
                [
                    5_000_000_000_000_000_000
                    if (i % num_groups) % 3 == 0
                    else (-5_000_000_000_000_000_000 if (i % num_groups) % 3 == 1 else (i - n // 2) * 1_000_000_000_000_000)
                    for i in range(n)
                ],
                dtype=np.int64,
            )
            s_u64 = np.array([10_000_000_000_000_000_000 + (i % 7) for i in range(n)], dtype=np.uint64)
            i128_mm = [(1 << 90) + ((i * 17) % 1000) - 500 for i in range(n)]

            cols = [
                _upload_fixed_col(mem, keys_i32, TENZZA_DTYPE_I32),
                _upload_fixed_col(mem, s_i64, TENZZA_DTYPE_I64),
                _upload_fixed_col(mem, s_u64, TENZZA_DTYPE_U64),
                _upload_i128_col(mem, i128_mm),
            ]
            ks = [TenzzaAggKeySpec(col_idx=0)]
            aggs = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=2),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=1),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=3),
            ]
            _, _, kv, av = _run_agg(
                lib,
                mem,
                cols,
                ks,
                aggs,
                [
                    TENZZA_DTYPE_I64,
                    TENZZA_DTYPE_I128,
                    TENZZA_DTYPE_I128,
                    TENZZA_DTYPE_F64,
                    TENZZA_DTYPE_I128,
                ],
                cap_groups=num_groups + 16,
            )
            got = _group_map(kv, av)
            assert len(got) == num_groups
            for g in range(num_groups):
                idxs = list(range(g, n, num_groups))
                exp_s64 = sum(int(s_i64[i]) for i in idxs)
                exp_u64 = sum(int(s_u64[i]) for i in idxs)
                exp_mn = min(i128_mm[i] for i in idxs)
                cstar, got_s64, got_u64, got_avg, got_mn = got[(g,)]
                assert cstar == len(idxs)
                assert got_s64 == exp_s64
                assert got_u64 == exp_u64
                assert math.isclose(got_avg, exp_s64 / len(idxs), rel_tol=1e-9)
                assert got_mn == exp_mn
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 5. A5 Radix-Partitioned Fused Multi-Agg (Batched & Single-Partition) + Distinct
# ---------------------------------------------------------------------------


def test_a5_radix_partitioned_fused_multi_agg_all_modes_and_distinct() -> None:
    lib = _get_engine()
    mem = EngineGpuMemory(lib)
    try:
        n = 12_000
        k_i64_a = np.array([i % 300 for i in range(n)], dtype=np.int64)
        k_i64_b = np.array([(i % 300) * 1000003 for i in range(n)], dtype=np.int64)
        k_short = [None if (i % 300 == 0) else (b"" if (i % 300 == 1) else f"sk_{i % 300:04d}".encode()) for i in range(n)]
        k_ovf = list(k_short)
        k_ovf[-1] = b"overflow_16byte_string_for_a5_fallback"
        k_gen = [None if (i % 300 == 0) else f"generic_long_a5_key_payload_{i % 300:04d}".encode() for i in range(n)]
        val_i64 = np.array([(i % 50) - 20 for i in range(n)], dtype=np.int64)
        dist_i64 = np.array([(i // 300) % 19 + (1 << 40) for i in range(n)], dtype=np.int64)
        vmm_s = [f"str_{i % 25:03d}".encode() for i in range(n)]

        cols = [
            _upload_fixed_col(mem, k_i64_a, TENZZA_DTYPE_I64),
            _upload_fixed_col(mem, k_i64_b, TENZZA_DTYPE_I64),
            _upload_varchar_col(mem, k_short),
            _upload_varchar_col(mem, k_ovf),
            _upload_varchar_col(mem, k_gen),
            _upload_fixed_col(mem, val_i64, TENZZA_DTYPE_I64),
            _upload_fixed_col(mem, dist_i64, TENZZA_DTYPE_I64),
            _upload_varchar_col(mem, vmm_s),
        ]

        # Test ALL 5 key modes WITHOUT MIN(VARCHAR) so A5BatchInsertMultiAggKernel<0,1,2,3> and
        # A5BatchCompactMultiAggKernel genuinely execute (both with and without COUNT(DISTINCT))!
        configs = [
            ("inline64", [TenzzaAggKeySpec(col_idx=0)], [k_i64_a.tolist()]),
            ("inline128", [TenzzaAggKeySpec(col_idx=0), TenzzaAggKeySpec(col_idx=1)], [k_i64_a.tolist(), k_i64_b.tolist()]),
            ("short_str128", [TenzzaAggKeySpec(col_idx=2)], [k_short]),
            ("short_str128_ovf", [TenzzaAggKeySpec(col_idx=3)], [k_ovf]),
            ("generic", [TenzzaAggKeySpec(col_idx=4)], [k_gen]),
        ]
        for label, ks, host_keys in configs:
            by_k: dict[tuple[Any, ...], list[int]] = {}
            for i in range(n):
                kt = tuple(col[i] for col in host_keys)
                by_k.setdefault(kt, []).append(i)

            # (a) Pure batched fused multi-agg (no VMM, no DISTINCT -> zero d_row_slots!)
            aggs_pure = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=5),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_AVG, value_col_idx=5),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=5),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MAX, value_col_idx=5),
            ]
            _, res_p, kv_p, av_p = _run_agg(
                lib,
                mem,
                cols,
                ks,
                aggs_pure,
                [TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, TENZZA_DTYPE_F64, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64],
                cap_groups=512,
                variant=TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED,
                partition_bits=4,
            )
            assert res_p.executed_variant == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, label
            got_p = _group_map(kv_p, av_p)
            assert len(got_p) == len(by_k), label
            for kt, idxs in by_k.items():
                vs = [int(val_i64[i]) for i in idxs]
                cstar, s128, avg, mn, mx = got_p[kt]
                assert cstar == len(idxs), label
                assert s128 == sum(vs), label
                assert math.isclose(avg, sum(vs) / len(vs), rel_tol=1e-9), label
                assert mn == min(vs) and mx == max(vs), label

            # (b) Batched fused multi-agg + COUNT(DISTINCT) (no VMM -> fused multi-agg + fused d_slot_gid!)
            aggs_cd = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_SUM_I128, value_col_idx=5),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=6),
            ]
            _, res_d, kv_d, av_d = _run_agg(
                lib,
                mem,
                cols,
                ks,
                aggs_cd,
                [TENZZA_DTYPE_I64, TENZZA_DTYPE_I128, TENZZA_DTYPE_I64],
                cap_groups=512,
                variant=TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED,
                partition_bits=4,
            )
            assert res_d.executed_variant == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, label
            got_d = _group_map(kv_d, av_d)
            assert len(got_d) == len(by_k), label
            for kt, idxs in by_k.items():
                cstar, s128, cdist = got_d[kt]
                assert cstar == len(idxs), label
                assert s128 == sum(int(val_i64[i]) for i in idxs), label
                assert cdist == len({int(dist_i64[i]) for i in idxs}), label

        # (c) Also verify inline64 + VMM (fused) and generic + VMM (2-pass) in A5
        for label, ks, host_keys in [
            ("inline64_vmm", [TenzzaAggKeySpec(col_idx=0)], [k_i64_a.tolist()]),
            ("generic_vmm", [TenzzaAggKeySpec(col_idx=4)], [k_gen]),
        ]:
            aggs_vmm = [
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
                TenzzaAggSpec(agg_op=TENZZA_AGG_OP_MIN, value_col_idx=7),
            ]
            _, res_v, kv_v, av_v = _run_agg(
                lib,
                mem,
                cols,
                ks,
                aggs_vmm,
                [TENZZA_DTYPE_I64, TENZZA_DTYPE_VARCHAR],
                cap_groups=512,
                variant=TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED,
                partition_bits=4,
            )
            assert res_v.executed_variant == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, label
            got_v = _group_map(kv_v, av_v)
            by_k_v: dict[tuple[Any, ...], list[int]] = {}
            for i in range(n):
                by_k_v.setdefault(tuple(col[i] for col in host_keys), []).append(i)
            for kt, idxs in by_k_v.items():
                assert got_v[kt] == (len(idxs), min(vmm_s[i] for i in idxs)), label
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 6. Fast Partitioned COUNT(DISTINCT) (Modes 0, 1, 2, 3) + Fused d_slot_gid
# ---------------------------------------------------------------------------


def test_fast_partitioned_distinct_modes_and_fused_slot_gid() -> None:
    lib = _get_engine()
    mem = EngineGpuMemory(lib)
    try:
        # N = 24_576 in [16384, 65536) guarantees TryRunFastPartitionedDistinct runs directly
        # across Modes 0, 1, 2, 3, exercising 16-chunk parallel scan, Mode-1 16B AoS +
        # __match_any_sync warp dedup, sampled part_ht_cap (low & high density), and fused d_slot_gid!
        n = 24_576
        num_g = 64
        g_keys = np.array([i % num_g for i in range(n)], dtype=np.int32)

        # Mode 0: I32 values
        m0_vals = np.array([(i // num_g) % 137 for i in range(n)], dtype=np.int32)
        m0_valid = np.array([(i % 13) != 0 for i in range(n)], dtype=bool)

        # Mode 1 (low density -> sampled small part_ht_cap): I64 with INT64_MIN/MAX & NULLs
        m1_lo = np.array(
            [
                np.int64(-9223372036854775808)
                if (i // num_g) % 17 == 0
                else (np.int64(9223372036854775807) if (i // num_g) % 17 == 1 else np.int64((1 << 45) + ((i // num_g) % 17)))
                for i in range(n)
            ],
            dtype=np.int64,
        )
        m1_lo_valid = np.array([(i % 19) != 0 for i in range(n)], dtype=bool)

        # Mode 1 (high density -> forces full cap / overflow retry): unique I64 per row + F64 edge cases
        m1_hi = np.array([(1 << 48) + i for i in range(n)], dtype=np.int64)
        m1_f64 = np.array(
            [
                -0.0 if (i % 5 == 0) else (0.0 if (i % 5 == 1) else (float("nan") if (i % 5 == 2) else float(i % 211)))
                for i in range(n)
            ],
            dtype=np.float64,
        )

        # Mode 2: I128 values
        m2_i128 = [None if (i % 23 == 0) else ((1 << 80) + (i % 97)) for i in range(n)]

        # Mode 3: VARCHAR values (NULL, "", short, and >32B strings)
        m3_vc = [
            None
            if (i % 29 == 0)
            else (
                b""
                if (i % 29 == 1)
                else f"distinct_varchar_payload_segment_{(i // num_g) % 73:03d}_tail_0123456789".encode()
            )
            for i in range(n)
        ]

        cols = [
            _upload_fixed_col(mem, g_keys, TENZZA_DTYPE_I32),
            _upload_fixed_col(mem, m0_vals, TENZZA_DTYPE_I32, m0_valid),
            _upload_fixed_col(mem, m1_lo, TENZZA_DTYPE_I64, m1_lo_valid),
            _upload_fixed_col(mem, m1_hi, TENZZA_DTYPE_I64),
            _upload_fixed_col(mem, m1_f64, TENZZA_DTYPE_F64),
            _upload_i128_col(mem, m2_i128),
            _upload_varchar_col(mem, m3_vc),
        ]
        ks = [TenzzaAggKeySpec(col_idx=0)]
        aggs = [
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=1),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=2),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=3),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=4),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=5),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=6),
        ]
        _, _, kv, av = _run_agg(
            lib,
            mem,
            cols,
            ks,
            aggs,
            [TENZZA_DTYPE_I64] * len(aggs),
            cap_groups=num_g + 16,
            variant=TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
        )
        got = _group_map(kv, av)
        assert len(got) == num_g
        for g in range(num_g):
            idxs = list(range(g, n, num_g))
            exp_m0 = len({int(m0_vals[i]) for i in idxs if m0_valid[i]})
            exp_m1_lo = len({int(m1_lo[i]) for i in idxs if m1_lo_valid[i]})
            exp_m1_hi = len({int(m1_hi[i]) for i in idxs})
            f64_set: set[Any] = set()
            for i in idxs:
                fv = float(m1_f64[i])
                f64_set.add("NaN" if math.isnan(fv) else (0.0 if fv == 0.0 else fv))
            exp_m2 = len({m2_i128[i] for i in idxs if m2_i128[i] is not None})
            exp_m3 = len({m3_vc[i] for i in idxs if m3_vc[i] is not None})
            assert got[(g,)] == (len(idxs), exp_m0, exp_m1_lo, exp_m1_hi, len(f64_set), exp_m2, exp_m3)
    finally:
        mem.free_all()


# ---------------------------------------------------------------------------
# 7. SamplePartDistinctDensityKernel (normal_max_np >= 4096) + 4x Overflow Retry
# ---------------------------------------------------------------------------


def test_fast_partitioned_distinct_sampled_density_and_4x_overflow_retry() -> None:
    lib = _get_engine()
    mem = EngineGpuMemory(lib)
    try:
        # Subtest 1 (Mode 1, many_groups = True): N = 370_000 with num_g = 66_001 (> 65_536)
        # deterministically skips Tier-1 direct hash and enters TryRunFastPartitionedDistinct
        # (num_parts = 16). Group 0 repeats one single value 270,000 times at indices [0..270000)
        # so partition p_max receives ~276,250 items -> exact_max_cap = 1,048,576 ->
        # exact_total_ws = 16 * 16 MiB = 256 MiB >= l2_target * 4 (exceeding the L2 sampling gate
        # even on 72-256 MiB L2 GPUs!). All 16,384 strided sample indices (step = 15, max 245,745)
        # land inside the 270K duplicates -> SamplePartDistinctDensityKernel shrinks part_ht_cap
        # from 1,048,576 down to 1,024, while all other 15 partitions hold ~6,250 unique items,
        # forcing multiple 4x overflow retries (1,024 -> 4,096 -> 16,384)!
        # Exercises 0, -1, INT64_MIN, INT64_MAX, and UINT64_MAX sentinel values.
        n_dup = 270_000
        n_uniq = 100_000
        n = n_dup + n_uniq
        num_g = 66_001  # > 65_536 => many_groups = true => guaranteed TryRunFastPartitionedDistinct

        g_keys = np.empty(n, dtype=np.int32)
        g_keys[:n_dup] = 0
        g_keys[n_dup:] = (np.arange(n_uniq, dtype=np.int32) % (num_g - 1)) + 1

        # Signed I64 with 0, -1, INT64_MIN, INT64_MAX sentinels + unique values
        v_i64 = np.empty(n, dtype=np.int64)
        v_i64[:n_dup] = np.int64(0)
        v_i64[n_dup:] = np.arange(n_uniq, dtype=np.int64) + np.int64(1 << 44)
        v_i64[n_dup + 0] = np.int64(0)
        v_i64[n_dup + 1] = np.int64(-1)
        v_i64[n_dup + 2] = np.int64(-9223372036854775808)
        v_i64[n_dup + 3] = np.int64(9223372036854775807)

        # Unsigned U64 with 0 and UINT64_MAX (= kEmptyInlineKey sentinel!) + unique values
        v_u64 = np.empty(n, dtype=np.uint64)
        v_u64[:n_dup] = np.uint64(0xFFFFFFFFFFFFFFFF)
        v_u64[n_dup:] = np.arange(n_uniq, dtype=np.uint64) + np.uint64(1 << 46)
        v_u64[n_dup + 0] = np.uint64(0)
        v_u64[n_dup + 1] = np.uint64(0xFFFFFFFFFFFFFFFF)

        cols = [
            _upload_fixed_col(mem, g_keys, TENZZA_DTYPE_I32),
            _upload_fixed_col(mem, v_i64, TENZZA_DTYPE_I64),
            _upload_fixed_col(mem, v_u64, TENZZA_DTYPE_U64),
        ]
        ks = [TenzzaAggKeySpec(col_idx=0)]
        aggs = [
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_STAR, value_col_idx=0),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=1),
            TenzzaAggSpec(agg_op=TENZZA_AGG_OP_COUNT_DISTINCT, value_col_idx=2),
        ]
        _, _, kv, av = _run_agg(
            lib,
            mem,
            cols,
            ks,
            aggs,
            [TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64],
            cap_groups=num_g + 1024,
            ndv_hint=num_g,
            variant=TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
        )
        got = _group_map(kv, av)
        assert len(got) == num_g
        assert got[(0,)] == (n_dup, 1, 1)
        # Single-pass O(N) exact oracle over all 66,000 non-zero groups
        exp_cnt = [0] * num_g
        exp_i64: list[set[int]] = [set() for _ in range(num_g)]
        exp_u64: list[set[int]] = [set() for _ in range(num_g)]
        g_tail = g_keys[n_dup:].tolist()
        i64_tail = v_i64[n_dup:].tolist()
        u64_tail = v_u64[n_dup:].tolist()
        for g, vi, vu in zip(g_tail, i64_tail, u64_tail):
            exp_cnt[g] += 1
            exp_i64[g].add(vi)
            exp_u64[g].add(vu)
        for g in range(1, num_g):
            assert got[(g,)] == (exp_cnt[g], len(exp_i64[g]), len(exp_u64[g])), g

        # Subtest 2 (Mode 0, single-group): N0 = 60_000 in [16384, 65536) skips Tier-1 direct
        # hash and enters TryRunFastPartitionedDistinct Mode 0 with normal_max_np >= 20,000 >= 4,096
        # -> SamplePartDistinctDensityKernel shrinks part_ht_cap to 256 -> 4x overflow retries +
        # UINT64_MAX sentinel slot reset across retries!
        n0_dup = 20_000
        n0_uniq = 40_000
        n0 = n0_dup + n0_uniq
        g_single = np.zeros(n0, dtype=np.int32)
        v0_i64 = np.empty(n0, dtype=np.int64)
        v0_i64[:n0_dup] = np.int64(0)
        v0_i64[n0_dup:] = np.arange(n0_uniq, dtype=np.int64) + np.int64(1 << 44)
        v0_i64[n0_dup + 0] = np.int64(0)
        v0_i64[n0_dup + 1] = np.int64(-1)
        v0_i64[n0_dup + 2] = np.int64(-9223372036854775808)
        v0_i64[n0_dup + 3] = np.int64(9223372036854775807)

        v0_u64 = np.empty(n0, dtype=np.uint64)
        v0_u64[:n0_dup] = np.uint64(0xFFFFFFFFFFFFFFFF)
        v0_u64[n0_dup:] = np.arange(n0_uniq, dtype=np.uint64) + np.uint64(1 << 46)
        v0_u64[n0_dup + 0] = np.uint64(0)
        v0_u64[n0_dup + 1] = np.uint64(0xFFFFFFFFFFFFFFFF)

        cols_s = [
            _upload_fixed_col(mem, g_single, TENZZA_DTYPE_I32),
            _upload_fixed_col(mem, v0_i64, TENZZA_DTYPE_I64),
            _upload_fixed_col(mem, v0_u64, TENZZA_DTYPE_U64),
        ]
        _, _, kv_s, av_s = _run_agg(
            lib,
            mem,
            cols_s,
            ks,
            aggs,
            [TENZZA_DTYPE_I64, TENZZA_DTYPE_I64, TENZZA_DTYPE_I64],
            cap_groups=8,
            variant=TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
        )
        got_s = _group_map(kv_s, av_s)
        assert got_s[(0,)] == (n0, int(np.unique(v0_i64).size), int(np.unique(v0_u64).size))
    finally:
        mem.free_all()
