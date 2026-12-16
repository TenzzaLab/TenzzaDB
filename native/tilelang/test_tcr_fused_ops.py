#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & stress tests for TileLang-backed fused TCR GPU operators."""

import ctypes
import os
import sys
import numpy as np

LIB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "build",
    "libtqex_rocm_fast.so",
)

kPacketRows = 1 << 16

FIXED_FILTER_COUNT_I16 = 0
FIXED_REDUCE_1COL_I16 = 1
FIXED_REDUCE_2COL_I16 = 2
FIXED_REDUCE_1COL_I64_128 = 3
FIXED_MINMAX_I32 = 4
FIXED_REDUCE_2COL_I64_128 = 5

PRED_NE = 0
PRED_EQ = 1
PRED_GT = 2
PRED_LT = 3


class FixedReduceSlot(ctypes.Structure):
    _fields_ = [
        ("col0", ctypes.c_void_p),
        ("col1", ctypes.c_void_p),
        ("valid", ctypes.POINTER(ctypes.c_uint8)),
    ]


class FixedReduceResult(ctypes.Structure):
    _fields_ = [
        ("sum0_lo", ctypes.c_int64),
        ("sum0_hi", ctypes.c_int64),
        ("count0", ctypes.c_int64),
        ("sum1", ctypes.c_int64),
        ("sum1_hi", ctypes.c_int64),
        ("count1", ctypes.c_int64),
        ("min_i32", ctypes.c_int32),
        ("max_i32", ctypes.c_int32),
    ]


class FixedReduceAPI(ctypes.Structure):
    _fields_ = [
        ("create", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint, ctypes.c_int32, ctypes.c_int32)),
        ("acquire_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(FixedReduceSlot))),
        ("submit_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int32)),
        ("finish", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(FixedReduceResult))),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class DistinctI64Slot(ctypes.Structure):
    _fields_ = [
        ("values", ctypes.POINTER(ctypes.c_int64)),
        ("valid", ctypes.POINTER(ctypes.c_uint8)),
    ]


class DistinctI64API(ctypes.Structure):
    _fields_ = [
        ("create", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64)),
        ("acquire_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(DistinctI64Slot))),
        ("submit_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int32)),
        ("finish", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class PairHeavySlot(ctypes.Structure):
    _fields_ = [
        ("k0", ctypes.POINTER(ctypes.c_int64)),
        ("k1", ctypes.POINTER(ctypes.c_int64)),
        ("v_sum", ctypes.POINTER(ctypes.c_int64)),
        ("v_avg", ctypes.POINTER(ctypes.c_int64)),
        ("valid", ctypes.POINTER(ctypes.c_uint8)),
    ]


class PairHeavyRow(ctypes.Structure):
    _fields_ = [
        ("k0", ctypes.c_int64),
        ("k1", ctypes.c_int64),
        ("key_valid", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("count", ctypes.c_uint64),
        ("sum", ctypes.c_int64),
        ("sum_count", ctypes.c_uint64),
        ("avg_sum", ctypes.c_int64),
        ("avg_count", ctypes.c_uint64),
    ]


class PairHeavyAPI(ctypes.Structure):
    _fields_ = [
        ("create", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32)),
        ("acquire_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(PairHeavySlot))),
        ("submit_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int32)),
        ("finish", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(PairHeavyRow), ctypes.POINTER(ctypes.c_uint))),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class FsstBatchSlot(ctypes.Structure):
    _fields_ = [
        ("cbytes", ctypes.POINTER(ctypes.c_uint8)),
        ("coffs", ctypes.POINTER(ctypes.c_uint32)),
        ("clens", ctypes.POINTER(ctypes.c_uint32)),
        ("weights", ctypes.POINTER(ctypes.c_uint32)),
        ("sym_table", ctypes.POINTER(ctypes.c_uint64)),
        ("sym_len", ctypes.POINTER(ctypes.c_uint8)),
        ("blk_seg", ctypes.POINTER(ctypes.c_uint32)),
        ("blk_rstart", ctypes.POINTER(ctypes.c_uint32)),
        ("blk_rend", ctypes.POINTER(ctypes.c_uint32)),
    ]


class StringDistinctSlot(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("ends", ctypes.POINTER(ctypes.c_uint32)),
    ]


class StringDistinctAPI(ctypes.Structure):
    _fields_ = [
        ("create", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64)),
        ("acquire_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(StringDistinctSlot))),
        ("submit_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
        ("acquire_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(FsstBatchSlot))),
        ("submit_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
        ("finish", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class StringKeyAggSlot(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("ends", ctypes.POINTER(ctypes.c_uint32)),
        ("weights", ctypes.POINTER(ctypes.c_uint32)),
    ]


StringKeyAggEmitFn = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint32,
    ctypes.c_int32,
)


class StringKeyAggAPI(ctypes.Structure):
    _fields_ = [
        ("create", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32)),
        ("acquire_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(StringKeyAggSlot))),
        ("submit_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
        ("acquire_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(FsstBatchSlot))),
        ("submit_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
        ("finish", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint, StringKeyAggEmitFn, ctypes.c_void_p)),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class StringContainsSlot(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("ends", ctypes.POINTER(ctypes.c_uint32)),
        ("weights", ctypes.POINTER(ctypes.c_uint32)),
        ("valid", ctypes.POINTER(ctypes.c_uint8)),
        ("flags", ctypes.POINTER(ctypes.c_uint8)),
    ]


class StringContainsAPI(ctypes.Structure):
    _fields_ = [
        ("create", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint, ctypes.c_int32, ctypes.c_int32)),
        ("acquire_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(StringContainsSlot))),
        ("submit_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int32)),
        ("acquire_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(FsstBatchSlot))),
        ("submit_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
        ("wait_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint32))),
        ("finish_count", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class StringCountSlot(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("ends", ctypes.POINTER(ctypes.c_uint32)),
        ("weights", ctypes.POINTER(ctypes.c_uint32)),
    ]


StringCountEmitFn = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint32,
    ctypes.c_int32,
    ctypes.c_uint64,
)


class StringCountTopNAPI(ctypes.Structure):
    _fields_ = [
        ("create", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64)),
        ("acquire_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(StringCountSlot))),
        ("submit_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
        ("acquire_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(FsstBatchSlot))),
        ("submit_fsst_slot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
        ("add_null_count", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64)),
        ("finish", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, StringCountEmitFn, ctypes.c_void_p)),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class SmallTextCol(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("ends", ctypes.POINTER(ctypes.c_uint32)),
        ("valid", ctypes.POINTER(ctypes.c_uint8)),
        ("nbytes", ctypes.c_uint32),
    ]


class SmallGroupedAggInput(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint),
        ("key", SmallTextCol),
        ("has_filter", ctypes.c_int32),
        ("filter_col", SmallTextCol),
        ("filter_literal", ctypes.POINTER(ctypes.c_uint8)),
        ("filter_lit_len", ctypes.c_uint32),
        ("filter_negate", ctypes.c_int32),
        ("num_min_cols", ctypes.c_int32),
        ("min0_aliases_filter", ctypes.c_int32),
        ("min0", SmallTextCol),
        ("min1", SmallTextCol),
        ("has_distinct_i64", ctypes.c_int32),
        ("distinct_vals", ctypes.POINTER(ctypes.c_int64)),
        ("distinct_valid", ctypes.POINTER(ctypes.c_uint8)),
    ]


class SmallGroupedAggRow(ctypes.Structure):
    _fields_ = [
        ("key_row", ctypes.c_uint32),
        ("min0_row", ctypes.c_uint32),
        ("min1_row", ctypes.c_uint32),
        ("first_row", ctypes.c_uint32),
        ("count", ctypes.c_uint64),
        ("distinct_count", ctypes.c_uint64),
    ]


class SmallGroupedAggAPI(ctypes.Structure):
    _fields_ = [
        ("run", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(SmallGroupedAggInput), ctypes.c_uint, ctypes.POINTER(SmallGroupedAggRow), ctypes.POINTER(ctypes.c_uint))),
    ]


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.tqex_tl_fixed_reduce_v1.restype = ctypes.POINTER(FixedReduceAPI)
    lib.tqex_tl_distinct_i64_v1.restype = ctypes.POINTER(DistinctI64API)
    lib.tqex_tl_pair_heavy_v1.restype = ctypes.POINTER(PairHeavyAPI)
    lib.tqex_tl_string_distinct_v1.restype = ctypes.POINTER(StringDistinctAPI)
    lib.tqex_tl_string_key_agg_v1.restype = ctypes.POINTER(StringKeyAggAPI)
    lib.tqex_tl_string_contains_v1.restype = ctypes.POINTER(StringContainsAPI)
    lib.tqex_tl_small_grouped_agg_v1.restype = ctypes.POINTER(SmallGroupedAggAPI)
    lib.tqex_tl_string_count_topn_v1.restype = ctypes.POINTER(StringCountTopNAPI)
    return lib


try:
    import pytest as _pytest

    @_pytest.fixture(scope="module")
    def lib():
        return load_lib()
except ImportError:
    pass


def test_fixed_reduce(lib):
    api = lib.tqex_tl_fixed_reduce_v1().contents
    rng = np.random.default_rng(42)
    N = 600_003  # spans >2 packets

    # 1. FIXED_FILTER_COUNT_I16 (with NULLs)
    vals = rng.integers(-5, 5, size=N, dtype=np.int16)
    valid = (rng.random(N) > 0.1).astype(np.uint8)
    for pred_op, fn in [(PRED_NE, lambda x: x != 0), (PRED_EQ, lambda x: x == 0), (PRED_GT, lambda x: x > 1), (PRED_LT, lambda x: x < -1)]:
        cmp_v = 0 if pred_op in (PRED_NE, PRED_EQ) else (1 if pred_op == PRED_GT else -1)
        ctx = api.create(FIXED_FILTER_COUNT_I16, 2, pred_op, cmp_v)
        assert ctx
        slot = FixedReduceSlot()
        pos = 0
        w = 0
        s = 0
        while pos < N:
            n = min(kPacketRows, N - pos)
            assert api.acquire_slot(ctx, w, s, ctypes.byref(slot)) == 0
            ctypes.memmove(slot.col0, vals[pos:pos+n].ctypes.data, n * 2)
            ctypes.memmove(slot.valid, valid[pos:pos+n].ctypes.data, n)
            assert api.submit_slot(ctx, w, s, n, 1) == 0
            pos += n
            w = (w + 1) % 2
            if w == 0:
                s ^= 1
        res = FixedReduceResult()
        assert api.finish(ctx, ctypes.byref(res)) == 0
        api.destroy(ctx)
        expected = int(np.sum((valid != 0) & fn(vals)))
        assert res.sum0_lo == expected, f"pred {pred_op}: got {res.sum0_lo}, want {expected}"

    # 2. FIXED_REDUCE_2COL_I16 (with packed validity bits 0 and 1)
    c0 = rng.integers(-30000, 30000, size=N, dtype=np.int16)
    c1 = rng.integers(-30000, 30000, size=N, dtype=np.int16)
    v0 = (rng.random(N) > 0.05).astype(np.uint8)
    v1 = (rng.random(N) > 0.15).astype(np.uint8)
    vpack = v0 | (v1 << 1)
    ctx = api.create(FIXED_REDUCE_2COL_I16, 2, 0, 0)
    assert ctx
    slot = FixedReduceSlot()
    pos = 0
    s = 0
    while pos < N:
        n = min(kPacketRows, N - pos)
        assert api.acquire_slot(ctx, 0, s, ctypes.byref(slot)) == 0
        ctypes.memmove(slot.col0, c0[pos:pos+n].ctypes.data, n * 2)
        ctypes.memmove(slot.col1, c1[pos:pos+n].ctypes.data, n * 2)
        ctypes.memmove(slot.valid, vpack[pos:pos+n].ctypes.data, n)
        assert api.submit_slot(ctx, 0, s, n, 1) == 0
        pos += n
        s ^= 1
    res = FixedReduceResult()
    assert api.finish(ctx, ctypes.byref(res)) == 0
    api.destroy(ctx)
    assert res.sum0_lo == int(c0[v0 != 0].astype(np.int64).sum())
    assert res.count0 == int(v0.sum())
    assert res.sum1 == int(c1[v1 != 0].astype(np.int64).sum())
    assert res.count1 == int(v1.sum())

    # 3. FIXED_REDUCE_1COL_I64_128 (overflow stress test with huge positive + negative int64s!)
    big = rng.integers(-(1 << 62), (1 << 62), size=N, dtype=np.int64)
    big[0] = (1 << 63) - 1
    big[1] = -(1 << 63)
    big[2] = -1
    big[3] = -(1 << 32)
    big[4] = (1 << 32) - 1
    v64 = (rng.random(N) > 0.1).astype(np.uint8)
    v64[:5] = 1
    ctx = api.create(FIXED_REDUCE_1COL_I64_128, 2, 0, 0)
    assert ctx
    slot = FixedReduceSlot()
    pos = 0
    s = 0
    while pos < N:
        n = min(kPacketRows, N - pos)
        assert api.acquire_slot(ctx, 0, s, ctypes.byref(slot)) == 0
        ctypes.memmove(slot.col0, big[pos:pos+n].ctypes.data, n * 8)
        ctypes.memmove(slot.valid, v64[pos:pos+n].ctypes.data, n)
        assert api.submit_slot(ctx, 0, s, n, 1) == 0
        pos += n
        s ^= 1
    res = FixedReduceResult()
    assert api.finish(ctx, ctypes.byref(res)) == 0
    api.destroy(ctx)
    got_128 = (int(res.sum0_hi) << 32) + int(res.sum0_lo)
    want_128 = sum(int(x) for x in big[v64 != 0])
    assert got_128 == want_128, f"128-bit sum mismatch: got {got_128}, want {want_128}"
    assert res.count0 == int(v64.sum())

    # 4. FIXED_MINMAX_I32
    d32 = rng.integers(-1_000_000, 1_000_000, size=N, dtype=np.int32)
    v32 = (rng.random(N) > 0.2).astype(np.uint8)
    ctx = api.create(FIXED_MINMAX_I32, 2, 0, 0)
    assert ctx
    slot = FixedReduceSlot()
    pos = 0
    s = 0
    while pos < N:
        n = min(kPacketRows, N - pos)
        assert api.acquire_slot(ctx, 0, s, ctypes.byref(slot)) == 0
        ctypes.memmove(slot.col0, d32[pos:pos+n].ctypes.data, n * 4)
        ctypes.memmove(slot.valid, v32[pos:pos+n].ctypes.data, n)
        assert api.submit_slot(ctx, 0, s, n, 1) == 0
        pos += n
        s ^= 1
    res = FixedReduceResult()
    assert api.finish(ctx, ctypes.byref(res)) == 0
    api.destroy(ctx)
    assert res.min_i32 == int(d32[v32 != 0].min())
    assert res.max_i32 == int(d32[v32 != 0].max())
    assert res.count0 == int(v32.sum())
    print("PASS: test_fixed_reduce (all 4 modes + exact 128-bit overflow)")


def test_distinct_i64(lib):
    api = lib.tqex_tl_distinct_i64_v1().contents
    rng = np.random.default_rng(123)
    N = 1_200_000
    # Include 0, negative values, duplicates, and NULLs
    pool = np.concatenate([np.array([0, -1, -(1 << 63), (1 << 63) - 1], dtype=np.int64),
                           rng.integers(-(1 << 60), (1 << 60), size=250_000, dtype=np.int64)])
    vals = pool[rng.integers(0, len(pool), size=N)]
    valid = (rng.random(N) > 0.05).astype(np.uint8)

    # 1. Exact run with sufficient row_bound
    ctx = api.create(2, N, 1 << 30)
    assert ctx
    slot = DistinctI64Slot()
    pos = 0
    s = 0
    while pos < N:
        n = min(kPacketRows, N - pos)
        assert api.acquire_slot(ctx, 0, s, ctypes.byref(slot)) == 0
        ctypes.memmove(slot.values, vals[pos:pos+n].ctypes.data, n * 8)
        ctypes.memmove(slot.valid, valid[pos:pos+n].ctypes.data, n)
        assert api.submit_slot(ctx, 0, s, n, 1) == 0
        pos += n
        s ^= 1
    out = ctypes.c_uint64(0)
    assert api.finish(ctx, ctypes.byref(out)) == 0
    api.destroy(ctx)
    expected = len(np.unique(vals[valid != 0]))
    assert out.value == expected, f"distinct_i64 mismatch: got {out.value}, want {expected}"

    # 2. Overflow detection test (deliberately undersized row_bound -> must return 1)
    ctx_small = api.create(1, 65536, 1 << 30)
    assert ctx_small
    pos = 0
    while pos < N:
        n = min(kPacketRows, N - pos)
        assert api.acquire_slot(ctx_small, 0, 0, ctypes.byref(slot)) == 0
        ctypes.memmove(slot.values, vals[pos:pos+n].ctypes.data, n * 8)
        ctypes.memmove(slot.valid, valid[pos:pos+n].ctypes.data, n)
        assert api.submit_slot(ctx_small, 0, 0, n, 1) == 0
        pos += n
    assert api.finish(ctx_small, ctypes.byref(out)) == 1
    api.destroy(ctx_small)
    print(f"PASS: test_distinct_i64 (exact={expected} + overflow detection + zero + NULLs)")


def test_pair_heavy(lib):
    api = lib.tqex_tl_pair_heavy_v1().contents
    rng = np.random.default_rng(999)

    # Case A: Heavy hitters + 99% unique singletons
    N_single = 800_000
    k0_single = np.arange(1, N_single + 1, dtype=np.int64) * 1000003
    k1_single = rng.integers(-100000, 100000, size=N_single, dtype=np.int64)
    vs_single = rng.integers(0, 2, size=N_single, dtype=np.int64)
    va_single = rng.integers(800, 2000, size=N_single, dtype=np.int64)

    # Inject 25 heavy hitters with counts 2..50
    heavy_k0, heavy_k1, heavy_vs, heavy_va = [], [], [], []
    for i in range(25):
        cnt = 2 + i * 2
        heavy_k0.append(np.full(cnt, -(i + 1) * 77777, dtype=np.int64))
        heavy_k1.append(np.full(cnt, i * 13 - 50, dtype=np.int64))
        heavy_vs.append(rng.integers(0, 2, size=cnt, dtype=np.int64))
        heavy_va.append(rng.integers(500, 3000, size=cnt, dtype=np.int64))

    k0 = np.concatenate([k0_single] + heavy_k0)
    k1 = np.concatenate([k1_single] + heavy_k1)
    vs = np.concatenate([vs_single] + heavy_vs)
    va = np.concatenate([va_single] + heavy_va)
    perm = rng.permutation(len(k0))
    k0, k1, vs, va = k0[perm], k1[perm], vs[perm], va[perm]

    ctx = api.create(2, len(k0), 2 << 30, 0)
    assert ctx
    slot = PairHeavySlot()
    pos = 0
    s = 0
    while pos < len(k0):
        n = min(kPacketRows, len(k0) - pos)
        assert api.acquire_slot(ctx, 0, s, ctypes.byref(slot)) == 0
        ctypes.memmove(slot.k0, k0[pos:pos+n].ctypes.data, n * 8)
        ctypes.memmove(slot.k1, k1[pos:pos+n].ctypes.data, n * 8)
        ctypes.memmove(slot.v_sum, vs[pos:pos+n].ctypes.data, n * 8)
        ctypes.memmove(slot.v_avg, va[pos:pos+n].ctypes.data, n * 8)
        assert api.submit_slot(ctx, 0, s, n, 0) == 0
        pos += n
        s ^= 1
    out = (PairHeavyRow * 15)()
    written = ctypes.c_uint(0)
    assert api.finish(ctx, 15, out, ctypes.byref(written)) == 0
    api.destroy(ctx)
    assert written.value == 15

    # Oracle
    oracle = {}
    for a, b, s_v, a_v in zip(k0.tolist(), k1.tolist(), vs.tolist(), va.tolist()):
        key = (a, b)
        prev = oracle.get(key)
        if prev is None:
            oracle[key] = [1, s_v, a_v]
        else:
            prev[0] += 1
            prev[1] += s_v
            prev[2] += a_v
    top_oracle = sorted(oracle.items(), key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]))[:15]
    for idx in range(15):
        r = out[idx]
        (ek0, ek1), (ecnt, esum, eavg) = top_oracle[idx]
        assert (r.k0, r.k1, r.count, r.sum, r.avg_sum, r.avg_count) == (ek0, ek1, ecnt, esum, eavg, ecnt), (
            f"row {idx} mismatch: got {(r.k0, r.k1, r.count, r.sum, r.avg_sum, r.avg_count)} "
            f"want {(ek0, ek1, ecnt, esum, eavg, ecnt)}"
        )

    # Case B: 100% singletons with ties (tests singleton fallback ordering!)
    N_s = 10_000
    sk0 = rng.integers(-1000000, 1000000, size=N_s, dtype=np.int64)
    # ensure unique
    sk0 = np.unique(sk0)
    sk1 = rng.integers(-500, 500, size=len(sk0), dtype=np.int64)
    svs = rng.integers(0, 2, size=len(sk0), dtype=np.int64)
    sva = rng.integers(100, 1000, size=len(sk0), dtype=np.int64)
    ctx = api.create(1, len(sk0), 1 << 30, 0)
    assert ctx
    assert api.acquire_slot(ctx, 0, 0, ctypes.byref(slot)) == 0
    ctypes.memmove(slot.k0, sk0.ctypes.data, len(sk0) * 8)
    ctypes.memmove(slot.k1, sk1.ctypes.data, len(sk0) * 8)
    ctypes.memmove(slot.v_sum, svs.ctypes.data, len(sk0) * 8)
    ctypes.memmove(slot.v_avg, sva.ctypes.data, len(sk0) * 8)
    assert api.submit_slot(ctx, 0, 0, len(sk0), 0) == 0
    out2 = (PairHeavyRow * 10)()
    w2 = ctypes.c_uint(0)
    assert api.finish(ctx, 10, out2, ctypes.byref(w2)) == 0
    api.destroy(ctx)
    assert w2.value == 10
    s_oracle = {(a, b): (s_v, a_v) for a, b, s_v, a_v in zip(sk0.tolist(), sk1.tolist(), svs.tolist(), sva.tolist())}
    seen = set()
    for idx in range(10):
        r = out2[idx]
        key = (r.k0, r.k1)
        assert key in s_oracle and key not in seen, f"singleton row {idx} invalid or dup: {key}"
        seen.add(key)
        esum, eavg = s_oracle[key]
        assert (r.count, r.sum, r.avg_sum, r.avg_count) == (1, esum, eavg, 1), f"singleton row {idx} agg mismatch"
    print("PASS: test_pair_heavy (heavy hitters + 99% singletons + 100% singleton exactness)")


def test_string_distinct(lib):
    api = lib.tqex_tl_string_distinct_v1().contents
    rng = np.random.default_rng(2025)
    # Mix of empty string, short strings, long URLs (>128 B), unicode, exact duplicates, and collisions
    base_pool = [
        b"",
        b"a",
        b"http://www.example.com/",
        b"https://www.google.com/search?q=tilelang&hl=zh-CN",
        "中文查询词🚀".encode("utf-8"),
        b"x" * 200,
    ]
    base_pool.extend([f"https://site-{i % 7000}.example.org/path/{i}/item?ref={i * 7}".encode("utf-8") for i in range(18000)])
    idx = rng.integers(0, len(base_pool), size=120_000)
    rows = [base_pool[i] for i in idx]
    expected = len(set(rows))

    ctx = api.create(2, len(rows), 1 << 30)
    assert ctx
    slot = StringDistinctSlot()
    pos = 0
    w = 0
    s = 0
    while pos < len(rows):
        assert api.acquire_slot(ctx, w, s, ctypes.byref(slot)) == 0
        packed_rows = 0
        byte_pos = 0
        slot.ends[0] = 0
        while pos < len(rows) and packed_rows < 65536:
            b = rows[pos]
            blen = len(b)
            if byte_pos + blen > (2 << 20):
                if packed_rows == 0:
                    raise RuntimeError("row too large")
                break
            if blen:
                ctypes.memmove(ctypes.addressof(slot.bytes.contents) + byte_pos, b, blen)
            byte_pos += blen
            packed_rows += 1
            slot.ends[packed_rows] = byte_pos
            pos += 1
        assert api.submit_slot(ctx, w, s, packed_rows, byte_pos) == 0
        w = (w + 1) % 2
        if w == 0:
            s ^= 1
    out = ctypes.c_uint64(0)
    assert api.finish(ctx, ctypes.byref(out)) == 0
    api.destroy(ctx)
    assert out.value == expected, f"string_distinct mismatch: got {out.value}, want {expected}"
    print(f"PASS: test_string_distinct (exact={expected}, empty+unicode+long strings)")


def test_string_key_agg(lib):
    api = lib.tqex_tl_string_key_agg_v1().contents
    # 1. Removed unparameterized v1 do_host_extract=1 MUST fail closed (return NULL).
    assert not api.create(1, 1000, 1 << 28, 1, 1, 1), (
        "v1 tqex_tl_string_key_agg_v1 must fail closed when do_host_extract=1"
    )

    # 2. Identity-key v1 (do_host_extract=0) with identical prefixes, weights, HAVING, MIN, empty, '\n'.
    samples = [
        # (url_bytes, weight)
        (b"http://www.alpha.com/zzz", 5),
        (b"http://www.alpha.com/aaa", 3),
        (b"https://www.alpha.com/bbb", 4),
        (b"http://alpha.com/000", 2),       # smaller than http://www.alpha.com/aaa!
        (b"http://www.beta.org/item/9", 10),
        (b"http://www.beta.org/item/10", 6), # '1' < '9' after common 19-byte prefix!
        (b"http://www.beta.org/item/2", 7),
        (b"https://gamma.net/x", 2),         # count=2 <= HAVING 5 -> filtered out!
        (b"http://www./emptyhost", 8),       # 'www.' followed immediately by '/' -> no match, key = full string!
        (b"http://nodomain", 9),             # no trailing '/' -> no match, key = full string!
        (b"http://www.nl.com/a\nb", 8),      # embedded '\n' -> no match, key = full string!
        (b"", 11),                           # empty string -> key = b"", count=11
    ]
    ctx = api.create(1, 1000, 1 << 28, 0, 1, 1)
    assert ctx
    slot = StringKeyAggSlot()
    assert api.acquire_slot(ctx, 0, 0, ctypes.byref(slot)) == 0
    byte_pos = 0
    slot.ends[0] = 0
    for i, (b, w) in enumerate(samples):
        if b:
            ctypes.memmove(ctypes.addressof(slot.bytes.contents) + byte_pos, b, len(b))
        byte_pos += len(b)
        slot.ends[i + 1] = byte_pos
        slot.weights[i] = w
    assert api.submit_slot(ctx, 0, 0, len(samples), byte_pos) == 0

    got_id = []
    def on_emit_id(_uctx, kb, kl, cnt, lsum, mb, ml, mnull):
        k = ctypes.string_at(kb, kl) if kl else b""
        m = None if mnull else (ctypes.string_at(mb, ml) if ml else b"")
        got_id.append((k, int(cnt), int(lsum), m))
        return 0
    cb_id = StringKeyAggEmitFn(on_emit_id)
    assert api.finish(ctx, 5, 1, 25, cb_id, None) == 0
    api.destroy(ctx)

    agg_id = {}
    for b, w in samples:
        prev = agg_id.get(b)
        if prev is None:
            agg_id[b] = [w, w * len(b), b]
        else:
            prev[0] += w
            prev[1] += w * len(b)
            if b < prev[2]:
                prev[2] = b
    expected_id = [(k, v[0], v[1], v[2]) for k, v in agg_id.items() if v[0] > 5]
    expected_id.sort(key=lambda r: (-(r[2] / r[1]), r[0]))
    assert got_id == expected_id, f"string_key_agg identity mismatch:\n  got ={got_id}\n  want={expected_id}"

    # 3. Parameterized delimited capture via generalized v2 API with explicit TqexDelimitedCaptureSpec.
    lib.tqex_gpu_column_store_v1.restype = ctypes.c_void_p
    store_api = ctypes.cast(lib.tqex_gpu_column_store_v1(), ctypes.POINTER(GpuColumnStoreAPIV2)).contents
    store_api.clear_all()
    expanded_rows = [b for b, w in samples for _ in range(w)]
    th = 0x5151000000000001
    _upload_dict_col(store_api, th, len(expanded_rows), 0, expanded_rows)
    cap_spec = _make_capture_spec([b"https://", b"http://"], b"www.", b"/")

    # Verify v1 res_string_key_agg with do_host_extract=1 also fails closed!
    got = []
    def on_emit(_uctx, kb, kl, cnt, lsum, mb, ml, mnull):
        k = ctypes.string_at(kb, kl) if kl else b""
        m = None if mnull else (ctypes.string_at(mb, ml) if ml else b"")
        got.append((k, int(cnt), int(lsum), m))
        return 0
    cb = StringKeyAggEmitFn(on_emit)
    assert store_api.res_string_key_agg(th, len(expanded_rows), 0, 1, 1, 1, 1, 5, 1, 25, cb, None) != 0
    assert store_api.res_string_key_agg_v2(
        th, len(expanded_rows), 0, ctypes.byref(cap_spec), 1, 1, 1, 5, 1, 25, cb, None
    ) == 0
    store_api.clear_all()

    agg = {}
    for b, w in samples:
        if not b:
            continue
        k = _ref_delimited_capture(b, [b"https://", b"http://"], b"www.", b"/")
        prev = agg.get(k)
        if prev is None:
            agg[k] = [w, w * len(b), b]
        else:
            prev[0] += w
            prev[1] += w * len(b)
            if b < prev[2]:
                prev[2] = b
    expected = [(k, v[0], v[1], v[2]) for k, v in agg.items() if v[0] > 5]
    expected.sort(key=lambda r: (-(r[2] / r[1]), r[0]))
    assert got == expected, f"string_key_agg_v2 capture mismatch:\n  got ={got}\n  want={expected}"
    print(f"PASS: test_string_key_agg (host regex edge cases + identical-prefix MIN + HAVING + weights)")


def test_string_contains(lib):
    api = lib.tqex_tl_string_contains_v1().contents
    rng = np.random.default_rng(777)
    needles = [b"google", b".google.", b"Google", b"x"]
    pool = [
        b"",
        b"googl",
        b"google",
        b"http://www.google.com/search",
        b"https://maps.google.ru/abc",
        b"Google Maps Title",
        b"not matching at all",
        b"a" * 50 + b"google" + b"b" * 30,
        b"x",
    ]
    rows = [pool[i] for i in rng.integers(0, len(pool), size=70_000)]
    weights = rng.integers(1, 5, size=len(rows), dtype=np.uint32)

    for lit in needles:
        lit_arr = (ctypes.c_uint8 * len(lit))(*lit)
        for neg in (0, 1):
            # 1. count_only=1
            ctx = api.create(2, lit_arr, len(lit), neg, 1)
            assert ctx
            slot = StringContainsSlot()
            pos = 0
            w = 0
            s = 0
            while pos < len(rows):
                assert api.acquire_slot(ctx, w, s, ctypes.byref(slot)) == 0
                nr = 0
                nb = 0
                slot.ends[0] = 0
                while pos < len(rows) and nr < 32768:
                    b = rows[pos]
                    if nb + len(b) > (4 << 20):
                        break
                    if b:
                        ctypes.memmove(ctypes.addressof(slot.bytes.contents) + nb, b, len(b))
                    nb += len(b)
                    slot.weights[nr] = int(weights[pos])
                    nr += 1
                    slot.ends[nr] = nb
                    pos += 1
                assert api.submit_slot(ctx, w, s, nr, nb, 0) == 0
                w = (w + 1) % 2
                if w == 0:
                    s ^= 1
            out = ctypes.c_uint64(0)
            assert api.finish_count(ctx, ctypes.byref(out)) == 0
            api.destroy(ctx)
            exp = sum(int(wt) for b, wt in zip(rows, weights.tolist()) if ((lit in b) ^ bool(neg)))
            assert out.value == exp, f"contains_count lit={lit} neg={neg}: got {out.value}, want {exp}"

    # 2. count_only=0 (mask + match count + NULL validity!)
    lit = b"google"
    lit_arr = (ctypes.c_uint8 * len(lit))(*lit)
    valid = (rng.random(len(rows)) > 0.1).astype(np.uint8)
    for neg in (0, 1):
        ctx = api.create(1, lit_arr, len(lit), neg, 0)
        assert ctx
        slot = StringContainsSlot()
        pos = 0
        got_flags = []
        total_mc = 0
        while pos < len(rows):
            assert api.acquire_slot(ctx, 0, 0, ctypes.byref(slot)) == 0
            nr = 0
            nb = 0
            slot.ends[0] = 0
            while pos < len(rows) and nr < 32768:
                b = rows[pos]
                if nb + len(b) > (4 << 20):
                    break
                if b:
                    ctypes.memmove(ctypes.addressof(slot.bytes.contents) + nb, b, len(b))
                nb += len(b)
                slot.valid[nr] = int(valid[pos])
                nr += 1
                slot.ends[nr] = nb
                pos += 1
            assert api.submit_slot(ctx, 0, 0, nr, nb, 1) == 0
            mc = ctypes.c_uint32(0)
            assert api.wait_slot(ctx, 0, 0, ctypes.byref(mc)) == 0
            fl = [slot.flags[i] for i in range(nr)]
            assert sum(fl) == mc.value
            total_mc += mc.value
            got_flags.extend(fl)
        api.destroy(ctx)
        exp_flags = [1 if (v != 0 and ((lit in b) ^ bool(neg))) else 0 for b, v in zip(rows, valid.tolist())]
        assert got_flags == exp_flags, f"contains_mask neg={neg} mismatch"
    print("PASS: test_string_contains (count_only + mask + match_count + negate + NULLs)")


def test_small_grouped_agg(lib):
    api = lib.tqex_tl_small_grouped_agg_v1().contents
    rng = np.random.default_rng(1337)
    N = 4500
    keys = [f"phrase_{i}".encode() for i in rng.integers(0, 180, size=N)]
    urls = [
        (b"http://maps.google.com/x" if rng.random() < 0.25 else f"http://site-{rng.integers(0, 500)}.org/{rng.integers(0, 999)}".encode())
        for _ in range(N)
    ]
    titles = [f"Google Title #{rng.integers(0, 900)}".encode() for _ in range(N)]
    uids = rng.integers(-(1 << 60), (1 << 60), size=N, dtype=np.int64)
    # Reuse a subset of uids so COUNT(DISTINCT) != COUNT(*)
    uid_pool = uids[:60]
    uids = uid_pool[rng.integers(0, len(uid_pool), size=N)]
    uid_valid = (rng.random(N) > 0.1).astype(np.uint8)

    def pack_col(items):
        raw = b"".join(items)
        ends = np.zeros(len(items) + 1, dtype=np.uint32)
        p = 0
        for idx, b in enumerate(items):
            p += len(b)
            ends[idx + 1] = p
        buf = (ctypes.c_uint8 * max(1, len(raw))).from_buffer_copy(raw if raw else b"\x00")
        return buf, ends, SmallTextCol(buf, ends.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), None, len(raw))

    kb, ke, kcol = pack_col(keys)
    ub, ue, ucol = pack_col(urls)
    tb, te, tcol = pack_col(titles)
    lit = b".google."
    lit_arr = (ctypes.c_uint8 * len(lit))(*lit)

    inp = SmallGroupedAggInput()
    inp.rows = N
    inp.key = kcol
    inp.has_filter = 1
    inp.filter_col = ucol
    inp.filter_literal = lit_arr
    inp.filter_lit_len = len(lit)
    inp.filter_negate = 1  # URL NOT LIKE '%.google.%'
    inp.num_min_cols = 2
    inp.min0_aliases_filter = 1  # MIN(URL) aliases filter_col
    inp.min0 = ucol
    inp.min1 = tcol              # MIN(Title)
    inp.has_distinct_i64 = 1
    inp.distinct_vals = uids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    inp.distinct_valid = uid_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    out = (SmallGroupedAggRow * 10)()
    written = ctypes.c_uint(0)
    assert api.run(ctypes.byref(inp), 10, out, ctypes.byref(written)) == 0
    assert written.value == 10

    # Exact Python oracle
    groups = {}
    for r in range(N):
        if lit in urls[r]:
            continue
        k = keys[r]
        g = groups.get(k)
        if g is None:
            g = [1, r, urls[r], titles[r], set()]
            groups[k] = g
        else:
            g[0] += 1
            if urls[r] < g[2]:
                g[2] = urls[r]
            if titles[r] < g[3]:
                g[3] = titles[r]
        if uid_valid[r]:
            g[4].add(int(uids[r]))
    ranked = sorted(groups.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[:10]
    for i in range(10):
        w = out[i]
        ek, (ecnt, efirst, emin0, emin1, edist) = ranked[i]
        assert keys[w.key_row] == ek
        assert w.count == ecnt
        assert w.first_row == efirst
        assert urls[w.min0_row] == emin0
        assert titles[w.min1_row] == emin1
        assert w.distinct_count == len(edist)
    print("PASS: test_small_grouped_agg (NOT LIKE + 2x MIN + COUNT(DISTINCT i64) + NULLs)")


def _fsst_encode_segment(strings: list[bytes], symbols: list[bytes]):
    """Build exact FSST decoder table (256 entries) + compress strings using greedy longest-match + ESC(255)."""
    sym_table = np.zeros(256, dtype=np.uint64)
    sym_len = np.zeros(256, dtype=np.uint8)
    sym_map = {}
    for code, s in enumerate(symbols):
        assert 1 <= len(s) <= 8 and code < 255
        sym_len[code] = len(s)
        val = 0
        for i, b in enumerate(s):
            val |= int(b) << (8 * i)
        sym_table[code] = val
        sym_map[s] = code
    # Sort candidate symbols longest-first for greedy encode
    ordered = sorted(sym_map.items(), key=lambda kv: -len(kv[0]))
    cbytes = bytearray()
    coffs = []
    clens = []
    for st in strings:
        coffs.append(len(cbytes))
        i = 0
        n = len(st)
        while i < n:
            matched = False
            for sym, code in ordered:
                L = len(sym)
                if i + L <= n and st[i:i+L] == sym:
                    cbytes.append(code)
                    i += L
                    matched = True
                    break
            if not matched:
                cbytes.append(255)
                cbytes.append(st[i])
                i += 1
        clens.append(len(cbytes) - coffs[-1])
    return bytes(cbytes), coffs, clens, sym_table, sym_len


def _fill_fsst_slot(slot: FsstBatchSlot, seg_specs: list[tuple[list[bytes], list[bytes], list[int]]]):
    """Pack multiple FSST segments into an FsstBatchSlot and return (rows, cbytes_len, nsegs, nblocks)."""
    cpos = 0
    rpos = 0
    bpos = 0
    for seg_idx, (strings, symbols, weights) in enumerate(seg_specs):
        cb, coffs, clens, stab, slen = _fsst_encode_segment(strings, symbols)
        if cb:
            ctypes.memmove(ctypes.addressof(slot.cbytes.contents) + cpos, cb, len(cb))
        ctypes.memmove(ctypes.addressof(slot.sym_table.contents) + seg_idx * 256 * 8, stab.ctypes.data, 256 * 8)
        ctypes.memmove(ctypes.addressof(slot.sym_len.contents) + seg_idx * 256, slen.ctypes.data, 256)
        seg_r0 = rpos
        for j in range(len(strings)):
            slot.coffs[rpos] = cpos + coffs[j]
            slot.clens[rpos] = clens[j]
            slot.weights[rpos] = weights[j]
            rpos += 1
        cpos += len(cb)
        cur = seg_r0
        while cur < rpos:
            end = min(cur + 256, rpos)
            slot.blk_seg[bpos] = seg_idx
            slot.blk_rstart[bpos] = cur
            slot.blk_rend[bpos] = end
            bpos += 1
            cur = end
    return rpos, cpos, len(seg_specs), bpos


def test_fsst_gpu_pipeline(lib):
    # Two distinct segments with different FSST symbol tables, long URLs (>160B spanning sliding window!),
    # escaped bytes (255), UTF-8, and empty strings!
    seg0_syms = [b"http://", b"www.", b"google", b".com/", b"search?q", b"aaaa", b"bbbb"]
    seg1_syms = [b"https://", b"yandex", b".ru/yand", b"page/", b"oog", b"le.org/"]
    long_boundary = b"http://www.prefix.com/" + (b"x" * 93) + b"google" + (b"y" * 50) # 'google' spans byte 115..121!
    seg0_strs = [
        b"http://www.google.com/search?q=tilelang",
        b"http://www.example.com/no-match",
        long_boundary,
        b"http://www.alpha.com/zzz",
        b"http://www.alpha.com/aaa",
        b"",
    ] * 120  # 720 rows -> 3 threadblocks in seg 0
    seg1_strs = [
        b"https://www.google.org/page/1",
        b"https://yandex.ru/yand/page/2",
        b"https://www.alpha.com/000",
        b"https://beta.ru/page/" + (b"z" * 130) + b"google",
        "https://yandex.ru/中文".encode("utf-8"),
    ] * 100  # 500 rows -> 2 threadblocks in seg 1
    seg0_w = [1 + (i % 3) for i in range(len(seg0_strs))]
    seg1_w = [1 + (i % 2) for i in range(len(seg1_strs))]
    all_strs = seg0_strs + seg1_strs
    all_w = seg0_w + seg1_w

    # 1. Test FSST StringContains (positive AND negated)
    capi = lib.tqex_tl_string_contains_v1().contents
    lit = b"google"
    lit_arr = (ctypes.c_uint8 * len(lit))(*lit)
    for negate in (0, 1):
        ctx = capi.create(1, lit_arr, len(lit), negate, 1)
        assert ctx
        fslot = FsstBatchSlot()
        assert capi.acquire_fsst_slot(ctx, 0, 0, ctypes.byref(fslot)) == 0
        nr, cb, ns, nb = _fill_fsst_slot(fslot, [(seg0_strs, seg0_syms, seg0_w), (seg1_strs, seg1_syms, seg1_w)])
        assert capi.submit_fsst_slot(ctx, 0, 0, nr, cb, ns, nb) == 0
        out_cnt = ctypes.c_uint64(0)
        assert capi.finish_count(ctx, ctypes.byref(out_cnt)) == 0
        capi.destroy(ctx)
        want = sum(w for s, w in zip(all_strs, all_w) if ((lit in s) != bool(negate)))
        assert out_cnt.value == want, f"FSST contains(neg={negate}) got {out_cnt.value}, want {want}"

    # 2. Test FSST StringDistinct
    dapi = lib.tqex_tl_string_distinct_v1().contents
    ctx = dapi.create(1, len(all_strs), 1 << 28)
    assert ctx
    fslot = FsstBatchSlot()
    assert dapi.acquire_fsst_slot(ctx, 0, 0, ctypes.byref(fslot)) == 0
    nr, cb, ns, nb = _fill_fsst_slot(fslot, [(seg0_strs, seg0_syms, [1]*len(seg0_strs)), (seg1_strs, seg1_syms, [1]*len(seg1_strs))])
    assert dapi.submit_fsst_slot(ctx, 0, 0, nr, cb, ns, nb) == 0
    out_d = ctypes.c_uint64(0)
    assert dapi.finish(ctx, ctypes.byref(out_d)) == 0
    dapi.destroy(ctx)
    assert out_d.value == len(set(all_strs)), f"FSST distinct got {out_d.value}, want {len(set(all_strs))}"

    # 3. Test FSST StringKeyAgg: v1 do_host_extract=1 fails closed; v1 identity (do_host_extract=0)
    #    and generalized v2 parameterized delimited capture both match oracle bit-for-bit.
    kapi = lib.tqex_tl_string_key_agg_v1().contents
    assert not kapi.create(1, len(all_strs), 1 << 28, 1, 1, 1), (
        "v1 FSST StringKeyAgg must fail closed when do_host_extract=1"
    )
    ctx = kapi.create(1, len(all_strs), 1 << 28, 0, 1, 1)
    assert ctx
    assert kapi.acquire_fsst_slot(ctx, 0, 0, ctypes.byref(fslot)) == 0
    nr, cb, ns, nb = _fill_fsst_slot(fslot, [(seg0_strs, seg0_syms, seg0_w), (seg1_strs, seg1_syms, seg1_w)])
    assert kapi.submit_fsst_slot(ctx, 0, 0, nr, cb, ns, nb) == 0
    got_k = []
    def on_k(_u, kb, kl, cnt, lsum, mb, ml, mnull):
        got_k.append((ctypes.string_at(kb, kl) if kl else b"", int(cnt), int(lsum),
                      None if mnull else (ctypes.string_at(mb, ml) if ml else b"")))
        return 0
    cb_k = StringKeyAggEmitFn(on_k)
    assert kapi.finish(ctx, 10, 1, 25, cb_k, None) == 0
    kapi.destroy(ctx)
    oracle_k = {}
    for s, w in zip(all_strs, all_w):
        g = oracle_k.get(s)
        if g is None:
            oracle_k[s] = [w, len(s) * w, s]
        else:
            g[0] += w
            g[1] += len(s) * w
            if s < g[2]:
                g[2] = s
    want_k = sorted([(k, v[0], v[1], v[2]) for k, v in oracle_k.items() if v[0] > 10],
                    key=lambda r: (-(r[2] / r[1]), r[0]))[:25]
    assert got_k == want_k, f"FSST StringKeyAgg identity mismatch:\ngot={got_k}\nwant={want_k}"

    # Parameterized capture via v2 API over compressed native VARCHAR
    lib.tqex_gpu_column_store_v1.restype = ctypes.c_void_p
    store_v2 = ctypes.cast(lib.tqex_gpu_column_store_v1(), ctypes.POINTER(GpuColumnStoreAPIV2)).contents
    store_v2.clear_all()
    expanded_fsst = [s for s, w in zip(all_strs, all_w) for _ in range(w)]
    th_fsst = 0xF557000000000001
    _upload_native_comp_varchar_col(store_v2, th_fsst, len(expanded_fsst), 0, expanded_fsst)
    cap_spec_fsst = _make_capture_spec([b"https://", b"http://"], b"www.", b"/")
    got_kv2 = []
    def on_kv2(_u, kb, kl, cnt, lsum, mb, ml, mnull):
        got_kv2.append((ctypes.string_at(kb, kl) if kl else b"", int(cnt), int(lsum),
                        None if mnull else (ctypes.string_at(mb, ml) if ml else b"")))
        return 0
    cb_kv2 = StringKeyAggEmitFn(on_kv2)
    assert store_v2.res_string_key_agg(
        th_fsst, len(expanded_fsst), 0, 1, 1, 1, 1, 10, 1, 25, cb_kv2, None
    ) != 0
    assert store_v2.res_string_key_agg_v2(
        th_fsst, len(expanded_fsst), 0, ctypes.byref(cap_spec_fsst), 1, 1, 1, 10, 1, 25, cb_kv2, None
    ) == 0
    store_v2.clear_all()
    oracle_kv2 = {}
    for s, w in zip(all_strs, all_w):
        if not s:
            continue
        k = _ref_delimited_capture(s, [b"https://", b"http://"], b"www.", b"/")
        g = oracle_kv2.get(k)
        if g is None:
            oracle_kv2[k] = [w, len(s) * w, s]
        else:
            g[0] += w
            g[1] += len(s) * w
            if s < g[2]:
                g[2] = s
    want_kv2 = sorted([(k, v[0], v[1], v[2]) for k, v in oracle_kv2.items() if v[0] > 10],
                      key=lambda r: (-(r[2] / r[1]), r[0]))[:25]
    assert got_kv2 == want_kv2, f"Compressed StringKeyAggV2 mismatch:\ngot={got_kv2}\nwant={want_kv2}"

    # 4. Test StringCountTopN (mixed weighted uncompressed Dict + GPU FSST + NULLs + empty!)
    tapi = lib.tqex_tl_string_count_topn_v1().contents
    ctx = tapi.create(1, 50000, 1 << 28)
    assert ctx
    # Push FSST batch (unweighted = 1 per row)
    assert tapi.acquire_fsst_slot(ctx, 0, 0, ctypes.byref(fslot)) == 0
    nr, cb, ns, nb = _fill_fsst_slot(fslot, [(seg0_strs, seg0_syms, [1]*len(seg0_strs)), (seg1_strs, seg1_syms, [1]*len(seg1_strs))])
    assert tapi.submit_fsst_slot(ctx, 0, 0, nr, cb, ns, nb) == 0
    # Push weighted uncompressed Dict batch
    dict_items = [
        (b"http://www.google.com/search?q=tilelang", 500),
        (b"http://dict-only.example/", 999),
        (b"", 50),
    ]
    uslot = StringCountSlot()
    assert tapi.acquire_slot(ctx, 0, 1, ctypes.byref(uslot)) == 0
    bp = 0
    uslot.ends[0] = 0
    for idx_d, (sb, sw) in enumerate(dict_items):
        if sb:
            ctypes.memmove(ctypes.addressof(uslot.bytes.contents) + bp, sb, len(sb))
        bp += len(sb)
        uslot.ends[idx_d + 1] = bp
        uslot.weights[idx_d] = sw
    assert tapi.submit_slot(ctx, 0, 1, len(dict_items), bp) == 0
    assert tapi.add_null_count(ctx, 777) == 0
    got_t = []
    def on_t(_u, kb, kl, is_null, cnt):
        got_t.append((None if is_null else (ctypes.string_at(kb, kl) if kl else b""), int(cnt)))
        return 0
    cb_t = StringCountEmitFn(on_t)
    assert tapi.finish(ctx, 5, cb_t, None) == 0
    tapi.destroy(ctx)
    oracle_t = {}
    for s in all_strs:
        oracle_t[s] = oracle_t.get(s, 0) + 1
    for sb, sw in dict_items:
        oracle_t[sb] = oracle_t.get(sb, 0) + sw
    oracle_t[None] = 777
    want_t = sorted(oracle_t.items(), key=lambda kv: (-kv[1], kv[0] is None, kv[0] or b""))[:5]
    assert got_t == want_t, f"StringCountTopN mismatch:\ngot={got_t}\nwant={want_t}"
    print("PASS: test_fsst_gpu_pipeline (FSST contains/distinct/key_agg + StringCountTopN + sliding window + NULLs)")


class ColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class FixedCountRow(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_int64),
        ("count", ctypes.c_uint64),
        ("is_null", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class FixedLenAvgRow(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_int64),
        ("count", ctypes.c_uint64),
        ("len_sum", ctypes.c_uint64),
        ("is_null", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class ResIntDistinctRow(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_int64),
        ("rows", ctypes.c_uint64),
        ("distinct", ctypes.c_uint64),
        ("sum_hi", ctypes.c_int64),
        ("sum_lo", ctypes.c_int64),
        ("sum_n", ctypes.c_uint64),
        ("avg_sum_hi", ctypes.c_int64),
        ("avg_sum_lo", ctypes.c_int64),
        ("avg_n", ctypes.c_uint64),
        ("key_is_null", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class ResPairAggRow(ctypes.Structure):
    _fields_ = [
        ("key0", ctypes.c_int64),
        ("key1", ctypes.c_int64),
        ("count", ctypes.c_uint64),
        ("sum_hi", ctypes.c_int64),
        ("sum_lo", ctypes.c_int64),
        ("sum_n", ctypes.c_uint64),
        ("avg_sum_hi", ctypes.c_int64),
        ("avg_sum_lo", ctypes.c_int64),
        ("avg_n", ctypes.c_uint64),
        ("key_valid_mask", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
    ]


ResCompStrEmitFn = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint8,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
)
ResStrDistEmitFn = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
)
ResContainsGroupEmitFn = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32,
    ctypes.c_uint64, ctypes.c_uint64,
)
ResTopNStrEmitFn = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32,
)
ResSelectiveGroupEmitFn = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint8,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32,
    ctypes.c_uint64,
)


class ResContainsGroupSpec(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("key_str_col_idx", ctypes.c_uint32),
        ("filter_key_nonempty", ctypes.c_int32),
        ("like1_col_idx", ctypes.c_uint32),
        ("like1_lit", ctypes.POINTER(ctypes.c_uint8)),
        ("like1_len", ctypes.c_uint32),
        ("like1_negate", ctypes.c_int32),
        ("like2_col_idx", ctypes.c_uint32),
        ("like2_lit", ctypes.POINTER(ctypes.c_uint8)),
        ("like2_len", ctypes.c_uint32),
        ("like2_negate", ctypes.c_int32),
        ("min0_str_col_idx", ctypes.c_uint32),
        ("min1_str_col_idx", ctypes.c_uint32),
        ("distinct_col_idx", ctypes.c_uint32),
        ("window", ctypes.c_uint32),
    ]


class ResFixedPred(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_uint32),
        ("op", ctypes.c_int32),
        ("in_count", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("vals", ctypes.c_int64 * 8),
    ]


class ResFilteredTopNSpec(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("like_col_idx", ctypes.c_uint32),
        ("like_lit", ctypes.POINTER(ctypes.c_uint8)),
        ("like_len", ctypes.c_uint32),
        ("like_negate", ctypes.c_int32),
        ("nonempty_str_col_idx", ctypes.c_uint32),
        ("num_preds", ctypes.c_uint32),
        ("preds", ResFixedPred * 4),
        ("num_order_keys", ctypes.c_uint32),
        ("order_col_idx", ctypes.c_uint32 * 2),
        ("order_is_str", ctypes.c_int32 * 2),
        ("order_desc", ctypes.c_int32 * 2),
        ("window", ctypes.c_uint32),
    ]


class ResSelectiveGroupSpec(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("num_preds", ctypes.c_uint32),
        ("preds", ResFixedPred * 8),
        ("nonempty_str_col_idx", ctypes.c_uint32),
        ("num_int_keys", ctypes.c_uint32),
        ("int_key_col_idx", ctypes.c_uint32 * 3),
        ("int_key_transform", ctypes.c_int32 * 3),
        ("num_str_keys", ctypes.c_uint32),
        ("str_key_col_idx", ctypes.c_uint32 * 2),
        ("has_case_str0", ctypes.c_int32),
        ("case_col0", ctypes.c_uint32),
        ("case_val0", ctypes.c_int64),
        ("case_col1", ctypes.c_uint32),
        ("case_val1", ctypes.c_int64),
        ("order_by_key0_asc", ctypes.c_int32),
        ("limit", ctypes.c_uint32),
        ("offset", ctypes.c_uint32),
    ]


class TqexGpuMultiAggFilter(ctypes.Structure):
    _fields_ = [
        ("col_id", ctypes.c_uint32),
        ("pred_op", ctypes.c_int32),
        ("val", ctypes.c_int64),
    ]


class TqexGpuMultiAggKey(ctypes.Structure):
    _fields_ = [
        ("col_id", ctypes.c_uint32),
        ("transform", ctypes.c_int32),
        ("cmp_val", ctypes.c_int64),
    ]


class TqexGpuMultiAggSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("col_id", ctypes.c_uint32),
        ("aux_op", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("aux_val", ctypes.c_int64),
    ]


class GpuColumnStoreAPI(ctypes.Structure):
    _fields_ = [
        ("has_col", ctypes.CFUNCTYPE(ctypes.c_int32, ColKey)),
        ("upload_fixed", ctypes.CFUNCTYPE(ctypes.c_int, ColKey, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint64, ctypes.c_int32)),
        ("upload_varchar_flat", ctypes.CFUNCTYPE(ctypes.c_int, ColKey, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64)),
        ("upload_varchar_comp", ctypes.CFUNCTYPE(ctypes.c_int, ColKey, ctypes.c_void_p)),
        ("clear_all", ctypes.CFUNCTYPE(None)),
        ("resident_bytes", ctypes.CFUNCTYPE(ctypes.c_uint64)),
        ("dict_builder_create", ctypes.CFUNCTYPE(ctypes.c_void_p, ColKey, ctypes.c_uint64)),
        ("dict_builder_push_dict_seg", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32)),
        ("dict_builder_push_fsst_seg", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8))),
        ("dict_builder_push_flat_rows", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32)),
        ("dict_builder_mark_nulls", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint64)),
        ("dict_builder_finish", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
        ("dict_builder_destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("res_fixed_reduce", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.POINTER(FixedReduceResult))),
        ("res_distinct_i64", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))),
        ("res_string_distinct", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))),
        ("res_string_contains_count", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64))),
        ("res_fixed_count_topn", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint, ctypes.POINTER(FixedCountRow), ctypes.POINTER(ctypes.c_uint))),
        ("res_fixed_len_avg_topn", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint, ctypes.POINTER(FixedLenAvgRow), ctypes.POINTER(ctypes.c_uint))),
        ("res_string_key_agg", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint, StringKeyAggEmitFn, ctypes.c_void_p)),
        ("res_string_count_topn", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint, StringCountEmitFn, ctypes.c_void_p)),
        ("res_fixed_grouped_distinct_i64", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint, ctypes.POINTER(ResIntDistinctRow), ctypes.POINTER(ctypes.c_uint))),
        ("res_pair_heavy_agg", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint, ctypes.POINTER(ResPairAggRow), ctypes.POINTER(ctypes.c_uint))),
        ("res_composite_str_count_topn", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_uint, ResCompStrEmitFn, ctypes.c_void_p)),
        ("res_str_distinct_group_agg", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint, ResStrDistEmitFn, ctypes.c_void_p)),
        ("res_contains_grouped_agg", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResContainsGroupSpec), ResContainsGroupEmitFn, ctypes.c_void_p)),
        ("res_point_select_i64", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32))),
        ("res_filtered_topn", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResFilteredTopNSpec), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ResTopNStrEmitFn, ctypes.c_void_p)),
        ("res_selective_grouped_topn", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResSelectiveGroupSpec), ResSelectiveGroupEmitFn, ctypes.c_void_p)),
        (
            "res_grouped_fixed_multi_agg",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.POINTER(TqexGpuMultiAggFilter),
                ctypes.c_int,
                ctypes.POINTER(TqexGpuMultiAggKey),
                ctypes.c_int,
                ctypes.POINTER(TqexGpuMultiAggSpec),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ),
        ),
    ]


def _upload_dict_col(api, th, N, col_idx, strings):
    """Upload a Python list of bytes/None into COL_VARCHAR_DICT via streaming DictBuilder."""
    key = ColKey(th, N, col_idx, 0)
    b = api.dict_builder_create(key, N)
    assert b
    # Split into a dict segment (first half, entry 0 reserved for NULL per DuckDB dict format)
    # + flat rows (second half) + NULL marks
    mid = N // 2
    seg_dict = [b""]  # index 0 = DuckDB dictionary NULL sentinel
    seg_map = {}
    seg_codes = np.empty(mid, dtype=np.uint32)
    null_ids = []
    empty_delta = 0
    for i in range(mid):
        s = strings[i]
        if s is None:
            seg_codes[i] = 0
            null_ids.append(i)
        else:
            if s not in seg_map:
                seg_map[s] = len(seg_dict)
                seg_dict.append(s)
            seg_codes[i] = seg_map[s]
    empty_code = seg_map.get(b"", 0xFFFFFFFF)
    dbuf = bytearray()
    dends = [0]
    for s in seg_dict:
        dbuf.extend(s)
        dends.append(len(dbuf))
    dbytes_arr = (ctypes.c_uint8 * max(1, len(dbuf))).from_buffer(dbuf) if dbuf else (ctypes.c_uint8 * 1)(0)
    dends_arr = (ctypes.c_uint32 * len(dends))(*dends)
    rc = api.dict_builder_push_dict_seg(
        b, dbytes_arr, len(dbuf), dends_arr, len(seg_dict),
        seg_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 0, mid, empty_code,
    )
    assert rc == 0

    # Second half via push_flat_rows (non-empty) + mark_nulls
    fbuf = bytearray()
    fends = [0]
    fids = []
    for i in range(mid, N):
        s = strings[i]
        if s is None:
            null_ids.append(i)
        elif len(s) == 0:
            empty_delta += 1
        else:
            fbuf.extend(s)
            fends.append(len(fbuf))
            fids.append(i)
    if fids:
        fbytes_arr = (ctypes.c_uint8 * len(fbuf)).from_buffer(fbuf)
        fends_arr = (ctypes.c_uint32 * len(fends))(*fends)
        fids_arr = (ctypes.c_uint32 * len(fids))(*fids)
        assert api.dict_builder_push_flat_rows(b, fbytes_arr, len(fbuf), fends_arr, fids_arr, len(fids)) == 0
    if null_ids or empty_delta:
        nids_arr = (ctypes.c_uint32 * max(1, len(null_ids)))(*null_ids) if null_ids else (ctypes.c_uint32 * 1)(0)
        assert api.dict_builder_mark_nulls(b, nids_arr, len(null_ids), empty_delta) == 0
    assert api.dict_builder_finish(b) == 0
    api.dict_builder_destroy(b)
    assert api.has_col(key) == 4  # COL_VARCHAR_DICT


def test_gpu_column_store_operators(lib):
    lib.tqex_gpu_column_store_v1.restype = ctypes.POINTER(GpuColumnStoreAPI)
    api = lib.tqex_gpu_column_store_v1().contents
    api.clear_all()
    assert api.resident_bytes() == 0

    rng = np.random.default_rng(2026)
    th = 0xCAFEBABE12345678
    N = 4096
    kNoCol = 0xFFFFFFFF

    # Fixed columns: col0=group_i32(i32), col1=entity_id(i64, spans full signed range!), col2=flag_i16(i16), col3=ts_us(i64 us)
    region = rng.integers(0, 20, size=N, dtype=np.int32)
    # Include INT64_MIN/MAX extremes to guard against signed range overflow UB!
    id_pool = np.array([-(1 << 62), (1 << 62) + 7, 0, 42, 1001, 2002, 3003, 4004, 5005, 6006], dtype=np.int64)
    entity_ids = id_pool[rng.integers(0, len(id_pool), size=N)]
    adv = rng.integers(0, 4, size=N, dtype=np.int16)
    ts_us = (np.int64(1373000000) + rng.integers(0, 3600, size=N, dtype=np.int64)) * np.int64(1_000_000)

    for cidx, arr, w in [(0, region, 4), (1, entity_ids, 8), (2, adv, 2), (3, ts_us, 8)]:
        assert api.upload_fixed(ColKey(th, N, cidx, 0), arr.ctypes.data, w, None, N, 0) == 0
        assert api.has_col(ColKey(th, N, cidx, 0)) == 1
    assert api.resident_bytes() > 0

    # Dict-encoded VARCHAR columns: col4=url_col, col5=phrase_col
    url_pool = [
        b"http://www.google.com/search?q=1",
        b"https://www.google.org/a",
        b"http://example.com/page",
        b"https://yandex.ru/search/\xd1\x82\xd0\xb5\xd1\x81\xd1\x82",
        b"",
        None,
    ]
    sp_pool = [b"alpha", b"beta", b"gamma", b"", None]
    urls = [url_pool[int(i)] for i in rng.integers(0, len(url_pool), size=N)]
    sps = [sp_pool[int(i)] for i in rng.integers(0, len(sp_pool), size=N)]
    _upload_dict_col(api, th, N, 4, urls)
    _upload_dict_col(api, th, N, 5, sps)

    # Core operators: ResFixedReduce, ResDistinctI64, ResStringDistinct, ResStringContainsCount, ResFixedCountTopN, ResFixedLenAvgTopN, ResStringKeyAgg, ResStringCountTopN
    fr = FixedReduceResult()
    assert api.res_fixed_reduce(th, N, 2, kNoCol, 0, 0, 0, ctypes.byref(fr)) == 0
    assert fr.count0 == int(np.sum(adv != 0))

    d_u = ctypes.c_uint64(0)
    assert api.res_distinct_i64(th, N, 1, ctypes.byref(d_u)) == 0
    assert d_u.value == len(set(entity_ids.tolist()))

    d_s = ctypes.c_uint64(0)
    assert api.res_string_distinct(th, N, 5, ctypes.byref(d_s)) == 0
    assert d_s.value == len({s for s in sps if s is not None})

    lit = b"google"
    lit_arr = (ctypes.c_uint8 * len(lit))(*lit)
    for neg in (0, 1):
        cnt = ctypes.c_uint64(0)
        assert api.res_string_contains_count(th, N, 4, lit_arr, len(lit), neg, ctypes.byref(cnt)) == 0
        want = sum(1 for s in urls if s is not None and ((lit in s) != bool(neg)))
        assert cnt.value == want, f"res_string_contains_count(neg={neg}) got {cnt.value} want {want}"

    fc_out = (FixedCountRow * 5)()
    fc_n = ctypes.c_uint(0)
    assert api.res_fixed_count_topn(th, N, 1, 0, 0, 5, fc_out, ctypes.byref(fc_n)) == 0
    u_counts = {}
    for v in entity_ids.tolist():
        u_counts[v] = u_counts.get(v, 0) + 1
    want_fc = sorted(u_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    assert [(fc_out[i].key, fc_out[i].count) for i in range(fc_n.value)] == want_fc

    la_out = (FixedLenAvgRow * 10)()
    la_n = ctypes.c_uint(0)
    assert api.res_fixed_len_avg_topn(th, N, 0, 4, 1, 10, 1, 10, la_out, ctypes.byref(la_n)) == 0
    assert la_n.value > 0

    ska_got = []
    def on_ska(_u, kb, kl, cnt, lsum, mb, ml, mnull):
        ska_got.append((ctypes.string_at(kb, kl) if kl else b"", int(cnt), int(lsum),
                        None if mnull else (ctypes.string_at(mb, ml) if ml else b"")))
        return 0
    # Unparameterized v1 do_host_extract=1 must fail closed; parameterized v2 succeeds.
    assert api.res_string_key_agg(th, N, 4, 1, 0, 1, 1, 10, 1, 10, StringKeyAggEmitFn(on_ska), None) != 0
    api_v2 = ctypes.cast(lib.tqex_gpu_column_store_v1(), ctypes.POINTER(GpuColumnStoreAPIV2)).contents
    url_cap_spec = _make_capture_spec([b"https://", b"http://"], b"www.", b"/")
    assert api_v2.res_string_key_agg_v2(
        th, N, 4, ctypes.byref(url_cap_spec), 0, 1, 1, 10, 1, 10, StringKeyAggEmitFn(on_ska), None
    ) == 0
    assert len(ska_got) >= 3

    sct_got = []
    def on_sct(_u, kb, kl, is_null, cnt):
        sct_got.append((None if is_null else (ctypes.string_at(kb, kl) if kl else b""), int(cnt)))
        return 0
    assert api.res_string_count_topn(th, N, 5, 1, 5, StringCountEmitFn(on_sct), None) == 0
    sp_cnt = {}
    for s in sps:
        if s:
            sp_cnt[s] = sp_cnt.get(s, 0) + 1
    want_sct = sorted(sp_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    assert sct_got == want_sct

    # Grouped distinct & pair heavy-hitter: ResFixedGroupedDistinctI64 + ResPairHeavyAgg
    for by_cnt in (0, 1):
        gd_out = (ResIntDistinctRow * 5)()
        gd_n = ctypes.c_uint(0)
        assert api.res_fixed_grouped_distinct_i64(th, N, 0, 1, 2, 2, by_cnt, 5, gd_out, ctypes.byref(gd_n)) == 0
        assert gd_n.value == 5
        grp = {}
        for r_v, u_v, a_v in zip(region.tolist(), entity_ids.tolist(), adv.tolist()):
            g = grp.setdefault(r_v, [0, set(), 0])
            g[0] += 1
            g[1].add(u_v)
            g[2] += a_v
        want_gd = sorted(
            [(k, v[0], len(v[1]), v[2]) for k, v in grp.items()],
            key=lambda x: (-x[1], x[0]) if by_cnt else (-x[2], x[0]),
        )[:5]
        got_gd = [(gd_out[i].key, gd_out[i].rows, gd_out[i].distinct, (gd_out[i].sum_hi << 32) + gd_out[i].sum_lo) for i in range(gd_n.value)]
        assert got_gd == want_gd, f"grouped distinct (by_cnt={by_cnt}) mismatch: {got_gd} vs {want_gd}"

    p_out = (ResPairAggRow * 5)()
    p_n = ctypes.c_uint(0)
    assert api.res_pair_heavy_agg(th, N, 0, 2, 2, 2, 5, 5, p_out, ctypes.byref(p_n)) == 0
    assert p_n.value == 5

    # String & composite grouped operators: ResCompositeStrCountTopN, ResStrDistinctGroupAgg, ResContainsGroupedAgg
    c_got = []
    def on_comp(_u, k0, k1, mask, sb, sl, snull, cnt):
        c_got.append((int(k0), None if snull else (ctypes.string_at(sb, sl) if sl else b""), int(cnt)))
        return 0
    int_cols = (ctypes.c_uint32 * 2)(2, 0)
    int_trs = (ctypes.c_int32 * 2)(0, 0)
    assert api.res_composite_str_count_topn(th, N, 5, 1, 1, int_cols, int_trs, 0, 5, ResCompStrEmitFn(on_comp), None) == 0
    assert len(c_got) == 5

    sd_got = []
    def on_sd(_u, ik, inull, sb, sl, snull, dcnt):
        sd_got.append((None if snull else (ctypes.string_at(sb, sl) if sl else b""), int(dcnt)))
        return 0
    assert api.res_str_distinct_group_agg(th, N, 5, 1, kNoCol, 1, 5, ResStrDistEmitFn(on_sd), None) == 0
    assert len(sd_got) == 3

    cg_spec = ResContainsGroupSpec()
    cg_spec.table_hash = th
    cg_spec.row_count = N
    cg_spec.key_str_col_idx = 5
    cg_spec.filter_key_nonempty = 1
    cg_spec.like1_col_idx = 4
    cg_spec.like1_lit = lit_arr
    cg_spec.like1_len = len(lit)
    cg_spec.like1_negate = 0
    cg_spec.like2_col_idx = kNoCol
    cg_spec.min0_str_col_idx = 4
    cg_spec.min1_str_col_idx = kNoCol
    cg_spec.distinct_col_idx = 1
    cg_spec.window = 5
    cg_got = []
    def on_cg(_u, kb, kl, kn, m0b, m0l, m0n, m1b, m1l, m1n, cnt, dcnt):
        cg_got.append((ctypes.string_at(kb, kl) if kl else b"", int(cnt), int(dcnt)))
        return 0
    assert api.res_contains_grouped_agg(ctypes.byref(cg_spec), ResContainsGroupEmitFn(on_cg), None) == 0
    assert len(cg_got) == 3

    # Selective point lookup, filtered Top-N & selective grouped: ResPointSelectI64, ResFilteredTopN, ResSelectiveGroupedTopN
    pt_ids = (ctypes.c_uint32 * N)()
    pt_n = ctypes.c_uint32(0)
    target_u = int(id_pool[0])
    assert api.res_point_select_i64(th, N, 1, target_u, N, pt_ids, ctypes.byref(pt_n)) == 0
    assert pt_n.value == int(np.sum(entity_ids == target_u))

    ft_spec = ResFilteredTopNSpec()
    ft_spec.table_hash = th
    ft_spec.row_count = N
    ft_spec.like_col_idx = kNoCol
    ft_spec.nonempty_str_col_idx = 5
    ft_spec.num_preds = 0
    ft_spec.num_order_keys = 1
    ft_spec.order_col_idx[0] = 3
    ft_spec.order_is_str[0] = 0
    ft_spec.order_desc[0] = 0
    ft_spec.window = 5
    ft_ids = (ctypes.c_uint32 * 5)()
    ft_n = ctypes.c_uint32(0)
    assert api.res_filtered_topn(ctypes.byref(ft_spec), ft_ids, ctypes.byref(ft_n), kNoCol, ResTopNStrEmitFn(0), None) == 0
    assert ft_n.value == 5

    sg_spec = ResSelectiveGroupSpec()
    sg_spec.table_hash = th
    sg_spec.row_count = N
    sg_spec.num_preds = 1
    sg_spec.preds[0].col_idx = 2
    sg_spec.preds[0].op = 0  # RP_EQ
    sg_spec.preds[0].in_count = 1
    sg_spec.preds[0].vals[0] = 0
    sg_spec.nonempty_str_col_idx = 5
    sg_spec.num_int_keys = 1
    sg_spec.int_key_col_idx[0] = 3
    sg_spec.int_key_transform[0] = 2  # RES_TR_DATE_TRUNC_MINUTE_US
    sg_spec.num_str_keys = 1
    sg_spec.str_key_col_idx[0] = 5
    sg_spec.order_by_key0_asc = 0
    sg_spec.limit = 5
    sg_spec.offset = 0
    sg_got = []
    def on_sg(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
        sg_got.append((int(iks[0]), ctypes.string_at(s0b, s0l) if s0l else b"", int(cnt)))
        return 0
    assert api.res_selective_grouped_topn(ctypes.byref(sg_spec), ResSelectiveGroupEmitFn(on_sg), None) == 0
    assert len(sg_got) == 5

    api.clear_all()
    assert api.resident_bytes() == 0
    print("PASS: test_gpu_column_store_operators (DictBuilder + resident GPU TCR operators)")


def _i128_from_parts(hi: int, lo: int) -> int:
    return (int(hi) << 64) + int(lo)


def _i64_from_u64(u: int) -> int:
    u = int(u) & 0xFFFFFFFFFFFFFFFF
    return u - (1 << 64) if u >= (1 << 63) else u


def test_res_grouped_fixed_multi_agg(lib):
    import datetime
    import time

    lib.tqex_gpu_column_store_v1.restype = ctypes.POINTER(GpuColumnStoreAPI)
    api = lib.tqex_gpu_column_store_v1().contents
    api.clear_all()

    # Enum constants matching native/include/tqex_gpu_column_store_c_api.h
    MA_PRED_EQ, MA_PRED_NE, MA_PRED_LT, MA_PRED_LE, MA_PRED_GT, MA_PRED_GE = 0, 1, 2, 3, 4, 5
    MA_PRED_IS_NULL, MA_PRED_IS_NOT_NULL = 6, 7

    MA_KEY_IDENTITY = 0
    MA_KEY_TS_HOUR, MA_KEY_TS_MINUTE = 1, 2
    MA_KEY_DATE_DAY, MA_KEY_DATE_MONTH, MA_KEY_DATE_YEAR = 3, 4, 5
    MA_KEY_COND_NE, MA_KEY_COND_EQ = 6, 7
    MA_KEY_COND_GT, MA_KEY_COND_GE, MA_KEY_COND_LT, MA_KEY_COND_LE = 8, 9, 10, 11

    MA_AGG_COUNT_STAR, MA_AGG_COUNT_NONNULL = 0, 1
    MA_AGG_SUM_I64, MA_AGG_AVG_I64 = 2, 3
    MA_AGG_MIN_I64, MA_AGG_MAX_I64 = 4, 5
    MA_AGG_SUM_COND_COUNT, MA_AGG_COUNT_DISTINCT_I64 = 6, 7
    kNoCol = 0xFFFFFFFF

    def run_multi_agg(th, N, filters, keys, aggs, max_out):
        nf = len(filters)
        nk = len(keys)
        na = len(aggs)
        f_arr = (TqexGpuMultiAggFilter * nf)(*filters) if nf else None
        k_arr = (TqexGpuMultiAggKey * nk)(*keys) if nk else None
        a_arr = (TqexGpuMultiAggSpec * na)(*aggs) if na else None
        out_keys = np.zeros(max(1, nk * max_out), dtype=np.int64)
        out_knulls = np.zeros(max(1, nk * max_out), dtype=np.uint8)
        out_lo = np.zeros(max(1, na * max_out), dtype=np.uint64)
        out_hi = np.zeros(max(1, na * max_out), dtype=np.int64)
        out_cnt = np.zeros(max(1, na * max_out), dtype=np.int64)
        out_ng = ctypes.c_int(0)
        rc = api.res_grouped_fixed_multi_agg(
            th, N, f_arr, nf, k_arr, nk, a_arr, na,
            out_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if nk and max_out else None,
            out_knulls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if nk and max_out else None,
            out_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if na and max_out else None,
            out_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if na and max_out else None,
            out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if na and max_out else None,
            max_out,
            ctypes.byref(out_ng),
        )
        return rc, out_ng.value, out_keys, out_knulls, out_lo, out_hi, out_cnt

    def upload_col(th, N, cid, arr, width, valid=None):
        v_ptr = valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if valid is not None else None
        has_null = 1 if valid is not None else 0
        assert api.upload_fixed(ColKey(th, N, cid, 0), arr.ctypes.data, width, v_ptr, N, has_null) == 0

    rng = np.random.default_rng(202612)
    th = 0x1122334455667788
    N = 150_000  # spans 3 x 64K blocks for ZoneMap testing

    # Col 0: filter/small key (int32), with intentional block-level range separation
    c_filt = np.empty(N, dtype=np.int32)
    c_filt[:65536] = rng.integers(0, 10, size=65536, dtype=np.int32)
    c_filt[65536:131072] = rng.integers(100, 110, size=65536, dtype=np.int32)
    c_filt[131072:] = rng.integers(200, 210, size=N - 131072, dtype=np.int32)
    v_filt = (rng.random(N) > 0.05).astype(np.uint8)

    # Col 1: huge signed int64 (triggers true >64-bit 128-bit SUM + negative values + NULLs)
    c_big = rng.integers(-(1 << 61), (1 << 61), size=N, dtype=np.int64)
    c_big[0] = (1 << 63) - 1
    c_big[1] = -(1 << 63)
    c_big[2] = -1
    c_big[3] = 0
    v_big = (rng.random(N) > 0.12).astype(np.uint8)
    v_big[:4] = 1
    # Bias heavily positive so SUM exceeds 2^63 - 1 easily!
    c_big_pos = np.full(N, (1 << 58), dtype=np.int64)
    c_big_pos[::7] = -(1 << 55)
    c_big_pos[:4] = np.array([(1 << 62), -(1 << 62), -1, 0], dtype=np.int64)

    # Col 2: calendar dates (days since 1970-01-01), including leap years and pre-1970!
    epoch = datetime.date(1970, 1, 1)
    special_dates = [
        datetime.date(1900, 2, 28),
        datetime.date(1900, 3, 1),
        datetime.date(1969, 12, 31),
        datetime.date(1970, 1, 1),
        datetime.date(2000, 2, 29),
        datetime.date(2000, 3, 1),
        datetime.date(2012, 2, 29),
        datetime.date(2013, 7, 1),
        datetime.date(2013, 7, 31),
        datetime.date(2024, 2, 29),
        datetime.date(2100, 2, 28),
    ]
    special_days = np.array([(d - epoch).days for d in special_dates], dtype=np.int32)
    c_date = special_days[rng.integers(0, len(special_days), size=N)]
    v_date = (rng.random(N) > 0.08).astype(np.uint8)

    # Col 3: small-domain date column (span < 64: July 1..31 2013 -> bitmask COUNT(DISTINCT)!)
    base_day = (datetime.date(2013, 7, 1) - epoch).days
    c_small_day = (base_day + rng.integers(0, 31, size=N)).astype(np.int32)
    v_small_day = (rng.random(N) > 0.10).astype(np.uint8)

    # Col 4: timestamps in microseconds (including negative pre-1970 boundary values!)
    ts_special = np.array([
        -3_600_000_001,  # 1969-12-31 22:59:59.999999 -> hour 22, min 59
        -3_600_000_000,  # 1969-12-31 23:00:00.000000 -> hour 23, min 0
        -60_000_001,     # 1969-12-31 23:58:59.999999 -> hour 23, min 58
        -60_000_000,     # 1969-12-31 23:59:00.000000 -> hour 23, min 59
        -1,              # 1969-12-31 23:59:59.999999 -> hour 23, min 59
        0,               # 1970-01-01 00:00:00.000000 -> hour 0, min 0
        3_660_000_000,   # 1970-01-01 01:01:00.000000 -> hour 1, min 1
        86_399_999_999,  # 1970-01-01 23:59:59.999999 -> hour 23, min 59
    ], dtype=np.int64)
    c_ts = (np.int64(1_372_636_800) + rng.integers(0, 86400 * 3, size=N, dtype=np.int64)) * np.int64(1_000_000)
    c_ts[:len(ts_special)] = ts_special
    v_ts = (rng.random(N) > 0.04).astype(np.uint8)
    v_ts[:len(ts_special)] = 1

    # Col 5: arbitrary 64-bit distinct values (includes 0, -1, INT64_MIN, INT64_MAX + NULLs)
    dist_pool = np.concatenate([
        np.array([0, -1, -(1 << 63), (1 << 63) - 1], dtype=np.int64),
        rng.integers(-(1 << 60), (1 << 60), size=2000, dtype=np.int64),
    ])
    c_arb_dist = dist_pool[rng.integers(0, len(dist_pool), size=N)]
    v_arb_dist = (rng.random(N) > 0.07).astype(np.uint8)

    # Col 6: medium-span direct key (0..499 -> 64 < S <= 65536 global direct path!)
    c_med_key = rng.integers(0, 500, size=N, dtype=np.int32)
    v_med_key = (rng.random(N) > 0.05).astype(np.uint8)

    # Col 7: wide hash key (span > 65536, ~3000 distinct values -> hash-table path!)
    wide_pool = np.concatenate([
        np.array([0, -1, -(1 << 62), (1 << 62)], dtype=np.int64),
        rng.integers(-(1 << 50), (1 << 50), size=3000, dtype=np.int64),
    ])
    c_wide_key = wide_pool[rng.integers(0, len(wide_pool), size=N)]
    v_wide_key = (rng.random(N) > 0.06).astype(np.uint8)

    # Col 8: conditional flag col (0..3, nullable)
    c_flag = rng.integers(0, 4, size=N, dtype=np.int16)
    v_flag = (rng.random(N) > 0.15).astype(np.uint8)

    # Col 9: all-NULL column (to verify NULL-only MIN/MAX/SUM/AVG/COUNT behavior!)
    c_allnull = np.zeros(N, dtype=np.int64)
    v_allnull = np.zeros(N, dtype=np.uint8)

    upload_col(th, N, 0, c_filt, 4, v_filt)
    upload_col(th, N, 1, c_big_pos, 8, v_big)
    upload_col(th, N, 2, c_date, 4, v_date)
    upload_col(th, N, 3, c_small_day, 4, v_small_day)
    upload_col(th, N, 4, c_ts, 8, v_ts)
    upload_col(th, N, 5, c_arb_dist, 8, v_arb_dist)
    upload_col(th, N, 6, c_med_key, 4, v_med_key)
    upload_col(th, N, 7, c_wide_key, 8, v_wide_key)
    upload_col(th, N, 8, c_flag, 2, v_flag)
    upload_col(th, N, 9, c_allnull, 8, v_allnull)
    upload_col(th, N, 10, c_big, 8, None)  # non-null 64-bit signed values

    # ------------------------------------------------------------------
    # 1. Ungrouped multi-agg (num_keys = 0): all 8 agg kinds + 128-bit sum
    # ------------------------------------------------------------------
    flts = [
        TqexGpuMultiAggFilter(0, MA_PRED_GE, 100),
        TqexGpuMultiAggFilter(0, MA_PRED_LE, 205),
        TqexGpuMultiAggFilter(8, MA_PRED_IS_NOT_NULL, 0),
    ]
    aggs_u = [
        TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_COUNT_NONNULL, 1, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_SUM_I64, 1, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_AVG_I64, 10, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_MIN_I64, 2, MA_KEY_DATE_DAY, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_MAX_I64, 2, MA_KEY_DATE_YEAR, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_SUM_COND_COUNT, 8, MA_PRED_GT, 0, 1),
        TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 5, 0, 0, 0),
    ]
    rc, ng, _, _, lo, hi, cnt = run_multi_agg(th, N, flts, [], aggs_u, 1)
    assert rc == 0 and ng == 1
    mask = (v_filt != 0) & (c_filt >= 100) & (c_filt <= 205) & (v_flag != 0)
    idx_m = np.nonzero(mask)[0]
    assert int(lo[0]) == len(idx_m) and int(cnt[0]) == len(idx_m)
    m_big = mask & (v_big != 0)
    assert int(lo[1]) == int(np.sum(m_big)) and int(cnt[1]) == int(np.sum(m_big))
    want_sum128 = sum(int(x) for x in c_big_pos[m_big])
    assert abs(want_sum128) > (1 << 63), "test must overflow 64-bit signed sum"
    assert _i128_from_parts(hi[2], lo[2]) == want_sum128
    assert int(cnt[2]) == int(np.sum(m_big))
    want_avg_sum128 = sum(int(x) for x in c_big[mask])
    assert _i128_from_parts(hi[3], lo[3]) == want_avg_sum128
    assert int(cnt[3]) == len(idx_m)
    m_date = mask & (v_date != 0)
    py_dates = [epoch + datetime.timedelta(days=int(d)) for d in np.unique(c_date[m_date])]
    assert _i64_from_u64(lo[4]) == min(d.day for d in py_dates)
    assert int(cnt[4]) == int(np.sum(m_date))
    assert _i64_from_u64(lo[5]) == max(d.year for d in py_dates)
    assert int(cnt[5]) == int(np.sum(m_date))
    want_cond = int(np.sum(mask & (v_flag != 0) & (c_flag > 1)))
    assert int(lo[6]) == want_cond and int(cnt[6]) == len(idx_m)
    m_dist = mask & (v_arb_dist != 0)
    assert int(lo[7]) == len(np.unique(c_arb_dist[m_dist]))

    # Ungrouped small-domain distinct + all-NULL column + IS_NULL filter
    aggs_u2 = [
        TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 3, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_SUM_I64, 9, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_MIN_I64, 9, MA_KEY_IDENTITY, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_SUM_COND_COUNT, 9, MA_PRED_EQ, 0, 0),
    ]
    rc, ng, _, _, lo, hi, cnt = run_multi_agg(
        th, N, [TqexGpuMultiAggFilter(8, MA_PRED_IS_NULL, 0)], [], aggs_u2, 1
    )
    assert rc == 0 and ng == 1
    m_null = v_flag == 0
    assert int(lo[0]) == len(np.unique(c_small_day[m_null & (v_small_day != 0)]))
    assert int(lo[1]) == 0 and int(hi[1]) == 0 and int(cnt[1]) == 0
    assert int(lo[2]) == 0 and int(cnt[2]) == 0
    assert int(lo[3]) == 0 and int(cnt[3]) == int(np.sum(m_null))

    # Ungrouped 0-matching-rows: ZoneMap-pruned AND row-level-pruned -> ng == 1!
    for empty_flts in [
        [TqexGpuMultiAggFilter(0, MA_PRED_GT, 999999)],  # ZoneMap pruned
        [TqexGpuMultiAggFilter(0, MA_PRED_GT, 105), TqexGpuMultiAggFilter(0, MA_PRED_LT, 102)],  # row pruned
    ]:
        rc, ng, _, _, lo, hi, cnt = run_multi_agg(th, N, empty_flts, [], aggs_u, 1)
        assert rc == 0 and ng == 1
        for a in range(len(aggs_u)):
            assert int(lo[a]) == 0 and int(hi[a]) == 0 and int(cnt[a]) == 0

    # ------------------------------------------------------------------
    # 2. Direct SMEM grouped: TS_HOUR, TS_MINUTE, DATE_DAY/MONTH/YEAR, COND_NE + NULL keys
    # ------------------------------------------------------------------
    # 2a. TS_HOUR (direct SMEM S<=25) with negative timestamps + small & arb distinct!
    aggs_g = [
        TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_SUM_I64, 1, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_MIN_I64, 2, MA_KEY_DATE_DAY, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_MAX_I64, 10, MA_KEY_IDENTITY, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_SUM_COND_COUNT, 8, MA_PRED_NE, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 3, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 5, 0, 0, 0),
    ]
    rc, ng, ok, okn, lo, hi, cnt = run_multi_agg(
        th, N, [], [TqexGpuMultiAggKey(4, MA_KEY_TS_HOUR, 0)], aggs_g, 64
    )
    assert rc == 0 and ng == 25  # 0..23 + NULL!
    got_hr = {}
    for g in range(ng):
        k = None if okn[g] else int(ok[g])
        got_hr[k] = (
            int(lo[0 * 64 + g]),
            _i128_from_parts(hi[1 * 64 + g], lo[1 * 64 + g]) if cnt[1 * 64 + g] > 0 else None,
            int(cnt[1 * 64 + g]),
            _i64_from_u64(lo[2 * 64 + g]) if cnt[2 * 64 + g] > 0 else None,
            _i64_from_u64(lo[3 * 64 + g]) if cnt[3 * 64 + g] > 0 else None,
            int(lo[4 * 64 + g]),
            int(lo[5 * 64 + g]),
            int(lo[6 * 64 + g]),
        )
    # Build Python oracle for TS_HOUR
    hr_keys = np.where(v_ts != 0, (c_ts // 3_600_000_000) % 24, -1)
    # Verify negative floor division in Python matches
    assert int((np.int64(-1) // np.int64(3_600_000_000)) % 24) == 23
    assert int((np.int64(-3_600_000_001) // np.int64(3_600_000_000)) % 24) == 22
    for hv in list(range(24)) + [-1]:
        k = None if hv == -1 else hv
        m = hr_keys == hv
        mb = m & (v_big != 0)
        md = m & (v_date != 0)
        msd = m & (v_small_day != 0)
        mad = m & (v_arb_dist != 0)
        exp_min_d = min((epoch + datetime.timedelta(days=int(d))).day for d in np.unique(c_date[md])) if np.any(md) else None
        want = (
            int(np.sum(m)),
            sum(int(x) for x in c_big_pos[mb]) if np.any(mb) else None,
            int(np.sum(mb)),
            exp_min_d,
            int(c_big[m].max()) if np.any(m) else None,
            int(np.sum(m & (v_flag != 0) & (c_flag != 0))),
            len(np.unique(c_small_day[msd])),
            len(np.unique(c_arb_dist[mad])),
        )
        assert got_hr[k] == want, f"TS_HOUR key={k}: got {got_hr[k]} vs want {want}"

    # 2b. Calendar exactness: 2-key (DATE_YEAR, DATE_DAY) + DATE_MONTH verification on leap years & 1969-12-31
    rc, ng, ok, okn, lo, hi, cnt = run_multi_agg(
        th, N, [],
        [TqexGpuMultiAggKey(2, MA_KEY_DATE_YEAR, 0), TqexGpuMultiAggKey(2, MA_KEY_DATE_DAY, 0)],
        [TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
         TqexGpuMultiAggSpec(MA_AGG_MIN_I64, 2, MA_KEY_DATE_MONTH, 0, 0)],
        256,
    )
    assert rc == 0
    got_yd = {}
    for g in range(ng):
        k0 = None if okn[g] else int(ok[g])
        k1 = None if okn[256 + g] else int(ok[256 + g])
        got_yd[(k0, k1)] = (int(lo[g]), _i64_from_u64(lo[256 + g]) if cnt[256 + g] > 0 else None)
    want_yd = {}
    for d in special_dates:
        m = (v_date != 0) & (c_date == (d - epoch).days)
        k = (d.year, d.day)
        prev = want_yd.get(k)
        c_here = int(np.sum(m))
        if c_here > 0:
            if prev is None:
                want_yd[k] = [c_here, d.month]
            else:
                prev[0] += c_here
                prev[1] = min(prev[1], d.month)
    if np.any(v_date == 0):
        want_yd[(None, None)] = [int(np.sum(v_date == 0)), None]
    want_yd_t = {k: (v[0], v[1]) for k, v in want_yd.items()}
    assert got_yd == want_yd_t, f"DATE (YEAR, DAY) mismatch: {got_yd} vs {want_yd_t}"

    # 2c. KEY_COND_NE (0/1 + NULL) + TS_MINUTE
    rc, ng, ok, okn, lo, hi, cnt = run_multi_agg(
        th, N, [],
        [TqexGpuMultiAggKey(8, MA_KEY_COND_NE, 0), TqexGpuMultiAggKey(4, MA_KEY_TS_MINUTE, 0)],
        [TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0)],
        512,
    )
    assert rc == 0
    assert int(np.sum(lo[:ng])) == N
    # Spot check negative minute -60_000_001 -> minute 58
    got_cm = {(None if okn[g] else int(ok[g]), None if okn[512 + g] else int(ok[512 + g])): int(lo[g]) for g in range(ng)}
    min_keys = np.where(v_ts != 0, (c_ts // 60_000_000) % 60, -1)
    cond_keys = np.where(v_flag != 0, (c_flag != 0).astype(np.int64), -1)
    for cv in (-1, 0, 1):
        for mv in (-1, 0, 58, 59):
            c_want = int(np.sum((cond_keys == cv) & (min_keys == mv)))
            k_t = (None if cv == -1 else cv, None if mv == -1 else mv)
            assert got_cm.get(k_t, 0) == c_want, f"COND_NE+TS_MIN {k_t}: got {got_cm.get(k_t, 0)} want {c_want}"

    # 2d. Direct Global Path (64 < S <= 65536: col 6 has 500 + NULL = 501 slots) + arb distinct (G > 256!)
    rc, ng, ok, okn, lo, hi, cnt = run_multi_agg(
        th, N, [],
        [TqexGpuMultiAggKey(6, MA_KEY_IDENTITY, 0)],
        [
            TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
            TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 5, 0, 0, 0),
            TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 3, 0, 0, 0),
        ],
        600,
    )
    assert rc == 0 and ng == 501
    got_med = {
        (None if okn[g] else int(ok[g])): (int(lo[g]), int(lo[600 + g]), int(lo[1200 + g]))
        for g in range(ng)
    }
    for kv in (None, 0, 1, 250, 499):
        m = (v_med_key == 0) if kv is None else ((v_med_key != 0) & (c_med_key == kv))
        want_m = (
            int(np.sum(m)),
            len(np.unique(c_arb_dist[m & (v_arb_dist != 0)])),
            len(np.unique(c_small_day[m & (v_small_day != 0)])),
        )
        assert got_med[kv] == want_m, f"DirectGlobal key={kv}: got {got_med[kv]} want {want_m}"

    # ------------------------------------------------------------------
    # 3. General Hash-Table Path: 2-key (wide_i64, nullable_flag) + NULL!=0 + arb & small distinct
    # ------------------------------------------------------------------
    rc, ng, ok, okn, lo, hi, cnt = run_multi_agg(
        th, N,
        [TqexGpuMultiAggFilter(0, MA_PRED_NE, 5)],
        [TqexGpuMultiAggKey(7, MA_KEY_IDENTITY, 0), TqexGpuMultiAggKey(8, MA_KEY_IDENTITY, 0)],
        [
            TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
            TqexGpuMultiAggSpec(MA_AGG_SUM_I64, 1, 0, 0, 0),
            TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 3, 0, 0, 0),
            TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 5, 0, 0, 0),
        ],
        20_000,
    )
    assert rc == 0 and ng > 3000
    m_f = (v_filt != 0) & (c_filt != 5)
    got_ht = {}
    for g in range(ng):
        k0 = None if okn[g] else int(ok[g])
        k1 = None if okn[20_000 + g] else int(ok[20_000 + g])
        got_ht[(k0, k1)] = (
            int(lo[g]),
            _i128_from_parts(hi[20_000 + g], lo[20_000 + g]) if cnt[20_000 + g] > 0 else None,
            int(lo[40_000 + g]),
            int(lo[60_000 + g]),
        )
    # Verify NULL vs 0 combinations + extreme keys
    for k0_chk in (None, 0, -1, -(1 << 62), (1 << 62)):
        for k1_chk in (None, 0, 2):
            mk0 = (v_wide_key == 0) if k0_chk is None else ((v_wide_key != 0) & (c_wide_key == k0_chk))
            mk1 = (v_flag == 0) if k1_chk is None else ((v_flag != 0) & (c_flag == k1_chk))
            mg = m_f & mk0 & mk1
            if not np.any(mg):
                assert (k0_chk, k1_chk) not in got_ht
                continue
            mb = mg & (v_big != 0)
            want_g = (
                int(np.sum(mg)),
                sum(int(x) for x in c_big_pos[mb]) if np.any(mb) else None,
                len(np.unique(c_small_day[mg & (v_small_day != 0)])),
                len(np.unique(c_arb_dist[mg & (v_arb_dist != 0)])),
            )
            assert got_ht[(k0_chk, k1_chk)] == want_g, (
                f"Hash2Key {(k0_chk, k1_chk)}: got {got_ht[(k0_chk, k1_chk)]} want {want_g}"
            )
    assert sum(v[0] for v in got_ht.values()) == int(np.sum(m_f))

    # Fail-closed contract checks
    rc_ovf, _, _, _, _, _, _ = run_multi_agg(
        th, N, [], [TqexGpuMultiAggKey(7, MA_KEY_IDENTITY, 0)],
        [TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0)], 10
    )
    assert rc_ovf == -2, f"expected -2 on max_out overflow, got {rc_ovf}"
    rc_miss, _, _, _, _, _, _ = run_multi_agg(
        th, N, [], [TqexGpuMultiAggKey(999, MA_KEY_IDENTITY, 0)],
        [TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0)], 10
    )
    assert rc_miss == -2, f"expected -2 on missing col, got {rc_miss}"
    rc_bad, _, _, _, _, _, _ = run_multi_agg(
        th, N, [TqexGpuMultiAggFilter(0, 99, 0)], [], [], 1
    )
    assert rc_bad == -1, f"expected -1 on bad pred_op, got {rc_bad}"

    # SELECT DISTINCT (num_aggs == 0)
    rc_d, ng_d, ok_d, okn_d, _, _, _ = run_multi_agg(
        th, N, [], [TqexGpuMultiAggKey(8, MA_KEY_IDENTITY, 0)], [], 16
    )
    assert rc_d == 0 and ng_d == 5  # 0, 1, 2, 3, NULL

    # ------------------------------------------------------------------
    # 4. High-cardinality stress & auto-retry test (1.4M rows, ~1.1M distinct keys -> forces 1M -> 4M retry!)
    # ------------------------------------------------------------------
    api.clear_all()
    th2 = 0xAABBCCDDEEFF0011
    N_hi = 1_400_000
    G_target = 1_100_000  # > 1 << 20 (1,048,576) -> guarantees auto-retry to 1 << 22!
    # Wide 64-bit keys with known multiplicity: keys 0..G_target-1 appear once, first 300K appear twice
    hi_keys = np.empty(N_hi, dtype=np.int64)
    hi_keys[:G_target] = np.arange(G_target, dtype=np.int64) * np.int64(1_000_003) - np.int64(500_000_000_000)
    hi_keys[G_target:] = hi_keys[:N_hi - G_target]
    perm = rng.permutation(N_hi)
    hi_keys = hi_keys[perm]
    hi_vals = (np.arange(N_hi, dtype=np.int64)[perm] % 1000) - 500
    hi_sday = (np.arange(N_hi, dtype=np.int32)[perm] % 31) + 15000

    upload_col(th2, N_hi, 0, hi_keys, 8, None)
    upload_col(th2, N_hi, 1, hi_vals, 8, None)
    upload_col(th2, N_hi, 2, hi_sday, 4, None)

    aggs_hi = [
        TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_SUM_I64, 1, 0, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_MIN_I64, 1, MA_KEY_IDENTITY, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_MAX_I64, 1, MA_KEY_IDENTITY, 0, 0),
        TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 2, 0, 0, 0),
    ]
    max_hi = 1_200_000
    t0 = time.perf_counter()
    rc, ng, ok, okn, lo, hi, cnt = run_multi_agg(
        th2, N_hi, [], [TqexGpuMultiAggKey(0, MA_KEY_IDENTITY, 0)], aggs_hi, max_hi
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert rc == 0 and ng == G_target, f"hi-card retry failed: rc={rc}, ng={ng}, want={G_target}"
    assert int(np.sum(okn[:ng])) == 0
    # Vectorized exact ground-truth check across ALL 1.1M groups!
    got_k = ok[:ng]
    order = np.argsort(got_k)
    got_k_s = got_k[order]
    exp_k = np.arange(G_target, dtype=np.int64) * np.int64(1_000_003) - np.int64(500_000_000_000)
    assert np.array_equal(got_k_s, exp_k), "hi-card key set mismatch"
    dup_n = N_hi - G_target
    exp_cnt = np.ones(G_target, dtype=np.uint64)
    exp_cnt[:dup_n] = 2
    got_cnt_s = lo[:ng][order]
    assert np.array_equal(got_cnt_s, exp_cnt), "hi-card COUNT(*) mismatch"
    v_first = (np.arange(G_target, dtype=np.int64) % 1000) - 500
    v_second = (np.arange(G_target, N_hi, dtype=np.int64) % 1000) - 500
    exp_sum = v_first.copy()
    exp_sum[:dup_n] += v_second
    got_sum_s = lo[max_hi:max_hi + ng][order].view(np.int64)
    assert np.array_equal(got_sum_s, exp_sum), "hi-card SUM mismatch"
    exp_min = v_first.copy()
    exp_min[:dup_n] = np.minimum(v_first[:dup_n], v_second)
    exp_max = v_first.copy()
    exp_max[:dup_n] = np.maximum(v_first[:dup_n], v_second)
    assert np.array_equal(lo[2 * max_hi:2 * max_hi + ng][order].view(np.int64), exp_min)
    assert np.array_equal(lo[3 * max_hi:3 * max_hi + ng][order].view(np.int64), exp_max)
    d_first = (np.arange(G_target, dtype=np.int32) % 31) + 15000
    d_second = (np.arange(G_target, N_hi, dtype=np.int32) % 31) + 15000
    exp_dc = np.ones(G_target, dtype=np.uint64)
    exp_dc[:dup_n] = np.where(d_first[:dup_n] == d_second, 1, 2).astype(np.uint64)
    assert np.array_equal(lo[4 * max_hi:4 * max_hi + ng][order], exp_dc), "hi-card bitmask DISTINCT mismatch"

    # Also test high-cardinality arbitrary-domain COUNT(DISTINCT) (350K rows, 120K groups)
    api.clear_all()
    th3 = 0x5566778899AABBCC
    N_hd = 350_000
    G_hd = 120_000
    hd_keys = (np.arange(N_hd, dtype=np.int64) % G_hd) * np.int64(7919) - np.int64(1_000_000)
    # Each group g gets 2 or 3 rows; inject duplicate and distinct 64-bit values including 0
    hd_dvals = ((np.arange(N_hd, dtype=np.int64) // G_hd) % 2) * np.int64(1_000_000_007) + (np.arange(N_hd, dtype=np.int64) % G_hd)
    hd_dvals[0] = 0
    upload_col(th3, N_hd, 0, hd_keys, 8, None)
    upload_col(th3, N_hd, 1, hd_dvals, 8, None)
    rc, ng, ok, okn, lo, hi, cnt = run_multi_agg(
        th3, N_hd, [], [TqexGpuMultiAggKey(0, MA_KEY_IDENTITY, 0)],
        [TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
         TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 1, 0, 0, 0)],
        150_000,
    )
    assert rc == 0 and ng == G_hd
    ord3 = np.argsort(ok[:ng])
    got_d3 = lo[150_000:150_000 + ng][ord3]
    # For every group g in 0..G_hd-1, occurrences are g, g+G_hd, (g+2*G_hd if < N_hd):
    # row g -> 0*P + g, row g+G_hd -> 1*P + g, row g+2*G_hd -> 0*P + g (dup of row g!)
    # So EVERY group has exact distinct count = 2 (including g=0 where values are {0, 1_000_000_007})!
    assert np.all(got_d3 == 2), f"hi-card arb DISTINCT mismatch: min={got_d3.min()}, max={got_d3.max()}"

    # 5. Multi-threaded concurrency safety test (4 concurrent worker threads sharing Scratch().mu)
    from concurrent.futures import ThreadPoolExecutor
    def _worker_check(tid: int):
        rc_w, ng_w, ok_w, _, lo_w, _, _ = run_multi_agg(
            th3, N_hd,
            [TqexGpuMultiAggFilter(0, MA_PRED_GE, -1_000_000)],
            [TqexGpuMultiAggKey(0, MA_KEY_IDENTITY, 0)],
            [TqexGpuMultiAggSpec(MA_AGG_COUNT_STAR, kNoCol, 0, 0, 0),
             TqexGpuMultiAggSpec(MA_AGG_COUNT_DISTINCT_I64, 1, 0, 0, 0)],
            150_000,
        )
        assert rc_w == 0 and ng_w == G_hd, f"thread {tid}: rc={rc_w}, ng={ng_w}"
        assert int(lo_w[:ng_w].sum()) == N_hd
        assert np.all(lo_w[150_000:150_000 + ng_w] == 2)
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_worker_check, range(4)))

    api.clear_all()
    assert api.resident_bytes() == 0
    print(f"PASS: test_res_grouped_fixed_multi_agg (ungrouped+128b+calendar+NULLs+direct+hash+1.1M auto-retry+4-thread in {dt_ms:.1f}ms)")


def test_tl_expr_aot_primfuncs(lib):
    """Verify TileLang lowering and live GPU execution of the 3 AOT expr PrimFuncs."""
    import math
    import struct
    import subprocess
    from pathlib import Path

    # 1. Verify TileLang registry & dual-backend lowering in an isolated subprocess when
    # tilelang is installed (or required via TQEX_REQUIRE_TILELANG=1) so importing
    # tilelang/torch never pollutes the zero-LibTorch ctypes GPU runtime process.
    import importlib.util

    tl_dir = str(Path(__file__).resolve().parent)
    has_tilelang = importlib.util.find_spec("tilelang") is not None
    require_tilelang = os.environ.get("TQEX_REQUIRE_TILELANG") == "1"
    if has_tilelang or require_tilelang:
        lower_probe = (
            f"import sys\nsys.path.insert(0, {tl_dir!r})\n"
            "import tcr_fused_ops\nfrom tilelang.engine import lower\n"
            "expected = {'tl_expr_cond_affine_f64': 4096, 'tl_expr_date_trunc_min_i64': 0, 'tl_expr_decimal_revenue_i64': 6144}\n"
            "reg = {name: (builder, smem) for name, builder, smem in tcr_fused_ops.ALL_KERNELS}\n"
            "assert len(reg) >= 28\n"
            "for name, want_smem in expected.items():\n"
            "    assert name in reg and reg[name][1] == want_smem\n"
            "    fn = reg[name][0]()\n"
            "    cu = lower(fn, target='cuda', enable_device_compile=False).kernel_source\n"
            "    hip = lower(fn, target={'kind': 'hip', 'mcpu': 'gfx1100'}, enable_device_compile=False).kernel_source\n"
            "    assert f'{name}_kernel' in cu and f'{name}_kernel' in hip\n"
        )
        subprocess.run([sys.executable, "-c", lower_probe], check=True)
    else:
        print(
            "NOTE: skipping TileLang Python lowering probe "
            "(tilelang package absent; set TQEX_REQUIRE_TILELANG=1 to enforce)"
        )

    # 2. Live GPU execution via libtqex_rocm_fast.so (zero LibTorch)
    class _ColView(ctypes.Structure):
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

    lib.tqex_expr_engine_abi_version_v1.argtypes = []
    lib.tqex_expr_engine_abi_version_v1.restype = ctypes.c_uint32
    assert lib.tqex_expr_engine_abi_version_v1() == 1

    lib.tqex_expr_eval_aot_v1.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(_ColView),
        ctypes.c_uint32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(_ColView),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.tqex_expr_eval_aot_v1.restype = ctypes.c_int32

    maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    rt_lib, prefix = None, "cuda"
    for line in maps.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 6:
            continue
        p = parts[5].strip()
        if "libcudart.so" in p and Path(p).is_file():
            rt_lib, prefix = ctypes.CDLL(p), "cuda"
            break
        if "libamdhip64.so" in p and Path(p).is_file():
            rt_lib, prefix = ctypes.CDLL(p), "hip"
            break
    assert rt_lib is not None, "Could not bind GPU runtime library"
    g_malloc = getattr(rt_lib, f"{prefix}Malloc")
    g_malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    g_malloc.restype = ctypes.c_int
    g_free = getattr(rt_lib, f"{prefix}Free")
    g_free.argtypes = [ctypes.c_void_p]
    g_free.restype = ctypes.c_int
    g_memcpy = getattr(rt_lib, f"{prefix}Memcpy")
    g_memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    g_memcpy.restype = ctypes.c_int
    g_sync = getattr(rt_lib, f"{prefix}DeviceSynchronize")
    g_sync.argtypes = []
    g_sync.restype = ctypes.c_int

    ptrs: list[int] = []

    def alloc(nbytes: int) -> int:
        p = ctypes.c_void_p(0)
        assert g_malloc(ctypes.byref(p), max(1, nbytes)) == 0
        ptrs.append(int(p.value))
        return int(p.value)

    def upload(arr: np.ndarray) -> int:
        c = np.ascontiguousarray(arr)
        addr = alloc(int(c.nbytes))
        if c.nbytes:
            assert g_memcpy(ctypes.c_void_p(addr), ctypes.c_void_p(int(c.ctypes.data)), int(c.nbytes), 1) == 0
        return addr

    def download(addr: int, n: int, dt) -> np.ndarray:
        out = np.empty(n, dtype=dt)
        if out.nbytes:
            assert g_memcpy(ctypes.c_void_p(int(out.ctypes.data)), ctypes.c_void_p(addr), int(out.nbytes), 2) == 0
        return out

    def pack_bits(mask: np.ndarray) -> np.ndarray:
        nw = (len(mask) + 63) // 64
        pad = np.zeros(nw * 64, dtype=np.uint8)
        pad[: len(mask)] = mask.astype(np.uint8)
        return np.packbits(pad, bitorder="little").view(np.uint64)

    try:
        rng = np.random.default_rng(202607)
        n = 40_009

        # (a) tl_expr_cond_affine_f64
        cond = (rng.random(n) > 0.4).astype(np.uint8)
        x = rng.uniform(-100.0, 100.0, size=n).astype(np.float64)
        cv = rng.random(n) > 0.1
        xv = rng.random(n) > 0.1
        a_val, b_val = 2.25, -4.5
        a_bits = struct.unpack("<q", struct.pack("<d", a_val))[0]
        b_bits = struct.unpack("<q", struct.pack("<d", b_val))[0]
        in_ca = (_ColView * 2)(
            _ColView(data=upload(cond), valid_bits=upload(pack_bits(cv)), row_count=n, dtype=10, has_nulls=1),
            _ColView(data=upload(x), valid_bits=upload(pack_bits(xv)), row_count=n, dtype=9, has_nulls=1),
        )
        out_ca = ctypes.c_double(0.0)
        assert lib.tqex_expr_eval_aot_v1(0, in_ca, 2, a_bits, b_bits, None, ctypes.byref(out_ca), 0) == 0
        want_ca = float(np.sum(np.where(cv & (cond != 0) & xv, a_val * x + b_val, 0.0)))
        assert math.isclose(out_ca.value, want_ca, rel_tol=1e-10, abs_tol=1e-6)

        # (b) tl_expr_date_trunc_min_i64 (positive + negative pre-1970 + DuckDB +/-infinity & INT64_MIN)
        ts_inf = 9223372036854775807
        ts_ninf = -9223372036854775807
        ts_min = -9223372036854775808
        ts = np.array(
            [
                ts_min,
                ts_ninf,
                -60_000_001,
                -60_000_000,
                -1,
                0,
                59_999_999,
                60_000_000,
                123_456_789,
                ts_inf,
            ],
            dtype=np.int64,
        )
        d_ts_out = alloc(ts.nbytes)
        in_dt = _ColView(data=upload(ts), row_count=len(ts), dtype=3)
        dst_dt = _ColView(data=d_ts_out, row_count=len(ts), dtype=3)
        assert lib.tqex_expr_eval_aot_v1(2, ctypes.byref(in_dt), 1, 0, 0, ctypes.byref(dst_dt), None, 0) == 0
        want_dt = np.array(
            [
                ts_min,
                ts_ninf,
                -120_000_000,
                -60_000_000,
                -60_000_000,
                0,
                0,
                60_000_000,
                120_000_000,
                ts_inf,
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(download(d_ts_out, len(ts), np.int64), want_dt)

        # (c) tl_expr_decimal_revenue_i64 (exact sum + overflow detection)
        p_arr = rng.integers(-100_000, 200_000, size=n, dtype=np.int64)
        d_arr = rng.integers(0, 15, size=n, dtype=np.int64)
        in_dec = (_ColView * 2)(
            _ColView(data=upload(p_arr), row_count=n, dtype=3),
            _ColView(data=upload(d_arr), row_count=n, dtype=3),
        )
        out_dec = ctypes.c_double(0.0)
        assert lib.tqex_expr_eval_aot_v1(3, in_dec, 2, 100, 0, None, ctypes.byref(out_dec), 0) == 0
        want_dec = float(sum(int(p) * (100 - int(d)) for p, d in zip(p_arr.tolist(), d_arr.tolist())))
        assert math.isclose(out_dec.value, want_dec, rel_tol=1e-12)

        in_ovf = (_ColView * 2)(
            _ColView(data=upload(np.array([(1 << 62)], dtype=np.int64)), row_count=1, dtype=3),
            _ColView(data=upload(np.array([0], dtype=np.int64)), row_count=1, dtype=3),
        )
        assert lib.tqex_expr_eval_aot_v1(3, in_ovf, 2, 100, 0, None, ctypes.byref(out_dec), 0) == -5
    finally:
        g_sync()
        for addr in reversed(ptrs):
            g_free(ctypes.c_void_p(addr))

    print("PASS: test_tl_expr_aot_primfuncs (dual-backend lowering + cond_affine + date_trunc_min + decimal_revenue)")



# ============================================================================
# Additive V2 Pure-C ABI Structs & Live GPU Tests (v1 offsets untouched above)
# ============================================================================

kNoCol = 0xFFFFFFFF

RES_TR_IDENTITY = 0
RES_TR_EXTRACT_MINUTE_US = 1
RES_TR_DATE_TRUNC_MINUTE_US = 2
RES_TR_DATE_TRUNC_SECOND_US = 3
RES_TR_DATE_TRUNC_HOUR_US = 4
RES_TR_DATE_TRUNC_DAY_DAYS = 5

RP_EQ = 0
RP_NE = 1
RP_LT = 2
RP_LE = 3
RP_GT = 4
RP_GE = 5

TQEX_VALID_ALL_VALID = 0
TQEX_VALID_ALL_NULL = 1
TQEX_VALID_BITMASK = 2

TQEX_FIXED_SEG_UNCOMPRESSED = 4
TQEX_VNATIVE_SEG_LOCAL_DICT = 0
TQEX_VNATIVE_SEG_FALLBACK_FLAT = 3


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


class ResSelectiveGroupSpecV2(ctypes.Structure):
    _fields_ = [
        ("base", ResSelectiveGroupSpec),
        ("num_case_preds", ctypes.c_uint32),
        ("case_preds", ResFixedPred * 4),
        ("case_else_len", ctypes.c_uint32),
        ("case_else_bytes", ctypes.c_uint8 * 256),
    ]


class TqexFixedCompSegInput(ctypes.Structure):
    _fields_ = [
        ("row_start", ctypes.c_uint64),
        ("row_count", ctypes.c_uint32),
        ("encoding", ctypes.c_int32),
        ("src_width", ctypes.c_uint8),
        ("is_signed", ctypes.c_uint8),
        ("seg_has_null", ctypes.c_uint8),
        ("valid_kind", ctypes.c_uint8),
        ("const_val", ctypes.c_int64),
        ("min_val", ctypes.c_int64),
        ("max_val", ctypes.c_int64),
        ("has_minmax", ctypes.c_int32),
        ("entry_count", ctypes.c_uint32),
        ("aux_off", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("payload_ptr", ctypes.c_void_p),
        ("valid_bytes", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("valid_bits_ptr", ctypes.c_void_p),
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


class GpuColumnStoreAPIV2(GpuColumnStoreAPI):
    _fields_ = [
        # Appended after res_grouped_fixed_multi_agg (exact ABI match with tqex_gpu_column_store_c_api.h)
        ("upload_fixed_comp", ctypes.CFUNCTYPE(ctypes.c_int, ColKey, ctypes.POINTER(TqexFixedCompSegInput), ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32)),
        ("upload_varchar_native_comp", ctypes.CFUNCTYPE(ctypes.c_int, ColKey, ctypes.POINTER(TqexVarcharNativeSegInput), ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32)),
        ("has_sparse_rg", ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32)),
        ("upload_sparse_rg_fixed", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(TqexFixedCompSegInput), ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32)),
        ("upload_sparse_rg_varchar", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(TqexVarcharNativeSegInput), ctypes.c_uint32, ctypes.c_int32)),
        ("res_sparse_selective_grouped", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResSelectiveGroupSpec), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ResSelectiveGroupEmitFn, ctypes.c_void_p)),
        ("res_sparse_contains_grouped", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResContainsGroupSpec), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ResContainsGroupEmitFn, ctypes.c_void_p)),
        ("res_sparse_filtered_topn", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResFilteredTopNSpec), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ResTopNStrEmitFn, ctypes.c_void_p)),
        ("res_fixed_len_avg_topn_v2", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint, ctypes.POINTER(FixedLenAvgRow), ctypes.POINTER(ctypes.c_uint))),
        ("get_storage_stats", ctypes.c_void_p),
        ("gpu_decompress_batch", ctypes.c_void_p),
        ("arena_pool_stats", ctypes.c_void_p),
        ("invalidate_table", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64))),
        ("evict_to_free", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64))),
        ("set_table_pinned", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64))),
        ("pinned_bytes", ctypes.CFUNCTYPE(ctypes.c_uint64)),
        # Strictly appended V2 tail slots after pinned_bytes
        ("res_string_key_agg_v2", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(TqexDelimitedCaptureSpec), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint, StringKeyAggEmitFn, ctypes.c_void_p)),
        ("res_selective_grouped_topn_v2", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResSelectiveGroupSpecV2), ResSelectiveGroupEmitFn, ctypes.c_void_p)),
        ("res_sparse_selective_grouped_v2", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ResSelectiveGroupSpecV2), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ResSelectiveGroupEmitFn, ctypes.c_void_p)),
    ]


def _make_capture_spec(prefixes: list[bytes], opt_prefix: bytes, stop_char: bytes) -> TqexDelimitedCaptureSpec:
    assert 1 <= len(prefixes) <= 4
    assert len(stop_char) == 1
    spec = TqexDelimitedCaptureSpec()
    spec.num_prefixes = len(prefixes)
    for i, pref in enumerate(prefixes):
        assert len(pref) <= 32
        spec.prefix_lens[i] = len(pref)
        for j, b in enumerate(pref):
            spec.prefixes[i][j] = b
    assert len(opt_prefix) <= 16
    spec.opt_prefix_len = len(opt_prefix)
    for j, b in enumerate(opt_prefix):
        spec.opt_prefix[j] = b
    spec.stop_char = stop_char[0]
    spec.flags = 0
    return spec


def _ref_delimited_capture(s: bytes, prefixes: list[bytes], opt_prefix: bytes, stop_char: bytes) -> bytes:
    stop = stop_char[0]
    for pref in prefixes:
        if not s.startswith(pref):
            continue
        first = len(pref)
        delim = s.find(stop_char, first)
        if delim > first and delim != -1:
            if b"\n" not in s[delim + 1 :]:
                cap_begin = first
                if opt_prefix and (delim - first) > len(opt_prefix) and s[first : first + len(opt_prefix)] == opt_prefix:
                    cap_begin = first + len(opt_prefix)
                return s[cap_begin:delim]
    return s


def _pack_valid_bits_u64(valid_bools: list[bool]) -> np.ndarray:
    n = len(valid_bools)
    nw = max(1, (n + 63) // 64)
    words = np.zeros(nw, dtype=np.uint64)
    for i, v in enumerate(valid_bools):
        if v:
            words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return words


def _bitpack_u32(vals: list[int], bit_width: int) -> np.ndarray:
    n = len(vals)
    if bit_width == 0 or n == 0:
        return np.zeros(0, dtype=np.uint8)
    n_words = ((n + 31) // 32) * bit_width
    words = np.zeros(n_words, dtype=np.uint32)
    mask = (1 << bit_width) - 1 if bit_width < 32 else 0xFFFFFFFF
    for i, v in enumerate(vals):
        vm = int(v) & mask
        bp = i * bit_width
        wi = bp >> 5
        bi = bp & 31
        words[wi] |= np.uint32((vm << bi) & 0xFFFFFFFF)
        if bi + bit_width > 32:
            words[wi + 1] |= np.uint32(vm >> (32 - bi))
    return words.view(np.uint8)


def _make_vnative_local_dict_seg(row_start: int, strings: list[bytes | None]):
    uniq: list[bytes] = []
    str_to_code: dict[bytes, int] = {}
    codes: list[int] = []
    valid = [s is not None for s in strings]
    for s in strings:
        if s is None:
            codes.append(0)
        else:
            if s not in str_to_code:
                str_to_code[s] = len(uniq) + 1
                uniq.append(s)
            codes.append(str_to_code[s])
    empty_code = str_to_code.get(b"", 0xFFFFFFFF)
    num_entries = len(uniq) + 1
    idx = np.zeros(num_entries, dtype=np.uint32)
    cur = 0
    for c_idx, b in enumerate(uniq, start=1):
        cur += len(b)
        idx[c_idx] = cur
    total_bytes = cur
    pool = np.zeros(max(1, total_bytes), dtype=np.uint8)
    for c_idx, b in enumerate(uniq, start=1):
        end_off = int(idx[c_idx])
        if len(b) > 0:
            pool[total_bytes - end_off : total_bytes - end_off + len(b)] = np.frombuffer(b, dtype=np.uint8)
    max_code = max(codes) if codes else 0
    bw = max(1, max_code.bit_length()) if max_code > 0 else 1
    packed = _bitpack_u32(codes, bw)
    vwords = _pack_valid_bits_u64(valid)
    has_null = 1 if any(not v for v in valid) else 0

    seg = TqexVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = len(strings)
    seg.encoding = TQEX_VNATIVE_SEG_LOCAL_DICT
    seg.bit_width = bw
    seg.has_symtable = 0
    seg.seg_has_null = has_null
    seg.valid_kind = TQEX_VALID_BITMASK if has_null else TQEX_VALID_ALL_VALID
    seg.num_entries = num_entries
    seg.empty_code = empty_code
    seg.packed_bytes = int(packed.nbytes)
    seg.packed_ptr = int(packed.ctypes.data) if packed.nbytes > 0 else None
    seg.idx_count = num_entries
    seg.bytes_len = total_bytes
    seg.idx_ptr = int(idx.ctypes.data)
    seg.bytes_ptr = int(pool.ctypes.data) if total_bytes > 0 else None
    seg.valid_bytes = int(vwords.nbytes) if has_null else 0
    seg.valid_bits_ptr = int(vwords.ctypes.data) if has_null else None
    return seg, (packed, idx, pool, vwords)


def _make_vnative_flat_seg(row_start: int, strings: list[bytes | None]):
    n = len(strings)
    ends = np.zeros(n + 1, dtype=np.uint32)
    buf = bytearray()
    valid = [s is not None for s in strings]
    for i, s in enumerate(strings):
        if s is not None:
            buf.extend(s)
        ends[i + 1] = len(buf)
    arr = np.frombuffer(bytes(buf), dtype=np.uint8).copy() if buf else np.zeros(1, dtype=np.uint8)
    vwords = _pack_valid_bits_u64(valid)
    has_null = 1 if any(not v for v in valid) else 0

    seg = TqexVarcharNativeSegInput()
    seg.row_start = row_start
    seg.row_count = n
    seg.encoding = TQEX_VNATIVE_SEG_FALLBACK_FLAT
    seg.bit_width = 0
    seg.has_symtable = 0
    seg.seg_has_null = has_null
    seg.valid_kind = TQEX_VALID_BITMASK if has_null else TQEX_VALID_ALL_VALID
    seg.idx_count = n + 1
    seg.bytes_len = len(buf)
    seg.idx_ptr = int(ends.ctypes.data)
    seg.bytes_ptr = int(arr.ctypes.data) if len(buf) > 0 else None
    seg.valid_bytes = int(vwords.nbytes) if has_null else 0
    seg.valid_bits_ptr = int(vwords.ctypes.data) if has_null else None
    return seg, (ends, arr, vwords)


def _make_fixed_uncomp_seg(row_start: int, values: np.ndarray, valid_bools: list[bool] | None = None):
    vals = np.ascontiguousarray(values)
    n = len(vals)
    src_width = int(vals.dtype.itemsize)
    is_signed = 1 if np.issubdtype(vals.dtype, np.signedinteger) else 0
    has_null = 0
    vwords = None
    if valid_bools is not None and any(not v for v in valid_bools):
        has_null = 1
        vwords = _pack_valid_bits_u64(valid_bools)
    seg = TqexFixedCompSegInput()
    seg.row_start = row_start
    seg.row_count = n
    seg.encoding = TQEX_FIXED_SEG_UNCOMPRESSED
    seg.src_width = src_width
    seg.is_signed = is_signed
    seg.seg_has_null = has_null
    seg.valid_kind = TQEX_VALID_BITMASK if has_null else TQEX_VALID_ALL_VALID
    seg.payload_bytes = int(vals.nbytes)
    seg.payload_ptr = int(vals.ctypes.data)
    seg.valid_bytes = int(vwords.nbytes) if vwords is not None else 0
    seg.valid_bits_ptr = int(vwords.ctypes.data) if vwords is not None else None
    return seg, (vals, vwords)


def _upload_native_comp_varchar_col(api_v2, th: int, N: int, col_idx: int, strings: list[bytes | None]):
    mid = N // 2
    seg0, keep0 = _make_vnative_local_dict_seg(0, strings[:mid])
    seg1, keep1 = _make_vnative_flat_seg(mid, strings[mid:])
    segs = (TqexVarcharNativeSegInput * 2)(seg0, seg1)
    has_null = 1 if any(s is None for s in strings) else 0
    key = ColKey(th, N, col_idx, 0)
    assert api_v2.upload_varchar_native_comp(key, segs, 2, N, has_null) == 0
    assert api_v2.has_col(key) == 5  # COL_VARCHAR_NATIVE_COMP
    return keep0, keep1


def _upload_flat_varchar_col(api_v2, th: int, N: int, col_idx: int, strings: list[bytes | None]):
    buf = bytearray()
    ends = [0]
    ne_ids = []
    row_len = np.zeros(N, dtype=np.uint16)
    empty_rows = 0
    null_rows = 0
    for i, s in enumerate(strings):
        if s is None:
            null_rows += 1
        elif len(s) == 0:
            empty_rows += 1
        else:
            buf.extend(s)
            ends.append(len(buf))
            ne_ids.append(i)
            row_len[i] = min(65535, len(s))
    b_arr = (ctypes.c_uint8 * max(1, len(buf))).from_buffer(buf) if buf else (ctypes.c_uint8 * 1)(0)
    e_arr = (ctypes.c_uint32 * len(ends))(*ends)
    id_arr = (ctypes.c_uint32 * max(1, len(ne_ids)))(*ne_ids) if ne_ids else (ctypes.c_uint32 * 1)(0)
    rl_ptr = row_len.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    key = ColKey(th, N, col_idx, 0)
    assert api_v2.upload_varchar_flat(key, b_arr, len(buf), e_arr, id_arr, len(ne_ids), rl_ptr, N, empty_rows, null_rows) == 0
    assert api_v2.has_col(key) == 2  # COL_VARCHAR_FLAT


def test_gpu_column_store_v2_operators(lib):
    """Verify V2 additive C ABI tail slots: delimited capture, generalized string_case, and date_trunc."""
    assert ctypes.sizeof(TqexDelimitedCaptureSpec) == 152

    # Obtain V2 view over the exact same v1 singleton without altering GpuColumnStoreAPI v1 layout.
    lib.tqex_gpu_column_store_v1.restype = ctypes.c_void_p
    raw_ptr = ctypes.cast(lib.tqex_gpu_column_store_v1(), ctypes.POINTER(GpuColumnStoreAPIV2))
    api = raw_ptr.contents
    assert bool(api.res_string_key_agg_v2)
    assert bool(api.res_selective_grouped_topn_v2)
    assert bool(api.res_sparse_selective_grouped_v2)

    api.clear_all()
    assert api.resident_bytes() == 0

    # ------------------------------------------------------------------
    # Part A: res_string_key_agg_v2 across COL_VARCHAR_DICT, COL_VARCHAR_NATIVE_COMP, COL_VARCHAR_FLAT
    # ------------------------------------------------------------------
    th_a = 0x20261213AA000001
    base_strings: list[bytes | None] = [
        # Emails for ^([^@]+)@.*$ with MIN(col) checks where k0 = 0 < 7
        b"alice@z.example.com",
        b"alice@a.example.com",
        b"alice@m.example.com",
        b"bob@z.org",
        b"bob@b.org",
        b"plain_without_at",
        # Prefix backtrack for ^a?([^/]+)/.*$ (a/x -> a, ab/x -> b) and ^a?b?([^/]+)/.*$
        b"a/first",
        b"a/second",
        b"ab/third",
        b"ab/fourth",
        b"c/fifth",
        # FTP + opt_prefix backtrack for ^ftp://(?:pub\.)?([^/]+)/.*$
        b"ftp://pub.mirror.org/file1",
        b"ftp://mirror.org/file0",
        b"ftp://pub./only_opt_prefix",
        b"ftp://no_trailing_slash",
        # Default URL patterns + newline after delim + UTF-8
        b"https://www.example.com/path1",
        b"http://example.com/path0",
        b"http://www./opt_bt",
        b"http://example.com/line1\nline2",
        "caf\u00e9@host.net".encode("utf-8"),
        "caf\u00e9@aaa.net".encode("utf-8"),
        b"",
        None,
    ]
    strings_a = base_strings * 20  # 460 rows
    N_a = len(strings_a)

    _upload_dict_col(api, th_a, N_a, 10, strings_a)
    _upload_native_comp_varchar_col(api, th_a, N_a, 11, strings_a)
    _upload_flat_varchar_col(api, th_a, N_a, 12, strings_a)

    spec_default_url = _make_capture_spec([b"https://", b"http://"], b"www.", b"/")
    spec_email = _make_capture_spec([b""], b"", b"@")
    spec_prefix_bt = _make_capture_spec([b"a", b""], b"", b"/")
    spec_ftp = _make_capture_spec([b"ftp://"], b"pub.", b"/")

    def ref_key_agg(rows, spec_tuple, byte_length: int, compute_min: int):
        groups = {}
        for s in rows:
            if s is None or len(s) == 0:
                continue
            if spec_tuple is None:
                k = s
            else:
                k = _ref_delimited_capture(s, spec_tuple[0], spec_tuple[1], spec_tuple[2])
            rlen = len(s) if byte_length else len(s.decode("utf-8"))
            if k not in groups:
                groups[k] = [0, 0, s if compute_min else None]
            groups[k][0] += 1
            groups[k][1] += rlen
            if compute_min and s < groups[k][2]:
                groups[k][2] = s
        out = [(k, v[0], v[1], v[2]) for k, v in groups.items()]
        out.sort(key=lambda r: (-(r[2] / r[1]), r[0]))
        return out

    def run_v2_key_agg(col_idx: int, spec, byte_length: int, compute_min: int):
        got = []
        def on_row(_u, kb, kl, cnt, lsum, mb, ml, mnull):
            k = ctypes.string_at(kb, kl) if kl else b""
            mv = None if mnull else (ctypes.string_at(mb, ml) if ml else b"")
            got.append((k, int(cnt), int(lsum), mv))
            return 0
        sp_ptr = ctypes.byref(spec) if spec is not None else None
        rc = api.res_string_key_agg_v2(
            th_a, N_a, col_idx, sp_ptr, byte_length, compute_min, 1, 0, 1, 64, StringKeyAggEmitFn(on_row), None
        )
        assert rc == 0, f"res_string_key_agg_v2 failed rc={rc} on col={col_idx}"
        return got

    test_patterns = [
        ("identity", None, None),
        ("default_url", spec_default_url, ([b"https://", b"http://"], b"www.", b"/")),
        ("email", spec_email, ([b""], b"", b"@")),
        ("prefix_backtrack", spec_prefix_bt, ([b"a", b""], b"", b"/")),
        ("ftp_opt_backtrack", spec_ftp, ([b"ftp://"], b"pub.", b"/")),
        # Repeat default_url -> email -> ftp on SAME column to prove zero VarcharHashIndex poisoning!
        ("default_url_repeat", spec_default_url, ([b"https://", b"http://"], b"www.", b"/")),
        ("email_repeat", spec_email, ([b""], b"", b"@")),
    ]

    for col_idx in (10, 11, 12):
        for name, cspec, ref_tuple in test_patterns:
            for byte_length in (0, 1):
                got = run_v2_key_agg(col_idx, cspec, byte_length, 1)
                want = ref_key_agg(strings_a, ref_tuple, byte_length, 1)
                assert got == want, f"col={col_idx} pat={name} byte_len={byte_length}: got={got[:5]} want={want[:5]}"

        # Removed unparameterized v1 do_host_extract=1 MUST fail closed; v1 identity mode (0)
        # still matches res_string_key_agg_v2(capture_spec=NULL) bit-for-bit.
        legacy_got = []
        def on_v1(_u, kb, kl, cnt, lsum, mb, ml, mnull):
            k = ctypes.string_at(kb, kl) if kl else b""
            mv = None if mnull else (ctypes.string_at(mb, ml) if ml else b"")
            legacy_got.append((k, int(cnt), int(lsum), mv))
            return 0
        assert api.res_string_key_agg(th_a, N_a, col_idx, 1, 0, 1, 1, 0, 1, 64, StringKeyAggEmitFn(on_v1), None) != 0
        assert api.res_string_key_agg(th_a, N_a, col_idx, 0, 0, 1, 1, 0, 1, 64, StringKeyAggEmitFn(on_v1), None) == 0
        assert legacy_got == run_v2_key_agg(col_idx, None, 0, 1)

        # Invalid capture specs must fail closed
        bad_spec = _make_capture_spec([b""], b"", b"\n")
        assert api.res_string_key_agg_v2(th_a, N_a, col_idx, ctypes.byref(bad_spec), 1, 0, 1, 0, 1, 10, StringKeyAggEmitFn(on_v1), None) != 0
        bad_spec2 = TqexDelimitedCaptureSpec()
        bad_spec2.num_prefixes = 0
        bad_spec2.stop_char = ord("/")
        assert api.res_string_key_agg_v2(th_a, N_a, col_idx, ctypes.byref(bad_spec2), 1, 0, 1, 0, 1, 10, StringKeyAggEmitFn(on_v1), None) != 0

    # ------------------------------------------------------------------
    # Part B: res_selective_grouped_topn_v2 (1..4 preds, NULL -> ELSE, group merge, DATE_TRUNC +/-inf)
    # ------------------------------------------------------------------
    th_b = 0x20261213BB000002
    # Construct deterministic rows covering all 6 ops, NULL predicate cols, ELSE group merge, NULL s, and timestamps
    ts_inf = 9223372036854775807
    ts_ninf = -9223372036854775807
    ts_min = -9223372036854775808
    # Tuples: (a, b, c, d, ts, s) where None indicates SQL NULL
    base_rows_b = [
        # WHEN true && s == 'other' -> MUST merge with ELSE 'other'!
        (10, 5, 20, 100, 1_500_000, b"other"),
        (10, 5, 20, 100, 1_500_000, b"other"),
        # WHEN false -> ELSE 'other'
        (3, 5, 20, 100, -1, b"alpha"),
        # NULL in predicate col 'a' -> ELSE 'other'
        (None, 5, 20, 100, -60_000_001, b"alpha"),
        # NULL in predicate col 'b' -> ELSE 'other'
        (10, None, 20, 100, 0, b"alpha"),
        # WHEN true && s == 'alpha'
        (10, 5, 20, 100, 3_600_000_001, b"alpha"),
        (12, 6, 15, 90, 86_400_000_001, b"alpha"),
        (15, 7, 10, 80, ts_inf, b"alpha"),
        # WHEN true && s == 'beta'
        (10, 5, 20, 100, ts_ninf, b"beta"),
        (11, 8, 12, 70, ts_min, b"beta"),
        # WHEN true && s IS NULL -> NULL key preserved separately from ELSE 'other'
        (10, 5, 20, 100, 120_000_000, None),
        # WHEN true && s == '' (empty string distinct from 'other' and NULL)
        (10, 5, 20, 100, 120_000_000, b""),
    ]
    rows_b = base_rows_b * 10
    N_b = len(rows_b)

    def _upload_nullable_i64(col_idx: int, vals_opt: list[int | None]):
        arr = np.array([0 if v is None else v for v in vals_opt], dtype=np.int64)
        valid = np.array([0 if v is None else 1 for v in vals_opt], dtype=np.uint8)
        has_null = 1 if any(v is None for v in vals_opt) else 0
        key = ColKey(th_b, N_b, col_idx, 0)
        assert api.upload_fixed(
            key, arr.ctypes.data, 8, valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), N_b, has_null
        ) == 0

    _upload_nullable_i64(0, [r[0] for r in rows_b])
    _upload_nullable_i64(1, [r[1] for r in rows_b])
    _upload_nullable_i64(2, [r[2] for r in rows_b])
    _upload_nullable_i64(3, [r[3] for r in rows_b])
    _upload_nullable_i64(4, [r[4] for r in rows_b])
    s_b = [r[5] for r in rows_b]
    _upload_dict_col(api, th_b, N_b, 5, s_b)
    _upload_native_comp_varchar_col(api, th_b, N_b, 6, s_b)

    def _eval_pred(val: int | None, op: int, rhs: int) -> bool:
        if val is None:
            return False
        if op == RP_EQ:
            return val == rhs
        if op == RP_NE:
            return val != rhs
        if op == RP_LT:
            return val < rhs
        if op == RP_LE:
            return val <= rhs
        if op == RP_GT:
            return val > rhs
        if op == RP_GE:
            return val >= rhs
        raise ValueError(op)

    def _set_case_spec(sp: ResSelectiveGroupSpecV2, preds: list[tuple[int, int, int]], else_bytes: bytes):
        sp.num_case_preds = len(preds)
        for idx, (cid, op, rhs) in enumerate(preds):
            sp.case_preds[idx].col_idx = cid
            sp.case_preds[idx].op = op
            sp.case_preds[idx].in_count = 1
            sp.case_preds[idx].vals[0] = rhs
        sp.case_else_len = len(else_bytes)
        for i, b in enumerate(else_bytes):
            sp.case_else_bytes[i] = b

    # Test 4-pred conjunction using RP_GT, RP_GE, RP_LE, RP_NE + NULL predicate col -> ELSE 'other' + group merge
    for str_col_idx in (5, 6):
        sp = ResSelectiveGroupSpecV2()
        sp.base.table_hash = th_b
        sp.base.row_count = N_b
        sp.base.num_preds = 0
        sp.base.nonempty_str_col_idx = kNoCol
        sp.base.num_int_keys = 0
        sp.base.num_str_keys = 1
        sp.base.str_key_col_idx[0] = str_col_idx
        sp.base.limit = 20
        sp.base.offset = 0
        case_preds = [(0, RP_GT, 5), (1, RP_GE, 5), (2, RP_LE, 20), (3, RP_NE, 999)]
        _set_case_spec(sp, case_preds, b"other")

        got_b = {}
        def on_sg_b(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
            k = None if s0n else (ctypes.string_at(s0b, s0l) if s0l else b"")
            got_b[k] = got_b.get(k, 0) + int(cnt)
            return 0
        assert api.res_selective_grouped_topn_v2(ctypes.byref(sp), ResSelectiveGroupEmitFn(on_sg_b), None) == 0

        want_b = {}
        for r in rows_b:
            ok = all(_eval_pred(r[cid], op, rhs) for cid, op, rhs in case_preds)
            k = r[5] if ok else b"other"
            want_b[k] = want_b.get(k, 0) + 1
        assert got_b == want_b, f"full-col string_case col={str_col_idx}: got={got_b} want={want_b}"
        # Explicit group-merge assertion: 20 WHEN-true 'other' + 30 WHEN-false/NULL -> 50 merged 'other'!
        assert got_b[b"other"] == 50
        assert got_b[None] == 10
        assert got_b[b""] == 10

        # Also test RP_EQ and RP_LT on 2 predicates
        sp2 = ResSelectiveGroupSpecV2()
        sp2.base.table_hash = th_b
        sp2.base.row_count = N_b
        sp2.base.num_preds = 0
        sp2.base.nonempty_str_col_idx = kNoCol
        sp2.base.num_int_keys = 0
        sp2.base.num_str_keys = 1
        sp2.base.str_key_col_idx[0] = str_col_idx
        sp2.base.limit = 20
        sp2.base.offset = 0
        case_preds2 = [(0, RP_EQ, 10), (3, RP_LT, 105)]
        _set_case_spec(sp2, case_preds2, b"fallback")
        got_b2 = {}
        def on_sg_b2(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
            k = None if s0n else (ctypes.string_at(s0b, s0l) if s0l else b"")
            got_b2[k] = got_b2.get(k, 0) + int(cnt)
            return 0
        assert api.res_selective_grouped_topn_v2(ctypes.byref(sp2), ResSelectiveGroupEmitFn(on_sg_b2), None) == 0
        want_b2 = {}
        for r in rows_b:
            ok = all(_eval_pred(r[cid], op, rhs) for cid, op, rhs in case_preds2)
            k = r[5] if ok else b"fallback"
            want_b2[k] = want_b2.get(k, 0) + 1
        assert got_b2 == want_b2, f"full-col RP_EQ/RP_LT col={str_col_idx}: got={got_b2} want={want_b2}"

    # Verify RES_TR_DATE_TRUNC_{SECOND,MINUTE,HOUR,DAY} including +/-infinity on full-col v2
    def _ref_tr_int(v: int, tr: int) -> int:
        if tr in (RES_TR_DATE_TRUNC_SECOND_US, RES_TR_DATE_TRUNC_MINUTE_US, RES_TR_DATE_TRUNC_HOUR_US):
            if v in (ts_min, ts_ninf, ts_inf):
                return v
            step = {
                RES_TR_DATE_TRUNC_SECOND_US: 1_000_000,
                RES_TR_DATE_TRUNC_MINUTE_US: 60_000_000,
                RES_TR_DATE_TRUNC_HOUR_US: 3_600_000_000,
            }[tr]
            return (v // step) * step
        if tr == RES_TR_DATE_TRUNC_DAY_DAYS:
            if v == ts_min:
                return -2147483648
            if v == ts_ninf:
                return -2147483647
            if v == ts_inf:
                return 2147483647
            return v // 86_400_000_000
        raise ValueError(tr)

    for tr in (
        RES_TR_DATE_TRUNC_SECOND_US,
        RES_TR_DATE_TRUNC_MINUTE_US,
        RES_TR_DATE_TRUNC_HOUR_US,
        RES_TR_DATE_TRUNC_DAY_DAYS,
    ):
        sp_dt = ResSelectiveGroupSpecV2()
        sp_dt.base.table_hash = th_b
        sp_dt.base.row_count = N_b
        sp_dt.base.num_preds = 0
        sp_dt.base.nonempty_str_col_idx = kNoCol
        sp_dt.base.num_int_keys = 1
        sp_dt.base.int_key_col_idx[0] = 4
        sp_dt.base.int_key_transform[0] = tr
        sp_dt.base.num_str_keys = 0
        sp_dt.base.order_by_key0_asc = 1
        sp_dt.base.limit = 50
        sp_dt.base.offset = 0

        got_dt = []
        def on_dt(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
            got_dt.append((int(iks[0]), int(cnt)))
            return 0
        assert api.res_selective_grouped_topn_v2(ctypes.byref(sp_dt), ResSelectiveGroupEmitFn(on_dt), None) == 0
        want_dt_map = {}
        for r in rows_b:
            tk = _ref_tr_int(r[4], tr)
            want_dt_map[tk] = want_dt_map.get(tk, 0) + 1
        want_dt = sorted(want_dt_map.items(), key=lambda kv: kv[0])
        assert got_dt == want_dt, f"full-col date_trunc tr={tr}: got={got_dt} want={want_dt}"

    # ------------------------------------------------------------------
    # Part C: res_sparse_selective_grouped_v2 (single-RG & multi-RG, ELSE 'zzz' tie-break, merge, DATE_TRUNC)
    # ------------------------------------------------------------------
    th_c = 0x20261213CC000003
    # RG 0: 10 rows; RG 1: 10 rows -> total 20 rows across 2 sparse RGs
    # Carefully craft equal-count ties between 'aaa' (WHEN true) and 'zzz' (ELSE 'zzz')!
    rg0_rows = [
        # (a, b, ts, s)
        (10, 1, ts_inf, b"aaa"),
        (10, 1, -1, b"aaa"),
        (10, 1, 1_500_000, b"zzz"),   # WHEN true && s == 'zzz' -> merges with ELSE 'zzz'!
        (0, 1, ts_ninf, b"ignored1"), # WHEN false -> ELSE 'zzz'
        (None, 1, ts_min, b"ignored2"),  # NULL pred col -> ELSE 'zzz'
        (10, 1, 0, b"aaa"),           # total 'aaa' in RG0 = 3, total 'zzz' in RG0 = 3 (EXACT TIE!)
        (10, 1, 60_000_000, b"mmm"),
        (10, 1, 3_600_000_000, b"mmm"),
        (10, 1, 86_400_000_000, None),
        (10, 2, 86_400_000_000, b"ccc"),
    ]
    rg1_rows = [
        (10, 1, ts_inf, b"aaa"),
        (10, 1, -60_000_001, b"aaa"),
        (10, 1, 1_500_000, b"zzz"),   # WHEN true && s == 'zzz'
        (0, 1, ts_ninf, b"ignored3"), # WHEN false -> ELSE 'zzz'
        (10, None, ts_min, b"ignored4"),  # NULL pred col 'b' -> ELSE 'zzz'
        (10, 1, 0, b"aaa"),           # total 'aaa' across RG0+RG1 = 6, 'zzz' = 6 (EXACT TIE!)
        (10, 1, 60_000_000, b"mmm"),
        (10, 1, 3_600_000_000, b"mmm"),
        (10, 1, 86_400_000_000, None),
        (10, 2, 86_400_000_000, b"ccc"),
    ]
    N_c = len(rg0_rows) + len(rg1_rows)

    def _upload_sparse_rg(rg_idx: int, rg_start: int, rows_rg, use_dict: bool):
        rc_rg = len(rows_rg)
        for col_i, tup_i in ((0, 0), (1, 1), (2, 2)):
            vals = np.array([0 if r[tup_i] is None else r[tup_i] for r in rows_rg], dtype=np.int64)
            vbool = [r[tup_i] is not None for r in rows_rg]
            has_n = 1 if any(not v for v in vbool) else 0
            seg, _keep = _make_fixed_uncomp_seg(0, vals, vbool)
            assert api.upload_sparse_rg_fixed(
                th_c, N_c, col_i, rg_idx, rg_start, rc_rg, ctypes.byref(seg), 1, 8, 1, has_n
            ) == 0
        strs = [r[3] for r in rows_rg]
        has_sn = 1 if any(s is None for s in strs) else 0
        if use_dict:
            vseg, _vkeep = _make_vnative_local_dict_seg(0, strs)
        else:
            vseg, _vkeep = _make_vnative_flat_seg(0, strs)
        assert api.upload_sparse_rg_varchar(
            th_c, N_c, 3, rg_idx, rg_start, rc_rg, ctypes.byref(vseg), 1, has_sn
        ) == 0

    _upload_sparse_rg(0, 0, rg0_rows, use_dict=True)
    _upload_sparse_rg(1, len(rg0_rows), rg1_rows, use_dict=False)

    # Test tie-break sort ('aaa' BEFORE 'zzz' on tied count!) + group merge + NULL pred -> ELSE on BOTH single-RG & multi-RG
    for rg_list, expected_rows in (([0], rg0_rows), ([0, 1], rg0_rows + rg1_rows)):
        rg_arr = (ctypes.c_uint32 * len(rg_list))(*rg_list)
        sp_s = ResSelectiveGroupSpecV2()
        sp_s.base.table_hash = th_c
        sp_s.base.row_count = N_c
        sp_s.base.num_preds = 0
        sp_s.base.nonempty_str_col_idx = kNoCol
        sp_s.base.num_int_keys = 0
        sp_s.base.num_str_keys = 1
        sp_s.base.str_key_col_idx[0] = 3
        sp_s.base.limit = 10
        sp_s.base.offset = 0
        case_preds_s = [(0, RP_EQ, 10), (1, RP_EQ, 1)]
        _set_case_spec(sp_s, case_preds_s, b"zzz")

        got_s = []
        def on_sp(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
            k = None if s0n else (ctypes.string_at(s0b, s0l) if s0l else b"")
            got_s.append((k, int(cnt)))
            return 0
        assert api.res_sparse_selective_grouped_v2(
            ctypes.byref(sp_s), rg_arr, len(rg_list), ResSelectiveGroupEmitFn(on_sp), None
        ) == 0

        # Expected: 'aaa' and 'zzz' tied at top count; 'zzz' has 1 merged WHEN-true + 3 ELSE ('zzz' = 4 per RG, wait check!)
        want_map = {}
        for r in expected_rows:
            ok = _eval_pred(r[0], RP_EQ, 10) and _eval_pred(r[1], RP_EQ, 1)
            k = r[3] if ok else b"zzz"
            want_map[k] = want_map.get(k, 0) + 1
        # Wait: in rg0_rows: (10,2,'ccc') is WHEN false -> also ELSE 'zzz'! Let's check exact counts & run tie-break test with filter b == 1!
        assert dict(got_s) == want_map, f"sparse rgs={rg_list}: got={got_s} want={want_map}"

        # Now add WHERE b == 1 (excluding (10,2,'ccc') and (10,None,'ignored4')) OR filter col0 != 999 so 'aaa' and 'zzz' have EXACT TIE!
        # With WHERE a IS NOT filtered and case_preds = [(0, RP_EQ, 10), (1, RP_LE, 1)]:
        # For RG0: 'aaa'=3, 'zzz'=3 (1 WHEN-true 'zzz' + 1 (0,1) + 1 (None,1) + 1 (10,2) = 4 -> let's use WHERE b == 1!)
        sp_tie = ResSelectiveGroupSpecV2()
        sp_tie.base.table_hash = th_c
        sp_tie.base.row_count = N_c
        sp_tie.base.num_preds = 1
        sp_tie.base.preds[0].col_idx = 1
        sp_tie.base.preds[0].op = RP_EQ
        sp_tie.base.preds[0].in_count = 1
        sp_tie.base.preds[0].vals[0] = 1
        sp_tie.base.nonempty_str_col_idx = kNoCol
        sp_tie.base.num_int_keys = 0
        sp_tie.base.num_str_keys = 1
        sp_tie.base.str_key_col_idx[0] = 3
        sp_tie.base.limit = 2
        sp_tie.base.offset = 0
        _set_case_spec(sp_tie, [(0, RP_EQ, 10)], b"zzz")

        got_tie = []
        def on_tie(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
            k = None if s0n else (ctypes.string_at(s0b, s0l) if s0l else b"")
            got_tie.append((k, int(cnt)))
            return 0
        assert api.res_sparse_selective_grouped_v2(
            ctypes.byref(sp_tie), rg_arr, len(rg_list), ResSelectiveGroupEmitFn(on_tie), None
        ) == 0
        # For RG0 alone: 'aaa'=3, 'zzz'=3 -> 'aaa' MUST sort before 'zzz'!
        # For RG0+RG1: 'aaa'=6, 'zzz'=5 (since (10,None) filtered out by b==1), so let's also check limit=1 on RG0!
        if rg_list == [0]:
            assert got_tie == [(b"aaa", 3), (b"zzz", 3)], f"sparse single-RG ELSE 'zzz' tie-break failed: {got_tie}"
            sp_tie.base.limit = 1
            got_top1 = []
            def on_top1(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
                k = None if s0n else (ctypes.string_at(s0b, s0l) if s0l else b"")
                got_top1.append((k, int(cnt)))
                return 0
            assert api.res_sparse_selective_grouped_v2(
                ctypes.byref(sp_tie), rg_arr, 1, ResSelectiveGroupEmitFn(on_top1), None
            ) == 0
            assert got_top1 == [(b"aaa", 3)], f"sparse single-RG limit=1 tie-break failed: {got_top1}"

        # Sparse-RG DATE_TRUNC_{SECOND,MINUTE,HOUR,DAY} including +/-infinity
        for tr in (
            RES_TR_DATE_TRUNC_SECOND_US,
            RES_TR_DATE_TRUNC_MINUTE_US,
            RES_TR_DATE_TRUNC_HOUR_US,
            RES_TR_DATE_TRUNC_DAY_DAYS,
        ):
            sp_sdt = ResSelectiveGroupSpecV2()
            sp_sdt.base.table_hash = th_c
            sp_sdt.base.row_count = N_c
            sp_sdt.base.num_preds = 0
            sp_sdt.base.nonempty_str_col_idx = kNoCol
            sp_sdt.base.num_int_keys = 1
            sp_sdt.base.int_key_col_idx[0] = 2
            sp_sdt.base.int_key_transform[0] = tr
            sp_sdt.base.num_str_keys = 0
            sp_sdt.base.order_by_key0_asc = 1
            sp_sdt.base.limit = 50
            sp_sdt.base.offset = 0
            got_sdt = []
            def on_sdt(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
                got_sdt.append((int(iks[0]), int(cnt)))
                return 0
            assert api.res_sparse_selective_grouped_v2(
                ctypes.byref(sp_sdt), rg_arr, len(rg_list), ResSelectiveGroupEmitFn(on_sdt), None
            ) == 0
            want_smap = {}
            for r in expected_rows:
                tk = _ref_tr_int(r[2], tr)
                want_smap[tk] = want_smap.get(tk, 0) + 1
            assert got_sdt == sorted(want_smap.items(), key=lambda kv: kv[0]), (
                f"sparse rgs={rg_list} date_trunc tr={tr}: got={got_sdt} want={sorted(want_smap.items())}"
            )

    # Also test multi-RG exact tie-break between 'aaa' and ELSE 'zzz' (RG2 + RG3 where both have exact count 6!)
    th_tie = 0x20261213DD000004
    tie_rg = [
        (10, b"aaa"),
        (10, b"aaa"),
        (10, b"aaa"),
        (10, b"zzz"),
        (0, b"x"),
        (None, b"y"),
    ]
    N_tie = len(tie_rg) * 2
    for rg_i in (0, 1):
        vals = np.array([0 if r[0] is None else r[0] for r in tie_rg], dtype=np.int64)
        vb = [r[0] is not None for r in tie_rg]
        fseg, _fk = _make_fixed_uncomp_seg(0, vals, vb)
        assert api.upload_sparse_rg_fixed(th_tie, N_tie, 0, rg_i, rg_i * len(tie_rg), len(tie_rg), ctypes.byref(fseg), 1, 8, 1, 1) == 0
        vseg, _vk = _make_vnative_local_dict_seg(0, [r[1] for r in tie_rg]) if rg_i == 0 else _make_vnative_flat_seg(0, [r[1] for r in tie_rg])
        assert api.upload_sparse_rg_varchar(th_tie, N_tie, 1, rg_i, rg_i * len(tie_rg), len(tie_rg), ctypes.byref(vseg), 1, 0) == 0
    sp_mtie = ResSelectiveGroupSpecV2()
    sp_mtie.base.table_hash = th_tie
    sp_mtie.base.row_count = N_tie
    sp_mtie.base.num_preds = 0
    sp_mtie.base.nonempty_str_col_idx = kNoCol
    sp_mtie.base.num_int_keys = 0
    sp_mtie.base.num_str_keys = 1
    sp_mtie.base.str_key_col_idx[0] = 1
    sp_mtie.base.limit = 1
    sp_mtie.base.offset = 0
    _set_case_spec(sp_mtie, [(0, RP_EQ, 10)], b"zzz")
    got_mtie = []
    def on_mtie(_u, iks, imask, s0b, s0l, s0n, s1b, s1l, s1n, cnt):
        k = None if s0n else (ctypes.string_at(s0b, s0l) if s0l else b"")
        got_mtie.append((k, int(cnt)))
        return 0
    rg_both = (ctypes.c_uint32 * 2)(0, 1)
    assert api.res_sparse_selective_grouped_v2(
        ctypes.byref(sp_mtie), rg_both, 2, ResSelectiveGroupEmitFn(on_mtie), None
    ) == 0
    assert got_mtie == [(b"aaa", 6)], f"multi-RG ELSE 'zzz' tie-break failed: {got_mtie}"

    api.clear_all()
    assert api.resident_bytes() == 0
    print(
        "PASS: test_gpu_column_store_v2_operators "
        "(res_string_key_agg_v2 + res_selective_grouped_topn_v2 + res_sparse_selective_grouped_v2 + date_trunc +/-inf)"
    )


if __name__ == "__main__":
    lib = load_lib()
    test_fixed_reduce(lib)
    test_distinct_i64(lib)
    test_pair_heavy(lib)
    test_string_distinct(lib)
    test_string_key_agg(lib)
    test_string_contains(lib)
    test_small_grouped_agg(lib)
    test_fsst_gpu_pipeline(lib)
    test_gpu_column_store_operators(lib)
    test_gpu_column_store_v2_operators(lib)
    test_res_grouped_fixed_multi_agg(lib)
    test_tl_expr_aot_primfuncs(lib)
    print("ALL TILELANG TCR OPERATOR & RESIDENT COLUMN STORE TESTS PASSED!")
