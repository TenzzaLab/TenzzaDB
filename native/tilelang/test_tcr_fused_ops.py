#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & stress tests for Wave 1 TileLang-backed fused TCR GPU operators."""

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

    # Case A: Heavy hitters + 99% unique singletons (Q33-like!)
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


def _ref_extract_host(s: bytes) -> bytes:
    import re
    return re.sub(rb"^https?://(?:www\.)?([^/]+)/.*$", rb"\1", s)


def test_string_key_agg(lib):
    api = lib.tqex_tl_string_key_agg_v1().contents
    # Test Q29-like host extraction + identical 8-byte prefix ("http://www.") MIN + edge cases + weights!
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
    ctx = api.create(1, 1000, 1 << 28, 1, 1, 1)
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

    got = []
    def on_emit(_uctx, kb, kl, cnt, lsum, mb, ml, mnull):
        k = ctypes.string_at(kb, kl) if kl else b""
        m = None if mnull else (ctypes.string_at(mb, ml) if ml else b"")
        got.append((k, int(cnt), int(lsum), m))
        return 0
    cb = StringKeyAggEmitFn(on_emit)
    assert api.finish(ctx, 5, 1, 25, cb, None) == 0
    api.destroy(ctx)

    # Oracle
    agg = {}
    for b, w in samples:
        k = _ref_extract_host(b)
        prev = agg.get(k)
        if prev is None:
            agg[k] = [w, w * len(b), b]
        else:
            prev[0] += w
            prev[1] += w * len(b)
            if b < prev[2]:
                prev[2] = b
    expected = [
        (k, v[0], v[1], v[2])
        for k, v in agg.items()
        if v[0] > 5
    ]
    expected.sort(key=lambda r: (-(r[2] / r[1]), r[0]))
    assert got == expected, f"string_key_agg mismatch:\n  got ={got}\n  want={expected}"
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
    print("PASS: test_small_grouped_agg (Q23-shape: NOT LIKE + 2x MIN + COUNT(DISTINCT i64) + NULLs)")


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

    # 3. Test FSST StringKeyAgg (host extract + AVG(len) + MIN + HAVING)
    kapi = lib.tqex_tl_string_key_agg_v1().contents
    ctx = kapi.create(1, len(all_strs), 1 << 28, 1, 1, 1)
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
        k = _ref_extract_host(s)
        g = oracle_k.get(k)
        if g is None:
            oracle_k[k] = [w, len(s) * w, s]
        else:
            g[0] += w
            g[1] += len(s) * w
            if s < g[2]:
                g[2] = s
    want_k = sorted([(k, v[0], v[1], v[2]) for k, v in oracle_k.items() if v[0] > 10],
                    key=lambda r: (-(r[2] / r[1]), r[0]))[:25]
    assert got_k == want_k, f"FSST StringKeyAgg mismatch:\ngot={got_k}\nwant={want_k}"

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
    print("ALL WAVE 1-5 TILELANG TCR OPERATOR TESTS PASSED!")
