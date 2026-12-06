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


def _ref_extract_host(s: bytes) -> bytes:
    import re
    return re.sub(rb"^https?://(?:www\.)?([^/]+)/.*$", rb"\1", s)


def test_string_key_agg(lib):
    api = lib.tqex_tl_string_key_agg_v1().contents
    # Test URL host extraction + identical 8-byte prefix ("http://www.") MIN + edge cases + weights!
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
    assert api.res_string_key_agg(th, N, 4, 1, 0, 1, 1, 10, 1, 10, StringKeyAggEmitFn(on_ska), None) == 0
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
    print("ALL TILELANG TCR OPERATOR & RESIDENT COLUMN STORE TESTS PASSED!")
