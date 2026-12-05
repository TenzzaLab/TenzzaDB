# SPDX-License-Identifier: Apache-2.0
"""Coarse-grained, reusable fused TCR GPU operators authored in TileLang.

Every PrimFunc here compiles via TileLang to BOTH:
  - NVIDIA CUDA (`target="cuda"`) for RTX 4090 / A100 / H100
  - AMD ROCm HIP (`target={"kind": "hip", "mcpu": "gfx1100"}`) for RDNA3 / CDNA

These operators implement schema-agnostic, reusable relational-tensor fusion
primitives (no query IDs, no hardcoded table/column literals).
"""

import tilelang.language as T


def make_tcr_fused_filter_count_i16(block_threads: int = 256, grid_blocks: int = 256):
    """Fused INT16 predicate filter + validity + COUNT(*) with unrolled shared-mem reduction.

    pred_mode: 0 = != cmp_val, 1 = == cmp_val, 2 = > cmp_val, 3 = < cmp_val.
    """
    N = T.symbolic("N")
    stride = grid_blocks * block_threads

    @T.prim_func
    def tcr_fused_filter_count_i16(
        Values: T.Tensor((N,), "int16"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        PredMode: T.int32,
        CmpVal: T.int32,
        OutCount: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(grid_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            smem = T.alloc_shared((block_threads,), "int64")
            acc = T.alloc_local((1,), "int64")
            acc[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    ok = T.if_then_else(HasValid == 0, T.int32(1), T.cast(Valid[idx] != T.uint8(0), "int32"))
                    if ok != 0:
                        v = T.cast(Values[idx], "int32")
                        m = T.if_then_else(
                            PredMode == 0,
                            T.cast(v != CmpVal, "int64"),
                            T.if_then_else(
                                PredMode == 1,
                                T.cast(v == CmpVal, "int64"),
                                T.if_then_else(
                                    PredMode == 2,
                                    T.cast(v > CmpVal, "int64"),
                                    T.cast(v < CmpVal, "int64"),
                                ),
                            ),
                        )
                        acc[0] = acc[0] + m

            smem[tx] = acc[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    smem[tx] = smem[tx] + smem[tx + s]
                T.sync_threads()
            if tx == 0:
                T.atomic_add(OutCount[0], smem[0])

    return tcr_fused_filter_count_i16


def make_tcr_fused_reduce_1col_i16(block_threads: int = 256, grid_blocks: int = 256):
    """Fused INT16 single-column (SUM, COUNT) reduction with unrolled shared-mem tree reduce."""
    N = T.symbolic("N")
    stride = grid_blocks * block_threads

    @T.prim_func
    def tcr_fused_reduce_1col_i16(
        Values: T.Tensor((N,), "int16"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        Out: T.Tensor((2,), "int64"),
    ):
        with T.Kernel(grid_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_sum = T.alloc_shared((block_threads,), "int64")
            s_cnt = T.alloc_shared((block_threads,), "int64")
            l_sum = T.alloc_local((1,), "int64")
            l_cnt = T.alloc_local((1,), "int64")
            l_sum[0] = T.int64(0)
            l_cnt[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    ok = T.if_then_else(HasValid == 0, T.int32(1), T.cast(Valid[idx] != T.uint8(0), "int32"))
                    if ok != 0:
                        l_sum[0] = l_sum[0] + T.cast(Values[idx], "int64")
                        l_cnt[0] = l_cnt[0] + T.int64(1)

            s_sum[tx] = l_sum[0]
            s_cnt[tx] = l_cnt[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    s_sum[tx] = s_sum[tx] + s_sum[tx + s]
                    s_cnt[tx] = s_cnt[tx] + s_cnt[tx + s]
                T.sync_threads()
            if tx == 0:
                T.atomic_add(Out[0], s_sum[0])
                T.atomic_add(Out[1], s_cnt[0])

    return tcr_fused_reduce_1col_i16


def make_tcr_fused_reduce_2col_i16(block_threads: int = 256, grid_blocks: int = 256):
    """Fused 2-column INT16 multi-aggregate (sum0, cnt0, sum1, cnt1) in one pass."""
    N = T.symbolic("N")
    stride = grid_blocks * block_threads

    @T.prim_func
    def tcr_fused_reduce_2col_i16(
        Col0: T.Tensor((N,), "int16"),
        Col1: T.Tensor((N,), "int16"),
        ValidMask: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        Out: T.Tensor((4,), "int64"),
    ):
        with T.Kernel(grid_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s0 = T.alloc_shared((block_threads,), "int64")
            c0 = T.alloc_shared((block_threads,), "int64")
            s1 = T.alloc_shared((block_threads,), "int64")
            c1 = T.alloc_shared((block_threads,), "int64")
            ls0 = T.alloc_local((1,), "int64")
            lc0 = T.alloc_local((1,), "int64")
            ls1 = T.alloc_local((1,), "int64")
            lc1 = T.alloc_local((1,), "int64")
            ls0[0] = T.int64(0)
            lc0[0] = T.int64(0)
            ls1[0] = T.int64(0)
            lc1[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    if HasValid == 0:
                        ls0[0] = ls0[0] + T.cast(Col0[idx], "int64")
                        lc0[0] = lc0[0] + T.int64(1)
                        ls1[0] = ls1[0] + T.cast(Col1[idx], "int64")
                        lc1[0] = lc1[0] + T.int64(1)
                    else:
                        m = T.cast(ValidMask[idx], "int32")
                        if (m & 1) != 0:
                            ls0[0] = ls0[0] + T.cast(Col0[idx], "int64")
                            lc0[0] = lc0[0] + T.int64(1)
                        if (m & 2) != 0:
                            ls1[0] = ls1[0] + T.cast(Col1[idx], "int64")
                            lc1[0] = lc1[0] + T.int64(1)

            s0[tx] = ls0[0]
            c0[tx] = lc0[0]
            s1[tx] = ls1[0]
            c1[tx] = lc1[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    s0[tx] = s0[tx] + s0[tx + s]
                    c0[tx] = c0[tx] + c0[tx + s]
                    s1[tx] = s1[tx] + s1[tx + s]
                    c1[tx] = c1[tx] + c1[tx + s]
                T.sync_threads()
            if tx == 0:
                T.atomic_add(Out[0], s0[0])
                T.atomic_add(Out[1], c0[0])
                T.atomic_add(Out[2], s1[0])
                T.atomic_add(Out[3], c1[0])

    return tcr_fused_reduce_2col_i16


def make_tcr_fused_reduce_1col_i64_exact128(block_threads: int = 256, grid_blocks: int = 256):
    """Fused INT64 exact 128-bit split (sum_hi, sum_lo, count) reduction with zero overflow.

    Decomposes every signed int64 x = (hi << 32) + lo with lo in [0, 2^32 - 1]
    and hi = (x - lo) >> 32. Summing lo and hi in int64 across a packet of <= 2^20 rows
    cannot overflow, and the host folds into exact __int128.
    """
    N = T.symbolic("N")
    stride = grid_blocks * block_threads

    @T.prim_func
    def tcr_fused_reduce_1col_i64_exact128(
        Values: T.Tensor((N,), "int64"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        Out: T.Tensor((3,), "int64"),
    ):
        with T.Kernel(grid_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_hi = T.alloc_shared((block_threads,), "int64")
            s_lo = T.alloc_shared((block_threads,), "int64")
            s_cnt = T.alloc_shared((block_threads,), "int64")
            l_hi = T.alloc_local((1,), "int64")
            l_lo = T.alloc_local((1,), "int64")
            l_cnt = T.alloc_local((1,), "int64")
            l_hi[0] = T.int64(0)
            l_lo[0] = T.int64(0)
            l_cnt[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    ok = T.if_then_else(HasValid == 0, T.int32(1), T.cast(Valid[idx] != T.uint8(0), "int32"))
                    if ok != 0:
                        v = Values[idx]
                        lo = v & T.int64(0xFFFFFFFF)
                        hi = (v - lo) >> T.int64(32)
                        l_hi[0] = l_hi[0] + hi
                        l_lo[0] = l_lo[0] + lo
                        l_cnt[0] = l_cnt[0] + T.int64(1)

            s_hi[tx] = l_hi[0]
            s_lo[tx] = l_lo[0]
            s_cnt[tx] = l_cnt[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    s_hi[tx] = s_hi[tx] + s_hi[tx + s]
                    s_lo[tx] = s_lo[tx] + s_lo[tx + s]
                    s_cnt[tx] = s_cnt[tx] + s_cnt[tx + s]
                T.sync_threads()
            if tx == 0:
                T.atomic_add(Out[0], s_hi[0])
                T.atomic_add(Out[1], s_lo[0])
                T.atomic_add(Out[2], s_cnt[0])

    return tcr_fused_reduce_1col_i64_exact128


def make_tcr_fused_reduce_2col_i64_exact128(block_threads: int = 256, grid_blocks: int = 256):
    """Fused 2-column INT64 exact 128-bit split (sum0_hi, sum0_lo, cnt0, sum1_hi, sum1_lo, cnt1)."""
    N = T.symbolic("N")
    stride = grid_blocks * block_threads

    @T.prim_func
    def tcr_fused_reduce_2col_i64_exact128(
        Col0: T.Tensor((N,), "int64"),
        Col1: T.Tensor((N,), "int64"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        Out: T.Tensor((6,), "int64"),
    ):
        with T.Kernel(grid_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s0_hi = T.alloc_shared((block_threads,), "int64")
            s0_lo = T.alloc_shared((block_threads,), "int64")
            c0 = T.alloc_shared((block_threads,), "int64")
            s1_hi = T.alloc_shared((block_threads,), "int64")
            s1_lo = T.alloc_shared((block_threads,), "int64")
            c1 = T.alloc_shared((block_threads,), "int64")
            l0_hi = T.alloc_local((1,), "int64")
            l0_lo = T.alloc_local((1,), "int64")
            lc0 = T.alloc_local((1,), "int64")
            l1_hi = T.alloc_local((1,), "int64")
            l1_lo = T.alloc_local((1,), "int64")
            lc1 = T.alloc_local((1,), "int64")
            l0_hi[0] = T.int64(0)
            l0_lo[0] = T.int64(0)
            lc0[0] = T.int64(0)
            l1_hi[0] = T.int64(0)
            l1_lo[0] = T.int64(0)
            lc1[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    if HasValid == 0:
                        v0 = Col0[idx]
                        lo0 = v0 & T.int64(0xFFFFFFFF)
                        hi0 = (v0 - lo0) >> T.int64(32)
                        l0_hi[0] = l0_hi[0] + hi0
                        l0_lo[0] = l0_lo[0] + lo0
                        lc0[0] = lc0[0] + T.int64(1)
                        v1 = Col1[idx]
                        lo1 = v1 & T.int64(0xFFFFFFFF)
                        hi1 = (v1 - lo1) >> T.int64(32)
                        l1_hi[0] = l1_hi[0] + hi1
                        l1_lo[0] = l1_lo[0] + lo1
                        lc1[0] = lc1[0] + T.int64(1)
                    else:
                        m = T.cast(Valid[idx], "int32")
                        if (m & 1) != 0:
                            v0 = Col0[idx]
                            lo0 = v0 & T.int64(0xFFFFFFFF)
                            hi0 = (v0 - lo0) >> T.int64(32)
                            l0_hi[0] = l0_hi[0] + hi0
                            l0_lo[0] = l0_lo[0] + lo0
                            lc0[0] = lc0[0] + T.int64(1)
                        if (m & 2) != 0:
                            v1 = Col1[idx]
                            lo1 = v1 & T.int64(0xFFFFFFFF)
                            hi1 = (v1 - lo1) >> T.int64(32)
                            l1_hi[0] = l1_hi[0] + hi1
                            l1_lo[0] = l1_lo[0] + lo1
                            lc1[0] = lc1[0] + T.int64(1)

            s0_hi[tx] = l0_hi[0]
            s0_lo[tx] = l0_lo[0]
            c0[tx] = lc0[0]
            s1_hi[tx] = l1_hi[0]
            s1_lo[tx] = l1_lo[0]
            c1[tx] = lc1[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    s0_hi[tx] = s0_hi[tx] + s0_hi[tx + s]
                    s0_lo[tx] = s0_lo[tx] + s0_lo[tx + s]
                    c0[tx] = c0[tx] + c0[tx + s]
                    s1_hi[tx] = s1_hi[tx] + s1_hi[tx + s]
                    s1_lo[tx] = s1_lo[tx] + s1_lo[tx + s]
                    c1[tx] = c1[tx] + c1[tx + s]
                T.sync_threads()
            if tx == 0:
                T.atomic_add(Out[0], s0_hi[0])
                T.atomic_add(Out[1], s0_lo[0])
                T.atomic_add(Out[2], c0[0])
                T.atomic_add(Out[3], s1_hi[0])
                T.atomic_add(Out[4], s1_lo[0])
                T.atomic_add(Out[5], c1[0])

    return tcr_fused_reduce_2col_i64_exact128


def make_tcr_fused_minmax_i32(block_threads: int = 256, grid_blocks: int = 256):
    """Fused INT32/DATE single-column (MIN, MAX, COUNT) reduction."""
    N = T.symbolic("N")
    stride = grid_blocks * block_threads

    @T.prim_func
    def tcr_fused_minmax_i32(
        Values: T.Tensor((N,), "int32"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        OutMinMax: T.Tensor((2,), "int32"),
        OutCount: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(grid_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_min = T.alloc_shared((block_threads,), "int32")
            s_max = T.alloc_shared((block_threads,), "int32")
            s_cnt = T.alloc_shared((block_threads,), "int64")
            l_min = T.alloc_local((1,), "int32")
            l_max = T.alloc_local((1,), "int32")
            l_cnt = T.alloc_local((1,), "int64")
            l_min[0] = T.int32(2147483647)
            l_max[0] = T.int32(-2147483648)
            l_cnt[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    ok = T.if_then_else(HasValid == 0, T.int32(1), T.cast(Valid[idx] != T.uint8(0), "int32"))
                    if ok != 0:
                        v = Values[idx]
                        if v < l_min[0]:
                            l_min[0] = v
                        if v > l_max[0]:
                            l_max[0] = v
                        l_cnt[0] = l_cnt[0] + T.int64(1)

            s_min[tx] = l_min[0]
            s_max[tx] = l_max[0]
            s_cnt[tx] = l_cnt[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    if s_min[tx + s] < s_min[tx]:
                        s_min[tx] = s_min[tx + s]
                    if s_max[tx + s] > s_max[tx]:
                        s_max[tx] = s_max[tx + s]
                    s_cnt[tx] = s_cnt[tx] + s_cnt[tx + s]
                T.sync_threads()
            if tx == 0:
                if s_cnt[0] > T.int64(0):
                    T.atomic_min(OutMinMax[0], s_min[0])
                    T.atomic_max(OutMinMax[1], s_max[0])
                    T.atomic_add(OutCount[0], s_cnt[0])

    return tcr_fused_minmax_i32


def make_tcr_fused_distinct_insert_i64(block_threads: int = 256):
    """Fused INT64 open-addressing exact distinct hash-set insert (Q05 & general COUNT DISTINCT).

    Table stores nonzero uint64 keys (0 = empty). Zero values are tracked in OutCount[1].
    OutCount[0] accumulates unique nonzero keys; OutRetry[0] is set to 1 on probe overflow.
    """
    N = T.symbolic("N")
    Cap = T.symbolic("Cap")

    @T.prim_func
    def tcr_fused_distinct_insert_i64(
        Values: T.Tensor((N,), "int64"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        Table: T.Tensor((Cap,), "uint64"),
        CapMask: T.uint32,
        OutCount: T.Tensor((2,), "uint64"),
        OutRetry: T.Tensor((1,), "uint32"),
    ):
        with T.Kernel(T.ceildiv(N, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * block_threads + tx
            if idx < N:
                ok = T.if_then_else(HasValid == 0, T.int32(1), T.cast(Valid[idx] != T.uint8(0), "int32"))
                if ok != 0:
                    uv = T.cast(Values[idx], "uint64")
                    if uv == T.uint64(0):
                        T.call_extern("uint64", "AtomicCASAt", OutCount.access_ptr("rw"), T.uint32(1), T.uint64(0), T.uint64(1))
                    else:
                        base_loc = T.alloc_local((1,), "uint32")
                        val_loc = T.alloc_local((1,), "uint64")
                        done = T.alloc_local((1,), "int32")
                        val_loc[0] = uv
                        base_loc[0] = T.call_pure_extern("uint32", "MixU64To32", uv)
                        done[0] = T.int32(0)
                        for probe in T.serial(256):
                            if done[0] == 0:
                                slot = (base_loc[0] + T.cast(probe, "uint32")) & CapMask
                                cur = Table[slot]
                                if cur == val_loc[0]:
                                    done[0] = T.int32(1)
                                elif cur == T.uint64(0):
                                    old = T.call_extern("uint64", "AtomicCASAt", Table.access_ptr("rw"), slot, T.uint64(0), val_loc[0])
                                    if old == T.uint64(0):
                                        T.atomic_add(OutCount[0], T.uint64(1))
                                        done[0] = T.int32(1)
                                    elif old == val_loc[0]:
                                        done[0] = T.int32(1)
                        if done[0] == 0:
                            T.call_extern("uint32", "AtomicExchAt", OutRetry.access_ptr("rw"), T.uint32(0), T.uint32(1))

    return tcr_fused_distinct_insert_i64


def make_tcr_fused_bloom2_mark_pair(block_threads: int = 256):
    """Fused 2-hash 2-bit lock-free saturating frequency filter for (int64, int32) key pairs.

    Each 32-bit word stores 16 2-bit counters: bit 2*b = seen >= 1, bit 2*b+1 = seen >= 2.
    Zero false negatives: any key occurring >= 2 times is guaranteed to set bit1 in both tables.
    """
    N = T.symbolic("N")
    Words = T.symbolic("Words")

    @T.prim_func
    def tcr_fused_bloom2_mark_pair(
        K0: T.Tensor((N,), "int64"),
        K1: T.Tensor((N,), "int64"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        BloomA: T.Tensor((Words,), "uint32"),
        BloomB: T.Tensor((Words,), "uint32"),
        BucketMask: T.uint32,
    ):
        with T.Kernel(T.ceildiv(N, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * block_threads + tx
            if idx < N:
                kv = T.alloc_local((1,), "uint32")
                if HasValid == 0:
                    kv[0] = T.uint32(3)
                else:
                    kv[0] = T.cast(Valid[idx] & T.uint8(3), "uint32")
                b1 = T.alloc_local((1,), "uint32")
                b2 = T.alloc_local((1,), "uint32")
                b1[0] = T.call_pure_extern("uint32", "MixPairHash1", K0[idx], K1[idx], kv[0]) & BucketMask
                b2[0] = T.call_pure_extern("uint32", "MixPairHash2", K0[idx], K1[idx], kv[0]) & BucketMask

                w1 = b1[0] >> T.uint32(4)
                bit1 = T.uint32(1) << ((b1[0] & T.uint32(15)) << T.uint32(1))
                old1 = T.call_extern("uint32", "AtomicOrAt", BloomA.access_ptr("rw"), w1, bit1)
                if (old1 & bit1) != T.uint32(0):
                    T.call_extern("uint32", "AtomicOrAt", BloomA.access_ptr("rw"), w1, bit1 << T.uint32(1))

                w2 = b2[0] >> T.uint32(4)
                bit2 = T.uint32(1) << ((b2[0] & T.uint32(15)) << T.uint32(1))
                old2 = T.call_extern("uint32", "AtomicOrAt", BloomB.access_ptr("rw"), w2, bit2)
                if (old2 & bit2) != T.uint32(0):
                    T.call_extern("uint32", "AtomicOrAt", BloomB.access_ptr("rw"), w2, bit2 << T.uint32(1))

    return tcr_fused_bloom2_mark_pair


def make_tcr_fused_string_hash_batch(block_threads: int = 256):
    """Fused batch 64-bit string hashing for exact GPU string distinct / grouping."""
    N = T.symbolic("N")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_string_hash_batch(
        Bytes: T.Tensor((B,), "uint8"),
        Ends: T.Tensor((N + 1,), "uint32"),
        OutHash: T.Tensor((N,), "uint64"),
    ):
        with T.Kernel(T.ceildiv(N, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * block_threads + tx
            if idx < N:
                b0 = Ends[idx]
                b1 = Ends[idx + 1]
                OutHash[idx] = T.call_pure_extern("uint64", "HashBytes64", Bytes.access_ptr("r"), b0, b1)

    return tcr_fused_string_hash_batch


def make_tcr_fused_extract_host_and_len(block_threads: int = 256):
    """Fused URL host regex transform + length (byte or UTF-8) + host hash + 8B MIN prefix."""
    N = T.symbolic("N")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_extract_host_and_len(
        Bytes: T.Tensor((B,), "uint8"),
        Ends: T.Tensor((N + 1,), "uint32"),
        DoHostExtract: T.int32,
        ByteLength: T.int32,
        OutKeyBegin: T.Tensor((N,), "uint32"),
        OutKeyEnd: T.Tensor((N,), "uint32"),
        OutKeyHash: T.Tensor((N,), "uint64"),
        OutLen: T.Tensor((N,), "uint32"),
        OutMinPfx: T.Tensor((N,), "uint64"),
    ):
        with T.Kernel(T.ceildiv(N, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * block_threads + tx
            if idx < N:
                b0 = T.alloc_local((1,), "uint32")
                b1 = T.alloc_local((1,), "uint32")
                k0 = T.alloc_local((1,), "uint32")
                k1 = T.alloc_local((1,), "uint32")
                b0[0] = Ends[idx]
                b1[0] = Ends[idx + 1]
                if DoHostExtract != 0:
                    span = T.alloc_local((1,), "uint64")
                    span[0] = T.call_pure_extern("uint64", "ExtractHostSpan", Bytes.access_ptr("r"), b0[0], b1[0])
                    k0[0] = T.cast(span[0] >> T.uint64(32), "uint32")
                    k1[0] = T.cast(span[0] & T.uint64(0xFFFFFFFF), "uint32")
                else:
                    k0[0] = b0[0]
                    k1[0] = b1[0]
                OutKeyBegin[idx] = k0[0]
                OutKeyEnd[idx] = k1[0]
                OutKeyHash[idx] = T.call_pure_extern("uint64", "HashBytes64", Bytes.access_ptr("r"), k0[0], k1[0])
                if ByteLength != 0:
                    OutLen[idx] = b1[0] - b0[0]
                else:
                    OutLen[idx] = T.call_pure_extern("uint32", "CountUtf8Codepoints", Bytes.access_ptr("r"), b0[0], b1[0])
                OutMinPfx[idx] = T.call_pure_extern("uint64", "LoadBigEndianPrefix64", Bytes.access_ptr("r"), b0[0], b1[0])

    return tcr_fused_extract_host_and_len


def make_tcr_fused_contains_count(block_threads: int = 256):
    """Fused shared-memory Horspool substring filter + weighted COUNT(*) reduction (zero D2H mask)."""
    N = T.symbolic("N")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_contains_count(
        Bytes: T.Tensor((B,), "uint8"),
        Ends: T.Tensor((N + 1,), "uint32"),
        Weights: T.Tensor((N,), "uint32"),
        PatBytes: T.Tensor((64,), "uint8"),
        PatShift: T.Tensor((16,), "uint8"),
        PatLen: T.int32,
        Negate: T.int32,
        OutCount: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(T.ceildiv(N, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_pat = T.alloc_shared((64,), "uint8")
            s_shift = T.alloc_shared((16,), "uint8")
            smem = T.alloc_shared((block_threads,), "int64")

            if tx < 64:
                s_pat[tx] = PatBytes[tx]
            if tx < 16:
                s_shift[tx] = PatShift[tx]
            T.sync_threads()

            val = T.alloc_local((1,), "int64")
            val[0] = T.int64(0)
            idx = bx * block_threads + tx
            if idx < N:
                b0 = Ends[idx]
                b1 = Ends[idx + 1]
                hit = T.call_pure_extern(
                    "uint32",
                    "ContainsLiteralSpan",
                    Bytes.access_ptr("r"),
                    b0,
                    b1,
                    s_pat.access_ptr("r"),
                    s_shift.access_ptr("r"),
                    PatLen,
                )
                matched = T.if_then_else(Negate != 0, T.uint32(1) - hit, hit)
                if matched != T.uint32(0):
                    val[0] = T.cast(Weights[idx], "int64")

            smem[tx] = val[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    smem[tx] = smem[tx] + smem[tx + s]
                T.sync_threads()
            if tx == 0:
                if smem[0] != T.int64(0):
                    T.atomic_add(OutCount[0], smem[0])

    return tcr_fused_contains_count


def make_tcr_fused_contains_mask(block_threads: int = 256):
    """Fused shared-memory Horspool substring filter -> per-row mask + block match counter."""
    N = T.symbolic("N")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_contains_mask(
        Bytes: T.Tensor((B,), "uint8"),
        Ends: T.Tensor((N + 1,), "uint32"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        PatBytes: T.Tensor((64,), "uint8"),
        PatShift: T.Tensor((16,), "uint8"),
        PatLen: T.int32,
        Negate: T.int32,
        OutFlags: T.Tensor((N,), "uint8"),
        OutMatchCount: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(T.ceildiv(N, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_pat = T.alloc_shared((64,), "uint8")
            s_shift = T.alloc_shared((16,), "uint8")
            smem = T.alloc_shared((block_threads,), "int32")

            if tx < 64:
                s_pat[tx] = PatBytes[tx]
            if tx < 16:
                s_shift[tx] = PatShift[tx]
            T.sync_threads()

            local_m = T.alloc_local((1,), "int32")
            local_m[0] = T.int32(0)
            idx = bx * block_threads + tx
            if idx < N:
                ok = T.if_then_else(HasValid == 0, T.int32(1), T.cast(Valid[idx] != T.uint8(0), "int32"))
                if ok != 0:
                    b0 = Ends[idx]
                    b1 = Ends[idx + 1]
                    hit = T.call_pure_extern(
                        "uint32",
                        "ContainsLiteralSpan",
                        Bytes.access_ptr("r"),
                        b0,
                        b1,
                        s_pat.access_ptr("r"),
                        s_shift.access_ptr("r"),
                        PatLen,
                    )
                    matched = T.if_then_else(Negate != 0, T.uint32(1) - hit, hit)
                    OutFlags[idx] = T.cast(matched, "uint8")
                    local_m[0] = T.cast(matched, "int32")
                else:
                    OutFlags[idx] = T.uint8(0)

            smem[tx] = local_m[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    smem[tx] = smem[tx] + smem[tx + s]
                T.sync_threads()
            if tx == 0:
                if smem[0] != T.int32(0):
                    T.atomic_add(OutMatchCount[0], smem[0])

    return tcr_fused_contains_mask


def make_tcr_fused_fsst_contains_count(block_threads: int = 256):
    """Fused GPU FSST decompression (shared-mem symbol table) + Horspool LIKE '%lit%' + weighted COUNT(*)."""
    N = T.symbolic("N")
    CB = T.symbolic("CB")
    S = T.symbolic("S")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_fsst_contains_count(
        CBytes: T.Tensor((CB,), "uint8"),
        COffs: T.Tensor((N,), "uint32"),
        CLens: T.Tensor((N,), "uint32"),
        Weights: T.Tensor((N,), "uint32"),
        SymTable: T.Tensor((S, 256), "uint64"),
        SymLen: T.Tensor((S, 256), "uint8"),
        BlkSeg: T.Tensor((B,), "uint32"),
        BlkRowStart: T.Tensor((B,), "uint32"),
        BlkRowEnd: T.Tensor((B,), "uint32"),
        PatBytes: T.Tensor((64,), "uint8"),
        PatShift: T.Tensor((16,), "uint8"),
        PatLen: T.int32,
        Negate: T.int32,
        OutCount: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(B, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_sym = T.alloc_shared((256,), "uint64")
            s_slen = T.alloc_shared((256,), "uint8")
            s_pat = T.alloc_shared((64,), "uint8")
            s_shift = T.alloc_shared((16,), "uint8")
            smem = T.alloc_shared((block_threads,), "int64")

            seg = BlkSeg[bx]
            s_sym[tx] = SymTable[seg, tx]
            s_slen[tx] = SymLen[seg, tx]
            if tx < 64:
                s_pat[tx] = PatBytes[tx]
            if tx < 16:
                s_shift[tx] = PatShift[tx]
            T.sync_threads()

            val = T.alloc_local((1,), "int64")
            val[0] = T.int64(0)
            row = BlkRowStart[bx] + T.cast(tx, "uint32")
            if row < BlkRowEnd[bx]:
                hit = T.call_pure_extern(
                    "uint32",
                    "FsstContainsLiteral",
                    CBytes.access_ptr("r"),
                    COffs[row],
                    CLens[row],
                    s_sym.access_ptr("r"),
                    s_slen.access_ptr("r"),
                    s_pat.access_ptr("r"),
                    s_shift.access_ptr("r"),
                    PatLen,
                )
                matched = T.if_then_else(Negate != 0, T.uint32(1) - hit, hit)
                if matched != T.uint32(0):
                    val[0] = T.cast(Weights[row], "int64")

            smem[tx] = val[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    smem[tx] = smem[tx] + smem[tx + s]
                T.sync_threads()
            if tx == 0:
                if smem[0] != T.int64(0):
                    T.atomic_add(OutCount[0], smem[0])

    return tcr_fused_fsst_contains_count


def make_tcr_fused_fsst_strlen_batch(block_threads: int = 256):
    """Fused GPU FSST exact byte-length measurement using only 256B shared symbol-length table."""
    N = T.symbolic("N")
    CB = T.symbolic("CB")
    S = T.symbolic("S")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_fsst_strlen_batch(
        CBytes: T.Tensor((CB,), "uint8"),
        COffs: T.Tensor((N,), "uint32"),
        CLens: T.Tensor((N,), "uint32"),
        SymLen: T.Tensor((S, 256), "uint8"),
        BlkSeg: T.Tensor((B,), "uint32"),
        BlkRowStart: T.Tensor((B,), "uint32"),
        BlkRowEnd: T.Tensor((B,), "uint32"),
        OutLens: T.Tensor((N,), "uint32"),
    ):
        with T.Kernel(B, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_slen = T.alloc_shared((256,), "uint8")
            seg = BlkSeg[bx]
            s_slen[tx] = SymLen[seg, tx]
            T.sync_threads()

            row = BlkRowStart[bx] + T.cast(tx, "uint32")
            if row < BlkRowEnd[bx]:
                OutLens[row] = T.call_pure_extern(
                    "uint32",
                    "FsstMeasureLen",
                    CBytes.access_ptr("r"),
                    COffs[row],
                    CLens[row],
                    s_slen.access_ptr("r"),
                )

    return tcr_fused_fsst_strlen_batch


def make_tcr_fused_fsst_decode_batch(block_threads: int = 256):
    """Fused GPU FSST batch decompressor (shared-mem symbol table -> dense VRAM byte arena)."""
    N = T.symbolic("N")
    CB = T.symbolic("CB")
    OB = T.symbolic("OB")
    S = T.symbolic("S")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_fsst_decode_batch(
        CBytes: T.Tensor((CB,), "uint8"),
        COffs: T.Tensor((N,), "uint32"),
        CLens: T.Tensor((N,), "uint32"),
        SymTable: T.Tensor((S, 256), "uint64"),
        SymLen: T.Tensor((S, 256), "uint8"),
        BlkSeg: T.Tensor((B,), "uint32"),
        BlkRowStart: T.Tensor((B,), "uint32"),
        BlkRowEnd: T.Tensor((B,), "uint32"),
        OutEnds: T.Tensor((N + 1,), "uint32"),
        OutBytes: T.Tensor((OB,), "uint8"),
    ):
        with T.Kernel(B, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_sym = T.alloc_shared((256,), "uint64")
            s_slen = T.alloc_shared((256,), "uint8")
            seg = BlkSeg[bx]
            s_sym[tx] = SymTable[seg, tx]
            s_slen[tx] = SymLen[seg, tx]
            T.sync_threads()

            row = BlkRowStart[bx] + T.cast(tx, "uint32")
            if row < BlkRowEnd[bx]:
                dst_off = OutEnds[row]
                T.call_extern(
                    "uint32",
                    "FsstDecompressTo",
                    CBytes.access_ptr("r"),
                    COffs[row],
                    CLens[row],
                    s_sym.access_ptr("r"),
                    s_slen.access_ptr("r"),
                    OutBytes.access_ptr("rw"),
                    dst_off,
                )

    return tcr_fused_fsst_decode_batch


ALL_KERNELS = [
    ("tcr_fused_filter_count_i16", make_tcr_fused_filter_count_i16, 2048),
    ("tcr_fused_reduce_1col_i16", make_tcr_fused_reduce_1col_i16, 4096),
    ("tcr_fused_reduce_2col_i16", make_tcr_fused_reduce_2col_i16, 8192),
    ("tcr_fused_reduce_1col_i64_exact128", make_tcr_fused_reduce_1col_i64_exact128, 6144),
    ("tcr_fused_reduce_2col_i64_exact128", make_tcr_fused_reduce_2col_i64_exact128, 12288),
    ("tcr_fused_minmax_i32", make_tcr_fused_minmax_i32, 4096),
    ("tcr_fused_distinct_insert_i64", make_tcr_fused_distinct_insert_i64, 0),
    ("tcr_fused_bloom2_mark_pair", make_tcr_fused_bloom2_mark_pair, 0),
    ("tcr_fused_string_hash_batch", make_tcr_fused_string_hash_batch, 0),
    ("tcr_fused_extract_host_and_len", make_tcr_fused_extract_host_and_len, 0),
    ("tcr_fused_contains_count", make_tcr_fused_contains_count, 2128),
    ("tcr_fused_contains_mask", make_tcr_fused_contains_mask, 1104),
    ("tcr_fused_fsst_contains_count", make_tcr_fused_fsst_contains_count, 4608),
    ("tcr_fused_fsst_strlen_batch", make_tcr_fused_fsst_strlen_batch, 512),
    ("tcr_fused_fsst_decode_batch", make_tcr_fused_fsst_decode_batch, 2560),
]
