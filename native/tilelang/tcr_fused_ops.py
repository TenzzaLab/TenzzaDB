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
    """Fused INT64 open-addressing exact distinct hash-set insert (general COUNT DISTINCT).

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
    """Fused parameterized delimited capture + length (byte or UTF-8) + key hash + 8B MIN prefix."""
    N = T.symbolic("N")
    B = T.symbolic("B")

    @T.prim_func
    def tcr_fused_extract_host_and_len(
        Bytes: T.Tensor((B,), "uint8"),
        Ends: T.Tensor((N + 1,), "uint32"),
        CapSpec: T.Tensor((152,), "uint8"),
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
                    span[0] = T.call_pure_extern(
                        "uint64",
                        "ExtractDelimitedCaptureSpanRaw",
                        Bytes.access_ptr("r"),
                        b0[0],
                        b1[0],
                        CapSpec.access_ptr("r"),
                    )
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


def make_tcr_res_filter_count_i8(block_threads: int = 256, num_blocks: int = 512):
    """Resident int8_t filtered COUNT(*) with grid-stride loop (512 blocks, wave32/wave64 safe)."""
    N = T.symbolic("N")

    @T.prim_func
    def tcr_res_filter_count_i8(
        Values: T.Tensor((N,), "int8"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        PredMode: T.int32,  # 0:!=, 1:==, 2:>, 3:<
        CmpVal: T.int32,
        OutCount: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            smem = T.alloc_shared((block_threads,), "int64")
            acc = T.alloc_local((1,), "int64")
            acc[0] = T.int64(0)
            stride = num_blocks * block_threads
            iters = (N + stride - 1) // stride
            for k in T.serial(iters):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    ok = T.if_then_else(HasValid == 0, 1, T.cast(Valid[idx] != T.uint8(0), "int32"))
                    if ok != 0:
                        v = T.cast(Values[idx], "int32")
                        hit = T.if_then_else(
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
                        acc[0] = acc[0] + hit
            smem[tx] = acc[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    smem[tx] = smem[tx] + smem[tx + s]
                T.sync_threads()
            if tx == 0:
                if smem[0] != T.int64(0):
                    T.atomic_add(OutCount[0], smem[0])

    return tcr_res_filter_count_i8


def make_tcr_res_reduce_1col_i8(block_threads: int = 256, num_blocks: int = 512):
    """Resident int8_t ungrouped SUM + COUNT."""
    N = T.symbolic("N")

    @T.prim_func
    def tcr_res_reduce_1col_i8(
        Values: T.Tensor((N,), "int8"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        Out: T.Tensor((2,), "int64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_sum = T.alloc_shared((block_threads,), "int64")
            s_cnt = T.alloc_shared((block_threads,), "int64")
            ls = T.alloc_local((1,), "int64")
            lc = T.alloc_local((1,), "int64")
            ls[0] = T.int64(0)
            lc[0] = T.int64(0)
            stride = num_blocks * block_threads
            iters = (N + stride - 1) // stride
            if HasValid == 0:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        ls[0] = ls[0] + T.cast(Values[idx], "int64")
                        lc[0] = lc[0] + T.int64(1)
            else:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        if Valid[idx] != T.uint8(0):
                            ls[0] = ls[0] + T.cast(Values[idx], "int64")
                            lc[0] = lc[0] + T.int64(1)
            s_sum[tx] = ls[0]
            s_cnt[tx] = lc[0]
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

    return tcr_res_reduce_1col_i8


def make_tcr_res_reduce_2col_i8_i16(block_threads: int = 256, num_blocks: int = 512):
    """Fused resident (int8_t, int16_t) 2-column SUM + COUNT in a single VRAM pass."""
    N = T.symbolic("N")

    @T.prim_func
    def tcr_res_reduce_2col_i8_i16(
        Col0: T.Tensor((N,), "int8"),
        Col1: T.Tensor((N,), "int16"),
        Valid0: T.Tensor((N,), "uint8"),
        Valid1: T.Tensor((N,), "uint8"),
        HasValid0: T.int32,
        HasValid1: T.int32,
        Out: T.Tensor((4,), "int64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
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
            stride = num_blocks * block_threads
            iters = (N + stride - 1) // stride
            if HasValid0 == 0 and HasValid1 == 0:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        ls0[0] = ls0[0] + T.cast(Col0[idx], "int64")
                        lc0[0] = lc0[0] + T.int64(1)
                        ls1[0] = ls1[0] + T.cast(Col1[idx], "int64")
                        lc1[0] = lc1[0] + T.int64(1)
            else:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        ok0 = T.if_then_else(HasValid0 == 0, 1, T.cast(Valid0[idx] != T.uint8(0), "int32"))
                        ok1 = T.if_then_else(HasValid1 == 0, 1, T.cast(Valid1[idx] != T.uint8(0), "int32"))
                        if ok0 != 0:
                            ls0[0] = ls0[0] + T.cast(Col0[idx], "int64")
                            lc0[0] = lc0[0] + T.int64(1)
                        if ok1 != 0:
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

    return tcr_res_reduce_2col_i8_i16


def make_tcr_res_reduce_1col_i32(block_threads: int = 256, num_blocks: int = 512):
    """Resident int32_t ungrouped SUM + COUNT (exact int64 accumulation)."""
    N = T.symbolic("N")

    @T.prim_func
    def tcr_res_reduce_1col_i32(
        Values: T.Tensor((N,), "int32"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        Out: T.Tensor((2,), "int64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_sum = T.alloc_shared((block_threads,), "int64")
            s_cnt = T.alloc_shared((block_threads,), "int64")
            ls = T.alloc_local((1,), "int64")
            lc = T.alloc_local((1,), "int64")
            ls[0] = T.int64(0)
            lc[0] = T.int64(0)
            stride = num_blocks * block_threads
            iters = (N + stride - 1) // stride
            if HasValid == 0:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        ls[0] = ls[0] + T.cast(Values[idx], "int64")
                        lc[0] = lc[0] + T.int64(1)
            else:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        if Valid[idx] != T.uint8(0):
                            ls[0] = ls[0] + T.cast(Values[idx], "int64")
                            lc[0] = lc[0] + T.int64(1)
            s_sum[tx] = ls[0]
            s_cnt[tx] = lc[0]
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

    return tcr_res_reduce_1col_i32


def make_tcr_res_dense_count_i8(block_threads: int = 256, num_blocks: int = 512):
    """Shared-memory 256-bin histogram for resident int8_t GROUP BY with optional != CmpVal filter."""
    N = T.symbolic("N")

    @T.prim_func
    def tcr_res_dense_count_i8(
        Values: T.Tensor((N,), "int8"),
        Valid: T.Tensor((N,), "uint8"),
        HasValid: T.int32,
        FilterNe: T.int32,
        CmpVal: T.int32,
        OutHist: T.Tensor((256,), "uint64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            sh = T.alloc_shared((256,), "uint32")
            sh[tx] = T.uint32(0)
            T.sync_threads()

            stride = num_blocks * block_threads
            iters = (N + stride - 1) // stride
            for k in T.serial(iters):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    ok = T.if_then_else(HasValid == 0, 1, T.cast(Valid[idx] != T.uint8(0), "int32"))
                    if ok != 0:
                        v = T.cast(Values[idx], "int32")
                        keep = T.if_then_else(FilterNe == 0, 1, T.cast(v != CmpVal, "int32"))
                        if keep != 0:
                            bin_idx = v + 128
                            T.atomic_add(sh[bin_idx], T.uint32(1))
            T.sync_threads()
            c = sh[tx]
            if c != T.uint32(0):
                T.atomic_add(OutHist[tx], T.cast(c, "uint64"))

    return tcr_res_dense_count_i8


def make_tcr_res_dense_len_avg_i32(block_threads: int = 256, num_blocks: int = 1024):
    """Fused resident GROUP BY bounded-span int32_t -> SUM(u16_len), COUNT(*) [WHERE u16_len > 0].

    Uses contiguous-per-block coalesced traversal with a per-thread register run-length combiner
    so clustered or skewed keys eliminate ~100x global HBM atomic contention (wave32/wave64 safe).
    """
    N = T.symbolic("N")
    S = T.symbolic("S")

    @T.prim_func
    def tcr_res_dense_len_avg_i32(
        Keys: T.Tensor((N,), "int32"),
        Lens: T.Tensor((N,), "uint16"),
        MinKey: T.int32,
        FilterNonEmpty: T.int32,
        OutLenSum: T.Tensor((S,), "uint64"),
        OutCount: T.Tensor((S,), "uint64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            chunk = ((N + num_blocks - 1) // num_blocks + block_threads - 1) // block_threads * block_threads
            b_start = bx * chunk
            b_end = T.min(N, b_start + chunk)
            iters = (b_end - b_start + block_threads - 1) // block_threads

            cur_slot = T.alloc_local((1,), "uint32")
            cur_cnt = T.alloc_local((1,), "uint64")
            cur_lsum = T.alloc_local((1,), "uint64")
            cur_slot[0] = T.uint32(0xFFFFFFFF)
            cur_cnt[0] = T.uint64(0)
            cur_lsum[0] = T.uint64(0)

            for k in T.serial(iters):
                idx = b_start + k * block_threads + tx
                if idx < b_end:
                    l16 = Lens[idx]
                    # 0xFFFF sentinel marks NULL; 0 marks empty string
                    if l16 != T.uint16(65535):
                        keep = T.if_then_else(
                            FilterNonEmpty == 0, 1, T.cast(l16 != T.uint16(0), "int32")
                        )
                        if keep != 0:
                            slot = T.cast(Keys[idx] - MinKey, "uint32")
                            if slot == cur_slot[0]:
                                cur_cnt[0] = cur_cnt[0] + T.uint64(1)
                                cur_lsum[0] = cur_lsum[0] + T.cast(l16, "uint64")
                            else:
                                if cur_cnt[0] != T.uint64(0):
                                    T.atomic_add(OutCount[cur_slot[0]], cur_cnt[0])
                                    T.atomic_add(OutLenSum[cur_slot[0]], cur_lsum[0])
                                cur_slot[0] = slot
                                cur_cnt[0] = T.uint64(1)
                                cur_lsum[0] = T.cast(l16, "uint64")
            if cur_cnt[0] != T.uint64(0):
                T.atomic_add(OutCount[cur_slot[0]], cur_cnt[0])
                T.atomic_add(OutLenSum[cur_slot[0]], cur_lsum[0])

    return tcr_res_dense_len_avg_i32


def make_tcr_res_dict_count_u32(block_threads: int = 256, num_blocks: int = 1024):
    """Resident GPU dictionary code frequency counter with per-thread run-length combining.

    Scans uint32 Codes[N] (0=empty, 0xFFFFFFFF=NULL, 1..U=unique non-empty code) and
    accumulates exact frequencies into OutCount[1..U] for dictionary-encoded string grouping.
    """
    N = T.symbolic("N")
    U1 = T.symbolic("U1")

    @T.prim_func
    def tcr_res_dict_count_u32(
        Codes: T.Tensor((N,), "uint32"),
        OutCount: T.Tensor((U1,), "uint32"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            chunk = ((N + num_blocks - 1) // num_blocks + block_threads - 1) // block_threads * block_threads
            b_start = bx * chunk
            b_end = T.min(N, b_start + chunk)
            iters = (b_end - b_start + block_threads - 1) // block_threads

            cur_code = T.alloc_local((1,), "uint32")
            cur_cnt = T.alloc_local((1,), "uint32")
            cur_code[0] = T.uint32(0)
            cur_cnt[0] = T.uint32(0)

            for k in T.serial(iters):
                idx = b_start + k * block_threads + tx
                if idx < b_end:
                    c = Codes[idx]
                    if c != T.uint32(0) and c != T.uint32(0xFFFFFFFF):
                        if c == cur_code[0]:
                            cur_cnt[0] = cur_cnt[0] + T.uint32(1)
                        else:
                            if cur_cnt[0] != T.uint32(0):
                                T.atomic_add(OutCount[cur_code[0]], cur_cnt[0])
                            cur_code[0] = c
                            cur_cnt[0] = T.uint32(1)
            if cur_cnt[0] != T.uint32(0):
                T.atomic_add(OutCount[cur_code[0]], cur_cnt[0])

    return tcr_res_dict_count_u32


def make_tcr_res_dict_contains_bits(block_threads: int = 256):
    """Full 256-entry Boyer-Moore-Horspool LIKE '%lit%' over U unique flat dictionary strings.

    Packs 256 match bits per block into 8 shared-mem uint32 words -> 8 coalesced global stores
    with ZERO global atomics (100% wave32/wave64 safe).
    """
    B = T.symbolic("B")
    U1 = T.symbolic("U1")
    NW = T.symbolic("NW")

    @T.prim_func
    def tcr_res_dict_contains_bits(
        DictBytes: T.Tensor((B,), "uint8"),
        DictOff: T.Tensor((U1,), "uint32"),
        DictLen: T.Tensor((U1,), "uint32"),
        PatBytes: T.Tensor((64,), "uint8"),
        Shift256: T.Tensor((256,), "uint8"),
        PatLen: T.int32,
        NumUnique: T.int32,
        OutBits: T.Tensor((NW,), "uint32"),
    ):
        with T.Kernel(T.ceildiv(U1, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_pat = T.alloc_shared((64,), "uint8")
            s_shift = T.alloc_shared((256,), "uint8")
            s_words = T.alloc_shared((8,), "uint32")
            s_shift[tx] = Shift256[tx]
            if tx < 64:
                s_pat[tx] = PatBytes[tx]
            if tx < 8:
                s_words[tx] = T.uint32(0)
            T.sync_threads()

            u = bx * block_threads + tx
            if u >= 1 and u <= NumUnique:
                hit = T.call_pure_extern(
                    "uint32",
                    "DictContains256",
                    DictBytes.access_ptr("r"),
                    DictOff[u],
                    DictLen[u],
                    s_pat.access_ptr("r"),
                    s_shift.access_ptr("r"),
                    PatLen,
                )
                if hit != T.uint32(0):
                    T.call_extern(
                        "uint32",
                        "AtomicOrAt",
                        s_words.access_ptr("rw"),
                        T.cast(tx >> 5, "uint32"),
                        T.uint32(1) << T.cast(tx & 31, "uint32"),
                    )
            T.sync_threads()
            if tx < 8:
                widx = bx * 8 + tx
                if widx < NW:
                    OutBits[widx] = s_words[tx]

    return tcr_res_dict_contains_bits


def make_tcr_res_dict_bitmask_count(block_threads: int = 256, num_blocks: int = 512):
    """Count rows in Codes[N] whose dictionary code matches an L2-resident 1-bit predicate bitmap."""
    N = T.symbolic("N")
    NW = T.symbolic("NW")

    @T.prim_func
    def tcr_res_dict_bitmask_count(
        Codes: T.Tensor((N,), "uint32"),
        MatchBits: T.Tensor((NW,), "uint32"),
        Negate: T.int32,
        OutCount: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            smem = T.alloc_shared((block_threads,), "int64")
            acc = T.alloc_local((1,), "int64")
            acc[0] = T.int64(0)
            stride = num_blocks * block_threads
            iters = (N + stride - 1) // stride
            if Negate == 0:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        c = Codes[idx]
                        if c != T.uint32(0) and c != T.uint32(0xFFFFFFFF):
                            bit = (MatchBits[c >> T.uint32(5)] >> (c & T.uint32(31))) & T.uint32(1)
                            acc[0] = acc[0] + T.cast(bit, "int64")
            else:
                for k in T.serial(iters):
                    idx = k * stride + bx * block_threads + tx
                    if idx < N:
                        c = Codes[idx]
                        if c != T.uint32(0xFFFFFFFF):
                            if c == T.uint32(0):
                                acc[0] = acc[0] + T.int64(1)
                            else:
                                bit = (MatchBits[c >> T.uint32(5)] >> (c & T.uint32(31))) & T.uint32(1)
                                acc[0] = acc[0] + T.cast(T.uint32(1) - bit, "int64")
            smem[tx] = acc[0]
            T.sync_threads()
            for stage in T.unroll(8):
                s = block_threads >> (stage + 1)
                if tx < s:
                    smem[tx] = smem[tx] + smem[tx + s]
                T.sync_threads()
            if tx == 0:
                if smem[0] != T.int64(0):
                    T.atomic_add(OutCount[0], smem[0])

    return tcr_res_dict_bitmask_count


def make_tcr_res_fsst_contains_mask(block_threads: int = 256):
    """Fused GPU FSST decompression (shared-mem symbol table) + Horspool LIKE '%lit%' -> compact row_ids."""
    N = T.symbolic("N")
    CB = T.symbolic("CB")
    S = T.symbolic("S")
    B = T.symbolic("B")
    MO = T.symbolic("MO")

    @T.prim_func
    def tcr_res_fsst_contains_mask(
        CBytes: T.Tensor((CB,), "uint8"),
        COffs: T.Tensor((N,), "uint32"),
        CLens: T.Tensor((N,), "uint32"),
        RowIds: T.Tensor((N,), "uint32"),
        SymTable: T.Tensor((S, 256), "uint64"),
        SymLen: T.Tensor((S, 256), "uint8"),
        BlkSeg: T.Tensor((B,), "uint32"),
        BlkRowStart: T.Tensor((B,), "uint32"),
        BlkRowEnd: T.Tensor((B,), "uint32"),
        PatBytes: T.Tensor((64,), "uint8"),
        PatShift: T.Tensor((16,), "uint8"),
        PatLen: T.int32,
        Negate: T.int32,
        MaxOut: T.uint32,
        OutRowIds: T.Tensor((MO,), "uint32"),
        OutCount: T.Tensor((1,), "uint32"),
    ):
        with T.Kernel(B, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_sym = T.alloc_shared((256,), "uint64")
            s_slen = T.alloc_shared((256,), "uint8")
            s_pat = T.alloc_shared((64,), "uint8")
            s_shift = T.alloc_shared((16,), "uint8")

            seg = BlkSeg[bx]
            s_sym[tx] = SymTable[seg, tx]
            s_slen[tx] = SymLen[seg, tx]
            if tx < 64:
                s_pat[tx] = PatBytes[tx]
            if tx < 16:
                s_shift[tx] = PatShift[tx]
            T.sync_threads()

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
                    pos = T.call_extern(
                        "uint32", "AtomicAddAt32", OutCount.access_ptr("rw"), T.uint32(0), T.uint32(1)
                    )
                    if pos < MaxOut:
                        OutRowIds[pos] = RowIds[row]

    return tcr_res_fsst_contains_mask


def make_tl_expr_cond_affine_f64(block_threads: int = 256, num_blocks: int = 256):
    """Fused conditional-affine CASE WHEN cond THEN a*x + b ELSE 0 END eval + SUM."""
    N = T.symbolic("N")
    NW = T.symbolic("NW")
    stride = num_blocks * block_threads

    @T.prim_func
    def tl_expr_cond_affine_f64(
        Cond: T.Tensor((N,), "uint8"),
        CondValid: T.Tensor((NW,), "uint64"),
        HasCondValid: T.int32,
        X: T.Tensor((N,), "float64"),
        XValid: T.Tensor((NW,), "uint64"),
        HasXValid: T.int32,
        CoeffA: T.float64,
        CoeffB: T.float64,
        WriteOut: T.int32,
        OutVals: T.Tensor((N,), "float64"),
        OutSum: T.Tensor((1,), "float64"),
        OutCount: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_sum = T.alloc_shared((block_threads,), "float64")
            s_cnt = T.alloc_shared((block_threads,), "int64")
            l_sum = T.alloc_local((1,), "float64")
            l_cnt = T.alloc_local((1,), "int64")
            l_sum[0] = T.float64(0.0)
            l_cnt[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    c_ok = T.alloc_local((1,), "int32")
                    c_ok[0] = T.int32(1)
                    if HasCondValid != 0:
                        cw = CondValid[idx >> 6]
                        if ((cw >> T.cast(idx & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
                            c_ok[0] = T.int32(0)
                    if c_ok[0] != 0 and Cond[idx] != T.uint8(0):
                        x_ok = T.alloc_local((1,), "int32")
                        x_ok[0] = T.int32(1)
                        if HasXValid != 0:
                            xw = XValid[idx >> 6]
                            if ((xw >> T.cast(idx & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
                                x_ok[0] = T.int32(0)
                        if x_ok[0] != 0:
                            v = CoeffA * X[idx] + CoeffB
                            l_sum[0] = l_sum[0] + v
                            l_cnt[0] = l_cnt[0] + T.int64(1)
                            if WriteOut != 0:
                                OutVals[idx] = v
                        else:
                            if WriteOut != 0:
                                OutVals[idx] = T.float64(0.0)
                    else:
                        l_cnt[0] = l_cnt[0] + T.int64(1)
                        if WriteOut != 0:
                            OutVals[idx] = T.float64(0.0)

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
                if s_cnt[0] > T.int64(0):
                    T.atomic_add(OutSum[0], s_sum[0])
                    T.atomic_add(OutCount[0], s_cnt[0])

    return tl_expr_cond_affine_f64


def make_tl_expr_date_trunc_min_i64(block_threads: int = 256):
    """Fused temporal DATE_TRUNC('minute', timestamp_micros) matching DuckDB 1.3.0."""
    N = T.symbolic("N")
    NW = T.symbolic("NW")

    @T.prim_func
    def tl_expr_date_trunc_min_i64(
        Timestamps: T.Tensor((N,), "int64"),
        ValidBits: T.Tensor((NW,), "uint64"),
        HasValid: T.int32,
        OutTrunc: T.Tensor((N,), "int64"),
    ):
        with T.Kernel(T.ceildiv(N, block_threads), threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * block_threads + tx
            if idx < N:
                ok = T.alloc_local((1,), "int32")
                ok[0] = T.int32(1)
                if HasValid != 0:
                    w = ValidBits[idx >> 6]
                    if ((w >> T.cast(idx & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
                        ok[0] = T.int32(0)
                if ok[0] != 0:
                    ts = Timestamps[idx]
                    # Preserve DuckDB +/-infinity (+/-9223372036854775807) and guard INT64_MIN
                    # defensively before truncmod so signed int64 never overflows.
                    if ts == T.int64(9223372036854775807) or ts <= T.int64(-9223372036854775807):
                        OutTrunc[idx] = ts
                    else:
                        rem = T.alloc_local((1,), "int64")
                        rem[0] = T.truncmod(ts, T.int64(60000000))
                        if rem[0] < T.int64(0):
                            rem[0] = rem[0] + T.int64(60000000)
                        OutTrunc[idx] = ts - rem[0]
                else:
                    OutTrunc[idx] = T.int64(0)

    return tl_expr_date_trunc_min_i64


def make_tl_expr_decimal_revenue_i64(block_threads: int = 256, num_blocks: int = 256):
    """Fused checked-overflow DECIMAL revenue SUM(price * (scale - discount)) in exact 128-bit split."""
    N = T.symbolic("N")
    NW = T.symbolic("NW")
    stride = num_blocks * block_threads

    @T.prim_func
    def tl_expr_decimal_revenue_i64(
        Price: T.Tensor((N,), "int64"),
        PriceValid: T.Tensor((NW,), "uint64"),
        HasPriceValid: T.int32,
        Discount: T.Tensor((N,), "int64"),
        DiscValid: T.Tensor((NW,), "uint64"),
        HasDiscValid: T.int32,
        Scale: T.int64,
        WriteOut: T.int32,
        OutProd: T.Tensor((N,), "int64"),
        OutSum: T.Tensor((3,), "int64"),
        OutOverflow: T.Tensor((1,), "uint32"),
    ):
        with T.Kernel(num_blocks, threads=block_threads) as bx:
            tx = T.get_thread_binding(0)
            s_hi = T.alloc_shared((block_threads,), "int64")
            s_lo = T.alloc_shared((block_threads,), "int64")
            s_cnt = T.alloc_shared((block_threads,), "int64")
            l_hi = T.alloc_local((1,), "int64")
            l_lo = T.alloc_local((1,), "int64")
            l_cnt = T.alloc_local((1,), "int64")
            ok = T.alloc_local((1,), "int32")
            u_scale = T.alloc_local((1,), "uint64")
            u_d = T.alloc_local((1,), "uint64")
            u_diff = T.alloc_local((1,), "uint64")
            fac = T.alloc_local((1,), "int64")
            neg = T.alloc_local((1,), "int32")
            ua = T.alloc_local((1,), "uint64")
            ub = T.alloc_local((1,), "uint64")
            lim = T.alloc_local((1,), "uint64")
            prod = T.alloc_local((1,), "int64")
            ovf = T.alloc_local((1,), "int32")
            l_hi[0] = T.int64(0)
            l_lo[0] = T.int64(0)
            l_cnt[0] = T.int64(0)

            trips = T.ceildiv(N, stride)
            for k in T.serial(trips):
                idx = k * stride + bx * block_threads + tx
                if idx < N:
                    ok[0] = T.int32(1)
                    if HasPriceValid != 0:
                        pw = PriceValid[idx >> 6]
                        if ((pw >> T.cast(idx & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
                            ok[0] = T.int32(0)
                    if ok[0] != 0 and HasDiscValid != 0:
                        dw = DiscValid[idx >> 6]
                        if ((dw >> T.cast(idx & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
                            ok[0] = T.int32(0)
                    if ok[0] != 0:
                        p = Price[idx]
                        d = Discount[idx]
                        u_scale[0] = T.cast(Scale, "uint64")
                        u_d[0] = T.cast(d, "uint64")
                        u_diff[0] = u_scale[0] - u_d[0]
                        ovf[0] = T.cast(
                            (((u_scale[0] ^ u_d[0]) & (u_scale[0] ^ u_diff[0])) >> T.uint64(63)) != T.uint64(0),
                            "int32",
                        )
                        if ovf[0] != 0:
                            T.call_extern(
                                "uint32",
                                "AtomicExchAt",
                                OutOverflow.access_ptr("rw"),
                                T.uint32(0),
                                T.uint32(1),
                            )
                            if WriteOut != 0:
                                OutProd[idx] = T.int64(0)
                        else:
                            fac[0] = T.cast(u_diff[0], "int64")
                            if p == T.int64(0) or fac[0] == T.int64(0):
                                l_cnt[0] = l_cnt[0] + T.int64(1)
                                if WriteOut != 0:
                                    OutProd[idx] = T.int64(0)
                            else:
                                neg[0] = T.cast((p < T.int64(0)) != (fac[0] < T.int64(0)), "int32")
                                if p < T.int64(0):
                                    ua[0] = T.uint64(0) - T.cast(p, "uint64")
                                else:
                                    ua[0] = T.cast(p, "uint64")
                                if fac[0] < T.int64(0):
                                    ub[0] = T.uint64(0) - T.cast(fac[0], "uint64")
                                else:
                                    ub[0] = T.cast(fac[0], "uint64")
                                lim[0] = T.uint64(0x7FFFFFFFFFFFFFFF)
                                if neg[0] != 0:
                                    lim[0] = lim[0] + T.uint64(1)
                                ovf[0] = T.cast(ua[0] > T.truncdiv(lim[0], ub[0]), "int32")
                                if ovf[0] != 0:
                                    T.call_extern(
                                        "uint32",
                                        "AtomicExchAt",
                                        OutOverflow.access_ptr("rw"),
                                        T.uint32(0),
                                        T.uint32(1),
                                    )
                                    if WriteOut != 0:
                                        OutProd[idx] = T.int64(0)
                                else:
                                    uprod = ua[0] * ub[0]
                                    if neg[0] != 0:
                                        prod[0] = T.cast(T.uint64(0) - uprod, "int64")
                                    else:
                                        prod[0] = T.cast(uprod, "int64")
                                    if WriteOut != 0:
                                        OutProd[idx] = prod[0]
                                    lo = prod[0] & T.int64(0xFFFFFFFF)
                                    hi = (prod[0] - lo) >> T.int64(32)
                                    l_hi[0] = l_hi[0] + hi
                                    l_lo[0] = l_lo[0] + lo
                                    l_cnt[0] = l_cnt[0] + T.int64(1)
                    else:
                        if WriteOut != 0:
                            OutProd[idx] = T.int64(0)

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
                if s_cnt[0] > T.int64(0):
                    T.atomic_add(OutSum[0], s_hi[0])
                    T.atomic_add(OutSum[1], s_lo[0])
                    T.atomic_add(OutSum[2], s_cnt[0])

    return tl_expr_decimal_revenue_i64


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
    ("tcr_res_filter_count_i8", make_tcr_res_filter_count_i8, 2048),
    ("tcr_res_reduce_1col_i8", make_tcr_res_reduce_1col_i8, 4096),
    ("tcr_res_reduce_2col_i8_i16", make_tcr_res_reduce_2col_i8_i16, 8192),
    ("tcr_res_reduce_1col_i32", make_tcr_res_reduce_1col_i32, 4096),
    ("tcr_res_dense_count_i8", make_tcr_res_dense_count_i8, 1024),
    ("tcr_res_dense_len_avg_i32", make_tcr_res_dense_len_avg_i32, 0),
    ("tcr_res_dict_count_u32", make_tcr_res_dict_count_u32, 0),
    ("tcr_res_dict_contains_bits", make_tcr_res_dict_contains_bits, 352),
    ("tcr_res_dict_bitmask_count", make_tcr_res_dict_bitmask_count, 2048),
    ("tcr_res_fsst_contains_mask", make_tcr_res_fsst_contains_mask, 2432),
    ("tl_expr_cond_affine_f64", make_tl_expr_cond_affine_f64, 4096),
    ("tl_expr_date_trunc_min_i64", make_tl_expr_date_trunc_min_i64, 0),
    ("tl_expr_decimal_revenue_i64", make_tl_expr_decimal_revenue_i64, 6144),
]
