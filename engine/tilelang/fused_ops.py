# SPDX-License-Identifier: Apache-2.0
"""Coarse-grained, reusable fused GPU operators authored in TileLang.

Every PrimFunc here compiles via TileLang to BOTH:
  - NVIDIA CUDA (`target="cuda"`)
  - AMD ROCm HIP (`target={"kind": "hip", "mcpu": "gfx1100"}`)

These operators implement schema-agnostic, reusable relational-tensor fusion
primitives (no query IDs, no hardcoded table/column literals).
"""

import tilelang.language as T


def make_tl_string_hash_batch(block_threads: int = 256):
    """Fused batch 64-bit string hashing for exact GPU string distinct / grouping."""
    N = T.symbolic("N")
    B = T.symbolic("B")

    @T.prim_func
    def tl_string_hash_batch(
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

    return tl_string_hash_batch


def make_tl_res_dense_count_i8(block_threads: int = 256, num_blocks: int = 512):
    """Shared-memory 256-bin histogram for resident int8_t GROUP BY with optional != CmpVal filter."""
    N = T.symbolic("N")

    @T.prim_func
    def tl_res_dense_count_i8(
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

    return tl_res_dense_count_i8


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
    ("tl_string_hash_batch", make_tl_string_hash_batch, 0),
    ("tl_res_dense_count_i8", make_tl_res_dense_count_i8, 1024),
    ("tl_expr_cond_affine_f64", make_tl_expr_cond_affine_f64, 4096),
    ("tl_expr_date_trunc_min_i64", make_tl_expr_date_trunc_min_i64, 0),
    ("tl_expr_decimal_revenue_i64", make_tl_expr_decimal_revenue_i64, 6144),
]
