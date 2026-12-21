"""Offline vector kernels. Launch 128 threads, one dense row or 128 ADC rows per block.

Dense outputs are raw moments; callers own finalization and skipped-row sentinels.
Broadcast selects row zero of B. Validity masks describe complete rows.
ADC inputs are compact row-major codes and a single list's residual LUT.
"""

import tilelang.language as T


@T.macro
def check_masks(row, Filter, ValidA, ValidB, HasFilter, HasValidA, HasValidB, active):
    active[0] = 1
    if HasFilter != 0:
        if ((Filter[row >> 6] >> T.cast(row & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
            active[0] = 0
    if HasValidA != 0:
        if ((ValidA[row >> 6] >> T.cast(row & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
            active[0] = 0
    if HasValidB != 0:
        if ((ValidB[row >> 6] >> T.cast(row & 63, "uint64")) & T.uint64(1)) == T.uint64(0):
            active[0] = 0


def make_tl_vec_l2_batch_f32():
    N, D, NW = T.symbolic("N"), T.symbolic("D"), T.symbolic("NW")

    @T.prim_func
    def tl_vec_l2_batch_f32(
        A: T.Tensor((N, D), "float32"), B: T.Tensor((N, D), "float32"),
        Filter: T.Tensor((NW,), "uint64"), Out: T.Tensor((N,), "float32"),
        ValidA: T.Tensor((NW,), "uint64"), ValidB: T.Tensor((NW,), "uint64"),
        Broadcast: T.int32, HasFilter: T.int32, HasValidA: T.int32, HasValidB: T.int32,
    ):
        with T.Kernel(N, threads=128) as row:
            lane = T.get_thread_binding(0)
            partial = T.alloc_shared((128,), "float32")
            total = T.alloc_local((1,), "float32")
            active = T.alloc_local((1,), "int32")
            check_masks(row, Filter, ValidA, ValidB, HasFilter, HasValidA, HasValidB, active)
            if active[0] != 0:
                other = T.if_then_else(Broadcast != 0, 0, row)
                total[0] = T.float32(0)
                for tile in T.serial(T.ceildiv(D, 128)):
                    col = tile * 128 + lane
                    if col < D:
                        delta = A[row, col] - B[other, col]
                        total[0] += delta * delta
                partial[lane] = total[0]
                T.sync_threads()
                for stage in T.unroll(7):
                    stride = 64 >> stage
                    if lane < stride:
                        partial[lane] += partial[lane + stride]
                    T.sync_threads()
                if lane == 0:
                    Out[row] = partial[0]

    return tl_vec_l2_batch_f32


def make_tl_vec_cosine_ip_batch_f32():
    N, D, NW = T.symbolic("N"), T.symbolic("D"), T.symbolic("NW")

    @T.prim_func
    def tl_vec_cosine_ip_batch_f32(
        A: T.Tensor((N, D), "float32"), B: T.Tensor((N, D), "float32"),
        Filter: T.Tensor((NW,), "uint64"), OutDot: T.Tensor((N,), "float32"),
        OutNormA: T.Tensor((N,), "float32"), OutNormB: T.Tensor((N,), "float32"),
        ValidA: T.Tensor((NW,), "uint64"), ValidB: T.Tensor((NW,), "uint64"),
        Broadcast: T.int32, HasFilter: T.int32, HasValidA: T.int32, HasValidB: T.int32,
    ):
        with T.Kernel(N, threads=128) as row:
            lane = T.get_thread_binding(0)
            partial = T.alloc_shared((3, 128), "float32")
            sums = T.alloc_local((3,), "float32")
            active = T.alloc_local((1,), "int32")
            check_masks(row, Filter, ValidA, ValidB, HasFilter, HasValidA, HasValidB, active)
            if active[0] != 0:
                other = T.if_then_else(Broadcast != 0, 0, row)
                for idx in T.unroll(3):
                    sums[idx] = T.float32(0)
                for tile in T.serial(T.ceildiv(D, 128)):
                    col = tile * 128 + lane
                    if col < D:
                        left = A[row, col]
                        right = B[other, col]
                        sums[0] += left * right
                        sums[1] += left * left
                        sums[2] += right * right
                for idx in T.unroll(3):
                    partial[idx, lane] = sums[idx]
                T.sync_threads()
                for stage in T.unroll(7):
                    stride = 64 >> stage
                    if lane < stride:
                        for idx in T.unroll(3):
                            partial[idx, lane] += partial[idx, lane + stride]
                    T.sync_threads()
                if lane == 0:
                    OutDot[row] = partial[0, 0]
                    OutNormA[row] = partial[1, 0]
                    OutNormB[row] = partial[2, 0]

    return tl_vec_cosine_ip_batch_f32


def make_tl_vec_pq_adc_scan_u8():
    N, M = T.symbolic("N"), T.symbolic("M")

    @T.prim_func
    def tl_vec_pq_adc_scan_u8(
        Codes: T.Tensor((N, M), "uint8"), Lut: T.Tensor((M, 256), "float32"),
        Out: T.Tensor((N,), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, 128), threads=128) as block:
            lane = T.get_thread_binding(0)
            row = block * 128 + lane
            table = T.alloc_shared((16, 256), "float32")
            score = T.alloc_local((1,), "float32")
            score[0] = T.float32(0)
            for tile in T.serial(T.ceildiv(M, 16)):
                count = T.min(16, M - tile * 16)
                for part in T.serial(count * 2):
                    table[part // 2, part % 2 * 128 + lane] = Lut[tile * 16 + part // 2, part % 2 * 128 + lane]
                T.sync_threads()
                if row < N:
                    for sub in T.serial(count):
                        code = T.cast(Codes[row, tile * 16 + sub], "int32")
                        score[0] += table[sub, code]
                T.sync_threads()
            if row < N:
                Out[row] = score[0]

    return tl_vec_pq_adc_scan_u8


ALL_KERNELS = [
    ("tl_vec_l2_batch_f32", make_tl_vec_l2_batch_f32, 512),
    ("tl_vec_cosine_ip_batch_f32", make_tl_vec_cosine_ip_batch_f32, 1536),
    ("tl_vec_pq_adc_scan_u8", make_tl_vec_pq_adc_scan_u8, 16384),
]
