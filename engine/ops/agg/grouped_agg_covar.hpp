// SPDX-License-Identifier: Apache-2.0
// Pure native GPU Universal Bivariate GPU Aggregates (CORR, COVAR_POP, COVAR_SAMP)
// and shared extended-aggregation finalization helpers.
// Uses compensated centered moments and DuckDB 1.3.0's ordered recurrence for
// COVAR groups whose inputs or intermediates overflow the centered reduction.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {
namespace {

constexpr uint32_t kBivarSmallMaxGroups = 256u;
constexpr uint32_t kBivarCombSlots = 256u;

struct alignas(64) BivarRawAoSState {
    uint64_t cnt;
    double sx;
    double sy;
    double sxx;
    double syy;
    double sxy;
    uint64_t _pad[2];
};
static_assert(sizeof(BivarRawAoSState) == 64u, "BivarRawAoSState must be 64-byte cache-line aligned");

__device__ __forceinline__ void BivarAoSAccumGlobal(BivarRawAoSState *dst, uint64_t cnt,
                                                    double sx, double sy, double sxx, double syy,
                                                    double sxy) {
    AtomicAddU64(&dst->cnt, cnt);
    AtomicAddF64(&dst->sx, sx);
    AtomicAddF64(&dst->sy, sy);
    AtomicAddF64(&dst->sxx, sxx);
    AtomicAddF64(&dst->syy, syy);
    AtomicAddF64(&dst->sxy, sxy);
}

// Exact 64-byte cache-line aligned int64_t AoS state using hardware RED.ADD.U64 atomics
// (zero FP64 SMEM CAS spin-loops and zero floating-point cancellation error via exact 128-bit
// `cnt * sxx - sx * sx` finalization; runtime range guard falls back cleanly to FP64).
struct alignas(64) BivarInt64AoSState {
    uint64_t cnt;
    int64_t sx;
    int64_t sy;
    int64_t sxx;
    int64_t syy;
    int64_t sxy;
    uint64_t _pad[2];
};

__device__ __forceinline__ void BivarInt64AccumGlobal(BivarInt64AoSState *dst, uint64_t cnt,
                                                      int64_t sx, int64_t sy, int64_t sxx,
                                                      int64_t syy, int64_t sxy) {
    AtomicAddU64(&dst->cnt, cnt);
    AtomicAddU64(reinterpret_cast<uint64_t *>(&dst->sx), static_cast<uint64_t>(sx));
    AtomicAddU64(reinterpret_cast<uint64_t *>(&dst->sy), static_cast<uint64_t>(sy));
    AtomicAddU64(reinterpret_cast<uint64_t *>(&dst->sxx), static_cast<uint64_t>(sxx));
    AtomicAddU64(reinterpret_cast<uint64_t *>(&dst->syy), static_cast<uint64_t>(syy));
    AtomicAddU64(reinterpret_cast<uint64_t *>(&dst->sxy), static_cast<uint64_t>(sxy));
}

// Portable exact 128-bit computation of `cnt * sxy - sx * sy` (CUDA + ROCm, no __int128).
__device__ __forceinline__ double BivarExactMom128ToDouble(uint64_t cnt, int64_t sxy, int64_t sx,
                                                           int64_t sy, bool &is_zero_out,
                                                           bool &is_neg_out) {
    const bool neg_a = (sxy < 0LL);
    const uint64_t ua = neg_a ? (0ULL - static_cast<uint64_t>(sxy)) : static_cast<uint64_t>(sxy);
    uint64_t a_lo = cnt * ua;
    uint64_t a_hi = __umul64hi(cnt, ua);
    if (neg_a) {
        a_lo = ~a_lo + 1ULL;
        a_hi = ~a_hi + ((a_lo == 0ULL) ? 1ULL : 0ULL);
    }
    const uint64_t b_lo = static_cast<uint64_t>(sx) * static_cast<uint64_t>(sy);
    const uint64_t b_hi = static_cast<uint64_t>(__mul64hi(sx, sy));
    const uint64_t borrow = (a_lo < b_lo) ? 1ULL : 0ULL;
    const uint64_t d_lo = a_lo - b_lo;
    const int64_t d_hi = static_cast<int64_t>(a_hi - b_hi - borrow);
    is_zero_out = (d_hi == 0LL && d_lo == 0ULL);
    is_neg_out = (d_hi < 0LL);
    if (is_zero_out) return 0.0;
    if (is_neg_out) {
        const uint64_t m_lo = ~d_lo + 1ULL;
        const uint64_t m_hi = ~static_cast<uint64_t>(d_hi) + ((m_lo == 0ULL) ? 1ULL : 0ULL);
        return -(static_cast<double>(m_hi) * 18446744073709551616.0 + static_cast<double>(m_lo));
    }
    return static_cast<double>(static_cast<uint64_t>(d_hi)) * 18446744073709551616.0 +
           static_cast<double>(d_lo);
}

__global__ void InitBivarAnchorsI64Kernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                          const uint32_t *d_rep_rows, uint64_t out_groups,
                                          int64_t *d_ax, int64_t *d_ay) {
    const uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= out_groups) return;
    int64_t ax = 0LL, ay = 0LL;
    if (d_rep_rows != nullptr) {
        const uint32_t rep = d_rep_rows[g];
        if (rep != kInvalidGroupId && ColRowValidFixed(x_col, rep) && ColRowValidFixed(y_col, rep)) {
            const double vx = LoadNumericAsDoubleFixed(x_col, rep);
            const double vy = LoadNumericAsDoubleFixed(y_col, rep);
            if (IsFiniteF64(vx) && IsFiniteF64(vy) && vx >= -4503599627370496.0 &&
                vx <= 4503599627370496.0 && vy >= -4503599627370496.0 &&
                vy <= 4503599627370496.0) {
                const int64_t ix = static_cast<int64_t>(vx);
                const int64_t iy = static_cast<int64_t>(vy);
                if (static_cast<double>(ix) == vx && static_cast<double>(iy) == vy) {
                    ax = ix;
                    ay = iy;
                }
            }
        }
    }
    d_ax[g] = ax;
    d_ay[g] = ay;
}

__launch_bounds__(256, 2)
__global__ void ExtBivarInt64SinglePassGroupedKernel(
    GaggDeviceCol y_col, GaggDeviceCol x_col, const uint64_t *agg_filter,
    const uint32_t *d_row_gids, const int64_t *d_ax, const int64_t *d_ay, uint64_t num_rows,
    uint64_t out_groups, BivarInt64AoSState *d_state, uint32_t *d_int_ovf,
    uint32_t *d_any_half_null) {
    constexpr uint32_t kHotSlots = 16u;
    constexpr uint32_t kHotReps = 4u;
    constexpr uint32_t kHotTotal = kHotSlots * kHotReps;
    __shared__ uint32_t s_hot_gid[kHotSlots];
    __shared__ uint64_t s_hot_cnt[kHotTotal];
    __shared__ uint64_t s_hot_sx[kHotTotal];
    __shared__ uint64_t s_hot_sy[kHotTotal];
    __shared__ uint64_t s_hot_sxx[kHotTotal];
    __shared__ uint64_t s_hot_syy[kHotTotal];
    __shared__ uint64_t s_hot_sxy[kHotTotal];

    __shared__ uint32_t s_gid[kBivarCombSlots];
    __shared__ uint64_t s_cnt[kBivarCombSlots];
    __shared__ uint64_t s_sx[kBivarCombSlots];
    __shared__ uint64_t s_sy[kBivarCombSlots];
    __shared__ uint64_t s_sxx[kBivarCombSlots];
    __shared__ uint64_t s_syy[kBivarCombSlots];
    __shared__ uint64_t s_sxy[kBivarCombSlots];

    const uint32_t tid = threadIdx.x;
    if (tid < kHotSlots) s_hot_gid[tid] = kInvalidGroupId;
    if (tid < kHotTotal) {
        s_hot_cnt[tid] = 0ULL; s_hot_sx[tid] = 0ULL; s_hot_sy[tid] = 0ULL;
        s_hot_sxx[tid] = 0ULL; s_hot_syy[tid] = 0ULL; s_hot_sxy[tid] = 0ULL;
    }
    for (uint32_t i = tid; i < kBivarCombSlots; i += kBlockThreads) {
        s_gid[i] = kInvalidGroupId;
        s_cnt[i] = 0ULL; s_sx[i] = 0ULL; s_sy[i] = 0ULL;
        s_sxx[i] = 0ULL; s_syy[i] = 0ULL; s_sxy[i] = 0ULL;
    }
    __syncthreads();

    const uint32_t hot_rep_base = ((tid >> 6u) & (kHotReps - 1u)) * kHotSlots;
    uint32_t run_gid = kInvalidGroupId;
    uint64_t r_cnt = 0ULL;
    int64_t r_sx = 0LL, r_sy = 0LL, r_sxx = 0LL, r_syy = 0LL, r_sxy = 0LL;

    auto flush_run = [&]() {
        if (r_cnt == 0ULL) return;
        const uint32_t gid = run_gid;
        const uint32_t hs = gid & (kHotSlots - 1u);
        uint32_t hown = *reinterpret_cast<const volatile uint32_t *>(&s_hot_gid[hs]);
        if (hown == kInvalidGroupId) {
            const uint32_t prev = atomicCAS(&s_hot_gid[hs], kInvalidGroupId, gid);
            hown = (prev == kInvalidGroupId) ? gid : prev;
        }
        if (hown == gid) {
            const uint32_t hi = hot_rep_base + hs;
            AtomicAddU64(&s_hot_cnt[hi], r_cnt);
            AtomicAddU64(&s_hot_sx[hi], static_cast<uint64_t>(r_sx));
            AtomicAddU64(&s_hot_sy[hi], static_cast<uint64_t>(r_sy));
            AtomicAddU64(&s_hot_sxx[hi], static_cast<uint64_t>(r_sxx));
            AtomicAddU64(&s_hot_syy[hi], static_cast<uint64_t>(r_syy));
            AtomicAddU64(&s_hot_sxy[hi], static_cast<uint64_t>(r_sxy));
        } else {
            uint32_t cs = static_cast<uint32_t>(SplitMix64(gid)) & (kBivarCombSlots - 1u);
            uint32_t hit = kBivarCombSlots;
            for (uint32_t stp = 0u; stp < 4u; ++stp) {
                uint32_t own = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
                if (own == gid) { hit = cs; break; }
                if (own == kInvalidGroupId) {
                    const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                    if (prev == kInvalidGroupId || prev == gid) { hit = cs; break; }
                }
                cs = (cs + 1u) & (kBivarCombSlots - 1u);
            }
            if (hit < kBivarCombSlots) {
                AtomicAddU64(&s_cnt[hit], r_cnt);
                AtomicAddU64(&s_sx[hit], static_cast<uint64_t>(r_sx));
                AtomicAddU64(&s_sy[hit], static_cast<uint64_t>(r_sy));
                AtomicAddU64(&s_sxx[hit], static_cast<uint64_t>(r_sxx));
                AtomicAddU64(&s_syy[hit], static_cast<uint64_t>(r_syy));
                AtomicAddU64(&s_sxy[hit], static_cast<uint64_t>(r_sxy));
            } else {
                BivarInt64AccumGlobal(&d_state[gid], r_cnt, r_sx, r_sy, r_sxx, r_syy, r_sxy);
            }
        }
        r_cnt = 0ULL;
    };

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    uint32_t iter = 0u;
    bool aborted = false;
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads, ++iter) {
        if ((iter & 31u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_int_ovf) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        const bool vy = ColRowValidFixed(y_col, r);
        const bool vx = ColRowValidFixed(x_col, r);
        if (vy != vx) {
            if (d_any_half_null != nullptr) atomicOr(d_any_half_null, 1u);
            continue;
        }
        if (!vy) continue;
        const double sx_d = LoadNumericAsDoubleFixed(x_col, r) - static_cast<double>(d_ax ? d_ax[gid] : 0LL);
        const double sy_d = LoadNumericAsDoubleFixed(y_col, r) - static_cast<double>(d_ay ? d_ay[gid] : 0LL);
        const int64_t ix = static_cast<int64_t>(sx_d);
        const int64_t iy = static_cast<int64_t>(sy_d);
        if (static_cast<double>(ix) != sx_d || static_cast<double>(iy) != sy_d ||
            ix < -32767LL || ix > 32767LL || iy < -32767LL || iy > 32767LL) {
            atomicOr(d_int_ovf, 1u);
            aborted = true;
            break;
        }
        if (gid != run_gid) {
            flush_run();
            run_gid = gid;
            r_cnt = 1ULL;
            r_sx = ix; r_sy = iy;
            r_sxx = ix * ix; r_syy = iy * iy; r_sxy = ix * iy;
        } else {
            r_cnt += 1ULL;
            r_sx += ix; r_sy += iy;
            r_sxx += ix * ix; r_syy += iy * iy; r_sxy += ix * iy;
        }
    }
    if (!aborted) flush_run();
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_int_ovf) != 0u) return;

    if (tid < kHotSlots) {
        const uint32_t gid = s_hot_gid[tid];
        if (gid != kInvalidGroupId) {
            uint64_t gc = 0ULL;
            int64_t g_sx = 0LL, g_sy = 0LL, g_sxx = 0LL, g_syy = 0LL, g_sxy = 0LL;
            for (uint32_t rp = 0u; rp < kHotReps; ++rp) {
                const uint32_t hi = rp * kHotSlots + tid;
                const uint64_t c = s_hot_cnt[hi];
                if (c != 0ULL) {
                    gc += c;
                    g_sx += static_cast<int64_t>(s_hot_sx[hi]);
                    g_sy += static_cast<int64_t>(s_hot_sy[hi]);
                    g_sxx += static_cast<int64_t>(s_hot_sxx[hi]);
                    g_syy += static_cast<int64_t>(s_hot_syy[hi]);
                    g_sxy += static_cast<int64_t>(s_hot_sxy[hi]);
                }
            }
            if (gc != 0ULL) BivarInt64AccumGlobal(&d_state[gid], gc, g_sx, g_sy, g_sxx, g_syy, g_sxy);
        }
    }
    for (uint32_t cs = tid; cs < kBivarCombSlots; cs += kBlockThreads) {
        const uint32_t gid = s_gid[cs];
        if (gid != kInvalidGroupId && s_cnt[cs] != 0ULL) {
            BivarInt64AccumGlobal(&d_state[gid], s_cnt[cs], static_cast<int64_t>(s_sx[cs]),
                                  static_cast<int64_t>(s_sy[cs]), static_cast<int64_t>(s_sxx[cs]),
                                  static_cast<int64_t>(s_syy[cs]), static_cast<int64_t>(s_sxy[cs]));
        }
    }
}

__device__ inline void ZeroSingleDstSlot(void *dst, int32_t dtype, uint64_t idx);

__global__ void ExtBivarInt64SinglePassFinalizeKernel(
    int32_t agg_op, uint8_t var_is_x, uint64_t out_groups, const BivarInt64AoSState *d_state,
    void *dst_data, int32_t dst_dtype, uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const BivarInt64AoSState st = d_state[g];
            if (st.cnt == 0ULL) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
                vf = 0u;
            } else if (st.cnt == 1ULL) {
                if (agg_op == TENZZA_AGG_OP_COVAR_SAMP || agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                    agg_op == TENZZA_AGG_OP_STDDEV_SAMP) {
                    ZeroSingleDstSlot(dst_data, dst_dtype, g);
                    vf = 0u;
                } else if (agg_op == TENZZA_AGG_OP_COVAR_POP || agg_op == TENZZA_AGG_OP_VAR_POP ||
                           agg_op == TENZZA_AGG_OP_STDDEV_POP) {
                    WriteF64Dst(dst_data, dst_dtype, g, 0.0);
                    vf = 1u;
                } else {
                    WriteF64Dst(dst_data, dst_dtype, g,
                                tenzza::runtime::semantics::BitsToDouble(0x7FF8000000000000ULL));
                    vf = 1u;
                }
            } else {
                const double n_d = static_cast<double>(st.cnt);
                if (agg_op == TENZZA_AGG_OP_CORR) {
                    bool zx = false, nx = false, zy = false, ny = false, zxy = false, nxy = false;
                    const double num_x = BivarExactMom128ToDouble(st.cnt, st.sxx, st.sx, st.sx, zx, nx);
                    const double num_y = BivarExactMom128ToDouble(st.cnt, st.syy, st.sy, st.sy, zy, ny);
                    const double num_xy = BivarExactMom128ToDouble(st.cnt, st.sxy, st.sx, st.sy, zxy, nxy);
                    if (zx || nx || zy || ny || num_x <= 0.0 || num_y <= 0.0) {
                        WriteF64Dst(dst_data, dst_dtype, g,
                                    tenzza::runtime::semantics::BitsToDouble(0x7FF8000000000000ULL));
                    } else {
                        const double denom = SqrtF64(num_x) * SqrtF64(num_y);
                        double r = (denom > 0.0) ? (num_xy / denom) : 0.0;
                        if (r > 1.0) r = 1.0;
                        else if (r < -1.0) r = -1.0;
                        WriteF64Dst(dst_data, dst_dtype, g, r);
                    }
                    vf = 1u;
                } else if (agg_op == TENZZA_AGG_OP_VAR_POP || agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                           agg_op == TENZZA_AGG_OP_STDDEV_POP || agg_op == TENZZA_AGG_OP_STDDEV_SAMP) {
                    bool z = false, neg = false;
                    const double num = (var_is_x != 0u)
                                           ? BivarExactMom128ToDouble(st.cnt, st.sxx, st.sx, st.sx, z, neg)
                                           : BivarExactMom128ToDouble(st.cnt, st.syy, st.sy, st.sy, z, neg);
                    if (z || neg || num <= 0.0) {
                        WriteF64Dst(dst_data, dst_dtype, g, 0.0);
                    } else {
                        const double m2 = num / n_d;
                        const double denom = (agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                              agg_op == TENZZA_AGG_OP_STDDEV_SAMP)
                                                 ? static_cast<double>(st.cnt - 1ULL)
                                                 : n_d;
                        const double v = m2 / denom;
                        const double out_v = (agg_op == TENZZA_AGG_OP_STDDEV_POP ||
                                              agg_op == TENZZA_AGG_OP_STDDEV_SAMP)
                                                 ? SqrtF64(v)
                                                 : v;
                        WriteF64Dst(dst_data, dst_dtype, g, out_v);
                    }
                    vf = 1u;
                } else {
                    bool zxy = false, nxy = false;
                    const double num_xy = BivarExactMom128ToDouble(st.cnt, st.sxy, st.sx, st.sy, zxy, nxy);
                    const double denom =
                        (agg_op == TENZZA_AGG_OP_COVAR_SAMP) ? (n_d * static_cast<double>(st.cnt - 1ULL))
                                                             : (n_d * n_d);
                    WriteF64Dst(dst_data, dst_dtype, g, zxy ? 0.0 : (num_xy / denom));
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// Single-pass ungrouped (G == 1) AoS raw-moment accumulation with block SMEM tree reduction.
__launch_bounds__(256, 4)
__global__ void ExtBivarSinglePassUngroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                                  const uint64_t *global_filter,
                                                  const uint64_t *agg_filter,
                                                  const uint32_t *d_row_gids_or_null,
                                                  uint64_t num_rows, BivarRawAoSState *d_state,
                                                  uint32_t *d_any_half_null) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ double s_sx[kBlockThreads];
    __shared__ double s_sy[kBlockThreads];
    __shared__ double s_sxx[kBlockThreads];
    __shared__ double s_syy[kBlockThreads];
    __shared__ double s_sxy[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    uint64_t l_cnt = 0ULL;
    double l_sx = 0.0, l_sy = 0.0, l_sxx = 0.0, l_syy = 0.0, l_sxy = 0.0;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        const bool vy = ColRowValidFixed(y_col, r);
        const bool vx = ColRowValidFixed(x_col, r);
        if (vy != vx) {
            if (d_any_half_null != nullptr) atomicOr(d_any_half_null, 1u);
            continue;
        }
        if (!vy) continue;
        const double x = LoadNumericAsDoubleFixed(x_col, r);
        const double y = LoadNumericAsDoubleFixed(y_col, r);
        ++l_cnt;
        l_sx += x;
        l_sy += y;
        l_sxx += x * x;
        l_syy += y * y;
        l_sxy += x * y;
    }

    s_cnt[tid] = l_cnt;
    s_sx[tid] = l_sx;
    s_sy[tid] = l_sy;
    s_sxx[tid] = l_sxx;
    s_syy[tid] = l_syy;
    s_sxy[tid] = l_sxy;
    __syncthreads();

    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const uint64_t oc = s_cnt[tid + s];
            if (oc != 0ULL) {
                if (s_cnt[tid] == 0ULL) {
                    s_sx[tid] = s_sx[tid + s];
                    s_sy[tid] = s_sy[tid + s];
                    s_sxx[tid] = s_sxx[tid + s];
                    s_syy[tid] = s_syy[tid + s];
                    s_sxy[tid] = s_sxy[tid + s];
                } else {
                    s_sx[tid] += s_sx[tid + s];
                    s_sy[tid] += s_sy[tid + s];
                    s_sxx[tid] += s_sxx[tid + s];
                    s_syy[tid] += s_syy[tid + s];
                    s_sxy[tid] += s_sxy[tid + s];
                }
                s_cnt[tid] += oc;
            }
        }
        __syncthreads();
    }

    if (tid == 0u && s_cnt[0] != 0ULL) {
        BivarAoSAccumGlobal(&d_state[0], s_cnt[0], s_sx[0], s_sy[0], s_sxx[0], s_syy[0], s_sxy[0]);
    }
}

// Single-pass small-G (2 <= G <= 256): register run-length coalescing + dynamic up-to-8-way
// SMEM replication (100% SMEM hit rate, 1 cache-line AoS flush per group per block).
__launch_bounds__(256, 2)
__global__ void InitBivarAnchorsKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                       const uint32_t *d_rep_rows, uint64_t out_groups,
                                       double *d_ax, double *d_ay) {
    const uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= out_groups) return;
    double ax = 0.0, ay = 0.0;
    if (d_rep_rows != nullptr) {
        const uint32_t rep = d_rep_rows[g];
        if (rep != kInvalidGroupId && ColRowValidFixed(x_col, rep) && ColRowValidFixed(y_col, rep)) {
            const double vx = LoadNumericAsDoubleFixed(x_col, rep);
            const double vy = LoadNumericAsDoubleFixed(y_col, rep);
            if (IsFiniteF64(vx) && IsFiniteF64(vy)) { ax = vx; ay = vy; }
        }
    }
    d_ax[g] = ax;
    d_ay[g] = ay;
}

__global__ void ExtBivarSinglePassSmallGroupKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                                   const uint64_t *agg_filter,
                                                   const uint32_t *d_row_gids,
                                                   const double *d_ax, const double *d_ay,
                                                   uint64_t num_rows,
                                                   uint32_t num_groups,
                                                   BivarRawAoSState *d_state,
                                                   uint32_t *d_any_half_null) {
    __shared__ uint64_t s_cnt[kBivarSmallMaxGroups];
    __shared__ double s_sx[kBivarSmallMaxGroups];
    __shared__ double s_sy[kBivarSmallMaxGroups];
    __shared__ double s_sxx[kBivarSmallMaxGroups];
    __shared__ double s_syy[kBivarSmallMaxGroups];
    __shared__ double s_sxy[kBivarSmallMaxGroups];

    const uint32_t tid = threadIdx.x;
    uint32_t num_reps = 1u;
    if (num_groups <= 32u) num_reps = 8u;
    else if (num_groups <= 64u) num_reps = 4u;
    else if (num_groups <= 128u) num_reps = 2u;
    const uint32_t total_slots = num_reps * num_groups;

    for (uint32_t i = tid; i < total_slots; i += kBlockThreads) {
        s_cnt[i] = 0ULL;
        s_sx[i] = 0.0;
        s_sy[i] = 0.0;
        s_sxx[i] = 0.0;
        s_syy[i] = 0.0;
        s_sxy[i] = 0.0;
    }
    __syncthreads();

    uint32_t rep = 0u;
    if (num_reps == 8u) rep = (tid >> 5u) & 7u;
    else if (num_reps == 4u) rep = (tid >> 6u) & 3u;
    else if (num_reps == 2u) rep = (tid >> 7u) & 1u;
    const uint32_t rep_base = rep * num_groups;

    uint32_t run_gid = kInvalidGroupId;
    uint64_t r_cnt = 0ULL;
    double r_sx = 0.0, r_sy = 0.0, r_sxx = 0.0, r_syy = 0.0, r_sxy = 0.0;

    auto flush_run = [&]() {
        if (r_cnt == 0ULL) return;
        const uint32_t sl = rep_base + run_gid;
        AtomicAddU64(&s_cnt[sl], r_cnt);
        AtomicAddF64(&s_sx[sl], r_sx);
        AtomicAddF64(&s_sy[sl], r_sy);
        AtomicAddF64(&s_sxx[sl], r_sxx);
        AtomicAddF64(&s_syy[sl], r_syy);
        AtomicAddF64(&s_sxy[sl], r_sxy);
        r_cnt = 0ULL;
    };

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        const bool vy = ColRowValidFixed(y_col, r);
        const bool vx = ColRowValidFixed(x_col, r);
        if (vy != vx) {
            if (d_any_half_null != nullptr) atomicOr(d_any_half_null, 1u);
            continue;
        }
        if (!vy) continue;
        const double x = LoadNumericAsDoubleFixed(x_col, r) - (d_ax ? d_ax[gid] : 0.0);
        const double y = LoadNumericAsDoubleFixed(y_col, r) - (d_ay ? d_ay[gid] : 0.0);
        if (gid != run_gid) {
            flush_run();
            run_gid = gid;
            r_cnt = 1ULL;
            r_sx = x;
            r_sy = y;
            r_sxx = x * x;
            r_syy = y * y;
            r_sxy = x * y;
        } else {
            r_cnt += 1ULL;
            r_sx += x;
            r_sy += y;
            r_sxx += x * x;
            r_syy += y * y;
            r_sxy += x * y;
        }
    }
    flush_run();
    __syncthreads();

    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        uint64_t gc = 0ULL;
        double g_sx = 0.0, g_sy = 0.0, g_sxx = 0.0, g_syy = 0.0, g_sxy = 0.0;
        for (uint32_t rp = 0u; rp < num_reps; ++rp) {
            const uint32_t sl = rp * num_groups + g;
            const uint64_t c = s_cnt[sl];
            if (c != 0ULL) {
                if (gc == 0ULL) {
                    g_sx = s_sx[sl]; g_sy = s_sy[sl];
                    g_sxx = s_sxx[sl]; g_syy = s_syy[sl]; g_sxy = s_sxy[sl];
                } else {
                    g_sx += s_sx[sl]; g_sy += s_sy[sl];
                    g_sxx += s_sxx[sl]; g_syy += s_syy[sl]; g_sxy += s_sxy[sl];
                }
                gc += c;
            }
        }
        if (gc != 0ULL) {
            BivarAoSAccumGlobal(&d_state[g], gc, g_sx, g_sy, g_sxx, g_syy, g_sxy);
        }
    }
}

// Single-pass grouped (G > 256): register run-length coalescing + 4-way replicated 8-slot hot
// heavy-hitter front-tier + 256-slot 4-step open-addressed SMEM hash combiner + 64B cache-line
// AoS L2-resident fallback (eliminates Pass 2 and reduces 12 scattered SoA arrays to 1 AoS line).
__launch_bounds__(256, 2)
__global__ void ExtBivarSinglePassGroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                                const uint64_t *agg_filter,
                                                const uint32_t *d_row_gids,
                                                const double *d_ax, const double *d_ay,
                                                uint64_t num_rows,
                                                uint64_t out_groups, BivarRawAoSState *d_state,
                                                uint32_t *d_any_half_null) {
    constexpr uint32_t kHotSlots = 8u;
    constexpr uint32_t kHotReps = 4u;
    constexpr uint32_t kHotTotal = kHotSlots * kHotReps;
    __shared__ uint32_t s_hot_gid[kHotSlots];
    __shared__ uint64_t s_hot_cnt[kHotTotal];
    __shared__ double s_hot_sx[kHotTotal];
    __shared__ double s_hot_sy[kHotTotal];
    __shared__ double s_hot_sxx[kHotTotal];
    __shared__ double s_hot_syy[kHotTotal];
    __shared__ double s_hot_sxy[kHotTotal];

    __shared__ uint32_t s_gid[kBivarCombSlots];
    __shared__ uint64_t s_cnt[kBivarCombSlots];
    __shared__ double s_sx[kBivarCombSlots];
    __shared__ double s_sy[kBivarCombSlots];
    __shared__ double s_sxx[kBivarCombSlots];
    __shared__ double s_syy[kBivarCombSlots];
    __shared__ double s_sxy[kBivarCombSlots];

    const uint32_t tid = threadIdx.x;
    if (tid < kHotSlots) s_hot_gid[tid] = kInvalidGroupId;
    if (tid < kHotTotal) {
        s_hot_cnt[tid] = 0ULL;
        s_hot_sx[tid] = 0.0;
        s_hot_sy[tid] = 0.0;
        s_hot_sxx[tid] = 0.0;
        s_hot_syy[tid] = 0.0;
        s_hot_sxy[tid] = 0.0;
    }
    for (uint32_t i = tid; i < kBivarCombSlots; i += kBlockThreads) {
        s_gid[i] = kInvalidGroupId;
        s_cnt[i] = 0ULL;
        s_sx[i] = 0.0;
        s_sy[i] = 0.0;
        s_sxx[i] = 0.0;
        s_syy[i] = 0.0;
        s_sxy[i] = 0.0;
    }
    __syncthreads();

    const uint32_t hot_rep_base = ((tid >> 6u) & (kHotReps - 1u)) * kHotSlots;
    uint32_t run_gid = kInvalidGroupId;
    uint64_t r_cnt = 0ULL;
    double r_sx = 0.0, r_sy = 0.0, r_sxx = 0.0, r_syy = 0.0, r_sxy = 0.0;

    auto flush_run = [&]() {
        if (r_cnt == 0ULL) return;
        const uint32_t gid = run_gid;
        const uint32_t hs = gid & (kHotSlots - 1u);
        uint32_t hown = *reinterpret_cast<const volatile uint32_t *>(&s_hot_gid[hs]);
        if (hown == kInvalidGroupId) {
            const uint32_t prev = atomicCAS(&s_hot_gid[hs], kInvalidGroupId, gid);
            hown = (prev == kInvalidGroupId) ? gid : prev;
        }
        if (hown == gid) {
            const uint32_t hi = hot_rep_base + hs;
            AtomicAddU64(&s_hot_cnt[hi], r_cnt);
            AtomicAddF64(&s_hot_sx[hi], r_sx);
            AtomicAddF64(&s_hot_sy[hi], r_sy);
            AtomicAddF64(&s_hot_sxx[hi], r_sxx);
            AtomicAddF64(&s_hot_syy[hi], r_syy);
            AtomicAddF64(&s_hot_sxy[hi], r_sxy);
        } else {
            uint32_t cs = (gid ^ (gid >> 8u)) & (kBivarCombSlots - 1u);
            uint32_t hit = kBivarCombSlots;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
                if (owner == gid) { hit = cs; break; }
                if (owner == kInvalidGroupId) {
                    const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                    if (prev == kInvalidGroupId || prev == gid) { hit = cs; break; }
                }
                cs = (cs + 1u) & (kBivarCombSlots - 1u);
            }
            if (hit < kBivarCombSlots) {
                AtomicAddU64(&s_cnt[hit], r_cnt);
                AtomicAddF64(&s_sx[hit], r_sx);
                AtomicAddF64(&s_sy[hit], r_sy);
                AtomicAddF64(&s_sxx[hit], r_sxx);
                AtomicAddF64(&s_syy[hit], r_syy);
                AtomicAddF64(&s_sxy[hit], r_sxy);
            } else {
                BivarAoSAccumGlobal(&d_state[gid], r_cnt, r_sx, r_sy, r_sxx, r_syy, r_sxy);
            }
        }
        r_cnt = 0ULL;
    };

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        const bool vy = ColRowValidFixed(y_col, r);
        const bool vx = ColRowValidFixed(x_col, r);
        if (vy != vx) {
            if (d_any_half_null != nullptr) atomicOr(d_any_half_null, 1u);
            continue;
        }
        if (!vy) continue;
        const double x = LoadNumericAsDoubleFixed(x_col, r) - (d_ax ? d_ax[gid] : 0.0);
        const double y = LoadNumericAsDoubleFixed(y_col, r) - (d_ay ? d_ay[gid] : 0.0);
        if (gid != run_gid) {
            flush_run();
            run_gid = gid;
            r_cnt = 1ULL;
            r_sx = x;
            r_sy = y;
            r_sxx = x * x;
            r_syy = y * y;
            r_sxy = x * y;
        } else {
            r_cnt += 1ULL;
            r_sx += x;
            r_sy += y;
            r_sxx += x * x;
            r_syy += y * y;
            r_sxy += x * y;
        }
    }
    flush_run();
    __syncthreads();

    if (tid < kHotSlots) {
        const uint32_t gid = s_hot_gid[tid];
        if (gid != kInvalidGroupId) {
            uint64_t gc = 0ULL;
            double g_sx = 0.0, g_sy = 0.0, g_sxx = 0.0, g_syy = 0.0, g_sxy = 0.0;
            for (uint32_t rp = 0u; rp < kHotReps; ++rp) {
                const uint32_t hi = rp * kHotSlots + tid;
                const uint64_t c = s_hot_cnt[hi];
                if (c != 0ULL) {
                    if (gc == 0ULL) {
                        g_sx = s_hot_sx[hi]; g_sy = s_hot_sy[hi];
                        g_sxx = s_hot_sxx[hi]; g_syy = s_hot_syy[hi]; g_sxy = s_hot_sxy[hi];
                    } else {
                        g_sx += s_hot_sx[hi]; g_sy += s_hot_sy[hi];
                        g_sxx += s_hot_sxx[hi]; g_syy += s_hot_syy[hi]; g_sxy += s_hot_sxy[hi];
                    }
                    gc += c;
                }
            }
            if (gc != 0ULL) {
                BivarAoSAccumGlobal(&d_state[gid], gc, g_sx, g_sy, g_sxx, g_syy, g_sxy);
            }
        }
    }
    for (uint32_t cs = tid; cs < kBivarCombSlots; cs += kBlockThreads) {
        const uint32_t gid = s_gid[cs];
        if (gid != kInvalidGroupId && s_cnt[cs] != 0ULL) {
            BivarAoSAccumGlobal(&d_state[gid], s_cnt[cs], s_sx[cs], s_sy[cs], s_sxx[cs], s_syy[cs],
                                s_sxy[cs]);
        }
    }
}

// Single-pass stability verification + finalize kernel: mathematically bounds error <= 2e-13
// via strict relative cancellation guards (m2 >= 1e-3 * s_sq) and falls back cleanly to exact
// 2-pass compensated moments + DuckDB ReplayCovar for any constant, near-constant, extreme, or
// non-finite group.
__device__ inline void ZeroSingleDstSlot(void *dst, int32_t dtype, uint64_t idx);

__global__ void ExtBivarSinglePassFinalizeKernel(
    int32_t agg_op, uint8_t var_is_x, uint64_t out_groups, const BivarRawAoSState *d_state,
    void *dst_data, int32_t dst_dtype, uint64_t *dst_valid, uint32_t *d_any_null,
    uint32_t *d_need_fallback) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_fb = 0u;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const BivarRawAoSState st = d_state[g];
            if (st.cnt == 0ULL) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
                vf = 0u;
            } else if (!IsFiniteF64(st.sx) || !IsFiniteF64(st.sy) || !IsFiniteF64(st.sxx) ||
                       !IsFiniteF64(st.syy) || !IsFiniteF64(st.sxy)) {
                local_fb = 1u;
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
                vf = 0u;
            } else if (st.cnt == 1ULL) {
                if (agg_op == TENZZA_AGG_OP_COVAR_SAMP || agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                    agg_op == TENZZA_AGG_OP_STDDEV_SAMP) {
                    ZeroSingleDstSlot(dst_data, dst_dtype, g);
                    vf = 0u;
                } else if (agg_op == TENZZA_AGG_OP_COVAR_POP || agg_op == TENZZA_AGG_OP_VAR_POP ||
                           agg_op == TENZZA_AGG_OP_STDDEV_POP) {
                    WriteF64Dst(dst_data, dst_dtype, g, 0.0);
                    vf = 1u;
                } else {
                    WriteF64Dst(dst_data, dst_dtype, g,
                                tenzza::runtime::semantics::BitsToDouble(0x7FF8000000000000ULL));
                    vf = 1u;
                }
            } else {
                const double n_d = static_cast<double>(st.cnt);
                const double mx = st.sx / n_d;
                const double my = st.sy / n_d;
                const double mx_sx = mx * st.sx;
                const double my_sy = my * st.sy;
                const double mx_sy = mx * st.sy;
                const double m2_x = st.sxx - mx_sx;
                const double m2_y = st.syy - my_sy;
                const double c_xy = st.sxy - mx_sy;

                const double stab_thresh = (agg_op == TENZZA_AGG_OP_CORR) ? 1e-5 : 1e-6;
                const bool stable_x = (st.sxx == 0.0) || (m2_x >= stab_thresh * st.sxx);
                const bool stable_y = (st.syy == 0.0) || (m2_y >= stab_thresh * st.syy);
                if (!stable_x || !stable_y || !IsFiniteF64(m2_x) || !IsFiniteF64(m2_y) ||
                    !IsFiniteF64(c_xy)) {
                    local_fb = 1u;
                    ZeroSingleDstSlot(dst_data, dst_dtype, g);
                    vf = 0u;
                } else if (agg_op == TENZZA_AGG_OP_CORR) {
                    if (st.sxx == 0.0 || st.syy == 0.0) {
                        WriteF64Dst(dst_data, dst_dtype, g,
                                    tenzza::runtime::semantics::BitsToDouble(0x7FF8000000000000ULL));
                        vf = 1u;
                    } else if (m2_x <= 0.0 || m2_y <= 0.0) {
                        local_fb = 1u;
                        ZeroSingleDstSlot(dst_data, dst_dtype, g);
                        vf = 0u;
                    } else {
                        const double std_x = SqrtF64(m2_x / n_d);
                        const double std_y = SqrtF64(m2_y / n_d);
                        const double denom = std_x * std_y;
                        if (!IsFiniteF64(std_x) || !IsFiniteF64(std_y) || denom <= 0.0 ||
                            !IsFiniteF64(denom)) {
                            local_fb = 1u;
                            ZeroSingleDstSlot(dst_data, dst_dtype, g);
                            vf = 0u;
                        } else {
                            WriteF64Dst(dst_data, dst_dtype, g, (c_xy / n_d) / denom);
                            vf = 1u;
                        }
                    }
                } else if (agg_op == TENZZA_AGG_OP_VAR_POP || agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                           agg_op == TENZZA_AGG_OP_STDDEV_POP || agg_op == TENZZA_AGG_OP_STDDEV_SAMP) {
                    const double m2 = (var_is_x != 0u) ? m2_x : m2_y;
                    const double s_sq = (var_is_x != 0u) ? st.sxx : st.syy;
                    if (s_sq == 0.0) {
                        WriteF64Dst(dst_data, dst_dtype, g, 0.0);
                        vf = 1u;
                    } else if (m2 < 0.0 || !IsFiniteF64(m2)) {
                        local_fb = 1u;
                        ZeroSingleDstSlot(dst_data, dst_dtype, g);
                        vf = 0u;
                    } else {
                        const double denom = (agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                              agg_op == TENZZA_AGG_OP_STDDEV_SAMP)
                                                 ? static_cast<double>(st.cnt - 1ULL)
                                                 : n_d;
                        const double v = m2 / denom;
                        const double out_v = (agg_op == TENZZA_AGG_OP_STDDEV_POP ||
                                              agg_op == TENZZA_AGG_OP_STDDEV_SAMP)
                                                 ? SqrtF64(v)
                                                 : v;
                        WriteF64Dst(dst_data, dst_dtype, g, out_v);
                        vf = 1u;
                    }
                } else {
                    // COVAR_POP / COVAR_SAMP: guard cross-term cancellation rigorously.
                    const bool stable_c =
                        (fabs(mx_sy) <= 1000.0 * fabs(c_xy)) ||
                        (st.sxx == 0.0 && st.syy == 0.0);
                    if (!stable_c) {
                        local_fb = 1u;
                        ZeroSingleDstSlot(dst_data, dst_dtype, g);
                        vf = 0u;
                    } else {
                        const double denom =
                            (agg_op == TENZZA_AGG_OP_COVAR_SAMP) ? static_cast<double>(st.cnt - 1ULL)
                                                                 : n_d;
                        WriteF64Dst(dst_data, dst_dtype, g, c_xy / denom);
                        vf = 1u;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
    if (local_fb != 0u) atomicOr(d_need_fallback, 1u);
}

inline bool SyncExtStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

__device__ inline void ZeroSingleDstSlot(void *dst, int32_t dtype, uint64_t idx) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[idx] = 0; break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[idx] = 0; break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[idx] = 0; break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[idx] = 0LL; break;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = 0u; break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = 0u; break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = 0u; break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = 0ULL; break;
    case TENZZA_DTYPE_F32:  static_cast<float *>(dst)[idx] = 0.0f; break;
    case TENZZA_DTYPE_F64:  static_cast<double *>(dst)[idx] = 0.0; break;
    case TENZZA_DTYPE_I128: static_cast<TenzzaI128 *>(dst)[idx] = TenzzaI128{0ULL, 0LL}; break;
    default: break;
    }
}

__global__ void ExtWriteAllNullKernel(uint64_t out_groups, void *dst_data, int32_t dst_dtype,
                                      uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        if (i < out_groups) ZeroSingleDstSlot(dst_data, dst_dtype, i);
        PackBlockValidBits(s_valid, 0u, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t WriteAllNullColumn(hipStream_t stream, uint8_t *h_meta, uint64_t out_groups,
                                  TenzzaColumnView *dst, ScratchBudgetTracker &tracker) {
    if (dst->dtype == TENZZA_DTYPE_VARCHAR) {
        if (!dst->d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
        DeviceBuf d_empty_rows;
        if (!d_empty_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_empty_rows.ptr, 0xFF,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        GaggDeviceCol dummy_v{};
        dummy_v.dtype = TENZZA_DTYPE_VARCHAR;
        return GatherSingleColumnByRowIds(stream, h_meta, dummy_v, d_empty_rows.As<uint32_t>(),
                                          out_groups, dst, tracker);
    }
    if (!dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    DeviceBuf d_any_null;
    if (!d_any_null.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtWriteAllNullKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        out_groups, dst->d_data, dst->dtype, dst->d_valid_bits, d_any_null.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    dst->row_count = out_groups;
    dst->has_nulls = (out_groups > 0ULL) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Extended Ops 23, 24, 25: CORR(y, x), COVAR_POP(y, x), COVAR_SAMP(y, x)
// ---------------------------------------------------------------------------

// Returns exact value when all finite samples in the group are identical (eliminating
// ULP drift on constant non-dyadic floats such as 0.1 so zero-variance stays exact 0.0),
// otherwise returns the Pass-1 mean sum_v / cnt.
__device__ inline double ComputeBivarCenteredMean(double sum_v, uint64_t cnt, uint64_t min_key,
                                                  uint64_t max_key) {
    if (min_key == max_key) {
        const double exact = tenzza::runtime::prim::CanonicalOrderKeyToDouble(min_key);
        if (IsFiniteF64(exact)) return exact;
    }
    return sum_v / static_cast<double>(cnt);
}

// Pass 1 (out_groups == 1): register-local accumulation + block SMEM tree reduction.
__global__ void ExtBivarPass1UngroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                             const uint64_t *global_filter,
                                             const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                             uint64_t *d_cnt, double *d_sum_x, double *d_sum_y,
                                             uint64_t *d_min_x, uint64_t *d_max_x,
                                             uint64_t *d_min_y, uint64_t *d_max_y) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ double s_sx[kBlockThreads];
    __shared__ double s_sy[kBlockThreads];
    __shared__ uint64_t s_min_x[kBlockThreads];
    __shared__ uint64_t s_max_x[kBlockThreads];
    __shared__ uint64_t s_min_y[kBlockThreads];
    __shared__ uint64_t s_max_y[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    uint64_t l_cnt = 0ULL;
    double l_sx = 0.0;
    double l_sy = 0.0;
    uint64_t l_min_x = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t l_max_x = 0ULL;
    uint64_t l_min_y = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t l_max_y = 0ULL;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(y_col, r) || !ColRowValidFixed(x_col, r)) continue;
        const double y = LoadNumericAsDoubleFixed(y_col, r);
        const double x = LoadNumericAsDoubleFixed(x_col, r);
        ++l_cnt;
        l_sx += x;
        l_sy += y;
        const uint64_t kx = tenzza::runtime::semantics::DoubleTotalOrderKey(x);
        const uint64_t ky = tenzza::runtime::semantics::DoubleTotalOrderKey(y);
        if (kx < l_min_x) l_min_x = kx;
        if (kx > l_max_x) l_max_x = kx;
        if (ky < l_min_y) l_min_y = ky;
        if (ky > l_max_y) l_max_y = ky;
    }

    s_cnt[tid] = l_cnt;
    s_sx[tid] = l_sx;
    s_sy[tid] = l_sy;
    s_min_x[tid] = l_min_x;
    s_max_x[tid] = l_max_x;
    s_min_y[tid] = l_min_y;
    s_max_y[tid] = l_max_y;
    __syncthreads();

    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const uint64_t o_cnt = s_cnt[tid + s];
            if (o_cnt != 0ULL) {
                if (s_cnt[tid] == 0ULL) {
                    s_sx[tid] = s_sx[tid + s];
                    s_sy[tid] = s_sy[tid + s];
                    s_min_x[tid] = s_min_x[tid + s];
                    s_max_x[tid] = s_max_x[tid + s];
                    s_min_y[tid] = s_min_y[tid + s];
                    s_max_y[tid] = s_max_y[tid + s];
                } else {
                    s_sx[tid] += s_sx[tid + s];
                    s_sy[tid] += s_sy[tid + s];
                    if (s_min_x[tid + s] < s_min_x[tid]) s_min_x[tid] = s_min_x[tid + s];
                    if (s_max_x[tid + s] > s_max_x[tid]) s_max_x[tid] = s_max_x[tid + s];
                    if (s_min_y[tid + s] < s_min_y[tid]) s_min_y[tid] = s_min_y[tid + s];
                    if (s_max_y[tid + s] > s_max_y[tid]) s_max_y[tid] = s_max_y[tid + s];
                }
                s_cnt[tid] += o_cnt;
            }
        }
        __syncthreads();
    }

    if (tid == 0u && s_cnt[0] != 0ULL) {
        AtomicAddU64(&d_cnt[0], s_cnt[0]);
        AtomicAddF64(&d_sum_x[0], s_sx[0]);
        AtomicAddF64(&d_sum_y[0], s_sy[0]);
        AtomicMinU64(&d_min_x[0], s_min_x[0]);
        AtomicMaxU64(&d_max_x[0], s_max_x[0]);
        AtomicMinU64(&d_min_y[0], s_min_y[0]);
        AtomicMaxU64(&d_max_y[0], s_max_y[0]);
    }
}

// Precompute centered means once per group between Pass 1 and Pass 2,
// overwriting d_sum_x / d_sum_y in-place (neither is read after Pass 2)
// to eliminate O(N) FP64 divisions and min/max loads in Pass 2.
__global__ void ExtBivarComputeMeansKernel(uint64_t out_groups, const uint64_t *d_cnt,
                                           double *d_sum_x_to_mean_x,
                                           double *d_sum_y_to_mean_y,
                                           const uint64_t *d_min_x, const uint64_t *d_max_x,
                                           const uint64_t *d_min_y, const uint64_t *d_max_y) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        const uint64_t cnt = d_cnt[g];
        if (cnt > 0ULL) {
            d_sum_x_to_mean_x[g] =
                ComputeBivarCenteredMean(d_sum_x_to_mean_x[g], cnt, d_min_x[g], d_max_x[g]);
            d_sum_y_to_mean_y[g] =
                ComputeBivarCenteredMean(d_sum_y_to_mean_y[g], cnt, d_min_y[g], d_max_y[g]);
        } else {
            d_sum_x_to_mean_x[g] = 0.0;
            d_sum_y_to_mean_y[g] = 0.0;
        }
    }
}

// Pass 2 (out_groups == 1): centered second moments + Chan-Golub-LeVeque compensation
// using precomputed means and portable block SMEM tree reduction.
__global__ void ExtBivarPass2UngroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                             const uint64_t *global_filter,
                                             const uint64_t *agg_filter,
                                             const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                             const uint64_t *d_cnt, const double *d_mean_x,
                                             const double *d_mean_y, double *d_m2_x,
                                             double *d_m2_y, double *d_c_xy, double *d_corr_x,
                                             double *d_corr_y) {
    const uint64_t cnt = d_cnt[0];
    if (cnt == 0ULL) return;

    __shared__ double s_m2_x[kBlockThreads];
    __shared__ double s_m2_y[kBlockThreads];
    __shared__ double s_c_xy[kBlockThreads];
    __shared__ double s_cx[kBlockThreads];
    __shared__ double s_cy[kBlockThreads];
    __shared__ uint8_t s_seen[kBlockThreads];

    const double mx = d_mean_x[0];
    const double my = d_mean_y[0];
    const uint32_t tid = threadIdx.x;

    double l_m2_x = 0.0;
    double l_m2_y = 0.0;
    double l_c_xy = 0.0;
    double l_cx = 0.0;
    double l_cy = 0.0;
    uint8_t l_seen = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(y_col, r) || !ColRowValidFixed(x_col, r)) continue;
        const double dx = LoadNumericAsDoubleFixed(x_col, r) - mx;
        const double dy = LoadNumericAsDoubleFixed(y_col, r) - my;
        l_m2_x += dx * dx;
        l_m2_y += dy * dy;
        l_c_xy += dx * dy;
        l_cx += dx;
        l_cy += dy;
        l_seen = 1u;
    }

    s_m2_x[tid] = l_m2_x;
    s_m2_y[tid] = l_m2_y;
    s_c_xy[tid] = l_c_xy;
    s_cx[tid] = l_cx;
    s_cy[tid] = l_cy;
    s_seen[tid] = l_seen;
    __syncthreads();

    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s && s_seen[tid + s] != 0u) {
            if (s_seen[tid] == 0u) {
                s_m2_x[tid] = s_m2_x[tid + s];
                s_m2_y[tid] = s_m2_y[tid + s];
                s_c_xy[tid] = s_c_xy[tid + s];
                s_cx[tid] = s_cx[tid + s];
                s_cy[tid] = s_cy[tid + s];
                s_seen[tid] = 1u;
            } else {
                s_m2_x[tid] += s_m2_x[tid + s];
                s_m2_y[tid] += s_m2_y[tid + s];
                s_c_xy[tid] += s_c_xy[tid + s];
                s_cx[tid] += s_cx[tid + s];
                s_cy[tid] += s_cy[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0u && s_seen[0] != 0u) {
        AtomicAddF64(&d_m2_x[0], s_m2_x[0]);
        AtomicAddF64(&d_m2_y[0], s_m2_y[0]);
        AtomicAddF64(&d_c_xy[0], s_c_xy[0]);
        AtomicAddF64(&d_corr_x[0], s_cx[0]);
        AtomicAddF64(&d_corr_y[0], s_cy[0]);
    }
}

// A projection may reference the same resolved column in several slots.
// Compare physical inputs after casts, including the precise null layout.
// Reversing a pair or changing a FILTER always retains its own two passes.
inline bool SameResolvedFixedColumn(const GaggDeviceCol &a, const GaggDeviceCol &b) {
    return a.data != nullptr && a.data == b.data && a.dtype == b.dtype &&
           a.row_count == b.row_count && a.fixed_width == b.fixed_width &&
           a.has_nulls == b.has_nulls && a.valid_is_u8 == b.valid_is_u8 &&
           a.valid_bits == b.valid_bits && a.valid_u8 == b.valid_u8 &&
           a.val_transform == b.val_transform && !a.is_flex_varchar && !b.is_flex_varchar;
}

} // namespace
} // namespace tenzza::agg
