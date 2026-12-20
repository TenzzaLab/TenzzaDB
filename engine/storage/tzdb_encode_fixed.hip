// SPDX-License-Identifier: Apache-2.0
// GPU `.tzdb` (`TZDB0001`) fixed-width column analysis & inner/outer batch encoder.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/tzdb_codec_internal.hpp"

namespace tenzza::storage::tzdb {
namespace {

// ============================================================================
// GPU Fixed-Width Analysis, Encode & Decode Kernels
// ============================================================================

__device__ __forceinline__ double DevPosInfF64() {
    const uint64_t bits = 0x7FF0000000000000ULL;
    double v = 0.0;
    __builtin_memcpy(&v, &bits, 8u);
    return v;
}

__device__ __forceinline__ double DevNegInfF64() {
    const uint64_t bits = 0xFFF0000000000000ULL;
    double v = 0.0;
    __builtin_memcpy(&v, &bits, 8u);
    return v;
}

// Block-reduced fixed-width RG analyzer: accumulates per-thread in registers, reduces across
// 256 threads in shared memory, and emits at most 1 global atomic per block per field.
__global__ void AnalyzeFixedRgKernel(const uint8_t *data, const uint64_t *valid_bits,
                                     uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                     uint8_t is_floating, uint8_t has_null,
                                     FixedRgStatsDev *stats) {
    constexpr uint32_t kFlHasValid = 1u << 0u;
    constexpr uint32_t kFlHasNan = 1u << 1u;
    constexpr uint32_t kFlDeltaOverflow = 1u << 2u;
    constexpr uint32_t kFlHugeintNotI64 = 1u << 3u;
    constexpr uint32_t kFlHasI64 = 1u << 4u;
    constexpr uint32_t kFlHasF64 = 1u << 5u;
    constexpr uint32_t kFlHasDelta = 1u << 6u;

    __shared__ uint32_t s_null[kBlockThreads];
    __shared__ uint32_t s_runs[kBlockThreads];
    __shared__ uint32_t s_fval[kBlockThreads];
    __shared__ uint32_t s_flags[kBlockThreads];
    __shared__ uint64_t s_bloom[kBlockThreads];
    __shared__ union {
        int64_t i64[kBlockThreads];
        uint64_t u64[kBlockThreads];
        double f64[kBlockThreads];
    } s_min;
    __shared__ union {
        int64_t i64[kBlockThreads];
        uint64_t u64[kBlockThreads];
        double f64[kBlockThreads];
    } s_max;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t grid_stride = static_cast<uint32_t>(gridDim.x) * kBlockThreads;

    uint32_t t_null = 0u;
    uint32_t t_runs = 0u;
    uint32_t t_fval = UINT32_MAX;
    uint32_t t_flags = 0u;
    uint64_t t_bloom = 0ULL;
    int64_t t_min_i64 = INT64_MAX;
    int64_t t_max_i64 = INT64_MIN;
    uint64_t t_min_u64 = UINT64_MAX;
    uint64_t t_max_u64 = 0ULL;
    double t_min_f64 = DevPosInfF64();
    double t_max_f64 = DevNegInfF64();
    int64_t t_min_delta = INT64_MAX;
    int64_t t_max_delta = INT64_MIN;

    for (uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid; idx < row_count;
         idx += grid_stride) {
        const bool valid = !has_null || DevValidBit(valid_bits, idx);
        if (!valid) {
            ++t_null;
        } else {
            t_flags |= kFlHasValid;
            if (idx < t_fval) t_fval = idx;
        }

        // Run count (for RLE): treat NULL as 0 so runs collapse cleanly alongside validity mask.
        if (idx == 0u) {
            ++t_runs;
        } else {
            const bool prev_valid = !has_null || DevValidBit(valid_bits, idx - 1u);
            bool same = false;
            if (!valid && !prev_valid) {
                same = true;
            } else if (valid && prev_valid) {
                same = DevFixedRowEq(data, elem_bytes, idx, idx - 1u);
            }
            if (!same) {
                ++t_runs;
            }
        }

        if (!valid) continue;

        if (elem_bytes == 16u) {
            const uint8_t *p = data + static_cast<uint64_t>(idx) * 16ULL;
            const uint64_t h = DevHashBytes64(p, 16u);
            t_bloom |= DevBloomMask(h);
            uint64_t lo = 0ULL;
            int64_t hi = 0;
            __builtin_memcpy(&lo, p, 8u);
            __builtin_memcpy(&hi, p + 8u, 8u);
            const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
            if (hi != expected_hi) {
                t_flags |= kFlHugeintNotI64;
            } else {
                const int64_t sv = static_cast<int64_t>(lo);
                if (sv < t_min_i64) t_min_i64 = sv;
                if (sv > t_max_i64) t_max_i64 = sv;
                t_flags |= kFlHasI64;
            }
            continue;
        }

        const uint64_t raw_u64 =
            DevLoadFixedRawU64(data, elem_bytes, idx, is_signed && !is_floating);
        t_bloom |= DevBloomMask(DevMix64(raw_u64));

        if (is_floating) {
            double fv = 0.0;
            if (elem_bytes == 4u) {
                float f32 = 0.0f;
                const uint32_t bits = static_cast<uint32_t>(raw_u64);
                __builtin_memcpy(&f32, &bits, 4u);
                fv = static_cast<double>(f32);
            } else {
                __builtin_memcpy(&fv, &raw_u64, 8u);
            }
            if (fv != fv) {
                t_flags |= kFlHasNan;
            } else {
                if (fv < t_min_f64) t_min_f64 = fv;
                if (fv > t_max_f64) t_max_f64 = fv;
                t_flags |= kFlHasF64;
            }
        } else if (is_signed) {
            if (idx == 0u && !has_null) {
                stats->first_val = raw_u64;
            }
            const int64_t sv = static_cast<int64_t>(raw_u64);
            if (sv < t_min_i64) t_min_i64 = sv;
            if (sv > t_max_i64) t_max_i64 = sv;
            t_flags |= kFlHasI64;
            if (!has_null && idx > 0u) {
                const int64_t prev_sv =
                    static_cast<int64_t>(DevLoadFixedRawU64(data, elem_bytes, idx - 1u, 1u));
                const uint64_t diff_u =
                    static_cast<uint64_t>(sv) - static_cast<uint64_t>(prev_sv);
                const int64_t diff_s = static_cast<int64_t>(diff_u);
                if (((sv ^ prev_sv) < 0) && ((sv ^ diff_s) < 0)) {
                    t_flags |= kFlDeltaOverflow;
                } else {
                    if (diff_s < t_min_delta) t_min_delta = diff_s;
                    if (diff_s > t_max_delta) t_max_delta = diff_s;
                    t_flags |= kFlHasDelta;
                }
            }
        } else {
            if (idx == 0u && !has_null) {
                stats->first_val = raw_u64;
            }
            if (raw_u64 < t_min_u64) t_min_u64 = raw_u64;
            if (raw_u64 > t_max_u64) t_max_u64 = raw_u64;
            if (!has_null && idx > 0u) {
                const uint64_t prev_u = DevLoadFixedRawU64(data, elem_bytes, idx - 1u, 0u);
                const uint64_t diff_u = raw_u64 - prev_u;
                const int64_t diff_s = static_cast<int64_t>(diff_u);
                if ((raw_u64 >= prev_u && diff_s < 0) || (raw_u64 < prev_u && diff_s >= 0)) {
                    t_flags |= kFlDeltaOverflow;
                } else {
                    if (diff_s < t_min_delta) t_min_delta = diff_s;
                    if (diff_s > t_max_delta) t_max_delta = diff_s;
                    t_flags |= kFlHasDelta;
                }
            }
        }
    }

    s_null[tid] = t_null;
    s_runs[tid] = t_runs;
    s_fval[tid] = t_fval;
    s_flags[tid] = t_flags;
    s_bloom[tid] = t_bloom;
    if (is_floating) {
        s_min.f64[tid] = t_min_f64;
        s_max.f64[tid] = t_max_f64;
    } else if (is_signed || elem_bytes == 16u) {
        s_min.i64[tid] = t_min_i64;
        s_max.i64[tid] = t_max_i64;
    } else {
        s_min.u64[tid] = t_min_u64;
        s_max.u64[tid] = t_max_u64;
    }
    __syncthreads();

    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const uint32_t o = tid + stride;
            s_null[tid] += s_null[o];
            s_runs[tid] += s_runs[o];
            if (s_fval[o] < s_fval[tid]) s_fval[tid] = s_fval[o];
            s_flags[tid] |= s_flags[o];
            s_bloom[tid] |= s_bloom[o];
            if (is_floating) {
                if (s_min.f64[o] < s_min.f64[tid]) s_min.f64[tid] = s_min.f64[o];
                if (s_max.f64[o] > s_max.f64[tid]) s_max.f64[tid] = s_max.f64[o];
            } else if (is_signed || elem_bytes == 16u) {
                if (s_min.i64[o] < s_min.i64[tid]) s_min.i64[tid] = s_min.i64[o];
                if (s_max.i64[o] > s_max.i64[tid]) s_max.i64[tid] = s_max.i64[o];
            } else {
                if (s_min.u64[o] < s_min.u64[tid]) s_min.u64[tid] = s_min.u64[o];
                if (s_max.u64[o] > s_max.u64[tid]) s_max.u64[tid] = s_max.u64[o];
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const uint32_t fl = s_flags[0];
        if (s_null[0] != 0u) (void)atomicAdd(&stats->null_count, s_null[0]);
        if (s_runs[0] != 0u) (void)atomicAdd(&stats->num_runs, s_runs[0]);
        if (s_bloom[0] != 0ULL) {
            (void)atomicOr(reinterpret_cast<unsigned long long *>(&stats->bloom64),
                           static_cast<unsigned long long>(s_bloom[0]));
        }
        if ((fl & kFlHasValid) != 0u) {
            (void)atomicExch(&stats->has_valid, 1u);
            (void)atomicMin(&stats->first_valid_row, s_fval[0]);
        }
        if ((fl & kFlHasNan) != 0u) (void)atomicExch(&stats->has_nan, 1u);
        if ((fl & kFlDeltaOverflow) != 0u) (void)atomicExch(&stats->delta_overflow, 1u);
        if ((fl & kFlHugeintNotI64) != 0u) (void)atomicExch(&stats->hugeint_fits_i64, 0u);

        if (is_floating) {
            if ((fl & kFlHasF64) != 0u) {
                DevAtomicMinF64(&stats->min_f64, s_min.f64[0]);
                DevAtomicMaxF64(&stats->max_f64, s_max.f64[0]);
            }
        } else if (is_signed || elem_bytes == 16u) {
            if ((fl & kFlHasI64) != 0u) {
                DevAtomicMinI64(&stats->min_i64, s_min.i64[0]);
                DevAtomicMaxI64(&stats->max_i64, s_max.i64[0]);
            }
        } else {
            if ((fl & kFlHasValid) != 0u) {
                DevAtomicMinU64(&stats->min_u64, s_min.u64[0]);
                DevAtomicMaxU64(&stats->max_u64, s_max.u64[0]);
            }
        }
    }

    if (!is_floating && elem_bytes <= 8u && !has_null) {
        __syncthreads();
        s_min.i64[tid] = t_min_delta;
        s_max.i64[tid] = t_max_delta;
        __syncthreads();
        for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                const uint32_t o = tid + stride;
                if (s_min.i64[o] < s_min.i64[tid]) s_min.i64[tid] = s_min.i64[o];
                if (s_max.i64[o] > s_max.i64[tid]) s_max.i64[tid] = s_max.i64[o];
            }
            __syncthreads();
        }
        if (tid == 0u && (s_flags[0] & kFlHasDelta) != 0u) {
            DevAtomicMinI64(&stats->min_delta, s_min.i64[0]);
            DevAtomicMaxI64(&stats->max_delta, s_max.i64[0]);
        }
    }
}

__global__ void InitFixedDictKeysKernel(uint64_t *d_keys, size_t total_slots) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * kBlockThreads + static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * kBlockThreads;
    for (size_t i = idx; i < total_slots; i += stride) {
        d_keys[i] = kFixedDictEmptyKey;
    }
}

// Wait-free L2-coherent 64-bit hash-table dictionary probe (up to kFixedDictMaxUnique = 32768).
// Populates `d_ht_keys`, `d_ht_codes`, and `d_dict_vals` directly in one pass.
__global__ void ProbeFixedDictKernel(const uint8_t *data, const uint64_t *valid_bits,
                                     uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                     uint8_t is_floating, uint8_t has_null,
                                     FixedDictMetaDev *d_meta, uint64_t *d_ht_keys,
                                     uint32_t *d_ht_codes, uint64_t *d_dict_vals) {
    __shared__ uint32_t s_overflow;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid == 0u) {
        s_overflow = atomicAdd(&d_meta->dict_overflow, 0u);
    }
    __syncthreads();
    if (s_overflow != 0u) return;

    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;
    if (idx >= row_count) return;
    if (has_null && !DevValidBit(valid_bits, idx)) return;

    const uint64_t raw_u64 = DevLoadFixedRawU64(data, elem_bytes, idx, is_signed && !is_floating);
    if (raw_u64 == kFixedDictEmptyKey) {
        if (atomicCAS(&d_meta->has_sentinel, 0u, 1u) == 0u) {
            const uint32_t uid = atomicAdd(&d_meta->dict_unique, 1u);
            if (uid < kFixedDictMaxUnique) {
                d_dict_vals[uid] = raw_u64;
                d_meta->sentinel_code = uid;
            } else {
                (void)atomicExch(&d_meta->dict_overflow, 1u);
            }
        }
        return;
    }

    uint32_t slot = static_cast<uint32_t>(DevMix64(raw_u64)) & (kFixedDictHashCap - 1u);
    for (uint32_t probe = 0u; probe < kFixedDictHashCap; ++probe) {
        const unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long *>(&d_ht_keys[slot]),
            static_cast<unsigned long long>(kFixedDictEmptyKey),
            static_cast<unsigned long long>(raw_u64));
        if (prev == static_cast<unsigned long long>(raw_u64)) {
            return;
        }
        if (prev == static_cast<unsigned long long>(kFixedDictEmptyKey)) {
            const uint32_t uid = atomicAdd(&d_meta->dict_unique, 1u);
            if (uid < kFixedDictMaxUnique) {
                d_dict_vals[uid] = raw_u64;
                d_ht_codes[slot] = uid;
            } else {
                (void)atomicExch(&d_meta->dict_overflow, 1u);
            }
            return;
        }
        if ((probe & 15u) == 15u && atomicAdd(&d_meta->dict_overflow, 0u) != 0u) {
            return;
        }
        slot = (slot + 1u) & (kFixedDictHashCap - 1u);
    }
    (void)atomicExch(&d_meta->dict_overflow, 1u);
}

__global__ void CheckFixedConstantKernel(const uint8_t *data, const uint64_t *valid_bits,
                                         uint32_t row_count, uint32_t elem_bytes, uint8_t has_null,
                                         FixedRgStatsDev *stats) {
    const uint32_t ref = stats->first_valid_row;
    if (ref >= row_count) return;
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx == 0u) {
        const uint8_t *p = data + static_cast<uint64_t>(ref) * elem_bytes;
        uint64_t lo = 0ULL, hi = 0ULL;
        if (elem_bytes == 16u) {
            __builtin_memcpy(&lo, p, 8u);
            __builtin_memcpy(&hi, p + 8u, 8u);
        } else {
            __builtin_memcpy(&lo, p, elem_bytes);
        }
        stats->const_lo = lo;
        stats->const_hi = hi;
    }
    if (idx >= row_count) return;
    const bool valid = !has_null || DevValidBit(valid_bits, idx);
    if (!valid) return;
    if (!DevFixedRowEq(data, elem_bytes, idx, ref)) {
        (void)atomicExch(&stats->not_constant, 1u);
    }
}

// Mark run starts for RLE encoding.
__global__ void MarkFixedRunStartsKernel(const uint8_t *data, const uint64_t *valid_bits,
                                         uint32_t row_count, uint32_t elem_bytes, uint8_t has_null,
                                         uint32_t *d_is_start) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx >= row_count) return;
    if (idx == 0u) {
        d_is_start[0] = 1u;
        return;
    }
    const bool v = !has_null || DevValidBit(valid_bits, idx);
    const bool pv = !has_null || DevValidBit(valid_bits, idx - 1u);
    bool same = false;
    if (!v && !pv) same = true;
    else if (v && pv) same = DevFixedRowEq(data, elem_bytes, idx, idx - 1u);
    d_is_start[idx] = same ? 0u : 1u;
}

__global__ void ScatterFixedRunStartsKernel(const uint32_t *d_is_start, const uint32_t *d_run_id,
                                            uint32_t row_count, uint32_t *d_run_start_pos) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx < row_count && d_is_start[idx] != 0u) {
        d_run_start_pos[d_run_id[idx] - 1u] = idx;
    }
}

__global__ void EmitFixedRleKernel(const uint8_t *data, const uint64_t *valid_bits,
                                   const uint32_t *d_run_start_pos, uint32_t num_runs,
                                   uint32_t row_count, uint32_t elem_bytes, uint8_t has_null,
                                   uint8_t *out_vals, uint32_t *out_lens) {
    const uint32_t r = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (r >= num_runs) return;
    const uint32_t start = d_run_start_pos[r];
    const uint32_t end = (r + 1u < num_runs) ? d_run_start_pos[r + 1u] : row_count;
    out_lens[r] = end - start;
    uint8_t *dst = out_vals + static_cast<uint64_t>(r) * elem_bytes;
    const bool valid = !has_null || DevValidBit(valid_bits, start);
    if (!valid) {
        for (uint32_t b = 0u; b < elem_bytes; ++b) dst[b] = 0u;
    } else {
        const uint8_t *src = data + static_cast<uint64_t>(start) * elem_bytes;
        for (uint32_t b = 0u; b < elem_bytes; ++b) dst[b] = src[b];
    }
}

// Lock-free 1-thread-per-word GPU bitpacker (uint32 words for bit_width in 1..32).
__global__ void BitpackForU32Kernel(const uint8_t *data, const uint64_t *valid_bits,
                                    uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                    uint8_t has_null, uint64_t base_val, uint32_t bit_width,
                                    uint32_t num_words, uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    const uint32_t mask = (bit_width == 32u) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    uint32_t word = 0u;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        uint32_t code = 0u;
        if (!has_null || DevValidBit(valid_bits, r)) {
            const uint64_t v = DevLoadFixedRawU64(data, elem_bytes, r, is_signed);
            code = static_cast<uint32_t>((v - base_val) & mask);
        }
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

// Lock-free 1-thread-per-word GPU bitpacker (uint64 words for bit_width in 33..64).
__global__ void BitpackForU64Kernel(const uint8_t *data, const uint64_t *valid_bits,
                                    uint32_t row_count, uint32_t elem_bytes, uint8_t is_signed,
                                    uint8_t has_null, uint64_t base_val, uint32_t bit_width,
                                    uint32_t num_words, uint64_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 64ULL;
    const uint64_t bit_hi = bit_lo + 63ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    const uint64_t mask = (bit_width == 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    uint64_t word = 0ULL;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        uint64_t code = 0ULL;
        if (!has_null || DevValidBit(valid_bits, r)) {
            const uint64_t v = DevLoadFixedRawU64(data, elem_bytes, r, is_signed);
            code = (v - base_val) & mask;
        }
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

__global__ void BitpackDeltaForU32Kernel(const uint8_t *data, uint32_t num_deltas,
                                         uint32_t elem_bytes, uint8_t is_signed,
                                         uint64_t min_delta_u64, uint32_t bit_width,
                                         uint32_t num_words, uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t d_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t d_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (d_end >= num_deltas) d_end = num_deltas - 1u;

    const uint32_t mask = (bit_width == 32u) ? 0xFFFFFFFFu : ((1u << bit_width) - 1u);
    uint32_t word = 0u;
    for (uint32_t d = d_start; d <= d_end; ++d) {
        const uint64_t cur = DevLoadFixedRawU64(data, elem_bytes, d + 1u, is_signed);
        const uint64_t prev = DevLoadFixedRawU64(data, elem_bytes, d, is_signed);
        const uint32_t code = static_cast<uint32_t>(((cur - prev) - min_delta_u64) & mask);
        const int64_t shift = static_cast<int64_t>(d) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

__global__ void BitpackDeltaForU64Kernel(const uint8_t *data, uint32_t num_deltas,
                                         uint32_t elem_bytes, uint8_t is_signed,
                                         uint64_t min_delta_u64, uint32_t bit_width,
                                         uint32_t num_words, uint64_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 64ULL;
    const uint64_t bit_hi = bit_lo + 63ULL;
    const uint32_t d_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t d_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (d_end >= num_deltas) d_end = num_deltas - 1u;

    const uint64_t mask = (bit_width == 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    uint64_t word = 0ULL;
    for (uint32_t d = d_start; d <= d_end; ++d) {
        const uint64_t cur = DevLoadFixedRawU64(data, elem_bytes, d + 1u, is_signed);
        const uint64_t prev = DevLoadFixedRawU64(data, elem_bytes, d, is_signed);
        const uint64_t code = ((cur - prev) - min_delta_u64) & mask;
        const int64_t shift = static_cast<int64_t>(d) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

__global__ void BuildFixedDictLookupKernel(const uint64_t *dict_vals, uint32_t num_dict,
                                           uint64_t *ht_keys, uint32_t *ht_codes) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (i >= num_dict) return;
    const uint64_t v = dict_vals[i];
    if (v == kFixedDictEmptyKey) return;
    uint32_t slot = static_cast<uint32_t>(DevMix64(v)) & (kFixedDictHashCap - 1u);
    for (uint32_t p = 0u; p < kFixedDictHashCap; ++p) {
        const unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long *>(&ht_keys[slot]),
            static_cast<unsigned long long>(kFixedDictEmptyKey),
            static_cast<unsigned long long>(v));
        if (prev == static_cast<unsigned long long>(kFixedDictEmptyKey)) {
            ht_codes[slot] = i;
            return;
        }
        slot = (slot + 1u) & (kFixedDictHashCap - 1u);
    }
}

__global__ void EmitFixedDictValsKernel(const uint64_t *dict_vals, uint32_t num_dict,
                                        uint32_t elem_bytes, uint8_t *out_dict) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (i < num_dict) {
        DevStoreFixedRawU64(out_dict, elem_bytes, i, dict_vals[i]);
    }
}

__global__ void BitpackFixedDictCodesKernel(const uint8_t *data, const uint64_t *valid_bits,
                                            uint32_t row_count, uint32_t elem_bytes,
                                            uint8_t is_signed, uint8_t is_floating,
                                            uint8_t has_null, const uint64_t *ht_keys,
                                            const uint32_t *ht_codes, uint32_t sentinel_code,
                                            uint32_t bit_width, uint32_t num_words,
                                            uint32_t *out_words) {
    const uint32_t w = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (w >= num_words) return;

    const uint64_t bit_lo = static_cast<uint64_t>(w) * 32ULL;
    const uint64_t bit_hi = bit_lo + 31ULL;
    const uint32_t r_start = static_cast<uint32_t>(bit_lo / bit_width);
    uint32_t r_end = static_cast<uint32_t>(bit_hi / bit_width);
    if (r_end >= row_count) r_end = row_count - 1u;

    uint32_t word = 0u;
    for (uint32_t r = r_start; r <= r_end; ++r) {
        uint32_t code = 0u;
        if (!has_null || DevValidBit(valid_bits, r)) {
            const uint64_t v = DevLoadFixedRawU64(data, elem_bytes, r, is_signed && !is_floating);
            if (v == kFixedDictEmptyKey) {
                code = sentinel_code;
            } else {
                uint32_t slot = static_cast<uint32_t>(DevMix64(v)) & (kFixedDictHashCap - 1u);
                for (uint32_t p = 0u; p < kFixedDictHashCap; ++p) {
                    if (ht_keys[slot] == v) {
                        code = ht_codes[slot];
                        break;
                    }
                    slot = (slot + 1u) & (kFixedDictHashCap - 1u);
                }
            }
        }
        const int64_t shift = static_cast<int64_t>(r) * bit_width - static_cast<int64_t>(bit_lo);
        if (shift >= 0) {
            word |= (code << static_cast<uint32_t>(shift));
        } else {
            word |= (code >> static_cast<uint32_t>(-shift));
        }
    }
    out_words[w] = word;
}

} // namespace
} // namespace tenzza::storage::tzdb

extern "C" int32_t tenzza_tzdb_encode_fixed_batch(const TzdbFixedEncodeInput *rgs,
                                                       uint32_t num_rgs,
                                                       uint32_t outer_codec_pref,
                                                       uint32_t io_flags,
                                                       void *stream_opaque,
                                                       uint8_t *dst_buf,
                                                       size_t dst_cap,
                                                       TzdbChunkDesc *out_chunk_descs,
                                                       size_t *out_total_bytes) {
    using namespace tenzza::storage::tzdb;

    if ((io_flags & ~kValidIoFlags) != 0u) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (out_total_bytes) *out_total_bytes = 0u;
    if (num_rgs == 0u) return TENZZA_CODEC_OK;
    if (!rgs || !out_chunk_descs) return TENZZA_CODEC_ERR_INVALID_ARG;

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const uint32_t eb = rgs[i].elem_bytes;
        if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (rgs[i].row_count > 0u && rgs[i].data == nullptr) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (rgs[i].has_null && rgs[i].row_count > 0u && rgs[i].valid_bits == nullptr) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
    }

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TENZZA_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TENZZA_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    const bool src_is_device = (io_flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    auto read_host_u64 = [](const void *data, uint32_t elem_bytes, uint32_t row_idx,
                            bool sign_ext) -> uint64_t {
        const uint8_t *p =
            reinterpret_cast<const uint8_t *>(data) + static_cast<size_t>(row_idx) * elem_bytes;
        if (elem_bytes == 1u) {
            return sign_ext
                       ? static_cast<uint64_t>(static_cast<int64_t>(*reinterpret_cast<const int8_t *>(p)))
                       : static_cast<uint64_t>(p[0]);
        }
        if (elem_bytes == 2u) {
            uint16_t v = 0u;
            std::memcpy(&v, p, 2u);
            return sign_ext
                       ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)))
                       : static_cast<uint64_t>(v);
        }
        if (elem_bytes == 4u) {
            uint32_t v = 0u;
            std::memcpy(&v, p, 4u);
            return sign_ext
                       ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                       : static_cast<uint64_t>(v);
        }
        uint64_t v = 0ULL;
        std::memcpy(&v, p, 8u);
        return v;
    };

    // Step 1A: Coalesce all host-resident RG inputs into ONE contiguous device arena (single H2D).
    std::vector<const uint8_t *> d_data_ptrs(num_rgs, nullptr);
    std::vector<const uint64_t *> d_valid_ptrs(num_rgs, nullptr);
    std::vector<size_t> in_offsets(num_rgs, 0u);
    std::vector<size_t> valid_word_offsets(num_rgs, 0u);
    size_t total_in_bytes = 0u;
    size_t total_valid_words = 0u;

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        if (rg.row_count == 0u) continue;
        if (src_is_device) {
            d_data_ptrs[i] = reinterpret_cast<const uint8_t *>(rg.data);
            d_valid_ptrs[i] = rg.has_null ? rg.valid_bits : nullptr;
        } else {
            in_offsets[i] = total_in_bytes;
            total_in_bytes += AlignUp64(static_cast<size_t>(rg.row_count) * rg.elem_bytes);
            if (rg.has_null) {
                valid_word_offsets[i] = total_valid_words;
                const size_t vwords = static_cast<size_t>(tzdb_valid_bitmask_bytes(rg.row_count)) / 8u;
                total_valid_words += (vwords + 7u) & ~static_cast<size_t>(7u);
            }
        }
    }

    if (!src_is_device) {
        if (total_in_bytes > 0u) {
            if (!ws.d_in.Ensure(total_in_bytes)) return TENZZA_CODEC_ERR_DEVICE;
            if (total_in_bytes <= kMaxPinnedStageBytes && ws.h_pinned_in.Ensure(total_in_bytes)) {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u) continue;
                    const size_t db = static_cast<size_t>(rgs[i].row_count) * rgs[i].elem_bytes;
                    std::memcpy(ws.h_pinned_in.ptr + in_offsets[i], rgs[i].data, db);
                }
                if (hipMemcpyAsync(ws.d_in.ptr, ws.h_pinned_in.ptr, total_in_bytes,
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TENZZA_CODEC_ERR_DEVICE;
                }
            } else {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u) continue;
                    const size_t db = static_cast<size_t>(rgs[i].row_count) * rgs[i].elem_bytes;
                    if (hipMemcpyAsync(ws.d_in.ptr + in_offsets[i], rgs[i].data, db,
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return TENZZA_CODEC_ERR_DEVICE;
                    }
                }
            }
            lease.MarkStreamDirty();
            for (uint32_t i = 0u; i < num_rgs; ++i) {
                if (rgs[i].row_count > 0u) {
                    d_data_ptrs[i] = ws.d_in.ptr + in_offsets[i];
                }
            }
        }
        if (total_valid_words > 0u) {
            const size_t total_valid_bytes = total_valid_words * sizeof(uint64_t);
            if (!ws.d_valid.Ensure(total_valid_words)) return TENZZA_CODEC_ERR_DEVICE;
            if (total_valid_bytes <= kMaxPinnedStageBytes &&
                ws.h_pinned_valid.Ensure(total_valid_bytes)) {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u || !rgs[i].has_null) continue;
                    const size_t vb = static_cast<size_t>(tzdb_valid_bitmask_bytes(rgs[i].row_count));
                    std::memcpy(ws.h_pinned_valid.ptr + valid_word_offsets[i] * sizeof(uint64_t),
                                rgs[i].valid_bits, vb);
                }
                if (hipMemcpyAsync(ws.d_valid.ptr, ws.h_pinned_valid.ptr, total_valid_bytes,
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TENZZA_CODEC_ERR_DEVICE;
                }
            } else {
                for (uint32_t i = 0u; i < num_rgs; ++i) {
                    if (rgs[i].row_count == 0u || !rgs[i].has_null) continue;
                    const size_t vb = static_cast<size_t>(tzdb_valid_bitmask_bytes(rgs[i].row_count));
                    if (hipMemcpyAsync(ws.d_valid.ptr + valid_word_offsets[i], rgs[i].valid_bits,
                                       vb, hipMemcpyHostToDevice, stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return TENZZA_CODEC_ERR_DEVICE;
                    }
                }
            }
            lease.MarkStreamDirty();
            for (uint32_t i = 0u; i < num_rgs; ++i) {
                if (rgs[i].row_count > 0u && rgs[i].has_null) {
                    d_valid_ptrs[i] = ws.d_valid.ptr + valid_word_offsets[i];
                }
            }
        }
    }

    // Step 1B: Launch ALL `num_rgs` block-reduced fixed analyses back-to-back with ZERO per-RG syncs!
    const size_t stats_bytes = static_cast<size_t>(num_rgs) * sizeof(FixedRgStatsDev);
    if (!ws.d_stats.Ensure(num_rgs) || !ws.h_pinned.Ensure(stats_bytes)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    auto *h_stats_pinned = reinterpret_cast<FixedRgStatsDev *>(ws.h_pinned.ptr);
    bool any_nonempty_rg = false;
    for (uint32_t i = 0u; i < num_rgs; ++i) {
        FixedRgStatsDev &st = h_stats_pinned[i];
        std::memset(&st, 0, sizeof(st));
        st.min_i64 = INT64_MAX;
        st.max_i64 = INT64_MIN;
        st.min_u64 = UINT64_MAX;
        st.max_u64 = 0ULL;
        st.min_f64 = std::numeric_limits<double>::infinity();
        st.max_f64 = -std::numeric_limits<double>::infinity();
        st.min_delta = INT64_MAX;
        st.max_delta = INT64_MIN;
        st.first_valid_row = UINT32_MAX;
        st.hugeint_fits_i64 = (rgs[i].elem_bytes == 16u) ? 1u : 0u;
        if (rgs[i].row_count > 0u) any_nonempty_rg = true;
    }

    std::vector<bool> ran_const_kernel(num_rgs, false);
    std::vector<FixedRgStatsDev> h_stats(num_rgs);

    if (any_nonempty_rg) {
        if (hipMemcpyAsync(ws.d_stats.ptr, h_stats_pinned, stats_bytes, hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();

        for (uint32_t i = 0u; i < num_rgs; ++i) {
            const TzdbFixedEncodeInput &rg = rgs[i];
            if (rg.row_count == 0u) continue;
            const uint32_t raw_blocks = (rg.row_count + kBlockThreads - 1u) / kBlockThreads;
            const uint32_t analyze_blocks = std::min<uint32_t>(raw_blocks, 256u);
            AnalyzeFixedRgKernel<<<analyze_blocks, kBlockThreads, 0, stream>>>(
                d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                rg.is_floating, rg.has_null, ws.d_stats.ptr + i);
            if ((rg.is_floating || rg.elem_bytes == 16u) && (rg.has_null || src_is_device)) {
                ran_const_kernel[i] = true;
                CheckFixedConstantKernel<<<raw_blocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.has_null,
                    ws.d_stats.ptr + i);
            }
        }
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_stats_pinned, ws.d_stats.ptr, stats_bytes, hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();
        std::memcpy(h_stats.data(), h_stats_pinned, stats_bytes);
    }

    // Step 1C: Populate ZoneMaps, price non-dict inner codecs, and collect DICT_BP candidates.
    struct FixedPlan {
        uint8_t inner_codec = TZDB_INNER_RAW_FIXED;
        uint8_t validity_mode = TZDB_VAL_ALL_VALID;
        uint32_t inner_data_bytes = 0u;
        uint32_t inner_total_bytes = 0u;
        uint32_t bit_width = 0u;
        uint32_t num_runs = 0u;
        uint32_t num_dict = 0u;
        uint32_t sentinel_code = 0u;
        int32_t dict_gpu_slot = -1;
        uint64_t base_val = 0ULL;
        uint64_t first_val = 0ULL;
        uint64_t min_delta = 0ULL;
        uint64_t const_lo = 0ULL;
        uint64_t const_hi = 0ULL;
        std::vector<uint64_t> dict_vals;
    };

    std::vector<FixedPlan> plans(num_rgs);
    std::vector<uint64_t> best_sizes(num_rgs, UINT64_MAX);
    std::vector<uint32_t> dict_cands;
    dict_cands.reserve(num_rgs);

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        TzdbChunkDesc &cd = out_chunk_descs[i];
        std::memset(&cd, 0, sizeof(cd));
        cd.row_start = rg.row_start;
        cd.row_count = rg.row_count;
        cd.zone_map.is_floating = rg.is_floating ? 1u : 0u;
        cd.zone_map.is_unsigned =
            (!rg.is_signed && !rg.is_floating && rg.elem_bytes <= 8u) ? 1u : 0u;

        if (rg.row_count == 0u) {
            plans[i].inner_codec = TZDB_INNER_RAW_FIXED;
            plans[i].validity_mode = TZDB_VAL_ALL_VALID;
            plans[i].inner_data_bytes = sizeof(TzdbInnerRawFixedHeader);
            plans[i].inner_total_bytes = sizeof(TzdbInnerRawFixedHeader);
            best_sizes[i] = sizeof(TzdbInnerRawFixedHeader);
            continue;
        }

        const FixedRgStatsDev &h_st = h_stats[i];
        const size_t data_bytes = static_cast<size_t>(rg.row_count) * rg.elem_bytes;

        cd.zone_map.null_count = h_st.null_count;
        cd.zone_map.bloom64 = h_st.bloom64;
        if (h_st.null_count == rg.row_count || h_st.has_valid == 0u) {
            cd.zone_map.has_min_max = 0u;
            cd.zone_map.distinct_count = 0u;
            plans[i].inner_codec = TZDB_INNER_CONSTANT;
            plans[i].validity_mode = TZDB_VAL_ALL_NULL;
            plans[i].inner_data_bytes = 0u;
            plans[i].inner_total_bytes = 0u;
            best_sizes[i] = 0u;
            continue;
        }

        if (rg.is_floating) {
            if (h_st.has_nan == 0u) {
                cd.zone_map.has_min_max = 1u;
                cd.zone_map.min_f64 = h_st.min_f64;
                cd.zone_map.max_f64 = h_st.max_f64;
            }
        } else if (rg.elem_bytes == 16u) {
            if (h_st.hugeint_fits_i64 != 0u) {
                cd.zone_map.has_min_max = 1u;
                cd.zone_map.min_i64 = h_st.min_i64;
                cd.zone_map.max_i64 = h_st.max_i64;
            }
        } else if (rg.is_signed) {
            cd.zone_map.has_min_max = 1u;
            cd.zone_map.min_i64 = h_st.min_i64;
            cd.zone_map.max_i64 = h_st.max_i64;
        } else {
            cd.zone_map.has_min_max = 1u;
            std::memcpy(&cd.zone_map.min_i64, &h_st.min_u64, 8u);
            std::memcpy(&cd.zone_map.max_i64, &h_st.max_u64, 8u);
        }

        // Exact constant detection without per-column CheckFixedConstantKernel on integer/non-null cols.
        bool is_const = false;
        uint64_t const_lo = 0ULL;
        uint64_t const_hi = 0ULL;
        if (ran_const_kernel[i]) {
            is_const = (h_st.not_constant == 0u);
            const_lo = h_st.const_lo;
            const_hi = h_st.const_hi;
        } else if (!rg.is_floating && rg.elem_bytes <= 8u) {
            is_const =
                rg.is_signed ? (h_st.min_i64 == h_st.max_i64) : (h_st.min_u64 == h_st.max_u64);
            if (is_const) {
                if (!src_is_device) {
                    const_lo = read_host_u64(rg.data, rg.elem_bytes, h_st.first_valid_row, false);
                } else {
                    const uint64_t raw =
                        rg.is_signed ? static_cast<uint64_t>(h_st.min_i64) : h_st.min_u64;
                    const_lo = (rg.elem_bytes == 8u)
                                   ? raw
                                   : (raw & ((1ULL << (rg.elem_bytes * 8u)) - 1ULL));
                }
            }
        } else {
            // Non-null host-resident float/double/hugeint: num_runs == 1 iff all rows bitwise equal.
            is_const = (h_st.num_runs == 1u);
            if (is_const) {
                const uint8_t *p = reinterpret_cast<const uint8_t *>(rg.data);
                if (rg.elem_bytes == 16u) {
                    std::memcpy(&const_lo, p, 8u);
                    std::memcpy(&const_hi, p + 8u, 8u);
                } else {
                    std::memcpy(&const_lo, p, rg.elem_bytes);
                }
            }
        }

        if (is_const) {
            cd.zone_map.distinct_count = 1u;
        }

        const bool rg_has_nulls = (h_st.null_count > 0u);
        plans[i].validity_mode = rg_has_nulls ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;

        uint64_t best_size = UINT64_MAX;
        uint8_t best_codec = TZDB_INNER_RAW_FIXED;

        auto consider = [&](uint8_t codec, uint64_t data_sz) {
            if (data_sz < best_size) {
                best_size = data_sz;
                best_codec = codec;
            }
        };

        // 1) RAW_FIXED baseline
        consider(TZDB_INNER_RAW_FIXED, sizeof(TzdbInnerRawFixedHeader) + data_bytes);

        // 2) CONSTANT
        if (is_const) {
            consider(TZDB_INNER_CONSTANT, (rg.elem_bytes == 16u) ? 16u : 8u);
            plans[i].const_lo = const_lo;
            plans[i].const_hi = const_hi;
        }

        // 3) RLE
        if (h_st.num_runs > 0u) {
            const uint64_t rle_sz =
                sizeof(TzdbInnerRleHeader) +
                tzdb_align_up_u64(static_cast<uint64_t>(h_st.num_runs) * rg.elem_bytes, 4u) +
                static_cast<uint64_t>(h_st.num_runs) * 4ULL;
            consider(TZDB_INNER_RLE, rle_sz);
            plans[i].num_runs = h_st.num_runs;
        }

        // 4) FOR_BP (integer columns elem_bytes <= 8)
        uint32_t for_bw = 0u;
        uint64_t for_base = 0ULL;
        if (!rg.is_floating && rg.elem_bytes <= 8u) {
            uint64_t range = 0ULL;
            if (rg.is_signed) {
                for_base = static_cast<uint64_t>(h_st.min_i64);
                range = static_cast<uint64_t>(h_st.max_i64) - static_cast<uint64_t>(h_st.min_i64);
            } else {
                for_base = h_st.min_u64;
                range = h_st.max_u64 - h_st.min_u64;
            }
            for_bw = tzdb_bits_required_u64(range);
            const uint64_t for_sz = sizeof(TzdbInnerForBpHeader) +
                                    static_cast<uint64_t>(tzdb_bitpack_bytes_u64(rg.row_count, for_bw));
            consider(TZDB_INNER_FOR_BP, for_sz);
        }

        // 5) DELTA_FOR_BP (non-null integer columns elem_bytes <= 8, row_count >= 2)
        uint32_t delta_bw = 0u;
        uint64_t delta_min = 0ULL;
        if (!rg.is_floating && rg.elem_bytes <= 8u && !rg.has_null && !rg_has_nulls &&
            rg.row_count >= 2u && h_st.delta_overflow == 0u && h_st.min_delta <= h_st.max_delta) {
            delta_min = static_cast<uint64_t>(h_st.min_delta);
            const uint64_t drange =
                static_cast<uint64_t>(h_st.max_delta) - static_cast<uint64_t>(h_st.min_delta);
            delta_bw = tzdb_bits_required_u64(drange);
            const uint64_t dsz =
                sizeof(TzdbInnerDeltaForBpHeader) +
                static_cast<uint64_t>(tzdb_bitpack_bytes_u64(rg.row_count - 1u, delta_bw));
            consider(TZDB_INNER_DELTA_FOR_BP, dsz);
        }

        plans[i].inner_codec = best_codec;
        best_sizes[i] = best_size;
        if (best_codec == TZDB_INNER_FOR_BP) {
            plans[i].bit_width = for_bw;
            plans[i].base_val = for_base;
        } else if (best_codec == TZDB_INNER_DELTA_FOR_BP) {
            plans[i].bit_width = delta_bw;
            plans[i].min_delta = delta_min;
            plans[i].first_val =
                !src_is_device ? read_host_u64(rg.data, rg.elem_bytes, 0u, rg.is_signed != 0u)
                               : h_st.first_val;
        }

        // 6) Queue DICT_BP candidate only when a dictionary could strictly beat `best_size`.
        if (!is_const && rg.row_count > 1u && rg.elem_bytes >= 2u && rg.elem_bytes <= 8u) {
            const uint64_t min_dict_sz =
                sizeof(TzdbInnerDictBpHeader) +
                tzdb_align_up_u64(2ULL * rg.elem_bytes, 4u) +
                static_cast<uint64_t>(tzdb_bitpack_bytes_u32(rg.row_count, 1u));
            if (min_dict_sz < best_size) {
                dict_cands.push_back(i);
            }
        }
    }

    // Step 1D: Batched wait-free DICT_BP probe (up to 32768 unique values per column, 1 sync per wave).
    if (!dict_cands.empty()) {
        const bool single_wave = (dict_cands.size() <= kMaxBatchDictSlots);
        for (size_t w_begin = 0u; w_begin < dict_cands.size(); w_begin += kMaxBatchDictSlots) {
            const size_t w_end = std::min<size_t>(w_begin + kMaxBatchDictSlots, dict_cands.size());
            const uint32_t wn = static_cast<uint32_t>(w_end - w_begin);
            const size_t total_ht_slots = static_cast<size_t>(wn) * kFixedDictHashCap;
            const size_t total_val_slots = static_cast<size_t>(wn) * kFixedDictMaxUnique;
            const size_t meta_bytes = static_cast<size_t>(wn) * sizeof(FixedDictMetaDev);

            if (!ws.d_dict_meta.Ensure(wn) || !ws.d_dict_keys.Ensure(total_ht_slots) ||
                !ws.d_dict_codes.Ensure(total_ht_slots) || !ws.d_dict_vals.Ensure(total_val_slots) ||
                !ws.h_pinned.Ensure(meta_bytes)) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
            if (hipMemsetAsync(ws.d_dict_meta.ptr, 0, meta_bytes, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            const uint32_t init_blocks = std::min<uint32_t>(
                static_cast<uint32_t>((total_ht_slots + kBlockThreads - 1u) / kBlockThreads),
                kMaxGridBlocks);
            InitFixedDictKeysKernel<<<init_blocks, kBlockThreads, 0, stream>>>(ws.d_dict_keys.ptr,
                                                                               total_ht_slots);
            lease.MarkStreamDirty();

            for (uint32_t k = 0u; k < wn; ++k) {
                const uint32_t rg_i = dict_cands[w_begin + k];
                const TzdbFixedEncodeInput &rg = rgs[rg_i];
                const uint32_t blocks = (rg.row_count + kBlockThreads - 1u) / kBlockThreads;
                ProbeFixedDictKernel<<<blocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[rg_i], d_valid_ptrs[rg_i], rg.row_count, rg.elem_bytes,
                    rg.is_signed, rg.is_floating, rg.has_null, ws.d_dict_meta.ptr + k,
                    ws.d_dict_keys.ptr + static_cast<size_t>(k) * kFixedDictHashCap,
                    ws.d_dict_codes.ptr + static_cast<size_t>(k) * kFixedDictHashCap,
                    ws.d_dict_vals.ptr + static_cast<size_t>(k) * kFixedDictMaxUnique);
            }
            auto *h_dm_pinned = reinterpret_cast<FixedDictMetaDev *>(ws.h_pinned.ptr);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_dm_pinned, ws.d_dict_meta.ptr, meta_bytes, hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            lease.ClearStreamDirty();

            bool need_wave_d2h_sync = false;
            for (uint32_t k = 0u; k < wn; ++k) {
                const uint32_t rg_i = dict_cands[w_begin + k];
                const TzdbFixedEncodeInput &rg = rgs[rg_i];
                const FixedDictMetaDev &dm = h_dm_pinned[k];
                if (dm.dict_overflow == 0u && dm.dict_unique > 0u) {
                    out_chunk_descs[rg_i].zone_map.distinct_count = dm.dict_unique;
                }
                if (dm.dict_overflow == 0u && dm.dict_unique > 1u &&
                    dm.dict_unique <= kFixedDictMaxUnique) {
                    const uint32_t dict_bw = tzdb_bits_required_u64(dm.dict_unique - 1u);
                    const uint64_t dsz =
                        sizeof(TzdbInnerDictBpHeader) +
                        tzdb_align_up_u64(static_cast<uint64_t>(dm.dict_unique) * rg.elem_bytes, 4u) +
                        static_cast<uint64_t>(tzdb_bitpack_bytes_u32(rg.row_count, dict_bw));
                    if (dsz < best_sizes[rg_i]) {
                        best_sizes[rg_i] = dsz;
                        plans[rg_i].inner_codec = TZDB_INNER_DICT_BP;
                        plans[rg_i].num_dict = dm.dict_unique;
                        plans[rg_i].bit_width = dict_bw;
                        plans[rg_i].sentinel_code = dm.sentinel_code;
                        if (single_wave) {
                            plans[rg_i].dict_gpu_slot = static_cast<int32_t>(k);
                        } else {
                            plans[rg_i].dict_gpu_slot = -1;
                            plans[rg_i].dict_vals.resize(dm.dict_unique);
                            if (hipMemcpyAsync(
                                    plans[rg_i].dict_vals.data(),
                                    ws.d_dict_vals.ptr +
                                        static_cast<size_t>(k) * kFixedDictMaxUnique,
                                    static_cast<size_t>(dm.dict_unique) * sizeof(uint64_t),
                                    hipMemcpyDeviceToHost, stream) != hipSuccess) {
                                (void)hipGetLastError();
                                return TENZZA_CODEC_ERR_DEVICE;
                            }
                            need_wave_d2h_sync = true;
                        }
                    }
                }
            }
            if (need_wave_d2h_sync) {
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TENZZA_CODEC_ERR_DEVICE;
                }
            }
        }
    }

    // Finalize inner buffer layout and pre-size Step 2 workspace scratch once (zero reallocs mid-loop).
    size_t total_inner_alloc = 0u;
    std::vector<OuterChunkSlice> outer_slices(num_rgs);
    uint32_t max_rle_rows = 0u;
    uint32_t max_rle_runs = 0u;
    bool any_dict_rebuild = false;
    uint32_t hdr_count = 0u;

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        FixedPlan &pl = plans[i];
        if (pl.validity_mode == TZDB_VAL_ALL_NULL) {
            pl.inner_data_bytes = 0u;
            pl.inner_total_bytes = 0u;
        } else {
            const uint32_t data_sz = static_cast<uint32_t>(best_sizes[i]);
            const uint32_t tail_valid_bytes =
                (pl.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(rg.row_count) : 0u;
            pl.inner_data_bytes = data_sz;
            pl.inner_total_bytes = (pl.validity_mode == TZDB_VAL_BITMASK)
                                       ? (tzdb_align_up_u32(data_sz, 8u) + tail_valid_bytes)
                                       : data_sz;
            ++hdr_count;
            if (pl.inner_codec == TZDB_INNER_RLE) {
                if (rg.row_count > max_rle_rows) max_rle_rows = rg.row_count;
                if (pl.num_runs > max_rle_runs) max_rle_runs = pl.num_runs;
            } else if (pl.inner_codec == TZDB_INNER_DICT_BP && pl.dict_gpu_slot < 0) {
                any_dict_rebuild = true;
            }
        }
        outer_slices[i] = OuterChunkSlice{total_inner_alloc, pl.inner_total_bytes, pl.inner_codec};
        total_inner_alloc += AlignUp64(pl.inner_total_bytes);
    }

    // Step 2: Emit all inner payloads into reusable device buffer `ws.d_inner` with ZERO per-RG syncs.
    if (total_inner_alloc > 0u) {
        if (!ws.d_inner.Ensure(total_inner_alloc) ||
            hipMemsetAsync(ws.d_inner.ptr, 0, total_inner_alloc, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.MarkStreamDirty();
    }
    if (max_rle_rows > 0u) {
        if (!ws.d_tmp_u32_a.Ensure(max_rle_rows) || !ws.d_tmp_u32_b.Ensure(max_rle_rows) ||
            !ws.d_tmp_u32_c.Ensure(max_rle_runs) ||
            !ws.d_scan_u32.Ensure(ComputeScanScratchElems(max_rle_rows))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }
    if (any_dict_rebuild) {
        if (!ws.d_dict_keys.Ensure(kFixedDictHashCap) ||
            !ws.d_dict_codes.Ensure(kFixedDictHashCap) ||
            !ws.d_dict_vals.Ensure(kFixedDictMaxUnique)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }

    // Batch ALL inner headers (<= 32B each) into ONE H2D + ONE ScatterCopyRegionsKernel!
    // Uses `ws.h_pinned_valid` + `ws.d_hdr_stage` (disjoint from Step 3's `ws.h_pinned`/`ws.d_copy_regs`).
    if (hdr_count > 0u) {
        const size_t regs_bytes = AlignUp64(static_cast<size_t>(hdr_count) * sizeof(CopyRegionDesc));
        const size_t hdrs_bytes = static_cast<size_t>(hdr_count) * 32u;
        const size_t stage_bytes = regs_bytes + hdrs_bytes;
        if (!ws.h_pinned_valid.Ensure(stage_bytes) || !ws.d_hdr_stage.Ensure(stage_bytes)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        auto *h_hdr_regs = reinterpret_cast<CopyRegionDesc *>(ws.h_pinned_valid.ptr);
        uint8_t *h_hdr_data = ws.h_pinned_valid.ptr + regs_bytes;
        uint32_t hi = 0u;
        for (uint32_t i = 0u; i < num_rgs; ++i) {
            const TzdbFixedEncodeInput &rg = rgs[i];
            const FixedPlan &pl = plans[i];
            if (pl.validity_mode == TZDB_VAL_ALL_NULL) continue;

            uint8_t *h_dst = h_hdr_data + static_cast<size_t>(hi) * 32u;
            uint32_t hlen = 0u;
            if (pl.inner_codec == TZDB_INNER_CONSTANT) {
                uint64_t buf[2] = {pl.const_lo, pl.const_hi};
                hlen = (rg.elem_bytes == 16u) ? 16u : 8u;
                std::memcpy(h_dst, buf, hlen);
            } else if (pl.inner_codec == TZDB_INNER_RAW_FIXED) {
                TzdbInnerRawFixedHeader hdr{rg.row_count, rg.elem_bytes, rg.is_signed ? 0u : 1u, 0u};
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_RLE) {
                TzdbInnerRleHeader hdr{pl.num_runs, rg.elem_bytes, rg.row_count, 0u};
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_FOR_BP) {
                TzdbInnerForBpHeader hdr{};
                std::memcpy(&hdr.base_val, &pl.base_val, 8u);
                hdr.bit_width = pl.bit_width;
                hdr.num_rows = rg.row_count;
                hdr.elem_bytes = rg.elem_bytes;
                hdr.flags = rg.is_signed ? 0u : 1u;
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
                TzdbInnerDeltaForBpHeader hdr{};
                std::memcpy(&hdr.first_val, &pl.first_val, 8u);
                std::memcpy(&hdr.min_delta, &pl.min_delta, 8u);
                hdr.bit_width = pl.bit_width;
                hdr.num_rows = rg.row_count;
                hdr.elem_bytes = rg.elem_bytes;
                hdr.flags = rg.is_signed ? 0u : 1u;
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            } else if (pl.inner_codec == TZDB_INNER_DICT_BP) {
                TzdbInnerDictBpHeader hdr{pl.num_dict, rg.elem_bytes, pl.bit_width, rg.row_count,
                                          rg.is_signed ? 0u : 1u, 0u};
                hlen = sizeof(hdr);
                std::memcpy(h_dst, &hdr, hlen);
            }
            h_hdr_regs[hi] = CopyRegionDesc{static_cast<uint64_t>(hi) * 32ULL,
                                            outer_slices[i].inner_offset, hlen, 0u};
            ++hi;
        }
        if (hipMemcpyAsync(ws.d_hdr_stage.ptr, ws.h_pinned_valid.ptr, stage_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        const uint32_t gblocks = std::min<uint32_t>(hdr_count, kMaxGridBlocks);
        LaunchScatterCopyRegions(
            gblocks, reinterpret_cast<const CopyRegionDesc *>(ws.d_hdr_stage.ptr), hdr_count,
            ws.d_hdr_stage.ptr + regs_bytes, ws.d_inner.ptr, stream);
        if (hipGetLastError() != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const TzdbFixedEncodeInput &rg = rgs[i];
        const FixedPlan &pl = plans[i];
        TzdbChunkDesc &cd = out_chunk_descs[i];
        cd.inner_codec = pl.inner_codec;
        cd.validity_mode = pl.validity_mode;
        cd.uncompressed_bytes = pl.inner_total_bytes;
        cd.extra_u32_1 = rg.elem_bytes;

        if (pl.validity_mode == TZDB_VAL_ALL_NULL) {
            cd.extra_u32_0 = 0u;
            continue;
        }

        uint8_t *d_out = ws.d_inner.ptr + outer_slices[i].inner_offset;
        const uint32_t blocks = (rg.row_count + kBlockThreads - 1u) / kBlockThreads;

        if (pl.inner_codec == TZDB_INNER_CONSTANT) {
            cd.extra_u32_0 = 0u;
        } else if (pl.inner_codec == TZDB_INNER_RAW_FIXED) {
            cd.extra_u32_0 = 0u;
            if (rg.row_count > 0u) {
                const size_t data_bytes = static_cast<size_t>(rg.row_count) * rg.elem_bytes;
                if (hipMemcpyAsync(d_out + sizeof(TzdbInnerRawFixedHeader), d_data_ptrs[i],
                                   data_bytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TENZZA_CODEC_ERR_DEVICE;
                }
            }
        } else if (pl.inner_codec == TZDB_INNER_RLE) {
            cd.extra_u32_0 = pl.num_runs;
            const uint32_t vals_padded = tzdb_align_up_u32(pl.num_runs * rg.elem_bytes, 4u);
            MarkFixedRunStartsKernel<<<blocks, kBlockThreads, 0, stream>>>(
                d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.has_null,
                ws.d_tmp_u32_a.ptr);
            if (hipGetLastError() != hipSuccess ||
                !RunGpuInclusiveScanAsync<uint32_t>(ws.d_tmp_u32_a.ptr, ws.d_tmp_u32_b.ptr,
                                                    rg.row_count, ws.d_scan_u32, stream)) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            ScatterFixedRunStartsKernel<<<blocks, kBlockThreads, 0, stream>>>(
                ws.d_tmp_u32_a.ptr, ws.d_tmp_u32_b.ptr, rg.row_count, ws.d_tmp_u32_c.ptr);
            const uint32_t rblocks = (pl.num_runs + kBlockThreads - 1u) / kBlockThreads;
            EmitFixedRleKernel<<<rblocks, kBlockThreads, 0, stream>>>(
                d_data_ptrs[i], d_valid_ptrs[i], ws.d_tmp_u32_c.ptr, pl.num_runs, rg.row_count,
                rg.elem_bytes, rg.has_null, d_out + sizeof(TzdbInnerRleHeader),
                reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerRleHeader) + vals_padded));
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else if (pl.inner_codec == TZDB_INNER_FOR_BP) {
            cd.extra_u32_0 = pl.bit_width;
            if (pl.bit_width > 0u && pl.bit_width <= 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u32(rg.row_count, pl.bit_width) / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackForU32Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                    rg.has_null, pl.base_val, pl.bit_width, nwords,
                    reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerForBpHeader)));
            } else if (pl.bit_width > 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u64(rg.row_count, pl.bit_width) / 8u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackForU64Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                    rg.has_null, pl.base_val, pl.bit_width, nwords,
                    reinterpret_cast<uint64_t *>(d_out + sizeof(TzdbInnerForBpHeader)));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else if (pl.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
            cd.extra_u32_0 = pl.bit_width;
            const uint32_t ndeltas = rg.row_count - 1u;
            if (pl.bit_width > 0u && pl.bit_width <= 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u32(ndeltas, pl.bit_width) / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackDeltaForU32Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], ndeltas, rg.elem_bytes, rg.is_signed, pl.min_delta,
                    pl.bit_width, nwords,
                    reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerDeltaForBpHeader)));
            } else if (pl.bit_width > 32u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u64(ndeltas, pl.bit_width) / 8u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackDeltaForU64Kernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], ndeltas, rg.elem_bytes, rg.is_signed, pl.min_delta,
                    pl.bit_width, nwords,
                    reinterpret_cast<uint64_t *>(d_out + sizeof(TzdbInnerDeltaForBpHeader)));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else if (pl.inner_codec == TZDB_INNER_DICT_BP) {
            cd.extra_u32_0 = pl.num_dict;
            const uint32_t dict_padded = tzdb_align_up_u32(pl.num_dict * rg.elem_bytes, 4u);
            const uint32_t dblocks = (pl.num_dict + kBlockThreads - 1u) / kBlockThreads;
            const uint64_t *ht_keys_ptr = nullptr;
            const uint32_t *ht_codes_ptr = nullptr;
            const uint64_t *dict_vals_ptr = nullptr;

            if (pl.dict_gpu_slot >= 0) {
                const size_t s = static_cast<size_t>(pl.dict_gpu_slot);
                ht_keys_ptr = ws.d_dict_keys.ptr + s * kFixedDictHashCap;
                ht_codes_ptr = ws.d_dict_codes.ptr + s * kFixedDictHashCap;
                dict_vals_ptr = ws.d_dict_vals.ptr + s * kFixedDictMaxUnique;
            } else {
                if (hipMemcpyAsync(ws.d_dict_vals.ptr, pl.dict_vals.data(),
                                   static_cast<size_t>(pl.num_dict) * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return TENZZA_CODEC_ERR_DEVICE;
                }
                const uint32_t init_blocks =
                    (kFixedDictHashCap + kBlockThreads - 1u) / kBlockThreads;
                InitFixedDictKeysKernel<<<init_blocks, kBlockThreads, 0, stream>>>(
                    ws.d_dict_keys.ptr, kFixedDictHashCap);
                BuildFixedDictLookupKernel<<<dblocks, kBlockThreads, 0, stream>>>(
                    ws.d_dict_vals.ptr, pl.num_dict, ws.d_dict_keys.ptr, ws.d_dict_codes.ptr);
                ht_keys_ptr = ws.d_dict_keys.ptr;
                ht_codes_ptr = ws.d_dict_codes.ptr;
                dict_vals_ptr = ws.d_dict_vals.ptr;
            }

            EmitFixedDictValsKernel<<<dblocks, kBlockThreads, 0, stream>>>(
                dict_vals_ptr, pl.num_dict, rg.elem_bytes, d_out + sizeof(TzdbInnerDictBpHeader));
            if (pl.bit_width > 0u) {
                const uint32_t nwords = tzdb_bitpack_bytes_u32(rg.row_count, pl.bit_width) / 4u;
                const uint32_t wblocks = (nwords + kBlockThreads - 1u) / kBlockThreads;
                BitpackFixedDictCodesKernel<<<wblocks, kBlockThreads, 0, stream>>>(
                    d_data_ptrs[i], d_valid_ptrs[i], rg.row_count, rg.elem_bytes, rg.is_signed,
                    rg.is_floating, rg.has_null, ht_keys_ptr, ht_codes_ptr, pl.sentinel_code,
                    pl.bit_width, nwords,
                    reinterpret_cast<uint32_t *>(d_out + sizeof(TzdbInnerDictBpHeader) + dict_padded));
            }
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }

        // Append 8-byte-aligned validity bitmask if needed.
        if (pl.validity_mode == TZDB_VAL_BITMASK) {
            const uint32_t voff = tzdb_align_up_u32(pl.inner_data_bytes, 8u);
            const uint32_t vbytes = tzdb_valid_bitmask_bytes(rg.row_count);
            if (hipMemcpyAsync(d_out + voff, d_valid_ptrs[i], vbytes, hipMemcpyDeviceToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
    }

    // Step 3: Outer 16 KiB micro-block compression across all RGs in the batch (same stream, no extra sync).
    std::vector<uint8_t> h_encoded;
    std::vector<OuterChunkResult> outer_res;
    const int32_t outer_rc = CompressOuterChunksFromDevice(
        ws.d_inner.ptr, total_inner_alloc, outer_slices, outer_codec_pref, stream, ws, h_encoded,
        outer_res);
    if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
    lease.ClearStreamDirty();

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        out_chunk_descs[i].outer_codec = outer_res[i].outer_codec;
        out_chunk_descs[i].compressed_bytes = outer_res[i].compressed_bytes;
        out_chunk_descs[i].file_offset = outer_res[i].dst_offset;
    }

    if (out_total_bytes) *out_total_bytes = h_encoded.size();
    if (h_encoded.size() > 0u) {
        if (dst_buf == nullptr || dst_cap < h_encoded.size()) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (dst_is_device) {
            if (hipMemcpyAsync(dst_buf, h_encoded.data(), h_encoded.size(), hipMemcpyHostToDevice,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        } else {
            std::memcpy(dst_buf, h_encoded.data(), h_encoded.size());
        }
    }
    return TENZZA_CODEC_OK;
}
