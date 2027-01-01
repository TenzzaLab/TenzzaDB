// SPDX-License-Identifier: Apache-2.0
// GPU `.tzdb` (`TZDB0001`) batched & zero-per-wave-sync async fixed-width column decoder.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/tzdb_codec_internal.hpp"

namespace tenzza::storage::tzdb {
namespace {

// ============================================================================
// Batched Multi-RG GPU Fixed-Width Inner Decode Kernels (Wave32/Wave64 Safe)
// ============================================================================

__device__ __forceinline__ void DevFindFixedJobTile(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                    uint32_t tile_id, uint32_t &out_job_idx,
                                                    uint32_t &out_local_tile) {
    uint32_t lo = 0u;
    uint32_t hi = num_jobs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (jobs[mid].tile_end <= tile_id) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    out_job_idx = lo;
    const uint32_t prev = (lo == 0u) ? 0u : jobs[lo - 1u].tile_end;
    out_local_tile = tile_id - prev;
}

__global__ void BatchWriteValidityBitsKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                             uint32_t total_tiles, const uint8_t *inner_base,
                                             uint64_t *dst_valid_bits) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (!dst_valid_bits) return;

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
        }
        __syncthreads();

        const FixedBatchJob job = jobs[s_job_idx];
        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        if (r_begin >= job.row_count) continue;
        const uint32_t r_end =
            (r_begin + kDecodeTileRows < job.row_count) ? (r_begin + kDecodeTileRows) : job.row_count;
        const uint8_t vmode = static_cast<uint8_t>(job.aux0);
        const uint8_t *src_vbytes =
            (vmode == TZDB_VAL_BITMASK && job.vbytes > 0u)
                ? (inner_base + job.in_off + (job.in_len - job.vbytes))
                : nullptr;

        if ((job.dst_row_offset & 63ULL) == 0ULL) {
            const uint32_t w_begin = r_begin >> 6u;
            const uint32_t w_full_end = r_end >> 6u;
            const uint32_t n_words = w_full_end - w_begin;
            if (tid < n_words) {
                const uint32_t w = w_begin + tid;
                const uint64_t dst_w = (job.dst_row_offset >> 6u) + static_cast<uint64_t>(w);
                if (vmode == TZDB_VAL_ALL_VALID) {
                    dst_valid_bits[dst_w] = 0xFFFFFFFFFFFFFFFFULL;
                } else if (vmode == TZDB_VAL_ALL_NULL) {
                    dst_valid_bits[dst_w] = 0ULL;
                } else if (src_vbytes != nullptr) {
                    dst_valid_bits[dst_w] = DevReadU64Le(src_vbytes + (static_cast<size_t>(w) << 3u));
                }
            }
            const uint32_t tail_start = w_full_end << 6u;
            if (tail_start + tid < r_end) {
                const uint32_t r = tail_start + tid;
                const uint64_t gr = job.dst_row_offset + static_cast<uint64_t>(r);
                auto *u32_dst = reinterpret_cast<unsigned int *>(dst_valid_bits);
                const uint32_t w32 = static_cast<uint32_t>(gr >> 5u);
                const unsigned int mask = 1u << static_cast<uint32_t>(gr & 31ULL);
                bool is_valid = true;
                if (vmode == TZDB_VAL_ALL_NULL) {
                    is_valid = false;
                } else if (vmode == TZDB_VAL_BITMASK && src_vbytes != nullptr) {
                    is_valid = DevValidBitBytes(src_vbytes, r);
                }
                if (is_valid) {
                    (void)atomicOr(u32_dst + w32, mask);
                } else {
                    (void)atomicAnd(u32_dst + w32, ~mask);
                }
            }
        } else {
            auto *u32_dst = reinterpret_cast<unsigned int *>(dst_valid_bits);
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                const uint64_t gr = job.dst_row_offset + static_cast<uint64_t>(r);
                const uint32_t w32 = static_cast<uint32_t>(gr >> 5u);
                const unsigned int mask = 1u << static_cast<uint32_t>(gr & 31ULL);
                bool is_valid = true;
                if (vmode == TZDB_VAL_ALL_NULL) {
                    is_valid = false;
                } else if (vmode == TZDB_VAL_BITMASK && src_vbytes != nullptr) {
                    is_valid = DevValidBitBytes(src_vbytes, r);
                }
                if (is_valid) {
                    (void)atomicOr(u32_dst + w32, mask);
                } else {
                    (void)atomicAnd(u32_dst + w32, ~mask);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedConstKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                            uint32_t total_tiles, const uint8_t *inner_base,
                                            uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint64_t s_val_lo;
    __shared__ uint64_t s_val_hi;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.aux0 == TZDB_VAL_ALL_NULL) {
                s_val_lo = 0ULL;
                s_val_hi = 0ULL;
            } else {
                const uint32_t need = (job.elem_bytes == 16u) ? 16u : 8u;
                if (job.in_len < need + job.vbytes) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    const uint8_t *d_in = inner_base + job.in_off;
                    s_val_lo = DevReadU64Le(d_in);
                    s_val_hi = (job.elem_bytes == 16u) ? DevReadU64Le(d_in + 8u) : 0ULL;
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint64_t vlo = s_val_lo;
            const uint64_t vhi = s_val_hi;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                uint8_t *p = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                if (eb == 16u) {
                    __builtin_memcpy(p, &vlo, 8u);
                    __builtin_memcpy(p + 8u, &vhi, 8u);
                } else {
                    __builtin_memcpy(p, &vlo, eb);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedRawKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                          uint32_t total_tiles, const uint8_t *inner_base,
                                          uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerRawFixedHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerRawFixedHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) +
                                      static_cast<uint64_t>(job.row_count) * job.elem_bytes;
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    need + static_cast<uint64_t>(job.vbytes) > static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint32_t eb = job.elem_bytes;
            const uint8_t *src =
                inner_base + job.in_off + sizeof(TzdbInnerRawFixedHeader) +
                static_cast<uint64_t>(r_begin) * eb;
            uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r_begin)) * eb;
            const uint32_t copy_bytes = (r_end - r_begin) * eb;
            if (copy_bytes >= 16u &&
                ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3u) ==
                    0u) {
                const uint32_t words = copy_bytes >> 2u;
                const uint32_t *s32 = reinterpret_cast<const uint32_t *>(src);
                uint32_t *d32 = reinterpret_cast<uint32_t *>(dst);
                for (uint32_t w = tid; w < words; w += kBlockThreads) {
                    d32[w] = s32[w];
                }
                const uint32_t tail = words << 2u;
                for (uint32_t b = tail + tid; b < copy_bytes; b += kBlockThreads) {
                    dst[b] = src[b];
                }
            } else {
                for (uint32_t b = tid; b < copy_bytes; b += kBlockThreads) {
                    dst[b] = src[b];
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchFixedRlePrefixSumKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                             const uint8_t *inner_base, uint32_t *d_rle_ends,
                                             uint32_t *d_err) {
    __shared__ uint64_t s_tile[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ uint32_t s_num_runs;
    __shared__ uint32_t s_lens_off;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const FixedBatchJob job = jobs[j];
        if (tid == 0u) {
            s_bad = 0u;
            s_num_runs = 0u;
            s_lens_off = 0u;
            if (job.in_len < sizeof(TzdbInnerRleHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerRleHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t vals_raw =
                    static_cast<uint64_t>(hdr.num_runs) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t vals_padded = (vals_raw + 3ULL) & ~3ULL;
                const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vals_padded +
                                      static_cast<uint64_t>(hdr.num_runs) * 4ULL;
                if (hdr.num_runs == 0u || hdr.num_runs > job.aux1 ||
                    hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    need + static_cast<uint64_t>(job.vbytes) > static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_num_runs = hdr.num_runs;
                    s_lens_off = static_cast<uint32_t>(sizeof(hdr) + vals_padded);
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const uint32_t num_runs = s_num_runs;
        const uint8_t *lens_bytes = inner_base + job.in_off + s_lens_off;
        uint32_t *out_ends = d_rle_ends + job.aux0;
        uint64_t carry = 0ULL;
        const uint64_t row_count_u64 = static_cast<uint64_t>(job.row_count);

        for (uint32_t base = 0u; base < num_runs; base += kDecodeTileRows) {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t idx = base + local;
                uint32_t v = 0u;
                if (idx < num_runs) {
                    v = DevReadU32Le(lens_bytes + static_cast<size_t>(idx) * 4u);
                    if (v == 0u || v > job.row_count) {
                        (void)atomicExch(d_err, 1u);
                        v = 0u;
                    }
                }
                s_tile[local] = static_cast<uint64_t>(v);
            }
            __syncthreads();

            const uint32_t b4 = tid * 4u;
            const uint64_t v0 = s_tile[b4 + 0u];
            const uint64_t v1 = v0 + s_tile[b4 + 1u];
            const uint64_t v2 = v1 + s_tile[b4 + 2u];
            const uint64_t v3 = v2 + s_tile[b4 + 3u];

            uint64_t tile_total = 0ULL;
            const uint64_t t_inc = DevBlockInclusiveScan256<uint64_t>(v3, tid, s_scan, &tile_total);
            const uint64_t t_exc = carry + (t_inc - v3);

            s_tile[b4 + 0u] = t_exc + v0;
            s_tile[b4 + 1u] = t_exc + v1;
            s_tile[b4 + 2u] = t_exc + v2;
            s_tile[b4 + 3u] = t_exc + v3;
            __syncthreads();

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t idx = base + local;
                if (idx < num_runs) {
                    const uint64_t end64 = s_tile[local];
                    if (end64 > row_count_u64) {
                        (void)atomicExch(d_err, 1u);
                        out_ends[idx] = job.row_count;
                    } else {
                        out_ends[idx] = static_cast<uint32_t>(end64);
                    }
                }
            }
            __syncthreads();
            carry += tile_total;
        }
        if (tid == 0u && carry != row_count_u64) {
            (void)atomicExch(d_err, 1u);
        }
    }
}

__global__ void BatchDecodeFixedRleKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                          uint32_t total_tiles, const uint8_t *inner_base,
                                          const uint32_t *d_rle_ends, uint8_t *dst_vals) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_num_runs;
    __shared__ uint32_t s_run_lo;
    __shared__ uint32_t s_run_hi;
    __shared__ uint32_t s_ends[kBlockThreads];
    __shared__ uint8_t s_const_val[16];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_num_runs = 0u;
            if (job.in_len >= sizeof(TzdbInnerRleHeader) + job.vbytes) {
                TzdbInnerRleHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t vals_raw =
                    static_cast<uint64_t>(hdr.num_runs) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t vals_padded = (vals_raw + 3ULL) & ~3ULL;
                const uint64_t need = static_cast<uint64_t>(sizeof(hdr)) + vals_padded +
                                      static_cast<uint64_t>(hdr.num_runs) * 4ULL;
                if (hdr.num_runs > 0u && hdr.num_runs <= job.aux1 &&
                    hdr.num_rows == job.row_count && hdr.elem_bytes == job.elem_bytes &&
                    need + static_cast<uint64_t>(job.vbytes) <= static_cast<uint64_t>(job.in_len)) {
                    s_num_runs = hdr.num_runs;
                }
            }
        }
        __syncthreads();
        const uint32_t num_runs = s_num_runs;
        if (num_runs == 0u) continue;

        const FixedBatchJob job = jobs[s_job_idx];
        const uint32_t r_begin = s_local_tile * kDecodeTileRows;
        const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                   ? (r_begin + kDecodeTileRows)
                                   : job.row_count;
        const uint32_t *run_ends = d_rle_ends + job.aux0;
        const uint8_t *run_vals = inner_base + job.in_off + sizeof(TzdbInnerRleHeader);
        const uint32_t eb = job.elem_bytes;

        if (tid == 0u) {
            uint32_t lo = 0u, hi = num_runs;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (run_ends[mid] <= r_begin) lo = mid + 1u;
                else hi = mid;
            }
            s_run_lo = (lo < num_runs) ? lo : (num_runs - 1u);
        }
        if (tid == 1u) {
            const uint32_t r_last = r_end - 1u;
            uint32_t lo = 0u, hi = num_runs;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (run_ends[mid] <= r_last) lo = mid + 1u;
                else hi = mid;
            }
            s_run_hi = (lo < num_runs) ? lo : (num_runs - 1u);
        }
        __syncthreads();

        const uint32_t run_lo = s_run_lo;
        const uint32_t run_hi = (s_run_hi >= run_lo) ? s_run_hi : run_lo;

        if (run_lo == run_hi) {
            if (tid < eb) {
                s_const_val[tid] = run_vals[static_cast<uint64_t>(run_lo) * eb + tid];
            }
            __syncthreads();
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                DevCopyElem(dst, s_const_val, eb);
            }
        } else {
            const uint32_t span = run_hi - run_lo + 1u;
            if (span <= kBlockThreads) {
                if (tid < span) {
                    s_ends[tid] = run_ends[run_lo + tid];
                }
                __syncthreads();
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint32_t lo = 0u, hi = span;
                    while (lo < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (s_ends[mid] <= r) lo = mid + 1u;
                        else hi = mid;
                    }
                    const uint32_t run_idx = run_lo + ((lo < span) ? lo : (span - 1u));
                    const uint8_t *src = run_vals + static_cast<uint64_t>(run_idx) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            } else {
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint32_t lo = run_lo, hi = run_hi + 1u;
                    while (lo < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (run_ends[mid] <= r) lo = mid + 1u;
                        else hi = mid;
                    }
                    const uint32_t run_idx = (lo <= run_hi) ? lo : run_hi;
                    const uint8_t *src = run_vals + static_cast<uint64_t>(run_idx) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedForBpKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                            uint32_t total_tiles, const uint8_t *inner_base,
                                            uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint64_t s_base_val;
    __shared__ uint32_t s_bit_width;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerForBpHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerForBpHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint32_t pbytes = DevBitpackBytesU64(job.row_count, hdr.bit_width);
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    hdr.bit_width > 64u ||
                    static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(pbytes) +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    uint64_t bv = 0ULL;
                    __builtin_memcpy(&bv, &hdr.base_val, 8u);
                    s_base_val = bv;
                    s_bit_width = hdr.bit_width;
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint8_t *packed = inner_base + job.in_off + sizeof(TzdbInnerForBpHeader);
            const uint64_t base_val = s_base_val;
            const uint32_t bw = s_bit_width;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                const uint64_t val = base_val + DevUnpackU64(packed, r, bw);
                uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                __builtin_memcpy(dst, &val, eb);
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedDeltaForBpKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                 const uint8_t *inner_base, uint8_t *dst_vals,
                                                 uint32_t *d_err) {
    __shared__ uint64_t s_tile[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ uint64_t s_first_val;
    __shared__ uint64_t s_min_delta;
    __shared__ uint32_t s_bit_width;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const FixedBatchJob job = jobs[j];
        if (tid == 0u) {
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerDeltaForBpHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerDeltaForBpHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint32_t ndeltas = (job.row_count > 1u) ? (job.row_count - 1u) : 0u;
                const uint32_t pbytes = DevBitpackBytesU64(ndeltas, hdr.bit_width);
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    hdr.bit_width > 64u ||
                    static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(pbytes) +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    uint64_t fv = 0ULL, md = 0ULL;
                    __builtin_memcpy(&fv, &hdr.first_val, 8u);
                    __builtin_memcpy(&md, &hdr.min_delta, 8u);
                    s_first_val = fv;
                    s_min_delta = md;
                    s_bit_width = hdr.bit_width;
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const uint8_t *packed = inner_base + job.in_off + sizeof(TzdbInnerDeltaForBpHeader);
        const uint64_t first_val = s_first_val;
        const uint64_t min_delta = s_min_delta;
        const uint32_t bw = s_bit_width;
        const uint32_t eb = job.elem_bytes;
        uint64_t carry = 0ULL;

        for (uint32_t base = 0u; base < job.row_count; base += kDecodeTileRows) {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t r = base + local;
                uint64_t d = 0ULL;
                if (r > 0u && r < job.row_count) {
                    d = DevUnpackU64(packed, r - 1u, bw);
                }
                s_tile[local] = d;
            }
            __syncthreads();

            const uint32_t b4 = tid * 4u;
            const uint64_t v0 = s_tile[b4 + 0u];
            const uint64_t v1 = v0 + s_tile[b4 + 1u];
            const uint64_t v2 = v1 + s_tile[b4 + 2u];
            const uint64_t v3 = v2 + s_tile[b4 + 3u];

            uint64_t tile_total = 0ULL;
            const uint64_t t_inc = DevBlockInclusiveScan256<uint64_t>(v3, tid, s_scan, &tile_total);
            const uint64_t t_exc = carry + (t_inc - v3);

            s_tile[b4 + 0u] = t_exc + v0;
            s_tile[b4 + 1u] = t_exc + v1;
            s_tile[b4 + 2u] = t_exc + v2;
            s_tile[b4 + 3u] = t_exc + v3;
            __syncthreads();

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t local = tid + k * kBlockThreads;
                const uint32_t r = base + local;
                if (r < job.row_count) {
                    const uint64_t val =
                        first_val + static_cast<uint64_t>(r) * min_delta + s_tile[local];
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    __builtin_memcpy(dst, &val, eb);
                }
            }
            __syncthreads();
            carry += tile_total;
        }
    }
}

__global__ void BatchDecodeFixedDictBpKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                             uint32_t total_tiles, const uint8_t *inner_base,
                                             uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_num_dict;
    __shared__ uint32_t s_bit_width;
    __shared__ uint32_t s_dict_padded;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerDictBpHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerDictBpHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t dict_raw =
                    static_cast<uint64_t>(hdr.num_dict) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t dict_padded = (dict_raw + 3ULL) & ~3ULL;
                const uint32_t pbytes = DevBitpackBytesU32(job.row_count, hdr.bit_width);
                if (hdr.num_dict == 0u || hdr.num_rows != job.row_count ||
                    hdr.elem_bytes != job.elem_bytes || hdr.bit_width > 32u ||
                    static_cast<uint64_t>(sizeof(hdr)) + dict_padded +
                            static_cast<uint64_t>(pbytes) + static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_num_dict = hdr.num_dict;
                    s_bit_width = hdr.bit_width;
                    s_dict_padded = static_cast<uint32_t>(dict_padded);
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint8_t *dict_vals = inner_base + job.in_off + sizeof(TzdbInnerDictBpHeader);
            const uint8_t *packed_codes = dict_vals + s_dict_padded;
            const uint32_t num_dict = s_num_dict;
            const uint32_t bw = s_bit_width;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                const uint32_t code = DevUnpackU32(packed_codes, r, bw);
                if (code >= num_dict) {
                    (void)atomicExch(d_err, 1u);
                } else {
                    const uint8_t *src = dict_vals + static_cast<uint64_t>(code) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void BatchDecodeFixedByteSplitKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                uint32_t total_tiles, const uint8_t *inner_base,
                                                uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint64_t s_tile[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint64_t s_base_val;
    __shared__ uint64_t s_scale_factor;
    __shared__ uint32_t s_active_bytes;
    __shared__ uint32_t s_is_zigzag;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tile_id != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            s_is_zigzag = 0u;
            if (job.in_len < sizeof(TzdbInnerByteSplitHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerByteSplitHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t planes_bytes = static_cast<uint64_t>(hdr.active_bytes) *
                                              static_cast<uint64_t>(job.row_count);
                const bool is_zz = ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u);
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    hdr.active_bytes == 0u || hdr.active_bytes > job.elem_bytes ||
                    (is_zz && job.elem_bytes > 8u) ||
                    static_cast<uint64_t>(sizeof(hdr)) + planes_bytes +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_base_val = hdr.base_val;
                    s_scale_factor =
                        ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL)
                            ? hdr.scale_factor
                            : 1ULL;
                    s_active_bytes = hdr.active_bytes;
                    s_is_zigzag = is_zz ? 1u : 0u;
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const FixedBatchJob job = jobs[s_job_idx];
        const uint8_t *planes = inner_base + job.in_off + sizeof(TzdbInnerByteSplitHeader);
        const uint32_t eb = job.elem_bytes;
        const uint32_t active_bytes = s_active_bytes;
        const uint64_t base_val = s_base_val;
        const uint64_t scale_factor = s_scale_factor;

        if (s_is_zigzag != 0u) {
            if (s_local_tile != 0u) continue;
            uint64_t carry = 0ULL;
            for (uint32_t base = 0u; base < job.row_count; base += kDecodeTileRows) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    uint64_t sdelta = 0ULL;
                    if (r > 0u && r < job.row_count) {
                        uint64_t zz = 0ULL;
                        for (uint32_t b = 0u; b < active_bytes; ++b) {
                            zz |= static_cast<uint64_t>(
                                      planes[static_cast<size_t>(b) * job.row_count + r])
                                  << (b * 8u);
                        }
                        sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                    s_tile[local] = sdelta;
                }
                __syncthreads();

                const uint32_t b4 = tid * 4u;
                const uint64_t v0 = s_tile[b4 + 0u];
                const uint64_t v1 = v0 + s_tile[b4 + 1u];
                const uint64_t v2 = v1 + s_tile[b4 + 2u];
                const uint64_t v3 = v2 + s_tile[b4 + 3u];

                uint64_t tile_total = 0ULL;
                const uint64_t t_inc =
                    DevBlockInclusiveScan256<uint64_t>(v3, tid, s_scan, &tile_total);
                const uint64_t t_exc = carry + (t_inc - v3);

                s_tile[b4 + 0u] = t_exc + v0;
                s_tile[b4 + 1u] = t_exc + v1;
                s_tile[b4 + 2u] = t_exc + v2;
                s_tile[b4 + 3u] = t_exc + v3;
                __syncthreads();

                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    if (r < job.row_count) {
                        const uint64_t val = base_val + s_tile[local] * scale_factor;
                        uint8_t *dst =
                            dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                        __builtin_memcpy(dst, &val, eb);
                    }
                }
                __syncthreads();
                carry += tile_total;
            }
        } else {
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            if (eb == 16u) {
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * 16u;
                    for (uint32_t b = 0u; b < active_bytes; ++b) {
                        dst[b] = planes[static_cast<size_t>(b) * job.row_count + r];
                    }
                    for (uint32_t b = active_bytes; b < 16u; ++b) {
                        dst[b] = 0u;
                    }
                }
            } else {
                for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                    uint64_t delta = 0ULL;
                    for (uint32_t b = 0u; b < active_bytes; ++b) {
                        delta |= static_cast<uint64_t>(
                                     planes[static_cast<size_t>(b) * job.row_count + r])
                                 << (b * 8u);
                    }
                    const uint64_t val = base_val + delta * scale_factor;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    __builtin_memcpy(dst, &val, eb);
                }
            }
            __syncthreads();
        }
    }
}

__global__ void BatchDecodeFixedDictByteSplitKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                                    uint32_t total_tiles, const uint8_t *inner_base,
                                                    uint8_t *dst_vals, uint32_t *d_err) {
    __shared__ uint32_t s_job_idx;
    __shared__ uint32_t s_local_tile;
    __shared__ uint32_t s_num_dict;
    __shared__ uint32_t s_code_bytes;
    __shared__ uint32_t s_dict_padded;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t tile_id = static_cast<uint32_t>(blockIdx.x); tile_id < total_tiles;
         tile_id += static_cast<uint32_t>(gridDim.x)) {
        if (tid == 0u) {
            DevFindFixedJobTile(jobs, num_jobs, tile_id, s_job_idx, s_local_tile);
            const FixedBatchJob &job = jobs[s_job_idx];
            s_bad = 0u;
            if (job.in_len < sizeof(TzdbInnerDictBsHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerDictBsHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t dict_raw =
                    static_cast<uint64_t>(hdr.num_dict) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t dict_padded = (dict_raw + 7ULL) & ~7ULL;
                const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) *
                                        static_cast<uint64_t>(job.row_count);
                if (hdr.num_dict == 0u || hdr.num_dict > 65536u ||
                    hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
                    static_cast<uint64_t>(sizeof(hdr)) + dict_padded + cbytes +
                            static_cast<uint64_t>(job.vbytes) >
                        static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_num_dict = hdr.num_dict;
                    s_code_bytes = hdr.code_bytes;
                    s_dict_padded = static_cast<uint32_t>(dict_padded);
                }
            }
        }
        __syncthreads();
        if (s_bad == 0u) {
            const FixedBatchJob job = jobs[s_job_idx];
            const uint32_t r_begin = s_local_tile * kDecodeTileRows;
            const uint32_t r_end = (r_begin + kDecodeTileRows < job.row_count)
                                       ? (r_begin + kDecodeTileRows)
                                       : job.row_count;
            const uint8_t *dict_vals = inner_base + job.in_off + sizeof(TzdbInnerDictBsHeader);
            const uint8_t *code_planes = dict_vals + s_dict_padded;
            const uint32_t num_dict = s_num_dict;
            const uint32_t code_bytes = s_code_bytes;
            const uint32_t eb = job.elem_bytes;
            for (uint32_t r = r_begin + tid; r < r_end; r += kBlockThreads) {
                uint32_t code = static_cast<uint32_t>(code_planes[r]);
                if (code_bytes >= 2u) {
                    code |= static_cast<uint32_t>(code_planes[static_cast<size_t>(job.row_count) + r])
                            << 8u;
                }
                if (code >= num_dict) {
                    (void)atomicExch(d_err, 1u);
                } else {
                    const uint8_t *src = dict_vals + static_cast<uint64_t>(code) * eb;
                    uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                    DevCopyElem(dst, src, eb);
                }
            }
        }
        __syncthreads();
    }
}


__device__ __forceinline__ double DevAlpPow10F64(uint32_t e) {
    constexpr double kPow10[19] = {
        1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
        1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18
    };
    return (e <= TZDB_ALP_MAX_EXP) ? kPow10[e] : 1.0;
}

__device__ __forceinline__ double DevAlpDecodeF64(int64_t enc, uint32_t exp_e, uint32_t fac_f) {
    double v = static_cast<double>(enc);
    if (fac_f > 0u) v = v * DevAlpPow10F64(fac_f);
    if (exp_e > 0u) v = v / DevAlpPow10F64(exp_e);
    return v;
}

__global__ void BatchDecodeFixedAlpKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                          const uint8_t *inner_base, uint8_t *dst_vals,
                                          uint32_t *d_err) {
    __shared__ uint64_t s_tile[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ TzdbInnerAlpHeader s_hdr;
    __shared__ uint64_t s_off_exc_pos;
    __shared__ uint64_t s_off_exc_vals;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const FixedBatchJob job = jobs[j];
        if (tid == 0u) {
            s_bad = 0u;
            if ((job.elem_bytes != 4u && job.elem_bytes != 8u) ||
                job.in_len < sizeof(TzdbInnerAlpHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerAlpHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint32_t cnt = (hdr.sub_mode == TZDB_ALP_SUBMODE_FOR_BP)
                                         ? hdr.num_rows
                                         : ((hdr.num_rows > 1u) ? (hdr.num_rows - 1u) : 0u);
                const uint64_t off_p = sizeof(hdr);
                const uint64_t off_ep = off_p + ((static_cast<uint64_t>(hdr.packed_bytes) + 7ULL) & ~7ULL);
                const uint64_t off_ev =
                    off_ep + ((static_cast<uint64_t>(hdr.num_exceptions) * 4ULL + 7ULL) & ~7ULL);
                const uint64_t dend =
                    off_ev + static_cast<uint64_t>(hdr.num_exceptions) * static_cast<uint64_t>(job.elem_bytes);
                const uint64_t need = (job.vbytes > 0u) ? (((dend + 7ULL) & ~7ULL) + job.vbytes) : dend;
                if (hdr.num_rows != job.row_count || hdr.elem_bytes != job.elem_bytes ||
                    hdr.bit_width > 64u || hdr.exp_e > TZDB_ALP_MAX_EXP ||
                    hdr.fac_f > TZDB_ALP_MAX_EXP || hdr.num_exceptions > hdr.num_rows ||
                    hdr.sub_mode > TZDB_ALP_SUBMODE_DELTA_FOR_BP ||
                    hdr.packed_bytes != DevBitpackBytesU64(cnt, hdr.bit_width) ||
                    need > static_cast<uint64_t>(job.in_len)) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_hdr = hdr;
                    s_off_exc_pos = off_ep;
                    s_off_exc_vals = off_ev;
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const TzdbInnerAlpHeader hdr = s_hdr;
        const uint8_t *d_in = inner_base + job.in_off;
        const uint8_t *packed = d_in + sizeof(TzdbInnerAlpHeader);
        const uint32_t eb = job.elem_bytes;
        uint64_t base_u = 0ULL;
        __builtin_memcpy(&base_u, &hdr.base_val, 8u);

        if (hdr.sub_mode == TZDB_ALP_SUBMODE_FOR_BP) {
            for (uint32_t r = tid; r < job.row_count; r += kBlockThreads) {
                const int64_t enc = static_cast<int64_t>(base_u + DevUnpackU64(packed, r, hdr.bit_width));
                const double dv = DevAlpDecodeF64(enc, hdr.exp_e, hdr.fac_f);
                uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                if (eb == 4u) {
                    const float fv = static_cast<float>(dv);
                    __builtin_memcpy(dst, &fv, 4u);
                } else {
                    __builtin_memcpy(dst, &dv, 8u);
                }
            }
        } else {
            uint64_t min_d = 0ULL;
            __builtin_memcpy(&min_d, &hdr.min_delta, 8u);
            uint64_t carry = base_u;
            for (uint32_t base = 0u; base < job.row_count; base += kDecodeTileRows) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    uint64_t dv_step = 0ULL;
                    if (r > 0u && r < job.row_count) {
                        dv_step = min_d + DevUnpackU64(packed, r - 1u, hdr.bit_width);
                    }
                    s_tile[local] = dv_step;
                }
                __syncthreads();
                const uint32_t b4 = tid * 4u;
                const uint64_t v0 = s_tile[b4 + 0u];
                const uint64_t v1 = v0 + s_tile[b4 + 1u];
                const uint64_t v2 = v1 + s_tile[b4 + 2u];
                const uint64_t v3 = v2 + s_tile[b4 + 3u];
                uint64_t tile_total = 0ULL;
                const uint64_t t_inc = DevBlockInclusiveScan256<uint64_t>(v3, tid, s_scan, &tile_total);
                const uint64_t t_exc = carry + (t_inc - v3);
                s_tile[b4 + 0u] = t_exc + v0;
                s_tile[b4 + 1u] = t_exc + v1;
                s_tile[b4 + 2u] = t_exc + v2;
                s_tile[b4 + 3u] = t_exc + v3;
                __syncthreads();
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    if (r < job.row_count) {
                        const double dv = DevAlpDecodeF64(static_cast<int64_t>(s_tile[local]), hdr.exp_e, hdr.fac_f);
                        uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * eb;
                        if (eb == 4u) {
                            const float fv = static_cast<float>(dv);
                            __builtin_memcpy(dst, &fv, 4u);
                        } else {
                            __builtin_memcpy(dst, &dv, 8u);
                        }
                    }
                }
                __syncthreads();
                carry += tile_total;
            }
        }
        __syncthreads();

        const uint8_t *exc_pos = d_in + s_off_exc_pos;
        const uint8_t *exc_vals = d_in + s_off_exc_vals;
        for (uint32_t e = tid; e < hdr.num_exceptions; e += kBlockThreads) {
            const uint32_t pos = DevReadU32Le(exc_pos + static_cast<size_t>(e) * 4u);
            if (pos >= job.row_count) {
                (void)atomicExch(d_err, 1u);
            } else {
                uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(pos)) * eb;
                const uint8_t *src = exc_vals + static_cast<size_t>(e) * eb;
                DevCopyElem(dst, src, eb);
            }
        }
    }
}

__global__ void BatchDecodeFixed128DeltaKernel(const FixedBatchJob *jobs, uint32_t num_jobs,
                                               const uint8_t *inner_base, uint8_t *dst_vals,
                                               uint32_t *d_err) {
    __shared__ uint64_t s_tile[kDecodeTileRows];
    __shared__ uint64_t s_scan[2][kBlockThreads];
    __shared__ TzdbInnerFixed128DeltaHeader s_hdr;
    __shared__ uint32_t s_bad;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    for (uint32_t j = static_cast<uint32_t>(blockIdx.x); j < num_jobs;
         j += static_cast<uint32_t>(gridDim.x)) {
        if (j != static_cast<uint32_t>(blockIdx.x)) __syncthreads();
        const FixedBatchJob job = jobs[j];
        if (tid == 0u) {
            s_bad = 0u;
            if (job.elem_bytes != 16u ||
                job.in_len < sizeof(TzdbInnerFixed128DeltaHeader) + job.vbytes) {
                s_bad = 1u;
                (void)atomicExch(d_err, 1u);
            } else {
                TzdbInnerFixed128DeltaHeader hdr{};
                __builtin_memcpy(&hdr, inner_base + job.in_off, sizeof(hdr));
                const uint64_t dend =
                    static_cast<uint64_t>(sizeof(hdr)) + static_cast<uint64_t>(hdr.payload_bytes);
                const uint64_t need = (job.vbytes > 0u) ? (((dend + 7ULL) & ~7ULL) + job.vbytes) : dend;
                bool ok = (hdr.num_rows == job.row_count && hdr.sub_mode <= TZDB_F128_SUBMODE_DICT_BS &&
                           need <= static_cast<uint64_t>(job.in_len));
                if (ok && hdr.sub_mode == TZDB_F128_SUBMODE_FOR_BP) {
                    ok = (hdr.param0 <= 64u &&
                          DevBitpackBytesU64(hdr.num_rows, hdr.param0) <= hdr.payload_bytes);
                } else if (ok && hdr.sub_mode == TZDB_F128_SUBMODE_DELTA_FOR_BP) {
                    const uint32_t nd = (hdr.num_rows > 1u) ? (hdr.num_rows - 1u) : 0u;
                    ok = (hdr.param0 <= 64u &&
                          16ULL + static_cast<uint64_t>(DevBitpackBytesU64(nd, hdr.param0)) <=
                              hdr.payload_bytes);
                } else if (ok && hdr.sub_mode == TZDB_F128_SUBMODE_BYTE_SPLIT) {
                    ok = (hdr.param0 >= 1u && hdr.param0 <= 8u &&
                          static_cast<uint64_t>(hdr.param0) * hdr.num_rows <= hdr.payload_bytes);
                } else if (ok && hdr.sub_mode == TZDB_F128_SUBMODE_DICT_BS) {
                    ok = (hdr.param0 >= 1u && hdr.param0 <= 65536u &&
                          (hdr.param1 == 1u || hdr.param1 == 2u) &&
                          static_cast<uint64_t>(hdr.param0) * 8ULL +
                                  static_cast<uint64_t>(hdr.param1) * hdr.num_rows <=
                              hdr.payload_bytes);
                }
                if (!ok) {
                    s_bad = 1u;
                    (void)atomicExch(d_err, 1u);
                } else {
                    s_hdr = hdr;
                }
            }
        }
        __syncthreads();
        if (s_bad != 0u) continue;

        const TzdbInnerFixed128DeltaHeader hdr = s_hdr;
        const uint8_t *pay = inner_base + job.in_off + sizeof(TzdbInnerFixed128DeltaHeader);
        const uint64_t scale = (hdr.scale_factor > 1ULL) ? hdr.scale_factor : 1ULL;
        const uint64_t blo = hdr.base_lo;
        const uint64_t bhi = hdr.base_hi;

        auto store_u128 = [&](uint32_t r, uint64_t delta) {
            const uint64_t ds = (scale > 1ULL) ? (delta * scale) : delta;
            const uint64_t lo = blo + ds;
            const uint64_t hi = bhi + ((lo < blo) ? 1ULL : 0ULL);
            uint8_t *dst = dst_vals + (job.dst_row_offset + static_cast<uint64_t>(r)) * 16u;
            __builtin_memcpy(dst, &lo, 8u);
            __builtin_memcpy(dst + 8u, &hi, 8u);
        };

        if (hdr.sub_mode == TZDB_F128_SUBMODE_FOR_BP) {
            for (uint32_t r = tid; r < job.row_count; r += kBlockThreads) {
                store_u128(r, DevUnpackU64(pay, r, hdr.param0));
            }
        } else if (hdr.sub_mode == TZDB_F128_SUBMODE_BYTE_SPLIT) {
            const uint32_t ab = hdr.param0;
            for (uint32_t r = tid; r < job.row_count; r += kBlockThreads) {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < ab; ++b) {
                    delta |= static_cast<uint64_t>(pay[static_cast<size_t>(b) * job.row_count + r])
                             << (b * 8u);
                }
                store_u128(r, delta);
            }
        } else if (hdr.sub_mode == TZDB_F128_SUBMODE_DICT_BS) {
            const uint32_t nd = hdr.param0;
            const uint32_t cb = hdr.param1;
            const uint8_t *cplanes = pay + static_cast<size_t>(nd) * 8u;
            for (uint32_t r = tid; r < job.row_count; r += kBlockThreads) {
                uint32_t code = static_cast<uint32_t>(cplanes[r]);
                if (cb >= 2u) {
                    code |= static_cast<uint32_t>(cplanes[static_cast<size_t>(job.row_count) + r])
                            << 8u;
                }
                if (code >= nd) {
                    (void)atomicExch(d_err, 1u);
                } else {
                    store_u128(r, DevReadU64Le(pay + static_cast<size_t>(code) * 8u));
                }
            }
        } else {
            const uint64_t first_d = DevReadU64Le(pay);
            const uint64_t min_step = DevReadU64Le(pay + 8u);
            const uint8_t *packed = pay + 16u;
            uint64_t carry = first_d;
            for (uint32_t base = 0u; base < job.row_count; base += kDecodeTileRows) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    uint64_t dv = 0ULL;
                    if (r > 0u && r < job.row_count) {
                        dv = min_step + DevUnpackU64(packed, r - 1u, hdr.param0);
                    }
                    s_tile[local] = dv;
                }
                __syncthreads();
                const uint32_t b4 = tid * 4u;
                const uint64_t v0 = s_tile[b4 + 0u];
                const uint64_t v1 = v0 + s_tile[b4 + 1u];
                const uint64_t v2 = v1 + s_tile[b4 + 2u];
                const uint64_t v3 = v2 + s_tile[b4 + 3u];
                uint64_t tile_total = 0ULL;
                const uint64_t t_inc = DevBlockInclusiveScan256<uint64_t>(v3, tid, s_scan, &tile_total);
                const uint64_t t_exc = carry + (t_inc - v3);
                s_tile[b4 + 0u] = t_exc + v0;
                s_tile[b4 + 1u] = t_exc + v1;
                s_tile[b4 + 2u] = t_exc + v2;
                s_tile[b4 + 3u] = t_exc + v3;
                __syncthreads();
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t local = tid + k * kBlockThreads;
                    const uint32_t r = base + local;
                    if (r < job.row_count) {
                        store_u128(r, s_tile[local]);
                    }
                }
                __syncthreads();
                carry += tile_total;
            }
        }
    }
}

__global__ void WarmupTzdbDecodeFixedNoopKernel() {}

} // namespace

void WarmupTzdbDecodeFixedModule(hipStream_t stream) {
    WarmupTzdbDecodeFixedNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

} // namespace tenzza::storage::tzdb

extern "C" int32_t tenzza_tzdb_decode_fixed_batch(const TzdbFixedDecodeChunkDesc *chunks,
                                                       uint32_t num_chunks,
                                                       const uint8_t *src_buf,
                                                       size_t src_total_bytes,
                                                       void *dst_values,
                                                       size_t dst_values_bytes,
                                                       uint64_t *dst_valid_bits,
                                                       size_t dst_valid_bytes,
                                                       uint32_t io_flags,
                                                       void *stream_opaque) {
    using namespace tenzza::storage::tzdb;

    if ((io_flags & ~kValidIoFlags) != 0u) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (num_chunks == 0u) return TENZZA_CODEC_OK;
    if (!chunks) return TENZZA_CODEC_ERR_INVALID_ARG;

    const bool src_is_device = (io_flags & TENZZA_CODEC_FLAG_SRC_DEVICE) != 0u;
    const bool dst_is_device = (io_flags & TENZZA_CODEC_FLAG_DST_DEVICE) != 0u;

    uint64_t max_val_end_bytes = 0u;
    uint64_t max_valid_end_bytes = 0u;
    bool any_nonempty_rows = false;
    std::vector<ChunkOuterMeta> outer_meta(num_chunks);
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.elem_bytes != 1u && c.elem_bytes != 2u && c.elem_bytes != 4u &&
            c.elem_bytes != 8u && c.elem_bytes != 16u) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (c.row_count > 0u) any_nonempty_rows = true;
        const uint64_t row_end = c.dst_row_offset + static_cast<uint64_t>(c.row_count);
        const uint64_t val_end = row_end * c.elem_bytes;
        if (val_end > dst_values_bytes) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        if (val_end > max_val_end_bytes) max_val_end_bytes = val_end;
        if (dst_valid_bits != nullptr && c.row_count > 0u) {
            const uint64_t vend = ((row_end + 63ULL) / 64ULL) * 8ULL;
            if (vend > dst_valid_bytes) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            if (vend > max_valid_end_bytes) max_valid_end_bytes = vend;
        }
        outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                       c.outer_codec, c.validity_mode};
    }
    if (max_val_end_bytes > 0u && dst_values == nullptr) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (!any_nonempty_rows) return TENZZA_CODEC_OK;

    // Declare host staging vectors BEFORE lease so ~lease() syncs before freeing host memory.
    std::vector<uint8_t> h_host_stage;
    std::vector<FixedBatchJob> all_jobs;

    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TENZZA_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TENZZA_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    // Step 1: Prepare device-resident uncompressed inner payloads (0 extra kernels on NONE).
    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (outer_meta[i].validity_mode != TZDB_VAL_ALL_NULL &&
            outer_meta[i].uncompressed_bytes > 0u &&
            outer_meta[i].outer_codec != TENZZA_CODEC_NONE) {
            all_outer_none = false;
            break;
        }
    }
    std::vector<uint64_t> inner_offsets;
    const uint8_t *inner_dev_base = nullptr;
    if (all_outer_none && src_is_device) {
        inner_offsets.resize(num_chunks, 0ULL);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            if (outer_meta[i].validity_mode == TZDB_VAL_ALL_NULL ||
                outer_meta[i].uncompressed_bytes == 0u) {
                continue;
            }
            if (outer_meta[i].compressed_bytes != outer_meta[i].uncompressed_bytes ||
                outer_meta[i].src_offset > src_total_bytes ||
                outer_meta[i].compressed_bytes > src_total_bytes - outer_meta[i].src_offset) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = outer_meta[i].src_offset;
        }
        inner_dev_base = src_buf;
    } else if (all_outer_none && !src_is_device) {
        const int32_t stage_rc = StageAllNoneHostToDevice(
            outer_meta, src_buf, src_total_bytes, stream, ws, ws.d_inner, h_host_stage,
            inner_offsets);
        if (stage_rc != TENZZA_CODEC_OK) return stage_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    } else {
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, src_buf, src_total_bytes, src_is_device, stream, ws, ws.d_inner, inner_offsets);
        if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
        lease.MarkStreamDirty();
        inner_dev_base = ws.d_inner.ptr;
    }

    // Step 2: Partition chunks into batched encoding groups (0 header gather D2H, 0 mid-wave sync).
    std::vector<FixedBatchJob> val_jobs;
    std::vector<FixedBatchJob> const_jobs;
    std::vector<FixedBatchJob> raw_jobs;
    std::vector<FixedBatchJob> rle_jobs;
    std::vector<FixedBatchJob> for_jobs;
    std::vector<FixedBatchJob> delta_jobs;
    std::vector<FixedBatchJob> dict_bp_jobs;
    std::vector<FixedBatchJob> bs_jobs;
    std::vector<FixedBatchJob> dict_bs_jobs;
    std::vector<FixedBatchJob> alp_jobs;
    std::vector<FixedBatchJob> f128_jobs;

    uint32_t val_tiles = 0u;
    uint32_t const_tiles = 0u;
    uint32_t raw_tiles = 0u;
    uint32_t rle_tiles = 0u;
    uint32_t for_tiles = 0u;
    uint32_t dict_bp_tiles = 0u;
    uint32_t bs_tiles = 0u;
    uint32_t dict_bs_tiles = 0u;
    uint64_t total_rle_ends = 0ULL;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        const uint32_t tiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;

        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            FixedBatchJob j{};
            j.in_off = 0ULL;
            j.dst_row_offset = c.dst_row_offset;
            j.row_count = c.row_count;
            j.in_len = 0u;
            j.elem_bytes = c.elem_bytes;
            j.vbytes = 0u;
            j.aux0 = TZDB_VAL_ALL_NULL;
            j.aux1 = 0u;
            const_tiles += tiles;
            j.tile_end = const_tiles;
            const_jobs.push_back(j);
            if (dst_valid_bits != nullptr) {
                val_tiles += tiles;
                j.tile_end = val_tiles;
                val_jobs.push_back(j);
            }
            continue;
        }

        const uint32_t in_len = c.uncompressed_bytes;
        const uint32_t vbytes =
            (c.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
        if (vbytes > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

        FixedBatchJob base{};
        base.in_off = inner_offsets[i];
        base.dst_row_offset = c.dst_row_offset;
        base.row_count = c.row_count;
        base.in_len = in_len;
        base.elem_bytes = c.elem_bytes;
        base.vbytes = vbytes;
        base.aux0 = c.validity_mode;
        base.aux1 = 0u;
        base.tile_end = 0u;

        if (dst_valid_bits != nullptr) {
            FixedBatchJob vj = base;
            val_tiles += tiles;
            vj.tile_end = val_tiles;
            val_jobs.push_back(vj);
        }

        if (c.inner_codec == TZDB_INNER_CONSTANT) {
            const_tiles += tiles;
            base.tile_end = const_tiles;
            const_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RAW_FIXED) {
            raw_tiles += tiles;
            base.tile_end = raw_tiles;
            raw_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RLE) {
            const uint32_t avail =
                (in_len > sizeof(TzdbInnerRleHeader) + vbytes)
                    ? (in_len - static_cast<uint32_t>(sizeof(TzdbInnerRleHeader)) - vbytes)
                    : 0u;
            const uint32_t max_runs = avail / (c.elem_bytes + 4u);
            if (total_rle_ends > 0xFFFFFFFFULL - static_cast<uint64_t>(max_runs)) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            base.aux0 = static_cast<uint32_t>(total_rle_ends);
            base.aux1 = max_runs;
            total_rle_ends += static_cast<uint64_t>(max_runs);
            rle_tiles += tiles;
            base.tile_end = rle_tiles;
            rle_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_FOR_BP) {
            for_tiles += tiles;
            base.tile_end = for_tiles;
            for_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
            base.tile_end = static_cast<uint32_t>(delta_jobs.size() + 1u);
            delta_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BP) {
            dict_bp_tiles += tiles;
            base.tile_end = dict_bp_tiles;
            dict_bp_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_BYTE_SPLIT) {
            bs_tiles += tiles;
            base.tile_end = bs_tiles;
            bs_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
            dict_bs_tiles += tiles;
            base.tile_end = dict_bs_tiles;
            dict_bs_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_ALP) {
            base.tile_end = static_cast<uint32_t>(alp_jobs.size() + 1u);
            alp_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_FIXED_128_DELTA) {
            base.tile_end = static_cast<uint32_t>(f128_jobs.size() + 1u);
            f128_jobs.push_back(base);
        } else {
            return TENZZA_CODEC_ERR_UNSUPPORTED;
        }
    }

    const size_t total_jobs = val_jobs.size() + const_jobs.size() + raw_jobs.size() +
                              rle_jobs.size() + for_jobs.size() + delta_jobs.size() +
                              dict_bp_jobs.size() + bs_jobs.size() + dict_bs_jobs.size() +
                              alp_jobs.size() + f128_jobs.size();
    if (total_jobs == 0u) {
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        lease.ClearStreamDirty();
        return TENZZA_CODEC_OK;
    }

    // Step 3: Prepare destination device buffers (reuse pooled workspace scratch for <= 64 MiB
    // host-destination batches to avoid cross-stream hipMalloc/hipFree stalls).
    DevBuf<uint8_t> d_val_stage;
    DevBuf<uint64_t> d_valid_stage;
    uint8_t *d_dst_vals = reinterpret_cast<uint8_t *>(dst_values);
    uint64_t *d_dst_valid = dst_valid_bits;
    if (!dst_is_device) {
        if (max_val_end_bytes > 0u) {
            uint8_t *stage_ptr = nullptr;
            if (max_val_end_bytes <= kMaxPinnedStageBytes &&
                ws.d_outer_cand.Ensure(static_cast<size_t>(max_val_end_bytes))) {
                stage_ptr = ws.d_outer_cand.ptr;
            } else {
                if (!d_val_stage.Alloc(static_cast<size_t>(max_val_end_bytes))) {
                    return TENZZA_CODEC_ERR_DEVICE;
                }
                stage_ptr = d_val_stage.ptr;
            }
            if (hipMemsetAsync(stage_ptr, 0, static_cast<size_t>(max_val_end_bytes), stream) !=
                hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            d_dst_vals = stage_ptr;
        }
        if (dst_valid_bits != nullptr && max_valid_end_bytes > 0u) {
            const size_t valid_u64s = static_cast<size_t>(max_valid_end_bytes / 8u);
            uint64_t *valid_ptr = nullptr;
            if (max_valid_end_bytes <= kMaxPinnedStageBytes && ws.d_valid.Ensure(valid_u64s)) {
                valid_ptr = ws.d_valid.ptr;
            } else {
                if (!d_valid_stage.Alloc(valid_u64s)) {
                    return TENZZA_CODEC_ERR_DEVICE;
                }
                valid_ptr = d_valid_stage.ptr;
            }
            if (hipMemsetAsync(valid_ptr, 0, static_cast<size_t>(max_valid_end_bytes), stream) !=
                hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            d_dst_valid = valid_ptr;
        }
    }

    if (total_rle_ends > 0ULL && !ws.d_tmp_u32_a.Ensure(static_cast<size_t>(total_rle_ends))) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    // Pack all job groups into ONE descriptor array and upload with ONE H2D transfer.
    all_jobs.reserve(total_jobs);
    auto append_group = [&](const std::vector<FixedBatchJob> &g) -> size_t {
        const size_t off = all_jobs.size();
        all_jobs.insert(all_jobs.end(), g.begin(), g.end());
        return off;
    };
    const size_t off_val = append_group(val_jobs);
    const size_t off_const = append_group(const_jobs);
    const size_t off_raw = append_group(raw_jobs);
    const size_t off_rle = append_group(rle_jobs);
    const size_t off_for = append_group(for_jobs);
    const size_t off_delta = append_group(delta_jobs);
    const size_t off_dict_bp = append_group(dict_bp_jobs);
    const size_t off_bs = append_group(bs_jobs);
    const size_t off_dict_bs = append_group(dict_bs_jobs);
    const size_t off_alp = append_group(alp_jobs);
    const size_t off_f128 = append_group(f128_jobs);

    const size_t jobs_bytes = all_jobs.size() * sizeof(FixedBatchJob);
    if (!ws.d_fixed_jobs.Ensure(all_jobs.size()) || !ws.d_err.Ensure(1u) ||
        hipMemsetAsync(ws.d_err.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    const void *jobs_src_ptr = all_jobs.data();
    if (jobs_bytes <= kMaxPinnedStageBytes && ws.h_pinned.Ensure(jobs_bytes)) {
        std::memcpy(ws.h_pinned.ptr, all_jobs.data(), jobs_bytes);
        jobs_src_ptr = ws.h_pinned.ptr;
    }
    if (hipMemcpyAsync(ws.d_fixed_jobs.ptr, jobs_src_ptr, jobs_bytes, hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    // Step 4: Launch at most 1 batched multi-RG kernel per active encoding group!
    if (!val_jobs.empty() && d_dst_valid != nullptr) {
        const uint32_t grid = std::min<uint32_t>(val_tiles, kMaxGridBlocks);
        BatchWriteValidityBitsKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_val, static_cast<uint32_t>(val_jobs.size()), val_tiles,
            inner_dev_base, d_dst_valid);
    }
    if (!const_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(const_tiles, kMaxGridBlocks);
        BatchDecodeFixedConstKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_const, static_cast<uint32_t>(const_jobs.size()), const_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!raw_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(raw_tiles, kMaxGridBlocks);
        BatchDecodeFixedRawKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_raw, static_cast<uint32_t>(raw_jobs.size()), raw_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!rle_jobs.empty()) {
        const uint32_t pgrid =
            std::min<uint32_t>(static_cast<uint32_t>(rle_jobs.size()), kMaxGridBlocks);
        BatchFixedRlePrefixSumKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_rle, static_cast<uint32_t>(rle_jobs.size()), inner_dev_base,
            ws.d_tmp_u32_a.ptr, ws.d_err.ptr);
        const uint32_t egrid = std::min<uint32_t>(rle_tiles, kMaxGridBlocks);
        BatchDecodeFixedRleKernel<<<egrid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_rle, static_cast<uint32_t>(rle_jobs.size()), rle_tiles,
            inner_dev_base, ws.d_tmp_u32_a.ptr, d_dst_vals);
    }
    if (!for_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(for_tiles, kMaxGridBlocks);
        BatchDecodeFixedForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_for, static_cast<uint32_t>(for_jobs.size()), for_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!delta_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(delta_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixedDeltaForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_delta, static_cast<uint32_t>(delta_jobs.size()),
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!dict_bp_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bp_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_dict_bp, static_cast<uint32_t>(dict_bp_jobs.size()),
            dict_bp_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_bs, static_cast<uint32_t>(bs_jobs.size()), bs_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!dict_bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_dict_bs, static_cast<uint32_t>(dict_bs_jobs.size()),
            dict_bs_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!alp_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(alp_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixedAlpKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_alp, static_cast<uint32_t>(alp_jobs.size()), inner_dev_base,
            d_dst_vals, ws.d_err.ptr);
    }
    if (!f128_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(f128_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixed128DeltaKernel<<<grid, kBlockThreads, 0, stream>>>(
            ws.d_fixed_jobs.ptr + off_f128, static_cast<uint32_t>(f128_jobs.size()), inner_dev_base,
            d_dst_vals, ws.d_err.ptr);
    }

    uint32_t h_err = 0u;
    uint32_t *h_err_dst = &h_err;
    bool err_pinned = false;
    if (ws.h_pinned_valid.Ensure(sizeof(uint32_t))) {
        h_err_dst = reinterpret_cast<uint32_t *>(ws.h_pinned_valid.ptr);
        err_pinned = true;
    }
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_err_dst, ws.d_err.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    if (err_pinned) h_err = *h_err_dst;
    lease.ClearStreamDirty();
    if (h_err != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

    if (!dst_is_device) {
        if (max_val_end_bytes > 0u &&
            hipMemcpyAsync(dst_values, d_dst_vals, static_cast<size_t>(max_val_end_bytes),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (dst_valid_bits != nullptr && max_valid_end_bytes > 0u &&
            hipMemcpyAsync(dst_valid_bits, d_dst_valid,
                           static_cast<size_t>(max_valid_end_bytes), hipMemcpyDeviceToHost,
                           stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
    }
    return TENZZA_CODEC_OK;
}

namespace tenzza::storage::internal {

namespace {

constexpr uint32_t kFixedAsyncSlots = 4u;

inline tenzza::storage::tzdb::ReusableDevBuf<uint8_t> &
FixedAsyncInnerSlotBuf(tenzza::storage::tzdb::TzdbEncodeWorkspaceSlot &ws, uint32_t slot) {
    switch (slot & 3u) {
        case 0u: return ws.d_inner;
        case 1u: return ws.d_outer_cand;
        case 2u: return ws.d_outer_compact;
        default: return ws.d_in;
    }
}

inline tenzza::storage::tzdb::ReusableDevBuf<uint32_t> &
FixedAsyncRleSlotBuf(tenzza::storage::tzdb::TzdbEncodeWorkspaceSlot &ws, uint32_t slot) {
    switch (slot & 3u) {
        case 0u: return ws.d_tmp_u32_a;
        case 1u: return ws.d_tmp_u32_b;
        case 2u: return ws.d_tmp_u32_c;
        default: return ws.d_fc_a;
    }
}

} // namespace

struct TzdbFixedAsyncSession {
    tenzza::storage::tzdb::TzdbEncodeWorkspaceLease lease;
    hipEvent_t slot_done[kFixedAsyncSlots]{};
    bool slot_pending[kFixedAsyncSlots]{};
    size_t job_stride = 0u;
    size_t job_slot_bytes = 0u;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> val_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> const_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> raw_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> rle_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> for_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> delta_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> dict_bp_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> bs_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> dict_bs_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> alp_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> f128_jobs;
    std::vector<tenzza::storage::tzdb::FixedBatchJob> all_jobs;

    ~TzdbFixedAsyncSession() {
        // Release lease first so any dirty stream work finishes before events are destroyed.
        lease.Release();
        for (uint32_t s = 0u; s < kFixedAsyncSlots; ++s) {
            if (slot_done[s] != nullptr) {
                (void)hipEventDestroy(slot_done[s]);
                slot_done[s] = nullptr;
            }
            slot_pending[s] = false;
        }
        (void)hipGetLastError();
    }

    bool WaitSlotIdle(uint32_t slot) {
        if (!slot_pending[slot] || slot_done[slot] == nullptr) return true;
        const hipError_t q = hipEventQuery(slot_done[slot]);
        if (q == hipSuccess) {
            slot_pending[slot] = false;
            return true;
        }
        if (q == hipErrorNotReady) {
            if (hipEventSynchronize(slot_done[slot]) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            slot_pending[slot] = false;
            return true;
        }
        (void)hipGetLastError();
        return false;
    }

    void ClearAllPending() {
        for (uint32_t s = 0u; s < kFixedAsyncSlots; ++s) {
            slot_pending[s] = false;
        }
    }
};

void *TzdbFixedAsyncBegin(uint32_t max_wave_chunks, void *stream_opaque) {
    using namespace tenzza::storage::tzdb;
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return nullptr;
    auto *sess = new TzdbFixedAsyncSession();
    if (!sess->lease.Acquire(dev, stream_opaque)) {
        delete sess;
        return nullptr;
    }
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();
    const size_t stride = std::max<size_t>(32u, static_cast<size_t>(max_wave_chunks) * 2u);
    const size_t slot_bytes = AlignUp64(stride * sizeof(FixedBatchJob));
    if (!ws.d_fixed_jobs.Ensure(static_cast<size_t>(kFixedAsyncSlots) * stride) ||
        !ws.h_pinned_in.Ensure(static_cast<size_t>(kFixedAsyncSlots) * slot_bytes) ||
        !ws.d_err.Ensure(1u) ||
        hipMemsetAsync(ws.d_err.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        delete sess;
        return nullptr;
    }
    for (uint32_t s = 0u; s < kFixedAsyncSlots; ++s) {
        if (hipEventCreateWithFlags(&sess->slot_done[s], hipEventDisableTiming) != hipSuccess) {
            (void)hipGetLastError();
            delete sess;
            return nullptr;
        }
        sess->slot_pending[s] = false;
    }
    sess->lease.MarkStreamDirty();
    sess->job_stride = stride;
    sess->job_slot_bytes = slot_bytes;
    sess->all_jobs.reserve(stride);
    return static_cast<void *>(sess);
}

int32_t TzdbFixedAsyncEnqueueWave(void *session_opaque, int ring_slot,
                                  const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
                                  const uint8_t *d_src_buf, const uint8_t *h_src_buf,
                                  size_t src_total_bytes, void *d_dst_vals_void,
                                  size_t dst_values_bytes, uint64_t *d_dst_valid,
                                  size_t dst_valid_bytes, bool *out_did_sync) {
    using namespace tenzza::storage::tzdb;
    if (out_did_sync) *out_did_sync = false;
    if (!session_opaque || !chunks || ring_slot < 0) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (num_chunks == 0u) return TENZZA_CODEC_OK;

    auto *sess = static_cast<TzdbFixedAsyncSession *>(session_opaque);
    const uint32_t slot = static_cast<uint32_t>(ring_slot) % kFixedAsyncSlots;
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();

    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.elem_bytes != 1u && c.elem_bytes != 2u && c.elem_bytes != 4u &&
            c.elem_bytes != 8u && c.elem_bytes != 16u) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        const uint64_t row_end = c.dst_row_offset + static_cast<uint64_t>(c.row_count);
        if (row_end * c.elem_bytes > dst_values_bytes) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        if (d_dst_valid != nullptr && c.row_count > 0u) {
            const uint64_t vend = ((row_end + 63ULL) / 64ULL) * 8ULL;
            if (vend > dst_valid_bytes) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (c.validity_mode != TZDB_VAL_ALL_NULL && c.uncompressed_bytes > 0u &&
            c.outer_codec != TENZZA_CODEC_NONE) {
            all_outer_none = false;
        }
    }

    // Ensure only this ring slot's staging/inner/RLE buffers are idle before reuse (never stalls
    // other slots or other concurrent column streams).
    if (!sess->WaitSlotIdle(slot)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    std::vector<uint64_t> inner_offsets(num_chunks, 0ULL);
    const uint8_t *inner_dev_base = nullptr;
    if (all_outer_none) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            if (c.validity_mode == TZDB_VAL_ALL_NULL || c.uncompressed_bytes == 0u) continue;
            if (c.compressed_bytes != c.uncompressed_bytes ||
                c.src_offset > src_total_bytes ||
                c.compressed_bytes > src_total_bytes - c.src_offset) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = c.src_offset;
        }
        inner_dev_base = d_src_buf;
    } else {
        auto &d_inner_slot = FixedAsyncInnerSlotBuf(ws, slot);
        std::vector<ChunkOuterMeta> outer_meta(num_chunks);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                           c.outer_codec, c.validity_mode};
        }
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, d_src_buf, src_total_bytes, /*src_is_device=*/true, stream, ws,
            d_inner_slot, inner_offsets, /*host_src_hint=*/h_src_buf);
        if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
        if (h_src_buf == nullptr) {
            // Device-only outer header gather synced this FIFO stream internally.
            sess->ClearAllPending();
        }
        sess->lease.MarkStreamDirty();
        inner_dev_base = d_inner_slot.ptr;
    }

    sess->val_jobs.clear();
    sess->const_jobs.clear();
    sess->raw_jobs.clear();
    sess->rle_jobs.clear();
    sess->for_jobs.clear();
    sess->delta_jobs.clear();
    sess->dict_bp_jobs.clear();
    sess->bs_jobs.clear();
    sess->dict_bs_jobs.clear();
    sess->alp_jobs.clear();
    sess->f128_jobs.clear();

    uint32_t val_tiles = 0u, const_tiles = 0u, raw_tiles = 0u, rle_tiles = 0u;
    uint32_t for_tiles = 0u, dict_bp_tiles = 0u, bs_tiles = 0u, dict_bs_tiles = 0u;
    uint64_t total_rle_ends = 0ULL;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        const uint32_t tiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;

        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            FixedBatchJob j{};
            j.in_off = 0ULL;
            j.dst_row_offset = c.dst_row_offset;
            j.row_count = c.row_count;
            j.in_len = 0u;
            j.elem_bytes = c.elem_bytes;
            j.vbytes = 0u;
            j.aux0 = TZDB_VAL_ALL_NULL;
            j.aux1 = 0u;
            const_tiles += tiles;
            j.tile_end = const_tiles;
            sess->const_jobs.push_back(j);
            if (d_dst_valid != nullptr) {
                val_tiles += tiles;
                j.tile_end = val_tiles;
                sess->val_jobs.push_back(j);
            }
            continue;
        }

        const uint32_t in_len = c.uncompressed_bytes;
        const uint32_t vbytes =
            (c.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
        if (vbytes > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

        FixedBatchJob base{};
        base.in_off = inner_offsets[i];
        base.dst_row_offset = c.dst_row_offset;
        base.row_count = c.row_count;
        base.in_len = in_len;
        base.elem_bytes = c.elem_bytes;
        base.vbytes = vbytes;
        base.aux0 = c.validity_mode;
        base.aux1 = 0u;
        base.tile_end = 0u;

        if (d_dst_valid != nullptr) {
            FixedBatchJob vj = base;
            val_tiles += tiles;
            vj.tile_end = val_tiles;
            sess->val_jobs.push_back(vj);
        }

        if (c.inner_codec == TZDB_INNER_CONSTANT) {
            const_tiles += tiles;
            base.tile_end = const_tiles;
            sess->const_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RAW_FIXED) {
            raw_tiles += tiles;
            base.tile_end = raw_tiles;
            sess->raw_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_RLE) {
            const uint32_t avail =
                (in_len > sizeof(TzdbInnerRleHeader) + vbytes)
                    ? (in_len - static_cast<uint32_t>(sizeof(TzdbInnerRleHeader)) - vbytes)
                    : 0u;
            const uint32_t max_runs = avail / (c.elem_bytes + 4u);
            if (total_rle_ends > 0xFFFFFFFFULL - static_cast<uint64_t>(max_runs)) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            base.aux0 = static_cast<uint32_t>(total_rle_ends);
            base.aux1 = max_runs;
            total_rle_ends += static_cast<uint64_t>(max_runs);
            rle_tiles += tiles;
            base.tile_end = rle_tiles;
            sess->rle_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_FOR_BP) {
            for_tiles += tiles;
            base.tile_end = for_tiles;
            sess->for_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
            base.tile_end = static_cast<uint32_t>(sess->delta_jobs.size() + 1u);
            sess->delta_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BP) {
            dict_bp_tiles += tiles;
            base.tile_end = dict_bp_tiles;
            sess->dict_bp_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_BYTE_SPLIT) {
            bs_tiles += tiles;
            base.tile_end = bs_tiles;
            sess->bs_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
            dict_bs_tiles += tiles;
            base.tile_end = dict_bs_tiles;
            sess->dict_bs_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_ALP) {
            base.tile_end = static_cast<uint32_t>(sess->alp_jobs.size() + 1u);
            sess->alp_jobs.push_back(base);
        } else if (c.inner_codec == TZDB_INNER_FIXED_128_DELTA) {
            base.tile_end = static_cast<uint32_t>(sess->f128_jobs.size() + 1u);
            sess->f128_jobs.push_back(base);
        } else {
            return TENZZA_CODEC_ERR_UNSUPPORTED;
        }
    }

    const size_t total_jobs = sess->val_jobs.size() + sess->const_jobs.size() +
                              sess->raw_jobs.size() + sess->rle_jobs.size() +
                              sess->for_jobs.size() + sess->delta_jobs.size() +
                              sess->dict_bp_jobs.size() + sess->bs_jobs.size() +
                              sess->dict_bs_jobs.size() + sess->alp_jobs.size() +
                              sess->f128_jobs.size();
    if (total_jobs == 0u) return TENZZA_CODEC_OK;
    if (total_jobs > sess->job_stride) return TENZZA_CODEC_ERR_INVALID_ARG;

    auto &d_rle_slot = FixedAsyncRleSlotBuf(ws, slot);
    if (total_rle_ends > 0ULL && !d_rle_slot.Ensure(static_cast<size_t>(total_rle_ends))) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    sess->all_jobs.clear();
    auto append_group = [&](const std::vector<FixedBatchJob> &g) -> size_t {
        const size_t off = sess->all_jobs.size();
        sess->all_jobs.insert(sess->all_jobs.end(), g.begin(), g.end());
        return off;
    };
    const size_t off_val = append_group(sess->val_jobs);
    const size_t off_const = append_group(sess->const_jobs);
    const size_t off_raw = append_group(sess->raw_jobs);
    const size_t off_rle = append_group(sess->rle_jobs);
    const size_t off_for = append_group(sess->for_jobs);
    const size_t off_delta = append_group(sess->delta_jobs);
    const size_t off_dict_bp = append_group(sess->dict_bp_jobs);
    const size_t off_bs = append_group(sess->bs_jobs);
    const size_t off_dict_bs = append_group(sess->dict_bs_jobs);
    const size_t off_alp = append_group(sess->alp_jobs);
    const size_t off_f128 = append_group(sess->f128_jobs);

    FixedBatchJob *d_slot_jobs =
        ws.d_fixed_jobs.ptr + static_cast<size_t>(slot) * sess->job_stride;
    const size_t jobs_bytes = sess->all_jobs.size() * sizeof(FixedBatchJob);
    uint8_t *h_slot = ws.h_pinned_in.ptr + static_cast<size_t>(slot) * sess->job_slot_bytes;
    std::memcpy(h_slot, sess->all_jobs.data(), jobs_bytes);
    if (hipMemcpyAsync(d_slot_jobs, h_slot, jobs_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    sess->lease.MarkStreamDirty();

    auto *d_dst_vals = reinterpret_cast<uint8_t *>(d_dst_vals_void);
    if (!sess->val_jobs.empty() && d_dst_valid != nullptr) {
        const uint32_t grid = std::min<uint32_t>(val_tiles, kMaxGridBlocks);
        BatchWriteValidityBitsKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_val, static_cast<uint32_t>(sess->val_jobs.size()), val_tiles,
            inner_dev_base, d_dst_valid);
    }
    if (!sess->const_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(const_tiles, kMaxGridBlocks);
        BatchDecodeFixedConstKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_const, static_cast<uint32_t>(sess->const_jobs.size()), const_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->raw_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(raw_tiles, kMaxGridBlocks);
        BatchDecodeFixedRawKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_raw, static_cast<uint32_t>(sess->raw_jobs.size()), raw_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->rle_jobs.empty()) {
        const uint32_t pgrid =
            std::min<uint32_t>(static_cast<uint32_t>(sess->rle_jobs.size()), kMaxGridBlocks);
        BatchFixedRlePrefixSumKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_rle, static_cast<uint32_t>(sess->rle_jobs.size()), inner_dev_base,
            d_rle_slot.ptr, ws.d_err.ptr);
        const uint32_t egrid = std::min<uint32_t>(rle_tiles, kMaxGridBlocks);
        BatchDecodeFixedRleKernel<<<egrid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_rle, static_cast<uint32_t>(sess->rle_jobs.size()), rle_tiles,
            inner_dev_base, d_rle_slot.ptr, d_dst_vals);
    }
    if (!sess->for_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(for_tiles, kMaxGridBlocks);
        BatchDecodeFixedForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_for, static_cast<uint32_t>(sess->for_jobs.size()), for_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->delta_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(sess->delta_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixedDeltaForBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_delta, static_cast<uint32_t>(sess->delta_jobs.size()),
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->dict_bp_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bp_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictBpKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_dict_bp, static_cast<uint32_t>(sess->dict_bp_jobs.size()),
            dict_bp_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_bs, static_cast<uint32_t>(sess->bs_jobs.size()), bs_tiles,
            inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->dict_bs_jobs.empty()) {
        const uint32_t grid = std::min<uint32_t>(dict_bs_tiles, kMaxGridBlocks);
        BatchDecodeFixedDictByteSplitKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_dict_bs, static_cast<uint32_t>(sess->dict_bs_jobs.size()),
            dict_bs_tiles, inner_dev_base, d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->alp_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(sess->alp_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixedAlpKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_alp, static_cast<uint32_t>(sess->alp_jobs.size()), inner_dev_base,
            d_dst_vals, ws.d_err.ptr);
    }
    if (!sess->f128_jobs.empty()) {
        const uint32_t grid =
            std::min<uint32_t>(static_cast<uint32_t>(sess->f128_jobs.size()), kMaxGridBlocks);
        BatchDecodeFixed128DeltaKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_slot_jobs + off_f128, static_cast<uint32_t>(sess->f128_jobs.size()), inner_dev_base,
            d_dst_vals, ws.d_err.ptr);
    }
    if (hipGetLastError() != hipSuccess ||
        hipEventRecord(sess->slot_done[slot], stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    sess->slot_pending[slot] = true;
    return TENZZA_CODEC_OK;
}

int32_t TzdbFixedAsyncCheckErrorAndEnd(void *session_opaque) {
    if (!session_opaque) return TENZZA_CODEC_OK;
    auto *sess = static_cast<TzdbFixedAsyncSession *>(session_opaque);
    hipStream_t stream = sess->lease.stream();
    auto &ws = sess->lease.ws();
    uint32_t h_err = 0u;
    uint32_t *h_err_dst = &h_err;
    bool err_pinned = false;
    if (ws.h_pinned_valid.Ensure(sizeof(uint32_t))) {
        h_err_dst = reinterpret_cast<uint32_t *>(ws.h_pinned_valid.ptr);
        err_pinned = true;
    }
    if (hipMemcpyAsync(h_err_dst, ws.d_err.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipEventRecord(sess->slot_done[0], stream) != hipSuccess ||
        hipEventSynchronize(sess->slot_done[0]) != hipSuccess) {
        (void)hipGetLastError();
        delete sess;
        return TENZZA_CODEC_ERR_DEVICE;
    }
    if (err_pinned) h_err = *h_err_dst;
    sess->ClearAllPending();
    sess->lease.ClearStreamDirty();
    delete sess;
    return (h_err != 0u) ? TENZZA_CODEC_ERR_CORRUPT_INPUT : TENZZA_CODEC_OK;
}

void TzdbFixedAsyncDestroy(void *session_opaque) {
    if (!session_opaque) return;
    delete static_cast<TzdbFixedAsyncSession *>(session_opaque);
}
} // namespace tenzza::storage::internal
