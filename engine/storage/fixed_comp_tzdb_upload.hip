// SPDX-License-Identifier: Apache-2.0
// Double-buffered streaming .tzdb fixed-width GPU-compressed ingestion (TENZZA_COL_FIXED_COMP):
//   - Direct GPU TZDB RLE conversion, FOR+BP encoding, and in-place narrow flat compaction
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/fixed_comp_internal.hpp"
#include "runtime/fast_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <condition_variable>
#include <thread>

namespace tenzza::storage::internal {
using namespace fixed_comp_detail;

namespace {
__global__ void WarmupFixedCompTzdbUploadNoopKernel() {}
} // namespace

using TzdbFixedWaveReadFn = int (*)(void *ctx, uint32_t rg_begin, uint32_t rg_end,
                                    uint8_t *dst_pinned_4k, size_t dst_cap,
                                    ::TzdbFixedDecodeChunkDesc *wave_descs,
                                    size_t *out_bytes_written);

struct TzdbRleGpuJob {
    uint64_t src_offset;
    uint64_t dst_payload_off;
    uint32_t dst_prefix_off;
    uint32_t max_runs;
    uint32_t src_bytes;
    uint32_t row_count;
    uint8_t use_inner;
    uint8_t _pad[3];
};

struct TzdbRleGpuOutMeta {
    uint32_t num_runs;
    uint32_t aux_off;
    uint32_t seg_bytes;
    uint32_t status; // 0 = OK, 1 = run length > 65535 (needs host split), 2 = corrupt/overflow
};

struct TzdbForBpEncodeJob {
    uint64_t src_row_off;
    uint64_t dst_payload_off;
    uint64_t frame_raw;
    uint64_t valid_off;
    uint32_t row_count;
    uint32_t num_groups;
    uint32_t group_stride;
    uint32_t aux_off;
    uint32_t group_start_gid;
    uint8_t bit_width;
    uint8_t has_valid;
    uint8_t _pad[2];
};

struct TzdbNarrowFlatJob {
    uint64_t src_row_off;
    uint64_t dst_payload_off;
    uint64_t valid_off;
    uint32_t row_count;
    uint32_t tile_start;
    uint8_t has_valid;
    uint8_t _pad[7];
};

struct TzdbValidCopyJob {
    uint64_t src_byte_off;
    uint64_t dst_valid_off;
    uint32_t valid_bytes;
    uint32_t _pad;
};

__global__ void CopyTzdbValidBitsBatchKernel(const TzdbValidCopyJob *__restrict__ jobs,
                                             uint32_t num_jobs,
                                             const uint8_t *__restrict__ d_inner,
                                             uint64_t *__restrict__ d_valid_bits) {
    const uint32_t tx = threadIdx.x;
    for (uint32_t j = blockIdx.x; j < num_jobs; j += gridDim.x) {
        const TzdbValidCopyJob job = jobs[j];
        const uint8_t *src = d_inner + job.src_byte_off;
        uint64_t *dst = d_valid_bits + (job.dst_valid_off >> 3u);
        const uint32_t nwords = job.valid_bytes >> 3u;
        for (uint32_t w = tx; w < nwords; w += 256u) {
            dst[w] = ReadUnalignedU64(src + static_cast<size_t>(w) * 8u);
        }
    }
}

__device__ __forceinline__ uint32_t ReadU32UnalignedDev(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__host__ __device__ __forceinline__ void WriteUnalignedRawU(uint8_t *p, uint64_t v, uint8_t w) {
    for (uint8_t b = 0u; b < w; ++b) {
        p[b] = static_cast<uint8_t>((v >> (static_cast<uint32_t>(b) * 8u)) & 0xFFULL);
    }
}

__global__ void ConvertTzdbRleBatchKernel(
    const TzdbRleGpuJob *__restrict__ jobs, uint32_t num_jobs,
    const uint8_t *__restrict__ d_src, const uint8_t *__restrict__ d_rle_inner,
    uint8_t *__restrict__ d_payload, uint32_t *__restrict__ d_rle_prefix,
    uint8_t src_width, uint8_t src_is_signed, uint8_t dst_width,
    TzdbRleGpuOutMeta *__restrict__ d_out_meta) {
    const uint32_t j = blockIdx.x;
    if (j >= num_jobs) return;
    const uint32_t tx = threadIdx.x;
    const TzdbRleGpuJob job = jobs[j];

    __shared__ uint32_t s_hdr[4]; // [0]=num_runs, [1]=aux_off, [2]=seg_bytes, [3]=hdr_bad
    if (tx == 0u) {
        s_hdr[0] = 0u;
        s_hdr[1] = 0u;
        s_hdr[2] = 0u;
        s_hdr[3] = 0u;
        const uint8_t *in_base = (job.use_inner != 0u) ? d_rle_inner : d_src;
        if (in_base == nullptr || job.src_bytes < sizeof(TzdbInnerRleHeader)) {
            s_hdr[3] = 2u;
        } else {
            const uint8_t *hp = in_base + job.src_offset;
            const uint32_t n = ReadU32UnalignedDev(hp + 0u);
            const uint32_t eb = ReadU32UnalignedDev(hp + 4u);
            const uint32_t nr = ReadU32UnalignedDev(hp + 8u);
            const uint64_t vpadded =
                ((static_cast<uint64_t>(n) * static_cast<uint64_t>(src_width)) + 3ULL) & ~3ULL;
            const uint64_t need_in = static_cast<uint64_t>(sizeof(TzdbInnerRleHeader)) + vpadded +
                                     static_cast<uint64_t>(n) * 4ULL;
            if (n == 0u || n > job.max_runs || eb != static_cast<uint32_t>(src_width) ||
                nr != job.row_count || need_in > static_cast<uint64_t>(job.src_bytes)) {
                s_hdr[3] = 2u;
            } else {
                s_hdr[0] = n;
            }
        }
    }
    __syncthreads();
    if (s_hdr[3] != 0u) {
        if (tx == 0u) {
            d_out_meta[j] = TzdbRleGpuOutMeta{0u, 0u, 0u, s_hdr[3]};
        }
        return;
    }

    const uint32_t n = s_hdr[0];
    const uint64_t vpadded =
        ((static_cast<uint64_t>(n) * static_cast<uint64_t>(src_width)) + 3ULL) & ~3ULL;
    const uint8_t *in_base = (job.use_inner != 0u) ? d_rle_inner : d_src;
    const uint8_t *src_vals = in_base + job.src_offset + sizeof(TzdbInnerRleHeader);
    const uint8_t *src_lens_bytes = src_vals + vpadded;

    __shared__ uint32_t s_scan[256];
    __shared__ uint64_t s_scan64[256];
    __shared__ uint64_t s_row64[256];
    __shared__ uint32_t s_carry;
    __shared__ uint32_t s_bad;
    __shared__ uint32_t s_out_n;
    if (tx == 0u) {
        s_carry = 0u;
        s_bad = 0u;
        s_out_n = 0u;
    }
    __syncthreads();

    // Pre-pass: overflow-safe uint64_t count of total uint16_t output runs and total rows.
    uint64_t local_pieces = 0ULL;
    uint64_t local_rows = 0ULL;
    for (uint32_t i = tx; i < n; i += 256u) {
        const uint32_t v = ReadU32UnalignedDev(src_lens_bytes + static_cast<size_t>(i) * 4u);
        if (v == 0u || v > job.row_count) {
            atomicOr(&s_bad, 1u);
        } else {
            local_pieces += static_cast<uint64_t>((v - 1u) / 65535u) + 1ULL;
            local_rows += static_cast<uint64_t>(v);
        }
    }
    s_scan64[tx] = local_pieces;
    s_row64[tx] = local_rows;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_scan64[tx] += s_scan64[tx + off];
            s_row64[tx] += s_row64[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        const uint64_t out_n64 = s_scan64[0];
        const uint64_t tot_rows64 = s_row64[0];
        if (s_bad != 0u || out_n64 == 0ULL || out_n64 > static_cast<uint64_t>(job.max_runs) ||
            tot_rows64 != static_cast<uint64_t>(job.row_count)) {
            s_hdr[3] = 2u;
        } else {
            const uint32_t out_n32 = static_cast<uint32_t>(out_n64);
            s_out_n = out_n32;
            s_hdr[1] = (8u + out_n32 * static_cast<uint32_t>(dst_width) + 1u) & ~1u;
            s_hdr[2] = s_hdr[1] + out_n32 * static_cast<uint32_t>(sizeof(uint16_t));
        }
    }
    __syncthreads();
    if (s_hdr[3] != 0u) {
        if (tx == 0u) d_out_meta[j] = TzdbRleGpuOutMeta{0u, 0u, 0u, s_hdr[3]};
        return;
    }

    const uint32_t out_n = s_out_n;
    const uint32_t dst_aux_off = s_hdr[1];
    const uint32_t dst_seg_bytes = s_hdr[2];
    uint8_t *dst_seg = d_payload + job.dst_payload_off;
    if (tx < 8u) dst_seg[tx] = 0u;
    uint8_t *dst_vals = dst_seg + 8u;
    uint16_t *dst_lens = reinterpret_cast<uint16_t *>(dst_seg + dst_aux_off);
    uint32_t *dst_pref = d_rle_prefix + job.dst_prefix_off;

    if (out_n == n) {
        // Fast path: every run length fits in uint16_t (<= 65535).
        if (dst_width == src_width) {
            const uint32_t val_bytes = n * static_cast<uint32_t>(src_width);
            if ((reinterpret_cast<uintptr_t>(src_vals) & 3u) == 0u) {
                const uint32_t val_words = val_bytes >> 2u;
                const uint32_t *sv_w = reinterpret_cast<const uint32_t *>(src_vals);
                uint32_t *dv_w = reinterpret_cast<uint32_t *>(dst_vals);
                for (uint32_t i = tx; i < val_words; i += 256u) dv_w[i] = sv_w[i];
                for (uint32_t b = (val_words << 2u) + tx; b < val_bytes; b += 256u) {
                    dst_vals[b] = src_vals[b];
                }
            } else {
                for (uint32_t b = tx; b < val_bytes; b += 256u) dst_vals[b] = src_vals[b];
            }
        } else {
            for (uint32_t i = tx; i < n; i += 256u) {
                const uint64_t raw =
                    ReadUnalignedRawU(src_vals + static_cast<size_t>(i) * src_width, src_width);
                const uint64_t ext = static_cast<uint64_t>(ExtendFixedRaw(raw, src_width, src_is_signed));
                WriteUnalignedRawU(dst_vals + static_cast<size_t>(i) * dst_width, ext, dst_width);
            }
        }
        for (uint32_t i = tx; i < n; i += 256u) {
            dst_lens[i] = static_cast<uint16_t>(
                ReadU32UnalignedDev(src_lens_bytes + static_cast<size_t>(i) * 4u));
        }
        __syncthreads();
    } else {
        // Long-run path: split any uint32_t run > 65535 into <= 65535 GPU sub-runs.
        uint32_t out_carry = 0u;
        for (uint32_t base = 0u; base < n; base += 256u) {
            const uint32_t idx = base + tx;
            uint32_t v = 0u;
            uint32_t pcs = 0u;
            if (idx < n) {
                v = ReadU32UnalignedDev(src_lens_bytes + static_cast<size_t>(idx) * 4u);
                pcs = ((v - 1u) / 65535u) + 1u;
            }
            s_scan[tx] = pcs;
            __syncthreads();
            for (uint32_t off = 1u; off < 256u; off <<= 1u) {
                const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
                __syncthreads();
                s_scan[tx] += add;
                __syncthreads();
            }
            const uint32_t out_beg = out_carry + (s_scan[tx] - pcs);
            if (idx < n) {
                const uint64_t raw =
                    ReadUnalignedRawU(src_vals + static_cast<size_t>(idx) * src_width, src_width);
                const uint64_t ext = (dst_width == src_width)
                                         ? raw
                                         : static_cast<uint64_t>(ExtendFixedRaw(raw, src_width, src_is_signed));
                uint32_t rem = v;
                for (uint32_t p = 0u; p < pcs; ++p) {
                    const uint32_t sl = (rem > 65535u) ? 65535u : rem;
                    WriteUnalignedRawU(dst_vals + static_cast<size_t>(out_beg + p) * dst_width, ext, dst_width);
                    dst_lens[out_beg + p] = static_cast<uint16_t>(sl);
                    rem -= sl;
                }
            }
            out_carry += s_scan[255];
            __syncthreads();
        }
    }

    // 2. Exact exclusive prefix sum over dst_lens[0..out_n) in tiles of 256.
    for (uint32_t base = 0u; base < out_n; base += 256u) {
        const uint32_t idx = base + tx;
        const uint32_t v = (idx < out_n) ? static_cast<uint32_t>(dst_lens[idx]) : 0u;
        s_scan[tx] = v;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
            __syncthreads();
            s_scan[tx] += add;
            __syncthreads();
        }
        const uint32_t tile_carry = s_carry;
        if (idx < out_n) {
            dst_pref[idx] = tile_carry + (s_scan[tx] - v);
        }
        __syncthreads();
        if (tx == 255u) {
            s_carry = tile_carry + s_scan[255];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        dst_pref[out_n] = s_carry;
        const uint32_t st = (s_bad != 0u || s_carry != job.row_count) ? 1u : 0u;
        d_out_meta[j] = TzdbRleGpuOutMeta{out_n, dst_aux_off, dst_seg_bytes, st};
    }
}

// Single-pass GPU FOR BitPacking encoder producing bit-exact TENZZA_FIXED_SEG_BITPACKING
// (TENZZA_BP_FOR, 2048-row groups, 32-element LSB-first sub-blocks) directly into d_payload.
// Supports nullable segments via d_valid_bits: NULL row slots encode deterministic 0-delta.
__global__ void EncodeForBpBatchKernel(const TzdbForBpEncodeJob *__restrict__ jobs,
                                       uint32_t num_jobs, uint32_t total_groups,
                                       const uint8_t *__restrict__ d_wave_wide,
                                       const uint64_t *__restrict__ d_valid_bits,
                                       uint8_t *__restrict__ d_payload,
                                       uint8_t src_w, uint8_t src_sgn, uint8_t dst_w) {
    __shared__ uint32_t s_bp[512];
    const uint32_t tx = threadIdx.x;
    const uint32_t sb_loc = tx >> 5u;
    const uint32_t lane = tx & 31u;

    for (uint32_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
        uint32_t lo = 0u, hi = num_jobs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (jobs[mid].group_start_gid <= gid) lo = mid;
            else hi = mid;
        }
        const TzdbForBpEncodeJob job = jobs[lo];
        const uint32_t g = gid - job.group_start_gid;
        const uint32_t g_row0 = g * kBpGroupSize;
        const uint32_t g_rows = (g_row0 + kBpGroupSize < job.row_count)
                                    ? kBpGroupSize
                                    : (job.row_count - g_row0);
        const uint32_t bw = static_cast<uint32_t>(job.bit_width);
        const uint32_t off_g = 8u + g * job.group_stride;
        uint8_t *seg_base = d_payload + job.dst_payload_off;
        const uint64_t *vwords =
            (job.has_valid != 0u && d_valid_bits != nullptr)
                ? (d_valid_bits + (job.valid_off >> 3u))
                : nullptr;

        if (tx == 0u) {
            if (g == 0u) {
                for (uint32_t z = 0u; z < 8u; ++z) seg_base[z] = 0u;
            }
            WriteUnalignedRawU(seg_base + off_g, job.frame_raw, dst_w);
            WriteUnalignedRawU(seg_base + off_g + dst_w, static_cast<uint64_t>(bw), dst_w);
            const uint32_t enc =
                (static_cast<uint32_t>(TENZZA_BP_FOR) << 24u) | (off_g & 0x00FFFFFFu);
            WriteUnalignedRawU(seg_base + job.aux_off - (g + 1u) * 4u,
                               static_cast<uint64_t>(enc), 4u);
        }

        const uint64_t mask = (bw < 64u) ? ((1ULL << bw) - 1ULL) : (~0ULL);
        for (uint32_t t0 = 0u; t0 < g_rows; t0 += 256u) {
            const uint32_t t_rows = (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
            const uint32_t nsubs = (t_rows + 31u) >> 5u;
            const uint32_t total_words = nsubs * bw;
            for (uint32_t i = tx; i < total_words; i += 256u) {
                s_bp[i] = 0u;
            }
            __syncthreads();

            if (tx < t_rows) {
                const uint32_t local_row = g_row0 + t0 + tx;
                uint64_t u = 0ULL;
                if (vwords == nullptr ||
                    (((vwords[local_row >> 6u] >> (local_row & 63u)) & 1ULL) != 0ULL)) {
                    const uint64_t src_row =
                        job.src_row_off + static_cast<uint64_t>(local_row);
                    const uint64_t raw =
                        ReadAlignedRawU(d_wave_wide + static_cast<size_t>(src_row) * src_w, src_w);
                    const int64_t sv = ExtendFixedRaw(raw, src_w, src_sgn);
                    u = (static_cast<uint64_t>(sv) - job.frame_raw) & mask;
                }
                if (u != 0ULL) {
                    const uint32_t bit_pos = lane * bw;
                    const uint32_t widx = bit_pos >> 5u;
                    const uint32_t shift = bit_pos & 31u;
                    uint32_t *words = s_bp + sb_loc * bw;
                    atomicOr(&words[widx], static_cast<uint32_t>(u << shift));
                    if (shift + bw > 32u) {
                        atomicOr(&words[widx + 1u], static_cast<uint32_t>(u >> (32u - shift)));
                    }
                    if (shift + bw > 64u) {
                        atomicOr(&words[widx + 2u], static_cast<uint32_t>(u >> (64u - shift)));
                    }
                }
            }
            __syncthreads();

            const uint32_t sub0 = t0 >> 5u;
            uint8_t *dst_packed =
                seg_base + off_g + 2u * dst_w + static_cast<size_t>(sub0) * 4u * bw;
            const uint8_t *src_bytes = reinterpret_cast<const uint8_t *>(s_bp);
            const uint32_t nbytes = total_words * 4u;
            for (uint32_t b = tx; b < nbytes; b += 256u) {
                dst_packed[b] = src_bytes[b];
            }
            __syncthreads();
        }
    }
}

__global__ void NarrowFlatCopyBatchKernel(const TzdbNarrowFlatJob *__restrict__ jobs,
                                          uint32_t num_jobs, uint32_t total_tiles,
                                          const uint8_t *__restrict__ d_wave_wide,
                                          const uint64_t *__restrict__ d_valid_bits,
                                          uint8_t *__restrict__ d_payload,
                                          uint8_t src_w, uint8_t src_sgn, uint8_t dst_w) {
    const uint32_t tx = threadIdx.x;
    for (uint32_t tid_blk = blockIdx.x; tid_blk < total_tiles; tid_blk += gridDim.x) {
        uint32_t lo = 0u, hi = num_jobs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (jobs[mid].tile_start <= tid_blk) lo = mid;
            else hi = mid;
        }
        const TzdbNarrowFlatJob job = jobs[lo];
        const uint32_t tile = tid_blk - job.tile_start;
        const uint32_t off = tile * 2048u;
        const uint32_t take = (off + 2048u < job.row_count) ? 2048u : (job.row_count - off);
        const uint8_t *src_base =
            d_wave_wide + static_cast<size_t>(job.src_row_off + off) * src_w;
        uint8_t *dst_base = d_payload + job.dst_payload_off + static_cast<size_t>(off) * dst_w;
        const uint64_t *vwords =
            (job.has_valid != 0u && d_valid_bits != nullptr)
                ? (d_valid_bits + (job.valid_off >> 3u))
                : nullptr;

        if (dst_w == 1u) {
            auto *dp = reinterpret_cast<int8_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint32_t lr = off + i;
                if (vwords != nullptr && (((vwords[lr >> 6u] >> (lr & 63u)) & 1ULL) == 0ULL)) {
                    dp[i] = 0;
                } else {
                    const uint64_t raw =
                        ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                    dp[i] = static_cast<int8_t>(ExtendFixedRaw(raw, src_w, src_sgn));
                }
            }
        } else if (dst_w == 2u) {
            auto *dp = reinterpret_cast<int16_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint32_t lr = off + i;
                if (vwords != nullptr && (((vwords[lr >> 6u] >> (lr & 63u)) & 1ULL) == 0ULL)) {
                    dp[i] = 0;
                } else {
                    const uint64_t raw =
                        ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                    dp[i] = static_cast<int16_t>(ExtendFixedRaw(raw, src_w, src_sgn));
                }
            }
        } else if (dst_w == 4u) {
            auto *dp = reinterpret_cast<int32_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint32_t lr = off + i;
                if (vwords != nullptr && (((vwords[lr >> 6u] >> (lr & 63u)) & 1ULL) == 0ULL)) {
                    dp[i] = 0;
                } else {
                    const uint64_t raw =
                        ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                    dp[i] = static_cast<int32_t>(ExtendFixedRaw(raw, src_w, src_sgn));
                }
            }
        } else {
            auto *dp = reinterpret_cast<uint64_t *>(dst_base);
            for (uint32_t i = tx; i < take; i += 256u) {
                const uint32_t lr = off + i;
                if (vwords != nullptr && (((vwords[lr >> 6u] >> (lr & 63u)) & 1ULL) == 0ULL)) {
                    dp[i] = 0ULL;
                } else {
                    const uint64_t raw =
                        ReadAlignedRawU(src_base + static_cast<size_t>(i) * src_w, src_w);
                    dp[i] = raw;
                }
            }
        }
    }
}

static bool CompactNarrowFixedCompInPlace(GpuFixedCompCol &col, uint8_t dst_w, hipStream_t stream,
                                          uint8_t *pinned_stage = nullptr,
                                          size_t pinned_cap = 0u) {
    if (col.total_rows == 0ULL || col.num_segs == 0u || col.has_null || !col.d_segs) {
        return false;
    }
    if (dst_w != 1u && dst_w != 2u && dst_w != 4u && dst_w != 8u) return false;

    const size_t narrow_payload = std::max<size_t>(
        256u, Align256(static_cast<size_t>(col.total_rows) * static_cast<size_t>(dst_w)));
    uint8_t *d_narrow = nullptr;
    if (!StoreAllocWithEvict(&d_narrow, narrow_payload, nullptr)) {
        return false;
    }

    constexpr uint64_t kMaxChunkRows = 1ULL << 30;
    for (uint64_t off = 0ULL; off < col.total_rows; off += kMaxChunkRows) {
        const uint32_t take =
            static_cast<uint32_t>(std::min<uint64_t>(kMaxChunkRows, col.total_rows - off));
        if (UnpackFixedCompTile(col, off, take, dst_w,
                                d_narrow + static_cast<size_t>(off) * dst_w, nullptr,
                                stream) != 0) {
            (void)hipStreamSynchronize(stream);
            (void)hipFree(d_narrow);
            return false;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        (void)hipFree(d_narrow);
        return false;
    }

    if (col.d_payload) {
        (void)hipFree(col.d_payload);
    }
    if (col.d_rle_prefix) {
        (void)hipFree(col.d_rle_prefix);
    }
    col.d_payload = d_narrow;
    col.payload_bytes = narrow_payload;
    col.d_rle_prefix = nullptr;
    col.rle_prefix_count = 0u;
    col.src_width = dst_w;
    col.is_signed = true;
    col.rle_row_fraction = 0.0f;

    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        FixedCompSegDesc &seg = col.h_segs[s];
        seg.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
        seg.src_width = dst_w;
        seg.is_signed = 1u;
        seg.seg_has_null = 0u;
        seg.valid_kind = TENZZA_VALID_ALL_VALID;
        seg.payload_off = seg.row_start * static_cast<uint64_t>(dst_w);
        seg.payload_bytes =
            static_cast<uint32_t>(static_cast<uint64_t>(seg.row_count) * static_cast<uint64_t>(dst_w));
        seg.aux_off = 0u;
        seg.entry_count = 0u;
        seg.rle_prefix_off = 0u;
        seg.valid_off = 0ULL;
        seg.valid_bytes = 0u;
    }

    const size_t alloc_segs =
        Align256(static_cast<size_t>(col.num_segs) * sizeof(FixedCompSegDesc));
    col.vram_bytes = narrow_payload + alloc_segs;

    const size_t segs_h2d_bytes =
        static_cast<size_t>(col.num_segs) * sizeof(FixedCompSegDesc);
    const void *segs_src = col.h_segs.data();
    if (pinned_stage != nullptr && segs_h2d_bytes <= pinned_cap) {
        std::memcpy(pinned_stage, col.h_segs.data(), segs_h2d_bytes);
        segs_src = pinned_stage;
    }
    if (hipMemcpyAsync(col.d_segs, segs_src, segs_h2d_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    return true;
}

struct TzdbAsyncOuterChunkReq {
    uint64_t src_offset;
    uint32_t compressed_bytes;
    uint32_t uncompressed_bytes;
    uint8_t outer_codec;
    uint8_t validity_mode;
};

void *TzdbAsyncOuterRingBegin(hipStream_t stream);
void TzdbAsyncOuterRingDestroy(void *ring_opaque);
int32_t TzdbAsyncOuterRingEnqueue(void *ring_opaque, int ring_slot,
                                  const TzdbAsyncOuterChunkReq *reqs, uint32_t num_reqs,
                                  const uint8_t *d_src_buf, const uint8_t *h_src_buf,
                                  size_t src_total_bytes, hipStream_t stream,
                                  uint8_t **out_d_inner_ptr, size_t *out_inner_bytes,
                                  uint64_t *out_inner_offsets);
int32_t TzdbAsyncOuterRingCheckErrorAndEnd(void *ring_opaque, hipStream_t stream);
void TzdbAsyncOuterRingMarkSynced(void *ring_opaque);

// Immortal 4-slot pool of non-blocking copy streams & events for 4-stage fixed streaming overlap.
constexpr int kFixedPipeRingSlots = 3;

struct FixedAsyncPipeSlot {
    hipStream_t copy_stream = nullptr;
    hipEvent_t h2d_done[kFixedPipeRingSlots] = {nullptr, nullptr, nullptr};
    hipEvent_t compute_done[kFixedPipeRingSlots] = {nullptr, nullptr, nullptr};
    bool ready = false;
};

struct FixedAsyncPipePool {
    static constexpr uint32_t kNumSlots = 4u;
    std::mutex mu;
    uint32_t busy_mask = 0u;
    FixedAsyncPipeSlot slots[kNumSlots]{};

    static FixedAsyncPipePool &Instance() {
        static auto *inst = new FixedAsyncPipePool();
        return *inst;
    }
};

struct FixedAsyncPipeLease {
    hipStream_t copy_stream = nullptr;
    hipStream_t compute_stream = nullptr;
    hipEvent_t h2d_done[kFixedPipeRingSlots] = {nullptr, nullptr, nullptr};
    hipEvent_t compute_done[kFixedPipeRingSlots] = {nullptr, nullptr, nullptr};
    int slot_idx = -1;
    bool owned = false;
    bool dirty = false;

    bool Acquire(hipStream_t comp_stream) {
        compute_stream = comp_stream;
        auto &pool = FixedAsyncPipePool::Instance();
        int picked = -1;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (uint32_t i = 0u; i < FixedAsyncPipePool::kNumSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
        }
        if (picked >= 0) {
            auto &sl = pool.slots[picked];
            if (!sl.ready) {
                bool ok = (hipStreamCreateWithFlags(&sl.copy_stream, hipStreamNonBlocking) ==
                           hipSuccess);
                for (int k = 0; ok && k < kFixedPipeRingSlots; ++k) {
                    ok = (hipEventCreateWithFlags(&sl.h2d_done[k], hipEventDisableTiming) ==
                          hipSuccess) &&
                         (hipEventCreateWithFlags(&sl.compute_done[k], hipEventDisableTiming) ==
                          hipSuccess);
                }
                if (!ok) {
                    (void)hipGetLastError();
                    if (sl.copy_stream) {
                        (void)hipStreamDestroy(sl.copy_stream);
                        sl.copy_stream = nullptr;
                    }
                    for (int k = 0; k < kFixedPipeRingSlots; ++k) {
                        if (sl.h2d_done[k]) {
                            (void)hipEventDestroy(sl.h2d_done[k]);
                            sl.h2d_done[k] = nullptr;
                        }
                        if (sl.compute_done[k]) {
                            (void)hipEventDestroy(sl.compute_done[k]);
                            sl.compute_done[k] = nullptr;
                        }
                    }
                    std::lock_guard<std::mutex> lk(pool.mu);
                    pool.busy_mask &= ~(1u << static_cast<uint32_t>(picked));
                    return false;
                }
                sl.ready = true;
            }
            slot_idx = picked;
            copy_stream = sl.copy_stream;
            for (int k = 0; k < kFixedPipeRingSlots; ++k) {
                h2d_done[k] = sl.h2d_done[k];
                compute_done[k] = sl.compute_done[k];
            }
            return true;
        }
        owned = true;
        bool ok = (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) == hipSuccess);
        for (int k = 0; ok && k < kFixedPipeRingSlots; ++k) {
            ok = (hipEventCreateWithFlags(&h2d_done[k], hipEventDisableTiming) == hipSuccess) &&
                 (hipEventCreateWithFlags(&compute_done[k], hipEventDisableTiming) == hipSuccess);
        }
        if (!ok) {
            (void)hipGetLastError();
            Release();
            return false;
        }
        return true;
    }

    void MarkDirty() { dirty = true; }
    void ClearDirty() { dirty = false; }

    void Release() {
        if (dirty) {
            if (copy_stream) (void)hipStreamSynchronize(copy_stream);
            if (compute_stream) (void)hipStreamSynchronize(compute_stream);
            (void)hipGetLastError();
            dirty = false;
        }
        if (owned) {
            for (int k = 0; k < kFixedPipeRingSlots; ++k) {
                if (h2d_done[k]) {
                    (void)hipEventDestroy(h2d_done[k]);
                    h2d_done[k] = nullptr;
                }
                if (compute_done[k]) {
                    (void)hipEventDestroy(compute_done[k]);
                    compute_done[k] = nullptr;
                }
            }
            if (copy_stream) {
                (void)hipStreamDestroy(copy_stream);
                copy_stream = nullptr;
            }
            owned = false;
        }
        if (slot_idx >= 0) {
            auto &pool = FixedAsyncPipePool::Instance();
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx));
            slot_idx = -1;
        }
        copy_stream = nullptr;
        compute_stream = nullptr;
    }

    ~FixedAsyncPipeLease() { Release(); }
};

// Cross-TU device-pool allocation wrappers declared in fixed_comp_internal.hpp
// (used by fixed_comp_unpack.hip); directly backed by canonical tenzza_device_alloc/free.
bool TryAllocViaOptionalDevicePool(void **out_ptr, size_t bytes) {
    if (!out_ptr || bytes == 0u) return false;
    *out_ptr = nullptr;
    void *p = nullptr;
    if (tenzza_device_alloc(static_cast<uint64_t>(bytes), &p, 0) == TENZZA_PRIM_OK &&
        p != nullptr) {
        *out_ptr = p;
        return true;
    }
    return false;
}

void FreeViaOptionalDevicePool(void *ptr) {
    if (!ptr) return;
    (void)tenzza_device_free(ptr, 0);
}

// Eviction-aware device scratch owner for TZDB fixed-width streaming upload.
// Primary path delegates directly to canonical StreamScopedDeviceBuf (unified DevicePool slabs
// with zero-stall DeviceFreeOnStream when sync_stream is bound); falls back to
// StoreAllocWithEvict(..., protect) with SyncStreamOnDevice before hipFree.
struct FixedEvictStoreBuf {
    uint8_t *ptr = nullptr;
    size_t cap = 0u;
    hipStream_t sync_stream = nullptr;
    tenzza::runtime::StreamScopedDeviceBuf pool_buf;

    FixedEvictStoreBuf() = default;
    FixedEvictStoreBuf(const FixedEvictStoreBuf &) = delete;
    FixedEvictStoreBuf &operator=(const FixedEvictStoreBuf &) = delete;

    void BindStream(hipStream_t s) noexcept {
        sync_stream = s;
        if (pool_buf.ptr != nullptr && s != nullptr) {
            pool_buf.BindStream(s);
        }
    }

    void MarkSynced() noexcept {
        sync_stream = nullptr;
        if (pool_buf.ptr != nullptr) {
            pool_buf.MarkSynced();
        }
    }

    void Reset() noexcept {
        if (pool_buf.ptr != nullptr) {
            if (sync_stream != nullptr &&
                (!pool_buf.stream_bound || pool_buf.stream != sync_stream)) {
                pool_buf.BindStream(sync_stream);
            }
            pool_buf.Reset();
            ptr = nullptr;
            cap = 0u;
            sync_stream = nullptr;
            return;
        }
        if (ptr != nullptr) {
            if (sync_stream != nullptr) {
                tenzza::runtime::SyncStreamOnDevice(0, sync_stream);
            }
            (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0u;
            sync_stream = nullptr;
        }
    }

    bool Alloc(size_t bytes, const void *protect = nullptr) {
        Reset();
        const size_t need = std::max<size_t>(256u, Align256(bytes));
        if (pool_buf.Alloc(static_cast<uint64_t>(need), 0)) {
            ptr = pool_buf.As<uint8_t>();
            cap = need;
            return true;
        }
        pool_buf.Reset();
        uint8_t *sp = nullptr;
        if (!StoreAllocWithEvict(&sp, need, protect)) return false;
        ptr = sp;
        cap = need;
        return true;
    }

    ~FixedEvictStoreBuf() { Reset(); }
};

static std::shared_ptr<GpuFixedCompCol> BuildTzdbFixedCompColStreamImpl(
    const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks, uint64_t total_rows,
    int32_t has_null_i, int32_t col_type, TzdbFixedWaveReadFn wave_read_fn, void *wave_ctx) {
    (void)has_null_i;
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        !wave_read_fn) {
        return nullptr;
    }

    uint8_t src_width = 0u;
    bool is_signed = false;
    bool is_floating = false;
    if (!ResolveTzdbFixedType(col_type, src_width, is_signed, is_floating)) return nullptr;
    if (!EnsureDevice0()) return nullptr;

    auto col = std::make_shared<GpuFixedCompCol>();
    col->total_rows = total_rows;
    col->src_width = src_width;
    col->is_signed = is_signed;
    col->h_segs.reserve(num_chunks);
    col->h_seg_min.reserve(num_chunks);
    col->h_seg_max.reserve(num_chunks);

    struct DecItem {
        uint32_t chunk_idx;
        uint32_t seg_idx;
        uint64_t slot_row_off;
        uint64_t bp_frame_raw;
        uint32_t bp_num_groups;
        uint32_t bp_group_stride;
        uint32_t bp_aux_off;
        uint8_t bp_bit_width;
        bool is_bp;
    };
    std::vector<DecItem> dec_items;
    dec_items.reserve(num_chunks);

    std::vector<int32_t> chunk_to_dec(num_chunks, -1);
    std::vector<int32_t> chunk_to_const_seg(num_chunks, -1);
    std::vector<int32_t> chunk_to_valid_only_seg(num_chunks, -1);
    std::vector<int32_t> chunk_to_rle_seg(num_chunks, -1);
    std::vector<uint32_t> chunk_rle_max_runs(num_chunks, 0u);

    const uint32_t gpu_codec_caps = tenzza_codec_probe();
    auto outer_supported_for_rle = [gpu_codec_caps](uint8_t oc) -> bool {
        if (oc == TENZZA_CODEC_NONE || oc == TENZZA_CODEC_ZSTD) return true;
        if (oc == TENZZA_CODEC_LZ4_RAW) return (gpu_codec_caps & TENZZA_CODEC_CAP_LZ4_RAW) != 0u;
        if (oc == TENZZA_CODEC_SNAPPY) return (gpu_codec_caps & TENZZA_CODEC_CAP_SNAPPY) != 0u;
        if (oc == TENZZA_CODEC_RANS_32) return (gpu_codec_caps & TENZZA_CODEC_CAP_RANS_32) != 0u;
        if (oc == TENZZA_CODEC_LZ4_RANS) return (gpu_codec_caps & TENZZA_CODEC_CAP_LZ4_RANS) != 0u;
        return false;
    };

    const bool int_i64_safe = (!is_floating && (is_signed || src_width < 8u));
    bool all_pre_minmax = int_i64_safe;
    int64_t pre_min = std::numeric_limits<int64_t>::max();
    int64_t pre_max = std::numeric_limits<int64_t>::min();
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            // TZDB chunk ZoneMaps compute min_val/max_val strictly over valid non-NULL rows.
            if (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val) {
                if (c.min_val < pre_min) pre_min = c.min_val;
                if (c.max_val > pre_max) pre_max = c.max_val;
            } else {
                all_pre_minmax = false;
            }
        }
    }
    uint8_t est_narrow_w = src_width;
    if (int_i64_safe && all_pre_minmax && pre_min <= pre_max) {
        if (pre_min >= -128LL && pre_max <= 127LL) est_narrow_w = 1u;
        else if (pre_min >= -32768LL && pre_max <= 32767LL) est_narrow_w = 2u;
        else if (pre_min >= INT32_MIN && pre_max <= INT32_MAX) est_narrow_w = 4u;
        else est_narrow_w = 8u;
    }
    const bool can_narrow =
        (int_i64_safe && all_pre_minmax && pre_min <= pre_max &&
         (is_signed || pre_min >= 0LL) && est_narrow_w < src_width);
    const uint8_t eff_w = can_narrow ? est_narrow_w : src_width;
    const bool eff_signed = is_signed;

    uint64_t accum_rows = 0ULL;
    uint64_t slot_row_off = 0ULL;
    uint64_t valid_cursor = 0ULL;
    uint64_t rle_nonnull_rows = 0ULL;
    size_t total_bp_reserved = 0u;
    size_t total_rle_reserved = 0u;
    size_t total_rle_max_prefix = 0u;
    bool any_bitmask = false;
    bool any_seg_has_null = false;
    bool any_bp_seg = false;
    bool any_valid_only_seg = false;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.elem_bytes != static_cast<uint32_t>(src_width) || c.validity_mode > TZDB_VAL_BITMASK) {
            return nullptr;
        }
        const bool chunk_has_bitmask = (c.validity_mode == TZDB_VAL_BITMASK);
        const uint32_t chunk_vbytes =
            chunk_has_bitmask ? tzdb_valid_bitmask_bytes(c.row_count) : 0u;
        if (chunk_has_bitmask && c.uncompressed_bytes < chunk_vbytes) {
            return nullptr;
        }
        FixedCompSegDesc d{};
        d.row_start = accum_rows;
        d.row_count = c.row_count;
        d.src_width = eff_w;
        d.is_signed = eff_signed ? 1u : 0u;
        const bool seg_mm_ok = (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val);
        if (seg_mm_ok) {
            d.min_val = c.min_val;
            d.max_val = c.max_val;
            d.has_minmax = 1u;
        } else {
            d.min_val = std::numeric_limits<int64_t>::max();
            d.max_val = std::numeric_limits<int64_t>::min();
            d.has_minmax = 0u;
        }

        auto assign_bitmask = [&](FixedCompSegDesc &seg) {
            if (chunk_has_bitmask) {
                seg.valid_kind = TENZZA_VALID_BITMASK;
                seg.seg_has_null = 1u;
                seg.valid_off = valid_cursor;
                seg.valid_bytes = chunk_vbytes;
                valid_cursor += static_cast<uint64_t>(chunk_vbytes);
                any_bitmask = true;
                any_seg_has_null = true;
            } else {
                seg.valid_kind = TENZZA_VALID_ALL_VALID;
                seg.seg_has_null = 0u;
            }
        };

        const uint32_t seg_idx = static_cast<uint32_t>(col->h_segs.size());
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            d.encoding = TENZZA_FIXED_SEG_CONST_ALL_NULL;
            d.valid_kind = TENZZA_VALID_ALL_NULL;
            d.seg_has_null = 1u;
            d.min_val = std::numeric_limits<int64_t>::max();
            d.max_val = std::numeric_limits<int64_t>::min();
            d.has_minmax = 0u;
            any_seg_has_null = true;
        } else if (!chunk_has_bitmask &&
                   (c.inner_codec == TZDB_INNER_CONSTANT ||
                    (seg_mm_ok && c.min_val == c.max_val))) {
            d.encoding = TENZZA_FIXED_SEG_CONST_VAL;
            d.valid_kind = TENZZA_VALID_ALL_VALID;
            d.seg_has_null = 0u;
            if (seg_mm_ok && c.min_val == c.max_val) {
                d.const_val = c.min_val;
            } else {
                chunk_to_const_seg[i] = static_cast<int32_t>(seg_idx);
            }
            rle_nonnull_rows += static_cast<uint64_t>(c.row_count);
        } else if (chunk_has_bitmask && seg_mm_ok && c.min_val == c.max_val) {
            d.encoding = TENZZA_FIXED_SEG_CONST_VAL;
            assign_bitmask(d);
            d.const_val = c.min_val;
            chunk_to_valid_only_seg[i] = static_cast<int32_t>(seg_idx);
            any_valid_only_seg = true;
        } else {
            const size_t chunk_flat_bytes =
                static_cast<size_t>(c.row_count) * static_cast<size_t>(eff_w);

            bool rle_eligible = false;
            size_t chunk_max_runs = 0u;
            size_t chunk_rle_bound = 0u;
            size_t chunk_rle_vram = 0u;
            const uint32_t rle_inner_avail =
                (c.uncompressed_bytes > chunk_vbytes) ? (c.uncompressed_bytes - chunk_vbytes) : 0u;
            if (c.inner_codec == TZDB_INNER_RLE &&
                !is_floating && (seg_mm_ok || (!eff_signed && eff_w == 8u)) &&
                outer_supported_for_rle(c.outer_codec) &&
                rle_inner_avail >= sizeof(TzdbInnerRleHeader)) {
                const uint32_t body_bytes =
                    rle_inner_avail - static_cast<uint32_t>(sizeof(TzdbInnerRleHeader));
                chunk_max_runs =
                    static_cast<size_t>(body_bytes / (static_cast<uint32_t>(src_width) + 4u)) +
                    static_cast<size_t>(c.row_count / 65535u) + 4u;
                chunk_rle_bound =
                    Align256(8u + chunk_max_runs * (static_cast<size_t>(eff_w) + 2u) + 4u);
                chunk_rle_vram = chunk_rle_bound + (chunk_max_runs + 1u) * sizeof(uint32_t);
                // Keep RLE on GPU across 1B/2B/4B/8B integer & temporal columns (both all-valid
                // and nullable) whenever it achieves substantial VRAM reduction.
                const uint64_t rle_max_pct = (eff_w == 8u) ? 70u : 65u;
                rle_eligible = (eff_w <= 8u) &&
                               (chunk_rle_vram * 100u < chunk_flat_bytes * rle_max_pct);
            }

            bool bp_eligible = false;
            uint8_t bp_bw = 0u;
            uint32_t bp_groups = 0u;
            uint32_t bp_stride = 0u;
            uint32_t bp_seg_bytes = 0u;
            size_t bp_vram = 0u;
            if (seg_mm_ok && c.min_val < c.max_val) {
                const uint64_t span =
                    static_cast<uint64_t>(c.max_val) - static_cast<uint64_t>(c.min_val);
                uint32_t bw = 0u;
                for (uint64_t tmp = span; tmp > 0ULL; tmp >>= 1u) {
                    ++bw;
                }
                const uint32_t max_bp_bw =
                    std::min<uint32_t>(56u, static_cast<uint32_t>(eff_w) * 8u - 1u);
                if (bw >= 1u && bw <= max_bp_bw) {
                    const uint32_t ng = (c.row_count + kBpGroupSize - 1u) / kBpGroupSize;
                    const uint32_t gstride =
                        (2u * static_cast<uint32_t>(eff_w) + 256u * bw + 3u) & ~3u;
                    const uint32_t last_rows = c.row_count - (ng - 1u) * kBpGroupSize;
                    const uint32_t last_nsubs = (last_rows + 31u) / 32u;
                    const uint64_t last_off =
                        8ULL + static_cast<uint64_t>(ng - 1u) * static_cast<uint64_t>(gstride);
                    const uint64_t last_end =
                        (last_off + 2ULL * static_cast<uint64_t>(eff_w) +
                         static_cast<uint64_t>(last_nsubs) * 4ULL * static_cast<uint64_t>(bw) +
                         3ULL) &
                        ~3ULL;
                    const uint64_t bp_seg_u64 = last_end + static_cast<uint64_t>(ng) * 4ULL;
                    if (bp_seg_u64 < (15ULL << 20)) {
                        bp_seg_bytes = static_cast<uint32_t>(bp_seg_u64);
                        bp_vram = Align256(static_cast<size_t>(bp_seg_bytes));
                        // Keep FOR BitPacking across 1B/2B/4B/8B integer & temporal columns
                        // (both all-valid and nullable with independent validity bitmasks)
                        // whenever it delivers genuine VRAM savings.
                        const uint64_t bp_max_pct = (eff_w == 8u) ? 72u : 65u;
                        bp_eligible =
                            (eff_w <= 8u) && (bp_vram * 100u < chunk_flat_bytes * bp_max_pct);
                        bp_bw = static_cast<uint8_t>(bw);
                        bp_groups = ng;
                        bp_stride = gstride;
                    }
                }
            }

            if (rle_eligible && (!bp_eligible || chunk_rle_vram <= bp_vram)) {
                d.encoding = TENZZA_FIXED_SEG_RLE;
                assign_bitmask(d);
                d.payload_off =
                    static_cast<uint64_t>(total_rle_reserved); // shifted by rle_payload_base below
                d.rle_prefix_off = static_cast<uint32_t>(total_rle_max_prefix);
                total_rle_reserved += chunk_rle_bound;
                total_rle_max_prefix += chunk_max_runs + 1u;
                chunk_to_rle_seg[i] = static_cast<int32_t>(seg_idx);
                chunk_rle_max_runs[i] = static_cast<uint32_t>(chunk_max_runs);
                if (!chunk_has_bitmask) {
                    rle_nonnull_rows += static_cast<uint64_t>(c.row_count);
                }
            } else if (bp_eligible) {
                d.encoding = TENZZA_FIXED_SEG_BITPACKING;
                assign_bitmask(d);
                d.payload_off =
                    static_cast<uint64_t>(total_bp_reserved); // shifted by bp_payload_base below
                d.payload_bytes = bp_seg_bytes;
                d.aux_off = bp_seg_bytes;
                d.entry_count = bp_groups;
                total_bp_reserved += bp_vram;
                chunk_to_dec[i] = static_cast<int32_t>(dec_items.size());
                dec_items.push_back(DecItem{i, seg_idx, 0ULL, static_cast<uint64_t>(c.min_val),
                                            bp_groups, bp_stride, bp_seg_bytes, bp_bw, true});
                any_bp_seg = true;
            } else {
                d.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
                d.payload_off = slot_row_off * static_cast<uint64_t>(eff_w);
                d.payload_bytes = static_cast<uint32_t>(
                    static_cast<uint64_t>(c.row_count) * static_cast<uint64_t>(eff_w));
                assign_bitmask(d);
                chunk_to_dec[i] = static_cast<int32_t>(dec_items.size());
                dec_items.push_back(DecItem{i, seg_idx, slot_row_off, 0ULL, 0u, 0u, 0u, 0u, false});
                slot_row_off += static_cast<uint64_t>(c.row_count);
            }
        }
        col->h_segs.push_back(d);
        col->h_seg_min.push_back(d.min_val);
        col->h_seg_max.push_back(d.max_val);
        accum_rows += static_cast<uint64_t>(c.row_count);
    }
    if (accum_rows != total_rows || col->h_segs.empty()) return nullptr;

    col->num_segs = static_cast<uint32_t>(col->h_segs.size());
    col->src_width = eff_w;
    col->is_signed = eff_signed;
    col->has_null = any_seg_has_null;
    col->rle_row_fraction =
        static_cast<float>(static_cast<double>(rle_nonnull_rows) / static_cast<double>(total_rows));
    col->bp_supported_checked = true;
    col->bp_supported = true;
    col->has_delta_for = false;

    const size_t flat_payload_bytes =
        (slot_row_off > 0ULL)
            ? Align256(static_cast<size_t>(slot_row_off) * static_cast<size_t>(eff_w))
            : 0u;
    const size_t bp_payload_base = flat_payload_bytes;
    const size_t rle_payload_base = flat_payload_bytes + total_bp_reserved;
    for (auto &seg : col->h_segs) {
        if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            seg.payload_off += static_cast<uint64_t>(bp_payload_base);
        } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            seg.payload_off += static_cast<uint64_t>(rle_payload_base);
        }
    }
    const size_t alloc_payload =
        std::max<size_t>(256u, flat_payload_bytes + total_bp_reserved + total_rle_reserved);
    const size_t alloc_valid =
        any_bitmask ? Align256(static_cast<size_t>(valid_cursor)) : 0u;
    const size_t alloc_segs =
        Align256(static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc));
    const size_t alloc_rle_prefix =
        (total_rle_max_prefix > 0u) ? Align256(total_rle_max_prefix * sizeof(uint32_t)) : 0u;

    col->payload_bytes = alloc_payload;
    col->valid_bytes = alloc_valid;
    col->rle_prefix_count = static_cast<uint32_t>(total_rle_max_prefix);
    col->vram_bytes = alloc_payload + alloc_valid + alloc_segs + alloc_rle_prefix;

    EvictStoreForBudgetOutsideLock(col->vram_bytes);

    if (!StoreAllocWithEvict(&col->d_payload, alloc_payload, nullptr)) return nullptr;
    if (alloc_valid > 0u && !StoreAllocWithEvict(&col->d_valid_bits, alloc_valid, nullptr)) {
        return nullptr;
    }
    if (!StoreAllocWithEvict(&col->d_segs, alloc_segs, nullptr)) return nullptr;
    if (alloc_rle_prefix > 0u &&
        !StoreAllocWithEvict(&col->d_rle_prefix, alloc_rle_prefix, nullptr)) {
        return nullptr;
    }

    size_t est_uncomp_total = 0u;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].validity_mode != TZDB_VAL_ALL_NULL &&
            (chunk_to_dec[i] >= 0 || chunk_to_rle_seg[i] >= 0 ||
             chunk_to_const_seg[i] >= 0 || chunk_to_valid_only_seg[i] >= 0)) {
            est_uncomp_total += static_cast<size_t>(tzdb_align_up_u64(
                std::max<uint64_t>(chunks[i].uncompressed_bytes, chunks[i].compressed_bytes),
                4096u));
        }
    }
    const size_t want_slot = std::min<size_t>(
        tenzza::runtime::fast_pool::DefaultPinnedSlotBytes(),
        std::max<size_t>(8ULL << 20, est_uncomp_total * 2u + (2ULL << 20)));
    tenzza::runtime::fast_pool::PinnedSlotLease slot = tenzza::runtime::fast_pool::AcquirePinnedSlot(want_slot, true);
    if (!slot.valid) return nullptr;

    const bool need_wave_stage = !dec_items.empty() && ((eff_w != src_width) || any_bp_seg);
    bool any_wave_work = !dec_items.empty() || (total_rle_reserved > 0u) || any_valid_only_seg;
    if (!any_wave_work) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            if (chunk_to_const_seg[i] >= 0) {
                any_wave_work = true;
                break;
            }
        }
    }

    if (any_wave_work) {
        if (col->d_valid_bits != nullptr && alloc_valid > 0u) {
            if (hipMemsetAsync(col->d_valid_bits, 0, alloc_valid, slot.stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }

        // Partition chunks into waves matching one-third of the acquired PinnedSlotLease so the
        // 3-slot ring (NVMe N+2 || H2D N+1 || GPU outer-decomp + inner-decode + RLE N) borrows
        // straight from PinnedSlotLease with zero extra hipHostMalloc.
        const size_t kMaxWaveBytes =
            (slot.bytes >= (256ULL << 20)) ? (80ULL << 20)
            : (slot.bytes >= (128ULL << 20)) ? (40ULL << 20)
            : (slot.bytes >= (64ULL << 20)) ? (20ULL << 20)
            : (slot.bytes >= (32ULL << 20)) ? (10ULL << 20)
            : (slot.bytes >= (16ULL << 20)) ? (5ULL << 20)
                                            : (3ULL << 20);
        constexpr size_t kMaxWaveWideBytes = 48ULL << 20;
        struct WaveRange {
            uint32_t c0;
            uint32_t c1;
            size_t need_buf;
            uint64_t dec_rows;
        };
        std::vector<WaveRange> waves;
        size_t max_slot_bytes = 0u;
        uint32_t max_wave_chunks = 0u;
        uint64_t max_wave_dec_rows = 0ULL;
        for (uint32_t c0 = 0u; c0 < num_chunks;) {
            uint32_t c1 = c0;
            size_t w_bytes = 0u;
            uint64_t w_dec_rows = 0ULL;
            while (c1 < num_chunks) {
                const auto &c = chunks[c1];
                const bool chunk_active =
                    (chunk_to_dec[c1] >= 0 || chunk_to_rle_seg[c1] >= 0 ||
                     chunk_to_const_seg[c1] >= 0 || chunk_to_valid_only_seg[c1] >= 0);
                const size_t u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                     ? 0u
                                     : static_cast<size_t>(
                                           tzdb_align_up_u64(c.uncompressed_bytes, 4096u));
                const size_t k = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                     ? 0u
                                     : static_cast<size_t>(
                                           tzdb_align_up_u64(c.compressed_bytes, 4096u));
                const size_t add = std::max<size_t>(u, k) + 8192u;
                const uint64_t dec_add =
                    (chunk_to_dec[c1] >= 0) ? static_cast<uint64_t>(c.row_count) : 0ULL;
                const bool over_pinned = (c1 > c0 && w_bytes + add > kMaxWaveBytes);
                const bool over_wide =
                    (c1 > c0 && need_wave_stage && dec_add > 0ULL &&
                     (w_dec_rows + dec_add) * static_cast<uint64_t>(src_width) >
                         static_cast<uint64_t>(kMaxWaveWideBytes));
                if (over_pinned || over_wide) break;
                if (chunk_active || c.validity_mode != TZDB_VAL_ALL_NULL) {
                    w_bytes += add;
                }
                w_dec_rows += dec_add;
                ++c1;
            }
            const size_t need =
                tzdb_align_up_u64(std::max<size_t>(4096u, w_bytes + 65536u), 4096u);
            waves.push_back(WaveRange{c0, c1, need, w_dec_rows});
            if (need > max_slot_bytes) max_slot_bytes = need;
            if (c1 - c0 > max_wave_chunks) max_wave_chunks = c1 - c0;
            if (w_dec_rows > max_wave_dec_rows) max_wave_dec_rows = w_dec_rows;
            c0 = c1;
        }

        const int num_ring_slots =
            (waves.size() >= static_cast<size_t>(kFixedPipeRingSlots))
                ? kFixedPipeRingSlots
                : std::max<int>(1, static_cast<int>(waves.size()));

        // Strict reverse-order RAII:
        //   outer_ring_guard -> sess_guard -> ring -> d_src_priv -> d_all_rle_out ->
        //   d_rle_jobs_slot -> d_wave_wide -> d_post_jobs -> pipe -> rs -> reader_thr/join_guard
        struct OuterRingGuard {
            void *ring = nullptr;
            ~OuterRingGuard() {
                if (ring) {
                    TzdbAsyncOuterRingDestroy(ring);
                    ring = nullptr;
                }
            }
        } outer_ring_guard{TzdbAsyncOuterRingBegin(slot.stream)};
        if (!outer_ring_guard.ring) return nullptr;

        struct AsyncFixedSessionGuard {
            void *sess = nullptr;
            ~AsyncFixedSessionGuard() {
                if (sess) {
                    TzdbFixedAsyncDestroy(sess);
                    sess = nullptr;
                }
            }
        } sess_guard;
        if (!dec_items.empty()) {
            sess_guard.sess =
                TzdbFixedAsyncBegin(max_wave_chunks, static_cast<void *>(slot.stream));
            if (!sess_guard.sess) return nullptr;
        }

        // 3-slot 4 KiB-aligned pinned host ring buffer: zero-alloc borrow from PinnedSlotLease
        // whenever num_ring_slots * max_slot_bytes <= slot.bytes; falls back to hipHostMalloc only
        // for oversized chunks.
        struct PinnedRing3 {
            uint8_t *buf[kFixedPipeRingSlots] = {nullptr, nullptr, nullptr};
            int nslots = 1;
            size_t cap = 0u;
            bool owned = false;
            bool Init(size_t bytes, int n_slots, uint8_t *pool_pinned, size_t pool_bytes) {
                nslots = std::max<int>(1, std::min<int>(n_slots, kFixedPipeRingSlots));
                const size_t slice =
                    (pool_bytes / static_cast<size_t>(nslots)) & ~static_cast<size_t>(4095u);
                if (pool_pinned != nullptr && bytes <= slice) {
                    for (int s = 0; s < nslots; ++s) {
                        buf[s] = pool_pinned + static_cast<size_t>(s) * slice;
                    }
                    cap = slice;
                    owned = false;
                    return true;
                }
                cap = bytes;
                owned = true;
                for (int s = 0; s < nslots; ++s) {
                    if (hipHostMalloc(&buf[s], bytes, hipHostMallocNonCoherent) != hipSuccess) {
                        (void)hipGetLastError();
                        Free();
                        return false;
                    }
                }
                return true;
            }
            void Free() {
                if (owned) {
                    for (int s = 0; s < kFixedPipeRingSlots; ++s) {
                        if (buf[s]) {
                            (void)hipHostFree(buf[s]);
                            buf[s] = nullptr;
                        }
                    }
                } else {
                    for (int s = 0; s < kFixedPipeRingSlots; ++s) buf[s] = nullptr;
                }
                cap = 0u;
                owned = false;
            }
            ~PinnedRing3() { Free(); }
        } ring;
        if (!ring.Init(max_slot_bytes, num_ring_slots, slot.pinned, slot.bytes)) return nullptr;

        FixedEvictStoreBuf d_src_priv[kFixedPipeRingSlots];
        uint8_t *d_src_slot[kFixedPipeRingSlots] = {nullptr, nullptr, nullptr};
        size_t d_src_slot_cap[kFixedPipeRingSlots] = {0u, 0u, 0u};

        {
            const size_t slice_dev =
                (slot.device_staging_bytes / static_cast<size_t>(num_ring_slots)) &
                ~static_cast<size_t>(255u);
            const size_t want_dev = std::max<size_t>(256u, Align256(max_slot_bytes));
            if (slot.device_staging != nullptr && want_dev <= slice_dev) {
                for (int s = 0; s < num_ring_slots; ++s) {
                    d_src_slot[s] = slot.device_staging + static_cast<size_t>(s) * slice_dev;
                    d_src_slot_cap[s] = slice_dev;
                }
            } else {
                for (int s = 0; s < num_ring_slots; ++s) {
                    if (s == 0 && slot.device_staging != nullptr &&
                        want_dev <= slot.device_staging_bytes) {
                        d_src_slot[0] = slot.device_staging;
                        d_src_slot_cap[0] = slot.device_staging_bytes;
                    } else {
                        if (!d_src_priv[s].Alloc(want_dev, nullptr)) return nullptr;
                        d_src_slot[s] = d_src_priv[s].ptr;
                        d_src_slot_cap[s] = d_src_priv[s].cap;
                    }
                }
            }
        }

        uint32_t total_rle_chunks = 0u;
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            if (chunk_to_rle_seg[i] >= 0) ++total_rle_chunks;
        }
        FixedEvictStoreBuf d_all_rle_out_buf;
        TzdbRleGpuOutMeta *d_all_rle_out = nullptr;
        if (total_rle_chunks > 0u) {
            const size_t out_bytes =
                Align256(static_cast<size_t>(total_rle_chunks) * sizeof(TzdbRleGpuOutMeta));
            if (!d_all_rle_out_buf.Alloc(out_bytes, nullptr)) return nullptr;
            d_all_rle_out = reinterpret_cast<TzdbRleGpuOutMeta *>(d_all_rle_out_buf.ptr);
        }
        FixedEvictStoreBuf d_rle_jobs_slot[kFixedPipeRingSlots];
        std::vector<TzdbRleGpuJob> h_rle_jobs_slot[kFixedPipeRingSlots];
        struct PendingRleFinal {
            uint32_t gi;
            uint32_t rseg;
            uint32_t max_runs;
            uint32_t row_count;
        };
        std::vector<PendingRleFinal> all_rle_finals;
        all_rle_finals.reserve(total_rle_chunks);

        FixedEvictStoreBuf d_wave_wide_buf;
        uint8_t *d_wave_wide = nullptr;
        size_t wave_wide_bytes = 0u;
        if (need_wave_stage && max_wave_dec_rows > 0ULL) {
            wave_wide_bytes = std::max<size_t>(
                256u, Align256(static_cast<size_t>(max_wave_dec_rows) *
                               static_cast<size_t>(src_width)));
            if (!d_wave_wide_buf.Alloc(wave_wide_bytes, nullptr)) return nullptr;
            d_wave_wide = d_wave_wide_buf.ptr;
        }

        FixedEvictStoreBuf d_post_jobs[kFixedPipeRingSlots];
        std::vector<TzdbValidCopyJob> h_valid_jobs_slot[kFixedPipeRingSlots];
        std::vector<TzdbForBpEncodeJob> h_bp_jobs_slot[kFixedPipeRingSlots];
        std::vector<TzdbNarrowFlatJob> h_flat_jobs_slot[kFixedPipeRingSlots];

        FixedAsyncPipeLease pipe;
        if (!pipe.Acquire(slot.stream)) return nullptr;

        bool slot_compute_pending[kFixedPipeRingSlots] = {false, false, false};
        bool slot_h2d_recorded[kFixedPipeRingSlots] = {false, false, false};
        bool any_async_fixed = false;

        auto ensure_post_jobs_slot = [&](int s_slot, size_t need_pj) -> bool {
            if (need_pj == 0u) return true;
            const size_t alloc_pj = std::max<size_t>(256u, need_pj);
            if (alloc_pj > d_post_jobs[s_slot].cap) {
                if (d_post_jobs[s_slot].ptr) {
                    if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return false;
                    }
                    for (int k = 0; k < kFixedPipeRingSlots; ++k) slot_compute_pending[k] = false;
                }
                if (!d_post_jobs[s_slot].Alloc(alloc_pj, nullptr)) return false;
            }
            return true;
        };

        auto launch_wave_post_encode = [&](int s_slot, size_t bp_off, size_t flat_off,
                                           uint32_t total_bp_groups,
                                           uint32_t total_flat_tiles) -> bool {
            const auto &bp_jobs = h_bp_jobs_slot[s_slot];
            const auto &flat_jobs = h_flat_jobs_slot[s_slot];
            if (bp_jobs.empty() && flat_jobs.empty()) return true;
            if (!bp_jobs.empty()) {
                auto *d_bp =
                    reinterpret_cast<TzdbForBpEncodeJob *>(d_post_jobs[s_slot].ptr + bp_off);
                if (hipMemcpyAsync(d_bp, bp_jobs.data(),
                                   bp_jobs.size() * sizeof(TzdbForBpEncodeJob),
                                   hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
                const uint32_t grid = std::min<uint32_t>(total_bp_groups, 65535u);
                EncodeForBpBatchKernel<<<grid, 256, 0, slot.stream>>>(
                    d_bp, static_cast<uint32_t>(bp_jobs.size()), total_bp_groups, d_wave_wide,
                    col->d_valid_bits, col->d_payload, src_width, is_signed ? 1u : 0u, eff_w);
                if (hipGetLastError() != hipSuccess) return false;
            }
            if (!flat_jobs.empty()) {
                auto *d_fl =
                    reinterpret_cast<TzdbNarrowFlatJob *>(d_post_jobs[s_slot].ptr + flat_off);
                if (hipMemcpyAsync(d_fl, flat_jobs.data(),
                                   flat_jobs.size() * sizeof(TzdbNarrowFlatJob),
                                   hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
                const uint32_t grid = std::min<uint32_t>(total_flat_tiles, 65535u);
                NarrowFlatCopyBatchKernel<<<grid, 256, 0, slot.stream>>>(
                    d_fl, static_cast<uint32_t>(flat_jobs.size()), total_flat_tiles, d_wave_wide,
                    col->d_valid_bits, col->d_payload, src_width, is_signed ? 1u : 0u, eff_w);
                if (hipGetLastError() != hipSuccess) return false;
            }
            return true;
        };

        {
            struct RingState {
                std::mutex mu;
                std::condition_variable cv;
                bool ready[kFixedPipeRingSlots] = {false, false, false};
                bool need_h2d_wait[kFixedPipeRingSlots] = {false, false, false};
                bool failed = false;
                bool abort = false;
                size_t wave_bytes[kFixedPipeRingSlots] = {0u, 0u, 0u};
                std::vector<::TzdbFixedDecodeChunkDesc> wave_descs[kFixedPipeRingSlots];
            } rs;

            int reader_dev = 0;
            (void)hipGetDevice(&reader_dev);
            std::thread reader_thr([&, reader_dev]() {
                (void)hipSetDevice(reader_dev);
                for (size_t wi = 0u; wi < waves.size(); ++wi) {
                    const int s = static_cast<int>(wi % static_cast<size_t>(num_ring_slots));
                    bool wait_h2d = false;
                    {
                        std::unique_lock<std::mutex> lk(rs.mu);
                        rs.cv.wait(lk, [&]() { return !rs.ready[s] || rs.abort; });
                        if (rs.abort) return;
                        wait_h2d = rs.need_h2d_wait[s];
                        rs.need_h2d_wait[s] = false;
                    }
                    if (wait_h2d) {
                        (void)hipEventSynchronize(pipe.h2d_done[s]);
                    }
                    const WaveRange &wr = waves[wi];
                    const uint32_t wn = wr.c1 - wr.c0;
                    std::vector<::TzdbFixedDecodeChunkDesc> descs(wn);
                    for (uint32_t k = 0u; k < wn; ++k) {
                        descs[k] = chunks[wr.c0 + k];
                    }
                    size_t got_bytes = 0u;
                    const int rrc = wave_read_fn(wave_ctx, wr.c0, wr.c1, ring.buf[s], ring.cap,
                                                 descs.data(), &got_bytes);
                    {
                        std::lock_guard<std::mutex> lk(rs.mu);
                        if (rrc != 0 || got_bytes > ring.cap) {
                            rs.failed = true;
                            rs.ready[s] = true;
                            rs.cv.notify_all();
                            return;
                        }
                        rs.wave_descs[s] = std::move(descs);
                        rs.wave_bytes[s] = got_bytes;
                        rs.ready[s] = true;
                        rs.cv.notify_all();
                    }
                }
            });

            struct ThreadJoinGuard {
                std::thread &t;
                RingState &rs;
                ~ThreadJoinGuard() {
                    {
                        std::lock_guard<std::mutex> lk(rs.mu);
                        rs.abort = true;
                        rs.cv.notify_all();
                    }
                    if (t.joinable()) t.join();
                }
            } join_guard{reader_thr, rs};

            for (size_t wi = 0u; wi < waves.size(); ++wi) {
                const int s = static_cast<int>(wi % static_cast<size_t>(num_ring_slots));
                size_t got_bytes = 0u;
                std::vector<::TzdbFixedDecodeChunkDesc> raw_descs;
                {
                    std::unique_lock<std::mutex> lk(rs.mu);
                    rs.cv.wait(lk, [&]() { return rs.ready[s]; });
                    if (rs.failed) return nullptr;
                    got_bytes = rs.wave_bytes[s];
                    raw_descs = std::move(rs.wave_descs[s]);
                }

                // Wait ONLY on wave (wi - num_ring_slots) finishing on slot `s` before mutating
                // slot `s` buffers; waves (wi - 1) and (wi - 2) remain 100% overlapped on GPU.
                if (slot_compute_pending[s]) {
                    if (hipEventSynchronize(pipe.compute_done[s]) != hipSuccess) {
                        (void)hipGetLastError();
                        return nullptr;
                    }
                    slot_compute_pending[s] = false;
                }

                const WaveRange &wr = waves[wi];
                std::vector<::TzdbFixedDecodeChunkDesc> dec_descs;
                dec_descs.reserve(raw_descs.size());
                std::vector<uint32_t> dec_seg_indices;
                dec_seg_indices.reserve(raw_descs.size());
                h_rle_jobs_slot[s].clear();
                std::vector<TzdbAsyncOuterChunkReq> rle_outer_reqs;
                std::vector<uint32_t> rle_seg_indices;
                std::vector<TzdbAsyncOuterChunkReq> valid_only_outer_reqs;
                std::vector<uint32_t> valid_only_seg_indices;
                const uint32_t wave_rle_base = static_cast<uint32_t>(all_rle_finals.size());

                h_valid_jobs_slot[s].clear();
                h_bp_jobs_slot[s].clear();
                h_flat_jobs_slot[s].clear();
                uint64_t wave_dec_row_off = 0ULL;
                uint32_t wave_bp_groups = 0u;
                uint32_t wave_flat_tiles = 0u;

                for (uint32_t k = 0u; k < static_cast<uint32_t>(raw_descs.size()); ++k) {
                    const uint32_t gi = wr.c0 + k;
                    const int32_t cseg = chunk_to_const_seg[gi];
                    if (cseg >= 0) {
                        const auto &rc = raw_descs[k];
                        if (rc.src_offset > got_bytes ||
                            static_cast<size_t>(rc.compressed_bytes) > got_bytes - rc.src_offset) {
                            return nullptr;
                        }
                        uint64_t raw_u64 = 0ULL;
                        if (rc.outer_codec == TENZZA_CODEC_NONE) {
                            if (rc.compressed_bytes < 8u) return nullptr;
                            raw_u64 = tzdb_read_u64_le(ring.buf[s] + rc.src_offset);
                        } else {
                            if (rc.uncompressed_bytes < 8u || rc.uncompressed_bytes > 64u) {
                                return nullptr;
                            }
                            uint8_t dec_const[64] = {0};
                            if (tenzza_cpu_tzdb_decompress_outer(
                                    rc.outer_codec, ring.buf[s] + rc.src_offset,
                                    rc.compressed_bytes, dec_const,
                                    rc.uncompressed_bytes) != TENZZA_CODEC_OK) {
                                return nullptr;
                            }
                            raw_u64 = tzdb_read_u64_le(dec_const);
                        }
                        const int64_t cv = ExtendFixedRaw(raw_u64, src_width, is_signed ? 1u : 0u);
                        FixedCompSegDesc &seg = col->h_segs[static_cast<size_t>(cseg)];
                        seg.const_val = cv;
                        const bool u64_ovf =
                            (!is_signed && src_width == 8u && (raw_u64 >> 63u) != 0ULL);
                        if (!is_floating && !u64_ovf) {
                            seg.min_val = cv;
                            seg.max_val = cv;
                            seg.has_minmax = 1u;
                            col->h_seg_min[static_cast<size_t>(cseg)] = cv;
                            col->h_seg_max[static_cast<size_t>(cseg)] = cv;
                        }
                        continue;
                    }
                    const int32_t vseg = chunk_to_valid_only_seg[gi];
                    if (vseg >= 0) {
                        const auto &rc = raw_descs[k];
                        const FixedCompSegDesc &seg = col->h_segs[static_cast<size_t>(vseg)];
                        if (rc.src_offset > got_bytes ||
                            static_cast<size_t>(rc.compressed_bytes) > got_bytes - rc.src_offset ||
                            rc.uncompressed_bytes < seg.valid_bytes) {
                            return nullptr;
                        }
                        valid_only_outer_reqs.push_back(TzdbAsyncOuterChunkReq{
                            rc.src_offset, rc.compressed_bytes, rc.uncompressed_bytes,
                            rc.outer_codec, rc.validity_mode});
                        valid_only_seg_indices.push_back(static_cast<uint32_t>(vseg));
                        continue;
                    }
                    const int32_t rseg = chunk_to_rle_seg[gi];
                    if (rseg >= 0) {
                        const auto &rc = raw_descs[k];
                        const FixedCompSegDesc &seg = col->h_segs[static_cast<size_t>(rseg)];
                        const uint32_t rle_vbytes =
                            (seg.valid_kind == TENZZA_VALID_BITMASK) ? seg.valid_bytes : 0u;
                        if (rc.src_offset > got_bytes ||
                            static_cast<size_t>(rc.compressed_bytes) > got_bytes - rc.src_offset ||
                            rc.uncompressed_bytes <
                                static_cast<uint32_t>(sizeof(TzdbInnerRleHeader)) + rle_vbytes) {
                            return nullptr;
                        }
                        TzdbRleGpuJob job{};
                        job.dst_payload_off = seg.payload_off;
                        job.dst_prefix_off = seg.rle_prefix_off;
                        job.max_runs = chunk_rle_max_runs[gi];
                        job.row_count = rc.row_count;
                        job.src_offset = rc.src_offset;
                        job.src_bytes = rc.uncompressed_bytes - rle_vbytes;
                        job.use_inner = 1u;
                        h_rle_jobs_slot[s].push_back(job);
                        rle_outer_reqs.push_back(TzdbAsyncOuterChunkReq{
                            rc.src_offset, rc.compressed_bytes, rc.uncompressed_bytes,
                            rc.outer_codec, rc.validity_mode});
                        rle_seg_indices.push_back(static_cast<uint32_t>(rseg));
                        all_rle_finals.push_back(PendingRleFinal{
                            gi, static_cast<uint32_t>(rseg), chunk_rle_max_runs[gi], rc.row_count});
                        continue;
                    }
                    const int32_t di = chunk_to_dec[gi];
                    if (di < 0) continue;
                    const DecItem &item = dec_items[static_cast<size_t>(di)];
                    ::TzdbFixedDecodeChunkDesc bd = raw_descs[k];
                    const FixedCompSegDesc &seg = col->h_segs[item.seg_idx];
                    const uint8_t seg_has_v = (seg.valid_kind == TENZZA_VALID_BITMASK) ? 1u : 0u;
                    if (need_wave_stage) {
                        bd.dst_row_offset = wave_dec_row_off;
                        if (item.is_bp) {
                            h_bp_jobs_slot[s].push_back(TzdbForBpEncodeJob{
                                wave_dec_row_off, seg.payload_off, item.bp_frame_raw,
                                seg.valid_off, bd.row_count, item.bp_num_groups,
                                item.bp_group_stride, item.bp_aux_off, wave_bp_groups,
                                item.bp_bit_width, seg_has_v, {0u, 0u}});
                            wave_bp_groups += item.bp_num_groups;
                        } else {
                            const uint32_t tiles = (bd.row_count + 2047u) / 2048u;
                            h_flat_jobs_slot[s].push_back(TzdbNarrowFlatJob{
                                wave_dec_row_off, seg.payload_off, seg.valid_off, bd.row_count,
                                wave_flat_tiles, seg_has_v, {0u, 0u, 0u, 0u, 0u, 0u, 0u}});
                            wave_flat_tiles += tiles;
                        }
                        wave_dec_row_off += static_cast<uint64_t>(bd.row_count);
                    } else {
                        bd.dst_row_offset = item.slot_row_off;
                    }
                    dec_descs.push_back(bd);
                    dec_seg_indices.push_back(item.seg_idx);
                }

                bool release_wait_h2d = false;
                if (!dec_descs.empty() || !h_rle_jobs_slot[s].empty() ||
                    !valid_only_outer_reqs.empty()) {
                    const size_t need_src = std::max<size_t>(256u, Align256(got_bytes));
                    if (need_src > d_src_slot_cap[s]) {
                        if (hipStreamSynchronize(pipe.copy_stream) != hipSuccess ||
                            hipStreamSynchronize(slot.stream) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                        for (int k = 0; k < kFixedPipeRingSlots; ++k) {
                            slot_compute_pending[k] = false;
                        }
                        if (!d_src_priv[s].Alloc(need_src, nullptr)) return nullptr;
                        d_src_slot[s] = d_src_priv[s].ptr;
                        d_src_slot_cap[s] = d_src_priv[s].cap;
                    }
                    uint8_t *d_src_use = d_src_slot[s];

                    void *dec_dst_ptr =
                        need_wave_stage ? static_cast<void *>(d_wave_wide)
                                        : static_cast<void *>(col->d_payload);
                    const size_t dec_dst_bytes =
                        need_wave_stage ? wave_wide_bytes : flat_payload_bytes;

                    // Unified 4-stage zero-sync async pipeline for ALL outer codecs (NONE, LZ4,
                    // RANS, LZ4_RANS, Snappy, Zstd), RLE, FOR-BP, narrow flat, and bitmasks:
                    //   NVMe N+2 || H2D N+1 (copy_stream) || GPU outer-decomp + valid-copy +
                    //   inner-decode + RLE + FOR-BP/narrow N (slot.stream) || release N-1
                    pipe.MarkDirty();
                    if (got_bytes > 0u) {
                        if (hipMemcpyAsync(d_src_use, ring.buf[s], got_bytes,
                                           hipMemcpyHostToDevice, pipe.copy_stream) != hipSuccess ||
                            hipEventRecord(pipe.h2d_done[s], pipe.copy_stream) != hipSuccess ||
                            hipStreamWaitEvent(slot.stream, pipe.h2d_done[s], 0u) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                        slot_h2d_recorded[s] = true;
                        release_wait_h2d = true;
                    }

                    const uint32_t n_rle = static_cast<uint32_t>(h_rle_jobs_slot[s].size());
                    const uint32_t n_dec = static_cast<uint32_t>(dec_descs.size());
                    const uint32_t n_val_only = static_cast<uint32_t>(valid_only_outer_reqs.size());
                    std::vector<TzdbAsyncOuterChunkReq> all_outer_reqs;
                    all_outer_reqs.reserve(static_cast<size_t>(n_rle) + static_cast<size_t>(n_dec) +
                                           static_cast<size_t>(n_val_only));
                    for (uint32_t j = 0u; j < n_rle; ++j) {
                        all_outer_reqs.push_back(rle_outer_reqs[j]);
                    }
                    for (uint32_t j = 0u; j < n_dec; ++j) {
                        const auto &bd = dec_descs[j];
                        all_outer_reqs.push_back(TzdbAsyncOuterChunkReq{
                            bd.src_offset, bd.compressed_bytes, bd.uncompressed_bytes,
                            bd.outer_codec, bd.validity_mode});
                    }
                    for (uint32_t j = 0u; j < n_val_only; ++j) {
                        all_outer_reqs.push_back(valid_only_outer_reqs[j]);
                    }

                    std::vector<uint64_t> inner_offs(all_outer_reqs.size(), 0ULL);
                    uint8_t *d_inner_use = nullptr;
                    size_t inner_bytes = 0u;
                    int32_t orc = TENZZA_CODEC_ERR_DEVICE;
                    for (int attempt = 0; attempt < 32; ++attempt) {
                        orc = TzdbAsyncOuterRingEnqueue(
                            outer_ring_guard.ring, s, all_outer_reqs.data(),
                            static_cast<uint32_t>(all_outer_reqs.size()), d_src_use, ring.buf[s],
                            got_bytes, slot.stream, &d_inner_use, &inner_bytes, inner_offs.data());
                        if (orc != TENZZA_CODEC_ERR_DEVICE) break;
                        if (attempt == 0) {
                            DrainAllIdleScratchPools(0);
                            continue;
                        }
                        std::vector<std::shared_ptr<void>> garbage;
                        bool evicted = false;
                        {
                            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(
                                tenzza::runtime::lock_order::kStoreMu);
                            std::unique_lock<std::shared_mutex> lk(Store().mu);
                            evicted = Store().EvictOneOldestLocked(garbage);
                        }
                        garbage.clear();
                        if (!evicted) break;
                    }
                    if (orc != TENZZA_CODEC_OK) return nullptr;

                    // Collect exact validity bitmask copy jobs for ALL bitmask segments in this
                    // wave (RLE, FOR-BP, narrow/uncompressed, and nullable CONST_VAL) and copy
                    // BEFORE post-encode kernels read col->d_valid_bits.
                    for (uint32_t j = 0u; j < n_rle; ++j) {
                        const FixedCompSegDesc &seg = col->h_segs[rle_seg_indices[j]];
                        if (seg.valid_kind == TENZZA_VALID_BITMASK && seg.valid_bytes > 0u) {
                            h_valid_jobs_slot[s].push_back(TzdbValidCopyJob{
                                inner_offs[j] +
                                    static_cast<uint64_t>(rle_outer_reqs[j].uncompressed_bytes -
                                                          seg.valid_bytes),
                                seg.valid_off, seg.valid_bytes, 0u});
                        }
                    }
                    for (uint32_t j = 0u; j < n_dec; ++j) {
                        const FixedCompSegDesc &seg = col->h_segs[dec_seg_indices[j]];
                        if (seg.valid_kind == TENZZA_VALID_BITMASK && seg.valid_bytes > 0u) {
                            h_valid_jobs_slot[s].push_back(TzdbValidCopyJob{
                                inner_offs[static_cast<size_t>(n_rle) + j] +
                                    static_cast<uint64_t>(dec_descs[j].uncompressed_bytes -
                                                          seg.valid_bytes),
                                seg.valid_off, seg.valid_bytes, 0u});
                        }
                    }
                    for (uint32_t j = 0u; j < n_val_only; ++j) {
                        const FixedCompSegDesc &seg = col->h_segs[valid_only_seg_indices[j]];
                        if (seg.valid_kind == TENZZA_VALID_BITMASK && seg.valid_bytes > 0u) {
                            h_valid_jobs_slot[s].push_back(TzdbValidCopyJob{
                                inner_offs[static_cast<size_t>(n_rle) + static_cast<size_t>(n_dec) +
                                           j] +
                                    static_cast<uint64_t>(
                                        valid_only_outer_reqs[j].uncompressed_bytes -
                                        seg.valid_bytes),
                                seg.valid_off, seg.valid_bytes, 0u});
                        }
                    }

                    const size_t vj_bytes =
                        Align256(h_valid_jobs_slot[s].size() * sizeof(TzdbValidCopyJob));
                    const size_t bp_bytes =
                        need_wave_stage
                            ? Align256(h_bp_jobs_slot[s].size() * sizeof(TzdbForBpEncodeJob))
                            : 0u;
                    const size_t flat_bytes =
                        need_wave_stage
                            ? Align256(h_flat_jobs_slot[s].size() * sizeof(TzdbNarrowFlatJob))
                            : 0u;
                    if (!ensure_post_jobs_slot(s, vj_bytes + bp_bytes + flat_bytes)) {
                        return nullptr;
                    }

                    if (!h_valid_jobs_slot[s].empty()) {
                        if (col->d_valid_bits == nullptr) return nullptr;
                        auto *d_vj = reinterpret_cast<TzdbValidCopyJob *>(d_post_jobs[s].ptr);
                        const uint32_t n_vj = static_cast<uint32_t>(h_valid_jobs_slot[s].size());
                        if (hipMemcpyAsync(d_vj, h_valid_jobs_slot[s].data(),
                                           static_cast<size_t>(n_vj) * sizeof(TzdbValidCopyJob),
                                           hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                        const uint32_t vgrid = std::min<uint32_t>(n_vj, 4096u);
                        CopyTzdbValidBitsBatchKernel<<<vgrid, 256, 0, slot.stream>>>(
                            d_vj, n_vj, d_inner_use, col->d_valid_bits);
                        if (hipGetLastError() != hipSuccess) return nullptr;
                    }

                    if (n_rle > 0u) {
                        for (uint32_t j = 0u; j < n_rle; ++j) {
                            const FixedCompSegDesc &seg = col->h_segs[rle_seg_indices[j]];
                            const uint32_t rle_vbytes =
                                (seg.valid_kind == TENZZA_VALID_BITMASK) ? seg.valid_bytes : 0u;
                            h_rle_jobs_slot[s][j].src_offset = inner_offs[j];
                            h_rle_jobs_slot[s][j].src_bytes =
                                rle_outer_reqs[j].uncompressed_bytes - rle_vbytes;
                            h_rle_jobs_slot[s][j].use_inner = 1u;
                        }
                        const size_t jobs_bytes =
                            Align256(static_cast<size_t>(n_rle) * sizeof(TzdbRleGpuJob));
                        if (jobs_bytes > d_rle_jobs_slot[s].cap) {
                            if (d_rle_jobs_slot[s].ptr) {
                                if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                                    (void)hipGetLastError();
                                    return nullptr;
                                }
                                for (int k = 0; k < kFixedPipeRingSlots; ++k) {
                                    slot_compute_pending[k] = false;
                                }
                            }
                            if (!d_rle_jobs_slot[s].Alloc(jobs_bytes, nullptr)) return nullptr;
                        }
                        auto *d_jobs =
                            reinterpret_cast<TzdbRleGpuJob *>(d_rle_jobs_slot[s].ptr);
                        if (hipMemcpyAsync(d_jobs, h_rle_jobs_slot[s].data(),
                                           static_cast<size_t>(n_rle) * sizeof(TzdbRleGpuJob),
                                           hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                            (void)hipGetLastError();
                            return nullptr;
                        }
                        ConvertTzdbRleBatchKernel<<<n_rle, 256, 0, slot.stream>>>(
                            d_jobs, n_rle, d_inner_use, d_inner_use, col->d_payload,
                            col->d_rle_prefix, src_width, is_signed ? 1u : 0u, eff_w,
                            d_all_rle_out + wave_rle_base);
                        if (hipGetLastError() != hipSuccess) return nullptr;
                    }

                    if (n_dec > 0u) {
                        for (uint32_t j = 0u; j < n_dec; ++j) {
                            auto &bd = dec_descs[j];
                            bd.src_offset = inner_offs[static_cast<size_t>(n_rle) + j];
                            bd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                            bd.compressed_bytes =
                                (bd.validity_mode == TZDB_VAL_ALL_NULL) ? 0u : bd.uncompressed_bytes;
                        }
                        bool did_sync = false;
                        // Validity bitmasks are copied independently via CopyTzdbValidBitsBatchKernel
                        // into seg.valid_off; decode values only into dec_dst_ptr.
                        const int32_t dec_rc = TzdbFixedAsyncEnqueueWave(
                            sess_guard.sess, s, dec_descs.data(), n_dec, d_inner_use, nullptr,
                            inner_bytes, dec_dst_ptr, dec_dst_bytes, nullptr, 0u, &did_sync);
                        if (dec_rc != TENZZA_CODEC_OK) return nullptr;
                        if (need_wave_stage &&
                            !launch_wave_post_encode(s, vj_bytes, vj_bytes + bp_bytes,
                                                     wave_bp_groups, wave_flat_tiles)) {
                            return nullptr;
                        }
                        any_async_fixed = true;
                    }

                    if (hipEventRecord(pipe.compute_done[s], slot.stream) != hipSuccess) {
                        (void)hipGetLastError();
                        return nullptr;
                    }
                    slot_compute_pending[s] = true;
                }

                // Release pinned slot back to producer.
                {
                    std::lock_guard<std::mutex> lk(rs.mu);
                    rs.need_h2d_wait[s] = release_wait_h2d;
                    rs.ready[s] = false;
                    rs.cv.notify_all();
                }
            }
        }

        // Ensure copy_stream finished reading pinned ring before reusing slot.pinned.
        for (int s = 0; s < kFixedPipeRingSlots; ++s) {
            if (slot_h2d_recorded[s]) {
                if (hipEventSynchronize(pipe.h2d_done[s]) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
            }
        }

        std::vector<TzdbRleGpuOutMeta> h_all_rle_out;
        if (!all_rle_finals.empty()) {
            h_all_rle_out.assign(all_rle_finals.size(), TzdbRleGpuOutMeta{0u, 0u, 0u, 0u});
            if (hipMemcpyAsync(h_all_rle_out.data(), d_all_rle_out,
                               all_rle_finals.size() * sizeof(TzdbRleGpuOutMeta),
                               hipMemcpyDeviceToHost, slot.stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }

        // Single final error check + sync for all async outer-decomp, RLE, and inner-decode waves.
        if (outer_ring_guard.ring != nullptr) {
            void *rptr = outer_ring_guard.ring;
            outer_ring_guard.ring = nullptr;
            if (TzdbAsyncOuterRingCheckErrorAndEnd(rptr, slot.stream) != TENZZA_CODEC_OK) {
                return nullptr;
            }
        }
        if (sess_guard.sess != nullptr) {
            void *sptr = sess_guard.sess;
            sess_guard.sess = nullptr;
            if (any_async_fixed) {
                if (TzdbFixedAsyncCheckErrorAndEnd(sptr) != TENZZA_CODEC_OK) return nullptr;
            } else {
                TzdbFixedAsyncDestroy(sptr);
            }
        }
        pipe.ClearDirty();

        // Finalize all RLE segment descriptors from GPU metadata and handle rare >65535 run-length
        // splits cleanly on host into the pre-reserved slots.
        for (size_t j = 0u; j < all_rle_finals.size(); ++j) {
            const TzdbRleGpuOutMeta &om = h_all_rle_out[j];
            if (om.status == 2u) return nullptr;
            const PendingRleFinal &pf = all_rle_finals[j];
            FixedCompSegDesc &seg = col->h_segs[pf.rseg];
            if (om.status == 0u) {
                seg.entry_count = om.num_runs;
                seg.aux_off = om.aux_off;
                seg.payload_bytes = om.seg_bytes;
                continue;
            }
            ::TzdbFixedDecodeChunkDesc one_desc = chunks[pf.gi];
            size_t one_bytes = 0u;
            if (wave_read_fn(wave_ctx, pf.gi, pf.gi + 1u, ring.buf[0], ring.cap, &one_desc,
                             &one_bytes) != 0 ||
                one_desc.src_offset > one_bytes ||
                static_cast<size_t>(one_desc.compressed_bytes) > one_bytes - one_desc.src_offset) {
                return nullptr;
            }
            std::vector<uint8_t> decomp_inner;
            const uint8_t *in_p = nullptr;
            if (one_desc.outer_codec == TENZZA_CODEC_NONE) {
                in_p = ring.buf[0] + one_desc.src_offset;
            } else {
                decomp_inner.resize(one_desc.uncompressed_bytes);
                if (tenzza_cpu_tzdb_decompress_outer(one_desc.outer_codec,
                                                     ring.buf[0] + one_desc.src_offset,
                                                     one_desc.compressed_bytes,
                                                     decomp_inner.data(),
                                                     one_desc.uncompressed_bytes) !=
                    TENZZA_CODEC_OK) {
                    return nullptr;
                }
                in_p = decomp_inner.data();
            }
            TzdbInnerRleHeader rh{};
            const uint32_t rle_vbytes =
                (seg.valid_kind == TENZZA_VALID_BITMASK) ? seg.valid_bytes : 0u;
            if (one_desc.uncompressed_bytes <
                static_cast<uint32_t>(sizeof(rh)) + rle_vbytes) {
                return nullptr;
            }
            std::memcpy(&rh, in_p, sizeof(rh));
            const uint64_t vpadded =
                ((static_cast<uint64_t>(rh.num_runs) * static_cast<uint64_t>(src_width)) + 3ULL) &
                ~3ULL;
            const uint64_t rle_need = static_cast<uint64_t>(sizeof(rh)) + vpadded +
                                      static_cast<uint64_t>(rh.num_runs) * 4ULL;
            if (rh.num_runs == 0u || rh.elem_bytes != static_cast<uint32_t>(src_width) ||
                rh.num_rows != pf.row_count ||
                rle_need > static_cast<uint64_t>(one_desc.uncompressed_bytes - rle_vbytes)) {
                return nullptr;
            }
            const uint8_t *rv = in_p + sizeof(rh);
            const uint32_t *rl = reinterpret_cast<const uint32_t *>(rv + vpadded);

            uint64_t entry_count64 = 0ULL;
            uint64_t row_sum = 0ULL;
            for (uint32_t r = 0u; r < rh.num_runs; ++r) {
                const uint32_t len = rl[r];
                if (len == 0u || len > pf.row_count) return nullptr;
                row_sum += static_cast<uint64_t>(len);
                entry_count64 += static_cast<uint64_t>((len - 1u) / 65535u) + 1ULL;
            }
            if (row_sum != static_cast<uint64_t>(pf.row_count) || entry_count64 == 0ULL ||
                entry_count64 > static_cast<uint64_t>(pf.max_runs)) {
                return nullptr;
            }
            const uint32_t entry_count = static_cast<uint32_t>(entry_count64);
            const uint32_t aux_off = (8u + entry_count * static_cast<uint32_t>(eff_w) + 1u) & ~1u;
            const uint32_t seg_bytes =
                aux_off + entry_count * static_cast<uint32_t>(sizeof(uint16_t));
            std::vector<uint8_t> tmp_seg(seg_bytes, 0u);
            std::vector<uint32_t> tmp_pref;
            tmp_pref.reserve(static_cast<size_t>(entry_count) + 1u);
            tmp_pref.push_back(0u);
            uint8_t *dst_vals = tmp_seg.data() + 8u;
            uint16_t *dst_lens = reinterpret_cast<uint16_t *>(tmp_seg.data() + aux_off);
            uint32_t psum = 0u;
            uint32_t out_e = 0u;
            for (uint32_t r = 0u; r < rh.num_runs; ++r) {
                const uint8_t *vp = rv + static_cast<size_t>(r) * src_width;
                uint64_t raw_v = 0ULL;
                for (uint8_t b = 0u; b < src_width; ++b) {
                    raw_v |= static_cast<uint64_t>(vp[b]) << (static_cast<uint32_t>(b) * 8u);
                }
                const uint64_t store_v =
                    (eff_w < src_width)
                        ? static_cast<uint64_t>(
                              ExtendFixedRaw(raw_v, src_width, is_signed ? 1u : 0u))
                        : raw_v;
                uint32_t rem = rl[r];
                while (rem > 0u) {
                    const uint16_t step = static_cast<uint16_t>(std::min<uint32_t>(rem, 65535u));
                    WriteUnalignedRawU(dst_vals + static_cast<size_t>(out_e) * eff_w, store_v,
                                       eff_w);
                    dst_lens[out_e] = step;
                    psum += static_cast<uint32_t>(step);
                    tmp_pref.push_back(psum);
                    ++out_e;
                    rem -= static_cast<uint32_t>(step);
                }
            }
            seg.payload_bytes = seg_bytes;
            seg.aux_off = aux_off;
            seg.entry_count = entry_count;
            if (hipMemcpyAsync(col->d_payload + seg.payload_off, tmp_seg.data(), seg_bytes,
                               hipMemcpyHostToDevice, slot.stream) != hipSuccess ||
                hipMemcpyAsync(col->d_rle_prefix + seg.rle_prefix_off, tmp_pref.data(),
                               tmp_pref.size() * sizeof(uint32_t), hipMemcpyHostToDevice,
                               slot.stream) != hipSuccess ||
                hipStreamSynchronize(slot.stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }
    }

    if (!dec_items.empty()) {
        // Compute per-segment MinMax on GPU ONLY for segments lacking exact ZoneMap bounds.
        if (!is_floating) {
            std::vector<DecItem> need_mm;
            need_mm.reserve(dec_items.size());
            for (const auto &it : dec_items) {
                if (!it.is_bp && col->h_segs[it.seg_idx].has_minmax == 0u) {
                    need_mm.push_back(it);
                }
            }
            if (!need_mm.empty()) {
                const uint32_t num_dec = static_cast<uint32_t>(need_mm.size());
                std::vector<TzdbDecodedSegMeta> h_meta(num_dec);
                for (uint32_t k = 0u; k < num_dec; ++k) {
                    const FixedCompSegDesc &seg = col->h_segs[need_mm[k].seg_idx];
                    h_meta[k].payload_off = seg.payload_off;
                    h_meta[k].valid_off = seg.valid_off;
                    h_meta[k].row_count = seg.row_count;
                    h_meta[k].valid_kind = seg.valid_kind;
                    h_meta[k]._pad[0] = 0u;
                    h_meta[k]._pad[1] = 0u;
                    h_meta[k]._pad[2] = 0u;
                }
                const size_t mm_bytes =
                    Align256(static_cast<size_t>(num_dec) * sizeof(TzdbDecodedSegMeta)) +
                    2u * Align256(static_cast<size_t>(num_dec) * sizeof(int64_t)) +
                    2u * Align256(static_cast<size_t>(num_dec) * sizeof(uint32_t));
                FixedEvictStoreBuf d_mm_raw;
                uint8_t *d_mm_use = nullptr;
                size_t d_mm_cap = 0u;
                if (slot.device_staging != nullptr && mm_bytes <= slot.device_staging_bytes) {
                    d_mm_use = slot.device_staging;
                    d_mm_cap = slot.device_staging_bytes;
                } else {
                    if (!d_mm_raw.Alloc(mm_bytes, nullptr)) return nullptr;
                    d_mm_raw.BindStream(slot.stream);
                    d_mm_use = d_mm_raw.ptr;
                    d_mm_cap = d_mm_raw.cap;
                }

                BumpAlloc mba(d_mm_use, d_mm_cap);
                auto *d_meta = mba.Alloc<TzdbDecodedSegMeta>(num_dec);
                auto *d_min_out = mba.Alloc<int64_t>(num_dec);
                auto *d_max_out = mba.Alloc<int64_t>(num_dec);
                auto *d_cnt_out = mba.Alloc<uint32_t>(num_dec);
                auto *d_hi64_out = mba.Alloc<uint32_t>(num_dec);
                if (!d_meta || !d_min_out || !d_max_out || !d_cnt_out || !d_hi64_out) {
                    return nullptr;
                }

                if (hipMemcpyAsync(d_meta, h_meta.data(),
                                   static_cast<size_t>(num_dec) * sizeof(TzdbDecodedSegMeta),
                                   hipMemcpyHostToDevice, slot.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                const uint32_t grid = std::min<uint32_t>(num_dec, 4096u);
                LaunchComputeTzdbDecodedSegMinMax(
                    grid, d_meta, num_dec, col->d_payload, col->d_valid_bits, eff_w,
                    eff_signed ? 1u : 0u, d_min_out, d_max_out, d_cnt_out, d_hi64_out,
                    slot.stream);

                std::vector<int64_t> h_min(num_dec);
                std::vector<int64_t> h_max(num_dec);
                std::vector<uint32_t> h_cnt(num_dec);
                std::vector<uint32_t> h_hi64(num_dec);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_min.data(), d_min_out,
                                   static_cast<size_t>(num_dec) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                    hipMemcpyAsync(h_max.data(), d_max_out,
                                   static_cast<size_t>(num_dec) * sizeof(int64_t),
                                   hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                    hipMemcpyAsync(h_cnt.data(), d_cnt_out,
                                   static_cast<size_t>(num_dec) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                    hipMemcpyAsync(h_hi64.data(), d_hi64_out,
                                   static_cast<size_t>(num_dec) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, slot.stream) != hipSuccess ||
                    hipStreamSynchronize(slot.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                d_mm_raw.MarkSynced();
                for (uint32_t k = 0u; k < num_dec; ++k) {
                    const uint32_t si = need_mm[k].seg_idx;
                    FixedCompSegDesc &seg = col->h_segs[si];
                    if (h_cnt[k] == 0u) {
                        seg.min_val = std::numeric_limits<int64_t>::max();
                        seg.max_val = std::numeric_limits<int64_t>::min();
                        seg.has_minmax = 0u;
                    } else if (h_hi64[k] == 0u && h_min[k] <= h_max[k]) {
                        seg.min_val = h_min[k];
                        seg.max_val = h_max[k];
                        seg.has_minmax = 1u;
                    } else {
                        seg.min_val = std::numeric_limits<int64_t>::max();
                        seg.max_val = std::numeric_limits<int64_t>::min();
                        seg.has_minmax = 0u;
                    }
                    col->h_seg_min[si] = seg.min_val;
                    col->h_seg_max[si] = seg.max_val;
                }
            }
        }
    } else if (total_rle_reserved == 0u && total_bp_reserved == 0u) {
        if (hipMemsetAsync(col->d_payload, 0, alloc_payload, slot.stream) != hipSuccess) {
            (void)hipGetLastError();
            return nullptr;
        }
    }

    // Aggregate column-wide exact min/max bounds across all non-null segments.
    bool any_nonnull_seg = false;
    bool all_nonnull_have_minmax = !is_floating;
    int64_t gmin = std::numeric_limits<int64_t>::max();
    int64_t gmax = std::numeric_limits<int64_t>::min();
    for (const FixedCompSegDesc &seg : col->h_segs) {
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            continue;
        }
        if (seg.has_minmax != 0u) {
            any_nonnull_seg = true;
            if (seg.min_val < gmin) gmin = seg.min_val;
            if (seg.max_val > gmax) gmax = seg.max_val;
        } else {
            if (seg.valid_kind != TENZZA_VALID_BITMASK || is_floating ||
                (!eff_signed && eff_w == 8u)) {
                all_nonnull_have_minmax = false;
            }
        }
    }
    if (any_nonnull_seg && all_nonnull_have_minmax && gmin <= gmax) {
        col->has_minmax = true;
        col->min_val = gmin;
        col->max_val = gmax;
    } else {
        col->has_minmax = false;
        col->min_val = 0;
        col->max_val = 0;
    }

    bool will_compact = false;
    uint8_t compact_w = 0u;
    if (!is_floating && !col->has_null && col->has_minmax && col->total_rows > 0ULL) {
        compact_w = FixedCompAutoNarrowWidth(*col);
        const size_t narrow_payload = std::max<size_t>(
            256u, Align256(static_cast<size_t>(col->total_rows) * static_cast<size_t>(compact_w)));
        if (!IsExactDenseFlatForFixedCol(*col, compact_w) &&
            col->vram_bytes * 100u >= narrow_payload * 80u) {
            will_compact = true;
        }
    }

    const size_t segs_h2d_bytes =
        static_cast<size_t>(col->num_segs) * sizeof(FixedCompSegDesc);
    const void *segs_src = col->h_segs.data();
    if (slot.pinned != nullptr && segs_h2d_bytes <= slot.bytes) {
        std::memcpy(slot.pinned, col->h_segs.data(), segs_h2d_bytes);
        segs_src = slot.pinned;
    }
    if (hipMemcpyAsync(col->d_segs, segs_src, segs_h2d_bytes, hipMemcpyHostToDevice,
                       slot.stream) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    // Compact wide/mixed non-null integer columns into exact narrowed dense flat segments when
    // compressed storage does not save >= 20% VRAM over the auto-narrowed width (1B/2B/4B/8B).
    // Preserves TENZZA_COL_FIXED_COMP layout and enables zero-copy lazy_flat aliasing (0x duplication).
    if (will_compact) {
        if (!CompactNarrowFixedCompInPlace(*col, compact_w, slot.stream, slot.pinned, slot.bytes)) {
            if (hipStreamSynchronize(slot.stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }
    } else if (hipStreamSynchronize(slot.stream) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    slot.Release();
    return col;
}

int StoreUploadTzdbFixedStream(TenzzaColKey key, const ::TzdbFixedDecodeChunkDesc *chunks,
                               uint32_t num_chunks, uint64_t total_rows, int32_t has_null,
                               int32_t col_type, TzdbFixedWaveReadFn wave_read_fn,
                               void *wave_ctx) {
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || !wave_read_fn) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = BuildTzdbFixedCompColStreamImpl(chunks, num_chunks, total_rows, has_null, col_type,
                                               wave_read_fn, wave_ctx);
    if (!col) return -1;

    const uint64_t segs_delta = static_cast<uint64_t>(col->num_segs);
    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_FIXED_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed_comp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), segs_delta);
    flight.MarkSuccess();
    return 0;
}

void WarmupFixedCompTzdbUploadModule(hipStream_t stream) {
    WarmupFixedCompTzdbUploadNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

} // namespace tenzza::storage::internal
