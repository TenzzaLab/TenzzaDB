// SPDX-License-Identifier: Apache-2.0
// Tier B GPU warp-unpack kernels, 1M-row tight-VRAM tile streaming, host zone-map cache,
// and MRU flat cache for native compressed fixed-width columns (TENZZA_COL_FIXED_COMP).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/fixed_comp_internal.hpp"

#include <list>

namespace tenzza::storage::internal {
namespace {
using namespace fixed_comp_detail;

__device__ __forceinline__ uint32_t FindRleRunDev(const uint32_t *__restrict__ prefix,
                                                  uint32_t entry_count, uint32_t local_row) {
    uint32_t lo = 1u;
    uint32_t hi = entry_count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (prefix[mid] <= local_row) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo > 0u) ? (lo - 1u) : 0u;
}

__device__ __forceinline__ uint32_t FindRleRunBoundedDev(const uint32_t *__restrict__ prefix,
                                                         uint32_t r_lo, uint32_t r_hi,
                                                         uint32_t local_row) {
    uint32_t lo = r_lo + 1u;
    uint32_t hi = r_hi + 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (prefix[mid] <= local_row) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo > 0u) ? (lo - 1u) : r_lo;
}

__device__ __forceinline__ uint32_t FindSegForRowDev(const FixedCompSegDesc *__restrict__ d_segs,
                                                     uint32_t seg_lo, uint32_t seg_hi,
                                                     uint64_t row) {
    uint32_t lo = seg_lo;
    uint32_t hi = seg_hi;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (d_segs[mid].row_start <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ============================================================================
// 3. Tier B GPU Warp-Unpack Kernels (Full Column & 2M-Row Tile Streaming)
// ============================================================================

template <class DstT>
__global__ void UnpackFixedCompRangeKernel(const FixedCompSegDesc *__restrict__ d_segs,
                                           const uint8_t *__restrict__ d_payload,
                                           const uint64_t *__restrict__ d_valid_bits,
                                           const uint32_t *__restrict__ d_rle_prefix,
                                           uint32_t seg_lo, uint32_t seg_hi,
                                           uint64_t tile_start, uint32_t tile_rows,
                                           DstT *__restrict__ d_out_data,
                                           uint8_t *__restrict__ d_out_valid) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    __shared__ uint32_t s_meta[6];

    const uint32_t tx = threadIdx.x;
    const uint64_t tile_end = tile_start + static_cast<uint64_t>(tile_rows);
    const uint64_t num_chunks = (static_cast<uint64_t>(tile_rows) + 2047ULL) / 2048ULL;

    for (uint64_t chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const uint64_t c_start = tile_start + chunk * 2048ULL;
        const uint64_t c_end = (c_start + 2048ULL < tile_end) ? (c_start + 2048ULL) : tile_end;
        if (c_start >= c_end) continue;

        __syncthreads();
        if (tx == 0u) {
            s_meta[0] = FindSegForRowDev(d_segs, seg_lo, seg_hi, c_start);
        }
        __syncthreads();
        uint32_t s_idx = s_meta[0];

        uint64_t cur = c_start;
        while (cur < c_end && s_idx < seg_hi) {
            const FixedCompSegDesc seg = d_segs[s_idx];
            const uint64_t seg_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
            if (seg_end <= cur) {
                ++s_idx;
                continue;
            }
            const uint64_t sub_start = cur;
            const uint64_t sub_end = (seg_end < c_end) ? seg_end : c_end;
            const uint32_t loc_start = static_cast<uint32_t>(sub_start - seg.row_start);
            const uint32_t loc_end = static_cast<uint32_t>(sub_end - seg.row_start);
            const uint32_t sub_n = loc_end - loc_start;
            const uint32_t out_base = static_cast<uint32_t>(sub_start - tile_start);

            if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
                seg.valid_kind == TENZZA_VALID_ALL_NULL) {
                for (uint32_t i = tx; i < sub_n; i += 256u) {
                    d_out_data[out_base + i] = static_cast<DstT>(0);
                    if (d_out_valid) d_out_valid[out_base + i] = 0u;
                }
            } else if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
                const DstT cv = static_cast<DstT>(seg.const_val);
                if (!d_out_valid) {
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        d_out_data[out_base + i] = cv;
                    }
                } else {
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        d_out_data[out_base + i] = cv;
                        d_out_valid[out_base + i] =
                            SegRowValidDev(seg, d_valid_bits, loc_start + i) ? 1u : 0u;
                    }
                }
            } else if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
                const uint8_t *base = d_payload + seg.payload_off;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                for (uint32_t i = tx; i < sub_n; i += 256u) {
                    const uint32_t lr = loc_start + i;
                    const uint64_t raw = ReadUnalignedRawU(base + static_cast<size_t>(lr) * w, w);
                    d_out_data[out_base + i] = static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                    if (d_out_valid) {
                        d_out_valid[out_base + i] =
                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                    }
                }
            } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
                const uint32_t *prefix = d_rle_prefix + seg.rle_prefix_off;
                const uint8_t *vals_ptr = d_payload + seg.payload_off + 8u;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                if (tx == 0u) {
                    s_meta[1] = FindRleRunDev(prefix, seg.entry_count, loc_start);
                    s_meta[2] = FindRleRunDev(prefix, seg.entry_count, loc_end - 1u);
                }
                __syncthreads();
                const uint32_t r_lo = s_meta[1];
                const uint32_t r_hi = s_meta[2];
                __syncthreads();
                if (r_lo == r_hi) {
                    const DstT v = static_cast<DstT>(
                        ExtendFixedRaw(ReadUnalignedRawU(vals_ptr + static_cast<size_t>(r_lo) * w, w),
                                       w, sgn));
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        d_out_data[out_base + i] = v;
                        if (d_out_valid) {
                            d_out_valid[out_base + i] =
                                SegRowValidDev(seg, d_valid_bits, loc_start + i) ? 1u : 0u;
                        }
                    }
                } else {
                    // 256-row cooperative SMEM unpack: caches run prefixes + values in shared memory
                    // to eliminate global-memory binary search probes even on short-run RLE columns.
                    for (uint32_t t = 0u; t < sub_n; t += 256u) {
                        const uint32_t t_n = (t + 256u < sub_n) ? 256u : (sub_n - t);
                        const uint32_t t_loc0 = loc_start + t;
                        const uint32_t t_loc1 = t_loc0 + t_n - 1u;
                        if (tx == 0u) {
                            s_meta[3] = FindRleRunBoundedDev(prefix, r_lo, r_hi, t_loc0);
                            s_meta[4] = FindRleRunBoundedDev(prefix, s_meta[3], r_hi, t_loc1);
                        }
                        __syncthreads();
                        const uint32_t tr_lo = s_meta[3];
                        const uint32_t tr_hi = s_meta[4];
                        if (tr_lo == tr_hi) {
                            if (tx < t_n) {
                                const uint64_t raw = ReadUnalignedRawU(
                                    vals_ptr + static_cast<size_t>(tr_lo) * w, w);
                                d_out_data[out_base + t + tx] =
                                    static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                                if (d_out_valid) {
                                    d_out_valid[out_base + t + tx] =
                                        SegRowValidDev(seg, d_valid_bits, t_loc0 + tx) ? 1u : 0u;
                                }
                            }
                        } else {
                            const uint32_t nruns = tr_hi - tr_lo + 1u;
                            if (nruns <= 256u) {
                                if (tx < nruns) {
                                    s_bp[tx] = prefix[tr_lo + tx];
                                    const uint64_t raw = ReadUnalignedRawU(
                                        vals_ptr + static_cast<size_t>(tr_lo + tx) * w, w);
                                    s_scan[tx] =
                                        static_cast<uint64_t>(ExtendFixedRaw(raw, w, sgn));
                                }
                                if (tx == 0u) {
                                    s_bp[nruns] = prefix[tr_lo + nruns];
                                }
                                __syncthreads();
                                if (tx < t_n) {
                                    const uint32_t lr = t_loc0 + tx;
                                    uint32_t lo = 1u;
                                    uint32_t hi = nruns;
                                    while (lo < hi) {
                                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                                        if (s_bp[mid] <= lr) {
                                            lo = mid + 1u;
                                        } else {
                                            hi = mid;
                                        }
                                    }
                                    const uint32_t rk_loc = lo - 1u;
                                    d_out_data[out_base + t + tx] =
                                        static_cast<DstT>(static_cast<int64_t>(s_scan[rk_loc]));
                                    if (d_out_valid) {
                                        d_out_valid[out_base + t + tx] =
                                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                    }
                                }
                            } else if (tx < t_n) {
                                const uint32_t lr = t_loc0 + tx;
                                const uint32_t rk = FindRleRunBoundedDev(prefix, tr_lo, tr_hi, lr);
                                const uint64_t raw = ReadUnalignedRawU(
                                    vals_ptr + static_cast<size_t>(rk) * w, w);
                                d_out_data[out_base + t + tx] =
                                    static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                                if (d_out_valid) {
                                    d_out_valid[out_base + t + tx] =
                                        SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
                const uint8_t *seg_base = d_payload + seg.payload_off;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                const uint32_t g_lo = loc_start / kBpGroupSize;
                const uint32_t g_hi = (loc_end - 1u) / kBpGroupSize;

                for (uint32_t g = g_lo; g <= g_hi; ++g) {
                    const uint32_t g_row0 = g * kBpGroupSize;
                    const uint32_t g_rows =
                        (g_row0 + kBpGroupSize < seg.row_count) ? kBpGroupSize : (seg.row_count - g_row0);
                    const uint32_t g_row1 = g_row0 + g_rows;
                    const uint32_t emit0 = (loc_start > g_row0) ? loc_start : g_row0;
                    const uint32_t emit1 = (loc_end < g_row1) ? loc_end : g_row1;

                    const BpGroupHeader gh = DecodeBpGroupHeaderDev(seg_base, seg, g);
                    if (gh.mode == TENZZA_BP_CONSTANT) {
                        const DstT v = static_cast<DstT>(ExtendFixedRaw(gh.const_raw, w, sgn));
                        for (uint32_t lr = emit0 + tx; lr < emit1; lr += 256u) {
                            const uint32_t oi = out_base + (lr - loc_start);
                            d_out_data[oi] = v;
                            if (d_out_valid) {
                                d_out_valid[oi] = SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                            }
                        }
                    } else if (gh.mode == TENZZA_BP_CONSTANT_DELTA) {
                        for (uint32_t lr = emit0 + tx; lr < emit1; lr += 256u) {
                            const uint32_t gi = lr - g_row0;
                            const uint64_t raw =
                                gh.const_raw * static_cast<uint64_t>(gi) + gh.frame_raw;
                            const uint32_t oi = out_base + (lr - loc_start);
                            d_out_data[oi] = static_cast<DstT>(ExtendFixedRaw(raw, w, sgn));
                            if (d_out_valid) {
                                d_out_valid[oi] = SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                            }
                        }
                    } else if (gh.mode == TENZZA_BP_FOR) {
                        const uint8_t *packed = seg_base + gh.payload_off;
                        const uint32_t bw = gh.bit_width;
                        const uint32_t first_tile = (emit0 - g_row0) & ~255u;
                        const uint32_t last_end = emit1 - g_row0;
                        for (uint32_t t0 = first_tile; t0 < last_end; t0 += 256u) {
                            const uint32_t t_rows =
                                (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                            const uint32_t sub0 = t0 >> 5;
                            const uint32_t nsubs = (t_rows + 31u) >> 5;
                            LoadBpSliceToSmem(packed, sub0, nsubs, bw, s_bp, tx);
                            __syncthreads();
                            if (tx < t_rows) {
                                const uint32_t lr = g_row0 + t0 + tx;
                                if (lr >= emit0 && lr < emit1) {
                                    const uint64_t u =
                                        ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                                    const uint32_t oi = out_base + (lr - loc_start);
                                    d_out_data[oi] = static_cast<DstT>(
                                        ExtendFixedRaw(u + gh.frame_raw, w, sgn));
                                    if (d_out_valid) {
                                        d_out_valid[oi] =
                                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    } else if (gh.mode == TENZZA_BP_DELTA_FOR) {
                        // Must scan from gi = 0 up to emit1 - g_row0 so prefix sum is exact.
                        const uint8_t *packed = seg_base + gh.payload_off;
                        const uint32_t bw = gh.bit_width;
                        const uint32_t stop_gi = emit1 - g_row0;
                        uint64_t carry = gh.delta_raw;
                        for (uint32_t t0 = 0u; t0 < stop_gi; t0 += 256u) {
                            const uint32_t t_rows =
                                (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                            const uint32_t sub0 = t0 >> 5;
                            const uint32_t nsubs = (t_rows + 31u) >> 5;
                            LoadBpSliceToSmem(packed, sub0, nsubs, bw, s_bp, tx);
                            __syncthreads();
                            uint64_t delta_u = 0ULL;
                            if (tx < t_rows) {
                                const uint64_t u =
                                    ExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                                delta_u = u + gh.frame_raw;
                            }
                            s_scan[tx] = delta_u;
                            BlockInclusiveScanU64(s_scan, tx);
                            if (tx < t_rows) {
                                const uint32_t lr = g_row0 + t0 + tx;
                                if (lr >= emit0 && lr < emit1) {
                                    const uint64_t pref = carry + s_scan[tx];
                                    const uint32_t oi = out_base + (lr - loc_start);
                                    d_out_data[oi] = static_cast<DstT>(ExtendFixedRaw(pref, w, sgn));
                                    if (d_out_valid) {
                                        d_out_valid[oi] =
                                            SegRowValidDev(seg, d_valid_bits, lr) ? 1u : 0u;
                                    }
                                }
                            }
                            carry += s_scan[255u];
                            __syncthreads();
                        }
                    }
                }
            }

            __syncthreads();
            cur = sub_end;
            if (cur >= seg_end) ++s_idx;
        }
    }
}

template <class T>
__global__ void ComputeFlatBlockMinMaxKernel(const T *__restrict__ vals,
                                             const uint8_t *__restrict__ valid,
                                             uint64_t n, uint32_t num_blocks,
                                             int64_t *__restrict__ d_bmin,
                                             int64_t *__restrict__ d_bmax) {
    __shared__ int64_t s_min[256];
    __shared__ int64_t s_max[256];
    const uint32_t tx = threadIdx.x;

    for (uint32_t b = blockIdx.x; b < num_blocks; b += gridDim.x) {
        const uint64_t s = static_cast<uint64_t>(b) * 65536ULL;
        const uint64_t e = (s + 65536ULL < n) ? (s + 65536ULL) : n;
        int64_t mn = INT64_MAX;
        int64_t mx = INT64_MIN;
        for (uint64_t i = s + tx; i < e; i += 256ULL) {
            if (!valid || valid[i] != 0u) {
                const int64_t v = static_cast<int64_t>(vals[i]);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        s_min[tx] = mn;
        s_max[tx] = mx;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                if (s_min[tx + off] < s_min[tx]) s_min[tx] = s_min[tx + off];
                if (s_max[tx + off] > s_max[tx]) s_max[tx] = s_max[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u) {
            d_bmin[b] = s_min[0];
            d_bmax[b] = s_max[0];
        }
        __syncthreads();
    }
}


__global__ void WarmupFixedCompUnpackNoopKernel() {}

} // namespace

using namespace fixed_comp_detail;

// ============================================================================
// Public Internal Entry Points (namespace tenzza::storage::internal)
// ============================================================================

uint8_t FixedCompAutoNarrowWidth(const GpuFixedCompCol &col) {
    if (col.has_minmax) {
        if (col.min_val >= -128LL && col.max_val <= 127LL) return 1u;
        if (col.min_val >= -32768LL && col.max_val <= 32767LL) return 2u;
        if (col.min_val >= INT32_MIN && col.max_val <= INT32_MAX) return 4u;
        return 8u;
    }
    if (col.is_signed) return col.src_width;
    if (col.src_width == 1u) return 2u;
    if (col.src_width == 2u) return 4u;
    return 8u;
}

bool ShouldUseFixedCompTileStreaming(const GpuFixedCompCol &col) {
    const uint8_t dst_w = FixedCompAutoNarrowWidth(col);
    const uint32_t num_blocks = static_cast<uint32_t>((col.total_rows + 65535ULL) / 65536ULL);
    const size_t flat_bytes = static_cast<size_t>(col.total_rows) * dst_w +
                              (col.has_null ? static_cast<size_t>(col.total_rows) : 0u) +
                              2u * static_cast<size_t>(num_blocks) * sizeof(int64_t);
    size_t budget = 0u;
    {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        budget = Store().Budget();
    }
    return flat_bytes > budget / 3u;
}

int UnpackFixedCompTile(const GpuFixedCompCol &col, uint64_t tile_start, uint32_t tile_rows,
                        uint8_t dst_width, void *d_dst_data, uint8_t *d_dst_valid,
                        hipStream_t stream) {
    if (tile_rows == 0u) return 0;
    if (!d_dst_data || tile_start + static_cast<uint64_t>(tile_rows) > col.total_rows) return -1;
    if (dst_width != 1u && dst_width != 2u && dst_width != 4u && dst_width != 8u) return -1;
    if (col.num_segs == 0u || !col.d_segs) return -1;

    const uint64_t tile_end = tile_start + static_cast<uint64_t>(tile_rows);
    // Binary search overlapping segment range [seg_lo, seg_hi) on host in O(log num_segs).
    uint32_t lo = 0u, hi = col.num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (col.h_segs[mid].row_start + col.h_segs[mid].row_count <= tile_start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint32_t seg_lo = lo;
    hi = col.num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (col.h_segs[mid].row_start < tile_end) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint32_t seg_hi = lo;
    if (seg_lo >= seg_hi) return -1;

    const uint32_t num_chunks = (tile_rows + 2047u) / 2048u;
    const uint32_t grid = std::min<uint32_t>(num_chunks, 65535u);
    if (dst_width == 1u) {
        UnpackFixedCompRangeKernel<int8_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int8_t *>(d_dst_data), d_dst_valid);
    } else if (dst_width == 2u) {
        UnpackFixedCompRangeKernel<int16_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int16_t *>(d_dst_data), d_dst_valid);
    } else if (dst_width == 4u) {
        UnpackFixedCompRangeKernel<int32_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int32_t *>(d_dst_data), d_dst_valid);
    } else {
        UnpackFixedCompRangeKernel<int64_t><<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_payload, col.d_valid_bits, col.d_rle_prefix, seg_lo, seg_hi,
            tile_start, tile_rows, static_cast<int64_t *>(d_dst_data), d_dst_valid);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

namespace {

struct FixedUnpackStreamPool {
    static constexpr uint32_t kNumSlots = 4u;
    std::mutex mu;
    uint32_t busy_mask = 0u;
    hipStream_t streams[kNumSlots] = {nullptr, nullptr, nullptr, nullptr};

    static FixedUnpackStreamPool &Instance() {
        static auto *inst = new FixedUnpackStreamPool();
        return *inst;
    }
};

struct FixedUnpackStreamLease {
    hipStream_t stream = nullptr;
    int slot_idx = -1;
    bool owned = false;

    bool Acquire(hipStream_t caller_stream) {
        if (caller_stream != nullptr) {
            stream = caller_stream;
            return true;
        }
        auto &pool = FixedUnpackStreamPool::Instance();
        int picked = -1;
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (uint32_t i = 0u; i < FixedUnpackStreamPool::kNumSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
        }
        if (picked >= 0) {
            if (pool.streams[picked] == nullptr) {
                if (hipStreamCreateWithFlags(&pool.streams[picked], hipStreamNonBlocking) !=
                    hipSuccess) {
                    (void)hipGetLastError();
                    std::lock_guard<std::mutex> lk(pool.mu);
                    pool.busy_mask &= ~(1u << static_cast<uint32_t>(picked));
                    return false;
                }
            }
            slot_idx = picked;
            stream = pool.streams[picked];
            return true;
        }
        if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
            (void)hipGetLastError();
            stream = nullptr;
            return false;
        }
        owned = true;
        return true;
    }

    void Release() {
        if (owned && stream) {
            (void)hipStreamDestroy(stream);
            owned = false;
        }
        if (slot_idx >= 0) {
            auto &pool = FixedUnpackStreamPool::Instance();
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx));
            slot_idx = -1;
        }
        stream = nullptr;
    }

    ~FixedUnpackStreamLease() { Release(); }
};

// Tiny host-only LRU cache of 64K-block ZoneMaps (~24 KiB host RAM per 100M-row column) so
// ephemeral unpacks of compressed columns never re-run ComputeFlatBlockMinMaxKernel.
struct FixedCompHostZmEntry {
    std::weak_ptr<GpuFixedCompCol> owner;
    int64_t min_val = 0LL;
    int64_t max_val = 0LL;
    std::vector<int64_t> h_blk_min;
    std::vector<int64_t> h_blk_max;
};

struct FixedCompHostZmCache {
    static constexpr size_t kMaxEntries = 256u;
    std::mutex mu;
    std::list<FixedCompHostZmEntry> lru;

    static FixedCompHostZmCache &Instance() {
        static auto *inst = new FixedCompHostZmCache();
        return *inst;
    }

    bool Lookup(const std::shared_ptr<GpuFixedCompCol> &owner_sp, uint32_t num_blocks,
                int64_t &min_out, int64_t &max_out, std::vector<int64_t> &h_min_out,
                std::vector<int64_t> &h_max_out) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lru.begin(); it != lru.end();) {
            auto sp = it->owner.lock();
            if (!sp) {
                it = lru.erase(it);
                continue;
            }
            if (sp.get() == owner_sp.get() && it->h_blk_min.size() == num_blocks &&
                it->h_blk_max.size() == num_blocks) {
                min_out = it->min_val;
                max_out = it->max_val;
                h_min_out = it->h_blk_min;
                h_max_out = it->h_blk_max;
                lru.splice(lru.end(), lru, it);
                return true;
            }
            ++it;
        }
        return false;
    }

    void Insert(const std::shared_ptr<GpuFixedCompCol> &owner_sp, int64_t min_val, int64_t max_val,
                const std::vector<int64_t> &h_min, const std::vector<int64_t> &h_max) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lru.begin(); it != lru.end();) {
            auto sp = it->owner.lock();
            if (!sp || sp.get() == owner_sp.get()) {
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
        while (lru.size() >= kMaxEntries) {
            lru.pop_front();
        }
        FixedCompHostZmEntry e{};
        e.owner = owner_sp;
        e.min_val = min_val;
        e.max_val = max_val;
        e.h_blk_min = h_min;
        e.h_blk_max = h_max;
        lru.push_back(std::move(e));
    }
};

// Bounded, drainable LRU cache of unpacked flat views for compressed TENZZA_COL_FIXED_COMP columns.
// Keeps resident GpuColumnStore compressed while avoiding redundant unpacks across consecutive
// queries on the same column; drained BEFORE any DevicePool trim or Store eviction under pressure.
struct FixedCompMruFlatEntry {
    std::weak_ptr<GpuFixedCompCol> owner;
    std::shared_ptr<GpuFixedCol> flat;
    size_t vram_bytes = 0u;
    size_t data_cap_bytes = 0u;
    bool data_from_pool = false;
};

struct FixedCompMruFlatCache {
    std::mutex mu;
    std::list<FixedCompMruFlatEntry> lru;
    size_t cached_bytes = 0u;

    static FixedCompMruFlatCache &Instance() {
        static auto *inst = new FixedCompMruFlatCache();
        return *inst;
    }

    static size_t CapacityBytes(int device_id, size_t held_bytes, size_t *free_out = nullptr,
                                size_t *reserve_out = nullptr) {
        const auto &profile = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
            (void)hipGetLastError();
            free_b = static_cast<size_t>(profile.total_vram_bytes / 2ULL);
        }
        if (free_out) *free_out = free_b;
        if (reserve_out) *reserve_out = static_cast<size_t>(profile.ScratchReserveBytes());
        const uint64_t eff_free =
            static_cast<uint64_t>(free_b) + static_cast<uint64_t>(held_bytes);
        return static_cast<size_t>(profile.FixedCompMruCapBytes(eff_free));
    }

    std::shared_ptr<GpuFixedCol> Lookup(const std::shared_ptr<GpuFixedCompCol> &owner_sp) {
        std::vector<std::shared_ptr<GpuFixedCol>> expired_drops;
        std::shared_ptr<GpuFixedCol> hit;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                auto sp = it->owner.lock();
                if (!sp) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    expired_drops.push_back(std::move(it->flat));
                    it = lru.erase(it);
                    continue;
                }
                if (sp.get() == owner_sp.get()) {
                    hit = it->flat;
                    lru.splice(lru.end(), lru, it);
                    break;
                }
                ++it;
            }
        }
        expired_drops.clear();
        return hit;
    }

    void PrepareRoomAndTrySteal(size_t data_bytes, size_t valid_bytes, void *&stolen_data_out,
                                size_t &stolen_cap_out) {
        stolen_data_out = nullptr;
        stolen_cap_out = 0u;
        size_t cur_cached = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_cached = cached_bytes;
        }
        size_t free_b = 0u;
        size_t reserve_b = 0u;
        const size_t cap = CapacityBytes(0, cur_cached, &free_b, &reserve_b);
        const size_t incoming_bytes = data_bytes + valid_bytes;
        const size_t max_steal_cap = std::max<size_t>(cap, data_bytes * 2u);
        std::vector<std::shared_ptr<GpuFixedCol>> to_drop;
        auto try_steal_from = [&](FixedCompMruFlatEntry &ent) {
            if (stolen_data_out != nullptr || !ent.data_from_pool || !ent.flat ||
                ent.flat->d_data == nullptr || ent.flat.use_count() != 1) {
                return;
            }
            if (ent.data_cap_bytes >= data_bytes && ent.data_cap_bytes <= max_steal_cap &&
                ent.data_cap_bytes + valid_bytes <= cap) {
                stolen_data_out = ent.flat->d_data;
                stolen_cap_out = ent.data_cap_bytes;
                ent.flat->d_data = nullptr;
            }
        };
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                if (it->owner.expired()) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    try_steal_from(*it);
                    to_drop.push_back(std::move(it->flat));
                    it = lru.erase(it);
                } else {
                    ++it;
                }
            }
            if (incoming_bytes <= cap) {
                for (auto it = lru.begin();
                     it != lru.end() && cached_bytes + incoming_bytes > cap;) {
                    if (it->flat.use_count() == 1) {
                        cached_bytes =
                            (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                        try_steal_from(*it);
                        to_drop.push_back(std::move(it->flat));
                        it = lru.erase(it);
                    } else {
                        ++it;
                    }
                }
            } else {
                // Ephemeral unpack (> cap): only reclaim idle MRU entries when physical free VRAM
                // is genuinely below `incoming_bytes + reserve_b`, and only for the actual deficit.
                const uint64_t need_free =
                    static_cast<uint64_t>(incoming_bytes) + static_cast<uint64_t>(reserve_b);
                if (static_cast<uint64_t>(free_b) < need_free) {
                    const uint64_t deficit = need_free - static_cast<uint64_t>(free_b);
                    uint64_t reclaimed = 0ULL;
                    for (auto it = lru.begin(); it != lru.end() && reclaimed < deficit;) {
                        if (it->flat.use_count() == 1) {
                            reclaimed += static_cast<uint64_t>(it->vram_bytes);
                            cached_bytes = (it->vram_bytes <= cached_bytes)
                                               ? (cached_bytes - it->vram_bytes)
                                               : 0u;
                            to_drop.push_back(std::move(it->flat));
                            it = lru.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
            }
        }
        // Release slabs strictly outside mu so DevicePool can immediately recycle them.
        to_drop.clear();
    }

    std::shared_ptr<GpuFixedCol> InsertOrReuse(const std::shared_ptr<GpuFixedCompCol> &owner_sp,
                                               std::shared_ptr<GpuFixedCol> flat_sp,
                                               size_t data_cap_bytes, size_t valid_bytes,
                                               bool data_from_pool) {
        const size_t flat_bytes = data_cap_bytes + valid_bytes;
        if (!owner_sp || !flat_sp) return flat_sp;
        size_t cur_cached = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_cached = cached_bytes;
        }
        size_t free_b = 0u;
        size_t reserve_b = 0u;
        size_t cap = CapacityBytes(0, cur_cached + flat_bytes, &free_b, &reserve_b);
        const size_t tight_floor = std::min<size_t>(512ULL << 20, reserve_b / 2u);
        if (free_b < tight_floor) {
            cap = std::min<size_t>(cap, free_b / 2u);
        }
        if (flat_bytes > cap) return flat_sp;
        std::vector<std::shared_ptr<GpuFixedCol>> to_drop;
        std::shared_ptr<GpuFixedCol> result = flat_sp;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                auto sp = it->owner.lock();
                if (!sp) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    to_drop.push_back(std::move(it->flat));
                    it = lru.erase(it);
                    continue;
                }
                if (sp.get() == owner_sp.get()) {
                    result = it->flat;
                    lru.splice(lru.end(), lru, it);
                    to_drop.push_back(std::move(flat_sp));
                    break;
                }
                ++it;
            }
            if (result.get() == flat_sp.get()) {
                for (auto it = lru.begin();
                     it != lru.end() && cached_bytes + flat_bytes > cap;) {
                    if (it->flat.use_count() == 1) {
                        cached_bytes =
                            (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                        to_drop.push_back(std::move(it->flat));
                        it = lru.erase(it);
                    } else {
                        ++it;
                    }
                }
                if (cached_bytes + flat_bytes <= cap) {
                    lru.push_back(FixedCompMruFlatEntry{owner_sp, flat_sp, flat_bytes,
                                                        data_cap_bytes, data_from_pool});
                    cached_bytes += flat_bytes;
                }
            }
        }
        to_drop.clear();
        return result;
    }

    void DrainUnpinned() {
        std::vector<std::shared_ptr<GpuFixedCol>> to_drop;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end();) {
                if (it->owner.expired() || it->flat.use_count() == 1) {
                    cached_bytes =
                        (it->vram_bytes <= cached_bytes) ? (cached_bytes - it->vram_bytes) : 0u;
                    to_drop.push_back(std::move(it->flat));
                    it = lru.erase(it);
                } else {
                    ++it;
                }
            }
        }
        to_drop.clear();
    }
};

} // namespace

void DrainFixedCompMruFlatCache() {
    FixedCompMruFlatCache::Instance().DrainUnpinned();
}

std::shared_ptr<GpuFixedCol> LookupFixedCompMruFlat(
    const std::shared_ptr<GpuFixedCompCol> &owner_sp) {
    if (!owner_sp) return nullptr;
    return FixedCompMruFlatCache::Instance().Lookup(owner_sp);
}

std::shared_ptr<GpuFixedCol> EnsureFixedCompFlat(const TenzzaColKey &key,
                                                 const std::shared_ptr<GpuColEntry> &entry,
                                                 hipStream_t stream) {
    if (!entry) return nullptr;
    if (entry->layout == TENZZA_COL_FIXED && entry->fixed) return entry->fixed;
    if (entry->layout != TENZZA_COL_FIXED_COMP || !entry->fixed_comp) return nullptr;

    auto existing = Store().GetLazyFlat(entry);
    if (existing) return WrapAliasedFlatPin(entry->fixed_comp, existing);

    if (!EnsureDevice0()) return nullptr;
    const GpuFixedCompCol &fc = *entry->fixed_comp;
    if (fc.total_rows == 0ULL) return nullptr;

    const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
    const uint32_t num_blocks = static_cast<uint32_t>((fc.total_rows + 65535ULL) / 65536ULL);
    const size_t data_bytes = static_cast<size_t>(fc.total_rows) * dst_w;
    const size_t valid_bytes = fc.has_null ? static_cast<size_t>(fc.total_rows) : 0u;
    const size_t zm_bytes = static_cast<size_t>(num_blocks) * sizeof(int64_t);
    const bool alias_payload = IsExactDenseFlatForFixedCol(fc, dst_w);
    // Keep genuinely compressed columns (>= 20% VRAM savings) compressed in Store(); materialize
    // flat views on demand via the bounded DevicePool-backed MRU flat scratch cache instead of
    // permanently attaching lazy_flat or promoting back to dense flat.
    // Never evict warm resident store columns solely to cache a derived lazy flat view: if
    // Store().used_bytes + flat_bytes > Store().Budget(), route to MRU/ephemeral scratch.
    bool use_mru_scratch =
        (!alias_payload && data_bytes > 0u && fc.vram_bytes * 100u < data_bytes * 80u);
    const size_t flat_bytes = alias_payload ? 0u : (data_bytes + valid_bytes);
    if (!alias_payload && !use_mru_scratch) {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        const size_t limit = Store().Budget();
        const bool fits_budget =
            (flat_bytes <= limit / 3u && entry->vram_bytes + flat_bytes <= limit &&
             flat_bytes <= limit && Store().used_bytes <= limit - flat_bytes);
        const bool fits_pin =
            (!entry->pinned || Store().PinnedBytesLocked() + flat_bytes <= Store().PinBudgetLocked());
        if (!fits_budget || !fits_pin) {
            use_mru_scratch = true;
        }
    }

    void *stolen_mru_data = nullptr;
    size_t stolen_mru_cap = 0u;
    if (use_mru_scratch) {
        if (auto mru_hit = FixedCompMruFlatCache::Instance().Lookup(entry->fixed_comp)) {
            return mru_hit;
        }
        FixedCompMruFlatCache::Instance().PrepareRoomAndTrySteal(
            data_bytes, valid_bytes, stolen_mru_data, stolen_mru_cap);
    }

    void *alloc_data = nullptr;
    uint8_t *alloc_valid = nullptr;
    size_t alloc_data_cap = data_bytes;
    bool data_from_pool = false;
    bool valid_from_pool = false;
    if (!alias_payload) {
        if (use_mru_scratch) {
            if (stolen_mru_data != nullptr) {
                alloc_data = stolen_mru_data;
                alloc_data_cap = stolen_mru_cap;
                data_from_pool = true;
            } else {
                data_from_pool = TryAllocViaOptionalDevicePool(&alloc_data, data_bytes);
                if (!data_from_pool &&
                    !StoreAllocWithEvict(&alloc_data, data_bytes, /*protect=*/entry.get())) {
                    return nullptr;
                }
            }
            if (fc.has_null) {
                void *vp = nullptr;
                valid_from_pool = TryAllocViaOptionalDevicePool(&vp, valid_bytes);
                if (!valid_from_pool &&
                    !StoreAllocWithEvict(&vp, valid_bytes, /*protect=*/entry.get())) {
                    if (data_from_pool) FreeViaOptionalDevicePool(alloc_data);
                    else (void)hipFree(alloc_data);
                    return nullptr;
                }
                alloc_valid = static_cast<uint8_t *>(vp);
            }
        } else {
            if (!StoreAllocWithEvict(&alloc_data, data_bytes, /*protect=*/entry.get())) {
                return nullptr;
            }
            if (fc.has_null &&
                !StoreAllocWithEvict(&alloc_valid, valid_bytes, /*protect=*/entry.get())) {
                (void)hipFree(alloc_data);
                return nullptr;
            }
        }
    }

    std::shared_ptr<GpuFixedCol> flat;
    if (alias_payload) {
        flat = std::shared_ptr<GpuFixedCol>(
            new GpuFixedCol(),
            [](GpuFixedCol *p) {
                if (!p) return;
                p->d_data = nullptr; // Non-owning alias of parent GpuFixedCompCol::d_payload.
                delete p;
            });
        flat->d_data = fc.d_payload;
    } else if (data_from_pool || valid_from_pool) {
        flat = std::shared_ptr<GpuFixedCol>(
            new GpuFixedCol(),
            [data_from_pool, valid_from_pool](GpuFixedCol *p) {
                if (!p) return;
                if (p->d_data && data_from_pool) {
                    FreeViaOptionalDevicePool(p->d_data);
                    p->d_data = nullptr;
                }
                if (p->d_valid && valid_from_pool) {
                    FreeViaOptionalDevicePool(p->d_valid);
                    p->d_valid = nullptr;
                }
                delete p;
            });
        flat->d_data = alloc_data;
        flat->d_valid = alloc_valid;
    } else {
        flat = std::make_shared<GpuFixedCol>();
        flat->d_data = alloc_data;
        flat->d_valid = alloc_valid;
    }
    flat->rows = fc.total_rows;
    flat->width = dst_w;
    flat->has_null = fc.has_null;
    flat->num_blocks = num_blocks;
    flat->vram_bytes = flat_bytes;

    // Determine whether host 64K-block ZoneMaps can be populated without any GPU reduction.
    bool all_all_null = true;
    bool segs_fine_enough = true;
    for (uint32_t s = 0u; s < fc.num_segs; ++s) {
        if (fc.h_segs[s].encoding != TENZZA_FIXED_SEG_CONST_ALL_NULL &&
            fc.h_segs[s].valid_kind != TENZZA_VALID_ALL_NULL) {
            all_all_null = false;
            if (fc.h_segs[s].row_count > 65536u &&
                fc.h_segs[s].encoding != TENZZA_FIXED_SEG_CONST_VAL) {
                segs_fine_enough = false;
            }
        }
    }

    bool zm_ready = false;
    if (all_all_null || (fc.has_minmax && segs_fine_enough)) {
        flat->min_val = fc.has_minmax ? fc.min_val : 0LL;
        flat->max_val = fc.has_minmax ? fc.max_val : 0LL;
        flat->h_blk_min.assign(num_blocks, std::numeric_limits<int64_t>::max());
        flat->h_blk_max.assign(num_blocks, std::numeric_limits<int64_t>::min());
        uint32_t seg_cursor = 0u;
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            const uint64_t b0 = static_cast<uint64_t>(b) * 65536ULL;
            const uint64_t b1 = std::min<uint64_t>(fc.total_rows, b0 + 65536ULL);
            while (seg_cursor < fc.num_segs &&
                   fc.h_segs[seg_cursor].row_start + fc.h_segs[seg_cursor].row_count <= b0) {
                ++seg_cursor;
            }
            int64_t mn = std::numeric_limits<int64_t>::max();
            int64_t mx = std::numeric_limits<int64_t>::min();
            for (uint32_t s = seg_cursor; s < fc.num_segs && fc.h_segs[s].row_start < b1; ++s) {
                if (fc.h_segs[s].has_minmax != 0u) {
                    if (fc.h_segs[s].min_val < mn) mn = fc.h_segs[s].min_val;
                    if (fc.h_segs[s].max_val > mx) mx = fc.h_segs[s].max_val;
                }
            }
            flat->h_blk_min[b] = mn;
            flat->h_blk_max[b] = mx;
        }
        zm_ready = true;
    } else if (FixedCompHostZmCache::Instance().Lookup(entry->fixed_comp, num_blocks, flat->min_val,
                                                       flat->max_val, flat->h_blk_min,
                                                       flat->h_blk_max)) {
        zm_ready = true;
    }

    const bool need_gpu_work = (!alias_payload) || (!zm_ready);
    FixedUnpackStreamLease stream_lease;
    if (need_gpu_work) {
        if (!stream_lease.Acquire(stream)) return nullptr;
        hipStream_t eff_stream = stream_lease.stream;

        // Pure-GPU warp-unpack in VRAM (bypassed completely when aliasing contiguous d_payload!).
        if (!alias_payload) {
            constexpr uint64_t kMaxChunkRows = 1ULL << 30;
            for (uint64_t off = 0ULL; off < fc.total_rows; off += kMaxChunkRows) {
                const uint32_t take =
                    static_cast<uint32_t>(std::min<uint64_t>(kMaxChunkRows, fc.total_rows - off));
                void *dst_ptr =
                    static_cast<uint8_t *>(flat->d_data) + static_cast<size_t>(off) * dst_w;
                uint8_t *val_ptr = flat->d_valid ? (flat->d_valid + off) : nullptr;
                if (UnpackFixedCompTile(fc, off, take, dst_w, dst_ptr, val_ptr, eff_stream) != 0) {
                    return nullptr;
                }
            }
        }

        if (!zm_ready) {
            const size_t tmp_zm_total = Align256(zm_bytes) * 2u;
            void *d_tmp_zm = nullptr;
            bool zm_from_pool = TryAllocViaOptionalDevicePool(&d_tmp_zm, tmp_zm_total);
            if (!zm_from_pool &&
                !StoreAllocWithEvict(&d_tmp_zm, tmp_zm_total, /*protect=*/entry.get())) {
                return nullptr;
            }
            struct TmpZmGuard {
                void *ptr = nullptr;
                bool from_pool = false;
                hipStream_t sync_s = nullptr;
                ~TmpZmGuard() {
                    if (ptr) {
                        if (sync_s) (void)hipStreamSynchronize(sync_s);
                        if (from_pool) FreeViaOptionalDevicePool(ptr);
                        else (void)hipFree(ptr);
                        ptr = nullptr;
                    }
                }
            } zm_guard{d_tmp_zm, zm_from_pool, eff_stream};

            auto *d_zm_min = static_cast<int64_t *>(d_tmp_zm);
            auto *d_zm_max = reinterpret_cast<int64_t *>(
                static_cast<uint8_t *>(d_tmp_zm) + Align256(zm_bytes));

            const uint32_t zgrid = std::min<uint32_t>(num_blocks, 4096u);
            if (dst_w == 1u) {
                ComputeFlatBlockMinMaxKernel<int8_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int8_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            } else if (dst_w == 2u) {
                ComputeFlatBlockMinMaxKernel<int16_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int16_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            } else if (dst_w == 4u) {
                ComputeFlatBlockMinMaxKernel<int32_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int32_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            } else {
                ComputeFlatBlockMinMaxKernel<int64_t><<<zgrid, 256, 0, eff_stream>>>(
                    static_cast<const int64_t *>(flat->d_data), flat->d_valid, fc.total_rows,
                    num_blocks, d_zm_min, d_zm_max);
            }
            flat->h_blk_min.resize(num_blocks);
            flat->h_blk_max.resize(num_blocks);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(flat->h_blk_min.data(), d_zm_min, zm_bytes, hipMemcpyDeviceToHost,
                               eff_stream) != hipSuccess ||
                hipMemcpyAsync(flat->h_blk_max.data(), d_zm_max, zm_bytes, hipMemcpyDeviceToHost,
                               eff_stream) != hipSuccess ||
                hipStreamSynchronize(eff_stream) != hipSuccess) {
                return nullptr;
            }
            zm_guard.sync_s = nullptr;
            int64_t gmin = std::numeric_limits<int64_t>::max();
            int64_t gmax = std::numeric_limits<int64_t>::min();
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                if (flat->h_blk_min[b] <= flat->h_blk_max[b]) {
                    if (flat->h_blk_min[b] < gmin) gmin = flat->h_blk_min[b];
                    if (flat->h_blk_max[b] > gmax) gmax = flat->h_blk_max[b];
                }
            }
            if (gmin <= gmax) {
                flat->min_val = gmin;
                flat->max_val = gmax;
            } else {
                flat->min_val = 0LL;
                flat->max_val = 0LL;
            }
            FixedCompHostZmCache::Instance().Insert(entry->fixed_comp, flat->min_val, flat->max_val,
                                                    flat->h_blk_min, flat->h_blk_max);
        } else if (!alias_payload) {
            if (hipStreamSynchronize(eff_stream) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
        }
    }

    if (use_mru_scratch) {
        if (Store().Find(key) == entry) {
            return FixedCompMruFlatCache::Instance().InsertOrReuse(
                entry->fixed_comp, std::move(flat), alloc_data_cap, valid_bytes, data_from_pool);
        }
        return flat;
    }

    // When a large non-null uncompressed-sized column (>= 32 MiB and >= 80% of flat size)
    // materializes a flat copy, replace the store entry with a single unified narrowed
    // TENZZA_COL_FIXED_COMP + zero-copy aliased lazy_flat ONLY if doing so evicts zero warm columns.
    bool can_promote_without_evict = false;
    const size_t alloc_segs_est =
        Align256(static_cast<size_t>(fc.num_segs) * sizeof(FixedCompSegDesc));
    if (!alias_payload && !fc.has_null && fc.has_minmax && fc.num_segs > 0u &&
        fc.vram_bytes >= (32ULL << 20) && fc.vram_bytes * 100u >= flat_bytes * 80u) {
        const size_t promoted_vram = data_bytes + alloc_segs_est;
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        const size_t limit = Store().Budget();
        const size_t base_used =
            (Store().used_bytes >= entry->vram_bytes) ? (Store().used_bytes - entry->vram_bytes) : 0u;
        can_promote_without_evict =
            (flat_bytes <= limit / 3u && promoted_vram <= limit && base_used <= limit - promoted_vram);
    }
    if (can_promote_without_evict && Store().Find(key) == entry) {
        const size_t alloc_segs = alloc_segs_est;
        auto promoted_comp = std::make_shared<GpuFixedCompCol>();
        if (StoreAllocWithEvict(&promoted_comp->d_segs, alloc_segs, /*protect=*/entry.get())) {
            promoted_comp->total_rows = fc.total_rows;
            promoted_comp->src_width = dst_w;
            promoted_comp->is_signed = true;
            promoted_comp->has_null = false;
            promoted_comp->has_minmax = true;
            promoted_comp->min_val = flat->min_val;
            promoted_comp->max_val = flat->max_val;
            promoted_comp->rle_row_fraction = 0.0f;
            promoted_comp->bp_supported_checked = true;
            promoted_comp->bp_supported = true;
            promoted_comp->has_delta_for = false;
            promoted_comp->num_segs = fc.num_segs;
            promoted_comp->h_segs = fc.h_segs;
            promoted_comp->h_seg_min = fc.h_seg_min;
            promoted_comp->h_seg_max = fc.h_seg_max;
            for (uint32_t s = 0u; s < promoted_comp->num_segs; ++s) {
                FixedCompSegDesc &seg = promoted_comp->h_segs[s];
                seg.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
                seg.src_width = dst_w;
                seg.is_signed = 1u;
                seg.seg_has_null = 0u;
                seg.valid_kind = TENZZA_VALID_ALL_VALID;
                seg.payload_off = seg.row_start * static_cast<uint64_t>(dst_w);
                seg.payload_bytes = static_cast<uint32_t>(
                    static_cast<uint64_t>(seg.row_count) * static_cast<uint64_t>(dst_w));
                seg.aux_off = 0u;
                seg.entry_count = 0u;
                seg.rle_prefix_off = 0u;
                seg.valid_off = 0ULL;
                seg.valid_bytes = 0u;
            }
            hipStream_t pstream = stream_lease.stream;
            if (!pstream && !stream_lease.Acquire(stream)) {
                (void)hipGetLastError();
            } else {
                pstream = stream_lease.stream;
                if (hipMemcpyAsync(promoted_comp->d_segs, promoted_comp->h_segs.data(),
                                   static_cast<size_t>(promoted_comp->num_segs) *
                                       sizeof(FixedCompSegDesc),
                                   hipMemcpyHostToDevice, pstream) == hipSuccess &&
                    hipStreamSynchronize(pstream) == hipSuccess) {
                    promoted_comp->d_payload = static_cast<uint8_t *>(flat->d_data);
                    promoted_comp->payload_bytes = data_bytes;
                    promoted_comp->vram_bytes = data_bytes + alloc_segs;

                    auto aliased = std::shared_ptr<GpuFixedCol>(
                        new GpuFixedCol(),
                        [](GpuFixedCol *p) {
                            if (!p) return;
                            p->d_data = nullptr; // Owned by parent GpuFixedCompCol::d_payload.
                            delete p;
                        });
                    aliased->rows = flat->rows;
                    aliased->width = flat->width;
                    aliased->has_null = false;
                    aliased->min_val = flat->min_val;
                    aliased->max_val = flat->max_val;
                    aliased->d_data = promoted_comp->d_payload;
                    aliased->d_valid = nullptr;
                    aliased->num_blocks = flat->num_blocks;
                    aliased->h_blk_min = std::move(flat->h_blk_min);
                    aliased->h_blk_max = std::move(flat->h_blk_max);
                    aliased->vram_bytes = 0u;

                    flat->d_data = nullptr;

                    promoted_comp->lazy_flat = aliased;
                    auto promoted_entry = std::make_shared<GpuColEntry>();
                    promoted_entry->layout = TENZZA_COL_FIXED_COMP;
                    promoted_entry->vram_bytes = promoted_comp->vram_bytes;
                    promoted_entry->fixed_comp = promoted_comp;
                    (void)Store().TryReplaceWithoutEvict(key, entry, std::move(promoted_entry));
                    return WrapAliasedFlatPin(promoted_comp, aliased);
                }
                (void)hipGetLastError();
            }
        }
    }

    // Publish orphan-free (returns ephemerally without leak if evicted or > Budget()/3).
    auto attached = Store().AttachLazyFlat(key, entry, std::move(flat));
    return alias_payload ? WrapAliasedFlatPin(entry->fixed_comp, attached) : attached;
}

void WarmupFixedCompUnpackModule(hipStream_t stream) {
    WarmupFixedCompUnpackNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

} // namespace tenzza::storage::internal
