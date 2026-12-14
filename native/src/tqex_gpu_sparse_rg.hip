// SPDX-License-Identifier: Apache-2.0
// Sparse per-RowGroup VRAM slice lookup, upload & batched multi-RG GPU operators:
//   - StoreHasSparseRg
//   - StoreUploadSparseRgVarchar
//   - ResSparseSelectiveGrouped
//   - ResSparseContainsGrouped
//   - ResSparseFilteredTopN
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-waits, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

#include <string>
#include <unordered_set>

namespace tqex_gpu_store_internal {

namespace {

constexpr uint32_t kSparseMaxProbe = 512u;
constexpr uint32_t kSparseTopNBlockKMax = 64u;
constexpr uint32_t kSparseTopNSmemBuf = 512u;
constexpr uint32_t kSparseSelMaxDirectCands = 1u << 20; // 1M compact candidates
constexpr uint32_t kSparseBatchMaxRows = 1u << 25;      // 32M rows per batched slice pass

// ============================================================================
// 0. Portable Device Primitives & Topology Helpers (CUDA + ROCm wave32/wave64)
// ============================================================================
inline uint32_t GetGpuCuCountSparse() {
    static const uint32_t cached = []() -> uint32_t {
        int dev = 0, cus = 0;
        (void)hipGetDevice(&dev);
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<uint32_t>(cus);
        }
#else
        if (hipDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<uint32_t>(cus);
        }
#endif
        return 64u;
    }();
    return cached;
}

inline uint32_t PersistentGridBlocksSparse(uint64_t n, uint32_t waves_per_cu = 4u) {
    if (n == 0ULL) return 1u;
    const uint64_t need = (n + 255ULL) / 256ULL;
    const uint64_t cap = std::max<uint64_t>(1ULL, static_cast<uint64_t>(GetGpuCuCountSparse()) *
                                                      static_cast<uint64_t>(waves_per_cu));
    return static_cast<uint32_t>(need < cap ? need : cap);
}

#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
using SparseSubgroupMask = unsigned long long;
__device__ __forceinline__ SparseSubgroupMask SparseSubgroupBallot(bool pred) {
    return static_cast<SparseSubgroupMask>(__ballot(pred));
}
__device__ __forceinline__ unsigned SparseSubgroupPopc(SparseSubgroupMask m) {
    return static_cast<unsigned>(__popcll(m));
}
__device__ __forceinline__ SparseSubgroupMask SparseSubgroupLaneLtMask(unsigned lane) {
    return (lane >= 64u) ? ~0ULL : ((1ULL << lane) - 1ULL);
}
template <class T>
__device__ __forceinline__ T SparseAtomicLoadRelaxed(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
using SparseSubgroupMask = unsigned int;
__device__ __forceinline__ SparseSubgroupMask SparseSubgroupBallot(bool pred) {
    return __ballot_sync(0xFFFFFFFFu, pred);
}
__device__ __forceinline__ unsigned SparseSubgroupPopc(SparseSubgroupMask m) {
    return static_cast<unsigned>(__popc(m));
}
__device__ __forceinline__ SparseSubgroupMask SparseSubgroupLaneLtMask(unsigned lane) {
    return (1u << lane) - 1u;
}
template <class T>
__device__ __forceinline__ T SparseAtomicLoadRelaxed(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

__device__ __forceinline__ unsigned SparseBlockExclusiveScanBool256(bool pred, unsigned *out_total) {
    __shared__ unsigned s_wave_totals[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    const SparseSubgroupMask mask = SparseSubgroupBallot(pred);
    const unsigned in_wave = SparseSubgroupPopc(mask & SparseSubgroupLaneLtMask(lane));
    if (lane == 0u) {
        s_wave_totals[wid] = SparseSubgroupPopc(mask);
    }
    __syncthreads();
    unsigned wave_base = 0u;
    unsigned total = 0u;
    #pragma unroll
    for (unsigned w = 0u; w < 8u; ++w) {
        if (w < nwaves) {
            const unsigned c = s_wave_totals[w];
            if (w < wid) wave_base += c;
            total += c;
        }
    }
    if (out_total) *out_total = total;
    __syncthreads();
    return wave_base + in_wave;
}

__device__ __forceinline__ uint32_t FindRgByRowDev(const uint64_t *__restrict__ rg_prefix,
                                                   uint32_t num_rgs, uint64_t g_row) {
    uint32_t lo = 0u;
    uint32_t hi = num_rgs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (rg_prefix[mid] <= g_row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ============================================================================
// 1. Common Sparse-or-Full Column View Descriptors & Cached Multi-RG Resolver
// ============================================================================
struct SparseFixedDev {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    uint8_t width = 8u;
    uint8_t _pad[7]{};
};

struct SparsePredDev {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    uint8_t width = 8u;
    uint8_t _pad[3]{};
    int32_t op = RP_EQ;
    int32_t in_count = 1;
    int32_t _pad2 = 0;
    int64_t vals[8]{};
};

struct SparseStrDev {
    FlexStrColDev col{};
    uint64_t row_base = 0ULL; // 0 for RG-local sparse slice, rg_start for full-column fallback
    uint32_t seg_lo = 0u;     // narrowed VNative segment range [seg_lo, seg_hi) for this RG
    uint32_t seg_hi = 0u;
};

__device__ __forceinline__ VarcharNativeRowSpan ReadSparseStrDev(
    const SparseStrDev &s, uint32_t local_row,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    const uint64_t abs_row = s.row_base + static_cast<uint64_t>(local_row);
    if (s.col.kind == 1 && s.seg_lo < s.seg_hi) {
        const VNativeColView &v = s.col.vn;
        uint32_t lo = s.seg_lo;
        uint32_t hi = s.seg_hi;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            const uint64_t rs = v.d_segs[mid].row_start;
            if (abs_row < rs) {
                hi = mid;
            } else if (abs_row >= rs + static_cast<uint64_t>(v.d_segs[mid].row_count)) {
                lo = mid + 1u;
            } else {
                return ReadVNativeSegRowDev(v, mid, static_cast<uint32_t>(abs_row - rs), sym_out,
                                            slen_out);
            }
        }
        sym_out = nullptr;
        slen_out = nullptr;
        VarcharNativeRowSpan nul{};
        nul.is_null = 1u;
        return nul;
    }
    return ReadFlexStrRowDev(s.col, abs_row, sym_out, slen_out);
}

// ============================================================================
// 1b. Batched Multi-RG Compressed Fixed-Column Unpacker (1 Launch for All RGs)
// ============================================================================
constexpr uint32_t kSparseBpGroupSize = 2048u;

__device__ __forceinline__ uint16_t SpReadU16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t SpReadU32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint64_t SpReadU64(const uint8_t *p) {
    return static_cast<uint64_t>(SpReadU32(p)) | (static_cast<uint64_t>(SpReadU32(p + 4)) << 32);
}

__device__ __forceinline__ uint64_t SpReadRawU(const uint8_t *p, uint8_t width) {
    if (width == 1u) return static_cast<uint64_t>(p[0]);
    if (width == 2u) return static_cast<uint64_t>(SpReadU16(p));
    if (width == 4u) return static_cast<uint64_t>(SpReadU32(p));
    return SpReadU64(p);
}

__device__ __forceinline__ int64_t SpExtendFixedRaw(uint64_t raw, uint8_t width,
                                                    uint8_t is_signed) {
    if (width == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw))
                         : static_cast<int64_t>(static_cast<uint8_t>(raw));
    }
    if (width == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw))
                         : static_cast<int64_t>(static_cast<uint16_t>(raw));
    }
    if (width == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw))
                         : static_cast<int64_t>(static_cast<uint32_t>(raw));
    }
    return static_cast<int64_t>(raw);
}

__device__ __forceinline__ bool SpSegRowValidDev(const FixedCompSegDesc &seg,
                                                 const uint64_t *__restrict__ d_valid_bits,
                                                 uint32_t local_row) {
    if (seg.valid_kind == TQEX_VALID_ALL_VALID) return true;
    if (seg.valid_kind == TQEX_VALID_ALL_NULL) return false;
    const uint64_t *words = d_valid_bits + (seg.valid_off >> 3);
    return ((words[local_row >> 6] >> (local_row & 63u)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ uint32_t SpFindRleRunDev(const uint32_t *__restrict__ prefix,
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

__device__ __forceinline__ uint32_t SpFindRleRunBoundedDev(const uint32_t *__restrict__ prefix,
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

__device__ __forceinline__ uint32_t SpFindSegForRowDev(const FixedCompSegDesc *__restrict__ d_segs,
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

struct SpBpGroupHeader {
    uint8_t mode;
    uint8_t bit_width;
    uint32_t payload_off;
    uint64_t frame_raw;
    uint64_t const_raw;
    uint64_t delta_raw;
};

__device__ __forceinline__ SpBpGroupHeader SpDecodeBpGroupHeaderDev(const uint8_t *seg_base,
                                                                    const FixedCompSegDesc &seg,
                                                                    uint32_t group_idx) {
    SpBpGroupHeader h{};
    const uint32_t meta_pos = seg.aux_off - (group_idx + 1u) * 4u;
    const uint32_t enc = SpReadU32(seg_base + meta_pos);
    h.mode = static_cast<uint8_t>(enc >> 24);
    const uint32_t off = enc & 0x00FFFFFFu;
    const uint8_t *gptr = seg_base + off;
    const uint8_t w = seg.src_width;
    const uint8_t max_bits = static_cast<uint8_t>(w * 8u);

    if (h.mode == TQEX_BP_CONSTANT) {
        h.const_raw = SpReadRawU(gptr, w);
        h.payload_off = off + w;
    } else if (h.mode == TQEX_BP_CONSTANT_DELTA) {
        h.frame_raw = SpReadRawU(gptr, w);
        h.const_raw = SpReadRawU(gptr + w, w);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TQEX_BP_FOR) {
        h.frame_raw = SpReadRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(SpReadRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TQEX_BP_DELTA_FOR) {
        h.frame_raw = SpReadRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(SpReadRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.delta_raw = SpReadRawU(gptr + 2u * w, w);
        h.payload_off = off + 3u * w;
    }
    return h;
}

__device__ __forceinline__ void SpLoadBpSliceToSmem(const uint8_t *__restrict__ src_packed,
                                                    uint32_t sub0, uint32_t slice_subblocks,
                                                    uint32_t bw, uint32_t *__restrict__ s_bp,
                                                    uint32_t tx) {
    const uint32_t nbytes = slice_subblocks * 4u * bw;
    if (nbytes == 0u) return;
    const uint8_t *__restrict__ in = src_packed + static_cast<size_t>(sub0) * 4u * bw;
    uint8_t *__restrict__ out = reinterpret_cast<uint8_t *>(s_bp);
    for (uint32_t b = tx; b < nbytes; b += 256u) {
        out[b] = in[b];
    }
}

__device__ __forceinline__ uint64_t SpExtractBpU64FromSmem(const uint32_t *__restrict__ s_bp,
                                                           uint32_t sb, uint32_t lane,
                                                           uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t *__restrict__ words = s_bp + sb * bw;
    const uint32_t bit_pos = lane * bw;
    const uint32_t widx = bit_pos >> 5;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(words[widx]) >> shift;
    if (shift + bw > 32u) {
        val |= static_cast<uint64_t>(words[widx + 1u]) << (32u - shift);
    }
    if (shift + bw > 64u) {
        val |= static_cast<uint64_t>(words[widx + 2u]) << (64u - shift);
    }
    if (bw < 64u) {
        val &= (1ULL << bw) - 1ULL;
    }
    return val;
}

__device__ __forceinline__ void SpBlockInclusiveScanU64(uint64_t *__restrict__ s_scan,
                                                        uint32_t tx) {
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint64_t add = (tx >= off) ? s_scan[tx - off] : 0ULL;
        __syncthreads();
        s_scan[tx] += add;
        __syncthreads();
    }
}

__device__ __forceinline__ void SpWriteUnpackedValDev(void *__restrict__ d_out, uint8_t dst_w,
                                                      uint32_t idx, int64_t v) {
    if (dst_w == 8u) {
        static_cast<int64_t *>(d_out)[idx] = v;
    } else if (dst_w == 4u) {
        static_cast<int32_t *>(d_out)[idx] = static_cast<int32_t>(v);
    } else if (dst_w == 2u) {
        static_cast<int16_t *>(d_out)[idx] = static_cast<int16_t>(v);
    } else {
        static_cast<int8_t *>(d_out)[idx] = static_cast<int8_t>(v);
    }
}

struct SparseUnpackJobDev {
    const FixedCompSegDesc *d_segs = nullptr;
    const uint8_t *d_payload = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    const uint32_t *d_rle_prefix = nullptr;
    void *d_out_data = nullptr;
    uint8_t *d_out_valid = nullptr;
    uint64_t tile_start = 0ULL;
    uint32_t seg_lo = 0u;
    uint32_t seg_hi = 0u;
    uint32_t tile_rows = 0u;
    uint32_t chunk_prefix = 0u;
    uint8_t dst_w = 8u;
    uint8_t _pad[3]{};
};

__launch_bounds__(256)
__global__ void BatchUnpackSparseFixedKernel(const SparseUnpackJobDev *__restrict__ jobs,
                                             uint32_t num_jobs, uint32_t total_chunks) {
    __shared__ uint32_t s_bp[512];
    __shared__ uint64_t s_scan[256];
    __shared__ uint32_t s_meta[4];

    const uint32_t tx = threadIdx.x;
    for (uint32_t gchunk = blockIdx.x; gchunk < total_chunks; gchunk += gridDim.x) {
        if (tx == 0u) {
            uint32_t lo = 0u, hi = num_jobs;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (jobs[mid].chunk_prefix <= gchunk) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            s_meta[3] = lo;
        }
        __syncthreads();

        const SparseUnpackJobDev job = jobs[s_meta[3]];
        const uint32_t local_chunk = gchunk - job.chunk_prefix;
        const uint64_t tile_end = job.tile_start + static_cast<uint64_t>(job.tile_rows);
        const uint64_t c_start = job.tile_start + static_cast<uint64_t>(local_chunk) * 2048ULL;
        const uint64_t c_end = (c_start + 2048ULL < tile_end) ? (c_start + 2048ULL) : tile_end;
        if (c_start >= c_end) continue;

        if (tx == 0u) {
            s_meta[0] = SpFindSegForRowDev(job.d_segs, job.seg_lo, job.seg_hi, c_start);
        }
        __syncthreads();
        uint32_t s_idx = s_meta[0];

        uint64_t cur = c_start;
        while (cur < c_end && s_idx < job.seg_hi) {
            const FixedCompSegDesc seg = job.d_segs[s_idx];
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
            const uint32_t out_base = static_cast<uint32_t>(sub_start - job.tile_start);

            if (seg.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
                seg.valid_kind == TQEX_VALID_ALL_NULL) {
                for (uint32_t i = tx; i < sub_n; i += 256u) {
                    SpWriteUnpackedValDev(job.d_out_data, job.dst_w, out_base + i, 0LL);
                    if (job.d_out_valid) job.d_out_valid[out_base + i] = 0u;
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_CONST_VAL) {
                const int64_t cv = seg.const_val;
                if (!job.d_out_valid) {
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        SpWriteUnpackedValDev(job.d_out_data, job.dst_w, out_base + i, cv);
                    }
                } else {
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        SpWriteUnpackedValDev(job.d_out_data, job.dst_w, out_base + i, cv);
                        job.d_out_valid[out_base + i] =
                            SpSegRowValidDev(seg, job.d_valid_bits, loc_start + i) ? 1u : 0u;
                    }
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_UNCOMPRESSED) {
                const uint8_t *base = job.d_payload + seg.payload_off;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                for (uint32_t i = tx; i < sub_n; i += 256u) {
                    const uint32_t lr = loc_start + i;
                    const uint64_t raw = SpReadRawU(base + static_cast<size_t>(lr) * w, w);
                    SpWriteUnpackedValDev(job.d_out_data, job.dst_w, out_base + i,
                                          SpExtendFixedRaw(raw, w, sgn));
                    if (job.d_out_valid) {
                        job.d_out_valid[out_base + i] =
                            SpSegRowValidDev(seg, job.d_valid_bits, lr) ? 1u : 0u;
                    }
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_RLE) {
                const uint32_t *prefix = job.d_rle_prefix + seg.rle_prefix_off;
                const uint8_t *vals_ptr = job.d_payload + seg.payload_off + 8u;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                if (tx == 0u) {
                    s_meta[1] = SpFindRleRunDev(prefix, seg.entry_count, loc_start);
                    s_meta[2] = SpFindRleRunDev(prefix, seg.entry_count, loc_end - 1u);
                }
                __syncthreads();
                const uint32_t r_lo = s_meta[1];
                const uint32_t r_hi = s_meta[2];
                if (r_lo == r_hi) {
                    const int64_t v = SpExtendFixedRaw(
                        SpReadRawU(vals_ptr + static_cast<size_t>(r_lo) * w, w), w, sgn);
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        SpWriteUnpackedValDev(job.d_out_data, job.dst_w, out_base + i, v);
                        if (job.d_out_valid) {
                            job.d_out_valid[out_base + i] =
                                SpSegRowValidDev(seg, job.d_valid_bits, loc_start + i) ? 1u : 0u;
                        }
                    }
                } else {
                    for (uint32_t i = tx; i < sub_n; i += 256u) {
                        const uint32_t lr = loc_start + i;
                        const uint32_t rk = SpFindRleRunBoundedDev(prefix, r_lo, r_hi, lr);
                        const uint64_t raw = SpReadRawU(vals_ptr + static_cast<size_t>(rk) * w, w);
                        SpWriteUnpackedValDev(job.d_out_data, job.dst_w, out_base + i,
                                              SpExtendFixedRaw(raw, w, sgn));
                        if (job.d_out_valid) {
                            job.d_out_valid[out_base + i] =
                                SpSegRowValidDev(seg, job.d_valid_bits, lr) ? 1u : 0u;
                        }
                    }
                }
            } else if (seg.encoding == TQEX_FIXED_SEG_BITPACKING) {
                const uint8_t *seg_base = job.d_payload + seg.payload_off;
                const uint8_t w = seg.src_width;
                const uint8_t sgn = seg.is_signed;
                const uint32_t g_lo = loc_start / kSparseBpGroupSize;
                const uint32_t g_hi = (loc_end - 1u) / kSparseBpGroupSize;

                for (uint32_t g = g_lo; g <= g_hi; ++g) {
                    const uint32_t g_row0 = g * kSparseBpGroupSize;
                    const uint32_t g_rows = (g_row0 + kSparseBpGroupSize < seg.row_count)
                                                ? kSparseBpGroupSize
                                                : (seg.row_count - g_row0);
                    const uint32_t g_row1 = g_row0 + g_rows;
                    const uint32_t emit0 = (loc_start > g_row0) ? loc_start : g_row0;
                    const uint32_t emit1 = (loc_end < g_row1) ? loc_end : g_row1;

                    const SpBpGroupHeader gh = SpDecodeBpGroupHeaderDev(seg_base, seg, g);
                    if (gh.mode == TQEX_BP_CONSTANT) {
                        const int64_t v = SpExtendFixedRaw(gh.const_raw, w, sgn);
                        for (uint32_t lr = emit0 + tx; lr < emit1; lr += 256u) {
                            const uint32_t oi = out_base + (lr - loc_start);
                            SpWriteUnpackedValDev(job.d_out_data, job.dst_w, oi, v);
                            if (job.d_out_valid) {
                                job.d_out_valid[oi] =
                                    SpSegRowValidDev(seg, job.d_valid_bits, lr) ? 1u : 0u;
                            }
                        }
                    } else if (gh.mode == TQEX_BP_CONSTANT_DELTA) {
                        for (uint32_t lr = emit0 + tx; lr < emit1; lr += 256u) {
                            const uint32_t gi = lr - g_row0;
                            const uint64_t raw =
                                gh.const_raw * static_cast<uint64_t>(gi) + gh.frame_raw;
                            const uint32_t oi = out_base + (lr - loc_start);
                            SpWriteUnpackedValDev(job.d_out_data, job.dst_w, oi,
                                                  SpExtendFixedRaw(raw, w, sgn));
                            if (job.d_out_valid) {
                                job.d_out_valid[oi] =
                                    SpSegRowValidDev(seg, job.d_valid_bits, lr) ? 1u : 0u;
                            }
                        }
                    } else if (gh.mode == TQEX_BP_FOR) {
                        const uint8_t *packed = seg_base + gh.payload_off;
                        const uint32_t bw = gh.bit_width;
                        const uint32_t first_tile = (emit0 - g_row0) & ~255u;
                        const uint32_t last_end = emit1 - g_row0;
                        for (uint32_t t0 = first_tile; t0 < last_end; t0 += 256u) {
                            const uint32_t t_rows =
                                (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                            const uint32_t sub0 = t0 >> 5;
                            const uint32_t nsubs = (t_rows + 31u) >> 5;
                            SpLoadBpSliceToSmem(packed, sub0, nsubs, bw, s_bp, tx);
                            __syncthreads();
                            if (tx < t_rows) {
                                const uint32_t lr = g_row0 + t0 + tx;
                                if (lr >= emit0 && lr < emit1) {
                                    const uint64_t u =
                                        SpExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                                    const uint32_t oi = out_base + (lr - loc_start);
                                    SpWriteUnpackedValDev(
                                        job.d_out_data, job.dst_w, oi,
                                        SpExtendFixedRaw(u + gh.frame_raw, w, sgn));
                                    if (job.d_out_valid) {
                                        job.d_out_valid[oi] =
                                            SpSegRowValidDev(seg, job.d_valid_bits, lr) ? 1u : 0u;
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    } else if (gh.mode == TQEX_BP_DELTA_FOR) {
                        const uint8_t *packed = seg_base + gh.payload_off;
                        const uint32_t bw = gh.bit_width;
                        const uint32_t stop_gi = emit1 - g_row0;
                        uint64_t carry = gh.delta_raw;
                        for (uint32_t t0 = 0u; t0 < stop_gi; t0 += 256u) {
                            const uint32_t t_rows =
                                (t0 + 256u < g_rows) ? 256u : (g_rows - t0);
                            const uint32_t sub0 = t0 >> 5;
                            const uint32_t nsubs = (t_rows + 31u) >> 5;
                            SpLoadBpSliceToSmem(packed, sub0, nsubs, bw, s_bp, tx);
                            __syncthreads();
                            uint64_t delta_u = 0ULL;
                            if (tx < t_rows) {
                                const uint64_t u =
                                    SpExtractBpU64FromSmem(s_bp, tx >> 5, tx & 31u, bw);
                                delta_u = u + gh.frame_raw;
                            }
                            s_scan[tx] = delta_u;
                            SpBlockInclusiveScanU64(s_scan, tx);
                            if (tx < t_rows) {
                                const uint32_t lr = g_row0 + t0 + tx;
                                if (lr >= emit0 && lr < emit1) {
                                    const uint64_t pref = carry + s_scan[tx];
                                    const uint32_t oi = out_base + (lr - loc_start);
                                    SpWriteUnpackedValDev(job.d_out_data, job.dst_w, oi,
                                                          SpExtendFixedRaw(pref, w, sgn));
                                    if (job.d_out_valid) {
                                        job.d_out_valid[oi] =
                                            SpSegRowValidDev(seg, job.d_valid_bits, lr) ? 1u : 0u;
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

inline uint64_t EncodeSignedOrderU64Host(int64_t v, int32_t desc) {
    const uint64_t u = static_cast<uint64_t>(v) ^ (1ULL << 63u);
    return desc ? ~u : u;
}

// Lightweight per-RG filter pack for selective grouped (no LIKE predicates).
struct SparseSelRgFiltDev {
    uint32_t num_preds = 0u;
    SparsePredDev preds[8]{};
    SparseStrDev ne_col{};
};

__device__ __forceinline__ bool EvalSelRgFilterDev(const SparseSelRgFiltDev &f, uint32_t lr) {
    for (uint32_t p = 0u; p < f.num_preds; ++p) {
        const SparsePredDev &pr = f.preds[p];
        if (pr.d_valid && !pr.d_valid[lr]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, static_cast<uint64_t>(lr));
        if (!EvalPredValDev(v, pr.op, pr.in_count, pr.vals)) return false;
    }
    if (f.ne_col.col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(f.ne_col, lr, sym, slen);
        if (sp.is_null || sp.len == 0u) return false;
    }
    return true;
}

// Multi-RG cached resolver: acquires Store() lookups once per full column and keeps all pinned
// shared_ptrs alive for the entire batched execution.
struct RgBatchResolver {
    uint64_t th = 0ULL;
    uint64_t rc = 0ULL;
    std::unordered_map<uint32_t, std::shared_ptr<GpuColEntry>> full_entries;
    std::unordered_map<uint32_t, std::shared_ptr<GpuFixedCol>> full_flats;
    std::unordered_map<uint64_t, std::shared_ptr<GpuSparseRgSlice>> slice_cache;
    std::unordered_map<uint64_t, SparseFixedDev> bound_fixed_cache;
    std::vector<SparseUnpackJobDev> pending_unpacks;
    std::vector<const GpuFixedCompCol *> pending_unpack_cols;
    uint32_t pending_unpack_chunks = 0u;

    RgBatchResolver(uint64_t table_hash, uint64_t row_count) : th(table_hash), rc(row_count) {}
    void ClearBoundFixedCache() {
        bound_fixed_cache.clear();
        pending_unpacks.clear();
        pending_unpack_cols.clear();
        pending_unpack_chunks = 0u;
    }

    static uint64_t SliceKey(uint32_t col_idx, uint32_t rg_idx) {
        return (static_cast<uint64_t>(col_idx) << 32u) | static_cast<uint64_t>(rg_idx);
    }

    std::shared_ptr<GpuSparseRgSlice> FindSlice(uint32_t col_idx, uint32_t rg_idx) {
        const uint64_t sk = SliceKey(col_idx, rg_idx);
        auto it = slice_cache.find(sk);
        if (it != slice_cache.end()) return it->second;
        auto sl = Store().FindSparseRg({th, rc, col_idx, rg_idx});
        slice_cache.emplace(sk, sl);
        return sl;
    }

    std::shared_ptr<GpuColEntry> FindFull(uint32_t col_idx) {
        auto it = full_entries.find(col_idx);
        if (it != full_entries.end()) return it->second;
        auto e = Store().Find({th, rc, col_idx, 0u});
        full_entries.emplace(col_idx, e);
        if (e && e->layout == COL_FIXED && e->fixed) {
            full_flats.emplace(col_idx, e->fixed);
        } else if (e && e->layout == COL_FIXED_COMP && e->fixed_comp) {
            auto lf = Store().GetLazyFlat(e);
            if (lf) full_flats.emplace(col_idx, std::move(lf));
        }
        return e;
    }

    bool ResolveRgBounds(uint32_t rg_idx, const std::vector<uint32_t> &col_ids,
                         uint64_t &rg_start_out, uint32_t &rg_count_out) {
        for (uint32_t cid : col_ids) {
            if (cid == kNoCol) continue;
            auto sl = FindSlice(cid, rg_idx);
            if (sl && sl->rg_count > 0u) {
                rg_start_out = sl->rg_start;
                rg_count_out = sl->rg_count;
                return true;
            }
        }
        return false;
    }

    // Estimates scratch bytes needed to unpack compressed fixed slices for a single (col, rg).
    size_t EstimateFixedUnpackBytes(uint32_t col_idx, uint32_t rg_idx, uint32_t rg_count) {
        auto sl = FindSlice(col_idx, rg_idx);
        if (sl && sl->layout == COL_FIXED_COMP && sl->fixed_comp && sl->rg_count == rg_count) {
            const auto &fc = *sl->fixed_comp;
            const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
            return Align256(static_cast<size_t>(rg_count) * dst_w) +
                   (fc.has_null ? Align256(static_cast<size_t>(rg_count)) : 0u);
        }
        auto fl_it = full_flats.find(col_idx);
        if (fl_it != full_flats.end() && fl_it->second) return 0u;
        auto e = FindFull(col_idx);
        if (!e) return 0u;
        if (full_flats.find(col_idx) != full_flats.end()) return 0u;
        if (e->layout == COL_FIXED_COMP && e->fixed_comp) {
            const auto &fc = *e->fixed_comp;
            const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
            return Align256(static_cast<size_t>(rg_count) * dst_w) +
                   (fc.has_null ? Align256(static_cast<size_t>(rg_count)) : 0u);
        }
        return 0u;
    }

    static void ComputeFixedCompSegBounds(const GpuFixedCompCol &fc, uint64_t tile_start,
                                          uint32_t tile_rows, uint32_t &seg_lo, uint32_t &seg_hi) {
        const uint64_t tile_end = tile_start + static_cast<uint64_t>(tile_rows);
        auto it_lo = std::upper_bound(
            fc.h_segs.begin(), fc.h_segs.end(), tile_start,
            [](uint64_t r, const FixedCompSegDesc &s) { return r < s.row_start; });
        seg_lo = (it_lo == fc.h_segs.begin())
                     ? 0u
                     : static_cast<uint32_t>((it_lo - fc.h_segs.begin()) - 1);
        auto it_hi = std::lower_bound(
            fc.h_segs.begin() + seg_lo, fc.h_segs.end(), tile_end,
            [](const FixedCompSegDesc &s, uint64_t r) { return s.row_start < r; });
        seg_hi = static_cast<uint32_t>(it_hi - fc.h_segs.begin());
        if (seg_hi <= seg_lo) seg_hi = std::min<uint32_t>(fc.num_segs, seg_lo + 1u);
    }

    // Returns [min_u0, max_u0] encoded order key range for (col_idx, rg_idx) from ZoneMap metadata.
    bool TryGetFixedRgMinMaxU0(uint32_t col_idx, uint32_t rg_idx, uint64_t rg_start,
                               uint32_t rg_count, int32_t desc, uint64_t &min_u0_out,
                               uint64_t &max_u0_out) {
        auto sl = FindSlice(col_idx, rg_idx);
        if (sl && sl->layout == COL_FIXED_COMP && sl->fixed_comp && sl->rg_count == rg_count) {
            const auto &fc = *sl->fixed_comp;
            if (!fc.has_minmax) return false;
            const int64_t best_v = desc ? fc.max_val : fc.min_val;
            const int64_t worst_v = desc ? fc.min_val : fc.max_val;
            min_u0_out = EncodeSignedOrderU64Host(best_v, desc);
            max_u0_out = EncodeSignedOrderU64Host(worst_v, desc);
            return true;
        }
        auto e = FindFull(col_idx);
        if (e && e->layout == COL_FIXED_COMP && e->fixed_comp &&
            rg_start + rg_count <= e->fixed_comp->total_rows) {
            const auto &fc = *e->fixed_comp;
            uint32_t s_lo = 0u, s_hi = 0u;
            ComputeFixedCompSegBounds(fc, rg_start, rg_count, s_lo, s_hi);
            bool any_nn = false;
            int64_t rmin = INT64_MAX;
            int64_t rmax = INT64_MIN;
            for (uint32_t s = s_lo; s < s_hi; ++s) {
                const auto &sd = fc.h_segs[s];
                if (sd.encoding == TQEX_FIXED_SEG_CONST_ALL_NULL ||
                    sd.valid_kind == TQEX_VALID_ALL_NULL) {
                    continue;
                }
                if (sd.has_minmax == 0u) return false;
                any_nn = true;
                if (sd.min_val < rmin) rmin = sd.min_val;
                if (sd.max_val > rmax) rmax = sd.max_val;
            }
            if (!any_nn) return false;
            const int64_t best_v = desc ? rmax : rmin;
            const int64_t worst_v = desc ? rmin : rmax;
            min_u0_out = EncodeSignedOrderU64Host(best_v, desc);
            max_u0_out = EncodeSignedOrderU64Host(worst_v, desc);
            return true;
        }
        return false;
    }

    void QueueUnpack(const GpuFixedCompCol &fc, uint64_t tile_start, uint32_t tile_rows,
                     uint8_t dst_w, void *d_data, uint8_t *d_valid) {
        uint32_t seg_lo = 0u, seg_hi = 0u;
        ComputeFixedCompSegBounds(fc, tile_start, tile_rows, seg_lo, seg_hi);
        const uint32_t chunks = (tile_rows + 2047u) / 2048u;
        SparseUnpackJobDev job{};
        job.d_segs = fc.d_segs;
        job.d_payload = fc.d_payload;
        job.d_valid_bits = fc.d_valid_bits;
        job.d_rle_prefix = fc.d_rle_prefix;
        job.d_out_data = d_data;
        job.d_out_valid = d_valid;
        job.tile_start = tile_start;
        job.seg_lo = seg_lo;
        job.seg_hi = seg_hi;
        job.tile_rows = tile_rows;
        job.chunk_prefix = pending_unpack_chunks;
        job.dst_w = dst_w;
        pending_unpacks.push_back(job);
        pending_unpack_cols.push_back(&fc);
        pending_unpack_chunks += chunks;
    }

    bool FlushPendingUnpacks(BumpAlloc &ba, hipStream_t stream) {
        if (pending_unpacks.empty()) return true;
        const size_t nj = pending_unpacks.size();
        if (nj == 1u) {
            const auto &j = pending_unpacks[0];
            const bool ok = UnpackFixedCompTile(*pending_unpack_cols[0], j.tile_start, j.tile_rows,
                                                j.dst_w, j.d_out_data, j.d_out_valid, stream) == 0;
            pending_unpacks.clear();
            pending_unpack_cols.clear();
            pending_unpack_chunks = 0u;
            return ok;
        }
        SparseUnpackJobDev *d_jobs = ba.Alloc<SparseUnpackJobDev>(nj);
        if (!d_jobs) {
            for (size_t i = 0u; i < nj; ++i) {
                const auto &j = pending_unpacks[i];
                if (UnpackFixedCompTile(*pending_unpack_cols[i], j.tile_start, j.tile_rows,
                                        j.dst_w, j.d_out_data, j.d_out_valid, stream) != 0) {
                    pending_unpacks.clear();
                    pending_unpack_cols.clear();
                    pending_unpack_chunks = 0u;
                    return false;
                }
            }
            pending_unpacks.clear();
            pending_unpack_cols.clear();
            pending_unpack_chunks = 0u;
            return true;
        }
        if (hipMemcpyAsync(d_jobs, pending_unpacks.data(), nj * sizeof(SparseUnpackJobDev),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            pending_unpacks.clear();
            pending_unpack_cols.clear();
            pending_unpack_chunks = 0u;
            return false;
        }
        const uint32_t grid =
            std::min<uint32_t>(pending_unpack_chunks,
                               std::max<uint32_t>(512u, GetGpuCuCountSparse() * 8u));
        BatchUnpackSparseFixedKernel<<<grid, 256, 0, stream>>>(
            d_jobs, static_cast<uint32_t>(nj), pending_unpack_chunks);
        const bool ok = (hipGetLastError() == hipSuccess);
        pending_unpacks.clear();
        pending_unpack_cols.clear();
        pending_unpack_chunks = 0u;
        return ok;
    }

    bool BindFixed(uint32_t col_idx, uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                   BumpAlloc &ba, hipStream_t stream, SparseFixedDev &out) {
        (void)stream;
        const uint64_t bk = SliceKey(col_idx, rg_idx);
        auto bit = bound_fixed_cache.find(bk);
        if (bit != bound_fixed_cache.end()) {
            out = bit->second;
            return true;
        }
        auto sl = FindSlice(col_idx, rg_idx);
        if (sl && sl->layout == COL_FIXED_COMP && sl->fixed_comp && sl->rg_count == rg_count) {
            const auto &fc = *sl->fixed_comp;
            const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
            void *d_data = ba.Alloc<uint8_t>(static_cast<size_t>(rg_count) * dst_w);
            uint8_t *d_valid = fc.has_null ? ba.Alloc<uint8_t>(rg_count) : nullptr;
            if (!d_data || (fc.has_null && !d_valid)) return false;
            QueueUnpack(fc, 0ULL, rg_count, dst_w, d_data, d_valid);
            out = {d_data, d_valid, dst_w, {}};
            bound_fixed_cache.emplace(bk, out);
            return true;
        }
        auto e = FindFull(col_idx);
        if (!e) return false;
        auto fl_it = full_flats.find(col_idx);
        if (fl_it != full_flats.end() && fl_it->second &&
            rg_start + rg_count <= fl_it->second->rows) {
            const auto &fc = *fl_it->second;
            out.d_data = static_cast<const uint8_t *>(fc.d_data) +
                         static_cast<size_t>(rg_start) * fc.width;
            out.d_valid = fc.has_null ? (fc.d_valid + rg_start) : nullptr;
            out.width = fc.width;
            bound_fixed_cache.emplace(bk, out);
            return true;
        }
        if (e->layout == COL_FIXED_COMP && e->fixed_comp &&
            rg_start + rg_count <= e->fixed_comp->total_rows) {
            const auto &fc = *e->fixed_comp;
            const uint8_t dst_w = FixedCompAutoNarrowWidth(fc);
            void *d_data = ba.Alloc<uint8_t>(static_cast<size_t>(rg_count) * dst_w);
            uint8_t *d_valid = fc.has_null ? ba.Alloc<uint8_t>(rg_count) : nullptr;
            if (!d_data || (fc.has_null && !d_valid)) return false;
            QueueUnpack(fc, rg_start, rg_count, dst_w, d_data, d_valid);
            out = {d_data, d_valid, dst_w, {}};
            bound_fixed_cache.emplace(bk, out);
            return true;
        }
        return false;
    }

    bool BindStr(uint32_t col_idx, uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                 SparseStrDev &out) {
        auto sl = FindSlice(col_idx, rg_idx);
        if (sl && sl->layout == COL_VARCHAR_NATIVE_COMP && sl->vnative &&
            sl->rg_count == rg_count) {
            out.col = MakeFlexStrColFromVNative(sl->vnative.get());
            out.row_base = 0ULL;
            out.seg_lo = 0u;
            out.seg_hi = sl->vnative->num_segs;
            return true;
        }
        auto e = FindFull(col_idx);
        if (!e) return false;
        FlexStrColDev fd = MakeFlexStrColDev(e.get());
        if (fd.kind == 0) return false;
        out.col = fd;
        out.row_base = rg_start;
        out.seg_lo = 0u;
        out.seg_hi = 0u;
        if (fd.kind == 1 && e->vnative && !e->vnative->h_segs.empty()) {
            const auto &hs = e->vnative->h_segs;
            const uint64_t rg_end = rg_start + static_cast<uint64_t>(rg_count);
            auto it_lo = std::upper_bound(
                hs.begin(), hs.end(), rg_start,
                [](uint64_t r, const VarcharNativeSegDesc &s) { return r < s.row_start; });
            const uint32_t slo =
                (it_lo == hs.begin()) ? 0u : static_cast<uint32_t>((it_lo - hs.begin()) - 1);
            auto it_hi = std::lower_bound(
                hs.begin() + slo, hs.end(), rg_end,
                [](const VarcharNativeSegDesc &s, uint64_t r) { return s.row_start < r; });
            uint32_t shi = static_cast<uint32_t>(it_hi - hs.begin());
            if (shi <= slo) shi = std::min<uint32_t>(e->vnative->num_segs, slo + 1u);
            out.seg_lo = slo;
            out.seg_hi = shi;
        }
        return true;
    }
};

// ============================================================================
// 2. Batched Multi-RG String Gather (Zero hipMalloc, 1-Sync Fast Pack Path)
// ============================================================================
__launch_bounds__(256)
__global__ void BatchSparseStrPackSmallKernel(
    const SparseStrDev *__restrict__ rg_strs,
    const uint32_t *__restrict__ req_rgs,
    const uint32_t *__restrict__ req_lrs,
    uint32_t n,
    uint32_t max_payload_bytes,
    uint32_t *__restrict__ out_offs,
    uint32_t *__restrict__ out_lens,
    uint8_t *__restrict__ out_nulls,
    uint8_t *__restrict__ out_payload,
    uint32_t *__restrict__ out_total_bytes) {
    __shared__ uint32_t s_len[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint8_t s_null[256];

    const uint32_t tx = threadIdx.x;
    VarcharNativeRowSpan sp{};
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;

    if (tx < n) {
        sp = ReadSparseStrDev(rg_strs[req_rgs[tx]], req_lrs[tx], sym, slen);
        s_null[tx] = sp.is_null;
        s_len[tx] = VNativeRowDecodedLenDev(sp, slen);
    }
    __syncthreads();

    if (tx == 0u) {
        uint32_t pos = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t l = s_null[i] ? 0u : s_len[i];
            if (!s_null[i] && (pos > max_payload_bytes || l > max_payload_bytes - pos)) {
                l = 0xFFFFFFFFu;
            }
            s_off[i] = pos;
            out_offs[i] = pos;
            out_lens[i] = l;
            out_nulls[i] = s_null[i];
            if (l != 0xFFFFFFFFu) pos += l;
        }
        *out_total_bytes = pos;
    }
    __syncthreads();

    if (tx < n) {
        const uint32_t l = out_lens[tx];
        if (!s_null[tx] && l > 0u && l != 0xFFFFFFFFu) {
            (void)VNativeRowCopyBytesDev(sp, sym, slen, out_payload, s_off[tx]);
        }
    }
}

__launch_bounds__(256)
__global__ void BatchSparseStrMeasureKernel(
    const SparseStrDev *__restrict__ rg_strs,
    const uint32_t *__restrict__ req_rgs,
    const uint32_t *__restrict__ req_lrs,
    uint32_t n,
    uint32_t *__restrict__ out_lens,
    uint8_t *__restrict__ out_nulls) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadSparseStrDev(rg_strs[req_rgs[i]], req_lrs[i], sym, slen);
    out_nulls[i] = sp.is_null;
    out_lens[i] = VNativeRowDecodedLenDev(sp, slen);
}

__launch_bounds__(256)
__global__ void BatchSparseStrCopyKernel(
    const SparseStrDev *__restrict__ rg_strs,
    const uint32_t *__restrict__ req_rgs,
    const uint32_t *__restrict__ req_lrs,
    const uint32_t *__restrict__ offs,
    uint32_t n,
    uint8_t *__restrict__ out_bytes) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadSparseStrDev(rg_strs[req_rgs[i]], req_lrs[i], sym, slen);
    if (!sp.is_null && sp.len > 0u) {
        (void)VNativeRowCopyBytesDev(sp, sym, slen, out_bytes, offs[i]);
    }
}

// Fetches `n` strings across multiple RGs in a single GPU pass using the tail of Scratch arena
// (never touches caller prefix buffers in `sc.d_base()`, zero hipMalloc for normal sizes).
static bool FetchBatchSparseStrings(const SparseStrDev *d_rg_strs,
                                    const uint32_t *req_rgs, const uint32_t *req_lrs, uint32_t n,
                                    tqex_arena_pool::ExecSlotLease &sc,
                                    std::vector<std::string> &out_strs,
                                    std::vector<uint8_t> &out_nulls) {
    out_strs.assign(n, std::string());
    out_nulls.assign(n, 0u);
    if (n == 0u) return true;

    hipStream_t stream = sc.stream();

    // Ultra-fast 1-kernel + 1-sync path for n <= 256 (99% of Top-N & LIMIT queries!)
    if (n <= 256u) {
        const size_t hdr_bytes =
            Align256(static_cast<size_t>(n) * 4u * sizeof(uint32_t) + static_cast<size_t>(n) + 64u);
        const size_t max_pay = (sc.h_meta_cap() > hdr_bytes + 65536u)
                                   ? std::min<size_t>(sc.h_meta_cap() - hdr_bytes, 4ULL << 20)
                                   : 0u;
        const size_t pack_total = Align256(hdr_bytes + max_pay);
        if (max_pay >= 65536u && sc.d_cap() >= pack_total + 4096u) {
            uint8_t *d_pack = sc.d_base() + (sc.d_cap() - pack_total);
            uint32_t *d_rrg = reinterpret_cast<uint32_t *>(d_pack);
            uint32_t *d_rlr = d_rrg + n;
            uint32_t *d_ooff = d_rlr + n;
            uint32_t *d_olen = d_ooff + n;
            uint32_t *d_tot = d_olen + n;
            uint8_t *d_onull = reinterpret_cast<uint8_t *>(d_tot + 1);
            uint8_t *d_pay = d_pack + hdr_bytes;

            std::memcpy(sc.h_meta(), req_rgs, static_cast<size_t>(n) * sizeof(uint32_t));
            std::memcpy(sc.h_meta() + static_cast<size_t>(n) * sizeof(uint32_t), req_lrs,
                        static_cast<size_t>(n) * sizeof(uint32_t));
            if (hipMemcpyAsync(d_rrg, sc.h_meta(), static_cast<size_t>(n) * 2u * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            BatchSparseStrPackSmallKernel<<<1, 256, 0, stream>>>(
                d_rg_strs, d_rrg, d_rlr, n, static_cast<uint32_t>(max_pay), d_ooff, d_olen, d_onull,
                d_pay, d_tot);
            const size_t fast_bytes =
                std::min<size_t>(hdr_bytes + max_pay, hdr_bytes + (256ULL << 10));
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(sc.h_meta(), d_pack, fast_bytes, hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            const auto *h_ooff = reinterpret_cast<const uint32_t *>(sc.h_meta()) + 2u * n;
            const auto *h_olen = h_ooff + n;
            const uint32_t total_pay = *(h_olen + n);
            const uint8_t *h_onull = reinterpret_cast<const uint8_t *>(h_olen + n + 1);

            bool any_overflow = false;
            for (uint32_t i = 0u; i < n; ++i) {
                out_nulls[i] = h_onull[i];
                if (!h_onull[i] && h_olen[i] == 0xFFFFFFFFu) any_overflow = true;
            }
            if (!any_overflow) {
                if (hdr_bytes + total_pay > fast_bytes) {
                    if (hipMemcpyAsync(sc.h_meta() + hdr_bytes, d_pay, total_pay,
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return false;
                    }
                }
                const uint8_t *h_pay = sc.h_meta() + hdr_bytes;
                for (uint32_t i = 0u; i < n; ++i) {
                    if (!out_nulls[i] && h_olen[i] > 0u) {
                        out_strs[i].assign(reinterpret_cast<const char *>(h_pay + h_ooff[i]),
                                           h_olen[i]);
                    }
                }
                return true;
            }
        }
    }

    // General multi-block path (handles arbitrary n and arbitrary payload size up to 1 GiB).
    const size_t meta_sz =
        Align256(static_cast<size_t>(n) * sizeof(uint32_t)) * 4u + Align256(static_cast<size_t>(n));
    void *d_meta_tmp = nullptr;
    void *d_pay_tmp = nullptr;
    struct LocalBufGuard {
        void **p;
        ~LocalBufGuard() {
            if (*p) (void)hipFree(*p);
        }
    } g_meta{&d_meta_tmp}, g_pay{&d_pay_tmp};

    if (hipMalloc(&d_meta_tmp, meta_sz) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    BumpAlloc ba(static_cast<uint8_t *>(d_meta_tmp), meta_sz);
    uint32_t *d_rrg = ba.Alloc<uint32_t>(n);
    uint32_t *d_rlr = ba.Alloc<uint32_t>(n);
    uint32_t *d_lens = ba.Alloc<uint32_t>(n);
    uint32_t *d_offs = ba.Alloc<uint32_t>(n);
    uint8_t *d_nulls = ba.Alloc<uint8_t>(n);
    if (!d_rrg || !d_rlr || !d_lens || !d_offs || !d_nulls) return false;

    if (hipMemcpyAsync(d_rrg, req_rgs, static_cast<size_t>(n) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_rlr, req_lrs, static_cast<size_t>(n) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return false;
    }
    const unsigned blks = (n + 255u) / 256u;
    BatchSparseStrMeasureKernel<<<blks, 256, 0, stream>>>(d_rg_strs, d_rrg, d_rlr, n, d_lens,
                                                          d_nulls);
    std::vector<uint32_t> h_lens(n, 0u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_lens.data(), d_lens, static_cast<size_t>(n) * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(out_nulls.data(), d_nulls, static_cast<size_t>(n), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    std::vector<uint32_t> h_offs(n, 0u);
    uint64_t tot = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        h_offs[i] = static_cast<uint32_t>(tot);
        if (!out_nulls[i]) tot += static_cast<uint64_t>(h_lens[i]);
    }
    if (tot > (1ULL << 30)) return false;
    if (tot == 0ULL) return true;

    if (hipMalloc(&d_pay_tmp, static_cast<size_t>(tot)) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (hipMemcpyAsync(d_offs, h_offs.data(), static_cast<size_t>(n) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return false;
    }
    BatchSparseStrCopyKernel<<<blks, 256, 0, stream>>>(d_rg_strs, d_rrg, d_rlr, d_offs, n,
                                                       static_cast<uint8_t *>(d_pay_tmp));
    std::vector<uint8_t> h_flat(static_cast<size_t>(tot));
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_flat.data(), d_pay_tmp, static_cast<size_t>(tot), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        if (!out_nulls[i] && h_lens[i] > 0u) {
            out_strs[i].assign(reinterpret_cast<const char *>(h_flat.data() + h_offs[i]),
                               h_lens[i]);
        }
    }
    return true;
}

// ============================================================================
// 3. Batched Multi-RG Selective Grouped Kernels
// ============================================================================
struct SparseGroupSlot {
    uint64_t packed; // 0 = empty; else (h32 << 32) | (surv_id + 1)
    uint64_t count;
};

struct SparseCasePred {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    int64_t val = 0LL;
    int32_t op = RP_EQ;
    uint8_t width = 8u;
    uint8_t _pad[3]{};
};
static_assert(sizeof(SparseCasePred) == 32u);

struct SparseSelKeyPack {
    uint32_t num_int_keys = 0u;
    SparseFixedDev int_cols[3]{};
    int32_t int_tr[3]{};
    uint32_t num_str_keys = 0u;
    SparseStrDev str_cols[2]{};
    uint32_t num_case_preds = 0u;
    uint32_t case_else_len = 0u;
    SparseCasePred case_preds[4]{};
    const uint8_t *d_case_else = nullptr;
    uint64_t case_else_hash = 0xBF58476D1CE4E5B9ULL;
    uint64_t case_else_pfx = 0ULL;
};
static_assert(sizeof(SparseSelKeyPack) <= 1024u);

static inline uint64_t ComputeCaseElseHash64Host(const uint8_t *bytes, uint32_t len) {
    if (len == 0u) return 0xBF58476D1CE4E5B9ULL;
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = 0u;
    while (pos + 8u <= len) {
        const uint64_t w = static_cast<uint64_t>(bytes[pos]) |
                           (static_cast<uint64_t>(bytes[pos + 1]) << 8) |
                           (static_cast<uint64_t>(bytes[pos + 2]) << 16) |
                           (static_cast<uint64_t>(bytes[pos + 3]) << 24) |
                           (static_cast<uint64_t>(bytes[pos + 4]) << 32) |
                           (static_cast<uint64_t>(bytes[pos + 5]) << 40) |
                           (static_cast<uint64_t>(bytes[pos + 6]) << 48) |
                           (static_cast<uint64_t>(bytes[pos + 7]) << 56);
        h ^= w;
        h *= 0x9E3779B185EBCA87ULL;
        h ^= h >> 31;
        pos += 8u;
    }
    uint64_t tail = 0ULL;
    for (uint32_t shift = 0u; pos < len; ++pos, shift += 8u) {
        tail |= static_cast<uint64_t>(bytes[pos]) << shift;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}

static inline uint64_t ComputeCaseElsePfxHost(const uint8_t *bytes, uint32_t len) {
    if (len == 0u) return 0ULL;
    uint64_t key = 0ULL;
    for (uint32_t j = 0u; j < 7u; ++j) {
        const uint64_t code = (j < len) ? (static_cast<uint64_t>(bytes[j]) + 1ULL) : 0ULL;
        key = (key << 9u) | code;
    }
    return key;
}

__device__ __forceinline__ bool EvalSparseCasePredValDev(int64_t v, int32_t op, int64_t rhs) {
    switch (op) {
    case RP_EQ: return v == rhs;
    case RP_NE: return v != rhs;
    case RP_LT: return v < rhs;
    case RP_LE: return v <= rhs;
    case RP_GT: return v > rhs;
    case RP_GE: return v >= rhs;
    default: return false;
    }
}

struct BatchedSelCand {
    int64_t ik[3];
    uint64_t count;
    uint64_t s0_pfx;
    uint32_t owner_rg;
    uint32_t owner_lr;
    uint8_t ivmask;
    uint8_t cact;
    uint8_t s0_null;
    uint8_t _pad;
};

__device__ __forceinline__ bool EvalSparseCaseStr0(const SparseSelKeyPack &kp, uint32_t lr) {
    if (kp.num_case_preds == 0u) return true;
    for (uint32_t p = 0u; p < kp.num_case_preds; ++p) {
        const SparseCasePred &pr = kp.case_preds[p];
        if (pr.d_valid && !pr.d_valid[lr]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, static_cast<uint64_t>(lr));
        if (!EvalSparseCasePredValDev(v, pr.op, pr.val)) return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t HashSparseSelRow(const SparseSelKeyPack &kp, uint32_t lr,
                                                     int64_t ik_out[3], uint8_t &ivm_out,
                                                     uint8_t &cact_out) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    uint8_t ivm = 0u;
    for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
        const SparseFixedDev &c = kp.int_cols[k];
        if (!c.d_valid || c.d_valid[lr] != 0u) {
            const int64_t raw = ReadFixedValDev(c.d_data, c.width, lr);
            const int64_t tv = TransformIntDev(raw, kp.int_tr[k]);
            ik_out[k] = tv;
            ivm |= static_cast<uint8_t>(1u << k);
            h ^= static_cast<uint64_t>(tv) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 30u;
        } else {
            ik_out[k] = 0LL;
        }
    }
    for (uint32_t k = kp.num_int_keys; k < 3u; ++k) ik_out[k] = 0LL;
    ivm_out = ivm;
    h ^= static_cast<uint64_t>(ivm) * 0xD6E8FEB86659FD93ULL;

    const bool cact = EvalSparseCaseStr0(kp, lr);
    cact_out = cact ? 1u : 0u;
    for (uint32_t k = 0u; k < kp.num_str_keys; ++k) {
        if (k == 0u && !cact) {
            h ^= kp.case_else_hash;
        } else {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadSparseStrDev(kp.str_cols[k], lr, sym, slen);
            h ^= VNativeRowHash64Dev(sp, sym, slen);
        }
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31u;
    }
    return h ? h : 1ULL;
}

__device__ __forceinline__ bool BatchedSelRowsEq(const SparseSelKeyPack &kpa, uint32_t la,
                                                 const SparseSelKeyPack &kpb, uint32_t lb,
                                                 const int64_t ik_b[3], uint8_t ivm_b,
                                                 uint8_t cact_b) {
    for (uint32_t k = 0u; k < kpa.num_int_keys; ++k) {
        const SparseFixedDev &c = kpa.int_cols[k];
        const uint8_t va = (!c.d_valid || c.d_valid[la] != 0u) ? 1u : 0u;
        if (va != ((ivm_b >> k) & 1u)) return false;
        if (va) {
            const int64_t raw = ReadFixedValDev(c.d_data, c.width, la);
            if (TransformIntDev(raw, kpa.int_tr[k]) != ik_b[k]) return false;
        }
    }
    const uint8_t cact_a = EvalSparseCaseStr0(kpa, la) ? 1u : 0u;
    for (uint32_t k = 0u; k < kpa.num_str_keys; ++k) {
        if (k == 0u && !cact_a && !cact_b) continue;
        VarcharNativeRowSpan spa{};
        const uint64_t *syma = nullptr;
        const uint8_t *slena = nullptr;
        if (k == 0u && !cact_a) {
            spa.ptr = kpa.d_case_else;
            spa.len = kpa.case_else_len;
            spa.is_null = 0u;
            spa.is_fsst = 0u;
        } else {
            spa = ReadSparseStrDev(kpa.str_cols[k], la, syma, slena);
        }
        VarcharNativeRowSpan spb{};
        const uint64_t *symb = nullptr;
        const uint8_t *slenb = nullptr;
        if (k == 0u && !cact_b) {
            spb.ptr = kpb.d_case_else;
            spb.len = kpb.case_else_len;
            spb.is_null = 0u;
            spb.is_fsst = 0u;
        } else {
            spb = ReadSparseStrDev(kpb.str_cols[k], lb, symb, slenb);
        }
        if (!VNativeSpansEqualDev(spa, syma, slena, spb, symb, slenb)) return false;
    }
    return true;
}

__launch_bounds__(256)
__global__ void BatchedSelFilterCompactKernel(
    const SparseSelRgFiltDev *__restrict__ rg_filts,
    const uint64_t *__restrict__ rg_prefix,
    uint32_t num_rgs,
    uint64_t total_rows,
    uint32_t max_out,
    uint32_t *__restrict__ out_rg,
    uint32_t *__restrict__ out_lr,
    uint32_t *__restrict__ out_cnt,
    uint32_t *__restrict__ out_overflow) {
    __shared__ uint32_t s_base;
    const uint32_t tx = threadIdx.x;

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;
    const uint64_t aligned_end = blk_start + (((blk_end - blk_start) + 255ULL) & ~255ULL);

    uint32_t cur_r = FindRgByRowDev(rg_prefix, num_rgs, blk_start);
    uint64_t cur_r_start = rg_prefix[cur_r];
    uint64_t cur_r_end = rg_prefix[cur_r + 1u];

    for (uint64_t base = blk_start; base < aligned_end; base += 256ULL) {
        while (base >= cur_r_end && cur_r + 1u < num_rgs) {
            ++cur_r;
            cur_r_start = cur_r_end;
            cur_r_end = rg_prefix[cur_r + 1u];
        }
        const uint64_t g_row = base + static_cast<uint64_t>(tx);
        bool keep = false;
        uint32_t my_r = cur_r;
        uint32_t my_lr = 0u;
        if (g_row < blk_end) {
            uint64_t rs = cur_r_start;
            uint64_t re = cur_r_end;
            while (g_row >= re && my_r + 1u < num_rgs) {
                ++my_r;
                rs = re;
                re = rg_prefix[my_r + 1u];
            }
            my_lr = static_cast<uint32_t>(g_row - rs);
            keep = EvalSelRgFilterDev(rg_filts[my_r], my_lr);
        }
        unsigned tile_tot = 0u;
        const unsigned rank = SparseBlockExclusiveScanBool256(keep, &tile_tot);
        if (tile_tot > 0u) {
            if (tx == 0u) s_base = atomicAdd(out_cnt, tile_tot);
            __syncthreads();
            if (keep) {
                const uint32_t dst = s_base + rank;
                if (dst < max_out) {
                    out_rg[dst] = my_r;
                    out_lr[dst] = my_lr;
                } else {
                    atomicExch(out_overflow, 1u);
                }
            }
        }
        __syncthreads();
    }
}

__launch_bounds__(256)
__global__ void BatchedSelGroupInsertKernel(
    const SparseSelKeyPack *__restrict__ rg_keys,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    uint32_t surv_cnt,
    SparseGroupSlot *__restrict__ table,
    uint32_t mask,
    uint32_t *__restrict__ retry) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;

    uint32_t acc_slot = UINT32_MAX;
    uint64_t acc_cnt = 0ULL;

    for (uint32_t i = tid; i < surv_cnt; i += stride) {
        const uint32_t rg = surv_rg[i];
        const uint32_t lr = surv_lr[i];
        const SparseSelKeyPack &kp = rg_keys[rg];
        int64_t ik[3];
        uint8_t ivm = 0u, cact = 1u;
        const uint64_t h = HashSparseSelRow(kp, lr, ik, ivm, cact);
        const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
        const uint64_t pk = (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(i + 1u);
        const uint32_t base = h32 & mask;
        uint32_t found = UINT32_MAX;
        for (uint32_t p = 0u; p < kSparseMaxProbe; ++p) {
            const uint32_t s = (base + p) & mask;
            uint64_t cur = SparseAtomicLoadRelaxed(&table[s].packed);
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed), 0ULL,
                                                static_cast<U64>(pk));
                if (prev == 0ULL) {
                    found = s;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == h32) {
                const uint32_t osid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                const uint32_t org = surv_rg[osid];
                const uint32_t olr = surv_lr[osid];
                if (BatchedSelRowsEq(rg_keys[org], olr, kp, lr, ik, ivm, cact)) {
                    found = s;
                    break;
                }
            }
        }
        if (found == UINT32_MAX) {
            atomicExch(retry, 1u);
        } else if (found == acc_slot) {
            ++acc_cnt;
        } else {
            if (acc_slot != UINT32_MAX) {
                atomicAdd(reinterpret_cast<U64 *>(&table[acc_slot].count),
                          static_cast<U64>(acc_cnt));
            }
            acc_slot = found;
            acc_cnt = 1ULL;
        }
    }
    if (acc_slot != UINT32_MAX) {
        atomicAdd(reinterpret_cast<U64 *>(&table[acc_slot].count), static_cast<U64>(acc_cnt));
    }
}

__launch_bounds__(256)
__global__ void BatchedSlotHistKernel(const SparseGroupSlot *__restrict__ table, uint32_t cap,
                                      uint32_t *__restrict__ hist, uint32_t *__restrict__ out_ng) {
    __shared__ uint32_t sh[64];
    __shared__ uint32_t s_ng;
    const uint32_t tx = threadIdx.x;
    if (tx < 64u) sh[tx] = 0u;
    if (tx == 0u) s_ng = 0u;
    __syncthreads();

    uint32_t lng = 0u;
    for (uint32_t i = blockIdx.x * 256u + tx; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c > 0ULL && table[i].packed != 0ULL) {
            const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + bin, 1u);
            ++lng;
        }
    }
    if (lng > 0u) atomicAdd(&s_ng, lng);
    __syncthreads();

    if (tx < 64u && sh[tx] > 0u) atomicAdd(hist + tx, sh[tx]);
    if (tx == 0u && s_ng > 0u) atomicAdd(out_ng, s_ng);
}

__launch_bounds__(256)
__global__ void BatchedSlotCountGeKernel(const SparseGroupSlot *__restrict__ table, uint32_t cap,
                                         uint64_t min_cnt, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t s_tot;
    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_tot = 0u;
    __syncthreads();
    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * 256u + tx; i < cap; i += gridDim.x * 256u) {
        if (table[i].count >= min_cnt && table[i].packed != 0ULL) ++acc;
    }
    if (acc > 0u) atomicAdd(&s_tot, acc);
    __syncthreads();
    if (tx == 0u && s_tot > 0u) atomicAdd(out_cnt, s_tot);
}

__launch_bounds__(256)
__global__ void BatchedSelCollectKernel(
    const SparseGroupSlot *__restrict__ table, uint32_t cap,
    const SparseSelKeyPack *__restrict__ rg_keys,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    uint64_t min_cnt, uint64_t max_cnt_incl,
    BatchedSelCand *__restrict__ out, uint32_t max_out,
    uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        const uint64_t pk = table[i].packed;
        if (pk == 0ULL || c < min_cnt || c > max_cnt_incl) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos >= max_out) continue;

        const uint32_t sid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
        const uint32_t rg = surv_rg[sid];
        const uint32_t lr = surv_lr[sid];
        const SparseSelKeyPack &kp = rg_keys[rg];

        BatchedSelCand g{};
        g.count = c;
        g.owner_rg = rg;
        g.owner_lr = lr;
        uint8_t ivm = 0u;
        for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
            const SparseFixedDev &fc = kp.int_cols[k];
            if (!fc.d_valid || fc.d_valid[lr] != 0u) {
                g.ik[k] = TransformIntDev(ReadFixedValDev(fc.d_data, fc.width, lr), kp.int_tr[k]);
                ivm |= static_cast<uint8_t>(1u << k);
            }
        }
        g.ivmask = ivm;
        const uint8_t cact = EvalSparseCaseStr0(kp, lr) ? 1u : 0u;
        g.cact = cact;
        if (kp.num_str_keys >= 1u) {
            if (cact == 0u) {
                g.s0_null = 0u;
                g.s0_pfx = kp.case_else_pfx;
            } else {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp = ReadSparseStrDev(kp.str_cols[0], lr, sym, slen);
                g.s0_null = sp.is_null;
                g.s0_pfx = sp.is_null ? UINT64_MAX : VNativePackLex7x9Dev(sp, sym, slen, 0u);
            }
        }
        out[pos] = g;
    }
}

// ============================================================================
// 4. Batched Multi-RG Contains Grouped Kernels
// ============================================================================
struct SparseContainsRgDev {
    SparseStrDev key_col{};
    SparseStrDev like1_col{};
    SparseStrDev like2_col{};
    SparseStrDev min0_col{};
    SparseStrDev min1_col{};
    SparseFixedDev dist_col{};
};

struct BatchedContainsCand {
    uint64_t count;
    uint64_t k_pfx;
    uint32_t slot;
    uint32_t owner_rg;
    uint32_t owner_lr;
    uint8_t k_null;
    uint8_t _pad[3];
};

__launch_bounds__(256)
__global__ void BatchedContainsFilterCompactKernel(
    const SparseContainsRgDev *__restrict__ rgs,
    const uint64_t *__restrict__ rg_prefix,
    uint32_t num_rgs,
    uint64_t total_rows,
    int32_t filter_key_nonempty,
    const uint64_t *__restrict__ like1_mask, int32_t like1_len, int32_t like1_neg,
    int32_t has_like2,
    const uint64_t *__restrict__ like2_mask, int32_t like2_len, int32_t like2_neg,
    uint32_t max_out,
    uint32_t *__restrict__ out_rg,
    uint32_t *__restrict__ out_lr,
    uint32_t *__restrict__ out_cnt,
    uint32_t *__restrict__ out_overflow) {
    __shared__ uint64_t sm1[256];
    __shared__ uint64_t sm2[256];
    __shared__ uint32_t s_base;

    const uint32_t tx = threadIdx.x;
    if (like1_mask) sm1[tx] = like1_mask[tx];
    if (has_like2 && like2_mask) sm2[tx] = like2_mask[tx];
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;
    const uint64_t aligned_end = blk_start + (((blk_end - blk_start) + 255ULL) & ~255ULL);

    uint32_t cur_r = FindRgByRowDev(rg_prefix, num_rgs, blk_start);
    uint64_t cur_r_start = rg_prefix[cur_r];
    uint64_t cur_r_end = rg_prefix[cur_r + 1u];

    for (uint64_t base = blk_start; base < aligned_end; base += 256ULL) {
        while (base >= cur_r_end && cur_r + 1u < num_rgs) {
            ++cur_r;
            cur_r_start = cur_r_end;
            cur_r_end = rg_prefix[cur_r + 1u];
        }
        const uint64_t g_row = base + static_cast<uint64_t>(tx);
        bool keep = false;
        uint32_t my_r = cur_r;
        uint32_t my_lr = 0u;
        if (g_row < blk_end) {
            uint64_t rs = cur_r_start;
            uint64_t re = cur_r_end;
            while (g_row >= re && my_r + 1u < num_rgs) {
                ++my_r;
                rs = re;
                re = rg_prefix[my_r + 1u];
            }
            my_lr = static_cast<uint32_t>(g_row - rs);
            const SparseContainsRgDev &rgd = rgs[my_r];
            bool ok = true;
            if (filter_key_nonempty) {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp = ReadSparseStrDev(rgd.key_col, my_lr, sym, slen);
                if (sp.is_null || sp.len == 0u) ok = false;
            }
            if (ok) {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp = ReadSparseStrDev(rgd.like1_col, my_lr, sym, slen);
                if (!VNativeSpanContainsDev(sp, sym, slen, sm1, like1_len, like1_neg)) ok = false;
            }
            if (ok && has_like2) {
                const uint64_t *sym = nullptr;
                const uint8_t *slen = nullptr;
                const VarcharNativeRowSpan sp = ReadSparseStrDev(rgd.like2_col, my_lr, sym, slen);
                if (!VNativeSpanContainsDev(sp, sym, slen, sm2, like2_len, like2_neg)) ok = false;
            }
            keep = ok;
        }
        unsigned tile_tot = 0u;
        const unsigned rank = SparseBlockExclusiveScanBool256(keep, &tile_tot);
        if (tile_tot > 0u) {
            if (tx == 0u) s_base = atomicAdd(out_cnt, tile_tot);
            __syncthreads();
            if (keep) {
                const uint32_t dst = s_base + rank;
                if (dst < max_out) {
                    out_rg[dst] = my_r;
                    out_lr[dst] = my_lr;
                } else {
                    atomicExch(out_overflow, 1u);
                }
            }
        }
        __syncthreads();
    }
}

__launch_bounds__(256)
__global__ void BatchedContainsGroupKernel(
    const SparseContainsRgDev *__restrict__ rgs,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    uint32_t surv_cnt,
    SparseGroupSlot *__restrict__ table,
    uint32_t mask,
    uint32_t *__restrict__ surv_slot,
    uint32_t *__restrict__ retry) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;

    uint32_t acc_slot = UINT32_MAX;
    uint64_t acc_cnt = 0ULL;

    for (uint32_t i = tid; i < surv_cnt; i += stride) {
        const uint32_t rg = surv_rg[i];
        const uint32_t lr = surv_lr[i];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(rgs[rg].key_col, lr, sym, slen);
        const uint64_t h = VNativeRowHash64Dev(sp, sym, slen);
        const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
        const uint64_t pk = (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(i + 1u);
        const uint32_t base = h32 & mask;
        uint32_t found = UINT32_MAX;
        for (uint32_t p = 0u; p < kSparseMaxProbe; ++p) {
            const uint32_t s = (base + p) & mask;
            uint64_t cur = SparseAtomicLoadRelaxed(&table[s].packed);
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed), 0ULL,
                                                static_cast<U64>(pk));
                if (prev == 0ULL) {
                    found = s;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == h32) {
                const uint32_t osid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                const uint32_t org = surv_rg[osid];
                const uint32_t olr = surv_lr[osid];
                const uint64_t *osym = nullptr;
                const uint8_t *oslen = nullptr;
                const VarcharNativeRowSpan osp =
                    ReadSparseStrDev(rgs[org].key_col, olr, osym, oslen);
                if (VNativeSpansEqualDev(osp, osym, oslen, sp, sym, slen)) {
                    found = s;
                    break;
                }
            }
        }
        if (found == UINT32_MAX) {
            atomicExch(retry, 1u);
        } else {
            surv_slot[i] = found;
            if (found == acc_slot) {
                ++acc_cnt;
            } else {
                if (acc_slot != UINT32_MAX) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[acc_slot].count),
                              static_cast<U64>(acc_cnt));
                }
                acc_slot = found;
                acc_cnt = 1ULL;
            }
        }
    }
    if (acc_slot != UINT32_MAX) {
        atomicAdd(reinterpret_cast<U64 *>(&table[acc_slot].count), static_cast<U64>(acc_cnt));
    }
}

__launch_bounds__(256)
__global__ void BatchedContainsCollectKernel(
    const SparseGroupSlot *__restrict__ table, uint32_t cap,
    const SparseContainsRgDev *__restrict__ rgs,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    uint64_t min_cnt,
    BatchedContainsCand *__restrict__ out, uint32_t max_out,
    uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        const uint64_t pk = table[i].packed;
        if (pk == 0ULL || c < min_cnt) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos >= max_out) continue;
        const uint32_t sid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
        const uint32_t rg = surv_rg[sid];
        const uint32_t lr = surv_lr[sid];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(rgs[rg].key_col, lr, sym, slen);
        const uint64_t pfx = sp.is_null ? UINT64_MAX : VNativePackLex7x9Dev(sp, sym, slen, 0u);
        out[pos] = {c, pfx, i, rg, lr, sp.is_null, {0, 0, 0}};
    }
}

__device__ __forceinline__ int32_t LookupWinnerSlotDev(uint32_t sl, uint32_t num_win,
                                                       const uint32_t *s_win_slots,
                                                       const int16_t *slot_to_win) {
    if (slot_to_win) return static_cast<int32_t>(slot_to_win[sl]);
    for (uint32_t w = 0u; w < num_win; ++w) {
        if (s_win_slots[w] == sl) return static_cast<int32_t>(w);
    }
    return -1;
}

template <bool IsMin1>
__launch_bounds__(256)
__global__ void BatchedWinMinPfxKernel(
    const SparseContainsRgDev *__restrict__ rgs,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    const uint32_t *__restrict__ surv_slot,
    uint32_t surv_cnt,
    const uint32_t *__restrict__ win_slots,
    const int16_t *__restrict__ slot_to_win,
    uint32_t num_win,
    uint64_t *__restrict__ win_min_pfx) {
    __shared__ uint32_t s_wslots[32];
    if (!slot_to_win && threadIdx.x < num_win && threadIdx.x < 32u) {
        s_wslots[threadIdx.x] = win_slots[threadIdx.x];
    }
    __syncthreads();

    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const int32_t w = LookupWinnerSlotDev(surv_slot[i], num_win, s_wslots, slot_to_win);
        if (w < 0) continue;
        const uint32_t rg = surv_rg[i];
        const uint32_t lr = surv_lr[i];
        const SparseStrDev &mc = IsMin1 ? rgs[rg].min1_col : rgs[rg].min0_col;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(mc, lr, sym, slen);
        if (sp.is_null) continue;
        const uint64_t key = VNativePackLex7x9Dev(sp, sym, slen, 0u);
        atomicMin(reinterpret_cast<U64 *>(win_min_pfx + w), static_cast<U64>(key));
    }
}

template <bool IsMin1>
__launch_bounds__(256)
__global__ void BatchedWinMinGatherKernel(
    const SparseContainsRgDev *__restrict__ rgs,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    const uint32_t *__restrict__ surv_slot,
    uint32_t surv_cnt,
    const uint32_t *__restrict__ win_slots,
    const int16_t *__restrict__ slot_to_win,
    uint32_t num_win,
    const uint64_t *__restrict__ win_min_pfx,
    uint32_t *__restrict__ out_rg,
    uint32_t *__restrict__ out_lr,
    uint32_t *__restrict__ out_w,
    uint32_t max_out,
    uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t s_wslots[32];
    if (!slot_to_win && threadIdx.x < num_win && threadIdx.x < 32u) {
        s_wslots[threadIdx.x] = win_slots[threadIdx.x];
    }
    __syncthreads();

    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const int32_t w = LookupWinnerSlotDev(surv_slot[i], num_win, s_wslots, slot_to_win);
        if (w < 0) continue;
        const uint64_t best = win_min_pfx[w];
        if (best == UINT64_MAX) continue;
        const uint32_t rg = surv_rg[i];
        const uint32_t lr = surv_lr[i];
        const SparseStrDev &mc = IsMin1 ? rgs[rg].min1_col : rgs[rg].min0_col;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(mc, lr, sym, slen);
        if (sp.is_null) continue;
        if (VNativePackLex7x9Dev(sp, sym, slen, 0u) == best) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < max_out) {
                out_rg[pos] = rg;
                out_lr[pos] = lr;
                out_w[pos] = static_cast<uint32_t>(w);
            }
        }
    }
}

__launch_bounds__(256)
__global__ void BatchedWinInlineDistinctKernel(
    const SparseContainsRgDev *__restrict__ rgs,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    const uint32_t *__restrict__ surv_slot,
    uint32_t surv_cnt,
    const uint32_t *__restrict__ win_slots,
    const int16_t *__restrict__ slot_to_win,
    const uint32_t *__restrict__ sub_off,
    const uint32_t *__restrict__ sub_cap,
    uint32_t num_win,
    uint64_t *__restrict__ d_val_sets,
    uint64_t *__restrict__ d_w_dist,
    uint32_t *__restrict__ d_zero_seen,
    uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_wslots[32];
    if (!slot_to_win && threadIdx.x < num_win && threadIdx.x < 32u) {
        s_wslots[threadIdx.x] = win_slots[threadIdx.x];
    }
    __syncthreads();

    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const int32_t w = LookupWinnerSlotDev(surv_slot[i], num_win, s_wslots, slot_to_win);
        if (w < 0) continue;
        const uint32_t rg = surv_rg[i];
        const uint32_t lr = surv_lr[i];
        const SparseFixedDev &dc = rgs[rg].dist_col;
        if (dc.d_valid && dc.d_valid[lr] == 0u) continue;
        const uint64_t uv = static_cast<uint64_t>(ReadFixedValDev(dc.d_data, dc.width, lr));
        const uint32_t wu = static_cast<uint32_t>(w);
        if (uv == 0ULL) {
            atomicOr(d_zero_seen + wu, 1u);
            continue;
        }
        const uint32_t cap = sub_cap[wu];
        uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sub_off[wu]);
        uint32_t pos = static_cast<uint32_t>(
            (static_cast<uint64_t>(MixU64To32(uv)) * static_cast<uint64_t>(cap)) >> 32);
        const uint32_t max_probes = (cap < 512u) ? cap : 512u;
        bool done = false;
        for (uint32_t p = 0u; p < max_probes; ++p) {
            const uint64_t cur = SparseAtomicLoadRelaxed(set_ptr + pos);
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos), 0ULL, static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_w_dist + wu), 1ULL);
                    done = true;
                    break;
                }
                if (prev == uv) {
                    done = true;
                    break;
                }
            }
            if (++pos == cap) pos = 0u;
        }
        if (!done) atomicExch(d_retry, 1u);
    }
}

// ============================================================================
// 5. Batched Multi-RG Filtered Top-N Kernels (1-Pass Block-TopK + Exact Tie Check)
// ============================================================================
struct SparseTopNRgDev {
    uint32_t num_preds = 0u;
    SparsePredDev preds[4]{};
    SparseStrDev ne_col{};
    SparseStrDev like_col{};
    SparseFixedDev ord0_f{};
    SparseStrDev ord0_s{};
    SparseFixedDev ord1_f{};
};

struct BatchedTopNCand {
    uint64_t u0;
    uint64_t u1;       // order-preserving secondary fixed key (0 if unused)
    uint32_t rg_flags; // UINT32_MAX = empty; bit31 = is_null1; bits[0..30] = rg_local
    uint32_t lr;
};

__device__ __forceinline__ uint64_t EncodeSignedOrderU64(int64_t v, int32_t desc) {
    const uint64_t u = static_cast<uint64_t>(v) ^ (1ULL << 63u);
    return desc ? ~u : u;
}

__device__ __forceinline__ bool TopNCandLessDev(const BatchedTopNCand &a, const BatchedTopNCand &b,
                                                bool use_u1) {
    const bool ae = (a.rg_flags == UINT32_MAX);
    const bool be = (b.rg_flags == UINT32_MAX);
    if (ae != be) return !ae;
    if (ae) return false;
    if (a.u0 != b.u0) return a.u0 < b.u0;
    if (use_u1) {
        const uint32_t an1 = a.rg_flags >> 31u;
        const uint32_t bn1 = b.rg_flags >> 31u;
        if (an1 != bn1) return an1 < bn1;
        if (!an1 && a.u1 != b.u1) return a.u1 < b.u1;
    }
    const uint32_t arg = a.rg_flags & 0x7FFFFFFFu;
    const uint32_t brg = b.rg_flags & 0x7FFFFFFFu;
    if (arg != brg) return arg < brg;
    return a.lr < b.lr;
}

__device__ __forceinline__ bool EvalTopNRgFixedPredsDev(const SparseTopNRgDev &rg, uint32_t lr) {
    for (uint32_t p = 0u; p < rg.num_preds; ++p) {
        const SparsePredDev &pr = rg.preds[p];
        if (pr.d_valid && !pr.d_valid[lr]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, static_cast<uint64_t>(lr));
        if (!EvalPredValDev(v, pr.op, pr.in_count, pr.vals)) return false;
    }
    return true;
}

__device__ __forceinline__ bool EvalTopNRgStrPredsDev(const SparseTopNRgDev &rg, uint32_t lr,
                                                      const uint64_t *sm_lm, int32_t like_len,
                                                      int32_t like_neg) {
    if (rg.ne_col.col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(rg.ne_col, lr, sym, slen);
        if (sp.is_null || sp.len == 0u) return false;
    }
    if (rg.like_col.col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadSparseStrDev(rg.like_col, lr, sym, slen);
        if (!VNativeSpanContainsDev(sp, sym, slen, sm_lm, like_len, like_neg)) return false;
    }
    return true;
}

// 512-element parallel bitonic sort in SMEM using 256 threads (portable CUDA + ROCm).
__device__ __forceinline__ void BitonicSort512TopN(BatchedTopNCand *s_buf, bool use_u1) {
    const uint32_t tx = threadIdx.x;
    for (uint32_t k = 2u; k <= kSparseTopNSmemBuf; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t lo = tx & (j - 1u);
            const uint32_t i = ((tx - lo) << 1u) + lo;
            const uint32_t ixj = i + j;
            const bool ascending = ((i & k) == 0u);
            const BatchedTopNCand a = s_buf[i];
            const BatchedTopNCand b = s_buf[ixj];
            const bool swap = ascending ? TopNCandLessDev(b, a, use_u1)
                                        : TopNCandLessDev(a, b, use_u1);
            if (swap) {
                s_buf[i] = b;
                s_buf[ixj] = a;
            }
            __syncthreads();
        }
    }
}

// Fast 1024-bin order-key histogram kernel (reads ONLY fixed preds + ord0_f, zero string access)
// to choose tight progressive u0 quantile brackets before evaluating expensive LIKE predicates.
constexpr uint32_t kTopNHistBins = 1024u;

__launch_bounds__(256)
__global__ void BatchedSparseTopNU0HistKernel(
    const SparseTopNRgDev *__restrict__ rgs,
    const uint64_t *__restrict__ rg_prefix,
    uint32_t num_rgs,
    uint64_t total_rows,
    int32_t desc0,
    uint64_t range_lo,
    uint64_t range_hi,
    uint32_t shift,
    uint32_t *__restrict__ d_hist) {
    __shared__ uint32_t s_hist[kTopNHistBins];
    const uint32_t tx = threadIdx.x;
    for (uint32_t b = tx; b < kTopNHistBins; b += 256u) s_hist[b] = 0u;
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start < total_rows) {
        const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;
        uint32_t cur_r = FindRgByRowDev(rg_prefix, num_rgs, blk_start);
        uint64_t cur_r_start = rg_prefix[cur_r];
        uint64_t cur_r_end = rg_prefix[cur_r + 1u];

        for (uint64_t base = blk_start; base < blk_end; base += 256ULL) {
            while (base >= cur_r_end && cur_r + 1u < num_rgs) {
                ++cur_r;
                cur_r_start = cur_r_end;
                cur_r_end = rg_prefix[cur_r + 1u];
            }
            const uint64_t g_row = base + static_cast<uint64_t>(tx);
            if (g_row < blk_end) {
                uint32_t my_r = cur_r;
                uint64_t rs = cur_r_start;
                uint64_t re = cur_r_end;
                while (g_row >= re && my_r + 1u < num_rgs) {
                    ++my_r;
                    rs = re;
                    re = rg_prefix[my_r + 1u];
                }
                const uint32_t my_lr = static_cast<uint32_t>(g_row - rs);
                const SparseTopNRgDev &rgd = rgs[my_r];
                if (EvalTopNRgFixedPredsDev(rgd, my_lr)) {
                    if (!rgd.ord0_f.d_valid || rgd.ord0_f.d_valid[my_lr] != 0u) {
                        const int64_t k0 =
                            ReadFixedValDev(rgd.ord0_f.d_data, rgd.ord0_f.width, my_lr);
                        const uint64_t u0 = EncodeSignedOrderU64(k0, desc0);
                        if (u0 >= range_lo && u0 <= range_hi) {
                            const uint64_t d = (u0 - range_lo) >> shift;
                            const uint32_t bin = (d < static_cast<uint64_t>(kTopNHistBins - 1u))
                                                     ? static_cast<uint32_t>(d)
                                                     : (kTopNHistBins - 1u);
                            atomicAdd(s_hist + bin, 1u);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    for (uint32_t b = tx; b < kTopNHistBins; b += 256u) {
        if (s_hist[b] > 0u) atomicAdd(d_hist + b, s_hist[b]);
    }
}

// Fast fixed-only compaction of rows in (u0_lo, u0_hi] so subsequent string predicate evaluation
// is 100% load-balanced across all SMs with zero warp divergence or block-skew tail latency.
__launch_bounds__(256)
__global__ void BatchedSparseTopNCompactU0Kernel(
    const SparseTopNRgDev *__restrict__ rgs,
    const uint64_t *__restrict__ rg_prefix,
    uint32_t num_rgs,
    uint64_t total_rows,
    int32_t desc0,
    int32_t has_u0_lo,
    uint64_t u0_lo,
    uint64_t u0_hi,
    uint32_t max_surv,
    uint32_t *__restrict__ out_rg,
    uint32_t *__restrict__ out_lr,
    uint64_t *__restrict__ out_u0,
    uint32_t *__restrict__ out_cnt,
    uint32_t *__restrict__ out_overflow) {
    __shared__ uint32_t s_base;
    const uint32_t tx = threadIdx.x;

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;
    const uint64_t aligned_end = blk_start + (((blk_end - blk_start) + 255ULL) & ~255ULL);

    uint32_t cur_r = FindRgByRowDev(rg_prefix, num_rgs, blk_start);
    uint64_t cur_r_start = rg_prefix[cur_r];
    uint64_t cur_r_end = rg_prefix[cur_r + 1u];

    for (uint64_t base = blk_start; base < aligned_end; base += 256ULL) {
        while (base >= cur_r_end && cur_r + 1u < num_rgs) {
            ++cur_r;
            cur_r_start = cur_r_end;
            cur_r_end = rg_prefix[cur_r + 1u];
        }
        const uint64_t g_row = base + static_cast<uint64_t>(tx);
        bool keep = false;
        uint32_t my_r = cur_r;
        uint32_t my_lr = 0u;
        uint64_t my_u0 = 0ULL;
        if (g_row < blk_end) {
            uint64_t rs = cur_r_start;
            uint64_t re = cur_r_end;
            while (g_row >= re && my_r + 1u < num_rgs) {
                ++my_r;
                rs = re;
                re = rg_prefix[my_r + 1u];
            }
            my_lr = static_cast<uint32_t>(g_row - rs);
            const SparseTopNRgDev &rgd = rgs[my_r];
            if (EvalTopNRgFixedPredsDev(rgd, my_lr)) {
                if (!rgd.ord0_f.d_valid || rgd.ord0_f.d_valid[my_lr] != 0u) {
                    const int64_t k0 =
                        ReadFixedValDev(rgd.ord0_f.d_data, rgd.ord0_f.width, my_lr);
                    const uint64_t u0 = EncodeSignedOrderU64(k0, desc0);
                    if ((!has_u0_lo || u0 > u0_lo) && u0 <= u0_hi) {
                        keep = true;
                        my_u0 = u0;
                    }
                }
            }
        }
        unsigned tile_tot = 0u;
        const unsigned rank = SparseBlockExclusiveScanBool256(keep, &tile_tot);
        if (tile_tot > 0u) {
            if (tx == 0u) s_base = atomicAdd(out_cnt, tile_tot);
            __syncthreads();
            if (keep) {
                const uint32_t dst = s_base + rank;
                if (dst < max_surv) {
                    out_rg[dst] = my_r;
                    out_lr[dst] = my_lr;
                    out_u0[dst] = my_u0;
                } else {
                    atomicExch(out_overflow, 1u);
                }
            }
        }
        __syncthreads();
    }
}

// Load-balanced string-predicate evaluation + block Top-K over compacted fixed-order survivors.
template <bool HasK1Fixed, bool HasStrTie>
__launch_bounds__(256)
__global__ void BatchedSparseTopNSurvPass1Kernel(
    const SparseTopNRgDev *__restrict__ rgs,
    const uint32_t *__restrict__ surv_rg,
    const uint32_t *__restrict__ surv_lr,
    const uint64_t *__restrict__ surv_u0,
    uint32_t surv_cnt,
    const uint64_t *__restrict__ like_mask,
    int32_t like_len, int32_t like_neg,
    int32_t desc1,
    uint32_t K,
    uint64_t *__restrict__ d_global_bound,
    uint64_t *__restrict__ d_tie_drop_u0,
    BatchedTopNCand *__restrict__ d_out_cands,
    uint32_t *__restrict__ d_out_blk_cnt,
    uint32_t *__restrict__ d_has_k) {
    __shared__ uint64_t sm_lm[256];
    __shared__ BatchedTopNCand s_buf[kSparseTopNSmemBuf];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_bound;
    __shared__ uint32_t s_has_k;

    const uint32_t tx = threadIdx.x;
    if (like_mask) sm_lm[tx] = like_mask[tx];
    if (tx == 0u) {
        s_cnt = 0u;
        s_bound = SparseAtomicLoadRelaxed(d_global_bound);
        s_has_k = SparseAtomicLoadRelaxed(d_has_k);
    }
    __syncthreads();

    auto compact_smem = [&]() {
        const uint32_t cnt = s_cnt;
        const BatchedTopNCand empty_e{UINT64_MAX, 0ULL, UINT32_MAX, 0u};
        if (tx >= cnt) s_buf[tx] = empty_e;
        if (tx + 256u >= cnt) s_buf[tx + 256u] = empty_e;
        __syncthreads();

        BitonicSort512TopN(s_buf, HasK1Fixed);

        if (tx == 0u) {
            if (cnt > K) {
                if constexpr (HasStrTie) {
                    if (s_buf[K].rg_flags != UINT32_MAX && s_buf[K].u0 == s_buf[K - 1u].u0) {
                        atomicMin(reinterpret_cast<U64 *>(d_tie_drop_u0),
                                  static_cast<U64>(s_buf[K - 1u].u0));
                    }
                }
                s_cnt = K;
            }
            if (s_cnt >= K && s_buf[K - 1u].rg_flags != UINT32_MAX) {
                const uint64_t kth_u = s_buf[K - 1u].u0;
                if (kth_u < s_bound) s_bound = kth_u;
                s_has_k = 1u;
                atomicMin(reinterpret_cast<U64 *>(d_global_bound), static_cast<U64>(kth_u));
                atomicExch(d_has_k, 1u);
            }
        }
        __syncthreads();
    };

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t base = blockIdx.x * 256u; base < surv_cnt; base += stride) {
        if (tx == 0u) {
            const uint64_t gb = SparseAtomicLoadRelaxed(d_global_bound);
            if (gb < s_bound) s_bound = gb;
            if (s_has_k == 0u && SparseAtomicLoadRelaxed(d_has_k) != 0u) s_has_k = 1u;
        }
        __syncthreads();

        const uint32_t idx = base + tx;
        if (idx < surv_cnt) {
            const uint64_t u0 = surv_u0[idx];
            if (s_has_k == 0u || u0 <= s_bound) {
                const uint32_t my_r = surv_rg[idx];
                const uint32_t my_lr = surv_lr[idx];
                const SparseTopNRgDev &rgd = rgs[my_r];
                if (EvalTopNRgStrPredsDev(rgd, my_lr, sm_lm, like_len, like_neg)) {
                    uint64_t u1 = 0ULL;
                    uint32_t rflags = my_r;
                    if constexpr (HasK1Fixed) {
                        if (rgd.ord1_f.d_valid && rgd.ord1_f.d_valid[my_lr] == 0u) {
                            rflags |= (1u << 31u);
                        } else {
                            const int64_t k1 =
                                ReadFixedValDev(rgd.ord1_f.d_data, rgd.ord1_f.width, my_lr);
                            u1 = EncodeSignedOrderU64(k1, desc1);
                        }
                    }
                    const uint32_t pos = atomicAdd(&s_cnt, 1u);
                    s_buf[pos] = {u0, u1, rflags, my_lr};
                }
            }
        }
        __syncthreads();

        if (s_cnt >= 256u || (s_has_k == 0u && s_cnt >= K)) {
            compact_smem();
        }
    }

    if (s_cnt > 0u) {
        compact_smem();
    }
    const uint32_t emit_n = (s_cnt < K) ? s_cnt : K;
    if (tx == 0u) d_out_blk_cnt[blockIdx.x] = emit_n;
    if (tx < emit_n) {
        d_out_cands[static_cast<size_t>(blockIdx.x) * K + tx] = s_buf[tx];
    }
}

template <bool IsStr0, bool HasK1Fixed, bool HasStrTie>
__launch_bounds__(256)
__global__ void BatchedSparseTopNPass1Kernel(
    const SparseTopNRgDev *__restrict__ rgs,
    const uint64_t *__restrict__ rg_prefix,
    uint32_t num_rgs,
    uint64_t total_rows,
    const uint64_t *__restrict__ like_mask,
    int32_t like_len, int32_t like_neg,
    int32_t desc0, int32_t desc1,
    uint32_t K,
    int32_t has_u0_lo, uint64_t u0_lo, int32_t allow_null0,
    uint64_t *__restrict__ d_global_bound,
    uint64_t *__restrict__ d_tie_drop_u0,
    BatchedTopNCand *__restrict__ d_out_cands,
    uint32_t *__restrict__ d_out_blk_cnt,
    BatchedTopNCand *__restrict__ d_null_cands,
    uint32_t *__restrict__ d_null_cnt,
    uint32_t *__restrict__ d_has_k) {
    __shared__ uint64_t sm_lm[256];
    __shared__ BatchedTopNCand s_buf[kSparseTopNSmemBuf];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_bound;
    __shared__ uint32_t s_has_k;

    const uint32_t tx = threadIdx.x;
    if (like_mask) sm_lm[tx] = like_mask[tx];
    if (tx == 0u) {
        s_cnt = 0u;
        s_bound = SparseAtomicLoadRelaxed(d_global_bound);
        s_has_k = SparseAtomicLoadRelaxed(d_has_k);
    }
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) {
        if (tx == 0u) d_out_blk_cnt[blockIdx.x] = 0u;
        return;
    }
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;
    const uint64_t aligned_end = blk_start + (((blk_end - blk_start) + 255ULL) & ~255ULL);

    uint32_t cur_r = FindRgByRowDev(rg_prefix, num_rgs, blk_start);
    uint64_t cur_r_start = rg_prefix[cur_r];
    uint64_t cur_r_end = rg_prefix[cur_r + 1u];

    auto compact_smem = [&]() {
        const uint32_t cnt = s_cnt;
        const BatchedTopNCand empty_e{UINT64_MAX, 0ULL, UINT32_MAX, 0u};
        if (tx >= cnt) s_buf[tx] = empty_e;
        if (tx + 256u >= cnt) s_buf[tx + 256u] = empty_e;
        __syncthreads();

        BitonicSort512TopN(s_buf, HasK1Fixed);

        if (tx == 0u) {
            if (cnt > K) {
                if constexpr (HasStrTie) {
                    if (s_buf[K].rg_flags != UINT32_MAX && s_buf[K].u0 == s_buf[K - 1u].u0) {
                        atomicMin(reinterpret_cast<U64 *>(d_tie_drop_u0),
                                  static_cast<U64>(s_buf[K - 1u].u0));
                    }
                }
                s_cnt = K;
            }
            if (s_cnt >= K && s_buf[K - 1u].rg_flags != UINT32_MAX) {
                const uint64_t kth_u = s_buf[K - 1u].u0;
                if (kth_u < s_bound) s_bound = kth_u;
                s_has_k = 1u;
                atomicMin(reinterpret_cast<U64 *>(d_global_bound), static_cast<U64>(kth_u));
                atomicExch(d_has_k, 1u);
            }
        }
        __syncthreads();
    };

    for (uint64_t base = blk_start; base < aligned_end; base += 256ULL) {
        if (tx == 0u) {
            const uint64_t gb = SparseAtomicLoadRelaxed(d_global_bound);
            if (gb < s_bound) s_bound = gb;
            if (s_has_k == 0u && SparseAtomicLoadRelaxed(d_has_k) != 0u) s_has_k = 1u;
        }
        __syncthreads();

        while (base >= cur_r_end && cur_r + 1u < num_rgs) {
            ++cur_r;
            cur_r_start = cur_r_end;
            cur_r_end = rg_prefix[cur_r + 1u];
        }
        const uint64_t g_row = base + static_cast<uint64_t>(tx);
        const uint64_t bound = s_bound;
        const uint32_t has_k = s_has_k;

        if (g_row < blk_end) {
            uint32_t my_r = cur_r;
            uint64_t rs = cur_r_start;
            uint64_t re = cur_r_end;
            while (g_row >= re && my_r + 1u < num_rgs) {
                ++my_r;
                rs = re;
                re = rg_prefix[my_r + 1u];
            }
            const uint32_t my_lr = static_cast<uint32_t>(g_row - rs);
            const SparseTopNRgDev &rgd = rgs[my_r];
            if (EvalTopNRgFixedPredsDev(rgd, my_lr)) {
                bool is_null0 = false;
                uint64_t u0 = 0ULL;
                bool pass = true;
                if constexpr (!IsStr0) {
                    // Check fixed primary order key against tightened global Top-K bound BEFORE
                    // evaluating expensive string non-empty / substring predicates!
                    if (rgd.ord0_f.d_valid && rgd.ord0_f.d_valid[my_lr] == 0u) {
                        is_null0 = true;
                        if (allow_null0 == 0 || has_k != 0u) pass = false;
                    } else {
                        const int64_t k0 =
                            ReadFixedValDev(rgd.ord0_f.d_data, rgd.ord0_f.width, my_lr);
                        u0 = EncodeSignedOrderU64(k0, desc0);
                        if ((has_u0_lo != 0 && u0 <= u0_lo) || (has_k != 0u && u0 > bound)) {
                            pass = false;
                        }
                    }
                    if (pass && !EvalTopNRgStrPredsDev(rgd, my_lr, sm_lm, like_len, like_neg)) {
                        pass = false;
                    }
                } else {
                    if (!EvalTopNRgStrPredsDev(rgd, my_lr, sm_lm, like_len, like_neg)) {
                        pass = false;
                    } else {
                        const uint64_t *sym = nullptr;
                        const uint8_t *slen = nullptr;
                        const VarcharNativeRowSpan sp =
                            ReadSparseStrDev(rgd.ord0_s, my_lr, sym, slen);
                        if (sp.is_null) {
                            is_null0 = true;
                            if (allow_null0 == 0 || has_k != 0u) pass = false;
                        } else {
                            const uint64_t pfx = VNativePackLex7x9Dev(sp, sym, slen, 0u);
                            u0 = desc0 ? ~pfx : pfx;
                            if (u0 > bound) pass = false;
                        }
                    }
                }

                if (pass) {
                    if (!is_null0) {
                        uint64_t u1 = 0ULL;
                        uint32_t rflags = my_r;
                        if constexpr (HasK1Fixed) {
                            if (rgd.ord1_f.d_valid && rgd.ord1_f.d_valid[my_lr] == 0u) {
                                rflags |= (1u << 31u);
                            } else {
                                const int64_t k1 =
                                    ReadFixedValDev(rgd.ord1_f.d_data, rgd.ord1_f.width, my_lr);
                                u1 = EncodeSignedOrderU64(k1, desc1);
                            }
                        }
                        const uint32_t pos = atomicAdd(&s_cnt, 1u);
                        s_buf[pos] = {u0, u1, rflags, my_lr};
                    } else {
                        const uint32_t npos = atomicAdd(d_null_cnt, 1u);
                        if (npos < K) {
                            uint64_t u1 = 0ULL;
                            uint32_t rflags = my_r;
                            if constexpr (HasK1Fixed) {
                                if (rgd.ord1_f.d_valid && rgd.ord1_f.d_valid[my_lr] == 0u) {
                                    rflags |= (1u << 31u);
                                } else {
                                    const int64_t k1 = ReadFixedValDev(
                                        rgd.ord1_f.d_data, rgd.ord1_f.width, my_lr);
                                    u1 = EncodeSignedOrderU64(k1, desc1);
                                }
                            }
                            d_null_cands[npos] = {0ULL, u1, rflags, my_lr};
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (s_cnt >= 256u || (s_has_k == 0u && s_cnt >= K)) {
            compact_smem();
        }
    }

    if (s_cnt > 0u) {
        compact_smem();
    }
    const uint32_t emit_n = (s_cnt < K) ? s_cnt : K;
    if (tx == 0u) d_out_blk_cnt[blockIdx.x] = emit_n;
    if (tx < emit_n) {
        d_out_cands[static_cast<size_t>(blockIdx.x) * K + tx] = s_buf[tx];
    }
}

// Exact batched filter + key gather fallback (used when window > 64 or rare boundary tie-drop).
template <bool IsStr0, bool HasK1Fixed>
__launch_bounds__(256)
__global__ void BatchedSparseTopNExactCollectKernel(
    const SparseTopNRgDev *__restrict__ rgs,
    const uint64_t *__restrict__ rg_prefix,
    uint32_t num_rgs,
    uint64_t total_rows,
    const uint64_t *__restrict__ like_mask,
    int32_t like_len, int32_t like_neg,
    int32_t desc0, int32_t desc1,
    int32_t use_u0_cap, uint64_t u0_cap,
    int32_t include_null0,
    BatchedTopNCand *__restrict__ out_cands,
    uint32_t max_out,
    uint32_t *__restrict__ out_cnt,
    uint32_t *__restrict__ out_overflow) {
    __shared__ uint64_t sm_lm[256];
    __shared__ uint32_t s_base;
    const uint32_t tx = threadIdx.x;
    if (like_mask) sm_lm[tx] = like_mask[tx];
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;
    const uint64_t aligned_end = blk_start + (((blk_end - blk_start) + 255ULL) & ~255ULL);

    uint32_t cur_r = FindRgByRowDev(rg_prefix, num_rgs, blk_start);
    uint64_t cur_r_start = rg_prefix[cur_r];
    uint64_t cur_r_end = rg_prefix[cur_r + 1u];

    for (uint64_t base = blk_start; base < aligned_end; base += 256ULL) {
        while (base >= cur_r_end && cur_r + 1u < num_rgs) {
            ++cur_r;
            cur_r_start = cur_r_end;
            cur_r_end = rg_prefix[cur_r + 1u];
        }
        const uint64_t g_row = base + static_cast<uint64_t>(tx);
        bool keep = false;
        BatchedTopNCand cand{};
        if (g_row < blk_end) {
            uint32_t my_r = cur_r;
            uint64_t rs = cur_r_start;
            uint64_t re = cur_r_end;
            while (g_row >= re && my_r + 1u < num_rgs) {
                ++my_r;
                rs = re;
                re = rg_prefix[my_r + 1u];
            }
            const uint32_t my_lr = static_cast<uint32_t>(g_row - rs);
            const SparseTopNRgDev &rgd = rgs[my_r];
            if (EvalTopNRgFixedPredsDev(rgd, my_lr)) {
                bool is_null0 = false;
                uint64_t u0 = 0ULL;
                bool pass = false;
                if constexpr (!IsStr0) {
                    if (rgd.ord0_f.d_valid && rgd.ord0_f.d_valid[my_lr] == 0u) {
                        is_null0 = true;
                        pass = (include_null0 != 0);
                    } else {
                        const int64_t k0 =
                            ReadFixedValDev(rgd.ord0_f.d_data, rgd.ord0_f.width, my_lr);
                        u0 = EncodeSignedOrderU64(k0, desc0);
                        pass = (!use_u0_cap || u0 <= u0_cap);
                    }
                    if (pass && !EvalTopNRgStrPredsDev(rgd, my_lr, sm_lm, like_len, like_neg)) {
                        pass = false;
                    }
                } else {
                    if (EvalTopNRgStrPredsDev(rgd, my_lr, sm_lm, like_len, like_neg)) {
                        const uint64_t *sym = nullptr;
                        const uint8_t *slen = nullptr;
                        const VarcharNativeRowSpan sp =
                            ReadSparseStrDev(rgd.ord0_s, my_lr, sym, slen);
                        if (sp.is_null) {
                            is_null0 = true;
                            pass = (include_null0 != 0);
                        } else {
                            const uint64_t pfx = VNativePackLex7x9Dev(sp, sym, slen, 0u);
                            u0 = desc0 ? ~pfx : pfx;
                            pass = (!use_u0_cap || u0 <= u0_cap);
                        }
                    }
                }
                if (pass) {
                    uint64_t u1 = 0ULL;
                    uint32_t rflags = my_r;
                    if constexpr (HasK1Fixed) {
                        if (rgd.ord1_f.d_valid && rgd.ord1_f.d_valid[my_lr] == 0u) {
                            rflags |= (1u << 31u);
                        } else {
                            const int64_t k1 =
                                ReadFixedValDev(rgd.ord1_f.d_data, rgd.ord1_f.width, my_lr);
                            u1 = EncodeSignedOrderU64(k1, desc1);
                        }
                    }
                    cand = {u0, u1, rflags, is_null0 ? (my_lr | (1u << 31u)) : my_lr};
                    keep = true;
                }
            }
        }
        unsigned tile_tot = 0u;
        const unsigned rank = SparseBlockExclusiveScanBool256(keep, &tile_tot);
        if (tile_tot > 0u) {
            if (tx == 0u) s_base = atomicAdd(out_cnt, tile_tot);
            __syncthreads();
            if (keep) {
                const uint32_t dst = s_base + rank;
                if (dst < max_out) {
                    out_cands[dst] = cand;
                } else {
                    atomicExch(out_overflow, 1u);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. Fail-Closed Host Merge Fallback Helpers (only if unified GPU table overflows)
// ============================================================================
struct HostSelGroupKey {
    int64_t ik[3]{};
    uint8_t ivmask = 0u;
    uint8_t s0_null = 0u;
    uint8_t s1_null = 0u;
    std::string s0;
    std::string s1;

    bool operator==(const HostSelGroupKey &o) const {
        return ivmask == o.ivmask && s0_null == o.s0_null && s1_null == o.s1_null &&
               ik[0] == o.ik[0] && ik[1] == o.ik[1] && ik[2] == o.ik[2] && s0 == o.s0 &&
               s1 == o.s1;
    }
};

struct HostSelGroupKeyHash {
    size_t operator()(const HostSelGroupKey &k) const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(k.ivmask) ^
                     (static_cast<uint64_t>(k.s0_null) << 8u) ^
                     (static_cast<uint64_t>(k.s1_null) << 16u);
        for (int i = 0; i < 3; ++i) {
            h ^= static_cast<uint64_t>(k.ik[i]) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 30u;
        }
        h ^= std::hash<std::string>{}(k.s0) * 0x94D049BB133111EBULL;
        h ^= std::hash<std::string>{}(k.s1) * 0xD6E8FEB86659FD93ULL;
        return static_cast<size_t>(h ^ (h >> 31u));
    }
};

// Host helper to execute a single-RG selective grouped fallback if unified GPU table ever overflows.
static int ResSparseSelectiveGroupedFallback(const ResSelectiveGroupSpecV2 *spec_v2,
                                             const uint32_t *rg_ids, uint32_t num_rgs,
                                             const std::vector<uint64_t> &rg_starts,
                                             const std::vector<uint32_t> &rg_counts,
                                             RgBatchResolver &res,
                                             tqex_arena_pool::ExecSlotLease &sc,
                                             ResSelectiveGroupEmitFn emit, void *user_ctx) {
    const ResSelectiveGroupSpec *spec = &spec_v2->base;
    const uint32_t case_else_len =
        (spec_v2->num_case_preds > 0u) ? spec_v2->case_else_len : 0u;
    const uint64_t case_else_hash =
        ComputeCaseElseHash64Host(spec_v2->case_else_bytes, case_else_len);
    const uint64_t case_else_pfx =
        ComputeCaseElsePfxHost(spec_v2->case_else_bytes, case_else_len);
    const std::string case_else_str(
        reinterpret_cast<const char *>(spec_v2->case_else_bytes), case_else_len);
    const size_t case_else_alloc =
        (case_else_len > 0u) ? Align256(static_cast<size_t>(case_else_len)) : 0u;

    std::unordered_map<HostSelGroupKey, uint64_t, HostSelGroupKeyHash> merged;
    merged.reserve(1024u);
    hipStream_t stream = sc.stream();

    for (uint32_t r = 0u; r < num_rgs; ++r) {
        const uint32_t rg_idx = rg_ids[r];
        const uint64_t rg_start = rg_starts[r];
        const uint32_t rg_count = rg_counts[r];
        if (rg_count == 0u) continue;

        const size_t per_fixed = Align256(static_cast<size_t>(rg_count) * 8u) +
                                 Align256(static_cast<size_t>(rg_count));
        uint32_t gcap = 256u;
        while (gcap < static_cast<uint64_t>(rg_count) * 2ULL && gcap < (1u << 21)) gcap <<= 1u;
        const size_t need =
            (static_cast<size_t>(spec->num_preds) + spec->num_int_keys + spec_v2->num_case_preds) *
                per_fixed +
            Align256(static_cast<size_t>(rg_count) * sizeof(uint32_t)) * 2u +
            Align256(static_cast<size_t>(gcap) * sizeof(SparseGroupSlot)) +
            Align256(static_cast<size_t>(rg_count) * sizeof(BatchedSelCand)) +
            Align256(sizeof(SparseSelRgFiltDev)) +
            Align256(sizeof(SparseSelKeyPack)) +
            Align256(sizeof(SparseStrDev)) * 2u +
            case_else_alloc + 65536u;
        if (!sc.Ensure(need)) return 1;
        res.ClearBoundFixedCache();
        BumpAlloc ba(sc.d_base(), sc.d_cap());

        uint64_t *d_pfx = ba.Alloc<uint64_t>(2u);
        SparseSelRgFiltDev *d_filt = ba.Alloc<SparseSelRgFiltDev>(1u);
        SparseSelKeyPack *d_kp = ba.Alloc<SparseSelKeyPack>(1u);
        SparseStrDev *d_s0 = ba.Alloc<SparseStrDev>(1u);
        SparseStrDev *d_s1 = ba.Alloc<SparseStrDev>(1u);
        uint32_t *d_surv_rg = ba.Alloc<uint32_t>(rg_count);
        uint32_t *d_surv_lr = ba.Alloc<uint32_t>(rg_count);
        uint32_t *d_meta = ba.Alloc<uint32_t>(8u);
        uint8_t *d_case_else = (case_else_len > 0u) ? ba.Alloc<uint8_t>(case_else_len) : nullptr;
        if (!d_pfx || !d_filt || !d_kp || !d_s0 || !d_s1 || !d_surv_rg || !d_surv_lr || !d_meta ||
            (case_else_len > 0u && !d_case_else)) {
            return 1;
        }

        SparseSelRgFiltDev hf{};
        hf.num_preds = spec->num_preds;
        for (uint32_t p = 0u; p < spec->num_preds; ++p) {
            SparseFixedDev fv{};
            if (!res.BindFixed(spec->preds[p].col_idx, rg_idx, rg_start, rg_count, ba, stream, fv)) {
                return 1;
            }
            hf.preds[p].d_data = fv.d_data;
            hf.preds[p].d_valid = fv.d_valid;
            hf.preds[p].width = fv.width;
            hf.preds[p].op = spec->preds[p].op;
            hf.preds[p].in_count = spec->preds[p].in_count;
            for (int k = 0; k < 8; ++k) hf.preds[p].vals[k] = spec->preds[p].vals[k];
        }
        if (spec->nonempty_str_col_idx != kNoCol &&
            !res.BindStr(spec->nonempty_str_col_idx, rg_idx, rg_start, rg_count, hf.ne_col)) {
            return 1;
        }

        SparseSelKeyPack hkp{};
        hkp.num_int_keys = spec->num_int_keys;
        for (uint32_t k = 0u; k < spec->num_int_keys; ++k) {
            if (!res.BindFixed(spec->int_key_col_idx[k], rg_idx, rg_start, rg_count, ba, stream,
                               hkp.int_cols[k])) {
                return 1;
            }
            hkp.int_tr[k] = spec->int_key_transform[k];
        }
        hkp.num_str_keys = spec->num_str_keys;
        for (uint32_t k = 0u; k < spec->num_str_keys; ++k) {
            if (!res.BindStr(spec->str_key_col_idx[k], rg_idx, rg_start, rg_count,
                             hkp.str_cols[k])) {
                return 1;
            }
        }
        hkp.num_case_preds = spec_v2->num_case_preds;
        hkp.case_else_len = case_else_len;
        hkp.d_case_else = d_case_else;
        hkp.case_else_hash = case_else_hash;
        hkp.case_else_pfx = case_else_pfx;
        for (uint32_t p = 0u; p < spec_v2->num_case_preds; ++p) {
            SparseFixedDev fv{};
            if (!res.BindFixed(spec_v2->case_preds[p].col_idx, rg_idx, rg_start, rg_count, ba,
                               stream, fv)) {
                return 1;
            }
            hkp.case_preds[p].d_data = fv.d_data;
            hkp.case_preds[p].d_valid = fv.d_valid;
            hkp.case_preds[p].val = spec_v2->case_preds[p].vals[0];
            hkp.case_preds[p].op = spec_v2->case_preds[p].op;
            hkp.case_preds[p].width = fv.width;
        }
        if (!res.FlushPendingUnpacks(ba, stream)) return -1;

        uint64_t hpfx[2] = {0ULL, static_cast<uint64_t>(rg_count)};
        if (hipMemcpyAsync(d_pfx, hpfx, sizeof(hpfx), hipMemcpyHostToDevice, stream) !=
                hipSuccess ||
            hipMemcpyAsync(d_filt, &hf, sizeof(hf), hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_kp, &hkp, sizeof(hkp), hipMemcpyHostToDevice, stream) != hipSuccess ||
            (case_else_len > 0u &&
             hipMemcpyAsync(d_case_else, spec_v2->case_else_bytes, case_else_len,
                            hipMemcpyHostToDevice, stream) != hipSuccess) ||
            hipMemsetAsync(d_meta, 0, 8u * sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        if (spec->num_str_keys >= 1u &&
            hipMemcpyAsync(d_s0, &hkp.str_cols[0], sizeof(SparseStrDev), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        if (spec->num_str_keys >= 2u &&
            hipMemcpyAsync(d_s1, &hkp.str_cols[1], sizeof(SparseStrDev), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }

        BatchedSelFilterCompactKernel<<<PersistentGridBlocksSparse(rg_count, 4u), 256, 0, stream>>>(
            d_filt, d_pfx, 1u, rg_count, rg_count, d_surv_rg, d_surv_lr, d_meta, d_meta + 1);
        uint32_t *h_m = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_m, d_meta, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        const uint32_t surv_cnt = h_m[0];
        if (h_m[1] != 0u) return 1;
        if (surv_cnt == 0u) continue;

        uint32_t eff_gcap = 256u;
        while (eff_gcap < static_cast<uint64_t>(surv_cnt) * 2ULL && eff_gcap < gcap) eff_gcap <<= 1u;
        SparseGroupSlot *d_gt = ba.Alloc<SparseGroupSlot>(eff_gcap);
        BatchedSelCand *d_grps = ba.Alloc<BatchedSelCand>(surv_cnt);
        if (!d_gt || !d_grps) return 1;
        if (hipMemsetAsync(d_gt, 0, static_cast<size_t>(eff_gcap) * sizeof(SparseGroupSlot),
                           stream) != hipSuccess) {
            return -1;
        }
        BatchedSelGroupInsertKernel<<<PersistentGridBlocksSparse(surv_cnt, 8u), 256, 0, stream>>>(
            d_kp, d_surv_rg, d_surv_lr, surv_cnt, d_gt, eff_gcap - 1u, d_meta + 2);
        BatchedSelCollectKernel<<<PersistentGridBlocksSparse(eff_gcap, 4u), 256, 0, stream>>>(
            d_gt, eff_gcap, d_kp, d_surv_rg, d_surv_lr, 1ULL, UINT64_MAX, d_grps, surv_cnt,
            d_meta + 3);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_m, d_meta + 2, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_m[0] != 0u || h_m[1] > surv_cnt) return 1;
        const uint32_t ng = h_m[1];
        if (ng == 0u) continue;

        std::vector<BatchedSelCand> h_grps(ng);
        if (hipMemcpyAsync(h_grps.data(), d_grps, static_cast<size_t>(ng) * sizeof(BatchedSelCand),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        std::vector<std::string> s0_b, s1_b;
        std::vector<uint8_t> s0_n, s1_n;
        std::vector<uint32_t> z_rgs(ng, 0u), lrs(ng);
        for (uint32_t i = 0u; i < ng; ++i) lrs[i] = h_grps[i].owner_lr;
        if (spec->num_str_keys >= 1u) {
            if (spec_v2->num_case_preds > 0u) {
                std::vector<uint32_t> a_idx, a_lrs;
                a_idx.reserve(ng);
                a_lrs.reserve(ng);
                for (uint32_t i = 0u; i < ng; ++i) {
                    if (h_grps[i].cact != 0u) {
                        a_idx.push_back(i);
                        a_lrs.push_back(lrs[i]);
                    }
                }
                s0_b.assign(ng, case_else_str);
                s0_n.assign(ng, 0u);
                if (!a_idx.empty()) {
                    std::vector<uint32_t> a_zrgs(a_idx.size(), 0u);
                    std::vector<std::string> tmp_b;
                    std::vector<uint8_t> tmp_n;
                    if (!FetchBatchSparseStrings(d_s0, a_zrgs.data(), a_lrs.data(),
                                                 static_cast<uint32_t>(a_idx.size()), sc, tmp_b,
                                                 tmp_n)) {
                        return -1;
                    }
                    for (size_t j = 0u; j < a_idx.size(); ++j) {
                        s0_b[a_idx[j]] = std::move(tmp_b[j]);
                        s0_n[a_idx[j]] = tmp_n[j];
                    }
                }
            } else {
                if (!FetchBatchSparseStrings(d_s0, z_rgs.data(), lrs.data(), ng, sc, s0_b, s0_n)) {
                    return -1;
                }
            }
        }
        if (spec->num_str_keys >= 2u) {
            if (!FetchBatchSparseStrings(d_s1, z_rgs.data(), lrs.data(), ng, sc, s1_b, s1_n)) {
                return -1;
            }
        }
        for (uint32_t i = 0u; i < ng; ++i) {
            HostSelGroupKey key{};
            for (int k = 0; k < 3; ++k) key.ik[k] = h_grps[i].ik[k];
            key.ivmask = h_grps[i].ivmask;
            if (spec->num_str_keys >= 1u) {
                if (h_grps[i].cact != 0u) {
                    key.s0_null = s0_n[i] ? 1u : 0u;
                    if (!key.s0_null) key.s0 = std::move(s0_b[i]);
                } else {
                    key.s0_null = 0u;
                    key.s0 = case_else_str;
                }
            }
            if (spec->num_str_keys >= 2u) {
                key.s1_null = s1_n[i] ? 1u : 0u;
                if (!key.s1_null) key.s1 = std::move(s1_b[i]);
            }
            merged[std::move(key)] += h_grps[i].count;
        }
    }

    if (merged.empty()) return 0;
    struct FinalRow {
        HostSelGroupKey key;
        uint64_t count;
    };
    std::vector<FinalRow> rows;
    rows.reserve(merged.size());
    for (auto &kv : merged) rows.push_back({kv.first, kv.second});

    if (spec->order_by_key0_asc) {
        std::sort(rows.begin(), rows.end(), [](const FinalRow &a, const FinalRow &b) {
            const uint8_t va = a.key.ivmask & 1u, vb = b.key.ivmask & 1u;
            if (va != vb) return va > vb;
            if (va && a.key.ik[0] != b.key.ik[0]) return a.key.ik[0] < b.key.ik[0];
            if (a.key.ivmask != b.key.ivmask) return a.key.ivmask > b.key.ivmask;
            for (int i = 1; i < 3; ++i) {
                if (a.key.ik[i] != b.key.ik[i]) return a.key.ik[i] < b.key.ik[i];
            }
            if (a.key.s0_null != b.key.s0_null) return a.key.s0_null < b.key.s0_null;
            if (!a.key.s0_null && a.key.s0 != b.key.s0) return a.key.s0 < b.key.s0;
            if (a.key.s1_null != b.key.s1_null) return a.key.s1_null < b.key.s1_null;
            return a.key.s1 < b.key.s1;
        });
    } else {
        std::sort(rows.begin(), rows.end(), [](const FinalRow &a, const FinalRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.key.ivmask != b.key.ivmask) return a.key.ivmask > b.key.ivmask;
            for (int i = 0; i < 3; ++i) {
                if (a.key.ik[i] != b.key.ik[i]) return a.key.ik[i] < b.key.ik[i];
            }
            if (a.key.s0_null != b.key.s0_null) return a.key.s0_null < b.key.s0_null;
            if (!a.key.s0_null && a.key.s0 != b.key.s0) return a.key.s0 < b.key.s0;
            if (a.key.s1_null != b.key.s1_null) return a.key.s1_null < b.key.s1_null;
            return a.key.s1 < b.key.s1;
        });
    }

    const size_t begin = static_cast<size_t>(spec->offset);
    if (begin >= rows.size()) return 0;
    const size_t end = std::min<size_t>(rows.size(), begin + static_cast<size_t>(spec->limit));
    for (size_t i = begin; i < end; ++i) {
        const auto &r = rows[i];
        const uint8_t *p0 = (!r.key.s0_null && !r.key.s0.empty())
                                ? reinterpret_cast<const uint8_t *>(r.key.s0.data())
                                : nullptr;
        const uint32_t l0 = r.key.s0_null ? 0u : static_cast<uint32_t>(r.key.s0.size());
        const uint8_t *p1 = (!r.key.s1_null && !r.key.s1.empty())
                                ? reinterpret_cast<const uint8_t *>(r.key.s1.data())
                                : nullptr;
        const uint32_t l1 = r.key.s1_null ? 0u : static_cast<uint32_t>(r.key.s1.size());
        if (emit(user_ctx, r.key.ik, r.key.ivmask, p0, l0, r.key.s0_null ? 1 : 0, p1, l1,
                 r.key.s1_null ? 1 : 0, r.count) != 0) {
            return -1;
        }
    }
    return 0;
}

} // namespace

// ============================================================================
// Public Internal Entry Points
// ============================================================================

int32_t StoreHasSparseRg(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                         uint32_t rg_idx) {
    auto slice = Store().FindSparseRg(SparseRgKey{table_hash, row_count, col_idx, rg_idx});
    return slice ? static_cast<int32_t>(slice->layout) : static_cast<int32_t>(COL_ABSENT);
}

int StoreUploadSparseRgVarchar(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                               uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                               const TqexVarcharNativeSegInput *segs, uint32_t num_segs,
                               int32_t has_null) {
    if (!segs || num_segs == 0u || rg_count == 0u) return -1;
    SparseRgKey rkey{table_hash, row_count, col_idx, rg_idx};
    SparseRgUploadFlightGuard flight(rkey);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    const TqexVarcharNativeSegInput *use_segs = segs;
    std::vector<TqexVarcharNativeSegInput> norm_segs;
    if (rg_start > 0ULL && segs[0].row_start == rg_start) {
        norm_segs.assign(segs, segs + num_segs);
        for (uint32_t s = 0u; s < num_segs; ++s) {
            if (norm_segs[s].row_start < rg_start) return -1;
            norm_segs[s].row_start -= rg_start;
        }
        use_segs = norm_segs.data();
    }

    uint64_t comp_segs = 0ULL;
    auto col = BuildVarcharNativeCompCol(use_segs, num_segs, static_cast<uint64_t>(rg_count),
                                         has_null, comp_segs);
    if (!col) return -1;

    auto slice = std::make_shared<GpuSparseRgSlice>();
    slice->layout = COL_VARCHAR_NATIVE_COMP;
    slice->rg_start = rg_start;
    slice->rg_count = rg_count;
    slice->vram_bytes = col->vram_bytes;
    slice->vnative = std::move(col);
    Store().InsertSparseRg(rkey, std::move(slice), comp_segs);
    flight.MarkSuccess();
    return 0;
}

std::shared_ptr<GpuFixedCompCol> BuildTzdbFixedCompCol(
    const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *src_buf,
    size_t src_total_bytes, uint64_t total_rows, int32_t has_null, int32_t col_type,
    uint64_t allowed_base_row);

std::shared_ptr<GpuVarcharNativeCompCol> BuildTzdbVarcharNativeCompCol(
    const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *src_buf,
    size_t src_total_bytes, uint64_t total_rows, int32_t has_null, bool attach_hash_idx,
    uint64_t &compressed_segs_out, uint64_t allowed_base_row);

int StoreUploadTzdbFixedSparseRg(ColKey key, uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                                 const ::TzdbFixedDecodeChunkDesc *chunk, const uint8_t *src_buf,
                                 size_t src_total_bytes, int32_t has_null, int32_t col_type) {
    if (!chunk || rg_count == 0u || chunk->row_count != rg_count) return -1;
    SparseRgKey rkey{key.table_hash, key.row_count, key.col_idx, rg_idx};
    SparseRgUploadFlightGuard flight(rkey);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    ::TzdbFixedDecodeChunkDesc norm_chunk = *chunk;
    if (norm_chunk.dst_row_offset != 0ULL && norm_chunk.dst_row_offset != rg_start) {
        return -1;
    }
    norm_chunk.dst_row_offset = 0ULL;

    auto col = BuildTzdbFixedCompCol(&norm_chunk, 1u, src_buf, src_total_bytes,
                                     static_cast<uint64_t>(rg_count), has_null, col_type,
                                     rg_start);
    if (!col) return -1;

    const uint64_t segs_delta = static_cast<uint64_t>(col->num_segs);
    auto slice = std::make_shared<GpuSparseRgSlice>();
    slice->layout = COL_FIXED_COMP;
    slice->rg_start = rg_start;
    slice->rg_count = rg_count;
    slice->vram_bytes = col->vram_bytes;
    slice->fixed_comp = std::move(col);
    Store().InsertSparseRg(rkey, std::move(slice), segs_delta);
    flight.MarkSuccess();
    return 0;
}

int StoreUploadTzdbVarcharSparseRg(ColKey key, uint32_t rg_idx, uint64_t rg_start,
                                   uint32_t rg_count, const ::TzdbVarcharDecodeChunkDesc *chunk,
                                   const uint8_t *src_buf, size_t src_total_bytes,
                                   int32_t has_null) {
    if (!chunk || rg_count == 0u || chunk->row_count != rg_count) return -1;
    SparseRgKey rkey{key.table_hash, key.row_count, key.col_idx, rg_idx};
    SparseRgUploadFlightGuard flight(rkey);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    ::TzdbVarcharDecodeChunkDesc norm_chunk = *chunk;
    if (norm_chunk.row_start != 0ULL && norm_chunk.row_start != rg_start) {
        return -1;
    }
    norm_chunk.row_start = 0ULL;

    uint64_t comp_segs = 0ULL;
    auto col = BuildTzdbVarcharNativeCompCol(&norm_chunk, 1u, src_buf, src_total_bytes,
                                             static_cast<uint64_t>(rg_count), has_null,
                                             /*attach_hash_idx=*/false, comp_segs, rg_start);
    if (!col) return -1;

    auto slice = std::make_shared<GpuSparseRgSlice>();
    slice->layout = COL_VARCHAR_NATIVE_COMP;
    slice->rg_start = rg_start;
    slice->rg_count = rg_count;
    slice->vram_bytes = col->vram_bytes;
    slice->vnative = std::move(col);
    Store().InsertSparseRg(rkey, std::move(slice), comp_segs);
    flight.MarkSuccess();
    return 0;
}

// ============================================================================
// 1. Unified Batched Multi-RG Selective Grouped Operator (V2 + Legacy V1)
// ============================================================================
int ResSparseSelectiveGroupedV2(const ResSelectiveGroupSpecV2 *spec_v2,
                                const uint32_t *rg_ids, uint32_t num_rgs,
                                ResSelectiveGroupEmitFn emit, void *user_ctx) {
    if (!spec_v2 || !emit) return -1;
    ResSelectiveGroupSpecV2 norm = *spec_v2;
    if (norm.num_case_preds == 0u && norm.base.has_case_str0 != 0) {
        norm.num_case_preds = 2u;
        norm.case_preds[0] = ResFixedPred{};
        norm.case_preds[0].col_idx = norm.base.case_col0;
        norm.case_preds[0].op = RP_EQ;
        norm.case_preds[0].in_count = 1;
        norm.case_preds[0].vals[0] = norm.base.case_val0;
        norm.case_preds[1] = ResFixedPred{};
        norm.case_preds[1].col_idx = norm.base.case_col1;
        norm.case_preds[1].op = RP_EQ;
        norm.case_preds[1].in_count = 1;
        norm.case_preds[1].vals[0] = norm.base.case_val1;
        norm.case_else_len = 0u;
    }
    const ResSelectiveGroupSpec *spec = &norm.base;
    if (!spec->row_count || spec->row_count > (1ULL << 30)) return -1;
    if (spec->num_preds > 8u || spec->num_int_keys > 3u || spec->num_str_keys > 2u ||
        (spec->num_int_keys + spec->num_str_keys) == 0u) {
        return 1;
    }
    if (norm.num_case_preds > 4u || norm.case_else_len > 256u) return 1;
    if (norm.num_case_preds > 0u && spec->num_str_keys == 0u) return 1;
    for (uint32_t p = 0u; p < norm.num_case_preds; ++p) {
        if (norm.case_preds[p].op < RP_EQ || norm.case_preds[p].op > RP_GE) return 1;
    }
    if (spec->order_by_key0_asc && spec->num_int_keys == 0u) return 1;
    if (spec->limit == 0u || num_rgs == 0u) return 0;
    if (!rg_ids) return -1;

    std::vector<uint32_t> probe_cols;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) probe_cols.push_back(spec->preds[p].col_idx);
    if (spec->nonempty_str_col_idx != kNoCol) probe_cols.push_back(spec->nonempty_str_col_idx);
    for (uint32_t k = 0u; k < spec->num_int_keys; ++k) probe_cols.push_back(spec->int_key_col_idx[k]);
    for (uint32_t k = 0u; k < spec->num_str_keys; ++k) probe_cols.push_back(spec->str_key_col_idx[k]);
    for (uint32_t p = 0u; p < norm.num_case_preds; ++p) {
        probe_cols.push_back(norm.case_preds[p].col_idx);
    }

    RgBatchResolver res(spec->table_hash, spec->row_count);
    std::vector<uint64_t> rg_starts(num_rgs, 0ULL);
    std::vector<uint32_t> rg_counts(num_rgs, 0u);
    std::vector<uint64_t> rg_prefix(num_rgs + 1u, 0ULL);
    for (uint32_t r = 0u; r < num_rgs; ++r) {
        if (!res.ResolveRgBounds(rg_ids[r], probe_cols, rg_starts[r], rg_counts[r])) return 1;
        rg_prefix[r + 1u] = rg_prefix[r] + static_cast<uint64_t>(rg_counts[r]);
    }
    const uint64_t total_rows = rg_prefix[num_rgs];
    if (total_rows == 0ULL) return 0;

    // Estimate fixed unpack scratch across all surviving RGs (deduplicating repeated fixed cols).
    std::vector<uint32_t> unique_fixed_cols;
    unique_fixed_cols.reserve(spec->num_preds + spec->num_int_keys + norm.num_case_preds);
    for (uint32_t p = 0u; p < spec->num_preds; ++p) {
        unique_fixed_cols.push_back(spec->preds[p].col_idx);
    }
    for (uint32_t k = 0u; k < spec->num_int_keys; ++k) {
        unique_fixed_cols.push_back(spec->int_key_col_idx[k]);
    }
    for (uint32_t p = 0u; p < norm.num_case_preds; ++p) {
        unique_fixed_cols.push_back(norm.case_preds[p].col_idx);
    }
    std::sort(unique_fixed_cols.begin(), unique_fixed_cols.end());
    unique_fixed_cols.erase(std::unique(unique_fixed_cols.begin(), unique_fixed_cols.end()),
                            unique_fixed_cols.end());

    size_t total_unpack_bytes = 0u;
    for (uint32_t r = 0u; r < num_rgs; ++r) {
        const uint32_t rg_idx = rg_ids[r];
        const uint32_t rc_r = rg_counts[r];
        for (uint32_t cid : unique_fixed_cols) {
            total_unpack_bytes += res.EstimateFixedUnpackBytes(cid, rg_idx, rc_r);
        }
    }

    const auto sel_lane =
        (total_rows <= 131072ULL && total_unpack_bytes <= (8ULL << 20))
            ? tqex_arena_pool::ExecLane::FAST
            : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(sel_lane, 0u);
    if (!sc) return 1;

    // If total rows or unpack footprint is huge, fall back cleanly to per-RG merge.
    if (total_rows > kSparseBatchMaxRows || total_unpack_bytes > (256ULL << 20)) {
        return ResSparseSelectiveGroupedFallback(&norm, rg_ids, num_rgs, rg_starts, rg_counts, res,
                                                 sc, emit, user_ctx);
    }

    const uint32_t case_else_len = (norm.num_case_preds > 0u) ? norm.case_else_len : 0u;
    const uint64_t case_else_hash =
        ComputeCaseElseHash64Host(norm.case_else_bytes, case_else_len);
    const uint64_t case_else_pfx =
        ComputeCaseElsePfxHost(norm.case_else_bytes, case_else_len);
    const size_t case_else_alloc =
        (case_else_len > 0u) ? Align256(static_cast<size_t>(case_else_len)) : 0u;

    const uint32_t surv_cap =
        static_cast<uint32_t>(std::min<uint64_t>(total_rows, 1ULL << 23)); // up to 8M survivors
    const size_t max_gcap = 1u << 22; // up to 4M slots (64 MiB) -> >= 2M unique groups
    const size_t desc_bytes =
        Align256(static_cast<size_t>(num_rgs + 1u) * sizeof(uint64_t)) +
        Align256(static_cast<size_t>(num_rgs) * sizeof(SparseSelRgFiltDev)) +
        Align256(static_cast<size_t>(num_rgs) * sizeof(SparseSelKeyPack)) +
        Align256(static_cast<size_t>(num_rgs) * sizeof(SparseStrDev)) * 2u +
        Align256(static_cast<size_t>(num_rgs) * 16u * sizeof(SparseUnpackJobDev)) +
        case_else_alloc;
    const size_t surv_bytes = Align256(static_cast<size_t>(surv_cap) * sizeof(uint32_t)) * 2u;
    const size_t tail_reserve = (6ULL << 20); // headroom for packed string gather at tail
    const size_t need =
        total_unpack_bytes + desc_bytes + surv_bytes +
        Align256(max_gcap * sizeof(SparseGroupSlot)) +
        Align256(static_cast<size_t>(kSparseSelMaxDirectCands) * sizeof(BatchedSelCand)) +
        tail_reserve + 65536u;

    if (!sc.Ensure(need)) {
        return ResSparseSelectiveGroupedFallback(&norm, rg_ids, num_rgs, rg_starts, rg_counts, res,
                                                 sc, emit, user_ctx);
    }

    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap() - tail_reserve);

    uint64_t *d_rg_prefix = ba.Alloc<uint64_t>(num_rgs + 1u);
    SparseSelRgFiltDev *d_rg_filts = ba.Alloc<SparseSelRgFiltDev>(num_rgs);
    SparseSelKeyPack *d_rg_keys = ba.Alloc<SparseSelKeyPack>(num_rgs);
    SparseStrDev *d_rg_s0 =
        (spec->num_str_keys >= 1u) ? ba.Alloc<SparseStrDev>(num_rgs) : nullptr;
    SparseStrDev *d_rg_s1 =
        (spec->num_str_keys >= 2u) ? ba.Alloc<SparseStrDev>(num_rgs) : nullptr;
    uint32_t *d_surv_rg = ba.Alloc<uint32_t>(surv_cap);
    uint32_t *d_surv_lr = ba.Alloc<uint32_t>(surv_cap);
    uint32_t *d_meta = ba.Alloc<uint32_t>(72u);
    uint8_t *d_case_else = (case_else_len > 0u) ? ba.Alloc<uint8_t>(case_else_len) : nullptr;
    if (!d_rg_prefix || !d_rg_filts || !d_rg_keys || !d_surv_rg || !d_surv_lr || !d_meta ||
        (spec->num_str_keys >= 1u && !d_rg_s0) || (spec->num_str_keys >= 2u && !d_rg_s1) ||
        (case_else_len > 0u && !d_case_else)) {
        return 1;
    }

    std::vector<SparseSelRgFiltDev> h_filts(num_rgs);
    std::vector<SparseSelKeyPack> h_keys(num_rgs);
    std::vector<SparseStrDev> h_s0(spec->num_str_keys >= 1u ? num_rgs : 0u);
    std::vector<SparseStrDev> h_s1(spec->num_str_keys >= 2u ? num_rgs : 0u);

    // Bind all RGs asynchronously on `stream` (ZERO intermediate syncs!).
    for (uint32_t r = 0u; r < num_rgs; ++r) {
        const uint32_t rg_idx = rg_ids[r];
        const uint64_t rg_start = rg_starts[r];
        const uint32_t rg_count = rg_counts[r];

        SparseSelRgFiltDev &hf = h_filts[r];
        hf.num_preds = spec->num_preds;
        for (uint32_t p = 0u; p < spec->num_preds; ++p) {
            SparseFixedDev fv{};
            if (!res.BindFixed(spec->preds[p].col_idx, rg_idx, rg_start, rg_count, ba, stream, fv)) {
                return 1;
            }
            hf.preds[p].d_data = fv.d_data;
            hf.preds[p].d_valid = fv.d_valid;
            hf.preds[p].width = fv.width;
            hf.preds[p].op = spec->preds[p].op;
            hf.preds[p].in_count = spec->preds[p].in_count;
            for (int k = 0; k < 8; ++k) hf.preds[p].vals[k] = spec->preds[p].vals[k];
        }
        if (spec->nonempty_str_col_idx != kNoCol &&
            !res.BindStr(spec->nonempty_str_col_idx, rg_idx, rg_start, rg_count, hf.ne_col)) {
            return 1;
        }

        SparseSelKeyPack &hkp = h_keys[r];
        hkp.num_int_keys = spec->num_int_keys;
        for (uint32_t k = 0u; k < spec->num_int_keys; ++k) {
            if (!res.BindFixed(spec->int_key_col_idx[k], rg_idx, rg_start, rg_count, ba, stream,
                               hkp.int_cols[k])) {
                return 1;
            }
            hkp.int_tr[k] = spec->int_key_transform[k];
        }
        hkp.num_str_keys = spec->num_str_keys;
        for (uint32_t k = 0u; k < spec->num_str_keys; ++k) {
            if (!res.BindStr(spec->str_key_col_idx[k], rg_idx, rg_start, rg_count,
                             hkp.str_cols[k])) {
                return 1;
            }
        }
        if (spec->num_str_keys >= 1u) h_s0[r] = hkp.str_cols[0];
        if (spec->num_str_keys >= 2u) h_s1[r] = hkp.str_cols[1];

        hkp.num_case_preds = norm.num_case_preds;
        hkp.case_else_len = case_else_len;
        hkp.d_case_else = d_case_else;
        hkp.case_else_hash = case_else_hash;
        hkp.case_else_pfx = case_else_pfx;
        for (uint32_t p = 0u; p < norm.num_case_preds; ++p) {
            SparseFixedDev fv{};
            if (!res.BindFixed(norm.case_preds[p].col_idx, rg_idx, rg_start, rg_count, ba, stream,
                               fv)) {
                return 1;
            }
            hkp.case_preds[p].d_data = fv.d_data;
            hkp.case_preds[p].d_valid = fv.d_valid;
            hkp.case_preds[p].val = norm.case_preds[p].vals[0];
            hkp.case_preds[p].op = norm.case_preds[p].op;
            hkp.case_preds[p].width = fv.width;
        }
    }
    if (!res.FlushPendingUnpacks(ba, stream)) return -1;

    // Upload all RG descriptors asynchronously on stream.
    if (hipMemcpyAsync(d_rg_prefix, rg_prefix.data(),
                       static_cast<size_t>(num_rgs + 1u) * sizeof(uint64_t), hipMemcpyHostToDevice,
                       stream) != hipSuccess ||
        hipMemcpyAsync(d_rg_filts, h_filts.data(),
                       static_cast<size_t>(num_rgs) * sizeof(SparseSelRgFiltDev),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_rg_keys, h_keys.data(),
                       static_cast<size_t>(num_rgs) * sizeof(SparseSelKeyPack),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        (spec->num_str_keys >= 1u &&
         hipMemcpyAsync(d_rg_s0, h_s0.data(), static_cast<size_t>(num_rgs) * sizeof(SparseStrDev),
                        hipMemcpyHostToDevice, stream) != hipSuccess) ||
        (spec->num_str_keys >= 2u &&
         hipMemcpyAsync(d_rg_s1, h_s1.data(), static_cast<size_t>(num_rgs) * sizeof(SparseStrDev),
                        hipMemcpyHostToDevice, stream) != hipSuccess) ||
        (case_else_len > 0u &&
         hipMemcpyAsync(d_case_else, norm.case_else_bytes, case_else_len,
                        hipMemcpyHostToDevice, stream) != hipSuccess) ||
        hipMemsetAsync(d_meta, 0, 72u * sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    uint32_t *d_hist = d_meta;        // [0..63]
    uint32_t *d_surv_cnt = d_meta + 64;
    uint32_t *d_surv_ovf = d_meta + 65;
    uint32_t *d_retry = d_meta + 66;
    uint32_t *d_ng = d_meta + 67;
    uint32_t *d_cand_cnt = d_meta + 68;
    uint32_t *d_ge_cnt = d_meta + 69;

    // Pass 1: ONE batched filter+compact across all num_rgs -> Sync #1
    const unsigned fgrid = PersistentGridBlocksSparse(total_rows, 4u);
    BatchedSelFilterCompactKernel<<<fgrid, 256, 0, stream>>>(
        d_rg_filts, d_rg_prefix, num_rgs, total_rows, surv_cap, d_surv_rg, d_surv_lr, d_surv_cnt,
        d_surv_ovf);

    uint32_t *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_meta, d_surv_cnt, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t surv_cnt = h_meta[0];
    if (h_meta[1] != 0u || surv_cnt > surv_cap) {
        return ResSparseSelectiveGroupedFallback(&norm, rg_ids, num_rgs, rg_starts, rg_counts, res,
                                                 sc, emit, user_ctx);
    }
    if (surv_cnt == 0u) return 0;

    // Pass 2: ONE unified GPU hash-table aggregation + histogram across all surviving rows -> Sync #2
    uint32_t gcap = 256u;
    while (gcap < static_cast<uint64_t>(surv_cnt) * 2ULL && gcap < static_cast<uint32_t>(max_gcap)) {
        gcap <<= 1u;
    }
    uint8_t *const saved_ba = ba.cur;
    SparseGroupSlot *d_gt = nullptr;
    uint32_t h_hist[64]{};
    uint32_t h_ng = 0u;
    bool grouped_ok = false;

    for (int attempt = 0; attempt < 2; ++attempt) {
        ba.cur = saved_ba;
        d_gt = ba.Alloc<SparseGroupSlot>(gcap);
        if (!d_gt) break;
        if (hipMemsetAsync(d_gt, 0, static_cast<size_t>(gcap) * sizeof(SparseGroupSlot), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, 2u * sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        BatchedSelGroupInsertKernel<<<PersistentGridBlocksSparse(surv_cnt, 8u), 256, 0, stream>>>(
            d_rg_keys, d_surv_rg, d_surv_lr, surv_cnt, d_gt, gcap - 1u, d_retry);
        BatchedSlotHistKernel<<<PersistentGridBlocksSparse(gcap, 4u), 256, 0, stream>>>(
            d_gt, gcap, d_hist, d_ng);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta, d_meta, 68u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_meta[66] == 0u) {
            std::memcpy(h_hist, h_meta, sizeof(h_hist));
            h_ng = h_meta[67];
            grouped_ok = true;
            break;
        }
        if (gcap >= static_cast<uint32_t>(max_gcap)) break;
        gcap <<= 1u;
    }

    if (!grouped_ok) {
        return ResSparseSelectiveGroupedFallback(&norm, rg_ids, num_rgs, rg_starts, rg_counts, res,
                                                 sc, emit, user_ctx);
    }
    if (h_ng == 0u) return 0;

    const uint64_t window64 = static_cast<uint64_t>(spec->offset) + static_cast<uint64_t>(spec->limit);
    if (static_cast<uint64_t>(spec->offset) >= static_cast<uint64_t>(h_ng)) return 0;
    const uint32_t window = static_cast<uint32_t>(std::min<uint64_t>(window64, h_ng));

    // Pass 3: Select compact candidates on GPU (no full strings!) -> Sync #3
    const unsigned hgrid = PersistentGridBlocksSparse(gcap, 4u);
    uint64_t collect_min = 1ULL;
    uint32_t est_collect = h_ng;

    if (!spec->order_by_key0_asc && h_ng > 4096u) {
        uint64_t cum = 0ULL;
        int cutoff_bin = 0;
        for (int b = 63; b >= 0; --b) {
            cum += h_hist[b];
            if (cum >= window) {
                cutoff_bin = b;
                break;
            }
        }
        collect_min = 1ULL << cutoff_bin;
        est_collect = static_cast<uint32_t>(std::min<uint64_t>(cum, h_ng));

        // If cutoff_bin is wide and holds many candidates, binary search exact count threshold T.
        if (est_collect > std::max<uint32_t>(window * 4u, 65536u) && cutoff_bin >= 1) {
            uint64_t lo = 1ULL << cutoff_bin;
            uint64_t hi = (cutoff_bin == 63) ? UINT64_MAX : ((1ULL << (cutoff_bin + 1)) - 1ULL);
            uint64_t best_t = lo;
            uint32_t best_cnt = est_collect;
            for (int iter = 0; iter < 16 && lo < hi; ++iter) {
                const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1u);
                if (hipMemsetAsync(d_ge_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
                BatchedSlotCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, mid, d_ge_cnt);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_meta, d_ge_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (h_meta[0] >= window) {
                    best_t = mid;
                    best_cnt = h_meta[0];
                    lo = mid;
                } else {
                    hi = mid - 1ULL;
                }
            }
            collect_min = best_t;
            est_collect = best_cnt;
        }
    }

    if (est_collect > kSparseSelMaxDirectCands) {
        return ResSparseSelectiveGroupedFallback(&norm, rg_ids, num_rgs, rg_starts, rg_counts, res,
                                                 sc, emit, user_ctx);
    }

    const uint32_t collect_cap = std::max<uint32_t>(est_collect, 256u);
    BatchedSelCand *d_cands = ba.Alloc<BatchedSelCand>(collect_cap);
    if (!d_cands) {
        return ResSparseSelectiveGroupedFallback(&norm, rg_ids, num_rgs, rg_starts, rg_counts, res,
                                                 sc, emit, user_ctx);
    }
    if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    BatchedSelCollectKernel<<<hgrid, 256, 0, stream>>>(
        d_gt, gcap, d_rg_keys, d_surv_rg, d_surv_lr, collect_min, UINT64_MAX, d_cands, collect_cap,
        d_cand_cnt);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_meta, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t cand_cnt = h_meta[0];
    if (cand_cnt == 0u || cand_cnt > collect_cap) {
        return (cand_cnt == 0u) ? 0
                                : ResSparseSelectiveGroupedFallback(&norm, rg_ids, num_rgs,
                                                                    rg_starts, rg_counts, res, sc,
                                                                    emit, user_ctx);
    }

    std::vector<BatchedSelCand> h_cands(cand_cnt);
    const size_t cands_bytes = static_cast<size_t>(cand_cnt) * sizeof(BatchedSelCand);
    if (cands_bytes <= sc.h_meta_cap()) {
        if (hipMemcpyAsync(sc.h_meta(), d_cands, cands_bytes, hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        std::memcpy(h_cands.data(), sc.h_meta(), cands_bytes);
    } else {
        if (hipMemcpyAsync(h_cands.data(), d_cands, cands_bytes, hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }

    const size_t begin = static_cast<size_t>(spec->offset);
    if (begin >= cand_cnt) return 0;
    const size_t end = std::min<size_t>(cand_cnt, begin + static_cast<size_t>(spec->limit));

    auto pfx_cmp_three = [&](const BatchedSelCand &a, const BatchedSelCand &b) -> int {
        if (spec->order_by_key0_asc) {
            const uint8_t va = a.ivmask & 1u, vb = b.ivmask & 1u;
            if (va != vb) return (va > vb) ? -1 : 1; // NULLS LAST
            if (va && a.ik[0] != b.ik[0]) return (a.ik[0] < b.ik[0]) ? -1 : 1;
            if (a.ivmask != b.ivmask) return (a.ivmask > b.ivmask) ? -1 : 1;
            for (int i = 1; i < 3; ++i) {
                if (a.ik[i] != b.ik[i]) return (a.ik[i] < b.ik[i]) ? -1 : 1;
            }
        } else {
            if (a.count != b.count) return (a.count > b.count) ? -1 : 1;
            if (a.ivmask != b.ivmask) return (a.ivmask > b.ivmask) ? -1 : 1;
            for (int i = 0; i < 3; ++i) {
                if (a.ik[i] != b.ik[i]) return (a.ik[i] < b.ik[i]) ? -1 : 1;
            }
        }
        if (spec->num_str_keys >= 1u) {
            if (a.s0_null != b.s0_null) return (a.s0_null < b.s0_null) ? -1 : 1;
            if (!a.s0_null && a.s0_pfx != b.s0_pfx) return (a.s0_pfx < b.s0_pfx) ? -1 : 1;
        }
        return 0;
    };
    auto pfx_less = [&](const BatchedSelCand &a, const BatchedSelCand &b) {
        return pfx_cmp_three(a, b) < 0;
    };

    // Fast path when no string keys: sort only [begin..end) via nth_element and emit directly!
    if (spec->num_str_keys == 0u) {
        if (begin > 0u) {
            std::nth_element(h_cands.begin(), h_cands.begin() + begin, h_cands.end(), pfx_less);
        }
        if (end < cand_cnt) {
            std::nth_element(h_cands.begin() + begin, h_cands.begin() + end, h_cands.end(),
                             pfx_less);
        }
        std::sort(h_cands.begin() + begin, h_cands.begin() + end, pfx_less);
        for (size_t i = begin; i < end; ++i) {
            const auto &c = h_cands[i];
            if (emit(user_ctx, c.ik, c.ivmask, nullptr, 0u, 0, nullptr, 0u, 0, c.count) != 0) {
                return -1;
            }
        }
        return 0;
    }

    // String keys present: isolate exact prefix-tie envelope [tie_lo, tie_hi) around [begin, end).
    if (begin > 0u) {
        std::nth_element(h_cands.begin(), h_cands.begin() + begin, h_cands.end(), pfx_less);
    }
    const BatchedSelCand pivot_lo = h_cands[begin];
    if (end - 1u > begin || (begin == 0u && cand_cnt > 1u)) {
        std::nth_element(h_cands.begin() + begin, h_cands.begin() + (end - 1u), h_cands.end(),
                         pfx_less);
    }
    const BatchedSelCand pivot_hi = h_cands[end - 1u];

    size_t tie_lo = begin;
    for (size_t i = begin; i > 0u; --i) {
        if (pfx_cmp_three(h_cands[i - 1u], pivot_lo) == 0) {
            --tie_lo;
            if (i - 1u != tie_lo) std::swap(h_cands[i - 1u], h_cands[tie_lo]);
        }
    }
    size_t tie_hi = end;
    for (size_t i = end; i < cand_cnt; ++i) {
        if (pfx_cmp_three(h_cands[i], pivot_hi) == 0) {
            if (i != tie_hi) std::swap(h_cands[i], h_cands[tie_hi]);
            ++tie_hi;
        }
    }

    // Fetch full strings ONLY for [tie_lo .. tie_hi) in ONE batched multi-RG GPU gather!
    const uint32_t fetch_n = static_cast<uint32_t>(tie_hi - tie_lo);
    std::vector<uint32_t> f_rgs(fetch_n), f_lrs(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) {
        f_rgs[i] = h_cands[tie_lo + i].owner_rg;
        f_lrs[i] = h_cands[tie_lo + i].owner_lr;
    }

    std::vector<std::string> s0_strs, s1_strs;
    std::vector<uint8_t> s0_nulls, s1_nulls;
    if (spec->num_str_keys >= 1u) {
        // Only fetch str0 for rows where cact != 0; inactive CASE rows evaluate to case_else_bytes.
        if (norm.num_case_preds > 0u) {
            std::vector<uint32_t> a_idx, a_rgs, a_lrs;
            a_idx.reserve(fetch_n);
            a_rgs.reserve(fetch_n);
            a_lrs.reserve(fetch_n);
            for (uint32_t i = 0u; i < fetch_n; ++i) {
                if (h_cands[tie_lo + i].cact != 0u) {
                    a_idx.push_back(i);
                    a_rgs.push_back(f_rgs[i]);
                    a_lrs.push_back(f_lrs[i]);
                }
            }
            const std::string case_else_str(
                reinterpret_cast<const char *>(norm.case_else_bytes), case_else_len);
            s0_strs.assign(fetch_n, case_else_str);
            s0_nulls.assign(fetch_n, 0u);
            if (!a_idx.empty()) {
                std::vector<std::string> tmp_s;
                std::vector<uint8_t> tmp_n;
                if (!FetchBatchSparseStrings(d_rg_s0, a_rgs.data(), a_lrs.data(),
                                             static_cast<uint32_t>(a_idx.size()), sc, tmp_s,
                                             tmp_n)) {
                    return -1;
                }
                for (size_t j = 0u; j < a_idx.size(); ++j) {
                    s0_strs[a_idx[j]] = std::move(tmp_s[j]);
                    s0_nulls[a_idx[j]] = tmp_n[j];
                }
            }
        } else {
            if (!FetchBatchSparseStrings(d_rg_s0, f_rgs.data(), f_lrs.data(), fetch_n, sc, s0_strs,
                                         s0_nulls)) {
                return -1;
            }
        }
    }
    if (spec->num_str_keys >= 2u) {
        if (!FetchBatchSparseStrings(d_rg_s1, f_rgs.data(), f_lrs.data(), fetch_n, sc, s1_strs,
                                     s1_nulls)) {
            return -1;
        }
    }

    std::vector<uint32_t> perm(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) perm[i] = i;
    std::sort(perm.begin(), perm.end(), [&](uint32_t ia, uint32_t ib) {
        const auto &a = h_cands[tie_lo + ia];
        const auto &b = h_cands[tie_lo + ib];
        if (spec->order_by_key0_asc) {
            const uint8_t va = a.ivmask & 1u, vb = b.ivmask & 1u;
            if (va != vb) return va > vb;
            if (va && a.ik[0] != b.ik[0]) return a.ik[0] < b.ik[0];
            if (a.ivmask != b.ivmask) return a.ivmask > b.ivmask;
            for (int k = 1; k < 3; ++k) {
                if (a.ik[k] != b.ik[k]) return a.ik[k] < b.ik[k];
            }
        } else {
            if (a.count != b.count) return a.count > b.count;
            if (a.ivmask != b.ivmask) return a.ivmask > b.ivmask;
            for (int k = 0; k < 3; ++k) {
                if (a.ik[k] != b.ik[k]) return a.ik[k] < b.ik[k];
            }
        }
        if (spec->num_str_keys >= 1u) {
            const uint8_t na = s0_nulls[ia] ? 1u : 0u;
            const uint8_t nb = s0_nulls[ib] ? 1u : 0u;
            if (na != nb) return na < nb;
            if (!na && s0_strs[ia] != s0_strs[ib]) return s0_strs[ia] < s0_strs[ib];
        }
        if (spec->num_str_keys >= 2u) {
            const uint8_t na = s1_nulls[ia] ? 1u : 0u;
            const uint8_t nb = s1_nulls[ib] ? 1u : 0u;
            if (na != nb) return na < nb;
            if (!na && s1_strs[ia] != s1_strs[ib]) return s1_strs[ia] < s1_strs[ib];
        }
        return false;
    });

    const size_t rel_begin = begin - tie_lo;
    const size_t rel_end = end - tie_lo;
    for (size_t i = rel_begin; i < rel_end; ++i) {
        const uint32_t idx = perm[i];
        const auto &c = h_cands[tie_lo + idx];
        const uint8_t *p0 = nullptr;
        uint32_t l0 = 0u;
        int32_t n0 = 0;
        if (spec->num_str_keys >= 1u) {
            n0 = s0_nulls[idx] ? 1 : 0;
            if (!n0 && !s0_strs[idx].empty()) {
                p0 = reinterpret_cast<const uint8_t *>(s0_strs[idx].data());
                l0 = static_cast<uint32_t>(s0_strs[idx].size());
            }
        }
        const uint8_t *p1 = nullptr;
        uint32_t l1 = 0u;
        int32_t n1 = 0;
        if (spec->num_str_keys >= 2u) {
            n1 = s1_nulls[idx] ? 1 : 0;
            if (!n1 && !s1_strs[idx].empty()) {
                p1 = reinterpret_cast<const uint8_t *>(s1_strs[idx].data());
                l1 = static_cast<uint32_t>(s1_strs[idx].size());
            }
        }
        if (emit(user_ctx, c.ik, c.ivmask, p0, l0, n0, p1, l1, n1, c.count) != 0) return -1;
    }
    return 0;
}

int ResSparseSelectiveGrouped(const ResSelectiveGroupSpec *spec,
                              const uint32_t *rg_ids, uint32_t num_rgs,
                              ResSelectiveGroupEmitFn emit, void *user_ctx) {
    if (!spec) return -1;
    ResSelectiveGroupSpecV2 v2{};
    v2.base = *spec;
    if (spec->has_case_str0 != 0) {
        v2.num_case_preds = 2u;
        v2.case_preds[0].col_idx = spec->case_col0;
        v2.case_preds[0].op = RP_EQ;
        v2.case_preds[0].in_count = 1;
        v2.case_preds[0].vals[0] = spec->case_val0;
        v2.case_preds[1].col_idx = spec->case_col1;
        v2.case_preds[1].op = RP_EQ;
        v2.case_preds[1].in_count = 1;
        v2.case_preds[1].vals[0] = spec->case_val1;
        v2.case_else_len = 0u;
    }
    return ResSparseSelectiveGroupedV2(&v2, rg_ids, num_rgs, emit, user_ctx);
}

// ============================================================================
// 2. Unified Batched Multi-RG Contains Grouped Operator
// ============================================================================
int ResSparseContainsGrouped(const ResContainsGroupSpec *spec,
                             const uint32_t *rg_ids, uint32_t num_rgs,
                             ResContainsGroupEmitFn emit, void *user_ctx) {
    if (!spec || !emit || !spec->window || !spec->like1_lit || spec->like1_len == 0u ||
        spec->like1_len > 64u) {
        return -1;
    }
    if (spec->like2_col_idx != kNoCol &&
        (!spec->like2_lit || spec->like2_len == 0u || spec->like2_len > 64u)) {
        return -1;
    }
    if (spec->row_count == 0ULL || num_rgs == 0u) return 0;
    if (!rg_ids) return -1;

    std::vector<uint32_t> probe_cols{spec->key_str_col_idx, spec->like1_col_idx};
    if (spec->like2_col_idx != kNoCol) probe_cols.push_back(spec->like2_col_idx);
    if (spec->min0_str_col_idx != kNoCol) probe_cols.push_back(spec->min0_str_col_idx);
    if (spec->min1_str_col_idx != kNoCol) probe_cols.push_back(spec->min1_str_col_idx);
    if (spec->distinct_col_idx != kNoCol) probe_cols.push_back(spec->distinct_col_idx);

    uint64_t h_m1[256]{}, h_m2[256]{};
    BuildShiftAndMask64(spec->like1_lit, spec->like1_len, false, h_m1);
    if (spec->like2_col_idx != kNoCol) {
        BuildShiftAndMask64(spec->like2_lit, spec->like2_len, false, h_m2);
    }

    RgBatchResolver res(spec->table_hash, spec->row_count);
    std::vector<uint64_t> rg_starts(num_rgs, 0ULL);
    std::vector<uint32_t> rg_counts(num_rgs, 0u);
    std::vector<uint64_t> rg_prefix(num_rgs + 1u, 0ULL);
    for (uint32_t r = 0u; r < num_rgs; ++r) {
        if (!res.ResolveRgBounds(rg_ids[r], probe_cols, rg_starts[r], rg_counts[r])) return 1;
        rg_prefix[r + 1u] = rg_prefix[r] + static_cast<uint64_t>(rg_counts[r]);
    }
    const uint64_t total_rows = rg_prefix[num_rgs];
    if (total_rows == 0ULL) return 0;

    size_t total_unpack_bytes = 0u;
    if (spec->distinct_col_idx != kNoCol) {
        for (uint32_t r = 0u; r < num_rgs; ++r) {
            total_unpack_bytes +=
                res.EstimateFixedUnpackBytes(spec->distinct_col_idx, rg_ids[r], rg_counts[r]);
        }
    }

    if (total_rows > kSparseBatchMaxRows || total_unpack_bytes > (256ULL << 20)) return 1;

    const uint32_t surv_cap =
        static_cast<uint32_t>(std::min<uint64_t>(total_rows, 1ULL << 23)); // up to 8M survivors
    const uint32_t max_gcap = 1u << 22;                                    // up to 4M slots
    const size_t tail_reserve = (6ULL << 20);
    const size_t desc_bytes =
        Align256(static_cast<size_t>(num_rgs + 1u) * sizeof(uint64_t)) +
        Align256(static_cast<size_t>(num_rgs) * sizeof(SparseContainsRgDev)) +
        Align256(static_cast<size_t>(num_rgs) * sizeof(SparseStrDev)) * 3u +
        Align256(static_cast<size_t>(num_rgs) * 2u * sizeof(SparseUnpackJobDev)) + 8192u;
    const size_t surv_bytes = Align256(static_cast<size_t>(surv_cap) * sizeof(uint32_t)) * 3u;
    const size_t need =
        total_unpack_bytes + desc_bytes + surv_bytes +
        Align256(static_cast<size_t>(max_gcap) * sizeof(SparseGroupSlot)) +
        Align256(static_cast<size_t>(65536u) * sizeof(BatchedContainsCand)) +
        Align256(static_cast<size_t>(1u << 22) * sizeof(uint64_t)) + // inline distinct buffer
        tail_reserve + 65536u;
    const auto cg_lane = (need <= tqex_arena_pool::kFastSlotMaxResidentBytes)
                             ? tqex_arena_pool::ExecLane::FAST
                             : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(cg_lane, need);
    if (!sc) return 1;

    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap() - tail_reserve);

    uint64_t *d_m1 = ba.Alloc<uint64_t>(256u);
    uint64_t *d_m2 = ba.Alloc<uint64_t>(256u);
    uint64_t *d_rg_prefix = ba.Alloc<uint64_t>(num_rgs + 1u);
    SparseContainsRgDev *d_rgs = ba.Alloc<SparseContainsRgDev>(num_rgs);
    SparseStrDev *d_rg_kstr = ba.Alloc<SparseStrDev>(num_rgs);
    SparseStrDev *d_rg_m0str =
        (spec->min0_str_col_idx != kNoCol) ? ba.Alloc<SparseStrDev>(num_rgs) : nullptr;
    SparseStrDev *d_rg_m1str =
        (spec->min1_str_col_idx != kNoCol) ? ba.Alloc<SparseStrDev>(num_rgs) : nullptr;
    uint32_t *d_surv_rg = ba.Alloc<uint32_t>(surv_cap);
    uint32_t *d_surv_lr = ba.Alloc<uint32_t>(surv_cap);
    uint32_t *d_surv_slot = ba.Alloc<uint32_t>(surv_cap);
    uint32_t *d_meta = ba.Alloc<uint32_t>(72u);
    if (!d_m1 || !d_m2 || !d_rg_prefix || !d_rgs || !d_rg_kstr || !d_surv_rg || !d_surv_lr ||
        !d_surv_slot || !d_meta || (spec->min0_str_col_idx != kNoCol && !d_rg_m0str) ||
        (spec->min1_str_col_idx != kNoCol && !d_rg_m1str)) {
        return 1;
    }

    std::vector<SparseContainsRgDev> h_rgs(num_rgs);
    std::vector<SparseStrDev> h_kstr(num_rgs);
    std::vector<SparseStrDev> h_m0str(spec->min0_str_col_idx != kNoCol ? num_rgs : 0u);
    std::vector<SparseStrDev> h_m1str(spec->min1_str_col_idx != kNoCol ? num_rgs : 0u);

    for (uint32_t r = 0u; r < num_rgs; ++r) {
        const uint32_t rg_idx = rg_ids[r];
        const uint64_t rg_start = rg_starts[r];
        const uint32_t rg_count = rg_counts[r];
        SparseContainsRgDev &rd = h_rgs[r];
        if (!res.BindStr(spec->key_str_col_idx, rg_idx, rg_start, rg_count, rd.key_col) ||
            !res.BindStr(spec->like1_col_idx, rg_idx, rg_start, rg_count, rd.like1_col)) {
            return 1;
        }
        h_kstr[r] = rd.key_col;
        if (spec->like2_col_idx != kNoCol &&
            !res.BindStr(spec->like2_col_idx, rg_idx, rg_start, rg_count, rd.like2_col)) {
            return 1;
        }
        if (spec->min0_str_col_idx != kNoCol) {
            if (!res.BindStr(spec->min0_str_col_idx, rg_idx, rg_start, rg_count, rd.min0_col)) {
                return 1;
            }
            h_m0str[r] = rd.min0_col;
        }
        if (spec->min1_str_col_idx != kNoCol) {
            if (!res.BindStr(spec->min1_str_col_idx, rg_idx, rg_start, rg_count, rd.min1_col)) {
                return 1;
            }
            h_m1str[r] = rd.min1_col;
        }
        if (spec->distinct_col_idx != kNoCol &&
            !res.BindFixed(spec->distinct_col_idx, rg_idx, rg_start, rg_count, ba, stream,
                           rd.dist_col)) {
            return 1;
        }
    }
    if (!res.FlushPendingUnpacks(ba, stream)) return -1;

    if (hipMemcpyAsync(d_m1, h_m1, sizeof(h_m1), hipMemcpyHostToDevice, stream) != hipSuccess ||
        (spec->like2_col_idx != kNoCol &&
         hipMemcpyAsync(d_m2, h_m2, sizeof(h_m2), hipMemcpyHostToDevice, stream) != hipSuccess) ||
        hipMemcpyAsync(d_rg_prefix, rg_prefix.data(),
                       static_cast<size_t>(num_rgs + 1u) * sizeof(uint64_t), hipMemcpyHostToDevice,
                       stream) != hipSuccess ||
        hipMemcpyAsync(d_rgs, h_rgs.data(),
                       static_cast<size_t>(num_rgs) * sizeof(SparseContainsRgDev),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_rg_kstr, h_kstr.data(),
                       static_cast<size_t>(num_rgs) * sizeof(SparseStrDev), hipMemcpyHostToDevice,
                       stream) != hipSuccess ||
        (spec->min0_str_col_idx != kNoCol &&
         hipMemcpyAsync(d_rg_m0str, h_m0str.data(),
                        static_cast<size_t>(num_rgs) * sizeof(SparseStrDev), hipMemcpyHostToDevice,
                        stream) != hipSuccess) ||
        (spec->min1_str_col_idx != kNoCol &&
         hipMemcpyAsync(d_rg_m1str, h_m1str.data(),
                        static_cast<size_t>(num_rgs) * sizeof(SparseStrDev), hipMemcpyHostToDevice,
                        stream) != hipSuccess) ||
        hipMemsetAsync(d_meta, 0, 72u * sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    uint32_t *d_hist = d_meta;
    uint32_t *d_surv_cnt = d_meta + 64;
    uint32_t *d_surv_ovf = d_meta + 65;
    uint32_t *d_retry = d_meta + 66;
    uint32_t *d_ng = d_meta + 67;
    uint32_t *d_cand_cnt = d_meta + 68;
    uint32_t *d_ge_cnt = d_meta + 69;

    // Pass 1: ONE batched LIKE + non-empty filter across all num_rgs -> Sync #1
    BatchedContainsFilterCompactKernel<<<PersistentGridBlocksSparse(total_rows, 4u), 256, 0,
                                         stream>>>(
        d_rgs, d_rg_prefix, num_rgs, total_rows, spec->filter_key_nonempty ? 1 : 0, d_m1,
        static_cast<int32_t>(spec->like1_len), spec->like1_negate ? 1 : 0,
        (spec->like2_col_idx != kNoCol) ? 1 : 0, d_m2, static_cast<int32_t>(spec->like2_len),
        spec->like2_negate ? 1 : 0, surv_cap, d_surv_rg, d_surv_lr, d_surv_cnt, d_surv_ovf);

    uint32_t *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_meta, d_surv_cnt, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t surv_cnt = h_meta[0];
    if (h_meta[1] != 0u || surv_cnt > surv_cap) return 1;
    if (surv_cnt == 0u) return 0;

    // Pass 2: ONE unified GPU string hash table across all surviving rows -> Sync #2
    uint32_t gcap = 256u;
    while (gcap < static_cast<uint64_t>(surv_cnt) * 2ULL && gcap < max_gcap) gcap <<= 1u;
    uint8_t *const saved_ba = ba.cur;
    SparseGroupSlot *d_gt = nullptr;
    uint32_t h_hist[64]{};
    uint32_t h_ng = 0u;
    bool grouped_ok = false;

    for (int attempt = 0; attempt < 2; ++attempt) {
        ba.cur = saved_ba;
        d_gt = ba.Alloc<SparseGroupSlot>(gcap);
        if (!d_gt) break;
        if (hipMemsetAsync(d_gt, 0, static_cast<size_t>(gcap) * sizeof(SparseGroupSlot), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, 2u * sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        BatchedContainsGroupKernel<<<PersistentGridBlocksSparse(surv_cnt, 8u), 256, 0, stream>>>(
            d_rgs, d_surv_rg, d_surv_lr, surv_cnt, d_gt, gcap - 1u, d_surv_slot, d_retry);
        BatchedSlotHistKernel<<<PersistentGridBlocksSparse(gcap, 4u), 256, 0, stream>>>(
            d_gt, gcap, d_hist, d_ng);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta, d_meta, 68u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_meta[66] == 0u) {
            std::memcpy(h_hist, h_meta, sizeof(h_hist));
            h_ng = h_meta[67];
            grouped_ok = true;
            break;
        }
        if (gcap >= max_gcap) break;
        gcap <<= 1u;
    }
    if (!grouped_ok) return 1;
    if (h_ng == 0u) return 0;

    // Pass 3: Find exact top-window slots via histogram (no MIN/DISTINCT work on non-winners!).
    const uint32_t take = std::min<uint32_t>(spec->window, h_ng);
    const unsigned hgrid = PersistentGridBlocksSparse(gcap, 4u);
    uint64_t collect_min = 1ULL;
    uint32_t est_collect = h_ng;
    if (h_ng > 2048u) {
        uint64_t cum = 0ULL;
        int cutoff_bin = 0;
        for (int b = 63; b >= 0; --b) {
            cum += h_hist[b];
            if (cum >= take) {
                cutoff_bin = b;
                break;
            }
        }
        collect_min = 1ULL << cutoff_bin;
        est_collect = static_cast<uint32_t>(std::min<uint64_t>(cum, h_ng));
        if (est_collect > std::max<uint32_t>(take * 8u, 16384u) && cutoff_bin >= 1) {
            uint64_t lo = 1ULL << cutoff_bin;
            uint64_t hi = (cutoff_bin == 63) ? UINT64_MAX : ((1ULL << (cutoff_bin + 1)) - 1ULL);
            uint64_t best_t = lo;
            uint32_t best_cnt = est_collect;
            for (int iter = 0; iter < 16 && lo < hi; ++iter) {
                const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1u);
                if (hipMemsetAsync(d_ge_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
                BatchedSlotCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, mid, d_ge_cnt);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_meta, d_ge_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (h_meta[0] >= take) {
                    best_t = mid;
                    best_cnt = h_meta[0];
                    lo = mid;
                } else {
                    hi = mid - 1ULL;
                }
            }
            collect_min = best_t;
            est_collect = best_cnt;
        }
    }

    const uint32_t collect_cap = std::max<uint32_t>(est_collect, 256u);
    uint8_t *const post_gt_ba = ba.cur;
    BatchedContainsCand *d_cands = ba.Alloc<BatchedContainsCand>(collect_cap);
    if (!d_cands) return 1;
    if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    BatchedContainsCollectKernel<<<hgrid, 256, 0, stream>>>(
        d_gt, gcap, d_rgs, d_surv_rg, d_surv_lr, collect_min, d_cands, collect_cap, d_cand_cnt);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_meta, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t cand_cnt = h_meta[0];
    if (cand_cnt == 0u || cand_cnt > collect_cap) return (cand_cnt == 0u) ? 0 : 1;

    std::vector<BatchedContainsCand> h_cands(cand_cnt);
    const size_t cbytes = static_cast<size_t>(cand_cnt) * sizeof(BatchedContainsCand);
    if (hipMemcpyAsync(h_cands.data(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    auto cc_pfx_cmp = [](const BatchedContainsCand &a, const BatchedContainsCand &b) -> int {
        if (a.count != b.count) return (a.count > b.count) ? -1 : 1;
        if (a.k_null != b.k_null) return (a.k_null < b.k_null) ? -1 : 1;
        if (!a.k_null && a.k_pfx != b.k_pfx) return (a.k_pfx < b.k_pfx) ? -1 : 1;
        return 0;
    };
    auto cc_pfx_less = [&](const BatchedContainsCand &a, const BatchedContainsCand &b) {
        return cc_pfx_cmp(a, b) < 0;
    };
    if (take < cand_cnt) {
        std::nth_element(h_cands.begin(), h_cands.begin() + (take - 1u), h_cands.end(),
                         cc_pfx_less);
    }
    const BatchedContainsCand pivot = h_cands[take - 1u];
    uint32_t keep_n = take;
    for (uint32_t i = take; i < cand_cnt; ++i) {
        if (cc_pfx_cmp(h_cands[i], pivot) == 0) {
            if (i != keep_n) std::swap(h_cands[i], h_cands[keep_n]);
            ++keep_n;
        }
    }

    // Fetch full key strings ONLY for `keep_n` (typically 10..20) candidates!
    std::vector<uint32_t> k_rgs(keep_n), k_lrs(keep_n);
    for (uint32_t i = 0u; i < keep_n; ++i) {
        k_rgs[i] = h_cands[i].owner_rg;
        k_lrs[i] = h_cands[i].owner_lr;
    }
    std::vector<std::string> k_strs;
    std::vector<uint8_t> k_nulls;
    if (!FetchBatchSparseStrings(d_rg_kstr, k_rgs.data(), k_lrs.data(), keep_n, sc, k_strs,
                                 k_nulls)) {
        return -1;
    }
    std::vector<uint32_t> perm(keep_n);
    for (uint32_t i = 0u; i < keep_n; ++i) perm[i] = i;
    std::sort(perm.begin(), perm.end(), [&](uint32_t ia, uint32_t ib) {
        const auto &a = h_cands[ia];
        const auto &b = h_cands[ib];
        if (a.count != b.count) return a.count > b.count;
        const uint8_t na = k_nulls[ia] ? 1u : 0u;
        const uint8_t nb = k_nulls[ib] ? 1u : 0u;
        if (na != nb) return na < nb;
        return !na && (k_strs[ia] < k_strs[ib]);
    });

    // Exact `take` winners determined! Reuse scratch after d_gt for winner MIN/DISTINCT only!
    ba.cur = post_gt_ba;
    std::vector<uint32_t> win_slots(take);
    std::vector<uint64_t> win_counts(take);
    std::vector<std::string> win_keys(take);
    std::vector<uint8_t> win_knull(take);
    for (uint32_t w = 0u; w < take; ++w) {
        const uint32_t idx = perm[w];
        win_slots[w] = h_cands[idx].slot;
        win_counts[w] = h_cands[idx].count;
        win_keys[w] = std::move(k_strs[idx]);
        win_knull[w] = k_nulls[idx];
    }

    const bool use_smem_wins = (take <= 32u);
    uint32_t *d_win_slots = use_smem_wins ? ba.Alloc<uint32_t>(take) : nullptr;
    int16_t *d_slot_to_win = !use_smem_wins ? ba.Alloc<int16_t>(gcap) : nullptr;
    if ((use_smem_wins && !d_win_slots) || (!use_smem_wins && !d_slot_to_win)) return 1;
    if (use_smem_wins) {
        if (hipMemcpyAsync(d_win_slots, win_slots.data(),
                           static_cast<size_t>(take) * sizeof(uint32_t), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
    } else {
        std::vector<int16_t> h_s2w(gcap, static_cast<int16_t>(-1));
        for (uint32_t w = 0u; w < take; ++w) h_s2w[win_slots[w]] = static_cast<int16_t>(w);
        if (hipMemcpyAsync(d_slot_to_win, h_s2w.data(), static_cast<size_t>(gcap) * sizeof(int16_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
    }

    const unsigned sgrid = PersistentGridBlocksSparse(surv_cnt, 4u);
    std::vector<std::string> win_min0(take), win_min1(take);
    std::vector<uint8_t> win_min0_null(take, 1u), win_min1_null(take, 1u);

    auto compute_win_min = [&](bool is_m1) -> bool {
        uint8_t *const m_save = ba.cur;
        uint64_t *d_wmp = ba.Alloc<uint64_t>(take);
        uint32_t *d_mrg = ba.Alloc<uint32_t>(surv_cnt);
        uint32_t *d_mlr = ba.Alloc<uint32_t>(surv_cnt);
        uint32_t *d_mw = ba.Alloc<uint32_t>(surv_cnt);
        if (!d_wmp || !d_mrg || !d_mlr || !d_mw) {
            ba.cur = m_save;
            return false;
        }
        if (hipMemsetAsync(d_wmp, 0xFF, static_cast<size_t>(take) * sizeof(uint64_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
            ba.cur = m_save;
            return false;
        }
        if (!is_m1) {
            BatchedWinMinPfxKernel<false><<<sgrid, 256, 0, stream>>>(
                d_rgs, d_surv_rg, d_surv_lr, d_surv_slot, surv_cnt, d_win_slots, d_slot_to_win,
                take, d_wmp);
            BatchedWinMinGatherKernel<false><<<sgrid, 256, 0, stream>>>(
                d_rgs, d_surv_rg, d_surv_lr, d_surv_slot, surv_cnt, d_win_slots, d_slot_to_win,
                take, d_wmp, d_mrg, d_mlr, d_mw, surv_cnt, d_cand_cnt);
        } else {
            BatchedWinMinPfxKernel<true><<<sgrid, 256, 0, stream>>>(
                d_rgs, d_surv_rg, d_surv_lr, d_surv_slot, surv_cnt, d_win_slots, d_slot_to_win,
                take, d_wmp);
            BatchedWinMinGatherKernel<true><<<sgrid, 256, 0, stream>>>(
                d_rgs, d_surv_rg, d_surv_lr, d_surv_slot, surv_cnt, d_win_slots, d_slot_to_win,
                take, d_wmp, d_mrg, d_mlr, d_mw, surv_cnt, d_cand_cnt);
        }
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            ba.cur = m_save;
            return false;
        }
        const uint32_t mcnt = std::min<uint32_t>(h_meta[0], surv_cnt);
        if (mcnt == 0u) {
            ba.cur = m_save;
            return true;
        }
        std::vector<uint32_t> hmrg(mcnt), hmlr(mcnt), hmw(mcnt);
        if (hipMemcpyAsync(hmrg.data(), d_mrg, static_cast<size_t>(mcnt) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(hmlr.data(), d_mlr, static_cast<size_t>(mcnt) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(hmw.data(), d_mw, static_cast<size_t>(mcnt) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            ba.cur = m_save;
            return false;
        }
        ba.cur = m_save;
        std::vector<std::string> mstrs;
        std::vector<uint8_t> mnulls;
        SparseStrDev *d_mstr_arr = is_m1 ? d_rg_m1str : d_rg_m0str;
        if (!FetchBatchSparseStrings(d_mstr_arr, hmrg.data(), hmlr.data(), mcnt, sc, mstrs,
                                     mnulls)) {
            return false;
        }
        auto &out_s = is_m1 ? win_min1 : win_min0;
        auto &out_n = is_m1 ? win_min1_null : win_min0_null;
        for (uint32_t i = 0u; i < mcnt; ++i) {
            if (mnulls[i]) continue;
            const uint32_t w = hmw[i];
            if (w >= take) continue;
            if (out_n[w] || mstrs[i] < out_s[w]) {
                out_n[w] = 0u;
                out_s[w] = std::move(mstrs[i]);
            }
        }
        return true;
    };

    if (spec->min0_str_col_idx != kNoCol && !compute_win_min(false)) return 1;
    if (spec->min1_str_col_idx != kNoCol && !compute_win_min(true)) return 1;

    // Optional COUNT(DISTINCT fixed_col) computed on GPU ONLY for the `take` winning groups!
    std::vector<uint64_t> win_dist(take, 0ULL);
    if (spec->distinct_col_idx != kNoCol) {
        std::vector<uint32_t> h_sub_off(take), h_sub_cap(take);
        uint64_t tot_sub = 0ULL;
        for (uint32_t w = 0u; w < take; ++w) {
            const uint64_t c = std::max<uint64_t>(64ULL, (win_counts[w] * 2ULL + 63ULL) & ~63ULL);
            h_sub_off[w] = static_cast<uint32_t>(tot_sub);
            h_sub_cap[w] = static_cast<uint32_t>(c);
            tot_sub += c;
        }
        uint32_t *d_sub_off = ba.Alloc<uint32_t>(take);
        uint32_t *d_sub_cap = ba.Alloc<uint32_t>(take);
        uint64_t *d_w_dist = ba.Alloc<uint64_t>(take);
        uint32_t *d_zseen = ba.Alloc<uint32_t>(take);
        uint64_t *d_val_sets = (tot_sub <= (1ULL << 23)) ? ba.Alloc<uint64_t>(tot_sub) : nullptr;
        if (!d_sub_off || !d_sub_cap || !d_w_dist || !d_zseen || !d_val_sets) return 1;

        if (hipMemcpyAsync(d_sub_off, h_sub_off.data(),
                           static_cast<size_t>(take) * sizeof(uint32_t), hipMemcpyHostToDevice,
                           stream) != hipSuccess ||
            hipMemcpyAsync(d_sub_cap, h_sub_cap.data(),
                           static_cast<size_t>(take) * sizeof(uint32_t), hipMemcpyHostToDevice,
                           stream) != hipSuccess ||
            hipMemsetAsync(d_w_dist, 0, static_cast<size_t>(take) * sizeof(uint64_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_zseen, 0, static_cast<size_t>(take) * sizeof(uint32_t), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_val_sets, 0, static_cast<size_t>(tot_sub) * sizeof(uint64_t),
                           stream) != hipSuccess) {
            return -1;
        }
        BatchedWinInlineDistinctKernel<<<sgrid, 256, 0, stream>>>(
            d_rgs, d_surv_rg, d_surv_lr, d_surv_slot, surv_cnt, d_win_slots, d_slot_to_win,
            d_sub_off, d_sub_cap, take, d_val_sets, d_w_dist, d_zseen, d_retry);

        std::vector<uint64_t> hwdist(take, 0ULL);
        std::vector<uint32_t> hzseen(take, 0u);
        uint32_t h_dretry = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(hwdist.data(), d_w_dist, static_cast<size_t>(take) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(hzseen.data(), d_zseen, static_cast<size_t>(take) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&h_dretry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_dretry != 0u) return 1;
        for (uint32_t w = 0u; w < take; ++w) {
            win_dist[w] = hwdist[w] + (hzseen[w] ? 1ULL : 0ULL);
        }
    }

    for (uint32_t w = 0u; w < take; ++w) {
        const uint8_t *kp = (!win_knull[w] && !win_keys[w].empty())
                                ? reinterpret_cast<const uint8_t *>(win_keys[w].data())
                                : nullptr;
        const uint32_t kl = win_knull[w] ? 0u : static_cast<uint32_t>(win_keys[w].size());
        const uint8_t *m0p = (!win_min0_null[w] && !win_min0[w].empty())
                                 ? reinterpret_cast<const uint8_t *>(win_min0[w].data())
                                 : nullptr;
        const uint32_t m0l = win_min0_null[w] ? 0u : static_cast<uint32_t>(win_min0[w].size());
        const uint8_t *m1p = (!win_min1_null[w] && !win_min1[w].empty())
                                 ? reinterpret_cast<const uint8_t *>(win_min1[w].data())
                                 : nullptr;
        const uint32_t m1l = win_min1_null[w] ? 0u : static_cast<uint32_t>(win_min1[w].size());
        if (emit(user_ctx, kp, kl, win_knull[w] ? 1 : 0, m0p, m0l, win_min0_null[w] ? 1 : 0, m1p,
                 m1l, win_min1_null[w] ? 1 : 0, win_counts[w], win_dist[w]) != 0) {
            return -1;
        }
    }
    return 0;
}

// ============================================================================
// 3. Unified Batched Multi-RG Filtered Top-N Operator (1-Sync Block-TopK!)
// ============================================================================
int ResSparseFilteredTopN(const ResFilteredTopNSpec *spec,
                          const uint32_t *rg_ids, uint32_t num_rgs,
                          uint32_t *out_row_ids, uint32_t *out_count,
                          uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit, void *str_ctx) {
    if (!spec || !out_count || !spec->row_count || spec->row_count > (1ULL << 30)) return -1;
    *out_count = 0u;
    if (spec->num_preds > 4u || spec->num_order_keys < 1u || spec->num_order_keys > 2u ||
        spec->window == 0u || spec->window > 1024u) {
        return 1;
    }
    if (spec->like_col_idx != kNoCol && spec->like_len > 64u) return 1;
    if (spec->like_col_idx != kNoCol && spec->like_len > 0u && !spec->like_lit) return -1;
    if (num_rgs == 0u) return 0;
    if (!rg_ids) return -1;
    if (spec->like_col_idx != kNoCol && spec->like_len == 0u && spec->like_negate) return 0;

    std::vector<uint32_t> probe_cols;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) probe_cols.push_back(spec->preds[p].col_idx);
    if (spec->nonempty_str_col_idx != kNoCol) probe_cols.push_back(spec->nonempty_str_col_idx);
    if (spec->like_col_idx != kNoCol) probe_cols.push_back(spec->like_col_idx);
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) probe_cols.push_back(spec->order_col_idx[k]);
    if (emit_str_col_idx != kNoCol) probe_cols.push_back(emit_str_col_idx);

    uint64_t h_lm[256]{};
    if (spec->like_col_idx != kNoCol) {
        BuildShiftAndMask64(spec->like_lit, spec->like_len, false, h_lm);
    }

    const int32_t desc0 = spec->order_desc[0];
    const int32_t desc1 = (spec->num_order_keys == 2u) ? spec->order_desc[1] : 0;
    const bool is_str0 = (spec->order_is_str[0] != 0);
    const bool has_k1 = (spec->num_order_keys == 2u);
    const bool is_str1 = (has_k1 && spec->order_is_str[1] != 0);
    const bool has_k1_fixed = (has_k1 && !is_str1);
    const uint32_t K = spec->window;

    // Resolve all RG bounds & promote large full compressed fixed columns OUTSIDE ExecContextSlot!
    RgBatchResolver res(spec->table_hash, spec->row_count);
    std::vector<uint64_t> rg_starts(num_rgs, 0ULL);
    std::vector<uint32_t> rg_counts(num_rgs, 0u);
    uint64_t total_all_rows = 0ULL;
    for (uint32_t r = 0u; r < num_rgs; ++r) {
        if (!res.ResolveRgBounds(rg_ids[r], probe_cols, rg_starts[r], rg_counts[r])) return 1;
        total_all_rows += static_cast<uint64_t>(rg_counts[r]);
    }
    if (total_all_rows == 0ULL) return 0;

    struct GlobalWin {
        uint32_t rg_global_idx = 0u; // index into rg_ids[0..num_rgs)
        uint32_t lr = 0u;
        uint32_t abs_row = 0u;
        uint8_t is_null0 = 0u;
        uint64_t u0 = 0ULL;
        std::string sk0;
        uint8_t is_null1 = 0u;
        uint64_t u1 = 0ULL;
        std::string sk1;
    };

    auto win_cmp = [&](const GlobalWin &a, const GlobalWin &b) {
        if (a.is_null0 != b.is_null0) return a.is_null0 < b.is_null0; // NULLS LAST
        if (!a.is_null0) {
            if (!is_str0) {
                if (a.u0 != b.u0) return a.u0 < b.u0;
            } else {
                if (a.sk0 != b.sk0) return desc0 ? (a.sk0 > b.sk0) : (a.sk0 < b.sk0);
            }
        }
        if (has_k1) {
            if (a.is_null1 != b.is_null1) return a.is_null1 < b.is_null1;
            if (!a.is_null1) {
                if (!is_str1) {
                    if (a.u1 != b.u1) return a.u1 < b.u1;
                } else {
                    if (a.sk1 != b.sk1) return desc1 ? (a.sk1 > b.sk1) : (a.sk1 < b.sk1);
                }
            }
        }
        return a.abs_row < b.abs_row;
    };

    std::vector<GlobalWin> global_winners;
    global_winners.reserve(K * 2u);

    // Precompute per-RG ZoneMap primary key [min_u0, max_u0] (for fixed primary ORDER BY) and
    // order RGs from earliest best key so progressive batches and quantile histograms are tight.
    std::vector<uint64_t> rg_min_u0(num_rgs, 0ULL);
    std::vector<uint64_t> rg_max_u0(num_rgs, UINT64_MAX);
    std::vector<uint8_t> rg_has_min(num_rgs, 0u);
    std::vector<uint32_t> ord_pos(num_rgs);
    for (uint32_t r = 0u; r < num_rgs; ++r) {
        ord_pos[r] = r;
        if (!is_str0) {
            uint64_t mu0 = 0ULL, xu0 = UINT64_MAX;
            if (res.TryGetFixedRgMinMaxU0(spec->order_col_idx[0], rg_ids[r], rg_starts[r],
                                          rg_counts[r], desc0, mu0, xu0)) {
                rg_min_u0[r] = mu0;
                rg_max_u0[r] = xu0;
                rg_has_min[r] = 1u;
            }
        }
    }
    if (!is_str0) {
        std::stable_sort(ord_pos.begin(), ord_pos.end(), [&](uint32_t a, uint32_t b) {
            if (rg_has_min[a] != rg_has_min[b]) return rg_has_min[a] > rg_has_min[b];
            if (rg_has_min[a]) return rg_min_u0[a] < rg_min_u0[b];
            return false;
        });
    }

    const auto topn_lane = (num_rgs <= 8u)
                               ? tqex_arena_pool::ExecLane::FAST
                               : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(topn_lane, 0u);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    const bool use_pass1_topk = (K <= kSparseTopNBlockKMax);

    // Partition surviving RGs into large batches (<= 32M rows, <= 192 MiB unpack scratch).
    // For typical sparse queries (8..200 RGs), ALL surviving RGs unpack & run in ONE batch;
    // when LIKE + fixed primary ORDER BY are active on >= 256K rows, a tiny 256-bin order-key
    // quantile histogram brackets the earliest rows so ~95%+ of rows never touch the LIKE column!
    uint32_t cursor = 0u;
    std::vector<uint32_t> wave_r;
    wave_r.reserve(num_rgs);
    while (cursor < num_rgs) {
        const bool have_k_nn =
            (!is_str0 && global_winners.size() >= K && !global_winners[K - 1u].is_null0);
        const uint64_t cur_bound = have_k_nn ? global_winners[K - 1u].u0 : UINT64_MAX;

        wave_r.clear();
        uint64_t batch_rows = 0ULL;
        size_t batch_unpack_bytes = 0u;
        bool batch_all_minmax = !is_str0;
        uint64_t batch_min_u0 = UINT64_MAX;
        uint64_t batch_max_u0 = 0ULL;
        while (cursor < num_rgs) {
            const uint32_t r = ord_pos[cursor];
            // Strict '>' ZoneMap skip: preserves ALL boundary ties and skips provably dead RGs.
            if (have_k_nn && rg_has_min[r] && rg_min_u0[r] > cur_bound) {
                ++cursor;
                continue;
            }
            const uint32_t rg_idx = rg_ids[r];
            const uint32_t rc_r = rg_counts[r];
            size_t add_u = 0u;
            for (uint32_t p = 0u; p < spec->num_preds; ++p) {
                add_u += res.EstimateFixedUnpackBytes(spec->preds[p].col_idx, rg_idx, rc_r);
            }
            if (!is_str0) {
                add_u += res.EstimateFixedUnpackBytes(spec->order_col_idx[0], rg_idx, rc_r);
            }
            if (has_k1_fixed) {
                add_u += res.EstimateFixedUnpackBytes(spec->order_col_idx[1], rg_idx, rc_r);
            }
            if (!wave_r.empty() &&
                (batch_rows + rc_r > kSparseBatchMaxRows ||
                 batch_unpack_bytes + add_u > (192ULL << 20))) {
                break;
            }
            wave_r.push_back(r);
            batch_rows += rc_r;
            batch_unpack_bytes += add_u;
            if (batch_all_minmax) {
                if (rg_has_min[r]) {
                    if (rg_min_u0[r] < batch_min_u0) batch_min_u0 = rg_min_u0[r];
                    if (rg_max_u0[r] > batch_max_u0) batch_max_u0 = rg_max_u0[r];
                } else {
                    batch_all_minmax = false;
                }
            }
            ++cursor;
        }

        const uint32_t B = static_cast<uint32_t>(wave_r.size());
        if (B == 0u || batch_rows == 0ULL) continue;

        const unsigned grid_blks = PersistentGridBlocksSparse(batch_rows, 4u);
        const uint32_t pass1_slots = use_pass1_topk ? (grid_blks * K) : 0u;
        const uint32_t exact_cap =
            static_cast<uint32_t>(std::min<uint64_t>(batch_rows, 1ULL << 22));
        const uint32_t surv_cap =
            (use_pass1_topk && !is_str0 && spec->like_col_idx != kNoCol)
                ? static_cast<uint32_t>(std::min<uint64_t>(batch_rows, 2ULL << 20))
                : 0u;
        const size_t tail_reserve = (6ULL << 20);
        const size_t pass1_work_bytes =
            Align256(static_cast<size_t>(pass1_slots) * sizeof(BatchedTopNCand)) +
            Align256(static_cast<size_t>(grid_blks) * sizeof(uint32_t)) +
            Align256(static_cast<size_t>(K) * sizeof(BatchedTopNCand)) +
            Align256(static_cast<size_t>(surv_cap) * sizeof(uint32_t)) * 2u +
            Align256(static_cast<size_t>(surv_cap) * sizeof(uint64_t));
        const size_t exact_work_bytes =
            Align256(static_cast<size_t>(exact_cap) * sizeof(BatchedTopNCand));
        const size_t need =
            batch_unpack_bytes +
            Align256(static_cast<size_t>(B + 1u) * sizeof(uint64_t)) +
            Align256(static_cast<size_t>(B) * sizeof(SparseTopNRgDev)) +
            Align256(static_cast<size_t>(B) * sizeof(SparseStrDev)) * 2u +
            Align256(static_cast<size_t>(B) * 8u * sizeof(SparseUnpackJobDev)) +
            std::max<size_t>(pass1_work_bytes, exact_work_bytes) +
            tail_reserve + 65536u;
        if (!sc.Ensure(need)) return 1;

        res.ClearBoundFixedCache();
        BumpAlloc ba(sc.d_base(), sc.d_cap() - tail_reserve);
        uint64_t *d_lm = (spec->like_col_idx != kNoCol) ? ba.Alloc<uint64_t>(256u) : nullptr;
        uint64_t *d_rg_prefix = ba.Alloc<uint64_t>(B + 1u);
        SparseTopNRgDev *d_rgs = ba.Alloc<SparseTopNRgDev>(B);
        SparseStrDev *d_ord0_strs = is_str0 ? ba.Alloc<SparseStrDev>(B) : nullptr;
        SparseStrDev *d_ord1_strs = is_str1 ? ba.Alloc<SparseStrDev>(B) : nullptr;
        uint64_t *d_scalars64 = ba.Alloc<uint64_t>(4u); // [0]=global_bound, [1]=tie_drop_u0
        uint32_t *d_scalars32 = ba.Alloc<uint32_t>(4u); // [0]=null_cnt, [1]=exact_cnt, [2]=ovf, [3]=has_k
        uint32_t *d_u0_hist = ba.Alloc<uint32_t>(kTopNHistBins);
        if (!d_rg_prefix || !d_rgs || !d_scalars64 || !d_scalars32 || !d_u0_hist ||
            (spec->like_col_idx != kNoCol && !d_lm) || (is_str0 && !d_ord0_strs) ||
            (is_str1 && !d_ord1_strs)) {
            return 1;
        }

        std::vector<uint64_t> h_pfx(B + 1u, 0ULL);
        std::vector<SparseTopNRgDev> h_rgs(B);
        std::vector<SparseStrDev> h_ord0_s(is_str0 ? B : 0u);
        std::vector<SparseStrDev> h_ord1_s(is_str1 ? B : 0u);

        for (uint32_t bi = 0u; bi < B; ++bi) {
            const uint32_t r = wave_r[bi];
            const uint32_t rg_idx = rg_ids[r];
            const uint64_t rg_start = rg_starts[r];
            const uint32_t rg_count = rg_counts[r];
            h_pfx[bi + 1u] = h_pfx[bi] + static_cast<uint64_t>(rg_count);

            SparseTopNRgDev &rd = h_rgs[bi];
            rd.num_preds = spec->num_preds;
            for (uint32_t p = 0u; p < spec->num_preds; ++p) {
                SparseFixedDev fv{};
                if (!res.BindFixed(spec->preds[p].col_idx, rg_idx, rg_start, rg_count, ba, stream,
                                   fv)) {
                    return 1;
                }
                rd.preds[p].d_data = fv.d_data;
                rd.preds[p].d_valid = fv.d_valid;
                rd.preds[p].width = fv.width;
                rd.preds[p].op = spec->preds[p].op;
                rd.preds[p].in_count = spec->preds[p].in_count;
                for (int k = 0; k < 8; ++k) rd.preds[p].vals[k] = spec->preds[p].vals[k];
            }
            if (spec->nonempty_str_col_idx != kNoCol &&
                !res.BindStr(spec->nonempty_str_col_idx, rg_idx, rg_start, rg_count, rd.ne_col)) {
                return 1;
            }
            if (spec->like_col_idx != kNoCol &&
                !res.BindStr(spec->like_col_idx, rg_idx, rg_start, rg_count, rd.like_col)) {
                return 1;
            }
            if (!is_str0) {
                if (!res.BindFixed(spec->order_col_idx[0], rg_idx, rg_start, rg_count, ba, stream,
                                   rd.ord0_f)) {
                    return 1;
                }
            } else {
                if (!res.BindStr(spec->order_col_idx[0], rg_idx, rg_start, rg_count, rd.ord0_s)) {
                    return 1;
                }
                h_ord0_s[bi] = rd.ord0_s;
            }
            if (has_k1) {
                if (!is_str1) {
                    if (!res.BindFixed(spec->order_col_idx[1], rg_idx, rg_start, rg_count, ba,
                                       stream, rd.ord1_f)) {
                        return 1;
                    }
                } else {
                    if (!res.BindStr(spec->order_col_idx[1], rg_idx, rg_start, rg_count,
                                     h_ord1_s[bi])) {
                        return 1;
                    }
                }
            }
        }
        if (!res.FlushPendingUnpacks(ba, stream)) return -1;

        if ((d_lm && hipMemcpyAsync(d_lm, h_lm, sizeof(h_lm), hipMemcpyHostToDevice, stream) !=
                         hipSuccess) ||
            hipMemcpyAsync(d_rg_prefix, h_pfx.data(),
                           static_cast<size_t>(B + 1u) * sizeof(uint64_t), hipMemcpyHostToDevice,
                           stream) != hipSuccess ||
            hipMemcpyAsync(d_rgs, h_rgs.data(), static_cast<size_t>(B) * sizeof(SparseTopNRgDev),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            (is_str0 &&
             hipMemcpyAsync(d_ord0_strs, h_ord0_s.data(),
                            static_cast<size_t>(B) * sizeof(SparseStrDev), hipMemcpyHostToDevice,
                            stream) != hipSuccess) ||
            (is_str1 &&
             hipMemcpyAsync(d_ord1_strs, h_ord1_s.data(),
                            static_cast<size_t>(B) * sizeof(SparseStrDev), hipMemcpyHostToDevice,
                            stream) != hipSuccess)) {
            return -1;
        }

        std::vector<BatchedTopNCand> batch_nn_cands;
        std::vector<BatchedTopNCand> batch_null_cands;
        bool need_exact_pass = !use_pass1_topk;
        bool exact_use_u0_cap = false;
        uint64_t exact_u0_cap = UINT64_MAX;
        bool exact_include_null = true;
        uint8_t *ba_after_bind = ba.cur;

        if (use_pass1_topk) {
            BatchedTopNCand *d_p1_cands = ba.Alloc<BatchedTopNCand>(pass1_slots);
            uint32_t *d_p1_cnts = ba.Alloc<uint32_t>(grid_blks);
            BatchedTopNCand *d_null_cands = ba.Alloc<BatchedTopNCand>(K);
            if (!d_p1_cands || !d_p1_cnts || !d_null_cands) return 1;

            const size_t off_cnts = 256u;
            const size_t off_cands =
                off_cnts + Align256(static_cast<size_t>(grid_blks) * sizeof(uint32_t));
            const size_t off_nulls =
                off_cands + Align256(static_cast<size_t>(pass1_slots) * sizeof(BatchedTopNCand));
            const size_t total_meta_d2h =
                off_nulls + Align256(static_cast<size_t>(K) * sizeof(BatchedTopNCand));
            if (total_meta_d2h > sc.h_meta_cap() && !sc.Ensure(0u, total_meta_d2h)) return 1;

            uint64_t *h_s64 = reinterpret_cast<uint64_t *>(sc.h_meta());
            uint32_t *h_s32 = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
            uint32_t *h_p1_cnts = reinterpret_cast<uint32_t *>(sc.h_meta() + off_cnts);
            BatchedTopNCand *h_p1_cands = reinterpret_cast<BatchedTopNCand *>(sc.h_meta() + off_cands);
            BatchedTopNCand *h_null_cands =
                reinterpret_cast<BatchedTopNCand *>(sc.h_meta() + off_nulls);

            const int32_t l_len = static_cast<int32_t>(spec->like_len);
            const int32_t l_neg = spec->like_negate ? 1 : 0;

            auto run_pass1_slice = [&](uint64_t slice_bound, uint32_t slice_has_k,
                                       int32_t has_lo, uint64_t u0_lo, int32_t allow_null,
                                       uint64_t &out_tie_drop, uint32_t &out_null_cnt) -> bool {
                uint64_t h_init64[2] = {slice_bound, UINT64_MAX};
                uint32_t h_init32[4] = {0u, 0u, 0u, slice_has_k};
                if (hipMemcpyAsync(d_scalars64, h_init64, sizeof(h_init64), hipMemcpyHostToDevice,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(d_scalars32, h_init32, sizeof(h_init32), hipMemcpyHostToDevice,
                                   stream) != hipSuccess) {
                    return false;
                }
                if (!is_str0) {
                    if (has_k1_fixed) {
                        BatchedSparseTopNPass1Kernel<false, true, false>
                            <<<grid_blks, 256, 0, stream>>>(
                                d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                                K, has_lo, u0_lo, allow_null, d_scalars64, d_scalars64 + 1,
                                d_p1_cands, d_p1_cnts, d_null_cands, d_scalars32, d_scalars32 + 3);
                    } else if (is_str1) {
                        BatchedSparseTopNPass1Kernel<false, false, true>
                            <<<grid_blks, 256, 0, stream>>>(
                                d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                                K, has_lo, u0_lo, allow_null, d_scalars64, d_scalars64 + 1,
                                d_p1_cands, d_p1_cnts, d_null_cands, d_scalars32, d_scalars32 + 3);
                    } else {
                        BatchedSparseTopNPass1Kernel<false, false, false>
                            <<<grid_blks, 256, 0, stream>>>(
                                d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                                K, has_lo, u0_lo, allow_null, d_scalars64, d_scalars64 + 1,
                                d_p1_cands, d_p1_cnts, d_null_cands, d_scalars32, d_scalars32 + 3);
                    }
                } else {
                    if (has_k1_fixed) {
                        BatchedSparseTopNPass1Kernel<true, true, true>
                            <<<grid_blks, 256, 0, stream>>>(
                                d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                                K, 0, 0ULL, allow_null, d_scalars64, d_scalars64 + 1, d_p1_cands,
                                d_p1_cnts, d_null_cands, d_scalars32, d_scalars32 + 3);
                    } else {
                        BatchedSparseTopNPass1Kernel<true, false, true>
                            <<<grid_blks, 256, 0, stream>>>(
                                d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                                K, 0, 0ULL, allow_null, d_scalars64, d_scalars64 + 1, d_p1_cands,
                                d_p1_cnts, d_null_cands, d_scalars32, d_scalars32 + 3);
                    }
                }
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_s64, d_scalars64, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_s32, d_scalars32, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_p1_cnts, d_p1_cnts,
                                   static_cast<size_t>(grid_blks) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_p1_cands, d_p1_cands,
                                   static_cast<size_t>(pass1_slots) * sizeof(BatchedTopNCand),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_null_cands, d_null_cands,
                                   static_cast<size_t>(K) * sizeof(BatchedTopNCand),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return false;
                }
                out_tie_drop = h_s64[1];
                out_null_cnt = h_s32[0];
                for (uint32_t b = 0u; b < grid_blks; ++b) {
                    const uint32_t c = std::min<uint32_t>(h_p1_cnts[b], K);
                    for (uint32_t j = 0u; j < c; ++j) {
                        const BatchedTopNCand &e = h_p1_cands[static_cast<size_t>(b) * K + j];
                        if (e.rg_flags != UINT32_MAX) batch_nn_cands.push_back(e);
                    }
                }
                return true;
            };

            uint64_t h_tie_drop_u0 = UINT64_MAX;
            uint32_t h_null_cnt = 0u;
            batch_nn_cands.reserve(pass1_slots);

            const uint64_t hi_limit =
                have_k_nn ? std::min<uint64_t>(batch_max_u0, cur_bound) : batch_max_u0;
            const bool use_u0_quantile =
                (!is_str0 && spec->like_col_idx != kNoCol && batch_rows >= 262144ULL &&
                 batch_all_minmax && batch_min_u0 < hi_limit &&
                 static_cast<size_t>(kTopNHistBins) * sizeof(uint32_t) <= sc.h_meta_cap());

            if (use_u0_quantile) {
                uint32_t *d_surv_rg = (surv_cap > 0u) ? ba.Alloc<uint32_t>(surv_cap) : nullptr;
                uint32_t *d_surv_lr = (surv_cap > 0u) ? ba.Alloc<uint32_t>(surv_cap) : nullptr;
                uint64_t *d_surv_u0 = (surv_cap > 0u) ? ba.Alloc<uint64_t>(surv_cap) : nullptr;
                const uint64_t init_target =
                    std::max<uint64_t>(262144ULL, static_cast<uint64_t>(K) * 16384ULL);

                // Exact 10-bit/round radix-zoom quantile selector over [z_lo, z_hi]: finds a tight
                // u0 cutoff covering ~target_k rows in 1-2 passes regardless of skew or outliers.
                auto find_u0_quantile = [&](uint64_t target_k, bool has_lo_excl, uint64_t lo_excl,
                                            uint64_t lim_hi, uint64_t &cut_out) -> bool {
                    if (has_lo_excl && lo_excl >= lim_hi) {
                        cut_out = lim_hi;
                        return true;
                    }
                    uint64_t z_lo = has_lo_excl ? (lo_excl + 1ULL) : batch_min_u0;
                    uint64_t z_hi = lim_hi;
                    uint64_t rem = target_k;
                    uint32_t h_hist[kTopNHistBins]{};
                    for (int ref = 0; ref < 7; ++ref) {
                        if (z_lo >= z_hi) {
                            cut_out = z_hi;
                            return true;
                        }
                        const uint64_t span = z_hi - z_lo;
                        uint32_t shift = 0u;
                        while ((span >> shift) >= static_cast<uint64_t>(kTopNHistBins)) ++shift;
                        if (hipMemsetAsync(d_u0_hist, 0,
                                           static_cast<size_t>(kTopNHistBins) * sizeof(uint32_t),
                                           stream) != hipSuccess) {
                            return false;
                        }
                        BatchedSparseTopNU0HistKernel<<<grid_blks, 256, 0, stream>>>(
                            d_rgs, d_rg_prefix, B, batch_rows, desc0, z_lo, z_hi, shift, d_u0_hist);
                        uint32_t *h_hist_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_hist_p, d_u0_hist,
                                           static_cast<size_t>(kTopNHistBins) * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return false;
                        }
                        std::memcpy(h_hist, h_hist_p, sizeof(h_hist));

                        uint64_t total_in = 0ULL;
                        for (uint32_t b = 0u; b < kTopNHistBins; ++b) {
                            total_in += static_cast<uint64_t>(h_hist[b]);
                        }
                        if (total_in <= rem) {
                            cut_out = z_hi;
                            return true;
                        }

                        uint64_t cum = 0ULL;
                        uint32_t b_hit = kTopNHistBins - 1u;
                        for (uint32_t b = 0u; b < kTopNHistBins; ++b) {
                            if (cum + static_cast<uint64_t>(h_hist[b]) >= rem) {
                                b_hit = b;
                                break;
                            }
                            cum += static_cast<uint64_t>(h_hist[b]);
                        }

                        if (static_cast<uint64_t>(h_hist[b_hit]) <= (target_k >> 1u) ||
                            shift == 0u) {
                            if (b_hit >= kTopNHistBins - 1u) {
                                cut_out = z_hi;
                            } else {
                                const uint64_t off_hi =
                                    (static_cast<uint64_t>(b_hit + 1u) << shift) - 1ULL;
                                cut_out = (off_hi < (z_hi - z_lo)) ? (z_lo + off_hi) : z_hi;
                            }
                            return true;
                        }

                        rem -= cum;
                        const uint64_t b_lo = z_lo + (static_cast<uint64_t>(b_hit) << shift);
                        const uint64_t b_span = (1ULL << shift) - 1ULL;
                        z_lo = b_lo;
                        z_hi = (b_span < (z_hi - z_lo)) ? (z_lo + b_span) : z_hi;
                    }
                    cut_out = z_hi;
                    return true;
                };

                // Scan disjoint progressive u0 slices until >= K non-null matches are proven.
                uint64_t target_rows = init_target;
                bool has_prev_hi = false;
                uint64_t prev_hi = 0ULL;

                for (int slice_it = 0; slice_it < 8; ++slice_it) {
                    uint64_t slice_hi = hi_limit;
                    if (slice_it < 7 && target_rows < (batch_rows >> 1u)) {
                        if (!find_u0_quantile(target_rows, has_prev_hi, prev_hi, hi_limit,
                                              slice_hi)) {
                            return -1;
                        }
                    }
                    const bool is_final = (slice_hi >= hi_limit);
                    bool slice_done = false;

                    // Compact fixed-order survivors first so string evaluation is 100% SM-balanced.
                    if (!is_final && d_surv_rg && d_surv_lr && d_surv_u0 &&
                        target_rows <= static_cast<uint64_t>(surv_cap)) {
                        if (hipMemsetAsync(d_scalars32 + 1, 0, 2u * sizeof(uint32_t), stream) !=
                            hipSuccess) {
                            return -1;
                        }
                        BatchedSparseTopNCompactU0Kernel<<<grid_blks, 256, 0, stream>>>(
                            d_rgs, d_rg_prefix, B, batch_rows, desc0, has_prev_hi ? 1 : 0, prev_hi,
                            slice_hi, surv_cap, d_surv_rg, d_surv_lr, d_surv_u0, d_scalars32 + 1,
                            d_scalars32 + 2);
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_s32, d_scalars32 + 1, 2u * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        const uint32_t surv_cnt = h_s32[0];
                        const uint32_t surv_ovf = h_s32[1];
                        if (surv_ovf == 0u && surv_cnt <= surv_cap) {
                            slice_done = true;
                            if (surv_cnt > 0u) {
                                const uint32_t surv_grid =
                                    std::min<uint32_t>(grid_blks, (surv_cnt + 255u) / 256u);
                                uint64_t h_init64[2] = {slice_hi, UINT64_MAX};
                                uint32_t h_init32_hk = 0u;
                                if (hipMemcpyAsync(d_scalars64, h_init64, sizeof(h_init64),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_scalars32 + 3, &h_init32_hk, sizeof(uint32_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                                    return -1;
                                }
                                if (has_k1_fixed) {
                                    BatchedSparseTopNSurvPass1Kernel<true, false>
                                        <<<surv_grid, 256, 0, stream>>>(
                                            d_rgs, d_surv_rg, d_surv_lr, d_surv_u0, surv_cnt, d_lm,
                                            l_len, l_neg, desc1, K, d_scalars64, d_scalars64 + 1,
                                            d_p1_cands, d_p1_cnts, d_scalars32 + 3);
                                } else if (is_str1) {
                                    BatchedSparseTopNSurvPass1Kernel<false, true>
                                        <<<surv_grid, 256, 0, stream>>>(
                                            d_rgs, d_surv_rg, d_surv_lr, d_surv_u0, surv_cnt, d_lm,
                                            l_len, l_neg, desc1, K, d_scalars64, d_scalars64 + 1,
                                            d_p1_cands, d_p1_cnts, d_scalars32 + 3);
                                } else {
                                    BatchedSparseTopNSurvPass1Kernel<false, false>
                                        <<<surv_grid, 256, 0, stream>>>(
                                            d_rgs, d_surv_rg, d_surv_lr, d_surv_u0, surv_cnt, d_lm,
                                            l_len, l_neg, desc1, K, d_scalars64, d_scalars64 + 1,
                                            d_p1_cands, d_p1_cnts, d_scalars32 + 3);
                                }
                                const uint32_t read_slots = surv_grid * K;
                                if (hipGetLastError() != hipSuccess ||
                                    hipMemcpyAsync(h_s64, d_scalars64, 2u * sizeof(uint64_t),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipMemcpyAsync(h_p1_cnts, d_p1_cnts,
                                                   static_cast<size_t>(surv_grid) *
                                                       sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipMemcpyAsync(h_p1_cands, d_p1_cands,
                                                   static_cast<size_t>(read_slots) *
                                                       sizeof(BatchedTopNCand),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipStreamSynchronize(stream) != hipSuccess) {
                                    return -1;
                                }
                                if (h_s64[1] < h_tie_drop_u0) h_tie_drop_u0 = h_s64[1];
                                for (uint32_t b = 0u; b < surv_grid; ++b) {
                                    const uint32_t c = std::min<uint32_t>(h_p1_cnts[b], K);
                                    for (uint32_t j = 0u; j < c; ++j) {
                                        const BatchedTopNCand &e =
                                            h_p1_cands[static_cast<size_t>(b) * K + j];
                                        if (e.rg_flags != UINT32_MAX) batch_nn_cands.push_back(e);
                                    }
                                }
                            }
                        }
                    }

                    if (!slice_done) {
                        uint64_t td = UINT64_MAX;
                        uint32_t nc = 0u;
                        if (!run_pass1_slice(slice_hi, 1u, has_prev_hi ? 1 : 0, prev_hi,
                                             is_final ? 1 : 0, td, nc)) {
                            return -1;
                        }
                        if (td < h_tie_drop_u0) h_tie_drop_u0 = td;
                        if (is_final) {
                            h_null_cnt = nc;
                            break;
                        }
                    }
                    if (batch_nn_cands.size() >= K) break;

                    has_prev_hi = true;
                    prev_hi = slice_hi;
                    target_rows = std::min<uint64_t>(batch_rows, target_rows * 4ULL);
                }
            } else {
                const uint64_t init_bound = have_k_nn ? cur_bound : UINT64_MAX;
                const uint32_t init_has_k = have_k_nn ? 1u : 0u;
                if (!run_pass1_slice(init_bound, init_has_k, 0, 0ULL, 1, h_tie_drop_u0,
                                     h_null_cnt)) {
                    return -1;
                }
            }

            auto nn_cmp = [&](const BatchedTopNCand &a, const BatchedTopNCand &b) {
                if (a.u0 != b.u0) return a.u0 < b.u0;
                if (has_k1_fixed) {
                    const uint32_t an1 = a.rg_flags >> 31u;
                    const uint32_t bn1 = b.rg_flags >> 31u;
                    if (an1 != bn1) return an1 < bn1;
                    if (!an1 && a.u1 != b.u1) return a.u1 < b.u1;
                }
                const uint32_t arg = a.rg_flags & 0x7FFFFFFFu;
                const uint32_t brg = b.rg_flags & 0x7FFFFFFFu;
                if (arg != brg) return arg < brg;
                return a.lr < b.lr;
            };
            std::sort(batch_nn_cands.begin(), batch_nn_cands.end(), nn_cmp);

            // Check mathematical tie-safety: did any block drop a tie at or below the K-th u0?
            const bool has_str_tie = (is_str0 || is_str1);
            if (has_str_tie && batch_nn_cands.size() >= K) {
                const uint64_t kth_u0 = batch_nn_cands[K - 1u].u0;
                if (h_tie_drop_u0 <= kth_u0) {
                    need_exact_pass = true;
                    exact_use_u0_cap = true;
                    exact_u0_cap = kth_u0;
                    exact_include_null = false;
                }
            }
            // Check NULL ord0 tie-safety when total non-nulls < K.
            if (!need_exact_pass && batch_nn_cands.size() < K && h_null_cnt > 0u) {
                if (h_null_cnt > K) {
                    need_exact_pass = true;
                    exact_use_u0_cap = false;
                    exact_include_null = true;
                } else {
                    const uint32_t take_n = std::min<uint32_t>(h_null_cnt, K);
                    batch_null_cands.assign(h_null_cands, h_null_cands + take_n);
                }
            }
        }

        if (need_exact_pass) {
            ba.cur = ba_after_bind;
            batch_nn_cands.clear();
            batch_null_cands.clear();
            BatchedTopNCand *d_ec = ba.Alloc<BatchedTopNCand>(exact_cap);
            if (!d_ec) return 1;
            if (hipMemsetAsync(d_scalars32, 0, 4u * sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }
            const int32_t l_len = static_cast<int32_t>(spec->like_len);
            const int32_t l_neg = spec->like_negate ? 1 : 0;
            if (!is_str0) {
                if (has_k1_fixed) {
                    BatchedSparseTopNExactCollectKernel<false, true><<<grid_blks, 256, 0, stream>>>(
                        d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                        exact_use_u0_cap ? 1 : 0, exact_u0_cap, exact_include_null ? 1 : 0, d_ec,
                        exact_cap, d_scalars32 + 1, d_scalars32 + 2);
                } else {
                    BatchedSparseTopNExactCollectKernel<false, false>
                        <<<grid_blks, 256, 0, stream>>>(
                            d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                            exact_use_u0_cap ? 1 : 0, exact_u0_cap, exact_include_null ? 1 : 0,
                            d_ec, exact_cap, d_scalars32 + 1, d_scalars32 + 2);
                }
            } else {
                if (has_k1_fixed) {
                    BatchedSparseTopNExactCollectKernel<true, true><<<grid_blks, 256, 0, stream>>>(
                        d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                        exact_use_u0_cap ? 1 : 0, exact_u0_cap, exact_include_null ? 1 : 0, d_ec,
                        exact_cap, d_scalars32 + 1, d_scalars32 + 2);
                } else {
                    BatchedSparseTopNExactCollectKernel<true, false><<<grid_blks, 256, 0, stream>>>(
                        d_rgs, d_rg_prefix, B, batch_rows, d_lm, l_len, l_neg, desc0, desc1,
                        exact_use_u0_cap ? 1 : 0, exact_u0_cap, exact_include_null ? 1 : 0, d_ec,
                        exact_cap, d_scalars32 + 1, d_scalars32 + 2);
                }
            }
            uint32_t *h_s32 = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_s32, d_scalars32 + 1, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            const uint32_t ecnt = h_s32[0];
            if (h_s32[1] != 0u || ecnt > exact_cap) return 1;
            if (ecnt > 0u) {
                std::vector<BatchedTopNCand> h_ec(ecnt);
                if (hipMemcpyAsync(h_ec.data(), d_ec,
                                   static_cast<size_t>(ecnt) * sizeof(BatchedTopNCand),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                for (auto &e : h_ec) {
                    if ((e.lr & (1u << 31u)) != 0u) {
                        e.lr &= 0x7FFFFFFFu;
                        batch_null_cands.push_back(e);
                    } else {
                        batch_nn_cands.push_back(e);
                    }
                }
                auto nn_cmp = [&](const BatchedTopNCand &a, const BatchedTopNCand &b) {
                    if (a.u0 != b.u0) return a.u0 < b.u0;
                    if (has_k1_fixed) {
                        const uint32_t an1 = a.rg_flags >> 31u;
                        const uint32_t bn1 = b.rg_flags >> 31u;
                        if (an1 != bn1) return an1 < bn1;
                        if (!an1 && a.u1 != b.u1) return a.u1 < b.u1;
                    }
                    const uint32_t arg = a.rg_flags & 0x7FFFFFFFu;
                    const uint32_t brg = b.rg_flags & 0x7FFFFFFFu;
                    if (arg != brg) return arg < brg;
                    return a.lr < b.lr;
                };
                std::sort(batch_nn_cands.begin(), batch_nn_cands.end(), nn_cmp);
            }
        }

        // Trim non-null candidates to K (+ boundary ties on u0 if is_str0 || is_str1).
        uint32_t keep_nn = std::min<uint32_t>(K, static_cast<uint32_t>(batch_nn_cands.size()));
        if ((is_str0 || is_str1) && keep_nn > 0u && keep_nn < batch_nn_cands.size()) {
            const uint64_t kth_u0 = batch_nn_cands[keep_nn - 1u].u0;
            while (keep_nn < batch_nn_cands.size() && batch_nn_cands[keep_nn].u0 == kth_u0) {
                ++keep_nn;
            }
        }
        uint32_t keep_null = 0u;
        if (keep_nn < K && !batch_null_cands.empty()) {
            auto null_cmp = [&](const BatchedTopNCand &a, const BatchedTopNCand &b) {
                if (has_k1_fixed) {
                    const uint32_t an1 = a.rg_flags >> 31u;
                    const uint32_t bn1 = b.rg_flags >> 31u;
                    if (an1 != bn1) return an1 < bn1;
                    if (!an1 && a.u1 != b.u1) return a.u1 < b.u1;
                }
                const uint32_t arg = a.rg_flags & 0x7FFFFFFFu;
                const uint32_t brg = b.rg_flags & 0x7FFFFFFFu;
                if (arg != brg) return arg < brg;
                return a.lr < b.lr;
            };
            std::sort(batch_null_cands.begin(), batch_null_cands.end(), null_cmp);
            keep_null = is_str1 ? static_cast<uint32_t>(batch_null_cands.size())
                                : std::min<uint32_t>(K - keep_nn,
                                                     static_cast<uint32_t>(batch_null_cands.size()));
        }

        const uint32_t total_keep = keep_nn + keep_null;
        if (total_keep > 0u) {
            std::vector<uint32_t> f_bi(total_keep), f_lr(total_keep);
            for (uint32_t i = 0u; i < keep_nn; ++i) {
                f_bi[i] = batch_nn_cands[i].rg_flags & 0x7FFFFFFFu;
                f_lr[i] = batch_nn_cands[i].lr;
            }
            for (uint32_t i = 0u; i < keep_null; ++i) {
                f_bi[keep_nn + i] = batch_null_cands[i].rg_flags & 0x7FFFFFFFu;
                f_lr[keep_nn + i] = batch_null_cands[i].lr;
            }

            std::vector<std::string> s0_b, s1_b;
            std::vector<uint8_t> s0_n, s1_n;
            if (is_str0) {
                if (!FetchBatchSparseStrings(d_ord0_strs, f_bi.data(), f_lr.data(), total_keep, sc,
                                             s0_b, s0_n)) {
                    return -1;
                }
            }
            if (is_str1) {
                if (!FetchBatchSparseStrings(d_ord1_strs, f_bi.data(), f_lr.data(), total_keep, sc,
                                             s1_b, s1_n)) {
                    return -1;
                }
            }

            for (uint32_t i = 0u; i < total_keep; ++i) {
                const bool is_n0 = (i >= keep_nn);
                const BatchedTopNCand &c = is_n0 ? batch_null_cands[i - keep_nn] : batch_nn_cands[i];
                const uint32_t bi = c.rg_flags & 0x7FFFFFFFu;
                const uint32_t r = wave_r[bi];

                GlobalWin w{};
                w.rg_global_idx = r;
                w.lr = c.lr;
                w.abs_row = static_cast<uint32_t>(rg_starts[r] + c.lr);
                w.is_null0 = is_n0 ? 1u : 0u;
                w.u0 = c.u0;
                if (is_str0 && !is_n0) {
                    w.is_null0 = s0_n[i] ? 1u : 0u;
                    if (!w.is_null0) w.sk0 = std::move(s0_b[i]);
                }
                if (has_k1) {
                    if (!is_str1) {
                        w.is_null1 = static_cast<uint8_t>(c.rg_flags >> 31u);
                        w.u1 = c.u1;
                    } else {
                        w.is_null1 = s1_n[i] ? 1u : 0u;
                        if (!w.is_null1) w.sk1 = std::move(s1_b[i]);
                    }
                }
                global_winners.push_back(std::move(w));
            }
            if (global_winners.size() > K) {
                std::partial_sort(global_winners.begin(), global_winners.begin() + K,
                                  global_winners.end(), win_cmp);
                global_winners.resize(K);
            } else if (global_winners.size() == K) {
                std::sort(global_winners.begin(), global_winners.end(), win_cmp);
            }
        }
    }

    if (global_winners.empty()) return 0;
    std::sort(global_winners.begin(), global_winners.end(), win_cmp);
    const uint32_t take = std::min<uint32_t>(K, static_cast<uint32_t>(global_winners.size()));
    for (uint32_t i = 0u; i < take; ++i) {
        if (out_row_ids) out_row_ids[i] = global_winners[i].abs_row;
    }
    *out_count = take;

    // Emit final winning strings in ONE single batched multi-RG GPU gather!
    if (emit_str_col_idx != kNoCol && str_emit != nullptr) {
        std::vector<SparseStrDev> h_em_rgs;
        std::unordered_map<uint32_t, uint32_t> rg_to_slot;
        std::vector<uint32_t> req_slots(take), req_lrs(take);
        for (uint32_t i = 0u; i < take; ++i) {
            const uint32_t r = global_winners[i].rg_global_idx;
            auto it = rg_to_slot.find(r);
            uint32_t sl_idx = 0u;
            if (it == rg_to_slot.end()) {
                SparseStrDev em_dev{};
                if (!res.BindStr(emit_str_col_idx, rg_ids[r], rg_starts[r], rg_counts[r], em_dev)) {
                    return 1;
                }
                sl_idx = static_cast<uint32_t>(h_em_rgs.size());
                h_em_rgs.push_back(em_dev);
                rg_to_slot.emplace(r, sl_idx);
            } else {
                sl_idx = it->second;
            }
            req_slots[i] = sl_idx;
            req_lrs[i] = global_winners[i].lr;
        }
        const size_t em_desc_bytes = Align256(h_em_rgs.size() * sizeof(SparseStrDev));
        if (!sc.Ensure(em_desc_bytes + (6ULL << 20))) return -1;
        auto *d_em_rgs = reinterpret_cast<SparseStrDev *>(sc.d_base());
        if (hipMemcpyAsync(d_em_rgs, h_em_rgs.data(), h_em_rgs.size() * sizeof(SparseStrDev),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        std::vector<std::string> estrs;
        std::vector<uint8_t> enulls;
        if (!FetchBatchSparseStrings(d_em_rgs, req_slots.data(), req_lrs.data(), take, sc, estrs,
                                     enulls)) {
            return -1;
        }
        for (uint32_t i = 0u; i < take; ++i) {
            const uint8_t *p = (!enulls[i] && !estrs[i].empty())
                                   ? reinterpret_cast<const uint8_t *>(estrs[i].data())
                                   : nullptr;
            const uint32_t l = enulls[i] ? 0u : static_cast<uint32_t>(estrs[i].size());
            if (str_emit(str_ctx, global_winners[i].abs_row, p, l, enulls[i] ? 1 : 0) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

} // namespace tqex_gpu_store_internal

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupSparseRgNoopKernel() {}
} // namespace
void WarmupSparseRgModule(hipStream_t stream) {
    WarmupSparseRgNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
