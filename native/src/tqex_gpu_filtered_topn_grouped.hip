// SPDX-License-Identifier: Apache-2.0
// Resident TileLang TCR GPU Operators for Selective Point Lookup, Filtered Top-N & Grouped Aggregation:
//   - ResPointSelectI64 (general selective point lookup)
//   - ResFilteredTopN (general filtered ORDER BY LIMIT)
//   - ResSelectiveGroupedTopN (general selective multi-predicate grouped COUNT(*) Top-N)
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-waits, zero CUB/rocPRIM, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {

namespace {

// ============================================================================
// 0. Host-side 64K-Row ZoneMap Block Pruning & Common Device Filter Helpers
// ============================================================================
static void SelectActiveBlocks(uint64_t row_count, uint32_t num_preds,
                               const ResFixedPred *preds,
                               const GpuFixedCol *const *pred_cols,
                               std::vector<uint32_t> &out_active_blks) {
    const uint32_t num_blocks = static_cast<uint32_t>((row_count + 65535ULL) / 65536ULL);
    out_active_blks.clear();
    out_active_blks.reserve(num_blocks);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        bool keep = true;
        for (uint32_t p = 0; p < num_preds; ++p) {
            const GpuFixedCol &c = *pred_cols[p];
            if (b >= c.h_blk_min.size() || b >= c.h_blk_max.size()) continue;
            const int64_t bmin = c.h_blk_min[b];
            const int64_t bmax = c.h_blk_max[b];
            if (bmin > bmax) {
                // Entire 64K block is NULL; all SQL comparisons evaluate to FALSE/UNKNOWN.
                keep = false;
                break;
            }
            const ResFixedPred &pr = preds[p];
            const int64_t v = pr.vals[0];
            switch (pr.op) {
            case RP_EQ:
                if (v < bmin || v > bmax) keep = false;
                break;
            case RP_LT:
                if (bmin >= v) keep = false;
                break;
            case RP_LE:
                if (bmin > v) keep = false;
                break;
            case RP_GT:
                if (bmax <= v) keep = false;
                break;
            case RP_GE:
                if (bmax < v) keep = false;
                break;
            case RP_NE:
                if (bmin == v && bmax == v && !c.has_null) keep = false;
                break;
            case RP_IN: {
                bool any_hit = false;
                const int32_t ic = pr.in_count;
                for (int32_t k = 0; k < ic && k < 8; ++k) {
                    if (pr.vals[k] >= bmin && pr.vals[k] <= bmax) {
                        any_hit = true;
                        break;
                    }
                }
                if (!any_hit) keep = false;
                break;
            }
            default:
                break;
            }
            if (!keep) break;
        }
        if (keep) out_active_blks.push_back(b);
    }
}

struct DevFixedColView {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    uint8_t width = 8;
    uint8_t _pad[7]{};
};

struct DevFixedPredParam {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    uint8_t width = 8;
    uint8_t _pad[3]{};
    int32_t op = RP_EQ;
    int32_t in_count = 1;
    int32_t _pad2 = 0;
    int64_t vals[8]{};
};

struct DevDomainDesc {
    const uint32_t *d_ne_row_ids = nullptr; // non-null => sparse domain over ne_rows
    uint32_t ne_rows = 0;
    const uint32_t *d_active_blks = nullptr; // non-null => ZoneMap-pruned 64K blocks
    uint32_t num_active_blks = 0;
    uint32_t sub_shift = 0; // 2 => 4 GPU blocks per 64K block (16K rows each), 0 => 1 per 64K
    uint32_t sub_rows = 65536u;
    uint64_t row_count = 0;
};

static inline uint32_t DomainGridBlocks(const DevDomainDesc &dom) {
    if (dom.d_ne_row_ids) {
        if (dom.ne_rows == 0u) return 0u;
        const uint32_t raw = (dom.ne_rows + 255u) / 256u;
        return std::min<uint32_t>(raw, 2048u);
    }
    if (dom.num_active_blks == 0u) return 0u;
    return dom.num_active_blks << dom.sub_shift;
}

static inline DevDomainDesc MakeActiveBlocksDomain(const uint32_t *d_active_blks,
                                                   uint32_t num_active_blks,
                                                   uint64_t row_count) {
    DevDomainDesc d{};
    d.d_active_blks = d_active_blks;
    d.num_active_blks = num_active_blks;
    d.sub_shift = (num_active_blks <= 1024u) ? 2u : 0u;
    d.sub_rows = (d.sub_shift == 2u) ? 16384u : 65536u;
    d.row_count = row_count;
    return d;
}

static inline DevDomainDesc MakeSparseDomain(const uint32_t *d_ne_row_ids,
                                             uint32_t ne_rows,
                                             uint64_t row_count) {
    DevDomainDesc d{};
    d.d_ne_row_ids = d_ne_row_ids;
    d.ne_rows = ne_rows;
    d.row_count = row_count;
    return d;
}

__device__ __forceinline__ bool EvalFixedPredsDev(uint32_t num_preds,
                                                  const DevFixedPredParam *preds,
                                                  uint64_t r) {
    for (uint32_t p = 0; p < num_preds; ++p) {
        const DevFixedPredParam &pr = preds[p];
        if (pr.d_valid && !pr.d_valid[r]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, r);
        if (!EvalPredValDev(v, pr.op, pr.in_count, pr.vals)) return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t EncodeSignedOrderU64(int64_t v, int32_t desc) {
    uint64_t u = static_cast<uint64_t>(v) ^ (1ULL << 63);
    return desc ? ~u : u;
}

static inline uint64_t EncodeSignedOrderU64Host(int64_t v, int32_t desc) {
    uint64_t u = static_cast<uint64_t>(v) ^ (1ULL << 63);
    return desc ? ~u : u;
}

__device__ __forceinline__ uint64_t Mix64Dev(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Fetch a small list of dictionary strings by dict code from a GpuVarcharDictCol.
// Batches async D2H copies on `stream` with only 2 syncs total (meta + bytes).
static bool FetchDictStringsByCodes(const GpuVarcharDictCol &col,
                                    const std::vector<uint32_t> &codes,
                                    hipStream_t stream,
                                    std::vector<std::vector<uint8_t>> &out_bytes,
                                    std::vector<uint8_t> &out_is_null) {
    const size_t n = codes.size();
    out_bytes.assign(n, {});
    out_is_null.assign(n, 0u);
    if (n == 0u) return true;

    std::vector<uint32_t> offs(n, 0u);
    std::vector<uint32_t> lens(n, 0u);
    bool any_nonempty = false;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t c = codes[i];
        if (c == 0xFFFFFFFFu) {
            out_is_null[i] = 1u;
        } else if (c >= 1u && c <= col.num_unique) {
            if (hipMemcpyAsync(&offs[i], col.d_dict_off + c, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(&lens[i], col.d_dict_len + c, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess) {
                return false;
            }
            any_nonempty = true;
        }
    }
    if (!any_nonempty) return true;
    if (hipStreamSynchronize(stream) != hipSuccess) return false;

    bool any_bytes = false;
    for (size_t i = 0; i < n; ++i) {
        if (lens[i] > 0u) {
            out_bytes[i].resize(lens[i]);
            if (hipMemcpyAsync(out_bytes[i].data(), col.d_dict_bytes + offs[i], lens[i],
                               hipMemcpyDeviceToHost, stream) != hipSuccess) {
                return false;
            }
            any_bytes = true;
        }
    }
    if (any_bytes && hipStreamSynchronize(stream) != hipSuccess) return false;
    return true;
}

__global__ void GatherRowCodesKernel(const uint32_t *__restrict__ row_codes,
                                     const uint32_t *__restrict__ row_ids,
                                     uint32_t n,
                                     uint32_t *__restrict__ out_codes) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        out_codes[i] = row_codes[row_ids[i]];
    }
}

// ============================================================================
// 1. ResPointSelectI64 (General Selective Point Lookup)
// ============================================================================
template <class T>
__global__ void ResPointSelectKernel(const T *__restrict__ vals,
                                     const uint8_t *__restrict__ valid,
                                     const uint32_t *__restrict__ active_blks,
                                     uint32_t sub_shift, uint32_t sub_rows,
                                     uint64_t row_count, int64_t eq_val,
                                     uint32_t max_rows,
                                     uint32_t *__restrict__ out_rids,
                                     uint32_t *__restrict__ out_cnt) {
    const uint32_t blk_idx = blockIdx.x >> sub_shift;
    const uint32_t sub = blockIdx.x & ((1u << sub_shift) - 1u);
    const uint32_t blk_id = active_blks[blk_idx];
    const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                             static_cast<uint64_t>(sub) * static_cast<uint64_t>(sub_rows);
    uint64_t r_end = r_start + static_cast<uint64_t>(sub_rows);
    if (r_end > row_count) r_end = row_count;
    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if ((!valid || valid[r]) && static_cast<int64_t>(vals[r]) == eq_val) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < max_rows) {
                out_rids[pos] = static_cast<uint32_t>(r);
            }
        }
    }
}

// ============================================================================
// 2. ResFilteredTopN Kernels (General Filtered ORDER BY LIMIT)
// ============================================================================
constexpr uint32_t kMaxTopNCands = 65536u;
constexpr uint32_t kMaxStrOrdSel = 16384u;
constexpr uint32_t kWinCodeTabSize = 4096u;
constexpr uint32_t kWinCodeEmpty = 0xFFFFFFFEu;

struct DevTopNFilter {
    uint32_t num_preds = 0;
    DevFixedPredParam preds[4]{};
    const uint32_t *like_codes = nullptr;
    const uint32_t *like_bits = nullptr;
    uint32_t like_nw = 0;
    int32_t like_negate = 0;
    int32_t like_empty_pat = 0; // 1 if like_len == 0 && !like_negate
    const uint32_t *ne_codes = nullptr;
};

__device__ __forceinline__ bool EvalTopNFilterDev(const DevTopNFilter &f, uint64_t r) {
    if (!EvalFixedPredsDev(f.num_preds, f.preds, r)) return false;
    if (f.ne_codes) {
        const uint32_t c = f.ne_codes[r];
        if (c == 0u || c == 0xFFFFFFFFu) return false;
    }
    if (f.like_codes) {
        const uint32_t c = f.like_codes[r];
        if (c == 0xFFFFFFFFu) return false;
        if (f.like_empty_pat) return true;
        uint32_t hit = 0u;
        if (c != 0u) {
            const uint32_t widx = c >> 5;
            if (widx < f.like_nw) {
                hit = (f.like_bits[widx] >> (c & 31u)) & 1u;
            }
        }
        if (f.like_negate ? (hit != 0u) : (hit == 0u)) return false;
    }
    return true;
}

// High-occupancy portable Horspool dictionary substring search (replaces low-occupancy AOT
// tcr_res_dict_contains_bits_kernel which had __launch_bounds__(256, 1)).
// 256 threads/block, NO __launch_bounds__(256, 1), shared-mem s_shift[256]/s_pat[64]/s_words[8],
// register-hoisted pat_first/pat_last, coalesced 8-word store, zero global atomics,
// 100% NVIDIA CUDA + AMD ROCm HIP wave32/wave64 safe!
__device__ __forceinline__ uint32_t FastHorspoolMatchDev(const uint8_t *__restrict__ s,
                                                         uint32_t len, uint32_t m, uint32_t m1,
                                                         uint8_t pat_first, uint8_t pat_last,
                                                         const uint8_t *__restrict__ s_pat,
                                                         const uint8_t *__restrict__ s_shift) {
    if (m == 1u) {
        for (uint32_t i = 0u; i < len; ++i) {
            if (s[i] == pat_last) return 1u;
        }
        return 0u;
    }
    uint32_t i = 0u;
    const uint32_t limit = len - m;
    while (i <= limit) {
        const uint8_t c = s[i + m1];
        if (c == pat_last && s[i] == pat_first) {
            bool ok = true;
            for (uint32_t j = 1u; j < m1; ++j) {
                if (s[i + j] != s_pat[j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) return 1u;
        }
        i += static_cast<uint32_t>(s_shift[c]);
    }
    return 0u;
}

__global__ void ResFilteredDictContainsBitsFastKernel(const uint8_t *__restrict__ dict_bytes,
                                                   const uint32_t *__restrict__ dict_off,
                                                   const uint32_t *__restrict__ dict_len,
                                                   uint32_t num_unique,
                                                   uint32_t *__restrict__ out_bits,
                                                   uint32_t nw,
                                                   const uint8_t *__restrict__ pat,
                                                   const uint8_t *__restrict__ shift256,
                                                   int pat_len) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint32_t s_words[8];

    const uint32_t tx = threadIdx.x;
    s_shift[tx] = shift256[tx];
    if (tx < 64u) s_pat[tx] = pat[tx];
    if (tx < 8u) s_words[tx] = 0u;
    __syncthreads();

    const uint32_t m = static_cast<uint32_t>(pat_len);
    const uint32_t m1 = m - 1u;
    const uint8_t pat_first = s_pat[0];
    const uint8_t pat_last = s_pat[m1];
    const uint32_t num_tiles = (num_unique + 1u + 255u) >> 8;

    for (uint32_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const uint32_t u = (tile << 8) + tx;
        if (u >= 1u && u <= num_unique) {
            const uint32_t len = dict_len[u];
            if (len >= m) {
                const uint32_t off = dict_off[u];
                const uint8_t *__restrict__ s = dict_bytes + static_cast<size_t>(off);
                if (FastHorspoolMatchDev(s, len, m, m1, pat_first, pat_last, s_pat, s_shift)) {
                    atomicOr(&s_words[tx >> 5], 1u << (tx & 31u));
                }
            }
        }
        __syncthreads();
        if (tx < 8u) {
            const uint32_t widx = (tile << 3) + tx;
            if (widx < nw) out_bits[widx] = s_words[tx];
            s_words[tx] = 0u;
        }
        __syncthreads();
    }
}

// Sparse list variant for ZoneMap-guided progressive Top-N passes: evaluates Horspool ONLY on
// newly encountered unique dict codes and sets their bits in pre-zeroed out_bits.
__global__ void ResFilteredDictContainsSparseListKernel(const uint8_t *__restrict__ dict_bytes,
                                                     const uint32_t *__restrict__ dict_off,
                                                     const uint32_t *__restrict__ dict_len,
                                                     const uint32_t *__restrict__ uniq_codes,
                                                     uint32_t num_codes,
                                                     uint32_t *__restrict__ out_bits,
                                                     const uint8_t *__restrict__ pat,
                                                     const uint8_t *__restrict__ shift256,
                                                     int pat_len) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];

    const uint32_t tx = threadIdx.x;
    s_shift[tx] = shift256[tx];
    if (tx < 64u) s_pat[tx] = pat[tx];
    __syncthreads();

    const uint32_t m = static_cast<uint32_t>(pat_len);
    const uint32_t m1 = m - 1u;
    const uint8_t pat_first = s_pat[0];
    const uint8_t pat_last = s_pat[m1];
    const uint32_t stride = gridDim.x * 256u;

    for (uint32_t idx = blockIdx.x * 256u + tx; idx < num_codes; idx += stride) {
        const uint32_t u = uniq_codes[idx];
        const uint32_t len = dict_len[u];
        if (len >= m) {
            const uint32_t off = dict_off[u];
            const uint8_t *__restrict__ s = dict_bytes + static_cast<size_t>(off);
            if (FastHorspoolMatchDev(s, len, m, m1, pat_first, pat_last, s_pat, s_shift)) {
                atomicOr(&out_bits[u >> 5], 1u << (u & 31u));
            }
        }
    }
}

// Domain loop helper macro-like template for Case A & Case B scans
struct TopNMinMaxOut {
    uint64_t total_valid;
    uint64_t total_null;
    uint64_t min_u;
    uint64_t max_u;
};

__global__ void ResTopNMarkWaveCodesKernel(const uint32_t *__restrict__ active_blks,
                                           uint32_t sub_shift, uint32_t sub_rows,
                                           uint64_t row_count, DevTopNFilter filt,
                                           DevFixedColView ord0, int32_t desc0,
                                           int32_t has_cutoff, uint64_t cutoff_u,
                                           const uint32_t *__restrict__ like_codes,
                                           uint32_t like_u,
                                           uint32_t *__restrict__ seen_bits,
                                           uint32_t *__restrict__ out_uniq_codes,
                                           uint32_t max_uniq,
                                           uint32_t *__restrict__ out_uniq_cnt) {
    const uint32_t blk_idx = blockIdx.x >> sub_shift;
    const uint32_t sub = blockIdx.x & ((1u << sub_shift) - 1u);
    const uint32_t blk_id = active_blks[blk_idx];
    const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                             static_cast<uint64_t>(sub) * static_cast<uint64_t>(sub_rows);
    uint64_t r_end = r_start + static_cast<uint64_t>(sub_rows);
    if (r_end > row_count) r_end = row_count;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (has_cutoff) {
            if (ord0.d_valid && !ord0.d_valid[r]) continue;
            const uint64_t u = EncodeSignedOrderU64(ReadFixedValDev(ord0.d_data, ord0.width, r), desc0);
            if (u > cutoff_u) continue;
        }
        if (filt.num_preds > 0u && !EvalFixedPredsDev(filt.num_preds, filt.preds, r)) continue;
        if (filt.ne_codes) {
            const uint32_t nc = filt.ne_codes[r];
            if (nc == 0u || nc == 0xFFFFFFFFu) continue;
        }
        const uint32_t c = like_codes[r];
        if (c >= 1u && c <= like_u) {
            const uint32_t w = c >> 5;
            const uint32_t m = 1u << (c & 31u);
            if ((__hip_atomic_load(&seen_bits[w], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & m) == 0u) {
                const uint32_t prev = atomicOr(&seen_bits[w], m);
                if ((prev & m) == 0u) {
                    const uint32_t pos = atomicAdd(out_uniq_cnt, 1u);
                    if (pos < max_uniq) out_uniq_codes[pos] = c;
                }
            }
        }
    }
}

__global__ void ResTopNHistFixedKernel(DevDomainDesc dom, DevTopNFilter filt,
                                       DevFixedColView ord0, int32_t desc0,
                                       uint64_t lo, uint64_t hi,
                                       uint32_t shift, uint64_t base_hi,
                                       uint64_t *__restrict__ hist256) {
    __shared__ uint32_t sh[256];
    const uint32_t tx = threadIdx.x;
    sh[tx] = 0u;
    __syncthreads();

    if (dom.d_ne_row_ids) {
        const uint32_t stride = gridDim.x * 256u;
        for (uint32_t idx = blockIdx.x * 256u + tx; idx < dom.ne_rows; idx += stride) {
            const uint64_t r = static_cast<uint64_t>(dom.d_ne_row_ids[idx]);
            if (!EvalTopNFilterDev(filt, r)) continue;
            if (ord0.d_valid && !ord0.d_valid[r]) continue;
            const uint64_t u = EncodeSignedOrderU64(ReadFixedValDev(ord0.d_data, ord0.width, r), desc0);
            if (u >= lo && u <= hi) {
                const uint32_t bin = static_cast<uint32_t>((u >> shift) - base_hi);
                atomicAdd(sh + (bin & 255u), 1u);
            }
        }
    } else {
        const uint32_t blk_idx = blockIdx.x >> dom.sub_shift;
        const uint32_t sub = blockIdx.x & ((1u << dom.sub_shift) - 1u);
        const uint32_t blk_id = dom.d_active_blks[blk_idx];
        const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                                 static_cast<uint64_t>(sub) * static_cast<uint64_t>(dom.sub_rows);
        uint64_t r_end = r_start + static_cast<uint64_t>(dom.sub_rows);
        if (r_end > dom.row_count) r_end = dom.row_count;
        for (uint64_t r = r_start + tx; r < r_end; r += 256ULL) {
            if (!EvalTopNFilterDev(filt, r)) continue;
            if (ord0.d_valid && !ord0.d_valid[r]) continue;
            const uint64_t u = EncodeSignedOrderU64(ReadFixedValDev(ord0.d_data, ord0.width, r), desc0);
            if (u >= lo && u <= hi) {
                const uint32_t bin = static_cast<uint32_t>((u >> shift) - base_hi);
                atomicAdd(sh + (bin & 255u), 1u);
            }
        }
    }
    __syncthreads();
    if (sh[tx] > 0u) {
        atomicAdd(reinterpret_cast<U64 *>(hist256 + tx), static_cast<U64>(sh[tx]));
    }
}

struct TopNCand {
    uint32_t row_id;
    uint32_t str_code1; // dict code of order_col_idx[1] if order_is_str[1], else rank or 0
    uint64_t u0;
    int64_t k1;
    uint8_t v0;
    uint8_t v1;
    uint8_t _pad[6];
};
static_assert(sizeof(TopNCand) == 32);

struct DevOrderKey1Desc {
    int32_t has_key1 = 0;
    int32_t is_str1 = 0;
    DevFixedColView fix1{};
    const uint32_t *str1_codes = nullptr;
};

__device__ __forceinline__ void FillCandKey1Dev(const DevOrderKey1Desc &k1d, uint64_t r,
                                                TopNCand &c) {
    c.str_code1 = 0u;
    c.k1 = 0LL;
    c.v1 = 1u;
    if (!k1d.has_key1) return;
    if (k1d.is_str1) {
        const uint32_t code = k1d.str1_codes[r];
        c.str_code1 = code;
        c.v1 = (code != 0xFFFFFFFFu) ? 1u : 0u;
    } else {
        if (k1d.fix1.d_valid && !k1d.fix1.d_valid[r]) {
            c.v1 = 0u;
            c.k1 = 0LL;
        } else {
            c.v1 = 1u;
            c.k1 = ReadFixedValDev(k1d.fix1.d_data, k1d.fix1.width, r);
        }
    }
}

__device__ __forceinline__ void CollectFixedRowDev(uint64_t r, const DevTopNFilter &filt,
                                                   const DevFixedColView &ord0, int32_t desc0,
                                                   const DevOrderKey1Desc &k1d,
                                                   uint64_t cutoff_u, uint32_t eq_cap,
                                                   uint32_t null_cap,
                                                   TopNCand *out_cands, uint32_t *out_cnt,
                                                   uint32_t *eq_taken, uint32_t *null_taken) {
    if (!EvalTopNFilterDev(filt, r)) return;
    const bool v0 = (!ord0.d_valid || ord0.d_valid[r] != 0u);
    uint64_t u = UINT64_MAX;
    if (!v0) {
        if (null_cap == 0u) return;
        if (atomicAdd(null_taken, 1u) >= null_cap) return;
    } else {
        u = EncodeSignedOrderU64(ReadFixedValDev(ord0.d_data, ord0.width, r), desc0);
        if (u > cutoff_u) return;
        if (u == cutoff_u && eq_cap != 0xFFFFFFFFu) {
            if (atomicAdd(eq_taken, 1u) >= eq_cap) return;
        }
    }
    const uint32_t pos = atomicAdd(out_cnt, 1u);
    if (pos < kMaxTopNCands) {
        TopNCand c{};
        c.row_id = static_cast<uint32_t>(r);
        c.u0 = u;
        c.v0 = v0 ? 1u : 0u;
        FillCandKey1Dev(k1d, r, c);
        out_cands[pos] = c;
    }
}

__global__ void ResTopNWaveCollectFixedKernel(const uint32_t *__restrict__ active_blks,
                                              uint32_t sub_shift, uint32_t sub_rows,
                                              uint64_t row_count, DevTopNFilter filt,
                                              DevFixedColView ord0, int32_t desc0,
                                              DevOrderKey1Desc k1d,
                                              int32_t has_cutoff, uint64_t cutoff_u,
                                              TopNCand *__restrict__ out_cands,
                                              uint32_t *__restrict__ out_cnt) {
    const uint32_t blk_idx = blockIdx.x >> sub_shift;
    const uint32_t sub = blockIdx.x & ((1u << sub_shift) - 1u);
    const uint32_t blk_id = active_blks[blk_idx];
    const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                             static_cast<uint64_t>(sub) * static_cast<uint64_t>(sub_rows);
    uint64_t r_end = r_start + static_cast<uint64_t>(sub_rows);
    if (r_end > row_count) r_end = row_count;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (has_cutoff) {
            if (ord0.d_valid && !ord0.d_valid[r]) continue;
            const uint64_t u = EncodeSignedOrderU64(ReadFixedValDev(ord0.d_data, ord0.width, r), desc0);
            if (u > cutoff_u) continue;
            if (!EvalTopNFilterDev(filt, r)) continue;
            if (__hip_atomic_load(out_cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > kMaxTopNCands) {
                return;
            }
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kMaxTopNCands) {
                TopNCand c{};
                c.row_id = static_cast<uint32_t>(r);
                c.u0 = u;
                c.v0 = 1u;
                FillCandKey1Dev(k1d, r, c);
                out_cands[pos] = c;
            }
        } else {
            if (!EvalTopNFilterDev(filt, r)) continue;
            if (__hip_atomic_load(out_cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > kMaxTopNCands) {
                return;
            }
            const bool v0 = (!ord0.d_valid || ord0.d_valid[r] != 0u);
            const uint64_t u = v0 ? EncodeSignedOrderU64(ReadFixedValDev(ord0.d_data, ord0.width, r), desc0)
                                  : UINT64_MAX;
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kMaxTopNCands) {
                TopNCand c{};
                c.row_id = static_cast<uint32_t>(r);
                c.u0 = u;
                c.v0 = v0 ? 1u : 0u;
                FillCandKey1Dev(k1d, r, c);
                out_cands[pos] = c;
            }
        }
    }
}

// Fused Pass 1 for Case A: computes (total_valid, total_null, min_u, max_u) + initial 256-bin
// radix histogram over [g_lo, g_hi] + direct candidate collection up to kMaxTopNCands in 1 scan!
__device__ __forceinline__ void FirstPassRowDev(uint64_t r, const DevTopNFilter &filt,
                                                const DevFixedColView &ord0, int32_t desc0,
                                                const DevOrderKey1Desc &k1d,
                                                int32_t has_hist, uint64_t g_lo, uint64_t g_hi,
                                                uint32_t shift, uint64_t base_hi,
                                                uint64_t &lv, uint64_t &ln,
                                                uint64_t &lmin, uint64_t &lmax,
                                                uint32_t *sh_hist,
                                                TopNCand *out_cands, uint32_t *out_cand_cnt,
                                                uint32_t &local_full) {
    if (!EvalTopNFilterDev(filt, r)) return;
    const bool v0 = (!ord0.d_valid || ord0.d_valid[r] != 0u);
    uint64_t u = UINT64_MAX;
    if (!v0) {
        ++ln;
    } else {
        u = EncodeSignedOrderU64(ReadFixedValDev(ord0.d_data, ord0.width, r), desc0);
        if (u < lmin) lmin = u;
        if (u > lmax) lmax = u;
        ++lv;
        if (has_hist && u >= g_lo && u <= g_hi) {
            const uint32_t bin = static_cast<uint32_t>((u >> shift) - base_hi) & 255u;
            atomicAdd(sh_hist + bin, 1u);
        }
    }
    if (!local_full) {
        if (__hip_atomic_load(out_cand_cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= kMaxTopNCands) {
            local_full = 1u;
        } else {
            const uint32_t pos = atomicAdd(out_cand_cnt, 1u);
            if (pos < kMaxTopNCands) {
                TopNCand c{};
                c.row_id = static_cast<uint32_t>(r);
                c.u0 = u;
                c.v0 = v0 ? 1u : 0u;
                FillCandKey1Dev(k1d, r, c);
                out_cands[pos] = c;
            } else {
                local_full = 1u;
            }
        }
    }
}

__global__ void ResTopNFirstPassFixedKernel(DevDomainDesc dom, DevTopNFilter filt,
                                            DevFixedColView ord0, int32_t desc0,
                                            DevOrderKey1Desc k1d,
                                            int32_t has_hist, uint64_t g_lo, uint64_t g_hi,
                                            uint32_t shift, uint64_t base_hi,
                                            TopNMinMaxOut *__restrict__ out_mm,
                                            uint64_t *__restrict__ hist256,
                                            TopNCand *__restrict__ out_cands,
                                            uint32_t *__restrict__ out_cand_cnt) {
    __shared__ uint64_t s_valid[256];
    __shared__ uint64_t s_null[256];
    __shared__ uint64_t s_min[256];
    __shared__ uint64_t s_max[256];
    __shared__ uint32_t sh_hist[256];

    const uint32_t tx = threadIdx.x;
    sh_hist[tx] = 0u;
    __syncthreads();

    uint64_t lv = 0ULL, ln = 0ULL;
    uint64_t lmin = UINT64_MAX;
    uint64_t lmax = 0ULL;
    uint32_t local_full = 0u;

    if (dom.d_ne_row_ids) {
        const uint32_t stride = gridDim.x * 256u;
        for (uint32_t idx = blockIdx.x * 256u + tx; idx < dom.ne_rows; idx += stride) {
            FirstPassRowDev(static_cast<uint64_t>(dom.d_ne_row_ids[idx]), filt, ord0, desc0, k1d,
                            has_hist, g_lo, g_hi, shift, base_hi, lv, ln, lmin, lmax,
                            sh_hist, out_cands, out_cand_cnt, local_full);
        }
    } else {
        const uint32_t blk_idx = blockIdx.x >> dom.sub_shift;
        const uint32_t sub = blockIdx.x & ((1u << dom.sub_shift) - 1u);
        const uint32_t blk_id = dom.d_active_blks[blk_idx];
        const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                                 static_cast<uint64_t>(sub) * static_cast<uint64_t>(dom.sub_rows);
        uint64_t r_end = r_start + static_cast<uint64_t>(dom.sub_rows);
        if (r_end > dom.row_count) r_end = dom.row_count;
        for (uint64_t r = r_start + tx; r < r_end; r += 256ULL) {
            FirstPassRowDev(r, filt, ord0, desc0, k1d,
                            has_hist, g_lo, g_hi, shift, base_hi, lv, ln, lmin, lmax,
                            sh_hist, out_cands, out_cand_cnt, local_full);
        }
    }

    s_valid[tx] = lv;
    s_null[tx] = ln;
    s_min[tx] = lmin;
    s_max[tx] = lmax;
    __syncthreads();
    if (has_hist && sh_hist[tx] > 0u) {
        atomicAdd(reinterpret_cast<U64 *>(hist256 + tx), static_cast<U64>(sh_hist[tx]));
    }
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_valid[tx] += s_valid[tx + off];
            s_null[tx] += s_null[tx + off];
            if (s_min[tx + off] < s_min[tx]) s_min[tx] = s_min[tx + off];
            if (s_max[tx + off] > s_max[tx]) s_max[tx] = s_max[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_valid[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&out_mm->total_valid), static_cast<U64>(s_valid[0]));
            atomicMin(reinterpret_cast<U64 *>(&out_mm->min_u), static_cast<U64>(s_min[0]));
            atomicMax(reinterpret_cast<U64 *>(&out_mm->max_u), static_cast<U64>(s_max[0]));
        }
        if (s_null[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&out_mm->total_null), static_cast<U64>(s_null[0]));
        }
    }
}

__global__ void ResTopNCollectFixedKernel(DevDomainDesc dom, DevTopNFilter filt,
                                          DevFixedColView ord0, int32_t desc0,
                                          DevOrderKey1Desc k1d,
                                          uint64_t cutoff_u,
                                          uint32_t eq_cap,
                                          uint32_t null_cap,
                                          TopNCand *__restrict__ out_cands,
                                          uint32_t *__restrict__ out_cnt,
                                          uint32_t *__restrict__ eq_taken,
                                          uint32_t *__restrict__ null_taken) {
    if (dom.d_ne_row_ids) {
        const uint32_t stride = gridDim.x * 256u;
        for (uint32_t idx = blockIdx.x * 256u + threadIdx.x; idx < dom.ne_rows; idx += stride) {
            CollectFixedRowDev(static_cast<uint64_t>(dom.d_ne_row_ids[idx]), filt, ord0, desc0,
                               k1d, cutoff_u, eq_cap, null_cap, out_cands, out_cnt,
                               eq_taken, null_taken);
        }
    } else {
        const uint32_t blk_idx = blockIdx.x >> dom.sub_shift;
        const uint32_t sub = blockIdx.x & ((1u << dom.sub_shift) - 1u);
        const uint32_t blk_id = dom.d_active_blks[blk_idx];
        const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                                 static_cast<uint64_t>(sub) * static_cast<uint64_t>(dom.sub_rows);
        uint64_t r_end = r_start + static_cast<uint64_t>(dom.sub_rows);
        if (r_end > dom.row_count) r_end = dom.row_count;
        for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
            CollectFixedRowDev(r, filt, ord0, desc0, k1d, cutoff_u, eq_cap, null_cap,
                               out_cands, out_cnt, eq_taken, null_taken);
        }
    }
}

// Case B (Primary ORDER BY key is VARCHAR dict) kernels:
__device__ __forceinline__ void AccumStrOrdRowDev(uint64_t r, const DevTopNFilter &filt,
                                                  const uint32_t *ord0_codes, uint32_t num_unique,
                                                  uint32_t *active_cnt,
                                                  uint32_t &cur_code, uint32_t &cur_cnt,
                                                  uint32_t &loc_null) {
    if (!EvalTopNFilterDev(filt, r)) return;
    const uint32_t code = ord0_codes[r];
    if (code == 0xFFFFFFFFu) {
        ++loc_null;
    } else if (code == cur_code) {
        ++cur_cnt;
    } else {
        if (cur_cnt > 0u && cur_code <= num_unique) {
            atomicAdd(active_cnt + cur_code, cur_cnt);
        }
        cur_code = code;
        cur_cnt = 1u;
    }
}

__global__ void ResTopNStrOrdCountKernel(DevDomainDesc dom, DevTopNFilter filt,
                                         const uint32_t *__restrict__ ord0_codes,
                                         uint32_t num_unique,
                                         uint32_t *__restrict__ active_cnt,
                                         uint32_t *__restrict__ null_cnt) {
    uint32_t cur_code = 0xFFFFFFFEu;
    uint32_t cur_cnt = 0u;
    uint32_t loc_null = 0u;

    if (dom.d_ne_row_ids) {
        const uint32_t stride = gridDim.x * 256u;
        for (uint32_t idx = blockIdx.x * 256u + threadIdx.x; idx < dom.ne_rows; idx += stride) {
            AccumStrOrdRowDev(static_cast<uint64_t>(dom.d_ne_row_ids[idx]), filt, ord0_codes,
                              num_unique, active_cnt, cur_code, cur_cnt, loc_null);
        }
    } else {
        const uint32_t blk_idx = blockIdx.x >> dom.sub_shift;
        const uint32_t sub = blockIdx.x & ((1u << dom.sub_shift) - 1u);
        const uint32_t blk_id = dom.d_active_blks[blk_idx];
        const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                                 static_cast<uint64_t>(sub) * static_cast<uint64_t>(dom.sub_rows);
        uint64_t r_end = r_start + static_cast<uint64_t>(dom.sub_rows);
        if (r_end > dom.row_count) r_end = dom.row_count;
        for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
            AccumStrOrdRowDev(r, filt, ord0_codes, num_unique, active_cnt,
                              cur_code, cur_cnt, loc_null);
        }
    }
    if (cur_cnt > 0u && cur_code <= num_unique) atomicAdd(active_cnt + cur_code, cur_cnt);
    if (loc_null > 0u) atomicAdd(null_cnt, loc_null);
}

struct StrOrdSelEntry {
    uint64_t pfx;
    uint32_t code;
    uint32_t count;
};
static_assert(sizeof(StrOrdSelEntry) == 16);

// Persistent grid-stride (<= 512 blocks) first-byte histogram over dictionary codes 1..U.
// Reads ONLY dict_off[u] + 1 byte dict_bytes[off] (skips dict_len and bytes 1..7 completely!).
template <bool HasActiveCnt>
__global__ void ResStrOrdByte0HistKernel(const uint8_t *__restrict__ dict_bytes,
                                         const uint32_t *__restrict__ dict_off,
                                         const uint32_t *__restrict__ active_cnt,
                                         uint32_t num_unique, int32_t desc,
                                         uint64_t *__restrict__ hist_rows,
                                         uint32_t *__restrict__ hist_codes) {
    __shared__ uint64_t sh_rows[256];
    __shared__ uint32_t sh_codes[256];
    const uint32_t tx = threadIdx.x;
    if (HasActiveCnt) sh_rows[tx] = 0ULL;
    sh_codes[tx] = 0u;
    __syncthreads();

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t u = blockIdx.x * 256u + tx + 1u; u <= num_unique; u += stride) {
        uint32_t cnt = 1u;
        if (HasActiveCnt) {
            cnt = active_cnt[u];
            if (cnt == 0u) continue;
        }
        const uint8_t b0 = dict_bytes[static_cast<size_t>(dict_off[u])];
        const uint32_t bin = desc ? (255u - static_cast<uint32_t>(b0)) : static_cast<uint32_t>(b0);
        if (HasActiveCnt) atomicAdd(reinterpret_cast<U64 *>(sh_rows + bin), static_cast<U64>(cnt));
        atomicAdd(sh_codes + bin, 1u);
    }
    __syncthreads();
    if (sh_codes[tx] > 0u) {
        if (HasActiveCnt) atomicAdd(reinterpret_cast<U64 *>(hist_rows + tx), static_cast<U64>(sh_rows[tx]));
        atomicAdd(hist_codes + tx, sh_codes[tx]);
    }
}

// Persistent grid-stride collect by first byte <= max_bin; loads full pfx64 ONLY for matches!
template <bool HasActiveCnt>
__global__ void ResStrOrdCollectByByte0Kernel(const uint8_t *__restrict__ dict_bytes,
                                              const uint32_t *__restrict__ dict_off,
                                              const uint32_t *__restrict__ dict_len,
                                              const uint32_t *__restrict__ active_cnt,
                                              uint32_t num_unique, int32_t desc,
                                              uint32_t max_bin,
                                              StrOrdSelEntry *__restrict__ out_sel,
                                              uint32_t *__restrict__ out_sel_cnt) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t u = blockIdx.x * 256u + threadIdx.x + 1u; u <= num_unique; u += stride) {
        uint32_t cnt = 1u;
        if (HasActiveCnt) {
            cnt = active_cnt[u];
            if (cnt == 0u) continue;
        }
        const uint32_t off = dict_off[u];
        const uint8_t b0 = dict_bytes[static_cast<size_t>(off)];
        const uint32_t bin = desc ? (255u - static_cast<uint32_t>(b0)) : static_cast<uint32_t>(b0);
        if (bin <= max_bin) {
            const uint32_t pos = atomicAdd(out_sel_cnt, 1u);
            if (pos < kMaxStrOrdSel) {
                const uint32_t len = dict_len[u];
                const uint64_t pfx = LoadBigEndianPrefix64(dict_bytes, off, off + len);
                out_sel[pos] = {desc ? ~pfx : pfx, u, cnt};
            }
        }
    }
}

// 256-bin prefix histogram inside a single skewed first-byte bin target_bin (1-byte prefilter!).
template <bool HasActiveCnt>
__global__ void ResStrOrdHistPfxKernel(const uint8_t *__restrict__ dict_bytes,
                                       const uint32_t *__restrict__ dict_off,
                                       const uint32_t *__restrict__ dict_len,
                                       const uint32_t *__restrict__ active_cnt,
                                       uint32_t num_unique, int32_t desc,
                                       uint32_t target_bin,
                                       uint64_t lo, uint64_t hi,
                                       uint32_t shift, uint64_t base_hi,
                                       uint64_t *__restrict__ hist_rows,
                                       uint32_t *__restrict__ hist_codes) {
    __shared__ uint64_t sh_rows[256];
    __shared__ uint32_t sh_codes[256];
    const uint32_t tx = threadIdx.x;
    if (HasActiveCnt) sh_rows[tx] = 0ULL;
    sh_codes[tx] = 0u;
    __syncthreads();

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t u = blockIdx.x * 256u + tx + 1u; u <= num_unique; u += stride) {
        uint32_t cnt = 1u;
        if (HasActiveCnt) {
            cnt = active_cnt[u];
            if (cnt == 0u) continue;
        }
        const uint32_t off = dict_off[u];
        const uint8_t b0 = dict_bytes[static_cast<size_t>(off)];
        const uint32_t bin0 = desc ? (255u - static_cast<uint32_t>(b0)) : static_cast<uint32_t>(b0);
        if (bin0 != target_bin) continue;
        const uint32_t len = dict_len[u];
        const uint64_t pfx = LoadBigEndianPrefix64(dict_bytes, off, off + len);
        const uint64_t k = desc ? ~pfx : pfx;
        if (k >= lo && k <= hi) {
            const uint32_t bin = static_cast<uint32_t>((k >> shift) - base_hi) & 255u;
            if (HasActiveCnt) atomicAdd(reinterpret_cast<U64 *>(sh_rows + bin), static_cast<U64>(cnt));
            atomicAdd(sh_codes + bin, 1u);
        }
    }
    __syncthreads();
    if (sh_codes[tx] > 0u) {
        if (HasActiveCnt) atomicAdd(reinterpret_cast<U64 *>(hist_rows + tx), static_cast<U64>(sh_rows[tx]));
        atomicAdd(hist_codes + tx, sh_codes[tx]);
    }
}

template <bool HasActiveCnt>
__global__ void ResStrOrdCollectRangePfxKernel(const uint8_t *__restrict__ dict_bytes,
                                               const uint32_t *__restrict__ dict_off,
                                               const uint32_t *__restrict__ dict_len,
                                               const uint32_t *__restrict__ active_cnt,
                                               uint32_t num_unique, int32_t desc,
                                               uint32_t hi_bin0, uint64_t hi_incl,
                                               StrOrdSelEntry *__restrict__ out_sel,
                                               uint32_t *__restrict__ out_sel_cnt) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t u = blockIdx.x * 256u + threadIdx.x + 1u; u <= num_unique; u += stride) {
        uint32_t cnt = 1u;
        if (HasActiveCnt) {
            cnt = active_cnt[u];
            if (cnt == 0u) continue;
        }
        const uint32_t off = dict_off[u];
        const uint8_t b0 = dict_bytes[static_cast<size_t>(off)];
        const uint32_t bin0 = desc ? (255u - static_cast<uint32_t>(b0)) : static_cast<uint32_t>(b0);
        if (bin0 > hi_bin0) continue;
        const uint32_t len = dict_len[u];
        const uint64_t pfx = LoadBigEndianPrefix64(dict_bytes, off, off + len);
        const uint64_t k = desc ? ~pfx : pfx;
        if (k <= hi_incl) {
            const uint32_t pos = atomicAdd(out_sel_cnt, 1u);
            if (pos < kMaxStrOrdSel) {
                out_sel[pos] = {k, u, cnt};
            }
        }
    }
}

// Ultra-fast 3-mask register-Bloom exact occurrence counter for M <= 1024 winning dict codes.
// Scans d_ne_codes (or d_row_codes) sequentially at full DRAM bandwidth with ZERO random atomics!
__global__ void ResStrOrdCountWinCodesKernel(const uint32_t *__restrict__ codes,
                                             uint64_t n,
                                             uint32_t min_c, uint32_t max_c,
                                             uint64_t bloom0, uint64_t bloom1, uint64_t bloom2,
                                             const uint32_t *__restrict__ cand_codes,
                                             uint32_t num_cands,
                                             const uint32_t *__restrict__ wtab_code,
                                             const uint32_t *__restrict__ wtab_rank,
                                             uint32_t *__restrict__ out_counts) {
    __shared__ uint32_t s_codes[64];
    __shared__ uint32_t s_cnt[64];
    const uint32_t tx = threadIdx.x;
    const bool use_smem = (num_cands <= 64u);
    if (use_smem && tx < num_cands) {
        s_codes[tx] = cand_codes[tx];
        s_cnt[tx] = 0u;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + tx; i < n; i += stride) {
        const uint32_t c = codes[i];
        if (c < min_c || c > max_c) continue;
        if (((bloom0 >> (c & 63u)) & 1ULL) == 0ULL) continue;
        if (((bloom1 >> ((c >> 6) & 63u)) & 1ULL) == 0ULL) continue;
        if (((bloom2 >> ((c >> 12) & 63u)) & 1ULL) == 0ULL) continue;
        if (use_smem) {
            for (uint32_t k = 0u; k < num_cands; ++k) {
                if (s_codes[k] == c) {
                    atomicAdd(s_cnt + k, 1u);
                    break;
                }
            }
        } else {
            uint32_t slot = static_cast<uint32_t>(Mix64Dev(static_cast<uint64_t>(c))) &
                            (kWinCodeTabSize - 1u);
            for (uint32_t p = 0u; p < kWinCodeTabSize; ++p) {
                const uint32_t tc = wtab_code[slot];
                if (tc == c) {
                    atomicAdd(out_counts + wtab_rank[slot], 1u);
                    break;
                }
                if (tc == kWinCodeEmpty) break;
                slot = (slot + 1u) & (kWinCodeTabSize - 1u);
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        if (tx < num_cands && s_cnt[tx] > 0u) {
            atomicAdd(out_counts + tx, s_cnt[tx]);
        }
    }
}

__device__ __forceinline__ void GatherStrOrdRowDev(uint64_t r, const DevTopNFilter &filt,
                                                   const uint32_t *ord0_codes,
                                                   const uint32_t *wtab_code,
                                                   const uint32_t *wtab_rank,
                                                   const uint32_t *rank_need,
                                                   uint32_t *rank_taken,
                                                   const DevOrderKey1Desc &k1d,
                                                   TopNCand *out_cands, uint32_t *out_cnt) {
    if (!EvalTopNFilterDev(filt, r)) return;
    const uint32_t code = ord0_codes[r];
    uint32_t slot = static_cast<uint32_t>(Mix64Dev(static_cast<uint64_t>(code))) &
                    (kWinCodeTabSize - 1u);
    uint32_t rank = 0xFFFFFFFFu;
    for (uint32_t p = 0u; p < kWinCodeTabSize; ++p) {
        const uint32_t tc = wtab_code[slot];
        if (tc == code) {
            rank = wtab_rank[slot];
            break;
        }
        if (tc == kWinCodeEmpty) return;
        slot = (slot + 1u) & (kWinCodeTabSize - 1u);
    }
    if (rank == 0xFFFFFFFFu) return;
    const uint32_t need = rank_need[rank];
    if (need != 0xFFFFFFFFu) {
        if (atomicAdd(rank_taken + rank, 1u) >= need) return;
    }
    const uint32_t pos = atomicAdd(out_cnt, 1u);
    if (pos < kMaxTopNCands) {
        TopNCand c{};
        c.row_id = static_cast<uint32_t>(r);
        c.u0 = static_cast<uint64_t>(rank);
        c.v0 = 1u;
        FillCandKey1Dev(k1d, r, c);
        out_cands[pos] = c;
    }
}

__global__ void ResTopNStrOrdGatherRowsKernel(DevDomainDesc dom, DevTopNFilter filt,
                                              const uint32_t *__restrict__ ord0_codes,
                                              const uint32_t *__restrict__ wtab_code,
                                              const uint32_t *__restrict__ wtab_rank,
                                              const uint32_t *__restrict__ rank_need,
                                              uint32_t *__restrict__ rank_taken,
                                              DevOrderKey1Desc k1d,
                                              TopNCand *__restrict__ out_cands,
                                              uint32_t *__restrict__ out_cnt) {
    if (dom.d_ne_row_ids) {
        const uint32_t stride = gridDim.x * 256u;
        for (uint32_t idx = blockIdx.x * 256u + threadIdx.x; idx < dom.ne_rows; idx += stride) {
            GatherStrOrdRowDev(static_cast<uint64_t>(dom.d_ne_row_ids[idx]), filt, ord0_codes,
                               wtab_code, wtab_rank, rank_need, rank_taken, k1d,
                               out_cands, out_cnt);
        }
    } else {
        const uint32_t blk_idx = blockIdx.x >> dom.sub_shift;
        const uint32_t sub = blockIdx.x & ((1u << dom.sub_shift) - 1u);
        const uint32_t blk_id = dom.d_active_blks[blk_idx];
        const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                                 static_cast<uint64_t>(sub) * static_cast<uint64_t>(dom.sub_rows);
        uint64_t r_end = r_start + static_cast<uint64_t>(dom.sub_rows);
        if (r_end > dom.row_count) r_end = dom.row_count;
        for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
            GatherStrOrdRowDev(r, filt, ord0_codes, wtab_code, wtab_rank,
                               rank_need, rank_taken, k1d, out_cands, out_cnt);
        }
    }
}

// ============================================================================
// 3. ResSelectiveGroupedTopN Kernels (Selective Multi-Predicate Grouped COUNT(*))
// ============================================================================
constexpr uint32_t kMaxSelSurvRows = 8u << 20;   // 8,388,608 surviving rows
constexpr uint32_t kMaxDirectGroups = 262144u;   // 262,144 groups direct D2H cap

struct DevSelFilter {
    uint32_t num_preds = 0;
    DevFixedPredParam preds[8]{};
    const uint32_t *ne_codes = nullptr;
};

__device__ __forceinline__ bool EvalSelFilterDev(const DevSelFilter &f, uint64_t r) {
    if (!EvalFixedPredsDev(f.num_preds, f.preds, r)) return false;
    if (f.ne_codes) {
        const uint32_t c = f.ne_codes[r];
        if (c == 0u || c == 0xFFFFFFFFu) return false;
    }
    return true;
}

// Block-compacted filter kernel (wave32/wave64 safe shared-mem exclusive prefix sum):
// At most 1 global atomic per 256 rows -> minimal contention!
__global__ void ResSelFilterCompactKernel(DevDomainDesc dom, DevSelFilter filt,
                                          uint32_t max_surv,
                                          uint32_t *__restrict__ out_rids,
                                          uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_base;
    const uint32_t tx = threadIdx.x;

    if (dom.d_ne_row_ids) {
        const uint32_t stride = gridDim.x * 256u;
        const uint32_t tiles = (dom.ne_rows + stride - 1u) / stride;
        for (uint32_t t = 0u; t < tiles; ++t) {
            const uint32_t idx = t * stride + blockIdx.x * 256u + tx;
            uint32_t rid = 0u;
            uint32_t pass = 0u;
            if (idx < dom.ne_rows) {
                rid = dom.d_ne_row_ids[idx];
                if (EvalSelFilterDev(filt, static_cast<uint64_t>(rid))) pass = 1u;
            }
            s_scan[tx] = pass;
            __syncthreads();
            for (uint32_t off = 1u; off < 256u; off <<= 1u) {
                const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
                __syncthreads();
                s_scan[tx] += add;
                __syncthreads();
            }
            if (tx == 255u) {
                const uint32_t tot = s_scan[255u];
                s_base = (tot > 0u) ? atomicAdd(out_cnt, tot) : 0u;
            }
            __syncthreads();
            if (pass) {
                const uint32_t pos = s_base + (s_scan[tx] - 1u);
                if (pos < max_surv) out_rids[pos] = rid;
            }
            __syncthreads();
        }
    } else {
        const uint32_t blk_idx = blockIdx.x >> dom.sub_shift;
        const uint32_t sub = blockIdx.x & ((1u << dom.sub_shift) - 1u);
        const uint32_t blk_id = dom.d_active_blks[blk_idx];
        const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                                 static_cast<uint64_t>(sub) * static_cast<uint64_t>(dom.sub_rows);
        uint64_t r_end = r_start + static_cast<uint64_t>(dom.sub_rows);
        if (r_end > dom.row_count) r_end = dom.row_count;
        for (uint64_t tile = r_start; tile < r_end; tile += 256ULL) {
            const uint64_t r = tile + tx;
            uint32_t pass = 0u;
            if (r < r_end && EvalSelFilterDev(filt, r)) pass = 1u;
            s_scan[tx] = pass;
            __syncthreads();
            for (uint32_t off = 1u; off < 256u; off <<= 1u) {
                const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
                __syncthreads();
                s_scan[tx] += add;
                __syncthreads();
            }
            if (tx == 255u) {
                const uint32_t tot = s_scan[255u];
                s_base = (tot > 0u) ? atomicAdd(out_cnt, tot) : 0u;
            }
            __syncthreads();
            if (pass) {
                const uint32_t pos = s_base + (s_scan[tx] - 1u);
                if (pos < max_surv) out_rids[pos] = static_cast<uint32_t>(r);
            }
            __syncthreads();
        }
    }
}

struct DevSelKeyParams {
    uint32_t num_int_keys = 0;
    DevFixedColView int_cols[3]{};
    int32_t int_tr[3]{};

    uint32_t num_str_keys = 0;
    const uint32_t *str_codes[2]{};
};

struct DevSelKey {
    int64_t ik[3];
    uint32_t sc[2];
    uint8_t ivmask;
};

__device__ __forceinline__ DevSelKey ExtractSelKeyDev(const DevSelKeyParams &kp, uint64_t r) {
    DevSelKey k{};
    k.ik[0] = 0; k.ik[1] = 0; k.ik[2] = 0;
    k.sc[0] = 0u; k.sc[1] = 0u;
    k.ivmask = 0u;
    for (uint32_t i = 0; i < kp.num_int_keys; ++i) {
        const DevFixedColView &c = kp.int_cols[i];
        if (!c.d_valid || c.d_valid[r]) {
            k.ivmask |= static_cast<uint8_t>(1u << i);
            k.ik[i] = TransformIntDev(ReadFixedValDev(c.d_data, c.width, r), kp.int_tr[i]);
        }
    }
    if (kp.num_str_keys >= 1u) {
        k.sc[0] = kp.str_codes[0][r];
    }
    if (kp.num_str_keys >= 2u) {
        k.sc[1] = kp.str_codes[1][r];
    }
    return k;
}

__device__ __forceinline__ bool SelKeyEqDev(const DevSelKey &a, const DevSelKey &b) {
    return a.ivmask == b.ivmask &&
           a.ik[0] == b.ik[0] && a.ik[1] == b.ik[1] && a.ik[2] == b.ik[2] &&
           a.sc[0] == b.sc[0] && a.sc[1] == b.sc[1];
}

__device__ __forceinline__ uint64_t HashSelKeyDev(const DevSelKey &k) {
    uint64_t h = Mix64Dev(static_cast<uint64_t>(k.ik[0]) ^ 0x9E3779B97F4A7C15ULL);
    h = Mix64Dev(h ^ (static_cast<uint64_t>(k.ik[1]) + 0x517CC1B727220A95ULL));
    h = Mix64Dev(h ^ (static_cast<uint64_t>(k.ik[2]) + 0x94D049BB133111EBULL));
    const uint64_t sp = (static_cast<uint64_t>(k.sc[0]) << 32) | static_cast<uint64_t>(k.sc[1]);
    h = Mix64Dev(h ^ sp ^ (static_cast<uint64_t>(k.ivmask) * 0xD6E8FEB86659FD93ULL));
    return h;
}

struct ResSelGroupSlot {
    uint32_t owner_idx_plus1; // 0 = empty; else (idx_in_surv_rids + 1u)
    uint32_t _pad;
    uint64_t count;
};
static_assert(sizeof(ResSelGroupSlot) == 16);

struct ResSelGroupOut {
    int64_t ik[3];
    uint64_t count;
    uint32_t sc[2];
    uint8_t ivmask;
    uint8_t _pad[7];
};
static_assert(sizeof(ResSelGroupOut) == 48);

// Spin-free single-CAS grouped COUNT(*) insert over immutable d_surv_rids!
__global__ void ResSelGroupInsertKernel(const uint32_t *__restrict__ surv_rids,
                                        uint32_t surv_cnt,
                                        DevSelKeyParams kp,
                                        ResSelGroupSlot *__restrict__ table,
                                        uint32_t mask,
                                        uint32_t *__restrict__ retry) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += stride) {
        const uint64_t r = static_cast<uint64_t>(surv_rids[i]);
        const DevSelKey key = ExtractSelKeyDev(kp, r);
        const uint64_t h = HashSelKeyDev(key);
        const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & mask;

        bool inserted = false;
        for (uint32_t p = 0u; p < 1024u; ++p) {
            const uint32_t s = (base + p) & mask;
            uint32_t cur = __hip_atomic_load(&table[s].owner_idx_plus1,
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0u) {
                const uint32_t prev = atomicCAS(&table[s].owner_idx_plus1, 0u, i + 1u);
                if (prev == 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    inserted = true;
                    break;
                }
                cur = prev;
            }
            const uint64_t owner_r = static_cast<uint64_t>(surv_rids[cur - 1u]);
            const DevSelKey okey = ExtractSelKeyDev(kp, owner_r);
            if (SelKeyEqDev(key, okey)) {
                atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                inserted = true;
                break;
            }
        }
        if (!inserted) {
            atomicOr(retry, 1u);
        }
    }
}

__global__ void ResSelCountAndHistKernel(const ResSelGroupSlot *__restrict__ table,
                                         uint32_t cap,
                                         uint32_t *__restrict__ occ_cnt,
                                         uint32_t *__restrict__ hist64) {
    __shared__ uint32_t sh[64];
    __shared__ uint32_t s_occ[256];
    const uint32_t tx = threadIdx.x;
    if (tx < 64u) sh[tx] = 0u;
    __syncthreads();

    uint32_t loc_occ = 0u;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + tx; i < cap; i += stride) {
        if (table[i].owner_idx_plus1 != 0u) {
            const uint64_t c = table[i].count;
            if (c > 0ULL) {
                ++loc_occ;
                const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
                atomicAdd(sh + bin, 1u);
            }
        }
    }
    s_occ[tx] = loc_occ;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_occ[tx] += s_occ[tx + off];
        __syncthreads();
    }
    if (tx == 0u && s_occ[0] > 0u) atomicAdd(occ_cnt, s_occ[0]);
    if (tx < 64u && sh[tx] > 0u) atomicAdd(hist64 + tx, sh[tx]);
}

__global__ void ResSelHist256CountKernel(const ResSelGroupSlot *__restrict__ table,
                                         uint32_t cap,
                                         uint64_t lo_c, uint64_t hi_c,
                                         uint32_t shift, uint64_t base_hi,
                                         uint32_t *__restrict__ hist256) {
    __shared__ uint32_t sh[256];
    const uint32_t tx = threadIdx.x;
    sh[tx] = 0u;
    __syncthreads();

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + tx; i < cap; i += stride) {
        if (table[i].owner_idx_plus1 == 0u) continue;
        const uint64_t c = table[i].count;
        if (c >= lo_c && c <= hi_c) {
            const uint32_t bin = static_cast<uint32_t>((c >> shift) - base_hi) & 255u;
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (sh[tx] > 0u) atomicAdd(hist256 + tx, sh[tx]);
}

__global__ void ResSelCollectKernel(const ResSelGroupSlot *__restrict__ table,
                                    uint32_t cap,
                                    const uint32_t *__restrict__ surv_rids,
                                    DevSelKeyParams kp,
                                    uint64_t min_cnt,
                                    uint32_t eq_cap,
                                    ResSelGroupOut *__restrict__ out_groups,
                                    uint32_t *__restrict__ out_cnt,
                                    uint32_t *__restrict__ eq_taken) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += stride) {
        const uint32_t owner_p1 = table[i].owner_idx_plus1;
        if (owner_p1 == 0u) continue;
        const uint64_t c = table[i].count;
        if (c < min_cnt) continue;
        if (c == min_cnt && eq_cap != 0xFFFFFFFFu) {
            if (atomicAdd(eq_taken, 1u) >= eq_cap) continue;
        }
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kMaxDirectGroups) {
            const uint64_t r = static_cast<uint64_t>(surv_rids[owner_p1 - 1u]);
            const DevSelKey k = ExtractSelKeyDev(kp, r);
            ResSelGroupOut g{};
            g.ik[0] = k.ik[0];
            g.ik[1] = k.ik[1];
            g.ik[2] = k.ik[2];
            g.count = c;
            g.sc[0] = k.sc[0];
            g.sc[1] = k.sc[1];
            g.ivmask = k.ivmask;
            out_groups[pos] = g;
        }
    }
}

// ============================================================================
// 4. Flexible COL_VARCHAR_NATIVE_COMP + COL_FIXED_COMP Kernels & Helpers
// ============================================================================
struct FlexTopNFilterPack {
    uint32_t num_preds = 0u;
    DevFixedPredParam preds[8]{};
    FlexStrColDev ne_col{};
    FlexStrColDev like_col{};
    const uint64_t *like_mask = nullptr;
    int32_t like_len = 0;
    int32_t like_negate = 0;
};

struct FlexTopNRowCand {
    int64_t k0;
    int64_t k1;
    uint32_t row_id;
    uint8_t v0;
    uint8_t v1;
    uint8_t _pad[2];
};

struct FlexSelGroupSlot {
    uint64_t packed; // 0 = empty; else (uint64_t(h32) << 32) | uint64_t(row_id + 1u)
    uint64_t count;
};

struct FlexSelGroupOut {
    int64_t ik[3];
    uint64_t count;
    uint64_t s0_pfx;
    uint32_t row_id;
    uint8_t ivmask;
    uint8_t case_active;
    uint8_t s0_null;
    uint8_t _pad;
};
static_assert(sizeof(FlexSelGroupOut) == 48u);

struct DevCasePred {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    int64_t val = 0LL;
    int32_t op = RP_EQ;
    uint8_t width = 8u;
    uint8_t _pad[3]{};
};
static_assert(sizeof(DevCasePred) == 32u);

struct FlexSelKeyPack {
    uint32_t num_int_keys = 0u;
    DevFixedColView int_cols[3]{};
    int32_t int_tr[3]{};
    uint32_t num_str_keys = 0u;
    FlexStrColDev str_cols[2]{};
    uint32_t num_case_preds = 0u;
    uint32_t case_else_len = 0u;
    DevCasePred case_preds[4]{};
    const uint8_t *d_case_else = nullptr;
    uint64_t case_else_hash = 0xBF58476D1CE4E5B9ULL;
    uint64_t case_else_pfx = 0ULL;
};
static_assert(sizeof(FlexSelKeyPack) <= 1024u);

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

__device__ __forceinline__ bool EvalCasePredValDev(int64_t v, int32_t op, int64_t rhs) {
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

__device__ __forceinline__ VarcharNativeRowSpan ReadFlexStrRowWithHintDev(
    const FlexStrColDev &col, uint64_t row_id, uint32_t &seg_hint,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    if (col.kind == 1) {
        const VNativeColView &v = col.vn;
        uint32_t si = seg_hint;
        if (si < v.num_segs) {
            const uint64_t rs = v.d_segs[si].row_start;
            const uint64_t re = rs + static_cast<uint64_t>(v.d_segs[si].row_count);
            if (row_id >= rs && row_id < re) {
                return ReadVNativeSegRowDev(v, si, static_cast<uint32_t>(row_id - rs), sym_out,
                                            slen_out);
            }
            if (row_id >= re) {
                while (si + 1u < v.num_segs) {
                    ++si;
                    const uint64_t nrs = v.d_segs[si].row_start;
                    const uint64_t nre = nrs + static_cast<uint64_t>(v.d_segs[si].row_count);
                    if (row_id < nre) {
                        seg_hint = si;
                        if (row_id >= nrs) {
                            return ReadVNativeSegRowDev(v, si, static_cast<uint32_t>(row_id - nrs),
                                                        sym_out, slen_out);
                        }
                        break;
                    }
                }
            }
        }
        uint32_t r_in_seg = 0u;
        const uint32_t found = FindVNativeSegDev(v, row_id, r_in_seg);
        if (found == 0xFFFFFFFFu) {
            VarcharNativeRowSpan nul{};
            nul.is_null = 1u;
            return nul;
        }
        seg_hint = found;
        return ReadVNativeSegRowDev(v, found, r_in_seg, sym_out, slen_out);
    }
    return ReadFlexStrRowDev(col, row_id, sym_out, slen_out);
}

__device__ __forceinline__ bool EvalFlexTopNRowFilter(const FlexTopNFilterPack &f, uint32_t rid,
                                                      const uint64_t *sm_like_mask,
                                                      uint32_t &ne_seg_hint,
                                                      uint32_t &like_seg_hint) {
    for (uint32_t p = 0u; p < f.num_preds; ++p) {
        const DevFixedPredParam &pr = f.preds[p];
        if (pr.d_valid && !pr.d_valid[rid]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, static_cast<uint64_t>(rid));
        if (!EvalPredValDev(v, pr.op, pr.in_count, pr.vals)) return false;
    }
    if (f.ne_col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp =
            ReadFlexStrRowWithHintDev(f.ne_col, rid, ne_seg_hint, sym, slen);
        if (sp.is_null || sp.len == 0u) return false;
    }
    if (f.like_col.kind != 0) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp =
            ReadFlexStrRowWithHintDev(f.like_col, rid, like_seg_hint, sym, slen);
        if (!VNativeSpanContainsDev(sp, sym, slen, sm_like_mask, f.like_len, f.like_negate)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool EvalFlexTopNRowFilter(const FlexTopNFilterPack &f, uint32_t rid,
                                                      const uint64_t *sm_like_mask) {
    uint32_t ne_hint = 0xFFFFFFFFu;
    uint32_t like_hint = 0xFFFFFFFFu;
    return EvalFlexTopNRowFilter(f, rid, sm_like_mask, ne_hint, like_hint);
}

__device__ __forceinline__ uint64_t OrdKeyToU64(int64_t v, int32_t desc) {
    const uint64_t u = static_cast<uint64_t>(v) ^ (1ULL << 63u);
    return desc ? (~u) : u;
}

__global__ void FlexTopNWaveCollectKernel(const uint32_t *__restrict__ active_blks,
                                          uint32_t num_blks, uint32_t sub_shift,
                                          uint64_t row_count,
                                          FlexTopNFilterPack filt, DevFixedColView ord0,
                                          int32_t desc0, int32_t has_ord1_fixed,
                                          DevFixedColView ord1, int32_t has_cut, uint64_t cut_u,
                                          FlexTopNRowCand *__restrict__ out_cands,
                                          uint32_t max_cands, uint32_t *__restrict__ out_cnt) {
    __shared__ uint64_t sm_like[256];
    __shared__ uint32_t s_ne_seg0;
    __shared__ uint32_t s_like_seg0;
    if (filt.like_col.kind != 0 && filt.like_mask) {
        sm_like[threadIdx.x] = filt.like_mask[threadIdx.x];
    }
    __syncthreads();

    const uint32_t sub_per_blk = 1u << sub_shift;
    const uint32_t sub_mask = sub_per_blk - 1u;
    const uint64_t sub_rows = 65536ULL >> sub_shift;
    const uint32_t total_subs = num_blks << sub_shift;

    for (uint32_t sub_id = blockIdx.x; sub_id < total_subs; sub_id += gridDim.x) {
        const uint32_t bi = sub_id >> sub_shift;
        const uint32_t si = sub_id & sub_mask;
        const uint64_t s0 =
            static_cast<uint64_t>(active_blks[bi]) * 65536ULL + static_cast<uint64_t>(si) * sub_rows;
        if (s0 >= row_count) continue;
        const uint64_t s1 = (s0 + sub_rows < row_count) ? (s0 + sub_rows) : row_count;

        if (threadIdx.x == 0u) {
            uint32_t dummy = 0u;
            s_ne_seg0 = (filt.ne_col.kind == 1) ? FindVNativeSegDev(filt.ne_col.vn, s0, dummy)
                                                : 0xFFFFFFFFu;
            s_like_seg0 = (filt.like_col.kind == 1)
                              ? FindVNativeSegDev(filt.like_col.vn, s0, dummy)
                              : 0xFFFFFFFFu;
        }
        __syncthreads();

        uint32_t ne_seg_hint = s_ne_seg0;
        uint32_t like_seg_hint = s_like_seg0;
        for (uint64_t r = s0 + threadIdx.x; r < s1; r += 256ULL) {
            const uint32_t rid = static_cast<uint32_t>(r);
            uint8_t v0 = 0u;
            int64_t k0 = 0LL;
            if (has_cut) {
                v0 = (!ord0.d_valid || ord0.d_valid[rid] != 0u) ? 1u : 0u;
                if (!v0) continue; // cut_u only set when >= window non-null candidates exist
                k0 = ReadFixedValDev(ord0.d_data, ord0.width, r);
                if (OrdKeyToU64(k0, desc0) > cut_u) continue;
            }
            if (!EvalFlexTopNRowFilter(filt, rid, sm_like, ne_seg_hint, like_seg_hint)) continue;
            if (!has_cut) {
                v0 = (!ord0.d_valid || ord0.d_valid[rid] != 0u) ? 1u : 0u;
                k0 = v0 ? ReadFixedValDev(ord0.d_data, ord0.width, r) : 0LL;
            }
            uint8_t v1 = 0u;
            int64_t k1 = 0LL;
            if (has_ord1_fixed) {
                v1 = (!ord1.d_valid || ord1.d_valid[rid] != 0u) ? 1u : 0u;
                k1 = v1 ? ReadFixedValDev(ord1.d_data, ord1.width, r) : 0LL;
            }
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < max_cands) {
                out_cands[pos] = {k0, k1, rid, v0, v1, {0, 0}};
            }
        }
        __syncthreads();
    }
}

__global__ void FlexTopNMeasureLensKernel(FlexStrColDev col, const uint32_t *__restrict__ rids,
                                          uint32_t n, uint32_t *__restrict__ out_lens,
                                          uint8_t *__restrict__ out_nulls) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadFlexStrRowDev(col, rids[i], sym, slen);
    out_nulls[i] = sp.is_null;
    out_lens[i] = VNativeRowDecodedLenDev(sp, slen);
}

__global__ void FlexTopNCopyBytesKernel(FlexStrColDev col, const uint32_t *__restrict__ rids,
                                        const uint32_t *__restrict__ offs, uint32_t n,
                                        uint8_t *__restrict__ out_bytes) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadFlexStrRowDev(col, rids[i], sym, slen);
    if (!sp.is_null && sp.len > 0u) {
        (void)VNativeRowCopyBytesDev(sp, sym, slen, out_bytes, offs[i]);
    }
}

static bool FetchTopNFlexStrings(const FlexStrColDev &col, const std::vector<uint32_t> &rids,
                                 hipStream_t stream, std::vector<std::vector<uint8_t>> &out_strs,
                                 std::vector<uint8_t> &out_nulls,
                                 uint8_t *scratch_dev = nullptr, size_t scratch_cap = 0u,
                                 uint8_t *h_meta = nullptr, size_t h_meta_cap = 0u) {
    const uint32_t n = static_cast<uint32_t>(rids.size());
    out_strs.assign(n, {});
    out_nulls.assign(n, 0u);
    if (n == 0u) return true;
    struct LocalDev {
        void *ptr = nullptr;
        ~LocalDev() {
            if (ptr) (void)hipFree(ptr);
        }
    };
    const size_t meta_sz =
        Align256(size_t(n) * sizeof(uint32_t)) * 3u + Align256(size_t(n)) + 256u;
    LocalDev mbuf;
    uint8_t *mbase = nullptr;
    size_t mavail = 0u;
    if (scratch_dev != nullptr && scratch_cap >= meta_sz) {
        mbase = scratch_dev;
        mavail = scratch_cap;
    } else {
        if (hipMalloc(&mbuf.ptr, meta_sz) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        mbase = static_cast<uint8_t *>(mbuf.ptr);
        mavail = meta_sz;
    }
    BumpAlloc ba(mbase, mavail);
    uint32_t *d_rids = ba.Alloc<uint32_t>(n);
    uint32_t *d_lens = ba.Alloc<uint32_t>(n);
    uint32_t *d_offs = ba.Alloc<uint32_t>(n);
    uint8_t *d_nulls = ba.Alloc<uint8_t>(n);
    if (!d_rids || !d_lens || !d_offs || !d_nulls) return false;

    const size_t rids_bytes = size_t(n) * sizeof(uint32_t);
    const size_t nulls_bytes = size_t(n);
    const bool use_pinned_meta =
        (h_meta != nullptr && h_meta_cap >= Align256(rids_bytes) + Align256(nulls_bytes));
    if (use_pinned_meta) {
        std::memcpy(h_meta, rids.data(), rids_bytes);
        if (hipMemcpyAsync(d_rids, h_meta, rids_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            return false;
        }
    } else if (hipMemcpyAsync(d_rids, rids.data(), rids_bytes, hipMemcpyHostToDevice, stream) !=
               hipSuccess) {
        return false;
    }
    const unsigned blks = (n + 255u) / 256u;
    FlexTopNMeasureLensKernel<<<blks, 256, 0, stream>>>(col, d_rids, n, d_lens, d_nulls);
    std::vector<uint32_t> h_lens(n, 0u);
    if (use_pinned_meta) {
        uint8_t *h_nulls_p = h_meta + Align256(rids_bytes);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta, d_lens, rids_bytes, hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_nulls_p, d_nulls, nulls_bytes, hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        std::memcpy(h_lens.data(), h_meta, rids_bytes);
        std::memcpy(out_nulls.data(), h_nulls_p, nulls_bytes);
    } else if (hipGetLastError() != hipSuccess ||
               hipMemcpyAsync(h_lens.data(), d_lens, rids_bytes, hipMemcpyDeviceToHost, stream) !=
                   hipSuccess ||
               hipMemcpyAsync(out_nulls.data(), d_nulls, nulls_bytes, hipMemcpyDeviceToHost,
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
    LocalDev pbuf;
    uint8_t *d_pay = ba.Alloc<uint8_t>(static_cast<size_t>(tot));
    if (!d_pay) {
        if (hipMalloc(&pbuf.ptr, static_cast<size_t>(tot)) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        d_pay = static_cast<uint8_t *>(pbuf.ptr);
    }
    if (use_pinned_meta) {
        std::memcpy(h_meta, h_offs.data(), rids_bytes);
        if (hipMemcpyAsync(d_offs, h_meta, rids_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            return false;
        }
    } else if (hipMemcpyAsync(d_offs, h_offs.data(), rids_bytes, hipMemcpyHostToDevice, stream) !=
               hipSuccess) {
        return false;
    }
    FlexTopNCopyBytesKernel<<<blks, 256, 0, stream>>>(col, d_rids, d_offs, n, d_pay);
    const bool use_pinned_pay = (h_meta != nullptr && static_cast<size_t>(tot) <= h_meta_cap);
    std::vector<uint8_t> h_flat;
    const uint8_t *src_flat = nullptr;
    if (use_pinned_pay) {
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta, d_pay, static_cast<size_t>(tot), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        src_flat = h_meta;
    } else {
        h_flat.resize(static_cast<size_t>(tot));
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_flat.data(), d_pay, static_cast<size_t>(tot), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        src_flat = h_flat.data();
    }
    for (uint32_t i = 0u; i < n; ++i) {
        if (!out_nulls[i] && h_lens[i] > 0u) {
            out_strs[i].assign(src_flat + h_offs[i], src_flat + h_offs[i] + h_lens[i]);
        }
    }
    return true;
}

static int RunFilteredTopNFixedPrimaryFlex(
    const ResFilteredTopNSpec *spec, const GpuFixedCol *const pred_cols[4],
    const GpuFixedCol *ord0_col, const GpuFixedCol *ord1_fixed,
    const GpuColEntry *e_like, const GpuColEntry *e_ne, const GpuColEntry *e_ord1,
    const GpuColEntry *e_emit, uint32_t *out_row_ids, uint32_t *out_count,
    uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit, void *str_ctx) {
    std::vector<uint32_t> active_blks;
    SelectActiveBlocks(spec->row_count, spec->num_preds, spec->preds, pred_cols, active_blks);
    if (active_blks.empty()) {
        *out_count = 0u;
        return 0;
    }

    const int32_t desc0 = spec->order_desc[0];
    const uint32_t total_blks = static_cast<uint32_t>((spec->row_count + 65535ULL) / 65536ULL);
    struct BlkOrd {
        uint32_t blk;
        uint64_t best_u;
        bool has_mm;
    };
    std::vector<BlkOrd> ordered;
    ordered.reserve(active_blks.size());
    const bool have_zm =
        (ord0_col->h_blk_min.size() >= total_blks && ord0_col->h_blk_max.size() >= total_blks);
    for (uint32_t b : active_blks) {
        BlkOrd bo{b, 0ULL, false};
        if (have_zm) {
            const int64_t bmin = ord0_col->h_blk_min[b];
            const int64_t bmax = ord0_col->h_blk_max[b];
            if (bmin <= bmax) {
                const uint64_t umin = static_cast<uint64_t>(bmin) ^ (1ULL << 63u);
                const uint64_t umax = static_cast<uint64_t>(bmax) ^ (1ULL << 63u);
                bo.best_u = desc0 ? (~umax) : umin;
                bo.has_mm = true;
            }
        }
        ordered.push_back(bo);
    }
    if (have_zm) {
        std::sort(ordered.begin(), ordered.end(), [](const BlkOrd &a, const BlkOrd &b) {
            if (a.has_mm != b.has_mm) return !a.has_mm; // unknown-bounds blocks scanned first
            if (a.best_u != b.best_u) return a.best_u < b.best_u;
            return a.blk < b.blk;
        });
    }
    std::vector<uint32_t> sorted_blks(ordered.size());
    for (size_t i = 0u; i < ordered.size(); ++i) sorted_blks[i] = ordered[i].blk;

    constexpr uint32_t kMaxFlexTopNCands = 131072u;
    const size_t need = Align256(sorted_blks.size() * sizeof(uint32_t)) +
                        Align256(size_t(kMaxFlexTopNCands) * sizeof(FlexTopNRowCand)) + 8192u;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_blks = ba.Alloc<uint32_t>(sorted_blks.size());
    uint64_t *d_lmask = ba.Alloc<uint64_t>(256u);
    FlexTopNRowCand *d_cands = ba.Alloc<FlexTopNRowCand>(kMaxFlexTopNCands);
    uint32_t *d_cnt = ba.Alloc<uint32_t>(1u);
    if (!d_blks || !d_lmask || !d_cands || !d_cnt) return 1;

    if (hipMemcpyAsync(d_blks, sorted_blks.data(), sorted_blks.size() * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return -1;
    }

    FlexTopNFilterPack filt{};
    filt.num_preds = spec->num_preds;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) {
        filt.preds[p].d_data = pred_cols[p]->d_data;
        filt.preds[p].d_valid = pred_cols[p]->has_null ? pred_cols[p]->d_valid : nullptr;
        filt.preds[p].width = pred_cols[p]->width;
        filt.preds[p].op = spec->preds[p].op;
        filt.preds[p].in_count = spec->preds[p].in_count;
        for (int k = 0; k < 8; ++k) filt.preds[p].vals[k] = spec->preds[p].vals[k];
    }
    if (e_ne) {
        filt.ne_col = MakeFlexStrColDev(e_ne);
        if (filt.ne_col.kind == 0) return 1;
    }
    if (e_like) {
        filt.like_col = MakeFlexStrColDev(e_like);
        if (filt.like_col.kind == 0) return 1;
        filt.like_mask = d_lmask;
        filt.like_len = static_cast<int32_t>(spec->like_len);
        filt.like_negate = spec->like_negate ? 1 : 0;
        uint64_t h_lm[256]{};
        BuildShiftAndMask64(spec->like_lit, spec->like_len, false, h_lm);
        if (hipMemcpyAsync(d_lmask, h_lm, sizeof(h_lm), hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            return -1;
        }
    }

    DevFixedColView ord0_v{ord0_col->d_data, ord0_col->has_null ? ord0_col->d_valid : nullptr,
                           ord0_col->width, {}};
    DevFixedColView ord1_v{};
    const int32_t has_ord1_fixed = (spec->num_order_keys == 2u && !spec->order_is_str[1]) ? 1 : 0;
    if (has_ord1_fixed) {
        ord1_v = {ord1_fixed->d_data, ord1_fixed->has_null ? ord1_fixed->d_valid : nullptr,
                  ord1_fixed->width, {}};
    }

    auto ord0_u = [desc0](int64_t v) -> uint64_t {
        const uint64_t u = static_cast<uint64_t>(v) ^ (1ULL << 63u);
        return desc0 ? (~u) : u;
    };

    std::vector<FlexTopNRowCand> accum;
    uint32_t valid_accum = 0u;
    bool has_cut = false;
    uint64_t cut_u = UINT64_MAX;
    const uint32_t nblks = static_cast<uint32_t>(sorted_blks.size());
    uint32_t pos_b = 0u;
    uint32_t wave_sz = 256u;
    uint32_t no_cut_take_b = 1u;

    while (pos_b < nblks) {
        if (has_cut && have_zm && ordered[pos_b].has_mm && ordered[pos_b].best_u > cut_u) {
            // Strict '>' guarantees 100% tie-safety across secondary ORDER BY keys.
            break;
        }
        uint32_t take_b = 1u;
        if (has_cut) {
            uint32_t limit_b = nblks;
            if (have_zm) {
                limit_b = pos_b;
                while (limit_b < nblks &&
                       (!ordered[limit_b].has_mm || ordered[limit_b].best_u <= cut_u)) {
                    ++limit_b;
                }
            }
            const uint32_t rem = limit_b - pos_b;
            take_b = std::min<uint32_t>(rem, wave_sz);
            if (take_b == 0u) break;
        } else {
            take_b = std::min<uint32_t>(no_cut_take_b, nblks - pos_b);
        }
        // Split each 64K block into fine sub-tiles (64..8 per block) so even take_b=1 saturates
        // modern multi-CU GPUs and keeps each sub-tile within 1-2 VARCHAR segments.
        const uint32_t sub_shift =
            (take_b <= 8u) ? 6u : ((take_b <= 32u) ? 5u : ((take_b <= 128u) ? 4u : 3u));
        if (hipMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        const unsigned grid = std::min<unsigned>(take_b << sub_shift, 4096u);
        FlexTopNWaveCollectKernel<<<grid, 256, 0, stream>>>(
            d_blks + pos_b, take_b, sub_shift, spec->row_count, filt, ord0_v, desc0,
            has_ord1_fixed, ord1_v, has_cut ? 1 : 0, cut_u, d_cands, kMaxFlexTopNCands, d_cnt);
        uint32_t *h_got = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_got, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        const uint32_t got = *h_got;
        if (got > kMaxFlexTopNCands) {
            if (take_b > 1u) {
                wave_sz = 1u;
                no_cut_take_b = 1u;
                continue;
            }
            return 1;
        }
        if (got > 0u) {
            const size_t prev = accum.size();
            const size_t copy_bytes = size_t(got) * sizeof(FlexTopNRowCand);
            accum.resize(prev + got);
            if (sc.h_meta() && copy_bytes <= sc.h_meta_cap()) {
                if (hipMemcpyAsync(sc.h_meta(), d_cands, copy_bytes, hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                std::memcpy(accum.data() + prev, sc.h_meta(), copy_bytes);
            } else if (hipMemcpyAsync(accum.data() + prev, d_cands, copy_bytes,
                                      hipMemcpyDeviceToHost, stream) != hipSuccess ||
                       hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            for (uint32_t i = 0u; i < got; ++i) {
                if (accum[prev + i].v0 != 0u) ++valid_accum;
            }
            // Prune accum keeping all ties at window-th ord0 key!
            if (valid_accum >= spec->window) {
                std::sort(accum.begin(), accum.end(), [&](const FlexTopNRowCand &a,
                                                          const FlexTopNRowCand &b) {
                    if (a.v0 != b.v0) return a.v0 > b.v0;
                    if (a.v0 && a.k0 != b.k0) return desc0 ? (a.k0 > b.k0) : (a.k0 < b.k0);
                    return a.row_id < b.row_id;
                });
                const uint64_t kth_u = ord0_u(accum[spec->window - 1u].k0);
                has_cut = true;
                cut_u = kth_u;
                size_t keep_n = spec->window;
                while (keep_n < accum.size() && accum[keep_n].v0 != 0u &&
                       ord0_u(accum[keep_n].k0) == kth_u) {
                    ++keep_n;
                }
                if (keep_n > 65536u) return 1;
                accum.resize(keep_n);
                valid_accum = static_cast<uint32_t>(keep_n);
            }
        }
        pos_b += take_b;
        if (!has_cut) {
            if (got < 4096u && no_cut_take_b < 16u) no_cut_take_b <<= 1u;
        } else if (wave_sz < 512u) {
            wave_sz <<= 1u;
        }
    }

    if (accum.empty()) {
        *out_count = 0u;
        return 0;
    }

    const int32_t desc1 = (spec->num_order_keys == 2u) ? spec->order_desc[1] : 0;
    if (spec->num_order_keys == 2u && spec->order_is_str[1]) {
        const FlexStrColDev s1_dev = MakeFlexStrColDev(e_ord1);
        if (s1_dev.kind == 0) return 1;
        std::vector<uint32_t> rids(accum.size());
        for (size_t i = 0u; i < accum.size(); ++i) rids[i] = accum[i].row_id;
        std::vector<std::vector<uint8_t>> s1_strs;
        std::vector<uint8_t> s1_nulls;
        if (!FetchTopNFlexStrings(s1_dev, rids, stream, s1_strs, s1_nulls, sc.d_base(),
                                  sc.d_cap(), sc.h_meta(), sc.h_meta_cap())) {
            return -1;
        }
        std::vector<uint32_t> idx(accum.size());
        for (size_t i = 0u; i < accum.size(); ++i) idx[i] = static_cast<uint32_t>(i);
        std::sort(idx.begin(), idx.end(), [&](uint32_t ia, uint32_t ib) {
            const auto &a = accum[ia];
            const auto &b = accum[ib];
            if (a.v0 != b.v0) return a.v0 > b.v0;
            if (a.v0 && a.k0 != b.k0) return desc0 ? (a.k0 > b.k0) : (a.k0 < b.k0);
            if (s1_nulls[ia] != s1_nulls[ib]) return s1_nulls[ia] == 0u;
            if (!s1_nulls[ia] && s1_strs[ia] != s1_strs[ib]) {
                return desc1 ? (s1_strs[ia] > s1_strs[ib]) : (s1_strs[ia] < s1_strs[ib]);
            }
            return a.row_id < b.row_id;
        });
        const uint32_t take = std::min<uint32_t>(spec->window, static_cast<uint32_t>(idx.size()));
        std::vector<uint32_t> win_rids(take);
        for (uint32_t i = 0u; i < take; ++i) {
            win_rids[i] = accum[idx[i]].row_id;
            if (out_row_ids) out_row_ids[i] = win_rids[i];
        }
        *out_count = take;
        if (emit_str_col_idx != kNoCol && str_emit) {
            const FlexStrColDev em_dev = MakeFlexStrColDev(e_emit);
            if (em_dev.kind == 0) return 1;
            std::vector<std::vector<uint8_t>> estrs;
            std::vector<uint8_t> enulls;
            if (!FetchTopNFlexStrings(em_dev, win_rids, stream, estrs, enulls, sc.d_base(),
                                      sc.d_cap(), sc.h_meta(), sc.h_meta_cap())) {
                return -1;
            }
            for (uint32_t i = 0u; i < take; ++i) {
                const uint8_t *p = (!enulls[i] && !estrs[i].empty()) ? estrs[i].data() : nullptr;
                const uint32_t l = enulls[i] ? 0u : static_cast<uint32_t>(estrs[i].size());
                if (str_emit(str_ctx, win_rids[i], p, l, enulls[i] ? 1 : 0) != 0) return -1;
            }
        }
        return 0;
    }

    std::sort(accum.begin(), accum.end(), [&](const FlexTopNRowCand &a, const FlexTopNRowCand &b) {
        if (a.v0 != b.v0) return a.v0 > b.v0;
        if (a.v0 && a.k0 != b.k0) return desc0 ? (a.k0 > b.k0) : (a.k0 < b.k0);
        if (has_ord1_fixed) {
            if (a.v1 != b.v1) return a.v1 > b.v1;
            if (a.v1 && a.k1 != b.k1) return desc1 ? (a.k1 > b.k1) : (a.k1 < b.k1);
        }
        return a.row_id < b.row_id;
    });
    const uint32_t take = std::min<uint32_t>(spec->window, static_cast<uint32_t>(accum.size()));
    std::vector<uint32_t> win_rids(take);
    for (uint32_t i = 0u; i < take; ++i) {
        win_rids[i] = accum[i].row_id;
        if (out_row_ids) out_row_ids[i] = win_rids[i];
    }
    *out_count = take;
    if (emit_str_col_idx != kNoCol && str_emit) {
        const FlexStrColDev em_dev = MakeFlexStrColDev(e_emit);
        if (em_dev.kind == 0) return 1;
        std::vector<std::vector<uint8_t>> estrs;
        std::vector<uint8_t> enulls;
        if (!FetchTopNFlexStrings(em_dev, win_rids, stream, estrs, enulls, sc.d_base(),
                                  sc.d_cap(), sc.h_meta(), sc.h_meta_cap())) {
            return -1;
        }
        for (uint32_t i = 0u; i < take; ++i) {
            const uint8_t *p = (!enulls[i] && !estrs[i].empty()) ? estrs[i].data() : nullptr;
            const uint32_t l = enulls[i] ? 0u : static_cast<uint32_t>(estrs[i].size());
            if (str_emit(str_ctx, win_rids[i], p, l, enulls[i] ? 1 : 0) != 0) return -1;
        }
    }
    return 0;
}

__device__ __forceinline__ bool EvalCaseStr0Active(const FlexSelKeyPack &kp, uint32_t rid) {
    if (kp.num_case_preds == 0u) return true;
    for (uint32_t p = 0u; p < kp.num_case_preds; ++p) {
        const DevCasePred &pr = kp.case_preds[p];
        if (pr.d_valid && !pr.d_valid[rid]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, static_cast<uint64_t>(rid));
        if (!EvalCasePredValDev(v, pr.op, pr.val)) return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t HashFlexSelRow(const FlexSelKeyPack &kp, uint32_t rid,
                                                   int64_t ik_out[3], uint8_t &ivm_out,
                                                   uint8_t &case_act_out) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    uint8_t ivm = 0u;
    for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
        const DevFixedColView &c = kp.int_cols[k];
        if (!c.d_valid || c.d_valid[rid] != 0u) {
            const int64_t raw = ReadFixedValDev(c.d_data, c.width, static_cast<uint64_t>(rid));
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

    const bool cact = EvalCaseStr0Active(kp, rid);
    case_act_out = cact ? 1u : 0u;
    for (uint32_t k = 0u; k < kp.num_str_keys; ++k) {
        if (k == 0u && !cact) {
            // ELSE literal => exact byte hash matching VNativeRowHash64Dev
            h ^= kp.case_else_hash;
        } else {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadFlexStrRowDev(kp.str_cols[k], rid, sym, slen);
            h ^= VNativeRowHash64Dev(sp, sym, slen);
        }
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31u;
    }
    return h ? h : 1ULL;
}

__device__ __forceinline__ bool FlexSelRowsEqDev(const FlexSelKeyPack &kp, uint32_t ra,
                                                 const int64_t ik_b[3], uint8_t ivm_b,
                                                 uint8_t cact_b, uint32_t rb) {
    uint8_t ivm_a = 0u;
    for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
        const DevFixedColView &c = kp.int_cols[k];
        const uint8_t va = (!c.d_valid || c.d_valid[ra] != 0u) ? 1u : 0u;
        if (va != ((ivm_b >> k) & 1u)) return false;
        if (va) {
            const int64_t raw = ReadFixedValDev(c.d_data, c.width, static_cast<uint64_t>(ra));
            if (TransformIntDev(raw, kp.int_tr[k]) != ik_b[k]) return false;
            ivm_a |= static_cast<uint8_t>(1u << k);
        }
    }
    (void)ivm_a;
    const uint8_t cact_a = EvalCaseStr0Active(kp, ra) ? 1u : 0u;
    for (uint32_t k = 0u; k < kp.num_str_keys; ++k) {
        if (k == 0u && !cact_a && !cact_b) continue;
        VarcharNativeRowSpan spa{};
        const uint64_t *syma = nullptr;
        const uint8_t *slena = nullptr;
        if (k == 0u && !cact_a) {
            spa.ptr = kp.d_case_else;
            spa.len = kp.case_else_len;
            spa.is_null = 0u;
            spa.is_fsst = 0u;
        } else {
            spa = ReadFlexStrRowDev(kp.str_cols[k], ra, syma, slena);
        }
        VarcharNativeRowSpan spb{};
        const uint64_t *symb = nullptr;
        const uint8_t *slenb = nullptr;
        if (k == 0u && !cact_b) {
            spb.ptr = kp.d_case_else;
            spb.len = kp.case_else_len;
            spb.is_null = 0u;
            spb.is_fsst = 0u;
        } else {
            spb = ReadFlexStrRowDev(kp.str_cols[k], rb, symb, slenb);
        }
        if (!VNativeSpansEqualDev(spa, syma, slena, spb, symb, slenb)) return false;
    }
    return true;
}

__global__ void FlexSelFilterKernel(const uint32_t *__restrict__ active_blks, uint32_t num_blks,
                                    uint64_t row_count, FlexTopNFilterPack filt,
                                    uint32_t *__restrict__ surv_rids, uint32_t max_surv,
                                    uint32_t *__restrict__ surv_cnt,
                                    uint32_t *__restrict__ surv_ovf) {
    __shared__ uint32_t s_rids[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;

    for (uint32_t bi = blockIdx.x; bi < num_blks; bi += gridDim.x) {
        const uint64_t b0 = static_cast<uint64_t>(active_blks[bi]) * 65536ULL;
        const uint64_t b1 = (b0 + 65536ULL < row_count) ? (b0 + 65536ULL) : row_count;
        for (uint64_t base = b0; base < b1; base += 256ULL) {
            if (threadIdx.x == 0u) s_cnt = 0u;
            __syncthreads();
            const uint64_t r = base + threadIdx.x;
            if (r < b1) {
                const uint32_t rid = static_cast<uint32_t>(r);
                if (EvalFlexTopNRowFilter(filt, rid, nullptr)) {
                    const uint32_t pos = atomicAdd(&s_cnt, 1u);
                    s_rids[pos] = rid;
                }
            }
            __syncthreads();
            const uint32_t n = s_cnt;
            if (n > 0u) {
                if (threadIdx.x == 0u) s_base = atomicAdd(surv_cnt, n);
                __syncthreads();
                if (threadIdx.x < n) {
                    const uint32_t dst = s_base + threadIdx.x;
                    if (dst < max_surv) surv_rids[dst] = s_rids[threadIdx.x];
                    else atomicExch(surv_ovf, 1u);
                }
            }
            __syncthreads();
        }
    }
}

__global__ void FlexSelGroupInsertKernel(const uint32_t *__restrict__ surv_rids, uint32_t surv_cnt,
                                         FlexSelKeyPack kp, FlexSelGroupSlot *__restrict__ table,
                                         uint32_t mask, uint32_t *__restrict__ occ_cnt,
                                         uint32_t *__restrict__ retry) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const uint32_t rid = surv_rids[i];
        int64_t ik[3];
        uint8_t ivm = 0u, cact = 1u;
        const uint64_t h = HashFlexSelRow(kp, rid, ik, ivm, cact);
        const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
        const uint64_t pk = (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(rid + 1u);
        const uint32_t base = h32 & mask;
        bool ok = false;
        for (uint32_t p = 0u; p < 512u; ++p) {
            const uint32_t s = (base + p) & mask;
            uint64_t cur =
                __hip_atomic_load(&table[s].packed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed), 0ULL,
                                                static_cast<U64>(pk));
                if (prev == 0ULL) {
                    atomicAdd(occ_cnt, 1u);
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    ok = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == h32) {
                const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                if (FlexSelRowsEqDev(kp, orid, ik, ivm, cact, rid)) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) atomicExch(retry, 1u);
    }
}

__global__ void FlexSelHistKernel(const FlexSelGroupSlot *__restrict__ table, uint32_t cap,
                                  uint32_t *__restrict__ hist64) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].packed == 0ULL) continue;
        const uint64_t c = table[i].count;
        if (c == 0ULL) continue;
        const uint32_t b = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
        atomicAdd(sh + b, 1u);
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x] > 0u) atomicAdd(hist64 + threadIdx.x, sh[threadIdx.x]);
}

__global__ void FlexSelCountGeKernel(const FlexSelGroupSlot *__restrict__ table, uint32_t cap,
                                     uint64_t thresh, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0u) sh = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].packed != 0ULL && table[i].count >= thresh) atomicAdd(&sh, 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0u && sh > 0u) atomicAdd(out_cnt, sh);
}

__global__ void FlexSelCollectKernel(const FlexSelGroupSlot *__restrict__ table, uint32_t cap,
                                     FlexSelKeyPack kp, uint64_t min_cnt,
                                     FlexSelGroupOut *__restrict__ out, uint32_t max_out,
                                     uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t pk = table[i].packed;
        if (pk == 0ULL) continue;
        const uint64_t c = table[i].count;
        if (c < min_cnt) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_out) {
            const uint32_t rid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
            FlexSelGroupOut g{};
            g.row_id = rid;
            g.count = c;
            uint8_t ivm = 0u;
            for (uint32_t k = 0u; k < kp.num_int_keys; ++k) {
                const DevFixedColView &fc = kp.int_cols[k];
                if (!fc.d_valid || fc.d_valid[rid] != 0u) {
                    const int64_t raw =
                        ReadFixedValDev(fc.d_data, fc.width, static_cast<uint64_t>(rid));
                    g.ik[k] = TransformIntDev(raw, kp.int_tr[k]);
                    ivm |= static_cast<uint8_t>(1u << k);
                }
            }
            g.ivmask = ivm;
            g.case_active = EvalCaseStr0Active(kp, rid) ? 1u : 0u;
            if (kp.num_str_keys >= 1u) {
                if (g.case_active == 0u) {
                    g.s0_null = 0u;
                    g.s0_pfx = kp.case_else_pfx;
                } else {
                    const uint64_t *sym = nullptr;
                    const uint8_t *slen = nullptr;
                    const VarcharNativeRowSpan sp = ReadFlexStrRowDev(kp.str_cols[0], rid, sym, slen);
                    g.s0_null = sp.is_null;
                    g.s0_pfx = sp.is_null ? UINT64_MAX : VNativePackLex7x9Dev(sp, sym, slen, 0u);
                }
            }
            out[pos] = g;
        }
    }
}

static int RunSelectiveGroupedTopNFlex(const ResSelectiveGroupSpecV2 *spec_v2,
                                       const GpuFixedCol *const pred_cols[8],
                                       const GpuFixedCol *const int_cols[3],
                                       const GpuFixedCol *const case_cols[4],
                                       const GpuColEntry *e_ne,
                                       const std::shared_ptr<GpuColEntry> e_str[2],
                                       ResSelectiveGroupEmitFn emit, void *user_ctx) {
    const ResSelectiveGroupSpec *spec = &spec_v2->base;
    if (spec->num_preds == 0u && spec->nonempty_str_col_idx == kNoCol &&
        spec->row_count > kMaxSelSurvRows) {
        return 1;
    }
    std::vector<uint32_t> active_blks;
    SelectActiveBlocks(spec->row_count, spec->num_preds, spec->preds, pred_cols, active_blks);
    if (active_blks.empty()) return 0;

    const uint64_t blk_dom_rows = std::min<uint64_t>(
        spec->row_count, static_cast<uint64_t>(active_blks.size()) * 65536ULL);
    const uint64_t max_surv = std::min<uint64_t>(kMaxSelSurvRows, blk_dom_rows);
    uint32_t gcap = 4096u;
    while (gcap < max_surv * 2ULL && gcap < (1u << 23)) gcap <<= 1u;

    const uint32_t case_else_len =
        (spec_v2->num_case_preds > 0u) ? spec_v2->case_else_len : 0u;
    const size_t case_else_alloc =
        (case_else_len > 0u) ? Align256(static_cast<size_t>(case_else_len)) : 0u;
    const size_t need = Align256(active_blks.size() * sizeof(uint32_t)) +
                        Align256(size_t(max_surv) * sizeof(uint32_t)) +
                        Align256(size_t(gcap) * sizeof(FlexSelGroupSlot)) +
                        Align256(size_t(kMaxDirectGroups) * sizeof(FlexSelGroupOut)) +
                        case_else_alloc + 8192u;
    const auto sel_lane = (need <= tqex_arena_pool::kFastSlotMaxResidentBytes)
                              ? tqex_arena_pool::ExecLane::FAST
                              : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(sel_lane, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_blks = ba.Alloc<uint32_t>(active_blks.size());
    uint32_t *d_surv = ba.Alloc<uint32_t>(max_surv);
    FlexSelGroupSlot *d_gt = ba.Alloc<FlexSelGroupSlot>(gcap);
    FlexSelGroupOut *d_out = ba.Alloc<FlexSelGroupOut>(kMaxDirectGroups);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_meta = ba.Alloc<uint32_t>(5u); // [0]=surv, [1]=ovf, [2]=occ, [3]=retry, [4]=out_cnt
    uint8_t *d_case_else = (case_else_len > 0u) ? ba.Alloc<uint8_t>(case_else_len) : nullptr;
    if (!d_blks || !d_surv || !d_gt || !d_out || !d_hist || !d_meta ||
        (case_else_len > 0u && !d_case_else)) {
        return 1;
    }

    FlexTopNFilterPack filt{};
    filt.num_preds = spec->num_preds;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) {
        filt.preds[p].d_data = pred_cols[p]->d_data;
        filt.preds[p].d_valid = pred_cols[p]->has_null ? pred_cols[p]->d_valid : nullptr;
        filt.preds[p].width = pred_cols[p]->width;
        filt.preds[p].op = spec->preds[p].op;
        filt.preds[p].in_count = spec->preds[p].in_count;
        for (int k = 0; k < 8; ++k) filt.preds[p].vals[k] = spec->preds[p].vals[k];
    }
    if (e_ne) {
        filt.ne_col = MakeFlexStrColDev(e_ne);
        if (filt.ne_col.kind == 0) return 1;
    }

    if (hipMemcpyAsync(d_blks, active_blks.data(), active_blks.size() * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_meta, 0, 5u * sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    const unsigned fgrid = std::min<unsigned>(static_cast<unsigned>(active_blks.size()), 4096u);
    FlexSelFilterKernel<<<fgrid, 256, 0, stream>>>(
        d_blks, static_cast<uint32_t>(active_blks.size()), spec->row_count, filt, d_surv,
        static_cast<uint32_t>(max_surv), d_meta, d_meta + 1);

    uint32_t h_fm[2]{};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_fm, d_meta, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_fm[1] != 0u) return 1;
    const uint32_t surv_cnt = h_fm[0];
    if (surv_cnt == 0u) return 0;

    uint32_t eff_gcap = 4096u;
    while (eff_gcap < uint64_t(surv_cnt) * 2ULL && eff_gcap < gcap) eff_gcap <<= 1u;
    if (hipMemsetAsync(d_gt, 0, size_t(eff_gcap) * sizeof(FlexSelGroupSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        (case_else_len > 0u &&
         hipMemcpyAsync(d_case_else, spec_v2->case_else_bytes, case_else_len,
                        hipMemcpyHostToDevice, stream) != hipSuccess)) {
        return -1;
    }

    FlexSelKeyPack kp{};
    kp.num_int_keys = spec->num_int_keys;
    for (uint32_t k = 0u; k < spec->num_int_keys; ++k) {
        kp.int_cols[k] = {int_cols[k]->d_data,
                          int_cols[k]->has_null ? int_cols[k]->d_valid : nullptr,
                          int_cols[k]->width, {}};
        kp.int_tr[k] = spec->int_key_transform[k];
    }
    kp.num_str_keys = spec->num_str_keys;
    for (uint32_t k = 0u; k < spec->num_str_keys; ++k) {
        kp.str_cols[k] = MakeFlexStrColDev(e_str[k].get());
        if (kp.str_cols[k].kind == 0) return 1;
    }
    kp.num_case_preds = spec_v2->num_case_preds;
    kp.case_else_len = case_else_len;
    kp.d_case_else = d_case_else;
    kp.case_else_hash = ComputeCaseElseHash64Host(spec_v2->case_else_bytes, case_else_len);
    kp.case_else_pfx = ComputeCaseElsePfxHost(spec_v2->case_else_bytes, case_else_len);
    for (uint32_t p = 0u; p < spec_v2->num_case_preds; ++p) {
        kp.case_preds[p].d_data = case_cols[p]->d_data;
        kp.case_preds[p].d_valid = case_cols[p]->has_null ? case_cols[p]->d_valid : nullptr;
        kp.case_preds[p].val = spec_v2->case_preds[p].vals[0];
        kp.case_preds[p].op = spec_v2->case_preds[p].op;
        kp.case_preds[p].width = case_cols[p]->width;
    }

    const unsigned ggrid = std::min<unsigned>(4096u, (surv_cnt + 255u) / 256u);
    FlexSelGroupInsertKernel<<<ggrid, 256, 0, stream>>>(
        d_surv, surv_cnt, kp, d_gt, eff_gcap - 1u, d_meta + 2, d_meta + 3);
    const unsigned hgrid = std::min<unsigned>(2048u, (eff_gcap + 255u) / 256u);
    FlexSelHistKernel<<<hgrid, 256, 0, stream>>>(d_gt, eff_gcap, d_hist);

    uint32_t h_hist[64]{};
    uint32_t h_gm[2]{};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, sizeof(h_hist), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_gm, d_meta + 2, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_gm[1] != 0u) return 1;
    const uint32_t occ = h_gm[0];
    if (occ == 0u || static_cast<uint64_t>(spec->offset) >= static_cast<uint64_t>(occ)) return 0;

    const uint64_t need_win = static_cast<uint64_t>(spec->offset) + static_cast<uint64_t>(spec->limit);
    uint64_t min_cnt = 1ULL;
    if (occ > kMaxDirectGroups) {
        if (spec->order_by_key0_asc) return 1;
        uint64_t cum = 0ULL;
        int stop_b = -1;
        for (int b = 63; b >= 0; --b) {
            cum += h_hist[b];
            if (cum >= need_win) {
                min_cnt = (b == 0) ? 1ULL : (1ULL << b);
                stop_b = b;
                break;
            }
        }
        if (cum > kMaxDirectGroups && stop_b >= 1) {
            uint64_t lo = min_cnt;
            uint64_t hi = (stop_b < 63) ? ((2ULL << stop_b) - 1ULL) : UINT64_MAX;
            uint64_t best_t = min_cnt;
            while (lo <= hi) {
                const uint64_t mid = lo + ((hi - lo) >> 1u);
                if (hipMemsetAsync(d_meta + 4, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
                FlexSelCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gt, eff_gcap, mid, d_meta + 4);
                uint32_t ge = 0u;
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(&ge, d_meta + 4, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (ge >= need_win) {
                    best_t = mid;
                    if (mid == UINT64_MAX) break;
                    lo = mid + 1ULL;
                } else {
                    if (mid == 0ULL) break;
                    hi = mid - 1ULL;
                }
            }
            min_cnt = best_t;
        }
    }

    if (hipMemsetAsync(d_meta + 4, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    FlexSelCollectKernel<<<hgrid, 256, 0, stream>>>(
        d_gt, eff_gcap, kp, min_cnt, d_out, kMaxDirectGroups, d_meta + 4);
    uint32_t grp_cnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&grp_cnt, d_meta + 4, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (grp_cnt > kMaxDirectGroups) return 1;
    if (grp_cnt == 0u || static_cast<uint64_t>(spec->offset) >= static_cast<uint64_t>(grp_cnt)) {
        return 0;
    }

    std::vector<FlexSelGroupOut> groups(grp_cnt);
    if (hipMemcpyAsync(groups.data(), d_out, size_t(grp_cnt) * sizeof(FlexSelGroupOut),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    // Pre-sort on primary key (count DESC or key0 ASC) + s0 lex prefix tie-break.
    if (spec->order_by_key0_asc) {
        std::sort(groups.begin(), groups.end(),
                  [spec](const FlexSelGroupOut &a, const FlexSelGroupOut &b) {
                      const uint8_t va = a.ivmask & 1u, vb = b.ivmask & 1u;
                      if (va != vb) return va > vb;
                      if (va && a.ik[0] != b.ik[0]) return a.ik[0] < b.ik[0];
                      if (a.ivmask != b.ivmask) return a.ivmask > b.ivmask;
                      for (int i = 1; i < 3; ++i) {
                          if (a.ik[i] != b.ik[i]) return a.ik[i] < b.ik[i];
                      }
                      if (spec->num_str_keys >= 1u) {
                          if (a.s0_null != b.s0_null) return a.s0_null < b.s0_null;
                          if (!a.s0_null && a.s0_pfx != b.s0_pfx) return a.s0_pfx < b.s0_pfx;
                      }
                      return a.row_id < b.row_id;
                  });
    } else {
        std::sort(groups.begin(), groups.end(),
                  [spec](const FlexSelGroupOut &a, const FlexSelGroupOut &b) {
                      if (a.count != b.count) return a.count > b.count;
                      if (a.ivmask != b.ivmask) return a.ivmask > b.ivmask;
                      for (int i = 0; i < 3; ++i) {
                          if (a.ik[i] != b.ik[i]) return a.ik[i] < b.ik[i];
                      }
                      if (spec->num_str_keys >= 1u) {
                          if (a.s0_null != b.s0_null) return a.s0_null < b.s0_null;
                          if (!a.s0_null && a.s0_pfx != b.s0_pfx) return a.s0_pfx < b.s0_pfx;
                      }
                      return a.row_id < b.row_id;
                  });
    }

    const size_t take_end = std::min<size_t>(static_cast<size_t>(need_win), groups.size());
    const size_t slice_begin = static_cast<size_t>(spec->offset);
    if (slice_begin >= take_end) return 0;
    const size_t slice_n = take_end - slice_begin;

    std::vector<uint32_t> srids(slice_n);
    for (size_t i = 0u; i < slice_n; ++i) srids[i] = groups[slice_begin + i].row_id;
    std::vector<std::vector<uint8_t>> s0_bytes, s1_bytes;
    std::vector<uint8_t> s0_nulls, s1_nulls;
    if (spec->num_str_keys >= 1u) {
        if (spec_v2->num_case_preds > 0u) {
            std::vector<uint32_t> active_pos, active_rids;
            active_pos.reserve(slice_n);
            active_rids.reserve(slice_n);
            s0_bytes.assign(slice_n,
                            std::vector<uint8_t>(spec_v2->case_else_bytes,
                                                 spec_v2->case_else_bytes + case_else_len));
            s0_nulls.assign(slice_n, 0u);
            for (size_t i = 0u; i < slice_n; ++i) {
                if (groups[slice_begin + i].case_active != 0u) {
                    active_pos.push_back(static_cast<uint32_t>(i));
                    active_rids.push_back(srids[i]);
                }
            }
            if (!active_rids.empty()) {
                std::vector<std::vector<uint8_t>> tmp_bytes;
                std::vector<uint8_t> tmp_nulls;
                if (!FetchTopNFlexStrings(kp.str_cols[0], active_rids, stream, tmp_bytes,
                                          tmp_nulls)) {
                    return -1;
                }
                for (size_t j = 0u; j < active_pos.size(); ++j) {
                    s0_bytes[active_pos[j]] = std::move(tmp_bytes[j]);
                    s0_nulls[active_pos[j]] = tmp_nulls[j];
                }
            }
        } else {
            if (!FetchTopNFlexStrings(kp.str_cols[0], srids, stream, s0_bytes, s0_nulls)) return -1;
        }
    }
    if (spec->num_str_keys >= 2u) {
        if (!FetchTopNFlexStrings(kp.str_cols[1], srids, stream, s1_bytes, s1_nulls)) return -1;
    }

    for (size_t i = 0u; i < slice_n; ++i) {
        const FlexSelGroupOut &g = groups[slice_begin + i];
        const uint8_t *p0 = nullptr;
        uint32_t l0 = 0u;
        int32_t n0 = 1;
        if (spec->num_str_keys >= 1u) {
            n0 = s0_nulls[i] ? 1 : 0;
            if (!n0) {
                l0 = static_cast<uint32_t>(s0_bytes[i].size());
                p0 = l0 ? s0_bytes[i].data() : nullptr;
            }
        }
        const uint8_t *p1 = nullptr;
        uint32_t l1 = 0u;
        int32_t n1 = 1;
        if (spec->num_str_keys >= 2u) {
            n1 = s1_nulls[i] ? 1 : 0;
            if (!n1) {
                l1 = static_cast<uint32_t>(s1_bytes[i].size());
                p1 = l1 ? s1_bytes[i].data() : nullptr;
            }
        }
        if (emit(user_ctx, g.ik, g.ivmask, p0, l0, n0, p1, l1, n1, g.count) != 0) return -1;
    }
    return 0;
}

// ============================================================================
// 5. Unordered Row-ID Collector Mode (num_order_keys == 0, window <= 131072)
// ============================================================================
constexpr uint32_t kMaxUnorderedCollectRows = 131072u;
constexpr uint32_t kUCollectTileRows = 16384u;
constexpr uint32_t kUCollectDictTileRows = 65536u;
constexpr uint32_t kUCollectDictMaxEntries = 32768u;

struct UCollectTile {
    uint32_t seg_idx;
    uint32_t start;
    uint32_t count;
    uint32_t ne_seg_info; // 0xFFFFFFFFu=none; bit31=1 -> single ne_seg (bits 0..30); bit31=0 -> hint
};

struct UCollectFixedPredsPack {
    uint32_t num_preds = 0u;
    DevFixedPredParam preds[4]{};
};

struct UCollectStrColDev {
    int32_t kind = 0; // 0=none, 1=NATIVE_COMP, 2=DICT, 3=FLAT, 4=COMP
    VNativeColView vn{};
    uint32_t dict_num_unique = 0u;
    const uint32_t *d_dict_codes = nullptr;
    const uint8_t *d_dict_bytes = nullptr;
    const uint32_t *d_dict_off = nullptr;
    const uint32_t *d_dict_len = nullptr;
    const uint16_t *d_row_len = nullptr;
    const uint32_t *d_comp_row_ref = nullptr;
    const uint8_t *d_comp_dict_bytes = nullptr;
    const uint32_t *d_comp_dict_ends = nullptr;
    const uint8_t *d_comp_fsst_cbytes = nullptr;
    const uint32_t *d_comp_fsst_coffs = nullptr;
    const uint32_t *d_comp_fsst_clens = nullptr;
    const uint32_t *d_comp_fsst_row_seg = nullptr;
    const uint64_t *d_comp_fsst_syms = nullptr;
    const uint8_t *d_comp_fsst_slens = nullptr;
};

static UCollectStrColDev MakeUCollectStrColDev(const GpuColEntry *e) {
    UCollectStrColDev u{};
    if (!e) return u;
    if (e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative) {
        u.kind = 1;
        u.vn = MakeVNativeColView(*e->vnative);
    } else if (e->layout == COL_VARCHAR_DICT && e->vdict && e->vdict->d_row_codes) {
        if (e->vdict->num_unique > 0u &&
            (!e->vdict->d_dict_bytes || !e->vdict->d_dict_off || !e->vdict->d_dict_len)) {
            return u;
        }
        u.kind = 2;
        u.dict_num_unique = e->vdict->num_unique;
        u.d_dict_codes = e->vdict->d_row_codes;
        u.d_dict_bytes = e->vdict->d_dict_bytes;
        u.d_dict_off = e->vdict->d_dict_off;
        u.d_dict_len = e->vdict->d_dict_len;
    } else if (e->layout == COL_VARCHAR_FLAT && e->vflat && e->vflat->d_row_len) {
        u.kind = 3;
        u.d_row_len = e->vflat->d_row_len;
    } else if (e->layout == COL_VARCHAR_COMP && e->vcomp && e->vcomp->d_row_len &&
               e->vcomp->d_row_ref) {
        u.kind = 4;
        u.d_row_len = e->vcomp->d_row_len;
        u.d_comp_row_ref = e->vcomp->d_row_ref;
        u.d_comp_dict_bytes = e->vcomp->d_dict_bytes;
        u.d_comp_dict_ends = e->vcomp->d_dict_ends;
        u.d_comp_fsst_cbytes = e->vcomp->d_fsst_cbytes;
        u.d_comp_fsst_coffs = e->vcomp->d_fsst_coffs;
        u.d_comp_fsst_clens = e->vcomp->d_fsst_clens;
        u.d_comp_fsst_row_seg = e->vcomp->d_fsst_row_seg;
        u.d_comp_fsst_syms = e->vcomp->d_fsst_sym_table;
        u.d_comp_fsst_slens = e->vcomp->d_fsst_sym_len;
    }
    return u;
}

__device__ __forceinline__ bool VNativeSegRowNonEmptyDev(const VNativeColView &vn,
                                                         const VarcharNativeSegDesc &seg,
                                                         uint32_t row_in_seg) {
    if (seg.valid_kind == TQEX_VALID_ALL_NULL) return false;
    if (seg.valid_kind == TQEX_VALID_BITMASK && vn.d_valid_bits) {
        const uint64_t *vwords = vn.d_valid_bits + (seg.valid_off >> 3u);
        if (((vwords[row_in_seg >> 6u] >> (row_in_seg & 63u)) & 1ULL) == 0ULL) return false;
    }
    if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
        const uint8_t *packed = vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr;
        const uint32_t code = UnpackBitpackedU32(packed, row_in_seg, seg.bit_width);
        if (code == 0u || code >= seg.num_entries || code == seg.empty_code) return false;
        if (!vn.d_idx) return false;
        const uint32_t *idx_buf = vn.d_idx + seg.idx_off;
        return idx_buf[code] > idx_buf[code - 1u];
    }
    if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
        if (!seg.has_symtable || !vn.d_fsst_clens) return false;
        return vn.d_fsst_clens[seg.fsst_row_off + row_in_seg] > 0u;
    }
    if (!vn.d_idx) return false;
    const uint32_t *idx_buf = vn.d_idx + seg.idx_off;
    if (seg.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
        const uint32_t end_off = idx_buf[row_in_seg];
        const uint32_t prev_off = (row_in_seg > 0u) ? idx_buf[row_in_seg - 1u] : 0u;
        return end_off > prev_off;
    }
    // TQEX_VNATIVE_SEG_FALLBACK_FLAT
    return idx_buf[row_in_seg + 1u] > idx_buf[row_in_seg];
}

__device__ __forceinline__ bool UCollectNonEmptyMultiSegDev(
    const UCollectStrColDev &ne, uint64_t abs_r, uint32_t &cached_seg) {
    if (ne.kind == 0) return true;
    if (ne.kind == 1) {
        while (cached_seg < ne.vn.num_segs) {
            const uint64_t rs = ne.vn.d_segs[cached_seg].row_start;
            const uint64_t re = rs + static_cast<uint64_t>(ne.vn.d_segs[cached_seg].row_count);
            if (abs_r < rs) break;
            if (abs_r < re) {
                return VNativeSegRowNonEmptyDev(ne.vn, ne.vn.d_segs[cached_seg],
                                                static_cast<uint32_t>(abs_r - rs));
            }
            ++cached_seg;
        }
        uint32_t r_in_s = 0u;
        const uint32_t si = FindVNativeSegDev(ne.vn, abs_r, r_in_s);
        if (si == 0xFFFFFFFFu) return false;
        cached_seg = si;
        return VNativeSegRowNonEmptyDev(ne.vn, ne.vn.d_segs[si], r_in_s);
    }
    if (ne.kind == 2) {
        const uint32_t c = ne.d_dict_codes[abs_r];
        return c != 0u && c != 0xFFFFFFFFu;
    }
    const uint16_t rl = ne.d_row_len[abs_r];
    return rl != 0u && rl != 0xFFFFu;
}

__device__ __forceinline__ bool UCollectNonEmptyCachedDev(
    const UCollectStrColDev &ne, uint64_t abs_r, uint32_t &cached_seg, int32_t single_seg,
    const VarcharNativeSegDesc &single_desc) {
    if (ne.kind == 1 && single_seg != 0) {
        return VNativeSegRowNonEmptyDev(ne.vn, single_desc,
                                        static_cast<uint32_t>(abs_r - single_desc.row_start));
    }
    return UCollectNonEmptyMultiSegDev(ne, abs_r, cached_seg);
}

__device__ __forceinline__ void UCollectEmitRowDev(uint32_t rid, uint32_t cap,
                                                   uint32_t *__restrict__ d_out_rids,
                                                   uint32_t *__restrict__ d_count) {
    if (__hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <= cap) {
        const uint32_t pos = atomicAdd(d_count, 1u);
        if (pos < cap) {
            d_out_rids[pos] = rid;
        }
    }
}

// Fast compressed-domain FSST collector for like_len in [1..16]:
// Evaluates fixed preds -> nonempty_str_col (skipping empty/NULL rows before touching like_col),
// compacts surviving relative row offsets as uint16_t across 2048-row chunks (~7.1 KB SMEM ->
// full 6 blocks/SM occupancy on Ada/Ampere & CDNA/RDNA, wave32/wave64 safe), and reads precomputed
// ne_seg_info directly from tile with zero per-block binary search.
__launch_bounds__(256)
__global__ void UCollectNativeLikeFsst16Kernel(VNativeColView like_vn,
                                               const UCollectTile *__restrict__ tiles,
                                               UCollectFixedPredsPack fpreds,
                                               UCollectStrColDev ne_col,
                                               const uint64_t *__restrict__ d_char_mask,
                                               int like_len, int like_negate, uint32_t cap,
                                               uint32_t *__restrict__ d_out_rids,
                                               uint32_t *__restrict__ d_count) {
    __shared__ uint64_t s_packed[256];
    __shared__ uint32_t s_cmask32[256];
    __shared__ uint16_t s_cand_r[2048];
    __shared__ uint32_t s_cand_n;
    __shared__ uint32_t s_abort;
    __shared__ uint32_t s_ne_seg;
    __shared__ int32_t s_ne_single;
    __shared__ uint64_t s_ne_row_start;
    __shared__ const uint32_t *s_ne_fsst_clens;
    __shared__ const uint64_t *s_ne_vwords;
    __shared__ uint8_t s_ne_valid_kind;
    __shared__ uint8_t s_ne_fast_fsst;

    const uint32_t tx = threadIdx.x;
    const UCollectTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = like_vn.d_segs[tile.seg_idx];

    if (tx == 0u) {
        uint32_t ab =
            (__hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) ? 1u : 0u;
        uint32_t nseg = 0xFFFFFFFFu;
        int32_t nsgl = 0;
        uint8_t fast_fsst = 0u;
        uint64_t ne_rs = 0ULL;
        const uint32_t *ne_cl = nullptr;
        const uint64_t *ne_vw = nullptr;
        uint8_t ne_vk = TQEX_VALID_ALL_VALID;
        if (ab == 0u && ne_col.kind == 1 && tile.ne_seg_info != 0xFFFFFFFFu) {
            nseg = tile.ne_seg_info & 0x7FFFFFFFu;
            if ((tile.ne_seg_info & 0x80000000u) != 0u) {
                nsgl = 1;
                const VarcharNativeSegDesc &ns = ne_col.vn.d_segs[nseg];
                if (ns.valid_kind == TQEX_VALID_ALL_NULL ||
                    (ns.encoding == TQEX_VNATIVE_SEG_FSST && !ns.has_symtable)) {
                    ab = 1u;
                } else if (ns.encoding == TQEX_VNATIVE_SEG_FSST && ne_col.vn.d_fsst_clens) {
                    fast_fsst = 1u;
                    ne_rs = ns.row_start;
                    ne_cl = ne_col.vn.d_fsst_clens + ns.fsst_row_off;
                    ne_vk = ns.valid_kind;
                    ne_vw = (ns.valid_kind == TQEX_VALID_BITMASK && ne_col.vn.d_valid_bits)
                                ? (ne_col.vn.d_valid_bits + (ns.valid_off >> 3u))
                                : nullptr;
                }
            }
        }
        s_abort = ab;
        s_cand_n = 0u;
        s_ne_seg = nseg;
        s_ne_single = nsgl;
        s_ne_fast_fsst = fast_fsst;
        s_ne_row_start = ne_rs;
        s_ne_fsst_clens = ne_cl;
        s_ne_valid_kind = ne_vk;
        s_ne_vwords = ne_vw;
    }
    s_cmask32[tx] = static_cast<uint32_t>(d_char_mask[tx] & 0xFFFFULL);
    if (seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        const uint64_t sw = like_vn.d_fsst_syms[fbase + tx];
        const uint8_t sl = like_vn.d_fsst_slens[fbase + tx];
        if (sl == 0u) {
            s_packed[tx] = static_cast<uint64_t>(0xFFFFu) << 16u;
        } else {
            uint64_t A = 0ULL, B = 0ULL, H = 0ULL;
            uint32_t sh = 0u;
            FsstBuildShiftAndSymEntry(sw, static_cast<uint32_t>(sl), d_char_mask, like_len, A, B, H,
                                      sh);
            s_packed[tx] = (B & 0xFFFFULL) | ((A & 0xFFFFULL) << 16u) | ((H & 0xFFFFULL) << 32u) |
                           ((static_cast<uint64_t>(sl) & 0xFULL) << 48u) |
                           (sh ? (1ULL << 52u) : 0ULL);
        }
    }
    __syncthreads();
    if (s_abort != 0u) return;

    const int32_t ne_single = s_ne_single;
    const uint8_t ne_fast_fsst = s_ne_fast_fsst;
    const uint64_t ne_row_start = s_ne_row_start;
    const uint32_t *ne_clens = s_ne_fsst_clens;
    const uint64_t *ne_vwords = s_ne_vwords;
    const uint8_t ne_vkind = s_ne_valid_kind;
    uint32_t cur_ne_seg = (s_ne_seg == 0xFFFFFFFFu) ? 0u : s_ne_seg;

    const uint8_t *seg_bytes = like_vn.d_bytes + seg.bytes_off;
    const uint32_t *coffs = like_vn.d_fsst_coffs + seg.fsst_row_off;
    const uint32_t *clens = like_vn.d_fsst_clens + seg.fsst_row_off;
    const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK && like_vn.d_valid_bits)
                                 ? (like_vn.d_valid_bits + (seg.valid_off >> 3u))
                                 : nullptr;
    const uint32_t accept = 1u << static_cast<uint32_t>(like_len - 1);
    const uint32_t r_end = tile.start + tile.count;

    auto eval_fsst16 = [&](uint32_t r) {
        const uint32_t cl = clens[r];
        uint32_t hit = 0u;
        if (cl > 0u) {
            const uint8_t *p = seg_bytes + coffs[r];
            uint32_t state = 0u;
            for (uint32_t i = 0u; i < cl;) {
                const uint8_t c = p[i];
                if (c == 255u) {
                    if (i + 1u < cl) {
                        state = ((state << 1u) | 1u) & s_cmask32[p[i + 1u]];
                        if ((state & accept) != 0u) {
                            hit = 1u;
                            break;
                        }
                    }
                    i += 2u;
                } else {
                    const uint64_t ent = s_packed[c];
                    const uint32_t hi = static_cast<uint32_t>(ent >> 32u);
                    if (((hi & (1u << 20u)) | (state & (hi & 0xFFFFu))) != 0u) {
                        hit = 1u;
                        break;
                    }
                    const uint32_t lo = static_cast<uint32_t>(ent);
                    state = ((state << ((hi >> 16u) & 0xFu)) & (lo >> 16u)) | (lo & 0xFFFFu);
                    i += 1u;
                }
            }
        }
        if (like_negate ? (hit == 0u) : (hit != 0u)) {
            UCollectEmitRowDev(static_cast<uint32_t>(seg.row_start + static_cast<uint64_t>(r)), cap,
                               d_out_rids, d_count);
        }
    };

    if (ne_col.kind != 0 || fpreds.num_preds > 0u) {
        for (uint32_t base = tile.start; base < r_end; base += 2048u) {
            if (tx == 0u) {
                s_cand_n = 0u;
                if (__hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
                    s_abort = 1u;
                }
            }
            __syncthreads();
            if (s_abort != 0u) return;

            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t r = base + (k << 8u) + tx;
                if (r >= r_end) break;
                const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
                if (fpreds.num_preds > 0u &&
                    !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, abs_r)) {
                    continue;
                }
                if (ne_col.kind != 0) {
                    bool ok = false;
                    if (ne_fast_fsst != 0u) {
                        const uint32_t nr = static_cast<uint32_t>(abs_r - ne_row_start);
                        ok = ValidityBitIsValid(ne_vkind, ne_vwords, nr) && (ne_clens[nr] != 0u);
                    } else if (ne_single != 0) {
                        const VarcharNativeSegDesc &ns = ne_col.vn.d_segs[s_ne_seg];
                        ok = VNativeSegRowNonEmptyDev(
                            ne_col.vn, ns, static_cast<uint32_t>(abs_r - ns.row_start));
                    } else {
                        ok = UCollectNonEmptyMultiSegDev(ne_col, abs_r, cur_ne_seg);
                    }
                    if (!ok) continue;
                }
                if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
                if (!like_negate && clens[r] == 0u) continue;
                const uint32_t pos = atomicAdd(&s_cand_n, 1u);
                s_cand_r[pos] = static_cast<uint16_t>(r - tile.start);
            }
            __syncthreads();
            const uint32_t nc = s_cand_n;
            if (nc > 0u) {
                for (uint32_t j = tx; j < nc; j += 256u) {
                    eval_fsst16(tile.start + static_cast<uint32_t>(s_cand_r[j]));
                }
                __syncthreads();
            }
        }
    } else {
        uint32_t iter = 0u;
        for (uint32_t r = tile.start + tx; r < r_end; r += 256u, ++iter) {
            if ((iter & 3u) == 0u &&
                __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
                return;
            }
            if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
            eval_fsst16(r);
        }
    }
}

// Active-code compacted LOCAL_DICT collector for NATIVE_COMP (num_entries <= 32768, like_len > 0):
// Uses a single in-place 4 KB bitmask s_bits[1024] + 2 KB uint16_t s_cand_codes[1024] (~6.4 KB
// SMEM total -> full 6 blocks/SM occupancy on Ada/Ampere & CDNA/RDNA!) and reads precomputed
// ne_seg_info directly from tile with zero per-block binary search.
__launch_bounds__(256)
__global__ void UCollectNativeLikeDictKernel(VNativeColView like_vn,
                                             const UCollectTile *__restrict__ tiles,
                                             UCollectFixedPredsPack fpreds,
                                             UCollectStrColDev ne_col,
                                             const uint8_t *__restrict__ d_pat,
                                             const uint8_t *__restrict__ d_shift,
                                             int like_len, int like_negate, uint32_t cap,
                                             uint32_t *__restrict__ d_out_rids,
                                             uint32_t *__restrict__ d_count) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint32_t s_bits[1024];
    __shared__ uint16_t s_cand_codes[1024];
    __shared__ uint32_t s_cand_n;
    __shared__ uint32_t s_any_active;
    __shared__ uint32_t s_any_hit;
    __shared__ uint32_t s_abort;
    __shared__ uint32_t s_ne_seg;
    __shared__ int32_t s_ne_single;
    __shared__ uint64_t s_ne_row_start;
    __shared__ const uint32_t *s_ne_fsst_clens;
    __shared__ const uint64_t *s_ne_vwords;
    __shared__ uint8_t s_ne_valid_kind;
    __shared__ uint8_t s_ne_fast_fsst;

    const uint32_t tx = threadIdx.x;
    const UCollectTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = like_vn.d_segs[tile.seg_idx];
    const uint32_t nwords = (seg.num_entries + 31u) >> 5u;

    if (tx == 0u) {
        uint32_t ab =
            (__hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) ? 1u : 0u;
        uint32_t nseg = 0xFFFFFFFFu;
        int32_t nsgl = 0;
        uint8_t fast_fsst = 0u;
        uint64_t ne_rs = 0ULL;
        const uint32_t *ne_cl = nullptr;
        const uint64_t *ne_vw = nullptr;
        uint8_t ne_vk = TQEX_VALID_ALL_VALID;
        if (ab == 0u && ne_col.kind == 1 && tile.ne_seg_info != 0xFFFFFFFFu) {
            nseg = tile.ne_seg_info & 0x7FFFFFFFu;
            if ((tile.ne_seg_info & 0x80000000u) != 0u) {
                nsgl = 1;
                const VarcharNativeSegDesc &ns = ne_col.vn.d_segs[nseg];
                if (ns.valid_kind == TQEX_VALID_ALL_NULL ||
                    (ns.encoding == TQEX_VNATIVE_SEG_FSST && !ns.has_symtable)) {
                    ab = 1u;
                } else if (ns.encoding == TQEX_VNATIVE_SEG_FSST && ne_col.vn.d_fsst_clens) {
                    fast_fsst = 1u;
                    ne_rs = ns.row_start;
                    ne_cl = ne_col.vn.d_fsst_clens + ns.fsst_row_off;
                    ne_vk = ns.valid_kind;
                    ne_vw = (ns.valid_kind == TQEX_VALID_BITMASK && ne_col.vn.d_valid_bits)
                                ? (ne_col.vn.d_valid_bits + (ns.valid_off >> 3u))
                                : nullptr;
                }
            }
        }
        s_abort = ab;
        s_any_active = 0u;
        s_any_hit = 0u;
        s_cand_n = 0u;
        s_ne_seg = nseg;
        s_ne_single = nsgl;
        s_ne_fast_fsst = fast_fsst;
        s_ne_row_start = ne_rs;
        s_ne_fsst_clens = ne_cl;
        s_ne_valid_kind = ne_vk;
        s_ne_vwords = ne_vw;
    }
    for (uint32_t w = tx; w < nwords; w += 256u) {
        s_bits[w] = 0u;
    }
    __syncthreads();
    if (s_abort != 0u) return;

    const int32_t ne_single = s_ne_single;
    const uint8_t ne_fast_fsst = s_ne_fast_fsst;
    const uint64_t ne_row_start = s_ne_row_start;
    const uint32_t *ne_clens = s_ne_fsst_clens;
    const uint64_t *ne_vwords = s_ne_vwords;
    const uint8_t ne_vkind = s_ne_valid_kind;
    uint32_t cur_ne_seg = (s_ne_seg == 0xFFFFFFFFu) ? 0u : s_ne_seg;

    const uint8_t *seg_packed = like_vn.d_packed + seg.packed_off;
    const uint32_t *seg_idx = like_vn.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = like_vn.d_bytes + seg.bytes_off;
    const uint64_t *seg_vwords = (seg.valid_kind == TQEX_VALID_BITMASK && like_vn.d_valid_bits)
                                     ? (like_vn.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;
    const uint32_t r_end = tile.start + tile.count;

    auto check_ne = [&](uint64_t abs_r) -> bool {
        if (ne_col.kind == 0) return true;
        if (ne_fast_fsst != 0u) {
            const uint32_t nr = static_cast<uint32_t>(abs_r - ne_row_start);
            return ValidityBitIsValid(ne_vkind, ne_vwords, nr) && (ne_clens[nr] != 0u);
        }
        if (ne_single != 0) {
            const VarcharNativeSegDesc &ns = ne_col.vn.d_segs[s_ne_seg];
            return VNativeSegRowNonEmptyDev(ne_col.vn, ns,
                                            static_cast<uint32_t>(abs_r - ns.row_start));
        }
        return UCollectNonEmptyMultiSegDev(ne_col, abs_r, cur_ne_seg);
    };

    const bool has_prefilter = (ne_col.kind != 0 || fpreds.num_preds > 0u);
    if (has_prefilter) {
        // Pass 1: filter rows by fpreds + ne_col FIRST, marking ONLY deduplicated active dict codes!
        uint32_t iter = 0u;
        for (uint32_t r = tile.start + tx; r < r_end; r += 256u, ++iter) {
            if ((iter & 15u) == 0u &&
                __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
                return;
            }
            const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
            if (fpreds.num_preds > 0u &&
                !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, abs_r)) {
                continue;
            }
            if (!check_ne(abs_r)) continue;
            if (!ValidityBitIsValid(seg.valid_kind, seg_vwords, r)) continue;
            const uint32_t code = UnpackBitpackedU32(seg_packed, r, seg.bit_width);
            if (code > 0u && code < seg.num_entries) {
                const uint32_t widx = code >> 5u;
                const uint32_t bit = 1u << (code & 31u);
                if ((s_bits[widx] & bit) == 0u) {
                    atomicOr(&s_bits[widx], bit);
                    s_any_active = 1u;
                }
            }
        }
        __syncthreads();
        if (s_any_active == 0u) return;
    }

    // Pass 2: evaluate Horspool ONCE per active deduplicated dictionary entry, updating s_bits
    // in-place (1024-code = 32-word chunks -> zero atomicAnd traffic, 6.4 KB SMEM total!).
    s_shift[tx] = d_shift[tx];
    if (tx < 64u) s_pat[tx] = d_pat[tx];
    __syncthreads();

    const uint32_t m = static_cast<uint32_t>(like_len);
    const uint32_t m1 = m - 1u;
    const uint8_t pat_first = s_pat[0];
    const uint8_t pat_last = s_pat[m1];

    auto eval_dict_code = [&](uint32_t code) {
        const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, seg_idx, seg_bytes);
        if (sp.is_null) return;
        uint32_t hit = 0u;
        if (sp.len >= m) {
            hit = FastHorspoolMatchDev(sp.ptr, sp.len, m, m1, pat_first, pat_last, s_pat, s_shift);
        }
        if (like_negate ? (hit == 0u) : (hit != 0u)) {
            atomicOr(&s_bits[code >> 5u], 1u << (code & 31u));
            s_any_hit = 1u;
        }
    };

    if (has_prefilter) {
        for (uint32_t cbase = 0u; cbase < seg.num_entries; cbase += 1024u) {
            if (tx == 0u) s_cand_n = 0u;
            __syncthreads();
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t code = cbase + (k << 8u) + tx;
                if (code >= seg.num_entries) break;
                if (code > 0u && (((s_bits[code >> 5u] >> (code & 31u)) & 1u) != 0u)) {
                    const uint32_t pos = atomicAdd(&s_cand_n, 1u);
                    s_cand_codes[pos] = static_cast<uint16_t>(code);
                }
            }
            __syncthreads();
            const uint32_t nc = s_cand_n;
            if (nc > 0u) {
                const uint32_t wbase = cbase >> 5u;
                if (tx < 32u && wbase + tx < nwords) {
                    s_bits[wbase + tx] = 0u;
                }
                __syncthreads();
                for (uint32_t j = tx; j < nc; j += 256u) {
                    eval_dict_code(static_cast<uint32_t>(s_cand_codes[j]));
                }
                __syncthreads();
            }
        }
    } else {
        for (uint32_t code = 1u + tx; code < seg.num_entries; code += 256u) {
            eval_dict_code(code);
        }
        __syncthreads();
    }
    if (s_any_hit == 0u) return;

    // Pass 3: ONLY runs on segments where at least one active dictionary entry matched!
    cur_ne_seg = (s_ne_seg == 0xFFFFFFFFu) ? 0u : s_ne_seg;
    uint32_t iter = 0u;
    if (like_negate == 0) {
        for (uint32_t r = tile.start + tx; r < r_end; r += 256u, ++iter) {
            if ((iter & 7u) == 0u &&
                __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
                return;
            }
            if (!ValidityBitIsValid(seg.valid_kind, seg_vwords, r)) continue;
            const uint32_t code = UnpackBitpackedU32(seg_packed, r, seg.bit_width);
            if (code >= seg.num_entries ||
                ((s_bits[code >> 5u] >> (code & 31u)) & 1u) == 0u) {
                continue;
            }
            const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
            if (fpreds.num_preds > 0u &&
                !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, abs_r)) {
                continue;
            }
            if (!check_ne(abs_r)) continue;
            UCollectEmitRowDev(static_cast<uint32_t>(abs_r), cap, d_out_rids, d_count);
        }
    } else {
        for (uint32_t r = tile.start + tx; r < r_end; r += 256u, ++iter) {
            if ((iter & 7u) == 0u &&
                __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
                return;
            }
            const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
            if (fpreds.num_preds > 0u &&
                !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, abs_r)) {
                continue;
            }
            if (!check_ne(abs_r)) continue;
            if (!ValidityBitIsValid(seg.valid_kind, seg_vwords, r)) continue;
            const uint32_t code = UnpackBitpackedU32(seg_packed, r, seg.bit_width);
            if (code >= seg.num_entries ||
                ((s_bits[code >> 5u] >> (code & 31u)) & 1u) == 0u) {
                continue;
            }
            UCollectEmitRowDev(static_cast<uint32_t>(abs_r), cap, d_out_rids, d_count);
        }
    }
}

// Compressed-domain FSST collector for like_len in [17..64] via FsstContainsPrecompRegOnly.
__launch_bounds__(256)
__global__ void UCollectNativeLikeFsst64Kernel(VNativeColView like_vn,
                                               const UCollectTile *__restrict__ tiles,
                                               UCollectFixedPredsPack fpreds,
                                               UCollectStrColDev ne_col,
                                               const uint64_t *__restrict__ d_char_mask,
                                               int like_len, int like_negate, uint32_t cap,
                                               uint32_t *__restrict__ d_out_rids,
                                               uint32_t *__restrict__ d_count) {
    __shared__ uint64_t s_char_mask[256];
    __shared__ uint64_t s_sym_A[256];
    __shared__ uint64_t s_sym_B[256];
    __shared__ uint64_t s_sym_H[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t s_self_bits[4];
    __shared__ uint32_t s_abort;
    __shared__ uint32_t s_ne_seg;
    __shared__ int32_t s_ne_single;

    const uint32_t tx = threadIdx.x;
    const UCollectTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = like_vn.d_segs[tile.seg_idx];

    s_char_mask[tx] = d_char_mask[tx];
    if (tx < 4u) s_self_bits[tx] = 0ULL;
    if (tx == 0u) {
        uint32_t ab =
            (__hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) ? 1u : 0u;
        uint32_t nseg = 0xFFFFFFFFu;
        int32_t nsgl = 0;
        if (ab == 0u && ne_col.kind == 1) {
            const uint64_t t_abs0 = seg.row_start + static_cast<uint64_t>(tile.start);
            const uint64_t t_abs1 = t_abs0 + static_cast<uint64_t>(tile.count);
            uint32_t dummy_r = 0u;
            nseg = FindVNativeSegDev(ne_col.vn, t_abs0, dummy_r);
            if (nseg != 0xFFFFFFFFu) {
                const VarcharNativeSegDesc &ns = ne_col.vn.d_segs[nseg];
                if (t_abs1 <= ns.row_start + static_cast<uint64_t>(ns.row_count)) {
                    nsgl = 1;
                    if (ns.valid_kind == TQEX_VALID_ALL_NULL ||
                        (ns.encoding == TQEX_VNATIVE_SEG_FSST && !ns.has_symtable)) {
                        ab = 1u;
                    }
                }
            }
        }
        s_abort = ab;
        s_ne_seg = nseg;
        s_ne_single = nsgl;
    }
    __syncthreads();
    if (s_abort != 0u) return;

    if (seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        const uint64_t sw = like_vn.d_fsst_syms[fbase + tx];
        const uint8_t sl = like_vn.d_fsst_slens[fbase + tx];
        s_slen[tx] = sl;
        uint64_t A = 0ULL, B = 0ULL, H = 0ULL;
        uint32_t sh = 0u;
        FsstBuildShiftAndSymEntry(sw, static_cast<uint32_t>(sl), s_char_mask, like_len, A, B, H,
                                  sh);
        s_sym_A[tx] = A;
        s_sym_B[tx] = B;
        s_sym_H[tx] = H;
        if (sh != 0u) {
            atomicOr(reinterpret_cast<U64 *>(&s_self_bits[tx >> 6u]),
                     static_cast<U64>(1ULL << (tx & 63u)));
        }
    }
    __syncthreads();

    const int32_t ne_single = s_ne_single;
    uint32_t cur_ne_seg = (s_ne_seg == 0xFFFFFFFFu) ? 0u : s_ne_seg;
    VarcharNativeSegDesc ne_single_desc{};
    if (ne_single != 0) ne_single_desc = ne_col.vn.d_segs[s_ne_seg];

    const uint8_t *seg_bytes = like_vn.d_bytes + seg.bytes_off;
    const uint32_t *coffs = like_vn.d_fsst_coffs + seg.fsst_row_off;
    const uint32_t *clens = like_vn.d_fsst_clens + seg.fsst_row_off;
    const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK && like_vn.d_valid_bits)
                                 ? (like_vn.d_valid_bits + (seg.valid_off >> 3u))
                                 : nullptr;
    const uint32_t r_end = tile.start + tile.count;

    uint32_t iter = 0u;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u, ++iter) {
        if ((iter & 3u) == 0u &&
            __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
            return;
        }
        const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
        if (fpreds.num_preds > 0u && !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, abs_r)) {
            continue;
        }
        if (ne_col.kind != 0 &&
            !UCollectNonEmptyCachedDev(ne_col, abs_r, cur_ne_seg, ne_single, ne_single_desc)) {
            continue;
        }
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
        const uint32_t cl = clens[r];
        uint32_t hit = 0u;
        if (cl > 0u) {
            hit = FsstContainsPrecompRegOnly(seg_bytes, coffs[r], cl, s_slen, s_sym_A, s_sym_B,
                                             s_sym_H, s_self_bits, s_char_mask, like_len);
        }
        if (like_negate ? (hit == 0u) : (hit != 0u)) {
            UCollectEmitRowDev(static_cast<uint32_t>(abs_r), cap, d_out_rids, d_count);
        }
    }
}

// Non-FSST (LOCAL_DICT / UNCOMPRESSED_INBLOCK / FALLBACK_FLAT / empty-pat) NATIVE_COMP collector.
__launch_bounds__(256)
__global__ void UCollectNativeLikeOtherKernel(VNativeColView like_vn,
                                              const UCollectTile *__restrict__ tiles,
                                              UCollectFixedPredsPack fpreds,
                                              UCollectStrColDev ne_col,
                                              const uint8_t *__restrict__ d_pat,
                                              const uint8_t *__restrict__ d_shift,
                                              int like_len, int like_negate, uint32_t cap,
                                              uint32_t *__restrict__ d_out_rids,
                                              uint32_t *__restrict__ d_count) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint32_t s_abort;
    __shared__ uint32_t s_ne_seg;
    __shared__ int32_t s_ne_single;

    const uint32_t tx = threadIdx.x;
    const UCollectTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = like_vn.d_segs[tile.seg_idx];

    if (like_len > 0) {
        s_shift[tx] = d_shift[tx];
        if (tx < 64u) s_pat[tx] = d_pat[tx];
    }
    if (tx == 0u) {
        uint32_t ab =
            (__hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) ? 1u : 0u;
        uint32_t nseg = 0xFFFFFFFFu;
        int32_t nsgl = 0;
        if (ab == 0u && ne_col.kind == 1) {
            const uint64_t t_abs0 = seg.row_start + static_cast<uint64_t>(tile.start);
            const uint64_t t_abs1 = t_abs0 + static_cast<uint64_t>(tile.count);
            uint32_t dummy_r = 0u;
            nseg = FindVNativeSegDev(ne_col.vn, t_abs0, dummy_r);
            if (nseg != 0xFFFFFFFFu) {
                const VarcharNativeSegDesc &ns = ne_col.vn.d_segs[nseg];
                if (t_abs1 <= ns.row_start + static_cast<uint64_t>(ns.row_count)) {
                    nsgl = 1;
                    if (ns.valid_kind == TQEX_VALID_ALL_NULL ||
                        (ns.encoding == TQEX_VNATIVE_SEG_FSST && !ns.has_symtable)) {
                        ab = 1u;
                    }
                }
            }
        }
        s_abort = ab;
        s_ne_seg = nseg;
        s_ne_single = nsgl;
    }
    __syncthreads();
    if (s_abort != 0u) return;

    const int32_t ne_single = s_ne_single;
    uint32_t cur_ne_seg = (s_ne_seg == 0xFFFFFFFFu) ? 0u : s_ne_seg;
    VarcharNativeSegDesc ne_single_desc{};
    if (ne_single != 0) ne_single_desc = ne_col.vn.d_segs[s_ne_seg];

    const uint32_t m = static_cast<uint32_t>(like_len);
    const uint32_t m1 = (m > 0u) ? (m - 1u) : 0u;
    const uint8_t pat_first = (m > 0u) ? s_pat[0] : 0u;
    const uint8_t pat_last = (m > 0u) ? s_pat[m1] : 0u;
    const uint32_t r_end = tile.start + tile.count;

    const uint8_t *seg_packed = like_vn.d_packed ? (like_vn.d_packed + seg.packed_off) : nullptr;
    const uint32_t *seg_idx = like_vn.d_idx ? (like_vn.d_idx + seg.idx_off) : nullptr;
    const uint8_t *seg_bytes = like_vn.d_bytes ? (like_vn.d_bytes + seg.bytes_off) : nullptr;
    const uint32_t *seg_coffs = (seg.encoding == TQEX_VNATIVE_SEG_FSST && like_vn.d_fsst_coffs)
                                    ? (like_vn.d_fsst_coffs + seg.fsst_row_off)
                                    : nullptr;
    const uint32_t *seg_clens = (seg.encoding == TQEX_VNATIVE_SEG_FSST && like_vn.d_fsst_clens)
                                    ? (like_vn.d_fsst_clens + seg.fsst_row_off)
                                    : nullptr;
    const uint64_t *seg_vwords = (seg.valid_kind == TQEX_VALID_BITMASK && like_vn.d_valid_bits)
                                     ? (like_vn.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;

    uint32_t iter = 0u;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u, ++iter) {
        if ((iter & 3u) == 0u &&
            __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
            return;
        }
        const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
        if (fpreds.num_preds > 0u && !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, abs_r)) {
            continue;
        }
        if (ne_col.kind != 0 &&
            !UCollectNonEmptyCachedDev(ne_col, abs_r, cur_ne_seg, ne_single, ne_single_desc)) {
            continue;
        }
        const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
            seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
            seg.empty_code, seg.bytes_len, seg_packed, seg_idx, seg_bytes, seg_coffs, seg_clens,
            seg_vwords, r);
        if (sp.is_null) continue;
        uint32_t hit = 0u;
        if (m == 0u) {
            hit = 1u;
        } else if (sp.len >= m && !sp.is_fsst) {
            hit = FastHorspoolMatchDev(sp.ptr, sp.len, m, m1, pat_first, pat_last, s_pat, s_shift);
        }
        if (like_negate ? (hit == 0u) : (hit != 0u)) {
            UCollectEmitRowDev(static_cast<uint32_t>(abs_r), cap, d_out_rids, d_count);
        }
    }
}

// Non-empty rows pass for COL_VARCHAR_FLAT like_col (handles arbitrary unsorted d_ne_row_ids).
__launch_bounds__(256)
__global__ void UCollectFlatLikeNeKernel(const uint8_t *__restrict__ d_bytes,
                                         const uint32_t *__restrict__ d_ends,
                                         const uint32_t *__restrict__ d_ne_rids,
                                         uint32_t ne_rows, UCollectFixedPredsPack fpreds,
                                         UCollectStrColDev ne_col,
                                         const uint8_t *__restrict__ d_pat,
                                         const uint8_t *__restrict__ d_shift,
                                         int like_len, int like_negate, uint32_t cap,
                                         uint32_t *__restrict__ d_out_rids,
                                         uint32_t *__restrict__ d_count) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    const uint32_t tx = threadIdx.x;
    if (like_len > 0) {
        s_shift[tx] = d_shift[tx];
        if (tx < 64u) s_pat[tx] = d_pat[tx];
    }
    __syncthreads();

    const uint32_t m = static_cast<uint32_t>(like_len);
    const uint32_t m1 = (m > 0u) ? (m - 1u) : 0u;
    const uint8_t pat_first = (m > 0u) ? s_pat[0] : 0u;
    const uint8_t pat_last = (m > 0u) ? s_pat[m1] : 0u;

    uint32_t cur_ne_seg = 0u;
    VarcharNativeSegDesc dummy_desc{};
    const uint32_t stride = gridDim.x * 256u;
    uint32_t iter = 0u;
    for (uint32_t k = blockIdx.x * 256u + tx; k < ne_rows; k += stride, ++iter) {
        if ((iter & 3u) == 0u &&
            __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
            return;
        }
        const uint32_t rid = d_ne_rids[k];
        const uint64_t abs_r = static_cast<uint64_t>(rid);
        if (fpreds.num_preds > 0u && !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, abs_r)) {
            continue;
        }
        if (ne_col.kind != 0 &&
            !UCollectNonEmptyCachedDev(ne_col, abs_r, cur_ne_seg, 0, dummy_desc)) {
            continue;
        }
        uint32_t hit = 0u;
        if (m == 0u) {
            hit = 1u;
        } else {
            const uint32_t b0 = d_ends[k];
            const uint32_t len = d_ends[k + 1u] - b0;
            if (len >= m) {
                hit = FastHorspoolMatchDev(d_bytes + b0, len, m, m1, pat_first, pat_last, s_pat,
                                           s_shift);
            }
        }
        if (like_negate ? (hit == 0u) : (hit != 0u)) {
            UCollectEmitRowDev(rid, cap, d_out_rids, d_count);
        }
    }
}

// General block-based collector for:
//   - like_col.kind == 0 (no LIKE filter; fixed preds and/or nonempty_str_col)
//   - like_col.kind == 2 (COL_VARCHAR_DICT, via precomputed d_like_bits or inline Horspool)
//   - like_col.kind == 3 (COL_VARCHAR_FLAT empty-rows pass for NOT LIKE / empty pattern)
//   - like_col.kind == 4 (COL_VARCHAR_COMP dict + FSST rows)
__launch_bounds__(256)
__global__ void UCollectGeneralBlocksKernel(const uint32_t *__restrict__ active_blks,
                                            uint32_t sub_shift, uint32_t sub_rows,
                                            uint64_t row_count, UCollectFixedPredsPack fpreds,
                                            UCollectStrColDev ne_col, UCollectStrColDev like_col,
                                            const uint32_t *__restrict__ d_like_bits,
                                            uint32_t like_nw,
                                            const uint8_t *__restrict__ d_pat,
                                            const uint8_t *__restrict__ d_shift,
                                            const uint64_t *__restrict__ d_char_mask,
                                            int like_len, int like_negate, uint32_t cap,
                                            uint32_t *__restrict__ d_out_rids,
                                            uint32_t *__restrict__ d_count) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint64_t s_cmask[256];
    __shared__ uint32_t s_abort;
    __shared__ uint32_t s_ne_seg;
    __shared__ int32_t s_ne_single;

    const uint32_t tx = threadIdx.x;
    const uint32_t blk_idx = blockIdx.x >> sub_shift;
    const uint32_t sub = blockIdx.x & ((1u << sub_shift) - 1u);
    const uint32_t blk_id = active_blks[blk_idx];
    const uint64_t r_start = static_cast<uint64_t>(blk_id) * 65536ULL +
                             static_cast<uint64_t>(sub) * static_cast<uint64_t>(sub_rows);
    uint64_t r_end = r_start + static_cast<uint64_t>(sub_rows);
    if (r_end > row_count) r_end = row_count;

    if (like_len > 0 && like_col.kind != 0 && d_like_bits == nullptr) {
        if (d_shift) s_shift[tx] = d_shift[tx];
        if (d_pat && tx < 64u) s_pat[tx] = d_pat[tx];
        if (like_col.kind == 4 && d_char_mask) s_cmask[tx] = d_char_mask[tx];
    }
    if (tx == 0u) {
        uint32_t ab =
            (__hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) ? 1u : 0u;
        uint32_t nseg = 0xFFFFFFFFu;
        int32_t nsgl = 0;
        if (ab == 0u && ne_col.kind == 1 && r_start < r_end) {
            uint32_t dummy_r = 0u;
            nseg = FindVNativeSegDev(ne_col.vn, r_start, dummy_r);
            if (nseg != 0xFFFFFFFFu) {
                const VarcharNativeSegDesc &ns = ne_col.vn.d_segs[nseg];
                if (r_end <= ns.row_start + static_cast<uint64_t>(ns.row_count)) {
                    nsgl = 1;
                    if (ns.valid_kind == TQEX_VALID_ALL_NULL ||
                        (ns.encoding == TQEX_VNATIVE_SEG_FSST && !ns.has_symtable)) {
                        ab = 1u;
                    }
                }
            }
        }
        s_abort = ab;
        s_ne_seg = nseg;
        s_ne_single = nsgl;
    }
    __syncthreads();
    if (s_abort != 0u) return;

    const int32_t ne_single = s_ne_single;
    uint32_t cur_ne_seg = (s_ne_seg == 0xFFFFFFFFu) ? 0u : s_ne_seg;
    VarcharNativeSegDesc ne_single_desc{};
    if (ne_single != 0) ne_single_desc = ne_col.vn.d_segs[s_ne_seg];

    const uint32_t m = static_cast<uint32_t>(like_len);
    const uint32_t m1 = (m > 0u) ? (m - 1u) : 0u;
    const uint8_t pat_first = (m > 0u && like_col.kind != 0 && d_like_bits == nullptr) ? s_pat[0] : 0u;
    const uint8_t pat_last = (m > 0u && like_col.kind != 0 && d_like_bits == nullptr) ? s_pat[m1] : 0u;

    uint32_t iter = 0u;
    for (uint64_t r = r_start + tx; r < r_end; r += 256ULL, ++iter) {
        if ((iter & 3u) == 0u &&
            __hip_atomic_load(d_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) > cap) {
            return;
        }
        if (fpreds.num_preds > 0u && !EvalFixedPredsDev(fpreds.num_preds, fpreds.preds, r)) {
            continue;
        }
        if (ne_col.kind != 0 &&
            !UCollectNonEmptyCachedDev(ne_col, r, cur_ne_seg, ne_single, ne_single_desc)) {
            continue;
        }
        if (like_col.kind == 2) {
            const uint32_t c = like_col.d_dict_codes[r];
            if (c == 0xFFFFFFFFu) continue;
            uint32_t hit = 0u;
            if (m == 0u) {
                hit = 1u;
            } else if (c >= 1u && c <= like_col.dict_num_unique) {
                if (d_like_bits != nullptr) {
                    const uint32_t widx = c >> 5u;
                    if (widx < like_nw) hit = (d_like_bits[widx] >> (c & 31u)) & 1u;
                } else {
                    const uint32_t len = like_col.d_dict_len[c];
                    if (len >= m) {
                        hit = FastHorspoolMatchDev(
                            like_col.d_dict_bytes + static_cast<size_t>(like_col.d_dict_off[c]),
                            len, m, m1, pat_first, pat_last, s_pat, s_shift);
                    }
                }
            }
            if (like_negate ? (hit != 0u) : (hit == 0u)) continue;
        } else if (like_col.kind == 3) {
            // Empty-rows complement pass for COL_VARCHAR_FLAT (only launched for NOT LIKE or m==0).
            if (like_col.d_row_len[r] != 0u) continue;
        } else if (like_col.kind == 4) {
            const uint16_t rl = like_col.d_row_len[r];
            if (rl == 0xFFFFu) continue;
            uint32_t hit = 0u;
            if (m == 0u) {
                hit = 1u;
            } else if (rl != 0u) {
                const uint32_t ref = like_col.d_comp_row_ref[r];
                if (ref != 0xFFFFFFFFu) {
                    if ((ref & 0x80000000u) == 0u) {
                        const uint32_t b0 = like_col.d_comp_dict_ends[ref];
                        const uint32_t len = like_col.d_comp_dict_ends[ref + 1u] - b0;
                        if (len >= m) {
                            hit = FastHorspoolMatchDev(like_col.d_comp_dict_bytes + b0, len, m, m1,
                                                       pat_first, pat_last, s_pat, s_shift);
                        }
                    } else {
                        const uint32_t fidx = ref & 0x7FFFFFFFu;
                        const uint32_t cl = like_col.d_comp_fsst_clens[fidx];
                        if (cl > 0u) {
                            const uint32_t fseg = like_col.d_comp_fsst_row_seg[fidx];
                            hit = FsstContainsRegOnly(
                                like_col.d_comp_fsst_cbytes, like_col.d_comp_fsst_coffs[fidx], cl,
                                like_col.d_comp_fsst_syms + static_cast<size_t>(fseg) * 256u,
                                like_col.d_comp_fsst_slens + static_cast<size_t>(fseg) * 256u,
                                s_cmask, like_len);
                        }
                    }
                }
            }
            if (like_negate ? (hit != 0u) : (hit == 0u)) continue;
        }
        UCollectEmitRowDev(static_cast<uint32_t>(r), cap, d_out_rids, d_count);
    }
}

static int RunUnorderedFilterCollectRowIds(const ResFilteredTopNSpec *spec,
                                           uint32_t *out_row_ids, uint32_t *out_count,
                                           uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit,
                                           void *str_ctx) {
    if (!out_row_ids) return -1;
    if (spec->num_preds > 4u || spec->window == 0u || spec->window > kMaxUnorderedCollectRows) {
        return 1;
    }
    if (spec->like_col_idx == kNoCol && spec->nonempty_str_col_idx == kNoCol &&
        spec->num_preds == 0u) {
        return 1;
    }
    if (spec->like_col_idx != kNoCol && spec->like_len > 64u) return 1;
    if (spec->like_col_idx != kNoCol && spec->like_len > 0u && !spec->like_lit) return -1;

    std::shared_ptr<GpuColEntry> e_like, e_ne, e_emit;
    std::shared_ptr<GpuColEntry> e_pred[4];
    std::shared_ptr<GpuFixedCol> f_pred[4];
    const GpuFixedCol *pred_cols[4]{};

    UCollectStrColDev like_dev{};
    UCollectStrColDev ne_dev{};
    FlexStrColDev emit_dev{};
    const bool want_emit = (emit_str_col_idx != kNoCol && str_emit != nullptr);
    if (want_emit) {
        e_emit = Store().Find({spec->table_hash, spec->row_count, emit_str_col_idx, 0});
        if (!e_emit) return 1;
        emit_dev = MakeFlexStrColDev(e_emit.get());
        if (emit_dev.kind == 0) return 1;
    }

    if (spec->like_col_idx != kNoCol) {
        e_like = Store().Find({spec->table_hash, spec->row_count, spec->like_col_idx, 0});
        if (!e_like) return 1;
        like_dev = MakeUCollectStrColDev(e_like.get());
        if (like_dev.kind == 0) return 1;
        if (spec->like_len == 0u && spec->like_negate != 0) {
            *out_count = 0u;
            return 0;
        }
    }
    if (spec->nonempty_str_col_idx != kNoCol) {
        e_ne = Store().Find({spec->table_hash, spec->row_count, spec->nonempty_str_col_idx, 0});
        if (!e_ne) return 1;
        ne_dev = MakeUCollectStrColDev(e_ne.get());
        if (ne_dev.kind == 0) return 1;
        bool all_empty_or_null = false;
        if (e_ne->layout == COL_VARCHAR_NATIVE_COMP && e_ne->vnative) {
            all_empty_or_null =
                (e_ne->vnative->empty_rows + e_ne->vnative->null_rows >= e_ne->vnative->total_rows);
        } else if (e_ne->layout == COL_VARCHAR_DICT && e_ne->vdict) {
            all_empty_or_null =
                (e_ne->vdict->empty_rows + e_ne->vdict->null_rows >= e_ne->vdict->total_rows);
        } else if (e_ne->layout == COL_VARCHAR_FLAT && e_ne->vflat) {
            all_empty_or_null = (e_ne->vflat->ne_rows == 0u);
        } else if (e_ne->layout == COL_VARCHAR_COMP && e_ne->vcomp) {
            all_empty_or_null =
                (e_ne->vcomp->empty_rows + e_ne->vcomp->null_rows >= e_ne->vcomp->total_rows);
        }
        if (all_empty_or_null) {
            *out_count = 0u;
            return 0;
        }
    }
    for (uint32_t p = 0u; p < spec->num_preds; ++p) {
        const ColKey pkey{spec->table_hash, spec->row_count, spec->preds[p].col_idx, 0};
        e_pred[p] = Store().Find(pkey);
        f_pred[p] = ResolveFixedColView(pkey, e_pred[p], nullptr);
        if (!f_pred[p]) return 1;
        pred_cols[p] = f_pred[p].get();
    }

    // Host-side 64K-row ZoneMap block pruning on fixed predicates.
    std::vector<uint32_t> h_active_blks;
    SelectActiveBlocks(spec->row_count, spec->num_preds, spec->preds, pred_cols, h_active_blks);
    if (h_active_blks.empty()) {
        *out_count = 0u;
        return 0;
    }

    UCollectFixedPredsPack fpreds{};
    fpreds.num_preds = spec->num_preds;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) {
        fpreds.preds[p].d_data = pred_cols[p]->d_data;
        fpreds.preds[p].d_valid = pred_cols[p]->has_null ? pred_cols[p]->d_valid : nullptr;
        fpreds.preds[p].width = pred_cols[p]->width;
        fpreds.preds[p].op = spec->preds[p].op;
        fpreds.preds[p].in_count = spec->preds[p].in_count;
        for (int k = 0; k < 8; ++k) fpreds.preds[p].vals[k] = spec->preds[p].vals[k];
    }

    const uint32_t cap = spec->window;
    const uint32_t total_64k_blks = static_cast<uint32_t>((spec->row_count + 65535ULL) / 65536ULL);

    // Prebuild segment tiles when like_col is COL_VARCHAR_NATIVE_COMP (pruned against active_blks,
    // with host-precomputed ne_seg_info so GPU blocks never binary-search ne_col).
    std::vector<UCollectTile> fsst_tiles;
    std::vector<UCollectTile> dict_tiles;
    std::vector<UCollectTile> other_tiles;
    if (like_dev.kind == 1) {
        std::vector<uint8_t> blk_keep;
        if (spec->num_preds > 0u && h_active_blks.size() < total_64k_blks) {
            blk_keep.assign(total_64k_blks, 0u);
            for (uint32_t b : h_active_blks) {
                if (b < total_64k_blks) blk_keep[b] = 1u;
            }
        }
        const auto &vn_col = *e_like->vnative;
        const auto *ne_vn = (ne_dev.kind == 1 && e_ne) ? e_ne->vnative.get() : nullptr;
        uint32_t ne_cursor = 0u;
        fsst_tiles.reserve(vn_col.num_segs);
        dict_tiles.reserve(vn_col.num_segs);
        for (uint32_t s = 0u; s < vn_col.num_segs; ++s) {
            const VarcharNativeSegDesc &seg = vn_col.h_segs[s];
            if (seg.row_count == 0u || seg.valid_kind == TQEX_VALID_ALL_NULL) continue;
            if (seg.encoding == TQEX_VNATIVE_SEG_FSST && !seg.has_symtable &&
                spec->like_negate == 0 && spec->like_len > 0u) {
                continue;
            }
            const bool is_fsst_match = (seg.encoding == TQEX_VNATIVE_SEG_FSST &&
                                        seg.has_symtable != 0u && spec->like_len > 0u);
            const bool is_dict_match =
                (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT && seg.num_entries > 0u &&
                 seg.num_entries <= kUCollectDictMaxEntries && spec->like_len > 0u &&
                 vn_col.d_packed != nullptr && vn_col.d_idx != nullptr &&
                 vn_col.d_bytes != nullptr);
            const uint32_t tile_step = is_dict_match ? kUCollectDictTileRows : kUCollectTileRows;
            for (uint32_t off = 0u; off < seg.row_count; off += tile_step) {
                const uint32_t cnt = std::min<uint32_t>(tile_step, seg.row_count - off);
                const uint64_t r0 = seg.row_start + static_cast<uint64_t>(off);
                const uint64_t r1_excl = r0 + static_cast<uint64_t>(cnt);
                if (!blk_keep.empty()) {
                    const uint32_t b0 = static_cast<uint32_t>(r0 >> 16u);
                    const uint32_t b1 = static_cast<uint32_t>((r1_excl - 1ULL) >> 16u);
                    bool any_on = false;
                    for (uint32_t b = b0; b <= b1 && b < total_64k_blks; ++b) {
                        if (blk_keep[b] != 0u) {
                            any_on = true;
                            break;
                        }
                    }
                    if (!any_on) continue;
                }
                uint32_t ne_info = 0xFFFFFFFFu;
                if (ne_vn && ne_vn->num_segs > 0u) {
                    while (ne_cursor < ne_vn->num_segs &&
                           ne_vn->h_segs[ne_cursor].row_start +
                                   static_cast<uint64_t>(ne_vn->h_segs[ne_cursor].row_count) <=
                               r0) {
                        ++ne_cursor;
                    }
                    if (ne_cursor < ne_vn->num_segs && ne_vn->h_segs[ne_cursor].row_start <= r0) {
                        const VarcharNativeSegDesc &ns = ne_vn->h_segs[ne_cursor];
                        if (r1_excl <= ns.row_start + static_cast<uint64_t>(ns.row_count)) {
                            if (ns.valid_kind == TQEX_VALID_ALL_NULL ||
                                (ns.encoding == TQEX_VNATIVE_SEG_FSST && !ns.has_symtable)) {
                                continue; // entire tile guaranteed empty/NULL in ne_col!
                            }
                            ne_info = 0x80000000u | ne_cursor;
                        } else {
                            ne_info = ne_cursor;
                        }
                    }
                }
                if (is_fsst_match) {
                    fsst_tiles.push_back({s, off, cnt, ne_info});
                } else if (is_dict_match) {
                    dict_tiles.push_back({s, off, cnt, ne_info});
                } else {
                    other_tiles.push_back({s, off, cnt, ne_info});
                }
            }
        }
        if (fsst_tiles.empty() && dict_tiles.empty() && other_tiles.empty()) {
            *out_count = 0u;
            return 0;
        }
    }

    const bool use_dict_bits = (like_dev.kind == 2 && spec->like_len > 0u &&
                                like_dev.dict_num_unique > 0u &&
                                like_dev.dict_num_unique <= 1048576u);
    const uint32_t dict_like_nw =
        use_dict_bits ? std::max<uint32_t>(1u, (like_dev.dict_num_unique + 1u + 31u) / 32u) : 0u;

    size_t need = 8192u;
    need += Align256(size_t(cap) * sizeof(uint32_t));
    if (want_emit) {
        need += Align256(size_t(cap) * sizeof(uint32_t)) * 2u + Align256(size_t(cap));
    }
    need += Align256(std::max<size_t>(1u, h_active_blks.size()) * sizeof(uint32_t));
    need += Align256(std::max<size_t>(1u, fsst_tiles.size() + dict_tiles.size() +
                                              other_tiles.size()) *
                     sizeof(UCollectTile));
    if (dict_like_nw > 0u) need += Align256(size_t(dict_like_nw) * sizeof(uint32_t));

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());

    uint32_t *d_out_rids = ba.Alloc<uint32_t>(cap);
    uint32_t *d_elens = want_emit ? ba.Alloc<uint32_t>(cap) : nullptr;
    uint32_t *d_eoffs = want_emit ? ba.Alloc<uint32_t>(cap) : nullptr;
    uint8_t *d_enulls = want_emit ? ba.Alloc<uint8_t>(cap) : nullptr;
    uint32_t *d_count = ba.Alloc<uint32_t>(1u);
    uint64_t *d_char_mask = ba.Alloc<uint64_t>(256u);
    uint8_t *d_pat = ba.Alloc<uint8_t>(64u);
    uint8_t *d_shift = ba.Alloc<uint8_t>(256u);
    uint32_t *d_active_blks =
        (like_dev.kind != 1) ? ba.Alloc<uint32_t>(std::max<size_t>(1u, h_active_blks.size()))
                             : nullptr;
    UCollectTile *d_fsst_tiles =
        !fsst_tiles.empty() ? ba.Alloc<UCollectTile>(fsst_tiles.size()) : nullptr;
    UCollectTile *d_dict_tiles =
        !dict_tiles.empty() ? ba.Alloc<UCollectTile>(dict_tiles.size()) : nullptr;
    UCollectTile *d_other_tiles =
        !other_tiles.empty() ? ba.Alloc<UCollectTile>(other_tiles.size()) : nullptr;
    uint32_t *d_like_bits = (dict_like_nw > 0u) ? ba.Alloc<uint32_t>(dict_like_nw) : nullptr;
    if (!d_out_rids || !d_count || !d_char_mask || !d_pat || !d_shift ||
        (want_emit && (!d_elens || !d_eoffs || !d_enulls)) ||
        (like_dev.kind != 1 && !d_active_blks) || (!fsst_tiles.empty() && !d_fsst_tiles) ||
        (!dict_tiles.empty() && !d_dict_tiles) || (!other_tiles.empty() && !d_other_tiles) ||
        (dict_like_nw > 0u && !d_like_bits)) {
        return 1;
    }

    if (hipMemsetAsync(d_count, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;

    // Stage small H2D tables + tile descriptors in pinned sc.h_meta() for true zero-copy DMA!
    size_t h_stage_off = 256u; // reserve [0..255] for D2H d_count
    auto stage_h2d = [&](void *d_dst, const void *h_src, size_t nbytes) -> bool {
        if (nbytes == 0u) return true;
        if (h_stage_off + nbytes <= sc.h_meta_cap()) {
            uint8_t *p = sc.h_meta() + h_stage_off;
            std::memcpy(p, h_src, nbytes);
            h_stage_off = Align256(h_stage_off + nbytes);
            return hipMemcpyAsync(d_dst, p, nbytes, hipMemcpyHostToDevice, stream) == hipSuccess;
        }
        return hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, stream) == hipSuccess;
    };

    if (like_dev.kind != 0 && spec->like_len > 0u) {
        uint8_t h_pat[64];
        uint8_t h_shift[256];
        PrepareHorspool256(spec->like_lit, spec->like_len, h_pat, h_shift);
        if (!stage_h2d(d_pat, h_pat, 64u) || !stage_h2d(d_shift, h_shift, 256u)) {
            return -1;
        }
        if (!fsst_tiles.empty() || like_dev.kind == 4) {
            uint64_t h_cm[256]{};
            BuildShiftAndMask64(spec->like_lit, spec->like_len, false, h_cm);
            if (!stage_h2d(d_char_mask, h_cm, sizeof(h_cm))) {
                return -1;
            }
        }
    }

    if (like_dev.kind == 1) {
        if (!dict_tiles.empty()) {
            if (!stage_h2d(d_dict_tiles, dict_tiles.data(),
                           dict_tiles.size() * sizeof(UCollectTile))) {
                return -1;
            }
            const unsigned grid = static_cast<unsigned>(dict_tiles.size());
            UCollectNativeLikeDictKernel<<<grid, 256, 0, stream>>>(
                like_dev.vn, d_dict_tiles, fpreds, ne_dev, d_pat, d_shift,
                static_cast<int>(spec->like_len), spec->like_negate ? 1 : 0, cap, d_out_rids,
                d_count);
            if (hipGetLastError() != hipSuccess) return -1;
        }
        if (!fsst_tiles.empty()) {
            if (!stage_h2d(d_fsst_tiles, fsst_tiles.data(),
                           fsst_tiles.size() * sizeof(UCollectTile))) {
                return -1;
            }
            const unsigned grid = static_cast<unsigned>(fsst_tiles.size());
            if (spec->like_len <= 16u) {
                UCollectNativeLikeFsst16Kernel<<<grid, 256, 0, stream>>>(
                    like_dev.vn, d_fsst_tiles, fpreds, ne_dev, d_char_mask,
                    static_cast<int>(spec->like_len), spec->like_negate ? 1 : 0, cap, d_out_rids,
                    d_count);
            } else {
                UCollectNativeLikeFsst64Kernel<<<grid, 256, 0, stream>>>(
                    like_dev.vn, d_fsst_tiles, fpreds, ne_dev, d_char_mask,
                    static_cast<int>(spec->like_len), spec->like_negate ? 1 : 0, cap, d_out_rids,
                    d_count);
            }
            if (hipGetLastError() != hipSuccess) return -1;
        }
        if (!other_tiles.empty()) {
            if (!stage_h2d(d_other_tiles, other_tiles.data(),
                           other_tiles.size() * sizeof(UCollectTile))) {
                return -1;
            }
            const unsigned grid = static_cast<unsigned>(other_tiles.size());
            UCollectNativeLikeOtherKernel<<<grid, 256, 0, stream>>>(
                like_dev.vn, d_other_tiles, fpreds, ne_dev, d_pat, d_shift,
                static_cast<int>(spec->like_len), spec->like_negate ? 1 : 0, cap, d_out_rids,
                d_count);
            if (hipGetLastError() != hipSuccess) return -1;
        }
    } else if (like_dev.kind == 3) {
        const auto &vf = *e_like->vflat;
        if (vf.ne_rows > 0u) {
            const unsigned ngrid = std::min<unsigned>(4096u, (vf.ne_rows + 255u) / 256u);
            UCollectFlatLikeNeKernel<<<ngrid, 256, 0, stream>>>(
                vf.d_bytes, vf.d_ends, vf.d_ne_row_ids, vf.ne_rows, fpreds, ne_dev, d_pat, d_shift,
                static_cast<int>(spec->like_len), spec->like_negate ? 1 : 0, cap, d_out_rids,
                d_count);
            if (hipGetLastError() != hipSuccess) return -1;
        }
        if ((spec->like_negate != 0 || spec->like_len == 0u) && vf.empty_rows > 0ULL) {
            const uint32_t na = static_cast<uint32_t>(h_active_blks.size());
            const uint32_t sub_shift = (na <= 1024u) ? 2u : 0u;
            const uint32_t sub_rows = (sub_shift == 2u) ? 16384u : 65536u;
            if (hipMemcpyAsync(d_active_blks, h_active_blks.data(), size_t(na) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            UCollectGeneralBlocksKernel<<<na << sub_shift, 256, 0, stream>>>(
                d_active_blks, sub_shift, sub_rows, spec->row_count, fpreds, ne_dev, like_dev,
                nullptr, 0u, d_pat, d_shift, d_char_mask, static_cast<int>(spec->like_len),
                spec->like_negate ? 1 : 0, cap, d_out_rids, d_count);
            if (hipGetLastError() != hipSuccess) return -1;
        }
    } else {
        if (use_dict_bits) {
            const uint32_t num_tiles = (like_dev.dict_num_unique + 1u + 255u) / 256u;
            const uint32_t dgrid = std::min<uint32_t>(num_tiles, 4096u);
            ResFilteredDictContainsBitsFastKernel<<<dgrid, 256, 0, stream>>>(
                like_dev.d_dict_bytes, like_dev.d_dict_off, like_dev.d_dict_len,
                like_dev.dict_num_unique, d_like_bits, dict_like_nw, d_pat, d_shift,
                static_cast<int>(spec->like_len));
            if (hipGetLastError() != hipSuccess) return -1;
        }
        const uint32_t na = static_cast<uint32_t>(h_active_blks.size());
        const uint32_t sub_shift = (na <= 1024u) ? 2u : 0u;
        const uint32_t sub_rows = (sub_shift == 2u) ? 16384u : 65536u;
        if (hipMemcpyAsync(d_active_blks, h_active_blks.data(), size_t(na) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        UCollectGeneralBlocksKernel<<<na << sub_shift, 256, 0, stream>>>(
            d_active_blks, sub_shift, sub_rows, spec->row_count, fpreds, ne_dev, like_dev,
            d_like_bits, dict_like_nw, d_pat, d_shift, d_char_mask,
            static_cast<int>(spec->like_len), spec->like_negate ? 1 : 0, cap, d_out_rids, d_count);
        if (hipGetLastError() != hipSuccess) return -1;
    }

    uint32_t *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipMemcpyAsync(h_cnt, d_count, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t total = *h_cnt;
    if (total == 0u) {
        *out_count = 0u;
        return 0;
    }
    if (total > cap) {
        *out_count = cap;
        return 1;
    }

    if (!want_emit) {
        uint32_t *h_rids = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipMemcpyAsync(h_rids, d_out_rids, size_t(total) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        std::sort(h_rids, h_rids + total);
        std::memcpy(out_row_ids, h_rids, size_t(total) * sizeof(uint32_t));
        *out_count = total;
        return 0;
    }

    // Fused emit path: run FlexTopNMeasureLensKernel directly on d_out_rids (zero d_erids H2D
    // copy, 1 fewer hipStreamSynchronize!) and sort order[0..total-1] by rid on host.
    const unsigned eblks = (total + 255u) / 256u;
    FlexTopNMeasureLensKernel<<<eblks, 256, 0, stream>>>(emit_dev, d_out_rids, total, d_elens,
                                                         d_enulls);
    if (hipGetLastError() != hipSuccess) return -1;

    const size_t off_rids = 0u;
    const size_t off_lens = off_rids + Align256(size_t(total) * sizeof(uint32_t));
    const size_t off_offs = off_lens + Align256(size_t(total) * sizeof(uint32_t));
    const size_t off_nulls = off_offs + Align256(size_t(total) * sizeof(uint32_t));
    const size_t off_flat = off_nulls + Align256(size_t(total));
    if (off_flat > sc.h_meta_cap() && !sc.Ensure(0u, off_flat)) return 1;

    uint32_t *h_rids = reinterpret_cast<uint32_t *>(sc.h_meta() + off_rids);
    uint32_t *h_lens = reinterpret_cast<uint32_t *>(sc.h_meta() + off_lens);
    uint32_t *h_offs = reinterpret_cast<uint32_t *>(sc.h_meta() + off_offs);
    uint8_t *h_nulls = sc.h_meta() + off_nulls;
    if (hipMemcpyAsync(h_rids, d_out_rids, size_t(total) * sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(h_lens, d_elens, size_t(total) * sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(h_nulls, d_enulls, size_t(total), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    uint64_t tot_bytes = 0ULL;
    for (uint32_t i = 0u; i < total; ++i) {
        h_offs[i] = static_cast<uint32_t>(tot_bytes);
        if (!h_nulls[i]) tot_bytes += static_cast<uint64_t>(h_lens[i]);
    }
    if (tot_bytes > (1ULL << 30)) return 1;

    const uint8_t *h_flat_ptr = nullptr;
    std::vector<uint8_t> h_flat_vec;
    struct LocalDevBuf {
        void *ptr = nullptr;
        ~LocalDevBuf() {
            if (ptr) (void)hipFree(ptr);
        }
    } fallback_dev;

    if (tot_bytes > 0ULL) {
        uint8_t *d_ebytes = ba.Alloc<uint8_t>(static_cast<size_t>(tot_bytes));
        if (!d_ebytes) {
            if (hipMalloc(&fallback_dev.ptr, static_cast<size_t>(tot_bytes)) != hipSuccess) {
                (void)hipGetLastError();
                return 1;
            }
            d_ebytes = static_cast<uint8_t *>(fallback_dev.ptr);
        }
        if (hipMemcpyAsync(d_eoffs, h_offs, size_t(total) * sizeof(uint32_t), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
        FlexTopNCopyBytesKernel<<<eblks, 256, 0, stream>>>(emit_dev, d_out_rids, d_eoffs, total,
                                                           d_ebytes);
        if (hipGetLastError() != hipSuccess) return -1;

        uint8_t *dst_flat = nullptr;
        if (off_flat + static_cast<size_t>(tot_bytes) <= sc.h_meta_cap()) {
            dst_flat = sc.h_meta() + off_flat;
        } else {
            h_flat_vec.resize(static_cast<size_t>(tot_bytes));
            dst_flat = h_flat_vec.data();
        }
        if (hipMemcpyAsync(dst_flat, d_ebytes, static_cast<size_t>(tot_bytes),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            return -1;
        }
        h_flat_ptr = dst_flat;
    }

    // Overlap host sorting of (rid, orig_idx) with FlexTopNCopyBytesKernel + D2H DMA!
    std::vector<uint64_t> packed_ord(total);
    for (uint32_t i = 0u; i < total; ++i) {
        packed_ord[i] = (static_cast<uint64_t>(h_rids[i]) << 32u) | static_cast<uint64_t>(i);
    }
    std::sort(packed_ord.begin(), packed_ord.end());

    if (tot_bytes > 0ULL && hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    *out_count = total;
    for (uint32_t i = 0u; i < total; ++i) {
        const uint32_t rid = static_cast<uint32_t>(packed_ord[i] >> 32u);
        const uint32_t src = static_cast<uint32_t>(packed_ord[i] & 0xFFFFFFFFu);
        out_row_ids[i] = rid;
        const int32_t is_null = h_nulls[src] ? 1 : 0;
        const uint32_t len = is_null ? 0u : h_lens[src];
        const uint8_t *ptr = (!is_null && len > 0u) ? (h_flat_ptr + h_offs[src]) : nullptr;
        if (str_emit(str_ctx, rid, ptr, len, is_null) != 0) return -1;
    }
    return 0;
}

} // namespace

// ============================================================================
// Public Entry Point 1: ResPointSelectI64
// ============================================================================
int ResPointSelectI64(uint64_t table_hash, uint64_t row_count,
                      uint32_t col_idx, int64_t eq_val,
                      uint32_t max_rows, uint32_t *out_row_ids, uint32_t *out_count) {
    if (!row_count || row_count > (1ULL << 30) || !out_count || (max_rows > 0u && !out_row_ids)) {
        return -1;
    }
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;
    if (e->layout == COL_FIXED_COMP && e->fixed_comp) {
        return FixedCompPointSelectI64(e, eq_val, max_rows, out_row_ids, out_count);
    }
    if (e->layout != COL_FIXED || !e->fixed) return 1;
    const GpuFixedCol &c = *e->fixed;

    if (eq_val < c.min_val || eq_val > c.max_val) {
        *out_count = 0u;
        return 0;
    }

    ResFixedPred pred{};
    pred.col_idx = col_idx;
    pred.op = RP_EQ;
    pred.in_count = 1;
    pred.vals[0] = eq_val;
    const GpuFixedCol *pred_col_ptr = &c;
    std::vector<uint32_t> h_active_blks;
    SelectActiveBlocks(row_count, 1u, &pred, &pred_col_ptr, h_active_blks);
    if (h_active_blks.empty()) {
        *out_count = 0u;
        return 0;
    }

    const uint32_t num_active = static_cast<uint32_t>(h_active_blks.size());
    const uint32_t sub_shift = (num_active <= 1024u) ? 2u : 0u;
    const uint32_t sub_rows = (sub_shift == 2u) ? 16384u : 65536u;
    const uint32_t grid = num_active << sub_shift;

    const size_t need = Align256(size_t(num_active) * sizeof(uint32_t)) +
                        Align256(size_t(std::max<uint32_t>(max_rows, 1u)) * sizeof(uint32_t)) +
                        1024u;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_active_blks = ba.Alloc<uint32_t>(num_active);
    uint32_t *d_out_rids = ba.Alloc<uint32_t>(std::max<uint32_t>(max_rows, 1u));
    uint32_t *d_out_cnt = ba.Alloc<uint32_t>(1);
    if (!d_active_blks || !d_out_rids || !d_out_cnt) return 1;

    if (hipMemcpyAsync(d_active_blks, h_active_blks.data(), size_t(num_active) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_out_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    if (c.width == 1) {
        ResPointSelectKernel<int8_t><<<grid, 256, 0, stream>>>(
            static_cast<const int8_t *>(c.d_data), c.d_valid, d_active_blks,
            sub_shift, sub_rows, row_count, eq_val, max_rows, d_out_rids, d_out_cnt);
    } else if (c.width == 2) {
        ResPointSelectKernel<int16_t><<<grid, 256, 0, stream>>>(
            static_cast<const int16_t *>(c.d_data), c.d_valid, d_active_blks,
            sub_shift, sub_rows, row_count, eq_val, max_rows, d_out_rids, d_out_cnt);
    } else if (c.width == 4) {
        ResPointSelectKernel<int32_t><<<grid, 256, 0, stream>>>(
            static_cast<const int32_t *>(c.d_data), c.d_valid, d_active_blks,
            sub_shift, sub_rows, row_count, eq_val, max_rows, d_out_rids, d_out_cnt);
    } else {
        ResPointSelectKernel<int64_t><<<grid, 256, 0, stream>>>(
            static_cast<const int64_t *>(c.d_data), c.d_valid, d_active_blks,
            sub_shift, sub_rows, row_count, eq_val, max_rows, d_out_rids, d_out_cnt);
    }

    uint32_t *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_cnt, d_out_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    const uint32_t total = *h_cnt;
    if (total > max_rows) return 1;
    if (total == 0u) {
        *out_count = 0u;
        return 0;
    }
    if (hipMemcpyAsync(out_row_ids, d_out_rids, size_t(total) * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    std::sort(out_row_ids, out_row_ids + total);
    *out_count = total;
    return 0;
}

// ============================================================================
// Public Entry Point 2: ResFilteredTopN
// ============================================================================
int ResFilteredTopN(const ResFilteredTopNSpec *spec,
                    uint32_t *out_row_ids, uint32_t *out_count,
                    uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit, void *str_ctx) {
    if (!spec || !out_count || !spec->row_count || spec->row_count > (1ULL << 30)) return -1;
    if (spec->num_order_keys == 0u) {
        return RunUnorderedFilterCollectRowIds(spec, out_row_ids, out_count, emit_str_col_idx,
                                               str_emit, str_ctx);
    }
    if (spec->num_preds > 4u || spec->num_order_keys > 2u ||
        spec->window == 0u || spec->window > 1024u) {
        return 1;
    }
    if (spec->like_col_idx != kNoCol && spec->like_len > 64u) return 1;
    if (spec->like_col_idx != kNoCol && spec->like_len > 0u && !spec->like_lit) return -1;

    // Fast dispatch for string primary ORDER BY on COL_VARCHAR_NATIVE_COMP
    if (spec->order_is_str[0] != 0) {
        auto e_ord0_chk = Store().Find({spec->table_hash, spec->row_count, spec->order_col_idx[0], 0});
        if (e_ord0_chk && e_ord0_chk->layout == COL_VARCHAR_NATIVE_COMP && e_ord0_chk->vnative) {
            return NativeVarcharFilteredTopN(spec, out_row_ids, out_count, emit_str_col_idx,
                                             str_emit, str_ctx);
        }
    }

    // Look up all required resident columns
    std::shared_ptr<GpuColEntry> e_like, e_ne, e_emit;
    std::shared_ptr<GpuColEntry> e_pred[4];
    std::shared_ptr<GpuColEntry> e_ord[2];
    std::shared_ptr<GpuFixedCol> f_pred[4];
    std::shared_ptr<GpuFixedCol> f_ord[2];
    const GpuFixedCol *pred_cols[4]{};

    auto is_native_str = [](const std::shared_ptr<GpuColEntry> &e) {
        return e && e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative;
    };
    bool any_native_str = false;

    if (spec->like_col_idx != kNoCol) {
        e_like = Store().Find({spec->table_hash, spec->row_count, spec->like_col_idx, 0});
        if (!e_like) return 1;
        if (is_native_str(e_like)) any_native_str = true;
        else if (e_like->layout != COL_VARCHAR_DICT || !e_like->vdict) return 1;
        if (spec->like_len == 0u && spec->like_negate) {
            // NOT (x LIKE '%%') is always FALSE (or UNKNOWN on NULL)
            *out_count = 0u;
            return 0;
        }
    }
    if (spec->nonempty_str_col_idx != kNoCol) {
        e_ne = Store().Find({spec->table_hash, spec->row_count, spec->nonempty_str_col_idx, 0});
        if (!e_ne) return 1;
        if (is_native_str(e_ne)) {
            any_native_str = true;
            if (e_ne->vnative->total_rows == e_ne->vnative->empty_rows + e_ne->vnative->null_rows) {
                *out_count = 0u;
                return 0;
            }
        } else if (e_ne->layout == COL_VARCHAR_DICT && e_ne->vdict) {
            if (e_ne->vdict->total_rows == e_ne->vdict->empty_rows + e_ne->vdict->null_rows) {
                *out_count = 0u;
                return 0;
            }
        } else {
            return 1;
        }
    }
    for (uint32_t p = 0; p < spec->num_preds; ++p) {
        const ColKey pkey{spec->table_hash, spec->row_count, spec->preds[p].col_idx, 0};
        e_pred[p] = Store().Find(pkey);
        f_pred[p] = ResolveFixedColView(pkey, e_pred[p], nullptr);
        if (!f_pred[p]) return 1;
        pred_cols[p] = f_pred[p].get();
    }
    for (uint32_t k = 0; k < spec->num_order_keys; ++k) {
        const ColKey okey{spec->table_hash, spec->row_count, spec->order_col_idx[k], 0};
        e_ord[k] = Store().Find(okey);
        if (spec->order_is_str[k]) {
            if (!e_ord[k]) return 1;
            if (is_native_str(e_ord[k])) any_native_str = true;
            else if (e_ord[k]->layout != COL_VARCHAR_DICT || !e_ord[k]->vdict) return 1;
        } else {
            f_ord[k] = ResolveFixedColView(okey, e_ord[k], nullptr);
            if (!f_ord[k]) return 1;
        }
    }
    if (emit_str_col_idx != kNoCol && str_emit != nullptr) {
        e_emit = Store().Find({spec->table_hash, spec->row_count, emit_str_col_idx, 0});
        if (!e_emit) return 1;
        if (is_native_str(e_emit)) any_native_str = true;
        else if (e_emit->layout != COL_VARCHAR_DICT || !e_emit->vdict) return 1;
    }

    if (any_native_str && spec->order_is_str[0] == 0) {
        return RunFilteredTopNFixedPrimaryFlex(
            spec, pred_cols, f_ord[0].get(), f_ord[1].get(), e_like.get(), e_ne.get(),
            e_ord[1].get(), e_emit.get(), out_row_ids, out_count, emit_str_col_idx, str_emit,
            str_ctx);
    }

    // ZoneMap block pruning on fixed predicates
    std::vector<uint32_t> h_active_blks;
    SelectActiveBlocks(spec->row_count, spec->num_preds, spec->preds, pred_cols, h_active_blks);
    if (h_active_blks.empty()) {
        *out_count = 0u;
        return 0;
    }

    // Decide whether to scan sparse d_ne_row_ids or ZoneMap-pruned active 64K blocks
    const bool use_sparse_ne = (e_ne != nullptr && e_ne->vdict->d_ne_row_ids != nullptr &&
                                static_cast<uint64_t>(e_ne->vdict->ne_rows) <=
                                    static_cast<uint64_t>(h_active_blks.size()) * 65536ULL);
    if (use_sparse_ne && e_ne->vdict->ne_rows == 0u) {
        *out_count = 0u;
        return 0;
    }

    const uint32_t like_u = (e_like != nullptr) ? e_like->vdict->num_unique : 0u;
    const uint32_t like_nw = (e_like != nullptr && spec->like_len > 0u)
                                 ? std::max<uint32_t>(1u, (like_u + 1u + 31u) / 32u)
                                 : 0u;
    const uint32_t ord0_str_u = (spec->order_is_str[0] != 0) ? e_ord[0]->vdict->num_unique : 0u;

    // For Case A (fixed primary ORDER BY key) with a large-dict LIKE filter, check if ZoneMap
    // ordering on ord0 allows progressive pass evaluation (skipping full-dict Horspool!).
    const uint32_t total_blks = static_cast<uint32_t>((spec->row_count + 65535ULL) / 65536ULL);
    bool use_progressive_like = false;
    std::vector<uint64_t> h_blk_min_u;
    if (spec->order_is_str[0] == 0 && !use_sparse_ne && e_like != nullptr &&
        spec->like_len > 0u && like_u >= 524288u && h_active_blks.size() >= 128u) {
        const GpuFixedCol &ord0_col = *f_ord[0];
        const int32_t desc0 = spec->order_desc[0];
        if (ord0_col.h_blk_min.size() >= total_blks && ord0_col.h_blk_max.size() >= total_blks) {
            struct BlkOrder {
                uint32_t blk;
                uint64_t min_u;
            };
            std::vector<BlkOrder> bo(h_active_blks.size());
            for (size_t i = 0; i < h_active_blks.size(); ++i) {
                const uint32_t b = h_active_blks[i];
                const int64_t bmin = ord0_col.h_blk_min[b];
                const int64_t bmax = ord0_col.h_blk_max[b];
                const uint64_t mu = (bmin > bmax)
                                        ? UINT64_MAX
                                        : EncodeSignedOrderU64Host(desc0 ? bmax : bmin, desc0);
                bo[i] = {b, mu};
            }
            std::sort(bo.begin(), bo.end(), [](const BlkOrder &a, const BlkOrder &b) {
                return (a.min_u != b.min_u) ? (a.min_u < b.min_u) : (a.blk < b.blk);
            });
            h_blk_min_u.resize(bo.size());
            for (size_t i = 0; i < bo.size(); ++i) {
                h_active_blks[i] = bo[i].blk;
                h_blk_min_u[i] = bo[i].min_u;
            }
            if (h_blk_min_u[bo.size() / 4u] < h_blk_min_u[(bo.size() * 3u) / 4u]) {
                use_progressive_like = true;
            }
        }
    }

    constexpr uint32_t kMaxWaveUniqCodes = 4u << 20;
    const uint32_t wave_uniq_cap =
        use_progressive_like ? std::min<uint32_t>(like_u, kMaxWaveUniqCodes) : 0u;

    // Precompute total scratch bytes ONCE (zero reallocations while scratch buffers are live!)
    size_t total_need = 8192u;
    if (like_nw > 0u) {
        total_need += Align256(size_t(like_nw) * sizeof(uint32_t)) + 512u;
        if (use_progressive_like) {
            total_need += Align256(size_t(like_nw) * sizeof(uint32_t));
            total_need += Align256(size_t(wave_uniq_cap) * sizeof(uint32_t));
            total_need += 512u;
        }
    }
    total_need += Align256(std::max<size_t>(1u, h_active_blks.size()) * sizeof(uint32_t));
    total_need += Align256(size_t(kMaxTopNCands) * sizeof(TopNCand));
    total_need += Align256(256u * sizeof(uint64_t)) + Align256(256u * sizeof(uint32_t));
    total_need += Align256(1024u * sizeof(uint32_t)) * 2u; // gather row_ids/codes
    if (spec->order_is_str[0] != 0) {
        total_need += Align256(size_t(ord0_str_u + 1u) * sizeof(uint32_t)); // d_active_cnt
        total_need += Align256(size_t(kMaxStrOrdSel) * sizeof(StrOrdSelEntry));
        total_need += Align256(size_t(kWinCodeTabSize) * sizeof(uint32_t)) * 2u;
        total_need += Align256(1024u * sizeof(uint32_t)) * 4u; // rank_need/taken + cand_codes/win_counts
    }

    const auto topn_lane = (total_need <= tqex_arena_pool::kFastSlotMaxResidentBytes)
                               ? tqex_arena_pool::ExecLane::FAST
                               : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(topn_lane, total_need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());

    // Prepare dictionary substring pattern/buffers (full-dict kernel deferred if progressive pass succeeds!)
    uint32_t *d_like_bits = nullptr;
    uint8_t *d_pat = nullptr;
    uint8_t *d_shift = nullptr;
    uint32_t *d_seen_bits = nullptr;
    uint32_t *d_wave_uniq_codes = nullptr;
    uint32_t *d_wave_uniq_cnt = nullptr;
    bool full_like_bits_ready = false;

    auto launch_full_dict_contains = [&]() -> int {
        if (like_nw == 0u || full_like_bits_ready) return 0;
        if (like_u == 0u) {
            if (hipMemsetAsync(d_like_bits, 0, size_t(like_nw) * sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }
        } else {
            const uint32_t num_tiles = (like_u + 1u + 255u) / 256u;
            const uint32_t grid = std::min<uint32_t>(num_tiles, 4096u);
            ResFilteredDictContainsBitsFastKernel<<<grid, 256, 0, stream>>>(
                e_like->vdict->d_dict_bytes, e_like->vdict->d_dict_off, e_like->vdict->d_dict_len,
                like_u, d_like_bits, like_nw, d_pat, d_shift, static_cast<int>(spec->like_len));
            if (hipGetLastError() != hipSuccess) return -1;
        }
        full_like_bits_ready = true;
        return 0;
    };

    if (like_nw > 0u) {
        d_like_bits = ba.Alloc<uint32_t>(like_nw);
        d_pat = ba.Alloc<uint8_t>(64);
        d_shift = ba.Alloc<uint8_t>(256);
        if (!d_like_bits || !d_pat || !d_shift) return 1;
        uint8_t h_pat[64];
        uint8_t h_shift[256];
        PrepareHorspool256(spec->like_lit, spec->like_len, h_pat, h_shift);
        if (hipMemcpyAsync(d_pat, h_pat, 64, hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_shift, h_shift, 256, hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        if (use_progressive_like) {
            d_seen_bits = ba.Alloc<uint32_t>(like_nw);
            d_wave_uniq_codes = ba.Alloc<uint32_t>(wave_uniq_cap);
            d_wave_uniq_cnt = ba.Alloc<uint32_t>(1);
            if (!d_seen_bits || !d_wave_uniq_codes || !d_wave_uniq_cnt) return 1;
        } else {
            if (launch_full_dict_contains() != 0) return -1;
        }
    }

    // Domain descriptor
    const uint32_t na_blks = static_cast<uint32_t>(h_active_blks.size());
    uint32_t *d_active_blks = ba.Alloc<uint32_t>(std::max<uint32_t>(na_blks, 1u));
    if (!d_active_blks) return 1;
    DevDomainDesc dom{};
    if (use_sparse_ne) {
        dom = MakeSparseDomain(e_ne->vdict->d_ne_row_ids, e_ne->vdict->ne_rows, spec->row_count);
    } else {
        if (hipMemcpyAsync(d_active_blks, h_active_blks.data(), size_t(na_blks) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        dom = MakeActiveBlocksDomain(d_active_blks, na_blks, spec->row_count);
    }
    const uint32_t dom_grid = DomainGridBlocks(dom);
    if (dom_grid == 0u) {
        *out_count = 0u;
        return 0;
    }

    // Filter descriptor
    DevTopNFilter filt{};
    filt.num_preds = spec->num_preds;
    for (uint32_t p = 0; p < spec->num_preds; ++p) {
        filt.preds[p].d_data = pred_cols[p]->d_data;
        filt.preds[p].d_valid = pred_cols[p]->d_valid;
        filt.preds[p].width = pred_cols[p]->width;
        filt.preds[p].op = spec->preds[p].op;
        filt.preds[p].in_count = spec->preds[p].in_count;
        for (int k = 0; k < 8; ++k) filt.preds[p].vals[k] = spec->preds[p].vals[k];
    }
    if (e_like != nullptr) {
        filt.like_codes = e_like->vdict->d_row_codes;
        filt.like_bits = d_like_bits;
        filt.like_nw = like_nw;
        filt.like_negate = spec->like_negate;
        filt.like_empty_pat = (spec->like_len == 0u) ? 1 : 0;
    }
    if (e_ne != nullptr && !use_sparse_ne) {
        filt.ne_codes = e_ne->vdict->d_row_codes;
    }

    // Secondary sort key descriptor (if 2 ORDER BY keys)
    DevOrderKey1Desc k1d{};
    if (spec->num_order_keys == 2u) {
        k1d.has_key1 = 1;
        k1d.is_str1 = spec->order_is_str[1];
        if (k1d.is_str1) {
            k1d.str1_codes = e_ord[1]->vdict->d_row_codes;
        } else {
            k1d.fix1.d_data = f_ord[1]->d_data;
            k1d.fix1.d_valid = f_ord[1]->d_valid;
            k1d.fix1.width = f_ord[1]->width;
        }
    }

    // Helper: emit winning strings from emit_str_col_idx given winning row_ids
    auto emit_strings_by_rowids = [&](const std::vector<uint32_t> &win_rids) -> int {
        if (emit_str_col_idx == kNoCol || !str_emit || win_rids.empty()) return 0;
        const uint32_t n = static_cast<uint32_t>(win_rids.size());
        uint32_t *d_rids = ba.Alloc<uint32_t>(n);
        uint32_t *d_codes = ba.Alloc<uint32_t>(n);
        if (!d_rids || !d_codes) return 1;
        if (hipMemcpyAsync(d_rids, win_rids.data(), size_t(n) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        GatherRowCodesKernel<<<(n + 255u) / 256u, 256, 0, stream>>>(
            e_emit->vdict->d_row_codes, d_rids, n, d_codes);
        std::vector<uint32_t> h_codes(n);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_codes.data(), d_codes, size_t(n) * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        std::vector<std::vector<uint8_t>> strs;
        std::vector<uint8_t> nulls;
        if (!FetchDictStringsByCodes(*e_emit->vdict, h_codes, stream, strs, nulls)) return -1;
        for (uint32_t i = 0; i < n; ++i) {
            const uint8_t *ptr = (!nulls[i] && !strs[i].empty()) ? strs[i].data() : nullptr;
            const uint32_t len = nulls[i] ? 0u : static_cast<uint32_t>(strs[i].size());
            if (str_emit(str_ctx, win_rids[i], ptr, len, nulls[i] ? 1 : 0) != 0) return -1;
        }
        return 0;
    };

    // ------------------------------------------------------------------------
    // Case A: Primary ORDER BY key is FIXED
    // ------------------------------------------------------------------------
    if (spec->order_is_str[0] == 0) {
        const GpuFixedCol &ord0_col = *f_ord[0];
        DevFixedColView ord0{};
        ord0.d_data = ord0_col.d_data;
        ord0.d_valid = ord0_col.d_valid;
        ord0.width = ord0_col.width;
        const int32_t desc0 = spec->order_desc[0];

        TopNMinMaxOut *d_mm = ba.Alloc<TopNMinMaxOut>(1);
        uint64_t *d_hist256 = ba.Alloc<uint64_t>(256);
        TopNCand *d_cands = ba.Alloc<TopNCand>(kMaxTopNCands);
        uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1);
        uint32_t *d_eq_taken = ba.Alloc<uint32_t>(1);
        uint32_t *d_null_taken = ba.Alloc<uint32_t>(1);
        if (!d_mm || !d_hist256 || !d_cands || !d_cand_cnt || !d_eq_taken || !d_null_taken) return 1;

        std::vector<TopNCand> cands;
        bool cands_ready = false;

        // Fast ZoneMap-guided progressive pass path for large-dict LIKE + fixed ORDER BY:
        // Evaluates Horspool ONLY on unique strings appearing in blocks overlapping the top-window!
        if (use_progressive_like) {
            if (hipMemsetAsync(d_like_bits, 0, size_t(like_nw) * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_seen_bits, 0, size_t(like_nw) * sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }
            auto run_wave = [&](uint32_t blk_start, uint32_t blk_count,
                                bool has_cut, uint64_t cut_u,
                                std::vector<TopNCand> &accum) -> int {
                if (blk_count == 0u) return 0;
                const uint32_t sub_shift = (blk_count <= 1024u) ? 2u : 0u;
                const uint32_t sub_rows = (sub_shift == 2u) ? 16384u : 65536u;
                const uint32_t wgrid = blk_count << sub_shift;
                if (hipMemsetAsync(d_wave_uniq_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                ResTopNMarkWaveCodesKernel<<<wgrid, 256, 0, stream>>>(
                    d_active_blks + blk_start, sub_shift, sub_rows, spec->row_count,
                    filt, ord0, desc0, has_cut ? 1 : 0, cut_u,
                    e_like->vdict->d_row_codes, like_u,
                    d_seen_bits, d_wave_uniq_codes, wave_uniq_cap, d_wave_uniq_cnt);
                uint32_t *h_uc = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_uc, d_wave_uniq_cnt, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                const uint32_t ucnt = *h_uc;
                if (ucnt > wave_uniq_cap) return 1;
                if (ucnt > 0u) {
                    const uint32_t sgrid = std::min<uint32_t>((ucnt + 255u) / 256u, 4096u);
                    ResFilteredDictContainsSparseListKernel<<<sgrid, 256, 0, stream>>>(
                        e_like->vdict->d_dict_bytes, e_like->vdict->d_dict_off,
                        e_like->vdict->d_dict_len, d_wave_uniq_codes, ucnt,
                        d_like_bits, d_pat, d_shift, static_cast<int>(spec->like_len));
                    if (hipGetLastError() != hipSuccess) return -1;
                }
                ResTopNWaveCollectFixedKernel<<<wgrid, 256, 0, stream>>>(
                    d_active_blks + blk_start, sub_shift, sub_rows, spec->row_count,
                    filt, ord0, desc0, k1d, has_cut ? 1 : 0, cut_u, d_cands, d_cand_cnt);
                uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_cc, d_cand_cnt, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                const uint32_t cc = *h_cc;
                if (cc > kMaxTopNCands || accum.size() + cc > kMaxTopNCands) return 1;
                if (cc > 0u) {
                    const size_t prev_sz = accum.size();
                    accum.resize(prev_sz + cc);
                    if (hipMemcpyAsync(accum.data() + prev_sz, d_cands,
                                       size_t(cc) * sizeof(TopNCand),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }
                }
                return 0;
            };
            auto count_valid = [](const std::vector<TopNCand> &v) -> uint32_t {
                uint32_t n = 0u;
                for (const auto &c : v) n += (c.v0 != 0u) ? 1u : 0u;
                return n;
            };

            std::vector<TopNCand> prog_cands;
            const uint32_t w0 = std::min<uint32_t>(32u, na_blks);
            int wrc = run_wave(0u, w0, false, UINT64_MAX, prog_cands);
            if (wrc < 0) return -1;
            uint32_t scanned = w0;
            if (wrc == 0 && count_valid(prog_cands) < spec->window && scanned < na_blks) {
                const uint32_t w1 = std::min<uint32_t>(64u, na_blks - scanned);
                wrc = run_wave(scanned, w1, false, UINT64_MAX, prog_cands);
                if (wrc < 0) return -1;
                scanned += w1;
            }
            if (wrc == 0 && count_valid(prog_cands) >= spec->window) {
                std::vector<uint64_t> valid_u0;
                valid_u0.reserve(prog_cands.size());
                for (const auto &c : prog_cands) {
                    if (c.v0 != 0u) valid_u0.push_back(c.u0);
                }
                std::nth_element(valid_u0.begin(), valid_u0.begin() + (spec->window - 1u),
                                 valid_u0.end());
                const uint64_t tau = valid_u0[spec->window - 1u];

                size_t keep = 0u;
                for (size_t i = 0; i < prog_cands.size(); ++i) {
                    if (prog_cands[i].v0 != 0u && prog_cands[i].u0 <= tau) {
                        prog_cands[keep++] = prog_cands[i];
                    }
                }
                prog_cands.resize(keep);

                uint32_t stop_idx = scanned;
                while (stop_idx < na_blks && h_blk_min_u[stop_idx] <= tau) {
                    ++stop_idx;
                }
                if (stop_idx <= scanned) {
                    cands.swap(prog_cands);
                    cands_ready = true;
                } else if (stop_idx <= (na_blks * 3u) / 4u) {
                    wrc = run_wave(scanned, stop_idx - scanned, true, tau, prog_cands);
                    if (wrc < 0) return -1;
                    if (wrc == 0) {
                        cands.swap(prog_cands);
                        cands_ready = true;
                    }
                }
            }
        }

        // Standard high-occupancy path (also clean fallback if progressive pass bailed out)
        if (!cands_ready) {
            if (launch_full_dict_contains() != 0) return -1;

            int32_t has_init_hist = 0;
            uint64_t g_lo = 0ULL, g_hi = 0ULL, g_base_hi = 0ULL;
            uint32_t g_shift = 0u;
            if (ord0_col.min_val <= ord0_col.max_val) {
                g_lo = EncodeSignedOrderU64Host(desc0 ? ord0_col.max_val : ord0_col.min_val, desc0);
                g_hi = EncodeSignedOrderU64Host(desc0 ? ord0_col.min_val : ord0_col.max_val, desc0);
                if (g_lo < g_hi) {
                    has_init_hist = 1;
                    const uint64_t diff = g_lo ^ g_hi;
                    const int msb = 63 - __builtin_clzll(diff);
                    g_shift = (msb >= 7) ? static_cast<uint32_t>(msb - 7) : 0u;
                    g_base_hi = g_lo >> g_shift;
                }
            }

            TopNMinMaxOut init_mm{0ULL, 0ULL, UINT64_MAX, 0ULL};
            if (hipMemcpyAsync(d_mm, &init_mm, sizeof(TopNMinMaxOut), hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                (has_init_hist &&
                 hipMemsetAsync(d_hist256, 0, 256u * sizeof(uint64_t), stream) != hipSuccess)) {
                return -1;
            }
            ResTopNFirstPassFixedKernel<<<dom_grid, 256, 0, stream>>>(
                dom, filt, ord0, desc0, k1d,
                has_init_hist, g_lo, g_hi, g_shift, g_base_hi,
                d_mm, d_hist256, d_cands, d_cand_cnt);

            TopNMinMaxOut *h_mm = reinterpret_cast<TopNMinMaxOut *>(sc.h_meta());
            uint32_t *h_fp_cnt = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
            uint64_t *h_fp_hist = reinterpret_cast<uint64_t *>(sc.h_meta() + 128u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_mm, d_mm, sizeof(TopNMinMaxOut), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_fp_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                (has_init_hist &&
                 hipMemcpyAsync(h_fp_hist, d_hist256, 256u * sizeof(uint64_t),
                                hipMemcpyDeviceToHost, stream) != hipSuccess) ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            const uint64_t total_valid = h_mm->total_valid;
            const uint64_t total_null = h_mm->total_null;
            if (total_valid == 0ULL && total_null == 0ULL) {
                *out_count = 0u;
                return 0;
            }

            // Fast 1-pass exit: Pass 1 ALREADY collected every surviving row!
            if (total_valid + total_null <= kMaxTopNCands &&
                static_cast<uint64_t>(*h_fp_cnt) == total_valid + total_null) {
                const uint32_t cand_cnt = *h_fp_cnt;
                cands.resize(cand_cnt);
                if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(TopNCand),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                cands_ready = true;
            } else {
                uint64_t cutoff_u = h_mm->max_u;
                uint32_t eq_cap = 0xFFFFFFFFu;
                uint32_t null_cap = 0u;

                if (total_valid + total_null <= kMaxTopNCands) {
                    cutoff_u = (total_valid > 0ULL) ? h_mm->max_u : 0ULL;
                    eq_cap = 0xFFFFFFFFu;
                    null_cap = static_cast<uint32_t>(total_null);
                } else if (total_valid < spec->window) {
                    cutoff_u = (total_valid > 0ULL) ? h_mm->max_u : 0ULL;
                    eq_cap = 0xFFFFFFFFu;
                    if (spec->num_order_keys == 1u) {
                        null_cap = static_cast<uint32_t>(spec->window - total_valid);
                    } else {
                        if (total_valid + total_null > kMaxTopNCands) return 1;
                        null_cap = static_cast<uint32_t>(total_null);
                    }
                } else {
                    null_cap = 0u;
                    uint64_t lo = h_mm->min_u;
                    uint64_t hi = h_mm->max_u;
                    uint64_t before = 0ULL;
                    bool early_stopped = false;

                    // Consume Pass 1's fused 256-bin histogram first (eliminates Pass 2 histogram scan)
                    if (has_init_hist && lo < hi) {
                        uint64_t cum = 0ULL;
                        uint32_t chosen_bin = 255u;
                        for (uint32_t b = 0u; b < 256u; ++b) {
                            cum += h_fp_hist[b];
                            if (cum >= spec->window) {
                                chosen_bin = b;
                                break;
                            }
                            before = cum;
                        }
                        const uint64_t prefix = (g_base_hi + static_cast<uint64_t>(chosen_bin)) << g_shift;
                        const uint64_t mask_lo = (g_shift == 0u) ? 0ULL : ((1ULL << g_shift) - 1ULL);
                        const uint64_t bin_end = prefix | mask_lo;
                        const uint64_t new_lo = (prefix > lo) ? prefix : lo;
                        const uint64_t new_hi = (bin_end < hi) ? bin_end : hi;

                        if (cum <= kMaxTopNCands) {
                            cutoff_u = new_hi;
                            eq_cap = 0xFFFFFFFFu;
                            early_stopped = true;
                        } else {
                            lo = new_lo;
                            hi = new_hi;
                        }
                    }

                    while (!early_stopped && lo < hi) {
                        const uint64_t diff = lo ^ hi;
                        const int msb = 63 - __builtin_clzll(diff);
                        const uint32_t shift = (msb >= 7) ? static_cast<uint32_t>(msb - 7) : 0u;
                        const uint64_t base_hi = lo >> shift;

                        if (hipMemsetAsync(d_hist256, 0, 256u * sizeof(uint64_t), stream) != hipSuccess) return -1;
                        ResTopNHistFixedKernel<<<dom_grid, 256, 0, stream>>>(
                            dom, filt, ord0, desc0, lo, hi, shift, base_hi, d_hist256);
                        uint64_t *h_hist = reinterpret_cast<uint64_t *>(sc.h_meta());
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_hist, d_hist256, 256u * sizeof(uint64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }

                        uint64_t cum = before;
                        uint32_t chosen_bin = 255u;
                        for (uint32_t b = 0u; b < 256u; ++b) {
                            cum += h_hist[b];
                            if (cum >= spec->window) {
                                chosen_bin = b;
                                break;
                            }
                            before = cum;
                        }
                        const uint64_t prefix = (base_hi + static_cast<uint64_t>(chosen_bin)) << shift;
                        const uint64_t mask_lo = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                        const uint64_t bin_end = prefix | mask_lo;
                        const uint64_t new_lo = (prefix > lo) ? prefix : lo;
                        const uint64_t new_hi = (bin_end < hi) ? bin_end : hi;

                        if (cum <= kMaxTopNCands) {
                            cutoff_u = new_hi;
                            eq_cap = 0xFFFFFFFFu;
                            early_stopped = true;
                            break;
                        }
                        lo = new_lo;
                        hi = new_hi;
                    }
                    if (!early_stopped) {
                        cutoff_u = lo;
                        if (spec->num_order_keys == 1u) {
                            eq_cap = static_cast<uint32_t>(spec->window - before);
                        } else {
                            eq_cap = 0xFFFFFFFFu;
                        }
                    }
                }

                // ZoneMap-prune Pass 2 collect domain against cutoff_u when NULLs aren't needed!
                DevDomainDesc p2_dom = dom;
                DevTopNFilter p2_filt = filt;
                if (null_cap == 0u && ord0_col.h_blk_min.size() >= total_blks &&
                    ord0_col.h_blk_max.size() >= total_blks) {
                    std::vector<uint32_t> pruned_blks;
                    pruned_blks.reserve(h_active_blks.size());
                    for (uint32_t b : h_active_blks) {
                        const int64_t bmin = ord0_col.h_blk_min[b];
                        const int64_t bmax = ord0_col.h_blk_max[b];
                        if (bmin > bmax) continue;
                        const uint64_t mu = EncodeSignedOrderU64Host(desc0 ? bmax : bmin, desc0);
                        if (mu <= cutoff_u) pruned_blks.push_back(b);
                    }
                    if (pruned_blks.empty()) {
                        *out_count = 0u;
                        return 0;
                    }
                    const bool switch_to_pruned =
                        (!use_sparse_ne && pruned_blks.size() < h_active_blks.size()) ||
                        (use_sparse_ne &&
                         static_cast<uint64_t>(pruned_blks.size()) * 65536ULL <
                             static_cast<uint64_t>(e_ne->vdict->ne_rows));
                    if (switch_to_pruned) {
                        const uint32_t np = static_cast<uint32_t>(pruned_blks.size());
                        if (hipMemcpyAsync(d_active_blks, pruned_blks.data(),
                                           size_t(np) * sizeof(uint32_t),
                                           hipMemcpyHostToDevice, stream) != hipSuccess) {
                            return -1;
                        }
                        p2_dom = MakeActiveBlocksDomain(d_active_blks, np, spec->row_count);
                        if (use_sparse_ne && e_ne != nullptr) {
                            p2_filt.ne_codes = e_ne->vdict->d_row_codes;
                        }
                    }
                }

                const uint32_t p2_grid = DomainGridBlocks(p2_dom);
                if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_eq_taken, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_null_taken, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                ResTopNCollectFixedKernel<<<p2_grid, 256, 0, stream>>>(
                    p2_dom, p2_filt, ord0, desc0, k1d, cutoff_u, eq_cap, null_cap,
                    d_cands, d_cand_cnt, d_eq_taken, d_null_taken);
                uint32_t *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_cnt, d_cand_cnt, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                const uint32_t cand_cnt = *h_cnt;
                if (cand_cnt > kMaxTopNCands) return 1;
                if (cand_cnt == 0u) {
                    *out_count = 0u;
                    return 0;
                }
                cands.resize(cand_cnt);
                if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(TopNCand),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
            }
        }

        const uint32_t cand_cnt = static_cast<uint32_t>(cands.size());
        if (cand_cnt == 0u) {
            *out_count = 0u;
            return 0;
        }
        const uint32_t take = std::min<uint32_t>(spec->window, cand_cnt);

        if (spec->num_order_keys == 1u) {
            auto cmp1 = [](const TopNCand &a, const TopNCand &b) {
                if (a.v0 != b.v0) return a.v0 > b.v0; // NULLS LAST
                if (a.v0 && a.u0 != b.u0) return a.u0 < b.u0;
                return a.row_id < b.row_id;
            };
            std::partial_sort(cands.begin(), cands.begin() + take, cands.end(), cmp1);
            std::vector<uint32_t> win_rids(take);
            for (uint32_t i = 0; i < take; ++i) {
                win_rids[i] = cands[i].row_id;
                if (out_row_ids) out_row_ids[i] = cands[i].row_id;
            }
            *out_count = take;
            return emit_strings_by_rowids(win_rids);
        }

        // 2-key ordering:
        if (spec->order_is_str[1] == 0) {
            const int32_t desc1 = spec->order_desc[1];
            auto cmp2f = [desc1](const TopNCand &a, const TopNCand &b) {
                if (a.v0 != b.v0) return a.v0 > b.v0;
                if (a.v0 && a.u0 != b.u0) return a.u0 < b.u0;
                if (a.v1 != b.v1) return a.v1 > b.v1;
                if (a.v1 && a.k1 != b.k1) return desc1 ? (a.k1 > b.k1) : (a.k1 < b.k1);
                return a.row_id < b.row_id;
            };
            std::partial_sort(cands.begin(), cands.begin() + take, cands.end(), cmp2f);
            std::vector<uint32_t> win_rids(take);
            for (uint32_t i = 0; i < take; ++i) {
                win_rids[i] = cands[i].row_id;
                if (out_row_ids) out_row_ids[i] = cands[i].row_id;
            }
            *out_count = take;
            return emit_strings_by_rowids(win_rids);
        }

        // 2-key ordering where key1 is VARCHAR dict (e.g., ORDER BY fixed_key, str_key)
        auto cmp_k0 = [](const TopNCand &a, const TopNCand &b) {
            if (a.v0 != b.v0) return a.v0 > b.v0;
            if (a.v0 && a.u0 != b.u0) return a.u0 < b.u0;
            return a.row_id < b.row_id;
        };
        std::sort(cands.begin(), cands.end(), cmp_k0);
        // Only fetch key1 strings for candidates tied with or ahead of cands[take - 1]!
        const uint8_t b_v0 = cands[take - 1u].v0;
        const uint64_t b_u0 = cands[take - 1u].u0;
        uint32_t fetch_n = take;
        while (fetch_n < cand_cnt && cands[fetch_n].v0 == b_v0 &&
               (!b_v0 || cands[fetch_n].u0 == b_u0)) {
            ++fetch_n;
        }
        std::vector<uint32_t> k1_codes(fetch_n);
        for (uint32_t i = 0; i < fetch_n; ++i) k1_codes[i] = cands[i].str_code1;

        std::vector<std::vector<uint8_t>> k1_strs;
        std::vector<uint8_t> k1_nulls;
        if (!FetchDictStringsByCodes(*e_ord[1]->vdict, k1_codes, stream, k1_strs, k1_nulls)) return -1;

        std::vector<uint32_t> idx_arr(fetch_n);
        for (uint32_t i = 0; i < fetch_n; ++i) idx_arr[i] = i;
        const int32_t desc1 = spec->order_desc[1];
        std::partial_sort(idx_arr.begin(), idx_arr.begin() + take, idx_arr.end(),
                          [&](uint32_t ia, uint32_t ib) {
                              const TopNCand &a = cands[ia];
                              const TopNCand &b = cands[ib];
                              if (a.v0 != b.v0) return a.v0 > b.v0;
                              if (a.v0 && a.u0 != b.u0) return a.u0 < b.u0;
                              if (k1_nulls[ia] != k1_nulls[ib]) return k1_nulls[ia] < k1_nulls[ib];
                              if (!k1_nulls[ia] && k1_strs[ia] != k1_strs[ib]) {
                                  return desc1 ? (k1_strs[ia] > k1_strs[ib])
                                               : (k1_strs[ia] < k1_strs[ib]);
                              }
                              return a.row_id < b.row_id;
                          });

        std::vector<uint32_t> win_rids(take);
        for (uint32_t i = 0; i < take; ++i) {
            win_rids[i] = cands[idx_arr[i]].row_id;
            if (out_row_ids) out_row_ids[i] = win_rids[i];
        }
        *out_count = take;
        if (emit_str_col_idx != kNoCol && str_emit != nullptr) {
            if (emit_str_col_idx == spec->order_col_idx[1]) {
                // Already fetched! Zero extra GPU work!
                for (uint32_t i = 0; i < take; ++i) {
                    const uint32_t ii = idx_arr[i];
                    const uint8_t *ptr = (!k1_nulls[ii] && !k1_strs[ii].empty()) ? k1_strs[ii].data() : nullptr;
                    const uint32_t len = k1_nulls[ii] ? 0u : static_cast<uint32_t>(k1_strs[ii].size());
                    if (str_emit(str_ctx, win_rids[i], ptr, len, k1_nulls[ii] ? 1 : 0) != 0) return -1;
                }
                return 0;
            }
            return emit_strings_by_rowids(win_rids);
        }
        return 0;
    }

    // ------------------------------------------------------------------------
    // Case B: Primary ORDER BY key is VARCHAR dict
    // ------------------------------------------------------------------------
    const GpuVarcharDictCol &ord0_str = *e_ord[0]->vdict;
    const uint32_t U = ord0_str.num_unique;
    const int32_t desc0 = spec->order_desc[0];

    uint32_t *d_active_cnt = ba.Alloc<uint32_t>(U + 1u);
    uint32_t *d_null_cnt = ba.Alloc<uint32_t>(1);
    uint64_t *d_hist_rows = ba.Alloc<uint64_t>(256);
    uint32_t *d_hist_codes = ba.Alloc<uint32_t>(256);
    StrOrdSelEntry *d_sel = ba.Alloc<StrOrdSelEntry>(kMaxStrOrdSel);
    uint32_t *d_sel_cnt = ba.Alloc<uint32_t>(1);
    uint32_t *d_wtab_code = ba.Alloc<uint32_t>(kWinCodeTabSize);
    uint32_t *d_wtab_rank = ba.Alloc<uint32_t>(kWinCodeTabSize);
    uint32_t *d_cand_codes = ba.Alloc<uint32_t>(1024);
    uint32_t *d_win_counts = ba.Alloc<uint32_t>(1024);
    if (!d_active_cnt || !d_null_cnt || !d_hist_rows || !d_hist_codes ||
        !d_sel || !d_sel_cnt || !d_wtab_code || !d_wtab_rank ||
        !d_cand_codes || !d_win_counts) {
        return 1;
    }

    const uint32_t u_grid = (U > 0u) ? std::min<uint32_t>((U + 255u) / 256u, 512u) : 1u;

    // General 2-scan Byte0-Hist -> CollectByByte0 (or narrowed PfxHist on skewed byte0) selector.
    auto select_str_codes = [&](bool has_active_cnt, uint64_t target_ne,
                                std::vector<StrOrdSelEntry> &out_sel,
                                bool &covered_all_u) -> int {
        out_sel.clear();
        covered_all_u = false;
        if (target_ne == 0ULL || U == 0u) return 0;

        if ((has_active_cnt &&
             hipMemsetAsync(d_hist_rows, 0, 256u * sizeof(uint64_t), stream) != hipSuccess) ||
            hipMemsetAsync(d_hist_codes, 0, 256u * sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        if (has_active_cnt) {
            ResStrOrdByte0HistKernel<true><<<u_grid, 256, 0, stream>>>(
                ord0_str.d_dict_bytes, ord0_str.d_dict_off, d_active_cnt, U, desc0,
                d_hist_rows, d_hist_codes);
        } else {
            ResStrOrdByte0HistKernel<false><<<u_grid, 256, 0, stream>>>(
                ord0_str.d_dict_bytes, ord0_str.d_dict_off, nullptr, U, desc0,
                nullptr, d_hist_codes);
        }

        uint64_t *h_hr = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint32_t *h_hc = reinterpret_cast<uint32_t *>(sc.h_meta() + 4096u);
        if (hipGetLastError() != hipSuccess ||
            (has_active_cnt &&
             hipMemcpyAsync(h_hr, d_hist_rows, 256u * sizeof(uint64_t),
                            hipMemcpyDeviceToHost, stream) != hipSuccess) ||
            hipMemcpyAsync(h_hc, d_hist_codes, 256u * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        uint64_t before_r = 0ULL, before_c = 0ULL;
        uint64_t cum_r = 0ULL, cum_c = 0ULL;
        uint32_t chosen_bin = 255u;
        bool reached = false;
        for (uint32_t b = 0u; b < 256u; ++b) {
            cum_r += has_active_cnt ? h_hr[b] : static_cast<uint64_t>(h_hc[b]);
            cum_c += static_cast<uint64_t>(h_hc[b]);
            if (cum_r >= target_ne) {
                chosen_bin = b;
                reached = true;
                break;
            }
            before_r = cum_r;
            before_c = cum_c;
        }
        if (cum_c == 0ULL) return 0;
        if (!reached && cum_c >= U) covered_all_u = true;

        if (cum_c <= kMaxStrOrdSel) {
            if (hipMemsetAsync(d_sel_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            if (has_active_cnt) {
                ResStrOrdCollectByByte0Kernel<true><<<u_grid, 256, 0, stream>>>(
                    ord0_str.d_dict_bytes, ord0_str.d_dict_off, ord0_str.d_dict_len,
                    d_active_cnt, U, desc0, chosen_bin, d_sel, d_sel_cnt);
            } else {
                ResStrOrdCollectByByte0Kernel<false><<<u_grid, 256, 0, stream>>>(
                    ord0_str.d_dict_bytes, ord0_str.d_dict_off, ord0_str.d_dict_len,
                    nullptr, U, desc0, chosen_bin, d_sel, d_sel_cnt);
            }
        } else {
            // Skewed first byte (> 16384 codes in chosen_bin): narrow inside chosen_bin via 256-bin radix!
            uint64_t lo = static_cast<uint64_t>(chosen_bin) << 56;
            uint64_t hi = lo | 0x00FFFFFFFFFFFFFFULL;
            uint64_t cur_br = before_r;
            uint64_t cur_bc = before_c;
            uint64_t collect_hi = hi;

            while (lo < hi) {
                const uint64_t diff = lo ^ hi;
                const int msb = 63 - __builtin_clzll(diff);
                const uint32_t shift = (msb >= 7) ? static_cast<uint32_t>(msb - 7) : 0u;
                const uint64_t base_hi = lo >> shift;

                if ((has_active_cnt &&
                     hipMemsetAsync(d_hist_rows, 0, 256u * sizeof(uint64_t), stream) != hipSuccess) ||
                    hipMemsetAsync(d_hist_codes, 0, 256u * sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                if (has_active_cnt) {
                    ResStrOrdHistPfxKernel<true><<<u_grid, 256, 0, stream>>>(
                        ord0_str.d_dict_bytes, ord0_str.d_dict_off, ord0_str.d_dict_len,
                        d_active_cnt, U, desc0, chosen_bin, lo, hi, shift, base_hi,
                        d_hist_rows, d_hist_codes);
                } else {
                    ResStrOrdHistPfxKernel<false><<<u_grid, 256, 0, stream>>>(
                        ord0_str.d_dict_bytes, ord0_str.d_dict_off, ord0_str.d_dict_len,
                        nullptr, U, desc0, chosen_bin, lo, hi, shift, base_hi,
                        nullptr, d_hist_codes);
                }
                if (hipGetLastError() != hipSuccess ||
                    (has_active_cnt &&
                     hipMemcpyAsync(h_hr, d_hist_rows, 256u * sizeof(uint64_t),
                                    hipMemcpyDeviceToHost, stream) != hipSuccess) ||
                    hipMemcpyAsync(h_hc, d_hist_codes, 256u * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }

                uint64_t cr = cur_br;
                uint64_t cc = cur_bc;
                uint32_t cbin = 255u;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    cr += has_active_cnt ? h_hr[b] : static_cast<uint64_t>(h_hc[b]);
                    cc += static_cast<uint64_t>(h_hc[b]);
                    if (cr >= target_ne) {
                        cbin = b;
                        break;
                    }
                    cur_br = cr;
                    cur_bc = cc;
                }
                const uint64_t prefix = (base_hi + static_cast<uint64_t>(cbin)) << shift;
                const uint64_t mask_lo = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                const uint64_t bin_end = prefix | mask_lo;
                const uint64_t new_lo = (prefix > lo) ? prefix : lo;
                const uint64_t new_hi = (bin_end < hi) ? bin_end : hi;

                if (cc <= kMaxStrOrdSel) {
                    collect_hi = new_hi;
                    break;
                }
                lo = new_lo;
                hi = new_hi;
                collect_hi = hi;
            }

            if (hipMemsetAsync(d_sel_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            if (has_active_cnt) {
                ResStrOrdCollectRangePfxKernel<true><<<u_grid, 256, 0, stream>>>(
                    ord0_str.d_dict_bytes, ord0_str.d_dict_off, ord0_str.d_dict_len,
                    d_active_cnt, U, desc0, chosen_bin, collect_hi, d_sel, d_sel_cnt);
            } else {
                ResStrOrdCollectRangePfxKernel<false><<<u_grid, 256, 0, stream>>>(
                    ord0_str.d_dict_bytes, ord0_str.d_dict_off, ord0_str.d_dict_len,
                    nullptr, U, desc0, chosen_bin, collect_hi, d_sel, d_sel_cnt);
            }
        }

        uint32_t *h_sc = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_sc, d_sel_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        const uint32_t scnt = *h_sc;
        if (scnt > kMaxStrOrdSel) return 1;
        if (scnt > 0u) {
            out_sel.resize(scnt);
            if (hipMemcpyAsync(out_sel.data(), d_sel, size_t(scnt) * sizeof(StrOrdSelEntry),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
        }
        return 0;
    };

    // Ultra-fast unfiltered path (general unfiltered ORDER BY str_col LIMIT K):
    // Skips 24 MB d_active_cnt memset AND 12.8M random global atomicAdds completely!
    // Selects top candidate codes via Byte0-Hist (2 light scans), fetches ONLY ~10-64 winning strings,
    // then counts exact occurrences of ONLY those winning codes via register-Bloom streaming scan!
    const bool fast_unfiltered_str_ord =
        (spec->num_preds == 0u && e_like == nullptr &&
         (spec->nonempty_str_col_idx == kNoCol ||
          spec->nonempty_str_col_idx == spec->order_col_idx[0]));

    uint32_t empty_cnt = 0u;
    uint32_t null_cnt = 0u;
    std::vector<StrOrdSelEntry> sel_ne;
    std::vector<std::vector<uint8_t>> ne_strs;
    std::vector<uint8_t> ne_nulls;
    std::vector<size_t> ne_order;
    bool str_selection_done = false;

    if (fast_unfiltered_str_ord) {
        if (spec->nonempty_str_col_idx == kNoCol) {
            empty_cnt = static_cast<uint32_t>(std::min<uint64_t>(ord0_str.empty_rows, UINT32_MAX));
            null_cnt = static_cast<uint32_t>(std::min<uint64_t>(ord0_str.null_rows, UINT32_MAX));
        }
        const uint64_t need_ne = (!desc0 && empty_cnt >= spec->window)
                                     ? 0ULL
                                     : (!desc0 ? (spec->window - empty_cnt) : spec->window);
        if (need_ne == 0ULL || U == 0u) {
            str_selection_done = true;
        } else {
            const uint64_t target_ne = std::max<uint64_t>(need_ne, 64ULL);
            bool covered_all_u = false;
            const int src = select_str_codes(false, target_ne, sel_ne, covered_all_u);
            if (src < 0) return -1;
            if (src == 0) {
                std::sort(sel_ne.begin(), sel_ne.end(),
                          [](const StrOrdSelEntry &a, const StrOrdSelEntry &b) {
                              return (a.pfx != b.pfx) ? (a.pfx < b.pfx) : (a.code < b.code);
                          });
                size_t keep_n = std::min<size_t>(sel_ne.size(), static_cast<size_t>(target_ne));
                while (keep_n > 0u && keep_n < sel_ne.size() &&
                       sel_ne[keep_n].pfx == sel_ne[keep_n - 1u].pfx) {
                    ++keep_n;
                }
                if (keep_n < sel_ne.size()) covered_all_u = false;
                sel_ne.resize(keep_n);

                std::vector<uint32_t> fetch_codes(sel_ne.size());
                for (size_t i = 0; i < sel_ne.size(); ++i) fetch_codes[i] = sel_ne[i].code;
                if (!FetchDictStringsByCodes(ord0_str, fetch_codes, stream, ne_strs, ne_nulls)) {
                    return -1;
                }
                ne_order.resize(sel_ne.size());
                for (size_t i = 0; i < sel_ne.size(); ++i) ne_order[i] = i;
                std::sort(ne_order.begin(), ne_order.end(), [&](size_t a, size_t b) {
                    return desc0 ? (ne_strs[a] > ne_strs[b]) : (ne_strs[a] < ne_strs[b]);
                });

                const size_t M = std::min<size_t>(
                    ne_order.size(), std::min<size_t>(1024u, static_cast<size_t>(target_ne)));
                if (M < ne_order.size()) covered_all_u = false;

                if (M == 0u) {
                    str_selection_done = true;
                } else {
                    std::vector<uint32_t> h_cand_codes(M);
                    uint32_t min_c = UINT32_MAX;
                    uint32_t max_c = 0u;
                    uint64_t bloom0 = 0ULL, bloom1 = 0ULL, bloom2 = 0ULL;
                    for (size_t i = 0; i < M; ++i) {
                        const uint32_t c = sel_ne[ne_order[i]].code;
                        h_cand_codes[i] = c;
                        if (c < min_c) min_c = c;
                        if (c > max_c) max_c = c;
                        bloom0 |= (1ULL << (c & 63u));
                        bloom1 |= (1ULL << ((c >> 6) & 63u));
                        bloom2 |= (1ULL << ((c >> 12) & 63u));
                    }

                    if (M > 64u) {
                        std::vector<uint32_t> h_wt_c(kWinCodeTabSize, kWinCodeEmpty);
                        std::vector<uint32_t> h_wt_r(kWinCodeTabSize, 0u);
                        for (size_t i = 0; i < M; ++i) {
                            const uint32_t c = h_cand_codes[i];
                            uint64_t x = static_cast<uint64_t>(c);
                            x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
                            x ^= x >> 27; x *= 0x94D049BB133111EBULL;
                            uint32_t slot = static_cast<uint32_t>(x ^ (x >> 31)) & (kWinCodeTabSize - 1u);
                            while (h_wt_c[slot] != kWinCodeEmpty) slot = (slot + 1u) & (kWinCodeTabSize - 1u);
                            h_wt_c[slot] = c;
                            h_wt_r[slot] = static_cast<uint32_t>(i);
                        }
                        if (hipMemcpyAsync(d_wtab_code, h_wt_c.data(),
                                           size_t(kWinCodeTabSize) * sizeof(uint32_t),
                                           hipMemcpyHostToDevice, stream) != hipSuccess ||
                            hipMemcpyAsync(d_wtab_rank, h_wt_r.data(),
                                           size_t(kWinCodeTabSize) * sizeof(uint32_t),
                                           hipMemcpyHostToDevice, stream) != hipSuccess) {
                            return -1;
                        }
                    } else {
                        if (hipMemcpyAsync(d_cand_codes, h_cand_codes.data(),
                                           M * sizeof(uint32_t),
                                           hipMemcpyHostToDevice, stream) != hipSuccess) {
                            return -1;
                        }
                    }
                    if (hipMemsetAsync(d_win_counts, 0, M * sizeof(uint32_t), stream) != hipSuccess) {
                        return -1;
                    }

                    const uint32_t *cnt_src =
                        ord0_str.d_ne_codes ? ord0_str.d_ne_codes : ord0_str.d_row_codes;
                    const uint64_t cnt_n =
                        ord0_str.d_ne_codes ? static_cast<uint64_t>(ord0_str.ne_rows) : spec->row_count;
                    if (cnt_n > 0ULL) {
                        const uint32_t cnt_grid = std::min<uint32_t>(
                            static_cast<uint32_t>((cnt_n + 255ULL) / 256ULL), 1024u);
                        ResStrOrdCountWinCodesKernel<<<cnt_grid, 256, 0, stream>>>(
                            cnt_src, cnt_n, min_c, max_c, bloom0, bloom1, bloom2,
                            d_cand_codes, static_cast<uint32_t>(M),
                            d_wtab_code, d_wtab_rank, d_win_counts);
                    }
                    uint32_t *h_wc = reinterpret_cast<uint32_t *>(sc.h_meta());
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(h_wc, d_win_counts, M * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }

                    uint64_t live_sum = 0ULL;
                    for (size_t i = 0; i < M; ++i) live_sum += static_cast<uint64_t>(h_wc[i]);
                    if (live_sum >= need_ne || covered_all_u) {
                        std::vector<size_t> live_order;
                        live_order.reserve(M);
                        for (size_t i = 0; i < M; ++i) {
                            if (h_wc[i] > 0u) {
                                sel_ne[ne_order[i]].count = h_wc[i];
                                live_order.push_back(ne_order[i]);
                            }
                        }
                        ne_order.swap(live_order);
                        str_selection_done = true;
                    }
                }
            }
        }
    }

    if (!str_selection_done) {
        // General filtered Case B (or fail-safe fallback if dead dict entries occurred)
        if (hipMemsetAsync(d_active_cnt, 0, size_t(U + 1u) * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_null_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        ResTopNStrOrdCountKernel<<<dom_grid, 256, 0, stream>>>(
            dom, filt, ord0_str.d_row_codes, U, d_active_cnt, d_null_cnt);

        uint32_t *h_empty_cnt_p = reinterpret_cast<uint32_t *>(sc.h_meta());
        uint32_t *h_null_cnt_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_empty_cnt_p, d_active_cnt, sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_null_cnt_p, d_null_cnt, sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        empty_cnt = *h_empty_cnt_p;
        null_cnt = *h_null_cnt_p;

        const uint64_t need_ne = (!desc0 && empty_cnt >= spec->window)
                                     ? 0ULL
                                     : (!desc0 ? (spec->window - empty_cnt) : spec->window);

        bool dummy_cov = false;
        const int src = select_str_codes(true, need_ne, sel_ne, dummy_cov);
        if (src != 0) return src;

        // Pre-sort by pfx64 and truncate to exact need_ne + pfx64 ties before fetching string bytes!
        std::sort(sel_ne.begin(), sel_ne.end(),
                  [](const StrOrdSelEntry &a, const StrOrdSelEntry &b) {
                      return (a.pfx != b.pfx) ? (a.pfx < b.pfx) : (a.code < b.code);
                  });
        size_t keep_n = 0u;
        uint64_t acc_r = 0ULL;
        while (keep_n < sel_ne.size() && acc_r < need_ne) {
            acc_r += sel_ne[keep_n].count;
            ++keep_n;
        }
        while (keep_n > 0u && keep_n < sel_ne.size() &&
               sel_ne[keep_n].pfx == sel_ne[keep_n - 1u].pfx) {
            ++keep_n;
        }
        sel_ne.resize(keep_n);

        std::vector<uint32_t> ne_codes(sel_ne.size());
        for (size_t i = 0; i < sel_ne.size(); ++i) ne_codes[i] = sel_ne[i].code;
        if (!FetchDictStringsByCodes(ord0_str, ne_codes, stream, ne_strs, ne_nulls)) return -1;

        ne_order.resize(sel_ne.size());
        for (size_t i = 0; i < sel_ne.size(); ++i) ne_order[i] = i;
        std::sort(ne_order.begin(), ne_order.end(), [&](size_t a, size_t b) {
            return desc0 ? (ne_strs[a] > ne_strs[b]) : (ne_strs[a] < ne_strs[b]);
        });
    }

    // Assemble ordered list of winning dict codes (including empty '' and NULL in exact SQL order!)
    struct WinCodeItem {
        uint32_t code;
        uint32_t count;
        int32_t is_null;
        const std::vector<uint8_t> *bytes; // nullptr for empty or null
    };
    std::vector<WinCodeItem> ordered_codes;
    ordered_codes.reserve(ne_order.size() + 2u);
    if (!desc0 && empty_cnt > 0u) ordered_codes.push_back({0u, empty_cnt, 0, nullptr});
    for (size_t idx : ne_order) {
        ordered_codes.push_back({sel_ne[idx].code, sel_ne[idx].count, 0, &ne_strs[idx]});
    }
    if (desc0 && empty_cnt > 0u) ordered_codes.push_back({0u, empty_cnt, 0, nullptr});
    if (null_cnt > 0u) ordered_codes.push_back({0xFFFFFFFFu, null_cnt, 1, nullptr});

    // Truncate ordered_codes to prefix covering spec->window rows
    std::vector<WinCodeItem> win_items;
    uint64_t cov = 0ULL;
    for (const auto &it : ordered_codes) {
        win_items.push_back(it);
        cov += it.count;
        if (cov >= spec->window) break;
    }
    if (win_items.empty()) {
        *out_count = 0u;
        return 0;
    }
    const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(spec->window, cov));

    // Ultra-fast 1-key VARCHAR sort path: no row_ids needed, emitting the sort column itself.
    if (spec->num_order_keys == 1u && out_row_ids == nullptr &&
        emit_str_col_idx == spec->order_col_idx[0] && str_emit != nullptr) {
        uint32_t emitted = 0u;
        for (const auto &it : win_items) {
            const uint32_t rep = std::min<uint32_t>(it.count, take - emitted);
            const uint8_t *ptr = (!it.is_null && it.bytes && !it.bytes->empty())
                                     ? it.bytes->data()
                                     : nullptr;
            const uint32_t len = (!it.is_null && it.bytes)
                                     ? static_cast<uint32_t>(it.bytes->size())
                                     : 0u;
            for (uint32_t r = 0u; r < rep; ++r) {
                if (str_emit(str_ctx, 0u, ptr, len, it.is_null) != 0) return -1;
            }
            emitted += rep;
            if (emitted >= take) break;
        }
        *out_count = emitted;
        return 0;
    }

    // General Case B path (need row_ids or 2-key tie-break or emitting a different column)
    const uint32_t num_win = static_cast<uint32_t>(win_items.size());
    if (num_win > 1024u) return 1;

    // Build 4096-entry O(1) open-addressing lookup table on host
    std::vector<uint32_t> h_wtab_code(kWinCodeTabSize, kWinCodeEmpty);
    std::vector<uint32_t> h_wtab_rank(kWinCodeTabSize, 0u);
    std::vector<uint32_t> h_rank_need(num_win, 0u);
    uint64_t rem_win = take;
    uint64_t est_collect = 0ULL;
    for (uint32_t w = 0u; w < num_win; ++w) {
        const uint32_t code = win_items[w].code;
        uint64_t x = static_cast<uint64_t>(code);
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27; x *= 0x94D049BB133111EBULL;
        uint32_t slot = static_cast<uint32_t>(x ^ (x >> 31)) & (kWinCodeTabSize - 1u);
        while (h_wtab_code[slot] != kWinCodeEmpty) slot = (slot + 1u) & (kWinCodeTabSize - 1u);
        h_wtab_code[slot] = code;
        h_wtab_rank[slot] = w;
        if (spec->num_order_keys == 1u) {
            const uint32_t need_here = static_cast<uint32_t>(
                std::min<uint64_t>(win_items[w].count, rem_win));
            h_rank_need[w] = need_here;
            rem_win -= need_here;
            est_collect += need_here;
        } else {
            // For 2-key sort, we need ALL rows of every winning code to sort by key1
            h_rank_need[w] = 0xFFFFFFFFu;
            est_collect += win_items[w].count;
        }
    }
    if (est_collect > kMaxTopNCands) return 1;

    uint32_t *d_rank_need = ba.Alloc<uint32_t>(num_win);
    uint32_t *d_rank_taken = ba.Alloc<uint32_t>(num_win);
    TopNCand *d_cands = ba.Alloc<TopNCand>(kMaxTopNCands);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1);
    if (!d_rank_need || !d_rank_taken || !d_cands || !d_cand_cnt) {
        return 1;
    }

    if (hipMemcpyAsync(d_wtab_code, h_wtab_code.data(), size_t(kWinCodeTabSize) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_wtab_rank, h_wtab_rank.data(), size_t(kWinCodeTabSize) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_rank_need, h_rank_need.data(), size_t(num_win) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_rank_taken, 0, size_t(num_win) * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    ResTopNStrOrdGatherRowsKernel<<<dom_grid, 256, 0, stream>>>(
        dom, filt, ord0_str.d_row_codes, d_wtab_code, d_wtab_rank,
        d_rank_need, d_rank_taken, k1d, d_cands, d_cand_cnt);
    uint32_t *h_gc = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_gc, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t cand_cnt = *h_gc;
    if (cand_cnt > kMaxTopNCands) return 1;
    if (cand_cnt == 0u) {
        *out_count = 0u;
        return 0;
    }

    std::vector<TopNCand> cands(cand_cnt);
    if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(TopNCand),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    const uint32_t final_take = std::min<uint32_t>(take, cand_cnt);
    if (spec->num_order_keys == 1u) {
        std::partial_sort(cands.begin(), cands.begin() + final_take, cands.end(),
                          [](const TopNCand &a, const TopNCand &b) {
                              if (a.u0 != b.u0) return a.u0 < b.u0;
                              return a.row_id < b.row_id;
                          });
    } else if (spec->order_is_str[1] == 0) {
        const int32_t desc1 = spec->order_desc[1];
        std::partial_sort(cands.begin(), cands.begin() + final_take, cands.end(),
                          [desc1](const TopNCand &a, const TopNCand &b) {
                              if (a.u0 != b.u0) return a.u0 < b.u0;
                              if (a.v1 != b.v1) return a.v1 > b.v1;
                              if (a.v1 && a.k1 != b.k1) return desc1 ? (a.k1 > b.k1) : (a.k1 < b.k1);
                              return a.row_id < b.row_id;
                          });
    } else {
        std::vector<uint32_t> k1_codes(cand_cnt);
        for (uint32_t i = 0; i < cand_cnt; ++i) k1_codes[i] = cands[i].str_code1;
        std::vector<std::vector<uint8_t>> k1_strs;
        std::vector<uint8_t> k1_nulls;
        if (!FetchDictStringsByCodes(*e_ord[1]->vdict, k1_codes, stream, k1_strs, k1_nulls)) return -1;
        std::vector<uint32_t> ord_idx(cand_cnt);
        for (uint32_t i = 0; i < cand_cnt; ++i) ord_idx[i] = i;
        const int32_t desc1 = spec->order_desc[1];
        std::partial_sort(ord_idx.begin(), ord_idx.begin() + final_take, ord_idx.end(),
                          [&](uint32_t ia, uint32_t ib) {
                              if (cands[ia].u0 != cands[ib].u0) return cands[ia].u0 < cands[ib].u0;
                              if (k1_nulls[ia] != k1_nulls[ib]) return k1_nulls[ia] < k1_nulls[ib];
                              if (!k1_nulls[ia] && k1_strs[ia] != k1_strs[ib]) {
                                  return desc1 ? (k1_strs[ia] > k1_strs[ib])
                                               : (k1_strs[ia] < k1_strs[ib]);
                              }
                              return cands[ia].row_id < cands[ib].row_id;
                          });
        std::vector<TopNCand> sorted_cands(final_take);
        for (uint32_t i = 0; i < final_take; ++i) sorted_cands[i] = cands[ord_idx[i]];
        cands.swap(sorted_cands);
    }

    std::vector<uint32_t> win_rids(final_take);
    for (uint32_t i = 0; i < final_take; ++i) {
        win_rids[i] = cands[i].row_id;
        if (out_row_ids) out_row_ids[i] = win_rids[i];
    }
    *out_count = final_take;

    if (emit_str_col_idx != kNoCol && str_emit != nullptr) {
        if (emit_str_col_idx == spec->order_col_idx[0]) {
            for (uint32_t i = 0; i < final_take; ++i) {
                const auto &it = win_items[static_cast<size_t>(cands[i].u0)];
                const uint8_t *ptr = (!it.is_null && it.bytes && !it.bytes->empty())
                                         ? it.bytes->data()
                                         : nullptr;
                const uint32_t len = (!it.is_null && it.bytes)
                                         ? static_cast<uint32_t>(it.bytes->size())
                                         : 0u;
                if (str_emit(str_ctx, win_rids[i], ptr, len, it.is_null) != 0) return -1;
            }
            return 0;
        }
        return emit_strings_by_rowids(win_rids);
    }
    return 0;
}

// ============================================================================
// Public Entry Point 3: ResSelectiveGroupedTopNV2 & Legacy V1 Wrapper
// ============================================================================
int ResSelectiveGroupedTopNV2(const ResSelectiveGroupSpecV2 *spec_v2,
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
    if (spec->limit == 0u) return 0;

    // Look up all resident columns (accepting both COL_FIXED / COL_FIXED_COMP & COL_VARCHAR_DICT / COL_VARCHAR_NATIVE_COMP)
    std::shared_ptr<GpuColEntry> e_pred[8];
    std::shared_ptr<GpuFixedCol> f_pred[8];
    const GpuFixedCol *pred_cols[8]{};
    for (uint32_t p = 0; p < spec->num_preds; ++p) {
        const ColKey pkey{spec->table_hash, spec->row_count, spec->preds[p].col_idx, 0};
        e_pred[p] = Store().Find(pkey);
        f_pred[p] = ResolveFixedColView(pkey, e_pred[p], nullptr);
        if (!f_pred[p]) return 1;
        pred_cols[p] = f_pred[p].get();
    }

    auto is_native_str = [](const std::shared_ptr<GpuColEntry> &e) {
        return e && e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative;
    };
    bool any_native_str = false;

    std::shared_ptr<GpuColEntry> e_ne;
    if (spec->nonempty_str_col_idx != kNoCol) {
        e_ne = Store().Find({spec->table_hash, spec->row_count, spec->nonempty_str_col_idx, 0});
        if (!e_ne) return 1;
        if (is_native_str(e_ne)) {
            any_native_str = true;
            if (e_ne->vnative->total_rows == e_ne->vnative->empty_rows + e_ne->vnative->null_rows) {
                return 0;
            }
        } else if (e_ne->layout == COL_VARCHAR_DICT && e_ne->vdict) {
            if (e_ne->vdict->total_rows == e_ne->vdict->empty_rows + e_ne->vdict->null_rows) return 0;
        } else {
            return 1;
        }
    }

    std::shared_ptr<GpuColEntry> e_int[3];
    std::shared_ptr<GpuFixedCol> f_int[3];
    const GpuFixedCol *int_cols[3]{};
    for (uint32_t k = 0; k < spec->num_int_keys; ++k) {
        const ColKey ikey{spec->table_hash, spec->row_count, spec->int_key_col_idx[k], 0};
        e_int[k] = Store().Find(ikey);
        f_int[k] = ResolveFixedColView(ikey, e_int[k], nullptr);
        if (!f_int[k]) return 1;
        int_cols[k] = f_int[k].get();
    }

    std::shared_ptr<GpuColEntry> e_str[2];
    for (uint32_t k = 0; k < spec->num_str_keys; ++k) {
        e_str[k] = Store().Find({spec->table_hash, spec->row_count, spec->str_key_col_idx[k], 0});
        if (!e_str[k]) return 1;
        if (is_native_str(e_str[k])) any_native_str = true;
        else if (e_str[k]->layout != COL_VARCHAR_DICT || !e_str[k]->vdict) return 1;
    }

    std::shared_ptr<GpuColEntry> e_case[4];
    std::shared_ptr<GpuFixedCol> f_case[4];
    const GpuFixedCol *case_cols[4]{};
    for (uint32_t p = 0u; p < norm.num_case_preds; ++p) {
        const ColKey ck{spec->table_hash, spec->row_count, norm.case_preds[p].col_idx, 0};
        e_case[p] = Store().Find(ck);
        f_case[p] = ResolveFixedColView(ck, e_case[p], nullptr);
        if (!f_case[p]) return 1;
        case_cols[p] = f_case[p].get();
    }

    // Route all VNative string queries AND all CASE str0 queries through Flex so both
    // COL_VARCHAR_DICT and COL_VARCHAR_NATIVE_COMP perform exact byte-level hash/merge with ELSE.
    if (any_native_str || norm.num_case_preds > 0u) {
        return RunSelectiveGroupedTopNFlex(&norm, pred_cols, int_cols, case_cols,
                                           e_ne.get(), e_str, emit, user_ctx);
    }

    // Step 1a: Host-side 64K-Row ZoneMap Block Pruning
    std::vector<uint32_t> h_active_blks;
    SelectActiveBlocks(spec->row_count, spec->num_preds, spec->preds, pred_cols, h_active_blks);
    if (h_active_blks.empty()) return 0;

    const uint64_t blk_domain_rows = std::min<uint64_t>(
        spec->row_count, static_cast<uint64_t>(h_active_blks.size()) * 65536ULL);
    const bool use_sparse_ne = (e_ne != nullptr && e_ne->vdict->d_ne_row_ids != nullptr &&
                                static_cast<uint64_t>(e_ne->vdict->ne_rows) < blk_domain_rows);
    if (use_sparse_ne && e_ne->vdict->ne_rows == 0u) return 0;

    const uint64_t max_possible_surv = std::min<uint64_t>(
        kMaxSelSurvRows, use_sparse_ne ? uint64_t(e_ne->vdict->ne_rows) : blk_domain_rows);
    uint32_t max_gcap = 4096u;
    while (max_gcap < max_possible_surv * 2ULL && max_gcap < (1u << 24)) max_gcap <<= 1u;

    // Single upfront ExecSlotLease::Ensure() covering BOTH Step 1 and Step 2 (zero live realloc!)
    const size_t total_need =
        Align256(use_sparse_ne ? 256u : (h_active_blks.size() * sizeof(uint32_t))) +
        Align256(size_t(max_possible_surv) * sizeof(uint32_t)) +
        Align256(size_t(max_gcap) * sizeof(ResSelGroupSlot)) +
        Align256(size_t(kMaxDirectGroups) * sizeof(ResSelGroupOut)) +
        4096u;

    const auto sel_grp_lane = (total_need <= tqex_arena_pool::kFastSlotMaxResidentBytes)
                                  ? tqex_arena_pool::ExecLane::FAST
                                  : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(sel_grp_lane, total_need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());

    DevDomainDesc dom{};
    if (use_sparse_ne) {
        dom = MakeSparseDomain(e_ne->vdict->d_ne_row_ids, e_ne->vdict->ne_rows, spec->row_count);
    } else {
        const uint32_t na = static_cast<uint32_t>(h_active_blks.size());
        uint32_t *d_active_blks = ba.Alloc<uint32_t>(na);
        if (!d_active_blks) return 1;
        if (hipMemcpyAsync(d_active_blks, h_active_blks.data(), size_t(na) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        dom = MakeActiveBlocksDomain(d_active_blks, na, spec->row_count);
    }
    const uint32_t dom_grid = DomainGridBlocks(dom);
    if (dom_grid == 0u) return 0;

    uint32_t *d_surv_rids = ba.Alloc<uint32_t>(static_cast<size_t>(max_possible_surv));
    ResSelGroupSlot *d_table = ba.Alloc<ResSelGroupSlot>(max_gcap);
    ResSelGroupOut *d_groups = ba.Alloc<ResSelGroupOut>(kMaxDirectGroups);
    uint32_t *d_surv_cnt = ba.Alloc<uint32_t>(1);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);
    uint32_t *d_occ_cnt = ba.Alloc<uint32_t>(1);
    uint32_t *d_hist64 = ba.Alloc<uint32_t>(64);
    uint32_t *d_hist256 = ba.Alloc<uint32_t>(256);
    uint32_t *d_out_cnt = ba.Alloc<uint32_t>(1);
    uint32_t *d_eq_taken = ba.Alloc<uint32_t>(1);
    if (!d_surv_rids || !d_table || !d_groups || !d_surv_cnt || !d_retry ||
        !d_occ_cnt || !d_hist64 || !d_hist256 || !d_out_cnt || !d_eq_taken) {
        return 1;
    }

    DevSelFilter filt{};
    filt.num_preds = spec->num_preds;
    for (uint32_t p = 0; p < spec->num_preds; ++p) {
        filt.preds[p].d_data = pred_cols[p]->d_data;
        filt.preds[p].d_valid = pred_cols[p]->d_valid;
        filt.preds[p].width = pred_cols[p]->width;
        filt.preds[p].op = spec->preds[p].op;
        filt.preds[p].in_count = spec->preds[p].in_count;
        for (int k = 0; k < 8; ++k) filt.preds[p].vals[k] = spec->preds[p].vals[k];
    }
    if (e_ne != nullptr && !use_sparse_ne) {
        filt.ne_codes = e_ne->vdict->d_row_codes;
    }

    // Step 1b: GPU Compact Filter -> d_surv_rids
    if (hipMemsetAsync(d_surv_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    ResSelFilterCompactKernel<<<dom_grid, 256, 0, stream>>>(
        dom, filt, static_cast<uint32_t>(max_possible_surv), d_surv_rids, d_surv_cnt);
    uint32_t *h_surv = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_surv, d_surv_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t surv_cnt = *h_surv;
    if (surv_cnt == 0u) return 0;
    if (surv_cnt > max_possible_surv) return 1;

    // Step 2: GPU Spin-Free Grouped COUNT(*) over d_surv_rids[0..surv_cnt-1]
    uint32_t gcap = 4096u;
    while (gcap < uint64_t(surv_cnt) * 2ULL && gcap < max_gcap) gcap <<= 1u;

    DevSelKeyParams kp{};
    kp.num_int_keys = spec->num_int_keys;
    for (uint32_t k = 0; k < spec->num_int_keys; ++k) {
        kp.int_cols[k].d_data = f_int[k]->d_data;
        kp.int_cols[k].d_valid = f_int[k]->d_valid;
        kp.int_cols[k].width = f_int[k]->width;
        kp.int_tr[k] = spec->int_key_transform[k];
    }
    kp.num_str_keys = spec->num_str_keys;
    for (uint32_t k = 0; k < spec->num_str_keys; ++k) {
        kp.str_codes[k] = e_str[k]->vdict->d_row_codes;
    }

    if (hipMemsetAsync(d_table, 0, size_t(gcap) * sizeof(ResSelGroupSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_occ_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_hist64, 0, 64u * sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    const uint32_t ins_grid = std::min<uint32_t>((surv_cnt + 255u) / 256u, 2048u);
    ResSelGroupInsertKernel<<<ins_grid, 256, 0, stream>>>(
        d_surv_rids, surv_cnt, kp, d_table, gcap - 1u, d_retry);

    const uint32_t tbl_grid = std::min<uint32_t>((gcap + 255u) / 256u, 1024u);
    ResSelCountAndHistKernel<<<tbl_grid, 256, 0, stream>>>(d_table, gcap, d_occ_cnt, d_hist64);

    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_occ = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
    uint32_t *h_hist64 = reinterpret_cast<uint32_t *>(sc.h_meta() + 128u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_occ, d_occ_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_hist64, d_hist64, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (*h_retry != 0u) return 1;
    const uint32_t occ_cnt = *h_occ;
    if (occ_cnt == 0u || static_cast<uint64_t>(spec->offset) >= static_cast<uint64_t>(occ_cnt)) {
        return 0;
    }

    const uint64_t need_win = static_cast<uint64_t>(spec->limit) + static_cast<uint64_t>(spec->offset);

    // Step 3: Compact occupied groups (directly if <= 262,144; else prune via count histogram!)
    uint64_t collect_min_cnt = 1ULL;
    uint32_t collect_eq_cap = 0xFFFFFFFFu;

    if (occ_cnt > kMaxDirectGroups) {
        if (spec->order_by_key0_asc || need_win > kMaxDirectGroups) return 1;

        uint64_t cum_above = 0ULL;
        int chosen_b = 0;
        for (int b = 63; b >= 0; --b) {
            if (cum_above + h_hist64[b] >= need_win) {
                chosen_b = b;
                break;
            }
            cum_above += h_hist64[b];
        }
        const uint64_t bin_lo = 1ULL << chosen_b;
        const uint64_t bin_hi = (chosen_b == 63) ? UINT64_MAX : ((1ULL << (chosen_b + 1)) - 1ULL);

        if (cum_above + h_hist64[chosen_b] <= kMaxDirectGroups) {
            collect_min_cnt = bin_lo;
            collect_eq_cap = 0xFFFFFFFFu;
        } else if (bin_lo == bin_hi) {
            collect_min_cnt = bin_lo;
            collect_eq_cap = static_cast<uint32_t>(need_win - cum_above);
        } else {
            // Narrow [lo_c, hi_c] descending with 256-bin histogram until <= kMaxDirectGroups or lo_c == hi_c
            uint64_t lo_c = bin_lo;
            uint64_t hi_c = bin_hi;
            bool stopped = false;
            while (lo_c < hi_c) {
                const uint64_t diff = lo_c ^ hi_c;
                const int msb = 63 - __builtin_clzll(diff);
                const uint32_t shift = (msb >= 7) ? static_cast<uint32_t>(msb - 7) : 0u;
                const uint64_t base_hi = lo_c >> shift;

                if (hipMemsetAsync(d_hist256, 0, 256u * sizeof(uint32_t), stream) != hipSuccess) return -1;
                ResSelHist256CountKernel<<<tbl_grid, 256, 0, stream>>>(
                    d_table, gcap, lo_c, hi_c, shift, base_hi, d_hist256);
                uint32_t *h_h256 = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_h256, d_hist256, 256u * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }

                uint32_t chosen_bin = 0u;
                uint64_t cum = cum_above;
                for (int b = 255; b >= 0; --b) {
                    cum += h_h256[b];
                    if (cum >= need_win) {
                        chosen_bin = static_cast<uint32_t>(b);
                        break;
                    }
                    cum_above = cum;
                }
                const uint64_t prefix = (base_hi + static_cast<uint64_t>(chosen_bin)) << shift;
                const uint64_t mask_lo = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                const uint64_t bin_end = prefix | mask_lo;
                const uint64_t new_lo = (prefix > lo_c) ? prefix : lo_c;
                const uint64_t new_hi = (bin_end < hi_c) ? bin_end : hi_c;

                if (cum <= kMaxDirectGroups) {
                    collect_min_cnt = new_lo;
                    collect_eq_cap = 0xFFFFFFFFu;
                    stopped = true;
                    break;
                }
                lo_c = new_lo;
                hi_c = new_hi;
            }
            if (!stopped) {
                collect_min_cnt = lo_c;
                collect_eq_cap = static_cast<uint32_t>(need_win - cum_above);
            }
        }
    }

    if (hipMemsetAsync(d_out_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_eq_taken, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }
    ResSelCollectKernel<<<tbl_grid, 256, 0, stream>>>(
        d_table, gcap, d_surv_rids, kp, collect_min_cnt, collect_eq_cap,
        d_groups, d_out_cnt, d_eq_taken);
    uint32_t *h_gc = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_gc, d_out_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t grp_cnt = *h_gc;
    if (grp_cnt > kMaxDirectGroups) return 1;
    if (grp_cnt == 0u || static_cast<uint64_t>(spec->offset) >= static_cast<uint64_t>(grp_cnt)) {
        return 0;
    }

    std::vector<ResSelGroupOut> groups(grp_cnt);
    if (hipMemcpyAsync(groups.data(), d_groups, size_t(grp_cnt) * sizeof(ResSelGroupOut),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    const size_t take_end = std::min<size_t>(static_cast<size_t>(need_win), groups.size());
    if (spec->order_by_key0_asc) {
        auto cmp_asc = [](const ResSelGroupOut &a, const ResSelGroupOut &b) {
            const uint8_t va = a.ivmask & 1u;
            const uint8_t vb = b.ivmask & 1u;
            if (va != vb) return va > vb; // NULLS LAST
            if (va && a.ik[0] != b.ik[0]) return a.ik[0] < b.ik[0];
            if (a.ivmask != b.ivmask) return a.ivmask > b.ivmask;
            for (int i = 1; i < 3; ++i) {
                if (a.ik[i] != b.ik[i]) return a.ik[i] < b.ik[i];
            }
            if (a.sc[0] != b.sc[0]) return a.sc[0] < b.sc[0];
            return a.sc[1] < b.sc[1];
        };
        std::partial_sort(groups.begin(), groups.begin() + take_end, groups.end(), cmp_asc);
    } else {
        auto cmp_desc = [](const ResSelGroupOut &a, const ResSelGroupOut &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.ivmask != b.ivmask) return a.ivmask > b.ivmask;
            for (int i = 0; i < 3; ++i) {
                if (a.ik[i] != b.ik[i]) return a.ik[i] < b.ik[i];
            }
            if (a.sc[0] != b.sc[0]) return a.sc[0] < b.sc[0];
            return a.sc[1] < b.sc[1];
        };
        std::partial_sort(groups.begin(), groups.begin() + take_end, groups.end(), cmp_desc);
    }

    const size_t slice_begin = static_cast<size_t>(spec->offset);
    if (slice_begin >= take_end) return 0;
    const size_t slice_n = take_end - slice_begin;

    // Step 4: D2H ONLY the <= limit winning strings from d_dict_bytes!
    std::vector<std::vector<uint8_t>> s0_bytes, s1_bytes;
    std::vector<uint8_t> s0_nulls, s1_nulls;
    if (spec->num_str_keys >= 1u) {
        std::vector<uint32_t> codes0(slice_n);
        for (size_t i = 0; i < slice_n; ++i) codes0[i] = groups[slice_begin + i].sc[0];
        if (!FetchDictStringsByCodes(*e_str[0]->vdict, codes0, stream, s0_bytes, s0_nulls)) return -1;
    }
    if (spec->num_str_keys >= 2u) {
        std::vector<uint32_t> codes1(slice_n);
        for (size_t i = 0; i < slice_n; ++i) codes1[i] = groups[slice_begin + i].sc[1];
        if (!FetchDictStringsByCodes(*e_str[1]->vdict, codes1, stream, s1_bytes, s1_nulls)) return -1;
    }

    for (size_t i = 0; i < slice_n; ++i) {
        const ResSelGroupOut &g = groups[slice_begin + i];
        const uint8_t *p0 = nullptr;
        uint32_t l0 = 0u;
        int32_t n0 = 1;
        if (spec->num_str_keys >= 1u) {
            n0 = s0_nulls[i] ? 1 : 0;
            if (!n0) {
                l0 = static_cast<uint32_t>(s0_bytes[i].size());
                p0 = l0 ? s0_bytes[i].data() : nullptr;
            }
        }
        const uint8_t *p1 = nullptr;
        uint32_t l1 = 0u;
        int32_t n1 = 1;
        if (spec->num_str_keys >= 2u) {
            n1 = s1_nulls[i] ? 1 : 0;
            if (!n1) {
                l1 = static_cast<uint32_t>(s1_bytes[i].size());
                p1 = l1 ? s1_bytes[i].data() : nullptr;
            }
        }
        if (emit(user_ctx, g.ik, g.ivmask, p0, l0, n0, p1, l1, n1, g.count) != 0) return -1;
    }
    return 0;
}

int ResSelectiveGroupedTopN(const ResSelectiveGroupSpec *spec,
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
    return ResSelectiveGroupedTopNV2(&v2, emit, user_ctx);
}

} // namespace tqex_gpu_store_internal

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupFilteredTopnGroupedNoopKernel() {}
} // namespace
void WarmupFilteredTopnGroupedModule(hipStream_t stream) {
    WarmupFilteredTopnGroupedNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
