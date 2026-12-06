// SPDX-License-Identifier: Apache-2.0
// Resident GPU TCR Operators for String & Composite Grouped Aggregation on COL_VARCHAR_DICT + COL_FIXED:
//   1. ResCompositeStrCountTopN  (composite integer + VARCHAR grouped COUNT(*) Top-N)
//   2. ResStrDistinctGroupAgg    (VARCHAR / composite grouped COUNT(DISTINCT int64) Top-N)
//   3. ResContainsGroupedAgg     (substring-filtered grouped COUNT(*) / MIN / COUNT(DISTINCT) Top-N)
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-wait, zero LibTorch/CUB/rocPRIM).

#include "tqex_gpu_column_store_internal.hpp"

namespace tqex_gpu_store_internal {
namespace {

constexpr uint32_t kGroupedAggMaxCands = 32768u;
constexpr uint32_t kGroupedAggMaxProbe = 512u;

// ============================================================================
// Common Device Descriptors & Helpers (100% CUDA + AMD ROCm HIP portable)
// ============================================================================
struct DevFixedCol {
    const void *data = nullptr;
    const uint8_t *valid = nullptr; // nullptr if !has_null
    uint8_t width = 8;
    int32_t transform = RES_TR_IDENTITY;
};

struct DevDictBytes {
    const uint8_t *bytes = nullptr;
    const uint32_t *off = nullptr;
    const uint32_t *len = nullptr;
    uint32_t num_unique = 0;
};

inline DevFixedCol MakeDevFixed(const GpuFixedCol *c, int32_t tr = RES_TR_IDENTITY) {
    DevFixedCol d{};
    if (c) {
        d.data = c->d_data;
        d.valid = c->has_null ? c->d_valid : nullptr;
        d.width = c->width;
        d.transform = tr;
    }
    return d;
}

inline DevDictBytes MakeDevDictBytes(const GpuVarcharDictCol *c) {
    DevDictBytes d{};
    if (c) {
        d.bytes = c->d_dict_bytes;
        d.off = c->d_dict_off;
        d.len = c->d_dict_len;
        d.num_unique = c->num_unique;
    }
    return d;
}

__device__ __forceinline__ int64_t ReadIntKeyDev(const DevFixedCol &c, uint32_t rid, uint8_t &valid_out) {
    if (c.valid && !c.valid[rid]) {
        valid_out = 0u;
        return 0LL;
    }
    valid_out = 1u;
    const int64_t raw = ReadFixedValDev(c.data, c.width, static_cast<uint64_t>(rid));
    return TransformIntDev(raw, c.transform);
}

__device__ __forceinline__ uint32_t Log2BinU64(uint64_t c) {
    // Caller guarantees c > 0. Returns [0..63] where 2^bin <= c < 2^(bin+1).
    return 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
}

// Batch D2H helper for COL_VARCHAR_DICT codes.
// code == 0xFFFFFFFFu => NULL; code == 0u => empty string ""; 1..U => dict entry.
static bool FetchDictStringsBatch(const GpuVarcharDictCol &col,
                                  const std::vector<uint32_t> &codes,
                                  std::vector<std::vector<uint8_t>> &out_strs,
                                  std::vector<bool> &out_nulls,
                                  GpuScratchArena &sc) {
    const size_t n = codes.size();
    out_strs.assign(n, {});
    out_nulls.assign(n, false);
    if (n == 0) return true;

    std::vector<uint32_t> offs(n, 0u);
    std::vector<uint32_t> lens(n, 0u);
    std::vector<size_t> need_idx;
    need_idx.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const uint32_t code = codes[i];
        if (code == 0xFFFFFFFFu) {
            out_nulls[i] = true;
        } else if (code == 0u) {
            out_nulls[i] = false;
        } else {
            if (code > col.num_unique || !col.d_dict_off || !col.d_dict_len) return false;
            need_idx.push_back(i);
        }
    }
    if (need_idx.empty()) return true;

    hipStream_t stream = sc.stream;
    const bool use_meta_ol = (need_idx.size() * 2u * sizeof(uint32_t) <= sc.h_meta_cap);
    uint32_t *h_ol = use_meta_ol ? reinterpret_cast<uint32_t *>(sc.h_meta) : nullptr;
    for (size_t k = 0; k < need_idx.size(); ++k) {
        const size_t i = need_idx[k];
        const uint32_t code = codes[i];
        uint32_t *dst_o = use_meta_ol ? (h_ol + k * 2u) : &offs[i];
        uint32_t *dst_l = use_meta_ol ? (h_ol + k * 2u + 1u) : &lens[i];
        if (hipMemcpyAsync(dst_o, col.d_dict_off + code, sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(dst_l, col.d_dict_len + code, sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return false;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return false;

    uint64_t total_bytes = 0;
    for (size_t k = 0; k < need_idx.size(); ++k) {
        const size_t i = need_idx[k];
        if (use_meta_ol) {
            offs[i] = h_ol[k * 2u];
            lens[i] = h_ol[k * 2u + 1u];
        }
        if (uint64_t(offs[i]) + uint64_t(lens[i]) > col.dict_nbytes) return false;
        total_bytes += lens[i];
    }
    if (total_bytes == 0) return true;
    if (!col.d_dict_bytes) return false;

    const bool stage_meta = (total_bytes <= sc.h_meta_cap);
    uint64_t pos = 0;
    for (size_t k = 0; k < need_idx.size(); ++k) {
        const size_t i = need_idx[k];
        const uint32_t len = lens[i];
        if (!len) continue;
        if (stage_meta) {
            if (hipMemcpyAsync(sc.h_meta + pos, col.d_dict_bytes + offs[i], len,
                               hipMemcpyDeviceToHost, stream) != hipSuccess)
                return false;
            pos += len;
        } else {
            out_strs[i].resize(len);
            if (hipMemcpyAsync(out_strs[i].data(), col.d_dict_bytes + offs[i], len,
                               hipMemcpyDeviceToHost, stream) != hipSuccess)
                return false;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return false;

    if (stage_meta) {
        pos = 0;
        for (size_t k = 0; k < need_idx.size(); ++k) {
            const size_t i = need_idx[k];
            const uint32_t len = lens[i];
            if (!len) continue;
            out_strs[i].assign(sc.h_meta + pos, sc.h_meta + pos + len);
            pos += len;
        }
    }
    return true;
}

// ============================================================================
// 1. ResCompositeStrCountTopN (composite integer + VARCHAR grouped COUNT(*) Top-N)
// ============================================================================
struct CompKey {
    int64_t k0;
    int64_t k1;
    uint32_t scode;
    uint8_t kv; // bit 0 = k0 valid, bit 1 = k1 valid
    uint8_t _pad[3];
};

__device__ __forceinline__ CompKey LoadCompKeyDev(uint32_t num_int_keys,
                                                  const DevFixedCol &c0, const DevFixedCol &c1,
                                                  uint32_t scode, uint32_t rid) {
    CompKey out{};
    out.scode = scode;
    if (num_int_keys >= 1u) {
        uint8_t v0 = 0;
        out.k0 = ReadIntKeyDev(c0, rid, v0);
        out.kv |= v0;
    }
    if (num_int_keys >= 2u) {
        uint8_t v1 = 0;
        out.k1 = ReadIntKeyDev(c1, rid, v1);
        out.kv |= static_cast<uint8_t>(v1 << 1);
    }
    return out;
}

__device__ __forceinline__ bool CompKeyEqDev(const CompKey &a, const CompKey &b) {
    return a.scode == b.scode && a.kv == b.kv && a.k0 == b.k0 && a.k1 == b.k1;
}

__device__ __forceinline__ uint32_t HashCompKey1(const CompKey &k) {
    uint64_t h = static_cast<uint64_t>(k.k0) ^ 0x9E3779B97F4A7C15ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    uint64_t y = static_cast<uint64_t>(k.k1) ^
                 (static_cast<uint64_t>(k.scode) << 32) ^
                 (static_cast<uint64_t>(k.kv) * 0xD6E8FEB86659FD93ULL);
    y ^= y >> 27;
    y *= 0x94D049BB133111EBULL;
    h = (h ^ y) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(h ^ (h >> 31));
}

__device__ __forceinline__ uint32_t HashCompKey2(const CompKey &k) {
    uint64_t h = (static_cast<uint64_t>(k.scode) * 0x9E3779B185EBCA87ULL) ^
                 (static_cast<uint64_t>(k.kv) << 56) ^
                 static_cast<uint64_t>(k.k1);
    h ^= h >> 32;
    h *= 0xD6E8FEB86659FD93ULL;
    h ^= static_cast<uint64_t>(k.k0) ^ (h >> 29);
    h *= 0xCFEE444D8B59A89BULL;
    return static_cast<uint32_t>(h ^ (h >> 32));
}

struct CompCntSlot {
    uint32_t owner_row_plus1; // 0 = empty; else rid + 1u
    uint32_t _pad;
    uint64_t count;
};
static_assert(sizeof(CompCntSlot) == 16, "CompCntSlot must be 16 bytes");

struct CompCntCand {
    int64_t k0;
    int64_t k1;
    uint64_t count;
    uint32_t scode;
    uint8_t kv;
    uint8_t _pad[3];
};

// --- Fast Path 1: Unordered LIMIT (2-pass exact) ---
// Pass 1: single block collects up to `window` (<= 64) distinct composite keys from first `sample_n` rows.
template <bool Sparse>
__global__ void CompSeedTargetsKernel(const uint32_t *__restrict__ row_codes,
                                      const uint32_t *__restrict__ ne_row_ids,
                                      const uint32_t *__restrict__ ne_codes,
                                      uint32_t sample_n, int32_t filter_nonempty,
                                      uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                      uint32_t window,
                                      CompKey *__restrict__ out_targets,
                                      uint32_t *__restrict__ out_num) {
    __shared__ CompKey s_targets[64];
    __shared__ CompKey s_cand[256];
    __shared__ uint8_t s_ok[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_any;

    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_cnt = 0u;
    __syncthreads();

    for (uint32_t base = 0u; base < sample_n; base += 256u) {
        if (s_cnt >= window) break;
        if (tx == 0u) s_any = 0u;
        __syncthreads();

        const uint32_t idx = base + tx;
        bool ok = (idx < sample_n);
        CompKey my_k{};
        if (ok) {
            const uint32_t rid = Sparse ? ne_row_ids[idx] : idx;
            const uint32_t scode = Sparse ? ne_codes[idx] : row_codes[rid];
            if (!Sparse && filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) {
                ok = false;
            } else {
                my_k = LoadCompKeyDev(num_int_keys, c0, c1, scode, rid);
                const uint32_t cur_n = s_cnt;
                for (uint32_t j = 0u; j < cur_n; ++j) {
                    if (CompKeyEqDev(my_k, s_targets[j])) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        s_ok[tx] = ok ? 1u : 0u;
        if (ok) {
            s_cand[tx] = my_k;
            atomicOr(&s_any, 1u);
        }
        __syncthreads();

        if (tx == 0u && s_any != 0u) {
            uint32_t cnt = s_cnt;
            const uint32_t old_cnt = cnt;
            for (uint32_t t = 0u; t < 256u && cnt < window; ++t) {
                if (!s_ok[t]) continue;
                const CompKey &ck = s_cand[t];
                bool dup = false;
                for (uint32_t j = old_cnt; j < cnt; ++j) {
                    if (CompKeyEqDev(ck, s_targets[j])) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    s_targets[cnt++] = ck;
                }
            }
            s_cnt = cnt;
        }
        __syncthreads();
    }

    const uint32_t final_cnt = s_cnt;
    if (tx < final_cnt) out_targets[tx] = s_targets[tx];
    if (tx == 0u) *out_num = final_cnt;
}

// Pass 2: exact global count of the `window` (<= 64) target keys across ALL N rows.
// Optimized: when !Sparse && num_int_keys >= 1, checks k0 FIRST (skips reading row_codes & c1 on 99.99% of rows!).
// When Sparse, checks scode FIRST (skips reading c0 & c1 on 99.99% of rows!).
template <bool Sparse>
__global__ void CompCountTargetsKernel(const uint32_t *__restrict__ row_codes,
                                       const uint32_t *__restrict__ ne_row_ids,
                                       const uint32_t *__restrict__ ne_codes,
                                       uint64_t n, int32_t filter_nonempty,
                                       uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                       const CompKey *__restrict__ targets, uint32_t window,
                                       uint64_t *__restrict__ out_counts) {
    __shared__ CompKey s_t[64];
    __shared__ uint64_t s_cnt[64];

    const uint32_t tx = threadIdx.x;
    if (tx < window) {
        s_t[tx] = targets[tx];
        s_cnt[tx] = 0ULL;
    }
    __syncthreads();

    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + tx; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (Sparse) {
            const uint32_t scode = ne_codes[i];
            bool any_s = false;
            for (uint32_t j = 0u; j < window; ++j) {
                if (s_t[j].scode == scode) {
                    any_s = true;
                    break;
                }
            }
            if (!any_s) continue;
            const uint32_t rid = ne_row_ids[i];
            const CompKey k = LoadCompKeyDev(num_int_keys, c0, c1, scode, rid);
            for (uint32_t j = 0u; j < window; ++j) {
                if (CompKeyEqDev(k, s_t[j])) {
                    atomicAdd(reinterpret_cast<U64 *>(s_cnt + j), 1ULL);
                    break;
                }
            }
        } else if (num_int_keys >= 1u) {
            const uint32_t rid = static_cast<uint32_t>(i);
            uint8_t v0 = 0u;
            const int64_t k0 = ReadIntKeyDev(c0, rid, v0);
            bool any_k0 = false;
            for (uint32_t j = 0u; j < window; ++j) {
                if ((s_t[j].kv & 1u) == v0 && s_t[j].k0 == k0) {
                    any_k0 = true;
                    break;
                }
            }
            if (!any_k0) continue;
            const uint32_t scode = row_codes[rid];
            if (filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;
            CompKey k{};
            k.k0 = k0;
            k.scode = scode;
            k.kv = v0;
            if (num_int_keys >= 2u) {
                uint8_t v1 = 0u;
                k.k1 = ReadIntKeyDev(c1, rid, v1);
                k.kv |= static_cast<uint8_t>(v1 << 1);
            }
            for (uint32_t j = 0u; j < window; ++j) {
                if (CompKeyEqDev(k, s_t[j])) {
                    atomicAdd(reinterpret_cast<U64 *>(s_cnt + j), 1ULL);
                    break;
                }
            }
        } else {
            const uint32_t rid = static_cast<uint32_t>(i);
            const uint32_t scode = row_codes[rid];
            if (filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;
            for (uint32_t j = 0u; j < window; ++j) {
                if (s_t[j].scode == scode) {
                    atomicAdd(reinterpret_cast<U64 *>(s_cnt + j), 1ULL);
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (tx < window && s_cnt[tx] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_counts + tx), static_cast<U64>(s_cnt[tx]));
    }
}

// --- Fast Path 2 & 3: Direct Insert & 2-Stage Bloom + Heavy-Hitter Insert ---
template <bool Sparse, bool UseBloom>
__global__ void CompCntInsertKernel(const uint32_t *__restrict__ row_codes,
                                    const uint32_t *__restrict__ ne_row_ids,
                                    const uint32_t *__restrict__ ne_codes,
                                    uint64_t n, int32_t filter_nonempty,
                                    uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                    const uint32_t *__restrict__ bloomB, uint32_t bloom_mask,
                                    CompCntSlot *__restrict__ table, uint32_t mask,
                                    uint32_t *__restrict__ retry) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t rid = Sparse ? ne_row_ids[i] : static_cast<uint32_t>(i);
        const uint32_t scode = Sparse ? ne_codes[i] : row_codes[rid];
        if (!Sparse && filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;

        const CompKey k = LoadCompKeyDev(num_int_keys, c0, c1, scode, rid);
        const uint32_t h1 = HashCompKey1(k);
        if (UseBloom) {
            const uint32_t b1 = h1 & bloom_mask;
            if (((bloomB[b1 >> 5] >> (b1 & 31u)) & 1u) == 0u) continue;
            const uint32_t b2 = HashCompKey2(k) & bloom_mask;
            if (((bloomB[b2 >> 5] >> (b2 & 31u)) & 1u) == 0u) continue;
        }

        uint32_t s = h1 & mask;
        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            uint32_t cur = table[s].owner_row_plus1;
            if (cur == 0u) {
                const uint32_t old = atomicCAS(&table[s].owner_row_plus1, 0u, rid + 1u);
                if (old == 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    done = true;
                    break;
                }
                cur = old;
            }
            const uint32_t orid = cur - 1u;
            const uint32_t oscode = row_codes[orid];
            if (oscode == k.scode) {
                const CompKey ok = LoadCompKeyDev(num_int_keys, c0, c1, oscode, orid);
                if (CompKeyEqDev(k, ok)) {
                    atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                    done = true;
                    break;
                }
            }
            s = (s + 1u) & mask;
        }
        if (!done) atomicExch(retry, 1u);
    }
}

// Race-free 2-bit Bloom Stage 1: guarantees EVERY key with count >= 2 sets BOTH bits in bloomB.
template <bool Sparse>
__global__ void CompBloomMarkKernel(const uint32_t *__restrict__ row_codes,
                                    const uint32_t *__restrict__ ne_row_ids,
                                    const uint32_t *__restrict__ ne_codes,
                                    uint64_t n, int32_t filter_nonempty,
                                    uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                    uint32_t *__restrict__ bloomA,
                                    uint32_t *__restrict__ bloomB,
                                    uint32_t bloom_mask) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t rid = Sparse ? ne_row_ids[i] : static_cast<uint32_t>(i);
        const uint32_t scode = Sparse ? ne_codes[i] : row_codes[rid];
        if (!Sparse && filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;

        const CompKey k = LoadCompKeyDev(num_int_keys, c0, c1, scode, rid);
        const uint32_t b1 = HashCompKey1(k) & bloom_mask;
        const uint32_t b2 = HashCompKey2(k) & bloom_mask;
        const uint32_t w1 = b1 >> 5, m1 = 1u << (b1 & 31u);
        const uint32_t w2 = b2 >> 5, m2 = 1u << (b2 & 31u);
        if ((atomicOr(&bloomA[w1], m1) & m1) != 0u) {
            if ((bloomB[w1] & m1) == 0u) atomicOr(&bloomB[w1], m1);
        }
        if ((atomicOr(&bloomA[w2], m2) & m2) != 0u) {
            if ((bloomB[w2] & m2) == 0u) atomicOr(&bloomB[w2], m2);
        }
    }
}

__global__ void CompCntHistKernel(const CompCntSlot *__restrict__ table, uint32_t cap,
                                  uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c > 0ULL) {
            atomicAdd(sh + Log2BinU64(c), 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

__global__ void CompCntCountGeKernel(const CompCntSlot *__restrict__ table, uint32_t cap,
                                     uint64_t thresh, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0u) sh = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].count >= thresh) ++local;
    }
    if (local) atomicAdd(&sh, local);
    __syncthreads();
    if (threadIdx.x == 0u && sh) atomicAdd(out_cnt, sh);
}

__global__ void CompCntCollectKernel(const CompCntSlot *__restrict__ table, uint32_t cap,
                                     uint64_t min_cnt,
                                     const uint32_t *__restrict__ row_codes,
                                     uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                     CompCntCand *__restrict__ out,
                                     uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c < min_cnt) continue;
        const uint32_t own = table[i].owner_row_plus1;
        if (!own) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            const uint32_t rid = own - 1u;
            const uint32_t scode = row_codes[rid];
            const CompKey k = LoadCompKeyDev(num_int_keys, c0, c1, scode, rid);
            CompCntCand cand{};
            cand.k0 = k.k0;
            cand.k1 = k.k1;
            cand.count = c;
            cand.scode = scode;
            cand.kv = k.kv;
            out[pos] = cand;
        }
    }
}

// --- Fast Path 1B: L2-Resident Heavy-Prefix Upper-Bound Sketch Pruning ---
constexpr uint32_t kCompSketchBits = 23u;
constexpr uint32_t kCompSketchBuckets = 1u << kCompSketchBits; // 8,388,608 * 4B = 32 MiB (L2-resident!)
constexpr uint32_t kCompSketchMask = kCompSketchBuckets - 1u;
constexpr uint32_t kCompSketchHistBins = 128u; // Quarter-log2 bins: 1..3 exact, 8..127 for [4..2^32-1]

struct CompSketchSlot {
    uint64_t owner_tag; // 0 = empty; else (uint64_t(h2) << 32) | uint64_t(rid + 1u)
    uint32_t count;     // exact group count (row_count <= 0xFFFFFFFEu => never overflows u32)
    uint32_t _pad;
};
static_assert(sizeof(CompSketchSlot) == 16, "CompSketchSlot must be 16 bytes");

__device__ __forceinline__ uint32_t CompSketchBucketDev(int64_t val, uint8_t valid, uint32_t mask) {
    const uint64_t enc = static_cast<uint64_t>(val) ^
                         (static_cast<uint64_t>(valid) * 0x9E3779B97F4A7C15ULL);
    return MixU64To32(enc) & mask;
}

__device__ __forceinline__ uint32_t CompSketchHistBinDev(uint32_t c) {
    if (c < 4u) return c; // bins 1..3 exact (caller guarantees c > 0)
    const uint32_t b = Log2BinU64(static_cast<uint64_t>(c)); // 2..31
    const uint32_t sub = (c >> (b - 2u)) & 3u;
    return (b << 2) | sub; // 8..127
}

inline uint32_t CompSketchBinLbHost(int bin) {
    if (bin < 4) return static_cast<uint32_t>(bin);
    if (bin < 8) return 4u;
    const uint32_t b = static_cast<uint32_t>(bin >> 2);
    const uint32_t sub = static_cast<uint32_t>(bin & 3);
    return (4u + sub) << (b - 2u);
}

inline int CompSketchHistBinHost(uint32_t c) {
    if (c < 4u) return static_cast<int>(c);
    uint32_t b = 0u;
    uint32_t tmp = c;
    while (tmp >>= 1u) ++b; // 2..31
    const uint32_t sub = (c >> (b - 2u)) & 3u;
    return static_cast<int>((b << 2) | sub);
}

// Pass 1: Scan ONLY the chosen high-cardinality int key column into 32 MiB L2-resident d_sketch.
// Every bucket d_sketch[b] is a 100% mathematically guaranteed upper bound on COUNT(k0, [k1,] str).
__global__ void CompSketchBuildKernel(uint64_t n, DevFixedCol c_sk,
                                      uint32_t *__restrict__ sketch,
                                      uint32_t sketch_mask) {
    uint32_t prev_b = 0xFFFFFFFFu;
    uint32_t prev_c = 0u;
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        uint8_t v = 0u;
        const int64_t val = ReadIntKeyDev(c_sk, static_cast<uint32_t>(i), v);
        const uint32_t b = CompSketchBucketDev(val, v, sketch_mask);
        if (b == prev_b) {
            ++prev_c;
        } else {
            if (prev_c != 0u) atomicAdd(&sketch[prev_b], prev_c);
            prev_b = b;
            prev_c = 1u;
        }
    }
    if (prev_c != 0u) atomicAdd(&sketch[prev_b], prev_c);
}

// 128-bin quarter-log2 histogram on d_sketch (returns both bucket counts and exact row sums per bin).
__global__ void CompSketchHistKernel(const uint32_t *__restrict__ sketch, uint32_t num_buckets,
                                     uint32_t *__restrict__ bin_cnt,
                                     uint64_t *__restrict__ bin_rows) {
    __shared__ uint32_t sh_cnt[kCompSketchHistBins];
    __shared__ uint32_t sh_rows[kCompSketchHistBins]; // sum <= row_count <= 0xFFFFFFFEu
    const uint32_t tx = threadIdx.x;
    if (tx < kCompSketchHistBins) {
        sh_cnt[tx] = 0u;
        sh_rows[tx] = 0u;
    }
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + tx; i < num_buckets; i += gridDim.x * 256u) {
        const uint32_t c = sketch[i];
        if (c != 0u) {
            const uint32_t bin = CompSketchHistBinDev(c);
            atomicAdd(sh_cnt + bin, 1u);
            atomicAdd(sh_rows + bin, c);
        }
    }
    __syncthreads();
    if (tx < kCompSketchHistBins && sh_cnt[tx] != 0u) {
        atomicAdd(bin_cnt + tx, sh_cnt[tx]);
        atomicAdd(reinterpret_cast<U64 *>(bin_rows + tx), static_cast<U64>(sh_rows[tx]));
    }
}

// Pass 2: Prune 94-99% of rows via L2-resident d_sketch[b] < thresh BEFORE reading other cols!
// Spin-free single 64-bit CAS publishes (h2, rid+1) atomically; h2 tag skips 100% of probe-collision HBM reads.
template <uint32_t NumIntKeys, uint32_t SketchKeyIdx>
__global__ void CompSketchPrunedInsertKernel(const uint32_t *__restrict__ row_codes,
                                             uint64_t n, int32_t filter_nonempty,
                                             DevFixedCol c0, DevFixedCol c1,
                                             const uint32_t *__restrict__ sketch,
                                             uint32_t sketch_mask, uint32_t thresh,
                                             CompSketchSlot *__restrict__ table, uint32_t mask,
                                             uint32_t *__restrict__ retry) {
    const DevFixedCol &c_sk = (SketchKeyIdx == 0u) ? c0 : c1;

    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t rid = static_cast<uint32_t>(i);
        uint8_t vsk = 0u;
        const int64_t ksk = ReadIntKeyDev(c_sk, rid, vsk);
        const uint32_t sb = CompSketchBucketDev(ksk, vsk, sketch_mask);
        if (sketch[sb] < thresh) continue;

        const uint32_t scode = row_codes[rid];
        if (filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;

        CompKey k{};
        k.scode = scode;
        if (NumIntKeys == 1u) {
            k.k0 = ksk;
            k.kv = vsk;
        } else if (SketchKeyIdx == 0u) {
            k.k0 = ksk;
            uint8_t v1 = 0u;
            k.k1 = ReadIntKeyDev(c1, rid, v1);
            k.kv = static_cast<uint8_t>(vsk | (v1 << 1));
        } else {
            uint8_t v0 = 0u;
            k.k0 = ReadIntKeyDev(c0, rid, v0);
            k.k1 = ksk;
            k.kv = static_cast<uint8_t>(v0 | (vsk << 1));
        }

        const uint32_t h1 = HashCompKey1(k);
        const uint32_t h2 = HashCompKey2(k);
        const uint64_t my_tag = (static_cast<uint64_t>(h2) << 32) | static_cast<uint64_t>(rid + 1u);

        uint32_t s = h1 & mask;
        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            uint64_t cur = table[s].owner_tag;
            if (cur == 0ULL) {
                const uint64_t old = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(&table[s].owner_tag),
                              static_cast<U64>(0ULL), static_cast<U64>(my_tag)));
                if (old == 0ULL) {
                    atomicAdd(&table[s].count, 1u);
                    done = true;
                    break;
                }
                cur = old;
            }
            if (static_cast<uint32_t>(cur >> 32) == h2) {
                const uint32_t orid = static_cast<uint32_t>(cur) - 1u;
                const uint32_t oscode = row_codes[orid];
                if (oscode == k.scode) {
                    const CompKey ok = LoadCompKeyDev(NumIntKeys, c0, c1, oscode, orid);
                    if (CompKeyEqDev(k, ok)) {
                        atomicAdd(&table[s].count, 1u);
                        done = true;
                        break;
                    }
                }
            }
            s = (s + 1u) & mask;
        }
        if (!done) atomicExch(retry, 1u);
    }
}

__global__ void CompSketchTblHistKernel(const CompSketchSlot *__restrict__ table, uint32_t cap,
                                        uint32_t thresh,
                                        uint32_t *__restrict__ hist,
                                        uint32_t *__restrict__ out_ge_thresh) {
    __shared__ uint32_t sh[32];
    __shared__ uint32_t sh_ge;
    const uint32_t tx = threadIdx.x;
    if (tx < 32u) sh[tx] = 0u;
    if (tx == 0u) sh_ge = 0u;
    __syncthreads();
    uint32_t local_ge = 0u;
    for (uint32_t i = blockIdx.x * 256u + tx; i < cap; i += gridDim.x * 256u) {
        const uint32_t c = table[i].count;
        if (c != 0u) {
            atomicAdd(sh + Log2BinU64(static_cast<uint64_t>(c)), 1u);
            if (c >= thresh) ++local_ge;
        }
    }
    if (local_ge) atomicAdd(&sh_ge, local_ge);
    __syncthreads();
    if (tx < 32u && sh[tx]) atomicAdd(hist + tx, sh[tx]);
    if (tx == 0u && sh_ge) atomicAdd(out_ge_thresh, sh_ge);
}

__global__ void CompSketchTblCountGeKernel(const CompSketchSlot *__restrict__ table, uint32_t cap,
                                           uint32_t thresh, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0u) sh = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].count >= thresh) ++local;
    }
    if (local) atomicAdd(&sh, local);
    __syncthreads();
    if (threadIdx.x == 0u && sh) atomicAdd(out_cnt, sh);
}

__global__ void CompSketchTblCollectCountsKernel(const CompSketchSlot *__restrict__ table,
                                                 uint32_t cap, uint32_t min_cnt,
                                                 uint32_t *__restrict__ out_cnts,
                                                 uint32_t *__restrict__ out_n) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint32_t c = table[i].count;
        if (c < min_cnt) continue;
        const uint32_t pos = atomicAdd(out_n, 1u);
        if (pos < kGroupedAggMaxCands) out_cnts[pos] = c;
    }
}

__global__ void CompSketchTblCollectKernel(const CompSketchSlot *__restrict__ table, uint32_t cap,
                                           uint32_t min_cnt,
                                           const uint32_t *__restrict__ row_codes,
                                           uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                           CompCntCand *__restrict__ out,
                                           uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint32_t c = table[i].count;
        if (c < min_cnt) continue;
        const uint64_t tag = table[i].owner_tag;
        if (tag == 0ULL) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            const uint32_t rid = static_cast<uint32_t>(tag) - 1u;
            const uint32_t scode = row_codes[rid];
            const CompKey k = LoadCompKeyDev(num_int_keys, c0, c1, scode, rid);
            CompCntCand cand{};
            cand.k0 = k.k0;
            cand.k1 = k.k1;
            cand.count = static_cast<uint64_t>(c);
            cand.scode = scode;
            cand.kv = k.kv;
            out[pos] = cand;
        }
    }
}

// --- Fast Path 2A: Inline 64-bit Packed Direct Hash Table (narrow-int, M <= 20M) ---
// Zero HBM pointer chasing on probe collisions or hits: full (v0, k0-base_min, scode) lives inline!
struct CompPackedSlot {
    uint64_t key;   // 0 = empty; else (1ULL<<63) | (v0<<62) | (off30<<32) | scode
    uint32_t count; // exact count (row_count <= 0xFFFFFFFEu)
    uint32_t _pad;
};
static_assert(sizeof(CompPackedSlot) == 16, "CompPackedSlot must be 16 bytes");

template <bool Sparse, bool HasIntKey>
__global__ void CompPackedInsertKernel(const uint32_t *__restrict__ row_codes,
                                       const uint32_t *__restrict__ ne_row_ids,
                                       const uint32_t *__restrict__ ne_codes,
                                       uint64_t n, int32_t filter_nonempty,
                                       DevFixedCol c0, int64_t base_min,
                                       CompPackedSlot *__restrict__ table, uint32_t mask,
                                       uint32_t *__restrict__ retry) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t rid = Sparse ? ne_row_ids[i] : static_cast<uint32_t>(i);
        const uint32_t scode = Sparse ? ne_codes[i] : row_codes[rid];
        if (!Sparse && filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;

        uint64_t pkey = (1ULL << 63) | static_cast<uint64_t>(scode);
        if (HasIntKey) {
            uint8_t v0 = 0u;
            const int64_t k0 = ReadIntKeyDev(c0, rid, v0);
            const uint64_t off =
                v0 ? (static_cast<uint64_t>(k0) - static_cast<uint64_t>(base_min)) : 0ULL;
            pkey |= (static_cast<uint64_t>(v0) << 62) | ((off & 0x3FFFFFFFULL) << 32);
        }

        uint32_t s = MixU64To32(pkey) & mask;
        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            const uint64_t cur = table[s].key;
            if (cur == pkey) {
                atomicAdd(&table[s].count, 1u);
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t old = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(&table[s].key),
                              static_cast<U64>(0ULL), static_cast<U64>(pkey)));
                if (old == 0ULL || old == pkey) {
                    atomicAdd(&table[s].count, 1u);
                    done = true;
                    break;
                }
            }
            s = (s + 1u) & mask;
        }
        if (!done) atomicExch(retry, 1u);
    }
}

__global__ void CompPackedHistKernel(const CompPackedSlot *__restrict__ table, uint32_t cap,
                                     uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[32];
    if (threadIdx.x < 32u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint32_t c = table[i].count;
        if (c != 0u) atomicAdd(sh + Log2BinU64(static_cast<uint64_t>(c)), 1u);
    }
    __syncthreads();
    if (threadIdx.x < 32u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

__global__ void CompPackedCountGeKernel(const CompPackedSlot *__restrict__ table, uint32_t cap,
                                        uint32_t thresh, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0u) sh = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].count >= thresh) ++local;
    }
    if (local) atomicAdd(&sh, local);
    __syncthreads();
    if (threadIdx.x == 0u && sh) atomicAdd(out_cnt, sh);
}

__global__ void CompPackedCollectKernel(const CompPackedSlot *__restrict__ table, uint32_t cap,
                                        uint32_t min_cnt, int32_t has_int_key, int64_t base_min,
                                        CompCntCand *__restrict__ out,
                                        uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint32_t c = table[i].count;
        if (c < min_cnt) continue;
        const uint64_t pkey = table[i].key;
        if (pkey == 0ULL) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            CompCntCand cand{};
            cand.scode = static_cast<uint32_t>(pkey & 0xFFFFFFFFULL);
            cand.count = static_cast<uint64_t>(c);
            if (has_int_key) {
                const uint8_t v0 = static_cast<uint8_t>((pkey >> 62) & 1ULL);
                const uint64_t off = (pkey >> 32) & 0x3FFFFFFFULL;
                cand.k0 = v0 ? static_cast<int64_t>(static_cast<uint64_t>(base_min) + off) : 0LL;
                cand.kv = v0;
            }
            out[pos] = cand;
        }
    }
}

static int EmitCompCntCandsTopN(const GpuVarcharDictCol &scol, uint32_t num_int_keys,
                                unsigned window, std::vector<CompCntCand> &cands,
                                GpuScratchArena &sc, ResCompStrEmitFn emit, void *user_ctx) {
    const uint32_t cand_cnt = static_cast<uint32_t>(cands.size());
    if (cand_cnt == 0u) return 0;

    std::sort(cands.begin(), cands.end(), [](const CompCntCand &a, const CompCntCand &b) {
        return a.count > b.count;
    });
    const uint64_t cutoff = (cand_cnt > window) ? cands[window - 1u].count : 0ULL;
    uint32_t fetch_n = 0u;
    while (fetch_n < cand_cnt && (fetch_n < window || cands[fetch_n].count == cutoff)) {
        ++fetch_n;
        if (fetch_n >= 4096u && fetch_n >= window) break;
    }

    std::vector<uint32_t> codes(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) codes[i] = cands[i].scode;
    std::vector<std::vector<uint8_t>> strs;
    std::vector<bool> nulls;
    if (!FetchDictStringsBatch(scol, codes, strs, nulls, sc)) return -1;

    std::vector<uint32_t> order(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t ia, uint32_t ib) {
        const auto &a = cands[ia];
        const auto &b = cands[ib];
        if (a.count != b.count) return a.count > b.count;
        if (num_int_keys >= 1u) {
            const bool va = (a.kv & 1u) != 0u, vb = (b.kv & 1u) != 0u;
            if (va != vb) return va;
            if (va && a.k0 != b.k0) return a.k0 < b.k0;
        }
        if (num_int_keys >= 2u) {
            const bool va = (a.kv & 2u) != 0u, vb = (b.kv & 2u) != 0u;
            if (va != vb) return va;
            if (va && a.k1 != b.k1) return a.k1 < b.k1;
        }
        if (nulls[ia] != nulls[ib]) return !nulls[ia];
        return strs[ia] < strs[ib];
    });

    const unsigned take = std::min<unsigned>(window, fetch_n);
    for (unsigned i = 0u; i < take; ++i) {
        const uint32_t idx = order[i];
        const auto &c = cands[idx];
        if (emit(user_ctx, c.k0, c.k1, c.kv,
                 strs[idx].empty() ? nullptr : strs[idx].data(),
                 static_cast<uint32_t>(strs[idx].size()),
                 nulls[idx] ? 1 : 0, c.count) != 0)
            return -1;
    }
    return 0;
}

// ============================================================================
// 2. ResStrDistinctGroupAgg (VARCHAR / composite grouped COUNT(DISTINCT int64))
// ============================================================================
struct StrDistGrpSlot {
    uint32_t owner_row_plus1; // 0 = empty; else rid + 1u
    uint32_t _pad;
    uint64_t distinct_cnt;
};
static_assert(sizeof(StrDistGrpSlot) == 16, "StrDistGrpSlot must be 16 bytes");

struct StrDistCand {
    int64_t ikey;
    uint64_t distinct_cnt;
    uint32_t scode;
    int32_t ikey_is_null;
};

__device__ __forceinline__ uint32_t HashDistTriple(int64_t dval, int64_t ikey,
                                                   uint32_t scode, uint8_t iv) {
    uint64_t h = static_cast<uint64_t>(dval) ^ 0x9E3779B97F4A7C15ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    uint64_t y = static_cast<uint64_t>(ikey) ^
                 (static_cast<uint64_t>(scode) << 32) ^
                 (static_cast<uint64_t>(iv) * 0xD6E8FEB86659FD93ULL);
    y ^= y >> 27;
    y *= 0x94D049BB133111EBULL;
    h = (h ^ y) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(h ^ (h >> 31));
}

// Fast Path A: single VARCHAR key (int_key_col_idx == kNoCol) -> dense group array d_group_dist[U + 2]!
// Bit 31 (0x80000000u) marks "group exists" for all-NULL distinct groups; bits 0..30 hold exact count.
template <bool Sparse>
__global__ void StrDistDenseKernel(const uint32_t *__restrict__ row_codes,
                                   const uint32_t *__restrict__ ne_row_ids,
                                   const uint32_t *__restrict__ ne_codes,
                                   uint64_t n, uint32_t num_unique, int32_t filter_nonempty,
                                   DevFixedCol dcol,
                                   uint32_t *__restrict__ seen_owners, uint32_t dmask,
                                   uint32_t *__restrict__ group_dist,
                                   uint32_t *__restrict__ retry) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t rid = Sparse ? ne_row_ids[i] : static_cast<uint32_t>(i);
        const uint32_t scode = Sparse ? ne_codes[i] : row_codes[rid];
        if (!Sparse && filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;

        const uint32_t gslot = (scode == 0xFFFFFFFFu) ? (num_unique + 1u) : scode;
        if (dcol.valid && !dcol.valid[rid]) {
            if ((group_dist[gslot] & 0x80000000u) == 0u) {
                atomicOr(&group_dist[gslot], 0x80000000u);
            }
            continue;
        }
        const int64_t dval = ReadFixedValDev(dcol.data, dcol.width, static_cast<uint64_t>(rid));
        uint32_t s = MixPairHash1(dval, static_cast<int64_t>(scode), 1u) & dmask;
        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            uint32_t cur = seen_owners[s];
            if (cur == 0u) {
                const uint32_t old = atomicCAS(&seen_owners[s], 0u, rid + 1u);
                if (old == 0u) {
                    atomicAdd(&group_dist[gslot], 1u);
                    done = true;
                    break;
                }
                cur = old;
            }
            const uint32_t orid = cur - 1u;
            if (row_codes[orid] == scode &&
                ReadFixedValDev(dcol.data, dcol.width, static_cast<uint64_t>(orid)) == dval) {
                done = true;
                break;
            }
            s = (s + 1u) & dmask;
        }
        if (!done) atomicExch(retry, 1u);
    }
}

// Dense histogram: 33 bins. bin 0 => cnt == 0 (raw == 0x80000000u); bin b (1..32) => [2^(b-1), 2^b - 1].
__global__ void StrDistDenseHistKernel(const uint32_t *__restrict__ group_dist, uint32_t num_slots,
                                       uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[33];
    if (threadIdx.x < 33u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < num_slots; i += gridDim.x * 256u) {
        const uint32_t raw = group_dist[i];
        if (raw == 0u) continue;
        const uint32_t cnt = raw & 0x7FFFFFFFu;
        const uint32_t bin = (cnt == 0u) ? 0u : (1u + Log2BinU64(static_cast<uint64_t>(cnt)));
        atomicAdd(sh + bin, 1u);
    }
    __syncthreads();
    if (threadIdx.x < 33u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

__global__ void StrDistDenseCountGeKernel(const uint32_t *__restrict__ group_dist, uint32_t num_slots,
                                          uint64_t thresh, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0u) sh = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < num_slots; i += gridDim.x * 256u) {
        const uint32_t raw = group_dist[i];
        if (raw == 0u) continue;
        if (static_cast<uint64_t>(raw & 0x7FFFFFFFu) >= thresh) ++local;
    }
    if (local) atomicAdd(&sh, local);
    __syncthreads();
    if (threadIdx.x == 0u && sh) atomicAdd(out_cnt, sh);
}

__global__ void StrDistDenseCollectKernel(const uint32_t *__restrict__ group_dist, uint32_t num_slots,
                                          uint32_t num_unique, uint64_t min_cnt,
                                          StrDistCand *__restrict__ out,
                                          uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < num_slots; i += gridDim.x * 256u) {
        const uint32_t raw = group_dist[i];
        if (raw == 0u) continue;
        const uint64_t cnt = static_cast<uint64_t>(raw & 0x7FFFFFFFu);
        if (cnt < min_cnt) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            StrDistCand cand{};
            cand.ikey = 0LL;
            cand.distinct_cnt = cnt;
            cand.scode = (i == num_unique + 1u) ? 0xFFFFFFFFu : i;
            cand.ikey_is_null = 0;
            out[pos] = cand;
        }
    }
}

// Fast Path B: (int_key, str_key) -> dedup triples in seen_owners + group counts in gtable!
__device__ __forceinline__ void StrDistInsertGroupSlotDev(
    uint32_t rid, uint32_t scode, int64_t ikey, uint8_t iv, uint64_t add_val,
    const uint32_t *__restrict__ row_codes, const DevFixedCol &icol,
    StrDistGrpSlot *__restrict__ gtable, uint32_t gmask, uint32_t *__restrict__ retry) {
    uint32_t gs = MixPairHash1(ikey, static_cast<int64_t>(scode), iv) & gmask;
    bool gdone = false;
    for (uint32_t gp = 0u; gp < kGroupedAggMaxProbe; ++gp) {
        uint32_t gcur = gtable[gs].owner_row_plus1;
        if (gcur == 0u) {
            const uint32_t gold = atomicCAS(&gtable[gs].owner_row_plus1, 0u, rid + 1u);
            if (gold == 0u) {
                if (add_val) atomicAdd(reinterpret_cast<U64 *>(&gtable[gs].distinct_cnt), static_cast<U64>(add_val));
                gdone = true;
                break;
            }
            gcur = gold;
        }
        const uint32_t gorid = gcur - 1u;
        if (row_codes[gorid] == scode) {
            uint8_t oiv = 0u;
            const int64_t oikey = ReadIntKeyDev(icol, gorid, oiv);
            if (oiv == iv && oikey == ikey) {
                if (add_val) atomicAdd(reinterpret_cast<U64 *>(&gtable[gs].distinct_cnt), static_cast<U64>(add_val));
                gdone = true;
                break;
            }
        }
        gs = (gs + 1u) & gmask;
    }
    if (!gdone) atomicExch(retry, 1u);
}

template <bool Sparse>
__global__ void StrDistPairKernel(const uint32_t *__restrict__ row_codes,
                                  const uint32_t *__restrict__ ne_row_ids,
                                  const uint32_t *__restrict__ ne_codes,
                                  uint64_t n, int32_t filter_nonempty,
                                  DevFixedCol icol, DevFixedCol dcol,
                                  uint32_t *__restrict__ seen_owners, uint32_t dmask,
                                  StrDistGrpSlot *__restrict__ gtable, uint32_t gmask,
                                  uint32_t *__restrict__ retry) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t rid = Sparse ? ne_row_ids[i] : static_cast<uint32_t>(i);
        const uint32_t scode = Sparse ? ne_codes[i] : row_codes[rid];
        if (!Sparse && filter_nonempty && (scode == 0u || scode == 0xFFFFFFFFu)) continue;

        uint8_t iv = 0u;
        const int64_t ikey = ReadIntKeyDev(icol, rid, iv);
        if (dcol.valid && !dcol.valid[rid]) {
            StrDistInsertGroupSlotDev(rid, scode, ikey, iv, 0ULL, row_codes, icol, gtable, gmask, retry);
            continue;
        }
        const int64_t dval = ReadFixedValDev(dcol.data, dcol.width, static_cast<uint64_t>(rid));
        uint32_t s = HashDistTriple(dval, ikey, scode, iv) & dmask;
        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            uint32_t cur = seen_owners[s];
            if (cur == 0u) {
                const uint32_t old = atomicCAS(&seen_owners[s], 0u, rid + 1u);
                if (old == 0u) {
                    StrDistInsertGroupSlotDev(rid, scode, ikey, iv, 1ULL, row_codes, icol, gtable, gmask, retry);
                    done = true;
                    break;
                }
                cur = old;
            }
            const uint32_t orid = cur - 1u;
            if (row_codes[orid] == scode &&
                ReadFixedValDev(dcol.data, dcol.width, static_cast<uint64_t>(orid)) == dval) {
                uint8_t oiv = 0u;
                const int64_t oikey = ReadIntKeyDev(icol, orid, oiv);
                if (oiv == iv && oikey == ikey) {
                    done = true;
                    break;
                }
            }
            s = (s + 1u) & dmask;
        }
        if (!done) atomicExch(retry, 1u);
    }
}

// 65-bin histogram for StrDistGrpSlot: bin 0 => cnt == 0; bin b (1..64) => [2^(b-1), 2^b - 1].
__global__ void StrDistPairHistKernel(const StrDistGrpSlot *__restrict__ gtable, uint32_t gcap,
                                      uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[65];
    if (threadIdx.x < 65u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        if (gtable[i].owner_row_plus1 == 0u) continue;
        const uint64_t cnt = gtable[i].distinct_cnt;
        const uint32_t bin = (cnt == 0ULL) ? 0u : (1u + Log2BinU64(cnt));
        atomicAdd(sh + bin, 1u);
    }
    __syncthreads();
    if (threadIdx.x < 65u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

__global__ void StrDistPairCountGeKernel(const StrDistGrpSlot *__restrict__ gtable, uint32_t gcap,
                                         uint64_t thresh, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0u) sh = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        if (gtable[i].owner_row_plus1 != 0u && gtable[i].distinct_cnt >= thresh) ++local;
    }
    if (local) atomicAdd(&sh, local);
    __syncthreads();
    if (threadIdx.x == 0u && sh) atomicAdd(out_cnt, sh);
}

__global__ void StrDistPairCollectKernel(const StrDistGrpSlot *__restrict__ gtable, uint32_t gcap,
                                         uint64_t min_cnt,
                                         const uint32_t *__restrict__ row_codes, DevFixedCol icol,
                                         StrDistCand *__restrict__ out,
                                         uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        const uint32_t own = gtable[i].owner_row_plus1;
        if (!own) continue;
        const uint64_t cnt = gtable[i].distinct_cnt;
        if (cnt < min_cnt) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            const uint32_t rid = own - 1u;
            uint8_t iv = 0u;
            const int64_t ikey = ReadIntKeyDev(icol, rid, iv);
            StrDistCand cand{};
            cand.ikey = ikey;
            cand.distinct_cnt = cnt;
            cand.scode = row_codes[rid];
            cand.ikey_is_null = (iv == 0u) ? 1 : 0;
            out[pos] = cand;
        }
    }
}

// ============================================================================
// 3. ResContainsGroupedAgg (substring-filtered grouped aggregation)
// ============================================================================
struct ContainsGrpSlot {
    uint32_t key_enc;         // 0 = empty; 1 = "" (code 0); 2 = NULL (0xFFFFFFFF); else code + 2u
    uint32_t _pad;
    uint64_t count;
    uint64_t distinct_cnt;
    uint64_t min0_pfx;        // initialized to UINT64_MAX
    uint64_t min1_pfx;        // initialized to UINT64_MAX
    uint32_t min0_code_plus1; // 0 = unset/NULL; 1 = "" (code 0); else code + 1u
    uint32_t min1_code_plus1; // 0 = unset/NULL; 1 = "" (code 0); else code + 1u
};
static_assert(sizeof(ContainsGrpSlot) == 48, "ContainsGrpSlot must be 48 bytes");

struct ContainsGrpCand {
    uint32_t key_enc;
    uint32_t min0_cp1;
    uint32_t min1_cp1;
    uint32_t _pad;
    uint64_t count;
    uint64_t distinct_cnt;
};

__device__ __forceinline__ uint32_t EncodeKeyCodeDev(uint32_t code) {
    if (code == 0u) return 1u;
    if (code == 0xFFFFFFFFu) return 2u;
    return code + 2u;
}

__device__ __forceinline__ bool DictCodeLessDev(const DevDictBytes &d, uint32_t encA, uint32_t encB) {
    if (encA == encB) return false;
    if (encA == 1u) return true;  // "" < any non-empty string
    if (encB == 1u) return false; // non-empty string is NOT < ""
    const uint32_t cA = encA - 1u;
    const uint32_t cB = encB - 1u;
    return BytesCmpUnaligned(d.bytes + d.off[cA], d.len[cA], d.bytes + d.off[cB], d.len[cB]) < 0;
}

// Lock-free, prefix-guarded, exact MIN(VARCHAR) update on COL_VARCHAR_DICT.
// Ignores NULL (0xFFFFFFFFu); includes "" (code == 0u => enc = 1u, pfx = 0ULL).
__device__ __forceinline__ void UpdateDictMinDev(const DevDictBytes &d, uint32_t mcode,
                                                 uint64_t *pfx_addr, uint32_t *code_p1_addr) {
    if (mcode == 0xFFFFFFFFu) return;
    const uint32_t my_enc = mcode + 1u;
    uint64_t my_pfx = 0ULL;
    if (mcode != 0u) {
        const uint32_t off = d.off[mcode];
        const uint32_t len = d.len[mcode];
        my_pfx = LoadBigEndianPrefix64(d.bytes, off, off + len);
    }
    // Monotonicity fast prune: *pfx_addr only ever decreases, so cached < my_pfx guarantees true < my_pfx.
    if (my_pfx > *pfx_addr) return;
    const uint64_t prev_pfx = atomicMin(reinterpret_cast<U64 *>(pfx_addr), static_cast<U64>(my_pfx));
    if (my_pfx > prev_pfx) return;

    // Progress-guaranteed lock-free CAS loop (each failed CAS strictly decreases *code_p1_addr).
    uint32_t old = atomicCAS(code_p1_addr, 0u, my_enc);
    while (old != 0u && DictCodeLessDev(d, my_enc, old)) {
        const uint32_t prev = atomicCAS(code_p1_addr, old, my_enc);
        if (prev == old) break;
        old = prev;
    }
}

__global__ void MarkActiveCodesKernel(const uint32_t *__restrict__ ne_row_ids, uint32_t ne_rows,
                                      const uint32_t *__restrict__ like_codes, uint32_t num_unique,
                                      uint32_t *__restrict__ active_bits) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < ne_rows; i += gridDim.x * 256u) {
        const uint32_t rid = ne_row_ids[i];
        const uint32_t c = like_codes[rid];
        if (c >= 1u && c <= num_unique) {
            const uint32_t w = c >> 5;
            const uint32_t m = 1u << (c & 31u);
            if ((active_bits[w] & m) == 0u) {
                atomicOr(&active_bits[w], m);
            }
        }
    }
}

// Evaluates DictContains256 on dict entries 1..num_unique (optionally gated by active_bits).
// Each block of 256 threads owns 8 output bitmask words (wave32/wave64 safe via shared memory).
template <bool UseActive>
__global__ void ActiveDictContainsKernel(DevDictBytes d,
                                         const uint32_t *__restrict__ active_bits,
                                         uint32_t *__restrict__ out_bits, uint32_t nw,
                                         const uint8_t *__restrict__ pat,
                                         const uint8_t *__restrict__ shift256,
                                         int pat_len) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint32_t s_act[8];
    __shared__ uint32_t s_out[8];

    const uint32_t tx = threadIdx.x;
    s_shift[tx] = shift256[tx];
    if (tx < 64u) s_pat[tx] = pat[tx];
    if (tx < 8u) {
        const uint32_t widx = blockIdx.x * 8u + tx;
        s_act[tx] = (UseActive && widx < nw) ? active_bits[widx] : 0xFFFFFFFFu;
        s_out[tx] = 0u;
    }
    __syncthreads();

    const uint32_t u = blockIdx.x * 256u + tx;
    if (u >= 1u && u <= d.num_unique) {
        const bool is_act = !UseActive || (((s_act[tx >> 5] >> (tx & 31u)) & 1u) != 0u);
        if (is_act) {
            if (DictContains256(d.bytes, d.off[u], d.len[u], s_pat, s_shift, pat_len) != 0u) {
                atomicOr(&s_out[tx >> 5], 1u << (tx & 31u));
            }
        }
    }
    __syncthreads();

    if (tx < 8u) {
        const uint32_t widx = blockIdx.x * 8u + tx;
        if (widx < nw) out_bits[widx] = s_out[tx];
    }
}

// Block-aggregated compaction of surviving row_ids after like1 (and optional key <> '').
// Block-uniform grid-stride loop guarantees __syncthreads() is never divergent.
template <bool Sparse>
__global__ void CompactLike1Kernel(const uint32_t *__restrict__ key_codes,
                                   const uint32_t *__restrict__ ne_row_ids,
                                   uint64_t n, int32_t filter_key_nonempty,
                                   const uint32_t *__restrict__ like1_codes,
                                   uint32_t like1_num_unique,
                                   const uint32_t *__restrict__ match1_bits,
                                   int32_t like1_negate,
                                   uint32_t *__restrict__ surv_rids, uint32_t max_surv,
                                   uint32_t *__restrict__ surv_cnt) {
    __shared__ uint32_t s_rids[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;

    const uint32_t tx = threadIdx.x;
    for (uint64_t base = uint64_t(blockIdx.x) * 256ULL; base < n;
         base += uint64_t(gridDim.x) * 256ULL) {
        if (tx == 0u) s_cnt = 0u;
        __syncthreads();

        const uint64_t idx = base + tx;
        bool match = false;
        uint32_t rid = 0u;
        if (idx < n) {
            rid = Sparse ? ne_row_ids[idx] : static_cast<uint32_t>(idx);
            bool key_ok = true;
            if (!Sparse && filter_key_nonempty) {
                const uint32_t kc = key_codes[rid];
                if (kc == 0u || kc == 0xFFFFFFFFu) key_ok = false;
            }
            if (key_ok) {
                const uint32_t c1 = like1_codes[rid];
                if (c1 == 0xFFFFFFFFu) {
                    match = false; // SQL NULL never matches LIKE or NOT LIKE
                } else if (c1 == 0u) {
                    match = (like1_negate != 0); // "" never contains non-empty literal
                } else if (c1 <= like1_num_unique) {
                    const uint32_t hit = (match1_bits[c1 >> 5] >> (c1 & 31u)) & 1u;
                    match = like1_negate ? (hit == 0u) : (hit != 0u);
                }
            }
        }
        if (match) {
            const uint32_t lpos = atomicAdd(&s_cnt, 1u);
            s_rids[lpos] = rid;
        }
        __syncthreads();

        if (tx == 0u && s_cnt > 0u) {
            s_base = atomicAdd(surv_cnt, s_cnt);
        }
        __syncthreads();

        if (tx < s_cnt) {
            const uint32_t gpos = s_base + tx;
            if (gpos < max_surv) surv_rids[gpos] = s_rids[tx];
        }
        __syncthreads();
    }
}

__global__ void FilterLike2CompactKernel(const uint32_t *__restrict__ in_rids, uint32_t in_cnt,
                                         const uint32_t *__restrict__ like2_codes,
                                         DevDictBytes d2,
                                         const uint8_t *__restrict__ pat2,
                                         const uint8_t *__restrict__ shift2,
                                         int pat2_len, int32_t like2_negate,
                                         uint32_t *__restrict__ out_rids, uint32_t max_out,
                                         uint32_t *__restrict__ out_cnt) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint32_t s_rids[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;

    const uint32_t tx = threadIdx.x;
    s_shift[tx] = shift2[tx];
    if (tx < 64u) s_pat[tx] = pat2[tx];
    __syncthreads();

    for (uint32_t base = blockIdx.x * 256u; base < in_cnt; base += gridDim.x * 256u) {
        if (tx == 0u) s_cnt = 0u;
        __syncthreads();

        const uint32_t idx = base + tx;
        bool match = false;
        uint32_t rid = 0u;
        if (idx < in_cnt) {
            rid = in_rids[idx];
            const uint32_t c2 = like2_codes[rid];
            if (c2 == 0xFFFFFFFFu) {
                match = false;
            } else if (c2 == 0u) {
                match = (like2_negate != 0);
            } else if (c2 <= d2.num_unique) {
                const uint32_t hit = DictContains256(d2.bytes, d2.off[c2], d2.len[c2],
                                                     s_pat, s_shift, pat2_len);
                match = like2_negate ? (hit == 0u) : (hit != 0u);
            }
        }
        if (match) {
            const uint32_t lpos = atomicAdd(&s_cnt, 1u);
            s_rids[lpos] = rid;
        }
        __syncthreads();

        if (tx == 0u && s_cnt > 0u) {
            s_base = atomicAdd(out_cnt, s_cnt);
        }
        __syncthreads();

        if (tx < s_cnt) {
            const uint32_t gpos = s_base + tx;
            if (gpos < max_out) out_rids[gpos] = s_rids[tx];
        }
        __syncthreads();
    }
}

__global__ void InitContainsGrpKernel(ContainsGrpSlot *__restrict__ grp, uint32_t gcap) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        grp[i].key_enc = 0u;
        grp[i]._pad = 0u;
        grp[i].count = 0ULL;
        grp[i].distinct_cnt = 0ULL;
        grp[i].min0_pfx = UINT64_MAX;
        grp[i].min1_pfx = UINT64_MAX;
        grp[i].min0_code_plus1 = 0u;
        grp[i].min1_code_plus1 = 0u;
    }
}

__global__ void ContainsGrpInsertKernel(const uint32_t *__restrict__ surv_rids, uint32_t s_cnt,
                                        const uint32_t *__restrict__ key_codes,
                                        int32_t has_min0, const uint32_t *__restrict__ min0_codes, DevDictBytes d_min0,
                                        int32_t has_min1, const uint32_t *__restrict__ min1_codes, DevDictBytes d_min1,
                                        int32_t record_gslot, uint32_t *__restrict__ surv_gslot,
                                        ContainsGrpSlot *__restrict__ grp, uint32_t gmask,
                                        uint32_t *__restrict__ retry) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < s_cnt; i += gridDim.x * 256u) {
        const uint32_t rid = surv_rids[i];
        const uint32_t kcode = key_codes[rid];
        const uint32_t kenc = EncodeKeyCodeDev(kcode);

        uint32_t s = MixU64To32(static_cast<uint64_t>(kenc)) & gmask;
        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            uint32_t cur = grp[s].key_enc;
            if (cur == kenc) {
                done = true;
                break;
            }
            if (cur == 0u) {
                const uint32_t old = atomicCAS(&grp[s].key_enc, 0u, kenc);
                if (old == 0u || old == kenc) {
                    done = true;
                    break;
                }
            }
            s = (s + 1u) & gmask;
        }
        if (!done) {
            if (record_gslot) surv_gslot[i] = 0xFFFFFFFFu;
            atomicExch(retry, 1u);
            continue;
        }
        if (record_gslot) surv_gslot[i] = s;
        atomicAdd(reinterpret_cast<U64 *>(&grp[s].count), 1ULL);
        if (has_min0) {
            UpdateDictMinDev(d_min0, min0_codes[rid], &grp[s].min0_pfx, &grp[s].min0_code_plus1);
        }
        if (has_min1) {
            UpdateDictMinDev(d_min1, min1_codes[rid], &grp[s].min1_pfx, &grp[s].min1_code_plus1);
        }
    }
}

__global__ void ContainsGrpDistinctKernel(const uint32_t *__restrict__ surv_rids,
                                          const uint32_t *__restrict__ surv_gslot,
                                          uint32_t s_cnt, DevFixedCol dcol,
                                          uint32_t *__restrict__ dist_owners, uint32_t dmask,
                                          ContainsGrpSlot *__restrict__ grp,
                                          uint32_t *__restrict__ retry) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < s_cnt; i += gridDim.x * 256u) {
        const uint32_t gslot = surv_gslot[i];
        if (gslot == 0xFFFFFFFFu) continue;
        const uint32_t rid = surv_rids[i];
        if (dcol.valid && !dcol.valid[rid]) continue;
        const int64_t dval = ReadFixedValDev(dcol.data, dcol.width, static_cast<uint64_t>(rid));

        uint32_t s = MixPairHash1(dval, static_cast<int64_t>(gslot), 3u) & dmask;
        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            uint32_t cur = dist_owners[s];
            if (cur == 0u) {
                const uint32_t old = atomicCAS(&dist_owners[s], 0u, i + 1u);
                if (old == 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(&grp[gslot].distinct_cnt), 1ULL);
                    done = true;
                    break;
                }
                cur = old;
            }
            const uint32_t o = cur - 1u;
            if (surv_gslot[o] == gslot &&
                ReadFixedValDev(dcol.data, dcol.width, static_cast<uint64_t>(surv_rids[o])) == dval) {
                done = true;
                break;
            }
            s = (s + 1u) & dmask;
        }
        if (!done) atomicExch(retry, 1u);
    }
}

__global__ void ContainsGrpHistKernel(const ContainsGrpSlot *__restrict__ grp, uint32_t gcap,
                                      uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        const uint64_t c = grp[i].count;
        if (c > 0ULL) {
            atomicAdd(sh + Log2BinU64(c), 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

__global__ void ContainsGrpCountGeKernel(const ContainsGrpSlot *__restrict__ grp, uint32_t gcap,
                                         uint64_t thresh, uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0u) sh = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        if (grp[i].count >= thresh) ++local;
    }
    if (local) atomicAdd(&sh, local);
    __syncthreads();
    if (threadIdx.x == 0u && sh) atomicAdd(out_cnt, sh);
}

__global__ void ContainsGrpCollectKernel(const ContainsGrpSlot *__restrict__ grp, uint32_t gcap,
                                         uint64_t min_cnt,
                                         ContainsGrpCand *__restrict__ out,
                                         uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        const uint64_t c = grp[i].count;
        if (c < min_cnt) continue;
        const uint32_t kenc = grp[i].key_enc;
        if (!kenc) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            ContainsGrpCand cand{};
            cand.key_enc = kenc;
            cand.min0_cp1 = grp[i].min0_code_plus1;
            cand.min1_cp1 = grp[i].min1_code_plus1;
            cand.count = c;
            cand.distinct_cnt = grp[i].distinct_cnt;
            out[pos] = cand;
        }
    }
}

// ============================================================================
// 4. Native Compressed VARCHAR + Flexible String Grouped Agg Kernels & Helpers
//    (COL_VARCHAR_NATIVE_COMP & mixed COL_VARCHAR_DICT + COL_FIXED / COL_FIXED_COMP)
// ============================================================================
struct FlexTile {
    uint32_t seg_idx;
    uint32_t row_off;
    uint32_t count;
};

struct FlexGroupSlot {
    uint64_t packed; // 0 = empty; else (uint64_t(h32) << 32) | uint64_t(row_id + 1u)
    uint64_t count;
};

struct FlexCompCand {
    uint32_t row_id;
    uint8_t ivmask;
    uint8_t _pad[3];
    int64_t k0;
    int64_t k1;
    uint64_t count;
};

struct FlexStrDistCand {
    uint32_t row_id;
    int32_t ikey_is_null;
    int64_t ikey;
    uint64_t distinct_cnt;
};

struct FlexContainsCand {
    uint32_t slot;
    uint32_t row_id;
    uint64_t count;
    uint64_t distinct_cnt;
};

struct FlexMinPair {
    uint32_t win_idx;
    uint32_t row_id;
};

__device__ __forceinline__ uint64_t MixCompFlexHash(uint32_t num_int_keys, int64_t k0, int64_t k1,
                                                    uint8_t ivm, uint64_t sh, uint8_t snull) {
    uint64_t h = sh ^ (static_cast<uint64_t>(snull) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(ivm) * 0xD6E8FEB86659FD93ULL);
    if (num_int_keys >= 1u) {
        h ^= static_cast<uint64_t>(k0) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 30u;
    }
    if (num_int_keys >= 2u) {
        h ^= static_cast<uint64_t>(k1) * 0x94D049BB133111EBULL;
        h ^= h >> 27u;
    }
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31u;
    return h ? h : 1ULL;
}

__device__ __forceinline__ uint32_t FlexBloomBit1(uint64_t h) {
    return static_cast<uint32_t>((h >> 22u) & 63ULL);
}

__device__ __forceinline__ uint32_t FlexBloomBit2(uint64_t h) {
    return static_cast<uint32_t>((h >> 28u) & 63ULL);
}

__device__ __forceinline__ bool FlexCompKeysEqDev(const VNativeColView &vn,
                                                  uint32_t num_int_keys,
                                                  const DevFixedCol &c0, const DevFixedCol &c1,
                                                  uint32_t r_a, int64_t k0_b, int64_t k1_b,
                                                  uint8_t ivm_b,
                                                  const VarcharNativeRowSpan &sp_b,
                                                  const uint64_t *sym_b, const uint8_t *slen_b) {
    uint8_t ivm_a = 0u;
    if (num_int_keys >= 1u) {
        uint8_t v0 = 0u;
        const int64_t a0 = ReadIntKeyDev(c0, r_a, v0);
        if (v0 != (ivm_b & 1u)) return false;
        if (v0 && a0 != k0_b) return false;
        ivm_a |= v0;
    }
    if (num_int_keys >= 2u) {
        uint8_t v1 = 0u;
        const int64_t a1 = ReadIntKeyDev(c1, r_a, v1);
        if (v1 != ((ivm_b >> 1u) & 1u)) return false;
        if (v1 && a1 != k1_b) return false;
        ivm_a |= static_cast<uint8_t>(v1 << 1u);
    }
    (void)ivm_a;
    const uint64_t *sym_a = nullptr;
    const uint8_t *slen_a = nullptr;
    const VarcharNativeRowSpan sp_a = ReadVNativeAbsRowDev(vn, r_a, sym_a, slen_a);
    return VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
}

__global__ void FlexStrMeasureLensKernel(FlexStrColDev col, const uint32_t *__restrict__ rids,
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

__global__ void FlexStrCopyBytesKernel(FlexStrColDev col, const uint32_t *__restrict__ rids,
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

static bool FetchFlexStringsByRowIds(const FlexStrColDev &col, const std::vector<uint32_t> &rids,
                                     hipStream_t stream,
                                     std::vector<std::vector<uint8_t>> &out_strs,
                                     std::vector<bool> &out_nulls) {
    const uint32_t n = static_cast<uint32_t>(rids.size());
    out_strs.assign(n, {});
    out_nulls.assign(n, false);
    if (n == 0u) return true;

    struct LocalDevBuf {
        void *ptr = nullptr;
        ~LocalDevBuf() {
            if (ptr) (void)hipFree(ptr);
        }
    };
    const size_t meta_bytes =
        Align256(size_t(n) * sizeof(uint32_t)) * 3u + Align256(size_t(n) * sizeof(uint8_t));
    LocalDevBuf meta_buf;
    if (hipMalloc(&meta_buf.ptr, meta_bytes) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    BumpAlloc ba(static_cast<uint8_t *>(meta_buf.ptr), meta_bytes);
    uint32_t *d_rids = ba.Alloc<uint32_t>(n);
    uint32_t *d_lens = ba.Alloc<uint32_t>(n);
    uint32_t *d_offs = ba.Alloc<uint32_t>(n);
    uint8_t *d_nulls = ba.Alloc<uint8_t>(n);
    if (!d_rids || !d_lens || !d_offs || !d_nulls) return false;

    if (hipMemcpyAsync(d_rids, rids.data(), size_t(n) * sizeof(uint32_t), hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        return false;
    }
    const unsigned blks = (n + 255u) / 256u;
    FlexStrMeasureLensKernel<<<blks, 256, 0, stream>>>(col, d_rids, n, d_lens, d_nulls);
    std::vector<uint32_t> h_lens(n, 0u);
    std::vector<uint8_t> h_nulls(n, 0u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_lens.data(), d_lens, size_t(n) * sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipMemcpyAsync(h_nulls.data(), d_nulls, size_t(n), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }

    std::vector<uint32_t> h_offs(n, 0u);
    uint64_t total_b = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        out_nulls[i] = (h_nulls[i] != 0u);
        h_offs[i] = static_cast<uint32_t>(total_b);
        if (!out_nulls[i]) total_b += static_cast<uint64_t>(h_lens[i]);
    }
    if (total_b > (1ULL << 30)) return false;
    if (total_b == 0ULL) return true;

    LocalDevBuf pay_buf;
    if (hipMalloc(&pay_buf.ptr, static_cast<size_t>(total_b)) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (hipMemcpyAsync(d_offs, h_offs.data(), size_t(n) * sizeof(uint32_t), hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        return false;
    }
    FlexStrCopyBytesKernel<<<blks, 256, 0, stream>>>(
        col, d_rids, d_offs, n, static_cast<uint8_t *>(pay_buf.ptr));
    std::vector<uint8_t> h_flat(static_cast<size_t>(total_b));
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_flat.data(), pay_buf.ptr, static_cast<size_t>(total_b),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        if (!out_nulls[i] && h_lens[i] > 0u) {
            out_strs[i].assign(h_flat.begin() + h_offs[i], h_flat.begin() + h_offs[i] + h_lens[i]);
        }
    }
    return true;
}

__global__ void NativeCompSeedKernel(VNativeColView vn, uint32_t sample_n, int filter_nonempty,
                                     uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                     uint32_t max_seeds, uint32_t *__restrict__ out_rids,
                                     uint64_t *__restrict__ out_hashes,
                                     uint32_t *__restrict__ out_num) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t got = 0u;
    for (uint32_t r = 0u; r < sample_n && got < max_seeds; ++r) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVNativeAbsRowDev(vn, r, sym, slen);
        if (filter_nonempty && (sp.is_null || sp.len == 0u)) continue;
        int64_t k0 = 0LL, k1 = 0LL;
        uint8_t ivm = 0u;
        if (num_int_keys >= 1u) {
            uint8_t v0 = 0u;
            k0 = ReadIntKeyDev(c0, r, v0);
            ivm |= v0;
        }
        if (num_int_keys >= 2u) {
            uint8_t v1 = 0u;
            k1 = ReadIntKeyDev(c1, r, v1);
            ivm |= static_cast<uint8_t>(v1 << 1u);
        }
        const uint64_t h = MixCompFlexHash(num_int_keys, k0, k1, ivm,
                                           VNativeRowHash64Dev(sp, sym, slen), sp.is_null);
        bool dup = false;
        for (uint32_t s = 0u; s < got; ++s) {
            if (out_hashes[s] == h &&
                FlexCompKeysEqDev(vn, num_int_keys, c0, c1, out_rids[s], k0, k1, ivm, sp, sym,
                                  slen)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            out_rids[got] = r;
            out_hashes[got] = h;
            ++got;
        }
    }
    *out_num = got;
}

__global__ void NativeCompCountSeedsKernel(VNativeColView vn, const FlexTile *__restrict__ tiles,
                                           uint32_t num_tiles, int filter_nonempty,
                                           uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                           const uint32_t *__restrict__ seed_rids,
                                           const uint64_t *__restrict__ seed_hashes,
                                           uint32_t num_seeds, uint64_t *__restrict__ out_counts) {
    __shared__ uint64_t s_cnt[64];
    if (threadIdx.x < num_seeds) s_cnt[threadIdx.x] = 0ULL;
    __syncthreads();

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const FlexTile tile = tiles[t];
        const uint64_t seg_rs = vn.d_segs[tile.seg_idx].row_start;
        for (uint32_t loc = threadIdx.x; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp =
                ReadVNativeSegRowDev(vn, tile.seg_idx, r_in_seg, sym, slen);
            if (filter_nonempty && (sp.is_null || sp.len == 0u)) continue;
            int64_t k0 = 0LL, k1 = 0LL;
            uint8_t ivm = 0u;
            if (num_int_keys >= 1u) {
                uint8_t v0 = 0u;
                k0 = ReadIntKeyDev(c0, rid, v0);
                ivm |= v0;
            }
            if (num_int_keys >= 2u) {
                uint8_t v1 = 0u;
                k1 = ReadIntKeyDev(c1, rid, v1);
                ivm |= static_cast<uint8_t>(v1 << 1u);
            }
            const uint64_t h = MixCompFlexHash(num_int_keys, k0, k1, ivm,
                                               VNativeRowHash64Dev(sp, sym, slen), sp.is_null);
            for (uint32_t s = 0u; s < num_seeds; ++s) {
                if (seed_hashes[s] == h &&
                    FlexCompKeysEqDev(vn, num_int_keys, c0, c1, seed_rids[s], k0, k1, ivm, sp, sym,
                                      slen)) {
                    atomicAdd(reinterpret_cast<U64 *>(s_cnt + s), 1ULL);
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < num_seeds && s_cnt[threadIdx.x] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_counts + threadIdx.x),
                  static_cast<U64>(s_cnt[threadIdx.x]));
    }
}

__global__ void NativeCompBloomMarkKernel(VNativeColView vn, const FlexTile *__restrict__ tiles,
                                          uint32_t num_tiles, int filter_nonempty,
                                          uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                          uint64_t *__restrict__ bloom_a,
                                          uint64_t *__restrict__ bloom_b, uint32_t word_mask) {
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const FlexTile tile = tiles[t];
        const uint64_t seg_rs = vn.d_segs[tile.seg_idx].row_start;
        for (uint32_t loc = threadIdx.x; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp =
                ReadVNativeSegRowDev(vn, tile.seg_idx, r_in_seg, sym, slen);
            if (filter_nonempty && (sp.is_null || sp.len == 0u)) continue;
            int64_t k0 = 0LL, k1 = 0LL;
            uint8_t ivm = 0u;
            if (num_int_keys >= 1u) {
                uint8_t v0 = 0u;
                k0 = ReadIntKeyDev(c0, rid, v0);
                ivm |= v0;
            }
            if (num_int_keys >= 2u) {
                uint8_t v1 = 0u;
                k1 = ReadIntKeyDev(c1, rid, v1);
                ivm |= static_cast<uint8_t>(v1 << 1u);
            }
            const uint64_t h = MixCompFlexHash(num_int_keys, k0, k1, ivm,
                                               VNativeRowHash64Dev(sp, sym, slen), sp.is_null);
            const uint32_t w = static_cast<uint32_t>(h) & word_mask;
            const uint64_t m = (1ULL << FlexBloomBit1(h)) | (1ULL << FlexBloomBit2(h));
            const uint64_t prev = atomicOr(reinterpret_cast<U64 *>(bloom_a + w), static_cast<U64>(m));
            if ((prev & m) == m) {
                if ((bloom_b[w] & m) != m) {
                    atomicOr(reinterpret_cast<U64 *>(bloom_b + w), static_cast<U64>(m));
                }
            }
        }
    }
}

template <bool UseBloom>
__global__ void NativeCompHashInsertKernel(VNativeColView vn, const FlexTile *__restrict__ tiles,
                                           uint32_t num_tiles, int filter_nonempty,
                                           uint32_t num_int_keys, DevFixedCol c0, DevFixedCol c1,
                                           const uint64_t *__restrict__ bloom_b, uint32_t word_mask,
                                           FlexGroupSlot *__restrict__ table, uint32_t table_mask,
                                           uint32_t max_ones, FlexCompCand *__restrict__ out_ones,
                                           uint32_t *__restrict__ out_ones_cnt,
                                           uint32_t *__restrict__ retry) {
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const FlexTile tile = tiles[t];
        const uint64_t seg_rs = vn.d_segs[tile.seg_idx].row_start;
        for (uint32_t loc = threadIdx.x; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp =
                ReadVNativeSegRowDev(vn, tile.seg_idx, r_in_seg, sym, slen);
            if (filter_nonempty && (sp.is_null || sp.len == 0u)) continue;
            int64_t k0 = 0LL, k1 = 0LL;
            uint8_t ivm = 0u;
            if (num_int_keys >= 1u) {
                uint8_t v0 = 0u;
                k0 = ReadIntKeyDev(c0, rid, v0);
                ivm |= v0;
            }
            if (num_int_keys >= 2u) {
                uint8_t v1 = 0u;
                k1 = ReadIntKeyDev(c1, rid, v1);
                ivm |= static_cast<uint8_t>(v1 << 1u);
            }
            const uint64_t h = MixCompFlexHash(num_int_keys, k0, k1, ivm,
                                               VNativeRowHash64Dev(sp, sym, slen), sp.is_null);
            if constexpr (UseBloom) {
                const uint32_t w = static_cast<uint32_t>(h) & word_mask;
                const uint64_t m = (1ULL << FlexBloomBit1(h)) | (1ULL << FlexBloomBit2(h));
                if ((bloom_b[w] & m) != m) {
                    if (out_ones && *out_ones_cnt < max_ones) {
                        const uint32_t pos = atomicAdd(out_ones_cnt, 1u);
                        if (pos < max_ones) {
                            out_ones[pos] = {rid, ivm, {0, 0, 0}, k0, k1, 1ULL};
                        }
                    }
                    continue;
                }
            }
            const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
            const uint64_t my_packed = (static_cast<uint64_t>(h32) << 32u) |
                                       static_cast<uint64_t>(rid + 1u);
            const uint32_t base = h32 & table_mask;
            bool ok = false;
            for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
                const uint32_t s = (base + p) & table_mask;
                uint64_t cur = __hip_atomic_load(&table[s].packed, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_AGENT);
                if (cur == 0ULL) {
                    const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed),
                                                    0ULL, static_cast<U64>(my_packed));
                    if (prev == 0ULL) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                        ok = true;
                        break;
                    }
                    cur = prev;
                }
                if (static_cast<uint32_t>(cur >> 32u) == h32) {
                    const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                    if (FlexCompKeysEqDev(vn, num_int_keys, c0, c1, orid, k0, k1, ivm, sp, sym,
                                          slen)) {
                        atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                        ok = true;
                        break;
                    }
                }
            }
            if (!ok) atomicExch(retry, 1u);
        }
    }
}

__global__ void FlexGroupHistKernel(const FlexGroupSlot *__restrict__ table, uint32_t cap,
                                    uint64_t min_valid, uint32_t *__restrict__ hist64) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].packed == 0ULL) continue;
        const uint64_t c = table[i].count;
        if (c < min_valid) continue;
        const uint32_t b = (c == 0ULL) ? 0u : Log2BinU64(c);
        atomicAdd(sh + b, 1u);
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x] > 0u) {
        atomicAdd(hist64 + threadIdx.x, sh[threadIdx.x]);
    }
}

__global__ void FlexGroupCountGeKernel(const FlexGroupSlot *__restrict__ table, uint32_t cap,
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

__global__ void NativeCompCollectKernel(const FlexGroupSlot *__restrict__ table, uint32_t cap,
                                        uint64_t thresh, uint32_t num_int_keys, DevFixedCol c0,
                                        DevFixedCol c1, FlexCompCand *__restrict__ out,
                                        uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t pk = table[i].packed;
        if (pk == 0ULL) continue;
        const uint64_t cnt = table[i].count;
        if (cnt < thresh) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            const uint32_t rid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
            int64_t k0 = 0LL, k1 = 0LL;
            uint8_t ivm = 0u;
            if (num_int_keys >= 1u) {
                uint8_t v0 = 0u;
                k0 = ReadIntKeyDev(c0, rid, v0);
                ivm |= v0;
            }
            if (num_int_keys >= 2u) {
                uint8_t v1 = 0u;
                k1 = ReadIntKeyDev(c1, rid, v1);
                ivm |= static_cast<uint8_t>(v1 << 1u);
            }
            out[pos] = {rid, ivm, {0, 0, 0}, k0, k1, cnt};
        }
    }
}

static int RunCompositeStrCountTopNNative(const GpuVarcharNativeCompCol &vn,
                                          int32_t filter_str_nonempty, uint32_t num_int_keys,
                                          const DevFixedCol dev_c[2], int32_t unordered_limit,
                                          unsigned window, ResCompStrEmitFn emit, void *user_ctx) {
    if (filter_str_nonempty && vn.empty_rows + vn.null_rows >= vn.total_rows) return 0;
    const uint64_t est_rows =
        filter_str_nonempty
            ? ((vn.total_rows >= vn.empty_rows + vn.null_rows)
                   ? (vn.total_rows - vn.empty_rows - vn.null_rows)
                   : vn.total_rows)
            : vn.total_rows;
    if (est_rows == 0ULL) return 0;

    std::vector<FlexTile> tiles;
    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        const uint32_t rcs = vn.h_segs[s].row_count;
        for (uint32_t off = 0u; off < rcs; off += 4096u) {
            tiles.push_back({s, off, std::min<uint32_t>(4096u, rcs - off)});
        }
    }
    if (tiles.empty()) return 0;

    const VNativeColView vview = MakeVNativeColView(vn);
    const FlexStrColDev fcol = MakeFlexStrColFromVNative(&vn);

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);

    // Path 1: Unordered LIMIT 2-pass exact
    if (unordered_limit != 0 && window <= 64u) {
        const size_t need_ul = Align256(tiles.size() * sizeof(FlexTile)) + 4096u;
        if (!sc.Ensure(need_ul)) return 1;
        hipStream_t stream = sc.stream;
        BumpAlloc ba(sc.d_base, sc.d_cap);
        FlexTile *d_tiles = ba.Alloc<FlexTile>(tiles.size());
        uint32_t *d_srids = ba.Alloc<uint32_t>(64u);
        uint64_t *d_shashes = ba.Alloc<uint64_t>(64u);
        uint64_t *d_scnts = ba.Alloc<uint64_t>(64u);
        uint32_t *d_num = ba.Alloc<uint32_t>(1u);
        if (!d_tiles || !d_srids || !d_shashes || !d_scnts || !d_num) return 1;

        const uint32_t sample_n = static_cast<uint32_t>(std::min<uint64_t>(vn.total_rows, 65536ULL));
        NativeCompSeedKernel<<<1, 1, 0, stream>>>(
            vview, sample_n, filter_str_nonempty ? 1 : 0, num_int_keys, dev_c[0], dev_c[1],
            window, d_srids, d_shashes, d_num);
        uint32_t h_num = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&h_num, d_num, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_num == window) {
            if (hipMemcpyAsync(d_tiles, tiles.data(), tiles.size() * sizeof(FlexTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemsetAsync(d_scnts, 0, size_t(window) * sizeof(uint64_t), stream) !=
                    hipSuccess) {
                return -1;
            }
            const unsigned blks = std::min<unsigned>(4096u, static_cast<unsigned>(tiles.size()));
            NativeCompCountSeedsKernel<<<blks, 256, 0, stream>>>(
                vview, d_tiles, static_cast<uint32_t>(tiles.size()), filter_str_nonempty ? 1 : 0,
                num_int_keys, dev_c[0], dev_c[1], d_srids, d_shashes, window, d_scnts);
            std::vector<uint32_t> hrids(window);
            std::vector<uint64_t> hcnts(window);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(hrids.data(), d_srids, size_t(window) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(hcnts.data(), d_scnts, size_t(window) * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            // Read integer keys for the <= 64 seed rows directly on host.
            std::vector<int64_t> hk0(window, 0LL), hk1(window, 0LL);
            std::vector<uint8_t> hivm(window, 0u);
            auto read_host_int = [&](const DevFixedCol &dc, uint32_t rid, uint8_t &valid) -> int64_t {
                uint8_t v = 1u;
                if (dc.valid) {
                    (void)hipMemcpy(&v, dc.valid + rid, 1u, hipMemcpyDeviceToHost);
                }
                valid = v;
                if (!v) return 0LL;
                int64_t raw = 0LL;
                if (dc.width == 1u) {
                    int8_t x = 0;
                    (void)hipMemcpy(&x, static_cast<const int8_t *>(dc.data) + rid, 1u, hipMemcpyDeviceToHost);
                    raw = x;
                } else if (dc.width == 2u) {
                    int16_t x = 0;
                    (void)hipMemcpy(&x, static_cast<const int16_t *>(dc.data) + rid, 2u, hipMemcpyDeviceToHost);
                    raw = x;
                } else if (dc.width == 4u) {
                    int32_t x = 0;
                    (void)hipMemcpy(&x, static_cast<const int32_t *>(dc.data) + rid, 4u, hipMemcpyDeviceToHost);
                    raw = x;
                } else {
                    (void)hipMemcpy(&raw, static_cast<const int64_t *>(dc.data) + rid, 8u, hipMemcpyDeviceToHost);
                }
                constexpr int64_t kUsPerMin = 60000000LL;
                if (dc.transform == RES_TR_EXTRACT_MINUTE_US) {
                    const int64_t mins =
                        (raw >= 0) ? (raw / kUsPerMin) : -(((-raw) + kUsPerMin - 1LL) / kUsPerMin);
                    const int64_t m = mins % 60LL;
                    return (m < 0) ? (m + 60LL) : m;
                }
                if (dc.transform == RES_TR_DATE_TRUNC_MINUTE_US) {
                    const int64_t mins =
                        (raw >= 0) ? (raw / kUsPerMin) : -(((-raw) + kUsPerMin - 1LL) / kUsPerMin);
                    return mins * kUsPerMin;
                }
                return raw;
            };
            for (uint32_t i = 0u; i < window; ++i) {
                uint8_t ivm = 0u;
                if (num_int_keys >= 1u) {
                    uint8_t v0 = 0u;
                    hk0[i] = read_host_int(dev_c[0], hrids[i], v0);
                    ivm |= v0;
                }
                if (num_int_keys >= 2u) {
                    uint8_t v1 = 0u;
                    hk1[i] = read_host_int(dev_c[1], hrids[i], v1);
                    ivm |= static_cast<uint8_t>(v1 << 1u);
                }
                hivm[i] = ivm;
            }
            std::vector<std::vector<uint8_t>> strs;
            std::vector<bool> nulls;
            if (!FetchFlexStringsByRowIds(fcol, hrids, stream, strs, nulls)) return -1;
            for (uint32_t i = 0u; i < window; ++i) {
                if (emit(user_ctx, hk0[i], hk1[i], hivm[i],
                         strs[i].empty() ? nullptr : strs[i].data(),
                         static_cast<uint32_t>(strs[i].size()), nulls[i] ? 1 : 0, hcnts[i]) != 0) {
                    return -1;
                }
            }
            return 0;
        }
    }

    // Path 2: General Grouped COUNT(*) Top-N (with L2 Blocked Bloom for > 1M rows)
    const bool use_bloom = (est_rows > (1ULL << 20));
    const uint32_t bloom_u64s = use_bloom ? (1u << 21) : 0u; // 16 MiB per bitset
    uint32_t hcap = 4096u;
    if (use_bloom) {
        hcap = 1u << 22; // 4M slots * 16B = 64 MiB
    } else {
        const uint64_t goal = std::min<uint64_t>(est_rows * 2ULL, 1ULL << 22);
        while (hcap < goal) hcap <<= 1u;
    }

    const size_t bloom_bytes = use_bloom ? (size_t(bloom_u64s) * sizeof(uint64_t)) : 0u;
    const size_t htable_bytes = size_t(hcap) * sizeof(FlexGroupSlot);
    const size_t need = Align256(tiles.size() * sizeof(FlexTile)) +
                        Align256(bloom_bytes) * 2u + Align256(htable_bytes) +
                        Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexCompCand)) +
                        Align256(size_t(window) * sizeof(FlexCompCand)) + 8192u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream;

    BumpAlloc ba(sc.d_base, sc.d_cap);
    FlexTile *d_tiles = ba.Alloc<FlexTile>(tiles.size());
    uint64_t *d_bloom_a = use_bloom ? ba.Alloc<uint64_t>(bloom_u64s) : nullptr;
    uint64_t *d_bloom_b = use_bloom ? ba.Alloc<uint64_t>(bloom_u64s) : nullptr;
    FlexGroupSlot *d_ht = ba.Alloc<FlexGroupSlot>(hcap);
    FlexCompCand *d_cands = ba.Alloc<FlexCompCand>(kGroupedAggMaxCands);
    FlexCompCand *d_ones = use_bloom ? ba.Alloc<FlexCompCand>(window) : nullptr;
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    uint32_t *d_ones_cnt = ba.Alloc<uint32_t>(1u);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    if (!d_tiles || !d_ht || !d_cands || !d_hist || !d_cand_cnt || !d_ones_cnt || !d_retry) {
        return 1;
    }

    if (hipMemcpyAsync(d_tiles, tiles.data(), tiles.size() * sizeof(FlexTile),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_ht, 0, htable_bytes, stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_ones_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    const unsigned blks = std::min<unsigned>(4096u, static_cast<unsigned>(tiles.size()));
    if (use_bloom) {
        if (hipMemsetAsync(d_bloom_a, 0, bloom_bytes, stream) != hipSuccess ||
            hipMemsetAsync(d_bloom_b, 0, bloom_bytes, stream) != hipSuccess) {
            return -1;
        }
        NativeCompBloomMarkKernel<<<blks, 256, 0, stream>>>(
            vview, d_tiles, static_cast<uint32_t>(tiles.size()), filter_str_nonempty ? 1 : 0,
            num_int_keys, dev_c[0], dev_c[1], d_bloom_a, d_bloom_b, bloom_u64s - 1u);
        NativeCompHashInsertKernel<true><<<blks, 256, 0, stream>>>(
            vview, d_tiles, static_cast<uint32_t>(tiles.size()), filter_str_nonempty ? 1 : 0,
            num_int_keys, dev_c[0], dev_c[1], d_bloom_b, bloom_u64s - 1u, d_ht, hcap - 1u,
            window, d_ones, d_ones_cnt, d_retry);
    } else {
        NativeCompHashInsertKernel<false><<<blks, 256, 0, stream>>>(
            vview, d_tiles, static_cast<uint32_t>(tiles.size()), filter_str_nonempty ? 1 : 0,
            num_int_keys, dev_c[0], dev_c[1], nullptr, 0u, d_ht, hcap - 1u, 0u, nullptr,
            d_ones_cnt, d_retry);
    }

    const unsigned hgrid = std::min<unsigned>(2048u, (hcap + 255u) / 256u);
    FlexGroupHistKernel<<<hgrid, 256, 0, stream>>>(d_ht, hcap, use_bloom ? 2ULL : 1ULL, d_hist);

    uint32_t h_hist[64]{};
    uint32_t h_retry = 0u, h_ones_cnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, sizeof(h_hist), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(&h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(&h_ones_cnt, d_ones_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_retry != 0u) return 1;

    uint64_t total_above = 0ULL;
    uint64_t min_thresh = use_bloom ? 2ULL : 1ULL;
    int stop_bin = -1;
    for (int b = 63; b >= (use_bloom ? 1 : 0); --b) {
        total_above += h_hist[b];
        if (total_above >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            stop_bin = b;
            break;
        }
    }
    if (total_above > kGroupedAggMaxCands && stop_bin >= 1) {
        uint64_t lo = min_thresh;
        uint64_t hi = (stop_bin < 63) ? ((2ULL << stop_bin) - 1ULL) : UINT64_MAX;
        uint64_t best_t = min_thresh;
        while (lo <= hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1u);
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            FlexGroupCountGeKernel<<<hgrid, 256, 0, stream>>>(d_ht, hcap, mid, d_cand_cnt);
            uint32_t ge = 0u;
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&ge, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            if (ge >= window) {
                best_t = mid;
                if (mid == UINT64_MAX) break;
                lo = mid + 1ULL;
            } else {
                if (mid == 0ULL) break;
                hi = mid - 1ULL;
            }
        }
        min_thresh = best_t;
    }

    std::vector<FlexCompCand> cands;
    if (total_above > 0ULL) {
        if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        NativeCompCollectKernel<<<hgrid, 256, 0, stream>>>(
            d_ht, hcap, min_thresh, num_int_keys, dev_c[0], dev_c[1], d_cands, d_cand_cnt);
        uint32_t ccnt = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&ccnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (ccnt > kGroupedAggMaxCands) return 1;
        cands.resize(ccnt);
        if (ccnt > 0u &&
            (hipMemcpyAsync(cands.data(), d_cands, size_t(ccnt) * sizeof(FlexCompCand),
                            hipMemcpyDeviceToHost, stream) != hipSuccess ||
             hipStreamSynchronize(stream) != hipSuccess)) {
            return -1;
        }
    }

    if (use_bloom && cands.size() < window) {
        // Also collect count == 1 rows from d_ones (and false positives in d_ht if still short)
        const uint32_t take_o = std::min<uint32_t>(h_ones_cnt, window);
        if (take_o > 0u) {
            std::vector<FlexCompCand> h_ones(take_o);
            if (hipMemcpyAsync(h_ones.data(), d_ones, size_t(take_o) * sizeof(FlexCompCand),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            cands.insert(cands.end(), h_ones.begin(), h_ones.end());
        }
        if (cands.size() < window) {
            // Re-collect count == 1 from d_ht
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            NativeCompCollectKernel<<<hgrid, 256, 0, stream>>>(
                d_ht, hcap, 1ULL, num_int_keys, dev_c[0], dev_c[1], d_cands, d_cand_cnt);
            uint32_t ccnt1 = 0u;
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&ccnt1, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            if (ccnt1 > kGroupedAggMaxCands) return 1;
            std::vector<FlexCompCand> all1(ccnt1);
            if (ccnt1 > 0u &&
                (hipMemcpyAsync(all1.data(), d_cands, size_t(ccnt1) * sizeof(FlexCompCand),
                                hipMemcpyDeviceToHost, stream) != hipSuccess ||
                 hipStreamSynchronize(stream) != hipSuccess)) {
                return -1;
            }
            for (const auto &c : all1) {
                if (c.count == 1ULL) cands.push_back(c);
            }
        }
    }

    if (cands.empty()) return 0;

    std::sort(cands.begin(), cands.end(), [](const FlexCompCand &a, const FlexCompCand &b) {
        return a.count > b.count;
    });
    const uint32_t n_cands = static_cast<uint32_t>(cands.size());
    const uint64_t cutoff = (n_cands > window) ? cands[window - 1u].count : 0ULL;
    uint32_t fetch_n = 0u;
    while (fetch_n < n_cands && (fetch_n < window || cands[fetch_n].count == cutoff)) {
        ++fetch_n;
        if (fetch_n >= 4096u && fetch_n >= window) break;
    }

    std::vector<uint32_t> rids(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) rids[i] = cands[i].row_id;
    std::vector<std::vector<uint8_t>> strs;
    std::vector<bool> nulls;
    if (!FetchFlexStringsByRowIds(fcol, rids, stream, strs, nulls)) return -1;

    std::vector<uint32_t> order(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t ia, uint32_t ib) {
        const auto &a = cands[ia];
        const auto &b = cands[ib];
        if (a.count != b.count) return a.count > b.count;
        if (num_int_keys >= 1u) {
            const bool a0v = (a.ivmask & 1u) != 0u;
            const bool b0v = (b.ivmask & 1u) != 0u;
            if (a0v != b0v) return a0v;
            if (a0v && a.k0 != b.k0) return a.k0 < b.k0;
        }
        if (num_int_keys >= 2u) {
            const bool a1v = (a.ivmask & 2u) != 0u;
            const bool b1v = (b.ivmask & 2u) != 0u;
            if (a1v != b1v) return a1v;
            if (a1v && a.k1 != b.k1) return a.k1 < b.k1;
        }
        if (nulls[ia] != nulls[ib]) return !nulls[ia];
        return strs[ia] < strs[ib];
    });

    const unsigned take = std::min<unsigned>(window, fetch_n);
    for (unsigned i = 0u; i < take; ++i) {
        const uint32_t idx = order[i];
        const auto &c = cands[idx];
        if (emit(user_ctx, c.k0, c.k1, c.ivmask,
                 strs[idx].empty() ? nullptr : strs[idx].data(),
                 static_cast<uint32_t>(strs[idx].size()), nulls[idx] ? 1 : 0, c.count) != 0) {
            return -1;
        }
    }
    return 0;
}

__global__ void NativeStrDistInsertKernel(VNativeColView vn, const FlexTile *__restrict__ tiles,
                                          uint32_t num_tiles, int filter_nonempty, int has_ikey,
                                          DevFixedCol dev_i, DevFixedCol dev_d,
                                          FlexGroupSlot *__restrict__ gtable, uint32_t gmask,
                                          uint64_t *__restrict__ dtable, uint32_t dmask,
                                          uint32_t *__restrict__ retry) {
    DevFixedCol dummy_c1{};
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const FlexTile tile = tiles[t];
        const uint64_t seg_rs = vn.d_segs[tile.seg_idx].row_start;
        for (uint32_t loc = threadIdx.x; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp =
                ReadVNativeSegRowDev(vn, tile.seg_idx, r_in_seg, sym, slen);
            if (filter_nonempty && (sp.is_null || sp.len == 0u)) continue;

            int64_t ik = 0LL;
            uint8_t iv = 0u;
            if (has_ikey) ik = ReadIntKeyDev(dev_i, rid, iv);
            const uint64_t gh =
                MixCompFlexHash(has_ikey ? 1u : 0u, ik, 0LL, iv,
                                VNativeRowHash64Dev(sp, sym, slen), sp.is_null);
            const uint32_t gh32 = static_cast<uint32_t>(gh ^ (gh >> 32u));
            const uint64_t gpk =
                (static_cast<uint64_t>(gh32) << 32u) | static_cast<uint64_t>(rid + 1u);
            const uint32_t gbase = gh32 & gmask;
            uint32_t my_gslot = UINT32_MAX;
            for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
                const uint32_t s = (gbase + p) & gmask;
                uint64_t cur = __hip_atomic_load(&gtable[s].packed, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_AGENT);
                if (cur == 0ULL) {
                    const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&gtable[s].packed),
                                                    0ULL, static_cast<U64>(gpk));
                    if (prev == 0ULL) {
                        my_gslot = s;
                        break;
                    }
                    cur = prev;
                }
                if (static_cast<uint32_t>(cur >> 32u) == gh32) {
                    const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                    if (FlexCompKeysEqDev(vn, has_ikey ? 1u : 0u, dev_i, dummy_c1, orid, ik, 0LL,
                                          iv, sp, sym, slen)) {
                        my_gslot = s;
                        break;
                    }
                }
            }
            if (my_gslot == UINT32_MAX) {
                atomicExch(retry, 1u);
                continue;
            }

            // COUNT(DISTINCT dist_col): exclude SQL NULL distinct values
            uint8_t dv = 0u;
            const int64_t dval = ReadIntKeyDev(dev_d, rid, dv);
            if (!dv) continue;

            uint64_t dh = gh ^ (static_cast<uint64_t>(dval) * 0x9E3779B97F4A7C15ULL) ^
                          (static_cast<uint64_t>(my_gslot) * 0xBF58476D1CE4E5B9ULL);
            dh ^= dh >> 30u;
            dh *= 0x94D049BB133111EBULL;
            dh ^= dh >> 31u;
            const uint32_t dh32 = static_cast<uint32_t>(dh ^ (dh >> 32u));
            const uint64_t dpk =
                (static_cast<uint64_t>(dh32) << 32u) | static_cast<uint64_t>(rid + 1u);
            const uint32_t dbase = dh32 & dmask;
            bool dok = false;
            for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
                const uint32_t s = (dbase + p) & dmask;
                uint64_t cur =
                    __hip_atomic_load(dtable + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (cur == 0ULL) {
                    const uint64_t prev =
                        atomicCAS(reinterpret_cast<U64 *>(dtable + s), 0ULL, static_cast<U64>(dpk));
                    if (prev == 0ULL) {
                        atomicAdd(reinterpret_cast<U64 *>(&gtable[my_gslot].count), 1ULL);
                        dok = true;
                        break;
                    }
                    cur = prev;
                }
                if (static_cast<uint32_t>(cur >> 32u) == dh32) {
                    const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                    uint8_t odv = 0u;
                    const int64_t odval = ReadIntKeyDev(dev_d, orid, odv);
                    if (odv && odval == dval &&
                        FlexCompKeysEqDev(vn, has_ikey ? 1u : 0u, dev_i, dummy_c1, orid, ik, 0LL,
                                          iv, sp, sym, slen)) {
                        dok = true;
                        break;
                    }
                }
            }
            if (!dok) atomicExch(retry, 1u);
        }
    }
}

__global__ void NativeStrDistCollectKernel(const FlexGroupSlot *__restrict__ gtable, uint32_t gcap,
                                           uint64_t thresh, int has_ikey, DevFixedCol dev_i,
                                           FlexStrDistCand *__restrict__ out,
                                           uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        const uint64_t pk = gtable[i].packed;
        if (pk == 0ULL) continue;
        const uint64_t cnt = gtable[i].count;
        if (cnt < thresh) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            const uint32_t rid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
            int64_t ik = 0LL;
            uint8_t iv = 0u;
            if (has_ikey) ik = ReadIntKeyDev(dev_i, rid, iv);
            out[pos] = {rid, (has_ikey && !iv) ? 1 : 0, ik, cnt};
        }
    }
}

static int RunStrDistinctGroupAggNative(const GpuVarcharNativeCompCol &vn,
                                        int32_t filter_str_nonempty, bool has_ikey,
                                        const DevFixedCol &dev_i, const DevFixedCol &dev_d,
                                        unsigned window, ResStrDistEmitFn emit, void *user_ctx) {
    if (filter_str_nonempty && vn.empty_rows + vn.null_rows >= vn.total_rows) return 0;
    const uint64_t est_rows =
        filter_str_nonempty
            ? ((vn.total_rows >= vn.empty_rows + vn.null_rows)
                   ? (vn.total_rows - vn.empty_rows - vn.null_rows)
                   : vn.total_rows)
            : vn.total_rows;
    if (est_rows == 0ULL) return 0;

    std::vector<FlexTile> tiles;
    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        const uint32_t rcs = vn.h_segs[s].row_count;
        for (uint32_t off = 0u; off < rcs; off += 4096u) {
            tiles.push_back({s, off, std::min<uint32_t>(4096u, rcs - off)});
        }
    }
    if (tiles.empty()) return 0;

    uint32_t gcap = 4096u;
    const uint64_t max_gcap = (est_rows >= 20000000ULL) ? (1ULL << 23) : (1ULL << 22);
    while (gcap < max_gcap && static_cast<uint64_t>(gcap) < est_rows * 2ULL) gcap <<= 1u;
    uint32_t dcap = 4096u;
    const uint64_t max_dcap = (est_rows >= 20000000ULL) ? (1ULL << 25) : (1ULL << 24);
    while (dcap < max_dcap && static_cast<uint64_t>(dcap) < est_rows * 2ULL) dcap <<= 1u;

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    const size_t need = Align256(tiles.size() * sizeof(FlexTile)) +
                        Align256(size_t(gcap) * sizeof(FlexGroupSlot)) +
                        Align256(size_t(dcap) * sizeof(uint64_t)) +
                        Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexStrDistCand)) + 8192u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream;

    BumpAlloc ba(sc.d_base, sc.d_cap);
    FlexTile *d_tiles = ba.Alloc<FlexTile>(tiles.size());
    FlexGroupSlot *d_gt = ba.Alloc<FlexGroupSlot>(gcap);
    uint64_t *d_dt = ba.Alloc<uint64_t>(dcap);
    FlexStrDistCand *d_cands = ba.Alloc<FlexStrDistCand>(kGroupedAggMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    if (!d_tiles || !d_gt || !d_dt || !d_cands || !d_hist || !d_cand_cnt || !d_retry) return 1;

    if (hipMemcpyAsync(d_tiles, tiles.data(), tiles.size() * sizeof(FlexTile),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_gt, 0, size_t(gcap) * sizeof(FlexGroupSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_dt, 0, size_t(dcap) * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    const VNativeColView vview = MakeVNativeColView(vn);
    const unsigned blks = std::min<unsigned>(4096u, static_cast<unsigned>(tiles.size()));
    NativeStrDistInsertKernel<<<blks, 256, 0, stream>>>(
        vview, d_tiles, static_cast<uint32_t>(tiles.size()), filter_str_nonempty ? 1 : 0,
        has_ikey ? 1 : 0, dev_i, dev_d, d_gt, gcap - 1u, d_dt, dcap - 1u, d_retry);

    const unsigned hgrid = std::min<unsigned>(2048u, (gcap + 255u) / 256u);
    FlexGroupHistKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, 0ULL, d_hist);

    uint32_t h_hist[64]{};
    uint32_t h_retry = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, sizeof(h_hist), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(&h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_retry != 0u) return 1;

    uint64_t total_above = 0ULL;
    uint64_t min_thresh = 0ULL;
    int stop_bin = -1;
    for (int b = 63; b >= 0; --b) {
        total_above += h_hist[b];
        if (total_above >= window) {
            min_thresh = (b == 0) ? 0ULL : (1ULL << b);
            stop_bin = b;
            break;
        }
    }
    if (total_above == 0ULL) return 0;

    if (total_above > kGroupedAggMaxCands && stop_bin >= 1) {
        uint64_t lo = min_thresh;
        uint64_t hi = (stop_bin < 63) ? ((2ULL << stop_bin) - 1ULL) : UINT64_MAX;
        uint64_t best_t = min_thresh;
        while (lo <= hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1u);
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            FlexGroupCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, mid, d_cand_cnt);
            uint32_t ge = 0u;
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&ge, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            if (ge >= window) {
                best_t = mid;
                if (mid == UINT64_MAX) break;
                lo = mid + 1ULL;
            } else {
                if (mid == 0ULL) break;
                hi = mid - 1ULL;
            }
        }
        min_thresh = best_t;
    }

    if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    NativeStrDistCollectKernel<<<hgrid, 256, 0, stream>>>(
        d_gt, gcap, min_thresh, has_ikey ? 1 : 0, dev_i, d_cands, d_cand_cnt);
    uint32_t cand_cnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&cand_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (cand_cnt == 0u) return 0;
    if (cand_cnt > kGroupedAggMaxCands) return 1;

    std::vector<FlexStrDistCand> cands(cand_cnt);
    if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(FlexStrDistCand),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    std::sort(cands.begin(), cands.end(), [](const FlexStrDistCand &a, const FlexStrDistCand &b) {
        return a.distinct_cnt > b.distinct_cnt;
    });
    const uint64_t cutoff = (cand_cnt > window) ? cands[window - 1u].distinct_cnt : 0ULL;
    uint32_t fetch_n = 0u;
    while (fetch_n < cand_cnt && (fetch_n < window || cands[fetch_n].distinct_cnt == cutoff)) {
        ++fetch_n;
        if (fetch_n >= 4096u && fetch_n >= window) break;
    }

    std::vector<uint32_t> rids(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) rids[i] = cands[i].row_id;
    std::vector<std::vector<uint8_t>> strs;
    std::vector<bool> nulls;
    const FlexStrColDev fcol = MakeFlexStrColFromVNative(&vn);
    if (!FetchFlexStringsByRowIds(fcol, rids, stream, strs, nulls)) return -1;

    std::vector<uint32_t> order(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t ia, uint32_t ib) {
        const auto &a = cands[ia];
        const auto &b = cands[ib];
        if (a.distinct_cnt != b.distinct_cnt) return a.distinct_cnt > b.distinct_cnt;
        if (has_ikey) {
            if (a.ikey_is_null != b.ikey_is_null) return a.ikey_is_null == 0;
            if (!a.ikey_is_null && a.ikey != b.ikey) return a.ikey < b.ikey;
        }
        if (nulls[ia] != nulls[ib]) return !nulls[ia];
        return strs[ia] < strs[ib];
    });

    const unsigned take = std::min<unsigned>(window, fetch_n);
    for (unsigned i = 0u; i < take; ++i) {
        const uint32_t idx = order[i];
        const auto &c = cands[idx];
        if (emit(user_ctx, c.ikey, c.ikey_is_null,
                 strs[idx].empty() ? nullptr : strs[idx].data(),
                 static_cast<uint32_t>(strs[idx].size()), nulls[idx] ? 1 : 0,
                 c.distinct_cnt) != 0) {
            return -1;
        }
    }
    return 0;
}

__global__ void FlexContainsFilterKernel(uint64_t row_count, FlexStrColDev key_col,
                                         int filter_key_nonempty,
                                         FlexStrColDev l1_col, const uint64_t *__restrict__ m1,
                                         int l1_len, int l1_neg,
                                         FlexStrColDev l2_col, const uint64_t *__restrict__ m2,
                                         int l2_len, int l2_neg,
                                         uint32_t *__restrict__ surv_rids, uint32_t max_surv,
                                         uint32_t *__restrict__ surv_cnt,
                                         uint32_t *__restrict__ surv_ovf) {
    __shared__ uint64_t sm1[256];
    __shared__ uint64_t sm2[256];
    __shared__ uint32_t s_rids[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;

    sm1[threadIdx.x] = m1[threadIdx.x];
    if (l2_col.kind != 0) sm2[threadIdx.x] = m2[threadIdx.x];
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * 256ULL; base < row_count;
         base += stride) {
        if (threadIdx.x == 0u) s_cnt = 0u;
        __syncthreads();

        const uint64_t r = base + threadIdx.x;
        if (r < row_count) {
            bool keep = true;
            if (filter_key_nonempty) {
                const uint64_t *ks = nullptr;
                const uint8_t *kl = nullptr;
                const VarcharNativeRowSpan ksp = ReadFlexStrRowDev(key_col, r, ks, kl);
                if (ksp.is_null || ksp.len == 0u) keep = false;
            }
            if (keep) {
                const uint64_t *s1 = nullptr;
                const uint8_t *sl1 = nullptr;
                const VarcharNativeRowSpan sp1 = ReadFlexStrRowDev(l1_col, r, s1, sl1);
                if (!VNativeSpanContainsDev(sp1, s1, sl1, sm1, l1_len, l1_neg)) keep = false;
            }
            if (keep && l2_col.kind != 0) {
                const uint64_t *s2 = nullptr;
                const uint8_t *sl2 = nullptr;
                const VarcharNativeRowSpan sp2 = ReadFlexStrRowDev(l2_col, r, s2, sl2);
                if (!VNativeSpanContainsDev(sp2, s2, sl2, sm2, l2_len, l2_neg)) keep = false;
            }
            if (keep) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                s_rids[pos] = static_cast<uint32_t>(r);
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

__global__ void FlexContainsGroupKernel(FlexStrColDev key_col,
                                        const uint32_t *__restrict__ surv_rids, uint32_t surv_cnt,
                                        FlexGroupSlot *__restrict__ gtable, uint32_t gmask,
                                        uint32_t *__restrict__ surv_slot,
                                        uint32_t *__restrict__ retry) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const uint32_t rid = surv_rids[i];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadFlexStrRowDev(key_col, rid, sym, slen);
        const uint64_t h = VNativeRowHash64Dev(sp, sym, slen);
        const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
        const uint64_t gpk = (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(rid + 1u);
        const uint32_t base = h32 & gmask;
        uint32_t found = UINT32_MAX;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            const uint32_t s = (base + p) & gmask;
            uint64_t cur = __hip_atomic_load(&gtable[s].packed, __ATOMIC_ACQUIRE,
                                             __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&gtable[s].packed), 0ULL,
                                                static_cast<U64>(gpk));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(&gtable[s].count), 1ULL);
                    found = s;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == h32) {
                const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                const uint64_t *osym = nullptr;
                const uint8_t *oslen = nullptr;
                const VarcharNativeRowSpan osp = ReadFlexStrRowDev(key_col, orid, osym, oslen);
                if (VNativeSpansEqualDev(osp, osym, oslen, sp, sym, slen)) {
                    atomicAdd(reinterpret_cast<U64 *>(&gtable[s].count), 1ULL);
                    found = s;
                    break;
                }
            }
        }
        if (found == UINT32_MAX) atomicExch(retry, 1u);
        else surv_slot[i] = found;
    }
}

__global__ void FlexContainsDistKernel(const uint32_t *__restrict__ surv_rids,
                                       const uint32_t *__restrict__ surv_slot, uint32_t surv_cnt,
                                       DevFixedCol dev_d, uint64_t *__restrict__ dtable,
                                       uint32_t dmask, uint64_t *__restrict__ gdist,
                                       uint32_t *__restrict__ retry) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const uint32_t rid = surv_rids[i];
        uint8_t dv = 0u;
        const int64_t dval = ReadIntKeyDev(dev_d, rid, dv);
        if (!dv) continue;
        const uint32_t gslot = surv_slot[i];
        uint64_t dh = (static_cast<uint64_t>(gslot) * 0xBF58476D1CE4E5B9ULL) ^
                      (static_cast<uint64_t>(dval) * 0x9E3779B97F4A7C15ULL);
        dh ^= dh >> 30u;
        dh *= 0x94D049BB133111EBULL;
        dh ^= dh >> 31u;
        const uint32_t dh32 = static_cast<uint32_t>(dh ^ (dh >> 32u));
        const uint64_t dpk = (static_cast<uint64_t>(dh32) << 32u) | static_cast<uint64_t>(i + 1u);
        const uint32_t base = dh32 & dmask;
        bool ok = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            const uint32_t s = (base + p) & dmask;
            uint64_t cur =
                __hip_atomic_load(dtable + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cur == 0ULL) {
                const uint64_t prev =
                    atomicCAS(reinterpret_cast<U64 *>(dtable + s), 0ULL, static_cast<U64>(dpk));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(gdist + gslot), 1ULL);
                    ok = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == dh32) {
                const uint32_t oi = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                if (surv_slot[oi] == gslot) {
                    uint8_t odv = 0u;
                    const int64_t odval = ReadIntKeyDev(dev_d, surv_rids[oi], odv);
                    if (odv && odval == dval) {
                        ok = true;
                        break;
                    }
                }
            }
        }
        if (!ok) atomicExch(retry, 1u);
    }
}

__global__ void FlexContainsCollectKernel(const FlexGroupSlot *__restrict__ gtable,
                                          const uint64_t *__restrict__ gdist, uint32_t gcap,
                                          uint64_t thresh, FlexContainsCand *__restrict__ out,
                                          uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < gcap; i += gridDim.x * 256u) {
        const uint64_t pk = gtable[i].packed;
        if (pk == 0ULL) continue;
        const uint64_t cnt = gtable[i].count;
        if (cnt < thresh) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kGroupedAggMaxCands) {
            const uint32_t rid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
            out[pos] = {i, rid, cnt, gdist ? gdist[i] : 0ULL};
        }
    }
}

__global__ void FlexMinCollectWinPairsKernel(const uint32_t *__restrict__ surv_rids,
                                             const uint32_t *__restrict__ surv_slot,
                                             uint32_t surv_cnt,
                                             const uint16_t *__restrict__ slot_to_win,
                                             FlexStrColDev mcol,
                                             FlexMinPair *__restrict__ out_pairs,
                                             uint32_t max_pairs,
                                             uint32_t *__restrict__ out_cnt,
                                             uint64_t *__restrict__ win_min_key) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < surv_cnt; i += gridDim.x * 256u) {
        const uint16_t w = slot_to_win[surv_slot[i]];
        if (w == 0xFFFFu) continue;
        const uint32_t rid = surv_rids[i];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadFlexStrRowDev(mcol, rid, sym, slen);
        if (sp.is_null) continue;
        const uint64_t key = VNativePackLex7x9Dev(sp, sym, slen, 0u);
        atomicMin(reinterpret_cast<U64 *>(win_min_key + w), static_cast<U64>(key));
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_pairs) out_pairs[pos] = {static_cast<uint32_t>(w), rid};
    }
}

__global__ void FlexMinFilterAndAdvanceKernel(const FlexMinPair *__restrict__ in_pairs,
                                              uint32_t in_cnt, FlexStrColDev mcol,
                                              uint32_t cur_off,
                                              const uint64_t *__restrict__ cur_min_key,
                                              uint32_t *__restrict__ win_done_rid,
                                              uint64_t *__restrict__ next_min_key,
                                              FlexMinPair *__restrict__ out_pairs,
                                              uint32_t max_pairs,
                                              uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < in_cnt; i += gridDim.x * 256u) {
        const FlexMinPair p = in_pairs[i];
        if (win_done_rid[p.win_idx] != UINT32_MAX) continue;
        const uint64_t best = cur_min_key[p.win_idx];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadFlexStrRowDev(mcol, p.row_id, sym, slen);
        const uint64_t key = VNativePackLex7x9Dev(sp, sym, slen, cur_off);
        if (key != best) continue;
        if ((best & 0x1FFULL) == 0ULL) {
            atomicMin(win_done_rid + p.win_idx, p.row_id);
            continue;
        }
        const uint64_t nkey = VNativePackLex7x9Dev(sp, sym, slen, cur_off + 7u);
        atomicMin(reinterpret_cast<U64 *>(next_min_key + p.win_idx), static_cast<U64>(nkey));
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_pairs) out_pairs[pos] = p;
    }
}

// Exact bit-for-bit MIN(str) computation for `take <= window` winning slots using 7x9-bit
// iterative prefix narrowing on GPU + host tie-break on any remaining <= 4096 candidates.
static bool ComputeFlexMinForWinners(const FlexStrColDev &mcol, const uint32_t *d_surv_rids,
                                     const uint32_t *d_surv_slot, uint32_t surv_cnt,
                                     const uint16_t *d_slot_to_win, uint32_t take,
                                     hipStream_t stream,
                                     std::vector<std::vector<uint8_t>> &out_strs,
                                     std::vector<bool> &out_nulls) {
    out_strs.assign(take, {});
    out_nulls.assign(take, true);
    if (take == 0u || surv_cnt == 0u) return true;

    struct LocalBuf {
        void *ptr = nullptr;
        ~LocalBuf() {
            if (ptr) (void)hipFree(ptr);
        }
    };
    const uint32_t max_pairs = surv_cnt;
    const size_t bytes = Align256(size_t(max_pairs) * sizeof(FlexMinPair)) * 2u +
                         Align256(size_t(take) * sizeof(uint64_t)) * 2u +
                         Align256(size_t(take) * sizeof(uint32_t)) + 4096u;
    LocalBuf buf;
    if (hipMalloc(&buf.ptr, bytes) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    BumpAlloc ba(static_cast<uint8_t *>(buf.ptr), bytes);
    FlexMinPair *d_p0 = ba.Alloc<FlexMinPair>(max_pairs);
    FlexMinPair *d_p1 = ba.Alloc<FlexMinPair>(max_pairs);
    uint64_t *d_mk0 = ba.Alloc<uint64_t>(take);
    uint64_t *d_mk1 = ba.Alloc<uint64_t>(take);
    uint32_t *d_done = ba.Alloc<uint32_t>(take);
    uint32_t *d_cnt = ba.Alloc<uint32_t>(1u);
    if (!d_p0 || !d_p1 || !d_mk0 || !d_mk1 || !d_done || !d_cnt) return false;

    if (hipMemsetAsync(d_mk0, 0xFF, size_t(take) * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_done, 0xFF, size_t(take) * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return false;
    }
    const unsigned sgrid = std::min<unsigned>(4096u, (surv_cnt + 255u) / 256u);
    FlexMinCollectWinPairsKernel<<<sgrid, 256, 0, stream>>>(
        d_surv_rids, d_surv_slot, surv_cnt, d_slot_to_win, mcol, d_p0, max_pairs, d_cnt, d_mk0);
    uint32_t cur_cnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&cur_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    if (cur_cnt == 0u) return true;
    if (cur_cnt > max_pairs) return false;

    FlexMinPair *cur_p = d_p0;
    FlexMinPair *nxt_p = d_p1;
    uint64_t *cur_mk = d_mk0;
    uint64_t *nxt_mk = d_mk1;
    uint32_t byte_off = 0u;

    for (int round = 0; round < 32 && cur_cnt > 0u; ++round) {
        if (hipMemsetAsync(nxt_mk, 0xFF, size_t(take) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return false;
        }
        const unsigned pgrid = std::min<unsigned>(4096u, (cur_cnt + 255u) / 256u);
        FlexMinFilterAndAdvanceKernel<<<pgrid, 256, 0, stream>>>(
            cur_p, cur_cnt, mcol, byte_off, cur_mk, d_done, nxt_mk, nxt_p, max_pairs, d_cnt);
        uint32_t next_cnt = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&next_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        std::swap(cur_p, nxt_p);
        std::swap(cur_mk, nxt_mk);
        cur_cnt = next_cnt;
        byte_off += 7u;
        if (cur_cnt <= 4096u && round >= 2) break;
    }

    std::vector<uint32_t> h_done(take, UINT32_MAX);
    if (hipMemcpyAsync(h_done.data(), d_done, size_t(take) * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }

    // Fetch exact strings for already-resolved winners
    std::vector<uint32_t> done_wins, done_rids;
    for (uint32_t w = 0u; w < take; ++w) {
        if (h_done[w] != UINT32_MAX) {
            done_wins.push_back(w);
            done_rids.push_back(h_done[w]);
        }
    }
    if (!done_rids.empty()) {
        std::vector<std::vector<uint8_t>> dstrs;
        std::vector<bool> dnulls;
        if (!FetchFlexStringsByRowIds(mcol, done_rids, stream, dstrs, dnulls)) return false;
        for (size_t k = 0u; k < done_wins.size(); ++k) {
            const uint32_t w = done_wins[k];
            out_nulls[w] = dnulls[k];
            if (!dnulls[k]) out_strs[w] = std::move(dstrs[k]);
        }
    }

    // Fetch and take exact std::min over any remaining long-prefix candidates
    if (cur_cnt > 0u) {
        const uint32_t fetch_cnt = std::min<uint32_t>(cur_cnt, 16384u);
        std::vector<FlexMinPair> rem(fetch_cnt);
        if (hipMemcpyAsync(rem.data(), cur_p, size_t(fetch_cnt) * sizeof(FlexMinPair),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        std::vector<uint32_t> rem_rids(fetch_cnt);
        for (uint32_t i = 0u; i < fetch_cnt; ++i) rem_rids[i] = rem[i].row_id;
        std::vector<std::vector<uint8_t>> rstrs;
        std::vector<bool> rnulls;
        if (!FetchFlexStringsByRowIds(mcol, rem_rids, stream, rstrs, rnulls)) return false;
        for (uint32_t i = 0u; i < fetch_cnt; ++i) {
            const uint32_t w = rem[i].win_idx;
            if (rnulls[i]) continue;
            if (out_nulls[w] || rstrs[i] < out_strs[w]) {
                out_nulls[w] = false;
                out_strs[w] = std::move(rstrs[i]);
            }
        }
    }
    return true;
}

static int RunContainsGroupedAggFlex(const ResContainsGroupSpec *spec, const GpuColEntry *e_key,
                                     const GpuColEntry *e_l1, const GpuColEntry *e_l2,
                                     const GpuColEntry *e_m0, const GpuColEntry *e_m1,
                                     const GpuFixedCol *dist_col, ResContainsGroupEmitFn emit,
                                     void *user_ctx) {
    const FlexStrColDev key_dev = MakeFlexStrColDev(e_key);
    const FlexStrColDev l1_dev = MakeFlexStrColDev(e_l1);
    const FlexStrColDev l2_dev = MakeFlexStrColDev(e_l2);
    const FlexStrColDev m0_dev = MakeFlexStrColDev(e_m0);
    const FlexStrColDev m1_dev = MakeFlexStrColDev(e_m1);
    if (key_dev.kind == 0 || l1_dev.kind == 0) return 1;
    if (e_l2 && l2_dev.kind == 0) return 1;
    if (e_m0 && m0_dev.kind == 0) return 1;
    if (e_m1 && m1_dev.kind == 0) return 1;

    if (spec->filter_key_nonempty && e_key->layout == COL_VARCHAR_NATIVE_COMP && e_key->vnative &&
        e_key->vnative->empty_rows + e_key->vnative->null_rows >= e_key->vnative->total_rows) {
        return 0;
    }

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);

    const uint32_t max_surv = 8u << 20;
    const uint32_t gcap = (spec->row_count >= 10000000ULL) ? (1u << 21) : (1u << 19);
    const uint32_t dcap = dist_col ? (1u << 23) : 0u;
    const size_t need = 8192u + Align256(size_t(max_surv) * sizeof(uint32_t)) * 2u +
                        Align256(size_t(gcap) * sizeof(FlexGroupSlot)) +
                        Align256(size_t(gcap) * sizeof(uint16_t)) +
                        (dist_col ? (Align256(size_t(gcap) * sizeof(uint64_t)) +
                                     Align256(size_t(dcap) * sizeof(uint64_t)))
                                  : 0u) +
                        Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexContainsCand));
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream;

    BumpAlloc ba(sc.d_base, sc.d_cap);
    uint64_t *d_m1 = ba.Alloc<uint64_t>(256u);
    uint64_t *d_m2 = ba.Alloc<uint64_t>(256u);
    uint32_t *d_surv_rids = ba.Alloc<uint32_t>(max_surv);
    uint32_t *d_surv_slot = ba.Alloc<uint32_t>(max_surv);
    FlexGroupSlot *d_gt = ba.Alloc<FlexGroupSlot>(gcap);
    uint16_t *d_slot_to_win = ba.Alloc<uint16_t>(gcap);
    uint64_t *d_gdist = dist_col ? ba.Alloc<uint64_t>(gcap) : nullptr;
    uint64_t *d_dt = dist_col ? ba.Alloc<uint64_t>(dcap) : nullptr;
    FlexContainsCand *d_cands = ba.Alloc<FlexContainsCand>(kGroupedAggMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_meta = ba.Alloc<uint32_t>(4u); // [0]=surv_cnt, [1]=surv_ovf, [2]=retry, [3]=cand_cnt
    if (!d_m1 || !d_m2 || !d_surv_rids || !d_surv_slot || !d_gt || !d_slot_to_win || !d_cands ||
        !d_hist || !d_meta || (dist_col && (!d_gdist || !d_dt))) {
        return 1;
    }

    uint64_t h_m1[256]{}, h_m2[256]{};
    BuildShiftAndMask64(spec->like1_lit, spec->like1_len, false, h_m1);
    if (e_l2) BuildShiftAndMask64(spec->like2_lit, spec->like2_len, false, h_m2);

    if (hipMemcpyAsync(d_m1, h_m1, sizeof(h_m1), hipMemcpyHostToDevice, stream) != hipSuccess ||
        (e_l2 && hipMemcpyAsync(d_m2, h_m2, sizeof(h_m2), hipMemcpyHostToDevice, stream) !=
                     hipSuccess) ||
        hipMemsetAsync(d_meta, 0, 4u * sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    const unsigned fgrid =
        static_cast<unsigned>(std::min<uint64_t>((spec->row_count + 255ULL) / 256ULL, 4096ULL));
    FlexContainsFilterKernel<<<fgrid, 256, 0, stream>>>(
        spec->row_count, key_dev, spec->filter_key_nonempty ? 1 : 0, l1_dev, d_m1,
        static_cast<int>(spec->like1_len), spec->like1_negate ? 1 : 0, l2_dev, d_m2,
        e_l2 ? static_cast<int>(spec->like2_len) : 0, spec->like2_negate ? 1 : 0, d_surv_rids,
        max_surv, d_meta, d_meta + 1);

    uint32_t h_fmeta[2]{};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_fmeta, d_meta, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_fmeta[1] != 0u) return 1;
    const uint32_t surv_cnt = h_fmeta[0];
    if (surv_cnt == 0u) return 0;

    if (hipMemsetAsync(d_gt, 0, size_t(gcap) * sizeof(FlexGroupSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        (dist_col && (hipMemsetAsync(d_gdist, 0, size_t(gcap) * sizeof(uint64_t), stream) !=
                          hipSuccess ||
                      hipMemsetAsync(d_dt, 0, size_t(dcap) * sizeof(uint64_t), stream) !=
                          hipSuccess))) {
        return -1;
    }

    const unsigned sgrid = std::min<unsigned>(4096u, (surv_cnt + 255u) / 256u);
    FlexContainsGroupKernel<<<sgrid, 256, 0, stream>>>(
        key_dev, d_surv_rids, surv_cnt, d_gt, gcap - 1u, d_surv_slot, d_meta + 2);
    if (dist_col) {
        const DevFixedCol dev_d = MakeDevFixed(dist_col, RES_TR_IDENTITY);
        FlexContainsDistKernel<<<sgrid, 256, 0, stream>>>(
            d_surv_rids, d_surv_slot, surv_cnt, dev_d, d_dt, dcap - 1u, d_gdist, d_meta + 2);
    }

    const unsigned hgrid = std::min<unsigned>(2048u, (gcap + 255u) / 256u);
    FlexGroupHistKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, 1ULL, d_hist);

    uint32_t h_hist[64]{};
    uint32_t h_retry = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, sizeof(h_hist), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(&h_retry, d_meta + 2, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_retry != 0u) return 1;

    const unsigned window = spec->window;
    uint64_t total_above = 0ULL;
    uint64_t min_thresh = 1ULL;
    int stop_bin = -1;
    for (int b = 63; b >= 0; --b) {
        total_above += h_hist[b];
        if (total_above >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            stop_bin = b;
            break;
        }
    }
    if (total_above == 0ULL) return 0;

    if (total_above > kGroupedAggMaxCands && stop_bin >= 1) {
        uint64_t lo = min_thresh;
        uint64_t hi = (stop_bin < 63) ? ((2ULL << stop_bin) - 1ULL) : UINT64_MAX;
        uint64_t best_t = min_thresh;
        while (lo <= hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1u);
            if (hipMemsetAsync(d_meta + 3, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            FlexGroupCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, mid, d_meta + 3);
            uint32_t ge = 0u;
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&ge, d_meta + 3, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            if (ge >= window) {
                best_t = mid;
                if (mid == UINT64_MAX) break;
                lo = mid + 1ULL;
            } else {
                if (mid == 0ULL) break;
                hi = mid - 1ULL;
            }
        }
        min_thresh = best_t;
    }

    if (hipMemsetAsync(d_meta + 3, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    FlexContainsCollectKernel<<<hgrid, 256, 0, stream>>>(
        d_gt, d_gdist, gcap, min_thresh, d_cands, d_meta + 3);
    uint32_t cand_cnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&cand_cnt, d_meta + 3, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (cand_cnt == 0u) return 0;
    if (cand_cnt > kGroupedAggMaxCands) return 1;

    std::vector<FlexContainsCand> cands(cand_cnt);
    if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(FlexContainsCand),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    std::sort(cands.begin(), cands.end(), [](const FlexContainsCand &a, const FlexContainsCand &b) {
        return a.count > b.count;
    });
    const uint64_t cutoff = (cand_cnt > window) ? cands[window - 1u].count : 0ULL;
    uint32_t fetch_n = 0u;
    while (fetch_n < cand_cnt && (fetch_n < window || cands[fetch_n].count == cutoff)) {
        ++fetch_n;
        if (fetch_n >= 4096u && fetch_n >= window) break;
    }

    std::vector<uint32_t> krids(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) krids[i] = cands[i].row_id;
    std::vector<std::vector<uint8_t>> kstrs;
    std::vector<bool> knulls;
    if (!FetchFlexStringsByRowIds(key_dev, krids, stream, kstrs, knulls)) return -1;

    std::vector<uint32_t> order(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t ia, uint32_t ib) {
        if (cands[ia].count != cands[ib].count) return cands[ia].count > cands[ib].count;
        if (knulls[ia] != knulls[ib]) return !knulls[ia];
        return kstrs[ia] < kstrs[ib];
    });

    const unsigned take = std::min<unsigned>(window, fetch_n);
    std::vector<std::vector<uint8_t>> m0strs(take), m1strs(take);
    std::vector<bool> m0nulls(take, true), m1nulls(take, true);

    if (e_m0 || e_m1) {
        if (hipMemsetAsync(d_slot_to_win, 0xFF, size_t(gcap) * sizeof(uint16_t), stream) !=
            hipSuccess) {
            return -1;
        }
        for (unsigned w = 0u; w < take; ++w) {
            const uint16_t wval = static_cast<uint16_t>(w);
            const uint32_t slot = cands[order[w]].slot;
            if (hipMemcpyAsync(d_slot_to_win + slot, &wval, sizeof(uint16_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
        }
        if (e_m0 && !ComputeFlexMinForWinners(m0_dev, d_surv_rids, d_surv_slot, surv_cnt,
                                              d_slot_to_win, take, stream, m0strs, m0nulls)) {
            return -1;
        }
        if (e_m1 && !ComputeFlexMinForWinners(m1_dev, d_surv_rids, d_surv_slot, surv_cnt,
                                              d_slot_to_win, take, stream, m1strs, m1nulls)) {
            return -1;
        }
    }

    for (unsigned i = 0u; i < take; ++i) {
        const uint32_t idx = order[i];
        const auto &c = cands[idx];
        if (emit(user_ctx, kstrs[idx].empty() ? nullptr : kstrs[idx].data(),
                 static_cast<uint32_t>(kstrs[idx].size()), knulls[idx] ? 1 : 0,
                 m0strs[i].empty() ? nullptr : m0strs[i].data(),
                 static_cast<uint32_t>(m0strs[i].size()), m0nulls[i] ? 1 : 0,
                 m1strs[i].empty() ? nullptr : m1strs[i].data(),
                 static_cast<uint32_t>(m1strs[i].size()), m1nulls[i] ? 1 : 0, c.count,
                 c.distinct_cnt) != 0) {
            return -1;
        }
    }
    return 0;
}

} // namespace

// ============================================================================
// Public Operator 1: ResCompositeStrCountTopN
// ============================================================================
int ResCompositeStrCountTopN(uint64_t table_hash, uint64_t row_count,
                             uint32_t str_col_idx, int32_t filter_str_nonempty,
                             uint32_t num_int_keys, const uint32_t int_col_idx[2],
                             const int32_t int_transform[2], int32_t unordered_limit,
                             unsigned window, ResCompStrEmitFn emit, void *user_ctx) {
    if (!emit || !window || num_int_keys > 2u) return -1;
    if (row_count == 0ULL) return 0;
    if (row_count > 0xFFFFFFFEULL) return 1;
    if (num_int_keys > 0u && (!int_col_idx || !int_transform)) return -1;

    auto es = Store().Find({table_hash, row_count, str_col_idx, 0u});
    if (!es) return 1;

    std::shared_ptr<GpuColEntry> ef[2];
    std::shared_ptr<GpuFixedCol> ff[2];
    DevFixedCol dev_c[2]{};
    for (uint32_t k = 0u; k < num_int_keys; ++k) {
        const ColKey ikey{table_hash, row_count, int_col_idx[k], 0u};
        ef[k] = Store().Find(ikey);
        ff[k] = ResolveFixedColView(ikey, ef[k], nullptr);
        if (!ff[k] || !ff[k]->d_data) return 1;
        dev_c[k] = MakeDevFixed(ff[k].get(), int_transform[k]);
    }

    if (es->layout == COL_VARCHAR_NATIVE_COMP && es->vnative) {
        return RunCompositeStrCountTopNNative(*es->vnative, filter_str_nonempty, num_int_keys,
                                              dev_c, unordered_limit, window, emit, user_ctx);
    }

    if (es->layout != COL_VARCHAR_DICT || !es->vdict || !es->vdict->d_row_codes) return 1;
    const auto &scol = *es->vdict;

    if (filter_str_nonempty) {
        if (scol.empty_rows + scol.null_rows >= scol.total_rows) return 0;
        if (scol.d_ne_row_ids && scol.d_ne_codes && scol.ne_rows == 0u) return 0;
    }

    const bool use_sparse = (filter_str_nonempty != 0 && scol.d_ne_row_ids != nullptr &&
                             scol.d_ne_codes != nullptr);
    const uint64_t M = use_sparse ? static_cast<uint64_t>(scol.ne_rows) : row_count;
    if (M == 0ULL) return 0;

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);

    // ------------------------------------------------------------------------
    // FAST PATH 1: Unordered LIMIT (2-pass exact)
    // ------------------------------------------------------------------------
    if (unordered_limit != 0 && window <= 64u) {
        const size_t need_ul = Align256(64u * sizeof(CompKey)) +
                               Align256(64u * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need_ul)) return 1;
        hipStream_t stream = sc.stream;
        BumpAlloc ba(sc.d_base, sc.d_cap);
        CompKey *d_targets = ba.Alloc<CompKey>(64u);
        uint64_t *d_tcounts = ba.Alloc<uint64_t>(64u);
        uint32_t *d_num_t = ba.Alloc<uint32_t>(1u);
        if (!d_targets || !d_tcounts || !d_num_t) return 1;

        const uint32_t sample_n = static_cast<uint32_t>(std::min<uint64_t>(M, 65536ULL));
        if (hipMemsetAsync(d_num_t, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        if (use_sparse) {
            CompSeedTargetsKernel<true><<<1, 256, 0, stream>>>(
                scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, sample_n, 1,
                num_int_keys, dev_c[0], dev_c[1], window, d_targets, d_num_t);
        } else {
            CompSeedTargetsKernel<false><<<1, 256, 0, stream>>>(
                scol.d_row_codes, nullptr, nullptr, sample_n, filter_str_nonempty ? 1 : 0,
                num_int_keys, dev_c[0], dev_c[1], window, d_targets, d_num_t);
        }
        uint32_t *h_num_t = reinterpret_cast<uint32_t *>(sc.h_meta);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_num_t, d_num_t, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;

        if (*h_num_t == window) {
            if (hipMemsetAsync(d_tcounts, 0, size_t(window) * sizeof(uint64_t), stream) != hipSuccess)
                return -1;
            const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));
            if (use_sparse) {
                CompCountTargetsKernel<true><<<grid, 256, 0, stream>>>(
                    scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, 1,
                    num_int_keys, dev_c[0], dev_c[1], d_targets, window, d_tcounts);
            } else {
                CompCountTargetsKernel<false><<<grid, 256, 0, stream>>>(
                    scol.d_row_codes, nullptr, nullptr, M, filter_str_nonempty ? 1 : 0,
                    num_int_keys, dev_c[0], dev_c[1], d_targets, window, d_tcounts);
            }
            CompKey *h_targets = reinterpret_cast<CompKey *>(sc.h_meta);
            uint64_t *h_tcounts = reinterpret_cast<uint64_t *>(sc.h_meta + Align256(64u * sizeof(CompKey)));
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_targets, d_targets, size_t(window) * sizeof(CompKey),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_tcounts, d_tcounts, size_t(window) * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;

            // Copy out before FetchDictStringsBatch uses sc.h_meta!
            std::vector<CompKey> keys_host(h_targets, h_targets + window);
            std::vector<uint64_t> cnts_host(h_tcounts, h_tcounts + window);
            std::vector<uint32_t> codes(window);
            for (unsigned i = 0u; i < window; ++i) codes[i] = keys_host[i].scode;

            std::vector<std::vector<uint8_t>> strs;
            std::vector<bool> nulls;
            if (!FetchDictStringsBatch(scol, codes, strs, nulls, sc)) return -1;

            for (unsigned i = 0u; i < window; ++i) {
                const auto &k = keys_host[i];
                if (emit(user_ctx, k.k0, k.k1, k.kv,
                         strs[i].empty() ? nullptr : strs[i].data(),
                         static_cast<uint32_t>(strs[i].size()),
                         nulls[i] ? 1 : 0, cnts_host[i]) != 0)
                    return -1;
            }
            return 0;
        }
        // Fewer than `window` distinct keys in first 65536 rows: fall through to full table path!
    }

    // ------------------------------------------------------------------------
    // FAST PATH 1B: L2-Resident Heavy-Prefix Upper-Bound Sketch Pruning
    // Exact upper-bound sketch on the highest-cardinality int key skips 94-99% of rows
    // BEFORE reading secondary int keys, VARCHAR codes, or touching the small L2 hash table.
    // ------------------------------------------------------------------------
    if (!use_sparse && M > 20000000ULL && num_int_keys >= 1u && unordered_limit == 0 &&
        window <= 1024u) {
        uint64_t eff_span[2] = {0ULL, 0ULL};
        for (uint32_t k = 0u; k < num_int_keys; ++k) {
            if (int_transform[k] == RES_TR_EXTRACT_MINUTE_US) {
                eff_span[k] = 60ULL;
            } else if (ef[k]->fixed->max_val >= ef[k]->fixed->min_val) {
                uint64_t span = static_cast<uint64_t>(ef[k]->fixed->max_val) -
                                static_cast<uint64_t>(ef[k]->fixed->min_val);
                if (int_transform[k] == RES_TR_DATE_TRUNC_MINUTE_US) span /= 60000000ULL;
                eff_span[k] = span;
            } else {
                eff_span[k] = UINT64_MAX;
            }
        }
        const uint32_t sketch_key_idx =
            (num_int_keys == 2u && eff_span[1] > eff_span[0]) ? 1u : 0u;

        if (eff_span[sketch_key_idx] >= 256ULL) {
            uint32_t max_hcap = 1u << 23; // 8M slots (128 MiB) ceiling; Attempt 1 caps at 32-64 MiB
            auto calc_sketch_need = [](uint32_t mhc) -> size_t {
                return Align256(size_t(kCompSketchBuckets) * sizeof(uint32_t)) +
                       Align256(size_t(mhc) * sizeof(CompSketchSlot)) +
                       Align256(size_t(kGroupedAggMaxCands) * sizeof(CompCntCand)) + 16384u;
            };
            bool sketch_ok = sc.Ensure(calc_sketch_need(max_hcap));
            if (!sketch_ok) {
                max_hcap = 1u << 22;
                sketch_ok = sc.Ensure(calc_sketch_need(max_hcap));
            }
            if (sketch_ok) {
                hipStream_t stream = sc.stream;
                // Pre-allocate once so sc.d_base never reallocates and invalidates d_sketch!
                BumpAlloc ba(sc.d_base, sc.d_cap);
                uint32_t *d_sketch = ba.Alloc<uint32_t>(kCompSketchBuckets);
                CompSketchSlot *d_htable = ba.Alloc<CompSketchSlot>(max_hcap);
                CompCntCand *d_cands = ba.Alloc<CompCntCand>(kGroupedAggMaxCands);
                uint32_t *d_bin_cnt = ba.Alloc<uint32_t>(kCompSketchHistBins);
                uint64_t *d_bin_rows = ba.Alloc<uint64_t>(kCompSketchHistBins);
                uint32_t *d_shist = ba.Alloc<uint32_t>(32u);
                uint32_t *d_ge_cnt = ba.Alloc<uint32_t>(1u);
                uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
                uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);

                if (d_sketch && d_htable && d_cands && d_bin_cnt && d_bin_rows &&
                    d_shist && d_ge_cnt && d_retry && d_cand_cnt) {
                    if (hipMemsetAsync(d_sketch, 0, size_t(kCompSketchBuckets) * sizeof(uint32_t),
                                       stream) != hipSuccess ||
                        hipMemsetAsync(d_bin_cnt, 0, size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                       stream) != hipSuccess ||
                        hipMemsetAsync(d_bin_rows, 0,
                                       size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                       stream) != hipSuccess)
                        return -1;

                    const uint32_t s_grid =
                        static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));
                    CompSketchBuildKernel<<<s_grid, 256, 0, stream>>>(
                        M, dev_c[sketch_key_idx], d_sketch, kCompSketchMask);

                    const uint32_t sh_grid =
                        std::min<uint32_t>(2048u, (kCompSketchBuckets + 255u) / 256u);
                    CompSketchHistKernel<<<sh_grid, 256, 0, stream>>>(
                        d_sketch, kCompSketchBuckets, d_bin_cnt, d_bin_rows);

                    uint32_t *h_bc = reinterpret_cast<uint32_t *>(sc.h_meta);
                    uint64_t *h_br = reinterpret_cast<uint64_t *>(
                        sc.h_meta + Align256(size_t(kCompSketchHistBins) * sizeof(uint32_t)));
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(h_bc, d_bin_cnt,
                                       size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(h_br, d_bin_rows,
                                       size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess)
                        return -1;

                    // Copy out of sc.h_meta before subsequent D2H calls reuse it!
                    uint32_t bin_cnt[kCompSketchHistBins];
                    uint64_t bin_rows[kCompSketchHistBins];
                    std::memcpy(bin_cnt, h_bc, sizeof(bin_cnt));
                    std::memcpy(bin_rows, h_br, sizeof(bin_rows));

                    const uint64_t min_buckets =
                        std::max<uint64_t>(static_cast<uint64_t>(window) * 4ULL, 64ULL);
                    const uint64_t hard_max_rows = std::min<uint64_t>(15000000ULL, M / 4ULL);
                    const uint64_t goal_buckets =
                        (num_int_keys == 1u)
                            ? std::max<uint64_t>(static_cast<uint64_t>(window) * 8ULL, 256ULL)
                            : std::max<uint64_t>(static_cast<uint64_t>(window) * 16ULL, 512ULL);
                    const uint64_t goal_rows =
                        (num_int_keys == 1u) ? std::min<uint64_t>(2000000ULL, M / 20ULL)
                                             : std::min<uint64_t>(4500000ULL, M / 15ULL);
                    const uint64_t soft_max_rows = std::min<uint64_t>(8000000ULL, M / 8ULL);

                    uint64_t other_split = 1ULL;
                    if (num_int_keys == 2u) {
                        const uint32_t other_idx = 1u - sketch_key_idx;
                        other_split = (eff_span[other_idx] <= 128ULL)
                                          ? std::max<uint64_t>(eff_span[other_idx] + 1ULL, 2ULL)
                                          : 32ULL;
                    }

                    uint64_t cum_buckets = 0ULL;
                    uint64_t cum_rows = 0ULL;
                    uint32_t bw_lb = 0u;
                    int chosen_bin = -1;
                    for (int bin = static_cast<int>(kCompSketchHistBins) - 1; bin >= 8; --bin) {
                        if (bin_cnt[bin] == 0u) continue;
                        if (chosen_bin >= 8 && cum_rows + bin_rows[bin] > hard_max_rows) {
                            break;
                        }
                        cum_buckets += bin_cnt[bin];
                        cum_rows += bin_rows[bin];
                        chosen_bin = bin;
                        const uint32_t cur_lb = CompSketchBinLbHost(bin);
                        if (bw_lb == 0u && cum_buckets >= window) bw_lb = cur_lb;
                        if (num_int_keys == 1u) {
                            if (cum_buckets >= min_buckets &&
                                (cum_buckets >= goal_buckets || cum_rows >= goal_rows)) {
                                break;
                            }
                        } else {
                            const uint32_t t_pigeon =
                                (bw_lb > 0u)
                                    ? std::max<uint32_t>(
                                          4u, static_cast<uint32_t>(bw_lb / other_split))
                                    : 4u;
                            if ((cum_buckets >= goal_buckets && cum_rows >= goal_rows &&
                                 cur_lb <= t_pigeon) ||
                                (cum_buckets >= min_buckets && cum_rows >= soft_max_rows)) {
                                break;
                            }
                        }
                    }

                    if (chosen_bin >= 8 && cum_buckets > 0ULL && cum_rows > 0ULL &&
                        cum_rows <= hard_max_rows) {
                        uint32_t cur_thresh = CompSketchBinLbHost(chosen_bin);
                        uint64_t cur_est_rows = cum_rows;
                        uint32_t cur_hcap = 16384u;
                        const uint32_t att0_max_hcap = std::min<uint32_t>(
                            max_hcap, (cur_est_rows <= 8000000ULL) ? (1u << 21) : (1u << 22));
                        while (cur_hcap < att0_max_hcap &&
                               static_cast<uint64_t>(cur_hcap) < cur_est_rows * 2ULL) {
                            cur_hcap <<= 1u;
                        }

                        for (int attempt = 0; attempt < 2; ++attempt) {
                            if (hipMemsetAsync(d_htable, 0, size_t(cur_hcap) * sizeof(CompSketchSlot),
                                               stream) != hipSuccess ||
                                hipMemsetAsync(d_shist, 0, 32u * sizeof(uint32_t), stream) !=
                                    hipSuccess ||
                                hipMemsetAsync(d_ge_cnt, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess ||
                                hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess)
                                return -1;

                            if (num_int_keys == 1u) {
                                CompSketchPrunedInsertKernel<1u, 0u><<<s_grid, 256, 0, stream>>>(
                                    scol.d_row_codes, M, filter_str_nonempty ? 1 : 0,
                                    dev_c[0], dev_c[1], d_sketch, kCompSketchMask, cur_thresh,
                                    d_htable, cur_hcap - 1u, d_retry);
                            } else if (sketch_key_idx == 0u) {
                                CompSketchPrunedInsertKernel<2u, 0u><<<s_grid, 256, 0, stream>>>(
                                    scol.d_row_codes, M, filter_str_nonempty ? 1 : 0,
                                    dev_c[0], dev_c[1], d_sketch, kCompSketchMask, cur_thresh,
                                    d_htable, cur_hcap - 1u, d_retry);
                            } else {
                                CompSketchPrunedInsertKernel<2u, 1u><<<s_grid, 256, 0, stream>>>(
                                    scol.d_row_codes, M, filter_str_nonempty ? 1 : 0,
                                    dev_c[0], dev_c[1], d_sketch, kCompSketchMask, cur_thresh,
                                    d_htable, cur_hcap - 1u, d_retry);
                            }

                            const uint32_t th_grid =
                                std::min<uint32_t>(2048u, (cur_hcap + 255u) / 256u);
                            CompSketchTblHistKernel<<<th_grid, 256, 0, stream>>>(
                                d_htable, cur_hcap, cur_thresh, d_shist, d_ge_cnt);

                            uint32_t *h_shist_p = reinterpret_cast<uint32_t *>(sc.h_meta);
                            uint32_t *h_ge_p = reinterpret_cast<uint32_t *>(sc.h_meta + 256u);
                            uint32_t *h_rt_p = reinterpret_cast<uint32_t *>(sc.h_meta + 512u);
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_shist_p, d_shist, 32u * sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipMemcpyAsync(h_ge_p, d_ge_cnt, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipMemcpyAsync(h_rt_p, d_retry, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess)
                                return -1;

                            uint32_t shist[32];
                            std::memcpy(shist, h_shist_p, sizeof(shist));
                            const uint32_t ge_cnt = *h_ge_p;
                            const uint32_t rt_flag = *h_rt_p;

                            if (rt_flag != 0u) {
                                if (attempt == 0 && cur_hcap < max_hcap) {
                                    cur_hcap = max_hcap;
                                    continue;
                                }
                                break;
                            }

                            if (ge_cnt >= window) {
                                // 100% MATHEMATICALLY EXACT: every group with count >= cur_thresh
                                // has d_sketch[b] >= cur_thresh and is present with exact count!
                                uint64_t total_above = 0ULL;
                                int stop_bin = 0;
                                for (int b = 31; b >= 0; --b) {
                                    total_above += shist[b];
                                    if (total_above >= window) {
                                        stop_bin = b;
                                        break;
                                    }
                                }
                                const uint32_t bin_lb = 1u << stop_bin;
                                uint32_t min_thresh = std::max<uint32_t>(cur_thresh, bin_lb);
                                const bool need_bsearch =
                                    (bin_lb > cur_thresh) ? (total_above > kGroupedAggMaxCands)
                                                          : (ge_cnt > kGroupedAggMaxCands);
                                if (need_bsearch) {
                                    uint32_t lo = min_thresh;
                                    uint32_t hi =
                                        (stop_bin < 31) ? ((2u << stop_bin) - 1u) : UINT32_MAX;
                                    uint32_t best_t = min_thresh;
                                    uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta);
                                    while (lo <= hi) {
                                        const uint32_t mid = lo + ((hi - lo) >> 1);
                                        if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t),
                                                           stream) != hipSuccess)
                                            return -1;
                                        CompSketchTblCountGeKernel<<<th_grid, 256, 0, stream>>>(
                                            d_htable, cur_hcap, mid, d_cand_cnt);
                                        if (hipGetLastError() != hipSuccess ||
                                            hipMemcpyAsync(h_tmp, d_cand_cnt, sizeof(uint32_t),
                                                           hipMemcpyDeviceToHost, stream) !=
                                                hipSuccess ||
                                            hipStreamSynchronize(stream) != hipSuccess)
                                            return -1;
                                        if (*h_tmp >= window) {
                                            best_t = mid;
                                            if (mid == UINT32_MAX) break;
                                            lo = mid + 1u;
                                        } else {
                                            if (mid == 0u) break;
                                            hi = mid - 1u;
                                        }
                                    }
                                    min_thresh = best_t;
                                }

                                if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess)
                                    return -1;
                                CompSketchTblCollectKernel<<<th_grid, 256, 0, stream>>>(
                                    d_htable, cur_hcap, min_thresh, scol.d_row_codes, num_int_keys,
                                    dev_c[0], dev_c[1], d_cands, d_cand_cnt);
                                uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta);
                                if (hipGetLastError() != hipSuccess ||
                                    hipMemcpyAsync(h_cc, d_cand_cnt, sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipStreamSynchronize(stream) != hipSuccess)
                                    return -1;
                                const uint32_t cand_cnt = *h_cc;
                                if (cand_cnt == 0u) return 0;
                                if (cand_cnt > kGroupedAggMaxCands) return 1;

                                std::vector<CompCntCand> cands(cand_cnt);
                                const size_t cbytes = size_t(cand_cnt) * sizeof(CompCntCand);
                                if (cbytes <= sc.h_meta_cap) {
                                    if (hipMemcpyAsync(sc.h_meta, d_cands, cbytes,
                                                       hipMemcpyDeviceToHost, stream) !=
                                            hipSuccess ||
                                        hipStreamSynchronize(stream) != hipSuccess)
                                        return -1;
                                    std::memcpy(cands.data(), sc.h_meta, cbytes);
                                } else {
                                    if (hipMemcpyAsync(cands.data(), d_cands, cbytes,
                                                       hipMemcpyDeviceToHost, stream) !=
                                            hipSuccess ||
                                        hipStreamSynchronize(stream) != hipSuccess)
                                        return -1;
                                }
                                return EmitCompCntCandsTopN(scol, num_int_keys, window, cands, sc,
                                                            emit, user_ctx);
                            }

                            // Witness-Guided Exact Retry: if Attempt 0 found >= window exact
                            // composite groups, their window-th count C_w is a GUARANTEED lower
                            // bound on the true window-th count, so T_retry = C_w succeeds in 1 pass!
                            if (attempt == 1) break;
                            uint64_t cum_all = 0ULL;
                            int w_bin = -1;
                            for (int b = 31; b >= 0; --b) {
                                cum_all += shist[b];
                                if (cum_all >= window) {
                                    w_bin = b;
                                    break;
                                }
                            }
                            uint32_t next_thresh = 0u;
                            if (w_bin >= 0) {
                                const uint32_t witness_lb = 1u << w_bin;
                                next_thresh = witness_lb;
                                if (cum_all <= kGroupedAggMaxCands) {
                                    if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) !=
                                        hipSuccess)
                                        return -1;
                                    uint32_t *d_wcnts = reinterpret_cast<uint32_t *>(d_cands);
                                    CompSketchTblCollectCountsKernel<<<th_grid, 256, 0, stream>>>(
                                        d_htable, cur_hcap, witness_lb, d_wcnts, d_cand_cnt);
                                    uint32_t *h_wn = reinterpret_cast<uint32_t *>(sc.h_meta);
                                    if (hipGetLastError() != hipSuccess ||
                                        hipMemcpyAsync(h_wn, d_cand_cnt, sizeof(uint32_t),
                                                       hipMemcpyDeviceToHost, stream) !=
                                            hipSuccess ||
                                        hipStreamSynchronize(stream) != hipSuccess)
                                        return -1;
                                    const uint32_t wcnt = *h_wn;
                                    if (wcnt >= window && wcnt <= kGroupedAggMaxCands &&
                                        size_t(wcnt) * sizeof(uint32_t) <= sc.h_meta_cap) {
                                        uint32_t *h_wc = reinterpret_cast<uint32_t *>(sc.h_meta);
                                        if (hipMemcpyAsync(h_wc, d_wcnts,
                                                           size_t(wcnt) * sizeof(uint32_t),
                                                           hipMemcpyDeviceToHost, stream) !=
                                                hipSuccess ||
                                            hipStreamSynchronize(stream) != hipSuccess)
                                            return -1;
                                        std::nth_element(h_wc, h_wc + (window - 1u), h_wc + wcnt,
                                                         [](uint32_t a, uint32_t b) { return a > b; });
                                        next_thresh = h_wc[window - 1u];
                                    }
                                }
                            } else {
                                next_thresh = std::max<uint32_t>(4u, cur_thresh >> 3);
                            }

                            if (next_thresh < 4u || next_thresh >= cur_thresh) break;
                            const int sbin = CompSketchHistBinHost(next_thresh);
                            uint64_t retry_rows = 0ULL;
                            for (int j = sbin; j < static_cast<int>(kCompSketchHistBins); ++j) {
                                retry_rows += bin_rows[j];
                            }
                            const uint64_t max_retry_rows =
                                std::min<uint64_t>(25000000ULL, M / 3ULL);
                            if (retry_rows == 0ULL || retry_rows > max_retry_rows) break;

                            cur_thresh = next_thresh;
                            cur_est_rows = retry_rows;
                            cur_hcap = 16384u;
                            const uint32_t att1_max_hcap = std::min<uint32_t>(
                                max_hcap,
                                (cur_est_rows <= 6000000ULL)
                                    ? (1u << 21)
                                    : ((cur_est_rows <= 14000000ULL) ? (1u << 22) : max_hcap));
                            while (cur_hcap < att1_max_hcap &&
                                   static_cast<uint64_t>(cur_hcap) < cur_est_rows * 2ULL) {
                                cur_hcap <<= 1u;
                            }
                        }
                    }
                }
            }
        }
        // Pathological uniform distribution or overflow -> fall through cleanly to Fast Path 3!
    }

    // ------------------------------------------------------------------------
    // FAST PATH 2A: Inline 64-bit Packed Direct Table (M <= 20M, narrow/0 int key)
    // Zero HBM pointer chasing; uses 1<<24 (256 MiB) for M <= 15M with auto-grow to 1<<25 on retry.
    // ------------------------------------------------------------------------
    const bool use_bloom = (M > 20000000ULL);
    bool can_pack64 = false;
    int64_t pack_base_min = 0LL;
    if (!use_bloom) {
        if (num_int_keys == 0u) {
            can_pack64 = true;
        } else if (num_int_keys == 1u) {
            if (int_transform[0] == RES_TR_EXTRACT_MINUTE_US) {
                can_pack64 = true;
                pack_base_min = 0LL;
            } else if (int_transform[0] == RES_TR_IDENTITY &&
                       ef[0]->fixed->max_val >= ef[0]->fixed->min_val) {
                const uint64_t span = static_cast<uint64_t>(ef[0]->fixed->max_val) -
                                      static_cast<uint64_t>(ef[0]->fixed->min_val);
                if (span <= 0x3FFFFFFFULL) {
                    can_pack64 = true;
                    pack_base_min = ef[0]->fixed->min_val;
                }
            }
        }
    }

    if (can_pack64) {
        uint32_t pcap = 4096u;
        const uint32_t max_pcap = (M > 15000000ULL) ? (1u << 25) : (1u << 24);
        while (pcap < max_pcap && static_cast<uint64_t>(pcap) < M * 2ULL) pcap <<= 1u;

        for (int pattempt = 0; pattempt < 2; ++pattempt) {
            const size_t pneed = Align256(size_t(pcap) * sizeof(CompPackedSlot)) +
                                 Align256(size_t(kGroupedAggMaxCands) * sizeof(CompCntCand)) + 8192u;
            if (!sc.Ensure(pneed)) {
                if (pattempt == 0 && pcap > (1u << 24)) {
                    pcap = 1u << 24;
                    if (!sc.Ensure(Align256(size_t(pcap) * sizeof(CompPackedSlot)) +
                                   Align256(size_t(kGroupedAggMaxCands) * sizeof(CompCntCand)) + 8192u))
                        return 1;
                } else {
                    return 1;
                }
            }

            hipStream_t stream = sc.stream;
            const uint32_t pgrid =
                static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));
            BumpAlloc ba(sc.d_base, sc.d_cap);
            CompPackedSlot *d_ptable = ba.Alloc<CompPackedSlot>(pcap);
            CompCntCand *d_pcands = ba.Alloc<CompCntCand>(kGroupedAggMaxCands);
            uint32_t *d_phist = ba.Alloc<uint32_t>(32u);
            uint32_t *d_pretry = ba.Alloc<uint32_t>(1u);
            uint32_t *d_pcand_cnt = ba.Alloc<uint32_t>(1u);
            if (!d_ptable || !d_pcands || !d_phist || !d_pretry || !d_pcand_cnt) return 1;

            if (hipMemsetAsync(d_ptable, 0, size_t(pcap) * sizeof(CompPackedSlot), stream) !=
                    hipSuccess ||
                hipMemsetAsync(d_phist, 0, 32u * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_pretry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_pcand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                return -1;

            if (use_sparse) {
                if (num_int_keys == 1u) {
                    CompPackedInsertKernel<true, true><<<pgrid, 256, 0, stream>>>(
                        scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, 1, dev_c[0],
                        pack_base_min, d_ptable, pcap - 1u, d_pretry);
                } else {
                    CompPackedInsertKernel<true, false><<<pgrid, 256, 0, stream>>>(
                        scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, 1, dev_c[0],
                        pack_base_min, d_ptable, pcap - 1u, d_pretry);
                }
            } else {
                if (num_int_keys == 1u) {
                    CompPackedInsertKernel<false, true><<<pgrid, 256, 0, stream>>>(
                        scol.d_row_codes, nullptr, nullptr, M, filter_str_nonempty ? 1 : 0,
                        dev_c[0], pack_base_min, d_ptable, pcap - 1u, d_pretry);
                } else {
                    CompPackedInsertKernel<false, false><<<pgrid, 256, 0, stream>>>(
                        scol.d_row_codes, nullptr, nullptr, M, filter_str_nonempty ? 1 : 0,
                        dev_c[0], pack_base_min, d_ptable, pcap - 1u, d_pretry);
                }
            }

            const uint32_t phgrid = std::min<uint32_t>(2048u, (pcap + 255u) / 256u);
            CompPackedHistKernel<<<phgrid, 256, 0, stream>>>(d_ptable, pcap, d_phist);
            uint32_t *h_phist = reinterpret_cast<uint32_t *>(sc.h_meta);
            uint32_t *h_pretry = reinterpret_cast<uint32_t *>(sc.h_meta + 256u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_phist, d_phist, 32u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipMemcpyAsync(h_pretry, d_pretry, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            if (*h_pretry != 0u) {
                if (pattempt == 0 && pcap < (1u << 25)) {
                    pcap = 1u << 25;
                    continue;
                }
                return 1;
            }

            uint64_t total_above = 0ULL;
            uint32_t min_thresh = 1u;
            int stop_bin = -1;
            for (int b = 31; b >= 0; --b) {
                total_above += h_phist[b];
                if (total_above >= window) {
                    min_thresh = 1u << b;
                    stop_bin = b;
                    break;
                }
            }
            if (total_above == 0ULL) return 0;

            if (total_above > kGroupedAggMaxCands && stop_bin >= 1) {
                uint32_t lo = min_thresh;
                uint32_t hi = (stop_bin < 31) ? ((2u << stop_bin) - 1u) : UINT32_MAX;
                uint32_t best_t = min_thresh;
                uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta);
                while (lo <= hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    if (hipMemsetAsync(d_pcand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                        return -1;
                    CompPackedCountGeKernel<<<phgrid, 256, 0, stream>>>(d_ptable, pcap, mid,
                                                                        d_pcand_cnt);
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(h_tmp, d_pcand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                       stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess)
                        return -1;
                    if (*h_tmp >= window) {
                        best_t = mid;
                        if (mid == UINT32_MAX) break;
                        lo = mid + 1u;
                    } else {
                        if (mid == 0u) break;
                        hi = mid - 1u;
                    }
                }
                min_thresh = best_t;
            }

            if (hipMemsetAsync(d_pcand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            CompPackedCollectKernel<<<phgrid, 256, 0, stream>>>(
                d_ptable, pcap, min_thresh, (num_int_keys == 1u) ? 1 : 0, pack_base_min, d_pcands,
                d_pcand_cnt);
            uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_cc, d_pcand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            const uint32_t cand_cnt = *h_cc;
            if (cand_cnt == 0u) return 0;
            if (cand_cnt > kGroupedAggMaxCands) return 1;

            std::vector<CompCntCand> cands(cand_cnt);
            const size_t cbytes = size_t(cand_cnt) * sizeof(CompCntCand);
            if (cbytes <= sc.h_meta_cap) {
                if (hipMemcpyAsync(sc.h_meta, d_pcands, cbytes, hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
                std::memcpy(cands.data(), sc.h_meta, cbytes);
            } else {
                if (hipMemcpyAsync(cands.data(), d_pcands, cbytes, hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
            }
            return EmitCompCntCandsTopN(scol, num_int_keys, window, cands, sc, emit, user_ctx);
        }
        return 1;
    }

    // ------------------------------------------------------------------------
    // FAST PATH 2B (Direct Table, M <= 20M) vs FAST PATH 3 (2-Stage Bloom Fallback, M > 20M)
    // ------------------------------------------------------------------------
    constexpr uint32_t kBloomWords = 1u << 25; // 128 MiB -> 1 << 30 bits
    constexpr uint32_t kBloomMask = (1u << 30) - 1u;

    uint32_t cap = 4096u;
    if (use_bloom) {
        cap = 1u << 25; // 33.55M slots * 16B = 512 MiB
    } else {
        const uint32_t max_cap = (M >= 8000000ULL) ? (1u << 25) : (1u << 24);
        while (cap < max_cap && static_cast<uint64_t>(cap) < M * 2ULL) cap <<= 1u;
    }

    auto calc_need = [&](uint32_t try_cap) -> size_t {
        const size_t tbl_b = Align256(size_t(try_cap) * sizeof(CompCntSlot));
        const size_t cand_b = Align256(size_t(kGroupedAggMaxCands) * sizeof(CompCntCand));
        const size_t aux_b = 8192u;
        if (use_bloom) {
            // Stage 1: [bloomB (128M), bloomA (128M)]. Stage 2: [bloomB (128M), table (tbl_b), cands, aux].
            const size_t b_bytes = Align256(size_t(kBloomWords) * sizeof(uint32_t));
            return b_bytes + std::max(b_bytes, tbl_b + cand_b + aux_b);
        }
        return tbl_b + cand_b + aux_b;
    };

    if (!sc.Ensure(calc_need(cap))) {
        if (cap > (1u << 24)) {
            cap = 1u << 24;
            if (!sc.Ensure(calc_need(cap))) return 1;
        } else {
            return 1;
        }
    }

    hipStream_t stream = sc.stream;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));
    uint32_t *d_bloomB = nullptr;
    CompCntSlot *d_table = nullptr;
    CompCntCand *d_cands = nullptr;
    uint32_t *d_hist = nullptr;
    uint32_t *d_retry = nullptr;
    uint32_t *d_cand_cnt = nullptr;

    if (use_bloom) {
        const size_t b_bytes = Align256(size_t(kBloomWords) * sizeof(uint32_t));
        d_bloomB = reinterpret_cast<uint32_t *>(sc.d_base);
        uint32_t *d_bloomA = reinterpret_cast<uint32_t *>(sc.d_base + b_bytes);
        if (hipMemsetAsync(d_bloomB, 0, b_bytes * 2u, stream) != hipSuccess) return -1;

        if (use_sparse) {
            CompBloomMarkKernel<true><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, 1,
                num_int_keys, dev_c[0], dev_c[1], d_bloomA, d_bloomB, kBloomMask);
        } else {
            CompBloomMarkKernel<false><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, nullptr, nullptr, M, filter_str_nonempty ? 1 : 0,
                num_int_keys, dev_c[0], dev_c[1], d_bloomA, d_bloomB, kBloomMask);
        }

        // Stage 2 reuses d_bloomA's memory right after d_bloomB!
        BumpAlloc ba(sc.d_base + b_bytes, sc.d_cap - b_bytes);
        d_table = ba.Alloc<CompCntSlot>(cap);
        d_cands = ba.Alloc<CompCntCand>(kGroupedAggMaxCands);
        d_hist = ba.Alloc<uint32_t>(64u);
        d_retry = ba.Alloc<uint32_t>(1u);
        d_cand_cnt = ba.Alloc<uint32_t>(1u);
    } else {
        BumpAlloc ba(sc.d_base, sc.d_cap);
        d_table = ba.Alloc<CompCntSlot>(cap);
        d_cands = ba.Alloc<CompCntCand>(kGroupedAggMaxCands);
        d_hist = ba.Alloc<uint32_t>(64u);
        d_retry = ba.Alloc<uint32_t>(1u);
        d_cand_cnt = ba.Alloc<uint32_t>(1u);
    }
    if (!d_table || !d_cands || !d_hist || !d_retry || !d_cand_cnt) return 1;

    if (hipMemsetAsync(d_table, 0, size_t(cap) * sizeof(CompCntSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    if (use_bloom) {
        if (use_sparse) {
            CompCntInsertKernel<true, true><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, 1,
                num_int_keys, dev_c[0], dev_c[1], d_bloomB, kBloomMask, d_table, cap - 1u, d_retry);
        } else {
            CompCntInsertKernel<false, true><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, nullptr, nullptr, M, filter_str_nonempty ? 1 : 0,
                num_int_keys, dev_c[0], dev_c[1], d_bloomB, kBloomMask, d_table, cap - 1u, d_retry);
        }
    } else {
        if (use_sparse) {
            CompCntInsertKernel<true, false><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, 1,
                num_int_keys, dev_c[0], dev_c[1], nullptr, 0u, d_table, cap - 1u, d_retry);
        } else {
            CompCntInsertKernel<false, false><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, nullptr, nullptr, M, filter_str_nonempty ? 1 : 0,
                num_int_keys, dev_c[0], dev_c[1], nullptr, 0u, d_table, cap - 1u, d_retry);
        }
    }

    const uint32_t hgrid = std::min<uint32_t>(1024u, (cap + 255u) / 256u);
    CompCntHistKernel<<<hgrid, 256, 0, stream>>>(d_table, cap, d_hist);
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta);
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta + 512u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_retry) return 1;

    const int min_bin = use_bloom ? 1 : 0; // Bloom guarantees exactness ONLY for count >= 2!
    uint64_t total_above = 0ULL;
    uint64_t min_thresh = use_bloom ? 2ULL : 1ULL;
    int stop_bin = -1;
    for (int b = 63; b >= min_bin; --b) {
        total_above += h_hist[b];
        if (total_above >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            stop_bin = b;
            break;
        }
    }
    if (use_bloom && total_above < window) return 1;
    if (total_above == 0ULL) return 0;

    // Refine threshold via binary search if the stop bin has > kGroupedAggMaxCands groups.
    if (total_above > kGroupedAggMaxCands && stop_bin >= 1) {
        uint64_t lo = min_thresh;
        uint64_t hi = (stop_bin < 63) ? ((2ULL << stop_bin) - 1ULL) : UINT64_MAX;
        uint64_t best_t = min_thresh;
        uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta);
        while (lo <= hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1);
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            CompCntCountGeKernel<<<hgrid, 256, 0, stream>>>(d_table, cap, mid, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_tmp, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            if (*h_tmp >= window) {
                best_t = mid;
                if (mid == UINT64_MAX) break;
                lo = mid + 1ULL;
            } else {
                if (mid == 0ULL) break;
                hi = mid - 1ULL;
            }
        }
        min_thresh = best_t;
    }

    if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    CompCntCollectKernel<<<hgrid, 256, 0, stream>>>(
        d_table, cap, min_thresh, scol.d_row_codes, num_int_keys, dev_c[0], dev_c[1],
        d_cands, d_cand_cnt);
    uint32_t cand_cnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&cand_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (cand_cnt == 0u) return 0;
    if (cand_cnt > kGroupedAggMaxCands) return 1;

    std::vector<CompCntCand> cands(cand_cnt);
    if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(CompCntCand),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    return EmitCompCntCandsTopN(scol, num_int_keys, window, cands, sc, emit, user_ctx);
}

// ============================================================================
// Public Operator 2: ResStrDistinctGroupAgg
// ============================================================================
int ResStrDistinctGroupAgg(uint64_t table_hash, uint64_t row_count,
                           uint32_t str_col_idx, int32_t filter_str_nonempty,
                           uint32_t int_key_col_idx, uint32_t distinct_col_idx,
                           unsigned window, ResStrDistEmitFn emit, void *user_ctx) {
    if (!emit || !window) return -1;
    if (row_count == 0ULL) return 0;
    if (row_count > 0xFFFFFFFEULL) return 1;

    auto es = Store().Find({table_hash, row_count, str_col_idx, 0u});
    const ColKey dkey{table_hash, row_count, distinct_col_idx, 0u};
    auto ed = Store().Find(dkey);
    if (!es || !ed) return 1;
    auto fd = ResolveFixedColView(dkey, ed, nullptr);
    if (!fd || !fd->d_data) return 1;

    const DevFixedCol dev_d = MakeDevFixed(fd.get(), RES_TR_IDENTITY);

    const bool has_ikey = (int_key_col_idx != kNoCol);
    std::shared_ptr<GpuColEntry> ei;
    std::shared_ptr<GpuFixedCol> fi;
    DevFixedCol dev_i{};
    if (has_ikey) {
        const ColKey ikey{table_hash, row_count, int_key_col_idx, 0u};
        ei = Store().Find(ikey);
        fi = ResolveFixedColView(ikey, ei, nullptr);
        if (!fi || !fi->d_data) return 1;
        dev_i = MakeDevFixed(fi.get(), RES_TR_IDENTITY);
    }

    if (es->layout == COL_VARCHAR_NATIVE_COMP && es->vnative) {
        return RunStrDistinctGroupAggNative(*es->vnative, filter_str_nonempty, has_ikey, dev_i,
                                            dev_d, window, emit, user_ctx);
    }

    if (es->layout != COL_VARCHAR_DICT || !es->vdict || !es->vdict->d_row_codes) return 1;
    const auto &scol = *es->vdict;

    if (filter_str_nonempty) {
        if (scol.empty_rows + scol.null_rows >= scol.total_rows) return 0;
        if (scol.d_ne_row_ids && scol.d_ne_codes && scol.ne_rows == 0u) return 0;
    }

    const bool use_sparse = (filter_str_nonempty != 0 && scol.d_ne_row_ids != nullptr &&
                             scol.d_ne_codes != nullptr);
    const uint64_t M = use_sparse ? static_cast<uint64_t>(scol.ne_rows) : row_count;
    if (M == 0ULL) return 0;

    // Dedup table sizing: <=6M -> 1<<24 (64 MiB); <=16M -> 1<<25 (128 MiB); 100M -> 1<<26 (256 MiB)
    const uint32_t max_dcap = (M >= 30000000ULL) ? (1u << 26)
                                                 : ((M >= 8000000ULL) ? (1u << 25) : (1u << 24));
    uint32_t dcap = 4096u;
    while (dcap < max_dcap && static_cast<uint64_t>(dcap) < M * 2ULL) dcap <<= 1u;

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));

    std::vector<StrDistCand> cands;

    if (!has_ikey) {
        // --------------------------------------------------------------------
        // FAST PATH A: Single VARCHAR key -> dense d_group_dist[U + 2]
        // --------------------------------------------------------------------
        if (scol.num_unique > (1u << 26) || row_count >= 0x7FFFFFFFULL) return 1;
        const uint32_t num_slots = scol.num_unique + 2u;
        const size_t need = Align256(size_t(dcap) * sizeof(uint32_t)) +
                            Align256(size_t(num_slots) * sizeof(uint32_t)) +
                            Align256(size_t(kGroupedAggMaxCands) * sizeof(StrDistCand)) + 8192u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream;

        BumpAlloc ba(sc.d_base, sc.d_cap);
        uint32_t *d_seen = ba.Alloc<uint32_t>(dcap);
        uint32_t *d_gdist = ba.Alloc<uint32_t>(num_slots);
        StrDistCand *d_cands = ba.Alloc<StrDistCand>(kGroupedAggMaxCands);
        uint32_t *d_hist = ba.Alloc<uint32_t>(33u);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
        uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
        if (!d_seen || !d_gdist || !d_cands || !d_hist || !d_retry || !d_cand_cnt) return 1;

        if (hipMemsetAsync(d_seen, 0, size_t(dcap) * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_gdist, 0, size_t(num_slots) * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_hist, 0, 33u * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
            return -1;

        if (use_sparse) {
            StrDistDenseKernel<true><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, scol.num_unique, 1,
                dev_d, d_seen, dcap - 1u, d_gdist, d_retry);
        } else {
            StrDistDenseKernel<false><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, nullptr, nullptr, M, scol.num_unique, filter_str_nonempty ? 1 : 0,
                dev_d, d_seen, dcap - 1u, d_gdist, d_retry);
        }

        const uint32_t hgrid = std::min<uint32_t>(1024u, (num_slots + 255u) / 256u);
        StrDistDenseHistKernel<<<hgrid, 256, 0, stream>>>(d_gdist, num_slots, d_hist);
        uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta);
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta + 256u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_hist, d_hist, 33u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (*h_retry) return 1;

        uint64_t total_above = 0ULL;
        uint64_t min_thresh = 0ULL;
        int stop_bin = -1;
        for (int b = 32; b >= 0; --b) {
            total_above += h_hist[b];
            if (total_above >= window) {
                min_thresh = (b == 0) ? 0ULL : (1ULL << (b - 1));
                stop_bin = b;
                break;
            }
        }
        if (total_above == 0ULL) return 0;

        if (total_above > kGroupedAggMaxCands && stop_bin >= 2) {
            uint64_t lo = min_thresh;
            uint64_t hi = (1ULL << stop_bin) - 1ULL;
            uint64_t best_t = min_thresh;
            uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta);
            while (lo <= hi) {
                const uint64_t mid = lo + ((hi - lo) >> 1);
                if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
                StrDistDenseCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gdist, num_slots, mid, d_cand_cnt);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_tmp, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
                if (*h_tmp >= window) {
                    best_t = mid;
                    lo = mid + 1ULL;
                } else {
                    if (mid == 0ULL) break;
                    hi = mid - 1ULL;
                }
            }
            min_thresh = best_t;
        }

        if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        StrDistDenseCollectKernel<<<hgrid, 256, 0, stream>>>(
            d_gdist, num_slots, scol.num_unique, min_thresh, d_cands, d_cand_cnt);
        uint32_t cand_cnt = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&cand_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (cand_cnt == 0u) return 0;
        if (cand_cnt > kGroupedAggMaxCands) return 1;

        cands.resize(cand_cnt);
        if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(StrDistCand),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
    } else {
        // --------------------------------------------------------------------
        // FAST PATH B: (int_key, str_key) -> dedup + small spin-free group table
        // --------------------------------------------------------------------
        const auto &icol = *ei->fixed;
        const uint32_t max_gcap = (M >= 20000000ULL) ? (1u << 23) : (1u << 21);
        uint64_t est_groups = M;
        if (icol.max_val >= icol.min_val) {
            const uint64_t span = static_cast<uint64_t>(icol.max_val) - static_cast<uint64_t>(icol.min_val);
            if (span < 65536ULL && scol.num_unique < 65536u) {
                const uint64_t prod = (span + 2ULL) * (static_cast<uint64_t>(scol.num_unique) + 2ULL);
                if (prod < est_groups) est_groups = prod;
            }
        }
        uint32_t gcap = 4096u;
        while (gcap < max_gcap && static_cast<uint64_t>(gcap) < est_groups * 4ULL) gcap <<= 1u;

        const size_t need = Align256(size_t(dcap) * sizeof(uint32_t)) +
                            Align256(size_t(gcap) * sizeof(StrDistGrpSlot)) +
                            Align256(size_t(kGroupedAggMaxCands) * sizeof(StrDistCand)) + 8192u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream;

        BumpAlloc ba(sc.d_base, sc.d_cap);
        uint32_t *d_seen = ba.Alloc<uint32_t>(dcap);
        StrDistGrpSlot *d_gtable = ba.Alloc<StrDistGrpSlot>(gcap);
        StrDistCand *d_cands = ba.Alloc<StrDistCand>(kGroupedAggMaxCands);
        uint32_t *d_hist = ba.Alloc<uint32_t>(65u);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
        uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
        if (!d_seen || !d_gtable || !d_cands || !d_hist || !d_retry || !d_cand_cnt) return 1;

        if (hipMemsetAsync(d_seen, 0, size_t(dcap) * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_gtable, 0, size_t(gcap) * sizeof(StrDistGrpSlot), stream) != hipSuccess ||
            hipMemsetAsync(d_hist, 0, 65u * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
            return -1;

        if (use_sparse) {
            StrDistPairKernel<true><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, scol.d_ne_row_ids, scol.d_ne_codes, M, 1,
                dev_i, dev_d, d_seen, dcap - 1u, d_gtable, gcap - 1u, d_retry);
        } else {
            StrDistPairKernel<false><<<grid, 256, 0, stream>>>(
                scol.d_row_codes, nullptr, nullptr, M, filter_str_nonempty ? 1 : 0,
                dev_i, dev_d, d_seen, dcap - 1u, d_gtable, gcap - 1u, d_retry);
        }

        const uint32_t hgrid = std::min<uint32_t>(1024u, (gcap + 255u) / 256u);
        StrDistPairHistKernel<<<hgrid, 256, 0, stream>>>(d_gtable, gcap, d_hist);
        uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta);
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta + 512u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_hist, d_hist, 65u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (*h_retry) return 1;

        uint64_t total_above = 0ULL;
        uint64_t min_thresh = 0ULL;
        int stop_bin = -1;
        for (int b = 64; b >= 0; --b) {
            total_above += h_hist[b];
            if (total_above >= window) {
                min_thresh = (b == 0) ? 0ULL : (1ULL << (b - 1));
                stop_bin = b;
                break;
            }
        }
        if (total_above == 0ULL) return 0;

        if (total_above > kGroupedAggMaxCands && stop_bin >= 2) {
            uint64_t lo = min_thresh;
            uint64_t hi = (stop_bin < 64) ? ((1ULL << stop_bin) - 1ULL) : UINT64_MAX;
            uint64_t best_t = min_thresh;
            uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta);
            while (lo <= hi) {
                const uint64_t mid = lo + ((hi - lo) >> 1);
                if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
                StrDistPairCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gtable, gcap, mid, d_cand_cnt);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_tmp, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
                if (*h_tmp >= window) {
                    best_t = mid;
                    if (mid == UINT64_MAX) break;
                    lo = mid + 1ULL;
                } else {
                    if (mid == 0ULL) break;
                    hi = mid - 1ULL;
                }
            }
            min_thresh = best_t;
        }

        if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
        StrDistPairCollectKernel<<<hgrid, 256, 0, stream>>>(
            d_gtable, gcap, min_thresh, scol.d_row_codes, dev_i, d_cands, d_cand_cnt);
        uint32_t cand_cnt = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&cand_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (cand_cnt == 0u) return 0;
        if (cand_cnt > kGroupedAggMaxCands) return 1;

        cands.resize(cand_cnt);
        if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(StrDistCand),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
    }

    // Sort candidates, D2H ONLY winning strings, deterministic tie-break, emit!
    std::sort(cands.begin(), cands.end(), [](const StrDistCand &a, const StrDistCand &b) {
        return a.distinct_cnt > b.distinct_cnt;
    });
    const uint32_t cand_cnt = static_cast<uint32_t>(cands.size());
    const uint64_t cutoff = (cand_cnt > window) ? cands[window - 1u].distinct_cnt : 0ULL;
    uint32_t fetch_n = 0u;
    while (fetch_n < cand_cnt && (fetch_n < window || cands[fetch_n].distinct_cnt == cutoff)) {
        ++fetch_n;
        if (fetch_n >= 4096u && fetch_n >= window) break;
    }

    std::vector<uint32_t> codes(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) codes[i] = cands[i].scode;
    std::vector<std::vector<uint8_t>> strs;
    std::vector<bool> nulls;
    if (!FetchDictStringsBatch(scol, codes, strs, nulls, sc)) return -1;

    std::vector<uint32_t> order(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t ia, uint32_t ib) {
        const auto &a = cands[ia];
        const auto &b = cands[ib];
        if (a.distinct_cnt != b.distinct_cnt) return a.distinct_cnt > b.distinct_cnt;
        if (has_ikey) {
            if (a.ikey_is_null != b.ikey_is_null) return a.ikey_is_null == 0;
            if (!a.ikey_is_null && a.ikey != b.ikey) return a.ikey < b.ikey;
        }
        if (nulls[ia] != nulls[ib]) return !nulls[ia];
        return strs[ia] < strs[ib];
    });

    const unsigned take = std::min<unsigned>(window, fetch_n);
    for (unsigned i = 0u; i < take; ++i) {
        const uint32_t idx = order[i];
        const auto &c = cands[idx];
        if (emit(user_ctx, c.ikey, c.ikey_is_null,
                 strs[idx].empty() ? nullptr : strs[idx].data(),
                 static_cast<uint32_t>(strs[idx].size()),
                 nulls[idx] ? 1 : 0, c.distinct_cnt) != 0)
            return -1;
    }
    return 0;
}

// ============================================================================
// Public Operator 3: ResContainsGroupedAgg
// ============================================================================
int ResContainsGroupedAgg(const ResContainsGroupSpec *spec,
                          ResContainsGroupEmitFn emit, void *user_ctx) {
    if (!spec || !emit || !spec->window || !spec->like1_lit ||
        spec->like1_len == 0u || spec->like1_len > 64u)
        return -1;
    if (spec->like2_col_idx != kNoCol &&
        (!spec->like2_lit || spec->like2_len == 0u || spec->like2_len > 64u))
        return -1;
    if (spec->row_count == 0ULL) return 0;
    if (spec->row_count > 0xFFFFFFFEULL) return 1;

    const uint64_t th = spec->table_hash;
    const uint64_t rc = spec->row_count;

    auto e_key = Store().Find({th, rc, spec->key_str_col_idx, 0u});
    auto e_l1 = Store().Find({th, rc, spec->like1_col_idx, 0u});
    if (!e_key || !e_l1) return 1;

    std::shared_ptr<GpuColEntry> e_l2, e_m0, e_m1, e_dist;
    std::shared_ptr<GpuFixedCol> f_dist;
    if (spec->like2_col_idx != kNoCol) {
        e_l2 = Store().Find({th, rc, spec->like2_col_idx, 0u});
        if (!e_l2) return 1;
    }
    if (spec->min0_str_col_idx != kNoCol) {
        e_m0 = Store().Find({th, rc, spec->min0_str_col_idx, 0u});
        if (!e_m0) return 1;
    }
    if (spec->min1_str_col_idx != kNoCol) {
        e_m1 = Store().Find({th, rc, spec->min1_str_col_idx, 0u});
        if (!e_m1) return 1;
    }
    const GpuFixedCol *dist_col = nullptr;
    if (spec->distinct_col_idx != kNoCol) {
        const ColKey dkey{th, rc, spec->distinct_col_idx, 0u};
        e_dist = Store().Find(dkey);
        f_dist = ResolveFixedColView(dkey, e_dist, nullptr);
        if (!f_dist || !f_dist->d_data) return 1;
        dist_col = f_dist.get();
    }

    auto is_native_str = [](const std::shared_ptr<GpuColEntry> &e) {
        return e && e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative;
    };
    if (is_native_str(e_key) || is_native_str(e_l1) || is_native_str(e_l2) || is_native_str(e_m0) ||
        is_native_str(e_m1)) {
        return RunContainsGroupedAggFlex(spec, e_key.get(), e_l1.get(), e_l2.get(), e_m0.get(),
                                         e_m1.get(), dist_col, emit, user_ctx);
    }

    if (e_key->layout != COL_VARCHAR_DICT || !e_key->vdict || !e_key->vdict->d_row_codes) return 1;
    if (e_l1->layout != COL_VARCHAR_DICT || !e_l1->vdict || !e_l1->vdict->d_row_codes) return 1;
    if (e_l1->vdict->num_unique > 0u &&
        (!e_l1->vdict->d_dict_bytes || !e_l1->vdict->d_dict_off || !e_l1->vdict->d_dict_len))
        return 1;

    const GpuVarcharDictCol *key_col = e_key->vdict.get();
    const GpuVarcharDictCol *l1_col = e_l1->vdict.get();
    const GpuVarcharDictCol *l2_col = nullptr;
    const GpuVarcharDictCol *m0_col = nullptr;
    const GpuVarcharDictCol *m1_col = nullptr;

    if (e_l2) {
        if (e_l2->layout != COL_VARCHAR_DICT || !e_l2->vdict || !e_l2->vdict->d_row_codes) return 1;
        if (e_l2->vdict->num_unique > 0u &&
            (!e_l2->vdict->d_dict_bytes || !e_l2->vdict->d_dict_off || !e_l2->vdict->d_dict_len))
            return 1;
        l2_col = e_l2->vdict.get();
    }
    if (e_m0) {
        if (e_m0->layout != COL_VARCHAR_DICT || !e_m0->vdict || !e_m0->vdict->d_row_codes) return 1;
        if (e_m0->vdict->num_unique > 0u &&
            (!e_m0->vdict->d_dict_bytes || !e_m0->vdict->d_dict_off || !e_m0->vdict->d_dict_len))
            return 1;
        m0_col = e_m0->vdict.get();
    }
    if (e_m1) {
        if (e_m1->layout != COL_VARCHAR_DICT || !e_m1->vdict || !e_m1->vdict->d_row_codes) return 1;
        if (e_m1->vdict->num_unique > 0u &&
            (!e_m1->vdict->d_dict_bytes || !e_m1->vdict->d_dict_off || !e_m1->vdict->d_dict_len))
            return 1;
        m1_col = e_m1->vdict.get();
    }

    if (spec->filter_key_nonempty) {
        if (key_col->empty_rows + key_col->null_rows >= key_col->total_rows) return 0;
        if (key_col->d_ne_row_ids && key_col->d_ne_codes && key_col->ne_rows == 0u) return 0;
    }

    const bool use_sparse = (spec->filter_key_nonempty != 0 && key_col->d_ne_row_ids != nullptr &&
                             key_col->d_ne_codes != nullptr);
    const uint64_t M = use_sparse ? static_cast<uint64_t>(key_col->ne_rows) : rc;
    if (M == 0ULL) return 0;

    // Bitmask words for like1 dictionary (aligned to multiple of 8 words for 256-thread blocks).
    const uint32_t nw1_raw = (l1_col->num_unique + 32u) / 32u;
    const uint32_t nw1 = std::max<uint32_t>(8u, (nw1_raw + 7u) & ~7u);

    auto &sc = Scratch();
    std::lock_guard<std::mutex> lk(sc.mu);

    // Pre-size scratch ONCE so Phase 2 NEVER reallocates and invalidates d_surv_rids!
    uint32_t max_surv = 8u << 20;  // 8M surviving rows (32 MiB)
    uint32_t max_gcap = 1u << 22;  // 4M groups (192 MiB)
    uint32_t max_dcap = dist_col ? (1u << 25) : 0u; // 33M dist slots (128 MiB)

    auto calc_need = [&](uint32_t ms, uint32_t mg, uint32_t md) -> size_t {
        size_t b = 4096u; // pats, shifts, counters, hist, retry
        b += 2u * Align256(size_t(nw1) * sizeof(uint32_t)); // active1_bits + match1_bits
        b += Align256(size_t(ms) * sizeof(uint32_t));      // surv_rids1
        if (l2_col) b += Align256(size_t(ms) * sizeof(uint32_t)); // surv_rids2
        if (dist_col) b += Align256(size_t(ms) * sizeof(uint32_t)); // surv_gslot
        b += Align256(size_t(mg) * sizeof(ContainsGrpSlot));
        if (md > 0u) b += Align256(size_t(md) * sizeof(uint32_t));
        b += Align256(size_t(kGroupedAggMaxCands) * sizeof(ContainsGrpCand));
        return b;
    };

    if (!sc.Ensure(calc_need(max_surv, max_gcap, max_dcap))) {
        // Fallback budget for smaller VRAM GPUs
        max_surv = 1u << 20;
        max_gcap = 1u << 20;
        max_dcap = dist_col ? (1u << 22) : 0u;
        if (!sc.Ensure(calc_need(max_surv, max_gcap, max_dcap))) return 1;
    }

    hipStream_t stream = sc.stream;
    BumpAlloc ba(sc.d_base, sc.d_cap);
    uint8_t *d_pat1 = ba.Alloc<uint8_t>(64u);
    uint8_t *d_shift1 = ba.Alloc<uint8_t>(256u);
    uint8_t *d_pat2 = ba.Alloc<uint8_t>(64u);
    uint8_t *d_shift2 = ba.Alloc<uint8_t>(256u);
    uint32_t *d_active1_bits = ba.Alloc<uint32_t>(nw1);
    uint32_t *d_match1_bits = ba.Alloc<uint32_t>(nw1);
    uint32_t *d_surv1 = ba.Alloc<uint32_t>(max_surv);
    uint32_t *d_surv2 = l2_col ? ba.Alloc<uint32_t>(max_surv) : nullptr;
    uint32_t *d_surv_gslot = dist_col ? ba.Alloc<uint32_t>(max_surv) : nullptr;
    ContainsGrpSlot *d_grp = ba.Alloc<ContainsGrpSlot>(max_gcap);
    uint32_t *d_dist_owners = (max_dcap > 0u) ? ba.Alloc<uint32_t>(max_dcap) : nullptr;
    ContainsGrpCand *d_cands = ba.Alloc<ContainsGrpCand>(kGroupedAggMaxCands);
    uint32_t *d_surv_cnt = ba.Alloc<uint32_t>(2u);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    if (!d_pat1 || !d_shift1 || !d_pat2 || !d_shift2 || !d_active1_bits || !d_match1_bits ||
        !d_surv1 || (l2_col && !d_surv2) || (dist_col && (!d_surv_gslot || !d_dist_owners)) ||
        !d_grp || !d_cands || !d_surv_cnt || !d_hist || !d_retry || !d_cand_cnt)
        return 1;

    // Stage Horspool256 tables in pinned sc.h_meta and upload async
    uint8_t *h_pat1 = sc.h_meta;
    uint8_t *h_shift1 = sc.h_meta + 64u;
    uint8_t *h_pat2 = sc.h_meta + 320u;
    uint8_t *h_shift2 = sc.h_meta + 384u;
    PrepareHorspool256(spec->like1_lit, spec->like1_len, h_pat1, h_shift1);
    if (hipMemcpyAsync(d_pat1, h_pat1, 64u, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_shift1, h_shift1, 256u, hipMemcpyHostToDevice, stream) != hipSuccess)
        return -1;
    if (l2_col) {
        PrepareHorspool256(spec->like2_lit, spec->like2_len, h_pat2, h_shift2);
        if (hipMemcpyAsync(d_pat2, h_pat2, 64u, hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_shift2, h_shift2, 256u, hipMemcpyHostToDevice, stream) != hipSuccess)
            return -1;
    }

    if (hipMemsetAsync(d_match1_bits, 0, size_t(nw1) * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_surv_cnt, 0, 2u * sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    // ------------------------------------------------------------------------
    // Step 1 & 2: Sparse-First Active Marking + DictContains256 + Compact like1
    // ------------------------------------------------------------------------
    const uint32_t scan_grid = static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));
    if (l1_col->num_unique > 0u) {
        const uint32_t dgrid = ((l1_col->num_unique + 1u) + 255u) / 256u;
        if (use_sparse) {
            if (hipMemsetAsync(d_active1_bits, 0, size_t(nw1) * sizeof(uint32_t), stream) != hipSuccess)
                return -1;
            MarkActiveCodesKernel<<<scan_grid, 256, 0, stream>>>(
                key_col->d_ne_row_ids, key_col->ne_rows, l1_col->d_row_codes,
                l1_col->num_unique, d_active1_bits);
            ActiveDictContainsKernel<true><<<dgrid, 256, 0, stream>>>(
                MakeDevDictBytes(l1_col), d_active1_bits, d_match1_bits, nw1,
                d_pat1, d_shift1, static_cast<int>(spec->like1_len));
        } else if (l1_col->dict_nbytes <= static_cast<uint64_t>(INT32_MAX) &&
                   l1_col->num_unique <= 1000000000u) {
            // Direct TileLang AOT kernel on full dictionary!
            tcr_res_dict_contains_bits_kernel<<<dgrid, 256, kSmem_tcr_res_dict_contains_bits, stream>>>(
                const_cast<uchar *>(l1_col->d_dict_bytes),
                const_cast<uint *>(l1_col->d_dict_len),
                const_cast<uint *>(l1_col->d_dict_off),
                d_match1_bits,
                const_cast<uchar *>(d_pat1),
                const_cast<uchar *>(d_shift1),
                static_cast<int>(l1_col->dict_nbytes),
                static_cast<int>(nw1),
                static_cast<int>(l1_col->num_unique),
                static_cast<int>(spec->like1_len),
                static_cast<int>(l1_col->num_unique + 1u));
        } else {
            ActiveDictContainsKernel<false><<<dgrid, 256, 0, stream>>>(
                MakeDevDictBytes(l1_col), nullptr, d_match1_bits, nw1,
                d_pat1, d_shift1, static_cast<int>(spec->like1_len));
        }
    }

    if (use_sparse) {
        CompactLike1Kernel<true><<<scan_grid, 256, 0, stream>>>(
            key_col->d_row_codes, key_col->d_ne_row_ids, M, 1,
            l1_col->d_row_codes, l1_col->num_unique, d_match1_bits, spec->like1_negate ? 1 : 0,
            d_surv1, max_surv, d_surv_cnt);
    } else {
        CompactLike1Kernel<false><<<scan_grid, 256, 0, stream>>>(
            key_col->d_row_codes, nullptr, M, spec->filter_key_nonempty ? 1 : 0,
            l1_col->d_row_codes, l1_col->num_unique, d_match1_bits, spec->like1_negate ? 1 : 0,
            d_surv1, max_surv, d_surv_cnt);
    }

    uint32_t *h_scnt = reinterpret_cast<uint32_t *>(sc.h_meta + 1024u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_scnt, d_surv_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    uint32_t s_cnt = *h_scnt;
    if (s_cnt == 0u) return 0;
    if (s_cnt > max_surv) return 1;

    uint32_t *d_surv = d_surv1;

    // ------------------------------------------------------------------------
    // Step 3: Optional like2 filter directly on surviving row_ids!
    // ------------------------------------------------------------------------
    if (l2_col) {
        const uint32_t l2_grid = std::min<uint32_t>(2048u, (s_cnt + 255u) / 256u);
        FilterLike2CompactKernel<<<l2_grid, 256, 0, stream>>>(
            d_surv1, s_cnt, l2_col->d_row_codes, MakeDevDictBytes(l2_col),
            d_pat2, d_shift2, static_cast<int>(spec->like2_len), spec->like2_negate ? 1 : 0,
            d_surv2, max_surv, d_surv_cnt + 1u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_scnt + 1u, d_surv_cnt + 1u, sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        s_cnt = h_scnt[1];
        if (s_cnt == 0u) return 0;
        if (s_cnt > max_surv) return 1;
        d_surv = d_surv2;
    }

    // ------------------------------------------------------------------------
    // Step 4: Grouped Aggregation on d_surv[0..s_cnt-1] (COUNT, MIN0, MIN1, DISTINCT)
    // ------------------------------------------------------------------------
    uint32_t gcap = 4096u;
    while (gcap < max_gcap && static_cast<uint64_t>(gcap) < static_cast<uint64_t>(s_cnt) * 2ULL) {
        gcap <<= 1u;
    }
    const uint32_t igrid = std::min<uint32_t>(1024u, (gcap + 255u) / 256u);
    InitContainsGrpKernel<<<igrid, 256, 0, stream>>>(d_grp, gcap);
    if (hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    const uint32_t sgrid = std::min<uint32_t>(2048u, (s_cnt + 255u) / 256u);
    ContainsGrpInsertKernel<<<sgrid, 256, 0, stream>>>(
        d_surv, s_cnt, key_col->d_row_codes,
        m0_col ? 1 : 0, m0_col ? m0_col->d_row_codes : nullptr, MakeDevDictBytes(m0_col),
        m1_col ? 1 : 0, m1_col ? m1_col->d_row_codes : nullptr, MakeDevDictBytes(m1_col),
        dist_col ? 1 : 0, d_surv_gslot,
        d_grp, gcap - 1u, d_retry);

    if (dist_col) {
        uint32_t dcap = 4096u;
        while (dcap < max_dcap && static_cast<uint64_t>(dcap) < static_cast<uint64_t>(s_cnt) * 4ULL) {
            dcap <<= 1u;
        }
        if (hipMemsetAsync(d_dist_owners, 0, size_t(dcap) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;
        ContainsGrpDistinctKernel<<<sgrid, 256, 0, stream>>>(
            d_surv, d_surv_gslot, s_cnt, MakeDevFixed(dist_col, RES_TR_IDENTITY),
            d_dist_owners, dcap - 1u, d_grp, d_retry);
    }

    // ------------------------------------------------------------------------
    // Step 5: Histogram + Collect Top-window + D2H ONLY winning strings!
    // ------------------------------------------------------------------------
    ContainsGrpHistKernel<<<igrid, 256, 0, stream>>>(d_grp, gcap, d_hist);
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta);
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta + 512u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_retry) return 1;

    const unsigned window = spec->window;
    uint64_t total_above = 0ULL;
    uint64_t min_thresh = 1ULL;
    int stop_bin = -1;
    for (int b = 63; b >= 0; --b) {
        total_above += h_hist[b];
        if (total_above >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            stop_bin = b;
            break;
        }
    }
    if (total_above == 0ULL) return 0;

    if (total_above > kGroupedAggMaxCands && stop_bin >= 1) {
        uint64_t lo = min_thresh;
        uint64_t hi = (stop_bin < 63) ? ((2ULL << stop_bin) - 1ULL) : UINT64_MAX;
        uint64_t best_t = min_thresh;
        uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta);
        while (lo <= hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1);
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ContainsGrpCountGeKernel<<<igrid, 256, 0, stream>>>(d_grp, gcap, mid, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_tmp, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            if (*h_tmp >= window) {
                best_t = mid;
                if (mid == UINT64_MAX) break;
                lo = mid + 1ULL;
            } else {
                if (mid == 0ULL) break;
                hi = mid - 1ULL;
            }
        }
        min_thresh = best_t;
    }

    if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    ContainsGrpCollectKernel<<<igrid, 256, 0, stream>>>(d_grp, gcap, min_thresh, d_cands, d_cand_cnt);
    uint32_t cand_cnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&cand_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (cand_cnt == 0u) return 0;
    if (cand_cnt > kGroupedAggMaxCands) return 1;

    std::vector<ContainsGrpCand> cands(cand_cnt);
    if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(ContainsGrpCand),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    std::sort(cands.begin(), cands.end(), [](const ContainsGrpCand &a, const ContainsGrpCand &b) {
        return a.count > b.count;
    });
    const uint64_t cutoff = (cand_cnt > window) ? cands[window - 1u].count : 0ULL;
    uint32_t fetch_n = 0u;
    while (fetch_n < cand_cnt && (fetch_n < window || cands[fetch_n].count == cutoff)) {
        ++fetch_n;
        if (fetch_n >= 4096u && fetch_n >= window) break;
    }

    // Decode key codes (key_enc: 1 => 0 "", 2 => 0xFFFFFFFF NULL, else key_enc - 2u)
    std::vector<uint32_t> kcodes(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) {
        const uint32_t ke = cands[i].key_enc;
        kcodes[i] = (ke == 1u) ? 0u : ((ke == 2u) ? 0xFFFFFFFFu : (ke - 2u));
    }
    std::vector<std::vector<uint8_t>> kstrs;
    std::vector<bool> knulls;
    if (!FetchDictStringsBatch(*key_col, kcodes, kstrs, knulls, sc)) return -1;

    std::vector<uint32_t> order(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t ia, uint32_t ib) {
        if (cands[ia].count != cands[ib].count) return cands[ia].count > cands[ib].count;
        if (knulls[ia] != knulls[ib]) return !knulls[ia];
        return kstrs[ia] < kstrs[ib];
    });

    const unsigned take = std::min<unsigned>(window, fetch_n);
    // D2H MIN0 and MIN1 strings ONLY for the final `take` winning groups!
    std::vector<std::vector<uint8_t>> m0strs(take), m1strs(take);
    std::vector<bool> m0nulls(take, true), m1nulls(take, true);
    if (m0_col) {
        std::vector<uint32_t> m0codes(take);
        for (unsigned i = 0u; i < take; ++i) {
            const uint32_t cp1 = cands[order[i]].min0_cp1;
            m0codes[i] = (cp1 == 0u) ? 0xFFFFFFFFu : (cp1 - 1u);
        }
        if (!FetchDictStringsBatch(*m0_col, m0codes, m0strs, m0nulls, sc)) return -1;
    }
    if (m1_col) {
        std::vector<uint32_t> m1codes(take);
        for (unsigned i = 0u; i < take; ++i) {
            const uint32_t cp1 = cands[order[i]].min1_cp1;
            m1codes[i] = (cp1 == 0u) ? 0xFFFFFFFFu : (cp1 - 1u);
        }
        if (!FetchDictStringsBatch(*m1_col, m1codes, m1strs, m1nulls, sc)) return -1;
    }

    for (unsigned i = 0u; i < take; ++i) {
        const uint32_t idx = order[i];
        const auto &c = cands[idx];
        if (emit(user_ctx,
                 kstrs[idx].empty() ? nullptr : kstrs[idx].data(),
                 static_cast<uint32_t>(kstrs[idx].size()),
                 knulls[idx] ? 1 : 0,
                 m0strs[i].empty() ? nullptr : m0strs[i].data(),
                 static_cast<uint32_t>(m0strs[i].size()),
                 m0nulls[i] ? 1 : 0,
                 m1strs[i].empty() ? nullptr : m1strs[i].data(),
                 static_cast<uint32_t>(m1strs[i].size()),
                 m1nulls[i] ? 1 : 0,
                 c.count, c.distinct_cnt) != 0)
            return -1;
    }
    return 0;
}

} // namespace tqex_gpu_store_internal
