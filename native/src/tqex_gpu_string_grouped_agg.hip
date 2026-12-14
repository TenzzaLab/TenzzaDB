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

// Portable Wave32 (CUDA / RDNA) + Wave64 (CDNA) device primitives (file-local).
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ unsigned SgaLaneId() {
    return threadIdx.x & static_cast<unsigned>(warpSize - 1);
}
template <class T>
__device__ __forceinline__ T SgaSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up(val, delta);
}
template <class T>
__device__ __forceinline__ T SgaAtomicLoadRelaxed(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
__device__ __forceinline__ unsigned SgaLaneId() {
    return threadIdx.x & 31u;
}
template <class T>
__device__ __forceinline__ T SgaSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T SgaAtomicLoadRelaxed(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

// Per-thread interval cache for timestamp transforms (skips redundant 64-bit divisions).
struct SgaMinuteTransformCacheDev {
    bool valid = false;
    int64_t min_lo = 0LL;
    int64_t tr_val = 0LL;

    __device__ __forceinline__ int64_t Eval(int64_t raw, int32_t tr) {
        if (tr == RES_TR_IDENTITY) return raw;
        constexpr int64_t kUsPerSec = 1000000LL;
        constexpr int64_t kUsPerMin = 60000000LL;
        constexpr int64_t kUsPerHour = 3600000000LL;
        constexpr int64_t kUsPerDay = 86400000000LL;
        if (tr == RES_TR_DATE_TRUNC_SECOND_US || tr == RES_TR_DATE_TRUNC_MINUTE_US ||
            tr == RES_TR_DATE_TRUNC_HOUR_US) {
            if (raw == INT64_MAX || raw <= -INT64_MAX) return raw;
            const int64_t step = (tr == RES_TR_DATE_TRUNC_SECOND_US)
                                     ? kUsPerSec
                                     : ((tr == RES_TR_DATE_TRUNC_MINUTE_US) ? kUsPerMin : kUsPerHour);
            if (valid && raw >= min_lo &&
                min_lo <= (INT64_MAX - step) && raw < min_lo + step) {
                return tr_val;
            }
            int64_t q = raw / step;
            if (raw < 0 && (raw % step) != 0) --q;
            const int64_t trunc_v = q * step;
            if (q > (INT64_MIN / step) && q < (INT64_MAX / step)) {
                min_lo = trunc_v;
                tr_val = trunc_v;
                valid = true;
            } else {
                valid = false;
            }
            return trunc_v;
        }
        if (tr == RES_TR_DATE_TRUNC_DAY_DAYS) {
            if (raw == INT64_MAX) return 2147483647LL;
            if (raw == -INT64_MAX) return -2147483647LL;
            if (raw == INT64_MIN) return -2147483648LL;
            if (valid && raw >= min_lo &&
                min_lo <= (INT64_MAX - kUsPerDay) && raw < min_lo + kUsPerDay) {
                return tr_val;
            }
            int64_t q = raw / kUsPerDay;
            if (raw < 0 && (raw % kUsPerDay) != 0) --q;
            if (q > (INT64_MIN / kUsPerDay) && q < (INT64_MAX / kUsPerDay)) {
                min_lo = q * kUsPerDay;
                tr_val = q;
                valid = true;
            } else {
                valid = false;
            }
            return q;
        }
        if (tr == RES_TR_EXTRACT_MINUTE_US) {
            if (valid && raw >= min_lo &&
                min_lo <= (INT64_MAX - kUsPerMin) && raw < min_lo + kUsPerMin) {
                return tr_val;
            }
            int64_t mins = raw / kUsPerMin;
            if (raw < 0 && (raw % kUsPerMin) != 0) --mins;
            if (mins > (INT64_MIN / kUsPerMin) && mins < (INT64_MAX / kUsPerMin)) {
                min_lo = mins * kUsPerMin;
                valid = true;
            } else {
                valid = false;
            }
            const int64_t m = mins % 60LL;
            tr_val = (m < 0) ? (m + 60LL) : m;
            return tr_val;
        }
        return TransformIntDev(raw, tr);
    }
};

// Lightweight per-column repeat-access counter for lazy hash side-index attachment.
static uint32_t BumpSgaVNativeAccessCount(const GpuVarcharNativeCompCol &col) {
    struct Entry {
        uint64_t sig = 0ULL;
        uint32_t count = 0u;
    };
    static std::mutex mu;
    static Entry ring[64];
    static uint32_t cursor = 0u;
    const uint64_t sig =
        (reinterpret_cast<uintptr_t>(&col) ^ (col.total_rows * 0x9E3779B97F4A7C15ULL) ^
         (static_cast<uint64_t>(col.vram_bytes) * 0xBF58476D1CE4E5B9ULL)) |
        1ULL;
    std::lock_guard<std::mutex> lk(mu);
    for (auto &ent : ring) {
        if (ent.sig == sig) return ent.count++;
    }
    ring[cursor & 63u] = {sig, 1u};
    ++cursor;
    return 0u;
}

// Batch D2H helper for COL_VARCHAR_DICT codes.
// code == 0xFFFFFFFFu => NULL; code == 0u => empty string ""; 1..U => dict entry.
static bool FetchDictStringsBatch(const GpuVarcharDictCol &col,
                                  const std::vector<uint32_t> &codes,
                                  std::vector<std::vector<uint8_t>> &out_strs,
                                  std::vector<bool> &out_nulls,
                                  tqex_arena_pool::ExecSlotLease &sc) {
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

    hipStream_t stream = sc.stream();
    const bool use_meta_ol = (need_idx.size() * 2u * sizeof(uint32_t) <= sc.h_meta_cap());
    uint32_t *h_ol = use_meta_ol ? reinterpret_cast<uint32_t *>(sc.h_meta()) : nullptr;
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

    const bool stage_meta = (total_bytes <= sc.h_meta_cap());
    uint64_t pos = 0;
    for (size_t k = 0; k < need_idx.size(); ++k) {
        const size_t i = need_idx[k];
        const uint32_t len = lens[i];
        if (!len) continue;
        if (stage_meta) {
            if (hipMemcpyAsync(sc.h_meta() + pos, col.d_dict_bytes + offs[i], len,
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
            out_strs[i].assign(sc.h_meta() + pos, sc.h_meta() + pos + len);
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
__launch_bounds__(256)
__global__ void CompSketchBuildKernel(uint64_t n, DevFixedCol c_sk,
                                      uint32_t *__restrict__ sketch,
                                      uint32_t sketch_mask) {
    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (n + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    uint32_t prev_b = 0xFFFFFFFFu;
    uint32_t prev_c = 0u;
    for (uint64_t i = blk_start + threadIdx.x; i < blk_end; i += 256ULL) {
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
                                tqex_arena_pool::ExecSlotLease &sc, ResCompStrEmitFn emit,
                                void *user_ctx) {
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
                                     std::vector<bool> &out_nulls,
                                     uint8_t *scratch_dev = nullptr, size_t scratch_cap = 0u,
                                     uint8_t *h_meta = nullptr, size_t h_meta_cap = 0u) {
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
        Align256(size_t(n) * sizeof(uint32_t)) * 3u + Align256(size_t(n) * sizeof(uint8_t)) + 256u;
    LocalDevBuf meta_buf;
    uint8_t *meta_base = nullptr;
    size_t meta_avail = 0u;
    if (scratch_dev && scratch_cap >= meta_bytes) {
        meta_base = scratch_dev;
        meta_avail = scratch_cap;
    } else {
        if (hipMalloc(&meta_buf.ptr, meta_bytes) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        meta_base = static_cast<uint8_t *>(meta_buf.ptr);
        meta_avail = meta_bytes;
    }
    BumpAlloc ba(meta_base, meta_avail);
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
    FlexStrMeasureLensKernel<<<blks, 256, 0, stream>>>(col, d_rids, n, d_lens, d_nulls);
    std::vector<uint32_t> h_lens(n, 0u);
    std::vector<uint8_t> h_nulls(n, 0u);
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
        std::memcpy(h_nulls.data(), h_nulls_p, nulls_bytes);
    } else if (hipGetLastError() != hipSuccess ||
               hipMemcpyAsync(h_lens.data(), d_lens, rids_bytes, hipMemcpyDeviceToHost, stream) !=
                   hipSuccess ||
               hipMemcpyAsync(h_nulls.data(), d_nulls, nulls_bytes, hipMemcpyDeviceToHost,
                              stream) != hipSuccess ||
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
    uint8_t *d_pay = ba.Alloc<uint8_t>(static_cast<size_t>(total_b));
    if (!d_pay) {
        if (hipMalloc(&pay_buf.ptr, static_cast<size_t>(total_b)) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        d_pay = static_cast<uint8_t *>(pay_buf.ptr);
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
    FlexStrCopyBytesKernel<<<blks, 256, 0, stream>>>(col, d_rids, d_offs, n, d_pay);
    const bool use_pinned_pay = (h_meta != nullptr && static_cast<size_t>(total_b) <= h_meta_cap);
    std::vector<uint8_t> h_flat;
    const uint8_t *src_flat = nullptr;
    if (use_pinned_pay) {
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_meta, d_pay, static_cast<size_t>(total_b), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        src_flat = h_meta;
    } else {
        h_flat.resize(static_cast<size_t>(total_b));
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_flat.data(), d_pay, static_cast<size_t>(total_b),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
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

constexpr uint32_t kNativeCompSketchBits = 22u;
constexpr uint32_t kNativeCompSketchBuckets = 1u << kNativeCompSketchBits; // 4M * 4B = 16 MiB L2
constexpr uint32_t kNativeCompSketchMask = kNativeCompSketchBuckets - 1u;

__device__ __forceinline__ uint32_t NativeFlexSketchBktDev(uint64_t h) {
    return static_cast<uint32_t>(h ^ (h >> 32u)) & kNativeCompSketchMask;
}

constexpr uint64_t kNativeKeyOlEmpty = 0xFFFFFFFFFFFFFFFEULL;
constexpr uint64_t kNativeKeyOlNull = 0xFFFFFFFFFFFFFFFFULL;

__device__ __forceinline__ uint64_t NativeReadRowHashSegQuickDev(
    const VNativeColView &vn, const VarcharNativeSegDesc &seg, uint32_t seg_idx,
    uint32_t r_in_seg, uint32_t rid, const uint64_t *precomp_full_h,
    const uint64_t *dict_full_h, uint64_t null_rows, const uint64_t *s_sym,
    const uint8_t *s_slen, int32_t filter_nonempty, uint8_t &snull_out,
    bool &known_empty_out, uint32_t &ld_code_out, bool &skip_out) {
    skip_out = false;
    snull_out = 0u;
    known_empty_out = false;
    ld_code_out = 0xFFFFFFFFu;
    if (dict_full_h && seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
        const uint64_t *vwords =
            (seg.valid_kind == TQEX_VALID_BITMASK && vn.d_valid_bits)
                ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;
        const bool valid = ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg);
        const uint32_t code =
            valid ? UnpackBitpackedU32(vn.d_packed + seg.packed_off, r_in_seg, seg.bit_width) : 0u;
        if (!valid || code == 0u || code >= seg.num_entries) {
            if (filter_nonempty) {
                skip_out = true;
                return 0ULL;
            }
            snull_out = 1u;
            ld_code_out = 0u;
            return 0x9E3779B97F4A7C15ULL;
        }
        ld_code_out = code;
        if (code == seg.empty_code) {
            if (filter_nonempty) {
                skip_out = true;
                return 0ULL;
            }
            known_empty_out = true;
            return 0xBF58476D1CE4E5B9ULL;
        }
        const uint64_t dh = dict_full_h[seg.weights_off + static_cast<size_t>(code)];
        if (dh != 0ULL) return dh;
        if (filter_nonempty) {
            skip_out = true;
            return 0ULL;
        }
        known_empty_out = true;
        return 0xBF58476D1CE4E5B9ULL;
    }
    if (precomp_full_h) {
        const uint64_t ph = precomp_full_h[rid];
        if (ph != 0ULL) return ph;
        if (filter_nonempty) {
            skip_out = true;
            return 0ULL;
        }
        if (null_rows == 0ULL) {
            known_empty_out = true;
            return 0xBF58476D1CE4E5B9ULL; // empty string ""
        }
        const uint64_t *sym_t = nullptr;
        const uint8_t *slen_t = nullptr;
        const VarcharNativeRowSpan sp = ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym_t, slen_t);
        snull_out = sp.is_null;
        known_empty_out = (!sp.is_null && sp.len == 0u);
        return sp.is_null ? 0x9E3779B97F4A7C15ULL : 0xBF58476D1CE4E5B9ULL;
    }
    const uint64_t *sym_t = nullptr;
    const uint8_t *slen_t = nullptr;
    const VarcharNativeRowSpan sp = ReadVNativeSegRowDev(vn, seg_idx, r_in_seg, sym_t, slen_t);
    if (filter_nonempty && (sp.is_null || sp.len == 0u)) {
        skip_out = true;
        return 0ULL;
    }
    snull_out = sp.is_null;
    known_empty_out = (!sp.is_null && sp.len == 0u);
    if (sp.is_fsst && s_sym && s_slen) {
        return FsstHashBytes64(sp.ptr, 0u, sp.len, s_sym, s_slen);
    }
    return VNativeRowHash64Dev(sp, sym_t, slen_t);
}

__device__ __forceinline__ void NativeCompPublishKeyOlDev(
    uint64_t *key_ol, uint8_t *key_arena, uint32_t key_arena_cap, uint32_t *key_pos,
    uint32_t slot, uint8_t snull, bool known_empty, const VarcharNativeRowSpan &sp,
    const uint64_t *sym, const uint8_t *slen) {
    if (!key_ol) return;
    if (snull) {
        (void)atomicExch(reinterpret_cast<U64 *>(key_ol + slot),
                         static_cast<U64>(kNativeKeyOlNull));
        return;
    }
    if (known_empty) {
        (void)atomicExch(reinterpret_cast<U64 *>(key_ol + slot),
                         static_cast<U64>(kNativeKeyOlEmpty));
        return;
    }
    if (!key_arena || key_arena_cap == 0u || !key_pos) return;
    const uint32_t dlen = VNativeRowDecodedLenDev(sp, slen);
    if (dlen == 0u) {
        (void)atomicExch(reinterpret_cast<U64 *>(key_ol + slot),
                         static_cast<U64>(kNativeKeyOlEmpty));
        return;
    }
    if (dlen < (1u << 30)) {
        const uint32_t alen = (dlen + 127u) & ~127u;
        const uint32_t kpos = atomicAdd(key_pos, alen);
        if (kpos <= key_arena_cap && alen <= key_arena_cap - kpos) {
            (void)VNativeRowCopyBytesDev(sp, sym, slen, key_arena, kpos);
            __threadfence();
            const uint64_t mol =
                (static_cast<uint64_t>(dlen) << 33u) | (static_cast<uint64_t>(kpos) + 1ULL);
            (void)atomicExch(reinterpret_cast<U64 *>(key_ol + slot), static_cast<U64>(mol));
        }
    }
}

__device__ __forceinline__ bool NativeCompIntKeysEqDev(uint32_t num_int_keys,
                                                       const DevFixedCol &c0,
                                                       const DevFixedCol &c1, uint32_t orid,
                                                       int64_t k0, int64_t k1, uint8_t ivm) {
    if (num_int_keys >= 1u) {
        uint8_t ov0 = 0u;
        const int64_t ok0 = ReadIntKeyDev(c0, orid, ov0);
        if (ov0 != (ivm & 1u) || (ov0 && ok0 != k0)) return false;
    }
    if (num_int_keys >= 2u) {
        uint8_t ov1 = 0u;
        const int64_t ok1 = ReadIntKeyDev(c1, orid, ov1);
        if (ov1 != ((ivm >> 1u) & 1u) || (ov1 && ok1 != k1)) return false;
    }
    return true;
}

// Fast Path 2A Pass 2: Int-key prefix sketch-pruned exact composite hash insert.
// Prunes 95-99% of rows via d_sketch[b(ksk)] < thresh BEFORE touching string or other int cols!
template <uint32_t NumIntKeys, uint32_t SketchKeyIdx>
__launch_bounds__(256)
__global__ void NativeCompIntSketchInsertKernel(
    VNativeColView vn, uint64_t n, uint64_t null_rows, int32_t filter_nonempty,
    DevFixedCol c0, DevFixedCol c1,
    const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ dict_full_h,
    const uint32_t *__restrict__ sketch, uint32_t sketch_mask, uint32_t thresh,
    FlexGroupSlot *__restrict__ table, uint32_t table_mask,
    uint64_t *__restrict__ key_ol, uint8_t *__restrict__ key_arena, uint32_t key_arena_cap,
    uint32_t *__restrict__ key_pos, uint32_t *__restrict__ retry) {
    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (n + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= n) return;
    const uint64_t blk_end = (blk_start + chunk < n) ? (blk_start + chunk) : n;

    constexpr uint32_t kHotSlots = 256u;
    __shared__ uint32_t s_hslot[kHotSlots];
    __shared__ uint32_t s_hcnt[kHotSlots];
    const uint32_t tx = threadIdx.x;
    s_hslot[tx] = 0xFFFFFFFFu;
    s_hcnt[tx] = 0u;
    __syncthreads();

    auto flush_hot = [&](uint32_t slot, uint32_t acc) {
        const uint32_t hb = (slot ^ (slot >> 8u) ^ (slot >> 16u)) & (kHotSlots - 1u);
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_hslot[hb]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t prev = atomicCAS(&s_hslot[hb], 0xFFFFFFFFu, slot);
            cur = (prev == 0xFFFFFFFFu) ? slot : prev;
        }
        if (cur == slot) {
            atomicAdd(&s_hcnt[hb], acc);
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[slot].count), static_cast<U64>(acc));
        }
    };

    const DevFixedCol &c_sk = (SketchKeyIdx == 0u) ? c0 : c1;
    const DevFixedCol &c_oth = (SketchKeyIdx == 0u) ? c1 : c0;
    const volatile uint8_t *v_ka = key_arena;

    uint8_t last_sk_v = 2u;
    int64_t last_sk_val = 0LL;
    bool last_sk_pass = false;

    uint32_t c_seg = 0xFFFFFFFFu;
    VarcharNativeSegDesc c_seg_desc{};
    uint64_t c_rs = 0ULL, c_re = 0ULL;

    SgaMinuteTransformCacheDev tr_cache{};
    // 1-slot register combiner for empty-string runs (most common case in unfiltered composite keys)
    uint32_t last_slot = 0xFFFFFFFFu;
    uint32_t last_acc = 0u;
    int64_t last_k0 = 0LL, last_k1 = 0LL;
    uint8_t last_ivm = 0u;
    bool last_is_empty = false;

    for (uint64_t i = blk_start + tx; i < blk_end; i += 256ULL) {
        const uint32_t rid = static_cast<uint32_t>(i);
        uint8_t vsk = 0u;
        const int64_t ksk = ReadIntKeyDev(c_sk, rid, vsk);

        bool sk_pass;
        if (vsk == last_sk_v && ksk == last_sk_val) {
            sk_pass = last_sk_pass;
        } else {
            const uint32_t sb = CompSketchBucketDev(ksk, vsk, sketch_mask);
            sk_pass = (sketch[sb] >= thresh);
            last_sk_v = vsk;
            last_sk_val = ksk;
            last_sk_pass = sk_pass;
        }
        if (!sk_pass) continue;

        // Read string hash (uses compact dict_full_h for LOCAL_DICT, precomp_full_h for row segs).
        VarcharNativeRowSpan sp{};
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        uint64_t sh = 0ULL;
        uint8_t snull = 0u;
        bool known_empty = false;
        uint32_t ld_code = 0xFFFFFFFFu;
        uint32_t r_in_seg = 0u;
        bool loaded_sp = false;

        if (dict_full_h || !precomp_full_h) {
            if (c_seg == 0xFFFFFFFFu || i < c_rs || i >= c_re) {
                c_seg = FindVNativeSegDev(vn, i, r_in_seg);
                if (c_seg == 0xFFFFFFFFu) continue;
                c_seg_desc = vn.d_segs[c_seg];
                c_rs = c_seg_desc.row_start;
                c_re = c_rs + static_cast<uint64_t>(c_seg_desc.row_count);
            } else {
                r_in_seg = static_cast<uint32_t>(i - c_rs);
            }
            if (dict_full_h && c_seg_desc.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                bool skip = false;
                sh = NativeReadRowHashSegQuickDev(vn, c_seg_desc, c_seg, r_in_seg, rid, nullptr,
                                                  dict_full_h, null_rows, nullptr, nullptr,
                                                  filter_nonempty, snull, known_empty, ld_code,
                                                  skip);
                if (skip) continue;
                sp.is_null = snull;
                loaded_sp = (snull != 0u || known_empty);
            } else if (precomp_full_h) {
                const uint64_t ph = precomp_full_h[rid];
                if (ph == 0ULL) {
                    if (filter_nonempty) continue;
                    if (null_rows == 0ULL) {
                        sh = 0xBF58476D1CE4E5B9ULL;
                        known_empty = true;
                        loaded_sp = true;
                    } else {
                        sp = ReadVNativeSegRowDev(vn, c_seg, r_in_seg, sym, slen);
                        snull = sp.is_null;
                        sh = snull ? 0x9E3779B97F4A7C15ULL : 0xBF58476D1CE4E5B9ULL;
                        known_empty = (!snull && sp.len == 0u);
                        loaded_sp = true;
                    }
                } else {
                    sh = ph;
                }
            } else {
                sp = ReadVNativeSegRowDev(vn, c_seg, r_in_seg, sym, slen);
                if (filter_nonempty && (sp.is_null || sp.len == 0u)) continue;
                snull = sp.is_null;
                sh = VNativeRowHash64Dev(sp, sym, slen);
                known_empty = (!snull && sp.len == 0u);
                loaded_sp = true;
            }
        } else {
            const uint64_t ph = precomp_full_h[rid];
            if (ph == 0ULL) {
                if (filter_nonempty) continue;
                if (null_rows == 0ULL) {
                    sh = 0xBF58476D1CE4E5B9ULL;
                    known_empty = true;
                    loaded_sp = true;
                } else {
                    sp = ReadVNativeAbsRowDev(vn, i, sym, slen);
                    snull = sp.is_null;
                    sh = snull ? 0x9E3779B97F4A7C15ULL : 0xBF58476D1CE4E5B9ULL;
                    known_empty = (!snull && sp.len == 0u);
                    loaded_sp = true;
                }
            } else {
                sh = ph;
            }
        }

        int64_t k0 = 0LL, k1 = 0LL;
        uint8_t ivm = 0u;
        if constexpr (NumIntKeys == 1u) {
            k0 = ksk;
            ivm = vsk;
        } else {
            uint8_t voth = 1u;
            int64_t koth = 0LL;
            if (c_oth.valid && !c_oth.valid[rid]) {
                voth = 0u;
            } else {
                const int64_t raw = ReadFixedValDev(c_oth.data, c_oth.width, i);
                koth = tr_cache.Eval(raw, c_oth.transform);
            }
            if constexpr (SketchKeyIdx == 0u) {
                k0 = ksk;
                k1 = koth;
                ivm = static_cast<uint8_t>(vsk | (voth << 1u));
            } else {
                k0 = koth;
                k1 = ksk;
                ivm = static_cast<uint8_t>(voth | (vsk << 1u));
            }
        }

        if (known_empty && last_is_empty && last_slot != 0xFFFFFFFFu &&
            ivm == last_ivm && k0 == last_k0 && (NumIntKeys == 1u || k1 == last_k1)) {
            ++last_acc;
            continue;
        }
        if (last_slot != 0xFFFFFFFFu) {
            flush_hot(last_slot, last_acc);
            last_slot = 0xFFFFFFFFu;
            last_acc = 0u;
            last_is_empty = false;
        }

        const uint64_t h = MixCompFlexHash(NumIntKeys, k0, k1, ivm, sh, snull);
        const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
        const uint64_t pk = (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(rid + 1u);
        const uint32_t base =
            static_cast<uint32_t>(MixU64To32(h ^ 0x9E3779B97F4A7C15ULL)) & table_mask;

        auto ensure_sp = [&]() {
            if (!loaded_sp) {
                if (c_seg != 0xFFFFFFFFu && i >= c_rs && i < c_re) {
                    sp = ReadVNativeSegRowDev(vn, c_seg, static_cast<uint32_t>(i - c_rs), sym, slen);
                } else {
                    sp = ReadVNativeAbsRowDev(vn, i, sym, slen);
                }
                loaded_sp = true;
            }
        };

        bool done = false;
        for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
            const uint32_t s = (base + p) & table_mask;
            uint64_t cur = SgaAtomicLoadRelaxed(&table[s].packed);
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed),
                                                static_cast<U64>(0ULL), static_cast<U64>(pk));
                if (prev == 0ULL) {
                    if (key_ol) {
                        if (!snull && !known_empty) ensure_sp();
                        NativeCompPublishKeyOlDev(key_ol, key_arena, key_arena_cap, key_pos, s,
                                                  snull, known_empty, sp, sym, slen);
                    }
                    if (known_empty) {
                        last_slot = s;
                        last_acc = 1u;
                        last_k0 = k0;
                        last_k1 = k1;
                        last_ivm = ivm;
                        last_is_empty = true;
                    } else {
                        flush_hot(s, 1u);
                    }
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == h32) {
                const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                if (!NativeCompIntKeysEqDev(NumIntKeys, c0, c1, orid, k0, k1, ivm)) continue;
                bool eq = false;
                const uint64_t ol = key_ol ? SgaAtomicLoadRelaxed(&key_ol[s]) : 0ULL;
                if (ol == kNativeKeyOlNull) {
                    eq = (snull != 0u);
                } else if (ol == kNativeKeyOlEmpty) {
                    eq = (snull == 0u && known_empty);
                } else if (ol != 0ULL) {
                    if (!snull && !known_empty) {
                        ensure_sp();
                        const uint32_t klen = static_cast<uint32_t>(ol >> 33u);
                        const uint32_t koff = static_cast<uint32_t>((ol & 0x1FFFFFFFFULL) - 1ULL);
                        eq = sp.is_fsst
                                 ? FsstEqualsVolatileFlat(sp.ptr, 0u, sp.len, sym, slen,
                                                          v_ka + koff, klen)
                                 : (!sp.is_null && sp.len == klen &&
                                    (klen == 0u || VolatileWordBytesEqRes(sp.ptr, v_ka + koff, klen)));
                    }
                } else if (known_empty && precomp_full_h && null_rows == 0ULL) {
                    eq = (precomp_full_h[orid] == 0ULL);
                } else {
                    if (ld_code != 0xFFFFFFFFu && c_seg != 0xFFFFFFFFu &&
                        c_seg_desc.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT &&
                        static_cast<uint64_t>(orid) >= c_rs &&
                        static_cast<uint64_t>(orid) < c_re) {
                        const uint32_t or_loc = static_cast<uint32_t>(static_cast<uint64_t>(orid) - c_rs);
                        const uint64_t *ovw =
                            (c_seg_desc.valid_kind == TQEX_VALID_BITMASK && vn.d_valid_bits)
                                ? (vn.d_valid_bits + (c_seg_desc.valid_off >> 3u))
                                : nullptr;
                        const bool ov = ValidityBitIsValid(c_seg_desc.valid_kind, ovw, or_loc);
                        const uint32_t ocode =
                            ov ? UnpackBitpackedU32(vn.d_packed + c_seg_desc.packed_off, or_loc,
                                                    c_seg_desc.bit_width)
                               : 0u;
                        const bool onull = (!ov || ocode == 0u || ocode >= c_seg_desc.num_entries);
                        if (onull == (snull != 0u) && (onull || ocode == ld_code)) {
                            eq = true;
                        }
                    }
                    if (!eq) {
                        ensure_sp();
                        const uint64_t *sym_a = nullptr;
                        const uint8_t *slen_a = nullptr;
                        const VarcharNativeRowSpan sp_a =
                            ReadVNativeAbsRowDev(vn, orid, sym_a, slen_a);
                        eq = VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp, sym, slen);
                    }
                }
                if (eq) {
                    if (known_empty) {
                        last_slot = s;
                        last_acc = 1u;
                        last_k0 = k0;
                        last_k1 = k1;
                        last_ivm = ivm;
                        last_is_empty = true;
                    } else {
                        flush_hot(s, 1u);
                    }
                    done = true;
                    break;
                }
            }
        }
        if (!done) atomicExch(retry, 1u);
    }

    if (last_slot != 0xFFFFFFFFu && last_acc != 0u) {
        flush_hot(last_slot, last_acc);
    }
    __syncthreads();
    if (s_hslot[tx] != 0xFFFFFFFFu && s_hcnt[tx] != 0u) {
        atomicAdd(reinterpret_cast<U64 *>(&table[s_hslot[tx]].count),
                  static_cast<U64>(s_hcnt[tx]));
    }
}

// Fast Path 2B Pass 1: Full composite 16 MiB L2 upper-bound sketch build with
// 2-slot register combiner + 512-slot packed atomic evicting LDS combiner.
__launch_bounds__(256)
__global__ void NativeCompFullSketchBuildKernel(
    VNativeColView vn, const FlexTile *__restrict__ tiles, uint32_t num_tiles,
    uint64_t null_rows, int32_t filter_nonempty, uint32_t num_int_keys,
    DevFixedCol c0, DevFixedCol c1, const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ dict_full_h, uint32_t *__restrict__ sketch) {
    constexpr uint64_t kEmptyEnt = 0xFFFFFFFF00000000ULL;
    __shared__ uint64_t s_ent[512]; // 4 KB LDS
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    s_ent[tx] = kEmptyEnt;
    s_ent[tx + 256u] = kEmptyEnt;
    __syncthreads();

    auto flush_lds = [&](uint32_t bkt, uint32_t add_n) {
        const uint32_t slot = bkt & 511u;
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_ent[slot]);
        uint32_t cur_b = static_cast<uint32_t>(cur >> 32u);
        uint32_t cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (cur_b == bkt && cur_c >= 2u) {
            atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
            return;
        }
        if (cur_b == 0xFFFFFFFFu) {
            const uint64_t desired =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(desired));
            if (prev == cur) return;
            cur = prev;
            cur_b = static_cast<uint32_t>(cur >> 32u);
            cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        }
        if (cur_b == bkt) {
            if (cur_c >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            const uint64_t desired =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(cur_c + add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(desired));
            if (prev == cur) return;
            if (static_cast<uint32_t>(prev >> 32u) == bkt &&
                static_cast<uint32_t>(prev & 0xFFFFFFFFULL) >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            atomicAdd(sketch + bkt, add_n);
            return;
        }
        if (cur_c == 1u) {
            const uint64_t desired =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(desired));
            if (prev == cur) {
                atomicAdd(sketch + cur_b, 1u);
                return;
            }
        }
        atomicAdd(sketch + bkt, add_n);
    };

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;

    uint32_t rb0 = 0xFFFFFFFFu, rc0 = 0u;
    uint32_t rb1 = 0xFFFFFFFFu, rc1 = 0u;
    uint32_t rr = 0u;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    SgaMinuteTransformCacheDev tr0{}, tr1{};

    for (uint32_t t = t_start; t < t_end; ++t) {
        const FlexTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const bool load_fsst = (!precomp_full_h && seg.encoding == TQEX_VNATIVE_SEG_FSST &&
                                seg.has_symtable);
        if (load_fsst && seg.fsst_seg_id != cached_fsst_id) {
            __syncthreads();
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = vn.d_fsst_syms[fbase + tx];
            s_slen[tx] = vn.d_fsst_slens[fbase + tx];
            cached_fsst_id = seg.fsst_seg_id;
            __syncthreads();
        }

        const uint64_t seg_rs = seg.row_start;
        for (uint32_t loc = tx; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
            uint8_t snull = 0u;
            bool known_empty = false;
            uint32_t ld_code = 0xFFFFFFFFu;
            bool skip = false;
            const uint64_t sh = NativeReadRowHashSegQuickDev(
                vn, seg, tile.seg_idx, r_in_seg, rid, precomp_full_h, dict_full_h, null_rows,
                load_fsst ? s_sym : nullptr, load_fsst ? s_slen : nullptr, filter_nonempty, snull,
                known_empty, ld_code, skip);
            if (skip) continue;

            int64_t k0 = 0LL, k1 = 0LL;
            uint8_t ivm = 0u;
            if (num_int_keys >= 1u) {
                uint8_t v0 = 1u;
                if (c0.valid && !c0.valid[rid]) {
                    v0 = 0u;
                } else {
                    k0 = tr0.Eval(ReadFixedValDev(c0.data, c0.width, static_cast<uint64_t>(rid)),
                                  c0.transform);
                }
                ivm |= v0;
            }
            if (num_int_keys >= 2u) {
                uint8_t v1 = 1u;
                if (c1.valid && !c1.valid[rid]) {
                    v1 = 0u;
                } else {
                    k1 = tr1.Eval(ReadFixedValDev(c1.data, c1.width, static_cast<uint64_t>(rid)),
                                  c1.transform);
                }
                ivm |= static_cast<uint8_t>(v1 << 1u);
            }
            const uint64_t h = MixCompFlexHash(num_int_keys, k0, k1, ivm, sh, snull);
            const uint32_t b = NativeFlexSketchBktDev(h);
            if (b == rb0) {
                ++rc0;
            } else if (b == rb1) {
                ++rc1;
            } else if (rc0 == 0u) {
                rb0 = b;
                rc0 = 1u;
            } else if (rc1 == 0u) {
                rb1 = b;
                rc1 = 1u;
            } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
                flush_lds(rb0, rc0);
                rb0 = b;
                rc0 = 1u;
            } else {
                flush_lds(rb1, rc1);
                rb1 = b;
                rc1 = 1u;
            }
        }
    }

    if (rc0 > 0u) flush_lds(rb0, rc0);
    if (rc1 > 0u) flush_lds(rb1, rc1);
    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint64_t ent = s_ent[k];
        const uint32_t fb = static_cast<uint32_t>(ent >> 32u);
        const uint32_t fc = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        if (fb != 0xFFFFFFFFu && fc > 0u) atomicAdd(sketch + fb, fc);
    }
}

// Fast Path 2B Pass 2 (and Direct Path 2C when UseSketch == false):
// Sketch-pruned exact byte-verified composite hash insert with 256-slot SMEM hot-slot combiner,
// flat L2-cached key_arena verification (zero FindVNativeSegDev binary search on orid!),
// and compact dict_full_h support for LOCAL_DICT segments.
template <bool UseSketch>
__launch_bounds__(256)
__global__ void NativeCompHashInsertKernel(
    VNativeColView vn, const FlexTile *__restrict__ tiles, uint32_t num_tiles,
    uint64_t null_rows, int32_t filter_nonempty, uint32_t num_int_keys,
    DevFixedCol c0, DevFixedCol c1, const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ dict_full_h,
    const uint32_t *__restrict__ sketch, uint32_t thresh,
    FlexGroupSlot *__restrict__ table, uint32_t table_mask,
    uint64_t *__restrict__ key_ol, uint8_t *__restrict__ key_arena, uint32_t key_arena_cap,
    uint32_t *__restrict__ key_pos, uint32_t *__restrict__ retry) {
    constexpr uint32_t kHotSlots = 256u;
    __shared__ uint32_t s_hslot[kHotSlots];
    __shared__ uint32_t s_hcnt[kHotSlots];
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    s_hslot[tx] = 0xFFFFFFFFu;
    s_hcnt[tx] = 0u;
    __syncthreads();

    auto flush_hot = [&](uint32_t slot, uint32_t acc) {
        const uint32_t hb = (slot ^ (slot >> 8u) ^ (slot >> 16u)) & (kHotSlots - 1u);
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_hslot[hb]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t prev = atomicCAS(&s_hslot[hb], 0xFFFFFFFFu, slot);
            cur = (prev == 0xFFFFFFFFu) ? slot : prev;
        }
        if (cur == slot) {
            atomicAdd(&s_hcnt[hb], acc);
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[slot].count), static_cast<U64>(acc));
        }
    };

    const volatile uint8_t *v_ka = key_arena;
    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    SgaMinuteTransformCacheDev tr0{}, tr1{};

    // 1-slot per-thread register combiner for repeated (seg, ld_code, int_keys) hits.
    uint32_t reg_slot = 0xFFFFFFFFu;
    uint32_t reg_acc = 0u;
    uint32_t reg_seg = 0xFFFFFFFFu;
    uint32_t reg_code = 0xFFFFFFFFu;
    int64_t reg_k0 = 0LL, reg_k1 = 0LL;
    uint8_t reg_ivm = 0u;

    for (uint32_t t = t_start; t < t_end; ++t) {
        const FlexTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const bool load_fsst = (!precomp_full_h && seg.encoding == TQEX_VNATIVE_SEG_FSST &&
                                seg.has_symtable);
        if (load_fsst && seg.fsst_seg_id != cached_fsst_id) {
            __syncthreads();
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = vn.d_fsst_syms[fbase + tx];
            s_slen[tx] = vn.d_fsst_slens[fbase + tx];
            cached_fsst_id = seg.fsst_seg_id;
            __syncthreads();
        }

        const uint64_t seg_rs = seg.row_start;
        const uint64_t seg_re = seg_rs + static_cast<uint64_t>(seg.row_count);
        for (uint32_t loc = tx; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
            uint8_t snull = 0u;
            bool known_empty = false;
            uint32_t ld_code = 0xFFFFFFFFu;
            bool skip = false;
            const uint64_t sh = NativeReadRowHashSegQuickDev(
                vn, seg, tile.seg_idx, r_in_seg, rid, precomp_full_h, dict_full_h, null_rows,
                load_fsst ? s_sym : nullptr, load_fsst ? s_slen : nullptr, filter_nonempty, snull,
                known_empty, ld_code, skip);
            if (skip) continue;

            int64_t k0 = 0LL, k1 = 0LL;
            uint8_t ivm = 0u;
            if (num_int_keys >= 1u) {
                uint8_t v0 = 1u;
                if (c0.valid && !c0.valid[rid]) {
                    v0 = 0u;
                } else {
                    k0 = tr0.Eval(ReadFixedValDev(c0.data, c0.width, static_cast<uint64_t>(rid)),
                                  c0.transform);
                }
                ivm |= v0;
            }
            if (num_int_keys >= 2u) {
                uint8_t v1 = 1u;
                if (c1.valid && !c1.valid[rid]) {
                    v1 = 0u;
                } else {
                    k1 = tr1.Eval(ReadFixedValDev(c1.data, c1.width, static_cast<uint64_t>(rid)),
                                  c1.transform);
                }
                ivm |= static_cast<uint8_t>(v1 << 1u);
            }

            if (reg_slot != 0xFFFFFFFFu && ld_code != 0xFFFFFFFFu &&
                tile.seg_idx == reg_seg && ld_code == reg_code && ivm == reg_ivm &&
                k0 == reg_k0 && (num_int_keys < 2u || k1 == reg_k1)) {
                ++reg_acc;
                continue;
            }

            const uint64_t h = MixCompFlexHash(num_int_keys, k0, k1, ivm, sh, snull);
            if constexpr (UseSketch) {
                if (sketch[NativeFlexSketchBktDev(h)] < thresh) continue;
            }

            if (reg_slot != 0xFFFFFFFFu) {
                flush_hot(reg_slot, reg_acc);
                reg_slot = 0xFFFFFFFFu;
                reg_acc = 0u;
            }

            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            VarcharNativeRowSpan sp{};
            sp.is_null = snull;
            bool loaded_sp = (snull != 0u || known_empty);
            auto ensure_sp = [&]() {
                if (!loaded_sp) {
                    sp = ReadVNativeSegRowDev(vn, tile.seg_idx, r_in_seg, sym, slen);
                    loaded_sp = true;
                }
            };

            const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32u));
            const uint64_t pk =
                (static_cast<uint64_t>(h32) << 32u) | static_cast<uint64_t>(rid + 1u);
            const uint32_t base =
                static_cast<uint32_t>(MixU64To32(h ^ 0x9E3779B97F4A7C15ULL)) & table_mask;
            uint32_t hit_slot = 0xFFFFFFFFu;
            for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
                const uint32_t s = (base + p) & table_mask;
                uint64_t cur = SgaAtomicLoadRelaxed(&table[s].packed);
                if (cur == 0ULL) {
                    const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed),
                                                    static_cast<U64>(0ULL), static_cast<U64>(pk));
                    if (prev == 0ULL) {
                        if (key_ol) {
                            if (!snull && !known_empty) ensure_sp();
                            NativeCompPublishKeyOlDev(key_ol, key_arena, key_arena_cap, key_pos, s,
                                                      snull, known_empty, sp, sym, slen);
                        }
                        hit_slot = s;
                        break;
                    }
                    cur = prev;
                }
                if (static_cast<uint32_t>(cur >> 32u) == h32) {
                    const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                    if (!NativeCompIntKeysEqDev(num_int_keys, c0, c1, orid, k0, k1, ivm)) continue;
                    bool eq = false;
                    const uint64_t ol = key_ol ? SgaAtomicLoadRelaxed(&key_ol[s]) : 0ULL;
                    if (ol == kNativeKeyOlNull) {
                        eq = (snull != 0u);
                    } else if (ol == kNativeKeyOlEmpty) {
                        eq = (snull == 0u && known_empty);
                    } else if (ol != 0ULL) {
                        if (!snull && !known_empty) {
                            ensure_sp();
                            const uint32_t klen = static_cast<uint32_t>(ol >> 33u);
                            const uint32_t koff =
                                static_cast<uint32_t>((ol & 0x1FFFFFFFFULL) - 1ULL);
                            eq = sp.is_fsst
                                     ? FsstEqualsVolatileFlat(sp.ptr, 0u, sp.len, sym, slen,
                                                              v_ka + koff, klen)
                                     : (!sp.is_null && sp.len == klen &&
                                        (klen == 0u ||
                                         VolatileWordBytesEqRes(sp.ptr, v_ka + koff, klen)));
                        }
                    } else {
                        if (ld_code != 0xFFFFFFFFu && seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT &&
                            static_cast<uint64_t>(orid) >= seg_rs &&
                            static_cast<uint64_t>(orid) < seg_re) {
                            const uint32_t or_loc =
                                static_cast<uint32_t>(static_cast<uint64_t>(orid) - seg_rs);
                            const uint64_t *ovw =
                                (seg.valid_kind == TQEX_VALID_BITMASK && vn.d_valid_bits)
                                    ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                                    : nullptr;
                            const bool ov = ValidityBitIsValid(seg.valid_kind, ovw, or_loc);
                            const uint32_t ocode =
                                ov ? UnpackBitpackedU32(vn.d_packed + seg.packed_off, or_loc,
                                                        seg.bit_width)
                                   : 0u;
                            const bool onull = (!ov || ocode == 0u || ocode >= seg.num_entries);
                            if (onull == (snull != 0u) && (onull || ocode == ld_code)) {
                                eq = true;
                            }
                        }
                        if (!eq) {
                            ensure_sp();
                            const uint64_t *sym_a = nullptr;
                            const uint8_t *slen_a = nullptr;
                            const VarcharNativeRowSpan sp_a =
                                ReadVNativeAbsRowDev(vn, orid, sym_a, slen_a);
                            eq = VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp, sym, slen);
                        }
                    }
                    if (eq) {
                        hit_slot = s;
                        break;
                    }
                }
            }
            if (hit_slot == 0xFFFFFFFFu) {
                atomicExch(retry, 1u);
            } else if (ld_code != 0xFFFFFFFFu) {
                reg_slot = hit_slot;
                reg_acc = 1u;
                reg_seg = tile.seg_idx;
                reg_code = ld_code;
                reg_k0 = k0;
                reg_k1 = k1;
                reg_ivm = ivm;
            } else {
                flush_hot(hit_slot, 1u);
            }
        }
    }

    if (reg_slot != 0xFFFFFFFFu && reg_acc != 0u) {
        flush_hot(reg_slot, reg_acc);
    }
    __syncthreads();
    if (s_hslot[tx] != 0xFFFFFFFFu && s_hcnt[tx] != 0u) {
        atomicAdd(reinterpret_cast<U64 *>(&table[s_hslot[tx]].count),
                  static_cast<U64>(s_hcnt[tx]));
    }
}

__launch_bounds__(256)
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

__launch_bounds__(256)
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

__launch_bounds__(256)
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

static int EmitNativeCompCandsTopN(const FlexStrColDev &fcol, uint32_t num_int_keys,
                                   unsigned window, std::vector<FlexCompCand> &cands,
                                   hipStream_t stream, ResCompStrEmitFn emit, void *user_ctx) {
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

static int RunCompositeStrCountTopNNative(ColKey skey, const std::shared_ptr<GpuColEntry> &es,
                                          int32_t filter_str_nonempty, uint32_t num_int_keys,
                                          const DevFixedCol dev_c[2], const uint64_t eff_span[2],
                                          int32_t unordered_limit, unsigned window,
                                          ResCompStrEmitFn emit, void *user_ctx) {
    const GpuVarcharNativeCompCol &vn = *es->vnative;
    if (filter_str_nonempty && vn.empty_rows + vn.null_rows >= vn.total_rows) return 0;
    const uint64_t est_rows =
        filter_str_nonempty
            ? ((vn.total_rows >= vn.empty_rows + vn.null_rows)
                   ? (vn.total_rows - vn.empty_rows - vn.null_rows)
                   : vn.total_rows)
            : vn.total_rows;
    if (est_rows == 0ULL) return 0;

    std::vector<FlexTile> tiles;
    uint64_t flat_rows = 0ULL;
    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        const auto &seg = vn.h_segs[s];
        if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.encoding != TQEX_VNATIVE_SEG_FSST) {
            flat_rows += seg.row_count;
        }
        for (uint32_t off = 0u; off < seg.row_count; off += 4096u) {
            tiles.push_back({s, off, std::min<uint32_t>(4096u, seg.row_count - off)});
        }
    }
    if (tiles.empty()) return 0;

    const VNativeColView vview = MakeVNativeColView(vn);
    const FlexStrColDev fcol = MakeFlexStrColFromVNative(&vn);

    auto hidx = Store().GetLazyHashIndex(es);
    const uint64_t *d_precomp_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_full_hash) ? hidx->d_full_hash
                                                                             : nullptr;
    const uint64_t *d_dict_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_dict_full_hash)
            ? hidx->d_dict_full_hash
            : nullptr;

    const auto comp_lane = (unordered_limit != 0 && window <= 64u)
                               ? tqex_arena_pool::ExecLane::FAST
                               : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(comp_lane, 4096u);
    if (!sc) return 1;

    // Path 1: Unordered LIMIT 2-pass exact
    if (unordered_limit != 0 && window <= 64u) {
        const size_t need_ul = Align256(tiles.size() * sizeof(FlexTile)) + 4096u;
        if (!sc.Ensure(need_ul)) return 1;
        hipStream_t stream = sc.stream();
        BumpAlloc ba(sc.d_base(), sc.d_cap());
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
        uint32_t *h_num_p = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_num_p, d_num, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (*h_num_p == window) {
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
            std::vector<int64_t> hk0(window, 0LL), hk1(window, 0LL);
            std::vector<uint8_t> hivm(window, 0u);
            auto read_host_int = [&](const DevFixedCol &dc, uint32_t rid, uint8_t &valid) -> int64_t {
                uint8_t v = 1u;
                if (dc.valid) (void)hipMemcpy(&v, dc.valid + rid, 1u, hipMemcpyDeviceToHost);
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
                if (dc.transform == RES_TR_IDENTITY) return raw;
                constexpr int64_t kUsPerSec = 1000000LL;
                constexpr int64_t kUsPerMin = 60000000LL;
                constexpr int64_t kUsPerHour = 3600000000LL;
                constexpr int64_t kUsPerDay = 86400000000LL;
                if (dc.transform == RES_TR_EXTRACT_MINUTE_US) {
                    int64_t mins = raw / kUsPerMin;
                    if (raw < 0 && (raw % kUsPerMin) != 0) --mins;
                    int64_t m = mins % 60LL;
                    return (m < 0) ? (m + 60LL) : m;
                }
                if (dc.transform == RES_TR_DATE_TRUNC_SECOND_US ||
                    dc.transform == RES_TR_DATE_TRUNC_MINUTE_US ||
                    dc.transform == RES_TR_DATE_TRUNC_HOUR_US) {
                    if (raw == INT64_MAX || raw <= -INT64_MAX) return raw;
                    const int64_t step = (dc.transform == RES_TR_DATE_TRUNC_SECOND_US)
                                             ? kUsPerSec
                                             : ((dc.transform == RES_TR_DATE_TRUNC_MINUTE_US)
                                                    ? kUsPerMin
                                                    : kUsPerHour);
                    int64_t q = raw / step;
                    if (raw < 0 && (raw % step) != 0) --q;
                    return q * step;
                }
                if (dc.transform == RES_TR_DATE_TRUNC_DAY_DAYS) {
                    if (raw == INT64_MAX) return 2147483647LL;
                    if (raw == -INT64_MAX) return -2147483647LL;
                    if (raw == INT64_MIN) return -2147483648LL;
                    int64_t q = raw / kUsPerDay;
                    if (raw < 0 && (raw % kUsPerDay) != 0) --q;
                    return q;
                }
                return raw;
            };
            for (unsigned i = 0u; i < window; ++i) {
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
            for (unsigned i = 0u; i < window; ++i) {
                if (emit(user_ctx, hk0[i], hk1[i], hivm[i],
                         strs[i].empty() ? nullptr : strs[i].data(),
                         static_cast<uint32_t>(strs[i].size()), nulls[i] ? 1 : 0, hcnts[i]) != 0) {
                    return -1;
                }
            }
            return 0;
        }
    }

    // Shared exact extraction helper from d_ht (checks exact_ge >= min_valid_thresh).
    auto extract_from_ht = [&](FlexGroupSlot *d_ht, uint32_t cur_hcap, FlexCompCand *d_cands,
                               uint32_t *d_hist, uint32_t *d_cand_cnt, uint64_t min_valid_thresh,
                               hipStream_t stream, std::vector<FlexCompCand> &out_cands) -> int {
        const unsigned hgrid = std::min<unsigned>(1024u, (cur_hcap + 255u) / 256u);
        if (hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        FlexGroupHistKernel<<<hgrid, 256, 0, stream>>>(d_ht, cur_hcap, 1ULL, d_hist);
        FlexGroupCountGeKernel<<<hgrid, 256, 0, stream>>>(d_ht, cur_hcap, min_valid_thresh,
                                                          d_cand_cnt);
        uint32_t *h_hist_p = reinterpret_cast<uint32_t *>(sc.h_meta());
        uint32_t *h_ge_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_hist_p, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipMemcpyAsync(h_ge_p, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        uint32_t h_hist[64];
        std::memcpy(h_hist, h_hist_p, sizeof(h_hist));
        const uint32_t exact_ge = *h_ge_p;

        if (min_valid_thresh > 1ULL && exact_ge < window) {
            uint64_t cum_all = 0ULL;
            for (int b = 63; b >= 0; --b) {
                cum_all += h_hist[b];
                if (cum_all >= window) {
                    const uint64_t lo_b = (b == 0) ? 1ULL : (1ULL << b);
                    return static_cast<int>(std::min<uint64_t>(lo_b, 0x3FFFFFFFULL)) + 1000;
                }
            }
            return 2;
        }

        uint64_t total_above = 0ULL;
        uint64_t min_thresh = min_valid_thresh;
        int stop_bin = -1;
        const int min_b =
            (min_valid_thresh <= 1ULL) ? 0 : (63 - __builtin_clzll(min_valid_thresh));
        for (int b = 63; b >= min_b; --b) {
            total_above += h_hist[b];
            if (total_above >= window) {
                min_thresh = std::max<uint64_t>(min_valid_thresh, (b == 0) ? 1ULL : (1ULL << b));
                stop_bin = b;
                break;
            }
        }
        if (total_above == 0ULL) {
            out_cands.clear();
            return 0;
        }
        if (total_above > kGroupedAggMaxCands && stop_bin >= 1) {
            uint64_t lo = min_thresh;
            uint64_t hi = (stop_bin < 63) ? ((2ULL << stop_bin) - 1ULL) : UINT64_MAX;
            uint64_t best_t = min_thresh;
            uint32_t *h_g = reinterpret_cast<uint32_t *>(sc.h_meta());
            while (lo <= hi) {
                const uint64_t mid = lo + ((hi - lo) >> 1u);
                if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
                FlexGroupCountGeKernel<<<hgrid, 256, 0, stream>>>(d_ht, cur_hcap, mid, d_cand_cnt);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_g, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (*h_g >= window) {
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
        NativeCompCollectKernel<<<hgrid, 256, 0, stream>>>(
            d_ht, cur_hcap, min_thresh, num_int_keys, dev_c[0], dev_c[1], d_cands, d_cand_cnt);
        uint32_t *h_cc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cc_p, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        const uint32_t ccnt = *h_cc_p;
        if (ccnt > kGroupedAggMaxCands) return 1;
        out_cands.resize(ccnt);
        if (ccnt > 0u) {
            const size_t cb = size_t(ccnt) * sizeof(FlexCompCand);
            if (cb <= sc.h_meta_cap()) {
                if (hipMemcpyAsync(sc.h_meta(), d_cands, cb, hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                std::memcpy(out_cands.data(), sc.h_meta(), cb);
            } else if (hipMemcpyAsync(out_cands.data(), d_cands, cb, hipMemcpyDeviceToHost,
                                      stream) != hipSuccess ||
                       hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
        }
        return 0;
    };

    // Lazy repeat-access hash index for Path 2A/2B/2C (0 extra cost on cold r[0]).
    const uint32_t prev_hits = BumpSgaVNativeAccessCount(vn);
    if (!d_precomp_full_h && !d_dict_full_h && prev_hits >= 1u && vn.total_rows >= 1000000ULL) {
        auto built = EnsureVarcharHashIndex(skey, es, kVarcharHashFlagFull, sc.stream());
        if (built && (built->flags & kVarcharHashFlagFull) &&
            (built->d_full_hash || built->d_dict_full_hash)) {
            hidx = std::move(built);
            d_precomp_full_h = hidx->d_full_hash;
            d_dict_full_h = hidx->d_dict_full_hash;
        }
    }

    constexpr uint32_t kNativeCompKeyArenaCap = 8u << 20; // 8 MiB flat 128B-aligned key cache

    // ------------------------------------------------------------------------
    // Path 2A: High-Cardinality Int-Key Prefix Upper-Bound Sketch Pruning
    // Scans ONLY the high-cardinality int key column in Pass 1 (ZERO string reads!).
    // Prunes 95-99% of rows before touching VARCHAR or second int key in Pass 2!
    // ------------------------------------------------------------------------
    if (num_int_keys >= 1u && vn.total_rows >= 262144ULL && window <= 256u) {
        const uint32_t sketch_key_idx =
            (num_int_keys == 2u && eff_span[1] > eff_span[0]) ? 1u : 0u;
        if (eff_span[sketch_key_idx] >= 1024ULL) {
            uint32_t max_hcap = 1u << 22; // 4M slots (64 MiB ceiling; typical pass 1-8 MiB)
            const size_t sk_base_need =
                Align256(size_t(kNativeCompSketchBuckets) * sizeof(uint32_t)) +
                Align256(size_t(max_hcap) * sizeof(FlexGroupSlot)) +
                Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexCompCand)) + 16384u;
            const size_t sk_arena_extra =
                Align256(size_t(max_hcap) * sizeof(uint64_t)) + Align256(kNativeCompKeyArenaCap) +
                256u;
            bool sk_has_arena = sc.Ensure(sk_base_need + sk_arena_extra);
            if (sk_has_arena || sc.Ensure(sk_base_need)) {
                hipStream_t stream = sc.stream();
                BumpAlloc ba(sc.d_base(), sc.d_cap());
                uint32_t *d_sketch = ba.Alloc<uint32_t>(kNativeCompSketchBuckets);
                FlexGroupSlot *d_ht = ba.Alloc<FlexGroupSlot>(max_hcap);
                FlexCompCand *d_cands = ba.Alloc<FlexCompCand>(kGroupedAggMaxCands);
                uint32_t *d_bin_cnt = ba.Alloc<uint32_t>(kCompSketchHistBins);
                uint64_t *d_bin_rows = ba.Alloc<uint64_t>(kCompSketchHistBins);
                uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
                uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
                uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
                uint64_t *d_key_ol = sk_has_arena ? ba.Alloc<uint64_t>(max_hcap) : nullptr;
                uint8_t *d_key_arena =
                    sk_has_arena ? ba.Alloc<uint8_t>(kNativeCompKeyArenaCap) : nullptr;
                uint32_t *d_key_pos = sk_has_arena ? ba.Alloc<uint32_t>(1u) : nullptr;
                if (!d_key_ol || !d_key_arena || !d_key_pos) {
                    d_key_ol = nullptr;
                    d_key_arena = nullptr;
                    d_key_pos = nullptr;
                }

                if (d_sketch && d_ht && d_cands && d_bin_cnt && d_bin_rows && d_hist &&
                    d_cand_cnt && d_retry) {
                    if (hipMemsetAsync(d_sketch, 0,
                                       size_t(kNativeCompSketchBuckets) * sizeof(uint32_t),
                                       stream) != hipSuccess ||
                        hipMemsetAsync(d_bin_cnt, 0, size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                       stream) != hipSuccess ||
                        hipMemsetAsync(d_bin_rows, 0,
                                       size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                       stream) != hipSuccess) {
                        return -1;
                    }
                    const unsigned s_grid =
                        static_cast<unsigned>(std::min<uint64_t>((vn.total_rows + 255ULL) / 256ULL,
                                                                 1024ULL));
                    CompSketchBuildKernel<<<s_grid, 256, 0, stream>>>(
                        vn.total_rows, dev_c[sketch_key_idx], d_sketch, kNativeCompSketchMask);
                    CompSketchHistKernel<<<1024, 256, 0, stream>>>(
                        d_sketch, kNativeCompSketchBuckets, d_bin_cnt, d_bin_rows);

                    uint32_t *h_bc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                    uint64_t *h_br_p = reinterpret_cast<uint64_t *>(sc.h_meta() + 1024u);
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(h_bc_p, d_bin_cnt,
                                       size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(h_br_p, d_bin_rows,
                                       size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }
                    uint32_t h_bc[kCompSketchHistBins];
                    uint64_t h_br[kCompSketchHistBins];
                    std::memcpy(h_bc, h_bc_p, sizeof(h_bc));
                    std::memcpy(h_br, h_br_p, sizeof(h_br));

                    const uint64_t target_bkts = std::max<uint64_t>(uint64_t(window) * 4ULL, 64ULL);
                    uint64_t cum_b = 0ULL, cum_r = 0ULL;
                    int chosen_bin = -1;
                    uint64_t sel_b = 0ULL, sel_r = 0ULL;
                    for (int k = static_cast<int>(kCompSketchHistBins) - 1; k >= 2; --k) {
                        if (h_bc[k] == 0u) continue;
                        const uint64_t nb = cum_b + h_bc[k];
                        const uint64_t nr = cum_r + h_br[k];
                        if (cum_b > 0ULL && (nb > 262144ULL || nr > 25000000ULL)) break;
                        cum_b = nb;
                        cum_r = nr;
                        chosen_bin = k;
                        sel_b = cum_b;
                        sel_r = cum_r;
                        if (cum_b >= target_bkts) break;
                    }

                    if (chosen_bin >= 2 && sel_r <= 35000000ULL) {
                        uint32_t cur_thresh =
                            std::max<uint32_t>(2u, CompSketchBinLbHost(chosen_bin));
                        uint32_t cur_hcap = 1u << 17; // 128K slots = 2 MiB (L2-resident!)
                        while (cur_hcap < max_hcap &&
                               uint64_t(cur_hcap) < std::max<uint64_t>(sel_b * 16ULL, sel_r / 2ULL)) {
                            cur_hcap <<= 1u;
                        }

                        for (int attempt = 0; attempt < 2; ++attempt) {
                            if (hipMemsetAsync(d_ht, 0, size_t(cur_hcap) * sizeof(FlexGroupSlot),
                                               stream) != hipSuccess ||
                                hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                                (d_key_ol &&
                                 (hipMemsetAsync(d_key_ol, 0, size_t(cur_hcap) * sizeof(uint64_t),
                                                 stream) != hipSuccess ||
                                  hipMemsetAsync(d_key_pos, 0, sizeof(uint32_t), stream) !=
                                      hipSuccess))) {
                                return -1;
                            }
                            if (num_int_keys == 1u) {
                                NativeCompIntSketchInsertKernel<1u, 0u><<<s_grid, 256, 0, stream>>>(
                                    vview, vn.total_rows, vn.null_rows, filter_str_nonempty ? 1 : 0,
                                    dev_c[0], dev_c[1], d_precomp_full_h, d_dict_full_h, d_sketch,
                                    kNativeCompSketchMask, cur_thresh, d_ht, cur_hcap - 1u,
                                    d_key_ol, d_key_arena, kNativeCompKeyArenaCap, d_key_pos,
                                    d_retry);
                            } else if (sketch_key_idx == 0u) {
                                NativeCompIntSketchInsertKernel<2u, 0u><<<s_grid, 256, 0, stream>>>(
                                    vview, vn.total_rows, vn.null_rows, filter_str_nonempty ? 1 : 0,
                                    dev_c[0], dev_c[1], d_precomp_full_h, d_dict_full_h, d_sketch,
                                    kNativeCompSketchMask, cur_thresh, d_ht, cur_hcap - 1u,
                                    d_key_ol, d_key_arena, kNativeCompKeyArenaCap, d_key_pos,
                                    d_retry);
                            } else {
                                NativeCompIntSketchInsertKernel<2u, 1u><<<s_grid, 256, 0, stream>>>(
                                    vview, vn.total_rows, vn.null_rows, filter_str_nonempty ? 1 : 0,
                                    dev_c[0], dev_c[1], d_precomp_full_h, d_dict_full_h, d_sketch,
                                    kNativeCompSketchMask, cur_thresh, d_ht, cur_hcap - 1u,
                                    d_key_ol, d_key_arena, kNativeCompKeyArenaCap, d_key_pos,
                                    d_retry);
                            }

                            uint32_t *h_ret_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_ret_p, d_retry, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess) {
                                return -1;
                            }
                            if (*h_ret_p != 0u) {
                                if (cur_hcap < max_hcap) {
                                    cur_hcap = max_hcap;
                                    continue;
                                }
                                break;
                            }
                            std::vector<FlexCompCand> cands;
                            const int erc = extract_from_ht(d_ht, cur_hcap, d_cands, d_hist,
                                                            d_cand_cnt, cur_thresh, stream, cands);
                            if (erc < 0) return -1;
                            if (erc == 0) {
                                return EmitNativeCompCandsTopN(fcol, num_int_keys, window, cands,
                                                               stream, emit, user_ctx);
                            }
                            if (cur_thresh <= 2u) break;
                            uint32_t next_t = std::max<uint32_t>(2u, cur_thresh >> 2u);
                            if (erc >= 1000) {
                                const uint32_t lo = static_cast<uint32_t>(erc - 1000);
                                if (lo >= 2u && lo < cur_thresh) next_t = lo;
                            }
                            // Check if lowered threshold stays within reasonable surviving rows.
                            uint64_t next_r = 0ULL;
                            for (int k = static_cast<int>(kCompSketchHistBins) - 1; k >= 2; --k) {
                                if (h_bc[k] > 0u && CompSketchBinLbHost(k) >= (next_t >> 1u)) {
                                    next_r += h_br[k];
                                }
                            }
                            if (next_r > 40000000ULL) break; // Let Path 2B full composite sketch handle!
                            cur_thresh = next_t;
                            cur_hcap = std::min<uint32_t>(max_hcap, cur_hcap << 2u);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Path 2B: Full Composite 2-Pass Exact Upper-Bound Sketch (16 MiB L2-resident)
    // Handles arbitrary high-cardinality composite keys without ever overflowing!
    // ------------------------------------------------------------------------
    if (est_rows >= 262144ULL) {
        uint32_t max_hcap = 1u << 22; // 4M slots ceiling (64 MiB)
        const size_t full_sk_base_need =
            Align256(tiles.size() * sizeof(FlexTile)) +
            Align256(size_t(kNativeCompSketchBuckets) * sizeof(uint32_t)) +
            Align256(size_t(max_hcap) * sizeof(FlexGroupSlot)) +
            Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexCompCand)) + 16384u;
        const size_t full_sk_arena_extra =
            Align256(size_t(max_hcap) * sizeof(uint64_t)) + Align256(kNativeCompKeyArenaCap) +
            256u;
        bool p2b_has_arena = sc.Ensure(full_sk_base_need + full_sk_arena_extra);
        if (p2b_has_arena || sc.Ensure(full_sk_base_need)) {
            hipStream_t stream = sc.stream();
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            FlexTile *d_tiles = ba.Alloc<FlexTile>(tiles.size());
            uint32_t *d_sketch = ba.Alloc<uint32_t>(kNativeCompSketchBuckets);
            FlexGroupSlot *d_ht = ba.Alloc<FlexGroupSlot>(max_hcap);
            FlexCompCand *d_cands = ba.Alloc<FlexCompCand>(kGroupedAggMaxCands);
            uint32_t *d_bin_cnt = ba.Alloc<uint32_t>(kCompSketchHistBins);
            uint64_t *d_bin_rows = ba.Alloc<uint64_t>(kCompSketchHistBins);
            uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
            uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
            uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
            uint64_t *d_key_ol = p2b_has_arena ? ba.Alloc<uint64_t>(max_hcap) : nullptr;
            uint8_t *d_key_arena =
                p2b_has_arena ? ba.Alloc<uint8_t>(kNativeCompKeyArenaCap) : nullptr;
            uint32_t *d_key_pos = p2b_has_arena ? ba.Alloc<uint32_t>(1u) : nullptr;
            if (!d_key_ol || !d_key_arena || !d_key_pos) {
                d_key_ol = nullptr;
                d_key_arena = nullptr;
                d_key_pos = nullptr;
            }

            if (d_tiles && d_sketch && d_ht && d_cands && d_bin_cnt && d_bin_rows && d_hist &&
                d_cand_cnt && d_retry) {
                if (hipMemcpyAsync(d_tiles, tiles.data(), tiles.size() * sizeof(FlexTile),
                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemsetAsync(d_sketch, 0,
                                   size_t(kNativeCompSketchBuckets) * sizeof(uint32_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_bin_cnt, 0, size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_bin_rows, 0, size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                   stream) != hipSuccess) {
                    return -1;
                }
                const unsigned blks = std::min<unsigned>(1024u, static_cast<unsigned>(tiles.size()));
                NativeCompFullSketchBuildKernel<<<blks, 256, 0, stream>>>(
                    vview, d_tiles, static_cast<uint32_t>(tiles.size()), vn.null_rows,
                    filter_str_nonempty ? 1 : 0, num_int_keys, dev_c[0], dev_c[1], d_precomp_full_h,
                    d_dict_full_h, d_sketch);
                CompSketchHistKernel<<<1024, 256, 0, stream>>>(
                    d_sketch, kNativeCompSketchBuckets, d_bin_cnt, d_bin_rows);

                uint32_t *h_bc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint64_t *h_br_p = reinterpret_cast<uint64_t *>(sc.h_meta() + 1024u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_bc_p, d_bin_cnt,
                                   size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_br_p, d_bin_rows,
                                   size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                uint32_t h_bc[kCompSketchHistBins];
                uint64_t h_br[kCompSketchHistBins];
                std::memcpy(h_bc, h_bc_p, sizeof(h_bc));
                std::memcpy(h_br, h_br_p, sizeof(h_br));

                const uint64_t target_bkts = std::max<uint64_t>(uint64_t(window) * 16ULL, 256ULL);
                uint64_t cum_b = 0ULL, cum_r = 0ULL;
                int chosen_bin = -1;
                uint64_t sel_b = 0ULL;
                for (int k = static_cast<int>(kCompSketchHistBins) - 1; k >= 2; --k) {
                    if (h_bc[k] == 0u) continue;
                    const uint64_t nb = cum_b + h_bc[k];
                    const uint64_t nr = cum_r + h_br[k];
                    if (cum_b > 0ULL && (nb > 262144ULL || nr > 35000000ULL)) break;
                    cum_b = nb;
                    cum_r = nr;
                    chosen_bin = k;
                    sel_b = cum_b;
                    if (cum_b >= target_bkts) break;
                }

                if (chosen_bin >= 2) {
                    uint32_t cur_thresh = std::max<uint32_t>(2u, CompSketchBinLbHost(chosen_bin));
                    uint32_t cur_hcap = 1u << 16; // 64K slots = 1 MiB
                    while (cur_hcap < max_hcap && uint64_t(cur_hcap) < sel_b * 8ULL) {
                        cur_hcap <<= 1u;
                    }

                    for (int attempt = 0; attempt < 3; ++attempt) {
                        if (hipMemsetAsync(d_ht, 0, size_t(cur_hcap) * sizeof(FlexGroupSlot),
                                           stream) != hipSuccess ||
                            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                            (d_key_ol &&
                             (hipMemsetAsync(d_key_ol, 0, size_t(cur_hcap) * sizeof(uint64_t),
                                             stream) != hipSuccess ||
                              hipMemsetAsync(d_key_pos, 0, sizeof(uint32_t), stream) !=
                                  hipSuccess))) {
                            return -1;
                        }
                        NativeCompHashInsertKernel<true><<<blks, 256, 0, stream>>>(
                            vview, d_tiles, static_cast<uint32_t>(tiles.size()), vn.null_rows,
                            filter_str_nonempty ? 1 : 0, num_int_keys, dev_c[0], dev_c[1],
                            d_precomp_full_h, d_dict_full_h, d_sketch, cur_thresh, d_ht,
                            cur_hcap - 1u, d_key_ol, d_key_arena, kNativeCompKeyArenaCap,
                            d_key_pos, d_retry);

                        uint32_t *h_ret_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_ret_p, d_retry, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        if (*h_ret_p != 0u) {
                            if (cur_hcap < max_hcap) {
                                cur_hcap = std::min<uint32_t>(max_hcap, cur_hcap << 2u);
                                continue;
                            }
                            break;
                        }
                        std::vector<FlexCompCand> cands;
                        const int erc = extract_from_ht(d_ht, cur_hcap, d_cands, d_hist, d_cand_cnt,
                                                        cur_thresh, stream, cands);
                        if (erc < 0) return -1;
                        if (erc == 0) {
                            return EmitNativeCompCandsTopN(fcol, num_int_keys, window, cands,
                                                           stream, emit, user_ctx);
                        }
                        if (cur_thresh <= 2u) break;
                        uint32_t next_t = std::max<uint32_t>(2u, cur_thresh >> 2u);
                        if (erc >= 1000) {
                            const uint32_t lo = static_cast<uint32_t>(erc - 1000);
                            if (lo >= 2u && lo < cur_thresh) next_t = lo;
                        }
                        cur_thresh = next_t;
                        uint64_t est_b = 0ULL;
                        for (int k = static_cast<int>(kCompSketchHistBins) - 1; k >= 2; --k) {
                            if (h_bc[k] > 0u && CompSketchBinLbHost(k) >= (cur_thresh >> 1u)) {
                                est_b += h_bc[k];
                            }
                        }
                        while (cur_hcap < max_hcap && uint64_t(cur_hcap) < est_b * 8ULL) {
                            cur_hcap <<= 1u;
                        }
                    }
                }
            }
        }
    }

    // Path 2C: Direct Exact Hash Table (small columns or all-singleton Top-N)
    if (est_rows > 8000000ULL) return 1;
    uint32_t hcap = 4096u;
    const uint64_t goal = std::min<uint64_t>(est_rows * 2ULL, 1ULL << 23);
    while (hcap < goal) hcap <<= 1u;

    const size_t need = Align256(tiles.size() * sizeof(FlexTile)) +
                        Align256(size_t(hcap) * sizeof(FlexGroupSlot)) +
                        Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexCompCand)) + 8192u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    FlexTile *d_tiles = ba.Alloc<FlexTile>(tiles.size());
    FlexGroupSlot *d_ht = ba.Alloc<FlexGroupSlot>(hcap);
    FlexCompCand *d_cands = ba.Alloc<FlexCompCand>(kGroupedAggMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    if (!d_tiles || !d_ht || !d_cands || !d_hist || !d_cand_cnt || !d_retry) return 1;

    if (hipMemcpyAsync(d_tiles, tiles.data(), tiles.size() * sizeof(FlexTile),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_ht, 0, size_t(hcap) * sizeof(FlexGroupSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    const unsigned blks = std::min<unsigned>(1024u, static_cast<unsigned>(tiles.size()));
    NativeCompHashInsertKernel<false><<<blks, 256, 0, stream>>>(
        vview, d_tiles, static_cast<uint32_t>(tiles.size()), vn.null_rows,
        filter_str_nonempty ? 1 : 0, num_int_keys, dev_c[0], dev_c[1], d_precomp_full_h,
        d_dict_full_h, nullptr, 0u, d_ht, hcap - 1u, nullptr, nullptr, 0u, nullptr, d_retry);

    uint32_t *h_ret_p = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_ret_p, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (*h_ret_p != 0u) return 1;

    std::vector<FlexCompCand> cands;
    const int erc = extract_from_ht(d_ht, hcap, d_cands, d_hist, d_cand_cnt, 1ULL, stream, cands);
    if (erc != 0) return erc < 0 ? -1 : 1;
    return EmitNativeCompCandsTopN(fcol, num_int_keys, window, cands, stream, emit, user_ctx);
}

// ============================================================================
// Native COL_VARCHAR_NATIVE_COMP Grouped COUNT(DISTINCT int64)
// Exact Upper-Bound COUNT(*) Sketch + Iterative Batched Inline-Value Distinct
// ============================================================================
constexpr uint32_t kNativeStrDistMaxBatch = 256u;
constexpr uint32_t kNativeStrDistCandMapCap = 1024u;
constexpr uint32_t kNativeStrDistCandMapMask = kNativeStrDistCandMapCap - 1u;
constexpr uint32_t kNativeStrDistMaxRowCands = 4096u;
constexpr uint64_t kNativeStrDistMaxSubCapPerGrp = 1ULL << 25; // 33.5M slots
constexpr uint64_t kNativeStrDistMaxSubCapTotal = 1ULL << 26;  // 67.1M slots

struct NativeStrDistRowCand {
    uint32_t row_id;
    uint32_t rows;
    int64_t ikey;
    uint64_t gh;
    uint32_t gslot;
    uint8_t ikey_valid;
    uint8_t is_null;
    uint8_t is_empty;
    uint8_t _pad;
};

struct NativeDictEntryTile {
    uint32_t seg_idx;
    uint32_t start;
    uint32_t count;
};

static inline uint64_t CalcNativeDistSubCap(uint64_t grp_rows, int mode, uint64_t opt_max_pg) {
    uint64_t mult = 0ULL;
    uint64_t max_pg = kNativeStrDistMaxSubCapPerGrp;
    if (mode == 0) {
        mult = (grp_rows <= 4096ULL)
                   ? (grp_rows * 2ULL)
                   : std::max<uint64_t>(8192ULL, (grp_rows * 9ULL + 19ULL) / 20ULL);
        max_pg = std::min<uint64_t>(kNativeStrDistMaxSubCapPerGrp, opt_max_pg);
    } else if (mode == 1) {
        mult = (grp_rows * 3ULL + 1ULL) / 2ULL;
    } else {
        mult = grp_rows * 2ULL;
    }
    const uint64_t clamped = std::min<uint64_t>(std::max<uint64_t>(mult, 64ULL), max_pg);
    return (clamped + 63ULL) & ~63ULL;
}

// Warm Stage 1A (!has_ikey && filter_nonempty && precomp_full_h):
// Flat sequential scan of d_precomp_full_h[0..total_rows) with 2-slot reg + 512-slot LDS combiner!
__launch_bounds__(256)
__global__ void NativeStrDistFlatSketchKernel(const uint64_t *__restrict__ precomp_full_h,
                                              uint64_t total_rows,
                                              uint32_t *__restrict__ sketch) {
    constexpr uint64_t kEmptyEnt = 0xFFFFFFFF00000000ULL;
    __shared__ uint64_t s_ent[512];
    const uint32_t tx = threadIdx.x;
    s_ent[tx] = kEmptyEnt;
    s_ent[tx + 256u] = kEmptyEnt;
    __syncthreads();

    auto flush_lds = [&](uint32_t bkt, uint32_t add_n) {
        const uint32_t slot = bkt & 511u;
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_ent[slot]);
        uint32_t cur_b = static_cast<uint32_t>(cur >> 32u);
        uint32_t cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (cur_b == bkt && cur_c >= 2u) {
            atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
            return;
        }
        if (cur_b == 0xFFFFFFFFu) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            cur = prev;
            cur_b = static_cast<uint32_t>(cur >> 32u);
            cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        }
        if (cur_b == bkt) {
            if (cur_c >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            const uint64_t des =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(cur_c + add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            if (static_cast<uint32_t>(prev >> 32u) == bkt &&
                static_cast<uint32_t>(prev & 0xFFFFFFFFULL) >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            atomicAdd(sketch + bkt, add_n);
            return;
        }
        if (cur_c == 1u) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) {
                atomicAdd(sketch + cur_b, 1u);
                return;
            }
        }
        atomicAdd(sketch + bkt, add_n);
    };

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;

    uint32_t rb0 = 0xFFFFFFFFu, rc0 = 0u;
    uint32_t rb1 = 0xFFFFFFFFu, rc1 = 0u;
    uint32_t rr = 0u;

    auto push_hash = [&](uint64_t ph) {
        const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, ph, 0u);
        const uint32_t b = NativeFlexSketchBktDev(gh);
        if (b == rb0) {
            ++rc0;
        } else if (b == rb1) {
            ++rc1;
        } else if (rc0 == 0u) {
            rb0 = b;
            rc0 = 1u;
        } else if (rc1 == 0u) {
            rb1 = b;
            rc1 = 1u;
        } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
            flush_lds(rb0, rc0);
            rb0 = b;
            rc0 = 1u;
        } else {
            flush_lds(rb1, rc1);
            rb1 = b;
            rc1 = 1u;
        }
    };

    const uint64_t pair_end = blk_end & ~1ULL;
    for (uint64_t i = blk_start + static_cast<uint64_t>(tx) * 2ULL; i < pair_end; i += 512ULL) {
        const ulonglong2 v = *reinterpret_cast<const ulonglong2 *>(precomp_full_h + i);
        if ((v.x | v.y) == 0ULL) continue;
        if (v.x != 0ULL) push_hash(v.x);
        if (v.y != 0ULL) push_hash(v.y);
    }
    if (tx == 0u && pair_end < blk_end) {
        const uint64_t ph = precomp_full_h[pair_end];
        if (ph != 0ULL) push_hash(ph);
    }

    if (rc0 > 0u) flush_lds(rb0, rc0);
    if (rc1 > 0u) flush_lds(rb1, rc1);
    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint64_t ent = s_ent[k];
        const uint32_t fb = static_cast<uint32_t>(ent >> 32u);
        const uint32_t fc = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        if (fb != 0xFFFFFFFFu && fc > 0u) atomicAdd(sketch + fb, fc);
    }
}

// Compresses 16 MiB sketch (>= thresh) into a 512 KiB L2-hot bitset (wave32/wave64 portable).
__launch_bounds__(256)
__global__ void NativeStrDistMarkSketchHotBitsKernel(const uint32_t *__restrict__ sketch,
                                                     uint32_t num_buckets, uint32_t thresh,
                                                     uint32_t *__restrict__ hot_bits) {
    __shared__ uint32_t s_bits[8];
    const uint32_t tx = threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t base = blockIdx.x * 256u; base < num_buckets; base += stride) {
        if (tx < 8u) s_bits[tx] = 0u;
        __syncthreads();
        const uint32_t idx = base + tx;
        if (idx < num_buckets && sketch[idx] >= thresh) {
            atomicOr(&s_bits[tx >> 5u], 1u << (tx & 31u));
        }
        __syncthreads();
        if (tx < 8u && ((base >> 5u) + tx) < ((num_buckets + 31u) >> 5u)) {
            hot_bits[(base >> 5u) + tx] = s_bits[tx];
        }
        __syncthreads();
    }
}

// Out-of-line slow probe/insert helper for NativeStrDistGroupHotRowsKernel / FlatHeavyKernel:
// Keeps the hot loop tiny (low register count -> high occupancy!) and uses L2-coherent
// volatile byte reads instead of __ATOMIC_ACQUIRE (zero L1 cache flushes!).
template <bool HasIKey>
__device__ __noinline__ uint32_t NativeStrDistHeavyProbeInsertDev(
    const VNativeColView &vn, DevFixedCol dev_i, int64_t ik, uint8_t iv,
    uint32_t rid, uint64_t gh, uint32_t gh32, uint8_t snull, bool known_empty,
    uint32_t cur_seg, uint32_t cur_r_in_seg, uint32_t cur_ld_code,
    const VarcharNativeRowSpan &sp_in, bool sp_loaded_in,
    const uint64_t *sym_in, const uint8_t *slen_in,
    FlexGroupSlot *gtable, uint32_t gmask,
    uint64_t *key_ol, uint8_t *key_arena, uint32_t key_arena_cap, uint32_t *key_pos,
    uint32_t *s_hslot, uint32_t hb, uint32_t hs) {
    const DevFixedCol dummy_c{};
    const volatile uint8_t *v_ka = key_arena;
    VarcharNativeRowSpan sp = sp_in;
    const uint64_t *sym = sym_in;
    const uint8_t *slen = slen_in;
    bool sp_loaded = sp_loaded_in;
    auto ensure_sp = [&]() {
        if (!sp_loaded) {
            if (cur_ld_code != 0xFFFFFFFFu && cur_seg != 0xFFFFFFFFu) {
                const VarcharNativeSegDesc seg = vn.d_segs[cur_seg];
                if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                    sp = VarcharNativeReadLocalDictEntry(
                        cur_ld_code, seg.num_entries, seg.empty_code, seg.bytes_len,
                        vn.d_idx + seg.idx_off, vn.d_bytes + seg.bytes_off);
                    sp_loaded = true;
                    return;
                }
            }
            sp = (cur_seg != 0xFFFFFFFFu)
                     ? ReadVNativeSegRowDev(vn, cur_seg, cur_r_in_seg, sym, slen)
                     : ReadVNativeAbsRowDev(vn, rid, sym, slen);
            sp_loaded = true;
        }
    };

    const uint64_t gpk =
        (static_cast<uint64_t>(gh32) << 32u) | static_cast<uint64_t>(rid + 1u);
    const uint32_t base_s =
        static_cast<uint32_t>(MixU64To32(gh ^ 0x9E3779B97F4A7C15ULL)) & gmask;
    for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
        const uint32_t s = (base_s + p) & gmask;
        uint64_t cur = SgaAtomicLoadRelaxed(&gtable[s].packed);
        if (cur == 0ULL) {
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&gtable[s].packed),
                                            static_cast<U64>(0ULL), static_cast<U64>(gpk));
            if (prev == 0ULL) {
                if (key_ol) {
                    if (!snull && !known_empty) ensure_sp();
                    NativeCompPublishKeyOlDev(key_ol, key_arena, key_arena_cap, key_pos, s, snull,
                                              known_empty, sp, sym, slen);
                    if (hs == 0xFFFFFFFFu && SgaAtomicLoadRelaxed(&key_ol[s]) != 0ULL) {
                        (void)atomicCAS(&s_hslot[hb], 0xFFFFFFFFu, s);
                    }
                }
                return s;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32u) == gh32) {
            const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
            if constexpr (HasIKey) {
                if (!NativeCompIntKeysEqDev(1u, dev_i, dummy_c, orid, ik, 0LL, iv)) continue;
            }
            const uint64_t ol = key_ol ? SgaAtomicLoadRelaxed(&key_ol[s]) : 0ULL;
            bool eq = false;
            if (ol == kNativeKeyOlNull) {
                eq = (snull != 0u);
            } else if (ol == kNativeKeyOlEmpty) {
                if (snull == 0u) {
                    if (known_empty) {
                        eq = true;
                    } else {
                        ensure_sp();
                        eq = (!sp.is_null && sp.len == 0u);
                    }
                }
            } else if (ol != 0ULL && key_arena) {
                if (snull == 0u && !known_empty) {
                    ensure_sp();
                    const uint32_t klen = static_cast<uint32_t>(ol >> 33u);
                    const uint32_t koff = static_cast<uint32_t>((ol & 0x1FFFFFFFFULL) - 1ULL);
                    eq = sp.is_fsst
                             ? FsstEqualsVolatileFlat(sp.ptr, 0u, sp.len, sym, slen, v_ka + koff,
                                                      klen)
                             : (!sp.is_null && sp.len == klen &&
                                (klen == 0u || VolatileWordBytesEqRes(sp.ptr, v_ka + koff, klen)));
                }
            } else {
                if (cur_ld_code != 0xFFFFFFFFu && cur_seg != 0xFFFFFFFFu) {
                    const VarcharNativeSegDesc seg = vn.d_segs[cur_seg];
                    if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT &&
                        static_cast<uint64_t>(orid) >= seg.row_start &&
                        static_cast<uint64_t>(orid) <
                            seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                        const uint32_t o_loc = static_cast<uint32_t>(
                            static_cast<uint64_t>(orid) - seg.row_start);
                        const uint64_t *vwords =
                            (seg.valid_kind == TQEX_VALID_BITMASK && vn.d_valid_bits)
                                ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                                : nullptr;
                        const bool ov = ValidityBitIsValid(seg.valid_kind, vwords, o_loc);
                        const uint32_t raw_oc =
                            ov ? UnpackBitpackedU32(vn.d_packed + seg.packed_off, o_loc,
                                                    seg.bit_width)
                               : 0u;
                        const uint32_t oc = (ov && raw_oc < seg.num_entries) ? raw_oc : 0u;
                        if (oc == cur_ld_code) eq = true;
                    }
                }
                if (!eq) {
                    ensure_sp();
                    eq = FlexCompKeysEqDev(vn, HasIKey ? 1u : 0u, dev_i, dummy_c, orid, ik, 0LL,
                                           iv, sp, sym, slen);
                }
            }
            if (eq) {
                if (ol != 0ULL && hs == 0xFFFFFFFFu) {
                    (void)atomicCAS(&s_hslot[hb], 0xFFFFFFFFu, s);
                }
                return s;
            }
        }
    }
    return 0xFFFFFFFFu;
}

// Ultra-lean Stage 1B-1 (~20 regs, 100% occupancy):
// Scans 100M d_precomp_full_h at full DRAM roofline (~0.85 ms), writing ONLY surviving row_ids
// into the low 32 bits of d_heavy_pairs (in-place!).
__launch_bounds__(256)
__global__ void NativeStrDistFilterHotRowsKernel(
    uint64_t total_rows,
    const uint64_t *__restrict__ precomp_full_h,
    const uint32_t *__restrict__ sk_hot_bits,
    uint64_t *__restrict__ heavy_pairs, uint32_t max_heavy_pairs,
    uint32_t *__restrict__ heavy_cnt, uint32_t *__restrict__ heavy_ovf) {
    constexpr uint32_t kBufCap = 512u;
    __shared__ uint32_t s_rids[kBufCap];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;

    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_cnt = 0u;
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 511ULL) & ~511ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;
    const uint64_t pair_end = blk_end & ~1ULL;

    bool loc_ovf = false;
    auto flush_buf = [&]() {
        __syncthreads();
        const uint32_t raw_n = s_cnt;
        // Latch raw_n across all warps before tx == 0 clears s_cnt so no warp diverges
        // around the inner __syncthreads() or skips writing its slice of heavy_pairs.
        __syncthreads();
        if (raw_n > 0u) {
            const uint32_t n = (raw_n <= kBufCap) ? raw_n : kBufCap;
            if (tx == 0u) {
                if (*static_cast<const volatile uint32_t *>(heavy_ovf) == 0u) {
                    s_base = atomicAdd(heavy_cnt, n);
                    if (s_base > max_heavy_pairs || n > max_heavy_pairs - s_base) {
                        atomicExch(heavy_ovf, 1u);
                        s_base = 0xFFFFFFFFu;
                    }
                } else {
                    s_base = 0xFFFFFFFFu;
                }
                s_cnt = 0u;
            }
            __syncthreads();
            const uint32_t b = s_base;
            if (b != 0xFFFFFFFFu) {
                for (uint32_t k = tx; k < n; k += 256u) {
                    heavy_pairs[b + k] = static_cast<uint64_t>(s_rids[k]);
                }
            } else {
                loc_ovf = true;
            }
            __syncthreads();
        }
    };

    auto push_rid = [&](uint64_t i, uint64_t ph) {
        const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, ph, 0u);
        const uint32_t bkt = NativeFlexSketchBktDev(gh);
        if (((sk_hot_bits[bkt >> 5u] >> (bkt & 31u)) & 1u) == 0u) return;
        if (loc_ovf) return;
        const uint32_t pos = atomicAdd(&s_cnt, 1u);
        if (pos < kBufCap) {
            s_rids[pos] = static_cast<uint32_t>(i);
        } else if (*static_cast<const volatile uint32_t *>(heavy_ovf) == 0u) {
            const uint32_t gpos = atomicAdd(heavy_cnt, 1u);
            if (gpos < max_heavy_pairs) {
                heavy_pairs[gpos] = static_cast<uint64_t>(static_cast<uint32_t>(i));
            } else {
                atomicExch(heavy_ovf, 1u);
                loc_ovf = true;
            }
        } else {
            loc_ovf = true;
        }
    };

    uint32_t iter = 0u;
    for (uint64_t base = blk_start; base < blk_end; base += 512ULL, ++iter) {
        const uint64_t i = base + static_cast<uint64_t>(tx) * 2ULL;
        if (i < pair_end) {
            const ulonglong2 v = *reinterpret_cast<const ulonglong2 *>(precomp_full_h + i);
            if ((v.x | v.y) != 0ULL) {
                if (v.x != 0ULL) push_rid(i, v.x);
                if (v.y != 0ULL) push_rid(i + 1ULL, v.y);
            }
        }
        if (tx == 0u && base <= pair_end && pair_end < base + 512ULL && pair_end < blk_end) {
            const uint64_t ph = precomp_full_h[pair_end];
            if (ph != 0ULL) push_rid(pair_end, ph);
        }
        if ((iter & 7u) == 7u) flush_buf();
    }
    flush_buf();
}

// Stage 1B-1 (Tile/Dict-Hash Compact Filter — works for BOTH !HasIKey AND HasIKey!):
// Scans bitpacked LOCAL_DICT codes (using d_entry_pass or d_dict_full_h) and non-dict segments,
// compacting ONLY surviving hot row_ids into the low 32 bits of d_heavy_pairs!
template <bool HasIKey>
__launch_bounds__(256)
__global__ void NativeStrDistFilterHotTilesKernel(
    VNativeColView vn, const FlexTile *__restrict__ tiles, uint32_t num_tiles,
    uint64_t null_rows, int32_t filter_nonempty, DevFixedCol dev_i,
    const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ dict_full_h,
    const uint8_t *__restrict__ d_entry_pass,
    const uint32_t *__restrict__ sk_hot_bits,
    uint64_t *__restrict__ heavy_pairs, uint32_t max_heavy_pairs,
    uint32_t *__restrict__ heavy_cnt, uint32_t *__restrict__ heavy_ovf) {
    constexpr uint32_t kBufCap = 512u;
    __shared__ uint32_t s_rids[kBufCap];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_base;
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_cnt = 0u;
    __syncthreads();

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    if (t_start >= num_tiles) return;
    const uint32_t t_end = (t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                 : num_tiles;

    bool loc_ovf = false;
    auto flush_buf = [&](bool force) {
        __syncthreads();
        const uint32_t raw_n = s_cnt;
        // Latch raw_n across all warps before tx == 0 clears s_cnt so no warp diverges
        // around the inner __syncthreads() or skips writing its slice of heavy_pairs.
        __syncthreads();
        if (force ? (raw_n > 0u) : (raw_n >= 256u)) {
            const uint32_t n = (raw_n <= kBufCap) ? raw_n : kBufCap;
            if (tx == 0u) {
                if (*static_cast<const volatile uint32_t *>(heavy_ovf) == 0u) {
                    s_base = atomicAdd(heavy_cnt, n);
                    if (s_base > max_heavy_pairs || n > max_heavy_pairs - s_base) {
                        atomicExch(heavy_ovf, 1u);
                        s_base = 0xFFFFFFFFu;
                    }
                } else {
                    s_base = 0xFFFFFFFFu;
                }
                s_cnt = 0u;
            }
            __syncthreads();
            const uint32_t b = s_base;
            if (b != 0xFFFFFFFFu) {
                for (uint32_t k = tx; k < n; k += 256u) {
                    heavy_pairs[b + k] = static_cast<uint64_t>(s_rids[k]);
                }
            } else {
                loc_ovf = true;
            }
            __syncthreads();
        }
    };

    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    for (uint32_t t = t_start; t < t_end && !loc_ovf; ++t) {
        const FlexTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const bool is_ld_fast = (!HasIKey && d_entry_pass != nullptr &&
                                 seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT);
        const bool load_fsst = (!precomp_full_h && seg.encoding == TQEX_VNATIVE_SEG_FSST &&
                                seg.has_symtable);
        if (load_fsst && seg.fsst_seg_id != cached_fsst_id) {
            __syncthreads();
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = vn.d_fsst_syms[fbase + tx];
            s_slen[tx] = vn.d_fsst_slens[fbase + tx];
            cached_fsst_id = seg.fsst_seg_id;
            __syncthreads();
        }

        const uint64_t seg_rs = seg.row_start;
        const uint8_t *seg_packed = is_ld_fast ? (vn.d_packed + seg.packed_off) : nullptr;
        const uint8_t *seg_epass = is_ld_fast ? (d_entry_pass + seg.weights_off) : nullptr;
        const uint64_t *seg_dict_h =
            (is_ld_fast && dict_full_h) ? (dict_full_h + seg.weights_off) : nullptr;
        const uint32_t *seg_idx_buf = is_ld_fast ? (vn.d_idx + seg.idx_off) : nullptr;
        const uint64_t *vwords = (is_ld_fast && seg.valid_kind == TQEX_VALID_BITMASK &&
                                  vn.d_valid_bits)
                                     ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;

        for (uint32_t base_loc = 0u; base_loc < tile.count && !loc_ovf; base_loc += 256u) {
            const uint32_t loc = base_loc + tx;
            if (loc < tile.count) {
                const uint32_t r_in_seg = tile.row_off + loc;
                const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
                bool keep = false;

                if (is_ld_fast) {
                    const bool valid = ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg);
                    const uint32_t code =
                        valid ? UnpackBitpackedU32(seg_packed, r_in_seg, seg.bit_width) : 0u;
                    if (!valid || code == 0u || code >= seg.num_entries || code == seg.empty_code) {
                        keep = (filter_nonempty == 0);
                    } else if (seg_epass[code] != 0u) {
                        keep = true;
                    } else if (filter_nonempty == 0) {
                        const bool is_empty_e =
                            seg_dict_h ? (seg_dict_h[code] == 0ULL)
                                       : (seg_idx_buf[code] == seg_idx_buf[code - 1u]);
                        if (is_empty_e) keep = true;
                    }
                } else {
                    uint8_t snull = 0u;
                    bool known_empty = false;
                    uint32_t ld_code = 0xFFFFFFFFu;
                    bool skip = false;
                    const uint64_t sh = NativeReadRowHashSegQuickDev(
                        vn, seg, tile.seg_idx, r_in_seg, rid, precomp_full_h, dict_full_h,
                        null_rows, load_fsst ? s_sym : nullptr, load_fsst ? s_slen : nullptr,
                        filter_nonempty, snull, known_empty, ld_code, skip);
                    if (!skip) {
                        if constexpr (!HasIKey) {
                            if (filter_nonempty == 0 && (snull != 0u || known_empty)) {
                                keep = true;
                            } else {
                                const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, sh, snull);
                                const uint32_t bkt = NativeFlexSketchBktDev(gh);
                                keep = (((sk_hot_bits[bkt >> 5u] >> (bkt & 31u)) & 1u) != 0u);
                            }
                        } else {
                            uint8_t iv = 0u;
                            const int64_t ik = ReadIntKeyDev(dev_i, rid, iv);
                            const uint64_t gh = MixCompFlexHash(1u, ik, 0LL, iv, sh, snull);
                            const uint32_t bkt = NativeFlexSketchBktDev(gh);
                            keep = (((sk_hot_bits[bkt >> 5u] >> (bkt & 31u)) & 1u) != 0u);
                        }
                    }
                }

                if (keep) {
                    const uint32_t pos = atomicAdd(&s_cnt, 1u);
                    if (pos < kBufCap) s_rids[pos] = rid;
                }
            }
            flush_buf(false);
        }
    }
    flush_buf(true);
}

// Stage 1B-2: Groups ONLY the compacted hot row_ids in d_heavy_pairs[0..hot_cnt)
// and tags each entry's upper 32 bits with exact gslot in-place! Works for BOTH !HasIKey & HasIKey!
template <bool HasIKey>
__launch_bounds__(256)
__global__ void NativeStrDistGroupHotRowsKernel(
    VNativeColView vn, uint64_t null_rows, DevFixedCol dev_i,
    const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ dict_full_h,
    uint64_t *__restrict__ heavy_pairs, uint32_t hot_cnt,
    FlexGroupSlot *__restrict__ gtable, uint32_t gmask,
    uint64_t *__restrict__ key_ol, uint8_t *__restrict__ key_arena, uint32_t key_arena_cap,
    uint32_t *__restrict__ key_pos, uint32_t *__restrict__ retry) {
    constexpr uint32_t kHotSlots = 1024u;
    __shared__ uint32_t s_hslot[kHotSlots];
    __shared__ uint32_t s_hcnt[kHotSlots];

    const uint32_t tx = threadIdx.x;
    for (uint32_t k = tx; k < kHotSlots; k += 256u) {
        s_hslot[k] = 0xFFFFFFFFu;
        s_hcnt[k] = 0u;
    }
    __syncthreads();

    auto flush_hot = [&](uint32_t slot, uint32_t hb, uint32_t acc) {
        const uint32_t cur = *static_cast<const volatile uint32_t *>(&s_hslot[hb]);
        if (cur == slot) {
            atomicAdd(&s_hcnt[hb], acc);
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&gtable[slot].count), static_cast<U64>(acc));
        }
    };

    const uint32_t nb = gridDim.x;
    const uint32_t raw_chunk = (hot_cnt + nb - 1u) / nb;
    const uint32_t chunk = (raw_chunk + 255u) & ~255u;
    const uint32_t blk_start = blockIdx.x * chunk;
    if (blk_start >= hot_cnt) return;
    const uint32_t blk_end = (blk_start + chunk < hot_cnt) ? (blk_start + chunk) : hot_cnt;

    const DevFixedCol dummy_c{};
    const volatile uint8_t *v_ka = key_arena;
    uint32_t c_seg = 0xFFFFFFFFu;
    VarcharNativeSegDesc c_seg_desc{};
    uint64_t c_rs = 0ULL, c_re = 0ULL;
    uint32_t reg_slot = 0xFFFFFFFFu;
    uint32_t reg_hb = 0u;
    uint32_t reg_cnt = 0u;
    uint32_t reg_seg = 0xFFFFFFFFu;
    uint32_t reg_ld_code = 0xFFFFFFFFu;
    int64_t reg_ik = 0LL;
    uint8_t reg_iv = 0u;

    for (uint32_t idx = blk_start + tx; idx < blk_end; idx += 256u) {
        const uint32_t rid = static_cast<uint32_t>(heavy_pairs[idx] & 0xFFFFFFFFULL);
        uint32_t r_in_seg = 0u;
        const uint64_t r64 = static_cast<uint64_t>(rid);
        if (c_seg == 0xFFFFFFFFu || r64 < c_rs || r64 >= c_re) {
            c_seg = FindVNativeSegDev(vn, r64, r_in_seg);
            if (c_seg == 0xFFFFFFFFu) continue;
            c_seg_desc = vn.d_segs[c_seg];
            c_rs = c_seg_desc.row_start;
            c_re = c_rs + static_cast<uint64_t>(c_seg_desc.row_count);
        } else {
            r_in_seg = static_cast<uint32_t>(r64 - c_rs);
        }

        uint8_t snull = 0u;
        bool known_empty = false;
        uint32_t ld_code = 0xFFFFFFFFu;
        bool skip = false;
        const uint64_t ph = NativeReadRowHashSegQuickDev(
            vn, c_seg_desc, c_seg, r_in_seg, rid, precomp_full_h, dict_full_h, null_rows,
            nullptr, nullptr, 0, snull, known_empty, ld_code, skip);

        int64_t ik = 0LL;
        uint8_t iv = 0u;
        if constexpr (HasIKey) {
            ik = ReadIntKeyDev(dev_i, rid, iv);
        }

        if (reg_slot != 0xFFFFFFFFu && ld_code != 0xFFFFFFFFu && c_seg == reg_seg &&
            ld_code == reg_ld_code && (!HasIKey || (iv == reg_iv && (!iv || ik == reg_ik)))) {
            ++reg_cnt;
            heavy_pairs[idx] =
                (static_cast<uint64_t>(reg_slot) << 32u) | static_cast<uint64_t>(rid);
            continue;
        }

        const uint64_t gh = MixCompFlexHash(HasIKey ? 1u : 0u, ik, 0LL, iv, ph, snull);
        const uint32_t gh32 = static_cast<uint32_t>(gh ^ (gh >> 32u));
        const uint32_t hb = (gh32 ^ (gh32 >> 10u) ^ (gh32 >> 20u)) & (kHotSlots - 1u);

        VarcharNativeRowSpan sp{};
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        bool sp_loaded = false;
        auto load_sp = [&]() {
            if (!sp_loaded) {
                if (ld_code != 0xFFFFFFFFu && c_seg_desc.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                    sp = VarcharNativeReadLocalDictEntry(
                        ld_code, c_seg_desc.num_entries, c_seg_desc.empty_code,
                        c_seg_desc.bytes_len, vn.d_idx + c_seg_desc.idx_off,
                        vn.d_bytes + c_seg_desc.bytes_off);
                } else {
                    sp = ReadVNativeSegRowDev(vn, c_seg, r_in_seg, sym, slen);
                }
                sp_loaded = true;
            }
        };

        uint32_t found = 0xFFFFFFFFu;
        const uint32_t hs = *static_cast<const volatile uint32_t *>(&s_hslot[hb]);
        if (hs != 0xFFFFFFFFu) {
            const uint64_t pk = SgaAtomicLoadRelaxed(&gtable[hs].packed);
            if (pk != 0ULL && static_cast<uint32_t>(pk >> 32u) == gh32) {
                bool int_ok = true;
                if constexpr (HasIKey) {
                    const uint32_t orid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
                    int_ok = NativeCompIntKeysEqDev(1u, dev_i, dummy_c, orid, ik, 0LL, iv);
                }
                if (int_ok) {
                    const uint64_t ol = SgaAtomicLoadRelaxed(&key_ol[hs]);
                    if (ol == kNativeKeyOlNull) {
                        if (snull != 0u) found = hs;
                    } else if (ol == kNativeKeyOlEmpty) {
                        if (snull == 0u) {
                            if (known_empty) {
                                found = hs;
                            } else {
                                load_sp();
                                if (!sp.is_null && sp.len == 0u) found = hs;
                            }
                        }
                    } else if (ol != 0ULL && snull == 0u && !known_empty) {
                        load_sp();
                        const uint32_t klen = static_cast<uint32_t>(ol >> 33u);
                        const uint32_t koff = static_cast<uint32_t>((ol & 0x1FFFFFFFFULL) - 1ULL);
                        const bool eq =
                            sp.is_fsst
                                ? FsstEqualsVolatileFlat(sp.ptr, 0u, sp.len, sym, slen, v_ka + koff,
                                                         klen)
                                : (!sp.is_null && sp.len == klen &&
                                   (klen == 0u ||
                                    VolatileWordBytesEqRes(sp.ptr, v_ka + koff, klen)));
                        if (eq) found = hs;
                    }
                }
            }
        }
        if (found == 0xFFFFFFFFu) {
            found = NativeStrDistHeavyProbeInsertDev<HasIKey>(
                vn, dev_i, ik, iv, rid, gh, gh32, snull, known_empty, c_seg, r_in_seg, ld_code, sp,
                sp_loaded, sym, slen, gtable, gmask, key_ol, key_arena, key_arena_cap, key_pos,
                s_hslot, hb, hs);
        }
        if (found == 0xFFFFFFFFu) {
            atomicExch(retry, 1u);
            continue;
        }
        if (found == reg_slot) {
            ++reg_cnt;
        } else {
            if (reg_cnt > 0u) flush_hot(reg_slot, reg_hb, reg_cnt);
            reg_slot = found;
            reg_hb = hb;
            reg_cnt = 1u;
        }
        reg_seg = c_seg;
        reg_ld_code = ld_code;
        reg_ik = ik;
        reg_iv = iv;
        heavy_pairs[idx] = (static_cast<uint64_t>(found) << 32u) | static_cast<uint64_t>(rid);
    }

    if (reg_cnt > 0u) flush_hot(reg_slot, reg_hb, reg_cnt);
    __syncthreads();
    for (uint32_t k = tx; k < kHotSlots; k += 256u) {
        if (s_hslot[k] != 0xFFFFFFFFu && s_hcnt[k] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(&gtable[s_hslot[k]].count),
                      static_cast<U64>(s_hcnt[k]));
        }
    }
}

// Fallback Stage 1B (used ONLY if hot_cnt > max_heavy_pairs): direct scan without compaction.
__launch_bounds__(256)
__global__ void NativeStrDistFlatHeavyKernel(
    VNativeColView vn, uint64_t total_rows,
    const uint64_t *__restrict__ precomp_full_h,
    const uint32_t *__restrict__ sk_hot_bits,
    FlexGroupSlot *__restrict__ gtable, uint32_t gmask,
    uint64_t *__restrict__ key_ol, uint8_t *__restrict__ key_arena, uint32_t key_arena_cap,
    uint32_t *__restrict__ key_pos,
    uint64_t *__restrict__ heavy_pairs, uint32_t max_heavy_pairs,
    uint32_t *__restrict__ heavy_cnt, uint32_t *__restrict__ heavy_ovf,
    uint32_t *__restrict__ retry) {
    constexpr uint32_t kHotSlots = 1024u;
    constexpr uint32_t kSmemPairCap = 512u;
    __shared__ uint32_t s_hslot[kHotSlots];
    __shared__ uint32_t s_hcnt[kHotSlots];
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t s_pbuf[kSmemPairCap];
    __shared__ uint32_t s_pcnt;
    __shared__ uint32_t s_pbase;
    __shared__ uint32_t s_bseg;
    __shared__ uint32_t s_bfs_id;
    __shared__ uint64_t s_brs;
    __shared__ uint64_t s_bre;
    __shared__ int32_t s_benc;
    __shared__ uint8_t s_bhas_sym;

    const uint32_t tx = threadIdx.x;
    for (uint32_t k = tx; k < kHotSlots; k += 256u) {
        s_hslot[k] = 0xFFFFFFFFu;
        s_hcnt[k] = 0u;
    }
    if (tx == 0u) {
        s_pcnt = 0u;
        s_bseg = 0xFFFFFFFFu;
        s_bfs_id = 0xFFFFFFFFu;
        s_brs = 0ULL;
        s_bre = 0ULL;
        s_benc = -1;
        s_bhas_sym = 0u;
    }
    __syncthreads();

    auto flush_hot = [&](uint32_t slot, uint32_t hb, uint32_t acc) {
        const uint32_t cur = *static_cast<const volatile uint32_t *>(&s_hslot[hb]);
        if (cur == slot) {
            atomicAdd(&s_hcnt[hb], acc);
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&gtable[slot].count), static_cast<U64>(acc));
        }
    };

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 511ULL) & ~511ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;

    const volatile uint8_t *v_ka = key_arena;
    uint32_t c_seg = 0xFFFFFFFFu;
    uint64_t c_rs = 0ULL, c_re = 0ULL;
    uint32_t reg_slot = 0xFFFFFFFFu;
    uint32_t reg_hb = 0u;
    uint32_t reg_cnt = 0u;
    bool loc_ovf = (heavy_pairs == nullptr || max_heavy_pairs == 0u);

    auto flush_block_pairs = [&]() {
        __syncthreads();
        const uint32_t raw_n = s_pcnt;
        // Latch raw_n across all warps before tx == 0 clears s_pcnt so no warp diverges
        // around the inner __syncthreads() or skips writing its slice of heavy_pairs.
        __syncthreads();
        if (raw_n > 0u) {
            const uint32_t n = (raw_n <= kSmemPairCap) ? raw_n : kSmemPairCap;
            if (tx == 0u) {
                if (*static_cast<const volatile uint32_t *>(heavy_ovf) == 0u) {
                    s_pbase = atomicAdd(heavy_cnt, n);
                    if (s_pbase > max_heavy_pairs || n > max_heavy_pairs - s_pbase) {
                        atomicExch(heavy_ovf, 1u);
                        s_pbase = 0xFFFFFFFFu;
                    }
                } else {
                    s_pbase = 0xFFFFFFFFu;
                }
                s_pcnt = 0u;
            }
            __syncthreads();
            const uint32_t pbase = s_pbase;
            if (pbase != 0xFFFFFFFFu) {
                for (uint32_t k = tx; k < n; k += 256u) {
                    heavy_pairs[pbase + k] = s_pbuf[k];
                }
            } else {
                loc_ovf = true;
            }
            __syncthreads();
        }
    };

    auto push_pair = [&](uint64_t pair_val) {
        if (loc_ovf) return;
        const uint32_t pos = atomicAdd(&s_pcnt, 1u);
        if (pos < kSmemPairCap) {
            s_pbuf[pos] = pair_val;
        } else {
            if (*static_cast<const volatile uint32_t *>(heavy_ovf) == 0u) {
                const uint32_t gpos = atomicAdd(heavy_cnt, 1u);
                if (gpos < max_heavy_pairs) {
                    heavy_pairs[gpos] = pair_val;
                } else {
                    atomicExch(heavy_ovf, 1u);
                    loc_ovf = true;
                }
            } else {
                loc_ovf = true;
            }
        }
    };

    auto process_row = [&](uint64_t i, uint64_t ph, bool use_blk_fsst, uint64_t blk_rs,
                           const uint8_t *blk_bytes, const uint32_t *blk_coffs,
                           const uint32_t *blk_clens) {
        const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, ph, 0u);
        const uint32_t bkt = NativeFlexSketchBktDev(gh);
        if (((sk_hot_bits[bkt >> 5u] >> (bkt & 31u)) & 1u) == 0u) return;

        VarcharNativeRowSpan sp{};
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        if (use_blk_fsst) {
            const uint32_t r_loc = static_cast<uint32_t>(i - blk_rs);
            const uint32_t cl = blk_clens[r_loc];
            if (cl > 0u) {
                sp.ptr = blk_bytes + blk_coffs[r_loc];
                sp.len = cl;
                sp.is_fsst = 1u;
            }
            sym = s_sym;
            slen = s_slen;
        } else {
            uint32_t r_in_seg = 0u;
            if (c_seg == 0xFFFFFFFFu || i < c_rs || i >= c_re) {
                c_seg = FindVNativeSegDev(vn, i, r_in_seg);
                if (c_seg == 0xFFFFFFFFu) return;
                c_rs = vn.d_segs[c_seg].row_start;
                c_re = c_rs + static_cast<uint64_t>(vn.d_segs[c_seg].row_count);
            } else {
                r_in_seg = static_cast<uint32_t>(i - c_rs);
            }
            sp = ReadVNativeSegRowDev(vn, c_seg, r_in_seg, sym, slen);
        }

        const uint32_t rid = static_cast<uint32_t>(i);
        const uint32_t gh32 = static_cast<uint32_t>(gh ^ (gh >> 32u));
        const uint32_t hb = (gh32 ^ (gh32 >> 10u) ^ (gh32 >> 20u)) & (kHotSlots - 1u);

        uint32_t found = 0xFFFFFFFFu;
        const uint32_t hs = *static_cast<const volatile uint32_t *>(&s_hslot[hb]);
        if (hs != 0xFFFFFFFFu) {
            const uint64_t pk = SgaAtomicLoadRelaxed(&gtable[hs].packed);
            if (static_cast<uint32_t>(pk >> 32u) == gh32) {
                const uint64_t ol = SgaAtomicLoadRelaxed(&key_ol[hs]);
                if (ol != 0ULL) {
                    const uint32_t klen = static_cast<uint32_t>(ol >> 33u);
                    const uint32_t koff = static_cast<uint32_t>((ol & 0x1FFFFFFFFULL) - 1ULL);
                    const bool eq =
                        sp.is_fsst
                            ? FsstEqualsVolatileFlat(sp.ptr, 0u, sp.len, sym, slen, v_ka + koff,
                                                     klen)
                            : (!sp.is_null && sp.len == klen &&
                               (klen == 0u || VolatileWordBytesEqRes(sp.ptr, v_ka + koff, klen)));
                    if (eq) found = hs;
                }
            }
        }

        if (found == 0xFFFFFFFFu) {
            const DevFixedCol dummy_c{};
            found = NativeStrDistHeavyProbeInsertDev<false>(
                vn, dummy_c, 0LL, 0u, rid, gh, gh32, 0u, false, 0xFFFFFFFFu, 0u, 0xFFFFFFFFu, sp,
                true, sym, slen, gtable, gmask, key_ol, key_arena, key_arena_cap, key_pos, s_hslot,
                hb, hs);
        }

        if (found == 0xFFFFFFFFu) {
            atomicExch(retry, 1u);
            return;
        }
        if (found == reg_slot) {
            ++reg_cnt;
        } else {
            if (reg_cnt > 0u) flush_hot(reg_slot, reg_hb, reg_cnt);
            reg_slot = found;
            reg_hb = hb;
            reg_cnt = 1u;
        }
        push_pair((static_cast<uint64_t>(found) << 32u) | static_cast<uint64_t>(rid));
    };

    const uint64_t pair_end = blk_end & ~1ULL;
    const uint8_t *blk_bytes = nullptr;
    const uint32_t *blk_coffs = nullptr;
    const uint32_t *blk_clens = nullptr;
    uint32_t iter = 0u;
    for (uint64_t base = blk_start; base < blk_end; base += 512ULL, ++iter) {
        const uint64_t tile_end = (base + 512ULL < blk_end) ? (base + 512ULL) : blk_end;
        if (s_bseg == 0xFFFFFFFFu || base < s_brs || tile_end > s_bre) {
            __syncthreads();
            if (tx == 0u) {
                uint32_t r_dummy = 0u;
                const uint32_t seg_i = FindVNativeSegDev(vn, base, r_dummy);
                if (seg_i != 0xFFFFFFFFu) {
                    const VarcharNativeSegDesc sg = vn.d_segs[seg_i];
                    s_bseg = seg_i;
                    s_brs = sg.row_start;
                    s_bre = sg.row_start + static_cast<uint64_t>(sg.row_count);
                    s_benc = sg.encoding;
                    s_bhas_sym = sg.has_symtable;
                } else {
                    s_bseg = 0xFFFFFFFFu;
                    s_brs = 0ULL;
                    s_bre = 0ULL;
                    s_benc = -1;
                    s_bhas_sym = 0u;
                }
            }
            __syncthreads();
            if (s_bseg != 0xFFFFFFFFu && s_benc == TQEX_VNATIVE_SEG_FSST && s_bhas_sym != 0u) {
                const VarcharNativeSegDesc sg = vn.d_segs[s_bseg];
                if (sg.fsst_seg_id != s_bfs_id) {
                    const size_t fbase = static_cast<size_t>(sg.fsst_seg_id) * 256u;
                    s_sym[tx] = vn.d_fsst_syms[fbase + tx];
                    s_slen[tx] = vn.d_fsst_slens[fbase + tx];
                    __syncthreads();
                    if (tx == 0u) s_bfs_id = sg.fsst_seg_id;
                    __syncthreads();
                }
                blk_bytes = vn.d_bytes + sg.bytes_off;
                blk_coffs = vn.d_fsst_coffs + sg.fsst_row_off;
                blk_clens = vn.d_fsst_clens + sg.fsst_row_off;
            }
        }
        const bool use_blk_fsst = (s_bseg != 0xFFFFFFFFu && s_benc == TQEX_VNATIVE_SEG_FSST &&
                                   s_bhas_sym != 0u && base >= s_brs && tile_end <= s_bre);

        const uint64_t i = base + static_cast<uint64_t>(tx) * 2ULL;
        if (i < pair_end) {
            const ulonglong2 v = *reinterpret_cast<const ulonglong2 *>(precomp_full_h + i);
            if ((v.x | v.y) != 0ULL) {
                if (v.x != 0ULL) {
                    process_row(i, v.x, use_blk_fsst, s_brs, blk_bytes, blk_coffs, blk_clens);
                }
                if (v.y != 0ULL) {
                    process_row(i + 1ULL, v.y, use_blk_fsst, s_brs, blk_bytes, blk_coffs,
                                blk_clens);
                }
            }
        }
        if (tx == 0u && base <= pair_end && pair_end < tile_end && pair_end < blk_end) {
            const uint64_t ph = precomp_full_h[pair_end];
            if (ph != 0ULL) {
                process_row(pair_end, ph, use_blk_fsst, s_brs, blk_bytes, blk_coffs, blk_clens);
            }
        }
        if ((iter & 7u) == 7u) {
            flush_block_pairs();
        }
    }

    flush_block_pairs();
    if (reg_cnt > 0u) flush_hot(reg_slot, reg_hb, reg_cnt);

    __syncthreads();
    for (uint32_t k = tx; k < kHotSlots; k += 256u) {
        if (s_hslot[k] != 0xFFFFFFFFu && s_hcnt[k] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(&gtable[s_hslot[k]].count),
                      static_cast<U64>(s_hcnt[k]));
        }
    }
}

__launch_bounds__(256)
__global__ void NativeStrDistScatterGslotMapKernel(const uint32_t *__restrict__ cand_gslots,
                                                   uint32_t num_w,
                                                   int16_t *__restrict__ gslot_to_w) {
    const uint32_t tx = threadIdx.x;
    if (tx < num_w) {
        gslot_to_w[cand_gslots[tx]] = static_cast<int16_t>(tx);
    }
}

// Compact Stage 2 (!has_ikey && heavy_ovf == 0):
// Scans ONLY the compacted heavy (gslot, rid) pairs emitted during Stage 1B!
// ZERO 100M precomp_full_h scans and ZERO string decompression/comparison!
__launch_bounds__(256)
__global__ void NativeStrDistCompactInlineKernel(
    const uint64_t *__restrict__ heavy_pairs, uint32_t heavy_cnt, DevFixedCol dev_d,
    const int16_t *__restrict__ gslot_to_w,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t num_w, uint64_t *__restrict__ d_val_sets,
    uint64_t *__restrict__ d_w_dist, uint32_t *__restrict__ d_zero_seen,
    uint32_t *__restrict__ d_w_retry) {
    __shared__ uint32_t sh_off[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_cap[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_dist[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_zero[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_retry[kNativeStrDistMaxBatch];
    __shared__ uint64_t s_seen[16u * 64u];

    const uint32_t tx = threadIdx.x;
    const unsigned lane = SgaLaneId();
    if (tx < num_w) {
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
        sh_retry[tx] = 0u;
    }
    for (uint32_t k = tx; k < 16u * 64u; k += 256u) s_seen[k] = 0ULL;
    __syncthreads();

    uint32_t last_w0 = 0xFFFFFFFFu, last_w1 = 0xFFFFFFFFu;
    uint64_t last_uv0 = 0ULL, last_uv1 = 0ULL;

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t base = blockIdx.x * 256u; base < heavy_cnt; base += stride) {
        const uint32_t i = base + tx;
        uint32_t wu = 0xFFFFFFFFu;
        uint64_t uv = 0ULL;
        if (i < heavy_cnt) {
            const uint64_t pr = heavy_pairs[i];
            const uint32_t gslot = static_cast<uint32_t>(pr >> 32u);
            const int16_t w = gslot_to_w[gslot];
            if (w >= 0) {
                const uint32_t cand_w = static_cast<uint32_t>(w);
                const uint32_t rid = static_cast<uint32_t>(pr & 0xFFFFFFFFULL);
                if (sh_retry[cand_w] == 0u && (!dev_d.valid || dev_d.valid[rid] != 0u)) {
                    wu = cand_w;
                    uv = static_cast<uint64_t>(
                        ReadFixedValDev(dev_d.data, dev_d.width, static_cast<uint64_t>(rid)));
                }
            }
        }

        const uint32_t prev_wu = SgaSubgroupShflUp(wu, 1u);
        const uint64_t prev_uv = SgaSubgroupShflUp(uv, 1u);
        if (wu == 0xFFFFFFFFu) continue;
        if (lane > 0u && wu == prev_wu && uv == prev_uv) continue;

        if ((wu == last_w0 && uv == last_uv0) || (wu == last_w1 && uv == last_uv1)) continue;
        last_w1 = last_w0;
        last_uv1 = last_uv0;
        last_w0 = wu;
        last_uv0 = uv;

        if (uv == 0ULL) {
            if (sh_zero[wu] == 0u) atomicOr(sh_zero + wu, 1u);
            continue;
        }

        const uint32_t h = MixU64To32(uv);
        if (wu < 16u) {
            const uint64_t prev_s = static_cast<uint64_t>(
                atomicExch(reinterpret_cast<U64 *>(&s_seen[(wu << 6u) | (h & 63u)]),
                           static_cast<U64>(uv)));
            if (prev_s == uv) continue;
        }

        const uint32_t cap = sh_cap[wu];
        uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[wu]);
        uint32_t pos = static_cast<uint32_t>(
            (static_cast<uint64_t>(h) * static_cast<uint64_t>(cap)) >> 32u);
        const uint32_t max_probes = (cap < 1024u) ? cap : 1024u;

        bool done = false;
        for (uint32_t p = 0u; p < max_probes; ++p) {
            const uint64_t cur = SgaAtomicLoadRelaxed(set_ptr + pos);
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    atomicAdd(sh_dist + wu, 1u);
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
        if (!done) {
            sh_retry[wu] = 1u;
            atomicOr(d_w_retry + wu, 1u);
        }
    }

    __syncthreads();
    if (tx < num_w) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_w_dist + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

// Pre-decompresses <= 128 Stage 2 batch candidate strings into a tiny flat L1-resident buffer
// so Stage 2 verifies exact equality via 1-sided FsstEqualsFlat (ZERO cand binary search / 2-sided FSST!).
constexpr uint32_t kNativeCandFlatCap = 262144u; // 256 KiB

__launch_bounds__(256)
__global__ void NativeStrDistMaterializeCandsKernel(VNativeColView vn,
                                                    const uint32_t *__restrict__ cand_rids,
                                                    uint32_t num_w,
                                                    uint8_t *__restrict__ flat_bytes,
                                                    uint32_t *__restrict__ flat_off,
                                                    uint32_t *__restrict__ flat_len) {
    __shared__ uint32_t s_len[kNativeStrDistMaxBatch];
    __shared__ uint32_t s_off[kNativeStrDistMaxBatch];
    const uint32_t tx = threadIdx.x;
    VarcharNativeRowSpan sp{};
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    uint32_t dlen = 0u;
    if (tx < num_w) {
        sp = ReadVNativeAbsRowDev(vn, cand_rids[tx], sym, slen);
        dlen = sp.is_null ? 0xFFFFFFFFu : VNativeRowDecodedLenDev(sp, slen);
        s_len[tx] = dlen;
    }
    __syncthreads();
    if (tx == 0u) {
        uint32_t acc = 0u;
        for (uint32_t w = 0u; w < num_w; ++w) {
            if (s_len[w] != 0xFFFFFFFFu && acc + s_len[w] <= kNativeCandFlatCap) {
                s_off[w] = acc;
                acc += s_len[w];
            } else {
                s_off[w] = 0xFFFFFFFFu; // NULL or overflow sentinel: fall back to FlexCompKeysEqDev
            }
        }
    }
    __syncthreads();
    if (tx < num_w) {
        const uint32_t off = s_off[tx];
        flat_off[tx] = off;
        flat_len[tx] = (dlen == 0xFFFFFFFFu) ? 0u : dlen;
        if (off != 0xFFFFFFFFu && dlen > 0u) {
            (void)VNativeRowCopyBytesDev(sp, sym, slen, flat_bytes, off);
        }
    }
}

// Warm Stage 2 (!has_ikey && filter_nonempty && precomp_full_h):
// Flat sequential scan of d_precomp_full_h[0..total_rows) + L1-cached flat candidate verification
// + inline uint64_t distinct sets + 4 KB LDS dedup cache!
__launch_bounds__(256)
__global__ void NativeStrDistFlatInlineKernel(
    VNativeColView vn, uint64_t total_rows, DevFixedCol dev_d,
    const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ d_bloom32,
    const uint64_t *__restrict__ d_cmap_gh, const int16_t *__restrict__ d_cmap_w,
    const uint32_t *__restrict__ d_cand_rids,
    const uint8_t *__restrict__ d_cand_bytes,
    const uint32_t *__restrict__ d_cand_off, const uint32_t *__restrict__ d_cand_len,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t num_w, uint64_t *__restrict__ d_val_sets,
    uint64_t *__restrict__ d_w_dist, uint32_t *__restrict__ d_zero_seen,
    uint32_t *__restrict__ d_w_retry) {
    __shared__ uint64_t s_bloom[32];
    __shared__ uint64_t s_cmap_gh[kNativeStrDistCandMapCap];
    __shared__ int16_t s_cmap_w[kNativeStrDistCandMapCap];
    __shared__ uint32_t sh_rid[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_coff[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_clen[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_off[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_cap[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_dist[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_zero[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_retry[kNativeStrDistMaxBatch];
    __shared__ uint64_t s_seen[8u * 64u]; // 4 KB race-free LDS dedup cache

    const uint32_t tx = threadIdx.x;
    const unsigned lane = SgaLaneId();

    if (tx < 32u) s_bloom[tx] = d_bloom32[tx];
    for (uint32_t k = tx; k < kNativeStrDistCandMapCap; k += 256u) {
        s_cmap_gh[k] = d_cmap_gh[k];
        s_cmap_w[k] = d_cmap_w[k];
    }
    if (tx < num_w) {
        sh_rid[tx] = d_cand_rids[tx];
        sh_coff[tx] = d_cand_off[tx];
        sh_clen[tx] = d_cand_len[tx];
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
        sh_retry[tx] = 0u;
    }
    s_seen[tx] = 0ULL;
    s_seen[tx + 256u] = 0ULL;
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;

    const DevFixedCol dummy_c{};
    uint32_t c_seg = 0xFFFFFFFFu;
    uint64_t c_rs = 0ULL, c_re = 0ULL;
    uint32_t last_w0 = 0xFFFFFFFFu, last_w1 = 0xFFFFFFFFu;
    uint64_t last_uv0 = 0ULL, last_uv1 = 0ULL;

    for (uint64_t tile = blk_start; tile < blk_end; tile += 256ULL) {
        const uint64_t i = tile + tx;
        uint32_t wu = 0xFFFFFFFFu;
        uint64_t uv = 0ULL;

        if (i < blk_end) {
            const uint64_t ph = precomp_full_h[i];
            if (ph != 0ULL) {
                const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, ph, 0u);
                const uint64_t m1 = 1ULL << (gh & 63u);
                const uint64_t m2 = 1ULL << ((gh >> 12u) & 63u);
                if ((s_bloom[(gh >> 6u) & 31u] & m1) != 0ULL &&
                    (s_bloom[(gh >> 18u) & 31u] & m2) != 0ULL) {
                    uint32_t pos =
                        static_cast<uint32_t>(gh ^ (gh >> 32u)) & kNativeStrDistCandMapMask;
                    const uint64_t *sym = nullptr;
                    const uint8_t *slen = nullptr;
                    VarcharNativeRowSpan sp{};
                    bool loaded_sp = false;
                    int32_t w = -1;

                    for (uint32_t p = 0u; p < kNativeStrDistCandMapCap; ++p) {
                        const int16_t cw = s_cmap_w[pos];
                        if (cw < 0) break;
                        if (s_cmap_gh[pos] == gh) {
                            const uint32_t ucw = static_cast<uint32_t>(cw);
                            if (!loaded_sp) {
                                uint32_t r_in_seg = 0u;
                                if (c_seg == 0xFFFFFFFFu || i < c_rs || i >= c_re) {
                                    c_seg = FindVNativeSegDev(vn, i, r_in_seg);
                                    if (c_seg == 0xFFFFFFFFu) break;
                                    c_rs = vn.d_segs[c_seg].row_start;
                                    c_re = c_rs + static_cast<uint64_t>(vn.d_segs[c_seg].row_count);
                                } else {
                                    r_in_seg = static_cast<uint32_t>(i - c_rs);
                                }
                                sp = ReadVNativeSegRowDev(vn, c_seg, r_in_seg, sym, slen);
                                loaded_sp = true;
                            }
                            const uint32_t coff = sh_coff[ucw];
                            bool eq = false;
                            if (coff != 0xFFFFFFFFu) {
                                const uint32_t clen = sh_clen[ucw];
                                const uint8_t *cptr = d_cand_bytes + coff;
                                if (sp.is_fsst) {
                                    eq = FsstEqualsFlat(sp.ptr, 0u, sp.len, sym, slen, cptr, clen);
                                } else {
                                    eq = (!sp.is_null && sp.len == clen &&
                                          (clen == 0u || BytesEqUnaligned(sp.ptr, cptr, clen)));
                                }
                            } else {
                                eq = FlexCompKeysEqDev(vn, 0u, dummy_c, dummy_c, sh_rid[ucw], 0LL,
                                                       0LL, 0u, sp, sym, slen);
                            }
                            if (eq) {
                                w = static_cast<int32_t>(ucw);
                                break;
                            }
                        }
                        pos = (pos + 1u) & kNativeStrDistCandMapMask;
                    }

                    if (w >= 0) {
                        const uint32_t cand_w = static_cast<uint32_t>(w);
                        const uint32_t rid = static_cast<uint32_t>(i);
                        if (sh_retry[cand_w] == 0u && (!dev_d.valid || dev_d.valid[rid] != 0u)) {
                            wu = cand_w;
                            uv = static_cast<uint64_t>(
                                ReadFixedValDev(dev_d.data, dev_d.width, i));
                        }
                    }
                }
            }
        }

        // Uniform subgroup adjacent-lane dedup
        const uint32_t prev_wu = SgaSubgroupShflUp(wu, 1u);
        const uint64_t prev_uv = SgaSubgroupShflUp(uv, 1u);
        if (wu == 0xFFFFFFFFu) continue;
        if (lane > 0u && wu == prev_wu && uv == prev_uv) continue;

        if ((wu == last_w0 && uv == last_uv0) || (wu == last_w1 && uv == last_uv1)) continue;
        last_w1 = last_w0;
        last_uv1 = last_uv0;
        last_w0 = wu;
        last_uv0 = uv;

        if (uv == 0ULL) {
            if (sh_zero[wu] == 0u) atomicOr(sh_zero + wu, 1u);
            continue;
        }

        const uint32_t h = MixU64To32(uv);
        if (wu < 8u) {
            const uint64_t prev_s = static_cast<uint64_t>(
                atomicExch(reinterpret_cast<U64 *>(&s_seen[(wu << 6u) | (h & 63u)]),
                           static_cast<U64>(uv)));
            if (prev_s == uv) continue;
        }

        const uint32_t cap = sh_cap[wu];
        uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[wu]);
        uint32_t pos = static_cast<uint32_t>(
            (static_cast<uint64_t>(h) * static_cast<uint64_t>(cap)) >> 32u);
        const uint32_t max_probes = (cap < 1024u) ? cap : 1024u;

        bool done = false;
        for (uint32_t p = 0u; p < max_probes; ++p) {
            const uint64_t cur = SgaAtomicLoadRelaxed(set_ptr + pos);
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    atomicAdd(sh_dist + wu, 1u);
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
        if (!done) {
            sh_retry[wu] = 1u;
            atomicOr(d_w_retry + wu, 1u);
        }
    }

    __syncthreads();
    if (tx < num_w) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_w_dist + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

// Stage 1A (single VARCHAR, !has_ikey): Weighted LocalDict entry sketch build (ZERO row scan!).
__launch_bounds__(256)
__global__ void NativeStrDistDictEntrySketchKernel(VNativeColView vn,
                                                   const uint32_t *__restrict__ d_local_weights,
                                                   const uint64_t *__restrict__ dict_full_h,
                                                   const NativeDictEntryTile *__restrict__ tiles,
                                                   uint32_t num_tiles,
                                                   uint32_t *__restrict__ sketch) {
    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    for (uint32_t t = t_start; t < t_end; ++t) {
        const NativeDictEntryTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const uint32_t *idx_buf = vn.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = vn.d_bytes + seg.bytes_off;
        const uint32_t *weights = d_local_weights + seg.weights_off;
        const uint64_t *seg_dict_h = dict_full_h ? (dict_full_h + seg.weights_off) : nullptr;
        const uint32_t e_end = tile.start + tile.count;
        for (uint32_t e = tile.start + threadIdx.x; e < e_end; e += 256u) {
            const uint32_t wt = weights[e];
            if (wt == 0u) continue;
            uint64_t sh = 0ULL;
            if (seg_dict_h) {
                if (e == seg.empty_code) continue;
                sh = seg_dict_h[e];
                if (sh == 0ULL) continue;
            } else {
                const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                    e, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
                if (sp.is_null || sp.len == 0u) continue;
                sh = HashBytes64(sp.ptr, 0u, sp.len);
            }
            const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, sh, 0u);
            atomicAdd(sketch + NativeFlexSketchBktDev(gh), wt);
        }
    }
}

// Stage 1B helper (!has_ikey): Pre-mark which LocalDict unique entries pass sketch[bkt] >= thresh.
__launch_bounds__(256)
__global__ void NativeStrDistMarkDictPassKernel(VNativeColView vn,
                                                const uint32_t *__restrict__ d_local_weights,
                                                const uint64_t *__restrict__ dict_full_h,
                                                const NativeDictEntryTile *__restrict__ tiles,
                                                uint32_t num_tiles,
                                                const uint32_t *__restrict__ sketch,
                                                uint32_t thresh,
                                                uint8_t *__restrict__ d_entry_pass) {
    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    for (uint32_t t = t_start; t < t_end; ++t) {
        const NativeDictEntryTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const uint32_t *idx_buf = vn.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = vn.d_bytes + seg.bytes_off;
        const uint32_t *weights = d_local_weights + seg.weights_off;
        const uint64_t *seg_dict_h = dict_full_h ? (dict_full_h + seg.weights_off) : nullptr;
        uint8_t *epass = d_entry_pass + seg.weights_off;
        const uint32_t e_end = tile.start + tile.count;
        for (uint32_t e = tile.start + threadIdx.x; e < e_end; e += 256u) {
            if (weights[e] == 0u) continue;
            uint64_t sh = 0ULL;
            if (seg_dict_h) {
                if (e == seg.empty_code) continue;
                sh = seg_dict_h[e];
                if (sh == 0ULL) continue;
            } else {
                const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                    e, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
                if (sp.is_null || sp.len == 0u) continue;
                sh = HashBytes64(sp.ptr, 0u, sp.len);
            }
            const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, sh, 0u);
            if (sketch[NativeFlexSketchBktDev(gh)] >= thresh) {
                epass[e] = 1u;
            }
        }
    }
}

// Stage 1B: Exact COUNT(*) for groups passing sketch[bkt] >= thresh (ZERO distinct_col reads!).
// For !has_ikey LocalDict rows, d_entry_pass skips 99.9% of rows without touching string bytes.
__launch_bounds__(256)
__global__ void NativeStrDistCountHeavyKernel(
    VNativeColView vn, const FlexTile *__restrict__ tiles, uint32_t num_tiles,
    uint64_t null_rows, int32_t filter_nonempty, int32_t has_ikey, DevFixedCol dev_i,
    const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ dict_full_h,
    const uint8_t *__restrict__ d_entry_pass,
    const uint32_t *__restrict__ sketch, uint32_t thresh,
    FlexGroupSlot *__restrict__ gtable, uint32_t gmask, uint32_t *__restrict__ retry) {
    constexpr uint32_t kHotSlots = 256u;
    __shared__ uint32_t s_hslot[kHotSlots];
    __shared__ uint32_t s_hcnt[kHotSlots];
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    s_hslot[tx] = 0xFFFFFFFFu;
    s_hcnt[tx] = 0u;
    __syncthreads();

    auto flush_hot = [&](uint32_t slot, uint32_t acc) {
        const uint32_t hb = (slot ^ (slot >> 8u) ^ (slot >> 16u)) & (kHotSlots - 1u);
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_hslot[hb]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t prev = atomicCAS(&s_hslot[hb], 0xFFFFFFFFu, slot);
            cur = (prev == 0xFFFFFFFFu) ? slot : prev;
        }
        if (cur == slot) {
            atomicAdd(&s_hcnt[hb], acc);
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&gtable[slot].count), static_cast<U64>(acc));
        }
    };

    const DevFixedCol dummy_c1{};
    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    uint32_t reg_slot = 0xFFFFFFFFu;
    uint32_t reg_cnt = 0u;
    uint32_t reg_seg = 0xFFFFFFFFu;
    uint32_t reg_ld_code = 0xFFFFFFFFu;
    int64_t reg_ik = 0LL;
    uint8_t reg_iv = 0u;

    for (uint32_t t = t_start; t < t_end; ++t) {
        const FlexTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const bool is_ld_fast = (!has_ikey && d_entry_pass &&
                                 seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT);
        const bool load_fsst = (!precomp_full_h && seg.encoding == TQEX_VNATIVE_SEG_FSST &&
                                seg.has_symtable);
        if (load_fsst && seg.fsst_seg_id != cached_fsst_id) {
            __syncthreads();
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = vn.d_fsst_syms[fbase + tx];
            s_slen[tx] = vn.d_fsst_slens[fbase + tx];
            cached_fsst_id = seg.fsst_seg_id;
            __syncthreads();
        }

        const uint64_t seg_rs = seg.row_start;
        const uint8_t *seg_packed = is_ld_fast ? (vn.d_packed + seg.packed_off) : nullptr;
        const uint8_t *seg_epass = is_ld_fast ? (d_entry_pass + seg.weights_off) : nullptr;
        const uint64_t *seg_dict_h =
            (is_ld_fast && dict_full_h) ? (dict_full_h + seg.weights_off) : nullptr;
        const uint32_t *seg_idx_buf = is_ld_fast ? (vn.d_idx + seg.idx_off) : nullptr;
        const uint64_t *vwords = (is_ld_fast && seg.valid_kind == TQEX_VALID_BITMASK &&
                                  vn.d_valid_bits)
                                     ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;

        for (uint32_t loc = tx; loc < tile.count; loc += 256u) {
            const uint32_t r_in_seg = tile.row_off + loc;
            const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);

            if (is_ld_fast) {
                const bool valid = ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg);
                const uint32_t code =
                    valid ? UnpackBitpackedU32(seg_packed, r_in_seg, seg.bit_width) : 0u;
                if (!valid || code == 0u || code >= seg.num_entries || code == seg.empty_code) {
                    if (filter_nonempty) continue;
                    // Unfiltered empty/null always allowed to enter exact table
                } else if (seg_epass[code] == 0u) {
                    if (filter_nonempty) continue;
                    const bool is_empty_e =
                        seg_dict_h ? (seg_dict_h[code] == 0ULL)
                                   : (seg_idx_buf[code] == seg_idx_buf[code - 1u]);
                    if (!is_empty_e) continue;
                }
            }

            uint8_t snull = 0u;
            bool known_empty = false;
            uint32_t ld_code = 0xFFFFFFFFu;
            bool skip = false;
            const uint64_t sh = NativeReadRowHashSegQuickDev(
                vn, seg, tile.seg_idx, r_in_seg, rid, precomp_full_h, dict_full_h, null_rows,
                load_fsst ? s_sym : nullptr, load_fsst ? s_slen : nullptr, filter_nonempty, snull,
                known_empty, ld_code, skip);
            if (skip) continue;

            int64_t ik = 0LL;
            uint8_t iv = 0u;
            if (has_ikey) ik = ReadIntKeyDev(dev_i, rid, iv);

            if (reg_slot != 0xFFFFFFFFu && ld_code != 0xFFFFFFFFu && tile.seg_idx == reg_seg &&
                ld_code == reg_ld_code && (!has_ikey || (iv == reg_iv && (!iv || ik == reg_ik)))) {
                ++reg_cnt;
                continue;
            }

            const uint64_t gh = MixCompFlexHash(has_ikey ? 1u : 0u, ik, 0LL, iv, sh, snull);
            if (!is_ld_fast &&
                (has_ikey || filter_nonempty || (snull == 0u && !known_empty))) {
                if (sketch[NativeFlexSketchBktDev(gh)] < thresh) continue;
            }

            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp =
                (ld_code != 0xFFFFFFFFu && seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT)
                    ? VarcharNativeReadLocalDictEntry(ld_code, seg.num_entries, seg.empty_code,
                                                      seg.bytes_len, vn.d_idx + seg.idx_off,
                                                      vn.d_bytes + seg.bytes_off)
                    : ReadVNativeSegRowDev(vn, tile.seg_idx, r_in_seg, sym, slen);
            const uint32_t gh32 = static_cast<uint32_t>(gh ^ (gh >> 32u));
            const uint64_t gpk =
                (static_cast<uint64_t>(gh32) << 32u) | static_cast<uint64_t>(rid + 1u);
            const uint32_t base =
                static_cast<uint32_t>(MixU64To32(gh ^ 0x9E3779B97F4A7C15ULL)) & gmask;
            uint32_t found = 0xFFFFFFFFu;
            for (uint32_t p = 0u; p < kGroupedAggMaxProbe; ++p) {
                const uint32_t s = (base + p) & gmask;
                uint64_t cur = SgaAtomicLoadRelaxed(&gtable[s].packed);
                if (cur == 0ULL) {
                    const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&gtable[s].packed),
                                                    static_cast<U64>(0ULL), static_cast<U64>(gpk));
                    if (prev == 0ULL) {
                        found = s;
                        break;
                    }
                    cur = prev;
                }
                if (static_cast<uint32_t>(cur >> 32u) == gh32) {
                    const uint32_t orid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL) - 1u;
                    if (FlexCompKeysEqDev(vn, has_ikey ? 1u : 0u, dev_i, dummy_c1, orid, ik, 0LL, iv,
                                          sp, sym, slen)) {
                        found = s;
                        break;
                    }
                }
            }
            if (found == 0xFFFFFFFFu) {
                atomicExch(retry, 1u);
                continue;
            }
            if (found == reg_slot) {
                ++reg_cnt;
            } else {
                if (reg_cnt > 0u) flush_hot(reg_slot, reg_cnt);
                reg_slot = found;
                reg_cnt = 1u;
            }
            reg_seg = tile.seg_idx;
            reg_ld_code = ld_code;
            reg_ik = ik;
            reg_iv = iv;
        }
    }

    if (reg_cnt > 0u) flush_hot(reg_slot, reg_cnt);
    __syncthreads();
    if (s_hslot[tx] != 0xFFFFFFFFu && s_hcnt[tx] != 0u) {
        atomicAdd(reinterpret_cast<U64 *>(&gtable[s_hslot[tx]].count),
                  static_cast<U64>(s_hcnt[tx]));
    }
}

__launch_bounds__(256)
__global__ void NativeStrDistCollectRowCandsKernel(
    VNativeColView vn, const FlexGroupSlot *__restrict__ gtable, uint32_t gcap,
    uint64_t min_rows, int32_t has_ikey, DevFixedCol dev_i,
    NativeStrDistRowCand *__restrict__ out, uint32_t *__restrict__ out_cnt,
    uint32_t *__restrict__ out_uncol_max) {
    __shared__ uint32_t s_max[256];
    const uint32_t tx = threadIdx.x;
    uint32_t local_uncol = 0u;

    for (uint32_t i = blockIdx.x * 256u + tx; i < gcap; i += gridDim.x * 256u) {
        const uint64_t pk = gtable[i].packed;
        if (pk == 0ULL) continue;
        const uint64_t cnt64 = gtable[i].count;
        const uint32_t cnt = (cnt64 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(cnt64);
        if (cnt64 < min_rows) {
            if (cnt > local_uncol) local_uncol = cnt;
            continue;
        }
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kNativeStrDistMaxRowCands) {
            const uint32_t rid = static_cast<uint32_t>(pk & 0xFFFFFFFFULL) - 1u;
            int64_t ik = 0LL;
            uint8_t iv = 0u;
            if (has_ikey) ik = ReadIntKeyDev(dev_i, rid, iv);
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVNativeAbsRowDev(vn, rid, sym, slen);
            const uint64_t sh = VNativeRowHash64Dev(sp, sym, slen);
            const uint64_t gh = MixCompFlexHash(has_ikey ? 1u : 0u, ik, 0LL, iv, sh, sp.is_null);
            out[pos] = {rid, cnt, ik, gh, i, iv, sp.is_null,
                        static_cast<uint8_t>((!sp.is_null && sp.len == 0u) ? 1u : 0u), 0u};
        } else if (cnt > local_uncol) {
            local_uncol = cnt;
        }
    }

    s_max[tx] = local_uncol;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off && s_max[tx + off] > s_max[tx]) s_max[tx] = s_max[tx + off];
        __syncthreads();
    }
    if (tx == 0u && s_max[0] > 0u) atomicMax(out_uncol_max, s_max[0]);
}

// Stage 2 helper (!has_ikey): Pre-map every LocalDict unique entry to batch slot w in [0..num_w-1] or -1.
__launch_bounds__(256)
__global__ void NativeStrDistMapDictBatchKernel(
    VNativeColView vn, const uint32_t *__restrict__ d_local_weights,
    const uint64_t *__restrict__ dict_full_h,
    const NativeDictEntryTile *__restrict__ tiles, uint32_t num_tiles,
    int32_t empty_w, uint32_t num_w,
    const uint64_t *__restrict__ d_bloom32,
    const uint64_t *__restrict__ d_cmap_gh, const int16_t *__restrict__ d_cmap_w,
    const uint32_t *__restrict__ d_cand_rids,
    const uint8_t *__restrict__ d_cand_bytes,
    const uint32_t *__restrict__ d_cand_off, const uint32_t *__restrict__ d_cand_len,
    int16_t *__restrict__ d_entry_to_w) {
    __shared__ uint64_t s_bloom[32];
    __shared__ uint64_t s_cmap_gh[kNativeStrDistCandMapCap];
    __shared__ int16_t s_cmap_w[kNativeStrDistCandMapCap];
    __shared__ uint32_t sh_coff[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_clen[kNativeStrDistMaxBatch];
    const uint32_t tx = threadIdx.x;
    if (tx < 32u) s_bloom[tx] = d_bloom32[tx];
    for (uint32_t k = tx; k < kNativeStrDistCandMapCap; k += 256u) {
        s_cmap_gh[k] = d_cmap_gh[k];
        s_cmap_w[k] = d_cmap_w[k];
    }
    if (tx < num_w) {
        sh_coff[tx] = d_cand_off ? d_cand_off[tx] : 0xFFFFFFFFu;
        sh_clen[tx] = d_cand_len ? d_cand_len[tx] : 0u;
    }
    __syncthreads();

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    for (uint32_t t = t_start; t < t_end; ++t) {
        const NativeDictEntryTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const uint32_t *idx_buf = vn.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = vn.d_bytes + seg.bytes_off;
        const uint32_t *weights = d_local_weights + seg.weights_off;
        const uint64_t *seg_dict_h = dict_full_h ? (dict_full_h + seg.weights_off) : nullptr;
        int16_t *etw = d_entry_to_w + seg.weights_off;
        const uint32_t e_end = tile.start + tile.count;
        for (uint32_t e = tile.start + tx; e < e_end; e += 256u) {
            int16_t found_w = -1;
            if (weights[e] > 0u) {
                uint64_t sh = 0ULL;
                VarcharNativeRowSpan sp{};
                bool sp_loaded = false;
                bool is_empty = false;
                if (seg_dict_h) {
                    if (e == seg.empty_code) {
                        is_empty = true;
                    } else {
                        sh = seg_dict_h[e];
                        if (sh == 0ULL) is_empty = true;
                    }
                } else {
                    sp = VarcharNativeReadLocalDictEntry(
                        e, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
                    sp_loaded = true;
                    if (!sp.is_null) {
                        if (sp.len == 0u) {
                            is_empty = true;
                        } else {
                            sh = HashBytes64(sp.ptr, 0u, sp.len);
                        }
                    }
                }
                if (is_empty) {
                    found_w = static_cast<int16_t>(empty_w);
                } else if (sh != 0ULL) {
                    const uint64_t gh = MixCompFlexHash(0u, 0LL, 0LL, 0u, sh, 0u);
                    const uint64_t m1 = 1ULL << (gh & 63u);
                    const uint64_t m2 = 1ULL << ((gh >> 12u) & 63u);
                    if ((s_bloom[(gh >> 6u) & 31u] & m1) != 0ULL &&
                        (s_bloom[(gh >> 18u) & 31u] & m2) != 0ULL) {
                        uint32_t pos =
                            static_cast<uint32_t>(gh ^ (gh >> 32u)) & kNativeStrDistCandMapMask;
                        for (uint32_t p = 0u; p < kNativeStrDistCandMapCap; ++p) {
                            const int16_t cw = s_cmap_w[pos];
                            if (cw < 0) break;
                            if (s_cmap_gh[pos] == gh) {
                                if (!sp_loaded) {
                                    sp = VarcharNativeReadLocalDictEntry(
                                        e, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf,
                                        seg_bytes);
                                    sp_loaded = true;
                                }
                                const uint32_t ucw = static_cast<uint32_t>(cw);
                                const uint32_t coff = sh_coff[ucw];
                                bool eq = false;
                                if (coff != 0xFFFFFFFFu && d_cand_bytes) {
                                    const uint32_t clen = sh_clen[ucw];
                                    eq = (!sp.is_null && sp.len == clen &&
                                          (clen == 0u ||
                                           BytesEqUnaligned(sp.ptr, d_cand_bytes + coff, clen)));
                                } else {
                                    const uint64_t *csym = nullptr;
                                    const uint8_t *cslen = nullptr;
                                    const VarcharNativeRowSpan csp = ReadVNativeAbsRowDev(
                                        vn, d_cand_rids[ucw], csym, cslen);
                                    eq = VNativeSpansEqualDev(csp, csym, cslen, sp, nullptr,
                                                              nullptr);
                                }
                                if (eq) {
                                    found_w = cw;
                                    break;
                                }
                            }
                            pos = (pos + 1u) & kNativeStrDistCandMapMask;
                        }
                    }
                }
            }
            etw[e] = found_w;
        }
    }
}

// Stage 2: Exact Batched Inline-Value uint64_t Distinct for COL_VARCHAR_NATIVE_COMP.
// Features: LocalDict O(1) entry_to_w lookup, 2048-bit SMEM Bloom + 512-slot exact SMEM map,
// uniform subgroup adjacent-lane dedup, 2-slot register dedup, 8 KB LDS dedup cache (top 16 groups),
// per-group sh_retry early exit, and sh_dist[128] LDS flush.
template <bool HasIKey>
__launch_bounds__(256)
__global__ void NativeStrDistInlineKernel(
    VNativeColView vn, const FlexTile *__restrict__ tiles, uint32_t num_tiles,
    uint64_t null_rows, int32_t filter_nonempty, DevFixedCol dev_i, DevFixedCol dev_d,
    const uint64_t *__restrict__ precomp_full_h,
    const uint64_t *__restrict__ dict_full_h,
    const int16_t *__restrict__ d_entry_to_w, int32_t empty_w, int32_t null_w,
    const uint64_t *__restrict__ d_bloom32,
    const uint64_t *__restrict__ d_cmap_gh, const int16_t *__restrict__ d_cmap_w,
    const uint32_t *__restrict__ d_cand_rids, const int64_t *__restrict__ d_cand_ikeys,
    const uint8_t *__restrict__ d_cand_iv,
    const uint8_t *__restrict__ d_cand_bytes,
    const uint32_t *__restrict__ d_cand_off, const uint32_t *__restrict__ d_cand_len,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t num_w, uint64_t *__restrict__ d_val_sets,
    uint64_t *__restrict__ d_w_dist, uint32_t *__restrict__ d_zero_seen,
    uint32_t *__restrict__ d_w_retry) {
    __shared__ uint64_t s_bloom[32];
    __shared__ uint64_t s_cmap_gh[kNativeStrDistCandMapCap];
    __shared__ int16_t s_cmap_w[kNativeStrDistCandMapCap];
    __shared__ uint32_t sh_rid[kNativeStrDistMaxBatch];
    __shared__ int64_t sh_ikey[HasIKey ? kNativeStrDistMaxBatch : 1u];
    __shared__ uint8_t sh_iv[HasIKey ? kNativeStrDistMaxBatch : 1u];
    __shared__ uint32_t sh_coff[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_clen[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_off[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_cap[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_dist[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_zero[kNativeStrDistMaxBatch];
    __shared__ uint32_t sh_retry[kNativeStrDistMaxBatch];
    __shared__ uint64_t s_seen[16u * 64u]; // 8 KB race-free LDS dedup cache for top 16 groups
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    const unsigned lane = SgaLaneId();

    if (tx < 32u) s_bloom[tx] = d_bloom32[tx];
    for (uint32_t k = tx; k < kNativeStrDistCandMapCap; k += 256u) {
        s_cmap_gh[k] = d_cmap_gh[k];
        s_cmap_w[k] = d_cmap_w[k];
    }
    if (tx < num_w) {
        sh_rid[tx] = d_cand_rids[tx];
        if constexpr (HasIKey) {
            sh_ikey[tx] = d_cand_ikeys[tx];
            sh_iv[tx] = d_cand_iv[tx];
        }
        sh_coff[tx] = d_cand_off ? d_cand_off[tx] : 0xFFFFFFFFu;
        sh_clen[tx] = d_cand_len ? d_cand_len[tx] : 0u;
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
        sh_retry[tx] = 0u;
    }
    for (uint32_t k = tx; k < 16u * 64u; k += 256u) s_seen[k] = 0ULL;
    __syncthreads();

    const DevFixedCol dummy_c1{};
    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    uint32_t last_w0 = 0xFFFFFFFFu, last_w1 = 0xFFFFFFFFu;
    uint64_t last_uv0 = 0ULL, last_uv1 = 0ULL;

    for (uint32_t t = t_start; t < t_end; ++t) {
        const FlexTile tile = tiles[t];
        const VarcharNativeSegDesc seg = vn.d_segs[tile.seg_idx];
        const bool is_ld_fast = (!HasIKey && d_entry_to_w &&
                                 seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT);
        const bool load_fsst = (!precomp_full_h && seg.encoding == TQEX_VNATIVE_SEG_FSST &&
                                seg.has_symtable);
        if (load_fsst && seg.fsst_seg_id != cached_fsst_id) {
            __syncthreads();
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = vn.d_fsst_syms[fbase + tx];
            s_slen[tx] = vn.d_fsst_slens[fbase + tx];
            cached_fsst_id = seg.fsst_seg_id;
            __syncthreads();
        }

        const uint64_t seg_rs = seg.row_start;
        const uint8_t *seg_packed = is_ld_fast ? (vn.d_packed + seg.packed_off) : nullptr;
        const int16_t *seg_etw = is_ld_fast ? (d_entry_to_w + seg.weights_off) : nullptr;
        const uint64_t *vwords = (is_ld_fast && seg.valid_kind == TQEX_VALID_BITMASK &&
                                  vn.d_valid_bits)
                                     ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;

        for (uint32_t base_loc = 0u; base_loc < tile.count; base_loc += 256u) {
            const uint32_t loc = base_loc + tx;
            uint32_t wu = 0xFFFFFFFFu;
            uint64_t uv = 0ULL;

            if (loc < tile.count) {
                const uint32_t r_in_seg = tile.row_off + loc;
                const uint32_t rid = static_cast<uint32_t>(seg_rs + r_in_seg);
                int32_t w = -1;

                if (is_ld_fast) {
                    const bool valid = ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg);
                    const uint32_t code =
                        valid ? UnpackBitpackedU32(seg_packed, r_in_seg, seg.bit_width) : 0u;
                    if (!valid || code == 0u || code >= seg.num_entries) {
                        w = filter_nonempty ? -1 : null_w;
                    } else if (code == seg.empty_code) {
                        w = filter_nonempty ? -1 : empty_w;
                    } else {
                        w = static_cast<int32_t>(seg_etw[code]);
                    }
                } else {
                    uint8_t snull = 0u;
                    bool known_empty = false;
                    uint32_t ld_code = 0xFFFFFFFFu;
                    bool skip = false;
                    const uint64_t sh = NativeReadRowHashSegQuickDev(
                        vn, seg, tile.seg_idx, r_in_seg, rid, precomp_full_h, dict_full_h,
                        null_rows, load_fsst ? s_sym : nullptr, load_fsst ? s_slen : nullptr,
                        filter_nonempty, snull, known_empty, ld_code, skip);
                    if (!skip) {
                        int64_t ik = 0LL;
                        uint8_t iv = 0u;
                        if constexpr (HasIKey) {
                            ik = ReadIntKeyDev(dev_i, rid, iv);
                        }
                        const uint64_t gh =
                            MixCompFlexHash(HasIKey ? 1u : 0u, ik, 0LL, iv, sh, snull);
                        const uint64_t m1 = 1ULL << (gh & 63u);
                        const uint64_t m2 = 1ULL << ((gh >> 12u) & 63u);
                        if ((s_bloom[(gh >> 6u) & 31u] & m1) != 0ULL &&
                            (s_bloom[(gh >> 18u) & 31u] & m2) != 0ULL) {
                            uint32_t pos = static_cast<uint32_t>(gh ^ (gh >> 32u)) &
                                           kNativeStrDistCandMapMask;
                            const uint64_t *sym = nullptr;
                            const uint8_t *slen = nullptr;
                            VarcharNativeRowSpan sp{};
                            bool loaded_sp = false;
                            auto ensure_sp = [&]() {
                                if (!loaded_sp) {
                                    if (ld_code != 0xFFFFFFFFu &&
                                        seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                                        sp = VarcharNativeReadLocalDictEntry(
                                            ld_code, seg.num_entries, seg.empty_code,
                                            seg.bytes_len, vn.d_idx + seg.idx_off,
                                            vn.d_bytes + seg.bytes_off);
                                    } else {
                                        sp = ReadVNativeSegRowDev(vn, tile.seg_idx, r_in_seg, sym,
                                                                  slen);
                                    }
                                    loaded_sp = true;
                                }
                            };
                            for (uint32_t p = 0u; p < kNativeStrDistCandMapCap; ++p) {
                                const int16_t cw = s_cmap_w[pos];
                                if (cw < 0) break;
                                if (s_cmap_gh[pos] == gh) {
                                    const uint32_t ucw = static_cast<uint32_t>(cw);
                                    bool int_ok = true;
                                    if constexpr (HasIKey) {
                                        if (sh_iv[ucw] != iv || (iv && sh_ikey[ucw] != ik)) {
                                            int_ok = false;
                                        }
                                    }
                                    if (int_ok) {
                                        const uint32_t coff = sh_coff[ucw];
                                        bool eq = false;
                                        if (coff != 0xFFFFFFFFu && d_cand_bytes) {
                                            const uint32_t clen = sh_clen[ucw];
                                            if (snull == 0u) {
                                                if (known_empty) {
                                                    eq = (clen == 0u);
                                                } else {
                                                    ensure_sp();
                                                    const uint8_t *cptr = d_cand_bytes + coff;
                                                    eq = sp.is_fsst
                                                             ? FsstEqualsFlat(sp.ptr, 0u, sp.len,
                                                                              sym, slen, cptr, clen)
                                                             : (!sp.is_null && sp.len == clen &&
                                                                (clen == 0u ||
                                                                 BytesEqUnaligned(sp.ptr, cptr,
                                                                                  clen)));
                                                }
                                            }
                                        } else {
                                            ensure_sp();
                                            eq = FlexCompKeysEqDev(vn, HasIKey ? 1u : 0u, dev_i,
                                                                   dummy_c1, sh_rid[ucw], ik, 0LL,
                                                                   iv, sp, sym, slen);
                                        }
                                        if (eq) {
                                            w = static_cast<int32_t>(ucw);
                                            break;
                                        }
                                    }
                                }
                                pos = (pos + 1u) & kNativeStrDistCandMapMask;
                            }
                        }
                    }
                }

                if (w >= 0) {
                    const uint32_t cand_w = static_cast<uint32_t>(w);
                    if (sh_retry[cand_w] == 0u && (!dev_d.valid || dev_d.valid[rid] != 0u)) {
                        wu = cand_w;
                        uv = static_cast<uint64_t>(
                            ReadFixedValDev(dev_d.data, dev_d.width, static_cast<uint64_t>(rid)));
                    }
                }
            }

            // Uniform subgroup adjacent-lane dedup (all 256 threads execute together)
            const uint32_t prev_wu = SgaSubgroupShflUp(wu, 1u);
            const uint64_t prev_uv = SgaSubgroupShflUp(uv, 1u);
            if (wu == 0xFFFFFFFFu) continue;
            if (lane > 0u && wu == prev_wu && uv == prev_uv) continue;

            // 2-slot register dedup
            if ((wu == last_w0 && uv == last_uv0) || (wu == last_w1 && uv == last_uv1)) continue;
            last_w1 = last_w0;
            last_uv1 = last_uv0;
            last_w0 = wu;
            last_uv0 = uv;

            if (uv == 0ULL) {
                if (sh_zero[wu] == 0u) atomicOr(sh_zero + wu, 1u);
                continue;
            }

            const uint32_t h = MixU64To32(uv);
            if (wu < 16u) {
                const uint64_t prev_s = static_cast<uint64_t>(
                    atomicExch(reinterpret_cast<U64 *>(&s_seen[(wu << 6u) | (h & 63u)]),
                               static_cast<U64>(uv)));
                if (prev_s == uv) continue;
            }

            const uint32_t cap = sh_cap[wu];
            uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[wu]);
            uint32_t pos = static_cast<uint32_t>(
                (static_cast<uint64_t>(h) * static_cast<uint64_t>(cap)) >> 32u);
            const uint32_t max_probes = (cap < 1024u) ? cap : 1024u;

            bool done = false;
            for (uint32_t p = 0u; p < max_probes; ++p) {
                const uint64_t cur = SgaAtomicLoadRelaxed(set_ptr + pos);
                if (cur == uv) {
                    done = true;
                    break;
                }
                if (cur == 0ULL) {
                    const uint64_t prev = static_cast<uint64_t>(
                        atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos),
                                  static_cast<U64>(0ULL), static_cast<U64>(uv)));
                    if (prev == 0ULL) {
                        atomicAdd(sh_dist + wu, 1u);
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
            if (!done) {
                sh_retry[wu] = 1u;
                atomicOr(d_w_retry + wu, 1u);
            }
        }
    }

    __syncthreads();
    if (tx < num_w) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_w_dist + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

// Direct fallback kernel for small datasets or all-singleton COUNT(DISTINCT)
__launch_bounds__(256)
__global__ void NativeStrDistInsertKernel(VNativeColView vn, const FlexTile *__restrict__ tiles,
                                          uint32_t num_tiles, int filter_nonempty, int has_ikey,
                                          DevFixedCol dev_i, DevFixedCol dev_d,
                                          FlexGroupSlot *__restrict__ gtable, uint32_t gmask,
                                          uint64_t *__restrict__ dtable, uint32_t dmask,
                                          uint32_t *__restrict__ retry) {
    const DevFixedCol dummy_c1{};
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
                uint64_t cur = SgaAtomicLoadRelaxed(&gtable[s].packed);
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
                uint64_t cur = SgaAtomicLoadRelaxed(dtable + s);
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

__launch_bounds__(256)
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

static int EmitNativeStrDistTopN(const FlexStrColDev &fcol, bool has_ikey, unsigned window,
                                 std::vector<FlexStrDistCand> &cands, hipStream_t stream,
                                 ResStrDistEmitFn emit, void *user_ctx,
                                 uint8_t *scratch_dev = nullptr, size_t scratch_cap = 0u,
                                 uint8_t *h_meta = nullptr, size_t h_meta_cap = 0u) {
    if (cands.empty()) return 0;
    std::sort(cands.begin(), cands.end(), [](const FlexStrDistCand &a, const FlexStrDistCand &b) {
        return a.distinct_cnt > b.distinct_cnt;
    });
    const uint32_t cand_cnt = static_cast<uint32_t>(cands.size());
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
    if (!FetchFlexStringsByRowIds(fcol, rids, stream, strs, nulls, scratch_dev, scratch_cap,
                                  h_meta, h_meta_cap)) {
        return -1;
    }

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

static int RunStrDistinctGroupAggNative(ColKey skey, const std::shared_ptr<GpuColEntry> &es,
                                        int32_t filter_str_nonempty, bool has_ikey,
                                        const DevFixedCol &dev_i, const DevFixedCol &dev_d,
                                        unsigned window, ResStrDistEmitFn emit, void *user_ctx) {
    const GpuVarcharNativeCompCol &vn = *es->vnative;
    if (filter_str_nonempty && vn.empty_rows + vn.null_rows >= vn.total_rows) return 0;
    const uint64_t est_rows =
        filter_str_nonempty
            ? ((vn.total_rows >= vn.empty_rows + vn.null_rows)
                   ? (vn.total_rows - vn.empty_rows - vn.null_rows)
                   : vn.total_rows)
            : vn.total_rows;
    if (est_rows == 0ULL || vn.num_segs == 0u) return 0;

    uint64_t flat_rows = 0ULL;
    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        const auto &seg = vn.h_segs[s];
        if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.encoding != TQEX_VNATIVE_SEG_FSST) {
            flat_rows += seg.row_count;
        }
    }

    std::vector<FlexTile> tiles;
    std::vector<FlexTile> non_dict_tiles;
    std::vector<NativeDictEntryTile> dict_entry_tiles;
    auto ensure_tiles = [&]() {
        if (!tiles.empty()) return;
        for (uint32_t s = 0u; s < vn.num_segs; ++s) {
            const auto &seg = vn.h_segs[s];
            if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                if (seg.num_entries > 1u) {
                    const uint32_t n_ent = seg.num_entries - 1u;
                    for (uint32_t off = 0u; off < n_ent; off += 4096u) {
                        dict_entry_tiles.push_back(
                            {s, 1u + off, std::min<uint32_t>(4096u, n_ent - off)});
                    }
                }
            } else {
                for (uint32_t off = 0u; off < seg.row_count; off += 4096u) {
                    non_dict_tiles.push_back(
                        {s, off, std::min<uint32_t>(4096u, seg.row_count - off)});
                }
            }
            for (uint32_t off = 0u; off < seg.row_count; off += 4096u) {
                tiles.push_back({s, off, std::min<uint32_t>(4096u, seg.row_count - off)});
            }
        }
    };

    const VNativeColView vview = MakeVNativeColView(vn);
    const FlexStrColDev fcol = MakeFlexStrColFromVNative(&vn);

    auto hidx = Store().GetLazyHashIndex(es);
    const uint64_t *d_precomp_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_full_hash) ? hidx->d_full_hash
                                                                             : nullptr;
    const uint64_t *d_dict_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_dict_full_hash)
            ? hidx->d_dict_full_hash
            : nullptr;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 4096u);
    if (!sc) return 1;

    // Lazy repeat-access hash index (0 extra cost on cold r[0]).
    // Pure-LOCAL_DICT columns already pre-populate d_dict_full_h at upload time (or build
    // compact d_dict_full_h without an 800 MB per-row d_full_hash!).
    const bool has_non_dict = (vn.total_fsst_rows > 0ULL || flat_rows > 0ULL);
    const uint32_t prev_hits = BumpSgaVNativeAccessCount(vn);
    if (!d_precomp_full_h && (!d_dict_full_h || has_non_dict) && prev_hits >= 1u &&
        vn.total_rows >= 1000000ULL) {
        auto built = EnsureVarcharHashIndex(skey, es, kVarcharHashFlagFull, sc.stream());
        if (built && (built->flags & kVarcharHashFlagFull) &&
            (built->d_full_hash || built->d_dict_full_hash)) {
            hidx = std::move(built);
            d_precomp_full_h = hidx->d_full_hash;
            d_dict_full_h = hidx->d_dict_full_hash;
        }
    }

    const bool use_flat_warm =
        (d_precomp_full_h != nullptr && !has_ikey && filter_str_nonempty != 0);
    const bool use_tile_compact =
        (!use_flat_warm && (d_dict_full_h != nullptr || d_precomp_full_h != nullptr));
    const bool use_compact_pipeline = (use_flat_warm || use_tile_compact);
    if (!use_flat_warm) {
        ensure_tiles();
        if (tiles.empty()) return 0;
    }

    // ------------------------------------------------------------------------
    // FAST PATH 0: Exact Upper-Bound COUNT(*) Sketch + Iterative Batched Inline-Value Distinct
    // Never overflows even on 100M high-cardinality string columns!
    // ------------------------------------------------------------------------
    if (window <= kNativeStrDistMaxBatch && est_rows >= 65536ULL) {
        const size_t ld_entries = static_cast<size_t>(vn.total_local_entries);
        const bool use_ld_accel =
            (!use_flat_warm && !has_ikey && ld_entries > 0u && vn.d_local_weights != nullptr);
        constexpr uint32_t kFlatHeavyKeyArenaCap = 8u << 20; // 8 MiB 128B-aligned flat keys
        constexpr uint32_t kSkHotBitWords = kNativeCompSketchBuckets / 32u;
        uint32_t max_heavy_pairs =
            use_compact_pipeline ? ((est_rows >= 8000000ULL) ? (24u << 20) : (8u << 20)) : 0u;
        uint32_t max_gcap = 1u << 21; // 2M slots (32 MiB) for heavy COUNT(*) candidates
        uint64_t max_val_slots = std::min<uint64_t>(
            kNativeStrDistMaxSubCapTotal,
            std::max<uint64_t>(65536ULL, std::min<uint64_t>(est_rows * 2ULL, 1ULL << 25)));

        auto calc_need = [&](uint32_t hp, uint64_t vs) -> size_t {
            const size_t hp_bytes = Align256(size_t(hp) * sizeof(uint64_t));
            const size_t tile_s1 =
                use_flat_warm
                    ? 0u
                    : (Align256(tiles.size() * sizeof(FlexTile)) +
                       Align256(non_dict_tiles.size() * sizeof(FlexTile)) +
                       Align256(dict_entry_tiles.size() * sizeof(NativeDictEntryTile)) +
                       (use_ld_accel ? Align256(ld_entries * sizeof(uint8_t)) : 0u));
            const size_t compact_s1 =
                use_compact_pipeline
                    ? (Align256(size_t(kSkHotBitWords) * sizeof(uint32_t)) +
                       Align256(size_t(max_gcap) * sizeof(uint64_t)) +
                       Align256(kFlatHeavyKeyArenaCap))
                    : 0u;
            const size_t s1 =
                hp_bytes + tile_s1 + compact_s1 +
                Align256(size_t(kNativeCompSketchBuckets) * sizeof(uint32_t)) +
                Align256(size_t(max_gcap) * sizeof(FlexGroupSlot)) +
                Align256(size_t(kNativeStrDistMaxRowCands) * sizeof(NativeStrDistRowCand)) +
                65536u;
            const size_t tile_s2 =
                use_flat_warm
                    ? 0u
                    : (Align256(tiles.size() * sizeof(FlexTile)) +
                       Align256(dict_entry_tiles.size() * sizeof(NativeDictEntryTile)) +
                       (use_ld_accel ? Align256(ld_entries * sizeof(int16_t)) : 0u));
            const size_t compact_s2 =
                use_compact_pipeline ? Align256(size_t(max_gcap) * sizeof(int16_t)) : 0u;
            const size_t s2 =
                hp_bytes + std::max(tile_s2, compact_s2) +
                Align256(size_t(vs) * sizeof(uint64_t)) + (2ULL << 20);
            return std::max(s1, s2);
        };

        bool mem_ok = sc.Ensure(calc_need(max_heavy_pairs, max_val_slots));
        if (!mem_ok && max_heavy_pairs > (12u << 20)) {
            max_heavy_pairs = 12u << 20;
            mem_ok = sc.Ensure(calc_need(max_heavy_pairs, max_val_slots));
        }
        if (!mem_ok && max_heavy_pairs > (4u << 20)) {
            max_heavy_pairs = 4u << 20;
            mem_ok = sc.Ensure(calc_need(max_heavy_pairs, max_val_slots));
        }
        if (!mem_ok && max_val_slots > (1ULL << 23)) {
            max_val_slots = 1ULL << 23;
            max_heavy_pairs = use_compact_pipeline ? (2u << 20) : 0u;
            mem_ok = sc.Ensure(calc_need(max_heavy_pairs, max_val_slots));
        }

        if (mem_ok) {
            hipStream_t stream = sc.stream();
            // Stage 1: Build 16 MiB L2 upper-bound COUNT(*) sketch (ZERO dev_d reads!)
            BumpAlloc ba1(sc.d_base(), sc.d_cap());
            uint64_t *d_heavy_pairs =
                (max_heavy_pairs > 0u) ? ba1.Alloc<uint64_t>(max_heavy_pairs) : nullptr;
            uint8_t *after_heavy_ptr = ba1.cur;
            FlexTile *d_tiles =
                (!use_flat_warm && !tiles.empty()) ? ba1.Alloc<FlexTile>(tiles.size()) : nullptr;
            FlexTile *d_nd_tiles = (!use_flat_warm && !non_dict_tiles.empty())
                                       ? ba1.Alloc<FlexTile>(non_dict_tiles.size())
                                       : nullptr;
            NativeDictEntryTile *d_de_tiles =
                (!use_flat_warm && !dict_entry_tiles.empty())
                    ? ba1.Alloc<NativeDictEntryTile>(dict_entry_tiles.size())
                    : nullptr;
            uint32_t *d_sketch = ba1.Alloc<uint32_t>(kNativeCompSketchBuckets);
            uint32_t *d_sk_hot_bits =
                use_compact_pipeline ? ba1.Alloc<uint32_t>(kSkHotBitWords) : nullptr;
            uint32_t *d_bin_cnt = ba1.Alloc<uint32_t>(kCompSketchHistBins);
            uint64_t *d_bin_rows = ba1.Alloc<uint64_t>(kCompSketchHistBins);
            uint8_t *d_entry_pass = use_ld_accel ? ba1.Alloc<uint8_t>(ld_entries) : nullptr;
            uint32_t *d_hist = ba1.Alloc<uint32_t>(64u);
            uint32_t *d_cand_cnt = ba1.Alloc<uint32_t>(1u);
            uint32_t *d_uncol_max = ba1.Alloc<uint32_t>(1u);
            uint32_t *d_retry = ba1.Alloc<uint32_t>(1u);
            uint32_t *d_key_pos = use_compact_pipeline ? ba1.Alloc<uint32_t>(1u) : nullptr;
            uint32_t *d_heavy_cnt = use_compact_pipeline ? ba1.Alloc<uint32_t>(1u) : nullptr;
            uint32_t *d_heavy_ovf = use_compact_pipeline ? ba1.Alloc<uint32_t>(1u) : nullptr;
            NativeStrDistRowCand *d_rcands =
                ba1.Alloc<NativeStrDistRowCand>(kNativeStrDistMaxRowCands);
            FlexGroupSlot *d_gt = ba1.Alloc<FlexGroupSlot>(max_gcap);
            uint64_t *d_key_ol = use_compact_pipeline ? ba1.Alloc<uint64_t>(max_gcap) : nullptr;
            uint8_t *d_key_arena =
                use_compact_pipeline ? ba1.Alloc<uint8_t>(kFlatHeavyKeyArenaCap) : nullptr;

            if ((use_flat_warm || d_tiles) && d_sketch && d_bin_cnt && d_bin_rows && d_hist &&
                d_cand_cnt && d_uncol_max && d_retry && d_rcands && d_gt &&
                (!use_ld_accel || d_entry_pass) &&
                (!use_compact_pipeline ||
                 (d_sk_hot_bits && d_key_pos && d_heavy_cnt && d_heavy_ovf && d_key_ol &&
                  d_key_arena))) {
                if (hipMemsetAsync(d_sketch, 0,
                                   size_t(kNativeCompSketchBuckets) * sizeof(uint32_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_bin_cnt, 0, size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_bin_rows, 0, size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                   stream) != hipSuccess) {
                    return -1;
                }
                if (!use_flat_warm) {
                    if (hipMemcpyAsync(d_tiles, tiles.data(), tiles.size() * sizeof(FlexTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    if (!non_dict_tiles.empty() &&
                        hipMemcpyAsync(d_nd_tiles, non_dict_tiles.data(),
                                       non_dict_tiles.size() * sizeof(FlexTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    if (!dict_entry_tiles.empty() &&
                        hipMemcpyAsync(d_de_tiles, dict_entry_tiles.data(),
                                       dict_entry_tiles.size() * sizeof(NativeDictEntryTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                }

                const DevFixedCol dummy_c1{};
                if (use_flat_warm) {
                    const unsigned fg = static_cast<unsigned>(
                        std::min<uint64_t>(1024ULL, (vn.total_rows + 511ULL) / 512ULL));
                    NativeStrDistFlatSketchKernel<<<fg, 256, 0, stream>>>(
                        d_precomp_full_h, vn.total_rows, d_sketch);
                } else if (use_ld_accel) {
                    // Single VARCHAR: LocalDict scans unique entries weighted; FSST/Flat scans rows.
                    if (!dict_entry_tiles.empty()) {
                        const unsigned dg = std::min<unsigned>(
                            1024u, static_cast<unsigned>(dict_entry_tiles.size()));
                        NativeStrDistDictEntrySketchKernel<<<dg, 256, 0, stream>>>(
                            vview, vn.d_local_weights, d_dict_full_h, d_de_tiles,
                            static_cast<uint32_t>(dict_entry_tiles.size()), d_sketch);
                    }
                    if (!non_dict_tiles.empty()) {
                        const unsigned ng = std::min<unsigned>(
                            1024u, static_cast<unsigned>(non_dict_tiles.size()));
                        NativeCompFullSketchBuildKernel<<<ng, 256, 0, stream>>>(
                            vview, d_nd_tiles, static_cast<uint32_t>(non_dict_tiles.size()),
                            vn.null_rows, 1, 0u, dev_i, dummy_c1, d_precomp_full_h, d_dict_full_h,
                            d_sketch);
                    }
                } else {
                    const unsigned g =
                        std::min<unsigned>(1024u, static_cast<unsigned>(tiles.size()));
                    NativeCompFullSketchBuildKernel<<<g, 256, 0, stream>>>(
                        vview, d_tiles, static_cast<uint32_t>(tiles.size()), vn.null_rows,
                        filter_str_nonempty ? 1 : 0, has_ikey ? 1u : 0u, dev_i, dummy_c1,
                        d_precomp_full_h, d_dict_full_h, d_sketch);
                }

                CompSketchHistKernel<<<1024, 256, 0, stream>>>(
                    d_sketch, kNativeCompSketchBuckets, d_bin_cnt, d_bin_rows);

                uint32_t *h_bc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint64_t *h_br_p = reinterpret_cast<uint64_t *>(sc.h_meta() + 1024u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_bc_p, d_bin_cnt,
                                   size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_br_p, d_bin_rows,
                                   size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                uint32_t h_bc[kCompSketchHistBins];
                uint64_t h_br[kCompSketchHistBins];
                std::memcpy(h_bc, h_bc_p, sizeof(h_bc));
                std::memcpy(h_br, h_br_p, sizeof(h_br));

                // Select Stage 1B threshold collecting ~128-256 heaviest candidate groups first
                // (compact single-batch Stage 2); if unproven (uncol_max >= d_cut), the general
                // fallback below guarantees 100% exactness on arbitrarily skewed distributions.
                const uint64_t target_bkts =
                    use_compact_pipeline
                        ? std::max<uint64_t>(uint64_t(window) * (has_ikey ? 16ULL : 8ULL),
                                             has_ikey ? 256ULL : 128ULL)
                        : std::max<uint64_t>(uint64_t(window) * 32ULL, 512ULL);
                uint64_t cum_b = 0ULL, cum_r = 0ULL;
                int chosen_bin = -1;
                uint64_t sel_b = 0ULL;
                for (int k = static_cast<int>(kCompSketchHistBins) - 1; k >= 2; --k) {
                    if (h_bc[k] == 0u) continue;
                    const uint64_t nb = cum_b + h_bc[k];
                    const uint64_t nr = cum_r + h_br[k];
                    if (cum_b > 0ULL && (nb > 65536ULL || nr > 30000000ULL)) break;
                    cum_b = nb;
                    cum_r = nr;
                    chosen_bin = k;
                    sel_b = cum_b;
                    if (cum_b >= target_bkts) break;
                }

                uint32_t stage1_thresh =
                    (chosen_bin >= 2) ? std::max<uint32_t>(2u, CompSketchBinLbHost(chosen_bin)) : 0u;
                std::vector<NativeStrDistRowCand> active_cands;
                uint32_t uncol_max = 0u;
                bool stage1_ok = false;
                bool use_compact_s2 = false;
                uint32_t compact_heavy_cnt = 0u;
                uint32_t compact_gcap = 0u;

                if (stage1_thresh >= 2u) {
                    bool flat_hot_compacted = false;
                    uint32_t flat_hot_cnt = 0u;
                    if (use_ld_accel) {
                        if (hipMemsetAsync(d_entry_pass, 0, ld_entries * sizeof(uint8_t),
                                           stream) != hipSuccess) {
                            return -1;
                        }
                        if (!dict_entry_tiles.empty()) {
                            const unsigned dg = std::min<unsigned>(
                                1024u, static_cast<unsigned>(dict_entry_tiles.size()));
                            NativeStrDistMarkDictPassKernel<<<dg, 256, 0, stream>>>(
                                vview, vn.d_local_weights, d_dict_full_h, d_de_tiles,
                                static_cast<uint32_t>(dict_entry_tiles.size()), d_sketch,
                                stage1_thresh, d_entry_pass);
                        }
                    }
                    if (use_compact_pipeline) {
                        NativeStrDistMarkSketchHotBitsKernel<<<1024, 256, 0, stream>>>(
                            d_sketch, kNativeCompSketchBuckets, stage1_thresh, d_sk_hot_bits);
                        if (d_heavy_pairs && max_heavy_pairs > 0u) {
                            if (hipMemsetAsync(d_heavy_cnt, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess ||
                                hipMemsetAsync(d_heavy_ovf, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess) {
                                return -1;
                            }
                            if (use_flat_warm) {
                                const unsigned fg = static_cast<unsigned>(
                                    std::min<uint64_t>(1024ULL,
                                                       (vn.total_rows + 511ULL) / 512ULL));
                                NativeStrDistFilterHotRowsKernel<<<fg, 256, 0, stream>>>(
                                    vn.total_rows, d_precomp_full_h, d_sk_hot_bits, d_heavy_pairs,
                                    max_heavy_pairs, d_heavy_cnt, d_heavy_ovf);
                            } else {
                                const unsigned tg =
                                    std::min<unsigned>(1024u, static_cast<unsigned>(tiles.size()));
                                if (has_ikey) {
                                    NativeStrDistFilterHotTilesKernel<true>
                                        <<<tg, 256, 0, stream>>>(
                                            vview, d_tiles, static_cast<uint32_t>(tiles.size()),
                                            vn.null_rows, filter_str_nonempty ? 1 : 0, dev_i,
                                            d_precomp_full_h, d_dict_full_h, nullptr,
                                            d_sk_hot_bits, d_heavy_pairs, max_heavy_pairs,
                                            d_heavy_cnt, d_heavy_ovf);
                                } else {
                                    NativeStrDistFilterHotTilesKernel<false>
                                        <<<tg, 256, 0, stream>>>(
                                            vview, d_tiles, static_cast<uint32_t>(tiles.size()),
                                            vn.null_rows, filter_str_nonempty ? 1 : 0, dev_i,
                                            d_precomp_full_h, d_dict_full_h,
                                            use_ld_accel ? d_entry_pass : nullptr, d_sk_hot_bits,
                                            d_heavy_pairs, max_heavy_pairs, d_heavy_cnt,
                                            d_heavy_ovf);
                                }
                            }
                            uint32_t *h_hcnt_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                            uint32_t *h_hovf_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_hcnt_p, d_heavy_cnt, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipMemcpyAsync(h_hovf_p, d_heavy_ovf, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess) {
                                return -1;
                            }
                            if (*h_hovf_p == 0u && *h_hcnt_p <= max_heavy_pairs) {
                                flat_hot_compacted = true;
                                flat_hot_cnt = *h_hcnt_p;
                            }
                        }
                    }
                    uint32_t cur_gcap = 1u << 16;
                    while (cur_gcap < max_gcap && uint64_t(cur_gcap) < sel_b * 8ULL) {
                        cur_gcap <<= 1u;
                    }
                    for (int att = 0; att < 2; ++att) {
                        if (use_compact_pipeline && flat_hot_compacted && flat_hot_cnt == 0u) break;
                        if (hipMemsetAsync(d_gt, 0, size_t(cur_gcap) * sizeof(FlexGroupSlot),
                                           stream) != hipSuccess ||
                            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                            hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) !=
                                hipSuccess ||
                            hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                            hipMemsetAsync(d_uncol_max, 0, sizeof(uint32_t), stream) !=
                                hipSuccess) {
                            return -1;
                        }
                        if (use_compact_pipeline && flat_hot_compacted) {
                            if (hipMemsetAsync(d_key_ol, 0, size_t(cur_gcap) * sizeof(uint64_t),
                                               stream) != hipSuccess ||
                                hipMemsetAsync(d_key_pos, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess) {
                                return -1;
                            }
                            const unsigned hg = std::min<unsigned>(
                                1024u, (flat_hot_cnt + 255u) / 256u);
                            if (has_ikey) {
                                NativeStrDistGroupHotRowsKernel<true><<<hg, 256, 0, stream>>>(
                                    vview, vn.null_rows, dev_i, d_precomp_full_h, d_dict_full_h,
                                    d_heavy_pairs, flat_hot_cnt, d_gt, cur_gcap - 1u, d_key_ol,
                                    d_key_arena, kFlatHeavyKeyArenaCap, d_key_pos, d_retry);
                            } else {
                                NativeStrDistGroupHotRowsKernel<false><<<hg, 256, 0, stream>>>(
                                    vview, vn.null_rows, dev_i, d_precomp_full_h, d_dict_full_h,
                                    d_heavy_pairs, flat_hot_cnt, d_gt, cur_gcap - 1u, d_key_ol,
                                    d_key_arena, kFlatHeavyKeyArenaCap, d_key_pos, d_retry);
                            }
                        } else if (use_flat_warm) {
                            if (hipMemsetAsync(d_key_ol, 0, size_t(cur_gcap) * sizeof(uint64_t),
                                               stream) != hipSuccess ||
                                hipMemsetAsync(d_key_pos, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess ||
                                hipMemsetAsync(d_heavy_cnt, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess ||
                                hipMemsetAsync(d_heavy_ovf, 0, sizeof(uint32_t), stream) !=
                                    hipSuccess) {
                                return -1;
                            }
                            const unsigned fg = static_cast<unsigned>(
                                std::min<uint64_t>(1024ULL, (vn.total_rows + 511ULL) / 512ULL));
                            NativeStrDistFlatHeavyKernel<<<fg, 256, 0, stream>>>(
                                vview, vn.total_rows, d_precomp_full_h, d_sk_hot_bits, d_gt,
                                cur_gcap - 1u, d_key_ol, d_key_arena, kFlatHeavyKeyArenaCap,
                                d_key_pos, nullptr, 0u, d_heavy_cnt, d_heavy_ovf, d_retry);
                        } else {
                            const unsigned blks =
                                std::min<unsigned>(1024u, static_cast<unsigned>(tiles.size()));
                            NativeStrDistCountHeavyKernel<<<blks, 256, 0, stream>>>(
                                vview, d_tiles, static_cast<uint32_t>(tiles.size()), vn.null_rows,
                                filter_str_nonempty ? 1 : 0, has_ikey ? 1 : 0, dev_i,
                                d_precomp_full_h, d_dict_full_h, d_entry_pass, d_sketch,
                                stage1_thresh, d_gt, cur_gcap - 1u, d_retry);
                        }

                        uint32_t *h_ret_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_ret_p, d_retry, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        if (*h_ret_p != 0u) {
                            if (cur_gcap < max_gcap) {
                                cur_gcap = max_gcap;
                                continue;
                            }
                            break;
                        }
                        if (use_compact_pipeline && flat_hot_compacted && flat_hot_cnt > 0u) {
                            use_compact_s2 = true;
                            compact_heavy_cnt = flat_hot_cnt;
                            compact_gcap = cur_gcap;
                        }

                        // Histogram d_gt to pick collection threshold <= kNativeStrDistMaxRowCands
                        const unsigned hgrid =
                            std::min<unsigned>(1024u, (cur_gcap + 255u) / 256u);
                        FlexGroupHistKernel<<<hgrid, 256, 0, stream>>>(d_gt, cur_gcap, 1ULL, d_hist);
                        uint32_t *h_hp = reinterpret_cast<uint32_t *>(sc.h_meta());
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_hp, d_hist, 64u * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        uint32_t gh_hist[64];
                        std::memcpy(gh_hist, h_hp, sizeof(gh_hist));
                        uint64_t total_act = 0ULL;
                        for (int b = 63; b >= 0; --b) total_act += gh_hist[b];
                        if (total_act == 0ULL) break;

                        uint64_t collect_min = 1ULL;
                        if (total_act > kNativeStrDistMaxRowCands) {
                            uint64_t cum = 0ULL;
                            for (int b = 63; b >= 0; --b) {
                                if (cum + gh_hist[b] > kNativeStrDistMaxRowCands) {
                                    collect_min = (cum >= uint64_t(window) * 4ULL)
                                                      ? (1ULL << (b + 1))
                                                      : ((b == 0) ? 1ULL : (1ULL << b));
                                    break;
                                }
                                cum += gh_hist[b];
                            }
                        }

                        NativeStrDistCollectRowCandsKernel<<<hgrid, 256, 0, stream>>>(
                            vview, d_gt, cur_gcap, collect_min, has_ikey ? 1 : 0, dev_i, d_rcands,
                            d_cand_cnt, d_uncol_max);
                        uint32_t *h_cc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                        uint32_t *h_um_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_cc_p, d_cand_cnt, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipMemcpyAsync(h_um_p, d_uncol_max, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        const uint32_t col_n = std::min<uint32_t>(*h_cc_p, kNativeStrDistMaxRowCands);
                        uncol_max = std::max<uint32_t>(stage1_thresh - 1u, *h_um_p);
                        if (col_n > 0u) {
                            active_cands.resize(col_n);
                            const size_t rcb = size_t(col_n) * sizeof(NativeStrDistRowCand);
                            if (hipMemcpyAsync(sc.h_meta(), d_rcands, rcb, hipMemcpyDeviceToHost,
                                               stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess) {
                                return -1;
                            }
                            std::memcpy(active_cands.data(), sc.h_meta(), rcb);
                            std::sort(active_cands.begin(), active_cands.end(),
                                      [](const NativeStrDistRowCand &a,
                                         const NativeStrDistRowCand &b) {
                                          if (a.rows != b.rows) return a.rows > b.rows;
                                          return a.row_id < b.row_id;
                                      });
                            stage1_ok = true;
                        }
                        break;
                    }
                }

                // Stage 2: Iterative Batched Inline-Value uint64_t Distinct on top candidates!
                if (stage1_ok && !active_cands.empty()) {
                    uint8_t *s2_base = use_compact_s2 ? after_heavy_ptr : sc.d_base();
                    size_t s2_cap =
                        use_compact_s2
                            ? static_cast<size_t>((sc.d_base() + sc.d_cap()) - after_heavy_ptr)
                            : sc.d_cap();
                    BumpAlloc ba2(s2_base, s2_cap);
                    FlexTile *d_t2 = (!use_compact_s2 && !use_flat_warm && !tiles.empty())
                                         ? ba2.Alloc<FlexTile>(tiles.size())
                                         : nullptr;
                    NativeDictEntryTile *d_de2 =
                        (!use_compact_s2 && !use_flat_warm && !dict_entry_tiles.empty())
                            ? ba2.Alloc<NativeDictEntryTile>(dict_entry_tiles.size())
                            : nullptr;
                    int16_t *d_entry_to_w =
                        (!use_compact_s2 && use_ld_accel) ? ba2.Alloc<int16_t>(ld_entries) : nullptr;
                    int16_t *d_gslot_to_w =
                        use_compact_s2 ? ba2.Alloc<int16_t>(compact_gcap) : nullptr;
                    uint32_t *d_cand_gslots =
                        use_compact_s2 ? ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch) : nullptr;
                    uint64_t *d_bloom32 = ba2.Alloc<uint64_t>(32u);
                    uint64_t *d_cmap_gh = ba2.Alloc<uint64_t>(kNativeStrDistCandMapCap);
                    int16_t *d_cmap_w = ba2.Alloc<int16_t>(kNativeStrDistCandMapCap);
                    uint32_t *d_cand_rids = ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch);
                    int64_t *d_cand_ikeys = ba2.Alloc<int64_t>(kNativeStrDistMaxBatch);
                    uint8_t *d_cand_iv = ba2.Alloc<uint8_t>(kNativeStrDistMaxBatch);
                    uint32_t *d_sub_off = ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch);
                    uint32_t *d_sub_cap = ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch);
                    uint8_t *d_cand_bytes = ba2.Alloc<uint8_t>(kNativeCandFlatCap);
                    uint32_t *d_cand_off = ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch);
                    uint32_t *d_cand_len = ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch);
                    uint64_t *d_w_dist = ba2.Alloc<uint64_t>(kNativeStrDistMaxBatch);
                    uint32_t *d_zero_seen = ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch);
                    uint32_t *d_w_retry = ba2.Alloc<uint32_t>(kNativeStrDistMaxBatch);
                    uint64_t *d_val_sets =
                        ba2.Alloc<uint64_t>(static_cast<size_t>(max_val_slots));

                    if ((use_compact_s2 || use_flat_warm || d_t2) &&
                        (use_compact_s2 || !use_ld_accel || d_entry_to_w) &&
                        (!use_compact_s2 || (d_gslot_to_w && d_cand_gslots)) && d_bloom32 &&
                        d_cmap_gh && d_cmap_w && d_cand_rids && d_cand_ikeys && d_cand_iv &&
                        d_sub_off && d_sub_cap && d_cand_bytes && d_cand_off && d_cand_len &&
                        d_w_dist && d_zero_seen && d_w_retry && d_val_sets) {
                        if (!use_compact_s2 && !use_flat_warm) {
                            if (hipMemcpyAsync(d_t2, tiles.data(), tiles.size() * sizeof(FlexTile),
                                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                                return -1;
                            }
                            if (!dict_entry_tiles.empty() &&
                                hipMemcpyAsync(d_de2, dict_entry_tiles.data(),
                                               dict_entry_tiles.size() *
                                                   sizeof(NativeDictEntryTile),
                                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                                return -1;
                            }
                        }

                        // Keep per-batch working set L2-friendly (<= 32 MiB = 4M uint64_t slots).
                        const uint64_t batch_budget_slots =
                            std::min<uint64_t>(max_val_slots, 4ULL << 20);
                        const uint64_t opt_max_pg =
                            std::min<uint64_t>(batch_budget_slots, 2ULL << 20);
                        const unsigned p2_blks =
                            use_flat_warm
                                ? 0u
                                : std::min<unsigned>(1024u, static_cast<unsigned>(tiles.size()));

                        uint64_t *h_bloom = reinterpret_cast<uint64_t *>(sc.h_meta());
                        uint64_t *h_cgh = reinterpret_cast<uint64_t *>(sc.h_meta() + 512u);
                        int16_t *h_cw = reinterpret_cast<int16_t *>(sc.h_meta() + 8704u);
                        uint32_t *h_crids = reinterpret_cast<uint32_t *>(sc.h_meta() + 10752u);
                        int64_t *h_cikeys = reinterpret_cast<int64_t *>(sc.h_meta() + 11776u);
                        uint8_t *h_civ = reinterpret_cast<uint8_t *>(sc.h_meta() + 13824u);
                        uint32_t *h_soff = reinterpret_cast<uint32_t *>(sc.h_meta() + 14336u);
                        uint32_t *h_scap = reinterpret_cast<uint32_t *>(sc.h_meta() + 15360u);
                        uint64_t *h_wdist = reinterpret_cast<uint64_t *>(sc.h_meta() + 16384u);
                        uint32_t *h_zseen = reinterpret_cast<uint32_t *>(sc.h_meta() + 18432u);
                        uint32_t *h_wret = reinterpret_cast<uint32_t *>(sc.h_meta() + 19456u);
                        uint32_t *h_cgslots = reinterpret_cast<uint32_t *>(sc.h_meta() + 20480u);

                        auto run_batch = [&](const std::vector<NativeStrDistRowCand> &batch,
                                             const std::vector<uint32_t> &caps,
                                             uint64_t total_sub_cap,
                                             std::vector<uint64_t> &out_dist,
                                             std::vector<uint32_t> &out_ret) -> int {
                            const uint32_t num_w = static_cast<uint32_t>(batch.size());
                            uint32_t cur_off = 0u;
                            if (use_compact_s2) {
                                for (uint32_t w = 0u; w < num_w; ++w) {
                                    h_cgslots[w] = batch[w].gslot;
                                    h_soff[w] = cur_off;
                                    h_scap[w] = caps[w];
                                    cur_off += caps[w];
                                }
                                if (hipMemsetAsync(d_gslot_to_w, 0xFF,
                                                   size_t(compact_gcap) * sizeof(int16_t),
                                                   stream) != hipSuccess ||
                                    hipMemcpyAsync(d_cand_gslots, h_cgslots,
                                                   size_t(num_w) * sizeof(uint32_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_sub_off, h_soff,
                                                   size_t(num_w) * sizeof(uint32_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_sub_cap, h_scap,
                                                   size_t(num_w) * sizeof(uint32_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemsetAsync(d_w_dist, 0, size_t(num_w) * sizeof(uint64_t),
                                                   stream) != hipSuccess ||
                                    hipMemsetAsync(d_zero_seen, 0, size_t(num_w) * sizeof(uint32_t),
                                                   stream) != hipSuccess ||
                                    hipMemsetAsync(d_w_retry, 0, size_t(num_w) * sizeof(uint32_t),
                                                   stream) != hipSuccess ||
                                    hipMemsetAsync(d_val_sets, 0,
                                                   static_cast<size_t>(total_sub_cap) *
                                                       sizeof(uint64_t),
                                                   stream) != hipSuccess) {
                                    return -1;
                                }
                                NativeStrDistScatterGslotMapKernel<<<1, 256, 0, stream>>>(
                                    d_cand_gslots, num_w, d_gslot_to_w);
                                const unsigned cg = std::min<unsigned>(
                                    1024u, (compact_heavy_cnt + 255u) / 256u);
                                NativeStrDistCompactInlineKernel<<<cg, 256, 0, stream>>>(
                                    d_heavy_pairs, compact_heavy_cnt, dev_d, d_gslot_to_w,
                                    d_sub_off, d_sub_cap, num_w, d_val_sets, d_w_dist,
                                    d_zero_seen, d_w_retry);
                            } else {
                                std::memset(h_bloom, 0, 32u * sizeof(uint64_t));
                                std::memset(h_cgh, 0, kNativeStrDistCandMapCap * sizeof(uint64_t));
                                for (uint32_t k = 0u; k < kNativeStrDistCandMapCap; ++k)
                                    h_cw[k] = -1;

                                int32_t empty_w = -1;
                                int32_t null_w = -1;
                                for (uint32_t w = 0u; w < num_w; ++w) {
                                    const auto &b = batch[w];
                                    h_crids[w] = b.row_id;
                                    h_cikeys[w] = b.ikey;
                                    h_civ[w] = b.ikey_valid;
                                    h_soff[w] = cur_off;
                                    h_scap[w] = caps[w];
                                    cur_off += caps[w];
                                    if (!has_ikey) {
                                        if (b.is_null) null_w = static_cast<int32_t>(w);
                                        else if (b.is_empty) empty_w = static_cast<int32_t>(w);
                                    }
                                    const uint64_t gh = b.gh;
                                    h_bloom[(gh >> 6u) & 31u] |= (1ULL << (gh & 63u));
                                    h_bloom[(gh >> 18u) & 31u] |= (1ULL << ((gh >> 12u) & 63u));
                                    uint32_t pos = static_cast<uint32_t>(gh ^ (gh >> 32u)) &
                                                   kNativeStrDistCandMapMask;
                                    while (h_cw[pos] >= 0) {
                                        pos = (pos + 1u) & kNativeStrDistCandMapMask;
                                    }
                                    h_cgh[pos] = gh;
                                    h_cw[pos] = static_cast<int16_t>(w);
                                }

                                if (hipMemcpyAsync(d_bloom32, h_bloom, 32u * sizeof(uint64_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_cmap_gh, h_cgh,
                                                   kNativeStrDistCandMapCap * sizeof(uint64_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_cmap_w, h_cw,
                                                   kNativeStrDistCandMapCap * sizeof(int16_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_cand_rids, h_crids,
                                                   size_t(num_w) * sizeof(uint32_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_cand_ikeys, h_cikeys,
                                                   size_t(num_w) * sizeof(int64_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_cand_iv, h_civ,
                                                   size_t(num_w) * sizeof(uint8_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_sub_off, h_soff,
                                                   size_t(num_w) * sizeof(uint32_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemcpyAsync(d_sub_cap, h_scap,
                                                   size_t(num_w) * sizeof(uint32_t),
                                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                                    hipMemsetAsync(d_w_dist, 0, size_t(num_w) * sizeof(uint64_t),
                                                   stream) != hipSuccess ||
                                    hipMemsetAsync(d_zero_seen, 0, size_t(num_w) * sizeof(uint32_t),
                                                   stream) != hipSuccess ||
                                    hipMemsetAsync(d_w_retry, 0, size_t(num_w) * sizeof(uint32_t),
                                                   stream) != hipSuccess ||
                                    hipMemsetAsync(d_val_sets, 0,
                                                   static_cast<size_t>(total_sub_cap) *
                                                       sizeof(uint64_t),
                                                   stream) != hipSuccess) {
                                    return -1;
                                }

                                NativeStrDistMaterializeCandsKernel<<<1, 256, 0, stream>>>(
                                    vview, d_cand_rids, num_w, d_cand_bytes, d_cand_off,
                                    d_cand_len);
                                if (use_flat_warm) {
                                    const unsigned fg = static_cast<unsigned>(
                                        std::min<uint64_t>(1024ULL,
                                                           (vn.total_rows + 255ULL) / 256ULL));
                                    NativeStrDistFlatInlineKernel<<<fg, 256, 0, stream>>>(
                                        vview, vn.total_rows, dev_d, d_precomp_full_h, d_bloom32,
                                        d_cmap_gh, d_cmap_w, d_cand_rids, d_cand_bytes, d_cand_off,
                                        d_cand_len, d_sub_off, d_sub_cap, num_w, d_val_sets,
                                        d_w_dist, d_zero_seen, d_w_retry);
                                } else {
                                    if (use_ld_accel && !dict_entry_tiles.empty()) {
                                        const unsigned dg = std::min<unsigned>(
                                            1024u, static_cast<unsigned>(dict_entry_tiles.size()));
                                        NativeStrDistMapDictBatchKernel<<<dg, 256, 0, stream>>>(
                                            vview, vn.d_local_weights, d_dict_full_h, d_de2,
                                            static_cast<uint32_t>(dict_entry_tiles.size()),
                                            empty_w, num_w, d_bloom32, d_cmap_gh, d_cmap_w,
                                            d_cand_rids, d_cand_bytes, d_cand_off, d_cand_len,
                                            d_entry_to_w);
                                    }

                                    if (has_ikey) {
                                        NativeStrDistInlineKernel<true><<<p2_blks, 256, 0, stream>>>(
                                            vview, d_t2, static_cast<uint32_t>(tiles.size()),
                                            vn.null_rows, filter_str_nonempty ? 1 : 0, dev_i, dev_d,
                                            d_precomp_full_h, d_dict_full_h, nullptr, -1, -1,
                                            d_bloom32, d_cmap_gh, d_cmap_w, d_cand_rids,
                                            d_cand_ikeys, d_cand_iv, d_cand_bytes, d_cand_off,
                                            d_cand_len, d_sub_off, d_sub_cap, num_w, d_val_sets,
                                            d_w_dist, d_zero_seen, d_w_retry);
                                    } else {
                                        NativeStrDistInlineKernel<false>
                                            <<<p2_blks, 256, 0, stream>>>(
                                                vview, d_t2, static_cast<uint32_t>(tiles.size()),
                                                vn.null_rows, filter_str_nonempty ? 1 : 0, dev_i,
                                                dev_d, d_precomp_full_h, d_dict_full_h,
                                                d_entry_to_w, empty_w, null_w, d_bloom32, d_cmap_gh,
                                                d_cmap_w, d_cand_rids, d_cand_ikeys, d_cand_iv,
                                                d_cand_bytes, d_cand_off, d_cand_len, d_sub_off,
                                                d_sub_cap, num_w, d_val_sets, d_w_dist, d_zero_seen,
                                                d_w_retry);
                                    }
                                }
                            }

                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_wdist, d_w_dist, size_t(num_w) * sizeof(uint64_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipMemcpyAsync(h_zseen, d_zero_seen,
                                               size_t(num_w) * sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipMemcpyAsync(h_wret, d_w_retry, size_t(num_w) * sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess) {
                                return -1;
                            }
                            out_dist.resize(num_w);
                            out_ret.resize(num_w);
                            for (uint32_t w = 0u; w < num_w; ++w) {
                                out_dist[w] = h_wdist[w] + (h_zseen[w] ? 1ULL : 0ULL);
                                out_ret[w] = h_wret[w];
                            }
                            return 0;
                        };

                        std::vector<FlexStrDistCand> computed;
                        computed.reserve(512u);
                        const uint32_t num_cand_all = static_cast<uint32_t>(active_cands.size());
                        const bool has_uncol = (uncol_max > 0u);
                        const unsigned take_win =
                            has_uncol ? window : std::min<unsigned>(window, num_cand_all);
                        uint32_t next_idx = 0u;
                        uint64_t d_cut = 0ULL;
                        bool solved = false;
                        bool failed = false;

                        auto retry_ovf = [&](std::vector<NativeStrDistRowCand> &ovf, int mode) -> int {
                            std::vector<NativeStrDistRowCand> still;
                            size_t pos = 0u;
                            while (pos < ovf.size()) {
                                std::vector<NativeStrDistRowCand> sb;
                                std::vector<uint32_t> scaps;
                                uint64_t ssum = 0ULL;
                                while (pos < ovf.size() && sb.size() < kNativeStrDistMaxBatch) {
                                    const uint64_t c =
                                        CalcNativeDistSubCap(ovf[pos].rows, mode, opt_max_pg);
                                    if (c > max_val_slots) return 1;
                                    if (!sb.empty() && ssum + c > max_val_slots) break;
                                    sb.push_back(ovf[pos]);
                                    scaps.push_back(static_cast<uint32_t>(c));
                                    ssum += c;
                                    ++pos;
                                }
                                if (sb.empty()) return 1;
                                std::vector<uint64_t> bd;
                                std::vector<uint32_t> br;
                                const int rrc = run_batch(sb, scaps, ssum, bd, br);
                                if (rrc < 0) return -1;
                                for (size_t j = 0u; j < sb.size(); ++j) {
                                    if (br[j] == 0u) {
                                        computed.push_back({sb[j].row_id,
                                                            (has_ikey && !sb[j].ikey_valid) ? 1 : 0,
                                                            sb[j].ikey, bd[j]});
                                    } else {
                                        still.push_back(sb[j]);
                                    }
                                }
                            }
                            ovf.swap(still);
                            return 0;
                        };

                        constexpr int kMaxRounds = 12;
                        for (int round = 0; round < kMaxRounds; ++round) {
                            if (computed.size() >= take_win) {
                                const bool rest_lt =
                                    (next_idx >= num_cand_all ||
                                     static_cast<uint64_t>(active_cands[next_idx].rows) < d_cut);
                                const bool uncol_lt =
                                    (!has_uncol || static_cast<uint64_t>(uncol_max) < d_cut);
                                if (rest_lt && uncol_lt) {
                                    solved = true;
                                    break;
                                }
                            }
                            if (next_idx >= num_cand_all) {
                                if (!has_uncol) solved = true;
                                break;
                            }

                            std::vector<NativeStrDistRowCand> batch;
                            std::vector<uint32_t> bcaps;
                            uint64_t bsum = 0ULL;
                            const uint32_t round_cap = kNativeStrDistMaxBatch;
                            while (next_idx < num_cand_all && batch.size() < round_cap) {
                                const auto &cand = active_cands[next_idx];
                                if (computed.size() >= take_win &&
                                    static_cast<uint64_t>(cand.rows) < d_cut) {
                                    break;
                                }
                                const uint64_t c = CalcNativeDistSubCap(cand.rows, 0, opt_max_pg);
                                if (c > max_val_slots) {
                                    failed = true;
                                    break;
                                }
                                if (!batch.empty() && bsum + c > batch_budget_slots) break;
                                batch.push_back(cand);
                                bcaps.push_back(static_cast<uint32_t>(c));
                                bsum += c;
                                ++next_idx;
                            }
                            if (failed || batch.empty()) {
                                if (!failed && computed.size() >= take_win &&
                                    (!has_uncol || static_cast<uint64_t>(uncol_max) < d_cut)) {
                                    solved = true;
                                }
                                break;
                            }

                            std::vector<uint64_t> bd;
                            std::vector<uint32_t> br;
                            const int brc = run_batch(batch, bcaps, bsum, bd, br);
                            if (brc < 0) return -1;

                            std::vector<NativeStrDistRowCand> ovf;
                            for (size_t j = 0u; j < batch.size(); ++j) {
                                if (br[j] == 0u) {
                                    computed.push_back({batch[j].row_id,
                                                        (has_ikey && !batch[j].ikey_valid) ? 1 : 0,
                                                        batch[j].ikey, bd[j]});
                                } else {
                                    ovf.push_back(batch[j]);
                                }
                            }
                            if (!ovf.empty()) {
                                int rrc = retry_ovf(ovf, 1);
                                if (rrc < 0) return -1;
                                if (rrc != 0) {
                                    failed = true;
                                    break;
                                }
                                if (!ovf.empty()) {
                                    rrc = retry_ovf(ovf, 2);
                                    if (rrc < 0) return -1;
                                    if (rrc != 0 || !ovf.empty()) {
                                        failed = true;
                                        break;
                                    }
                                }
                            }
                            if (computed.size() >= take_win) {
                                std::nth_element(
                                    computed.begin(), computed.begin() + (take_win - 1u),
                                    computed.end(),
                                    [](const FlexStrDistCand &a, const FlexStrDistCand &b) {
                                        return a.distinct_cnt > b.distinct_cnt;
                                    });
                                d_cut = computed[take_win - 1u].distinct_cnt;
                            }
                        }

                        if (!failed && !solved && computed.size() >= take_win) {
                            const bool rest_lt =
                                (next_idx >= num_cand_all ||
                                 static_cast<uint64_t>(active_cands[next_idx].rows) < d_cut);
                            const bool uncol_lt =
                                (!has_uncol || static_cast<uint64_t>(uncol_max) < d_cut);
                            if (rest_lt && uncol_lt) solved = true;
                        }

                        if (solved && !computed.empty()) {
                            return EmitNativeStrDistTopN(fcol, has_ikey, window, computed, stream,
                                                         emit, user_ctx, sc.d_base(), sc.d_cap(),
                                                         sc.h_meta(), sc.h_meta_cap());
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // FALLBACK PATH: Direct Exact Group + Distinct Hash Tables (small columns or low distinct)
    // ------------------------------------------------------------------------
    ensure_tiles();
    if (tiles.empty()) return 0;
    uint32_t gcap = 4096u;
    const uint64_t max_gcap = (est_rows >= 10000000ULL) ? (1ULL << 24) : (1ULL << 22);
    while (gcap < max_gcap && static_cast<uint64_t>(gcap) < est_rows * 2ULL) gcap <<= 1u;
    uint32_t dcap = 4096u;
    const uint64_t max_dcap = (est_rows >= 10000000ULL) ? (1ULL << 26) : (1ULL << 24);
    while (dcap < max_dcap && static_cast<uint64_t>(dcap) < est_rows * 2ULL) dcap <<= 1u;

    const size_t need = Align256(tiles.size() * sizeof(FlexTile)) +
                        Align256(size_t(gcap) * sizeof(FlexGroupSlot)) +
                        Align256(size_t(dcap) * sizeof(uint64_t)) +
                        Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexStrDistCand)) + 8192u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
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

    const unsigned blks = std::min<unsigned>(4096u, static_cast<unsigned>(tiles.size()));
    NativeStrDistInsertKernel<<<blks, 256, 0, stream>>>(
        vview, d_tiles, static_cast<uint32_t>(tiles.size()), filter_str_nonempty ? 1 : 0,
        has_ikey ? 1 : 0, dev_i, dev_d, d_gt, gcap - 1u, d_dt, dcap - 1u, d_retry);

    const unsigned hgrid = std::min<unsigned>(2048u, (gcap + 255u) / 256u);
    FlexGroupHistKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, 0ULL, d_hist);

    uint32_t *h_hist_p = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_ret_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist_p, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_ret_p, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (*h_ret_p != 0u) return 1;

    uint32_t h_hist[64];
    std::memcpy(h_hist, h_hist_p, sizeof(h_hist));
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
        uint32_t *h_ge = reinterpret_cast<uint32_t *>(sc.h_meta());
        while (lo <= hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1u);
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            FlexGroupCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, mid, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ge, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            if (*h_ge >= window) {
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
    uint32_t *h_cc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_cc_p, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t cand_cnt = *h_cc_p;
    if (cand_cnt == 0u) return 0;
    if (cand_cnt > kGroupedAggMaxCands) return 1;

    std::vector<FlexStrDistCand> cands(cand_cnt);
    if (hipMemcpyAsync(cands.data(), d_cands, size_t(cand_cnt) * sizeof(FlexStrDistCand),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    return EmitNativeStrDistTopN(fcol, has_ikey, window, cands, stream, emit, user_ctx);
}

struct CachedVNativeSegDev {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint64_t rs = 0ULL;
    uint64_t re = 0ULL;
    VarcharNativeSegDesc seg{};
};

__device__ __forceinline__ bool FlexStrIsNonEmptyCachedDev(const FlexStrColDev &col, uint64_t r,
                                                           CachedVNativeSegDev &cache) {
    if (col.kind == 2) {
        const uint32_t c = col.d_dict_codes[r];
        return (c != 0u && c != 0xFFFFFFFFu);
    }
    const VNativeColView &vn = col.vn;
    uint32_t r_in_seg = 0u;
    if (cache.seg_idx == 0xFFFFFFFFu || r < cache.rs || r >= cache.re) {
        const uint32_t s = FindVNativeSegDev(vn, r, r_in_seg);
        if (s == 0xFFFFFFFFu) return false;
        cache.seg_idx = s;
        cache.seg = vn.d_segs[s];
        cache.rs = cache.seg.row_start;
        cache.re = cache.rs + static_cast<uint64_t>(cache.seg.row_count);
    } else {
        r_in_seg = static_cast<uint32_t>(r - cache.rs);
    }
    const VarcharNativeSegDesc &seg = cache.seg;
    const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK && vn.d_valid_bits)
                                 ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                                 : nullptr;
    if (!ValidityBitIsValid(seg.valid_kind, vwords, r_in_seg)) return false;
    if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
        const uint32_t code =
            UnpackBitpackedU32(vn.d_packed + seg.packed_off, r_in_seg, seg.bit_width);
        if (code == 0u || code >= seg.num_entries || code == seg.empty_code) return false;
        const uint32_t *idx = vn.d_idx + seg.idx_off;
        return idx[code] > idx[code - 1u];
    }
    if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
        return seg.has_symtable && vn.d_fsst_clens &&
               vn.d_fsst_clens[seg.fsst_row_off + r_in_seg] > 0u;
    }
    const uint32_t *idx = vn.d_idx + seg.idx_off;
    if (seg.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
        const uint32_t end_off = idx[r_in_seg];
        const uint32_t prev_off = (r_in_seg > 0u) ? idx[r_in_seg - 1u] : 0u;
        return end_off > prev_off;
    }
    return idx[r_in_seg + 1u] > idx[r_in_seg];
}

__device__ __forceinline__ VarcharNativeRowSpan ReadFlexStrRowCachedDev(
    const FlexStrColDev &col, uint64_t r, CachedVNativeSegDev &cache,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    if (col.kind != 1) return ReadFlexStrRowDev(col, r, sym_out, slen_out);
    const VNativeColView &vn = col.vn;
    uint32_t r_in_seg = 0u;
    if (cache.seg_idx == 0xFFFFFFFFu || r < cache.rs || r >= cache.re) {
        const uint32_t s = FindVNativeSegDev(vn, r, r_in_seg);
        if (s == 0xFFFFFFFFu) {
            sym_out = nullptr;
            slen_out = nullptr;
            VarcharNativeRowSpan nul{};
            nul.is_null = 1u;
            return nul;
        }
        cache.seg_idx = s;
        cache.seg = vn.d_segs[s];
        cache.rs = cache.seg.row_start;
        cache.re = cache.rs + static_cast<uint64_t>(cache.seg.row_count);
    } else {
        r_in_seg = static_cast<uint32_t>(r - cache.rs);
    }
    return ReadVNativeSegRowDev(vn, cache.seg_idx, r_in_seg, sym_out, slen_out);
}

// Segment-tiled native filter for LocalDict / Uncompressed / Flat l1_col segments:
// - Checks key_col non-empty first via cached segment descriptor (zero binary searches/payload reads)
// - Evaluates l1_col via BMH DictContains256 in 2.3 KB SMEM (100% occupancy)
// - Zero __syncthreads() in row loop; 4-element per-thread register buffer flush
// Pre-evaluates BMH DictContains256 ONCE per unique LocalDict entry into a compact bitset
// when l1_col is unfiltered by key_nonempty and has high dict multiplicity (>= 2x rows/entry).
__launch_bounds__(256)
__global__ void FlexContainsMarkLocalDictKernel(
    VNativeColView l1_vn, const NativeDictEntryTile *__restrict__ tiles, uint32_t num_tiles,
    const uint8_t *__restrict__ pat1, const uint8_t *__restrict__ shift1, int l1_len,
    uint32_t *__restrict__ hit_bits) {
    __shared__ uint8_t s_pat1[64];
    __shared__ uint8_t s_shift1[256];
    const uint32_t tx = threadIdx.x;
    if (tx < 64u) s_pat1[tx] = pat1[tx];
    s_shift1[tx] = shift1[tx];
    __syncthreads();

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    for (uint32_t t = t_start; t < t_end; ++t) {
        const NativeDictEntryTile tile = tiles[t];
        const VarcharNativeSegDesc seg = l1_vn.d_segs[tile.seg_idx];
        const uint32_t *idx_buf = l1_vn.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = l1_vn.d_bytes + seg.bytes_off;
        const uint32_t e_end = tile.start + tile.count;
        for (uint32_t e = tile.start + tx; e < e_end; e += 256u) {
            const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                e, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
            if (!sp.is_null && sp.len >= static_cast<uint32_t>(l1_len) && sp.ptr != nullptr &&
                DictContains256(sp.ptr, 0u, sp.len, s_pat1, s_shift1, l1_len) != 0u) {
                const uint64_t pos = seg.weights_off + static_cast<uint64_t>(e);
                atomicOr(hit_bits + (pos >> 5u), 1u << static_cast<uint32_t>(pos & 31ULL));
            }
        }
    }
}

// Segment-tiled native filter for LocalDict/Uncomp/Flat l1_col segments:
// - Optional O(1) LocalDict hit-bitset lookup (eliminates repeated BMH scans across 100M rows!)
// - Block-level 512-rid SMEM buffer cuts global surv_cnt atomics by ~64x!
__launch_bounds__(256)
__global__ void FlexContainsFilterNativeFlatDictKernel(
    VNativeColView l1_vn, const FlexTile *__restrict__ tiles, uint32_t num_tiles,
    FlexStrColDev key_col, int filter_key_nonempty,
    const uint8_t *__restrict__ pat1, const uint8_t *__restrict__ shift1, int l1_len, int l1_neg,
    const uint32_t *__restrict__ l1_ld_hit_bits,
    FlexStrColDev l2_col, const uint64_t *__restrict__ m2, int l2_len, int l2_neg,
    uint32_t *__restrict__ surv_rids, uint32_t max_surv,
    uint32_t *__restrict__ surv_cnt, uint32_t *__restrict__ surv_ovf,
    uint32_t *__restrict__ tile_cursor) {
    __shared__ uint8_t s_pat1[64];
    __shared__ uint8_t s_shift1[256];
    __shared__ uint64_t sm2[256];
    __shared__ uint32_t s_rids[512];
    __shared__ uint32_t s_rcnt;
    __shared__ uint32_t s_rbase;
    __shared__ uint32_t s_tbase;

    const uint32_t tx = threadIdx.x;
    if (tx < 64u) s_pat1[tx] = pat1[tx];
    s_shift1[tx] = shift1[tx];
    if (l2_col.kind != 0) sm2[tx] = m2[tx];
    if (tx == 0u) s_rcnt = 0u;
    __syncthreads();

    CachedVNativeSegDev kcache{};
    CachedVNativeSegDev l2cache{};

    auto flush_sbuf = [&](bool force) {
        __syncthreads();
        const uint32_t n = s_rcnt;
        __syncthreads();
        if (n == 0u || (!force && n < 256u)) return;
        if (tx == 0u) {
            if (*static_cast<const volatile uint32_t *>(surv_ovf) == 0u) {
                s_rbase = atomicAdd(surv_cnt, n);
                if (s_rbase > max_surv || n > max_surv - s_rbase) {
                    atomicExch(surv_ovf, 1u);
                    s_rbase = 0xFFFFFFFFu;
                }
            } else {
                s_rbase = 0xFFFFFFFFu;
            }
            s_rcnt = 0u;
        }
        __syncthreads();
        const uint32_t b = s_rbase;
        if (b != 0xFFFFFFFFu) {
            for (uint32_t k = tx; k < n; k += 256u) {
                surv_rids[b + k] = s_rids[k];
            }
        }
        __syncthreads();
    };

    while (true) {
        __syncthreads();
        if (tx == 0u) s_tbase = atomicAdd(tile_cursor, 2u);
        __syncthreads();
        const uint32_t t_start = s_tbase;
        if (t_start >= num_tiles) break;
        const uint32_t t_end = (t_start + 2u < num_tiles) ? (t_start + 2u) : num_tiles;

        for (uint32_t t = t_start; t < t_end; ++t) {
            const FlexTile tile = tiles[t];
            const VarcharNativeSegDesc seg = l1_vn.d_segs[tile.seg_idx];
            const bool is_ld = (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT);
            const bool use_ld_bits = (is_ld && l1_ld_hit_bits != nullptr);
            const uint8_t *packed = is_ld ? (l1_vn.d_packed + seg.packed_off) : nullptr;
            const uint32_t *idx_buf = l1_vn.d_idx + seg.idx_off;
            const uint8_t *seg_bytes = l1_vn.d_bytes + seg.bytes_off;
            const uint64_t *vwords =
                (seg.valid_kind == TQEX_VALID_BITMASK && l1_vn.d_valid_bits)
                    ? (l1_vn.d_valid_bits + (seg.valid_off >> 3u))
                    : nullptr;

            const uint32_t r_end = tile.row_off + tile.count;
            for (uint32_t base = tile.row_off; base < r_end; base += 256u) {
                const uint32_t r_loc = base + tx;
                if (r_loc < r_end) {
                    const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r_loc);
                    bool keep = true;
                    if (filter_key_nonempty && !FlexStrIsNonEmptyCachedDev(key_col, abs_r, kcache)) {
                        keep = false;
                    }
                    if (keep && !ValidityBitIsValid(seg.valid_kind, vwords, r_loc)) {
                        keep = false;
                    }
                    if (keep) {
                        uint32_t hit1 = 0u;
                        if (use_ld_bits) {
                            const uint32_t code = UnpackBitpackedU32(packed, r_loc, seg.bit_width);
                            if (code == 0u || code >= seg.num_entries) {
                                keep = false; // SQL NULL
                            } else {
                                const uint64_t pos = seg.weights_off + static_cast<uint64_t>(code);
                                hit1 = (l1_ld_hit_bits[pos >> 5u] >>
                                        static_cast<uint32_t>(pos & 31ULL)) &
                                       1u;
                            }
                        } else {
                            const uint8_t *ptr1 = nullptr;
                            uint32_t len1 = 0u;
                            if (is_ld) {
                                const uint32_t code =
                                    UnpackBitpackedU32(packed, r_loc, seg.bit_width);
                                if (code == 0u || code >= seg.num_entries) {
                                    keep = false; // SQL NULL
                                } else if (code != seg.empty_code) {
                                    const uint32_t end_off = idx_buf[code];
                                    const uint32_t prev_off = idx_buf[code - 1u];
                                    len1 = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
                                    if (len1 > 0u && end_off <= seg.bytes_len) {
                                        ptr1 = seg_bytes + (seg.bytes_len - end_off);
                                    }
                                }
                            } else if (seg.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
                                const uint32_t end_off = idx_buf[r_loc];
                                const uint32_t prev_off = (r_loc > 0u) ? idx_buf[r_loc - 1u] : 0u;
                                len1 = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
                                if (len1 > 0u && end_off <= seg.bytes_len) {
                                    ptr1 = seg_bytes + (seg.bytes_len - end_off);
                                }
                            } else {
                                const uint32_t b0 = idx_buf[r_loc];
                                const uint32_t b1 = idx_buf[r_loc + 1u];
                                len1 = (b1 >= b0) ? (b1 - b0) : 0u;
                                if (len1 > 0u && b1 <= seg.bytes_len) {
                                    ptr1 = seg_bytes + b0;
                                }
                            }
                            if (keep) {
                                hit1 = (len1 >= static_cast<uint32_t>(l1_len) && ptr1 != nullptr)
                                           ? DictContains256(ptr1, 0u, len1, s_pat1, s_shift1, l1_len)
                                           : 0u;
                            }
                        }
                        if (keep && (l1_neg ? (hit1 != 0u) : (hit1 == 0u))) {
                            keep = false;
                        }
                    }
                    if (keep && l2_col.kind != 0) {
                        const uint64_t *s2 = nullptr;
                        const uint8_t *sl2 = nullptr;
                        const VarcharNativeRowSpan sp2 =
                            ReadFlexStrRowCachedDev(l2_col, abs_r, l2cache, s2, sl2);
                        if (!VNativeSpanContainsDev(sp2, s2, sl2, sm2, l2_len, l2_neg)) {
                            keep = false;
                        }
                    }
                    if (keep) {
                        const uint32_t pos = atomicAdd(&s_rcnt, 1u);
                        s_rids[pos] = static_cast<uint32_t>(abs_r);
                    }
                }
                flush_sbuf(false);
            }
        }
    }
    flush_sbuf(true);
}

// Segment-tiled native filter for FSST l1_col segments:
// - UseFast16 (l1_len <= 16): precomputed 2.25 KB SMEM DFA + 4-byte aligned s_fast[256] skip
// - General (l1_len > 16): SMEM-cached s_sym/s_slen Shift-And
template <bool UseFast16>
__launch_bounds__(256)
__global__ void FlexContainsFilterNativeFsstKernel(
    VNativeColView l1_vn, const FlexTile *__restrict__ tiles, uint32_t num_tiles,
    FlexStrColDev key_col, int filter_key_nonempty,
    const uint64_t *__restrict__ m1, int l1_len, int l1_neg,
    FlexStrColDev l2_col, const uint64_t *__restrict__ m2, int l2_len, int l2_neg,
    uint32_t *__restrict__ surv_rids, uint32_t max_surv,
    uint32_t *__restrict__ surv_cnt, uint32_t *__restrict__ surv_ovf,
    uint32_t *__restrict__ tile_cursor) {
    __shared__ uint64_t s_packed[UseFast16 ? 256 : 1];
    __shared__ uint32_t s_cmask32[UseFast16 ? 256 : 1];
    __shared__ uint8_t s_fast[UseFast16 ? 256 : 1];
    __shared__ uint64_t s_sym[UseFast16 ? 1 : 256];
    __shared__ uint8_t s_slen[UseFast16 ? 1 : 256];
    __shared__ uint64_t sm1[UseFast16 ? 1 : 256];
    __shared__ uint64_t sm2[256];
    __shared__ uint32_t s_tbase;

    const uint32_t tx = threadIdx.x;
    if constexpr (UseFast16) {
        s_cmask32[tx] = static_cast<uint32_t>(m1[tx] & 0xFFFFULL);
    } else {
        sm1[tx] = m1[tx];
    }
    if (l2_col.kind != 0) sm2[tx] = m2[tx];
    __syncthreads();

    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    const uint32_t accept = 1u << static_cast<uint32_t>(l1_len - 1);
    CachedVNativeSegDev kcache{};
    CachedVNativeSegDev l2cache{};
    uint32_t rbuf[4];
    uint32_t rcnt = 0u;
    auto flush_rbuf = [&]() {
        if (rcnt == 0u) return;
        const uint32_t pos = atomicAdd(surv_cnt, rcnt);
        if (pos <= max_surv && rcnt <= max_surv - pos) {
            for (uint32_t k = 0u; k < rcnt; ++k) surv_rids[pos + k] = rbuf[k];
        } else {
            atomicExch(surv_ovf, 1u);
        }
        rcnt = 0u;
    };

    while (true) {
        __syncthreads();
        if (tx == 0u) s_tbase = atomicAdd(tile_cursor, 2u);
        __syncthreads();
        const uint32_t t_start = s_tbase;
        if (t_start >= num_tiles) break;
        const uint32_t t_end = (t_start + 2u < num_tiles) ? (t_start + 2u) : num_tiles;

        for (uint32_t t = t_start; t < t_end; ++t) {
            const FlexTile tile = tiles[t];
            const VarcharNativeSegDesc seg = l1_vn.d_segs[tile.seg_idx];
            if (seg.has_symtable && seg.fsst_seg_id != cached_fsst_id) {
                __syncthreads();
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                const uint64_t sw = l1_vn.d_fsst_syms[fbase + tx];
                const uint8_t sl = l1_vn.d_fsst_slens[fbase + tx];
                if constexpr (UseFast16) {
                    if (sl == 0u) {
                        s_packed[tx] = static_cast<uint64_t>(0xFFFFu) << 16u;
                        s_fast[tx] = (tx == 255u) ? 1u : 0u;
                    } else {
                        uint64_t A = 0ULL, B = 0ULL, H = 0ULL;
                        uint32_t sh = 0u;
                        FsstBuildShiftAndSymEntry(sw, static_cast<uint32_t>(sl), m1, l1_len, A, B,
                                                  H, sh);
                        s_packed[tx] = (B & 0xFFFFULL) | ((A & 0xFFFFULL) << 16u) |
                                       ((H & 0xFFFFULL) << 32u) |
                                       ((static_cast<uint64_t>(sl) & 0xFULL) << 48u) |
                                       (sh ? (1ULL << 52u) : 0ULL);
                        s_fast[tx] = (tx == 255u || sh != 0u || (B & 0xFFFFULL) != 0ULL) ? 1u : 0u;
                    }
                } else {
                    s_sym[tx] = sw;
                    s_slen[tx] = sl;
                }
                cached_fsst_id = seg.fsst_seg_id;
                __syncthreads();
            }

            const uint8_t *seg_bytes = l1_vn.d_bytes + seg.bytes_off;
            const uint32_t *coffs = l1_vn.d_fsst_coffs + seg.fsst_row_off;
            const uint32_t *clens = l1_vn.d_fsst_clens + seg.fsst_row_off;
            const uint64_t *vwords =
                (seg.valid_kind == TQEX_VALID_BITMASK && l1_vn.d_valid_bits)
                    ? (l1_vn.d_valid_bits + (seg.valid_off >> 3u))
                    : nullptr;

            const uint32_t r_end = tile.row_off + tile.count;
            for (uint32_t r_loc = tile.row_off + tx; r_loc < r_end; r_loc += 256u) {
                const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r_loc);
                if (filter_key_nonempty && !FlexStrIsNonEmptyCachedDev(key_col, abs_r, kcache)) {
                    continue;
                }
                if (!ValidityBitIsValid(seg.valid_kind, vwords, r_loc)) continue;

                uint32_t hit1 = 0u;
                if (seg.has_symtable) {
                    const uint32_t cl = clens[r_loc];
                    if (cl > 0u) {
                        const uint32_t co = coffs[r_loc];
                        if constexpr (UseFast16) {
                            const uint8_t *p = seg_bytes + co;
                            uint32_t state = 0u;
                            uint32_t i = 0u;
                            while (i < cl) {
                                if (state == 0u) {
                                    while (i < cl &&
                                           ((reinterpret_cast<uintptr_t>(p + i) & 3u) != 0u)) {
                                        if (s_fast[p[i]] != 0u) break;
                                        ++i;
                                    }
                                    if (((reinterpret_cast<uintptr_t>(p + i) & 3u) == 0u)) {
                                        while (i + 4u <= cl) {
                                            const uint32_t w4 =
                                                *reinterpret_cast<const uint32_t *>(p + i);
                                            if ((s_fast[w4 & 0xFFu] |
                                                 s_fast[(w4 >> 8u) & 0xFFu] |
                                                 s_fast[(w4 >> 16u) & 0xFFu] |
                                                 s_fast[w4 >> 24u]) == 0u) {
                                                i += 4u;
                                            } else {
                                                break;
                                            }
                                        }
                                    }
                                    while (i < cl && s_fast[p[i]] == 0u) ++i;
                                    if (i >= cl) break;
                                }
                                const uint8_t c = p[i];
                                if (c == 255u) {
                                    if (i + 1u < cl) {
                                        state = ((state << 1u) | 1u) & s_cmask32[p[i + 1u]];
                                        if ((state & accept) != 0u) {
                                            hit1 = 1u;
                                            break;
                                        }
                                    }
                                    i += 2u;
                                } else {
                                    const uint64_t ent = s_packed[c];
                                    const uint32_t hi = static_cast<uint32_t>(ent >> 32u);
                                    if (((hi & (1u << 20u)) | (state & (hi & 0xFFFFu))) != 0u) {
                                        hit1 = 1u;
                                        break;
                                    }
                                    const uint32_t lo = static_cast<uint32_t>(ent);
                                    state = ((state << ((hi >> 16u) & 0xFu)) & (lo >> 16u)) |
                                            (lo & 0xFFFFu);
                                    i += 1u;
                                }
                            }
                        } else {
                            hit1 = FsstContainsRegOnly(seg_bytes + co, 0u, cl, s_sym, s_slen, sm1,
                                                       l1_len);
                        }
                    }
                }
                if (l1_neg ? (hit1 != 0u) : (hit1 == 0u)) continue;

                if (l2_col.kind != 0) {
                    const uint64_t *s2 = nullptr;
                    const uint8_t *sl2 = nullptr;
                    const VarcharNativeRowSpan sp2 =
                        ReadFlexStrRowCachedDev(l2_col, abs_r, l2cache, s2, sl2);
                    if (!VNativeSpanContainsDev(sp2, s2, sl2, sm2, l2_len, l2_neg)) continue;
                }

                rbuf[rcnt++] = static_cast<uint32_t>(abs_r);
                if (rcnt == 4u) flush_rbuf();
            }
        }
    }
    flush_rbuf();
}

__launch_bounds__(256)
__global__ void FlexContainsScatterWinSlotsKernel(const uint32_t *__restrict__ win_slots,
                                                  uint32_t take,
                                                  uint16_t *__restrict__ slot_to_win) {
    const uint32_t tx = blockIdx.x * 256u + threadIdx.x;
    if (tx < take) {
        slot_to_win[win_slots[tx]] = static_cast<uint16_t>(tx);
    }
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
                                     std::vector<bool> &out_nulls,
                                     uint8_t *scratch_dev = nullptr, size_t scratch_cap = 0u,
                                     uint8_t *h_meta = nullptr, size_t h_meta_cap = 0u) {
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
    uint8_t *base_ptr = nullptr;
    size_t avail_bytes = 0u;
    if (scratch_dev && scratch_cap >= bytes) {
        base_ptr = scratch_dev;
        avail_bytes = scratch_cap;
    } else {
        if (hipMalloc(&buf.ptr, bytes) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        base_ptr = static_cast<uint8_t *>(buf.ptr);
        avail_bytes = bytes;
    }
    BumpAlloc ba(base_ptr, avail_bytes);
    FlexMinPair *d_p0 = ba.Alloc<FlexMinPair>(max_pairs);
    FlexMinPair *d_p1 = ba.Alloc<FlexMinPair>(max_pairs);
    uint64_t *d_mk0 = ba.Alloc<uint64_t>(take);
    uint64_t *d_mk1 = ba.Alloc<uint64_t>(take);
    uint32_t *d_done = ba.Alloc<uint32_t>(take);
    uint32_t *d_cnt = ba.Alloc<uint32_t>(1u);
    if (!d_p0 || !d_p1 || !d_mk0 || !d_mk1 || !d_done || !d_cnt) return false;
    uint8_t *rem_dev = ba.cur;
    const size_t rem_cap = static_cast<size_t>((base_ptr + avail_bytes) - ba.cur);

    if (hipMemsetAsync(d_mk0, 0xFF, size_t(take) * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_done, 0xFF, size_t(take) * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return false;
    }
    const unsigned sgrid = std::min<unsigned>(4096u, (surv_cnt + 255u) / 256u);
    FlexMinCollectWinPairsKernel<<<sgrid, 256, 0, stream>>>(
        d_surv_rids, d_surv_slot, surv_cnt, d_slot_to_win, mcol, d_p0, max_pairs, d_cnt, d_mk0);
    uint32_t cur_cnt = 0u;
    uint32_t *h_cnt_p = (h_meta && h_meta_cap >= 64u) ? reinterpret_cast<uint32_t *>(h_meta) : &cur_cnt;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_cnt_p, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    cur_cnt = *h_cnt_p;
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
        uint32_t *h_ncnt_p =
            (h_meta && h_meta_cap >= 64u) ? reinterpret_cast<uint32_t *>(h_meta) : &next_cnt;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_ncnt_p, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        std::swap(cur_p, nxt_p);
        std::swap(cur_mk, nxt_mk);
        cur_cnt = *h_ncnt_p;
        byte_off += 7u;
        if (cur_cnt <= 4096u && round >= 2) break;
    }

    std::vector<uint32_t> h_done(take, UINT32_MAX);
    const size_t done_bytes = size_t(take) * sizeof(uint32_t);
    if (h_meta && h_meta_cap >= done_bytes) {
        if (hipMemcpyAsync(h_meta, d_done, done_bytes, hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        std::memcpy(h_done.data(), h_meta, done_bytes);
    } else if (hipMemcpyAsync(h_done.data(), d_done, done_bytes, hipMemcpyDeviceToHost, stream) !=
                   hipSuccess ||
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
        if (!FetchFlexStringsByRowIds(mcol, done_rids, stream, dstrs, dnulls, rem_dev, rem_cap,
                                      h_meta, h_meta_cap)) {
            return false;
        }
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
        const size_t rem_b = size_t(fetch_cnt) * sizeof(FlexMinPair);
        if (h_meta && h_meta_cap >= rem_b) {
            if (hipMemcpyAsync(h_meta, cur_p, rem_b, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            std::memcpy(rem.data(), h_meta, rem_b);
        } else if (hipMemcpyAsync(rem.data(), cur_p, rem_b, hipMemcpyDeviceToHost, stream) !=
                       hipSuccess ||
                   hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        std::vector<uint32_t> rem_rids(fetch_cnt);
        for (uint32_t i = 0u; i < fetch_cnt; ++i) rem_rids[i] = rem[i].row_id;
        std::vector<std::vector<uint8_t>> rstrs;
        std::vector<bool> rnulls;
        if (!FetchFlexStringsByRowIds(mcol, rem_rids, stream, rstrs, rnulls, base_ptr, avail_bytes,
                                      h_meta, h_meta_cap)) {
            return false;
        }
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

static inline void BuildBoyerMooreShift256Local(const uint8_t *pat, uint32_t pat_len,
                                                 uint8_t shift[256]) {
    const uint8_t def_s = static_cast<uint8_t>(std::min<uint32_t>(pat_len, 255u));
    std::memset(shift, def_s, 256u);
    if (pat_len > 1u) {
        for (uint32_t i = 0u; i + 1u < pat_len; ++i) {
            shift[pat[i]] = static_cast<uint8_t>(pat_len - 1u - i);
        }
    }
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

    const bool use_native_l1_filter =
        (l1_dev.kind == 1 && e_l1->vnative != nullptr && e_l1->vnative->num_segs > 0u);
    std::vector<FlexTile> l1_fd_tiles, l1_fsst_tiles;
    std::vector<NativeDictEntryTile> l1_de_tiles;
    bool use_l1_ld_premark = false;
    uint32_t l1_hit_words = 0u;
    if (use_native_l1_filter) {
        const GpuVarcharNativeCompCol &l1_col = *e_l1->vnative;
        l1_fd_tiles.reserve(l1_col.num_segs * 2u);
        l1_fsst_tiles.reserve(l1_col.num_segs * 2u);
        uint64_t l1_ld_rows = 0ULL;
        for (uint32_t s = 0u; s < l1_col.num_segs; ++s) {
            const auto &seg = l1_col.h_segs[s];
            if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) l1_ld_rows += seg.row_count;
            auto &dst = (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? l1_fsst_tiles : l1_fd_tiles;
            for (uint32_t off = 0u; off < seg.row_count; off += 16384u) {
                dst.push_back({s, off, std::min<uint32_t>(16384u, seg.row_count - off)});
            }
        }
        if (!spec->filter_key_nonempty && l1_col.total_local_entries > 0ULL &&
            l1_col.total_local_entries <= 64000000ULL &&
            l1_ld_rows >= l1_col.total_local_entries * 2ULL) {
            for (uint32_t s = 0u; s < l1_col.num_segs; ++s) {
                const auto &seg = l1_col.h_segs[s];
                if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT && seg.num_entries > 1u) {
                    const uint32_t n_ent = seg.num_entries - 1u;
                    for (uint32_t off = 0u; off < n_ent; off += 4096u) {
                        l1_de_tiles.push_back(
                            {s, 1u + off, std::min<uint32_t>(4096u, n_ent - off)});
                    }
                }
            }
            if (!l1_de_tiles.empty()) {
                use_l1_ld_premark = true;
                l1_hit_words = static_cast<uint32_t>((l1_col.total_local_entries + 31ULL) / 32ULL);
            }
        }
    }

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u);
    if (!sc) return 1;

    const uint32_t max_surv = 8u << 20;
    const uint32_t max_gcap = (spec->row_count >= 10000000ULL) ? (1u << 21) : (1u << 19);
    const uint32_t max_dcap = dist_col ? (1u << 23) : 0u;
    const size_t tile_bytes =
        Align256(l1_fd_tiles.size() * sizeof(FlexTile)) +
        Align256(l1_fsst_tiles.size() * sizeof(FlexTile)) +
        (use_l1_ld_premark ? (Align256(l1_de_tiles.size() * sizeof(NativeDictEntryTile)) +
                              Align256(size_t(l1_hit_words) * sizeof(uint32_t)))
                           : 0u);
    const size_t filter_need =
        Align256(size_t(max_surv) * sizeof(uint32_t)) + tile_bytes + 65536u;
    const size_t group_need =
        Align256(size_t(max_surv) * sizeof(uint32_t)) * 2u +
        Align256(size_t(max_gcap) * sizeof(FlexGroupSlot)) +
        Align256(size_t(max_gcap) * sizeof(uint16_t)) +
        (dist_col ? (Align256(size_t(max_gcap) * sizeof(uint64_t)) +
                     Align256(size_t(max_dcap) * sizeof(uint64_t)))
                  : 0u) +
        Align256(size_t(kGroupedAggMaxCands) * sizeof(FlexContainsCand)) + 65536u;
    if (!sc.Ensure(std::max(filter_need, group_need))) return 1;
    hipStream_t stream = sc.stream();

    // Stage 1: Filter & compact surviving row_ids at start of sc.d_base() (d_surv_rids stays pinned!).
    BumpAlloc baf(sc.d_base(), sc.d_cap());
    uint32_t *d_surv_rids = baf.Alloc<uint32_t>(max_surv);
    uint8_t *after_rids_ptr = baf.cur;
    uint64_t *d_m1 = baf.Alloc<uint64_t>(256u);
    uint64_t *d_m2 = baf.Alloc<uint64_t>(256u);
    uint8_t *d_pat1 = baf.Alloc<uint8_t>(64u);
    uint8_t *d_shift1 = baf.Alloc<uint8_t>(256u);
    uint32_t *d_tcur = baf.Alloc<uint32_t>(2u);
    uint32_t *d_fmeta = baf.Alloc<uint32_t>(2u); // [0]=surv_cnt, [1]=surv_ovf
    FlexTile *d_fd_tiles =
        !l1_fd_tiles.empty() ? baf.Alloc<FlexTile>(l1_fd_tiles.size()) : nullptr;
    FlexTile *d_fsst_tiles =
        !l1_fsst_tiles.empty() ? baf.Alloc<FlexTile>(l1_fsst_tiles.size()) : nullptr;
    NativeDictEntryTile *d_l1_de_tiles =
        use_l1_ld_premark ? baf.Alloc<NativeDictEntryTile>(l1_de_tiles.size()) : nullptr;
    uint32_t *d_l1_hit_bits = use_l1_ld_premark ? baf.Alloc<uint32_t>(l1_hit_words) : nullptr;
    if (!d_surv_rids || !d_m1 || !d_m2 || !d_pat1 || !d_shift1 || !d_tcur || !d_fmeta ||
        (use_l1_ld_premark && (!d_l1_de_tiles || !d_l1_hit_bits))) {
        return 1;
    }

    uint64_t *h_m1_p = reinterpret_cast<uint64_t *>(sc.h_meta());
    uint64_t *h_m2_p = reinterpret_cast<uint64_t *>(sc.h_meta() + 2048u);
    uint8_t *h_pat1_p = sc.h_meta() + 4096u;
    uint8_t *h_shift1_p = sc.h_meta() + 4352u;
    std::memset(h_m1_p, 0, 256u * sizeof(uint64_t));
    BuildShiftAndMask64(spec->like1_lit, spec->like1_len, false, h_m1_p);
    if (e_l2) {
        std::memset(h_m2_p, 0, 256u * sizeof(uint64_t));
        BuildShiftAndMask64(spec->like2_lit, spec->like2_len, false, h_m2_p);
    }
    std::memset(h_pat1_p, 0, 64u);
    std::memcpy(h_pat1_p, spec->like1_lit, spec->like1_len);
    BuildBoyerMooreShift256Local(spec->like1_lit, spec->like1_len, h_shift1_p);

    if (hipMemcpyAsync(d_m1, h_m1_p, 256u * sizeof(uint64_t), hipMemcpyHostToDevice, stream) !=
            hipSuccess ||
        (e_l2 && hipMemcpyAsync(d_m2, h_m2_p, 256u * sizeof(uint64_t), hipMemcpyHostToDevice,
                                stream) != hipSuccess) ||
        hipMemcpyAsync(d_pat1, h_pat1_p, 64u, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_shift1, h_shift1_p, 256u, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_tcur, 0, 2u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_fmeta, 0, 2u * sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    size_t pinned_tile_off = 4608u;
    auto copy_tiles_pinned = [&](FlexTile *dst, const std::vector<FlexTile> &src) -> bool {
        if (src.empty()) return true;
        const size_t nb = src.size() * sizeof(FlexTile);
        if (sc.h_meta_cap() >= pinned_tile_off + nb) {
            std::memcpy(sc.h_meta() + pinned_tile_off, src.data(), nb);
            const hipError_t e =
                hipMemcpyAsync(dst, sc.h_meta() + pinned_tile_off, nb, hipMemcpyHostToDevice, stream);
            pinned_tile_off += Align256(nb);
            return e == hipSuccess;
        }
        return hipMemcpyAsync(dst, src.data(), nb, hipMemcpyHostToDevice, stream) == hipSuccess;
    };

    if (use_native_l1_filter) {
        if (use_l1_ld_premark) {
            if (hipMemsetAsync(d_l1_hit_bits, 0, size_t(l1_hit_words) * sizeof(uint32_t), stream) !=
                    hipSuccess ||
                hipMemcpyAsync(d_l1_de_tiles, l1_de_tiles.data(),
                               l1_de_tiles.size() * sizeof(NativeDictEntryTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const unsigned dg =
                std::min<unsigned>(1024u, static_cast<unsigned>(l1_de_tiles.size()));
            FlexContainsMarkLocalDictKernel<<<dg, 256, 0, stream>>>(
                l1_dev.vn, d_l1_de_tiles, static_cast<uint32_t>(l1_de_tiles.size()), d_pat1,
                d_shift1, static_cast<int>(spec->like1_len), d_l1_hit_bits);
        }
        if (!l1_fd_tiles.empty()) {
            if (!copy_tiles_pinned(d_fd_tiles, l1_fd_tiles)) return -1;
            const unsigned g =
                std::min<unsigned>(1024u, static_cast<unsigned>(l1_fd_tiles.size()));
            FlexContainsFilterNativeFlatDictKernel<<<g, 256, 0, stream>>>(
                l1_dev.vn, d_fd_tiles, static_cast<uint32_t>(l1_fd_tiles.size()), key_dev,
                spec->filter_key_nonempty ? 1 : 0, d_pat1, d_shift1,
                static_cast<int>(spec->like1_len), spec->like1_negate ? 1 : 0,
                use_l1_ld_premark ? d_l1_hit_bits : nullptr, l2_dev, d_m2,
                e_l2 ? static_cast<int>(spec->like2_len) : 0, spec->like2_negate ? 1 : 0,
                d_surv_rids, max_surv, d_fmeta, d_fmeta + 1, d_tcur + 0);
        }
        if (!l1_fsst_tiles.empty()) {
            if (!copy_tiles_pinned(d_fsst_tiles, l1_fsst_tiles)) return -1;
            const unsigned g =
                std::min<unsigned>(1024u, static_cast<unsigned>(l1_fsst_tiles.size()));
            if (spec->like1_len <= 16u) {
                FlexContainsFilterNativeFsstKernel<true><<<g, 256, 0, stream>>>(
                    l1_dev.vn, d_fsst_tiles, static_cast<uint32_t>(l1_fsst_tiles.size()), key_dev,
                    spec->filter_key_nonempty ? 1 : 0, d_m1, static_cast<int>(spec->like1_len),
                    spec->like1_negate ? 1 : 0, l2_dev, d_m2,
                    e_l2 ? static_cast<int>(spec->like2_len) : 0, spec->like2_negate ? 1 : 0,
                    d_surv_rids, max_surv, d_fmeta, d_fmeta + 1, d_tcur + 1);
            } else {
                FlexContainsFilterNativeFsstKernel<false><<<g, 256, 0, stream>>>(
                    l1_dev.vn, d_fsst_tiles, static_cast<uint32_t>(l1_fsst_tiles.size()), key_dev,
                    spec->filter_key_nonempty ? 1 : 0, d_m1, static_cast<int>(spec->like1_len),
                    spec->like1_negate ? 1 : 0, l2_dev, d_m2,
                    e_l2 ? static_cast<int>(spec->like2_len) : 0, spec->like2_negate ? 1 : 0,
                    d_surv_rids, max_surv, d_fmeta, d_fmeta + 1, d_tcur + 1);
            }
        }
    } else {
        const unsigned fgrid =
            static_cast<unsigned>(std::min<uint64_t>((spec->row_count + 255ULL) / 256ULL, 4096ULL));
        FlexContainsFilterKernel<<<fgrid, 256, 0, stream>>>(
            spec->row_count, key_dev, spec->filter_key_nonempty ? 1 : 0, l1_dev, d_m1,
            static_cast<int>(spec->like1_len), spec->like1_negate ? 1 : 0, l2_dev, d_m2,
            e_l2 ? static_cast<int>(spec->like2_len) : 0, spec->like2_negate ? 1 : 0, d_surv_rids,
            max_surv, d_fmeta, d_fmeta + 1);
    }

    uint32_t *h_fmeta = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_fmeta, d_fmeta, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_fmeta[1] != 0u) return 1;
    const uint32_t surv_cnt = h_fmeta[0];
    if (surv_cnt == 0u) return 0;

    // Stage 2: Size hash tables dynamically from exact surv_cnt (64 KiB vs 112 MiB memset!).
    uint32_t gcap = 1u << 12;
    while (gcap < max_gcap && uint64_t(gcap) < uint64_t(surv_cnt) * 4ULL) gcap <<= 1u;
    uint32_t dcap = 0u;
    if (dist_col) {
        dcap = 1u << 12;
        while (dcap < max_dcap && uint64_t(dcap) < uint64_t(surv_cnt) * 4ULL) dcap <<= 1u;
    }

    BumpAlloc ba(after_rids_ptr, static_cast<size_t>((sc.d_base() + sc.d_cap()) - after_rids_ptr));
    uint32_t *d_surv_slot = ba.Alloc<uint32_t>(surv_cnt);
    uint16_t *d_slot_to_win = ba.Alloc<uint16_t>(gcap);
    uint8_t *after_win_ptr = ba.cur;
    FlexGroupSlot *d_gt = ba.Alloc<FlexGroupSlot>(gcap);
    uint64_t *d_gdist = dist_col ? ba.Alloc<uint64_t>(gcap) : nullptr;
    uint64_t *d_dt = dist_col ? ba.Alloc<uint64_t>(dcap) : nullptr;
    FlexContainsCand *d_cands = ba.Alloc<FlexContainsCand>(kGroupedAggMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
    uint32_t *d_meta = ba.Alloc<uint32_t>(2u); // [0]=retry, [1]=cand_cnt
    if (!d_surv_slot || !d_slot_to_win || !d_gt || !d_cands || !d_hist || !d_meta ||
        (dist_col && (!d_gdist || !d_dt))) {
        return 1;
    }

    if (hipMemsetAsync(d_gt, 0, size_t(gcap) * sizeof(FlexGroupSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_meta, 0, 2u * sizeof(uint32_t), stream) != hipSuccess ||
        (dist_col && (hipMemsetAsync(d_gdist, 0, size_t(gcap) * sizeof(uint64_t), stream) !=
                          hipSuccess ||
                      hipMemsetAsync(d_dt, 0, size_t(dcap) * sizeof(uint64_t), stream) !=
                          hipSuccess))) {
        return -1;
    }

    const unsigned sgrid = std::min<unsigned>(4096u, (surv_cnt + 255u) / 256u);
    FlexContainsGroupKernel<<<sgrid, 256, 0, stream>>>(
        key_dev, d_surv_rids, surv_cnt, d_gt, gcap - 1u, d_surv_slot, d_meta + 0);
    if (dist_col) {
        const DevFixedCol dev_d = MakeDevFixed(dist_col, RES_TR_IDENTITY);
        FlexContainsDistKernel<<<sgrid, 256, 0, stream>>>(
            d_surv_rids, d_surv_slot, surv_cnt, dev_d, d_dt, dcap - 1u, d_gdist, d_meta + 0);
    }

    const unsigned hgrid = std::min<unsigned>(2048u, (gcap + 255u) / 256u);
    FlexGroupHistKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, 1ULL, d_hist);

    uint32_t *h_hist_p = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist_p, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_retry_p, d_meta + 0, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (*h_retry_p != 0u) return 1;
    uint32_t h_hist[64];
    std::memcpy(h_hist, h_hist_p, sizeof(h_hist));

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
            if (hipMemsetAsync(d_meta + 1, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            FlexGroupCountGeKernel<<<hgrid, 256, 0, stream>>>(d_gt, gcap, mid, d_meta + 1);
            uint32_t *h_ge_p = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ge_p, d_meta + 1, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            if (*h_ge_p >= window) {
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

    if (hipMemsetAsync(d_meta + 1, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
    FlexContainsCollectKernel<<<hgrid, 256, 0, stream>>>(
        d_gt, d_gdist, gcap, min_thresh, d_cands, d_meta + 1);
    uint32_t *h_cc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_cc_p, d_meta + 1, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint32_t cand_cnt = *h_cc_p;
    if (cand_cnt == 0u) return 0;
    if (cand_cnt > kGroupedAggMaxCands) return 1;

    std::vector<FlexContainsCand> cands(cand_cnt);
    const size_t cbytes = size_t(cand_cnt) * sizeof(FlexContainsCand);
    if (cbytes <= sc.h_meta_cap()) {
        if (hipMemcpyAsync(sc.h_meta(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        std::memcpy(cands.data(), sc.h_meta(), cbytes);
    } else if (hipMemcpyAsync(cands.data(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) !=
                   hipSuccess ||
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

    const size_t rem_win_cap = static_cast<size_t>((sc.d_base() + sc.d_cap()) - after_win_ptr);
    std::vector<uint32_t> krids(fetch_n);
    for (uint32_t i = 0u; i < fetch_n; ++i) krids[i] = cands[i].row_id;
    std::vector<std::vector<uint8_t>> kstrs;
    std::vector<bool> knulls;
    if (!FetchFlexStringsByRowIds(key_dev, krids, stream, kstrs, knulls, after_win_ptr, rem_win_cap,
                                  sc.h_meta(), sc.h_meta_cap())) {
        return -1;
    }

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
        BumpAlloc baw(after_win_ptr, rem_win_cap);
        uint32_t *d_wslots = baw.Alloc<uint32_t>(take);
        if (!d_wslots) return 1;
        uint32_t *h_wslots = reinterpret_cast<uint32_t *>(sc.h_meta());
        for (unsigned w = 0u; w < take; ++w) {
            h_wslots[w] = cands[order[w]].slot;
        }
        if (hipMemcpyAsync(d_wslots, h_wslots, size_t(take) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const unsigned wblks = (take + 255u) / 256u;
        FlexContainsScatterWinSlotsKernel<<<wblks, 256, 0, stream>>>(d_wslots, take, d_slot_to_win);
        if (e_m0 && !ComputeFlexMinForWinners(m0_dev, d_surv_rids, d_surv_slot, surv_cnt,
                                              d_slot_to_win, take, stream, m0strs, m0nulls,
                                              after_win_ptr, rem_win_cap, sc.h_meta(),
                                              sc.h_meta_cap())) {
            return -1;
        }
        if (e_m1 && !ComputeFlexMinForWinners(m1_dev, d_surv_rids, d_surv_slot, surv_cnt,
                                              d_slot_to_win, take, stream, m1strs, m1nulls,
                                              after_win_ptr, rem_win_cap, sc.h_meta(),
                                              sc.h_meta_cap())) {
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

    const ColKey skey{table_hash, row_count, str_col_idx, 0u};
    auto es = Store().Find(skey);
    if (!es) return 1;

    std::shared_ptr<GpuColEntry> ef[2];
    std::shared_ptr<GpuFixedCol> ff[2];
    DevFixedCol dev_c[2]{};
    uint64_t eff_span[2]{0ULL, 0ULL};
    for (uint32_t k = 0u; k < num_int_keys; ++k) {
        const ColKey ikey{table_hash, row_count, int_col_idx[k], 0u};
        ef[k] = Store().Find(ikey);
        ff[k] = ResolveFixedColView(ikey, ef[k], nullptr);
        if (!ff[k] || !ff[k]->d_data) return 1;
        dev_c[k] = MakeDevFixed(ff[k].get(), int_transform[k]);
        if (ff[k]->max_val >= ff[k]->min_val) {
            const uint64_t udiff = static_cast<uint64_t>(ff[k]->max_val) -
                                   static_cast<uint64_t>(ff[k]->min_val);
            if (int_transform[k] == RES_TR_EXTRACT_MINUTE_US) {
                eff_span[k] = 60ULL;
            } else if (int_transform[k] == RES_TR_DATE_TRUNC_SECOND_US) {
                eff_span[k] = (udiff / 1000000ULL) + 1ULL;
            } else if (int_transform[k] == RES_TR_DATE_TRUNC_MINUTE_US) {
                eff_span[k] = (udiff / 60000000ULL) + 1ULL;
            } else if (int_transform[k] == RES_TR_DATE_TRUNC_HOUR_US) {
                eff_span[k] = (udiff / 3600000000ULL) + 1ULL;
            } else if (int_transform[k] == RES_TR_DATE_TRUNC_DAY_DAYS) {
                eff_span[k] = (udiff / 86400000000ULL) + 1ULL;
            } else {
                eff_span[k] = (udiff == UINT64_MAX) ? UINT64_MAX : (udiff + 1ULL);
            }
        }
    }

    if (es->layout == COL_VARCHAR_NATIVE_COMP && es->vnative) {
        return RunCompositeStrCountTopNNative(skey, es, filter_str_nonempty, num_int_keys, dev_c,
                                              eff_span, unordered_limit, window, emit, user_ctx);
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

    const auto comp_lane = (unordered_limit != 0 && window <= 64u)
                               ? tqex_arena_pool::ExecLane::FAST
                               : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(comp_lane, 0u);
    if (!sc) return 1;

    // ------------------------------------------------------------------------
    // FAST PATH 1: Unordered LIMIT (2-pass exact)
    // ------------------------------------------------------------------------
    if (unordered_limit != 0 && window <= 64u) {
        const size_t need_ul = Align256(64u * sizeof(CompKey)) +
                               Align256(64u * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need_ul)) return 1;
        hipStream_t stream = sc.stream();
        BumpAlloc ba(sc.d_base(), sc.d_cap());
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
        uint32_t *h_num_t = reinterpret_cast<uint32_t *>(sc.h_meta());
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
            CompKey *h_targets = reinterpret_cast<CompKey *>(sc.h_meta());
            uint64_t *h_tcounts = reinterpret_cast<uint64_t *>(sc.h_meta() + Align256(64u * sizeof(CompKey)));
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_targets, d_targets, size_t(window) * sizeof(CompKey),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_tcounts, d_tcounts, size_t(window) * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;

            // Copy out before FetchDictStringsBatch uses sc.h_meta()!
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
                if (int_transform[k] == RES_TR_DATE_TRUNC_SECOND_US) {
                    span = (span / 1000000ULL) + 1ULL;
                } else if (int_transform[k] == RES_TR_DATE_TRUNC_MINUTE_US) {
                    span = (span / 60000000ULL) + 1ULL;
                } else if (int_transform[k] == RES_TR_DATE_TRUNC_HOUR_US) {
                    span = (span / 3600000000ULL) + 1ULL;
                } else if (int_transform[k] == RES_TR_DATE_TRUNC_DAY_DAYS) {
                    span = (span / 86400000000ULL) + 1ULL;
                }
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
                hipStream_t stream = sc.stream();
                // Pre-allocate once so sc.d_base() never reallocates and invalidates d_sketch!
                BumpAlloc ba(sc.d_base(), sc.d_cap());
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

                    uint32_t *h_bc = reinterpret_cast<uint32_t *>(sc.h_meta());
                    uint64_t *h_br = reinterpret_cast<uint64_t *>(
                        sc.h_meta() + Align256(size_t(kCompSketchHistBins) * sizeof(uint32_t)));
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(h_bc, d_bin_cnt,
                                       size_t(kCompSketchHistBins) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(h_br, d_bin_rows,
                                       size_t(kCompSketchHistBins) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess)
                        return -1;

                    // Copy out of sc.h_meta() before subsequent D2H calls reuse it!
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

                            uint32_t *h_shist_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                            uint32_t *h_ge_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
                            uint32_t *h_rt_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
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
                                    uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta());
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
                                uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta());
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
                                if (cbytes <= sc.h_meta_cap()) {
                                    if (hipMemcpyAsync(sc.h_meta(), d_cands, cbytes,
                                                       hipMemcpyDeviceToHost, stream) !=
                                            hipSuccess ||
                                        hipStreamSynchronize(stream) != hipSuccess)
                                        return -1;
                                    std::memcpy(cands.data(), sc.h_meta(), cbytes);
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
                                    uint32_t *h_wn = reinterpret_cast<uint32_t *>(sc.h_meta());
                                    if (hipGetLastError() != hipSuccess ||
                                        hipMemcpyAsync(h_wn, d_cand_cnt, sizeof(uint32_t),
                                                       hipMemcpyDeviceToHost, stream) !=
                                            hipSuccess ||
                                        hipStreamSynchronize(stream) != hipSuccess)
                                        return -1;
                                    const uint32_t wcnt = *h_wn;
                                    if (wcnt >= window && wcnt <= kGroupedAggMaxCands &&
                                        size_t(wcnt) * sizeof(uint32_t) <= sc.h_meta_cap()) {
                                        uint32_t *h_wc = reinterpret_cast<uint32_t *>(sc.h_meta());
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

            hipStream_t stream = sc.stream();
            const uint32_t pgrid =
                static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));
            BumpAlloc ba(sc.d_base(), sc.d_cap());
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
            uint32_t *h_phist = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint32_t *h_pretry = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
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
                uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta());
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
            uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta());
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
            if (cbytes <= sc.h_meta_cap()) {
                if (hipMemcpyAsync(sc.h_meta(), d_pcands, cbytes, hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
                std::memcpy(cands.data(), sc.h_meta(), cbytes);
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

    hipStream_t stream = sc.stream();
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((M + 255ULL) / 256ULL, 4096ULL));
    uint32_t *d_bloomB = nullptr;
    CompCntSlot *d_table = nullptr;
    CompCntCand *d_cands = nullptr;
    uint32_t *d_hist = nullptr;
    uint32_t *d_retry = nullptr;
    uint32_t *d_cand_cnt = nullptr;

    if (use_bloom) {
        const size_t b_bytes = Align256(size_t(kBloomWords) * sizeof(uint32_t));
        d_bloomB = reinterpret_cast<uint32_t *>(sc.d_base());
        uint32_t *d_bloomA = reinterpret_cast<uint32_t *>(sc.d_base() + b_bytes);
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
        BumpAlloc ba(sc.d_base() + b_bytes, sc.d_cap() - b_bytes);
        d_table = ba.Alloc<CompCntSlot>(cap);
        d_cands = ba.Alloc<CompCntCand>(kGroupedAggMaxCands);
        d_hist = ba.Alloc<uint32_t>(64u);
        d_retry = ba.Alloc<uint32_t>(1u);
        d_cand_cnt = ba.Alloc<uint32_t>(1u);
    } else {
        BumpAlloc ba(sc.d_base(), sc.d_cap());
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
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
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
        uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta());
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

    const ColKey skey{table_hash, row_count, str_col_idx, 0u};
    auto es = Store().Find(skey);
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
        return RunStrDistinctGroupAggNative(skey, es, filter_str_nonempty, has_ikey, dev_i, dev_d,
                                            window, emit, user_ctx);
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

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u);
    if (!sc) return 1;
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
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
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
        uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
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
            uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta());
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
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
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
        uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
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
            uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta());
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

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u);
    if (!sc) return 1;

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

    hipStream_t stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());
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

    // Stage Horspool256 tables in pinned sc.h_meta() and upload async
    uint8_t *h_pat1 = sc.h_meta();
    uint8_t *h_shift1 = sc.h_meta() + 64u;
    uint8_t *h_pat2 = sc.h_meta() + 320u;
    uint8_t *h_shift2 = sc.h_meta() + 384u;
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

    uint32_t *h_scnt = reinterpret_cast<uint32_t *>(sc.h_meta() + 1024u);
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
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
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
        uint32_t *h_tmp = reinterpret_cast<uint32_t *>(sc.h_meta());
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

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupStringGroupedAggNoopKernel() {}
} // namespace
void WarmupStringGroupedAggModule(hipStream_t stream) {
    WarmupStringGroupedAggNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
