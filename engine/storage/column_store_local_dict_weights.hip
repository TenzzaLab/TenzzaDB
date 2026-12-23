// SPDX-License-Identifier: Apache-2.0
// Ephemeral LocalDict Compressed-Domain Weighted Extraction (Tenzza A3).
// Pure native GPU dependency; compiles identically for NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#include "storage/column_store_internal.hpp"
#include "runtime/device_context.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/prim_compat.hpp"

#include <list>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace {
using namespace tenzza::storage::internal;

// ============================================================================
// 4. Ephemeral LocalDict Compressed-Domain Weighted Extraction (Tenzza A3)
// ============================================================================
constexpr uint32_t kLdRowTileSize = 8192u;
constexpr uint32_t kLdEntryTileSize = 4096u;
constexpr uint32_t kLdSmemHistCap = 2048u;
constexpr uint64_t kLdSmallGpuMaxFlatVarcharBytes = 1536ULL << 20; // Dynamic ceiling on <= 32 GiB GPUs
constexpr uint64_t kLdLargeGpuMaxFlatVarcharBytes = 2560ULL << 20; // Dynamic ceiling on >= 40 GiB GPUs
constexpr uint64_t kLdHeadroomSafetyMarginBytes = 2560ULL << 20;   // Keep >= 2.5 GiB margin (0 evictions)
constexpr uint64_t kLdMinCountSlotsCap = 48000000ULL;

constexpr size_t kLdPoolMinBlockBytes = 4096u;
constexpr size_t kLdPoolSmallGpuMaxBlockBytes = 128ULL << 20;      // 128 MiB fallback slab on <= 32 GiB GPUs
constexpr size_t kLdPoolLargeGpuMaxBlockBytes = 512ULL << 20;      // 512 MiB fallback slab on >= 40 GiB GPUs
constexpr size_t kLdPoolSmallGpuMaxCacheBytes = 128ULL << 20;      // 128 MiB fallback cap on <= 32 GiB GPUs
constexpr size_t kLdPoolLargeGpuMaxCacheBytes = 2048ULL << 20;     // 2.0 GiB fallback cap on >= 40 GiB GPUs
constexpr size_t kLdPoolHeadroomCheckMinBytes = 64ULL << 20;       // 64 MiB proactive headroom threshold
constexpr size_t kLdPoolMaxRecycledLruNodes = 1024u;

struct LdOptionalDevicePoolOps {
    using AllocFn = int32_t (*)(uint64_t, void **, int32_t);
    using FreeFn = int32_t (*)(void *, int32_t);
    AllocFn alloc_fn = nullptr;
    FreeFn free_fn = nullptr;
};

static const LdOptionalDevicePoolOps &GetLdOptionalDevicePoolOps() {
    static const LdOptionalDevicePoolOps ops = []() -> LdOptionalDevicePoolOps {
        LdOptionalDevicePoolOps res{};
#if !defined(_WIN32)
        auto resolve = [](const char *sym_name) -> void * {
            void *sym = dlsym(RTLD_DEFAULT, sym_name);
            if (!sym) {
                Dl_info info{};
                if (dladdr(reinterpret_cast<const void *>(&GetLdOptionalDevicePoolOps), &info) != 0 &&
                    info.dli_fname != nullptr) {
                    if (void *self_h = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                        sym = dlsym(self_h, sym_name);
                        dlclose(self_h);
                    }
                }
            }
            return sym;
        };
        void *sa = resolve("tenzza_device_alloc");
        void *sf = resolve("tenzza_device_free");
        if (sa && sf) {
            std::memcpy(&res.alloc_fn, &sa, sizeof(res.alloc_fn));
            std::memcpy(&res.free_fn, &sf, sizeof(res.free_fn));
        }
#endif
        return res;
    }();
    return ops;
}

static bool TryAllocLdViaOptionalDevicePool(void **out_ptr, size_t bytes) {
    if (!out_ptr || bytes == 0u) return false;
    *out_ptr = nullptr;
    const auto &ops = GetLdOptionalDevicePoolOps();
    if (!ops.alloc_fn || !ops.free_fn) return false;
    void *p = nullptr;
    if (ops.alloc_fn(static_cast<uint64_t>(bytes), &p, 0) == 0 && p != nullptr) {
        *out_ptr = p;
        return true;
    }
    return false;
}

static void FreeLdViaOptionalDevicePool(void *ptr) {
    if (!ptr) return;
    const auto &ops = GetLdOptionalDevicePoolOps();
    if (ops.free_fn) {
        (void)ops.free_fn(ptr, 0);
    } else {
        (void)hipFree(ptr);
    }
}

struct LocalDictRowTile {
    uint32_t seg_idx;
    uint32_t row_start;
    uint32_t row_count;
    uint32_t slot_base;
};

struct LocalDictEntryTile {
    uint32_t seg_idx;
    uint32_t entry_start;
    uint32_t entry_count;
    uint32_t slot_base;
};

struct LocalDictSegPlan {
    uint32_t seg_idx;
    uint32_t active_rows;
    uint32_t slot_base;
};

static uint64_t ParseLdEnvU64OrZero(const char *name) {
    const char *raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return 0ULL;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (!end || *end != '\0') return 0ULL;
    return static_cast<uint64_t>(v);
}

static uint64_t CachedLdTotalVramBytes() { return CachedDevice0TotalVramBytes(); }

static size_t RoundLdPoolBytes(size_t req, size_t max_blk) {
    if (req == 0u) return 0u;
    if (max_blk < kLdPoolMinBlockBytes || req > max_blk) return req;
    if (req <= kLdPoolMinBlockBytes) return kLdPoolMinBlockBytes;
    size_t p = kLdPoolMinBlockBytes;
    while (p < req && p < max_blk) {
        p <<= 1u;
    }
    const size_t mid = (p >> 1u) + (p >> 2u);
    if (mid >= kLdPoolMinBlockBytes && mid <= max_blk && req <= mid) return mid;
    return std::min<size_t>(p, max_blk);
}

// Thread-safe, O(1) LRU reusable device scratch pool for ephemeral LocalDict extraction buffers.
// Never holds its mutex across hipMalloc / hipFree / StoreAllocWithEvict; drains cleanly on OOM
// or column store eviction/clear so VRAM pressure tests remain 100% OOM-safe.
class LocalDictScratchPool {
public:
    static LocalDictScratchPool &Instance() {
        static auto *inst = new LocalDictScratchPool();
        return *inst;
    }

    static size_t MaxCacheBytes() {
        if (ParseLdEnvU64OrZero("TENZZA_POOL_DISABLE") != 0ULL ||
            ParseLdEnvU64OrZero("TENZZA_TEST_FORCE_GPU_OOM_BYTES") != 0ULL) {
            return 0u;
        }
        const uint64_t total_b = CachedLdTotalVramBytes();
        size_t cap = (total_b >= (40ULL << 30)) ? kLdPoolLargeGpuMaxCacheBytes
                                                : kLdPoolSmallGpuMaxCacheBytes;
        const uint64_t store_budget = ParseLdEnvU64OrZero("TENZZA_GPU_STORE_BUDGET_BYTES");
        if (store_budget > 0ULL) {
            cap = std::min<size_t>(cap, static_cast<size_t>(store_budget / 2ULL));
        }
        const uint64_t limit_mb = ParseLdEnvU64OrZero("TENZZA_GPU_VRAM_LIMIT_MB");
        if (limit_mb > 0ULL) {
            const uint64_t limit_b =
                (limit_mb > (std::numeric_limits<uint64_t>::max() >> 20u))
                    ? std::numeric_limits<uint64_t>::max()
                    : (limit_mb << 20u);
            cap = std::min<size_t>(cap, static_cast<size_t>(limit_b / 4ULL));
        }
        return cap;
    }

    static size_t MaxBlockBytes(size_t cap) {
        const uint64_t total_b = CachedLdTotalVramBytes();
        const size_t raw_blk = (total_b >= (40ULL << 30)) ? kLdPoolLargeGpuMaxBlockBytes
                                                          : kLdPoolSmallGpuMaxBlockBytes;
        return std::min<size_t>(raw_blk, cap);
    }

    bool Acquire(size_t need, const void *protect, void **out_ptr, size_t *out_cap,
                 bool *out_poolable, bool *out_from_pool) {
        *out_ptr = nullptr;
        *out_cap = 0u;
        *out_poolable = false;
        *out_from_pool = false;
        if (need == 0u) return true;

        // Share unified DevicePool slabs in normal production runs so LocalDict scratch does not
        // hold a separate duplicate idle slab cache on top of DevicePool.
        if (ParseLdEnvU64OrZero("TENZZA_POOL_DISABLE") == 0ULL &&
            ParseLdEnvU64OrZero("TENZZA_TEST_FORCE_GPU_OOM_BYTES") == 0ULL &&
            ParseLdEnvU64OrZero("TENZZA_GPU_VRAM_LIMIT_MB") == 0ULL) {
            void *tp = nullptr;
            if (TryAllocLdViaOptionalDevicePool(&tp, need)) {
                *out_ptr = tp;
                *out_cap = need;
                *out_poolable = false;
                *out_from_pool = true;
                return true;
            }
        }

        const size_t cap = MaxCacheBytes();
        const size_t max_blk = MaxBlockBytes(cap);
        const bool want_pool = (cap > 0u && need <= max_blk);
        size_t alloc_bytes = want_pool ? RoundLdPoolBytes(need, max_blk) : need;
        bool poolable = (want_pool && alloc_bytes <= cap);
        if (!poolable) {
            alloc_bytes = need;
        }

        if (poolable) {
            std::lock_guard<std::mutex> lk(mu_);
            auto fit = free_lists_.find(alloc_bytes);
            if (fit != free_lists_.end() && !fit->second.empty()) {
                auto lru_it = fit->second.back();
                fit->second.pop_back();
                void *p = lru_it->ptr;
                RecycleNodeLocked(lru_it);
                cached_bytes_ = (alloc_bytes <= cached_bytes_) ? (cached_bytes_ - alloc_bytes) : 0u;
                *out_ptr = p;
                *out_cap = alloc_bytes;
                *out_poolable = true;
                return true;
            }
        }

        // Pool miss: enforce proactive VRAM headroom outside mu_ before OS hipMalloc.
        if (alloc_bytes >= kLdPoolHeadroomCheckMinBytes) {
            const uint64_t ld_reserve =
                std::min<uint64_t>(1280ULL << 20, tenzza::runtime::hw::GetGpuDeviceProfile(0).ScratchReserveBytes());
            EnsureVramHeadroomOutsideLock(alloc_bytes, ld_reserve, protect);
        }
        void *p = nullptr;
        if (hipMalloc(&p, alloc_bytes) != hipSuccess || p == nullptr) {
            (void)hipGetLastError();
            DrainAllIdleScratchPools(0);
            uint8_t *ep = nullptr;
            if (!StoreAllocWithEvict(&ep, alloc_bytes, protect)) {
                if (alloc_bytes > need) {
                    alloc_bytes = need;
                    poolable = false;
                    if (!StoreAllocWithEvict(&ep, alloc_bytes, protect)) {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            p = ep;
        }
        *out_ptr = p;
        *out_cap = alloc_bytes;
        *out_poolable = poolable;
        return true;
    }

    void Release(void *ptr, size_t cap_bytes, bool poolable) {
        if (!ptr) return;
        const size_t cap = MaxCacheBytes();
        const size_t max_blk = MaxBlockBytes(cap);
        bool returned = false;
        std::vector<void *> evicted;
        if (poolable && cap > 0u && cap_bytes >= kLdPoolMinBlockBytes && cap_bytes <= max_blk &&
            cap_bytes <= cap) {
            std::lock_guard<std::mutex> lk(mu_);
            while (!lru_list_.empty() && cached_bytes_ > cap - cap_bytes) {
                auto oldest_it = lru_list_.begin();
                const size_t ev_sz = oldest_it->bytes;
                const size_t idx = oldest_it->bucket_idx;
                void *ev_ptr = oldest_it->ptr;
                auto fit = free_lists_.find(ev_sz);
                if (fit != free_lists_.end()) {
                    auto &vec = fit->second;
                    if (idx < vec.size()) {
                        if (idx + 1u < vec.size()) {
                            vec[idx] = vec.back();
                            vec[idx]->bucket_idx = idx;
                        }
                        vec.pop_back();
                    }
                }
                RecycleNodeLocked(oldest_it);
                cached_bytes_ = (ev_sz <= cached_bytes_) ? (cached_bytes_ - ev_sz) : 0u;
                evicted.push_back(ev_ptr);
            }
            if (cached_bytes_ <= cap - cap_bytes) {
                auto &vec = free_lists_[cap_bytes];
                LruIter node_it;
                if (!lru_node_pool_.empty()) {
                    node_it = lru_node_pool_.begin();
                    *node_it = CachedBlk{ptr, cap_bytes, vec.size()};
                    lru_list_.splice(lru_list_.end(), lru_node_pool_, node_it);
                } else {
                    lru_list_.push_back(CachedBlk{ptr, cap_bytes, vec.size()});
                    node_it = std::prev(lru_list_.end());
                }
                vec.push_back(node_it);
                cached_bytes_ += cap_bytes;
                returned = true;
            }
        }
        for (void *e : evicted) {
            (void)hipFree(e);
        }
        if (!returned) {
            (void)hipFree(ptr);
        }
        if (!evicted.empty() || !returned) {
            (void)hipGetLastError();
        }
    }

    void DrainAll() {
        std::vector<void *> to_free;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (lru_list_.empty()) return;
            to_free.reserve(lru_list_.size());
            for (const auto &blk : lru_list_) {
                to_free.push_back(blk.ptr);
            }
            lru_list_.clear();
            free_lists_.clear();
            cached_bytes_ = 0u;
        }
        for (void *p : to_free) {
            (void)hipFree(p);
        }
        (void)hipGetLastError();
    }

private:
    struct CachedBlk {
        void *ptr = nullptr;
        size_t bytes = 0u;
        size_t bucket_idx = 0u;
    };
    using LruList = std::list<CachedBlk>;
    using LruIter = LruList::iterator;

    void RecycleNodeLocked(LruIter it) {
        if (lru_node_pool_.size() < kLdPoolMaxRecycledLruNodes) {
            lru_node_pool_.splice(lru_node_pool_.end(), lru_list_, it);
        } else {
            lru_list_.erase(it);
        }
    }

    std::mutex mu_;
    LruList lru_list_;
    LruList lru_node_pool_;
    std::unordered_map<size_t, std::vector<LruIter>> free_lists_;
    size_t cached_bytes_ = 0u;
};

struct LocalDictDevBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    bool poolable = false;
    bool from_pool = false;

    LocalDictDevBuf() = default;
    LocalDictDevBuf(const LocalDictDevBuf &) = delete;
    LocalDictDevBuf &operator=(const LocalDictDevBuf &) = delete;
    ~LocalDictDevBuf() { Reset(); }

    void Reset() {
        if (ptr) {
            if (from_pool) {
                FreeLdViaOptionalDevicePool(ptr);
            } else {
                LocalDictScratchPool::Instance().Release(ptr, bytes, poolable);
            }
            ptr = nullptr;
            bytes = 0u;
            poolable = false;
            from_pool = false;
        }
    }

    template <class T>
    bool Alloc(size_t count, const void *protect = nullptr) {
        Reset();
        if (count == 0u) return true;
        if (sizeof(T) > 0u && count > (std::numeric_limits<size_t>::max() / sizeof(T))) {
            return false;
        }
        const size_t need = std::max<size_t>(16u, Align256(count * sizeof(T)));
        void *p = nullptr;
        size_t cap = 0u;
        bool can_pool = false;
        bool use_pool = false;
        if (!LocalDictScratchPool::Instance().Acquire(need, protect, &p, &cap, &can_pool,
                                                      &use_pool)) {
            return false;
        }
        ptr = p;
        bytes = cap;
        poolable = can_pool;
        from_pool = use_pool;
        return true;
    }

    template <class T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
};

struct LocalDictDefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        if (stream == nullptr) return true;
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        if (hipEventRecord(ev, nullptr) != hipSuccess ||
            hipStreamWaitEvent(stream, ev, 0u) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return true;
    }
    ~LocalDictDefaultStreamFence() {
        if (ev != nullptr) {
            (void)hipEventDestroy(ev);
            ev = nullptr;
        }
    }
};

struct LocalDictStreamSyncGuard {
    hipStream_t stream = nullptr;
    bool dirty = false;
    ~LocalDictStreamSyncGuard() {
        if (dirty) {
            (void)hipStreamSynchronize(stream);
            (void)hipGetLastError();
        }
    }
};

struct LocalDictWeightsHandle {
    std::shared_ptr<GpuColEntry> entry_pin;
    uint64_t out_rows = 0ULL;
    uint64_t out_nonnull = 0ULL;
    uint64_t out_bytes = 0ULL;
    uint8_t out_has_nulls = 0u;
    LocalDictDevBuf d_surv_seg;    // uint32_t[out_nonnull]
    LocalDictDevBuf d_surv_code;   // uint32_t[out_nonnull]
    LocalDictDevBuf d_surv_weight; // int64_t[out_rows]
    LocalDictDevBuf d_surv_len;    // uint32_t[out_rows]
    LocalDictDevBuf d_surv_off64;  // uint64_t[out_rows]
    bool streaming_mode = false;
    uint64_t stream_chunk_max_bytes = 0ULL;
    uint64_t stream_cursor_row = 0ULL;
    uint64_t stream_next_row = 0ULL;
    uint64_t stream_chunk_base_off64 = 0ULL;
    uint64_t stream_chunk_bytes = 0ULL;
    uint8_t stream_chunk_has_nulls = 0u;
    bool stream_chunk_prepared = false;
    bool gather_prepared = false;
    uint64_t gather_rows = 0ULL;
    uint64_t gather_bytes = 0ULL;
    uint8_t gather_has_nulls = 0u;
    LocalDictDevBuf d_gather_ids;    // uint32_t[gather_rows]
    LocalDictDevBuf d_gather_len;    // uint32_t[gather_rows]
    LocalDictDevBuf d_gather_off64;  // uint64_t[gather_rows]
    LocalDictDevBuf d_gather_weight; // int64_t[gather_rows]
};

__device__ __forceinline__ tenzza::tl::VarcharNativeRowSpan LocalDictReadSlotSpanDev(
    const VarcharNativeSegDesc &seg, uint32_t code,
    const uint32_t *d_idx, const uint8_t *d_bytes) {
    if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT ||
        seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
        const uint32_t *idx_buf = d_idx ? (d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = d_bytes ? (d_bytes + seg.bytes_off) : nullptr;
        return tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
    }
    tenzza::tl::VarcharNativeRowSpan out{};
    if (seg.encoding == TENZZA_VNATIVE_SEG_FSST) {
        // Admitted only when has_symtable == 0 (constant empty string "").
        return out;
    }
    if (code == 0u) {
        out.is_null = 1u;
        return out;
    }
    const uint32_t row_in_seg = code - 1u;
    const uint32_t *idx_buf = d_idx ? (d_idx + seg.idx_off) : nullptr;
    const uint8_t *seg_bytes = d_bytes ? (d_bytes + seg.bytes_off) : nullptr;
    if (seg.encoding == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
        if (!idx_buf) return out;
        const uint32_t end_off = idx_buf[row_in_seg];
        const uint32_t prev_off = (row_in_seg > 0u) ? idx_buf[row_in_seg - 1u] : 0u;
        const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        out.len = len;
        out.ptr = (len > 0u && seg_bytes && end_off <= seg.bytes_len)
                      ? (seg_bytes + (seg.bytes_len - end_off))
                      : nullptr;
        return out;
    }
    // TENZZA_VNATIVE_SEG_FALLBACK_FLAT: forward offsets idx_buf[row]..idx_buf[row + 1]
    if (!idx_buf) return out;
    const uint32_t b0 = idx_buf[row_in_seg];
    const uint32_t b1 = idx_buf[row_in_seg + 1u];
    const uint32_t len = (b1 >= b0) ? (b1 - b0) : 0u;
    out.len = len;
    out.ptr = (len > 0u && seg_bytes && b1 <= seg.bytes_len) ? (seg_bytes + b0) : nullptr;
    return out;
}

__global__ void LocalDictFilteredCountWeightsKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs,
    const LocalDictRowTile *__restrict__ d_tiles,
    uint32_t num_tiles,
    const uint8_t *__restrict__ d_packed,
    const uint64_t *__restrict__ d_valid_bits,
    const uint64_t *__restrict__ d_filter_bitmask,
    uint32_t *__restrict__ d_slot_weights,
    uint64_t *__restrict__ d_null_weight) {
    __shared__ uint32_t s_hist[kLdSmemHistCap];
    __shared__ uint64_t s_null[256];
    __shared__ uint32_t s_const_cnt[256];

    const uint32_t tx = threadIdx.x;
    for (uint32_t ti = blockIdx.x; ti < num_tiles; ti += gridDim.x) {
        const LocalDictRowTile tile = d_tiles[ti];
        const VarcharNativeSegDesc seg = d_segs[tile.seg_idx];
        const uint32_t r_end = tile.row_start + tile.row_count;

        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            if (d_filter_bitmask == nullptr) {
                if (tx == 0u && tile.row_count > 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(d_null_weight),
                              static_cast<U64>(tile.row_count));
                }
                __syncthreads();
                continue;
            }
            uint64_t loc_null = 0ULL;
            for (uint32_t r = tile.row_start + tx; r < r_end; r += 256u) {
                const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
                if (((d_filter_bitmask[abs_row >> 6u] >> (abs_row & 63u)) & 1ULL) != 0ULL) {
                    ++loc_null;
                }
            }
            s_null[tx] = loc_null;
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) s_null[tx] += s_null[tx + off];
                __syncthreads();
            }
            if (tx == 0u && s_null[0] != 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(d_null_weight), static_cast<U64>(s_null[0]));
            }
            __syncthreads();
            continue;
        }

        const uint64_t *vwords =
            (seg.valid_kind == TENZZA_VALID_BITMASK && d_valid_bits)
                ? (d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;

        if (seg.encoding == TENZZA_VNATIVE_SEG_FSST) {
            // Admitted only when has_symtable == 0 (all valid rows are empty string "").
            uint32_t loc_valid = 0u;
            uint64_t loc_null = 0ULL;
            for (uint32_t r = tile.row_start + tx; r < r_end; r += 256u) {
                if (d_filter_bitmask != nullptr) {
                    const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
                    if (((d_filter_bitmask[abs_row >> 6u] >> (abs_row & 63u)) & 1ULL) == 0ULL) {
                        continue;
                    }
                }
                if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, r)) {
                    ++loc_null;
                } else {
                    ++loc_valid;
                }
            }
            s_const_cnt[tx] = loc_valid;
            s_null[tx] = loc_null;
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) {
                    s_const_cnt[tx] += s_const_cnt[tx + off];
                    s_null[tx] += s_null[tx + off];
                }
                __syncthreads();
            }
            if (tx == 0u) {
                if (s_const_cnt[0] != 0u) {
                    atomicAdd(&d_slot_weights[static_cast<uint64_t>(tile.slot_base)],
                              s_const_cnt[0]);
                }
                if (s_null[0] != 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_null_weight), static_cast<U64>(s_null[0]));
                }
            }
            __syncthreads();
            continue;
        }

        if (seg.encoding == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK ||
            seg.encoding == TENZZA_VNATIVE_SEG_FALLBACK_FLAT) {
            uint64_t loc_null = 0ULL;
            for (uint32_t r = tile.row_start + tx; r < r_end; r += 256u) {
                if (d_filter_bitmask != nullptr) {
                    const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
                    if (((d_filter_bitmask[abs_row >> 6u] >> (abs_row & 63u)) & 1ULL) == 0ULL) {
                        continue;
                    }
                }
                if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, r)) {
                    ++loc_null;
                } else {
                    d_slot_weights[static_cast<uint64_t>(tile.slot_base) +
                                   static_cast<uint64_t>(r)] = 1u;
                }
            }
            s_null[tx] = loc_null;
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) s_null[tx] += s_null[tx + off];
                __syncthreads();
            }
            if (tx == 0u && s_null[0] != 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(d_null_weight), static_cast<U64>(s_null[0]));
            }
            __syncthreads();
            continue;
        }

        // TENZZA_VNATIVE_SEG_LOCAL_DICT
        const uint32_t nonnull_slots = (seg.num_entries > 1u) ? (seg.num_entries - 1u) : 0u;
        const uint32_t smem_n = (nonnull_slots < kLdSmemHistCap) ? nonnull_slots : kLdSmemHistCap;
        for (uint32_t i = tx; i < smem_n; i += 256u) {
            s_hist[i] = 0u;
        }
        __syncthreads();

        const uint8_t *packed = d_packed ? (d_packed + seg.packed_off) : nullptr;
        uint64_t loc_null = 0ULL;
        for (uint32_t r = tile.row_start + tx; r < r_end; r += 256u) {
            if (d_filter_bitmask != nullptr) {
                const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
                if (((d_filter_bitmask[abs_row >> 6u] >> (abs_row & 63u)) & 1ULL) == 0ULL) {
                    continue;
                }
            }
            if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, r)) {
                ++loc_null;
                continue;
            }
            uint32_t code = 0u;
            if (packed != nullptr && seg.bit_width > 0u) {
                if (seg.bit_width == 32u) {
                    code = tenzza::tl::ReadU32Unaligned(packed + static_cast<uint64_t>(r) * 4ULL);
                } else {
                    code = tenzza::tl::UnpackBitpackedU32(packed, r, seg.bit_width);
                }
            }
            if (code == 0u || code >= seg.num_entries) {
                ++loc_null;
                continue;
            }
            const uint32_t c_idx = code - 1u;
            if (c_idx < smem_n) {
                atomicAdd(&s_hist[c_idx], 1u);
            } else {
                atomicAdd(&d_slot_weights[static_cast<uint64_t>(tile.slot_base) +
                                          static_cast<uint64_t>(c_idx)],
                          1u);
            }
        }
        __syncthreads();

        for (uint32_t i = tx; i < smem_n; i += 256u) {
            const uint32_t cnt = s_hist[i];
            if (cnt != 0u) {
                atomicAdd(&d_slot_weights[static_cast<uint64_t>(tile.slot_base) +
                                          static_cast<uint64_t>(i)],
                          cnt);
            }
        }
        s_null[tx] = loc_null;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) s_null[tx] += s_null[tx + off];
            __syncthreads();
        }
        if (tx == 0u && s_null[0] != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(d_null_weight), static_cast<U64>(s_null[0]));
        }
        __syncthreads();
    }
}

__global__ void LocalDictSumPrecompNullWeightsKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs,
    uint32_t num_segs,
    const uint32_t *__restrict__ d_local_weights,
    uint64_t *__restrict__ d_null_weight) {
    __shared__ uint64_t s_null[256];
    const uint32_t tx = threadIdx.x;
    uint64_t loc = 0ULL;
    for (uint32_t s = tx; s < num_segs; s += 256u) {
        const VarcharNativeSegDesc seg = d_segs[s];
        if (seg.row_count == 0u) continue;
        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            loc += static_cast<uint64_t>(seg.row_count);
        } else if ((seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT ||
                    seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) &&
                   seg.num_entries > 0u) {
            loc += static_cast<uint64_t>(d_local_weights[seg.weights_off]);
        }
    }
    s_null[tx] = loc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_null[tx] += s_null[tx + off];
        __syncthreads();
    }
    if (tx == 0u) {
        *d_null_weight = s_null[0];
    }
}

template <bool UsePrecompWeights>
__global__ void LocalDictMarkSurvivingKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs,
    const LocalDictEntryTile *__restrict__ d_tiles,
    uint32_t num_tiles,
    const uint32_t *__restrict__ d_local_weights,
    const uint32_t *__restrict__ d_slot_weights,
    uint32_t *__restrict__ d_slot_flags) {
    const uint32_t tx = threadIdx.x;
    for (uint32_t ti = blockIdx.x; ti < num_tiles; ti += gridDim.x) {
        const LocalDictEntryTile tile = d_tiles[ti];
        const VarcharNativeSegDesc seg = d_segs[tile.seg_idx];
        const uint32_t *precomp_w = UsePrecompWeights ? (d_local_weights + seg.weights_off) : nullptr;
        for (uint32_t k = tx; k < tile.entry_count; k += 256u) {
            const uint32_t code = tile.entry_start + k;
            const uint64_t slot = static_cast<uint64_t>(tile.slot_base) +
                                  static_cast<uint64_t>(code - 1u);
            const uint32_t w = UsePrecompWeights ? precomp_w[code] : d_slot_weights[slot];
            d_slot_flags[slot] = (w > 0u) ? 1u : 0u;
        }
    }
}

template <bool UsePrecompWeights>
__global__ void LocalDictCompactSurvivingMetaKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs,
    const LocalDictEntryTile *__restrict__ d_tiles,
    uint32_t num_tiles,
    const uint32_t *__restrict__ d_idx,
    const uint8_t *__restrict__ d_bytes,
    const uint8_t *__restrict__ d_fsst_slens,
    const uint32_t *__restrict__ d_local_weights,
    const uint32_t *__restrict__ d_slot_weights,
    const uint32_t *__restrict__ d_slot_pos,
    uint32_t *__restrict__ d_surv_seg,
    uint32_t *__restrict__ d_surv_code,
    int64_t *__restrict__ d_surv_weight,
    uint32_t *__restrict__ d_surv_len,
    uint64_t *__restrict__ d_surv_len64) {
    __shared__ uint8_t s_slen[256];
    __shared__ uint32_t s_loaded_fsst;
    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_loaded_fsst = 0xFFFFFFFFu;
    __syncthreads();
    for (uint32_t ti = blockIdx.x; ti < num_tiles; ti += gridDim.x) {
        const LocalDictEntryTile tile = d_tiles[ti];
        const VarcharNativeSegDesc seg = d_segs[tile.seg_idx];
        const uint32_t *precomp_w = UsePrecompWeights ? (d_local_weights + seg.weights_off) : nullptr;
        const bool is_df = (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                            seg.has_symtable != 0u && d_fsst_slens != nullptr);
        if (is_df && s_loaded_fsst != seg.fsst_seg_id) {
            const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
            s_slen[tx] = d_fsst_slens[fbase + tx];
            __syncthreads();
            if (tx == 0u) s_loaded_fsst = seg.fsst_seg_id;
            __syncthreads();
        }

        for (uint32_t k = tx; k < tile.entry_count; k += 256u) {
            const uint32_t code = tile.entry_start + k;
            const uint64_t slot = static_cast<uint64_t>(tile.slot_base) +
                                  static_cast<uint64_t>(code - 1u);
            const uint32_t w = UsePrecompWeights ? precomp_w[code] : d_slot_weights[slot];
            if (w == 0u) continue;
            const uint32_t out_i = d_slot_pos[slot];
            const tenzza::tl::VarcharNativeRowSpan sp =
                LocalDictReadSlotSpanDev(seg, code, d_idx, d_bytes);
            uint32_t len = (sp.is_null || sp.ptr == nullptr) ? 0u : sp.len;
            if (len > 0u && is_df) {
                len = tenzza::tl::FsstMeasureLen(sp.ptr, 0u, sp.len, s_slen);
            }
            d_surv_seg[out_i] = tile.seg_idx;
            d_surv_code[out_i] = code;
            d_surv_weight[out_i] = static_cast<int64_t>(w);
            d_surv_len[out_i] = len;
            d_surv_len64[out_i] = static_cast<uint64_t>(len);
        }
        __syncthreads();
    }
}

__global__ void LocalDictWriteNullRowMetaKernel(
    uint64_t null_slot,
    uint64_t null_weight,
    int64_t *__restrict__ d_surv_weight,
    uint32_t *__restrict__ d_surv_len,
    uint64_t *__restrict__ d_surv_len64) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_surv_weight[null_slot] = static_cast<int64_t>(null_weight);
        d_surv_len[null_slot] = 0u;
        d_surv_len64[null_slot] = 0ULL;
    }
}

__global__ void LocalDictMaterializeKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs,
    const uint32_t *__restrict__ d_idx,
    const uint8_t *__restrict__ d_bytes,
    const uint64_t *__restrict__ d_fsst_syms,
    const uint8_t *__restrict__ d_fsst_slens,
    const uint32_t *__restrict__ d_surv_seg,
    const uint32_t *__restrict__ d_surv_code,
    const uint32_t *__restrict__ d_surv_len,
    const uint64_t *__restrict__ d_surv_off64,
    uint64_t out_rows,
    uint64_t out_nonnull,
    uint64_t out_bytes,
    uint8_t *__restrict__ d_out_bytes,
    uint32_t *__restrict__ d_out_offsets) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint32_t s_loaded_fsst_id;
    __shared__ uint32_t s_uniform_seg;
    __shared__ uint32_t s_use_smem_fsst;
    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_loaded_fsst_id = 0xFFFFFFFFu;
    __syncthreads();

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * 256ULL;
         base < out_rows; base += block_stride) {
        if (tx == 0u) {
            s_use_smem_fsst = 0u;
            s_uniform_seg = 0xFFFFFFFFu;
            if (base < out_nonnull && d_out_bytes != nullptr) {
                const uint64_t rem_nn = out_nonnull - base;
                const uint64_t nn_cnt = (rem_nn < 256ULL) ? rem_nn : 256ULL;
                const uint32_t seg_first = d_surv_seg[base];
                const uint32_t seg_last = d_surv_seg[base + nn_cnt - 1ULL];
                if (seg_first == seg_last) {
                    s_uniform_seg = seg_first;
                    const VarcharNativeSegDesc &seg = d_segs[seg_first];
                    if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable != 0u &&
                        d_fsst_syms != nullptr && d_fsst_slens != nullptr) {
                        s_use_smem_fsst = 1u;
                    }
                }
            }
        }
        __syncthreads();
        if (s_use_smem_fsst != 0u) {
            const uint32_t fsst_id = d_segs[s_uniform_seg].fsst_seg_id;
            if (s_loaded_fsst_id != fsst_id) {
                const uint64_t fbase = static_cast<uint64_t>(fsst_id) * 256ULL;
                s_sym[tx] = d_fsst_syms[fbase + tx];
                s_slen[tx] = d_fsst_slens[fbase + tx];
                __syncthreads();
                if (tx == 0u) s_loaded_fsst_id = fsst_id;
                __syncthreads();
            }
        }
        const uint64_t i = base + tx;
        if (i < out_rows) {
            const uint64_t off64 = d_surv_off64[i];
            d_out_offsets[i] = static_cast<uint32_t>(off64);
            if (i < out_nonnull) {
                const uint32_t len = d_surv_len[i];
                if (len > 0u && d_out_bytes != nullptr) {
                    const uint32_t seg_id =
                        (s_uniform_seg != 0xFFFFFFFFu) ? s_uniform_seg : d_surv_seg[i];
                    const VarcharNativeSegDesc &seg = d_segs[seg_id];
                    const tenzza::tl::VarcharNativeRowSpan sp =
                        LocalDictReadSlotSpanDev(seg, d_surv_code[i], d_idx, d_bytes);
                    if (!sp.is_null && sp.ptr != nullptr) {
                        uint8_t *dst = d_out_bytes + off64;
                        if (s_use_smem_fsst != 0u) {
                            (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, s_sym, s_slen,
                                                               dst, 0u);
                        } else if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                                   seg.has_symtable != 0u && d_fsst_syms != nullptr &&
                                   d_fsst_slens != nullptr) {
                            const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
                            (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len,
                                                               d_fsst_syms + fbase,
                                                               d_fsst_slens + fbase, dst, 0u);
                        } else if (sp.len == len) {
                            const uint8_t *src = sp.ptr;
                            uint32_t k = 0u;
                            for (; k + 8u <= len; k += 8u) {
                                uint64_t w = 0ULL;
                                __builtin_memcpy(&w, src + k, 8u);
                                __builtin_memcpy(dst + k, &w, 8u);
                            }
                            for (; k < len; ++k) {
                                dst[k] = src[k];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_out_offsets[out_rows] = static_cast<uint32_t>(out_bytes);
    }
}

__global__ void LocalDictPlanNextSliceKernel(
    const uint64_t *__restrict__ d_surv_off64,
    const uint32_t *__restrict__ d_surv_len,
    uint64_t out_rows,
    uint64_t out_nonnull,
    uint64_t cursor,
    uint64_t chunk_max_bytes,
    uint64_t max_chunk_rows,
    uint64_t *__restrict__ d_meta_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    if (cursor >= out_rows) {
        d_meta_out[0] = 0ULL;
        d_meta_out[1] = 0ULL;
        d_meta_out[2] = 0ULL;
        d_meta_out[3] = 0ULL;
        return;
    }
    const uint64_t base_off = d_surv_off64[cursor];
    const uint64_t row_hi_lim =
        (out_rows - cursor > max_chunk_rows) ? (cursor + max_chunk_rows) : out_rows;
    // Binary search largest end in [cursor+1 .. row_hi_lim] whose payload fits in chunk_max_bytes.
    uint64_t lo = cursor + 1ULL;
    uint64_t hi = row_hi_lim;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1u);
        const uint64_t last = mid - 1ULL;
        const uint64_t end_off = d_surv_off64[last] + static_cast<uint64_t>(d_surv_len[last]);
        if (end_off - base_off <= chunk_max_bytes) {
            lo = mid;
        } else {
            hi = mid - 1ULL;
        }
    }
    const uint64_t next_row = lo;
    const uint64_t last = next_row - 1ULL;
    const uint64_t end_off = d_surv_off64[last] + static_cast<uint64_t>(d_surv_len[last]);
    d_meta_out[0] = next_row - cursor;
    d_meta_out[1] = end_off - base_off;
    d_meta_out[2] = (next_row > out_nonnull) ? 1ULL : 0ULL;
    d_meta_out[3] = base_off;
}

__global__ void LocalDictMaterializeSliceKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs,
    const uint32_t *__restrict__ d_idx,
    const uint8_t *__restrict__ d_bytes,
    const uint64_t *__restrict__ d_fsst_syms,
    const uint8_t *__restrict__ d_fsst_slens,
    const uint32_t *__restrict__ d_surv_seg,
    const uint32_t *__restrict__ d_surv_code,
    const uint32_t *__restrict__ d_surv_len,
    const uint64_t *__restrict__ d_surv_off64,
    uint64_t row_start,
    uint64_t chunk_rows,
    uint64_t out_nonnull,
    uint64_t base_off64,
    uint64_t chunk_bytes,
    uint8_t *__restrict__ d_out_bytes,
    uint32_t *__restrict__ d_out_offsets) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint32_t s_loaded_fsst_id;
    __shared__ uint32_t s_uniform_seg;
    __shared__ uint32_t s_use_smem_fsst;
    const uint32_t tx = threadIdx.x;
    if (tx == 0u) s_loaded_fsst_id = 0xFFFFFFFFu;
    __syncthreads();

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * 256ULL;
         base < chunk_rows; base += block_stride) {
        if (tx == 0u) {
            s_use_smem_fsst = 0u;
            s_uniform_seg = 0xFFFFFFFFu;
            const uint64_t g0 = row_start + base;
            if (g0 < out_nonnull && d_out_bytes != nullptr) {
                const uint64_t rem_chunk = chunk_rows - base;
                const uint64_t rem_nn = out_nonnull - g0;
                const uint64_t bcnt = (rem_chunk < 256ULL) ? rem_chunk : 256ULL;
                const uint64_t nn_cnt = (bcnt < rem_nn) ? bcnt : rem_nn;
                if (nn_cnt > 0ULL) {
                    const uint32_t seg_first = d_surv_seg[g0];
                    const uint32_t seg_last = d_surv_seg[g0 + nn_cnt - 1ULL];
                    if (seg_first == seg_last) {
                        s_uniform_seg = seg_first;
                        const VarcharNativeSegDesc &seg = d_segs[seg_first];
                        if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                            seg.has_symtable != 0u && d_fsst_syms != nullptr &&
                            d_fsst_slens != nullptr) {
                            s_use_smem_fsst = 1u;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (s_use_smem_fsst != 0u) {
            const uint32_t fsst_id = d_segs[s_uniform_seg].fsst_seg_id;
            if (s_loaded_fsst_id != fsst_id) {
                const uint64_t fbase = static_cast<uint64_t>(fsst_id) * 256ULL;
                s_sym[tx] = d_fsst_syms[fbase + tx];
                s_slen[tx] = d_fsst_slens[fbase + tx];
                __syncthreads();
                if (tx == 0u) s_loaded_fsst_id = fsst_id;
                __syncthreads();
            }
        }
        const uint64_t li = base + tx;
        if (li < chunk_rows) {
            const uint64_t gi = row_start + li;
            const uint64_t rel_off = d_surv_off64[gi] - base_off64;
            d_out_offsets[li] = static_cast<uint32_t>(rel_off);
            if (gi < out_nonnull) {
                const uint32_t len = d_surv_len[gi];
                if (len > 0u && d_out_bytes != nullptr) {
                    const uint32_t seg_id =
                        (s_uniform_seg != 0xFFFFFFFFu) ? s_uniform_seg : d_surv_seg[gi];
                    const VarcharNativeSegDesc &seg = d_segs[seg_id];
                    const tenzza::tl::VarcharNativeRowSpan sp =
                        LocalDictReadSlotSpanDev(seg, d_surv_code[gi], d_idx, d_bytes);
                    if (!sp.is_null && sp.ptr != nullptr) {
                        uint8_t *dst = d_out_bytes + rel_off;
                        if (s_use_smem_fsst != 0u) {
                            (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, s_sym, s_slen,
                                                               dst, 0u);
                        } else if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                                   seg.has_symtable != 0u && d_fsst_syms != nullptr &&
                                   d_fsst_slens != nullptr) {
                            const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
                            (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len,
                                                               d_fsst_syms + fbase,
                                                               d_fsst_slens + fbase, dst, 0u);
                        } else if (sp.len == len) {
                            const uint8_t *src = sp.ptr;
                            uint32_t k = 0u;
                            for (; k + 8u <= len; k += 8u) {
                                uint64_t w = 0ULL;
                                __builtin_memcpy(&w, src + k, 8u);
                                __builtin_memcpy(dst + k, &w, 8u);
                            }
                            for (; k < len; ++k) dst[k] = src[k];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_out_offsets[chunk_rows] = static_cast<uint32_t>(chunk_bytes);
    }
}

__global__ void LocalDictGatherMetaKernel(
    const uint32_t *__restrict__ d_gather_ids,
    uint64_t gather_rows,
    uint64_t out_rows,
    uint64_t out_nonnull,
    const uint32_t *__restrict__ d_surv_len,
    const int64_t *__restrict__ d_surv_weight,
    uint32_t *__restrict__ d_gather_len,
    uint64_t *__restrict__ d_gather_len64,
    int64_t *__restrict__ d_gather_weight,
    uint32_t *__restrict__ d_has_null_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    uint32_t loc_null = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < gather_rows; i += stride) {
        const uint32_t gid = d_gather_ids[i];
        if (static_cast<uint64_t>(gid) < out_nonnull) {
            const uint32_t len = d_surv_len[gid];
            d_gather_len[i] = len;
            d_gather_len64[i] = static_cast<uint64_t>(len);
            d_gather_weight[i] = d_surv_weight[gid];
        } else {
            d_gather_len[i] = 0u;
            d_gather_len64[i] = 0ULL;
            d_gather_weight[i] =
                (static_cast<uint64_t>(gid) < out_rows) ? d_surv_weight[gid] : 0LL;
            loc_null = 1u;
        }
    }
    if (loc_null != 0u) {
        atomicOr(d_has_null_flag, 1u);
    }
}

__global__ void LocalDictMaterializeGatherKernel(
    const VarcharNativeSegDesc *__restrict__ d_segs,
    const uint32_t *__restrict__ d_idx,
    const uint8_t *__restrict__ d_bytes,
    const uint64_t *__restrict__ d_fsst_syms,
    const uint8_t *__restrict__ d_fsst_slens,
    const uint32_t *__restrict__ d_surv_seg,
    const uint32_t *__restrict__ d_surv_code,
    const uint32_t *__restrict__ d_gather_ids,
    const uint32_t *__restrict__ d_gather_len,
    const uint64_t *__restrict__ d_gather_off64,
    uint64_t gather_rows,
    uint64_t out_nonnull,
    uint64_t gather_bytes,
    uint8_t *__restrict__ d_out_bytes,
    uint32_t *__restrict__ d_out_offsets) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < gather_rows; i += stride) {
        const uint64_t off64 = d_gather_off64[i];
        d_out_offsets[i] = static_cast<uint32_t>(off64);
        const uint32_t gid = d_gather_ids[i];
        if (static_cast<uint64_t>(gid) < out_nonnull) {
            const uint32_t len = d_gather_len[i];
            if (len > 0u && d_out_bytes != nullptr) {
                const VarcharNativeSegDesc &seg = d_segs[d_surv_seg[gid]];
                const tenzza::tl::VarcharNativeRowSpan sp =
                    LocalDictReadSlotSpanDev(seg, d_surv_code[gid], d_idx, d_bytes);
                if (!sp.is_null && sp.ptr != nullptr) {
                    uint8_t *dst = d_out_bytes + off64;
                    if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable != 0u &&
                        d_fsst_syms != nullptr && d_fsst_slens != nullptr) {
                        const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
                        (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len,
                                                           d_fsst_syms + fbase,
                                                           d_fsst_slens + fbase, dst, 0u);
                    } else if (sp.len == len) {
                        const uint8_t *src = sp.ptr;
                        uint32_t k = 0u;
                        for (; k + 8u <= len; k += 8u) {
                            uint64_t w = 0ULL;
                            __builtin_memcpy(&w, src + k, 8u);
                            __builtin_memcpy(dst + k, &w, 8u);
                        }
                        for (; k < len; ++k) dst[k] = src[k];
                    }
                }
            }
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_out_offsets[gather_rows] = static_cast<uint32_t>(gather_bytes);
    }
}

__global__ void LocalDictFillGatherValidMaskKernel(
    const uint32_t *__restrict__ d_gather_ids,
    uint64_t gather_rows,
    uint64_t out_nonnull,
    uint64_t *__restrict__ d_valid) {
    const uint64_t num_words = (gather_rows + 63ULL) / 64ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         w < num_words; w += stride) {
        const uint64_t bit_base = w * 64ULL;
        const uint64_t rem = gather_rows - bit_base;
        const uint32_t nbits = (rem >= 64ULL) ? 64u : static_cast<uint32_t>(rem);
        uint64_t word = 0ULL;
        for (uint32_t b = 0u; b < nbits; ++b) {
            if (static_cast<uint64_t>(d_gather_ids[bit_base + b]) < out_nonnull) {
                word |= (1ULL << b);
            }
        }
        d_valid[w] = word;
    }
}

__global__ void LocalDictFillValidMaskKernel(
    uint64_t out_rows,
    uint64_t out_nonnull,
    uint64_t *__restrict__ d_valid) {
    const uint64_t num_words = (out_rows + 63ULL) / 64ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         w < num_words; w += stride) {
        const uint64_t bit_base = w * 64ULL;
        uint64_t word = 0ULL;
        if (bit_base < out_nonnull) {
            const uint64_t rem = out_nonnull - bit_base;
            word = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
        }
        d_valid[w] = word;
    }
}

static int32_t LocalDictWeightsPrepareImpl(
    uint64_t table_hash, uint64_t ref_table_rows, uint32_t col_idx,
    const uint64_t *d_filter_bitmask_or_null, uint64_t row_count, uint64_t max_entries_cap,
    TenzzaLocalDictWeightsPlan *out_plan, void **out_handle, int32_t device_id) {
    if (!out_plan || !out_handle) return -1;
    const bool req_streaming = (out_plan->_pad[0] == 1u);
    const uint64_t req_chunk_max_bytes = req_streaming ? out_plan->out_bytes : 0ULL;
    std::memset(out_plan, 0, sizeof(*out_plan));
    *out_handle = nullptr;

    if (device_id != 0 || row_count == 0ULL || max_entries_cap == 0ULL) {
        return 1;
    }
    int cur_dev = -1;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev != 0) {
        if (hipSetDevice(0) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
    }

    auto entry = Store().Find(TenzzaColKey{table_hash, ref_table_rows, col_idx, 0u});
    if (!entry || entry->layout != TENZZA_COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
        return 1;
    }
    const GpuVarcharNativeCompCol &col = *entry->vnative;
    if (col.num_segs == 0u || col.h_segs.size() != col.num_segs || row_count > col.total_rows ||
        col.d_segs == nullptr) {
        return 1;
    }

    bool use_precomp = (d_filter_bitmask_or_null == nullptr && row_count == col.total_rows &&
                        col.d_local_weights != nullptr);
    const uint64_t count_slots_cap =
        std::min<uint64_t>(0x7FFFFFFFULL, std::max<uint64_t>(max_entries_cap, kLdMinCountSlotsCap));

    uint64_t covered_rows = 0ULL;
    uint64_t total_slots = 0ULL;
    uint32_t active_segs = 0u;
    bool need_idx = false;
    bool need_packed = false;
    std::vector<LocalDictSegPlan> seg_plans;
    std::vector<LocalDictEntryTile> entry_tiles;
    std::vector<LocalDictRowTile> row_tiles;
    seg_plans.reserve(col.num_segs);
    entry_tiles.reserve(col.num_segs);

    for (uint32_t s = 0u; s < col.num_segs && covered_rows < row_count; ++s) {
        const VarcharNativeSegDesc &seg = col.h_segs[s];
        if (seg.row_count == 0u) {
            continue;
        }
        if (seg.row_start != covered_rows) {
            return 1;
        }
        const uint64_t rem = row_count - covered_rows;
        const uint32_t active_rows =
            (static_cast<uint64_t>(seg.row_count) <= rem) ? seg.row_count
                                                          : static_cast<uint32_t>(rem);
        uint64_t seg_slots = 0ULL;
        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            seg_slots = 0ULL;
        } else if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT ||
                   (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                    (seg.has_symtable == 0u ||
                     (col.d_fsst_syms != nullptr && col.d_fsst_slens != nullptr)))) {
            if (seg.num_entries == 0u) {
                seg_slots = 0ULL;
                use_precomp = false;
            } else {
                seg_slots = static_cast<uint64_t>(seg.num_entries - 1u);
                if (seg_slots > 0ULL) {
                    need_idx = true;
                    if (seg.bit_width > 0u) need_packed = true;
                }
                if (use_precomp &&
                    (seg.weights_off > col.total_local_entries ||
                     static_cast<uint64_t>(seg.num_entries) >
                         col.total_local_entries - seg.weights_off)) {
                    use_precomp = false;
                }
            }
        } else if (seg.encoding == TENZZA_VNATIVE_SEG_FSST && seg.has_symtable == 0u) {
            // Constant empty-string segment (with optional validity bitmask).
            seg_slots = 1ULL;
            use_precomp = false;
        } else if (seg.encoding == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK ||
                   seg.encoding == TENZZA_VNATIVE_SEG_FALLBACK_FLAT) {
            seg_slots = static_cast<uint64_t>(active_rows);
            need_idx = true;
            use_precomp = false;
        } else {
            return 1;
        }

        if (seg_slots > count_slots_cap || total_slots > count_slots_cap - seg_slots) {
            return 1;
        }
        const uint32_t slot_base = static_cast<uint32_t>(total_slots);
        if (seg_slots > 0ULL) {
            const uint32_t n_ent = static_cast<uint32_t>(seg_slots);
            for (uint32_t off = 0u; off < n_ent; off += kLdEntryTileSize) {
                const uint32_t cnt = std::min<uint32_t>(kLdEntryTileSize, n_ent - off);
                entry_tiles.push_back(LocalDictEntryTile{s, 1u + off, cnt, slot_base});
            }
        }
        seg_plans.push_back(LocalDictSegPlan{s, active_rows, slot_base});
        total_slots += seg_slots;
        covered_rows += static_cast<uint64_t>(active_rows);
        active_segs = s + 1u;
    }

    if (covered_rows != row_count) {
        return 1;
    }
    if (need_idx && col.d_idx == nullptr) {
        return 1;
    }
    if (!use_precomp && need_packed && col.d_packed == nullptr) {
        return 1;
    }
    if (!use_precomp) {
        row_tiles.reserve(
            static_cast<size_t>((row_count + kLdRowTileSize - 1ULL) / kLdRowTileSize) +
            seg_plans.size());
        for (const LocalDictSegPlan &sp : seg_plans) {
            for (uint32_t off = 0u; off < sp.active_rows; off += kLdRowTileSize) {
                const uint32_t cnt = std::min<uint32_t>(kLdRowTileSize, sp.active_rows - off);
                row_tiles.push_back(LocalDictRowTile{sp.seg_idx, off, cnt, sp.slot_base});
            }
        }
        if (row_tiles.empty()) {
            return 1;
        }
    }

    const void *protect = entry.get();
    LocalDictDefaultStreamFence default_fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, 0);
    hipStream_t stream = (sc && sc.stream()) ? sc.stream() : nullptr;
    if (d_filter_bitmask_or_null != nullptr && stream != nullptr) {
        if (!default_fence.Wait(stream)) {
            return -1;
        }
    }

    struct HostScalarScratch {
        uint32_t last_flag;
        uint32_t last_pos;
        uint64_t null_weight;
        uint64_t last_off64;
        uint64_t last_len64;
    };
    HostScalarScratch stack_scalars{};
    HostScalarScratch *h_scalars = &stack_scalars;
    uint8_t *pinned_base = nullptr;
    size_t pinned_cap = 0u;
    size_t pinned_cursor = 0u;
    if (sc && sc.h_meta() != nullptr && sc.h_meta_cap() >= 256u) {
        h_scalars = reinterpret_cast<HostScalarScratch *>(sc.h_meta());
        std::memset(h_scalars, 0, sizeof(*h_scalars));
        pinned_base = sc.h_meta();
        pinned_cap = sc.h_meta_cap();
        pinned_cursor = 256u;
    }
    auto upload_async = [&](void *d_dst, const void *h_src, size_t nbytes) -> bool {
        if (nbytes == 0u) return true;
        if (pinned_base != nullptr && pinned_cursor <= pinned_cap &&
            nbytes <= pinned_cap - pinned_cursor) {
            uint8_t *stage = pinned_base + pinned_cursor;
            std::memcpy(stage, h_src, nbytes);
            pinned_cursor += Align256(nbytes);
            return hipMemcpyAsync(d_dst, stage, nbytes, hipMemcpyHostToDevice, stream) ==
                   hipSuccess;
        }
        return hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, stream) == hipSuccess;
    };

    LocalDictDevBuf d_null_weight;
    LocalDictDevBuf d_slot_weights;
    LocalDictDevBuf d_row_tiles;
    LocalDictDevBuf d_entry_tiles;
    LocalDictDevBuf d_slot_flags;
    LocalDictDevBuf d_slot_pos;
    LocalDictDevBuf d_scan_tmp;
    LocalDictDevBuf d_surv_len64;
    std::unique_ptr<LocalDictWeightsHandle> h;
    LocalDictStreamSyncGuard sync_guard{stream, false};

    if (!d_null_weight.Alloc<uint64_t>(1u, protect)) return -1;
    if (hipMemsetAsync(d_null_weight.ptr, 0, sizeof(uint64_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    sync_guard.dirty = true;

    if (use_precomp) {
        LocalDictSumPrecompNullWeightsKernel<<<1, 256, 0, stream>>>(
            col.d_segs, active_segs, col.d_local_weights, d_null_weight.As<uint64_t>());
    } else {
        if (total_slots > 0ULL) {
            if (!d_slot_weights.Alloc<uint32_t>(static_cast<size_t>(total_slots), protect)) {
                return -1;
            }
            if (hipMemsetAsync(d_slot_weights.ptr, 0,
                               static_cast<size_t>(total_slots) * sizeof(uint32_t),
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return -1;
            }
        }
        if (!d_row_tiles.Alloc<LocalDictRowTile>(row_tiles.size(), protect)) return -1;
        if (!upload_async(d_row_tiles.ptr, row_tiles.data(),
                          row_tiles.size() * sizeof(LocalDictRowTile))) {
            (void)hipGetLastError();
            return -1;
        }
        const uint32_t rgrid =
            std::min<uint32_t>(65535u, static_cast<uint32_t>(row_tiles.size()));
        LocalDictFilteredCountWeightsKernel<<<rgrid, 256, 0, stream>>>(
            col.d_segs, d_row_tiles.As<LocalDictRowTile>(),
            static_cast<uint32_t>(row_tiles.size()), col.d_packed, col.d_valid_bits,
            d_filter_bitmask_or_null, d_slot_weights.As<uint32_t>(),
            d_null_weight.As<uint64_t>());
    }

    uint64_t h_null_weight = 0ULL;
    uint64_t m_nonnull = 0ULL;

    if (total_slots > 0ULL) {
        if (!d_entry_tiles.Alloc<LocalDictEntryTile>(entry_tiles.size(), protect) ||
            !d_slot_flags.Alloc<uint32_t>(static_cast<size_t>(total_slots), protect) ||
            !d_slot_pos.Alloc<uint32_t>(static_cast<size_t>(total_slots), protect)) {
            return -1;
        }
        if (!upload_async(d_entry_tiles.ptr, entry_tiles.data(),
                          entry_tiles.size() * sizeof(LocalDictEntryTile))) {
            (void)hipGetLastError();
            return -1;
        }
        const uint32_t egrid =
            std::min<uint32_t>(65535u, static_cast<uint32_t>(entry_tiles.size()));
        if (use_precomp) {
            LocalDictMarkSurvivingKernel<true><<<egrid, 256, 0, stream>>>(
                col.d_segs, d_entry_tiles.As<LocalDictEntryTile>(),
                static_cast<uint32_t>(entry_tiles.size()), col.d_local_weights, nullptr,
                d_slot_flags.As<uint32_t>());
        } else {
            LocalDictMarkSurvivingKernel<false><<<egrid, 256, 0, stream>>>(
                col.d_segs, d_entry_tiles.As<LocalDictEntryTile>(),
                static_cast<uint32_t>(entry_tiles.size()), nullptr, d_slot_weights.As<uint32_t>(),
                d_slot_flags.As<uint32_t>());
        }

        size_t scan_temp_bytes = 0u;
        if (tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp_bytes, d_slot_flags.As<uint32_t>(),
                                        d_slot_pos.As<uint32_t>(), static_cast<size_t>(total_slots),
                                        stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        if (scan_temp_bytes > 0u && !d_scan_tmp.Alloc<uint8_t>(scan_temp_bytes, protect)) {
            return -1;
        }
        if (tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, scan_temp_bytes,
                                        d_slot_flags.As<uint32_t>(), d_slot_pos.As<uint32_t>(),
                                        static_cast<size_t>(total_slots), stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }

        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&h_scalars->last_flag, d_slot_flags.As<uint32_t>() + (total_slots - 1ULL),
                           sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&h_scalars->last_pos, d_slot_pos.As<uint32_t>() + (total_slots - 1ULL),
                           sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&h_scalars->null_weight, d_null_weight.ptr, sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = false;
        h_null_weight = h_scalars->null_weight;
        m_nonnull =
            static_cast<uint64_t>(h_scalars->last_pos) + static_cast<uint64_t>(h_scalars->last_flag);
    } else {
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&h_scalars->null_weight, d_null_weight.ptr, sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = false;
        h_null_weight = h_scalars->null_weight;
    }

    const uint8_t has_null = (h_null_weight > 0ULL) ? 1u : 0u;
    const uint64_t out_rows = m_nonnull + static_cast<uint64_t>(has_null);
    if (out_rows == 0ULL) {
        out_plan->out_rows = 0ULL;
        out_plan->out_bytes = 0ULL;
        out_plan->out_has_nulls = 0u;
        *out_handle = nullptr;
        return 0;
    }
    const bool is_forced = (max_entries_cap > row_count / 2ULL);
    const uint64_t effective_entries_cap =
        (!is_forced && row_count >= 16ULL)
            ? std::min<uint64_t>(max_entries_cap, row_count / 4ULL)
            : max_entries_cap;
    if (out_rows > effective_entries_cap) {
        return 1;
    }

    // Release counting/flag scratch back to pool before allocating compacted handle arrays.
    d_row_tiles.Reset();
    d_slot_flags.Reset();
    d_scan_tmp.Reset();

    h.reset(new LocalDictWeightsHandle());
    h->entry_pin = entry;
    h->out_rows = out_rows;
    h->out_nonnull = m_nonnull;
    h->out_has_nulls = has_null;

    if ((m_nonnull > 0ULL &&
         (!h->d_surv_seg.Alloc<uint32_t>(static_cast<size_t>(m_nonnull), protect) ||
          !h->d_surv_code.Alloc<uint32_t>(static_cast<size_t>(m_nonnull), protect))) ||
        !h->d_surv_weight.Alloc<int64_t>(static_cast<size_t>(out_rows), protect) ||
        !h->d_surv_len.Alloc<uint32_t>(static_cast<size_t>(out_rows), protect) ||
        !h->d_surv_off64.Alloc<uint64_t>(static_cast<size_t>(out_rows), protect) ||
        !d_surv_len64.Alloc<uint64_t>(static_cast<size_t>(out_rows), protect)) {
        return -1;
    }

    sync_guard.dirty = true;
    if (m_nonnull > 0ULL) {
        const uint32_t egrid =
            std::min<uint32_t>(65535u, static_cast<uint32_t>(entry_tiles.size()));
        if (use_precomp) {
            LocalDictCompactSurvivingMetaKernel<true><<<egrid, 256, 0, stream>>>(
                col.d_segs, d_entry_tiles.As<LocalDictEntryTile>(),
                static_cast<uint32_t>(entry_tiles.size()), col.d_idx, col.d_bytes, col.d_fsst_slens,
                col.d_local_weights, nullptr, d_slot_pos.As<uint32_t>(),
                h->d_surv_seg.As<uint32_t>(), h->d_surv_code.As<uint32_t>(),
                h->d_surv_weight.As<int64_t>(), h->d_surv_len.As<uint32_t>(),
                d_surv_len64.As<uint64_t>());
        } else {
            LocalDictCompactSurvivingMetaKernel<false><<<egrid, 256, 0, stream>>>(
                col.d_segs, d_entry_tiles.As<LocalDictEntryTile>(),
                static_cast<uint32_t>(entry_tiles.size()), col.d_idx, col.d_bytes, col.d_fsst_slens,
                nullptr, d_slot_weights.As<uint32_t>(), d_slot_pos.As<uint32_t>(),
                h->d_surv_seg.As<uint32_t>(), h->d_surv_code.As<uint32_t>(),
                h->d_surv_weight.As<int64_t>(), h->d_surv_len.As<uint32_t>(),
                d_surv_len64.As<uint64_t>());
        }
    }
    if (has_null != 0u) {
        LocalDictWriteNullRowMetaKernel<<<1, 1, 0, stream>>>(
            m_nonnull, h_null_weight, h->d_surv_weight.As<int64_t>(), h->d_surv_len.As<uint32_t>(),
            d_surv_len64.As<uint64_t>());
    }

    size_t off_temp_bytes = 0u;
    if (tenzza::runtime::prim::ExclusiveSum(nullptr, off_temp_bytes, d_surv_len64.As<uint64_t>(),
                                    h->d_surv_off64.As<uint64_t>(), static_cast<size_t>(out_rows),
                                    stream) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    if (off_temp_bytes > 0u && !d_scan_tmp.Alloc<uint8_t>(off_temp_bytes, protect)) {
        return -1;
    }
    if (tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, off_temp_bytes, d_surv_len64.As<uint64_t>(),
                                    h->d_surv_off64.As<uint64_t>(), static_cast<size_t>(out_rows),
                                    stream) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }

    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&h_scalars->last_off64, h->d_surv_off64.As<uint64_t>() + (out_rows - 1ULL),
                       sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(&h_scalars->last_len64, d_surv_len64.As<uint64_t>() + (out_rows - 1ULL),
                       sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    sync_guard.dirty = false;

    const uint64_t total_vram = CachedLdTotalVramBytes();
    const uint64_t hard_cap = (total_vram >= (40ULL << 30))
                                  ? kLdLargeGpuMaxFlatVarcharBytes
                                  : kLdSmallGpuMaxFlatVarcharBytes;
    auto &arb = tenzza::runtime::GetDeviceContext(0).Arbitrator();
    const uint64_t explicit_b = arb.ExplicitBudgetBytes();
    const uint64_t eff_budget = (explicit_b > 0ULL) ? explicit_b : arb.EffectiveBudgetBytes();
    TenzzaMemoryArbitratorStats mstats{};
    arb.GetStats(&mstats);
    const uint64_t cur_committed =
        mstats.store_live_bytes + mstats.query_live_bytes + mstats.scratch_live_bytes;
    size_t hip_free = 0u, hip_total = 0u;
    uint64_t phys_avail = (total_vram > cur_committed) ? (total_vram - cur_committed) : 0ULL;
    if (hipMemGetInfo(&hip_free, &hip_total) == hipSuccess) {
        phys_avail = static_cast<uint64_t>(hip_free) + arb.CachedIdleBytes();
    } else {
        (void)hipGetLastError();
    }
    const uint64_t budget_avail =
        (eff_budget > cur_committed) ? (eff_budget - cur_committed) : 0ULL;
    const uint64_t avail = (eff_budget > 0ULL) ? std::min<uint64_t>(budget_avail, phys_avail)
                                               : phys_avail;
    uint64_t max_flat_bytes = 0ULL;
    if (avail > kLdHeadroomSafetyMarginBytes) {
        const uint64_t headroom = avail - kLdHeadroomSafetyMarginBytes;
        // Downstream A3 holds input dict + transformed key + agg scratch (~3x out_bytes peak).
        max_flat_bytes = std::min<uint64_t>(hard_cap, headroom / 3ULL);
    } else if (avail >= (256ULL << 20)) {
        // Still allow small low-cardinality dictionaries under tight synthetic budgets.
        max_flat_bytes = std::min<uint64_t>(16ULL << 20, avail / 8ULL);
    }
    const uint64_t out_bytes = h_scalars->last_off64 + h_scalars->last_len64;
    if (out_bytes < h_scalars->last_off64) {
        return 1;
    }
    const bool use_streaming = req_streaming && (out_bytes > max_flat_bytes);
    if (!use_streaming && out_bytes > max_flat_bytes) {
        return 1;
    }
    if (use_streaming) {
        const uint64_t safe_chunk_cap =
            std::max<uint64_t>(64ULL << 20,
                               std::min<uint64_t>(
                                   req_chunk_max_bytes > 0ULL ? req_chunk_max_bytes : (384ULL << 20),
                                   std::max<uint64_t>(64ULL << 20, max_flat_bytes / 2ULL)));
        h->streaming_mode = true;
        h->stream_chunk_max_bytes = safe_chunk_cap;
        h->stream_cursor_row = 0ULL;
        h->stream_chunk_prepared = false;
        out_plan->_pad[0] = 1u;
    }

    h->out_bytes = out_bytes;
    out_plan->out_rows = out_rows;
    out_plan->out_bytes = out_bytes;
    out_plan->out_has_nulls = has_null;
    *out_handle = static_cast<void *>(h.release());
    return 0;
}

static int32_t LocalDictWeightsMaterializeImpl(
    void *handle, void *d_varchar_bytes, uint32_t *d_varchar_offsets, uint32_t *d_varchar_lengths,
    uint64_t *d_varchar_valid, int64_t *d_weights, int32_t device_id) {
    if (!handle || device_id != 0) {
        return -1;
    }
    int cur_dev = -1;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev != 0) {
        if (hipSetDevice(0) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
    }

    auto *h = static_cast<LocalDictWeightsHandle *>(handle);
    // Targeted entry-ID gather prepare mode:
    // (nullptr, d_hit_ids_u32, nullptr, nullptr, host_u64x3{cmd=~1ULL, num_hits, 0})
    if (d_varchar_bytes == nullptr && d_varchar_offsets != nullptr &&
        d_varchar_lengths == nullptr && d_varchar_valid == nullptr && d_weights != nullptr) {
        auto *h_io = reinterpret_cast<uint64_t *>(d_weights);
        if (h_io[0] != ~1ULL || !h->entry_pin || !h->entry_pin->vnative) return -1;
        const uint64_t num_hits = h_io[1];
        if (num_hits == 0ULL || num_hits > h->out_rows) {
            h->gather_prepared = false;
            h_io[0] = 0ULL;
            h_io[1] = 0ULL;
            h_io[2] = 0ULL;
            return (num_hits == 0ULL) ? 1 : -1;
        }
        const void *protect = h->entry_pin.get();
        LocalDictDefaultStreamFence default_fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, 0);
        hipStream_t stream = (sc && sc.stream()) ? sc.stream() : nullptr;
        if (stream != nullptr && !default_fence.Wait(stream)) return -1;
        LocalDictStreamSyncGuard sync_guard{stream, false};

        LocalDictDevBuf d_len64, d_scan_tmp, d_has_null;
        if (!h->d_gather_ids.Alloc<uint32_t>(static_cast<size_t>(num_hits), protect) ||
            !h->d_gather_len.Alloc<uint32_t>(static_cast<size_t>(num_hits), protect) ||
            !h->d_gather_off64.Alloc<uint64_t>(static_cast<size_t>(num_hits), protect) ||
            !h->d_gather_weight.Alloc<int64_t>(static_cast<size_t>(num_hits), protect) ||
            !d_len64.Alloc<uint64_t>(static_cast<size_t>(num_hits), protect) ||
            !d_has_null.Alloc<uint32_t>(1u, protect)) {
            return -1;
        }
        if (hipMemcpyAsync(h->d_gather_ids.ptr, d_varchar_offsets,
                           static_cast<size_t>(num_hits) * sizeof(uint32_t),
                           hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_has_null.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = true;
        const uint32_t ggrid = std::max<uint32_t>(
            1u, std::min<uint32_t>(65535u, static_cast<uint32_t>((num_hits + 255ULL) / 256ULL)));
        LocalDictGatherMetaKernel<<<ggrid, 256, 0, stream>>>(
            h->d_gather_ids.As<uint32_t>(), num_hits, h->out_rows, h->out_nonnull,
            h->d_surv_len.As<uint32_t>(), h->d_surv_weight.As<int64_t>(),
            h->d_gather_len.As<uint32_t>(), d_len64.As<uint64_t>(),
            h->d_gather_weight.As<int64_t>(), d_has_null.As<uint32_t>());
        size_t temp_b = 0u;
        if (tenzza::runtime::prim::ExclusiveSum(
                nullptr, temp_b, d_len64.As<uint64_t>(), h->d_gather_off64.As<uint64_t>(),
                static_cast<size_t>(num_hits), stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        if (temp_b > 0u && !d_scan_tmp.Alloc<uint8_t>(temp_b, protect)) return -1;
        if (tenzza::runtime::prim::ExclusiveSum(
                d_scan_tmp.ptr, temp_b, d_len64.As<uint64_t>(), h->d_gather_off64.As<uint64_t>(),
                static_cast<size_t>(num_hits), stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        uint64_t last_off = 0ULL, last_len = 0ULL;
        uint32_t has_null = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&last_off, h->d_gather_off64.As<uint64_t>() + (num_hits - 1ULL),
                           sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&last_len, d_len64.As<uint64_t>() + (num_hits - 1ULL), sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&has_null, d_has_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = false;
        const uint64_t total_b = last_off + last_len;
        if (total_b < last_off || total_b > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            h->gather_prepared = false;
            return -1;
        }
        h->gather_prepared = true;
        h->gather_rows = num_hits;
        h->gather_bytes = total_b;
        h->gather_has_nulls = (has_null != 0u) ? 1u : 0u;
        h_io[0] = num_hits;
        h_io[1] = total_b;
        h_io[2] = static_cast<uint64_t>(h->gather_has_nulls);
        return 0;
    }

    // Targeted entry-ID gather materialize (only decompresses the prepared subset of entries).
    if (h->gather_prepared && d_varchar_offsets != nullptr && d_varchar_lengths != nullptr &&
        d_weights != nullptr) {
        if (!h->entry_pin || !h->entry_pin->vnative) return -1;
        const uint64_t grows = h->gather_rows;
        const uint64_t gbytes = h->gather_bytes;
        if (gbytes > 0ULL && d_varchar_bytes == nullptr) return -1;
        const GpuVarcharNativeCompCol &col = *h->entry_pin->vnative;
        LocalDictDefaultStreamFence default_fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, 0);
        hipStream_t stream = (sc && sc.stream()) ? sc.stream() : nullptr;
        if (stream != nullptr && !default_fence.Wait(stream)) return -1;
        LocalDictStreamSyncGuard sync_guard{stream, false};
        if (hipMemcpyAsync(d_weights, h->d_gather_weight.ptr,
                           static_cast<size_t>(grows) * sizeof(int64_t), hipMemcpyDeviceToDevice,
                           stream) != hipSuccess ||
            hipMemcpyAsync(d_varchar_lengths, h->d_gather_len.ptr,
                           static_cast<size_t>(grows) * sizeof(uint32_t), hipMemcpyDeviceToDevice,
                           stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = true;
        const uint32_t grid = std::max<uint32_t>(
            1u, std::min<uint32_t>(65535u, static_cast<uint32_t>((grows + 255ULL) / 256ULL)));
        LocalDictMaterializeGatherKernel<<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_idx, col.d_bytes, col.d_fsst_syms, col.d_fsst_slens,
            h->d_surv_seg.As<uint32_t>(), h->d_surv_code.As<uint32_t>(),
            h->d_gather_ids.As<uint32_t>(), h->d_gather_len.As<uint32_t>(),
            h->d_gather_off64.As<uint64_t>(), grows, h->out_nonnull, gbytes,
            static_cast<uint8_t *>(d_varchar_bytes), d_varchar_offsets);
        if (d_varchar_valid != nullptr) {
            const uint64_t num_words = (grows + 63ULL) / 64ULL;
            const uint32_t vgrid = std::max<uint32_t>(
                1u, std::min<uint32_t>(65535u, static_cast<uint32_t>((num_words + 255ULL) / 256ULL)));
            LocalDictFillGatherValidMaskKernel<<<vgrid, 256, 0, stream>>>(
                h->d_gather_ids.As<uint32_t>(), grows, h->out_nonnull, d_varchar_valid);
        }
        if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = false;
        h->gather_prepared = false;
        h->d_gather_ids.Reset();
        h->d_gather_len.Reset();
        h->d_gather_off64.Reset();
        h->d_gather_weight.Reset();
        return 0;
    }

    if (h->streaming_mode) {
        if (!h->entry_pin || !h->entry_pin->vnative) return -1;
        // Query-next-chunk mode: (nullptr, nullptr, nullptr, nullptr, host_u64x3)
        if (d_varchar_bytes == nullptr && d_varchar_offsets == nullptr &&
            d_varchar_lengths == nullptr && d_varchar_valid == nullptr && d_weights != nullptr) {
            auto *h_out = reinterpret_cast<uint64_t *>(d_weights);
            if (h_out[0] == ~0ULL) {
                h->stream_cursor_row = 0ULL;
                h->stream_chunk_prepared = false;
                h->gather_prepared = false;
                h_out[0] = 0ULL;
                return 0;
            }
            if (h->stream_cursor_row >= h->out_rows) {
                h_out[0] = 0ULL;
                h_out[1] = 0ULL;
                h_out[2] = 0ULL;
                h->stream_chunk_prepared = false;
                return 1;
            }
            LocalDictDefaultStreamFence default_fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
                tenzza::runtime::arena_pool::ExecLane::FAST, 0u, 0);
            hipStream_t stream = (sc && sc.stream()) ? sc.stream() : nullptr;
            if (stream != nullptr && !default_fence.Wait(stream)) return -1;
            LocalDictStreamSyncGuard sync_guard{stream, false};
            LocalDictDevBuf d_meta;
            if (!d_meta.Alloc<uint64_t>(4u, h->entry_pin.get())) return -1;
            constexpr uint64_t kMaxStreamChunkRows = 4194304ULL;
            LocalDictPlanNextSliceKernel<<<1, 1, 0, stream>>>(
                h->d_surv_off64.As<uint64_t>(), h->d_surv_len.As<uint32_t>(), h->out_rows,
                h->out_nonnull, h->stream_cursor_row, h->stream_chunk_max_bytes,
                kMaxStreamChunkRows, d_meta.As<uint64_t>());
            sync_guard.dirty = true;
            uint64_t meta[4]{0ULL, 0ULL, 0ULL, 0ULL};
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(meta, d_meta.ptr, sizeof(meta), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return -1;
            }
            sync_guard.dirty = false;
            if (meta[0] == 0ULL) return 1;
            h->stream_next_row = h->stream_cursor_row + meta[0];
            h->stream_chunk_bytes = meta[1];
            h->stream_chunk_has_nulls = (meta[2] != 0ULL) ? 1u : 0u;
            h->stream_chunk_base_off64 = meta[3];
            h->stream_chunk_prepared = true;
            h_out[0] = meta[0];
            h_out[1] = meta[1];
            h_out[2] = meta[2];
            return 0;
        }
        // Materialize prepared streaming slice [stream_cursor_row .. stream_next_row)
        if (!h->stream_chunk_prepared || !d_varchar_offsets || !d_varchar_lengths || !d_weights) {
            return -1;
        }
        const uint64_t row_start = h->stream_cursor_row;
        const uint64_t chunk_rows = h->stream_next_row - row_start;
        const uint64_t chunk_bytes = h->stream_chunk_bytes;
        if (chunk_bytes > 0ULL && d_varchar_bytes == nullptr) return -1;
        const GpuVarcharNativeCompCol &col = *h->entry_pin->vnative;
        LocalDictDefaultStreamFence default_fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, 0);
        hipStream_t stream = (sc && sc.stream()) ? sc.stream() : nullptr;
        if (stream != nullptr && !default_fence.Wait(stream)) return -1;
        LocalDictStreamSyncGuard sync_guard{stream, false};
        if (hipMemcpyAsync(d_weights, h->d_surv_weight.As<int64_t>() + row_start,
                           static_cast<size_t>(chunk_rows) * sizeof(int64_t),
                           hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_varchar_lengths, h->d_surv_len.As<uint32_t>() + row_start,
                           static_cast<size_t>(chunk_rows) * sizeof(uint32_t),
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = true;
        const uint32_t grid = std::max<uint32_t>(
            1u, std::min<uint32_t>(65535u, static_cast<uint32_t>((chunk_rows + 255ULL) / 256ULL)));
        LocalDictMaterializeSliceKernel<<<grid, 256, 0, stream>>>(
            col.d_segs, col.d_idx, col.d_bytes, col.d_fsst_syms, col.d_fsst_slens,
            h->d_surv_seg.As<uint32_t>(), h->d_surv_code.As<uint32_t>(),
            h->d_surv_len.As<uint32_t>(), h->d_surv_off64.As<uint64_t>(), row_start, chunk_rows,
            h->out_nonnull, h->stream_chunk_base_off64, chunk_bytes,
            static_cast<uint8_t *>(d_varchar_bytes), d_varchar_offsets);
        if (d_varchar_valid != nullptr) {
            const uint64_t slice_nonnull =
                (row_start < h->out_nonnull)
                    ? std::min<uint64_t>(chunk_rows, h->out_nonnull - row_start)
                    : 0ULL;
            const uint64_t num_words = (chunk_rows + 63ULL) / 64ULL;
            const uint32_t vgrid = std::max<uint32_t>(
                1u, std::min<uint32_t>(65535u, static_cast<uint32_t>((num_words + 255ULL) / 256ULL)));
            LocalDictFillValidMaskKernel<<<vgrid, 256, 0, stream>>>(chunk_rows, slice_nonnull,
                                                                    d_varchar_valid);
        }
        if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        sync_guard.dirty = false;
        h->stream_cursor_row = h->stream_next_row;
        h->stream_chunk_prepared = false;
        return 0;
    }

    if (!d_varchar_offsets || !d_varchar_lengths || !d_weights) return -1;
    if (h->out_rows == 0ULL) return 0;
    if (!h->entry_pin || !h->entry_pin->vnative) return -1;
    if (h->out_bytes > 0ULL && d_varchar_bytes == nullptr) return -1;

    const GpuVarcharNativeCompCol &col = *h->entry_pin->vnative;
    LocalDictDefaultStreamFence default_fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, 0);
    hipStream_t stream = (sc && sc.stream()) ? sc.stream() : nullptr;
    if (stream != nullptr && !default_fence.Wait(stream)) {
        return -1;
    }
    LocalDictStreamSyncGuard sync_guard{stream, false};

    if (hipMemcpyAsync(d_weights, h->d_surv_weight.ptr,
                       static_cast<size_t>(h->out_rows) * sizeof(int64_t),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_varchar_lengths, h->d_surv_len.ptr,
                       static_cast<size_t>(h->out_rows) * sizeof(uint32_t),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    sync_guard.dirty = true;

    const uint32_t grid = std::max<uint32_t>(
        1u, std::min<uint32_t>(65535u, static_cast<uint32_t>((h->out_rows + 255ULL) / 256ULL)));
    LocalDictMaterializeKernel<<<grid, 256, 0, stream>>>(
        col.d_segs, col.d_idx, col.d_bytes, col.d_fsst_syms, col.d_fsst_slens,
        h->d_surv_seg.As<uint32_t>(), h->d_surv_code.As<uint32_t>(), h->d_surv_len.As<uint32_t>(),
        h->d_surv_off64.As<uint64_t>(), h->out_rows, h->out_nonnull, h->out_bytes,
        static_cast<uint8_t *>(d_varchar_bytes), d_varchar_offsets);

    if (d_varchar_valid != nullptr) {
        const uint64_t num_words = (h->out_rows + 63ULL) / 64ULL;
        const uint32_t vgrid = std::max<uint32_t>(
            1u, std::min<uint32_t>(65535u, static_cast<uint32_t>((num_words + 255ULL) / 256ULL)));
        LocalDictFillValidMaskKernel<<<vgrid, 256, 0, stream>>>(h->out_rows, h->out_nonnull,
                                                                d_varchar_valid);
    }

    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    sync_guard.dirty = false;
    return 0;
}

static void LocalDictWeightsDestroyImpl(void *handle) {
    delete static_cast<LocalDictWeightsHandle *>(handle);
}

__global__ void WarmupColumnStoreLocalDictWeightsNoopKernel() {}

} // namespace

namespace tenzza::storage::internal {
void DrainLocalDictScratchPool() {
    LocalDictScratchPool::Instance().DrainAll();
}

void WarmupColumnStoreLocalDictWeightsModule(hipStream_t stream) {
    WarmupColumnStoreLocalDictWeightsNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tenzza::storage::internal

extern "C" int32_t tenzza_storage_local_dict_weights_prepare(
    uint64_t table_hash, uint64_t ref_table_rows, uint32_t col_idx,
    const uint64_t *d_filter_bitmask_or_null, uint64_t row_count, uint64_t max_entries_cap,
    TenzzaLocalDictWeightsPlan *out_plan, void **out_handle, int32_t device_id) {
    return LocalDictWeightsPrepareImpl(table_hash, ref_table_rows, col_idx,
                                       d_filter_bitmask_or_null, row_count, max_entries_cap,
                                       out_plan, out_handle, device_id);
}

extern "C" int32_t tenzza_storage_local_dict_weights_materialize(
    void *handle, void *d_varchar_bytes, uint32_t *d_varchar_offsets, uint32_t *d_varchar_lengths,
    uint64_t *d_varchar_valid, int64_t *d_weights, int32_t device_id) {
    return LocalDictWeightsMaterializeImpl(handle, d_varchar_bytes, d_varchar_offsets,
                                           d_varchar_lengths, d_varchar_valid, d_weights,
                                           device_id);
}

extern "C" void tenzza_storage_local_dict_weights_destroy(void *handle) {
    LocalDictWeightsDestroyImpl(handle);
}
