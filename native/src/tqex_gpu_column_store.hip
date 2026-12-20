// SPDX-License-Identifier: Apache-2.0
// General-purpose GPU Resident Column Store + Zero-Malloc Reusable Scratch Arena +
// Streaming GPU Global Dictionary Builder + Core Resident TileLang TCR GPU Operators.
// Zero LibTorch dependency; compiles identically for NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#include "tqex_gpu_column_store_internal.hpp"
#include "runtime/tcr_workspace_policy.hpp"
#include "tqex_fast_pool.hpp"
#include "tqex_gpu_codec_c_api.h"
#include "runtime/tcr_prim_compat.hpp"

#include <list>
#include <thread>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace tqex_gpu_zstd {
void WarmupGpuZstdModule(hipStream_t stream);
} // namespace tqex_gpu_zstd

namespace tqex_fast_pool {
void DrainIdleDeviceStaging();
bool HasIdleDeviceStaging();
} // namespace tqex_fast_pool

namespace tqex_gpu_store_internal {
void WarmupTzdbCodecModule(hipStream_t stream);
void DrainIdleTzdbCodecWorkspaces();
void DrainFixedCompMruFlatCache();
void WarmupFixedCompModule(hipStream_t stream);
void WarmupVarcharNativeModule(hipStream_t stream);
void WarmupSparseRgModule(hipStream_t stream);
void WarmupFilteredTopnGroupedModule(hipStream_t stream);
void WarmupGroupedDistinctPairModule(hipStream_t stream);
void WarmupGroupedMultiAggModule(hipStream_t stream);
void WarmupStringGroupedAggModule(hipStream_t stream);
void WarmupTcrFusedApiModule(hipStream_t stream);
void WarmupTcrStringFusedApiModule(hipStream_t stream);
} // namespace tqex_gpu_store_internal

namespace {

// ============================================================================
// 0. Portable Multi-Block GPU Exclusive Prefix Sum (up to 16M rows, wave32/64 safe)
// ============================================================================
__global__ void Scan256Kernel(const uint32_t *__restrict__ in,
                              uint32_t *__restrict__ out,
                              uint32_t *__restrict__ blk_sums,
                              uint32_t n) {
    __shared__ uint32_t s[256];
    const uint32_t tx = threadIdx.x;
    const uint32_t i = blockIdx.x * 256u + tx;
    const uint32_t v = (i < n) ? in[i] : 0u;
    s[tx] = v;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint32_t add = (tx >= off) ? s[tx - off] : 0u;
        __syncthreads();
        s[tx] += add;
        __syncthreads();
    }
    if (i < n) out[i] = s[tx] - v;
    if (tx == 255u && blk_sums) blk_sums[blockIdx.x] = s[255u];
}

__global__ void AddBlkOffKernel(uint32_t *__restrict__ out,
                                const uint32_t *__restrict__ blk_offs,
                                const uint32_t *__restrict__ blk_sums,
                                uint32_t n, uint32_t num_blks) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        out[i] += blk_offs[blockIdx.x];
    }
    if (i == n - 1u) {
        out[n] = blk_offs[num_blks - 1u] + blk_sums[num_blks - 1u];
    }
}

__global__ void AddMidOffKernel(uint32_t *__restrict__ mid_offs,
                                const uint32_t *__restrict__ top_offs,
                                uint32_t mid_n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < mid_n) {
        mid_offs[i] += top_offs[blockIdx.x];
    }
}

__global__ void TqexWarmupNoopKernel() {}

} // namespace

// ============================================================================
// 1. Shared Internal Singletons & Primitives (declared in _internal.hpp)
// ============================================================================
namespace tqex_gpu_store_internal {

static void DrainLocalDictScratchPool();

static void TryTrimOptionalTcrPool(int device_id, size_t keep_bytes = 0u) {
    (void)device_id;
#if !defined(_WIN32)
    typedef void (*TcrPoolTrimFn)(size_t);
    static TcrPoolTrimFn s_trim_fn = []() -> TcrPoolTrimFn {
        void *sym = dlsym(RTLD_DEFAULT, "tqex_tcr_pool_trim_v1");
        if (!sym) {
            Dl_info info{};
            if (dladdr(reinterpret_cast<const void *>(&TryTrimOptionalTcrPool), &info) != 0 &&
                info.dli_fname != nullptr) {
                if (void *self_handle = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                    sym = dlsym(self_handle, "tqex_tcr_pool_trim_v1");
                    dlclose(self_handle);
                }
            }
        }
        TcrPoolTrimFn fn = nullptr;
        if (sym) std::memcpy(&fn, &sym, sizeof(fn));
        return fn;
    }();
    if (s_trim_fn) {
        s_trim_fn(keep_bytes);
    }
#else
    (void)keep_bytes;
#endif
}

void DrainNonTcrIdleScratchPools() {
    DrainFixedCompMruFlatCache();
    DrainLocalDictScratchPool();
    DrainIdleTzdbCodecWorkspaces();
    tqex_fast_pool::DrainIdleDeviceStaging();
}

void DrainAllIdleScratchPools(int device_id = 0) {
    DrainNonTcrIdleScratchPools();
    TryTrimOptionalTcrPool(device_id);
}

void TrimIdlePoolsIfStoreWouldEvict(size_t incoming_bytes) {
    bool would_evict = false;
    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        const size_t limit = Store().Budget();
        would_evict = (incoming_bytes > limit || Store().used_bytes > limit - incoming_bytes);
    }
    if (would_evict) {
        DrainAllIdleScratchPools(0);
    }
}

void EvictStoreForBudgetOutsideLock(size_t incoming_bytes) {
    TrimIdlePoolsIfStoreWouldEvict(incoming_bytes);
    std::vector<std::shared_ptr<void>> garbage;
    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        Store().EvictForLocked(incoming_bytes, garbage);
    }
    garbage.clear();
}

static uint64_t CachedDevice0TotalVramBytes() {
    return tqex_hw::GetGpuDeviceProfile(0).total_vram_bytes;
}

static size_t ComputeCoordinatedStoreBudget() {
    if (const char *env = std::getenv("TQEX_GPU_STORE_BUDGET_BYTES")) {
        const uint64_t v = std::strtoull(env, nullptr, 10);
        if (v >= (256ULL << 20)) {
            return static_cast<size_t>(v);
        }
    }
    size_t free_b = 0u, total_b = 0u;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
        (void)hipGetLastError();
        return 0u;
    }
    const auto &profile = tqex_hw::GetGpuDeviceProfile(0);
    const uint64_t total_u64 = static_cast<uint64_t>(total_b);
    const uint64_t total_gib = total_u64 >> 30;
    // Scale smoothly from 70% on compact GPUs up to 80% on large-VRAM GPUs with no hard cliff.
    const uint64_t ratio_pct =
        70ULL + std::clamp<uint64_t>(
                    (total_gib > 16ULL) ? ((total_gib - 16ULL) * 10ULL) / 48ULL : 0ULL,
                    0ULL, 10ULL);
    const size_t total_cap = static_cast<size_t>((total_u64 * ratio_pct) / 100ULL);
    const size_t free_reserve = static_cast<size_t>(std::max<uint64_t>(
        profile.ScratchReserveBytes(), std::min<uint64_t>(4ULL << 30, total_u64 / 16ULL)));
    const size_t free_cap = (free_b > free_reserve) ? (free_b - free_reserve) : (free_b / 2u);
    return std::max<size_t>(256ULL << 20, std::min<size_t>(total_cap, free_cap));
}

static void EnsureCoordinatedStoreBudget() {
    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        if (Store().budget_bytes > 0u) return;
    }
    const size_t computed = ComputeCoordinatedStoreBudget();
    if (computed > 0u) {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        if (Store().budget_bytes == 0u) {
            Store().budget_bytes = computed;
        }
    }
}

// Proactive OS free-VRAM headroom guard strictly OUTSIDE Store().mu.
// Called ONLY on cold column uploads and large scratch pool misses (NEVER on hot Find() hits).
static void EnsureVramHeadroomOutsideLock(size_t incoming_bytes, uint64_t raw_reserve,
                                          const void *protect = nullptr) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
    }
    EnsureCoordinatedStoreBudget();
    size_t free_b = 0u, total_b = 0u;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
        (void)hipGetLastError();
        return;
    }
    const uint64_t total_u64 = static_cast<uint64_t>(total_b);
    const uint64_t reserve = std::min<uint64_t>(raw_reserve, total_u64 / 3ULL);
    const uint64_t inc_u64 = static_cast<uint64_t>(incoming_bytes);
    const uint64_t soft_reserve = tqex_workspace::SoftHeadroomBytes(total_u64, reserve);
    const uint64_t soft_need =
        (inc_u64 <= std::numeric_limits<uint64_t>::max() - soft_reserve)
            ? (inc_u64 + soft_reserve)
            : inc_u64;
    if (static_cast<uint64_t>(free_b) < soft_need) {
        DrainNonTcrIdleScratchPools();
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
            (void)hipGetLastError();
            return;
        }
        if (static_cast<uint64_t>(free_b) < soft_need) {
            const size_t soft_keep = static_cast<size_t>(
                std::min<uint64_t>(1024ULL << 20, total_u64 / 24ULL));
            TryTrimOptionalTcrPool(0, soft_keep);
            if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
                (void)hipGetLastError();
                return;
            }
        }
    }
    const uint64_t need =
        (inc_u64 <= std::numeric_limits<uint64_t>::max() - reserve) ? (inc_u64 + reserve) : inc_u64;
    if (static_cast<uint64_t>(free_b) >= need) {
        return;
    }
    // Reclaim non-TCR idle scratch pools (FixedCompMru, LocalDict, TzdbCodec, FastPool device
    // staging) first, and only trim TcrPool slabs if OS free VRAM is still below target headroom.
    DrainNonTcrIdleScratchPools();
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
        (void)hipGetLastError();
        return;
    }
    if (static_cast<uint64_t>(free_b) >= need) {
        return;
    }
    TryTrimOptionalTcrPool(0);
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
        (void)hipGetLastError();
        return;
    }
    if (static_cast<uint64_t>(free_b) >= need) {
        return;
    }
    const uint64_t deficit = need - static_cast<uint64_t>(free_b);
    if (protect == nullptr) {
        (void)Store().EvictToFree(deficit);
        return;
    }
    std::vector<std::shared_ptr<void>> garbage;
    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        uint64_t freed = 0ULL;
        while (freed < deficit) {
            const size_t before = Store().used_bytes;
            if (!Store().EvictOneOldestLocked(garbage, protect)) break;
            const size_t after = Store().used_bytes;
            freed += (before > after) ? static_cast<uint64_t>(before - after) : 1ULL;
        }
    }
    garbage.clear();
}

static void EnsureColdUploadVramHeadroom(size_t incoming_bytes) {
    const uint64_t total_u64 = CachedDevice0TotalVramBytes();
    const uint64_t reserve =
        (total_u64 > 0ULL)
            ? std::clamp<uint64_t>(total_u64 / 24ULL, 512ULL << 20, 4096ULL << 20)
            : (1024ULL << 20);
    EnsureVramHeadroomOutsideLock(incoming_bytes, reserve, nullptr);
}

// Reclaims idle fast-pool device staging buffers after cold uploads when resident store
// approaches its budget and physical free VRAM dips near the safety reserve window.
static void MaybeDrainIdleFastPoolAfterColdUpload() {
    if (!tqex_fast_pool::HasIdleDeviceStaging()) {
        return;
    }
    const auto &profile = tqex_hw::GetGpuDeviceProfile(0);
    size_t used_now = 0u;
    size_t budget_now = 0u;
    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        used_now = Store().used_bytes;
        budget_now = Store().Budget();
    }
    if (budget_now == 0u || used_now < (budget_now * 70u) / 100u) {
        return;
    }
    size_t free_b = 0u, total_b = 0u;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        (void)hipGetLastError();
        return;
    }
    const uint64_t low_watermark =
        std::max<uint64_t>(profile.ScratchReserveBytes() * 2ULL, 2240ULL << 20);
    if (static_cast<uint64_t>(free_b) < low_watermark) {
        tqex_fast_pool::DrainIdleDeviceStaging();
    }
}

static void StoreBudgetEvictForArena(size_t target_free_bytes) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
    }
    if (target_free_bytes == 0u) {
        // Genuine hipMalloc OOM recovery: drain idle scratch pools (FixedCompMru, LocalDict,
        // TzdbCodec, FastPool, TcrPool) FIRST; evict a warm resident store column only if idle
        // reclamation yielded no additional free VRAM.
        size_t free_before = 0u, total_b = 0u;
        const bool had_before =
            (hipMemGetInfo(&free_before, &total_b) == hipSuccess && total_b > 0u);
        if (!had_before) {
            (void)hipGetLastError();
        }
        DrainAllIdleScratchPools(0);
        if (had_before) {
            size_t free_after = 0u;
            if (hipMemGetInfo(&free_after, &total_b) == hipSuccess && free_after > free_before) {
                return;
            }
            (void)hipGetLastError();
        }
        std::vector<std::shared_ptr<void>> garbage;
        {
            tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(Store().mu);
            (void)Store().EvictOneOldestLocked(garbage);
        }
        garbage.clear();
        return;
    }

    // Proactive physical free-VRAM headroom request for a transient scratch borrow:
    // NEVER evict resident store columns simply because store_used + B > store_budget when
    // physical free VRAM is already sufficient. Drain idle MRU/scratch/TCR pools first,
    // and evict only the remaining physical free-VRAM deficit if still insufficient.
    size_t free_b = 0u, total_b = 0u;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b >= target_free_bytes) {
        return;
    }
    (void)hipGetLastError();

    DrainNonTcrIdleScratchPools();
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b >= target_free_bytes) {
        return;
    }
    (void)hipGetLastError();

    TryTrimOptionalTcrPool(0);
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
        (void)hipGetLastError();
        return;
    }
    if (free_b < target_free_bytes) {
        const uint64_t deficit = static_cast<uint64_t>(target_free_bytes - free_b);
        (void)Store().EvictToFree(deficit);
    }
}

GpuStoreManager &Store() {
    static GpuStoreManager *inst = []() {
        auto *mgr = new GpuStoreManager();
        const size_t init_budget = ComputeCoordinatedStoreBudget();
        if (init_budget > 0u) {
            mgr->budget_bytes = init_budget;
        }
        tqex_arena_pool::ArenaPool().SetBudgetEvictCallback(StoreBudgetEvictForArena);
        return mgr;
    }();
    return *inst;
}

bool WarmScratchArena(int device_id) {
    return tqex_arena_pool::ArenaPool().Warm(device_id);
}

// Exclusive scan of d_lens[0..n-1] into d_ends[0..n], using scratch d_tmp (>= 196608 u32s).
// Supports up to 256 * 256 * 256 = 16,777,216 rows in 4 tiny kernel launches!
void LaunchExclusiveScanU32(const uint32_t *d_lens, uint32_t *d_ends,
                            uint32_t *d_tmp, uint32_t n, hipStream_t stream) {
    if (n == 0u) {
        (void)hipMemsetAsync(d_ends, 0, sizeof(uint32_t), stream);
        return;
    }
    const uint32_t b1 = (n + 255u) / 256u;
    uint32_t *d_s1 = d_tmp;             // b1 elements (raw block sums)
    uint32_t *d_o1 = d_tmp + 65536u;    // b1 elements (exclusive block offsets)
    uint32_t *d_s2 = d_tmp + 131072u;   // <= 256 elements
    uint32_t *d_o2 = d_tmp + 131584u;   // <= 256 elements
    Scan256Kernel<<<b1, 256, 0, stream>>>(d_lens, d_ends, d_s1, n);
    if (b1 == 1u) {
        (void)hipMemsetAsync(d_o1, 0, sizeof(uint32_t), stream);
        AddBlkOffKernel<<<1, 256, 0, stream>>>(d_ends, d_o1, d_s1, n, 1u);
        return;
    }
    const uint32_t b2 = (b1 + 255u) / 256u;
    Scan256Kernel<<<b2, 256, 0, stream>>>(d_s1, d_o1, d_s2, b1);
    if (b2 > 1u) {
        Scan256Kernel<<<1, 256, 0, stream>>>(d_s2, d_o2, nullptr, b2);
        AddMidOffKernel<<<b2, 256, 0, stream>>>(d_o1, d_o2, b1);
    }
    AddBlkOffKernel<<<b1, 256, 0, stream>>>(d_ends, d_o1, d_s1, n, b1);
}

} // namespace tqex_gpu_store_internal

namespace {
using namespace tqex_gpu_store_internal;

// ============================================================================
// 3. Upload Helpers
// ============================================================================
static int32_t StoreHasCol(ColKey key) {
    auto e = Store().Find(key);
    return e ? static_cast<int32_t>(e->layout) : COL_ABSENT;
}

template <class DstT, class SrcT>
static void NarrowCopyFixed(const SrcT *src, DstT *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) dst[i] = static_cast<DstT>(src[i]);
}

template <class SrcT>
static void ComputeFixedMinMaxBlocks(const SrcT *src, const uint8_t *valid, uint64_t n,
                                     bool has_null, int64_t &gmin, int64_t &gmax,
                                     std::vector<int64_t> &bmin, std::vector<int64_t> &bmax) {
    const uint32_t nb = static_cast<uint32_t>((n + 65535ULL) / 65536ULL);
    bmin.assign(nb, std::numeric_limits<int64_t>::max());
    bmax.assign(nb, std::numeric_limits<int64_t>::min());
    gmin = std::numeric_limits<int64_t>::max();
    gmax = std::numeric_limits<int64_t>::min();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint64_t s = uint64_t(b) * 65536ULL;
        const uint64_t e = std::min<uint64_t>(n, s + 65536ULL);
        int64_t mn = std::numeric_limits<int64_t>::max();
        int64_t mx = std::numeric_limits<int64_t>::min();
        if (!has_null || !valid) {
            for (uint64_t i = s; i < e; ++i) {
                const int64_t v = static_cast<int64_t>(src[i]);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        } else {
            for (uint64_t i = s; i < e; ++i) {
                if (valid[i]) {
                    const int64_t v = static_cast<int64_t>(src[i]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
            }
        }
        bmin[b] = mn;
        bmax[b] = mx;
        if (mn < gmin) gmin = mn;
        if (mx > gmax) gmax = mx;
    }
    if (gmin > gmax) {
        gmin = 0;
        gmax = 0;
    }
}

static int StoreUploadFixed(ColKey key, const void *data, int32_t src_width,
                            const uint8_t *valid, uint64_t rows, int32_t has_null_i) {
    if (!data || !rows || (src_width != 1 && src_width != 2 && src_width != 4 && src_width != 8))
        return -1;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return -1;
    }
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;
    const bool has_null = (has_null_i != 0 && valid != nullptr);

    auto col = std::make_shared<GpuFixedCol>();
    col->rows = rows;
    col->has_null = has_null;
    switch (src_width) {
    case 1:
        ComputeFixedMinMaxBlocks(static_cast<const int8_t *>(data), valid, rows, has_null,
                                 col->min_val, col->max_val, col->h_blk_min, col->h_blk_max);
        break;
    case 2:
        ComputeFixedMinMaxBlocks(static_cast<const int16_t *>(data), valid, rows, has_null,
                                 col->min_val, col->max_val, col->h_blk_min, col->h_blk_max);
        break;
    case 4:
        ComputeFixedMinMaxBlocks(static_cast<const int32_t *>(data), valid, rows, has_null,
                                 col->min_val, col->max_val, col->h_blk_min, col->h_blk_max);
        break;
    default:
        ComputeFixedMinMaxBlocks(static_cast<const int64_t *>(data), valid, rows, has_null,
                                 col->min_val, col->max_val, col->h_blk_min, col->h_blk_max);
        break;
    }

    // Lossless auto-narrowing based on exact observed [min_val, max_val]
    uint8_t dst_w = 8;
    if (col->min_val >= -128LL && col->max_val <= 127LL) dst_w = 1;
    else if (col->min_val >= -32768LL && col->max_val <= 32767LL) dst_w = 2;
    else if (col->min_val >= INT32_MIN && col->max_val <= INT32_MAX) dst_w = 4;
    col->width = dst_w;
    col->num_blocks = static_cast<uint32_t>(col->h_blk_min.size());

    const size_t data_bytes = size_t(rows) * dst_w;
    const size_t valid_bytes = has_null ? size_t(rows) : 0u;
    const size_t zm_bytes = size_t(col->num_blocks) * sizeof(int64_t);
    col->vram_bytes = data_bytes + valid_bytes + 2u * zm_bytes;

    // Evict stale columns before allocating so we never transiently exceed VRAM
    EnsureColdUploadVramHeadroom(col->vram_bytes);
    EvictStoreForBudgetOutsideLock(col->vram_bytes);

    if (hipMalloc(&col->d_data, data_bytes) != hipSuccess) return -1;
    if (has_null && hipMalloc(&col->d_valid, valid_bytes) != hipSuccess) return -1;
    if (hipMalloc(&col->d_blk_min, zm_bytes) != hipSuccess ||
        hipMalloc(&col->d_blk_max, zm_bytes) != hipSuccess)
        return -1;

    if (dst_w == static_cast<uint8_t>(src_width)) {
        if (hipMemcpy(col->d_data, data, data_bytes, hipMemcpyHostToDevice) != hipSuccess)
            return -1;
    } else {
        std::vector<uint8_t> tmp(data_bytes);
        if (src_width == 8) {
            const auto *s = static_cast<const int64_t *>(data);
            if (dst_w == 1) NarrowCopyFixed(s, reinterpret_cast<int8_t *>(tmp.data()), rows);
            else if (dst_w == 2) NarrowCopyFixed(s, reinterpret_cast<int16_t *>(tmp.data()), rows);
            else NarrowCopyFixed(s, reinterpret_cast<int32_t *>(tmp.data()), rows);
        } else if (src_width == 4) {
            const auto *s = static_cast<const int32_t *>(data);
            if (dst_w == 1) NarrowCopyFixed(s, reinterpret_cast<int8_t *>(tmp.data()), rows);
            else NarrowCopyFixed(s, reinterpret_cast<int16_t *>(tmp.data()), rows);
        } else if (src_width == 2) {
            const auto *s = static_cast<const int16_t *>(data);
            NarrowCopyFixed(s, reinterpret_cast<int8_t *>(tmp.data()), rows);
        }
        if (hipMemcpy(col->d_data, tmp.data(), data_bytes, hipMemcpyHostToDevice) != hipSuccess)
            return -1;
    }
    if (has_null && hipMemcpy(col->d_valid, valid, valid_bytes, hipMemcpyHostToDevice) != hipSuccess)
        return -1;
    if (hipMemcpy(col->d_blk_min, col->h_blk_min.data(), zm_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(col->d_blk_max, col->h_blk_max.data(), zm_bytes, hipMemcpyHostToDevice) != hipSuccess)
        return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_FIXED;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry));
    flight.MarkSuccess();
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

static int StoreUploadVarcharFlat(ColKey key, const uint8_t *bytes, uint64_t nbytes,
                                  const uint32_t *ends, const uint32_t *ne_row_ids,
                                  uint32_t ne_rows, const uint16_t *row_len, uint64_t total_rows,
                                  uint64_t empty_rows, uint64_t null_rows) {
    if (!total_rows || !ends || !row_len) return -1;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return -1;
    }
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = std::make_shared<GpuVarcharFlatCol>();
    col->total_rows = total_rows;
    col->empty_rows = empty_rows;
    col->null_rows = null_rows;
    col->ne_rows = ne_rows;
    col->nbytes = nbytes;

    const size_t b_bytes = std::max<size_t>(16u, size_t(nbytes));
    const size_t b_ends = size_t(ne_rows + 1u) * sizeof(uint32_t);
    const size_t b_ids = std::max<size_t>(16u, size_t(ne_rows) * sizeof(uint32_t));
    const size_t b_rlen = size_t(total_rows) * sizeof(uint16_t);
    col->vram_bytes = b_bytes + b_ends + b_ids + b_rlen;

    EnsureColdUploadVramHeadroom(col->vram_bytes);
    EvictStoreForBudgetOutsideLock(col->vram_bytes);

    if (hipMalloc(&col->d_bytes, b_bytes) != hipSuccess ||
        hipMalloc(&col->d_ends, b_ends) != hipSuccess ||
        hipMalloc(&col->d_ne_row_ids, b_ids) != hipSuccess ||
        hipMalloc(&col->d_row_len, b_rlen) != hipSuccess)
        return -1;

    if (nbytes > 0 && hipMemcpy(col->d_bytes, bytes, nbytes, hipMemcpyHostToDevice) != hipSuccess)
        return -1;
    if (hipMemcpy(col->d_ends, ends, b_ends, hipMemcpyHostToDevice) != hipSuccess) return -1;
    if (ne_rows > 0 && ne_row_ids &&
        hipMemcpy(col->d_ne_row_ids, ne_row_ids, size_t(ne_rows) * sizeof(uint32_t),
                  hipMemcpyHostToDevice) != hipSuccess)
        return -1;
    if (hipMemcpy(col->d_row_len, row_len, b_rlen, hipMemcpyHostToDevice) != hipSuccess) return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_VARCHAR_FLAT;
    entry->vram_bytes = col->vram_bytes;
    entry->vflat = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry));
    flight.MarkSuccess();
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

static int StoreUploadVarcharComp(ColKey key, const VarcharCompUpload *in) {
    if (!in || !in->total_rows || !in->row_len || !in->row_ref) return -1;
    if (in->dict_nbytes >= (1ULL << 32) || in->fsst_cbytes_len >= (1ULL << 32)) return -1;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return -1;
    }
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    auto col = std::make_shared<GpuVarcharCompCol>();
    col->total_rows = in->total_rows;
    col->empty_rows = in->empty_rows;
    col->null_rows = in->null_rows;
    col->has_len_overflow = (in->has_len_overflow != 0);
    col->num_dict_entries = in->num_dict_entries;
    col->dict_nbytes = in->dict_nbytes;
    col->num_fsst_rows = in->num_fsst_rows;
    col->num_fsst_segs = in->num_fsst_segs;
    col->num_fsst_blocks = in->num_fsst_blocks;
    col->fsst_cbytes_len = in->fsst_cbytes_len;

    const size_t b_db = std::max<size_t>(16u, size_t(in->dict_nbytes));
    const size_t b_de = size_t(in->num_dict_entries + 1u) * sizeof(uint32_t);
    const size_t b_dw = std::max<size_t>(16u, size_t(in->num_dict_entries) * sizeof(uint32_t));
    const size_t b_fcb = std::max<size_t>(16u, size_t(in->fsst_cbytes_len));
    const size_t b_fr = std::max<size_t>(16u, size_t(in->num_fsst_rows) * sizeof(uint32_t));
    const size_t b_fsym = std::max<size_t>(16u, size_t(in->num_fsst_segs) * 256u * sizeof(uint64_t));
    const size_t b_fslen = std::max<size_t>(16u, size_t(in->num_fsst_segs) * 256u);
    const size_t b_fblk = std::max<size_t>(16u, size_t(in->num_fsst_blocks) * sizeof(uint32_t));
    const size_t b_rlen = size_t(in->total_rows) * sizeof(uint16_t);
    const size_t b_rref = size_t(in->total_rows) * sizeof(uint32_t);

    col->vram_bytes = b_db + b_de + b_dw + b_fcb + 4u * b_fr + b_fsym + b_fslen + 3u * b_fblk +
                      b_rlen + b_rref;

    EnsureColdUploadVramHeadroom(col->vram_bytes);
    EvictStoreForBudgetOutsideLock(col->vram_bytes);

    auto alloc_copy = [](auto **dst, const void *src, size_t alloc_sz, size_t copy_sz) -> bool {
        if (hipMalloc(dst, alloc_sz) != hipSuccess) return false;
        if (copy_sz > 0 && src) {
            if (hipMemcpy(*dst, src, copy_sz, hipMemcpyHostToDevice) != hipSuccess) return false;
        }
        return true;
    };

    if (!alloc_copy(&col->d_dict_bytes, in->dict_bytes, b_db, size_t(in->dict_nbytes)) ||
        !alloc_copy(&col->d_dict_ends, in->dict_ends, b_de,
                    in->num_dict_entries ? b_de : 0u) ||
        !alloc_copy(&col->d_dict_weights, in->dict_weights, b_dw,
                    size_t(in->num_dict_entries) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_fsst_cbytes, in->fsst_cbytes, b_fcb, size_t(in->fsst_cbytes_len)) ||
        !alloc_copy(&col->d_fsst_coffs, in->fsst_coffs, b_fr,
                    size_t(in->num_fsst_rows) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_fsst_clens, in->fsst_clens, b_fr,
                    size_t(in->num_fsst_rows) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_fsst_row_ids, in->fsst_row_ids, b_fr,
                    size_t(in->num_fsst_rows) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_fsst_row_seg, in->fsst_row_seg, b_fr,
                    size_t(in->num_fsst_rows) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_fsst_sym_table, in->fsst_sym_table, b_fsym,
                    size_t(in->num_fsst_segs) * 256u * sizeof(uint64_t)) ||
        !alloc_copy(&col->d_fsst_sym_len, in->fsst_sym_len, b_fslen,
                    size_t(in->num_fsst_segs) * 256u) ||
        !alloc_copy(&col->d_fsst_blk_seg, in->fsst_blk_seg, b_fblk,
                    size_t(in->num_fsst_blocks) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_fsst_blk_rstart, in->fsst_blk_rstart, b_fblk,
                    size_t(in->num_fsst_blocks) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_fsst_blk_rend, in->fsst_blk_rend, b_fblk,
                    size_t(in->num_fsst_blocks) * sizeof(uint32_t)) ||
        !alloc_copy(&col->d_row_len, in->row_len, b_rlen, b_rlen) ||
        !alloc_copy(&col->d_row_ref, in->row_ref, b_rref, b_rref))
        return -1;

    if (in->num_fsst_blocks > 0) {
        col->h_fsst_blk_rstart.assign(in->fsst_blk_rstart, in->fsst_blk_rstart + in->num_fsst_blocks);
        col->h_fsst_blk_rend.assign(in->fsst_blk_rend, in->fsst_blk_rend + in->num_fsst_blocks);
        col->h_fsst_blk_dec_bytes.resize(in->num_fsst_blocks, 0ULL);
        for (uint32_t b = 0; b < in->num_fsst_blocks; ++b) {
            uint64_t bytes = 0ULL;
            const uint32_t rs = in->fsst_blk_rstart[b];
            const uint32_t re = in->fsst_blk_rend[b];
            for (uint32_t r = rs; r < re; ++r) {
                const uint32_t rid = in->fsst_row_ids[r];
                const uint16_t rl = in->row_len[rid];
                // Conservative upper bound if len overflowed 16-bit (clen * 8 is exact FSST max expansion)
                bytes += (rl < 0xFFFEu) ? static_cast<uint64_t>(rl)
                                        : (static_cast<uint64_t>(in->fsst_clens[r]) * 8ULL);
            }
            col->h_fsst_blk_dec_bytes[b] = bytes;
        }
    }

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_VARCHAR_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vcomp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry));
    flight.MarkSuccess();
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

static void StoreClearAll() {
    tqex_gpu_store_internal::DrainAllIdleScratchPools(0);
    Store().Clear();
}
static uint64_t StoreResidentBytes() {
    tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
    std::lock_guard<std::mutex> lk(Store().mu);
    return static_cast<uint64_t>(Store().used_bytes);
}

static int StoreGetStorageStats(TqexGpuStorageStats *out) {
    if (!out) return -1;
    Store().GetStorageStats(out);
    return 0;
}

static int StoreInvalidateTable(uint64_t table_hash, uint64_t *freed_bytes_out) {
    const uint64_t freed = Store().InvalidateTable(table_hash);
    if (freed_bytes_out) *freed_bytes_out = freed;
    return 0;
}

static int StoreEvictToFree(uint64_t target_free_bytes, uint64_t *freed_bytes_out) {
    tqex_gpu_store_internal::DrainAllIdleScratchPools(0);
    const uint64_t freed = Store().EvictToFree(target_free_bytes);
    if (freed_bytes_out) *freed_bytes_out = freed;
    return 0;
}

static int StoreSetTablePinned(uint64_t table_hash, const uint32_t *col_ids, uint32_t num_cols,
                               int32_t pinned, uint64_t *pinned_bytes_out) {
    return Store().SetTablePinned(table_hash, col_ids, num_cols, pinned != 0, pinned_bytes_out);
}

static uint64_t StorePinnedBytes() { return Store().PinnedBytes(); }


static int WarmupRuntimeOnce() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        (void)hipGetLastError();
        return -1;
    }
    if (hipSetDevice(0) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    // Ensure CUDA/ROCm primary context is initialized before the first query.
    if (hipFree(nullptr) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    // Launch and synchronize a trivial 1x1 noop kernel so HSA/CUDA fatbin ISA modules
    // are loaded eagerly before the first query executes.
    TqexWarmupNoopKernel<<<1, 1>>>();
    if (hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }

    // Initialize resident column store singleton (zero table or column data loaded).
    (void)Store();
    EnsureCoordinatedStoreBudget();

    // Pre-warm all PinnedRingPool staging slots (pinned host buffers, streams, events).
    // Each thread acquires at most ONE PinnedSlotLease concurrently to preserve strict
    // global lock-order invariants, and all leases are released cleanly before return.
    (void)tqex_fast_pool::WarmPool(0);
    {
        const size_t full_slot_bytes = tqex_fast_pool::DefaultPinnedSlotBytes();
        // On >= 20 GiB GPUs (128/256 MiB ring slots), eagerly warm all 4 staging slots for a
        // full-speed overlapped PCIe DMA cold-upload pipeline (reclaimed automatically once
        // resident storage crosses 14.5 GiB on <= 32 GiB GPUs). On < 20 GiB GPUs, warm 2 slots.
        const uint64_t warm_total_b = CachedDevice0TotalVramBytes();
        const unsigned kRingSlots =
            (warm_total_b >= (20ULL << 30) || full_slot_bytes >= (128ULL << 20))
                ? std::min<unsigned>(tqex_fast_pool::kPinnedRingSlots, 4u)
                : std::min<unsigned>(tqex_fast_pool::kPinnedRingSlots, 2u);
        std::mutex b_mu;
        std::condition_variable b_cv;
        unsigned expected = 1u;
        unsigned arrived = 0u;
        bool spawning_done = false;
        std::vector<std::thread> helpers;
        helpers.reserve(kRingSlots > 0u ? (kRingSlots - 1u) : 0u);

        auto warm_one_slot = [&]() {
            auto lease = tqex_fast_pool::AcquirePinnedSlot(full_slot_bytes, /*block_if_busy=*/false);
            if (lease.valid) {
                // Fault/touch every 4 KiB OS page in the pinned buffer during warmup so the
                // first cold query never pays hipHostMalloc or lazy page-table fault latency.
                if (lease.pinned != nullptr && lease.bytes > 0u) {
                    volatile uint8_t *vp = lease.pinned;
                    for (size_t off = 0u; off < lease.bytes; off += 4096u) {
                        vp[off] = 0u;
                    }
                    vp[lease.bytes - 1u] = 0u;
                }
                if (lease.event && lease.stream) {
                    (void)hipEventRecord(lease.event, lease.stream);
                    (void)hipGetLastError();
                }
            }
            {
                std::unique_lock<std::mutex> lk(b_mu);
                ++arrived;
                if (spawning_done && arrived >= expected) {
                    b_cv.notify_all();
                } else {
                    b_cv.wait(lk, [&]() { return spawning_done && arrived >= expected; });
                }
            }
            lease.Release();
        };

        for (unsigned i = 1u; i < kRingSlots; ++i) {
            try {
                helpers.emplace_back(warm_one_slot);
                std::lock_guard<std::mutex> lk(b_mu);
                ++expected;
            } catch (...) {
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lk(b_mu);
            spawning_done = true;
            if (arrived >= expected) {
                b_cv.notify_all();
            }
        }
        warm_one_slot();
        for (auto &t : helpers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    // Pre-warm default FAST and primary HEAVY ScratchArenaPool execution slots
    // (dedicated non-blocking streams, pinned host metadata, and base device scratch).
    (void)WarmScratchArena(0);
    {
        auto sc_heavy =
            tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u, 0);
        hipStream_t wstream = (sc_heavy && sc_heavy.stream()) ? sc_heavy.stream() : nullptr;
        // Eagerly load GPU code objects across all hot .hip translation units asynchronously
        // on one warmup stream (zero table/column data touched), then sync once.
        TqexWarmupNoopKernel<<<1, 1, 0, wstream>>>();
        (void)hipGetLastError();
        ::tqex_gpu_zstd::WarmupGpuZstdModule(wstream);
        ::tqex_gpu_store_internal::WarmupTzdbCodecModule(wstream);
        ::tqex_gpu_store_internal::WarmupFixedCompModule(wstream);
        ::tqex_gpu_store_internal::WarmupVarcharNativeModule(wstream);
        ::tqex_gpu_store_internal::WarmupSparseRgModule(wstream);
        ::tqex_gpu_store_internal::WarmupFilteredTopnGroupedModule(wstream);
        ::tqex_gpu_store_internal::WarmupGroupedDistinctPairModule(wstream);
        ::tqex_gpu_store_internal::WarmupGroupedMultiAggModule(wstream);
        ::tqex_gpu_store_internal::WarmupStringGroupedAggModule(wstream);
        ::tqex_gpu_store_internal::WarmupTcrFusedApiModule(wstream);
        ::tqex_gpu_store_internal::WarmupTcrStringFusedApiModule(wstream);
        (void)hipStreamSynchronize(wstream);
        (void)hipGetLastError();
    }

    // Eagerly touch outer codec kernel module (1-byte NONE noop) so code objects load on /health.
    (void)tqex_gpu_codec_probe_v1();
    {
        uint8_t dummy_src = 0u;
        uint8_t dummy_dst = 0u;
        TqexGpuCodecPageDesc pdesc{};
        pdesc.src_offset = 0ULL;
        pdesc.dst_offset = 0ULL;
        pdesc.compressed_bytes = 1u;
        pdesc.expected_uncompressed_bytes = 1u;
        pdesc.codec = TQEX_CODEC_NONE;
        pdesc.flags = 0u;
        (void)tqex_gpu_decompress_batch_v1(&pdesc, 1u, &dummy_src, 1u, &dummy_dst, 1u,
                                           TQEX_CODEC_FLAG_HOST_IO, nullptr, nullptr, nullptr);
    }

    return 0;
}

static int WarmupRuntimeImpl() {
    static std::once_flag once_flag;
    static int cached_rc = -1;
    std::call_once(once_flag, []() { cached_rc = WarmupRuntimeOnce(); });
    return cached_rc;
}

// ============================================================================
// 3b. Streaming Lock-Free Spin-Free GPU Global Dictionary Builder (COL_VARCHAR_DICT)
// ============================================================================
// 100% deadlock-free on CUDA warps and AMD ROCm wave32/wave64:
// Publishers allocate pool bytes & code ID, write payload + (off,len), issue __threadfence(),
// and publish with ONE atomicCAS(&table[s], 0, my_code). Readers use ACQUIRE + volatile reads.
__device__ __forceinline__ uint32_t DictInternOne(
    const uint8_t *src, uint32_t len, uint64_t h,
    uint32_t *__restrict__ table, uint32_t mask, uint32_t max_unique,
    uint8_t *__restrict__ pool, uint64_t pool_cap,
    uint32_t *__restrict__ tmp_off, uint32_t *__restrict__ tmp_len,
    uint32_t *__restrict__ next_code, uint64_t *__restrict__ pool_pos,
    uint32_t *__restrict__ retry) {
    if (len == 0u) return 0u;
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & mask;
    const volatile uint8_t *v_pool = pool;
    const volatile uint32_t *v_off = tmp_off;
    const volatile uint32_t *v_len = tmp_len;

    uint32_t my_code = 0u;
    for (uint32_t p = 0u; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        uint32_t cur = __hip_atomic_load(table + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (cur == 0u) {
            if (my_code == 0u) {
                const uint64_t alen = (static_cast<uint64_t>(len) + 3ULL) & ~3ULL;
                const uint64_t off = atomicAdd(reinterpret_cast<U64 *>(pool_pos), static_cast<U64>(alen));
                if (off > pool_cap || alen > pool_cap - off) {
                    atomicOr(retry, 1u);
                    return 0u;
                }
                uint8_t *dst = pool + off;
                uint32_t k = 0u;
                for (; k + 4u <= len; k += 4u) {
                    uint32_t w;
                    __builtin_memcpy(&w, src + k, 4);
                    __builtin_memcpy(dst + k, &w, 4);
                }
                for (; k < len; ++k) dst[k] = src[k];

                const uint32_t cid = atomicAdd(next_code, 1u) + 1u;
                if (cid > max_unique) {
                    atomicOr(retry, 2u);
                    return 0u;
                }
                tmp_off[cid] = static_cast<uint32_t>(off);
                tmp_len[cid] = len;
                __threadfence();
                my_code = cid;
            }
            const uint32_t prev = atomicCAS(table + s, 0u, my_code);
            if (prev == 0u) return my_code;
            cur = prev;
        }
        const uint32_t clen = v_len[cur];
        if (clen == len) {
            const uint32_t coff = v_off[cur];
            if (VolatileBytesEq4(src, v_pool + coff, len)) {
                if (my_code != 0u) {
                    tmp_len[my_code] = 0u;
                    tmp_off[my_code] = 0u;
                }
                return cur;
            }
        }
    }
    if (my_code != 0u) {
        tmp_len[my_code] = 0u;
        tmp_off[my_code] = 0u;
    }
    atomicOr(retry, 4u);
    return 0u;
}

__global__ void DictInternSegEntriesKernel(
    const uint8_t *__restrict__ dict_bytes, const uint32_t *__restrict__ dict_ends,
    const uint64_t *__restrict__ hashes, uint32_t num_entries, uint32_t empty_code,
    uint32_t *__restrict__ table, uint32_t mask, uint32_t max_unique,
    uint8_t *__restrict__ pool, uint64_t pool_cap,
    uint32_t *__restrict__ tmp_off, uint32_t *__restrict__ tmp_len,
    uint32_t *__restrict__ next_code, uint64_t *__restrict__ pool_pos,
    uint32_t *__restrict__ seg_map, uint32_t *__restrict__ retry) {
    const uint32_t e = blockIdx.x * 256u + threadIdx.x;
    if (e >= num_entries) return;
    if (e == 0u) {
        seg_map[0] = 0xFFFFFFFFu;
        return;
    }
    if (e == empty_code) {
        seg_map[e] = 0u;
        return;
    }
    const uint32_t b0 = dict_ends[e], b1 = dict_ends[e + 1u];
    const uint32_t len = b1 - b0;
    if (len == 0u) {
        seg_map[e] = 0u;
        return;
    }
    seg_map[e] = DictInternOne(dict_bytes + b0, len, hashes[e],
                               table, mask, max_unique, pool, pool_cap,
                               tmp_off, tmp_len, next_code, pool_pos, retry);
}

__global__ void DictScatterSegCodesKernel(
    const uint32_t *__restrict__ seg_codes, const uint32_t *__restrict__ seg_map,
    uint32_t num_entries, uint32_t n, uint32_t dst_start,
    uint32_t *__restrict__ row_codes, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t sc = seg_codes[i];
    if (sc >= num_entries) {
        atomicOr(retry, 8u);
        return;
    }
    row_codes[dst_start + i] = seg_map[sc];
}

__global__ void DictFsstMeasureKernel(
    const uint8_t *__restrict__ cbytes, const uint32_t *__restrict__ coffs,
    const uint32_t *__restrict__ clens, const uint8_t *__restrict__ sym_len,
    uint32_t n, uint32_t *__restrict__ out_lens) {
    __shared__ uint8_t s_slen[256];
    s_slen[threadIdx.x] = sym_len[threadIdx.x];
    __syncthreads();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        out_lens[i] = FsstMeasureLen(cbytes, coffs[i], clens[i], s_slen);
    }
}

__global__ void DictFsstDecodeKernel(
    const uint8_t *__restrict__ cbytes, const uint32_t *__restrict__ coffs,
    const uint32_t *__restrict__ clens, const uint64_t *__restrict__ sym_table,
    const uint8_t *__restrict__ sym_len, const uint32_t *__restrict__ dec_ends,
    uint32_t n, uint32_t dec_cap, uint8_t *__restrict__ out_dec,
    uint32_t *__restrict__ retry) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    s_sym[threadIdx.x] = sym_table[threadIdx.x];
    s_slen[threadIdx.x] = sym_len[threadIdx.x];
    __syncthreads();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        const uint32_t d0 = dec_ends[i];
        const uint32_t d1 = dec_ends[i + 1u];
        if (d1 > dec_cap || d1 < d0) {
            atomicOr(retry, 16u);
            return;
        }
        FsstDecompressTo(cbytes, coffs[i], clens[i], s_sym, s_slen, out_dec, d0);
    }
}

__global__ void DictInternRowsKernel(
    const uint8_t *__restrict__ bytes, const uint32_t *__restrict__ ends,
    const uint64_t *__restrict__ hashes, const uint32_t *__restrict__ abs_row_ids,
    uint32_t n, uint64_t total_rows,
    uint32_t *__restrict__ table, uint32_t mask, uint32_t max_unique,
    uint8_t *__restrict__ pool, uint64_t pool_cap,
    uint32_t *__restrict__ tmp_off, uint32_t *__restrict__ tmp_len,
    uint32_t *__restrict__ next_code, uint64_t *__restrict__ pool_pos,
    uint32_t *__restrict__ row_codes, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t rid = abs_row_ids[i];
    if (rid >= total_rows) {
        atomicOr(retry, 32u);
        return;
    }
    const uint32_t b0 = ends[i], b1 = ends[i + 1u];
    const uint32_t len = b1 - b0;
    row_codes[rid] = (len == 0u)
                         ? 0u
                         : DictInternOne(bytes + b0, len, hashes[i],
                                         table, mask, max_unique, pool, pool_cap,
                                         tmp_off, tmp_len, next_code, pool_pos, retry);
}

__global__ void DictMarkNullsKernel(
    const uint32_t *__restrict__ null_rids, uint32_t n, uint64_t total_rows,
    uint32_t *__restrict__ row_codes, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t rid = null_rids[i];
    if (rid >= total_rows) {
        atomicOr(retry, 64u);
        return;
    }
    row_codes[rid] = 0xFFFFFFFFu;
}

__global__ void BuildRowLenAndStatsKernel(
    const uint32_t *__restrict__ row_codes, const uint32_t *__restrict__ dict_len,
    uint64_t total_rows, uint32_t num_unique,
    uint16_t *__restrict__ row_len, uint64_t *__restrict__ stats) {
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];
    __shared__ uint64_t s_ne[256];
    __shared__ uint32_t s_ovf[256];
    uint64_t le = 0, ln = 0, lne = 0;
    uint32_t lov = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < total_rows;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t c = row_codes[i];
        if (c == 0u) {
            row_len[i] = 0u;
            ++le;
        } else if (c == 0xFFFFFFFFu) {
            row_len[i] = 0xFFFFu;
            ++ln;
        } else {
            const uint32_t len = (c <= num_unique) ? dict_len[c] : 0u;
            if (len >= 65534u) {
                row_len[i] = 0xFFFEu;
                lov = 1u;
            } else {
                row_len[i] = static_cast<uint16_t>(len);
            }
            ++lne;
        }
    }
    const uint32_t tx = threadIdx.x;
    s_emp[tx] = le; s_nul[tx] = ln; s_ne[tx] = lne; s_ovf[tx] = lov;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_emp[tx] += s_emp[tx + off];
            s_nul[tx] += s_nul[tx + off];
            s_ne[tx]  += s_ne[tx + off];
            s_ovf[tx] |= s_ovf[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_emp[0]) atomicAdd(reinterpret_cast<U64 *>(&stats[0]), static_cast<U64>(s_emp[0]));
        if (s_nul[0]) atomicAdd(reinterpret_cast<U64 *>(&stats[1]), static_cast<U64>(s_nul[0]));
        if (s_ne[0])  atomicAdd(reinterpret_cast<U64 *>(&stats[2]), static_cast<U64>(s_ne[0]));
        if (s_ovf[0]) atomicAdd(reinterpret_cast<U64 *>(&stats[3]), static_cast<U64>(s_ovf[0]));
    }
}

__global__ void CompactSparseNeCodesKernel(
    const uint32_t *__restrict__ row_codes, uint64_t total_rows, uint32_t ne_cap,
    uint32_t *__restrict__ ne_row_ids, uint32_t *__restrict__ ne_codes,
    uint32_t *__restrict__ ne_pos) {
    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_base;
    const uint32_t tx = threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * 256ULL;
    for (uint64_t tile = uint64_t(blockIdx.x) * 256ULL; tile < total_rows; tile += stride) {
        const uint64_t i = tile + tx;
        uint32_t c = 0u;
        uint32_t hit = 0u;
        if (i < total_rows) {
            c = row_codes[i];
            hit = (c != 0u && c != 0xFFFFFFFFu) ? 1u : 0u;
        }
        s_scan[tx] = hit;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
            __syncthreads();
            s_scan[tx] += add;
            __syncthreads();
        }
        if (tx == 255u) {
            s_base = s_scan[255u] ? atomicAdd(ne_pos, s_scan[255u]) : 0u;
        }
        __syncthreads();
        if (hit) {
            const uint32_t pos = s_base + (s_scan[tx] - 1u);
            if (pos < ne_cap) {
                ne_row_ids[pos] = static_cast<uint32_t>(i);
                ne_codes[pos] = c;
            }
        }
        __syncthreads();
    }
}

struct GpuDictBuilder {
    static constexpr uint32_t kStageBytes    = 16u << 20; // 16 MiB compressed/flat staging
    static constexpr uint32_t kStageDecBytes = 64u << 20; // 64 MiB FSST decode staging
    static constexpr uint32_t kStageRows     = 262144u;   // 256K rows per staging slice
    static constexpr uint32_t kFsstSafeCBytes = 8u << 20; // <= 8 MiB compressed => <= 64 MiB decoded

    ColKey key{};
    uint64_t total_rows = 0;

    tqex_arena_pool::ExecSlotLease lease; // atomic/CV slot lease (cross-thread UB-free)
    std::mutex push_mu;                   // serializes concurrent parallel worker pushes
    hipStream_t stream = nullptr;

    uint32_t cap = 0;
    uint32_t max_unique = 0;
    uint64_t pool_cap = 0;

    // Permanent allocation (transferred to GpuVarcharDictCol on Finish)
    uint32_t *d_row_codes = nullptr;

    // Scratch arena pointers
    uint32_t *d_table = nullptr;
    uint8_t  *d_pool = nullptr;
    uint32_t *d_tmp_off = nullptr;
    uint32_t *d_tmp_len = nullptr;
    uint32_t *d_next_code = nullptr;
    uint64_t *d_pool_pos = nullptr;
    uint32_t *d_retry = nullptr;
    uint64_t *d_stats = nullptr;
    uint32_t *d_ne_pos = nullptr;

    uint8_t  *d_stage_in = nullptr;
    uint8_t  *d_stage_dec = nullptr;
    uint32_t *d_stage_ends = nullptr;
    uint32_t *d_stage_lens = nullptr;
    uint32_t *d_stage_coffs = nullptr;
    uint32_t *d_stage_clens = nullptr;
    uint32_t *d_stage_rids = nullptr;
    uint64_t *d_stage_hashes = nullptr;
    uint32_t *d_stage_codes = nullptr;
    uint32_t *d_stage_map = nullptr;
    uint32_t *d_scan_tmp = nullptr;
    uint64_t *d_sym_table = nullptr;
    uint8_t  *d_sym_len = nullptr;

    uint64_t host_empty_delta = 0;
    bool failed = false;

    ~GpuDictBuilder() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (d_row_codes) {
            (void)hipFree(d_row_codes);
            d_row_codes = nullptr;
        }
        stream = nullptr;
        lease.Release();
    }
};

static void *DictBuilderCreate(ColKey key, uint64_t total_rows) {
    if (!total_rows || total_rows > (1ULL << 30)) return nullptr;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return nullptr;
    }

    std::unique_ptr<GpuDictBuilder> b(new GpuDictBuilder());
    b->key = key;
    b->total_rows = total_rows;
    b->lease = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u, 0,
                                                    /*track_thread_order=*/true);
    if (!b->lease) return nullptr;

    b->cap = (total_rows >= 25000000ULL) ? (1u << 26)
                                         : ((total_rows >= 2000000ULL) ? (1u << 24) : (1u << 21));
    b->max_unique = b->cap / 2u;

    const size_t row_codes_bytes = size_t(total_rows) * sizeof(uint32_t);
    EnsureColdUploadVramHeadroom(row_codes_bytes);
    EvictStoreForBudgetOutsideLock(row_codes_bytes);
    if (!StoreAllocWithEvict(&b->d_row_codes, row_codes_bytes)) return nullptr;

    const size_t fixed_need =
        Align256(size_t(b->cap) * sizeof(uint32_t)) +
        2u * Align256(size_t(b->max_unique + 1u) * sizeof(uint32_t)) +
        Align256(GpuDictBuilder::kStageBytes) +
        Align256(GpuDictBuilder::kStageDecBytes) +
        2u * Align256(size_t(GpuDictBuilder::kStageRows + 1u) * sizeof(uint32_t)) +
        5u * Align256(size_t(GpuDictBuilder::kStageRows) * sizeof(uint32_t)) +
        Align256(size_t(GpuDictBuilder::kStageRows) * sizeof(uint64_t)) +
        Align256(196608u * sizeof(uint32_t)) +
        Align256(256u * sizeof(uint64_t)) +
        Align256(256u * sizeof(uint8_t)) +
        8192u;

    size_t free_b = 0, total_b = 0;
    const uint64_t desired_pool = (total_rows >= 25000000ULL) ? (3900ULL << 20) : (512ULL << 20);
    uint64_t pool_avail = desired_pool;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
        const uint64_t headroom = (total_b >= (8ULL << 30)) ? (512ULL << 20) : (256ULL << 20);
        const uint64_t sc_avail = static_cast<uint64_t>(free_b);
        pool_avail = (sc_avail > headroom + fixed_need)
                         ? (sc_avail - headroom - fixed_need)
                         : (64ULL << 20);
    }
    // Keep pool_cap <= 3950 MiB so all 4B-aligned byte offsets fit safely in uint32_t!
    uint64_t pool_cap = std::min<uint64_t>(desired_pool, std::min<uint64_t>(3950ULL << 20, pool_avail));
    pool_cap = (pool_cap / (16ULL << 20)) * (16ULL << 20);
    if (pool_cap < (64ULL << 20)) pool_cap = 64ULL << 20;
    b->pool_cap = pool_cap;

    const size_t total_need = fixed_need + Align256(static_cast<size_t>(pool_cap));
    if (!b->lease.Ensure(total_need)) return nullptr;
    b->stream = b->lease.stream();

    BumpAlloc ba(b->lease.d_base(), b->lease.d_cap());
    b->d_table        = ba.Alloc<uint32_t>(b->cap);
    b->d_pool         = ba.Alloc<uint8_t>(static_cast<size_t>(b->pool_cap));
    b->d_tmp_off      = ba.Alloc<uint32_t>(b->max_unique + 1u);
    b->d_tmp_len      = ba.Alloc<uint32_t>(b->max_unique + 1u);
    b->d_next_code    = ba.Alloc<uint32_t>(1);
    b->d_pool_pos     = ba.Alloc<uint64_t>(1);
    b->d_retry        = ba.Alloc<uint32_t>(1);
    b->d_stats        = ba.Alloc<uint64_t>(4);
    b->d_ne_pos       = ba.Alloc<uint32_t>(1);
    b->d_stage_in     = ba.Alloc<uint8_t>(GpuDictBuilder::kStageBytes);
    b->d_stage_dec    = ba.Alloc<uint8_t>(GpuDictBuilder::kStageDecBytes);
    b->d_stage_ends   = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows + 1u);
    b->d_stage_lens   = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows + 1u);
    b->d_stage_coffs  = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_clens  = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_rids   = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_hashes = ba.Alloc<uint64_t>(GpuDictBuilder::kStageRows);
    b->d_stage_codes  = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_map    = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_scan_tmp     = ba.Alloc<uint32_t>(196608u);
    b->d_sym_table    = ba.Alloc<uint64_t>(256u);
    b->d_sym_len      = ba.Alloc<uint8_t>(256u);

    if (!b->d_table || !b->d_pool || !b->d_tmp_off || !b->d_tmp_len ||
        !b->d_stage_in || !b->d_stage_dec || !b->d_sym_len)
        return nullptr;

    if (hipMemsetAsync(b->d_row_codes, 0, row_codes_bytes, b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_table, 0, size_t(b->cap) * sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_tmp_off, 0, sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_tmp_len, 0, sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_next_code, 0, sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_pool_pos, 0, sizeof(uint64_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_retry, 0, sizeof(uint32_t), b->stream) != hipSuccess) {
        return nullptr;
    }
    b->lease.DetachThreadOwnership();
    return b.release();
}

static int DictBuilderPushDictSeg(void *raw,
                                  const uint8_t *dict_bytes, uint32_t dict_nbytes,
                                  const uint32_t *dict_ends, uint32_t num_entries,
                                  const uint32_t *row_seg_codes, uint32_t seg_start_row,
                                  uint32_t seg_rows, uint32_t empty_code) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    if (seg_rows == 0u) return 0;
    if (num_entries == 0u || !dict_ends || !row_seg_codes ||
        uint64_t(seg_start_row) + uint64_t(seg_rows) > b->total_rows ||
        num_entries > GpuDictBuilder::kStageRows ||
        dict_nbytes > GpuDictBuilder::kStageBytes ||
        (dict_nbytes > 0u && !dict_bytes)) {
        b->failed = true;
        return 1;
    }

    if (dict_nbytes > 0u &&
        hipMemcpyAsync(b->d_stage_in, dict_bytes, dict_nbytes,
                       hipMemcpyHostToDevice, b->stream) != hipSuccess) {
        b->failed = true;
        return 1;
    }
    if (hipMemcpyAsync(b->d_stage_ends, dict_ends, size_t(num_entries + 1u) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, b->stream) != hipSuccess) {
        b->failed = true;
        return 1;
    }

    const unsigned eblks = (num_entries + 255u) / 256u;
    tcr_fused_string_hash_batch_kernel<<<eblks, 256, 0, b->stream>>>(
        b->d_stage_in, b->d_stage_ends, b->d_stage_hashes,
        static_cast<int>(dict_nbytes), static_cast<int>(num_entries));
    DictInternSegEntriesKernel<<<eblks, 256, 0, b->stream>>>(
        b->d_stage_in, b->d_stage_ends, b->d_stage_hashes, num_entries, empty_code,
        b->d_table, b->cap - 1u, b->max_unique, b->d_pool, b->pool_cap,
        b->d_tmp_off, b->d_tmp_len, b->d_next_code, b->d_pool_pos,
        b->d_stage_map, b->d_retry);

    for (uint32_t off = 0u; off < seg_rows; off += GpuDictBuilder::kStageRows) {
        const uint32_t m = std::min<uint32_t>(GpuDictBuilder::kStageRows, seg_rows - off);
        if (hipMemcpyAsync(b->d_stage_codes, row_seg_codes + off, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            b->failed = true;
            return 1;
        }
        const unsigned rblks = (m + 255u) / 256u;
        DictScatterSegCodesKernel<<<rblks, 256, 0, b->stream>>>(
            b->d_stage_codes, b->d_stage_map, num_entries, m,
            seg_start_row + off, b->d_row_codes, b->d_retry);
    }
    if (hipGetLastError() != hipSuccess) {
        b->failed = true;
        return 1;
    }
    return 0;
}

static int DictBuilderPushFsstSeg(void *raw,
                                  const uint8_t *cbytes, uint32_t cbytes_len,
                                  const uint32_t *coffs, const uint32_t *clens,
                                  const uint32_t *abs_row_ids, uint32_t num_ne_rows,
                                  const uint64_t sym_table[256], const uint8_t sym_len[256]) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    if (num_ne_rows == 0u) return 0;
    if (!cbytes || !coffs || !clens || !abs_row_ids || !sym_table || !sym_len || !cbytes_len) {
        b->failed = true;
        return 1;
    }

    if (hipMemcpyAsync(b->d_sym_table, sym_table, 256u * sizeof(uint64_t),
                       hipMemcpyHostToDevice, b->stream) != hipSuccess ||
        hipMemcpyAsync(b->d_sym_len, sym_len, 256u * sizeof(uint8_t),
                       hipMemcpyHostToDevice, b->stream) != hipSuccess) {
        b->failed = true;
        return 1;
    }

    auto run_fsst_chunk = [&](const uint32_t *h_coffs, const uint32_t *h_clens,
                              const uint32_t *h_rids, uint32_t m) -> bool {
        if (hipMemcpyAsync(b->d_stage_coffs, h_coffs, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess ||
            hipMemcpyAsync(b->d_stage_clens, h_clens, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess ||
            hipMemcpyAsync(b->d_stage_rids, h_rids, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            return false;
        }
        const unsigned blks = (m + 255u) / 256u;
        DictFsstMeasureKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_coffs, b->d_stage_clens, b->d_sym_len,
            m, b->d_stage_lens);
        LaunchExclusiveScanU32(b->d_stage_lens, b->d_stage_ends, b->d_scan_tmp, m, b->stream);
        DictFsstDecodeKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_coffs, b->d_stage_clens, b->d_sym_table, b->d_sym_len,
            b->d_stage_ends, m, GpuDictBuilder::kStageDecBytes, b->d_stage_dec, b->d_retry);
        tcr_fused_string_hash_batch_kernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_dec, b->d_stage_ends, b->d_stage_hashes,
            static_cast<int>(GpuDictBuilder::kStageDecBytes), static_cast<int>(m));
        DictInternRowsKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_dec, b->d_stage_ends, b->d_stage_hashes, b->d_stage_rids,
            m, b->total_rows, b->d_table, b->cap - 1u, b->max_unique,
            b->d_pool, b->pool_cap, b->d_tmp_off, b->d_tmp_len,
            b->d_next_code, b->d_pool_pos, b->d_row_codes, b->d_retry);
        return hipGetLastError() == hipSuccess;
    };

    if (cbytes_len <= GpuDictBuilder::kFsstSafeCBytes) {
        if (hipMemcpyAsync(b->d_stage_in, cbytes, cbytes_len,
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            b->failed = true;
            return 1;
        }
        for (uint32_t off = 0u; off < num_ne_rows; off += GpuDictBuilder::kStageRows) {
            const uint32_t m = std::min<uint32_t>(GpuDictBuilder::kStageRows, num_ne_rows - off);
            if (!run_fsst_chunk(coffs + off, clens + off, abs_row_ids + off, m)) {
                b->failed = true;
                return 1;
            }
        }
    } else {
        std::vector<uint8_t> sub_cb;
        std::vector<uint32_t> sub_coffs, sub_clens, sub_rids;
        uint32_t i = 0u;
        while (i < num_ne_rows) {
            sub_cb.clear();
            sub_coffs.clear();
            sub_clens.clear();
            sub_rids.clear();
            while (i < num_ne_rows && sub_rids.size() < GpuDictBuilder::kStageRows) {
                const uint32_t cl = clens[i];
                if (cl > GpuDictBuilder::kFsstSafeCBytes) {
                    b->failed = true;
                    return 1;
                }
                if (!sub_rids.empty() && sub_cb.size() + cl > GpuDictBuilder::kFsstSafeCBytes) break;
                const uint32_t co = coffs[i];
                if (uint64_t(co) + uint64_t(cl) > uint64_t(cbytes_len)) {
                    b->failed = true;
                    return 1;
                }
                sub_coffs.push_back(static_cast<uint32_t>(sub_cb.size()));
                sub_clens.push_back(cl);
                sub_rids.push_back(abs_row_ids[i]);
                sub_cb.insert(sub_cb.end(), cbytes + co, cbytes + co + cl);
                ++i;
            }
            if (!sub_cb.empty() &&
                hipMemcpyAsync(b->d_stage_in, sub_cb.data(), sub_cb.size(),
                               hipMemcpyHostToDevice, b->stream) != hipSuccess) {
                b->failed = true;
                return 1;
            }
            if (!run_fsst_chunk(sub_coffs.data(), sub_clens.data(), sub_rids.data(),
                                static_cast<uint32_t>(sub_rids.size()))) {
                b->failed = true;
                return 1;
            }
        }
    }
    return 0;
}

static int DictBuilderPushFlatRows(void *raw,
                                   const uint8_t *bytes, uint32_t nbytes,
                                   const uint32_t *ends, const uint32_t *abs_row_ids,
                                   uint32_t num_ne_rows) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    if (num_ne_rows == 0u) return 0;
    if (!ends || !abs_row_ids || (nbytes > 0u && !bytes)) {
        b->failed = true;
        return 1;
    }

    auto run_flat_chunk = [&](const uint8_t *h_bytes, uint32_t nb, const uint32_t *h_ends,
                              const uint32_t *h_rids, uint32_t m) -> bool {
        if (nb > 0u && hipMemcpyAsync(b->d_stage_in, h_bytes, nb,
                                      hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            return false;
        }
        if (hipMemcpyAsync(b->d_stage_ends, h_ends, size_t(m + 1u) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess ||
            hipMemcpyAsync(b->d_stage_rids, h_rids, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            return false;
        }
        const unsigned blks = (m + 255u) / 256u;
        tcr_fused_string_hash_batch_kernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_ends, b->d_stage_hashes,
            static_cast<int>(nb), static_cast<int>(m));
        DictInternRowsKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_ends, b->d_stage_hashes, b->d_stage_rids,
            m, b->total_rows, b->d_table, b->cap - 1u, b->max_unique,
            b->d_pool, b->pool_cap, b->d_tmp_off, b->d_tmp_len,
            b->d_next_code, b->d_pool_pos, b->d_row_codes, b->d_retry);
        return hipGetLastError() == hipSuccess;
    };

    if (num_ne_rows <= GpuDictBuilder::kStageRows && nbytes <= GpuDictBuilder::kStageBytes &&
        ends[0] == 0u) {
        if (!run_flat_chunk(bytes, nbytes, ends, abs_row_ids, num_ne_rows)) {
            b->failed = true;
            return 1;
        }
        return 0;
    }

    std::vector<uint32_t> tmp_ends;
    uint32_t off = 0u;
    while (off < num_ne_rows) {
        const uint32_t base_b = ends[off];
        uint32_t end_r = off;
        while (end_r < num_ne_rows && (end_r - off) < GpuDictBuilder::kStageRows &&
               (ends[end_r + 1u] - base_b) <= GpuDictBuilder::kStageBytes) {
            ++end_r;
        }
        if (end_r == off) {
            b->failed = true;
            return 1;
        }
        const uint32_t m = end_r - off;
        const uint32_t nb = ends[end_r] - base_b;
        tmp_ends.resize(size_t(m) + 1u);
        for (uint32_t k = 0u; k <= m; ++k) tmp_ends[k] = ends[off + k] - base_b;
        if (!run_flat_chunk(bytes + base_b, nb, tmp_ends.data(), abs_row_ids + off, m)) {
            b->failed = true;
            return 1;
        }
        off = end_r;
    }
    return 0;
}

static int DictBuilderMarkNulls(void *raw,
                                const uint32_t *null_row_ids, uint32_t num_nulls,
                                uint64_t empty_rows_delta) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    b->host_empty_delta += empty_rows_delta;
    if (num_nulls == 0u) return 0;
    if (!null_row_ids) {
        b->failed = true;
        return 1;
    }
    for (uint32_t off = 0u; off < num_nulls; off += GpuDictBuilder::kStageRows) {
        const uint32_t m = std::min<uint32_t>(GpuDictBuilder::kStageRows, num_nulls - off);
        if (hipMemcpyAsync(b->d_stage_rids, null_row_ids + off, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            b->failed = true;
            return 1;
        }
        const unsigned blks = (m + 255u) / 256u;
        DictMarkNullsKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_rids, m, b->total_rows, b->d_row_codes, b->d_retry);
    }
    if (hipGetLastError() != hipSuccess) {
        b->failed = true;
        return 1;
    }
    return 0;
}

static int DictBuilderFinish(void *raw) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed || !b->d_row_codes) return 1;

    uint32_t h_retry = 0u;
    uint32_t h_next = 0u;
    uint64_t h_ppos = 0ULL;
    if (hipMemcpyAsync(&h_retry, b->d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipMemcpyAsync(&h_next, b->d_next_code, sizeof(uint32_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipMemcpyAsync(&h_ppos, b->d_pool_pos, sizeof(uint64_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipStreamSynchronize(b->stream) != hipSuccess) {
        return -1;
    }
    if (h_retry != 0u || h_next > b->max_unique || h_ppos > b->pool_cap) {
        return 1;
    }

    const uint32_t U = h_next;
    const uint64_t dict_nbytes = h_ppos;

    const size_t b_row_codes = size_t(b->total_rows) * sizeof(uint32_t);
    const size_t b_row_len   = size_t(b->total_rows) * sizeof(uint16_t);
    const size_t b_dbytes    = std::max<size_t>(16u, static_cast<size_t>(dict_nbytes));
    const size_t b_doff      = size_t(U + 1u) * sizeof(uint32_t);
    const size_t b_dlen      = size_t(U + 1u) * sizeof(uint32_t);
    const size_t base_vram   = b_row_codes + b_row_len + b_dbytes + b_doff + b_dlen;

    EnsureColdUploadVramHeadroom(base_vram);
    EvictStoreForBudgetOutsideLock(base_vram);

    auto col = std::make_shared<GpuVarcharDictCol>();
    if (!StoreAllocWithEvict(&col->d_row_len, b_row_len)) return 1;

    if (hipMemsetAsync(b->d_stats, 0, 4u * sizeof(uint64_t), b->stream) != hipSuccess) return -1;
    BuildRowLenAndStatsKernel<<<1024, 256, 0, b->stream>>>(
        b->d_row_codes, b->d_tmp_len, b->total_rows, U, col->d_row_len, b->d_stats);

    uint64_t h_stats[4]{};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_stats, b->d_stats, 4u * sizeof(uint64_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipStreamSynchronize(b->stream) != hipSuccess) {
        return -1;
    }
    const uint64_t empty_rows = h_stats[0];
    const uint64_t null_rows  = h_stats[1];
    const uint64_t ne_rows    = h_stats[2];
    const bool has_overflow   = (h_stats[3] != 0ULL);

    const bool build_sparse = (ne_rows > 0ULL && ne_rows <= b->total_rows / 4ULL);
    const size_t b_sparse   = build_sparse ? (2u * size_t(ne_rows) * sizeof(uint32_t)) : 0u;
    const size_t final_vram = base_vram + b_sparse;

    EnsureColdUploadVramHeadroom(b_dbytes + b_doff + b_dlen + b_sparse);
    EvictStoreForBudgetOutsideLock(final_vram);

    if (!StoreAllocWithEvict(&col->d_dict_bytes, b_dbytes) ||
        !StoreAllocWithEvict(&col->d_dict_off, b_doff) ||
        !StoreAllocWithEvict(&col->d_dict_len, b_dlen)) {
        return 1;
    }
    if (build_sparse) {
        const size_t b_ne = size_t(ne_rows) * sizeof(uint32_t);
        if (!StoreAllocWithEvict(&col->d_ne_row_ids, b_ne) ||
            !StoreAllocWithEvict(&col->d_ne_codes, b_ne)) {
            return 1;
        }
    }

    if (dict_nbytes > 0ULL &&
        hipMemcpyAsync(col->d_dict_bytes, b->d_pool, static_cast<size_t>(dict_nbytes),
                       hipMemcpyDeviceToDevice, b->stream) != hipSuccess) {
        return -1;
    }
    if (hipMemcpyAsync(col->d_dict_off, b->d_tmp_off, b_doff, hipMemcpyDeviceToDevice, b->stream) != hipSuccess ||
        hipMemcpyAsync(col->d_dict_len, b->d_tmp_len, b_dlen, hipMemcpyDeviceToDevice, b->stream) != hipSuccess) {
        return -1;
    }

    if (build_sparse) {
        if (hipMemsetAsync(b->d_ne_pos, 0, sizeof(uint32_t), b->stream) != hipSuccess) return -1;
        CompactSparseNeCodesKernel<<<1024, 256, 0, b->stream>>>(
            b->d_row_codes, b->total_rows, static_cast<uint32_t>(ne_rows),
            col->d_ne_row_ids, col->d_ne_codes, b->d_ne_pos);
    }

    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(b->stream) != hipSuccess) {
        return -1;
    }

    // Release temporary Heavy Lane scratch immediately before publishing the finished column.
    b->stream = nullptr;
    b->lease.Release();

    col->total_rows = b->total_rows;
    col->empty_rows = empty_rows;
    col->null_rows = null_rows;
    col->num_unique = U;
    col->dict_nbytes = dict_nbytes;
    col->has_len_overflow = has_overflow;
    col->ne_rows = static_cast<uint32_t>(ne_rows);
    col->d_row_codes = b->d_row_codes;
    b->d_row_codes = nullptr; // ownership transferred cleanly!
    col->vram_bytes = final_vram;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_VARCHAR_DICT;
    entry->vram_bytes = final_vram;
    entry->vdict = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(b->key, std::move(entry));
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

static void DictBuilderDestroy(void *raw) {
    delete static_cast<GpuDictBuilder *>(raw);
}

// ============================================================================
// 4. Generic Templated Resident Kernels (CUDA & AMD ROCm HIP portable)
// ============================================================================
template <class T>
__global__ void ResFilterCountGenKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                        uint64_t n, int32_t pred_op, int64_t cmp_val,
                                        int64_t *__restrict__ out_count) {
    __shared__ int64_t s[256];
    int64_t acc = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (!valid || valid[i]) {
            const int64_t v = static_cast<int64_t>(vals[i]);
            bool hit = false;
            if (pred_op == PRED_NE) hit = (v != cmp_val);
            else if (pred_op == PRED_EQ) hit = (v == cmp_val);
            else if (pred_op == PRED_GT) hit = (v > cmp_val);
            else hit = (v < cmp_val);
            acc += hit ? 1LL : 0LL;
        }
    }
    s[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0 && s[0]) {
        atomicAdd(reinterpret_cast<U64 *>(out_count), static_cast<U64>(s[0]));
    }
}

template <class T>
__global__ void ResMinMaxGenKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                   uint64_t n, int64_t *__restrict__ out_cnt,
                                   int32_t *__restrict__ out_mm) {
    __shared__ int32_t smin[256];
    __shared__ int32_t smax[256];
    __shared__ int64_t scnt[256];
    int32_t mn = INT32_MAX, mx = INT32_MIN;
    int64_t cnt = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (!valid || valid[i]) {
            const int32_t v = static_cast<int32_t>(vals[i]);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            ++cnt;
        }
    }
    smin[threadIdx.x] = mn;
    smax[threadIdx.x] = mx;
    scnt[threadIdx.x] = cnt;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off) {
            if (smin[threadIdx.x + off] < smin[threadIdx.x]) smin[threadIdx.x] = smin[threadIdx.x + off];
            if (smax[threadIdx.x + off] > smax[threadIdx.x]) smax[threadIdx.x] = smax[threadIdx.x + off];
            scnt[threadIdx.x] += scnt[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && scnt[0] > 0) {
        atomicMin(&out_mm[0], smin[0]);
        atomicMax(&out_mm[1], smax[0]);
        atomicAdd(reinterpret_cast<U64 *>(out_cnt), static_cast<U64>(scnt[0]));
    }
}

template <class T0, class T1>
__global__ void ResReduce2ColGenKernel(const T0 *__restrict__ c0, const uint8_t *__restrict__ v0,
                                       const T1 *__restrict__ c1, const uint8_t *__restrict__ v1,
                                       uint64_t n, int64_t *__restrict__ out) {
    __shared__ int64_t s0_hi[256], s0_lo[256], n0[256];
    __shared__ int64_t s1_hi[256], s1_lo[256], n1[256];
    int64_t l0h = 0, l0l = 0, lc0 = 0, l1h = 0, l1l = 0, lc1 = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (!v0 || v0[i]) {
            const int64_t a = static_cast<int64_t>(c0[i]);
            const int64_t lo = a & 0xFFFFFFFFLL;
            l0h += (a - lo) >> 32;
            l0l += lo;
            ++lc0;
        }
        if (!v1 || v1[i]) {
            const int64_t b = static_cast<int64_t>(c1[i]);
            const int64_t lo = b & 0xFFFFFFFFLL;
            l1h += (b - lo) >> 32;
            l1l += lo;
            ++lc1;
        }
    }
    const uint32_t tx = threadIdx.x;
    s0_hi[tx] = l0h; s0_lo[tx] = l0l; n0[tx] = lc0;
    s1_hi[tx] = l1h; s1_lo[tx] = l1l; n1[tx] = lc1;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s0_hi[tx] += s0_hi[tx + off]; s0_lo[tx] += s0_lo[tx + off]; n0[tx] += n0[tx + off];
            s1_hi[tx] += s1_hi[tx + off]; s1_lo[tx] += s1_lo[tx + off]; n1[tx] += n1[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0) {
        atomicAdd(reinterpret_cast<U64 *>(&out[0]), static_cast<U64>(s0_hi[0]));
        atomicAdd(reinterpret_cast<U64 *>(&out[1]), static_cast<U64>(s0_lo[0]));
        atomicAdd(reinterpret_cast<U64 *>(&out[2]), static_cast<U64>(n0[0]));
        atomicAdd(reinterpret_cast<U64 *>(&out[3]), static_cast<U64>(s1_hi[0]));
        atomicAdd(reinterpret_cast<U64 *>(&out[4]), static_cast<U64>(s1_lo[0]));
        atomicAdd(reinterpret_cast<U64 *>(&out[5]), static_cast<U64>(n1[0]));
    }
}

static int ResFixedReduce(uint64_t table_hash, uint64_t row_count,
                          uint32_t col0_idx, uint32_t col1_idx,
                          int32_t op_kind, int32_t pred_op, int64_t cmp_val,
                          FixedReduceResult *out) {
    if (!out || !row_count || row_count > (1ULL << 30)) return -1;
    auto e0 = Store().Find({table_hash, row_count, col0_idx, 0});
    if (!e0) return 1;

    std::shared_ptr<GpuColEntry> e1;
    if (op_kind == RES_OP_REDUCE_2COL) {
        e1 = Store().Find({table_hash, row_count, col1_idx, 0});
        if (!e1) return 1;
    }

    if ((e0->layout == COL_FIXED_COMP && e0->fixed_comp) ||
        (op_kind == RES_OP_REDUCE_2COL && e1 && e1->layout == COL_FIXED_COMP && e1->fixed_comp)) {
        return FixedCompReduce(e0, e1, op_kind, pred_op, cmp_val, out);
    }

    if (e0->layout != COL_FIXED || !e0->fixed) return 1;
    if (op_kind == RES_OP_REDUCE_2COL && (e1->layout != COL_FIXED || !e1->fixed)) return 1;
    auto &c0 = *e0->fixed;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u);
    if (!sc) return -1;
    hipStream_t stream = sc.stream();
    int64_t *d_out = reinterpret_cast<int64_t *>(sc.d_base());
    int32_t *d_mm = reinterpret_cast<int32_t *>(sc.d_base() + 256u);
    if (hipMemsetAsync(d_out, 0, 64u, stream) != hipSuccess) return -1;

    std::memset(out, 0, sizeof(*out));
    out->min_i32 = INT32_MAX;
    out->max_i32 = INT32_MIN;
    const int n32 = static_cast<int>(row_count);
    uint8_t *dummy_v = sc.d_base() + 512u;

    if (op_kind == RES_OP_FILTER_COUNT) {
        if (c0.width == 1 && cmp_val >= INT32_MIN && cmp_val <= INT32_MAX) {
            tcr_res_filter_count_i8_kernel<<<512, 256, kSmem_tcr_res_filter_count_i8, stream>>>(
                d_out, c0.has_null ? c0.d_valid : dummy_v, static_cast<signed char *>(c0.d_data),
                static_cast<int>(cmp_val), c0.has_null ? 1 : 0, n32, pred_op);
        } else if (c0.width == 2 && cmp_val >= INT32_MIN && cmp_val <= INT32_MAX) {
            tcr_fused_filter_count_i16_kernel<<<256, 256, kSmem_tcr_fused_filter_count_i16, stream>>>(
                d_out, c0.has_null ? c0.d_valid : dummy_v, static_cast<short *>(c0.d_data),
                static_cast<int>(cmp_val), c0.has_null ? 1 : 0, n32, pred_op);
        } else if (c0.width == 4) {
            ResFilterCountGenKernel<int32_t><<<512, 256, 0, stream>>>(
                static_cast<const int32_t *>(c0.d_data), c0.d_valid, row_count, pred_op, cmp_val, d_out);
        } else {
            ResFilterCountGenKernel<int64_t><<<512, 256, 0, stream>>>(
                static_cast<const int64_t *>(c0.d_data), c0.d_valid, row_count, pred_op, cmp_val, d_out);
        }
        int64_t *h_out = reinterpret_cast<int64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out, d_out, sizeof(int64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        out->sum0_lo = h_out[0];
        out->count0 = h_out[0];
        return 0;
    }

    if (op_kind == RES_OP_MINMAX) {
        int32_t *h_mm = reinterpret_cast<int32_t *>(sc.h_meta() + 64u);
        h_mm[0] = INT32_MAX;
        h_mm[1] = INT32_MIN;
        if (hipMemcpyAsync(d_mm, h_mm, 8u, hipMemcpyHostToDevice, stream) != hipSuccess) return -1;
        if (c0.width == 4) {
            tcr_fused_minmax_i32_kernel<<<256, 256, kSmem_tcr_fused_minmax_i32, stream>>>(
                d_out, d_mm, c0.has_null ? c0.d_valid : dummy_v,
                static_cast<int *>(c0.d_data), c0.has_null ? 1 : 0, n32);
        } else if (c0.width == 2) {
            ResMinMaxGenKernel<int16_t><<<512, 256, 0, stream>>>(
                static_cast<const int16_t *>(c0.d_data), c0.d_valid, row_count, d_out, d_mm);
        } else if (c0.width == 1) {
            ResMinMaxGenKernel<int8_t><<<512, 256, 0, stream>>>(
                static_cast<const int8_t *>(c0.d_data), c0.d_valid, row_count, d_out, d_mm);
        } else {
            return 1;
        }
        int64_t *h_cnt = reinterpret_cast<int64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_out, sizeof(int64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_mm, d_mm, 8u, hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        out->count0 = h_cnt[0];
        if (h_cnt[0] > 0) {
            out->min_i32 = h_mm[0];
            out->max_i32 = h_mm[1];
        }
        return 0;
    }

    if (op_kind == RES_OP_REDUCE_1COL) {
        bool is128 = false;
        if (c0.width == 1) {
            tcr_res_reduce_1col_i8_kernel<<<512, 256, kSmem_tcr_res_reduce_1col_i8, stream>>>(
                d_out, c0.has_null ? c0.d_valid : dummy_v,
                static_cast<signed char *>(c0.d_data), c0.has_null ? 1 : 0, n32);
        } else if (c0.width == 2) {
            tcr_fused_reduce_1col_i16_kernel<<<256, 256, kSmem_tcr_fused_reduce_1col_i16, stream>>>(
                d_out, c0.has_null ? c0.d_valid : dummy_v,
                static_cast<short *>(c0.d_data), c0.has_null ? 1 : 0, n32);
        } else if (c0.width == 4) {
            tcr_res_reduce_1col_i32_kernel<<<512, 256, kSmem_tcr_res_reduce_1col_i32, stream>>>(
                d_out, c0.has_null ? c0.d_valid : dummy_v,
                static_cast<int *>(c0.d_data), c0.has_null ? 1 : 0, n32);
        } else {
            is128 = true;
            tcr_fused_reduce_1col_i64_exact128_kernel<<<256, 256,
                                                        kSmem_tcr_fused_reduce_1col_i64_exact128,
                                                        stream>>>(
                d_out, c0.has_null ? c0.d_valid : dummy_v,
                static_cast<int64_t *>(c0.d_data), c0.has_null ? 1 : 0, n32);
        }
        int64_t *h_out = reinterpret_cast<int64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out, d_out, 3 * sizeof(int64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (is128) {
            out->sum0_hi = h_out[0];
            out->sum0_lo = h_out[1];
            out->count0 = h_out[2];
        } else {
            const int64_t lo = h_out[0] & 0xFFFFFFFFLL;
            out->sum0_hi = (h_out[0] - lo) >> 32;
            out->sum0_lo = lo;
            out->count0 = h_out[1];
        }
        return 0;
    }

    if (op_kind == RES_OP_REDUCE_2COL) {
        auto &c1 = *e1->fixed;
        bool exact128_layout = false;
        if (c0.width == 1 && c1.width == 2) {
            tcr_res_reduce_2col_i8_i16_kernel<<<512, 256, kSmem_tcr_res_reduce_2col_i8_i16, stream>>>(
                static_cast<signed char *>(c0.d_data), static_cast<short *>(c1.d_data), d_out,
                c0.has_null ? c0.d_valid : dummy_v, c1.has_null ? c1.d_valid : dummy_v,
                c0.has_null ? 1 : 0, c1.has_null ? 1 : 0, n32);
        } else if (c0.width == 2 && c1.width == 2 && !c0.has_null && !c1.has_null) {
            tcr_fused_reduce_2col_i16_kernel<<<256, 256, kSmem_tcr_fused_reduce_2col_i16, stream>>>(
                static_cast<short *>(c0.d_data), static_cast<short *>(c1.d_data), d_out,
                dummy_v, 0, n32);
        } else {
            exact128_layout = true;
            auto dispatch = [&](auto tag0, auto tag1) {
                using T0 = decltype(tag0);
                using T1 = decltype(tag1);
                ResReduce2ColGenKernel<T0, T1><<<512, 256, 0, stream>>>(
                    static_cast<const T0 *>(c0.d_data), c0.d_valid,
                    static_cast<const T1 *>(c1.d_data), c1.d_valid, row_count, d_out);
            };
            auto dispatch0 = [&](auto tag0) {
                if (c1.width == 1) dispatch(tag0, int8_t{});
                else if (c1.width == 2) dispatch(tag0, int16_t{});
                else if (c1.width == 4) dispatch(tag0, int32_t{});
                else dispatch(tag0, int64_t{});
            };
            if (c0.width == 1) dispatch0(int8_t{});
            else if (c0.width == 2) dispatch0(int16_t{});
            else if (c0.width == 4) dispatch0(int32_t{});
            else dispatch0(int64_t{});
        }
        int64_t *h_out = reinterpret_cast<int64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out, d_out, 6 * sizeof(int64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (exact128_layout) {
            out->sum0_hi = h_out[0];
            out->sum0_lo = h_out[1];
            out->count0 = h_out[2];
            out->sum1_hi = h_out[3];
            out->sum1 = h_out[4];
            out->count1 = h_out[5];
        } else {
            const int64_t lo0 = h_out[0] & 0xFFFFFFFFLL;
            out->sum0_hi = (h_out[0] - lo0) >> 32;
            out->sum0_lo = lo0;
            out->count0 = h_out[1];
            const int64_t lo1 = h_out[2] & 0xFFFFFFFFLL;
            out->sum1_hi = (h_out[2] - lo1) >> 32;
            out->sum1 = lo1;
            out->count1 = h_out[3];
        }
        return 0;
    }
    return -1;
}

// ============================================================================
// 5. Resident Exact INT Distinct (general COUNT(DISTINCT int64))
// ============================================================================
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ unsigned CsLaneId() {
    return threadIdx.x & static_cast<unsigned>(warpSize - 1);
}
template <class T>
__device__ __forceinline__ T CsSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up(val, delta);
}
template <class T>
__device__ __forceinline__ T CsSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down(val, delta);
}
template <class T>
__device__ __forceinline__ T CsAtomicLoadRelaxed(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
__device__ __forceinline__ unsigned CsLaneId() { return threadIdx.x & 31u; }
template <class T>
__device__ __forceinline__ T CsSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T CsSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T CsAtomicLoadRelaxed(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

__device__ __forceinline__ unsigned CsBlockReduceSum256(unsigned val) {
    __shared__ unsigned s_wave_sums[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    for (unsigned off = ws >> 1; off > 0u; off >>= 1) {
        val += CsSubgroupShflDown(val, off);
    }
    if (lane == 0u) s_wave_sums[wid] = val;
    __syncthreads();
    unsigned total = 0u;
    if (tx == 0u) {
        for (unsigned w = 0u; w < nwaves; ++w) total += s_wave_sums[w];
    }
    return total;
}

static unsigned CsGpuCuCount() {
    static const unsigned kCached = []() -> unsigned {
        int dev = 0, cus = 0;
        (void)hipGetDevice(&dev);
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<unsigned>(cus);
        }
#else
        if (hipDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev) == hipSuccess &&
            cus > 0) {
            return static_cast<unsigned>(cus);
        }
#endif
        return 64u;
    }();
    return kCached;
}

static unsigned CsPersistentGridBlocks(uint64_t n, unsigned waves_per_cu = 8u) {
    const uint64_t need = (n + 255ULL) / 256ULL;
    const uint64_t cap = std::max<uint64_t>(
        1ULL, static_cast<uint64_t>(CsGpuCuCount()) * static_cast<uint64_t>(waves_per_cu));
    return static_cast<unsigned>(need < cap ? need : cap);
}

template <class T>
__global__ __launch_bounds__(256) void ResDistinctIntKernel(
    const T *__restrict__ vals, const uint8_t *__restrict__ valid,
    uint64_t n, uint64_t *__restrict__ table, uint32_t mask,
    uint64_t *__restrict__ out_cnt, uint32_t *__restrict__ retry) {
    __shared__ uint32_t s_zero;
    __shared__ uint32_t s_abort;
    const uint32_t tx = threadIdx.x;
    const unsigned lane = CsLaneId();
    if (tx == 0u) {
        s_zero = 0u;
        s_abort = 0u;
    }
    __syncthreads();

    const uint64_t total_chunks = (n + 255ULL) / 256ULL;
    const uint64_t chunks_per_blk =
        (total_chunks + uint64_t(gridDim.x) - 1ULL) / uint64_t(gridDim.x);
    const uint64_t c_start = uint64_t(blockIdx.x) * chunks_per_blk;
    const uint64_t c_end =
        (c_start < total_chunks)
            ? ((c_start + chunks_per_blk < total_chunks) ? (c_start + chunks_per_blk) : total_chunks)
            : c_start;

    uint32_t local_new = 0u;
    uint32_t local_zero = 0u;
    bool has_last = false;
    uint64_t last_v = 0ULL;

    for (uint64_t c = c_start; c < c_end; ++c) {
        if (((c - c_start) & 31ULL) == 0ULL && c > c_start) {
            __syncthreads();
            if (tx == 0u) s_abort = CsAtomicLoadRelaxed(retry);
            __syncthreads();
            if (s_abort != 0u) break;
        }

        const uint64_t i = c * 256ULL + uint64_t(tx);
        const bool is_valid = (i < n) && (!valid || valid[i] != 0u);
        const U64 v = is_valid ? static_cast<U64>(static_cast<int64_t>(vals[i])) : 0ULL;

        // Portable wave32/wave64 adjacent-lane dedup across all active subgroup lanes
        const U64 prev_v = CsSubgroupShflUp(v, 1u);
        const uint32_t prev_ok = CsSubgroupShflUp(is_valid ? 1u : 0u, 1u);

        if (!is_valid) continue;
        const bool dup_lane = (lane > 0u) && (prev_ok != 0u) && (prev_v == v);
        const bool dup_self = has_last && (static_cast<uint64_t>(v) == last_v);
        has_last = true;
        last_v = static_cast<uint64_t>(v);
        if (dup_lane || dup_self) continue;

        if (v == 0ULL) {
            local_zero = 1u;
            continue;
        }

        const uint32_t base = MixU64To32(static_cast<uint64_t>(v));
        bool done = false;
        for (uint32_t p = 0u; p < 256u; ++p) {
            const uint32_t s = (base + p) & mask;
            const uint64_t cur = CsAtomicLoadRelaxed(table + s);
            if (cur == static_cast<uint64_t>(v)) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t old = atomicCAS(reinterpret_cast<U64 *>(table + s), 0ULL, v);
                if (old == 0ULL) {
                    ++local_new;
                    done = true;
                    break;
                }
                if (old == static_cast<uint64_t>(v)) {
                    done = true;
                    break;
                }
            }
        }
        if (!done) {
            atomicExch(retry, 1u);
        }
    }

    if (local_zero != 0u) atomicOr(&s_zero, 1u);
    const unsigned blk_new = CsBlockReduceSum256(local_new);
    if (tx == 0u) {
        if (blk_new > 0u) {
            atomicAdd(reinterpret_cast<U64 *>(out_cnt), static_cast<U64>(blk_new));
        }
        if (s_zero != 0u) {
            atomicCAS(reinterpret_cast<U64 *>(out_cnt + 1), 0ULL, 1ULL);
        }
    }
}

static int ResDistinctI64(uint64_t table_hash, uint64_t row_count,
                          uint32_t col_idx, uint64_t *distinct_out) {
    if (!distinct_out || !row_count) return -1;
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;
    if (e->layout == COL_FIXED_COMP && e->fixed_comp) {
        return FixedCompDistinctI64(e, distinct_out);
    }
    if (e->layout != COL_FIXED || !e->fixed) return 1;
    auto &c = *e->fixed;

    const uint32_t max_init_cap =
        (c.width == 1) ? 4096u : ((c.width == 2) ? (1u << 17) : (1u << 25));
    uint32_t cap = 4096u;
    while (static_cast<uint64_t>(cap) < row_count * 2ULL && cap < max_init_cap) cap <<= 1u;

    const size_t init_need = Align256(size_t(cap) * sizeof(uint64_t)) + 4096u;
    const auto lane = (init_need <= tqex_arena_pool::kFastSlotMaxResidentBytes)
                          ? tqex_arena_pool::ExecLane::FAST
                          : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(lane, init_need);
    if (!sc) return 1;
    const uint8_t *d_valid = c.has_null ? c.d_valid : nullptr;
    const unsigned blocks = CsPersistentGridBlocks(row_count, 8u);

    for (int attempt = 0; attempt < 3; ++attempt) {
        const size_t need = Align256(size_t(cap) * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need)) return 1;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_table = ba.Alloc<uint64_t>(cap);
        uint64_t *d_cnt = ba.Alloc<uint64_t>(2);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1);

        hipStream_t stream = sc.stream();
        if (hipMemsetAsync(d_table, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cnt, 0, 2 * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess)
            return -1;

        if (c.width == 8) {
            ResDistinctIntKernel<int64_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int64_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        } else if (c.width == 4) {
            ResDistinctIntKernel<int32_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int32_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        } else if (c.width == 2) {
            ResDistinctIntKernel<int16_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int16_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        } else {
            ResDistinctIntKernel<int8_t><<<blocks, 256, 0, stream>>>(
                static_cast<const int8_t *>(c.d_data), d_valid, row_count,
                d_table, cap - 1u, d_cnt, d_retry);
        }

        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cnt, 2 * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        if (*h_retry == 0u) {
            *distinct_out = h_cnt[0] + h_cnt[1];
            return 0;
        }
        if (cap >= (1u << 27)) return 1;
        cap <<= 1u;
    }
    return 1;
}

// ============================================================================
// 6. Resident Exact String Distinct (Global Dict Bitset + Flat Fallback)
// ============================================================================
__global__ void ResDictMarkSeenKernel(const uint32_t *__restrict__ codes, uint64_t n,
                                      uint32_t num_unique, uint32_t *__restrict__ seen) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t c = codes[i];
        if (c >= 1u && c <= num_unique) {
            const uint32_t w = c >> 5u;
            const uint32_t bit = 1u << (c & 31u);
            if ((seen[w] & bit) == 0u) {
                atomicOr(seen + w, bit);
            }
        }
    }
}

__global__ void ResBitsetPopcountKernel(const uint32_t *__restrict__ bits, uint32_t nw,
                                        uint64_t *__restrict__ out_cnt) {
    __shared__ uint64_t s[256];
    uint64_t acc = 0ULL;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < nw; i += gridDim.x * 256u) {
        acc += static_cast<uint64_t>(__popc(bits[i]));
    }
    const uint32_t tx = threadIdx.x;
    s[tx] = acc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s[tx] += s[tx + off];
        __syncthreads();
    }
    if (tx == 0u && s[0]) {
        atomicAdd(reinterpret_cast<U64 *>(out_cnt), static_cast<U64>(s[0]));
    }
}

__global__ void ResFlatStringDistinctKernel(const uint8_t *__restrict__ bytes,
                                            const uint32_t *__restrict__ ends,
                                            const uint64_t *__restrict__ hashes,
                                            uint32_t n, uint32_t *__restrict__ owners,
                                            uint32_t mask, uint64_t *__restrict__ out_cnt,
                                            uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t b0 = ends[i], b1 = ends[i + 1u];
    const uint32_t len = b1 - b0;
    const uint64_t h = hashes[i];
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & mask;
    const uint8_t *src = bytes + b0;

    for (uint32_t p = 0; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        uint32_t own = __hip_atomic_load(owners + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (!own) {
            const uint32_t prev = atomicCAS(owners + s, 0u, i + 1u);
            if (prev == 0u) {
                atomicAdd(reinterpret_cast<U64 *>(out_cnt), 1ULL);
                return;
            }
            own = prev;
        }
        const uint32_t o = own - 1u;
        const uint32_t ob0 = ends[o], ob1 = ends[o + 1u];
        if (ob1 - ob0 == len && BytesEqUnaligned(src, bytes + ob0, len)) {
            return;
        }
    }
    atomicExch(retry, 1u);
}

static int ResStringDistinct(uint64_t table_hash, uint64_t row_count,
                             uint32_t col_idx, uint64_t *distinct_out) {
    if (!distinct_out || !row_count) return -1;
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;

    if (e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative) {
        return NativeVarcharDistinct(table_hash, row_count, col_idx, distinct_out);
    }

    if (e->layout == COL_VARCHAR_DICT && e->vdict) {
        auto &c = *e->vdict;
        if (c.num_unique == 0u || c.ne_rows == 0u) {
            *distinct_out = (c.empty_rows > 0ULL) ? 1ULL : 0ULL;
            return 0;
        }
        const uint32_t U = c.num_unique;
        const uint32_t nw = (U + 32u) / 32u;
        const size_t need = Align256(size_t(nw) * sizeof(uint32_t)) + 4096u;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, need);
        if (!sc) return 1;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_seen = ba.Alloc<uint32_t>(nw);
        uint64_t *d_cnt = ba.Alloc<uint64_t>(1);
        hipStream_t stream = sc.stream();
        if (hipMemsetAsync(d_seen, 0, size_t(nw) * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cnt, 0, sizeof(uint64_t), stream) != hipSuccess)
            return -1;

        const uint32_t *src_codes = (c.d_ne_codes != nullptr) ? c.d_ne_codes : c.d_row_codes;
        const uint64_t src_n = (c.d_ne_codes != nullptr) ? uint64_t(c.ne_rows) : c.total_rows;
        ResDictMarkSeenKernel<<<1024, 256, 0, stream>>>(src_codes, src_n, U, d_seen);
        ResBitsetPopcountKernel<<<512, 256, 0, stream>>>(d_seen, nw, d_cnt);

        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cnt, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        *distinct_out = *h_cnt + ((c.empty_rows > 0ULL) ? 1ULL : 0ULL);
        return 0;
    }

    if (e->layout != COL_VARCHAR_FLAT || !e->vflat) return 1;
    auto &c = *e->vflat;
    if (c.ne_rows == 0) {
        *distinct_out = (c.empty_rows > 0) ? 1ULL : 0ULL;
        return 0;
    }

    uint32_t cap = 4096u;
    const uint64_t max_cap = 1ULL << 25;
    while (cap < uint64_t(c.ne_rows) * 2ULL && cap < max_cap) cap <<= 1u;

    const size_t need = Align256(size_t(c.ne_rows) * sizeof(uint64_t)) +
                        Align256(size_t(cap) * sizeof(uint32_t)) + 4096u;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, need);
    if (!sc) return 1;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_hashes = ba.Alloc<uint64_t>(c.ne_rows);
    uint32_t *d_owners = ba.Alloc<uint32_t>(cap);
    uint64_t *d_cnt = ba.Alloc<uint64_t>(1);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);

    hipStream_t stream = sc.stream();
    if (hipMemsetAsync(d_owners, 0, size_t(cap) * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cnt, 0, sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    const unsigned blocks = (c.ne_rows + 255u) / 256u;
    tcr_fused_string_hash_batch_kernel<<<blocks, 256, 0, stream>>>(
        c.d_bytes, c.d_ends, d_hashes, static_cast<int>(c.nbytes), static_cast<int>(c.ne_rows));
    ResFlatStringDistinctKernel<<<blocks, 256, 0, stream>>>(
        c.d_bytes, c.d_ends, d_hashes, c.ne_rows, d_owners, cap - 1u, d_cnt, d_retry);

    uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_cnt, d_cnt, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_retry) return 1;
    *distinct_out = *h_cnt + (c.empty_rows > 0 ? 1ULL : 0ULL);
    return 0;
}

// ============================================================================
// 7. Resident String Contains Count (Zero H2D, Dict Weighted + GPU FSST)
// ============================================================================
static void PrepareHorspool(const uint8_t *lit, unsigned len, uint8_t pat[64], uint8_t shift[16]) {
    std::memset(pat, 0, 64);
    for (unsigned i = 0; i < 16; ++i) shift[i] = static_cast<uint8_t>(len);
    for (unsigned i = 0; i < len; ++i) {
        pat[i] = lit[i];
        if (i + 1u < len) shift[lit[i] & 15u] = static_cast<uint8_t>(len - i - 1u);
    }
}

__global__ void FillUnitWeightsKernel(uint32_t *w, uint32_t n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) w[i] = 1u;
}

// Lightweight unit-weight TileLang-equivalent FSST contains count (avoids touching a weights array!)
__global__ void ResFsstContainsCountUnitKernel(
    const uint32_t *__restrict__ blk_rend, const uint32_t *__restrict__ blk_rstart,
    const uint32_t *__restrict__ blk_seg, const uint8_t *__restrict__ cbytes,
    const uint32_t *__restrict__ clens, const uint32_t *__restrict__ coffs,
    const uint64_t *__restrict__ sym_table, const uint8_t *__restrict__ sym_len,
    const uint8_t *__restrict__ pat, const uint8_t *__restrict__ shift,
    int pat_len, int negate, uint32_t n, int64_t *__restrict__ out_count) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint8_t s_shift[16];
    __shared__ uint32_t s_cnt[256];

    const uint32_t tx = threadIdx.x;
    const uint32_t seg = blk_seg[blockIdx.x];
    s_sym[tx] = sym_table[seg * 256u + tx];
    s_slen[tx] = sym_len[seg * 256u + tx];
    if (tx < 64u) s_pat[tx] = pat[tx];
    if (tx < 16u) s_shift[tx] = shift[tx];
    __syncthreads();

    uint32_t v = 0;
    const uint32_t row = blk_rstart[blockIdx.x] + tx;
    if (row < blk_rend[blockIdx.x] && row < n) {
        const uint32_t hit = FsstContainsLiteral(cbytes, coffs[row], clens[row],
                                                 s_sym, s_slen, s_pat, s_shift, pat_len);
        v = negate ? (1u - hit) : hit;
    }
    s_cnt[tx] = v;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_cnt[tx] += s_cnt[tx + off];
        __syncthreads();
    }
    if (tx == 0 && s_cnt[0]) {
        atomicAdd(reinterpret_cast<U64 *>(out_count), static_cast<U64>(s_cnt[0]));
    }
}

// High-occupancy portable (CUDA + AMD ROCm HIP, wave32/wave64 safe) dict BMH contains bitmask kernel.
// Avoids __launch_bounds__(256, 1) occupancy cap for full HBM latency hiding on multi-GB dictionaries.
__global__ void ResDictContainsBitsFastKernel(
    const uint8_t *__restrict__ dict_bytes,
    const uint32_t *__restrict__ dict_off,
    const uint32_t *__restrict__ dict_len,
    uint32_t *__restrict__ out_bits,
    const uint8_t *__restrict__ pat_bytes,
    const uint8_t *__restrict__ shift256,
    uint32_t nw, uint32_t num_unique, uint32_t pat_len) {
    __shared__ uint8_t s_shift[256];
    __shared__ uint8_t s_pat[64];
    __shared__ uint32_t s_words[8];

    const uint32_t tx = threadIdx.x;
    s_shift[tx] = shift256[tx];
    if (tx < 64u) s_pat[tx] = pat_bytes[tx];
    if (tx < 8u) s_words[tx] = 0u;
    __syncthreads();

    const uint32_t u = blockIdx.x * 256u + tx;
    if (u >= 1u && u <= num_unique) {
        const uint32_t len = dict_len[u];
        uint32_t hit = 0u;
        if (pat_len == 0u) {
            hit = 1u;
        } else if (len >= pat_len) {
            const uint8_t *__restrict__ s = dict_bytes + dict_off[u];
            if (pat_len == 1u) {
                const uint8_t p0 = s_pat[0];
                const uint64_t pmask = static_cast<uint64_t>(p0) * 0x0101010101010101ULL;
                uint32_t pos = 0u;
                while (pos < len && (reinterpret_cast<uintptr_t>(s + pos) & 7u) != 0u) {
                    if (s[pos] == p0) {
                        hit = 1u;
                        break;
                    }
                    ++pos;
                }
                if (!hit) {
                    while (pos + 8u <= len) {
                        const uint64_t w = *reinterpret_cast<const uint64_t *>(s + pos);
                        const uint64_t x = w ^ pmask;
                        if (((x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL) != 0ULL) {
                            hit = 1u;
                            break;
                        }
                        pos += 8u;
                    }
                }
                if (!hit) {
                    while (pos < len) {
                        if (s[pos] == p0) {
                            hit = 1u;
                            break;
                        }
                        ++pos;
                    }
                }
            } else {
                const uint32_t m1 = pat_len - 1u;
                const uint8_t pat_last = s_pat[m1];
                const uint8_t pat_first = s_pat[0];
                uint32_t pos = m1;
                while (pos < len) {
                    const uint8_t c = s[pos];
                    if (c == pat_last) {
                        const uint32_t start = pos - m1;
                        if (s[start] == pat_first) {
                            bool ok = true;
                            for (uint32_t j = 1u; j < m1; ++j) {
                                if (s[start + j] != s_pat[j]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) {
                                hit = 1u;
                                break;
                            }
                        }
                    }
                    pos += static_cast<uint32_t>(s_shift[c]);
                }
            }
        }
        if (hit) {
            atomicOr(s_words + (tx >> 5), 1u << (tx & 31u));
        }
    }
    __syncthreads();
    if (tx < 8u) {
        const uint32_t widx = blockIdx.x * 8u + tx;
        if (widx < nw) {
            out_bits[widx] = s_words[tx];
        }
    }
}

static int ResStringContainsCount(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                                  const uint8_t *literal, uint32_t lit_len, int32_t negate,
                                  uint64_t *count_out) {
    if (lit_len > kStrContainsMaxLiteral || !count_out || (lit_len > 0u && !literal)) return -1;
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;

    if (e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative) {
        return NativeVarcharContainsCount(table_hash, row_count, col_idx, literal, lit_len, negate,
                                          0, count_out);
    }

    if (!literal || !lit_len) return -1;

    if (e->layout == COL_VARCHAR_DICT && e->vdict) {
        auto &c = *e->vdict;
        if (c.num_unique == 0u || c.ne_rows == 0u) {
            *count_out = negate ? c.empty_rows : 0ULL;
            return 0;
        }
        const uint32_t U = c.num_unique;
        const uint32_t nw = (U + 32u) / 32u;
        const size_t need = Align256(size_t(nw) * sizeof(uint32_t)) + 4096u;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
        if (!sc) return 1;
        hipStream_t stream = sc.stream();

        uint8_t *h_meta = sc.h_meta();
        if (!h_meta) return -1;
        uint8_t *h_pat = h_meta;
        uint8_t *h_shift256 = h_meta + 64u;
        PrepareHorspool256(literal, lit_len, h_pat, h_shift256);
        std::memset(h_meta + 320u, 0, 64u);

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint8_t *d_hdr = ba.Alloc<uint8_t>(384u);
        uint8_t *d_pat = d_hdr;
        uint8_t *d_shift256 = d_hdr + 64u;
        int64_t *d_out = reinterpret_cast<int64_t *>(d_hdr + 320u);
        uint32_t *d_bits = ba.Alloc<uint32_t>(nw);

        if (hipMemcpyAsync(d_hdr, h_meta, 384u, hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemsetAsync(d_bits, 0, size_t(nw) * sizeof(uint32_t), stream) != hipSuccess)
            return -1;

        const unsigned dblks = (U + 256u) / 256u;
        ResDictContainsBitsFastKernel<<<dblks, 256, 0, stream>>>(
            c.d_dict_bytes, c.d_dict_off, c.d_dict_len, d_bits, d_pat, d_shift256,
            nw, U, lit_len);

        const bool use_sparse = (c.d_ne_codes != nullptr);
        uint32_t *codes_ptr = use_sparse ? c.d_ne_codes : c.d_row_codes;
        const int n_codes = use_sparse ? static_cast<int>(c.ne_rows) : static_cast<int>(c.total_rows);
        // Note: tcr_res_dict_bitmask_count_kernel already counts code==0 when Negate!=0 on full d_row_codes!
        const uint64_t empty_bonus = (use_sparse && negate) ? c.empty_rows : 0ULL;

        tcr_res_dict_bitmask_count_kernel<<<512, 256, kSmem_tcr_res_dict_bitmask_count, stream>>>(
            codes_ptr, d_bits, d_out, n_codes, static_cast<int>(nw), negate ? 1 : 0);

        int64_t *h_out = reinterpret_cast<int64_t *>(sc.h_meta() + 512u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out, d_out, sizeof(int64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        *count_out = static_cast<uint64_t>(*h_out) + empty_bonus;
        return 0;
    }

    if (e->layout != COL_VARCHAR_COMP && e->layout != COL_VARCHAR_FLAT) return 1;

    const size_t need = (e->layout == COL_VARCHAR_FLAT && e->vflat)
                            ? Align256(size_t(e->vflat->ne_rows) * sizeof(uint32_t)) + 4096u
                            : 4096u;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    uint8_t *h_meta = sc.h_meta();
    if (!h_meta) return -1;
    uint8_t *h_pat = h_meta;
    uint8_t *h_shift = h_meta + 64u;
    PrepareHorspool(literal, lit_len, h_pat, h_shift);
    std::memset(h_meta + 128u, 0, 64u);

    uint8_t *d_pat = sc.d_base();
    uint8_t *d_shift = sc.d_base() + 64u;
    int64_t *d_out = reinterpret_cast<int64_t *>(sc.d_base() + 128u);
    if (hipMemcpyAsync(sc.d_base(), h_meta, 192u, hipMemcpyHostToDevice, stream) != hipSuccess)
        return -1;

    uint64_t empty_bonus = 0;
    if (e->layout == COL_VARCHAR_FLAT) {
        auto &c = *e->vflat;
        empty_bonus = negate ? c.empty_rows : 0ULL;
        if (c.ne_rows > 0) {
            uint32_t *d_w = reinterpret_cast<uint32_t *>(sc.d_base() + 256u);
            const unsigned blks = (c.ne_rows + 255u) / 256u;
            FillUnitWeightsKernel<<<blks, 256, 0, stream>>>(d_w, c.ne_rows);
            tcr_fused_contains_count_kernel<<<blks, 256, kSmem_tcr_fused_contains_count, stream>>>(
                c.d_bytes, c.d_ends, d_out, d_pat, d_shift, d_w,
                static_cast<int>(c.nbytes), static_cast<int>(c.ne_rows),
                negate ? 1 : 0, static_cast<int>(lit_len));
        }
    } else {
        auto &c = *e->vcomp;
        empty_bonus = negate ? c.empty_rows : 0ULL;
        if (c.num_dict_entries > 0) {
            const unsigned dblks = (c.num_dict_entries + 255u) / 256u;
            tcr_fused_contains_count_kernel<<<dblks, 256, kSmem_tcr_fused_contains_count, stream>>>(
                c.d_dict_bytes, c.d_dict_ends, d_out, d_pat, d_shift, c.d_dict_weights,
                static_cast<int>(c.dict_nbytes), static_cast<int>(c.num_dict_entries),
                negate ? 1 : 0, static_cast<int>(lit_len));
        }
        if (c.num_fsst_blocks > 0 && c.num_fsst_rows > 0) {
            ResFsstContainsCountUnitKernel<<<c.num_fsst_blocks, 256, 0, stream>>>(
                c.d_fsst_blk_rend, c.d_fsst_blk_rstart, c.d_fsst_blk_seg,
                c.d_fsst_cbytes, c.d_fsst_clens, c.d_fsst_coffs,
                c.d_fsst_sym_table, c.d_fsst_sym_len,
                d_pat, d_shift, static_cast<int>(lit_len), negate ? 1 : 0,
                c.num_fsst_rows, d_out);
        }
    }

    int64_t *h_out = reinterpret_cast<int64_t *>(sc.h_meta() + 256u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_out, d_out, sizeof(int64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    *count_out = static_cast<uint64_t>(*h_out) + empty_bonus;
    return 0;
}

// ============================================================================
// 8. Resident Fixed Key Group-By COUNT Top-N
// ============================================================================
struct ResFixedCountSlot {
    uint64_t key_enc; // 0 = empty; else key ^ kEmptyMask
    uint64_t count;
};
constexpr uint64_t kFixedEmptyMask = 0x5A5A5A5A5A5A5A5AULL;
constexpr uint32_t kFixedMaxCands = 16384u;

template <class T>
__global__ void ResDenseFixedCountKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                         uint64_t n, int64_t min_key, int32_t has_ne, int64_t ne_val,
                                         uint64_t *__restrict__ counts, uint64_t *__restrict__ null_cnt) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (valid && !valid[i]) {
            if (!has_ne) atomicAdd(reinterpret_cast<U64 *>(null_cnt), 1ULL);
            continue;
        }
        const int64_t v = static_cast<int64_t>(vals[i]);
        if (has_ne && v == ne_val) continue;
        atomicAdd(reinterpret_cast<U64 *>(counts + static_cast<uint32_t>(v - min_key)), 1ULL);
    }
}

template <class T>
__global__ void ResHashFixedCountKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                        uint64_t n, int32_t has_ne, int64_t ne_val,
                                        ResFixedCountSlot *__restrict__ table, uint32_t mask,
                                        uint64_t *__restrict__ null_cnt, uint32_t *__restrict__ retry) {
    const uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x;
    if (i >= n) return;
    if (valid && !valid[i]) {
        if (!has_ne) atomicAdd(reinterpret_cast<U64 *>(null_cnt), 1ULL);
        return;
    }
    const int64_t v = static_cast<int64_t>(vals[i]);
    if (has_ne && v == ne_val) return;
    const uint64_t enc = static_cast<uint64_t>(v) ^ kFixedEmptyMask;
    if (enc == 0ULL) {
        // Reserve extra slot at table[mask + 1] for exact key == kFixedEmptyMask!
        atomicAdd(reinterpret_cast<U64 *>(&table[mask + 1u].count), 1ULL);
        return;
    }
    uint32_t base = MixU64To32(static_cast<uint64_t>(v));
    for (uint32_t p = 0; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        uint64_t cur = table[s].key_enc;
        if (cur == enc) {
            atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
            return;
        }
        if (cur == 0ULL) {
            const uint64_t old = atomicCAS(reinterpret_cast<U64 *>(&table[s].key_enc), 0ULL, static_cast<U64>(enc));
            if (old == 0ULL || old == enc) {
                atomicAdd(reinterpret_cast<U64 *>(&table[s].count), 1ULL);
                return;
            }
        }
    }
    atomicExch(retry, 1u);
}

__global__ void ResFixedCountHistKernel(const ResFixedCountSlot *__restrict__ table, uint32_t cap,
                                        uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c > 0ULL) {
            const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

constexpr uint32_t kFixedSketchBits = 23u;
constexpr uint32_t kFixedSketchSize = 1u << kFixedSketchBits; // 8,388,608 buckets = 32 MiB (L2-resident!)
constexpr uint32_t kFixedSketchMask = kFixedSketchSize - 1u;

// Pass 1 (heavy-hitter sketch): L2-resident 32 MiB upper-bound frequency sketch with 256-entry SMEM hot-bucket combiner.
template <class T>
__global__ void ResFixedSketchKernel(const T *__restrict__ vals, const uint8_t *__restrict__ valid,
                                     uint64_t n, int32_t has_ne, int64_t ne_val,
                                     uint32_t *__restrict__ sketch, uint32_t sketch_mask,
                                     uint64_t *__restrict__ null_cnt) {
    __shared__ uint32_t s_bkt[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_null[256];
    const uint32_t tx = threadIdx.x;
    s_bkt[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0u;
    uint32_t lnull = 0u;
    __syncthreads();

    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + tx; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (valid && !valid[i]) {
            if (!has_ne) ++lnull;
            continue;
        }
        const int64_t v = static_cast<int64_t>(vals[i]);
        if (has_ne && v == ne_val) continue;
        const uint32_t b = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        const uint32_t slot = b & 255u;
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_bkt[slot]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_bkt[slot], 0xFFFFFFFFu, b);
            cur = (old == 0xFFFFFFFFu) ? b : old;
        }
        if (cur == b) {
            atomicAdd(&s_cnt[slot], 1u);
        } else {
            atomicAdd(sketch + b, 1u);
        }
    }

    __syncthreads();
    const uint32_t fb = s_bkt[tx];
    if (fb != 0xFFFFFFFFu && s_cnt[tx] > 0u) {
        atomicAdd(sketch + fb, s_cnt[tx]);
    }
    if (valid && !has_ne) {
        s_null[tx] = lnull;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) s_null[tx] += s_null[tx + off];
            __syncthreads();
        }
        if (tx == 0u && s_null[0] > 0u) {
            atomicAdd(reinterpret_cast<U64 *>(null_cnt), static_cast<U64>(s_null[0]));
        }
    }
}

__global__ void ResSketchHistKernel(const uint32_t *__restrict__ sketch, uint32_t sketch_size,
                                    uint32_t *__restrict__ bin_cnt,
                                    uint64_t *__restrict__ bin_rows) {
    __shared__ uint32_t s_cnt[32];
    __shared__ uint64_t s_rows[32];
    const uint32_t tx = threadIdx.x;
    if (tx < 32u) {
        s_cnt[tx] = 0u;
        s_rows[tx] = 0ULL;
    }
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + tx; i < sketch_size; i += gridDim.x * 256u) {
        const uint32_t c = sketch[i];
        if (c > 0u) {
            const uint32_t bin = 31u - static_cast<uint32_t>(__clz(static_cast<int>(c)));
            atomicAdd(s_cnt + bin, 1u);
            atomicAdd(reinterpret_cast<U64 *>(s_rows + bin), static_cast<U64>(c));
        }
    }
    __syncthreads();
    if (tx < 32u && s_cnt[tx] > 0u) {
        atomicAdd(bin_cnt + tx, s_cnt[tx]);
        atomicAdd(reinterpret_cast<U64 *>(bin_rows + tx), static_cast<U64>(s_rows[tx]));
    }
}

// Pass 2 (heavy-hitter exact): L2-filtered exact heavy-hitter hash insert with 256-entry SMEM slot combiner.
template <class T>
__global__ void ResFixedSketchInsertKernel(const T *__restrict__ vals,
                                           const uint8_t *__restrict__ valid,
                                           uint64_t n, int32_t has_ne, int64_t ne_val,
                                           const uint32_t *__restrict__ sketch,
                                           uint32_t sketch_mask, uint32_t thresh,
                                           ResFixedCountSlot *__restrict__ table,
                                           uint32_t table_mask,
                                           uint32_t *__restrict__ retry) {
    __shared__ uint32_t s_slot[256];
    __shared__ uint64_t s_cnt[256];
    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    __syncthreads();

    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + tx; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        if (valid && !valid[i]) continue;
        const int64_t v = static_cast<int64_t>(vals[i]);
        if (has_ne && v == ne_val) continue;
        const uint32_t bkt = MixU64To32(static_cast<uint64_t>(v)) & sketch_mask;
        if (sketch[bkt] < thresh) continue;

        const uint64_t enc = static_cast<uint64_t>(v) ^ kFixedEmptyMask;
        if (enc == 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&table[table_mask + 1u].count), static_cast<U64>(1ULL));
            continue;
        }
        // Decorrelate hash table probe base from sketch bucket bits
        const uint32_t base =
            MixU64To32(static_cast<uint64_t>(v) ^ 0x9E3779B97F4A7C15ULL) & table_mask;
        uint32_t slot_idx = 0u;
        bool found = false;
        for (uint32_t p = 0u; p < 512u; ++p) {
            slot_idx = (base + p) & table_mask;
            const uint64_t cur = table[slot_idx].key_enc;
            if (cur == enc) {
                found = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t old = atomicCAS(
                    reinterpret_cast<U64 *>(&table[slot_idx].key_enc),
                    static_cast<U64>(0ULL), static_cast<U64>(enc));
                if (old == 0ULL || old == enc) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            atomicExch(retry, 1u);
            continue;
        }

        const uint32_t sm = slot_idx & 255u;
        uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[sm]);
        if (cur_s == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[sm], 0xFFFFFFFFu, slot_idx);
            cur_s = (old == 0xFFFFFFFFu) ? slot_idx : old;
        }
        if (cur_s == slot_idx) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[sm]), static_cast<U64>(1ULL));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[slot_idx].count), static_cast<U64>(1ULL));
        }
    }

    __syncthreads();
    const uint32_t fs = s_slot[tx];
    if (fs != 0xFFFFFFFFu && s_cnt[tx] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[tx]));
    }
}

__global__ void ResFixedCountCollectKernel(const ResFixedCountSlot *__restrict__ table, uint32_t cap,
                                           uint64_t min_cnt, FixedCountRow *__restrict__ out,
                                           uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_cnt && table[i].key_enc != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kFixedMaxCands) {
                out[pos] = {static_cast<int64_t>(table[i].key_enc ^ kFixedEmptyMask), c, 0, 0};
            }
        }
    }
}

static int ResFixedCountTopN(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                             int32_t has_filter_ne, int64_t filter_ne_val,
                             unsigned window, FixedCountRow *out, unsigned *written) {
    if (!out || !written || !window || !row_count) return -1;
    *written = 0;
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;
    if (e->layout == COL_FIXED_COMP && e->fixed_comp) {
        return FixedCompCountTopN(e, has_filter_ne, filter_ne_val, window, out, written);
    }
    if (e->layout != COL_FIXED || !e->fixed) return 1;
    auto &c = *e->fixed;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u);
    if (!sc) return -1;
    hipStream_t stream = sc.stream();

    // Fast Path A: int8_t shared-memory 256-bin TileLang histogram for narrow integer keys.
    if (c.width == 1 && !c.has_null &&
        (!has_filter_ne || (filter_ne_val >= -128 && filter_ne_val <= 127))) {
        if (!sc.Ensure(4096u)) return -1;
        stream = sc.stream();
        uint64_t *d_hist = reinterpret_cast<uint64_t *>(sc.d_base());
        uint8_t *dummy_v = sc.d_base() + 2304u;
        if (hipMemsetAsync(d_hist, 0, 256u * sizeof(uint64_t), stream) != hipSuccess) return -1;
        tcr_res_dense_count_i8_kernel<<<512, 256, kSmem_tcr_res_dense_count_i8, stream>>>(
            d_hist, dummy_v, static_cast<signed char *>(c.d_data),
            static_cast<int>(filter_ne_val), has_filter_ne ? 1 : 0, 0, static_cast<int>(row_count));
        uint64_t *h_hist = reinterpret_cast<uint64_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_hist, d_hist, 256u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        std::vector<FixedCountRow> rows;
        for (int b = 0; b < 256; ++b) {
            if (h_hist[b] > 0) rows.push_back({static_cast<int64_t>(b - 128), h_hist[b], 0, 0});
        }
        std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
            if (a.count != b.count) return a.count > b.count;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        std::memcpy(out, rows.data(), take * sizeof(FixedCountRow));
        *written = take;
        return 0;
    }

    // Fast Path B: Bounded-span direct dense array (<= 262,144 bins, fits in GPU L2!)
    // Use unsigned arithmetic to avoid signed int64_t overflow UB on full-range int64 columns.
    const uint64_t udiff = (c.max_val >= c.min_val)
                               ? (static_cast<uint64_t>(c.max_val) - static_cast<uint64_t>(c.min_val))
                               : UINT64_MAX;
    const uint64_t span = (c.max_val >= c.min_val && udiff < 262144ULL) ? (udiff + 1ULL) : 0ULL;
    if (span > 0 && span <= 262144ULL) {
        const size_t need = Align256(size_t(span) * sizeof(uint64_t)) + 4096u;
        if (!sc.Ensure(need)) return 1;
        stream = sc.stream();
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_cnts = ba.Alloc<uint64_t>(span);
        uint64_t *d_null = ba.Alloc<uint64_t>(1);
        if (hipMemsetAsync(d_cnts, 0, size_t(span) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess)
            return -1;
        if (c.width == 1) {
            ResDenseFixedCountKernel<int8_t><<<512, 256, 0, stream>>>(
                static_cast<const int8_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        } else if (c.width == 2) {
            ResDenseFixedCountKernel<int16_t><<<512, 256, 0, stream>>>(
                static_cast<const int16_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        } else if (c.width == 4) {
            ResDenseFixedCountKernel<int32_t><<<512, 256, 0, stream>>>(
                static_cast<const int32_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        } else {
            ResDenseFixedCountKernel<int64_t><<<512, 256, 0, stream>>>(
                static_cast<const int64_t *>(c.d_data), c.d_valid, row_count, c.min_val,
                has_filter_ne, filter_ne_val, d_cnts, d_null);
        }
        std::vector<uint64_t> h_cnts(span);
        uint64_t h_null = 0;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnts.data(), d_cnts, size_t(span) * sizeof(uint64_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(&h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        std::vector<FixedCountRow> rows;
        for (uint64_t i = 0; i < span; ++i) {
            if (h_cnts[i] > 0) rows.push_back({c.min_val + static_cast<int64_t>(i), h_cnts[i], 0, 0});
        }
        if (h_null > 0) rows.push_back({0, h_null, 1, 0});
        std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.is_null != b.is_null) return !a.is_null;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        std::memcpy(out, rows.data(), take * sizeof(FixedCountRow));
        *written = take;
        return 0;
    }

    // Fast Path C0: Exact L2-Resident 32 MiB Upper-Bound Frequency Sketch Heavy-Hitter Filter.
    // Since sketch[b(v)] >= f(v) for every key v, any threshold T guarantees 100% exactness (including
    // tie-breaking!) whenever >= window exact groups survive with count >= T and zero probe overflow.
    if (row_count >= 20000000ULL && row_count < (1ULL << 31) && window <= 64u) {
        const size_t sketch_need =
            Align256(size_t(kFixedSketchSize) * sizeof(uint32_t)) +
            Align256(size_t((1u << 21) + 1u) * sizeof(ResFixedCountSlot)) +
            Align256(kFixedMaxCands * sizeof(FixedCountRow)) + 8192u;
        if (sc.Ensure(sketch_need)) {
            stream = sc.stream();
            BumpAlloc sba(sc.d_base(), sc.d_cap());
            uint32_t *d_sketch = sba.Alloc<uint32_t>(kFixedSketchSize);
            ResFixedCountSlot *d_stable = sba.Alloc<ResFixedCountSlot>((1u << 21) + 1u);
            FixedCountRow *d_scands = sba.Alloc<FixedCountRow>(kFixedMaxCands);
            uint32_t *d_bin_cnt = sba.Alloc<uint32_t>(32u);
            uint64_t *d_bin_rows = sba.Alloc<uint64_t>(32u);
            uint32_t *d_shist = sba.Alloc<uint32_t>(64u);
            uint32_t *d_scand_cnt = sba.Alloc<uint32_t>(1u);
            uint64_t *d_snull = sba.Alloc<uint64_t>(1u);
            uint32_t *d_sretry = sba.Alloc<uint32_t>(1u);

            if (hipMemsetAsync(d_sketch, 0, size_t(kFixedSketchSize) * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_bin_cnt, 0, 32u * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_bin_rows, 0, 32u * sizeof(uint64_t), stream) != hipSuccess ||
                hipMemsetAsync(d_snull, 0, sizeof(uint64_t), stream) != hipSuccess)
                return -1;

            if (c.width == 4) {
                ResFixedSketchKernel<int32_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int32_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            } else if (c.width == 8) {
                ResFixedSketchKernel<int64_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int64_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            } else if (c.width == 2) {
                ResFixedSketchKernel<int16_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int16_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            } else {
                ResFixedSketchKernel<int8_t><<<1024, 256, 0, stream>>>(
                    static_cast<const int8_t *>(c.d_data), c.d_valid, row_count,
                    has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, d_snull);
            }
            ResSketchHistKernel<<<1024, 256, 0, stream>>>(
                d_sketch, kFixedSketchSize, d_bin_cnt, d_bin_rows);

            uint32_t *h_bin_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint64_t *h_bin_rows = reinterpret_cast<uint64_t *>(sc.h_meta() + 256u);
            uint64_t *h_snull = reinterpret_cast<uint64_t *>(sc.h_meta() + 512u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_bin_cnt, d_bin_cnt, 32u * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_bin_rows, d_bin_rows, 32u * sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_snull, d_snull, sizeof(uint64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;

            const uint64_t null_val = *h_snull;
            const uint64_t target_buckets = std::max<uint64_t>(uint64_t(window) * 4ULL, 64ULL);
            const uint64_t min_mega_buckets = std::max<uint64_t>(uint64_t(window) * 2ULL, 24ULL);
            uint64_t cum_buckets = 0ULL;
            uint64_t cum_rows = 0ULL;
            int sketch_T_bit = -1;
            uint64_t sel_buckets = 0ULL;
            for (int b = 31; b >= 2; --b) {
                cum_buckets += h_bin_cnt[b];
                cum_rows += h_bin_rows[b];
                if (cum_rows > 20000000ULL || cum_buckets > 524288ULL) break;
                if (cum_buckets >= target_buckets && cum_rows <= 4000000ULL) {
                    sketch_T_bit = b;
                    sel_buckets = cum_buckets;
                    break;
                }
                if (cum_rows > 4000000ULL && b >= 8 && cum_buckets >= min_mega_buckets) {
                    sketch_T_bit = b;
                    sel_buckets = cum_buckets;
                    break;
                }
            }

            if (sketch_T_bit >= 2) {
                const uint32_t sketch_T = 1u << sketch_T_bit;
                const uint32_t hcap = (sel_buckets <= 65536ULL) ? (1u << 20) : (1u << 21);
                if (hipMemsetAsync(d_stable, 0, size_t(hcap + 1u) * sizeof(ResFixedCountSlot),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_shist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_sretry, 0, sizeof(uint32_t), stream) != hipSuccess)
                    return -1;

                if (c.width == 4) {
                    ResFixedSketchInsertKernel<int32_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int32_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                } else if (c.width == 8) {
                    ResFixedSketchInsertKernel<int64_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int64_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                } else if (c.width == 2) {
                    ResFixedSketchInsertKernel<int16_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int16_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                } else {
                    ResFixedSketchInsertKernel<int8_t><<<1024, 256, 0, stream>>>(
                        static_cast<const int8_t *>(c.d_data), c.d_valid, row_count,
                        has_filter_ne, filter_ne_val, d_sketch, kFixedSketchMask, sketch_T,
                        d_stable, hcap - 1u, d_sretry);
                }
                ResFixedCountHistKernel<<<1024, 256, 0, stream>>>(d_stable, hcap, d_shist);

                uint32_t *h_shist = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint32_t *h_sretry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
                uint64_t *h_ssent = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_shist, d_shist, 64u * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_sretry, d_sretry, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_ssent, &d_stable[hcap].count, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;

                const uint32_t retry_val = *h_sretry;
                const uint64_t sent_val = *h_ssent;
                if (retry_val == 0u) {
                    const uint64_t sketch_T64 = static_cast<uint64_t>(sketch_T);
                    uint64_t valid_ge_T = ((sent_val >= sketch_T64) ? 1ULL : 0ULL) +
                                          ((null_val >= sketch_T64) ? 1ULL : 0ULL);
                    for (int b = 63; b >= sketch_T_bit; --b) {
                        valid_ge_T += h_shist[b];
                    }
                    if (valid_ge_T >= window) {
                        uint64_t cum_g = 0ULL;
                        uint64_t min_thresh = sketch_T64;
                        for (int b = 63; b >= sketch_T_bit; --b) {
                            cum_g += h_shist[b];
                            const uint64_t lo_b = 1ULL << b;
                            const uint64_t extra = ((sent_val >= lo_b) ? 1ULL : 0ULL) +
                                                   ((null_val >= lo_b) ? 1ULL : 0ULL);
                            if (cum_g + extra >= window) {
                                min_thresh = lo_b;
                                break;
                            }
                        }

                        uint32_t cand_cnt = 0u;
                        bool sketch_ok = true;
                        uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta() + 640u);
                        ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
                            d_stable, hcap, min_thresh, d_scands, d_scand_cnt);
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess)
                            return -1;
                        cand_cnt = *h_cc;
                        if (cand_cnt > kFixedMaxCands) {
                            if (hipMemsetAsync(d_scand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                                return -1;
                            ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
                                d_stable, hcap, min_thresh + 1ULL, d_scands, d_scand_cnt);
                            if (hipGetLastError() != hipSuccess ||
                                hipMemcpyAsync(h_cc, d_scand_cnt, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                hipStreamSynchronize(stream) != hipSuccess)
                                return -1;
                            const uint32_t hi_cnt = *h_cc;
                            const uint64_t extra_hi =
                                ((sent_val >= min_thresh + 1ULL) ? 1ULL : 0ULL) +
                                ((null_val >= min_thresh + 1ULL) ? 1ULL : 0ULL);
                            if (hi_cnt + extra_hi >= window && hi_cnt <= kFixedMaxCands) {
                                cand_cnt = hi_cnt;
                            } else {
                                sketch_ok = false;
                            }
                        }

                        if (sketch_ok) {
                            FixedCountRow *h_cands =
                                reinterpret_cast<FixedCountRow *>(sc.h_meta() + 1024u);
                            if (cand_cnt > 0u) {
                                if (hipMemcpyAsync(h_cands, d_scands,
                                                   size_t(cand_cnt) * sizeof(FixedCountRow),
                                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                                    hipStreamSynchronize(stream) != hipSuccess)
                                    return -1;
                            }
                            std::vector<FixedCountRow> rows;
                            rows.reserve(size_t(cand_cnt) + 2u);
                            if (cand_cnt > 0u) {
                                rows.assign(h_cands, h_cands + cand_cnt);
                            }
                            if (sent_val > 0ULL) {
                                rows.push_back({static_cast<int64_t>(kFixedEmptyMask), sent_val, 0, 0});
                            }
                            if (null_val > 0ULL) {
                                rows.push_back({0, null_val, 1, 0});
                            }
                            std::sort(rows.begin(), rows.end(),
                                      [](const FixedCountRow &a, const FixedCountRow &b) {
                                          if (a.count != b.count) return a.count > b.count;
                                          if (a.is_null != b.is_null) return !a.is_null;
                                          return a.key < b.key;
                                      });
                            if (rows.size() >= window && rows[window - 1u].count >= sketch_T64) {
                                std::memcpy(out, rows.data(), size_t(window) * sizeof(FixedCountRow));
                                *written = window;
                                return 0;
                            }
                        }
                    }
                }
            }
        }
    }

    // Fast Path C: High-cardinality open-addressed lock-free GPU hash table fallback.
    uint32_t cap = (row_count >= (1ULL << 25)) ? (1u << 25) : (1u << 23);
    const size_t need = Align256(size_t(cap + 1u) * sizeof(ResFixedCountSlot)) +
                        Align256(kFixedMaxCands * sizeof(FixedCountRow)) + 8192u;
    if (!sc.Ensure(need)) return 1;
    stream = sc.stream();
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    ResFixedCountSlot *d_table = ba.Alloc<ResFixedCountSlot>(cap + 1u);
    FixedCountRow *d_cands = ba.Alloc<FixedCountRow>(kFixedMaxCands);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1);
    uint64_t *d_null = ba.Alloc<uint64_t>(1);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);

    if (hipMemsetAsync(d_table, 0, size_t(cap + 1u) * sizeof(ResFixedCountSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_null, 0, sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    const unsigned blks = static_cast<unsigned>((row_count + 255ULL) / 256ULL);
    if (c.width == 4) {
        ResHashFixedCountKernel<int32_t><<<blks, 256, 0, stream>>>(
            static_cast<const int32_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    } else if (c.width == 8) {
        ResHashFixedCountKernel<int64_t><<<blks, 256, 0, stream>>>(
            static_cast<const int64_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    } else if (c.width == 2) {
        ResHashFixedCountKernel<int16_t><<<blks, 256, 0, stream>>>(
            static_cast<const int16_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    } else {
        ResHashFixedCountKernel<int8_t><<<blks, 256, 0, stream>>>(
            static_cast<const int8_t *>(c.d_data), c.d_valid, row_count,
            has_filter_ne, filter_ne_val, d_table, cap - 1u, d_null, d_retry);
    }

    ResFixedCountHistKernel<<<1024, 256, 0, stream>>>(d_table, cap, d_hist);
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
    uint64_t *h_null = reinterpret_cast<uint64_t *>(sc.h_meta() + 576u);
    uint64_t *h_sent = reinterpret_cast<uint64_t *>(sc.h_meta() + 640u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_null, d_null, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_sent, &d_table[cap].count, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_retry) return 1;

    uint64_t total_groups = 0, min_thresh = 1ULL;
    for (int b = 63; b >= 0; --b) {
        total_groups += h_hist[b];
        if (total_groups >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            break;
        }
    }

    uint32_t cand_cnt = 0;
    auto *h_cnt_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 704u);
    if (total_groups > 0) {
        ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
            d_table, cap, min_thresh, d_cands, d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt_pin, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        cand_cnt = *h_cnt_pin;
        if (cand_cnt > kFixedMaxCands) {
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ResFixedCountCollectKernel<<<1024, 256, 0, stream>>>(
                d_table, cap, min_thresh + 1ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_cnt_pin, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            const uint32_t hi_cnt = *h_cnt_pin;
            if (hi_cnt >= window && hi_cnt <= kFixedMaxCands) cand_cnt = hi_cnt;
            else return 1;
        }
    }

    std::vector<FixedCountRow> rows(cand_cnt);
    if (cand_cnt > 0) {
        const size_t cbytes = static_cast<size_t>(cand_cnt) * sizeof(FixedCountRow);
        if (sc.h_meta_cap() >= 1024u + cbytes) {
            uint8_t *pin_dst = sc.h_meta() + 1024u;
            if (hipMemcpyAsync(pin_dst, d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            std::memcpy(rows.data(), pin_dst, cbytes);
        } else if (hipMemcpyAsync(rows.data(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                   hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }
    if (*h_sent > 0) rows.push_back({static_cast<int64_t>(kFixedEmptyMask), *h_sent, 0, 0});
    if (*h_null > 0) rows.push_back({0, *h_null, 1, 0});

    std::sort(rows.begin(), rows.end(), [](const FixedCountRow &a, const FixedCountRow &b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.is_null != b.is_null) return !a.is_null;
        return a.key < b.key;
    });
    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    std::memcpy(out, rows.data(), take * sizeof(FixedCountRow));
    *written = take;
    return 0;
}

// ============================================================================
// 9. Resident Fixed-Key Length AVG + COUNT + HAVING Top-N
// ============================================================================
template <class T>
__global__ void ResDenseLenAvgGenKernel(const T *__restrict__ keys, const uint8_t *__restrict__ kvalid,
                                        const uint16_t *__restrict__ lens, uint64_t n,
                                        int64_t min_key, int32_t filter_nonempty,
                                        uint64_t *__restrict__ out_cnt,
                                        uint64_t *__restrict__ out_lsum,
                                        uint64_t *__restrict__ null_cnt,
                                        uint64_t *__restrict__ null_lsum) {
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint16_t l16 = lens[i];
        if (l16 == 0xFFFFu) continue;
        if (filter_nonempty && l16 == 0u) continue;
        if (kvalid && !kvalid[i]) {
            atomicAdd(reinterpret_cast<U64 *>(null_cnt), 1ULL);
            atomicAdd(reinterpret_cast<U64 *>(null_lsum), static_cast<U64>(l16));
            continue;
        }
        const uint32_t slot = static_cast<uint32_t>(static_cast<int64_t>(keys[i]) - min_key);
        atomicAdd(reinterpret_cast<U64 *>(out_cnt + slot), 1ULL);
        atomicAdd(reinterpret_cast<U64 *>(out_lsum + slot), static_cast<U64>(l16));
    }
}

static int ResFixedLenAvgTopNV2(uint64_t table_hash, uint64_t row_count,
                                uint32_t key_col_idx, uint32_t str_col_idx,
                                int32_t byte_length, int32_t filter_nonempty,
                                uint64_t min_count_excl, int32_t descending, unsigned window,
                                FixedLenAvgRow *out, unsigned *written) {
    if (!out || !written || !window || !row_count) return -1;
    *written = 0;
    const ColKey kkey{table_hash, row_count, key_col_idx, 0};
    auto ek = Store().Find(kkey);
    auto es = Store().Find({table_hash, row_count, str_col_idx, 0});
    if (!ek || !es) return 1;
    auto fk = ResolveFixedColView(kkey, ek, nullptr);
    if (!fk) return 1;

    if (es->layout == COL_VARCHAR_NATIVE_COMP && es->vnative) {
        return NativeVarcharLenAvgTopNWithFixed(*fk, *es->vnative, byte_length, filter_nonempty,
                                                min_count_excl, descending, window, out, written);
    }
    if (!byte_length) {
        // Legacy DICT/FLAT/COMP d_row_len stores byte lengths, not UTF-8 codepoint lengths.
        return 1;
    }

    const uint16_t *d_rlen = nullptr;
    if (es->layout == COL_VARCHAR_DICT && es->vdict) {
        if (es->vdict->has_len_overflow) return 1;
        d_rlen = es->vdict->d_row_len;
    } else if (es->layout == COL_VARCHAR_FLAT && es->vflat) {
        d_rlen = es->vflat->d_row_len;
    } else if (es->layout == COL_VARCHAR_COMP && es->vcomp) {
        if (es->vcomp->has_len_overflow) return 1;
        d_rlen = es->vcomp->d_row_len;
    } else {
        return 1;
    }
    auto &ck = *fk;
    const uint64_t udiff = (ck.max_val >= ck.min_val)
                               ? (static_cast<uint64_t>(ck.max_val) - static_cast<uint64_t>(ck.min_val))
                               : UINT64_MAX;
    const uint64_t span = (ck.max_val >= ck.min_val && udiff < 524288ULL) ? (udiff + 1ULL) : 0ULL;
    if (span == 0 || span > 524288ULL) return 1;

    const size_t need = 2u * Align256(size_t(span) * sizeof(uint64_t)) + 4096u;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
    if (!sc) return 1;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_cnt = ba.Alloc<uint64_t>(span);
    uint64_t *d_lsum = ba.Alloc<uint64_t>(span);
    uint64_t *d_null = ba.Alloc<uint64_t>(2);

    hipStream_t stream = sc.stream();
    if (hipMemsetAsync(d_cnt, 0, size_t(span) * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_lsum, 0, size_t(span) * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_null, 0, 2 * sizeof(uint64_t), stream) != hipSuccess)
        return -1;

    if (ck.width == 4 && !ck.has_null && row_count <= INT32_MAX) {
        // Direct TileLang AOT kernel for dense integer key length-avg aggregation.
        tcr_res_dense_len_avg_i32_kernel<<<1024, 256, 0, stream>>>(
            static_cast<int *>(ck.d_data), const_cast<ushort *>(d_rlen), d_cnt, d_lsum,
            filter_nonempty ? 1 : 0, static_cast<int>(ck.min_val),
            static_cast<int>(row_count), static_cast<int>(span));
    } else if (ck.width == 4) {
        ResDenseLenAvgGenKernel<int32_t><<<1024, 256, 0, stream>>>(
            static_cast<const int32_t *>(ck.d_data), ck.d_valid, d_rlen, row_count,
            ck.min_val, filter_nonempty, d_cnt, d_lsum, d_null, d_null + 1);
    } else if (ck.width == 2) {
        ResDenseLenAvgGenKernel<int16_t><<<1024, 256, 0, stream>>>(
            static_cast<const int16_t *>(ck.d_data), ck.d_valid, d_rlen, row_count,
            ck.min_val, filter_nonempty, d_cnt, d_lsum, d_null, d_null + 1);
    } else if (ck.width == 1) {
        ResDenseLenAvgGenKernel<int8_t><<<1024, 256, 0, stream>>>(
            static_cast<const int8_t *>(ck.d_data), ck.d_valid, d_rlen, row_count,
            ck.min_val, filter_nonempty, d_cnt, d_lsum, d_null, d_null + 1);
    } else {
        ResDenseLenAvgGenKernel<int64_t><<<1024, 256, 0, stream>>>(
            static_cast<const int64_t *>(ck.d_data), ck.d_valid, d_rlen, row_count,
            ck.min_val, filter_nonempty, d_cnt, d_lsum, d_null, d_null + 1);
    }

    const size_t span_bytes = size_t(span) * sizeof(uint64_t);
    const bool use_pinned = (2u * span_bytes + 2u * sizeof(uint64_t) <= sc.h_meta_cap());
    std::vector<uint64_t> h_cnt_vec, h_lsum_vec;
    uint64_t h_null_stack[2]{};
    uint64_t *h_cnt = nullptr;
    uint64_t *h_lsum = nullptr;
    uint64_t *h_null = nullptr;
    if (use_pinned) {
        h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        h_lsum = h_cnt + span;
        h_null = h_lsum + span;
    } else {
        h_cnt_vec.resize(span);
        h_lsum_vec.resize(span);
        h_cnt = h_cnt_vec.data();
        h_lsum = h_lsum_vec.data();
        h_null = h_null_stack;
    }
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_cnt, d_cnt, span_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_lsum, d_lsum, span_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_null, d_null, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;

    std::vector<FixedLenAvgRow> rows;
    for (uint64_t i = 0; i < span; ++i) {
        if (h_cnt[i] > min_count_excl) {
            rows.push_back({ck.min_val + static_cast<int64_t>(i), h_cnt[i], h_lsum[i], 0, 0});
        }
    }
    if (h_null[0] > min_count_excl) {
        rows.push_back({0, h_null[0], h_null[1], 1, 0});
    }
    std::sort(rows.begin(), rows.end(), [&](const FixedLenAvgRow &a, const FixedLenAvgRow &b) {
        const double aa = double(a.len_sum) / double(a.count);
        const double bb = double(b.len_sum) / double(b.count);
        if (aa != bb) return descending ? (aa > bb) : (aa < bb);
        if (a.is_null != b.is_null) return !a.is_null;
        return a.key < b.key;
    });
    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    std::memcpy(out, rows.data(), take * sizeof(FixedLenAvgRow));
    *written = take;
    return 0;
}

static int ResFixedLenAvgTopN(uint64_t table_hash, uint64_t row_count,
                              uint32_t key_col_idx, uint32_t str_col_idx,
                              int32_t filter_nonempty, uint64_t min_count_excl,
                              int32_t descending, unsigned window,
                              FixedLenAvgRow *out, unsigned *written) {
    return ResFixedLenAvgTopNV2(table_hash, row_count, key_col_idx, str_col_idx,
                                /*byte_length=*/1, filter_nonempty, min_count_excl, descending,
                                window, out, written);
}

// ============================================================================
// 10. Resident String Key Agg (Zero H2D, Zero per-query device allocation)
// ============================================================================
constexpr uint64_t kResUnsetMin = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kResKeyAggMaxCands = 4096u;

struct ResKeyAggSlot {
    uint32_t state;
    uint32_t key_off;
    uint32_t key_len;
    uint32_t _pad;
    uint64_t hash64;
    uint64_t count;
    uint64_t len_sum;
    uint64_t min_pfx;
    uint64_t min_desc;
};

struct ResKeyAggCand {
    uint32_t key_off;
    uint32_t key_len;
    uint64_t count;
    uint64_t len_sum;
    uint32_t min_off;
    uint32_t min_len;
    uint32_t has_min;
    uint32_t _pad;
};

// 8-byte aligned SWAR UTF-8 codepoint counter (exact match to CountUtf8Codepoints)
__device__ __forceinline__ uint32_t CountUtf8CodepointsSwar(const uint8_t *bytes,
                                                            uint32_t begin, uint32_t end) {
    uint32_t cont = 0u;
    uint32_t pos = begin;
    while (pos < end && (reinterpret_cast<uintptr_t>(bytes + pos) & 7u) != 0u) {
        cont += ((bytes[pos] & 0xC0u) == 0x80u) ? 1u : 0u;
        ++pos;
    }
    while (pos + 8u <= end) {
        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + pos);
        const uint64_t m = w & ~(w << 1) & 0x8080808080808080ULL;
        cont += static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(m)));
        pos += 8u;
    }
    while (pos < end) {
        cont += ((bytes[pos] & 0xC0u) == 0x80u) ? 1u : 0u;
        ++pos;
    }
    return (end - begin) - cont;
}

// 4-byte aligned word-accelerated unsigned lexicographic compare (exact match to BytesCmpUnaligned)
__device__ __forceinline__ int BytesCmpFast(const uint8_t *a, uint32_t la,
                                            const uint8_t *b, uint32_t lb) {
    const uint32_t common = la < lb ? la : lb;
    uint32_t i = 0u;
    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3u) == 0u) {
        while (i + 4u <= common) {
            const uint32_t wa = *reinterpret_cast<const uint32_t *>(a + i);
            const uint32_t wb = *reinterpret_cast<const uint32_t *>(b + i);
            if (wa != wb) break;
            i += 4u;
        }
    }
    for (; i < common; ++i) {
        if (a[i] != b[i]) return int(a[i]) - int(b[i]);
    }
    return (la > lb) - (la < lb);
}

template <bool Enable>
struct DictMinSmem {
    uint64_t pfx[256];
    uint32_t code[256];
};
template <>
struct DictMinSmem<false> {
    uint64_t pfx[1];
    uint32_t code[1];
};

// Spin-free zero-copy global dictionary KeyAgg slot & persistent SMEM-combining kernel.
struct ResDictKeyAggSlot {
    uint64_t key_ol;   // 0 = empty; else (uint64_t(klen) << 39) | (uint64_t(k0) + 1ULL)
    uint64_t count;
    uint64_t len_sum;
    uint64_t min_pfx;  // initialized to 0xFFFFFFFFFFFFFFFFULL
    uint32_t min_code; // 0 = unset; else global dict code 1..U
    uint32_t _pad;
};

__global__ void ResInitDictKeyAggTableKernel(ResDictKeyAggSlot *table, uint32_t cap) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < cap) {
        table[i].key_ol = 0ULL;
        table[i].count = 0ULL;
        table[i].len_sum = 0ULL;
        table[i].min_pfx = 0xFFFFFFFFFFFFFFFFULL;
        table[i].min_code = 0u;
        table[i]._pad = 0u;
    }
}

template <bool ComputeMin, bool CustomCapture>
__global__ void ResDictKeyAggKernel(
    const uint8_t *__restrict__ dict_bytes, const uint32_t *__restrict__ dict_off,
    const uint32_t *__restrict__ dict_len, const uint32_t *__restrict__ code_cnt,
    uint32_t num_unique, int32_t do_host_extract, int32_t byte_length,
    ::TqexDelimitedCaptureSpec capture_spec,
    ResDictKeyAggSlot *__restrict__ table, uint32_t table_mask,
    uint32_t *__restrict__ retry) {
    __shared__ uint32_t s_slot[256];
    __shared__ uint64_t s_cnt[256];
    __shared__ uint64_t s_lsum[256];
    __shared__ DictMinSmem<ComputeMin> s_min;

    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    s_lsum[tx] = 0ULL;
    if constexpr (ComputeMin) {
        s_min.pfx[tx] = 0xFFFFFFFFFFFFFFFFULL;
        s_min.code[tx] = 0u;
    }
    __syncthreads();

    for (uint32_t u = 1u + blockIdx.x * 256u + tx; u <= num_unique; u += gridDim.x * 256u) {
        const uint32_t wt = code_cnt[u];
        if (wt == 0u) continue;

        const uint32_t b0 = dict_off[u];
        const uint32_t len = dict_len[u];
        if (len == 0u) continue;
        const uint32_t b1 = b0 + len;

        uint32_t k0 = b0, k1 = b1;
        uint32_t rlen = len;
        (void)do_host_extract;
        if constexpr (CustomCapture) {
            const uint64_t span = ExtractDelimitedCaptureSpan(dict_bytes, b0, b1, capture_spec);
            k0 = static_cast<uint32_t>(span >> 32);
            k1 = static_cast<uint32_t>(span & 0xFFFFFFFFULL);
            if (!byte_length) {
                rlen = CountUtf8CodepointsSwar(dict_bytes, b0, b1);
            }
        } else {
            (void)capture_spec;
            if (!byte_length) {
                rlen = CountUtf8CodepointsSwar(dict_bytes, b0, b1);
            }
        }

        const uint32_t klen = k1 - k0;
        if (klen >= (1u << 25)) {
            atomicOr(retry, 1u);
            continue;
        }

        const uint64_t h = HashBytes64(dict_bytes, k0, k1);
        const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & table_mask;
        const uint64_t tag6 = (h >> 58) & 0x3FULL;
        const uint64_t cand_ol = (static_cast<uint64_t>(klen) << 39) | (tag6 << 33) |
                                 (static_cast<uint64_t>(k0) + 1ULL);
        const uint64_t cand_hi = cand_ol >> 33;
        const uint8_t *ksrc = dict_bytes + k0;

        uint32_t slot_idx = 0u;
        bool found = false;
        for (uint32_t p = 0u; p < 1024u; ++p) {
            slot_idx = (base + p) & table_mask;
            auto &slot = table[slot_idx];
            // key_ol transitions 0 -> cand_ol once and dict_bytes is read-only: L1-cacheable read!
            uint64_t cur = slot.key_ol;
            if (cur == 0ULL) {
                const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&slot.key_ol),
                                                static_cast<U64>(0ULL),
                                                static_cast<U64>(cand_ol));
                if (prev == 0ULL) {
                    found = true;
                    break;
                }
                cur = prev;
            }
            if ((cur >> 33) == cand_hi) {
                const uint64_t soff = (cur & 0x1FFFFFFFFULL) - 1ULL;
                if (klen == 0u || BytesEqUnaligned(ksrc, dict_bytes + soff, klen)) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            atomicOr(retry, 2u);
            continue;
        }

        const uint64_t lsum_add = static_cast<uint64_t>(rlen) * static_cast<uint64_t>(wt);
        const uint32_t b = slot_idx & 255u;
        uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[b]);
        if (cur_s == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[b], 0xFFFFFFFFu, slot_idx);
            cur_s = (old == 0xFFFFFFFFu) ? slot_idx : old;
        }
        if (cur_s == slot_idx) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[b]), static_cast<U64>(wt));
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[b]), static_cast<U64>(lsum_add));
            if constexpr (ComputeMin) {
                const uint64_t row_pfx = LoadBigEndianPrefix64(dict_bytes, b0, b1);
                const uint64_t cur_pfx = *static_cast<const volatile uint64_t *>(&s_min.pfx[b]);
                if (row_pfx <= cur_pfx) {
                    bool proceed = true;
                    if (row_pfx < cur_pfx) {
                        const uint64_t prev_pfx =
                            atomicMin(reinterpret_cast<U64 *>(&s_min.pfx[b]),
                                      static_cast<U64>(row_pfx));
                        if (row_pfx > prev_pfx) proceed = false;
                    }
                    if (proceed) {
                        uint32_t cur_mc = *static_cast<const volatile uint32_t *>(&s_min.code[b]);
                        while (true) {
                            if (cur_mc != 0u) {
                                const uint32_t co = dict_off[cur_mc];
                                const uint32_t cl = dict_len[cur_mc];
                                if (BytesCmpFast(dict_bytes + b0, len, dict_bytes + co, cl) >= 0) {
                                    break;
                                }
                            }
                            const uint32_t obs = atomicCAS(&s_min.code[b], cur_mc, u);
                            if (obs == cur_mc) break;
                            cur_mc = obs;
                        }
                    }
                }
            }
        } else {
            auto &slot = table[slot_idx];
            atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(wt));
            atomicAdd(reinterpret_cast<U64 *>(&slot.len_sum), static_cast<U64>(lsum_add));
            if constexpr (ComputeMin) {
                const uint64_t row_pfx = LoadBigEndianPrefix64(dict_bytes, b0, b1);
                const uint64_t cur_pfx =
                    __hip_atomic_load(&slot.min_pfx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (row_pfx <= cur_pfx) {
                    bool proceed = true;
                    if (row_pfx < cur_pfx) {
                        const uint64_t prev_pfx =
                            atomicMin(reinterpret_cast<U64 *>(&slot.min_pfx),
                                      static_cast<U64>(row_pfx));
                        if (row_pfx > prev_pfx) proceed = false;
                    }
                    if (proceed) {
                        uint32_t cur_mc = __hip_atomic_load(&slot.min_code, __ATOMIC_ACQUIRE,
                                                            __HIP_MEMORY_SCOPE_AGENT);
                        while (true) {
                            if (cur_mc != 0u) {
                                const uint32_t co = dict_off[cur_mc];
                                const uint32_t cl = dict_len[cur_mc];
                                if (BytesCmpFast(dict_bytes + b0, len, dict_bytes + co, cl) >= 0) {
                                    break;
                                }
                            }
                            const uint32_t obs = atomicCAS(&slot.min_code, cur_mc, u);
                            if (obs == cur_mc) break;
                            cur_mc = obs;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    const uint32_t fs = s_slot[tx];
    if (fs != 0xFFFFFFFFu && s_cnt[tx] > 0ULL) {
        auto &slot = table[fs];
        atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(s_cnt[tx]));
        atomicAdd(reinterpret_cast<U64 *>(&slot.len_sum), static_cast<U64>(s_lsum[tx]));
        if constexpr (ComputeMin) {
            const uint32_t mc = s_min.code[tx];
            if (mc != 0u) {
                const uint64_t row_pfx = s_min.pfx[tx];
                const uint64_t cur_pfx =
                    __hip_atomic_load(&slot.min_pfx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (row_pfx <= cur_pfx) {
                    bool proceed = true;
                    if (row_pfx < cur_pfx) {
                        const uint64_t prev_pfx =
                            atomicMin(reinterpret_cast<U64 *>(&slot.min_pfx),
                                      static_cast<U64>(row_pfx));
                        if (row_pfx > prev_pfx) proceed = false;
                    }
                    if (proceed) {
                        const uint32_t mb0 = dict_off[mc];
                        const uint32_t mlen = dict_len[mc];
                        uint32_t cur_mc = __hip_atomic_load(&slot.min_code, __ATOMIC_ACQUIRE,
                                                            __HIP_MEMORY_SCOPE_AGENT);
                        while (true) {
                            if (cur_mc != 0u) {
                                const uint32_t co = dict_off[cur_mc];
                                const uint32_t cl = dict_len[cur_mc];
                                if (BytesCmpFast(dict_bytes + mb0, mlen,
                                                 dict_bytes + co, cl) >= 0) {
                                    break;
                                }
                            }
                            const uint32_t obs = atomicCAS(&slot.min_code, cur_mc, mc);
                            if (obs == cur_mc) break;
                            cur_mc = obs;
                        }
                    }
                }
            }
        }
    }
}

__global__ void ResDictCollectKeyAggKernel(const ResDictKeyAggSlot *__restrict__ table, uint32_t cap,
                                           const uint32_t *__restrict__ dict_off,
                                           const uint32_t *__restrict__ dict_len,
                                           uint64_t min_cnt_excl, ResKeyAggCand *__restrict__ out,
                                           uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t ol = table[i].key_ol;
        if (ol == 0ULL || table[i].count <= min_cnt_excl) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kResKeyAggMaxCands) {
            ResKeyAggCand c{};
            c.key_off = static_cast<uint32_t>((ol & 0x1FFFFFFFFULL) - 1ULL);
            c.key_len = static_cast<uint32_t>(ol >> 39);
            c.count = table[i].count;
            c.len_sum = table[i].len_sum;
            const uint32_t mc = table[i].min_code;
            if (mc != 0u) {
                c.min_off = dict_off[mc];
                c.min_len = dict_len[mc];
                c.has_min = 1u;
            }
            out[pos] = c;
        }
    }
}

__global__ void ResInitKeyAggTableKernel(ResKeyAggSlot *table, uint32_t cap) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < cap) {
        table[i].state = 0u;
        table[i].key_off = 0u;
        table[i].key_len = 0u;
        table[i].hash64 = 0ULL;
        table[i].count = 0ULL;
        table[i].len_sum = 0ULL;
        table[i].min_pfx = 0xFFFFFFFFFFFFFFFFULL;
        table[i].min_desc = kResUnsetMin;
    }
}

template <bool ComputeMin>
__global__ void ResKeyAggInsertKernel(
    const uint8_t *__restrict__ bytes, const uint32_t *__restrict__ ends,
    const uint32_t *__restrict__ weights,
    const uint32_t *__restrict__ kbeg, const uint32_t *__restrict__ kend,
    const uint64_t *__restrict__ khash, const uint32_t *__restrict__ rlen,
    const uint64_t *__restrict__ mpfx, uint32_t n,
    ResKeyAggSlot *__restrict__ table, uint32_t table_mask,
    uint8_t *__restrict__ key_arena, uint32_t key_arena_cap, uint32_t *__restrict__ key_pos,
    uint8_t *__restrict__ min_arena, uint32_t min_arena_cap, uint32_t *__restrict__ min_pos,
    uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t k0 = kbeg[i], k1 = kend[i];
    const uint32_t klen = k1 - k0;
    const uint64_t h = khash[i];
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & table_mask;
    const volatile uint8_t *v_ka = key_arena;

    uint32_t probe = 0, slot_idx = 0;
    bool found = false;
    while (!found && probe < 1024u) {
        slot_idx = (base + probe) & table_mask;
        auto &slot = table[slot_idx];
        const uint32_t st = __hip_atomic_load(&slot.state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (st == 2u) {
            if (slot.hash64 == h && slot.key_len == klen &&
                VolatileWordBytesEqRes(bytes + k0, v_ka + slot.key_off, klen)) {
                found = true;
            } else {
                ++probe;
            }
        } else if (st == 3u) {
            return;
        } else if (st == 0u) {
            if (atomicCAS(&slot.state, 0u, 1u) == 0u) {
                uint32_t pos = 0;
                if (klen > 0) {
                    const uint32_t alen = (klen + 7u) & ~7u;
                    pos = atomicAdd(key_pos, alen);
                    if (pos > key_arena_cap || alen > key_arena_cap - pos) {
                        atomicOr(retry, 1u);
                        __threadfence();
                        atomicExch(&slot.state, 3u);
                        return;
                    }
                    uint8_t *dst = key_arena + pos;
                    const uint8_t *src = bytes + k0;
                    uint32_t c = 0;
                    for (; c + 8u <= klen; c += 8u) {
                        uint64_t w;
                        __builtin_memcpy(&w, src + c, 8);
                        __builtin_memcpy(dst + c, &w, 8);
                    }
                    for (; c < klen; ++c) dst[c] = src[c];
                }
                slot.hash64 = h;
                slot.key_off = pos;
                slot.key_len = klen;
                __threadfence();
                atomicExch(&slot.state, 2u);
                found = true;
            }
        }
    }
    if (!found) {
        atomicOr(retry, 2u);
        return;
    }

    auto &slot = table[slot_idx];
    const uint64_t wt = weights ? static_cast<uint64_t>(weights[i]) : 1ULL;
    atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(wt));
    atomicAdd(reinterpret_cast<U64 *>(&slot.len_sum),
              static_cast<U64>(static_cast<uint64_t>(rlen[i]) * wt));

    if constexpr (ComputeMin) {
        const uint64_t row_pfx = mpfx[i];
        const uint64_t cur_pfx = __hip_atomic_load(&slot.min_pfx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (row_pfx > cur_pfx) return;
        const uint64_t prev_pfx = atomicMin(reinterpret_cast<U64 *>(&slot.min_pfx), static_cast<U64>(row_pfx));
        if (row_pfx > prev_pfx) return;

        const uint32_t b0 = ends[i], b1 = ends[i + 1u];
        const uint32_t olen = b1 - b0;
        const volatile uint8_t *v_ma = min_arena;
        uint64_t cur_desc = __hip_atomic_load(&slot.min_desc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        uint64_t my_desc = kResUnsetMin;
        while (true) {
            if (cur_desc != kResUnsetMin) {
                const uint32_t coff = static_cast<uint32_t>(cur_desc >> 32);
                const uint32_t clen = static_cast<uint32_t>(cur_desc & 0xFFFFFFFFULL);
                if (VolatileBytesCmpRes(bytes + b0, olen, v_ma + coff, clen) >= 0) return;
            }
            if (my_desc == kResUnsetMin) {
                uint32_t mpos = 0;
                if (olen > 0) {
                    mpos = atomicAdd(min_pos, olen);
                    if (mpos > min_arena_cap || olen > min_arena_cap - mpos) {
                        atomicOr(retry, 4u);
                        return;
                    }
                    for (uint32_t c = 0; c < olen; ++c) min_arena[mpos + c] = bytes[b0 + c];
                }
                __threadfence();
                my_desc = (static_cast<uint64_t>(mpos) << 32) | static_cast<uint64_t>(olen);
            }
            const uint64_t obs = atomicCAS(reinterpret_cast<U64 *>(&slot.min_desc),
                                           static_cast<U64>(cur_desc), static_cast<U64>(my_desc));
            if (obs == cur_desc) return;
            cur_desc = obs;
        }
    }
}

__global__ void ResCollectKeyAggKernel(const ResKeyAggSlot *__restrict__ table, uint32_t cap,
                                       uint64_t min_cnt_excl, ResKeyAggCand *__restrict__ out,
                                       uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        if (table[i].state != 2u || table[i].count <= min_cnt_excl) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kResKeyAggMaxCands) {
            ResKeyAggCand c{};
            c.key_off = table[i].key_off;
            c.key_len = table[i].key_len;
            c.count = table[i].count;
            c.len_sum = table[i].len_sum;
            const uint64_t md = table[i].min_desc;
            if (md != kResUnsetMin) {
                c.min_off = static_cast<uint32_t>(md >> 32);
                c.min_len = static_cast<uint32_t>(md & 0xFFFFFFFFULL);
                c.has_min = 1u;
            }
            out[pos] = c;
        }
    }
}

// Rebase FSST block descriptors for a contiguous sub-range of blocks [b0..b1) whose rows start at r0.
__global__ void ResFsstStrlenChunkKernel(const uint32_t *__restrict__ blk_rend,
                                         const uint32_t *__restrict__ blk_rstart,
                                         const uint32_t *__restrict__ blk_seg,
                                         const uint8_t *__restrict__ cbytes,
                                         const uint32_t *__restrict__ clens,
                                         const uint32_t *__restrict__ coffs,
                                         const uint8_t *__restrict__ sym_len,
                                         uint32_t blk_base, uint32_t row_base, uint32_t chunk_rows,
                                         uint32_t *__restrict__ out_lens) {
    __shared__ uint8_t s_slen[256];
    const uint32_t tx = threadIdx.x;
    const uint32_t b = blk_base + blockIdx.x;
    const uint32_t seg = blk_seg[b];
    s_slen[tx] = sym_len[seg * 256u + tx];
    __syncthreads();
    const uint32_t row = blk_rstart[b] + tx;
    if (row < blk_rend[b]) {
        const uint32_t lr = row - row_base;
        if (lr < chunk_rows) {
            out_lens[lr] = FsstMeasureLen(cbytes, coffs[row], clens[row], s_slen);
        }
    }
}

__global__ void ResFsstDecodeChunkKernel(const uint32_t *__restrict__ blk_rend,
                                         const uint32_t *__restrict__ blk_rstart,
                                         const uint32_t *__restrict__ blk_seg,
                                         const uint8_t *__restrict__ cbytes,
                                         const uint32_t *__restrict__ clens,
                                         const uint32_t *__restrict__ coffs,
                                         const uint64_t *__restrict__ sym_table,
                                         const uint8_t *__restrict__ sym_len,
                                         uint32_t blk_base, uint32_t row_base, uint32_t chunk_rows,
                                         const uint32_t *__restrict__ out_ends,
                                         uint8_t *__restrict__ out_bytes) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    const uint32_t tx = threadIdx.x;
    const uint32_t b = blk_base + blockIdx.x;
    const uint32_t seg = blk_seg[b];
    s_sym[tx] = sym_table[seg * 256u + tx];
    s_slen[tx] = sym_len[seg * 256u + tx];
    __syncthreads();
    const uint32_t row = blk_rstart[b] + tx;
    if (row < blk_rend[b]) {
        const uint32_t lr = row - row_base;
        if (lr < chunk_rows) {
            FsstDecompressTo(cbytes, coffs[row], clens[row], s_sym, s_slen, out_bytes, out_ends[lr]);
        }
    }
}

__global__ void ResExtractDelimitedCaptureAndLenKernel(
    const uint8_t *__restrict__ bytes, const uint32_t *__restrict__ ends,
    uint32_t *__restrict__ out_kbeg, uint32_t *__restrict__ out_kend,
    uint64_t *__restrict__ out_khash, uint32_t *__restrict__ out_rlen,
    uint64_t *__restrict__ out_mpfx,
    ::TqexDelimitedCaptureSpec capture_spec, int32_t byte_length, uint32_t n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t b0 = ends[i];
    const uint32_t b1 = ends[i + 1u];
    const uint64_t span = ExtractDelimitedCaptureSpan(bytes, b0, b1, capture_spec);
    const uint32_t k0 = static_cast<uint32_t>(span >> 32);
    const uint32_t k1 = static_cast<uint32_t>(span & 0xFFFFFFFFULL);
    out_kbeg[i] = k0;
    out_kend[i] = k1;
    out_khash[i] = HashBytes64(bytes, k0, k1);
    out_rlen[i] = byte_length ? (b1 - b0) : CountUtf8Codepoints(bytes, b0, b1);
    out_mpfx[i] = LoadBigEndianPrefix64(bytes, b0, b1);
}

static int ResStringKeyAggV2(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                             const ::TqexDelimitedCaptureSpec *capture_spec, int32_t byte_length,
                             int32_t compute_min, int32_t filter_nonempty, uint64_t min_count_excl,
                             int32_t descending, unsigned window, StringKeyAggEmitFn emit,
                             void *user_ctx) {
    if (!emit || !window || !row_count || !filter_nonempty) return 1;
    const bool has_capture = (capture_spec != nullptr);
    if (has_capture && !IsValidDelimitedCaptureSpec(*capture_spec)) return 1;
    const ::TqexDelimitedCaptureSpec eff_spec =
        has_capture ? *capture_spec : ::TqexDelimitedCaptureSpec{};
    const int32_t do_host_extract = has_capture ? 1 : 0;

    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;

    if (e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative) {
        return NativeVarcharKeyAggV2(table_hash, row_count, col_idx, capture_spec, byte_length,
                                     compute_min, filter_nonempty, min_count_excl, descending,
                                     window, emit, user_ctx);
    }

    if (e->layout == COL_VARCHAR_DICT && e->vdict) {
        auto &c = *e->vdict;
        if (c.num_unique == 0u || c.ne_rows == 0u) return 0;
        const uint32_t U = c.num_unique;
        uint32_t cap = (row_count >= 25000000ULL) ? (1u << 22) : (1u << 19);
        if (!has_capture) {
            while (cap < uint64_t(U) * 2ULL && cap < (1u << 25)) cap <<= 1u;
        }

        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u);
        if (!sc) return 1;
        hipStream_t stream = sc.stream();

        uint32_t cand_cnt = 0u;
        ResKeyAggCand *d_cands = nullptr;
        bool dict_agg_ok = false;
        for (int attempt = 0; attempt < 3; ++attempt) {
            const size_t need =
                Align256(size_t(U + 1u) * sizeof(uint32_t)) +
                Align256(size_t(cap) * sizeof(ResDictKeyAggSlot)) +
                Align256(kResKeyAggMaxCands * sizeof(ResKeyAggCand)) + 4096u;
            if (!sc.Ensure(need)) return 1;
            stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_code_cnt = ba.Alloc<uint32_t>(U + 1u);
            ResDictKeyAggSlot *d_table = ba.Alloc<ResDictKeyAggSlot>(cap);
            d_cands = ba.Alloc<ResKeyAggCand>(kResKeyAggMaxCands);
            uint32_t *d_retry = ba.Alloc<uint32_t>(1);
            uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1);

            if (hipMemsetAsync(d_code_cnt, 0, size_t(U + 1u) * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                return -1;

            // Pass 1: count occurrences per global dictionary code via TileLang AOT kernel
            uint32_t *codes_ptr = (c.d_ne_codes != nullptr) ? c.d_ne_codes : c.d_row_codes;
            const int n_codes = (c.d_ne_codes != nullptr) ? static_cast<int>(c.ne_rows)
                                                          : static_cast<int>(c.total_rows);
            tcr_res_dict_count_u32_kernel<<<1024, 256, 0, stream>>>(
                codes_ptr, d_code_cnt, n_codes, static_cast<int>(U + 1u));

            // Pass 2: persistent zero-copy spin-free SMEM-combining aggregation over unique dict entries 1..U
            ResInitDictKeyAggTableKernel<<<(cap + 255u) / 256u, 256, 0, stream>>>(d_table, cap);
            const unsigned kblks = std::min<unsigned>(4096u, (U + 255u) / 256u);
            if (has_capture) {
                if (compute_min) {
                    ResDictKeyAggKernel<true, true><<<kblks, 256, 0, stream>>>(
                        c.d_dict_bytes, c.d_dict_off, c.d_dict_len, d_code_cnt, U,
                        do_host_extract, byte_length, eff_spec, d_table, cap - 1u, d_retry);
                } else {
                    ResDictKeyAggKernel<false, true><<<kblks, 256, 0, stream>>>(
                        c.d_dict_bytes, c.d_dict_off, c.d_dict_len, d_code_cnt, U,
                        do_host_extract, byte_length, eff_spec, d_table, cap - 1u, d_retry);
                }
            } else if (compute_min) {
                ResDictKeyAggKernel<true, false><<<kblks, 256, 0, stream>>>(
                    c.d_dict_bytes, c.d_dict_off, c.d_dict_len, d_code_cnt, U,
                    do_host_extract, byte_length, eff_spec, d_table, cap - 1u, d_retry);
            } else {
                ResDictKeyAggKernel<false, false><<<kblks, 256, 0, stream>>>(
                    c.d_dict_bytes, c.d_dict_off, c.d_dict_len, d_code_cnt, U,
                    do_host_extract, byte_length, eff_spec, d_table, cap - 1u, d_retry);
            }

            ResDictCollectKeyAggKernel<<<1024, 256, 0, stream>>>(
                d_table, cap, c.d_dict_off, c.d_dict_len, min_count_excl, d_cands, d_cand_cnt);

            uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta());
            uint32_t *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            if (*h_retry == 0u) {
                if (*h_cnt > kResKeyAggMaxCands) return 1;
                cand_cnt = *h_cnt;
                dict_agg_ok = true;
                break;
            }
            if ((*h_retry & 1u) != 0u || cap >= (1u << 24)) return 1;
            cap <<= 1u;
        }
        if (!dict_agg_ok) return 1;
        if (!cand_cnt) return 0;

        std::vector<ResKeyAggCand> cands(cand_cnt);
        if (hipMemcpyAsync(cands.data(), d_cands, cand_cnt * sizeof(ResKeyAggCand),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;

        std::sort(cands.begin(), cands.end(), [&](const ResKeyAggCand &a, const ResKeyAggCand &b) {
            const double aa = double(a.len_sum) / double(a.count);
            const double bb = double(b.len_sum) / double(b.count);
            return descending ? (aa > bb) : (aa < bb);
        });
        uint32_t fetch_n = std::min<uint32_t>(cand_cnt, window);
        if (cand_cnt > window) {
            const double cutoff = double(cands[window - 1u].len_sum) / double(cands[window - 1u].count);
            while (fetch_n < cand_cnt &&
                   (double(cands[fetch_n].len_sum) / double(cands[fetch_n].count)) == cutoff) {
                ++fetch_n;
            }
        }

        struct HostRow {
            std::vector<uint8_t> key, min_val;
            uint64_t count = 0, len_sum = 0;
            bool has_min = false;
        };
        std::vector<HostRow> rows(fetch_n);
        for (uint32_t i = 0; i < fetch_n; ++i) {
            rows[i].count = cands[i].count;
            rows[i].len_sum = cands[i].len_sum;
            rows[i].has_min = cands[i].has_min != 0;
            if (cands[i].key_len > 0) {
                rows[i].key.resize(cands[i].key_len);
                if (hipMemcpyAsync(rows[i].key.data(), c.d_dict_bytes + cands[i].key_off,
                                   cands[i].key_len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                    return -1;
            }
            if (compute_min && cands[i].has_min && cands[i].min_len > 0) {
                rows[i].min_val.resize(cands[i].min_len);
                if (hipMemcpyAsync(rows[i].min_val.data(), c.d_dict_bytes + cands[i].min_off,
                                   cands[i].min_len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                    return -1;
            }
        }
        if (hipStreamSynchronize(stream) != hipSuccess) return -1;

        std::sort(rows.begin(), rows.end(), [&](const HostRow &a, const HostRow &b) {
            const double aa = double(a.len_sum) / double(a.count);
            const double bb = double(b.len_sum) / double(b.count);
            if (aa != bb) return descending ? (aa > bb) : (aa < bb);
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        for (unsigned i = 0; i < take; ++i) {
            const auto &r = rows[i];
            if (emit(user_ctx, r.key.empty() ? nullptr : r.key.data(),
                     static_cast<uint32_t>(r.key.size()), r.count, r.len_sum,
                     r.min_val.empty() ? nullptr : r.min_val.data(),
                     static_cast<uint32_t>(r.min_val.size()), r.has_min ? 0 : 1) != 0)
                return -1;
        }
        return 0;
    }

    if (e->layout != COL_VARCHAR_COMP && e->layout != COL_VARCHAR_FLAT) return 1;

    const uint32_t cap = (row_count >= 25000000ULL) ? (1u << 23) : (1u << 21);
    const uint32_t key_cap = (row_count >= 25000000ULL) ? (512u << 20) : (64u << 20);
    const uint32_t min_cap = compute_min ? ((row_count >= 25000000ULL) ? (1280u << 20) : (256u << 20)) : 256u;
    constexpr uint32_t kChunkRows = 1u << 20; // 1M rows per VRAM chunk!
    constexpr size_t kChunkDecBytes = 256ULL << 20; // 256 MiB VRAM FSST decode buffer

    const size_t need =
        Align256(size_t(cap) * sizeof(ResKeyAggSlot)) + Align256(key_cap) + Align256(min_cap) +
        Align256(kChunkDecBytes) + Align256(size_t(kChunkRows + 1u) * sizeof(uint32_t)) * 5u +
        Align256(size_t(kChunkRows) * sizeof(uint64_t)) * 2u +
        Align256(196608u * sizeof(uint32_t)) +
        Align256(kResKeyAggMaxCands * sizeof(ResKeyAggCand)) + 8192u;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    ResKeyAggSlot *d_table = ba.Alloc<ResKeyAggSlot>(cap);
    uint8_t *d_karena = ba.Alloc<uint8_t>(key_cap);
    uint8_t *d_marena = ba.Alloc<uint8_t>(min_cap);
    uint8_t *d_dec = ba.Alloc<uint8_t>(kChunkDecBytes);
    uint32_t *d_lens = ba.Alloc<uint32_t>(kChunkRows + 1u);
    uint32_t *d_ends = ba.Alloc<uint32_t>(kChunkRows + 1u);
    uint32_t *d_kbeg = ba.Alloc<uint32_t>(kChunkRows);
    uint32_t *d_kend = ba.Alloc<uint32_t>(kChunkRows);
    uint32_t *d_rlen = ba.Alloc<uint32_t>(kChunkRows);
    uint64_t *d_khash = ba.Alloc<uint64_t>(kChunkRows);
    uint64_t *d_mpfx = ba.Alloc<uint64_t>(kChunkRows);
    uint32_t *d_scan_tmp = ba.Alloc<uint32_t>(196608u);
    ResKeyAggCand *d_cands = ba.Alloc<ResKeyAggCand>(kResKeyAggMaxCands);
    uint32_t *d_key_pos = ba.Alloc<uint32_t>(1);
    uint32_t *d_min_pos = ba.Alloc<uint32_t>(1);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1);

    ResInitKeyAggTableKernel<<<(cap + 255u) / 256u, 256, 0, stream>>>(d_table, cap);
    if (hipMemsetAsync(d_key_pos, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_min_pos, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    auto process_slice = [&](uint8_t *bytes_ptr, uint32_t *ends_ptr, uint32_t *weights_ptr,
                             uint32_t n_rows, int byte_bound) {
        for (uint32_t off = 0; off < n_rows; off += kChunkRows) {
            const uint32_t m = std::min<uint32_t>(kChunkRows, n_rows - off);
            const unsigned blks = (m + 255u) / 256u;
            if (has_capture) {
                ResExtractDelimitedCaptureAndLenKernel<<<blks, 256, 0, stream>>>(
                    bytes_ptr, ends_ptr + off, d_kbeg, d_kend, d_khash, d_rlen, d_mpfx,
                    eff_spec, byte_length ? 1 : 0, m);
            } else {
                tcr_fused_extract_host_and_len_kernel<<<blks, 256, 0, stream>>>(
                    bytes_ptr, nullptr, ends_ptr + off, d_kbeg, d_kend, d_khash, d_rlen, d_mpfx,
                    byte_bound, byte_length ? 1 : 0, 0, static_cast<int>(m));
            }
            if (compute_min) {
                ResKeyAggInsertKernel<true><<<blks, 256, 0, stream>>>(
                    bytes_ptr, ends_ptr + off, weights_ptr ? (weights_ptr + off) : nullptr,
                    d_kbeg, d_kend, d_khash, d_rlen, d_mpfx, m,
                    d_table, cap - 1u, d_karena, key_cap, d_key_pos,
                    d_marena, min_cap, d_min_pos, d_retry);
            } else {
                ResKeyAggInsertKernel<false><<<blks, 256, 0, stream>>>(
                    bytes_ptr, ends_ptr + off, weights_ptr ? (weights_ptr + off) : nullptr,
                    d_kbeg, d_kend, d_khash, d_rlen, d_mpfx, m,
                    d_table, cap - 1u, d_karena, key_cap, d_key_pos,
                    d_marena, min_cap, d_min_pos, d_retry);
            }
        }
    };

    if (e->layout == COL_VARCHAR_FLAT) {
        auto &c = *e->vflat;
        if (c.ne_rows > 0) {
            process_slice(c.d_bytes, c.d_ends, nullptr, c.ne_rows, static_cast<int>(c.nbytes));
        }
    } else {
        auto &c = *e->vcomp;
        if (c.num_dict_entries > 0) {
            process_slice(c.d_dict_bytes, c.d_dict_ends, c.d_dict_weights,
                          c.num_dict_entries, static_cast<int>(c.dict_nbytes));
        }
        // Stream GPU-resident FSST blocks in ~1M-row / <=256MiB VRAM chunks (zero H2D, zero host sync!)
        uint32_t b0 = 0;
        while (b0 < c.num_fsst_blocks) {
            const uint32_t r0 = c.h_fsst_blk_rstart[b0];
            uint64_t chunk_bytes = c.h_fsst_blk_dec_bytes[b0];
            if (chunk_bytes > kChunkDecBytes) return 1;
            uint32_t b1 = b0 + 1u;
            while (b1 < c.num_fsst_blocks &&
                   (c.h_fsst_blk_rend[b1] - r0) <= kChunkRows &&
                   chunk_bytes + c.h_fsst_blk_dec_bytes[b1] <= kChunkDecBytes) {
                chunk_bytes += c.h_fsst_blk_dec_bytes[b1];
                ++b1;
            }
            const uint32_t n_rows = c.h_fsst_blk_rend[b1 - 1u] - r0;
            const uint32_t n_blks = b1 - b0;
            ResFsstStrlenChunkKernel<<<n_blks, 256, 0, stream>>>(
                c.d_fsst_blk_rend, c.d_fsst_blk_rstart, c.d_fsst_blk_seg,
                c.d_fsst_cbytes, c.d_fsst_clens, c.d_fsst_coffs, c.d_fsst_sym_len,
                b0, r0, n_rows, d_lens);
            LaunchExclusiveScanU32(d_lens, d_ends, d_scan_tmp, n_rows, stream);
            ResFsstDecodeChunkKernel<<<n_blks, 256, 0, stream>>>(
                c.d_fsst_blk_rend, c.d_fsst_blk_rstart, c.d_fsst_blk_seg,
                c.d_fsst_cbytes, c.d_fsst_clens, c.d_fsst_coffs,
                c.d_fsst_sym_table, c.d_fsst_sym_len,
                b0, r0, n_rows, d_ends, d_dec);
            process_slice(d_dec, d_ends, nullptr, n_rows, static_cast<int>(kChunkDecBytes));
            b0 = b1;
        }
    }

    ResCollectKeyAggKernel<<<512, 256, 0, stream>>>(d_table, cap, min_count_excl, d_cands, d_cand_cnt);
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_retry || *h_cnt > kResKeyAggMaxCands) return 1;
    const uint32_t cand_cnt = *h_cnt;
    if (!cand_cnt) return 0;

    std::vector<ResKeyAggCand> cands(cand_cnt);
    {
        const size_t cbytes = static_cast<size_t>(cand_cnt) * sizeof(ResKeyAggCand);
        if (sc.h_meta_cap() >= 256u + cbytes) {
            uint8_t *pin_dst = sc.h_meta() + 256u;
            if (hipMemcpyAsync(pin_dst, d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            std::memcpy(cands.data(), pin_dst, cbytes);
        } else if (hipMemcpyAsync(cands.data(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                   hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }

    struct HostRow {
        std::vector<uint8_t> key, min_val;
        uint64_t count = 0, len_sum = 0;
        bool has_min = false;
    };
    std::vector<HostRow> rows(cand_cnt);
    for (uint32_t i = 0; i < cand_cnt; ++i) {
        rows[i].count = cands[i].count;
        rows[i].len_sum = cands[i].len_sum;
        rows[i].has_min = cands[i].has_min != 0;
        if (cands[i].key_len > 0) {
            rows[i].key.resize(cands[i].key_len);
            if (hipMemcpyAsync(rows[i].key.data(), d_karena + cands[i].key_off,
                               cands[i].key_len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                return -1;
        }
        if (compute_min && cands[i].has_min && cands[i].min_len > 0) {
            rows[i].min_val.resize(cands[i].min_len);
            if (hipMemcpyAsync(rows[i].min_val.data(), d_marena + cands[i].min_off,
                               cands[i].min_len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                return -1;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return -1;

    std::sort(rows.begin(), rows.end(), [&](const HostRow &a, const HostRow &b) {
        const double aa = double(a.len_sum) / double(a.count);
        const double bb = double(b.len_sum) / double(b.count);
        if (aa != bb) return descending ? (aa > bb) : (aa < bb);
        return a.key < b.key;
    });
    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    for (unsigned i = 0; i < take; ++i) {
        const auto &r = rows[i];
        if (emit(user_ctx, r.key.empty() ? nullptr : r.key.data(), static_cast<uint32_t>(r.key.size()),
                 r.count, r.len_sum, r.min_val.empty() ? nullptr : r.min_val.data(),
                 static_cast<uint32_t>(r.min_val.size()), r.has_min ? 0 : 1) != 0)
            return -1;
    }
    return 0;
}

static int ResStringKeyAgg(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                           int32_t do_host_extract, int32_t byte_length, int32_t compute_min,
                           int32_t filter_nonempty, uint64_t min_count_excl, int32_t descending,
                           unsigned window, StringKeyAggEmitFn emit, void *user_ctx) {
    if (do_host_extract) {
        return 1; // Unparameterized legacy URL capture removed; use res_string_key_agg_v2.
    }
    return ResStringKeyAggV2(table_hash, row_count, col_idx, nullptr, byte_length, compute_min,
                             filter_nonempty, min_count_excl, descending, window, emit, user_ctx);
}

// ============================================================================
// 11. Resident String Count Top-N (Zero-Copy Dict/Flat)
// ============================================================================
constexpr uint32_t kResStrCntMaxCands = 16384u;

// Bit 63: 1 => string lives zero-copy in d_dict_bytes; 0 => string lives in 8B-aligned d_pool.
// Bits 39..62 (24 bits): len (< 16 MiB); Bits 0..38 (39 bits): off + 1ULL.
struct ResStrCntSlot {
    uint64_t off_len;
    uint64_t count;
};
static_assert(sizeof(ResStrCntSlot) == 16);

struct ResStrCntCand {
    uint64_t off_len;
    uint64_t count;
};

__global__ void ResStrCntFlatInsertKernel(const uint8_t *__restrict__ bytes,
                                          const uint32_t *__restrict__ ends,
                                          const uint64_t *__restrict__ hashes,
                                          uint32_t n, ResStrCntSlot *__restrict__ table,
                                          uint32_t mask, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t b0 = ends[i], b1 = ends[i + 1u];
    const uint32_t len = b1 - b0;
    const uint64_t h = hashes[i];
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & mask;
    const uint8_t *src = bytes + b0;
    const uint64_t cand = (1ULL << 63) | (static_cast<uint64_t>(len) << 39) | (static_cast<uint64_t>(b0) + 1ULL);

    for (uint32_t p = 0; p < 1024u; ++p) {
        const uint32_t s = (base + p) & mask;
        auto &slot = table[s];
        uint64_t cur = __hip_atomic_load(&slot.off_len, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (!cur) {
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&slot.off_len), 0ULL, static_cast<U64>(cand));
            if (prev == 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(&slot.count), 1ULL);
                return;
            }
            cur = prev;
        }
        const uint32_t slen = static_cast<uint32_t>((cur >> 39) & 0xFFFFFFULL);
        if (slen == len) {
            const uint64_t soff = (cur & 0x7FFFFFFFFFULL) - 1ULL;
            if (len == 0u || BytesEqUnaligned(src, bytes + soff, len)) {
                atomicAdd(reinterpret_cast<U64 *>(&slot.count), 1ULL);
                return;
            }
        }
    }
    atomicOr(retry, 2u);
}

// Unified Zero-Copy-Dict + Owned-Pool-FSST Insert Kernel.
template <bool IsDictZeroCopy>
__global__ void ResStrCntCompInsertKernel(const uint8_t *__restrict__ src_bytes,
                                          const uint32_t *__restrict__ src_ends,
                                          const uint32_t *__restrict__ weights,
                                          const uint64_t *__restrict__ hashes,
                                          uint32_t n,
                                          const uint8_t *__restrict__ dict_bytes,
                                          ResStrCntSlot *__restrict__ table, uint32_t mask,
                                          uint8_t *__restrict__ pool, uint64_t pool_cap,
                                          uint64_t *__restrict__ pool_pos,
                                          uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t b0 = src_ends[i], b1 = src_ends[i + 1u];
    const uint32_t len = b1 - b0;
    if (len >= (1u << 24)) {
        atomicOr(retry, 4u);
        return;
    }
    const uint64_t wt = weights ? static_cast<uint64_t>(weights[i]) : 1ULL;
    const uint64_t h = hashes[i];
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & mask;
    const uint8_t *src = src_bytes + b0;
    const volatile uint8_t *v_pool = pool;

    uint64_t cand_ol = IsDictZeroCopy
                           ? ((1ULL << 63) | (static_cast<uint64_t>(len) << 39) |
                              (static_cast<uint64_t>(b0) + 1ULL))
                           : 0ULL;

    for (uint32_t p = 0; p < 1024u; ++p) {
        const uint32_t s = (base + p) & mask;
        auto &slot = table[s];
        uint64_t cur = __hip_atomic_load(&slot.off_len, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (!cur) {
            if (!IsDictZeroCopy && !cand_ol) {
                uint64_t off = 0ULL;
                if (len > 0u) {
                    const uint64_t alloc_len = (static_cast<uint64_t>(len) + 7ULL) & ~7ULL;
                    off = atomicAdd(reinterpret_cast<U64 *>(pool_pos), static_cast<U64>(alloc_len));
                    if (off > pool_cap || alloc_len > pool_cap - off) {
                        atomicOr(retry, 1u);
                        return;
                    }
                    uint8_t *dst = pool + off;
                    uint32_t k = 0;
                    for (; k + 8u <= len; k += 8u) {
                        uint64_t w;
                        __builtin_memcpy(&w, src + k, 8);
                        __builtin_memcpy(dst + k, &w, 8);
                    }
                    for (; k < len; ++k) dst[k] = src[k];
                    __threadfence();
                }
                cand_ol = (static_cast<uint64_t>(len) << 39) | (off + 1ULL);
            }
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&slot.off_len), 0ULL,
                                            static_cast<U64>(cand_ol));
            if (prev == 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(wt));
                return;
            }
            cur = prev;
        }
        const uint32_t slen = static_cast<uint32_t>((cur >> 39) & 0xFFFFFFULL);
        if (slen == len) {
            const uint64_t soff = (cur & 0x7FFFFFFFFFULL) - 1ULL;
            const bool is_dict = (cur >> 63) != 0ULL;
            const bool eq = (len == 0u) ||
                            (is_dict ? BytesEqUnaligned(src, dict_bytes + soff, len)
                                     : VolatileWordBytesEqRes(src, v_pool + soff, len));
            if (eq) {
                atomicAdd(reinterpret_cast<U64 *>(&slot.count), static_cast<U64>(wt));
                return;
            }
        }
    }
    atomicOr(retry, 2u);
}

__global__ void ResStrCntHistKernel(const ResStrCntSlot *__restrict__ table, uint32_t cap,
                                    uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[64];
    if (threadIdx.x < 64u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c > 0ULL) {
            const uint32_t bin = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 64u && sh[threadIdx.x]) atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
}

__global__ void ResStrCntCollectKernel(const ResStrCntSlot *__restrict__ table, uint32_t cap,
                                       uint64_t min_cnt, ResStrCntCand *__restrict__ out,
                                       uint32_t *__restrict__ out_cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += gridDim.x * 256u) {
        const uint64_t c = table[i].count;
        if (c >= min_cnt && table[i].off_len != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kResStrCntMaxCands) {
                out[pos] = {table[i].off_len, c};
            }
        }
    }
}

struct ResDictCntCand {
    uint32_t code;
    uint32_t count;
    uint32_t off;
    uint32_t len;
};

__global__ void ResDictCntHistKernel(const uint32_t *__restrict__ code_cnt, uint32_t num_unique,
                                     uint32_t *__restrict__ hist) {
    __shared__ uint32_t sh[32];
    if (threadIdx.x < 32u) sh[threadIdx.x] = 0u;
    __syncthreads();
    for (uint32_t u = 1u + blockIdx.x * 256u + threadIdx.x; u <= num_unique;
         u += gridDim.x * 256u) {
        const uint32_t cnt = code_cnt[u];
        if (cnt > 0u) {
            const uint32_t bin = 31u - static_cast<uint32_t>(__clz(static_cast<int>(cnt)));
            atomicAdd(sh + bin, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 32u && sh[threadIdx.x]) {
        atomicAdd(hist + threadIdx.x, sh[threadIdx.x]);
    }
}

__global__ void ResDictCntCollectKernel(const uint32_t *__restrict__ code_cnt,
                                        const uint32_t *__restrict__ dict_off,
                                        const uint32_t *__restrict__ dict_len,
                                        uint32_t num_unique, uint32_t min_cnt,
                                        ResDictCntCand *__restrict__ out,
                                        uint32_t *__restrict__ out_cnt) {
    for (uint32_t u = 1u + blockIdx.x * 256u + threadIdx.x; u <= num_unique;
         u += gridDim.x * 256u) {
        const uint32_t cnt = code_cnt[u];
        if (cnt >= min_cnt) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kResStrCntMaxCands) {
                out[pos] = {u, cnt, dict_off[u], dict_len[u]};
            }
        }
    }
}

static int ResStringCountTopN(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                              int32_t filter_nonempty, unsigned window,
                              StringCountEmitFn emit, void *user_ctx) {
    if (!emit || !window || !row_count) return -1;
    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e) return 1;

    if (e->layout == COL_VARCHAR_NATIVE_COMP && e->vnative) {
        return NativeVarcharCountTopN(table_hash, row_count, col_idx, filter_nonempty, window, emit,
                                      user_ctx);
    }

    if (e->layout == COL_VARCHAR_DICT && e->vdict) {
        auto &c = *e->vdict;
        struct HostRow {
            std::vector<uint8_t> key;
            uint64_t count = 0;
            bool is_null = false;
        };
        std::vector<HostRow> rows;

        if (c.num_unique > 0u && c.ne_rows > 0u) {
            const uint32_t U = c.num_unique;
            const size_t need = Align256(size_t(U + 1u) * sizeof(uint32_t)) +
                                Align256(kResStrCntMaxCands * sizeof(ResDictCntCand)) + 4096u;
            auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, need);
            if (!sc) return 1;
            hipStream_t stream = sc.stream();

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_code_cnt = ba.Alloc<uint32_t>(U + 1u);
            ResDictCntCand *d_cands = ba.Alloc<ResDictCntCand>(kResStrCntMaxCands);
            uint32_t *d_hist = ba.Alloc<uint32_t>(32u);
            uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);

            if (hipMemsetAsync(d_code_cnt, 0, size_t(U + 1u) * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_hist, 0, 32u * sizeof(uint32_t), stream) != hipSuccess ||
                hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                return -1;

            uint32_t *codes_ptr = (c.d_ne_codes != nullptr) ? c.d_ne_codes : c.d_row_codes;
            const int n_codes = (c.d_ne_codes != nullptr) ? static_cast<int>(c.ne_rows)
                                                          : static_cast<int>(c.total_rows);
            tcr_res_dict_count_u32_kernel<<<1024, 256, 0, stream>>>(
                codes_ptr, d_code_cnt, n_codes, static_cast<int>(U + 1u));

            const unsigned hblks = std::min<unsigned>(1024u, (U + 255u) / 256u);
            ResDictCntHistKernel<<<hblks, 256, 0, stream>>>(d_code_cnt, U, d_hist);

            uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_hist, d_hist, 32u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;

            uint64_t total_groups = 0;
            uint32_t min_thresh = 1u;
            for (int b = 31; b >= 0; --b) {
                total_groups += h_hist[b];
                if (total_groups >= window) {
                    min_thresh = (b == 0) ? 1u : (1u << b);
                    break;
                }
            }

            uint32_t cand_cnt = 0;
            if (total_groups > 0) {
                ResDictCntCollectKernel<<<hblks, 256, 0, stream>>>(
                    d_code_cnt, c.d_dict_off, c.d_dict_len, U, min_thresh, d_cands, d_cand_cnt);
                uint32_t *h_cc = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_cc, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;
                cand_cnt = *h_cc;
                if (cand_cnt > kResStrCntMaxCands) {
                    uint32_t lo = min_thresh;
                    uint32_t hi = (min_thresh < (1u << 30)) ? (min_thresh * 2u) : UINT32_MAX;
                    bool ok = false;
                    for (int iter = 0; iter < 16 && lo < hi; ++iter) {
                        const uint32_t mid = (iter == 0) ? (lo + 1u) : (lo + (hi - lo) / 2u);
                        if (mid <= lo) break;
                        if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
                            return -1;
                        ResDictCntCollectKernel<<<hblks, 256, 0, stream>>>(
                            d_code_cnt, c.d_dict_off, c.d_dict_len, U, mid, d_cands, d_cand_cnt);
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_cc, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess)
                            return -1;
                        const uint32_t mc = *h_cc;
                        if (mc >= window && mc <= kResStrCntMaxCands) {
                            cand_cnt = mc;
                            ok = true;
                            break;
                        }
                        if (mc > kResStrCntMaxCands) {
                            lo = mid;
                        } else {
                            if (iter == 0) break;
                            hi = mid;
                        }
                    }
                    if (!ok) return 1;
                }
            }

            if (cand_cnt > 0u) {
                ResDictCntCand *h_cands = reinterpret_cast<ResDictCntCand *>(sc.h_meta());
                if (hipMemcpyAsync(h_cands, d_cands, size_t(cand_cnt) * sizeof(ResDictCntCand),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess)
                    return -1;

                std::sort(h_cands, h_cands + cand_cnt,
                          [](const ResDictCntCand &a, const ResDictCntCand &b) {
                              return a.count > b.count;
                          });
                const uint32_t cutoff = (cand_cnt > window) ? h_cands[window - 1u].count : 0u;
                uint32_t fetch_n = 0u;
                while (fetch_n < cand_cnt &&
                       (fetch_n < window || h_cands[fetch_n].count == cutoff)) {
                    ++fetch_n;
                }
                rows.resize(fetch_n);
                for (uint32_t i = 0u; i < fetch_n; ++i) {
                    rows[i].count = h_cands[i].count;
                    if (h_cands[i].len > 0u) {
                        rows[i].key.resize(h_cands[i].len);
                        if (hipMemcpyAsync(rows[i].key.data(), c.d_dict_bytes + h_cands[i].off,
                                           h_cands[i].len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                            return -1;
                    }
                }
                if (hipStreamSynchronize(stream) != hipSuccess) return -1;
            }
        }

        if (!filter_nonempty) {
            if (c.empty_rows > 0ULL) {
                HostRow er;
                er.count = c.empty_rows;
                rows.push_back(std::move(er));
            }
            if (c.null_rows > 0ULL) {
                HostRow nr;
                nr.count = c.null_rows;
                nr.is_null = true;
                rows.push_back(std::move(nr));
            }
        }

        std::sort(rows.begin(), rows.end(), [](const HostRow &a, const HostRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.is_null != b.is_null) return !a.is_null;
            return a.key < b.key;
        });

        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        for (unsigned i = 0; i < take; ++i) {
            const auto &r = rows[i];
            if (emit(user_ctx, r.key.empty() ? nullptr : r.key.data(),
                     static_cast<uint32_t>(r.key.size()), r.is_null ? 1 : 0, r.count) != 0)
                return -1;
        }
        return 0;
    }

    if (e->layout != COL_VARCHAR_FLAT && e->layout != COL_VARCHAR_COMP) return 1;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 0u);
    if (!sc) return 1;

    uint32_t cap = 1u << 24;
    uint64_t pool_cap = 0;
    const uint8_t *dict_bytes_ptr = nullptr;
    uint64_t empty_rows = 0, null_rows = 0;

    if (e->layout == COL_VARCHAR_FLAT) {
        auto &c = *e->vflat;
        empty_rows = c.empty_rows;
        null_rows = c.null_rows;
        dict_bytes_ptr = c.d_bytes;
        cap = 4096u;
        while (cap < uint64_t(c.ne_rows) * 2ULL && cap < (1u << 25)) cap <<= 1u;
        pool_cap = 256u; // zero-copy!
    } else {
        auto &c = *e->vcomp;
        empty_rows = c.empty_rows;
        null_rows = c.null_rows;
        dict_bytes_ptr = c.d_dict_bytes;
        cap = (row_count >= 25000000ULL) ? (1u << 25) : (1u << 23);
        // Only unique FSST strings need pool space (Dict strings are zero-copy!)
        if (c.num_fsst_rows == 0) {
            pool_cap = 256u;
        } else {
            const uint64_t est = std::max<uint64_t>(256ULL << 20, c.fsst_cbytes_len * 3ULL);
            pool_cap = std::min<uint64_t>(4096ULL << 20, est);
        }
    }

    constexpr uint32_t kChunkRows = 1u << 20;
    constexpr size_t kChunkDecBytes = 256ULL << 20;
    const size_t flat_hash_bytes = (e->layout == COL_VARCHAR_FLAT)
                                       ? Align256(size_t(e->vflat->ne_rows) * sizeof(uint64_t))
                                       : Align256(size_t(kChunkRows) * sizeof(uint64_t));
    const size_t comp_aux_bytes =
        (e->layout == COL_VARCHAR_COMP)
            ? (Align256(kChunkDecBytes) + 2u * Align256(size_t(kChunkRows + 1u) * sizeof(uint32_t)) +
               Align256(196608u * sizeof(uint32_t)))
            : 0u;
    const size_t need = Align256(size_t(cap) * sizeof(ResStrCntSlot)) + Align256(pool_cap) +
                        flat_hash_bytes + comp_aux_bytes +
                        Align256(kResStrCntMaxCands * sizeof(ResStrCntCand)) + 8192u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    ResStrCntSlot *d_table = ba.Alloc<ResStrCntSlot>(cap);
    uint8_t *d_pool = ba.Alloc<uint8_t>(pool_cap);
    ResStrCntCand *d_cands = ba.Alloc<ResStrCntCand>(kResStrCntMaxCands);
    uint64_t *d_pool_pos = ba.Alloc<uint64_t>(1);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1);
    uint32_t *d_hist = ba.Alloc<uint32_t>(64);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1);

    if (hipMemsetAsync(d_table, 0, size_t(cap) * sizeof(ResStrCntSlot), stream) != hipSuccess ||
        hipMemsetAsync(d_pool_pos, 0, sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess)
        return -1;

    if (e->layout == COL_VARCHAR_FLAT) {
        auto &c = *e->vflat;
        if (c.ne_rows > 0) {
            uint64_t *d_hashes = ba.Alloc<uint64_t>(c.ne_rows);
            const unsigned blks = (c.ne_rows + 255u) / 256u;
            tcr_fused_string_hash_batch_kernel<<<blks, 256, 0, stream>>>(
                c.d_bytes, c.d_ends, d_hashes, static_cast<int>(c.nbytes), static_cast<int>(c.ne_rows));
            ResStrCntFlatInsertKernel<<<blks, 256, 0, stream>>>(
                c.d_bytes, c.d_ends, d_hashes, c.ne_rows, d_table, cap - 1u, d_retry);
        }
    } else {
        auto &c = *e->vcomp;
        uint64_t *d_hashes = ba.Alloc<uint64_t>(kChunkRows);
        uint8_t *d_dec = ba.Alloc<uint8_t>(kChunkDecBytes);
        uint32_t *d_lens = ba.Alloc<uint32_t>(kChunkRows + 1u);
        uint32_t *d_ends = ba.Alloc<uint32_t>(kChunkRows + 1u);
        uint32_t *d_scan_tmp = ba.Alloc<uint32_t>(196608u);

        // 1. Weighted Dictionary entries (ZERO-COPY into hash table!)
        for (uint32_t off = 0; off < c.num_dict_entries; off += kChunkRows) {
            const uint32_t m = std::min<uint32_t>(kChunkRows, c.num_dict_entries - off);
            const unsigned blks = (m + 255u) / 256u;
            tcr_fused_string_hash_batch_kernel<<<blks, 256, 0, stream>>>(
                c.d_dict_bytes, c.d_dict_ends + off, d_hashes,
                static_cast<int>(c.dict_nbytes), static_cast<int>(m));
            ResStrCntCompInsertKernel<true><<<blks, 256, 0, stream>>>(
                c.d_dict_bytes, c.d_dict_ends + off, c.d_dict_weights + off, d_hashes, m,
                c.d_dict_bytes, d_table, cap - 1u, d_pool, pool_cap, d_pool_pos, d_retry);
        }

        // 2. GPU-resident FSST blocks in ~1M-row / <=256MiB VRAM chunks (zero H2D, zero host sync!)
        uint32_t b0 = 0;
        while (b0 < c.num_fsst_blocks) {
            const uint32_t r0 = c.h_fsst_blk_rstart[b0];
            uint64_t chunk_bytes = c.h_fsst_blk_dec_bytes[b0];
            if (chunk_bytes > kChunkDecBytes) return 1;
            uint32_t b1 = b0 + 1u;
            while (b1 < c.num_fsst_blocks &&
                   (c.h_fsst_blk_rend[b1] - r0) <= kChunkRows &&
                   chunk_bytes + c.h_fsst_blk_dec_bytes[b1] <= kChunkDecBytes) {
                chunk_bytes += c.h_fsst_blk_dec_bytes[b1];
                ++b1;
            }
            const uint32_t n_rows = c.h_fsst_blk_rend[b1 - 1u] - r0;
            const uint32_t n_blks = b1 - b0;
            ResFsstStrlenChunkKernel<<<n_blks, 256, 0, stream>>>(
                c.d_fsst_blk_rend, c.d_fsst_blk_rstart, c.d_fsst_blk_seg,
                c.d_fsst_cbytes, c.d_fsst_clens, c.d_fsst_coffs, c.d_fsst_sym_len,
                b0, r0, n_rows, d_lens);
            LaunchExclusiveScanU32(d_lens, d_ends, d_scan_tmp, n_rows, stream);
            ResFsstDecodeChunkKernel<<<n_blks, 256, 0, stream>>>(
                c.d_fsst_blk_rend, c.d_fsst_blk_rstart, c.d_fsst_blk_seg,
                c.d_fsst_cbytes, c.d_fsst_clens, c.d_fsst_coffs,
                c.d_fsst_sym_table, c.d_fsst_sym_len,
                b0, r0, n_rows, d_ends, d_dec);
            const unsigned blks = (n_rows + 255u) / 256u;
            tcr_fused_string_hash_batch_kernel<<<blks, 256, 0, stream>>>(
                d_dec, d_ends, d_hashes, static_cast<int>(kChunkDecBytes), static_cast<int>(n_rows));
            ResStrCntCompInsertKernel<false><<<blks, 256, 0, stream>>>(
                d_dec, d_ends, nullptr, d_hashes, n_rows,
                c.d_dict_bytes, d_table, cap - 1u, d_pool, pool_cap, d_pool_pos, d_retry);
            b0 = b1;
        }
    }

    ResStrCntHistKernel<<<1024, 256, 0, stream>>>(d_table, cap, d_hist);
    uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
    uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 512u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    if (*h_retry) return 1;

    uint64_t total_groups = 0, min_thresh = 1ULL;
    for (int b = 63; b >= 0; --b) {
        total_groups += h_hist[b];
        if (total_groups >= window) {
            min_thresh = (b == 0) ? 1ULL : (1ULL << b);
            break;
        }
    }

    uint32_t cand_cnt = 0;
    auto *h_cnt_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 576u);
    if (total_groups > 0) {
        ResStrCntCollectKernel<<<1024, 256, 0, stream>>>(d_table, cap, min_thresh, d_cands, d_cand_cnt);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt_pin, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess)
            return -1;
        cand_cnt = *h_cnt_pin;
        if (cand_cnt > kResStrCntMaxCands) {
            if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            ResStrCntCollectKernel<<<1024, 256, 0, stream>>>(
                d_table, cap, min_thresh + 1ULL, d_cands, d_cand_cnt);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_cnt_pin, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            const uint32_t hi_cnt = *h_cnt_pin;
            if (hi_cnt >= window && hi_cnt <= kResStrCntMaxCands) cand_cnt = hi_cnt;
            else return 1;
        }
    }

    struct HostRow {
        std::vector<uint8_t> key;
        uint64_t count = 0;
        bool is_null = false;
    };
    std::vector<HostRow> rows;
    rows.reserve(cand_cnt + 2u);

    if (cand_cnt > 0) {
        std::vector<ResStrCntCand> cands(cand_cnt);
        const size_t cbytes = static_cast<size_t>(cand_cnt) * sizeof(ResStrCntCand);
        if (sc.h_meta_cap() >= 1024u + cbytes) {
            uint8_t *pin_dst = sc.h_meta() + 1024u;
            if (hipMemcpyAsync(pin_dst, d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess)
                return -1;
            std::memcpy(cands.data(), pin_dst, cbytes);
        } else if (hipMemcpyAsync(cands.data(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                   hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        std::sort(cands.begin(), cands.end(), [](const ResStrCntCand &a, const ResStrCntCand &b) {
            return a.count > b.count;
        });
        const uint64_t cutoff = (cand_cnt > window) ? cands[window - 1u].count : 0ULL;
        uint32_t fetch_n = 0;
        while (fetch_n < cand_cnt && (fetch_n < window || cands[fetch_n].count == cutoff)) ++fetch_n;
        rows.resize(fetch_n);
        for (uint32_t i = 0; i < fetch_n; ++i) {
            const uint64_t ol = cands[i].off_len;
            const bool is_dict = (ol >> 63) != 0ULL;
            const uint32_t len = static_cast<uint32_t>((ol >> 39) & 0xFFFFFFULL);
            const uint64_t off = (ol & 0x7FFFFFFFFFULL) - 1ULL;
            rows[i].count = cands[i].count;
            if (len > 0) {
                rows[i].key.resize(len);
                const uint8_t *src = is_dict ? (dict_bytes_ptr + off) : (d_pool + off);
                if (hipMemcpyAsync(rows[i].key.data(), src, len, hipMemcpyDeviceToHost, stream) != hipSuccess)
                    return -1;
            }
        }
        if (hipStreamSynchronize(stream) != hipSuccess) return -1;
    }

    if (!filter_nonempty) {
        if (empty_rows > 0) {
            HostRow er;
            er.count = empty_rows;
            rows.push_back(std::move(er));
        }
        if (null_rows > 0) {
            HostRow nr;
            nr.count = null_rows;
            nr.is_null = true;
            rows.push_back(std::move(nr));
        }
    }

    std::sort(rows.begin(), rows.end(), [](const HostRow &a, const HostRow &b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.is_null != b.is_null) return !a.is_null;
        return a.key < b.key;
    });

    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    for (unsigned i = 0; i < take; ++i) {
        const auto &r = rows[i];
        if (emit(user_ctx, r.key.empty() ? nullptr : r.key.data(),
                 static_cast<uint32_t>(r.key.size()), r.is_null ? 1 : 0, r.count) != 0)
            return -1;
    }
    return 0;
}

// ============================================================================
// 4. Ephemeral LocalDict Compressed-Domain Weighted Extraction (TCR A3)
// ============================================================================
constexpr uint32_t kLdRowTileSize = 8192u;
constexpr uint32_t kLdEntryTileSize = 4096u;
constexpr uint32_t kLdSmemHistCap = 2048u;
constexpr uint64_t kLdSmallGpuMaxFlatVarcharBytes = 512ULL << 20;  // 512 MiB cap on <= 32 GiB GPUs
constexpr uint64_t kLdLargeGpuMaxFlatVarcharBytes = 1536ULL << 20; // 1.5 GiB cap on >= 40 GiB GPUs
constexpr uint64_t kLdMinCountSlotsCap = 48000000ULL;

constexpr size_t kLdPoolMinBlockBytes = 4096u;
constexpr size_t kLdPoolSmallGpuMaxBlockBytes = 128ULL << 20;      // 128 MiB fallback slab on <= 32 GiB GPUs
constexpr size_t kLdPoolLargeGpuMaxBlockBytes = 512ULL << 20;      // 512 MiB fallback slab on >= 40 GiB GPUs
constexpr size_t kLdPoolSmallGpuMaxCacheBytes = 128ULL << 20;      // 128 MiB fallback cap on <= 32 GiB GPUs
constexpr size_t kLdPoolLargeGpuMaxCacheBytes = 2048ULL << 20;     // 2.0 GiB fallback cap on >= 40 GiB GPUs
constexpr size_t kLdPoolHeadroomCheckMinBytes = 64ULL << 20;       // 64 MiB proactive headroom threshold
constexpr size_t kLdPoolMaxRecycledLruNodes = 1024u;

struct LdOptionalTcrPoolOps {
    using AllocFn = int32_t (*)(uint64_t, void **, int32_t);
    using FreeFn = int32_t (*)(void *, int32_t);
    AllocFn alloc_fn = nullptr;
    FreeFn free_fn = nullptr;
};

static const LdOptionalTcrPoolOps &GetLdOptionalTcrPoolOps() {
    static const LdOptionalTcrPoolOps ops = []() -> LdOptionalTcrPoolOps {
        LdOptionalTcrPoolOps res{};
#if !defined(_WIN32)
        auto resolve = [](const char *sym_name) -> void * {
            void *sym = dlsym(RTLD_DEFAULT, sym_name);
            if (!sym) {
                Dl_info info{};
                if (dladdr(reinterpret_cast<const void *>(&GetLdOptionalTcrPoolOps), &info) != 0 &&
                    info.dli_fname != nullptr) {
                    if (void *self_h = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                        sym = dlsym(self_h, sym_name);
                        dlclose(self_h);
                    }
                }
            }
            return sym;
        };
        void *sa = resolve("tqex_tcr_device_alloc_v1");
        void *sf = resolve("tqex_tcr_device_free_v1");
        if (sa && sf) {
            std::memcpy(&res.alloc_fn, &sa, sizeof(res.alloc_fn));
            std::memcpy(&res.free_fn, &sf, sizeof(res.free_fn));
        }
#endif
        return res;
    }();
    return ops;
}

static bool TryAllocLdViaOptionalTcrPool(void **out_ptr, size_t bytes) {
    if (!out_ptr || bytes == 0u) return false;
    *out_ptr = nullptr;
    const auto &ops = GetLdOptionalTcrPoolOps();
    if (!ops.alloc_fn || !ops.free_fn) return false;
    void *p = nullptr;
    if (ops.alloc_fn(static_cast<uint64_t>(bytes), &p, 0) == 0 && p != nullptr) {
        *out_ptr = p;
        return true;
    }
    return false;
}

static void FreeLdViaOptionalTcrPool(void *ptr) {
    if (!ptr) return;
    const auto &ops = GetLdOptionalTcrPoolOps();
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
        if (ParseLdEnvU64OrZero("TQEX_TCR_POOL_DISABLE") != 0ULL ||
            ParseLdEnvU64OrZero("TQEX_TEST_FORCE_GPU_OOM_BYTES") != 0ULL) {
            return 0u;
        }
        const uint64_t total_b = CachedLdTotalVramBytes();
        size_t cap = (total_b >= (40ULL << 30)) ? kLdPoolLargeGpuMaxCacheBytes
                                                : kLdPoolSmallGpuMaxCacheBytes;
        const uint64_t store_budget = ParseLdEnvU64OrZero("TQEX_GPU_STORE_BUDGET_BYTES");
        if (store_budget > 0ULL) {
            cap = std::min<size_t>(cap, static_cast<size_t>(store_budget / 2ULL));
        }
        const uint64_t limit_mb = ParseLdEnvU64OrZero("TQEX_GPU_VRAM_LIMIT_MB");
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
                 bool *out_poolable, bool *out_from_tcr) {
        *out_ptr = nullptr;
        *out_cap = 0u;
        *out_poolable = false;
        *out_from_tcr = false;
        if (need == 0u) return true;

        // Share unified TcrPool slabs in normal production runs so LocalDict scratch does not
        // hold a separate duplicate idle slab cache on top of TcrPool.
        if (ParseLdEnvU64OrZero("TQEX_TCR_POOL_DISABLE") == 0ULL &&
            ParseLdEnvU64OrZero("TQEX_TEST_FORCE_GPU_OOM_BYTES") == 0ULL &&
            ParseLdEnvU64OrZero("TQEX_GPU_VRAM_LIMIT_MB") == 0ULL) {
            void *tp = nullptr;
            if (TryAllocLdViaOptionalTcrPool(&tp, need)) {
                *out_ptr = tp;
                *out_cap = need;
                *out_poolable = false;
                *out_from_tcr = true;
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
                std::min<uint64_t>(1280ULL << 20, tqex_hw::GetGpuDeviceProfile(0).ScratchReserveBytes());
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
    bool from_tcr = false;

    LocalDictDevBuf() = default;
    LocalDictDevBuf(const LocalDictDevBuf &) = delete;
    LocalDictDevBuf &operator=(const LocalDictDevBuf &) = delete;
    ~LocalDictDevBuf() { Reset(); }

    void Reset() {
        if (ptr) {
            if (from_tcr) {
                FreeLdViaOptionalTcrPool(ptr);
            } else {
                LocalDictScratchPool::Instance().Release(ptr, bytes, poolable);
            }
            ptr = nullptr;
            bytes = 0u;
            poolable = false;
            from_tcr = false;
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
        bool use_tcr = false;
        if (!LocalDictScratchPool::Instance().Acquire(need, protect, &p, &cap, &can_pool,
                                                      &use_tcr)) {
            return false;
        }
        ptr = p;
        bytes = cap;
        poolable = can_pool;
        from_tcr = use_tcr;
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
};

__device__ __forceinline__ tqex_tl::VarcharNativeRowSpan LocalDictReadSlotSpanDev(
    const VarcharNativeSegDesc &seg, uint32_t code,
    const uint32_t *d_idx, const uint8_t *d_bytes) {
    if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
        const uint32_t *idx_buf = d_idx ? (d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = d_bytes ? (d_bytes + seg.bytes_off) : nullptr;
        return tqex_tl::VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
    }
    tqex_tl::VarcharNativeRowSpan out{};
    if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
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
    if (seg.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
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
    // TQEX_VNATIVE_SEG_FALLBACK_FLAT: forward offsets idx_buf[row]..idx_buf[row + 1]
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

        if (seg.valid_kind == TQEX_VALID_ALL_NULL) {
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
            (seg.valid_kind == TQEX_VALID_BITMASK && d_valid_bits)
                ? (d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;

        if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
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
                if (!tqex_tl::ValidityBitIsValid(seg.valid_kind, vwords, r)) {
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

        if (seg.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK ||
            seg.encoding == TQEX_VNATIVE_SEG_FALLBACK_FLAT) {
            uint64_t loc_null = 0ULL;
            for (uint32_t r = tile.row_start + tx; r < r_end; r += 256u) {
                if (d_filter_bitmask != nullptr) {
                    const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
                    if (((d_filter_bitmask[abs_row >> 6u] >> (abs_row & 63u)) & 1ULL) == 0ULL) {
                        continue;
                    }
                }
                if (!tqex_tl::ValidityBitIsValid(seg.valid_kind, vwords, r)) {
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

        // TQEX_VNATIVE_SEG_LOCAL_DICT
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
            if (!tqex_tl::ValidityBitIsValid(seg.valid_kind, vwords, r)) {
                ++loc_null;
                continue;
            }
            uint32_t code = 0u;
            if (packed != nullptr && seg.bit_width > 0u) {
                if (seg.bit_width == 32u) {
                    code = tqex_tl::ReadU32Unaligned(packed + static_cast<uint64_t>(r) * 4ULL);
                } else {
                    code = tqex_tl::UnpackBitpackedU32(packed, r, seg.bit_width);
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
        if (seg.valid_kind == TQEX_VALID_ALL_NULL) {
            loc += static_cast<uint64_t>(seg.row_count);
        } else if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT && seg.num_entries > 0u) {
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
    const uint32_t *__restrict__ d_local_weights,
    const uint32_t *__restrict__ d_slot_weights,
    const uint32_t *__restrict__ d_slot_pos,
    uint32_t *__restrict__ d_surv_seg,
    uint32_t *__restrict__ d_surv_code,
    int64_t *__restrict__ d_surv_weight,
    uint32_t *__restrict__ d_surv_len,
    uint64_t *__restrict__ d_surv_len64) {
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
            if (w == 0u) continue;
            const uint32_t out_i = d_slot_pos[slot];
            const tqex_tl::VarcharNativeRowSpan sp =
                LocalDictReadSlotSpanDev(seg, code, d_idx, d_bytes);
            const uint32_t len = (sp.is_null || sp.ptr == nullptr) ? 0u : sp.len;
            d_surv_seg[out_i] = tile.seg_idx;
            d_surv_code[out_i] = code;
            d_surv_weight[out_i] = static_cast<int64_t>(w);
            d_surv_len[out_i] = len;
            d_surv_len64[out_i] = static_cast<uint64_t>(len);
        }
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
    const uint32_t *__restrict__ d_surv_seg,
    const uint32_t *__restrict__ d_surv_code,
    const uint32_t *__restrict__ d_surv_len,
    const uint64_t *__restrict__ d_surv_off64,
    uint64_t out_rows,
    uint64_t out_nonnull,
    uint64_t out_bytes,
    uint8_t *__restrict__ d_out_bytes,
    uint32_t *__restrict__ d_out_offsets) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < out_rows; i += stride) {
        const uint64_t off64 = d_surv_off64[i];
        d_out_offsets[i] = static_cast<uint32_t>(off64);
        if (i < out_nonnull) {
            const uint32_t len = d_surv_len[i];
            if (len > 0u && d_out_bytes != nullptr) {
                const VarcharNativeSegDesc &seg = d_segs[d_surv_seg[i]];
                const tqex_tl::VarcharNativeRowSpan sp =
                    LocalDictReadSlotSpanDev(seg, d_surv_code[i], d_idx, d_bytes);
                if (!sp.is_null && sp.ptr != nullptr && sp.len == len) {
                    uint8_t *dst = d_out_bytes + off64;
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
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_out_offsets[out_rows] = static_cast<uint32_t>(out_bytes);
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
    TqexLocalDictWeightsPlan *out_plan, void **out_handle, int32_t device_id) {
    if (!out_plan || !out_handle) return -1;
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

    auto entry = Store().Find(ColKey{table_hash, ref_table_rows, col_idx, 0u});
    if (!entry || entry->layout != COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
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
        if (seg.valid_kind == TQEX_VALID_ALL_NULL) {
            seg_slots = 0ULL;
        } else if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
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
        } else if (seg.encoding == TQEX_VNATIVE_SEG_FSST && seg.has_symtable == 0u) {
            // Constant empty-string segment (with optional validity bitmask).
            seg_slots = 1ULL;
            use_precomp = false;
        } else if (seg.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK ||
                   seg.encoding == TQEX_VNATIVE_SEG_FALLBACK_FLAT) {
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
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u, 0);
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
        if (tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp_bytes, d_slot_flags.As<uint32_t>(),
                                        d_slot_pos.As<uint32_t>(), static_cast<size_t>(total_slots),
                                        stream) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
        if (scan_temp_bytes > 0u && !d_scan_tmp.Alloc<uint8_t>(scan_temp_bytes, protect)) {
            return -1;
        }
        if (tqex_tcr_prim::ExclusiveSum(d_scan_tmp.ptr, scan_temp_bytes,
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
                static_cast<uint32_t>(entry_tiles.size()), col.d_idx, col.d_bytes,
                col.d_local_weights, nullptr, d_slot_pos.As<uint32_t>(),
                h->d_surv_seg.As<uint32_t>(), h->d_surv_code.As<uint32_t>(),
                h->d_surv_weight.As<int64_t>(), h->d_surv_len.As<uint32_t>(),
                d_surv_len64.As<uint64_t>());
        } else {
            LocalDictCompactSurvivingMetaKernel<false><<<egrid, 256, 0, stream>>>(
                col.d_segs, d_entry_tiles.As<LocalDictEntryTile>(),
                static_cast<uint32_t>(entry_tiles.size()), col.d_idx, col.d_bytes, nullptr,
                d_slot_weights.As<uint32_t>(), d_slot_pos.As<uint32_t>(),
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
    if (tqex_tcr_prim::ExclusiveSum(nullptr, off_temp_bytes, d_surv_len64.As<uint64_t>(),
                                    h->d_surv_off64.As<uint64_t>(), static_cast<size_t>(out_rows),
                                    stream) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    if (off_temp_bytes > 0u && !d_scan_tmp.Alloc<uint8_t>(off_temp_bytes, protect)) {
        return -1;
    }
    if (tqex_tcr_prim::ExclusiveSum(d_scan_tmp.ptr, off_temp_bytes, d_surv_len64.As<uint64_t>(),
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
    const uint64_t max_flat_bytes = (total_vram >= (40ULL << 30))
                                        ? kLdLargeGpuMaxFlatVarcharBytes
                                        : kLdSmallGpuMaxFlatVarcharBytes;
    const uint64_t out_bytes = h_scalars->last_off64 + h_scalars->last_len64;
    if (out_bytes < h_scalars->last_off64 || out_bytes > max_flat_bytes) {
        return 1;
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
    if (!handle || !d_varchar_offsets || !d_varchar_lengths || !d_weights || device_id != 0) {
        return -1;
    }
    int cur_dev = -1;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev != 0) {
        if (hipSetDevice(0) != hipSuccess) {
            (void)hipGetLastError();
            return -1;
        }
    }

    const auto *h = static_cast<const LocalDictWeightsHandle *>(handle);
    if (h->out_rows == 0ULL) return 0;
    if (!h->entry_pin || !h->entry_pin->vnative) return -1;
    if (h->out_bytes > 0ULL && d_varchar_bytes == nullptr) return -1;

    const GpuVarcharNativeCompCol &col = *h->entry_pin->vnative;
    LocalDictDefaultStreamFence default_fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u, 0);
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
        col.d_segs, col.d_idx, col.d_bytes, h->d_surv_seg.As<uint32_t>(),
        h->d_surv_code.As<uint32_t>(), h->d_surv_len.As<uint32_t>(),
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

} // namespace

namespace tqex_gpu_store_internal {
static void DrainLocalDictScratchPool() {
    LocalDictScratchPool::Instance().DrainAll();
}
} // namespace tqex_gpu_store_internal

#if defined(TQEX_HAS_ARENA_POOL)
extern "C" int tqex_gpu_arena_pool_stats_v1(tqex_gpu_store::TqexArenaPoolStats *out);
#endif

namespace tqex_gpu_store_internal {
int StoreUploadTzdbFixedCol(ColKey key, const ::TzdbFixedDecodeChunkDesc *chunks,
                            uint32_t num_chunks, const uint8_t *src_buf, size_t src_total_bytes,
                            uint64_t total_rows, int32_t has_null, int32_t col_type);
int StoreUploadTzdbVarcharCol(ColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks,
                              uint32_t num_chunks, const uint8_t *src_buf, size_t src_total_bytes,
                              uint64_t total_rows, int32_t has_null);
int StoreUploadTzdbFixedSparseRg(ColKey key, uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                                 const ::TzdbFixedDecodeChunkDesc *chunk, const uint8_t *src_buf,
                                 size_t src_total_bytes, int32_t has_null, int32_t col_type);
int StoreUploadTzdbVarcharSparseRg(ColKey key, uint32_t rg_idx, uint64_t rg_start,
                                   uint32_t rg_count, const ::TzdbVarcharDecodeChunkDesc *chunk,
                                   const uint8_t *src_buf, size_t src_total_bytes,
                                   int32_t has_null);
int StoreUploadTzdbFixedStream(
    ColKey key, const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null, int32_t col_type,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbFixedDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx);
int StoreUploadTzdbVarcharStream(
    ColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbVarcharDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx);
} // namespace tqex_gpu_store_internal

namespace {

static size_t EstimateFixedCompUploadBytes(const tqex_gpu_store::TqexFixedCompSegInput *segs,
                                           uint32_t num_segs) {
    if (!segs || num_segs == 0u) return 0u;
    uint64_t total = static_cast<uint64_t>(num_segs) * sizeof(tqex_gpu_store_internal::FixedCompSegDesc);
    for (uint32_t i = 0u; i < num_segs; ++i) {
        total += static_cast<uint64_t>(segs[i].payload_bytes) +
                 static_cast<uint64_t>(segs[i].valid_bytes);
    }
    return static_cast<size_t>(std::min<uint64_t>(total, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
}

static size_t EstimateVarcharNativeUploadBytes(const tqex_gpu_store::TqexVarcharNativeSegInput *segs,
                                               uint32_t num_segs) {
    if (!segs || num_segs == 0u) return 0u;
    uint64_t total = static_cast<uint64_t>(num_segs) * sizeof(tqex_gpu_store_internal::VarcharNativeSegDesc);
    for (uint32_t i = 0u; i < num_segs; ++i) {
        total += static_cast<uint64_t>(segs[i].packed_bytes) +
                 static_cast<uint64_t>(segs[i].bytes_len) +
                 static_cast<uint64_t>(segs[i].idx_count) * sizeof(uint32_t) +
                 static_cast<uint64_t>(segs[i].num_entries) * sizeof(uint32_t) +
                 static_cast<uint64_t>(segs[i].valid_bytes);
    }
    return static_cast<size_t>(std::min<uint64_t>(total, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
}

static size_t EstimateTzdbFixedUploadBytes(const ::TzdbFixedDecodeChunkDesc *chunks,
                                           uint32_t num_chunks, int32_t col_type) {
    if (!chunks || num_chunks == 0u) return 0u;
    const bool is_floating = (col_type == TZDB_TYPE_FLOAT || col_type == TZDB_TYPE_DOUBLE);
    const bool is_u64 = (col_type == TZDB_TYPE_UINT64);
    const bool int_i64_safe = (!is_floating && !is_u64);

    bool any_bitmask = false;
    bool all_pre_minmax = int_i64_safe;
    int64_t pre_min = std::numeric_limits<int64_t>::max();
    int64_t pre_max = std::numeric_limits<int64_t>::min();
    uint64_t src_w = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (src_w == 0ULL && c.elem_bytes > 0u) src_w = static_cast<uint64_t>(c.elem_bytes);
        if (c.validity_mode == TZDB_VAL_BITMASK) any_bitmask = true;
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            if (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val) {
                if (c.min_val < pre_min) pre_min = c.min_val;
                if (c.max_val > pre_max) pre_max = c.max_val;
            } else {
                all_pre_minmax = false;
            }
        }
    }
    if (src_w == 0ULL) src_w = 8ULL;

    uint64_t eff_w = src_w;
    if (int_i64_safe && !any_bitmask && all_pre_minmax && pre_min <= pre_max) {
        if (pre_min >= -128LL && pre_max <= 127LL) eff_w = std::min<uint64_t>(src_w, 1ULL);
        else if (pre_min >= -32768LL && pre_max <= 32767LL) eff_w = std::min<uint64_t>(src_w, 2ULL);
        else if (pre_min >= INT32_MIN && pre_max <= INT32_MAX) eff_w = std::min<uint64_t>(src_w, 4ULL);
    }

    uint64_t total =
        static_cast<uint64_t>(num_chunks) * sizeof(tqex_gpu_store_internal::FixedCompSegDesc);
    uint64_t dec_wide_bytes = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u || c.validity_mode == TZDB_VAL_ALL_NULL) continue;
        const bool seg_mm_ok = (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val);
        if (c.validity_mode == TZDB_VAL_ALL_VALID &&
            (c.inner_codec == TZDB_INNER_CONSTANT || (seg_mm_ok && c.min_val == c.max_val))) {
            continue;
        }
        const uint64_t flat_b = static_cast<uint64_t>(c.row_count) * eff_w;
        uint64_t best_b = flat_b;
        bool kept_rle = false;
        if (c.inner_codec == TZDB_INNER_RLE && c.validity_mode == TZDB_VAL_ALL_VALID && seg_mm_ok &&
            c.uncompressed_bytes >= sizeof(TzdbInnerRleHeader)) {
            const uint64_t body_b =
                static_cast<uint64_t>(c.uncompressed_bytes) - sizeof(TzdbInnerRleHeader);
            const uint64_t max_runs =
                (body_b / (src_w + 4ULL)) + (static_cast<uint64_t>(c.row_count) / 65535ULL) + 4ULL;
            const uint64_t rle_b =
                tzdb_align_up_u64(8ULL + max_runs * (eff_w + 2ULL) + 4ULL, 256u) +
                (max_runs + 1ULL) * 4ULL;
            if (rle_b * 100ULL < flat_b * 70ULL) {
                best_b = rle_b;
                kept_rle = true;
            }
        }
        if (!any_bitmask && c.validity_mode == TZDB_VAL_ALL_VALID && seg_mm_ok &&
            c.min_val < c.max_val) {
            const uint64_t span =
                static_cast<uint64_t>(c.max_val) - static_cast<uint64_t>(c.min_val);
            uint32_t bw = 0u;
            for (uint64_t tmp = span; tmp > 0ULL; tmp >>= 1u) ++bw;
            const uint32_t max_bp_bw = std::min<uint32_t>(56u, static_cast<uint32_t>(eff_w) * 8u - 1u);
            if (bw >= 1u && bw <= max_bp_bw) {
                const uint64_t ng = (static_cast<uint64_t>(c.row_count) + 2047ULL) / 2048ULL;
                const uint64_t bp_b =
                    tzdb_align_up_u64((static_cast<uint64_t>(c.row_count) * bw + 7ULL) / 8ULL +
                                          ng * (2ULL * eff_w + 8ULL) + 64ULL,
                                      256u);
                if (bp_b * 100ULL < flat_b * 75ULL && bp_b < best_b) {
                    best_b = bp_b;
                    kept_rle = false;
                }
            }
        }
        total += best_b;
        if (!kept_rle) {
            dec_wide_bytes += static_cast<uint64_t>(c.row_count) * src_w;
        }
        if (c.validity_mode == TZDB_VAL_BITMASK) {
            total += ((static_cast<uint64_t>(c.row_count) + 63ULL) >> 6u) * 8ULL;
        }
    }
    // Account for bounded temporary wave wide-decode staging buffer (<= 48 MiB).
    if (dec_wide_bytes > 0ULL && eff_w < src_w) {
        total += std::min<uint64_t>(dec_wide_bytes, 48ULL << 20);
    }
    return static_cast<size_t>(
        std::min<uint64_t>(total, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
}

static size_t EstimateTzdbVarcharUploadBytes(const ::TzdbVarcharDecodeChunkDesc *chunks,
                                             uint32_t num_chunks, uint64_t total_rows) {
    if (!chunks || num_chunks == 0u) return 0u;
    uint64_t total =
        static_cast<uint64_t>(num_chunks) * sizeof(tqex_gpu_store_internal::VarcharNativeSegDesc);
    uint64_t packed_bytes = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            total += 8ULL;
            continue;
        }
        const uint64_t ent = (c.dict_entries > 0u)
                                 ? static_cast<uint64_t>(c.dict_entries)
                                 : (static_cast<uint64_t>(c.row_count) + 1ULL);
        const uint64_t bytes = (c.total_dict_bytes > 0u)
                                   ? static_cast<uint64_t>(c.total_dict_bytes)
                                   : static_cast<uint64_t>(c.uncompressed_bytes);
        uint32_t bw = 0u;
        if (ent > 1u) {
            uint64_t v = ent - 1ULL;
            while (v > 0ULL && bw < 32u) {
                ++bw;
                v >>= 1u;
            }
        }
        if (bw > 0u && c.row_count > 0u) {
            const uint64_t words =
                (static_cast<uint64_t>(c.row_count) * static_cast<uint64_t>(bw) + 31ULL) / 32ULL;
            packed_bytes += tzdb_align_up_u64(words * 4ULL, 16u);
        }
        total += ent * 8ULL + bytes;
    }
    // Account for bitpacked d_packed plus bounded temporary wave decode buffer (<= 64 MiB).
    total += packed_bytes +
             std::min<uint64_t>(total_rows * sizeof(uint32_t), 64ULL << 20);
    return static_cast<size_t>(std::min<uint64_t>(total, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
}

static int StoreUploadFixedCompGuarded(tqex_gpu_store::ColKey key,
                                       const tqex_gpu_store::TqexFixedCompSegInput *segs,
                                       uint32_t num_segs, uint64_t total_rows,
                                       int32_t src_width_bytes, int32_t is_signed,
                                       int32_t has_null) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateFixedCompUploadBytes(segs, num_segs));
    const int rc = tqex_gpu_store_internal::StoreUploadFixedComp(
        key, segs, num_segs, total_rows, src_width_bytes, is_signed, has_null);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadVarcharNativeCompGuarded(
    tqex_gpu_store::ColKey key, const tqex_gpu_store::TqexVarcharNativeSegInput *segs,
    uint32_t num_segs, uint64_t total_rows, int32_t has_null) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateVarcharNativeUploadBytes(segs, num_segs));
    const int rc = tqex_gpu_store_internal::StoreUploadVarcharNativeComp(
        key, segs, num_segs, total_rows, has_null);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadSparseRgFixedGuarded(uint64_t table_hash, uint64_t row_count,
                                           uint32_t col_idx, uint32_t rg_idx, uint64_t rg_start,
                                           uint32_t rg_count,
                                           const tqex_gpu_store::TqexFixedCompSegInput *segs,
                                           uint32_t num_segs, int32_t src_width_bytes,
                                           int32_t is_signed, int32_t has_null) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateFixedCompUploadBytes(segs, num_segs));
    const int rc = tqex_gpu_store_internal::StoreUploadSparseRgFixed(
        table_hash, row_count, col_idx, rg_idx, rg_start, rg_count, segs, num_segs,
        src_width_bytes, is_signed, has_null);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadSparseRgVarcharGuarded(
    uint64_t table_hash, uint64_t row_count, uint32_t col_idx, uint32_t rg_idx, uint64_t rg_start,
    uint32_t rg_count, const tqex_gpu_store::TqexVarcharNativeSegInput *segs, uint32_t num_segs,
    int32_t has_null) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateVarcharNativeUploadBytes(segs, num_segs));
    const int rc = tqex_gpu_store_internal::StoreUploadSparseRgVarchar(
        table_hash, row_count, col_idx, rg_idx, rg_start, rg_count, segs, num_segs, has_null);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbFixedColGuarded(tqex_gpu_store::ColKey key,
                                          const ::TzdbFixedDecodeChunkDesc *chunks,
                                          uint32_t num_chunks, const uint8_t *src_buf,
                                          size_t src_total_bytes, uint64_t total_rows,
                                          int32_t has_null, int32_t col_type) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbFixedUploadBytes(chunks, num_chunks, col_type));
    const int rc = tqex_gpu_store_internal::StoreUploadTzdbFixedCol(
        key, chunks, num_chunks, src_buf, src_total_bytes, total_rows, has_null, col_type);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbVarcharColGuarded(tqex_gpu_store::ColKey key,
                                            const ::TzdbVarcharDecodeChunkDesc *chunks,
                                            uint32_t num_chunks, const uint8_t *src_buf,
                                            size_t src_total_bytes, uint64_t total_rows,
                                            int32_t has_null) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbVarcharUploadBytes(chunks, num_chunks, total_rows));
    const int rc = tqex_gpu_store_internal::StoreUploadTzdbVarcharCol(
        key, chunks, num_chunks, src_buf, src_total_bytes, total_rows, has_null);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbFixedSparseRgGuarded(tqex_gpu_store::ColKey key, uint32_t rg_idx,
                                               uint64_t rg_start, uint32_t rg_count,
                                               const ::TzdbFixedDecodeChunkDesc *chunk,
                                               const uint8_t *src_buf, size_t src_total_bytes,
                                               int32_t has_null, int32_t col_type) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbFixedUploadBytes(chunk, chunk ? 1u : 0u, col_type));
    const int rc = tqex_gpu_store_internal::StoreUploadTzdbFixedSparseRg(
        key, rg_idx, rg_start, rg_count, chunk, src_buf, src_total_bytes, has_null, col_type);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbVarcharSparseRgGuarded(tqex_gpu_store::ColKey key, uint32_t rg_idx,
                                                 uint64_t rg_start, uint32_t rg_count,
                                                 const ::TzdbVarcharDecodeChunkDesc *chunk,
                                                 const uint8_t *src_buf, size_t src_total_bytes,
                                                 int32_t has_null) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbVarcharUploadBytes(chunk, chunk ? 1u : 0u, rg_count));
    const int rc = tqex_gpu_store_internal::StoreUploadTzdbVarcharSparseRg(
        key, rg_idx, rg_start, rg_count, chunk, src_buf, src_total_bytes, has_null);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbFixedStreamGuarded(
    tqex_gpu_store::ColKey key, const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null, int32_t col_type,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbFixedDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbFixedUploadBytes(chunks, num_chunks, col_type));
    const int rc = tqex_gpu_store_internal::StoreUploadTzdbFixedStream(
        key, chunks, num_chunks, total_rows, has_null, col_type, wave_read_fn, wave_ctx);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbVarcharStreamGuarded(
    tqex_gpu_store::ColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbVarcharDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx) {
    tqex_gpu_store_internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbVarcharUploadBytes(chunks, num_chunks, total_rows));
    const int rc = tqex_gpu_store_internal::StoreUploadTzdbVarcharStream(
        key, chunks, num_chunks, total_rows, has_null, wave_read_fn, wave_ctx);
    tqex_gpu_store_internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

} // namespace

extern "C" int tqex_gpu_store_warmup_runtime_v1() { return WarmupRuntimeImpl(); }

extern "C" int32_t tqex_gpu_store_local_dict_weights_prepare_v1(
    uint64_t table_hash, uint64_t ref_table_rows, uint32_t col_idx,
    const uint64_t *d_filter_bitmask_or_null, uint64_t row_count, uint64_t max_entries_cap,
    tqex_gpu_store::TqexLocalDictWeightsPlan *out_plan, void **out_handle, int32_t device_id) {
    return LocalDictWeightsPrepareImpl(table_hash, ref_table_rows, col_idx,
                                       d_filter_bitmask_or_null, row_count, max_entries_cap,
                                       out_plan, out_handle, device_id);
}

extern "C" int32_t tqex_gpu_store_local_dict_weights_materialize_v1(
    void *handle, void *d_varchar_bytes, uint32_t *d_varchar_offsets, uint32_t *d_varchar_lengths,
    uint64_t *d_varchar_valid, int64_t *d_weights, int32_t device_id) {
    return LocalDictWeightsMaterializeImpl(handle, d_varchar_bytes, d_varchar_offsets,
                                           d_varchar_lengths, d_varchar_valid, d_weights,
                                           device_id);
}

extern "C" void tqex_gpu_store_local_dict_weights_destroy_v1(void *handle) {
    LocalDictWeightsDestroyImpl(handle);
}

extern "C" const tqex_gpu_store::GpuColumnStoreAPI *tqex_gpu_column_store_v1() {
    (void)tqex_gpu_store_internal::Store();
    static const tqex_gpu_store::GpuColumnStoreAPI api{
        // Store management
        StoreHasCol,
        StoreUploadFixed,
        StoreUploadVarcharFlat,
        StoreUploadVarcharComp,
        StoreClearAll,
        StoreResidentBytes,
        // Streaming GPU Global Dictionary Builder (COL_VARCHAR_DICT)
        DictBuilderCreate,
        DictBuilderPushDictSeg,
        DictBuilderPushFsstSeg,
        DictBuilderPushFlatRows,
        DictBuilderMarkNulls,
        DictBuilderFinish,
        DictBuilderDestroy,
        // Core Resident GPU TCR Operators
        ResFixedReduce,
        ResDistinctI64,
        ResStringDistinct,
        ResStringContainsCount,
        ResFixedCountTopN,
        ResFixedLenAvgTopN,
        ResStringKeyAgg,
        ResStringCountTopN,
        // Grouped Distinct & Pair Heavy-Hitter Resident GPU TCR Operators
        tqex_gpu_store_internal::ResFixedGroupedDistinctI64,
        tqex_gpu_store_internal::ResPairHeavyAgg,
        // Composite String & Substring Grouped Resident GPU TCR Operators
        tqex_gpu_store_internal::ResCompositeStrCountTopN,
        tqex_gpu_store_internal::ResStrDistinctGroupAgg,
        tqex_gpu_store_internal::ResContainsGroupedAgg,
        // Selective Point Lookup, Filtered Top-N & Selective Grouped Resident GPU TCR Operators
        tqex_gpu_store_internal::ResPointSelectI64,
        tqex_gpu_store_internal::ResFilteredTopN,
        tqex_gpu_store_internal::ResSelectiveGroupedTopN,
        // General Resident GPU Grouped Fixed Multi-Agg Operator
        tqex_gpu_store_internal::ResGroupedFixedMultiAgg,
        // Compressed Native Storage Uploads, Sparse RowGroup Operators, Length-Avg v2 & Diagnostics
        StoreUploadFixedCompGuarded,
        StoreUploadVarcharNativeCompGuarded,
        tqex_gpu_store_internal::StoreHasSparseRg,
        StoreUploadSparseRgFixedGuarded,
        StoreUploadSparseRgVarcharGuarded,
        tqex_gpu_store_internal::ResSparseSelectiveGrouped,
        tqex_gpu_store_internal::ResSparseContainsGrouped,
        tqex_gpu_store_internal::ResSparseFilteredTopN,
        ResFixedLenAvgTopNV2,
        StoreGetStorageStats,
        // Batched outer block codec decompression & multi-stream ScratchArenaPool telemetry
#if defined(TQEX_FAST_HIP_ONLY) && defined(TQEX_HAS_GPU_CODEC)
        tqex_gpu_decompress_batch_v1,
#else
        nullptr,
#endif
#if defined(TQEX_HAS_ARENA_POOL)
        tqex_gpu_arena_pool_stats_v1,
#else
        nullptr,
#endif
        StoreInvalidateTable,
        StoreEvictToFree,
        StoreSetTablePinned,
        StorePinnedBytes,
        // Parameterized delimited capture string key agg & generalized string_case selective grouped v2
        ResStringKeyAggV2,
        tqex_gpu_store_internal::ResSelectiveGroupedTopNV2,
        tqex_gpu_store_internal::ResSparseSelectiveGroupedV2,
        // Server startup / zero-data GPU runtime, kernel module, PinnedRingPool & ScratchArena pre-warm
        WarmupRuntimeImpl,
        // Direct .tzdb GPU-compressed columnar uploaders
        StoreUploadTzdbFixedColGuarded,
        StoreUploadTzdbVarcharColGuarded,
        StoreUploadTzdbFixedSparseRgGuarded,
        StoreUploadTzdbVarcharSparseRgGuarded,
        StoreUploadTzdbFixedStreamGuarded,
        StoreUploadTzdbVarcharStreamGuarded,
    };
    return &api;
}
