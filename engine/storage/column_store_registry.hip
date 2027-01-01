// SPDX-License-Identifier: Apache-2.0
// Idle cache reclamation changes are licensed under LicenseRef-MITNAR-1.0.
// GPU Resident Column Store Registry, Coordinated VRAM Budget/Eviction, Upload Entry Points,
// Runtime Warmup, and TenzzaColumnStoreAPI vtable export.
// Pure native GPU dependency; compiles identically for NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#include "storage/column_store_internal.hpp"
#include "runtime/device_context.hpp"
#include "runtime/workspace_policy.hpp"
#include "runtime/fast_pool.hpp"
#include "tenzza_storage_api.h"

#include <condition_variable>
#include <thread>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace tenzza::runtime::gpu_zstd {
void WarmupGpuZstdModule(hipStream_t stream);
} // namespace tenzza::runtime::gpu_zstd

namespace tenzza::runtime::fast_pool {
void DrainIdleDeviceStaging();
bool HasIdleDeviceStaging();
} // namespace tenzza::runtime::fast_pool

namespace tenzza::storage::internal {
void WarmupTzdbCodecModule(hipStream_t stream);
void DrainIdleTzdbCodecWorkspaces();
void WarmupFixedCompModule(hipStream_t stream);
void WarmupVarcharNativeModule(hipStream_t stream);
void WarmupGroupedMultiAggModule(hipStream_t stream);
void WarmupColumnStoreDictBuilderModule(hipStream_t stream);
void WarmupColumnStoreLocalDictWeightsModule(hipStream_t stream);
} // namespace tenzza::storage::internal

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

__global__ void TenzzaWarmupNoopKernel() {}

} // namespace

// ============================================================================
// 1. Shared Internal Singletons & Primitives (declared in _internal.hpp)
// ============================================================================
namespace tenzza::storage::internal {


static void TryTrimOptionalDevicePool(int device_id, size_t keep_bytes = 0u) {
    (void)device_id;
#if !defined(_WIN32)
    typedef void (*DevicePoolTrimFn)(size_t);
    static DevicePoolTrimFn s_trim_fn = []() -> DevicePoolTrimFn {
        void *sym = dlsym(RTLD_DEFAULT, "tenzza_pool_trim");
        if (!sym) {
            Dl_info info{};
            if (dladdr(reinterpret_cast<const void *>(&TryTrimOptionalDevicePool), &info) != 0 &&
                info.dli_fname != nullptr) {
                if (void *self_handle = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                    sym = dlsym(self_handle, "tenzza_pool_trim");
                    dlclose(self_handle);
                }
            }
        }
        DevicePoolTrimFn fn = nullptr;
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

void DrainIdleScratchPools() {
    DrainLocalDictScratchPool();
    DrainIdleTzdbCodecWorkspaces();
    tenzza::runtime::fast_pool::DrainIdleDeviceStaging();
    (void)tenzza::runtime::arena_pool::ArenaPool().TrimIdleHeavySlots(0, /*aggressive=*/false);
}

void DrainAllIdleScratchPools(int device_id) {
    DrainIdleScratchPools();
    TryTrimOptionalDevicePool(device_id);
}

void TrimIdlePoolsIfStoreWouldEvict(size_t incoming_bytes) {
    bool would_evict = false;
    {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(Store().mu);
        const size_t limit = Store().Budget();
        would_evict = (incoming_bytes > limit || Store().used_bytes > limit - incoming_bytes);
    }
    if (would_evict) {
        DrainAllIdleScratchPools(0);
    }
}

void EvictStoreForBudgetOutsideLock(size_t incoming_bytes) {
    TrimIdlePoolsIfStoreWouldEvict(incoming_bytes);
    const size_t limit = Store().BaseAdmissionLimit(incoming_bytes);
    std::vector<std::shared_ptr<void>> garbage;
    {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(Store().mu);
        Store().EvictForLocked(incoming_bytes, garbage, limit);
    }
    garbage.clear();
}

uint64_t CachedDevice0TotalVramBytes() {
    return tenzza::runtime::hw::GetGpuDeviceProfile(0).total_vram_bytes;
}

static size_t ComputeCoordinatedStoreBudget() {
    if (const char *env = std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES")) {
        const uint64_t v = std::strtoull(env, nullptr, 10);
        if (v >= (16ULL << 20)) {
            return static_cast<size_t>(v);
        }
    }
    if (const char *env_mb = std::getenv("TENZZA_VRAM_BUDGET_MB")) {
        const uint64_t mb = std::strtoull(env_mb, nullptr, 10);
        if (mb > 0ULL) {
            const uint64_t total_b_lim = mb << 20u;
            const uint64_t share = (total_b_lim * 76ULL) / 100ULL;
            return static_cast<size_t>(
                std::min<uint64_t>(total_b_lim, std::max<uint64_t>(16ULL << 20, share)));
        }
    }
    size_t free_b = 0u, total_b = 0u;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
        (void)hipGetLastError();
        return 0u;
    }
    const auto &profile = tenzza::runtime::hw::GetGpuDeviceProfile(0);
    const uint64_t total_u64 = static_cast<uint64_t>(total_b);
    const uint64_t total_gib = total_u64 >> 30;
    // Scale smoothly from 72% on compact GPUs up to 80% on large-VRAM GPUs with no hard cliff.
    const uint64_t ratio_pct =
        72ULL + std::clamp<uint64_t>(
                    (total_gib > 16ULL) ? ((total_gib - 16ULL) * 8ULL) / 48ULL : 0ULL,
                    0ULL, 8ULL);
    const size_t total_cap = static_cast<size_t>((total_u64 * ratio_pct) / 100ULL);
    const size_t free_reserve = static_cast<size_t>(std::max<uint64_t>(
        profile.ScratchReserveBytes(), std::min<uint64_t>(4ULL << 30, total_u64 / 16ULL)));
    const size_t free_cap = (free_b > free_reserve) ? (free_b - free_reserve) : (free_b / 2u);
    return std::max<size_t>(256ULL << 20, std::min<size_t>(total_cap, free_cap));
}

static void EnsureCoordinatedStoreBudget() {
    {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::shared_lock<std::shared_mutex> lk(Store().mu);
        if (Store().budget_bytes > 0u) return;
    }
    const size_t computed = ComputeCoordinatedStoreBudget();
    if (computed > 0u) {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(Store().mu);
        if (Store().budget_bytes == 0u) {
            Store().budget_bytes = computed;
        }
    }
}

// Computes effective free VRAM strictly OUTSIDE Store().mu as min(phys_free, arbitrator_headroom)
// so explicit TENZZA_VRAM_BUDGET_MB ceilings are enforced proactively alongside physical free VRAM.
static bool QueryEffectiveFreeVramBytes(uint64_t &eff_free_out, uint64_t &eff_total_out,
                                        uint64_t *store_at_sample = nullptr) {
    size_t free_b = 0u, total_b = 0u;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || total_b == 0u) {
        (void)hipGetLastError();
        return false;
    }
    uint64_t eff_free = static_cast<uint64_t>(free_b);
    uint64_t eff_total = static_cast<uint64_t>(total_b);
    TenzzaMemoryArbitratorStats mst{};
    if (tenzza_mem_arbitrator_stats(0, &mst) == TENZZA_PRIM_OK &&
        mst.effective_budget_bytes > 0ULL) {
        const uint64_t used_b = mst.store_live_bytes + mst.query_live_bytes +
                                mst.scratch_live_bytes + mst.query_pool_cached_bytes;
        const uint64_t arb_headroom =
            (mst.effective_budget_bytes > used_b) ? (mst.effective_budget_bytes - used_b) : 0ULL;
        eff_free = std::min<uint64_t>(eff_free, arb_headroom);
        eff_total = std::min<uint64_t>(eff_total, mst.effective_budget_bytes);
        if (store_at_sample) *store_at_sample = mst.store_live_bytes;
    } else if (store_at_sample) {
        return false;
    }
    eff_free_out = eff_free;
    eff_total_out = eff_total;
    return true;
}

// Sample after trimming idle pools. Use an absolute ceiling so two publishers
// sharing a snapshot cannot both add the same free bytes to the current store.
// Never query the arbitrator or driver under the store mutex.
size_t GpuStoreManager::BaseAdmissionLimit(size_t incoming_bytes) {
    if (std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES") || !std::getenv("TENZZA_VRAM_BUDGET_MB")) return 0u;
    uint64_t resident = 0;
    {
        tenzza::runtime::lock_order::ScopedLockLevel guard(tenzza::runtime::lock_order::kStoreMu);
        std::shared_lock<std::shared_mutex> lk(mu);
        if (arbitrator_budget_override || (incoming_bytes <= budget_bytes &&
                                          used_bytes <= budget_bytes - incoming_bytes)) return 0u;
        resident = used_bytes;
    }
    auto &arb = tenzza::runtime::GetDeviceContext(0).Arbitrator();
    const uint64_t total = arb.ExplicitBudgetBytes();
    const uint64_t reserve = arb.ColdUploadHeadroomBytes();
    if (total <= reserve) return 0u;
    uint64_t available = 0, physical_cap = 0, sampled_store = 0;
    if (!QueryEffectiveFreeVramBytes(available, physical_cap, &sampled_store) || available <= reserve)
        return 0u;
    // The resident bytes credited back must also be covered by the sample
    // that deducted them. Otherwise concurrent eviction and reload can
    // count the same bytes twice.
    resident = std::min({resident, sampled_store, UsedBytes()});
    const uint64_t cap = std::min(total, physical_cap) - reserve;
    if (resident >= cap) return static_cast<size_t>(cap);
    return static_cast<size_t>(resident + std::min(available - reserve, cap - resident));
}

// Proactive OS + Arbitrator free-VRAM headroom guard strictly OUTSIDE Store().mu.
// Called ONLY on cold column uploads and large scratch pool misses (NEVER on hot Find() hits).
void EnsureVramHeadroomOutsideLock(size_t incoming_bytes, uint64_t raw_reserve,
                                   const void *protect) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
    }
    EnsureCoordinatedStoreBudget();
    uint64_t eff_free = 0ULL, eff_total = 0ULL;
    if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
        return;
    }
    const uint64_t reserve = std::min<uint64_t>(raw_reserve, eff_total / 3ULL);
    const uint64_t inc_u64 = static_cast<uint64_t>(incoming_bytes);
    const uint64_t soft_reserve = std::max<uint64_t>(
        reserve,
        std::min<uint64_t>(
            tenzza::runtime::GetDeviceContext(0).Arbitrator().ColdUploadHeadroomBytes(),
            eff_total / 3ULL));
    const uint64_t soft_need =
        (inc_u64 <= std::numeric_limits<uint64_t>::max() - soft_reserve)
            ? (inc_u64 + soft_reserve)
            : inc_u64;
    if (eff_free < soft_need) {
        DrainIdleScratchPools();
        if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
            return;
        }
        if (eff_free < soft_need) {
            const size_t soft_keep = static_cast<size_t>(
                std::min<uint64_t>(384ULL << 20, eff_total / 64ULL));
            TryTrimOptionalDevicePool(0, soft_keep);
            if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
                return;
            }
        }
    }
    const uint64_t need =
        (inc_u64 <= std::numeric_limits<uint64_t>::max() - reserve) ? (inc_u64 + reserve) : inc_u64;
    if (eff_free >= need) {
        return;
    }
    // Reclaim idle scratch pools (LocalDict, TzdbCodec, FastPool device staging, heavy arena
    // slots) first, and only trim query pool slabs if effective free VRAM is still below headroom.
    DrainIdleScratchPools();
    if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
        return;
    }
    if (eff_free >= need) {
        return;
    }
    TryTrimOptionalDevicePool(0);
    if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
        return;
    }
    if (eff_free >= need) {
        return;
    }
    // Match the arbitrator's reclaim order. Idle derived caches on pinned
    // bases may be shed, while borrowed buffers stay resident and charged.
    if (Store().ReclaimDetachableCaches(need - eff_free, protect) > 0ULL) {
        if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
            return;
        }
        if (eff_free >= need) {
            return;
        }
    }
    const uint64_t deficit = need - eff_free;
    if (protect == nullptr) {
        (void)Store().EvictToFree(deficit);
        return;
    }
    std::vector<std::shared_ptr<void>> garbage;
    {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(Store().mu);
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

void EnsureColdUploadVramHeadroom(size_t incoming_bytes) {
    const uint64_t total_u64 = CachedDevice0TotalVramBytes();
    const uint64_t reserve =
        (total_u64 > 0ULL)
            ? std::clamp<uint64_t>(total_u64 / 24ULL, 512ULL << 20, 4096ULL << 20)
            : (1024ULL << 20);
    EnsureVramHeadroomOutsideLock(incoming_bytes, reserve, nullptr);
}

// Reclaims idle fast-pool device staging buffers after cold uploads when resident store
// approaches its budget and effective free VRAM dips near the safety reserve window.
void MaybeDrainIdleFastPoolAfterColdUpload() {
    if (!tenzza::runtime::fast_pool::HasIdleDeviceStaging()) {
        return;
    }
    const auto &profile = tenzza::runtime::hw::GetGpuDeviceProfile(0);
    size_t used_now = 0u;
    size_t budget_now = 0u;
    {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::unique_lock<std::shared_mutex> lk(Store().mu);
        used_now = Store().used_bytes;
        budget_now = Store().Budget();
    }
    if (budget_now == 0u || used_now < (budget_now * 70u) / 100u) {
        return;
    }
    uint64_t eff_free = 0ULL, eff_total = 0ULL;
    if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
        return;
    }
    const uint64_t low_watermark =
        std::min<uint64_t>(eff_total / 2ULL,
                           std::max<uint64_t>(profile.ScratchReserveBytes() * 2ULL, eff_total / 4ULL));
    if (eff_free < low_watermark) {
        tenzza::runtime::fast_pool::DrainIdleDeviceStaging();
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
        // Genuine hipMalloc OOM recovery: drain idle scratch pools (LocalDict,
        // TzdbCodec, FastPool, DevicePool) FIRST; evict a warm resident store column only if idle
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
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::unique_lock<std::shared_mutex> lk(Store().mu);
            (void)Store().EvictOneOldestLocked(garbage);
        }
        garbage.clear();
        return;
    }

    // Proactive effective free-VRAM headroom request for a transient scratch borrow:
    // drain idle scratch/query pools first, then detachable soft caches, and evict resident store
    // columns only for any remaining effective free-VRAM deficit.
    const uint64_t target_u64 = static_cast<uint64_t>(target_free_bytes);
    uint64_t eff_free = 0ULL, eff_total = 0ULL;
    if (QueryEffectiveFreeVramBytes(eff_free, eff_total) && eff_free >= target_u64) {
        return;
    }

    DrainIdleScratchPools();
    if (QueryEffectiveFreeVramBytes(eff_free, eff_total) && eff_free >= target_u64) {
        return;
    }

    TryTrimOptionalDevicePool(0);
    if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
        return;
    }
    if (eff_free < target_u64) {
        const uint64_t soft_deficit = target_u64 - eff_free;
        if (Store().ReclaimDetachableCaches(soft_deficit) > 0ULL) {
            if (!QueryEffectiveFreeVramBytes(eff_free, eff_total)) {
                return;
            }
        }
    }
    if (eff_free < target_u64) {
        const uint64_t deficit = target_u64 - eff_free;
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
        tenzza::runtime::arena_pool::ArenaPool().SetBudgetEvictCallback(StoreBudgetEvictForArena);
        return mgr;
    }();
    return *inst;
}

bool WarmScratchArena(int device_id) {
    return tenzza::runtime::arena_pool::ArenaPool().Warm(device_id);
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

} // namespace tenzza::storage::internal

namespace {
using namespace tenzza::storage::internal;

// ============================================================================
// 3. Upload Helpers
// ============================================================================
static int32_t StoreHasCol(TenzzaColKey key) {
    auto e = Store().Find(key);
    return e ? static_cast<int32_t>(e->layout) : TENZZA_COL_ABSENT;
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

static int StoreUploadFixed(TenzzaColKey key, const void *data, int32_t src_width,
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
    entry->layout = TENZZA_COL_FIXED;
    entry->vram_bytes = col->vram_bytes;
    entry->fixed = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry));
    flight.MarkSuccess();
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

static int StoreUploadVarcharFlat(TenzzaColKey key, const uint8_t *bytes, uint64_t nbytes,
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
    entry->layout = TENZZA_COL_VARCHAR_FLAT;
    entry->vram_bytes = col->vram_bytes;
    entry->vflat = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry));
    flight.MarkSuccess();
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

static int StoreUploadVarcharComp(TenzzaColKey key, const TenzzaVarcharCompUpload *in) {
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
    entry->layout = TENZZA_COL_VARCHAR_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vcomp = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry));
    flight.MarkSuccess();
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

static void StoreClearAll() {
    tenzza::storage::internal::DrainAllIdleScratchPools(0);
    Store().Clear();
}
static uint64_t StoreResidentBytes() {
    tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
    std::shared_lock<std::shared_mutex> lk(Store().mu);
    return static_cast<uint64_t>(Store().used_bytes);
}

static int StoreGetStorageStats(TenzzaStorageStats *out) {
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
    tenzza::storage::internal::DrainAllIdleScratchPools(0);
    const uint64_t freed = Store().EvictToFree(target_free_bytes);
    if (freed_bytes_out) *freed_bytes_out = freed;
    return 0;
}

static int StoreSetTablePinned(uint64_t table_hash, const uint32_t *col_ids, uint32_t num_cols,
                               int32_t pinned, uint64_t *pinned_bytes_out) {
    return Store().SetTablePinned(table_hash, col_ids, num_cols, pinned, pinned_bytes_out);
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
    TenzzaWarmupNoopKernel<<<1, 1>>>();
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
    (void)tenzza::runtime::fast_pool::WarmPool(0);
    {
        const size_t full_slot_bytes = tenzza::runtime::fast_pool::DefaultPinnedSlotBytes();
        // On >= 20 GiB GPUs (128/256 MiB ring slots), eagerly warm all 4 staging slots for a
        // full-speed overlapped PCIe DMA cold-upload pipeline (reclaimed automatically once
        // resident storage crosses 14.5 GiB on <= 32 GiB GPUs). On < 20 GiB GPUs, warm 2 slots.
        const uint64_t warm_total_b = CachedDevice0TotalVramBytes();
        const unsigned kRingSlots =
            (warm_total_b >= (20ULL << 30) || full_slot_bytes >= (128ULL << 20))
                ? std::min<unsigned>(tenzza::runtime::fast_pool::kPinnedRingSlots, 4u)
                : std::min<unsigned>(tenzza::runtime::fast_pool::kPinnedRingSlots, 2u);
        std::mutex b_mu;
        std::condition_variable b_cv;
        unsigned expected = 1u;
        unsigned arrived = 0u;
        bool spawning_done = false;
        std::vector<std::thread> helpers;
        helpers.reserve(kRingSlots > 0u ? (kRingSlots - 1u) : 0u);

        auto warm_one_slot = [&]() {
            auto lease = tenzza::runtime::fast_pool::AcquirePinnedSlot(full_slot_bytes, /*block_if_busy=*/false);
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
            tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::HEAVY, 0u, 0);
        hipStream_t wstream = (sc_heavy && sc_heavy.stream()) ? sc_heavy.stream() : nullptr;
        // Eagerly load GPU code objects across all hot .hip translation units asynchronously
        // on one warmup stream (zero table/column data touched), then sync once.
        TenzzaWarmupNoopKernel<<<1, 1, 0, wstream>>>();
        (void)hipGetLastError();
        ::tenzza::runtime::gpu_zstd::WarmupGpuZstdModule(wstream);
        ::tenzza::storage::internal::WarmupTzdbCodecModule(wstream);
        ::tenzza::storage::internal::WarmupFixedCompModule(wstream);
        ::tenzza::storage::internal::WarmupVarcharNativeModule(wstream);
        ::tenzza::storage::internal::WarmupGroupedMultiAggModule(wstream);
        ::tenzza::storage::internal::WarmupColumnStoreDictBuilderModule(wstream);
        ::tenzza::storage::internal::WarmupColumnStoreLocalDictWeightsModule(wstream);
        (void)hipStreamSynchronize(wstream);
        (void)hipGetLastError();
    }

    // Eagerly touch outer codec kernel module (1-byte NONE noop) so code objects load on /health.
    (void)tenzza_codec_probe();
    {
        uint8_t dummy_src = 0u;
        uint8_t dummy_dst = 0u;
        TenzzaCodecPageDesc pdesc{};
        pdesc.src_offset = 0ULL;
        pdesc.dst_offset = 0ULL;
        pdesc.compressed_bytes = 1u;
        pdesc.expected_uncompressed_bytes = 1u;
        pdesc.codec = TENZZA_CODEC_NONE;
        pdesc.flags = 0u;
        (void)tenzza_codec_decompress_batch(&pdesc, 1u, &dummy_src, 1u, &dummy_dst, 1u,
                                           TENZZA_CODEC_FLAG_HOST_IO, nullptr, nullptr, nullptr);
    }

    return 0;
}

static int WarmupRuntimeImpl() {
    static std::once_flag once_flag;
    static int cached_rc = -1;
    std::call_once(once_flag, []() { cached_rc = WarmupRuntimeOnce(); });
    return cached_rc;
}


} // namespace

#if defined(TENZZA_HAS_ARENA_POOL)
#endif

namespace tenzza::storage::internal {
int StoreUploadTzdbFixedCol(TenzzaColKey key, const ::TzdbFixedDecodeChunkDesc *chunks,
                            uint32_t num_chunks, const uint8_t *src_buf, size_t src_total_bytes,
                            uint64_t total_rows, int32_t has_null, int32_t col_type);
int StoreUploadTzdbVarcharCol(TenzzaColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks,
                              uint32_t num_chunks, const uint8_t *src_buf, size_t src_total_bytes,
                              uint64_t total_rows, int32_t has_null);
int StoreUploadTzdbFixedStream(
    TenzzaColKey key, const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null, int32_t col_type,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbFixedDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx);
int StoreUploadTzdbVarcharStream(
    TenzzaColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbVarcharDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx);
} // namespace tenzza::storage::internal

namespace {

static size_t EstimateFixedCompUploadBytes(const TenzzaFixedCompSegInput *segs,
                                           uint32_t num_segs) {
    if (!segs || num_segs == 0u) return 0u;
    uint64_t total = static_cast<uint64_t>(num_segs) * sizeof(tenzza::storage::internal::FixedCompSegDesc);
    for (uint32_t i = 0u; i < num_segs; ++i) {
        total += static_cast<uint64_t>(segs[i].payload_bytes) +
                 static_cast<uint64_t>(segs[i].valid_bytes);
    }
    return static_cast<size_t>(std::min<uint64_t>(total, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
}

static size_t EstimateVarcharNativeUploadBytes(const TenzzaVarcharNativeSegInput *segs,
                                               uint32_t num_segs) {
    if (!segs || num_segs == 0u) return 0u;
    uint64_t total = static_cast<uint64_t>(num_segs) * sizeof(tenzza::storage::internal::VarcharNativeSegDesc);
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
    const bool is_unsigned = (col_type == TZDB_TYPE_BOOL || col_type == TZDB_TYPE_UINT8 ||
                              col_type == TZDB_TYPE_UINT16 || col_type == TZDB_TYPE_UINT32 ||
                              is_u64);
    const bool int_i64_safe = (!is_floating && !is_u64);

    bool all_pre_minmax = int_i64_safe;
    int64_t pre_min = std::numeric_limits<int64_t>::max();
    int64_t pre_max = std::numeric_limits<int64_t>::min();
    uint64_t src_w = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (src_w == 0ULL && c.elem_bytes > 0u) src_w = static_cast<uint64_t>(c.elem_bytes);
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
    if (int_i64_safe && all_pre_minmax && pre_min <= pre_max &&
        (!is_unsigned || pre_min >= 0LL)) {
        if (pre_min >= -128LL && pre_max <= 127LL) eff_w = std::min<uint64_t>(src_w, 1ULL);
        else if (pre_min >= -32768LL && pre_max <= 32767LL) eff_w = std::min<uint64_t>(src_w, 2ULL);
        else if (pre_min >= INT32_MIN && pre_max <= INT32_MAX) eff_w = std::min<uint64_t>(src_w, 4ULL);
    }

    uint64_t total =
        static_cast<uint64_t>(num_chunks) * sizeof(tenzza::storage::internal::FixedCompSegDesc);
    uint64_t dec_wide_bytes = 0ULL;
    bool any_bp = false;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u || c.validity_mode == TZDB_VAL_ALL_NULL) continue;
        const bool has_bm = (c.validity_mode == TZDB_VAL_BITMASK);
        const uint64_t vbytes =
            has_bm ? (((static_cast<uint64_t>(c.row_count) + 63ULL) >> 6u) * 8ULL) : 0ULL;
        const bool seg_mm_ok = (int_i64_safe && c.has_minmax != 0u && c.min_val <= c.max_val);
        if (!has_bm &&
            (c.inner_codec == TZDB_INNER_CONSTANT || (seg_mm_ok && c.min_val == c.max_val))) {
            continue;
        }
        if (has_bm && seg_mm_ok && c.min_val == c.max_val) {
            total += vbytes;
            continue;
        }
        const uint64_t flat_b = static_cast<uint64_t>(c.row_count) * eff_w;
        uint64_t best_b = flat_b;
        bool kept_rle = false;
        bool picked_bp = false;
        const uint64_t rle_avail =
            (static_cast<uint64_t>(c.uncompressed_bytes) > vbytes)
                ? (static_cast<uint64_t>(c.uncompressed_bytes) - vbytes)
                : 0ULL;
        if (c.inner_codec == TZDB_INNER_RLE && !is_floating && seg_mm_ok &&
            rle_avail >= sizeof(TzdbInnerRleHeader)) {
            const uint64_t body_b = rle_avail - sizeof(TzdbInnerRleHeader);
            const uint64_t max_runs =
                (body_b / (src_w + 4ULL)) + (static_cast<uint64_t>(c.row_count) / 65535ULL) + 4ULL;
            const uint64_t rle_b =
                tzdb_align_up_u64(8ULL + max_runs * (eff_w + 2ULL) + 4ULL, 256u) +
                (max_runs + 1ULL) * 4ULL;
            const uint64_t rle_max_pct = (eff_w == 8ULL) ? 70ULL : 65ULL;
            if (rle_b * 100ULL < flat_b * rle_max_pct) {
                best_b = rle_b;
                kept_rle = true;
            }
        }
        if (seg_mm_ok && c.min_val < c.max_val) {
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
                const uint64_t bp_max_pct = (eff_w == 8ULL) ? 72ULL : 65ULL;
                if (bp_b * 100ULL < flat_b * bp_max_pct && bp_b < best_b) {
                    best_b = bp_b;
                    kept_rle = false;
                    picked_bp = true;
                }
            }
        }
        if (picked_bp) any_bp = true;
        total += best_b;
        if (!kept_rle) {
            dec_wide_bytes += static_cast<uint64_t>(c.row_count) * src_w;
        }
        if (has_bm) {
            total += vbytes;
        }
    }
    // Account for bounded temporary wave wide-decode staging buffer (<= 48 MiB).
    if (dec_wide_bytes > 0ULL && (eff_w < src_w || any_bp)) {
        total += std::min<uint64_t>(dec_wide_bytes, 48ULL << 20);
    }
    return static_cast<size_t>(
        std::min<uint64_t>(total, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
}

static size_t EstimateTzdbVarcharUploadBytes(const ::TzdbVarcharDecodeChunkDesc *chunks,
                                             uint32_t num_chunks, uint64_t total_rows) {
    if (!chunks || num_chunks == 0u) return 0u;
    uint64_t total =
        static_cast<uint64_t>(num_chunks) * sizeof(tenzza::storage::internal::VarcharNativeSegDesc);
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

static int StoreUploadFixedCompGuarded(TenzzaColKey key,
                                       const TenzzaFixedCompSegInput *segs,
                                       uint32_t num_segs, uint64_t total_rows,
                                       int32_t src_width_bytes, int32_t is_signed,
                                       int32_t has_null) {
    tenzza::storage::internal::EnsureColdUploadVramHeadroom(
        EstimateFixedCompUploadBytes(segs, num_segs));
    const int rc = tenzza::storage::internal::StoreUploadFixedComp(
        key, segs, num_segs, total_rows, src_width_bytes, is_signed, has_null);
    tenzza::storage::internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadVarcharNativeCompGuarded(
    TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
    uint32_t num_segs, uint64_t total_rows, int32_t has_null) {
    tenzza::storage::internal::EnsureColdUploadVramHeadroom(
        EstimateVarcharNativeUploadBytes(segs, num_segs));
    const int rc = tenzza::storage::internal::StoreUploadVarcharNativeComp(
        key, segs, num_segs, total_rows, has_null);
    tenzza::storage::internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbFixedColGuarded(TenzzaColKey key,
                                          const ::TzdbFixedDecodeChunkDesc *chunks,
                                          uint32_t num_chunks, const uint8_t *src_buf,
                                          size_t src_total_bytes, uint64_t total_rows,
                                          int32_t has_null, int32_t col_type) {
    tenzza::storage::internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbFixedUploadBytes(chunks, num_chunks, col_type));
    const int rc = tenzza::storage::internal::StoreUploadTzdbFixedCol(
        key, chunks, num_chunks, src_buf, src_total_bytes, total_rows, has_null, col_type);
    tenzza::storage::internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbVarcharColGuarded(TenzzaColKey key,
                                            const ::TzdbVarcharDecodeChunkDesc *chunks,
                                            uint32_t num_chunks, const uint8_t *src_buf,
                                            size_t src_total_bytes, uint64_t total_rows,
                                            int32_t has_null) {
    tenzza::storage::internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbVarcharUploadBytes(chunks, num_chunks, total_rows));
    const int rc = tenzza::storage::internal::StoreUploadTzdbVarcharCol(
        key, chunks, num_chunks, src_buf, src_total_bytes, total_rows, has_null);
    tenzza::storage::internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbFixedStreamGuarded(
    TenzzaColKey key, const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null, int32_t col_type,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbFixedDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx) {
    tenzza::storage::internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbFixedUploadBytes(chunks, num_chunks, col_type));
    const int rc = tenzza::storage::internal::StoreUploadTzdbFixedStream(
        key, chunks, num_chunks, total_rows, has_null, col_type, wave_read_fn, wave_ctx);
    tenzza::storage::internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

static int StoreUploadTzdbVarcharStreamGuarded(
    TenzzaColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks,
    uint64_t total_rows, int32_t has_null,
    int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                        size_t dst_cap, ::TzdbVarcharDecodeChunkDesc *wave_descs,
                        size_t *out_bytes_written),
    void *wave_ctx) {
    tenzza::storage::internal::EnsureColdUploadVramHeadroom(
        EstimateTzdbVarcharUploadBytes(chunks, num_chunks, total_rows));
    const int rc = tenzza::storage::internal::StoreUploadTzdbVarcharStream(
        key, chunks, num_chunks, total_rows, has_null, wave_read_fn, wave_ctx);
    tenzza::storage::internal::MaybeDrainIdleFastPoolAfterColdUpload();
    return rc;
}

} // namespace

extern "C" int32_t tenzza_warmup_runtime(void) { return WarmupRuntimeImpl(); }


extern "C" const TenzzaColumnStoreAPI *tenzza_storage_column_store_api(void) {
    (void)tenzza::storage::internal::Store();
    static const TenzzaColumnStoreAPI api{
        // Store management [0..5]
        StoreHasCol,
        StoreUploadFixed,
        StoreUploadVarcharFlat,
        StoreUploadVarcharComp,
        StoreClearAll,
        StoreResidentBytes,
        // Streaming GPU Global Dictionary Builder (TENZZA_COL_VARCHAR_DICT) [6..12]
        tenzza::storage::internal::DictBuilderCreate,
        tenzza::storage::internal::DictBuilderPushDictSeg,
        tenzza::storage::internal::DictBuilderPushFsstSeg,
        tenzza::storage::internal::DictBuilderPushFlatRows,
        tenzza::storage::internal::DictBuilderMarkNulls,
        tenzza::storage::internal::DictBuilderFinish,
        tenzza::storage::internal::DictBuilderDestroy,
        // Compressed Native Storage Uploads & Storage Diagnostics [13..15]
        StoreUploadFixedCompGuarded,
        StoreUploadVarcharNativeCompGuarded,
        StoreGetStorageStats,
        // Batched outer block codec decompression & multi-stream ScratchArenaPool telemetry [16..17]
#if defined(TENZZA_HAS_GPU_CODEC)
        tenzza_codec_decompress_batch,
#else
        nullptr,
#endif
#if defined(TENZZA_HAS_ARENA_POOL)
        tenzza_storage_arena_pool_stats,
#else
        nullptr,
#endif
        // Incremental per-table cache invalidation, on-demand LRU eviction & explicit VRAM pinning [18..21]
        StoreInvalidateTable,
        StoreEvictToFree,
        StoreSetTablePinned,
        StorePinnedBytes,
        // Server startup / zero-data GPU runtime, kernel module, PinnedRingPool & ScratchArena pre-warm [22]
        WarmupRuntimeImpl,
        // Direct & double-buffered streaming .tzdb GPU-compressed columnar uploaders [23..26]
        StoreUploadTzdbFixedColGuarded,
        StoreUploadTzdbVarcharColGuarded,
        StoreUploadTzdbFixedStreamGuarded,
        StoreUploadTzdbVarcharStreamGuarded,
    };
    return &api;
}

#ifndef TENZZA_INTERNAL_EXPORT
#if defined(__GNUC__) || defined(__clang__)
#define TENZZA_INTERNAL_EXPORT __attribute__((visibility("default")))
#else
#define TENZZA_INTERNAL_EXPORT
#endif
#endif

namespace {

using namespace tenzza::storage::internal;

inline uint8_t RgIngestFixedWidth(uint32_t dtype) noexcept {
    switch (dtype) {
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_U32:
        case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64:
        case TENZZA_DTYPE_U64:
        case TENZZA_DTYPE_F64: return 8u;
        default: return 0u;
    }
}

inline bool RgIngestIsSigned(uint32_t dtype) noexcept {
    return dtype == TENZZA_DTYPE_I8 || dtype == TENZZA_DTYPE_I16 ||
           dtype == TENZZA_DTYPE_I32 || dtype == TENZZA_DTYPE_I64 ||
           dtype == TENZZA_DTYPE_I128;
}

inline bool RgIngestDTypeSupported(uint32_t dtype) noexcept {
    return RgIngestFixedWidth(dtype) > 0u || dtype == TENZZA_DTYPE_VARCHAR;
}

struct RgIngestChunkMeta {
    uint32_t rg_index = 0u;
    uint32_t storage_kind = TENZZA_STORAGE_FLAT;
    uint64_t row_offset = 0ULL;
    uint64_t row_count = 0ULL;
    uint64_t data_bytes = 0ULL;
    void *d_valid_staged = nullptr;
    uint64_t valid_bytes = 0ULL;
    bool has_valid = false;
    // VARCHAR flat/dict staged payload (when col is TENZZA_DTYPE_VARCHAR)
    void *d_var_staged = nullptr;
    uint64_t var_staged_bytes = 0ULL;
    uint64_t var_chars_bytes = 0ULL;
    uint64_t var_offs_off = 0ULL;
    uint64_t var_lens_off = 0ULL;
    uint64_t var_chars_off = 0ULL;
    uint32_t dict_cardinality = 0u;
};

struct RgIngestColState {
    uint32_t col_id = 0u;
    uint32_t dtype = 0u;
    uint8_t elem_width = 0u;
    bool is_varchar = false;
    hipStream_t col_stream = nullptr;
    hipEvent_t col_sync_ev = nullptr;
    void *d_fixed_staged = nullptr;
    uint64_t fixed_staged_bytes = 0ULL;
    std::vector<uint8_t> rg_seen;
    std::vector<RgIngestChunkMeta> chunks;
};

struct RgIngestTxn {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t active_publishes = 0u;
    bool closing = false;
    uint64_t table_id = 0ULL;
    uint64_t total_rows = 0ULL;
    uint32_t num_row_groups = 0u;
    uint32_t flags = TENZZA_RG_INGEST_FLAG_NONE;
    int32_t device_id = 0;
    bool headroom_checked = false;
    hipStream_t stream = nullptr;
    std::vector<RgIngestColState> cols;
    std::unordered_map<uint32_t, size_t> col_id_to_slot;

    void FreeAllStaged() noexcept {
        auto &arb = tenzza::runtime::GetDeviceContext(device_id).Arbitrator();
        for (auto &c : cols) {
            if (c.d_fixed_staged != nullptr) {
                (void)hipFree(c.d_fixed_staged);
                c.d_fixed_staged = nullptr;
                c.fixed_staged_bytes = 0ULL;
            }
            for (auto &ch : c.chunks) {
                if (ch.d_valid_staged != nullptr) {
                    (void)hipFree(ch.d_valid_staged);
                    ch.d_valid_staged = nullptr;
                }
                if (ch.d_var_staged != nullptr) {
                    (void)arb.Free(0ULL, ch.d_var_staged);
                    ch.d_var_staged = nullptr;
                }
            }
            c.chunks.clear();
        }
    }

    ~RgIngestTxn() {
        (void)hipSetDevice(device_id);
        for (auto &c : cols) {
            if (c.col_sync_ev != nullptr) {
                (void)hipEventDestroy(c.col_sync_ev);
                c.col_sync_ev = nullptr;
            }
            if (c.col_stream != nullptr) {
                (void)hipStreamSynchronize(c.col_stream);
                (void)hipStreamDestroy(c.col_stream);
                c.col_stream = nullptr;
            }
        }
        if (stream != nullptr) {
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
            stream = nullptr;
        }
        FreeAllStaged();
    }
};

struct RgIngestRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<RgIngestTxn>> txns;
};

RgIngestRegistry &GetRgIngestRegistry() {
    static auto *kReg = new RgIngestRegistry();
    return *kReg;
}

bool CheckStoreBudgetBeforeIngestStage(uint64_t need_bytes, bool allow_evict, int32_t device_id) {
    if (need_bytes == 0ULL) return true;
    if (allow_evict) {
        EnsureColdUploadVramHeadroom(static_cast<size_t>(need_bytes));
        EvictStoreForBudgetOutsideLock(static_cast<size_t>(need_bytes));
        return true;
    }
    TenzzaMemoryArbitratorStats mst{};
    if (tenzza_mem_arbitrator_stats(device_id, &mst) == TENZZA_PRIM_OK) {
        const size_t store_lim = Store().Budget();
        const uint64_t cap = (store_lim > 0u)
                                 ? static_cast<uint64_t>(store_lim)
                                 : (mst.effective_budget_bytes * 75ULL) / 100ULL;
        if (need_bytes > cap || mst.store_live_bytes > cap - need_bytes) {
            return false;
        }
    }
    return true;
}

bool AllocStoreBytesRespectingPolicy(void **dst, size_t bytes, bool allow_evict) {
    *dst = nullptr;
    if (bytes == 0u) return true;
    if (allow_evict) return StoreAllocWithEvict(dst, bytes);
    if (hipMalloc(dst, bytes) == hipSuccess && *dst != nullptr) return true;
    (void)hipGetLastError();
    *dst = nullptr;
    return false;
}

bool AssembleFixedCompFromIngestCol(const RgIngestTxn &txn, RgIngestColState &col,
                                    bool allow_evict, hipStream_t stream,
                                    std::shared_ptr<GpuColEntry> &entry_out,
                                    uint64_t &segs_delta_out) {
    entry_out.reset();
    segs_delta_out = 0ULL;
    const uint8_t w = col.elem_width;
    if (w == 0u || w > 8u || col.d_fixed_staged == nullptr || col.chunks.empty()) return false;

    std::vector<RgIngestChunkMeta *> ordered;
    ordered.reserve(col.chunks.size());
    for (auto &ch : col.chunks) ordered.push_back(&ch);
    std::sort(ordered.begin(), ordered.end(),
              [](const RgIngestChunkMeta *a, const RgIngestChunkMeta *b) {
                  return a->row_offset < b->row_offset;
              });

    uint64_t cursor_row = 0ULL;
    bool any_valid = false;
    for (const RgIngestChunkMeta *ch : ordered) {
        if (ch->row_offset != cursor_row || ch->row_count > txn.total_rows - cursor_row) {
            return false;
        }
        cursor_row += ch->row_count;
        if (ch->has_valid) any_valid = true;
    }
    if (cursor_row != txn.total_rows) return false;

    auto fc = std::make_shared<GpuFixedCompCol>();
    fc->total_rows = txn.total_rows;
    fc->src_width = w;
    fc->is_signed = RgIngestIsSigned(col.dtype);
    fc->has_null = any_valid;
    fc->has_minmax = false;

    const uint64_t raw_b64 = txn.total_rows * static_cast<uint64_t>(w);
    const bool single_flat_seg =
        (!any_valid &&
         txn.total_rows <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) &&
         raw_b64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
    const bool single_chunk = (ordered.size() == 1u);
    const bool steal_payload = (single_flat_seg || single_chunk);
    const uint32_t num_segs = single_flat_seg ? 1u : static_cast<uint32_t>(ordered.size());
    fc->num_segs = num_segs;
    fc->h_segs.resize(num_segs);

    size_t total_payload = 0u;
    size_t total_valid = 0u;
    if (single_flat_seg) {
        const size_t raw_b = static_cast<size_t>(raw_b64);
        total_payload = static_cast<size_t>(col.fixed_staged_bytes);
        FixedCompSegDesc &s = fc->h_segs[0];
        s.row_start = 0ULL;
        s.row_count = static_cast<uint32_t>(txn.total_rows);
        s.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
        s.src_width = w;
        s.is_signed = fc->is_signed ? 1u : 0u;
        s.seg_has_null = 0u;
        s.valid_kind = TENZZA_VALID_ALL_VALID;
        s.payload_off = 0ULL;
        s.payload_bytes = static_cast<uint32_t>(raw_b);
    } else {
        for (uint32_t i = 0u; i < num_segs; ++i) {
            const RgIngestChunkMeta &ch = *ordered[i];
            if (ch.row_count > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
                ch.data_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
                ch.valid_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                return false;
            }
            FixedCompSegDesc &s = fc->h_segs[i];
            s.row_start = ch.row_offset;
            s.row_count = static_cast<uint32_t>(ch.row_count);
            s.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
            s.src_width = w;
            s.is_signed = fc->is_signed ? 1u : 0u;
            s.seg_has_null = ch.has_valid ? 1u : 0u;
            s.valid_kind = ch.has_valid ? TENZZA_VALID_BITMASK : TENZZA_VALID_ALL_VALID;
            s.payload_off = static_cast<uint64_t>(total_payload);
            s.payload_bytes = static_cast<uint32_t>(ch.data_bytes);
            total_payload += std::max<size_t>(256u, Align256(static_cast<size_t>(ch.data_bytes)));
            if (ch.has_valid && ch.valid_bytes > 0ULL) {
                s.valid_off = static_cast<uint64_t>(total_valid);
                s.valid_bytes = static_cast<uint32_t>(ch.valid_bytes);
                total_valid += std::max<size_t>(256u, Align256(static_cast<size_t>(ch.valid_bytes)));
            }
        }
        total_payload = steal_payload ? static_cast<size_t>(col.fixed_staged_bytes)
                                      : std::max<size_t>(256u, total_payload);
    }

    const size_t segs_bytes =
        std::max<size_t>(256u, Align256(static_cast<size_t>(num_segs) * sizeof(FixedCompSegDesc)));
    void *raw_segs = nullptr;
    if (!AllocStoreBytesRespectingPolicy(&raw_segs, segs_bytes, allow_evict)) return false;
    fc->d_segs = static_cast<FixedCompSegDesc *>(raw_segs);

    if (steal_payload) {
        // Zero-copy ownership transfer from TENZZA_MEM_POOL_STORE staging -> GpuFixedCompCol!
        fc->d_payload = static_cast<uint8_t *>(col.d_fixed_staged);
        fc->payload_bytes = total_payload;
        col.d_fixed_staged = nullptr;
        col.fixed_staged_bytes = 0ULL;
        if (single_chunk && ordered[0]->has_valid && ordered[0]->d_valid_staged != nullptr) {
            fc->d_valid_bits = static_cast<uint64_t *>(ordered[0]->d_valid_staged);
            fc->valid_bytes = total_valid;
            ordered[0]->d_valid_staged = nullptr;
        }
    } else {
        void *raw_payload = nullptr;
        void *raw_valid = nullptr;
        if (!AllocStoreBytesRespectingPolicy(&raw_payload, total_payload, allow_evict)) return false;
        fc->d_payload = static_cast<uint8_t *>(raw_payload);
        fc->payload_bytes = total_payload;
        if (total_valid > 0u) {
            if (!AllocStoreBytesRespectingPolicy(&raw_valid, total_valid, allow_evict)) return false;
            fc->d_valid_bits = static_cast<uint64_t *>(raw_valid);
            fc->valid_bytes = total_valid;
        }
        const auto *src_base = static_cast<const uint8_t *>(col.d_fixed_staged);
        for (uint32_t i = 0u; i < num_segs; ++i) {
            const RgIngestChunkMeta &ch = *ordered[i];
            const FixedCompSegDesc &s = fc->h_segs[i];
            const size_t src_off = static_cast<size_t>(ch.row_offset) * static_cast<size_t>(w);
            if (ch.data_bytes > 0ULL &&
                hipMemcpyAsync(fc->d_payload + s.payload_off, src_base + src_off,
                               static_cast<size_t>(ch.data_bytes), hipMemcpyDeviceToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                (void)hipStreamSynchronize(stream);
                return false;
            }
            if (ch.has_valid && ch.d_valid_staged != nullptr && ch.valid_bytes > 0ULL &&
                hipMemcpyAsync(reinterpret_cast<uint8_t *>(fc->d_valid_bits) + s.valid_off,
                               ch.d_valid_staged, static_cast<size_t>(ch.valid_bytes),
                               hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                (void)hipGetLastError();
                (void)hipStreamSynchronize(stream);
                return false;
            }
        }
    }
    if (hipMemcpyAsync(fc->d_segs, fc->h_segs.data(),
                       static_cast<size_t>(num_segs) * sizeof(FixedCompSegDesc),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)hipGetLastError();
        (void)hipStreamSynchronize(stream);
        return false;
    }

    fc->vram_bytes = total_payload + total_valid + segs_bytes;
    auto ent = std::make_shared<GpuColEntry>();
    ent->layout = TENZZA_COL_FIXED_COMP;
    ent->vram_bytes = fc->vram_bytes;
    ent->fixed_comp = std::move(fc);
    entry_out = std::move(ent);
    segs_delta_out = static_cast<uint64_t>(num_segs);
    return true;
}

__global__ void IngestVarcharDictRowLenStatsKernel(
    const uint32_t *__restrict__ row_codes,
    const uint32_t *__restrict__ dict_len,
    uint64_t total_rows,
    uint32_t num_unique,
    uint16_t *__restrict__ row_len,
    uint64_t *__restrict__ stats) {
    uint64_t le = 0ULL, ln = 0ULL, lne = 0ULL;
    uint64_t lov = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total_rows; i += stride) {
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
                lov = 1ULL;
            } else {
                row_len[i] = static_cast<uint16_t>(len);
            }
            ++lne;
        }
    }
    if (le) atomicAdd(reinterpret_cast<unsigned long long *>(&stats[0]), static_cast<unsigned long long>(le));
    if (ln) atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]), static_cast<unsigned long long>(ln));
    if (lne) atomicAdd(reinterpret_cast<unsigned long long *>(&stats[2]), static_cast<unsigned long long>(lne));
    if (lov) atomicAdd(reinterpret_cast<unsigned long long *>(&stats[3]), 1ULL);
}

bool AssembleVarcharDictFromIngestCol(const RgIngestTxn &txn, const RgIngestColState &col,
                                      bool allow_evict, hipStream_t stream,
                                      std::shared_ptr<GpuColEntry> &entry_out) {
    entry_out.reset();
    if (col.chunks.size() != 1u) return false;
    const RgIngestChunkMeta &ch = col.chunks[0];
    if (ch.row_offset != 0ULL || ch.row_count != txn.total_rows || ch.d_var_staged == nullptr) {
        return false;
    }
    const bool is_dict = (ch.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT ||
                          ch.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if (!is_dict) return false;

    // Convention matching GpuVarcharDictCol: code 0 == "", codes 1..num_unique == non-empty strings,
    // code 0xFFFFFFFFu == NULL; dict_cardinality carries total entries (num_unique + 1 when >= 1).
    const uint32_t entries = ch.dict_cardinality;
    const uint32_t U = (entries > 0u) ? (entries - 1u) : 0u;
    const size_t b_codes = std::max<size_t>(16u, static_cast<size_t>(txn.total_rows) * sizeof(uint32_t));
    const size_t b_rlen = std::max<size_t>(16u, static_cast<size_t>(txn.total_rows) * sizeof(uint16_t));
    const size_t b_dbytes = std::max<size_t>(16u, Align256(static_cast<size_t>(ch.var_chars_bytes)));
    const size_t b_doff = std::max<size_t>(16u, static_cast<size_t>(U + 2u) * sizeof(uint32_t));
    const size_t b_dlen = std::max<size_t>(16u, static_cast<size_t>(U + 2u) * sizeof(uint32_t));

    auto vd = std::make_shared<GpuVarcharDictCol>();
    vd->total_rows = txn.total_rows;
    vd->num_unique = U;
    vd->dict_nbytes = ch.var_chars_bytes;
    void *p_codes = nullptr, *p_rlen = nullptr, *p_db = nullptr, *p_doff = nullptr, *p_dlen = nullptr;
    void *p_stats = nullptr;
    if (!AllocStoreBytesRespectingPolicy(&p_codes, b_codes, allow_evict) ||
        !AllocStoreBytesRespectingPolicy(&p_rlen, b_rlen, allow_evict) ||
        !AllocStoreBytesRespectingPolicy(&p_db, b_dbytes, allow_evict) ||
        !AllocStoreBytesRespectingPolicy(&p_doff, b_doff, allow_evict) ||
        !AllocStoreBytesRespectingPolicy(&p_dlen, b_dlen, allow_evict) ||
        hipMalloc(&p_stats, 4u * sizeof(uint64_t)) != hipSuccess) {
        (void)hipGetLastError();
        if (p_codes) (void)hipFree(p_codes);
        if (p_rlen) (void)hipFree(p_rlen);
        if (p_db) (void)hipFree(p_db);
        if (p_doff) (void)hipFree(p_doff);
        if (p_dlen) (void)hipFree(p_dlen);
        if (p_stats) (void)hipFree(p_stats);
        return false;
    }
    vd->d_row_codes = static_cast<uint32_t *>(p_codes);
    vd->d_row_len = static_cast<uint16_t *>(p_rlen);
    vd->d_dict_bytes = static_cast<uint8_t *>(p_db);
    vd->d_dict_off = static_cast<uint32_t *>(p_doff);
    vd->d_dict_len = static_cast<uint32_t *>(p_dlen);

    const auto *base = static_cast<const uint8_t *>(ch.d_var_staged);
    bool cp_ok =
        (hipMemcpyAsync(vd->d_row_codes, base, static_cast<size_t>(txn.total_rows) * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice, stream) == hipSuccess) &&
        (hipMemsetAsync(vd->d_dict_off, 0, b_doff, stream) == hipSuccess) &&
        (hipMemsetAsync(vd->d_dict_len, 0, b_dlen, stream) == hipSuccess) &&
        (hipMemsetAsync(p_stats, 0, 4u * sizeof(uint64_t), stream) == hipSuccess) &&
        (ch.var_chars_bytes == 0ULL ||
         hipMemcpyAsync(vd->d_dict_bytes, base + ch.var_chars_off,
                        static_cast<size_t>(ch.var_chars_bytes), hipMemcpyDeviceToDevice, stream) ==
             hipSuccess) &&
        (entries == 0u ||
         hipMemcpyAsync(vd->d_dict_off, base + ch.var_offs_off,
                        static_cast<size_t>(entries + 1u) * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice, stream) == hipSuccess) &&
        (entries == 0u ||
         hipMemcpyAsync(vd->d_dict_len, base + ch.var_lens_off,
                        static_cast<size_t>(entries) * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice, stream) == hipSuccess);
    uint64_t h_stats[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    if (cp_ok && txn.total_rows > 0ULL) {
        const uint32_t grid = static_cast<uint32_t>(
            std::min<uint64_t>(256ULL, (txn.total_rows + 255ULL) / 256ULL));
        IngestVarcharDictRowLenStatsKernel<<<dim3(grid), dim3(256u), 0u, stream>>>(
            vd->d_row_codes, vd->d_dict_len, txn.total_rows, U, vd->d_row_len,
            static_cast<uint64_t *>(p_stats));
        cp_ok = (hipGetLastError() == hipSuccess) &&
                (hipMemcpyAsync(h_stats, p_stats, sizeof(h_stats), hipMemcpyDeviceToHost, stream) ==
                 hipSuccess) &&
                (hipStreamSynchronize(stream) == hipSuccess);
    }
    if (!cp_ok) {
        (void)hipGetLastError();
        (void)hipStreamSynchronize(stream);
        (void)hipFree(p_stats);
        return false;
    }
    if (txn.total_rows == 0ULL) (void)hipStreamSynchronize(stream);
    (void)hipFree(p_stats);

    vd->empty_rows = h_stats[0];
    vd->null_rows = h_stats[1];
    vd->ne_rows = static_cast<uint32_t>(std::min<uint64_t>(
        h_stats[2], static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
    vd->has_len_overflow = (h_stats[3] != 0ULL);
    vd->vram_bytes = b_codes + b_rlen + b_dbytes + b_doff + b_dlen;
    auto ent = std::make_shared<GpuColEntry>();
    ent->layout = TENZZA_COL_VARCHAR_DICT;
    ent->vram_bytes = vd->vram_bytes;
    ent->vdict = std::move(vd);
    entry_out = std::move(ent);
    return true;
}

} // namespace

extern "C" {

TENZZA_INTERNAL_EXPORT int32_t tenzza_storage_begin_rg_ingest(
    const TenzzaStorageRgIngestBeginDesc *desc,
    uint64_t *ingest_handle_out) {
    if (ingest_handle_out != nullptr) *ingest_handle_out = 0ULL;
    if (desc == nullptr || ingest_handle_out == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }
    constexpr uint32_t kAllFlags = TENZZA_RG_INGEST_FLAG_PIN_STORE | TENZZA_RG_INGEST_FLAG_ALLOW_EVICT;
    if (desc->struct_size != sizeof(TenzzaStorageRgIngestBeginDesc) ||
        (desc->flags & ~kAllFlags) != 0u ||
        desc->table_id == 0ULL ||
        desc->num_columns == 0u || desc->num_columns > 256u ||
        desc->num_row_groups == 0u || desc->num_row_groups > 65536u ||
        desc->column_ids == nullptr || desc->column_dtypes == nullptr ||
        desc->total_rows == 0ULL || desc->total_rows > (1ULL << 34) ||
        desc->device_id < 0) {
        return TENZZA_ERR_INVALID_ARG;
    }
    if (desc->device_id != 0) {
        return TENZZA_ERR_UNSUPPORTED;
    }

    auto txn = std::make_shared<RgIngestTxn>();
    txn->table_id = desc->table_id;
    txn->total_rows = desc->total_rows;
    txn->num_row_groups = desc->num_row_groups;
    txn->flags = desc->flags;
    txn->device_id = desc->device_id;
    txn->cols.resize(desc->num_columns);
    for (uint32_t i = 0u; i < desc->num_columns; ++i) {
        const uint32_t cid = desc->column_ids[i];
        const uint32_t dt = desc->column_dtypes[i];
        if (dt == TENZZA_DTYPE_I128 || (dt == TENZZA_DTYPE_VARCHAR && desc->num_row_groups > 1u)) {
            return TENZZA_ERR_UNSUPPORTED;
        }
        if (!RgIngestDTypeSupported(dt) || !txn->col_id_to_slot.emplace(cid, i).second) {
            return TENZZA_ERR_INVALID_ARG;
        }
        RgIngestColState &cs = txn->cols[i];
        cs.col_id = cid;
        cs.dtype = dt;
        cs.elem_width = RgIngestFixedWidth(dt);
        cs.is_varchar = (dt == TENZZA_DTYPE_VARCHAR);
        if (!cs.is_varchar && cs.elem_width > 0u &&
            desc->total_rows > std::numeric_limits<uint64_t>::max() / cs.elem_width) {
            return TENZZA_ERR_INVALID_ARG;
        }
        cs.rg_seen.assign(desc->num_row_groups, 0u);
    }

    if (hipSetDevice(desc->device_id) != hipSuccess ||
        hipStreamCreateWithFlags(&txn->stream, hipStreamNonBlocking) != hipSuccess ||
        txn->stream == nullptr) {
        (void)hipGetLastError();
        return TENZZA_ERR_DEVICE;
    }
    if (desc->num_columns <= 16u) {
        for (uint32_t i = 0u; i < desc->num_columns; ++i) {
            if (hipStreamCreateWithFlags(&txn->cols[i].col_stream, hipStreamNonBlocking) !=
                hipSuccess) {
                (void)hipGetLastError();
                txn->cols[i].col_stream = nullptr;
            } else if (hipEventCreateWithFlags(&txn->cols[i].col_sync_ev, hipEventDisableTiming) !=
                       hipSuccess) {
                (void)hipGetLastError();
                txn->cols[i].col_sync_ev = nullptr;
            }
        }
    }
    if ((txn->flags & TENZZA_RG_INGEST_FLAG_ALLOW_EVICT) != 0u) {
        uint64_t est_bytes = 0ULL;
        for (const auto &cs : txn->cols) {
            if (!cs.is_varchar && cs.elem_width > 0u) {
                est_bytes += Align256(static_cast<size_t>(txn->total_rows) * cs.elem_width);
            }
        }
        if (est_bytes > 0ULL) {
            EnsureColdUploadVramHeadroom(static_cast<size_t>(est_bytes));
            EvictStoreForBudgetOutsideLock(static_cast<size_t>(est_bytes));
        }
        txn->headroom_checked = true;
    }

    auto &reg = GetRgIngestRegistry();
    const uint64_t h = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.txns.emplace(h, std::move(txn));
    }
    *ingest_handle_out = h;
    return TENZZA_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_storage_publish_rg_chunk(
    uint64_t ingest_handle,
    const TenzzaStorageRgChunkPublishDesc *chunk) {
    if (ingest_handle == 0ULL || chunk == nullptr ||
        chunk->struct_size != sizeof(TenzzaStorageRgChunkPublishDesc) ||
        chunk->chunk_view == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }

    std::shared_ptr<RgIngestTxn> txn;
    {
        auto &reg = GetRgIngestRegistry();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.txns.find(ingest_handle);
        if (it == reg.txns.end()) return TENZZA_ERR_INVALID_ARG;
        txn = it->second;
    }

    std::shared_ptr<RgIngestTxn> pub_lease;
    size_t col_slot = 0u;
    bool is_varchar = false;
    uint8_t elem_w = 0u;
    bool need_col_alloc = false;
    hipStream_t col_stream = nullptr;
    hipEvent_t col_sync_ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(txn->mu);
        if (txn->closing) return TENZZA_ERR_INVALID_ARG;
        auto cit = txn->col_id_to_slot.find(chunk->col_index);
        if (cit == txn->col_id_to_slot.end()) return TENZZA_ERR_INVALID_ARG;
        col_slot = cit->second;
        const RgIngestColState &cs = txn->cols[col_slot];
        if (chunk->rg_index >= txn->num_row_groups ||
            chunk->dtype != cs.dtype ||
            chunk->row_count == 0ULL ||
            chunk->row_offset > txn->total_rows ||
            chunk->row_count > txn->total_rows - chunk->row_offset ||
            chunk->chunk_view->row_count != chunk->row_count ||
            chunk->chunk_view->dtype != static_cast<int32_t>(cs.dtype) ||
            cs.rg_seen[chunk->rg_index] != 0u) {
            return TENZZA_ERR_INVALID_ARG;
        }
        is_varchar = cs.is_varchar;
        elem_w = cs.elem_width;
        need_col_alloc = (!is_varchar && cs.d_fixed_staged == nullptr);
        col_stream = cs.col_stream;
        col_sync_ev = cs.col_sync_ev;
        ++txn->active_publishes;
        pub_lease = std::shared_ptr<RgIngestTxn>(txn.get(), [txn](RgIngestTxn *) {
            std::lock_guard<std::mutex> lk2(txn->mu);
            if (txn->active_publishes > 0u) --txn->active_publishes;
            if (txn->active_publishes == 0u && txn->closing) txn->cv.notify_all();
        });
    }

    const TenzzaColumnView &v = *chunk->chunk_view;
    const bool allow_evict = (txn->flags & TENZZA_RG_INGEST_FLAG_ALLOW_EVICT) != 0u;
    if (hipSetDevice(txn->device_id) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_ERR_DEVICE;
    }
    hipStream_t eff_stream =
        (chunk->stream != nullptr) ? reinterpret_cast<hipStream_t>(chunk->stream)
                                   : (col_stream != nullptr ? col_stream : txn->stream);
    auto order_after_default_stream = [&]() {
        if (chunk->stream == nullptr && eff_stream != nullptr) {
            if (col_sync_ev != nullptr &&
                hipEventRecord(col_sync_ev, nullptr) == hipSuccess &&
                hipStreamWaitEvent(eff_stream, col_sync_ev, 0u) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
            (void)hipStreamSynchronize(nullptr);
        }
    };
    auto &arb = tenzza::runtime::GetDeviceContext(txn->device_id).Arbitrator();

    if (!is_varchar) {
        if (chunk->storage_kind != TENZZA_STORAGE_FLAT || v.storage_kind != TENZZA_STORAGE_FLAT ||
            v.d_data == nullptr) {
            return TENZZA_ERR_INVALID_ARG;
        }
        const uint64_t copy_bytes = chunk->row_count * static_cast<uint64_t>(elem_w);
        const uint64_t valid_bytes =
            (v.d_valid_bits != nullptr) ? (((chunk->row_count + 63ULL) >> 6u) * 8ULL) : 0ULL;
        if (chunk->row_count > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
            copy_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
            valid_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return TENZZA_ERR_UNSUPPORTED;
        }
        const uint64_t col_total_bytes =
            std::max<uint64_t>(256ULL, Align256(static_cast<size_t>(txn->total_rows) * elem_w));
        const uint64_t alloc_valid =
            (valid_bytes > 0ULL) ? std::max<uint64_t>(256ULL, Align256(static_cast<size_t>(valid_bytes))) : 0ULL;

        void *new_col_buf = nullptr;
        if (need_col_alloc) {
            if (!(allow_evict && txn->headroom_checked) &&
                !CheckStoreBudgetBeforeIngestStage(col_total_bytes + alloc_valid, allow_evict,
                                                   txn->device_id)) {
                return TENZZA_ERR_DEVICE_ALLOC;
            }
            if (!AllocStoreBytesRespectingPolicy(&new_col_buf, static_cast<size_t>(col_total_bytes),
                                                 allow_evict) ||
                new_col_buf == nullptr) {
                return TENZZA_ERR_DEVICE_ALLOC;
            }
        } else if (alloc_valid > 0ULL && !(allow_evict && txn->headroom_checked) &&
                   !CheckStoreBudgetBeforeIngestStage(alloc_valid, allow_evict, txn->device_id)) {
            return TENZZA_ERR_DEVICE_ALLOC;
        }

        void *d_valid_buf = nullptr;
        if (alloc_valid > 0ULL) {
            if (!AllocStoreBytesRespectingPolicy(&d_valid_buf, static_cast<size_t>(alloc_valid),
                                                 allow_evict) ||
                d_valid_buf == nullptr) {
                if (new_col_buf != nullptr) (void)hipFree(new_col_buf);
                return TENZZA_ERR_DEVICE_ALLOC;
            }
        }

        void *col_buf_use = nullptr;
        {
            std::lock_guard<std::mutex> lk(txn->mu);
            RgIngestColState &cs = txn->cols[col_slot];
            if (cs.rg_seen[chunk->rg_index] != 0u) {
                if (new_col_buf != nullptr) (void)hipFree(new_col_buf);
                if (d_valid_buf != nullptr) (void)hipFree(d_valid_buf);
                return TENZZA_ERR_INVALID_ARG;
            }
            if (cs.d_fixed_staged == nullptr && new_col_buf != nullptr) {
                cs.d_fixed_staged = new_col_buf;
                cs.fixed_staged_bytes = col_total_bytes;
                new_col_buf = nullptr;
            }
            col_buf_use = cs.d_fixed_staged;
        }
        if (new_col_buf != nullptr) (void)hipFree(new_col_buf);
        if (col_buf_use == nullptr) {
            if (d_valid_buf != nullptr) (void)hipFree(d_valid_buf);
            return TENZZA_ERR_DEVICE_ALLOC;
        }

        const uint64_t dst_off = chunk->row_offset * static_cast<uint64_t>(elem_w);
        order_after_default_stream();
        bool ok = (hipMemcpyAsync(static_cast<uint8_t *>(col_buf_use) + dst_off, v.d_data,
                                  static_cast<size_t>(copy_bytes), hipMemcpyDeviceToDevice,
                                  eff_stream) == hipSuccess);
        if (ok && d_valid_buf != nullptr) {
            ok = (hipMemcpyAsync(d_valid_buf, v.d_valid_bits, static_cast<size_t>(valid_bytes),
                                 hipMemcpyDeviceToDevice, eff_stream) == hipSuccess);
        }
        if (ok) ok = (hipStreamSynchronize(eff_stream) == hipSuccess);
        if (!ok) {
            (void)hipGetLastError();
            (void)hipStreamSynchronize(eff_stream);
            if (d_valid_buf != nullptr) (void)hipFree(d_valid_buf);
            return TENZZA_ERR_DEVICE;
        }

        std::lock_guard<std::mutex> lk(txn->mu);
        RgIngestColState &cs = txn->cols[col_slot];
        if (cs.rg_seen[chunk->rg_index] != 0u) {
            if (d_valid_buf != nullptr) (void)hipFree(d_valid_buf);
            return TENZZA_ERR_INVALID_ARG;
        }
        cs.rg_seen[chunk->rg_index] = 1u;
        RgIngestChunkMeta meta{};
        meta.rg_index = chunk->rg_index;
        meta.storage_kind = chunk->storage_kind;
        meta.row_offset = chunk->row_offset;
        meta.row_count = chunk->row_count;
        meta.data_bytes = copy_bytes;
        meta.d_valid_staged = d_valid_buf;
        meta.valid_bytes = valid_bytes;
        meta.has_valid = (d_valid_buf != nullptr);
        cs.chunks.push_back(meta);
        return TENZZA_OK;
    }

    // VARCHAR_DICT_TRANSIENT / VARCHAR_DICT_REF staging into TENZZA_MEM_POOL_STORE.
    const bool is_dict = (chunk->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT ||
                          chunk->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if (!is_dict || v.d_dict_codes == nullptr || v.d_offs == nullptr ||
        (v.dict_cardinality > 0u && v.d_lens == nullptr) ||
        (v.byte_count > 0ULL && v.d_data == nullptr)) {
        return TENZZA_ERR_UNSUPPORTED;
    }
    const uint32_t U = v.dict_cardinality;
    const uint64_t codes_b = Align256(static_cast<size_t>(chunk->row_count) * sizeof(uint32_t));
    const uint64_t offs_b = Align256(static_cast<size_t>(U + 1u) * sizeof(uint32_t));
    const uint64_t lens_b = Align256(std::max<size_t>(1u, static_cast<size_t>(U)) * sizeof(uint32_t));
    const uint64_t chars_b = Align256(std::max<size_t>(16u, static_cast<size_t>(v.byte_count)));
    const uint64_t total_vb = codes_b + offs_b + lens_b + chars_b;
    if (!CheckStoreBudgetBeforeIngestStage(total_vb, allow_evict, txn->device_id)) {
        return TENZZA_ERR_DEVICE_ALLOC;
    }
    void *d_vb = nullptr;
    if (arb.Alloc(0ULL, total_vb, TENZZA_MEM_POOL_STORE, &d_vb) != TENZZA_PRIM_OK || d_vb == nullptr) {
        return TENZZA_ERR_DEVICE_ALLOC;
    }
    auto *vp = static_cast<uint8_t *>(d_vb);
    const uint64_t offs_off = codes_b;
    const uint64_t lens_off = offs_off + offs_b;
    const uint64_t chars_off = lens_off + lens_b;
    order_after_default_stream();
    const bool cp_ok =
        (hipMemcpyAsync(vp, v.d_dict_codes, static_cast<size_t>(chunk->row_count) * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice, eff_stream) == hipSuccess) &&
        (hipMemcpyAsync(vp + offs_off, v.d_offs, static_cast<size_t>(U + 1u) * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice, eff_stream) == hipSuccess) &&
        (U == 0u || hipMemcpyAsync(vp + lens_off, v.d_lens, static_cast<size_t>(U) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, eff_stream) == hipSuccess) &&
        (v.byte_count == 0ULL ||
         hipMemcpyAsync(vp + chars_off, v.d_data, static_cast<size_t>(v.byte_count),
                        hipMemcpyDeviceToDevice, eff_stream) == hipSuccess) &&
        (hipStreamSynchronize(eff_stream) == hipSuccess);
    if (!cp_ok) {
        (void)hipGetLastError();
        (void)hipStreamSynchronize(eff_stream);
        (void)arb.Free(0ULL, d_vb);
        return TENZZA_ERR_DEVICE;
    }
    std::lock_guard<std::mutex> lk(txn->mu);
    RgIngestColState &cs = txn->cols[col_slot];
    if (cs.rg_seen[chunk->rg_index] != 0u) {
        (void)arb.Free(0ULL, d_vb);
        return TENZZA_ERR_INVALID_ARG;
    }
    cs.rg_seen[chunk->rg_index] = 1u;
    RgIngestChunkMeta meta{};
    meta.rg_index = chunk->rg_index;
    meta.storage_kind = chunk->storage_kind;
    meta.row_offset = chunk->row_offset;
    meta.row_count = chunk->row_count;
    meta.d_var_staged = d_vb;
    meta.var_staged_bytes = total_vb;
    meta.var_chars_bytes = v.byte_count;
    meta.var_offs_off = offs_off;
    meta.var_lens_off = lens_off;
    meta.var_chars_off = chars_off;
    meta.dict_cardinality = U;
    cs.chunks.push_back(meta);
    return TENZZA_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_storage_commit_rg_ingest(
    uint64_t ingest_handle,
    uint8_t commit_flag,
    TenzzaStorageRgIngestCommitResult *result_out) {
    if (result_out != nullptr) {
        std::memset(result_out, 0, sizeof(*result_out));
        result_out->struct_size = static_cast<uint32_t>(sizeof(*result_out));
    }
    if (ingest_handle == 0ULL || result_out == nullptr) {
        if (result_out != nullptr) result_out->status = TENZZA_ERR_INVALID_ARG;
        return TENZZA_ERR_INVALID_ARG;
    }

    std::shared_ptr<RgIngestTxn> txn;
    {
        auto &reg = GetRgIngestRegistry();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.txns.find(ingest_handle);
        if (it == reg.txns.end()) {
            result_out->status = TENZZA_ERR_INVALID_ARG;
            result_out->resident_bytes_after = Store().UsedBytes();
            return TENZZA_ERR_INVALID_ARG;
        }
        txn = std::move(it->second);
        reg.txns.erase(it);
    }

    std::unique_lock<std::mutex> lk(txn->mu);
    txn->closing = true;
    txn->cv.wait(lk, [&]() { return txn->active_publishes == 0u; });
    if (commit_flag == 0u) {
        txn->FreeAllStaged();
        result_out->committed_rgs = 0ULL;
        result_out->committed_bytes = 0ULL;
        result_out->resident_bytes_after = Store().UsedBytes();
        result_out->status = TENZZA_OK;
        return TENZZA_OK;
    }

    if (hipSetDevice(txn->device_id) != hipSuccess) {
        (void)hipGetLastError();
        txn->FreeAllStaged();
        result_out->resident_bytes_after = Store().UsedBytes();
        result_out->status = TENZZA_ERR_DEVICE;
        return TENZZA_ERR_DEVICE;
    }

    const bool allow_evict = (txn->flags & TENZZA_RG_INGEST_FLAG_ALLOW_EVICT) != 0u;
    std::vector<std::pair<TenzzaColKey, std::shared_ptr<GpuColEntry>>> batch;
    std::vector<uint32_t> committed_col_ids;
    uint64_t total_segs_delta = 0ULL;
    uint64_t committed_rgs = 0ULL;
    uint64_t committed_bytes = 0ULL;

    auto &arb = tenzza::runtime::GetDeviceContext(txn->device_id).Arbitrator();
    for (auto &cs : txn->cols) {
        if (cs.chunks.empty()) continue;
        std::shared_ptr<GpuColEntry> ent;
        uint64_t segs_delta = 0ULL;
        const bool built =
            cs.is_varchar
                ? AssembleVarcharDictFromIngestCol(*txn, cs, allow_evict, txn->stream, ent)
                : AssembleFixedCompFromIngestCol(*txn, cs, allow_evict, txn->stream, ent,
                                                 segs_delta);
        if (!built || !ent) {
            (void)hipGetLastError();
            (void)hipStreamSynchronize(txn->stream);
            txn->FreeAllStaged();
            result_out->resident_bytes_after = Store().UsedBytes();
            result_out->status = TENZZA_ERR_INVALID_ARG;
            return result_out->status;
        }
        if (cs.d_fixed_staged != nullptr) {
            (void)hipStreamSynchronize(txn->stream);
            (void)hipFree(cs.d_fixed_staged);
            cs.d_fixed_staged = nullptr;
            cs.fixed_staged_bytes = 0ULL;
        }
        for (auto &ch : cs.chunks) {
            if (ch.d_valid_staged != nullptr) {
                (void)hipStreamSynchronize(txn->stream);
                (void)hipFree(ch.d_valid_staged);
                ch.d_valid_staged = nullptr;
            }
            if (ch.d_var_staged != nullptr) { (void)arb.Free(0ULL, ch.d_var_staged); ch.d_var_staged = nullptr; }
        }
        committed_rgs = std::max<uint64_t>(committed_rgs, static_cast<uint64_t>(cs.chunks.size()));
        committed_bytes += static_cast<uint64_t>(ent->vram_bytes);
        total_segs_delta += segs_delta;
        committed_col_ids.push_back(cs.col_id);
        batch.emplace_back(TenzzaColKey{txn->table_id, txn->total_rows, cs.col_id, 0u},
                           std::move(ent));
    }

    if (hipStreamSynchronize(txn->stream) != hipSuccess) {
        (void)hipGetLastError();
        txn->FreeAllStaged();
        result_out->resident_bytes_after = Store().UsedBytes();
        result_out->status = TENZZA_ERR_DEVICE;
        return TENZZA_ERR_DEVICE;
    }

    txn->FreeAllStaged();

    if (!batch.empty()) {
        if (allow_evict) {
            TrimIdlePoolsIfStoreWouldEvict(static_cast<size_t>(committed_bytes));
        }
        if (!Store().InsertAtomicBatch(batch, total_segs_delta, allow_evict)) {
            result_out->resident_bytes_after = Store().UsedBytes();
            result_out->status = TENZZA_ERR_DEVICE_ALLOC;
            return TENZZA_ERR_DEVICE_ALLOC;
        }
        if ((txn->flags & TENZZA_RG_INGEST_FLAG_PIN_STORE) != 0u && !committed_col_ids.empty()) {
            (void)Store().SetTablePinned(txn->table_id, committed_col_ids.data(),
                                         static_cast<uint32_t>(committed_col_ids.size()), 1,
                                         nullptr);
        }
        MaybeDrainIdleFastPoolAfterColdUpload();
    }

    result_out->committed_rgs = committed_rgs;
    result_out->committed_bytes = committed_bytes;
    result_out->resident_bytes_after = Store().UsedBytes();
    result_out->status = TENZZA_OK;
    return TENZZA_OK;
}

} // extern "C"
