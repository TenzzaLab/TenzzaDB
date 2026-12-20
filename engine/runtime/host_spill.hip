// SPDX-License-Identifier: Apache-2.0
// Per-device two-tier HostSpillManager implementation & C ABI exports.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#include "runtime/host_spill.hpp"
#include "runtime/device_context.hpp"
#include "runtime/primitives_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace tenzza::runtime {

struct HostSpillManager::SpillEntry {
    uint64_t id = 0ULL;
    uint64_t bytes = 0ULL;
    int32_t device_id = 0;
    uint32_t tier = static_cast<uint32_t>(TENZZA_SPILL_TIER_NONE);
    void *host_ptr = nullptr;
    bool host_is_pinned = false;
    int fd = -1;

    ~SpillEntry() {
        if (host_ptr != nullptr) {
            if (host_is_pinned) {
                (void)hipHostFree(host_ptr);
                (void)hipGetLastError();
            } else {
                std::free(host_ptr);
            }
            host_ptr = nullptr;
        }
#if !defined(_WIN32)
        if (fd >= 0) {
            (void)::close(fd);
            fd = -1;
        }
#endif
    }
};

namespace {

constexpr size_t kNvmeSpillChunkBytes = 4ULL << 20; // 4 MiB chunk staging for NVMe spill I/O

bool ParseEnvOptionalU64(const char *name, uint64_t &out_val) {
    const char *raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char *end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (end == raw || !end || *end != '\0') return false;
    out_val = static_cast<uint64_t>(val);
    return true;
}

uint64_t DetectHostRamBytes() {
#if !defined(_WIN32) && defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0L && page_sz > 0L) {
        const uint64_t upages = static_cast<uint64_t>(pages);
        const uint64_t upage_sz = static_cast<uint64_t>(page_sz);
        if (upages <= std::numeric_limits<uint64_t>::max() / upage_sz) {
            return upages * upage_sz;
        }
    }
#endif
    return 64ULL << 30;
}

struct StageBuffer {
    uint8_t *ptr = nullptr;
    size_t bytes = 0u;
    bool is_pinned = false;

    StageBuffer() = default;
    StageBuffer(const StageBuffer &) = delete;
    StageBuffer &operator=(const StageBuffer &) = delete;

    bool Alloc(size_t want_bytes, bool unified_memory) {
        if (want_bytes == 0u) return true;
        if (!unified_memory) {
            void *p = nullptr;
            if (hipHostMalloc(&p, want_bytes) == hipSuccess && p != nullptr) {
                ptr = static_cast<uint8_t *>(p);
                bytes = want_bytes;
                is_pinned = true;
                return true;
            }
            (void)hipGetLastError();
        }
        void *hp = std::malloc(want_bytes);
        if (!hp) return false;
        ptr = static_cast<uint8_t *>(hp);
        bytes = want_bytes;
        is_pinned = false;
        return true;
    }

    ~StageBuffer() {
        if (ptr != nullptr) {
            if (is_pinned) {
                (void)hipHostFree(ptr);
                (void)hipGetLastError();
            } else {
                std::free(ptr);
            }
            ptr = nullptr;
            bytes = 0u;
        }
    }
};

#if !defined(_WIN32)
bool PwriteAll(int fd, const uint8_t *buf, size_t len, off_t base_off) {
    size_t written = 0u;
    while (written < len) {
        const ssize_t n =
            ::pwrite(fd, buf + written, len - written, base_off + static_cast<off_t>(written));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += static_cast<size_t>(n);
    }
    return true;
}

bool PreadAll(int fd, uint8_t *buf, size_t len, off_t base_off) {
    size_t done = 0u;
    while (done < len) {
        const ssize_t n =
            ::pread(fd, buf + done, len - done, base_off + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false; // Unexpected EOF
        done += static_cast<size_t>(n);
    }
    return true;
}

int OpenUnlinkedSpillFile() {
    const char *dir_env = std::getenv("TENZZA_SPILL_DIR");
    if (!dir_env || dir_env[0] == '\0') {
        dir_env = std::getenv("TMPDIR");
    }
    std::string dir = (dir_env && dir_env[0] != '\0') ? std::string(dir_env) : std::string("/tmp");
    while (dir.size() > 1u && dir.back() == '/') {
        dir.pop_back();
    }
    std::string pattern = dir + "/tenzza_spill_XXXXXX";
    std::vector<char> tmpl(pattern.begin(), pattern.end());
    tmpl.push_back('\0');
    const int fd = ::mkstemp(tmpl.data());
    if (fd < 0) return -1;
    // Unlink immediately so disk space is automatically reclaimed even on abrupt exit.
    (void)::unlink(tmpl.data());
    return fd;
}
#endif

} // namespace

HostSpillManager::HostSpillManager(int32_t device_id, const hw::GpuDeviceProfile &profile)
    : device_id_(device_id), profile_(profile) {}

HostSpillManager::~HostSpillManager() = default;

uint64_t HostSpillManager::PinnedCapBytes() const noexcept {
    uint64_t env_mb = 0ULL;
    if (ParseEnvOptionalU64("TENZZA_HOST_SPILL_MAX_MB", env_mb)) {
        if (env_mb > (std::numeric_limits<uint64_t>::max() >> 20u)) {
            return std::numeric_limits<uint64_t>::max();
        }
        return env_mb << 20u;
    }
    const uint64_t host_ram = DetectHostRamBytes();
    return std::min<uint64_t>(16ULL << 30, host_ram / 4ULL);
}

int32_t HostSpillManager::SpillOut(const void *d_src, uint64_t bytes,
                                   TenzzaSpillHandle *handle_out) {
    using namespace tenzza::runtime::prim_core;
    if (!handle_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    *handle_out =
        TenzzaSpillHandle{0ULL, 0ULL, device_id_, static_cast<uint32_t>(TENZZA_SPILL_TIER_NONE)};
    if (bytes == 0ULL) return TENZZA_PRIM_OK;
    if (!d_src) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    const int32_t dev_rc = ValidateDeviceFast(device_id_, /*ensure_current=*/true);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    const size_t nbytes = static_cast<size_t>(bytes);
    const uint64_t pinned_cap = PinnedCapBytes();
    const bool is_uma = (profile_.unified_memory != 0u);

    bool reserved_pinned = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (pinned_cap > 0ULL && bytes <= pinned_cap && pinned_live_bytes_ <= pinned_cap - bytes) {
            pinned_live_bytes_ += bytes;
            reserved_pinned = true;
        }
    }

    auto release_pinned_reservation = [&]() {
        if (reserved_pinned) {
            std::lock_guard<std::mutex> lk(mu_);
            pinned_live_bytes_ =
                (bytes <= pinned_live_bytes_) ? (pinned_live_bytes_ - bytes) : 0ULL;
            reserved_pinned = false;
        }
    };

    auto entry = std::make_shared<SpillEntry>();
    entry->bytes = bytes;
    entry->device_id = device_id_;

    // Tier 1: Pinned host RAM (or direct coherent host allocation on UMA to avoid pin bounce).
    if (reserved_pinned) {
        void *h_ptr = nullptr;
        bool is_pinned = false;
        if (is_uma) {
            h_ptr = std::malloc(nbytes);
            if (h_ptr != nullptr) {
                is_pinned = false;
            }
        }
        if (h_ptr == nullptr) {
            if (hipHostMalloc(&h_ptr, nbytes) == hipSuccess && h_ptr != nullptr) {
                is_pinned = true;
            } else {
                (void)hipGetLastError();
                h_ptr = nullptr;
            }
        }
        if (h_ptr != nullptr) {
            entry->host_ptr = h_ptr;
            entry->host_is_pinned = is_pinned;
            entry->tier = static_cast<uint32_t>(TENZZA_SPILL_TIER_PINNED_HOST);
            if (HipFail(hipMemcpy(h_ptr, d_src, nbytes, hipMemcpyDeviceToHost)) ||
                HipFail(hipStreamSynchronize(nullptr))) {
                entry.reset();
                release_pinned_reservation();
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        } else {
            // Pinned host allocation failed; release Tier 1 reservation and spill to Tier 2 NVMe.
            release_pinned_reservation();
        }
    }

    // Tier 2: Automatic overflow to unlinked temporary NVMe file.
    if (entry->tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_NONE)) {
#if defined(_WIN32)
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
#else
        const int fd = OpenUnlinkedSpillFile();
        if (fd < 0) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        entry->fd = fd;
        entry->tier = static_cast<uint32_t>(TENZZA_SPILL_TIER_NVME_TMP);

        const size_t chunk_cap = std::min<size_t>(nbytes, kNvmeSpillChunkBytes);
        StageBuffer stage;
        if (!stage.Alloc(chunk_cap, is_uma)) {
            entry.reset();
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        const auto *src_u8 = static_cast<const uint8_t *>(d_src);
        for (size_t off = 0u; off < nbytes; off += chunk_cap) {
            const size_t take = std::min<size_t>(chunk_cap, nbytes - off);
            if (HipFail(hipMemcpy(stage.ptr, src_u8 + off, take, hipMemcpyDeviceToHost)) ||
                HipFail(hipStreamSynchronize(nullptr))) {
                entry.reset();
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            if (!PwriteAll(fd, stage.ptr, take, static_cast<off_t>(off))) {
                entry.reset();
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
        }
#endif
    }

    uint64_t assigned_id = 0ULL;
    const uint32_t tier = entry->tier;
    {
        std::lock_guard<std::mutex> lk(mu_);
        assigned_id = next_handle_id_++;
        if (assigned_id == 0ULL) assigned_id = next_handle_id_++;
        entry->id = assigned_id;
        entries_.emplace(assigned_id, std::move(entry));
    }

    const uint64_t new_live =
        live_bytes_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    uint64_t prev_peak = peak_bytes_.load(std::memory_order_relaxed);
    while (new_live > prev_peak &&
           !peak_bytes_.compare_exchange_weak(prev_peak, new_live, std::memory_order_relaxed)) {
    }
    spill_out_bytes_total_.fetch_add(bytes, std::memory_order_relaxed);

    handle_out->id = assigned_id;
    handle_out->bytes = bytes;
    handle_out->device_id = device_id_;
    handle_out->tier = tier;
    return TENZZA_PRIM_OK;
}

int32_t HostSpillManager::SpillIn(const TenzzaSpillHandle &handle, void *d_dst,
                                  int32_t dst_device_id) {
    using namespace tenzza::runtime::prim_core;
    if (handle.bytes == 0ULL && handle.id == 0ULL &&
        handle.tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_NONE)) {
        return ValidateDeviceFast(dst_device_id, /*ensure_current=*/false);
    }
    if (!d_dst || handle.id == 0ULL) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int32_t dev_rc = ValidateDeviceFast(dst_device_id, /*ensure_current=*/true);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    std::shared_ptr<SpillEntry> entry;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(handle.id);
        if (it == entries_.end()) return TENZZA_PRIM_ERR_INVALID_ARG;
        entry = it->second;
    }
    if (!entry || entry->bytes != handle.bytes || entry->tier != handle.tier) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (entry->bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    const size_t nbytes = static_cast<size_t>(entry->bytes);

    if (entry->tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_PINNED_HOST)) {
        if (!entry->host_ptr) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (HipFail(hipMemcpy(d_dst, entry->host_ptr, nbytes, hipMemcpyHostToDevice)) ||
            HipFail(hipStreamSynchronize(nullptr))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    } else if (entry->tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_NVME_TMP)) {
#if defined(_WIN32)
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
#else
        if (entry->fd < 0) return TENZZA_PRIM_ERR_INVALID_ARG;
        const size_t chunk_cap = std::min<size_t>(nbytes, kNvmeSpillChunkBytes);
        StageBuffer stage;
        if (!stage.Alloc(chunk_cap, profile_.unified_memory != 0u)) {
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        auto *dst_u8 = static_cast<uint8_t *>(d_dst);
        for (size_t off = 0u; off < nbytes; off += chunk_cap) {
            const size_t take = std::min<size_t>(chunk_cap, nbytes - off);
            if (!PreadAll(entry->fd, stage.ptr, take, static_cast<off_t>(off))) {
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemcpy(dst_u8 + off, stage.ptr, take, hipMemcpyHostToDevice)) ||
                HipFail(hipStreamSynchronize(nullptr))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        }
#endif
    } else {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    spill_in_bytes_total_.fetch_add(entry->bytes, std::memory_order_relaxed);
    return TENZZA_PRIM_OK;
}

int32_t HostSpillManager::Release(const TenzzaSpillHandle &handle) {
    if (handle.id == 0ULL && handle.bytes == 0ULL &&
        handle.tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_NONE)) {
        return TENZZA_PRIM_OK;
    }
    if (handle.id == 0ULL) return TENZZA_PRIM_ERR_INVALID_ARG;

    std::shared_ptr<SpillEntry> dropped;
    uint64_t freed_bytes = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(handle.id);
        if (it == entries_.end()) return TENZZA_PRIM_ERR_INVALID_ARG;
        dropped = std::move(it->second);
        entries_.erase(it);
        if (dropped) {
            freed_bytes = dropped->bytes;
            if (dropped->tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_PINNED_HOST)) {
                pinned_live_bytes_ = (freed_bytes <= pinned_live_bytes_)
                                         ? (pinned_live_bytes_ - freed_bytes)
                                         : 0ULL;
            }
        }
    }

    // Release pinned host memory / close NVMe temp fd strictly outside mu_.
    dropped.reset();

    if (freed_bytes > 0ULL) {
        uint64_t cur = live_bytes_.load(std::memory_order_relaxed);
        while (cur > 0ULL) {
            const uint64_t next = (cur >= freed_bytes) ? (cur - freed_bytes) : 0ULL;
            if (live_bytes_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
                break;
            }
        }
    }
    return TENZZA_PRIM_OK;
}

} // namespace tenzza::runtime

// ============================================================================
// Pure-C ABI Exports: HostSpillManager (3 symbols)
// ============================================================================

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_host_spill_out(
    const void *d_src, uint64_t bytes, int32_t device_id, TenzzaSpillHandle *handle_out) {
    using namespace tenzza::runtime::prim_core;
    if (!handle_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return tenzza::runtime::GetDeviceContext(device_id).SpillManager().SpillOut(d_src, bytes,
                                                                                handle_out);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_host_spill_in(
    const TenzzaSpillHandle *handle, void *d_dst, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!handle) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int32_t dst_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dst_rc != TENZZA_PRIM_OK) return dst_rc;
    if (handle->id == 0ULL && handle->bytes == 0ULL &&
        handle->tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_NONE)) {
        return TENZZA_PRIM_OK;
    }
    const int32_t owner_rc = ValidateDeviceFast(handle->device_id, /*ensure_current=*/false);
    if (owner_rc != TENZZA_PRIM_OK) return owner_rc;
    return tenzza::runtime::GetDeviceContext(handle->device_id)
        .SpillManager()
        .SpillIn(*handle, d_dst, device_id);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_host_spill_release(
    const TenzzaSpillHandle *handle) {
    using namespace tenzza::runtime::prim_core;
    if (!handle) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (handle->id == 0ULL && handle->bytes == 0ULL &&
        handle->tier == static_cast<uint32_t>(TENZZA_SPILL_TIER_NONE)) {
        return TENZZA_PRIM_OK;
    }
    const int32_t owner_rc = ValidateDeviceFast(handle->device_id, /*ensure_current=*/false);
    if (owner_rc != TENZZA_PRIM_OK) return owner_rc;
    return tenzza::runtime::GetDeviceContext(handle->device_id).SpillManager().Release(*handle);
}
