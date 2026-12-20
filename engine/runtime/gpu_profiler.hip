// SPDX-License-Identifier: Apache-2.0
// Zero-overhead-when-off GpuProfiler with per-device reusable hipEvent_t pooling.
// Portable across NVIDIA CUDA and AMD ROCm HIP (pure-C11 ABI exports).

#include "runtime/gpu_profiler.hpp"
#include "runtime/gpu_compat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza {
namespace runtime {
namespace profiler {

namespace {

int32_t ParseInitialProfilerEnv() noexcept {
    const char *raw = std::getenv("TENZZA_PROFILE");
    if (raw == nullptr || raw[0] == '\0') {
        return 0;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return 1;
    }
    if ((raw[0] == 't' || raw[0] == 'T') &&
        (raw[1] == 'r' || raw[1] == 'R') &&
        (raw[2] == 'u' || raw[2] == 'U') &&
        (raw[3] == 'e' || raw[3] == 'E') && raw[4] == '\0') {
        return 1;
    }
    if ((raw[0] == 'y' || raw[0] == 'Y') &&
        (raw[1] == 'e' || raw[1] == 'E') &&
        (raw[2] == 's' || raw[2] == 'S') && raw[3] == '\0') {
        return 1;
    }
    if ((raw[0] == 'o' || raw[0] == 'O') &&
        (raw[1] == 'n' || raw[1] == 'N') && raw[2] == '\0') {
        return 1;
    }
    return 0;
}

inline hipError_t ProfilerEventCreate(hipEvent_t *ev) {
    return hipEventCreateWithFlags(ev, 0u);
}

inline hipError_t ProfilerEventElapsedTime(float *ms, hipEvent_t start, hipEvent_t end) {
    return hipEventElapsedTime(ms, start, end);
}

constexpr size_t kMaxPooledEventsPerDevice = 4096u;

class ScopedDeviceGuard {
public:
    explicit ScopedDeviceGuard(int32_t target_dev) noexcept : prev_dev_(-1), switched_(false) {
        if (target_dev < 0) {
            return;
        }
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess) {
            prev_dev_ = cur;
            if (cur != target_dev) {
                if (hipSetDevice(target_dev) == hipSuccess) {
                    switched_ = true;
                }
            }
        } else {
            (void)hipSetDevice(target_dev);
        }
    }

    ~ScopedDeviceGuard() noexcept {
        if (switched_ && prev_dev_ >= 0) {
            (void)hipSetDevice(prev_dev_);
        }
    }

    ScopedDeviceGuard(const ScopedDeviceGuard &) = delete;
    ScopedDeviceGuard &operator=(const ScopedDeviceGuard &) = delete;

private:
    int prev_dev_;
    bool switched_;
};

// Reusable per-device hipEvent_t pool (eliminates hipEventCreate/hipEventDestroy churn
// inside active queries while cleanly destroying all events on teardown or disable).
class DeviceEventPool {
public:
    hipEvent_t Acquire(int32_t device_id) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = free_by_device_.find(device_id);
            if (it != free_by_device_.end() && !it->second.empty()) {
                hipEvent_t ev = it->second.back();
                it->second.pop_back();
                return ev;
            }
        }
        ScopedDeviceGuard guard(device_id);
        hipEvent_t ev = nullptr;
        if (ProfilerEventCreate(&ev) != hipSuccess) {
            return nullptr;
        }
        return ev;
    }

    void Release(int32_t device_id, hipEvent_t ev) noexcept {
        if (ev == nullptr) {
            return;
        }
        bool should_destroy = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto &bucket = free_by_device_[device_id];
            if (bucket.size() < kMaxPooledEventsPerDevice) {
                bucket.push_back(ev);
            } else {
                should_destroy = true;
            }
        }
        if (should_destroy) {
            ScopedDeviceGuard guard(device_id);
            (void)hipEventDestroy(ev);
        }
    }

    void DestroyEventDirect(int32_t device_id, hipEvent_t ev) noexcept {
        if (ev == nullptr) {
            return;
        }
        ScopedDeviceGuard guard(device_id);
        (void)hipEventDestroy(ev);
    }

    void DrainAll() noexcept {
        std::unordered_map<int32_t, std::vector<hipEvent_t>> drained;
        {
            std::lock_guard<std::mutex> lk(mu_);
            drained.swap(free_by_device_);
        }
        for (auto &kv : drained) {
            if (kv.second.empty()) {
                continue;
            }
            ScopedDeviceGuard guard(kv.first);
            for (hipEvent_t ev : kv.second) {
                if (ev != nullptr) {
                    (void)hipEventDestroy(ev);
                }
            }
        }
    }

private:
    std::mutex mu_;
    std::unordered_map<int32_t, std::vector<hipEvent_t>> free_by_device_;
};

struct ProfilerSpanEntry {
    uint32_t span_id = 0u;
    uint32_t node_id = 0u;
    int32_t kind = TENZZA_PROF_SPAN_KERNEL;
    int32_t device_id = 0;
    bool uses_gpu_events = true;
    bool started = false;
    bool ended = false;
    bool resolved = false;
    hipEvent_t start_ev = nullptr;
    hipEvent_t end_ev = nullptr;
    std::chrono::steady_clock::time_point host_start{};
    double host_elapsed_ms = 0.0;
};

struct ProfilerSession {
    std::mutex mu;
    bool ended = false;
    uint32_t next_span_id = 1u;
    std::vector<TenzzaProfilerNodeRecord> nodes;
    std::unordered_map<uint32_t, size_t> node_id_to_idx;
    std::vector<ProfilerSpanEntry> spans;
};

struct ProfilerRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<ProfilerSession>> sessions;
    DeviceEventPool event_pool;
};

ProfilerRegistry &GetRegistry() {
    static ProfilerRegistry *reg = new ProfilerRegistry();
    return *reg;
}

bool IsGpuEventSpanKind(int32_t kind) noexcept {
    return kind == TENZZA_PROF_SPAN_KERNEL || kind == TENZZA_PROF_SPAN_H2D ||
           kind == TENZZA_PROF_SPAN_D2H;
}

void SanitizeNodeRecordStrings(TenzzaProfilerNodeRecord &rec) noexcept {
    rec.op_name[sizeof(rec.op_name) - 1u] = '\0';
    rec.chosen_variant[sizeof(rec.chosen_variant) - 1u] = '\0';
    rec.fallback_or_miss_reason[sizeof(rec.fallback_or_miss_reason) - 1u] = '\0';
}

TenzzaProfilerNodeRecord &FindOrCreateNodeLocked(ProfilerSession &sess, uint32_t node_id) {
    auto it = sess.node_id_to_idx.find(node_id);
    if (it != sess.node_id_to_idx.end()) {
        return sess.nodes[it->second];
    }
    const size_t idx = sess.nodes.size();
    TenzzaProfilerNodeRecord rec;
    std::memset(&rec, 0, sizeof(rec));
    rec.node_id = node_id;
    sess.nodes.push_back(rec);
    sess.node_id_to_idx[node_id] = idx;
    return sess.nodes[idx];
}

void AccumulateSpanIntoNodeLocked(ProfilerSession &sess, uint32_t node_id, int32_t kind,
                                  double ms) {
    if (ms < 0.0) {
        ms = 0.0;
    }
    TenzzaProfilerNodeRecord &rec = FindOrCreateNodeLocked(sess, node_id);
    switch (kind) {
    case TENZZA_PROF_SPAN_KERNEL:
        rec.gpu_kernel_ms += ms;
        break;
    case TENZZA_PROF_SPAN_H2D:
        rec.h2d_ms += ms;
        break;
    case TENZZA_PROF_SPAN_D2H:
        rec.d2h_ms += ms;
        break;
    case TENZZA_PROF_SPAN_ALLOC:
        rec.alloc_ms += ms;
        break;
    case TENZZA_PROF_SPAN_SYNC:
        rec.sync_wait_ms += ms;
        break;
    default:
        break;
    }
}

void ReleaseSessionEventsLocked(ProfilerSession &sess, DeviceEventPool &pool,
                                bool destroy_incomplete) noexcept {
    for (ProfilerSpanEntry &sp : sess.spans) {
        if (sp.start_ev != nullptr) {
            if (destroy_incomplete && (!sp.started || !sp.ended)) {
                pool.DestroyEventDirect(sp.device_id, sp.start_ev);
            } else {
                pool.Release(sp.device_id, sp.start_ev);
            }
            sp.start_ev = nullptr;
        }
        if (sp.end_ev != nullptr) {
            if (destroy_incomplete && (!sp.started || !sp.ended)) {
                pool.DestroyEventDirect(sp.device_id, sp.end_ev);
            } else {
                pool.Release(sp.device_id, sp.end_ev);
            }
            sp.end_ev = nullptr;
        }
    }
}

std::shared_ptr<ProfilerSession> LookupSession(uint64_t profile_handle) {
    ProfilerRegistry &reg = GetRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.sessions.find(profile_handle);
    if (it == reg.sessions.end()) {
        return nullptr;
    }
    return it->second;
}

} // namespace

std::atomic<int32_t> g_profiler_enabled{ParseInitialProfilerEnv()};

} // namespace profiler
} // namespace runtime
} // namespace tenzza

extern "C" {

int32_t tenzza_profiler_set_enabled(int32_t enabled) {
    using namespace tenzza::runtime::profiler;
    const int32_t next_val = (enabled != 0) ? 1 : 0;
    g_profiler_enabled.store(next_val, std::memory_order_relaxed);
    if (next_val == 0) {
        ProfilerRegistry &reg = GetRegistry();
        bool no_active = false;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            no_active = reg.sessions.empty();
        }
        if (no_active) {
            reg.event_pool.DrainAll();
        }
    }
    return TENZZA_OK;
}

int32_t tenzza_profiler_is_enabled(void) {
    using namespace tenzza::runtime::profiler;
    return (g_profiler_enabled.load(std::memory_order_relaxed) != 0) ? 1 : 0;
}

int32_t tenzza_profiler_begin_query(uint64_t *profile_handle_out) {
    using namespace tenzza::runtime::profiler;
    if (profile_handle_out == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }
    if (g_profiler_enabled.load(std::memory_order_relaxed) == 0) {
        *profile_handle_out = 0ULL;
        return TENZZA_OK;
    }
    ProfilerRegistry &reg = GetRegistry();
    uint64_t handle = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    if (handle == 0ULL) {
        handle = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    }
    auto sess = std::make_shared<ProfilerSession>();
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.sessions.emplace(handle, std::move(sess));
    }
    *profile_handle_out = handle;
    return TENZZA_OK;
}

int32_t tenzza_profiler_end_query(uint64_t profile_handle, int32_t device_id) {
    using namespace tenzza::runtime::profiler;
    if (profile_handle == 0ULL) {
        return TENZZA_OK;
    }
    std::shared_ptr<ProfilerSession> sess = LookupSession(profile_handle);
    if (!sess) {
        return TENZZA_ERR_INVALID_ARG;
    }
    ProfilerRegistry &reg = GetRegistry();
    std::lock_guard<std::mutex> lk(sess->mu);
    if (sess->ended) {
        return TENZZA_OK;
    }

    for (ProfilerSpanEntry &sp : sess->spans) {
        if (sp.resolved) {
            continue;
        }
        if (sp.started && sp.ended) {
            if (sp.uses_gpu_events && sp.start_ev != nullptr && sp.end_ev != nullptr) {
                const int32_t eff_dev = (sp.device_id >= 0) ? sp.device_id : device_id;
                ScopedDeviceGuard guard(eff_dev);
                if (hipEventSynchronize(sp.end_ev) == hipSuccess) {
                    float elapsed_ms = 0.0f;
                    if (ProfilerEventElapsedTime(&elapsed_ms, sp.start_ev, sp.end_ev) ==
                            hipSuccess &&
                        elapsed_ms >= 0.0f) {
                        AccumulateSpanIntoNodeLocked(*sess, sp.node_id, sp.kind,
                                                     static_cast<double>(elapsed_ms));
                    }
                }
            } else if (!sp.uses_gpu_events) {
                AccumulateSpanIntoNodeLocked(*sess, sp.node_id, sp.kind, sp.host_elapsed_ms);
            }
        }
        sp.resolved = true;
    }

    ReleaseSessionEventsLocked(*sess, reg.event_pool, true);
    sess->ended = true;
    return TENZZA_OK;
}

int32_t tenzza_profiler_record_node(uint64_t profile_handle,
                                    const TenzzaProfilerNodeRecord *record) {
    using namespace tenzza::runtime::profiler;
    if (g_profiler_enabled.load(std::memory_order_relaxed) == 0) {
        return TENZZA_OK;
    }
    if (profile_handle == 0ULL) {
        return TENZZA_OK;
    }
    if (record == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }
    std::shared_ptr<ProfilerSession> sess = LookupSession(profile_handle);
    if (!sess) {
        return TENZZA_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(sess->mu);
    auto it = sess->node_id_to_idx.find(record->node_id);
    if (it == sess->node_id_to_idx.end()) {
        TenzzaProfilerNodeRecord copy = *record;
        SanitizeNodeRecordStrings(copy);
        const size_t idx = sess->nodes.size();
        sess->nodes.push_back(copy);
        sess->node_id_to_idx[copy.node_id] = idx;
    } else {
        TenzzaProfilerNodeRecord &dst = sess->nodes[it->second];
        dst.parent_node_id = record->parent_node_id;
        if (record->op_name[0] != '\0') {
            std::memcpy(dst.op_name, record->op_name, sizeof(dst.op_name));
        }
        if (record->chosen_variant[0] != '\0') {
            std::memcpy(dst.chosen_variant, record->chosen_variant, sizeof(dst.chosen_variant));
        }
        if (record->fallback_or_miss_reason[0] != '\0') {
            std::memcpy(dst.fallback_or_miss_reason, record->fallback_or_miss_reason,
                        sizeof(dst.fallback_or_miss_reason));
        }
        dst.gpu_kernel_ms += record->gpu_kernel_ms;
        dst.h2d_ms += record->h2d_ms;
        dst.d2h_ms += record->d2h_ms;
        dst.alloc_ms += record->alloc_ms;
        dst.sync_wait_ms += record->sync_wait_ms;
        dst.host_ms += record->host_ms;
        dst.rows_in = record->rows_in;
        dst.rows_out = record->rows_out;
        dst.est_ndv = record->est_ndv;
        dst.actual_ndv = record->actual_ndv;
        dst.peak_scratch_bytes = std::max(dst.peak_scratch_bytes, record->peak_scratch_bytes);
        dst.spill_bytes = std::max(dst.spill_bytes, record->spill_bytes);
        dst.rg_pruned = record->rg_pruned;
        dst.rg_total = record->rg_total;
        SanitizeNodeRecordStrings(dst);
    }
    return TENZZA_OK;
}

int32_t tenzza_profiler_begin_gpu_span(uint64_t profile_handle,
                                       uint32_t node_id,
                                       int32_t kind,
                                       TenzzaStream stream,
                                       uint32_t *span_id_out) {
    using namespace tenzza::runtime::profiler;
    if (g_profiler_enabled.load(std::memory_order_relaxed) == 0) {
        if (span_id_out != nullptr) {
            *span_id_out = 0u;
        }
        return TENZZA_OK;
    }
    if (span_id_out == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }
    if (profile_handle == 0ULL) {
        *span_id_out = 0u;
        return TENZZA_OK;
    }
    if (kind < TENZZA_PROF_SPAN_KERNEL || kind > TENZZA_PROF_SPAN_SYNC) {
        return TENZZA_ERR_INVALID_ARG;
    }
    std::shared_ptr<ProfilerSession> sess = LookupSession(profile_handle);
    if (!sess) {
        return TENZZA_ERR_INVALID_ARG;
    }

    ProfilerRegistry &reg = GetRegistry();
    ProfilerSpanEntry entry;
    entry.node_id = node_id;
    entry.kind = kind;
    entry.uses_gpu_events = IsGpuEventSpanKind(kind);

    if (entry.uses_gpu_events) {
        int cur_dev = 0;
        if (hipGetDevice(&cur_dev) != hipSuccess) {
            cur_dev = 0;
        }
        entry.device_id = cur_dev;
        entry.start_ev = reg.event_pool.Acquire(cur_dev);
        entry.end_ev = reg.event_pool.Acquire(cur_dev);
        if (entry.start_ev == nullptr || entry.end_ev == nullptr) {
            reg.event_pool.Release(cur_dev, entry.start_ev);
            reg.event_pool.Release(cur_dev, entry.end_ev);
            return TENZZA_ERR_DEVICE_ALLOC;
        }
        const hipError_t rc =
            hipEventRecord(entry.start_ev, static_cast<hipStream_t>(stream));
        if (rc != hipSuccess) {
            reg.event_pool.DestroyEventDirect(cur_dev, entry.start_ev);
            reg.event_pool.Release(cur_dev, entry.end_ev);
            return TENZZA_ERR_KERNEL_LAUNCH;
        }
        entry.started = true;
    } else {
        entry.host_start = std::chrono::steady_clock::now();
        entry.started = true;
    }

    std::lock_guard<std::mutex> lk(sess->mu);
    if (sess->ended) {
        if (entry.start_ev != nullptr) {
            reg.event_pool.Release(entry.device_id, entry.start_ev);
        }
        if (entry.end_ev != nullptr) {
            reg.event_pool.Release(entry.device_id, entry.end_ev);
        }
        *span_id_out = 0u;
        return TENZZA_OK;
    }
    const uint32_t sid = sess->next_span_id++;
    entry.span_id = sid;
    sess->spans.push_back(entry);
    *span_id_out = sid;
    return TENZZA_OK;
}

int32_t tenzza_profiler_end_gpu_span(uint64_t profile_handle,
                                     uint32_t span_id,
                                     TenzzaStream stream) {
    using namespace tenzza::runtime::profiler;
    if (g_profiler_enabled.load(std::memory_order_relaxed) == 0) {
        return TENZZA_OK;
    }
    if (profile_handle == 0ULL || span_id == 0u) {
        return TENZZA_OK;
    }
    std::shared_ptr<ProfilerSession> sess = LookupSession(profile_handle);
    if (!sess) {
        return TENZZA_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(sess->mu);
    if (sess->ended) {
        return TENZZA_OK;
    }
    if (span_id > sess->spans.size()) {
        return TENZZA_ERR_INVALID_ARG;
    }
    ProfilerSpanEntry &sp = sess->spans[span_id - 1u];
    if (sp.span_id != span_id || !sp.started || sp.ended) {
        return TENZZA_ERR_INVALID_ARG;
    }

    if (sp.uses_gpu_events && sp.end_ev != nullptr) {
        ScopedDeviceGuard guard(sp.device_id);
        const hipError_t rc = hipEventRecord(sp.end_ev, static_cast<hipStream_t>(stream));
        if (rc != hipSuccess) {
            return TENZZA_ERR_KERNEL_LAUNCH;
        }
        sp.ended = true;
    } else if (!sp.uses_gpu_events) {
        const auto now = std::chrono::steady_clock::now();
        sp.host_elapsed_ms =
            std::chrono::duration<double, std::milli>(now - sp.host_start).count();
        sp.ended = true;
    }
    return TENZZA_OK;
}

int32_t tenzza_profiler_get_nodes(uint64_t profile_handle,
                                  TenzzaProfilerNodeRecord *out_nodes,
                                  uint32_t max_nodes,
                                  uint32_t *out_count) {
    using namespace tenzza::runtime::profiler;
    if (out_count == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }
    if (profile_handle == 0ULL) {
        *out_count = 0u;
        return TENZZA_OK;
    }
    std::shared_ptr<ProfilerSession> sess = LookupSession(profile_handle);
    if (!sess) {
        *out_count = 0u;
        return TENZZA_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(sess->mu);
    const uint32_t total = static_cast<uint32_t>(sess->nodes.size());
    *out_count = total;
    if (out_nodes != nullptr && max_nodes > 0u) {
        const uint32_t to_copy = std::min(total, max_nodes);
        if (to_copy > 0u) {
            std::memcpy(out_nodes, sess->nodes.data(),
                        static_cast<size_t>(to_copy) * sizeof(TenzzaProfilerNodeRecord));
        }
    }
    return TENZZA_OK;
}

int32_t tenzza_profiler_destroy(uint64_t profile_handle) {
    using namespace tenzza::runtime::profiler;
    if (profile_handle == 0ULL) {
        return TENZZA_OK;
    }
    ProfilerRegistry &reg = GetRegistry();
    std::shared_ptr<ProfilerSession> sess;
    bool now_empty = false;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.sessions.find(profile_handle);
        if (it == reg.sessions.end()) {
            return TENZZA_OK;
        }
        sess = std::move(it->second);
        reg.sessions.erase(it);
        now_empty = reg.sessions.empty();
    }
    if (sess) {
        std::lock_guard<std::mutex> lk(sess->mu);
        ReleaseSessionEventsLocked(*sess, reg.event_pool, true);
        sess->spans.clear();
        sess->nodes.clear();
        sess->node_id_to_idx.clear();
        sess->ended = true;
    }
    if (now_empty && g_profiler_enabled.load(std::memory_order_relaxed) == 0) {
        reg.event_pool.DrainAll();
    }
    return TENZZA_OK;
}

} // extern "C"
