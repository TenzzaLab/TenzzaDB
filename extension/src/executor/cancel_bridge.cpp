// SPDX-License-Identifier: Apache-2.0
// Thin GPU Cancellation Bridge & VRAM-Aware Admission RAII:
// Single lazy global background watcher mirrors DuckDB ClientContext::interrupted into
// libtenzza_engine CancellationTokens at 500us granularity with ZERO per-query thread spawn
// overhead (<0.2us register/unregister) and 0% CPU usage when idle.
// Strict -std=c++11.

#include "executor/cancel_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "tenzza_primitives_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

typedef int32_t (*CancelTriggerFn)(uint64_t);

struct WatchEntry {
    const ClientContext *client;
    uint64_t token_handle;
    bool triggered;

    WatchEntry(const ClientContext *c, uint64_t h)
        : client(c), token_handle(h), triggered(false) {}
};

// Immortal single background cancel-watcher: sleeps on CV with 0% CPU when no GPU query is
// active, polls active ClientContext::interrupted every 500us when >= 1 GPU query is running.
class GlobalCancelWatcher {
public:
    static GlobalCancelWatcher &Instance() {
        static GlobalCancelWatcher *inst = new GlobalCancelWatcher();
        return *inst;
    }

    void Register(const ClientContext *client, uint64_t token_handle,
                  CancelTriggerFn trigger_fn) {
        if (client == nullptr || token_handle == 0ULL) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (trigger_fn != nullptr) {
            trigger_fn_ = trigger_fn;
        }
        if (!started_) {
            started_ = true;
            std::thread([this]() { WatchLoop(); }).detach();
        }
        const bool was_empty = active_.empty();
        active_.push_back(WatchEntry(client, token_handle));
        if (was_empty) {
            cv_.notify_one();
        }
    }

    void Unregister(uint64_t token_handle) {
        if (token_handle == 0ULL) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0u; i < active_.size(); ++i) {
            if (active_[i].token_handle == token_handle) {
                active_[i] = active_.back();
                active_.pop_back();
                break;
            }
        }
    }

private:
    GlobalCancelWatcher() : started_(false), trigger_fn_(nullptr) {}

    void WatchLoop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            while (active_.empty()) {
                cv_.wait(lk);
            }
            for (size_t i = 0u; i < active_.size(); ++i) {
                WatchEntry &entry = active_[i];
                if (!entry.triggered && entry.client != nullptr &&
                    entry.client->interrupted.load(std::memory_order_relaxed)) {
                    entry.triggered = true;
                    if (trigger_fn_ != nullptr) {
                        (void)trigger_fn_(entry.token_handle);
                    }
                }
            }
            cv_.wait_for(lk, std::chrono::microseconds(500));
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    bool started_;
    CancelTriggerFn trigger_fn_;
    std::vector<WatchEntry> active_;
};

uint32_t ReadAdmissionTimeoutMsEnv() {
    const char *raw = std::getenv("TENZZA_ADMISSION_TIMEOUT_MS");
    if (raw == nullptr || raw[0] == '\0') {
        return 0u;
    }
    char *end = nullptr;
    const unsigned long val = std::strtoul(raw, &end, 10);
    if (end == raw || end == nullptr || *end != '\0') {
        return 0u;
    }
    return static_cast<uint32_t>(val);
}

} // namespace

// ============================================================================
// ScopedGpuCancelBridge
// ============================================================================

ScopedGpuCancelBridge::ScopedGpuCancelBridge(const ClientContext &client, int32_t device_id)
    : client_(client),
      device_id_(device_id),
      token_handle_(0ULL) {
    if (client_.interrupted) {
        throw InterruptException();
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.HasCancelTokenApi()) {
        return;
    }
    uint64_t handle = 0ULL;
    if (papi.cancel_token_create(device_id_, &handle) != TENZZA_PRIM_OK || handle == 0ULL) {
        return;
    }
    token_handle_ = handle;
    (void)papi.cancel_token_bind_thread(token_handle_);
    if (client_.interrupted) {
        (void)papi.cancel_token_trigger(token_handle_);
        (void)papi.cancel_token_bind_thread(0ULL);
        (void)papi.cancel_token_destroy(token_handle_);
        token_handle_ = 0ULL;
        throw InterruptException();
    }
    GlobalCancelWatcher::Instance().Register(&client_, token_handle_, papi.cancel_token_trigger);
}

ScopedGpuCancelBridge::~ScopedGpuCancelBridge() {
    if (token_handle_ != 0ULL) {
        GlobalCancelWatcher::Instance().Unregister(token_handle_);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.cancel_token_bind_thread != nullptr) {
            (void)papi.cancel_token_bind_thread(0ULL);
        }
        if (papi.cancel_token_destroy != nullptr) {
            (void)papi.cancel_token_destroy(token_handle_);
        }
        token_handle_ = 0ULL;
    }
}

void ScopedGpuCancelBridge::CheckOrThrow() const {
    if (client_.interrupted) {
        if (token_handle_ != 0ULL) {
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            if (papi.cancel_token_trigger != nullptr) {
                (void)papi.cancel_token_trigger(token_handle_);
            }
        }
        throw InterruptException();
    }
    if (token_handle_ != 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.cancel_token_is_cancelled != nullptr &&
            papi.cancel_token_is_cancelled(token_handle_) != 0) {
            throw InterruptException();
        }
    }
}

bool ScopedGpuCancelBridge::IsCancelled() const {
    if (client_.interrupted) {
        return true;
    }
    if (token_handle_ != 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.cancel_token_is_cancelled != nullptr &&
            papi.cancel_token_is_cancelled(token_handle_) != 0) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// ScopedGpuAdmission
// ============================================================================

ScopedGpuAdmission::ScopedGpuAdmission(const ClientContext &client,
                                       int32_t device_id,
                                       uint64_t query_id,
                                       uint64_t estimated_vram_bytes,
                                       uint64_t cancel_token_handle,
                                       bool allow_morsel_spill)
    : device_id_(device_id),
      grant_id_(0ULL),
      granted_vram_bytes_(0ULL),
      recommended_morsel_rows_(0ULL),
      lane_(static_cast<uint8_t>(TENZZA_ADMISSION_LANE_FAST)),
      use_morsel_pipeline_(false) {
    if (client.interrupted) {
        throw InterruptException();
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.HasAdmissionApi()) {
        return;
    }
    TenzzaAdmissionRequest req;
    std::memset(&req, 0, sizeof(req));
    req.query_id = query_id;
    req.estimated_vram_bytes = estimated_vram_bytes;
    req.cancel_token_handle = cancel_token_handle;
    req.timeout_ms = ReadAdmissionTimeoutMsEnv();
    req.allow_morsel_spill = allow_morsel_spill ? 1u : 0u;

    TenzzaAdmissionGrant grant;
    std::memset(&grant, 0, sizeof(grant));
    const int32_t rc = papi.admission_acquire(device_id_, &req, &grant);
    if (rc == TENZZA_PRIM_ERR_CANCELLED || client.interrupted) {
        if (grant.grant_id != 0ULL) {
            (void)papi.admission_release(device_id_, grant.grant_id);
        }
        throw InterruptException();
    }
    if (rc == TENZZA_PRIM_ERR_DEVICE_ALLOC) {
        throw OutOfMemoryException(
            "GPU_VRAM_OOM: GpuAdmissionGate rejected or timed out acquiring VRAM quota");
    }
    if (rc != TENZZA_PRIM_OK) {
        return;
    }
    grant_id_ = grant.grant_id;
    granted_vram_bytes_ = grant.granted_vram_bytes;
    recommended_morsel_rows_ = grant.recommended_morsel_rows;
    lane_ = grant.lane;
    use_morsel_pipeline_ = (grant.use_morsel_pipeline != 0u);
}

ScopedGpuAdmission::~ScopedGpuAdmission() {
    if (grant_id_ != 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.admission_release != nullptr) {
            (void)papi.admission_release(device_id_, grant_id_);
        }
        grant_id_ = 0ULL;
    }
}

} // namespace tenzza
} // namespace duckdb
