// SPDX-License-Identifier: Apache-2.0
#pragma once
// Diagnostic only: attributes one warm execution of a prepared window family.
// Gated by TQEX_PREPARED_WINDOW_PHASE_TRACE=1; when the variable is unset this
// costs one getenv plus one strcmp and never changes an execution result.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace duckdb {
namespace tqex {
class NativePhaseScope {
public:
    explicit NativePhaseScope(const char *phase) : phase_(phase) {
        const auto *value = std::getenv("TQEX_PREPARED_WINDOW_PHASE_TRACE");
        enabled_ = value && std::strcmp(value, "1") == 0;
        if (enabled_) {
            start_ = std::chrono::steady_clock::now();
        }
    }
    ~NativePhaseScope() {
        if (!enabled_) {
            return;
        }
        const auto end = std::chrono::steady_clock::now();
        std::fprintf(stderr,
            "TQEX_PREPARED_WINDOW_PHASE_TRACE phase=%s duration_us=%.1f\n", phase_,
            std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(
                end - start_).count());
    }
    NativePhaseScope(const NativePhaseScope &) = delete;
    NativePhaseScope &operator=(const NativePhaseScope &) = delete;

private:
    const char *phase_;
    bool enabled_ = false;
    std::chrono::steady_clock::time_point start_ {};
};
} // namespace tqex
} // namespace duckdb
