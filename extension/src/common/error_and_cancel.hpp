// SPDX-License-Identifier: Apache-2.0
// Pure leaf error types, plan-invariant violation helper, host-scalar assertion
// probe, and context-interruption check (strict -std=c++11).
// ZERO includes of plan/, optimizer/, planner/, executor/, storage/, or abi/.
#pragma once

#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>

namespace duckdb {
namespace tenzza {

class GpuVramBudgetExceeded : public OutOfMemoryException {
public:
    GpuVramBudgetExceeded(uint64_t required_bytes_p,
                          uint64_t budget_bytes_p,
                          const std::string &context_msg = std::string())
        : OutOfMemoryException(FormatMessage(required_bytes_p, budget_bytes_p, context_msg)),
          required_bytes_(required_bytes_p),
          budget_bytes_(budget_bytes_p) {}

    uint64_t RequiredBytes() const {
        return required_bytes_;
    }

    uint64_t BudgetBytes() const {
        return budget_bytes_;
    }

private:
    static std::string FormatMessage(uint64_t required_bytes_p,
                                     uint64_t budget_bytes_p,
                                     const std::string &context_msg) {
        std::string msg = "GPU VRAM budget exceeded: required=" +
                          std::to_string(required_bytes_p) +
                          " bytes, budget=" +
                          std::to_string(budget_bytes_p) +
                          " bytes";
        if (!context_msg.empty()) {
            msg += " (" + context_msg + ")";
        }
        return msg;
    }

    uint64_t required_bytes_;
    uint64_t budget_bytes_;
};

inline void ThrowPlanInvariantViolation(const char *pass_kind,
                                        const std::string &rule_name,
                                        const std::string &detail) {
    throw InternalException("[%s] rule=%s: %s",
                            pass_kind != nullptr ? pass_kind : "unknown",
                            rule_name,
                            detail);
}

inline bool IsAssertZeroUnexpectedHostScalarEnabled() {
    const char *env = std::getenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

inline void ThrowIfContextInterrupted(const ClientContext &ctx) {
    if (ctx.interrupted) {
        throw InterruptException();
    }
}

} // namespace tenzza
} // namespace duckdb
