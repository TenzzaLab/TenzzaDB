// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/common.hpp"

namespace duckdb {
namespace tqex {

enum class TqexSupportCode : uint8_t {
    NOT_EVALUATED,
    SUPPORTED,
    MODE_DUCKDB,
    NATIVE_PLAN_UNAVAILABLE,
    UNSUPPORTED_LOGICAL_OPERATOR,
    UNSUPPORTED_EXPRESSION,
    UNSUPPORTED_TYPE,
    NATIVE_OPERATOR_UNAVAILABLE,
    GPU_IMPLEMENTATION_UNAVAILABLE,
    BACKEND_UNAVAILABLE,
    EXECUTION_NOT_WIRED,
    MEMORY_ADMISSION_REJECTED,
};

struct TqexSupportDecision {
    TqexSupportDecision();
    TqexSupportDecision(bool supported_p, TqexSupportCode code_p, string message_p,
                        string plan_path_p = string());

    bool supported;
    TqexSupportCode code;
    string message;
    string plan_path;
};

const char *TqexSupportCodeName(TqexSupportCode code);

} // namespace tqex
} // namespace duckdb
