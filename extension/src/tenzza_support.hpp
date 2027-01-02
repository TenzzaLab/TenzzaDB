// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/common.hpp"

namespace duckdb {
namespace tenzza {

enum class TenzzaSupportCode : uint8_t {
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
    NO_GPU_DEVICE,
    ENGINE_NOT_INSTALLED,
    ENGINE_DOWNLOAD_FAILED,
    ENGINE_ABI_MISMATCH,
    DRIVER_UNSUPPORTED,
    EXECUTION_NOT_WIRED,
    MEMORY_ADMISSION_REJECTED,
};

struct TenzzaSupportDecision {
    TenzzaSupportDecision();
    TenzzaSupportDecision(bool supported_p, TenzzaSupportCode code_p, string message_p,
                          string plan_path_p = string());

    bool supported;
    TenzzaSupportCode code;
    string message;
    string plan_path;
};

const char *TenzzaSupportCodeName(TenzzaSupportCode code);

} // namespace tenzza
} // namespace duckdb
