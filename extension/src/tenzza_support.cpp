// SPDX-License-Identifier: Apache-2.0
#include "tenzza_support.hpp"

namespace duckdb {
namespace tenzza {

TenzzaSupportDecision::TenzzaSupportDecision()
    : supported(false), code(TenzzaSupportCode::NOT_EVALUATED) {
}

TenzzaSupportDecision::TenzzaSupportDecision(bool supported_p, TenzzaSupportCode code_p,
                                             string message_p, string plan_path_p)
    : supported(supported_p), code(code_p), message(std::move(message_p)),
      plan_path(std::move(plan_path_p)) {
}

const char *TenzzaSupportCodeName(TenzzaSupportCode code) {
    switch (code) {
    case TenzzaSupportCode::NOT_EVALUATED:
        return "NOT_EVALUATED";
    case TenzzaSupportCode::SUPPORTED:
        return "SUPPORTED";
    case TenzzaSupportCode::MODE_DUCKDB:
        return "MODE_DUCKDB";
    case TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE:
        return "NATIVE_PLAN_UNAVAILABLE";
    case TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR:
        return "UNSUPPORTED_LOGICAL_OPERATOR";
    case TenzzaSupportCode::UNSUPPORTED_EXPRESSION:
        return "UNSUPPORTED_EXPRESSION";
    case TenzzaSupportCode::UNSUPPORTED_TYPE:
        return "UNSUPPORTED_TYPE";
    case TenzzaSupportCode::NATIVE_OPERATOR_UNAVAILABLE:
        return "NATIVE_OPERATOR_UNAVAILABLE";
    case TenzzaSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE:
        return "GPU_IMPLEMENTATION_UNAVAILABLE";
    case TenzzaSupportCode::BACKEND_UNAVAILABLE:
        return "BACKEND_UNAVAILABLE";
    case TenzzaSupportCode::NO_GPU_DEVICE:
        return "NO_GPU_DEVICE";
    case TenzzaSupportCode::ENGINE_NOT_INSTALLED:
        return "ENGINE_NOT_INSTALLED";
    case TenzzaSupportCode::ENGINE_DOWNLOAD_FAILED:
        return "ENGINE_DOWNLOAD_FAILED";
    case TenzzaSupportCode::ENGINE_ABI_MISMATCH:
        return "ENGINE_ABI_MISMATCH";
    case TenzzaSupportCode::DRIVER_UNSUPPORTED:
        return "DRIVER_UNSUPPORTED";
    case TenzzaSupportCode::EXECUTION_NOT_WIRED:
        return "EXECUTION_NOT_WIRED";
    case TenzzaSupportCode::MEMORY_ADMISSION_REJECTED:
        return "MEMORY_ADMISSION_REJECTED";
    }
    throw InternalException("unknown Tenzza support code");
}

} // namespace tenzza
} // namespace duckdb
