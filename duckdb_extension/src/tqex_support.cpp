// SPDX-License-Identifier: Apache-2.0
#include "tqex_support.hpp"

namespace duckdb {
namespace tqex {

TqexSupportDecision::TqexSupportDecision()
    : supported(false), code(TqexSupportCode::NOT_EVALUATED) {
}

TqexSupportDecision::TqexSupportDecision(bool supported_p, TqexSupportCode code_p,
                                         string message_p, string plan_path_p)
    : supported(supported_p), code(code_p), message(std::move(message_p)),
      plan_path(std::move(plan_path_p)) {
}

const char *TqexSupportCodeName(TqexSupportCode code) {
    switch (code) {
    case TqexSupportCode::NOT_EVALUATED:
        return "NOT_EVALUATED";
    case TqexSupportCode::SUPPORTED:
        return "SUPPORTED";
    case TqexSupportCode::MODE_DUCKDB:
        return "MODE_DUCKDB";
    case TqexSupportCode::NATIVE_PLAN_UNAVAILABLE:
        return "NATIVE_PLAN_UNAVAILABLE";
    case TqexSupportCode::UNSUPPORTED_LOGICAL_OPERATOR:
        return "UNSUPPORTED_LOGICAL_OPERATOR";
    case TqexSupportCode::UNSUPPORTED_EXPRESSION:
        return "UNSUPPORTED_EXPRESSION";
    case TqexSupportCode::UNSUPPORTED_TYPE:
        return "UNSUPPORTED_TYPE";
    case TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE:
        return "NATIVE_OPERATOR_UNAVAILABLE";
    case TqexSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE:
        return "GPU_IMPLEMENTATION_UNAVAILABLE";
    case TqexSupportCode::BACKEND_UNAVAILABLE:
        return "BACKEND_UNAVAILABLE";
    case TqexSupportCode::EXECUTION_NOT_WIRED:
        return "EXECUTION_NOT_WIRED";
    case TqexSupportCode::MEMORY_ADMISSION_REJECTED:
        return "MEMORY_ADMISSION_REJECTED";
    }
    throw InternalException("unknown TQEX support code");
}

} // namespace tqex
} // namespace duckdb
