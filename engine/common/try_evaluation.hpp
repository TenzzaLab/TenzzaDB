// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Expression error diagnostics: MITNAR-1.0, TenzzaLab 2026.
// Internal options for the outermost operation in TRY. E4 uses program.flags
// and the dynamic temporal evaluator uses the same output options as strptime.
#pragma once

#include <cstdint>

namespace tenzza {
namespace try_evaluation {
constexpr std::uint32_t kExprNullOnError = 1u << 3;
// One-based instruction limit for reporting new failures in an E4
// diagnostic pass. The complete program still selects the result register.
constexpr std::uint32_t kExprErrorLimitShift = 8u;
constexpr std::uint32_t kExprErrorLimitMask = 0x7fu;
constexpr std::uint64_t kTemporalNullOnError = 1ULL;
} // namespace try_evaluation
} // namespace tenzza
