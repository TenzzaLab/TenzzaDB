// SPDX-License-Identifier: Apache-2.0
// Internal options for the outermost operation in TRY. E4 uses program.flags
// and the dynamic temporal evaluator uses the same output options as strptime.
#pragma once

#include <cstdint>

namespace tenzza {
namespace try_evaluation {
constexpr std::uint32_t kExprNullOnError = 1u << 3;
constexpr std::uint64_t kTemporalNullOnError = 1ULL;
} // namespace try_evaluation
} // namespace tenzza
