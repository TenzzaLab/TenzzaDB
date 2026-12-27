// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once
#include <cstdint>

namespace tenzza {
namespace common {
namespace hash {
// Continuation of a wide, left-associated DuckDB tuple hash. The previous
// result is already hashed and must only occur as the first U64 argument.
constexpr uint8_t kTupleHashPrefix = 7u;
constexpr uint32_t kTupleHashInputs = 32u;
} // namespace hash
} // namespace common
} // namespace tenzza
