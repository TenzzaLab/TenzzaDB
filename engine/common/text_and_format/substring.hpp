// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common/port/gpu_qualifiers.hpp"
#include <cstdint>

namespace tenzza::common::text {

// DuckDB's statistics-specialized SubstringASCII clamps the cursor before
// moving it backward or forward. Leave invalid offsets for the range check.
TENZZA_HD TENZZA_FORCEINLINE int64_t ClampAsciiCursor(uint32_t bytes, int64_t offset, int64_t length) {
    if (offset < -4294967296LL || offset > 4294967295LL) return offset;
    const int64_t size = bytes;
    if (offset < -size) return 1;
    if (offset > size && length < 0) return size + 1;
    return offset;
}

} // namespace tenzza::common::text
