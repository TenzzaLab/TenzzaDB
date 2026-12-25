// SPDX-License-Identifier: Apache-2.0
// SQL table functions `tenzza_pin` and `tenzza_unpin` for explicit GPU VRAM residency pinning
// (strict -std=c++11).
#pragma once

#include "duckdb/main/connection.hpp"

namespace duckdb {
namespace tenzza {

void RegisterTenzzaPinFunctions(const Connection &connection);

} // namespace tenzza
} // namespace duckdb
