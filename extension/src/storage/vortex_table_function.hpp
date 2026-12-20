// SPDX-License-Identifier: Apache-2.0
// SQL table function `read_vortex(path)` backed by VortexDirectAdapter.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "duckdb/main/connection.hpp"

namespace duckdb {
namespace tenzza {

void RegisterReadVortexTableFunction(const Connection &connection);

} // namespace tenzza
} // namespace duckdb
