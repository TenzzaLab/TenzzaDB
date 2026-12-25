// SPDX-License-Identifier: Apache-2.0
#ifndef TENZZA_RUNTIME_DUCKDB_SEMANTICS_HPP
#define TENZZA_RUNTIME_DUCKDB_SEMANTICS_HPP

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "runtime/gpu_compat.hpp"
#endif
#include "common/semantics/duckdb_semantics.hpp"

namespace tenzza::runtime::semantics {
using namespace tenzza::common::semantics;
} // namespace tenzza::runtime::semantics

#endif // TENZZA_RUNTIME_DUCKDB_SEMANTICS_HPP
