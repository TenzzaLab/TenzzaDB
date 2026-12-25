// SPDX-License-Identifier: Apache-2.0
// Thread-safe resident GPU fixed-width column loader (TENZZA_COL_FIXED_COMP +
// TENZZA_COL_FIXED) for leaf multi-aggregate & Top-N subtrees.
// Schema-agnostic, strict -std=c++11; ZERO executor/ or planner/ includes (SC-12).
#pragma once

#include "plan/exec_ir.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"

#include <cstdint>

namespace duckdb {

class ClientContext;
class DuckTableEntry;

namespace tenzza {
namespace subtree_multi_agg_detail {

inline int32_t SignedUploadWidthBytes(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::UTINYINT: return 2; // UTINYINT widened losslessly to int16_t
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::USMALLINT: return 4; // USMALLINT widened losslessly to int32_t
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::UINTEGER: return 8; // UINTEGER widened losslessly to int64_t
    default: return 0;
    }
}

inline bool IsResidentFixedLayout(int32_t layout) {
    return layout == TENZZA_COL_FIXED_COMP ||
           layout == TENZZA_COL_FIXED;
}

// Checkpointed read-only DuckDB storage eligibility & bit-exact resident table hash.
bool IsReadOnlyCheckpointedTableForSubtree(ClientContext &ctx, DuckTableEntry &dt);
uint64_t ComputeSubtreeGpuTableHash(DuckTableEntry &dt);

// Ensures every required fixed column in `cols` is resident in VRAM (via `.tzdb`
// compressed decode, persistent DuckDB segment reader, or parallel DuckDB scan).
bool EnsureSubtreeColumnsLoaded(ClientContext &ctx, DuckTableEntry &dt,
                                const vector<SubtreeMultiAggColRef> &cols,
                                const TenzzaColumnStoreAPI *store);

} // namespace subtree_multi_agg_detail
} // namespace tenzza
} // namespace duckdb
