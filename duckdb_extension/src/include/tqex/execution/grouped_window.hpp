// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/vector.hpp"
#include "tqex_grouped_window_c_api.h"

namespace duckdb {
namespace tqex {

struct NativePlan;
class NativeStringDictionaryProgram;
class ResidentCacheLedger;
struct NativeSmallGroupedWindowCache;

struct NativeGroupedWindowShape {
    // Slots are logical runtime sources until execution binds resident slots.
    tqex_multi_key_count_once_spec grouping{};
    vector<tqex_grouped_window_aggregate> aggregates;
    int32_t order_aggregate = -1;
};

bool TryGetGroupedWindowShape(const NativePlan &plan, NativeGroupedWindowShape &shape);
vector<vector<Value>>
ExecuteGroupedWindow(const NativePlan &plan, const NativeGroupedWindowShape &shape,
                     const tqex_batch_state *batch, const vector<int32_t> &slots,
                     const vector<shared_ptr<NativeStringDictionaryProgram>> &dictionaries,
                     ResidentCacheLedger &ledger, shared_ptr<NativeSmallGroupedWindowCache> &cache,
                     bool &graph_replayed);

} // namespace tqex
} // namespace duckdb
