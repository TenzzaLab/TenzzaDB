// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Pure `.tzdb` store column resolution, selected column GPU materialization,
// and filter/predicate encoding & cost-ordered classification helpers.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12);
// ZERO executor runtime state dependencies.
#pragma once

#include "abi/column_bridge.hpp"
#include "plan/exec_ir.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_scan_helpers.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/storage/storage_index.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {

class ClientContext;

namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

typedef std::function<DeviceColumn(const DeviceColumn &, const LogicalType &)> StoreCastColumnFn;

std::vector<TzdbGpuColSpec> ToTzdbColSpecs(const std::vector<StoreColSpec> &specs);

DeviceColumn BuildStoreRowIdColumnOnGpuStorage(int32_t device_id,
                                               const DeviceBuffer *d_ids_opt,
                                               uint64_t out_rows,
                                               const StoreCastColumnFn &cast_col_fn,
                                               uint64_t *kernel_launches_out = nullptr);

bool ResolveStoreColSpecStorage(const StoreScanSource &src, const ColumnIndex &ci,
                                StoreColSpec &out);

bool ResolveStoreColByPrimaryIdxStorage(const StoreScanSource &src, idx_t primary_idx,
                                        StoreColSpec &out);

bool ShouldSelectiveFetchColdTzdbColForSource(const StoreScanSource &src, const StoreColSpec &sp,
                                              uint64_t surviving_rows,
                                              uint64_t running_resident_bytes,
                                              uint64_t budget_bytes,
                                              uint64_t &est_col_bytes_out);

bool MaterializeSelectedStoreColsOnGpuStorage(
    ClientContext &client, int32_t device_id, const StoreScanSource &src,
    const std::vector<StoreColSpec> &out_specs, const int32_t *d_row_ids_or_null,
    uint64_t out_rows, std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
    std::vector<DeviceColumn> &cols_out, const DeviceBuffer *d_row_ids_buf_or_null,
    const StoreCastColumnFn &cast_col_fn, uint64_t *kernel_launches_out = nullptr);

void PruneTautologicalTzdbPredsStore(const TzdbTableHandle &tz,
                                     const std::vector<StoreColSpec> &col_specs,
                                     const vector<ColumnBinding> &col_bindings,
                                     vector<unique_ptr<Expression>> &preds_io);

bool ResolveScanOutputSpecsStorage(const StoreScanSource &src, const ExecNode &scan_node,
                                   std::vector<StoreColSpec> &scan_out_specs);

#endif // TENZZA_PACKED_VARCHAR_130

// Pure string-pattern, encoding-hint, fixed/varchar predicate classification,
// masked-table view builder, and cost-ordered predicate ranking helpers.
struct CostOrderedPred {
    int hw_cost_x10, tier, sub_rank;
    uint64_t est_bytes;
    size_t orig_idx, seg_id;
    bool touches_varchar, has_compressed_varchar, may_throw;
    const Expression *expr;
    std::vector<size_t> ref_slots;

    CostOrderedPred()
        : hw_cost_x10(12),
          tier(2),
          sub_rank(0),
          est_bytes(0ULL),
          orig_idx(0u),
          seg_id(0u),
          touches_varchar(false),
          has_compressed_varchar(false),
          may_throw(false),
          expr(nullptr) {}
};

bool IsPositiveStringPatternFnStorage(const std::string &name);
bool IsNegatedStringPatternFnStorage(const std::string &name);
bool ExprHasRegexOrUnicodeCaseOrIlikeStorage(const Expression &expr);

const std::vector<uint8_t> *GetFilterColEncHintsCurrentStorage();
const std::vector<uint8_t> *SwapFilterColEncHintsTlsStorage(const std::vector<uint8_t> *next);

uint8_t ResolveFilterSlotEncodingStorage(size_t slot, const DeviceTable &input,
                                         const std::vector<uint64_t> &col_est_bytes);

bool IsLowCardFlagTypeIdStorage(LogicalTypeId tid);
bool IsTrivialFlagScalarConstStorage(const Expression &expr);
bool IsNonNullBoundConstStorage(const Expression &expr);
bool IsLosslessWideningCastStorage(const LogicalType &src, const LogicalType &dst,
                                   bool int_only = false);
bool ExprTouchesVarcharTypeStorage(const Expression &expr);
void ClassifyFixedPredTierAndRankStorage(const Expression &expr, bool require_safe_widening,
                                         int &tier_out, int &sub_rank_out);
DeviceTable MakeMaskedTableViewOnGpuStorage(const DeviceTable &input, DeviceColumn &bool_mask,
                                            int32_t device_id);

CostOrderedPred ClassifyCostOrderedPredStorage(const Expression &expr, size_t orig_idx,
                                               bool may_throw, const DeviceTable &input,
                                               const std::vector<uint64_t> &col_est_bytes,
                                               const std::vector<size_t> &ref_slots);

void AssignSegmentsAndSortCostOrderedPredsStorage(std::vector<CostOrderedPred> &ranked);

} // namespace tenzza
} // namespace duckdb
