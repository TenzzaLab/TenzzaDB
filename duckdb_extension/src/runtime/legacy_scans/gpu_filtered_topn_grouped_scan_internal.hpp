// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers across resident GPU filtered Top-N and selective grouped scan TUs.
#pragma once

#include "runtime/legacy_scans/legacy_scan_decl.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

// ============================================================================
// Unified Fail-Closed Predicate Extraction (table_filters + filter_clauses + string_filters)
// ============================================================================
struct GpuFiltTopNPredItem {
    idx_t scan_slot;
    int32_t op;       // tqex_gpu_store::ResPredOp
    int32_t in_count; // 1..8
    int64_t vals[8];
};

struct GpuFiltTopNPredSet {
    std::vector<GpuFiltTopNPredItem> fixed_preds;
    bool has_nonempty_str;
    idx_t nonempty_str_slot;
    bool has_like;
    idx_t like_slot;
    int32_t like_negate;
    std::vector<uint8_t> like_lit;

    GpuFiltTopNPredSet()
        : has_nonempty_str(false), nonempty_str_slot(DConstants::INVALID_INDEX),
          has_like(false), like_slot(DConstants::INVALID_INDEX), like_negate(0) {}
};

bool GpuFiltTopNTraceEnabled();
bool GpuFiltTopNIsFixedType(const LogicalType &t);
Value GpuFiltTopNFixedValue(const LogicalType &type, int64_t v);
bool GpuFiltTopNIsFullFixedResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                    uint64_t th, uint64_t total_rows, uint32_t cidx);
bool GpuFiltTopNIsFullStrResident(const tqex_gpu_store::GpuColumnStoreAPI *store,
                                  uint64_t th, uint64_t total_rows, uint32_t cidx);
bool GpuFiltTopNShouldUseSparse(uint32_t pruned_rgs, size_t surviving_rgs,
                                uint32_t total_rgs, uint64_t surviving_rows,
                                uint64_t total_rows);
void GpuFiltTopNPruneByStringStats(RowGroupCollection &coll, idx_t str_cidx,
                                   bool require_nonempty, uint32_t positive_like_min_len,
                                   bool is_not_like,
                                   std::vector<tqex::RowGroupInfo> &surviving_inout,
                                   uint64_t &surviving_rows_inout,
                                   uint32_t &extra_pruned_out);
inline void GpuFiltTopNPruneByStringStats(const tqex::RowGroupCollectionView &rg_view,
                                          idx_t str_cidx, bool require_nonempty,
                                          uint32_t positive_like_min_len, bool is_not_like,
                                          std::vector<tqex::RowGroupInfo> &surviving_inout,
                                          uint64_t &surviving_rows_inout,
                                          uint32_t &extra_pruned_out) {
    if (rg_view.IsTzdb()) {
        tqex::RowGroupPruner::PruneSurvivingByTzdbStringStats(
            *rg_view.Tzdb(), str_cidx, require_nonempty, positive_like_min_len, is_not_like,
            surviving_inout, surviving_rows_inout, extra_pruned_out);
        return;
    }
    if (!rg_view.Collection()) {
        extra_pruned_out = 0u;
        return;
    }
    GpuFiltTopNPruneByStringStats(*rg_view.Collection(), str_cidx, require_nonempty,
                                  positive_like_min_len, is_not_like, surviving_inout,
                                  surviving_rows_inout, extra_pruned_out);
}
bool GpuFiltTopNFetchSingleFixedValue(ClientContext &ctx, DuckTableEntry &dt,
                                      StorageIndex col_si, const LogicalType &col_type,
                                      uint32_t row_id, bool &is_null_out,
                                      int64_t &val_out);
void GpuFiltTopNExtractRgIds(const std::vector<tqex::RowGroupInfo> &rgs,
                             std::vector<uint32_t> &out_ids);
bool GpuFiltTopNExtractAllPredicates(const NativePlan &plan, bool allow_like,
                                     size_t max_fixed_preds, GpuFiltTopNPredSet &out);

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
