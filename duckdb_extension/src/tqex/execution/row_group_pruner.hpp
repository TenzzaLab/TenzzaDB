// SPDX-License-Identifier: Apache-2.0
// Zero-patch host-side RowGroup ZoneMap pruner and Top-K RowGroup ordering utility.
// Strict -std=c++11; zero patches to third_party/duckdb; zero data block pins during pruning.
#pragma once

#include "runtime/table_cache_invalidation.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

enum RgPredOp {
    RG_PRED_EQ = 0,
    RG_PRED_NE = 1,
    RG_PRED_LT = 2,
    RG_PRED_LE = 3,
    RG_PRED_GT = 4,
    RG_PRED_GE = 5,
    RG_PRED_IN = 6,
    RG_PRED_IS_NULL = 7,
    RG_PRED_IS_NOT_NULL = 8,
    RG_PRED_UNKNOWN_KEEP = 9
};

struct RgFilterPred {
    idx_t col_primary_idx;
    LogicalType col_type;
    RgPredOp op;
    int64_t val;                  // comparison operand for EQ/NE/LT/LE/GT/GE
    std::vector<int64_t> in_vals; // candidate set for RG_PRED_IN
    bool seed_has_null;           // RG_PRED_IN: keep RGs with CanHaveNull() when seed includes NULL

    RgFilterPred()
        : col_primary_idx(0),
          col_type(LogicalType::INVALID),
          op(RG_PRED_UNKNOWN_KEEP),
          val(0),
          seed_has_null(false) {}
};

struct RowGroupInfo {
    uint32_t rg_idx;
    uint64_t row_start;
    uint32_t row_count;
    bool has_order_minmax;
    bool order_can_have_null;
    int64_t order_min;
    int64_t order_max;

    RowGroupInfo()
        : rg_idx(0u),
          row_start(0ULL),
          row_count(0u),
          has_order_minmax(false),
          order_can_have_null(true),
          order_min(0LL),
          order_max(0LL) {}
};

struct RowGroupPruneResult {
    std::vector<RowGroupInfo> surviving;
    uint32_t total_rgs;
    uint32_t pruned_rgs;
    uint64_t total_rows;
    uint64_t surviving_rows;

    RowGroupPruneResult()
        : total_rgs(0u), pruned_rgs(0u), total_rows(0ULL), surviving_rows(0ULL) {}

    void Clear() {
        surviving.clear();
        total_rgs = 0u;
        pruned_rgs = 0u;
        total_rows = 0ULL;
        surviving_rows = 0ULL;
    }
};

struct TableZoneMapSummary {
    bool valid;
    bool has_minmax;
    bool can_have_null;
    bool can_have_no_null;
    int64_t min_val;
    int64_t max_val;
    uint64_t total_rows;
    uint32_t total_rgs;

    TableZoneMapSummary()
        : valid(false),
          has_minmax(false),
          can_have_null(false),
          can_have_no_null(false),
          min_val(0LL),
          max_val(0LL),
          total_rows(0ULL),
          total_rgs(0u) {}
};

// RAII handle obtaining RowGroupCollection& via a minimal RG-0 TableScanState on filter
// column(s) only, keeping the shared checkpoint lock alive for the duration of pruning/loading.
struct RowGroupCollectionView {
    TableScanState scan_state;
    RowGroupCollection *collection;
    RowGroup *rg0;
    uint64_t total_rows;

    RowGroupCollectionView() : collection(nullptr), rg0(nullptr), total_rows(0ULL) {}
    RowGroupCollectionView(const RowGroupCollectionView &) = delete;
    RowGroupCollectionView &operator=(const RowGroupCollectionView &) = delete;

    static inline bool IsReadOnlyCheckpointed(ClientContext &ctx, DuckTableEntry &dt) {
        return IsTableCleanForGpuResidentCache(ctx, dt);
    }

    // Initializes minimal RG-0 TableScanState using ONLY `filter_col_ids` (or virtual ROW_ID if
    // empty), pinning zero data blocks and obtaining `rg0->GetCollection()`.
    inline bool Init(ClientContext &ctx, DuckTableEntry &dt,
                     const std::vector<StorageIndex> &filter_col_ids,
                     bool require_read_only_checkpointed = true) {
        collection = nullptr;
        rg0 = nullptr;
        total_rows = 0ULL;
        if (require_read_only_checkpointed && !IsReadOnlyCheckpointed(ctx, dt)) {
            return false;
        }
        const uint64_t rows = dt.GetStorage().GetTotalRows();
        if (rows == 0ULL) {
            return false;
        }
        vector<StorageIndex> init_cols;
        if (filter_col_ids.empty()) {
            init_cols.push_back(StorageIndex()); // StorageIndex::IsRowIdColumn() sentinel
        } else {
            init_cols.reserve(filter_col_ids.size());
            std::unordered_set<idx_t> seen;
            for (size_t i = 0; i < filter_col_ids.size(); ++i) {
                if (filter_col_ids[i].IsRowIdColumn()) {
                    continue;
                }
                const idx_t p = filter_col_ids[i].GetPrimaryIndex();
                if (seen.insert(p).second) {
                    init_cols.push_back(filter_col_ids[i]);
                }
            }
            if (init_cols.empty()) {
                init_cols.push_back(StorageIndex());
            }
        }
        auto &tx = DuckTransaction::Get(ctx, dt.catalog);
        dt.GetStorage().InitializeScan(ctx, tx, scan_state, init_cols, nullptr);
        rg0 = scan_state.table_state.row_group;
        if (!rg0) {
            return false;
        }
        collection = &rg0->GetCollection();
        total_rows = rows;
        return true;
    }

    inline RowGroupCollection *Collection() const { return collection; }
    inline RowGroup *FirstRowGroup() const { return rg0; }
    inline uint64_t TotalRows() const { return total_rows; }
};

struct RowGroupPruner {
    // Extracts ordered signed int64_t [min_out, max_out] from DuckDB NumericStats.
    // Always guards with NumericStats::HasMinMax(stats) before reading GetMin/GetMax.
    // Returns false (forcing conservative KEEP) on missing stats, non-integer types, or
    // UBIGINT ranges exceeding INT64_MAX.
    static inline bool ExtractFixedStatsMinMax(const BaseStatistics &stats,
                                               const LogicalType &col_type, int64_t &min_out,
                                               int64_t &max_out) {
        if (stats.GetStatsType() != StatisticsType::NUMERIC_STATS) {
            return false;
        }
        if (!NumericStats::HasMinMax(stats)) {
            return false;
        }
        const PhysicalType pt = col_type.InternalType();
        if (stats.GetType().InternalType() != pt) {
            return false;
        }
        switch (pt) {
        case PhysicalType::INT8:
            min_out = static_cast<int64_t>(NumericStats::GetMin<int8_t>(stats));
            max_out = static_cast<int64_t>(NumericStats::GetMax<int8_t>(stats));
            break;
        case PhysicalType::INT16:
            min_out = static_cast<int64_t>(NumericStats::GetMin<int16_t>(stats));
            max_out = static_cast<int64_t>(NumericStats::GetMax<int16_t>(stats));
            break;
        case PhysicalType::INT32:
            min_out = static_cast<int64_t>(NumericStats::GetMin<int32_t>(stats));
            max_out = static_cast<int64_t>(NumericStats::GetMax<int32_t>(stats));
            break;
        case PhysicalType::INT64:
            min_out = NumericStats::GetMin<int64_t>(stats);
            max_out = NumericStats::GetMax<int64_t>(stats);
            break;
        case PhysicalType::UINT8:
            min_out = static_cast<int64_t>(NumericStats::GetMin<uint8_t>(stats));
            max_out = static_cast<int64_t>(NumericStats::GetMax<uint8_t>(stats));
            break;
        case PhysicalType::UINT16:
            min_out = static_cast<int64_t>(NumericStats::GetMin<uint16_t>(stats));
            max_out = static_cast<int64_t>(NumericStats::GetMax<uint16_t>(stats));
            break;
        case PhysicalType::UINT32:
            min_out = static_cast<int64_t>(NumericStats::GetMin<uint32_t>(stats));
            max_out = static_cast<int64_t>(NumericStats::GetMax<uint32_t>(stats));
            break;
        case PhysicalType::UINT64: {
            const uint64_t mn = NumericStats::GetMin<uint64_t>(stats);
            const uint64_t mx = NumericStats::GetMax<uint64_t>(stats);
            const uint64_t lim = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            if (mn > lim || mx > lim) {
                return false;
            }
            min_out = static_cast<int64_t>(mn);
            max_out = static_cast<int64_t>(mx);
            break;
        }
        default:
            return false;
        }
        return min_out <= max_out;
    }

    static inline bool ExtractFixedInt64Value(const Value &val, const LogicalType &col_type,
                                              int64_t &out) {
        if (val.IsNull()) {
            return false;
        }
        Value cast_v;
        try {
            cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
        } catch (...) {
            return false;
        }
        if (cast_v.IsNull()) {
            return false;
        }
        switch (col_type.InternalType()) {
        case PhysicalType::INT8:
            out = static_cast<int64_t>(TinyIntValue::Get(cast_v));
            return true;
        case PhysicalType::INT16:
            out = static_cast<int64_t>(SmallIntValue::Get(cast_v));
            return true;
        case PhysicalType::INT32:
            out = static_cast<int64_t>(IntegerValue::Get(cast_v));
            return true;
        case PhysicalType::INT64:
            out = BigIntValue::Get(cast_v);
            return true;
        case PhysicalType::UINT8:
            out = static_cast<int64_t>(UTinyIntValue::Get(cast_v));
            return true;
        case PhysicalType::UINT16:
            out = static_cast<int64_t>(USmallIntValue::Get(cast_v));
            return true;
        case PhysicalType::UINT32:
            out = static_cast<int64_t>(UIntegerValue::Get(cast_v));
            return true;
        case PhysicalType::UINT64: {
            const uint64_t u = UBigIntValue::Get(cast_v);
            if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            out = static_cast<int64_t>(u);
            return true;
        }
        default:
            return false;
        }
    }

    // Detects an all-NULL RowGroup soundly: in DuckDB 1.3.0, BaseStatistics::InitializeEmpty()
    // sets has_no_null = true and initializes numeric min = MAX_VALUE > max = MIN_VALUE, so an
    // all-NULL numeric RG can deserialize with CanHaveNoNull() == true and inverted bounds.
    static inline bool IsEffectivelyAllNull(const BaseStatistics &stats,
                                            const LogicalType &col_type) {
        if (!stats.CanHaveNoNull()) {
            return true;
        }
        if (stats.GetStatsType() == StatisticsType::NUMERIC_STATS &&
            NumericStats::HasMinMax(stats) &&
            stats.GetType().InternalType() == col_type.InternalType()) {
            switch (col_type.InternalType()) {
            case PhysicalType::INT8:
                return NumericStats::GetMin<int8_t>(stats) > NumericStats::GetMax<int8_t>(stats);
            case PhysicalType::INT16:
                return NumericStats::GetMin<int16_t>(stats) > NumericStats::GetMax<int16_t>(stats);
            case PhysicalType::INT32:
                return NumericStats::GetMin<int32_t>(stats) > NumericStats::GetMax<int32_t>(stats);
            case PhysicalType::INT64:
                return NumericStats::GetMin<int64_t>(stats) > NumericStats::GetMax<int64_t>(stats);
            case PhysicalType::UINT8:
                return NumericStats::GetMin<uint8_t>(stats) > NumericStats::GetMax<uint8_t>(stats);
            case PhysicalType::UINT16:
                return NumericStats::GetMin<uint16_t>(stats) >
                       NumericStats::GetMax<uint16_t>(stats);
            case PhysicalType::UINT32:
                return NumericStats::GetMin<uint32_t>(stats) >
                       NumericStats::GetMax<uint32_t>(stats);
            case PhysicalType::UINT64:
                return NumericStats::GetMin<uint64_t>(stats) >
                       NumericStats::GetMax<uint64_t>(stats);
            default:
                break;
            }
        }
        return false;
    }

    // Sound predicate evaluation on RowGroup statistics.
    // Returns true = KEEP RowGroup, false = PRUNE RowGroup.
    static inline bool EvalPredOnStats(const RgFilterPred &pred, const BaseStatistics *stats) {
        if (!stats) {
            return true;
        }
        switch (pred.op) {
        case RG_PRED_IS_NULL:
            // Keep whenever CanHaveNull() is true (never prunes all-NULL RGs).
            return stats->CanHaveNull();
        case RG_PRED_IS_NOT_NULL:
            // Prune only when the RG has no non-null values.
            return !IsEffectivelyAllNull(*stats, pred.col_type);
        case RG_PRED_EQ: {
            if (IsEffectivelyAllNull(*stats, pred.col_type)) {
                return false;
            }
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*stats, pred.col_type, mn, mx)) {
                return true;
            }
            return (pred.val >= mn && pred.val <= mx);
        }
        case RG_PRED_NE: {
            if (IsEffectivelyAllNull(*stats, pred.col_type)) {
                return false;
            }
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*stats, pred.col_type, mn, mx)) {
                return true;
            }
            // Prune ONLY if every non-null value in the RG equals pred.val.
            return !(mn == pred.val && mx == pred.val);
        }
        case RG_PRED_LT: {
            if (IsEffectivelyAllNull(*stats, pred.col_type)) {
                return false;
            }
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*stats, pred.col_type, mn, mx)) {
                return true;
            }
            return mn < pred.val;
        }
        case RG_PRED_LE: {
            if (IsEffectivelyAllNull(*stats, pred.col_type)) {
                return false;
            }
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*stats, pred.col_type, mn, mx)) {
                return true;
            }
            return mn <= pred.val;
        }
        case RG_PRED_GT: {
            if (IsEffectivelyAllNull(*stats, pred.col_type)) {
                return false;
            }
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*stats, pred.col_type, mn, mx)) {
                return true;
            }
            return mx > pred.val;
        }
        case RG_PRED_GE: {
            if (IsEffectivelyAllNull(*stats, pred.col_type)) {
                return false;
            }
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*stats, pred.col_type, mn, mx)) {
                return true;
            }
            return mx >= pred.val;
        }
        case RG_PRED_IN: {
            // Sound seed_has_null guard: if the seed set contains SQL NULL and this RG can
            // contain NULLs, KEEP the RG.
            if (pred.seed_has_null && stats->CanHaveNull()) {
                return true;
            }
            if (pred.in_vals.empty() || IsEffectivelyAllNull(*stats, pred.col_type)) {
                return false;
            }
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*stats, pred.col_type, mn, mx)) {
                return true;
            }
            for (size_t i = 0; i < pred.in_vals.size(); ++i) {
                const int64_t v = pred.in_vals[i];
                if (v >= mn && v <= mx) {
                    return true;
                }
            }
            return false;
        }
        case RG_PRED_UNKNOWN_KEEP:
        default:
            return true;
        }
    }

    // Sound evaluation of a DuckDB TableFilter against RowGroup statistics.
    // Returns true = KEEP RowGroup, false = PRUNE RowGroup.
    // Conservatively keeps on CONJUNCTION_OR, string LIKE, non-monotonic, or unknown filter types.
    static inline bool EvalTableFilterOnStats(const TableFilter &tf, const BaseStatistics *stats,
                                              const LogicalType &col_type) {
        if (!stats) {
            return true;
        }
        switch (tf.filter_type) {
        case TableFilterType::OPTIONAL_FILTER: {
            const auto &opt = tf.Cast<OptionalFilter>();
            if (!opt.child_filter) {
                return true;
            }
            return EvalTableFilterOnStats(*opt.child_filter, stats, col_type);
        }
        case TableFilterType::CONJUNCTION_AND: {
            const auto &conj = tf.Cast<ConjunctionAndFilter>();
            for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
                if (!conj.child_filters[i]) {
                    continue;
                }
                if (!EvalTableFilterOnStats(*conj.child_filters[i], stats, col_type)) {
                    return false;
                }
            }
            return true;
        }
        case TableFilterType::CONJUNCTION_OR:
            // Conservatively KEEP on OR predicates.
            return true;
        case TableFilterType::IS_NULL:
            return stats->CanHaveNull();
        case TableFilterType::IS_NOT_NULL:
            return !IsEffectivelyAllNull(*stats, col_type);
        case TableFilterType::CONSTANT_COMPARISON: {
            const auto &cmp = tf.Cast<ConstantFilter>();
            if (cmp.constant.IsNull()) {
                return true;
            }
            RgPredOp op = RG_PRED_UNKNOWN_KEEP;
            switch (cmp.comparison_type) {
            case ExpressionType::COMPARE_EQUAL:
                op = RG_PRED_EQ;
                break;
            case ExpressionType::COMPARE_NOTEQUAL:
                op = RG_PRED_NE;
                break;
            case ExpressionType::COMPARE_LESSTHAN:
                op = RG_PRED_LT;
                break;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO:
                op = RG_PRED_LE;
                break;
            case ExpressionType::COMPARE_GREATERTHAN:
                op = RG_PRED_GT;
                break;
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
                op = RG_PRED_GE;
                break;
            default:
                return true;
            }
            int64_t val64 = 0;
            if (!ExtractFixedInt64Value(cmp.constant, col_type, val64)) {
                // Non-fixed (e.g. VARCHAR) comparison: still prune if RG is all-NULL.
                return !IsEffectivelyAllNull(*stats, col_type);
            }
            RgFilterPred pred;
            pred.col_type = col_type;
            pred.op = op;
            pred.val = val64;
            return EvalPredOnStats(pred, stats);
        }
        case TableFilterType::IN_FILTER: {
            const auto &inf = tf.Cast<InFilter>();
            if (IsEffectivelyAllNull(*stats, col_type)) {
                return false;
            }
            RgFilterPred pred;
            pred.col_type = col_type;
            pred.op = RG_PRED_IN;
            pred.seed_has_null = false; // SQL IN never matches NULL
            pred.in_vals.reserve(inf.values.size());
            for (idx_t i = 0; i < inf.values.size(); ++i) {
                if (inf.values[i].IsNull()) {
                    continue;
                }
                int64_t val64 = 0;
                if (!ExtractFixedInt64Value(inf.values[i], col_type, val64)) {
                    return true;
                }
                pred.in_vals.push_back(val64);
            }
            return EvalPredOnStats(pred, stats);
        }
        default:
            return true;
        }
    }

    // Converters from C ABI predicate structs to RgFilterPred.
    static inline bool FromResFixedPred(const tqex_gpu_store::ResFixedPred &p,
                                        const LogicalType &col_type, RgFilterPred &out) {
        out = RgFilterPred();
        out.col_primary_idx = static_cast<idx_t>(p.col_idx);
        out.col_type = col_type;
        switch (p.op) {
        case tqex_gpu_store::RP_EQ:
            out.op = RG_PRED_EQ;
            out.val = p.vals[0];
            return true;
        case tqex_gpu_store::RP_NE:
            out.op = RG_PRED_NE;
            out.val = p.vals[0];
            return true;
        case tqex_gpu_store::RP_LT:
            out.op = RG_PRED_LT;
            out.val = p.vals[0];
            return true;
        case tqex_gpu_store::RP_LE:
            out.op = RG_PRED_LE;
            out.val = p.vals[0];
            return true;
        case tqex_gpu_store::RP_GT:
            out.op = RG_PRED_GT;
            out.val = p.vals[0];
            return true;
        case tqex_gpu_store::RP_GE:
            out.op = RG_PRED_GE;
            out.val = p.vals[0];
            return true;
        case tqex_gpu_store::RP_IN:
            if (p.in_count < 0 || p.in_count > 8) {
                return false;
            }
            out.op = RG_PRED_IN;
            out.seed_has_null = false;
            out.in_vals.assign(p.vals, p.vals + p.in_count);
            return true;
        default:
            return false;
        }
    }

    static inline bool FromMultiAggFilter(const tqex_gpu_store::TqexGpuMultiAggFilter &f,
                                          const LogicalType &col_type, RgFilterPred &out) {
        out = RgFilterPred();
        out.col_primary_idx = static_cast<idx_t>(f.col_id);
        out.col_type = col_type;
        out.val = f.val;
        switch (f.pred_op) {
        case tqex_gpu_store::MA_PRED_EQ:
            out.op = RG_PRED_EQ;
            return true;
        case tqex_gpu_store::MA_PRED_NE:
            out.op = RG_PRED_NE;
            return true;
        case tqex_gpu_store::MA_PRED_LT:
            out.op = RG_PRED_LT;
            return true;
        case tqex_gpu_store::MA_PRED_LE:
            out.op = RG_PRED_LE;
            return true;
        case tqex_gpu_store::MA_PRED_GT:
            out.op = RG_PRED_GT;
            return true;
        case tqex_gpu_store::MA_PRED_GE:
            out.op = RG_PRED_GE;
            return true;
        case tqex_gpu_store::MA_PRED_IS_NULL:
            out.op = RG_PRED_IS_NULL;
            return true;
        case tqex_gpu_store::MA_PRED_IS_NOT_NULL:
            out.op = RG_PRED_IS_NOT_NULL;
            return true;
        default:
            return false;
        }
    }

    static inline RgFilterPred MakeInSeedPred(idx_t col_primary_idx, const LogicalType &col_type,
                                              const std::vector<int64_t> &seed_vals,
                                              bool seed_has_null) {
        RgFilterPred pred;
        pred.col_primary_idx = col_primary_idx;
        pred.col_type = col_type;
        pred.op = RG_PRED_IN;
        pred.in_vals = seed_vals;
        pred.seed_has_null = seed_has_null;
        return pred;
    }

    // Enumerates all RowGroups via coll.GetRowGroup(idx) using dynamic (rg_idx, rg->start,
    // rg->count) and evaluates `preds` via rg->GetStatistics(col_primary_idx) with ZERO data
    // block pins. Fails closed (returns false) if any RowGroup has uncommitted/deleted rows
    // (`GetCommittedRowCount() != count`) or inconsistent total row count.
    static inline bool PruneRowGroups(RowGroupCollection &coll,
                                      const std::vector<RgFilterPred> &preds,
                                      RowGroupPruneResult &out) {
        out.Clear();
        const uint64_t expected_total = static_cast<uint64_t>(coll.GetTotalRows());
        std::vector<RowGroup *> rgs;
        std::vector<idx_t> rg_counts;
        for (int64_t idx = 0;; ++idx) {
            RowGroup *rg = coll.GetRowGroup(idx);
            if (!rg) {
                break;
            }
            const idx_t rg_count = rg->count.load();
            if (rg->GetCommittedRowCount() != rg_count ||
                rg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max()) ||
                idx > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                out.Clear();
                return false;
            }
            rgs.push_back(rg);
            rg_counts.push_back(rg_count);
            out.total_rgs += 1u;
            out.total_rows += static_cast<uint64_t>(rg_count);
        }
        if (out.total_rows != expected_total) {
            out.Clear();
            return false;
        }

        const size_t num_rgs = rgs.size();
        bool has_active_pred = false;
        for (size_t p = 0; p < preds.size(); ++p) {
            if (preds[p].op != RG_PRED_UNKNOWN_KEEP) {
                has_active_pred = true;
                break;
            }
        }

        std::vector<uint8_t> keep_flags(num_rgs, 1u);
        for (size_t i = 0; i < num_rgs; ++i) {
            if (rg_counts[i] == 0) {
                keep_flags[i] = 0u;
            }
        }

        if (has_active_pred && num_rgs > 0u) {
            const size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
            const size_t max_t = std::min<size_t>(16u, std::max<size_t>(4u, hw));
            const size_t num_threads =
                (num_rgs >= 32u) ? std::min<size_t>(max_t, std::max<size_t>(1u, num_rgs / 8u)) : 1u;

            auto eval_range = [&](size_t beg, size_t end) {
                std::unordered_map<idx_t, unique_ptr<BaseStatistics> > rg_stats_cache;
                for (size_t i = beg; i < end; ++i) {
                    if (keep_flags[i] == 0u) {
                        continue;
                    }
                    RowGroup *rg = rgs[i];
                    rg_stats_cache.clear();
                    for (size_t p = 0; p < preds.size(); ++p) {
                        const RgFilterPred &pred = preds[p];
                        if (pred.op == RG_PRED_UNKNOWN_KEEP) {
                            continue;
                        }
                        auto it = rg_stats_cache.find(pred.col_primary_idx);
                        const BaseStatistics *st_ptr = nullptr;
                        if (it == rg_stats_cache.end()) {
                            unique_ptr<BaseStatistics> st = rg->GetStatistics(pred.col_primary_idx);
                            st_ptr = st.get();
                            rg_stats_cache.emplace(pred.col_primary_idx, std::move(st));
                        } else {
                            st_ptr = it->second.get();
                        }
                        if (!EvalPredOnStats(pred, st_ptr)) {
                            keep_flags[i] = 0u;
                            break;
                        }
                    }
                }
            };

            if (num_threads <= 1u) {
                eval_range(0u, num_rgs);
            } else {
                std::atomic<bool> failed(false);
                auto worker = [&](size_t t) {
                    try {
                        const size_t beg = (num_rgs * t) / num_threads;
                        const size_t end = (num_rgs * (t + 1u)) / num_threads;
                        if (beg < end) {
                            eval_range(beg, end);
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_release);
                    }
                };
                std::vector<std::thread> threads;
                threads.reserve(num_threads - 1u);
                try {
                    for (size_t t = 1u; t < num_threads; ++t) {
                        threads.push_back(std::thread(worker, t));
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    for (size_t i = 0; i < threads.size(); ++i) {
                        if (threads[i].joinable()) {
                            threads[i].join();
                        }
                    }
                    out.Clear();
                    return false;
                }
                worker(0u);
                for (size_t i = 0; i < threads.size(); ++i) {
                    if (threads[i].joinable()) {
                        threads[i].join();
                    }
                }
                if (failed.load(std::memory_order_acquire)) {
                    out.Clear();
                    return false;
                }
            }
        }

        for (size_t i = 0; i < num_rgs; ++i) {
            if (keep_flags[i] != 0u) {
                RowGroupInfo info;
                info.rg_idx = static_cast<uint32_t>(i);
                info.row_start = static_cast<uint64_t>(rgs[i]->start);
                info.row_count = static_cast<uint32_t>(rg_counts[i]);
                out.surviving.push_back(info);
                out.surviving_rows += static_cast<uint64_t>(rg_counts[i]);
            } else {
                out.pruned_rgs += 1u;
            }
        }
        return true;
    }

    // Convenience overload: opens a minimal RG-0 TableScanState on ONLY the filter columns
    // referenced by `preds`, then prunes all RowGroups with zero data block pins.
    static inline bool PruneRowGroups(ClientContext &ctx, DuckTableEntry &dt,
                                      const std::vector<RgFilterPred> &preds,
                                      RowGroupCollectionView &view_out,
                                      RowGroupPruneResult &out) {
        out.Clear();
        std::vector<StorageIndex> filter_cols;
        filter_cols.reserve(preds.size());
        for (size_t i = 0; i < preds.size(); ++i) {
            if (preds[i].op != RG_PRED_UNKNOWN_KEEP) {
                filter_cols.push_back(StorageIndex(preds[i].col_primary_idx));
            }
        }
        if (!view_out.Init(ctx, dt, filter_cols)) {
            return false;
        }
        return PruneRowGroups(*view_out.Collection(), preds, out);
    }

    // Prunes RowGroups directly using a DuckDB TableFilterSet mapped via scan column_ids/types.
    static inline bool PruneRowGroupsFromTableFilters(
        RowGroupCollection &coll, const TableFilterSet *table_filters,
        const vector<StorageIndex> &scan_column_ids, const vector<LogicalType> &scan_output_types,
        RowGroupPruneResult &out) {
        out.Clear();
        const uint64_t expected_total = static_cast<uint64_t>(coll.GetTotalRows());

        struct BoundColFilter {
            idx_t col_primary_idx;
            LogicalType col_type;
            const TableFilter *filter;
        };
        std::vector<BoundColFilter> bound_filters;
        if (table_filters) {
            bound_filters.reserve(table_filters->filters.size());
            for (auto it = table_filters->filters.begin(); it != table_filters->filters.end();
                 ++it) {
                const idx_t scan_col = it->first;
                if (!it->second || scan_col >= scan_column_ids.size() ||
                    scan_col >= scan_output_types.size() ||
                    scan_column_ids[scan_col].IsRowIdColumn() ||
                    scan_column_ids[scan_col].GetPrimaryIndex() >= VIRTUAL_COLUMN_START) {
                    continue;
                }
                BoundColFilter bf;
                bf.col_primary_idx = scan_column_ids[scan_col].GetPrimaryIndex();
                bf.col_type = scan_output_types[scan_col];
                bf.filter = it->second.get();
                bound_filters.push_back(bf);
            }
        }

        std::vector<RowGroup *> rgs;
        std::vector<idx_t> rg_counts;
        for (int64_t idx = 0;; ++idx) {
            RowGroup *rg = coll.GetRowGroup(idx);
            if (!rg) {
                break;
            }
            const idx_t rg_count = rg->count.load();
            if (rg->GetCommittedRowCount() != rg_count ||
                rg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max()) ||
                idx > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                out.Clear();
                return false;
            }
            rgs.push_back(rg);
            rg_counts.push_back(rg_count);
            out.total_rgs += 1u;
            out.total_rows += static_cast<uint64_t>(rg_count);
        }
        if (out.total_rows != expected_total) {
            out.Clear();
            return false;
        }

        const size_t num_rgs = rgs.size();
        std::vector<uint8_t> keep_flags(num_rgs, 1u);
        for (size_t i = 0; i < num_rgs; ++i) {
            if (rg_counts[i] == 0) {
                keep_flags[i] = 0u;
            }
        }

        if (!bound_filters.empty() && num_rgs > 0u) {
            const size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
            const size_t max_t = std::min<size_t>(16u, std::max<size_t>(4u, hw));
            const size_t num_threads =
                (num_rgs >= 32u) ? std::min<size_t>(max_t, std::max<size_t>(1u, num_rgs / 8u)) : 1u;

            auto eval_range = [&](size_t beg, size_t end) {
                std::unordered_map<idx_t, unique_ptr<BaseStatistics> > rg_stats_cache;
                for (size_t i = beg; i < end; ++i) {
                    if (keep_flags[i] == 0u) {
                        continue;
                    }
                    RowGroup *rg = rgs[i];
                    rg_stats_cache.clear();
                    for (size_t f = 0; f < bound_filters.size(); ++f) {
                        const BoundColFilter &bf = bound_filters[f];
                        auto it = rg_stats_cache.find(bf.col_primary_idx);
                        const BaseStatistics *st_ptr = nullptr;
                        if (it == rg_stats_cache.end()) {
                            unique_ptr<BaseStatistics> st = rg->GetStatistics(bf.col_primary_idx);
                            st_ptr = st.get();
                            rg_stats_cache.emplace(bf.col_primary_idx, std::move(st));
                        } else {
                            st_ptr = it->second.get();
                        }
                        if (!EvalTableFilterOnStats(*bf.filter, st_ptr, bf.col_type)) {
                            keep_flags[i] = 0u;
                            break;
                        }
                    }
                }
            };

            if (num_threads <= 1u) {
                eval_range(0u, num_rgs);
            } else {
                std::atomic<bool> failed(false);
                auto worker = [&](size_t t) {
                    try {
                        const size_t beg = (num_rgs * t) / num_threads;
                        const size_t end = (num_rgs * (t + 1u)) / num_threads;
                        if (beg < end) {
                            eval_range(beg, end);
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_release);
                    }
                };
                std::vector<std::thread> threads;
                threads.reserve(num_threads - 1u);
                try {
                    for (size_t t = 1u; t < num_threads; ++t) {
                        threads.push_back(std::thread(worker, t));
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_release);
                    for (size_t i = 0; i < threads.size(); ++i) {
                        if (threads[i].joinable()) {
                            threads[i].join();
                        }
                    }
                    out.Clear();
                    return false;
                }
                worker(0u);
                for (size_t i = 0; i < threads.size(); ++i) {
                    if (threads[i].joinable()) {
                        threads[i].join();
                    }
                }
                if (failed.load(std::memory_order_acquire)) {
                    out.Clear();
                    return false;
                }
            }
        }

        for (size_t i = 0; i < num_rgs; ++i) {
            if (keep_flags[i] != 0u) {
                RowGroupInfo info;
                info.rg_idx = static_cast<uint32_t>(i);
                info.row_start = static_cast<uint64_t>(rgs[i]->start);
                info.row_count = static_cast<uint32_t>(rg_counts[i]);
                out.surviving.push_back(info);
                out.surviving_rows += static_cast<uint64_t>(rg_counts[i]);
            } else {
                out.pruned_rgs += 1u;
            }
        }
        return true;
    }

    struct TopKRowGroupOrderCmp {
        bool descending;
        bool nulls_first;

        TopKRowGroupOrderCmp(bool desc, bool nfirst)
            : descending(desc), nulls_first(nfirst) {}

        bool operator()(const RowGroupInfo &a, const RowGroupInfo &b) const {
            const bool a_front = (!a.has_order_minmax) || (nulls_first && a.order_can_have_null);
            const bool b_front = (!b.has_order_minmax) || (nulls_first && b.order_can_have_null);
            if (a_front != b_front) {
                return a_front;
            }
            if (a_front && b_front) {
                return a.rg_idx < b.rg_idx;
            }
            if (!descending) {
                if (a.order_min != b.order_min) {
                    return a.order_min < b.order_min;
                }
                if (a.order_max != b.order_max) {
                    return a.order_max < b.order_max;
                }
                return a.rg_idx < b.rg_idx;
            } else {
                if (a.order_max != b.order_max) {
                    return a.order_max > b.order_max;
                }
                if (a.order_min != b.order_min) {
                    return a.order_min > b.order_min;
                }
                return a.rg_idx < b.rg_idx;
            }
        }
    };

    // Populates order-column ZoneMap statistics on `surviving_inout` (zero data block pins) and
    // sorts surviving RGs by `order_min` ASC or `order_max` DESC, placing any RG with !HasMinMax
    // or (nulls_first && CanHaveNull()) at index 0.
    static inline bool OrderRowGroupsForTopK(RowGroupCollection &coll, idx_t order_col_primary_idx,
                                             const LogicalType &order_col_type, bool descending,
                                             bool nulls_first,
                                             std::vector<RowGroupInfo> &surviving_inout) {
        for (size_t i = 0; i < surviving_inout.size(); ++i) {
            RowGroupInfo &info = surviving_inout[i];
            RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(info.rg_idx));
            if (!rg) {
                return false;
            }
            unique_ptr<BaseStatistics> st = rg->GetStatistics(order_col_primary_idx);
            info.has_order_minmax = false;
            info.order_can_have_null = (!st) ? true : st->CanHaveNull();
            info.order_min = 0LL;
            info.order_max = 0LL;
            if (st && !IsEffectivelyAllNull(*st, order_col_type)) {
                int64_t mn = 0;
                int64_t mx = 0;
                if (ExtractFixedStatsMinMax(*st, order_col_type, mn, mx)) {
                    info.has_order_minmax = true;
                    info.order_min = mn;
                    info.order_max = mx;
                }
            }
        }
        std::sort(surviving_inout.begin(), surviving_inout.end(),
                  TopKRowGroupOrderCmp(descending, nulls_first));
        return true;
    }

    // Strict tie-safe early-termination check for Top-K scanning over RGs ordered by
    // `OrderRowGroupsForTopK`:
    //   - Requires heap_count >= target_window (K + M, target_window > 0).
    //   - Uses strict '>' (ASC) or '<' (DESC) so boundary ties (including secondary ORDER BY keys)
    //     are ALWAYS scanned before stopping.
    static inline bool CanTerminateTopKBeforeRowGroup(uint64_t heap_count, uint64_t target_window,
                                                      bool running_kth_is_null,
                                                      int64_t running_kth,
                                                      const RowGroupInfo &next_rg,
                                                      bool descending, bool nulls_first) {
        if (target_window == 0ULL || heap_count < target_window) {
            return false;
        }
        if (!next_rg.has_order_minmax) {
            return false;
        }
        if (nulls_first && next_rg.order_can_have_null) {
            return false;
        }
        if (running_kth_is_null) {
            return nulls_first && !next_rg.order_can_have_null;
        }
        if (!descending) {
            return next_rg.order_min > running_kth;
        } else {
            return next_rg.order_max < running_kth;
        }
    }

    // Computes exact table-wide ZoneMap MIN/MAX summary across all RowGroups with ZERO data
    // block pins (useful for metadata-only MIN/MAX queries on checkpointed read-only tables).
    static inline bool ComputeTableZoneMapSummary(RowGroupCollection &coll, idx_t col_primary_idx,
                                                  const LogicalType &col_type,
                                                  TableZoneMapSummary &out) {
        out = TableZoneMapSummary();
        const uint64_t expected_total = static_cast<uint64_t>(coll.GetTotalRows());
        bool have_any_nonnull_rg = false;

        for (int64_t idx = 0;; ++idx) {
            RowGroup *rg = coll.GetRowGroup(idx);
            if (!rg) {
                break;
            }
            const idx_t rg_count = rg->count.load();
            if (rg->GetCommittedRowCount() != rg_count) {
                out = TableZoneMapSummary();
                return false;
            }
            out.total_rgs += 1u;
            out.total_rows += static_cast<uint64_t>(rg_count);
            if (rg_count == 0) {
                continue;
            }
            unique_ptr<BaseStatistics> st = rg->GetStatistics(col_primary_idx);
            if (!st) {
                out = TableZoneMapSummary();
                return false;
            }
            if (st->CanHaveNull()) {
                out.can_have_null = true;
            }
            if (IsEffectivelyAllNull(*st, col_type)) {
                continue;
            }
            out.can_have_no_null = true;
            int64_t mn = 0;
            int64_t mx = 0;
            if (!ExtractFixedStatsMinMax(*st, col_type, mn, mx)) {
                out = TableZoneMapSummary();
                return false;
            }
            if (!have_any_nonnull_rg) {
                out.min_val = mn;
                out.max_val = mx;
                have_any_nonnull_rg = true;
            } else {
                if (mn < out.min_val) {
                    out.min_val = mn;
                }
                if (mx > out.max_val) {
                    out.max_val = mx;
                }
            }
        }

        if (out.total_rows != expected_total) {
            out = TableZoneMapSummary();
            return false;
        }
        out.has_minmax = have_any_nonnull_rg;
        out.valid = true;
        return true;
    }
};

} // namespace tqex
} // namespace duckdb
