// SPDX-License-Identifier: Apache-2.0
// Zero-patch host-side RowGroup ZoneMap pruner and Top-K RowGroup ordering utility.
// Strict -std=c++11; zero patches to third_party/duckdb; zero data block pins during pruning.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_skip_index.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_agg_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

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
    bool has_valid_count;
    bool is_unsigned;
    bool can_have_null;
    bool can_have_no_null;
    int64_t min_val;
    int64_t max_val;
    uint64_t min_u64;
    uint64_t max_u64;
    uint64_t total_rows;
    uint64_t valid_count;
    uint32_t total_rgs;

    TableZoneMapSummary()
        : valid(false),
          has_minmax(false),
          has_valid_count(false),
          is_unsigned(false),
          can_have_null(false),
          can_have_no_null(false),
          min_val(0LL),
          max_val(0LL),
          min_u64(0ULL),
          max_u64(0ULL),
          total_rows(0ULL),
          valid_count(0ULL),
          total_rgs(0u) {}
};

// RAII handle obtaining RowGroupCollection& via a minimal RG-0 TableScanState on filter
// column(s) only, keeping the shared checkpoint lock alive for the duration of pruning/loading.
struct RowGroupCollectionView {
    TableScanState scan_state;
    RowGroupCollection *collection;
    RowGroup *rg0;
    uint64_t total_rows;
    std::shared_ptr<TzdbTableHandle> tzdb;

    RowGroupCollectionView() : collection(nullptr), rg0(nullptr), total_rows(0ULL) {}
    RowGroupCollectionView(const RowGroupCollectionView &) = delete;
    RowGroupCollectionView &operator=(const RowGroupCollectionView &) = delete;

    static inline bool IsReadOnlyCheckpointed(ClientContext &ctx, DuckTableEntry &dt) {
        return IsTableCleanForGpuResidentCache(ctx, dt);
    }

    // Initializes minimal RG-0 TableScanState using ONLY `filter_col_ids` (or virtual ROW_ID if
    // empty), pinning zero data blocks and obtaining `rg0->GetCollection()`, or binds a companion
    // `.tzdb` handle directly with zero DuckDB page pins.
    inline bool Init(ClientContext &ctx, DuckTableEntry &dt,
                     const std::vector<StorageIndex> &filter_col_ids,
                     bool require_read_only_checkpointed = true) {
        collection = nullptr;
        rg0 = nullptr;
        total_rows = 0ULL;
        tzdb.reset();
        if (require_read_only_checkpointed && !IsReadOnlyCheckpointed(ctx, dt)) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
        if (tz) {
            if (tz->total_rows() == 0ULL) {
                return false;
            }
            tzdb = tz;
            total_rows = tz->total_rows();
            return true;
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
    inline bool IsTzdb() const { return static_cast<bool>(tzdb); }
    inline const std::shared_ptr<TzdbTableHandle> &Tzdb() const { return tzdb; }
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
    static inline bool FromResFixedPred(const TenzzaFixedPred &p,
                                        const LogicalType &col_type, RgFilterPred &out) {
        out = RgFilterPred();
        out.col_primary_idx = static_cast<idx_t>(p.col_idx);
        out.col_type = col_type;
        switch (p.op) {
        case TENZZA_PRED_EQ:
            out.op = RG_PRED_EQ;
            out.val = p.vals[0];
            return true;
        case TENZZA_PRED_NE:
            out.op = RG_PRED_NE;
            out.val = p.vals[0];
            return true;
        case TENZZA_PRED_LT:
            out.op = RG_PRED_LT;
            out.val = p.vals[0];
            return true;
        case TENZZA_PRED_LE:
            out.op = RG_PRED_LE;
            out.val = p.vals[0];
            return true;
        case TENZZA_PRED_GT:
            out.op = RG_PRED_GT;
            out.val = p.vals[0];
            return true;
        case TENZZA_PRED_GE:
            out.op = RG_PRED_GE;
            out.val = p.vals[0];
            return true;
        case TENZZA_PRED_IN:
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

    static inline bool FromMultiAggFilter(const TenzzaResAggFilter &f,
                                          const LogicalType &col_type, RgFilterPred &out) {
        out = RgFilterPred();
        out.col_primary_idx = static_cast<idx_t>(f.col_id);
        out.col_type = col_type;
        out.val = f.val;
        switch (f.pred_op) {
        case TENZZA_MA_PRED_EQ:
            out.op = RG_PRED_EQ;
            return true;
        case TENZZA_MA_PRED_NE:
            out.op = RG_PRED_NE;
            return true;
        case TENZZA_MA_PRED_LT:
            out.op = RG_PRED_LT;
            return true;
        case TENZZA_MA_PRED_LE:
            out.op = RG_PRED_LE;
            return true;
        case TENZZA_MA_PRED_GT:
            out.op = RG_PRED_GT;
            return true;
        case TENZZA_MA_PRED_GE:
            out.op = RG_PRED_GE;
            return true;
        case TENZZA_MA_PRED_IS_NULL:
            out.op = RG_PRED_IS_NULL;
            return true;
        case TENZZA_MA_PRED_IS_NOT_NULL:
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
    // referenced by `preds` (or binds companion `.tzdb` metadata directly), then prunes all
    // RowGroups with zero data block pins.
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
        if (view_out.IsTzdb()) {
            return PruneRowGroupsTzdb(*view_out.Tzdb(), preds, out);
        }
        return PruneRowGroups(*view_out.Collection(), preds, out);
    }

    static inline bool PruneRowGroupsView(const RowGroupCollectionView &view,
                                          const std::vector<RgFilterPred> &preds,
                                          RowGroupPruneResult &out) {
        if (view.IsTzdb()) {
            return PruneRowGroupsTzdb(*view.Tzdb(), preds, out);
        }
        if (!view.Collection()) {
            out.Clear();
            return false;
        }
        return PruneRowGroups(*view.Collection(), preds, out);
    }

    // ========================================================================
    // Companion `.tzdb` Zero-I/O ZoneMap + Bloom64 Row-Group Pruning & Metadata
    // ========================================================================

    static inline bool EvalSignedOrUnsignedTzdbI64(const TzdbRgZoneMap &zm, RgPredOp op,
                                                   int64_t cv) {
        if (zm.is_floating) {
            return true;
        }
        if (zm.is_unsigned) {
            if (cv < 0LL) {
                if (op == RG_PRED_EQ || op == RG_PRED_LT || op == RG_PRED_LE) {
                    return false;
                }
                return true;
            }
            const uint64_t uv = static_cast<uint64_t>(cv);
            if (zm.has_min_max) {
                uint64_t mn_u = 0ULL;
                uint64_t mx_u = 0ULL;
                std::memcpy(&mn_u, &zm.min_i64, 8u);
                std::memcpy(&mx_u, &zm.max_i64, 8u);
                if (op == RG_PRED_EQ && (uv < mn_u || uv > mx_u)) return false;
                if (op == RG_PRED_NE && mn_u == uv && mx_u == uv) return false;
                if (op == RG_PRED_LT && mn_u >= uv) return false;
                if (op == RG_PRED_LE && mn_u > uv) return false;
                if (op == RG_PRED_GT && mx_u <= uv) return false;
                if (op == RG_PRED_GE && mx_u < uv) return false;
            }
            if (op == RG_PRED_EQ &&
                !tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(uv))) {
                return false;
            }
            return true;
        }
        if (zm.has_min_max) {
            if (op == RG_PRED_EQ && (cv < zm.min_i64 || cv > zm.max_i64)) return false;
            if (op == RG_PRED_NE && zm.min_i64 == cv && zm.max_i64 == cv) return false;
            if (op == RG_PRED_LT && zm.min_i64 >= cv) return false;
            if (op == RG_PRED_LE && zm.min_i64 > cv) return false;
            if (op == RG_PRED_GT && zm.max_i64 <= cv) return false;
            if (op == RG_PRED_GE && zm.max_i64 < cv) return false;
        }
        if (op == RG_PRED_EQ &&
            !tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(static_cast<uint64_t>(cv)))) {
            return false;
        }
        return true;
    }

    static inline bool EvalPredOnTzdbChunk(const RgFilterPred &pred, const TzdbColSchema &schema,
                                           const TzdbChunkDesc &chunk) {
        if (pred.op == RG_PRED_UNKNOWN_KEEP) {
            return true;
        }
        const TzdbRgZoneMap &zm = chunk.zone_map;
        const bool all_null =
            (chunk.row_count == 0u || chunk.validity_mode == TZDB_VAL_ALL_NULL ||
             zm.null_count >= chunk.row_count);
        if (pred.op == RG_PRED_IS_NULL) {
            return zm.null_count > 0ULL;
        }
        if (pred.op == RG_PRED_IS_NOT_NULL) {
            return !all_null;
        }
        if (schema.logical_type == TZDB_TYPE_VARCHAR || schema.logical_type == TZDB_TYPE_HUGEINT ||
            IsTzdbFixedFloating(schema.logical_type)) {
            if (pred.op == RG_PRED_IN) {
                if (pred.seed_has_null && zm.null_count > 0ULL) return true;
                if (pred.in_vals.empty() || all_null) return false;
            } else if (all_null) {
                return false;
            }
            return true;
        }
        if (pred.op == RG_PRED_IN) {
            if (pred.seed_has_null && zm.null_count > 0ULL) {
                return true;
            }
            if (pred.in_vals.empty() || all_null) {
                return false;
            }
            for (size_t i = 0; i < pred.in_vals.size(); ++i) {
                if (EvalSignedOrUnsignedTzdbI64(zm, RG_PRED_EQ, pred.in_vals[i])) {
                    return true;
                }
            }
            return false;
        }
        if (all_null) {
            return false;
        }
        return EvalSignedOrUnsignedTzdbI64(zm, pred.op, pred.val);
    }

    static inline bool MapExprCmpToRgPredOp(ExpressionType cmp_type, RgPredOp &out) {
        switch (cmp_type) {
        case ExpressionType::COMPARE_EQUAL:
            out = RG_PRED_EQ;
            return true;
        case ExpressionType::COMPARE_NOTEQUAL:
            out = RG_PRED_NE;
            return true;
        case ExpressionType::COMPARE_LESSTHAN:
            out = RG_PRED_LT;
            return true;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
            out = RG_PRED_LE;
            return true;
        case ExpressionType::COMPARE_GREATERTHAN:
            out = RG_PRED_GT;
            return true;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
            out = RG_PRED_GE;
            return true;
        default:
            return false;
        }
    }

    static inline bool EvalTzdbComparisonValue(const TzdbColSchema &schema,
                                               const TzdbChunkDesc &chunk, ExpressionType cmp_type,
                                               const Value &val, const LogicalType &col_type) {
        const TzdbRgZoneMap &zm = chunk.zone_map;
        if (cmp_type != ExpressionType::COMPARE_EQUAL &&
            cmp_type != ExpressionType::COMPARE_NOTEQUAL &&
            cmp_type != ExpressionType::COMPARE_LESSTHAN &&
            cmp_type != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            cmp_type != ExpressionType::COMPARE_GREATERTHAN &&
            cmp_type != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return true;
        }
        if (val.IsNull()) {
            return false;
        }
        if (chunk.row_count == 0u || chunk.validity_mode == TZDB_VAL_ALL_NULL ||
            zm.null_count >= chunk.row_count) {
            return false;
        }

        if (schema.logical_type == TZDB_TYPE_VARCHAR) {
            if (val.type().id() != LogicalTypeId::VARCHAR) {
                return true;
            }
            const std::string &sv = StringValue::Get(val);
            const uint8_t *sp =
                sv.empty() ? nullptr : reinterpret_cast<const uint8_t *>(sv.data());
            const uint32_t slen = static_cast<uint32_t>(sv.size());
            if (cmp_type == ExpressionType::COMPARE_NOTEQUAL && slen == 0u) {
                // extra_u32_1 holds total_dict_bytes / bytes_len / str_len across all VARCHAR codecs.
                if (chunk.extra_u32_1 == 0u) {
                    return false;
                }
            }
            if (cmp_type == ExpressionType::COMPARE_EQUAL && slen > chunk.extra_u32_1) {
                return false;
            }
            const uint64_t p8 = tzdb_str_prefix8_be(sp, slen);
            if (zm.has_min_max) {
                if (cmp_type == ExpressionType::COMPARE_EQUAL) {
                    if (p8 < zm.min_str8 || p8 > zm.max_str8) return false;
                } else if (cmp_type == ExpressionType::COMPARE_LESSTHAN) {
                    if (sv.empty() || p8 < zm.min_str8) return false;
                } else if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO) {
                    if (p8 < zm.min_str8) return false;
                } else if (cmp_type == ExpressionType::COMPARE_GREATERTHAN ||
                           cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
                    if (p8 > zm.max_str8) return false;
                }
            }
            if (cmp_type == ExpressionType::COMPARE_EQUAL) {
                const uint64_t h = tzdb_hash_bytes64(sp, slen);
                if (!tzdb_bloom64_may_contain_hash(zm.bloom64, h)) {
                    return false;
                }
            }
            return true;
        }

        if (schema.logical_type == TZDB_TYPE_HUGEINT) {
            Value cv;
            try {
                cv = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
            } catch (...) {
                return true;
            }
            if (cv.IsNull() || cv.type().InternalType() != PhysicalType::INT128) {
                return true;
            }
            const hugeint_t hv = cv.GetValueUnsafe<hugeint_t>();
            if (cmp_type == ExpressionType::COMPARE_EQUAL) {
                const uint64_t h = tzdb_hash_bytes64(reinterpret_cast<const uint8_t *>(&hv), 16u);
                if (!tzdb_bloom64_may_contain_hash(zm.bloom64, h)) {
                    return false;
                }
            }
            const int64_t expected_hi = (static_cast<int64_t>(hv.lower) < 0) ? -1LL : 0LL;
            if (zm.has_min_max && !zm.is_floating && !zm.is_unsigned && hv.upper == expected_hi) {
                const int64_t c = static_cast<int64_t>(hv.lower);
                if (cmp_type == ExpressionType::COMPARE_EQUAL &&
                    (c < zm.min_i64 || c > zm.max_i64)) {
                    return false;
                }
                if (cmp_type == ExpressionType::COMPARE_NOTEQUAL && zm.min_i64 == c &&
                    zm.max_i64 == c) {
                    return false;
                }
                if (cmp_type == ExpressionType::COMPARE_LESSTHAN && zm.min_i64 >= c) return false;
                if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO && zm.min_i64 > c) {
                    return false;
                }
                if (cmp_type == ExpressionType::COMPARE_GREATERTHAN && zm.max_i64 <= c) {
                    return false;
                }
                if (cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO && zm.max_i64 < c) {
                    return false;
                }
            }
            return true;
        }

        if (IsTzdbFixedFloating(schema.logical_type)) {
            Value cv;
            try {
                cv = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
            } catch (...) {
                return true;
            }
            if (cv.IsNull()) {
                return false;
            }
            double dv = 0.0;
            uint64_t raw_u64 = 0ULL;
            if (schema.logical_type == TZDB_TYPE_FLOAT && cv.type().id() == LogicalTypeId::FLOAT) {
                const float fv = cv.GetValueUnsafe<float>();
                dv = static_cast<double>(fv);
                uint32_t bits = 0u;
                std::memcpy(&bits, &fv, 4u);
                raw_u64 = static_cast<uint64_t>(bits);
            } else if (schema.logical_type == TZDB_TYPE_DOUBLE &&
                       cv.type().id() == LogicalTypeId::DOUBLE) {
                dv = cv.GetValueUnsafe<double>();
                std::memcpy(&raw_u64, &dv, 8u);
            } else {
                return true;
            }
            if (std::isnan(dv)) {
                return true;
            }
            if (zm.has_min_max && zm.is_floating && !std::isnan(zm.min_f64) &&
                !std::isnan(zm.max_f64)) {
                if (cmp_type == ExpressionType::COMPARE_EQUAL &&
                    (dv < zm.min_f64 || dv > zm.max_f64)) {
                    return false;
                }
                if (cmp_type == ExpressionType::COMPARE_LESSTHAN && zm.min_f64 >= dv) return false;
                if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO && zm.min_f64 > dv) {
                    return false;
                }
                // Fail open on >, >=, and !=: under DuckDB total-order float semantics,
                // NaN > finite is TRUE, while TZDB ZoneMap min/max ignores NaN values.
            }
            if (cmp_type == ExpressionType::COMPARE_EQUAL && dv != 0.0) {
                if (!tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(raw_u64))) {
                    return false;
                }
            }
            return true;
        }

        // Signed / unsigned fixed-width integral, temporal, bool, and decimal16/32/64.
        Value cv;
        try {
            cv = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
        } catch (...) {
            return true;
        }
        if (cv.IsNull()) {
            return false;
        }

        if (!zm.is_unsigned) {
            int64_t sv = 0LL;
            switch (cv.type().InternalType()) {
            case PhysicalType::INT8:
                sv = static_cast<int64_t>(cv.GetValueUnsafe<int8_t>());
                break;
            case PhysicalType::INT16:
                sv = static_cast<int64_t>(cv.GetValueUnsafe<int16_t>());
                break;
            case PhysicalType::INT32:
                sv = static_cast<int64_t>(cv.GetValueUnsafe<int32_t>());
                break;
            case PhysicalType::INT64:
                sv = cv.GetValueUnsafe<int64_t>();
                break;
            default:
                return true;
            }
            RgPredOp op = RG_PRED_UNKNOWN_KEEP;
            if (!MapExprCmpToRgPredOp(cmp_type, op)) return true;
            return EvalSignedOrUnsignedTzdbI64(zm, op, sv);
        }

        uint64_t uv = 0ULL;
        switch (cv.type().InternalType()) {
        case PhysicalType::BOOL:
            uv = cv.GetValueUnsafe<bool>() ? 1ULL : 0ULL;
            break;
        case PhysicalType::UINT8:
            uv = static_cast<uint64_t>(cv.GetValueUnsafe<uint8_t>());
            break;
        case PhysicalType::UINT16:
            uv = static_cast<uint64_t>(cv.GetValueUnsafe<uint16_t>());
            break;
        case PhysicalType::UINT32:
            uv = static_cast<uint64_t>(cv.GetValueUnsafe<uint32_t>());
            break;
        case PhysicalType::UINT64:
            uv = cv.GetValueUnsafe<uint64_t>();
            break;
        default:
            return true;
        }
        if (zm.has_min_max) {
            uint64_t mn_u = 0ULL;
            uint64_t mx_u = 0ULL;
            std::memcpy(&mn_u, &zm.min_i64, 8u);
            std::memcpy(&mx_u, &zm.max_i64, 8u);
            if (cmp_type == ExpressionType::COMPARE_EQUAL && (uv < mn_u || uv > mx_u)) return false;
            if (cmp_type == ExpressionType::COMPARE_NOTEQUAL && mn_u == uv && mx_u == uv) {
                return false;
            }
            if (cmp_type == ExpressionType::COMPARE_LESSTHAN && mn_u >= uv) return false;
            if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO && mn_u > uv) return false;
            if (cmp_type == ExpressionType::COMPARE_GREATERTHAN && mx_u <= uv) return false;
            if (cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO && mx_u < uv) return false;
        }
        if (cmp_type == ExpressionType::COMPARE_EQUAL &&
            !tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(uv))) {
            return false;
        }
        return true;
    }

    static inline bool EvalTableFilterOnTzdbChunk(const TableFilter &filter,
                                                  const TzdbColSchema &schema,
                                                  const TzdbChunkDesc &chunk,
                                                  const LogicalType &col_type) {
        const TzdbRgZoneMap &zm = chunk.zone_map;
        switch (filter.filter_type) {
        case TableFilterType::IS_NULL:
            return zm.null_count > 0ULL;
        case TableFilterType::IS_NOT_NULL:
            return chunk.row_count > 0u && chunk.validity_mode != TZDB_VAL_ALL_NULL &&
                   zm.null_count < chunk.row_count;
        case TableFilterType::OPTIONAL_FILTER: {
            const auto &opt = filter.Cast<OptionalFilter>();
            if (!opt.child_filter) {
                return true;
            }
            return EvalTableFilterOnTzdbChunk(*opt.child_filter, schema, chunk, col_type);
        }
        case TableFilterType::CONJUNCTION_AND: {
            const auto &conj = filter.Cast<ConjunctionAndFilter>();
            for (size_t i = 0; i < conj.child_filters.size(); ++i) {
                if (conj.child_filters[i] &&
                    !EvalTableFilterOnTzdbChunk(*conj.child_filters[i], schema, chunk, col_type)) {
                    return false;
                }
            }
            return true;
        }
        case TableFilterType::CONJUNCTION_OR: {
            const auto &conj = filter.Cast<ConjunctionOrFilter>();
            if (conj.child_filters.empty()) {
                return true;
            }
            for (size_t i = 0; i < conj.child_filters.size(); ++i) {
                if (!conj.child_filters[i] ||
                    EvalTableFilterOnTzdbChunk(*conj.child_filters[i], schema, chunk, col_type)) {
                    return true;
                }
            }
            return false;
        }
        case TableFilterType::CONSTANT_COMPARISON: {
            const auto &cf = filter.Cast<ConstantFilter>();
            return EvalTzdbComparisonValue(schema, chunk, cf.comparison_type, cf.constant,
                                           col_type);
        }
        case TableFilterType::IN_FILTER: {
            const auto &inf = filter.Cast<InFilter>();
            if (inf.values.empty()) {
                return false;
            }
            for (size_t i = 0; i < inf.values.size(); ++i) {
                if (EvalTzdbComparisonValue(schema, chunk, ExpressionType::COMPARE_EQUAL,
                                            inf.values[i], col_type)) {
                    return true;
                }
            }
            return false;
        }
        case TableFilterType::EXPRESSION_FILTER: {
            // Conservative VARCHAR LIKE / prefix / suffix / contains pruning via exact
            // chunk length upper-bound (`extra_u32_1`) and 8-byte prefix bounds.
            if (schema.logical_type != TZDB_TYPE_VARCHAR) {
                return true;
            }
            const auto &ef = filter.Cast<ExpressionFilter>();
            if (!ef.expr || ef.expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
                return true;
            }
            const auto &fn = ef.expr->Cast<BoundFunctionExpression>();
            // Strictly require 2-arg form on bare column reference (fail open on wrapped
            // expressions like lower(col), 3-arg LIKE ... ESCAPE ..., or NOT LIKE).
            if (fn.children.size() != 2u || !fn.children[0] ||
                fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF ||
                !fn.children[1] ||
                fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                return true;
            }
            const Value &pat_val = fn.children[1]->Cast<BoundConstantExpression>().value;
            if (pat_val.IsNull() || pat_val.type().id() != LogicalTypeId::VARCHAR) {
                return true;
            }
            if (chunk.row_count == 0u || chunk.validity_mode == TZDB_VAL_ALL_NULL ||
                zm.null_count >= chunk.row_count) {
                return false;
            }
            const std::string &pat = StringValue::Get(pat_val);
            const std::string fname = CanonicalFuncName(fn);
            if (fname == "contains" || fname == "suffix") {
                if (pat.size() > static_cast<size_t>(chunk.extra_u32_1)) {
                    return false;
                }
                return true;
            }
            if (fname == "prefix") {
                if (pat.size() > static_cast<size_t>(chunk.extra_u32_1)) {
                    return false;
                }
                if (zm.has_min_max && !pat.empty()) {
                    const uint32_t plen = static_cast<uint32_t>(pat.size());
                    const uint64_t p8_lo = tzdb_str_prefix8_be(
                        reinterpret_cast<const uint8_t *>(pat.data()), plen);
                    const uint64_t p8_hi =
                        (plen >= 8u) ? p8_lo : (p8_lo | ((1ULL << ((8u - plen) * 8u)) - 1ULL));
                    if (zm.max_str8 < p8_lo || zm.min_str8 > p8_hi) {
                        return false;
                    }
                }
                return true;
            }
            if (fname == "~~") {
                size_t min_bytes = 0u;
                size_t fixed_prefix = 0u;
                bool in_prefix = true;
                for (size_t i = 0; i < pat.size(); ++i) {
                    const char ch = pat[i];
                    if (ch == '%') {
                        in_prefix = false;
                        continue;
                    }
                    ++min_bytes;
                    if (ch == '_') {
                        in_prefix = false;
                    } else if (in_prefix) {
                        ++fixed_prefix;
                    }
                }
                if (min_bytes > static_cast<size_t>(chunk.extra_u32_1)) {
                    return false;
                }
                if (zm.has_min_max && fixed_prefix > 0u) {
                    const uint32_t plen = static_cast<uint32_t>(fixed_prefix);
                    const uint64_t p8_lo = tzdb_str_prefix8_be(
                        reinterpret_cast<const uint8_t *>(pat.data()), plen);
                    const uint64_t p8_hi =
                        (plen >= 8u) ? p8_lo : (p8_lo | ((1ULL << ((8u - plen) * 8u)) - 1ULL));
                    if (zm.max_str8 < p8_lo || zm.min_str8 > p8_hi) {
                        return false;
                    }
                }
                return true;
            }
            return true;
        }
        default:
            return true;
        }
    }

    static inline bool PruneRowGroupsTzdb(const TzdbTableHandle &tz,
                                          const std::vector<RgFilterPred> &preds,
                                          RowGroupPruneResult &out) {
        out.Clear();
        const uint32_t num_rgs = tz.rg_count();
        out.total_rgs = num_rgs;
        out.total_rows = tz.total_rows();
        out.surviving.reserve(num_rgs);

        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const uint32_t rc = tz.row_count(rg);
            if (rc == 0u) {
                out.pruned_rgs += 1u;
                continue;
            }
            bool keep = true;
            for (size_t p = 0; p < preds.size(); ++p) {
                const RgFilterPred &pred = preds[p];
                if (pred.op == RG_PRED_UNKNOWN_KEEP || pred.col_primary_idx >= tz.num_cols()) {
                    continue;
                }
                const uint32_t cidx = static_cast<uint32_t>(pred.col_primary_idx);
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                if (!EvalPredOnTzdbChunk(pred, tz.col_schema(cidx), cd)) {
                    keep = false;
                    break;
                }
                if (pred.op == RG_PRED_EQ &&
                    !TzdbSkipIndexMayMatchFixedI64(tz, cidx, rg, pred.val)) {
                    keep = false;
                    break;
                }
                if (pred.op == RG_PRED_IN &&
                    !TzdbSkipIndexMayMatchFixedInI64(tz, cidx, rg, pred.in_vals,
                                                     pred.seed_has_null,
                                                     cd.zone_map.null_count > 0ULL)) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                RowGroupInfo info;
                info.rg_idx = rg;
                info.row_start = tz.row_start(rg);
                info.row_count = rc;
                out.surviving.push_back(info);
                out.surviving_rows += static_cast<uint64_t>(rc);
            } else {
                out.pruned_rgs += 1u;
            }
        }
        return true;
    }

    static inline bool PruneRowGroupsFromTableFiltersTzdb(
        const TzdbTableHandle &tz, const TableFilterSet *table_filters,
        const vector<StorageIndex> &scan_column_ids, const vector<LogicalType> &scan_output_types,
        RowGroupPruneResult &out) {
        out.Clear();
        const uint32_t num_rgs = tz.rg_count();
        out.total_rgs = num_rgs;
        out.total_rows = tz.total_rows();

        struct BoundColFilter {
            uint32_t col_idx;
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
                    scan_column_ids[scan_col].GetPrimaryIndex() >= tz.num_cols()) {
                    continue;
                }
                BoundColFilter bf;
                bf.col_idx = static_cast<uint32_t>(scan_column_ids[scan_col].GetPrimaryIndex());
                bf.col_type = scan_output_types[scan_col];
                bf.filter = it->second.get();
                bound_filters.push_back(bf);
            }
        }

        out.surviving.reserve(num_rgs);
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const uint32_t rc = tz.row_count(rg);
            if (rc == 0u) {
                out.pruned_rgs += 1u;
                continue;
            }
            bool keep = true;
            for (size_t f = 0; f < bound_filters.size(); ++f) {
                const BoundColFilter &bf = bound_filters[f];
                if (!EvalTableFilterOnTzdbChunk(*bf.filter, tz.col_schema(bf.col_idx),
                                                tz.chunk(bf.col_idx, rg), bf.col_type) ||
                    !TzdbSkipIndexMayMatchTableFilter(tz, bf.col_idx, rg, *bf.filter,
                                                      bf.col_type)) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                RowGroupInfo info;
                info.rg_idx = rg;
                info.row_start = tz.row_start(rg);
                info.row_count = rc;
                out.surviving.push_back(info);
                out.surviving_rows += static_cast<uint64_t>(rc);
            } else {
                out.pruned_rgs += 1u;
            }
        }
        return true;
    }

    static inline bool PruneRowGroupsFromTableFiltersView(
        const RowGroupCollectionView &view, const TableFilterSet *table_filters,
        const vector<StorageIndex> &scan_column_ids, const vector<LogicalType> &scan_output_types,
        RowGroupPruneResult &out) {
        if (view.IsTzdb()) {
            return PruneRowGroupsFromTableFiltersTzdb(*view.Tzdb(), table_filters, scan_column_ids,
                                                      scan_output_types, out);
        }
        if (!view.Collection()) {
            out.Clear();
            return false;
        }
        return PruneRowGroupsFromTableFilters(*view.Collection(), table_filters, scan_column_ids,
                                              scan_output_types, out);
    }

    static inline bool PruneSurvivingByTzdbStringStats(const TzdbTableHandle &tz,
                                                       idx_t col_primary_idx,
                                                       bool require_nonempty, uint32_t min_len,
                                                       bool negate_like,
                                                       std::vector<RowGroupInfo> &surviving_inout,
                                                       uint64_t &surviving_rows_inout,
                                                       uint32_t &extra_pruned_out) {
        extra_pruned_out = 0u;
        if (surviving_inout.empty() || col_primary_idx >= tz.num_cols()) {
            return true;
        }
        const uint32_t cidx = static_cast<uint32_t>(col_primary_idx);
        if (tz.col_schema(cidx).logical_type != TZDB_TYPE_VARCHAR) {
            return true;
        }
        std::vector<RowGroupInfo> kept;
        kept.reserve(surviving_inout.size());
        uint64_t kept_rows = 0ULL;
        for (size_t i = 0; i < surviving_inout.size(); ++i) {
            const RowGroupInfo &info = surviving_inout[i];
            if (info.rg_idx >= tz.rg_count()) {
                kept.push_back(info);
                kept_rows += static_cast<uint64_t>(info.row_count);
                continue;
            }
            const TzdbChunkDesc &cd = tz.chunk(cidx, info.rg_idx);
            const bool all_null =
                (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                 cd.zone_map.null_count >= cd.row_count);
            bool keep = true;
            if (all_null) {
                // Both `col <> ''` and `col [NOT] LIKE ...` evaluate to NULL on all-NULL RGs.
                keep = false;
            } else if (require_nonempty && cd.extra_u32_1 == 0u) {
                keep = false;
            } else if (!negate_like && min_len > 0u && cd.extra_u32_1 < min_len) {
                keep = false;
            }
            if (keep) {
                kept.push_back(info);
                kept_rows += static_cast<uint64_t>(info.row_count);
            } else {
                extra_pruned_out += 1u;
            }
        }
        if (extra_pruned_out > 0u) {
            surviving_inout.swap(kept);
            surviving_rows_inout = kept_rows;
        }
        return true;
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

    static inline bool PruneRowGroupsFromTableFilters(
        ClientContext &ctx, DuckTableEntry &dt, const TableFilterSet *table_filters,
        const vector<StorageIndex> &scan_column_ids, const vector<LogicalType> &scan_output_types,
        RowGroupCollectionView &view_out, RowGroupPruneResult &out) {
        out.Clear();
        std::vector<StorageIndex> empty_cols;
        if (!view_out.Init(ctx, dt, empty_cols)) {
            return false;
        }
        return PruneRowGroupsFromTableFiltersView(view_out, table_filters, scan_column_ids,
                                                  scan_output_types, out);
    }

    static inline bool OrderRowGroupsForTopKTzdb(const TzdbTableHandle &tz,
                                                 idx_t order_col_primary_idx,
                                                 const LogicalType &order_col_type, bool descending,
                                                 bool nulls_first,
                                                 std::vector<RowGroupInfo> &surviving_inout) {
        (void)order_col_type;
        if (order_col_primary_idx >= tz.num_cols()) {
            return false;
        }
        const uint32_t cidx = static_cast<uint32_t>(order_col_primary_idx);
        const TzdbColSchema &sc = tz.col_schema(cidx);
        for (size_t i = 0; i < surviving_inout.size(); ++i) {
            RowGroupInfo &info = surviving_inout[i];
            if (info.rg_idx >= tz.rg_count()) {
                return false;
            }
            const TzdbChunkDesc &cd = tz.chunk(cidx, info.rg_idx);
            const TzdbRgZoneMap &zm = cd.zone_map;
            info.has_order_minmax = false;
            info.order_can_have_null = (zm.null_count > 0ULL);
            info.order_min = 0LL;
            info.order_max = 0LL;
            const bool all_null =
                (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                 zm.null_count >= cd.row_count);
            if (!all_null && zm.has_min_max && !zm.is_floating &&
                sc.logical_type != TZDB_TYPE_VARCHAR && sc.logical_type != TZDB_TYPE_HUGEINT) {
                if (zm.is_unsigned) {
                    uint64_t mn_u = 0ULL;
                    uint64_t mx_u = 0ULL;
                    std::memcpy(&mn_u, &zm.min_i64, 8u);
                    std::memcpy(&mx_u, &zm.max_i64, 8u);
                    const uint64_t lim =
                        static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
                    if (mn_u <= lim && mx_u <= lim && mn_u <= mx_u) {
                        info.has_order_minmax = true;
                        info.order_min = static_cast<int64_t>(mn_u);
                        info.order_max = static_cast<int64_t>(mx_u);
                    }
                } else if (zm.min_i64 <= zm.max_i64) {
                    info.has_order_minmax = true;
                    info.order_min = zm.min_i64;
                    info.order_max = zm.max_i64;
                }
            }
        }
        std::sort(surviving_inout.begin(), surviving_inout.end(),
                  TopKRowGroupOrderCmp(descending, nulls_first));
        return true;
    }

    static inline bool OrderRowGroupsForTopKView(const RowGroupCollectionView &view,
                                                 idx_t order_col_primary_idx,
                                                 const LogicalType &order_col_type, bool descending,
                                                 bool nulls_first,
                                                 std::vector<RowGroupInfo> &surviving_inout) {
        if (view.IsTzdb()) {
            return OrderRowGroupsForTopKTzdb(*view.Tzdb(), order_col_primary_idx, order_col_type,
                                             descending, nulls_first, surviving_inout);
        }
        if (!view.Collection()) {
            return false;
        }
        return OrderRowGroupsForTopK(*view.Collection(), order_col_primary_idx, order_col_type,
                                     descending, nulls_first, surviving_inout);
    }

    // O(num_rgs) zero-chunk-read ZoneMap summary working on ALL default `.tzdb` files (no
    // AGG_STATS required). Always populates exact `total_rows` & `valid_count` (`COUNT(*)` /
    // `COUNT(col)` for every type including VARCHAR/float); populates exact `MIN`/`MAX` for
    // signed/unsigned fixed non-float columns (`<= 8B`) and fails closed (`has_minmax = false`)
    // on floats (NaN safety), VARCHAR, and HUGEINT. Pass `rg_ids_or_null` to restrict to a
    // verified `ALL_MATCH` RG subset.
    static inline bool ComputeTableZoneMapSummaryTzdb(
        const TzdbTableHandle &tz, idx_t col_primary_idx, const LogicalType &col_type,
        TableZoneMapSummary &out, const std::vector<uint32_t> *rg_ids_or_null = nullptr) {
        (void)col_type;
        out = TableZoneMapSummary();
        if (col_primary_idx >= tz.num_cols()) {
            return false;
        }
        const uint32_t cidx = static_cast<uint32_t>(col_primary_idx);
        const TzdbColSchema &sc = tz.col_schema(cidx);
        const bool minmax_eligible =
            (sc.logical_type != TZDB_TYPE_VARCHAR && sc.logical_type != TZDB_TYPE_HUGEINT &&
             sc.type_width > 0u && sc.type_width <= 8u && !IsTzdbFixedFloating(sc.logical_type));
        const bool col_unsigned = minmax_eligible && !IsTzdbFixedSigned(sc.logical_type);
        out.is_unsigned = col_unsigned;

        const uint32_t num_rgs = tz.rg_count();
        const size_t n_iter = rg_ids_or_null ? rg_ids_or_null->size() : static_cast<size_t>(num_rgs);
        bool have_any_nonnull_rg = false;
        bool minmax_ok = minmax_eligible;
        for (size_t i = 0u; i < n_iter; ++i) {
            const uint32_t rg = rg_ids_or_null ? (*rg_ids_or_null)[i] : static_cast<uint32_t>(i);
            if (rg >= num_rgs) {
                out = TableZoneMapSummary();
                return false;
            }
            const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
            const TzdbRgZoneMap &zm = cd.zone_map;
            out.total_rgs += 1u;
            out.total_rows += static_cast<uint64_t>(cd.row_count);
            if (cd.row_count == 0u) {
                continue;
            }
            if (zm.null_count > static_cast<uint64_t>(cd.row_count)) {
                out = TableZoneMapSummary();
                return false;
            }
            const bool all_null =
                (cd.validity_mode == TZDB_VAL_ALL_NULL || zm.null_count >= cd.row_count);
            const uint64_t rg_nulls =
                all_null ? static_cast<uint64_t>(cd.row_count) : zm.null_count;
            if (rg_nulls > 0ULL) {
                out.can_have_null = true;
            }
            if (all_null) {
                continue;
            }
            out.can_have_no_null = true;
            out.valid_count += static_cast<uint64_t>(cd.row_count) - rg_nulls;
            if (!minmax_ok) {
                continue;
            }
            if (!zm.has_min_max || zm.is_floating || (zm.is_unsigned != 0u) != col_unsigned) {
                minmax_ok = false;
                continue;
            }
            if (col_unsigned) {
                uint64_t mn_u = 0ULL;
                uint64_t mx_u = 0ULL;
                std::memcpy(&mn_u, &zm.min_i64, 8u);
                std::memcpy(&mx_u, &zm.max_i64, 8u);
                if (mn_u > mx_u) {
                    minmax_ok = false;
                    continue;
                }
                if (!have_any_nonnull_rg) {
                    out.min_u64 = mn_u;
                    out.max_u64 = mx_u;
                    have_any_nonnull_rg = true;
                } else {
                    if (mn_u < out.min_u64) out.min_u64 = mn_u;
                    if (mx_u > out.max_u64) out.max_u64 = mx_u;
                }
            } else {
                if (zm.min_i64 > zm.max_i64) {
                    minmax_ok = false;
                    continue;
                }
                if (!have_any_nonnull_rg) {
                    out.min_val = zm.min_i64;
                    out.max_val = zm.max_i64;
                    have_any_nonnull_rg = true;
                } else {
                    if (zm.min_i64 < out.min_val) out.min_val = zm.min_i64;
                    if (zm.max_i64 > out.max_val) out.max_val = zm.max_i64;
                }
            }
        }
        if (!rg_ids_or_null && out.total_rows != tz.total_rows()) {
            out = TableZoneMapSummary();
            return false;
        }
        out.has_valid_count = true;
        if (minmax_ok && have_any_nonnull_rg) {
            if (col_unsigned) {
                const uint64_t lim = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
                if (out.min_u64 <= lim && out.max_u64 <= lim) {
                    out.min_val = static_cast<int64_t>(out.min_u64);
                    out.max_val = static_cast<int64_t>(out.max_u64);
                }
            }
            out.has_minmax = true;
        } else {
            out.has_minmax = false;
        }
        out.valid = true;
        return true;
    }

    static inline bool ComputeTableZoneMapSummaryView(
        const RowGroupCollectionView &view, idx_t col_primary_idx, const LogicalType &col_type,
        TableZoneMapSummary &out, const std::vector<uint32_t> *rg_ids_or_null = nullptr) {
        if (view.IsTzdb()) {
            return ComputeTableZoneMapSummaryTzdb(*view.Tzdb(), col_primary_idx, col_type, out,
                                                  rg_ids_or_null);
        }
        if (!view.Collection() || rg_ids_or_null != nullptr) {
            out = TableZoneMapSummary();
            return false;
        }
        return ComputeTableZoneMapSummary(*view.Collection(), col_primary_idx, col_type, out);
    }

    struct TableAggSummary {
        bool valid;
        bool has_sum;
        bool has_empty_str_count;
        bool is_unsigned;
        uint32_t total_rgs;
        uint64_t total_rows;
        uint64_t valid_count;
        uint64_t sum_lo;
        int64_t sum_hi;
        uint64_t empty_str_count;

        TableAggSummary()
            : valid(false),
              has_sum(false),
              has_empty_str_count(false),
              is_unsigned(false),
              total_rgs(0u),
              total_rows(0ULL),
              valid_count(0ULL),
              sum_lo(0ULL),
              sum_hi(0LL),
              empty_str_count(0ULL) {}
    };

    // O(num_rgs) zero-chunk-read aggregate summary on opt-in `AGG_STATS` `.tzdb` files
    // (`tz.has_agg_stats() == true`). Computes exact 128-bit SUM/AVG for fixed non-float
    // columns (`<= 8B`) and exact `empty_str_count` for VARCHAR columns across either the full
    // table or a verified `ALL_MATCH` RG subset.
    static inline bool ComputeTableAggSummaryTzdb(
        const TzdbTableHandle &tz, idx_t col_primary_idx, const LogicalType &col_type,
        TableAggSummary &out, const std::vector<uint32_t> *rg_ids_or_null = nullptr) {
        (void)col_type;
        out = TableAggSummary();
        if (!tz.has_agg_stats() || col_primary_idx >= tz.num_cols()) {
            return false;
        }
        const uint32_t cidx = static_cast<uint32_t>(col_primary_idx);
        const TzdbColSchema &sc = tz.col_schema(cidx);
        const uint32_t num_rgs = tz.rg_count();
        const size_t n_iter = rg_ids_or_null ? rg_ids_or_null->size() : static_cast<size_t>(num_rgs);

        if (sc.logical_type == TZDB_TYPE_VARCHAR) {
            uint64_t emp_cnt = 0ULL;
            for (size_t i = 0u; i < n_iter; ++i) {
                const uint32_t rg =
                    rg_ids_or_null ? (*rg_ids_or_null)[i] : static_cast<uint32_t>(i);
                if (rg >= num_rgs) {
                    out = TableAggSummary();
                    return false;
                }
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                const TzdbRgAggStats &st = tz.agg_stats(cidx, rg);
                out.total_rgs += 1u;
                out.total_rows += static_cast<uint64_t>(cd.row_count);
                if (cd.row_count == 0u) continue;
                if (cd.zone_map.null_count > static_cast<uint64_t>(cd.row_count)) {
                    out = TableAggSummary();
                    return false;
                }
                const bool all_null =
                    (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.zone_map.null_count >= cd.row_count);
                if (all_null) continue;
                const uint64_t vrows = static_cast<uint64_t>(cd.row_count) - cd.zone_map.null_count;
                if ((st.flags & TZDB_RG_AGG_FLAG_HAS_EXT_CNT) == 0u || st.empty_str_count > vrows) {
                    out = TableAggSummary();
                    return false;
                }
                out.valid_count += vrows;
                emp_cnt += st.empty_str_count;
            }
            if (!rg_ids_or_null && out.total_rows != tz.total_rows()) {
                out = TableAggSummary();
                return false;
            }
            out.empty_str_count = emp_cnt;
            out.has_empty_str_count = true;
            out.valid = true;
            return true;
        }

        if (sc.logical_type == TZDB_TYPE_HUGEINT || sc.type_width == 0u || sc.type_width > 8u ||
            IsTzdbFixedFloating(sc.logical_type)) {
            return false;
        }
        const bool is_unsigned = !IsTzdbFixedSigned(sc.logical_type);
        out.is_unsigned = is_unsigned;
        uint64_t acc_lo = 0ULL;
        int64_t acc_hi = 0LL;
        for (size_t i = 0u; i < n_iter; ++i) {
            const uint32_t rg = rg_ids_or_null ? (*rg_ids_or_null)[i] : static_cast<uint32_t>(i);
            if (rg >= num_rgs) {
                out = TableAggSummary();
                return false;
            }
            const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
            const TzdbRgAggStats &st = tz.agg_stats(cidx, rg);
            out.total_rgs += 1u;
            out.total_rows += static_cast<uint64_t>(cd.row_count);
            if (cd.row_count == 0u) continue;
            if (cd.zone_map.null_count > static_cast<uint64_t>(cd.row_count)) {
                out = TableAggSummary();
                return false;
            }
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.zone_map.null_count >= cd.row_count) {
                continue;
            }
            if ((st.flags & TZDB_RG_AGG_FLAG_HAS_SUM) == 0u ||
                (st.flags & TZDB_RG_AGG_FLAG_SUM_F64) != 0u) {
                out = TableAggSummary();
                return false;
            }
            out.valid_count += static_cast<uint64_t>(cd.row_count) - cd.zone_map.null_count;
            const uint64_t old_lo = acc_lo;
            acc_lo += st.sum_lo;
            const int64_t carry = (acc_lo < old_lo) ? 1LL : 0LL;
            if (is_unsigned) {
                const uint64_t uhi = static_cast<uint64_t>(acc_hi);
                const uint64_t rhi = static_cast<uint64_t>(st.sum_hi);
                const uint64_t lim = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
                if (uhi > lim || rhi > lim - uhi ||
                    static_cast<uint64_t>(carry) > lim - uhi - rhi) {
                    out = TableAggSummary();
                    return false;
                }
                acc_hi = static_cast<int64_t>(uhi + rhi + static_cast<uint64_t>(carry));
            } else {
                if (st.sum_hi > 0LL && acc_hi > std::numeric_limits<int64_t>::max() - st.sum_hi) {
                    out = TableAggSummary();
                    return false;
                }
                if (st.sum_hi < 0LL && acc_hi < std::numeric_limits<int64_t>::min() - st.sum_hi) {
                    out = TableAggSummary();
                    return false;
                }
                const int64_t tmp_hi = acc_hi + st.sum_hi;
                if (carry > 0LL && tmp_hi == std::numeric_limits<int64_t>::max()) {
                    out = TableAggSummary();
                    return false;
                }
                acc_hi = tmp_hi + carry;
            }
        }
        if (!rg_ids_or_null && out.total_rows != tz.total_rows()) {
            out = TableAggSummary();
            return false;
        }
        out.sum_lo = acc_lo;
        out.sum_hi = acc_hi;
        out.has_sum = true;
        out.valid = true;
        return true;
    }

    static inline bool ComputeTableAggSummaryView(
        const RowGroupCollectionView &view, idx_t col_primary_idx, const LogicalType &col_type,
        TableAggSummary &out, const std::vector<uint32_t> *rg_ids_or_null = nullptr) {
        if (!view.IsTzdb()) {
            out = TableAggSummary();
            return false;
        }
        return ComputeTableAggSummaryTzdb(*view.Tzdb(), col_primary_idx, col_type, out,
                                          rg_ids_or_null);
    }

    // Exact O(num_rgs) filtered COUNT(*) evaluation using per-RG zone-map bounds and
    // boundary-value frequencies (min_count / max_count). Returns false if any RG contains
    // interior values requiring a data scan.
    static inline bool ComputeFilteredCountTzdb(const TzdbTableHandle &tz, idx_t col_primary_idx,
                                                const LogicalType &col_type, RgPredOp pred_op,
                                                int64_t cmp_val, uint64_t &out_count,
                                                uint32_t &out_total_rgs) {
        (void)col_type;
        out_count = 0ULL;
        out_total_rgs = 0u;
        if (col_primary_idx >= tz.num_cols()) {
            return false;
        }
        if (pred_op != RG_PRED_EQ && pred_op != RG_PRED_NE && pred_op != RG_PRED_LT &&
            pred_op != RG_PRED_LE && pred_op != RG_PRED_GT && pred_op != RG_PRED_GE) {
            return false;
        }
        const uint32_t cidx = static_cast<uint32_t>(col_primary_idx);
        const TzdbColSchema &sc = tz.col_schema(cidx);
        if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.logical_type == TZDB_TYPE_HUGEINT ||
            sc.type_width == 0u || sc.type_width > 8u || IsTzdbFixedFloating(sc.logical_type)) {
            return false;
        }
        const bool has_agg = tz.has_agg_stats();
        const uint32_t num_rgs = tz.rg_count();
        uint64_t seen_rows = 0ULL;
        uint64_t matched = 0ULL;
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
            const TzdbRgZoneMap &zm = cd.zone_map;
            seen_rows += static_cast<uint64_t>(cd.row_count);
            if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                zm.null_count >= cd.row_count) {
                continue;
            }
            if (!zm.has_min_max || zm.is_floating) {
                return false;
            }
            const uint64_t valid_rows = static_cast<uint64_t>(cd.row_count) - zm.null_count;
            int64_t mn = 0LL;
            int64_t mx = 0LL;
            if (zm.is_unsigned) {
                uint64_t mn_u = 0ULL, mx_u = 0ULL;
                std::memcpy(&mn_u, &zm.min_i64, 8u);
                std::memcpy(&mx_u, &zm.max_i64, 8u);
                const uint64_t lim = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
                if (mn_u > lim || mx_u > lim || mn_u > mx_u) return false;
                mn = static_cast<int64_t>(mn_u);
                mx = static_cast<int64_t>(mx_u);
            } else {
                if (zm.min_i64 > zm.max_i64) return false;
                mn = zm.min_i64;
                mx = zm.max_i64;
            }

            // 1. All-pass / all-fail from pure min/max bounds (even without ext counts).
            if (pred_op == RG_PRED_EQ) {
                if (cmp_val < mn || cmp_val > mx) continue;
                if (mn == mx) { matched += valid_rows; continue; }
            } else if (pred_op == RG_PRED_NE) {
                if (cmp_val < mn || cmp_val > mx) { matched += valid_rows; continue; }
                if (mn == mx) continue;
            } else if (pred_op == RG_PRED_LT) {
                if (mx < cmp_val) { matched += valid_rows; continue; }
                if (mn >= cmp_val) continue;
            } else if (pred_op == RG_PRED_LE) {
                if (mx <= cmp_val) { matched += valid_rows; continue; }
                if (mn > cmp_val) continue;
            } else if (pred_op == RG_PRED_GT) {
                if (mn > cmp_val) { matched += valid_rows; continue; }
                if (mx <= cmp_val) continue;
            } else if (pred_op == RG_PRED_GE) {
                if (mn >= cmp_val) { matched += valid_rows; continue; }
                if (mx < cmp_val) continue;
            }

            // 2. Exact boundary frequency resolution when cmp_val == mn or cmp_val == mx.
            if (!has_agg) return false;
            const TzdbRgAggStats &st = tz.agg_stats(cidx, rg);
            if ((st.flags & TZDB_RG_AGG_FLAG_HAS_EXT_CNT) == 0u ||
                st.min_count > valid_rows || st.max_count > valid_rows) {
                return false;
            }
            if (cmp_val == mn) {
                if (pred_op == RG_PRED_EQ || pred_op == RG_PRED_LE) {
                    matched += st.min_count;
                    continue;
                }
                if (pred_op == RG_PRED_NE || pred_op == RG_PRED_GT) {
                    matched += (valid_rows - st.min_count);
                    continue;
                }
            }
            if (cmp_val == mx) {
                if (pred_op == RG_PRED_EQ || pred_op == RG_PRED_GE) {
                    matched += st.max_count;
                    continue;
                }
                if (pred_op == RG_PRED_NE || pred_op == RG_PRED_LT) {
                    matched += (valid_rows - st.max_count);
                    continue;
                }
            }
            return false;
        }
        if (seen_rows != tz.total_rows()) return false;
        out_count = matched;
        out_total_rgs = num_rgs;
        return true;
    }

    static inline bool ComputeFilteredCountView(const RowGroupCollectionView &view,
                                                idx_t col_primary_idx, const LogicalType &col_type,
                                                RgPredOp pred_op, int64_t cmp_val,
                                                uint64_t &out_count, uint32_t &out_total_rgs) {
        if (!view.IsTzdb()) return false;
        return ComputeFilteredCountTzdb(*view.Tzdb(), col_primary_idx, col_type, pred_op, cmp_val,
                                        out_count, out_total_rgs);
    }
};

} // namespace tenzza
} // namespace duckdb
