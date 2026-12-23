// SPDX-License-Identifier: Apache-2.0
// Shared internal types, constants, inline helpers, and cross-TU operator
// declarations for modular FragmentExecutor operators (ops_*.cpp).
// Strict -std=c++11.
#pragma once

#include "planner/expr_program_lowerer.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

// Host-backed tiny table helpers (defined in fragment_executor.cpp).
bool IsHostBackedTable(const DeviceTable &tbl);
shared_ptr<ColumnDataCollection> GetHostBackedCollection(const ExecRuntimeState &state,
                                                         const DeviceTable &tbl);
DeviceTable MakeHostBackedTable(ExecRuntimeState &state,
                                      shared_ptr<ColumnDataCollection> collection,
                                      const vector<ColumnBinding> &bindings);
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

// Cross-TU public operator helpers.
bool TryExecuteTopNOverJoin(ExecRuntimeState &state, const ExecNode &topn_node,
                            DeviceTable &out_table);
bool TryEvaluateConjunctionToRowIdsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site,
                                         const DeviceBuffer *d_init_row_ids_or_null,
                                         uint64_t init_row_count,
                                         DeviceBuffer &d_surv_ids_out,
                                         uint64_t &surviving_out);
bool TryEvalVNativeEmptyPredToBitmaskOnGpu(const DeviceColumn &col, bool want_non_empty,
                                           int32_t device_id, DeviceBuffer &bitmask_out);
bool TryExecuteHostProjectionOnCollection(ExecRuntimeState &state, const ExecNode &node,
                                          const ColumnDataCollection &in_coll,
                                          const vector<ColumnBinding> &in_bindings,
                                          ColumnDataCollection &out_collection);
bool TryExecuteTinyHostProjectionToCollection(ExecRuntimeState &state, const ExecNode &node,
                                              const DeviceTable &input,
                                              ColumnDataCollection &out_collection);
uint64_t EstimateGroupedAggNdv(ExecRuntimeState &state, const ExecNode &agg_node,
                               uint64_t input_row_count);

namespace ops_detail {

typedef int32_t (*TenzzaSortMultiKeyFilteredFn)(const TenzzaTableDesc *,
                                                const TenzzaSortPlanDesc *,
                                                const uint64_t *,
                                                uint32_t *,
                                                uint64_t *,
                                                int32_t);

struct SortV2FilteredApi {
    bool resolved;
    TenzzaSortMultiKeyFilteredFn multi_key_filtered;

    SortV2FilteredApi() : resolved(false), multi_key_filtered(nullptr) {}
    bool Available() const { return multi_key_filtered != nullptr; }
};

static const uint32_t kS1LdAggFlagSumLenUtf8 = 1u;

static const uint32_t kS1LdAggFlagSumLenBytes = 2u;

static const uint32_t kS1LdAggFlagMinSrc = 4u;

static const uint32_t kS1LdAggFlagMaxSrc = 8u;

static const uint32_t kS1LdAggFlagFilterNeqEmpty = 16u;

struct S1LocalDictSliceAggSpecAbi {
    int32_t xform_op_kind;
    uint32_t agg_flags;
    uint64_t min_group_count;
    const TenzzaDelimitedCaptureSpec *capture_or_null;
    const TenzzaStringSliceDesc *slice_or_null;
    int32_t pred_op_kind;
    uint32_t _pad;
    const TenzzaLikePatternDesc *pred_pattern_or_null;
    uint8_t collation_is_non_binary;
    uint8_t _pad2[7];
};

static_assert(sizeof(S1LocalDictSliceAggSpecAbi) == 56u,
              "S1LocalDictSliceAggSpecAbi must match TenzzaLocalDictSliceAggSpec C ABI size");

static_assert(offsetof(S1LocalDictSliceAggSpecAbi, agg_flags) == 4u,
              "S1LocalDictSliceAggSpecAbi::agg_flags offset mismatch");

static_assert(offsetof(S1LocalDictSliceAggSpecAbi, min_group_count) == 8u,
              "S1LocalDictSliceAggSpecAbi::min_group_count offset mismatch");

static_assert(offsetof(S1LocalDictSliceAggSpecAbi, capture_or_null) == 16u,
              "S1LocalDictSliceAggSpecAbi::capture_or_null offset mismatch");

static_assert(offsetof(S1LocalDictSliceAggSpecAbi, slice_or_null) == 24u,
              "S1LocalDictSliceAggSpecAbi::slice_or_null offset mismatch");

static_assert(offsetof(S1LocalDictSliceAggSpecAbi, pred_op_kind) == 32u,
              "S1LocalDictSliceAggSpecAbi::pred_op_kind offset mismatch");

static_assert(offsetof(S1LocalDictSliceAggSpecAbi, pred_pattern_or_null) == 40u,
              "S1LocalDictSliceAggSpecAbi::pred_pattern_or_null offset mismatch");

static_assert(offsetof(S1LocalDictSliceAggSpecAbi, collation_is_non_binary) == 48u,
              "S1LocalDictSliceAggSpecAbi::collation_is_non_binary offset mismatch");

typedef int32_t (*TenzzaLocalDictSliceGroupAggFn)(const TenzzaColumnView *,
                                                  const S1LocalDictSliceAggSpecAbi *,
                                                  uint64_t *,
                                                  TenzzaColumnView *,
                                                  uint64_t **,
                                                  uint64_t **,
                                                  TenzzaColumnView *,
                                                  TenzzaColumnView *,
                                                  int32_t);

typedef int32_t (*TenzzaLocalDictCountPredFn)(const TenzzaColumnView *,
                                              int32_t,
                                              const TenzzaLikePatternDesc *,
                                              uint64_t *,
                                              int32_t);

struct S1LocalDictAggApi {
    bool resolved;
    TenzzaLocalDictSliceGroupAggFn slice_group_agg;
    TenzzaLocalDictCountPredFn count_pred;

    S1LocalDictAggApi()
        : resolved(false), slice_group_agg(nullptr), count_pred(nullptr) {}

    bool HasSliceGroupAgg() const { return slice_group_agg != nullptr; }
    bool HasCountPred() const { return count_pred != nullptr; }
};

struct PreparedAggItem {
    TenzzaAggOpKind agg_op;
    uint32_t value_col_idx;
    bool has_value_col;
    bool has_filter_mask;
    uint8_t decimal_post_scale;
    uint8_t val_transform;
    LogicalType return_type;
    TenzzaDType kernel_out_dtype;
    uint64_t varchar_out_cap;
    DeviceBuffer filter_bitmask;

    PreparedAggItem()
        : agg_op(TENZZA_AGG_OP_COUNT_STAR),
          value_col_idx(0u),
          has_value_col(false),
          has_filter_mask(false),
          decimal_post_scale(0u),
          val_transform(static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY)),
          return_type(LogicalType::BIGINT),
          kernel_out_dtype(TENZZA_DTYPE_I64),
          varchar_out_cap(0ULL) {}
};

struct GroupedAggExecOptions {
    uint64_t estimated_ndv;
    bool has_limit;
    uint64_t limit_k;
    uint64_t offset_m;
    uint32_t order_by_agg_idx;
    bool order_desc;
    uint64_t min_group_count;
    uint8_t sec_tiebreak_flags;
    uint8_t sec_tiebreak_key_idx;

    GroupedAggExecOptions()
        : estimated_ndv(0ULL),
          has_limit(false),
          limit_k(0ULL),
          offset_m(0ULL),
          order_by_agg_idx(std::numeric_limits<uint32_t>::max()),
          order_desc(false),
          min_group_count(0ULL),
          sec_tiebreak_flags(0u),
          sec_tiebreak_key_idx(0u) {}
};

struct CapturedAggWorkTable {
    DeviceTable work_table;
    std::vector<PreparedAggItem> items;
    bool valid;

    CapturedAggWorkTable() : valid(false) {}
};

inline bool IsExprEligibleForCse(const Expression &expr) {
    return !expr.IsVolatile() && !expr.HasSubquery();
}

static const uint64_t kLazyVarcharBitmaskMinRows = 524288ULL;

static const uint64_t kMaxDirectRowIdsCompactVarcharRows = 4000000ULL;

static const uint64_t kDirectVarcharPredMinFixedRows = 131072ULL;

static const uint64_t kMaxCachedFilterRowIdsBytes = 32ULL << 20;

inline TenzzaTableDesc BuildSortOrKeyTableDescFlexSafe(
    DeviceTable &tbl, int32_t device_id, std::vector<TenzzaColumnView> &views_out) {
    views_out.clear();
    views_out.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].IsNativeNested()) {
            tbl.columns[c] = EncodeNativeNestedSortKeyOnGpu(tbl.columns[c], device_id);
        } else if (tbl.columns[c].IsTransientDict() && !tbl.columns[c].dict_is_canonical) {
            tbl.columns[c] = CanonicalizeTransientDictOnGpu(tbl.columns[c], device_id);
        } else if (tbl.columns[c].IsIndexedStoreRef() && !tbl.columns[c].CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(tbl.columns[c], device_id);
        }
        views_out.push_back(tbl.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.num_cols = static_cast<uint32_t>(views_out.size());
    desc.row_count = tbl.row_count;
    desc.cols = views_out.empty() ? nullptr : &views_out[0];
    return desc;
}

inline void ShareFilterBitmaskMeta(const DeviceTable &src, DeviceTable &dst) {
    dst.has_filter_bitmask = src.has_filter_bitmask;
    if (src.has_filter_bitmask) {
        dst.filter_bitmask = src.filter_bitmask.Share();
        dst.has_filter_surviving_count = src.has_filter_surviving_count;
        dst.filter_surviving_count = src.filter_surviving_count;
        if (!src.filter_surviving_row_ids.Empty()) {
            dst.filter_surviving_row_ids = src.filter_surviving_row_ids.Share();
        } else {
            dst.filter_surviving_row_ids.Reset();
        }
    } else {
        dst.filter_bitmask.Reset();
        dst.has_filter_surviving_count = false;
        dst.filter_surviving_count = 0ULL;
        dst.filter_surviving_row_ids.Reset();
    }
}

inline bool IsComputedVarcharExpr(const Expression &expr, const DeviceTable &input) {
    if (expr.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const ExpressionClass ecls = expr.GetExpressionClass();
    if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < input.columns.size() &&
            input.columns[col_idx].logical_type == cr.return_type) {
            return false;
        }
    } else if (ecls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < input.columns.size() &&
            input.columns[br.index].logical_type == br.return_type) {
            return false;
        }
    }
    return true;
}

struct CseExprKeyHash {
    size_t operator()(const Expression *e) const {
        return (e != nullptr) ? static_cast<size_t>(e->Hash()) : 0u;
    }
};

struct CseExprKeyEqual {
    bool operator()(const Expression *a, const Expression *b) const {
        if (a == b) {
            return true;
        }
        return a != nullptr && b != nullptr && a->Equals(*b);
    }
};

inline uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(b.column_index);
}

struct CostOrderedConjResult {
    bool handled;
    bool is_row_ids;
    bool has_surviving;
    uint64_t surviving;
    DeviceBuffer d_row_ids;
    DeviceBuffer bitmask;

    CostOrderedConjResult()
        : handled(false), is_row_ids(false), has_surviving(false), surviving(0ULL) {}
};

#ifdef TENZZA_PACKED_VARCHAR_130
struct StoreScanSource {
    std::shared_ptr<TzdbTableHandle> tz;
    DuckTableEntry *dt;
    uint64_t table_hash;
    uint64_t total_rows;
    const TenzzaColumnStoreAPI *store;

    StoreScanSource() : dt(nullptr), table_hash(0ULL), total_rows(0ULL), store(nullptr) {}
};

struct StoreColSpec {
    StorageIndex storage_idx;
    uint32_t cidx;
    LogicalType logical_type;
    TenzzaDType dtype;
    bool is_varchar;
    bool is_row_id;

    StoreColSpec() : cidx(0u), dtype(TENZZA_DTYPE_I64), is_varchar(false), is_row_id(false) {}
};

struct CondZeroLitVarcharCaseSpec {
    bool active;
    const Expression *when_expr;
    size_t src_slot;
    bool col_on_then;
    bool lit_is_null;

    CondZeroLitVarcharCaseSpec()
        : active(false),
          when_expr(nullptr),
          src_slot(0u),
          col_on_then(true),
          lit_is_null(false) {}
};

struct SingleVarcharS1FilterInfo {
    bool has_col;
    StoreColSpec col_spec;
    bool has_neq_empty;
    bool has_s1_pred;
    LoweredStringOp s1_op;

    SingleVarcharS1FilterInfo() : has_col(false), has_neq_empty(false), has_s1_pred(false) {}
};

#endif // TENZZA_PACKED_VARCHAR_130

enum LocalDictAggKind {
    LD_AGG_COUNT_STAR = 0,
    LD_AGG_COUNT = 1,
    LD_AGG_COUNT_DISTINCT = 2,
    LD_AGG_SUM_I128 = 3,
    LD_AGG_SUM_F64 = 4,
    LD_AGG_AVG = 5,
    LD_AGG_MIN = 6,
    LD_AGG_MAX = 7,
};

struct LocalDictPreAggPlan {
    const ExecNode *base_child;
    const ExecNode *below_filter;              // Optional single-col FILTER below below_projs
    std::vector<const ExecNode *> below_projs; // [0] = closest to AGGREGATE
    std::vector<std::vector<size_t>> needed_proj_slots;
    size_t target_base_col_idx;
    bool synthetic_count;
    bool has_computed_expr;
    size_t total_rewritten_aggs;
    std::vector<LocalDictAggKind> agg_kinds;
    std::vector<LogicalType> agg_return_types;
    std::vector<TenzzaDType> agg_minmax_dtypes;

    LocalDictPreAggPlan()
        : base_child(nullptr),
          below_filter(nullptr),
          target_base_col_idx(0u),
          synthetic_count(false),
          has_computed_expr(false),
          total_rewritten_aggs(0u) {}
};

inline bool IsBareColumnOrBoundRef(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    return cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF;
}

const SortV2FilteredApi &GetSortV2FilteredApi();

const S1LocalDictAggApi &GetS1LocalDictAggApi();

DeviceTable MakeEmptyTableFromSchema(const vector<LogicalType> &types,
                                        const vector<ColumnBinding> &bindings,
                                        int32_t device_id);

bool TryParseForcedAggVariant(const std::string &forced, int32_t &out_hint);

bool IsAggOpEligibleForVarcharLenTransform(TenzzaAggOpKind op);

bool TryExtractVarcharLenAggInput(const Expression &expr,
                                  const vector<ColumnBinding> &in_bindings,
                                  const std::vector<LogicalType> &in_types,
                                  uint32_t &src_col_idx_out, uint8_t &val_transform_out);

bool TryCountBoolTrueOnGpu(ExecRuntimeState &state, const DeviceColumn &bool_col,
                           uint64_t &count_out);

bool TryCountBitmaskSetBitsOnGpu(ExecRuntimeState &state, const DeviceBuffer &bitmask,
                                 uint64_t row_count, uint64_t &count_out);

DeviceBuffer PackAndIntersectBoolWithBitmaskOnGpu(ExecRuntimeState &state,
                                                     const DeviceColumn &bool_col,
                                                     const DeviceBuffer &existing_bits);

void RunGroupedAggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table,
                            const std::vector<TenzzaAggKeySpec> &key_specs,
                            const std::vector<TenzzaAggSpec> &agg_specs,
                            const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TenzzaDType> &out_agg_dtypes,
                            const std::vector<uint64_t> &out_agg_varchar_caps,
                            int32_t variant_hint, bool materialize_keys,
                            const GroupedAggExecOptions *opts_or_null,
                            DeviceBuffer &d_rep_row_ids_out,
                            std::vector<DeviceColumn> &out_key_cols,
                            std::vector<DeviceColumn> &out_agg_cols,
                            TenzzaAggResultDesc &final_res,
                            const TenzzaAggFusedExprInput *fused_expr_or_null = nullptr,
                            const std::vector<LogicalType> *fused_key_types_or_null = nullptr,
                            const std::vector<TenzzaDType> *fused_key_dtypes_or_null = nullptr,
                            bool *unsupported_out = nullptr);

bool CollectExprRefsRecursive(const Expression &expr,
                              std::unordered_set<uint64_t> &bindings_out,
                              std::unordered_set<idx_t> &ref_indices_out,
                              bool &has_outer_or_bad_ref);

bool RemapBoundRefsInPlace(Expression &expr,
                           const std::unordered_map<idx_t, idx_t> &ref_remap);

bool IsTableFilterGpuExprSafe(const TableFilter &tf, int depth);

bool IsTableFilterNoOpOptional(const TableFilter &tf, int depth);

unique_ptr<Expression> TableFilterToGpuExpression(const TableFilter &tf, const Expression &col_ref,
                                                  int depth, bool &is_noop_out);

void FlattenConjunctionAndExprs(const Expression &expr, std::vector<const Expression *> &out);

const Expression *UnwrapStrictColArg(const Expression &expr);

void PruneRedundantIsNotNullPreds(vector<unique_ptr<Expression>> &preds_io,
                                  const std::unordered_map<uint64_t, uint64_t> &bind_to_key,
                                  const std::vector<uint64_t> &slot_to_key,
                                  const std::unordered_set<uint64_t> &all_valid_keys);

bool TryEvalSingleVNativeEmptyPredToBitmask(ExecRuntimeState &state,
                                            const DeviceTable &input, const Expression &expr,
                                            DeviceBuffer &bitmask_out);

bool TryEvalSingleVNativeEmptyPredListToBitmask(ExecRuntimeState &state,
                                                const DeviceTable &input,
                                                const vector<unique_ptr<Expression>> &predicates,
                                                DeviceBuffer &bitmask_out);

CostOrderedConjResult TryEvalCostOrderedConjunctionOnGpu(
    ExecRuntimeState &state, const DeviceTable &input,
    const vector<unique_ptr<Expression>> &predicates, ExprLoweringSite site,
    const std::vector<uint64_t> &col_est_bytes, const DeviceBuffer *d_init_ids_or_null,
    uint64_t init_ids_count, const DeviceBuffer *init_bitmask_or_null,
    bool has_init_bitmask_surv, uint64_t init_bitmask_surv,
    const DeviceBuffer *init_cached_ids_or_null, bool skip_final_popcnt);

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryResolveStoreScanSource(ExecRuntimeState &state, const ExecNode &scan_node,
                               StoreScanSource &out);

bool TryResolveStoreColSpec(const StoreScanSource &src, const ColumnIndex &ci,
                            StoreColSpec &out);

bool TryResolveStoreColByPrimaryIdx(const StoreScanSource &src, idx_t primary_idx,
                                    StoreColSpec &out);

bool MapStoreLayoutToStorageKind(int32_t layout, bool is_varchar, TenzzaColumnStorageKind &out_kind);

bool EnsureStoreBaseColumnRefs(ExecRuntimeState &state, const StoreScanSource &src,
                               const std::vector<StoreColSpec> &specs,
                               std::unordered_map<uint32_t, DeviceColumn> &refs_out);

bool IsVramTightForColdCol(uint64_t running_resident_bytes, uint64_t est_col_bytes,
                           uint64_t budget_bytes);

uint64_t EstimateCoordinatedStoreBudgetBytes();

uint64_t GetStoreResidentBytesSafe(const StoreScanSource &src);

uint64_t EstimateTzdbFullColGpuBytes(const TzdbTableHandle &tz, const StoreColSpec &sp);

bool ShouldSelectiveFetchColdTzdbCol(const StoreScanSource &src, const StoreColSpec &sp,
                                     uint64_t surviving_rows, uint64_t running_resident_bytes,
                                     uint64_t budget_bytes, uint64_t &est_col_bytes_out);

bool MaterializeSelectedStoreColsOnGpu(
    ExecRuntimeState &state, const StoreScanSource &src,
    const std::vector<StoreColSpec> &out_specs, const int32_t *d_row_ids_or_null, uint64_t out_rows,
    std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
    std::vector<DeviceColumn> &cols_out,
    const DeviceBuffer *d_row_ids_buf_or_null = nullptr);

#endif // TENZZA_PACKED_VARCHAR_130

ExpressionType FlipGpuComparisonType(ExpressionType et);

void FlattenAndExprsForPrune(const Expression &expr, std::vector<const Expression *> &out);

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryPruneTzdbRowGroupsFromGpuPreds(const TzdbTableHandle &tz,
                                       const std::vector<StoreColSpec> &filter_specs,
                                       const vector<ColumnBinding> &filter_bindings,
                                       const vector<unique_ptr<Expression>> &all_preds,
                                       RowGroupPruneResult &pr_out);

void PruneTautologicalTzdbPreds(const TzdbTableHandle &tz,
                                const std::vector<StoreColSpec> &col_specs,
                                const vector<ColumnBinding> &col_bindings,
                                vector<unique_ptr<Expression>> &preds_io);

bool CollectStoreScanFilterSpecsAndPreds(const StoreScanSource &src, const ExecNode &scan_node,
                                         const ExecNode *extra_filter_or_null,
                                         const std::vector<StoreColSpec> &scan_out_specs,
                                         std::vector<StoreColSpec> &filter_specs,
                                         vector<ColumnBinding> &filter_bindings,
                                         vector<unique_ptr<Expression>> &all_preds,
                                         std::vector<uint8_t> &filter_slot_used);

bool TryEvalStoreScanFiltersToSelection(
    ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &scan_node,
    const ExecNode *extra_filter_or_null,
    const std::vector<StoreColSpec> &scan_out_specs,
    std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
    bool &has_selection_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out,
    DeviceColumn *pred_out_or_null = nullptr, bool skip_select_nonzero = false,
    bool allow_varchar_lazy_mask = true, bool defer_select_nonzero_for_lazy_mask = false,
    DeviceBuffer *bitmask_out_or_null = nullptr);

bool ResolveScanOutputSpecs(const StoreScanSource &src, const ExecNode &scan_node,
                            std::vector<StoreColSpec> &scan_out_specs);

bool TryMaterializeTinyTzdbRowsToHostTable(ExecRuntimeState &state, const StoreScanSource &src,
                                           const std::vector<StoreColSpec> &final_specs,
                                           const vector<LogicalType> &out_types,
                                           const vector<ColumnBinding> &out_bindings,
                                           const void *d_row_ids_u32, uint64_t out_count,
                                           const char *d2h_label, DeviceTable &out_table);

bool TryExecuteStoreScanOrFilter(ExecRuntimeState &state, const ExecNode &scan_node,
                                 const ExecNode *extra_filter_or_null,
                                 DeviceTable &out_table,
                                 bool allow_lazy_varchar_mask = true);

#endif // TENZZA_PACKED_VARCHAR_130

bool RewriteExprForHostBatchSchema(unique_ptr<Expression> &expr_ptr,
                                   const vector<ColumnBinding> &in_bindings,
                                   const vector<LogicalType> &in_types,
                                   std::unordered_map<idx_t, idx_t> &col_to_in_slot,
                                   std::vector<idx_t> &used_input_cols);

#ifdef TENZZA_PACKED_VARCHAR_130
void UnionValidBitmaskForCondEmptyStrOnGpu(ExecRuntimeState &state,
                                           DeviceColumn &gathered_col,
                                           const DeviceColumn &cond_col, bool col_on_then);

bool TryExecuteFusedStoreScanProjection(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable &out_table);

#endif // TENZZA_PACKED_VARCHAR_130

bool TryTzdbMetadataCountStar(ExecRuntimeState &state, const ExecNode &node,
                              DeviceTable &out_table);

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryResidentAlgebraicCseUngroupedAgg(ExecRuntimeState &state, const ExecNode &node,
                                         DeviceTable &out_table);

bool TryExtractSingleVarcharS1Filter(const StoreScanSource &src, const ExecNode &scan_node,
                                     const ExecNode *mid_filter_or_null,
                                     const std::vector<StoreColSpec> &scan_out_specs,
                                     const StoreColSpec *required_col_or_null,
                                     bool allow_order_ops,
                                     SingleVarcharS1FilterInfo &out);

bool TryStoreFilteredCountStar(ExecRuntimeState &state, const ExecNode &node,
                               DeviceTable &out_table);

#endif // TENZZA_PACKED_VARCHAR_130

uint64_t EstimateKeyExprsNdv(ExecRuntimeState &state, const ExecNode *child_node,
                             const std::vector<const Expression *> &key_exprs,
                             uint64_t input_row_count, uint64_t opt_card_hint);

bool IsPureDeterministicLocalDictExpr(const Expression &expr);

DeviceColumn BuildLocalDictWeightedProductI128OnGpu(ExecRuntimeState &state,
                                                       const DeviceColumn &val_col,
                                                       const DeviceColumn &weights_col);

DeviceColumn BuildLocalDictWeightedProductF64OnGpu(ExecRuntimeState &state,
                                                      const DeviceColumn &val_f64,
                                                      const DeviceColumn &weights_col);

DeviceColumn BuildLocalDictWeightedAvgDivF64OnGpu(ExecRuntimeState &state,
                                                     const DeviceColumn &sum_col,
                                                     const DeviceColumn &cnt_col);

bool AnalyzeLocalDictPreAggPlan(ExecRuntimeState &state, const ExecNode &agg_node,
                                LocalDictPreAggPlan &plan_out);

bool TryExecuteLocalDictCompressedPreAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                         const LocalDictPreAggPlan &plan,
                                         const DeviceTable &base_input,
                                         const GroupedAggExecOptions *override_opts,
                                         DeviceTable &out_table);

bool TryCountSingleVarcharDictExprFilter(ExecRuntimeState &state, const DeviceColumn &base_col,
                                         const Expression &pred_expr_ref0, uint64_t &count_out);

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExecuteZeroCopyLocalDictSliceGroupAgg(ExecRuntimeState &state,
                                              const ExecNode &agg_node,
                                              const GroupedAggExecOptions *override_opts,
                                              DeviceTable &out_table);

#endif // TENZZA_PACKED_VARCHAR_130

void RecordEmptyGroupedAggVariant(ExecRuntimeState &state,
                                  const GroupedAggExecOptions *override_opts);

bool TryExecuteAggregateWithStrippedGroupKeys(ExecRuntimeState &state, const ExecNode &node,
                                              const GroupedAggExecOptions *override_opts,
                                              CapturedAggWorkTable *captured_work_out,
                                              DeviceTable &out_table);

bool TryExecuteFusedExprAggregate(ExecRuntimeState &state, const ExecNode &node,
                                  const GroupedAggExecOptions *override_opts,
                                  CapturedAggWorkTable *captured_work_out,
                                  DeviceTable &out_table);

bool TryLiftVNativeToCanonicalTransientDictOnGpu(ExecRuntimeState &state,
                                                 const DeviceColumn &src_col,
                                                 uint32_t max_card,
                                                 DeviceColumn &td_out);

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryPrepareFusedCondCaseAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                     DeviceTable &input_out,
                                     std::vector<DeviceColumn> &pre_eval_keys_out,
                                     std::vector<uint8_t> &has_pre_eval_key_out,
                                     bool &empty_result_out);

#endif // TENZZA_PACKED_VARCHAR_130

bool TryExecuteCompositeCountDistinctAgg(ExecRuntimeState &state, const ExecNode &node,
                                         const DeviceTable *precomputed_input_or_null,
                                         const GroupedAggExecOptions *override_opts,
                                         DeviceTable &out_table);

DeviceTable ExecuteAggregateNodeImpl(ExecRuntimeState &state, const ExecNode &node,
                                        const GroupedAggExecOptions *override_opts,
                                        CapturedAggWorkTable *captured_work_out = nullptr,
                                        DeviceTable *precomputed_input_or_null = nullptr);

DeviceTable ApplyProjectionOnTable(ExecRuntimeState &state, const ExecNode &proj_node,
                                      const DeviceTable &input);

// Shared HAVING COUNT(*) >= K lower-bound extractor (defined in ops_scan_filter_proj.cpp).
uint64_t ExtractHavingMinGroupCount(const ExecNode &agg_node,
                                    const ExecNode *mid_proj_or_null,
                                    const vector<unique_ptr<Expression>> &filter_exprs);

bool TryExecuteTopNOverAggregate(ExecRuntimeState &state, const ExecNode &topn_node,
                                 DeviceTable &out_table);

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExecuteTopNOverStoreScan(ExecRuntimeState &state, const ExecNode &topn_node,
                                 DeviceTable &out_table);

#endif // TENZZA_PACKED_VARCHAR_130

DeviceTable ExecuteSortOrTopNOnTable(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable input);

// Shared join helpers (defined in ops_join_exec.cpp).
void SetJoinInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1,
                  uint8_t s2, uint8_t rtype, int64_t imm_i64 = 0LL);
void AppendProjectedClonedCols(const DeviceTable &src, const vector<idx_t> &proj_map,
                               int32_t device_id, DeviceTable &dst);
bool CollectJoinColRefBindings(const Expression &expr,
                               std::unordered_set<uint64_t> &bindings_out);

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
