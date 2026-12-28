// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Relational key and representative changes: MITNAR-1.0, TenzzaLab 2026.
// Unified Pure-AST Expression Analysis, Projection Inlining, ZoneMap Pruning,
// Inline E3/E5 Validation, LocalDict/DictLift Analysis, Star-Join Shape, and
// DAG Superset Synthesis (Slice S-5B1f). Strict -std=c++11; ZERO executor/ or optimizer/ includes.
#pragma once

#include "plan/exec_ir.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {

class BoundAggregateExpression;
class BoundColumnRefExpression;
class ClientContext;

namespace tenzza {
namespace ast_analysis {

// --- 1. Core Pure-AST Primitives, Non-Throwing Proof & Projection Inlining ---
enum class NonThrowingProofMode : uint8_t { PAYLOAD_PRUNER = 0, SCAN_LIMIT_PROJ = 1 };
inline uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}
inline bool IsBareColOrBoundRef(const Expression &e) {
    const ExpressionClass c = e.GetExpressionClass();
    return c == ExpressionClass::BOUND_COLUMN_REF || c == ExpressionClass::BOUND_REF;
}
ExpressionType FlipComparisonType(ExpressionType et);
bool HasBinaryVarcharCollation(const LogicalType &lt);
bool IsIntegralTypeId(LogicalTypeId id);
bool IsLosslessIntWidening(const LogicalType &src, const LogicalType &dst, bool allow_hugeint = false);
bool TryNarrowConstValue(const Value &in_val, const LogicalType &dst_type, Value &out_val);
void FlattenConjunctionAnd(const Expression &expr, std::vector<const Expression *> &out);
bool ExprContainsErrorFunc(const Expression &expr);
bool JoinKeysAreReplayable(const ExecNode &join);
bool LowerRowIdLookup(const ExecNode &join, RowIdLookupPlan &out);
bool NodeSubtreeContainsErrorFunc(const ExecNode &node);
void CheckNonBinaryCollationOrThrowAst(const Expression &expr);
void CheckNonBinaryCollationTypeOrThrowAst(const LogicalType &lt);
bool IsTrivialProjNodeAst(const ExecNode &pn);
bool IsTrivialPassThroughOrCompressExpr(const Expression &expr, int depth = 0);
bool ResolveExprColSlotAst(const Expression &expr, const vector<ColumnBinding> &bindings, size_t max_slots, size_t &slot_out);
bool CollectExprRefsAst(const Expression &expr, std::unordered_set<uint64_t> &binds, std::unordered_set<idx_t> &refs, bool &bad_ref);
bool CollectExprReferencedSlots(const vector<ColumnBinding> &bindings, size_t max_slots, const Expression &expr, bool require_all_found, std::unordered_set<size_t> &slots_out);
bool ResolveSingleReferencedSlot(const vector<ColumnBinding> &bindings, size_t max_slots, const Expression &expr, size_t &slot_out);
bool IsNonThrowingExpr(const Expression &expr, NonThrowingProofMode mode = NonThrowingProofMode::PAYLOAD_PRUNER);
std::shared_ptr<TzdbTableHandle> ResolveTzdbHandleForScan(ClientContext &client, const ExecNode &scan_node);
bool InlineSingleProjLayer(unique_ptr<Expression> &expr_ptr, const ExecNode &proj_node,
                           const std::unordered_map<uint64_t, size_t> *bmap_or_null = nullptr,
                           std::vector<uint8_t> *used_slots_or_null = nullptr, std::vector<uint8_t> *used_extra_or_null = nullptr,
                           size_t *budget_or_null = nullptr, bool strict_type_and_pure = false);
bool ComposeExprThroughProjections(const Expression &expr, const std::vector<const ExecNode *> &projs,
                                   size_t start_idx, unique_ptr<Expression> &out_expr, size_t max_budget_per_layer = 64u);
bool RemapBoundRefsThroughProjMap(unique_ptr<Expression> &expr_ptr, const std::vector<idx_t> &pmap);
bool RewriteExprRefsToCompactSlots(unique_ptr<Expression> &expr_ptr, const std::unordered_map<uint64_t, size_t> &bind_to_src,
                                   size_t src_count, const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot);
bool RewriteAllFusedExprsToCompactSlots(const std::unordered_map<uint64_t, size_t> &bind_to_src, size_t src_count,
                                        const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot,
                                        const vector<unique_ptr<Expression>> &peeled_preds, vector<unique_ptr<Expression>> &all_preds,
                                        vector<unique_ptr<Expression>> &inlined_keys, vector<unique_ptr<Expression>> &inlined_aggs);
bool RewriteColRefToRef0(unique_ptr<Expression> &expr_ptr, const std::unordered_set<uint64_t> &allowed_bindings,
                         const std::vector<uint8_t> &allowed_ref_slots, const LogicalType &col_type);
bool SubstituteScalarRefsInExpr(unique_ptr<Expression> &expr_ptr, const std::unordered_map<uint64_t, Value> &scalar_map);
bool NormalizeBoundRefsToColRefs(unique_ptr<Expression> &expr_ptr, const vector<LogicalType> &types, const vector<ColumnBinding> &bindings);
bool CanonicalizeFilterExprToPhys(unique_ptr<Expression> &expr_ptr, const std::unordered_map<uint64_t, int64_t> &bind_to_phys,
                                  const std::vector<int64_t> &slot_to_phys);

// --- 2. Direct-Bitmask Fixed Preds, TZDB ZoneMap Pruning & ScanLimit/SIP ---
bool IsSafeDirectBitmaskFixedType(const LogicalType &t);
bool SameFixedDTypeAndScale(const LogicalType &a, const LogicalType &b);
bool IsSafeDirectBitmaskFixedExpr(const Expression &expr);
bool IsCheapFusableFixedPred(const Expression &expr);
struct TzdbPruneColMeta {
    uint32_t cidx; LogicalType logical_type; bool is_row_id;
    TzdbPruneColMeta() : cidx(0u), logical_type(LogicalType::INVALID), is_row_id(false) {}
};
struct ScanFilterSubplanSig {
    const void *table_identity; bool is_tzdb; std::vector<std::string> canonical_preds;
    std::vector<int64_t> out_phys_cols; std::vector<LogicalType> out_types;
    ScanFilterSubplanSig() : table_identity(nullptr), is_tzdb(false) {}
};
struct SipKeyRangeCheck {
    uint32_t tzdb_col_idx; LogicalType col_type; bool is_ndf, has_bounds, has_null; Value min_val, max_val;
    SipKeyRangeCheck() : tzdb_col_idx(0u), col_type(LogicalType::INVALID), is_ndf(false), has_bounds(false), has_null(false) {}
};
bool TryPruneTzdbRowGroupsRecursive(const TzdbTableHandle &tz, const std::vector<TzdbPruneColMeta> &cols,
                                    const vector<ColumnBinding> &filter_bindings,
                                    const vector<unique_ptr<Expression>> &all_preds, RowGroupPruneResult &pr_out);
size_t PruneUnfilteredTopKRowGroupsByZoneMap(const TzdbTableHandle *tz_or_null, uint32_t ord0_cidx,
                                             uint64_t target_window, bool descending, bool nulls_first,
                                             std::vector<RowGroupInfo> &rgs_inout);
bool ExtractTopKKeyInt64(const Value &val, const LogicalType &col_type, bool &is_null_out, int64_t &val_out);
void PruneTzdbRowGroupsForEarlyStop(const TzdbTableHandle &tz, const ExecNode &scan_node, const ExecNode *bottom_filter_or_null,
                                    const std::vector<TzdbGpuColSpec> &batch_cols, const std::vector<TzdbGpuColSpec> &scan_out_specs,
                                    const std::unordered_map<idx_t, size_t> &rel_to_batch_slot,
                                    std::vector<uint32_t> &surviving_rgs_out, uint32_t &pruned_rgs_out);
bool TryLowerOrderExprToCompactProgram(const Expression &expr, const vector<ColumnBinding> &base_bindings,
                                       const std::vector<TenzzaDType> &base_dtypes, const std::vector<uint8_t> &base_is_nested,
                                       bool map_to_compact, std::vector<idx_t> &compact_base_slots,
                                       std::unordered_map<idx_t, uint32_t> &base_to_compact,
                                       std::vector<uint8_t> *used_base_slots_or_null, LoweredExprProgram &lowered_out);
bool ExtractScanFilterSubplanSig(ClientContext &client, const ExecNode &root, ScanFilterSubplanSig &sig);
bool MapSubsetCols(const ScanFilterSubplanSig &sup, const ScanFilterSubplanSig &sub, std::vector<size_t> &map_out);
uint32_t EstimateSipReductionScore(const ExecNode *n);
bool CanDirectCoreProbeFilterMask(const ExecNode &node, size_t probe_side, bool has_forced_non_core_join);
void PruneTzdbRgsWithBuildRanges(const TzdbTableHandle &tz, const ExecNode &scan_node,
                                 const std::vector<TzdbGpuColSpec> &batch_cols,
                                 const std::unordered_map<idx_t, size_t> &rel_to_batch_slot,
                                 const std::vector<SipKeyRangeCheck> &checks,
                                 std::vector<uint32_t> &surviving_rgs_out, uint32_t &pruned_rgs_out);

// --- 3. E3/E5 Inline Fusion, LocalDict, DictLift & NDV AST Analysis ---
struct InlineE3SlotProgram {
    bool active; TenzzaExprProgramDesc program;
    std::vector<idx_t> input_base_slots; std::vector<TenzzaDType> input_expected_dtypes;
    std::vector<TenzzaColumnView> input_views; LogicalType out_logical_type; TenzzaDType out_dtype;
    InlineE3SlotProgram() : active(false), out_dtype(TENZZA_DTYPE_I64) { std::memset(&program, 0, sizeof(program)); }
};
struct PeeledProjFilterAst {
    const ExecNode *base_node; std::vector<const ExecNode *> proj_chain, mid_filters;
    vector<unique_ptr<Expression>> inlined_keys, inlined_aggs, peeled_preds; bool has_proj_below_filter;
    PeeledProjFilterAst() : base_node(nullptr), has_proj_below_filter(false) {}
};
struct BoundScalarDictScanCol {
    uint32_t col_idx;
    uint64_t est_gpu_bytes;
    bool is_varchar;
    BoundScalarDictScanCol() : col_idx(0u), est_gpu_bytes(0ULL), is_varchar(false) {}
    BoundScalarDictScanCol(uint32_t c, uint64_t b, bool v)
        : col_idx(c), est_gpu_bytes(b), is_varchar(v) {}
};
struct LocalDictPreAggPlanAst {
    const ExecNode *base_child, *below_filter;
    std::vector<const ExecNode *> below_projs; std::vector<std::vector<size_t>> needed_proj_slots;
    size_t target_base_col_idx, total_rewritten_aggs; bool synthetic_count, has_computed_expr;
    std::vector<int> agg_kinds; std::vector<LogicalType> agg_return_types; std::vector<TenzzaDType> agg_minmax_dtypes;
    bool scalar_bound_verified, forced_a3, bound_may_have_null;
    uint64_t bound_table_hash, bound_total_rows, bound_upper_entries, bound_upper_dict_bytes;
    uint64_t bound_cold_col_bytes, bound_hard_flat_cap;
    uint32_t bound_col_idx, bound_rg_count;
    int32_t bound_device_id;
    std::vector<BoundScalarDictScanCol> bound_scan_cols;
    LocalDictPreAggPlanAst()
        : base_child(nullptr), below_filter(nullptr), target_base_col_idx(0u),
          total_rewritten_aggs(0u), synthetic_count(false), has_computed_expr(false),
          scalar_bound_verified(false), forced_a3(false), bound_may_have_null(false),
          bound_table_hash(0ULL), bound_total_rows(0ULL), bound_upper_entries(0ULL),
          bound_upper_dict_bytes(0ULL), bound_cold_col_bytes(0ULL), bound_hard_flat_cap(0ULL),
          bound_col_idx(0u), bound_rg_count(0u), bound_device_id(0) {}
};
struct DictLiftProjAnalysisAst {
    std::vector<unique_ptr<Expression>> comp_keys, top_comp;
    std::vector<size_t> key_base_slot; std::vector<uint8_t> has_comp_key, blocked, est_skip;
    std::vector<int32_t> ktop;
};
bool IsInlineE3Fixed64DType(TenzzaDType dt);
bool IsSafeI128InlineType(const LogicalType &lt);
bool IsInlineE3ExprSafe(const Expression &expr, bool allow_i128 = false);
bool IsInlineE3InstrSupported(const TenzzaExprInstr &ins, bool allow_i128 = false);
bool ValidateLoweredInlineE3Program(const LoweredExprProgram &low, const std::vector<LogicalType> &base_types,
                                    const LogicalType &exp_out, bool req_bool, InlineE3SlotProgram &out, bool allow_i128 = false);
uint32_t InlineFixedKeyRawBits(TenzzaDType dt);
uint32_t InlineExprKeyTightBits(const TenzzaExprProgramDesc &prog, TenzzaDType out_dt);
bool IsPipelineBreakerBaseNode(const ExecNode *b);
bool IsCheckedWideAggInputType(const LogicalType &lt);
bool IsPureCheckedWideSumAvgExtAggNode(const ExecNode &node);
bool PeelInterleavedProjFilterChainAst(const ExecNode &agg_node, const std::vector<uint8_t> &agg_has_val,
                                       bool synthetic_count, PeeledProjFilterAst &out);
bool TryDeferBijectiveCompressIntKey(const TzdbTableHandle *tz_or_null, const Expression &ke, const LogicalType &out_type,
                                     const std::vector<LogicalType> &base_types, const std::vector<uint32_t> &slot_cidx_or_max,
                                     idx_t &plain_slot_out, InlineE3SlotProgram &def_prog_out,
                                     bool &all_f2_fixed64_io, uint32_t &total_f2_bits_io);
bool IsDirectCompressedStringFilterExpr(const Expression &expr, int depth = 0);
bool AllFilterExprsDirectCompressed(const vector<unique_ptr<Expression>> &exprs);
bool AnalyzeLocalDictPreAggPlanAst(const ExecNode &agg_node, bool forced_a3, LocalDictPreAggPlanAst &plan_out);
bool PlanBoundScalarDictPreAgg(ClientContext *client_ctx, int32_t device_id,
                               uint64_t total_vram_bytes, const ExecNode &agg_node,
                               bool forced_a3, LocalDictPreAggPlanAst &plan_out);
void CheckLocalDictPlanCollationOrThrow(const ExecNode &agg_node, const std::vector<const ExecNode *> &below_projs,
                                        const std::vector<std::vector<size_t>> &needed_proj_slots, const ExecNode *below_filter);
bool TryMatchNativeTransientDictChain(const Expression &ke, std::vector<TenzzaTransientDictOpDesc> &ops_out);
bool IsTzdbVarcharColLowCardLocalDict(const TzdbTableHandle &tz, uint32_t cidx, bool is_bare);
bool IsKeyAllowedForDictLift(const ExecNode &agg_node, bool has_sec_tb, uint8_t sec_tb_key_idx, size_t k);
bool StaticHasDictLiftCandidate(const ExecNode &agg_node, bool has_sec_tb, uint8_t sec_tb_key_idx,
                                const std::vector<const ExecNode *> &projs, const ExecNode &base);
bool AnalyzeDictLiftProjPlanAst(const ExecNode &agg_node, bool has_sec_tb, uint8_t sec_tb_key_idx,
                                const std::vector<const ExecNode *> &peeled_projs, const vector<ColumnBinding> &base_bindings,
                                size_t base_col_count, const std::vector<uint8_t> &base_col_eligible_bare,
                                const std::vector<uint8_t> &base_col_eligible_comp, const std::vector<LogicalType> &base_types,
                                DictLiftProjAnalysisAst &out);
bool IsAllCountStarAggNode(const ExecNode &node, bool require_single_expr);
uint64_t EstimateKeyExprsNdvAst(ClientContext &client, const ExecNode *child_node,
                                const std::vector<const Expression *> &key_exprs,
                                uint64_t input_row_count, uint64_t opt_card_hint);

// --- 4. TopN-Agg, Star-Join/Agg Shape & DAG Superset Synthesis ---
struct SingletonSecOrderTarget {
    bool is_group_key, is_constant_one; size_t index; OrderType order_type; OrderByNullType null_order;
    SingletonSecOrderTarget() : is_group_key(false), is_constant_one(false), index(0u),
                                order_type(OrderType::ASCENDING), null_order(OrderByNullType::NULLS_LAST) {}
};
struct StarJoinStageInfo {
    const ExecNode *join_node, *build_node; TenzzaJoinKind join_kind; bool build_is_left;
    StarJoinStageInfo() : join_node(nullptr), build_node(nullptr), join_kind(TENZZA_JOIN_INNER), build_is_left(false) {}
};
struct StarAggItemInfo {
    TenzzaAggOpKind agg_op; LogicalType return_type; TenzzaDType kernel_out_dtype;
    uint8_t decimal_post_scale; bool has_value_expr; unique_ptr<Expression> value_expr;
    StarAggItemInfo() : agg_op(TENZZA_AGG_OP_COUNT_STAR), return_type(LogicalType::BIGINT),
                        kernel_out_dtype(TENZZA_DTYPE_I64), decimal_post_scale(0u), has_value_expr(false) {}
};
struct AggSlotSource { const ExecNode *owner; size_t agg_idx; AggSlotSource() : owner(nullptr), agg_idx(0u) {} };
const Expression *PeelOrderCast(const Expression *expr, bool strict_exact_type);
bool ValuesOrderEqual(const Value &a, const Value &b);
uint64_t HashGroupKeyValue(const Value &v);
bool IsSingleRowEvaluableAggFunction(const BoundAggregateExpression &agg, bool &is_count_star_out, bool &can_order_out);
bool ResolveOrderExprToAggSlot(const Expression *expr, const std::vector<const ExecNode *> &upper_projs,
                               const ExecNode *having_filter_or_null, const std::vector<const ExecNode *> &lower_projs,
                               const ExecNode &agg_node, int cast_mode, size_t &agg_slot_out);
bool TryPrepareSingletonTieBreakPlan(const ExecNode &topn_node, const std::vector<const ExecNode *> &proj_chain,
                                     const ExecNode &agg_node, uint32_t order_agg_idx,
                                     std::vector<SingletonSecOrderTarget> &sec_targets_out);
bool CanDeferUpperProjsForTopN(const ExecNode &topn_node, const std::vector<const ExecNode *> &upper_projs,
                               bool &has_throwing_upper_ord_out);
bool IsHavingStrictlySubsumedByCountStarMin(const ExecNode &agg_node, const std::vector<const ExecNode *> &lower_projs,
                                            const vector<unique_ptr<Expression>> &filter_exprs,
                                            uint64_t min_cnt, uint32_t &count_star_agg_idx_out);
bool TryUnwrapBijectiveCompressIntegral(const Expression &expr, const BoundColumnRefExpression *&inner_ref_out, uint64_t &domain_cap_out);
uint64_t IntegralTypeDomainCap(const LogicalType &lt);
bool TryMapStarJoinStage(const ExecNode &node, TenzzaJoinKind &out_kind, bool &out_fixed_dir, bool &out_build_is_left);
bool IsEligibleStarEquiJoin(const ExecNode &node);
const BoundColumnRefExpression *StarKeyInput(const Expression &key, bool allow_widening);
bool CanLowerStarAggExpr(const Expression &expr, ExprLoweringSite site);
bool LowerExprToCombinedMultiTableProg(const Expression &expr, const std::unordered_map<uint64_t, uint32_t> &combined_bind_map,
                                       uint32_t total_combined_cols, ExprLoweringSite site, LoweredExprProgram &out_prog);
bool WalkStarJoinChain(ClientContext &client, const ExecNode &agg_node, std::vector<const ExecNode *> &peeled_projs,
                       std::vector<const ExecNode *> &peeled_projs_below_filter, const ExecNode *&post_join_filter,
                       std::vector<StarJoinStageInfo> &stages_out, const ExecNode *&probe_node_out);
bool ParseStarAggItems(const ExecNode &agg_node, const std::vector<const ExecNode *> &peeled_projs,
                       std::vector<StarAggItemInfo> &agg_items_out);
bool BuildSynthesizedBaseScanSuperset(const ExecNode &tpl, const std::vector<AggSlotSource> &srcs,
                                      uint64_t max_card, bool has_card, ExecNode &out);
bool BuildSynthesizedChildSharedSuperset(const ExecNode &tpl, const std::vector<AggSlotSource> &srcs,
                                         uint64_t max_card, bool has_card, ExecNode &out);

} // namespace ast_analysis
} // namespace tenzza
} // namespace duckdb
