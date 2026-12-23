// SPDX-License-Identifier: Apache-2.0
// Selectivity-ordered conjunction evaluation (bool column & direct compacted row IDs).
// Strict -std=c++11.

#include "executor/expr_eval_internal.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/chunked_varchar_ops.hpp"

#include "planner/fragment_tpch_ops.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_text_format.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>


namespace duckdb {
namespace tenzza {

namespace {

using namespace expr_eval_detail;

void FlattenAndPredicates(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                FlattenAndPredicates(*conj.children[i], out);
            }
        }
        return;
    }
    out.push_back(&expr);
}

bool ExprTouchesVarchar(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprTouchesVarchar(child)) {
            found = true;
        }
    });
    return found;
}

bool ExprContainsBoundFunction(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprContainsBoundFunction(child)) {
            found = true;
        }
    });
    return found;
}

DeviceTable MakeMaskedTableView(const DeviceTable &input, DeviceColumn &bool_mask,
                                int32_t device_id) {
    if (bool_mask.IsStoreRef()) {
        EnsureFlatOnGpu(bool_mask, device_id);
    }
    DeviceBuffer mask_bits = PackBoolColumnToBitmaskOnGpu(bool_mask, device_id);
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
        mask_bits = IntersectBitmasksOnGpu(mask_bits, input.filter_bitmask, input.row_count,
                                           device_id);
    }
    DeviceTable sub_input;
    sub_input.row_count = input.row_count;
    sub_input.device_id = input.device_id;
    sub_input.bindings = input.bindings;
    sub_input.columns.reserve(input.columns.size());
    for (size_t c = 0; c < input.columns.size(); ++c) {
        sub_input.columns.push_back(ShareColumn(input.columns[c]));
    }
    sub_input.has_filter_bitmask = true;
    sub_input.filter_bitmask = std::move(mask_bits);
    return sub_input;
}

bool IsLowCardinalityFlagType(LogicalTypeId id) {
    return id == LogicalTypeId::BOOLEAN || id == LogicalTypeId::TINYINT ||
           id == LogicalTypeId::UTINYINT;
}

bool IsSafeWideningIntCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst) {
        return true;
    }
    const LogicalTypeId s = src.id();
    const LogicalTypeId d = dst.id();
    if (s == LogicalTypeId::TINYINT) {
        return d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER ||
               d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::SMALLINT) {
        return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::INTEGER) {
        return d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::UTINYINT) {
        return d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER ||
               d == LogicalTypeId::UBIGINT || d == LogicalTypeId::SMALLINT ||
               d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::USMALLINT) {
        return d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT ||
               d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::UINTEGER) {
        return d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT;
    }
    return false;
}

bool TryExtractSimpleFixedColRef(const Expression &expr, LogicalType &base_type_out, int depth = 0) {
    if (depth > 4) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
            return false;
        }
        base_type_out = expr.return_type;
        return true;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child) {
            LogicalType inner_t;
            if (TryExtractSimpleFixedColRef(*ce.child, inner_t, depth + 1) &&
                IsSafeWideningIntCast(inner_t, ce.return_type)) {
                base_type_out = inner_t;
                return true;
            }
        }
    }
    return false;
}

bool IsNonNullScalarConstant(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    return !ce.value.IsNull();
}

// Returns true for boolean constants or integer 0/1 flag sentinel constants, which typically
// represent low-selectivity flag predicates rather than selective entity-ID point lookups.
bool IsTrivialFlagConstant(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull()) {
        return false;
    }
    switch (ce.value.type().id()) {
    case LogicalTypeId::BOOLEAN:
        return true;
    case LogicalTypeId::TINYINT: {
        const int8_t v = TinyIntValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::SMALLINT: {
        const int16_t v = SmallIntValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::INTEGER: {
        const int32_t v = IntegerValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::BIGINT: {
        const int64_t v = BigIntValue::Get(ce.value);
        return v == 0LL || v == 1LL;
    }
    case LogicalTypeId::UTINYINT: {
        const uint8_t v = UTinyIntValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::USMALLINT: {
        const uint16_t v = USmallIntValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::UINTEGER: {
        const uint32_t v = UIntegerValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::UBIGINT: {
        const uint64_t v = UBigIntValue::Get(ce.value);
        return v == 0ULL || v == 1ULL;
    }
    default:
        return false;
    }
}

struct RankedConjunctionPred {
    int tier;
    int sub_rank;
    size_t orig_idx;
    const Expression *expr;
};

RankedConjunctionPred ClassifyConjunctionPredicate(const Expression &expr, size_t orig_idx,
                                                   const ExprLoweringOptions &lower_opts) {
    RankedConjunctionPred r;
    r.orig_idx = orig_idx;
    r.expr = &expr;

    const bool has_fn = ExprContainsBoundFunction(expr);
    if (ExprTouchesVarchar(expr)) {
        r.tier = 3;
        const ExpressionClass cls = expr.GetExpressionClass();
        if (!has_fn && (cls == ExpressionClass::BOUND_COMPARISON ||
                        (cls == ExpressionClass::BOUND_OPERATOR &&
                         (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
                          expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL)))) {
            r.sub_rank = 0;
        } else {
            r.sub_rank = 1;
        }
        return r;
    }

    if (has_fn) {
        if (RequiresRecursiveGpuEval(expr) ||
            !ExprProgramLowerer::LowerExpression(expr, lower_opts).ok) {
            r.tier = 3;
            r.sub_rank = 2;
            return r;
        }
    }

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        LogicalType col_t;
        const Expression *const_side = nullptr;
        bool is_col_const = false;
        if (cmp.left && cmp.right) {
            if (TryExtractSimpleFixedColRef(*cmp.left, col_t) &&
                IsNonNullScalarConstant(*cmp.right)) {
                is_col_const = true;
                const_side = cmp.right.get();
            } else if (TryExtractSimpleFixedColRef(*cmp.right, col_t) &&
                       IsNonNullScalarConstant(*cmp.left)) {
                is_col_const = true;
                const_side = cmp.left.get();
            }
        }
        if (is_col_const && et == ExpressionType::COMPARE_EQUAL) {
            const LogicalTypeId cid = col_t.id();
            const bool is_flag_val = (const_side != nullptr && IsTrivialFlagConstant(*const_side));
            if (!IsLowCardinalityFlagType(cid) && !is_flag_val) {
                r.tier = 0;
                if (cid == LogicalTypeId::BIGINT || cid == LogicalTypeId::UBIGINT ||
                    cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ ||
                    cid == LogicalTypeId::DOUBLE) {
                    r.sub_rank = 0;
                } else if (cid == LogicalTypeId::INTEGER || cid == LogicalTypeId::UINTEGER ||
                           cid == LogicalTypeId::DATE || cid == LogicalTypeId::FLOAT) {
                    r.sub_rank = 1;
                } else {
                    r.sub_rank = 2;
                }
                return r;
            }
            r.tier = 1;
            r.sub_rank = 1;
            return r;
        }
        if (is_col_const && (et == ExpressionType::COMPARE_LESSTHAN ||
                             et == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
                             et == ExpressionType::COMPARE_GREATERTHAN ||
                             et == ExpressionType::COMPARE_GREATERTHANOREQUALTO)) {
            r.tier = 1;
            r.sub_rank = 0;
            return r;
        }
        r.tier = 2;
        r.sub_rank = 0;
        return r;
    }

    if (cls == ExpressionClass::BOUND_BETWEEN) {
        r.tier = 1;
        r.sub_rank = 0;
        return r;
    }

    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN && op.children.size() >= 2u &&
            op.children.size() <= 9u && op.children[0]) {
            LogicalType col_t;
            if (TryExtractSimpleFixedColRef(*op.children[0], col_t) &&
                !IsLowCardinalityFlagType(col_t.id())) {
                bool all_const = true;
                bool any_non_flag = false;
                for (size_t i = 1u; i < op.children.size(); ++i) {
                    if (!op.children[i] || !IsNonNullScalarConstant(*op.children[i])) {
                        all_const = false;
                        break;
                    }
                    if (!IsTrivialFlagConstant(*op.children[i])) {
                        any_non_flag = true;
                    }
                }
                if (all_const) {
                    if (any_non_flag) {
                        r.tier = 0;
                        r.sub_rank = 3;
                    } else {
                        r.tier = 1;
                        r.sub_rank = 1;
                    }
                    return r;
                }
            }
        }
        r.tier = 2;
        r.sub_rank = 0;
        return r;
    }

    r.tier = 2;
    r.sub_rank = 1;
    return r;
}

DeviceColumn EvaluatePredListDirectOnGpu(ExecRuntimeState &state,
                                            const DeviceTable &input,
                                            const std::vector<const Expression *> &preds,
                                            ExprLoweringSite site) {
    if (preds.empty()) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count,
                                       state.device_id);
    }
    if (preds.size() == 1u) {
        DeviceColumn single = EvaluateExprOnGpu(state, input, *preds[0], site);
        if (single.dtype != TENZZA_DTYPE_BOOL) {
            single = CastColumnOnGpu(state, single, LogicalType::BOOLEAN);
        }
        return single;
    }

    bool all_fusable = true;
    for (size_t i = 0; i < preds.size(); ++i) {
        if (!preds[i] || preds[i]->return_type.id() != LogicalTypeId::BOOLEAN ||
            RequiresRecursiveGpuEval(*preds[i])) {
            all_fusable = false;
            break;
        }
    }
    if (all_fusable) {
        vector<unique_ptr<Expression>> copies;
        copies.reserve(preds.size());
        for (size_t i = 0; i < preds.size(); ++i) {
            copies.push_back(preds[i]->Copy());
        }
        ExprLoweringOptions opts;
        opts.site = site;
        for (size_t c = 0; c < input.columns.size(); ++c) {
            opts.external_input_types.push_back(input.columns[c].logical_type);
        }
        LoweredExprProgram lowered = ExprProgramLowerer::LowerConjunction(copies, opts);
        if (lowered.ok) {
            DeviceColumn fused_out;
            try {
                if (ExecuteLoweredProgramOnGpu(state, input, lowered, LogicalType::BOOLEAN,
                                               fused_out)) {
                    return fused_out;
                }
            } catch (const FlatVarcharOverflowException &) {
                // Fall through to per-predicate evaluation, which chunks oversized VARCHAR inputs.
            }
        } else if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        }
    }

    DeviceColumn acc = EvaluateExprOnGpu(state, input, *preds[0], site);
    if (acc.dtype != TENZZA_DTYPE_BOOL) {
        acc = CastColumnOnGpu(state, acc, LogicalType::BOOLEAN);
    }
    const bool can_mask_and =
        (input.row_count > 0ULL &&
         input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
         (site == ExprLoweringSite::WHERE_FILTER || site == ExprLoweringSite::HAVING_FILTER ||
          site == ExprLoweringSite::AGG_FILTER));
    for (size_t i = 1; i < preds.size(); ++i) {
        DeviceColumn rhs;
        if (can_mask_and) {
            DeviceTable sub_input = MakeMaskedTableView(input, acc, state.device_id);
            rhs = EvaluateExprOnGpu(state, sub_input, *preds[i], site);
        } else {
            rhs = EvaluateExprOnGpu(state, input, *preds[i], site);
        }
        if (rhs.dtype != TENZZA_DTYPE_BOOL) {
            rhs = CastColumnOnGpu(state, rhs, LogicalType::BOOLEAN);
        }
        acc = EvalBinaryVmOp(state, TENZZA_EOP_AND, acc, rhs, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    return acc;
}


} // namespace

using namespace expr_eval_detail;

DeviceColumn EvaluateConjunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site) {
    if (predicates.empty()) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count,
                                       state.device_id);
    }
    if (input.row_count == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true,
                                    state.device_id);
    }

    std::vector<const Expression *> flat_preds;
    flat_preds.reserve(predicates.size());
    for (size_t i = 0; i < predicates.size(); ++i) {
        if (predicates[i]) {
            FlattenAndPredicates(*predicates[i], flat_preds);
        }
    }
    if (flat_preds.empty()) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count,
                                       state.device_id);
    }
    if (flat_preds.size() == 1u) {
        DeviceColumn single = EvaluateExprOnGpu(state, input, *flat_preds[0], site);
        if (single.dtype != TENZZA_DTYPE_BOOL) {
            single = CastColumnOnGpu(state, single, LogicalType::BOOLEAN);
        }
        return single;
    }

    // Selectivity- and cost-ordered PREWHERE evaluation for WHERE conjunctions on large tables:
    //   1. Classify and stably order predicates by selectivity/cost tier:
    //        Tier 0: non-boolean/non-tinyint fixed-column `=` (or small `IN`)
    //        Tier 1: fixed-column range (`>=`, `<=`, `>`, `<`, `BETWEEN`) & flag `=`
    //        Tier 2: fixed-column `<>`, `IS [NOT] NULL`, general fixed expressions
    //        Tier 3: VARCHAR predicates
    //   2. Stage A (row_count >= 262144): when a Tier-0 equality predicate precedes remaining
    //      predicates touching additional columns or VARCHAR, evaluate Tier-0 alone first; if
    //      selectivity < 12.5%, gather only columns needed by remaining predicates at surviving
    //      row IDs and scatter the final mask back into `input.row_count`.
    //   3. Stage B (row_count >= 100000): evaluate all non-VARCHAR predicates before VARCHAR
    //      predicates and gather VARCHAR only on surviving rows when selectivity < 25%.
    if (site == ExprLoweringSite::WHERE_FILTER && state.forced_variant.empty() &&
        input.row_count >= 100000ULL &&
        input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        ExprLoweringOptions classify_opts;
        classify_opts.site = site;
        classify_opts.external_input_types.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            classify_opts.external_input_types.push_back(input.columns[c].logical_type);
        }
        bool safe_to_reorder = true;
        std::vector<RankedConjunctionPred> ranked;
        ranked.reserve(flat_preds.size());
        for (size_t i = 0; i < flat_preds.size(); ++i) {
            const Expression *p = flat_preds[i];
            CheckNonBinaryCollationOrThrow(*p);
            if (p->IsVolatile() || p->HasSubquery() || ContainsErrorFunction(*p)) {
                safe_to_reorder = false;
                break;
            }
            ranked.push_back(ClassifyConjunctionPredicate(*p, i, classify_opts));
        }

        if (safe_to_reorder) {
            std::stable_sort(
                ranked.begin(), ranked.end(),
                [](const RankedConjunctionPred &a, const RankedConjunctionPred &b) {
                    if (a.tier != b.tier) return a.tier < b.tier;
                    if (a.sub_rank != b.sub_rank) return a.sub_rank < b.sub_rank;
                    return a.orig_idx < b.orig_idx;
                });

            const PrimitivesApiTable &papi = GetPrimitivesApi();
            auto select_mask_ids = [&](DeviceColumn &mask, DeviceBuffer &d_ids_out,
                                       uint64_t &surv_out) {
                if (mask.IsStoreRef()) {
                    EnsureFlatOnGpu(mask, state.device_id);
                }
                d_ids_out.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                surv_out = 0ULL;
                if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
                    DeviceBuffer mask_bits =
                        PackBoolColumnToBitmaskOnGpu(mask, state.device_id);
                    DeviceBuffer combined_bits = IntersectBitmasksOnGpu(
                        mask_bits, input.filter_bitmask, input.row_count, state.device_id);
                    CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_ids_out.As<uint32_t>(),
                                                       &surv_out, state.device_id),
                                   "EvaluateConjunctionOnGpu:prewhere_select_masked");
                } else {
                    CheckPrimStatus(papi.select_nonzero(mask.data.As<uint8_t>(),
                                                       mask.valid_bits.As<uint64_t>(),
                                                       input.row_count, d_ids_out.As<uint32_t>(),
                                                       &surv_out, state.device_id),
                                   "EvaluateConjunctionOnGpu:prewhere_select");
                }
                state.RecordKernelLaunch(1ULL);
            };

            auto gather_and_eval_subset = [&](const std::vector<const Expression *> &sub_preds,
                                              const DeviceBuffer &d_ids, uint64_t surv,
                                              DeviceColumn &sub_mask_out) -> bool {
                std::vector<uint8_t> col_needed(input.columns.size(), 0u);
                bool all_resolved = true;
                for (size_t i = 0; i < sub_preds.size() && all_resolved; ++i) {
                    CollectReferencedInputCols(*sub_preds[i], input, col_needed, all_resolved);
                }
                if (!all_resolved) {
                    return false;
                }
                DeviceTable sub_table;
                sub_table.row_count = surv;
                sub_table.device_id = state.device_id;
                sub_table.bindings = input.bindings;
                sub_table.columns.resize(input.columns.size());
                try {
                    for (size_t c = 0; c < input.columns.size(); ++c) {
                        if (col_needed[c] != 0u) {
                            sub_table.columns[c] = GatherColumn(
                                input.columns[c], d_ids.As<int32_t>(), surv, false,
                                state.device_id);
                            state.RecordKernelLaunch(1ULL);
                        } else {
                            sub_table.columns[c].logical_type = input.columns[c].logical_type;
                            sub_table.columns[c].dtype = input.columns[c].dtype;
                            sub_table.columns[c].row_count = surv;
                            sub_table.columns[c].device_id = state.device_id;
                        }
                    }
                } catch (const OutOfRangeException &) {
                    return false;
                } catch (const FlatVarcharOverflowException &) {
                    return false;
                }
                sub_mask_out = EvaluatePredListDirectOnGpu(state, sub_table, sub_preds, site);
                if (sub_mask_out.IsStoreRef()) {
                    EnsureFlatOnGpu(sub_mask_out, state.device_id);
                }
                if (sub_mask_out.dtype != TENZZA_DTYPE_BOOL) {
                    sub_mask_out = CastColumnOnGpu(state, sub_mask_out, LogicalType::BOOLEAN);
                }
                return true;
            };

            // Stage A: Tier-0 equality-first short-circuit when remaining predicates read
            // additional columns or VARCHAR.
            if (input.row_count >= 262144ULL && ranked[0].tier == 0 && ranked.size() >= 2u) {
                std::vector<uint8_t> first_cols(input.columns.size(), 0u);
                std::vector<uint8_t> rest_cols(input.columns.size(), 0u);
                bool first_res = true;
                bool rest_res = true;
                CollectReferencedInputCols(*ranked[0].expr, input, first_cols, first_res);
                bool any_rest_varchar = false;
                for (size_t i = 1u; i < ranked.size(); ++i) {
                    if (ranked[i].tier == 3) {
                        any_rest_varchar = true;
                    }
                    CollectReferencedInputCols(*ranked[i].expr, input, rest_cols, rest_res);
                }
                bool rest_reads_extra_col = any_rest_varchar;
                if (!rest_reads_extra_col && first_res && rest_res) {
                    for (size_t c = 0u; c < input.columns.size(); ++c) {
                        if (rest_cols[c] != 0u && first_cols[c] == 0u) {
                            rest_reads_extra_col = true;
                            break;
                        }
                    }
                }

                if (rest_reads_extra_col) {
                    DeviceColumn first_mask =
                        EvaluateExprOnGpu(state, input, *ranked[0].expr, site);
                    if (first_mask.dtype != TENZZA_DTYPE_BOOL) {
                        first_mask = CastColumnOnGpu(state, first_mask, LogicalType::BOOLEAN);
                    }
                    DeviceBuffer d_surv_ids;
                    uint64_t surviving = 0ULL;
                    select_mask_ids(first_mask, d_surv_ids, surviving);

                    if (surviving == 0ULL) {
                        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN,
                                                       input.row_count, state.device_id);
                    }

                    std::vector<const Expression *> rem_fixed;
                    std::vector<const Expression *> rem_varchar;
                    rem_fixed.reserve(ranked.size() - 1u);
                    rem_varchar.reserve(ranked.size() - 1u);
                    for (size_t i = 1u; i < ranked.size(); ++i) {
                        if (ranked[i].tier == 3) {
                            rem_varchar.push_back(ranked[i].expr);
                        } else {
                            rem_fixed.push_back(ranked[i].expr);
                        }
                    }

                    if (surviving * 8ULL < input.row_count) {
                        if (rem_varchar.empty()) {
                            DeviceColumn sub_mask;
                            if (gather_and_eval_subset(rem_fixed, d_surv_ids, surviving,
                                                       sub_mask)) {
                                DeviceColumn out_mask;
                                if (TryScatterBoolMaskOnGpu(sub_mask, d_surv_ids.As<uint32_t>(),
                                                            surviving, input.row_count,
                                                            state.device_id, out_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    return out_mask;
                                }
                            }
                        } else if (rem_fixed.empty()) {
                            DeviceColumn sub_v_mask;
                            if (gather_and_eval_subset(rem_varchar, d_surv_ids, surviving,
                                                       sub_v_mask)) {
                                DeviceColumn out_mask;
                                if (TryScatterBoolMaskOnGpu(sub_v_mask, d_surv_ids.As<uint32_t>(),
                                                            surviving, input.row_count,
                                                            state.device_id, out_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    return out_mask;
                                }
                            }
                        } else {
                            // Two-stage cascade: evaluate remaining fixed predicates on `surviving`
                            // rows first, compact again, and gather VARCHAR only on final survivors.
                            DeviceColumn sub_fixed_mask;
                            if (gather_and_eval_subset(rem_fixed, d_surv_ids, surviving,
                                                       sub_fixed_mask)) {
                                DeviceBuffer d_sub_ids(surviving * sizeof(uint32_t),
                                                          state.device_id);
                                uint64_t surv2 = 0ULL;
                                CheckPrimStatus(
                                    papi.select_nonzero(sub_fixed_mask.data.As<uint8_t>(),
                                                        sub_fixed_mask.valid_bits.As<uint64_t>(),
                                                        surviving, d_sub_ids.As<uint32_t>(),
                                                        &surv2, state.device_id),
                                    "EvaluateConjunctionOnGpu:prewhere_stage2_select");
                                state.RecordKernelLaunch(1ULL);
                                if (surv2 == 0ULL) {
                                    return MakeConstantColumnOnGpu(Value::BOOLEAN(false),
                                                                   LogicalType::BOOLEAN,
                                                                   input.row_count,
                                                                   state.device_id);
                                }
                                DeviceBuffer d_surv2_ids(surv2 * sizeof(uint32_t),
                                                            state.device_id);
                                TenzzaColumnView src_ids_v;
                                std::memset(&src_ids_v, 0, sizeof(src_ids_v));
                                src_ids_v.d_data = d_surv_ids.Data();
                                src_ids_v.row_count = surviving;
                                src_ids_v.dtype = TENZZA_DTYPE_U32;
                                src_ids_v.storage_kind = TENZZA_STORAGE_FLAT;
                                TenzzaColumnView dst_ids_v;
                                std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
                                dst_ids_v.d_data = d_surv2_ids.Data();
                                dst_ids_v.row_count = surv2;
                                dst_ids_v.dtype = TENZZA_DTYPE_U32;
                                dst_ids_v.storage_kind = TENZZA_STORAGE_FLAT;
                                CheckPrimStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(),
                                                           surv2, 0u, &dst_ids_v, state.device_id),
                                               "EvaluateConjunctionOnGpu:prewhere_stage2_map_ids");
                                state.RecordKernelLaunch(1ULL);

                                DeviceColumn sub_v_mask;
                                if (gather_and_eval_subset(rem_varchar, d_surv2_ids, surv2,
                                                           sub_v_mask)) {
                                    DeviceColumn out_mask;
                                    if (TryScatterBoolMaskOnGpu(
                                            sub_v_mask, d_surv2_ids.As<uint32_t>(), surv2,
                                            input.row_count, state.device_id, out_mask)) {
                                        state.RecordKernelLaunch(1ULL);
                                        return out_mask;
                                    }
                                }
                                // VARCHAR gather exceeded 4 GiB or scatter unavailable: scatter
                                // fixed mask and AND with full VARCHAR evaluation (zero duplicate
                                // fixed predicate work).
                                DeviceColumn fixed_full_mask;
                                if (TryScatterBoolMaskOnGpu(sub_fixed_mask,
                                                            d_surv_ids.As<uint32_t>(), surviving,
                                                            input.row_count, state.device_id,
                                                            fixed_full_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    DeviceTable masked_in =
                                        MakeMaskedTableView(input, fixed_full_mask, state.device_id);
                                    DeviceColumn exp_mask = EvaluatePredListDirectOnGpu(
                                        state, masked_in, rem_varchar, site);
                                    return EvalBinaryVmOp(state, TENZZA_EOP_AND, fixed_full_mask,
                                                          exp_mask, LogicalType::BOOLEAN,
                                                          TENZZA_DTYPE_BOOL);
                                }
                            }
                        }
                    }

                    // Tier-0 selectivity >= 12.5% (or subset gather declined): reuse `first_mask`
                    // without re-evaluating `ranked[0]`.
                    if (rem_fixed.empty()) {
                        if (surviving < input.row_count / 4ULL) {
                            DeviceColumn sub_v_mask;
                            if (gather_and_eval_subset(rem_varchar, d_surv_ids, surviving,
                                                       sub_v_mask)) {
                                DeviceColumn out_mask;
                                if (TryScatterBoolMaskOnGpu(sub_v_mask, d_surv_ids.As<uint32_t>(),
                                                            surviving, input.row_count,
                                                            state.device_id, out_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    return out_mask;
                                }
                            }
                        }
                        DeviceTable masked_in =
                            MakeMaskedTableView(input, first_mask, state.device_id);
                        DeviceColumn exp_mask =
                            EvaluatePredListDirectOnGpu(state, masked_in, rem_varchar, site);
                        return EvalBinaryVmOp(state, TENZZA_EOP_AND, first_mask, exp_mask,
                                              LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                    }

                    DeviceColumn rem_fixed_mask =
                        EvaluatePredListDirectOnGpu(state, input, rem_fixed, site);
                    DeviceColumn cheap_mask = EvalBinaryVmOp(
                        state, TENZZA_EOP_AND, first_mask, rem_fixed_mask, LogicalType::BOOLEAN,
                        TENZZA_DTYPE_BOOL);
                    if (rem_varchar.empty()) {
                        return cheap_mask;
                    }

                    DeviceBuffer d_cheap_ids;
                    uint64_t cheap_surv = 0ULL;
                    select_mask_ids(cheap_mask, d_cheap_ids, cheap_surv);
                    if (cheap_surv == 0ULL) {
                        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN,
                                                       input.row_count, state.device_id);
                    }
                    if (cheap_surv < input.row_count / 4ULL) {
                        DeviceColumn sub_v_mask;
                        if (gather_and_eval_subset(rem_varchar, d_cheap_ids, cheap_surv,
                                                   sub_v_mask)) {
                            DeviceColumn out_mask;
                            if (TryScatterBoolMaskOnGpu(sub_v_mask, d_cheap_ids.As<uint32_t>(),
                                                        cheap_surv, input.row_count,
                                                        state.device_id, out_mask)) {
                                state.RecordKernelLaunch(1ULL);
                                return out_mask;
                            }
                        }
                    }
                    DeviceTable masked_in =
                        MakeMaskedTableView(input, cheap_mask, state.device_id);
                    DeviceColumn exp_mask =
                        EvaluatePredListDirectOnGpu(state, masked_in, rem_varchar, site);
                    return EvalBinaryVmOp(state, TENZZA_EOP_AND, cheap_mask, exp_mask,
                                          LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                }
            }

            // Stage B: Cheap non-VARCHAR vs expensive VARCHAR PREWHERE (in selectivity order).
            std::vector<const Expression *> cheap_preds;
            std::vector<const Expression *> expensive_preds;
            cheap_preds.reserve(ranked.size());
            expensive_preds.reserve(ranked.size());
            for (size_t i = 0; i < ranked.size(); ++i) {
                if (ranked[i].tier == 3) {
                    expensive_preds.push_back(ranked[i].expr);
                } else {
                    cheap_preds.push_back(ranked[i].expr);
                }
            }

            if (!cheap_preds.empty() && !expensive_preds.empty()) {
                DeviceColumn cheap_mask =
                    EvaluatePredListDirectOnGpu(state, input, cheap_preds, site);
                DeviceBuffer d_surv_ids;
                uint64_t surviving = 0ULL;
                select_mask_ids(cheap_mask, d_surv_ids, surviving);

                if (surviving == 0ULL) {
                    return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN,
                                                   input.row_count, state.device_id);
                }

                if (surviving < input.row_count / 4ULL) {
                    DeviceColumn sub_mask;
                    if (gather_and_eval_subset(expensive_preds, d_surv_ids, surviving, sub_mask)) {
                        DeviceColumn out_mask;
                        if (TryScatterBoolMaskOnGpu(sub_mask, d_surv_ids.As<uint32_t>(), surviving,
                                                    input.row_count, state.device_id, out_mask)) {
                            state.RecordKernelLaunch(1ULL);
                            return out_mask;
                        }
                    }
                }

                DeviceTable masked_in =
                    MakeMaskedTableView(input, cheap_mask, state.device_id);
                DeviceColumn exp_mask =
                    EvaluatePredListDirectOnGpu(state, masked_in, expensive_preds, site);
                return EvalBinaryVmOp(state, TENZZA_EOP_AND, cheap_mask, exp_mask,
                                      LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            }

            std::vector<const Expression *> ordered_preds;
            ordered_preds.reserve(ranked.size());
            for (size_t i = 0; i < ranked.size(); ++i) {
                ordered_preds.push_back(ranked[i].expr);
            }
            return EvaluatePredListDirectOnGpu(state, input, ordered_preds, site);
        }
    }

    return EvaluatePredListDirectOnGpu(state, input, flat_preds, site);
}

// Evaluates a WHERE conjunction directly into compacted surviving `uint32_t` row IDs
// (`d_surv_ids_out`, `surviving_out`) using selectivity-ordered PREWHERE cascades and optional
// ZoneMap-clamped candidate row IDs (`d_init_row_ids_or_null`), avoiding 100M-row BOOL scatter
// and redundant second `select_nonzero` passes on selective multi-predicate scans.
bool TryEvaluateConjunctionToRowIdsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site,
                                         const DeviceBuffer *d_init_row_ids_or_null,
                                         uint64_t init_row_count,
                                         DeviceBuffer &d_surv_ids_out,
                                         uint64_t &surviving_out) {
    surviving_out = 0ULL;
    d_surv_ids_out.Reset();

    if (site != ExprLoweringSite::WHERE_FILTER || !state.forced_variant.empty() ||
        input.has_filter_bitmask || input.row_count == 0ULL ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        predicates.empty()) {
        return false;
    }

    std::vector<const Expression *> flat_preds;
    flat_preds.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) {
        if (predicates[i]) {
            FlattenAndPredicates(*predicates[i], flat_preds);
        }
    }
    if (flat_preds.empty()) {
        return false;
    }

    const bool has_init_ids = (d_init_row_ids_or_null != nullptr);
    if (!has_init_ids && (input.row_count < 100000ULL || flat_preds.size() < 2u)) {
        return false;
    }
    if (has_init_ids && init_row_count == 0ULL) {
        return true;
    }

    ExprLoweringOptions classify_opts;
    classify_opts.site = site;
    classify_opts.external_input_types.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        classify_opts.external_input_types.push_back(input.columns[c].logical_type);
    }
    std::vector<RankedConjunctionPred> ranked;
    ranked.reserve(flat_preds.size());
    for (size_t i = 0u; i < flat_preds.size(); ++i) {
        const Expression *p = flat_preds[i];
        CheckNonBinaryCollationOrThrow(*p);
        if (p->IsVolatile() || p->HasSubquery() || ContainsErrorFunction(*p)) {
            return false;
        }
        ranked.push_back(ClassifyConjunctionPredicate(*p, i, classify_opts));
    }

    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const RankedConjunctionPred &a, const RankedConjunctionPred &b) {
                         if (a.tier != b.tier) return a.tier < b.tier;
                         if (a.sub_rank != b.sub_rank) return a.sub_rank < b.sub_rank;
                         return a.orig_idx < b.orig_idx;
                     });

    const PrimitivesApiTable &papi = GetPrimitivesApi();

    auto select_mask_ids = [&](DeviceColumn &mask, uint64_t n_rows, DeviceBuffer &d_ids_out,
                               uint64_t &surv_out) {
        if (mask.IsStoreRef()) {
            EnsureFlatOnGpu(mask, state.device_id);
        }
        if (mask.dtype != TENZZA_DTYPE_BOOL) {
            mask = CastColumnOnGpu(state, mask, LogicalType::BOOLEAN);
        }
        d_ids_out.Allocate(n_rows * sizeof(uint32_t), state.device_id);
        surv_out = 0ULL;
        CheckPrimStatus(papi.select_nonzero(mask.data.As<uint8_t>(), mask.valid_bits.As<uint64_t>(),
                                           n_rows, d_ids_out.As<uint32_t>(), &surv_out,
                                           state.device_id),
                       "TryEvaluateConjunctionToRowIdsOnGpu:select_nonzero");
        state.RecordKernelLaunch(1ULL);
    };

    auto map_sub_ids = [&](const DeviceBuffer &d_base_ids, uint64_t base_count,
                           const DeviceBuffer &d_sub_ids, uint64_t sub_count,
                           DeviceBuffer &d_mapped_out) {
        if (sub_count == 0ULL) {
            d_mapped_out.Reset();
            return;
        }
        d_mapped_out.Allocate(sub_count * sizeof(uint32_t), state.device_id);
        TenzzaColumnView src_ids_v;
        std::memset(&src_ids_v, 0, sizeof(src_ids_v));
        src_ids_v.d_data = d_base_ids.Data();
        src_ids_v.row_count = base_count;
        src_ids_v.dtype = TENZZA_DTYPE_U32;
        src_ids_v.storage_kind = TENZZA_STORAGE_FLAT;

        TenzzaColumnView dst_ids_v;
        std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
        dst_ids_v.d_data = d_mapped_out.Data();
        dst_ids_v.row_count = sub_count;
        dst_ids_v.dtype = TENZZA_DTYPE_U32;
        dst_ids_v.storage_kind = TENZZA_STORAGE_FLAT;

        CheckPrimStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(), sub_count, 0u, &dst_ids_v,
                                   state.device_id),
                       "TryEvaluateConjunctionToRowIdsOnGpu:map_ids");
        state.RecordKernelLaunch(1ULL);
    };

    auto gather_and_eval_subset = [&](const std::vector<const Expression *> &sub_preds,
                                      const DeviceBuffer &d_ids, uint64_t surv,
                                      DeviceColumn &sub_mask_out) -> bool {
        std::vector<uint8_t> col_needed(input.columns.size(), 0u);
        bool all_resolved = true;
        for (size_t i = 0u; i < sub_preds.size() && all_resolved; ++i) {
            CollectReferencedInputCols(*sub_preds[i], input, col_needed, all_resolved);
        }
        if (!all_resolved) {
            return false;
        }
        DeviceTable sub_table;
        sub_table.row_count = surv;
        sub_table.device_id = state.device_id;
        sub_table.bindings = input.bindings;
        sub_table.columns.resize(input.columns.size());
        try {
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (col_needed[c] != 0u) {
                    sub_table.columns[c] = GatherColumn(input.columns[c], d_ids.As<int32_t>(),
                                                           surv, false, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                } else {
                    sub_table.columns[c].logical_type = input.columns[c].logical_type;
                    sub_table.columns[c].dtype = input.columns[c].dtype;
                    sub_table.columns[c].row_count = surv;
                    sub_table.columns[c].device_id = state.device_id;
                }
            }
        } catch (const OutOfRangeException &) {
            return false;
        } catch (const FlatVarcharOverflowException &) {
            return false;
        }
        sub_mask_out = EvaluatePredListDirectOnGpu(state, sub_table, sub_preds, site);
        if (sub_mask_out.IsStoreRef()) {
            EnsureFlatOnGpu(sub_mask_out, state.device_id);
        }
        if (sub_mask_out.dtype != TENZZA_DTYPE_BOOL) {
            sub_mask_out = CastColumnOnGpu(state, sub_mask_out, LogicalType::BOOLEAN);
        }
        return true;
    };

    auto filter_subset_in_place = [&](const std::vector<const Expression *> &sub_preds,
                                      DeviceBuffer &cur_ids, uint64_t &cur_count) -> bool {
        if (sub_preds.empty() || cur_count == 0ULL) {
            return true;
        }
        DeviceColumn sub_mask;
        if (!gather_and_eval_subset(sub_preds, cur_ids, cur_count, sub_mask)) {
            return false;
        }
        DeviceBuffer d_sub_ids;
        uint64_t next_count = 0ULL;
        select_mask_ids(sub_mask, cur_count, d_sub_ids, next_count);
        if (next_count == 0ULL) {
            cur_ids.Reset();
            cur_count = 0ULL;
            return true;
        }
        if (next_count == cur_count) {
            return true;
        }
        DeviceBuffer mapped;
        map_sub_ids(cur_ids, cur_count, d_sub_ids, next_count, mapped);
        cur_ids = std::move(mapped);
        cur_count = next_count;
        return true;
    };

    // Case 1: ZoneMap-clamped candidate row IDs supplied by caller.
    if (has_init_ids) {
        DeviceBuffer cur_ids = d_init_row_ids_or_null->Share();
        uint64_t cur_count = init_row_count;

        if (ranked.size() == 1u) {
            std::vector<const Expression *> single_pred(1u, ranked[0].expr);
            if (!filter_subset_in_place(single_pred, cur_ids, cur_count)) {
                return false;
            }
            d_surv_ids_out = std::move(cur_ids);
            surviving_out = cur_count;
            return true;
        }

        size_t start_idx = 0u;
        if (ranked[0].tier == 0) {
            std::vector<const Expression *> first_pred(1u, ranked[0].expr);
            if (!filter_subset_in_place(first_pred, cur_ids, cur_count)) {
                return false;
            }
            if (cur_count == 0ULL) {
                surviving_out = 0ULL;
                return true;
            }
            start_idx = 1u;
        }

        std::vector<const Expression *> rem_fixed;
        std::vector<const Expression *> rem_varchar;
        rem_fixed.reserve(ranked.size() - start_idx);
        rem_varchar.reserve(ranked.size() - start_idx);
        for (size_t i = start_idx; i < ranked.size(); ++i) {
            if (ranked[i].tier == 3) {
                rem_varchar.push_back(ranked[i].expr);
            } else {
                rem_fixed.push_back(ranked[i].expr);
            }
        }
        if (!filter_subset_in_place(rem_fixed, cur_ids, cur_count)) {
            return false;
        }
        if (cur_count == 0ULL) {
            surviving_out = 0ULL;
            return true;
        }
        if (!filter_subset_in_place(rem_varchar, cur_ids, cur_count)) {
            return false;
        }
        d_surv_ids_out = std::move(cur_ids);
        surviving_out = cur_count;
        return true;
    }

    // Case 2: Full-table selective cascade directly into compacted surviving row IDs.
    // Stage A: Tier-0 non-flag equality-first short-circuit.
    if (input.row_count >= 262144ULL && ranked[0].tier == 0 && ranked.size() >= 2u) {
        std::vector<uint8_t> first_cols(input.columns.size(), 0u);
        std::vector<uint8_t> rest_cols(input.columns.size(), 0u);
        bool first_res = true;
        bool rest_res = true;
        CollectReferencedInputCols(*ranked[0].expr, input, first_cols, first_res);
        bool any_rest_varchar = false;
        for (size_t i = 1u; i < ranked.size(); ++i) {
            if (ranked[i].tier == 3) {
                any_rest_varchar = true;
            }
            CollectReferencedInputCols(*ranked[i].expr, input, rest_cols, rest_res);
        }
        bool rest_reads_extra_col = any_rest_varchar;
        if (!rest_reads_extra_col && first_res && rest_res) {
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (rest_cols[c] != 0u && first_cols[c] == 0u) {
                    rest_reads_extra_col = true;
                    break;
                }
            }
        }

        if (rest_reads_extra_col) {
            DeviceColumn first_mask = EvaluateExprOnGpu(state, input, *ranked[0].expr, site);
            DeviceBuffer d_cur_ids;
            uint64_t cur_surv = 0ULL;
            select_mask_ids(first_mask, input.row_count, d_cur_ids, cur_surv);
            if (cur_surv == 0ULL) {
                surviving_out = 0ULL;
                return true;
            }

            std::vector<const Expression *> rem_fixed;
            std::vector<const Expression *> rem_varchar;
            rem_fixed.reserve(ranked.size() - 1u);
            rem_varchar.reserve(ranked.size() - 1u);
            for (size_t i = 1u; i < ranked.size(); ++i) {
                if (ranked[i].tier == 3) {
                    rem_varchar.push_back(ranked[i].expr);
                } else {
                    rem_fixed.push_back(ranked[i].expr);
                }
            }

            if (cur_surv * 8ULL < input.row_count) {
                if (filter_subset_in_place(rem_fixed, d_cur_ids, cur_surv)) {
                    if (cur_surv == 0ULL) {
                        surviving_out = 0ULL;
                        return true;
                    }
                    if (rem_varchar.empty()) {
                        d_surv_ids_out = std::move(d_cur_ids);
                        surviving_out = cur_surv;
                        return true;
                    }
                    if (filter_subset_in_place(rem_varchar, d_cur_ids, cur_surv)) {
                        d_surv_ids_out = std::move(d_cur_ids);
                        surviving_out = cur_surv;
                        return true;
                    }
                }
            }

            // Tier-0 selectivity >= 12.5% (or subset gather declined): reuse `first_mask` without
            // re-evaluating `ranked[0]`.
            if (rem_fixed.empty()) {
                if (cur_surv < input.row_count / 4ULL &&
                    filter_subset_in_place(rem_varchar, d_cur_ids, cur_surv)) {
                    d_surv_ids_out = std::move(d_cur_ids);
                    surviving_out = cur_surv;
                    return true;
                }
                DeviceTable masked_in =
                    MakeMaskedTableView(input, first_mask, state.device_id);
                DeviceColumn exp_mask =
                    EvaluatePredListDirectOnGpu(state, masked_in, rem_varchar, site);
                DeviceColumn final_mask = EvalBinaryVmOp(
                    state, TENZZA_EOP_AND, first_mask, exp_mask, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                select_mask_ids(final_mask, input.row_count, d_surv_ids_out, surviving_out);
                return true;
            }

            DeviceColumn rem_fixed_mask =
                EvaluatePredListDirectOnGpu(state, input, rem_fixed, site);
            DeviceColumn cheap_mask = EvalBinaryVmOp(
                state, TENZZA_EOP_AND, first_mask, rem_fixed_mask, LogicalType::BOOLEAN,
                TENZZA_DTYPE_BOOL);
            if (rem_varchar.empty()) {
                select_mask_ids(cheap_mask, input.row_count, d_surv_ids_out, surviving_out);
                return true;
            }
            DeviceBuffer d_cheap_ids;
            uint64_t cheap_surv = 0ULL;
            select_mask_ids(cheap_mask, input.row_count, d_cheap_ids, cheap_surv);
            if (cheap_surv == 0ULL) {
                surviving_out = 0ULL;
                return true;
            }
            if (cheap_surv < input.row_count / 4ULL &&
                filter_subset_in_place(rem_varchar, d_cheap_ids, cheap_surv)) {
                d_surv_ids_out = std::move(d_cheap_ids);
                surviving_out = cheap_surv;
                return true;
            }
            DeviceTable masked_in =
                MakeMaskedTableView(input, cheap_mask, state.device_id);
            DeviceColumn exp_mask =
                EvaluatePredListDirectOnGpu(state, masked_in, rem_varchar, site);
            DeviceColumn final_mask = EvalBinaryVmOp(state, TENZZA_EOP_AND, cheap_mask, exp_mask,
                                                        LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            select_mask_ids(final_mask, input.row_count, d_surv_ids_out, surviving_out);
            return true;
        }
    }

    // Stage B: Cheap non-VARCHAR vs expensive VARCHAR cascade directly into surviving row IDs.
    std::vector<const Expression *> cheap_preds;
    std::vector<const Expression *> expensive_preds;
    cheap_preds.reserve(ranked.size());
    expensive_preds.reserve(ranked.size());
    for (size_t i = 0u; i < ranked.size(); ++i) {
        if (ranked[i].tier == 3) {
            expensive_preds.push_back(ranked[i].expr);
        } else {
            cheap_preds.push_back(ranked[i].expr);
        }
    }
    if (!cheap_preds.empty() && !expensive_preds.empty()) {
        DeviceColumn cheap_mask = EvaluatePredListDirectOnGpu(state, input, cheap_preds, site);
        DeviceBuffer d_cheap_ids;
        uint64_t cheap_surv = 0ULL;
        select_mask_ids(cheap_mask, input.row_count, d_cheap_ids, cheap_surv);
        if (cheap_surv == 0ULL) {
            surviving_out = 0ULL;
            return true;
        }
        if (cheap_surv < input.row_count / 4ULL &&
            filter_subset_in_place(expensive_preds, d_cheap_ids, cheap_surv)) {
            d_surv_ids_out = std::move(d_cheap_ids);
            surviving_out = cheap_surv;
            return true;
        }
        DeviceTable masked_in = MakeMaskedTableView(input, cheap_mask, state.device_id);
        DeviceColumn exp_mask = EvaluatePredListDirectOnGpu(state, masked_in, expensive_preds, site);
        DeviceColumn final_mask = EvalBinaryVmOp(state, TENZZA_EOP_AND, cheap_mask, exp_mask,
                                                    LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        select_mask_ids(final_mask, input.row_count, d_surv_ids_out, surviving_out);
        return true;
    }

    return false;
}

} // namespace tenzza
} // namespace duckdb
