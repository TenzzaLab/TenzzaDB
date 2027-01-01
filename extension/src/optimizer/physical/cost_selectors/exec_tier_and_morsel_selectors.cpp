// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Scan/filter/window lowering metadata and resident-passthrough AQE policy changes are licensed under LicenseRef-MITNAR-1.0.
// Phase-2 Cost-Based Selectors 4 & 6 (strict -std=c++11; ZERO executor/ includes):
//   - SINGLE centralized `ExecutionTier` (`Tier1Base` / `Tier2Spec`) planning gate
//     with fail-closed `forced_variant` validation against `KernelRegistry`
//   - Selector 4: Stage ExecTier (Planner-Selected AOT first-class + preserved
//     C ABI E1/E2 AOT/Lift + E5 JIT / E4 Microtile / E3 BytecodeVM) & Sort/Window/Scan
//   - Selector 6: <0.5 ms indivisible-breaker VRAM pre-check skip & adaptive
//     RowGroup-aligned initial morsel sizing (with 1-morsel natural degeneration)
// SC-08 compliant (uses CanonicalFuncName; zero raw StringUtil::Lower on function.name).

#include "optimizer/physical/physical_plan_selector.hpp"

#include "abi/ops_dispatch.hpp"
#include "common/duckdb_type_bridge.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/gpu_cost_model.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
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
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>

namespace duckdb {
namespace tenzza {
namespace physical_selectors {

namespace {

static const int kMaxTreeDepth = 128;
static const int kMaxExprDepth = 48;
static const uint32_t kTinyAluMaxInstrs = 48u;
static const uint32_t kTinyAluMaxLiveRegs = 8u;
static const int64_t kTinyAluTopNMaxLimit = 65536;
static const uint64_t kE5JitLargeMinRows = 250000ULL;
static const uint64_t kE5ExprJitMinRows = 4096ULL;
static const uint32_t kE5ExprMediumMinComputeOps = 6u;
static const uint64_t kE4MicrotileMinRows = 65536ULL;
static const uint64_t kRowGroupRows = 122880ULL;
static const uint64_t kMinAlignedMorselRows = 18ULL * kRowGroupRows; // 2,211,840 (>= 2,097,152)
static const uint64_t kMaxAlignedMorselRows = 68ULL * kRowGroupRows; // 8,355,840 (<= 8,388,608)
static const uint64_t kRowIdPointLookupMaxBuildRows = 65536ULL;

void EnsureAllKernelVariantsRegisteredOnce() {
    static std::once_flag once_flag;
    std::call_once(once_flag, []() {
        KernelRegistry &registry = KernelRegistry::Instance();
        registry.EnsureBuiltinRegistered();
        RegisterStringExprEngineVariants();
        EnsureAnalyticalKernelVariantsRegistered(registry);
    });
}

uint64_t NodeEstRows(const ExecNode &node) {
    if (node.est_stats.populated) {
        return node.est_stats.est_rows;
    }
    if (node.has_estimated_cardinality) {
        return node.estimated_cardinality;
    }
    if (node.kind == ExecNodeKind::EMPTY_RESULT) {
        return 0ULL;
    }
    if (node.kind == ExecNodeKind::DUMMY_SCAN) {
        return 1ULL;
    }
    return 65536ULL;
}

uint32_t NodeEstRowBytes(const ExecNode &node) {
    if (node.est_stats.populated && node.est_stats.est_row_bytes >= 8u) {
        return node.est_stats.est_row_bytes;
    }
    uint32_t sum = 0u;
    for (size_t i = 0u; i < node.output_types.size(); ++i) {
        const size_t w = DuckDbScalarByteWidth(node.output_types[i]);
        sum += (w > 0u) ? static_cast<uint32_t>(w) : 24u;
    }
    return (sum >= 8u) ? sum : 16u;
}

bool IsFixedWidthScalar64(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::SQLNULL:
        return true;
    case LogicalTypeId::DECIMAL:
        return lt.InternalType() != PhysicalType::INT128;
    default:
        return false;
    }
}

bool IsI128Type(const LogicalType &lt) {
    if (lt.id() == LogicalTypeId::HUGEINT || lt.id() == LogicalTypeId::UHUGEINT ||
        lt.id() == LogicalTypeId::UUID || lt.id() == LogicalTypeId::INTERVAL) {
        return true;
    }
    return lt.id() == LogicalTypeId::DECIMAL && lt.InternalType() == PhysicalType::INT128;
}

bool IsVarcharOrBlob(const LogicalType &lt) {
    return lt.id() == LogicalTypeId::VARCHAR || lt.id() == LogicalTypeId::BLOB;
}

bool IsNestedType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::LIST:
    case LogicalTypeId::STRUCT:
    case LogicalTypeId::MAP:
    case LogicalTypeId::ARRAY:
    case LogicalTypeId::UNION:
        return true;
    default:
        return false;
    }
}

bool IsConstStringEqualsCi(const Expression &expr, const char *a, const char *b) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull() || ce.value.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const std::string s = StringUtil::Lower(ce.value.ToString());
    return s == a || (b != nullptr && s == b);
}

struct ExprCostShape {
    uint32_t est_instrs;
    uint32_t est_live_regs;
    uint32_t compute_ops;
    uint32_t distinct_col_refs;
    bool all_fixed_width;
    bool has_i128;
    bool has_varchar;
    bool has_nested_or_complex;
    bool has_scaled_decimal_to_f64;
    bool has_decimal_mul_affine;
    bool has_cond_affine;
    bool has_extract_year;
    bool has_date_trunc_min;
    bool has_linear_affine;

    ExprCostShape()
        : est_instrs(0u),
          est_live_regs(0u),
          compute_ops(0u),
          distinct_col_refs(0u),
          all_fixed_width(true),
          has_i128(false),
          has_varchar(false),
          has_nested_or_complex(false),
          has_scaled_decimal_to_f64(false),
          has_decimal_mul_affine(false),
          has_cond_affine(false),
          has_extract_year(false),
          has_date_trunc_min(false),
          has_linear_affine(false) {}

    bool IsTinyAluEligible() const {
        return est_instrs > 0u && est_instrs <= kTinyAluMaxInstrs &&
               est_live_regs <= kTinyAluMaxLiveRegs && all_fixed_width && !has_i128 &&
               !has_varchar && !has_nested_or_complex && !has_scaled_decimal_to_f64;
    }
};

uint32_t InspectExprRecursive(const Expression &expr, ExprCostShape &shape, int depth) {
    if (depth > kMaxExprDepth) {
        shape.has_nested_or_complex = true;
        shape.all_fixed_width = false;
        return 16u;
    }
    if (expr.IsVolatile() || expr.HasSubquery()) {
        shape.has_nested_or_complex = true;
        shape.all_fixed_width = false;
    }

    const LogicalType &rt = expr.return_type;
    if (IsI128Type(rt)) {
        shape.has_i128 = true;
        shape.all_fixed_width = false;
    } else if (IsVarcharOrBlob(rt)) {
        shape.has_varchar = true;
        shape.all_fixed_width = false;
    } else if (IsNestedType(rt)) {
        shape.has_nested_or_complex = true;
        shape.all_fixed_width = false;
    } else if (!IsFixedWidthScalar64(rt)) {
        shape.all_fixed_width = false;
    }

    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
        shape.est_instrs += 1u;
        shape.distinct_col_refs += 1u;
        return 1u;

    case ExpressionClass::BOUND_CONSTANT:
        shape.est_instrs += 1u;
        return 1u;

    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (ce.try_cast) {
            shape.has_nested_or_complex = true;
        }
        if (ce.child) {
            if (ce.child->return_type.id() == LogicalTypeId::DECIMAL &&
                DecimalType::GetScale(ce.child->return_type) > 0u &&
                (rt.id() == LogicalTypeId::DOUBLE || rt.id() == LogicalTypeId::FLOAT)) {
                shape.has_scaled_decimal_to_f64 = true;
            }
            const uint32_t regs = InspectExprRecursive(*ce.child, shape, depth + 1);
            shape.est_instrs += 1u;
            shape.compute_ops += 1u;
            shape.est_live_regs = std::max(shape.est_live_regs, regs);
            return regs;
        }
        return 1u;
    }

    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const uint32_t r0 = cmp.left ? InspectExprRecursive(*cmp.left, shape, depth + 1) : 1u;
        const uint32_t r1 = cmp.right ? InspectExprRecursive(*cmp.right, shape, depth + 1) : 1u;
        shape.est_instrs += 1u;
        shape.compute_ops += 1u;
        const uint32_t regs = (r0 == r1) ? (r0 + 1u) : std::max(r0, r1);
        shape.est_live_regs = std::max(shape.est_live_regs, regs);
        return regs;
    }

    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        uint32_t max_r = 1u;
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                const uint32_t r = InspectExprRecursive(*conj.children[i], shape, depth + 1);
                max_r = std::max(max_r, (i > 0u) ? (r + 1u) : r);
            }
        }
        shape.est_instrs += static_cast<uint32_t>(std::max<size_t>(1u, conj.children.size()));
        shape.compute_ops += static_cast<uint32_t>(std::max<size_t>(1u, conj.children.size()));
        shape.est_live_regs = std::max(shape.est_live_regs, max_r);
        return max_r;
    }

    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        uint32_t r = bt.input ? InspectExprRecursive(*bt.input, shape, depth + 1) : 1u;
        if (bt.lower) {
            r = std::max(r, InspectExprRecursive(*bt.lower, shape, depth + 1) + 1u);
        }
        if (bt.upper) {
            r = std::max(r, InspectExprRecursive(*bt.upper, shape, depth + 1) + 1u);
        }
        shape.est_instrs += 3u;
        shape.compute_ops += 2u;
        shape.est_live_regs = std::max(shape.est_live_regs, r);
        return r;
    }

    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        uint32_t max_r = 1u;
        bool check_is_cmp = false;
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (ce.case_checks[i].when_expr) {
                if (ce.case_checks[i].when_expr->GetExpressionClass() ==
                        ExpressionClass::BOUND_COMPARISON ||
                    ce.case_checks[i].when_expr->GetExpressionClass() ==
                        ExpressionClass::BOUND_CONJUNCTION ||
                    ce.case_checks[i].when_expr->GetExpressionClass() ==
                        ExpressionClass::BOUND_BETWEEN) {
                    check_is_cmp = true;
                }
                max_r = std::max(
                    max_r, InspectExprRecursive(*ce.case_checks[i].when_expr, shape, depth + 1));
            }
            if (ce.case_checks[i].then_expr) {
                max_r = std::max(
                    max_r,
                    InspectExprRecursive(*ce.case_checks[i].then_expr, shape, depth + 1) + 1u);
            }
        }
        if (ce.else_expr) {
            max_r = std::max(max_r, InspectExprRecursive(*ce.else_expr, shape, depth + 1) + 1u);
        }
        if (check_is_cmp && ce.case_checks.size() == 1u && IsFixedWidthScalar64(rt)) {
            shape.has_cond_affine = true;
        }
        shape.est_instrs += static_cast<uint32_t>(ce.case_checks.size() * 2u + 1u);
        shape.compute_ops += static_cast<uint32_t>(ce.case_checks.size() + 1u);
        shape.est_live_regs = std::max(shape.est_live_regs, max_r);
        return max_r;
    }

    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        uint32_t max_r = 1u;
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (op.children[i]) {
                max_r = std::max(max_r, InspectExprRecursive(*op.children[i], shape, depth + 1) +
                                            ((i > 0u) ? 1u : 0u));
            }
        }
        shape.est_instrs += static_cast<uint32_t>(std::max<size_t>(1u, op.children.size()));
        shape.compute_ops += 1u;
        shape.est_live_regs = std::max(shape.est_live_regs, max_r);
        return max_r;
    }

    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        // SC-08: strictly canonicalized function name lookup
        const std::string cname = CanonicalFuncName(fn);

        if (cname == "year") {
            shape.has_extract_year = true;
        } else if ((cname == "extract" || cname == "date_part") && fn.children.size() == 2u &&
                   fn.children[0] && IsConstStringEqualsCi(*fn.children[0], "year", "yr")) {
            shape.has_extract_year = true;
        } else if (cname == "date_trunc" && fn.children.size() == 2u && fn.children[0] &&
                   IsConstStringEqualsCi(*fn.children[0], "minute", "min")) {
            shape.has_date_trunc_min = true;
        } else if (cname == "*" && fn.children.size() == 2u &&
                   rt.id() == LogicalTypeId::DECIMAL) {
            shape.has_decimal_mul_affine = true;
        } else if ((cname == "+" || cname == "-" || cname == "*") && fn.children.size() == 2u &&
                   IsFixedWidthScalar64(rt)) {
            shape.has_linear_affine = true;
        } else if (cname == "regexp_matches" || cname == "regexp_replace" ||
                   cname == "regexp_extract" || cname == "json_extract" ||
                   cname == "json_extract_string" || cname == "strftime" ||
                   cname == "strptime" || cname == "try_strptime") {
            shape.has_nested_or_complex = true;
        }

        uint32_t max_r = 1u;
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                continue;
            }
            if (i == 0u &&
                (cname == "extract" || cname == "date_part" || cname == "date_trunc") &&
                fn.children[i]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[i]->return_type.id() == LogicalTypeId::VARCHAR) {
                continue;
            }
            const uint32_t r = InspectExprRecursive(*fn.children[i], shape, depth + 1);
            max_r = std::max(max_r, (i > 0u) ? (r + 1u) : r);
        }
        shape.est_instrs += 1u;
        shape.compute_ops += 1u;
        shape.est_live_regs = std::max(shape.est_live_regs, max_r);
        return max_r;
    }

    case ExpressionClass::BOUND_AGGREGATE: {
        const BoundAggregateExpression &ba = expr.Cast<BoundAggregateExpression>();
        uint32_t max_r = 1u;
        for (size_t i = 0u; i < ba.children.size(); ++i) {
            if (ba.children[i]) {
                max_r = std::max(max_r, InspectExprRecursive(*ba.children[i], shape, depth + 1));
            }
        }
        if (ba.filter) {
            max_r = std::max(max_r, InspectExprRecursive(*ba.filter, shape, depth + 1) + 1u);
        }
        shape.est_live_regs = std::max(shape.est_live_regs, max_r);
        return max_r;
    }

    default:
        shape.has_nested_or_complex = true;
        shape.all_fixed_width = false;
        shape.est_instrs += 2u;
        return 2u;
    }
}

bool HasCompressedScanChild(const ExecNode &node) {
    if (node.children.empty() || !node.children[0]) {
        return false;
    }
    const ExecNodeKind ck = node.children[0]->kind;
    return ck == ExecNodeKind::SEQ_SCAN || ck == ExecNodeKind::DIRECT_STORAGE_SCAN;
}

const ColumnStatSummary *ResolveChildColStatForRef(const Expression &expr, const ExecNode &child) {
    const size_t n = child.est_stats.col_stats.size();
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return nullptr;
        }
        for (size_t i = 0u; i < child.output_bindings.size() && i < n; ++i) {
            if (child.output_bindings[i] == cr.binding) {
                return &child.est_stats.col_stats[i];
            }
        }
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < n) {
            return &child.est_stats.col_stats[static_cast<size_t>(idx)];
        }
    }
    return nullptr;
}

void CollectReferencedChildColStatsRec(const Expression &expr,
                                       const ExecNode &child,
                                       bool varchar_only,
                                       bool &all_resolved_out,
                                       std::vector<const ColumnStatSummary *> &out,
                                       int depth) {
    if (depth > 64) {
        all_resolved_out = false;
        return;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        if (!varchar_only || expr.return_type.id() == LogicalTypeId::VARCHAR) {
            const ColumnStatSummary *cs = ResolveChildColStatForRef(expr, child);
            if (cs == nullptr) {
                all_resolved_out = false;
            } else {
                out.push_back(cs);
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        CollectReferencedChildColStatsRec(ch, child, varchar_only, all_resolved_out, out,
                                          depth + 1);
    });
}

bool HasExactStorageDictMetadata(const ExecNode &node) {
    if (node.children.empty() || !node.children[0]) {
        return false;
    }
    const ExecNode &child = *node.children[0];
    bool all_resolved = true;
    std::vector<const ColumnStatSummary *> refs;
    if (node.kind == ExecNodeKind::AGGREGATE) {
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            if (node.groups[g]) {
                CollectReferencedChildColStatsRec(*node.groups[g], child, true, all_resolved, refs,
                                                  0);
            }
        }
    } else if (node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::PROJECTION) {
        for (size_t e = 0u; e < node.expressions.size(); ++e) {
            if (node.expressions[e]) {
                CollectReferencedChildColStatsRec(*node.expressions[e], child, true, all_resolved,
                                                  refs, 0);
            }
        }
    } else {
        return false;
    }
    if (!all_resolved || refs.empty()) {
        return false;
    }
    for (size_t i = 0u; i < refs.size(); ++i) {
        if (!refs[i]->has_exact_storage_dict_bound ||
            refs[i]->ndv_trust != DataFeatureTrust::StorageMetadataExact) {
            return false;
        }
    }
    return true;
}

bool HasVerifiedRleInput(const ExecNode &node) {
    if (node.children.empty() || !node.children[0] || node.expressions.empty()) {
        return false;
    }
    const ExecNode &child = *node.children[0];
    bool all_resolved = true;
    std::vector<const ColumnStatSummary *> refs;
    for (size_t e = 0u; e < node.expressions.size(); ++e) {
        if (node.expressions[e]) {
            CollectReferencedChildColStatsRec(*node.expressions[e], child, false, all_resolved,
                                              refs, 0);
        }
    }
    if (!all_resolved || refs.empty()) {
        return false;
    }
    for (size_t i = 0u; i < refs.size(); ++i) {
        if (!refs[i]->is_rle_encoded_verified) {
            return false;
        }
    }
    return true;
}

bool HasWindowDistinctExpr(const ExecNode &node) {
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (node.expressions[i] &&
            node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_WINDOW &&
            node.expressions[i]->Cast<BoundWindowExpression>().distinct) {
            return true;
        }
    }
    return false;
}

ScanDispatchKind ResolveScanDispatch(const ExecNode &node) {
    if (node.kind == ExecNodeKind::LIMIT) {
        return (node.has_limit && node.limit_val >= 0) ? ScanDispatchKind::EarlyStopLimit
                                                       : ScanDispatchKind::StandardScan;
    }
    if (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        return (node.phys_plan.scan_strategy == ScanStrategy::DirectStorageGpuResident)
                   ? ScanDispatchKind::DirectResidentScan
                   : ScanDispatchKind::StandardScan;
    }
    if (node.kind == ExecNodeKind::SEQ_SCAN) {
        if ((node.table_filters && !node.table_filters->filters.empty()) ||
            !node.expressions.empty()) {
            return ScanDispatchKind::FusedStoreScanFilterProj;
        }
        if (node.phys_plan.scan_strategy == ScanStrategy::DuckDbResidentCompressed ||
            node.phys_plan.scan_strategy == ScanStrategy::TzdbNativeCpuOrGpu) {
            return ScanDispatchKind::DirectResidentScan;
        }
    }
    return ScanDispatchKind::StandardScan;
}

SortTopNDispatchKind ResolveSortDispatch(SortStrategy s) {
    switch (s) {
    case SortStrategy::TinyAluFusedTopN: return SortTopNDispatchKind::FusedExprSortTopN;
    case SortStrategy::ChunkedVarcharTopN: return SortTopNDispatchKind::StreamingChunkedTopK;
    case SortStrategy::TopNHeapOrPartial: return SortTopNDispatchKind::RadixTopK;
    case SortStrategy::FullRadixOrMergeSort:
    default: return SortTopNDispatchKind::StandardSort;
    }
}

bool IsAllWindowExprsHashFast(const ExecNode &node) {
    if (node.kind != ExecNodeKind::WINDOW || !node.window_lowering.has_scratch_facts ||
        node.window_lowering.expr_scratch_facts.empty()) return false;
    for (size_t i = 0u; i < node.window_lowering.expr_scratch_facts.size(); ++i) {
        const WindowExprScratchFacts &f = node.window_lowering.expr_scratch_facts[i];
        if (!f.valid_window || !f.is_unord_fast_agg_shape) return false;
    }
    return true;
}

WindowDispatchKind ResolveWindowDispatch(const ExecNode &node) {
    switch (node.phys_plan.window_strategy) {
    case WindowStrategy::QualifyTopK: return WindowDispatchKind::QualifyTopK;
    case WindowStrategy::ScratchPartitioned: return WindowDispatchKind::PartitionedWindow;
    case WindowStrategy::BoundedRowsFrame:
        return HasWindowDistinctExpr(node) ? WindowDispatchKind::FramedDistinctWindow
                                           : WindowDispatchKind::StandardWindow;
    case WindowStrategy::GeneralPartitioned:
    default:
        return IsAllWindowExprsHashFast(node) ? WindowDispatchKind::HashFastWindow
                                              : WindowDispatchKind::StandardWindow;
    }
}

void FinalizeNodeGateAndOwner(ExecNode &node, bool prefer_storage_exact_trust = false) {
    node.phys_plan.owner_component = OwnerComponent::OptimizerRoute;
    node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
    if (node.kind != ExecNodeKind::AGGREGATE && node.kind != ExecNodeKind::COMPARISON_JOIN &&
        node.kind != ExecNodeKind::ANY_JOIN && node.kind != ExecNodeKind::CROSS_PRODUCT &&
        node.kind != ExecNodeKind::DELIM_JOIN && node.kind != ExecNodeKind::ASOF_JOIN) {
        DataFeatureTrust t = ResolveDataFeatureTrust(node);
        if (t == DataFeatureTrust::UnverifiedEstimate && prefer_storage_exact_trust) {
            t = DataFeatureTrust::StorageMetadataExact;
        }
        node.phys_plan.data_feature_trust = t;
    }
}

static const uint32_t kSeqScanTinyAluMaxLeafFilters = 8u;
static const int kMaxTableFilterDepth = 16;

bool CanStampScanExprVariant(const std::string &sv) {
    return sv.empty() || sv == "scan.compressed_fixed" || sv == "scan.filtered" ||
           sv == "expr.e3_bytecode_vm" || sv == "expr.e4_microtile" ||
           sv == "expr.tiny_alu" || sv == "expr.e5_jit";
}

bool ResolveSeqScanFilterColType(const ExecNode &node, idx_t filter_key, LogicalType &type_out) {
    if (filter_key < node.column_ids.size()) {
        const ColumnIndex &cid = node.column_ids[filter_key];
        if (cid.IsRowIdColumn()) {
            type_out = LogicalType::BIGINT;
            return true;
        }
        if (!cid.IsVirtualColumn() && !cid.IsEmptyColumn()) {
            const idx_t phys_col = cid.GetPrimaryIndex();
            if (phys_col < node.scan_returned_types.size()) {
                type_out = node.scan_returned_types[phys_col];
                return true;
            }
        }
    }
    if (!node.projection_ids.empty()) {
        for (size_t i = 0u; i < node.projection_ids.size() && i < node.output_types.size(); ++i) {
            if (node.projection_ids[i] == filter_key) {
                type_out = node.output_types[i];
                return true;
            }
        }
    } else if (filter_key < node.output_types.size()) {
        type_out = node.output_types[filter_key];
        return true;
    }
    return false;
}

bool InspectTableFilterForTinyAluRec(const TableFilter &tf,
                                     bool have_col_type,
                                     const LogicalType &col_type,
                                     uint32_t &leaf_count,
                                     int depth) {
    if (depth > kMaxTableFilterDepth) {
        return false;
    }
    switch (tf.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: {
        const ConstantFilter &cf = tf.Cast<ConstantFilter>();
        if (!IsFixedWidthScalar64(cf.constant.type())) {
            return false;
        }
        if (have_col_type && !IsFixedWidthScalar64(col_type)) {
            return false;
        }
        ++leaf_count;
        return leaf_count <= kSeqScanTinyAluMaxLeafFilters;
    }
    case TableFilterType::IS_NULL:
    case TableFilterType::IS_NOT_NULL: {
        if (!have_col_type || !IsFixedWidthScalar64(col_type)) {
            return false;
        }
        ++leaf_count;
        return leaf_count <= kSeqScanTinyAluMaxLeafFilters;
    }
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &af = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < af.child_filters.size(); ++i) {
            if (af.child_filters[i] &&
                !InspectTableFilterForTinyAluRec(*af.child_filters[i], have_col_type, col_type,
                                                 leaf_count, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &of = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0u; i < of.child_filters.size(); ++i) {
            if (of.child_filters[i] &&
                !InspectTableFilterForTinyAluRec(*of.child_filters[i], have_col_type, col_type,
                                                 leaf_count, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::OPTIONAL_FILTER: {
        const OptionalFilter &opt = tf.Cast<OptionalFilter>();
        if (!opt.child_filter) {
            return true;
        }
        return InspectTableFilterForTinyAluRec(*opt.child_filter, have_col_type, col_type,
                                               leaf_count, depth + 1);
    }
    case TableFilterType::IN_FILTER:
    case TableFilterType::EXPRESSION_FILTER:
    default:
        return false;
    }
}

bool IsSeqScanTableFiltersTinyAluEligible(const ExecNode &node) {
    if (!node.table_filters || node.table_filters->filters.empty()) {
        return false;
    }
    uint32_t leaf_count = 0u;
    for (map<idx_t, unique_ptr<TableFilter>>::const_iterator it =
             node.table_filters->filters.begin();
         it != node.table_filters->filters.end(); ++it) {
        if (!it->second) {
            continue;
        }
        LogicalType col_type(LogicalTypeId::INVALID);
        const bool have_col_type = ResolveSeqScanFilterColType(node, it->first, col_type);
        if (!InspectTableFilterForTinyAluRec(*it->second, have_col_type, col_type, leaf_count, 0)) {
            return false;
        }
    }
    if (leaf_count == 0u || leaf_count > kSeqScanTinyAluMaxLeafFilters) {
        return false;
    }
    if (!node.expressions.empty()) {
        ExprCostShape expr_shape;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprRecursive(*node.expressions[i], expr_shape, 0);
            }
        }
        if (!expr_shape.IsTinyAluEligible() ||
            (leaf_count * 3u + expr_shape.est_instrs) > kTinyAluMaxInstrs) {
            return false;
        }
    }
    return true;
}

bool HasChainedComputeChild(const ExecNode &node) {
    if (node.children.empty() || !node.children[0]) {
        return false;
    }
    const ExecNodeKind ck = node.children[0]->kind;
    return ck == ExecNodeKind::FILTER || ck == ExecNodeKind::PROJECTION ||
           ck == ExecNodeKind::COMPARISON_JOIN;
}

bool AreAllWindowExprsPartitioned(const ExecNode &node) {
    if (node.kind != ExecNodeKind::WINDOW || node.expressions.empty()) {
        return false;
    }
    bool saw_window = false;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i] ||
            node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            continue;
        }
        saw_window = true;
        const BoundWindowExpression &bw = node.expressions[i]->Cast<BoundWindowExpression>();
        if (bw.partitions.empty()) {
            return false;
        }
    }
    return saw_window;
}

bool IsSingleShortVarcharSortKeyEligible(const ExecNode &node, uint64_t est_rows,
                                         const std::string &forced_variant) {
    if (node.orders.size() != 1u || !node.orders[0].expression ||
        !IsVarcharOrBlob(node.orders[0].expression->return_type)) {
        return false;
    }
    if (forced_variant == "str.short_key128") {
        return true;
    }
    const Expression &ord_expr = *node.orders[0].expression;
    const ExecNode *child = (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr;
    auto check_slot = [&](const EstimatedNodeStats &st, size_t idx) -> bool {
        if (idx >= st.col_stats.size()) {
            return false;
        }
        const ColumnStatSummary &cs = st.col_stats[idx];
        return cs.has_max_str_len &&
               IsShortStringKey128Eligible(cs.max_str_len, std::max<uint64_t>(1ULL, est_rows));
    };
    if (ord_expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const size_t idx = static_cast<size_t>(ord_expr.Cast<BoundReferenceExpression>().index);
        if (child != nullptr && idx < child->est_stats.col_stats.size()) {
            return check_slot(child->est_stats, idx);
        }
        return check_slot(node.est_stats, idx);
    }
    if (ord_expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const ColumnBinding &b = ord_expr.Cast<BoundColumnRefExpression>().binding;
        if (child != nullptr) {
            for (size_t i = 0u; i < child->output_bindings.size(); ++i) {
                if (child->output_bindings[i] == b) {
                    if (i < child->est_stats.col_stats.size()) {
                        return check_slot(child->est_stats, i);
                    }
                    break;
                }
            }
        }
        for (size_t i = 0u; i < node.output_bindings.size(); ++i) {
            if (node.output_bindings[i] == b) {
                return check_slot(node.est_stats, i);
            }
        }
    }
    return false;
}

void RunSelector4NodeRecursive(ExecNode &node,
                               const GpuHardwareCostProfile &hw,
                               ExecutionTier tier,
                               const std::string &forced_variant,
                               uint64_t effective_vram_budget,
                               int depth) {
    if (depth > kMaxTreeDepth) {
        return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            RunSelector4NodeRecursive(*node.children[c], hw, tier, forced_variant,
                                      effective_vram_budget, depth + 1);
        }
    }

    node.phys_plan.exec_node = &node;
    node.phys_plan.execution_tier = tier;
    // ALWAYS set fallback_expr_tier = E3BytecodeVM for Metal 4 & runtime fallback parity.
    node.phys_plan.fallback_expr_tier = ExprExecTier::E3BytecodeVM;

    const uint64_t est_rows = NodeEstRows(node);

    // ------------------------------------------------------------------------
    // Tier1Base: single centralized planning gate (ZERO Tier-2 specializations)
    // ------------------------------------------------------------------------
    if (tier == ExecutionTier::Tier1Base) {
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.set_disable_spec_expr_flag = true;
        bool t1_has_varchar = false;
        for (size_t i = 0u; !t1_has_varchar && i < node.output_types.size(); ++i) {
            t1_has_varchar = IsVarcharOrBlob(node.output_types[i]);
        }
        for (size_t i = 0u; !t1_has_varchar && i < node.expressions.size(); ++i) {
            if (node.expressions[i] && IsVarcharOrBlob(node.expressions[i]->return_type)) {
                t1_has_varchar = true;
            }
        }
        const DictPropagationMeta &dm = node.phys_plan.dict_meta;
        const bool t1_dict_prop = (forced_variant != "str.s2_flat") &&
            (dm.dict_output_mask != 0ULL || dm.dict_input_mask != 0ULL || dm.can_lift_agg_on_codes || dm.can_lift_filter_on_codes || dm.can_lift_join_on_codes);
        node.phys_plan.string_strategy =
            (t1_has_varchar &&
             est_rows > plan::MemoryBoundedPolicy::kProactiveChunkRowThreshold)
                ? StringStrategy::ChunkedVarchar
                : (t1_dict_prop ? StringStrategy::DictCodePropagated
                                : StringStrategy::FlatMaterialized);
        if (node.phys_plan.shape_encoding_policy.empty()) {
            node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        }
        node.phys_plan.distribution_policy = "tier1_general";

        switch (node.kind) {
        case ExecNodeKind::TOP_N: {
            bool has_varchar_key = false;
            for (size_t i = 0u; i < node.orders.size(); ++i) {
                if (node.orders[i].expression &&
                    IsVarcharOrBlob(node.orders[i].expression->return_type)) {
                    has_varchar_key = true;
                }
            }
            if (forced_variant == "sort.v2_multi_key_gpu") {
                node.phys_plan.sort_strategy = SortStrategy::FullRadixOrMergeSort;
                node.phys_plan.selected_variant = "sort.v2_multi_key_gpu";
            } else {
                node.phys_plan.sort_strategy = has_varchar_key ? SortStrategy::ChunkedVarcharTopN
                                                               : SortStrategy::TopNHeapOrPartial;
                node.phys_plan.selected_variant = "sort.v2_topn_gpu";
            }
            node.phys_plan.aqe_fallback.allow_tier1_downgrade = true;
            node.phys_plan.sort_dispatch = ResolveSortDispatch(node.phys_plan.sort_strategy);
            node.phys_plan.cost_selected = true;
            break;
        }
        case ExecNodeKind::ORDER_BY:
            node.phys_plan.sort_strategy = SortStrategy::FullRadixOrMergeSort;
            node.phys_plan.sort_dispatch = SortTopNDispatchKind::StandardSort;
            node.phys_plan.selected_variant = "sort.v2_multi_key_gpu";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::DISTINCT:
            node.phys_plan.agg_strategy =
                (t1_has_varchar && est_rows > plan::MemoryBoundedPolicy::kProactiveChunkRowThreshold)
                    ? AggStrategy::ChunkedVarcharGrouped
                    : AggStrategy::HashGroupedGlobal;
            node.phys_plan.distinct_dispatch =
                !node.orders.empty() ? DistinctDispatchKind::OrderedDistinctOn
                                     : DistinctDispatchKind::StandardDistinct;
            node.phys_plan.selected_variant =
                (forced_variant == "agg.a5_radix_partitioned") ? "agg.a5_radix_partitioned"
                                                               : "agg.a4_global_hash";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::FILTER:
        case ExecNodeKind::PROJECTION:
        case ExecNodeKind::EXPRESSION_GET:
            if (node.kind == ExecNodeKind::FILTER) {
                PopulateFilterLoweringDesc(node);
            }
            node.phys_plan.scan_dispatch = ResolveScanDispatch(node);
            node.phys_plan.selected_variant =
                (forced_variant == "expr.e4_microtile") ? "expr.e4_microtile"
                                                        : "expr.e3_bytecode_vm";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::WINDOW: {
            if (!node.window_lowering.has_scratch_facts ||
                node.window_lowering.expr_scratch_facts.size() != node.expressions.size()) {
                PopulateWindowScratchFacts(node);
            }
            const uint64_t vram_budget =
                EffectiveQueryVramBudgetBytes(hw, effective_vram_budget);
            const uint64_t est_scratch = EstimateBreakerVramBytes(node, node.est_stats);
            const bool force_general_t1 = (forced_variant == "window.general_t1");
            if (AreAllWindowExprsPartitioned(node) &&
                plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(vram_budget, est_rows,
                                                                        est_scratch)) {
                node.phys_plan.window_strategy = WindowStrategy::ScratchPartitioned;
                node.phys_plan.selected_variant = force_general_t1 ? "window.general_t1" : "window.native";
            } else if (!force_general_t1 && node.has_qualify_topk) {
                node.phys_plan.window_strategy = WindowStrategy::QualifyTopK;
                node.phys_plan.selected_variant = "window.native";
            } else if (node.window_lowering.has_bounded_frame) {
                node.phys_plan.window_strategy = WindowStrategy::BoundedRowsFrame;
                node.phys_plan.selected_variant = "window.general_t1";
            } else {
                node.phys_plan.window_strategy = WindowStrategy::GeneralPartitioned;
                node.phys_plan.selected_variant = force_general_t1 ? "window.general_t1" : "window.native";
            }
            node.phys_plan.window_dispatch = ResolveWindowDispatch(node);
            node.phys_plan.cost_selected = true;
            break;
        }
        case ExecNodeKind::SEQ_SCAN:
            PopulateScanLoweringDesc(node);
            node.phys_plan.aqe_fallback.allow_whole_resident_passthrough =
                node.scan_lowering.CanPassThroughResidentRefs();
            node.phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load =
                node.scan_lowering.CanWholeCompressedStoreColdLoad();
            node.phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan =
                node.scan_lowering.CanWholeFilteredCompressedScan();
            node.phys_plan.scan_strategy =
                (node.bind_data && GetTzdbHandleFromBindData(node.bind_data.get()) != nullptr)
                    ? ScanStrategy::TzdbNativeCpuOrGpu
                    : ScanStrategy::DuckDbChunkUpload;
            node.phys_plan.scan_dispatch = ResolveScanDispatch(node);
            if (node.table_filters && !node.table_filters->filters.empty() &&
                (forced_variant == "expr.e4_microtile" ||
                 forced_variant == "expr.e3_bytecode_vm") &&
                CanStampScanExprVariant(node.phys_plan.selected_variant)) {
                node.phys_plan.selected_variant = forced_variant;
            } else if (CanStampScanExprVariant(node.phys_plan.selected_variant)) {
                node.phys_plan.selected_variant = "scan.filtered";
            }
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::DIRECT_STORAGE_SCAN:
            node.phys_plan.aqe_fallback.allow_whole_resident_passthrough = false;
            node.phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load = false;
            node.phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan = false;
            node.phys_plan.scan_strategy = ScanStrategy::DirectStorageCpuDecode;
            node.phys_plan.scan_dispatch = ResolveScanDispatch(node);
            node.phys_plan.selected_variant = "scan.filtered";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::SET_OP:
            node.phys_plan.setop_dispatch = node.setop_all
                                                ? SetOpDispatchKind::UnionAllIndexedPreserve
                                                : SetOpDispatchKind::StandardSetOp;
            node.phys_plan.selected_variant = "setop.native";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::LIMIT:
            node.phys_plan.scan_dispatch = ResolveScanDispatch(node);
            node.phys_plan.selected_variant = "limit.slice";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::MATERIALIZED_CTE:
            node.phys_plan.is_pipeline_breaker = true;
            if (node.phys_plan.dag_cte_key == 0ULL) node.phys_plan.dag_cte_key = node.opt_dag_cte_key;
            node.phys_plan.selected_variant = "cte.materialize";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::CTE_REF:
            if (node.phys_plan.dag_cte_key == 0ULL) node.phys_plan.dag_cte_key = node.opt_dag_cte_key;
            node.phys_plan.selected_variant = "cte.ref_scan";
            node.phys_plan.cost_selected = true;
            break;
        case ExecNodeKind::DELIM_GET:
            node.phys_plan.selected_variant = "delim.get_scan";
            node.phys_plan.cost_selected = true;
            break;
        default:
            break;
        }
        FinalizeNodeGateAndOwner(node);
        return;
    }

    // ------------------------------------------------------------------------
    // Tier2Spec: Planner-Selected AOT first-class + preserved C ABI E1/E2
    //            AOT/Lift + E5 Whole-Stage JIT / E4 Microtile / E3 BytecodeVM
    // ------------------------------------------------------------------------
    node.phys_plan.set_disable_spec_expr_flag = false;

    if (node.kind == ExecNodeKind::SEQ_SCAN || node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        if (node.kind == ExecNodeKind::SEQ_SCAN) {
            PopulateScanLoweringDesc(node);
            node.phys_plan.aqe_fallback.allow_whole_resident_passthrough =
                node.scan_lowering.CanPassThroughResidentRefs();
            node.phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load =
                node.scan_lowering.CanWholeCompressedStoreColdLoad();
            node.phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan =
                node.scan_lowering.CanWholeFilteredCompressedScan();
        } else {
            node.phys_plan.aqe_fallback.allow_whole_resident_passthrough = false;
            node.phys_plan.aqe_fallback.allow_whole_compressed_store_cold_load = false;
            node.phys_plan.aqe_fallback.allow_whole_filtered_compressed_scan = false;
        }
        if (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            node.phys_plan.scan_strategy = ScanStrategy::DirectStorageGpuResident;
        } else if (node.bind_data && GetTzdbHandleFromBindData(node.bind_data.get()) != nullptr) {
            node.phys_plan.scan_strategy = ScanStrategy::TzdbNativeCpuOrGpu;
        } else {
            node.phys_plan.scan_strategy = ScanStrategy::DuckDbResidentCompressed;
        }
        if (CanStampScanExprVariant(node.phys_plan.selected_variant)) {
            node.phys_plan.selected_variant = "scan.compressed_fixed";
        }

        if (node.phys_plan.dict_meta.dict_output_mask != 0ULL) {
            node.phys_plan.string_strategy = StringStrategy::DictCodePropagated;
            node.phys_plan.shape_encoding_policy = "local_dict";
        } else {
            bool all_short_str = false;
            for (size_t i = 0u; i < node.est_stats.col_stats.size(); ++i) {
                const ColumnStatSummary &cs = node.est_stats.col_stats[i];
                if (cs.has_max_str_len &&
                    IsShortStringKey128Eligible(cs.max_str_len, std::max<uint64_t>(1ULL, est_rows))) {
                    all_short_str = true;
                    break;
                }
            }
            node.phys_plan.string_strategy =
                all_short_str ? StringStrategy::ShortStrKey128 : StringStrategy::FlatMaterialized;
            node.phys_plan.shape_encoding_policy =
                all_short_str ? "short_str_key128" : "fixed_comp";
        }
        node.phys_plan.distribution_policy = "tier1_general";
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.scan_dispatch = ResolveScanDispatch(node);

        if (node.kind == ExecNodeKind::SEQ_SCAN && node.table_filters &&
            !node.table_filters->filters.empty()) {
            const bool can_stamp_variant =
                CanStampScanExprVariant(node.phys_plan.selected_variant);
            if (forced_variant == "expr.e3_bytecode_vm") {
                node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
                node.phys_plan.aot_template = AotTemplateId::None;
                if (can_stamp_variant) {
                    node.phys_plan.selected_variant = "expr.e3_bytecode_vm";
                }
            } else if (forced_variant == "expr.e4_microtile") {
                node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
                node.phys_plan.aot_template = AotTemplateId::None;
                if (can_stamp_variant) {
                    node.phys_plan.selected_variant = "expr.e4_microtile";
                }
            } else if (forced_variant == "expr.e5_jit") {
                node.phys_plan.expr_tier = ExprExecTier::E5WholeStageJit;
                node.phys_plan.aot_template = AotTemplateId::None;
                if (can_stamp_variant) {
                    node.phys_plan.selected_variant = "expr.e5_jit";
                }
            } else if (forced_variant == "expr.tiny_alu") {
                ExprCostShape scan_expr_shape;
                for (size_t i = 0u; i < node.expressions.size(); ++i) {
                    if (node.expressions[i]) {
                        InspectExprRecursive(*node.expressions[i], scan_expr_shape, 0);
                    }
                }
                if (scan_expr_shape.has_scaled_decimal_to_f64) {
                    node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
                    node.phys_plan.aot_template = AotTemplateId::None;
                    if (can_stamp_variant) {
                        node.phys_plan.selected_variant = "expr.e3_bytecode_vm";
                    }
                } else {
                    node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
                    node.phys_plan.aot_template = AotTemplateId::TinyAlu;
                    if (can_stamp_variant) {
                        node.phys_plan.selected_variant = "expr.tiny_alu";
                    }
                    node.phys_plan.shape_encoding_policy = "tiny_alu";
                }
            } else if (forced_variant.compare(0u, 5u, "scan.") != 0 &&
                       IsSeqScanTableFiltersTinyAluEligible(node)) {
                node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
                node.phys_plan.aot_template = AotTemplateId::TinyAlu;
                if (can_stamp_variant) {
                    node.phys_plan.selected_variant = "expr.tiny_alu";
                }
                node.phys_plan.shape_encoding_policy = "tiny_alu";
            }
        }

        FinalizeNodeGateAndOwner(node);
        return;
    }

    if (node.kind == ExecNodeKind::TOP_N) {
        ExprCostShape key_shape;
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            if (node.orders[i].expression) {
                InspectExprRecursive(*node.orders[i].expression, key_shape, 0);
            }
        }
        const bool limit_eligible =
            node.has_limit && node.limit_val > 0 && node.limit_val <= kTinyAluTopNMaxLimit;
        const bool tiny_topn_ok =
            limit_eligible && !node.orders.empty() && key_shape.IsTinyAluEligible();
        const bool short_key_ok =
            IsSingleShortVarcharSortKeyEligible(node, est_rows, forced_variant);

        node.phys_plan.string_strategy =
            short_key_ok ? StringStrategy::ShortStrKey128
                         : (key_shape.has_varchar ? StringStrategy::ChunkedVarchar
                                                  : StringStrategy::FlatMaterialized);
        node.phys_plan.aqe_fallback.allow_tier1_downgrade = true;
        node.phys_plan.cost_selected = true;
        node.phys_plan.distribution_policy = "tier1_general";

        if (forced_variant == "sort.v2_multi_key_gpu") {
            node.phys_plan.sort_strategy = SortStrategy::FullRadixOrMergeSort;
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "sort.v2_multi_key_gpu";
            node.phys_plan.shape_encoding_policy =
                short_key_ok ? "short_str_key128" : "scan_filter_proj";
        } else if (forced_variant == "sort.v2_topn_gpu") {
            node.phys_plan.sort_strategy = key_shape.has_varchar ? SortStrategy::ChunkedVarcharTopN
                                                                 : SortStrategy::TopNHeapOrPartial;
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "sort.v2_topn_gpu";
            node.phys_plan.shape_encoding_policy =
                short_key_ok ? "short_str_key128" : "scan_filter_proj";
        } else if (forced_variant == "sort.radix_topn") {
            node.phys_plan.sort_strategy = SortStrategy::TopNHeapOrPartial;
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "sort.radix_topn";
            node.phys_plan.shape_encoding_policy =
                short_key_ok ? "short_str_key128" : "scan_filter_proj";
        } else if (forced_variant == "sort.tiny_alu_topn" ||
                   (forced_variant.empty() && tiny_topn_ok)) {
            node.phys_plan.sort_strategy = SortStrategy::TinyAluFusedTopN;
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::SortTinyAluTopN;
            node.phys_plan.selected_variant = "sort.tiny_alu_topn";
            node.phys_plan.shape_encoding_policy = "tiny_alu";
        } else if (key_shape.has_varchar) {
            node.phys_plan.sort_strategy = SortStrategy::ChunkedVarcharTopN;
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "sort.v2_topn_gpu";
            node.phys_plan.shape_encoding_policy =
                short_key_ok ? "short_str_key128" : "fsst";
        } else {
            node.phys_plan.sort_strategy = SortStrategy::TopNHeapOrPartial;
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "sort.radix_topn";
            node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        }
        node.phys_plan.sort_dispatch = ResolveSortDispatch(node.phys_plan.sort_strategy);
        FinalizeNodeGateAndOwner(node);
        return;
    }

    if (node.kind == ExecNodeKind::ORDER_BY) {
        const bool short_ord =
            IsSingleShortVarcharSortKeyEligible(node, est_rows, forced_variant);
        node.phys_plan.sort_strategy = SortStrategy::FullRadixOrMergeSort;
        node.phys_plan.sort_dispatch = SortTopNDispatchKind::StandardSort;
        node.phys_plan.string_strategy =
            short_ord ? StringStrategy::ShortStrKey128 : StringStrategy::FlatMaterialized;
        node.phys_plan.shape_encoding_policy =
            short_ord ? "short_str_key128" : "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.selected_variant = "sort.v2_multi_key_gpu";
        node.phys_plan.cost_selected = true;
        FinalizeNodeGateAndOwner(node);
        return;
    }

    if (node.kind == ExecNodeKind::WINDOW) {
        if (!node.window_lowering.has_scratch_facts ||
            node.window_lowering.expr_scratch_facts.size() != node.expressions.size()) {
            PopulateWindowScratchFacts(node);
        }
        const uint64_t vram_budget =
            EffectiveQueryVramBudgetBytes(hw, effective_vram_budget);
        const uint64_t est_scratch = EstimateBreakerVramBytes(node, node.est_stats);
        const bool force_general_t1 = (forced_variant == "window.general_t1");
        if (AreAllWindowExprsPartitioned(node) &&
            plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(vram_budget, est_rows,
                                                                    est_scratch)) {
            node.phys_plan.window_strategy = WindowStrategy::ScratchPartitioned;
            node.phys_plan.selected_variant = force_general_t1 ? "window.general_t1" : "window.native";
        } else if (!force_general_t1 && node.has_qualify_topk) {
            node.phys_plan.window_strategy = WindowStrategy::QualifyTopK;
            node.phys_plan.selected_variant = "window.native";
        } else if (node.window_lowering.has_bounded_frame) {
            node.phys_plan.window_strategy = WindowStrategy::BoundedRowsFrame;
            node.phys_plan.selected_variant = "window.general_t1";
        } else {
            node.phys_plan.window_strategy = WindowStrategy::GeneralPartitioned;
            node.phys_plan.selected_variant = force_general_t1 ? "window.general_t1" : "window.native";
        }
        node.phys_plan.window_dispatch = ResolveWindowDispatch(node);
        node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        node.phys_plan.distribution_policy = "tier1_general";
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.cost_selected = true;
        FinalizeNodeGateAndOwner(node);
        return;
    }

    if (node.kind == ExecNodeKind::AGGREGATE) {
        ExprCostShape shape;
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            if (node.groups[g]) {
                InspectExprRecursive(*node.groups[g], shape, 0);
            }
        }
        bool has_sum_agg = false;
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            if (!node.expressions[a]) {
                continue;
            }
            if (node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &ba =
                    node.expressions[a]->Cast<BoundAggregateExpression>();
                const std::string cname = CanonicalFuncName(ba);
                if (cname == "sum" || cname == "sum_no_overflow") {
                    has_sum_agg = true;
                }
            }
            InspectExprRecursive(*node.expressions[a], shape, 0);
        }

        if (forced_variant == "expr.e3_bytecode_vm" || forced_variant == "expr.e4_microtile") {
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (forced_variant == "expr.e5_jit") {
            node.phys_plan.expr_tier = ExprExecTier::E5WholeStageJit;
            node.phys_plan.aot_template = AotTemplateId::None;
            FinalizeNodeGateAndOwner(node);
            return;
        }

        const bool dict_lift =
            node.phys_plan.agg_strategy == AggStrategy::DictLiftedGrouped ||
            node.phys_plan.dict_meta.can_lift_agg_on_codes;
        const bool exact_storage_dict = HasExactStorageDictMetadata(node);
        if (forced_variant == "str.s2_flat") {
            node.phys_plan.string_strategy = StringStrategy::FlatMaterialized;
        } else if (dict_lift || node.phys_plan.dict_meta.dict_output_mask != 0ULL) {
            node.phys_plan.string_strategy = StringStrategy::DictCodePropagated;
        } else if (node.phys_plan.agg_strategy == AggStrategy::ChunkedVarcharGrouped) {
            node.phys_plan.string_strategy = StringStrategy::ChunkedVarchar;
        } else if (shape.has_varchar) {
            node.phys_plan.string_strategy = StringStrategy::CompressedNative;
        } else {
            node.phys_plan.string_strategy = StringStrategy::FlatMaterialized;
        }

        if (shape.has_cond_affine && has_sum_agg && !shape.has_nested_or_complex) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::CondAffineSum;
        } else if (shape.has_decimal_mul_affine && !shape.has_nested_or_complex) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::DecimalDiscountRevenue;
        } else if (shape.has_linear_affine && has_sum_agg && HasCompressedScanChild(node) &&
                   shape.all_fixed_width && !shape.has_nested_or_complex) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::LinearSumLift;
        } else if (dict_lift && exact_storage_dict) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::DictDomainLift;
        } else if (!node.has_grouping_sets && !node.has_extended_aggs &&
                   shape.IsTinyAluEligible() &&
                   (node.phys_plan.agg_strategy == AggStrategy::UngroupedFast ||
                    node.phys_plan.agg_strategy == AggStrategy::HashGroupedGlobal ||
                    node.phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned ||
                    node.phys_plan.agg_strategy == AggStrategy::SubtreeMultiAgg ||
                    node.phys_plan.agg_strategy == AggStrategy::TwoStageCompressed)) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::AggTinyAlu;
        } else if (est_rows >= kE5JitLargeMinRows && shape.all_fixed_width &&
                   !shape.has_nested_or_complex && shape.compute_ops >= 2u) {
            node.phys_plan.expr_tier = ExprExecTier::E5WholeStageJit;
            node.phys_plan.aot_template = AotTemplateId::None;
        } else {
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
        }
        // Refine shape_encoding_policy with AOT template when Selector 3 left generic default.
        if (node.phys_plan.shape_encoding_policy.empty() ||
            node.phys_plan.shape_encoding_policy == "scan_filter_proj") {
            if (node.phys_plan.aot_template == AotTemplateId::DictDomainLift) {
                node.phys_plan.shape_encoding_policy = "local_dict";
            } else if (node.phys_plan.expr_tier == ExprExecTier::AotCompiled &&
                       node.phys_plan.aot_template != AotTemplateId::None) {
                node.phys_plan.shape_encoding_policy = "tiny_alu";
            } else if (node.phys_plan.shape_encoding_policy.empty()) {
                node.phys_plan.shape_encoding_policy = "scan_filter_proj";
            }
        }
        if (node.phys_plan.distribution_policy.empty()) {
            node.phys_plan.distribution_policy = "tier1_general";
        }
        FinalizeNodeGateAndOwner(node);
        return;
    }

    if (node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::PROJECTION ||
        node.kind == ExecNodeKind::EXPRESSION_GET) {
        if (node.kind == ExecNodeKind::FILTER) {
            PopulateFilterLoweringDesc(node);
        }
        ExprCostShape shape;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprRecursive(*node.expressions[i], shape, 0);
            }
        }

        node.phys_plan.distribution_policy = "tier1_general";
        if (forced_variant == "str.s2_flat") {
            node.phys_plan.string_strategy = StringStrategy::FlatMaterialized;
            node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        } else if (node.phys_plan.dict_meta.can_lift_filter_on_codes ||
                   node.phys_plan.dict_meta.dict_output_mask != 0ULL) {
            node.phys_plan.string_strategy = StringStrategy::DictCodePropagated;
            node.phys_plan.shape_encoding_policy = "local_dict";
        } else if (shape.has_varchar) {
            node.phys_plan.string_strategy = StringStrategy::CompressedNative;
            node.phys_plan.shape_encoding_policy = "fsst";
        } else {
            node.phys_plan.string_strategy = StringStrategy::FlatMaterialized;
            node.phys_plan.shape_encoding_policy = "scan_filter_proj";
        }

        if (forced_variant == "expr.tiny_alu") {
            // Preserve 1-ULP DECIMAL(scale > 0) -> F64 accuracy: never route scaled
            // DECIMAL->F64 casts through TinyAlu's reciprocal-multiply path.
            if (shape.has_scaled_decimal_to_f64) {
                node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
                node.phys_plan.aot_template = AotTemplateId::None;
                node.phys_plan.selected_variant = "expr.e3_bytecode_vm";
            } else {
                node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
                node.phys_plan.aot_template = AotTemplateId::TinyAlu;
                node.phys_plan.selected_variant = "expr.tiny_alu";
                node.phys_plan.shape_encoding_policy = "tiny_alu";
            }
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (forced_variant == "expr.e5_jit") {
            node.phys_plan.expr_tier = ExprExecTier::E5WholeStageJit;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "expr.e5_jit";
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (forced_variant == "expr.e4_microtile") {
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "expr.e4_microtile";
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (forced_variant == "expr.e3_bytecode_vm") {
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "expr.e3_bytecode_vm";
            FinalizeNodeGateAndOwner(node);
            return;
        }

        // 1. Preserved C ABI E1/E2 AOT & Lift templates (with E3BytecodeVM fallback).
        if (shape.has_cond_affine && !shape.has_nested_or_complex) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::CondAffineSum;
            node.phys_plan.selected_variant = "expr.e2_tilelang_aot";
            node.phys_plan.shape_encoding_policy = "tiny_alu";
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (shape.has_decimal_mul_affine && !shape.has_nested_or_complex) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::DecimalDiscountRevenue;
            node.phys_plan.selected_variant = "expr.e2_tilelang_aot";
            node.phys_plan.shape_encoding_policy = "tiny_alu";
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (shape.has_extract_year && !shape.has_nested_or_complex) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::ExtractYear;
            node.phys_plan.selected_variant = "expr.e2_tilelang_aot";
            node.phys_plan.shape_encoding_policy = "tiny_alu";
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (shape.has_date_trunc_min && !shape.has_nested_or_complex) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::DateTruncMin;
            node.phys_plan.selected_variant = "expr.e2_tilelang_aot";
            node.phys_plan.shape_encoding_policy = "tiny_alu";
            FinalizeNodeGateAndOwner(node);
            return;
        }
        if (shape.has_varchar && node.phys_plan.dict_meta.can_lift_filter_on_codes &&
            HasExactStorageDictMetadata(node)) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::DictDomainLift;
            node.phys_plan.selected_variant = "expr.e1_lift";
            node.phys_plan.shape_encoding_policy = "local_dict";
            FinalizeNodeGateAndOwner(node, true);
            return;
        }
        const uint64_t eval_rows =
            (node.kind == ExecNodeKind::FILTER && !node.children.empty() && node.children[0])
                ? NodeEstRows(*node.children[0])
                : est_rows;

        if (HasCompressedScanChild(node) && HasVerifiedRleInput(node) &&
            shape.distinct_col_refs == 1u && shape.compute_ops == 1u &&
            shape.all_fixed_width && !shape.has_nested_or_complex &&
            node.kind == ExecNodeKind::FILTER && eval_rows >= kE4MicrotileMinRows) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::RleEvalLift;
            node.phys_plan.selected_variant = "expr.e1_lift";
            node.phys_plan.shape_encoding_policy = "fixed_comp";
            FinalizeNodeGateAndOwner(node, true);
            return;
        }

        // 2. E5 Whole-Stage JIT for fused multi-op fixed pipelines:
        //    large batches (>= 250K rows) amortize dispatch at >= 4 ops (or >= 2 chained ops);
        //    medium batches (4K..250K rows) prefer AOT TinyAlu unless deep compute (>= 6 ops).
        const bool e5_large_eligible =
            eval_rows >= kE5JitLargeMinRows &&
            (shape.compute_ops >= 4u || (HasChainedComputeChild(node) && shape.compute_ops >= 2u));
        const bool e5_medium_deep_eligible =
            eval_rows >= kE5ExprJitMinRows && shape.compute_ops >= kE5ExprMediumMinComputeOps;
        if (shape.all_fixed_width && !shape.has_nested_or_complex &&
            (e5_large_eligible || e5_medium_deep_eligible)) {
            node.phys_plan.expr_tier = ExprExecTier::E5WholeStageJit;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "expr.e5_jit";
            node.phys_plan.shape_encoding_policy = "scan_filter_proj";
            FinalizeNodeGateAndOwner(node);
            return;
        }

        // 3. Active SQL AOT: TinyAlu (<= 48 instrs, <= 8 live regs, fixed-width, no I128/VARCHAR).
        if (shape.IsTinyAluEligible()) {
            node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
            node.phys_plan.aot_template = AotTemplateId::TinyAlu;
            node.phys_plan.selected_variant = "expr.tiny_alu";
            node.phys_plan.shape_encoding_policy = "tiny_alu";
            FinalizeNodeGateAndOwner(node);
            return;
        }

        // 4. E4 Microtile (>= 64K rows multi-op or I128) vs E3 BytecodeVM.
        if (eval_rows >= kE4MicrotileMinRows && !shape.has_nested_or_complex &&
            (shape.has_i128 || shape.compute_ops >= 2u)) {
            node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.selected_variant = "expr.e4_microtile";
            FinalizeNodeGateAndOwner(node);
            return;
        }

        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.selected_variant = "expr.e3_bytecode_vm";
        FinalizeNodeGateAndOwner(node);
        return;
    }

    if (node.kind == ExecNodeKind::DISTINCT) {
        bool dist_has_varchar = false;
        for (size_t i = 0u; !dist_has_varchar && i < node.output_types.size(); ++i) {
            dist_has_varchar = IsVarcharOrBlob(node.output_types[i]);
        }
        for (size_t i = 0u; !dist_has_varchar && i < node.expressions.size(); ++i) {
            if (node.expressions[i] && IsVarcharOrBlob(node.expressions[i]->return_type)) {
                dist_has_varchar = true;
            }
        }
        node.phys_plan.agg_strategy =
            (dist_has_varchar && est_rows > plan::MemoryBoundedPolicy::kProactiveChunkRowThreshold)
                ? AggStrategy::ChunkedVarcharGrouped
                : AggStrategy::HashGroupedGlobal;
        node.phys_plan.distinct_dispatch =
            !node.orders.empty() ? DistinctDispatchKind::OrderedDistinctOn
                                 : DistinctDispatchKind::StandardDistinct;
        node.phys_plan.string_strategy =
            dist_has_varchar ? StringStrategy::CompressedNative : StringStrategy::FlatMaterialized;
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        if (forced_variant == "agg.a5_radix_partitioned" ||
            forced_variant == "agg.l2_radix_bitmask_distinct") {
            node.phys_plan.selected_variant = forced_variant;
        } else {
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        }
        node.phys_plan.cost_selected = true;
    } else if (node.kind == ExecNodeKind::SET_OP) {
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.setop_dispatch = node.setop_all
                                            ? SetOpDispatchKind::UnionAllIndexedPreserve
                                            : SetOpDispatchKind::ZeroUnpackVNativeSetOp;
        node.phys_plan.selected_variant = "setop.native";
        node.phys_plan.cost_selected = true;
    } else if (node.kind == ExecNodeKind::LIMIT) {
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.scan_dispatch = ResolveScanDispatch(node);
        if (forced_variant == "agg.a8_unordered_limit") {
            node.phys_plan.selected_variant = "agg.a8_unordered_limit";
        } else if (forced_variant == "limit.slice") {
            node.phys_plan.selected_variant = "limit.slice";
        } else {
            node.phys_plan.selected_variant = "limit.unordered_fast";
        }
        node.phys_plan.cost_selected = true;
    } else if (node.kind == ExecNodeKind::MATERIALIZED_CTE) {
        node.phys_plan.is_pipeline_breaker = true;
        if (node.phys_plan.dag_cte_key == 0ULL) node.phys_plan.dag_cte_key = node.opt_dag_cte_key;
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.selected_variant = "cte.materialize";
        node.phys_plan.cost_selected = true;
    } else if (node.kind == ExecNodeKind::CTE_REF) {
        if (node.phys_plan.dag_cte_key == 0ULL) node.phys_plan.dag_cte_key = node.opt_dag_cte_key;
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.selected_variant = "cte.ref_scan";
        node.phys_plan.cost_selected = true;
    } else if (node.kind == ExecNodeKind::DELIM_GET) {
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.selected_variant = "delim.get_scan";
        node.phys_plan.cost_selected = true;
    }
    FinalizeNodeGateAndOwner(node);
}

struct VramScanAccum {
    uint64_t total_working_set_bytes;
    uint64_t max_est_rows;
    uint32_t max_row_bytes;
    bool has_varchar;
    bool has_grouping_sets;
    bool any_breaker_skipped;

    VramScanAccum()
        : total_working_set_bytes(0ULL),
          max_est_rows(0ULL),
          max_row_bytes(16u),
          has_varchar(false),
          has_grouping_sets(false),
          any_breaker_skipped(false) {}
};

bool IsBareColumnExprForSelector(const Expression *expr) {
    if (!expr) return false;
    const ExpressionClass cls = expr->GetExpressionClass();
    return cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF;
}

bool HasUnverifiedExprKeyBreaker(const ExecNode &node) {
    if (node.est_stats.from_runtime_aqe) {
        return false;
    }
    const vector<unique_ptr<Expression>> &keys =
        (node.kind == ExecNodeKind::AGGREGATE) ? node.groups : node.expressions;
    bool any_expr_key = false;
    for (size_t i = 0u; i < keys.size(); ++i) {
        if (keys[i] && !IsBareColumnExprForSelector(keys[i].get())) {
            any_expr_key = true;
            break;
        }
    }
    if (!any_expr_key) {
        return false;
    }
    const size_t n_keys = std::min(keys.size(), node.est_stats.col_stats.size());
    for (size_t i = 0u; i < n_keys; ++i) {
        if (node.est_stats.col_stats[i].has_stats &&
            node.est_stats.col_stats[i].has_distinct_count) {
            return false;
        }
    }
    return true;
}

uint64_t EffectiveBreakerGroupCount(const ExecNode &node) {
    uint64_t groups =
        (node.est_stats.populated && node.est_stats.est_ndv > 0ULL) ? node.est_stats.est_ndv
                                                                    : NodeEstRows(node);
    if ((node.kind == ExecNodeKind::AGGREGATE || node.kind == ExecNodeKind::DISTINCT) &&
        node.has_estimated_cardinality && node.estimated_cardinality > groups &&
        !node.est_stats.from_runtime_aqe) {
        bool has_real_group_stats = false;
        const size_t n_keys = (node.kind == ExecNodeKind::AGGREGATE)
                                  ? std::min(node.groups.size(), node.est_stats.col_stats.size())
                                  : node.est_stats.col_stats.size();
        for (size_t i = 0u; i < n_keys; ++i) {
            if (node.est_stats.col_stats[i].has_stats &&
                node.est_stats.col_stats[i].has_distinct_count) {
                has_real_group_stats = true;
                break;
            }
        }
        if (!has_real_group_stats) {
            groups = node.estimated_cardinality;
        }
    }
    return groups;
}

bool IsJoinNodeKind(ExecNodeKind k) {
    return k == ExecNodeKind::COMPARISON_JOIN || k == ExecNodeKind::ANY_JOIN ||
           k == ExecNodeKind::CROSS_PRODUCT || k == ExecNodeKind::DELIM_JOIN ||
           k == ExecNodeKind::ASOF_JOIN;
}

bool IsRowIdPointLookupJoin(const ExecNode &node) {
    return node.kind == ExecNodeKind::COMPARISON_JOIN &&
           node.phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
           node.children.size() == 2u && node.children[0] && node.children[1] &&
           node.phys_plan.row_id_lookup.probe_side <= 1u;
}

bool IsRowIdPointFetchActive(const ExecNode &node) {
    if (!IsRowIdPointLookupJoin(node)) {
        return false;
    }
    const size_t build_idx = 1u - static_cast<size_t>(node.phys_plan.row_id_lookup.probe_side);
    return NodeEstRows(*node.children[build_idx]) <= kRowIdPointLookupMaxBuildRows;
}

uint64_t SaturatingAddU64(uint64_t a, uint64_t b) {
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    return (a > max_u64 - b) ? max_u64 : (a + b);
}

uint64_t EstimateEffectiveJoinBreakerVramBytes(const ExecNode &node) {
    if (node.children.size() < 2u || !node.children[0] || !node.children[1]) {
        return EstimateBreakerVramBytes(node, node.est_stats);
    }
    const bool build_is_left =
        IsRowIdPointFetchActive(node)
            ? (node.phys_plan.row_id_lookup.probe_side == 1u)
            : (node.phys_plan.swap_join_sides ||
               node.join_type == JoinType::RIGHT ||
               node.join_type == JoinType::RIGHT_SEMI ||
               node.join_type == JoinType::RIGHT_ANTI);
    const size_t build_idx = build_is_left ? 0u : 1u;
    const ExecNode &build_child = *node.children[build_idx];
    const uint64_t build_rows = NodeEstRows(build_child);
    const uint32_t payload_bytes = NodeEstRowBytes(build_child);
    uint32_t key_bytes = 0u;
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const Expression *kexpr =
            build_is_left ? node.join_conditions[i].left.get() : node.join_conditions[i].right.get();
        key_bytes += cost_detail::EstimateExprReturnBytes(kexpr, 16u);
    }
    if (key_bytes < 8u) {
        key_bytes = 8u;
    }
    const uint64_t entry_bytes =
        static_cast<uint64_t>(key_bytes) + static_cast<uint64_t>(payload_bytes) + 16ULL;
    const uint64_t raw_bytes = cost_detail::SaturatingMulU64(build_rows, entry_bytes);
    return cost_detail::ScaleBytesU64(raw_bytes, 2.2);
}

bool CanBreakerPartitionStream(const ExecNode &node, uint64_t vram_budget) {
    const uint32_t row_bytes = NodeEstRowBytes(node);

    switch (node.kind) {
    case ExecNodeKind::AGGREGATE: {
        if (node.groups.empty() && !node.has_grouping_sets) {
            return true;
        }
        // Grouping sets execute sequentially per set, so each set can partition-stream cleanly.
        if (!node.phys_plan.aqe_fallback.allow_hash_partition_fallback ||
            !node.phys_plan.aqe_fallback.allow_morsel_chunking) {
            return false;
        }
        // Expression-key GROUP BY without verified runtime/column NDV stats should not fail
        // closed on pessimistic full-table NDV estimates when hash-partitioning/AQE can run it.
        if (HasUnverifiedExprKeyBreaker(node)) {
            return true;
        }
        // Even with K-way radix partitioning, if the final distinct-group output table itself
        // exceeds the effective VRAM budget, the aggregate breaker cannot fit in VRAM.
        const uint64_t est_groups = EffectiveBreakerGroupCount(node);
        const uint64_t output_table_bytes =
            cost_detail::SaturatingMulU64(est_groups, static_cast<uint64_t>(row_bytes));
        return output_table_bytes <= vram_budget;
    }

    case ExecNodeKind::DISTINCT: {
        if (!node.phys_plan.aqe_fallback.allow_hash_partition_fallback ||
            !node.phys_plan.aqe_fallback.allow_morsel_chunking) {
            return false;
        }
        if (HasUnverifiedExprKeyBreaker(node)) {
            return true;
        }
        const uint64_t est_groups = EffectiveBreakerGroupCount(node);
        const uint64_t output_table_bytes =
            cost_detail::SaturatingMulU64(est_groups, static_cast<uint64_t>(row_bytes));
        return output_table_bytes <= vram_budget;
    }

    case ExecNodeKind::COMPARISON_JOIN: {
        if (node.phys_plan.join_strategy == JoinStrategy::NestedLoopOrRangeJoin ||
            !node.phys_plan.aqe_fallback.allow_hash_partition_fallback) {
            return false;
        }
        const uint64_t ht_bytes = EstimateEffectiveJoinBreakerVramBytes(node);
        return ht_bytes <= cost_detail::SaturatingMulU64(vram_budget, 4ULL);
    }

    case ExecNodeKind::TOP_N:
        return true;

    case ExecNodeKind::WINDOW:
        return AreAllWindowExprsPartitioned(node);

    case ExecNodeKind::SET_OP:
        return true;

    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::MATERIALIZED_CTE:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::ASOF_JOIN:
    case ExecNodeKind::DELIM_JOIN:
    default:
        return false;
    }
}

void InspectVramAndBreakersRecursive(ExecNode &node,
                                     uint64_t vram_budget,
                                     VramScanAccum &acc,
                                     int depth) {
    if (depth > kMaxTreeDepth) {
        return;
    }
    const bool is_rowid_lookup = IsRowIdPointLookupJoin(node);
    bool rowid_point_fetch_only = false;
    uint64_t point_fetch_vram = 0ULL;
    if (is_rowid_lookup) {
        const size_t probe_idx = static_cast<size_t>(node.phys_plan.row_id_lookup.probe_side);
        const size_t build_idx = 1u - probe_idx;
        InspectVramAndBreakersRecursive(*node.children[build_idx], vram_budget, acc, depth + 1);
        const uint64_t build_rows = NodeEstRows(*node.children[build_idx]);
        if (build_rows <= kRowIdPointLookupMaxBuildRows) {
            rowid_point_fetch_only = true;
            ExecNode &probe_child = *node.children[probe_idx];
            uint32_t probe_row_bytes = NodeEstRowBytes(probe_child);
            if (node.phys_plan.row_id_lookup.projected && !probe_child.children.empty() &&
                probe_child.children[0]) {
                probe_row_bytes =
                    std::max(probe_row_bytes, NodeEstRowBytes(*probe_child.children[0]));
            }
            point_fetch_vram = cost_detail::SaturatingMulU64(
                build_rows, static_cast<uint64_t>(probe_row_bytes));
            probe_child.phys_plan.estimated_vram_bytes = point_fetch_vram;
            probe_child.opt_estimated_vram_bytes = point_fetch_vram;
            probe_child.phys_plan.skip_gpu_over_vram = false;
            if (node.phys_plan.row_id_lookup.projected && !probe_child.children.empty() &&
                probe_child.children[0]) {
                probe_child.children[0]->phys_plan.estimated_vram_bytes = point_fetch_vram;
                probe_child.children[0]->opt_estimated_vram_bytes = point_fetch_vram;
                probe_child.children[0]->phys_plan.skip_gpu_over_vram = false;
            }
        } else {
            InspectVramAndBreakersRecursive(*node.children[probe_idx], vram_budget, acc, depth + 1);
        }
    } else {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (node.children[c]) {
                InspectVramAndBreakersRecursive(*node.children[c], vram_budget, acc, depth + 1);
            }
        }
    }

    const uint64_t est_rows = NodeEstRows(node);
    const uint32_t row_bytes = NodeEstRowBytes(node);
    acc.max_est_rows = std::max(acc.max_est_rows, est_rows);
    if (!rowid_point_fetch_only) {
        acc.max_row_bytes = std::max(acc.max_row_bytes, row_bytes);
    }

    if (node.kind == ExecNodeKind::AGGREGATE && node.has_grouping_sets) {
        acc.has_grouping_sets = true;
    }
    for (size_t i = 0u; i < node.output_types.size(); ++i) {
        if (IsVarcharOrBlob(node.output_types[i])) {
            acc.has_varchar = true;
            break;
        }
    }

    uint64_t node_vram = 0ULL;
    if (IsJoinNodeKind(node.kind)) {
        // Use post-Selector-1/2 build-side VRAM (accounting for RowIdPointLookup,
        // swap_join_sides, and RIGHT / RIGHT_SEMI / RIGHT_ANTI build-on-left) rather than
        // stale pre-swap est_vram_bytes.
        node_vram = EstimateEffectiveJoinBreakerVramBytes(node);
    } else {
        EstimatedNodeStats eff_vram_stats = node.est_stats;
        if (node.kind == ExecNodeKind::AGGREGATE || node.kind == ExecNodeKind::DISTINCT) {
            const uint64_t eff_groups = EffectiveBreakerGroupCount(node);
            if (eff_groups > eff_vram_stats.est_ndv) {
                eff_vram_stats.est_ndv = eff_groups;
            }
        }
        node_vram = std::max(EstimateBreakerVramBytes(node, eff_vram_stats),
                             node.est_stats.est_vram_bytes);
    }
    node.phys_plan.estimated_vram_bytes = node_vram;
    node.opt_estimated_vram_bytes = node_vram;
    node.phys_plan.skip_gpu_over_vram = false;

    if (IsExecNodePipelineBreaker(node.kind)) {
        const uint64_t added_vram =
            rowid_point_fetch_only ? SaturatingAddU64(node_vram, point_fetch_vram) : node_vram;
        acc.total_working_set_bytes = SaturatingAddU64(acc.total_working_set_bytes, added_vram);

        if (node_vram > vram_budget && !CanBreakerPartitionStream(node, vram_budget)) {
            node.phys_plan.skip_gpu_over_vram = true;
            acc.any_breaker_skipped = true;
        }
    } else {
        acc.total_working_set_bytes = std::max(acc.total_working_set_bytes, node_vram);
    }
}

void StampMorselDecisionRecursive(ExecNode &node,
                                  uint64_t initial_morsel_rows,
                                  bool use_morsel_streaming,
                                  bool any_breaker_skipped,
                                  int depth) {
    if (depth > kMaxTreeDepth) {
        return;
    }
    node.phys_plan.initial_morsel_rows =
        use_morsel_streaming ? initial_morsel_rows : NodeEstRows(node);
    node.phys_plan.use_morsel_streaming = use_morsel_streaming;
    if (node.kind == ExecNodeKind::AGGREGATE && use_morsel_streaming &&
        node.phys_plan.agg_dispatch == AggDispatchKind::StandardAgg) {
        node.phys_plan.agg_dispatch = AggDispatchKind::MorselAgg;
    }
    if (any_breaker_skipped && depth == 0) {
        node.phys_plan.skip_gpu_over_vram = true;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            StampMorselDecisionRecursive(*node.children[c], initial_morsel_rows,
                                         use_morsel_streaming, any_breaker_skipped, depth + 1);
        }
    }
}

uint64_t AlignDownToRowGroup(uint64_t rows) {
    if (rows < kRowGroupRows) {
        return kRowGroupRows;
    }
    return (rows / kRowGroupRows) * kRowGroupRows;
}

} // namespace

bool ValidateForcedVariantForTier(const std::string &forced_variant,
                                  ExecutionTier tier,
                                  std::string &error_out) {
    error_out.clear();
    if (forced_variant.empty()) {
        return true;
    }
    EnsureAllKernelVariantsRegisteredOnce();

    PhysicalKernelDescriptor desc;
    if (!KernelRegistry::Instance().FindById(forced_variant, desc)) {
        error_out = "UNKNOWN_PHYSICAL_VARIANT: " + forced_variant;
        return false;
    }
    if (tier == ExecutionTier::Tier1Base && desc.is_specialization) {
        error_out = "INELIGIBLE_FORCED_VARIANT: " + forced_variant +
                    " (disabled under Tier1Base)";
        return false;
    }
    return true;
}

bool RunSelector4ExecTierAndAot(ExecNode &root,
                                const GpuHardwareCostProfile &hw,
                                ExecutionTier tier,
                                const std::string &forced_variant,
                                PhysicalPlanSelectionReport &report) {
    std::string val_err;
    if (!ValidateForcedVariantForTier(forced_variant, tier, val_err)) {
        report.ok = false;
        report.error = val_err;
        return false;
    }

    RunSelector4NodeRecursive(root, hw, tier, forced_variant, report.effective_vram_budget_bytes, 0);
    return true;
}

void RunSelector6MorselAndVramPrecheck(ExecNode &root,
                                       const GpuHardwareCostProfile &hw,
                                       ExecutionTier tier,
                                       uint64_t live_budget_bytes,
                                       PhysicalPlanSelectionReport &report) {
    const std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();

    const uint64_t vram_budget = EffectiveQueryVramBudgetBytes(hw, live_budget_bytes);
    report.effective_vram_budget_bytes = vram_budget;

    VramScanAccum acc;
    InspectVramAndBreakersRecursive(root, vram_budget, acc, 0);
    report.total_working_set_bytes = acc.total_working_set_bytes;

    // 1. Giant Indivisible Breaker <0.5 ms VRAM Pre-Check Skip
    if (acc.any_breaker_skipped) {
        report.skip_gpu_over_vram = true;
        report.host_fallback_reason = "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET";
        report.telemetry.vram_precheck_skipped = true;
        report.telemetry.host_fallback_reason = report.host_fallback_reason;
    } else {
        report.skip_gpu_over_vram = false;
        report.host_fallback_reason.clear();
        report.telemetry.vram_precheck_skipped = false;
    }

    // 2. Adaptive Initial Morsel Sizing:
    //    - <= 65% of effective VRAM budget => 1-morsel natural degeneration (zero split/merge).
    //    - >  65% of effective VRAM budget => RowGroup-aligned (122,880 multiple) in
    //      [2,097,152 .. 8,388,608] clamped by vram_budget / (4 * max(8, est_row_bytes))
    //      and plan::MemoryBoundedPolicy.
    const uint64_t vram_65pct = cost_detail::ScaleBytesU64(vram_budget, 0.65);
    bool use_streaming = false;
    uint64_t morsel_rows = acc.max_est_rows;

    if (acc.total_working_set_bytes <= vram_65pct) {
        use_streaming = false;
        morsel_rows = acc.max_est_rows;
    } else {
        use_streaming = true;
        const uint64_t eff_row_bytes =
            static_cast<uint64_t>(std::max<uint32_t>(8u, acc.max_row_bytes));
        const uint64_t budget_rows = vram_budget / (4ULL * eff_row_bytes);
        uint64_t capped_rows = budget_rows;

        if (acc.has_varchar) {
            const uint64_t varchar_cap =
                plan::MemoryBoundedPolicy::ComputeVarcharAggChunkThresholdRows(
                    vram_budget, tier == ExecutionTier::Tier2Spec);
            capped_rows = std::min(capped_rows, varchar_cap);
        }

        const uint64_t aligned = AlignDownToRowGroup(capped_rows);
        if (capped_rows < kMinAlignedMorselRows) {
            // Tight VRAM / wide rows: keep RowGroup-aligned budget cap (floored at 1 RowGroup);
            // never clamp up above budget_rows, except fixed-width ROLLUP/GROUPING SETS which
            // process sets sequentially and should keep a >= 8-RG floor to avoid 122K thrashing.
            const uint64_t rollup_floor = 8ULL * kRowGroupRows;
            if (acc.has_grouping_sets && !acc.has_varchar && aligned < rollup_floor &&
                acc.max_est_rows >= rollup_floor) {
                morsel_rows = rollup_floor;
            } else {
                morsel_rows = aligned;
            }
        } else {
            morsel_rows =
                std::max<uint64_t>(kMinAlignedMorselRows,
                                   std::min<uint64_t>(kMaxAlignedMorselRows, aligned));
        }
    }

    report.use_morsel_streaming = use_streaming;
    report.recommended_initial_morsel_rows = morsel_rows;
    StampMorselDecisionRecursive(root, morsel_rows, use_streaming, acc.any_breaker_skipped, 0);

    const std::chrono::steady_clock::time_point t_end = std::chrono::steady_clock::now();
    const int64_t raw_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
    report.vram_precheck_us = (raw_us >= 0) ? static_cast<uint64_t>(raw_us) : 0ULL;
    report.telemetry.vram_precheck_us = report.vram_precheck_us;
}

} // namespace physical_selectors
} // namespace tenzza
} // namespace duckdb
