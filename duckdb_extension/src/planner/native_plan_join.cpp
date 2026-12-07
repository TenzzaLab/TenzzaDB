// SPDX-License-Identifier: Apache-2.0
// Persistent join ungrouped aggregate lowering and joined predicate compilation.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

bool ValidateNativeJoinScan(const LogicalGet &get, string &error) {
    auto table = get.GetTable();
    if (!table) {
        error = "persistent native join scans must resolve to base tables";
        return false;
    }
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        error = "persistent native join requires base-table sequential scans without sampling";
        return false;
    }
    return true;
}

unique_ptr<NativeScanSpec> CopyNativeJoinScan(const LogicalGet &get) {
    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = make_uniq<TableFilterSet>();
    return scan;
}

enum class PersistentJoinSide : uint8_t { PROBE, BUILD };

struct PersistentJoinEndpoints {
    const LogicalOperator *probe_source = nullptr;
    const LogicalGet *probe_get = nullptr;
    const LogicalOperator *build_source = nullptr;
    const LogicalGet *build_get = nullptr;
    vector<const LogicalProjection *> post_join_projections;
};

const LogicalGet *FindUnaryBaseGet(const LogicalOperator &source) {
    auto current = &source;
    while (current->type == LogicalOperatorType::LOGICAL_FILTER ||
           current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return nullptr;
        }
        current = current->children[0].get();
    }
    return current->type == LogicalOperatorType::LOGICAL_GET
               ? &current->Cast<LogicalGet>()
               : nullptr;
}

bool SideHasActiveFilters(const LogicalOperator &source, const LogicalGet &get) {
    for (const auto &entry : get.table_filters.filters) {
        if (entry.second && entry.second->filter_type != TableFilterType::OPTIONAL_FILTER) {
            return true;
        }
    }
    const LogicalOperator *current = &source;
    while (current != &get) {
        if (current->type == LogicalOperatorType::LOGICAL_FILTER &&
            !current->Cast<LogicalFilter>().expressions.empty()) {
            return true;
        }
        if (current->children.size() != 1) {
            return true;
        }
        current = current->children[0].get();
    }
    return false;
}

bool TryMapPersistentJoinKeyType(const LogicalType &type, int32_t &scalar_type) {
    if (type.id() == LogicalTypeId::BIGINT) {
        scalar_type = TQEX_HASH_JOIN_SCALAR_INT64;
        return true;
    }
    if (type.id() == LogicalTypeId::INTEGER) {
        scalar_type = TQEX_HASH_JOIN_SCALAR_INT32;
        return true;
    }
    return false;
}

bool ResolvePersistentJoinColumn(const BoundColumnRefExpression &reference,
                                 const PersistentJoinEndpoints &endpoints,
                                 PersistentJoinSide &side, idx_t &scan_index,
                                 string &error,
                                 bool allow_compressed_type = false) {
    if (reference.depth != 0) {
        error = "persistent join column binding has non-zero depth";
        return false;
    }
    const BoundColumnRefExpression *effective_ref = &reference;
    bool unwrapped_post_join = true;
    for (idx_t hops = 0; unwrapped_post_join && hops < endpoints.post_join_projections.size() + 1;
         ++hops) {
        unwrapped_post_join = false;
        for (const auto *proj : endpoints.post_join_projections) {
            if (effective_ref->binding.table_index != proj->table_index) {
                continue;
            }
            if (effective_ref->binding.column_index >= proj->expressions.size()) {
                error = "persistent join post-projection column index out of range";
                return false;
            }
            const Expression *mapped = StripInternalGroupedKeyWrappers(
                proj->expressions[effective_ref->binding.column_index].get());
            if (!mapped || mapped->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                error = "persistent join post-projection is not a direct column mapping";
                return false;
            }
            effective_ref = &mapped->Cast<BoundColumnRefExpression>();
            if (effective_ref->depth != 0) {
                error = "persistent join post-projection column has non-zero depth";
                return false;
            }
            unwrapped_post_join = true;
            break;
        }
    }
    string probe_error;
    idx_t probe_index = 0;
    bool probe = TryResolveGroupedScanBinding(
        *endpoints.probe_source, *effective_ref, *endpoints.probe_get, probe_index,
        probe_error);
    if (!probe) {
        probe = TryResolveGroupedScanBinding(
            *endpoints.probe_get, *effective_ref, *endpoints.probe_get, probe_index,
            probe_error);
    }
    string build_error;
    idx_t build_index = 0;
    bool build = TryResolveGroupedScanBinding(
        *endpoints.build_source, *effective_ref, *endpoints.build_get, build_index,
        build_error);
    if (!build) {
        build = TryResolveGroupedScanBinding(
            *endpoints.build_get, *effective_ref, *endpoints.build_get, build_index,
            build_error);
    }
    if (probe == build) {
        error = probe ? "persistent join column resolves to both inputs"
                      : "persistent join column is outside both inputs";
        return false;
    }
    side = probe ? PersistentJoinSide::PROBE : PersistentJoinSide::BUILD;
    scan_index = probe ? probe_index : build_index;
    const auto &resolved_get =
        side == PersistentJoinSide::PROBE ? *endpoints.probe_get : *endpoints.build_get;
    if (scan_index >= NativeScanColumnCount(resolved_get) ||
        (!allow_compressed_type &&
         reference.return_type != NativeScanColumnType(resolved_get, scan_index))) {
        error = "persistent join column binding type does not match base scan column";
        return false;
    }
    return true;
}

bool ResolveDirectPersistentJoinColumn(const Expression &expression,
                                       const PersistentJoinEndpoints &endpoints,
                                       PersistentJoinSide &side,
                                       idx_t &scan_index, string &error,
                                       bool allow_compressed_type = false) {
    const Expression *stripped =
        allow_compressed_type ? StripInternalGroupedKeyWrappers(&expression) : &expression;
    if (!stripped || stripped->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        error = "persistent join operand must be an uncast direct column reference";
        return false;
    }
    return ResolvePersistentJoinColumn(
        stripped->Cast<BoundColumnRefExpression>(), endpoints, side,
        scan_index, error, allow_compressed_type);
}

bool TryDecimalScaleUnit(const LogicalType &decimal_type, int64_t &scale_one) {
    if (decimal_type.id() != LogicalTypeId::DECIMAL) {
        return false;
    }
    const auto scale = DecimalType::GetScale(decimal_type);
    if (scale > 18) {
        return false;
    }
    scale_one = 1;
    for (idx_t index = 0; index < scale; ++index) {
        scale_one *= 10;
    }
    return true;
}

struct ParsedDecimalAffineProduct {
    PersistentJoinSide lhs_side = PersistentJoinSide::PROBE;
    idx_t lhs_scan_index = 0;
    PersistentJoinSide rhs_side = PersistentJoinSide::PROBE;
    idx_t rhs_scan_index = 0;
    NativeDecimalAffineProductSumSpec spec;
};

bool ParseDecimalAffineTerm(const Expression &term,
                            const PersistentJoinEndpoints &endpoints,
                            bool allow_wrapper_casts,
                            PersistentJoinSide &side_out,
                            idx_t &scan_index_out,
                            int64_t &multiplier_out,
                            int64_t &offset_units_out,
                            string &error) {
    const Expression *node = allow_wrapper_casts ? StripNativeCasts(&term) : &term;
    if (!node || node->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "decimal affine factor must be an exact additive expression";
        return false;
    }
    auto &fn = node->Cast<BoundFunctionExpression>();
    if ((fn.function.name != "-" && fn.function.name != "+") ||
        fn.children.size() != 2) {
        error = "decimal affine factor must be 1 +/- column";
        return false;
    }
    double one = 0.0;
    const bool left_is_one =
        (allow_wrapper_casts ? TryGetNumericConstant(*fn.children[0], one)
                             : TryExactNumericConstant(*fn.children[0], one)) &&
        one == 1.0;
    if (left_is_one) {
        if (!ResolveDirectPersistentJoinColumn(*fn.children[1], endpoints,
                                               side_out, scan_index_out, error)) {
            return false;
        }
        multiplier_out = fn.function.name == "-" ? -1 : 1;
        offset_units_out = 1;
        return true;
    }
    if (fn.function.name == "+") {
        const bool right_is_one =
            (allow_wrapper_casts ? TryGetNumericConstant(*fn.children[1], one)
                                 : TryExactNumericConstant(*fn.children[1], one)) &&
            one == 1.0;
        if (right_is_one &&
            ResolveDirectPersistentJoinColumn(*fn.children[0], endpoints,
                                              side_out, scan_index_out, error)) {
            multiplier_out = 1;
            offset_units_out = 1;
            return true;
        }
    }
    error = "decimal affine factor must contain exact 1.00 +/- column";
    return false;
}

bool ParseJoinDecimalAffineProduct(const Expression &expression,
                                   const PersistentJoinEndpoints &endpoints,
                                   const LogicalType &aggregate_type,
                                   bool allow_wrapper_casts,
                                   ParsedDecimalAffineProduct &parsed,
                                   string &error) {
    const Expression *node =
        allow_wrapper_casts ? StripNativeCasts(&expression) : &expression;
    if (!node || node->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "persistent join aggregate expression must be an exact DECIMAL product";
        return false;
    }
    auto &product = node->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2) {
        error = "persistent join aggregate expression must be a binary DECIMAL product";
        return false;
    }
    PersistentJoinSide lhs_side = PersistentJoinSide::PROBE;
    idx_t lhs_scan_index = 0;
    PersistentJoinSide rhs_side = PersistentJoinSide::PROBE;
    idx_t rhs_scan_index = 0;
    int64_t rhs_multiplier = 0;
    int64_t rhs_offset_units = 0;
    string lhs_error;
    string rhs_error;
    const bool direct_left = ResolveDirectPersistentJoinColumn(
        *product.children[0], endpoints, lhs_side, lhs_scan_index, lhs_error);
    if (direct_left &&
        ParseDecimalAffineTerm(*product.children[1], endpoints,
                               allow_wrapper_casts, rhs_side, rhs_scan_index,
                               rhs_multiplier, rhs_offset_units, rhs_error)) {
        // lhs * (1 +/- rhs)
    } else if (ResolveDirectPersistentJoinColumn(*product.children[1], endpoints,
                                                 lhs_side, lhs_scan_index,
                                                 lhs_error) &&
               ParseDecimalAffineTerm(*product.children[0], endpoints,
                                      allow_wrapper_casts, rhs_side,
                                      rhs_scan_index, rhs_multiplier,
                                      rhs_offset_units, rhs_error)) {
        // (1 +/- rhs) * lhs
    } else {
        error = !rhs_error.empty() ? rhs_error : lhs_error;
        return false;
    }

    const auto &lhs_get =
        lhs_side == PersistentJoinSide::PROBE ? *endpoints.probe_get : *endpoints.build_get;
    const auto &rhs_get =
        rhs_side == PersistentJoinSide::PROBE ? *endpoints.probe_get : *endpoints.build_get;
    const auto &lhs_type = NativeScanColumnType(lhs_get, lhs_scan_index);
    const auto &rhs_type = NativeScanColumnType(rhs_get, rhs_scan_index);
    if (lhs_type.id() != LogicalTypeId::DECIMAL ||
        lhs_type.InternalType() != PhysicalType::INT64 ||
        rhs_type.id() != LogicalTypeId::DECIMAL ||
        rhs_type.InternalType() != PhysicalType::INT64 ||
        node->return_type.id() != LogicalTypeId::DECIMAL ||
        aggregate_type.id() != LogicalTypeId::DECIMAL ||
        aggregate_type.InternalType() != PhysicalType::INT128) {
        error = "persistent join aggregate requires INT64 DECIMAL inputs and INT128 DECIMAL SUM";
        return false;
    }
    int64_t scale_one = 1;
    if (!TryDecimalScaleUnit(rhs_type, scale_one)) {
        error = "persistent join aggregate DECIMAL scale exceeds supported precision";
        return false;
    }

    parsed.lhs_side = lhs_side;
    parsed.lhs_scan_index = lhs_scan_index;
    parsed.rhs_side = rhs_side;
    parsed.rhs_scan_index = rhs_scan_index;
    parsed.spec = {};
    parsed.spec.lhs_multiplier = 1;
    parsed.spec.lhs_offset = 0;
    parsed.spec.rhs_multiplier = rhs_multiplier;
    parsed.spec.rhs_offset = rhs_offset_units * scale_one;
    parsed.spec.decimal_spec.lhs_width = DecimalType::GetWidth(lhs_type);
    parsed.spec.decimal_spec.lhs_scale = DecimalType::GetScale(lhs_type);
    parsed.spec.decimal_spec.rhs_width = DecimalType::GetWidth(rhs_type);
    parsed.spec.decimal_spec.rhs_scale = DecimalType::GetScale(rhs_type);
    parsed.spec.decimal_spec.product_width = DecimalType::GetWidth(node->return_type);
    parsed.spec.decimal_spec.product_scale = DecimalType::GetScale(node->return_type);
    parsed.spec.decimal_spec.aggregate_width = DecimalType::GetWidth(aggregate_type);
    parsed.spec.decimal_spec.aggregate_scale = DecimalType::GetScale(aggregate_type);
    parsed.spec.result_type = aggregate_type;
    return true;
}

bool ValidateJoinRatioProjection(const LogicalProjection &projection,
                                 const LogicalAggregate &aggregate,
                                 idx_t &numerator_agg_index,
                                 idx_t &denominator_agg_index,
                                 double &multiplier, string &error) {
    if (projection.expressions.size() != 1 || projection.types.size() != 1 ||
        projection.types[0].id() != LogicalTypeId::DOUBLE) {
        error = "persistent join ratio requires one DOUBLE output";
        return false;
    }
    const auto *ratio_expression = StripNativeCasts(projection.expressions[0].get());
    if (!ratio_expression ||
        ratio_expression->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "persistent join ratio output must be a division";
        return false;
    }
    auto &divide = ratio_expression->Cast<BoundFunctionExpression>();
    if (divide.function.name != "/" || divide.children.size() != 2) {
        error = "persistent join ratio output must be a division";
        return false;
    }
    if (IsAggregateColumnReference(divide.children[1].get(),
                                   aggregate.aggregate_index, 1)) {
        denominator_agg_index = 1;
        numerator_agg_index = 0;
    } else if (IsAggregateColumnReference(divide.children[1].get(),
                                          aggregate.aggregate_index, 0)) {
        denominator_agg_index = 0;
        numerator_agg_index = 1;
    } else {
        error = "persistent join ratio denominator must reference one of the two aggregates";
        return false;
    }

    if (IsAggregateColumnReference(divide.children[0].get(),
                                   aggregate.aggregate_index,
                                   numerator_agg_index)) {
        multiplier = 1.0;
        return true;
    }
    const auto *numerator = StripNativeCasts(divide.children[0].get());
    if (!numerator || numerator->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "persistent join ratio numerator must reference the numerator aggregate";
        return false;
    }
    auto &multiply = numerator->Cast<BoundFunctionExpression>();
    if (multiply.function.name != "*" || multiply.children.size() != 2) {
        error = "persistent join ratio numerator must multiply the numerator aggregate by a constant";
        return false;
    }
    multiplier = 0.0;
    const bool left_constant = TryGetNumericConstant(*multiply.children[0], multiplier);
    const auto *aggregate_child =
        left_constant ? multiply.children[1].get() : multiply.children[0].get();
    if ((!left_constant && !TryGetNumericConstant(*multiply.children[1], multiplier)) ||
        !std::isfinite(multiplier) ||
        !IsAggregateColumnReference(aggregate_child, aggregate.aggregate_index,
                                    numerator_agg_index)) {
        error = "persistent join ratio numerator must be a finite constant times the numerator aggregate";
        return false;
    }
    return true;
}

struct ParsedJoinStringPredicate {
    PersistentJoinSide side = PersistentJoinSide::BUILD;
    idx_t scan_index = 0;
    int32_t kind = 0;
    int32_t like_kind = 0;
    int32_t negate = 0;
    string literal;
};

bool ParseJoinStringPredicateExpression(
    const Expression &expression, const PersistentJoinEndpoints &endpoints,
    bool allow_wrapper_casts, ParsedJoinStringPredicate &out, string &error) {
    const Expression *node =
        allow_wrapper_casts ? StripNativeCasts(&expression) : &expression;
    if (!node) {
        error = "persistent join string predicate is null";
        return false;
    }
    if (node->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &fn = node->Cast<BoundFunctionExpression>();
        int32_t like_kind = 0;
        if (StringUtil::CIEquals(fn.function.name, "prefix")) {
            like_kind = TQEX_STRING_LIKE_PREFIX;
        } else if (StringUtil::CIEquals(fn.function.name, "suffix")) {
            like_kind = TQEX_STRING_LIKE_SUFFIX;
        } else if (StringUtil::CIEquals(fn.function.name, "contains")) {
            like_kind = TQEX_STRING_LIKE_CONTAINS;
        } else {
            error = "persistent join string predicate function is unsupported";
            return false;
        }
        if (fn.children.size() != 2) {
            error = "persistent join string predicate requires two arguments";
            return false;
        }
        if (!ResolveDirectPersistentJoinColumn(*fn.children[0], endpoints,
                                               out.side, out.scan_index, error)) {
            return false;
        }
        const auto &resolved_get =
            out.side == PersistentJoinSide::PROBE ? *endpoints.probe_get : *endpoints.build_get;
        if (NativeScanColumnType(resolved_get, out.scan_index).id() !=
            LogicalTypeId::VARCHAR) {
            error = "persistent join string predicate requires a VARCHAR column";
            return false;
        }
        string literal;
        if (allow_wrapper_casts) {
            if (!TryGetStringConstant(*fn.children[1], literal)) {
                error = "persistent join string predicate requires a non-null VARCHAR constant";
                return false;
            }
        } else {
            if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
                error = "persistent join string predicate requires a non-null VARCHAR constant";
                return false;
            }
            auto &val = fn.children[1]->Cast<BoundConstantExpression>().value;
            if (val.IsNull() || val.type().id() != LogicalTypeId::VARCHAR) {
                error = "persistent join string predicate requires a non-null VARCHAR constant";
                return false;
            }
            literal = val.GetValue<string>();
        }
        out.kind = TQEX_STRING_PREDICATE_LIKE;
        out.like_kind = like_kind;
        out.negate = 0;
        out.literal = std::move(literal);
        return true;
    }
    if (node->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        auto &cmp = node->Cast<BoundComparisonExpression>();
        if (cmp.GetExpressionType() != ExpressionType::COMPARE_EQUAL &&
            cmp.GetExpressionType() != ExpressionType::COMPARE_NOTEQUAL) {
            error = "persistent join string comparison supports only equality or inequality";
            return false;
        }
        const Expression *col_expr = nullptr;
        const Expression *lit_expr = nullptr;
        if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
            cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            col_expr = cmp.left.get();
            lit_expr = cmp.right.get();
        } else if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                   cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            col_expr = cmp.right.get();
            lit_expr = cmp.left.get();
        } else {
            error = "persistent join string comparison requires column and constant";
            return false;
        }
        if (!ResolveDirectPersistentJoinColumn(*col_expr, endpoints, out.side,
                                               out.scan_index, error)) {
            return false;
        }
        const auto &resolved_get =
            out.side == PersistentJoinSide::PROBE ? *endpoints.probe_get : *endpoints.build_get;
        if (NativeScanColumnType(resolved_get, out.scan_index).id() !=
                LogicalTypeId::VARCHAR ||
            lit_expr->return_type.id() != LogicalTypeId::VARCHAR) {
            error = "persistent join string comparison requires VARCHAR operands";
            return false;
        }
        auto &val = lit_expr->Cast<BoundConstantExpression>().value;
        if (val.IsNull() || val.type().id() != LogicalTypeId::VARCHAR) {
            error = "persistent join string comparison requires a non-null VARCHAR constant";
            return false;
        }
        out.kind = TQEX_STRING_PREDICATE_EQ;
        out.like_kind = TQEX_STRING_LIKE_EXACT;
        out.negate = cmp.GetExpressionType() == ExpressionType::COMPARE_NOTEQUAL ? 1 : 0;
        out.literal = val.GetValue<string>();
        return true;
    }
    error = "persistent join CASE predicate must be a supported string comparison or LIKE predicate";
    return false;
}

class JoinedPayloadLayout {
public:
    idx_t Register(PersistentJoinSide side, idx_t scan_index) {
        auto &target = side == PersistentJoinSide::PROBE ? probe_sources : build_sources;
        for (idx_t index = 0; index < target.size(); ++index) {
            if (target[index] == scan_index) {
                return index;
            }
        }
        target.push_back(scan_index);
        return target.size() - 1;
    }

    void EnsureNonEmpty(idx_t fallback_probe_key, idx_t fallback_build_key) {
        if (probe_sources.empty()) {
            probe_sources.push_back(fallback_probe_key);
        }
        if (build_sources.empty()) {
            build_sources.push_back(fallback_build_key);
        }
    }

    idx_t JoinedSlot(PersistentJoinSide side, idx_t scan_index) const {
        if (side == PersistentJoinSide::PROBE) {
            for (idx_t index = 0; index < probe_sources.size(); ++index) {
                if (probe_sources[index] == scan_index) {
                    return index;
                }
            }
        } else {
            for (idx_t index = 0; index < build_sources.size(); ++index) {
                if (build_sources[index] == scan_index) {
                    return probe_sources.size() + index;
                }
            }
        }
        throw InternalException("joined payload column was not registered");
    }

    vector<idx_t> probe_sources;
    vector<idx_t> build_sources;
};

bool ResolveJoinEquiCondition(const LogicalComparisonJoin &join,
                              const PersistentJoinEndpoints &endpoints,
                              idx_t &probe_key_index, idx_t &build_key_index,
                              int32_t &key_scalar_type, string &error) {
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.predicate) {
        error = "persistent native join requires one predicate-free inner equality condition";
        return false;
    }
    PersistentJoinSide left_side = PersistentJoinSide::PROBE;
    idx_t left_index = 0;
    PersistentJoinSide right_side = PersistentJoinSide::BUILD;
    idx_t right_index = 0;
    if (!ResolveDirectPersistentJoinColumn(*join.conditions[0].left, endpoints,
                                           left_side, left_index, error, true) ||
        !ResolveDirectPersistentJoinColumn(*join.conditions[0].right, endpoints,
                                           right_side, right_index, error, true)) {
        return false;
    }
    if (left_side == right_side) {
        error = "persistent native join condition must compare columns from both inputs";
        return false;
    }
    probe_key_index = left_side == PersistentJoinSide::PROBE ? left_index : right_index;
    build_key_index = left_side == PersistentJoinSide::BUILD ? left_index : right_index;
    const auto &probe_key_type = NativeScanColumnType(*endpoints.probe_get, probe_key_index);
    const auto &build_key_type = NativeScanColumnType(*endpoints.build_get, build_key_index);
    int32_t probe_scalar = 0;
    int32_t build_scalar = 0;
    if (probe_key_type != build_key_type ||
        !TryMapPersistentJoinKeyType(probe_key_type, probe_scalar) ||
        !TryMapPersistentJoinKeyType(build_key_type, build_scalar)) {
        error = "persistent native join requires matching INT32 or BIGINT equality keys";
        return false;
    }
    key_scalar_type = probe_scalar;
    return true;
}

NativePlanCandidate LowerPromoRevenueJoinAggregate(const LogicalOperator &root) {
    NativePlanCandidate result;
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION || root.children.size() != 1 ||
        root.children[0]->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return Unsupported(root, "native join aggregate requires projection over aggregate");
    }
    auto &projection = root.Cast<LogicalProjection>();
    auto &aggregate = root.children[0]->Cast<LogicalAggregate>();
    string error;
    idx_t num_agg_index = 0;
    idx_t den_agg_index = 1;
    double ratio_multiplier = 1.0;
    vector<const LogicalProjection *> post_join_projections;
    const LogicalOperator *join_op =
        aggregate.children.size() == 1 ? aggregate.children[0].get() : nullptr;
    while (join_op && join_op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           join_op->children.size() == 1) {
        post_join_projections.push_back(&join_op->Cast<LogicalProjection>());
        join_op = join_op->children[0].get();
    }
    if (!aggregate.groups.empty() || aggregate.expressions.size() != 2 ||
        !join_op ||
        join_op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        !ValidateJoinRatioProjection(projection, aggregate, num_agg_index,
                                     den_agg_index, ratio_multiplier, error)) {
        return UnsupportedExpression(
            root,
            error.empty()
                ? "persistent join ratio requires two ungrouped SUM aggregates over an inner join"
                : error,
            "PROJECTION/AGGREGATE/JOIN");
    }
    auto &join = join_op->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.children.size() != 2 || join.predicate) {
        return Unsupported(join, "persistent join ratio requires one predicate-free inner equality join");
    }
    const auto *left_source = join.children[0].get();
    const auto *right_source = join.children[1].get();
    const auto *left_get = FindUnaryBaseGet(*left_source);
    const auto *right_get = FindUnaryBaseGet(*right_source);
    if (!left_get || !right_get) {
        return Unsupported(join, "persistent join ratio inputs must resolve to base scans");
    }
    if (!ValidateNativeJoinScan(*left_get, error) ||
        !ValidateNativeJoinScan(*right_get, error)) {
        return Unsupported(join, error);
    }

    const bool left_filtered = SideHasActiveFilters(*left_source, *left_get);
    const bool right_filtered = SideHasActiveFilters(*right_source, *right_get);
    if (left_filtered && right_filtered) {
        return Unsupported(join, "persistent join ratio supports pre-join filters on at most one side");
    }

    // Initially assign endpoints so the filtered side (if any) is PROBE and the
    // unfiltered side is BUILD. When neither side has filters, refine probe/build
    // after inspecting which side supplies the arithmetic vs predicate columns.
    PersistentJoinEndpoints endpoints;
    endpoints.post_join_projections = std::move(post_join_projections);
    if (right_filtered) {
        endpoints.probe_source = right_source;
        endpoints.probe_get = right_get;
        endpoints.build_source = left_source;
        endpoints.build_get = left_get;
    } else {
        endpoints.probe_source = left_source;
        endpoints.probe_get = left_get;
        endpoints.build_source = right_source;
        endpoints.build_get = right_get;
    }

    if (aggregate.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE ||
        aggregate.expressions[1]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return UnsupportedExpression(aggregate, "persistent join ratio requires bound SUM aggregates");
    }
    auto &num_aggregate = aggregate.expressions[num_agg_index]->Cast<BoundAggregateExpression>();
    auto &den_aggregate = aggregate.expressions[den_agg_index]->Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(num_aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(num_aggregate.function.name, "sum_no_overflow")) ||
        (!StringUtil::CIEquals(den_aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(den_aggregate.function.name, "sum_no_overflow")) ||
        num_aggregate.IsDistinct() || den_aggregate.IsDistinct() ||
        num_aggregate.filter || den_aggregate.filter || num_aggregate.order_bys ||
        den_aggregate.order_bys || num_aggregate.children.size() != 1 ||
        den_aggregate.children.size() != 1 ||
        num_aggregate.children[0]->GetExpressionClass() != ExpressionClass::BOUND_CASE) {
        return UnsupportedExpression(aggregate, "persistent join ratio requires two plain SUM aggregates with a CASE numerator");
    }
    auto &cond_case = num_aggregate.children[0]->Cast<BoundCaseExpression>();
    if (cond_case.case_checks.size() != 1 || !cond_case.else_expr) {
        return UnsupportedExpression(aggregate, "persistent join ratio numerator SUM requires one CASE branch");
    }
    double else_value = 0.0;
    if (!TryGetNumericConstant(*cond_case.else_expr, else_value) || else_value != 0.0) {
        return UnsupportedExpression(aggregate, "persistent join ratio CASE ELSE must be 0");
    }

    ParsedJoinStringPredicate cond_pred;
    if (!ParseJoinStringPredicateExpression(*cond_case.case_checks[0].when_expr,
                                            endpoints, true, cond_pred, error)) {
        return UnsupportedExpression(aggregate, error);
    }
    ParsedDecimalAffineProduct cond_product;
    ParsedDecimalAffineProduct total_product;
    if (!ParseJoinDecimalAffineProduct(*cond_case.case_checks[0].then_expr,
                                       endpoints, num_aggregate.return_type,
                                       true, cond_product, error) ||
        !ParseJoinDecimalAffineProduct(*den_aggregate.children[0], endpoints,
                                       den_aggregate.return_type, true,
                                       total_product, error)) {
        return UnsupportedExpression(aggregate, error);
    }

    // If neither side had filters and the arithmetic payload sits on BUILD while
    // the CASE string predicate sits on PROBE, swap endpoints so the fact side
    // stays PROBE and the dimension side stays BUILD.
    if (!left_filtered && !right_filtered &&
        total_product.lhs_side == PersistentJoinSide::BUILD &&
        cond_pred.side == PersistentJoinSide::PROBE) {
        std::swap(endpoints.probe_source, endpoints.build_source);
        std::swap(endpoints.probe_get, endpoints.build_get);
        auto flip_side = [](PersistentJoinSide s) {
            return s == PersistentJoinSide::PROBE ? PersistentJoinSide::BUILD
                                                  : PersistentJoinSide::PROBE;
        };
        cond_pred.side = flip_side(cond_pred.side);
        cond_product.lhs_side = flip_side(cond_product.lhs_side);
        cond_product.rhs_side = flip_side(cond_product.rhs_side);
        total_product.lhs_side = flip_side(total_product.lhs_side);
        total_product.rhs_side = flip_side(total_product.rhs_side);
    }

    idx_t probe_key_index = 0;
    idx_t build_key_index = 0;
    int32_t key_scalar_type = TQEX_HASH_JOIN_SCALAR_INT64;
    if (!ResolveJoinEquiCondition(join, endpoints, probe_key_index,
                                  build_key_index, key_scalar_type, error)) {
        return UnsupportedExpression(join, error);
    }

    JoinedPayloadLayout layout;
    layout.Register(cond_product.lhs_side, cond_product.lhs_scan_index);
    layout.Register(cond_product.rhs_side, cond_product.rhs_scan_index);
    layout.Register(total_product.lhs_side, total_product.lhs_scan_index);
    layout.Register(total_product.rhs_side, total_product.rhs_scan_index);
    layout.Register(cond_pred.side, cond_pred.scan_index);
    layout.EnsureNonEmpty(probe_key_index, build_key_index);

    cond_product.spec.lhs_input_index =
        layout.JoinedSlot(cond_product.lhs_side, cond_product.lhs_scan_index);
    cond_product.spec.rhs_input_index =
        layout.JoinedSlot(cond_product.rhs_side, cond_product.rhs_scan_index);
    cond_product.spec.predicate_bool_index = 0;
    total_product.spec.lhs_input_index =
        layout.JoinedSlot(total_product.lhs_side, total_product.lhs_scan_index);
    total_product.spec.rhs_input_index =
        layout.JoinedSlot(total_product.rhs_side, total_product.rhs_scan_index);
    total_product.spec.predicate_bool_index = -1;

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind =
        NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE;
    native_plan->types = root.types;
    native_plan->runtime_input_count = NativeScanColumnCount(*endpoints.probe_get);
    native_plan->join = make_uniq<NativeJoinSpec>();
    native_plan->join->kind = NativeJoinKind::INNER;
    native_plan->join->strategy = NativeJoinStrategy::PERSISTENT;
    native_plan->join->build_scan = CopyNativeJoinScan(*endpoints.build_get);
    native_plan->join->probe_scan = CopyNativeJoinScan(*endpoints.probe_get);
    native_plan->join->build_key_sources = {build_key_index};
    native_plan->join->probe_key_sources = {probe_key_index};
    native_plan->join->build_payload_sources = layout.build_sources;
    native_plan->join->probe_payload_sources = layout.probe_sources;
    native_plan->join->key_scalar_types = {key_scalar_type};
    native_plan->join->initial_build_capacity = 262144;
    native_plan->join->max_build_rows = 32LL * 1024LL * 1024LL;

    const auto pred_joined_slot =
        layout.JoinedSlot(cond_pred.side, cond_pred.scan_index);
    NativeStringBoolSpec cond_bool;
    cond_bool.joined_input_index = pred_joined_slot;
    cond_bool.predicate.input_index = pred_joined_slot;
    cond_bool.predicate.kind = cond_pred.kind;
    cond_bool.predicate.like_kind = cond_pred.like_kind;
    cond_bool.predicate.negate = cond_pred.negate;
    cond_bool.predicate.literal.assign(cond_pred.literal.begin(),
                                       cond_pred.literal.end());
    native_plan->joined_string_bools.push_back(std::move(cond_bool));
    native_plan->joined_decimal_aggregates.push_back(std::move(cond_product.spec));
    native_plan->joined_decimal_aggregates.push_back(std::move(total_product.spec));

    NativePostAggregateRatioSpec ratio;
    ratio.numerator_index = 0;
    ratio.denominator_index = 1;
    ratio.multiplier = ratio_multiplier;
    ratio.result_type = LogicalType::DOUBLE;
    native_plan->post_aggregate_ratios.push_back(std::move(ratio));

    int32_t filter_root = -1;
    for (const auto &entry : endpoints.probe_get->table_filters.filters) {
        if (!entry.second) {
            continue;
        }
        const auto scan_index = FindScanColumn(*endpoints.probe_get, entry.first);
        if (!scan_index.IsValid()) {
            return UnsupportedExpression(
                *endpoints.probe_get,
                "persistent join ratio probe filter column is unavailable");
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            NativeScanColumnType(*endpoints.probe_get, scan_index.GetIndex()),
            *native_plan, error);
        if (next == NATIVE_FILTER_ERROR) {
            return UnsupportedExpression(*endpoints.probe_get, error);
        }
        if (next != NATIVE_FILTER_IGNORED &&
            !ConjoinNativeFilterRoot(*native_plan, next, filter_root, error)) {
            return UnsupportedExpression(*endpoints.probe_get, error);
        }
    }
    const LogicalOperator *probe_walk = endpoints.probe_source;
    while (probe_walk != endpoints.probe_get) {
        if (probe_walk->type == LogicalOperatorType::LOGICAL_FILTER) {
            const auto &filter_op = probe_walk->Cast<LogicalFilter>();
            for (const auto &expr : filter_op.expressions) {
                const auto next = AppendNativeResidualFilter(
                    *expr, *endpoints.probe_get, *native_plan, error);
                if (next == NATIVE_FILTER_ERROR) {
                    return UnsupportedExpression(*probe_walk, error);
                }
                if (next != NATIVE_FILTER_IGNORED &&
                    !ConjoinNativeFilterRoot(*native_plan, next, filter_root, error)) {
                    return UnsupportedExpression(*probe_walk, error);
                }
            }
        } else if (probe_walk->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            return UnsupportedExpression(
                *probe_walk,
                "persistent join ratio probe contains an unsupported wrapper");
        }
        if (probe_walk->children.size() != 1) {
            return UnsupportedExpression(
                *probe_walk, "persistent join ratio probe wrapper must be unary");
        }
        probe_walk = probe_walk->children[0].get();
    }
    native_plan->filter_root_index = filter_root;
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "inner-join ratio decimal aggregate lowered to persistent native ATen specs",
        "PROJECTION/AGGREGATE/JOIN");
    return result;
}

struct PersistentFilteredJoinShape {
    const LogicalProjection *projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    vector<const Expression *> post_join_filters;
    const LogicalComparisonJoin *join = nullptr;
    PersistentJoinEndpoints endpoints;
};

bool TryParsePersistentFilteredJoinShape(const LogicalOperator &root,
                                         PersistentFilteredJoinShape &shape,
                                         string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION ||
        root.children.size() != 1 ||
        root.children[0]->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        error = "persistent native join aggregate requires projection over aggregate";
        return false;
    }
    shape.projection = &root.Cast<LogicalProjection>();
    shape.aggregate = &root.children[0]->Cast<LogicalAggregate>();
    if (shape.aggregate->children.size() != 1) {
        error = "persistent native join aggregate requires one input";
        return false;
    }
    const LogicalOperator *current = shape.aggregate->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_FILTER ||
           current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            auto &filter = current->Cast<LogicalFilter>();
            for (const auto &expr : filter.expressions) {
                shape.post_join_filters.push_back(expr.get());
            }
        } else {
            shape.endpoints.post_join_projections.push_back(
                &current->Cast<LogicalProjection>());
        }
        if (current->children.size() != 1) {
            error = "persistent native join post-join wrapper must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        error = "persistent native join aggregate requires a comparison join";
        return false;
    }
    shape.join = &current->Cast<LogicalComparisonJoin>();
    if (shape.join->children.size() != 2) {
        error = "persistent native join aggregate requires two join inputs";
        return false;
    }
    shape.endpoints.probe_source = shape.join->children[0].get();
    shape.endpoints.build_source = shape.join->children[1].get();
    shape.endpoints.probe_get = FindUnaryBaseGet(*shape.endpoints.probe_source);
    shape.endpoints.build_get = FindUnaryBaseGet(*shape.endpoints.build_source);
    if (!shape.endpoints.probe_get || !shape.endpoints.build_get) {
        error = "persistent native join inputs must resolve to base scans";
        return false;
    }
    return true;
}

bool TryMapJoinedFixedScalarType(const LogicalType &type, int32_t &expr_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
        expr_type = TQEX_EXPRESSION_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
        expr_type = TQEX_EXPRESSION_SCALAR_INT64;
        return true;
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() == PhysicalType::INT32) {
            expr_type = TQEX_EXPRESSION_SCALAR_INT32;
            return true;
        }
        if (type.InternalType() == PhysicalType::INT64) {
            expr_type = TQEX_EXPRESSION_SCALAR_INT64;
            return true;
        }
        return false;
    case LogicalTypeId::DATE:
        expr_type = TQEX_EXPRESSION_SCALAR_DATE;
        return true;
    case LogicalTypeId::TIMESTAMP:
        expr_type = TQEX_EXPRESSION_SCALAR_TIMESTAMP;
        return true;
    case LogicalTypeId::FLOAT:
        expr_type = TQEX_EXPRESSION_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        expr_type = TQEX_EXPRESSION_SCALAR_FLOAT64;
        return true;
    default:
        return false;
    }
}

bool TryMapJoinedComparisonOpcode(ExpressionType cmp_type, int32_t &opcode) {
    switch (cmp_type) {
    case ExpressionType::COMPARE_EQUAL:
        opcode = TQEX_EXPRESSION_OPCODE_EQUAL;
        return true;
    case ExpressionType::COMPARE_NOTEQUAL:
        opcode = TQEX_EXPRESSION_OPCODE_NOT_EQUAL;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        opcode = TQEX_EXPRESSION_OPCODE_LESS_THAN;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        opcode = TQEX_EXPRESSION_OPCODE_LESS_THAN_OR_EQUAL;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        opcode = TQEX_EXPRESSION_OPCODE_GREATER_THAN;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        opcode = TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL;
        return true;
    default:
        return false;
    }
}

ExpressionType FlipJoinedComparisonType(ExpressionType cmp_type) {
    switch (cmp_type) {
    case ExpressionType::COMPARE_LESSTHAN:
        return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN:
        return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default:
        return cmp_type;
    }
}

bool TryMakeJoinedConstantInstruction(const Value &raw_value,
                                      const LogicalType &col_type,
                                      int32_t expr_type,
                                      tqex_expression_instruction &inst,
                                      string &error) {
    if (raw_value.IsNull()) {
        error = "persistent joined predicate constant must be non-null";
        return false;
    }
    Value casted;
    try {
        casted = raw_value.type() == col_type ? raw_value : raw_value.DefaultCastAs(col_type);
    } catch (...) {
        error = "persistent joined predicate constant cannot convert to column type";
        return false;
    }
    if (casted.IsNull()) {
        error = "persistent joined predicate constant cast produced NULL";
        return false;
    }
    inst = {};
    inst.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
    inst.result_type = expr_type;
    inst.input_index = -1;
    inst.is_null = 0;
    switch (expr_type) {
    case TQEX_EXPRESSION_SCALAR_INT32:
        inst.int64_value = col_type.id() == LogicalTypeId::DECIMAL
                               ? static_cast<int64_t>(casted.GetValueUnsafe<int32_t>())
                               : static_cast<int64_t>(
                                     casted.DefaultCastAs(LogicalType::INTEGER)
                                         .GetValue<int32_t>());
        return true;
    case TQEX_EXPRESSION_SCALAR_INT64:
        inst.int64_value = col_type.id() == LogicalTypeId::DECIMAL
                               ? casted.GetValueUnsafe<int64_t>()
                               : casted.DefaultCastAs(LogicalType::BIGINT)
                                     .GetValue<int64_t>();
        return true;
    case TQEX_EXPRESSION_SCALAR_DATE:
        inst.int64_value = casted.DefaultCastAs(LogicalType::DATE).GetValue<date_t>().days;
        return true;
    case TQEX_EXPRESSION_SCALAR_TIMESTAMP:
        inst.int64_value =
            casted.DefaultCastAs(LogicalType::TIMESTAMP).GetValue<timestamp_t>().value;
        return true;
    case TQEX_EXPRESSION_SCALAR_FLOAT32:
        inst.double_value = casted.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
        return true;
    case TQEX_EXPRESSION_SCALAR_FLOAT64:
        inst.double_value = casted.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
        return true;
    default:
        error = "persistent joined predicate constant scalar type is unsupported";
        return false;
    }
}

class JoinedPredicateCompiler {
public:
    struct StringBoolEntry {
        PersistentJoinSide side = PersistentJoinSide::PROBE;
        idx_t scan_index = 0;
        int32_t kind = 0;
        int32_t like_kind = 0;
        int32_t negate = 0;
        string literal;
    };

    struct ColRefTarget {
        PersistentJoinSide side = PersistentJoinSide::PROBE;
        idx_t scan_index = 0;
    };

    explicit JoinedPredicateCompiler(const PersistentJoinEndpoints &endpoints_p)
        : endpoints(endpoints_p) {
    }

    const LogicalType &ColumnType(PersistentJoinSide side, idx_t scan_index) const {
        const auto &get =
            side == PersistentJoinSide::PROBE ? *endpoints.probe_get : *endpoints.build_get;
        return NativeScanColumnType(get, scan_index);
    }

    bool CompileTopLevelTableFilter(PersistentJoinSide side, idx_t scan_index,
                                    const TableFilter &filter, string &error) {
        bool emitted = false;
        if (!CompileTableFilterNode(side, scan_index, filter, emitted, error)) {
            return false;
        }
        if (emitted) {
            ConjoinTopLevel();
        }
        return true;
    }

    bool CompileTopLevelExpression(const Expression &expr,
                                   const LogicalOperator *scope_child,
                                   bool has_scope_side,
                                   PersistentJoinSide scope_side,
                                   string &error) {
        if (!CompileExpressionNode(expr, scope_child, has_scope_side, scope_side,
                                   nullptr, error)) {
            return false;
        }
        ConjoinTopLevel();
        return true;
    }

    bool FinalizeIntoPlan(NativePlan &plan, JoinedPayloadLayout &layout,
                          idx_t fallback_probe_key, idx_t fallback_build_key,
                          int32_t &predicate_bool_index_out, string &error) {
        if (top_level_terms == 0) {
            layout.EnsureNonEmpty(fallback_probe_key, fallback_build_key);
            predicate_bool_index_out = -1;
            return true;
        }
        if (string_bools.size() > 256 || instructions.size() > 4096) {
            error = "persistent joined predicate exceeds native instruction safety cap";
            return false;
        }
        for (const auto &entry : value_inputs) {
            layout.Register(entry.side, entry.scan_index);
        }
        for (const auto &entry : string_bools) {
            layout.Register(entry.side, entry.scan_index);
        }
        layout.EnsureNonEmpty(fallback_probe_key, fallback_build_key);

        const auto value_count = value_inputs.size();
        for (auto pos : bool_col_instruction_positions) {
            instructions[pos].input_index += NumericCast<int32_t>(value_count);
        }

        plan.joined_expression_value_inputs.clear();
        plan.joined_expression_value_inputs.reserve(value_count);
        for (const auto &entry : value_inputs) {
            plan.joined_expression_value_inputs.push_back(
                layout.JoinedSlot(entry.side, entry.scan_index));
        }
        plan.joined_string_bools.clear();
        plan.joined_string_bools.reserve(string_bools.size());
        plan.joined_expression_bool_inputs.resize(string_bools.size());
        for (idx_t index = 0; index < string_bools.size(); ++index) {
            const auto &entry = string_bools[index];
            const auto joined_slot = layout.JoinedSlot(entry.side, entry.scan_index);
            NativeStringBoolSpec spec;
            spec.joined_input_index = joined_slot;
            spec.predicate.input_index = joined_slot;
            spec.predicate.kind = entry.kind;
            spec.predicate.like_kind = entry.like_kind;
            spec.predicate.negate = entry.negate;
            spec.predicate.literal.assign(entry.literal.begin(), entry.literal.end());
            plan.joined_string_bools.push_back(std::move(spec));
            plan.joined_expression_bool_inputs[index] = index;
        }
        plan.joined_expression_instructions = instructions;
        tqex_expression_output_spec output {};
        output.instruction_offset = 0;
        output.instruction_count = NumericCast<int64_t>(instructions.size());
        output.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
        plan.joined_expression_outputs.push_back(output);
        predicate_bool_index_out = NumericCast<int32_t>(plan.joined_string_bools.size());
        return true;
    }

private:
    void ConjoinTopLevel() {
        top_level_terms++;
        if (top_level_terms > 1) {
            EmitBoolOp(TQEX_EXPRESSION_OPCODE_AND);
        }
    }

    void EmitBoolOp(int32_t opcode) {
        tqex_expression_instruction inst {};
        inst.opcode = opcode;
        inst.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
        inst.input_index = -1;
        instructions.push_back(inst);
    }

    int32_t RegisterValueInput(PersistentJoinSide side, idx_t scan_index) {
        for (idx_t index = 0; index < value_inputs.size(); ++index) {
            if (value_inputs[index].side == side &&
                value_inputs[index].scan_index == scan_index) {
                return NumericCast<int32_t>(index);
            }
        }
        ColRefTarget entry;
        entry.side = side;
        entry.scan_index = scan_index;
        value_inputs.push_back(entry);
        return NumericCast<int32_t>(value_inputs.size() - 1);
    }

    void EmitValueColumn(PersistentJoinSide side, idx_t scan_index,
                         int32_t expr_type) {
        tqex_expression_instruction inst {};
        inst.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
        inst.result_type = expr_type;
        inst.input_index = RegisterValueInput(side, scan_index);
        instructions.push_back(inst);
    }

    void EmitStringBool(PersistentJoinSide side, idx_t scan_index,
                        int32_t kind, int32_t like_kind, int32_t negate,
                        const string &literal) {
        idx_t bool_index = string_bools.size();
        for (idx_t index = 0; index < string_bools.size(); ++index) {
            const auto &ex = string_bools[index];
            if (ex.side == side && ex.scan_index == scan_index &&
                ex.kind == kind && ex.like_kind == like_kind &&
                ex.negate == negate && ex.literal == literal) {
                bool_index = index;
                break;
            }
        }
        if (bool_index == string_bools.size()) {
            StringBoolEntry entry;
            entry.side = side;
            entry.scan_index = scan_index;
            entry.kind = kind;
            entry.like_kind = like_kind;
            entry.negate = negate;
            entry.literal = literal;
            string_bools.push_back(std::move(entry));
        }
        tqex_expression_instruction inst {};
        inst.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
        inst.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
        inst.input_index = NumericCast<int32_t>(bool_index);
        bool_col_instruction_positions.push_back(instructions.size());
        instructions.push_back(inst);
    }

    bool ResolveColumnExpr(const Expression &expr,
                           const LogicalOperator *scope_child,
                           bool has_scope_side, PersistentJoinSide scope_side,
                           const ColRefTarget *bound_ref_target,
                           PersistentJoinSide &side_out, idx_t &scan_index_out,
                           string &error) const {
        if (bound_ref_target &&
            expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const auto &ref = expr.Cast<BoundReferenceExpression>();
            if (ref.index != 0) {
                error = "persistent joined expression filter bound reference index is non-zero";
                return false;
            }
            const auto &col_type =
                ColumnType(bound_ref_target->side, bound_ref_target->scan_index);
            if (expr.return_type != col_type) {
                error = "persistent joined expression filter bound reference type mismatch";
                return false;
            }
            side_out = bound_ref_target->side;
            scan_index_out = bound_ref_target->scan_index;
            return true;
        }
        if (expr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            error = "persistent joined predicate requires uncast direct column references";
            return false;
        }
        const auto &col_ref = expr.Cast<BoundColumnRefExpression>();
        if (col_ref.depth != 0) {
            error = "persistent joined predicate column has non-zero depth";
            return false;
        }
        if (has_scope_side && scope_child) {
            const auto &scope_get =
                scope_side == PersistentJoinSide::PROBE ? *endpoints.probe_get
                                                        : *endpoints.build_get;
            string scope_error;
            idx_t resolved = 0;
            if (TryResolveGroupedScanBinding(*scope_child, col_ref, scope_get,
                                             resolved, scope_error) ||
                TryResolveGroupedScanBinding(scope_get, col_ref, scope_get,
                                             resolved, scope_error)) {
                if (resolved >= NativeScanColumnCount(scope_get) ||
                    col_ref.return_type != NativeScanColumnType(scope_get, resolved)) {
                    error = "persistent joined predicate column type mismatch";
                    return false;
                }
                side_out = scope_side;
                scan_index_out = resolved;
                return true;
            }
        }
        return ResolvePersistentJoinColumn(col_ref, endpoints, side_out,
                                           scan_index_out, error);
    }

    bool EmitColConstComparison(PersistentJoinSide side, idx_t scan_index,
                                ExpressionType cmp_type, const Value &val,
                                bool require_exact_value_type, string &error) {
        const auto &col_type = ColumnType(side, scan_index);
        if (col_type.id() == LogicalTypeId::VARCHAR) {
            if (cmp_type != ExpressionType::COMPARE_EQUAL &&
                cmp_type != ExpressionType::COMPARE_NOTEQUAL) {
                error = "persistent joined VARCHAR comparison supports only equality or inequality";
                return false;
            }
            if (val.IsNull() || val.type().id() != LogicalTypeId::VARCHAR) {
                error = "persistent joined VARCHAR comparison requires non-null VARCHAR constant";
                return false;
            }
            EmitStringBool(side, scan_index, TQEX_STRING_PREDICATE_EQ,
                           TQEX_STRING_LIKE_EXACT,
                           cmp_type == ExpressionType::COMPARE_NOTEQUAL ? 1 : 0,
                           val.GetValue<string>());
            return true;
        }
        if (require_exact_value_type && val.type() != col_type) {
            error = "persistent joined comparison constant type does not match column type";
            return false;
        }
        int32_t expr_type = 0;
        int32_t opcode = 0;
        if (!TryMapJoinedFixedScalarType(col_type, expr_type) ||
            !TryMapJoinedComparisonOpcode(cmp_type, opcode)) {
            error = "persistent joined comparison type or operator is unsupported";
            return false;
        }
        tqex_expression_instruction const_inst {};
        if (!TryMakeJoinedConstantInstruction(val, col_type, expr_type,
                                              const_inst, error)) {
            return false;
        }
        EmitValueColumn(side, scan_index, expr_type);
        instructions.push_back(const_inst);
        EmitBoolOp(opcode);
        return true;
    }

    bool CompileTableFilterNode(PersistentJoinSide side, idx_t scan_index,
                                const TableFilter &filter, bool &emitted,
                                string &error) {
        emitted = false;
        if (filter.filter_type == TableFilterType::OPTIONAL_FILTER) {
            return true;
        }
        switch (filter.filter_type) {
        case TableFilterType::CONSTANT_COMPARISON: {
            const auto &cf = filter.Cast<ConstantFilter>();
            if (!EmitColConstComparison(side, scan_index, cf.comparison_type,
                                        cf.constant, false, error)) {
                return false;
            }
            emitted = true;
            return true;
        }
        case TableFilterType::IN_FILTER: {
            const auto &inf = filter.Cast<InFilter>();
            if (inf.values.empty()) {
                error = "persistent joined IN table filter is empty";
                return false;
            }
            for (idx_t i = 0; i < inf.values.size(); ++i) {
                if (!EmitColConstComparison(side, scan_index,
                                            ExpressionType::COMPARE_EQUAL,
                                            inf.values[i], false, error)) {
                    return false;
                }
                if (i > 0) {
                    EmitBoolOp(TQEX_EXPRESSION_OPCODE_OR);
                }
            }
            emitted = true;
            return true;
        }
        case TableFilterType::CONJUNCTION_AND:
        case TableFilterType::CONJUNCTION_OR: {
            const bool is_and =
                filter.filter_type == TableFilterType::CONJUNCTION_AND;
            const auto &children =
                is_and ? filter.Cast<ConjunctionAndFilter>().child_filters
                       : filter.Cast<ConjunctionOrFilter>().child_filters;
            if (children.empty()) {
                error = "persistent joined table filter conjunction is empty";
                return false;
            }
            idx_t active = 0;
            for (const auto &child : children) {
                bool child_emitted = false;
                if (!CompileTableFilterNode(side, scan_index, *child,
                                            child_emitted, error)) {
                    return false;
                }
                if (!child_emitted) {
                    if (!is_and) {
                        error = "persistent joined OR table filter cannot contain optional filter";
                        return false;
                    }
                    continue;
                }
                active++;
                if (active > 1) {
                    EmitBoolOp(is_and ? TQEX_EXPRESSION_OPCODE_AND
                                      : TQEX_EXPRESSION_OPCODE_OR);
                }
            }
            emitted = active > 0;
            return true;
        }
        case TableFilterType::EXPRESSION_FILTER: {
            const auto &ef = filter.Cast<ExpressionFilter>();
            if (!ef.expr) {
                error = "persistent joined expression table filter is empty";
                return false;
            }
            ColRefTarget target;
            target.side = side;
            target.scan_index = scan_index;
            if (!CompileExpressionNode(*ef.expr, nullptr, false, side, &target,
                                       error)) {
                return false;
            }
            emitted = true;
            return true;
        }
        default:
            error = "persistent joined scan table filter kind is unsupported";
            return false;
        }
    }

    bool CompileExpressionNode(const Expression &expr,
                               const LogicalOperator *scope_child,
                               bool has_scope_side,
                               PersistentJoinSide scope_side,
                               const ColRefTarget *bound_ref_target,
                               string &error) {
        switch (expr.GetExpressionClass()) {
        case ExpressionClass::BOUND_CONJUNCTION: {
            const auto &conj = expr.Cast<BoundConjunctionExpression>();
            const auto et = conj.GetExpressionType();
            if ((et != ExpressionType::CONJUNCTION_AND &&
                 et != ExpressionType::CONJUNCTION_OR) ||
                conj.children.empty()) {
                error = "persistent joined conjunction must be non-empty AND/OR";
                return false;
            }
            const int32_t op = et == ExpressionType::CONJUNCTION_AND
                                   ? TQEX_EXPRESSION_OPCODE_AND
                                   : TQEX_EXPRESSION_OPCODE_OR;
            for (idx_t i = 0; i < conj.children.size(); ++i) {
                if (!CompileExpressionNode(*conj.children[i], scope_child,
                                           has_scope_side, scope_side,
                                           bound_ref_target, error)) {
                    return false;
                }
                if (i > 0) {
                    EmitBoolOp(op);
                }
            }
            return true;
        }
        case ExpressionClass::BOUND_COMPARISON: {
            const auto &cmp = expr.Cast<BoundComparisonExpression>();
            const bool left_const =
                cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT;
            const bool right_const =
                cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT;
            if (!left_const && right_const) {
                PersistentJoinSide side = PersistentJoinSide::PROBE;
                idx_t scan_index = 0;
                if (!ResolveColumnExpr(*cmp.left, scope_child, has_scope_side,
                                       scope_side, bound_ref_target, side,
                                       scan_index, error)) {
                    return false;
                }
                const auto &val = cmp.right->Cast<BoundConstantExpression>().value;
                return EmitColConstComparison(side, scan_index,
                                              cmp.GetExpressionType(), val,
                                              true, error);
            }
            if (left_const && !right_const) {
                PersistentJoinSide side = PersistentJoinSide::PROBE;
                idx_t scan_index = 0;
                if (!ResolveColumnExpr(*cmp.right, scope_child, has_scope_side,
                                       scope_side, bound_ref_target, side,
                                       scan_index, error)) {
                    return false;
                }
                const auto &val = cmp.left->Cast<BoundConstantExpression>().value;
                return EmitColConstComparison(
                    side, scan_index,
                    FlipJoinedComparisonType(cmp.GetExpressionType()), val,
                    true, error);
            }
            if (!left_const && !right_const) {
                PersistentJoinSide left_side = PersistentJoinSide::PROBE;
                idx_t left_scan = 0;
                PersistentJoinSide right_side = PersistentJoinSide::PROBE;
                idx_t right_scan = 0;
                if (!ResolveColumnExpr(*cmp.left, scope_child, has_scope_side,
                                       scope_side, bound_ref_target, left_side,
                                       left_scan, error) ||
                    !ResolveColumnExpr(*cmp.right, scope_child, has_scope_side,
                                       scope_side, bound_ref_target, right_side,
                                       right_scan, error)) {
                    return false;
                }
                const auto &left_type = ColumnType(left_side, left_scan);
                const auto &right_type = ColumnType(right_side, right_scan);
                int32_t expr_type = 0;
                int32_t opcode = 0;
                if (left_type != right_type ||
                    !TryMapJoinedFixedScalarType(left_type, expr_type) ||
                    !TryMapJoinedComparisonOpcode(cmp.GetExpressionType(), opcode)) {
                    error = "persistent joined column-to-column comparison is unsupported";
                    return false;
                }
                EmitValueColumn(left_side, left_scan, expr_type);
                EmitValueColumn(right_side, right_scan, expr_type);
                EmitBoolOp(opcode);
                return true;
            }
            error = "persistent joined constant-only comparison is unsupported";
            return false;
        }
        case ExpressionClass::BOUND_BETWEEN: {
            const auto &btw = expr.Cast<BoundBetweenExpression>();
            PersistentJoinSide side = PersistentJoinSide::PROBE;
            idx_t scan_index = 0;
            if (!ResolveColumnExpr(*btw.input, scope_child, has_scope_side,
                                   scope_side, bound_ref_target, side,
                                   scan_index, error)) {
                return false;
            }
            if (btw.lower->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                btw.upper->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                error = "persistent joined BETWEEN bounds must be constants";
                return false;
            }
            const auto lower_cmp = btw.lower_inclusive
                                       ? ExpressionType::COMPARE_GREATERTHANOREQUALTO
                                       : ExpressionType::COMPARE_GREATERTHAN;
            const auto upper_cmp = btw.upper_inclusive
                                       ? ExpressionType::COMPARE_LESSTHANOREQUALTO
                                       : ExpressionType::COMPARE_LESSTHAN;
            if (!EmitColConstComparison(
                    side, scan_index, lower_cmp,
                    btw.lower->Cast<BoundConstantExpression>().value, true, error) ||
                !EmitColConstComparison(
                    side, scan_index, upper_cmp,
                    btw.upper->Cast<BoundConstantExpression>().value, true, error)) {
                return false;
            }
            EmitBoolOp(TQEX_EXPRESSION_OPCODE_AND);
            return true;
        }
        case ExpressionClass::BOUND_OPERATOR: {
            const auto &op_expr = expr.Cast<BoundOperatorExpression>();
            const auto et = op_expr.GetExpressionType();
            if (et == ExpressionType::OPERATOR_NOT && op_expr.children.size() == 1) {
                if (!CompileExpressionNode(*op_expr.children[0], scope_child,
                                           has_scope_side, scope_side,
                                           bound_ref_target, error)) {
                    return false;
                }
                EmitBoolOp(TQEX_EXPRESSION_OPCODE_NOT);
                return true;
            }
            if ((et == ExpressionType::COMPARE_IN ||
                 et == ExpressionType::COMPARE_NOT_IN) &&
                op_expr.children.size() >= 2) {
                PersistentJoinSide side = PersistentJoinSide::PROBE;
                idx_t scan_index = 0;
                if (!ResolveColumnExpr(*op_expr.children[0], scope_child,
                                       has_scope_side, scope_side,
                                       bound_ref_target, side, scan_index, error)) {
                    return false;
                }
                for (idx_t i = 1; i < op_expr.children.size(); ++i) {
                    if (op_expr.children[i]->GetExpressionClass() !=
                        ExpressionClass::BOUND_CONSTANT) {
                        error = "persistent joined IN values must be constants";
                        return false;
                    }
                    const auto &val =
                        op_expr.children[i]->Cast<BoundConstantExpression>().value;
                    if (!EmitColConstComparison(side, scan_index,
                                                ExpressionType::COMPARE_EQUAL,
                                                val, true, error)) {
                        return false;
                    }
                    if (i > 1) {
                        EmitBoolOp(TQEX_EXPRESSION_OPCODE_OR);
                    }
                }
                if (et == ExpressionType::COMPARE_NOT_IN) {
                    EmitBoolOp(TQEX_EXPRESSION_OPCODE_NOT);
                }
                return true;
            }
            error = "persistent joined operator expression is unsupported";
            return false;
        }
        case ExpressionClass::BOUND_FUNCTION: {
            const auto &fn = expr.Cast<BoundFunctionExpression>();
            int32_t like_kind = 0;
            if (StringUtil::CIEquals(fn.function.name, "prefix")) {
                like_kind = TQEX_STRING_LIKE_PREFIX;
            } else if (StringUtil::CIEquals(fn.function.name, "suffix")) {
                like_kind = TQEX_STRING_LIKE_SUFFIX;
            } else if (StringUtil::CIEquals(fn.function.name, "contains")) {
                like_kind = TQEX_STRING_LIKE_CONTAINS;
            } else {
                error = "persistent joined predicate function is unsupported";
                return false;
            }
            if (fn.children.size() != 2 ||
                fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
                error = "persistent joined string function requires column and VARCHAR constant";
                return false;
            }
            PersistentJoinSide side = PersistentJoinSide::PROBE;
            idx_t scan_index = 0;
            if (!ResolveColumnExpr(*fn.children[0], scope_child, has_scope_side,
                                   scope_side, bound_ref_target, side,
                                   scan_index, error)) {
                return false;
            }
            if (ColumnType(side, scan_index).id() != LogicalTypeId::VARCHAR) {
                error = "persistent joined string function requires VARCHAR column";
                return false;
            }
            const auto &val = fn.children[1]->Cast<BoundConstantExpression>().value;
            if (val.IsNull() || val.type().id() != LogicalTypeId::VARCHAR) {
                error = "persistent joined string function requires non-null VARCHAR constant";
                return false;
            }
            EmitStringBool(side, scan_index, TQEX_STRING_PREDICATE_LIKE,
                           like_kind, 0, val.GetValue<string>());
            return true;
        }
        default:
            error = "persistent joined predicate contains an unsupported expression class";
            return false;
        }
    }

    const PersistentJoinEndpoints &endpoints;
    vector<ColRefTarget> value_inputs;
    vector<StringBoolEntry> string_bools;
    vector<tqex_expression_instruction> instructions;
    vector<idx_t> bool_col_instruction_positions;
    idx_t top_level_terms = 0;
};

bool CompileSideJoinFilters(const LogicalOperator *source,
                            const LogicalGet *get, PersistentJoinSide side,
                            JoinedPredicateCompiler &compiler, string &error) {
    // Compile unary LOGICAL_FILTER wrappers on this side.
    const LogicalOperator *current = source;
    while (current != get) {
        if (current->children.size() != 1) {
            error = "persistent native join side wrapper must be unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            const auto &filter = current->Cast<LogicalFilter>();
            const auto *scope_child = current->children[0].get();
            for (const auto &expr : filter.expressions) {
                if (!compiler.CompileTopLevelExpression(*expr, scope_child, true,
                                                        side, error)) {
                    return false;
                }
            }
        } else if (current->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            error = "persistent native join side contains an unsupported wrapper";
            return false;
        }
        current = current->children[0].get();
    }

    // Compile mandatory (non-optional) pushed table filters on the base scan.
    for (const auto &entry : get->table_filters.filters) {
        if (!entry.second ||
            entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
            continue;
        }
        const auto scan_index = FindScanColumn(*get, entry.first);
        if (!scan_index.IsValid()) {
            error = "persistent native join scan filter column is unavailable";
            return false;
        }
        if (!compiler.CompileTopLevelTableFilter(side, scan_index.GetIndex(),
                                                 *entry.second, error)) {
            return false;
        }
    }
    return true;
}

NativePlanCandidate LowerPersistentFilteredRevenueJoinAggregate(
    const LogicalOperator &root) {
    PersistentFilteredJoinShape shape;
    string error;
    if (!TryParsePersistentFilteredJoinShape(root, shape, error)) {
        return UnsupportedExpression(root, error, "PROJECTION/AGGREGATE/FILTER/JOIN");
    }
    if (!ValidateNativeJoinScan(*shape.endpoints.probe_get, error) ||
        !ValidateNativeJoinScan(*shape.endpoints.build_get, error)) {
        return Unsupported(*shape.join, error);
    }

    idx_t probe_key_index = 0;
    idx_t build_key_index = 0;
    int32_t key_scalar_type = TQEX_HASH_JOIN_SCALAR_INT64;
    if (!ResolveJoinEquiCondition(*shape.join, shape.endpoints, probe_key_index,
                                  build_key_index, key_scalar_type, error)) {
        return UnsupportedExpression(*shape.join, error);
    }

    if (!shape.aggregate->groups.empty() ||
        shape.aggregate->expressions.size() != 1 ||
        shape.aggregate->expressions[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE ||
        shape.projection->expressions.size() != 1 ||
        shape.projection->types.size() != 1) {
        return UnsupportedExpression(
            *shape.aggregate,
            "persistent native join requires one projected ungrouped aggregate");
    }
    auto &aggregate =
        shape.aggregate->expressions[0]->Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(aggregate.function.name, "sum_no_overflow")) ||
        aggregate.IsDistinct() || aggregate.filter || aggregate.order_bys ||
        aggregate.children.size() != 1) {
        return UnsupportedExpression(
            *shape.aggregate,
            "persistent native join requires one plain SUM aggregate");
    }
    auto &projected_expression = *shape.projection->expressions[0];
    if (projected_expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        projected_expression.return_type != aggregate.return_type ||
        shape.projection->types[0] != aggregate.return_type ||
        root.types.size() != 1 || root.types[0] != aggregate.return_type) {
        return UnsupportedExpression(
            *shape.projection,
            "persistent native join projection must be an exact uncast aggregate reference");
    }
    auto &projected_reference =
        projected_expression.Cast<BoundColumnRefExpression>();
    if (projected_reference.depth != 0 ||
        projected_reference.binding.table_index !=
            shape.aggregate->aggregate_index ||
        projected_reference.binding.column_index != 0) {
        return UnsupportedExpression(
            *shape.projection,
            "persistent native join projection must reference the exact aggregate output");
    }

    ParsedDecimalAffineProduct parsed_agg;
    if (!ParseJoinDecimalAffineProduct(*aggregate.children[0], shape.endpoints,
                                       aggregate.return_type, false, parsed_agg,
                                       error)) {
        return UnsupportedExpression(*shape.aggregate, error);
    }

    JoinedPredicateCompiler compiler(shape.endpoints);
    if (!CompileSideJoinFilters(shape.endpoints.probe_source,
                                shape.endpoints.probe_get,
                                PersistentJoinSide::PROBE, compiler, error)) {
        return UnsupportedExpression(*shape.endpoints.probe_source, error);
    }
    if (!CompileSideJoinFilters(shape.endpoints.build_source,
                                shape.endpoints.build_get,
                                PersistentJoinSide::BUILD, compiler, error)) {
        return UnsupportedExpression(*shape.endpoints.build_source, error);
    }
    for (const auto *post_expr : shape.post_join_filters) {
        if (!compiler.CompileTopLevelExpression(*post_expr, nullptr, false,
                                                PersistentJoinSide::PROBE,
                                                error)) {
            return UnsupportedExpression(*shape.aggregate, error);
        }
    }

    JoinedPayloadLayout layout;
    layout.Register(parsed_agg.lhs_side, parsed_agg.lhs_scan_index);
    layout.Register(parsed_agg.rhs_side, parsed_agg.rhs_scan_index);

    auto native_plan = make_uniq<NativePlan>();
    int32_t predicate_bool_index = -1;
    if (!compiler.FinalizeIntoPlan(*native_plan, layout, probe_key_index,
                                   build_key_index, predicate_bool_index,
                                   error)) {
        return UnsupportedExpression(*shape.aggregate, error);
    }

    parsed_agg.spec.lhs_input_index =
        layout.JoinedSlot(parsed_agg.lhs_side, parsed_agg.lhs_scan_index);
    parsed_agg.spec.rhs_input_index =
        layout.JoinedSlot(parsed_agg.rhs_side, parsed_agg.rhs_scan_index);
    parsed_agg.spec.predicate_bool_index = predicate_bool_index;

    native_plan->kind =
        NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE;
    native_plan->types = root.types;
    native_plan->runtime_input_count =
        NativeScanColumnCount(*shape.endpoints.probe_get);
    native_plan->join = make_uniq<NativeJoinSpec>();
    native_plan->join->kind = NativeJoinKind::INNER;
    native_plan->join->strategy = NativeJoinStrategy::PERSISTENT;
    native_plan->join->build_scan = CopyNativeJoinScan(*shape.endpoints.build_get);
    native_plan->join->probe_scan = CopyNativeJoinScan(*shape.endpoints.probe_get);
    native_plan->join->build_key_sources = {build_key_index};
    native_plan->join->probe_key_sources = {probe_key_index};
    native_plan->join->build_payload_sources = layout.build_sources;
    native_plan->join->probe_payload_sources = layout.probe_sources;
    native_plan->join->key_scalar_types = {key_scalar_type};
    native_plan->join->initial_build_capacity = 262144;
    native_plan->join->max_build_rows = 32LL * 1024LL * 1024LL;

    native_plan->joined_decimal_aggregates.push_back(std::move(parsed_agg.spec));
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "filtered inner-join decimal aggregate lowered to persistent native specs",
        "PROJECTION/AGGREGATE/FILTER/JOIN");
    return result;
}

} // namespace

NativePlanCandidate LowerJoinUngroupedAggregate(const LogicalOperator &root) {
    auto &aggregate = root.children[0]->Cast<LogicalAggregate>();
    const LogicalOperator *join_op =
        aggregate.children.size() == 1 ? aggregate.children[0].get() : nullptr;
    while (join_op && join_op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           join_op->children.size() == 1) {
        join_op = join_op->children[0].get();
    }
    if (aggregate.expressions.size() == 2 && join_op &&
        join_op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return LowerPromoRevenueJoinAggregate(root);
    }
    return LowerPersistentFilteredRevenueJoinAggregate(root);
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
