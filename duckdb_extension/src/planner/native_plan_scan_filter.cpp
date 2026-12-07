// SPDX-License-Identifier: Apache-2.0
// Scan filter pushdown, predicate clause compilation, and filtered/ordered scan lowering.
#include "planner/native_plan_internal.hpp"

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

// LogicalGet::table_filters is keyed by absolute table column id at optimizer
// hook time. A table scan executes its filters against positions in its own
// column_ids vector, so re-key the same predicates before handing them to the
// scan function. Keeping them on the scan lets DuckDB prune row groups and
// drop non-matching rows before TQEX materializes the projected columns.
// Below full scale the resident replay caches are both eligible and faster
// than re-scanning, and their keys deliberately exclude predicate constants.
// Only hand predicates back to the table scan once the table is large enough
// that a full rescan dominates; execution then also disables those caches.
constexpr idx_t NATIVE_FILTER_PUSHDOWN_MIN_ROWS = 10ULL * 1000ULL * 1000ULL;

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
struct NativeStorageContains {
    template <class L, class R, class O>
    __attribute__((target("avx2"))) static O Operation(L text, R needle) {
        const auto n = text.GetSize(), m = needle.GetSize();
        if (!m) return true;
        if (m > n) return false;
        const auto *p = text.GetData();
        const auto *q = needle.GetData();
        const auto count = n - m + 1;
        auto front = _mm256_set1_epi8(q[0]);
        auto back = _mm256_set1_epi8(q[m - 1]);
        idx_t i = 0;
        for (; i + 32 <= count; i += 32) {
            auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i));
            auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i + m - 1));
            auto candidates = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_and_si256(
                _mm256_cmpeq_epi8(a, front), _mm256_cmpeq_epi8(b, back))));
            while (candidates) {
                const auto offset = __builtin_ctz(candidates);
                if (std::memcmp(p + i + offset, q, m) == 0) return true;
                candidates &= candidates - 1;
            }
        }
        // The final load ends at the last possible start (or end) byte.
        // Overlapping starts were already rejected by the preceding block.
        if (i != count && count >= 16) {
            const auto start = std::min<idx_t>(i, count - 16);
            const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + start));
            const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + start + m - 1));
            auto candidates = static_cast<uint32_t>(_mm_movemask_epi8(_mm_and_si128(
                _mm_cmpeq_epi8(a, _mm256_castsi256_si128(front)),
                _mm_cmpeq_epi8(b, _mm256_castsi256_si128(back)))));
            candidates &= ~uint32_t(0) << (i - start);
            while (candidates) {
                const auto offset = __builtin_ctz(candidates);
                if (std::memcmp(p + start + offset, q, m) == 0) return true;
                candidates &= candidates - 1;
            }
            i = start + 16;
        }
        if (i == count) return false;
        return FindStrInStr(reinterpret_cast<const unsigned char *>(p + i), n - i,
                            reinterpret_cast<const unsigned char *>(q), m) != DConstants::INVALID_INDEX;
    }
};

struct NativeStorageContainsWide {
    template <class L, class R, class O>
    __attribute__((target("avx512bw"))) static O Operation(L text, R needle) {
        const auto n = text.GetSize(), m = needle.GetSize();
        if (!m) return true;
        if (m > n) return false;
        const auto *p = text.GetData();
        const auto *q = needle.GetData();
        const auto count = n - m + 1;
        const auto front = _mm512_set1_epi8(q[0]);
        const auto back = _mm512_set1_epi8(q[m - 1]);
        for (idx_t i = 0; i < count; i += 64) {
            const auto remaining = count - i;
            __m512i a, b;
            uint64_t valid;
            if (remaining >= 64) {
                a = _mm512_loadu_si512(p + i);
                b = _mm512_loadu_si512(p + i + m - 1);
                valid = ~uint64_t(0);
            } else {
                // Masked lanes must neither read outside the string nor
                // create false candidates for needles containing zero bytes.
                valid = (uint64_t(1) << remaining) - 1;
                a = _mm512_maskz_loadu_epi8(valid, p + i);
                b = _mm512_maskz_loadu_epi8(valid, p + i + m - 1);
            }
            auto candidates = valid & _mm512_cmpeq_epi8_mask(a, front) & _mm512_cmpeq_epi8_mask(b, back);
            while (candidates) {
                const auto offset = __builtin_ctzll(candidates);
                if (std::memcmp(p + i + offset, q, m) == 0) return true;
                candidates &= candidates - 1;
            }
        }
        return false;
    }
};

static void AccelerateStorageContains(TableFilter &filter, const LogicalType &type) {
    if (type != LogicalType::VARCHAR || !StringType::GetCollation(type).empty() ||
        filter.filter_type != TableFilterType::EXPRESSION_FILTER || !__builtin_cpu_supports("avx2")) return;
    auto *expression = filter.Cast<ExpressionFilter>().expr.get();
    if (!expression || expression->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return;
    auto &bound = expression->Cast<BoundFunctionExpression>();
    if (bound.function.name != "contains" || bound.bind_info || bound.children.size() != 2 ||
        bound.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF ||
        bound.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        bound.children[0]->return_type != LogicalType::VARCHAR ||
        bound.children[1]->return_type != LogicalType::VARCHAR ||
        !StringType::GetCollation(bound.children[0]->return_type).empty() ||
        !StringType::GetCollation(bound.children[1]->return_type).empty()) return;
    using Callback = void (*)(DataChunk &, ExpressionState &, Vector &);
    const auto builtin = GetStringContains();
    const auto registered = builtin.function.target<Callback>();
    const auto actual = bound.function.function.target<Callback>();
    if (!registered || !actual || *registered != *actual) return;
    const bool wide = __builtin_cpu_supports("avx512bw");
    if (wide) {
        bound.function.function = ScalarFunction::BinaryFunction<string_t, string_t, bool, NativeStorageContainsWide>;
    } else {
        bound.function.function = ScalarFunction::BinaryFunction<string_t, string_t, bool, NativeStorageContains>;
    }
    if (std::getenv("TQEX_BOUND_PROFILE")) std::fprintf(stderr, "window storage_contains=%s\n", wide ? "avx512bw" : "avx2");
}
#endif

} // namespace

unique_ptr<TableFilterSet> CopyNativeScanFilters(const LogicalGet &get, bool accelerate_contains) {
    auto filters = make_uniq<TableFilterSet>();
    if (get.function.name != "seq_scan" || !get.bind_data) {
        return filters;
    }
    auto &bind = get.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted ||
        bind.table.GetStorage().GetTotalRows() <
            NATIVE_FILTER_PUSHDOWN_MIN_ROWS) {
        return filters;
    }
    auto &column_ids = get.GetColumnIds();
    for (auto &entry : get.table_filters.filters) {
        optional_idx column_index;
        for (idx_t index = 0; index < column_ids.size(); index++) {
            if (column_ids[index].GetPrimaryIndex() == entry.first) {
                column_index = optional_idx(index);
                break;
            }
        }
        if (!column_index.IsValid()) {
            // Fail closed: leave the predicate with the native filter program
            // instead of handing a partially keyed set to the table scan.
            return make_uniq<TableFilterSet>();
        }
        auto copy = entry.second->Copy();
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (accelerate_contains)
            AccelerateStorageContains(*copy, NativeScanColumnType(get, column_index.GetIndex()));
#else
        (void)accelerate_contains;
#endif
        filters->filters.emplace(column_index.GetIndex(), std::move(copy));
    }
    return filters;
}

// A copied exact integer comparison is evaluated on every returned tuple by
// the storage scan. Optional hints and residual expressions are not proofs.
bool StorageOwnsGroupedComparison(const TableFilter &filter, const LogicalType &type) {
    if (!IsSignedFixedWidthInteger(type) && type.id() != LogicalTypeId::DATE) return false;
    if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &children = filter.Cast<ConjunctionAndFilter>().child_filters;
        for (const auto &child : children) {
            if (!StorageOwnsGroupedComparison(*child, type)) return false;
        }
        return !children.empty();
    }
    if (filter.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &comparison = filter.Cast<ConstantFilter>();
    int32_t kind;
    return !comparison.constant.IsNull() && comparison.constant.type() == type &&
           TryMapFilterComparison(comparison.comparison_type, kind);
}

bool NativeScanOwnsIntegerComparison(const NativeScanSpec &scan,
                                     idx_t scan_index,
                                     const TableFilter &filter) {
    if (!scan.table_filters || !scan.table_filters->filters.count(scan_index) ||
        filter.filter_type != TableFilterType::CONSTANT_COMPARISON) {
        return false;
    }
    const auto &comparison = filter.Cast<ConstantFilter>();
    int32_t kind;
    const auto &type = scan.output_types[scan_index];
    return IsSignedFixedWidthInteger(type) && !comparison.constant.IsNull() &&
           comparison.constant.type() == type &&
           TryMapFilterComparison(comparison.comparison_type, kind);
}

namespace {

idx_t FindOrAddFilterInput(NativePlan &plan, idx_t scan_index, int32_t scalar_type) {
    for (idx_t index = 0; index < plan.filter_input_indices.size(); index++) {
        if (plan.filter_input_indices[index] == scan_index) {
            return index;
        }
    }
    plan.filter_input_indices.push_back(scan_index);
    plan.filter_input_scalar_types.push_back(scalar_type);
    return plan.filter_input_indices.size() - 1;
}

} // namespace

int32_t FilterBatchScalarType(int32_t filter_scalar_type) {
    if (filter_scalar_type == TQEX_FILTER_SCALAR_DATE) {
        return TQEX_BATCH_SCALAR_INT32;
    }
    if (filter_scalar_type == TQEX_FILTER_SCALAR_TIMESTAMP) {
        return TQEX_BATCH_SCALAR_INT64;
    }
    return filter_scalar_type;
}

int32_t AppendNativeFilter(const TableFilter &filter, idx_t filter_column,
                           const LogicalType &column_type, NativePlan &plan,
                           string &error) {
    if (filter.filter_type == TableFilterType::OPTIONAL_FILTER) {
        // DuckDB uses these as dynamic scan-pruning hints (for example, TOP N
        // bounds). Skipping them cannot change query correctness.
        return NATIVE_FILTER_IGNORED;
    }
    int32_t scalar_type;
    if (!TryMapFilterScalarType(column_type, scalar_type)) {
        error = "native filter input type is not implemented: " + column_type.ToString() +
                " (" + filter.DebugToString() + ")";
        return -1;
    }
    const auto dense_column = NumericCast<int32_t>(
        FindOrAddFilterInput(plan, filter_column, FilterBatchScalarType(scalar_type)));
    NativeFilterClauseSpec clause;
    clause.column_index = dense_column;
    clause.scalar_type = scalar_type;
    switch (filter.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: {
        auto &constant_filter = filter.Cast<ConstantFilter>();
        clause.kind = TQEX_FILTER_CLAUSE_COMPARE;
        if (!TryMapFilterComparison(constant_filter.comparison_type, clause.compare_kind)) {
            error = "native filter comparison is not implemented";
            return -1;
        }
        clause.scalar_value = constant_filter.constant.DefaultCastAs(column_type);
        break;
    }
    case TableFilterType::IS_NULL:
        clause.kind = TQEX_FILTER_CLAUSE_IS_NULL;
        break;
    case TableFilterType::IS_NOT_NULL:
        clause.kind = TQEX_FILTER_CLAUSE_IS_NOT_NULL;
        break;
    case TableFilterType::EXPRESSION_FILTER: {
        // DuckDB's generic scan pushdown also wraps direct NULL tests in an
        // ExpressionFilter with one local BoundRef. Preserve the same native
        // validity-mask semantics as the specialized NULL filter variants.
        const auto &expression_filter = filter.Cast<ExpressionFilter>();
        if (!expression_filter.expr || expression_filter.expr->GetExpressionClass() !=
                ExpressionClass::BOUND_OPERATOR) {
            error = "native numeric expression filter requires a direct NULL check";
            return NATIVE_FILTER_ERROR;
        }
        const auto &expression = expression_filter.expr->Cast<BoundOperatorExpression>();
        const auto kind = expression.GetExpressionType();
        if ((kind != ExpressionType::OPERATOR_IS_NULL &&
             kind != ExpressionType::OPERATOR_IS_NOT_NULL) ||
            expression.children.size() != 1 ||
            expression.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF ||
            expression.children[0]->Cast<BoundReferenceExpression>().index != 0 ||
            expression.children[0]->return_type != column_type) {
            error = "native numeric expression NULL filter must reference its single scan column";
            return NATIVE_FILTER_ERROR;
        }
        clause.kind = kind == ExpressionType::OPERATOR_IS_NULL
                          ? TQEX_FILTER_CLAUSE_IS_NULL : TQEX_FILTER_CLAUSE_IS_NOT_NULL;
        break;
    }
    case TableFilterType::IN_FILTER: {
        auto &in_filter = filter.Cast<InFilter>();
        clause.kind = TQEX_FILTER_CLAUSE_IN;
        clause.in_values.reserve(in_filter.values.size());
        for (auto &value : in_filter.values) {
            clause.in_values.push_back(value.DefaultCastAs(column_type));
        }
        break;
    }
    case TableFilterType::CONJUNCTION_AND:
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionFilter *conjunction = nullptr;
        if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
            conjunction = &filter.Cast<ConjunctionAndFilter>();
        } else {
            conjunction = &filter.Cast<ConjunctionOrFilter>();
        }
        if (conjunction->child_filters.empty()) {
            error = "native filter conjunction is empty";
            return -1;
        }
        int32_t current = NATIVE_FILTER_IGNORED;
        for (idx_t child = 0; child < conjunction->child_filters.size(); child++) {
            const auto right = AppendNativeFilter(*conjunction->child_filters[child],
                                                  filter_column, column_type, plan, error);
            if (right == NATIVE_FILTER_ERROR) {
                return NATIVE_FILTER_ERROR;
            }
            if (right == NATIVE_FILTER_IGNORED) {
                if (filter.filter_type == TableFilterType::CONJUNCTION_OR) {
                    error = "native OR filter cannot contain an optional dynamic filter";
                    return NATIVE_FILTER_ERROR;
                }
                continue;
            }
            if (current == NATIVE_FILTER_IGNORED) {
                current = right;
                continue;
            }
            NativeFilterClauseSpec parent;
            parent.kind = filter.filter_type == TableFilterType::CONJUNCTION_AND
                              ? TQEX_FILTER_CLAUSE_AND
                              : TQEX_FILTER_CLAUSE_OR;
            parent.left_index = current;
            parent.right_index = right;
            plan.filter_clauses.push_back(std::move(parent));
            current = NumericCast<int32_t>(plan.filter_clauses.size() - 1);
        }
        return current;
    }
    default:
        error = "pushed filter kind is not implemented in LibTorch/ATen";
        return -1;
    }
    plan.filter_clauses.push_back(std::move(clause));
    return NumericCast<int32_t>(plan.filter_clauses.size() - 1);
}

namespace {

int32_t AppendNativeFilterParent(NativePlan &plan, int32_t kind,
                                 int32_t left, int32_t right,
                                 string &error) {
    if (left < 0 || right < 0) {
        error = "native residual filter parent is missing a child";
        return NATIVE_FILTER_ERROR;
    }
    if (plan.filter_clauses.size() >= NATIVE_GROUPED_FILTER_MAX_CLAUSES) {
        error = "native grouped residual filter exceeds the 64-clause safety cap";
        return NATIVE_FILTER_ERROR;
    }
    NativeFilterClauseSpec parent;
    parent.kind = kind;
    parent.left_index = left;
    parent.right_index = right;
    plan.filter_clauses.push_back(std::move(parent));
    return NumericCast<int32_t>(plan.filter_clauses.size() - 1);
}

} // namespace

bool ConjoinNativeFilterRoot(NativePlan &plan, int32_t next,
                             int32_t &root, string &error) {
    if (next < 0) {
        error = "native grouped residual filter produced no predicate";
        return false;
    }
    if (root < 0) {
        root = next;
        return true;
    }
    const auto parent = AppendNativeFilterParent(
        plan, TQEX_FILTER_CLAUSE_AND, root, next, error);
    if (parent == NATIVE_FILTER_ERROR) {
        return false;
    }
    root = parent;
    return true;
}

int32_t AppendNativeResidualFilter(const Expression &expression,
                                   const LogicalGet &get, NativePlan &plan,
                                   string &error) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        auto &conjunction = expression.Cast<BoundConjunctionExpression>();
        const auto expression_type = conjunction.GetExpressionType();
        if ((expression_type != ExpressionType::CONJUNCTION_AND &&
             expression_type != ExpressionType::CONJUNCTION_OR) ||
            conjunction.children.size() < 2) {
            error = "native residual filter only supports non-empty positive AND/OR predicates";
            return NATIVE_FILTER_ERROR;
        }
        const auto parent_kind = expression_type == ExpressionType::CONJUNCTION_AND
                                     ? TQEX_FILTER_CLAUSE_AND
                                     : TQEX_FILTER_CLAUSE_OR;
        int32_t current = NATIVE_FILTER_ERROR;
        for (auto &child : conjunction.children) {
            const auto next = AppendNativeResidualFilter(*child, get, plan, error);
            if (next == NATIVE_FILTER_ERROR) {
                return NATIVE_FILTER_ERROR;
            }
            if (current == NATIVE_FILTER_ERROR) {
                current = next;
                continue;
            }
            current = AppendNativeFilterParent(plan, parent_kind, current, next,
                                               error);
            if (current == NATIVE_FILTER_ERROR) {
                return NATIVE_FILTER_ERROR;
            }
        }
        return current;
    }

    if (expression.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        error = "native residual filter only supports direct column-to-constant comparisons and positive AND/OR";
        return NATIVE_FILTER_ERROR;
    }
    auto &comparison = expression.Cast<BoundComparisonExpression>();
    const Expression *column_expression = comparison.left.get();
    const Expression *constant_expression = comparison.right.get();
    bool reverse_comparison = false;
    if (column_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        constant_expression->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        if (comparison.right->GetExpressionClass() ==
                ExpressionClass::BOUND_COLUMN_REF &&
            comparison.left->GetExpressionClass() ==
                ExpressionClass::BOUND_CONSTANT) {
            column_expression = comparison.right.get();
            constant_expression = comparison.left.get();
            reverse_comparison = true;
        } else {
            error = "native residual comparison must have one direct scan column and one constant";
            return NATIVE_FILTER_ERROR;
        }
    }

    auto &column = column_expression->Cast<BoundColumnRefExpression>();
    idx_t scan_index = 0;
    if (!TryResolveGroupedScanBinding(get, column, get, scan_index, error)) {
        error = "native residual comparison column is outside the base scan: " +
                error;
        return NATIVE_FILTER_ERROR;
    }
    const auto &column_type = NativeScanColumnType(get, scan_index);
    if (column_type.id() == LogicalTypeId::FLOAT ||
        column_type.id() == LogicalTypeId::DOUBLE) {
        error = "native residual floating-point comparisons are fail-closed because DuckDB NaN ordering differs from ATen";
        return NATIVE_FILTER_ERROR;
    }
    int32_t scalar_type = 0;
    if (!TryMapFilterScalarType(column_type, scalar_type)) {
        error = "native residual comparison input type is not implemented: " +
                column_type.ToString();
        return NATIVE_FILTER_ERROR;
    }

    auto &constant = constant_expression->Cast<BoundConstantExpression>().value;
    if (constant.IsNull()) {
        error = "native residual comparison requires a non-null constant";
        return NATIVE_FILTER_ERROR;
    }
    int32_t compare_kind = 0;
    if (!TryMapFilterComparison(comparison.GetExpressionType(), compare_kind)) {
        error = "native residual comparison kind is not implemented";
        return NATIVE_FILTER_ERROR;
    }
    if (reverse_comparison) {
        switch (compare_kind) {
        case TQEX_FILTER_COMPARE_LT:
            compare_kind = TQEX_FILTER_COMPARE_GT;
            break;
        case TQEX_FILTER_COMPARE_LE:
            compare_kind = TQEX_FILTER_COMPARE_GE;
            break;
        case TQEX_FILTER_COMPARE_GT:
            compare_kind = TQEX_FILTER_COMPARE_LT;
            break;
        case TQEX_FILTER_COMPARE_GE:
            compare_kind = TQEX_FILTER_COMPARE_LE;
            break;
        default:
            break;
        }
    }
    if (plan.filter_clauses.size() >= NATIVE_GROUPED_FILTER_MAX_CLAUSES) {
        error = "native grouped residual filter exceeds the 64-clause safety cap";
        return NATIVE_FILTER_ERROR;
    }

    NativeFilterClauseSpec clause;
    clause.kind = TQEX_FILTER_CLAUSE_COMPARE;
    clause.column_index = NumericCast<int32_t>(FindOrAddFilterInput(
        plan, scan_index, FilterBatchScalarType(scalar_type)));
    clause.compare_kind = compare_kind;
    clause.scalar_type = scalar_type;
    try {
        clause.scalar_value = constant.DefaultCastAs(column_type);
    } catch (const std::exception &exception) {
        error = "native residual comparison constant cannot be cast to " +
                column_type.ToString() + ": " + exception.what();
        return NATIVE_FILTER_ERROR;
    }
    plan.filter_clauses.push_back(std::move(clause));
    return NumericCast<int32_t>(plan.filter_clauses.size() - 1);
}

int32_t FilterInt32Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_DATE) {
        return value.GetValue<date_t>().days;
    }
    return value.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>();
}

int64_t FilterInt64Value(const Value &value, int32_t scalar_type) {
    if (scalar_type == TQEX_FILTER_SCALAR_TIMESTAMP) {
        return value.GetValue<timestamp_t>().value;
    }
    if (value.type().id() == LogicalTypeId::DECIMAL &&
        value.type().InternalType() == PhysicalType::INT64) {
        return value.GetValueUnsafe<int64_t>();
    }
    return value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
}

vector<tqex_filter_clause> BuildFilterClauses(
    const vector<NativeFilterClauseSpec> &source_clauses,
    vector<FilterClauseStorage> &storage) {
    vector<tqex_filter_clause> clauses(source_clauses.size());
    storage.resize(source_clauses.size());
    for (idx_t index = 0; index < source_clauses.size(); index++) {
        const auto &source = source_clauses[index];
        auto &target = clauses[index];
        auto &values = storage[index];
        target.kind = source.kind;
        target.column_index = source.column_index;
        target.compare_kind = source.compare_kind;
        target.scalar_type = source.scalar_type;
        target.left_index = source.left_index;
        target.right_index = source.right_index;
        if (source.kind == TQEX_FILTER_CLAUSE_COMPARE) {
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                values.int32_value = FilterInt32Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int32_value;
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                values.int64_value = FilterInt64Value(source.scalar_value, source.scalar_type);
                target.scalar_value = &values.int64_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                values.float32_value = source.scalar_value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>();
                target.scalar_value = &values.float32_value;
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                values.float64_value = source.scalar_value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                target.scalar_value = &values.float64_value;
                break;
            default:
                throw InternalException("unsupported prepared native filter scalar type");
            }
        } else if (source.kind == TQEX_FILTER_CLAUSE_IN) {
            target.in_value_count = NumericCast<int64_t>(source.in_values.size());
            switch (source.scalar_type) {
            case TQEX_FILTER_SCALAR_INT32:
            case TQEX_FILTER_SCALAR_DATE:
                for (auto &value : source.in_values) {
                    values.int32_values.push_back(FilterInt32Value(value, source.scalar_type));
                }
                target.in_values = values.int32_values.data();
                break;
            case TQEX_FILTER_SCALAR_INT64:
            case TQEX_FILTER_SCALAR_TIMESTAMP:
                for (auto &value : source.in_values) {
                    values.int64_values.push_back(FilterInt64Value(value, source.scalar_type));
                }
                target.in_values = values.int64_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT32:
                for (auto &value : source.in_values) {
                    values.float32_values.push_back(
                        value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>());
                }
                target.in_values = values.float32_values.data();
                break;
            case TQEX_FILTER_SCALAR_FLOAT64:
                for (auto &value : source.in_values) {
                    values.float64_values.push_back(
                        value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>());
                }
                target.in_values = values.float64_values.data();
                break;
            default:
                throw InternalException("unsupported prepared native IN scalar type");
            }
        }
    }
    return clauses;
}

vector<tqex_filter_clause> BuildFilterClauses(
    const NativePlan &plan, vector<FilterClauseStorage> &storage) {
    return BuildFilterClauses(plan.filter_clauses, storage);
}

NativePlanCandidate LowerExpressionGet(const LogicalOperator &root) {
    auto &get = root.children[0]->Cast<LogicalExpressionGet>();
    if (get.expressions.size() != 1 || root.expressions.empty()) {
        return Unsupported(get, "native foundation supports one-row expression data only");
    }
    auto &source_row = get.expressions[0];
    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::CONSTANT_ROW;
    native_plan->types = root.types;
    native_plan->values.reserve(root.expressions.size());
    for (idx_t output_index = 0; output_index < root.expressions.size(); output_index++) {
        auto &output = *root.expressions[output_index];
        if (output.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return Unsupported(root, "expression-data projection is not an identity column reference");
        }
        auto &reference = output.Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 || reference.binding.table_index != get.table_index ||
            reference.binding.column_index >= source_row.size()) {
            return Unsupported(root, "expression-data projection binding is outside the source row");
        }
        auto &source = *source_row[reference.binding.column_index];
        if (source.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return Unsupported(get, "expression-data source contains a non-constant value");
        }
        native_plan->values.push_back(source.Cast<BoundConstantExpression>().value);
    }
    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                          "complete one-row expression data lowered",
                                          "PROJECTION/EXPRESSION_GET");
    return result;
}

NativePlanCandidate LowerFilteredScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION || root.children.size() != 1) {
        return Unsupported(root, "native filtered scan requires a projection over one scan");
    }

    auto *get_node = root.children[0].get();
    const LogicalFilter *residual_filter = nullptr;
    if (get_node->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (get_node->children.size() != 1 || get_node->expressions.empty()) {
            return Unsupported(*get_node, "native filtered scan requires a unary non-empty residual filter");
        }
        residual_filter = &get_node->Cast<LogicalFilter>();
        get_node = get_node->children[0].get();
    }
    if (get_node->type != LogicalOperatorType::LOGICAL_GET) {
        return Unsupported(*get_node, "native filtered scan requires a sequential scan child");
    }
    auto &get = get_node->Cast<LogicalGet>();
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        return Unsupported(get,
                           "native filtered scan requires a base-table sequential scan without dynamic filters or sampling");
    }
    if (get.table_filters.filters.empty() && !residual_filter) {
        return Unsupported(get, "native filtered scan requires pushed or residual filters");
    }
    if (root.types.size() != root.expressions.size()) {
        return Unsupported(root, "native filtered scan output arity differs from its projection");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::FILTERED_SCAN;
    native_plan->types = root.types;
    native_plan->runtime_input_count = NativeScanColumnCount(get);
    native_plan->filtered_output_sources.reserve(root.expressions.size());

    for (idx_t output_index = 0; output_index < root.expressions.size(); output_index++) {
        auto &output = *root.expressions[output_index];
        if (output.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(root,
                                         "native filtered scan output is not a direct scan column reference",
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        auto &reference = output.Cast<BoundColumnRefExpression>();
        idx_t scan_index = 0;
        string binding_error;
        if (!TryResolveGroupedScanBinding(
                *root.children[0], reference, get, scan_index, binding_error)) {
            return UnsupportedExpression(root,
                                         "native filtered scan output reference is outside the scan: " + binding_error,
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        if (root.types[output_index] != NativeScanColumnType(get, scan_index)) {
            return UnsupportedExpression(root,
                                         "native filtered scan output type does not match the scan column",
                                         "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        native_plan->filtered_output_sources.push_back(scan_index);
    }

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->table_filters = CopyNativeScanFilters(get);

    NativePlan filtered_filter_plan;
    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "PROJECTION/GET/table_filter");
            return result;
        }
        if (NativeScanOwnsIntegerComparison(*scan, scan_index.GetIndex(), *entry.second)) {
            continue;
        }
        string filter_error;
        if (NativeScanColumnType(get, scan_index.GetIndex()).id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          filtered_filter_plan, filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "PROJECTION/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            NativeScanColumnType(get, scan_index.GetIndex()), filtered_filter_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "PROJECTION/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            filtered_filter_plan.filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(filtered_filter_plan.filter_clauses.size() - 1);
        }
    }
    if (residual_filter) {
        // DuckDB may retain IN as mandatory OR comparisons above a scan with
        // an optional IN hint. Preserve that residual as well as pushed ranges.
        for (idx_t index = 0; index < residual_filter->expressions.size(); ++index) {
            string filter_error;
            const auto next = AppendNativeResidualFilter(
                *residual_filter->expressions[index], get, filtered_filter_plan, filter_error);
            if (next == NATIVE_FILTER_ERROR ||
                !ConjoinNativeFilterRoot(filtered_filter_plan, next, filter_root, filter_error)) {
                return UnsupportedExpression(
                    *residual_filter, filter_error,
                    "PROJECTION/FILTER/expression[" + std::to_string(index) + "]");
            }
        }
        if (filtered_filter_plan.filter_clauses.size() > NATIVE_GROUPED_FILTER_MAX_CLAUSES) {
            return UnsupportedExpression(
                *residual_filter, "native residual filter exceeds the 64-clause safety cap",
                "PROJECTION/FILTER");
        }
    }
    filtered_filter_plan.filter_root_index = filter_root;

    native_plan->scan = std::move(scan);
    native_plan->filter_clauses = std::move(filtered_filter_plan.filter_clauses);
    native_plan->filter_input_indices = std::move(filtered_filter_plan.filter_input_indices);
    native_plan->filter_input_scalar_types =
        std::move(filtered_filter_plan.filter_input_scalar_types);
    native_plan->filter_root_index = filtered_filter_plan.filter_root_index;
    native_plan->string_filters = std::move(filtered_filter_plan.string_filters);
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, get);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                          "complete filtered scan lowered for native ATen execution",
                                          "PROJECTION/GET");
    return result;
}

bool TryParseOrderedFilteredScanShape(const LogicalOperator &root, OrderedFilteredScanShape &shape,
                                      string &error) {
    const LogicalOperator *current = &root;

    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires a unary projection root";
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }

    if (current->type == LogicalOperatorType::LOGICAL_LIMIT) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires a unary limit wrapper";
            return false;
        }
        auto &limit = current->Cast<LogicalLimit>();
        if (!TryExtractConstantLimit(limit.limit_val, shape.limit, error, "LIMIT")) {
            return false;
        }
        if (limit.offset_val.Type() == LimitNodeType::UNSET) {
            shape.offset = 0;
        } else if (!TryExtractConstantLimit(limit.offset_val, shape.offset, error, "OFFSET")) {
            return false;
        }
        shape.limit_wrapper_limit = shape.limit;
        shape.limit_wrapper_offset = shape.offset;
        shape.has_limit_wrapper = true;
        current = current->children[0].get();
    }

    if (current->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires an ORDER BY root or child";
            return false;
        }
        shape.orders = &current->Cast<LogicalOrder>().orders;
    } else if (current->type == LogicalOperatorType::LOGICAL_TOP_N) {
        if (current->children.size() != 1) {
            error = "native ordered filtered scan requires a unary top-n node";
            return false;
        }
        auto &top_n = current->Cast<LogicalTopN>();
        shape.orders = &top_n.orders;
        if (shape.has_limit_wrapper &&
            (shape.limit_wrapper_limit != NumericCast<int64_t>(top_n.limit) ||
             shape.limit_wrapper_offset != NumericCast<int64_t>(top_n.offset))) {
            error = "native ordered filtered scan limit wrapper must match TOP N";
            return false;
        }
        shape.limit = NumericCast<int64_t>(top_n.limit);
        shape.offset = NumericCast<int64_t>(top_n.offset);
    } else {
        error = "native ordered filtered scan requires an ORDER BY or TOP N root";
        return false;
    }

    if (shape.limit < 0) {
        error = "native ordered filtered scan requires an explicit LIMIT";
        return false;
    }
    if (shape.offset < 0 || shape.offset > NATIVE_ORDERED_MAX_WINDOW ||
        shape.limit > NATIVE_ORDERED_MAX_WINDOW - shape.offset) {
        error = "native ordered filtered scan LIMIT plus OFFSET exceeds the 100000-row safety cap";
        return false;
    }

    if (shape.orders->empty() || shape.orders->size() > 2) {
        error = "native ordered filtered scan currently supports one or two sort keys";
        return false;
    }

    for (idx_t order_index = 0; order_index < shape.orders->size(); order_index++) {
        const auto &order_spec = (*shape.orders)[order_index];
        if (order_spec.type != OrderType::ASCENDING &&
            order_spec.type != OrderType::DESCENDING) {
            error = "native ordered filtered scan requires resolved ASC or DESC ordering";
            return false;
        }
        const auto *order_expression = StripInternalIntegralWrappers(order_spec.expression.get());
        if (!order_expression || order_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            error = "native ordered filtered scan sort key must be a column reference";
            return false;
        }
    }

    const auto *source = current->children[0].get();
    while (source->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           source->children.size() == 1) {
        const auto &projection = source->Cast<LogicalProjection>();
        const auto child_bindings =
            const_cast<LogicalOperator &>(*source->children[0]).GetColumnBindings();
        if (projection.expressions.size() != child_bindings.size()) {
            error = "native ordered projection must preserve its child arity";
            return false;
        }
        vector<idx_t> next_sources;
        vector<bool> seen(child_bindings.size(), false);
        for (const auto &projected : projection.expressions) {
            const auto *expression = StripInternalIntegralWrappers(projected.get());
            if (!expression || expression->GetExpressionClass() !=
                                   ExpressionClass::BOUND_COLUMN_REF) {
                error = "native ordered projection requires direct column references";
                return false;
            }
            const auto &reference = expression->Cast<BoundColumnRefExpression>();
            optional_idx child_source;
            for (idx_t index = 0; index < child_bindings.size(); ++index) {
                if (reference.depth == 0 && reference.binding == child_bindings[index]) {
                    child_source = index;
                    break;
                }
            }
            if (!child_source.IsValid() || seen[child_source.GetIndex()]) {
                error = "native ordered projection requires a one-to-one column permutation";
                return false;
            }
            seen[child_source.GetIndex()] = true;
            next_sources.push_back(child_source.GetIndex());
        }
        if (!shape.order_projection) {
            shape.order_projection = &projection;
            shape.projection_sources = std::move(next_sources);
        } else {
            for (auto &index : shape.projection_sources) {
                if (index >= next_sources.size()) {
                    error = "native ordered projection composition is outside its child";
                    return false;
                }
                index = next_sources[index];
            }
        }
        source = source->children[0].get();
    }
    if (!shape.order_projection) {
        error = "native ordered filtered scan requires a projection chain below ORDER BY";
        return false;
    }
    if (source->type != LogicalOperatorType::LOGICAL_GET) {
        error = "native ordered filtered scan requires a sequential scan child";
        return false;
    }

    auto &get = source->Cast<LogicalGet>();
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        error = "native ordered filtered scan requires a base-table sequential scan without dynamic filters or sampling";
        return false;
    }
    shape.get = &get;
    const auto scan_bindings = const_cast<LogicalGet &>(get).GetColumnBindings();
    for (auto &index : shape.projection_sources) {
        if (index >= scan_bindings.size() ||
            scan_bindings[index].table_index != get.table_index ||
            scan_bindings[index].column_index >= NativeScanColumnCount(get)) {
            error = "native ordered projection cannot map its source to the stored scan";
            return false;
        }
        // GET can expose a projection_ids subset. Bindings name the original
        // scan slot, whereas the composed projection names its visible ordinal.
        index = scan_bindings[index].column_index;
    }
    return true;
}

NativePlanCandidate LowerOrderedFilteredScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    OrderedFilteredScanShape shape;
    string error;
    if (!TryParseOrderedFilteredScanShape(root, shape, error)) {
        if (error == "native ordered filtered scan requires an explicit LIMIT") {
            return UnsupportedExpression(root, error, "ORDER_BY");
        }
        return Unsupported(root, error);
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::ORDERED_FILTERED_SCAN;
    native_plan->types = root.types;
    native_plan->runtime_input_count = NativeScanColumnCount(*shape.get);
    native_plan->ordered_limit = shape.limit;
    native_plan->ordered_offset = shape.offset;
    native_plan->ordered_limit_from_wrapper = shape.has_limit_wrapper;

    if (shape.outer_projection) {
        const auto &projected_bindings =
            const_cast<LogicalOperator &>(*shape.outer_projection->children[0]).GetColumnBindings();
        native_plan->ordered_output_sources.reserve(shape.outer_projection->expressions.size());
        for (idx_t output_index = 0; output_index < shape.outer_projection->expressions.size();
             output_index++) {
            auto &output = *shape.outer_projection->expressions[output_index];
            const auto *output_expression = StripInternalIntegralWrappers(&output);
            if (!output_expression ||
                output_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                return UnsupportedExpression(root,
                                             "native ordered filtered scan output is not an identity reference",
                                             "PROJECTION/expression[" + std::to_string(output_index) + "]");
            }
            auto &reference = output_expression->Cast<BoundColumnRefExpression>();
            if (reference.depth != 0 || reference.binding.column_index >= projected_bindings.size()) {
                return UnsupportedExpression(root,
                                             "native ordered filtered scan output reference is outside the projection",
                                             "PROJECTION/expression[" + std::to_string(output_index) + "]");
            }
            const auto &expected = projected_bindings[reference.binding.column_index];
            if (reference.binding.table_index != expected.table_index ||
                reference.binding.column_index != expected.column_index) {
                return UnsupportedExpression(root,
                                             "native ordered filtered scan output reference is outside the projection",
                                             "PROJECTION/expression[" + std::to_string(output_index) + "]");
            }
            if (reference.binding.column_index >= shape.projection_sources.size()) {
                return UnsupportedExpression(root,
                    "native ordered output is outside its scan projection mapping",
                    "PROJECTION/expression[" + std::to_string(output_index) + "]");
            }
            native_plan->ordered_output_sources.push_back(
                shape.projection_sources[reference.binding.column_index]);
        }
    } else {
        native_plan->ordered_output_sources.reserve(native_plan->types.size());
        for (idx_t output_index = 0; output_index < native_plan->types.size(); output_index++) {
            if (output_index >= shape.projection_sources.size()) {
                return UnsupportedExpression(root,
                    "native ordered output is outside its scan projection mapping", "ORDER_BY");
            }
            native_plan->ordered_output_sources.push_back(shape.projection_sources[output_index]);
        }
    }

    native_plan->ordered_sort_keys.reserve(shape.orders->size());
    for (idx_t order_index = 0; order_index < shape.orders->size(); order_index++) {
        const auto &order_spec = (*shape.orders)[order_index];
        const auto *order_expression = StripInternalIntegralWrappers(order_spec.expression.get());
        auto &reference = order_expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 ||
            reference.binding.table_index != shape.order_projection->table_index ||
            reference.binding.column_index >= shape.projection_sources.size()) {
            return UnsupportedExpression(
                root, "native ordered filtered scan sort key is outside the projection",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        NativeOrderedSortKeySpec key_spec;
        key_spec.source_index = shape.projection_sources[reference.binding.column_index];
        key_spec.type = NativeScanColumnType(*shape.get, key_spec.source_index);
        string key_collation;
        if (key_spec.type.id() == LogicalTypeId::VARCHAR &&
            !TryNormalizeBinaryVarcharCollation(key_spec.type,
                                                key_collation)) {
            return UnsupportedExpression(
                root,
                "native ordered VARCHAR sort keys require binary collation",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        key_spec.order_type = order_spec.type == OrderType::DESCENDING ? 1 : 0;
        key_spec.null_order = order_spec.null_order == OrderByNullType::NULLS_FIRST ? 1 : 0;
        native_plan->ordered_sort_keys.push_back(std::move(key_spec));
    }

    int32_t filter_root = -1;
    for (auto &entry : shape.get->table_filters.filters) {
        auto scan_index = FindScanColumn(*shape.get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(*shape.get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "ORDER_BY/PROJECTION/GET/table_filter");
            return result;
        }
        const auto &column_type = NativeScanColumnType(*shape.get, scan_index.GetIndex());
        string filter_error;
        if (column_type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "ORDER_BY/PROJECTION/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(*entry.second, scan_index.GetIndex(),
                                             column_type, *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "ORDER_BY/PROJECTION/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            native_plan->filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(native_plan->filter_clauses.size() - 1);
        }
    }
    native_plan->filter_root_index = filter_root;

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = shape.get->function;
    scan->bind_data = shape.get->bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(*shape.get);
    scan->column_ids = shape.get->GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = CopyNativeScanFilters(*shape.get);
    native_plan->scan = std::move(scan);
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, *shape.get);
    for (const auto &key : native_plan->ordered_sort_keys) {
        if (key.type.id() == LogicalTypeId::VARCHAR) {
            (void)AddPrimaryScanVarcharDictionaryRequest(
                *native_plan, *shape.get, key.source_index);
        }
    }
    const auto persistent_output_candidate =
        native_plan->ordered_output_sources.size() == 1 &&
        native_plan->types.size() == 1 &&
        native_plan->types[0].id() == LogicalTypeId::VARCHAR &&
        native_plan->ordered_sort_keys.size() >= 1 &&
        native_plan->ordered_sort_keys.size() <= 2 &&
        native_plan->ordered_limit > 0 && native_plan->ordered_offset >= 0 &&
        native_plan->ordered_offset <=
            static_cast<int64_t>(TQEX_ROW_TOPN_MAX_WINDOW) &&
        native_plan->ordered_limit <=
            static_cast<int64_t>(TQEX_ROW_TOPN_MAX_WINDOW) -
                native_plan->ordered_offset;
    if (persistent_output_candidate) {
        (void)AddPrimaryScanVarcharDictionaryRequest(
            *native_plan, *shape.get,
            native_plan->ordered_output_sources[0]);
    }
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "ordered filtered scan is wired to the native executor",
        "ORDER_BY/PROJECTION/GET");
    return result;
}

namespace {

const Expression *StripLateMaterializationWrapper(const Expression *expression) {
    while (expression && expression->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &function = expression->Cast<BoundFunctionExpression>();
        const bool integral_wrapper = IsStrictInternalIntegralWrapper(function);
        const bool string_wrapper = IsStrictInternalStringWrapper(function);
        if (!integral_wrapper && !string_wrapper) {
            break;
        }
        expression = function.children[0].get();
    }
    return expression;
}

bool SameLateMaterializedColumn(const ColumnIndex &left, const ColumnIndex &right) {
    if (left.GetPrimaryIndex() != right.GetPrimaryIndex() ||
        left.ChildIndexCount() != right.ChildIndexCount()) {
        return false;
    }
    for (idx_t child = 0; child < left.ChildIndexCount(); child++) {
        if (!SameLateMaterializedColumn(left.GetChildIndex(child),
                                        right.GetChildIndex(child))) {
            return false;
        }
    }
    return true;
}

bool ResolveLateMaterializedScanColumn(
    const Expression &source_expression,
    const vector<const LogicalProjection *> &projections,
    const LogicalGet &get, idx_t &scan_index, string &error) {
    const Expression *expression = &source_expression;
    for (idx_t depth = 0; depth <= projections.size(); depth++) {
        expression = StripLateMaterializationWrapper(expression);
        if (!expression ||
            expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            error = "late-materialized expression is not a direct column reference";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0) {
            error = "late-materialized expression has a correlated column reference";
            return false;
        }
        if (reference.binding.table_index == get.table_index) {
            if (reference.binding.column_index >= NativeScanColumnCount(get)) {
                error = "late-materialized scan binding is out of range";
                return false;
            }
            scan_index = reference.binding.column_index;
            return true;
        }

        const LogicalProjection *projection = nullptr;
        for (auto candidate : projections) {
            if (candidate->table_index == reference.binding.table_index) {
                projection = candidate;
                break;
            }
        }
        if (!projection || reference.binding.column_index >= projection->expressions.size()) {
            error = "late-materialized column binding does not resolve through its projection chain";
            return false;
        }
        expression = projection->expressions[reference.binding.column_index].get();
    }
    error = "late-materialized projection chain contains a binding cycle";
    return false;
}

} // namespace

bool LooksLikeLateMaterializedOrderedScan(const LogicalOperator &root) {
    const LogicalOperator *current = &root;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        return false;
    }
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return false;
    }
    auto &join = current->Cast<LogicalComparisonJoin>();
    return join.join_type == JoinType::SEMI && join.children.size() == 2 &&
           join.children[1]->type == LogicalOperatorType::LOGICAL_TOP_N;
}

NativePlanCandidate LowerLateMaterializedOrderedScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    const LogicalProjection *output_projection = nullptr;
    const LogicalOperator *order_source = &root;
    vector<const LogicalProjection *> output_projections;
    while (order_source->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (order_source->children.size() != 1) {
            return Unsupported(*order_source, "native late-materialized output projection must be unary");
        }
        const auto *projection = &order_source->Cast<LogicalProjection>();
        if (!output_projection) output_projection = projection;
        output_projections.push_back(projection);
        order_source = order_source->children[0].get();
    }
    auto &outer_order = order_source->Cast<LogicalOrder>();
    vector<const LogicalProjection *> left_projections;
    const LogicalOperator *left_source = outer_order.children[0].get();
    while (left_source->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (left_source->children.size() != 1) {
            return Unsupported(*left_source,
                               "native late-materialized projection must be unary");
        }
        left_projections.push_back(&left_source->Cast<LogicalProjection>());
        left_source = left_source->children[0].get();
    }
    if (left_projections.empty() ||
        left_source->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return Unsupported(root,
                           "native late-materialized ordered scan shape is not canonical");
    }
    if (!output_projection) {
        output_projection = left_projections.front();
    }
    // Optimizer compression can add decompression projections above ORDER BY.
    // Resolve their bindings through the same strict, source-preserving wrapper
    // checks used for the projections below it; no arbitrary expression is admitted.
    left_projections.insert(left_projections.end(), output_projections.begin(), output_projections.end());
    auto &join = left_source->Cast<LogicalComparisonJoin>();
    if (outer_order.orders.size() != 1 ||
        (outer_order.orders[0].type != OrderType::ASCENDING &&
         outer_order.orders[0].type != OrderType::DESCENDING) ||
        join.join_type != JoinType::SEMI || join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.children.size() != 2 ||
        join.children[0]->type != LogicalOperatorType::LOGICAL_GET ||
        join.children[1]->type != LogicalOperatorType::LOGICAL_TOP_N) {
        return Unsupported(join,
                           "native late-materialized ordered scan requires a rowid SEMI join");
    }
    auto &left_get = join.children[0]->Cast<LogicalGet>();
    auto &top_n = join.children[1]->Cast<LogicalTopN>();
    if (top_n.children.size() != 1 || top_n.orders.size() != 1 ||
        top_n.orders[0].type != outer_order.orders[0].type ||
        top_n.orders[0].null_order != outer_order.orders[0].null_order ||
        top_n.limit > STANDARD_VECTOR_SIZE ||
        top_n.offset > NATIVE_ORDERED_MAX_WINDOW ||
        top_n.limit > NATIVE_ORDERED_MAX_WINDOW - top_n.offset) {
        return Unsupported(top_n,
                           "native late-materialized TOP_N exceeds the one-chunk output or safety limit");
    }

    vector<const LogicalProjection *> right_projections;
    const LogicalOperator *right_source = top_n.children[0].get();
    while (right_source->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (right_source->children.size() != 1) {
            return Unsupported(*right_source,
                               "native late-materialized TOP_N projection must be unary");
        }
        right_projections.push_back(&right_source->Cast<LogicalProjection>());
        right_source = right_source->children[0].get();
    }
    if (right_projections.empty() || right_source->type != LogicalOperatorType::LOGICAL_GET) {
        return Unsupported(top_n,
                           "native late-materialized TOP_N requires a projection over one scan");
    }
    auto &right_get = right_source->Cast<LogicalGet>();
    auto left_table = left_get.GetTable();
    auto right_table = right_get.GetTable();
    if (!left_table || !right_table || left_table.get() != right_table.get() ||
        !left_table->IsDuckTable() || left_get.function.name != "seq_scan" ||
        right_get.function.name != "seq_scan" || !left_get.function.function ||
        !right_get.function.function || !left_get.bind_data || !right_get.bind_data ||
        left_get.extra_info.sample_options || right_get.extra_info.sample_options ||
        !left_get.extra_info.file_filters.empty() ||
        !right_get.extra_info.file_filters.empty() ||
        !left_get.table_filters.filters.empty()) {
        return Unsupported(join,
                           "native late materialization requires two unmodified scans of one DuckDB table");
    }

    auto find_rowid = [](const LogicalGet &get) {
        for (idx_t index = 0; index < get.GetColumnIds().size(); index++) {
            if (get.GetColumnIds()[index].IsRowIdColumn()) {
                return optional_idx(index);
            }
        }
        return optional_idx();
    };
    const auto left_rowid = find_rowid(left_get);
    const auto right_rowid = find_rowid(right_get);
    if (!left_rowid.IsValid() || !right_rowid.IsValid()) {
        return Unsupported(join,
                           "native late-materialized scans must expose rowid");
    }

    string error;
    idx_t joined_left = 0;
    idx_t joined_right = 0;
    const vector<const LogicalProjection *> no_projections;
    if (!ResolveLateMaterializedScanColumn(*join.conditions[0].left, no_projections,
                                          left_get, joined_left, error) ||
        !ResolveLateMaterializedScanColumn(*join.conditions[0].right, right_projections,
                                          right_get, joined_right, error) ||
        joined_left != left_rowid.GetIndex() ||
        joined_right != right_rowid.GetIndex()) {
        return UnsupportedExpression(
            join, error.empty() ? "native late-materialized SEMI join must compare rowids"
                                : error,
            "PROJECTION/ORDER_BY/PROJECTION/SEMI_JOIN/condition");
    }

    idx_t left_sort_index = 0;
    idx_t right_sort_index = 0;
    if (!ResolveLateMaterializedScanColumn(*outer_order.orders[0].expression,
                                          left_projections, left_get,
                                          left_sort_index, error) ||
        !ResolveLateMaterializedScanColumn(*top_n.orders[0].expression,
                                          right_projections, right_get,
                                          right_sort_index, error) ||
        !SameLateMaterializedColumn(left_get.GetColumnIds()[left_sort_index],
                                    right_get.GetColumnIds()[right_sort_index]) ||
        NativeScanColumnType(left_get, left_sort_index) !=
            NativeScanColumnType(right_get, right_sort_index)) {
        return UnsupportedExpression(
            top_n, error.empty() ? "late-materialized outer and inner sort keys differ"
                                 : error,
            "PROJECTION/ORDER_BY/SEMI_JOIN/TOP_N/ordering[0]");
    }
    int32_t ignored_sort_scalar_type = 0;
    if (!TryMapSortScalarType(NativeScanColumnType(right_get, right_sort_index),
                              ignored_sort_scalar_type)) {
        return UnsupportedExpression(top_n,
                                     "native late-materialized sort key type is unsupported",
                                     "TOP_N/ordering[0]");
    }

    vector<bool> required_right_columns(NativeScanColumnCount(right_get), false);
    idx_t required_right_column_count = 0;
    auto require_right_column = [&](idx_t source_index) {
        if (!required_right_columns[source_index]) {
            required_right_columns[source_index] = true;
            required_right_column_count++;
        }
    };
    require_right_column(right_sort_index);
    require_right_column(right_rowid.GetIndex());
    for (auto &entry : right_get.table_filters.filters) {
        auto scan_index = FindScanColumn(right_get, entry.first);
        if (!scan_index.IsValid()) {
            return Unsupported(right_get,
                               "late-materialized filter column is outside the scan");
        }
        require_right_column(scan_index.GetIndex());
    }
    for (idx_t left = 0; left < NativeScanColumnCount(right_get); left++) {
        for (idx_t right = left + 1; right < NativeScanColumnCount(right_get); right++) {
            if (SameLateMaterializedColumn(right_get.GetColumnIds()[left],
                                           right_get.GetColumnIds()[right])) {
                return UnsupportedExpression(
                    right_get,
                    "native late-materialized narrow scan exposes a duplicate column",
                    "TOP_N/PROJECTION/GET");
            }
        }
    }
    if (required_right_column_count != NativeScanColumnCount(right_get)) {
        return UnsupportedExpression(
            right_get,
            "native late-materialized narrow scan exposes an unused column",
            "TOP_N/PROJECTION/GET");
    }

    vector<LogicalType> output_types;
    output_types.reserve(output_projection->expressions.size());
    for (auto &expression : output_projection->expressions) {
        output_types.push_back(expression->return_type);
    }
    vector<idx_t> fetch_output_sources;
    fetch_output_sources.reserve(output_projection->expressions.size());
    for (idx_t output_index = 0; output_index < output_projection->expressions.size();
         output_index++) {
        idx_t source_index = 0;
        if (!ResolveLateMaterializedScanColumn(
                *output_projection->expressions[output_index], left_projections,
                left_get, source_index, error)) {
            return UnsupportedExpression(
                root, error,
                "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        const auto &column_id = left_get.GetColumnIds()[source_index];
        if (column_id.IsVirtualColumn() ||
            left_table->GetColumn(column_id.ToLogical()).Generated() ||
            output_types[output_index] != NativeScanColumnType(left_get, source_index)) {
            return UnsupportedExpression(
                root, "late-materialized output does not match its stored base column",
                "PROJECTION/expression[" + std::to_string(output_index) + "]");
        }
        fetch_output_sources.push_back(source_index);
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::ORDERED_FILTERED_SCAN;
    native_plan->types = std::move(output_types);
    native_plan->runtime_input_count = NativeScanColumnCount(right_get);
    native_plan->ordered_limit = NumericCast<int64_t>(top_n.limit);
    native_plan->ordered_offset = NumericCast<int64_t>(top_n.offset);
    native_plan->ordered_output_sources = {right_rowid.GetIndex()};
    native_plan->ordered_late_materialized = true;
    NativeOrderedSortKeySpec sort_key;
    sort_key.source_index = right_sort_index;
    sort_key.type = NativeScanColumnType(right_get, right_sort_index);
    sort_key.order_type = top_n.orders[0].type == OrderType::DESCENDING ? 1 : 0;
    sort_key.null_order =
        top_n.orders[0].null_order == OrderByNullType::NULLS_FIRST ? 1 : 0;
    native_plan->ordered_sort_keys.push_back(std::move(sort_key));

    int32_t filter_root = -1;
    for (auto &entry : right_get.table_filters.filters) {
        auto scan_index = FindScanColumn(right_get, entry.first);
        if (!scan_index.IsValid()) {
            return Unsupported(right_get,
                               "late-materialized filter column is outside the scan");
        }
        const auto &column_type = NativeScanColumnType(right_get, scan_index.GetIndex());
        string filter_error;
        if (column_type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                return UnsupportedExpression(right_get, filter_error,
                                             "TOP_N/PROJECTION/GET/string_filter");
            }
            continue;
        }
        const auto next = AppendNativeFilter(*entry.second, scan_index.GetIndex(), column_type,
                                             *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            return UnsupportedExpression(right_get, filter_error,
                                         "TOP_N/PROJECTION/GET/table_filter");
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            native_plan->filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(native_plan->filter_clauses.size() - 1);
        }
    }
    native_plan->filter_root_index = filter_root;
    if (native_plan->string_filters.empty() && native_plan->filter_clauses.empty()) {
        return Unsupported(right_get,
                           "native late-materialized ordered scan requires a pushed filter");
    }

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = right_get.function;
    scan->bind_data = right_get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(right_get);
    scan->column_ids = right_get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = CopyNativeScanFilters(right_get, true);
    native_plan->scan = std::move(scan);
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, right_get);

    auto fetch_scan = make_uniq<NativeScanSpec>();
    fetch_scan->function = left_get.function;
    fetch_scan->bind_data = left_get.bind_data->Copy();
    fetch_scan->output_types = NativeScanOutputTypes(left_get);
    fetch_scan->column_ids = left_get.GetColumnIds();
    fetch_scan->projection_ids.clear();
    fetch_scan->table_filters = make_uniq<TableFilterSet>();
    native_plan->ordered_fetch_scan = std::move(fetch_scan);
    native_plan->ordered_fetch_output_sources = std::move(fetch_output_sources);
    bool resident_varchar_output = false;
    if (native_plan->types.size() == 1 && native_plan->types[0].id() == LogicalTypeId::VARCHAR &&
        native_plan->ordered_limit > 0 && native_plan->ordered_offset >= 0 &&
        native_plan->ordered_offset <= static_cast<int64_t>(TQEX_ROW_TOPN_MAX_WINDOW) &&
        native_plan->ordered_limit <= static_cast<int64_t>(TQEX_ROW_TOPN_MAX_WINDOW) - native_plan->ordered_offset) {
        const auto left_source = native_plan->ordered_fetch_output_sources[0];
        const auto &left_column = left_get.GetColumnIds()[left_source];
        for (idx_t right_source = 0; right_source < NativeScanColumnCount(right_get); ++right_source) {
            if (!SameLateMaterializedColumn(left_column, right_get.GetColumnIds()[right_source]) ||
                NativeScanColumnType(right_get, right_source) != native_plan->types[0]) continue;
            // The same-table/ROWID proof above already establishes identical
            // source rows. Reuse a VARCHAR payload present in the narrow scan
            // instead of fetching it again through the late-output scan.
            const auto previous_requests = native_plan->varchar_dictionary_requests.size();
            if (!AddPrimaryScanVarcharDictionaryRequest(*native_plan, right_get, right_source)) break;
            native_plan->ordered_output_sources = {right_source};
            native_plan->ordered_late_materialized = false;
            if (CanUseOrderedPersistentTopNPlan(*native_plan)) {
                native_plan->ordered_fetch_scan.reset();
                native_plan->ordered_fetch_output_sources.clear();
                resident_varchar_output = true;
            } else {
                native_plan->ordered_output_sources = {right_rowid.GetIndex()};
                native_plan->ordered_late_materialized = true;
                native_plan->varchar_dictionary_requests.resize(previous_requests);
            }
            break;
        }
    }
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        resident_varchar_output
            ? "proven rowid TOP_N reuses its existing resident VARCHAR payload"
            : "late-materialized rowid TOP_N uses resident ATen and selected-row storage fetch",
        "PROJECTION/ORDER_BY/PROJECTION/SEMI_JOIN/TOP_N/GET");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
