// SPDX-License-Identifier: Apache-2.0
// Modular resident GPU leaf multi-aggregate & Top-N subtree matcher.
// Inspects standard DuckDB post-optimizer logical operators and fixed-width column types;
// schema-agnostic, strict -std=c++11, pure native dependency.
#include "planner/subtree_multi_agg_internal.hpp"
#include "abi/native_backend.hpp"
#include "abi/ops_dispatch.hpp"
#include "plan/func_alias_canonical.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#include "tenzza_execution_mode.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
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
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

namespace duckdb {
namespace tenzza {

namespace subtree_multi_agg_detail {

namespace {

bool IsTruthyEnvValue(const char *raw) {
    if (!raw || raw[0] == '\0') {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const string lowered = StringUtil::Lower(string(raw));
    return lowered == "true" || lowered == "yes" || lowered == "on";
}

} // namespace

bool SubtreeMultiAggPushdownEnabled() {
    const char *env = std::getenv("TENZZA_GPU_SUBTREE_PUSHDOWN");
    if (env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    const char *store_env = std::getenv("TENZZA_GPU_COLUMN_STORE");
    if (store_env && store_env[0] == '0' && store_env[1] == '\0') {
        return false;
    }
    return true;
}

uint64_t SubtreeMultiAggMinRows() {
    const char *env = std::getenv("TENZZA_GPU_SUBTREE_MIN_ROWS");
    if (!env || env[0] == '\0' || env[0] < '0' || env[0] > '9') {
        return 100000ULL;
    }
    char *end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0') {
        return 100000ULL;
    }
    return static_cast<uint64_t>(parsed);
}

bool SubtreeMultiAggForceCpuFallback() {
    if (IsTruthyEnvValue(std::getenv("FORCE_CPU_FALLBACK"))) {
        return true;
    }
    return IsTruthyEnvValue(std::getenv("TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK"));
}

bool DeviceAllowsGpu0(ClientContext &context) {
    const string dev = NormalizeTenzzaDevice(GetTenzzaDevice(context));
    return dev == "auto" || dev == "gpu" || dev == "cuda:0" || dev == "gpu:0";
}

const TenzzaColumnStoreAPI *ResolveSubtreeGpuStore() {
    try {
        const auto *api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (!api || !api->has_col || !api->upload_fixed || !HasAggResFixedMultiApi()) {
            return nullptr;
        }
        return api;
    } catch (...) {
        return nullptr;
    }
}

} // namespace subtree_multi_agg_detail

namespace {

using namespace subtree_multi_agg_detail;

// ============================================================================
// 1. Linear Chain Column Resolver ([LOGICAL_GET -> (FILTER | PROJECTION)*])
// ============================================================================

struct BaseColumnInfo {
    uint32_t storage_oid;
    LogicalType logical_type;

    BaseColumnInfo() : storage_oid(0) {}
};

// Strictly confined to a linear [GET -> (FILTER | PROJECTION)*] chain.
// Any depth > 0, virtual/rowid/empty column, or foreign table_index fails closed.
struct SubtreeChainResolver {
    const LogicalGet &get;
    DuckTableEntry &table;
    const vector<const LogicalOperator *> &layers; // layers[0] == &get

    SubtreeChainResolver(const LogicalGet &get_p, DuckTableEntry &table_p,
                         const vector<const LogicalOperator *> &layers_p)
        : get(get_p), table(table_p), layers(layers_p) {}

    bool ResolveLogicalColumn(idx_t primary_col, BaseColumnInfo &out) const {
        if (primary_col >= get.returned_types.size()) {
            return false;
        }
        const auto &col_def = table.GetColumn(LogicalIndex(primary_col));
        const auto &col_type = col_def.GetType();
        if (!IsSupportedFixedColumnType(col_type.id())) {
            return false;
        }
        out.storage_oid = static_cast<uint32_t>(col_def.StorageOid());
        out.logical_type = col_type;
        return true;
    }

    bool ResolveColumnRef(const BoundColumnRefExpression &ref, size_t layer_idx,
                          const Expression *&next_expr, size_t &next_layer,
                          BaseColumnInfo &leaf_out, bool &is_leaf) const {
        if (ref.depth != 0) {
            return false;
        }
        if (layer_idx == 0) {
            if (ref.binding.table_index != get.table_index) {
                return false;
            }
            const auto &col_ids = get.GetColumnIds();
            if (ref.binding.column_index >= col_ids.size()) {
                return false;
            }
            const auto &cid = col_ids[ref.binding.column_index];
            if (cid.IsRowIdColumn() || cid.IsVirtualColumn() || cid.IsEmptyColumn()) {
                return false;
            }
            if (!ResolveLogicalColumn(cid.GetPrimaryIndex(), leaf_out)) {
                return false;
            }
            is_leaf = true;
            return true;
        }
        const LogicalOperator *layer = layers[layer_idx];
        if (layer->type == LogicalOperatorType::LOGICAL_FILTER) {
            auto bindings = const_cast<LogicalOperator *>(layer)->GetColumnBindings();
            bool visible = false;
            for (size_t i = 0; i < bindings.size(); ++i) {
                if (bindings[i] == ref.binding) {
                    visible = true;
                    break;
                }
            }
            if (!visible) {
                return false;
            }
            return ResolveColumnRef(ref, layer_idx - 1, next_expr, next_layer, leaf_out, is_leaf);
        }
        if (layer->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            const auto &proj = layer->Cast<LogicalProjection>();
            if (ref.binding.table_index != proj.table_index ||
                ref.binding.column_index >= proj.expressions.size()) {
                return false;
            }
            next_expr = proj.expressions[ref.binding.column_index].get();
            next_layer = layer_idx - 1;
            is_leaf = false;
            return next_expr != nullptr;
        }
        return false;
    }
};

// ============================================================================
// 2. Scalar Type, Cast, Compression & Constant Helpers
// ============================================================================

bool IsIntegralCompressFnName(const string &name, LogicalTypeId &out_type) {
    if (name == "__internal_compress_integral_utinyint") {
        out_type = LogicalTypeId::UTINYINT;
        return true;
    }
    if (name == "__internal_compress_integral_usmallint") {
        out_type = LogicalTypeId::USMALLINT;
        return true;
    }
    if (name == "__internal_compress_integral_uinteger") {
        out_type = LogicalTypeId::UINTEGER;
        return true;
    }
    if (name == "__internal_compress_integral_ubigint") {
        out_type = LogicalTypeId::UBIGINT;
        return true;
    }
    return false;
}

bool IsIntegralDecompressFnName(const string &name) {
    return name == "__internal_decompress_integral_smallint" ||
           name == "__internal_decompress_integral_integer" ||
           name == "__internal_decompress_integral_bigint" ||
           name == "__internal_decompress_integral_hugeint" ||
           name == "__internal_decompress_integral_usmallint" ||
           name == "__internal_decompress_integral_uinteger" ||
           name == "__internal_decompress_integral_ubigint" ||
           name == "__internal_decompress_integral_uhugeint";
}

bool IsStringCompressFnName(const string &name, LogicalTypeId &out_type) {
    if (name == "__internal_compress_string_utinyint") {
        out_type = LogicalTypeId::UTINYINT;
        return true;
    }
    if (name == "__internal_compress_string_usmallint") {
        out_type = LogicalTypeId::USMALLINT;
        return true;
    }
    if (name == "__internal_compress_string_uinteger") {
        out_type = LogicalTypeId::UINTEGER;
        return true;
    }
    if (name == "__internal_compress_string_ubigint") {
        out_type = LogicalTypeId::UBIGINT;
        return true;
    }
    if (name == "__internal_compress_string_hugeint") {
        out_type = LogicalTypeId::HUGEINT;
        return true;
    }
    return false;
}

bool TryExtractInt64FromValue(const Value &v, int64_t &out) {
    if (v.IsNull()) {
        return false;
    }
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = static_cast<int64_t>(v.GetValue<int8_t>()); return true;
    case LogicalTypeId::SMALLINT: out = static_cast<int64_t>(v.GetValue<int16_t>()); return true;
    case LogicalTypeId::INTEGER: out = static_cast<int64_t>(v.GetValue<int32_t>()); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::UTINYINT: out = static_cast<int64_t>(v.GetValue<uint8_t>()); return true;
    case LogicalTypeId::USMALLINT: out = static_cast<int64_t>(v.GetValue<uint16_t>()); return true;
    case LogicalTypeId::UINTEGER: out = static_cast<int64_t>(v.GetValue<uint32_t>()); return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t uv = v.GetValue<uint64_t>();
        if (uv > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(uv);
        return true;
    }
    case LogicalTypeId::HUGEINT: {
        const hugeint_t hv = v.GetValue<hugeint_t>();
        int64_t narrow = 0;
        if (!Hugeint::TryCast<int64_t>(hv, narrow)) {
            return false;
        }
        out = narrow;
        return true;
    }
    case LogicalTypeId::UHUGEINT: {
        const uhugeint_t hv = v.GetValue<uhugeint_t>();
        if (hv.upper != 0ULL ||
            hv.lower > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(hv.lower);
        return true;
    }
    default:
        return false;
    }
}

bool TryExtractConstantForColumn(const Value &v, const LogicalType &col_type, int64_t &out) {
    if (v.IsNull()) {
        return false;
    }
    if (col_type.id() == LogicalTypeId::DATE) {
        if (v.type().id() != LogicalTypeId::DATE) {
            return false;
        }
        out = static_cast<int64_t>(v.GetValue<date_t>().days);
        return true;
    }
    if (col_type.id() == LogicalTypeId::TIMESTAMP ||
        col_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        if (v.type().id() != col_type.id()) {
            return false;
        }
        out = BigIntValue::Get(v);
        return true;
    }
    if (IsSupportedFixedIntegralType(col_type.id())) {
        return TryExtractInt64FromValue(v, out);
    }
    return false;
}

bool TryEvalScalarConstant(ClientContext &ctx, const Expression &expr, Value &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        out = expr.Cast<BoundConstantExpression>().value.Copy();
        return true;
    }
    if (!expr.IsFoldable()) {
        return false;
    }
    try {
        return ExpressionExecutor::TryEvaluateScalar(ctx, expr, out);
    } catch (...) {
        return false;
    }
}

bool TryUnwrapIntegralCompress(const Expression &expr, const Expression *&inner_out,
                               int64_t &min_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    LogicalTypeId comp_type;
    if (!IsIntegralCompressFnName(CanonicalFuncName(fn), comp_type) || fn.children.size() != 2 ||
        fn.return_type.id() != comp_type ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &cval = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (!TryExtractConstantForColumn(cval, fn.children[0]->return_type, min_out)) {
        return false;
    }
    inner_out = fn.children[0].get();
    return inner_out != nullptr;
}

bool IsUtcTimezone(ClientContext &ctx) {
    Value tz;
    if (!ctx.TryGetCurrentSetting("TimeZone", tz) || tz.IsNull()) {
        return false;
    }
    const string s = StringUtil::Upper(tz.ToString());
    return s == "UTC" || s == "ETC/UTC" || s == "GMT" || s == "ETC/GMT";
}

// ============================================================================
// 3. Expression, Filter, Key & Aggregate Resolvers
// ============================================================================

bool TryResolveDirectFixedColumn(const SubtreeChainResolver &resolver,
                                 const Expression &expr, size_t layer_idx,
                                 bool allow_widening_cast,
                                 bool allow_integral_compress,
                                 BaseColumnInfo &out_col,
                                 bool &out_compressed, int64_t &out_compress_min) {
    const Expression *cur = &expr;
    size_t cur_layer = layer_idx;
    out_compressed = false;
    out_compress_min = 0;

    for (int depth = 0; depth < 32 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, out_col, is_leaf)) {
                return false;
            }
            if (is_leaf) {
                return true;
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }
        if (allow_widening_cast && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child ||
                !IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                return false;
            }
            cur = cast.child.get();
            continue;
        }
        if (allow_integral_compress && !out_compressed) {
            const Expression *inner = nullptr;
            int64_t min_v = 0;
            if (TryUnwrapIntegralCompress(*cur, inner, min_v)) {
                out_compressed = true;
                out_compress_min = min_v;
                cur = inner;
                continue;
            }
        }
        return false;
    }
    return false;
}

bool TryResolveTemporalTransform(ClientContext &ctx, const SubtreeChainResolver &resolver,
                                 const Expression &expr, size_t layer_idx,
                                 BaseColumnInfo &out_col, int32_t &out_transform) {
    const Expression *cur = &expr;
    size_t cur_layer = layer_idx;

    for (int depth = 0; depth < 32 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            BaseColumnInfo ignored;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, ignored, is_leaf)) {
                return false;
            }
            if (is_leaf) {
                return false;
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child || !cast.return_type.IsIntegral() ||
                !cast.child->return_type.IsIntegral() ||
                !IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                return false;
            }
            cur = cast.child.get();
            continue;
        }
        if (cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return false;
        }
        const auto &fn = cur->Cast<BoundFunctionExpression>();
        const string fname = CanonicalFuncName(fn);

        string part;
        const Expression *arg = nullptr;
        if (fn.children.size() == 1 &&
            (fname == "hour" || fname == "minute" || fname == "day" ||
             fname == "dayofmonth" || fname == "month" || fname == "year")) {
            part = (fname == "dayofmonth") ? "day" : fname;
            arg = fn.children[0].get();
        } else if (fn.children.size() == 2 && (fname == "date_part" || fname == "extract")) {
            Value pv;
            if (!TryEvalScalarConstant(ctx, *fn.children[0], pv) || pv.IsNull() ||
                pv.type().id() != LogicalTypeId::VARCHAR) {
                return false;
            }
            part = StringUtil::Lower(StringValue::Get(pv));
            if (part == "dayofmonth") {
                part = "day";
            }
            arg = fn.children[1].get();
        } else {
            return false;
        }

        if (!arg) {
            return false;
        }
        bool comp = false;
        int64_t comp_min = 0;
        if (!TryResolveDirectFixedColumn(resolver, *arg, cur_layer, false, false,
                                         out_col, comp, comp_min)) {
            return false;
        }
        if (part == "hour" || part == "minute") {
            if (out_col.logical_type.id() != LogicalTypeId::TIMESTAMP &&
                !(out_col.logical_type.id() == LogicalTypeId::TIMESTAMP_TZ && IsUtcTimezone(ctx))) {
                return false;
            }
            out_transform = (part == "hour") ? TENZZA_MA_KEY_TS_HOUR : TENZZA_MA_KEY_TS_MINUTE;
            return true;
        }
        if (part == "day" || part == "month" || part == "year") {
            if (out_col.logical_type.id() != LogicalTypeId::DATE) {
                return false;
            }
            if (part == "day") {
                out_transform = TENZZA_MA_KEY_DATE_DAY;
            } else if (part == "month") {
                out_transform = TENZZA_MA_KEY_DATE_MONTH;
            } else {
                out_transform = TENZZA_MA_KEY_DATE_YEAR;
            }
            return true;
        }
        return false;
    }
    return false;
}

bool MapComparisonToPredOp(ExpressionType et, int32_t &pred_op) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL: pred_op = TENZZA_MA_PRED_EQ; return true;
    case ExpressionType::COMPARE_NOTEQUAL: pred_op = TENZZA_MA_PRED_NE; return true;
    case ExpressionType::COMPARE_LESSTHAN: pred_op = TENZZA_MA_PRED_LT; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: pred_op = TENZZA_MA_PRED_LE; return true;
    case ExpressionType::COMPARE_GREATERTHAN: pred_op = TENZZA_MA_PRED_GT; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: pred_op = TENZZA_MA_PRED_GE; return true;
    default: return false;
    }
}

bool MapPredOpToCondKeyTransform(int32_t pred_op, int32_t &key_tr) {
    switch (pred_op) {
    case TENZZA_MA_PRED_NE: key_tr = TENZZA_MA_KEY_COND_NE; return true;
    case TENZZA_MA_PRED_EQ: key_tr = TENZZA_MA_KEY_COND_EQ; return true;
    case TENZZA_MA_PRED_GT: key_tr = TENZZA_MA_KEY_COND_GT; return true;
    case TENZZA_MA_PRED_GE: key_tr = TENZZA_MA_KEY_COND_GE; return true;
    case TENZZA_MA_PRED_LT: key_tr = TENZZA_MA_KEY_COND_LT; return true;
    case TENZZA_MA_PRED_LE: key_tr = TENZZA_MA_KEY_COND_LE; return true;
    default: return false;
    }
}

bool TryResolveFilterTargetCol(const SubtreeChainResolver *resolver,
                               const BaseColumnInfo *expr_filter_col,
                               const Expression &expr, size_t layer_idx,
                               bool allow_cast_for_expr_filter,
                               BaseColumnInfo &out_col) {
    if (expr_filter_col) {
        const Expression *p = &expr;
        if (allow_cast_for_expr_filter) {
            while (p && p->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                const auto &cast = p->Cast<BoundCastExpression>();
                if (cast.try_cast || !cast.child ||
                    !IsLosslessWideningIntCast(cast.child->return_type.id(),
                                               cast.return_type.id())) {
                    return false;
                }
                p = cast.child.get();
            }
        }
        if (p && p->GetExpressionClass() == ExpressionClass::BOUND_REF &&
            p->Cast<BoundReferenceExpression>().index == 0) {
            out_col = *expr_filter_col;
            return true;
        }
        return false;
    }
    bool comp = false;
    int64_t comp_min = 0;
    return resolver && TryResolveDirectFixedColumn(*resolver, expr, layer_idx, true, false,
                                                   out_col, comp, comp_min);
}

// Match `fixed_col <op> const` or `const <op> fixed_col` (optional single bound_ref for ExpressionFilter)
bool TryMatchFixedComparison(ClientContext &ctx, const SubtreeChainResolver *resolver,
                             const BaseColumnInfo *expr_filter_col,
                             const Expression &expr, size_t layer_idx,
                             BaseColumnInfo &out_col, int32_t &out_pred_op, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        return false;
    }
    const auto &cmp = expr.Cast<BoundComparisonExpression>();
    auto cmp_type = cmp.GetExpressionType();
    int32_t dummy_op = 0;
    if (!MapComparisonToPredOp(cmp_type, dummy_op)) {
        return false;
    }

    Value cval;
    if (TryResolveFilterTargetCol(resolver, expr_filter_col, *cmp.left, layer_idx, true, out_col) &&
        TryEvalScalarConstant(ctx, *cmp.right, cval)) {
        if (!MapComparisonToPredOp(cmp_type, out_pred_op)) {
            return false;
        }
        return TryExtractConstantForColumn(cval, out_col.logical_type, out_val);
    }
    if (TryResolveFilterTargetCol(resolver, expr_filter_col, *cmp.right, layer_idx, true,
                                  out_col) &&
        TryEvalScalarConstant(ctx, *cmp.left, cval)) {
        cmp_type = FlipComparisonExpression(cmp_type);
        if (!MapComparisonToPredOp(cmp_type, out_pred_op)) {
            return false;
        }
        return TryExtractConstantForColumn(cval, out_col.logical_type, out_val);
    }
    return false;
}

bool AppendFilterItem(vector<TenzzaResAggFilter> &filters,
                      vector<LogicalType> &filter_types,
                      const BaseColumnInfo &col, int32_t pred_op, int64_t val) {
    if (static_cast<int32_t>(filters.size()) >= TENZZA_RES_MULTI_AGG_MAX_FILTERS) {
        return false;
    }
    TenzzaResAggFilter f;
    std::memset(&f, 0, sizeof(f));
    f.col_id = col.storage_oid;
    f.pred_op = pred_op;
    f.val = val;
    filters.push_back(f);
    filter_types.push_back(col.logical_type);
    return true;
}

bool ExtractExpressionFilterPredicates(ClientContext &ctx,
                                       const SubtreeChainResolver *resolver,
                                       const BaseColumnInfo *expr_filter_col,
                                       const Expression &expr, size_t layer_idx,
                                       vector<TenzzaResAggFilter> &filters,
                                       vector<LogicalType> &filter_types) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        if (expr.GetExpressionType() != ExpressionType::CONJUNCTION_AND) {
            return false;
        }
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (!conj.children[i] ||
                !ExtractExpressionFilterPredicates(ctx, resolver, expr_filter_col,
                                                   *conj.children[i], layer_idx,
                                                   filters, filter_types)) {
                return false;
            }
        }
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        BaseColumnInfo col;
        int32_t op = 0;
        int64_t val = 0;
        if (!TryMatchFixedComparison(ctx, resolver, expr_filter_col, expr, layer_idx,
                                     col, op, val)) {
            return false;
        }
        return AppendFilterItem(filters, filter_types, col, op, val);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
        const auto &btw = expr.Cast<BoundBetweenExpression>();
        BaseColumnInfo col;
        if (!btw.input || !btw.lower || !btw.upper ||
            !TryResolveFilterTargetCol(resolver, expr_filter_col, *btw.input, layer_idx, false,
                                       col)) {
            return false;
        }
        Value vlo;
        Value vhi;
        int64_t ilo = 0;
        int64_t ihi = 0;
        if (!TryEvalScalarConstant(ctx, *btw.lower, vlo) ||
            !TryEvalScalarConstant(ctx, *btw.upper, vhi) ||
            !TryExtractConstantForColumn(vlo, col.logical_type, ilo) ||
            !TryExtractConstantForColumn(vhi, col.logical_type, ihi)) {
            return false;
        }
        const int32_t lo_op = btw.lower_inclusive ? TENZZA_MA_PRED_GE : TENZZA_MA_PRED_GT;
        const int32_t hi_op = btw.upper_inclusive ? TENZZA_MA_PRED_LE : TENZZA_MA_PRED_LT;
        return AppendFilterItem(filters, filter_types, col, lo_op, ilo) &&
               AppendFilterItem(filters, filter_types, col, hi_op, ihi);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if ((op.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
             op.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1 && op.children[0]) {
            BaseColumnInfo col;
            if (!TryResolveFilterTargetCol(resolver, expr_filter_col, *op.children[0], layer_idx,
                                           false, col)) {
                return false;
            }
            const int32_t pred_op = (op.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL)
                                        ? TENZZA_MA_PRED_IS_NULL
                                        : TENZZA_MA_PRED_IS_NOT_NULL;
            return AppendFilterItem(filters, filter_types, col, pred_op, 0LL);
        }
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN &&
            op.children.size() == 2 && op.children[0] && op.children[1]) {
            BaseColumnInfo col;
            Value cval;
            int64_t ival = 0;
            if (!TryResolveFilterTargetCol(resolver, expr_filter_col, *op.children[0], layer_idx,
                                           false, col) ||
                !TryEvalScalarConstant(ctx, *op.children[1], cval) ||
                !TryExtractConstantForColumn(cval, col.logical_type, ival)) {
                return false;
            }
            return AppendFilterItem(filters, filter_types, col, TENZZA_MA_PRED_EQ, ival);
        }
    }
    return false;
}

bool ExtractTableFilterPredicates(ClientContext &ctx, const BaseColumnInfo &col,
                                  const TableFilter &tf,
                                  vector<TenzzaResAggFilter> &filters,
                                  vector<LogicalType> &filter_types) {
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        if (!opt.child_filter) {
            return true;
        }
        // Snapshot current filter count: skipping an unrepresentable optional filter
        // (e.g. dynamic join pushdown or >8 filters) preserves exact query semantics.
        const size_t saved = filters.size();
        if (!ExtractTableFilterPredicates(ctx, col, *opt.child_filter, filters, filter_types)) {
            filters.resize(saved);
            filter_types.resize(saved);
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) {
                continue;
            }
            if (!ExtractTableFilterPredicates(ctx, col, *conj.child_filters[i],
                                              filters, filter_types)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cf = tf.Cast<ConstantFilter>();
        int32_t pred_op = 0;
        int64_t val = 0;
        if (!MapComparisonToPredOp(cf.comparison_type, pred_op) ||
            !TryExtractConstantForColumn(cf.constant, col.logical_type, val)) {
            return false;
        }
        return AppendFilterItem(filters, filter_types, col, pred_op, val);
    }
    case TableFilterType::IS_NULL:
        return AppendFilterItem(filters, filter_types, col, TENZZA_MA_PRED_IS_NULL, 0LL);
    case TableFilterType::IS_NOT_NULL:
        return AppendFilterItem(filters, filter_types, col, TENZZA_MA_PRED_IS_NOT_NULL, 0LL);
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        if (inf.values.size() != 1) {
            return false;
        }
        int64_t val = 0;
        if (!TryExtractConstantForColumn(inf.values[0], col.logical_type, val)) {
            return false;
        }
        return AppendFilterItem(filters, filter_types, col, TENZZA_MA_PRED_EQ, val);
    }
    case TableFilterType::EXPRESSION_FILTER: {
        const auto &ef = tf.Cast<ExpressionFilter>();
        if (!ef.expr) {
            return false;
        }
        return ExtractExpressionFilterPredicates(ctx, nullptr, &col, *ef.expr, 0,
                                                 filters, filter_types);
    }
    default:
        return false;
    }
}

void RegisterRequiredCol(vector<SubtreeMultiAggColRef> &cols, const BaseColumnInfo &c) {
    for (size_t i = 0; i < cols.size(); ++i) {
        if (cols[i].storage_oid == c.storage_oid) {
            return;
        }
    }
    SubtreeMultiAggColRef ref;
    ref.storage_oid = c.storage_oid;
    ref.logical_type = c.logical_type;
    cols.push_back(std::move(ref));
}

bool TryEvaluateWrappedCaseConstant(ClientContext &ctx,
                                    const vector<const Expression *> &wrappers_outer_to_inner,
                                    const Value &inner_const,
                                    const LogicalType &expected_type,
                                    Value &out_val) {
    unique_ptr<Expression> cur = make_uniq<BoundConstantExpression>(inner_const.Copy());
    for (size_t i = wrappers_outer_to_inner.size(); i > 0; --i) {
        const Expression *w = wrappers_outer_to_inner[i - 1];
        if (w->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = w->Cast<BoundFunctionExpression>();
            vector<unique_ptr<Expression>> args;
            args.push_back(std::move(cur));
            for (size_t a = 1; a < fn.children.size(); ++a) {
                args.push_back(fn.children[a]->Copy());
            }
            auto bind_copy = fn.bind_info ? fn.bind_info->Copy() : nullptr;
            cur = make_uniq<BoundFunctionExpression>(fn.return_type, fn.function,
                                                     std::move(args), std::move(bind_copy),
                                                     fn.is_operator);
        } else if (w->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = w->Cast<BoundCastExpression>();
            cur = BoundCastExpression::AddCastToType(ctx, std::move(cur), cast.return_type,
                                                     cast.try_cast);
        } else {
            return false;
        }
    }
    if (!TryEvalScalarConstant(ctx, *cur, out_val)) {
        return false;
    }
    return out_val.type() == expected_type;
}

bool ValuesDistinct(const Value &a, const Value &b) {
    if (a.IsNull() && b.IsNull()) {
        return false;
    }
    if (a.IsNull() != b.IsNull()) {
        return true;
    }
    return !(a == b);
}

bool TryResolveGroupKey(ClientContext &ctx, const SubtreeChainResolver &resolver,
                        const Expression &group_expr, size_t top_layer,
                        SubtreeMultiAggKeyOutput &out_key, BaseColumnInfo &out_col) {
    out_key = SubtreeMultiAggKeyOutput();
    out_key.output_type = group_expr.return_type;

    const Expression *cur = &group_expr;
    size_t cur_layer = top_layer;
    bool has_comp_integral = false;
    int64_t comp_integral_min = 0;
    vector<const Expression *> case_wrappers;

    for (int depth = 0; depth < 32 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, out_col, is_leaf)) {
                return false;
            }
            if (is_leaf) {
                if (!case_wrappers.empty() && !has_comp_integral) {
                    return false;
                }
                if (!has_comp_integral &&
                    !IsSupportedFixedColumnType(out_key.output_type.id())) {
                    return false;
                }
                out_key.gpu_key.col_id = out_col.storage_oid;
                out_key.gpu_key.transform = TENZZA_MA_KEY_IDENTITY;
                out_key.gpu_key.cmp_val = 0LL;
                out_key.col_type = out_col.logical_type;
                if (has_comp_integral) {
                    out_key.wrapper_kind = SubtreeMultiAggKeyWrapperKind::COMPRESS_INTEGRAL;
                    out_key.compress_min_val = comp_integral_min;
                } else {
                    out_key.wrapper_kind = SubtreeMultiAggKeyWrapperKind::NONE;
                }
                return true;
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }

        if (cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = cur->Cast<BoundFunctionExpression>();
            LogicalTypeId comp_type;
            const Expression *inner = nullptr;
            int64_t min_v = 0;
            if (!has_comp_integral && case_wrappers.empty() &&
                TryUnwrapIntegralCompress(*cur, inner, min_v)) {
                has_comp_integral = true;
                comp_integral_min = min_v;
                case_wrappers.push_back(cur);
                cur = inner;
                continue;
            }
            if (!has_comp_integral && case_wrappers.empty() &&
                IsStringCompressFnName(CanonicalFuncName(fn), comp_type) &&
                fn.children.size() == 1 && fn.return_type.id() == comp_type) {
                case_wrappers.push_back(cur);
                cur = fn.children[0].get();
                continue;
            }

            int32_t tr = TENZZA_MA_KEY_IDENTITY;
            if (TryResolveTemporalTransform(ctx, resolver, *cur, cur_layer, out_col, tr)) {
                if (!has_comp_integral && !case_wrappers.empty()) {
                    return false;
                }
                if (!has_comp_integral &&
                    !IsSupportedFixedIntegralType(out_key.output_type.id())) {
                    return false;
                }
                out_key.gpu_key.col_id = out_col.storage_oid;
                out_key.gpu_key.transform = tr;
                out_key.gpu_key.cmp_val = 0LL;
                out_key.col_type = out_col.logical_type;
                if (has_comp_integral) {
                    out_key.wrapper_kind = SubtreeMultiAggKeyWrapperKind::COMPRESS_INTEGRAL;
                    out_key.compress_min_val = comp_integral_min;
                } else {
                    out_key.wrapper_kind = SubtreeMultiAggKeyWrapperKind::NONE;
                }
                return true;
            }
            return false;
        }

        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child) {
                return false;
            }
            if (IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                if (cast.child->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
                    case_wrappers.push_back(cur);
                }
                cur = cast.child.get();
                continue;
            }
            return false;
        }

        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
            const auto &ce = cur->Cast<BoundCaseExpression>();
            if (ce.case_checks.size() != 1 || !ce.case_checks[0].when_expr ||
                !ce.case_checks[0].then_expr || !ce.else_expr) {
                return false;
            }
            int32_t pred_op = 0;
            int64_t cmp_val = 0;
            if (!TryMatchFixedComparison(ctx, &resolver, nullptr, *ce.case_checks[0].when_expr,
                                         cur_layer, out_col, pred_op, cmp_val)) {
                return false;
            }
            int32_t cond_tr = TENZZA_MA_KEY_IDENTITY;
            if (!MapPredOpToCondKeyTransform(pred_op, cond_tr)) {
                return false;
            }
            Value raw_true;
            Value raw_false;
            if (!TryEvalScalarConstant(ctx, *ce.case_checks[0].then_expr, raw_true) ||
                !TryEvalScalarConstant(ctx, *ce.else_expr, raw_false)) {
                return false;
            }
            Value final_true;
            Value final_false;
            if (!TryEvaluateWrappedCaseConstant(ctx, case_wrappers, raw_true,
                                                out_key.output_type, final_true) ||
                !TryEvaluateWrappedCaseConstant(ctx, case_wrappers, raw_false,
                                                out_key.output_type, final_false)) {
                return false;
            }
            if (!ValuesDistinct(final_true, final_false)) {
                return false;
            }
            out_key.gpu_key.col_id = out_col.storage_oid;
            out_key.gpu_key.transform = cond_tr;
            out_key.gpu_key.cmp_val = cmp_val;
            out_key.col_type = out_col.logical_type;
            out_key.wrapper_kind = SubtreeMultiAggKeyWrapperKind::CASE_MAP;
            out_key.case_true_val = std::move(final_true);
            out_key.case_false_val = std::move(final_false);
            return true;
        }

        return false;
    }
    return false;
}

bool TryMatchCaseOneZeroPredicate(ClientContext &ctx, const SubtreeChainResolver &resolver,
                                  const Expression &expr, size_t layer_idx,
                                  bool require_else_zero,
                                  BaseColumnInfo &out_col, int32_t &out_pred_op, int64_t &out_val) {
    const Expression *cur = &expr;
    size_t cur_layer = layer_idx;
    for (int depth = 0; depth < 16 && cur; ++depth) {
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const Expression *next_expr = nullptr;
            size_t next_layer = 0;
            BaseColumnInfo ignored;
            bool is_leaf = false;
            if (!resolver.ResolveColumnRef(cur->Cast<BoundColumnRefExpression>(), cur_layer,
                                           next_expr, next_layer, ignored, is_leaf) ||
                is_leaf) {
                return false;
            }
            cur = next_expr;
            cur_layer = next_layer;
            continue;
        }
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const auto &cast = cur->Cast<BoundCastExpression>();
            if (cast.try_cast || !cast.child ||
                !IsLosslessWideningIntCast(cast.child->return_type.id(), cast.return_type.id())) {
                return false;
            }
            cur = cast.child.get();
            continue;
        }
        if (cur->GetExpressionClass() != ExpressionClass::BOUND_CASE) {
            return false;
        }
        const auto &ce = cur->Cast<BoundCaseExpression>();
        if (ce.case_checks.size() != 1 || !ce.case_checks[0].when_expr ||
            !ce.case_checks[0].then_expr) {
            return false;
        }
        Value then_v;
        if (!TryEvalScalarConstant(ctx, *ce.case_checks[0].then_expr, then_v)) {
            return false;
        }
        if (require_else_zero) {
            int64_t tv = 0;
            int64_t ev = 0;
            Value else_v;
            if (!ce.else_expr || !TryExtractInt64FromValue(then_v, tv) || tv != 1LL ||
                !TryEvalScalarConstant(ctx, *ce.else_expr, else_v) ||
                !TryExtractInt64FromValue(else_v, ev) || ev != 0LL) {
                return false;
            }
        } else {
            if (then_v.IsNull()) {
                return false;
            }
            if (ce.else_expr) {
                Value else_v;
                if (!TryEvalScalarConstant(ctx, *ce.else_expr, else_v) || !else_v.IsNull()) {
                    return false;
                }
            }
        }
        return TryMatchFixedComparison(ctx, &resolver, nullptr, *ce.case_checks[0].when_expr,
                                       cur_layer, out_col, out_pred_op, out_val);
    }
    return false;
}

bool TryResolveAggregate(ClientContext &ctx, const SubtreeChainResolver &resolver,
                         const Expression &expr, size_t top_layer,
                         SubtreeMultiAggAggOutput &out_agg,
                         bool &out_needs_col, BaseColumnInfo &out_col) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const auto &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.order_bys && !agg.order_bys->orders.empty()) {
        return false;
    }
    out_agg = SubtreeMultiAggAggOutput();
    out_agg.output_type = agg.return_type;
    out_needs_col = false;

    const string fname = CanonicalFuncName(agg);

    // COUNT(*) and COUNT(*) FILTER (WHERE fixed_col <op> const)
    if (fname == "count_star" || (fname == "count" && agg.children.empty())) {
        if (agg.IsDistinct() || out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        out_agg.null_on_empty = false;
        if (!agg.filter) {
            out_agg.gpu_agg.kind = TENZZA_MA_AGG_COUNT_STAR;
            out_agg.gpu_agg.col_id = TENZZA_NO_COL;
            return true;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0;
        if (!TryMatchFixedComparison(ctx, &resolver, nullptr, *agg.filter, top_layer,
                                     out_col, pred_op, cmp_val)) {
            return false;
        }
        out_needs_col = true;
        out_agg.col_type = out_col.logical_type;
        out_agg.gpu_agg.kind = TENZZA_MA_AGG_SUM_COND_COUNT;
        out_agg.gpu_agg.col_id = out_col.storage_oid;
        out_agg.gpu_agg.aux_op = pred_op;
        out_agg.gpu_agg.aux_val = cmp_val;
        return true;
    }

    if (agg.filter) {
        return false;
    }

    // COUNT(col) / COUNT(DISTINCT col) / COUNT(CASE WHEN cond THEN non_null END)
    if (fname == "count" && agg.children.size() == 1) {
        if (out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        out_agg.null_on_empty = false;
        bool comp = false;
        int64_t comp_min = 0;
        if (TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, true,
                                        out_col, comp, comp_min)) {
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.gpu_agg.kind =
                agg.IsDistinct() ? TENZZA_MA_AGG_COUNT_DISTINCT_I64 : TENZZA_MA_AGG_COUNT_NONNULL;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            return true;
        }
        if (!agg.IsDistinct()) {
            int32_t pred_op = 0;
            int64_t cmp_val = 0;
            if (TryMatchCaseOneZeroPredicate(ctx, resolver, *agg.children[0], top_layer,
                                             false, out_col, pred_op, cmp_val)) {
                out_needs_col = true;
                out_agg.col_type = out_col.logical_type;
                out_agg.gpu_agg.kind = TENZZA_MA_AGG_SUM_COND_COUNT;
                out_agg.gpu_agg.col_id = out_col.storage_oid;
                out_agg.gpu_agg.aux_op = pred_op;
                out_agg.gpu_agg.aux_val = cmp_val;
                return true;
            }
        }
        return false;
    }

    // count_if(fixed_col <op> const)
    if (fname == "count_if" && agg.children.size() == 1 && !agg.IsDistinct()) {
        if (out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0;
        if (!TryMatchFixedComparison(ctx, &resolver, nullptr, *agg.children[0], top_layer,
                                     out_col, pred_op, cmp_val)) {
            return false;
        }
        out_needs_col = true;
        out_agg.null_on_empty = false;
        out_agg.col_type = out_col.logical_type;
        out_agg.gpu_agg.kind = TENZZA_MA_AGG_SUM_COND_COUNT;
        out_agg.gpu_agg.col_id = out_col.storage_oid;
        out_agg.gpu_agg.aux_op = pred_op;
        out_agg.gpu_agg.aux_val = cmp_val;
        return true;
    }

    if (agg.IsDistinct() || agg.children.size() != 1) {
        return false;
    }

    // SUM(fixed_int_col) / SUM(CASE WHEN fixed_col <op> const THEN 1 ELSE 0 END)
    if (fname == "sum" || fname == "sum_no_overflow") {
        if (out_agg.output_type.id() != LogicalTypeId::HUGEINT &&
            out_agg.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        out_agg.null_on_empty = true;
        bool comp = false;
        int64_t comp_min = 0;
        if (TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, false,
                                        out_col, comp, comp_min) &&
            IsSupportedFixedIntegralType(out_col.logical_type.id())) {
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.gpu_agg.kind = TENZZA_MA_AGG_SUM_I64;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            return true;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0;
        if (TryMatchCaseOneZeroPredicate(ctx, resolver, *agg.children[0], top_layer,
                                         true, out_col, pred_op, cmp_val)) {
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.gpu_agg.kind = TENZZA_MA_AGG_SUM_COND_COUNT;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            out_agg.gpu_agg.aux_op = pred_op;
            out_agg.gpu_agg.aux_val = cmp_val;
            return true;
        }
        return false;
    }

    // AVG(fixed_int_col)
    if (fname == "avg") {
        if (out_agg.output_type.id() != LogicalTypeId::DOUBLE) {
            return false;
        }
        bool comp = false;
        int64_t comp_min = 0;
        if (!TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, false,
                                         out_col, comp, comp_min) ||
            !IsSupportedFixedIntegralType(out_col.logical_type.id())) {
            return false;
        }
        out_needs_col = true;
        out_agg.null_on_empty = true;
        out_agg.col_type = agg.children[0]->return_type;
        out_agg.gpu_agg.kind = TENZZA_MA_AGG_AVG_I64;
        out_agg.gpu_agg.col_id = out_col.storage_oid;
        return true;
    }

    // MIN / MAX of fixed col or temporal extract
    if (fname == "min" || fname == "max") {
        const int32_t kind = (fname == "min") ? TENZZA_MA_AGG_MIN_I64 : TENZZA_MA_AGG_MAX_I64;
        out_agg.null_on_empty = true;

        bool comp = false;
        int64_t comp_min = 0;
        if (TryResolveDirectFixedColumn(resolver, *agg.children[0], top_layer, true, true,
                                        out_col, comp, comp_min)) {
            if (!comp && !IsSupportedFixedColumnType(out_agg.output_type.id())) {
                return false;
            }
            if (comp && UnsignedIntRank(out_agg.output_type.id()) == 0) {
                return false;
            }
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.compress_integral = comp;
            out_agg.compress_min_val = comp_min;
            out_agg.gpu_agg.kind = kind;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            out_agg.gpu_agg.aux_op = TENZZA_MA_KEY_IDENTITY;
            out_agg.gpu_agg.aux_val = 0LL;
            return true;
        }

        const Expression *arg = agg.children[0].get();
        const Expression *inner = nullptr;
        int64_t mv = 0;
        if (arg && TryUnwrapIntegralCompress(*arg, inner, mv)) {
            comp = true;
            comp_min = mv;
            arg = inner;
        }
        int32_t tr = TENZZA_MA_KEY_IDENTITY;
        if (arg && TryResolveTemporalTransform(ctx, resolver, *arg, top_layer, out_col, tr)) {
            if (!comp && !IsSupportedFixedIntegralType(out_agg.output_type.id())) {
                return false;
            }
            out_needs_col = true;
            out_agg.col_type = out_col.logical_type;
            out_agg.compress_integral = comp;
            out_agg.compress_min_val = comp_min;
            out_agg.gpu_agg.kind = kind;
            out_agg.gpu_agg.col_id = out_col.storage_oid;
            out_agg.gpu_agg.aux_op = tr;
            out_agg.gpu_agg.aux_val = 0LL;
            return true;
        }
        return false;
    }

    return false;
}

// ============================================================================
// 4. Base Spec Extraction & Pattern A / Pattern B Matchers
// ============================================================================

bool BuildSubtreeBaseSpec(ClientContext &ctx, LogicalAggregate &agg, uint64_t min_rows,
                          vector<const LogicalOperator *> &layers_out,
                          const LogicalGet *&get_out, DuckTableEntry *&table_out,
                          FragmentSubtreeMultiAggSpec &spec) {
    if (agg.children.size() != 1 || !agg.children[0]) {
        return false;
    }
    if (agg.grouping_sets.size() > 1 || !agg.grouping_functions.empty()) {
        return false;
    }
    if (agg.grouping_sets.size() == 1 && agg.grouping_sets[0].size() != agg.groups.size()) {
        return false;
    }
    if (agg.groups.empty() && agg.expressions.empty()) {
        return false;
    }
    if (static_cast<int32_t>(agg.groups.size()) > TENZZA_RES_MULTI_AGG_MAX_KEYS ||
        static_cast<int32_t>(agg.expressions.size()) > TENZZA_RES_MULTI_AGG_MAX_AGGS) {
        return false;
    }

    vector<const LogicalOperator *> rev_layers;
    const LogicalOperator *cur = agg.children[0].get();
    while (cur && (cur->type == LogicalOperatorType::LOGICAL_PROJECTION ||
                   cur->type == LogicalOperatorType::LOGICAL_FILTER)) {
        if (cur->children.size() != 1 || !cur->children[0]) {
            return false;
        }
        rev_layers.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->type != LogicalOperatorType::LOGICAL_GET) {
        return false;
    }
    const auto &get = cur->Cast<LogicalGet>();
    if (!get.children.empty() || !get.projected_input.empty() ||
        !IsTableFunctionName(get.function, "seq_scan") || !get.bind_data ||
        get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        return false;
    }
    auto &bind = get.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        return false;
    }
    auto &dt = bind.table.Cast<DuckTableEntry>();
    if (!IsReadOnlyCheckpointedTableForSubtree(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TenzzaGetTableTotalRows(dt);
    if (total_rows < min_rows || total_rows == 0ULL || total_rows >= 0xFFFFFFFEULL ||
        total_rows > (1ULL << 30)) {
        return false;
    }

    layers_out.clear();
    layers_out.push_back(&get);
    for (size_t i = rev_layers.size(); i > 0; --i) {
        layers_out.push_back(rev_layers[i - 1]);
    }
    get_out = &get;
    table_out = &dt;

    SubtreeChainResolver resolver(get, dt, layers_out);

    // 1. Pushed table_filters on LOGICAL_GET.
    for (const auto &entry : get.table_filters.filters) {
        if (!entry.second) {
            continue;
        }
        BaseColumnInfo fcol;
        if (!resolver.ResolveLogicalColumn(entry.first, fcol)) {
            if (entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
                continue;
            }
            return false;
        }
        const size_t before = spec.filters.size();
        if (!ExtractTableFilterPredicates(ctx, fcol, *entry.second,
                                          spec.filters, spec.filter_col_types)) {
            return false;
        }
        if (spec.filters.size() > before) {
            RegisterRequiredCol(spec.required_cols, fcol);
        }
    }

    // 2. Intermediate LOGICAL_FILTER operators.
    for (size_t li = 1; li < layers_out.size(); ++li) {
        if (layers_out[li]->type != LogicalOperatorType::LOGICAL_FILTER) {
            continue;
        }
        const auto &filt = layers_out[li]->Cast<LogicalFilter>();
        for (size_t ei = 0; ei < filt.expressions.size(); ++ei) {
            if (!filt.expressions[ei]) {
                continue;
            }
            const size_t before = spec.filters.size();
            if (!ExtractExpressionFilterPredicates(ctx, &resolver, nullptr, *filt.expressions[ei],
                                                   li - 1, spec.filters, spec.filter_col_types)) {
                return false;
            }
            for (size_t fi = before; fi < spec.filters.size(); ++fi) {
                BaseColumnInfo fc;
                fc.storage_oid = spec.filters[fi].col_id;
                fc.logical_type = spec.filter_col_types[fi];
                RegisterRequiredCol(spec.required_cols, fc);
            }
        }
    }

    // 3. Grouping keys.
    const size_t top_layer = layers_out.size() - 1;
    for (size_t gi = 0; gi < agg.groups.size(); ++gi) {
        if (!agg.groups[gi]) {
            return false;
        }
        SubtreeMultiAggKeyOutput key_out;
        BaseColumnInfo kcol;
        if (!TryResolveGroupKey(ctx, resolver, *agg.groups[gi], top_layer, key_out, kcol)) {
            return false;
        }
        RegisterRequiredCol(spec.required_cols, kcol);
        spec.keys.push_back(std::move(key_out));
    }

    // 4. Aggregates.
    for (size_t ai = 0; ai < agg.expressions.size(); ++ai) {
        if (!agg.expressions[ai]) {
            return false;
        }
        SubtreeMultiAggAggOutput agg_out;
        bool needs_col = false;
        BaseColumnInfo acol;
        if (!TryResolveAggregate(ctx, resolver, *agg.expressions[ai], top_layer,
                                 agg_out, needs_col, acol)) {
            return false;
        }
        if (needs_col) {
            RegisterRequiredCol(spec.required_cols, acol);
        }
        spec.aggs.push_back(std::move(agg_out));
    }

    spec.bind_data = get.bind_data->Copy();
    spec.table_name = dt.name;
    spec.expected_row_count = total_rows;
    return true;
}

bool TzdbChunkCanMatchMultiAggFilter(const TzdbChunkDesc &cd, const TenzzaResAggFilter &f) {
    const TzdbRgZoneMap &zm = cd.zone_map;
    if (cd.row_count == 0u) {
        return false;
    }
    if (f.pred_op == TENZZA_MA_PRED_IS_NULL) {
        return zm.null_count > 0ULL || cd.validity_mode == TZDB_VAL_ALL_NULL;
    }
    if (cd.validity_mode == TZDB_VAL_ALL_NULL || zm.null_count >= cd.row_count) {
        return false;
    }
    if (f.pred_op == TENZZA_MA_PRED_IS_NOT_NULL) {
        return true;
    }
    if (!zm.has_min_max || zm.is_floating) {
        return true;
    }
    if (!zm.is_unsigned) {
        const int64_t c = f.val;
        if (f.pred_op == TENZZA_MA_PRED_EQ) {
            if (c < zm.min_i64 || c > zm.max_i64) return false;
            if (!tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(static_cast<uint64_t>(c)))) {
                return false;
            }
        } else if (f.pred_op == TENZZA_MA_PRED_NE) {
            if (zm.min_i64 == c && zm.max_i64 == c) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_LT) {
            if (zm.min_i64 >= c) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_LE) {
            if (zm.min_i64 > c) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_GT) {
            if (zm.max_i64 <= c) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_GE) {
            if (zm.max_i64 < c) return false;
        }
    } else if (f.val >= 0LL) {
        uint64_t min_u = 0ULL;
        uint64_t max_u = 0ULL;
        std::memcpy(&min_u, &zm.min_i64, 8u);
        std::memcpy(&max_u, &zm.max_i64, 8u);
        const uint64_t u = static_cast<uint64_t>(f.val);
        if (f.pred_op == TENZZA_MA_PRED_EQ) {
            if (u < min_u || u > max_u) return false;
            if (!tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(u))) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_NE) {
            if (min_u == u && max_u == u) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_LT) {
            if (min_u >= u) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_LE) {
            if (min_u > u) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_GT) {
            if (max_u <= u) return false;
        } else if (f.pred_op == TENZZA_MA_PRED_GE) {
            if (max_u < u) return false;
        }
    }
    return true;
}

bool TryGetDuckNumericSpan(const BaseStatistics &stats, const LogicalType &lt, uint64_t &out_span) {
    if (stats.GetStatsType() != StatisticsType::NUMERIC_STATS ||
        !NumericStats::HasMinMax(stats)) {
        return false;
    }
    switch (lt.id()) {
    case LogicalTypeId::TINYINT: {
        const int64_t lo = NumericStats::GetMin<int8_t>(stats);
        const int64_t hi = NumericStats::GetMax<int8_t>(stats);
        if (hi < lo) return false;
        out_span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
        return true;
    }
    case LogicalTypeId::SMALLINT: {
        const int64_t lo = NumericStats::GetMin<int16_t>(stats);
        const int64_t hi = NumericStats::GetMax<int16_t>(stats);
        if (hi < lo) return false;
        out_span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
        return true;
    }
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: {
        const int64_t lo = NumericStats::GetMin<int32_t>(stats);
        const int64_t hi = NumericStats::GetMax<int32_t>(stats);
        if (hi < lo) return false;
        out_span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
        return true;
    }
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: {
        const int64_t lo = NumericStats::GetMin<int64_t>(stats);
        const int64_t hi = NumericStats::GetMax<int64_t>(stats);
        if (hi < lo) return false;
        out_span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
        return true;
    }
    case LogicalTypeId::UTINYINT: {
        const uint64_t lo = NumericStats::GetMin<uint8_t>(stats);
        const uint64_t hi = NumericStats::GetMax<uint8_t>(stats);
        if (hi < lo) return false;
        out_span = hi - lo;
        return true;
    }
    case LogicalTypeId::USMALLINT: {
        const uint64_t lo = NumericStats::GetMin<uint16_t>(stats);
        const uint64_t hi = NumericStats::GetMax<uint16_t>(stats);
        if (hi < lo) return false;
        out_span = hi - lo;
        return true;
    }
    case LogicalTypeId::UINTEGER: {
        const uint64_t lo = NumericStats::GetMin<uint32_t>(stats);
        const uint64_t hi = NumericStats::GetMax<uint32_t>(stats);
        if (hi < lo) return false;
        out_span = hi - lo;
        return true;
    }
    default:
        return false;
    }
}

// Strict cardinality guard preventing GPU `max_out` overflow on high-cardinality grouped
// aggregates (e.g. near-unique 64-bit keys or > 16M estimated output groups).
bool ExceedsSubtreeMultiAggSafeCardinality(ClientContext &ctx, const LogicalAggregate &agg,
                                           DuckTableEntry &dt,
                                           const FragmentSubtreeMultiAggSpec &spec) {
    static const uint64_t kMaxSafeGroups = 16000000ULL;
    if (spec.keys.empty() || spec.expected_row_count <= kMaxSafeGroups) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);

    // 1. Check `.tzdb` ZoneMap filter pruning to bound surviving input rows.
    uint64_t surviving_rows = spec.expected_row_count;
    if (tz && !spec.filters.empty()) {
        uint64_t kept = 0ULL;
        const uint32_t num_rgs = tz->rg_count();
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            bool keep = true;
            for (size_t fi = 0; fi < spec.filters.size(); ++fi) {
                const uint32_t cid = spec.filters[fi].col_id;
                if (cid >= tz->num_cols()) {
                    continue;
                }
                if (!TzdbChunkCanMatchMultiAggFilter(tz->chunk(cid, rg), spec.filters[fi])) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                kept += tz->row_count(rg);
            }
        }
        surviving_rows = kept;
        if (surviving_rows <= kMaxSafeGroups) {
            return false;
        }
    }

    bool has_selective_filter = (surviving_rows <= spec.expected_row_count / 4ULL);
    if (!has_selective_filter) {
        for (size_t fi = 0; fi < spec.filters.size(); ++fi) {
            if (spec.filters[fi].pred_op == TENZZA_MA_PRED_EQ) {
                has_selective_filter = true;
                break;
            }
        }
    }

    // 2. Inspect each group key's proven domain bound & distinct-count heuristics.
    bool all_keys_strict_bounded = true;
    uint64_t strict_domain_prod = 1ULL;

    for (size_t k = 0; k < spec.keys.size(); ++k) {
        const SubtreeMultiAggKeyOutput &ks = spec.keys[k];
        uint64_t strict_bound = SubtreeKeyTransformUpperBound(ks);

        if (strict_bound == 0ULL) {
            const uint32_t col_oid = ks.gpu_key.col_id;
            if (tz && col_oid < tz->num_cols()) {
                const uint32_t num_rgs = tz->rg_count();
                bool all_have_minmax = true;
                bool all_have_distinct = true;
                bool any_rg_near_unique = false;
                bool is_unsigned_zm = false;
                bool saw_valid_rg = false;
                int64_t min_i64 = std::numeric_limits<int64_t>::max();
                int64_t max_i64 = std::numeric_limits<int64_t>::min();
                uint64_t min_u64 = std::numeric_limits<uint64_t>::max();
                uint64_t max_u64 = 0ULL;
                uint64_t max_rg_distinct = 0ULL;
                uint64_t sum_rg_distinct = 0ULL;

                for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
                    const TzdbChunkDesc &cd = tz->chunk(col_oid, rg);
                    if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                        cd.zone_map.null_count >= cd.row_count) {
                        continue;
                    }
                    saw_valid_rg = true;
                    const TzdbRgZoneMap &zm = cd.zone_map;
                    if (zm.distinct_count > 0ULL) {
                        if (zm.distinct_count > max_rg_distinct) {
                            max_rg_distinct = zm.distinct_count;
                        }
                        if (sum_rg_distinct <=
                            std::numeric_limits<uint64_t>::max() - zm.distinct_count) {
                            sum_rg_distinct += zm.distinct_count;
                        } else {
                            sum_rg_distinct = std::numeric_limits<uint64_t>::max();
                        }
                        if (cd.row_count >= 1024u && zm.distinct_count * 4ULL > cd.row_count) {
                            any_rg_near_unique = true;
                        }
                    } else {
                        all_have_distinct = false;
                    }

                    if (zm.has_min_max && !zm.is_floating) {
                        if (zm.is_unsigned) {
                            is_unsigned_zm = true;
                            uint64_t lo = 0ULL;
                            uint64_t hi = 0ULL;
                            std::memcpy(&lo, &zm.min_i64, 8u);
                            std::memcpy(&hi, &zm.max_i64, 8u);
                            if (lo < min_u64) min_u64 = lo;
                            if (hi > max_u64) max_u64 = hi;
                        } else {
                            if (zm.min_i64 < min_i64) min_i64 = zm.min_i64;
                            if (zm.max_i64 > max_i64) max_i64 = zm.max_i64;
                        }
                    } else {
                        all_have_minmax = false;
                    }
                }

                if (!saw_valid_rg) {
                    strict_bound = 1ULL;
                } else {
                    if (all_have_minmax) {
                        uint64_t span = std::numeric_limits<uint64_t>::max();
                        if (is_unsigned_zm && max_u64 >= min_u64) {
                            span = max_u64 - min_u64;
                        } else if (!is_unsigned_zm && max_i64 >= min_i64) {
                            span = static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64);
                        }
                        if (span < kMaxSafeGroups) {
                            strict_bound = span + 2ULL;
                        }
                    }
                    if (all_have_distinct && sum_rg_distinct < kMaxSafeGroups) {
                        const uint64_t db = sum_rg_distinct + 1ULL;
                        if (strict_bound == 0ULL || db < strict_bound) {
                            strict_bound = db;
                        }
                    }

                    if (strict_bound == 0ULL && !has_selective_filter) {
                        if (all_have_distinct) {
                            if ((sum_rg_distinct > kMaxSafeGroups && max_rg_distinct > 16384ULL) ||
                                (any_rg_near_unique && sum_rg_distinct > kMaxSafeGroups / 2ULL)) {
                                return true;
                            }
                        } else {
                            // Column exceeded `.tzdb` per-RG dictionary threshold (high cardinality).
                            const LogicalTypeId tid = ks.col_type.id();
                            if (tid == LogicalTypeId::BIGINT) {
                                return true;
                            }
                            if (tid == LogicalTypeId::TIMESTAMP ||
                                tid == LogicalTypeId::TIMESTAMP_TZ) {
                                if (!all_have_minmax || max_i64 < min_i64) {
                                    return true;
                                }
                                const uint64_t span_us =
                                    static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64);
                                if (span_us / 1000000ULL > kMaxSafeGroups) {
                                    return true;
                                }
                            }
                        }
                    }
                }
            } else if (!tz) {
                // Native DuckDB storage statistics (min/max span + HyperLogLog distinct_count).
                for (auto &col : dt.GetColumns().Logical()) {
                    if (static_cast<uint32_t>(col.StorageOid()) == col_oid) {
                        auto stats = dt.GetStatistics(
                            ctx, static_cast<column_t>(col.Logical().index));
                        if (stats) {
                            uint64_t span = 0ULL;
                            if (TryGetDuckNumericSpan(*stats, ks.col_type, span) &&
                                span < kMaxSafeGroups) {
                                strict_bound = span + 2ULL;
                            }
                            const uint64_t dist = static_cast<uint64_t>(stats->GetDistinctCount());
                            if (strict_bound == 0ULL && !has_selective_filter && dist > 0ULL) {
                                if (dist > kMaxSafeGroups ||
                                    dist > spec.expected_row_count / 4ULL) {
                                    return true;
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (strict_bound == 0ULL) {
            all_keys_strict_bounded = false;
        } else if (all_keys_strict_bounded) {
            if (strict_bound > kMaxSafeGroups ||
                strict_domain_prod > kMaxSafeGroups / strict_bound) {
                strict_domain_prod = kMaxSafeGroups + 1ULL;
            } else {
                strict_domain_prod *= strict_bound;
            }
        }
    }

    if (all_keys_strict_bounded && strict_domain_prod <= kMaxSafeGroups) {
        return false;
    }

    // Multi-key GROUP BY with any unbounded high-cardinality key and no selective filter.
    if (!has_selective_filter && spec.keys.size() >= 2u && !all_keys_strict_bounded) {
        return true;
    }

    // DuckDB's estimated group cardinality exceeds safe GPU max_out threshold.
    if (agg.has_estimated_cardinality && agg.estimated_cardinality > kMaxSafeGroups) {
        return true;
    }

    return false;
}

bool TryMatchMultiAggSubtree(ClientContext &ctx, LogicalOperator &op, uint64_t min_rows,
                             shared_ptr<const FragmentSubtreeMultiAggSpec> &spec_out,
                             vector<ColumnBinding> &bindings_out,
                             vector<LogicalType> &types_out,
                             idx_t &estimated_rows_out) {
    if (op.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return false;
    }
    auto &agg = op.Cast<LogicalAggregate>();
    agg.ResolveOperatorTypes();

    shared_ptr<FragmentSubtreeMultiAggSpec> spec(new FragmentSubtreeMultiAggSpec());
    vector<const LogicalOperator *> layers;
    const LogicalGet *get_ptr = nullptr;
    DuckTableEntry *table_ptr = nullptr;
    if (!BuildSubtreeBaseSpec(ctx, agg, min_rows, layers, get_ptr, table_ptr, *spec)) {
        return false;
    }

    if (table_ptr && ExceedsSubtreeMultiAggSafeCardinality(ctx, agg, *table_ptr, *spec)) {
        return false;
    }

    vector<ColumnBinding> bindings = agg.GetColumnBindings();
    vector<LogicalType> types = agg.types;
    if (bindings.size() != spec->keys.size() + spec->aggs.size() ||
        types.size() != bindings.size()) {
        return false;
    }

    estimated_rows_out = agg.has_estimated_cardinality
                             ? agg.estimated_cardinality
                             : (spec->keys.empty() ? 1 : spec->expected_row_count);
    spec_out = spec;
    bindings_out = std::move(bindings);
    types_out = std::move(types);
    return true;
}

struct TopNTrackedSlot {
    bool valid;
    bool is_count;
    bool compress_integral;
    int64_t compress_min_val;
    LogicalType type;

    TopNTrackedSlot()
        : valid(false), is_count(false), compress_integral(false), compress_min_val(0) {}
};

bool EffectiveNullOrderIsLast(ClientContext &ctx, OrderByNullType null_order,
                              OrderType order_type) {
    if (null_order == OrderByNullType::NULLS_LAST) {
        return true;
    }
    if (null_order == OrderByNullType::NULLS_FIRST) {
        return false;
    }
    const auto def = DBConfig::GetConfig(ctx).options.default_null_order;
    if (def == DefaultOrderByNullType::NULLS_LAST) {
        return true;
    }
    if (def == DefaultOrderByNullType::NULLS_LAST_ON_ASC_FIRST_ON_DESC) {
        return order_type == OrderType::ASCENDING;
    }
    if (def == DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC) {
        return order_type == OrderType::DESCENDING;
    }
    return false;
}

uint64_t EncodeBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

bool ResolveTopNUpperExpr(const Expression &e,
                          const std::unordered_map<uint64_t, TopNTrackedSlot> &cur_map,
                          TopNTrackedSlot &out_slot) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &ref = e.Cast<BoundColumnRefExpression>();
        if (ref.depth != 0) {
            return false;
        }
        auto it = cur_map.find(EncodeBindingKey(ref.binding));
        if (it == cur_map.end() || !it->second.valid) {
            return false;
        }
        out_slot = it->second;
        out_slot.type = e.return_type;
        return true;
    }
    if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = e.Cast<BoundFunctionExpression>();
        if (IsIntegralDecompressFnName(CanonicalFuncName(fn)) && fn.children.size() == 2 &&
            fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
            fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const auto &ref = fn.children[0]->Cast<BoundColumnRefExpression>();
            if (ref.depth != 0) {
                return false;
            }
            auto it = cur_map.find(EncodeBindingKey(ref.binding));
            if (it == cur_map.end() || !it->second.valid || it->second.is_count ||
                !it->second.compress_integral) {
                return false;
            }
            int64_t dec_min = 0;
            if (!TryExtractConstantForColumn(
                    fn.children[1]->Cast<BoundConstantExpression>().value,
                    fn.return_type, dec_min) ||
                dec_min != it->second.compress_min_val) {
                return false;
            }
            out_slot = it->second;
            out_slot.compress_integral = false;
            out_slot.compress_min_val = 0;
            out_slot.type = fn.return_type;
            return true;
        }
    }
    return false;
}

// Pattern B: LOGICAL_TOP_N over 0..N pass-through/decompress PROJECTIONs over
// single-key COUNT(*) LOGICAL_AGGREGATE_AND_GROUP_BY (`ORDER BY count DESC [, key ASC] LIMIT K`).
bool TryMatchTopNCountSubtree(ClientContext &ctx, LogicalOperator &op, uint64_t min_rows,
                              shared_ptr<const FragmentSubtreeMultiAggSpec> &spec_out,
                              vector<ColumnBinding> &bindings_out,
                              vector<LogicalType> &types_out,
                              idx_t &estimated_rows_out) {
    if (op.type != LogicalOperatorType::LOGICAL_TOP_N) {
        return false;
    }
    auto &topn = op.Cast<LogicalTopN>();
    topn.ResolveOperatorTypes();

    if (topn.children.size() != 1 || !topn.children[0] || topn.limit == 0) {
        return false;
    }
    if (topn.offset > 4096 || topn.limit > 4096 - topn.offset) {
        return false;
    }
    if (topn.orders.empty() || topn.orders.size() > 2) {
        return false;
    }

    vector<const LogicalProjection *> upper_projs_top_down;
    LogicalOperator *cur = topn.children[0].get();
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (cur->children.size() != 1 || !cur->children[0]) {
            return false;
        }
        upper_projs_top_down.push_back(&cur->Cast<LogicalProjection>());
        cur = cur->children[0].get();
    }
    if (!cur || cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return false;
    }
    auto &agg = cur->Cast<LogicalAggregate>();
    agg.ResolveOperatorTypes();

    shared_ptr<FragmentSubtreeMultiAggSpec> spec(new FragmentSubtreeMultiAggSpec());
    vector<const LogicalOperator *> lower_layers;
    const LogicalGet *get_ptr = nullptr;
    DuckTableEntry *table_ptr = nullptr;
    if (!BuildSubtreeBaseSpec(ctx, agg, min_rows, lower_layers, get_ptr, table_ptr, *spec)) {
        return false;
    }

    // Must be single direct fixed key + single bare COUNT(*).
    if (spec->keys.size() != 1 || spec->aggs.size() != 1) {
        return false;
    }
    if (spec->keys[0].gpu_key.transform != TENZZA_MA_KEY_IDENTITY ||
        spec->keys[0].wrapper_kind == SubtreeMultiAggKeyWrapperKind::CASE_MAP ||
        spec->aggs[0].gpu_agg.kind != TENZZA_MA_AGG_COUNT_STAR) {
        return false;
    }

    // Filter eligibility for res_fixed_count_topn: 0 filters or 1 NE filter on the exact key column.
    if (spec->filters.size() > 1) {
        return false;
    }
    bool has_filter_ne = false;
    int64_t filter_ne_val = 0;
    if (spec->filters.size() == 1) {
        if (spec->filters[0].col_id != spec->keys[0].gpu_key.col_id ||
            spec->filters[0].pred_op != TENZZA_MA_PRED_NE) {
            return false;
        }
        has_filter_ne = true;
        filter_ne_val = spec->filters[0].val;
    }

    const auto agg_bindings = agg.GetColumnBindings();
    if (agg_bindings.size() != 2) {
        return false;
    }
    std::unordered_map<uint64_t, TopNTrackedSlot> slot_map;

    TopNTrackedSlot key_slot;
    key_slot.valid = true;
    key_slot.is_count = false;
    key_slot.compress_integral =
        (spec->keys[0].wrapper_kind == SubtreeMultiAggKeyWrapperKind::COMPRESS_INTEGRAL);
    key_slot.compress_min_val = spec->keys[0].compress_min_val;
    key_slot.type = agg.types[0];
    slot_map[EncodeBindingKey(agg_bindings[0])] = key_slot;

    TopNTrackedSlot cnt_slot;
    cnt_slot.valid = true;
    cnt_slot.is_count = true;
    cnt_slot.type = agg.types[1];
    slot_map[EncodeBindingKey(agg_bindings[1])] = cnt_slot;

    for (size_t i = upper_projs_top_down.size(); i > 0; --i) {
        const auto *proj = upper_projs_top_down[i - 1];
        std::unordered_map<uint64_t, TopNTrackedSlot> next_map;
        for (idx_t c = 0; c < proj->expressions.size(); ++c) {
            TopNTrackedSlot tracked;
            if (!proj->expressions[c] ||
                !ResolveTopNUpperExpr(*proj->expressions[c], slot_map, tracked)) {
                return false;
            }
            next_map[EncodeBindingKey(ColumnBinding(proj->table_index, c))] = tracked;
        }
        slot_map = std::move(next_map);
    }

    // Validate orders: orders[0] = count DESC; optional orders[1] = key ASC (NULLS LAST or non-null).
    TopNTrackedSlot ord0;
    if (!topn.orders[0].expression ||
        !ResolveTopNUpperExpr(*topn.orders[0].expression, slot_map, ord0) ||
        !ord0.is_count || topn.orders[0].type != OrderType::DESCENDING) {
        return false;
    }
    if (topn.orders.size() == 2) {
        TopNTrackedSlot ord1;
        if (!topn.orders[1].expression ||
            !ResolveTopNUpperExpr(*topn.orders[1].expression, slot_map, ord1) ||
            ord1.is_count || topn.orders[1].type != OrderType::ASCENDING) {
            return false;
        }
        if (!EffectiveNullOrderIsLast(ctx, topn.orders[1].null_order, OrderType::ASCENDING)) {
            bool proven_no_null = false;
            if (table_ptr && get_ptr) {
                const auto &cids = get_ptr->GetColumnIds();
                for (size_t i = 0; i < cids.size(); ++i) {
                    const auto &cid = cids[i];
                    if (cid.IsVirtualColumn() || cid.IsRowIdColumn() || cid.IsEmptyColumn()) {
                        continue;
                    }
                    const auto &cdef = table_ptr->GetColumn(cid.ToLogical());
                    if (static_cast<uint32_t>(cdef.StorageOid()) == spec->keys[0].gpu_key.col_id) {
                        auto stats = table_ptr->GetStatistics(
                            ctx, NumericCast<column_t>(cid.GetPrimaryIndex()));
                        if (stats && !stats->CanHaveNull()) {
                            proven_no_null = true;
                        }
                        break;
                    }
                }
            }
            if (!proven_no_null) {
                return false;
            }
        }
    }

    vector<ColumnBinding> topn_bindings = topn.GetColumnBindings();
    vector<LogicalType> topn_types = topn.types;
    if (topn_bindings.size() != topn_types.size() || topn_bindings.empty()) {
        return false;
    }

    spec->is_topn_count = true;
    spec->topn_limit = static_cast<uint32_t>(topn.limit);
    spec->topn_offset = static_cast<uint32_t>(topn.offset);
    spec->topn_has_filter_ne = has_filter_ne;
    spec->topn_filter_ne_val = filter_ne_val;
    spec->topn_key_storage_oid = spec->keys[0].gpu_key.col_id;
    spec->topn_key_col_type = spec->keys[0].col_type;
    spec->topn_outputs.reserve(topn_bindings.size());

    for (idx_t i = 0; i < topn_bindings.size(); ++i) {
        auto it = slot_map.find(EncodeBindingKey(topn_bindings[i]));
        if (it == slot_map.end() || !it->second.valid) {
            return false;
        }
        SubtreeMultiAggTopNSlot slot;
        slot.is_count = it->second.is_count;
        slot.output_type = topn_types[i];
        slot.compress_integral = it->second.compress_integral;
        slot.compress_min_val = it->second.compress_min_val;
        if (!slot.is_count && !slot.compress_integral &&
            !IsSupportedFixedColumnType(slot.output_type.id())) {
            return false;
        }
        if (slot.is_count && slot.output_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        spec->topn_outputs.push_back(std::move(slot));
    }

    spec_out = spec;
    bindings_out = std::move(topn_bindings);
    types_out = std::move(topn_types);
    estimated_rows_out = topn.limit;
    return true;
}

} // namespace

// ============================================================================
// 5. Public Matcher Entrypoint
// ============================================================================

bool TryMatchLeafSubtreeMultiAgg(ClientContext &context, LogicalOperator &op,
                                 shared_ptr<const FragmentSubtreeMultiAggSpec> &spec_out,
                                 vector<ColumnBinding> &bindings_out,
                                 vector<LogicalType> &types_out,
                                 idx_t &estimated_rows_out) {
    spec_out.reset();
    bindings_out.clear();
    types_out.clear();
    estimated_rows_out = 0;

    if (op.type != LogicalOperatorType::LOGICAL_TOP_N &&
        op.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return false;
    }
    if (!SubtreeMultiAggPushdownEnabled()) {
        return false;
    }
    if (GetTenzzaExecutionMode(context) != TenzzaExecutionMode::AUTO || IsTenzzaRequired(context)) {
        return false;
    }
    if (!DeviceAllowsGpu0(context)) {
        return false;
    }
    if (!SubtreeMultiAggForceCpuFallback() && !ResolveSubtreeGpuStore()) {
        return false;
    }

    const uint64_t min_rows = SubtreeMultiAggMinRows();
    try {
        if (op.type == LogicalOperatorType::LOGICAL_TOP_N) {
            return TryMatchTopNCountSubtree(context, op, min_rows, spec_out, bindings_out,
                                            types_out, estimated_rows_out);
        }
        return TryMatchMultiAggSubtree(context, op, min_rows, spec_out, bindings_out, types_out,
                                       estimated_rows_out);
    } catch (...) {
        spec_out.reset();
        bindings_out.clear();
        types_out.clear();
        estimated_rows_out = 0;
        return false;
    }
}

} // namespace tenzza
} // namespace duckdb
