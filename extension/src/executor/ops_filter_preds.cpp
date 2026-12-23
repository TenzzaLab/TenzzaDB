// SPDX-License-Identifier: Apache-2.0
// Cost-ordered predicate classification, StoreRef empty-string predicates, and staged conjunction evaluation.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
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
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

bool IsLowCardFlagTypeId(LogicalTypeId tid) {
    return tid == LogicalTypeId::BOOLEAN || tid == LogicalTypeId::TINYINT ||
           tid == LogicalTypeId::UTINYINT;
}

bool IsTrivialFlagScalarConst(const Expression &expr) {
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

bool IsNonNullBoundConst(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    return !expr.Cast<BoundConstantExpression>().value.IsNull();
}

bool TryExtractSimpleFixedColType(const Expression &expr, LogicalType &col_type_out) {
    const Expression *cur = &expr;
    while (cur != nullptr && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child || bc.child->return_type.id() == LogicalTypeId::VARCHAR) {
            return false;
        }
        cur = bc.child.get();
    }
    if (cur == nullptr || (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
                           cur->GetExpressionClass() != ExpressionClass::BOUND_REF)) {
        return false;
    }
    if (cur->return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    col_type_out = cur->return_type;
    return true;
}

bool ExprTouchesVarcharType(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprTouchesVarcharType(child)) {
            found = true;
        }
    });
    return found;
}

bool IsPositiveStringPatternFn(const std::string &lname) {
    return lname == "~~" || lname == "~~*" || lname == "like_escape" || lname == "ilike_escape" ||
           lname == "contains" || lname == "prefix" || lname == "suffix" ||
           lname == "starts_with" || lname == "regexp_matches" || lname == "regexp_full_match";
}

bool IsNegatedStringPatternFn(const std::string &lname) {
    return lname == "!~~" || lname == "!~~*" || lname == "not_like_escape" ||
           lname == "not_ilike_escape";
}

bool IsRegexOrUnicodeCaseOrIlikeFn(const std::string &lname) {
    return lname == "~~*" || lname == "!~~*" || lname == "ilike_escape" ||
           lname == "not_ilike_escape" || lname == "regexp_matches" ||
           lname == "regexp_full_match" || lname == "regexp_extract" ||
           lname == "regexp_extract_all" || lname == "regexp_replace" ||
           lname == "regexp_split_to_array" || lname == "lower" || lname == "upper" ||
           lname == "lcase" || lname == "ucase" || lname == "nfc_normalize" ||
           lname == "strip_accents";
}

bool ExprHasRegexOrUnicodeCaseOrIlike(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const std::string lname =
            StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name);
        if (IsRegexOrUnicodeCaseOrIlikeFn(lname)) {
            return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprHasRegexOrUnicodeCaseOrIlike(child)) {
            found = true;
        }
    });
    return found;
}

bool IsLosslessWideningCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst) {
        return true;
    }
    const LogicalTypeId s = src.id();
    const LogicalTypeId d = dst.id();
    if (d == LogicalTypeId::DOUBLE) {
        return s == LogicalTypeId::FLOAT || s == LogicalTypeId::TINYINT ||
               s == LogicalTypeId::SMALLINT || s == LogicalTypeId::INTEGER ||
               s == LogicalTypeId::BIGINT || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER ||
               s == LogicalTypeId::UBIGINT;
    }
    if (d == LogicalTypeId::BIGINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::INTEGER) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::SMALLINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::UTINYINT;
    }
    if (d == LogicalTypeId::UBIGINT) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::UINTEGER) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::TIMESTAMP) {
        return s == LogicalTypeId::DATE;
    }
    return false;
}

// Conservative SQL error-safety detector: returns true if evaluating `expr` on rows that a
// guarding predicate would have filtered out could throw a runtime error (division, modulo,
// narrowing/string cast, overflow-checked integer arithmetic, domain-restricted math, etc.).
bool PredMayThrowAtRuntime(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
        if (!bc.try_cast && bc.child && !IsLosslessWideningCast(bc.child->return_type, bc.return_type)) {
            return true;
        }
        return bc.child && PredMayThrowAtRuntime(*bc.child);
    }
    if (expr.CanThrow()) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "/" || lname == "//" || lname == "%" || lname == "div" || lname == "mod" ||
            lname == "fdiv" || lname == "fmod" || lname == "pow" || lname == "power" ||
            lname == "sqrt" || lname == "ln" || lname == "log" || lname == "log2" ||
            lname == "log10" || lname == "asin" || lname == "acos" || lname == "acosh" ||
            lname == "atanh" || lname == "factorial" || lname == "strptime" ||
            lname == "epoch_ms" || lname == "date_diff" || lname == "datediff" ||
            lname == "list_extract" || lname == "array_extract" || lname == "element_at" ||
            lname == "json_extract" || lname == "error" || lname == "assert_true") {
            return true;
        }
        if ((lname == "+" || lname == "-" || lname == "*") &&
            (fn.return_type.IsIntegral() || fn.return_type.id() == LogicalTypeId::DECIMAL)) {
            return true;
        }
        if ((lname == "regexp_matches" || lname == "regexp_full_match" ||
             lname == "regexp_extract" || lname == "regexp_replace") &&
            fn.children.size() >= 2u && fn.children[1] &&
            fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return true;
        }
    }
    bool risky = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!risky && PredMayThrowAtRuntime(child)) {
            risky = true;
        }
    });
    return risky;
}

thread_local const std::vector<uint8_t> *g_tls_filter_col_enc_hints = nullptr;

enum FilterColEncLocal : uint8_t {
    FENC_UNKNOWN = 0u,
    FENC_FIXED_CONST_RLE = 1u,
    FENC_FIXED_BITPACKED = 2u,
    FENC_FIXED_FLAT = 3u,
    FENC_VARCHAR_DICT = 4u,
    FENC_VARCHAR_RAW_FSST = 5u
};

uint8_t ResolveFilterSlotEncoding(size_t slot, const DeviceTable &input,
                                  const std::vector<uint64_t> &col_est_bytes) {
    if (g_tls_filter_col_enc_hints != nullptr && slot < g_tls_filter_col_enc_hints->size()) {
        const uint8_t hinted = (*g_tls_filter_col_enc_hints)[slot];
        if (hinted != FENC_UNKNOWN) {
            return hinted;
        }
    }
    if (slot >= input.columns.size()) {
        return FENC_UNKNOWN;
    }
    const DeviceColumn &col = input.columns[slot];
    const uint64_t sb = (slot < col_est_bytes.size()) ? col_est_bytes[slot] : 0ULL;
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            return FENC_VARCHAR_DICT;
        }
        if (col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && col.IsDirectStoreRef() &&
            sb > 0ULL && input.row_count > 0ULL && sb <= input.row_count * 4ULL) {
            return FENC_VARCHAR_DICT;
        }
        return FENC_VARCHAR_RAW_FSST;
    }
    if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        const uint64_t flat_bytes = input.row_count * DTypeElementBytes(col.dtype);
        if (sb > 0ULL && flat_bytes > 0ULL && sb * 16ULL <= flat_bytes) {
            return FENC_FIXED_CONST_RLE;
        }
        return FENC_FIXED_BITPACKED;
    }
    return FENC_FIXED_FLAT;
}

struct CostOrderedPred {
    int hw_cost_x10;
    int tier;
    int sub_rank;
    uint64_t est_bytes;
    size_t orig_idx;
    bool touches_varchar;
    bool has_compressed_varchar;
    bool may_throw;
    const Expression *expr;
    std::vector<size_t> ref_slots;

    CostOrderedPred()
        : hw_cost_x10(12),
          tier(2),
          sub_rank(0),
          est_bytes(0ULL),
          orig_idx(0u),
          touches_varchar(false),
          has_compressed_varchar(false),
          may_throw(false),
          expr(nullptr) {}
};

CostOrderedPred ClassifyCostOrderedPred(const Expression &expr, size_t orig_idx,
                                        const DeviceTable &input,
                                        const std::vector<uint64_t> &col_est_bytes,
                                        const std::vector<size_t> &ref_slots) {
    CostOrderedPred r;
    r.orig_idx = orig_idx;
    r.expr = &expr;
    r.ref_slots = ref_slots;
    r.may_throw = PredMayThrowAtRuntime(expr);

    bool touches_vc = ExprTouchesVarcharType(expr);
    bool has_comp_vc = false;
    uint64_t vc_bytes = 0ULL;
    uint64_t fixed_bytes = 0ULL;
    uint8_t worst_fixed_enc = FENC_FIXED_CONST_RLE;
    bool any_fixed_slot = false;
    bool all_vc_dict = true;
    bool any_vc_slot = false;
    for (size_t i = 0u; i < ref_slots.size(); ++i) {
        const size_t s = ref_slots[i];
        const uint64_t sb = (s < col_est_bytes.size()) ? col_est_bytes[s] : 0ULL;
        const uint8_t enc = ResolveFilterSlotEncoding(s, input, col_est_bytes);
        if (s < input.columns.size() && input.columns[s].dtype == TENZZA_DTYPE_VARCHAR) {
            touches_vc = true;
            any_vc_slot = true;
            const TenzzaColumnStorageKind sk = input.columns[s].storage_kind;
            if (input.columns[s].IsDirectStoreRef() &&
                (sk == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                 sk == TENZZA_STORAGE_VARCHAR_DICT_REF)) {
                has_comp_vc = true;
            }
            if (enc != FENC_VARCHAR_DICT) {
                all_vc_dict = false;
            }
            vc_bytes += sb;
        } else {
            any_fixed_slot = true;
            if (enc == FENC_FIXED_FLAT) {
                worst_fixed_enc = FENC_FIXED_FLAT;
            } else if (enc == FENC_FIXED_BITPACKED && worst_fixed_enc < FENC_FIXED_BITPACKED) {
                worst_fixed_enc = FENC_FIXED_BITPACKED;
            }
            fixed_bytes += sb;
        }
    }
    if (!any_fixed_slot) {
        worst_fixed_enc = FENC_FIXED_FLAT;
    }
    if (!any_vc_slot) {
        all_vc_dict = false;
    }
    r.touches_varchar = touches_vc;
    r.has_compressed_varchar = has_comp_vc;
    r.est_bytes = touches_vc ? vc_bytes : fixed_bytes;

    const ExpressionClass cls = expr.GetExpressionClass();
    if (touches_vc) {
        const bool is_regex_or_ilike = ExprHasRegexOrUnicodeCaseOrIlike(expr);
        // Tier 3: cheap VARCHAR comparison / null check ordered by encoding then ascending bytes.
        if (!is_regex_or_ilike && cls == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
            const bool lhs_col_rhs_const =
                cmp.left && cmp.right && (UnwrapStrictColArg(*cmp.left) != nullptr) &&
                IsNonNullBoundConst(*cmp.right);
            const bool rhs_col_lhs_const =
                cmp.left && cmp.right && (UnwrapStrictColArg(*cmp.right) != nullptr) &&
                IsNonNullBoundConst(*cmp.left);
            if (lhs_col_rhs_const || rhs_col_lhs_const) {
                r.tier = 3;
                r.hw_cost_x10 = all_vc_dict ? 20 : 60;
                const ExpressionType et = cmp.GetExpressionType();
                if (et == ExpressionType::COMPARE_EQUAL) {
                    r.sub_rank = 0;
                } else if (et == ExpressionType::COMPARE_NOTEQUAL) {
                    r.sub_rank = 1;
                } else {
                    r.sub_rank = 2;
                }
                return r;
            }
        }
        if (!is_regex_or_ilike && cls == ExpressionClass::BOUND_OPERATOR &&
            (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
             expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL)) {
            r.tier = 3;
            r.hw_cost_x10 = all_vc_dict ? 20 : 50;
            r.sub_rank = 2;
            return r;
        }
        // Tier 4+: VARCHAR pattern/substring/regex/ILIKE predicates strictly ordered by
        // GPU hardware cost: Dict (25) < Flat/FSST LIKE (80) < Regex/Unicode-case/ILIKE (140..150).
        r.tier = is_regex_or_ilike ? 5 : 4;
        r.hw_cost_x10 = is_regex_or_ilike ? (all_vc_dict ? 140 : 150) : (all_vc_dict ? 25 : 80);
        r.sub_rank = 2;
        if (cls == ExpressionClass::BOUND_FUNCTION) {
            const std::string lname =
                StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name);
            if (IsPositiveStringPatternFn(lname)) {
                r.sub_rank = 0;
            } else if (IsNegatedStringPatternFn(lname)) {
                r.sub_rank = 1;
            }
        } else if (cls == ExpressionClass::BOUND_OPERATOR &&
                   expr.GetExpressionType() == ExpressionType::OPERATOR_NOT) {
            const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] &&
                op.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const std::string lname =
                    StringUtil::Lower(op.children[0]->Cast<BoundFunctionExpression>().function.name);
                if (IsPositiveStringPatternFn(lname)) {
                    r.sub_rank = 1;
                } else if (IsNegatedStringPatternFn(lname)) {
                    r.sub_rank = 0;
                }
            }
        }
        return r;
    }

    // Fixed-width predicates: hardware cost follows exact storage encoding order:
    //   CONST/RLE (5) -> BP_FOR/DELTA_FOR (10) -> Flat Fixed (12),
    // with selectivity tier (0 = selective eq/small IN, 1 = range/flag/ineq, 2 = general fixed).
    const int base_fixed_cost = (worst_fixed_enc == FENC_FIXED_CONST_RLE)
                                    ? 5
                                    : ((worst_fixed_enc == FENC_FIXED_BITPACKED) ? 10 : 12);
    r.hw_cost_x10 = base_fixed_cost;
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        LogicalType col_t;
        const Expression *const_side = nullptr;
        bool is_col_const = false;
        if (cmp.left && cmp.right) {
            if (TryExtractSimpleFixedColType(*cmp.left, col_t) && IsNonNullBoundConst(*cmp.right)) {
                is_col_const = true;
                const_side = cmp.right.get();
            } else if (TryExtractSimpleFixedColType(*cmp.right, col_t) &&
                       IsNonNullBoundConst(*cmp.left)) {
                is_col_const = true;
                const_side = cmp.left.get();
            }
        }
        if (is_col_const && et == ExpressionType::COMPARE_EQUAL) {
            const LogicalTypeId cid = col_t.id();
            const bool is_flag_val = (const_side != nullptr && IsTrivialFlagScalarConst(*const_side));
            if (!IsLowCardFlagTypeId(cid) && !is_flag_val) {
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
        if (is_col_const && et == ExpressionType::COMPARE_NOTEQUAL) {
            r.tier = 1;
            r.sub_rank = 2;
            return r;
        }
        r.tier = 2;
        r.hw_cost_x10 = base_fixed_cost + 2;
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
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u &&
            op.children.size() <= 9u && op.children[0]) {
            LogicalType col_t;
            if (TryExtractSimpleFixedColType(*op.children[0], col_t) &&
                !IsLowCardFlagTypeId(col_t.id())) {
                bool all_const = true;
                bool any_non_flag = false;
                for (size_t i = 1u; i < op.children.size(); ++i) {
                    if (!op.children[i] || !IsNonNullBoundConst(*op.children[i])) {
                        all_const = false;
                        break;
                    }
                    if (!IsTrivialFlagScalarConst(*op.children[i])) {
                        any_non_flag = true;
                    }
                }
                if (all_const) {
                    r.tier = any_non_flag ? 0 : 1;
                    r.sub_rank = any_non_flag ? 3 : 2;
                    return r;
                }
            }
        }
        if (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL ||
            et == ExpressionType::COMPARE_NOT_IN) {
            r.tier = 1;
            r.sub_rank = 2;
            return r;
        }
    }

    r.tier = 2;
    r.hw_cost_x10 = base_fixed_cost + 2;
    r.sub_rank = 0;
    return r;
}

enum StoreVarcharZeroLenPredKind {
    SVZ_NONE = 0,
    SVZ_NONEMPTY = 1,
    SVZ_EMPTY = 2,
    SVZ_IS_NOT_NULL = 3,
    SVZ_IS_NULL = 4
};

struct StoreVarcharZeroLenPredSpec {
    StoreVarcharZeroLenPredKind kind;
    size_t slot;

    StoreVarcharZeroLenPredSpec() : kind(SVZ_NONE), slot(0u) {}
};

bool TryMatchStoreVarcharZeroLenOrNullPred(
    const Expression &expr, const DeviceTable &input,
    const std::unordered_map<uint64_t, size_t> &bind_to_slot,
    StoreVarcharZeroLenPredSpec &spec_out) {
    spec_out = StoreVarcharZeroLenPredSpec();

    auto resolve_vc_store_slot = [&](const Expression &ex, size_t &slot_out) -> bool {
        const ExpressionClass cls = ex.GetExpressionClass();
        size_t slot = 0u;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_slot.find(PackBindingKey(cr.binding));
            if (it == bind_to_slot.end()) {
                return false;
            }
            slot = it->second;
        } else if (cls == ExpressionClass::BOUND_REF) {
            slot = static_cast<size_t>(ex.Cast<BoundReferenceExpression>().index);
        } else {
            return false;
        }
        if (slot >= input.columns.size()) {
            return false;
        }
        const DeviceColumn &col = input.columns[slot];
        if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsStoreRef() ||
            col.logical_type != ex.return_type ||
            col.logical_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        slot_out = slot;
        return true;
    };

    auto is_empty_varchar_lit = [](const Expression &ex) -> bool {
        if (ex.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const Value &v = ex.Cast<BoundConstantExpression>().value;
        return !v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR &&
               StringValue::Get(v).empty();
    };

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            return false;
        }
        const ExpressionType et = cmp.GetExpressionType();
        size_t slot = 0u;
        if (resolve_vc_store_slot(*cmp.left, slot) && is_empty_varchar_lit(*cmp.right)) {
            if (et == ExpressionType::COMPARE_NOTEQUAL ||
                et == ExpressionType::COMPARE_GREATERTHAN) {
                spec_out.kind = SVZ_NONEMPTY;
                spec_out.slot = slot;
                return true;
            }
            if (et == ExpressionType::COMPARE_EQUAL ||
                et == ExpressionType::COMPARE_LESSTHANOREQUALTO) {
                spec_out.kind = SVZ_EMPTY;
                spec_out.slot = slot;
                return true;
            }
        } else if (is_empty_varchar_lit(*cmp.left) && resolve_vc_store_slot(*cmp.right, slot)) {
            if (et == ExpressionType::COMPARE_NOTEQUAL ||
                et == ExpressionType::COMPARE_LESSTHAN) {
                spec_out.kind = SVZ_NONEMPTY;
                spec_out.slot = slot;
                return true;
            }
            if (et == ExpressionType::COMPARE_EQUAL ||
                et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
                spec_out.kind = SVZ_EMPTY;
                spec_out.slot = slot;
                return true;
            }
        }
        return false;
    }

    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.children.size() != 1u || !op.children[0]) {
            return false;
        }
        const ExpressionType et = op.GetExpressionType();
        size_t slot = 0u;
        if ((et == ExpressionType::OPERATOR_IS_NOT_NULL ||
             et == ExpressionType::OPERATOR_IS_NULL) &&
            resolve_vc_store_slot(*op.children[0], slot)) {
            spec_out.kind =
                (et == ExpressionType::OPERATOR_IS_NOT_NULL) ? SVZ_IS_NOT_NULL : SVZ_IS_NULL;
            spec_out.slot = slot;
            return true;
        }
    }
    return false;
}

} // namespace

namespace ops_detail {

// Evaluates a single top-level WHERE/FILTER empty-string comparison (`col <> ''`, `col = ''`,
// `col > ''`, `col <= ''`, or commuted literal-on-left) on a resident VARCHAR_NATIVE_REF column
// directly into a packed LSB-first filter bitmask via S1 Mode A (zero BOOL materialization).
// MUST ONLY be invoked in filter contexts where SQL NULL and FALSE both filter the row out.
bool TryEvalSingleVNativeEmptyPredToBitmask(ExecRuntimeState &state,
                                            const DeviceTable &input, const Expression &expr,
                                            DeviceBuffer &bitmask_out) {
    if (input.row_count == 0ULL || state.disable_specializations) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "str.s1_compressed") {
        return false;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        return false;
    }
    const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
    if (!cmp.left || !cmp.right) {
        return false;
    }

    auto resolve_vnative_slot = [&](const Expression &ex, size_t &slot_out) -> bool {
        const ExpressionClass cls = ex.GetExpressionClass();
        size_t slot = 0u;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            idx_t found_idx = 0;
            if (!input.FindColumnByBinding(cr.binding, found_idx)) {
                return false;
            }
            slot = static_cast<size_t>(found_idx);
        } else if (cls == ExpressionClass::BOUND_REF) {
            slot = static_cast<size_t>(ex.Cast<BoundReferenceExpression>().index);
        } else {
            return false;
        }
        if (slot >= input.columns.size()) {
            return false;
        }
        const DeviceColumn &col = input.columns[slot];
        if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef() ||
            col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
            col.row_count != input.row_count ||
            col.logical_type.id() != LogicalTypeId::VARCHAR ||
            col.logical_type != ex.return_type) {
            return false;
        }
        slot_out = slot;
        return true;
    };

    auto is_empty_varchar_lit = [](const Expression &ex) -> bool {
        if (ex.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const Value &v = ex.Cast<BoundConstantExpression>().value;
        return !v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR &&
               StringValue::Get(v).empty();
    };

    const ExpressionType et = cmp.GetExpressionType();
    size_t slot = 0u;
    bool want_non_empty = false;
    bool matched = false;
    if (resolve_vnative_slot(*cmp.left, slot) && is_empty_varchar_lit(*cmp.right)) {
        if (et == ExpressionType::COMPARE_NOTEQUAL ||
            et == ExpressionType::COMPARE_GREATERTHAN) {
            want_non_empty = true;
            matched = true;
        } else if (et == ExpressionType::COMPARE_EQUAL ||
                   et == ExpressionType::COMPARE_LESSTHANOREQUALTO) {
            want_non_empty = false;
            matched = true;
        }
    } else if (is_empty_varchar_lit(*cmp.left) && resolve_vnative_slot(*cmp.right, slot)) {
        if (et == ExpressionType::COMPARE_NOTEQUAL || et == ExpressionType::COMPARE_LESSTHAN) {
            want_non_empty = true;
            matched = true;
        } else if (et == ExpressionType::COMPARE_EQUAL ||
                   et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            want_non_empty = false;
            matched = true;
        }
    }
    if (!matched) {
        return false;
    }

    CheckNonBinaryCollationOrThrow(expr);
    CheckNonBinaryCollationInTypeOrThrow(input.columns[slot].logical_type);
    if (!TryEvalVNativeEmptyPredToBitmaskOnGpu(input.columns[slot], want_non_empty,
                                               state.device_id, bitmask_out)) {
        return false;
    }
    state.RecordVariant("str.s1_compressed", "filtered_string_contains_count");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalSingleVNativeEmptyPredListToBitmask(ExecRuntimeState &state,
                                                const DeviceTable &input,
                                                const vector<unique_ptr<Expression>> &predicates,
                                                DeviceBuffer &bitmask_out) {
    if (input.row_count == 0ULL || predicates.empty()) {
        return false;
    }
    std::vector<const Expression *> flat;
    flat.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) {
        if (!predicates[i]) {
            return false;
        }
        FlattenConjunctionAndExprs(*predicates[i], flat);
    }
    if (flat.size() != 1u || flat[0] == nullptr) {
        return false;
    }
    return TryEvalSingleVNativeEmptyPredToBitmask(state, input, *flat[0], bitmask_out);
}

} // namespace ops_detail

namespace {

// Evaluates zero-length or NULL predicates (`col <> ''`, `col = ''`, `col > ''`, `col <= ''`,
// `col IS [NOT] NULL`) directly on a compacted row-ID subset over a compressed VARCHAR store-ref
// using metadata-only Mode A gather (`data=nullptr, offsets=nullptr`): reads only lengths/validity
// for `cur_surv` rows with zero string-byte copying and zero full-table broadcast.
bool TryEvalIndexedStoreVarcharZeroLenOrNullPred(ExecRuntimeState &state,
                                                 const DeviceColumn &col,
                                                 StoreVarcharZeroLenPredKind kind,
                                                 DeviceBuffer &cur_ids, uint64_t &cur_surv) {
    if (cur_surv == 0ULL) {
        return true;
    }
    if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef() || cur_ids.Empty()) {
        return false;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceBuffer d_lengths(cur_surv * sizeof(uint32_t), state.device_id);
    const uint64_t words = BitmaskWordCount(cur_surv);
    DeviceBuffer d_valid(words * sizeof(uint64_t), state.device_id);

    const TenzzaColumnView src_view = col.MakeView();
    TenzzaColumnView probe_view;
    std::memset(&probe_view, 0, sizeof(probe_view));
    probe_view.d_data = nullptr;
    probe_view.d_offs = nullptr;
    probe_view.d_lens = d_lengths.As<uint32_t>();
    probe_view.d_valid_bits = d_valid.As<uint64_t>();
    probe_view.row_count = cur_surv;
    probe_view.dtype = TENZZA_DTYPE_VARCHAR;
    probe_view.storage_kind = TENZZA_STORAGE_FLAT;
    probe_view.byte_count = 0ULL;

    const int32_t rc = papi.gather(&src_view, cur_ids.As<int32_t>(), cur_surv, 0u, &probe_view,
                                   state.device_id);
    if (rc != TENZZA_PRIM_OK) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);
    const bool has_nulls = (probe_view.has_nulls != 0u);
    const uint64_t total_bytes = probe_view.byte_count;

    auto remap_cur_ids = [&](const DeviceBuffer &d_sub_ids, uint64_t next_surv) {
        if (next_surv == 0ULL) {
            cur_ids.Reset();
            cur_surv = 0ULL;
            return;
        }
        if (next_surv == cur_surv) {
            return;
        }
        DeviceBuffer d_mapped(next_surv * sizeof(uint32_t), state.device_id);
        TenzzaColumnView src_ids_v;
        std::memset(&src_ids_v, 0, sizeof(src_ids_v));
        src_ids_v.d_data = cur_ids.Data();
        src_ids_v.row_count = cur_surv;
        src_ids_v.dtype = TENZZA_DTYPE_U32;
        src_ids_v.storage_kind = TENZZA_STORAGE_FLAT;

        TenzzaColumnView dst_ids_v;
        std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
        dst_ids_v.d_data = d_mapped.Data();
        dst_ids_v.row_count = next_surv;
        dst_ids_v.dtype = TENZZA_DTYPE_U32;
        dst_ids_v.storage_kind = TENZZA_STORAGE_FLAT;

        CheckPrimStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(), next_surv, 0u, &dst_ids_v,
                                   state.device_id),
                       "CostOrderedConj:svz_map_sub_ids");
        state.RecordKernelLaunch(1ULL);
        cur_ids = std::move(d_mapped);
        cur_surv = next_surv;
    };

    if (kind == SVZ_IS_NOT_NULL) {
        if (!has_nulls) {
            return true;
        }
        DeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
        uint64_t next_surv = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, d_valid.As<uint64_t>(), cur_surv,
                                           d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
                       "CostOrderedConj:svz_is_not_null");
        state.RecordKernelLaunch(1ULL);
        remap_cur_ids(d_sub_ids, next_surv);
        return true;
    }

    if (kind == SVZ_IS_NULL) {
        if (!has_nulls) {
            cur_ids.Reset();
            cur_surv = 0ULL;
            return true;
        }
        DeviceBuffer d_inv(words * sizeof(uint64_t), state.device_id);
        TenzzaColumnView v_in;
        std::memset(&v_in, 0, sizeof(v_in));
        v_in.d_valid_bits = d_valid.As<uint64_t>();
        v_in.row_count = cur_surv;
        v_in.dtype = TENZZA_DTYPE_U8;
        v_in.storage_kind = TENZZA_STORAGE_FLAT;
        v_in.has_nulls = 1u;

        TenzzaColumnView v_out;
        std::memset(&v_out, 0, sizeof(v_out));
        v_out.d_valid_bits = d_inv.As<uint64_t>();
        v_out.row_count = cur_surv;
        v_out.dtype = TENZZA_DTYPE_U8;
        v_out.storage_kind = TENZZA_STORAGE_FLAT;
        v_out.has_nulls = 1u;

        CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_NOT, nullptr, &v_in, nullptr,
                                              0LL, 0LL, &v_out, state.device_id),
                       "CostOrderedConj:svz_validity_not");
        state.RecordKernelLaunch(1ULL);

        DeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
        uint64_t next_surv = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, d_inv.As<uint64_t>(), cur_surv,
                                           d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
                       "CostOrderedConj:svz_is_null");
        state.RecordKernelLaunch(1ULL);
        remap_cur_ids(d_sub_ids, next_surv);
        return true;
    }

    if (kind == SVZ_NONEMPTY && total_bytes == 0ULL) {
        cur_ids.Reset();
        cur_surv = 0ULL;
        return true;
    }
    if (kind == SVZ_EMPTY && !has_nulls && total_bytes == 0ULL) {
        return true;
    }

    // GatherStoreVarcharMetaKernel stores length 0 for both SQL NULLs and "".
    // For SVZ_NONEMPTY, `len != 0u` is bit-exact without checking validity;
    // for SVZ_EMPTY, attach `d_valid` when `has_nulls` so NULLs evaluate to SQL NULL.
    DeviceColumn len_col;
    len_col.logical_type = LogicalType::UINTEGER;
    len_col.dtype = TENZZA_DTYPE_U32;
    len_col.row_count = cur_surv;
    len_col.device_id = state.device_id;
    len_col.data = std::move(d_lengths);
    if (kind == SVZ_EMPTY && has_nulls) {
        len_col.valid_bits = std::move(d_valid);
        len_col.has_nulls = true;
    } else {
        len_col.has_nulls = false;
    }

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;

    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_U32;

    prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_U32;
    prog.instructions[1].imm_u64 = 0ULL;

    prog.instructions[2].opcode =
        (kind == SVZ_NONEMPTY) ? TENZZA_EOP_NOT_EQUAL : TENZZA_EOP_EQUAL;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_BOOL;

    std::vector<const DeviceColumn *> ins(1u, &len_col);
    DeviceColumn sub_mask = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);

    DeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
    uint64_t next_surv = 0ULL;
    CheckPrimStatus(
        papi.select_nonzero(sub_mask.data.As<uint8_t>(),
                            sub_mask.has_nulls ? sub_mask.valid_bits.As<uint64_t>() : nullptr,
                            cur_surv, d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
        "CostOrderedConj:svz_select_nonzero");
    state.RecordKernelLaunch(1ULL);
    remap_cur_ids(d_sub_ids, next_surv);
    return true;
}

} // namespace

namespace ops_detail {

const std::vector<uint8_t> *SwapFilterColEncHintsTls(const std::vector<uint8_t> *next) {
    const std::vector<uint8_t> *prev = g_tls_filter_col_enc_hints;
    g_tls_filter_col_enc_hints = next;
    return prev;
}

// Encoding-aware 6-tier GPU hardware cost-ordered staged conjunction evaluator with strict
// SQL error-safety (potentially-throwing predicates always trail non-throwing guards and run
// strictly on surviving rows) and selective short-circuiting.
CostOrderedConjResult TryEvalCostOrderedConjunctionOnGpu(
    ExecRuntimeState &state, const DeviceTable &input,
    const vector<unique_ptr<Expression>> &predicates, ExprLoweringSite site,
    const std::vector<uint64_t> &col_est_bytes, const DeviceBuffer *d_init_ids_or_null,
    uint64_t init_ids_count, const DeviceBuffer *init_bitmask_or_null,
    bool has_init_bitmask_surv, uint64_t init_bitmask_surv,
    const DeviceBuffer *init_cached_ids_or_null, bool skip_final_popcnt) {
    CostOrderedConjResult result;
    const uint64_t n = input.row_count;
    if (!state.forced_variant.empty() || n < 131072ULL ||
        n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || predicates.empty()) {
        return result;
    }

    std::vector<const Expression *> flat_preds;
    flat_preds.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) {
        if (predicates[i]) {
            FlattenConjunctionAndExprs(*predicates[i], flat_preds);
        }
    }
    const bool has_init_ids = (d_init_ids_or_null != nullptr);
    const bool has_init_bits = (!has_init_ids && init_bitmask_or_null != nullptr &&
                                !init_bitmask_or_null->Empty());
    if (flat_preds.empty()) {
        return result;
    }

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(input.bindings.size());
    for (size_t i = 0u; i < input.bindings.size() && i < input.columns.size(); ++i) {
        bind_to_slot[PackBindingKey(input.bindings[i])] = i;
    }

    std::vector<CostOrderedPred> ranked;
    ranked.reserve(flat_preds.size());
    for (size_t i = 0u; i < flat_preds.size(); ++i) {
        const Expression *pe = flat_preds[i];
        if (!pe) {
            return result;
        }
        CheckNonBinaryCollationOrThrow(*pe);
        if (pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) {
            return result;
        }
        std::unordered_set<uint64_t> pbinds;
        std::unordered_set<idx_t> prefs;
        bool bad = false;
        if (!CollectExprRefsRecursive(*pe, pbinds, prefs, bad) || bad) {
            return result;
        }
        std::unordered_set<size_t> slot_set;
        for (std::unordered_set<uint64_t>::const_iterator it = pbinds.begin(); it != pbinds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = bind_to_slot.find(*it);
            if (sit == bind_to_slot.end() || sit->second >= input.columns.size()) {
                return result;
            }
            slot_set.insert(sit->second);
        }
        for (std::unordered_set<idx_t>::const_iterator it = prefs.begin(); it != prefs.end();
             ++it) {
            if (*it >= input.columns.size()) {
                return result;
            }
            slot_set.insert(static_cast<size_t>(*it));
        }
        std::vector<size_t> ref_slots(slot_set.begin(), slot_set.end());
        std::sort(ref_slots.begin(), ref_slots.end());
        ranked.push_back(ClassifyCostOrderedPred(*pe, i, input, col_est_bytes, ref_slots));
    }

    // Strict GPU hardware-cost ordering with SQL error-safety:
    //   1. All non-throwing predicates precede any potentially-throwing predicate.
    //   2. Potentially-throwing predicates keep their exact original relative order.
    //   3. Non-throwing predicates sort by GPU encoding hardware cost:
    //        CONST/RLE (5) -> BP_FOR/DELTA_FOR (10) -> Flat Fixed (12) ->
    //        Dict VARCHAR (20..25) -> Flat/FSST VARCHAR (50..80) -> Regex/Unicode/ILIKE (140..150),
    //      breaking ties by selectivity tier, sub_rank, ascending bytes, and original index.
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const CostOrderedPred &a, const CostOrderedPred &b) {
                         if (a.may_throw != b.may_throw) {
                             return !a.may_throw;
                         }
                         if (a.may_throw) {
                             return a.orig_idx < b.orig_idx;
                         }
                         if (a.hw_cost_x10 != b.hw_cost_x10) {
                             return a.hw_cost_x10 < b.hw_cost_x10;
                         }
                         if (a.tier != b.tier) {
                             return a.tier < b.tier;
                         }
                         if (a.tier == 3) {
                             if (a.est_bytes != b.est_bytes) {
                                 return a.est_bytes < b.est_bytes;
                             }
                             if (a.sub_rank != b.sub_rank) {
                                 return a.sub_rank < b.sub_rank;
                             }
                             return a.orig_idx < b.orig_idx;
                         }
                         if (a.sub_rank != b.sub_rank) {
                             return a.sub_rank < b.sub_rank;
                         }
                         if (a.est_bytes != b.est_bytes) {
                             return a.est_bytes < b.est_bytes;
                         }
                         return a.orig_idx < b.orig_idx;
                     });

    struct StageUnit {
        int tier;
        int sub_rank;
        bool touches_varchar;
        bool has_compressed_varchar;
        bool has_fused_str_ops;
        bool may_throw;
        size_t str_slot;
        std::vector<LoweredStringOp> str_ops;
        std::vector<const Expression *> preds;
        std::vector<size_t> ref_slots;

        StageUnit()
            : tier(2),
              sub_rank(0),
              touches_varchar(false),
              has_compressed_varchar(false),
              has_fused_str_ops(false),
              may_throw(false),
              str_slot(0u) {}
    };

    auto merge_slots = [](std::vector<size_t> &dst, const std::vector<size_t> &src_slots) {
        for (size_t i = 0u; i < src_slots.size(); ++i) {
            if (std::find(dst.begin(), dst.end(), src_slots[i]) == dst.end()) {
                dst.push_back(src_slots[i]);
            }
        }
    };

    std::vector<StageUnit> units;
    size_t idx = 0u;

    // Fuse sibling non-throwing cheap fixed-width predicates (=, <, <=, >, >=, BETWEEN, AND, OR,
    // IS [NOT] NULL, small IN) across fixed columns into ONE combined direct-to-bitmask E3/E5
    // program (1 kernel launch, zero 100 MB BOOL alloc, zero GatherColumn). Never fuse a
    // potentially-throwing predicate into this batch.
    {
        StageUnit cheap_fixed_u;
        cheap_fixed_u.tier = 2;
        cheap_fixed_u.touches_varchar = false;
        cheap_fixed_u.has_compressed_varchar = false;
        StageUnit extra_fixed_u;
        extra_fixed_u.tier = 2;
        extra_fixed_u.touches_varchar = false;
        extra_fixed_u.has_compressed_varchar = false;
        while (idx < ranked.size() && !ranked[idx].may_throw && !ranked[idx].touches_varchar) {
            const bool is_cheap = pruner_helpers::IsCheapFusableFixedPred(*ranked[idx].expr);
            StageUnit &dst_u = is_cheap ? cheap_fixed_u : extra_fixed_u;
            if (ranked[idx].tier < dst_u.tier) {
                dst_u.tier = ranked[idx].tier;
            }
            dst_u.preds.push_back(ranked[idx].expr);
            merge_slots(dst_u.ref_slots, ranked[idx].ref_slots);
            ++idx;
        }
        if (!cheap_fixed_u.preds.empty()) {
            units.push_back(std::move(cheap_fixed_u));
        }
        if (!extra_fixed_u.preds.empty()) {
            units.push_back(std::move(extra_fixed_u));
        }
    }

    // Fuse 1..8 non-throwing direct string predicates targeting the SAME column into ONE masked
    // multi-predicate bitmask unit (O(|dict|) on LocalDict/GlobalDict). Keep non-extractable
    // VARCHAR predicates and all potentially-throwing predicates as standalone staged units.
    while (idx < ranked.size()) {
        if (ranked[idx].may_throw) {
            StageUnit tu;
            tu.tier = ranked[idx].tier;
            tu.sub_rank = ranked[idx].sub_rank;
            tu.touches_varchar = ranked[idx].touches_varchar;
            tu.has_compressed_varchar = ranked[idx].has_compressed_varchar;
            tu.may_throw = true;
            tu.preds.push_back(ranked[idx].expr);
            tu.ref_slots = ranked[idx].ref_slots;
            units.push_back(std::move(tu));
            ++idx;
            continue;
        }
        size_t s_slot = 0u;
        LoweredStringOp s_op;
        if (pruner_helpers::TryExtractDirectStringPredOp(*ranked[idx].expr, input, bind_to_slot,
                                                         s_slot, s_op)) {
            size_t merge_u_idx = units.size();
            for (size_t ui = 0u; ui < units.size(); ++ui) {
                if (units[ui].has_fused_str_ops && !units[ui].may_throw &&
                    units[ui].str_slot == s_slot &&
                    units[ui].str_ops.size() < TENZZA_STRING_MASK_PRED_MAX_OPS) {
                    merge_u_idx = ui;
                    break;
                }
            }
            if (merge_u_idx < units.size()) {
                StageUnit &mu = units[merge_u_idx];
                mu.preds.push_back(ranked[idx].expr);
                merge_slots(mu.ref_slots, ranked[idx].ref_slots);
                const bool new_pos =
                    (s_op.op_kind != TENZZA_STR_OP_NEQ && s_op.like_desc.negated == 0u);
                const bool front_neg =
                    !mu.str_ops.empty() &&
                    (mu.str_ops[0].op_kind == TENZZA_STR_OP_NEQ ||
                     mu.str_ops[0].like_desc.negated != 0u);
                mu.str_ops.push_back(std::move(s_op));
                if (new_pos && front_neg) {
                    std::swap(mu.str_ops[0], mu.str_ops.back());
                }
                ++idx;
                continue;
            }
            StageUnit vu;
            vu.tier = ranked[idx].tier;
            vu.sub_rank = ranked[idx].sub_rank;
            vu.touches_varchar = true;
            vu.has_compressed_varchar = ranked[idx].has_compressed_varchar;
            vu.has_fused_str_ops = true;
            vu.str_slot = s_slot;
            vu.str_ops.push_back(std::move(s_op));
            vu.preds.push_back(ranked[idx].expr);
            vu.ref_slots = ranked[idx].ref_slots;
            units.push_back(std::move(vu));
            ++idx;
            continue;
        }
        StageUnit vu;
        vu.tier = ranked[idx].tier;
        vu.sub_rank = ranked[idx].sub_rank;
        vu.touches_varchar = true;
        vu.has_compressed_varchar = ranked[idx].has_compressed_varchar;
        vu.preds.push_back(ranked[idx].expr);
        vu.ref_slots = ranked[idx].ref_slots;
        units.push_back(std::move(vu));
        ++idx;
    }

    bool single_direct_ok = false;
    if (units.size() == 1u && !units[0].may_throw) {
        if (units[0].has_fused_str_ops) {
            single_direct_ok = true;
        } else if (!units[0].touches_varchar && !units[0].preds.empty()) {
            single_direct_ok = true;
            for (size_t i = 0u; i < units[0].preds.size(); ++i) {
                if (!units[0].preds[i] ||
                    !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*units[0].preds[i])) {
                    single_direct_ok = false;
                    break;
                }
            }
        }
    }
    if (units.empty() ||
        (!has_init_ids && !has_init_bits && units.size() < 2u && !single_direct_ok)) {
        return result;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();

    enum ActiveMode { MODE_NONE = 0, MODE_BITMASK = 1, MODE_ROW_IDS = 2 };
    ActiveMode cur_mode = MODE_NONE;
    DeviceBuffer cur_bits;
    DeviceBuffer cur_ids;
    bool have_cur_surv = true;
    uint64_t cur_surv = n;
    const DeviceBuffer *avail_cached_ids = nullptr;

    if (has_init_ids) {
        if (init_ids_count == 0ULL) {
            result.handled = true;
            result.is_row_ids = true;
            result.has_surviving = true;
            result.surviving = 0ULL;
            return result;
        }
        cur_mode = MODE_ROW_IDS;
        cur_ids = d_init_ids_or_null->Share();
        cur_surv = init_ids_count;
        have_cur_surv = true;
    } else if (has_init_bits) {
        cur_mode = MODE_BITMASK;
        cur_bits = init_bitmask_or_null->Share();
        have_cur_surv = has_init_bitmask_surv && init_bitmask_surv <= n;
        cur_surv = have_cur_surv ? init_bitmask_surv : n;
        if (have_cur_surv && cur_surv == 0ULL) {
            result.handled = true;
            result.is_row_ids = true;
            result.has_surviving = true;
            result.surviving = 0ULL;
            return result;
        }
        if (!have_cur_surv) {
            if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                have_cur_surv = true;
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
            }
        }
        if (have_cur_surv && init_cached_ids_or_null != nullptr &&
            !init_cached_ids_or_null->Empty() &&
            cur_surv * sizeof(uint32_t) <= init_cached_ids_or_null->SizeBytes()) {
            avail_cached_ids = init_cached_ids_or_null;
        }
    }

    auto should_subset_eval = [&](const StageUnit &u, uint64_t surv) -> bool {
        if (surv == 0ULL || surv >= n) {
            return false;
        }
        if (!u.touches_varchar) {
            return surv <= 8000000ULL && surv * 8ULL < n;
        }
        if (u.has_compressed_varchar) {
            if (u.tier >= 4) {
                return surv <= 1500000ULL && surv * 50ULL < n;
            }
            return surv <= kDirectVarcharPredMinFixedRows && surv * 50ULL < n;
        }
        return surv <= 300000ULL && surv * 8ULL < n;
    };

    auto can_indexed_svz = [&](const StageUnit &u, uint64_t surv,
                               StoreVarcharZeroLenPredSpec &svz_out) -> bool {
        return u.preds.size() == 1u && u.has_compressed_varchar && surv > 0ULL &&
               surv <= 16000000ULL && surv * 4ULL < n &&
               TryMatchStoreVarcharZeroLenOrNullPred(*u.preds[0], input, bind_to_slot, svz_out);
    };

    auto try_eval_unit_empty_bitmask = [&](const StageUnit &u,
                                           DeviceBuffer &bits_out) -> bool {
        if (state.disable_specializations || u.preds.size() != 1u || !u.has_compressed_varchar ||
            u.preds[0] == nullptr) {
            return false;
        }
        StoreVarcharZeroLenPredSpec svz;
        if (!TryMatchStoreVarcharZeroLenOrNullPred(*u.preds[0], input, bind_to_slot, svz)) {
            return false;
        }
        if (svz.kind != SVZ_NONEMPTY && svz.kind != SVZ_EMPTY) {
            return false;
        }
        const DeviceColumn &vcol = input.columns[svz.slot];
        if (!vcol.IsDirectStoreRef() || vcol.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*u.preds[0]);
        CheckNonBinaryCollationInTypeOrThrow(vcol.logical_type);
        if (!TryEvalVNativeEmptyPredToBitmaskOnGpu(vcol, svz.kind == SVZ_NONEMPTY,
                                                   state.device_id, bits_out)) {
            return false;
        }
        state.RecordVariant("str.s1_compressed", "filtered_string_contains_count");
        state.RecordKernelLaunch(1ULL);
        return true;
    };

    auto eval_unit_on_table = [&](const DeviceTable &tbl,
                                  const StageUnit &u) -> DeviceColumn {
        DeviceColumn mask;
        if (u.preds.size() == 1u) {
            mask = EvaluateExprOnGpu(state, tbl, *u.preds[0], site);
        } else {
            vector<unique_ptr<Expression>> copies;
            copies.reserve(u.preds.size());
            for (size_t i = 0u; i < u.preds.size(); ++i) {
                copies.push_back(u.preds[i]->Copy());
            }
            mask = EvaluateConjunctionOnGpu(state, tbl, copies, site);
        }
        if (mask.IsStoreRef()) {
            EnsureFlatOnGpu(mask, state.device_id);
        }
        if (mask.dtype != TENZZA_DTYPE_BOOL) {
            mask = CastColumnOnGpu(state, mask, LogicalType::BOOLEAN);
        }
        return mask;
    };

    auto transition_bitmask_to_ids = [&]() {
        if (cur_mode != MODE_BITMASK) {
            return;
        }
        if (avail_cached_ids != nullptr && have_cur_surv) {
            cur_ids = avail_cached_ids->Share();
            avail_cached_ids = nullptr;
            cur_bits.Reset();
            cur_mode = MODE_ROW_IDS;
            return;
        }
        const uint64_t alloc_rows =
            (have_cur_surv && cur_surv <= n) ? std::max<uint64_t>(1ULL, cur_surv) : n;
        cur_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        uint64_t selected = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, cur_bits.As<uint64_t>(), n,
                                           cur_ids.As<uint32_t>(), &selected, state.device_id),
                       "CostOrderedConj:bitmask_to_ids");
        state.RecordKernelLaunch(1ULL);
        cur_bits.Reset();
        avail_cached_ids = nullptr;
        cur_surv = selected;
        have_cur_surv = true;
        cur_mode = MODE_ROW_IDS;
    };

    auto compact_ids_with_sub_mask = [&](const DeviceColumn &sub_mask) {
        DeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
        uint64_t next_surv = 0ULL;
        CheckPrimStatus(
            papi.select_nonzero(sub_mask.data.As<uint8_t>(),
                                sub_mask.has_nulls ? sub_mask.valid_bits.As<uint64_t>() : nullptr,
                                cur_surv, d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
            "CostOrderedConj:sub_select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (next_surv == 0ULL) {
            cur_ids.Reset();
            cur_surv = 0ULL;
            have_cur_surv = true;
            return;
        }
        if (next_surv == cur_surv) {
            return;
        }
        DeviceBuffer d_mapped(next_surv * sizeof(uint32_t), state.device_id);
        TenzzaColumnView src_ids_v;
        std::memset(&src_ids_v, 0, sizeof(src_ids_v));
        src_ids_v.d_data = cur_ids.Data();
        src_ids_v.row_count = cur_surv;
        src_ids_v.dtype = TENZZA_DTYPE_U32;
        src_ids_v.storage_kind = TENZZA_STORAGE_FLAT;

        TenzzaColumnView dst_ids_v;
        std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
        dst_ids_v.d_data = d_mapped.Data();
        dst_ids_v.row_count = next_surv;
        dst_ids_v.dtype = TENZZA_DTYPE_U32;
        dst_ids_v.storage_kind = TENZZA_STORAGE_FLAT;

        CheckPrimStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(), next_surv, 0u, &dst_ids_v,
                                   state.device_id),
                       "CostOrderedConj:map_sub_ids");
        state.RecordKernelLaunch(1ULL);
        cur_ids = std::move(d_mapped);
        cur_surv = next_surv;
        have_cur_surv = true;
    };

    auto eval_unit_subset_in_row_ids = [&](const StageUnit &u) -> bool {
        DeviceTable sub_table;
        sub_table.row_count = cur_surv;
        sub_table.device_id = state.device_id;
        sub_table.bindings = input.bindings;
        sub_table.columns.resize(input.columns.size());
        std::vector<uint8_t> needed(input.columns.size(), 0u);
        for (size_t i = 0u; i < u.ref_slots.size(); ++i) {
            needed[u.ref_slots[i]] = 1u;
        }
        try {
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (needed[c] != 0u) {
                    sub_table.columns[c] = GatherColumn(
                        input.columns[c], cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                } else {
                    sub_table.columns[c].logical_type = input.columns[c].logical_type;
                    sub_table.columns[c].dtype = input.columns[c].dtype;
                    sub_table.columns[c].row_count = cur_surv;
                    sub_table.columns[c].device_id = state.device_id;
                }
            }
        } catch (const OutOfRangeException &) {
            return false;
        }
        DeviceColumn sub_mask = eval_unit_on_table(sub_table, u);
        compact_ids_with_sub_mask(sub_mask);
        return true;
    };

    for (size_t u_idx = 0u; u_idx < units.size(); ++u_idx) {
        const StageUnit &u = units[u_idx];
        const bool is_last = (u_idx + 1u == units.size());

        if (cur_mode == MODE_NONE) {
            DeviceBuffer direct_bits;
            uint64_t direct_pop = 0ULL;
            bool have_direct_pop = false;
            const bool want_stage0_pop = !(is_last && skip_final_popcnt);
            if (try_eval_unit_empty_bitmask(u, direct_bits)) {
                cur_bits = std::move(direct_bits);
            } else if (u.has_fused_str_ops &&
                       pruner_helpers::TryEvalMaskedStringPredsOnGpu(
                           state, input.columns[u.str_slot], u.str_ops, nullptr, direct_bits,
                           false)) {
                cur_bits = std::move(direct_bits);
            } else if (!u.touches_varchar &&
                       pruner_helpers::TryEvalFixedPredsDirectToBitmaskOnGpu(
                           state, input, u.preds, site, direct_bits, nullptr,
                           want_stage0_pop ? &direct_pop : nullptr,
                           want_stage0_pop ? &have_direct_pop : nullptr)) {
                cur_bits = std::move(direct_bits);
            } else {
                DeviceColumn mask = eval_unit_on_table(input, u);
                // For a leading Tier-0 selective equality followed by further stages, count true
                // rows directly on the BOOL buffer; when the next stage wants compacted row IDs,
                // select directly into exact-sized `cur_ids` and skip packing a full-table bitmask.
                if (!is_last && u.tier == 0) {
                    uint64_t cnt = 0ULL;
                    if (TryCountBoolTrueOnGpu(state, mask, cnt)) {
                        if (cnt == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                        if (cnt == n) {
                            cur_mode = MODE_NONE;
                            cur_surv = n;
                            have_cur_surv = true;
                            continue;
                        }
                        StoreVarcharZeroLenPredSpec next_svz;
                        const bool next_wants_ids =
                            should_subset_eval(units[u_idx + 1u], cnt) ||
                            can_indexed_svz(units[u_idx + 1u], cnt, next_svz);
                        if (next_wants_ids) {
                            cur_ids.Allocate(cnt * sizeof(uint32_t), state.device_id);
                            uint64_t selected = 0ULL;
                            CheckPrimStatus(
                                papi.select_nonzero(
                                    mask.data.As<uint8_t>(),
                                    mask.has_nulls ? mask.valid_bits.As<uint64_t>() : nullptr, n,
                                    cur_ids.As<uint32_t>(), &selected, state.device_id),
                                "CostOrderedConj:tier0_direct_select_nonzero");
                            state.RecordKernelLaunch(1ULL);
                            cur_surv = selected;
                            have_cur_surv = true;
                            avail_cached_ids = nullptr;
                            cur_mode = MODE_ROW_IDS;
                            if (cur_surv == 0ULL) {
                                result.handled = true;
                                result.is_row_ids = true;
                                result.has_surviving = true;
                                result.surviving = 0ULL;
                                return result;
                            }
                            continue;
                        }
                        cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id);
                        state.RecordKernelLaunch(1ULL);
                        cur_mode = MODE_BITMASK;
                        cur_surv = cnt;
                        have_cur_surv = true;
                        avail_cached_ids = nullptr;
                        continue;
                    }
                }
                cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id);
                state.RecordKernelLaunch(1ULL);
            }
            cur_mode = MODE_BITMASK;
            avail_cached_ids = nullptr;
            if (is_last && skip_final_popcnt) {
                have_cur_surv = false;
                break;
            }
            // Skip an intermediate popcount sync after a non-equality compressed VARCHAR predicate
            // when the next stage is also a compressed VARCHAR predicate (which rarely triggers
            // subset compaction).
            if (!is_last && u.tier == 3 && u.sub_rank >= 1 &&
                units[u_idx + 1u].has_compressed_varchar) {
                have_cur_surv = false;
                continue;
            }
            if (have_direct_pop || TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                if (have_direct_pop) {
                    cur_surv = direct_pop;
                }
                have_cur_surv = true;
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (cur_surv == n) {
                    cur_bits.Reset();
                    cur_mode = MODE_NONE;
                }
            } else {
                have_cur_surv = false;
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (cur_surv == n) {
                    cur_ids.Reset();
                    cur_mode = MODE_NONE;
                }
            }
            continue;
        }

        bool tried_svz = false;
        if (cur_mode == MODE_BITMASK) {
            // SQL error-safety: a potentially-throwing predicate must NEVER evaluate on rows
            // already masked out by a guarding predicate. Compact to surviving row IDs first.
            if (u.may_throw) {
                if (!have_cur_surv && TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                    have_cur_surv = true;
                }
                if (have_cur_surv && cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (!have_cur_surv || cur_surv < n) {
                    transition_bitmask_to_ids();
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                    if (eval_unit_subset_in_row_ids(u)) {
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                        continue;
                    }
                }
            }
            // Early input bitmask pushdown into fused 1..8 string predicate bitmask kernel at ANY
            // selectivity (skips dead 64-bit words in 1 instruction, eliminates < 2% cliff,
            // GatherColumn, and 100 MB BOOL allocations).
            if (u.has_fused_str_ops &&
                pruner_helpers::TryEvalMaskedStringPredsOnGpu(
                    state, input.columns[u.str_slot], u.str_ops, &cur_bits, cur_bits, true)) {
                avail_cached_ids = nullptr;
                if (is_last && skip_final_popcnt) {
                    have_cur_surv = false;
                    break;
                }
                if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                    have_cur_surv = true;
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                } else {
                    have_cur_surv = false;
                    transition_bitmask_to_ids();
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                }
                continue;
            }
            StoreVarcharZeroLenPredSpec svz;
            const bool allow_indexed_svz =
                have_cur_surv && can_indexed_svz(u, cur_surv, svz) &&
                (!(svz.kind == SVZ_NONEMPTY || svz.kind == SVZ_EMPTY) ||
                 !input.columns[svz.slot].IsDirectStoreRef() ||
                 input.columns[svz.slot].storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                 cur_surv <= 1000000ULL);
            if (allow_indexed_svz) {
                tried_svz = true;
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (TryEvalIndexedStoreVarcharZeroLenOrNullPred(state, input.columns[svz.slot],
                                                                svz.kind, cur_ids, cur_surv)) {
                    have_cur_surv = true;
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                    continue;
                }
                // Metadata probe overflowed (>4 GiB subset bytes): fall through to MODE_ROW_IDS.
            } else if (have_cur_surv && should_subset_eval(u, cur_surv)) {
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (eval_unit_subset_in_row_ids(u)) {
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                    continue;
                }
                // Subset gather threw (e.g. >4 GiB string bytes): fall through to ROW_IDS full eval.
            } else {
                DeviceBuffer unit_bits;
                if (try_eval_unit_empty_bitmask(u, unit_bits)) {
                    cur_bits = IntersectBitmasksOnGpu(cur_bits, unit_bits, n, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    avail_cached_ids = nullptr;
                    if (is_last && skip_final_popcnt) {
                        have_cur_surv = false;
                        break;
                    }
                    if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                        have_cur_surv = true;
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    } else {
                        have_cur_surv = false;
                        transition_bitmask_to_ids();
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    }
                    continue;
                }
                if (!u.touches_varchar) {
                    DeviceBuffer out_bits;
                    uint64_t out_pop = 0ULL;
                    bool have_out_pop = false;
                    const bool want_stage_pop = !(is_last && skip_final_popcnt);
                    bool fixed_direct_ok = false;
                    bool fixed_threw = false;
                    try {
                        fixed_direct_ok = pruner_helpers::TryEvalFixedPredsDirectToBitmaskOnGpu(
                            state, input, u.preds, site, out_bits, &cur_bits,
                            want_stage_pop ? &out_pop : nullptr,
                            want_stage_pop ? &have_out_pop : nullptr);
                    } catch (const OutOfRangeException &) {
                        fixed_threw = true;
                    } catch (const ConversionException &) {
                        fixed_threw = true;
                    }
                    if (fixed_direct_ok) {
                        cur_bits = std::move(out_bits);
                        avail_cached_ids = nullptr;
                        if (is_last && skip_final_popcnt) {
                            have_cur_surv = false;
                            break;
                        }
                        if (have_out_pop || TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                            if (have_out_pop) {
                                cur_surv = out_pop;
                            }
                            have_cur_surv = true;
                            if (cur_surv == 0ULL) {
                                result.handled = true;
                                result.is_row_ids = true;
                                result.has_surviving = true;
                                result.surviving = 0ULL;
                                return result;
                            }
                        } else {
                            have_cur_surv = false;
                            transition_bitmask_to_ids();
                            if (cur_surv == 0ULL) {
                                result.handled = true;
                                result.is_row_ids = true;
                                result.has_surviving = true;
                                result.surviving = 0ULL;
                                return result;
                            }
                        }
                        continue;
                    }
                    if (fixed_threw) {
                        transition_bitmask_to_ids();
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                        goto mode_row_ids_eval;
                    }
                }
                DeviceTable masked_input;
                masked_input.row_count = input.row_count;
                masked_input.device_id = input.device_id;
                masked_input.bindings = input.bindings;
                masked_input.columns.reserve(input.columns.size());
                for (size_t c = 0u; c < input.columns.size(); ++c) {
                    masked_input.columns.push_back(ShareColumn(input.columns[c]));
                }
                masked_input.has_filter_bitmask = true;
                masked_input.filter_bitmask = cur_bits.Share();
                masked_input.has_filter_surviving_count = have_cur_surv;
                masked_input.filter_surviving_count = cur_surv;
                if (avail_cached_ids != nullptr && have_cur_surv) {
                    masked_input.filter_surviving_row_ids = avail_cached_ids->Share();
                }

                DeviceColumn mask;
                bool direct_ok = false;
                try {
                    mask = eval_unit_on_table(masked_input, u);
                    direct_ok = true;
                } catch (const OutOfRangeException &) {
                    direct_ok = false;
                } catch (const ConversionException &) {
                    direct_ok = false;
                }
                if (direct_ok) {
                    cur_bits = PackAndIntersectBoolWithBitmaskOnGpu(state, mask, cur_bits);
                    avail_cached_ids = nullptr;
                    if (is_last && skip_final_popcnt) {
                        have_cur_surv = false;
                        break;
                    }
                    if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                        have_cur_surv = true;
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    } else {
                        have_cur_surv = false;
                        transition_bitmask_to_ids();
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    }
                    continue;
                }
                // Masked-out row triggered an arithmetic/conversion error: compact to surviving IDs
                // and evaluate strictly on surviving rows.
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
            }
        }

        // MODE_ROW_IDS: evaluate zero-length/NULL store-ref VARCHAR predicates directly on `cur_ids`
        // via metadata-only gather; otherwise choose full compressed eval vs subset gather.
    mode_row_ids_eval:
        if (!tried_svz) {
            StoreVarcharZeroLenPredSpec svz;
            if (can_indexed_svz(u, cur_surv, svz) &&
                TryEvalIndexedStoreVarcharZeroLenOrNullPred(state, input.columns[svz.slot],
                                                            svz.kind, cur_ids, cur_surv)) {
                have_cur_surv = true;
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                continue;
            }
        }
        if (u.has_compressed_varchar && !should_subset_eval(u, cur_surv)) {
            DeviceColumn full_mask;
            bool direct_ok = false;
            try {
                full_mask = eval_unit_on_table(input, u);
                direct_ok = true;
            } catch (const OutOfRangeException &) {
                direct_ok = false;
            } catch (const ConversionException &) {
                direct_ok = false;
            }
            if (direct_ok) {
                DeviceColumn sub_mask = GatherColumn(
                    full_mask, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
                state.RecordKernelLaunch(1ULL);
                compact_ids_with_sub_mask(sub_mask);
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                continue;
            }
        }

        if (!eval_unit_subset_in_row_ids(u)) {
            // Fallback for >4 GiB string gather when direct evaluation was not tried yet.
            DeviceColumn full_mask = eval_unit_on_table(input, u);
            DeviceColumn sub_mask = GatherColumn(
                full_mask, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
            state.RecordKernelLaunch(1ULL);
            compact_ids_with_sub_mask(sub_mask);
        }
        if (cur_surv == 0ULL) {
            result.handled = true;
            result.is_row_ids = true;
            result.has_surviving = true;
            result.surviving = 0ULL;
            return result;
        }
    }

    result.handled = true;
    if (cur_mode == MODE_NONE) {
        result.is_row_ids = true;
        result.has_surviving = true;
        result.surviving = n;
        return result;
    }
    if (cur_mode == MODE_ROW_IDS) {
        result.is_row_ids = true;
        result.has_surviving = true;
        result.surviving = cur_surv;
        result.d_row_ids = std::move(cur_ids);
        return result;
    }
    result.is_row_ids = false;
    result.has_surviving = have_cur_surv;
    result.surviving = have_cur_surv ? cur_surv : n;
    result.bitmask = std::move(cur_bits);
    return result;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
