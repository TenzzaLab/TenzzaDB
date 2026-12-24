// SPDX-License-Identifier: Apache-2.0
// Logical Rule 2: ExpandScalarMacros
// Normalizes DuckDB SQL macro expansions and self-canceling compress/decompress
// intra-expression shells into canonical BoundFunctionExpressions carrying real,
// bit-exact DuckDB CPU-executable `scalar_function_t` callbacks:
//   1. `md5_number_lower(x)` / `md5_number_upper(x)` (LE64 digest[8..15] / [0..7])
//   2. Null-guarded `split_part(src, delim, idx)` CASE macro (NEVER bare COALESCE)
//   3. Self-canceling `__internal_decompress_*(__internal_compress_*(x))` folds
// Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/gpu_post_optimizer_cse.hpp"

#include "duckdb/common/crypto/md5.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector_operations/unary_executor.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

uint64_t LoadLe64(const data_t *p) {
    uint64_t v = 0ULL;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (8 * i));
    }
    return v;
}

struct Md5NumberLowerCpuOp {
    template <class INPUT_TYPE, class RESULT_TYPE>
    static RESULT_TYPE Operation(INPUT_TYPE input) {
        data_t digest[MD5Context::MD5_HASH_LENGTH_BINARY];
        MD5Context ctx;
        ctx.Add(input);
        ctx.Finish(digest);
        // DuckDB md5_number_lower returns bits [:64] of UHUGEINT::BIT = digest[8..15] LE.
        return LoadLe64(digest + 8);
    }
};

struct Md5NumberUpperCpuOp {
    template <class INPUT_TYPE, class RESULT_TYPE>
    static RESULT_TYPE Operation(INPUT_TYPE input) {
        data_t digest[MD5Context::MD5_HASH_LENGTH_BINARY];
        MD5Context ctx;
        ctx.Add(input);
        ctx.Finish(digest);
        // DuckDB md5_number_upper returns bits [65:] of UHUGEINT::BIT = digest[0..7] LE.
        return LoadLe64(digest);
    }
};

void CpuMd5NumberLowerFunc(DataChunk &args, ExpressionState & /*state*/, Vector &result) {
    UnaryExecutor::Execute<string_t, uint64_t, Md5NumberLowerCpuOp>(args.data[0], result,
                                                                    args.size());
}

void CpuMd5NumberUpperFunc(DataChunk &args, ExpressionState & /*state*/, Vector &result) {
    UnaryExecutor::Execute<string_t, uint64_t, Md5NumberUpperCpuOp>(args.data[0], result,
                                                                    args.size());
}

bool IsUtf8StartByte(char c) {
    return (static_cast<unsigned char>(c) & 0xC0u) != 0x80u;
}

bool TryReadSplitPartIndex(const UnifiedVectorFormat &uf,
                           const LogicalType &ltype,
                           idx_t sel_idx,
                           int64_t &out_idx) {
    switch (ltype.id()) {
    case LogicalTypeId::TINYINT:
        out_idx = static_cast<int64_t>(UnifiedVectorFormat::GetData<int8_t>(uf)[sel_idx]);
        return true;
    case LogicalTypeId::SMALLINT:
        out_idx = static_cast<int64_t>(UnifiedVectorFormat::GetData<int16_t>(uf)[sel_idx]);
        return true;
    case LogicalTypeId::INTEGER:
        out_idx = static_cast<int64_t>(UnifiedVectorFormat::GetData<int32_t>(uf)[sel_idx]);
        return true;
    case LogicalTypeId::BIGINT:
        out_idx = UnifiedVectorFormat::GetData<int64_t>(uf)[sel_idx];
        return true;
    case LogicalTypeId::UTINYINT:
        out_idx = static_cast<int64_t>(UnifiedVectorFormat::GetData<uint8_t>(uf)[sel_idx]);
        return true;
    case LogicalTypeId::USMALLINT:
        out_idx = static_cast<int64_t>(UnifiedVectorFormat::GetData<uint16_t>(uf)[sel_idx]);
        return true;
    case LogicalTypeId::UINTEGER:
        out_idx = static_cast<int64_t>(UnifiedVectorFormat::GetData<uint32_t>(uf)[sel_idx]);
        return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UnifiedVectorFormat::GetData<uint64_t>(uf)[sel_idx];
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out_idx = static_cast<int64_t>(u);
        return true;
    }
    case LogicalTypeId::HUGEINT: {
        const hugeint_t h = UnifiedVectorFormat::GetData<hugeint_t>(uf)[sel_idx];
        return Hugeint::TryCast<int64_t>(h, out_idx);
    }
    case LogicalTypeId::UHUGEINT: {
        const uhugeint_t uh = UnifiedVectorFormat::GetData<uhugeint_t>(uf)[sel_idx];
        if (uh.upper != 0ULL ||
            uh.lower > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out_idx = static_cast<int64_t>(uh.lower);
        return true;
    }
    default:
        return false;
    }
}

void CpuSplitPartFunc(DataChunk &args, ExpressionState & /*state*/, Vector &result) {
    const idx_t count = args.size();
    UnifiedVectorFormat src_uf;
    UnifiedVectorFormat delim_uf;
    UnifiedVectorFormat idx_uf;
    args.data[0].ToUnifiedFormat(count, src_uf);
    args.data[1].ToUnifiedFormat(count, delim_uf);
    args.data[2].ToUnifiedFormat(count, idx_uf);

    const string_t *srcs = UnifiedVectorFormat::GetData<string_t>(src_uf);
    const string_t *delims = UnifiedVectorFormat::GetData<string_t>(delim_uf);
    const LogicalType &idx_type = args.data[2].GetType();

    result.SetVectorType(VectorType::FLAT_VECTOR);
    string_t *out_data = FlatVector::GetData<string_t>(result);
    ValidityMask &out_validity = FlatVector::Validity(result);
    out_validity.SetAllValid(count);

    std::vector<std::pair<const char *, size_t>> parts;
    for (idx_t row = 0; row < count; ++row) {
        const idx_t s_i = src_uf.sel->get_index(row);
        const idx_t d_i = delim_uf.sel->get_index(row);
        const idx_t k_i = idx_uf.sel->get_index(row);
        if (!src_uf.validity.RowIsValid(s_i) || !delim_uf.validity.RowIsValid(d_i) ||
            !idx_uf.validity.RowIsValid(k_i)) {
            out_validity.SetInvalid(row);
            continue;
        }

        int64_t split_idx = 0;
        if (!TryReadSplitPartIndex(idx_uf, idx_type, k_i, split_idx) || split_idx == 0) {
            out_data[row] = StringVector::AddString(result, "", 0);
            continue;
        }

        const char *rem_ptr = srcs[s_i].GetData();
        size_t rem_len = static_cast<size_t>(srcs[s_i].GetSize());
        const char *delim_ptr = delims[d_i].GetData();
        const size_t delim_len = static_cast<size_t>(delims[d_i].GetSize());

        parts.clear();
        while (rem_len > 0u) {
            if (delim_len == 0u) {
                size_t pos = 1u;
                while (pos < rem_len && !IsUtf8StartByte(rem_ptr[pos])) {
                    ++pos;
                }
                if (pos == rem_len) {
                    break;
                }
                parts.push_back(std::make_pair(rem_ptr, pos));
                rem_ptr += pos;
                rem_len -= pos;
            } else {
                if (delim_len > rem_len) {
                    break;
                }
                size_t found = rem_len + 1u;
                const size_t max_pos = rem_len - delim_len;
                for (size_t pos = 0u; pos <= max_pos; ++pos) {
                    if (rem_ptr[pos] == delim_ptr[0] &&
                        (delim_len == 1u ||
                         std::memcmp(rem_ptr + pos, delim_ptr, delim_len) == 0)) {
                        found = pos;
                        break;
                    }
                }
                if (found > rem_len) {
                    break;
                }
                parts.push_back(std::make_pair(rem_ptr, found));
                rem_ptr += (found + delim_len);
                rem_len -= (found + delim_len);
            }
        }
        parts.push_back(std::make_pair(rem_ptr, rem_len));

        bool hit = false;
        size_t chosen = 0u;
        if (split_idx > 0) {
            const uint64_t z = static_cast<uint64_t>(split_idx - 1);
            if (z < static_cast<uint64_t>(parts.size())) {
                chosen = static_cast<size_t>(z);
                hit = true;
            }
        } else {
            // Avoid signed negation overflow on INT64_MIN.
            const uint64_t rev = static_cast<uint64_t>(-(split_idx + 1)) + 1ULL;
            if (rev <= static_cast<uint64_t>(parts.size())) {
                chosen = parts.size() - static_cast<size_t>(rev);
                hit = true;
            }
        }
        if (hit) {
            out_data[row] =
                StringVector::AddString(result, parts[chosen].first, parts[chosen].second);
        } else {
            out_data[row] = StringVector::AddString(result, "", 0);
        }
    }

    if (args.AllConstant() && count > 0) {
        if (!out_validity.RowIsValid(0)) {
            result.SetVectorType(VectorType::CONSTANT_VECTOR);
            ConstantVector::SetNull(result, true);
        } else {
            result.SetVectorType(VectorType::CONSTANT_VECTOR);
        }
    }
}

bool IsNonNullConstant(const Expression &expr) {
    return expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
           !expr.Cast<BoundConstantExpression>().value.IsNull();
}

bool IsWideningIntegralCastToBigint(const BoundCastExpression &bc) {
    if (bc.try_cast || !bc.child || bc.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }
    switch (bc.child->return_type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
        return true;
    default:
        return false;
    }
}

bool MatchesSplitPartGuardArg(const Expression &guard_arg, const Expression &macro_arg,
                              bool allow_widening_int_cast) {
    if (Expression::Equals(guard_arg, macro_arg)) {
        return true;
    }
    if (allow_widening_int_cast &&
        macro_arg.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = macro_arg.Cast<BoundCastExpression>();
        if (IsWideningIntegralCastToBigint(bc) && Expression::Equals(guard_arg, *bc.child)) {
            return true;
        }
    }
    return false;
}

bool CollectIsNotNullConjuncts(const Expression &expr, std::vector<const Expression *> &out_args) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.type != ExpressionType::CONJUNCTION_AND || conj.children.empty()) {
            return false;
        }
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i] || !CollectIsNotNullConjuncts(*conj.children[i], out_args)) {
                return false;
            }
        }
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.children.size() == 1u && op.children[0]) {
            out_args.push_back(op.children[0].get());
            return true;
        }
    }
    return false;
}

bool IsIntegralCompressNameLocal(const std::string &lname) {
    return lname == "__internal_compress_integral_utinyint" ||
           lname == "__internal_compress_integral_usmallint" ||
           lname == "__internal_compress_integral_uinteger" ||
           lname == "__internal_compress_integral_ubigint";
}

bool IsIntegralDecompressNameLocal(const std::string &lname) {
    return lname == "__internal_decompress_integral_smallint" ||
           lname == "__internal_decompress_integral_integer" ||
           lname == "__internal_decompress_integral_bigint" ||
           lname == "__internal_decompress_integral_hugeint" ||
           lname == "__internal_decompress_integral_usmallint" ||
           lname == "__internal_decompress_integral_uinteger" ||
           lname == "__internal_decompress_integral_ubigint" ||
           lname == "__internal_decompress_integral_uhugeint";
}

bool IsStringCompressNameLocal(const std::string &lname) {
    return lname == "__internal_compress_string_utinyint" ||
           lname == "__internal_compress_string_usmallint" ||
           lname == "__internal_compress_string_uinteger" ||
           lname == "__internal_compress_string_ubigint" ||
           lname == "__internal_compress_string_hugeint";
}

bool TryFoldSelfCancelingCompressExpr(unique_ptr<Expression> &expr_ptr) {
    if (!expr_ptr || expr_ptr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    BoundFunctionExpression &outer = expr_ptr->Cast<BoundFunctionExpression>();
    const std::string outer_name = CanonicalFuncName(outer);

    // Case 1: __internal_decompress_integral_*(__internal_compress_integral_*(x, min), min) -> x
    if (IsIntegralDecompressNameLocal(outer_name) && outer.children.size() == 2u &&
        outer.children[0] && outer.children[1] &&
        outer.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        outer.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        BoundFunctionExpression &inner = outer.children[0]->Cast<BoundFunctionExpression>();
        const std::string inner_name = CanonicalFuncName(inner);
        if (IsIntegralCompressNameLocal(inner_name) && inner.children.size() == 2u &&
            inner.children[0] && inner.children[1] &&
            inner.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            !inner.children[0]->IsVolatile() && !inner.children[0]->HasSubquery() &&
            inner.children[0]->return_type.IsIntegral() &&
            outer.return_type == inner.children[0]->return_type) {
            const Value &out_min = outer.children[1]->Cast<BoundConstantExpression>().value;
            const Value &in_min = inner.children[1]->Cast<BoundConstantExpression>().value;
            if (!out_min.IsNull() && !in_min.IsNull() &&
                out_min.type() == inner.children[0]->return_type &&
                in_min.type() == inner.children[0]->return_type &&
                Value::NotDistinctFrom(out_min, in_min)) {
                const std::string saved_alias = expr_ptr->alias;
                unique_ptr<Expression> unwrapped = std::move(inner.children[0]);
                if (!saved_alias.empty()) {
                    unwrapped->alias = saved_alias;
                }
                expr_ptr = std::move(unwrapped);
                return true;
            }
        }
    }

    // Case 2: __internal_decompress_string(__internal_compress_string_*(x)) -> x
    if (outer_name == "__internal_decompress_string" && outer.children.size() == 1u &&
        outer.children[0] &&
        outer.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        BoundFunctionExpression &inner = outer.children[0]->Cast<BoundFunctionExpression>();
        const std::string inner_name = CanonicalFuncName(inner);
        if (IsStringCompressNameLocal(inner_name) && inner.children.size() == 1u &&
            inner.children[0] && !inner.children[0]->IsVolatile() &&
            !inner.children[0]->HasSubquery() &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            StringType::GetCollation(inner.children[0]->return_type).empty() &&
            outer.return_type == inner.children[0]->return_type) {
            const std::string saved_alias = expr_ptr->alias;
            unique_ptr<Expression> unwrapped = std::move(inner.children[0]);
            if (!saved_alias.empty()) {
                unwrapped->alias = saved_alias;
            }
            expr_ptr = std::move(unwrapped);
            return true;
        }
    }

    return false;
}

bool TryRewriteMd5NumberHalfMacro(unique_ptr<Expression> &expr_ptr) {
    const Expression *md5_arg = nullptr;
    bool is_lower = false;
    if (!expr_ptr || !MatchMd5NumberHalfBitMacro(*expr_ptr, md5_arg, is_lower) ||
        md5_arg == nullptr) {
        return false;
    }
    const std::string saved_alias = expr_ptr->alias;
    unique_ptr<Expression> arg_copy = md5_arg->Copy();
    const LogicalType arg_type = arg_copy->return_type;

    ScalarFunction sf(is_lower ? "md5_number_lower" : "md5_number_upper",
                      vector<LogicalType>{arg_type}, LogicalType::UBIGINT,
                      is_lower ? CpuMd5NumberLowerFunc : CpuMd5NumberUpperFunc);
    vector<unique_ptr<Expression>> children;
    children.push_back(std::move(arg_copy));

    unique_ptr<BoundFunctionExpression> rewritten =
        make_uniq<BoundFunctionExpression>(LogicalType::UBIGINT, std::move(sf),
                                           std::move(children), nullptr);
    if (!saved_alias.empty()) {
        rewritten->alias = saved_alias;
    }
    expr_ptr = std::move(rewritten);
    return true;
}

bool TryRewriteNullGuardedSplitPartMacro(unique_ptr<Expression> &expr_ptr) {
    if (!expr_ptr || expr_ptr->GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        expr_ptr->return_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(expr_ptr->return_type).empty()) {
        return false;
    }
    const BoundCaseExpression &ce = expr_ptr->Cast<BoundCaseExpression>();
    if (ce.case_checks.size() != 1u || !ce.case_checks[0].when_expr ||
        !ce.case_checks[0].then_expr || !ce.else_expr) {
        return false;
    }
    if (ce.else_expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        !ce.else_expr->Cast<BoundConstantExpression>().value.IsNull()) {
        return false;
    }

    const Expression *sp_src = nullptr;
    const Expression *sp_delim = nullptr;
    const Expression *sp_idx = nullptr;
    if (!plan::IsSplitPartCoalesceMacro(*ce.case_checks[0].then_expr, &sp_src, &sp_delim, &sp_idx) ||
        sp_src == nullptr || sp_delim == nullptr || sp_idx == nullptr) {
        return false;
    }
    if (sp_src->IsVolatile() || sp_delim->IsVolatile() || sp_idx->IsVolatile() ||
        sp_src->HasSubquery() || sp_delim->HasSubquery() || sp_idx->HasSubquery()) {
        return false;
    }
    if (sp_src->return_type.id() != LogicalTypeId::VARCHAR ||
        sp_delim->return_type.id() != LogicalTypeId::VARCHAR ||
        !sp_idx->return_type.IsIntegral() ||
        !StringType::GetCollation(sp_src->return_type).empty() ||
        !StringType::GetCollation(sp_delim->return_type).empty()) {
        return false;
    }

    std::vector<const Expression *> not_null_args;
    if (!CollectIsNotNullConjuncts(*ce.case_checks[0].when_expr, not_null_args) ||
        not_null_args.empty()) {
        return false;
    }

    bool src_guarded = IsNonNullConstant(*sp_src);
    bool delim_guarded = IsNonNullConstant(*sp_delim);
    bool idx_guarded = IsNonNullConstant(*sp_idx);

    // Every IS NOT NULL conjunct in WHEN must correspond to one of {src, delim, idx}.
    for (size_t i = 0u; i < not_null_args.size(); ++i) {
        const Expression &ga = *not_null_args[i];
        const bool m_src = MatchesSplitPartGuardArg(ga, *sp_src, false);
        const bool m_delim = MatchesSplitPartGuardArg(ga, *sp_delim, false);
        const bool m_idx = MatchesSplitPartGuardArg(ga, *sp_idx, true);
        if (!m_src && !m_delim && !m_idx) {
            return false;
        }
        src_guarded = src_guarded || m_src;
        delim_guarded = delim_guarded || m_delim;
        idx_guarded = idx_guarded || m_idx;
    }

    if (!src_guarded || !delim_guarded || !idx_guarded) {
        return false;
    }
    // Preserve SQL AND short-circuit throw semantics: when multiple IS NOT NULL
    // guards protect potentially throwing arguments (e.g. CAST(b AS BIGINT) or
    // chr(code)), eager BoundFunctionExpression argument evaluation would throw
    // on rows where an earlier guard evaluated to FALSE.
    if (not_null_args.size() > 1u &&
        (gpu_cse_detail::ExprMayThrowForCse(*sp_src) ||
         gpu_cse_detail::ExprMayThrowForCse(*sp_delim) ||
         gpu_cse_detail::ExprMayThrowForCse(*sp_idx))) {
        return false;
    }

    const std::string saved_alias = expr_ptr->alias;
    const LogicalType out_type = expr_ptr->return_type;
    unique_ptr<Expression> src_copy = sp_src->Copy();
    unique_ptr<Expression> delim_copy = sp_delim->Copy();
    unique_ptr<Expression> idx_copy = sp_idx->Copy();

    vector<LogicalType> arg_types;
    arg_types.push_back(src_copy->return_type);
    arg_types.push_back(delim_copy->return_type);
    arg_types.push_back(idx_copy->return_type);

    ScalarFunction sf("split_part", std::move(arg_types), out_type, CpuSplitPartFunc);
    vector<unique_ptr<Expression>> children;
    children.push_back(std::move(src_copy));
    children.push_back(std::move(delim_copy));
    children.push_back(std::move(idx_copy));

    unique_ptr<BoundFunctionExpression> rewritten =
        make_uniq<BoundFunctionExpression>(out_type, std::move(sf), std::move(children), nullptr);
    if (!saved_alias.empty()) {
        rewritten->alias = saved_alias;
    }
    expr_ptr = std::move(rewritten);
    return true;
}

bool ExpandMacrosInExprRecursive(unique_ptr<Expression> &expr_ptr, uint32_t &expanded_count) {
    if (!expr_ptr) {
        return false;
    }
    bool changed = false;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ExpandMacrosInExprRecursive(child, expanded_count)) {
            changed = true;
        }
    });

    if (TryFoldSelfCancelingCompressExpr(expr_ptr)) {
        ++expanded_count;
        changed = true;
    }
    if (TryRewriteMd5NumberHalfMacro(expr_ptr)) {
        ++expanded_count;
        changed = true;
    }
    if (TryRewriteNullGuardedSplitPartMacro(expr_ptr)) {
        ++expanded_count;
        changed = true;
    }
    return changed;
}

bool ExpandMacrosInOperatorRecursive(LogicalOperator &op, uint32_t &expanded_count, int depth) {
    if (depth > 128) {
        return false;
    }
    bool changed = false;
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c] &&
            ExpandMacrosInOperatorRecursive(*op.children[c], expanded_count, depth + 1)) {
            changed = true;
        }
    }

    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (expr_ptr != nullptr && *expr_ptr &&
            ExpandMacrosInExprRecursive(*expr_ptr, expanded_count)) {
            changed = true;
        }
    });
    return changed;
}

class ExpandScalarMacrosRule : public LogicalRule {
public:
    explicit ExpandScalarMacrosRule(uint32_t *expanded_out) : expanded_out_(expanded_out) {}

    const char *Name() const override {
        return "ExpandScalarMacros";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_count = 0u;
        const bool changed = ExpandMacrosInOperatorRecursive(*plan, local_count, 0);
        if (expanded_out_ != nullptr) {
            *expanded_out_ += local_count;
        }
        return changed;
    }

private:
    uint32_t *expanded_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeExpandScalarMacrosRule(uint32_t *expanded_out) {
    return make_uniq<ExpandScalarMacrosRule>(expanded_out);
}

} // namespace tenzza
} // namespace duckdb
