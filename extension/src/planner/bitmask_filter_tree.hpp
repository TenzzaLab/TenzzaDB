// SPDX-License-Identifier: Apache-2.0
// Pure ShapeOrEncodingOnly AST descriptor for bitmask-space compound AND/OR + VARCHAR [NOT] IN
// filter evaluation in WHERE-context (SQL 3VL IS-TRUE projection).
// Strict -std=c++11; ZERO executor/ or optimizer/ includes; ZERO static estimates.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "tenzza_string_api.h"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace bitmask_filter {

static const size_t kMaxInListLiterals = 64u;
static const int kMaxTreeDepth = 16;
static const size_t kMaxTreeNodes = 64u;

enum class BitmaskFilterNodeKind : uint8_t {
    CONST_FALSE = 0,
    AND_NODE = 1,
    OR_NODE = 2,
    STRING_OPS_CONJ = 3,
    STRING_OPS_DISJ = 4,
    FIXED_EXPR = 5,
    GENERAL_BOOL_EXPR = 6
};

struct BitmaskFilterNode {
    BitmaskFilterNodeKind kind;
    size_t str_slot;
    std::vector<LoweredStringOp> str_ops;
    const Expression *fixed_expr;
    std::vector<BitmaskFilterNode> children;

    BitmaskFilterNode()
        : kind(BitmaskFilterNodeKind::CONST_FALSE), str_slot(0u), fixed_expr(nullptr) {}
};

inline bool PatternHasNonAsciiBytesAst(const std::vector<uint8_t> &pat) {
    for (size_t i = 0u; i < pat.size(); ++i) {
        if (pat[i] >= 0x80u) return true;
    }
    return false;
}

inline bool InvertStringPredOpKindAst(LoweredStringOp &op) {
    switch (op.op_kind) {
    case TENZZA_STR_OP_EQ:
        op.op_kind = TENZZA_STR_OP_NEQ;
        op.like_desc.negated = 1u;
        return true;
    case TENZZA_STR_OP_NEQ:
        op.op_kind = TENZZA_STR_OP_EQ;
        op.like_desc.negated = 0u;
        return true;
    case TENZZA_STR_OP_LT: op.op_kind = TENZZA_STR_OP_GE; return true;
    case TENZZA_STR_OP_LE: op.op_kind = TENZZA_STR_OP_GT; return true;
    case TENZZA_STR_OP_GT: op.op_kind = TENZZA_STR_OP_LE; return true;
    case TENZZA_STR_OP_GE: op.op_kind = TENZZA_STR_OP_LT; return true;
    case TENZZA_STR_OP_CONTAINS:
    case TENZZA_STR_OP_PREFIX:
    case TENZZA_STR_OP_SUFFIX:
    case TENZZA_STR_OP_LIKE_MULTI_PERCENT:
        op.like_desc.negated = (op.like_desc.negated != 0u) ? 0u : 1u;
        return true;
    default: return false;
    }
}

inline LoweredStringOp MakeVarcharEqOpAst(const std::string &lit, bool is_neq) {
    LoweredStringOp op;
    op.op_kind = is_neq ? TENZZA_STR_OP_NEQ : TENZZA_STR_OP_EQ;
    op.input_col_index = 0u;
    op.has_like_desc = true;
    op.pattern_storage.assign(lit.begin(), lit.end());
    op.like_desc.num_segments = lit.empty() ? 0u : 1u;
    if (!lit.empty()) {
        op.like_desc.seg_offsets[0] = 0u;
        op.like_desc.seg_lengths[0] = static_cast<uint32_t>(lit.size());
    }
    op.like_desc.anchored_start = 1u;
    op.like_desc.anchored_end = 1u;
    op.like_desc.negated = is_neq ? 1u : 0u;
    op.like_desc.collation_is_non_binary = 0u;
    op.SyncPointers();
    return op;
}

inline bool ResolveDirectColSlotAst(const Expression &expr,
                                    const std::vector<LogicalType> &col_types,
                                    const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                    const std::vector<uint8_t> &col_eligible,
                                    size_t &slot_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    size_t slot = col_types.size();
    if (cls == ExpressionClass::BOUND_REF) {
        slot = static_cast<size_t>(expr.Cast<BoundReferenceExpression>().index);
    } else if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        auto it = bind_to_slot.find(ast_analysis::PackBindingKey(cr.binding));
        if (it == bind_to_slot.end()) return false;
        slot = it->second;
    } else {
        return false;
    }
    if (slot >= col_types.size() || (slot < col_eligible.size() && col_eligible[slot] == 0u)) {
        return false;
    }
    slot_out = slot;
    return true;
}

inline bool ExtractDirectStringPredOpAst(const Expression &expr,
                                         const std::vector<LogicalType> &col_types,
                                         const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                         const std::vector<uint8_t> &col_eligible,
                                         size_t &slot_out, LoweredStringOp &op_out) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN) return false;
    ast_analysis::CheckNonBinaryCollationOrThrowAst(expr);
    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::WHERE_FILTER;
    opts.external_input_types = col_types;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!lowered.ok) {
        if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        }
        return false;
    }
    if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u ||
        lowered.program.output_dtype != TENZZA_DTYPE_BOOL) {
        return false;
    }
    bool negated_wrap = false;
    const TenzzaExprInstr &i0 = lowered.program.instructions[0];
    if (lowered.program.num_instructions == 1u) {
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u ||
            i0.dst_reg != lowered.program.output_reg) {
            return false;
        }
    } else if (lowered.program.num_instructions == 2u) {
        const TenzzaExprInstr &i1 = lowered.program.instructions[1];
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u ||
            i1.opcode != TENZZA_EOP_NOT || i1.src0_reg != i0.dst_reg ||
            i1.dst_reg != lowered.program.output_reg) {
            return false;
        }
        negated_wrap = true;
    } else {
        return false;
    }
    LoweredStringOp op = std::move(lowered.string_ops[0]);
    if (!op.has_like_desc || op.op_kind < TENZZA_STR_OP_EQ ||
        op.op_kind > TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
        return false;
    }
    if (op.like_desc.case_insensitive != 0u && PatternHasNonAsciiBytesAst(op.pattern_storage)) {
        return false;
    }
    if (negated_wrap && !InvertStringPredOpKindAst(op)) return false;
    const ExprInputColumn &ic = lowered.inputs[0];
    size_t slot = col_types.size();
    if (ic.is_bound_ref) {
        slot = static_cast<size_t>(ic.ref_index);
    } else {
        auto it = bind_to_slot.find(ast_analysis::PackBindingKey(ic.binding));
        if (it != bind_to_slot.end()) slot = it->second;
    }
    if (slot >= col_types.size() || col_types[slot].id() != LogicalTypeId::VARCHAR ||
        (slot < col_eligible.size() && col_eligible[slot] == 0u)) {
        return false;
    }
    ast_analysis::CheckNonBinaryCollationTypeOrThrowAst(col_types[slot]);
    op.like_desc.collation_is_non_binary = 0u;
    op.SyncPointers();
    slot_out = slot;
    op_out = std::move(op);
    return true;
}

inline bool IsFixedBitmaskLeafAst(const Expression &expr,
                                  const std::vector<LogicalType> &col_types,
                                  const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                  const std::vector<uint8_t> &col_eligible) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN ||
        !ast_analysis::IsSafeDirectBitmaskFixedExpr(expr) ||
        !ast_analysis::IsNonThrowingExpr(expr, ast_analysis::NonThrowingProofMode::PAYLOAD_PRUNER)) {
        return false;
    }
    std::unordered_set<uint64_t> binds;
    std::unordered_set<idx_t> refs;
    bool bad = false;
    if (!ast_analysis::CollectExprRefsAst(expr, binds, refs, bad) || bad ||
        (binds.empty() && refs.empty())) {
        return false;
    }
    for (auto it = binds.begin(); it != binds.end(); ++it) {
        auto sit = bind_to_slot.find(*it);
        if (sit == bind_to_slot.end() || sit->second >= col_types.size() ||
            (sit->second < col_eligible.size() && col_eligible[sit->second] == 0u) ||
            !ast_analysis::IsSafeDirectBitmaskFixedType(col_types[sit->second])) {
            return false;
        }
    }
    for (auto it = refs.begin(); it != refs.end(); ++it) {
        const size_t s = static_cast<size_t>(*it);
        if (s >= col_types.size() || (s < col_eligible.size() && col_eligible[s] == 0u) ||
            !ast_analysis::IsSafeDirectBitmaskFixedType(col_types[s])) {
            return false;
        }
    }
    return true;
}

inline bool ExprHasDivModOpAst(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const std::string ln = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        if (ln == "/" || ln == "//" || ln == "%" || ln == "div" || ln == "mod" ||
            ln == "fdiv" || ln == "fmod") {
            return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        if (!found && ExprHasDivModOpAst(ch)) found = true;
    });
    return found;
}

inline bool IsGeneralBitmaskLeafAst(const Expression &expr,
                                    const std::vector<LogicalType> &col_types,
                                    const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                    const std::vector<uint8_t> &col_eligible) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN ||
        expr.IsVolatile() || expr.HasSubquery() || ast_analysis::ExprContainsErrorFunc(expr) ||
        condition_policy::NeedsActiveRows(expr) || ExprHasDivModOpAst(expr) ||
        !ast_analysis::IsNonThrowingExpr(expr, ast_analysis::NonThrowingProofMode::PAYLOAD_PRUNER)) {
        return false;
    }
    ast_analysis::CheckNonBinaryCollationOrThrowAst(expr);
    std::unordered_set<uint64_t> binds;
    std::unordered_set<idx_t> refs;
    bool bad = false;
    if (!ast_analysis::CollectExprRefsAst(expr, binds, refs, bad) || bad ||
        (binds.empty() && refs.empty())) {
        return false;
    }
    for (auto it = binds.begin(); it != binds.end(); ++it) {
        auto sit = bind_to_slot.find(*it);
        if (sit == bind_to_slot.end() || sit->second >= col_types.size() ||
            (sit->second < col_eligible.size() && col_eligible[sit->second] == 0u)) {
            return false;
        }
        ast_analysis::CheckNonBinaryCollationTypeOrThrowAst(col_types[sit->second]);
    }
    for (auto it = refs.begin(); it != refs.end(); ++it) {
        const size_t s = static_cast<size_t>(*it);
        if (s >= col_types.size() || (s < col_eligible.size() && col_eligible[s] == 0u)) {
            return false;
        }
        ast_analysis::CheckNonBinaryCollationTypeOrThrowAst(col_types[s]);
    }
    return true;
}

inline bool HasFastBitmaskLeaf(const BitmaskFilterNode &nd) {
    switch (nd.kind) {
    case BitmaskFilterNodeKind::CONST_FALSE:
    case BitmaskFilterNodeKind::STRING_OPS_CONJ:
    case BitmaskFilterNodeKind::STRING_OPS_DISJ:
    case BitmaskFilterNodeKind::FIXED_EXPR:
        return true;
    case BitmaskFilterNodeKind::AND_NODE:
    case BitmaskFilterNodeKind::OR_NODE:
        for (size_t i = 0u; i < nd.children.size(); ++i) {
            if (HasFastBitmaskLeaf(nd.children[i])) return true;
        }
        return false;
    case BitmaskFilterNodeKind::GENERAL_BOOL_EXPR:
    default:
        return false;
    }
}

inline bool ExtractVarcharInListNodeAst(const BoundOperatorExpression &op,
                                        const std::vector<LogicalType> &col_types,
                                        const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                        const std::vector<uint8_t> &col_eligible,
                                        BitmaskFilterNode &out) {
    const ExpressionType et = op.GetExpressionType();
    if ((et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) ||
        op.children.size() < 2u || !op.children[0]) {
        return false;
    }
    size_t slot = 0u;
    if (!ResolveDirectColSlotAst(*op.children[0], col_types, bind_to_slot, col_eligible, slot) ||
        col_types[slot].id() != LogicalTypeId::VARCHAR ||
        op.children[0]->return_type != col_types[slot]) {
        return false;
    }
    ast_analysis::CheckNonBinaryCollationTypeOrThrowAst(col_types[slot]);

    bool any_null = false;
    std::vector<std::string> lits;
    std::unordered_set<std::string> seen;
    lits.reserve(op.children.size() - 1u);
    for (size_t i = 1u; i < op.children.size(); ++i) {
        if (!op.children[i] || op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const Value &val = op.children[i]->Cast<BoundConstantExpression>().value;
        if (val.IsNull()) {
            any_null = true;
            continue;
        }
        if (val.type().id() != LogicalTypeId::VARCHAR) return false;
        const std::string s = StringValue::Get(val);
        if (s.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return false;
        if (seen.insert(s).second) {
            if (lits.size() >= kMaxInListLiterals) return false;
            lits.push_back(s);
        }
    }

    const bool is_not_in = (et == ExpressionType::COMPARE_NOT_IN);
    // WHERE-context SQL 3VL (IS TRUE projection):
    // - `col NOT IN (..., NULL)` is FALSE or NULL for every row -> CONST_FALSE.
    // - `col IN (NULL, ...)` drops NULL literals; if none remain -> CONST_FALSE.
    if ((is_not_in && any_null) || lits.empty()) {
        out = BitmaskFilterNode();
        out.kind = BitmaskFilterNodeKind::CONST_FALSE;
        return true;
    }

    const size_t kBatch = static_cast<size_t>(TENZZA_STRING_MASK_PRED_MAX_OPS);
    std::vector<BitmaskFilterNode> batches;
    for (size_t pos = 0u; pos < lits.size(); pos += kBatch) {
        const size_t end = std::min<size_t>(lits.size(), pos + kBatch);
        BitmaskFilterNode bn;
        bn.kind = is_not_in ? BitmaskFilterNodeKind::STRING_OPS_CONJ
                            : ((end - pos > 1u) ? BitmaskFilterNodeKind::STRING_OPS_DISJ
                                                : BitmaskFilterNodeKind::STRING_OPS_CONJ);
        bn.str_slot = slot;
        bn.str_ops.reserve(end - pos);
        for (size_t j = pos; j < end; ++j) {
            bn.str_ops.push_back(MakeVarcharEqOpAst(lits[j], is_not_in));
        }
        batches.push_back(std::move(bn));
    }
    if (batches.size() == 1u) {
        out = std::move(batches[0]);
        return true;
    }
    out = BitmaskFilterNode();
    out.kind = is_not_in ? BitmaskFilterNodeKind::AND_NODE : BitmaskFilterNodeKind::OR_NODE;
    out.children = std::move(batches);
    return true;
}

inline void FlattenSameConjunctionAst(const Expression &expr, ExpressionType target_et,
                                      std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.GetExpressionType() == target_et) {
        const BoundConjunctionExpression &c = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < c.children.size(); ++i) {
            if (c.children[i]) FlattenSameConjunctionAst(*c.children[i], target_et, out);
        }
        return;
    }
    out.push_back(&expr);
}

inline bool BuildBitmaskFilterNodeRec(const Expression &expr,
                                      const std::vector<LogicalType> &col_types,
                                      const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                      const std::vector<uint8_t> &col_eligible,
                                      int depth, size_t &budget, BitmaskFilterNode &out) {
    if (depth > kMaxTreeDepth || budget == 0u ||
        expr.return_type.id() != LogicalTypeId::BOOLEAN ||
        expr.IsVolatile() || expr.HasSubquery() || ast_analysis::ExprContainsErrorFunc(expr)) {
        return false;
    }
    --budget;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        const Value &v = expr.Cast<BoundConstantExpression>().value;
        if (v.IsNull() || (v.type().id() == LogicalTypeId::BOOLEAN && !BooleanValue::Get(v))) {
            out = BitmaskFilterNode();
            out.kind = BitmaskFilterNodeKind::CONST_FALSE;
            return true;
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const ExpressionType et = expr.GetExpressionType();
        if (et != ExpressionType::CONJUNCTION_AND && et != ExpressionType::CONJUNCTION_OR) {
            return false;
        }
        std::vector<const Expression *> flat;
        FlattenSameConjunctionAst(expr, et, flat);
        if (flat.empty()) return false;
        if (flat.size() <= 8u && IsFixedBitmaskLeafAst(expr, col_types, bind_to_slot, col_eligible)) {
            out = BitmaskFilterNode();
            out.kind = BitmaskFilterNodeKind::FIXED_EXPR;
            out.fixed_expr = &expr;
            return true;
        }
        const bool is_and = (et == ExpressionType::CONJUNCTION_AND);
        bool any_const_false = false;
        std::vector<BitmaskFilterNode> kids;
        kids.reserve(flat.size());
        for (size_t i = 0u; i < flat.size(); ++i) {
            BitmaskFilterNode ch;
            if (!BuildBitmaskFilterNodeRec(*flat[i], col_types, bind_to_slot, col_eligible,
                                           depth + 1, budget, ch)) {
                return false;
            }
            if (ch.kind == BitmaskFilterNodeKind::CONST_FALSE) {
                if (is_and) any_const_false = true;
                continue;
            }
            if (any_const_false) continue;
            bool merged = false;
            if (is_and && ch.kind == BitmaskFilterNodeKind::STRING_OPS_CONJ) {
                for (size_t j = 0u; j < kids.size(); ++j) {
                    if (kids[j].kind == BitmaskFilterNodeKind::STRING_OPS_CONJ &&
                        kids[j].str_slot == ch.str_slot &&
                        kids[j].str_ops.size() + ch.str_ops.size() <=
                            static_cast<size_t>(TENZZA_STRING_MASK_PRED_MAX_OPS)) {
                        for (size_t k = 0u; k < ch.str_ops.size(); ++k) {
                            const bool npos = (ch.str_ops[k].op_kind != TENZZA_STR_OP_NEQ &&
                                               ch.str_ops[k].like_desc.negated == 0u);
                            const bool fneg = !kids[j].str_ops.empty() &&
                                              (kids[j].str_ops[0].op_kind == TENZZA_STR_OP_NEQ ||
                                               kids[j].str_ops[0].like_desc.negated != 0u);
                            kids[j].str_ops.push_back(std::move(ch.str_ops[k]));
                            if (npos && fneg) std::swap(kids[j].str_ops[0], kids[j].str_ops.back());
                        }
                        merged = true;
                        break;
                    }
                }
            } else if (!is_and &&
                       (ch.kind == BitmaskFilterNodeKind::STRING_OPS_DISJ ||
                        (ch.kind == BitmaskFilterNodeKind::STRING_OPS_CONJ &&
                         ch.str_ops.size() == 1u))) {
                for (size_t j = 0u; j < kids.size(); ++j) {
                    const bool compat =
                        (kids[j].kind == BitmaskFilterNodeKind::STRING_OPS_DISJ ||
                         (kids[j].kind == BitmaskFilterNodeKind::STRING_OPS_CONJ &&
                          kids[j].str_ops.size() == 1u));
                    if (compat && kids[j].str_slot == ch.str_slot &&
                        kids[j].str_ops.size() + ch.str_ops.size() <=
                            static_cast<size_t>(TENZZA_STRING_MASK_PRED_MAX_OPS)) {
                        kids[j].kind = BitmaskFilterNodeKind::STRING_OPS_DISJ;
                        for (size_t k = 0u; k < ch.str_ops.size(); ++k) {
                            kids[j].str_ops.push_back(std::move(ch.str_ops[k]));
                        }
                        merged = true;
                        break;
                    }
                }
            }
            if (!merged) kids.push_back(std::move(ch));
        }
        if (any_const_false || kids.empty()) {
            out = BitmaskFilterNode();
            out.kind = BitmaskFilterNodeKind::CONST_FALSE;
            return true;
        }
        if (kids.size() == 1u) {
            out = std::move(kids[0]);
            return true;
        }
        if (is_and) {
            auto rank_and_child = [](BitmaskFilterNodeKind k) -> int {
                if (k == BitmaskFilterNodeKind::FIXED_EXPR) return 0;
                if (k == BitmaskFilterNodeKind::STRING_OPS_CONJ ||
                    k == BitmaskFilterNodeKind::STRING_OPS_DISJ) return 1;
                if (k == BitmaskFilterNodeKind::GENERAL_BOOL_EXPR) return 3;
                return 2;
            };
            std::stable_sort(kids.begin(), kids.end(),
                             [&](const BitmaskFilterNode &a, const BitmaskFilterNode &b) {
                                 return rank_and_child(a.kind) < rank_and_child(b.kind);
                             });
        }
        out = BitmaskFilterNode();
        out.kind = is_and ? BitmaskFilterNodeKind::AND_NODE : BitmaskFilterNodeKind::OR_NODE;
        out.children = std::move(kids);
        return true;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (ExtractVarcharInListNodeAst(op, col_types, bind_to_slot, col_eligible, out)) {
            return true;
        }
    }
    size_t s_slot = 0u;
    LoweredStringOp s_op;
    if (ExtractDirectStringPredOpAst(expr, col_types, bind_to_slot, col_eligible, s_slot, s_op)) {
        out = BitmaskFilterNode();
        out.kind = BitmaskFilterNodeKind::STRING_OPS_CONJ;
        out.str_slot = s_slot;
        out.str_ops.push_back(std::move(s_op));
        return true;
    }
    if (IsFixedBitmaskLeafAst(expr, col_types, bind_to_slot, col_eligible)) {
        out = BitmaskFilterNode();
        out.kind = BitmaskFilterNodeKind::FIXED_EXPR;
        out.fixed_expr = &expr;
        return true;
    }
    if (IsGeneralBitmaskLeafAst(expr, col_types, bind_to_slot, col_eligible)) {
        out = BitmaskFilterNode();
        out.kind = BitmaskFilterNodeKind::GENERAL_BOOL_EXPR;
        out.fixed_expr = &expr;
        return true;
    }
    return false;
}

inline bool BuildBitmaskFilterTree(const Expression &expr,
                                   const std::vector<LogicalType> &col_types,
                                   const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                   const std::vector<uint8_t> &col_eligible,
                                   ExprLoweringSite site, BitmaskFilterNode &out) {
    if (site != ExprLoweringSite::WHERE_FILTER && site != ExprLoweringSite::HAVING_FILTER &&
        site != ExprLoweringSite::AGG_FILTER && site != ExprLoweringSite::JOIN_RESIDUAL) {
        return false;
    }
    ast_analysis::CheckNonBinaryCollationOrThrowAst(expr);
    size_t budget = kMaxTreeNodes;
    BitmaskFilterNode built;
    if (!BuildBitmaskFilterNodeRec(expr, col_types, bind_to_slot, col_eligible, 0, budget, built) ||
        !HasFastBitmaskLeaf(built)) {
        return false;
    }
    out = std::move(built);
    return true;
}

} // namespace bitmask_filter
} // namespace tenzza
} // namespace duckdb
