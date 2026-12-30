// SPDX-License-Identifier: Apache-2.0
// Pure-storage tri-state per-RG ZoneMap classifier (PRUNED / ALL_MATCH / PARTIAL),
// zero-chunk-read ungrouped metadata aggregate evaluator, and merged tri-state bitmask
// builder for `.tzdb` tables.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12).

#include "storage/tzdb_rg_tristate_prune.hpp"

#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "storage/row_group_pruner.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/time.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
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
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int32_t kLocalCpuPredIsNull = 100;
static const int32_t kLocalCpuPredIsNotNull = 101;

inline uint64_t PackTriStateBindKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(b.column_index);
}

inline bool HasNonBinaryVarcharCollationLocal(const LogicalType &t) {
    if (t.id() != LogicalTypeId::VARCHAR) return false;
    const std::string col = StringUtil::Lower(StringType::GetCollation(t));
    return !col.empty() && col != "binary";
}

inline bool IsWideningSafeIntCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst) return true;
    const LogicalTypeId s = src.id(), d = dst.id();
    if (s == LogicalTypeId::TINYINT) {
        return d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER ||
               d == LogicalTypeId::BIGINT || d == LogicalTypeId::HUGEINT;
    }
    if (s == LogicalTypeId::SMALLINT) {
        return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT ||
               d == LogicalTypeId::HUGEINT;
    }
    if (s == LogicalTypeId::INTEGER) {
        return d == LogicalTypeId::BIGINT || d == LogicalTypeId::HUGEINT;
    }
    if (s == LogicalTypeId::BIGINT) {
        return d == LogicalTypeId::HUGEINT;
    }
    if (s == LogicalTypeId::UTINYINT) {
        return d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER ||
               d == LogicalTypeId::BIGINT || d == LogicalTypeId::HUGEINT ||
               d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER ||
               d == LogicalTypeId::UBIGINT;
    }
    if (s == LogicalTypeId::USMALLINT) {
        return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT ||
               d == LogicalTypeId::HUGEINT || d == LogicalTypeId::UINTEGER ||
               d == LogicalTypeId::UBIGINT;
    }
    if (s == LogicalTypeId::UINTEGER) {
        return d == LogicalTypeId::BIGINT || d == LogicalTypeId::HUGEINT ||
               d == LogicalTypeId::UBIGINT;
    }
    if (s == LogicalTypeId::UBIGINT) {
        return d == LogicalTypeId::HUGEINT;
    }
    return false;
}

// Conservative non-throwing / non-volatile / binary-collation guard across an expression tree.
bool IsExprSafeForTriStateSkip(const Expression &expr, int depth) {
    if (depth > 64) return false;
    if (expr.IsVolatile() || expr.HasSubquery()) return false;
    if (HasNonBinaryVarcharCollationLocal(expr.return_type)) return false;

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) return false;
        if (!ce.try_cast && !IsWideningSafeIntCast(ce.child->return_type, ce.return_type)) {
            return false;
        }
        return IsExprSafeForTriStateSkip(*ce.child, depth + 1);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string cname = CanonicalFuncName(fn);
        if (cname == "error") return false;
        // Only allow known non-throwing string/null-safe predicates inside mixed expressions;
        // fail closed on arbitrary functions that might trap at runtime.
        if (cname != "~~" && cname != "!~~" && cname != "like_escape" && cname != "prefix" &&
            cname != "suffix" && cname != "contains" && cname != "strlen" &&
            cname != "octet_length" && cname != "length" && cname != "lower" && cname != "upper") {
            return false;
        }
    } else if (cls != ExpressionClass::BOUND_COMPARISON &&
               cls != ExpressionClass::BOUND_CONJUNCTION &&
               cls != ExpressionClass::BOUND_BETWEEN &&
               cls != ExpressionClass::BOUND_OPERATOR) {
        return false;
    }

    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !IsExprSafeForTriStateSkip(child, depth + 1)) ok = false;
    });
    return ok;
}

inline bool IsExactIntFamilyType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

inline bool IsTzdbOrderedIntLikeColType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIME:
        return true;
    case LogicalTypeId::DECIMAL: {
        const PhysicalType pt = t.InternalType();
        return pt == PhysicalType::INT16 || pt == PhysicalType::INT32 || pt == PhysicalType::INT64;
    }
    default:
        return false;
    }
}

bool ExtractValueToI128(const Value &val, const LogicalType &col_type, __int128 &out) {
    if (val.IsNull()) return false;
    const LogicalType &vt = val.type();
    if (col_type.id() == LogicalTypeId::DECIMAL) {
        if (vt != col_type) return false;
        switch (col_type.InternalType()) {
        case PhysicalType::INT16: out = static_cast<__int128>(SmallIntValue::Get(val)); return true;
        case PhysicalType::INT32: out = static_cast<__int128>(IntegerValue::Get(val)); return true;
        case PhysicalType::INT64: out = static_cast<__int128>(BigIntValue::Get(val)); return true;
        default: return false;
        }
    }
    if (col_type.id() == LogicalTypeId::BOOLEAN) {
        if (vt.id() != LogicalTypeId::BOOLEAN) return false;
        out = BooleanValue::Get(val) ? static_cast<__int128>(1) : static_cast<__int128>(0);
        return true;
    }
    if (col_type.id() == LogicalTypeId::DATE || col_type.id() == LogicalTypeId::TIMESTAMP ||
        col_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
        col_type.id() == LogicalTypeId::TIMESTAMP_SEC ||
        col_type.id() == LogicalTypeId::TIMESTAMP_MS ||
        col_type.id() == LogicalTypeId::TIMESTAMP_NS || col_type.id() == LogicalTypeId::TIME) {
        if (vt.id() != col_type.id()) return false;
        if (vt.id() == LogicalTypeId::DATE) {
            out = static_cast<__int128>(val.GetValue<date_t>().days);
            return true;
        }
        if (vt.id() == LogicalTypeId::TIME) {
            out = static_cast<__int128>(val.GetValue<dtime_t>().micros);
            return true;
        }
        out = static_cast<__int128>(BigIntValue::Get(val));
        return true;
    }
    if (!IsExactIntFamilyType(col_type) || !IsExactIntFamilyType(vt)) return false;
    switch (vt.id()) {
    case LogicalTypeId::TINYINT: out = static_cast<__int128>(TinyIntValue::Get(val)); return true;
    case LogicalTypeId::SMALLINT: out = static_cast<__int128>(SmallIntValue::Get(val)); return true;
    case LogicalTypeId::INTEGER: out = static_cast<__int128>(IntegerValue::Get(val)); return true;
    case LogicalTypeId::BIGINT: out = static_cast<__int128>(BigIntValue::Get(val)); return true;
    case LogicalTypeId::UTINYINT: out = static_cast<__int128>(UTinyIntValue::Get(val)); return true;
    case LogicalTypeId::USMALLINT: out = static_cast<__int128>(USmallIntValue::Get(val)); return true;
    case LogicalTypeId::UINTEGER: out = static_cast<__int128>(UIntegerValue::Get(val)); return true;
    case LogicalTypeId::UBIGINT: out = static_cast<__int128>(UBigIntValue::Get(val)); return true;
    case LogicalTypeId::HUGEINT: {
        const hugeint_t h = HugeIntValue::Get(val);
        out = (static_cast<__int128>(h.upper) << 64) | static_cast<__int128>(h.lower);
        return true;
    }
    default: return false;
    }
}

inline ExpressionType FlipComparison(ExpressionType et) {
    switch (et) {
    case ExpressionType::COMPARE_LESSTHAN: return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN: return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default: return et;
    }
}

inline TzdbRgTriState CombineAnd(TzdbRgTriState a, TzdbRgTriState b) {
    if (a == TzdbRgTriState::PRUNED || b == TzdbRgTriState::PRUNED) return TzdbRgTriState::PRUNED;
    if (a == TzdbRgTriState::ALL_MATCH && b == TzdbRgTriState::ALL_MATCH) return TzdbRgTriState::ALL_MATCH;
    return TzdbRgTriState::PARTIAL;
}

inline TzdbRgTriState CombineOr(TzdbRgTriState a, TzdbRgTriState b) {
    if (a == TzdbRgTriState::ALL_MATCH || b == TzdbRgTriState::ALL_MATCH) return TzdbRgTriState::ALL_MATCH;
    if (a == TzdbRgTriState::PRUNED && b == TzdbRgTriState::PRUNED) return TzdbRgTriState::PRUNED;
    return TzdbRgTriState::PARTIAL;
}

// Extracts exact [lo, hi] in __int128 plus nullability for column `cidx` at row group `rg`.
// Fail-closed: returns `has_bounds = false` on floating/NaN/VARCHAR/HUGEINT/missing stats.
void ReadRgColStatsI128(const TzdbTableHandle &tz, uint32_t cidx, uint32_t rg,
                        bool &all_null_out, bool &no_null_out, bool &has_bounds_out,
                        __int128 &lo_out, __int128 &hi_out) {
    all_null_out = false;
    no_null_out = false;
    has_bounds_out = false;
    lo_out = 0;
    hi_out = 0;
    if (cidx >= tz.num_cols() || rg >= tz.rg_count()) return;
    const TzdbColSchema &sc = tz.col_schema(cidx);
    const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
    const TzdbRgZoneMap &zm = cd.zone_map;
    if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL || zm.null_count >= cd.row_count) {
        all_null_out = true;
        return;
    }
    no_null_out = (cd.validity_mode == TZDB_VAL_ALL_VALID && zm.null_count == 0ULL);
    if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.logical_type == TZDB_TYPE_HUGEINT ||
        sc.type_width == 0u || sc.type_width > 8u || IsTzdbFixedFloating(sc.logical_type)) {
        return;
    }
    if (zm.has_min_max == 0u || zm.is_floating != 0u) return;
    if (zm.is_unsigned != 0u) {
        uint64_t mnu = 0ULL, mxu = 0ULL;
        std::memcpy(&mnu, &zm.min_i64, 8u);
        std::memcpy(&mxu, &zm.max_i64, 8u);
        if (mnu > mxu) return;
        lo_out = static_cast<__int128>(mnu);
        hi_out = static_cast<__int128>(mxu);
    } else {
        if (zm.min_i64 > zm.max_i64) return;
        lo_out = static_cast<__int128>(zm.min_i64);
        hi_out = static_cast<__int128>(zm.max_i64);
    }
    has_bounds_out = true;
}

TzdbRgTriState EvalCmpBoundsTriState(ExpressionType et, bool all_null, bool no_null,
                                     bool has_bounds, __int128 lo, __int128 hi, __int128 c) {
    if (all_null) return TzdbRgTriState::PRUNED;
    if (!has_bounds) return TzdbRgTriState::PARTIAL;
    switch (et) {
    case ExpressionType::COMPARE_EQUAL:
        if (c < lo || c > hi) return TzdbRgTriState::PRUNED;
        if (no_null && lo == c && hi == c) return TzdbRgTriState::ALL_MATCH;
        return TzdbRgTriState::PARTIAL;
    case ExpressionType::COMPARE_NOTEQUAL:
        if (lo == hi && lo == c) return TzdbRgTriState::PRUNED;
        if (no_null && (c < lo || c > hi)) return TzdbRgTriState::ALL_MATCH;
        return TzdbRgTriState::PARTIAL;
    case ExpressionType::COMPARE_LESSTHAN:
        if (lo >= c) return TzdbRgTriState::PRUNED;
        if (no_null && hi < c) return TzdbRgTriState::ALL_MATCH;
        return TzdbRgTriState::PARTIAL;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        if (lo > c) return TzdbRgTriState::PRUNED;
        if (no_null && hi <= c) return TzdbRgTriState::ALL_MATCH;
        return TzdbRgTriState::PARTIAL;
    case ExpressionType::COMPARE_GREATERTHAN:
        if (hi <= c) return TzdbRgTriState::PRUNED;
        if (no_null && lo > c) return TzdbRgTriState::ALL_MATCH;
        return TzdbRgTriState::PARTIAL;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        if (hi < c) return TzdbRgTriState::PRUNED;
        if (no_null && lo >= c) return TzdbRgTriState::ALL_MATCH;
        return TzdbRgTriState::PARTIAL;
    default:
        return TzdbRgTriState::PARTIAL;
    }
}

struct TriStateColRef {
    uint32_t cidx;
    LogicalType col_type;
    bool ordered_int_like;
    TriStateColRef() : cidx(0u), col_type(LogicalType::INVALID), ordered_int_like(false) {}
};

struct TriStateNode {
    enum Kind : uint8_t {
        PARTIAL_LEAF = 0u,
        AND_NODE = 1u,
        OR_NODE = 2u,
        IS_NULL_NODE = 3u,
        IS_NOT_NULL_NODE = 4u,
        CMP_NODE = 5u,
        IN_NODE = 6u,
        ALWAYS_PRUNED = 7u
    };
    Kind kind;
    uint32_t cidx;
    ExpressionType cmp_op;
    __int128 cmp_val;
    std::vector<__int128> in_vals;
    std::vector<TriStateNode> children;

    TriStateNode()
        : kind(PARTIAL_LEAF),
          cidx(0u),
          cmp_op(ExpressionType::INVALID),
          cmp_val(0) {}
};

bool ResolveExprToTriStateCol(const Expression &expr,
                              const std::vector<TriStateColRef> &slots,
                              const std::unordered_map<uint64_t, size_t> &b2s,
                              size_t &slot_out, bool allow_widening_cast) {
    const Expression *cur = &expr;
    while (allow_widening_cast && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &ce = cur->Cast<BoundCastExpression>();
        if (!ce.child || !IsWideningSafeIntCast(ce.child->return_type, ce.return_type)) {
            return false;
        }
        cur = ce.child.get();
    }
    size_t idx = slots.size();
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        idx = static_cast<size_t>(cur->Cast<BoundReferenceExpression>().index);
    } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = cur->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        auto it = b2s.find(PackTriStateBindKey(cr.binding));
        if (it != b2s.end()) idx = it->second;
    }
    if (idx >= slots.size() || slots[idx].cidx == std::numeric_limits<uint32_t>::max()) return false;
    if (slots[idx].col_type != cur->return_type) return false;
    slot_out = idx;
    return true;
}

TriStateNode BuildTriStateNode(const Expression &expr, const std::vector<TriStateColRef> &slots,
                               const std::unordered_map<uint64_t, size_t> &b2s, int depth) {
    TriStateNode node;
    if (depth > 64) return node;
    const ExpressionClass cls = expr.GetExpressionClass();

    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.children.empty()) return node;
        node.kind = (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                        ? TriStateNode::AND_NODE
                        : TriStateNode::OR_NODE;
        node.children.reserve(conj.children.size());
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i]) return TriStateNode();
            node.children.push_back(BuildTriStateNode(*conj.children[i], slots, b2s, depth + 1));
        }
        return node;
    }

    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            size_t slot = 0u;
            if (op.children.size() == 1u && op.children[0] &&
                ResolveExprToTriStateCol(*op.children[0], slots, b2s, slot, true)) {
                node.kind = (et == ExpressionType::OPERATOR_IS_NULL)
                                ? TriStateNode::IS_NULL_NODE
                                : TriStateNode::IS_NOT_NULL_NODE;
                node.cidx = slots[slot].cidx;
                return node;
            }
            return node;
        }
        if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u && op.children[0]) {
            size_t slot = 0u;
            if (!ResolveExprToTriStateCol(*op.children[0], slots, b2s, slot, true) ||
                !slots[slot].ordered_int_like) {
                return node;
            }
            std::vector<__int128> vals;
            vals.reserve(op.children.size() - 1u);
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return node;
                }
                const Value &v = op.children[i]->Cast<BoundConstantExpression>().value;
                if (v.IsNull()) continue;
                __int128 iv = 0;
                if (!ExtractValueToI128(v, slots[slot].col_type, iv)) return node;
                vals.push_back(iv);
            }
            if (vals.empty()) {
                node.kind = TriStateNode::ALWAYS_PRUNED;
                return node;
            }
            std::sort(vals.begin(), vals.end());
            vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
            node.kind = TriStateNode::IN_NODE;
            node.cidx = slots[slot].cidx;
            node.in_vals = std::move(vals);
            return node;
        }
        return node;
    }

    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        if (!cmp.left || !cmp.right) return node;
        if (et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL &&
            et != ExpressionType::COMPARE_LESSTHAN &&
            et != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            et != ExpressionType::COMPARE_GREATERTHAN &&
            et != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return node;
        }
        size_t slot = 0u;
        const Expression *const_side = nullptr;
        ExpressionType eff_et = et;
        if (ResolveExprToTriStateCol(*cmp.left, slots, b2s, slot, true) &&
            cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const_side = cmp.right.get();
        } else if (ResolveExprToTriStateCol(*cmp.right, slots, b2s, slot, true) &&
                   cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const_side = cmp.left.get();
            eff_et = FlipComparison(et);
        } else {
            return node;
        }
        if (!slots[slot].ordered_int_like) return node;
        const Value &val = const_side->Cast<BoundConstantExpression>().value;
        if (val.IsNull()) {
            node.kind = TriStateNode::ALWAYS_PRUNED;
            return node;
        }
        __int128 c = 0;
        if (!ExtractValueToI128(val, slots[slot].col_type, c)) return node;
        node.kind = TriStateNode::CMP_NODE;
        node.cidx = slots[slot].cidx;
        node.cmp_op = eff_et;
        node.cmp_val = c;
        return node;
    }

    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const auto &bt = expr.Cast<BoundBetweenExpression>();
        size_t slot = 0u;
        if (!bt.input || !bt.lower || !bt.upper ||
            !ResolveExprToTriStateCol(*bt.input, slots, b2s, slot, true) ||
            !slots[slot].ordered_int_like ||
            bt.lower->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
            bt.upper->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return node;
        }
        const Value &lv = bt.lower->Cast<BoundConstantExpression>().value;
        const Value &uv = bt.upper->Cast<BoundConstantExpression>().value;
        if (lv.IsNull() || uv.IsNull()) {
            node.kind = TriStateNode::ALWAYS_PRUNED;
            return node;
        }
        __int128 lc = 0, uc = 0;
        if (!ExtractValueToI128(lv, slots[slot].col_type, lc) ||
            !ExtractValueToI128(uv, slots[slot].col_type, uc)) {
            return node;
        }
        TriStateNode lo_n;
        lo_n.kind = TriStateNode::CMP_NODE;
        lo_n.cidx = slots[slot].cidx;
        lo_n.cmp_op = bt.lower_inclusive ? ExpressionType::COMPARE_GREATERTHANOREQUALTO
                                         : ExpressionType::COMPARE_GREATERTHAN;
        lo_n.cmp_val = lc;

        TriStateNode hi_n;
        hi_n.kind = TriStateNode::CMP_NODE;
        hi_n.cidx = slots[slot].cidx;
        hi_n.cmp_op = bt.upper_inclusive ? ExpressionType::COMPARE_LESSTHANOREQUALTO
                                         : ExpressionType::COMPARE_LESSTHAN;
        hi_n.cmp_val = uc;

        node.kind = TriStateNode::AND_NODE;
        node.children.push_back(std::move(lo_n));
        node.children.push_back(std::move(hi_n));
        return node;
    }

    return node;
}

TzdbRgTriState EvalTriStateNodeForRg(const TzdbTableHandle &tz, const TriStateNode &node,
                                     uint32_t rg) {
    switch (node.kind) {
    case TriStateNode::PARTIAL_LEAF:
        return TzdbRgTriState::PARTIAL;
    case TriStateNode::ALWAYS_PRUNED:
        return TzdbRgTriState::PRUNED;
    case TriStateNode::AND_NODE: {
        TzdbRgTriState acc = TzdbRgTriState::ALL_MATCH;
        for (size_t i = 0u; i < node.children.size(); ++i) {
            acc = CombineAnd(acc, EvalTriStateNodeForRg(tz, node.children[i], rg));
            if (acc == TzdbRgTriState::PRUNED) return TzdbRgTriState::PRUNED;
        }
        return acc;
    }
    case TriStateNode::OR_NODE: {
        TzdbRgTriState acc = TzdbRgTriState::PRUNED;
        for (size_t i = 0u; i < node.children.size(); ++i) {
            acc = CombineOr(acc, EvalTriStateNodeForRg(tz, node.children[i], rg));
            if (acc == TzdbRgTriState::ALL_MATCH) return TzdbRgTriState::ALL_MATCH;
        }
        return acc;
    }
    case TriStateNode::IS_NULL_NODE: {
        bool all_null = false, no_null = false, hb = false;
        __int128 lo = 0, hi = 0;
        ReadRgColStatsI128(tz, node.cidx, rg, all_null, no_null, hb, lo, hi);
        if (all_null) return TzdbRgTriState::ALL_MATCH;
        if (no_null) return TzdbRgTriState::PRUNED;
        return TzdbRgTriState::PARTIAL;
    }
    case TriStateNode::IS_NOT_NULL_NODE: {
        bool all_null = false, no_null = false, hb = false;
        __int128 lo = 0, hi = 0;
        ReadRgColStatsI128(tz, node.cidx, rg, all_null, no_null, hb, lo, hi);
        if (no_null) return TzdbRgTriState::ALL_MATCH;
        if (all_null) return TzdbRgTriState::PRUNED;
        return TzdbRgTriState::PARTIAL;
    }
    case TriStateNode::CMP_NODE: {
        bool all_null = false, no_null = false, hb = false;
        __int128 lo = 0, hi = 0;
        ReadRgColStatsI128(tz, node.cidx, rg, all_null, no_null, hb, lo, hi);
        return EvalCmpBoundsTriState(node.cmp_op, all_null, no_null, hb, lo, hi, node.cmp_val);
    }
    case TriStateNode::IN_NODE: {
        bool all_null = false, no_null = false, hb = false;
        __int128 lo = 0, hi = 0;
        ReadRgColStatsI128(tz, node.cidx, rg, all_null, no_null, hb, lo, hi);
        if (all_null) return TzdbRgTriState::PRUNED;
        if (!hb) return TzdbRgTriState::PARTIAL;
        bool any_in_range = false;
        for (size_t i = 0u; i < node.in_vals.size(); ++i) {
            if (node.in_vals[i] >= lo && node.in_vals[i] <= hi) {
                any_in_range = true;
                break;
            }
        }
        if (!any_in_range) return TzdbRgTriState::PRUNED;
        if (no_null && lo == hi) {
            return TzdbRgTriState::ALL_MATCH;
        }
        if (no_null && hi >= lo && (hi - lo) < static_cast<__int128>(64) &&
            static_cast<size_t>(hi - lo + 1) <= node.in_vals.size()) {
            bool covers_all = true;
            for (__int128 v = lo; v <= hi; ++v) {
                if (!std::binary_search(node.in_vals.begin(), node.in_vals.end(), v)) {
                    covers_all = false;
                    break;
                }
            }
            if (covers_all) return TzdbRgTriState::ALL_MATCH;
        }
        return TzdbRgTriState::PARTIAL;
    }
    default:
        return TzdbRgTriState::PARTIAL;
    }
}

bool ClassifyTriStateSlotsImpl(const TzdbTableHandle &tz,
                               const std::vector<TriStateColRef> &slots,
                               const vector<ColumnBinding> &col_bindings,
                               const vector<unique_ptr<Expression>> &preds,
                               TzdbRgTriStateResult &out) {
    out.Clear();
    const uint32_t nrgs = tz.rg_count();
    if (nrgs == 0u || preds.empty()) return false;
    for (size_t i = 0u; i < preds.size(); ++i) {
        if (!preds[i] || !IsExprSafeForTriStateSkip(*preds[i], 0)) return false;
    }

    std::unordered_map<uint64_t, size_t> b2s;
    b2s.reserve(col_bindings.size());
    for (size_t i = 0u; i < col_bindings.size() && i < slots.size(); ++i) {
        b2s[PackTriStateBindKey(col_bindings[i])] = i;
    }

    TriStateNode root;
    root.kind = TriStateNode::AND_NODE;
    root.children.reserve(preds.size());
    for (size_t i = 0u; i < preds.size(); ++i) {
        root.children.push_back(BuildTriStateNode(*preds[i], slots, b2s, 0));
    }

    out.total_rgs = nrgs;
    out.total_rows = tz.total_rows();
    out.rg_states.assign(nrgs, TzdbRgTriState::PARTIAL);
    out.all_match_rgs.reserve(nrgs);
    out.partial_rgs.reserve(nrgs);

    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const uint32_t rc = tz.row_count(rg);
        if (rc == 0u) {
            out.rg_states[rg] = TzdbRgTriState::PRUNED;
            out.pruned_rgs += 1u;
            continue;
        }
        const TzdbRgTriState st = EvalTriStateNodeForRg(tz, root, rg);
        out.rg_states[rg] = st;
        if (st == TzdbRgTriState::PRUNED) {
            out.pruned_rgs += 1u;
        } else if (st == TzdbRgTriState::ALL_MATCH) {
            out.all_match_rgs.push_back(rg);
            out.all_match_rows += static_cast<uint64_t>(rc);
        } else {
            out.partial_rgs.push_back(rg);
            out.partial_rows += static_cast<uint64_t>(rc);
        }
    }
    out.classified = true;
    return true;
}

bool MakeTypedMinMaxValue(const LogicalType &ret_type, const LogicalType &in_type, bool is_unsigned,
                          int64_t sval, uint64_t uval, Value &out) {
    if (ret_type != in_type) return false;
    switch (ret_type.id()) {
    case LogicalTypeId::BOOLEAN:
        out = Value::BOOLEAN((is_unsigned ? uval : static_cast<uint64_t>(sval)) != 0ULL);
        return true;
    case LogicalTypeId::TINYINT: out = Value::TINYINT(static_cast<int8_t>(sval)); return true;
    case LogicalTypeId::SMALLINT: out = Value::SMALLINT(static_cast<int16_t>(sval)); return true;
    case LogicalTypeId::INTEGER: out = Value::INTEGER(static_cast<int32_t>(sval)); return true;
    case LogicalTypeId::BIGINT: out = Value::BIGINT(sval); return true;
    case LogicalTypeId::UTINYINT: out = Value::UTINYINT(static_cast<uint8_t>(uval)); return true;
    case LogicalTypeId::USMALLINT: out = Value::USMALLINT(static_cast<uint16_t>(uval)); return true;
    case LogicalTypeId::UINTEGER: out = Value::UINTEGER(static_cast<uint32_t>(uval)); return true;
    case LogicalTypeId::UBIGINT: out = Value::UBIGINT(uval); return true;
    case LogicalTypeId::DATE: out = Value::DATE(date_t(static_cast<int32_t>(sval))); return true;
    case LogicalTypeId::TIMESTAMP: out = Value::TIMESTAMP(timestamp_t(sval)); return true;
    case LogicalTypeId::TIMESTAMP_TZ: out = Value::TIMESTAMPTZ(timestamp_tz_t(sval)); return true;
    case LogicalTypeId::TIMESTAMP_SEC: out = Value::TIMESTAMPSEC(timestamp_sec_t(sval)); return true;
    case LogicalTypeId::TIMESTAMP_MS: out = Value::TIMESTAMPMS(timestamp_ms_t(sval)); return true;
    case LogicalTypeId::TIMESTAMP_NS: out = Value::TIMESTAMPNS(timestamp_ns_t(sval)); return true;
    case LogicalTypeId::TIME: out = Value::TIME(dtime_t(sval)); return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t w = DecimalType::GetWidth(ret_type);
        const uint8_t s = DecimalType::GetScale(ret_type);
        switch (ret_type.InternalType()) {
        case PhysicalType::INT16: out = Value::DECIMAL(static_cast<int16_t>(sval), w, s); return true;
        case PhysicalType::INT32: out = Value::DECIMAL(static_cast<int32_t>(sval), w, s); return true;
        case PhysicalType::INT64: out = Value::DECIMAL(sval, w, s); return true;
        default: return false;
        }
    }
    default:
        return false;
    }
}

inline void SetBitSpanHost(std::vector<uint64_t> &words, uint64_t lo, uint64_t len,
                           uint64_t table_rows) {
    if (len == 0ULL || lo >= table_rows) return;
    const uint64_t hi = std::min<uint64_t>(table_rows, lo + len);
    const uint64_t w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
    const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL);
    const uint32_t b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
    if (w_lo == w_hi) {
        const uint32_t width = b_hi - b_lo + 1u;
        words[static_cast<size_t>(w_lo)] |=
            (width >= 64u) ? ~0ULL : (((1ULL << width) - 1ULL) << b_lo);
        return;
    }
    words[static_cast<size_t>(w_lo)] |= (~0ULL) << b_lo;
    for (uint64_t w = w_lo + 1ULL; w < w_hi; ++w) words[static_cast<size_t>(w)] = ~0ULL;
    words[static_cast<size_t>(w_hi)] |=
        (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
}

} // namespace

bool ClassifyTzdbRgsTriStateExprs(const TzdbTableHandle &tz,
                                  const std::vector<TzdbGpuColSpec> &col_specs,
                                  const vector<ColumnBinding> &col_bindings,
                                  const vector<unique_ptr<Expression>> &preds,
                                  TzdbRgTriStateResult &out) {
    std::vector<TriStateColRef> slots(col_specs.size());
    for (size_t i = 0u; i < col_specs.size(); ++i) {
        if (col_specs[i].is_row_id || col_specs[i].cidx >= tz.num_cols()) {
            slots[i].cidx = std::numeric_limits<uint32_t>::max();
            continue;
        }
        slots[i].cidx = col_specs[i].cidx;
        slots[i].col_type = col_specs[i].logical_type;
        slots[i].ordered_int_like =
            (col_specs[i].logical_type == tz.duckdb_types()[col_specs[i].cidx]) &&
            IsTzdbOrderedIntLikeColType(col_specs[i].logical_type);
    }
    return ClassifyTriStateSlotsImpl(tz, slots, col_bindings, preds, out);
}

bool ClassifyTzdbRgsTriStateStoreExprs(const TzdbTableHandle &tz,
                                       const std::vector<StoreColSpec> &col_specs,
                                       const vector<ColumnBinding> &col_bindings,
                                       const vector<unique_ptr<Expression>> &preds,
                                       TzdbRgTriStateResult &out) {
    std::vector<TriStateColRef> slots(col_specs.size());
    for (size_t i = 0u; i < col_specs.size(); ++i) {
        if (col_specs[i].is_row_id || col_specs[i].cidx >= tz.num_cols()) {
            slots[i].cidx = std::numeric_limits<uint32_t>::max();
            continue;
        }
        slots[i].cidx = col_specs[i].cidx;
        slots[i].col_type = col_specs[i].logical_type;
        slots[i].ordered_int_like =
            (col_specs[i].logical_type == tz.duckdb_types()[col_specs[i].cidx]) &&
            IsTzdbOrderedIntLikeColType(col_specs[i].logical_type);
    }
    return ClassifyTriStateSlotsImpl(tz, slots, col_bindings, preds, out);
}

bool ClassifyTzdbRgsTriStatePreds(const TzdbTableHandle &tz,
                                  const std::vector<TzdbCpuPredItem> &preds,
                                  const std::vector<uint32_t> &pred_cids,
                                  TzdbRgTriStateResult &out) {
    out.Clear();
    const uint32_t nrgs = tz.rg_count();
    if (nrgs == 0u || preds.empty() || preds.size() != pred_cids.size()) return false;

    out.total_rgs = nrgs;
    out.total_rows = tz.total_rows();
    out.rg_states.assign(nrgs, TzdbRgTriState::PARTIAL);
    out.all_match_rgs.reserve(nrgs);
    out.partial_rgs.reserve(nrgs);

    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const uint32_t rc = tz.row_count(rg);
        if (rc == 0u) {
            out.rg_states[rg] = TzdbRgTriState::PRUNED;
            out.pruned_rgs += 1u;
            continue;
        }
        TzdbRgTriState rg_st = TzdbRgTriState::ALL_MATCH;
        for (size_t p = 0u; p < preds.size() && rg_st != TzdbRgTriState::PRUNED; ++p) {
            const uint32_t cidx = pred_cids[p];
            if (cidx >= tz.num_cols()) {
                rg_st = CombineAnd(rg_st, TzdbRgTriState::PARTIAL);
                continue;
            }
            bool all_null = false, no_null = false, hb = false;
            __int128 lo = 0, hi = 0;
            ReadRgColStatsI128(tz, cidx, rg, all_null, no_null, hb, lo, hi);
            const TzdbCpuPredItem &pr = preds[p];
            TzdbRgTriState pst = TzdbRgTriState::PARTIAL;
            if (pr.op == kLocalCpuPredIsNull) {
                pst = all_null ? TzdbRgTriState::ALL_MATCH
                               : (no_null ? TzdbRgTriState::PRUNED : TzdbRgTriState::PARTIAL);
            } else if (pr.op == kLocalCpuPredIsNotNull) {
                pst = no_null ? TzdbRgTriState::ALL_MATCH
                              : (all_null ? TzdbRgTriState::PRUNED : TzdbRgTriState::PARTIAL);
            } else if (pr.op == TENZZA_PRED_EQ || pr.op == TENZZA_PRED_NE ||
                       pr.op == TENZZA_PRED_LT || pr.op == TENZZA_PRED_LE ||
                       pr.op == TENZZA_PRED_GT || pr.op == TENZZA_PRED_GE) {
                ExpressionType et = ExpressionType::INVALID;
                if (pr.op == TENZZA_PRED_EQ) et = ExpressionType::COMPARE_EQUAL;
                else if (pr.op == TENZZA_PRED_NE) et = ExpressionType::COMPARE_NOTEQUAL;
                else if (pr.op == TENZZA_PRED_LT) et = ExpressionType::COMPARE_LESSTHAN;
                else if (pr.op == TENZZA_PRED_LE) et = ExpressionType::COMPARE_LESSTHANOREQUALTO;
                else if (pr.op == TENZZA_PRED_GT) et = ExpressionType::COMPARE_GREATERTHAN;
                else if (pr.op == TENZZA_PRED_GE) et = ExpressionType::COMPARE_GREATERTHANOREQUALTO;
                pst = EvalCmpBoundsTriState(et, all_null, no_null, hb, lo, hi,
                                            static_cast<__int128>(pr.vals[0]));
            } else if (pr.op == TENZZA_PRED_IN && pr.in_count > 0 && pr.in_count <= 8) {
                if (all_null) {
                    pst = TzdbRgTriState::PRUNED;
                } else if (hb) {
                    bool any_hit = false;
                    for (int32_t j = 0; j < pr.in_count; ++j) {
                        const __int128 v = static_cast<__int128>(pr.vals[j]);
                        if (v >= lo && v <= hi) { any_hit = true; break; }
                    }
                    if (!any_hit) pst = TzdbRgTriState::PRUNED;
                    else if (no_null && lo == hi) pst = TzdbRgTriState::ALL_MATCH;
                }
            }
            rg_st = CombineAnd(rg_st, pst);
        }
        out.rg_states[rg] = rg_st;
        if (rg_st == TzdbRgTriState::PRUNED) {
            out.pruned_rgs += 1u;
        } else if (rg_st == TzdbRgTriState::ALL_MATCH) {
            out.all_match_rgs.push_back(rg);
            out.all_match_rows += static_cast<uint64_t>(rc);
        } else {
            out.partial_rgs.push_back(rg);
            out.partial_rows += static_cast<uint64_t>(rc);
        }
    }
    out.classified = true;
    return true;
}

bool EvalTzdbMetadataAggsToValues(const TzdbTableHandle &tz,
                                  const std::vector<uint32_t> *all_match_rgs_or_null,
                                  const std::vector<TzdbMetaAggReq> &reqs,
                                  vector<Value> &out_values) {
    out_values.clear();
    if (reqs.empty()) return false;

    uint64_t total_star_rows = 0ULL;
    if (!all_match_rgs_or_null) {
        total_star_rows = tz.total_rows();
    } else {
        for (size_t i = 0u; i < all_match_rgs_or_null->size(); ++i) {
            const uint32_t rg = (*all_match_rgs_or_null)[i];
            if (rg >= tz.rg_count()) return false;
            total_star_rows += static_cast<uint64_t>(tz.row_count(rg));
        }
    }

    std::unordered_map<uint32_t, TableZoneMapSummary> zm_cache;
    std::unordered_map<uint32_t, RowGroupPruner::TableAggSummary> agg_cache;

    auto get_zm = [&](uint32_t cidx, const LogicalType &lt, const TableZoneMapSummary *&ptr) -> bool {
        auto it = zm_cache.find(cidx);
        if (it == zm_cache.end()) {
            TableZoneMapSummary s;
            if (!RowGroupPruner::ComputeTableZoneMapSummaryTzdb(tz, cidx, lt, s,
                                                                all_match_rgs_or_null) ||
                !s.valid) {
                return false;
            }
            it = zm_cache.insert(std::make_pair(cidx, s)).first;
        }
        ptr = &it->second;
        return true;
    };

    auto get_agg = [&](uint32_t cidx, const LogicalType &lt,
                       const RowGroupPruner::TableAggSummary *&ptr) -> bool {
        auto it = agg_cache.find(cidx);
        if (it == agg_cache.end()) {
            RowGroupPruner::TableAggSummary s;
            if (!RowGroupPruner::ComputeTableAggSummaryTzdb(tz, cidx, lt, s,
                                                            all_match_rgs_or_null) ||
                !s.valid) {
                return false;
            }
            it = agg_cache.insert(std::make_pair(cidx, s)).first;
        }
        ptr = &it->second;
        return true;
    };

    out_values.reserve(reqs.size());
    for (size_t i = 0u; i < reqs.size(); ++i) {
        const TzdbMetaAggReq &r = reqs[i];
        if (r.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            if (r.return_type.id() != LogicalTypeId::BIGINT) return false;
            out_values.push_back(Value::BIGINT(static_cast<int64_t>(total_star_rows)));
            continue;
        }
        if (r.cidx >= tz.num_cols()) return false;
        if (r.input_type != tz.duckdb_types()[r.cidx]) return false;

        if (r.agg_op == TENZZA_AGG_OP_COUNT) {
            if (r.return_type.id() != LogicalTypeId::BIGINT) return false;
            if (total_star_rows == 0ULL) {
                out_values.push_back(Value::BIGINT(0));
                continue;
            }
            const TableZoneMapSummary *zm = nullptr;
            if (!get_zm(r.cidx, r.input_type, zm) || !zm->has_valid_count) return false;
            out_values.push_back(Value::BIGINT(static_cast<int64_t>(zm->valid_count)));
            continue;
        }

        if (r.agg_op == TENZZA_AGG_OP_MIN || r.agg_op == TENZZA_AGG_OP_MAX) {
            if (total_star_rows == 0ULL) {
                out_values.push_back(Value(r.return_type));
                continue;
            }
            const TableZoneMapSummary *zm = nullptr;
            if (!get_zm(r.cidx, r.input_type, zm)) return false;
            if (zm->valid_count == 0ULL) {
                out_values.push_back(Value(r.return_type));
                continue;
            }
            if (!zm->has_minmax) return false;
            Value v;
            const bool is_min = (r.agg_op == TENZZA_AGG_OP_MIN);
            if (!MakeTypedMinMaxValue(r.return_type, r.input_type, zm->is_unsigned,
                                      is_min ? zm->min_val : zm->max_val,
                                      is_min ? zm->min_u64 : zm->max_u64, v)) {
                return false;
            }
            out_values.push_back(std::move(v));
            continue;
        }

        if (r.agg_op == TENZZA_AGG_OP_SUM_I128 || r.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
            r.agg_op == TENZZA_AGG_OP_AVG || r.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            if (!tz.has_agg_stats()) return false;
            if (total_star_rows == 0ULL) {
                out_values.push_back(Value(r.return_type));
                continue;
            }
            const RowGroupPruner::TableAggSummary *as = nullptr;
            if (!get_agg(r.cidx, r.input_type, as) || !as->has_sum) return false;
            if (as->valid_count == 0ULL) {
                out_values.push_back(Value(r.return_type));
                continue;
            }
            hugeint_t h;
            h.lower = as->sum_lo;
            h.upper = as->sum_hi;
            if (r.agg_op == TENZZA_AGG_OP_SUM_I128 || r.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128) {
                if (r.return_type.id() == LogicalTypeId::HUGEINT) {
                    out_values.push_back(Value::HUGEINT(h));
                } else if (r.return_type.id() == LogicalTypeId::BIGINT) {
                    int64_t s64 = 0LL;
                    if (!Hugeint::TryCast<int64_t>(h, s64)) return false;
                    out_values.push_back(Value::BIGINT(s64));
                } else if (r.return_type.id() == LogicalTypeId::DECIMAL &&
                           r.input_type.id() == LogicalTypeId::DECIMAL &&
                           DecimalType::GetScale(r.return_type) == DecimalType::GetScale(r.input_type) &&
                           DecimalType::GetWidth(r.return_type) == 38u) {
                    out_values.push_back(Value::DECIMAL(h, 38u, DecimalType::GetScale(r.return_type)));
                } else {
                    return false;
                }
            } else {
                if (r.return_type.id() != LogicalTypeId::DOUBLE) return false;
                double avg = Hugeint::Cast<double>(h) / static_cast<double>(as->valid_count);
                if (r.decimal_post_scale > 0u) {
                    if (r.decimal_post_scale > 38u) return false;
                    avg /= Hugeint::Cast<double>(Hugeint::POWERS_OF_TEN[r.decimal_post_scale]);
                }
                out_values.push_back(Value::DOUBLE(avg));
            }
            continue;
        }

        return false;
    }
    return true;
}

void BuildTzdbRgSpansFromIds(const TzdbTableHandle &tz, const std::vector<uint32_t> &rg_ids,
                             std::vector<std::pair<uint64_t, uint64_t>> &spans_out) {
    spans_out.clear();
    spans_out.reserve(rg_ids.size());
    for (size_t i = 0u; i < rg_ids.size(); ++i) {
        const uint32_t rg = rg_ids[i];
        if (rg >= tz.rg_count()) continue;
        const uint64_t rs = tz.row_start(rg);
        const uint64_t rc = static_cast<uint64_t>(tz.row_count(rg));
        if (rc == 0ULL) continue;
        if (!spans_out.empty() && spans_out.back().first + spans_out.back().second == rs) {
            spans_out.back().second += rc;
        } else {
            spans_out.push_back(std::make_pair(rs, rc));
        }
    }
}

bool BuildTzdbMergedTriStateBitmaskOnGpu(const TzdbTableHandle &tz, const TzdbRgTriStateResult &ts,
                                         const uint32_t *d_partial_surv_local_ids_or_null,
                                         uint64_t partial_surv_count, int32_t device_id,
                                         DeviceBuffer &merged_bits_out, uint64_t &total_surv_out) {
    merged_bits_out.Reset();
    total_surv_out = ts.all_match_rows + partial_surv_count;
    const uint64_t table_rows = tz.total_rows();
    if (table_rows == 0ULL) return true;
    const uint64_t words = BitmaskWordCount(table_rows);
    if (words == 0ULL) return true;
    if (partial_surv_count > 0ULL && !d_partial_surv_local_ids_or_null) return false;

    std::vector<std::pair<uint64_t, uint64_t>> all_spans;
    BuildTzdbRgSpansFromIds(tz, ts.all_match_rgs, all_spans);

    // Copy partial surviving local row IDs (usually only 1-2 boundary RGs) to host.
    std::vector<uint32_t> h_local;
    if (partial_surv_count > 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.HasDeviceMemoryApi()) return false;
        h_local.resize(static_cast<size_t>(partial_surv_count));
        if (papi.memcpy_d2h(&h_local[0], d_partial_surv_local_ids_or_null,
                            static_cast<size_t>(partial_surv_count) * sizeof(uint32_t),
                            device_id) != TENZZA_PRIM_OK) {
            return false;
        }
    }

    // Build prefix offsets for partial RGs so each local ID maps in O(1) amortized time.
    std::vector<uint64_t> part_local_ends;
    part_local_ends.reserve(ts.partial_rgs.size());
    uint64_t run_local = 0ULL;
    bool all_rgs_ge_64 = true;
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const uint32_t rc = tz.row_count(rg);
        if (rc > 0u && rc < 64u) all_rgs_ge_64 = false;
    }
    for (size_t i = 0u; i < ts.partial_rgs.size(); ++i) {
        run_local += static_cast<uint64_t>(tz.row_count(ts.partial_rgs[i]));
        part_local_ends.push_back(run_local);
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const bool use_gpu_sparse_patch =
        papi.HasDeviceMemoryApi() &&
        (partial_surv_count == 0ULL || (table_rows > 4194304ULL && all_rgs_ge_64));

    if (use_gpu_sparse_patch) {
        merged_bits_out.Allocate(words * sizeof(uint64_t), device_id);
        merged_bits_out.Memset(0, words * sizeof(uint64_t));
        uint64_t *d_words = merged_bits_out.As<uint64_t>();
        std::unordered_map<uint64_t, uint64_t> edge_words;

        for (size_t s = 0u; s < all_spans.size(); ++s) {
            const uint64_t lo = all_spans[s].first, len = all_spans[s].second;
            if (len == 0ULL || lo >= table_rows) continue;
            const uint64_t hi = std::min<uint64_t>(table_rows, lo + len);
            const uint64_t w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
            const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL);
            const uint32_t b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
            if (w_lo == w_hi) {
                const uint32_t w = b_hi - b_lo + 1u;
                edge_words[w_lo] |= (w >= 64u) ? ~0ULL : (((1ULL << w) - 1ULL) << b_lo);
            } else {
                edge_words[w_lo] |= (~0ULL) << b_lo;
                edge_words[w_hi] |= (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
                if (w_hi > w_lo + 1ULL) {
                    if (papi.device_memset(d_words + (w_lo + 1ULL), 0xFF,
                                           static_cast<size_t>(w_hi - w_lo - 1ULL) * sizeof(uint64_t),
                                           device_id) != TENZZA_PRIM_OK) {
                        merged_bits_out.Reset();
                        return false;
                    }
                }
            }
        }
        // Flush ALL_MATCH edge words first.
        for (auto it = edge_words.begin(); it != edge_words.end(); ++it) {
            if (papi.memcpy_h2d(d_words + it->first, &it->second, sizeof(uint64_t), device_id) !=
                TENZZA_PRIM_OK) {
                merged_bits_out.Reset();
                return false;
            }
        }
        // Patch ONLY the word ranges covered by each PARTIAL RG that has surviving rows.
        size_t pos = 0u;
        uint64_t prev_end = 0ULL;
        for (size_t pi = 0u; pi < ts.partial_rgs.size() && pos < h_local.size(); ++pi) {
            const uint64_t cur_end = part_local_ends[pi];
            if (static_cast<uint64_t>(h_local[pos]) >= cur_end) {
                prev_end = cur_end;
                continue;
            }
            const uint32_t rg = ts.partial_rgs[pi];
            const uint64_t rs = tz.row_start(rg);
            const uint64_t rc = static_cast<uint64_t>(tz.row_count(rg));
            if (rc == 0ULL) {
                prev_end = cur_end;
                continue;
            }
            const uint64_t w_lo = rs >> 6u;
            const uint64_t w_hi = (rs + rc - 1ULL) >> 6u;
            std::vector<uint64_t> slice_words(static_cast<size_t>(w_hi - w_lo + 1ULL), 0ULL);
            auto it_lo = edge_words.find(w_lo);
            if (it_lo != edge_words.end()) slice_words[0] |= it_lo->second;
            auto it_hi = edge_words.find(w_hi);
            if (it_hi != edge_words.end()) slice_words.back() |= it_hi->second;
            while (pos < h_local.size() && static_cast<uint64_t>(h_local[pos]) < cur_end) {
                const uint64_t gr = rs + (static_cast<uint64_t>(h_local[pos]) - prev_end);
                const uint64_t gw = gr >> 6u;
                slice_words[static_cast<size_t>(gw - w_lo)] |= (1ULL << (gr & 63ULL));
                ++pos;
            }
            edge_words[w_lo] = slice_words[0];
            edge_words[w_hi] = slice_words.back();
            if (papi.memcpy_h2d(d_words + w_lo, &slice_words[0],
                                slice_words.size() * sizeof(uint64_t), device_id) !=
                TENZZA_PRIM_OK) {
                merged_bits_out.Reset();
                return false;
            }
            prev_end = cur_end;
        }
        return true;
    }

    // Compact host bitmask path (single H2D) for tables <= 4M rows or tiny RGs (< 64 rows).
    std::vector<uint64_t> h_words(static_cast<size_t>(words), 0ULL);
    for (size_t s = 0u; s < all_spans.size(); ++s) {
        SetBitSpanHost(h_words, all_spans[s].first, all_spans[s].second, table_rows);
    }
    size_t pi = 0u;
    uint64_t prev_end = 0ULL;
    for (size_t i = 0u; i < h_local.size(); ++i) {
        const uint64_t lid = static_cast<uint64_t>(h_local[i]);
        while (pi < part_local_ends.size() && lid >= part_local_ends[pi]) {
            prev_end = part_local_ends[pi];
            ++pi;
        }
        if (pi >= ts.partial_rgs.size()) {
            return false;
        }
        const uint64_t gr = tz.row_start(ts.partial_rgs[pi]) + (lid - prev_end);
        if (gr < table_rows) {
            h_words[static_cast<size_t>(gr >> 6u)] |= (1ULL << (gr & 63ULL));
        }
    }
    merged_bits_out.Allocate(words * sizeof(uint64_t), device_id);
    merged_bits_out.CopyFromHost(&h_words[0], words * sizeof(uint64_t));
    return true;
}

bool LoadTzdbPartialFilterRgsStorage(const TzdbTableHandle &tz, const TenzzaColumnStoreAPI *store,
                                     uint64_t table_hash, uint64_t table_rows,
                                     const std::vector<StoreColSpec> &filter_specs,
                                     const std::vector<uint8_t> &filter_used,
                                     const std::vector<uint32_t> &partial_rgs,
                                     uint64_t partial_rows, int32_t device_id,
                                     std::vector<DeviceColumn> &cols_out) {
    cols_out.clear();
    cols_out.resize(filter_specs.size());
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        cols_out[i].logical_type = filter_specs[i].logical_type;
        cols_out[i].dtype = filter_specs[i].dtype;
        cols_out[i].row_count = partial_rows;
        cols_out[i].device_id = device_id;
    }
    if (partial_rgs.empty() || partial_rows == 0ULL) return true;
    std::unordered_map<uint32_t, DeviceColumn> loaded;
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        if (i < filter_used.size() && filter_used[i] == 0u) continue;
        const StoreColSpec &sp = filter_specs[i];
        if (sp.is_row_id || sp.cidx >= tz.num_cols() ||
            sp.logical_type != tz.duckdb_types()[sp.cidx]) {
            return false;
        }
        auto it = loaded.find(sp.cidx);
        if (it != loaded.end()) {
            cols_out[i] = ShareColumn(it->second);
            continue;
        }
        TzdbGpuColSpec gspec(sp.storage_idx, sp.cidx, sp.logical_type, sp.dtype, sp.is_varchar,
                             false);
        std::vector<TzdbGpuColSpec> one(1u, gspec);
        std::vector<TenzzaColumnStorageKind> kinds;
        DeviceColumn col;
        if (store &&
            CheckTzdbColsResidentStorage(store, table_hash, table_rows, one, kinds)) {
            std::vector<DeviceColumn> sliced;
            bool used_lazy = false;
            DeviceBuffer dummy_bm;
            if (!SliceResidentTzdbRgsToDeviceCols(tz, store, table_hash, table_rows, one,
                                                  partial_rgs, partial_rows, device_id, false, 0ULL,
                                                  sliced, used_lazy, dummy_bm) ||
                sliced.empty()) {
                return false;
            }
            col = std::move(sliced[0]);
        } else if (!LoadTzdbColumnRgsToGpu(tz, gspec, partial_rgs, partial_rows, device_id, col)) {
            return false;
        }
        loaded[sp.cidx] = ShareColumn(col);
        cols_out[i] = std::move(col);
    }
    return true;
}

bool BuildTzdbVerifiedBitmaskDistinctHints(ClientContext &client, const ExecNode &agg_node,
                                           std::vector<TenzzaBitmaskDistinctHint> &hints_out) {
    hints_out.clear();
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            continue;
        }
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (!ba.IsDistinct()) continue;
        const std::string cname = CanonicalFuncName(ba);
        if (cname != "count" || ba.children.size() != 1u || !ba.children[0]) return false;
        TenzzaDType vdt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(ba.children[0]->return_type, vdt)) return false;
        int64_t vmin = 0LL, vmax = 0LL;
        bool vsgn = true;
        if (!TryExtractVerifiedColMinMaxMetadata(client, agg_node, *ba.children[0], vdt,
                                                 ba.children[0]->return_type, vmin, vmax, vsgn)) {
            return false;
        }
        uint64_t span = 0ULL;
        if (vsgn) {
            if (vmax < vmin) return false;
            span = static_cast<uint64_t>(vmax) - static_cast<uint64_t>(vmin);
        } else {
            const uint64_t umin = static_cast<uint64_t>(vmin);
            const uint64_t umax = static_cast<uint64_t>(vmax);
            if (umax < umin) return false;
            span = umax - umin;
        }
        uint16_t mspan = 0u;
        if (span < 64ULL) mspan = 64u;
        else if (span < 256ULL) mspan = 256u;
        else return false;
        TenzzaBitmaskDistinctHint h;
        std::memset(&h, 0, sizeof(h));
        h.agg_index = static_cast<uint32_t>(a);
        h.max_span = mspan;
        h.is_signed = vsgn ? 1u : 0u;
        h.stats_verified = 1u;
        h.min_val = vmin;
        h.max_val = vmax;
        hints_out.push_back(h);
    }
    return !hints_out.empty();
}

bool BuildTzdbMetadataOneRowCollection(ClientContext &client, const TzdbTableHandle &tz,
                                       const std::vector<uint32_t> *all_match_rgs_or_null,
                                       const std::vector<TzdbMetaAggReq> &reqs,
                                       const vector<LogicalType> &out_types,
                                       shared_ptr<ColumnDataCollection> &coll_out) {
    vector<Value> mvals;
    if (!EvalTzdbMetadataAggsToValues(tz, all_match_rgs_or_null, reqs, mvals) ||
        mvals.size() != out_types.size()) {
        return false;
    }
    auto one_row = make_shared_ptr<ColumnDataCollection>(client, out_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(client), out_types);
    ch.SetCardinality(1u);
    for (size_t a = 0u; a < mvals.size(); ++a) {
        ch.SetValue(a, 0u, mvals[a]);
    }
    one_row->Append(ch);
    coll_out = std::move(one_row);
    return true;
}

bool DispatchBitmaskDistinctAbi(const std::vector<TenzzaColumnView> &wv, uint64_t row_count,
                                const uint64_t *d_filter_bm_or_null,
                                const std::vector<TenzzaAggKeySpec> &ks,
                                const std::vector<TenzzaAggSpec> &as,
                                const std::vector<LogicalType> &okt,
                                const std::vector<LogicalType> &oat,
                                const std::vector<TenzzaDType> &oad,
                                const std::vector<TenzzaBitmaskDistinctHint> &hints,
                                uint64_t est_ndv, int32_t device_id,
                                std::vector<DeviceColumn> &okc, std::vector<DeviceColumn> &oac,
                                TenzzaAggResultDesc &res) {
    if (hints.empty() || !GetNativeAnalyticalApi().HasAggL2RadixBitmask() ||
        ks.size() != okt.size() || as.size() != oat.size() || as.size() != oad.size()) {
        return false;
    }
    TenzzaTableDesc wd;
    std::memset(&wd, 0, sizeof(wd));
    wd.num_cols = static_cast<uint32_t>(wv.size());
    wd.row_count = row_count;
    wd.cols = wv.empty() ? nullptr : &wv[0];

    TenzzaAggPlanDesc pl;
    std::memset(&pl, 0, sizeof(pl));
    pl.variant_hint = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
    pl.num_keys = static_cast<uint32_t>(ks.size());
    pl.num_aggs = static_cast<uint32_t>(as.size());
    pl.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    pl.d_global_filter_bitmask_or_null = d_filter_bm_or_null;
    pl.keys = ks.empty() ? nullptr : &ks[0];
    pl.aggs = as.empty() ? nullptr : &as[0];

    const uint64_t max_g = ks.empty() ? 1ULL : std::max<uint64_t>(1ULL, row_count);
    uint64_t cap = ks.empty()
                       ? 1ULL
                       : std::min<uint64_t>(
                             max_g,
                             std::max<uint64_t>(64ULL, est_ndv > 0ULL ? (est_ndv * 2ULL) : 4096ULL));
    uint64_t vbytes_per_grp = 64ULL;
    for (int att = 0; att < 12; ++att) {
        pl.ndv_hint = (att > 0) ? cap : (est_ndv ? std::min<uint64_t>(max_g, est_ndv) : 0ULL);
        okc.clear();
        oac.clear();
        std::vector<TenzzaColumnView> okv, oav;
        okc.reserve(ks.size());
        okv.reserve(ks.size());
        bool any_vk = false;
        for (size_t k = 0u; k < ks.size(); ++k) {
            if (ks[k].col_idx >= wv.size()) return false;
            const TenzzaDType kdt = static_cast<TenzzaDType>(wv[ks[k].col_idx].dtype);
            const uint64_t vb =
                (kdt == TENZZA_DTYPE_VARCHAR) ? std::max<uint64_t>(256ULL, cap * vbytes_per_grp) : 0ULL;
            if (kdt == TENZZA_DTYPE_VARCHAR) any_vk = true;
            okc.push_back(AllocateDeviceColumn(okt[k], kdt, cap, vb, true, device_id));
            okv.push_back(okc.back().MakeMutableView());
        }
        oac.reserve(as.size());
        oav.reserve(as.size());
        for (size_t a = 0u; a < as.size(); ++a) {
            if (oad[a] == TENZZA_DTYPE_VARCHAR) return false;
            oac.push_back(AllocateDeviceColumn(oat[a], oad[a], cap, 0ULL, true, device_id));
            oav.push_back(oac.back().MakeMutableView());
        }
        std::memset(&res, 0, sizeof(res));
        res.capacity_groups = cap;
        res.out_key_cols = okv.empty() ? nullptr : &okv[0];
        res.out_agg_cols = oav.empty() ? nullptr : &oav[0];
        const int32_t rc = TryDispatchAggL2RadixBitmask(
            wd, pl, &hints[0], static_cast<uint32_t>(hints.size()), res, device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            const uint64_t next_cap =
                std::min<uint64_t>(max_g, std::max<uint64_t>(res.out_num_groups, cap * 2ULL));
            if (any_vk && next_cap == cap) {
                vbytes_per_grp = std::min<uint64_t>(65536ULL, vbytes_per_grp * 4ULL);
            } else {
                cap = next_cap;
            }
            okc.clear();
            oac.clear();
            continue;
        }
        if (rc != TENZZA_AGG_OK) {
            okc.clear();
            oac.clear();
            return false;
        }
        for (size_t k = 0u; k < okc.size(); ++k) {
            okc[k].row_count = res.out_num_groups;
            okc[k].byte_count = okv[k].byte_count;
            okc[k].has_nulls = (okv[k].has_nulls != 0u);
            if (okc[k].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(okc[k], device_id);
        }
        for (size_t a = 0u; a < oac.size(); ++a) {
            oac[a].row_count = res.out_num_groups;
            oac[a].byte_count = oav[a].byte_count;
            oac[a].has_nulls = (oav[a].has_nulls != 0u);
        }
        return true;
    }
    return false;
}

} // namespace tenzza
} // namespace duckdb
