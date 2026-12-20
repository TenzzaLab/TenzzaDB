// SPDX-License-Identifier: Apache-2.0
// Universal GROUP BY constant-string CASE enum-key rewriting:
//   Rewrites binary-collated VARCHAR BoundCaseExpressions whose THEN/ELSE outputs
//   are VARCHAR/NULL constants (<= 63 branches) into canonical INT32 IDs (0..K-1,
//   duplicate literals merged, NULL -> SQL NULL), then remaps the G-row output key.
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

struct CaseEnumKeyDict {
    bool active;
    std::vector<std::string> dict_vals;
    LogicalType orig_type;
    CaseEnumKeyDict() : active(false), orig_type(LogicalType::VARCHAR) {}
};

namespace case_enum_detail {

inline uint64_t PackBinding(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(b.column_index);
}

inline bool CollectSlotRefs(const Expression &expr, std::unordered_set<uint64_t> &binds,
                            std::unordered_set<idx_t> &refs) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        binds.insert(PackBinding(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) { refs.insert(expr.Cast<BoundReferenceExpression>().index); return true; }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) return false;
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectSlotRefs(child, binds, refs)) ok = false;
    });
    return ok;
}

inline TcrDeviceColumn UploadHostFlatVarchar(const LogicalType &target_type, uint64_t rows,
                                             const std::vector<uint32_t> &offs,
                                             const std::vector<uint32_t> &lens,
                                             const std::vector<uint8_t> &chars,
                                             const std::vector<uint64_t> *valid_or_null,
                                             bool any_null, int32_t device_id) {
    const uint64_t bytes = static_cast<uint64_t>(chars.size());
    TcrDeviceColumn vcol = AllocateDeviceColumn(target_type, TQEX_TCR_VARCHAR, rows, bytes, any_null, device_id);
    if (bytes > 0ULL) vcol.data.CopyFromHost(chars.data(), bytes);
    vcol.offsets.CopyFromHost(offs.data(), (rows + 1ULL) * sizeof(uint32_t));
    vcol.lengths.CopyFromHost(lens.data(), rows * sizeof(uint32_t));
    if (any_null && valid_or_null != nullptr) {
        vcol.valid_bits.CopyFromHost(valid_or_null->data(), BitmaskWordCount(rows) * sizeof(uint64_t));
    }
    vcol.row_count = rows; vcol.byte_count = bytes; vcol.has_nulls = any_null;
    return vcol;
}

inline TcrDeviceColumn PackIndexedStringsToGpu(const LogicalType &target_type,
                                               const std::vector<std::string> &dict_vals,
                                               const int32_t *ids_or_null,
                                               const uint64_t *in_valid_or_null,
                                               size_t nrows, int32_t device_id) {
    const uint64_t u32_max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const uint64_t nwords = BitmaskWordCount(static_cast<uint64_t>(nrows));
    std::vector<uint32_t> offs(nrows + 1u, 0u), lens(nrows, 0u);
    std::vector<uint64_t> out_valid(static_cast<size_t>(nwords), 0ULL);
    uint64_t total_bytes = 0ULL;
    bool any_null = false;
    for (size_t r = 0u; r < nrows; ++r) {
        const bool valid = !in_valid_or_null || (((in_valid_or_null[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
        if (!valid) { any_null = true; offs[r] = static_cast<uint32_t>(total_bytes); continue; }
        const int32_t id = ids_or_null ? ids_or_null[r] : static_cast<int32_t>(r);
        if (id < 0 || static_cast<size_t>(id) >= dict_vals.size()) {
            throw InternalException("CaseEnumKey remap: enum ID out of bounds");
        }
        const uint64_t slen = static_cast<uint64_t>(dict_vals[static_cast<size_t>(id)].size());
        if (slen > u32_max - total_bytes) {
            throw TcrFlatVarcharOverflowException("CaseEnumKey remap exceeded 32-bit capacity");
        }
        offs[r] = static_cast<uint32_t>(total_bytes);
        lens[r] = static_cast<uint32_t>(slen);
        total_bytes += slen;
        out_valid[r >> 6u] |= (1ULL << (r & 63u));
    }
    offs[nrows] = static_cast<uint32_t>(total_bytes);
    std::vector<uint8_t> chars(static_cast<size_t>(total_bytes), 0u);
    for (size_t r = 0u; r < nrows; ++r) {
        if (lens[r] > 0u) {
            const size_t id = ids_or_null ? static_cast<size_t>(ids_or_null[r]) : r;
            std::memcpy(chars.data() + offs[r], dict_vals[id].data(), lens[r]);
        }
    }
    return UploadHostFlatVarchar(target_type, static_cast<uint64_t>(nrows), offs, lens, chars,
                                 any_null ? &out_valid : nullptr, any_null, device_id);
}

} // namespace case_enum_detail

inline bool TryRewriteVarcharCaseToInt32Enum(const Expression &expr,
                                             unique_ptr<Expression> &rewritten_out,
                                             std::vector<std::string> &dict_vals_out) {
    rewritten_out.reset();
    dict_vals_out.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        expr.return_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationOrThrow(expr);
    if (expr.IsVolatile() || expr.HasSubquery()) return false;
    const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
    if (ce.case_checks.empty() || ce.case_checks.size() > 63u) return false;

    std::unordered_map<std::string, int32_t> str_to_id;
    std::vector<std::string> dict;
    dict.reserve(ce.case_checks.size() + 1u);

    auto map_branch = [&](const Expression *branch, bool &ok) -> unique_ptr<Expression> {
        ok = false;
        if (branch == nullptr) { ok = true; return make_uniq<BoundConstantExpression>(Value(LogicalType::INTEGER)); }
        CheckNonBinaryCollationOrThrow(*branch);
        if (branch->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return nullptr;
        const Value &v = branch->Cast<BoundConstantExpression>().value;
        if (v.IsNull()) { ok = true; return make_uniq<BoundConstantExpression>(Value(LogicalType::INTEGER)); }
        if (v.type().id() != LogicalTypeId::VARCHAR) return nullptr;
        const std::string s = StringValue::Get(v);
        std::unordered_map<std::string, int32_t>::const_iterator it = str_to_id.find(s);
        const int32_t id = (it != str_to_id.end()) ? it->second : static_cast<int32_t>(dict.size());
        if (it == str_to_id.end()) { dict.push_back(s); str_to_id[s] = id; }
        ok = true;
        return make_uniq<BoundConstantExpression>(Value::INTEGER(id));
    };

    unique_ptr<BoundCaseExpression> out_ce = make_uniq<BoundCaseExpression>(LogicalType::INTEGER);
    out_ce->case_checks.reserve(ce.case_checks.size());
    for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
        const BoundCaseCheck &src_chk = ce.case_checks[i];
        if (!src_chk.when_expr || !src_chk.then_expr) return false;
        bool ok = false;
        unique_ptr<Expression> mapped_then = map_branch(src_chk.then_expr.get(), ok);
        if (!ok) return false;
        BoundCaseCheck dst_chk;
        dst_chk.when_expr = src_chk.when_expr->Copy();
        dst_chk.then_expr = std::move(mapped_then);
        out_ce->case_checks.push_back(std::move(dst_chk));
    }
    bool else_ok = false;
    unique_ptr<Expression> mapped_else = map_branch(ce.else_expr.get(), else_ok);
    if (!else_ok) return false;
    out_ce->else_expr = std::move(mapped_else);
    rewritten_out = std::move(out_ce);
    dict_vals_out = std::move(dict);
    return true;
}

inline TcrDeviceColumn RemapCaseEnumKeyColumnToVarchar(TcrExecRuntimeState &state,
                                                       const TcrDeviceColumn &enum_col,
                                                       const std::vector<std::string> &dict_vals,
                                                       const LogicalType &target_type) {
    const uint64_t g_rows = enum_col.row_count;
    if (g_rows == 0ULL) return AllocateDeviceColumn(target_type, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true, state.device_id);
    if (dict_vals.empty()) return MakeAllNullColumnOnGpu(target_type, g_rows, state.device_id);

    TcrDeviceColumn flat_holder;
    const TcrDeviceColumn *src = &enum_col;
    if (src->IsStoreRef()) { flat_holder = MaterializeStoreRefToFlatOnGpu(*src, state.device_id); src = &flat_holder; }
    if (src->dtype != TQEX_TCR_I32) { flat_holder = CastColumnOnGpu(state, *src, LogicalType::INTEGER); src = &flat_holder; }
    const bool check_valid = src->has_nulls && !src->valid_bits.Empty();

    if (g_rows <= 65536ULL) {
        const size_t gn = static_cast<size_t>(g_rows);
        std::vector<int32_t> h_ids(gn, 0);
        src->data.CopyToHost(h_ids.data(), g_rows * sizeof(int32_t));
        std::vector<uint64_t> h_in_valid;
        if (check_valid) {
            const uint64_t nw = BitmaskWordCount(g_rows);
            h_in_valid.assign(static_cast<size_t>(nw), 0ULL);
            src->valid_bits.CopyToHost(h_in_valid.data(), nw * sizeof(uint64_t));
        }
        return case_enum_detail::PackIndexedStringsToGpu(
            target_type, dict_vals, h_ids.data(), check_valid ? h_in_valid.data() : nullptr, gn,
            state.device_id);
    }

    TcrDeviceColumn dict_col = case_enum_detail::PackIndexedStringsToGpu(
        target_type, dict_vals, nullptr, nullptr, dict_vals.size(), state.device_id);
    if (!check_valid) {
        TcrDeviceColumn out = GatherTcrColumn(dict_col, src->data.As<int32_t>(), g_rows, false, state.device_id);
        out.logical_type = target_type;
        return out;
    }
    TqexExprProgramDesc cp;
    std::memset(&cp, 0, sizeof(cp));
    cp.num_instructions = 3u; cp.output_reg = 2u; cp.output_dtype = TQEX_TCR_I32;
    cp.num_inputs = 1u; cp.max_live_regs = 3u;
    cp.instructions[0].opcode = TQEX_EOP_COLUMN;   cp.instructions[0].dst_reg = 0u; cp.instructions[0].src0_reg = 0u; cp.instructions[0].result_type = TQEX_TCR_I32;
    cp.instructions[1].opcode = TQEX_EOP_CONSTANT; cp.instructions[1].dst_reg = 1u; cp.instructions[1].result_type = TQEX_TCR_I32; cp.instructions[1].imm_i64 = -1LL;
    cp.instructions[2].opcode = TQEX_EOP_COALESCE; cp.instructions[2].dst_reg = 2u; cp.instructions[2].src0_reg = 0u; cp.instructions[2].src1_reg = 1u; cp.instructions[2].result_type = TQEX_TCR_I32;
    std::vector<const TcrDeviceColumn *> cin(1u, src);
    TcrDeviceColumn coal_ids = RunCompiledProgramOnGpu(state, cp, cin, LogicalType::INTEGER);
    TcrDeviceColumn out = GatherTcrColumn(dict_col, coal_ids.data.As<int32_t>(), g_rows, true, state.device_id);
    out.logical_type = target_type;
    return out;
}

inline bool IsCompressStringUIntType(const LogicalType &t, size_t &max_len_out) {
    switch (t.id()) {
    case LogicalTypeId::UTINYINT:  max_len_out = 1u; return true;
    case LogicalTypeId::USMALLINT: max_len_out = 1u; return true;
    case LogicalTypeId::UINTEGER:  max_len_out = 3u; return true;
    case LogicalTypeId::UBIGINT:   max_len_out = 7u; return true;
    default: return false;
    }
}

// Plan-time constant folding for DuckDB Compressed Materialization wrappers:
//   __internal_compress_string_u*(CASE WHEN cond THEN 'lit' ... ELSE 'lit' END)
// -> CASE WHEN cond THEN <bit-exact compressed uint const> ... END
// Eliminates per-row VARCHAR CASE materialization and GPU string compression.
inline bool TryFoldCompressedStringCase(ClientContext &context, const Expression &expr,
                                        unique_ptr<Expression> &rewritten_out) {
    rewritten_out.reset();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (fn.children.size() != 1u || !fn.children[0]) return false;
    size_t max_len = 0u;
    if (!IsCompressStringUIntType(fn.return_type, max_len)) return false;
    const std::string lname = StringUtil::Lower(fn.function.name);
    if (!StringUtil::StartsWith(lname, "__internal_compress_string_")) return false;
    if (!fn.PropagatesNullValues() || fn.IsVolatile() || fn.HasSubquery() || fn.HasParameter()) {
        return false;
    }

    const Expression &inner = *fn.children[0];
    if (inner.GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        inner.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationOrThrow(inner);
    if (inner.IsVolatile() || inner.HasSubquery() || inner.HasParameter()) return false;

    const BoundCaseExpression &ce = inner.Cast<BoundCaseExpression>();
    if (ce.case_checks.empty() || ce.case_checks.size() > 63u) return false;

    std::unordered_map<std::string, Value> folded_cache;
    auto fold_branch = [&](const Expression *branch, bool &ok) -> unique_ptr<Expression> {
        ok = false;
        if (branch == nullptr) {
            ok = true;
            return make_uniq<BoundConstantExpression>(Value(fn.return_type));
        }
        CheckNonBinaryCollationOrThrow(*branch);
        if (branch->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return nullptr;
        const Value &v = branch->Cast<BoundConstantExpression>().value;
        if (v.IsNull()) {
            ok = true;
            return make_uniq<BoundConstantExpression>(Value(fn.return_type));
        }
        if (v.type().id() != LogicalTypeId::VARCHAR) return nullptr;
        const std::string s = StringValue::Get(v);
        if (s.size() > max_len) return nullptr;
        if (fn.return_type.id() == LogicalTypeId::UTINYINT && s.size() == 1u &&
            static_cast<uint8_t>(s[0]) == 255u) {
            return nullptr;
        }
        std::unordered_map<std::string, Value>::const_iterator it = folded_cache.find(s);
        if (it != folded_cache.end()) {
            ok = true;
            return make_uniq<BoundConstantExpression>(it->second);
        }
        vector<unique_ptr<Expression> > args;
        args.push_back(branch->Copy());
        unique_ptr<BoundFunctionExpression> folded_fn = make_uniq<BoundFunctionExpression>(
            fn.return_type, fn.function, std::move(args),
            fn.bind_info ? fn.bind_info->Copy() : nullptr, fn.is_operator);
        Value folded_val;
        if (!ExpressionExecutor::TryEvaluateScalar(context, *folded_fn, folded_val) ||
            folded_val.IsNull() || folded_val.type() != fn.return_type) {
            return nullptr;
        }
        folded_cache[s] = folded_val;
        ok = true;
        return make_uniq<BoundConstantExpression>(std::move(folded_val));
    };

    unique_ptr<BoundCaseExpression> out_ce = make_uniq<BoundCaseExpression>(fn.return_type);
    out_ce->case_checks.reserve(ce.case_checks.size());
    for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
        const BoundCaseCheck &src_chk = ce.case_checks[i];
        if (!src_chk.when_expr || !src_chk.then_expr) return false;
        bool ok = false;
        unique_ptr<Expression> folded_then = fold_branch(src_chk.then_expr.get(), ok);
        if (!ok) return false;
        BoundCaseCheck dst_chk;
        dst_chk.when_expr = src_chk.when_expr->Copy();
        dst_chk.then_expr = std::move(folded_then);
        out_ce->case_checks.push_back(std::move(dst_chk));
    }
    bool else_ok = false;
    unique_ptr<Expression> folded_else = fold_branch(ce.else_expr.get(), else_ok);
    if (!else_ok) return false;
    out_ce->else_expr = std::move(folded_else);
    rewritten_out = std::move(out_ce);
    return true;
}

inline bool TryBuildCaseEnumRewrittenAggNode(const TcrExecNode &node, bool has_precomputed_input,
                                             TcrExecNode &rewritten_agg_out,
                                             std::vector<CaseEnumKeyDict> &key_dicts_out,
                                             ClientContext *context_or_null = nullptr) {
    key_dicts_out.clear();
    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    if (node.kind != TcrExecNodeKind::AGGREGATE || num_keys == 0u ||
        node.is_two_stage_gpu_agg ||
        node.output_bindings.size() < num_keys + num_aggs ||
        node.output_types.size() < num_keys + num_aggs ||
        (!has_precomputed_input && (node.children.size() != 1u || !node.children[0]))) {
        return false;
    }

    const TcrExecNode *child_proj = nullptr;
    if (!has_precomputed_input && node.children[0]->kind == TcrExecNodeKind::PROJECTION &&
        !node.children[0]->is_scalar_subquery_error_guard &&
        node.children[0]->projection_map.empty() &&
        node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
        !node.children[0]->expressions.empty() &&
        node.children[0]->expressions.size() == node.children[0]->output_bindings.size() &&
        node.children[0]->output_types.size() == node.children[0]->expressions.size()) {
        child_proj = node.children[0].get();
    }

    const size_t nslots = child_proj ? child_proj->expressions.size() : 0u;
    std::unordered_map<uint64_t, size_t> proj_bmap;
    std::vector<uint8_t> blocked_slot(nslots, 0u);
    std::vector<uint8_t> proj_cand_kind(nslots, 0u); // 1 = VARCHAR->INT32 enum, 2 = compressed-str fold
    std::vector<unique_ptr<Expression> > proj_rewritten(nslots);
    std::vector<std::vector<std::string> > proj_dicts(nslots);
    bool any_proj_cand = false;
    if (child_proj != nullptr) {
        proj_bmap.reserve(nslots);
        for (size_t s = 0u; s < nslots; ++s) {
            const uint64_t bk = case_enum_detail::PackBinding(child_proj->output_bindings[s]);
            std::unordered_map<uint64_t, size_t>::iterator it = proj_bmap.find(bk);
            if (it != proj_bmap.end()) { blocked_slot[it->second] = 1u; blocked_slot[s] = 1u; }
            else { proj_bmap[bk] = s; }
            if (child_proj->expressions[s]) {
                if (TryRewriteVarcharCaseToInt32Enum(*child_proj->expressions[s], proj_rewritten[s],
                                                     proj_dicts[s])) {
                    proj_cand_kind[s] = 1u;
                    any_proj_cand = true;
                } else if (context_or_null != nullptr &&
                           TryFoldCompressedStringCase(*context_or_null, *child_proj->expressions[s],
                                                       proj_rewritten[s])) {
                    proj_cand_kind[s] = 2u;
                    any_proj_cand = true;
                }
            }
        }
    }

    auto mark_blocked = [&](const Expression &e) -> bool {
        if (!child_proj) return true;
        std::unordered_set<uint64_t> binds; std::unordered_set<idx_t> refs;
        if (!case_enum_detail::CollectSlotRefs(e, binds, refs)) return false;
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end(); ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = proj_bmap.find(*it);
            if (sit != proj_bmap.end() && sit->second < blocked_slot.size()) blocked_slot[sit->second] = 1u;
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it < blocked_slot.size()) blocked_slot[*it] = 1u;
        }
        return true;
    };
    if (any_proj_cand) {
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!node.expressions[a] || !mark_blocked(*node.expressions[a])) { blocked_slot.assign(nslots, 1u); break; }
        }
    }

    std::vector<unique_ptr<Expression> > direct_rewritten(num_keys);
    std::vector<int32_t> key_proj_slot(num_keys, -1);
    key_dicts_out.resize(num_keys);
    bool any_direct = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) return false;
        const Expression &ke = *node.groups[k];
        if (node.output_types[k].id() == LogicalTypeId::VARCHAR) {
            std::vector<std::string> dvals;
            if (TryRewriteVarcharCaseToInt32Enum(ke, direct_rewritten[k], dvals)) {
                key_dicts_out[k].active = true; key_dicts_out[k].orig_type = node.output_types[k];
                key_dicts_out[k].dict_vals = std::move(dvals); any_direct = true;
                if (any_proj_cand && !mark_blocked(ke)) blocked_slot.assign(nslots, 1u);
                continue;
            }
        }
        if (context_or_null != nullptr && node.output_types[k] == ke.return_type &&
            TryFoldCompressedStringCase(*context_or_null, ke, direct_rewritten[k])) {
            any_direct = true;
            if (any_proj_cand && !mark_blocked(ke)) blocked_slot.assign(nslots, 1u);
            continue;
        }
        if (any_proj_cand) {
            size_t ps = 0u; bool is_bare = false;
            if (ke.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
                if (cr.depth == 0) {
                    std::unordered_map<uint64_t, size_t>::const_iterator it =
                        proj_bmap.find(case_enum_detail::PackBinding(cr.binding));
                    if (it != proj_bmap.end() && it->second < nslots) { ps = it->second; is_bare = true; }
                }
            } else if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = ke.Cast<BoundReferenceExpression>();
                if (br.index < nslots) { ps = static_cast<size_t>(br.index); is_bare = true; }
            }
            if (is_bare && proj_rewritten[ps] &&
                child_proj->expressions[ps]->return_type == ke.return_type &&
                ((proj_cand_kind[ps] == 1u && node.output_types[k].id() == LogicalTypeId::VARCHAR) ||
                 (proj_cand_kind[ps] == 2u && node.output_types[k] == ke.return_type))) {
                key_proj_slot[k] = static_cast<int32_t>(ps); continue;
            }
            if (!mark_blocked(ke)) blocked_slot.assign(nslots, 1u);
        }
    }

    std::vector<uint8_t> rewrite_proj_slot(nslots, 0u);
    bool any_proj_rewritten = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_proj_slot[k] >= 0) {
            const size_t ps = static_cast<size_t>(key_proj_slot[k]);
            if (proj_cand_kind[ps] == 1u) {
                if (blocked_slot[ps] != 0u) { key_proj_slot[k] = -1; }
                else {
                    rewrite_proj_slot[ps] = 1u; any_proj_rewritten = true;
                    key_dicts_out[k].active = true; key_dicts_out[k].orig_type = node.output_types[k];
                    key_dicts_out[k].dict_vals = proj_dicts[ps];
                }
            } else if (proj_cand_kind[ps] == 2u) {
                rewrite_proj_slot[ps] = 2u; any_proj_rewritten = true;
            }
        }
    }
    for (size_t s = 0u; s < nslots; ++s) {
        if (proj_cand_kind[s] == 2u) {
            rewrite_proj_slot[s] = 2u;
            any_proj_rewritten = true;
        }
    }
    if (!any_direct && !any_proj_rewritten) { key_dicts_out.clear(); return false; }

    rewritten_agg_out = TcrExecNode();
    rewritten_agg_out.kind = node.kind; rewritten_agg_out.original_type = node.original_type;
    rewritten_agg_out.table_index = node.table_index; rewritten_agg_out.group_index = node.group_index;
    rewritten_agg_out.aggregate_index = node.aggregate_index; rewritten_agg_out.groupings_index = node.groupings_index;
    rewritten_agg_out.has_extended_aggs = node.has_extended_aggs; rewritten_agg_out.has_agg_filters = node.has_agg_filters;
    rewritten_agg_out.has_grouping_sets = node.has_grouping_sets; rewritten_agg_out.grouping_sets = node.grouping_sets;
    rewritten_agg_out.grouping_functions = node.grouping_functions; rewritten_agg_out.extended_agg_specs = node.extended_agg_specs;
    rewritten_agg_out.projection_map = node.projection_map;
    rewritten_agg_out.estimated_cardinality = node.estimated_cardinality; rewritten_agg_out.has_estimated_cardinality = node.has_estimated_cardinality;
    rewritten_agg_out.output_bindings = node.output_bindings; rewritten_agg_out.output_types = node.output_types;

    if (any_proj_rewritten) {
        shared_ptr<TcrExecNode> np = make_shared_ptr<TcrExecNode>();
        np->kind = child_proj->kind; np->original_type = child_proj->original_type; np->table_index = child_proj->table_index;
        np->estimated_cardinality = child_proj->estimated_cardinality; np->has_estimated_cardinality = child_proj->has_estimated_cardinality;
        np->children = child_proj->children; np->output_bindings = child_proj->output_bindings; np->output_types = child_proj->output_types;
        np->expressions.reserve(nslots);
        for (size_t s = 0u; s < nslots; ++s) {
            if (rewrite_proj_slot[s] == 1u) {
                np->expressions.push_back(proj_rewritten[s]->Copy());
                np->output_types[s] = LogicalType::INTEGER;
            } else if (rewrite_proj_slot[s] == 2u) {
                np->expressions.push_back(proj_rewritten[s]->Copy());
            } else { np->expressions.push_back(child_proj->expressions[s]->Copy()); }
        }
        rewritten_agg_out.children.push_back(std::move(np));
    } else { rewritten_agg_out.children = node.children; }

    rewritten_agg_out.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (direct_rewritten[k]) {
            rewritten_agg_out.groups.push_back(std::move(direct_rewritten[k]));
            if (key_dicts_out[k].active) {
                rewritten_agg_out.output_types[k] = LogicalType::INTEGER;
            }
        } else if (key_proj_slot[k] >= 0 && key_dicts_out[k].active) {
            const Expression &ke = *node.groups[k];
            if (ke.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
                rewritten_agg_out.groups.push_back(
                    make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, cr.binding, cr.depth));
            } else {
                const BoundReferenceExpression &br = ke.Cast<BoundReferenceExpression>();
                rewritten_agg_out.groups.push_back(make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, br.index));
            }
            rewritten_agg_out.output_types[k] = LogicalType::INTEGER;
        } else { rewritten_agg_out.groups.push_back(node.groups[k]->Copy()); }
    }
    rewritten_agg_out.expressions.reserve(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) rewritten_agg_out.expressions.push_back(node.expressions[a]->Copy());
    return true;
}

} // namespace tqex
} // namespace duckdb
