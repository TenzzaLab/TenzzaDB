// SPDX-License-Identifier: Apache-2.0
// Dictionary-as-integer group-key lifting for low-cardinality VARCHAR columns, pre-aggregation
// projection peeling, deferred Top-K tie-break restore, and morsel-pipeline yield analysis (S-4D).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/ops_agg_dict_lift.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"

#include "abi/ops_dispatch.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

static const uint32_t kMaxDictLiftCard = 262144u, kMaxDictLiftCardBase = 65536u;
static const uint64_t kMaxLocalDictSumEntriesComputed = 4194304ULL, kMaxLocalDictSumEntriesBare = 524288ULL;
static const uint64_t kMinDictLiftRows = 4096ULL;
static const uint32_t kMaxComposeAstBudget = 64u;
static const size_t kMaxNativeDictChainOps = 8u;

bool IsDictLiftCardEligible(uint32_t card, uint64_t rows) {
    return card > 0u && card <= kMaxDictLiftCard &&
           (card <= kMaxDictLiftCardBase || static_cast<uint64_t>(card) * 16ULL <= rows);
}

bool HasBinaryVarcharCollationLocal(const LogicalType &lt) {
    return lt.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(lt).empty();
}

DeviceColumn WrapDictCodesAsU32Local(const DeviceColumn &td, bool include_valid) {
    DeviceColumn c; c.logical_type = LogicalType::UINTEGER; c.dtype = TENZZA_DTYPE_U32;
    c.row_count = td.row_count; c.device_id = td.device_id; c.storage_kind = TENZZA_STORAGE_FLAT;
    c.data = td.dict_codes.Share();
    if (include_valid && !td.valid_bits.Empty()) { c.valid_bits = td.valid_bits.Share(); c.has_nulls = true; }
    return c;
}

void AdoptTransientDictView(const DeviceColumn &src, const TenzzaColumnView &sv,
                            const TenzzaColumnView &dv, uint8_t owns_codes,
                            const LogicalType &out_type, int32_t dev_id, DeviceColumn &dst_out) {
    DeviceColumn dst;
    dst.logical_type = out_type; dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = (dv.row_count > 0ULL) ? dv.row_count : src.row_count;
    dst.byte_count = dv.byte_count; dst.has_nulls = (dv.has_nulls != 0u); dst.device_id = dev_id;
    dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dst.dict_cardinality = dv.dict_cardinality; dst.dict_is_canonical = (dv.dict_is_canonical != 0u);
    dst.dict_is_sorted_lex = (dv.dict_is_sorted_lex != 0u);
    const uint64_t c64 = static_cast<uint64_t>(dv.dict_cardinality);
    auto sa = [&](const void *dp, const void *sp, const DeviceBuffer &sb, uint64_t nb) -> DeviceBuffer {
        return (dp == sp && !sb.Empty()) ? sb.Share() : DeviceBuffer::Adopt(const_cast<void *>(dp), nb, dev_id);
    };
    if (dv.d_data) dst.data = sa(dv.d_data, sv.d_data, src.data, std::max<uint64_t>(16ULL, dv.byte_count));
    if (dv.d_offs) dst.offsets = sa(dv.d_offs, sv.d_offs, src.offsets, (c64 + 1ULL) * sizeof(uint32_t));
    if (dv.d_lens && c64 > 0ULL) dst.lengths = sa(dv.d_lens, sv.d_lens, src.lengths, c64 * sizeof(uint32_t));
    if (dv.d_dict_valid_bits && c64 > 0ULL) {
        dst.dict_valid_bits = sa(dv.d_dict_valid_bits, sv.d_dict_valid_bits, src.dict_valid_bits, BitmaskWordCount(c64) * sizeof(uint64_t));
    }
    if (dv.d_dict_codes) {
        if (dv.d_dict_codes == sv.d_dict_codes && !src.dict_codes.Empty()) dst.dict_codes = src.dict_codes.Share();
        else if (owns_codes != 0u) dst.dict_codes = DeviceBuffer::Adopt(const_cast<uint32_t *>(dv.d_dict_codes), dst.row_count * sizeof(uint32_t), dev_id);
        else dst.borrowed_dict_codes = dv.d_dict_codes;
    }
    if (dv.d_valid_bits) {
        if (dv.d_valid_bits == sv.d_valid_bits) {
            if (!src.valid_bits.Empty()) dst.valid_bits = src.valid_bits.Share(); else dst.borrowed_valid_bits = dv.d_valid_bits;
        } else if (owns_codes != 0u) dst.valid_bits = DeviceBuffer::Adopt(dv.d_valid_bits, BitmaskWordCount(dst.row_count) * sizeof(uint64_t), dev_id);
        else dst.borrowed_valid_bits = dv.d_valid_bits;
    }
    dst_out = std::move(dst);
}

bool RunTransientDictOpsOnGpu(const DeviceColumn &src, const TenzzaTransientDictOpDesc *ops,
                              uint32_t nops, const LogicalType &out_type, int32_t dev_id, DeviceColumn &dst_out) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) return false;
    const TenzzaColumnView sv = src.MakeViewAllowIndexed();
    TenzzaColumnView dv; std::memset(&dv, 0, sizeof(dv)); uint8_t owns = 0u;
    if (sapi.expr_eval_transient_dict_string(&sv, ops, nops, 1u, &dv, &owns, dev_id) != TENZZA_EXPR_OK) return false;
    AdoptTransientDictView(src, sv, dv, owns, out_type, dev_id, dst_out);
    return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool IsTzdbVarcharColLowCardLocalDict(const TzdbTableHandle &tz, uint32_t cidx, bool is_bare) {
    if (cidx >= tz.num_cols() || tz.rg_count() == 0u) return false;
    const uint64_t max_sum = is_bare ? kMaxLocalDictSumEntriesBare : kMaxLocalDictSumEntriesComputed;
    uint64_t total_rows = 0ULL, sum_ents = 0ULL;
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) total_rows += static_cast<uint64_t>(tz.chunk(cidx, rg).row_count);
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if (cd.inner_codec != TZDB_INNER_VARCHAR_CONSTANT &&
            cd.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT &&
            cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM) return false;
        uint64_t de = (cd.zone_map.distinct_count > 0ULL) ? cd.zone_map.distinct_count : static_cast<uint64_t>(cd.extra_u32_0);
        if (de == 0ULL) de = (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) ? 1ULL : static_cast<uint64_t>(cd.row_count);
        if (de > static_cast<uint64_t>(kMaxDictLiftCard) ||
            (de > static_cast<uint64_t>(kMaxDictLiftCardBase) && de * 16ULL > total_rows)) return false;
        sum_ents += de;
        if (sum_ents > max_sum) return false;
    }
    return true;
}

bool CheckVNativeLowCardMetadata(ExecRuntimeState &state, const ExecNode &agg_node,
                                 const DeviceColumn &src_col, bool is_bare) {
    const ExecNode *sc = (!agg_node.children.empty()) ? agg_node.children[0].get() : nullptr;
    for (int h = 0; sc && h < 16 && (sc->kind == ExecNodeKind::PROJECTION || sc->kind == ExecNodeKind::FILTER); ++h) {
        sc = sc->children.empty() ? nullptr : sc->children[0].get();
    }
    StoreScanSource src; bool verified = false;
    if (sc && sc->kind == ExecNodeKind::SEQ_SCAN && TryResolveStoreScanSource(state, *sc, src) && src.tz &&
        src_col.ref_table_hash == src.table_hash && src_col.ref_col_idx < src.tz->num_cols()) {
        if (!IsTzdbVarcharColLowCardLocalDict(*src.tz, src_col.ref_col_idx, is_bare)) return false;
        verified = true;
    }
    return !is_bare || verified;
}
#endif

bool VerifySourceDictStorageEligible(ExecRuntimeState &state, const ExecNode &agg_node,
                                     const DeviceColumn &src_col, bool is_bare) {
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR || src_col.row_count == 0ULL ||
        !HasBinaryVarcharCollationLocal(src_col.logical_type)) return false;
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        return IsDictLiftCardEligible(src_col.dict_cardinality, src_col.row_count) && src_col.DictCodesPtr() != nullptr;
    }
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) return true;
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
#ifdef TENZZA_PACKED_VARCHAR_130
        return CheckVNativeLowCardMetadata(state, agg_node, src_col, is_bare);
#else
        (void)state; (void)agg_node; return !is_bare;
#endif
    }
    return false;
}

bool ExtractCanonicalLowCardDictOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                      const DeviceColumn &src_col, bool is_bare, DeviceColumn &td_out) {
    if (!VerifySourceDictStorageEligible(state, agg_node, src_col, is_bare)) return false;
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        td_out = ShareColumn(src_col);
        if (!td_out.dict_is_canonical || !td_out.dict_valid_bits.Empty() || td_out.dict_codes.Empty() ||
            (td_out.valid_bits.Empty() && td_out.borrowed_valid_bits != nullptr)) {
            td_out.dict_is_canonical = false;
            td_out = CanonicalizeTransientDictOnGpu(td_out, state.device_id);
        }
        return td_out.IsTransientDict() && !td_out.dict_codes.Empty() &&
               IsDictLiftCardEligible(td_out.dict_cardinality, td_out.row_count);
    }
    TenzzaTransientDictOpDesc id_op; std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_IDENTITY);
    DeviceColumn dst;
    if (!RunTransientDictOpsOnGpu(src_col, &id_op, 1u, src_col.logical_type, state.device_id, dst) ||
        !IsDictLiftCardEligible(dst.dict_cardinality, dst.row_count) || dst.dict_codes.Empty()) return false;
    td_out = std::move(dst);
    return true;
}

bool TryMatchNativeTransientDictChain(const Expression &ke, std::vector<TenzzaTransientDictOpDesc> &ops_out) {
    ops_out.clear();
    if (ke.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        ke.return_type.id() != LogicalTypeId::VARCHAR || !HasBinaryVarcharCollationLocal(ke.return_type)) return false;
    std::vector<TenzzaTransientDictOpDesc> rev; rev.reserve(kMaxNativeDictChainOps);
    const Expression *cur = &ke;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION && rev.size() < kMaxNativeDictChainOps) {
        const auto &fn = cur->Cast<BoundFunctionExpression>();
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || !HasBinaryVarcharCollationLocal(fn.return_type) ||
            fn.children.empty() || !fn.children[0] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            !HasBinaryVarcharCollationLocal(fn.children[0]->return_type)) return false;
        const std::string c = CanonicalFuncName(fn);
        TenzzaTransientDictOpDesc d; std::memset(&d, 0, sizeof(d));
        if (c == "upper" && fn.children.size() == 1u) d.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_UPPER_ASCII);
        else if (c == "lower" && fn.children.size() == 1u) d.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_LOWER_ASCII);
        else if (c == "trim" && fn.children.size() == 1u) d.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_TRIM_WS);
        else if (c == "ltrim" && fn.children.size() == 1u) d.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_LTRIM_WS);
        else if (c == "rtrim" && fn.children.size() == 1u) d.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_RTRIM_WS);
        else if (c == "substring" && (fn.children.size() == 2u || fn.children.size() == 3u) && fn.children[1]) {
            int64_t sp = 1LL, sl = -1LL;
            if (!expr_lower_detail::TryExtractConstInt64(*fn.children[1], sp)) return false;
            if (fn.children.size() == 3u && (!fn.children[2] || !expr_lower_detail::TryExtractConstInt64(*fn.children[2], sl) || sl < 0LL)) return false;
            d.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_SUBSTRING_UTF8); d.param0 = sp; d.param1 = (fn.children.size() == 2u) ? -1LL : sl;
        } else if (c == "left" && fn.children.size() == 2u && fn.children[1]) {
            int64_t kl = 0LL;
            if (!expr_lower_detail::TryExtractConstInt64(*fn.children[1], kl) || kl < 0LL) return false;
            d.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_SUBSTRING_UTF8); d.param0 = 1LL; d.param1 = kl;
        } else return false;
        rev.push_back(d); cur = fn.children[0].get();
    }
    if (rev.empty() || !cur || !IsBareColumnOrBoundRef(*cur)) return false;
    ops_out.assign(rev.rbegin(), rev.rend());
    return true;
}

// Unified expression-slot resolver shared across dict-lift, projection-slot blocking, and morsel yield.
bool CollectExprReferencedSlots(const vector<ColumnBinding> &bindings, size_t max_slots,
                                const Expression &expr, bool require_all_found,
                                std::unordered_set<size_t> &slots_out) {
    slots_out.clear();
    std::unordered_set<uint64_t> binds; std::unordered_set<idx_t> refs; bool bad = false;
    if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) return false;
    for (auto it = binds.begin(); it != binds.end(); ++it) {
        size_t found = std::numeric_limits<size_t>::max();
        for (size_t i = 0u; i < bindings.size() && i < max_slots; ++i) {
            if (PackBindingKey(bindings[i]) == *it) { found = i; break; }
        }
        if (found == std::numeric_limits<size_t>::max()) { if (require_all_found) return false; continue; }
        slots_out.insert(found);
    }
    for (auto it = refs.begin(); it != refs.end(); ++it) {
        if (*it >= max_slots) { if (require_all_found) return false; continue; }
        slots_out.insert(static_cast<size_t>(*it));
    }
    return true;
}

bool ResolveSingleReferencedSlotCommon(const vector<ColumnBinding> &bindings, size_t max_slots,
                                       const Expression &expr, size_t &slot_out) {
    std::unordered_set<size_t> slots;
    if (!CollectExprReferencedSlots(bindings, max_slots, expr, true, slots) || slots.size() != 1u) return false;
    slot_out = *slots.begin();
    return true;
}

bool SubstituteExprThroughProjStrict(unique_ptr<Expression> &expr_ptr, const ExecNode &proj, uint32_t &budget) {
    if (!expr_ptr || budget == 0u) return false;
    --budget;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        size_t slot = 0u;
        if (!agg_sink_detail::ResolveExprColSlot(*expr_ptr, proj.output_bindings, proj.expressions.size(), slot) ||
            !proj.expressions[slot] || proj.expressions[slot]->IsVolatile() ||
            proj.expressions[slot]->HasSubquery() || proj.expressions[slot]->return_type != expr_ptr->return_type) return false;
        expr_ptr = proj.expressions[slot]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) return false;
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && ch && !SubstituteExprThroughProjStrict(ch, proj, budget)) ok = false;
    });
    return ok;
}

bool ComposeExprThroughProjectionsStrict(const Expression &expr, const std::vector<const ExecNode *> &projs,
                                         size_t start_idx, unique_ptr<Expression> &out_expr) {
    out_expr = expr.Copy();
    if (!out_expr) return false;
    for (size_t p = start_idx; p < projs.size(); ++p) {
        const ExecNode *pn = projs[p]; uint32_t b = kMaxComposeAstBudget;
        if (!pn || pn->kind != ExecNodeKind::PROJECTION || pn->expressions.size() != pn->output_bindings.size() ||
            !SubstituteExprThroughProjStrict(out_expr, *pn, b)) {
            out_expr.reset(); return false;
        }
    }
    return true;
}

bool IsKeyAllowedForDictLift(const ExecNode &agg_node, const GroupedAggExecOptions *oo, size_t k) {
    if (k >= agg_node.groups.size() || !agg_node.groups[k] || k >= agg_node.output_types.size() ||
        agg_node.output_types[k] != agg_node.groups[k]->return_type) return false;
    return !(oo && (oo->sec_tiebreak_flags & 0x01u) != 0u && oo->sec_tiebreak_key_idx == k && agg_node.groups.size() > 1u);
}

bool MarkBlockedProjSlots(const ExecNode &top_proj, const Expression &expr, std::vector<uint8_t> &blocked) {
    std::unordered_set<size_t> slots;
    if (!CollectExprReferencedSlots(top_proj.output_bindings, blocked.size(), expr, false, slots)) return false;
    for (auto it = slots.begin(); it != slots.end(); ++it) blocked[*it] = 1u;
    return true;
}

LiftedDictKeyRestore ShareLiftedRestore(const LiftedDictKeyRestore &src) {
    LiftedDictKeyRestore cp; cp.active = src.active; cp.dict_card = src.dict_card;
    if (src.active) cp.dict_values = ShareColumn(src.dict_values);
    return cp;
}

bool HasAnyRemainingProactiveVarcharWork(const ExecNode &agg_node,
                                         const std::vector<const ExecNode *> &peeled_projs,
                                         const std::vector<uint8_t> &lifted_key_mask,
                                         const std::vector<uint8_t> &skipped_top,
                                         const std::vector<unique_ptr<Expression>> &top_comp,
                                         const DeviceTable &base_table) {
    bool any_vref = false;
    for (size_t c = 0u; c < base_table.columns.size() && !any_vref; ++c) {
        any_vref = (base_table.columns[c].dtype == TENZZA_DTYPE_VARCHAR && base_table.columns[c].IsStoreRef());
    }
    const uint64_t eff_rows = (base_table.has_filter_bitmask && base_table.has_filter_surviving_count &&
                               base_table.filter_surviving_count <= base_table.row_count)
                                  ? base_table.filter_surviving_count : base_table.row_count;
    if (!any_vref || eff_rows <= 8388608ULL) return false;
    if (!peeled_projs.empty()) {
        for (size_t s = 0u; s < top_comp.size(); ++s) {
            if ((s >= skipped_top.size() || skipped_top[s] == 0u) && top_comp[s] &&
                ExprHasComputedVarcharTransform(*top_comp[s], true)) return true;
        }
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if ((k >= lifted_key_mask.size() || lifted_key_mask[k] == 0u) && agg_node.groups[k] &&
            ExprHasComputedVarcharTransform(*agg_node.groups[k], true)) return true;
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] && ExprHasComputedVarcharTransform(*agg_node.expressions[a], true)) return true;
    }
    return false;
}

bool StaticHasDictLiftCandidate(const ExecNode &agg_node, const GroupedAggExecOptions *oo,
                                const std::vector<const ExecNode *> &projs, const ExecNode &base) {
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!IsKeyAllowedForDictLift(agg_node, oo, k)) continue;
        unique_ptr<Expression> comp; size_t bs = 0u;
        if (ComposeExprThroughProjectionsStrict(*agg_node.groups[k], projs, 0u, comp) && comp &&
            !comp->IsVolatile() && !comp->HasSubquery() && !ExprContainsErrorFunction(*comp) &&
            HasBinaryVarcharCollationLocal(comp->return_type) &&
            ResolveSingleReferencedSlotCommon(base.output_bindings, base.output_bindings.size(), *comp, bs) &&
            bs < base.output_types.size() && base.output_types[bs].id() == LogicalTypeId::VARCHAR &&
            HasBinaryVarcharCollationLocal(base.output_types[bs])) return true;
    }
    return false;
}

} // namespace

namespace ops_detail {

DeviceColumn BuildMappedDictCodesOnGpu(ExecRuntimeState &state, const DeviceColumn &u32_codes,
                                       uint32_t limit_u32, int32_t fallback_val, bool out_i32) {
    fused_stage_op::ExprProgBuilder b(1u, out_i32 ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_U32);
    b.Col(0u, 0u, TENZZA_DTYPE_U32);
    b.ConstI64(1u, TENZZA_DTYPE_U32, static_cast<int64_t>(limit_u32));
    b.Emit(TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    if (out_i32) {
        b.Emit(TENZZA_EOP_CAST, 3u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        b.ConstI64(4u, TENZZA_DTYPE_I32, static_cast<int64_t>(fallback_val));
        b.Emit(TENZZA_EOP_CASE_WHEN, 5u, 2u, 3u, 4u, TENZZA_DTYPE_I32);
    } else {
        b.ConstI64(3u, TENZZA_DTYPE_U32, static_cast<int64_t>(static_cast<uint32_t>(fallback_val)));
        b.Emit(TENZZA_EOP_CASE_WHEN, 4u, 2u, 0u, 3u, TENZZA_DTYPE_U32);
    }
    std::vector<const DeviceColumn *> ins(1u, &u32_codes);
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_i32 ? LogicalType::INTEGER : LogicalType::UINTEGER);
}

bool LiftCanonicalTransientDictToU32Key(ExecRuntimeState &state, DeviceColumn td,
                                        DeviceColumn &u32_key_out, DeviceColumn &dict_values_out,
                                        uint32_t &dict_card_out, bool &has_restore_out) {
    has_restore_out = false; dict_card_out = 0u;
    if (!td.IsTransientDict() || td.row_count == 0ULL) return false;
    if (!td.dict_is_canonical || !td.dict_valid_bits.Empty() || td.dict_codes.Empty() ||
        (td.valid_bits.Empty() && td.borrowed_valid_bits != nullptr)) {
        td.dict_is_canonical = false;
        td = CanonicalizeTransientDictOnGpu(td, state.device_id);
    }
    if (!td.IsTransientDict() || td.dict_codes.Empty() || !IsDictLiftCardEligible(td.dict_cardinality, td.row_count)) return false;
    DeviceColumn u32_key = WrapDictCodesAsU32Local(td, false);
    if (td.has_nulls) {
        DeviceColumn tmp_u32 = WrapDictCodesAsU32Local(td, true);
        fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_BOOL);
        b.Col(0u, 0u, TENZZA_DTYPE_U32);
        b.ConstI64(1u, TENZZA_DTYPE_U32, static_cast<int64_t>(td.dict_cardinality));
        b.prog.instructions[1].imm_u64 = static_cast<uint64_t>(td.dict_cardinality);
        b.Emit(TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
        bool built_bm = false;
        if (!agg_sink_detail::IsAggTier1Base(state, state.active_node_plan) && HasExprEvalBitmaskSip()) {
            DeviceBuffer bm(BitmaskWordCount(td.row_count) * sizeof(uint64_t), state.device_id);
            const TenzzaColumnView iv = tmp_u32.MakeView();
            if (DispatchExprEvalBitmaskSip(b.prog, &iv, 1u, td.row_count, nullptr, nullptr, 0u,
                                           bm.As<uint64_t>(), nullptr, state.device_id) == TENZZA_EXPR_OK) {
                u32_key.valid_bits = std::move(bm); state.RecordKernelLaunch(1ULL); built_bm = true;
            }
        }
        if (!built_bm) {
            std::vector<const DeviceColumn *> ins(1u, &tmp_u32);
            u32_key.valid_bits = PackBoolColumnToBitmaskOnGpu(RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::BOOLEAN), state.device_id);
        }
        u32_key.has_nulls = true;
    }
    DeviceColumn dv;
    dv.logical_type = td.logical_type; dv.dtype = TENZZA_DTYPE_VARCHAR; dv.row_count = td.dict_cardinality;
    dv.byte_count = td.byte_count; dv.device_id = state.device_id; dv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.data = td.data.Share(); dv.offsets = td.offsets.Share(); dv.lengths = td.lengths.Share();
    u32_key_out = std::move(u32_key); dict_values_out = std::move(dv);
    dict_card_out = td.dict_cardinality; has_restore_out = true;
    return true;
}

bool TryLiftDictGroupKeyFastOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                  const DeviceTable &input, const Expression &ke,
                                  DeviceColumn &key_col_out, DeviceColumn &dict_values_out,
                                  uint32_t &dict_card_out, bool &has_restore_out) {
    has_restore_out = false; dict_card_out = 0u; size_t c_slot = 0u;
    if (ke.IsVolatile() || ke.HasSubquery() || ExprContainsErrorFunction(ke) ||
        !HasBinaryVarcharCollationLocal(ke.return_type) ||
        !ResolveSingleReferencedSlotCommon(input.bindings, input.columns.size(), ke, c_slot)) return false;
    const DeviceColumn &src_col = input.columns[c_slot];
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR || src_col.row_count != input.row_count ||
        !HasBinaryVarcharCollationLocal(src_col.logical_type)) return false;
    const bool is_bare = IsBareColumnOrBoundRef(ke) && (ke.return_type == src_col.logical_type);

    if (!is_bare) {
        std::vector<TenzzaTransientDictOpDesc> ops; DeviceColumn td;
        if (VerifySourceDictStorageEligible(state, agg_node, src_col, false) &&
            TryMatchNativeTransientDictChain(ke, ops) &&
            RunTransientDictOpsOnGpu(src_col, &ops[0], static_cast<uint32_t>(ops.size()), ke.return_type, state.device_id, td) &&
            IsDictLiftCardEligible(td.dict_cardinality, td.row_count) &&
            LiftCanonicalTransientDictToU32Key(state, std::move(td), key_col_out, dict_values_out, dict_card_out, has_restore_out)) {
            state.RecordVariant("str.s4_lex_dict_lut", "string_transient_dict");
            state.RecordKernelLaunch(1ULL);
            return true;
        }
    }
    DeviceColumn src_dict;
    if (!ExtractCanonicalLowCardDictOnGpu(state, agg_node, src_col, is_bare, src_dict)) return false;
    if (is_bare) return LiftCanonicalTransientDictToU32Key(state, std::move(src_dict), key_col_out, dict_values_out, dict_card_out, has_restore_out);

    const uint32_t d_cnt = src_dict.dict_cardinality; const bool src_nulls = src_dict.has_nulls;
    DeviceColumn df;
    df.logical_type = src_dict.logical_type; df.dtype = TENZZA_DTYPE_VARCHAR; df.row_count = d_cnt;
    df.byte_count = src_dict.byte_count; df.device_id = state.device_id; df.storage_kind = TENZZA_STORAGE_FLAT;
    df.data = src_dict.data.Share(); df.offsets = src_dict.offsets.Share(); df.lengths = src_dict.lengths.Share();
    if (src_nulls) {
        std::vector<int32_t> hids(static_cast<size_t>(d_cnt) + 1u);
        for (uint32_t i = 0u; i < d_cnt; ++i) hids[i] = static_cast<int32_t>(i);
        hids[d_cnt] = -1;
        DeviceBuffer dids(hids.size() * sizeof(int32_t), state.device_id);
        dids.CopyFromHost(&hids[0], hids.size() * sizeof(int32_t));
        df = GatherColumn(df, dids.As<int32_t>(), hids.size(), true, state.device_id);
    }
    const uint64_t d_ext = df.row_count;
    DeviceTable tiny; tiny.row_count = d_ext; tiny.device_id = state.device_id; tiny.bindings = input.bindings;
    tiny.columns.resize(input.columns.size());
    for (size_t i = 0u; i < input.columns.size(); ++i) {
        if (i == c_slot) tiny.columns[i] = std::move(df);
        else { tiny.columns[i].logical_type = input.columns[i].logical_type; tiny.columns[i].dtype = input.columns[i].dtype; tiny.columns[i].row_count = d_ext; tiny.columns[i].device_id = state.device_id; }
    }
    DeviceColumn ed;
    try { ed = EvaluateExprOnGpu(state, tiny, ke, ExprLoweringSite::GROUP_BY_KEY); } catch (const Exception &) { return false; }
    if (ed.IsNativeNested() || ed.row_count != d_ext) return false;
    if (ed.IsStoreRef() || ed.IsTransientDict()) EnsureFlatOnGpu(ed, state.device_id);

    bool null_to_null = true;
    if (src_nulls) {
        if (!ed.has_nulls || ed.valid_bits.Empty()) null_to_null = false;
        else {
            std::vector<uint64_t> hvb(BitmaskWordCount(d_ext), 0ULL);
            ed.valid_bits.CopyToHost(&hvb[0], hvb.size() * sizeof(uint64_t));
            null_to_null = (((hvb[d_cnt >> 6u] >> (d_cnt & 63u)) & 1ULL) == 0ULL);
        }
    }
    DeviceColumn su32 = WrapDictCodesAsU32Local(src_dict, true);
    if (ed.dtype != TENZZA_DTYPE_VARCHAR) {
        if (!src_nulls) key_col_out = GatherColumn(ed, src_dict.dict_codes.As<int32_t>(), input.row_count, false, state.device_id);
        else {
            DeviceColumn ii = BuildMappedDictCodesOnGpu(state, su32, d_cnt, null_to_null ? -1 : static_cast<int32_t>(d_cnt), true);
            key_col_out = GatherColumn(ed, ii.data.As<int32_t>(), input.row_count, null_to_null, state.device_id);
        }
        return true;
    }
    DeviceColumn td;
    td.logical_type = ed.logical_type; td.dtype = TENZZA_DTYPE_VARCHAR; td.row_count = input.row_count;
    td.byte_count = ed.byte_count; td.device_id = state.device_id; td.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    td.data = ed.data.Share(); td.offsets = ed.offsets.Share(); td.lengths = ed.lengths.Share();
    if (ed.has_nulls && !ed.valid_bits.Empty()) td.dict_valid_bits = ed.valid_bits.Share();
    if (src_nulls && !null_to_null) {
        DeviceColumn mp = BuildMappedDictCodesOnGpu(state, su32, d_cnt, static_cast<int32_t>(d_cnt), false);
        td.dict_cardinality = d_cnt + 1u; td.dict_codes = mp.data.Share(); td.has_nulls = ed.has_nulls;
    } else {
        td.dict_cardinality = d_cnt; td.dict_codes = src_dict.dict_codes.Share();
        td.valid_bits = src_dict.valid_bits.Share(); td.has_nulls = src_dict.has_nulls || ed.has_nulls;
    }
    return LiftCanonicalTransientDictToU32Key(state, std::move(td), key_col_out, dict_values_out, dict_card_out, has_restore_out);
}

bool TryPrepareDictLiftedAggInputOnBase(ExecRuntimeState &state, const ExecNode &agg_node,
                                        const GroupedAggExecOptions *override_opts,
                                        const std::vector<const ExecNode *> &peeled_projs,
                                        DeviceTable &base_table, DeviceTable &input_out,
                                        PreparedDictLiftedAgg &out) {
    out.prepared = false; out.empty_result = false;
    out.lifted_input_slot_for_key.clear(); out.lifted_restore_for_key.clear();
    if (agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan) || !state.forced_variant.empty() || agg_node.groups.empty()) return false;
    if (base_table.row_count == 0ULL || (base_table.has_filter_bitmask && base_table.has_filter_surviving_count && base_table.filter_surviving_count == 0ULL)) {
        out.prepared = true; out.empty_result = true; return true;
    }
    if (base_table.row_count < kMinDictLiftRows) return false;

    const size_t nk = agg_node.groups.size();
    const bool has_projs = !peeled_projs.empty();
    const ExecNode *top_proj = has_projs ? peeled_projs[0] : nullptr;
    const size_t tns = has_projs ? top_proj->expressions.size() : 0u;
    if (has_projs && (!top_proj || top_proj->expressions.size() != top_proj->output_bindings.size() || tns == 0u)) return false;

    std::vector<unique_ptr<Expression>> comp_keys(nk);
    std::vector<uint8_t> cand_key(nk, 0u);
    std::vector<int32_t> ktop(nk, -1);
    bool any_cand = false;
    for (size_t k = 0u; k < nk; ++k) {
        size_t bs = 0u;
        if (!IsKeyAllowedForDictLift(agg_node, override_opts, k) ||
            !ComposeExprThroughProjectionsStrict(*agg_node.groups[k], peeled_projs, 0u, comp_keys[k]) || !comp_keys[k] ||
            !ResolveSingleReferencedSlotCommon(base_table.bindings, base_table.columns.size(), *comp_keys[k], bs)) continue;
        const DeviceColumn &bc = base_table.columns[bs];
        if (bc.dtype != TENZZA_DTYPE_VARCHAR ||
            (bc.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF &&
             bc.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
             bc.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF)) continue;
        const bool bare = IsBareColumnOrBoundRef(*comp_keys[k]) && comp_keys[k]->return_type == bc.logical_type;
        if (!VerifySourceDictStorageEligible(state, agg_node, bc, bare)) continue;
        cand_key[k] = 1u; any_cand = true;
        size_t ps = 0u;
        if (has_projs && agg_sink_detail::ResolveExprColSlot(*agg_node.groups[k], top_proj->output_bindings, tns, ps) &&
            top_proj->expressions[ps] && top_proj->expressions[ps]->return_type == agg_node.groups[k]->return_type) {
            ktop[k] = static_cast<int32_t>(ps);
        }
    }
    if (!any_cand) return false;

    std::vector<uint8_t> blocked(tns, 0u);
    std::vector<unique_ptr<Expression>> top_comp(tns);
    if (has_projs) {
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
            const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            for (size_t c = 0u; c < agg.children.size(); ++c) if (agg.children[c] && !MarkBlockedProjSlots(*top_proj, *agg.children[c], blocked)) return false;
            if (agg.filter && !MarkBlockedProjSlots(*top_proj, *agg.filter, blocked)) return false;
        }
        for (size_t k = 0u; k < nk; ++k) {
            if ((cand_key[k] == 0u || ktop[k] < 0) && agg_node.groups[k] && !MarkBlockedProjSlots(*top_proj, *agg_node.groups[k], blocked)) return false;
        }
        for (size_t s = 0u; s < tns; ++s) {
            if (!top_proj->expressions[s]) return false;
            if (peeled_projs.size() > 1u) {
                if (!ComposeExprThroughProjectionsStrict(*top_proj->expressions[s], peeled_projs, 1u, top_comp[s]) || !top_comp[s]) return false;
            } else top_comp[s] = top_proj->expressions[s]->Copy();
        }
    }

    std::vector<uint8_t> est_skip(tns, 0u);
    if (has_projs) {
        for (size_t k = 0u; k < nk; ++k) {
            if (cand_key[k] != 0u && ktop[k] >= 0 && blocked[static_cast<size_t>(ktop[k])] == 0u) est_skip[static_cast<size_t>(ktop[k])] = 1u;
        }
    }
    if (HasAnyRemainingProactiveVarcharWork(agg_node, peeled_projs, cand_key, est_skip, top_comp, base_table)) return false;

    if (base_table.has_filter_bitmask && has_projs) {
        bool need_c = false;
        for (size_t s = 0u; s < tns && !need_c; ++s) need_c = (est_skip[s] == 0u && top_comp[s] && ExprContainsErrorFunction(*top_comp[s]));
        if (need_c) {
            EnsureCompactedOnGpu(base_table, state.device_id);
            if (base_table.row_count == 0ULL) { out.prepared = true; out.empty_result = true; return true; }
            if (base_table.row_count < kMinDictLiftRows) return false;
        }
    }

    std::vector<DeviceColumn> lcols(nk);
    std::vector<LiftedDictKeyRestore> lrest(nk);
    std::vector<uint8_t> lok(nk, 0u);
    std::unordered_map<size_t, size_t> slot_own;
    bool any_lifted = false;
    for (size_t k = 0u; k < nk; ++k) {
        if (cand_key[k] == 0u || !comp_keys[k]) continue;
        if (has_projs && ktop[k] >= 0) {
            auto oit = slot_own.find(static_cast<size_t>(ktop[k]));
            if (oit != slot_own.end()) {
                lcols[k] = ShareColumn(lcols[oit->second]); lrest[k] = ShareLiftedRestore(lrest[oit->second]);
                lok[k] = 1u; any_lifted = true; continue;
            }
        }
        CheckNonBinaryCollationOrThrow(*comp_keys[k]);
        DeviceColumn kc; LiftedDictKeyRestore r;
        if (TryLiftDictGroupKeyFastOnGpu(state, agg_node, base_table, *comp_keys[k], kc, r.dict_values, r.dict_card, r.active)) {
            lcols[k] = std::move(kc); lrest[k] = std::move(r); lok[k] = 1u; any_lifted = true;
            if (has_projs && ktop[k] >= 0) slot_own[static_cast<size_t>(ktop[k])] = k;
        }
    }
    if (!any_lifted) return false;

    std::vector<uint8_t> act_skip(tns, 0u); std::vector<int32_t> s_owner(tns, -1);
    if (has_projs) {
        for (size_t k = 0u; k < nk; ++k) {
            if (lok[k] != 0u && ktop[k] >= 0 && blocked[static_cast<size_t>(ktop[k])] == 0u) {
                const size_t ps = static_cast<size_t>(ktop[k]); act_skip[ps] = 1u;
                if (s_owner[ps] < 0) s_owner[ps] = static_cast<int32_t>(k);
            }
        }
    }
    if (HasAnyRemainingProactiveVarcharWork(agg_node, peeled_projs, lok, act_skip, top_comp, base_table)) return false;

    out.lifted_input_slot_for_key.assign(nk, -1);
    out.lifted_restore_for_key.clear(); out.lifted_restore_for_key.resize(nk);
    if (!has_projs) {
        input_out = ShareTable(base_table);
        for (size_t k = 0u; k < nk; ++k) {
            if (lok[k] == 0u) continue;
            const int32_t slot = static_cast<int32_t>(input_out.columns.size());
            input_out.columns.push_back(std::move(lcols[k]));
            input_out.bindings.push_back(ColumnBinding(std::numeric_limits<idx_t>::max(), static_cast<idx_t>(slot)));
            out.lifted_input_slot_for_key[k] = slot; out.lifted_restore_for_key[k] = std::move(lrest[k]);
        }
        out.prepared = true; return true;
    }

    DeviceTable ptbl; ptbl.row_count = base_table.row_count; ptbl.device_id = state.device_id;
    ptbl.bindings = top_proj->output_bindings; ShareFilterBitmaskMeta(base_table, ptbl);
    ptbl.columns.reserve(tns + nk);
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
    for (size_t s = 0u; s < tns; ++s) {
        if (act_skip[s] != 0u && s_owner[s] >= 0) { ptbl.columns.push_back(ShareColumn(lcols[static_cast<size_t>(s_owner[s])])); continue; }
        const Expression &e = *top_comp[s]; size_t bs = 0u;
        if (agg_sink_detail::ResolveExprColSlot(e, base_table.bindings, base_table.columns.size(), bs) &&
            base_table.columns[bs].logical_type == e.return_type) {
            CheckNonBinaryCollationOrThrow(e);
            DeviceColumn sh = ShareColumn(base_table.columns[bs]); sh.logical_type = e.return_type;
            ptbl.columns.push_back(std::move(sh)); continue;
        }
        const bool cse_ok = IsExprEligibleForCse(e);
        auto cit = cse_ok ? cse.find(&e) : cse.end();
        if (cit != cse.end()) { ptbl.columns.push_back(ShareColumn(ptbl.columns[cit->second])); continue; }
        try {
            const size_t oi = ptbl.columns.size();
            ptbl.columns.push_back(EvaluateExprOnGpu(state, base_table, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) cse[&e] = oi;
        } catch (const OutOfRangeException &) { if (base_table.has_filter_bitmask) return false; throw; }
        catch (const ConversionException &) { if (base_table.has_filter_bitmask) return false; throw; }
    }
    for (size_t k = 0u; k < nk; ++k) {
        if (lok[k] == 0u) continue;
        if (ktop[k] >= 0 && act_skip[static_cast<size_t>(ktop[k])] != 0u) out.lifted_input_slot_for_key[k] = ktop[k];
        else {
            const int32_t slot = static_cast<int32_t>(ptbl.columns.size());
            ptbl.columns.push_back(std::move(lcols[k]));
            ptbl.bindings.push_back(ColumnBinding(std::numeric_limits<idx_t>::max(), static_cast<idx_t>(slot)));
            out.lifted_input_slot_for_key[k] = slot;
        }
        out.lifted_restore_for_key[k] = std::move(lrest[k]);
    }
    input_out = std::move(ptbl); out.prepared = true;
    return true;
}

bool TryPrepareDictLiftedAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                  const GroupedAggExecOptions *override_opts,
                                  const std::vector<const ExecNode *> &peeled_projs,
                                  const ExecNode *base_child, DeviceTable &input_out,
                                  PreparedDictLiftedAgg &out) {
    out = PreparedDictLiftedAgg();
    if (agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan) || !state.forced_variant.empty() ||
        agg_node.groups.empty() || !base_child ||
        !StaticHasDictLiftCandidate(agg_node, override_opts, peeled_projs, *base_child)) return false;
    DeviceTable btbl = ExecuteExecNode(state, *base_child);
    EnsureHostTableUploadedToGpu(state, btbl);
    if (TryPrepareDictLiftedAggInputOnBase(state, agg_node, override_opts, peeled_projs, btbl, input_out, out)) return true;
    out.has_base_table = true; out.base_table = std::move(btbl);
    return false;
}

DeviceColumn RestoreLiftedDictKeyColumnOnGpu(ExecRuntimeState &state, DeviceColumn ku32,
                                             const LiftedDictKeyRestore &r, uint64_t out_n) {
    if (!r.active) return ku32;
    if (out_n == 0ULL) return AllocateDeviceColumn(r.dict_values.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
    if (!ku32.has_nulls) return GatherColumn(r.dict_values, ku32.data.As<int32_t>(), out_n, false, state.device_id);
    DeviceColumn ii = BuildMappedDictCodesOnGpu(state, ku32, r.dict_card, -1, true);
    return GatherColumn(r.dict_values, ii.data.As<int32_t>(), out_n, true, state.device_id);
}

DeviceTable ApplyDeferredDictTopKOnGpu(ExecRuntimeState &state, DeviceTable out_tbl,
                                       const ExecNode &agg_node, const GroupedAggExecOptions &oo,
                                       size_t num_keys, size_t num_aggs) {
    if (!oo.has_limit) return out_tbl;
    if (oo.limit_k == 0ULL || oo.offset_m >= out_tbl.row_count) {
        return MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
    }
    if (oo.order_by_agg_idx < num_aggs) {
        const bool sec = ((oo.sec_tiebreak_flags & 0x01u) != 0u) && (static_cast<size_t>(oo.sec_tiebreak_key_idx) < num_keys);
        DeviceTable skt; skt.row_count = out_tbl.row_count; skt.device_id = state.device_id;
        skt.columns.push_back(ShareColumn(out_tbl.columns[num_keys + oo.order_by_agg_idx]));
        if (sec) skt.columns.push_back(ShareColumn(out_tbl.columns[oo.sec_tiebreak_key_idx]));
        std::vector<TenzzaColumnView> kv;
        const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(skt, state.device_id, kv);
        TenzzaSortKeySpec ks[2]; std::memset(ks, 0, sizeof(ks));
        ks[0].col_idx = 0u; ks[0].order_flags = (oo.order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) | TENZZA_ORDER_NULLS_LAST;
        if (sec) {
            ks[1].col_idx = 1u;
            ks[1].order_flags = (((oo.sec_tiebreak_flags & 0x02u) != 0u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                                (((oo.sec_tiebreak_flags & 0x04u) != 0u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
        }
        TenzzaSortPlanDesc sp; std::memset(&sp, 0, sizeof(sp));
        sp.num_keys = sec ? 2u : 1u; sp.stable_tiebreak = 1u; sp.has_limit = 1u;
        sp.limit_k = oo.limit_k; sp.offset_m = oo.offset_m; sp.keys = ks;
        DeviceBuffer oids(std::min<uint64_t>(oo.limit_k, out_tbl.row_count - oo.offset_m) * sizeof(uint32_t), state.device_id);
        uint64_t cnt = 0ULL;
        DispatchSortMultiKey(kd, sp, oids.As<uint32_t>(), &cnt, state.device_id);
        state.RecordKernelLaunch(1ULL);
        return GatherTable(out_tbl, oids.As<int32_t>(), cnt, false, state.device_id);
    }
    return SliceTable(out_tbl, oo.offset_m, std::min<uint64_t>(oo.limit_k, out_tbl.row_count - oo.offset_m), state.device_id);
}

bool ShouldYieldMorselAggToDictLift(ExecRuntimeState &state, const ExecNode &agg_node,
                                    const std::vector<const ExecNode *> &ops_bu,
                                    const ExecNode &leaf_scan, const GroupedAggExecOptions *oo) {
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource src; std::vector<StoreColSpec> bspecs;
    if (agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan) || !state.forced_variant.empty() ||
        agg_node.groups.empty() || !GetStringExprEngineApi().HasTransientDictApi() ||
        !TryResolveStoreScanSource(state, leaf_scan, src) || src.total_rows < kMinDictLiftRows ||
        !ResolveScanOutputSpecs(src, leaf_scan, bspecs) || bspecs.size() != leaf_scan.output_bindings.size()) return false;

    size_t pstart = ops_bu.size();
    while (pstart > 0u && ops_bu[pstart - 1u] && ops_bu[pstart - 1u]->kind == ExecNodeKind::PROJECTION && (ops_bu.size() - pstart) < 4u) --pstart;
    std::vector<const ExecNode *> projs;
    for (size_t i = ops_bu.size(); i > pstart; --i) projs.push_back(ops_bu[i - 1u]);

    const ExecNode *base = &leaf_scan;
    for (size_t i = 0u; i < pstart; ++i) {
        const ExecNode *op = ops_bu[i];
        if (!op || op->kind != ExecNodeKind::FILTER) return false;
        for (size_t f = 0u; f < op->expressions.size(); ++f) {
            if (op->expressions[f] && ExprHasComputedVarcharTransform(*op->expressions[f], true)) return false;
        }
        if (!op->projection_map.empty()) {
            std::vector<StoreColSpec> mp; mp.reserve(op->projection_map.size());
            for (size_t m = 0u; m < op->projection_map.size(); ++m) {
                if (op->projection_map[m] >= bspecs.size()) return false;
                mp.push_back(bspecs[op->projection_map[m]]);
            }
            bspecs.swap(mp);
        }
        base = op;
    }
    if (bspecs.size() != base->output_bindings.size()) return false;

    auto is_lc_v = [&](const StoreColSpec &sp, bool bare) -> bool {
        if (!sp.is_varchar || sp.is_row_id) return false;
        if (src.store->has_col(TenzzaColKey{src.table_hash, src.total_rows, sp.cidx, 0u}) == TENZZA_COL_VARCHAR_DICT) return true;
        return src.tz && sp.cidx < src.tz->num_cols() && IsTzdbVarcharColLowCardLocalDict(*src.tz, sp.cidx, bare);
    };
    const size_t nk = agg_node.groups.size();
    std::vector<uint8_t> lifted(nk, 0u); bool any_comp = false;
    for (size_t k = 0u; k < nk; ++k) {
        unique_ptr<Expression> comp; size_t bs = 0u;
        if (!IsKeyAllowedForDictLift(agg_node, oo, k) ||
            !ComposeExprThroughProjectionsStrict(*agg_node.groups[k], projs, 0u, comp) || !comp ||
            comp->IsVolatile() || comp->HasSubquery() || ExprContainsErrorFunction(*comp) ||
            !HasBinaryVarcharCollationLocal(comp->return_type) ||
            !ResolveSingleReferencedSlotCommon(base->output_bindings, bspecs.size(), *comp, bs)) continue;
        const bool bare = IsBareColumnOrBoundRef(*comp) && comp->return_type == bspecs[bs].logical_type;
        if (is_lc_v(bspecs[bs], bare)) { lifted[k] = 1u; if (!bare) any_comp = true; }
    }
    if (!any_comp) return false;

    auto uses_hc = [&](const Expression &expr) -> bool {
        unique_ptr<Expression> comp; std::unordered_set<size_t> slots;
        if (!ComposeExprThroughProjectionsStrict(expr, projs, 0u, comp) || !comp ||
            !CollectExprReferencedSlots(base->output_bindings, bspecs.size(), *comp, false, slots)) return true;
        for (auto it = slots.begin(); it != slots.end(); ++it) {
            if (bspecs[*it].is_varchar && !is_lc_v(bspecs[*it], false)) return true;
        }
        return false;
    };
    for (size_t k = 0u; k < nk; ++k) if (lifted[k] == 0u && agg_node.groups[k] && uses_hc(*agg_node.groups[k])) return false;
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; c < agg.children.size(); ++c) if (agg.children[c] && uses_hc(*agg.children[c])) return false;
        if (agg.filter && uses_hc(*agg.filter)) return false;
    }
    return true;
#else
    (void)state; (void)agg_node; (void)ops_bu; (void)leaf_scan; (void)oo; return false;
#endif
}

bool TryLiftVNativeToCanonicalTransientDictOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                                                 uint32_t max_card, DeviceColumn &td_out) {
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR || src_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        src_col.row_count == 0ULL || !HasBinaryVarcharCollationLocal(src_col.logical_type)) return false;
    TenzzaTransientDictOpDesc id_op; std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_IDENTITY);
    DeviceColumn dst;
    if (!RunTransientDictOpsOnGpu(src_col, &id_op, 1u, src_col.logical_type, state.device_id, dst) ||
        !dst.IsTransientDict() || !dst.dict_is_canonical || !dst.dict_valid_bits.Empty() ||
        dst.dict_codes.Empty() || (max_card > 0u && dst.dict_cardinality > max_card)) return false;
    td_out = std::move(dst);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
