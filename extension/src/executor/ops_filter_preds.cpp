// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Checked predicate mask-preservation changes: MITNAR-1.0, TenzzaLab 2026. Original terms retained.
// Cost-ordered predicate classification, shared filter/conjunction helpers, StoreRef empty-string
// predicates, and staged conjunction evaluation. Strict -std=c++11; ZERO static estimates (SC-19b);
// ZERO non-alias Try* defs (SC-19a).

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/tzdb_store_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

using fused_stage_op::SaturatingMulU64;

template <typename Fn>
bool RunCatchingOverflowOrConv(Fn &&fn) {
    try { return fn(); }
    catch (const OutOfRangeException &) { return false; }
    catch (const ConversionException &) { return false; }
}

// Universal format-native bitmask string predicate dispatch (Tier1Base records str.s2_flat,
// matching fused_stage_op::RunStringOpWithResizeLoop with zero Tier-2 token leakage).
bool EvalMaskedStringPredsDispatch(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const std::vector<LoweredStringOp> &ops,
                                   const DeviceBuffer *in_mask_or_null,
                                   DeviceBuffer &out_mask_io, uint8_t mode_flags) {
    if (!pruner_helpers::IsPrunerTier1Base(state) || !str_col.IsStoreRef()) {
        return pruner_helpers::EvalMaskedStringPredsOnGpu(
            state, str_col, ops, in_mask_or_null, out_mask_io, mode_flags);
    }
    if (ops.empty() || ops.size() > TENZZA_STRING_MASK_PRED_MAX_OPS ||
        str_col.dtype != TENZZA_DTYPE_VARCHAR || str_col.host_source || str_col.IsIndexedStoreRef()) {
        return false;
    }
#ifdef __APPLE__
    if ((mode_flags & 0x06u) != 0u) return false;
#endif
    const bool inter = (mode_flags & 0x01u) != 0u, union_out = (mode_flags & 0x04u) != 0u;
    if (inter && union_out) return false;
    for (size_t k = 0u; k < ops.size(); ++k) {
        if (ops[k].has_like_desc && ops[k].like_desc.case_insensitive != 0u &&
            PatternHasNonAsciiBytes(ops[k].pattern_storage)) {
            return false;
        }
    }
    TenzzaStringEvalPredBitmaskFn fn = GetStringEvalPredBitmaskFn();
    if (fn == nullptr) return false;
    CheckNonBinaryCollationInTypeOrThrow(str_col.logical_type);
    const uint64_t n = str_col.row_count, words = BitmaskWordCount(n);
    if (n == 0ULL) { out_mask_io.Reset(); return true; }
    const uint64_t *in_ptr =
        (in_mask_or_null && !in_mask_or_null->Empty()) ? in_mask_or_null->As<uint64_t>() : nullptr;
    DeviceBuffer fresh_out;
    uint64_t *out_ptr = nullptr;
    bool wrote_fresh = false;
    if (!out_mask_io.Empty() && out_mask_io.IsUnique() && out_mask_io.SizeBytes() >= words * sizeof(uint64_t) &&
        (in_ptr != out_mask_io.As<uint64_t>() || inter || union_out)) {
        out_ptr = out_mask_io.As<uint64_t>();
    } else {
        if (union_out || (inter && in_ptr != nullptr && !out_mask_io.Empty() && in_ptr != out_mask_io.As<uint64_t>())) {
            return false;
        }
        fresh_out.Allocate(words * sizeof(uint64_t), state.device_id);
        out_ptr = fresh_out.As<uint64_t>();
        wrote_fresh = true;
        if (inter && in_ptr == nullptr && !out_mask_io.Empty()) in_ptr = out_mask_io.As<uint64_t>();
    }
    TenzzaLikePatternDesc pats[TENZZA_STRING_MASK_PRED_MAX_OPS];
    TenzzaStringOpDesc op_descs[TENZZA_STRING_MASK_PRED_MAX_OPS];
    const uint32_t num_ops = static_cast<uint32_t>(ops.size());
    for (uint32_t k = 0u; k < num_ops; ++k) {
        pats[k] = ops[k].BuildLikeDesc();
        pats[k].collation_is_non_binary = 0u;
        op_descs[k].op_kind = static_cast<int32_t>(ops[k].op_kind);
        op_descs[k]._pad = 0u;
        op_descs[k].pattern = &pats[k];
    }
    const TenzzaColumnView str_view = str_col.MakeView();
    const uint8_t eff_flags = static_cast<uint8_t>((mode_flags & 0x02u) | (wrote_fresh ? 0u : (mode_flags & 0x05u)));
    const int32_t rc = fn(&str_view, op_descs, num_ops, in_ptr, out_ptr, eff_flags, state.device_id);
    if (rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
        throw NotImplementedException("NON_BINARY_COLLATION: string_eval_pred_bitmask_v1");
    }
    if (rc != TENZZA_STRING_OK) return false;
    if (wrote_fresh) out_mask_io = std::move(fresh_out);
    state.RecordVariant("str.s2_flat", "string_flat");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool EvalBitmaskFilterNodeDispatchRec(ExecRuntimeState &st, const DeviceTable &in,
                                      const bitmask_filter::BitmaskFilterNode &nd,
                                      ExprLoweringSite site, const DeviceBuffer *in_b,
                                      DeviceBuffer &out_b, uint64_t &surv, bool &hsurv) {
    using K = bitmask_filter::BitmaskFilterNodeKind;
    const uint64_t n = in.row_count, wb = BitmaskWordCount(n) * sizeof(uint64_t);
    hsurv = false;
    surv = 0ULL;
    auto is_str = [](K k) { return k == K::STRING_OPS_CONJ || k == K::STRING_OPS_DISJ; };
    auto smf = [](const bitmask_filter::BitmaskFilterNode &sn, uint8_t b) {
        return static_cast<uint8_t>(b | ((sn.kind == K::STRING_OPS_DISJ && sn.str_ops.size() > 1u) ? 2u : 0u));
    };
    if (nd.kind == K::CONST_FALSE) {
        if (out_b.Empty() || !out_b.IsUnique() || out_b.SizeBytes() < wb) out_b.Allocate(wb, st.device_id);
        out_b.Memset(0, wb);
        hsurv = true;
        return true;
    }
    if (is_str(nd.kind)) {
        return EvalMaskedStringPredsDispatch(st, in.columns[nd.str_slot], nd.str_ops, in_b, out_b, smf(nd, 0u));
    }
    if (nd.kind == K::FIXED_EXPR) {
        std::vector<const Expression *> fp(1u, nd.fixed_expr);
        DeviceBuffer fb;
        if (!pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(st, in, fp, site, fb, in_b, &surv, &hsurv)) {
            return false;
        }
        out_b = std::move(fb);
        return true;
    }
    if (nd.kind == K::GENERAL_BOOL_EXPR) {
        if (nd.fixed_expr == nullptr) return false;
        DeviceTable mi = ShareTable(in);
        const bool has_in_mask = (in_b != nullptr && !in_b->Empty());
        if (has_in_mask) {
            mi.has_filter_bitmask = true;
            mi.filter_bitmask = in_b->Share();
            mi.has_filter_surviving_count = false;
            mi.filter_surviving_row_ids.Reset();
        }
        DeviceColumn bcol = EvaluateExprOnGpu(st, mi, *nd.fixed_expr, site);
        if (bcol.IsStoreRef()) EnsureFlatOnGpu(bcol, st.device_id);
        if (bcol.dtype != TENZZA_DTYPE_BOOL) bcol = CastColumnOnGpu(st, bcol, LogicalType::BOOLEAN);
        if (has_in_mask) {
            out_b = ops_detail::PackAndIntersectBoolWithBitmaskOnGpu(st, bcol, *in_b);
        } else {
            out_b = PackBoolColumnToBitmaskOnGpu(bcol, st.device_id);
            st.RecordKernelLaunch(1ULL);
        }
        return true;
    }
    if (nd.children.empty() || !EvalBitmaskFilterNodeDispatchRec(st, in, nd.children[0], site, in_b, out_b, surv, hsurv)) {
        return false;
    }
    if (nd.kind == K::AND_NODE) {
        for (size_t i = 1u; i < nd.children.size(); ++i) {
            if (!hsurv && ops_detail::CountBitmaskSetBitsOnGpu(st, out_b, n, surv)) hsurv = true;
            if (hsurv && surv == 0ULL) return true;
            const bitmask_filter::BitmaskFilterNode &ch = nd.children[i];
            if (is_str(ch.kind)) {
                if (!EvalMaskedStringPredsDispatch(st, in.columns[ch.str_slot], ch.str_ops, &out_b, out_b, smf(ch, 1u))) {
                    return false;
                }
                hsurv = false;
            } else {
                DeviceBuffer nb;
                if (!EvalBitmaskFilterNodeDispatchRec(st, in, ch, site, &out_b, nb, surv, hsurv)) return false;
                out_b = std::move(nb);
            }
        }
        return true;
    }
    if (nd.kind != K::OR_NODE) return false;
    DeviceBuffer br_b;
    for (size_t i = 1u; i < nd.children.size(); ++i) {
        const bitmask_filter::BitmaskFilterNode &ch = nd.children[i];
#ifndef __APPLE__
        if (is_str(ch.kind)) {
            if (!EvalMaskedStringPredsDispatch(st, in.columns[ch.str_slot], ch.str_ops, in_b, out_b, smf(ch, 4u))) {
                return false;
            }
            hsurv = false;
            continue;
        }
#endif
        uint64_t bs = 0ULL;
        bool hbs = false;
        if (!EvalBitmaskFilterNodeDispatchRec(st, in, ch, site, in_b, br_b, bs, hbs)) return false;
        if (hbs && bs == 0ULL) continue;
        TenzzaColumnView va;
        std::memset(&va, 0, sizeof(va));
        va.d_valid_bits = out_b.As<uint64_t>();
        va.row_count = n;
        va.dtype = TENZZA_DTYPE_U8;
        va.storage_kind = TENZZA_STORAGE_FLAT;
        va.has_nulls = 1u;
        TenzzaColumnView vb = va, vo = va;
        vb.d_valid_bits = br_b.As<uint64_t>();
        CheckPrimStatus(GetPrimitivesApi().elementwise_where(
                            TENZZA_EW_VALIDITY_OR, nullptr, &va, &vb, 0LL, 0LL, &vo, st.device_id),
                        "BitmaskFilterTree:VALIDITY_OR");
        st.RecordKernelLaunch(1ULL);
        hsurv = false;
    }
    return true;
}

bool EvalBitmaskFilterTreeDispatch(ExecRuntimeState &st, const DeviceTable &in,
                                   const bitmask_filter::BitmaskFilterNode &root,
                                   ExprLoweringSite site, const DeviceBuffer *in_b,
                                   DeviceBuffer &out_b, uint64_t *pop = nullptr,
                                   bool *hpop = nullptr) {
    if (!pruner_helpers::IsPrunerTier1Base(st)) {
        return pruner_helpers::EvalBitmaskFilterTreeOnGpu(st, in, root, site, in_b, out_b, pop, hpop);
    }
    if (hpop) *hpop = false;
    DeviceBuffer ob;
    uint64_t s = 0ULL;
    bool hs = false;
    if (in.row_count == 0ULL || !EvalBitmaskFilterNodeDispatchRec(st, in, root, site, in_b, ob, s, hs)) {
        return false;
    }
    out_b = std::move(ob);
    if (pop && hs) {
        *pop = s;
        if (hpop) *hpop = true;
    }
    return true;
}

} // namespace

namespace ops_detail {

bool PredMayThrowAtRuntime(const Expression &expr) { return ast_analysis::ExprMayThrowAtRuntimeAst(expr); }

const std::vector<uint8_t> *SwapFilterColEncHintsTls(const std::vector<uint8_t> *next) {
    return SwapFilterColEncHintsTlsStorage(next);
}

CostOrderedConjResult EvalCostOrderedConjunctionOnGpu(
    ExecRuntimeState &state, const DeviceTable &input, const vector<unique_ptr<Expression>> &predicates,
    ExprLoweringSite site, const std::vector<uint64_t> &col_est_bytes,
    const DeviceBuffer *d_init_ids_or_null, uint64_t init_ids_count,
    const DeviceBuffer *init_bitmask_or_null, bool has_init_bitmask_surv, uint64_t init_bitmask_surv,
    const DeviceBuffer *init_cached_ids_or_null, bool skip_final_popcnt) {
    CostOrderedConjResult result;
    const uint64_t n = input.row_count;
    if (!state.forced_variant.empty() || n < 131072ULL ||
        n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || predicates.empty()) return result;
    auto make_empty = []() {
        CostOrderedConjResult e; e.handled = e.is_row_ids = e.has_surviving = true; return e;
    };
    std::vector<const Expression *> flat_preds; flat_preds.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) if (predicates[i]) FlattenConjunctionAndExprs(*predicates[i], flat_preds);
    const bool has_init_ids = (d_init_ids_or_null != nullptr);
    const bool has_init_bits = (!has_init_ids && init_bitmask_or_null && !init_bitmask_or_null->Empty());
    if (flat_preds.empty()) return result;

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(input.bindings.size());
    for (size_t i = 0u; i < input.bindings.size() && i < input.columns.size(); ++i) {
        bind_to_slot[PackBindingKey(input.bindings[i])] = i;
    }

    std::vector<CostOrderedPred> ranked; ranked.reserve(flat_preds.size());
    for (size_t i = 0u; i < flat_preds.size(); ++i) {
        const Expression *pe = flat_preds[i];
        if (!pe) return result;
        CheckNonBinaryCollationOrThrow(*pe);
        if (pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) return result;
        std::unordered_set<uint64_t> pbinds; std::unordered_set<idx_t> prefs; bool bad = false;
        if (!CollectExprRefsRecursive(*pe, pbinds, prefs, bad) || bad) return result;
        std::unordered_set<size_t> ss;
        for (auto it = pbinds.begin(); it != pbinds.end(); ++it) {
            auto sit = bind_to_slot.find(*it);
            if (sit == bind_to_slot.end() || sit->second >= input.columns.size()) return result;
            ss.insert(sit->second);
        }
        for (auto it = prefs.begin(); it != prefs.end(); ++it) {
            if (*it >= input.columns.size()) return result;
            ss.insert(static_cast<size_t>(*it));
        }
        std::vector<size_t> ref_slots(ss.begin(), ss.end());
        std::sort(ref_slots.begin(), ref_slots.end());
        ranked.push_back(ClassifyCostOrderedPredStorage(
            *pe, i, ast_analysis::ExprMayThrowAtRuntimeAst(*pe), input, col_est_bytes, ref_slots));
    }
    AssignSegmentsAndSortCostOrderedPredsStorage(ranked);

    struct StageUnit {
        int tier, sub_rank;
        size_t seg_id;
        bool touches_varchar, has_compressed_varchar, has_fused_str_ops, has_bitmask_tree, may_throw;
        size_t str_slot;
        std::vector<LoweredStringOp> str_ops;
        bitmask_filter::BitmaskFilterNode bitmask_tree;
        std::vector<const Expression *> preds;
        std::vector<size_t> ref_slots;
        StageUnit() : tier(2), sub_rank(0), seg_id(0u), touches_varchar(false), has_compressed_varchar(false),
                      has_fused_str_ops(false), has_bitmask_tree(false), may_throw(false), str_slot(0u) {}
    };
    auto merge_slots = [](std::vector<size_t> &dst, const std::vector<size_t> &src) {
        for (size_t i = 0u; i < src.size(); ++i)
            if (std::find(dst.begin(), dst.end(), src[i]) == dst.end()) dst.push_back(src[i]);
    };

    std::vector<StageUnit> units;
    size_t idx = 0u;
    while (idx < ranked.size()) {
        const size_t seg = ranked[idx].seg_id;
        if (ranked[idx].may_throw) {
            const CostOrderedPred &rp = ranked[idx++];
            StageUnit vu; vu.seg_id = seg; vu.tier = rp.tier; vu.sub_rank = rp.sub_rank;
            vu.touches_varchar = rp.touches_varchar;
            vu.has_compressed_varchar = rp.has_compressed_varchar; vu.may_throw = true;
            vu.preds.push_back(rp.expr); vu.ref_slots = rp.ref_slots;
            units.push_back(std::move(vu));
            continue;
        }
        StageUnit cheap_u, extra_u;
        cheap_u.seg_id = seg; extra_u.seg_id = seg;
        while (idx < ranked.size() && ranked[idx].seg_id == seg && !ranked[idx].may_throw && !ranked[idx].touches_varchar) {
            StageUnit &du = pruner_helpers::IsCheapFusableFixedPred(*ranked[idx].expr) ? cheap_u : extra_u;
            if (ranked[idx].tier < du.tier) du.tier = ranked[idx].tier;
            du.preds.push_back(ranked[idx].expr); merge_slots(du.ref_slots, ranked[idx].ref_slots);
            ++idx;
        }
        if (!cheap_u.preds.empty()) units.push_back(std::move(cheap_u));
        if (!extra_u.preds.empty()) units.push_back(std::move(extra_u));
        while (idx < ranked.size() && ranked[idx].seg_id == seg) {
            const CostOrderedPred &rp = ranked[idx++];
            size_t s_slot = 0u; LoweredStringOp s_op;
            if (!rp.may_throw && pruner_helpers::ExtractDirectStringPredOp(*rp.expr, input, bind_to_slot, s_slot, s_op)) {
                size_t mu_i = units.size();
                for (size_t ui = 0u; ui < units.size(); ++ui) {
                    if (units[ui].seg_id == rp.seg_id && units[ui].has_fused_str_ops &&
                        !units[ui].may_throw && units[ui].str_slot == s_slot &&
                        units[ui].str_ops.size() < TENZZA_STRING_MASK_PRED_MAX_OPS) { mu_i = ui; break; }
                }
                if (mu_i < units.size()) {
                    StageUnit &mu = units[mu_i];
                    mu.preds.push_back(rp.expr); merge_slots(mu.ref_slots, rp.ref_slots);
                    const bool npos = (s_op.op_kind != TENZZA_STR_OP_NEQ && s_op.like_desc.negated == 0u);
                    const bool fneg = !mu.str_ops.empty() && (mu.str_ops[0].op_kind == TENZZA_STR_OP_NEQ || mu.str_ops[0].like_desc.negated != 0u);
                    mu.str_ops.push_back(std::move(s_op));
                    if (npos && fneg) std::swap(mu.str_ops[0], mu.str_ops.back());
                    continue;
                }
                StageUnit vu; vu.seg_id = rp.seg_id; vu.tier = rp.tier; vu.sub_rank = rp.sub_rank; vu.touches_varchar = true;
                vu.has_compressed_varchar = rp.has_compressed_varchar; vu.has_fused_str_ops = true; vu.str_slot = s_slot;
                vu.str_ops.push_back(std::move(s_op)); vu.preds.push_back(rp.expr); vu.ref_slots = rp.ref_slots;
                units.push_back(std::move(vu)); continue;
            }
            StageUnit vu; vu.seg_id = rp.seg_id; vu.tier = rp.tier; vu.sub_rank = rp.sub_rank;
            vu.touches_varchar = rp.touches_varchar;
            vu.has_compressed_varchar = rp.has_compressed_varchar; vu.may_throw = rp.may_throw;
            vu.preds.push_back(rp.expr); vu.ref_slots = rp.ref_slots;
            if (!rp.may_throw) vu.has_bitmask_tree = pruner_helpers::BuildBitmaskFilterTreeForTable(*rp.expr, input, bind_to_slot, site, vu.bitmask_tree);
            units.push_back(std::move(vu));
        }
    }

    bool single_direct_ok = false;
    if (units.size() == 1u && !units[0].may_throw) {
        if (units[0].has_fused_str_ops || units[0].has_bitmask_tree) single_direct_ok = true;
        else if (!units[0].touches_varchar && !units[0].preds.empty()) {
            single_direct_ok = true;
            for (size_t i = 0u; i < units[0].preds.size(); ++i)
                if (!units[0].preds[i] || !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*units[0].preds[i])) {
                    single_direct_ok = false; break;
                }
        }
    }
    if (units.empty() || (!has_init_ids && !has_init_bits && units.size() < 2u && !single_direct_ok)) return result;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    enum ActiveMode { MODE_NONE = 0, MODE_BITMASK = 1, MODE_ROW_IDS = 2 };
    ActiveMode cur_mode = MODE_NONE;
    DeviceBuffer cur_bits, cur_ids;
    bool have_cur_surv = true; uint64_t cur_surv = n;
    const DeviceBuffer *avail_cached_ids = nullptr;

    if (has_init_ids) {
        if (init_ids_count == 0ULL) return make_empty();
        cur_mode = MODE_ROW_IDS; cur_ids = d_init_ids_or_null->Share(); cur_surv = init_ids_count;
    } else if (has_init_bits) {
        cur_mode = MODE_BITMASK; cur_bits = init_bitmask_or_null->Share();
        have_cur_surv = has_init_bitmask_surv && init_bitmask_surv <= n;
        cur_surv = have_cur_surv ? init_bitmask_surv : n;
        if ((have_cur_surv && cur_surv == 0ULL) ||
            (!have_cur_surv && CountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv) && ((have_cur_surv = true), cur_surv == 0ULL))) {
            return make_empty();
        }
        if (have_cur_surv && init_cached_ids_or_null && !init_cached_ids_or_null->Empty() &&
            SaturatingMulU64(cur_surv, sizeof(uint32_t)) <= init_cached_ids_or_null->SizeBytes()) {
            avail_cached_ids = init_cached_ids_or_null;
        }
    }

    auto should_subset = [&](const StageUnit &u, uint64_t surv) {
        if (surv == 0ULL || surv >= n) return false;
        if (!u.touches_varchar) return surv <= 8000000ULL && SaturatingMulU64(surv, 8ULL) < n;
        if (u.has_compressed_varchar) {
            return (u.tier >= 4 ? (surv <= 1500000ULL) : (surv <= kDirectVarcharPredMinFixedRows)) && SaturatingMulU64(surv, 50ULL) < n;
        }
        return surv <= 300000ULL && SaturatingMulU64(surv, 8ULL) < n;
    };
    auto eval_unit = [&](const DeviceTable &tbl, const StageUnit &u) -> DeviceColumn {
        DeviceColumn m;
        if (u.preds.size() == 1u) m = EvaluateExprOnGpu(state, tbl, *u.preds[0], site);
        else {
            vector<unique_ptr<Expression>> cp; cp.reserve(u.preds.size());
            for (size_t i = 0u; i < u.preds.size(); ++i) cp.push_back(u.preds[i]->Copy());
            m = EvaluateConjunctionOnGpu(state, tbl, cp, site);
        }
        if (m.IsStoreRef()) EnsureFlatOnGpu(m, state.device_id);
        return (m.dtype != TENZZA_DTYPE_BOOL) ? CastColumnOnGpu(state, m, LogicalType::BOOLEAN) : std::move(m);
    };
    auto to_ids = [&]() {
        if (cur_mode != MODE_BITMASK) return;
        if (avail_cached_ids && have_cur_surv) {
            cur_ids = avail_cached_ids->Share(); avail_cached_ids = nullptr; cur_bits.Reset(); cur_mode = MODE_ROW_IDS; return;
        }
        const uint64_t alloc_n = (have_cur_surv && cur_surv <= n) ? std::max<uint64_t>(1ULL, cur_surv) : n;
        cur_ids.Allocate(SaturatingMulU64(alloc_n, sizeof(uint32_t)), state.device_id);
        uint64_t sel = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, cur_bits.As<uint64_t>(), n, cur_ids.As<uint32_t>(), &sel, state.device_id),
                        "CostOrderedConj:bitmask_to_ids");
        state.RecordKernelLaunch(1ULL);
        cur_bits.Reset(); avail_cached_ids = nullptr; cur_surv = sel; have_cur_surv = true; cur_mode = MODE_ROW_IDS;
    };
    auto compact_sub = [&](const DeviceColumn &sm) {
        dyn_dispatch::SelectNonzeroAndRemapRowIdsOnGpu(
            state, cur_ids, cur_surv, sm.data.As<uint8_t>(), sm.has_nulls ? sm.valid_bits.As<uint64_t>() : nullptr,
            "CostOrderedConj:sub_select_nonzero", "CostOrderedConj:map_sub_ids");
        have_cur_surv = true;
    };
    auto eval_subset_ids = [&](const StageUnit &u) -> bool {
        std::vector<uint8_t> needed(input.columns.size(), 0u);
        for (size_t i = 0u; i < u.ref_slots.size(); ++i) needed[u.ref_slots[i]] = 1u;
        DeviceTable sub;
        try { sub = fused_stage_op::GatherCompactTableSubset(input, needed, cur_ids.As<int32_t>(), cur_surv, false, state.device_id, &state); }
        catch (const OutOfRangeException &) { return false; }
        compact_sub(eval_unit(sub, u)); return true;
    };
    auto eval_subset_ids_chunked = [&](const StageUnit &u) {
        std::vector<uint8_t> needed(input.columns.size(), 0u); uint64_t max_b = 0ULL;
        for (size_t i = 0u; i < u.ref_slots.size(); ++i) {
            needed[u.ref_slots[i]] = 1u;
            if (u.ref_slots[i] < col_est_bytes.size()) max_b = std::max(max_b, col_est_bytes[u.ref_slots[i]]);
        }
        const uint64_t avg_b = (max_b > 0ULL && n > 0ULL) ? std::max<uint64_t>(1ULL, max_b / n) : 1ULL;
        const uint64_t step = std::max<uint64_t>(1ULL, std::min<uint64_t>(cur_surv > 1ULL ? (cur_surv / 2ULL) : 1ULL, std::min<uint64_t>(std::max<uint64_t>(1ULL, (256ULL << 20) / avg_b), 65536ULL)));
        DeviceColumn flags = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, cur_surv, 0ULL, false, state.device_id);
        for (uint64_t pos = 0ULL; pos < cur_surv; pos += step) {
            CheckQueryCancelled(state.exec_ctx.client);
            const uint64_t cn = std::min<uint64_t>(step, cur_surv - pos);
            DeviceTable sub = fused_stage_op::GatherCompactTableSubset(input, needed, cur_ids.As<int32_t>() + pos, cn, false, state.device_id, &state);
            DeviceColumn cm = eval_unit(sub, u);
            if (cm.has_nulls) cm = expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, cm, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            CheckPrimStatus(DeviceMemcpyD2D(papi, flags.data.As<uint8_t>() + pos, cm.data.Data(), cn, state.device_id), "CostOrderedConj:chunk_bool_d2d");
        }
        compact_sub(flags);
    };
    auto finish_bits = [&](bool is_last, bool have_pop, uint64_t pop, bool reset_full) -> int {
        avail_cached_ids = nullptr;
        if (is_last && skip_final_popcnt) {
            if (have_pop) { cur_surv = pop; have_cur_surv = true; } else { have_cur_surv = false; }
            return 1;
        }
        if (have_pop || CountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
            if (have_pop) cur_surv = pop;
            have_cur_surv = true;
            if (cur_surv == 0ULL) return 2;
            if (reset_full && cur_surv == n) { cur_bits.Reset(); cur_mode = MODE_NONE; }
            return 0;
        }
        have_cur_surv = false; to_ids();
        if (cur_surv == 0ULL) return 2;
        if (reset_full && cur_surv == n) { cur_ids.Reset(); cur_mode = MODE_NONE; }
        return 0;
    };

    for (size_t u_idx = 0u; u_idx < units.size(); ++u_idx) {
        const StageUnit &u = units[u_idx];
        const bool is_last = (u_idx + 1u == units.size());
        if (cur_mode == MODE_NONE) {
            DeviceBuffer dbits; uint64_t dpop = 0ULL; bool hdpop = false;
            if ((u.has_fused_str_ops && EvalMaskedStringPredsDispatch(state, input.columns[u.str_slot], u.str_ops, nullptr, dbits, 0u)) ||
                (u.has_bitmask_tree && EvalBitmaskFilterTreeDispatch(state, input, u.bitmask_tree, site, nullptr, dbits, &dpop, &hdpop)) ||
                (!u.may_throw && !u.touches_varchar && pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(
                                           state, input, u.preds, site, dbits, nullptr, &dpop, &hdpop))) {
                cur_bits = std::move(dbits);
            } else {
                DeviceColumn mask = eval_unit(input, u);
                if (!is_last && u.tier == 0) {
                    uint64_t cnt = 0ULL;
                    if (CountBoolTrueOnGpu(state, mask, cnt)) {
                        if (cnt == 0ULL) return make_empty();
                        if (cnt == n) { cur_mode = MODE_NONE; cur_surv = n; have_cur_surv = true; continue; }
                        if (should_subset(units[u_idx + 1u], cnt)) {
                            cur_ids.Allocate(SaturatingMulU64(cnt, sizeof(uint32_t)), state.device_id);
                            uint64_t sel = 0ULL;
                            CheckPrimStatus(papi.select_nonzero(mask.data.As<uint8_t>(), mask.has_nulls ? mask.valid_bits.As<uint64_t>() : nullptr,
                                                                n, cur_ids.As<uint32_t>(), &sel, state.device_id),
                                            "CostOrderedConj:tier0_direct_select_nonzero");
                            state.RecordKernelLaunch(1ULL);
                            cur_surv = sel; have_cur_surv = true; avail_cached_ids = nullptr; cur_mode = MODE_ROW_IDS;
                            if (cur_surv == 0ULL) return make_empty();
                            continue;
                        }
                        cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id); state.RecordKernelLaunch(1ULL);
                        cur_mode = MODE_BITMASK; cur_surv = cnt; have_cur_surv = true; avail_cached_ids = nullptr; continue;
                    }
                }
                cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id); state.RecordKernelLaunch(1ULL);
            }
            cur_mode = MODE_BITMASK;
            if (!is_last && u.tier == 3 && u.sub_rank >= 1 && units[u_idx + 1u].has_compressed_varchar) {
                avail_cached_ids = nullptr; have_cur_surv = false; continue;
            }
            const int act = finish_bits(is_last, hdpop, dpop, true);
            if (act == 2) return make_empty();
            if (act == 1) break;
            continue;
        }

        if (cur_mode == MODE_BITMASK) {
            if (u.may_throw) {
                if (!have_cur_surv && CountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) have_cur_surv = true;
                if (have_cur_surv && cur_surv == 0ULL) return make_empty();
                if (have_cur_surv && cur_surv == n) {
                    DeviceColumn mask = eval_unit(input, u);
                    cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id); state.RecordKernelLaunch(1ULL);
                    const int act = finish_bits(is_last, false, 0ULL, true);
                    if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                }
                to_ids(); if (cur_surv == 0ULL) return make_empty();
                goto mode_row_ids_eval;
            }
            if (u.has_fused_str_ops &&
                EvalMaskedStringPredsDispatch(state, input.columns[u.str_slot], u.str_ops, &cur_bits, cur_bits, 1u)) {
                const int act = finish_bits(is_last, false, 0ULL, false);
                if (act == 2) return make_empty(); else if (act == 1) break; else continue;
            }
            if (u.has_bitmask_tree) {
                DeviceBuffer obits; uint64_t opop = 0ULL; bool hopop = false;
                if (EvalBitmaskFilterTreeDispatch(state, input, u.bitmask_tree, site, &cur_bits, obits, &opop, &hopop)) {
                    cur_bits = std::move(obits); const int act = finish_bits(is_last, hopop, opop, false);
                    if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                }
            }
            if (have_cur_surv && should_subset(u, cur_surv)) {
                to_ids(); if (cur_surv == 0ULL) return make_empty();
                if (eval_subset_ids(u)) { if (cur_surv == 0ULL) return make_empty(); continue; }
            } else {
                if (!u.touches_varchar) {
                    DeviceBuffer obits; uint64_t opop = 0ULL; bool hopop = false, fx_ok = false, fx_threw = false;
                    if (!RunCatchingOverflowOrConv([&]() {
                            fx_ok = pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(
                                state, input, u.preds, site, obits, &cur_bits, &opop, &hopop);
                            return true;
                        })) { fx_threw = true; }
                    if (fx_ok) {
                        cur_bits = std::move(obits);
                        const int act = finish_bits(is_last, hopop, opop, false);
                        if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                    }
                    if (fx_threw) { to_ids(); if (cur_surv == 0ULL) return make_empty(); goto mode_row_ids_eval; }
                }
                DeviceTable mi = ShareTable(input);
                mi.has_filter_bitmask = true; mi.filter_bitmask = cur_bits.Share();
                mi.has_filter_surviving_count = have_cur_surv; mi.filter_surviving_count = have_cur_surv ? cur_surv : 0ULL;
                if (avail_cached_ids && have_cur_surv) mi.filter_surviving_row_ids = avail_cached_ids->Share();
                else mi.filter_surviving_row_ids.Reset();
                DeviceColumn mask;
                if (RunCatchingOverflowOrConv([&]() { mask = eval_unit(mi, u); return true; })) {
                    cur_bits = PackAndIntersectBoolWithBitmaskOnGpu(state, mask, cur_bits);
                    const int act = finish_bits(is_last, false, 0ULL, false);
                    if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                }
                to_ids(); if (cur_surv == 0ULL) return make_empty();
            }
        }

    mode_row_ids_eval:
        if (!u.may_throw && u.has_compressed_varchar && !should_subset(u, cur_surv)) {
            DeviceColumn fm;
            if (RunCatchingOverflowOrConv([&]() { fm = eval_unit(input, u); return true; })) {
                DeviceColumn sm = GatherColumn(fm, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
                state.RecordKernelLaunch(1ULL); compact_sub(sm);
                if (cur_surv == 0ULL) return make_empty();
                continue;
            }
        }
        if (cur_surv == n) {
            DeviceColumn fm = eval_unit(input, u);
            DeviceColumn sm = GatherColumn(fm, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
            state.RecordKernelLaunch(1ULL); compact_sub(sm);
        } else if (!eval_subset_ids(u)) {
            eval_subset_ids_chunked(u);
        }
        if (cur_surv == 0ULL) return make_empty();
    }

    result.handled = true;
    if (cur_mode == MODE_NONE) { result.is_row_ids = result.has_surviving = true; result.surviving = n; }
    else if (cur_mode == MODE_ROW_IDS) { result.is_row_ids = result.has_surviving = true; result.surviving = cur_surv; result.d_row_ids = std::move(cur_ids); }
    else { result.is_row_ids = false; result.has_surviving = have_cur_surv; result.surviving = have_cur_surv ? cur_surv : n; result.bitmask = std::move(cur_bits); }
    return result;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
