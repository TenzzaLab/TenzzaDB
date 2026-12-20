// SPDX-License-Identifier: Apache-2.0
// Lossless widening float-cast peeling across 1 or 2 stacked PROJECTION nodes
// below extended / grouping-sets aggregates (strict C++11 for DuckDB 1.3.0).
#pragma once

namespace duckdb {
namespace tqex {
namespace {

inline bool ResolveProjSlot(const TcrExecNode &proj, const Expression &e, size_t &slot_out) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = e.Cast<BoundReferenceExpression>().index;
        if (idx < proj.output_bindings.size()) { slot_out = idx; return true; }
    } else if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &ref = e.Cast<BoundColumnRefExpression>();
        if (ref.depth == 0u) {
            for (size_t s = 0u; s < proj.output_bindings.size(); ++s) {
                if (proj.output_bindings[s] == ref.binding) { slot_out = s; return true; }
            }
        }
    }
    return false;
}

inline void MarkProjRefsUnsafe(const TcrExecNode &proj, const Expression &e,
                               std::vector<uint8_t> &unsafe) {
    size_t s = 0u;
    if (ResolveProjSlot(proj, e, s)) unsafe[s] = 1u;
    ExpressionIterator::EnumerateChildren(e, [&](const Expression &c) {
        MarkProjRefsUnsafe(proj, c, unsafe);
    });
}

inline bool IsSafePeelProjectionNode(const TcrExecNode &proj) {
    const size_t ns = proj.expressions.size();
    if (proj.kind != TcrExecNodeKind::PROJECTION || proj.is_scalar_subquery_error_guard ||
        proj.children.size() != 1u || !proj.children[0] || ns == 0u ||
        ns != proj.output_bindings.size()) {
        return false;
    }
    for (size_t s = 0u; s < ns; ++s) {
        if (!proj.expressions[s]) return false;
        const Expression &pe = *proj.expressions[s];
        const ExpressionClass cls = pe.GetExpressionClass();
        if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe) ||
            (pe.return_type.id() == LogicalTypeId::VARCHAR &&
             cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF)) {
            return false;
        }
    }
    return true;
}

inline bool TryEvalPeeledProjInput(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   TcrDeviceTable &out) {
    if (node.has_grouping_sets || node.children.size() != 1u || !node.children[0]) return false;
    const TcrExecNode &proj = *node.children[0];
    if (!IsSafePeelProjectionNode(proj)) return false;
    const size_t ns = proj.expressions.size();

    // Support up to 2 stacked PROJECTIONs (e.g. DuckDB 1.3.0 integral key-compression
    // PROJECTION stacked over a CAST(narrow AS DOUBLE) PROJECTION).
    const TcrExecNode *inner_proj = nullptr;
    if (proj.children[0]->kind == TcrExecNodeKind::PROJECTION &&
        IsSafePeelProjectionNode(*proj.children[0])) {
        inner_proj = proj.children[0].get();
    }
    const size_t ns_inner = inner_proj ? inner_proj->expressions.size() : 0u;

    std::vector<uint8_t> top_has_cast(ns, 0u), cand(ns, 0u), used(ns, 0u), unsafe(ns, 0u);
    std::vector<int> top_to_inner(ns, -1);
    bool any_cand = false;
    for (size_t s = 0u; s < ns; ++s) {
        const Expression &pe = *proj.expressions[s];
        const Expression &unwrapped = PeelLosslessFloatCast(pe);
        if (&unwrapped != &pe) { top_has_cast[s] = 1u; cand[s] = 1u; any_cand = true; }
        if (inner_proj) {
            size_t inner_s = 0u;
            if (ResolveProjSlot(*inner_proj, unwrapped, inner_s)) {
                const Expression &ie = *inner_proj->expressions[inner_s];
                if (&PeelLosslessFloatCast(ie) != &ie) {
                    top_to_inner[s] = static_cast<int>(inner_s);
                    cand[s] = 1u;
                    any_cand = true;
                }
            }
        }
    }
    if (!any_cand) return false;

    for (size_t g = 0u; g < node.groups.size(); ++g) {
        if (node.groups[g]) MarkProjRefsUnsafe(proj, *node.groups[g], unsafe);
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        TqexGroupAggOpKind op = TQEX_GAGG_OP_COUNT_STAR;
        if (a < node.extended_agg_specs.size()) {
            op = node.extended_agg_specs[a].agg_op;
        } else {
            ExtendedAggItemDesc ci;
            if (!TryClassifyExtendedAggregate(ba, ci, true)) return false;
            op = ci.agg_op;
        }
        const bool biv = (op == TQEX_GAGG_OP_CORR || op == TQEX_GAGG_OP_COVAR_POP ||
                          op == TQEX_GAGG_OP_COVAR_SAMP);
        const bool p0 = biv || op == TQEX_GAGG_OP_VAR_SAMP || op == TQEX_GAGG_OP_VAR_POP ||
                        op == TQEX_GAGG_OP_STDDEV_SAMP || op == TQEX_GAGG_OP_STDDEV_POP ||
                        op == TQEX_GAGG_OP_QUANTILE_DISC ||
                        (op == TQEX_GAGG_OP_QUANTILE_CONT &&
                         ba.return_type.id() != LogicalTypeId::DECIMAL &&
                         ba.return_type.id() != LogicalTypeId::TIMESTAMP);
        for (size_t c = 0u; c < ba.children.size(); ++c) {
            if (!ba.children[c]) continue;
            size_t s = 0u;
            if (((c == 0u && p0) || (c == 1u && biv)) &&
                ResolveProjSlot(proj, PeelLosslessFloatCast(*ba.children[c]), s) && cand[s]) {
                used[s] = 1u;
            } else {
                MarkProjRefsUnsafe(proj, *ba.children[c], unsafe);
            }
        }
        if (ba.filter) MarkProjRefsUnsafe(proj, *ba.filter, unsafe);
    }

    std::vector<uint8_t> top_peel(ns, 0u);
    for (size_t s = 0u; s < ns; ++s) top_peel[s] = (cand[s] && used[s] && !unsafe[s]) ? 1u : 0u;

    std::vector<uint8_t> inner_peel(ns_inner, 0u);
    bool any_inner_peel = false;
    if (inner_proj) {
        std::vector<uint8_t> inner_used(ns_inner, 0u), inner_unsafe(ns_inner, 0u);
        for (size_t s = 0u; s < ns; ++s) {
            if (top_peel[s] && top_to_inner[s] >= 0) {
                inner_used[static_cast<size_t>(top_to_inner[s])] = 1u;
            } else {
                MarkProjRefsUnsafe(*inner_proj, *proj.expressions[s], inner_unsafe);
            }
        }
        for (size_t k = 0u; k < ns_inner; ++k) {
            inner_peel[k] = (inner_used[k] && !inner_unsafe[k]) ? 1u : 0u;
            any_inner_peel = any_inner_peel || (inner_peel[k] != 0u);
        }
        for (size_t s = 0u; s < ns; ++s) {
            if (top_peel[s] && !top_has_cast[s] &&
                (top_to_inner[s] < 0 || !inner_peel[static_cast<size_t>(top_to_inner[s])])) {
                top_peel[s] = 0u;
            }
        }
    }

    bool any_top_direct = false;
    for (size_t s = 0u; s < ns; ++s) {
        if (top_peel[s] && top_has_cast[s]) any_top_direct = true;
    }
    if (!any_inner_peel && !any_top_direct) return false;

    const TcrExecNode &base_node = any_inner_peel ? *inner_proj->children[0] : *proj.children[0];
    TcrDeviceTable base = ExecuteTcrExecNode(state, base_node);
    EnsureHostTableUploadedToGpu(state, base);
    for (int ep = 0; ep < 2; ++ep) {
        try {
            TcrDeviceTable mid;
            const TcrDeviceTable *top_in = &base;
            if (any_inner_peel) {
                mid.row_count = base.row_count;
                mid.device_id = state.device_id;
                mid.bindings = inner_proj->output_bindings;
                ShareInputFilterBitmask(base, mid);
                mid.columns.reserve(ns_inner);
                for (size_t k = 0u; k < ns_inner; ++k) {
                    const Expression &ie = (base.row_count > 0ULL && inner_peel[k])
                                               ? PeelLosslessFloatCast(*inner_proj->expressions[k])
                                               : *inner_proj->expressions[k];
                    mid.columns.push_back(
                        EvaluateExprOnGpu(state, base, ie, ExprLoweringSite::PROJECTION));
                }
                top_in = &mid;
            }
            out = TcrDeviceTable();
            out.row_count = top_in->row_count;
            out.device_id = state.device_id;
            out.bindings = proj.output_bindings;
            ShareInputFilterBitmask(*top_in, out);
            out.columns.reserve(ns);
            for (size_t s = 0u; s < ns; ++s) {
                if (any_inner_peel && top_in->row_count > 0ULL && top_peel[s] &&
                    top_to_inner[s] >= 0 && inner_peel[static_cast<size_t>(top_to_inner[s])]) {
                    out.columns.push_back(
                        ShareTcrColumn(mid.columns[static_cast<size_t>(top_to_inner[s])]));
                } else {
                    const Expression &pe = (top_in->row_count > 0ULL && top_peel[s] && top_has_cast[s])
                                               ? PeelLosslessFloatCast(*proj.expressions[s])
                                               : *proj.expressions[s];
                    out.columns.push_back(
                        EvaluateExprOnGpu(state, *top_in, pe, ExprLoweringSite::PROJECTION));
                }
            }
            return true;
        } catch (const OutOfRangeException &) {
            if (ep == 0 && base.has_filter_bitmask) { EnsureCompactedOnGpu(base, state.device_id); continue; }
            throw;
        } catch (const ConversionException &) {
            if (ep == 0 && base.has_filter_bitmask) { EnsureCompactedOnGpu(base, state.device_id); continue; }
            throw;
        }
    }
    return false;
}

} // namespace
} // namespace tqex
} // namespace duckdb
