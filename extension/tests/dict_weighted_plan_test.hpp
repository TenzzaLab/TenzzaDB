// SPDX-License-Identifier: Apache-2.0
// Strict -std=c++11 unit tests for pure-AST planner contracts in:
//   - planner/dict_peel_and_weighted_plan.{hpp,cpp} (Layer 1A + Layer 1B)
//   - planner/group_cap_plan.{hpp,cpp} (Bounded GroupCap)
#pragma once

#include "plan/exec_ir.hpp"
#include "planner/dict_peel_and_weighted_plan.hpp"
#include "planner/group_cap_plan.hpp"
#include "tenzza_agg_api.h"

#include "duckdb/common/enums/function_errors.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace dict_weighted_test_detail {

inline unique_ptr<BoundFunctionExpression> MakeScalarFn(
    const std::string &name, const LogicalType &ret_type,
    vector<unique_ptr<Expression>> &&children,
    FunctionStability stability = FunctionStability::CONSISTENT,
    FunctionErrors errors = FunctionErrors::CANNOT_ERROR) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < children.size(); ++i) {
        arg_types.push_back(children[i] ? children[i]->return_type : LogicalType::SQLNULL);
    }
    ScalarFunction sf(name, arg_types, ret_type, nullptr);
    sf.stability = stability;
    sf.errors = errors;
    return make_uniq<BoundFunctionExpression>(ret_type, sf, std::move(children), nullptr);
}

inline unique_ptr<BoundAggregateExpression> MakeAggFn(
    const std::string &name, const LogicalType &ret_type,
    vector<unique_ptr<Expression>> &&children, bool is_distinct = false,
    unique_ptr<Expression> filter = nullptr,
    FunctionErrors errors = FunctionErrors::CANNOT_ERROR) {
    vector<LogicalType> arg_types;
    for (size_t i = 0u; i < children.size(); ++i) {
        arg_types.push_back(children[i] ? children[i]->return_type : LogicalType::SQLNULL);
    }
    AggregateFunction af(name, arg_types, ret_type, nullptr, nullptr, nullptr, nullptr, nullptr,
                         FunctionNullHandling::DEFAULT_NULL_HANDLING);
    af.errors = errors;
    auto ba = make_uniq<BoundAggregateExpression>(
        af, std::move(children), std::move(filter), nullptr,
        is_distinct ? AggregateType::DISTINCT : AggregateType::NON_DISTINCT);
    ba->return_type = ret_type;
    return ba;
}

inline unique_ptr<Expression> MakeCastExpr(unique_ptr<Expression> child, const LogicalType &dst,
                                           bool try_cast = false) {
    return make_uniq<BoundCastExpression>(std::move(child), dst, BoundCastInfo(nullptr), try_cast);
}

inline shared_ptr<ExecNode> MakeBaseScan(idx_t tbl_idx, const vector<LogicalType> &types) {
    auto n = make_shared_ptr<ExecNode>();
    n->kind = ExecNodeKind::SEQ_SCAN;
    n->output_types = types;
    for (size_t i = 0u; i < types.size(); ++i) {
        n->output_bindings.push_back(ColumnBinding(tbl_idx, static_cast<idx_t>(i)));
    }
    return n;
}

inline shared_ptr<ExecNode> MakeSimpleAgg(const shared_ptr<ExecNode> &child,
                                          vector<unique_ptr<Expression>> &&groups,
                                          vector<unique_ptr<Expression>> &&aggs,
                                          idx_t g_tbl = 10u, idx_t a_tbl = 11u) {
    auto n = make_shared_ptr<ExecNode>();
    n->kind = ExecNodeKind::AGGREGATE;
    n->group_index = g_tbl;
    n->aggregate_index = a_tbl;
    for (size_t k = 0u; k < groups.size(); ++k) {
        n->output_types.push_back(groups[k]->return_type);
        n->output_bindings.push_back(ColumnBinding(g_tbl, static_cast<idx_t>(k)));
    }
    for (size_t a = 0u; a < aggs.size(); ++a) {
        n->output_types.push_back(aggs[a]->return_type);
        n->output_bindings.push_back(ColumnBinding(a_tbl, static_cast<idx_t>(a)));
    }
    n->groups = std::move(groups);
    n->expressions = std::move(aggs);
    if (child) n->children.push_back(child);
    return n;
}

inline ExecNode MakeLimitNode(const shared_ptr<ExecNode> &child, int64_t lim, int64_t off = 0LL) {
    ExecNode l;
    l.kind = ExecNodeKind::LIMIT;
    l.has_limit = true;
    l.limit_val = lim;
    l.has_offset = (off > 0LL);
    l.offset_val = off;
    if (child) {
        l.output_types = child->output_types;
        l.output_bindings = child->output_bindings;
        l.children.push_back(child);
    }
    return l;
}

} // namespace dict_weighted_test_detail

template <typename CheckFn>
inline void TestDictWeightedAndGroupCapPlans(CheckFn check_true) {
    using namespace dict_weighted_test_detail;
    auto chk = [&](bool cond, const std::string &msg, int line) { check_true(cond, msg, line); };
#define DW_CHK(cond, msg) chk((cond), (msg), __LINE__)

    // -----------------------------------------------------------------------
    // 1. Layer 1A: IsExprEligibleForDictPeel & CloneExprWithBoundRefRemap
    // -----------------------------------------------------------------------
    {
        vector<ColumnBinding> binds = {ColumnBinding(1u, 0u), ColumnBinding(1u, 1u), ColumnBinding(1u, 2u)};
        size_t slot = 99u;
        // Bare ref & constant rejected.
        auto bare = make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1u, 2u));
        DW_CHK(!IsExprEligibleForDictPeel(*bare, binds, 3u, slot), "DictPeel rejects bare column ref");
        auto cexpr = make_uniq<BoundConstantExpression>(Value("abc"));
        DW_CHK(!IsExprEligibleForDictPeel(*cexpr, binds, 3u, slot), "DictPeel rejects bare constant");

        // Non-trivial single-slot scalar/VARCHAR expression accepted.
        vector<unique_ptr<Expression>> ch1;
        ch1.push_back(make_uniq<BoundReferenceExpression>(LogicalType::VARCHAR, 2u));
        auto lower_e = MakeScalarFn("lower", LogicalType::VARCHAR, std::move(ch1));
        DW_CHK(IsExprEligibleForDictPeel(*lower_e, binds, 3u, slot) && slot == 2u,
               "DictPeel accepts lower(ref[2]) resolving to slot 2");

        // CloneExprWithBoundRefRemap remaps slot 2 -> 0.
        unique_ptr<Expression> remapped = CloneExprWithBoundRefRemap(*lower_e, 2u, 0u);
        DW_CHK(remapped && remapped->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
                   remapped->Cast<BoundFunctionExpression>().children[0]->Cast<BoundReferenceExpression>().index == 0u,
               "CloneExprWithBoundRefRemap remaps nested BoundReference 2 -> 0");

        // Multi-column expression rejected.
        vector<unique_ptr<Expression>> ch2;
        ch2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1u, 0u)));
        ch2.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1u, 1u)));
        auto cat_e = MakeScalarFn("concat", LogicalType::VARCHAR, std::move(ch2));
        DW_CHK(!IsExprEligibleForDictPeel(*cat_e, binds, 3u, slot), "DictPeel rejects 2-column expr");

        // Nested return type, volatile function, and non-binary collation rejected.
        vector<unique_ptr<Expression>> ch_list;
        ch_list.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1u, 0u)));
        auto list_e = MakeScalarFn("string_split", LogicalType::LIST(LogicalType::VARCHAR), std::move(ch_list));
        DW_CHK(!IsExprEligibleForDictPeel(*list_e, binds, 3u, slot), "DictPeel rejects nested LIST return");

        vector<unique_ptr<Expression>> ch_vol;
        ch_vol.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1u, 0u)));
        auto vol_e = MakeScalarFn("random", LogicalType::DOUBLE, std::move(ch_vol), FunctionStability::VOLATILE);
        DW_CHK(!IsExprEligibleForDictPeel(*vol_e, binds, 3u, slot), "DictPeel rejects volatile expr");

        vector<unique_ptr<Expression>> ch_nc;
        ch_nc.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR_COLLATION("NOCASE"), ColumnBinding(1u, 0u)));
        auto nc_e = MakeScalarFn("lower", LogicalType::VARCHAR_COLLATION("NOCASE"), std::move(ch_nc));
        DW_CHK(!IsExprEligibleForDictPeel(*nc_e, binds, 3u, slot), "DictPeel rejects non-binary collation");
    }

    // -----------------------------------------------------------------------
    // 2. Layer 1B: AnalyzeWeightedDomainAggPlan & BuildSyntheticWeightedAggNode
    // -----------------------------------------------------------------------
    {
        auto scan = MakeBaseScan(1u, {LogicalType::INTEGER, LogicalType::VARCHAR});
        auto proj = make_shared_ptr<ExecNode>();
        proj->kind = ExecNodeKind::PROJECTION;
        proj->children.push_back(scan);
        proj->expressions.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1u, 1u)));
        proj->output_types.push_back(LogicalType::VARCHAR);
        proj->output_bindings.push_back(ColumnBinding(2u, 0u));

        // 2a. Exact orig_arg_type preservation across SMALLINT, DECIMAL(4,2), DECIMAL(28,6) + COUNT(*)/SUM/AVG.
        vector<unique_ptr<Expression>> grps, aggs;
        grps.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2u, 0u)));
        auto mk_slen = [&]() {
            vector<unique_ptr<Expression>> a;
            a.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2u, 0u)));
            return MakeScalarFn("strlen", LogicalType::BIGINT, std::move(a));
        };
        aggs.push_back(MakeAggFn("count_star", LogicalType::BIGINT, {}));
        {
            vector<unique_ptr<Expression>> a;
            a.push_back(MakeCastExpr(mk_slen(), LogicalType::SMALLINT, true));
            aggs.push_back(MakeAggFn("avg", LogicalType::DOUBLE, std::move(a)));
        }
        {
            vector<unique_ptr<Expression>> a;
            a.push_back(MakeCastExpr(mk_slen(), LogicalType::DECIMAL(4, 2), true));
            aggs.push_back(MakeAggFn("avg", LogicalType::DOUBLE, std::move(a)));
        }
        {
            vector<unique_ptr<Expression>> a;
            a.push_back(MakeCastExpr(mk_slen(), LogicalType::DECIMAL(28, 6), true));
            aggs.push_back(MakeAggFn("sum", LogicalType::DECIMAL(38, 6), std::move(a)));
        }
        auto agg = MakeSimpleAgg(proj, std::move(grps), std::move(aggs));
        std::vector<const ExecNode *> peeled = {proj.get()};
        WeightedDomainAggPlan wp;
        DW_CHK(AnalyzeWeightedDomainAggPlan(*agg, peeled, *scan, wp), "WeightedPlan accepts peeled single VARCHAR with SMALLINT/DECIMAL(4,2)/DECIMAL(28,6)");
        DW_CHK(wp.single_base_slot == 1u && wp.all_decomposable && !wp.has_extended_aggs && wp.total_synth_aggs == 6u,
               "WeightedPlan tracks single_base_slot=1, all_decomposable=true, total_synth_aggs=6");
        DW_CHK(wp.items[1].kind == WeightedAggKind::AVG_EXACT && wp.items[1].orig_arg_type == LogicalType::SMALLINT &&
                   wp.items[1].widened_sum_type == LogicalType::HUGEINT,
               "AVG_EXACT preserves SMALLINT orig_arg_type");
        DW_CHK(wp.items[2].kind == WeightedAggKind::AVG_EXACT && wp.items[2].orig_arg_type == LogicalType::DECIMAL(4, 2) &&
                   wp.items[2].widened_sum_type == LogicalType::DECIMAL(38, 2),
               "AVG_EXACT preserves DECIMAL(4,2) orig_arg_type");
        DW_CHK(wp.items[3].kind == WeightedAggKind::SUM_EXACT && wp.items[3].orig_arg_type == LogicalType::DECIMAL(28, 6) &&
                   wp.items[3].widened_sum_type == LogicalType::DECIMAL(38, 6),
               "SUM_EXACT accepts DECIMAL(28,6) -> DECIMAL(38,6)");

        // 2b. Reject DECIMAL(p > 28), FLOAT, DOUBLE, HUGEINT, UHUGEINT.
        const LogicalType bad_types[] = {
            LogicalType::DECIMAL(29, 2), LogicalType::DECIMAL(30, 2),
            LogicalType::FLOAT, LogicalType::DOUBLE, LogicalType::HUGEINT, LogicalType::UHUGEINT};
        for (size_t i = 0u; i < sizeof(bad_types) / sizeof(bad_types[0]); ++i) {
            vector<unique_ptr<Expression>> bg, ba;
            vector<unique_ptr<Expression>> ch;
            ch.push_back(MakeCastExpr(mk_slen(), bad_types[i], true));
            ba.push_back(MakeAggFn("sum", bad_types[i].id() == LogicalTypeId::DOUBLE ? LogicalType::DOUBLE : LogicalType::HUGEINT, std::move(ch)));
            auto bagg = MakeSimpleAgg(proj, std::move(bg), std::move(ba));
            WeightedDomainAggPlan bwp;
            DW_CHK(!AnalyzeWeightedDomainAggPlan(*bagg, peeled, *scan, bwp),
                   "WeightedPlan declines SUM on " + bad_types[i].ToString());
        }

        // 2c. Non-decomposable & extended ops: COUNT(DISTINCT), any_value, bit_and, bit_or, MIN(INTERVAL), MAX(INTERVAL).
        {
            vector<unique_ptr<Expression>> eg, ea;
            eg.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2u, 0u)));
            {
                vector<unique_ptr<Expression>> c;
                c.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2u, 0u)));
                ea.push_back(MakeAggFn("count", LogicalType::BIGINT, std::move(c), true));
            }
            {
                vector<unique_ptr<Expression>> c;
                c.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2u, 0u)));
                ea.push_back(MakeAggFn("any_value", LogicalType::VARCHAR, std::move(c)));
            }
            {
                vector<unique_ptr<Expression>> c;
                c.push_back(mk_slen());
                ea.push_back(MakeAggFn("bit_and", LogicalType::BIGINT, std::move(c)));
            }
            {
                vector<unique_ptr<Expression>> c;
                c.push_back(mk_slen());
                ea.push_back(MakeAggFn("bit_or", LogicalType::BIGINT, std::move(c)));
            }
            {
                vector<unique_ptr<Expression>> c;
                c.push_back(MakeCastExpr(mk_slen(), LogicalType::INTERVAL, true));
                ea.push_back(MakeAggFn("min", LogicalType::INTERVAL, std::move(c)));
            }
            {
                vector<unique_ptr<Expression>> c;
                c.push_back(MakeCastExpr(mk_slen(), LogicalType::INTERVAL, true));
                ea.push_back(MakeAggFn("max", LogicalType::INTERVAL, std::move(c)));
            }
            auto eagg = MakeSimpleAgg(proj, std::move(eg), std::move(ea));
            WeightedDomainAggPlan ewp;
            DW_CHK(AnalyzeWeightedDomainAggPlan(*eagg, peeled, *scan, ewp), "WeightedPlan accepts extended/distinct ops");
            DW_CHK(!ewp.all_decomposable && ewp.has_extended_aggs && ewp.total_synth_aggs == 6u,
                   "Extended/distinct ops set all_decomposable=false and has_extended_aggs=true");
            ExecNode synth;
            BuildSyntheticWeightedAggNode(*eagg, ewp, proj->output_types, proj->output_bindings, synth);
            DW_CHK(synth.has_extended_aggs && synth.extended_agg_specs.size() == 6u &&
                       synth.phys_plan.agg_dispatch == AggDispatchKind::ExtendedOrGroupingSets,
                   "BuildSyntheticWeightedAggNode populates extended_agg_specs and ExtendedOrGroupingSets dispatch");
            DW_CHK(synth.children.size() == 1u && synth.children[0] &&
                       synth.children[0]->output_types.size() == proj->output_types.size() + 6u &&
                       synth.children[0]->output_bindings.size() == synth.children[0]->output_types.size(),
                   "BuildSyntheticWeightedAggNode attaches matching 1-element synthetic schema child");
            for (size_t s = 0u; s < synth.expressions.size(); ++s) {
                const auto &sba = synth.expressions[s]->Cast<BoundAggregateExpression>();
                DW_CHK(!sba.filter && sba.children.size() == 1u &&
                           sba.children[0]->GetExpressionClass() == ExpressionClass::BOUND_REF,
                       "Synthetic agg clears filter and binds BoundReference input");
            }
        }

        // 2d. total_synth_aggs > TENZZA_AGG_MAX_AGGS decline with 9 AVGs (18 > 16) vs 8 AVGs (16 <= 16).
        for (size_t n_avgs = 8u; n_avgs <= 9u; ++n_avgs) {
            vector<unique_ptr<Expression>> mg, ma;
            for (size_t i = 0u; i < n_avgs; ++i) {
                vector<unique_ptr<Expression>> c;
                c.push_back(mk_slen());
                ma.push_back(MakeAggFn("avg", LogicalType::DOUBLE, std::move(c)));
            }
            auto magg = MakeSimpleAgg(proj, std::move(mg), std::move(ma));
            WeightedDomainAggPlan mwp;
            const bool ok = AnalyzeWeightedDomainAggPlan(*magg, peeled, *scan, mwp);
            DW_CHK(ok == (n_avgs == 8u), "WeightedPlan accepts 8 AVGs (16 synth) and declines 9 AVGs (18 > 16)");
        }

        // 2e. FILTER throw-safety decline: throwing CAST(s AS INTEGER) under FILTER must decline;
        //     non-throwing STRLEN(s) under FILTER must accept.
        {
            auto mk_flt = [&]() {
                return make_uniq<BoundComparisonExpression>(
                    ExpressionType::COMPARE_NOTEQUAL,
                    make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2u, 0u)),
                    make_uniq<BoundConstantExpression>(Value("")));
            };
            vector<unique_ptr<Expression>> g1, a1;
            vector<unique_ptr<Expression>> c1;
            c1.push_back(MakeCastExpr(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2u, 0u)),
                                      LogicalType::INTEGER, false));
            a1.push_back(MakeAggFn("sum", LogicalType::HUGEINT, std::move(c1), false, mk_flt()));
            auto agg_throw = MakeSimpleAgg(proj, std::move(g1), std::move(a1));
            WeightedDomainAggPlan wp_throw;
            DW_CHK(!AnalyzeWeightedDomainAggPlan(*agg_throw, peeled, *scan, wp_throw),
                   "WeightedPlan declines throwing CAST arg under FILTER");

            vector<unique_ptr<Expression>> g2, a2;
            vector<unique_ptr<Expression>> c2;
            c2.push_back(mk_slen());
            a2.push_back(MakeAggFn("sum", LogicalType::HUGEINT, std::move(c2), false, mk_flt()));
            auto agg_safe = MakeSimpleAgg(proj, std::move(g2), std::move(a2));
            WeightedDomainAggPlan wp_safe;
            DW_CHK(AnalyzeWeightedDomainAggPlan(*agg_safe, peeled, *scan, wp_safe) && wp_safe.items[0].has_filter,
                   "WeightedPlan accepts non-throwing STRLEN arg under FILTER");
        }
    }

    // -----------------------------------------------------------------------
    // 3. GroupCap AST Contracts: PROJECTION-only peeling + key-type declines
    // -----------------------------------------------------------------------
    {
        auto scan = MakeBaseScan(1u, {LogicalType::INTEGER, LogicalType::VARCHAR});
        vector<unique_ptr<Expression>> g, a;
        g.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1u, 0u)));
        a.push_back(MakeAggFn("count_star", LogicalType::BIGINT, {}));
        auto agg = MakeSimpleAgg(scan, std::move(g), std::move(a));

        // Eligible LIMIT -> PROJECTION -> AGGREGATE
        auto p = make_shared_ptr<ExecNode>();
        p->kind = ExecNodeKind::PROJECTION;
        p->children.push_back(agg);
        p->expressions.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, agg->output_bindings[0]));
        p->expressions.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, agg->output_bindings[1]));
        p->output_types = agg->output_types;
        p->output_bindings = {ColumnBinding(20u, 0u), ColumnBinding(20u, 1u)};
        ExecNode lim_ok = MakeLimitNode(p, 10LL, 2LL);
        GroupCapPlan gcp;
        DW_CHK(AnalyzeGroupCapLimitPlan(lim_ok, gcp) && gcp.target == agg.get() &&
                   gcp.peeled_projs.size() == 1u && gcp.cap == 12ULL && !gcp.zero_agg_mode,
               "GroupCap accepts LIMIT -> PROJECTION -> AGGREGATE");

        ExecNode seed = BuildGroupCapSeedDistinctNode(*agg, false);
        DW_CHK(seed.kind == ExecNodeKind::AGGREGATE && seed.expressions.empty() && seed.groups.size() == 1u,
               "BuildGroupCapSeedDistinctNode emits 0-agg key-only node");
        ExecNode semi = BuildGroupCapSemiJoinNode(*agg, *scan, seed, false);
        DW_CHK(semi.kind == ExecNodeKind::COMPARISON_JOIN && semi.join_type == JoinType::SEMI &&
                   semi.join_conditions.size() == 1u &&
                   semi.join_conditions[0].comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM,
               "BuildGroupCapSemiJoinNode emits null-safe IS NOT DISTINCT FROM SEMI join");

        // Decline LIMIT -> FILTER (HAVING) -> AGGREGATE and LIMIT -> ORDER_BY -> AGGREGATE.
        auto flt = make_shared_ptr<ExecNode>();
        flt->kind = ExecNodeKind::FILTER;
        flt->children.push_back(agg);
        flt->output_types = agg->output_types;
        flt->output_bindings = agg->output_bindings;
        ExecNode lim_having = MakeLimitNode(flt, 10LL);
        DW_CHK(!AnalyzeGroupCapLimitPlan(lim_having, gcp), "GroupCap declines FILTER/HAVING between LIMIT and AGGREGATE");

        auto ord = make_shared_ptr<ExecNode>();
        ord->kind = ExecNodeKind::ORDER_BY;
        ord->children.push_back(agg);
        ord->output_types = agg->output_types;
        ord->output_bindings = agg->output_bindings;
        ExecNode lim_ord = MakeLimitNode(ord, 10LL);
        DW_CHK(!AnalyzeGroupCapLimitPlan(lim_ord, gcp), "GroupCap declines ORDER_BY between LIMIT and AGGREGATE");

        // Decline SQLNULL, BIT, TIME_TZ, nested LIST, and non-binary VARCHAR keys.
        const LogicalType bad_gtypes[] = {
            LogicalType::SQLNULL, LogicalType::BIT, LogicalType::TIME_TZ,
            LogicalType::LIST(LogicalType::INTEGER), LogicalType::VARCHAR_COLLATION("NOCASE")};
        for (size_t i = 0u; i < sizeof(bad_gtypes) / sizeof(bad_gtypes[0]); ++i) {
            auto bscan = MakeBaseScan(30u, {bad_gtypes[i]});
            vector<unique_ptr<Expression>> bg, ba;
            bg.push_back(make_uniq<BoundColumnRefExpression>(bad_gtypes[i], ColumnBinding(30u, 0u)));
            ba.push_back(MakeAggFn("count_star", LogicalType::BIGINT, {}));
            auto bagg = MakeSimpleAgg(bscan, std::move(bg), std::move(ba));
            ExecNode blim = MakeLimitNode(bagg, 10LL);
            DW_CHK(!AnalyzeGroupCapLimitPlan(blim, gcp),
                   "GroupCap declines unsupported key type " + bad_gtypes[i].ToString());
        }
    }

#undef DW_CHK
    std::cout << "[PASS] Layer 1A/1B dict-weighted & GroupCap AST unit tests" << std::endl;
}

} // namespace tenzza
} // namespace duckdb
