// SPDX-License-Identifier: Apache-2.0
// Standalone strict -std=c++11 unit tests for ExprProgramLowerer, mandatory binary
// collation fail-closed guard, OutOfRangeException status mapping, and S1..S5 / E1..E4
// KernelRegistry + lazy dlsym bridge.

#include "plan/dynamic_scalar_specs.hpp"
#include "plan/exec_ir.hpp"
#include "plan/expr_exec_plan.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_compiler/expr_compiler.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/gpu_post_optimizer.hpp"
#include "planner/kernel_registry.hpp"
#include "planner/pipeline_builder/pipeline_builder.hpp"
#include "dict_weighted_plan_test.hpp"
#include "try_plan_compiler_test.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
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
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/planner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void CheckTrue(bool cond, const std::string &msg, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << msg << std::endl;
        ++g_failures;
    }
}

#define CHECK_TRUE(cond, msg) CheckTrue((cond), (msg), __LINE__)

struct ScopedEnvVar {
    std::string name;
    bool had_prev;
    std::string prev_val;

    ScopedEnvVar(const char *name_p, const char *new_val)
        : name(name_p), had_prev(false) {
        const char *old = std::getenv(name.c_str());
        if (old != nullptr) {
            had_prev = true;
            prev_val = old;
        }
        SetRaw(new_val);
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            SetRaw(prev_val.c_str());
        } else {
            SetRaw(nullptr);
        }
    }

    void SetRaw(const char *val) {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val == nullptr) {
            ::unsetenv(name.c_str());
        } else {
            ::setenv(name.c_str(), val, 1);
        }
#endif
    }
};

duckdb::unique_ptr<duckdb::LogicalOperator> PlanSql(duckdb::Connection &con,
                                                    const std::string &sql,
                                                    bool run_optimizer) {
    duckdb::Parser parser;
    parser.ParseQuery(sql);
    CHECK_TRUE(!parser.statements.empty(), "Parser produced statement for: " + sql);
    duckdb::Planner planner(*con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    duckdb::unique_ptr<duckdb::LogicalOperator> plan = std::move(planner.plan);
    if (run_optimizer && plan) {
        duckdb::Optimizer optimizer(*planner.binder, *con.context);
        plan = optimizer.Optimize(std::move(plan));
    }
    if (plan) {
        plan->ResolveOperatorTypes();
    }
    return plan;
}

const duckdb::LogicalOperator *FindFirstOp(const duckdb::LogicalOperator *op,
                                           duckdb::LogicalOperatorType target) {
    if (!op) {
        return nullptr;
    }
    if (op->type == target) {
        return op;
    }
    for (size_t i = 0; i < op->children.size(); ++i) {
        const duckdb::LogicalOperator *found = FindFirstOp(op->children[i].get(), target);
        if (found) {
            return found;
        }
    }
    return nullptr;
}

bool ProgramHasOpcode(const TenzzaExprProgramDesc &prog, TenzzaExprOp op) {
    for (uint16_t i = 0; i < prog.num_instructions; ++i) {
        if (static_cast<TenzzaExprOp>(prog.instructions[i].opcode) == op) {
            return true;
        }
    }
    return false;
}

bool ProgramHasFlagBit(const TenzzaExprProgramDesc &prog, uint8_t flag_bit) {
    for (uint16_t i = 0; i < prog.num_instructions; ++i) {
        if ((prog.instructions[i].flags & flag_bit) != 0u) {
            return true;
        }
    }
    return false;
}

void SeedTestSchema(duckdb::Connection &con) {
    auto res = con.Query(
        "CREATE TABLE t_records ("
        "  k_id BIGINT,"
        "  a BIGINT,"
        "  b BIGINT,"
        "  x DOUBLE,"
        "  y DOUBLE,"
        "  price DECIMAL(18,2),"
        "  disc DECIMAL(18,2),"
        "  amt38 DECIMAL(38,4),"
        "  d_day DATE,"
        "  t_ts TIMESTAMP,"
        "  label VARCHAR,"
        "  label_nc VARCHAR COLLATE NOCASE,"
        "  flag BOOLEAN"
        ");"
        "INSERT INTO t_records VALUES"
        "  (1, 20, 5, 10.0, 2.0, 100.50, 0.10, 12345678901234567890.1234,"
        "   DATE '2024-03-15', TIMESTAMP '2024-03-15 12:34:56', 'xa_b_yc', 'Alpha', TRUE),"
        "  (2, NULL, 7, -0.0, 0.0, 50.25, 0.05, 98765432109876543210.5678,"
        "   DATE '2025-07-04', TIMESTAMP '2025-07-04 08:15:30', 'pre_mid_suf', 'Beta', FALSE);"
        "CREATE TABLE t_dims (k_id BIGINT, cost BIGINT, tag VARCHAR);"
        "INSERT INTO t_dims VALUES (1, 5, 'ok'), (2, 10, 'hi');");
    CHECK_TRUE(!res->HasError(),
               "seed test schema: " + (res->HasError() ? res->GetError() : std::string("ok")));
}

// ============================================================================
// Test 1: Real DuckDB SQL Expressions Across WHERE, SELECT, AGG, HAVING, JOIN
// ============================================================================

void TestSqlExpressionLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    CHECK_TRUE(sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES,
               "TenzzaExprProgramDesc strictly fits <= 2048 bytes");

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedTestSchema(con);

    // 1a. WHERE predicate with AND/OR/NOT/IS NOT NULL/comparisons.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT k_id FROM t_records "
            "WHERE a > 10 AND (b <= 50 OR NOT flag) AND a IS NOT NULL AND label IS NOT NULL",
            false);
        const LogicalOperator *flt_op = FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_FILTER);
        CHECK_TRUE(flt_op != nullptr, "found LogicalFilter for WHERE clause");
        if (flt_op) {
            ExprLoweringOptions opts;
            opts.site = ExprLoweringSite::WHERE_FILTER;
            const LoweredExprProgram lowered =
                ExprProgramLowerer::LowerLogicalFilter(flt_op->Cast<LogicalFilter>(), opts);
            CHECK_TRUE(lowered.ok, "WHERE filter lowered cleanly: " + lowered.error);
            CHECK_TRUE(lowered.program.num_instructions > 0 &&
                           lowered.program.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS,
                       "WHERE program instruction count within <= 64");
            CHECK_TRUE(lowered.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS,
                       "WHERE program fits E3 register budget (<= 16)");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TENZZA_EOP_AND), "WHERE emits AND");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TENZZA_EOP_OR), "WHERE emits OR");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TENZZA_EOP_NOT), "WHERE emits NOT");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TENZZA_EOP_IS_NOT_NULL),
                       "WHERE emits IS_NOT_NULL");
            CHECK_TRUE(lowered.program.collation_is_non_binary == 0u,
                       "binary collation flag is 0");
        }
    }
    con.Rollback();

    // 1b. CASE WHEN, COALESCE, NULLIF, //, %, unary -, abs, float /.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  CASE WHEN a > 0 THEN a + b ELSE -a END, "
            "  COALESCE(a, b, 0), "
            "  NULLIF(a, 1), "
            "  a // 3, "
            "  a % 3, "
            "  abs(a), "
            "  x / y "
            "FROM t_records",
            false);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for scalar ops");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            CHECK_TRUE(proj.expressions.size() == 7u, "expected 7 projection expressions");

            const TenzzaExprOp expected_ops[7] = {
                TENZZA_EOP_CASE_WHEN, TENZZA_EOP_COALESCE, TENZZA_EOP_NULLIF,
                TENZZA_EOP_INT_DIV,   TENZZA_EOP_MOD,      TENZZA_EOP_ABS,
                TENZZA_EOP_DIVIDE,
            };
            for (size_t i = 0; i < 7u; ++i) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                CHECK_TRUE(lp.ok, "expr[" + std::to_string(i) + "] lowered: " + lp.error);
                CHECK_TRUE(ProgramHasOpcode(lp.program, expected_ops[i]),
                           "expr[" + std::to_string(i) + "] emitted expected opcode");
                CHECK_TRUE(lp.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS,
                           "expr[" + std::to_string(i) + "] fits <= 16 live regs");
            }
            const LoweredExprProgram case_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[0]);
            CHECK_TRUE(ProgramHasOpcode(case_lp.program, TENZZA_EOP_NEG),
                       "CASE ELSE branch emitted unary NEG");
            CHECK_TRUE(ProgramHasFlagBit(case_lp.program,
                                         static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)),
                       "integer arithmetic marks checked-overflow flag");
        }
    }
    con.Rollback();

    // 1c. DECIMAL(18,2) vs DECIMAL(38,4) (INT128 -> E4_MICROTILE).
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT price + disc, price * disc, amt38 + amt38, amt38 - amt38 FROM t_records",
            false);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for DECIMAL ops");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            const LoweredExprProgram d18_add =
                ExprProgramLowerer::LowerExpression(*proj.expressions[0]);
            const LoweredExprProgram d18_mul =
                ExprProgramLowerer::LowerExpression(*proj.expressions[1]);
            const LoweredExprProgram d38_add =
                ExprProgramLowerer::LowerExpression(*proj.expressions[2]);
            const LoweredExprProgram d38_sub =
                ExprProgramLowerer::LowerExpression(*proj.expressions[3]);

            CHECK_TRUE(d18_add.ok && ProgramHasOpcode(d18_add.program, TENZZA_EOP_DECIMAL_ADD) &&
                           !d18_add.uses_int128,
                       "DECIMAL(18,2) + emits DECIMAL_ADD without INT128");
            CHECK_TRUE(d18_mul.ok && ProgramHasOpcode(d18_mul.program, TENZZA_EOP_DECIMAL_MULTIPLY),
                       "DECIMAL(18,2) * emits DECIMAL_MULTIPLY");
            CHECK_TRUE(d38_add.ok && ProgramHasOpcode(d38_add.program, TENZZA_EOP_DECIMAL128_ADD) &&
                           d38_add.uses_int128 &&
                           (d38_add.program.flags & TENZZA_EXPR_PROG_FLAG_USES_INT128) != 0u &&
                           d38_add.recommended_expr_variant == TENZZA_EXPR_VARIANT_E4_MICROTILE,
                       "DECIMAL(38,4) + emits DECIMAL128_ADD and recommends E4_MICROTILE");
            CHECK_TRUE(d38_sub.ok && ProgramHasOpcode(d38_sub.program, TENZZA_EOP_DECIMAL128_SUB) &&
                           d38_sub.recommended_expr_variant == TENZZA_EXPR_VARIANT_E4_MICROTILE,
                       "DECIMAL(38,4) - emits DECIMAL128_SUB and recommends E4_MICROTILE");
        }
    }
    con.Rollback();

    // 1d. Multi-% LIKE, NOT LIKE, '_' wildcards, prefix/suffix/contains, STRLEN, LENGTH, SUBSTRING.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  label LIKE '%a%b%c%', "
            "  label NOT LIKE 'pre%suf', "
            "  label LIKE 'a_b%c_d', "
            "  STRLEN(label), "
            "  LENGTH(label), "
            "  SUBSTRING(label, 2, 4), "
            "  SUBSTR(label, 3) "
            "FROM t_records",
            false);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for string ops");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();

            ExprLoweringOptions comp_opts;
            comp_opts.is_compressed_storage = true;
            const LoweredExprProgram multi_like =
                ExprProgramLowerer::LowerExpression(*proj.expressions[0], comp_opts);
            CHECK_TRUE(multi_like.ok && multi_like.string_ops.size() == 1u,
                       "multi-% LIKE lowered with 1 extracted LoweredStringOp");
            if (multi_like.string_ops.size() == 1u) {
                const LoweredStringOp &op = multi_like.string_ops[0];
                const TenzzaLikePatternDesc desc = op.BuildLikeDesc();
                CHECK_TRUE(op.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT &&
                               desc.num_segments == 3u && desc.anchored_start == 0u &&
                               desc.anchored_end == 0u && desc.negated == 0u &&
                               desc.collation_is_non_binary == 0u &&
                               desc.total_pattern_bytes == 3u,
                           "multi-% LIKE '%a%b%c%' parsed into 3 unanchored segments");
                CHECK_TRUE(op.recommended_variant == TENZZA_STR_VARIANT_S1_COMPRESSED,
                           "compressed LIKE recommends S1_COMPRESSED");
            }

            const LoweredExprProgram not_like =
                ExprProgramLowerer::LowerExpression(*proj.expressions[1]);
            CHECK_TRUE(not_like.ok && not_like.string_ops.size() == 1u &&
                           not_like.string_ops[0].like_desc.negated == 1u &&
                           not_like.string_ops[0].like_desc.anchored_start == 1u &&
                           not_like.string_ops[0].like_desc.anchored_end == 1u &&
                           not_like.string_ops[0].like_desc.num_segments == 2u,
                       "NOT LIKE 'pre%suf' parsed as negated anchored 2-segment pattern");

            const LoweredExprProgram wild_like =
                ExprProgramLowerer::LowerExpression(*proj.expressions[2]);
            CHECK_TRUE(wild_like.ok && wild_like.string_ops.size() == 1u &&
                           wild_like.string_ops[0].has_wildcard &&
                           wild_like.string_ops[0].BuildLikeDesc().wildcard_mask != nullptr &&
                           wild_like.string_ops[0].BuildLikeDesc().wildcard_mask[1] == 1u,
                       "LIKE 'a_b%c_d' parsed with '_' wildcard_mask");

            const LoweredExprProgram strlen_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[3]);
            CHECK_TRUE(strlen_lp.ok && strlen_lp.string_ops.size() == 1u &&
                           strlen_lp.string_ops[0].op_kind == TENZZA_STR_OP_STRLEN_BYTES,
                       "STRLEN lowered to TENZZA_STR_OP_STRLEN_BYTES");

            const LoweredExprProgram len_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[4]);
            CHECK_TRUE(len_lp.ok && len_lp.string_ops.size() == 1u &&
                           len_lp.string_ops[0].op_kind == TENZZA_STR_OP_LENGTH_UTF8,
                       "LENGTH lowered to TENZZA_STR_OP_LENGTH_UTF8");

            const LoweredExprProgram sub3 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[5]);
            CHECK_TRUE(sub3.ok && ProgramHasOpcode(sub3.program, TENZZA_EOP_STRING_SUBSTR) &&
                           sub3.produces_varchar &&
                           (sub3.program.flags & TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u &&
                           sub3.recommended_expr_variant == TENZZA_EXPR_VARIANT_E4_MICROTILE &&
                           sub3.string_ops.size() == 1u && sub3.string_ops[0].has_slice_desc &&
                           sub3.string_ops[0].slice_desc.start_pos == 2 &&
                           sub3.string_ops[0].slice_desc.slice_len == 4 &&
                           sub3.string_ops[0].slice_desc.is_utf8 == 1u,
                       "SUBSTRING(label, 2, 4) lowered with TenzzaStringSliceDesc & E4_MICROTILE");

            const LoweredExprProgram sub2 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[6]);
            CHECK_TRUE(sub2.ok && sub2.string_ops.size() == 1u &&
                           sub2.string_ops[0].slice_desc.start_pos == 3 &&
                           sub2.string_ops[0].slice_desc.slice_len == -1,
                       "SUBSTR(label, 3) lowered with slice_len = -1");
        }
    }
    con.Rollback();

    // 1e. Optimized prefix/suffix/contains and Temporal EXTRACT(YEAR/MINUTE) / DATE_TRUNC('minute').
    for (int opt_mode = 0; opt_mode < 2; ++opt_mode) {
        const bool optimize = (opt_mode == 1);
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  label LIKE 'pre%', "
            "  label LIKE '%suf', "
            "  label LIKE '%mid%', "
            "  EXTRACT(YEAR FROM d_day), "
            "  EXTRACT(MINUTE FROM t_ts), "
            "  DATE_TRUNC('minute', t_ts) "
            "FROM t_records",
            optimize);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for temporal/string opt=" +
                                           std::to_string(opt_mode));
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            const LoweredExprProgram p_pre = ExprProgramLowerer::LowerExpression(*proj.expressions[0]);
            const LoweredExprProgram p_suf = ExprProgramLowerer::LowerExpression(*proj.expressions[1]);
            const LoweredExprProgram p_con = ExprProgramLowerer::LowerExpression(*proj.expressions[2]);
            const LoweredExprProgram p_yr = ExprProgramLowerer::LowerExpression(*proj.expressions[3]);
            const LoweredExprProgram p_min = ExprProgramLowerer::LowerExpression(*proj.expressions[4]);
            const LoweredExprProgram p_tr = ExprProgramLowerer::LowerExpression(*proj.expressions[5]);

            CHECK_TRUE(p_pre.ok && p_pre.string_ops.size() == 1u &&
                           p_pre.string_ops[0].op_kind == TENZZA_STR_OP_PREFIX,
                       "prefix lowered cleanly");
            CHECK_TRUE(p_suf.ok && p_suf.string_ops.size() == 1u &&
                           p_suf.string_ops[0].op_kind == TENZZA_STR_OP_SUFFIX,
                       "suffix lowered cleanly");
            CHECK_TRUE(p_con.ok && p_con.string_ops.size() == 1u &&
                           p_con.string_ops[0].op_kind == TENZZA_STR_OP_CONTAINS,
                       "contains lowered cleanly");
            CHECK_TRUE(p_yr.ok && ProgramHasOpcode(p_yr.program, TENZZA_EOP_EXTRACT_YEAR) &&
                           p_yr.recommended_expr_variant == TENZZA_EXPR_VARIANT_E2_TILELANG_AOT,
                       "EXTRACT(YEAR FROM d_day) lowered & recommends E2_TILELANG_AOT");
            CHECK_TRUE(p_min.ok && ProgramHasOpcode(p_min.program, TENZZA_EOP_EXTRACT_MINUTE),
                       "EXTRACT(MINUTE FROM t_ts) lowered");
            CHECK_TRUE(p_tr.ok && ProgramHasOpcode(p_tr.program, TENZZA_EOP_DATE_TRUNC_MINUTE) &&
                           p_tr.recommended_expr_variant == TENZZA_EXPR_VARIANT_E2_TILELANG_AOT,
                       "DATE_TRUNC('minute', t_ts) lowered & recommends E2_TILELANG_AOT");
        }
        con.Rollback();
    }

    // 1f. GROUP BY, Agg Input, Agg FILTER, HAVING, and Join residual predicates.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> agg_plan = PlanSql(
            con,
            "SELECT EXTRACT(YEAR FROM d_day) AS yr, "
            "  SUM(CASE WHEN label LIKE '%a%b%' THEN price * (CAST(1.00 AS DECIMAL(18,2)) - disc) "
            "      ELSE CAST(0.0000 AS DECIMAL(18,4)) END) FILTER (WHERE a > 0) AS rev "
            "FROM t_records "
            "GROUP BY EXTRACT(YEAR FROM d_day) "
            "HAVING SUM(a) > 5",
            false);
        const LogicalOperator *agg_op =
            FindFirstOp(agg_plan.get(), LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
        const LogicalOperator *having_op =
            FindFirstOp(agg_plan.get(), LogicalOperatorType::LOGICAL_FILTER);
        CHECK_TRUE(agg_op != nullptr, "found LogicalAggregate");
        CHECK_TRUE(having_op != nullptr, "found HAVING LogicalFilter");
        if (agg_op) {
            const std::vector<LoweredExprProgram> agg_progs =
                ExprProgramLowerer::LowerAggregateExpressions(
                    agg_op->Cast<LogicalAggregate>());
            // Expect >= 3 programs: GROUP BY key, SUM(CASE...) input, FILTER (WHERE a > 0), SUM(a) input.
            CHECK_TRUE(agg_progs.size() >= 3u, "lowered GROUP BY + Agg Input + Agg FILTER");
            bool saw_group = false;
            bool saw_agg_input_with_like = false;
            bool saw_agg_filter = false;
            for (size_t i = 0; i < agg_progs.size(); ++i) {
                CHECK_TRUE(agg_progs[i].ok, "agg sub-expr[" + std::to_string(i) + "] lowered: " +
                                                agg_progs[i].error);
                if (agg_progs[i].site == ExprLoweringSite::GROUP_BY_KEY) {
                    saw_group = true;
                }
                if (agg_progs[i].site == ExprLoweringSite::AGG_INPUT &&
                    !agg_progs[i].string_ops.empty() &&
                    ProgramHasOpcode(agg_progs[i].program, TENZZA_EOP_CASE_WHEN)) {
                    saw_agg_input_with_like = true;
                }
                if (agg_progs[i].site == ExprLoweringSite::AGG_FILTER) {
                    saw_agg_filter = true;
                }
            }
            CHECK_TRUE(saw_group && saw_agg_input_with_like && saw_agg_filter,
                       "lowered GROUP BY, hybrid CASE+LIKE Agg Input, and Agg FILTER");
        }
        if (having_op) {
            ExprLoweringOptions hopts;
            hopts.site = ExprLoweringSite::HAVING_FILTER;
            const LoweredExprProgram hp =
                ExprProgramLowerer::LowerLogicalFilter(having_op->Cast<LogicalFilter>(), hopts);
            CHECK_TRUE(hp.ok && hp.site == ExprLoweringSite::HAVING_FILTER,
                       "HAVING predicate lowered cleanly");
        }
    }
    con.Rollback();

    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> join_plan = PlanSql(
            con,
            "SELECT r.k_id FROM t_records r INNER JOIN t_dims d "
            "ON r.k_id = d.k_id AND r.a > d.cost + 10",
            false);
        const LogicalOperator *join_op =
            FindFirstOp(join_plan.get(), LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
        CHECK_TRUE(join_op != nullptr, "found LogicalComparisonJoin");
        if (join_op) {
            const LoweredExprProgram jr =
                ExprProgramLowerer::LowerJoinResidual(join_op->Cast<LogicalComparisonJoin>());
            CHECK_TRUE(jr.ok && jr.site == ExprLoweringSite::JOIN_RESIDUAL &&
                           ProgramHasOpcode(jr.program, TENZZA_EOP_GREATER_THAN),
                       "Join residual predicate lowered cleanly");
        }
    }
    con.Rollback();

    std::cout << "[PASS] Real DuckDB SQL binding & compact <2 KB lowering" << std::endl;
}

// ============================================================================
// Test 2: Mandatory Binary Collation Guard (Strict Fail-Closed)
// ============================================================================

void TestMandatoryCollationGuard() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedTestSchema(con);

    const char *collation_where_queries[4] = {
        "SELECT k_id FROM t_records WHERE label COLLATE NOCASE LIKE '%abc%'",
        "SELECT k_id FROM t_records WHERE label COLLATE NOCASE = 'abc'",
        "SELECT k_id FROM t_records WHERE label COLLATE NOACCENT = 'cafe'",
        "SELECT k_id FROM t_records WHERE label_nc LIKE '%abc%'",
    };

    for (size_t q = 0; q < 4u; ++q) {
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(con, collation_where_queries[q], false);
        const LogicalOperator *flt_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_FILTER);
        CHECK_TRUE(flt_op != nullptr,
                   std::string("found LogicalFilter for collation query ") + std::to_string(q));
        if (flt_op) {
            const LoweredExprProgram lp =
                ExprProgramLowerer::LowerLogicalFilter(flt_op->Cast<LogicalFilter>());
            CHECK_TRUE(!lp.ok,
                       std::string("non-binary collation query ") + std::to_string(q) +
                           " MUST fail closed");
            CHECK_TRUE(lp.fail_code == static_cast<int32_t>(TENZZA_STRING_ERR_NON_BINARY_COLLATION),
                       std::string("collation query ") + std::to_string(q) +
                           " fail_code == TENZZA_STRING_ERR_NON_BINARY_COLLATION (got " +
                           std::to_string(lp.fail_code) + ")");
            CHECK_TRUE(lp.program.collation_is_non_binary == 1u,
                       std::string("collation query ") + std::to_string(q) +
                           " sets collation_is_non_binary = 1");
        }
        con.Rollback();
    }

    // Collation guard on string slices & length functions over a COLLATE NOCASE column.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT SUBSTRING(label_nc, 2, 4), STRLEN(label_nc), LENGTH(label_nc) FROM t_records",
            false);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for collated string funcs");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            for (size_t i = 0; i < proj.expressions.size(); ++i) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                CHECK_TRUE(!lp.ok &&
                               lp.fail_code ==
                                   static_cast<int32_t>(TENZZA_STRING_ERR_NON_BINARY_COLLATION) &&
                               lp.program.collation_is_non_binary == 1u,
                           "collated string op[" + std::to_string(i) + "] fails closed");
            }
        }
    }
    con.Rollback();

    // Direct ParseLikePattern collation guard.
    {
        LoweredStringOp op;
        int32_t fail_code = 0;
        std::string err;
        const bool ok = ExprProgramLowerer::ParseLikePattern(
            "%abc%", false, true, op, fail_code, err);
        CHECK_TRUE(!ok && fail_code == static_cast<int32_t>(TENZZA_STRING_ERR_NON_BINARY_COLLATION) &&
                       op.like_desc.collation_is_non_binary == 1u,
                   "ParseLikePattern rejects non-binary collation");
    }

    std::cout << "[PASS] Mandatory binary collation fail-closed guard" << std::endl;
}

// ============================================================================
// Test 3: Overflow & Collation Status -> DuckDB Exception Mapping
// ============================================================================

void TestExceptionMapping() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    bool threw_ok = false;
    try {
        MapExprEngineStatusToDuckDBException(TENZZA_EXPR_OK, "noop");
    } catch (...) {
        threw_ok = true;
    }
    CHECK_TRUE(!threw_ok, "TENZZA_EXPR_OK must not throw");

    bool caught_out_of_range = false;
    try {
        MapExprEngineStatusToDuckDBException(TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE, "int64_add");
    } catch (const OutOfRangeException &) {
        caught_out_of_range = true;
    } catch (...) {
        caught_out_of_range = false;
    }
    CHECK_TRUE(caught_out_of_range,
               "TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE maps to duckdb::OutOfRangeException");

    bool caught_expr_coll = false;
    try {
        MapExprEngineStatusToDuckDBException(TENZZA_EXPR_ERR_NON_BINARY_COLLATION, "coll_expr");
    } catch (const NotImplementedException &) {
        caught_expr_coll = true;
    } catch (...) {
        caught_expr_coll = false;
    }
    CHECK_TRUE(caught_expr_coll,
               "TENZZA_EXPR_ERR_NON_BINARY_COLLATION maps to fail-closed NotImplementedException");

    bool caught_str_coll = false;
    try {
        MapStringEngineStatusToDuckDBException(TENZZA_STRING_ERR_NON_BINARY_COLLATION, "coll_str");
    } catch (const NotImplementedException &) {
        caught_str_coll = true;
    } catch (...) {
        caught_str_coll = false;
    }
    CHECK_TRUE(caught_str_coll,
               "TENZZA_STRING_ERR_NON_BINARY_COLLATION maps to fail-closed NotImplementedException");

    std::cout << "[PASS] Overflow & collation exception mapping" << std::endl;
}

// ============================================================================
// Test 4: Variant Recommendations, Wide DAG (>16 live regs), & Program Limits
// ============================================================================

void TestVariantHintsAndProgramLimits() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    // Wide DAG: 20-arg COALESCE over 20 distinct columns -> >16 live registers?
    // Actually COALESCE folds left-to-right; to force >16 simultaneously live registers,
    // construct a right-heavy balanced/deep tree or check RecommendExprVariant directly
    // PLUS a 70-arg COALESCE that exceeds TENZZA_EXPR_MAX_INSTRUCTIONS (64).
    {
        // Program exceeding 64 instructions fails closed with TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE.
        unique_ptr<BoundOperatorExpression> huge_coalesce =
            make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_COALESCE,
                                               LogicalType::BIGINT);
        for (idx_t i = 0; i < 40; ++i) {
            huge_coalesce->children.push_back(
                make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(0, i)));
        }
        const LoweredExprProgram too_big = ExprProgramLowerer::LowerExpression(*huge_coalesce);
        CHECK_TRUE(!too_big.ok &&
                       too_big.fail_code == static_cast<int32_t>(TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE),
                   ">64 instruction program fails closed with TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE");
    }

    // Explicit variant recommendation checks across E1..E4 and S1..S5.
    {
        TenzzaExprProgramDesc wide_prog;
        std::memset(&wide_prog, 0, sizeof(wide_prog));
        wide_prog.max_live_regs = 20u;
        ExprLoweringOptions opts;
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(wide_prog, opts, false, false) ==
                       TENZZA_EXPR_VARIANT_E4_MICROTILE,
                   "max_live_regs > 16 recommends E4_MICROTILE");

        TenzzaExprProgramDesc affine_prog;
        std::memset(&affine_prog, 0, sizeof(affine_prog));
        affine_prog.max_live_regs = 4u;
        opts.is_compressed_storage = true;
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(affine_prog, opts, true, false) ==
                       TENZZA_EXPR_VARIANT_E1_LIFT,
                   "compressed pure affine recommends E1_LIFT");

        opts.is_compressed_storage = false;
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(affine_prog, opts, false, true) ==
                       TENZZA_EXPR_VARIANT_E2_TILELANG_AOT,
                   "AOT template recommends E2_TILELANG_AOT");
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(affine_prog, opts, false, false) ==
                       TENZZA_EXPR_VARIANT_E3_BYTECODE_VM,
                   "general <=16-reg expr recommends E3_BYTECODE_VM");

        LoweredStringOp sop;
        ExprLoweringOptions sopts;
        sop.op_kind = TENZZA_STR_OP_CONTAINS;
        sopts.is_compressed_storage = true;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TENZZA_STR_VARIANT_S1_COMPRESSED,
                   "compressed CONTAINS recommends S1_COMPRESSED");
        sopts.is_compressed_storage = false;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TENZZA_STR_VARIANT_S2_FLAT,
                   "flat CONTAINS recommends S2_FLAT");
        sop.op_kind = TENZZA_STR_OP_RADIX257_KEY;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TENZZA_STR_VARIANT_S3_RADIX257,
                   "RADIX257_KEY recommends S3_RADIX257");
        sop.op_kind = TENZZA_STR_OP_CONTAINS;
        sopts.has_lex_dictionary = true;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TENZZA_STR_VARIANT_S4_LEX_DICT_LUT,
                   "lex dict recommends S4_LEX_DICT_LUT");
        sop.op_kind = TENZZA_STR_OP_BLOOM_TOPK_GROUP;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TENZZA_STR_VARIANT_S5_BLOOM_TOPK,
                   "BLOOM_TOPK_GROUP recommends S5_BLOOM_TOPK");
    }

    std::cout << "[PASS] Variant hints & program limits" << std::endl;
}

// ============================================================================
// Test 5: S1..S5 & E1..E4 KernelRegistry Wiring + Lazy dlsym Bridge
// ============================================================================

void TestRegistryWiringAndLazyBridge() {
    using namespace duckdb::tenzza;

    // Idempotent registration preserves RegisteredClassCount() == 10 <= 10.
    RegisterStringExprEngineVariants();
    RegisterStringExprEngineVariants();

    KernelRegistry &reg = KernelRegistry::Instance();
    CHECK_TRUE(reg.RegisteredClassCount() == 10u &&
                   reg.RegisteredClassCount() <= static_cast<size_t>(TENZZA_LOGICAL_OP_CLASS_COUNT),
               "RegisteredClassCount() == 10 <= 10");

    const char *str_variants[5] = {
        "str.s1_compressed",
        "str.s2_flat",
        "str.s3_radix257",
        "str.s4_lex_dict_lut",
        "str.s5_bloom_topk",
    };
    for (size_t i = 0; i < 5u; ++i) {
        PhysicalKernelDescriptor desc;
        CHECK_TRUE(reg.FindById(str_variants[i], desc),
                   std::string("found registered string variant: ") + str_variants[i]);
        CHECK_TRUE(desc.op_class == LogicalOpClass::STRING_OP,
                   std::string(str_variants[i]) + " is in LogicalOpClass::STRING_OP");
    }

    const char *expr_variants[4] = {
        "expr.e1_lift",
        "expr.e2_tilelang_aot",
        "expr.e3_bytecode_vm",
        "expr.e4_microtile",
    };
    for (size_t i = 0; i < 4u; ++i) {
        PhysicalKernelDescriptor desc;
        CHECK_TRUE(reg.FindById(expr_variants[i], desc),
                   std::string("found registered expr variant: ") + expr_variants[i]);
        CHECK_TRUE(desc.op_class == LogicalOpClass::EXPR_EVAL,
                   std::string(expr_variants[i]) + " is in LogicalOpClass::EXPR_EVAL");
    }

    // Verify cost-model selection & GPU forced overrides preserve existing contracts.
    {
        ScopedEnvVar clear_force("TENZZA_FORCE_VARIANT", nullptr);

        KernelCostFeatures comp_str;
        comp_str.row_count = 1000000ULL;
        comp_str.is_compressed_storage = true;
        CHECK_TRUE(KernelSelector::Select(LogicalOpClass::STRING_OP, comp_str).variant_id ==
                       "str.s1_compressed",
                   "compressed GPU string op still selects str.s1_compressed");

        KernelCostFeatures order_str;
        order_str.row_count = 1000000ULL;
        order_str.has_order_by = true;
        CHECK_TRUE(KernelSelector::Select(LogicalOpClass::STRING_OP, order_str).variant_id ==
                       "str.s3_radix257",
                   "ordered GPU string op selects str.s3_radix257");

        KernelCostFeatures topk_str;
        topk_str.row_count = 1000000ULL;
        topk_str.has_string_key = true;
        topk_str.limit_k = 10ULL;
        CHECK_TRUE(KernelSelector::Select(LogicalOpClass::STRING_OP, topk_str).variant_id ==
                       "str.s5_bloom_topk",
                   "Top-K string group selects str.s5_bloom_topk");

        KernelCostFeatures gpu_f;
        gpu_f.row_count = 100000ULL;
        gpu_f.has_complex_expr = true;
        CHECK_TRUE(KernelSelector::Select(LogicalOpClass::EXPR_EVAL, gpu_f, "expr.e2_tilelang_aot")
                       .found,
                   "forcing expr.e2_tilelang_aot succeeds on GPU");
        CHECK_TRUE(KernelSelector::Select(LogicalOpClass::EXPR_EVAL, gpu_f, "expr.e4_microtile")
                       .found,
                   "forcing expr.e4_microtile succeeds on GPU");

        KernelCostFeatures cpu_f = gpu_f;
        cpu_f.is_cpu_device = true;
        CHECK_TRUE(!KernelSelector::Select(LogicalOpClass::EXPR_EVAL, cpu_f, "expr.e4_microtile")
                        .found,
                   "GPU-only expr.e4_microtile fails closed on CPU");
    }

    // Verify lazy dlsym bridge degrades cleanly when libtenzza_engine.so is absent (CPU-only CI).
    {
        ScopedEnvVar missing_lib("TENZZA_ENGINE_LIBRARY",
                                 "/nonexistent_tenzza_ci_dir/libtenzza_engine.so");
        ReloadStringExprEngineApiForTesting();
        const StringExprEngineApiTable &absent_api = GetStringExprEngineApi();
        CHECK_TRUE(!absent_api.library_loaded &&
                       absent_api.string_eval_compressed == nullptr &&
                       absent_api.expr_eval_vm == nullptr,
                   "absent libtenzza_engine.so returns clean unavailable API table");
        CHECK_TRUE(!IsStringVariantAvailable(TENZZA_STR_VARIANT_S1_COMPRESSED) &&
                       !IsExprVariantAvailable(TENZZA_EXPR_VARIANT_E3_BYTECODE_VM),
                   "variant availability helpers return false when library absent");
    }
    ReloadStringExprEngineApiForTesting();

    std::cout << "[PASS] S1..S5 & E1..E4 KernelRegistry wiring & lazy dlsym bridge" << std::endl;
}

// ============================================================================
// Test 6: CompressedMaterialization Integral Compress & Decompress Lowering
// ============================================================================

void TestCompressedMaterializationIntegralLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    struct CompressCase {
        const char *name;
        LogicalType in_type;
        LogicalType out_type;
        Value min_val;
        TenzzaDType expected_src_dt;
        TenzzaDType expected_dst_dt;
        bool expect_i128;
    };

    const CompressCase compress_cases[] = {
        {"__internal_compress_integral_utinyint", LogicalType::SMALLINT, LogicalType::UTINYINT,
         Value::SMALLINT(-100), TENZZA_DTYPE_I16, TENZZA_DTYPE_U8, false},
        {"__internal_compress_integral_usmallint", LogicalType::INTEGER, LogicalType::USMALLINT,
         Value::INTEGER(-50000), TENZZA_DTYPE_I32, TENZZA_DTYPE_U16, false},
        {"__internal_compress_integral_uinteger", LogicalType::BIGINT, LogicalType::UINTEGER,
         Value::BIGINT(10000000000LL), TENZZA_DTYPE_I64, TENZZA_DTYPE_U32, false},
        {"__internal_compress_integral_ubigint", LogicalType::HUGEINT, LogicalType::UBIGINT,
         Value::HUGEINT(hugeint_t(1000)), TENZZA_DTYPE_I128, TENZZA_DTYPE_U64, true},
        {"__internal_compress_integral_utinyint", LogicalType::USMALLINT, LogicalType::UTINYINT,
         Value::USMALLINT(1000), TENZZA_DTYPE_U16, TENZZA_DTYPE_U8, false},
        {"__internal_compress_integral_usmallint", LogicalType::UINTEGER, LogicalType::USMALLINT,
         Value::UINTEGER(100000u), TENZZA_DTYPE_U32, TENZZA_DTYPE_U16, false},
        {"__internal_compress_integral_uinteger", LogicalType::UBIGINT, LogicalType::UINTEGER,
         Value::UBIGINT(5000000000ULL), TENZZA_DTYPE_U64, TENZZA_DTYPE_U32, false},
    };

    const size_t num_compress = sizeof(compress_cases) / sizeof(compress_cases[0]);
    for (size_t i = 0; i < num_compress; ++i) {
        const CompressCase &tc = compress_cases[i];
        vector<LogicalType> sig_args;
        sig_args.push_back(tc.in_type);
        sig_args.push_back(tc.in_type);
        ScalarFunction sfn(tc.name, sig_args, tc.out_type, nullptr);
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundColumnRefExpression>(tc.in_type, ColumnBinding(0, 0)));
        args.push_back(make_uniq<BoundConstantExpression>(tc.min_val));
        BoundFunctionExpression expr(tc.out_type, sfn, std::move(args), nullptr);

        const LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(expr);
        CHECK_TRUE(lp.ok, std::string("compress case ") + std::to_string(i) + " (" + tc.name +
                              ") lowered cleanly: " + lp.error);
        CHECK_TRUE(lp.program.num_instructions == 4u,
                   "compress emits COLUMN + CONSTANT + SUBTRACT + CAST");
        CHECK_TRUE(lp.program.output_dtype == static_cast<uint8_t>(tc.expected_dst_dt),
                   "compress output_dtype matches target unsigned type");
        CHECK_TRUE(lp.uses_int128 == tc.expect_i128,
                   "compress uses_int128 matches input HUGEINT expectation");
        if (tc.expect_i128) {
            CHECK_TRUE((lp.program.flags & TENZZA_EXPR_PROG_FLAG_USES_INT128) != 0u &&
                           lp.recommended_expr_variant == TENZZA_EXPR_VARIANT_E4_MICROTILE,
                       "HUGEINT compress sets USES_INT128 and recommends E4_MICROTILE");
        }
        if (lp.program.num_instructions == 4u) {
            const TenzzaExprInstr &sub_ins = lp.program.instructions[2];
            const TenzzaExprInstr &cast_ins = lp.program.instructions[3];
            CHECK_TRUE(sub_ins.opcode == TENZZA_EOP_SUBTRACT &&
                           sub_ins.result_type == static_cast<uint8_t>(tc.expected_src_dt) &&
                           sub_ins.flags == 0u,
                       "compress SUBTRACT uses src_dt with flags=0");
            CHECK_TRUE(cast_ins.opcode == TENZZA_EOP_CAST &&
                           cast_ins.result_type == static_cast<uint8_t>(tc.expected_dst_dt) &&
                           cast_ins.flags == 0u &&
                           cast_ins.aux_u8 == static_cast<uint8_t>(tc.expected_src_dt) &&
                           cast_ins.imm_i64 == 0LL && cast_ins.imm_u64 == 0ULL,
                       "compress CAST narrows src_dt -> dst_dt with aux_u8=src_dt and flags=0");
        }
    }

    struct DecompressCase {
        const char *name;
        LogicalType comp_type;
        LogicalType out_type;
        Value min_val;
        TenzzaDType expected_src_dt;
        TenzzaDType expected_dst_dt;
        bool expect_i128;
    };

    const DecompressCase decompress_cases[] = {
        {"__internal_decompress_integral_smallint", LogicalType::UTINYINT, LogicalType::SMALLINT,
         Value::SMALLINT(-100), TENZZA_DTYPE_U8, TENZZA_DTYPE_I16, false},
        {"__internal_decompress_integral_integer", LogicalType::USMALLINT, LogicalType::INTEGER,
         Value::INTEGER(-50000), TENZZA_DTYPE_U16, TENZZA_DTYPE_I32, false},
        {"__internal_decompress_integral_bigint", LogicalType::UINTEGER, LogicalType::BIGINT,
         Value::BIGINT(10000000000LL), TENZZA_DTYPE_U32, TENZZA_DTYPE_I64, false},
        {"__internal_decompress_integral_hugeint", LogicalType::UBIGINT, LogicalType::HUGEINT,
         Value::HUGEINT(hugeint_t(1000)), TENZZA_DTYPE_U64, TENZZA_DTYPE_I128, true},
        {"__internal_decompress_integral_usmallint", LogicalType::UTINYINT, LogicalType::USMALLINT,
         Value::USMALLINT(1000), TENZZA_DTYPE_U8, TENZZA_DTYPE_U16, false},
        {"__internal_decompress_integral_uinteger", LogicalType::USMALLINT, LogicalType::UINTEGER,
         Value::UINTEGER(100000u), TENZZA_DTYPE_U16, TENZZA_DTYPE_U32, false},
        {"__internal_decompress_integral_ubigint", LogicalType::UINTEGER, LogicalType::UBIGINT,
         Value::UBIGINT(5000000000ULL), TENZZA_DTYPE_U32, TENZZA_DTYPE_U64, false},
    };

    const size_t num_decompress = sizeof(decompress_cases) / sizeof(decompress_cases[0]);
    for (size_t i = 0; i < num_decompress; ++i) {
        const DecompressCase &tc = decompress_cases[i];
        vector<LogicalType> sig_args;
        sig_args.push_back(tc.comp_type);
        sig_args.push_back(tc.out_type);
        ScalarFunction sfn(tc.name, sig_args, tc.out_type, nullptr);
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundColumnRefExpression>(tc.comp_type, ColumnBinding(0, 0)));
        args.push_back(make_uniq<BoundConstantExpression>(tc.min_val));
        BoundFunctionExpression expr(tc.out_type, sfn, std::move(args), nullptr);

        const LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(expr);
        CHECK_TRUE(lp.ok, std::string("decompress case ") + std::to_string(i) + " (" + tc.name +
                              ") lowered cleanly: " + lp.error);
        CHECK_TRUE(lp.program.num_instructions == 4u,
                   "decompress emits COLUMN + CONSTANT + CAST + ADD");
        CHECK_TRUE(lp.program.output_dtype == static_cast<uint8_t>(tc.expected_dst_dt),
                   "decompress output_dtype matches restored integral type");
        CHECK_TRUE(lp.uses_int128 == tc.expect_i128,
                   "decompress uses_int128 matches HUGEINT expectation");
        if (tc.expect_i128) {
            CHECK_TRUE((lp.program.flags & TENZZA_EXPR_PROG_FLAG_USES_INT128) != 0u &&
                           lp.recommended_expr_variant == TENZZA_EXPR_VARIANT_E4_MICROTILE,
                       "HUGEINT decompress sets USES_INT128 and recommends E4_MICROTILE");
        }
        if (lp.program.num_instructions == 4u) {
            const TenzzaExprInstr &cast_ins = lp.program.instructions[2];
            const TenzzaExprInstr &add_ins = lp.program.instructions[3];
            CHECK_TRUE(cast_ins.opcode == TENZZA_EOP_CAST &&
                           cast_ins.result_type == static_cast<uint8_t>(tc.expected_dst_dt) &&
                           cast_ins.flags == 0u &&
                           cast_ins.aux_u8 == static_cast<uint8_t>(tc.expected_src_dt) &&
                           cast_ins.imm_i64 == 0LL && cast_ins.imm_u64 == 0ULL,
                       "decompress CAST widens src_dt -> dst_dt with aux_u8=src_dt and flags=0");
            CHECK_TRUE(add_ins.opcode == TENZZA_EOP_ADD &&
                           add_ins.result_type == static_cast<uint8_t>(tc.expected_dst_dt) &&
                           add_ins.flags == 0u,
                       "decompress ADD uses dst_dt with flags=0");
        }
    }

    // Fail-closed checks: UHUGEINT and invalid type signatures must be rejected cleanly.
    {
        vector<LogicalType> sig_args;
        sig_args.push_back(LogicalType::UHUGEINT);
        sig_args.push_back(LogicalType::UHUGEINT);
        ScalarFunction sfn("__internal_compress_integral_ubigint", sig_args, LogicalType::UBIGINT,
                           nullptr);
        vector<unique_ptr<Expression>> args;
        args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::UHUGEINT, ColumnBinding(0, 0)));
        args.push_back(make_uniq<BoundConstantExpression>(Value::UHUGEINT(uhugeint_t(0))));
        BoundFunctionExpression expr(LogicalType::UBIGINT, sfn, std::move(args), nullptr);
        const LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(expr);
        CHECK_TRUE(!lp.ok, "compress integral on UHUGEINT must fail closed");
    }
    {
        vector<LogicalType> sig_args;
        sig_args.push_back(LogicalType::UBIGINT);
        sig_args.push_back(LogicalType::UHUGEINT);
        ScalarFunction sfn("__internal_decompress_integral_uhugeint", sig_args,
                           LogicalType::UHUGEINT, nullptr);
        vector<unique_ptr<Expression>> args;
        args.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::UBIGINT, ColumnBinding(0, 0)));
        args.push_back(make_uniq<BoundConstantExpression>(Value::UHUGEINT(uhugeint_t(0))));
        BoundFunctionExpression expr(LogicalType::UHUGEINT, sfn, std::move(args), nullptr);
        const LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(expr);
        CHECK_TRUE(!lp.ok, "decompress integral to UHUGEINT must fail closed");
    }

    // Verify optimized DuckDB SQL GROUP BY plans with CompressedMaterialization lower cleanly.
    {
        DBConfig cfg;
        cfg.options.maximum_threads = 4;
        DuckDB db(nullptr, &cfg);
        Connection con(db);
        SeedTestSchema(con);
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan =
            PlanSql(con, "SELECT a, COUNT(*) FROM t_records GROUP BY a", true);
        std::vector<const LogicalOperator *> stack;
        if (plan) {
            stack.push_back(plan.get());
        }
        while (!stack.empty()) {
            const LogicalOperator *cur = stack.back();
            stack.pop_back();
            if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                const LogicalProjection &proj = cur->Cast<LogicalProjection>();
                for (size_t i = 0; i < proj.expressions.size(); ++i) {
                    const LoweredExprProgram lp =
                        ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                    CHECK_TRUE(lp.ok, "optimized projection expr lowered cleanly: " + lp.error);
                }
            }
            for (size_t c = 0; c < cur->children.size(); ++c) {
                stack.push_back(cur->children[c].get());
            }
        }
        con.Rollback();
    }

    std::cout << "[PASS] CompressedMaterialization integral compress & decompress lowering"
              << std::endl;
}

// ============================================================================
// Test 7: General Scalar Math, Bitwise, Null-Safe Distinct, & Temporal Ops
// ============================================================================

void TestGeneralMathBitwiseNullSafeTemporalLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DBConfig cfg;
    cfg.options.maximum_threads = 4;
    DuckDB db(nullptr, &cfg);
    Connection con(db);
    SeedTestSchema(con);

    // 7a. Math scalar ops (FLOOR, CEIL/CEILING, TRUNC, ROUND 1-arg & 2-arg, SIGN,
    //     SQRT, POW/POWER/^, LN, LOG10/LOG, EXP, GREATEST, LEAST).
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  FLOOR(x), "
            "  CEIL(x), "
            "  CEILING(y), "
            "  TRUNC(x), "
            "  TRUNC(a), "
            "  ROUND(x), "
            "  ROUND(x, 2), "
            "  ROUND(x, -1), "
            "  ROUND(x, CAST(a AS INTEGER)), "
            "  ROUND(a, -1), "
            "  SIGN(x), "
            "  SIGN(a), "
            "  SQRT(x), "
            "  POW(x, y), "
            "  POWER(x, 2.0), "
            "  LN(x), "
            "  LOG10(x), "
            "  LOG(x), "
            "  EXP(x), "
            "  GREATEST(a, b, 10), "
            "  LEAST(x, y, NULL) "
            "FROM t_records",
            false);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for general math ops");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            CHECK_TRUE(proj.expressions.size() == 21u, "expected 21 math projection expressions");
            const TenzzaExprOp expected_ops[21] = {
                TENZZA_EOP_FLOOR,    TENZZA_EOP_CEIL,     TENZZA_EOP_CEIL,     TENZZA_EOP_TRUNC,
                TENZZA_EOP_TRUNC,    TENZZA_EOP_ROUND,    TENZZA_EOP_ROUND,    TENZZA_EOP_ROUND,
                TENZZA_EOP_ROUND,    TENZZA_EOP_ROUND,    TENZZA_EOP_SIGN,     TENZZA_EOP_SIGN,
                TENZZA_EOP_SQRT,     TENZZA_EOP_POW,      TENZZA_EOP_POW,      TENZZA_EOP_LN,
                TENZZA_EOP_LOG10,    TENZZA_EOP_LOG10,    TENZZA_EOP_EXP,      TENZZA_EOP_GREATEST,
                TENZZA_EOP_LEAST,
            };
            for (size_t i = 0; i < 21u; ++i) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                CHECK_TRUE(lp.ok,
                           "math expr[" + std::to_string(i) + "] lowered cleanly: " + lp.error);
                CHECK_TRUE(ProgramHasOpcode(lp.program, expected_ops[i]),
                           "math expr[" + std::to_string(i) + "] emitted expected opcode");
                CHECK_TRUE(lp.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS,
                           "math expr[" + std::to_string(i) + "] fits E3 register budget (<= 16)");
                CHECK_TRUE(lp.recommended_expr_variant == TENZZA_EXPR_VARIANT_E3_BYTECODE_VM,
                           "math expr[" + std::to_string(i) + "] recommends E3_BYTECODE_VM");
            }

            // Verify constant vs dynamic ROUND digits encoding.
            const LoweredExprProgram round_c2 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[6]);
            const LoweredExprProgram round_cm1 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[7]);
            const LoweredExprProgram round_dyn =
                ExprProgramLowerer::LowerExpression(*proj.expressions[8]);
            bool found_c2 = false, found_cm1 = false, found_dyn = false;
            for (uint16_t k = 0; k < round_c2.program.num_instructions; ++k) {
                const TenzzaExprInstr &ins = round_c2.program.instructions[k];
                if (ins.opcode == TENZZA_EOP_ROUND && ins.src1_reg == 0xFFu && ins.imm_i64 == 2LL) {
                    found_c2 = true;
                }
            }
            for (uint16_t k = 0; k < round_cm1.program.num_instructions; ++k) {
                const TenzzaExprInstr &ins = round_cm1.program.instructions[k];
                if (ins.opcode == TENZZA_EOP_ROUND && ins.src1_reg == 0xFFu && ins.imm_i64 == -1LL) {
                    found_cm1 = true;
                }
            }
            for (uint16_t k = 0; k < round_dyn.program.num_instructions; ++k) {
                const TenzzaExprInstr &ins = round_dyn.program.instructions[k];
                if (ins.opcode == TENZZA_EOP_ROUND && ins.src1_reg != 0xFFu) {
                    found_dyn = true;
                }
            }
            CHECK_TRUE(found_c2 && found_cm1 && found_dyn,
                       "ROUND encodes constant digits in imm_i64 (src1=0xFF) and dynamic in src1");

            // Verify SIGN returns TINYINT (TENZZA_DTYPE_I8).
            const LoweredExprProgram sign_x =
                ExprProgramLowerer::LowerExpression(*proj.expressions[10]);
            CHECK_TRUE(sign_x.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I8),
                       "SIGN(DOUBLE) outputs TINYINT (TENZZA_DTYPE_I8)");

            // Verify domain-checked SQRT, LN, LOG10 mark checked overflow flag.
            const LoweredExprProgram sqrt_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[12]);
            const LoweredExprProgram ln_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[15]);
            const LoweredExprProgram log10_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[16]);
            CHECK_TRUE(sqrt_lp.has_checked_overflow && ln_lp.has_checked_overflow &&
                           log10_lp.has_checked_overflow &&
                           ProgramHasFlagBit(
                               sqrt_lp.program,
                               static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)) &&
                           ProgramHasFlagBit(
                               ln_lp.program,
                               static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)) &&
                           ProgramHasFlagBit(
                               log10_lp.program,
                               static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)),
                       "SQRT, LN, and LOG10 mark domain-error overflow check flag");
        }
    }
    con.Rollback();

    // 7b. Bitwise ops (&, |, xor, <<, >>, ~), power (^), and IS [NOT] DISTINCT FROM.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  (a & b), "
            "  (a | b), "
            "  xor(a, b), "
            "  (a << 2), "
            "  (a >> 2), "
            "  (~a), "
            "  (x ^ y), "
            "  (a IS DISTINCT FROM b), "
            "  (x IS NOT DISTINCT FROM y), "
            "  (a IS DISTINCT FROM NULL), "
            "  (label IS DISTINCT FROM 'abc') "
            "FROM t_records",
            false);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for bitwise & distinct ops");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            CHECK_TRUE(proj.expressions.size() == 11u, "expected 11 bitwise/distinct expressions");
            const TenzzaExprOp expected_ops[10] = {
                TENZZA_EOP_BIT_AND,
                TENZZA_EOP_BIT_OR,
                TENZZA_EOP_BIT_XOR,
                TENZZA_EOP_BIT_SHL,
                TENZZA_EOP_BIT_SHR,
                TENZZA_EOP_BIT_NOT,
                TENZZA_EOP_POW,
                TENZZA_EOP_IS_DISTINCT_FROM,
                TENZZA_EOP_IS_NOT_DISTINCT_FROM,
                TENZZA_EOP_IS_DISTINCT_FROM,
            };
            for (size_t i = 0; i < 10u; ++i) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                CHECK_TRUE(lp.ok,
                           "bit/distinct expr[" + std::to_string(i) + "] lowered: " + lp.error);
                CHECK_TRUE(ProgramHasOpcode(lp.program, expected_ops[i]),
                           "bit/distinct expr[" + std::to_string(i) + "] emitted expected opcode");
                CHECK_TRUE(lp.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS,
                           "bit/distinct expr[" + std::to_string(i) + "] fits <= 16 live regs");
            }
            const LoweredExprProgram shl_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[3]);
            CHECK_TRUE(shl_lp.has_checked_overflow &&
                           ProgramHasFlagBit(
                               shl_lp.program,
                               static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)),
                       "BIT_SHL marks checked-overflow flag");
            const LoweredExprProgram dist_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[7]);
            CHECK_TRUE(dist_lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_BOOL),
                       "IS DISTINCT FROM outputs BOOL");
            const LoweredExprProgram varchar_dist =
                ExprProgramLowerer::LowerExpression(*proj.expressions[10]);
            CHECK_TRUE(!varchar_dist.ok,
                       "VARCHAR IS DISTINCT FROM fails closed cleanly (fixed types only)");
        }
    }
    con.Rollback();

    // 7c. Direct temporal aliases, DATE_DIFF / DATEDIFF, and constant INTERVAL arithmetic.
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  YEAR(d_day), "
            "  MONTH(d_day), "
            "  DAY(d_day), "
            "  DAYOFMONTH(d_day), "
            "  DAYOFWEEK(d_day), "
            "  DAYOFYEAR(d_day), "
            "  QUARTER(d_day), "
            "  WEEK(d_day), "
            "  HOUR(t_ts), "
            "  MINUTE(t_ts), "
            "  SECOND(t_ts), "
            "  EPOCH(t_ts), "
            "  DATE_DIFF('day', t_ts, t_ts + INTERVAL '2 days'), "
            "  DATEDIFF('hour', t_ts, t_ts + INTERVAL '3 hours'), "
            "  DATE_DIFF('minute', t_ts, t_ts - INTERVAL '5 minutes'), "
            "  DATE_DIFF('second', t_ts, INTERVAL '10 seconds' + t_ts), "
            "  DATE_DIFF('day', d_day, d_day + 5), "
            "  DATE_DIFF('hour', d_day, d_day + 2), "
            "  t_ts + INTERVAL '2 hours', "
            "  d_day + INTERVAL '5 days', "
            "  t_ts + INTERVAL '1 month' "
            "FROM t_records",
            false);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for temporal extensions");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            CHECK_TRUE(proj.expressions.size() == 21u, "expected 21 temporal expressions");
            const TenzzaExprOp alias_ops[12] = {
                TENZZA_EOP_EXTRACT_YEAR,  TENZZA_EOP_EXTRACT_MONTH, TENZZA_EOP_EXTRACT_DAY,
                TENZZA_EOP_EXTRACT_DAY,   TENZZA_EOP_EXTRACT_DOW,   TENZZA_EOP_EXTRACT_DOY,
                TENZZA_EOP_EXTRACT_QUARTER, TENZZA_EOP_EXTRACT_WEEK, TENZZA_EOP_EXTRACT_HOUR,
                TENZZA_EOP_EXTRACT_MINUTE, TENZZA_EOP_EXTRACT_SECOND, TENZZA_EOP_EXTRACT_EPOCH,
            };
            for (size_t i = 0; i < 12u; ++i) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, alias_ops[i]),
                           "temporal alias[" + std::to_string(i) + "] lowered cleanly: " +
                               lp.error);
            }
            for (size_t i = 12u; i < 18u; ++i) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                CHECK_TRUE(lp.ok && lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64) &&
                               lp.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS &&
                               ProgramHasOpcode(lp.program, TENZZA_EOP_SUBTRACT),
                           "DATE_DIFF[" + std::to_string(i) + "] lowered to I64: " + lp.error);
            }
            const LoweredExprProgram ts_iv =
                ExprProgramLowerer::LowerExpression(*proj.expressions[18]);
            const LoweredExprProgram d_iv =
                ExprProgramLowerer::LowerExpression(*proj.expressions[19]);
            const LoweredExprProgram mon_iv =
                ExprProgramLowerer::LowerExpression(*proj.expressions[20]);
            CHECK_TRUE(ts_iv.ok && ProgramHasOpcode(ts_iv.program, TENZZA_EOP_ADD) &&
                           ts_iv.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64),
                       "ts + INTERVAL '2 hours' lowers to I64 ADD");
            CHECK_TRUE(d_iv.ok && ProgramHasOpcode(d_iv.program, TENZZA_EOP_ADD) &&
                           d_iv.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64),
                       "d_day + INTERVAL '5 days' lowers to TIMESTAMP I64 ADD");
            CHECK_TRUE(mon_iv.ok &&
                           ProgramHasOpcode(mon_iv.program, TENZZA_EOP_ADD_MONTHS_INTERVAL) &&
                           mon_iv.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64),
                       "month-bearing INTERVAL lowers to ADD_MONTHS_INTERVAL");
        }
    }
    con.Rollback();

    // 7d. Single-pass fused compositions with x + y + z, AND/OR, and multi-branch CASE WHEN
    //     (tested under both unoptimized and optimized DuckDB plans).
    for (int opt_mode = 0; opt_mode < 2; ++opt_mode) {
        const bool optimize = (opt_mode == 1);
        con.BeginTransaction();
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  CASE "
            "    WHEN (x IS DISTINCT FROM y) AND (x + y + 1.0 > 5.0 OR flag) "
            "      THEN ROUND(SQRT(ABS(x + y + 1.0)) + FLOOR(x) + CEIL(y) + EXP(y * 0.1), 2) "
            "    WHEN (a IS NOT DISTINCT FROM 20) AND (YEAR(d_day) >= 2025) "
            "      THEN TRUNC(x) + CAST(SIGN(a) AS DOUBLE) "
            "    ELSE y "
            "  END, "
            "  CASE "
            "    WHEN x > 0.0 AND y > 0.0 "
            "      THEN GREATEST(POW(x, 2.0), LEAST(LN(x) + LOG10(y), x + y + 1.0)) "
            "    WHEN x < 0.0 OR flag "
            "      THEN FLOOR(x + y) "
            "    ELSE 0.0 "
            "  END, "
            "  CASE "
            "    WHEN ((a & 7) > 0 OR ((a | b) >> 1) > 3) AND (a IS DISTINCT FROM b) "
            "      THEN ((a << 2) + xor(a, b) + (~b & 15)) "
            "    WHEN MONTH(d_day) = 3 AND DAY(d_day) = 15 "
            "      THEN a + b + k_id "
            "    ELSE GREATEST(a, b, 0) "
            "  END, "
            "  CASE "
            "    WHEN DATE_DIFF('hour', t_ts, t_ts + INTERVAL '2 hours') >= 2 AND flag "
            "      THEN DATE_DIFF('day', t_ts, t_ts + INTERVAL '3 days') + a + b "
            "    WHEN YEAR(d_day) = 2024 OR MONTH(d_day) = 7 "
            "      THEN DATE_DIFF('day', d_day, d_day + 5) "
            "    ELSE 0 "
            "  END "
            "FROM t_records",
            optimize);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr,
                   "found LogicalProjection for fused compositions opt=" +
                       std::to_string(opt_mode));
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            CHECK_TRUE(proj.expressions.size() == 4u, "expected 4 fused composition expressions");
            const LoweredExprProgram f1 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[0]);
            const LoweredExprProgram f2 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[1]);
            const LoweredExprProgram f3 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[2]);
            const LoweredExprProgram f4 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[3]);
            CHECK_TRUE(f1.ok, "fused math+CASE+DISTINCT expr lowered cleanly: " + f1.error);
            CHECK_TRUE(f1.program.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS &&
                           f1.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS &&
                           f1.recommended_expr_variant == TENZZA_EXPR_VARIANT_E3_BYTECODE_VM,
                       "fused math expr 1 fits <2 KB E3 single-pass register budget");
            CHECK_TRUE(ProgramHasOpcode(f1.program, TENZZA_EOP_CASE_WHEN) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_AND) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_OR) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_IS_DISTINCT_FROM) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_IS_NOT_DISTINCT_FROM) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_ROUND) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_SQRT) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_FLOOR) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_CEIL) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_EXP) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_TRUNC) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_SIGN) &&
                           ProgramHasOpcode(f1.program, TENZZA_EOP_EXTRACT_YEAR),
                       "fused math+CASE program 1 contains all composed opcodes in 1 pass");

            CHECK_TRUE(f2.ok, "fused pow+ln+log10+greatest+least expr lowered: " + f2.error);
            CHECK_TRUE(f2.program.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS &&
                           f2.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS &&
                           f2.recommended_expr_variant == TENZZA_EXPR_VARIANT_E3_BYTECODE_VM,
                       "fused math expr 2 fits <2 KB E3 single-pass register budget");
            CHECK_TRUE(ProgramHasOpcode(f2.program, TENZZA_EOP_CASE_WHEN) &&
                           ProgramHasOpcode(f2.program, TENZZA_EOP_GREATEST) &&
                           ProgramHasOpcode(f2.program, TENZZA_EOP_LEAST) &&
                           ProgramHasOpcode(f2.program, TENZZA_EOP_POW) &&
                           ProgramHasOpcode(f2.program, TENZZA_EOP_LN) &&
                           ProgramHasOpcode(f2.program, TENZZA_EOP_LOG10),
                       "fused math+CASE program 2 contains POW/LN/LOG10/GREATEST/LEAST");

            CHECK_TRUE(f3.ok, "fused bitwise+CASE expr lowered cleanly: " + f3.error);
            CHECK_TRUE(f3.program.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS &&
                           f3.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS &&
                           f3.recommended_expr_variant == TENZZA_EXPR_VARIANT_E3_BYTECODE_VM,
                       "fused bitwise expr fits <2 KB E3 single-pass register budget");
            CHECK_TRUE(ProgramHasOpcode(f3.program, TENZZA_EOP_CASE_WHEN) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_BIT_AND) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_BIT_OR) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_BIT_XOR) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_BIT_SHL) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_BIT_SHR) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_BIT_NOT) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_EXTRACT_MONTH) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_EXTRACT_DAY) &&
                           ProgramHasOpcode(f3.program, TENZZA_EOP_GREATEST),
                       "fused bitwise+CASE program contains all composed opcodes");

            CHECK_TRUE(f4.ok, "fused DATE_DIFF+INTERVAL+CASE expr lowered cleanly: " + f4.error);
            CHECK_TRUE(f4.program.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS &&
                           f4.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS &&
                           f4.recommended_expr_variant == TENZZA_EXPR_VARIANT_E3_BYTECODE_VM,
                       "fused temporal expr fits <2 KB E3 single-pass register budget");
            CHECK_TRUE(ProgramHasOpcode(f4.program, TENZZA_EOP_CASE_WHEN) &&
                           ProgramHasOpcode(f4.program, TENZZA_EOP_DATE_TRUNC_HOUR) &&
                           ProgramHasOpcode(f4.program, TENZZA_EOP_DATE_TRUNC_DAY) &&
                           ProgramHasOpcode(f4.program, TENZZA_EOP_INT_DIV) &&
                           ProgramHasOpcode(f4.program, TENZZA_EOP_SUBTRACT) &&
                           ProgramHasOpcode(f4.program, TENZZA_EOP_ADD),
                       "fused temporal+CASE program contains DATE_DIFF & INTERVAL ops");
        }
        con.Rollback();
    }

    std::cout << "[PASS] General scalar math, bitwise, null-safe distinct, & temporal lowering"
              << std::endl;
}

// ============================================================================
// Test 8: Wave 2 Opcodes 76..85 & Ops 24..30 Lowering
// ============================================================================

void TestWave2OpcodesAndStringOpsLowering() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    DuckDB db(nullptr);
    Connection con(db);
    CHECK_TRUE(!con.Query("CREATE TABLE t_w2 ("
                          "  i INT, "
                          "  b BIGINT, "
                          "  x DOUBLE, "
                          "  flag BOOLEAN, "
                          "  d DATE, "
                          "  ts TIMESTAMP, "
                          "  dec10 DECIMAL(10, 2), "
                          "  dec24 DECIMAL(24, 4), "
                          "  s VARCHAR"
                          ")")
                    ->HasError(),
               "create t_w2 test table");

    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT "
            "  TRY_CAST(x AS INTEGER), "
            "  TRY_CAST(d AS TIMESTAMP), "
            "  TRY_CAST(ts AS DATE), "
            "  flag IS TRUE, "
            "  flag IS FALSE, "
            "  flag IS NOT TRUE, "
            "  flag IS NOT FALSE, "
            "  EPOCH_MS(b), "
            "  MAKE_DATE(2024, i, 15), "
            "  d + INTERVAL '1 month', "
            "  d - INTERVAL '2 months', "
            "  ts + INTERVAL '1 year 2 months 3 days', "
            "  ROUND(dec10), "
            "  ROUND(dec10, 1), "
            "  ROUND(dec10, -1), "
            "  TRUNC(dec10), "
            "  ROUND(dec24, 2), "
            "  TRUNC(dec24) "
            "FROM t_w2",
            true);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "found LogicalProjection for Wave 2 opcodes 76..85");
        if (proj_op) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            CHECK_TRUE(proj.expressions.size() == 18u, "expected 18 Wave 2 expressions");

            // 0..2: TRY_CAST (opcode 76) with aux_u8 = 0, 1, 2 and NO overflow flag.
            for (size_t idx = 0; idx < 3u; ++idx) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[idx]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, TENZZA_EOP_TRY_CAST) &&
                               !lp.has_checked_overflow,
                           "TRY_CAST[" + std::to_string(idx) + "] lowers to TENZZA_EOP_TRY_CAST: " +
                               lp.error);
                uint8_t found_aux = 255u;
                for (uint16_t pc = 0; pc < lp.program.num_instructions; ++pc) {
                    if (lp.program.instructions[pc].opcode == TENZZA_EOP_TRY_CAST) {
                        found_aux = lp.program.instructions[pc].aux_u8;
                    }
                }
                CHECK_TRUE(found_aux == static_cast<uint8_t>(idx),
                           "TRY_CAST[" + std::to_string(idx) + "] sets expected aux_u8 mode");
            }

            // 3..6: IS TRUE / IS FALSE / IS NOT TRUE / IS NOT FALSE (opcodes 77..80).
            const TenzzaExprOp bool_ops[4] = {
                TENZZA_EOP_IS_TRUE,
                TENZZA_EOP_IS_FALSE,
                TENZZA_EOP_IS_NOT_TRUE,
                TENZZA_EOP_IS_NOT_FALSE,
            };
            for (size_t idx = 0; idx < 4u; ++idx) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[3u + idx]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, bool_ops[idx]) &&
                               lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_BOOL),
                           "IS [NOT] TRUE/FALSE[" + std::to_string(idx) +
                               "] lowers to opcodes 77..80: " + lp.error);
            }

            // 7: EPOCH_MS (opcode 81).
            {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[7]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, TENZZA_EOP_EPOCH_MS) &&
                               lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64),
                           "EPOCH_MS lowers to TENZZA_EOP_EPOCH_MS: " + lp.error);
            }

            // 8: MAKE_DATE (opcode 82).
            {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[8]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, TENZZA_EOP_MAKE_DATE) &&
                               lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I32),
                           "MAKE_DATE lowers to TENZZA_EOP_MAKE_DATE: " + lp.error);
            }

            // 9..11: Calendar-month INTERVAL +/- (opcode 83).
            for (size_t idx = 9; idx <= 11u; ++idx) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[idx]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, TENZZA_EOP_ADD_MONTHS_INTERVAL) &&
                               lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64),
                           "calendar INTERVAL[" + std::to_string(idx) +
                               "] lowers to TENZZA_EOP_ADD_MONTHS_INTERVAL: " + lp.error);
            }
            {
                const LoweredExprProgram lp_combo =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[11]);
                CHECK_TRUE(lp_combo.ok &&
                               ProgramHasOpcode(lp_combo.program, TENZZA_EOP_ADD_MONTHS_INTERVAL) &&
                               ProgramHasOpcode(lp_combo.program, TENZZA_EOP_ADD),
                           "ts + INTERVAL '1 year 2 months 3 days' emits ADD_MONTHS + ADD");
            }

            // 12..15: DECIMAL64 ROUND & TRUNC (opcodes 84, 85).
            for (size_t idx = 12; idx <= 14u; ++idx) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[idx]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, TENZZA_EOP_DECIMAL_ROUND) &&
                               lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64) &&
                               !lp.uses_int128,
                           "DECIMAL64 ROUND[" + std::to_string(idx) + "] lowers cleanly: " +
                               lp.error);
            }
            {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[15]);
                CHECK_TRUE(lp.ok && ProgramHasOpcode(lp.program, TENZZA_EOP_DECIMAL_TRUNC) &&
                               lp.program.output_dtype == static_cast<uint8_t>(TENZZA_DTYPE_I64) &&
                               !lp.uses_int128,
                           "DECIMAL64 TRUNC lowers cleanly: " + lp.error);
            }

            // 16..17: DECIMAL128 ROUND & TRUNC (opcodes 84, 85 with E4_MICROTILE).
            {
                const LoweredExprProgram lp_r128 =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[16]);
                const LoweredExprProgram lp_t128 =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[17]);
                CHECK_TRUE(lp_r128.ok &&
                               ProgramHasOpcode(lp_r128.program, TENZZA_EOP_DECIMAL_ROUND) &&
                               lp_r128.uses_int128 &&
                               lp_r128.recommended_expr_variant == TENZZA_EXPR_VARIANT_E4_MICROTILE,
                           "DECIMAL128 ROUND lowers to E4_MICROTILE: " + lp_r128.error);
                CHECK_TRUE(lp_t128.ok &&
                               ProgramHasOpcode(lp_t128.program, TENZZA_EOP_DECIMAL_TRUNC) &&
                               lp_t128.uses_int128 &&
                               lp_t128.recommended_expr_variant == TENZZA_EXPR_VARIANT_E4_MICROTILE,
                           "DECIMAL128 TRUNC lowers to E4_MICROTILE: " + lp_t128.error);
            }
        }
    }
    con.Rollback();

    // Verify RecommendStringVariant handles Wave 2 string ops 24..30.
    {
        const TenzzaStringOpKind w2_ops[7] = {
            TENZZA_STR_OP_LOWER_UTF8_BMP, TENZZA_STR_OP_UPPER_UTF8_BMP, TENZZA_STR_OP_TRIM_CHARS,
            TENZZA_STR_OP_LTRIM_CHARS,    TENZZA_STR_OP_RTRIM_CHARS,    TENZZA_STR_OP_LEFT_UTF8,
            TENZZA_STR_OP_RIGHT_UTF8,
        };
        ExprLoweringOptions comp_opts;
        comp_opts.is_compressed_storage = true;
        ExprLoweringOptions flat_opts;
        flat_opts.is_compressed_storage = false;
        for (size_t i = 0; i < 7u; ++i) {
            LoweredStringOp sop;
            sop.op_kind = w2_ops[i];
            CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, comp_opts) ==
                           TENZZA_STR_VARIANT_S1_COMPRESSED,
                       "Wave 2 string op recommends S1_COMPRESSED on compressed storage");
            CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, flat_opts) ==
                           TENZZA_STR_VARIANT_S2_FLAT,
                       "Wave 2 string op recommends S2_FLAT on flat storage");
        }
    }

    // Verify 1-arg and 6-arg MAKE_TIMESTAMP lower within <= 64 instructions & <= 16 live regs
    // without ABS finiteness overflow bugs (using 6 distinct non-constant columns).
    CHECK_TRUE(!con.Query("CREATE TABLE t_mts ("
                          "  b64 BIGINT, yr BIGINT, mo BIGINT, dy BIGINT, "
                          "  hr BIGINT, mn BIGINT, sc DOUBLE)")
                    ->HasError(),
               "create t_mts test table");
    con.BeginTransaction();
    {
        unique_ptr<LogicalOperator> plan = PlanSql(
            con,
            "SELECT MAKE_TIMESTAMP(b64), MAKE_TIMESTAMP(yr, mo, dy, hr, mn, sc) FROM t_mts",
            true);
        const LogicalOperator *proj_op =
            FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_PROJECTION);
        CHECK_TRUE(proj_op != nullptr, "MAKE_TIMESTAMP lowering found projection");
        if (proj_op != nullptr) {
            const LogicalProjection &proj = proj_op->Cast<LogicalProjection>();
            CHECK_TRUE(proj.expressions.size() == 2u, "MAKE_TIMESTAMP projection has 2 exprs");
            if (proj.expressions.size() == 2u) {
                const LoweredExprProgram lp1 =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[0]);
                const LoweredExprProgram lp6 =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[1]);
                CHECK_TRUE(lp1.ok && lp1.program.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS &&
                               lp1.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS &&
                               !ProgramHasOpcode(lp1.program, TENZZA_EOP_ABS),
                           "MAKE_TIMESTAMP(1-arg) lowers cleanly without ABS: " + lp1.error);
                CHECK_TRUE(lp6.ok && lp6.program.num_instructions <= TENZZA_EXPR_MAX_INSTRUCTIONS &&
                               lp6.program.max_live_regs <= TENZZA_EXPR_MAX_REGISTERS &&
                               ProgramHasOpcode(lp6.program, TENZZA_EOP_MAKE_DATE) &&
                               !ProgramHasOpcode(lp6.program, TENZZA_EOP_ABS),
                           "MAKE_TIMESTAMP(6-arg) lowers within 64 instrs & 16 regs without ABS: " +
                               lp6.error);
            }
        }
    }
    con.Rollback();

    std::cout << "[PASS] Wave 2 opcodes 76..85 & string ops 24..30 lowering" << std::endl;
}

duckdb::unique_ptr<duckdb::BoundFunctionExpression> MakeSyntheticFn(
    const std::string &name, const duckdb::LogicalType &ret_type,
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> &&children) {
    duckdb::vector<duckdb::LogicalType> arg_types;
    arg_types.reserve(children.size());
    for (size_t i = 0u; i < children.size(); ++i) {
        arg_types.push_back(children[i] ? children[i]->return_type : duckdb::LogicalType::SQLNULL);
    }
    duckdb::ScalarFunction sf(name, arg_types, ret_type, nullptr);
    return duckdb::make_uniq<duckdb::BoundFunctionExpression>(ret_type, sf, std::move(children),
                                                            nullptr);
}

void TestPhysicalExprPlannerDispatchKinds() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    auto mk_col = [](const LogicalType &t, idx_t c) {
        return make_uniq<BoundColumnRefExpression>(t, ColumnBinding(10, c));
    };
    auto mk_ref = [](const LogicalType &t, idx_t idx) {
        return make_uniq<BoundReferenceExpression>(t, idx);
    };
    auto mk_const = [](const Value &v) { return make_uniq<BoundConstantExpression>(v); };
    auto mk_args1 = [](unique_ptr<Expression> a) {
        vector<unique_ptr<Expression>> v; v.push_back(std::move(a)); return v;
    };
    auto mk_args2 = [](unique_ptr<Expression> a, unique_ptr<Expression> b) {
        vector<unique_ptr<Expression>> v;
        v.push_back(std::move(a)); v.push_back(std::move(b));
        return v;
    };
    auto mk_args3 = [](unique_ptr<Expression> a, unique_ptr<Expression> b, unique_ptr<Expression> c) {
        vector<unique_ptr<Expression>> v;
        v.push_back(std::move(a)); v.push_back(std::move(b)); v.push_back(std::move(c));
        return v;
    };

    // 1. ColumnRef & Constant
    {
        auto c1 = CompilePhysicalExprNode(*mk_col(LogicalType::BIGINT, 0));
        auto c2 = CompilePhysicalExprNode(*mk_ref(LogicalType::VARCHAR, 1));
        auto c3 = CompilePhysicalExprNode(*mk_const(Value::BIGINT(42)));
        CHECK_TRUE(c1 && c1->kind == ExprOpDispatchKind::ColumnRef, "BOUND_COLUMN_REF -> ColumnRef");
        CHECK_TRUE(c2 && c2->kind == ExprOpDispatchKind::ColumnRef, "BOUND_REF -> ColumnRef");
        CHECK_TRUE(c3 && c3->kind == ExprOpDispatchKind::Constant, "BOUND_CONSTANT -> Constant");
    }

    // 2. Cast & TryCast with special target flags
    {
        auto mk_cast = [](unique_ptr<Expression> ch, const LogicalType &dst, bool is_try) {
            return make_uniq<BoundCastExpression>(std::move(ch), dst, BoundCastInfo(nullptr), is_try);
        };
        auto c_tz = mk_cast(mk_col(LogicalType::VARCHAR, 0), LogicalType::TIME_TZ, false);
        auto p_tz = CompilePhysicalExprNode(*c_tz);
        CHECK_TRUE(p_tz && p_tz->kind == ExprOpDispatchKind::Cast &&
                       (p_tz->flags & expr_plan_flags::kCastInvolvesTimeTz) != 0u &&
                       (p_tz->flags & expr_plan_flags::kCastSourceVarchar) != 0u &&
                       (p_tz->flags & expr_plan_flags::kTryCast) == 0u,
                   "CAST(VARCHAR AS TIME_TZ) -> Cast + flags");

        auto tc_iv = mk_cast(mk_col(LogicalType::VARCHAR, 0), LogicalType::INTERVAL, true);
        auto p_iv = CompilePhysicalExprNode(*tc_iv);
        CHECK_TRUE(p_iv && p_iv->kind == ExprOpDispatchKind::TryCast &&
                       (p_iv->flags & expr_plan_flags::kTryCast) != 0u &&
                       (p_iv->flags & expr_plan_flags::kCastInvolvesInterval) != 0u,
                   "TRY_CAST(VARCHAR AS INTERVAL) -> TryCast + flags");

        auto c_hi = mk_cast(mk_col(LogicalType::BIGINT, 0), LogicalType::HUGEINT, false);
        auto c_uhi = mk_cast(mk_col(LogicalType::BIGINT, 0), LogicalType::UHUGEINT, false);
        auto c_v = mk_cast(mk_col(LogicalType::BIGINT, 0), LogicalType::VARCHAR, false);
        CHECK_TRUE((CompilePhysicalExprNode(*c_hi)->flags & expr_plan_flags::kCastInvolvesHugeInt) != 0u,
                   "CAST HUGEINT flag");
        CHECK_TRUE((CompilePhysicalExprNode(*c_uhi)->flags & expr_plan_flags::kCastInvolvesUHugeInt) != 0u,
                   "CAST UHUGEINT flag");
        CHECK_TRUE((CompilePhysicalExprNode(*c_v)->flags & expr_plan_flags::kCastTargetVarchar) != 0u,
                   "CAST VARCHAR target flag");
    }

    // 3. SqlTryOperator, Conjunction, Comparison, Between, InList, Coalesce, NullIf, CaseWhen
    {
        auto try_op = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_TRY, LogicalType::INTEGER);
        try_op->children.push_back(MakeSyntheticFn("unknown_host_fn", LogicalType::INTEGER,
                                                   mk_args1(mk_col(LogicalType::INTEGER, 0))));
        auto p_try = CompilePhysicalExprNode(*try_op);
        CHECK_TRUE(p_try && p_try->kind == ExprOpDispatchKind::SqlTryOperator &&
                       p_try->children.size() == 1u &&
                       p_try->children[0]->kind == ExprOpDispatchKind::AllowedMaskedHost &&
                       !CompiledExprTreeHasUnset(*p_try),
                   "OPERATOR_TRY -> SqlTryOperator + child AllowedMaskedHost");

        auto conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
        conj->children.push_back(mk_col(LogicalType::BOOLEAN, 0));
        conj->children.push_back(mk_col(LogicalType::BOOLEAN, 1));
        auto p_conj = CompilePhysicalExprNode(*conj);
        CHECK_TRUE(p_conj && p_conj->kind == ExprOpDispatchKind::Conjunction &&
                       (p_conj->flags & expr_plan_flags::kConjunctionOr) != 0u,
                   "CONJUNCTION_OR -> Conjunction");

        auto cmp = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL, mk_col(LogicalType::BIGINT, 0), mk_const(Value::BIGINT(5)));
        CHECK_TRUE(CompilePhysicalExprNode(*cmp)->kind == ExprOpDispatchKind::Comparison,
                   "BOUND_COMPARISON -> Comparison");

        auto bw = make_uniq<BoundBetweenExpression>(
            mk_col(LogicalType::BIGINT, 0), mk_const(Value::BIGINT(1)), mk_const(Value::BIGINT(10)),
            true, true);
        CHECK_TRUE(CompilePhysicalExprNode(*bw)->kind == ExprOpDispatchKind::Between,
                   "BOUND_BETWEEN -> Between");

        auto in_op = make_uniq<BoundOperatorExpression>(ExpressionType::COMPARE_NOT_IN, LogicalType::BOOLEAN);
        in_op->children.push_back(mk_col(LogicalType::INTEGER, 0));
        in_op->children.push_back(mk_const(Value::INTEGER(1)));
        auto p_in = CompilePhysicalExprNode(*in_op);
        CHECK_TRUE(p_in && p_in->kind == ExprOpDispatchKind::InList &&
                       (p_in->flags & expr_plan_flags::kOpNotIn) != 0u,
                   "COMPARE_NOT_IN -> InList + kOpNotIn");

        auto coal = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_COALESCE, LogicalType::BIGINT);
        coal->children.push_back(mk_col(LogicalType::BIGINT, 0));
        coal->children.push_back(mk_const(Value::BIGINT(0)));
        CHECK_TRUE(CompilePhysicalExprNode(*coal)->kind == ExprOpDispatchKind::Coalesce,
                   "OPERATOR_COALESCE -> Coalesce");

        auto nullif_op = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_NULLIF, LogicalType::BIGINT);
        nullif_op->children.push_back(mk_col(LogicalType::BIGINT, 0));
        nullif_op->children.push_back(mk_const(Value::BIGINT(0)));
        CHECK_TRUE(CompilePhysicalExprNode(*nullif_op)->kind == ExprOpDispatchKind::NullIf,
                   "OPERATOR_NULLIF -> NullIf");

        auto nullif_fn = MakeSyntheticFn("NULLIF", LogicalType::BIGINT,
                                         mk_args2(mk_col(LogicalType::BIGINT, 0), mk_const(Value::BIGINT(0))));
        CHECK_TRUE(CompilePhysicalExprNode(*nullif_fn)->kind == ExprOpDispatchKind::NullIf,
                   "nullif() -> NullIf");

        auto gr_fn = MakeSyntheticFn("GREATEST", LogicalType::BIGINT,
                                     mk_args2(mk_col(LogicalType::BIGINT, 0), mk_col(LogicalType::BIGINT, 1)));
        auto ls_fn = MakeSyntheticFn("least", LogicalType::BIGINT,
                                     mk_args2(mk_col(LogicalType::BIGINT, 0), mk_col(LogicalType::BIGINT, 1)));
        CHECK_TRUE(CompilePhysicalExprNode(*gr_fn)->kind == ExprOpDispatchKind::GreatestLeast &&
                       CompilePhysicalExprNode(*ls_fn)->kind == ExprOpDispatchKind::GreatestLeast,
                   "greatest/least -> GreatestLeast");

        auto case_lit = make_uniq<BoundCaseExpression>(LogicalType::VARCHAR);
        BoundCaseCheck chk;
        chk.when_expr = mk_col(LogicalType::BOOLEAN, 0);
        chk.then_expr = mk_const(Value("alpha"));
        case_lit->case_checks.push_back(std::move(chk));
        case_lit->else_expr = mk_const(Value("beta"));
        auto p_case = CompilePhysicalExprNode(*case_lit);
        CHECK_TRUE(p_case && p_case->kind == ExprOpDispatchKind::CaseWhen &&
                       (p_case->flags & expr_plan_flags::kCaseLiteralStringEnum) != 0u,
                   "literal VARCHAR CASE -> CaseWhen + kCaseLiteralStringEnum");

        auto is_null_op = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
        is_null_op->children.push_back(mk_col(LogicalType::BIGINT, 0));
        auto p_isn = CompilePhysicalExprNode(*is_null_op);
        CHECK_TRUE(p_isn && p_isn->kind == ExprOpDispatchKind::VmProgram &&
                       (p_isn->flags & expr_plan_flags::kOpIsNull) != 0u,
                   "OPERATOR_IS_NULL -> VmProgram");
    }

    // 4. Function categories: VmProgram, DynamicString, UnicodeCase, Regex*, StringSimilarity,
    //    StripAccents, PrintfFormat, TemporalExt, NestedListStructMap, M6Longtail, AllowedMaskedHost
    {
        auto add_i128 = MakeSyntheticFn("+", LogicalType::HUGEINT,
                                        mk_args2(mk_col(LogicalType::HUGEINT, 0), mk_col(LogicalType::HUGEINT, 1)));
        auto p_vm = CompilePhysicalExprNode(*add_i128);
        CHECK_TRUE(p_vm && p_vm->kind == ExprOpDispatchKind::VmProgram &&
                       (p_vm->flags & expr_plan_flags::kVmUsesInt128) != 0u &&
                       (p_vm->flags & expr_plan_flags::kVmCheckedOverflow) != 0u,
                   "HUGEINT + -> VmProgram + I128 + CheckedOverflow");

        auto hash_fn = MakeSyntheticFn("hash", LogicalType::UBIGINT, mk_args1(mk_col(LogicalType::BIGINT, 0)));
        CHECK_TRUE(CompilePhysicalExprNode(*hash_fn)->kind == ExprOpDispatchKind::VmProgram,
                   "hash -> VmProgram");

        auto md5_fn = MakeSyntheticFn("md5", LogicalType::VARCHAR, mk_args1(mk_col(LogicalType::VARCHAR, 0)));
        auto p_md5 = CompilePhysicalExprNode(*md5_fn);
        CHECK_TRUE(p_md5 && p_md5->kind == ExprOpDispatchKind::DynamicString && p_md5->spec_id != 0u &&
                       dyn_dispatch::GetDynamicScalarSpecById(p_md5->spec_id) != nullptr &&
                       std::string(dyn_dispatch::GetDynamicScalarSpecById(p_md5->spec_id)->name) == "md5",
                   "md5 -> DynamicString with valid spec_id");

        auto urldec_fn = MakeSyntheticFn("url_decode", LogicalType::VARCHAR, mk_args1(mk_col(LogicalType::VARCHAR, 0)));
        auto p_ud = CompilePhysicalExprNode(*urldec_fn);
        CHECK_TRUE(p_ud && p_ud->kind == ExprOpDispatchKind::DynamicString && p_ud->spec_id != 0u,
                   "url_decode -> DynamicString with spec_id");

        auto concat_fn = MakeSyntheticFn("concat_ws", LogicalType::VARCHAR,
                                         mk_args3(mk_const(Value(",")), mk_col(LogicalType::VARCHAR, 0),
                                                  mk_col(LogicalType::VARCHAR, 1)));
        auto strftime_fn = MakeSyntheticFn("strftime", LogicalType::VARCHAR,
                                           mk_args2(mk_col(LogicalType::DATE, 0), mk_const(Value("%Y-%m"))));
        CHECK_TRUE(CompilePhysicalExprNode(*concat_fn)->kind == ExprOpDispatchKind::DynamicString &&
                       CompilePhysicalExprNode(*strftime_fn)->kind == ExprOpDispatchKind::DynamicString,
                   "concat_ws & strftime -> DynamicString");

        auto low_fn = MakeSyntheticFn("LCASE", LogicalType::VARCHAR, mk_args1(mk_col(LogicalType::VARCHAR, 0)));
        auto cf_fn = MakeSyntheticFn("casefold", LogicalType::VARCHAR, mk_args1(mk_col(LogicalType::VARCHAR, 0)));
        auto p_low = CompilePhysicalExprNode(*low_fn);
        CHECK_TRUE(p_low && p_low->kind == ExprOpDispatchKind::UnicodeCase && p_low->canonical_name == "lower" &&
                       CompilePhysicalExprNode(*cf_fn)->kind == ExprOpDispatchKind::UnicodeCase,
                   "LCASE/casefold -> UnicodeCase (canonicalized)");

        auto rx_ascii = MakeSyntheticFn("regexp_matches", LogicalType::BOOLEAN,
                                        mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("abc[0-9]+"))));
        auto rx_uni = MakeSyntheticFn("regexp_matches", LogicalType::BOOLEAN,
                                      mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("\xC3\xA9+"))));
        auto rx_all = MakeSyntheticFn("regexp_extract_all", LogicalType::LIST(LogicalType::VARCHAR),
                                      mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("[a-z]+"))));
        auto rx_rep = MakeSyntheticFn("regexp_replace", LogicalType::VARCHAR,
                                      mk_args3(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("foo")),
                                               mk_const(Value("bar"))));
        auto p_rxa = CompilePhysicalExprNode(*rx_ascii);
        auto p_rxu = CompilePhysicalExprNode(*rx_uni);
        CHECK_TRUE(p_rxa && p_rxa->kind == ExprOpDispatchKind::RegexNfa && p_rxa->const_arg_idx == 1,
                   "ASCII regexp_matches -> RegexNfa");
        CHECK_TRUE(p_rxu && p_rxu->kind == ExprOpDispatchKind::RegexUnicode &&
                       (p_rxu->flags & expr_plan_flags::kRegexHasNonAscii) != 0u,
                   "UTF-8 regexp_matches -> RegexUnicode");
        CHECK_TRUE(CompilePhysicalExprNode(*rx_all)->kind == ExprOpDispatchKind::RegexUnicode &&
                       CompilePhysicalExprNode(*rx_rep)->kind == ExprOpDispatchKind::RegexReplace,
                   "regexp_extract_all -> RegexUnicode & regexp_replace -> RegexReplace");

        auto jaro_fn = MakeSyntheticFn("jaro_winkler_similarity", LogicalType::DOUBLE,
                                       mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("needle"))));
        auto ham_fn = MakeSyntheticFn("mismatches", LogicalType::BIGINT,
                                      mk_args2(mk_const(Value("lhs")), mk_col(LogicalType::VARCHAR, 0)));
        auto p_jw = CompilePhysicalExprNode(*jaro_fn);
        auto p_hm = CompilePhysicalExprNode(*ham_fn);
        CHECK_TRUE(p_jw && p_jw->kind == ExprOpDispatchKind::StringSimilarity &&
                       p_jw->spec_id != 0u && p_jw->const_arg_idx == 1,
                   "jaro_winkler_similarity -> StringSimilarity + const_arg_idx=1");
        CHECK_TRUE(p_hm && p_hm->kind == ExprOpDispatchKind::StringSimilarity &&
                       p_hm->canonical_name == "hamming" && p_hm->const_arg_idx == 0,
                   "mismatches -> StringSimilarity (canonical hamming) + const_arg_idx=0");

        auto sa_fn = MakeSyntheticFn("strip_accents", LogicalType::VARCHAR, mk_args1(mk_col(LogicalType::VARCHAR, 0)));
        auto p_sa = CompilePhysicalExprNode(*sa_fn);
        CHECK_TRUE(p_sa && p_sa->kind == ExprOpDispatchKind::StripAccents && p_sa->spec_id != 0u,
                   "strip_accents -> StripAccents + spec_id");

        auto pf_fn = MakeSyntheticFn("printf", LogicalType::VARCHAR,
                                     mk_args2(mk_const(Value("%s")), mk_col(LogicalType::VARCHAR, 0)));
        auto p_pf = CompilePhysicalExprNode(*pf_fn);
        CHECK_TRUE(p_pf && p_pf->kind == ExprOpDispatchKind::PrintfFormat && p_pf->const_arg_idx == 0,
                   "printf -> PrintfFormat + const_arg_idx=0");

        auto tb_fn = MakeSyntheticFn("time_bucket", LogicalType::TIMESTAMP,
                                     mk_args2(mk_col(LogicalType::INTERVAL, 0), mk_col(LogicalType::TIMESTAMP, 1)));
        auto tz_fn = MakeSyntheticFn("timezone_hour", LogicalType::BIGINT,
                                     mk_args1(mk_col(LogicalType::TIMESTAMP_TZ, 0)));
        auto ty_fn = MakeSyntheticFn("to_millennia", LogicalType::INTERVAL,
                                     mk_args1(mk_col(LogicalType::BIGINT, 0)));
        auto mt_fn = MakeSyntheticFn("make_time", LogicalType::TIME,
                                     mk_args3(mk_col(LogicalType::BIGINT, 0), mk_col(LogicalType::BIGINT, 1),
                                              mk_col(LogicalType::DOUBLE, 2)));
        CHECK_TRUE(CompilePhysicalExprNode(*tb_fn)->kind == ExprOpDispatchKind::TemporalExt &&
                       CompilePhysicalExprNode(*tz_fn)->kind == ExprOpDispatchKind::TemporalExt &&
                       CompilePhysicalExprNode(*ty_fn)->kind == ExprOpDispatchKind::TemporalExt &&
                       CompilePhysicalExprNode(*mt_fn)->kind == ExprOpDispatchKind::TemporalExt,
                   "time_bucket/timezone_hour/to_millennia/make_time -> TemporalExt");

        auto le_fn = MakeSyntheticFn("list_extract", LogicalType::INTEGER,
                                     mk_args2(mk_col(LogicalType::LIST(LogicalType::INTEGER), 0),
                                              mk_const(Value::INTEGER(1))));
        auto lv_fn = MakeSyntheticFn("list_value", LogicalType::LIST(LogicalType::INTEGER),
                                     mk_args2(mk_const(Value::INTEGER(1)), mk_const(Value::INTEGER(2))));
        auto se_fn = MakeSyntheticFn("struct_extract", LogicalType::INTEGER,
                                     mk_args2(mk_col(LogicalType::STRUCT({{"a", LogicalType::INTEGER}}), 0),
                                              mk_const(Value("a"))));
        CHECK_TRUE(CompilePhysicalExprNode(*le_fn)->kind == ExprOpDispatchKind::NestedListStructMap &&
                       CompilePhysicalExprNode(*lv_fn)->kind == ExprOpDispatchKind::NestedListStructMap &&
                       CompilePhysicalExprNode(*se_fn)->kind == ExprOpDispatchKind::NestedListStructMap,
                   "list_extract/list_value/struct_extract -> NestedListStructMap");

        auto js_fn = MakeSyntheticFn("json_extract_string", LogicalType::VARCHAR,
                                     mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("$.a"))));
        auto tzdb_fn = MakeSyntheticFn("tzdb_offset", LogicalType::BIGINT,
                                       mk_args1(mk_col(LogicalType::TIMESTAMP_TZ, 0)));
        auto vec_fn = MakeSyntheticFn("array_cosine_distance", LogicalType::FLOAT,
                                      mk_args2(mk_col(LogicalType::ARRAY(LogicalType::FLOAT, 4), 0),
                                               mk_col(LogicalType::ARRAY(LogicalType::FLOAT, 4), 1)));
        auto lvec_fn = MakeSyntheticFn("list_cosine_distance", LogicalType::FLOAT,
                                       mk_args2(mk_col(LogicalType::LIST(LogicalType::FLOAT), 0),
                                                mk_col(LogicalType::LIST(LogicalType::FLOAT), 1)));
        CHECK_TRUE(CompilePhysicalExprNode(*js_fn)->kind == ExprOpDispatchKind::M6Longtail &&
                       CompilePhysicalExprNode(*tzdb_fn)->kind == ExprOpDispatchKind::M6Longtail &&
                       CompilePhysicalExprNode(*vec_fn)->kind == ExprOpDispatchKind::M6Longtail &&
                       CompilePhysicalExprNode(*lvec_fn)->kind == ExprOpDispatchKind::M6Longtail,
                   "json_*/tzdb_*/array_cosine_distance/list_cosine_distance -> M6Longtail");

        // Red-team guardrail: levenshtein & editdist3 MUST stay AllowedMaskedHost!
        auto lev_fn = MakeSyntheticFn("levenshtein", LogicalType::BIGINT,
                                      mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("cat"))));
        auto ed3_fn = MakeSyntheticFn("editdist3", LogicalType::BIGINT,
                                      mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("cat"))));
        auto p_lev = CompilePhysicalExprNode(*lev_fn);
        auto p_ed3 = CompilePhysicalExprNode(*ed3_fn);
        CHECK_TRUE(p_lev && p_lev->kind == ExprOpDispatchKind::AllowedMaskedHost &&
                       p_ed3 && p_ed3->kind == ExprOpDispatchKind::AllowedMaskedHost &&
                       p_ed3->canonical_name == "levenshtein" &&
                       plan::ClassifyExprGpuCapability(*lev_fn) == plan::ExprGpuCapability::ALLOWED_MASKED_HOST &&
                       plan::ClassifyExprGpuCapability(*ed3_fn) == plan::ExprGpuCapability::ALLOWED_MASKED_HOST,
                   "levenshtein & editdist3 strictly AllowedMaskedHost");

        // P1-1: Type-checked dynamic scalar spec matching (reject incompatible arg/ret types -> VmProgram)
        auto isfin_d = MakeSyntheticFn("isfinite", LogicalType::BOOLEAN, mk_args1(mk_col(LogicalType::DOUBLE, 0)));
        auto isinf_f = MakeSyntheticFn("isinf", LogicalType::BOOLEAN, mk_args1(mk_col(LogicalType::FLOAT, 0)));
        auto isfin_tsms = MakeSyntheticFn("isfinite", LogicalType::BOOLEAN, mk_args1(mk_col(LogicalType::TIMESTAMP_MS, 0)));
        auto isfin_ts = MakeSyntheticFn("isfinite", LogicalType::BOOLEAN, mk_args1(mk_col(LogicalType::TIMESTAMP, 0)));
        auto rnd_hi = MakeSyntheticFn("round", LogicalType::HUGEINT,
                                      mk_args2(mk_col(LogicalType::HUGEINT, 0), mk_const(Value::INTEGER(2))));
        auto rnd_u64 = MakeSyntheticFn("round", LogicalType::UBIGINT,
                                       mk_args2(mk_col(LogicalType::UBIGINT, 0), mk_const(Value::INTEGER(2))));
        auto hex_s = MakeSyntheticFn("hex", LogicalType::VARCHAR, mk_args1(mk_col(LogicalType::VARCHAR, 0)));
        auto hex_i = MakeSyntheticFn("hex", LogicalType::VARCHAR, mk_args1(mk_col(LogicalType::INTEGER, 0)));
        auto p_fd = CompilePhysicalExprNode(*isfin_d), p_if = CompilePhysicalExprNode(*isinf_f);
        auto p_fms = CompilePhysicalExprNode(*isfin_tsms), p_fts = CompilePhysicalExprNode(*isfin_ts);
        auto p_rhi = CompilePhysicalExprNode(*rnd_hi), p_ru64 = CompilePhysicalExprNode(*rnd_u64);
        auto p_hs = CompilePhysicalExprNode(*hex_s), p_hi = CompilePhysicalExprNode(*hex_i);
        CHECK_TRUE(p_fd->kind == ExprOpDispatchKind::VmProgram && p_fd->spec_id == 0u &&
                       p_if->kind == ExprOpDispatchKind::VmProgram && p_if->spec_id == 0u &&
                       p_fms->kind == ExprOpDispatchKind::VmProgram && p_fms->spec_id == 0u &&
                       p_fts->kind == ExprOpDispatchKind::TemporalExt && p_fts->spec_id != 0u,
                   "P1-1: isfinite/isinf(FLOAT|DOUBLE|TS_MS)->VmProgram, isfinite(TIMESTAMP)->TemporalExt+spec_id");
        CHECK_TRUE(p_rhi->kind == ExprOpDispatchKind::VmProgram && p_rhi->spec_id == 0u &&
                       p_ru64->kind == ExprOpDispatchKind::VmProgram && p_ru64->spec_id == 0u,
                   "P1-1: round(HUGEINT|UBIGINT, 2) -> VmProgram (spec_id=0)");
        CHECK_TRUE(p_hs->kind == ExprOpDispatchKind::DynamicString && p_hi->kind == ExprOpDispatchKind::DynamicString &&
                       p_hs->spec_id != 0u && p_hi->spec_id != 0u && p_hs->spec_id != p_hi->spec_id &&
                       dyn_dispatch::GetDynamicScalarSpecById(p_hs->spec_id)->arg_kinds[0] == dyn_dispatch::DYN_ARG_VARCHAR_OR_BLOB &&
                       dyn_dispatch::GetDynamicScalarSpecById(p_hi->spec_id)->arg_kinds[0] == dyn_dispatch::DYN_ARG_INT_OR_HUGE,
                   "P1-1: hex(VARCHAR) vs hex(INT) resolve distinct typed spec_ids");

        // P1-2: StringSimilarity (const, col), (col, const), (const, const), (col, 'c', 0.5), (NULL, 'c')
        auto sim_cc = MakeSyntheticFn("jaro_similarity", LogicalType::DOUBLE,
                                      mk_args2(mk_const(Value("a")), mk_const(Value("b"))));
        auto sim_cut = MakeSyntheticFn("jaro_winkler_similarity", LogicalType::DOUBLE,
                                       mk_args3(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("c")),
                                                mk_const(Value::DOUBLE(0.5))));
        auto sim_nul = MakeSyntheticFn("jaro_similarity", LogicalType::DOUBLE,
                                       mk_args2(mk_const(Value(LogicalType::VARCHAR)), mk_const(Value("c"))));
        auto p_scc = CompilePhysicalExprNode(*sim_cc), p_scut = CompilePhysicalExprNode(*sim_cut);
        auto p_snul = CompilePhysicalExprNode(*sim_nul);
        CHECK_TRUE(p_scc->const_arg_idx == -1 && (p_scc->flags & expr_plan_flags::kHasConstArg) == 0u &&
                       p_scut->const_arg_idx == 1 && (p_scut->flags & expr_plan_flags::kSimConstCutoff) != 0u &&
                       (p_snul->flags & expr_plan_flags::kSimHasNullConst) != 0u,
                   "P1-2: StringSimilarity broadcast const_arg_idx, kSimConstCutoff, kSimHasNullConst");

        // P1-5: similar_to / not_similar_to ALWAYS RegexNfa even with non-ASCII pattern
        auto sim_utf8 = MakeSyntheticFn("similar_to", LogicalType::BOOLEAN,
                                        mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("caf\xC3\xA9%"))));
        auto nsim_utf8 = MakeSyntheticFn("not_similar_to", LogicalType::BOOLEAN,
                                         mk_args2(mk_col(LogicalType::VARCHAR, 0), mk_const(Value("caf\xC3\xA9%"))));
        auto p_su8 = CompilePhysicalExprNode(*sim_utf8), p_nsu8 = CompilePhysicalExprNode(*nsim_utf8);
        CHECK_TRUE(p_su8->kind == ExprOpDispatchKind::RegexNfa && p_su8->const_arg_idx == 1 &&
                       (p_su8->flags & expr_plan_flags::kRegexHasNonAscii) != 0u &&
                       p_nsu8->kind == ExprOpDispatchKind::RegexNfa &&
                       (p_nsu8->flags & expr_plan_flags::kRegexNegated) != 0u,
                   "P1-5: similar_to/not_similar_to with UTF-8 pattern -> RegexNfa");
    }

    std::cout << "[PASS] ZT-02 PhysicalExprPlan 26-kind dispatch classification" << std::endl;
}

void TestTreeCompilationPipelinePropagationAndMatchers() {
    using namespace duckdb;
    using namespace duckdb::tenzza;

    // 1. Build representative Scan -> Filter -> Projection -> Aggregate tree
    auto make_tree = []() -> shared_ptr<ExecNode> {
        auto scan = make_shared_ptr<ExecNode>();
        scan->kind = ExecNodeKind::SEQ_SCAN;
        scan->table_index = 1;
        scan->output_bindings = {ColumnBinding(1, 0), ColumnBinding(1, 1), ColumnBinding(1, 2)};
        scan->output_types = {LogicalType::INTEGER, LogicalType::BIGINT, LogicalType::VARCHAR};
        scan->estimated_cardinality = 50000ULL;
        scan->has_estimated_cardinality = true;

        auto flt = make_shared_ptr<ExecNode>();
        flt->kind = ExecNodeKind::FILTER;
        flt->children.push_back(scan);
        flt->output_bindings = scan->output_bindings;
        flt->output_types = scan->output_types;
        flt->expressions.push_back(make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_GREATERTHAN,
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1, 0)),
            make_uniq<BoundConstantExpression>(Value::INTEGER(10))));

        auto proj = make_shared_ptr<ExecNode>();
        proj->kind = ExecNodeKind::PROJECTION;
        proj->table_index = 2;
        proj->children.push_back(flt);
        proj->output_bindings = {ColumnBinding(2, 0), ColumnBinding(2, 1)};
        proj->output_types = {LogicalType::BIGINT, LogicalType::VARCHAR};
        {
            vector<unique_ptr<Expression>> a;
            a.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(1, 1)));
            a.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(2)));
            proj->expressions.push_back(MakeSyntheticFn("*", LogicalType::BIGINT, std::move(a)));
        }
        {
            vector<unique_ptr<Expression>> a;
            a.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1, 2)));
            proj->expressions.push_back(MakeSyntheticFn("lower", LogicalType::VARCHAR, std::move(a)));
        }

        auto agg = make_shared_ptr<ExecNode>();
        agg->kind = ExecNodeKind::AGGREGATE;
        agg->group_index = 3;
        agg->aggregate_index = 4;
        agg->children.push_back(proj);
        agg->output_bindings = {ColumnBinding(3, 0)};
        agg->output_types = {LogicalType::VARCHAR};
        agg->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(2, 1)));
        return agg;
    };

    {
        shared_ptr<ExecNode> root = make_tree();
        std::string err;
        CHECK_TRUE(RunExecTreePostOptimizerWithTelemetry(nullptr, *root, 0, ExecutionTier::Tier2Spec,
                                                         "", {}, nullptr, nullptr, &err),
                   "RunExecTreePostOptimizerWithTelemetry succeeded: " + err);
        CHECK_TRUE(VerifyExecTreePhysicalExprPlans(*root, &err),
                   "VerifyExecTreePhysicalExprPlans passed: " + err);
        const ExecNode &proj = *root->children[0];
        const CompiledExprNode *cn0 = FindCompiledExprInNode(proj, proj.expressions[0].get());
        const CompiledExprNode *cn1 = FindCompiledExprInNode(proj, proj.expressions[1].get());
        CHECK_TRUE(cn0 != nullptr && cn0->kind == ExprOpDispatchKind::VmProgram &&
                       cn1 != nullptr && cn1->kind == ExprOpDispatchKind::UnicodeCase,
                   "FindCompiledExprInNode matches post-optimizer compiled exprs");

        // Propagate into GpuPipelineGraph via pipeline_builder
        GpuPipelineGraph graph;
        CHECK_TRUE(BuildGpuPipelineGraph(*root, graph) && !graph.stages.empty(),
                   "BuildGpuPipelineGraph succeeded");
        size_t checked_nodes = 0u;
        for (size_t s = 0u; s < graph.stages.size(); ++s) {
            const GpuPipelineStage &st = graph.stages[s];
            CHECK_TRUE(st.nodes.size() == st.physical_nodes.size(),
                       "pipeline stage nodes and physical_nodes aligned 1:1");
            for (size_t j = 0u; j < st.physical_nodes.size(); ++j) {
                CHECK_TRUE(st.physical_nodes[j] == &st.nodes[j]->phys_plan &&
                               st.physical_nodes[j]->expr_plan != nullptr &&
                               st.physical_nodes[j]->expr_plan->compiled,
                           "pipeline stage faithfully propagates phys_plan & compiled expr_plan");
                ++checked_nodes;
            }
            CHECK_TRUE(st.description.find("expr=1") != std::string::npos,
                       "stage description includes compiled expr_plan attribution");
        }
        CHECK_TRUE(checked_nodes == 4u, "all 4 ExecNodes propagated into pipeline stages");

        // Verify fail-closed OwnerComponent::PlannerLower stamping on unclassified expr
        ExecNode bad_node;
        bad_node.kind = ExecNodeKind::PROJECTION;
        vector<unique_ptr<Expression>> uargs;
        uargs.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
        bad_node.expressions.push_back(MakeSyntheticFn("totally_unknown_udf_xyz", LogicalType::INTEGER, std::move(uargs)));
        std::string bad_err;
        CHECK_TRUE(!CompilePhysicalExprPlanForNode(bad_node, &bad_err) &&
                       bad_node.phys_plan.owner_component == OwnerComponent::PlannerLower &&
                       bad_err.find("[OWNER:PLANNER_LOWER]") != std::string::npos,
                   "Unclassified expr stamps OwnerComponent::PlannerLower");

        // P1-4: Nested CONJUNCTION_AND(IS_NOT_NULL, EXPRESSION_FILTER) inside TableFilterSet
        ExecNode tf_scan;
        tf_scan.kind = ExecNodeKind::SEQ_SCAN;
        tf_scan.table_filters = make_uniq<TableFilterSet>();
        auto conj_and = make_uniq<ConjunctionAndFilter>();
        conj_and->child_filters.push_back(make_uniq<IsNotNullFilter>());
        auto embedded_expr = make_uniq<BoundComparisonExpression>(
            ExpressionType::COMPARE_EQUAL,
            make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0),
            make_uniq<BoundConstantExpression>(Value::INTEGER(99)));
        const Expression *embedded_ptr = embedded_expr.get();
        conj_and->child_filters.push_back(make_uniq<ExpressionFilter>(std::move(embedded_expr)));
        tf_scan.table_filters->filters[0] = std::move(conj_and);
        CHECK_TRUE(CompilePhysicalExprPlanForNode(tf_scan) &&
                       FindCompiledExprInNode(tf_scan, embedded_ptr) != nullptr &&
                       FindCompiledExprInNode(tf_scan, embedded_ptr)->kind == ExprOpDispatchKind::Comparison,
                   "P1-4: nested CONJUNCTION_AND(IS_NOT_NULL, EXPRESSION_FILTER) compiled & found");
    }

    // 2. Relocated pure-planner static AST matchers
    {
        uint32_t sep_k = 99u;
        CHECK_TRUE(ResolvePathSepKind(nullptr, *make_uniq<BoundConstantExpression>(Value("backslash")), sep_k) && sep_k == 2u,
                   "ResolvePathSepKind('backslash') == 2");
        CHECK_TRUE(ResolvePathSepKind(nullptr, *make_uniq<BoundConstantExpression>(Value("system")), sep_k) && sep_k == 1u,
                   "ResolvePathSepKind('system') == 1");
        CHECK_TRUE(ResolvePathSepKind(nullptr, *make_uniq<BoundConstantExpression>(Value(LogicalType::SQLNULL)), sep_k) && sep_k == 0u,
                   "ResolvePathSepKind(NULL) == 0");

        uint8_t htag = 255u;
        CHECK_TRUE(ResolveHashArgTag(LogicalType::BIGINT, htag) && htag == 0u, "ResolveHashArgTag(BIGINT)==0");
        CHECK_TRUE(ResolveHashArgTag(LogicalType::VARCHAR, htag) && htag == 1u, "ResolveHashArgTag(VARCHAR)==1");
        CHECK_TRUE(ResolveHashArgTag(LogicalType::UHUGEINT, htag) && htag == 2u, "ResolveHashArgTag(UHUGEINT)==2");
        CHECK_TRUE(ResolveHashArgTag(LogicalType::INTERVAL, htag) && htag == 3u, "ResolveHashArgTag(INTERVAL)==3");
        CHECK_TRUE(ResolveHashArgTag(LogicalType::SQLNULL, htag) && htag == 4u, "ResolveHashArgTag(SQLNULL)==4");
        CHECK_TRUE(ResolveHashArgTag(LogicalType::DECIMAL(4, 1), htag) && htag == 5u, "ResolveHashArgTag(DEC4)==5");
        CHECK_TRUE(ResolveHashArgTag(LogicalType::DECIMAL(9, 2), htag) && htag == 6u, "ResolveHashArgTag(DEC9)==6");

        vector<unique_ptr<Expression>> row_args;
        row_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1, 0)));
        row_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1, 1)));
        auto row_fn = MakeSyntheticFn(
            "row", LogicalType::STRUCT({{"a", LogicalType::INTEGER}, {"b", LogicalType::VARCHAR}}),
            std::move(row_args));
        std::vector<const Expression *> fields;
        CHECK_TRUE(MatchRowStructPackExpr(*row_fn, fields) && fields.size() == 2u,
                   "MatchRowStructPackExpr matches 2-field row(...)");

        vector<unique_ptr<Expression>> ext_args;
        ext_args.push_back(make_uniq<BoundConstantExpression>(Value("month")));
        ext_args.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::DATE, ColumnBinding(1, 0)));
        auto ext_fn = MakeSyntheticFn("date_part", LogicalType::BIGINT, std::move(ext_args));
        PlannerSmallDomainExtractSpec sd_spec;
        CHECK_TRUE(MatchSmallDomainExtractExpr(*ext_fn, sd_spec) && sd_spec.active &&
                       sd_spec.est_max_ndv == 13ULL && sd_spec.narrow_dtype == TENZZA_DTYPE_U8,
                   "MatchSmallDomainExtractExpr matches date_part('month', date)");

        bool is_n = false;
        int64_t iv = 0LL;
        auto cast_i64 = make_uniq<BoundCastExpression>(
            make_uniq<BoundConstantExpression>(Value::INTEGER(77)), LogicalType::BIGINT,
            BoundCastInfo(nullptr), false);
        CHECK_TRUE(ExtractConstInt64Value(*cast_i64, is_n, iv) && !is_n && iv == 77LL,
                   "ExtractConstInt64Value unwraps CAST(77 AS BIGINT)");

        // P1-3: UBIGINT bounds, narrowing/sign-changing cast rejection, and foldable CAST('42' AS INT)
        CHECK_TRUE(ExtractConstInt64Value(*make_uniq<BoundConstantExpression>(Value::UBIGINT(123456ULL)), is_n, iv) &&
                       !is_n && iv == 123456LL,
                   "P1-3: ExtractConstInt64Value accepts in-range UBIGINT");
        CHECK_TRUE(!ExtractConstInt64Value(*make_uniq<BoundConstantExpression>(
                                               Value::UBIGINT(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)),
                                           is_n, iv),
                   "P1-3: ExtractConstInt64Value rejects UBIGINT > INT64_MAX");
        auto bad_sign_cast = make_uniq<BoundCastExpression>(
            make_uniq<BoundConstantExpression>(Value::INTEGER(-1)), LogicalType::UBIGINT,
            BoundCastInfo(nullptr), false);
        auto bad_narrow_cast = make_uniq<BoundCastExpression>(
            make_uniq<BoundConstantExpression>(Value::INTEGER(1000)), LogicalType::TINYINT,
            BoundCastInfo(nullptr), false);
        CHECK_TRUE(!ExtractConstInt64Value(*bad_sign_cast, is_n, iv) &&
                       !ExtractConstInt64Value(*bad_narrow_cast, is_n, iv),
                   "P1-3: ExtractConstInt64Value rejects sign-changing & narrowing casts");

        std::string sv;
        CHECK_TRUE(ExtractConstVarcharValue(*make_uniq<BoundConstantExpression>(Value("hello")), is_n, sv) &&
                       !is_n && sv == "hello",
                   "ExtractConstVarcharValue extracts 'hello'");

        LogicalType fixed_t;
        auto wide_cast = make_uniq<BoundCastExpression>(
            make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(1, 0)),
            LogicalType::BIGINT, BoundCastInfo(nullptr), false);
        CHECK_TRUE(ExtractSimpleFixedColType(*wide_cast, fixed_t, true) && fixed_t.id() == LogicalTypeId::INTEGER,
                   "ExtractSimpleFixedColType unwraps safe widening cast");
        CHECK_TRUE(!ExtractSimpleFixedColType(*make_uniq<BoundColumnRefExpression>(LogicalType::VARCHAR, ColumnBinding(1, 0)),
                                              fixed_t, true),
                   "ExtractSimpleFixedColType rejects VARCHAR");

        // ExtractDirectStringPredOp & P1-3 foldable CAST('42' AS INTEGER) via bound DuckDB context
        DuckDB db(nullptr);
        Connection con(db);
        CHECK_TRUE(!con.Query("CREATE TABLE t_spred (s VARCHAR, n INTEGER)")->HasError(), "create t_spred");
        con.BeginTransaction();
        {
            auto fold_cast = BoundCastExpression::AddCastToType(
                *con.context, make_uniq<BoundConstantExpression>(Value("42")), LogicalType::INTEGER, false);
            CHECK_TRUE(ExtractConstInt64Value(*fold_cast, is_n, iv, con.context.get()) && !is_n && iv == 42LL,
                       "P1-3: ExtractConstInt64Value folds CAST('42' AS INTEGER) via ClientContext");
            auto plan = PlanSql(con, "SELECT s FROM t_spred WHERE s LIKE '%hello%'", false);
            const LogicalOperator *flt_op = FindFirstOp(plan.get(), LogicalOperatorType::LOGICAL_FILTER);
            CHECK_TRUE(flt_op != nullptr && !flt_op->expressions.empty(), "found filter for string pred");
            if (flt_op != nullptr && !flt_op->expressions.empty()) {
                const auto ch_binds = flt_op->children[0]->GetColumnBindings();
                std::vector<LogicalType> in_types(flt_op->children[0]->types.begin(),
                                                  flt_op->children[0]->types.end());
                std::unordered_map<uint64_t, size_t> bmap;
                for (size_t i = 0u; i < ch_binds.size(); ++i) {
                    bmap[(static_cast<uint64_t>(ch_binds[i].table_index) << 32u) |
                         static_cast<uint64_t>(ch_binds[i].column_index)] = i;
                }
                size_t slot = 999u;
                LoweredStringOp sop;
                CHECK_TRUE(ExtractDirectStringPredOp(*flt_op->expressions[0], in_types, bmap, slot, sop) &&
                               slot < in_types.size() && sop.op_kind == TENZZA_STR_OP_CONTAINS,
                           "ExtractDirectStringPredOp extracts LIKE '%hello%'");
            }
            auto plan2 = PlanSql(con, "SELECT s FROM t_spred WHERE NOT (s = 'bar')", false);
            const LogicalOperator *flt2 = FindFirstOp(plan2.get(), LogicalOperatorType::LOGICAL_FILTER);
            CHECK_TRUE(flt2 != nullptr && !flt2->expressions.empty(), "found filter for NOT eq pred");
            if (flt2 != nullptr && !flt2->expressions.empty()) {
                const auto ch_binds = flt2->children[0]->GetColumnBindings();
                std::vector<LogicalType> in_types(flt2->children[0]->types.begin(),
                                                  flt2->children[0]->types.end());
                std::unordered_map<uint64_t, size_t> bmap;
                for (size_t i = 0u; i < ch_binds.size(); ++i) {
                    bmap[(static_cast<uint64_t>(ch_binds[i].table_index) << 32u) |
                         static_cast<uint64_t>(ch_binds[i].column_index)] = i;
                }
                size_t slot = 999u;
                LoweredStringOp sop;
                CHECK_TRUE(ExtractDirectStringPredOp(*flt2->expressions[0], in_types, bmap, slot, sop) &&
                               slot < in_types.size() && sop.op_kind == TENZZA_STR_OP_NEQ,
                           "ExtractDirectStringPredOp inverts NOT (s = 'bar') -> NEQ");
            }
        }
        con.Rollback();

        // AnalyzeSipProbeTzdbPlan cleanly rejects non-TZDB scan with zero executor/ coupling
        ExecNode empty_scan;
        empty_scan.kind = ExecNodeKind::SEQ_SCAN;
        PlannerSipProbeTzdbPlan sip_plan;
        CHECK_TRUE(!AnalyzeSipProbeTzdbPlan(empty_scan, sip_plan) && !sip_plan.valid,
                   "AnalyzeSipProbeTzdbPlan returns false on non-TZDB scan");
    }

    // 3. Planning latency sanity (SC-05: median < 300 us)
    {
        shared_ptr<ExecNode> bench_root = make_tree();
        std::vector<double> us_samples;
        us_samples.reserve(101u);
        for (int iter = 0; iter < 101; ++iter) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)CompilePhysicalExprPlansForTree(*bench_root);
            GpuPipelineGraph g;
            (void)BuildGpuPipelineGraph(*bench_root, g);
            const auto t1 = std::chrono::steady_clock::now();
            const double us =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            us_samples.push_back(us);
        }
        std::sort(us_samples.begin(), us_samples.end());
        const double median_us = us_samples[us_samples.size() / 2u];
        CHECK_TRUE(median_us < 300.0,
                   "ZT-02 planning median latency < 300 us (actual=" +
                       std::to_string(median_us) + " us)");
        std::cout << "[PASS] ZT-02 tree compile + pipeline propagation + matchers (median="
                  << median_us << " us)" << std::endl;
    }
}

} // namespace

int main() {
    TestSqlExpressionLowering();
    TestMandatoryCollationGuard();
    TestExceptionMapping();
    TestVariantHintsAndProgramLimits();
    TestRegistryWiringAndLazyBridge();
    TestCompressedMaterializationIntegralLowering();
    TestGeneralMathBitwiseNullSafeTemporalLowering();
    TestWave2OpcodesAndStringOpsLowering();
    TestPhysicalExprPlannerDispatchKinds();
    duckdb::tenzza::TestSqlTryPlanCompilation(CheckTrue);
    duckdb::tenzza::TestDictWeightedAndGroupCapPlans(CheckTrue);
    TestTreeCompilationPipelinePropagationAndMatchers();
    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s) failed" << std::endl;
        return 1;
    }
    std::cout << "OK: all ExprProgramLowerer & S1..S5/E1..E4 C++11 unit tests passed" << std::endl;
    return 0;
}
