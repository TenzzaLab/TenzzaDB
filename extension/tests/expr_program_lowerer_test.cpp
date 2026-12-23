// SPDX-License-Identifier: Apache-2.0
// Standalone strict -std=c++11 unit tests for ExprProgramLowerer, mandatory binary
// collation fail-closed guard, OutOfRangeException status mapping, and S1..S5 / E1..E4
// KernelRegistry + lazy dlsym bridge.

#include "planner/expr_program_lowerer.hpp"
#include "planner/kernel_registry.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/planner.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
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
    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s) failed" << std::endl;
        return 1;
    }
    std::cout << "OK: all ExprProgramLowerer & S1..S5/E1..E4 C++11 unit tests passed" << std::endl;
    return 0;
}
