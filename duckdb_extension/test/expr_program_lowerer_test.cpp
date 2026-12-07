// SPDX-License-Identifier: Apache-2.0
// Standalone strict -std=c++11 unit tests for ExprProgramLowerer, mandatory binary
// collation fail-closed guard, OutOfRangeException status mapping, and S1..S5 / E1..E4
// KernelRegistry + lazy dlsym bridge.

#include "planner/expr_program_lowerer.hpp"
#include "runtime/kernel_registry.hpp"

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

bool ProgramHasOpcode(const TqexExprProgramDesc &prog, TqexExprOp op) {
    for (uint16_t i = 0; i < prog.num_instructions; ++i) {
        if (static_cast<TqexExprOp>(prog.instructions[i].opcode) == op) {
            return true;
        }
    }
    return false;
}

bool ProgramHasFlagBit(const TqexExprProgramDesc &prog, uint8_t flag_bit) {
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
    using namespace duckdb::tqex;

    CHECK_TRUE(sizeof(TqexExprProgramDesc) <= TQEX_EXPR_MAX_PROGRAM_BYTES,
               "TqexExprProgramDesc strictly fits <= 2048 bytes");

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
                           lowered.program.num_instructions <= TQEX_EXPR_MAX_INSTRUCTIONS,
                       "WHERE program instruction count within <= 64");
            CHECK_TRUE(lowered.program.max_live_regs <= TQEX_EXPR_MAX_REGISTERS,
                       "WHERE program fits E3 register budget (<= 16)");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TQEX_EOP_AND), "WHERE emits AND");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TQEX_EOP_OR), "WHERE emits OR");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TQEX_EOP_NOT), "WHERE emits NOT");
            CHECK_TRUE(ProgramHasOpcode(lowered.program, TQEX_EOP_IS_NOT_NULL),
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

            const TqexExprOp expected_ops[7] = {
                TQEX_EOP_CASE_WHEN, TQEX_EOP_COALESCE, TQEX_EOP_NULLIF,
                TQEX_EOP_INT_DIV,   TQEX_EOP_MOD,      TQEX_EOP_ABS,
                TQEX_EOP_DIVIDE,
            };
            for (size_t i = 0; i < 7u; ++i) {
                const LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*proj.expressions[i]);
                CHECK_TRUE(lp.ok, "expr[" + std::to_string(i) + "] lowered: " + lp.error);
                CHECK_TRUE(ProgramHasOpcode(lp.program, expected_ops[i]),
                           "expr[" + std::to_string(i) + "] emitted expected opcode");
                CHECK_TRUE(lp.program.max_live_regs <= TQEX_EXPR_MAX_REGISTERS,
                           "expr[" + std::to_string(i) + "] fits <= 16 live regs");
            }
            const LoweredExprProgram case_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[0]);
            CHECK_TRUE(ProgramHasOpcode(case_lp.program, TQEX_EOP_NEG),
                       "CASE ELSE branch emitted unary NEG");
            CHECK_TRUE(ProgramHasFlagBit(case_lp.program,
                                         static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)),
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

            CHECK_TRUE(d18_add.ok && ProgramHasOpcode(d18_add.program, TQEX_EOP_DECIMAL_ADD) &&
                           !d18_add.uses_int128,
                       "DECIMAL(18,2) + emits DECIMAL_ADD without INT128");
            CHECK_TRUE(d18_mul.ok && ProgramHasOpcode(d18_mul.program, TQEX_EOP_DECIMAL_MULTIPLY),
                       "DECIMAL(18,2) * emits DECIMAL_MULTIPLY");
            CHECK_TRUE(d38_add.ok && ProgramHasOpcode(d38_add.program, TQEX_EOP_DECIMAL128_ADD) &&
                           d38_add.uses_int128 &&
                           (d38_add.program.flags & TQEX_EXPR_PROG_FLAG_USES_INT128) != 0u &&
                           d38_add.recommended_expr_variant == TQEX_EXPR_VARIANT_E4_MICROTILE,
                       "DECIMAL(38,4) + emits DECIMAL128_ADD and recommends E4_MICROTILE");
            CHECK_TRUE(d38_sub.ok && ProgramHasOpcode(d38_sub.program, TQEX_EOP_DECIMAL128_SUB) &&
                           d38_sub.recommended_expr_variant == TQEX_EXPR_VARIANT_E4_MICROTILE,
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
                const TqexLikePatternDesc desc = op.BuildLikeDesc();
                CHECK_TRUE(op.op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT &&
                               desc.num_segments == 3u && desc.anchored_start == 0u &&
                               desc.anchored_end == 0u && desc.negated == 0u &&
                               desc.collation_is_non_binary == 0u &&
                               desc.total_pattern_bytes == 3u,
                           "multi-% LIKE '%a%b%c%' parsed into 3 unanchored segments");
                CHECK_TRUE(op.recommended_variant == TQEX_STR_VARIANT_S1_COMPRESSED,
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
                           strlen_lp.string_ops[0].op_kind == TQEX_STR_OP_STRLEN_BYTES,
                       "STRLEN lowered to TQEX_STR_OP_STRLEN_BYTES");

            const LoweredExprProgram len_lp =
                ExprProgramLowerer::LowerExpression(*proj.expressions[4]);
            CHECK_TRUE(len_lp.ok && len_lp.string_ops.size() == 1u &&
                           len_lp.string_ops[0].op_kind == TQEX_STR_OP_LENGTH_UTF8,
                       "LENGTH lowered to TQEX_STR_OP_LENGTH_UTF8");

            const LoweredExprProgram sub3 =
                ExprProgramLowerer::LowerExpression(*proj.expressions[5]);
            CHECK_TRUE(sub3.ok && ProgramHasOpcode(sub3.program, TQEX_EOP_STRING_SUBSTR) &&
                           sub3.produces_varchar &&
                           (sub3.program.flags & TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u &&
                           sub3.recommended_expr_variant == TQEX_EXPR_VARIANT_E4_MICROTILE &&
                           sub3.string_ops.size() == 1u && sub3.string_ops[0].has_slice_desc &&
                           sub3.string_ops[0].slice_desc.start_pos == 2 &&
                           sub3.string_ops[0].slice_desc.slice_len == 4 &&
                           sub3.string_ops[0].slice_desc.is_utf8 == 1u,
                       "SUBSTRING(label, 2, 4) lowered with TqexStringSliceDesc & E4_MICROTILE");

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
                           p_pre.string_ops[0].op_kind == TQEX_STR_OP_PREFIX,
                       "prefix lowered cleanly");
            CHECK_TRUE(p_suf.ok && p_suf.string_ops.size() == 1u &&
                           p_suf.string_ops[0].op_kind == TQEX_STR_OP_SUFFIX,
                       "suffix lowered cleanly");
            CHECK_TRUE(p_con.ok && p_con.string_ops.size() == 1u &&
                           p_con.string_ops[0].op_kind == TQEX_STR_OP_CONTAINS,
                       "contains lowered cleanly");
            CHECK_TRUE(p_yr.ok && ProgramHasOpcode(p_yr.program, TQEX_EOP_EXTRACT_YEAR) &&
                           p_yr.recommended_expr_variant == TQEX_EXPR_VARIANT_E2_TILELANG_AOT,
                       "EXTRACT(YEAR FROM d_day) lowered & recommends E2_TILELANG_AOT");
            CHECK_TRUE(p_min.ok && ProgramHasOpcode(p_min.program, TQEX_EOP_EXTRACT_MINUTE),
                       "EXTRACT(MINUTE FROM t_ts) lowered");
            CHECK_TRUE(p_tr.ok && ProgramHasOpcode(p_tr.program, TQEX_EOP_DATE_TRUNC_MINUTE) &&
                           p_tr.recommended_expr_variant == TQEX_EXPR_VARIANT_E2_TILELANG_AOT,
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
                    ProgramHasOpcode(agg_progs[i].program, TQEX_EOP_CASE_WHEN)) {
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
                           ProgramHasOpcode(jr.program, TQEX_EOP_GREATER_THAN),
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
    using namespace duckdb::tqex;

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
            CHECK_TRUE(lp.fail_code == static_cast<int32_t>(TQEX_STRING_ERR_NON_BINARY_COLLATION),
                       std::string("collation query ") + std::to_string(q) +
                           " fail_code == TQEX_STRING_ERR_NON_BINARY_COLLATION (got " +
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
                                   static_cast<int32_t>(TQEX_STRING_ERR_NON_BINARY_COLLATION) &&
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
        CHECK_TRUE(!ok && fail_code == static_cast<int32_t>(TQEX_STRING_ERR_NON_BINARY_COLLATION) &&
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
    using namespace duckdb::tqex;

    bool threw_ok = false;
    try {
        MapExprEngineStatusToDuckDBException(TQEX_EXPR_OK, "noop");
    } catch (...) {
        threw_ok = true;
    }
    CHECK_TRUE(!threw_ok, "TQEX_EXPR_OK must not throw");

    bool caught_out_of_range = false;
    try {
        MapExprEngineStatusToDuckDBException(TQEX_EXPR_OVERFLOW_OUT_OF_RANGE, "int64_add");
    } catch (const OutOfRangeException &) {
        caught_out_of_range = true;
    } catch (...) {
        caught_out_of_range = false;
    }
    CHECK_TRUE(caught_out_of_range,
               "TQEX_EXPR_OVERFLOW_OUT_OF_RANGE maps to duckdb::OutOfRangeException");

    bool caught_expr_coll = false;
    try {
        MapExprEngineStatusToDuckDBException(TQEX_EXPR_ERR_NON_BINARY_COLLATION, "coll_expr");
    } catch (const NotImplementedException &) {
        caught_expr_coll = true;
    } catch (...) {
        caught_expr_coll = false;
    }
    CHECK_TRUE(caught_expr_coll,
               "TQEX_EXPR_ERR_NON_BINARY_COLLATION maps to fail-closed NotImplementedException");

    bool caught_str_coll = false;
    try {
        MapStringEngineStatusToDuckDBException(TQEX_STRING_ERR_NON_BINARY_COLLATION, "coll_str");
    } catch (const NotImplementedException &) {
        caught_str_coll = true;
    } catch (...) {
        caught_str_coll = false;
    }
    CHECK_TRUE(caught_str_coll,
               "TQEX_STRING_ERR_NON_BINARY_COLLATION maps to fail-closed NotImplementedException");

    std::cout << "[PASS] Overflow & collation exception mapping" << std::endl;
}

// ============================================================================
// Test 4: Variant Recommendations, Wide DAG (>16 live regs), & Program Limits
// ============================================================================

void TestVariantHintsAndProgramLimits() {
    using namespace duckdb;
    using namespace duckdb::tqex;

    // Wide DAG: 20-arg COALESCE over 20 distinct columns -> >16 live registers?
    // Actually COALESCE folds left-to-right; to force >16 simultaneously live registers,
    // construct a right-heavy balanced/deep tree or check RecommendExprVariant directly
    // PLUS a 70-arg COALESCE that exceeds TQEX_EXPR_MAX_INSTRUCTIONS (64).
    {
        // Program exceeding 64 instructions fails closed with TQEX_EXPR_ERR_PROGRAM_TOO_LARGE.
        unique_ptr<BoundOperatorExpression> huge_coalesce =
            make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_COALESCE,
                                               LogicalType::BIGINT);
        for (idx_t i = 0; i < 40; ++i) {
            huge_coalesce->children.push_back(
                make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(0, i)));
        }
        const LoweredExprProgram too_big = ExprProgramLowerer::LowerExpression(*huge_coalesce);
        CHECK_TRUE(!too_big.ok &&
                       too_big.fail_code == static_cast<int32_t>(TQEX_EXPR_ERR_PROGRAM_TOO_LARGE),
                   ">64 instruction program fails closed with TQEX_EXPR_ERR_PROGRAM_TOO_LARGE");
    }

    // Explicit variant recommendation checks across E1..E4 and S1..S5.
    {
        TqexExprProgramDesc wide_prog;
        std::memset(&wide_prog, 0, sizeof(wide_prog));
        wide_prog.max_live_regs = 20u;
        ExprLoweringOptions opts;
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(wide_prog, opts, false, false) ==
                       TQEX_EXPR_VARIANT_E4_MICROTILE,
                   "max_live_regs > 16 recommends E4_MICROTILE");

        TqexExprProgramDesc affine_prog;
        std::memset(&affine_prog, 0, sizeof(affine_prog));
        affine_prog.max_live_regs = 4u;
        opts.is_compressed_storage = true;
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(affine_prog, opts, true, false) ==
                       TQEX_EXPR_VARIANT_E1_LIFT,
                   "compressed pure affine recommends E1_LIFT");

        opts.is_compressed_storage = false;
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(affine_prog, opts, false, true) ==
                       TQEX_EXPR_VARIANT_E2_TILELANG_AOT,
                   "AOT template recommends E2_TILELANG_AOT");
        CHECK_TRUE(ExprProgramLowerer::RecommendExprVariant(affine_prog, opts, false, false) ==
                       TQEX_EXPR_VARIANT_E3_BYTECODE_VM,
                   "general <=16-reg expr recommends E3_BYTECODE_VM");

        LoweredStringOp sop;
        ExprLoweringOptions sopts;
        sop.op_kind = TQEX_STR_OP_CONTAINS;
        sopts.is_compressed_storage = true;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TQEX_STR_VARIANT_S1_COMPRESSED,
                   "compressed CONTAINS recommends S1_COMPRESSED");
        sopts.is_compressed_storage = false;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TQEX_STR_VARIANT_S2_TCR_FLAT,
                   "flat CONTAINS recommends S2_TCR_FLAT");
        sop.op_kind = TQEX_STR_OP_RADIX257_KEY;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TQEX_STR_VARIANT_S3_RADIX257,
                   "RADIX257_KEY recommends S3_RADIX257");
        sop.op_kind = TQEX_STR_OP_CONTAINS;
        sopts.has_lex_dictionary = true;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TQEX_STR_VARIANT_S4_LEX_DICT_LUT,
                   "lex dict recommends S4_LEX_DICT_LUT");
        sop.op_kind = TQEX_STR_OP_BLOOM_TOPK_GROUP;
        CHECK_TRUE(ExprProgramLowerer::RecommendStringVariant(sop, sopts) ==
                       TQEX_STR_VARIANT_S5_BLOOM_TOPK,
                   "BLOOM_TOPK_GROUP recommends S5_BLOOM_TOPK");
    }

    std::cout << "[PASS] Variant hints & program limits" << std::endl;
}

// ============================================================================
// Test 5: S1..S5 & E1..E4 KernelRegistry Wiring + Lazy dlsym Bridge
// ============================================================================

void TestRegistryWiringAndLazyBridge() {
    using namespace duckdb::tqex;

    // Idempotent registration preserves RegisteredClassCount() == 10 <= 10.
    RegisterStringExprEngineVariants();
    RegisterStringExprEngineVariants();

    KernelRegistry &reg = KernelRegistry::Instance();
    CHECK_TRUE(reg.RegisteredClassCount() == 10u &&
                   reg.RegisteredClassCount() <= static_cast<size_t>(TQEX_LOGICAL_OP_CLASS_COUNT),
               "RegisteredClassCount() == 10 <= 10");

    const char *str_variants[5] = {
        "str.s1_compressed",
        "str.s2_tcr_flat",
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
        ScopedEnvVar clear_force("TQEX_FORCE_PHYSICAL_VARIANT", nullptr);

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

    // Verify lazy dlsym bridge degrades cleanly when libtqex_rocm_fast.so is absent (CPU-only CI).
    {
        ScopedEnvVar missing_lib("TQEX_ROCM_FAST_LIBRARY",
                                 "/nonexistent_tqex_ci_dir/libtqex_rocm_fast.so");
        ReloadStringExprEngineApiForTesting();
        const StringExprEngineApiTable &absent_api = GetStringExprEngineApi();
        CHECK_TRUE(!absent_api.library_loaded &&
                       absent_api.string_eval_compressed == nullptr &&
                       absent_api.expr_eval_vm == nullptr,
                   "absent libtqex_rocm_fast.so returns clean unavailable API table");
        CHECK_TRUE(!IsStringVariantAvailable(TQEX_STR_VARIANT_S1_COMPRESSED) &&
                       !IsExprVariantAvailable(TQEX_EXPR_VARIANT_E3_BYTECODE_VM),
                   "variant availability helpers return false when library absent");
    }
    ReloadStringExprEngineApiForTesting();

    std::cout << "[PASS] S1..S5 & E1..E4 KernelRegistry wiring & lazy dlsym bridge" << std::endl;
}

} // namespace

int main() {
    TestSqlExpressionLowering();
    TestMandatoryCollationGuard();
    TestExceptionMapping();
    TestVariantHintsAndProgramLimits();
    TestRegistryWiringAndLazyBridge();
    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s) failed" << std::endl;
        return 1;
    }
    std::cout << "OK: all ExprProgramLowerer & S1..S5/E1..E4 C++11 unit tests passed" << std::endl;
    return 0;
}
