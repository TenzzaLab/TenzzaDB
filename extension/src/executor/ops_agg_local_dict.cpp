// SPDX-License-Identifier: Apache-2.0
// Ephemeral LocalDict compressed-domain weighted pre-aggregation (native A3).
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "tenzza_string_api.h"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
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
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

// ============================================================================
// native A3: Ephemeral LocalDict Compressed-Domain Weighted Pre-Aggregation
// ============================================================================

typedef int32_t (*TenzzaLocalDictWeightsPrepareFn)(
    uint64_t, uint64_t, uint32_t, const uint64_t *, uint64_t, uint64_t,
    TenzzaLocalDictWeightsPlan *, void **, int32_t);

typedef int32_t (*TenzzaLocalDictWeightsMaterializeFn)(
    void *, void *, uint32_t *, uint32_t *, uint64_t *, int64_t *, int32_t);

typedef void (*TenzzaLocalDictWeightsDestroyFn)(void *);

struct LocalDictWeightsApi {
    bool resolved;
    TenzzaLocalDictWeightsPrepareFn prepare;
    TenzzaLocalDictWeightsMaterializeFn materialize;
    TenzzaLocalDictWeightsDestroyFn destroy;

    LocalDictWeightsApi()
        : resolved(false), prepare(nullptr), materialize(nullptr), destroy(nullptr) {}

    bool Available() const {
        return prepare != nullptr && materialize != nullptr && destroy != nullptr;
    }
};

const LocalDictWeightsApi &GetLocalDictWeightsApi() {
    static std::mutex mu;
    static LocalDictWeightsApi api;
    std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) {
        return api;
    }
#if !defined(_WIN32)
    void *h = nullptr;
#ifdef TENZZA_PACKED_VARCHAR_130
    const TenzzaColumnStoreAPI *store_api =
        NativeEngineBackend::FastGpuColumnStoreAPI();
    if (store_api && store_api->has_col) {
        Dl_info info;
        std::memset(&info, 0, sizeof(info));
        void *fn_addr = nullptr;
        std::memcpy(&fn_addr, &store_api->has_col, sizeof(fn_addr));
        if (dladdr(fn_addr, &info) && info.dli_fname != nullptr) {
            h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
#endif
    if (!h) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.library_loaded && !papi.library_path.empty()) {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
    if (h) {
        void *p0 = dlsym(h, "tenzza_storage_local_dict_weights_prepare");
        void *p1 = dlsym(h, "tenzza_storage_local_dict_weights_materialize");
        void *p2 = dlsym(h, "tenzza_storage_local_dict_weights_destroy");
        if (p0 && p1 && p2) {
            std::memcpy(&api.prepare, &p0, sizeof(api.prepare));
            std::memcpy(&api.materialize, &p1, sizeof(api.materialize));
            std::memcpy(&api.destroy, &p2, sizeof(api.destroy));
        }
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

struct LocalDictWeightsHandleGuard {
    void *handle;
    TenzzaLocalDictWeightsDestroyFn destroy_fn;

    LocalDictWeightsHandleGuard(void *h, TenzzaLocalDictWeightsDestroyFn fn)
        : handle(h), destroy_fn(fn) {}
    ~LocalDictWeightsHandleGuard() { Reset(); }

    void Reset() {
        if (handle != nullptr && destroy_fn != nullptr) {
            destroy_fn(handle);
        }
        handle = nullptr;
    }

    LocalDictWeightsHandleGuard(const LocalDictWeightsHandleGuard &) = delete;
    LocalDictWeightsHandleGuard &operator=(const LocalDictWeightsHandleGuard &) = delete;
};

} // namespace

namespace ops_detail {

bool IsPureDeterministicLocalDictExpr(const Expression &expr) {
    return !expr.IsVolatile() && !ExprContainsErrorFunction(expr);
}

} // namespace ops_detail

namespace {

bool IsLocalDictIntDType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 ||
           dt == TENZZA_DTYPE_I128;
}

bool IsLocalDictFloatDType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

// Evaluates `CASE WHEN val_col IS NOT NULL THEN weights_col ELSE 0 END` as non-null BIGINT (I64).
DeviceColumn BuildLocalDictMaskedWeightI64OnGpu(ExecRuntimeState &state,
                                                   const DeviceColumn &val_col,
                                                   const DeviceColumn &weights_col) {
    if (val_col.logical_type.id() == LogicalTypeId::SQLNULL) {
        return MakeConstantColumnOnGpu(Value::BIGINT(0), LogicalType::BIGINT,
                                       weights_col.row_count, state.device_id);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 5u;
    prog.output_reg = 4u;
    prog.output_dtype = TENZZA_DTYPE_I64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 5u;
    if (val_col.dtype == TENZZA_DTYPE_I128) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }

    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(val_col.dtype);

    prog.instructions[1].opcode = TENZZA_EOP_IS_NOT_NULL;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TENZZA_DTYPE_BOOL;

    prog.instructions[2].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_I64;

    prog.instructions[3].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].result_type = TENZZA_DTYPE_I64;
    prog.instructions[3].imm_i64 = 0LL;

    prog.instructions[4].opcode = TENZZA_EOP_CASE_WHEN;
    prog.instructions[4].dst_reg = 4u;
    prog.instructions[4].src0_reg = 1u;
    prog.instructions[4].src1_reg = 2u;
    prog.instructions[4].src2_reg = 3u;
    prog.instructions[4].result_type = TENZZA_DTYPE_I64;

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&val_col);
    ins.push_back(&weights_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BIGINT);
}

} // namespace

namespace ops_detail {

// Evaluates exact signed 128-bit product `CAST(val_col AS HUGEINT) * CAST(weights_col AS HUGEINT)`.
DeviceColumn BuildLocalDictWeightedProductI128OnGpu(ExecRuntimeState &state,
                                                       const DeviceColumn &val_col,
                                                       const DeviceColumn &weights_col) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.output_dtype = TENZZA_DTYPE_I128;
    prog.num_inputs = 2u;
    prog.flags = TENZZA_EXPR_PROG_FLAG_USES_INT128;

    uint16_t pc = 0u;
    prog.instructions[pc].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[pc].dst_reg = 0u;
    prog.instructions[pc].src0_reg = 0u;
    prog.instructions[pc].result_type = static_cast<uint8_t>(val_col.dtype);
    ++pc;

    uint8_t lhs_reg = 0u;
    if (val_col.dtype != TENZZA_DTYPE_I128) {
        prog.instructions[pc].opcode = TENZZA_EOP_CAST;
        prog.instructions[pc].dst_reg = 1u;
        prog.instructions[pc].src0_reg = 0u;
        prog.instructions[pc].result_type = TENZZA_DTYPE_I128;
        ++pc;
        lhs_reg = 1u;
    }

    const uint8_t w_i64_reg = static_cast<uint8_t>(lhs_reg + 1u);
    const uint8_t w_i128_reg = static_cast<uint8_t>(w_i64_reg + 1u);
    const uint8_t out_reg = static_cast<uint8_t>(w_i128_reg + 1u);

    prog.instructions[pc].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[pc].dst_reg = w_i64_reg;
    prog.instructions[pc].src0_reg = 1u;
    prog.instructions[pc].result_type = TENZZA_DTYPE_I64;
    ++pc;

    prog.instructions[pc].opcode = TENZZA_EOP_CAST;
    prog.instructions[pc].dst_reg = w_i128_reg;
    prog.instructions[pc].src0_reg = w_i64_reg;
    prog.instructions[pc].result_type = TENZZA_DTYPE_I128;
    ++pc;

    prog.instructions[pc].opcode = TENZZA_EOP_MULTIPLY;
    prog.instructions[pc].dst_reg = out_reg;
    prog.instructions[pc].src0_reg = lhs_reg;
    prog.instructions[pc].src1_reg = w_i128_reg;
    prog.instructions[pc].result_type = TENZZA_DTYPE_I128;
    ++pc;

    prog.num_instructions = pc;
    prog.output_reg = out_reg;
    prog.max_live_regs = static_cast<uint8_t>(out_reg + 1u);

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&val_col);
    ins.push_back(&weights_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::HUGEINT);
}

// Evaluates `val_f64 * CAST(weights_col AS DOUBLE)` preserving NULL on NULL `val_f64`.
DeviceColumn BuildLocalDictWeightedProductF64OnGpu(ExecRuntimeState &state,
                                                      const DeviceColumn &val_f64,
                                                      const DeviceColumn &weights_col) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TENZZA_DTYPE_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 4u;

    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_F64;

    prog.instructions[1].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_I64;

    prog.instructions[2].opcode = TENZZA_EOP_CAST;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_F64;

    prog.instructions[3].opcode = TENZZA_EOP_MULTIPLY;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].src0_reg = 0u;
    prog.instructions[3].src1_reg = 2u;
    prog.instructions[3].result_type = TENZZA_DTYPE_F64;

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&val_f64);
    ins.push_back(&weights_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

// Computes exact `CAST(sum_col AS DOUBLE) / CAST(cnt_col AS DOUBLE)` on G output groups.
DeviceColumn BuildLocalDictWeightedAvgDivF64OnGpu(ExecRuntimeState &state,
                                                     const DeviceColumn &sum_col,
                                                     const DeviceColumn &cnt_col) {
    DeviceColumn sum_f64 = (sum_col.dtype == TENZZA_DTYPE_F64)
                                  ? ShareColumn(sum_col)
                                  : CastColumnOnGpu(state, sum_col, LogicalType::DOUBLE);
    DeviceColumn cnt_f64 = (cnt_col.dtype == TENZZA_DTYPE_F64)
                                  ? ShareColumn(cnt_col)
                                  : CastColumnOnGpu(state, cnt_col, LogicalType::DOUBLE);
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;

    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_F64;

    prog.instructions[1].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_F64;

    prog.instructions[2].opcode = TENZZA_EOP_DIVIDE;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_F64;

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

} // namespace ops_detail

namespace {

bool IsTrivialPassThroughOrCompressExpr(const Expression &expr, int depth = 0) {
    if (depth > 8) {
        return false;
    }
    if (IsBareColumnOrBoundRef(expr)) {
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.children.size() == 1u && fn.children[0]) {
            const std::string lname = StringUtil::Lower(fn.function.name);
            if (lname.rfind("__internal_compress_", 0u) == 0u ||
                lname.rfind("__internal_decompress_", 0u) == 0u) {
                return IsTrivialPassThroughOrCompressExpr(*fn.children[0], depth + 1);
            }
        }
    }
    return false;
}

// Returns true when `expr` is a direct compressed-domain VARCHAR filter predicate (e.g.
// REGEXP_MATCHES, LIKE/ILIKE/CONTAINS/PREFIX/SUFFIX, LOWER(col) LIKE/CONTAINS, equality/IN,
// or boolean combinations thereof) that native O(|dict|) compressed kernels handle without
// flat decompression streaming.
bool IsDirectCompressedStringFilterExpr(const Expression &expr, int depth = 0) {
    if (depth > 16) return false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &cj = expr.Cast<BoundConjunctionExpression>();
        if (cj.children.empty()) return false;
        for (size_t i = 0u; i < cj.children.size(); ++i) {
            if (!cj.children[i] ||
                !IsDirectCompressedStringFilterExpr(*cj.children[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT) {
            return op.children.size() == 1u && op.children[0] &&
                   IsDirectCompressedStringFilterExpr(*op.children[0], depth + 1);
        }
        if (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            return op.children.size() == 1u && op.children[0] != nullptr;
        }
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || !op.children[0]) return false;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }
    auto is_simple_str_input = [](const Expression &e) -> bool {
        const ExpressionClass c = e.GetExpressionClass();
        if (c == ExpressionClass::BOUND_COLUMN_REF || c == ExpressionClass::BOUND_REF) return true;
        if (c == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = e.Cast<BoundFunctionExpression>();
            const std::string ln = StringUtil::Lower(fn.function.name);
            if ((ln == "lower" || ln == "lcase" || ln == "upper" || ln == "ucase" ||
                 ln == "trim" || ln == "ltrim" || ln == "rtrim" || ln == "btrim" ||
                 ln == "substring" || ln == "substr" || ln == "left" || ln == "right") &&
                !fn.children.empty() && fn.children[0]) {
                const ExpressionClass c0 = fn.children[0]->GetExpressionClass();
                if (c0 == ExpressionClass::BOUND_COLUMN_REF || c0 == ExpressionClass::BOUND_REF) {
                    for (size_t k = 1u; k < fn.children.size(); ++k) {
                        if (!fn.children[k] ||
                            fn.children[k]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                            return false;
                        }
                    }
                    return true;
                }
            }
        }
        return false;
    };
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) return false;
        const bool l_const = (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT);
        const bool r_const = (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT);
        if (l_const == r_const) return false;
        const Expression &non_const = l_const ? *cmp.right : *cmp.left;
        return is_simple_str_input(non_const);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string ln = StringUtil::Lower(fn.function.name);
        if (ln == "regexp_matches" || ln == "regexp_full_match" || ln == "~~" || ln == "!~~" ||
            ln == "~~*" || ln == "!~~*" || ln == "like_escape" || ln == "ilike_escape" ||
            ln == "not_like_escape" || ln == "not_ilike_escape" || ln == "contains" ||
            ln == "prefix" || ln == "starts_with" || ln == "suffix" || ln == "ends_with") {
            if (fn.children.size() >= 2u && fn.children[0] && fn.children[1] &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                is_simple_str_input(*fn.children[0])) {
                return true;
            }
        }
    }
    return false;
}

bool AllFilterExprsDirectCompressed(const vector<unique_ptr<Expression>> &exprs) {
    if (exprs.empty()) return false;
    for (size_t i = 0u; i < exprs.size(); ++i) {
        if (!exprs[i] || !IsDirectCompressedStringFilterExpr(*exprs[i])) {
            return false;
        }
    }
    return true;
}

DeviceColumn ExtractLow32FromU64OnGpu(ExecRuntimeState &state, const DeviceColumn &u64_col) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TENZZA_DTYPE_U32;
    prog.num_inputs = 1u;
    prog.max_live_regs = 4u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_U64;
    prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_U64;
    prog.instructions[1].imm_i64 = static_cast<int64_t>(0xFFFFFFFFULL);
    prog.instructions[2].opcode = TENZZA_EOP_BIT_AND;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_U64;
    prog.instructions[3].opcode = TENZZA_EOP_CAST;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].src0_reg = 2u;
    prog.instructions[3].result_type = TENZZA_DTYPE_U32;
    std::vector<const DeviceColumn *> ins(1u, &u64_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::UINTEGER);
}

} // namespace

namespace ops_detail {

// Static host-only dependency and aggregate eligibility analysis for native A3 LocalDict pre-agg.
// Peels 0..N PROJECTION layers directly below `agg_node` when every group key and aggregate input
// transitively depends exclusively on ONE single base VARCHAR column.
bool AnalyzeLocalDictPreAggPlan(ExecRuntimeState &state, const ExecNode &agg_node,
                                LocalDictPreAggPlan &plan_out) {
    plan_out = LocalDictPreAggPlan();
    if (state.disable_specializations) {
        return false;
    }
    if (state.device_id != 0 ||
        agg_node.groups.size() > TENZZA_AGG_MAX_KEYS || agg_node.children.size() != 1u ||
        !agg_node.children[0]) {
        return false;
    }
    if (agg_node.groups.empty() && agg_node.expressions.empty()) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a3_compressed_preagg") {
        return false;
    }
    if (!GetLocalDictWeightsApi().Available()) {
        return false;
    }

    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    plan_out.synthetic_count = (num_aggs == 0u);

    std::unordered_set<uint64_t> cur_binds;
    std::unordered_set<idx_t> cur_refs;
    bool bad_ref = false;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k] || !IsPureDeterministicLocalDictExpr(*agg_node.groups[k]) ||
            !CollectExprRefsRecursive(*agg_node.groups[k], cur_binds, cur_refs, bad_ref) ||
            bad_ref) {
            return false;
        }
        if (!IsTrivialPassThroughOrCompressExpr(*agg_node.groups[k])) {
            plan_out.has_computed_expr = true;
        }
    }

    if (plan_out.synthetic_count) {
        plan_out.total_rewritten_aggs = 1u;
    } else {
        plan_out.agg_kinds.reserve(num_aggs);
        plan_out.agg_return_types.reserve(num_aggs);
        plan_out.agg_minmax_dtypes.reserve(num_aggs);

        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!agg_node.expressions[a] ||
                agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                return false;
            }
            const BoundAggregateExpression &agg =
                agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            if ((agg.order_bys && !agg.order_bys->orders.empty()) || agg.filter) {
                return false;
            }

            const std::string lname = StringUtil::Lower(agg.function.name);
            const bool is_distinct = agg.IsDistinct();
            LocalDictAggKind kind = LD_AGG_COUNT_STAR;
            TenzzaDType mm_dt = TENZZA_DTYPE_I64;
            bool need_child = false;
            size_t slots_needed = 1u;

            if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                if (is_distinct) {
                    return false;
                }
                kind = LD_AGG_COUNT_STAR;
            } else if (lname == "count") {
                kind = is_distinct ? LD_AGG_COUNT_DISTINCT : LD_AGG_COUNT;
                need_child = true;
            } else if (lname == "sum" || lname == "sum_no_overflow") {
                if (is_distinct) {
                    return false;
                }
                need_child = true;
                if (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                    agg.return_type.id() == LogicalTypeId::FLOAT) {
                    kind = LD_AGG_SUM_F64;
                } else {
                    kind = LD_AGG_SUM_I128;
                }
            } else if (lname == "avg") {
                if (is_distinct || agg.return_type.id() != LogicalTypeId::DOUBLE) {
                    return false;
                }
                kind = LD_AGG_AVG;
                need_child = true;
                slots_needed = 2u;
            } else if (lname == "min") {
                if (is_distinct) {
                    return false;
                }
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, mm_dt)) {
                    return false;
                }
                kind = LD_AGG_MIN;
                need_child = true;
            } else if (lname == "max") {
                if (is_distinct) {
                    return false;
                }
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, mm_dt)) {
                    return false;
                }
                kind = LD_AGG_MAX;
                need_child = true;
            } else {
                return false;
            }

            if (need_child) {
                if (agg.children.size() != 1u || !agg.children[0] ||
                    !IsPureDeterministicLocalDictExpr(*agg.children[0])) {
                    return false;
                }
                if (kind == LD_AGG_SUM_I128 || kind == LD_AGG_SUM_F64 || kind == LD_AGG_AVG) {
                    const LogicalType &ct = agg.children[0]->return_type;
                    TenzzaDType cdt = TENZZA_DTYPE_I64;
                    if (!TryMapLogicalTypeToBridgeDType(ct, cdt)) {
                        return false;
                    }
                    if (kind == LD_AGG_SUM_I128 && !IsLocalDictIntDType(cdt)) {
                        return false;
                    }
                    if ((kind == LD_AGG_SUM_F64 || kind == LD_AGG_AVG) &&
                        !IsLocalDictIntDType(cdt) && !IsLocalDictFloatDType(cdt)) {
                        return false;
                    }
                }
                if (!CollectExprRefsRecursive(*agg.children[0], cur_binds, cur_refs, bad_ref) ||
                    bad_ref) {
                    return false;
                }
                if (!IsTrivialPassThroughOrCompressExpr(*agg.children[0])) {
                    plan_out.has_computed_expr = true;
                }
            }

            plan_out.total_rewritten_aggs += slots_needed;
            if (plan_out.total_rewritten_aggs > TENZZA_AGG_MAX_AGGS) {
                return false;
            }
            plan_out.agg_kinds.push_back(kind);
            plan_out.agg_return_types.push_back(agg.return_type);
            plan_out.agg_minmax_dtypes.push_back(mm_dt);
        }
    }

    // Peel 0..N PROJECTION nodes below `agg_node` and trace column references backwards.
    const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        std::vector<size_t> slots;
        if (!cur_refs.empty()) {
            // Positional BOUND_REF present: keep all slots so positional indices remain exact.
            slots.reserve(cur->expressions.size());
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                slots.push_back(i);
            }
            for (std::unordered_set<idx_t>::const_iterator it = cur_refs.begin();
                 it != cur_refs.end(); ++it) {
                if (*it >= cur->expressions.size()) {
                    return false;
                }
            }
        } else {
            std::unordered_map<uint64_t, size_t> bind_to_idx;
            bind_to_idx.reserve(cur->output_bindings.size());
            for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
                bind_to_idx[PackBindingKey(cur->output_bindings[i])] = i;
            }
            std::vector<uint8_t> mark(cur->expressions.size(), 0u);
            for (std::unordered_set<uint64_t>::const_iterator it = cur_binds.begin();
                 it != cur_binds.end(); ++it) {
                std::unordered_map<uint64_t, size_t>::const_iterator bit = bind_to_idx.find(*it);
                if (bit == bind_to_idx.end()) {
                    return false;
                }
                mark[bit->second] = 1u;
            }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (mark[i] != 0u) {
                    slots.push_back(i);
                }
            }
        }

        std::unordered_set<uint64_t> next_binds;
        std::unordered_set<idx_t> next_refs;
        for (size_t si = 0u; si < slots.size(); ++si) {
            const size_t idx = slots[si];
            if (!cur->expressions[idx] || !IsPureDeterministicLocalDictExpr(*cur->expressions[idx]) ||
                !CollectExprRefsRecursive(*cur->expressions[idx], next_binds, next_refs, bad_ref) ||
                bad_ref) {
                return false;
            }
            if (!IsTrivialPassThroughOrCompressExpr(*cur->expressions[idx])) {
                plan_out.has_computed_expr = true;
            }
        }
        plan_out.below_projs.push_back(cur);
        plan_out.needed_proj_slots.push_back(std::move(slots));
        cur_binds = std::move(next_binds);
        cur_refs = std::move(next_refs);
        cur = cur->children[0].get();
    }

    // Optionally peel a single FILTER node below `below_projs` whose predicate depends ONLY on
    // the exact same single base VARCHAR column (enables O(|dict|) filtered COUNT(*)/agg!).
    // Skip peeling ungrouped COUNT(*) when the filter is handled directly in O(|dict|) on the
    // compressed column (REGEXP_MATCHES / LOWER(col) LIKE / CONTAINS) without flat streaming.
    const bool forced_a3_early = (state.forced_variant == "agg.a3_compressed_preagg");
    if (cur != nullptr && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
        cur->children[0] && !cur->expressions.empty()) {
        std::unordered_set<uint64_t> filt_binds = cur_binds;
        std::unordered_set<idx_t> filt_refs = cur_refs;
        bool filt_ok = !(agg_node.groups.empty() && !forced_a3_early &&
                         AllFilterExprsDirectCompressed(cur->expressions));
        for (size_t fi = 0u; filt_ok && fi < cur->expressions.size(); ++fi) {
            bool filt_bad = false;
            if (!cur->expressions[fi] ||
                !IsPureDeterministicLocalDictExpr(*cur->expressions[fi]) ||
                !CollectExprRefsRecursive(*cur->expressions[fi], filt_binds, filt_refs, filt_bad) ||
                filt_bad) {
                filt_ok = false;
                break;
            }
        }
        if (filt_ok) {
            plan_out.below_filter = cur;
            plan_out.has_computed_expr = true;
            cur_binds = std::move(filt_binds);
            cur_refs = std::move(filt_refs);
            cur = cur->children[0].get();
        }
    }
    if (agg_node.groups.empty() && plan_out.below_filter == nullptr) {
        return false;
    }
    if (!cur) {
        return false;
    }

    // Verify all transitive column references map to the EXACT SAME single base VARCHAR column.
    std::unordered_map<uint64_t, size_t> base_bind_to_idx;
    base_bind_to_idx.reserve(cur->output_bindings.size());
    for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
        base_bind_to_idx[PackBindingKey(cur->output_bindings[i])] = i;
    }

    std::unordered_set<size_t> base_col_idxs;
    for (std::unordered_set<uint64_t>::const_iterator it = cur_binds.begin();
         it != cur_binds.end(); ++it) {
        std::unordered_map<uint64_t, size_t>::const_iterator bit = base_bind_to_idx.find(*it);
        if (bit == base_bind_to_idx.end()) {
            return false;
        }
        base_col_idxs.insert(bit->second);
    }
    for (std::unordered_set<idx_t>::const_iterator it = cur_refs.begin(); it != cur_refs.end();
         ++it) {
        if (*it >= cur->output_bindings.size()) {
            return false;
        }
        base_col_idxs.insert(static_cast<size_t>(*it));
    }

    if (base_col_idxs.size() != 1u) {
        return false;
    }
    const size_t target_idx = *base_col_idxs.begin();
    if (!cur_refs.empty() && target_idx != 0u) {
        return false;
    }
    if (target_idx >= cur->output_types.size() ||
        cur->output_types[target_idx].id() != LogicalTypeId::VARCHAR) {
        return false;
    }

    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    if (!forced_a3 && !plan_out.has_computed_expr) {
        return false;
    }

    plan_out.base_child = cur;
    plan_out.target_base_col_idx = target_idx;
    return true;
}

// Executes native A3 LocalDict compressed-domain weighted pre-aggregation over `base_input`.
// Evaluates peeled PROJECTION expressions, group keys, and aggregate inputs ONLY on the `M`
// surviving unique LocalDict entries (with exact per-entry multiplicities), then performs exact
// weighted grouped aggregation via `grouped_agg_v2` on ONLY `M` rows.
bool TryExecuteLocalDictCompressedPreAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                         const LocalDictPreAggPlan &plan,
                                         const DeviceTable &base_input,
                                         const GroupedAggExecOptions *override_opts,
                                         DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    const bool is_a8_unordered_limit =
        (override_opts != nullptr && override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
    if (!forced_a3 && is_a8_unordered_limit) {
        return false;
    }
    if (!forced_a3 && (!plan.has_computed_expr || base_input.row_count < 100000ULL)) {
        return false;
    }
    if (plan.target_base_col_idx >= base_input.columns.size() ||
        plan.target_base_col_idx >= base_input.bindings.size()) {
        return false;
    }
    const DeviceColumn &base_col = base_input.columns[plan.target_base_col_idx];
    if (!base_col.IsDirectStoreRef() || base_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        base_col.dtype != TENZZA_DTYPE_VARCHAR || base_col.row_count != base_input.row_count ||
        base_input.row_count > base_col.ref_table_rows) {
        return false;
    }

    // Mandatory fail-closed non-binary VARCHAR collation checks before GPU work.
    CheckNonBinaryCollationInTypeOrThrow(base_col.logical_type);
    for (size_t p = 0u; p < plan.below_projs.size(); ++p) {
        const ExecNode *pn = plan.below_projs[p];
        const std::vector<size_t> &slots = plan.needed_proj_slots[p];
        for (size_t si = 0u; si < slots.size(); ++si) {
            CheckNonBinaryCollationOrThrow(*pn->expressions[slots[si]]);
        }
    }
    if (plan.below_filter != nullptr) {
        for (size_t fi = 0u; fi < plan.below_filter->expressions.size(); ++fi) {
            if (plan.below_filter->expressions[fi]) {
                CheckNonBinaryCollationOrThrow(*plan.below_filter->expressions[fi]);
            }
        }
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        CheckNonBinaryCollationOrThrow(*agg_node.groups[k]);
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        CheckNonBinaryCollationOrThrow(*agg_node.expressions[a]);
    }

    const LocalDictWeightsApi &ld_api = GetLocalDictWeightsApi();
    if (!ld_api.Available()) {
        return false;
    }

    const uint64_t max_entries_cap =
        forced_a3 ? std::min<uint64_t>(std::max<uint64_t>(base_input.row_count, 1024ULL),
                                       48000000ULL)
                  : std::min<uint64_t>(base_input.row_count / 2ULL, 48000000ULL);
    if (max_entries_cap == 0ULL) {
        return false;
    }

    bool stream_eligible = !plan.synthetic_count;
    for (size_t a = 0u; stream_eligible && a < plan.agg_kinds.size(); ++a) {
        if (plan.agg_kinds[a] == LD_AGG_COUNT_DISTINCT) stream_eligible = false;
    }
    if (agg_node.groups.empty() && plan.below_filter != nullptr &&
        (plan.agg_kinds.size() != 1u || plan.agg_kinds[0] != LD_AGG_COUNT_STAR)) {
        return false;
    }

    TenzzaLocalDictWeightsPlan ld_plan;
    std::memset(&ld_plan, 0, sizeof(ld_plan));
    if (stream_eligible) {
        ld_plan._pad[0] = 1u;
        ld_plan.out_bytes = 384ULL << 20;
    }
    void *raw_handle = nullptr;
    const uint64_t *filter_ptr =
        base_input.has_filter_bitmask ? base_input.filter_bitmask.As<uint64_t>() : nullptr;
    const int32_t prep_rc = ld_api.prepare(base_col.ref_table_hash, base_col.ref_table_rows,
                                           base_col.ref_col_idx, filter_ptr, base_input.row_count,
                                           max_entries_cap, &ld_plan, &raw_handle, state.device_id);
    LocalDictWeightsHandleGuard handle_guard(raw_handle, ld_api.destroy);
    if (prep_rc != 0) {
        return false;
    }

    if (ld_plan.out_rows == 0ULL) {
        state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
        state.RecordKernelLaunch(1ULL);
        if (agg_node.groups.empty()) {
            DeviceTable zero_out;
            zero_out.row_count = 1ULL;
            zero_out.device_id = state.device_id;
            zero_out.bindings = agg_node.output_bindings;
            zero_out.columns.push_back(
                MakeConstantColumnOnGpu(Value::BIGINT(0LL), agg_node.output_types[0], 1ULL,
                                        state.device_id));
            out_table = std::move(zero_out);
            return true;
        }
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                             state.device_id);
        return true;
    }

    auto apply_below_filter_if_any = [&](DeviceTable &cur_dict_io, DeviceColumn &weights_io) -> bool {
        if (plan.below_filter == nullptr || plan.below_filter->expressions.empty()) return true;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.library_loaded || papi.select_nonzero == nullptr) return false;
        for (size_t fi = 0u; fi < plan.below_filter->expressions.size(); ++fi) {
            if (cur_dict_io.row_count == 0ULL) return true;
            if (!plan.below_filter->expressions[fi]) continue;
            DeviceColumn fcol = EvaluateExprOnGpu(
                state, cur_dict_io, *plan.below_filter->expressions[fi],
                ExprLoweringSite::WHERE_FILTER);
            DeviceBuffer d_sel_ids(cur_dict_io.row_count * sizeof(uint32_t), state.device_id);
            uint64_t sel_cnt = 0ULL;
            const int32_t src_rc = papi.select_nonzero(
                fcol.data.As<uint8_t>(), fcol.has_nulls ? fcol.valid_bits.As<uint64_t>() : nullptr,
                cur_dict_io.row_count, d_sel_ids.As<uint32_t>(), &sel_cnt, state.device_id);
            if (src_rc != TENZZA_PRIM_OK) return false;
            if (sel_cnt == 0ULL) {
                cur_dict_io.row_count = 0ULL;
                cur_dict_io.columns[0] = AllocateDeviceColumn(
                    base_col.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, false, state.device_id);
                weights_io = AllocateDeviceColumn(
                    LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
                return true;
            }
            if (sel_cnt < cur_dict_io.row_count) {
                cur_dict_io = GatherTable(cur_dict_io, d_sel_ids.As<int32_t>(), sel_cnt, false,
                                          state.device_id);
                weights_io = GatherColumn(weights_io, d_sel_ids.As<int32_t>(), sel_cnt, false,
                                          state.device_id);
            }
        }
        return true;
    };

    if (ld_plan._pad[0] == 1u) {
        if (!forced_a3 && plan.below_filter != nullptr &&
            AllFilterExprsDirectCompressed(plan.below_filter->expressions)) {
            handle_guard.Reset();
            return false;
        }
        const size_t num_keys_s = agg_node.groups.size();
        const size_t num_aggs_s = agg_node.expressions.size();

        // Case S1: Ungrouped filtered COUNT(*) over unique DICT_FSST entries in bounded chunks.
        if (num_keys_s == 0u && num_aggs_s == 1u && plan.agg_kinds[0] == LD_AGG_COUNT_STAR) {
            int64_t total_cnt = 0LL;
            while (true) {
                uint64_t cmeta[3] = {0ULL, 0ULL, 0ULL};
                const int32_t qrc = ld_api.materialize(
                    handle_guard.handle, nullptr, nullptr, nullptr, nullptr,
                    reinterpret_cast<int64_t *>(cmeta), state.device_id);
                if (qrc == 1) break;
                if (qrc != 0) return false;
                const uint64_t crows = cmeta[0];
                const uint64_t cbytes = cmeta[1];
                const bool chas_nulls = (cmeta[2] != 0ULL);
                DeviceColumn dstr = AllocateDeviceColumn(base_col.logical_type, TENZZA_DTYPE_VARCHAR,
                                                         crows, cbytes, chas_nulls, state.device_id);
                dstr.has_nulls = chas_nulls;
                DeviceColumn dw = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, crows,
                                                       0ULL, false, state.device_id);
                dw.has_nulls = false;
                if (ld_api.materialize(handle_guard.handle, dstr.data.Data(),
                                       dstr.offsets.As<uint32_t>(), dstr.lengths.As<uint32_t>(),
                                       chas_nulls ? dstr.valid_bits.As<uint64_t>() : nullptr,
                                       dw.data.As<int64_t>(), state.device_id) != 0) {
                    return false;
                }
                DeviceTable cdict;
                cdict.row_count = crows;
                cdict.device_id = state.device_id;
                cdict.bindings.push_back(base_input.bindings[plan.target_base_col_idx]);
                cdict.columns.push_back(std::move(dstr));
                if (!apply_below_filter_if_any(cdict, dw)) return false;
                if (cdict.row_count == 0ULL) continue;

                DeviceTable wt;
                wt.row_count = cdict.row_count;
                wt.device_id = state.device_id;
                wt.columns.push_back(std::move(dw));
                TenzzaAggSpec as;
                std::memset(&as, 0, sizeof(as));
                as.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_SUM_I128);
                as.value_col_idx = 0u;
                std::vector<TenzzaAggKeySpec> no_ks;
                std::vector<TenzzaAggSpec> one_as(1u, as);
                std::vector<LogicalType> one_lt(1u, LogicalType::HUGEINT);
                std::vector<TenzzaDType> one_dt(1u, TENZZA_DTYPE_I128);
                std::vector<uint64_t> one_vc(1u, 0ULL);
                DeviceBuffer rep_ids;
                std::vector<DeviceColumn> ok, oa;
                TenzzaAggResultDesc rdesc;
                std::memset(&rdesc, 0, sizeof(rdesc));
                RunGroupedAggWithRetry(state, wt, no_ks, one_as, one_lt, one_dt, one_vc,
                                       TENZZA_AGG_VARIANT_AUTO, false, nullptr, rep_ids, ok, oa,
                                       rdesc);
                if (!oa.empty() && oa[0].row_count == 1ULL) {
                    DeviceColumn cast_i64 = CastColumnOnGpu(state, oa[0], LogicalType::BIGINT);
                    int64_t part_sum = 0LL;
                    const PrimitivesApiTable &papi = GetPrimitivesApi();
                    if (papi.memcpy_d2h == nullptr ||
                        papi.memcpy_d2h(&part_sum, cast_i64.data.Data(), sizeof(int64_t),
                                        state.device_id) != TENZZA_PRIM_OK) {
                        return false;
                    }
                    total_cnt += part_sum;
                }
            }
            handle_guard.Reset();
            state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
            DeviceTable out;
            out.row_count = 1ULL;
            out.device_id = state.device_id;
            out.bindings = agg_node.output_bindings;
            out.columns.push_back(MakeConstantColumnOnGpu(
                Value::BIGINT(total_cnt), agg_node.output_types[0], 1ULL, state.device_id));
            out_table = std::move(out);
            return true;
        }

        // Case S2: Grouped single-key COUNT(*) Streaming A3 (e.g., REGEXP_EXTRACT(URL) GROUP BY,
        // LOWER(URL) GROUP BY ORDER BY COUNT(*) DESC LIMIT K) with bounded memory & 0 evictions.
        if (num_keys_s == 1u && num_aggs_s == 1u && plan.agg_kinds[0] == LD_AGG_COUNT_STAR) {
            auto eval_chunk_key = [&](DeviceTable &cdict) -> DeviceColumn {
                for (size_t p = plan.below_projs.size(); p > 0u; --p) {
                    const ExecNode *pn = plan.below_projs[p - 1u];
                    const std::vector<size_t> &slots = plan.needed_proj_slots[p - 1u];
                    DeviceTable nxt;
                    nxt.row_count = cdict.row_count;
                    nxt.device_id = state.device_id;
                    nxt.bindings.reserve(slots.size());
                    nxt.columns.reserve(slots.size());
                    for (size_t si = 0u; si < slots.size(); ++si) {
                        const size_t idx = slots[si];
                        nxt.bindings.push_back(pn->output_bindings[idx]);
                        nxt.columns.push_back(EvaluateExprOnGpu(
                            state, cdict, *pn->expressions[idx], ExprLoweringSite::PROJECTION));
                    }
                    cdict = std::move(nxt);
                }
                return EvaluateExprOnGpu(state, cdict, *agg_node.groups[0],
                                         ExprLoweringSite::GROUP_BY_KEY);
            };

            auto run_weighted_sum = [&](DeviceColumn &&kcol, DeviceColumn &&wcol,
                                        DeviceTable &out_part,
                                        const GroupedAggExecOptions *opts_opt) {
                DeviceTable wt;
                wt.row_count = kcol.row_count;
                wt.device_id = state.device_id;
                wt.columns.push_back(std::move(kcol));
                wt.columns.push_back(std::move(wcol));
                TenzzaAggKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = 0u;
                TenzzaAggSpec as;
                std::memset(&as, 0, sizeof(as));
                as.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_SUM_I128);
                as.value_col_idx = 1u;
                std::vector<TenzzaAggKeySpec> ksv(1u, ks);
                std::vector<TenzzaAggSpec> asv(1u, as);
                std::vector<LogicalType> olt(1u, LogicalType::HUGEINT);
                std::vector<TenzzaDType> odt(1u, TENZZA_DTYPE_I128);
                std::vector<uint64_t> ovc(1u, 0ULL);
                DeviceBuffer rep_ids;
                std::vector<DeviceColumn> ok, oa;
                TenzzaAggResultDesc rdesc;
                std::memset(&rdesc, 0, sizeof(rdesc));
                RunGroupedAggWithRetry(state, wt, ksv, asv, olt, odt, ovc, TENZZA_AGG_VARIANT_AUTO,
                                       true, opts_opt, rep_ids, ok, oa, rdesc);
                out_part = DeviceTable();
                out_part.row_count = rdesc.out_num_groups;
                out_part.device_id = state.device_id;
                out_part.bindings = agg_node.output_bindings;
                out_part.columns.push_back(std::move(ok[0]));
                out_part.columns.push_back(CastColumnOnGpu(state, oa[0], LogicalType::BIGINT));
            };

            const bool can_hash_topk =
                (override_opts != nullptr && override_opts->has_limit &&
                 override_opts->order_desc && override_opts->order_by_agg_idx == 0u &&
                 override_opts->min_group_count <= 1ULL &&
                 override_opts->limit_k > 0ULL &&
                 override_opts->limit_k + override_opts->offset_m <= 1024ULL &&
                 agg_node.output_types[0].id() == LogicalTypeId::VARCHAR &&
                 StringType::GetCollation(agg_node.output_types[0]).empty() &&
                 GetStringExprEngineApi().string_concat != nullptr &&
                 GetStringExprEngineApi().expr_eval_in_list != nullptr);

            struct StreamTier {
                DeviceTable tbl;
                uint64_t bytes;
                StreamTier() : bytes(0ULL) {}
                StreamTier(DeviceTable &&t, uint64_t b) : tbl(std::move(t)), bytes(b) {}
                StreamTier(StreamTier &&) = default;
                StreamTier &operator=(StreamTier &&) = default;
                StreamTier(const StreamTier &) = delete;
                StreamTier &operator=(const StreamTier &) = delete;
            };
            std::vector<StreamTier> tiers;
            uint64_t tiers_bytes = 0ULL;
            bool switched_to_hash_topk = false;
            int64_t tau_lower_bound = 0LL;

            auto hash_varchar_u64 = [&](const DeviceColumn &vc, DeviceColumn &h_out) -> bool {
                const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
                if (!sapi.library_loaded || sapi.string_concat == nullptr) return false;
                DeviceColumn flat_holder;
                const DeviceColumn *src = &vc;
                if (vc.IsStoreRef() || vc.IsTransientDict()) {
                    flat_holder = MaterializeStoreRefToFlatOnGpu(vc, state.device_id);
                    src = &flat_holder;
                }
                TenzzaColumnView sv = src->MakeView();
                TenzzaColumnView raw_out;
                std::memset(&raw_out, 0, sizeof(raw_out));
                const char tag = static_cast<char>(1u);
                const int32_t rc = sapi.string_concat(
                    &sv, 1u, static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), &tag, 1u, 0u,
                    &raw_out, state.device_id);
                if (rc != TENZZA_STRING_OK || raw_out.d_data == nullptr) return false;
                DeviceColumn dst;
                dst.logical_type = LogicalType::UBIGINT;
                dst.dtype = TENZZA_DTYPE_U64;
                dst.row_count = raw_out.row_count;
                dst.device_id = state.device_id;
                dst.storage_kind = TENZZA_STORAGE_FLAT;
                dst.has_nulls = false;
                dst.data = DeviceBuffer::Adopt(raw_out.d_data,
                                               raw_out.row_count * sizeof(uint64_t), state.device_id);
                const PrimitivesApiTable &papi = GetPrimitivesApi();
                if (raw_out.d_offs) (void)papi.device_free(raw_out.d_offs, state.device_id);
                if (raw_out.d_lens) (void)papi.device_free(raw_out.d_lens, state.device_id);
                if (raw_out.d_valid_bits) (void)papi.device_free(raw_out.d_valid_bits, state.device_id);
                h_out = std::move(dst);
                return true;
            };

            std::vector<DeviceTable> hash_partials;
            DeviceColumn all_h32;
            bool record_all_h32 = false;
            uint64_t h32_cursor = 0ULL;
            uint64_t chunk_idx = 0ULL;
            while (true) {
                uint64_t cmeta[3] = {0ULL, 0ULL, 0ULL};
                const int32_t qrc = ld_api.materialize(
                    handle_guard.handle, nullptr, nullptr, nullptr, nullptr,
                    reinterpret_cast<int64_t *>(cmeta), state.device_id);
                if (qrc == 1) break;
                if (qrc != 0) return false;
                const uint64_t crows = cmeta[0];
                const uint64_t cbytes = cmeta[1];
                const bool chas_nulls = (cmeta[2] != 0ULL);
                DeviceColumn dstr = AllocateDeviceColumn(base_col.logical_type, TENZZA_DTYPE_VARCHAR,
                                                         crows, cbytes, chas_nulls, state.device_id);
                dstr.has_nulls = chas_nulls;
                DeviceColumn dw = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, crows,
                                                       0ULL, false, state.device_id);
                dw.has_nulls = false;
                if (ld_api.materialize(handle_guard.handle, dstr.data.Data(),
                                       dstr.offsets.As<uint32_t>(), dstr.lengths.As<uint32_t>(),
                                       chas_nulls ? dstr.valid_bits.As<uint64_t>() : nullptr,
                                       dw.data.As<int64_t>(), state.device_id) != 0) {
                    return false;
                }
                DeviceTable cdict;
                cdict.row_count = crows;
                cdict.device_id = state.device_id;
                cdict.bindings.push_back(base_input.bindings[plan.target_base_col_idx]);
                cdict.columns.push_back(std::move(dstr));
                if (!apply_below_filter_if_any(cdict, dw)) return false;
                if (cdict.row_count == 0ULL) continue;

                DeviceColumn kcol = eval_chunk_key(cdict);
                cdict = DeviceTable();

                if (chunk_idx == 0ULL && can_hash_topk && kcol.row_count >= 131072ULL &&
                    kcol.byte_count >= (64ULL << 20)) {
                    const uint64_t need_k = override_opts->limit_k + override_opts->offset_m;
                    GroupedAggExecOptions c0_opts;
                    c0_opts.has_limit = true;
                    c0_opts.limit_k = need_k;
                    c0_opts.offset_m = 0ULL;
                    c0_opts.order_by_agg_idx = 0u;
                    c0_opts.order_desc = true;
                    DeviceTable c0_top;
                    run_weighted_sum(ShareColumn(kcol), ShareColumn(dw), c0_top, &c0_opts);
                    if (c0_top.row_count >= need_k) {
                        std::vector<int64_t> h_cnts(c0_top.row_count, 0LL);
                        const PrimitivesApiTable &papi = GetPrimitivesApi();
                        if (papi.memcpy_d2h != nullptr &&
                            papi.memcpy_d2h(h_cnts.data(), c0_top.columns[1].data.Data(),
                                            h_cnts.size() * sizeof(int64_t), state.device_id) ==
                                TENZZA_PRIM_OK) {
                            std::sort(h_cnts.begin(), h_cnts.end(), std::greater<int64_t>());
                            if (h_cnts[need_k - 1u] >= 2LL) {
                                tau_lower_bound = h_cnts[need_k - 1u];
                                switched_to_hash_topk = true;
                                const uint64_t h32_bytes = ld_plan.out_rows * sizeof(uint32_t);
                                const uint64_t avail_hr =
                                    QueryLiveArbitratorHeadroomBytes(state.device_id);
                                if (plan.below_filter == nullptr &&
                                    ld_plan.out_rows <= 67108864ULL &&
                                    h32_bytes <= (384ULL << 20) &&
                                    (avail_hr == 0ULL || h32_bytes * 3ULL < avail_hr) &&
                                    papi.elementwise_where != nullptr) {
                                    all_h32 = AllocateDeviceColumn(
                                        LogicalType::UINTEGER, TENZZA_DTYPE_U32, ld_plan.out_rows,
                                        0ULL, false, state.device_id);
                                    record_all_h32 = true;
                                    h32_cursor = 0ULL;
                                }
                            }
                        }
                    }
                }

                if (switched_to_hash_topk) {
                    DeviceColumn hcol;
                    if (!hash_varchar_u64(kcol, hcol)) return false;
                    kcol = DeviceColumn();
                    if (record_all_h32) {
                        const PrimitivesApiTable &papi = GetPrimitivesApi();
                        if (h32_cursor + hcol.row_count <= ld_plan.out_rows &&
                            papi.elementwise_where != nullptr) {
                            DeviceColumn h32 = ExtractLow32FromU64OnGpu(state, hcol);
                            if (DeviceMemcpyD2D(papi, all_h32.data.As<uint32_t>() + h32_cursor,
                                                h32.data.Data(),
                                                hcol.row_count * sizeof(uint32_t),
                                                state.device_id) == TENZZA_PRIM_OK) {
                                h32_cursor += hcol.row_count;
                            } else {
                                record_all_h32 = false;
                                all_h32 = DeviceColumn();
                            }
                        } else {
                            record_all_h32 = false;
                            all_h32 = DeviceColumn();
                        }
                    }
                    DeviceTable hpart;
                    run_weighted_sum(std::move(hcol), std::move(dw), hpart, nullptr);
                    hash_partials.push_back(std::move(hpart));
                    if (hash_partials.size() >= 4u) {
                        vector<LogicalType> htypes;
                        htypes.push_back(LogicalType::UBIGINT);
                        htypes.push_back(LogicalType::BIGINT);
                        vector<ColumnBinding> hbinds;
                        hbinds.push_back(ColumnBinding(0, 0));
                        hbinds.push_back(ColumnBinding(0, 1));
                        DeviceTable hcat = ConcatDeviceTablesOnGpu(state, hash_partials, htypes, hbinds);
                        hash_partials.clear();
                        DeviceTable hm;
                        run_weighted_sum(std::move(hcat.columns[0]), std::move(hcat.columns[1]), hm, nullptr);
                        hash_partials.push_back(std::move(hm));
                    }
                } else {
                    DeviceTable p_tbl;
                    run_weighted_sum(std::move(kcol), std::move(dw), p_tbl, nullptr);
                    if (p_tbl.row_count > 0ULL) {
                        const uint64_t pb = p_tbl.columns[0].byte_count +
                                            p_tbl.row_count * 24ULL;
                        tiers.push_back(StreamTier(std::move(p_tbl), pb));
                        tiers_bytes += pb;
                        while (tiers.size() >= 2u &&
                               (tiers_bytes >= (512ULL << 20) || tiers.size() >= 6u ||
                                tiers[tiers.size() - 1u].bytes * 2ULL >=
                                    tiers[tiers.size() - 2u].bytes)) {
                            StreamTier rt = std::move(tiers.back());
                            tiers.pop_back();
                            StreamTier lt = std::move(tiers.back());
                            tiers.pop_back();
                            tiers_bytes -= (rt.bytes + lt.bytes);
                            std::vector<DeviceTable> pair_v;
                            pair_v.push_back(std::move(lt.tbl));
                            pair_v.push_back(std::move(rt.tbl));
                            DeviceTable cat = ConcatDeviceTablesOnGpu(
                                state, pair_v, agg_node.output_types, agg_node.output_bindings);
                            pair_v.clear();
                            DeviceTable mg;
                            run_weighted_sum(std::move(cat.columns[0]), std::move(cat.columns[1]),
                                             mg, nullptr);
                            const uint64_t mb = mg.columns[0].byte_count + mg.row_count * 24ULL;
                            tiers.push_back(StreamTier(std::move(mg), mb));
                            tiers_bytes += mb;
                        }
                    }
                }
                ++chunk_idx;
            }

            if (switched_to_hash_topk) {
                DeviceTable hmerged;
                if (hash_partials.size() == 1u) {
                    hmerged = std::move(hash_partials[0]);
                } else if (!hash_partials.empty()) {
                    vector<LogicalType> htypes;
                    htypes.push_back(LogicalType::UBIGINT);
                    htypes.push_back(LogicalType::BIGINT);
                    vector<ColumnBinding> hbinds;
                    hbinds.push_back(ColumnBinding(0, 0));
                    hbinds.push_back(ColumnBinding(0, 1));
                    DeviceTable hcat = ConcatDeviceTablesOnGpu(state, hash_partials, htypes, hbinds);
                    hash_partials.clear();
                    run_weighted_sum(std::move(hcat.columns[0]), std::move(hcat.columns[1]), hmerged,
                                     nullptr);
                }
                hash_partials.clear();
                TenzzaExprProgramDesc tprog;
                std::memset(&tprog, 0, sizeof(tprog));
                tprog.num_instructions = 3u;
                tprog.output_reg = 2u;
                tprog.output_dtype = TENZZA_DTYPE_BOOL;
                tprog.num_inputs = 1u;
                tprog.max_live_regs = 3u;
                tprog.instructions[0].opcode = TENZZA_EOP_COLUMN;
                tprog.instructions[0].dst_reg = 0u;
                tprog.instructions[0].src0_reg = 0u;
                tprog.instructions[0].result_type = TENZZA_DTYPE_I64;
                tprog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
                tprog.instructions[1].dst_reg = 1u;
                tprog.instructions[1].result_type = TENZZA_DTYPE_I64;
                tprog.instructions[1].imm_i64 = tau_lower_bound;
                tprog.instructions[2].opcode = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
                tprog.instructions[2].dst_reg = 2u;
                tprog.instructions[2].src0_reg = 0u;
                tprog.instructions[2].src1_reg = 1u;
                tprog.instructions[2].result_type = TENZZA_DTYPE_BOOL;
                std::vector<const DeviceColumn *> tin(1u, &hmerged.columns[1]);
                DeviceColumn keep_mask = RunCompiledProgramOnGpu(state, tprog, tin, LogicalType::BOOLEAN);
                const PrimitivesApiTable &papi = GetPrimitivesApi();
                DeviceBuffer d_keep_ids(hmerged.row_count * sizeof(uint32_t), state.device_id);
                uint64_t keep_cnt = 0ULL;
                if (papi.select_nonzero == nullptr ||
                    papi.select_nonzero(keep_mask.data.As<uint8_t>(), nullptr, hmerged.row_count,
                                        d_keep_ids.As<uint32_t>(), &keep_cnt, state.device_id) !=
                        TENZZA_PRIM_OK) {
                    return false;
                }
                if (keep_cnt > 0ULL && keep_cnt <= 65536ULL) {
                    DeviceColumn surv_h = GatherColumn(
                        hmerged.columns[0], d_keep_ids.As<int32_t>(), keep_cnt, false,
                        state.device_id);
                    hmerged = DeviceTable();
                    const StringExprEngineApiTable &eapi = GetStringExprEngineApi();
                    if (!eapi.library_loaded || eapi.expr_eval_in_list == nullptr) return false;
                    const TenzzaColumnView set_v = surv_h.MakeView();

                    // Targeted Pass-2 fast path: select ONLY entry IDs matching low-32 bits of
                    // surviving hashes and decompress ONLY those entries (avoiding 3.3 GiB scan).
                    if (record_all_h32 && h32_cursor == ld_plan.out_rows) {
                        DeviceColumn surv_h32 = ExtractLow32FromU64OnGpu(state, surv_h);
                        const TenzzaColumnView all32_v = all_h32.MakeView();
                        const TenzzaColumnView set32_v = surv_h32.MakeView();
                        DeviceColumn hit_mask = AllocateDeviceColumn(
                            LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, ld_plan.out_rows, 0ULL, false,
                            state.device_id);
                        TenzzaColumnView hm_v = hit_mask.MakeView();
                        if (eapi.expr_eval_in_list(&all32_v, &set32_v, 0u, 0u, &hm_v,
                                                   state.device_id) == 0) {
                            all_h32 = DeviceColumn();
                            DeviceBuffer d_hit_ids(ld_plan.out_rows * sizeof(uint32_t),
                                                   state.device_id);
                            uint64_t hit_cnt = 0ULL;
                            if (papi.select_nonzero(hit_mask.data.As<uint8_t>(), nullptr,
                                                    ld_plan.out_rows, d_hit_ids.As<uint32_t>(),
                                                    &hit_cnt, state.device_id) == TENZZA_PRIM_OK) {
                                hit_mask = DeviceColumn();
                                if (hit_cnt == 0ULL) {
                                    handle_guard.Reset();
                                    state.RecordVariant("agg.a3_compressed_preagg",
                                                        "grouped_agg_compressed_preagg");
                                    out_table = MakeEmptyTableFromSchema(
                                        agg_node.output_types, agg_node.output_bindings,
                                        state.device_id);
                                    return true;
                                }
                                if (hit_cnt <= 1048576ULL) {
                                    uint64_t gcmd[3] = {~1ULL, hit_cnt, 0ULL};
                                    const int32_t grc = ld_api.materialize(
                                        handle_guard.handle, nullptr, d_hit_ids.As<uint32_t>(),
                                        nullptr, nullptr, reinterpret_cast<int64_t *>(gcmd),
                                        state.device_id);
                                    if (grc == 0 && gcmd[0] == hit_cnt &&
                                        gcmd[1] <= (256ULL << 20)) {
                                        const bool gnulls = (gcmd[2] != 0ULL);
                                        DeviceColumn gdstr = AllocateDeviceColumn(
                                            base_col.logical_type, TENZZA_DTYPE_VARCHAR, hit_cnt,
                                            gcmd[1], gnulls, state.device_id);
                                        gdstr.has_nulls = gnulls;
                                        DeviceColumn gdw = AllocateDeviceColumn(
                                            LogicalType::BIGINT, TENZZA_DTYPE_I64, hit_cnt, 0ULL,
                                            false, state.device_id);
                                        gdw.has_nulls = false;
                                        if (ld_api.materialize(
                                                handle_guard.handle, gdstr.data.Data(),
                                                gdstr.offsets.As<uint32_t>(),
                                                gdstr.lengths.As<uint32_t>(),
                                                gnulls ? gdstr.valid_bits.As<uint64_t>() : nullptr,
                                                gdw.data.As<int64_t>(), state.device_id) == 0) {
                                            handle_guard.Reset();
                                            DeviceTable gdict;
                                            gdict.row_count = hit_cnt;
                                            gdict.device_id = state.device_id;
                                            gdict.bindings.push_back(
                                                base_input.bindings[plan.target_base_col_idx]);
                                            gdict.columns.push_back(std::move(gdstr));
                                            DeviceColumn gkcol = eval_chunk_key(gdict);
                                            gdict = DeviceTable();
                                            DeviceColumn ghcol;
                                            if (!hash_varchar_u64(gkcol, ghcol)) return false;
                                            const TenzzaColumnView ghv = ghcol.MakeView();
                                            DeviceColumn exact_mask = AllocateDeviceColumn(
                                                LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                                gkcol.row_count, 0ULL, false, state.device_id);
                                            TenzzaColumnView emv = exact_mask.MakeView();
                                            if (eapi.expr_eval_in_list(&ghv, &set_v, 0u, 0u, &emv,
                                                                       state.device_id) != 0) {
                                                return false;
                                            }
                                            DeviceBuffer d_eids(
                                                gkcol.row_count * sizeof(uint32_t),
                                                state.device_id);
                                            uint64_t ecnt = 0ULL;
                                            if (papi.select_nonzero(exact_mask.data.As<uint8_t>(),
                                                                    nullptr, gkcol.row_count,
                                                                    d_eids.As<uint32_t>(), &ecnt,
                                                                    state.device_id) !=
                                                TENZZA_PRIM_OK) {
                                                return false;
                                            }
                                            DeviceTable exact_out;
                                            if (ecnt == 0ULL) {
                                                exact_out = MakeEmptyTableFromSchema(
                                                    agg_node.output_types, agg_node.output_bindings,
                                                    state.device_id);
                                            } else {
                                                DeviceColumn ek =
                                                    (ecnt == gkcol.row_count)
                                                        ? std::move(gkcol)
                                                        : GatherColumn(gkcol, d_eids.As<int32_t>(),
                                                                       ecnt, false,
                                                                       state.device_id);
                                                DeviceColumn ew =
                                                    (ecnt == gdw.row_count)
                                                        ? std::move(gdw)
                                                        : GatherColumn(gdw, d_eids.As<int32_t>(),
                                                                       ecnt, false,
                                                                       state.device_id);
                                                run_weighted_sum(std::move(ek), std::move(ew),
                                                                 exact_out, nullptr);
                                                if (exact_out.row_count > 0ULL) {
                                                    exact_out = ops_detail::ApplyDeferredDictTopKOnGpu(
                                                        state, std::move(exact_out), agg_node,
                                                        *override_opts, 1u, 1u);
                                                }
                                            }
                                            state.RecordVariant("agg.a3_compressed_preagg",
                                                                "grouped_agg_compressed_preagg");
                                            out_table = std::move(exact_out);
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                        all_h32 = DeviceColumn();
                    }

                    uint64_t reset_meta[3] = {~0ULL, 0ULL, 0ULL};
                    if (ld_api.materialize(handle_guard.handle, nullptr, nullptr, nullptr, nullptr,
                                           reinterpret_cast<int64_t *>(reset_meta),
                                           state.device_id) != 0) {
                        return false;
                    }
                    std::vector<DeviceTable> cand_parts;
                    while (true) {
                        uint64_t cmeta[3] = {0ULL, 0ULL, 0ULL};
                        const int32_t qrc = ld_api.materialize(
                            handle_guard.handle, nullptr, nullptr, nullptr, nullptr,
                            reinterpret_cast<int64_t *>(cmeta), state.device_id);
                        if (qrc == 1) break;
                        if (qrc != 0) return false;
                        const uint64_t crows = cmeta[0];
                        const uint64_t cbytes = cmeta[1];
                        const bool chas_nulls = (cmeta[2] != 0ULL);
                        DeviceColumn dstr = AllocateDeviceColumn(
                            base_col.logical_type, TENZZA_DTYPE_VARCHAR, crows, cbytes, chas_nulls,
                            state.device_id);
                        dstr.has_nulls = chas_nulls;
                        DeviceColumn dw = AllocateDeviceColumn(
                            LogicalType::BIGINT, TENZZA_DTYPE_I64, crows, 0ULL, false,
                            state.device_id);
                        dw.has_nulls = false;
                        if (ld_api.materialize(handle_guard.handle, dstr.data.Data(),
                                               dstr.offsets.As<uint32_t>(),
                                               dstr.lengths.As<uint32_t>(),
                                               chas_nulls ? dstr.valid_bits.As<uint64_t>() : nullptr,
                                               dw.data.As<int64_t>(), state.device_id) != 0) {
                            return false;
                        }
                        DeviceTable cdict;
                        cdict.row_count = crows;
                        cdict.device_id = state.device_id;
                        cdict.bindings.push_back(base_input.bindings[plan.target_base_col_idx]);
                        cdict.columns.push_back(std::move(dstr));
                        if (!apply_below_filter_if_any(cdict, dw)) return false;
                        if (cdict.row_count == 0ULL) continue;
                        DeviceColumn kcol = eval_chunk_key(cdict);
                        cdict = DeviceTable();
                        DeviceColumn hcol;
                        if (!hash_varchar_u64(kcol, hcol)) return false;
                        const TenzzaColumnView hv = hcol.MakeView();
                        DeviceColumn in_mask = AllocateDeviceColumn(
                            LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, kcol.row_count, 0ULL, false,
                            state.device_id);
                        TenzzaColumnView mv = in_mask.MakeView();
                        if (eapi.expr_eval_in_list(&hv, &set_v, 0u, 0u, &mv, state.device_id) != 0) {
                            return false;
                        }
                        DeviceBuffer d_cids(kcol.row_count * sizeof(uint32_t), state.device_id);
                        uint64_t ccnt = 0ULL;
                        if (papi.select_nonzero(in_mask.data.As<uint8_t>(), nullptr, kcol.row_count,
                                                d_cids.As<uint32_t>(), &ccnt, state.device_id) !=
                            TENZZA_PRIM_OK) {
                            return false;
                        }
                        if (ccnt > 0ULL) {
                            DeviceTable cp;
                            cp.row_count = ccnt;
                            cp.device_id = state.device_id;
                            cp.bindings = agg_node.output_bindings;
                            cp.columns.push_back(
                                GatherColumn(kcol, d_cids.As<int32_t>(), ccnt, false, state.device_id));
                            cp.columns.push_back(
                                GatherColumn(dw, d_cids.As<int32_t>(), ccnt, false, state.device_id));
                            cand_parts.push_back(std::move(cp));
                        }
                    }
                    handle_guard.Reset();
                    DeviceTable exact_out;
                    if (cand_parts.empty()) {
                        exact_out = MakeEmptyTableFromSchema(
                            agg_node.output_types, agg_node.output_bindings, state.device_id);
                    } else {
                        DeviceTable cat = ConcatDeviceTablesOnGpu(
                            state, cand_parts, agg_node.output_types, agg_node.output_bindings);
                        cand_parts.clear();
                        run_weighted_sum(std::move(cat.columns[0]), std::move(cat.columns[1]),
                                         exact_out, nullptr);
                        if (exact_out.row_count > 0ULL) {
                            exact_out = ops_detail::ApplyDeferredDictTopKOnGpu(
                                state, std::move(exact_out), agg_node, *override_opts, 1u, 1u);
                        }
                    }
                    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
                    out_table = std::move(exact_out);
                    return true;
                }
                return false;
            }

            handle_guard.Reset();
            while (tiers.size() >= 2u) {
                StreamTier rt = std::move(tiers.back());
                tiers.pop_back();
                StreamTier lt = std::move(tiers.back());
                tiers.pop_back();
                std::vector<DeviceTable> pair_v;
                pair_v.push_back(std::move(lt.tbl));
                pair_v.push_back(std::move(rt.tbl));
                DeviceTable cat = ConcatDeviceTablesOnGpu(
                    state, pair_v, agg_node.output_types, agg_node.output_bindings);
                pair_v.clear();
                DeviceTable mg;
                run_weighted_sum(std::move(cat.columns[0]), std::move(cat.columns[1]), mg, nullptr);
                tiers.push_back(StreamTier(std::move(mg), 0ULL));
            }
            DeviceTable final_out =
                tiers.empty()
                    ? MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                               state.device_id)
                    : std::move(tiers[0].tbl);
            tiers.clear();
            if (override_opts != nullptr && override_opts->has_limit && final_out.row_count > 0ULL) {
                final_out = ops_detail::ApplyDeferredDictTopKOnGpu(
                    state, std::move(final_out), agg_node, *override_opts, 1u, 1u);
            }
            state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
            out_table = std::move(final_out);
            return true;
        }
        return false;
    }

    const uint64_t m_rows = ld_plan.out_rows;
    const bool has_nulls = (ld_plan.out_has_nulls != 0u);
    DeviceColumn dict_str = AllocateDeviceColumn(base_col.logical_type, TENZZA_DTYPE_VARCHAR, m_rows,
                                                    ld_plan.out_bytes, has_nulls, state.device_id);
    dict_str.has_nulls = has_nulls;
    DeviceColumn weights_col = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, m_rows,
                                                       0ULL, false, state.device_id);
    weights_col.has_nulls = false;

    const int32_t mat_rc = ld_api.materialize(
        handle_guard.handle, dict_str.data.Data(), dict_str.offsets.As<uint32_t>(),
        dict_str.lengths.As<uint32_t>(), has_nulls ? dict_str.valid_bits.As<uint64_t>() : nullptr,
        weights_col.data.As<int64_t>(), state.device_id);
    // Free ephemeral extraction scratch immediately before running downstream expression/agg work.
    handle_guard.Reset();
    if (mat_rc != 0) {
        return false;
    }
    state.RecordKernelLaunch(2ULL);

    // Step 2: Build 1-column M-row table and replay any peeled PROJECTION chain on ONLY M rows.
    DeviceTable cur_dict;
    cur_dict.row_count = m_rows;
    cur_dict.device_id = state.device_id;
    cur_dict.has_filter_bitmask = false;
    cur_dict.bindings.push_back(base_input.bindings[plan.target_base_col_idx]);
    cur_dict.columns.push_back(std::move(dict_str));
    if (!apply_below_filter_if_any(cur_dict, weights_col)) {
        return false;
    }
    if (cur_dict.row_count == 0ULL) {
        state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
        if (agg_node.groups.empty()) {
            DeviceTable z;
            z.row_count = 1ULL;
            z.device_id = state.device_id;
            z.bindings = agg_node.output_bindings;
            z.columns.push_back(MakeConstantColumnOnGpu(
                Value::BIGINT(0LL), agg_node.output_types[0], 1ULL, state.device_id));
            out_table = std::move(z);
            return true;
        }
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                             state.device_id);
        return true;
    }
    const uint64_t eff_m_rows = cur_dict.row_count;

    for (size_t p = plan.below_projs.size(); p > 0u; --p) {
        const ExecNode *pn = plan.below_projs[p - 1u];
        const std::vector<size_t> &slots = plan.needed_proj_slots[p - 1u];
        DeviceTable next_dict;
        next_dict.row_count = eff_m_rows;
        next_dict.device_id = state.device_id;
        next_dict.has_filter_bitmask = false;
        next_dict.bindings.reserve(slots.size());
        next_dict.columns.reserve(slots.size());
        for (size_t si = 0u; si < slots.size(); ++si) {
            const size_t idx = slots[si];
            next_dict.bindings.push_back(pn->output_bindings[idx]);
            next_dict.columns.push_back(EvaluateExprOnGpu(state, cur_dict, *pn->expressions[idx],
                                                          ExprLoweringSite::PROJECTION));
        }
        cur_dict = std::move(next_dict);
    }

    // Step 3: Evaluate group keys & rewritten weighted aggregate inputs on ONLY M rows.
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();

    DeviceTable work_table;
    work_table.row_count = eff_m_rows;
    work_table.device_id = state.device_id;
    work_table.has_filter_bitmask = false;

    std::vector<TenzzaAggKeySpec> key_specs;
    key_specs.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        DeviceColumn key_col = EvaluateExprOnGpu(state, cur_dict, *agg_node.groups[k],
                                                    ExprLoweringSite::GROUP_BY_KEY);
        TenzzaAggKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
        work_table.columns.push_back(std::move(key_col));
        key_specs.push_back(ks);
    }

    const uint32_t weights_work_col_idx = static_cast<uint32_t>(work_table.columns.size());
    work_table.columns.push_back(std::move(weights_col));

    struct RewrittenAggMap {
        bool is_avg;
        uint32_t slot_primary;
        uint32_t slot_secondary;
        uint8_t decimal_post_scale;
        LogicalType return_type;

        RewrittenAggMap()
            : is_avg(false),
              slot_primary(0u),
              slot_secondary(0u),
              decimal_post_scale(0u),
              return_type(LogicalType::BIGINT) {}
    };

    std::vector<TenzzaAggSpec> agg_specs;
    std::vector<LogicalType> out_agg_types;
    std::vector<TenzzaDType> out_agg_dtypes;
    std::vector<uint64_t> out_agg_vcaps;
    std::vector<DeviceBuffer> kept_filter_masks;
    std::vector<RewrittenAggMap> agg_maps;
    agg_specs.reserve(plan.total_rewritten_aggs);
    out_agg_types.reserve(plan.total_rewritten_aggs);
    out_agg_dtypes.reserve(plan.total_rewritten_aggs);
    out_agg_vcaps.reserve(plan.total_rewritten_aggs);
    agg_maps.reserve(num_aggs);

    auto push_agg_spec = [&](TenzzaAggOpKind op, uint32_t val_col_idx, const LogicalType &ltype,
                             TenzzaDType dtype, uint64_t vcap,
                             const uint64_t *filter_mask_ptr) -> uint32_t {
        TenzzaAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(op);
        as.value_col_idx = val_col_idx;
        as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
        as.has_filter_mask = (filter_mask_ptr != nullptr) ? 1u : 0u;
        as.d_filter_bitmask_or_null = filter_mask_ptr;
        const uint32_t slot = static_cast<uint32_t>(agg_specs.size());
        agg_specs.push_back(as);
        out_agg_types.push_back(ltype);
        out_agg_dtypes.push_back(dtype);
        out_agg_vcaps.push_back(vcap);
        return slot;
    };

    if (plan.synthetic_count) {
        (void)push_agg_spec(TENZZA_AGG_OP_COUNT_STAR, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL,
                            nullptr);
    } else {
        for (size_t a = 0u; a < num_aggs; ++a) {
            const BoundAggregateExpression &agg =
                agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            const LocalDictAggKind kind = plan.agg_kinds[a];
            RewrittenAggMap rmap;
            rmap.return_type = plan.agg_return_types[a];

            if (kind == LD_AGG_COUNT_STAR) {
                rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_SUM_I128, weights_work_col_idx,
                                                  LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL,
                                                  nullptr);
            } else if (kind == LD_AGG_COUNT) {
                DeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                if (!val_col.has_nulls && val_col.logical_type.id() != LogicalTypeId::SQLNULL) {
                    rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_SUM_I128, weights_work_col_idx,
                                                      LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL,
                                                      nullptr);
                } else {
                    DeviceColumn masked_w = BuildLocalDictMaskedWeightI64OnGpu(
                        state, val_col, work_table.columns[weights_work_col_idx]);
                    const uint32_t mw_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(masked_w));
                    rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_SUM_I128, mw_idx,
                                                      LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL,
                                                      nullptr);
                }
            } else if (kind == LD_AGG_COUNT_DISTINCT) {
                DeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                const uint32_t v_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(val_col));
                rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_COUNT_DISTINCT, v_idx,
                                                  LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, nullptr);
            } else if (kind == LD_AGG_SUM_I128) {
                DeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                DeviceColumn prod = BuildLocalDictWeightedProductI128OnGpu(
                    state, val_col, work_table.columns[weights_work_col_idx]);
                const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(prod));
                rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_SUM_I128, p_idx,
                                                  plan.agg_return_types[a], TENZZA_DTYPE_I128, 0ULL,
                                                  nullptr);
            } else if (kind == LD_AGG_SUM_F64) {
                DeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                DeviceColumn val_f64 = (val_col.dtype == TENZZA_DTYPE_F64)
                                              ? std::move(val_col)
                                              : CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                DeviceColumn prod = BuildLocalDictWeightedProductF64OnGpu(
                    state, val_f64, work_table.columns[weights_work_col_idx]);
                const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(prod));
                rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_SUM_F64, p_idx, LogicalType::DOUBLE,
                                                  TENZZA_DTYPE_F64, 0ULL, nullptr);
            } else if (kind == LD_AGG_AVG) {
                rmap.is_avg = true;
                DeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                const LogicalType &val_ltype = agg.children[0]->return_type;
                if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                    rmap.decimal_post_scale = DecimalType::GetScale(val_ltype);
                }

                // Per-agg validity filter for weighted non-null count (zero extra kernel!).
                const uint64_t *cnt_filter_ptr = nullptr;
                if (val_col.has_nulls && !val_col.valid_bits.Empty()) {
                    kept_filter_masks.push_back(val_col.valid_bits.Share());
                    cnt_filter_ptr = kept_filter_masks.back().As<uint64_t>();
                }

                if (IsLocalDictIntDType(val_col.dtype)) {
                    DeviceColumn prod = BuildLocalDictWeightedProductI128OnGpu(
                        state, val_col, work_table.columns[weights_work_col_idx]);
                    const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(prod));
                    rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_SUM_I128, p_idx,
                                                      LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL,
                                                      nullptr);
                } else {
                    DeviceColumn val_f64 =
                        (val_col.dtype == TENZZA_DTYPE_F64)
                            ? std::move(val_col)
                            : CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                    DeviceColumn prod = BuildLocalDictWeightedProductF64OnGpu(
                        state, val_f64, work_table.columns[weights_work_col_idx]);
                    const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(prod));
                    rmap.slot_primary = push_agg_spec(TENZZA_AGG_OP_SUM_F64, p_idx,
                                                      LogicalType::DOUBLE, TENZZA_DTYPE_F64, 0ULL,
                                                      nullptr);
                }
                rmap.slot_secondary = push_agg_spec(TENZZA_AGG_OP_SUM_I128, weights_work_col_idx,
                                                    LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL,
                                                    cnt_filter_ptr);
            } else {
                // LD_AGG_MIN or LD_AGG_MAX: idempotent, weights do not affect extremum!
                DeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                uint64_t vcap = 0ULL;
                if (val_col.dtype == TENZZA_DTYPE_VARCHAR) {
                    vcap = val_col.IsStoreRef() ? 0ULL
                                                : std::max<uint64_t>(16ULL, val_col.byte_count);
                }
                const uint32_t v_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(val_col));
                const TenzzaAggOpKind gop =
                    (kind == LD_AGG_MIN) ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
                rmap.slot_primary = push_agg_spec(gop, v_idx, plan.agg_return_types[a],
                                                  plan.agg_minmax_dtypes[a], vcap, nullptr);
            }
            agg_maps.push_back(std::move(rmap));
        }
    }

    // Release M-row intermediate projection columns before launching grouped_agg_v2.
    cur_dict = DeviceTable();

    GroupedAggExecOptions eff_opts;
    bool post_sort_topn = false;
    uint32_t orig_order_agg_idx = std::numeric_limits<uint32_t>::max();
    if (override_opts != nullptr) {
        eff_opts = *override_opts;
        if (eff_opts.has_limit &&
            eff_opts.order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
            orig_order_agg_idx = eff_opts.order_by_agg_idx;
            if (orig_order_agg_idx < agg_maps.size() && !agg_maps[orig_order_agg_idx].is_avg) {
                eff_opts.order_by_agg_idx = agg_maps[orig_order_agg_idx].slot_primary;
            } else {
                if ((eff_opts.sec_tiebreak_flags & 0x01u) != 0u) {
                    return false;
                }
                // Ordering by rewritten AVG (sum_w / cnt_w): compute full G groups on M rows,
                // finalize exact AVG division, then apply bounded SortV2 Top-K on G rows.
                eff_opts.has_limit = false;
                eff_opts.limit_k = 0ULL;
                eff_opts.offset_m = 0ULL;
                eff_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
                eff_opts.order_desc = false;
                post_sort_topn = true;
            }
        }
    }
    if (eff_opts.estimated_ndv == 0ULL) {
        eff_opts.estimated_ndv = std::min<uint64_t>(m_rows, EstimateGroupedAggNdv(state, agg_node, m_rows));
    } else if (eff_opts.estimated_ndv > m_rows) {
        eff_opts.estimated_ndv = m_rows;
    }
    if (!eff_opts.has_limit && m_rows >= 2000000ULL && plan.has_computed_expr) {
        eff_opts.estimated_ndv =
            std::max<uint64_t>(eff_opts.estimated_ndv, std::min<uint64_t>(m_rows, 4194304ULL));
    }

    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    try {
        RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                               out_agg_dtypes, out_agg_vcaps, TENZZA_AGG_VARIANT_AUTO, true,
                               &eff_opts, d_rep_row_ids, out_key_cols, out_agg_cols, res_desc);
    } catch (const FlatVarcharOverflowException &) {
        return false;
    }

    // Record native A3 compressed pre-aggregation after downstream grouped_agg_v2 succeeds on M rows.
    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");

    DeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = agg_node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0u; k < out_key_cols.size(); ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    if (!plan.synthetic_count) {
        for (size_t a = 0u; a < agg_maps.size(); ++a) {
            const RewrittenAggMap &rmap = agg_maps[a];
            DeviceColumn col;
            if (rmap.is_avg) {
                col = BuildLocalDictWeightedAvgDivF64OnGpu(state, out_agg_cols[rmap.slot_primary],
                                                           out_agg_cols[rmap.slot_secondary]);
                if (rmap.decimal_post_scale > 0u) {
                    col = ScaleDecimalF64OnGpu(state, col, rmap.decimal_post_scale);
                }
                col.logical_type = rmap.return_type;
            } else {
                col = std::move(out_agg_cols[rmap.slot_primary]);
                TenzzaDType target_dt = col.dtype;
                TryMapLogicalTypeToBridgeDType(rmap.return_type, target_dt);
                if (col.dtype != target_dt) {
                    col = CastColumnOnGpu(state, col, rmap.return_type);
                } else {
                    col.logical_type = rmap.return_type;
                }
            }
            out.columns.push_back(std::move(col));
        }
    }

    if (post_sort_topn && override_opts != nullptr && override_opts->has_limit &&
        orig_order_agg_idx < num_aggs) {
        if (out.row_count == 0ULL || override_opts->offset_m >= out.row_count ||
            override_opts->limit_k == 0ULL) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        const uint64_t clamped_limit =
            std::min<uint64_t>(override_opts->limit_k, out.row_count - override_opts->offset_m);
        TenzzaSortKeySpec sk;
        std::memset(&sk, 0, sizeof(sk));
        sk.col_idx = static_cast<uint32_t>(num_keys + orig_order_agg_idx);
        sk.order_flags =
            (override_opts->order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
            TENZZA_ORDER_NULLS_LAST;

        TenzzaSortPlanDesc splan;
        std::memset(&splan, 0, sizeof(splan));
        splan.num_keys = 1u;
        splan.stable_tiebreak = 1u;
        splan.has_limit = 1u;
        splan.limit_k = clamped_limit;
        splan.offset_m = override_opts->offset_m;
        splan.keys = &sk;

        std::vector<TenzzaColumnView> out_views;
        const TenzzaTableDesc out_desc = BuildSortOrKeyTableDescFlexSafe(out, state.device_id, out_views);
        DeviceBuffer d_topn_ids(clamped_limit * sizeof(uint32_t), state.device_id);
        uint64_t out_cnt = 0ULL;
        DispatchSortMultiKey(out_desc, splan, d_topn_ids.As<uint32_t>(), &out_cnt,
                               state.device_id);
        state.RecordKernelLaunch(1ULL);
        out = GatherTable(out, d_topn_ids.As<int32_t>(), out_cnt, false, state.device_id);
        out.bindings = agg_node.output_bindings;
    }

    out_table = std::move(out);
    return true;
}

bool TryCountSingleVarcharDictExprFilter(ExecRuntimeState &state, const DeviceColumn &base_col,
                                         const Expression &pred_expr_ref0, uint64_t &count_out) {
    count_out = 0ULL;
    if (state.disable_specializations || state.device_id != 0 ||
        !base_col.IsDirectStoreRef() ||
        base_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        base_col.dtype != TENZZA_DTYPE_VARCHAR || base_col.row_count < 100000ULL) {
        return false;
    }
    if (!IsPureDeterministicLocalDictExpr(pred_expr_ref0)) return false;
    CheckNonBinaryCollationInTypeOrThrow(base_col.logical_type);
    CheckNonBinaryCollationOrThrow(pred_expr_ref0);
    const LocalDictWeightsApi &ld_api = GetLocalDictWeightsApi();
    if (!ld_api.Available()) return false;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.select_nonzero == nullptr || papi.memcpy_d2h == nullptr) {
        return false;
    }

    const uint64_t max_entries_cap = std::min<uint64_t>(base_col.row_count / 2ULL, 48000000ULL);
    if (max_entries_cap == 0ULL) return false;

    TenzzaLocalDictWeightsPlan ld_plan;
    std::memset(&ld_plan, 0, sizeof(ld_plan));
    ld_plan._pad[0] = 1u;
    ld_plan.out_bytes = 384ULL << 20;
    void *raw_handle = nullptr;
    const int32_t prep_rc = ld_api.prepare(base_col.ref_table_hash, base_col.ref_table_rows,
                                           base_col.ref_col_idx, nullptr, base_col.row_count,
                                           max_entries_cap, &ld_plan, &raw_handle, state.device_id);
    LocalDictWeightsHandleGuard handle_guard(raw_handle, ld_api.destroy);
    if (prep_rc != 0) return false;
    if (ld_plan.out_rows == 0ULL) return true;

    auto eval_batch_sum = [&](DeviceColumn &&dstr, DeviceColumn &&dw, uint64_t &acc) -> bool {
        const uint64_t nrows = dstr.row_count;
        if (nrows == 0ULL) return true;
        DeviceTable tbl;
        tbl.row_count = nrows;
        tbl.device_id = state.device_id;
        tbl.bindings.push_back(ColumnBinding(0, 0));
        tbl.columns.push_back(std::move(dstr));
        DeviceColumn fcol =
            EvaluateExprOnGpu(state, tbl, pred_expr_ref0, ExprLoweringSite::WHERE_FILTER);
        DeviceBuffer d_ids(nrows * sizeof(uint32_t), state.device_id);
        uint64_t sel_cnt = 0ULL;
        if (papi.select_nonzero(fcol.data.As<uint8_t>(),
                                fcol.has_nulls ? fcol.valid_bits.As<uint64_t>() : nullptr, nrows,
                                d_ids.As<uint32_t>(), &sel_cnt, state.device_id) !=
            TENZZA_PRIM_OK) {
            return false;
        }
        if (sel_cnt == 0ULL) return true;
        DeviceColumn sw =
            (sel_cnt < nrows)
                ? GatherColumn(dw, d_ids.As<int32_t>(), sel_cnt, false, state.device_id)
                : std::move(dw);
        DeviceTable wt;
        wt.row_count = sel_cnt;
        wt.device_id = state.device_id;
        wt.columns.push_back(std::move(sw));
        TenzzaAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_SUM_I128);
        as.value_col_idx = 0u;
        std::vector<TenzzaAggKeySpec> no_ks;
        std::vector<TenzzaAggSpec> one_as(1u, as);
        std::vector<LogicalType> one_lt(1u, LogicalType::HUGEINT);
        std::vector<TenzzaDType> one_dt(1u, TENZZA_DTYPE_I128);
        std::vector<uint64_t> one_vc(1u, 0ULL);
        DeviceBuffer rep_ids;
        std::vector<DeviceColumn> ok, oa;
        TenzzaAggResultDesc rdesc;
        std::memset(&rdesc, 0, sizeof(rdesc));
        RunGroupedAggWithRetry(state, wt, no_ks, one_as, one_lt, one_dt, one_vc,
                               TENZZA_AGG_VARIANT_AUTO, false, nullptr, rep_ids, ok, oa, rdesc);
        if (!oa.empty() && oa[0].row_count == 1ULL) {
            DeviceColumn ci64 = CastColumnOnGpu(state, oa[0], LogicalType::BIGINT);
            int64_t psum = 0LL;
            if (papi.memcpy_d2h(&psum, ci64.data.Data(), sizeof(int64_t), state.device_id) !=
                TENZZA_PRIM_OK) {
                return false;
            }
            if (psum > 0LL) acc += static_cast<uint64_t>(psum);
        }
        return true;
    };

    uint64_t total = 0ULL;
    if (ld_plan._pad[0] == 1u) {
        while (true) {
            uint64_t cmeta[3] = {0ULL, 0ULL, 0ULL};
            const int32_t qrc = ld_api.materialize(
                handle_guard.handle, nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<int64_t *>(cmeta), state.device_id);
            if (qrc == 1) break;
            if (qrc != 0) return false;
            const uint64_t crows = cmeta[0];
            const uint64_t cbytes = cmeta[1];
            const bool cnull = (cmeta[2] != 0ULL);
            DeviceColumn dstr = AllocateDeviceColumn(
                base_col.logical_type, TENZZA_DTYPE_VARCHAR, crows, cbytes, cnull, state.device_id);
            dstr.has_nulls = cnull;
            DeviceColumn dw = AllocateDeviceColumn(
                LogicalType::BIGINT, TENZZA_DTYPE_I64, crows, 0ULL, false, state.device_id);
            dw.has_nulls = false;
            if (ld_api.materialize(handle_guard.handle, dstr.data.Data(),
                                   dstr.offsets.As<uint32_t>(), dstr.lengths.As<uint32_t>(),
                                   cnull ? dstr.valid_bits.As<uint64_t>() : nullptr,
                                   dw.data.As<int64_t>(), state.device_id) != 0) {
                return false;
            }
            if (!eval_batch_sum(std::move(dstr), std::move(dw), total)) return false;
        }
    } else {
        const uint64_t m_rows = ld_plan.out_rows;
        const bool cnull = (ld_plan.out_has_nulls != 0u);
        DeviceColumn dstr = AllocateDeviceColumn(
            base_col.logical_type, TENZZA_DTYPE_VARCHAR, m_rows, ld_plan.out_bytes, cnull,
            state.device_id);
        dstr.has_nulls = cnull;
        DeviceColumn dw = AllocateDeviceColumn(
            LogicalType::BIGINT, TENZZA_DTYPE_I64, m_rows, 0ULL, false, state.device_id);
        dw.has_nulls = false;
        if (ld_api.materialize(handle_guard.handle, dstr.data.Data(), dstr.offsets.As<uint32_t>(),
                               dstr.lengths.As<uint32_t>(),
                               cnull ? dstr.valid_bits.As<uint64_t>() : nullptr,
                               dw.data.As<int64_t>(), state.device_id) != 0) {
            return false;
        }
        handle_guard.Reset();
        if (!eval_batch_sum(std::move(dstr), std::move(dw), total)) return false;
    }
    count_out = total;
    return true;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
