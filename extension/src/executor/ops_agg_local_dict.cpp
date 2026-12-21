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
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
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
    if (state.device_id != 0 || agg_node.groups.empty() ||
        agg_node.groups.size() > TENZZA_AGG_MAX_KEYS || agg_node.children.size() != 1u ||
        !agg_node.children[0]) {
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

    TenzzaLocalDictWeightsPlan ld_plan;
    std::memset(&ld_plan, 0, sizeof(ld_plan));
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
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                             state.device_id);
        return true;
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

    for (size_t p = plan.below_projs.size(); p > 0u; --p) {
        const ExecNode *pn = plan.below_projs[p - 1u];
        const std::vector<size_t> &slots = plan.needed_proj_slots[p - 1u];
        DeviceTable next_dict;
        next_dict.row_count = m_rows;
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
    work_table.row_count = m_rows;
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

    // Record native A3 compressed pre-aggregation before downstream grouped_agg_v2 runs on M rows.
    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");

    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types, out_agg_dtypes,
                           out_agg_vcaps, TENZZA_AGG_VARIANT_AUTO, true, &eff_opts, d_rep_row_ids,
                           out_key_cols, out_agg_cols, res_desc);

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

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
