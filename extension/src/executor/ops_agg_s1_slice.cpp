// SPDX-License-Identifier: Apache-2.0
// Zero-copy S1 LocalDict slice grouped aggregation.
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

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

// RAII guard releasing all raw GPU device pointers returned by
// `tenzza_string_local_dict_slice_group_agg` via `tenzza_device_free`.
struct S1SliceAggRawOutputsGuard {
    int32_t device_id;
    TenzzaColumnView *key_view;
    uint64_t **counts_ptr;
    uint64_t **sum_len_ptr;
    TenzzaColumnView *min_view;
    TenzzaColumnView *max_view;

    S1SliceAggRawOutputsGuard(int32_t dev_id, TenzzaColumnView *kv, uint64_t **cp, uint64_t **slp,
                              TenzzaColumnView *mnv, TenzzaColumnView *mxv)
        : device_id(dev_id),
          key_view(kv),
          counts_ptr(cp),
          sum_len_ptr(slp),
          min_view(mnv),
          max_view(mxv) {}

    ~S1SliceAggRawOutputsGuard() { Reset(); }

    void Reset() {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        std::vector<void *> ptrs;
        ptrs.reserve(16u);
        auto push_unique = [&](void *p) {
            if (p == nullptr) {
                return;
            }
            for (size_t i = 0u; i < ptrs.size(); ++i) {
                if (ptrs[i] == p) {
                    return;
                }
            }
            ptrs.push_back(p);
        };
        auto collect_view = [&](TenzzaColumnView *v) {
            if (!v) {
                return;
            }
            push_unique(v->d_data);
            push_unique(v->d_offs);
            push_unique(v->d_lens);
            push_unique(v->d_valid_bits);
            v->d_data = nullptr;
            v->d_offs = nullptr;
            v->d_lens = nullptr;
            v->d_valid_bits = nullptr;
        };
        collect_view(key_view);
        if (counts_ptr && *counts_ptr) {
            push_unique(*counts_ptr);
            *counts_ptr = nullptr;
        }
        if (sum_len_ptr && *sum_len_ptr) {
            push_unique(*sum_len_ptr);
            *sum_len_ptr = nullptr;
        }
        collect_view(min_view);
        collect_view(max_view);

        if (papi.device_free != nullptr) {
            for (size_t i = 0u; i < ptrs.size(); ++i) {
                (void)papi.device_free(ptrs[i], device_id);
            }
        }
    }

    S1SliceAggRawOutputsGuard(const S1SliceAggRawOutputsGuard &) = delete;
    S1SliceAggRawOutputsGuard &operator=(const S1SliceAggRawOutputsGuard &) = delete;
};

bool TryExtractConstStringLiteralLocal(const Expression &expr, std::string &out_str) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull() || ce.value.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    out_str = StringValue::Get(ce.value);
    return true;
}

bool TryExtractConstExactInt64Local(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull()) {
        return false;
    }
    switch (ce.value.type().id()) {
    case LogicalTypeId::TINYINT:
        out_val = static_cast<int64_t>(TinyIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::SMALLINT:
        out_val = static_cast<int64_t>(SmallIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::INTEGER:
        out_val = static_cast<int64_t>(IntegerValue::Get(ce.value));
        return true;
    case LogicalTypeId::BIGINT:
        out_val = BigIntValue::Get(ce.value);
        return true;
    case LogicalTypeId::UTINYINT:
        out_val = static_cast<int64_t>(UTinyIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::USMALLINT:
        out_val = static_cast<int64_t>(USmallIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::UINTEGER:
        out_val = static_cast<int64_t>(UIntegerValue::Get(ce.value));
        return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UBigIntValue::Get(ce.value);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out_val = static_cast<int64_t>(u);
        return true;
    }
    case LogicalTypeId::HUGEINT:
        return Hugeint::TryCast<int64_t>(HugeIntValue::Get(ce.value), out_val);
    default:
        return false;
    }
}

bool TryExtractConstNumericOffsetLocal(const Expression &expr, int64_t &int_val_out,
                                       double &f64_val_out, bool &is_exact_int_out) {
    int64_t iv = 0LL;
    if (TryExtractConstExactInt64Local(expr, iv)) {
        if (iv < -(1LL << 40) || iv > (1LL << 40)) {
            return false;
        }
        int_val_out = iv;
        f64_val_out = static_cast<double>(iv);
        is_exact_int_out = true;
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull()) {
        return false;
    }
    const LogicalTypeId id = ce.value.type().id();
    if (id == LogicalTypeId::DOUBLE || id == LogicalTypeId::FLOAT) {
        const double dv = ce.value.GetValue<double>();
        if (!std::isfinite(dv)) {
            return false;
        }
        int_val_out = 0LL;
        f64_val_out = dv;
        is_exact_int_out = false;
        return true;
    }
    return false;
}

bool DownloadRawVarcharViewToHostLocal(const PrimitivesApiTable &papi,
                                       const TenzzaColumnView &view, uint64_t row_count,
                                       int32_t device_id, std::vector<uint8_t> &bytes_out,
                                       std::vector<uint32_t> &offs_out,
                                       std::vector<uint32_t> &lens_out,
                                       std::vector<uint64_t> &valid_out, bool &has_valid_out) {
    bytes_out.clear();
    offs_out.clear();
    lens_out.clear();
    valid_out.clear();
    has_valid_out = false;
    if (row_count == 0ULL) {
        return true;
    }
    if (view.d_offs == nullptr) {
        return false;
    }
    if (view.byte_count > 0ULL) {
        if (view.d_data == nullptr) {
            return false;
        }
        bytes_out.resize(static_cast<size_t>(view.byte_count));
        CheckPrimStatus(papi.memcpy_d2h(&bytes_out[0], view.d_data, view.byte_count, device_id),
                       "S1LocalDictSliceGroupAgg:varchar_bytes_d2h");
    }
    if (view.d_lens != nullptr) {
        offs_out.resize(static_cast<size_t>(row_count), 0u);
        lens_out.resize(static_cast<size_t>(row_count), 0u);
        CheckPrimStatus(papi.memcpy_d2h(&offs_out[0], view.d_offs, row_count * sizeof(uint32_t),
                                       device_id),
                       "S1LocalDictSliceGroupAgg:varchar_offs_d2h");
        CheckPrimStatus(papi.memcpy_d2h(&lens_out[0], view.d_lens, row_count * sizeof(uint32_t),
                                       device_id),
                       "S1LocalDictSliceGroupAgg:varchar_lens_d2h");
    } else {
        offs_out.resize(static_cast<size_t>(row_count) + 1u, 0u);
        CheckPrimStatus(papi.memcpy_d2h(&offs_out[0], view.d_offs,
                                       (row_count + 1ULL) * sizeof(uint32_t), device_id),
                       "S1LocalDictSliceGroupAgg:varchar_offs_plus1_d2h");
        lens_out.resize(static_cast<size_t>(row_count), 0u);
        for (uint64_t i = 0ULL; i < row_count; ++i) {
            if (offs_out[static_cast<size_t>(i + 1ULL)] < offs_out[static_cast<size_t>(i)]) {
                return false;
            }
            lens_out[static_cast<size_t>(i)] =
                offs_out[static_cast<size_t>(i + 1ULL)] - offs_out[static_cast<size_t>(i)];
        }
    }
    if (view.has_nulls != 0u && view.d_valid_bits != nullptr) {
        const uint64_t words = BitmaskWordCount(row_count);
        valid_out.resize(static_cast<size_t>(words), 0ULL);
        CheckPrimStatus(papi.memcpy_d2h(&valid_out[0], view.d_valid_bits, words * sizeof(uint64_t),
                                       device_id),
                       "S1LocalDictSliceGroupAgg:varchar_valid_d2h");
        has_valid_out = true;
    }
    for (uint64_t i = 0ULL; i < row_count; ++i) {
        const uint64_t o = static_cast<uint64_t>(offs_out[static_cast<size_t>(i)]);
        const uint64_t l = static_cast<uint64_t>(lens_out[static_cast<size_t>(i)]);
        if (o + l > bytes_out.size()) {
            return false;
        }
    }
    return true;
}

DeviceColumn CopyRawViewToOwnedDeviceColumn(const PrimitivesApiTable &papi,
                                               const TenzzaColumnView &raw_view,
                                               const DeviceBuffer &d_arange, uint64_t row_count,
                                               const LogicalType &ltype, TenzzaDType dtype,
                                               int32_t device_id) {
    const uint64_t vcap =
        (dtype == TENZZA_DTYPE_VARCHAR) ? std::max<uint64_t>(1ULL, raw_view.byte_count) : 0ULL;
    const bool has_valid = (raw_view.has_nulls != 0u && raw_view.d_valid_bits != nullptr);
    DeviceColumn dst =
        AllocateDeviceColumn(ltype, dtype, row_count, vcap, has_valid, device_id);
    TenzzaColumnView src_v = raw_view;
    src_v.row_count = row_count;
    src_v.dtype = static_cast<int32_t>(dtype);
    src_v.storage_kind = TENZZA_STORAGE_FLAT;
    TenzzaColumnView dst_v = dst.MakeMutableView();
    CheckPrimStatus(papi.gather(&src_v, d_arange.As<int32_t>(), row_count, 0u, &dst_v, device_id),
                   "S1LocalDictSliceGroupAgg:copy_raw_view_gather");
    dst.row_count = row_count;
    dst.byte_count = (dtype == TENZZA_DTYPE_VARCHAR) ? dst_v.byte_count : dst.byte_count;
    dst.has_nulls = (dst_v.has_nulls != 0u);
    if (dtype == TENZZA_DTYPE_VARCHAR) {
        EnsureVarcharLengthsOnGpu(dst, device_id);
    }
    return dst;
}

DeviceColumn MaskColByKeyValidityOnGpu(ExecRuntimeState &state,
                                          const DeviceColumn &key_col,
                                          const DeviceColumn &val_col, bool else_zero_i64) {
    if (!key_col.has_nulls) {
        return ShareColumn(val_col);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 5u;
    prog.output_reg = 4u;
    prog.output_dtype = static_cast<uint8_t>(val_col.dtype);
    prog.num_inputs = 2u;
    prog.max_live_regs = 5u;
    if (val_col.dtype == TENZZA_DTYPE_I128) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }

    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(key_col.dtype);

    prog.instructions[1].opcode = TENZZA_EOP_IS_NOT_NULL;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TENZZA_DTYPE_BOOL;

    prog.instructions[2].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = static_cast<uint8_t>(val_col.dtype);

    prog.instructions[3].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].result_type = static_cast<uint8_t>(val_col.dtype);
    if (else_zero_i64) {
        prog.instructions[3].imm_i64 = 0LL;
    } else {
        prog.instructions[3].flags = TENZZA_EXPR_INSTR_FLAG_CONST_NULL;
    }

    prog.instructions[4].opcode = TENZZA_EOP_CASE_WHEN;
    prog.instructions[4].dst_reg = 4u;
    prog.instructions[4].src0_reg = 1u;
    prog.instructions[4].src1_reg = 2u;
    prog.instructions[4].src2_reg = 3u;
    prog.instructions[4].result_type = static_cast<uint8_t>(val_col.dtype);

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&key_col);
    ins.push_back(&val_col);
    return RunCompiledProgramOnGpu(state, prog, ins, val_col.logical_type);
}

DeviceColumn ComputeAffineSumI128OnGpu(ExecRuntimeState &state,
                                          const DeviceColumn &sum_i128,
                                          const DeviceColumn &cnt_i64, int64_t offset) {
    if (offset == 0LL) {
        return ShareColumn(sum_i128);
    }
    DeviceColumn off_col =
        MakeConstantColumnOnGpu(Value::BIGINT(offset), LogicalType::BIGINT, cnt_i64.row_count,
                                state.device_id);
    DeviceColumn prod = BuildLocalDictWeightedProductI128OnGpu(state, off_col, cnt_i64);
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_I128;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;
    prog.flags = TENZZA_EXPR_PROG_FLAG_USES_INT128;

    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_I128;

    prog.instructions[1].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_I128;

    prog.instructions[2].opcode = TENZZA_EOP_ADD;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_I128;

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&sum_i128);
    ins.push_back(&prod);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::HUGEINT);
}

DeviceColumn AddConstF64OnGpu(ExecRuntimeState &state, const DeviceColumn &src_f64,
                                 double offset) {
    if (offset == 0.0) {
        return ShareColumn(src_f64);
    }
    DeviceColumn off_col = MakeConstantColumnOnGpu(
        Value::DOUBLE(offset), LogicalType::DOUBLE, src_f64.row_count, state.device_id);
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

    prog.instructions[2].opcode = TENZZA_EOP_ADD;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_F64;

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&src_f64);
    ins.push_back(&off_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

} // namespace

namespace ops_detail {

// Zero-copy S1 LocalDict fused slice/capture + grouped aggregation directly over compressed
// `VARCHAR_NATIVE_REF` columns (eliminates M-row flat string materialization and supports general
// HAVING COUNT(*) >= min_group_count pushdown, arbitrary subsets/orders of COUNT/SUM/AVG(length+c)
// and MIN/MAX(col), and single-column S1 filters).
bool TryExecuteZeroCopyLocalDictSliceGroupAgg(ExecRuntimeState &state,
                                              const ExecNode &agg_node,
                                              const GroupedAggExecOptions *override_opts,
                                              DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    if (!state.forced_variant.empty() && !forced_a3) {
        return false;
    }
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    if (!s1_api.HasSliceGroupAgg()) {
        return false;
    }
    if (state.device_id != 0 || agg_node.groups.size() != 1u || !agg_node.groups[0] ||
        agg_node.children.size() != 1u || !agg_node.children[0] ||
        agg_node.output_types.size() != 1u + agg_node.expressions.size() ||
        agg_node.output_bindings.size() != agg_node.output_types.size()) {
        return false;
    }
    const bool is_a8_unordered_limit =
        (override_opts != nullptr && override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
    if (!forced_a3 && is_a8_unordered_limit) {
        return false;
    }

    // Peel 0..2 PROJECTION nodes + optional FILTER node down to a single SEQ_SCAN.
    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && proj_chain.size() < 2u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }

    const ExecNode *mid_filter = nullptr;
    const ExecNode *scan_node = nullptr;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN) {
        scan_node = cur;
    } else if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
               cur->children[0] && cur->children[0]->kind == ExecNodeKind::SEQ_SCAN) {
        mid_filter = cur;
        scan_node = cur->children[0].get();
    } else {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    if (!forced_a3 && src.total_rows < 100000ULL) {
        return false;
    }
    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    // Ensure no throw-capable or volatile expressions lurk in peeled projections.
    for (size_t p = 0u; p < proj_chain.size(); ++p) {
        for (size_t i = 0u; i < proj_chain[p]->expressions.size(); ++i) {
            if (proj_chain[p]->expressions[i] &&
                !IsPureDeterministicLocalDictExpr(*proj_chain[p]->expressions[i])) {
                return false;
            }
        }
    }

    auto unwrap_proj_ref = [&](const Expression *expr, size_t start_p,
                               size_t &next_p_out) -> const Expression * {
        size_t p = start_p;
        while (expr != nullptr && p < proj_chain.size()) {
            const ExpressionClass cls = expr->GetExpressionClass();
            if (cls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) {
                    return nullptr;
                }
                const ExecNode *pn = proj_chain[p];
                const Expression *mapped = nullptr;
                for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size();
                     ++i) {
                    if (pn->output_bindings[i] == cr.binding) {
                        mapped = pn->expressions[i].get();
                        break;
                    }
                }
                expr = mapped;
                ++p;
            } else if (cls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = expr->Cast<BoundReferenceExpression>();
                const ExecNode *pn = proj_chain[p];
                expr = (br.index < pn->expressions.size()) ? pn->expressions[br.index].get()
                                                           : nullptr;
                ++p;
            } else {
                break;
            }
        }
        next_p_out = p;
        return expr;
    };

    auto resolve_base_col = [&](const Expression *expr, size_t start_p,
                                StoreColSpec &sp_out) -> bool {
        size_t p = start_p;
        expr = unwrap_proj_ref(expr, start_p, p);
        if (!expr || p != proj_chain.size()) {
            return false;
        }
        const ExecNode *base_node = mid_filter ? mid_filter : scan_node;
        size_t base_slot = base_node->output_bindings.size();
        const ExpressionClass cls = expr->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            for (size_t i = 0u; i < base_node->output_bindings.size(); ++i) {
                if (base_node->output_bindings[i] == cr.binding) {
                    base_slot = i;
                    break;
                }
            }
        } else if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = expr->Cast<BoundReferenceExpression>();
            if (br.index < base_node->output_bindings.size()) {
                base_slot = static_cast<size_t>(br.index);
            }
        } else {
            return false;
        }
        if (base_slot >= base_node->output_bindings.size()) {
            return false;
        }
        size_t scan_slot = base_slot;
        if (mid_filter != nullptr && !mid_filter->projection_map.empty()) {
            if (base_slot >= mid_filter->projection_map.size()) {
                return false;
            }
            scan_slot = static_cast<size_t>(mid_filter->projection_map[base_slot]);
        }
        if (scan_slot >= scan_out_specs.size()) {
            return false;
        }
        sp_out = scan_out_specs[scan_slot];
        return !sp_out.is_row_id;
    };

    // 1. Parse group key expression (must be S1 delimited REGEXP_REPLACE or SUBSTRING on 1 VARCHAR).
    size_t key_p = 0u;
    const Expression *key_expr = unwrap_proj_ref(agg_node.groups[0].get(), 0u, key_p);
    if (!key_expr || key_expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        key_expr->return_type.id() != LogicalTypeId::VARCHAR ||
        agg_node.output_types[0].id() != LogicalTypeId::VARCHAR ||
        !IsPureDeterministicLocalDictExpr(*key_expr)) {
        return false;
    }
    CheckNonBinaryCollationOrThrow(*key_expr);
    CheckNonBinaryCollationInTypeOrThrow(agg_node.output_types[0]);

    const BoundFunctionExpression &key_fn = key_expr->Cast<BoundFunctionExpression>();
    const std::string key_lname = StringUtil::Lower(key_fn.function.name);

    StoreColSpec base_sp;
    int32_t xform_op_kind = -1;
    TenzzaDelimitedCaptureSpec cap_spec;
    std::memset(&cap_spec, 0, sizeof(cap_spec));
    TenzzaStringSliceDesc slice_desc;
    std::memset(&slice_desc, 0, sizeof(slice_desc));

    if (key_lname == "regexp_replace" && key_fn.children.size() == 3u && key_fn.children[0] &&
        key_fn.children[1] && key_fn.children[2] &&
        key_fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        if (!resolve_base_col(key_fn.children[0].get(), key_p, base_sp) || !base_sp.is_varchar) {
            return false;
        }
        std::string pat;
        std::string rep;
        if (!TryExtractConstStringLiteralLocal(*key_fn.children[1], pat) ||
            !TryExtractConstStringLiteralLocal(*key_fn.children[2], rep) ||
            !ParseAnchoredDelimitedCapture(pat, rep, cap_spec)) {
            return false;
        }
        xform_op_kind = static_cast<int32_t>(TENZZA_STR_OP_HOST_EXTRACT);
    } else if ((key_lname == "substring" || key_lname == "substr") &&
               (key_fn.children.size() == 2u || key_fn.children.size() == 3u) &&
               key_fn.children[0] && key_fn.children[1] &&
               key_fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        if (!resolve_base_col(key_fn.children[0].get(), key_p, base_sp) || !base_sp.is_varchar) {
            return false;
        }
        int64_t start_pos = 1LL;
        int64_t slice_len = -1LL;
        if (!TryExtractConstExactInt64Local(*key_fn.children[1], start_pos)) {
            return false;
        }
        if (key_fn.children.size() == 3u) {
            if (!key_fn.children[2] ||
                !TryExtractConstExactInt64Local(*key_fn.children[2], slice_len)) {
                return false;
            }
        }
        slice_desc.start_pos = start_pos;
        slice_desc.slice_len = slice_len;
        slice_desc.is_utf8 = 1u;
        slice_desc.collation_is_non_binary = 0u;
        xform_op_kind = static_cast<int32_t>(TENZZA_STR_OP_SUBSTRING_UTF8);
    } else {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(base_sp.logical_type);

    // 2. Parse optional single-column filter predicate on the exact same base VARCHAR column.
    SingleVarcharS1FilterInfo finfo;
    if (!TryExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, &base_sp,
                                         /*allow_order_ops=*/false, finfo)) {
        return false;
    }

    // 3. Parse every aggregate expression (arbitrary subset & order).
    enum S1OutAggKind {
        S1_OUT_COUNT_STAR = 0,
        S1_OUT_COUNT_COL = 1,
        S1_OUT_SUM_LEN = 2,
        S1_OUT_AVG_LEN = 3,
        S1_OUT_MIN_SRC = 4,
        S1_OUT_MAX_SRC = 5
    };
    struct S1OutAggItem {
        S1OutAggKind kind;
        bool is_utf8;
        bool exact_int_offset;
        int64_t int_offset;
        double f64_offset;
        LogicalType return_type;

        S1OutAggItem()
            : kind(S1_OUT_COUNT_STAR),
              is_utf8(true),
              exact_int_offset(true),
              int_offset(0LL),
              f64_offset(0.0),
              return_type(LogicalType::BIGINT) {}
    };

    std::function<bool(const Expression *, size_t, bool &, int64_t &, double &, bool &, int)>
        parse_affine_len = [&](const Expression *e, size_t cur_p, bool &is_utf8_out,
                               int64_t &int_off_out, double &f64_off_out, bool &exact_int_out,
                               int depth) -> bool {
        if (!e || depth > 8) {
            return false;
        }
        size_t p = cur_p;
        e = unwrap_proj_ref(e, cur_p, p);
        if (!e) {
            return false;
        }
        if (e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) {
                return false;
            }
            const LogicalTypeId sid = ce.child->return_type.id();
            const LogicalTypeId did = ce.return_type.id();
            const bool safe_widen =
                (sid == LogicalTypeId::INTEGER || sid == LogicalTypeId::BIGINT ||
                 sid == LogicalTypeId::HUGEINT) &&
                (did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT ||
                 did == LogicalTypeId::DOUBLE);
            if (!safe_widen) {
                return false;
            }
            return parse_affine_len(ce.child.get(), p, is_utf8_out, int_off_out, f64_off_out,
                                    exact_int_out, depth + 1);
        }
        if (e->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return false;
        }
        const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if ((lname == "length" || lname == "char_length" || lname == "character_length" ||
             lname == "strlen" || lname == "octet_length") &&
            fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            StoreColSpec sp;
            if (!resolve_base_col(fn.children[0].get(), p, sp) || sp.cidx != base_sp.cidx) {
                return false;
            }
            is_utf8_out =
                (lname == "length" || lname == "char_length" || lname == "character_length");
            int_off_out = 0LL;
            f64_off_out = 0.0;
            exact_int_out = true;
            return true;
        }
        if ((lname == "+" || lname == "add" || lname == "-" || lname == "subtract") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
            const LogicalTypeId rid = fn.return_type.id();
            if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::HUGEINT &&
                rid != LogicalTypeId::DOUBLE) {
                return false;
            }
            const bool is_sub = (lname == "-" || lname == "subtract");
            int64_t ci = 0LL;
            double cf = 0.0;
            bool c_exact = false;
            const Expression *other = nullptr;
            if (TryExtractConstNumericOffsetLocal(*fn.children[1], ci, cf, c_exact)) {
                other = fn.children[0].get();
                if (is_sub) {
                    ci = -ci;
                    cf = -cf;
                }
            } else if (!is_sub &&
                       TryExtractConstNumericOffsetLocal(*fn.children[0], ci, cf, c_exact)) {
                other = fn.children[1].get();
            } else {
                return false;
            }
            bool inner_utf8 = true;
            int64_t inner_i = 0LL;
            double inner_f = 0.0;
            bool inner_exact = true;
            if (!parse_affine_len(other, p, inner_utf8, inner_i, inner_f, inner_exact,
                                  depth + 1)) {
                return false;
            }
            is_utf8_out = inner_utf8;
            if (inner_exact && c_exact) {
                const int64_t combined = inner_i + ci;
                if (combined < -(1LL << 40) || combined > (1LL << 40)) {
                    return false;
                }
                int_off_out = combined;
                f64_off_out = static_cast<double>(combined);
                exact_int_out = true;
            } else {
                const double combined_f = inner_f + cf;
                if (!std::isfinite(combined_f)) {
                    return false;
                }
                int_off_out = 0LL;
                f64_off_out = combined_f;
                exact_int_out = false;
            }
            return true;
        }
        return false;
    };

    bool need_len_utf8 = false;
    bool need_len_bytes = false;
    bool need_min_src = false;
    bool need_max_src = false;
    std::vector<S1OutAggItem> out_items;
    out_items.reserve(agg_node.expressions.size());

    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(agg);
        const std::string lname = StringUtil::Lower(agg.function.name);
        S1OutAggItem item;
        item.return_type = agg.return_type;

        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) {
                return false;
            }
            item.kind = S1_OUT_COUNT_STAR;
        } else if (lname == "count" && agg.children.size() == 1u && agg.children[0]) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) {
                return false;
            }
            StoreColSpec sp;
            bool dummy_u = true;
            int64_t dummy_i = 0LL;
            double dummy_f = 0.0;
            bool dummy_ex = true;
            if ((resolve_base_col(agg.children[0].get(), 0u, sp) && sp.cidx == base_sp.cidx) ||
                parse_affine_len(agg.children[0].get(), 0u, dummy_u, dummy_i, dummy_f, dummy_ex,
                                 0)) {
                item.kind = S1_OUT_COUNT_COL;
            } else {
                return false;
            }
        } else if ((lname == "sum" || lname == "sum_no_overflow") && agg.children.size() == 1u &&
                   agg.children[0]) {
            const LogicalTypeId rid = agg.return_type.id();
            if (rid != LogicalTypeId::HUGEINT && rid != LogicalTypeId::BIGINT &&
                rid != LogicalTypeId::DOUBLE) {
                return false;
            }
            if (!parse_affine_len(agg.children[0].get(), 0u, item.is_utf8, item.int_offset,
                                  item.f64_offset, item.exact_int_offset, 0)) {
                return false;
            }
            if (!item.exact_int_offset && rid != LogicalTypeId::DOUBLE) {
                return false;
            }
            item.kind = S1_OUT_SUM_LEN;
            if (item.is_utf8) {
                need_len_utf8 = true;
            } else {
                need_len_bytes = true;
            }
        } else if (lname == "avg" && agg.children.size() == 1u && agg.children[0]) {
            if (agg.return_type.id() != LogicalTypeId::DOUBLE) {
                return false;
            }
            if (!parse_affine_len(agg.children[0].get(), 0u, item.is_utf8, item.int_offset,
                                  item.f64_offset, item.exact_int_offset, 0)) {
                return false;
            }
            item.kind = S1_OUT_AVG_LEN;
            if (item.is_utf8) {
                need_len_utf8 = true;
            } else {
                need_len_bytes = true;
            }
        } else if (lname == "min" && agg.children.size() == 1u && agg.children[0]) {
            StoreColSpec sp;
            if (agg.return_type.id() != LogicalTypeId::VARCHAR ||
                !resolve_base_col(agg.children[0].get(), 0u, sp) || sp.cidx != base_sp.cidx) {
                return false;
            }
            item.kind = S1_OUT_MIN_SRC;
            need_min_src = true;
        } else if (lname == "max" && agg.children.size() == 1u && agg.children[0]) {
            StoreColSpec sp;
            if (agg.return_type.id() != LogicalTypeId::VARCHAR ||
                !resolve_base_col(agg.children[0].get(), 0u, sp) || sp.cidx != base_sp.cidx) {
                return false;
            }
            item.kind = S1_OUT_MAX_SRC;
            need_max_src = true;
        } else {
            return false;
        }
        out_items.push_back(item);
    }

    if (need_len_utf8 && need_len_bytes) {
        return false;
    }

    // 4. Ensure base VARCHAR column is resident in GpuColumnStore as VARCHAR_NATIVE_REF.
    std::unordered_map<uint32_t, DeviceColumn> refs;
    std::vector<StoreColSpec> one_spec(1u, base_sp);
    if (!EnsureStoreBaseColumnRefs(state, src, one_spec, refs)) {
        return false;
    }
    std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit = refs.find(base_sp.cidx);
    if (rit == refs.end() || !rit->second.IsDirectStoreRef() || rit->second.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        return false;
    }

    // 5. Invoke zero-copy S1 LocalDict slice-group-agg entrypoint with RAII device output guard.
    S1LocalDictSliceAggSpecAbi spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.xform_op_kind = xform_op_kind;
    spec.agg_flags = 0u;
    if (need_len_utf8) {
        spec.agg_flags |= kS1LdAggFlagSumLenUtf8;
    } else if (need_len_bytes) {
        spec.agg_flags |= kS1LdAggFlagSumLenBytes;
    }
    if (need_min_src) {
        spec.agg_flags |= kS1LdAggFlagMinSrc;
    }
    if (need_max_src) {
        spec.agg_flags |= kS1LdAggFlagMaxSrc;
    }
    if (finfo.has_neq_empty) {
        spec.agg_flags |= kS1LdAggFlagFilterNeqEmpty;
    }
    spec.min_group_count = (override_opts != nullptr) ? override_opts->min_group_count : 0ULL;
    spec.capture_or_null =
        (xform_op_kind == static_cast<int32_t>(TENZZA_STR_OP_HOST_EXTRACT)) ? &cap_spec : nullptr;
    spec.slice_or_null =
        (xform_op_kind == static_cast<int32_t>(TENZZA_STR_OP_SUBSTRING_UTF8)) ? &slice_desc : nullptr;

    TenzzaLikePatternDesc pred_pat_desc;
    std::memset(&pred_pat_desc, 0, sizeof(pred_pat_desc));
    if (finfo.has_s1_pred) {
        pred_pat_desc = finfo.s1_op.BuildLikeDesc();
        pred_pat_desc.collation_is_non_binary = 0u;
        spec.pred_op_kind = static_cast<int32_t>(finfo.s1_op.op_kind);
        spec.pred_pattern_or_null = finfo.s1_op.has_like_desc ? &pred_pat_desc : nullptr;
    } else {
        spec.pred_op_kind = -1;
        spec.pred_pattern_or_null = nullptr;
    }
    spec.collation_is_non_binary = 0u;

    const bool need_sum_len = (need_len_utf8 || need_len_bytes);
    uint64_t out_num_groups = 0ULL;
    TenzzaColumnView out_key_view;
    TenzzaColumnView out_min_view;
    TenzzaColumnView out_max_view;
    std::memset(&out_key_view, 0, sizeof(out_key_view));
    std::memset(&out_min_view, 0, sizeof(out_min_view));
    std::memset(&out_max_view, 0, sizeof(out_max_view));
    uint64_t *d_out_counts = nullptr;
    uint64_t *d_out_sum_len = nullptr;

    S1SliceAggRawOutputsGuard raw_guard(state.device_id, &out_key_view, &d_out_counts,
                                        &d_out_sum_len, &out_min_view, &out_max_view);

    TenzzaColumnView str_view = rit->second.MakeView();
    const int32_t rc = s1_api.slice_group_agg(
        &str_view, &spec, &out_num_groups, &out_key_view, &d_out_counts,
        need_sum_len ? &d_out_sum_len : nullptr, need_min_src ? &out_min_view : nullptr,
        need_max_src ? &out_max_view : nullptr, state.device_id);

    if (rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
        MapStringEngineStatusToDuckDBException(rc, "s1_local_dict_slice_group_agg");
    }
    if (rc != TENZZA_STRING_OK) {
        return false;
    }

    state.RecordKernelLaunch(1ULL);
    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");

    if (out_num_groups == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                     state.device_id);
        return true;
    }
    if (d_out_counts == nullptr || (need_sum_len && d_out_sum_len == nullptr)) {
        return false;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t G = out_num_groups;
    DeviceTable out;

    if (G <= 16384ULL) {
        // Fast host-backed assembly for small G (typical HAVING / filtered slice-agg): zero extra
        // GPU kernels and exact 128-bit affine arithmetic in <0.1 ms.
        std::vector<uint64_t> h_counts(static_cast<size_t>(G), 0ULL);
        CheckPrimStatus(papi.memcpy_d2h(&h_counts[0], d_out_counts, G * sizeof(uint64_t),
                                       state.device_id),
                       "S1LocalDictSliceGroupAgg:counts_d2h");
        std::vector<uint64_t> h_sum_len;
        if (need_sum_len) {
            h_sum_len.resize(static_cast<size_t>(G), 0ULL);
            CheckPrimStatus(papi.memcpy_d2h(&h_sum_len[0], d_out_sum_len, G * sizeof(uint64_t),
                                           state.device_id),
                           "S1LocalDictSliceGroupAgg:sum_len_d2h");
        }
        std::vector<uint8_t> key_bytes, min_bytes, max_bytes;
        std::vector<uint32_t> key_offs, key_lens, min_offs, min_lens, max_offs, max_lens;
        std::vector<uint64_t> key_valid, min_valid, max_valid;
        bool key_has_valid = false, min_has_valid = false, max_has_valid = false;
        if (!DownloadRawVarcharViewToHostLocal(papi, out_key_view, G, state.device_id, key_bytes,
                                               key_offs, key_lens, key_valid, key_has_valid)) {
            return false;
        }
        if (need_min_src &&
            !DownloadRawVarcharViewToHostLocal(papi, out_min_view, G, state.device_id, min_bytes,
                                               min_offs, min_lens, min_valid, min_has_valid)) {
            return false;
        }
        if (need_max_src &&
            !DownloadRawVarcharViewToHostLocal(papi, out_max_view, G, state.device_id, max_bytes,
                                               max_offs, max_lens, max_valid, max_has_valid)) {
            return false;
        }
        // Release raw GPU outputs immediately after D2H copy.
        raw_guard.Reset();

        auto bit_is_valid = [](const std::vector<uint64_t> &bits, bool has_bits,
                               uint64_t idx) -> bool {
            if (!has_bits) {
                return true;
            }
            const size_t w = static_cast<size_t>(idx >> 6u);
            return w < bits.size() && ((bits[w] >> (idx & 63ULL)) & 1ULL) != 0ULL;
        };

        shared_ptr<ColumnDataCollection> host_coll =
            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, agg_node.output_types);
        ColumnDataAppendState append_state;
        host_coll->InitializeAppend(append_state);
        DataChunk chunk;
        chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_node.output_types);

        for (uint64_t base = 0ULL; base < G; base += static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
            const uint64_t batch =
                std::min<uint64_t>(static_cast<uint64_t>(STANDARD_VECTOR_SIZE), G - base);
            chunk.Reset();
            chunk.SetCardinality(static_cast<idx_t>(batch));

            // Key column (col 0)
            {
                Vector &kv = chunk.data[0];
                string_t *kdst = FlatVector::GetData<string_t>(kv);
                ValidityMask &kval = FlatVector::Validity(kv);
                for (uint64_t j = 0ULL; j < batch; ++j) {
                    const uint64_t g = base + j;
                    if (!bit_is_valid(key_valid, key_has_valid, g)) {
                        kval.SetInvalid(static_cast<idx_t>(j));
                    } else {
                        const uint32_t off = key_offs[static_cast<size_t>(g)];
                        const uint32_t len = key_lens[static_cast<size_t>(g)];
                        const char *ptr =
                            (len > 0u) ? reinterpret_cast<const char *>(&key_bytes[off]) : "";
                        kdst[j] = StringVector::AddString(kv, ptr, len);
                    }
                }
            }

            // Aggregate columns (cols 1..num_aggs)
            for (size_t a = 0u; a < out_items.size(); ++a) {
                const S1OutAggItem &item = out_items[a];
                Vector &av = chunk.data[1u + a];
                ValidityMask &aval = FlatVector::Validity(av);

                if (item.kind == S1_OUT_COUNT_STAR || item.kind == S1_OUT_COUNT_COL) {
                    int64_t *dst = FlatVector::GetData<int64_t>(av);
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j;
                        if (item.kind == S1_OUT_COUNT_COL &&
                            !bit_is_valid(key_valid, key_has_valid, g)) {
                            dst[j] = 0LL;
                        } else {
                            dst[j] = static_cast<int64_t>(h_counts[static_cast<size_t>(g)]);
                        }
                    }
                } else if (item.kind == S1_OUT_SUM_LEN) {
                    if (item.return_type.id() == LogicalTypeId::HUGEINT) {
                        hugeint_t *dst = FlatVector::GetData<hugeint_t>(av);
                        for (uint64_t j = 0ULL; j < batch; ++j) {
                            const uint64_t g = base + j;
                            if (!bit_is_valid(key_valid, key_has_valid, g) ||
                                h_counts[static_cast<size_t>(g)] == 0ULL) {
                                aval.SetInvalid(static_cast<idx_t>(j));
                            } else {
                                const __int128 tot =
                                    static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                    static_cast<__int128>(item.int_offset) *
                                        static_cast<__int128>(h_counts[static_cast<size_t>(g)]);
                                hugeint_t hv;
                                hv.lower = static_cast<uint64_t>(tot);
                                hv.upper = static_cast<int64_t>(tot >> 64);
                                dst[j] = hv;
                            }
                        }
                    } else if (item.return_type.id() == LogicalTypeId::BIGINT) {
                        int64_t *dst = FlatVector::GetData<int64_t>(av);
                        for (uint64_t j = 0ULL; j < batch; ++j) {
                            const uint64_t g = base + j;
                            if (!bit_is_valid(key_valid, key_has_valid, g) ||
                                h_counts[static_cast<size_t>(g)] == 0ULL) {
                                aval.SetInvalid(static_cast<idx_t>(j));
                            } else {
                                const __int128 tot =
                                    static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                    static_cast<__int128>(item.int_offset) *
                                        static_cast<__int128>(h_counts[static_cast<size_t>(g)]);
                                dst[j] = static_cast<int64_t>(tot);
                            }
                        }
                    } else {
                        double *dst = FlatVector::GetData<double>(av);
                        for (uint64_t j = 0ULL; j < batch; ++j) {
                            const uint64_t g = base + j;
                            if (!bit_is_valid(key_valid, key_has_valid, g) ||
                                h_counts[static_cast<size_t>(g)] == 0ULL) {
                                aval.SetInvalid(static_cast<idx_t>(j));
                            } else if (item.exact_int_offset) {
                                const __int128 tot =
                                    static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                    static_cast<__int128>(item.int_offset) *
                                        static_cast<__int128>(h_counts[static_cast<size_t>(g)]);
                                dst[j] = static_cast<double>(tot);
                            } else {
                                dst[j] = static_cast<double>(h_sum_len[static_cast<size_t>(g)]) +
                                         item.f64_offset *
                                             static_cast<double>(h_counts[static_cast<size_t>(g)]);
                            }
                        }
                    }
                } else if (item.kind == S1_OUT_AVG_LEN) {
                    double *dst = FlatVector::GetData<double>(av);
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j;
                        const uint64_t cnt = h_counts[static_cast<size_t>(g)];
                        if (!bit_is_valid(key_valid, key_has_valid, g) || cnt == 0ULL) {
                            aval.SetInvalid(static_cast<idx_t>(j));
                        } else if (item.exact_int_offset) {
                            const __int128 tot =
                                static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                static_cast<__int128>(item.int_offset) * static_cast<__int128>(cnt);
                            dst[j] = static_cast<double>(tot) / static_cast<double>(cnt);
                        } else {
                            dst[j] = static_cast<double>(h_sum_len[static_cast<size_t>(g)]) /
                                         static_cast<double>(cnt) +
                                     item.f64_offset;
                        }
                    }
                } else {
                    const bool is_min = (item.kind == S1_OUT_MIN_SRC);
                    const std::vector<uint8_t> &sb = is_min ? min_bytes : max_bytes;
                    const std::vector<uint32_t> &so = is_min ? min_offs : max_offs;
                    const std::vector<uint32_t> &sl = is_min ? min_lens : max_lens;
                    const std::vector<uint64_t> &sv = is_min ? min_valid : max_valid;
                    const bool shv = is_min ? min_has_valid : max_has_valid;
                    string_t *sdst = FlatVector::GetData<string_t>(av);
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j;
                        if (!bit_is_valid(key_valid, key_has_valid, g) ||
                            !bit_is_valid(sv, shv, g)) {
                            aval.SetInvalid(static_cast<idx_t>(j));
                        } else {
                            const uint32_t off = so[static_cast<size_t>(g)];
                            const uint32_t len = sl[static_cast<size_t>(g)];
                            const char *ptr =
                                (len > 0u) ? reinterpret_cast<const char *>(&sb[off]) : "";
                            sdst[j] = StringVector::AddString(av, ptr, len);
                        }
                    }
                }
            }
            host_coll->Append(append_state, chunk);
        }
        out = MakeHostBackedTable(state, host_coll, agg_node.output_bindings);
    } else {
        // Large G > 16384: adopt into DeviceBuffer-owned device columns purely on GPU.
        DeviceBuffer d_arange = MakeArangeI32OnGpu(0LL, G, state.device_id);
        DeviceColumn key_col = CopyRawViewToOwnedDeviceColumn(
            papi, out_key_view, d_arange, G, agg_node.output_types[0], TENZZA_DTYPE_VARCHAR,
            state.device_id);

        TenzzaColumnView cnt_raw_v;
        std::memset(&cnt_raw_v, 0, sizeof(cnt_raw_v));
        cnt_raw_v.d_data = d_out_counts;
        cnt_raw_v.row_count = G;
        cnt_raw_v.dtype = TENZZA_DTYPE_I64;
        cnt_raw_v.storage_kind = TENZZA_STORAGE_FLAT;
        DeviceColumn cnt_i64 = CopyRawViewToOwnedDeviceColumn(
            papi, cnt_raw_v, d_arange, G, LogicalType::BIGINT, TENZZA_DTYPE_I64, state.device_id);

        DeviceColumn sum_i128;
        if (need_sum_len) {
            TenzzaColumnView sum_raw_v;
            std::memset(&sum_raw_v, 0, sizeof(sum_raw_v));
            sum_raw_v.d_data = d_out_sum_len;
            sum_raw_v.row_count = G;
            sum_raw_v.dtype = TENZZA_DTYPE_U64;
            sum_raw_v.storage_kind = TENZZA_STORAGE_FLAT;
            DeviceColumn sum_u64 = CopyRawViewToOwnedDeviceColumn(
                papi, sum_raw_v, d_arange, G, LogicalType::UBIGINT, TENZZA_DTYPE_U64, state.device_id);
            sum_i128 = CastColumnOnGpu(state, sum_u64, LogicalType::HUGEINT);
        }

        DeviceColumn min_col;
        if (need_min_src) {
            min_col = CopyRawViewToOwnedDeviceColumn(papi, out_min_view, d_arange, G,
                                                     LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR,
                                                     state.device_id);
        }
        DeviceColumn max_col;
        if (need_max_src) {
            max_col = CopyRawViewToOwnedDeviceColumn(papi, out_max_view, d_arange, G,
                                                     LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR,
                                                     state.device_id);
        }
        // Release raw GPU outputs immediately after copying into DeviceBuffer-owned columns.
        raw_guard.Reset();

        out.row_count = G;
        out.device_id = state.device_id;
        out.bindings = agg_node.output_bindings;
        out.columns.reserve(1u + out_items.size());
        out.columns.push_back(ShareColumn(key_col));

        for (size_t a = 0u; a < out_items.size(); ++a) {
            const S1OutAggItem &item = out_items[a];
            DeviceColumn col;
            if (item.kind == S1_OUT_COUNT_STAR) {
                col = ShareColumn(cnt_i64);
            } else if (item.kind == S1_OUT_COUNT_COL) {
                col = MaskColByKeyValidityOnGpu(state, key_col, cnt_i64, /*else_zero_i64=*/true);
            } else if (item.kind == S1_OUT_SUM_LEN) {
                if (item.exact_int_offset) {
                    DeviceColumn tot128 =
                        ComputeAffineSumI128OnGpu(state, sum_i128, cnt_i64, item.int_offset);
                    tot128 =
                        MaskColByKeyValidityOnGpu(state, key_col, tot128, /*else_zero_i64=*/false);
                    col = (item.return_type.id() == LogicalTypeId::HUGEINT)
                              ? std::move(tot128)
                              : CastColumnOnGpu(state, tot128, item.return_type);
                } else {
                    DeviceColumn sum_f64 = CastColumnOnGpu(state, sum_i128, LogicalType::DOUBLE);
                    DeviceColumn off_col = MakeConstantColumnOnGpu(
                        Value::DOUBLE(item.f64_offset), LogicalType::DOUBLE, G, state.device_id);
                    DeviceColumn prod_f64 =
                        BuildLocalDictWeightedProductF64OnGpu(state, off_col, cnt_i64);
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
                    prog.instructions[2].opcode = TENZZA_EOP_ADD;
                    prog.instructions[2].dst_reg = 2u;
                    prog.instructions[2].src0_reg = 0u;
                    prog.instructions[2].src1_reg = 1u;
                    prog.instructions[2].result_type = TENZZA_DTYPE_F64;
                    std::vector<const DeviceColumn *> ins;
                    ins.push_back(&sum_f64);
                    ins.push_back(&prod_f64);
                    DeviceColumn tot_f64 =
                        RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
                    col = MaskColByKeyValidityOnGpu(state, key_col, tot_f64,
                                                    /*else_zero_i64=*/false);
                }
            } else if (item.kind == S1_OUT_AVG_LEN) {
                if (item.exact_int_offset) {
                    DeviceColumn tot128 =
                        ComputeAffineSumI128OnGpu(state, sum_i128, cnt_i64, item.int_offset);
                    DeviceColumn avg_f64 =
                        BuildLocalDictWeightedAvgDivF64OnGpu(state, tot128, cnt_i64);
                    col = MaskColByKeyValidityOnGpu(state, key_col, avg_f64,
                                                    /*else_zero_i64=*/false);
                } else {
                    DeviceColumn avg_f64 =
                        BuildLocalDictWeightedAvgDivF64OnGpu(state, sum_i128, cnt_i64);
                    avg_f64 = AddConstF64OnGpu(state, avg_f64, item.f64_offset);
                    col = MaskColByKeyValidityOnGpu(state, key_col, avg_f64,
                                                    /*else_zero_i64=*/false);
                }
            } else if (item.kind == S1_OUT_MIN_SRC) {
                col = ShareColumn(min_col);
            } else {
                col = ShareColumn(max_col);
            }
            col.logical_type = item.return_type;
            out.columns.push_back(std::move(col));
        }
    }

    // Honor pushed TOP_N / LIMIT options if ExecuteAggregateNodeImpl was invoked from TOP_N.
    if (override_opts != nullptr && override_opts->has_limit) {
        if (out.row_count == 0ULL || override_opts->offset_m >= out.row_count ||
            override_opts->limit_k == 0ULL) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        EnsureHostTableUploadedToGpu(state, out);
        const uint64_t clamped_limit =
            std::min<uint64_t>(override_opts->limit_k, out.row_count - override_opts->offset_m);
        if (override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max() &&
            override_opts->order_by_agg_idx < out_items.size()) {
            TenzzaSortKeySpec sk;
            std::memset(&sk, 0, sizeof(sk));
            sk.col_idx = static_cast<uint32_t>(1u + override_opts->order_by_agg_idx);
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
        } else {
            out = SliceTable(out, override_opts->offset_m, clamped_limit, state.device_id);
            out.bindings = agg_node.output_bindings;
        }
    }

    out_table = std::move(out);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
