// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Exact integer AVG finalization changes: MITNAR-1.0, TenzzaLab 2026.
// Zero-copy S1 LocalDict slice grouped aggregation.
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/ops_internal.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/substring_slice.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

struct S1SliceAggRawOutputsGuard {
    int32_t device_id;
    TenzzaColumnView *views[3];
    uint64_t **ptrs[2];

    S1SliceAggRawOutputsGuard(int32_t dev_id, TenzzaColumnView *kv, uint64_t **cp, uint64_t **slp,
                              TenzzaColumnView *mnv, TenzzaColumnView *mxv)
        : device_id(dev_id) {
        views[0] = kv; views[1] = mnv; views[2] = mxv;
        ptrs[0] = cp; ptrs[1] = slp;
    }
    ~S1SliceAggRawOutputsGuard() { Reset(); }

    void Reset() {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        std::vector<void *> uniq;
        uniq.reserve(16u);
        auto add = [&](void *p) {
            if (!p) return;
            for (size_t i = 0u; i < uniq.size(); ++i) if (uniq[i] == p) return;
            uniq.push_back(p);
        };
        for (int i = 0; i < 3; ++i) {
            TenzzaColumnView *v = views[i];
            if (!v) continue;
            add(v->d_data); add(v->d_offs); add(v->d_lens); add(v->d_valid_bits);
            v->d_data = nullptr; v->d_offs = nullptr; v->d_lens = nullptr; v->d_valid_bits = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (ptrs[i] && *ptrs[i]) { add(*ptrs[i]); *ptrs[i] = nullptr; }
        }
        if (papi.device_free) {
            for (size_t i = 0u; i < uniq.size(); ++i) (void)papi.device_free(uniq[i], device_id);
        }
    }
    S1SliceAggRawOutputsGuard(const S1SliceAggRawOutputsGuard &) = delete;
    S1SliceAggRawOutputsGuard &operator=(const S1SliceAggRawOutputsGuard &) = delete;
};

struct HostVarcharColumn {
    std::vector<uint8_t> bytes;
    std::vector<uint32_t> offs, lens;
    std::vector<uint64_t> valid;
    bool has_valid;
    HostVarcharColumn() : has_valid(false) {}

    bool Valid(uint64_t idx) const {
        if (!has_valid) return true;
        const size_t w = static_cast<size_t>(idx >> 6u);
        return w < valid.size() && ((valid[w] >> (idx & 63ULL)) & 1ULL) != 0ULL;
    }
};

bool ExtractConstExactInt64Local(const Expression &expr, int64_t &out_val) {
    bool is_null = false;
    if (ExtractConstInt64Value(expr, is_null, out_val) && !is_null) return true;
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    return !ce.value.IsNull() && ce.value.type().id() == LogicalTypeId::HUGEINT &&
           Hugeint::TryCast<int64_t>(HugeIntValue::Get(ce.value), out_val);
}

bool ExtractConstExactIntOffsetLocal(const Expression &expr, int64_t &int_out) {
    int64_t iv = 0LL;
    if (ExtractConstExactInt64Local(expr, iv)) {
        if (iv < -(1LL << 40) || iv > (1LL << 40)) return false;
        int_out = iv;
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    const LogicalTypeId id = ce.value.type().id();
    if (ce.value.IsNull() || (id != LogicalTypeId::DOUBLE && id != LogicalTypeId::FLOAT)) return false;
    const double dv = ce.value.GetValue<double>();
    if (!std::isfinite(dv) || std::trunc(dv) != dv ||
        dv < -static_cast<double>(1LL << 40) || dv > static_cast<double>(1LL << 40)) {
        return false;
    }
    int_out = static_cast<int64_t>(dv);
    return true;
}

bool DownloadRawVarcharViewToHostLocal(const PrimitivesApiTable &papi, const TenzzaColumnView &view,
                                       uint64_t row_count, int32_t device_id, HostVarcharColumn &out) {
    out = HostVarcharColumn();
    if (row_count == 0ULL) return true;
    if (!view.d_offs) return false;
    if (view.byte_count > 0ULL) {
        if (!view.d_data) return false;
        out.bytes.resize(static_cast<size_t>(view.byte_count));
        CheckPrimStatus(papi.memcpy_d2h(&out.bytes[0], view.d_data, view.byte_count, device_id),
                        "S1SliceAgg:varchar_bytes_d2h");
    }
    if (view.d_lens) {
        out.offs.resize(static_cast<size_t>(row_count), 0u);
        out.lens.resize(static_cast<size_t>(row_count), 0u);
        CheckPrimStatus(papi.memcpy_d2h(&out.offs[0], view.d_offs, row_count * sizeof(uint32_t), device_id),
                        "S1SliceAgg:varchar_offs_d2h");
        CheckPrimStatus(papi.memcpy_d2h(&out.lens[0], view.d_lens, row_count * sizeof(uint32_t), device_id),
                        "S1SliceAgg:varchar_lens_d2h");
    } else {
        out.offs.resize(static_cast<size_t>(row_count) + 1u, 0u);
        CheckPrimStatus(papi.memcpy_d2h(&out.offs[0], view.d_offs, (row_count + 1ULL) * sizeof(uint32_t),
                                        device_id),
                        "S1SliceAgg:varchar_offs_plus1_d2h");
        out.lens.resize(static_cast<size_t>(row_count), 0u);
        for (uint64_t i = 0ULL; i < row_count; ++i) {
            if (out.offs[static_cast<size_t>(i + 1ULL)] < out.offs[static_cast<size_t>(i)]) return false;
            out.lens[static_cast<size_t>(i)] =
                out.offs[static_cast<size_t>(i + 1ULL)] - out.offs[static_cast<size_t>(i)];
        }
    }
    if (view.has_nulls != 0u && view.d_valid_bits) {
        const uint64_t words = BitmaskWordCount(row_count);
        out.valid.resize(static_cast<size_t>(words), 0ULL);
        CheckPrimStatus(papi.memcpy_d2h(&out.valid[0], view.d_valid_bits, words * sizeof(uint64_t), device_id),
                        "S1SliceAgg:varchar_valid_d2h");
        out.has_valid = true;
    }
    for (uint64_t i = 0ULL; i < row_count; ++i) {
        if (static_cast<uint64_t>(out.offs[static_cast<size_t>(i)]) +
                static_cast<uint64_t>(out.lens[static_cast<size_t>(i)]) > out.bytes.size()) {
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
    const uint64_t vcap = (dtype == TENZZA_DTYPE_VARCHAR) ? std::max<uint64_t>(1ULL, raw_view.byte_count) : 0ULL;
    const bool has_valid = (raw_view.has_nulls != 0u && raw_view.d_valid_bits != nullptr);
    DeviceColumn dst = AllocateDeviceColumn(ltype, dtype, row_count, vcap, has_valid, device_id);
    TenzzaColumnView src_v = raw_view;
    src_v.row_count = row_count;
    src_v.dtype = static_cast<int32_t>(dtype);
    src_v.storage_kind = TENZZA_STORAGE_FLAT;
    TenzzaColumnView dst_v = dst.MakeMutableView();
    CheckPrimStatus(papi.gather(&src_v, d_arange.As<int32_t>(), row_count, 0u, &dst_v, device_id),
                    "S1SliceAgg:copy_raw_view_gather");
    dst.row_count = row_count;
    dst.byte_count = (dtype == TENZZA_DTYPE_VARCHAR) ? dst_v.byte_count : dst.byte_count;
    dst.has_nulls = (dst_v.has_nulls != 0u);
    if (dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(dst, device_id);
    return dst;
}

DeviceColumn MaskColByKeyValidityOnGpu(ExecRuntimeState &state, const DeviceColumn &key_col,
                                       const DeviceColumn &val_col, bool else_zero_i64) {
    if (!key_col.has_nulls) return ShareColumn(val_col);
    const uint8_t vdt = static_cast<uint8_t>(val_col.dtype);
    const uint32_t pf = (val_col.dtype == TENZZA_DTYPE_I128) ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128) : 0u;
    const uint32_t cf = else_zero_i64 ? 0u : static_cast<uint32_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
    fused_stage_op::ExprProgBuilder b(2u, val_col.dtype, pf);
    b.Col(0u, 0u, static_cast<uint8_t>(key_col.dtype)); b.Emit(TENZZA_EOP_IS_NOT_NULL, 1u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    b.Col(2u, 1u, vdt); b.ConstI64(3u, vdt, 0LL, cf); b.Emit(TENZZA_EOP_CASE_WHEN, 4u, 1u, 2u, 3u, vdt);
    std::vector<const DeviceColumn *> ins(2u); ins[0] = &key_col; ins[1] = &val_col;
    return RunCompiledProgramOnGpu(state, b.prog, ins, val_col.logical_type);
}

DeviceColumn AddTwoColsOnGpu(ExecRuntimeState &state, const DeviceColumn &a, const DeviceColumn &b_col, TenzzaDType dt, const LogicalType &out_ltype) {
    const uint8_t udt = static_cast<uint8_t>(dt);
    const uint32_t pf = (dt == TENZZA_DTYPE_I128) ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128) : 0u;
    fused_stage_op::ExprProgBuilder pb(2u, dt, pf);
    pb.Col(0u, 0u, udt); pb.Col(1u, 1u, udt); pb.Emit(TENZZA_EOP_ADD, 2u, 0u, 1u, 0u, udt);
    std::vector<const DeviceColumn *> ins(2u); ins[0] = &a; ins[1] = &b_col;
    return RunCompiledProgramOnGpu(state, pb.prog, ins, out_ltype);
}

DeviceColumn ComputeAffineSumI128OnGpu(ExecRuntimeState &state, const DeviceColumn &sum_i128,
                                       const DeviceColumn &cnt_i64, int64_t offset) {
    if (offset == 0LL) return ShareColumn(sum_i128);
    DeviceColumn off_col =
        MakeConstantColumnOnGpu(Value::BIGINT(offset), LogicalType::BIGINT, cnt_i64.row_count, state.device_id);
    DeviceColumn prod = BuildLocalDictWeightedProductI128OnGpu(state, off_col, cnt_i64);
    return AddTwoColsOnGpu(state, sum_i128, prod, TENZZA_DTYPE_I128, LogicalType::HUGEINT);
}

bool HasS1DoubleL1OverflowOnGpu(ExecRuntimeState &state, const PrimitivesApiTable &papi,
                                const DeviceColumn &key_col, const DeviceColumn &cnt_i64,
                                const DeviceColumn &l1_i128) {
    fused_stage_op::ExprProgBuilder b(3u, TENZZA_DTYPE_BOOL, TENZZA_EXPR_PROG_FLAG_USES_INT128);
    b.Col(0u, 0u, static_cast<uint8_t>(key_col.dtype));
    b.Emit(TENZZA_EOP_IS_NOT_NULL, 1u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    b.Col(2u, 1u, TENZZA_DTYPE_I64);
    b.ConstI64(3u, TENZZA_DTYPE_I64, 0LL);
    b.Emit(TENZZA_EOP_GREATER_THAN, 4u, 2u, 3u, 0u, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_AND, 5u, 1u, 4u, 0u, TENZZA_DTYPE_BOOL);
    b.Col(6u, 2u, TENZZA_DTYPE_I128);
    b.ConstI64(7u, TENZZA_DTYPE_I64, (1LL << 53));
    b.Emit(TENZZA_EOP_CAST, 8u, 7u, 0u, 0u, TENZZA_DTYPE_I128);
    b.Emit(TENZZA_EOP_GREATER_THAN, 9u, 6u, 8u, 0u, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_AND, 10u, 5u, 9u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(3u);
    ins[0] = &key_col; ins[1] = &cnt_i64; ins[2] = &l1_i128;
    DeviceColumn bad_mask = RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::BOOLEAN);
    const uint64_t n = bad_mask.row_count;
    if (n == 0ULL) return false;
    if (!papi.select_nonzero) return true;
    DeviceBuffer d_bad_ids(n * sizeof(uint32_t), state.device_id);
    uint64_t bad_cnt = 0ULL;
    if (papi.select_nonzero(bad_mask.data.As<uint8_t>(),
                            bad_mask.has_nulls ? bad_mask.valid_bits.As<uint64_t>() : nullptr,
                            n, d_bad_ids.As<uint32_t>(), &bad_cnt, state.device_id) != TENZZA_PRIM_OK) {
        return true;
    }
    return bad_cnt > 0ULL;
}

} // namespace

namespace ops_detail {

// Zero-copy S1 LocalDict fused slice/capture + grouped aggregation directly over compressed
// `VARCHAR_NATIVE_REF` columns (arbitrary subsets/orders of COUNT/SUM/AVG(length+c), MIN/MAX(col),
// HAVING COUNT(*) >= min_group_count pushdown, and single-column S1 filters).
bool ExecuteZeroCopyLocalDictSliceGroupAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                              const GroupedAggExecOptions *override_opts,
                                              DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan)) return false;
    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    if (!state.forced_variant.empty() && !forced_a3) return false;
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    if (!s1_api.HasSliceGroupAgg() || agg_node.groups.size() != 1u || !agg_node.groups[0] ||
        agg_node.children.size() != 1u || !agg_node.children[0] ||
        agg_node.output_types.size() != 1u + agg_node.expressions.size() ||
        agg_node.output_bindings.size() != agg_node.output_types.size()) {
        return false;
    }
    const bool is_a8_unordered_limit =
        (override_opts != nullptr && override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
    if (!forced_a3 && is_a8_unordered_limit) return false;

    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = nullptr;
    agg_sink_detail::PeelProjectionsBelow(agg_node, 2u, proj_chain, cur);
    for (size_t p = 0u; p < proj_chain.size(); ++p) {
        if (proj_chain[p]->expressions.size() != proj_chain[p]->output_bindings.size()) return false;
        for (size_t i = 0u; i < proj_chain[p]->expressions.size(); ++i) {
            if (proj_chain[p]->expressions[i] &&
                !IsPureDeterministicLocalDictExpr(*proj_chain[p]->expressions[i])) {
                return false;
            }
        }
    }

    const ExecNode *mid_filter = nullptr, *scan_node = nullptr;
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
    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveStoreScanSource(state, *scan_node, src) || (!forced_a3 && src.total_rows < 100000ULL) ||
        !ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    auto unwrap_proj_ref = [&](const Expression *expr, size_t start_p, size_t &next_p_out) -> const Expression * {
        size_t p = start_p;
        while (expr != nullptr && p < proj_chain.size()) {
            const ExecNode *pn = proj_chain[p];
            size_t slot = 0u;
            if (!agg_sink_detail::ResolveExprColSlot(*expr, pn->output_bindings, pn->expressions.size(), slot)) {
                break;
            }
            expr = pn->expressions[slot].get();
            ++p;
        }
        next_p_out = p;
        return expr;
    };

    auto resolve_base_col = [&](const Expression *expr, size_t start_p, StoreColSpec &sp_out) -> bool {
        size_t p = start_p;
        expr = unwrap_proj_ref(expr, start_p, p);
        if (!expr || p != proj_chain.size()) return false;
        const ExecNode *base_node = mid_filter ? mid_filter : scan_node;
        size_t base_slot = 0u;
        if (!agg_sink_detail::ResolveExprColSlot(*expr, base_node->output_bindings,
                                                 base_node->output_bindings.size(), base_slot)) {
            return false;
        }
        size_t scan_slot = base_slot;
        if (mid_filter && !mid_filter->projection_map.empty()) {
            if (base_slot >= mid_filter->projection_map.size()) return false;
            scan_slot = static_cast<size_t>(mid_filter->projection_map[base_slot]);
        }
        if (scan_slot >= scan_out_specs.size()) return false;
        sp_out = scan_out_specs[scan_slot];
        return !sp_out.is_row_id;
    };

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
    const std::string key_cname = CanonicalFuncName(key_fn);
    StoreColSpec base_sp;
    int32_t xform_op_kind = -1;
    TenzzaDelimitedCaptureSpec cap_spec;
    std::memset(&cap_spec, 0, sizeof(cap_spec));
    TenzzaStringSliceDesc slice_desc;
    std::memset(&slice_desc, 0, sizeof(slice_desc));

    if (key_cname == "regexp_replace" && key_fn.children.size() == 3u && key_fn.children[0] &&
        key_fn.children[1] && key_fn.children[2] &&
        key_fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        std::string pat, rep;
        bool is_null_p = false, is_null_r = false;
        if (!resolve_base_col(key_fn.children[0].get(), key_p, base_sp) || !base_sp.is_varchar ||
            !ExtractConstVarcharValue(*key_fn.children[1], is_null_p, pat) || is_null_p ||
            !ExtractConstVarcharValue(*key_fn.children[2], is_null_r, rep) || is_null_r ||
            !ParseAnchoredDelimitedCapture(pat, rep, cap_spec)) {
            return false;
        }
        xform_op_kind = static_cast<int32_t>(TENZZA_STR_OP_HOST_EXTRACT);
    } else if (key_cname == "substring" &&
               (key_fn.children.size() == 2u || key_fn.children.size() == 3u) &&
               key_fn.children[0] && key_fn.children[1] &&
               key_fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        int64_t start_pos = 1LL, slice_len = -1LL;
        if (!resolve_base_col(key_fn.children[0].get(), key_p, base_sp) || !base_sp.is_varchar ||
            !ExtractConstExactInt64Local(*key_fn.children[1], start_pos) ||
            (key_fn.children.size() == 3u &&
             (!key_fn.children[2] || !ExtractConstExactInt64Local(*key_fn.children[2], slice_len)))) {
            return false;
        }
        if (!NormalizeSubstringSlice(key_fn, start_pos, slice_len)) return false;
        slice_desc.start_pos = start_pos;
        slice_desc.slice_len = slice_len;
        slice_desc.is_utf8 = 1u;
        xform_op_kind = static_cast<int32_t>(TENZZA_STR_OP_SUBSTRING_UTF8);
    } else {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(base_sp.logical_type);

    SingleVarcharS1FilterInfo finfo;
    if (!ExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, &base_sp,
                                         false, finfo)) {
        return false;
    }

    enum S1OutAggKind {
        S1_OUT_COUNT_STAR = 0, S1_OUT_COUNT_COL = 1, S1_OUT_SUM_LEN = 2,
        S1_OUT_AVG_LEN = 3, S1_OUT_MIN_SRC = 4, S1_OUT_MAX_SRC = 5
    };
    struct S1OutAggItem {
        S1OutAggKind kind;
        bool is_utf8, input_is_double;
        int64_t int_offset;
        LogicalType return_type;
        S1OutAggItem()
            : kind(S1_OUT_COUNT_STAR), is_utf8(true), input_is_double(false), int_offset(0LL),
              return_type(LogicalType::BIGINT) {}
    };

    std::function<bool(const Expression *, size_t, bool &, int64_t &, bool &, int)>
        parse_affine_len = [&](const Expression *e, size_t cur_p, bool &is_utf8_out,
                               int64_t &int_off_out, bool &is_double_out,
                               int depth) -> bool {
        if (!e || depth > 8) return false;
        size_t p = cur_p;
        e = unwrap_proj_ref(e, cur_p, p);
        if (!e) return false;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) return false;
            const LogicalTypeId sid = ce.child->return_type.id(), did = ce.return_type.id();
            const bool safe_widen =
                (sid == LogicalTypeId::INTEGER || sid == LogicalTypeId::BIGINT ||
                 sid == LogicalTypeId::HUGEINT) &&
                (did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT ||
                 did == LogicalTypeId::DOUBLE);
            if (!safe_widen || !parse_affine_len(ce.child.get(), p, is_utf8_out, int_off_out,
                                                 is_double_out, depth + 1)) return false;
            if (did == LogicalTypeId::DOUBLE) is_double_out = true;
            return true;
        }
        if (e->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
        const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
        const std::string cname = CanonicalFuncName(fn);
        if ((cname == "length" || cname == "strlen" || cname == "octet_length") &&
            fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            StoreColSpec sp;
            if (!resolve_base_col(fn.children[0].get(), p, sp) || sp.cidx != base_sp.cidx) return false;
            is_utf8_out = (cname == "length");
            int_off_out = 0LL; is_double_out = false;
            return true;
        }
        if ((cname == "+" || cname == "-") && fn.children.size() == 2u && fn.children[0] &&
            fn.children[1]) {
            const LogicalTypeId rid = fn.return_type.id();
            if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::HUGEINT &&
                rid != LogicalTypeId::DOUBLE) {
                return false;
            }
            const bool is_sub = (cname == "-");
            int64_t ci = 0LL;
            const Expression *other = nullptr;
            if (ExtractConstExactIntOffsetLocal(*fn.children[1], ci)) {
                other = fn.children[0].get();
                if (is_sub) ci = -ci;
            } else if (!is_sub && ExtractConstExactIntOffsetLocal(*fn.children[0], ci)) {
                other = fn.children[1].get();
            } else {
                return false;
            }
            bool inner_utf8 = true, inner_double = false;
            int64_t inner_i = 0LL;
            if (!parse_affine_len(other, p, inner_utf8, inner_i, inner_double, depth + 1)) {
                return false;
            }
            const int64_t combined = inner_i + ci;
            if (combined < -(1LL << 40) || combined > (1LL << 40)) return false;
            is_utf8_out = inner_utf8;
            int_off_out = combined;
            is_double_out = inner_double || (rid == LogicalTypeId::DOUBLE);
            return true;
        }
        return false;
    };

    bool need_len_utf8 = false, need_len_bytes = false, need_min_src = false, need_max_src = false;
    std::vector<S1OutAggItem> out_items;
    out_items.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(agg);
        const std::string cname = CanonicalFuncName(agg);
        S1OutAggItem item;
        item.return_type = agg.return_type;
        if (cname == "count_star" || (cname == "count" && agg.children.empty())) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) return false;
            item.kind = S1_OUT_COUNT_STAR;
        } else if (cname == "count" && agg.children.size() == 1u && agg.children[0]) {
            StoreColSpec sp;
            bool du = true, dd = false;
            int64_t di = 0LL;
            if (agg.return_type.id() != LogicalTypeId::BIGINT ||
                !((resolve_base_col(agg.children[0].get(), 0u, sp) && sp.cidx == base_sp.cidx) ||
                  parse_affine_len(agg.children[0].get(), 0u, du, di, dd, 0))) {
                return false;
            }
            item.kind = S1_OUT_COUNT_COL;
        } else if ((cname == "sum" || cname == "sum_no_overflow") && agg.children.size() == 1u &&
                   agg.children[0]) {
            const LogicalTypeId rid = agg.return_type.id();
            if ((rid != LogicalTypeId::HUGEINT && rid != LogicalTypeId::BIGINT &&
                 rid != LogicalTypeId::DOUBLE) ||
                !parse_affine_len(agg.children[0].get(), 0u, item.is_utf8, item.int_offset,
                                  item.input_is_double, 0) ||
                (item.input_is_double && rid != LogicalTypeId::DOUBLE)) {
                return false;
            }
            const uint64_t abs_off = static_cast<uint64_t>(item.int_offset < 0LL ? -item.int_offset : item.int_offset);
            if (item.input_is_double &&
                static_cast<__int128>(abs_off) * static_cast<__int128>(src.total_rows) > (static_cast<__int128>(1) << 52)) {
                return false;
            }
            item.kind = S1_OUT_SUM_LEN;
            (item.is_utf8 ? need_len_utf8 : need_len_bytes) = true;
        } else if (cname == "avg" && agg.children.size() == 1u && agg.children[0]) {
            if (agg.return_type.id() != LogicalTypeId::DOUBLE ||
                !parse_affine_len(agg.children[0].get(), 0u, item.is_utf8, item.int_offset,
                                  item.input_is_double, 0)) {
                return false;
            }
            const uint64_t abs_off = static_cast<uint64_t>(item.int_offset < 0LL ? -item.int_offset : item.int_offset);
            if (item.input_is_double &&
                static_cast<__int128>(abs_off) * static_cast<__int128>(src.total_rows) > (static_cast<__int128>(1) << 52)) {
                return false;
            }
            item.kind = S1_OUT_AVG_LEN;
            (item.is_utf8 ? need_len_utf8 : need_len_bytes) = true;
        } else if ((cname == "min" || cname == "max") && agg.children.size() == 1u && agg.children[0]) {
            StoreColSpec sp;
            if (agg.return_type.id() != LogicalTypeId::VARCHAR ||
                !resolve_base_col(agg.children[0].get(), 0u, sp) || sp.cidx != base_sp.cidx) {
                return false;
            }
            const bool is_min = (cname == "min");
            item.kind = is_min ? S1_OUT_MIN_SRC : S1_OUT_MAX_SRC;
            (is_min ? need_min_src : need_max_src) = true;
        } else {
            return false;
        }
        out_items.push_back(item);
    }
    if (need_len_utf8 && need_len_bytes) return false;

    std::unordered_map<uint32_t, DeviceColumn> refs;
    std::vector<StoreColSpec> one_spec(1u, base_sp);
    if (!EnsureStoreBaseColumnRefs(state, src, one_spec, refs)) return false;
    std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit = refs.find(base_sp.cidx);
    if (rit == refs.end() || !rit->second.IsDirectStoreRef() ||
        rit->second.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        rit->second.device_id != state.device_id) {
        return false;
    }

    S1LocalDictSliceAggSpecAbi spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.xform_op_kind = xform_op_kind;
    if (need_len_utf8) spec.agg_flags |= kS1LdAggFlagSumLenUtf8;
    else if (need_len_bytes) spec.agg_flags |= kS1LdAggFlagSumLenBytes;
    if (need_min_src) spec.agg_flags |= kS1LdAggFlagMinSrc;
    if (need_max_src) spec.agg_flags |= kS1LdAggFlagMaxSrc;
    if (finfo.has_neq_empty) spec.agg_flags |= kS1LdAggFlagFilterNeqEmpty;
    spec.min_group_count = override_opts ? override_opts->min_group_count : 0ULL;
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
    }

    const bool need_sum_len = (need_len_utf8 || need_len_bytes);
    uint64_t out_num_groups = 0ULL;
    TenzzaColumnView out_key_view, out_min_view, out_max_view;
    std::memset(&out_key_view, 0, sizeof(out_key_view));
    std::memset(&out_min_view, 0, sizeof(out_min_view));
    std::memset(&out_max_view, 0, sizeof(out_max_view));
    uint64_t *d_out_counts = nullptr, *d_out_sum_len = nullptr;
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
    if (rc != TENZZA_STRING_OK) return false;

    state.RecordKernelLaunch(1ULL);
    const size_t var_pos = state.stats.executed_variants.size();
    auto record_a3 = [&]() {
        const bool had_a3 = std::find(state.stats.executed_variants.begin(), state.stats.executed_variants.end(),
                                      "agg.a3_compressed_preagg") != state.stats.executed_variants.end();
        state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
        if (!had_a3 && var_pos < state.stats.executed_variants.size()) {
            std::rotate(state.stats.executed_variants.begin() + static_cast<std::vector<std::string>::difference_type>(var_pos),
                        state.stats.executed_variants.end() - 1, state.stats.executed_variants.end());
            if (var_pos == 0u) {
                state.stats.primary_variant = "agg.a3_compressed_preagg";
                state.stats.primary_operator_family = "grouped_agg_compressed_preagg";
            }
        }
    };
    if (out_num_groups == 0ULL) {
        record_a3();
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    }
    if (!d_out_counts || (need_sum_len && !d_out_sum_len)) return false;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t G = out_num_groups;
    DeviceTable out;
    DeviceBuffer d_arange;

    auto copy_v = [&](const TenzzaColumnView &v) -> DeviceColumn {
        return CopyRawViewToOwnedDeviceColumn(papi, v, d_arange, G, LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, state.device_id);
    };
    if (G <= 16384ULL) {
        std::vector<uint64_t> h_counts(static_cast<size_t>(G), 0ULL), h_sum_len;
        CheckPrimStatus(papi.memcpy_d2h(&h_counts[0], d_out_counts, G * sizeof(uint64_t), state.device_id), "S1SliceAgg:counts_d2h");
        if (need_sum_len) {
            h_sum_len.resize(static_cast<size_t>(G), 0ULL);
            CheckPrimStatus(papi.memcpy_d2h(&h_sum_len[0], d_out_sum_len, G * sizeof(uint64_t), state.device_id), "S1SliceAgg:sum_len_d2h");
        }
        HostVarcharColumn h_key, h_min, h_max;
        if (!DownloadRawVarcharViewToHostLocal(papi, out_key_view, G, state.device_id, h_key) ||
            (need_min_src && !DownloadRawVarcharViewToHostLocal(papi, out_min_view, G, state.device_id, h_min)) ||
            (need_max_src && !DownloadRawVarcharViewToHostLocal(papi, out_max_view, G, state.device_id, h_max))) return false;
        raw_guard.Reset();
        if (need_sum_len) {
            for (size_t a = 0u; a < out_items.size(); ++a) {
                const S1OutAggItem &item = out_items[a];
                if (!item.input_is_double || (item.kind != S1_OUT_SUM_LEN && item.kind != S1_OUT_AVG_LEN)) continue;
                const uint64_t abs_off = static_cast<uint64_t>(item.int_offset < 0LL ? -item.int_offset : item.int_offset);
                for (uint64_t g = 0ULL; g < G; ++g) {
                    const uint64_t cnt = h_counts[static_cast<size_t>(g)];
                    if (!h_key.Valid(g) || cnt == 0ULL) continue;
                    const __int128 l1 = static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                        static_cast<__int128>(abs_off) * static_cast<__int128>(cnt);
                    if (l1 > (static_cast<__int128>(1) << 53)) return false;
                }
            }
        }

        auto fill_str_vec = [&](Vector &vec, uint64_t base, uint64_t batch, const HostVarcharColumn &hc, bool mask_by_key) {
            string_t *sdst = FlatVector::GetData<string_t>(vec);
            ValidityMask &sval = FlatVector::Validity(vec);
            for (uint64_t j = 0ULL; j < batch; ++j) {
                const uint64_t g = base + j;
                if ((mask_by_key && !h_key.Valid(g)) || !hc.Valid(g)) sval.SetInvalid(static_cast<idx_t>(j));
                else {
                    const uint32_t len = hc.lens[static_cast<size_t>(g)];
                    const char *ptr = len ? reinterpret_cast<const char *>(&hc.bytes[hc.offs[static_cast<size_t>(g)]]) : "";
                    sdst[j] = StringVector::AddString(vec, ptr, len);
                }
            }
        };

        auto host_coll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, agg_node.output_types);
        ColumnDataAppendState append_state; host_coll->InitializeAppend(append_state);
        DataChunk chunk; chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_node.output_types);
        for (uint64_t base = 0ULL; base < G; base += static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
            const uint64_t batch = std::min<uint64_t>(static_cast<uint64_t>(STANDARD_VECTOR_SIZE), G - base);
            chunk.Reset(); chunk.SetCardinality(static_cast<idx_t>(batch));
            fill_str_vec(chunk.data[0], base, batch, h_key, false);
            for (size_t a = 0u; a < out_items.size(); ++a) {
                const S1OutAggItem &item = out_items[a];
                Vector &av = chunk.data[1u + a]; ValidityMask &aval = FlatVector::Validity(av);
                if (item.kind == S1_OUT_COUNT_STAR || item.kind == S1_OUT_COUNT_COL) {
                    int64_t *dst = FlatVector::GetData<int64_t>(av);
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j;
                        dst[j] = (item.kind == S1_OUT_COUNT_COL && !h_key.Valid(g)) ? 0LL : static_cast<int64_t>(h_counts[static_cast<size_t>(g)]);
                    }
                } else if (item.kind == S1_OUT_SUM_LEN || item.kind == S1_OUT_AVG_LEN) {
                    const bool is_avg = (item.kind == S1_OUT_AVG_LEN);
                    const LogicalTypeId rid = item.return_type.id();
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j, cnt = h_counts[static_cast<size_t>(g)];
                        if (!h_key.Valid(g) || cnt == 0ULL) { aval.SetInvalid(static_cast<idx_t>(j)); continue; }
                        const uint64_t slen = h_sum_len[static_cast<size_t>(g)];
                        const __int128 tot_i = static_cast<__int128>(slen) + static_cast<__int128>(item.int_offset) * static_cast<__int128>(cnt);
                        if (is_avg) {
                            if (item.input_is_double) {
                                FlatVector::GetData<double>(av)[j] = static_cast<double>(tot_i) / static_cast<double>(cnt);
                            } else {
                                hugeint_t hv; hv.lower = static_cast<uint64_t>(tot_i); hv.upper = static_cast<int64_t>(tot_i >> 64);
                                FlatVector::GetData<double>(av)[j] = static_cast<double>(Hugeint::Cast<long double>(hv) / cnt);
                            }
                        } else if (rid == LogicalTypeId::HUGEINT) {
                            hugeint_t hv; hv.lower = static_cast<uint64_t>(tot_i); hv.upper = static_cast<int64_t>(tot_i >> 64);
                            FlatVector::GetData<hugeint_t>(av)[j] = hv;
                        } else if (rid == LogicalTypeId::BIGINT) {
                            FlatVector::GetData<int64_t>(av)[j] = static_cast<int64_t>(tot_i);
                        } else {
                            FlatVector::GetData<double>(av)[j] = static_cast<double>(tot_i);
                        }
                    }
                } else {
                    fill_str_vec(av, base, batch, (item.kind == S1_OUT_MIN_SRC) ? h_min : h_max, true);
                }
            }
            host_coll->Append(append_state, chunk);
        }
        out = MakeHostBackedTable(state, host_coll, agg_node.output_bindings);
    } else {
        d_arange = MakeArangeI32OnGpu(0LL, G, state.device_id);
        DeviceColumn key_col = CopyRawViewToOwnedDeviceColumn(papi, out_key_view, d_arange, G, agg_node.output_types[0], TENZZA_DTYPE_VARCHAR, state.device_id);
        auto copy_raw_scalar = [&](void *d_ptr, const LogicalType &lt, TenzzaDType dt) -> DeviceColumn {
            TenzzaColumnView rv; std::memset(&rv, 0, sizeof(rv));
            rv.d_data = d_ptr; rv.row_count = G; rv.dtype = static_cast<int32_t>(dt); rv.storage_kind = TENZZA_STORAGE_FLAT;
            return CopyRawViewToOwnedDeviceColumn(papi, rv, d_arange, G, lt, dt, state.device_id);
        };
        DeviceColumn cnt_i64 = copy_raw_scalar(d_out_counts, LogicalType::BIGINT, TENZZA_DTYPE_I64), sum_i128;
        if (need_sum_len) sum_i128 = CastColumnOnGpu(state, copy_raw_scalar(d_out_sum_len, LogicalType::UBIGINT, TENZZA_DTYPE_U64), LogicalType::HUGEINT);
        DeviceColumn min_col = need_min_src ? copy_v(out_min_view) : DeviceColumn();
        DeviceColumn max_col = need_max_src ? copy_v(out_max_view) : DeviceColumn();
        raw_guard.Reset();
        if (need_sum_len) {
            bool has_double_len = false;
            int64_t max_abs_off = 0LL;
            for (size_t a = 0u; a < out_items.size(); ++a) {
                const S1OutAggItem &item = out_items[a];
                if (!item.input_is_double || (item.kind != S1_OUT_SUM_LEN && item.kind != S1_OUT_AVG_LEN)) continue;
                has_double_len = true;
                const int64_t abs_off = item.int_offset < 0LL ? -item.int_offset : item.int_offset;
                if (abs_off > max_abs_off) max_abs_off = abs_off;
            }
            if (has_double_len) {
                DeviceColumn l1_i128 = ComputeAffineSumI128OnGpu(state, sum_i128, cnt_i64, max_abs_off);
                if (HasS1DoubleL1OverflowOnGpu(state, papi, key_col, cnt_i64, l1_i128)) return false;
            }
        }

        out.row_count = G; out.device_id = state.device_id; out.bindings = agg_node.output_bindings;
        out.columns.reserve(1u + out_items.size()); out.columns.push_back(ShareColumn(key_col));
        for (size_t a = 0u; a < out_items.size(); ++a) {
            const S1OutAggItem &item = out_items[a]; DeviceColumn col;
            if (item.kind == S1_OUT_COUNT_STAR) col = ShareColumn(cnt_i64);
            else if (item.kind == S1_OUT_COUNT_COL) col = MaskColByKeyValidityOnGpu(state, key_col, cnt_i64, true);
            else if (item.kind == S1_OUT_SUM_LEN) {
                DeviceColumn tot128 = MaskColByKeyValidityOnGpu(state, key_col, ComputeAffineSumI128OnGpu(state, sum_i128, cnt_i64, item.int_offset), false);
                col = (item.return_type.id() == LogicalTypeId::HUGEINT) ? std::move(tot128) : CastColumnOnGpu(state, tot128, item.return_type);
            } else if (item.kind == S1_OUT_AVG_LEN) {
                DeviceColumn tot128 = ComputeAffineSumI128OnGpu(state, sum_i128, cnt_i64, item.int_offset);
                DeviceColumn avg_f64 = item.input_is_double
                    ? agg_sink_detail::FinalizeMorselAvg(state, CastColumnOnGpu(state, tot128, LogicalType::DOUBLE), cnt_i64, LogicalType::DOUBLE)
                    : agg_sink_detail::FinalizeMorselAvg(state, tot128, cnt_i64, LogicalType::BIGINT);
                col = MaskColByKeyValidityOnGpu(state, key_col, avg_f64, false);
            } else {
                col = ShareColumn((item.kind == S1_OUT_MIN_SRC) ? min_col : max_col);
            }
            col.logical_type = item.return_type; out.columns.push_back(std::move(col));
        }
    }

    if (override_opts && override_opts->has_limit) {
        if (out.row_count > 0ULL && override_opts->offset_m < out.row_count && override_opts->limit_k > 0ULL) {
            EnsureHostTableUploadedToGpu(state, out);
        }
        out = ApplyDeferredDictTopKOnGpu(state, std::move(out), agg_node, *override_opts, 1u, out_items.size());
        out.bindings = agg_node.output_bindings;
    }
    record_a3();
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
