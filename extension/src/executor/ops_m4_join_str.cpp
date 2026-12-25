// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 String (2-Pass Unicode Case, Unified NFA Regex) & Join
// (Sort-Merge Range Join J7, ASOF JOIN J8) GPU Executors (strict -std=c++11).
// SC-08 compliant (uses CanonicalFuncName; zero raw function.name checks).

#include "executor/ops_m4_general.hpp"
#include "executor/ops_m4_internal.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_relational_ext.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

// RAII owner for raw device buffers allocated by tenzza_string_* extended C ABI calls
// (freed via tenzza_device_free if not adopted).
struct ScopedM4RawView {
    TenzzaColumnView view;
    int32_t device_id;
    bool adopted;

    explicit ScopedM4RawView(int32_t dev_id) : device_id(dev_id), adopted(false) {
        std::memset(&view, 0, sizeof(view));
    }

    ~ScopedM4RawView() {
        if (!adopted) {
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            if (papi.device_free != nullptr) {
                if (view.d_data != nullptr) (void)papi.device_free(view.d_data, device_id);
                if (view.d_offs != nullptr) (void)papi.device_free(view.d_offs, device_id);
                if (view.d_lens != nullptr) (void)papi.device_free(view.d_lens, device_id);
                if (view.d_valid_bits != nullptr) {
                    (void)papi.device_free(view.d_valid_bits, device_id);
                }
            }
        }
    }

    ScopedM4RawView(const ScopedM4RawView &) = delete;
    ScopedM4RawView &operator=(const ScopedM4RawView &) = delete;
};

DeviceColumn AdoptRawFlatViewOnGpu(ScopedM4RawView &guard, const LogicalType &ltype,
                                   TenzzaDType dtype, int32_t device_id) {
    DeviceColumn col;
    col.logical_type = ltype;
    col.dtype = dtype;
    col.row_count = guard.view.row_count;
    col.byte_count = guard.view.byte_count;
    col.has_nulls = (guard.view.has_nulls != 0u);
    col.device_id = device_id;
    col.storage_kind = TENZZA_STORAGE_FLAT;

    if (dtype == TENZZA_DTYPE_VARCHAR) {
        if (guard.view.d_data != nullptr) {
            col.data = DeviceBuffer::Adopt(
                guard.view.d_data, std::max<uint64_t>(1ULL, guard.view.byte_count), device_id);
        }
        if (guard.view.d_offs != nullptr) {
            col.offsets = DeviceBuffer::Adopt(
                guard.view.d_offs, (guard.view.row_count + 1ULL) * sizeof(uint32_t), device_id);
        }
        if (guard.view.d_lens != nullptr && guard.view.row_count > 0ULL) {
            col.lengths = DeviceBuffer::Adopt(
                guard.view.d_lens, guard.view.row_count * sizeof(uint32_t), device_id);
        }
    } else if (guard.view.d_data != nullptr) {
        const uint64_t elem_bytes = DTypeElementBytes(dtype);
        col.data = DeviceBuffer::Adopt(
            guard.view.d_data,
            std::max<uint64_t>(1ULL, guard.view.row_count * std::max<uint64_t>(1ULL, elem_bytes)),
            device_id);
    }
    if (guard.view.d_valid_bits != nullptr) {
        const uint64_t words = std::max<uint64_t>(1ULL, BitmaskWordCount(guard.view.row_count));
        col.valid_bits = DeviceBuffer::Adopt(
            guard.view.d_valid_bits, words * sizeof(uint64_t), device_id);
    }
    guard.adopted = true;
    if (dtype == TENZZA_DTYPE_VARCHAR && col.row_count > 0ULL && col.lengths.Empty() &&
        !col.offsets.Empty()) {
        EnsureVarcharLengthsOnGpu(col, device_id);
    }
    return col;
}

bool TryExtractConstVarcharLocal(ClientContext &client, const Expression &expr,
                                 bool &is_null_out, std::string &val_out) {
    is_null_out = false;
    val_out.clear();
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &v = expr.Cast<BoundConstantExpression>().value;
        if (v.IsNull()) {
            is_null_out = true;
            return true;
        }
        if (v.type().id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        val_out = StringValue::Get(v);
        return true;
    }
    if (!expr.IsFoldable()) {
        return false;
    }
    Value folded;
    if (!ExpressionExecutor::TryEvaluateScalar(client, expr, folded)) {
        return false;
    }
    if (folded.IsNull()) {
        is_null_out = true;
        return true;
    }
    if (folded.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    val_out = StringValue::Get(folded);
    return true;
}

} // namespace

// ============================================================================
// 1. 2-Pass Variable-Length Unicode UPPER / LOWER
// ============================================================================

bool TryEvalUnicodeCase2PassOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                                  bool to_upper, const LogicalType &out_ltype,
                                  DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    TenzzaStringUnicodeCase2PassAccessorFn fn = GetStringUnicodeCase2PassFn();
    if (fn == nullptr || src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
        return true;
    }

    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    if (src_col.IsStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }
    const TenzzaColumnView src_view = eff_src->MakeView();

    // Support both engine-allocated output (d_data == nullptr on entry, caller frees via
    // tenzza_device_free) and caller-allocated output (BUFFER_TOO_SMALL retry).
    ScopedM4RawView raw_guard(state.device_id);
    int32_t rc = fn(&src_view, to_upper ? 1u : 0u, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_OK) {
        out_col = AdoptRawFlatViewOnGpu(raw_guard, out_ltype, TENZZA_DTYPE_VARCHAR,
                                        state.device_id);
        state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL || rc == TENZZA_STRING_ERR_INVALID_ARG) {
        const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
        uint64_t cap = (raw_guard.view.byte_count > 0ULL)
                           ? raw_guard.view.byte_count
                           : std::max<uint64_t>(64ULL, eff_src->byte_count * 2ULL + 64ULL);
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (cap > kMaxFlatVarcharCap) {
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: tenzza_string_unicode_case_2pass exceeds 32-bit offset limit");
            }
            DeviceColumn dst = AllocateDeviceColumn(
                out_ltype, TENZZA_DTYPE_VARCHAR, eff_src->row_count, cap, true, state.device_id);
            TenzzaColumnView dst_view = dst.MakeMutableView();
            rc = fn(&src_view, to_upper ? 1u : 0u, &dst_view, state.device_id);
            if (rc == TENZZA_STRING_OK) {
                dst.row_count = dst_view.row_count;
                dst.byte_count = dst_view.byte_count;
                dst.has_nulls = (dst_view.has_nulls != 0u);
                EnsureVarcharLengthsOnGpu(dst, state.device_id);
                out_col = std::move(dst);
                state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
                state.RecordKernelLaunch(1ULL);
                return true;
            }
            if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL && attempt < 3) {
                uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, cap * 2ULL);
                if (next_cap > kMaxFlatVarcharCap) {
                    next_cap = (dst_view.byte_count > cap) ? dst_view.byte_count
                                                           : kMaxFlatVarcharCap;
                }
                if (next_cap > cap) {
                    cap = next_cap;
                    continue;
                }
            }
            break;
        }
    }
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        return false;
    }
    MapStringEngineStatusToDuckDBException(rc, "tenzza_string_unicode_case_2pass");
    return false;
}

// ============================================================================
// 2. Unified GPU NFA Regex (MATCHES / FULL_MATCH / EXTRACT / REPLACE)
// ============================================================================

bool ValidateRegexNfaWithEngine(const std::string &pattern,
                                const std::string *rewrite_or_null,
                                const std::string &options,
                                TenzzaRegexNfaMode mode,
                                int32_t group_idx) {
    TenzzaStringRegexNfaValidateAccessorFn vfn = GetStringRegexNfaValidateFn();
    if (vfn == nullptr) {
        return false;
    }
    const char *pat_ptr = pattern.empty() ? "" : pattern.data();
    const char *rew_ptr =
        (rewrite_or_null != nullptr) ? (rewrite_or_null->empty() ? "" : rewrite_or_null->data())
                                     : nullptr;
    const uint32_t rew_len =
        (rewrite_or_null != nullptr) ? static_cast<uint32_t>(rewrite_or_null->size()) : 0u;
    const char *opt_ptr = options.empty() ? nullptr : options.data();
    const uint32_t opt_len = static_cast<uint32_t>(options.size());
    return vfn(pat_ptr, static_cast<uint32_t>(pattern.size()), rew_ptr, rew_len, opt_ptr, opt_len,
               static_cast<uint8_t>(mode), group_idx) == TENZZA_STRING_OK;
}

bool TryEvalRegexNfaOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                          DeviceColumn &out_col) {
    const std::string lname = CanonicalFuncName(fn);
    TenzzaRegexNfaMode mode = TENZZA_REGEX_NFA_MATCHES;
    TenzzaDType out_dtype = TENZZA_DTYPE_BOOL;
    const Expression *src_expr = nullptr;
    const Expression *pat_expr = nullptr;
    const Expression *rew_expr = nullptr;
    const Expression *group_expr = nullptr;
    const Expression *opts_expr = nullptr;

    if (lname == "regexp_matches" || lname == "regexp_full_match") {
        if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] ||
            !fn.children[1] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.return_type.id() != LogicalTypeId::BOOLEAN) {
            return false;
        }
        if (fn.children.size() == 3u &&
            (!fn.children[2] || fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR)) {
            return false;
        }
        mode = (lname == "regexp_full_match") ? TENZZA_REGEX_NFA_FULL_MATCH
                                              : TENZZA_REGEX_NFA_MATCHES;
        out_dtype = TENZZA_DTYPE_BOOL;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
        if (fn.children.size() == 3u) {
            opts_expr = fn.children[2].get();
        }
    } else if (lname == "regexp_extract") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || fn.children.size() < 2u ||
            fn.children.size() > 4u || !fn.children[0] || !fn.children[1] ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        if (fn.children.size() >= 3u) {
            if (!fn.children[2] || !fn.children[2]->return_type.IsIntegral()) {
                return false;
            }
            group_expr = fn.children[2].get();
        }
        if (fn.children.size() == 4u) {
            if (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR) {
                return false;
            }
            opts_expr = fn.children[3].get();
        }
        mode = TENZZA_REGEX_NFA_EXTRACT;
        out_dtype = TENZZA_DTYPE_VARCHAR;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
    } else if (lname == "regexp_replace") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR ||
            (fn.children.size() != 3u && fn.children.size() != 4u) || !fn.children[0] ||
            !fn.children[1] || !fn.children[2] ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        if (fn.children.size() == 4u &&
            (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR)) {
            return false;
        }
        mode = TENZZA_REGEX_NFA_REPLACE;
        out_dtype = TENZZA_DTYPE_VARCHAR;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
        rew_expr = fn.children[2].get();
        if (fn.children.size() == 4u) {
            opts_expr = fn.children[3].get();
        }
    } else {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(src_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(pat_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    if (rew_expr != nullptr) {
        CheckNonBinaryCollationInTypeOrThrow(rew_expr->return_type);
    }

    TenzzaStringRegexNfaEvalAccessorFn eval_fn = GetStringRegexNfaEvalFn();
    if (eval_fn == nullptr) {
        return false;
    }

    bool pat_null = false, rew_null = false, group_null = false, opts_null = false;
    std::string pat_str, rew_str, opts_str;
    int64_t group_val = 0LL;

    if (!TryExtractConstVarcharLocal(state.exec_ctx.client, *pat_expr, pat_null, pat_str)) {
        return false;
    }
    if (rew_expr != nullptr &&
        !TryExtractConstVarcharLocal(state.exec_ctx.client, *rew_expr, rew_null, rew_str)) {
        return false;
    }
    if (group_expr != nullptr &&
        !m4_detail::TryExtractConstInt64Local(state.exec_ctx.client, *group_expr, group_null, group_val)) {
        return false;
    }
    if (opts_expr != nullptr &&
        !TryExtractConstVarcharLocal(state.exec_ctx.client, *opts_expr, opts_null, opts_str)) {
        return false;
    }

    if (pat_null || rew_null || group_null || opts_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.regex_nfa", "string_regex_nfa");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (group_val < 0LL || group_val > 9LL) {
        return false;
    }

    const std::string *rew_ptr_opt = (rew_expr != nullptr) ? &rew_str : nullptr;
    if (GetStringRegexNfaValidateFn() != nullptr &&
        !ValidateRegexNfaWithEngine(pat_str, rew_ptr_opt, opts_str, mode,
                                    static_cast<int32_t>(group_val))) {
        return false;
    }

    DeviceColumn src = EvaluateExprOnGpu(state, input, *src_expr, site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, out_dtype, 0ULL, 0ULL, true,
                                       state.device_id);
        state.RecordVariant("str.regex_nfa", "string_regex_nfa");
        return true;
    }
    if (src.IsStoreRef() || src.IsTransientDict()) {
        EnsureFlatOnGpu(src, state.device_id);
    }

    TenzzaRegexNfaSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.op_mode = static_cast<uint8_t>(mode);
    spec.extract_group_idx = static_cast<int32_t>(group_val);
    spec.pattern_len = static_cast<uint32_t>(pat_str.size());
    spec.h_pattern = pat_str.empty() ? "" : pat_str.data();
    if (rew_expr != nullptr) {
        spec.h_rewrite_or_null = rew_str.empty() ? "" : rew_str.data();
        spec.rewrite_len = static_cast<uint32_t>(rew_str.size());
    }
    if (!opts_str.empty()) {
        spec.h_options_or_null = opts_str.data();
        spec.options_len = static_cast<uint32_t>(opts_str.size());
        for (size_t i = 0u; i < opts_str.size(); ++i) {
            const char ch = opts_str[i];
            if (ch == 'g') {
                spec.global_replace = 1u;
            } else if (ch == 'i') {
                spec.case_insensitive = 1u;
            } else if (ch == 'c') {
                spec.case_insensitive = 0u;
            } else if (ch == 's') {
                spec.dot_matches_nl = 1u;
            } else if (ch == 'm' || ch == 'n' || ch == 'p') {
                spec.dot_matches_nl = 0u;
            }
        }
    }

    const TenzzaColumnView src_view = src.MakeView();
    ScopedM4RawView raw_guard(state.device_id);
    const int32_t rc = eval_fn(&src_view, &spec, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        if (state.forced_variant == "str.regex_nfa") {
            MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regex_nfa_eval");
        }
        return false;
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_regex_nfa_eval exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regex_nfa_eval");
    }

    out_col = AdoptRawFlatViewOnGpu(raw_guard, fn.return_type, out_dtype, state.device_id);
    state.RecordVariant("str.regex_nfa", "string_regex_nfa");
    state.RecordKernelLaunch(1ULL);
    return true;
}

// ============================================================================
// 5. Sort-Merge Range Join (J7) & ASOF JOIN (J8)
// ============================================================================

bool TryExecuteRangeSortMergeJoinOnGpu(ExecRuntimeState &state, const DeviceTable &build_src,
                                       const DeviceTable &probe_src,
                                       const TenzzaTableDesc &build_desc,
                                       const TenzzaTableDesc &probe_desc,
                                       const TenzzaJoinPlanDesc &plan,
                                       uint64_t init_cap_pairs, DeviceBuffer &d_probe_ids,
                                       DeviceBuffer &d_build_ids,
                                       TenzzaJoinResultDesc &res_out) {
    (void)build_src;
    (void)probe_src;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinRangeSortMerge()) {
        return false;
    }

    uint64_t cap_pairs = std::max<uint64_t>(64ULL, init_cap_pairs);
    for (int attempt = 0; attempt < 8; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::memset(&res_out, 0, sizeof(res_out));
        res_out.capacity_pairs = cap_pairs;
        d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        res_out.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
        res_out.d_build_row_ids_out = d_build_ids.As<int32_t>();

        const int32_t rc =
            api.join_range_sort_merge(&build_desc, &probe_desc, &plan, &res_out, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            uint64_t next_cap = std::max<uint64_t>(res_out.out_match_count, cap_pairs * 2ULL);
            if (next_cap <= cap_pairs) {
                next_cap = cap_pairs + 1024ULL;
            }
            cap_pairs = next_cap;
            continue;
        }
        if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) {
            if (state.forced_variant == "join.j7_sort_merge_range") {
                ThrowOnJoinStatus(rc);
            }
            return false;
        }
        ThrowOnJoinStatus(rc);
        res_out.executed_variant = static_cast<int32_t>(TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE);
        return true;
    }
    throw InternalException("tenzza_join_range_sort_merge exceeded buffer resize attempts");
}

DeviceTable ExecuteAsofJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinAsof()) {
        throw NotImplementedException(
            "tenzza_join_asof_eval unavailable in libtenzza_engine");
    }

    DeviceTable lhs_table = ExecuteExecNode(state, *node.children[0]);
    DeviceTable rhs_table = ExecuteExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs_table);
    EnsureHostTableUploadedToGpu(state, rhs_table);
    EnsureCompactedOnGpu(lhs_table, state.device_id);
    EnsureCompactedOnGpu(rhs_table, state.device_id);

    TenzzaJoinKind join_kind = TENZZA_JOIN_INNER;
    bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides) || flipped_sides) {
        throw NotImplementedException("Unsupported JoinType in GPU ASOF JOIN");
    }
    if (join_kind != TENZZA_JOIN_INNER && join_kind != TENZZA_JOIN_LEFT &&
        join_kind != TENZZA_JOIN_RIGHT && join_kind != TENZZA_JOIN_FULL &&
        join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI) {
        throw NotImplementedException("ASOF JOIN only supports INNER, LEFT, RIGHT, FULL, SEMI, ANTI");
    }

    std::vector<DeviceColumn> probe_key_cols;
    std::vector<DeviceColumn> build_key_cols;
    std::vector<TenzzaColumnView> probe_views;
    std::vector<TenzzaColumnView> build_views;
    std::vector<TenzzaJoinKeySpec> equi_keys;
    uint32_t probe_asof_col_idx = 0u;
    uint32_t build_asof_col_idx = 0u;
    uint8_t asof_cmp_op = 0u;
    bool found_asof_cond = false;

    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);

        TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ;
        bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, rop, is_ndf)) {
            throw NotImplementedException("Unsupported ASOF join comparison operator");
        }

        DeviceColumn l_key =
            EvaluateExprOnGpu(state, lhs_table, *cond.left, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn r_key =
            EvaluateExprOnGpu(state, rhs_table, *cond.right, ExprLoweringSite::JOIN_RESIDUAL);
        if (l_key.IsNativeNested()) {
            l_key = EncodeNativeNestedSortKeyOnGpu(l_key, state.device_id);
        } else if (l_key.logical_type.id() == LogicalTypeId::INTERVAL ||
                   l_key.logical_type.id() == LogicalTypeId::TIME_TZ) {
            l_key = MakeTemporalComparisonKey(state, l_key);
        } else if (l_key.IsStoreRef() || l_key.IsTransientDict()) {
            EnsureFlatOnGpu(l_key, state.device_id);
        }
        if (r_key.IsNativeNested()) {
            r_key = EncodeNativeNestedSortKeyOnGpu(r_key, state.device_id);
        } else if (r_key.logical_type.id() == LogicalTypeId::INTERVAL ||
                   r_key.logical_type.id() == LogicalTypeId::TIME_TZ) {
            r_key = MakeTemporalComparisonKey(state, r_key);
        } else if (r_key.IsStoreRef() || r_key.IsTransientDict()) {
            EnsureFlatOnGpu(r_key, state.device_id);
        }
        if (l_key.dtype != r_key.dtype) {
            r_key = CastColumnOnGpu(state, r_key, l_key.logical_type);
        }

        const uint32_t p_idx = static_cast<uint32_t>(probe_key_cols.size());
        const uint32_t b_idx = static_cast<uint32_t>(build_key_cols.size());
        probe_key_cols.push_back(std::move(l_key));
        build_key_cols.push_back(std::move(r_key));

        if (rop == TENZZA_JOIN_CMP_EQ) {
            if (equi_keys.size() >= 15u) {
                throw NotImplementedException("ASOF JOIN exceeds 15 equality partition keys");
            }
            TenzzaJoinKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.build_col_idx = b_idx;
            ks.probe_col_idx = p_idx;
            ks.is_not_distinct_from = is_ndf ? 1u : 0u;
            ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
            equi_keys.push_back(ks);
        } else if (rop == TENZZA_JOIN_CMP_LT || rop == TENZZA_JOIN_CMP_LE ||
                   rop == TENZZA_JOIN_CMP_GT || rop == TENZZA_JOIN_CMP_GE) {
            if (found_asof_cond) {
                throw NotImplementedException("ASOF JOIN expects exactly 1 inequality condition");
            }
            found_asof_cond = true;
            probe_asof_col_idx = p_idx;
            build_asof_col_idx = b_idx;
            asof_cmp_op = static_cast<uint8_t>(rop);
        } else {
            throw NotImplementedException("Unsupported inequality operator in ASOF JOIN");
        }
    }
    if (!found_asof_cond) {
        throw NotImplementedException("ASOF JOIN missing inequality condition");
    }

    probe_views.reserve(probe_key_cols.size());
    for (size_t i = 0u; i < probe_key_cols.size(); ++i) {
        probe_views.push_back(probe_key_cols[i].MakeView());
    }
    build_views.reserve(build_key_cols.size());
    for (size_t i = 0u; i < build_key_cols.size(); ++i) {
        build_views.push_back(build_key_cols[i].MakeView());
    }

    TenzzaTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(probe_views.size());
    probe_desc.row_count = lhs_table.row_count;
    probe_desc.cols = probe_views.empty() ? nullptr : probe_views.data();

    TenzzaTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(build_views.size());
    build_desc.row_count = rhs_table.row_count;
    build_desc.cols = build_views.empty() ? nullptr : build_views.data();

    TenzzaAsofJoinPlanDesc aplan;
    std::memset(&aplan, 0, sizeof(aplan));
    aplan.join_kind = static_cast<int32_t>(join_kind);
    aplan.num_equi_keys = static_cast<uint32_t>(equi_keys.size());
    aplan.equi_keys_or_null = equi_keys.empty() ? nullptr : equi_keys.data();
    aplan.build_asof_col_idx = build_asof_col_idx;
    aplan.probe_asof_col_idx = probe_asof_col_idx;
    aplan.asof_cmp_op = asof_cmp_op;
    aplan.collation_is_non_binary = 0u;

    if (node.join_predicate != nullptr) {
        if (join_kind != TENZZA_JOIN_INNER && join_kind != TENZZA_JOIN_LEFT &&
            join_kind != TENZZA_JOIN_RIGHT && join_kind != TENZZA_JOIN_FULL) {
            throw NotImplementedException(
                "ASOF JOIN residual predicate only supports INNER, LEFT, RIGHT, FULL");
        }
        return ExecuteAsofJoinWithResidualOnGpu(state, node, lhs_table, rhs_table, join_kind,
                                                build_desc, probe_desc, aplan);
    }

    uint64_t cap_pairs = std::max<uint64_t>(
        64ULL, (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL)
                   ? (lhs_table.row_count + rhs_table.row_count)
                   : lhs_table.row_count);
    DeviceBuffer d_probe_ids;
    DeviceBuffer d_build_ids;
    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));

    const bool probe_only = (join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI);
    for (int attempt = 0; attempt < 6; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::memset(&jres, 0, sizeof(jres));
        jres.capacity_pairs = cap_pairs;
        d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
        if (!probe_only) {
            d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
            jres.d_build_row_ids_out = d_build_ids.As<int32_t>();
        }
        const int32_t rc =
            api.join_asof_eval(&build_desc, &probe_desc, &aplan, &jres, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            cap_pairs = std::max<uint64_t>(jres.out_match_count, cap_pairs * 2ULL);
            continue;
        }
        ThrowOnJoinStatus(rc);
        break;
    }

    state.RecordVariant("join.j8_asof", "hash_join_asof");
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_rows = jres.out_match_count;
    if (out_rows == 0ULL) {
        return m4_detail::MakeEmptyM4SchemaTable(node.output_types, node.output_bindings, state.device_id);
    }

    DeviceTable out;
    out.row_count = out_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    const bool lhs_nullable = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    const bool rhs_nullable = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL);

    auto append_gathered = [&](const DeviceTable &src, const vector<idx_t> &pmap,
                               const int32_t *d_ids, bool allow_null_sentinel) {
        if (pmap.empty()) {
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                out.columns.push_back(GatherColumn(src.columns[c], d_ids, out_rows,
                                                   allow_null_sentinel, state.device_id));
            }
        } else {
            for (size_t i = 0u; i < pmap.size(); ++i) {
                out.columns.push_back(GatherColumn(src.columns[pmap[i]], d_ids, out_rows,
                                                   allow_null_sentinel, state.device_id));
            }
        }
    };

    append_gathered(lhs_table, node.left_projection_map, d_probe_ids.As<int32_t>(), lhs_nullable);
    if (!probe_only) {
        append_gathered(rhs_table, node.right_projection_map, d_build_ids.As<int32_t>(),
                        rhs_nullable);
    }
    return out;
}

} // namespace tenzza
} // namespace duckdb
