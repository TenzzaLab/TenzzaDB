// SPDX-License-Identifier: Apache-2.0
// Recursive DuckDB bound expression & scalar function GPU evaluator.
// Strict -std=c++11.

#include "executor/dict_propagation.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/temporal_eval_extended.hpp"
#include "executor/ops_m6_longtail.hpp"
#include "executor/expr_eval.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_try_op.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_chunked_filter_proj.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"

#include "planner/fragment_tpch_ops.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_text_format.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/func_alias_canonical.hpp"
#include "executor/expr_eval_r7_math_fmt.hpp"
#include "executor/expr_eval_r8_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>


namespace duckdb {
namespace tenzza {

namespace expr_eval_detail {
bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     DeviceBuffer &owned_ids, const uint32_t *&ids_ptr,
                                     uint64_t &surviving_out);
DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &state,
                                               const DeviceColumn &compacted,
                                               const DeviceBuffer &filter_bitmask,
                                               uint64_t total_rows);
DeviceColumn EvaluateLeafNodeViaDuckDBMasked(ExecRuntimeState &state, const DeviceTable &input,
                                             const Expression &orig_expr,
                                             const std::vector<const DeviceColumn *> &child_cols,
                                             const std::vector<LogicalType> &child_types);
void EnterAllowedMaskedTryHostScope();
void LeaveAllowedMaskedTryHostScope();

struct ScopedAllowMaskedTryHostGuard {
    bool active;
    explicit ScopedAllowMaskedTryHostGuard(bool enable) : active(enable) {
        if (active) {
            EnterAllowedMaskedTryHostScope();
        }
    }
    ~ScopedAllowMaskedTryHostGuard() {
        if (active) {
            LeaveAllowedMaskedTryHostScope();
        }
    }
};
bool IsDynamicIntArgType(const LogicalType &t);
bool TryRunDynamicStringOpOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t mode,
                                const std::vector<const DeviceColumn *> &arg_cols,
                                const LogicalType &out_ltype, TenzzaDType out_dtype,
                                const char *variant_tag, DeviceColumn &out_col,
                                uint32_t sep_len = 0u, bool allow_store_ref_retry = true);
DeviceColumn EvalReverseWithPerRowFallbackOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                const BoundFunctionExpression &fn,
                                                const DeviceColumn &src);
bool TryEvalDynamicLikeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                             const BoundFunctionExpression &fn, const std::string &lname,
                             ExprLoweringSite site, DeviceColumn &out_col);
bool TryEvalDynamicScalarFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, const std::string &lname,
                                   ExprLoweringSite site, DeviceColumn &out_col);
bool TryEvalTsDiffExtractOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, const std::string &lname,
                               ExprLoweringSite site, DeviceColumn &out_col);
bool TryEvalTsDiffIntervalCmpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundComparisonExpression &cmp, ExprLoweringSite site,
                                   DeviceColumn &out_col);
} // namespace expr_eval_detail

namespace {

using namespace expr_eval_detail;

DeviceColumn EvaluateExprRecursiveOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                           const Expression &expr, ExprLoweringSite site);

bool TryEvalSingleLevelLoweredFnOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      size_t const_prefix_args, DeviceColumn &out_col) {
    unique_ptr<Expression> copy_expr = fn.Copy();
    BoundFunctionExpression &synth = copy_expr->Cast<BoundFunctionExpression>();
    DeviceTable tmp;
    tmp.row_count = input.row_count;
    tmp.device_id = state.device_id;
    tmp.has_filter_bitmask = input.has_filter_bitmask;
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
        tmp.filter_bitmask = input.filter_bitmask.Share();
    }
    tmp.columns.reserve(synth.children.size());
    for (size_t i = const_prefix_args; i < synth.children.size(); ++i) {
        if (!synth.children[i]) return false;
        DeviceColumn child_col = EvaluateExprOnGpu(state, input, *synth.children[i], site);
        const idx_t ref_idx = static_cast<idx_t>(tmp.columns.size());
        const LogicalType ct = synth.children[i]->return_type;
        tmp.columns.push_back(std::move(child_col));
        synth.children[i] = make_uniq<BoundReferenceExpression>(ct, ref_idx);
    }
    ExprLoweringOptions opts;
    opts.site = site;
    for (size_t c = 0; c < tmp.columns.size(); ++c) {
        opts.external_input_types.push_back(tmp.columns[c].logical_type);
    }
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(synth, opts);
    if (!lowered.ok) return false;
    if (lowered.inputs.empty() && lowered.program.num_instructions == 1u &&
        lowered.program.instructions[0].opcode == TENZZA_EOP_CONSTANT &&
        (lowered.program.instructions[0].flags & TENZZA_EXPR_INSTR_FLAG_CONST_NULL) != 0u) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        return true;
    }
    return ExecuteLoweredProgramOnGpu(state, tmp, lowered, fn.return_type, out_col);
}

// Collapses a chain of 1..8 pure value string transforms (UPPER, LOWER, TRIM, LTRIM, RTRIM,
// SUBSTRING, LEFT) over a VARCHAR_DICT_REF / VARCHAR_NATIVE_REF (LOCAL_DICT) /
// VARCHAR_DICT_TRANSIENT column into a single dictionary-domain GPU call returning
// TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT (canonicalized only for GROUP_BY_KEY; all downstream
// consumers either inspect dict_is_canonical or operate identically on non-canonical dicts).
bool TryEvalTransientDictStringChainOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    if (state.forced_variant == "str.s2_flat" ||
        (!state.forced_variant.empty() && state.forced_variant != "str.s4_lex_dict_lut")) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) {
        return false;
    }
    if (fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(fn.return_type).empty()) {
        return false;
    }

    std::vector<TenzzaTransientDictOpDesc> rev_ops;
    rev_ops.reserve(8u);
    const Expression *cur = &fn;
    while (cur != nullptr && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
           rev_ops.size() < 8u) {
        const BoundFunctionExpression &cfn = cur->Cast<BoundFunctionExpression>();
        if (cfn.return_type.id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(cfn.return_type).empty() || cfn.children.empty() ||
            !cfn.children[0] || cfn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(cfn.children[0]->return_type).empty()) {
            break;
        }
        const std::string cname = StringUtil::Lower(cfn.function.name);
        TenzzaTransientDictOpDesc desc;
        std::memset(&desc, 0, sizeof(desc));
        if ((cname == "upper" || cname == "ucase") && cfn.children.size() == 1u) {
            desc.op_kind = TENZZA_TDICT_OP_UPPER_ASCII;
        } else if ((cname == "lower" || cname == "lcase") && cfn.children.size() == 1u) {
            desc.op_kind = TENZZA_TDICT_OP_LOWER_ASCII;
        } else if ((cname == "trim" || cname == "btrim") && cfn.children.size() == 1u) {
            desc.op_kind = TENZZA_TDICT_OP_TRIM_WS;
        } else if (cname == "ltrim" && cfn.children.size() == 1u) {
            desc.op_kind = TENZZA_TDICT_OP_LTRIM_WS;
        } else if (cname == "rtrim" && cfn.children.size() == 1u) {
            desc.op_kind = TENZZA_TDICT_OP_RTRIM_WS;
        } else if ((cname == "substring" || cname == "substr") &&
                   (cfn.children.size() == 2u || cfn.children.size() == 3u) && cfn.children[1]) {
            bool s_null = false;
            bool l_null = false;
            int64_t start_pos = 1LL;
            int64_t slice_len = -1LL;
            const bool ok_s = TryExtractConstInt64Value(*cfn.children[1], s_null, start_pos);
            const bool ok_l = (cfn.children.size() == 2u) ||
                              (cfn.children[2] &&
                               TryExtractConstInt64Value(*cfn.children[2], l_null, slice_len));
            if (!ok_s || !ok_l) {
                break;
            }
            if (s_null || l_null) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            if (start_pos < -4294967296LL || start_pos > 4294967295LL ||
                (cfn.children.size() == 3u && (slice_len < 0LL || slice_len > 4294967295LL))) {
                break;
            }
            desc.op_kind = TENZZA_TDICT_OP_SUBSTRING_UTF8;
            desc.param0 = start_pos;
            desc.param1 = (cfn.children.size() == 2u) ? -1LL : slice_len;
        } else if (cname == "left" && cfn.children.size() == 2u && cfn.children[1]) {
            bool l_null = false;
            int64_t k_len = 0LL;
            if (!TryExtractConstInt64Value(*cfn.children[1], l_null, k_len)) {
                break;
            }
            if (l_null) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            if (k_len < 0LL) {
                break;
            }
            desc.op_kind = TENZZA_TDICT_OP_SUBSTRING_UTF8;
            desc.param0 = 1LL;
            desc.param1 = k_len;
        } else {
            break;
        }
        rev_ops.push_back(desc);
        cur = cfn.children[0].get();
    }
    if (rev_ops.empty() || cur == nullptr) {
        return false;
    }

    const DeviceColumn *base_col = nullptr;
    DeviceColumn base_holder;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (!input.FindColumnByBinding(cr.binding, col_idx) || col_idx >= input.columns.size()) {
            return false;
        }
        base_col = &input.columns[col_idx];
    } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
        if (br.index >= input.columns.size()) {
            return false;
        }
        base_col = &input.columns[br.index];
    } else if (rev_ops.size() == 8u && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        base_holder = EvaluateExprOnGpu(state, input, *cur, site);
        base_col = &base_holder;
    } else {
        return false;
    }

    if (base_col == nullptr || base_col->dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    const bool eligible_storage =
        (base_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) ||
        (base_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) ||
        (base_col->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF);
    if (!eligible_storage) {
        return false;
    }
    if (base_col->row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    std::vector<TenzzaTransientDictOpDesc> ops(rev_ops.rbegin(), rev_ops.rend());
    const TenzzaColumnView src_view = base_col->MakeViewAllowIndexed();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    uint8_t owns_codes = 0u;
    const uint8_t canonicalize = (site == ExprLoweringSite::GROUP_BY_KEY) ? 1u : 0u;
    const int32_t rc = sapi.expr_eval_transient_dict_string(
        &src_view, ops.data(), static_cast<uint32_t>(ops.size()), canonicalize, &dst_view,
        &owns_codes, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return false;
    }
    if (rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_transient_dict_string");
    }

    DeviceColumn dst;
    dst.logical_type = fn.return_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = (dst_view.row_count > 0ULL) ? dst_view.row_count : base_col->row_count;
    dst.byte_count = dst_view.byte_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst.device_id = state.device_id;
    dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dst.dict_cardinality = dst_view.dict_cardinality;
    dst.dict_is_canonical = (dst_view.dict_is_canonical != 0u);
    dst.dict_is_sorted_lex = (dst_view.dict_is_sorted_lex != 0u);

    if (dst_view.d_data != nullptr) {
        dst.data = (dst_view.d_data == src_view.d_data && !base_col->data.Empty())
                       ? base_col->data.Share()
                       : DeviceBuffer::Adopt(dst_view.d_data,
                                             std::max<uint64_t>(16ULL, dst_view.byte_count),
                                             state.device_id);
    }
    if (dst_view.d_offs != nullptr) {
        dst.offsets =
            (dst_view.d_offs == src_view.d_offs && !base_col->offsets.Empty())
                ? base_col->offsets.Share()
                : DeviceBuffer::Adopt(
                      dst_view.d_offs,
                      (static_cast<uint64_t>(dst_view.dict_cardinality) + 1ULL) * sizeof(uint32_t),
                      state.device_id);
    }
    if (dst_view.d_lens != nullptr && dst_view.dict_cardinality > 0u) {
        dst.lengths = (dst_view.d_lens == src_view.d_lens && !base_col->lengths.Empty())
                          ? base_col->lengths.Share()
                          : DeviceBuffer::Adopt(
                                dst_view.d_lens,
                                static_cast<uint64_t>(dst_view.dict_cardinality) * sizeof(uint32_t),
                                state.device_id);
    }
    if (dst_view.d_dict_valid_bits != nullptr && dst_view.dict_cardinality > 0u) {
        dst.dict_valid_bits =
            (dst_view.d_dict_valid_bits == src_view.d_dict_valid_bits &&
             !base_col->dict_valid_bits.Empty())
                ? base_col->dict_valid_bits.Share()
                : DeviceBuffer::Adopt(
                      const_cast<uint64_t *>(dst_view.d_dict_valid_bits),
                      BitmaskWordCount(dst_view.dict_cardinality) * sizeof(uint64_t),
                      state.device_id);
    }
    if (dst_view.d_dict_codes != nullptr) {
        if (owns_codes != 0u) {
            if (dst_view.d_dict_codes == src_view.d_dict_codes && !base_col->dict_codes.Empty()) {
                dst.dict_codes = base_col->dict_codes.Share();
            } else {
                dst.dict_codes = DeviceBuffer::Adopt(const_cast<uint32_t *>(dst_view.d_dict_codes),
                                                     dst.row_count * sizeof(uint32_t),
                                                     state.device_id);
            }
        } else {
            if (dst_view.d_dict_codes == src_view.d_dict_codes && !base_col->dict_codes.Empty()) {
                dst.dict_codes = base_col->dict_codes.Share();
            } else {
                dst.borrowed_dict_codes = dst_view.d_dict_codes;
            }
        }
    }
    if (dst_view.d_valid_bits != nullptr) {
        if (dst_view.d_valid_bits == src_view.d_valid_bits) {
            if (!base_col->valid_bits.Empty()) {
                dst.valid_bits = base_col->valid_bits.Share();
            } else {
                dst.borrowed_valid_bits = dst_view.d_valid_bits;
            }
        } else if (owns_codes != 0u) {
            dst.valid_bits = DeviceBuffer::Adopt(
                dst_view.d_valid_bits, BitmaskWordCount(dst.row_count) * sizeof(uint64_t),
                state.device_id);
        } else {
            dst.borrowed_valid_bits = dst_view.d_valid_bits;
        }
    }

    state.RecordVariant("str.s4_lex_dict_lut", "string_transient_dict");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

DeviceColumn EvaluateBoundFunctionLeaf(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn, ExprLoweringSite site) {
    DeviceBuffer owned_ids;
    const uint32_t *ids_ptr = nullptr;
    uint64_t surviving = input.row_count;
    if (!fn.children.empty() &&
        ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surviving) &&
        surviving < input.row_count) {
        if (surviving == 0ULL) {
            return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        }
        std::vector<uint8_t> needed(input.columns.size(), 0u);
        bool resolved = true;
        CollectReferencedInputCols(fn, input, needed, resolved);
        if (resolved) {
            DeviceTable compact;
            compact.row_count = surviving;
            compact.device_id = state.device_id;
            compact.bindings = input.bindings;
            compact.columns.resize(input.columns.size());
            const int32_t *gather_ids = reinterpret_cast<const int32_t *>(ids_ptr);
            for (size_t c = 0; c < input.columns.size(); ++c) {
                if (needed[c]) {
                    compact.columns[c] = GatherColumn(input.columns[c], gather_ids, surviving,
                                                      false, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                } else {
                    compact.columns[c].logical_type = input.columns[c].logical_type;
                    compact.columns[c].dtype = input.columns[c].dtype;
                    compact.columns[c].row_count = surviving;
                    compact.columns[c].device_id = state.device_id;
                }
            }
            owned_ids.Reset();
            std::vector<DeviceColumn> children;
            std::vector<const DeviceColumn *> columns;
            std::vector<LogicalType> types;
            children.reserve(fn.children.size());
            columns.reserve(fn.children.size());
            types.reserve(fn.children.size());
            for (const auto &child : fn.children) {
                children.push_back(EvaluateExprOnGpu(state, compact, *child, site));
                columns.push_back(&children.back());
                types.push_back(child->return_type);
            }
            DeviceColumn compact_res = EvaluateLeafNodeViaDuckDB(state, fn, columns, types);
            return ScatterCompactedColumnToMaskOnGpu(state, compact_res, input.filter_bitmask,
                                                     input.row_count);
        }
    }
    owned_ids.Reset();
    std::vector<DeviceColumn> children;
    std::vector<const DeviceColumn *> columns;
    std::vector<LogicalType> types;
    children.reserve(fn.children.size());
    columns.reserve(fn.children.size());
    types.reserve(fn.children.size());
    for (const auto &child : fn.children) {
        children.push_back(EvaluateExprOnGpu(state, input, *child, site));
        columns.push_back(&children.back());
        types.push_back(child->return_type);
    }
    return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, columns, types);
}

DeviceColumn EvaluateFunctionRecursiveOnGpu(ExecRuntimeState &state,
                                               const DeviceTable &input,
                                               const BoundFunctionExpression &fn,
                                               ExprLoweringSite site) {
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);

    uint64_t key = 0u;
    if (fn.children.size() == 1u && fn.children[0] &&
        PlanTemporalKey(lname, fn.children[0]->return_type.id(), fn.return_type.id(), key)) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        const TenzzaDType dt = fn.return_type.id() == LogicalTypeId::INTERVAL
                                    ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_U64;
        return EvalUnaryVmOp(state, TENZZA_EOP_CAST, src, fn.return_type, dt,
                             expr_cast::kLogicalCast, 0u, key);
    }
    if (lname == "octet_length" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::BLOB &&
        fn.return_type.id() == LogicalTypeId::BIGINT) {
        DeviceColumn bytes = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        LoweredStringOp op;
        op.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
        return EvaluateStringOpOnGpu(state, op, bytes);
    }
    {
        DeviceColumn vec_res;
        if (TryEvalM6VectorOnGpu(state, input, fn, site, vec_res)) {
            return vec_res;
        }
    }
    {
        DeviceColumn ts_diff_res;
        if (TryEvalTsDiffExtractOnGpu(state, input, fn, lname, site, ts_diff_res)) {
            return ts_diff_res;
        }
    }
    // R7 native GPU handlers & expression fusions BEFORE UsesKeyEncoding() bailout:
    //   - Bare string_split fusions (extract / length / contains, zero LIST materialization)
    //   - All-unit EXTRACT / DATE_PART on INTERVAL & (ts1 - ts2)
    //   - Dynamic (ts|date) +/- to_*(dyn_col) fusion (zero INTERVAL materialization)
    //   - BLOB / MD5 / MD5_NUMBER / SHA256 / HEX / UNHEX / BASE64 / BIN / URL / ENCODE / DECODE
    //   - General 1..32-arg multi-type HASH(...) & __internal_decompress_string
    {
        DeviceColumn r7_res;
        if (r7_ops::TryEvalBareStringSplitFusionOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalIntervalExtractAllUnitsOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalTsAddDynIntervalOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalBlobHashEncodeOpOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalGeneralHashOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalDecompressStringOnGpu(state, input, fn, lname, site, r7_res) ||
            r8_ops::TryEvalR8OpsOnGpu(state, input, fn, lname, site, r7_res)) {
            return r7_res;
        }
    }
    // The reversible key is for equality and order. Preserve the original SQL
    // value for functions that require its logical payload or session binding.
    for (const auto &arg : fn.children) {
        if (!arg || !ResolveColumnType(arg->return_type).UsesKeyEncoding()) continue;
        if (arg->return_type.id() == LogicalTypeId::INTERVAL && arg->IsFoldable() &&
            (fn.return_type.id() == LogicalTypeId::DATE ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP)) continue;
        return EvaluateBoundFunctionLeaf(state, input, fn, site);
    }
    if (ResolveColumnType(fn.return_type).UsesKeyEncoding()) {
        return EvaluateBoundFunctionLeaf(state, input, fn, site);
    }

    // 0a. TransientDict (VARCHAR_DICT_TRANSIENT) dictionary-domain string transform chains.
    if (!state.disable_specializations) {
        DeviceColumn tdict_res;
        if (TryEvalTransientDictStringChainOnGpu(state, input, fn, site, tdict_res)) {
            return tdict_res;
        }
    }

    // 0b. Fused zero-intermediate GPU string chains (O(|dict|) + 1 streaming pass).
    if (!state.disable_specializations) {
        DeviceColumn fused_res;
        if (TryEvalFusedStringChainOnGpu(state, input, fn, site, fused_res)) {
            return fused_res;
        }
    }

    // 1. GPU S1/S2 String operations on arbitrary computed child expressions.
    if ((lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*" ||
         lname == "prefix" || lname == "starts_with" || lname == "^@" ||
         lname == "suffix" || lname == "ends_with" || lname == "contains") &&
        fn.children.size() == 2 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool rhs_null = false;
        std::string pat;
        if (TryExtractConstString(*fn.children[1], rhs_null, pat)) {
            if (rhs_null) {
                return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                              state.device_id);
            }
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            LoweredStringOp sop;
            if (lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*") {
                const bool is_neg = (lname == "!~~" || lname == "!~~*");
                const bool is_ci = (lname == "~~*" || lname == "!~~*");
                if (is_ci && PatternHasNonAsciiBytes(pat)) {
                    DeviceColumn unicode_res;
                    if (TryEvalNonAsciiIlikeOnGpu(state, hay, pat, is_neg, unicode_res)) {
                        return unicode_res;
                    }
                }
                int32_t pfail = 0;
                std::string perr;
                if (ExprProgramLowerer::ParseLikePattern(pat, is_neg, false, sop, pfail, perr,
                                                         is_ci)) {
                    return EvaluateStringOpOnGpu(state, sop, hay);
                }
            } else {
                const bool is_pfx = (lname == "prefix" || lname == "starts_with" || lname == "^@");
                const bool is_sfx = (lname == "suffix" || lname == "ends_with");
                sop.op_kind = is_pfx ? TENZZA_STR_OP_PREFIX
                                     : (is_sfx ? TENZZA_STR_OP_SUFFIX : TENZZA_STR_OP_CONTAINS);
                sop.has_like_desc = true;
                sop.pattern_storage.assign(pat.begin(), pat.end());
                sop.like_desc.num_segments = pat.empty() ? 0u : 1u;
                sop.like_desc.seg_offsets[0] = 0u;
                sop.like_desc.seg_lengths[0] = static_cast<uint32_t>(pat.size());
                sop.like_desc.anchored_start = is_pfx ? 1u : 0u;
                sop.like_desc.anchored_end = is_sfx ? 1u : 0u;
                sop.SyncPointers();
                return EvaluateStringOpOnGpu(state, sop, hay);
            }
        } else if ((lname == "prefix" || lname == "starts_with" || lname == "^@" ||
                    lname == "suffix" || lname == "ends_with" || lname == "contains") &&
                   fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                   fn.return_type.id() == LogicalTypeId::BOOLEAN) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
            CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn ndl = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            const uint8_t dmode =
                (lname == "prefix" || lname == "starts_with" || lname == "^@")
                    ? static_cast<uint8_t>(TENZZA_STR_DYN_PREFIX_2COL)
                    : ((lname == "suffix" || lname == "ends_with")
                           ? static_cast<uint8_t>(TENZZA_STR_DYN_SUFFIX_2COL)
                           : static_cast<uint8_t>(TENZZA_STR_DYN_CONTAINS_2COL));
            std::vector<const DeviceColumn *> args;
            args.push_back(&hay);
            args.push_back(&ndl);
            DeviceColumn res;
            if (TryRunDynamicStringOpOnGpu(state, input, dmode, args, LogicalType::BOOLEAN,
                                           TENZZA_DTYPE_BOOL, "str.dynamic_2col_pred", res)) {
                return res;
            }
        }
        DeviceColumn dyn_like_res;
        if (TryEvalDynamicLikeOnGpu(state, input, fn, lname, site, dyn_like_res)) {
            return dyn_like_res;
        }
    }

    if ((lname == "like_escape" || lname == "not_like_escape" ||
         lname == "ilike_escape" || lname == "not_ilike_escape") &&
        fn.children.size() == 3u) {
        DeviceColumn esc_like_res;
        if (TryEvalDynamicLikeOnGpu(state, input, fn, lname, site, esc_like_res)) {
            return esc_like_res;
        }
    }

    if ((lname == "strlen" || lname == "octet_length" || lname == "length" ||
         lname == "char_length" || lname == "character_length") &&
        fn.children.size() == 1 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        LoweredStringOp sop;
        sop.op_kind = (lname == "strlen" || lname == "octet_length") ? TENZZA_STR_OP_STRLEN_BYTES
                                                                     : TENZZA_STR_OP_LENGTH_UTF8;
        DeviceColumn res = EvaluateStringOpOnGpu(state, sop, hay);
        res.logical_type = fn.return_type;
        return res;
    }

    if ((lname == "substring" || lname == "substr") &&
        (fn.children.size() == 2 || fn.children.size() == 3) &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool s_null = false;
        bool l_null = false;
        int64_t start_pos = 1LL;
        int64_t slice_len = -1LL;
        const bool ok_s = TryExtractConstInt64Value(*fn.children[1], s_null, start_pos);
        const bool ok_l = (fn.children.size() == 2) ||
                          TryExtractConstInt64Value(*fn.children[2], l_null, slice_len);
        if ((ok_s && s_null) || (fn.children.size() == 3 && ok_l && l_null)) {
            return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        }
        if (ok_s && ok_l && start_pos >= -4294967296LL && start_pos <= 4294967295LL &&
            (fn.children.size() == 2 || (slice_len >= 0LL && slice_len <= 4294967295LL))) {
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            LoweredStringOp sop;
            sop.op_kind = TENZZA_STR_OP_SUBSTRING_UTF8;
            sop.has_slice_desc = true;
            sop.slice_desc.start_pos = start_pos;
            sop.slice_desc.slice_len = (fn.children.size() == 2) ? -1LL : slice_len;
            sop.slice_desc.is_utf8 = 1u;
            sop.slice_desc.collation_is_non_binary = 0u;
            DeviceColumn res = EvaluateStringOpOnGpu(state, sop, hay);
            res.logical_type = fn.return_type;
            return res;
        }
        if (IsDynamicIntArgType(fn.children[1]->return_type) &&
            (fn.children.size() == 2 || IsDynamicIntArgType(fn.children[2]->return_type))) {
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn start_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            DeviceColumn len_col;
            std::vector<const DeviceColumn *> args;
            args.push_back(&hay);
            args.push_back(&start_col);
            if (fn.children.size() == 3) {
                len_col = EvaluateExprOnGpu(state, input, *fn.children[2], site);
                args.push_back(&len_col);
            }
            DeviceColumn res;
            if (TryRunDynamicStringOpOnGpu(state, input,
                                           static_cast<uint8_t>(TENZZA_STR_DYN_SUBSTRING_UTF8),
                                           args, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                           "str.dynamic_substring", res)) {
                res.logical_type = fn.return_type;
                return res;
            }
        }
    }

    if ((lname == "left" || lname == "right") && fn.children.size() == 2 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool n_null = false;
        int64_t n_val = 0LL;
        if (TryExtractConstInt64Value(*fn.children[1], n_null, n_val)) {
            if (n_null) {
                return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            }
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TenzzaStringSliceDesc slice_desc;
            std::memset(&slice_desc, 0, sizeof(slice_desc));
            slice_desc.start_pos = 0LL;
            slice_desc.slice_len = n_val;
            slice_desc.is_utf8 = 1u;
            slice_desc.collation_is_non_binary = 0u;
            const int32_t op_code =
                (lname == "left") ? TENZZA_STR_OP_LEFT_UTF8 : TENZZA_STR_OP_RIGHT_UTF8;
            DeviceColumn res;
            if (TryEvalExtendedStringTransformOnGpu(state, op_code, lname.c_str(), hay, nullptr,
                                                 &slice_desc, fn.return_type, res)) {
                res.logical_type = fn.return_type;
                return res;
            }
            DeviceColumn n_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> dargs;
            dargs.push_back(&hay);
            dargs.push_back(&n_col);
            const uint8_t dmode = (lname == "left")
                                      ? static_cast<uint8_t>(TENZZA_STR_DYN_LEFT_UTF8)
                                      : static_cast<uint8_t>(TENZZA_STR_DYN_RIGHT_UTF8);
            if (TryRunDynamicStringOpOnGpu(state, input, dmode, dargs, fn.return_type,
                                           TENZZA_DTYPE_VARCHAR, "str.dynamic_left_right", res)) {
                res.logical_type = fn.return_type;
                return res;
            }
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            types.push_back(fn.children[1]->return_type);
            return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, dargs, types);
        }
        if (IsDynamicIntArgType(fn.children[1]->return_type)) {
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn n_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> dargs;
            dargs.push_back(&hay);
            dargs.push_back(&n_col);
            const uint8_t dmode = (lname == "left")
                                      ? static_cast<uint8_t>(TENZZA_STR_DYN_LEFT_UTF8)
                                      : static_cast<uint8_t>(TENZZA_STR_DYN_RIGHT_UTF8);
            DeviceColumn res;
            if (TryRunDynamicStringOpOnGpu(state, input, dmode, dargs, fn.return_type,
                                           TENZZA_DTYPE_VARCHAR, "str.dynamic_left_right", res)) {
                res.logical_type = fn.return_type;
                return res;
            }
        }
    }

    if (lname == "reverse" && fn.children.size() == 1 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        return EvalReverseWithPerRowFallbackOnGpu(state, input, fn, src);
    }

    if (lname == "repeat" && fn.children.size() == 2 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        IsDynamicIntArgType(fn.children[1]->return_type) &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn cnt = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&cnt);
        DeviceColumn res;
        if (TryRunDynamicStringOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REPEAT),
                                       args, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.repeat",
                                       res)) {
            res.logical_type = fn.return_type;
            return res;
        }
    }

    if ((lname == "lower" || lname == "lcase" || lname == "upper" || lname == "ucase") &&
        fn.children.size() == 1 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        const bool to_upper = (lname == "upper" || lname == "ucase");
        const int32_t op_code = to_upper ? TENZZA_STR_OP_UPPER_UTF8_BMP
                                         : TENZZA_STR_OP_LOWER_UTF8_BMP;
        DeviceColumn res;
        if ((state.disable_specializations || state.forced_variant == "str.unicode_case_2pass") &&
            r7_ops::TryEvalUnicodeCase2PassMaskedOnGpu(state, input, hay, to_upper, fn.return_type,
                                                       res)) {
            res.logical_type = fn.return_type;
            return res;
        }
        if (TryEvalExtendedStringTransformOnGpu(state, op_code, lname.c_str(), hay, nullptr, nullptr,
                                             fn.return_type, res)) {
            res.logical_type = fn.return_type;
            return res;
        }
        if (r7_ops::TryEvalUnicodeCase2PassMaskedOnGpu(state, input, hay, to_upper, fn.return_type,
                                                       res)) {
            res.logical_type = fn.return_type;
            return res;
        }
        std::vector<const DeviceColumn *> ptrs(1u, &hay);
        std::vector<LogicalType> types(1u, fn.children[0]->return_type);
        return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, ptrs, types);
    }

    if ((lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim") &&
        fn.children.size() == 1 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        const int32_t op_code = (lname == "trim" || lname == "btrim")
                                    ? kStrOpTrimWs
                                    : ((lname == "ltrim") ? kStrOpLtrimWs : kStrOpRtrimWs);
        DeviceColumn res;
        if (TryEvaluateExtendedStringOpOnGpu(state, op_code, hay, nullptr, fn.return_type,
                                             TENZZA_DTYPE_VARCHAR, res)) {
            res.logical_type = fn.return_type;
            return res;
        }
        const uint8_t dmode =
            (lname == "ltrim")
                ? static_cast<uint8_t>(TENZZA_STR_DYN_LTRIM)
                : ((lname == "rtrim") ? static_cast<uint8_t>(TENZZA_STR_DYN_RTRIM)
                                      : static_cast<uint8_t>(TENZZA_STR_DYN_TRIM));
        std::vector<const DeviceColumn *> ptrs(1u, &hay);
        if (TryRunDynamicStringOpOnGpu(state, input, dmode, ptrs, fn.return_type,
                                       TENZZA_DTYPE_VARCHAR, "str.dynamic_trim_ws", res)) {
            res.logical_type = fn.return_type;
            return res;
        }
        std::vector<LogicalType> types(1u, fn.children[0]->return_type);
        return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, ptrs, types);
    }

    if ((lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim") &&
        fn.children.size() == 2 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool c_null = false;
        std::string chars;
        if (TryExtractConstString(*fn.children[1], c_null, chars)) {
            if (c_null) {
                return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            }
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TenzzaLikePatternDesc pat_desc;
            std::memset(&pat_desc, 0, sizeof(pat_desc));
            pat_desc.pattern_bytes =
                chars.empty() ? nullptr : reinterpret_cast<const uint8_t *>(chars.data());
            pat_desc.total_pattern_bytes = static_cast<uint32_t>(chars.size());
            pat_desc.num_segments = chars.empty() ? 0u : 1u;
            pat_desc.seg_offsets[0] = 0u;
            pat_desc.seg_lengths[0] = static_cast<uint32_t>(chars.size());
            pat_desc.collation_is_non_binary = 0u;
            const int32_t op_code = (lname == "trim" || lname == "btrim")
                                        ? TENZZA_STR_OP_TRIM_CHARS
                                        : ((lname == "ltrim") ? TENZZA_STR_OP_LTRIM_CHARS
                                                              : TENZZA_STR_OP_RTRIM_CHARS);
            DeviceColumn res;
            if (TryEvalExtendedStringTransformOnGpu(state, op_code, lname.c_str(), hay, &pat_desc,
                                                 nullptr, fn.return_type, res)) {
                res.logical_type = fn.return_type;
                return res;
            }
            DeviceColumn chars_lit = MakeConstantColumnOnGpu(
                Value(chars), fn.children[1]->return_type, 1ULL, state.device_id);
            std::vector<const DeviceColumn *> dptrs;
            dptrs.push_back(&hay);
            dptrs.push_back(&chars_lit);
            const uint8_t dmode =
                (lname == "ltrim")
                    ? static_cast<uint8_t>(TENZZA_STR_DYN_LTRIM)
                    : ((lname == "rtrim") ? static_cast<uint8_t>(TENZZA_STR_DYN_RTRIM)
                                          : static_cast<uint8_t>(TENZZA_STR_DYN_TRIM));
            if (TryRunDynamicStringOpOnGpu(state, input, dmode, dptrs, fn.return_type,
                                           TENZZA_DTYPE_VARCHAR, "str.dynamic_trim_chars", res)) {
                res.logical_type = fn.return_type;
                return res;
            }
            DeviceColumn chars_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> ptrs;
            ptrs.push_back(&hay);
            ptrs.push_back(&chars_col);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            types.push_back(fn.children[1]->return_type);
            return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, ptrs, types);
        }
        DeviceColumn dyn_trim_res;
        if (TryEvalDynamicScalarFuncOnGpu(state, input, fn, lname, site, dyn_trim_res)) {
            return dyn_trim_res;
        }
    }

    {
        DeviceColumn res;
        if (TryEvalM6JsonOnGpu(state, input, fn, site, res)) {
            return res;
        }
        if (TryEvalM6TzdbOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "strftime" && fn.children.size() == 2) {
        DeviceColumn res;
        if (TryEvalStrftimeOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "concat" || lname == "||" || lname == "concat_ws") {
        DeviceColumn res;
        if (TryEvalStringConcatOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "replace" && fn.children.size() == 3) {
        DeviceColumn res;
        if (TryEvalStringReplaceOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "split_part" && fn.children.size() == 3) {
        DeviceColumn res;
        if (TryEvalSplitPartFuncOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "regexp_matches" || lname == "regexp_full_match" || lname == "regexp_extract") {
        DeviceColumn res;
        if (TryEvalStringRegexpOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if ((lname == "strpos" || lname == "instr" || lname == "position") &&
        fn.children.size() == 2 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        bool rhs_null = false;
        std::string needle;
        if (TryExtractConstString(*fn.children[1], rhs_null, needle)) {
            if (rhs_null) {
                return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            }
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TenzzaLikePatternDesc pat_desc;
            std::memset(&pat_desc, 0, sizeof(pat_desc));
            pat_desc.pattern_bytes =
                needle.empty() ? nullptr : reinterpret_cast<const uint8_t *>(needle.data());
            pat_desc.total_pattern_bytes = static_cast<uint32_t>(needle.size());
            pat_desc.num_segments = needle.empty() ? 0u : 1u;
            pat_desc.seg_offsets[0] = 0u;
            pat_desc.seg_lengths[0] = static_cast<uint32_t>(needle.size());
            pat_desc.collation_is_non_binary = 0u;
            DeviceColumn res;
            if (TryEvaluateExtendedStringOpOnGpu(state, kStrOpStrpos, hay, &pat_desc,
                                                 LogicalType::BIGINT, TENZZA_DTYPE_I64, res)) {
                if (fn.return_type != LogicalType::BIGINT) {
                    res = CastColumnOnGpu(state, res, fn.return_type);
                } else {
                    res.logical_type = fn.return_type;
                }
                return res;
            }
            // Flat / fallback const-needle STRPOS: broadcast 1-row constant needle through GPU
            // TENZZA_STR_DYN_STRPOS_2COL rather than spilling the entire morsel to DuckDB CPU.
            DeviceColumn ndl_lit = MakeConstantColumnOnGpu(
                Value(needle), fn.children[1]->return_type, 1ULL, state.device_id);
            std::vector<const DeviceColumn *> dargs;
            dargs.push_back(&hay);
            dargs.push_back(&ndl_lit);
            if (TryRunDynamicStringOpOnGpu(state, input,
                                           static_cast<uint8_t>(TENZZA_STR_DYN_STRPOS_2COL), dargs,
                                           LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                           "str.dynamic_const_strpos", res)) {
                if (fn.return_type != LogicalType::BIGINT) {
                    res = CastColumnOnGpu(state, res, fn.return_type);
                } else {
                    res.logical_type = fn.return_type;
                }
                return res;
            }
            DeviceColumn ndl_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> ptrs;
            ptrs.push_back(&hay);
            ptrs.push_back(&ndl_col);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            types.push_back(fn.children[1]->return_type);
            return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, ptrs, types);
        }
        DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn ndl = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&hay);
        args.push_back(&ndl);
        DeviceColumn res;
        if (TryRunDynamicStringOpOnGpu(state, input,
                                       static_cast<uint8_t>(TENZZA_STR_DYN_STRPOS_2COL), args,
                                       LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                       "str.dynamic_2col_strpos", res)) {
            if (fn.return_type != LogicalType::BIGINT) {
                res = CastColumnOnGpu(state, res, fn.return_type);
            } else {
                res.logical_type = fn.return_type;
            }
            return res;
        }
    }

    if (lname == "regexp_replace") {
        if ((state.disable_specializations || state.forced_variant == "str.regex_nfa") &&
            GetStringRegexNfaEvalFn() != nullptr) {
            DeviceColumn nfa_res;
            if (TryEvalRegexNfaOnGpu(state, input, fn, site, nfa_res)) {
                return nfa_res;
            }
        }
    }

    if (lname == "regexp_replace" && fn.children.size() == 3 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        const std::string in_coll = StringType::GetCollation(fn.children[0]->return_type);
        if (!in_coll.empty()) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + in_coll);
        }
        const std::string out_coll = StringType::GetCollation(fn.return_type);
        if (!out_coll.empty()) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + out_coll);
        }
        bool p_null = false;
        bool r_null = false;
        std::string pat;
        std::string rep;
        TenzzaDelimitedCaptureSpec cap_spec;
        if (!state.disable_specializations &&
            TryExtractConstString(*fn.children[1], p_null, pat) &&
            TryExtractConstString(*fn.children[2], r_null, rep) && !p_null && !r_null &&
            ParseAnchoredDelimitedCapture(pat, rep, cap_spec)) {
            DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            LoweredStringOp sop;
            sop.op_kind = TENZZA_STR_OP_HOST_EXTRACT;
            sop.has_capture_spec = true;
            sop.capture_spec = cap_spec;
            DeviceColumn res = EvaluateStringOpOnGpu(state, sop, hay);
            res.logical_type = fn.return_type;
            return res;
        }
    }

    if (lname == "regexp_replace") {
        DeviceColumn result;
        if (!state.disable_specializations && TryEvalStringReplaceOnGpu(state, input, fn, site, result)) {
            return result;
        }
        if (TryEvalGeneralRegexpReplaceOnGpu(state, input, fn, site, result)) return result;
        if (TryEvalRegexNfaOnGpu(state, input, fn, site, result)) return result;
        if (r8_ops::TryEvalUniRegexFallbackOnGpu(state, input, fn, site, result)) return result;
        throw NotImplementedException("UNSUPPORTED_REGEXP_REPLACE: unsupported pattern or rewrite");
    }

    // 1b. Native GPU __internal_compress_string_{utinyint,usmallint,uinteger,ubigint} directly
    // over FLAT, VARCHAR_NATIVE_REF, or VARCHAR_DICT_REF inputs (zero unpack, zero D2H).
    if (fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        TenzzaDType comp_dst_dt = TENZZA_DTYPE_U8;
        bool is_compress_str = false;
        if (lname == "__internal_compress_string_utinyint" &&
            fn.return_type.id() == LogicalTypeId::UTINYINT) {
            comp_dst_dt = TENZZA_DTYPE_U8;
            is_compress_str = true;
        } else if (lname == "__internal_compress_string_usmallint" &&
                   fn.return_type.id() == LogicalTypeId::USMALLINT) {
            comp_dst_dt = TENZZA_DTYPE_U16;
            is_compress_str = true;
        } else if (lname == "__internal_compress_string_uinteger" &&
                   fn.return_type.id() == LogicalTypeId::UINTEGER) {
            comp_dst_dt = TENZZA_DTYPE_U32;
            is_compress_str = true;
        } else if (lname == "__internal_compress_string_ubigint" &&
                   fn.return_type.id() == LogicalTypeId::UBIGINT) {
            comp_dst_dt = TENZZA_DTYPE_U64;
            is_compress_str = true;
        }
        if (is_compress_str) {
            const std::string in_coll = StringType::GetCollation(fn.children[0]->return_type);
            if (!in_coll.empty()) {
                throw NotImplementedException("NON_BINARY_COLLATION: " + in_coll);
            }
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            if (src.IsIndexedStoreRef()) {
                src = MaterializeStoreRefToFlatOnGpu(src, state.device_id);
            }
            DeviceColumn compressed;
            if (TryCompressStringColumnOnGpu(src, fn.return_type, comp_dst_dt, state.device_id,
                                             compressed)) {
                state.RecordVariant("str.compress_string", "compress_string");
                state.RecordKernelLaunch(1ULL);
                return compressed;
            }
            std::vector<const DeviceColumn *> ptrs;
            ptrs.push_back(&src);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, ptrs, types);
        }
    }

    // 2. Generalized Temporal, Dynamic Scalar String, Grapheme, GLOB/SIMILAR TO,
    // GREATEST/LEAST VARCHAR/I128, PRINTF/FORMAT, PATH/ACCENTS/STRPTIME/CONCAT_WS, & Extended Math.
    {
        DeviceColumn r7_res;
        if (r7_ops::TryEvalGraphemeOpOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalGlobAndSimilarToOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalGreatestLeastExtendedOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalPathAccentsStrptimeConcatWsOnGpu(state, input, fn, lname, site,
                                                            r7_res) ||
            r7_ops::TryEvalPrintfOrFormatOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalDayMonthNameOnGpu(state, input, fn, lname, site, r7_res) ||
            r7_ops::TryEvalMathExtAndDecimalOnGpu(state, input, fn, lname, site, r7_res)) {
            return r7_res;
        }
        DeviceColumn dyn_scalar_res;
        if (TryEvalDynamicScalarFuncOnGpu(state, input, fn, lname, site, dyn_scalar_res)) {
            return dyn_scalar_res;
        }
        DeviceColumn temporal_res;
        if (TryEvalExtendedTemporalFunctionOnGpu(state, input, fn, lname, site, temporal_res)) {
            return temporal_res;
        }
        if ((lname == "date_sub" || lname == "datesub") && fn.children.size() == 3u) {
            if (TryEvalSingleLevelLoweredFnOnGpu(state, input, fn, site, 1u, temporal_res)) {
                return temporal_res;
            }
        } else if (lname == "to_timestamp" || lname == "epoch_us" || lname == "epoch_ns" ||
                   lname == "make_timestamp" || lname == "bit_count" || lname == "sqrt" ||
                   lname == "ln" || lname == "log" || lname == "log10" || lname == "exp" ||
                   lname == "pow" || lname == "power" || lname == "**" || lname == "^" ||
                   lname == "floor" || lname == "ceil" || lname == "ceiling" || lname == "trunc" ||
                   lname == "round" || lname == "sign" || lname == "greatest" || lname == "least" ||
                   lname == "&" || lname == "|" || lname == "xor" || lname == "#" ||
                   lname == "<<" || lname == ">>" || lname == "~") {
            if (TryEvalSingleLevelLoweredFnOnGpu(state, input, fn, site, 0u, temporal_res)) {
                return temporal_res;
            }
        }
    }
    // 2a. Fallback direct single-opcode EXTRACT / DATE_PART / DATE_TRUNC (opcodes 18..20, 39..54).
    {
        bool matched_extract = false;
        TenzzaExprOp extract_op = TENZZA_EOP_EXTRACT_YEAR;
        const Expression *extract_arg = nullptr;
        if (fn.children.size() == 1) {
            if (lname == "year") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_YEAR; }
            else if (lname == "quarter") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_QUARTER; }
            else if (lname == "month") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_MONTH; }
            else if (lname == "day" || lname == "dayofmonth") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_DAY; }
            else if (lname == "hour") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_HOUR; }
            else if (lname == "minute") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_MINUTE; }
            else if (lname == "second") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_SECOND; }
            else if (lname == "dow" || lname == "dayofweek") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_DOW; }
            else if (lname == "doy" || lname == "dayofyear") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_DOY; }
            else if (lname == "week") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_WEEK; }
            else if (lname == "epoch") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_EPOCH; }
            if (matched_extract) {
                extract_arg = fn.children[0].get();
            }
        } else if ((lname == "date_part" || lname == "extract") && fn.children.size() == 2) {
            bool u_null = false;
            std::string unit;
            if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null) {
                const std::string lu = StringUtil::Lower(unit);
                if (lu == "year" || lu == "years") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_YEAR; }
                else if (lu == "quarter" || lu == "quarters") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_QUARTER; }
                else if (lu == "month" || lu == "months") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_MONTH; }
                else if (lu == "day" || lu == "days" || lu == "dayofmonth") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_DAY; }
                else if (lu == "hour" || lu == "hours") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_HOUR; }
                else if (lu == "minute" || lu == "minutes") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_MINUTE; }
                else if (lu == "second" || lu == "seconds") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_SECOND; }
                else if (lu == "dow" || lu == "dayofweek") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_DOW; }
                else if (lu == "doy" || lu == "dayofyear") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_DOY; }
                else if (lu == "week" || lu == "weeks") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_WEEK; }
                else if (lu == "epoch") { matched_extract = true; extract_op = TENZZA_EOP_EXTRACT_EPOCH; }
                if (matched_extract) {
                    extract_arg = fn.children[1].get();
                }
            }
        }
        if (matched_extract && extract_arg != nullptr) {
            const LogicalTypeId cid = extract_arg->return_type.id();
            const LogicalTypeId rid = fn.return_type.id();
            const bool src_ok = (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
                                 (cid == LogicalTypeId::TIMESTAMP_TZ && extract_op == TENZZA_EOP_EXTRACT_EPOCH));
            const bool dst_ok = (extract_op == TENZZA_EOP_EXTRACT_EPOCH)
                                    ? (rid == LogicalTypeId::DOUBLE || rid == LogicalTypeId::FLOAT)
                                    : (rid == LogicalTypeId::BIGINT || rid == LogicalTypeId::INTEGER);
            if (src_ok && dst_ok) {
                DeviceColumn child = EvaluateExprOnGpu(state, input, *extract_arg, site);
                TenzzaDType out_dt = TENZZA_DTYPE_I64;
                TryMapLogicalTypeToBridgeDType(fn.return_type, out_dt);
                return EvalUnaryVmOp(state, extract_op, child, fn.return_type, out_dt, 0u,
                                     static_cast<uint8_t>(child.dtype));
            }
        }
    }
    if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2) {
        bool u_null = false;
        std::string unit;
        if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null) {
            const std::string lu = StringUtil::Lower(unit);
            const LogicalTypeId cid = fn.children[1]->return_type.id();
            const LogicalTypeId rid = fn.return_type.id();
            if (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::DATE) {
                TenzzaExprOp trunc_op = TENZZA_EOP_DATE_TRUNC_MINUTE;
                TenzzaDType expected_dt = (rid == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
                bool matched_trunc = false;
                if ((lu == "second" || lu == "seconds") && rid == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_SECOND;
                    matched_trunc = true;
                } else if ((lu == "minute" || lu == "minutes") && rid == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_MINUTE;
                    matched_trunc = true;
                } else if ((lu == "hour" || lu == "hours") && rid == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_HOUR;
                    matched_trunc = true;
                } else if ((lu == "day" || lu == "days") && rid == LogicalTypeId::DATE) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_DAY;
                    matched_trunc = true;
                } else if ((lu == "day" || lu == "days") && cid == LogicalTypeId::TIMESTAMP &&
                           rid == LogicalTypeId::TIMESTAMP) {
                    DeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                    return EvalFusedDateTruncDayToTsOnGpu(state, child, fn.return_type);
                } else if ((lu == "week" || lu == "weeks") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_WEEK;
                    matched_trunc = true;
                } else if ((lu == "month" || lu == "months") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_MONTH;
                    matched_trunc = true;
                } else if ((lu == "quarter" || lu == "quarters") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_QUARTER;
                    matched_trunc = true;
                } else if ((lu == "year" || lu == "years") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TENZZA_EOP_DATE_TRUNC_YEAR;
                    matched_trunc = true;
                }
                if (matched_trunc) {
                    DeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                    return EvalUnaryVmOp(state, trunc_op, child, fn.return_type, expected_dt, 0u,
                                         static_cast<uint8_t>(child.dtype));
                }
            }
        }
    }

    // 2b. Extended temporal (epoch_ms, make_date, DATE/TIMESTAMP +/- const INTERVAL) and
    // DECIMAL round/trunc when a child expression forced recursive GPU evaluation.
    if (lname == "epoch_ms" && fn.children.size() == 1 && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::TIMESTAMP) {
        DeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        if (child.dtype >= TENZZA_DTYPE_I8 && child.dtype <= TENZZA_DTYPE_U64) {
            return EvalUnaryVmOp(state, TENZZA_EOP_EPOCH_MS, child, fn.return_type, TENZZA_DTYPE_I64,
                                 TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        }
    }
    if (lname == "make_date" && fn.children.size() == 3 && fn.children[0] && fn.children[1] &&
        fn.children[2] && fn.return_type.id() == LogicalTypeId::DATE) {
        DeviceColumn y = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn m = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn d = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        if (y.dtype >= TENZZA_DTYPE_I8 && y.dtype <= TENZZA_DTYPE_U64 &&
            m.dtype >= TENZZA_DTYPE_I8 && m.dtype <= TENZZA_DTYPE_U64 &&
            d.dtype >= TENZZA_DTYPE_I8 && d.dtype <= TENZZA_DTYPE_U64) {
            TenzzaExprProgramDesc md_prog;
            std::memset(&md_prog, 0, sizeof(md_prog));
            md_prog.num_instructions = 4u;
            md_prog.output_reg = 3u;
            md_prog.output_dtype = TENZZA_DTYPE_I32;
            md_prog.num_inputs = 3u;
            md_prog.max_live_regs = 4u;
            SetInstr(md_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0,
                     static_cast<uint8_t>(y.dtype));
            SetInstr(md_prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0,
                     static_cast<uint8_t>(m.dtype));
            SetInstr(md_prog.instructions[2], TENZZA_EOP_COLUMN, 2, 2, 0, 0,
                     static_cast<uint8_t>(d.dtype));
            SetInstr(md_prog.instructions[3], TENZZA_EOP_MAKE_DATE, 3, 0, 1, 2, TENZZA_DTYPE_I32,
                     TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            std::vector<const DeviceColumn *> ins;
            ins.push_back(&y);
            ins.push_back(&m);
            ins.push_back(&d);
            return RunCompiledProgramOnGpu(state, md_prog, ins, fn.return_type);
        }
    }
    if ((lname == "+" || lname == "-") && fn.children.size() == 2 && fn.children[0] &&
        fn.children[1] &&
        (fn.return_type.id() == LogicalTypeId::DATE ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP)) {
        const LogicalTypeId l_id = fn.children[0]->return_type.id();
        const LogicalTypeId r_id = fn.children[1]->return_type.id();
        const Expression *t_expr = nullptr;
        const Expression *iv_expr = nullptr;
        if ((l_id == LogicalTypeId::DATE || l_id == LogicalTypeId::TIMESTAMP) &&
            r_id == LogicalTypeId::INTERVAL) {
            t_expr = fn.children[0].get();
            iv_expr = fn.children[1].get();
        } else if (lname == "+" && l_id == LogicalTypeId::INTERVAL &&
                   (r_id == LogicalTypeId::DATE || r_id == LogicalTypeId::TIMESTAMP)) {
            t_expr = fn.children[1].get();
            iv_expr = fn.children[0].get();
        }
        if (t_expr != nullptr && iv_expr != nullptr && IsSupportedConstantIntervalExpr(*iv_expr)) {
            Value iv_val;
            if (ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *iv_expr, iv_val)) {
                if (iv_val.IsNull()) {
                    return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                }
                const interval_t iv = IntervalValue::Get(iv_val);
                DeviceColumn tcol = EvaluateExprOnGpu(state, input, *t_expr, site);
                return EvalFusedDateIntervalOnGpu(state, tcol, iv, lname == "+", fn.return_type);
            }
        }
    }
    if ((lname == "round" || lname == "trunc") &&
        (fn.children.size() == 1 || fn.children.size() == 2) && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
        fn.return_type.id() == LogicalTypeId::DECIMAL) {
        DeviceColumn src_dec = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        TenzzaDType out_dec_dt = TENZZA_DTYPE_I64;
        if (TryMapLogicalTypeToBridgeDType(fn.return_type, out_dec_dt) &&
            src_dec.dtype == out_dec_dt) {
            const uint8_t in_s = DecimalType::GetScale(fn.children[0]->return_type);
            const uint8_t out_w = DecimalType::GetWidth(fn.return_type);
            const uint8_t out_s = DecimalType::GetScale(fn.return_type);
            const uint64_t scale_imm =
                static_cast<uint64_t>(in_s) | (static_cast<uint64_t>(out_s + 1u) << 32u);
            const TenzzaExprOp rop =
                (lname == "round") ? TENZZA_EOP_DECIMAL_ROUND : TENZZA_EOP_DECIMAL_TRUNC;
            bool d_null = false;
            int64_t d_val = 0LL;
            const bool const_digits =
                (fn.children.size() == 1) ||
                (fn.children[1] && TryExtractConstInt64Value(*fn.children[1], d_null, d_val));
            if (const_digits) {
                if (d_null) {
                    return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                }
                TenzzaExprProgramDesc rp;
                std::memset(&rp, 0, sizeof(rp));
                rp.num_instructions = 2u;
                rp.output_reg = 1u;
                rp.output_dtype = static_cast<uint8_t>(out_dec_dt);
                rp.num_inputs = 1u;
                rp.max_live_regs = 2u;
                if (out_dec_dt == TENZZA_DTYPE_I128) {
                    rp.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
                }
                SetInstr(rp.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0,
                         static_cast<uint8_t>(src_dec.dtype));
                SetInstr(rp.instructions[1], static_cast<uint8_t>(rop), 1, 0, 0xFFu, 0,
                         static_cast<uint8_t>(out_dec_dt), TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW,
                         out_w, d_val, scale_imm);
                std::vector<const DeviceColumn *> ins(1u, &src_dec);
                return RunCompiledProgramOnGpu(state, rp, ins, fn.return_type);
            }
        }
    }

    // 3. Unary arithmetic (-, abs) on GPU.
    TenzzaDType out_dt = TENZZA_DTYPE_I64;
    const bool out_dt_ok = TryMapLogicalTypeToBridgeDType(fn.return_type, out_dt);
    auto is_num64_dt = [](TenzzaDType dt) -> bool {
        return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64) ||
               (dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64) ||
               dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
    };
    auto is_uint_dt = [](TenzzaDType dt) -> bool {
        return dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64;
    };
    auto is_int_dt = [](TenzzaDType dt) -> bool {
        return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64) ||
               (dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64);
    };
    auto is_plain_num_logical = [](const LogicalType &t) -> bool {
        switch (t.id()) {
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::HUGEINT:
        case LogicalTypeId::UTINYINT:
        case LogicalTypeId::USMALLINT:
        case LogicalTypeId::UINTEGER:
        case LogicalTypeId::UBIGINT:
        case LogicalTypeId::FLOAT:
        case LogicalTypeId::DOUBLE:
            return true;
        default:
            return false;
        }
    };
    if (out_dt_ok && fn.children.size() == 1 && fn.children[0] &&
        (lname == "-" || lname == "abs") &&
        (is_plain_num_logical(fn.return_type) || fn.return_type.id() == LogicalTypeId::DECIMAL) &&
        (is_num64_dt(out_dt) || out_dt == TENZZA_DTYPE_I128) &&
        (lname != "-" || !is_uint_dt(out_dt))) {
        DeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        if (child.logical_type.id() == LogicalTypeId::SQLNULL) {
            return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        }
        if (child.dtype == out_dt && child.logical_type.id() == fn.return_type.id()) {
            const uint8_t fl = IsSignedIntOrDecimalType(fn.return_type)
                                   ? static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)
                                   : 0u;
            const uint8_t dw = (fn.return_type.id() == LogicalTypeId::DECIMAL)
                                   ? DecimalType::GetWidth(fn.return_type)
                                   : 0u;
            const uint64_t ds = (fn.return_type.id() == LogicalTypeId::DECIMAL)
                                    ? static_cast<uint64_t>(DecimalType::GetScale(fn.return_type))
                                    : 0ULL;
            return EvalUnaryVmOp(state, (lname == "-") ? TENZZA_EOP_NEG : TENZZA_EOP_ABS, child,
                                 fn.return_type, out_dt, fl, dw, ds);
        }
    }

    // 4. Binary arithmetic (+, -, *, /, //, %, mod) on GPU.
    if (out_dt_ok && fn.children.size() == 2 && fn.children[0] && fn.children[1]) {
        const bool is_dec = (fn.return_type.id() == LogicalTypeId::DECIMAL);
        const bool is_num_ret = is_dec || is_plain_num_logical(fn.return_type);
        const bool is_num_op =
            is_num_ret &&
            (lname == "+" || lname == "-" || lname == "*" || lname == "/" || lname == "//" ||
             (!is_dec && (lname == "%" || lname == "mod")));
        if (is_num_op) {
            DeviceColumn l = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn r = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (l.logical_type.id() == LogicalTypeId::SQLNULL ||
                r.logical_type.id() == LogicalTypeId::SQLNULL) {
                return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            }
            if (is_dec) {
                const uint8_t dw = DecimalType::GetWidth(fn.return_type);
                const uint8_t ds = DecimalType::GetScale(fn.return_type);
                const bool i128 = (dw > 18u);
                int64_t div_shift = 0LL;
                bool dec_scales_ok = false;
                TenzzaExprOp op = i128 ? TENZZA_EOP_DECIMAL128_ADD : TENZZA_EOP_DECIMAL_ADD;
                if (l.logical_type.id() == LogicalTypeId::DECIMAL &&
                    r.logical_type.id() == LogicalTypeId::DECIMAL) {
                    const uint8_t ls = DecimalType::GetScale(l.logical_type);
                    const uint8_t rs = DecimalType::GetScale(r.logical_type);
                    if (lname == "+" && ls == ds && rs == ds) {
                        op = i128 ? TENZZA_EOP_DECIMAL128_ADD : TENZZA_EOP_DECIMAL_ADD;
                        dec_scales_ok = true;
                    } else if (lname == "-" && ls == ds && rs == ds) {
                        op = i128 ? TENZZA_EOP_DECIMAL128_SUB : TENZZA_EOP_DECIMAL_SUBTRACT;
                        dec_scales_ok = true;
                    } else if (lname == "*" &&
                               static_cast<uint32_t>(ls) + static_cast<uint32_t>(rs) ==
                                   static_cast<uint32_t>(ds)) {
                        op = i128 ? TENZZA_EOP_DECIMAL128_MUL : TENZZA_EOP_DECIMAL_MULTIPLY;
                        dec_scales_ok = true;
                    } else if (lname == "/" || lname == "//") {
                        op = i128 ? TENZZA_EOP_DECIMAL128_DIV : TENZZA_EOP_DECIMAL_DIV;
                        div_shift = static_cast<int64_t>(ds) + static_cast<int64_t>(rs) -
                                    static_cast<int64_t>(ls);
                        dec_scales_ok = true;
                    }
                }
                const bool dec_small_ok =
                    (!i128 &&
                     (out_dt == TENZZA_DTYPE_I64 || out_dt == TENZZA_DTYPE_I32 ||
                      out_dt == TENZZA_DTYPE_I16) &&
                     (l.dtype == TENZZA_DTYPE_I64 || l.dtype == TENZZA_DTYPE_I32 ||
                      l.dtype == TENZZA_DTYPE_I16) &&
                     (r.dtype == TENZZA_DTYPE_I64 || r.dtype == TENZZA_DTYPE_I32 ||
                      r.dtype == TENZZA_DTYPE_I16));
                if (dec_scales_ok &&
                    ((i128 && out_dt == TENZZA_DTYPE_I128 &&
                      (l.dtype == TENZZA_DTYPE_I64 || l.dtype == TENZZA_DTYPE_I128) &&
                      (r.dtype == TENZZA_DTYPE_I64 || r.dtype == TENZZA_DTYPE_I128)) ||
                     dec_small_ok)) {
                    if (!i128 && l.dtype != TENZZA_DTYPE_I64) {
                        l = EvalUnaryVmOp(state, TENZZA_EOP_CAST, l, LogicalType::BIGINT,
                                          TENZZA_DTYPE_I64, 0u, static_cast<uint8_t>(l.dtype));
                    }
                    if (!i128 && r.dtype != TENZZA_DTYPE_I64) {
                        r = EvalUnaryVmOp(state, TENZZA_EOP_CAST, r, LogicalType::BIGINT,
                                          TENZZA_DTYPE_I64, 0u, static_cast<uint8_t>(r.dtype));
                    }
                    const TenzzaDType calc_dt = i128 ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_I64;
                    DeviceColumn calc = EvalBinaryVmOp(
                        state, op, l, r,
                        (calc_dt == out_dt) ? fn.return_type : LogicalType::DECIMAL(18, ds),
                        calc_dt, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, dw,
                        static_cast<uint64_t>(ds), div_shift);
                    if (calc_dt != out_dt) {
                        return EvalUnaryVmOp(state, TENZZA_EOP_CAST, calc, fn.return_type, out_dt,
                                             TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW,
                                             static_cast<uint8_t>(TENZZA_DTYPE_I64));
                    }
                    return calc;
                }
            } else if (is_plain_num_logical(l.logical_type) &&
                       is_plain_num_logical(r.logical_type)) {
                TenzzaExprOp op = TENZZA_EOP_ADD;
                bool checked = false;
                bool dtypes_ok = false;
                if (lname == "+") {
                    op = TENZZA_EOP_ADD;
                    checked = IsAnyIntOrDecimalType(fn.return_type);
                    dtypes_ok = (l.dtype == out_dt && r.dtype == out_dt &&
                                 (is_num64_dt(out_dt) || out_dt == TENZZA_DTYPE_I128));
                } else if (lname == "-") {
                    op = TENZZA_EOP_SUBTRACT;
                    checked = IsAnyIntOrDecimalType(fn.return_type);
                    dtypes_ok = (l.dtype == out_dt && r.dtype == out_dt &&
                                 (is_num64_dt(out_dt) || out_dt == TENZZA_DTYPE_I128));
                } else if (lname == "*") {
                    op = TENZZA_EOP_MULTIPLY;
                    checked = IsAnyIntOrDecimalType(fn.return_type);
                    dtypes_ok = (l.dtype == out_dt && r.dtype == out_dt &&
                                 (is_num64_dt(out_dt) || out_dt == TENZZA_DTYPE_I128));
                } else if (lname == "/") {
                    op = TENZZA_EOP_DIVIDE;
                    dtypes_ok = is_num64_dt(l.dtype) && is_num64_dt(r.dtype) && is_num64_dt(out_dt);
                } else if (lname == "//") {
                    if (l.dtype == out_dt && r.dtype == out_dt &&
                        (out_dt == TENZZA_DTYPE_F32 || out_dt == TENZZA_DTYPE_F64)) {
                        DeviceColumn c0 = MakeConstantColumnOnGpu(
                            (out_dt == TENZZA_DTYPE_F32) ? Value::FLOAT(0.0f) : Value::DOUBLE(0.0),
                            fn.return_type, l.row_count, state.device_id);
                        DeviceColumn eq0 = EvalBinaryVmOp(state, TENZZA_EOP_EQUAL, r, c0,
                                                          LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                        DeviceColumn quot = EvalBinaryVmOp(state, TENZZA_EOP_DIVIDE, l, r,
                                                           fn.return_type, out_dt);
                        DeviceColumn n_col = MakeAllNullColumnOnGpu(fn.return_type, l.row_count,
                                                                    state.device_id);
                        return EvalCaseWhenVmOp(state, eq0, n_col, quot, fn.return_type);
                    }
                    op = TENZZA_EOP_INT_DIV;
                    checked = IsSignedIntOrDecimalType(fn.return_type);
                    dtypes_ok = (l.dtype == out_dt && r.dtype == out_dt && is_int_dt(out_dt));
                } else {
                    op = TENZZA_EOP_MOD;
                    dtypes_ok = (l.dtype == out_dt && r.dtype == out_dt &&
                                 (is_int_dt(out_dt) || out_dt == TENZZA_DTYPE_F32 ||
                                  out_dt == TENZZA_DTYPE_F64));
                }
                if (dtypes_ok) {
                    return EvalBinaryVmOp(
                        state, op, l, r, fn.return_type, out_dt,
                        checked ? static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) : 0u);
                }
            }
        }
    }

    return EvaluateBoundFunctionLeaf(state, input, fn, site);
}

// Returns true if evaluating `expr` on an inactive CASE branch could raise a runtime
// exception (either via DuckDB's CanThrow() or via functions like `like_escape` whose
// DuckDB binder omits CAN_THROW_RUNTIME_ERROR despite throwing SyntaxException/OutOfRange).
static bool ExprCanThrowInCaseBranch(const Expression &expr) {
    if (expr.CanThrow()) {
        return true;
    }
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
        if (lname == "error" || lname == "like_escape" || lname == "not_like_escape" ||
            lname == "ilike_escape" || lname == "not_ilike_escape" || lname == "chr" ||
            lname == "lpad" || lname == "rpad" || lname == "log2" || lname == "sin" ||
            lname == "cos" || lname == "tan" || lname == "asin" || lname == "acos" ||
            lname == "atan" || lname == "atan2" || lname == "degrees" || lname == "radians" ||
            lname == "epoch_ms" ||
            (lname == "-" && (fn.return_type.id() == LogicalTypeId::INTERVAL ||
                              fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
                              fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ))) {
            return true;
        }
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (fn.children[i] && ExprCanThrowInCaseBranch(*fn.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        return ce.child && ExprCanThrowInCaseBranch(*ce.child);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if ((ce.case_checks[i].when_expr &&
                 ExprCanThrowInCaseBranch(*ce.case_checks[i].when_expr)) ||
                (ce.case_checks[i].then_expr &&
                 ExprCanThrowInCaseBranch(*ce.case_checks[i].then_expr))) {
                return true;
            }
        }
        return ce.else_expr && ExprCanThrowInCaseBranch(*ce.else_expr);
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (op.children[i] && ExprCanThrowInCaseBranch(*op.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        return (cmp.left && ExprCanThrowInCaseBranch(*cmp.left)) ||
               (cmp.right && ExprCanThrowInCaseBranch(*cmp.right));
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i] && ExprCanThrowInCaseBranch(*conj.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        return (b.input && ExprCanThrowInCaseBranch(*b.input)) ||
               (b.lower && ExprCanThrowInCaseBranch(*b.lower)) ||
               (b.upper && ExprCanThrowInCaseBranch(*b.upper));
    }
    default:
        return false;
    }
}

// Oversized / non-lowerable branches cannot share the VM's per-register error
// mask. Compact only the referenced inputs, evaluate on precisely the surviving
// rows, then use their exclusive ranks to restore the original row positions.
DeviceColumn EvaluateSelectedBranch(ExecRuntimeState &state, const DeviceTable &input,
                                       const Expression &expr, const DeviceColumn &selected,
                                       const LogicalType &target, ExprLoweringSite site) {
    const uint64_t n = input.row_count;
    if (n > static_cast<uint64_t>(INT32_MAX)) {
        throw OutOfRangeException("Conditional expression exceeds the row index range");
    }
    const auto &api = GetPrimitivesApi();
    const int32_t device = state.device_id;
    DeviceColumn mask = selected.IsStoreRef() || selected.has_nulls
        ? EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, selected, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL)
        : ShareColumn(selected);
    if (input.has_filter_bitmask) {
        mask.valid_bits = input.filter_bitmask.Share();
        mask.has_nulls = true;
        mask = EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, mask, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    uint64_t count = 0ULL;
    DeviceBuffer ids(n * sizeof(uint32_t), device);
    CheckPrimStatus(api.select_nonzero(mask.data.As<uint8_t>(), nullptr, n, ids.As<uint32_t>(),
                                      &count, device), "conditional branch selection");
    state.RecordKernelLaunch(1ULL);
    if (!count) return MakeAllNullColumnOnGpu(target, n, device);
    auto eval = [&](const DeviceTable &table) -> DeviceColumn {
        DeviceColumn value = EvaluateExprOnGpu(state, table, expr, site);
        if (value.logical_type != target) return CastColumnOnGpu(state, value, target);
        return value;
    };
    if (count == n) return eval(input);
    DeviceColumn values;
    {
        std::vector<uint8_t> needed(input.columns.size(), 0u);
        bool resolved = true;
        CollectReferencedInputCols(expr, input, needed, resolved);
        if (!resolved) throw InternalException("Missing input binding in conditional expression");
        DeviceTable compact;
        compact.row_count = count;
        compact.device_id = device;
        compact.bindings = input.bindings;
        compact.columns.resize(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            if (needed[c]) {
                compact.columns[c] = GatherColumn(input.columns[c], ids.As<int32_t>(), count,
                                                     false, device);
                state.RecordKernelLaunch(1ULL);
            } else {
                compact.columns[c].logical_type = input.columns[c].logical_type;
                compact.columns[c].dtype = input.columns[c].dtype;
                compact.columns[c].row_count = count;
                compact.columns[c].device_id = device;
            }
        }
        ids.Reset();
        values = eval(compact);
    }
    DeviceColumn flags = CastColumnOnGpu(state, mask, LogicalType::INTEGER);
    DeviceColumn rank = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL,
                                                false, device);
    TenzzaColumnView in = flags.MakeView(), out = rank.MakeMutableView();
    CheckPrimStatus(api.prefix_sum(&in, nullptr, 1u, &out, device), "conditional branch ranks");
    state.RecordKernelLaunch(1ULL);
    rank.has_nulls = false;
    DeviceColumn index = EvalFusedSelectedBranchIndexOnGpu(state, mask, rank);
    return GatherColumn(values, index.data.As<int32_t>(), n, true, device);
}

inline ExprLoweringSite DowngradeFilterSite(ExprLoweringSite site) {
    if (site == ExprLoweringSite::WHERE_FILTER || site == ExprLoweringSite::HAVING_FILTER ||
        site == ExprLoweringSite::AGG_FILTER || site == ExprLoweringSite::JOIN_RESIDUAL) {
        return ExprLoweringSite::PROJECTION;
    }
    return site;
}

DeviceColumn EvaluateExprRecursiveOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                           const Expression &expr, ExprLoweringSite site) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (!input.FindColumnByBinding(cr.binding, col_idx)) {
            throw InternalException("BoundColumnRefExpression binding not found in table");
        }
        DeviceColumn res = ShareColumn(input.columns[col_idx]);
        res.logical_type = expr.return_type;
        return res;
    }
    case ExpressionClass::BOUND_REF: {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index >= input.columns.size()) {
            throw InternalException("BoundReferenceExpression index out of range");
        }
        DeviceColumn res = ShareColumn(input.columns[br.index]);
        res.logical_type = expr.return_type;
        return res;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
        return MakeConstantColumnOnGpu(ce.value, ce.return_type, input.row_count, state.device_id);
    }
    case ExpressionClass::BOUND_CAST: {
        const Expression *md5_arg = nullptr;
        bool md5_is_lower = false;
        if (MatchMd5NumberHalfBitMacro(expr, md5_arg, md5_is_lower)) {
            DeviceColumn md5_src = EvaluateExprOnGpu(state, input, *md5_arg,
                                                     DowngradeFilterSite(site));
            std::vector<const DeviceColumn *> md5_args(1u, &md5_src);
            DeviceColumn md5_out;
            if (r7_ops::TryRunR7DynOpOnGpu(
                    state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MD5_NUMBER), md5_args,
                    nullptr, md5_is_lower ? 1u : 2u, LogicalType::UBIGINT, TENZZA_DTYPE_U64,
                    "str.md5_number", md5_out)) {
                return md5_out;
            }
        }
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        DeviceColumn child = EvaluateExprOnGpu(state, input, *ce.child, DowngradeFilterSite(site));
        const LogicalType &src = ce.child->return_type;
        const LogicalType &dst = ce.return_type;
        if (src == dst) return child;
        if (src.id() == LogicalTypeId::SQLNULL) {
            return MakeAllNullColumnOnGpu(dst, input.row_count, state.device_id);
        }
        if (src.id() == LogicalTypeId::VARCHAR) {
            DeviceColumn result;
            if (r7_ops::TryEvalCastOrTryCastVarcharOnGpu(state, input, child, dst, ce.try_cast,
                                                         result)) {
                return result;
            }
        }
        {
            DeviceColumn r8_cast;
            if (r8_ops::TryEvalR8CastOnGpu(state, input, child, dst, ce.try_cast, r8_cast)) {
                return r8_cast;
            }
        }
        if (src.id() == LogicalTypeId::TIMESTAMP_TZ || dst.id() == LogicalTypeId::TIMESTAMP_TZ) {
            DeviceColumn tz_res;
            if (r7_ops::TryEvalTimestamptzCastOnGpu(state, child, dst, tz_res)) {
                return tz_res;
            }
        }
        uint64_t metadata = 0u;
        TenzzaDType dst_dt = TENZZA_DTYPE_I64;
        if (PlanGpuCast(src, dst, metadata) && TryMapLogicalTypeToBridgeDType(dst, dst_dt)) {
            uint8_t flags = metadata ? expr_cast::kLogicalCast : 0u;
            if (!ce.try_cast) flags |= TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW;
            return EvalUnaryVmOp(state, ce.try_cast ? TENZZA_EOP_TRY_CAST : TENZZA_EOP_CAST,
                                 child, dst, dst_dt, flags, 0u, metadata);
        }
        if (dst.id() == LogicalTypeId::VARCHAR) {
            DeviceColumn text;
            if (TryFormatTextOnGpu(state, child, dst, text)) return text;
        }
        // Keep the bound cast (including its time-zone context and TRY behavior).
        return EvaluateLeafNodeViaDuckDBMasked(state, input, ce, {&child}, {src});
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        const TenzzaExprOp op = (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                                  ? TENZZA_EOP_AND
                                  : TENZZA_EOP_OR;
        if (conj.children.empty()) {
            return MakeConstantColumnOnGpu(
                Value::BOOLEAN(op == TENZZA_EOP_AND), LogicalType::BOOLEAN, input.row_count,
                state.device_id);
        }
        DeviceColumn acc = EvaluateExprOnGpu(state, input, *conj.children[0], site);
        if (acc.logical_type.id() == LogicalTypeId::SQLNULL) {
            acc = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        } else if (acc.dtype != TENZZA_DTYPE_BOOL) {
            acc = CastColumnOnGpu(state, acc, LogicalType::BOOLEAN);
        }
        const bool can_mask_and =
            (op == TENZZA_EOP_AND && conj.children.size() > 1u && input.row_count > 0ULL &&
             input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
             (site == ExprLoweringSite::WHERE_FILTER || site == ExprLoweringSite::HAVING_FILTER ||
              site == ExprLoweringSite::AGG_FILTER));
        for (size_t i = 1; i < conj.children.size(); ++i) {
            DeviceColumn rhs;
            if (can_mask_and) {
                if (acc.IsStoreRef()) {
                    EnsureFlatOnGpu(acc, state.device_id);
                }
                // Safe in positive top-level filter AND/OR context (non-conjunction wrappers
                // downgrade site to PROJECTION): FALSE and NULL are both falsy.
                DeviceBuffer mask_bits = PackBoolColumnToBitmaskOnGpu(acc, state.device_id);
                if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
                    mask_bits = IntersectBitmasksOnGpu(mask_bits, input.filter_bitmask,
                                                       input.row_count, state.device_id);
                }
                DeviceTable sub_input;
                sub_input.row_count = input.row_count;
                sub_input.device_id = input.device_id;
                sub_input.bindings = input.bindings;
                sub_input.columns.reserve(input.columns.size());
                for (size_t c = 0; c < input.columns.size(); ++c) {
                    sub_input.columns.push_back(ShareColumn(input.columns[c]));
                }
                sub_input.has_filter_bitmask = true;
                sub_input.filter_bitmask = std::move(mask_bits);
                rhs = EvaluateExprOnGpu(state, sub_input, *conj.children[i], site);
            } else {
                rhs = EvaluateExprOnGpu(state, input, *conj.children[i], site);
            }
            if (rhs.logical_type.id() == LogicalTypeId::SQLNULL) {
                rhs = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
            } else if (rhs.dtype != TENZZA_DTYPE_BOOL) {
                rhs = CastColumnOnGpu(state, rhs, LogicalType::BOOLEAN);
            }
            acc = EvalBinaryVmOp(state, op, acc, rhs, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
        return acc;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1) {
            DeviceColumn c = EvaluateExprOnGpu(state, input, *op.children[0], DowngradeFilterSite(site));
            if (c.logical_type.id() == LogicalTypeId::SQLNULL) {
                return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
            }
            if (c.dtype != TENZZA_DTYPE_BOOL) {
                c = CastColumnOnGpu(state, c, LogicalType::BOOLEAN);
            }
            return EvalUnaryVmOp(state, TENZZA_EOP_NOT, c, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
        if (et == ExpressionType::OPERATOR_NULLIF && op.children.size() == 2) {
            const ExprLoweringSite csite = DowngradeFilterSite(site);
            DeviceColumn l = EvaluateExprOnGpu(state, input, *op.children[0], csite);
            DeviceColumn r = EvaluateExprOnGpu(state, input, *op.children[1], csite);
            if (l.logical_type.id() == LogicalTypeId::SQLNULL) {
                return MakeAllNullColumnOnGpu(op.return_type, input.row_count, state.device_id);
            }
            if (l.logical_type != op.return_type) {
                l = CastColumnOnGpu(state, l, op.return_type);
            }
            if (r.logical_type.id() == LogicalTypeId::SQLNULL) {
                return l;
            }
            if (r.logical_type != op.return_type) {
                r = CastColumnOnGpu(state, r, op.return_type);
            }
            return EvalBinaryVmOp(state, TENZZA_EOP_NULLIF, l, r, op.return_type, l.dtype);
        }
        if ((et == ExpressionType::OPERATOR_IS_NULL ||
             et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1) {
            DeviceColumn c = EvaluateExprOnGpu(state, input, *op.children[0], DowngradeFilterSite(site));
            // Avoid unpacking multi-GB compressed VARCHAR store-refs just to inspect validity bits:
            // S1 STRLEN_BYTES preserves exact per-row NULLness directly on compressed storage.
            if (c.IsStoreRef() && c.dtype == TENZZA_DTYPE_VARCHAR) {
                LoweredStringOp sop;
                sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
                c = EvaluateStringOpOnGpu(state, sop, c);
            }
            return EvalUnaryVmOp(
                state,
                (et == ExpressionType::OPERATOR_IS_NULL) ? TENZZA_EOP_IS_NULL : TENZZA_EOP_IS_NOT_NULL,
                c, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
        if (et == ExpressionType::OPERATOR_COALESCE && !op.children.empty()) {
            const ExprLoweringSite csite = DowngradeFilterSite(site);
            DeviceColumn sp_res;
            if (TryEvalSplitPartCoalesceOnGpu(state, input, op, csite, sp_res)) {
                return sp_res;
            }
            DeviceColumn acc = EvaluateExprOnGpu(state, input, *op.children[0], csite);
            if (acc.logical_type != op.return_type) {
                acc = CastColumnOnGpu(state, acc, op.return_type);
            }
            for (size_t i = 1; i < op.children.size(); ++i) {
                if (!acc.IsStoreRef() && !acc.has_nulls) break;
                DeviceColumn missing = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, acc,
                                                         LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceColumn next = EvaluateSelectedBranch(state, input, *op.children[i],
                                                              missing, op.return_type, csite);
                acc = EvalBinaryVmOp(state, TENZZA_EOP_COALESCE, acc, next, op.return_type, acc.dtype);
            }
            return acc;
        }
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
            op.children.size() >= 1) {
            const ExprLoweringSite csite = DowngradeFilterSite(site);
            DeviceColumn in_res;
            if (TryEvalInListOnGpu(state, input, op, csite, in_res)) {
                return in_res;
            }
            if (op.children.size() < 2) {
                return MakeConstantColumnOnGpu(
                    Value::BOOLEAN(et == ExpressionType::COMPARE_NOT_IN), LogicalType::BOOLEAN,
                    input.row_count, state.device_id);
            }
            const bool is_not_in = (et == ExpressionType::COMPARE_NOT_IN);
            const TenzzaExprOp cmp_op = is_not_in ? TENZZA_EOP_NOT_EQUAL : TENZZA_EOP_EQUAL;
            const TenzzaExprOp fold_op = is_not_in ? TENZZA_EOP_AND : TENZZA_EOP_OR;
            DeviceColumn lhs = EvaluateExprOnGpu(state, input, *op.children[0], csite);
            DeviceColumn rhs0 = EvaluateExprOnGpu(state, input, *op.children[1], csite);
            if (rhs0.dtype != lhs.dtype) {
                rhs0 = CastColumnOnGpu(state, rhs0, lhs.logical_type);
            }
            DeviceColumn acc =
                EvalBinaryVmOp(state, cmp_op, lhs, rhs0, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            for (size_t i = 2; i < op.children.size(); ++i) {
                DeviceColumn rhsi = EvaluateExprOnGpu(state, input, *op.children[i], csite);
                if (rhsi.dtype != lhs.dtype) {
                    rhsi = CastColumnOnGpu(state, rhsi, lhs.logical_type);
                }
                DeviceColumn term =
                    EvalBinaryVmOp(state, cmp_op, lhs, rhsi, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                acc = EvalBinaryVmOp(state, fold_op, acc, term, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            }
            return acc;
        }
        if (et == ExpressionType::OPERATOR_TRY && op.children.size() == 1) {
            plan::ExprCapabilityOptions try_opts;
            try_opts.reject_volatile = false;
            const bool allow_masked_try_host =
                op.children[0] != nullptr &&
                plan::ClassifyExprGpuCapability(*op.children[0], nullptr, try_opts) ==
                    plan::ExprGpuCapability::UNSUPPORTED &&
                plan::ClassifyExprGpuCapability(op, nullptr, try_opts) ==
                    plan::ExprGpuCapability::ALLOWED_MASKED_HOST;
            expr_eval_detail::ScopedAllowMaskedTryHostGuard try_host_guard(allow_masked_try_host);
            return TryEvalBoundOperatorTryOnGpu(state, input, op, DowngradeFilterSite(site));
        }
        throw NotImplementedException("Unsupported BoundOperatorExpression: " + op.ToString());
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType cmp_et = cmp.GetExpressionType();
        const ExprLoweringSite csite = DowngradeFilterSite(site);
        {
            DeviceColumn ts_cmp_res;
            if (TryEvalTsDiffIntervalCmpOnGpu(state, input, cmp, csite, ts_cmp_res)) {
                return ts_cmp_res;
            }
        }
        {
            DeviceColumn fused_cmp_res;
            if (TryEvalFusedStringComparisonOnGpu(state, input, cmp, csite, fused_cmp_res)) {
                return fused_cmp_res;
            }
        }
        if (!state.disable_specializations && cmp.left && cmp.right &&
            cmp.left->return_type.id() == LogicalTypeId::VARCHAR &&
            cmp.right->return_type.id() == LogicalTypeId::VARCHAR &&
            (cmp_et == ExpressionType::COMPARE_EQUAL ||
             cmp_et == ExpressionType::COMPARE_NOTEQUAL ||
             cmp_et == ExpressionType::COMPARE_LESSTHAN ||
             cmp_et == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
             cmp_et == ExpressionType::COMPARE_GREATERTHAN ||
             cmp_et == ExpressionType::COMPARE_GREATERTHANOREQUALTO)) {
            TenzzaExprOp str_cmp_op = TENZZA_EOP_EQUAL;
            if (cmp_et == ExpressionType::COMPARE_NOTEQUAL) str_cmp_op = TENZZA_EOP_NOT_EQUAL;
            else if (cmp_et == ExpressionType::COMPARE_LESSTHAN) str_cmp_op = TENZZA_EOP_LESS_THAN;
            else if (cmp_et == ExpressionType::COMPARE_LESSTHANOREQUALTO) str_cmp_op = TENZZA_EOP_LESS_THAN_OR_EQUAL;
            else if (cmp_et == ExpressionType::COMPARE_GREATERTHAN) str_cmp_op = TENZZA_EOP_GREATER_THAN;
            else if (cmp_et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) str_cmp_op = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
            bool c_null = false;
            std::string c_str;
            if (TryExtractConstString(*cmp.right, c_null, c_str) &&
                !ExprContainsColumnOrBoundRef(*cmp.right)) {
                DeviceColumn lhs_c = EvaluateExprOnGpu(state, input, *cmp.left, csite);
                DeviceColumn dict_res;
                const Value c_val = c_null ? Value(LogicalType::VARCHAR) : Value(c_str);
                if (TryEvalStringCmpConstOnTransientDict(state, lhs_c, str_cmp_op, c_val, true,
                                                         dict_res)) {
                    return dict_res;
                }
                DeviceColumn rhs_c = MakeConstantColumnOnGpu(
                    c_val, cmp.right->return_type, input.row_count, state.device_id);
                return EvalBinaryVmOp(state, str_cmp_op, lhs_c, rhs_c, LogicalType::BOOLEAN,
                                      TENZZA_DTYPE_BOOL);
            }
            if (TryExtractConstString(*cmp.left, c_null, c_str) &&
                !ExprContainsColumnOrBoundRef(*cmp.left)) {
                DeviceColumn rhs_c = EvaluateExprOnGpu(state, input, *cmp.right, csite);
                DeviceColumn dict_res;
                const Value c_val = c_null ? Value(LogicalType::VARCHAR) : Value(c_str);
                if (TryEvalStringCmpConstOnTransientDict(state, rhs_c, str_cmp_op, c_val, false,
                                                         dict_res)) {
                    return dict_res;
                }
                DeviceColumn lhs_c = MakeConstantColumnOnGpu(
                    c_val, cmp.left->return_type, input.row_count, state.device_id);
                return EvalBinaryVmOp(state, str_cmp_op, lhs_c, rhs_c, LogicalType::BOOLEAN,
                                      TENZZA_DTYPE_BOOL);
            }
        }
        {
            DeviceColumn direct_vcmp;
            if (ops_detail::TryEvalDirect2ColVarcharCmpOnGpu(state, input, cmp, direct_vcmp)) {
                return direct_vcmp;
            }
        }
        DeviceColumn l = EvaluateExprOnGpu(state, input, *cmp.left, csite);
        DeviceColumn r = EvaluateExprOnGpu(state, input, *cmp.right, csite);
        if (l.logical_type.id() == LogicalTypeId::SQLNULL ||
            r.logical_type.id() == LogicalTypeId::SQLNULL) {
            if (cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
                cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM) {
                DeviceColumn ln =
                    EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, l, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceColumn rn =
                    EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceColumn both =
                    EvalBinaryVmOp(state, TENZZA_EOP_AND, ln, rn, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM) {
                    return EvalUnaryVmOp(state, TENZZA_EOP_NOT, both, LogicalType::BOOLEAN,
                                         TENZZA_DTYPE_BOOL);
                }
                return both;
            }
            return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        }
        if (l.dtype != r.dtype) {
            r = CastColumnOnGpu(state, r, l.logical_type);
        }
        const ExpressionType et = cmp.GetExpressionType();
        if (et == ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
            et == ExpressionType::COMPARE_DISTINCT_FROM) {
            DeviceColumn l_null =
                EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, l, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn r_null =
                EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn both_null = EvalBinaryVmOp(state, TENZZA_EOP_AND, l_null, r_null,
                                                       LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn l_valid =
                EvalUnaryVmOp(state, TENZZA_EOP_NOT, l_null, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn r_valid =
                EvalUnaryVmOp(state, TENZZA_EOP_NOT, r_null, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn both_valid = EvalBinaryVmOp(state, TENZZA_EOP_AND, l_valid, r_valid,
                                                        LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn eq =
                EvalBinaryVmOp(state, TENZZA_EOP_EQUAL, l, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn valid_eq = EvalBinaryVmOp(state, TENZZA_EOP_AND, both_valid, eq,
                                                      LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn not_dist = EvalBinaryVmOp(state, TENZZA_EOP_OR, both_null, valid_eq,
                                                      LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            if (et == ExpressionType::COMPARE_DISTINCT_FROM) {
                return EvalUnaryVmOp(state, TENZZA_EOP_NOT, not_dist, LogicalType::BOOLEAN,
                                     TENZZA_DTYPE_BOOL);
            }
            return not_dist;
        }
        TenzzaExprOp op = TENZZA_EOP_EQUAL;
        switch (et) {
        case ExpressionType::COMPARE_EQUAL:
            op = TENZZA_EOP_EQUAL;
            break;
        case ExpressionType::COMPARE_NOTEQUAL:
            op = TENZZA_EOP_NOT_EQUAL;
            break;
        case ExpressionType::COMPARE_LESSTHAN:
            op = TENZZA_EOP_LESS_THAN;
            break;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
            op = TENZZA_EOP_LESS_THAN_OR_EQUAL;
            break;
        case ExpressionType::COMPARE_GREATERTHAN:
            op = TENZZA_EOP_GREATER_THAN;
            break;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
            op = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
            break;
        default:
            throw NotImplementedException("Unsupported comparison expression: " + cmp.ToString());
        }
        return EvalBinaryVmOp(state, op, l, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        const ExprLoweringSite csite = DowngradeFilterSite(site);
        DeviceColumn x = EvaluateExprOnGpu(state, input, *b.input, csite);
        if (x.logical_type.id() == LogicalTypeId::SQLNULL) {
            return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        }
        DeviceColumn lo = EvaluateExprOnGpu(state, input, *b.lower, csite);
        DeviceColumn hi = EvaluateExprOnGpu(state, input, *b.upper, csite);
        if (lo.logical_type.id() == LogicalTypeId::SQLNULL) {
            lo = MakeAllNullColumnOnGpu(x.logical_type, input.row_count, state.device_id);
        } else if (lo.dtype != x.dtype) {
            lo = CastColumnOnGpu(state, lo, x.logical_type);
        }
        if (hi.logical_type.id() == LogicalTypeId::SQLNULL) {
            hi = MakeAllNullColumnOnGpu(x.logical_type, input.row_count, state.device_id);
        } else if (hi.dtype != x.dtype) {
            hi = CastColumnOnGpu(state, hi, x.logical_type);
        }
        const TenzzaExprOp lo_op =
            b.lower_inclusive ? TENZZA_EOP_GREATER_THAN_OR_EQUAL : TENZZA_EOP_GREATER_THAN;
        const TenzzaExprOp hi_op =
            b.upper_inclusive ? TENZZA_EOP_LESS_THAN_OR_EQUAL : TENZZA_EOP_LESS_THAN;
        DeviceColumn c_lo =
            EvalBinaryVmOp(state, lo_op, x, lo, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        DeviceColumn c_hi =
            EvalBinaryVmOp(state, hi_op, x, hi, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        return EvalBinaryVmOp(state, TENZZA_EOP_AND, c_lo, c_hi, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        const ExprLoweringSite csite = DowngradeFilterSite(site);
        bool has_error_branch = ce.else_expr && ContainsErrorFunction(*ce.else_expr);
        for (size_t i = 0; !has_error_branch && i < ce.case_checks.size(); ++i) {
            if (ce.case_checks[i].then_expr &&
                ContainsErrorFunction(*ce.case_checks[i].then_expr)) {
                has_error_branch = true;
            }
        }

        // Only force per-branch EvaluateSelectedBranch when an untaken branch contains
        // error(), is volatile, or genuinely can throw without E3/E4 deferred error tracking.
        // Note: lowerable CASE expressions (including short-literal VARCHAR CASE) already
        // run via E3/E4 with exact per-register deferred error propagation (expr_row_errors.hpp).
        bool needs_selected_branch = has_error_branch || ce.IsVolatile();
        if (!needs_selected_branch) {
            for (size_t i = 0; i < ce.case_checks.size(); ++i) {
                const auto &chk = ce.case_checks[i];
                if ((i > 0u || input.has_filter_bitmask) && chk.when_expr &&
                    ExprCanThrowInCaseBranch(*chk.when_expr)) {
                    needs_selected_branch = true;
                    break;
                }
                if (chk.then_expr && ExprCanThrowInCaseBranch(*chk.then_expr)) {
                    needs_selected_branch = true;
                    break;
                }
            }
            if (!needs_selected_branch && ce.else_expr &&
                ExprCanThrowInCaseBranch(*ce.else_expr)) {
                needs_selected_branch = true;
            }
        }
        if (needs_selected_branch) {
            DeviceColumn remaining = MakeConstantColumnOnGpu(
                Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count, state.device_id);
            DeviceColumn acc = MakeAllNullColumnOnGpu(ce.return_type, input.row_count,
                                                          state.device_id);
            for (size_t i = 0; i < ce.case_checks.size(); ++i) {
                const auto &chk = ce.case_checks[i];
                DeviceColumn cond = (i == 0 && !input.has_filter_bitmask)
                    ? EvaluateExprOnGpu(state, input, *chk.when_expr, csite)
                    : EvaluateSelectedBranch(state, input, *chk.when_expr, remaining,
                                             LogicalType::BOOLEAN, csite);
                if (cond.dtype != TENZZA_DTYPE_BOOL) {
                    cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
                }
                DeviceColumn active = EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, cond,
                                                       LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceColumn arm = EvaluateSelectedBranch(state, input, *chk.then_expr,
                                                             active, ce.return_type, csite);
                acc = EvalCaseWhenVmOp(state, active, arm, acc, ce.return_type);
                DeviceColumn inactive = EvalUnaryVmOp(state, TENZZA_EOP_NOT, active,
                                                         LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                remaining = EvalBinaryVmOp(state, TENZZA_EOP_AND, remaining, inactive,
                                            LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            }
            if (ce.else_expr) {
                DeviceColumn other = EvaluateSelectedBranch(state, input, *ce.else_expr,
                                                               remaining, ce.return_type, csite);
                return EvalCaseWhenVmOp(state, remaining, other, acc, ce.return_type);
            }
            return acc;
        }

        // Multi-branch (and unmasked single-branch) VARCHAR CASE WHEN via native
        // `tenzza_string_case_when` (supports compressed store-ref branches, 1-row scalar
        // broadcasts, and arbitrary branch counts in a single GPU pass).
        if (ce.return_type.id() == LogicalTypeId::VARCHAR &&
            (ce.case_checks.size() >= 2u || !input.has_filter_bitmask)) {
            DeviceColumn case_res;
            if (TryEvalVarcharCaseWhenOnGpu(state, input, ce, csite, case_res)) {
                return case_res;
            }
        }

        // Fast GPU path for single-branch VARCHAR CASE (CASE WHEN <cond> THEN <str_col>
        // ELSE '<lit>' END): selectively gathers store-ref VARCHAR branches ONLY on matching rows
        // (avoiding >4 GiB unpack) and embeds short constant literals inline via STRING_SLICE_LIT.
        if (ce.return_type.id() == LogicalTypeId::VARCHAR && ce.case_checks.size() == 1u) {
            const BoundCaseCheck &chk = ce.case_checks[0];
            DeviceColumn cond = EvaluateExprOnGpu(state, input, *chk.when_expr, csite);
            if (cond.dtype != TENZZA_DTYPE_BOOL) {
                cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            }
            bool then_null = false, else_null = true;
            std::string then_lit, else_lit;
            const bool then_is_lit =
                TryExtractConstString(*chk.then_expr, then_null, then_lit) &&
                (then_null || then_lit.size() <= TENZZA_EXPR_CONST_STRING_POOL_BYTES);
            const bool else_is_lit =
                !ce.else_expr ||
                (TryExtractConstString(*ce.else_expr, else_null, else_lit) &&
                 (else_null || else_lit.size() <= TENZZA_EXPR_CONST_STRING_POOL_BYTES));
            const bool both_lit_fit =
                then_is_lit && else_is_lit &&
                ((then_null ? 0u : then_lit.size()) + (else_null ? 0u : else_lit.size()) <=
                 TENZZA_EXPR_CONST_STRING_POOL_BYTES);
            if (both_lit_fit) {
                return EvalCaseWhenVarcharLitVmOp(state, cond, nullptr, true, then_null, then_lit,
                                                  true, else_null, else_lit, ce.return_type);
            }
            if (!then_is_lit && else_is_lit) {
                DeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, csite);
                if (then_v.logical_type != ce.return_type) {
                    then_v = CastColumnOnGpu(state, then_v, ce.return_type);
                }
                if (then_v.IsStoreRef() && then_v.dtype == TENZZA_DTYPE_VARCHAR) {
                    then_v = SelectiveGatherStoreRefVarcharForCase(state, then_v, cond, false,
                                                                   input);
                }
                return EvalCaseWhenVarcharLitVmOp(state, cond, &then_v, false, else_null, else_lit,
                                                  false, false, std::string(), ce.return_type);
            }
            if (then_is_lit && !else_is_lit) {
                DeviceColumn else_v = EvaluateExprOnGpu(state, input, *ce.else_expr, csite);
                if (else_v.logical_type != ce.return_type) {
                    else_v = CastColumnOnGpu(state, else_v, ce.return_type);
                }
                if (else_v.IsStoreRef() && else_v.dtype == TENZZA_DTYPE_VARCHAR) {
                    else_v = SelectiveGatherStoreRefVarcharForCase(state, else_v, cond, true,
                                                                   input);
                }
                return EvalCaseWhenVarcharLitVmOp(state, cond, &else_v, true, then_null, then_lit,
                                                  false, false, std::string(), ce.return_type);
            }
            DeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, csite);
            if (then_v.logical_type != ce.return_type) {
                then_v = CastColumnOnGpu(state, then_v, ce.return_type);
            }
            if (then_v.IsStoreRef() && then_v.dtype == TENZZA_DTYPE_VARCHAR) {
                then_v = SelectiveGatherStoreRefVarcharForCase(state, then_v, cond, false, input);
            }
            DeviceColumn else_v = EvaluateExprOnGpu(state, input, *ce.else_expr, csite);
            if (else_v.logical_type != ce.return_type) {
                else_v = CastColumnOnGpu(state, else_v, ce.return_type);
            }
            if (else_v.IsStoreRef() && else_v.dtype == TENZZA_DTYPE_VARCHAR) {
                else_v = SelectiveGatherStoreRefVarcharForCase(state, else_v, cond, true, input);
            }
            return EvalCaseWhenVmOp(state, cond, then_v, else_v, ce.return_type);
        }

        DeviceColumn acc = ce.else_expr
                                  ? EvaluateExprOnGpu(state, input, *ce.else_expr, csite)
                                  : MakeAllNullColumnOnGpu(ce.return_type, input.row_count,
                                                           state.device_id);
        if (acc.logical_type != ce.return_type) {
            acc = CastColumnOnGpu(state, acc, ce.return_type);
        }
        for (size_t rev = ce.case_checks.size(); rev > 0; --rev) {
            const BoundCaseCheck &chk = ce.case_checks[rev - 1];
            DeviceColumn cond = EvaluateExprOnGpu(state, input, *chk.when_expr, csite);
            if (cond.dtype != TENZZA_DTYPE_BOOL) {
                cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            }
            DeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, csite);
            if (then_v.logical_type != ce.return_type) {
                then_v = CastColumnOnGpu(state, then_v, ce.return_type);
            }
            if (then_v.IsStoreRef() && then_v.dtype == TENZZA_DTYPE_VARCHAR) {
                then_v = SelectiveGatherStoreRefVarcharForCase(state, then_v, cond, false, input);
            }
            acc = EvalCaseWhenVmOp(state, cond, then_v, acc, ce.return_type);
        }
        return acc;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        return EvaluateFunctionRecursiveOnGpu(state, input, expr.Cast<BoundFunctionExpression>(),
                                              DowngradeFilterSite(site));
    }
    default:
        throw NotImplementedException("Unsupported expression class in GPU evaluator: " +
                                      expr.ToString());
    }
}

} // namespace

using namespace expr_eval_detail;

DeviceColumn EvaluateExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site) {
    CheckNonBinaryCollationOrThrow(expr);
    r8_ops::ScopedActiveFilterMaskGuard active_mask_guard(input);

    if (input.row_count == 0ULL) {
        TenzzaDType out_dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(expr.return_type, out_dt)) {
            throw NotImplementedException("Unsupported expression output type: " +
                                          expr.return_type.ToString());
        }
        return AllocateDeviceColumn(expr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id);
    }

    // Trivial direct column / reference / constant shortcuts avoid unnecessary lowering overhead.
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
        expr.GetExpressionClass() == ExpressionClass::BOUND_REF ||
        expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return EvaluateExprRecursiveOnGpu(state, input, expr, site);
    }

    // Fold any pure, deterministic, zero-column-reference constant expression once on host
    // (including arithmetic constants, casts, and integral-compression wrappers over constants)
    // and materialize all `input.row_count` rows directly on GPU via Fill.
    if (state.forced_variant != "expr.e3_bytecode_vm" &&
        state.forced_variant != "expr.e4_microtile" &&
        state.forced_variant != "expr.e5_jit") {
        TenzzaDType folded_dt = TENZZA_DTYPE_I64;
        if (expr.IsFoldable() && expr.IsScalar() && !expr.IsVolatile() && !expr.HasParameter() &&
            !expr.HasSubquery() && !ContainsErrorFunction(expr) &&
            !ExprContainsColumnOrBoundRef(expr) &&
            (expr.return_type.id() == LogicalTypeId::SQLNULL ||
             TryMapLogicalTypeToBridgeDType(expr.return_type, folded_dt))) {
            Value folded_val;
            if (ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, expr, folded_val)) {
                DeviceColumn folded_col = MakeConstantColumnOnGpu(
                    folded_val, expr.return_type, input.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);
                return folded_col;
            }
        }
    }

    DeviceColumn chunked_res;
    if (TryEvalChunkedFixedExprOnGpu(state, input, expr, site, chunked_res)) {
        return chunked_res;
    }

    try {
        DeviceColumn fast_res;
        if (TryEvalViaExprProgramLowerer(state, input, expr, site, fast_res)) {
            return fast_res;
        }
        return EvaluateExprRecursiveOnGpu(state, input, expr, site);
    } catch (const FlatVarcharOverflowException &) {
        if (TryEvalChunkedFixedExprOnGpuFallback(state, input, expr, site, chunked_res)) {
            return chunked_res;
        }
        throw;
    }
}

} // namespace tenzza
} // namespace duckdb
