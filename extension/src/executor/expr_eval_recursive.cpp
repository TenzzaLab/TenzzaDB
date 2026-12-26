// SPDX-License-Identifier: Apache-2.0
// Recursive DuckDB bound expression & scalar function GPU evaluator.
// Strict -std=c++11.

#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/expr_eval_try_op.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_chunked_filter_proj.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_m6_longtail.hpp"
#include "executor/temporal_eval_extended.hpp"
#include "executor/gpu_nested_expr.hpp"

#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_text_format.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/execution/expression_executor.hpp"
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
#include <cstring>
#include <limits>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace expr_eval_detail {
bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &, const DeviceTable &, DeviceBuffer &, const uint32_t *&, uint64_t &);
DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &, const DeviceColumn &, const DeviceBuffer &, uint64_t);
DeviceColumn EvaluateLeafNodeViaDuckDBMasked(ExecRuntimeState &, const DeviceTable &, const Expression &,
                                             const std::vector<const DeviceColumn *> &, const std::vector<LogicalType> &);
DeviceColumn EvalReverseWithPerRowFallbackOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const DeviceColumn &);
bool TryEvalDynamicLikeOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &);
bool TryEvalTsDiffExtractOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &);
bool TryEvalTsDiffIntervalCmpOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundComparisonExpression &, ExprLoweringSite, DeviceColumn &);
} // namespace expr_eval_detail

namespace {

using namespace expr_eval_detail;
using dyn_dispatch::IsDynamicIntArgType;
using dyn_dispatch::TryRunDynOpOnGpu;

DeviceColumn EvaluateExprRecursiveOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const Expression &expr, ExprLoweringSite site);

TenzzaLikePatternDesc MakeSingleSegPatternDesc(const std::string &s, bool a_start, bool a_end) {
    TenzzaLikePatternDesc pd; std::memset(&pd, 0, sizeof(pd));
    pd.pattern_bytes = s.empty() ? nullptr : reinterpret_cast<const uint8_t *>(s.data());
    pd.total_pattern_bytes = static_cast<uint32_t>(s.size());
    pd.num_segments = s.empty() ? 0u : 1u;
    pd.seg_lengths[0] = static_cast<uint32_t>(s.size());
    pd.anchored_start = a_start ? 1u : 0u; pd.anchored_end = a_end ? 1u : 0u;
    return pd;
}

uint8_t TrimDynModeFromName(const std::string &n) {
    return static_cast<uint8_t>(n == "ltrim" ? TENZZA_STR_DYN_LTRIM : (n == "rtrim" ? TENZZA_STR_DYN_RTRIM : TENZZA_STR_DYN_TRIM));
}

bool TryEvalSingleLevelLoweredFnOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      size_t const_prefix_args, DeviceColumn &out_col) {
    unique_ptr<Expression> cp = fn.Copy();
    BoundFunctionExpression &synth = cp->Cast<BoundFunctionExpression>();
    DeviceTable tmp; tmp.row_count = input.row_count; tmp.device_id = state.device_id;
    tmp.has_filter_bitmask = input.has_filter_bitmask;
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) tmp.filter_bitmask = input.filter_bitmask.Share();
    tmp.columns.reserve(synth.children.size());
    for (size_t i = const_prefix_args; i < synth.children.size(); ++i) {
        if (!synth.children[i]) return false;
        const LogicalType ct = synth.children[i]->return_type;
        tmp.columns.push_back(EvaluateExprOnGpu(state, input, *synth.children[i], site));
        synth.children[i] = make_uniq<BoundReferenceExpression>(ct, static_cast<idx_t>(tmp.columns.size() - 1u));
    }
    ExprLoweringOptions opts; opts.site = site;
    for (size_t c = 0u; c < tmp.columns.size(); ++c) opts.external_input_types.push_back(tmp.columns[c].logical_type);
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(synth, opts);
    if (!lowered.ok) return false;
    if (lowered.inputs.empty() && lowered.program.num_instructions == 1u &&
        lowered.program.instructions[0].opcode == TENZZA_EOP_CONSTANT &&
        (lowered.program.instructions[0].flags & TENZZA_EXPR_INSTR_FLAG_CONST_NULL) != 0u) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
    }
    return ExecuteLoweredProgramOnGpu(state, tmp, lowered, fn.return_type, out_col);
}

bool TryEvalTransientDictStringChainOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    if (state.forced_variant == "str.s2_flat" ||
        (!state.forced_variant.empty() && state.forced_variant != "str.s4_lex_dict_lut")) return false;
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi() || fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(fn.return_type).empty()) return false;

    std::vector<TenzzaTransientDictOpDesc> rev_ops; rev_ops.reserve(8u);
    const Expression *cur = &fn;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION && rev_ops.size() < 8u) {
        const BoundFunctionExpression &cfn = cur->Cast<BoundFunctionExpression>();
        if (cfn.return_type.id() != LogicalTypeId::VARCHAR || !StringType::GetCollation(cfn.return_type).empty() ||
            cfn.children.empty() || !cfn.children[0] || cfn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(cfn.children[0]->return_type).empty()) break;
        const std::string cn = CanonicalFuncName(cfn);
        TenzzaTransientDictOpDesc d; std::memset(&d, 0, sizeof(d));
        if (cn == "upper" && cfn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_UPPER_ASCII;
        else if (cn == "lower" && cfn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_LOWER_ASCII;
        else if (cn == "trim" && cfn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_TRIM_WS;
        else if (cn == "ltrim" && cfn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_LTRIM_WS;
        else if (cn == "rtrim" && cfn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_RTRIM_WS;
        else if (cn == "substring" && (cfn.children.size() == 2u || cfn.children.size() == 3u) && cfn.children[1]) {
            bool sn = false, ln = false; int64_t sp = 1LL, sl = -1LL;
            if (!TryExtractConstInt64Value(*cfn.children[1], sn, sp) ||
                (cfn.children.size() == 3u && (!cfn.children[2] || !TryExtractConstInt64Value(*cfn.children[2], ln, sl)))) break;
            if (sn || ln) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
            if (sp < -4294967296LL || sp > 4294967295LL || (cfn.children.size() == 3u && (sl < 0LL || sl > 4294967295LL))) break;
            d.op_kind = TENZZA_TDICT_OP_SUBSTRING_UTF8; d.param0 = sp; d.param1 = (cfn.children.size() == 2u) ? -1LL : sl;
        } else if (cn == "left" && cfn.children.size() == 2u && cfn.children[1]) {
            bool ln = false; int64_t kl = 0LL;
            if (!TryExtractConstInt64Value(*cfn.children[1], ln, kl)) break;
            if (ln) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
            if (kl < 0LL) break;
            d.op_kind = TENZZA_TDICT_OP_SUBSTRING_UTF8; d.param0 = 1LL; d.param1 = kl;
        } else break;
        rev_ops.push_back(d); cur = cfn.children[0].get();
    }
    if (rev_ops.empty() || !cur) return false;

    const DeviceColumn *base = nullptr; DeviceColumn base_h; size_t slot = 0u;
    if (fused_stage_op::ResolveBoundColSlot(input, *cur, slot)) base = &input.columns[slot];
    else if (rev_ops.size() == 8u && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        base_h = EvaluateExprOnGpu(state, input, *cur, site); base = &base_h;
    } else return false;
    if (!base || base->dtype != TENZZA_DTYPE_VARCHAR ||
        (base->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF &&
         base->storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
         base->storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF)) return false;
    if (base->row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true;
    }

    std::vector<TenzzaTransientDictOpDesc> ops(rev_ops.rbegin(), rev_ops.rend());
    const TenzzaColumnView sv = base->MakeViewAllowIndexed();
    TenzzaColumnView dv; std::memset(&dv, 0, sizeof(dv)); uint8_t owns = 0u;
    const int32_t rc = sapi.expr_eval_transient_dict_string(
        &sv, ops.data(), static_cast<uint32_t>(ops.size()), site == ExprLoweringSite::GROUP_BY_KEY ? 1u : 0u,
        &dv, &owns, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
    if (rc != TENZZA_EXPR_OK) MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_transient_dict_string");

    DeviceColumn dst;
    dst.logical_type = fn.return_type; dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = dv.row_count ? dv.row_count : base->row_count;
    dst.byte_count = dv.byte_count; dst.has_nulls = dv.has_nulls != 0u; dst.device_id = state.device_id;
    dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT; dst.dict_cardinality = dv.dict_cardinality;
    dst.dict_is_canonical = dv.dict_is_canonical != 0u; dst.dict_is_sorted_lex = dv.dict_is_sorted_lex != 0u;
    auto adopt = [&](const void *dp, const void *sp_p, const DeviceBuffer &sb, uint64_t bytes) {
        return (dp == sp_p && !sb.Empty()) ? sb.Share() : DeviceBuffer::Adopt(const_cast<void *>(dp), bytes, state.device_id);
    };
    if (dv.d_data) dst.data = adopt(dv.d_data, sv.d_data, base->data, std::max<uint64_t>(16ULL, dv.byte_count));
    if (dv.d_offs) dst.offsets = adopt(dv.d_offs, sv.d_offs, base->offsets, (static_cast<uint64_t>(dv.dict_cardinality) + 1ULL) * sizeof(uint32_t));
    if (dv.d_lens && dv.dict_cardinality) dst.lengths = adopt(dv.d_lens, sv.d_lens, base->lengths, static_cast<uint64_t>(dv.dict_cardinality) * sizeof(uint32_t));
    if (dv.d_dict_valid_bits && dv.dict_cardinality) {
        dst.dict_valid_bits = adopt(dv.d_dict_valid_bits, sv.d_dict_valid_bits, base->dict_valid_bits, BitmaskWordCount(dv.dict_cardinality) * sizeof(uint64_t));
    }
    if (dv.d_dict_codes) {
        if (dv.d_dict_codes == sv.d_dict_codes && !base->dict_codes.Empty()) dst.dict_codes = base->dict_codes.Share();
        else if (owns) dst.dict_codes = DeviceBuffer::Adopt(const_cast<uint32_t *>(dv.d_dict_codes), dst.row_count * sizeof(uint32_t), state.device_id);
        else dst.borrowed_dict_codes = dv.d_dict_codes;
    }
    if (dv.d_valid_bits) {
        if (dv.d_valid_bits == sv.d_valid_bits && !base->valid_bits.Empty()) dst.valid_bits = base->valid_bits.Share();
        else if (dv.d_valid_bits != sv.d_valid_bits && owns) dst.valid_bits = DeviceBuffer::Adopt(dv.d_valid_bits, BitmaskWordCount(dst.row_count) * sizeof(uint64_t), state.device_id);
        else dst.borrowed_valid_bits = dv.d_valid_bits;
    }
    state.RecordVariant("str.s4_lex_dict_lut", "string_transient_dict"); state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst); return true;
}

DeviceColumn EvaluateBoundFunctionLeaf(ExecRuntimeState &state, const DeviceTable &input,
                                       const BoundFunctionExpression &fn, ExprLoweringSite site) {
    auto eval_ch = [&](const DeviceTable &tbl, std::vector<DeviceColumn> &cols,
                       std::vector<const DeviceColumn *> &ptrs, std::vector<LogicalType> &types) {
        cols.reserve(fn.children.size()); ptrs.reserve(fn.children.size()); types.reserve(fn.children.size());
        for (const auto &ch : fn.children) {
            cols.push_back(EvaluateExprOnGpu(state, tbl, *ch, site));
            ptrs.push_back(&cols.back()); types.push_back(ch->return_type);
        }
    };
    DeviceBuffer owned_ids; const uint32_t *ids_ptr = nullptr; uint64_t surv = input.row_count;
    if (!fn.children.empty() && ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surv) &&
        surv < input.row_count) {
        if (surv == 0ULL) return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        std::vector<uint8_t> needed(input.columns.size(), 0u); bool resolved = true;
        CollectReferencedInputCols(fn, input, needed, resolved);
        if (resolved) {
            DeviceTable compact = fused_stage_op::GatherCompactTableSubset(
                input, needed, reinterpret_cast<const int32_t *>(ids_ptr), surv, false, state.device_id, &state);
            owned_ids.Reset();
            std::vector<DeviceColumn> cols; std::vector<const DeviceColumn *> ptrs; std::vector<LogicalType> types;
            eval_ch(compact, cols, ptrs, types);
            return ScatterCompactedColumnToMaskOnGpu(
                state, EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types), input.filter_bitmask, input.row_count);
        }
    }
    owned_ids.Reset();
    std::vector<DeviceColumn> cols; std::vector<const DeviceColumn *> ptrs; std::vector<LogicalType> types;
    eval_ch(input, cols, ptrs, types);
    return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, ptrs, types);
}

DeviceColumn CoerceToBoolColumn(ExecRuntimeState &state, DeviceColumn col, uint64_t row_count) {
    if (col.logical_type.id() == LogicalTypeId::SQLNULL) return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, row_count, state.device_id);
    return (col.dtype != TENZZA_DTYPE_BOOL) ? CastColumnOnGpu(state, col, LogicalType::BOOLEAN) : std::move(col);
}

bool TryResolveExtractOp(const std::string &key, bool allow_plural, TenzzaExprOp &op_out) {
    struct E { const char *s, *p, *a; TenzzaExprOp op; };
    static const E kT[] = {
        {"year", "years", nullptr, TENZZA_EOP_EXTRACT_YEAR}, {"quarter", "quarters", nullptr, TENZZA_EOP_EXTRACT_QUARTER},
        {"month", "months", nullptr, TENZZA_EOP_EXTRACT_MONTH}, {"day", "days", "dayofmonth", TENZZA_EOP_EXTRACT_DAY},
        {"hour", "hours", nullptr, TENZZA_EOP_EXTRACT_HOUR}, {"minute", "minutes", nullptr, TENZZA_EOP_EXTRACT_MINUTE},
        {"second", "seconds", nullptr, TENZZA_EOP_EXTRACT_SECOND}, {"dow", nullptr, "dayofweek", TENZZA_EOP_EXTRACT_DOW},
        {"doy", nullptr, "dayofyear", TENZZA_EOP_EXTRACT_DOY}, {"week", "weeks", nullptr, TENZZA_EOP_EXTRACT_WEEK},
        {"epoch", nullptr, nullptr, TENZZA_EOP_EXTRACT_EPOCH}};
    for (size_t i = 0u; i < sizeof(kT) / sizeof(kT[0]); ++i) {
        if (key == kT[i].s || (kT[i].a && key == kT[i].a) || (allow_plural && kT[i].p && key == kT[i].p)) {
            op_out = kT[i].op; return true;
        }
    }
    return false;
}

bool IsSingleLevelLowerableFn(const std::string &lname) {
    static const char *const kN[] = {
        "to_timestamp", "epoch_us", "epoch_ns", "make_timestamp", "bit_count", "sqrt", "ln", "log",
        "log10", "exp", "pow", "power", "**", "^", "floor", "ceil", "trunc", "round", "sign",
        "greatest", "least", "&", "|", "xor", "#", "<<", ">>", "~"};
    for (size_t i = 0u; i < sizeof(kN) / sizeof(kN[0]); ++i) if (lname == kN[i]) return true;
    return false;
}

bool TryEvalExtractOrTruncFallbackOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const BoundFunctionExpression &fn, const std::string &lname,
                                        ExprLoweringSite site, DeviceColumn &out_col) {
    TenzzaExprOp eop = TENZZA_EOP_EXTRACT_YEAR; const Expression *earg = nullptr;
    if (fn.children.size() == 1u && TryResolveExtractOp(lname, false, eop)) earg = fn.children[0].get();
    else if ((lname == "date_part" || lname == "extract") && fn.children.size() == 2u) {
        bool un = false; std::string u;
        if (TryExtractConstString(*fn.children[0], un, u) && !un && TryResolveExtractOp(StringUtil::Lower(u), true, eop)) {
            earg = fn.children[1].get();
        }
    }
    if (earg) {
        const LogicalTypeId cid = earg->return_type.id(), rid = fn.return_type.id();
        const bool src_ok = cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
                            (cid == LogicalTypeId::TIMESTAMP_TZ && eop == TENZZA_EOP_EXTRACT_EPOCH);
        const bool dst_ok = (eop == TENZZA_EOP_EXTRACT_EPOCH)
                                ? (rid == LogicalTypeId::DOUBLE || rid == LogicalTypeId::FLOAT)
                                : (rid == LogicalTypeId::BIGINT || rid == LogicalTypeId::INTEGER);
        if (src_ok && dst_ok) {
            DeviceColumn ch = EvaluateExprOnGpu(state, input, *earg, site);
            TenzzaDType odt = TENZZA_DTYPE_I64; TryMapLogicalTypeToBridgeDType(fn.return_type, odt);
            out_col = EvalUnaryVmOp(state, eop, ch, fn.return_type, odt, 0u, static_cast<uint8_t>(ch.dtype));
            return true;
        }
    }
    if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u) {
        bool un = false; std::string u;
        if (TryExtractConstString(*fn.children[0], un, u) && !un) {
            const std::string lu = StringUtil::Lower(u);
            const LogicalTypeId cid = fn.children[1]->return_type.id(), rid = fn.return_type.id();
            if (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::DATE) {
                if ((lu == "day" || lu == "days") && cid == LogicalTypeId::TIMESTAMP && rid == LogicalTypeId::TIMESTAMP) {
                    out_col = EvalFusedDateTruncDayToTsOnGpu(state, EvaluateExprOnGpu(state, input, *fn.children[1], site), fn.return_type);
                    return true;
                }
                struct TS { const char *s, *p; TenzzaExprOp op; uint8_t rm; };
                static const TS kTr[] = {
                    {"second", "seconds", TENZZA_EOP_DATE_TRUNC_SECOND, 2u}, {"minute", "minutes", TENZZA_EOP_DATE_TRUNC_MINUTE, 2u},
                    {"hour", "hours", TENZZA_EOP_DATE_TRUNC_HOUR, 2u}, {"day", "days", TENZZA_EOP_DATE_TRUNC_DAY, 1u},
                    {"week", "weeks", TENZZA_EOP_DATE_TRUNC_WEEK, 3u}, {"month", "months", TENZZA_EOP_DATE_TRUNC_MONTH, 3u},
                    {"quarter", "quarters", TENZZA_EOP_DATE_TRUNC_QUARTER, 3u}, {"year", "years", TENZZA_EOP_DATE_TRUNC_YEAR, 3u}};
                const uint8_t rb = (rid == LogicalTypeId::DATE) ? 1u : ((rid == LogicalTypeId::TIMESTAMP) ? 2u : 0u);
                for (size_t i = 0u; rb && i < sizeof(kTr) / sizeof(kTr[0]); ++i) {
                    if ((lu == kTr[i].s || lu == kTr[i].p) && (kTr[i].rm & rb)) {
                        DeviceColumn ch = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                        out_col = EvalUnaryVmOp(state, kTr[i].op, ch, fn.return_type,
                                                rid == LogicalTypeId::DATE ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64,
                                                0u, static_cast<uint8_t>(ch.dtype));
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool TryEvalNumericArithOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundFunctionExpression &fn, const std::string &lname,
                              ExprLoweringSite site, DeviceColumn &out_col) {
    TenzzaDType odt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(fn.return_type, odt)) return false;
    auto is_idt = [](TenzzaDType dt) { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64) || (dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64); };
    auto is_n64 = [&](TenzzaDType dt) { return is_idt(dt) || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64; };
    auto is_pnum = [](const LogicalType &t) {
        return (t.IsIntegral() && t.id() != LogicalTypeId::UHUGEINT) || t.id() == LogicalTypeId::FLOAT || t.id() == LogicalTypeId::DOUBLE;
    };

    if (fn.children.size() == 1u && fn.children[0] && (lname == "-" || lname == "abs") &&
        (is_pnum(fn.return_type) || fn.return_type.id() == LogicalTypeId::DECIMAL) &&
        (is_n64(odt) || odt == TENZZA_DTYPE_I128) && (lname != "-" || !(odt >= TENZZA_DTYPE_U8 && odt <= TENZZA_DTYPE_U64))) {
        DeviceColumn ch = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        if (ch.logical_type.id() == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
        }
        if (ch.dtype == odt && ch.logical_type.id() == fn.return_type.id()) {
            const bool is_d = fn.return_type.id() == LogicalTypeId::DECIMAL;
            out_col = EvalUnaryVmOp(state, lname == "-" ? TENZZA_EOP_NEG : TENZZA_EOP_ABS, ch, fn.return_type, odt,
                                    IsSignedIntOrDecimalType(fn.return_type) ? TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW : 0u,
                                    is_d ? DecimalType::GetWidth(fn.return_type) : 0u,
                                    is_d ? DecimalType::GetScale(fn.return_type) : 0ULL);
            return true;
        }
    }
    if (fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        const bool is_dec = fn.return_type.id() == LogicalTypeId::DECIMAL;
        if (!((is_dec || is_pnum(fn.return_type)) &&
              (lname == "+" || lname == "-" || lname == "*" || lname == "/" || lname == "//" ||
               (!is_dec && (lname == "%" || lname == "mod"))))) return false;
        DeviceColumn l = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn r = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        if (l.logical_type.id() == LogicalTypeId::SQLNULL || r.logical_type.id() == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
        }
        if (is_dec) {
            const uint8_t dw = DecimalType::GetWidth(fn.return_type), ds = DecimalType::GetScale(fn.return_type);
            const bool i128 = dw > 18u; int64_t dsh = 0LL; bool ok = false;
            TenzzaExprOp op = i128 ? TENZZA_EOP_DECIMAL128_ADD : TENZZA_EOP_DECIMAL_ADD;
            if (l.logical_type.id() == LogicalTypeId::DECIMAL && r.logical_type.id() == LogicalTypeId::DECIMAL) {
                const uint8_t ls = DecimalType::GetScale(l.logical_type), rs = DecimalType::GetScale(r.logical_type);
                if (lname == "+" && ls == ds && rs == ds) ok = true;
                else if (lname == "-" && ls == ds && rs == ds) { op = i128 ? TENZZA_EOP_DECIMAL128_SUB : TENZZA_EOP_DECIMAL_SUBTRACT; ok = true; }
                else if (lname == "*" && static_cast<uint32_t>(ls) + rs == ds) { op = i128 ? TENZZA_EOP_DECIMAL128_MUL : TENZZA_EOP_DECIMAL_MULTIPLY; ok = true; }
                else if (lname == "/" || lname == "//") { op = i128 ? TENZZA_EOP_DECIMAL128_DIV : TENZZA_EOP_DECIMAL_DIV; dsh = static_cast<int64_t>(ds) + rs - ls; ok = true; }
            }
            auto sd = [](TenzzaDType dt) { return dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I16; };
            if (ok && ((i128 && odt == TENZZA_DTYPE_I128 && (l.dtype == TENZZA_DTYPE_I64 || l.dtype == TENZZA_DTYPE_I128) && (r.dtype == TENZZA_DTYPE_I64 || r.dtype == TENZZA_DTYPE_I128)) ||
                       (!i128 && sd(odt) && sd(l.dtype) && sd(r.dtype)))) {
                if (!i128 && l.dtype != TENZZA_DTYPE_I64) l = EvalUnaryVmOp(state, TENZZA_EOP_CAST, l, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0u, static_cast<uint8_t>(l.dtype));
                if (!i128 && r.dtype != TENZZA_DTYPE_I64) r = EvalUnaryVmOp(state, TENZZA_EOP_CAST, r, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0u, static_cast<uint8_t>(r.dtype));
                const TenzzaDType cdt = i128 ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_I64;
                DeviceColumn calc = EvalBinaryVmOp(state, op, l, r, cdt == odt ? fn.return_type : LogicalType::DECIMAL(18, ds),
                                                   cdt, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, dw, ds, dsh);
                out_col = (cdt != odt) ? EvalUnaryVmOp(state, TENZZA_EOP_CAST, calc, fn.return_type, odt, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, TENZZA_DTYPE_I64) : std::move(calc);
                return true;
            }
        } else if (is_pnum(l.logical_type) && is_pnum(r.logical_type)) {
            TenzzaExprOp op = TENZZA_EOP_ADD; bool chk = false, ok = false;
            if (lname == "+" || lname == "-" || lname == "*") {
                op = lname == "+" ? TENZZA_EOP_ADD : (lname == "-" ? TENZZA_EOP_SUBTRACT : TENZZA_EOP_MULTIPLY);
                chk = IsAnyIntOrDecimalType(fn.return_type);
                ok = l.dtype == odt && r.dtype == odt && (is_n64(odt) || odt == TENZZA_DTYPE_I128);
            } else if (lname == "/") { op = TENZZA_EOP_DIVIDE; ok = is_n64(l.dtype) && is_n64(r.dtype) && is_n64(odt); }
            else if (lname == "//") {
                if (l.dtype == odt && r.dtype == odt && (odt == TENZZA_DTYPE_F32 || odt == TENZZA_DTYPE_F64)) {
                    DeviceColumn c0 = MakeConstantColumnOnGpu(odt == TENZZA_DTYPE_F32 ? Value::FLOAT(0.0f) : Value::DOUBLE(0.0), fn.return_type, l.row_count, state.device_id);
                    out_col = EvalCaseWhenVmOp(state, EvalBinaryVmOp(state, TENZZA_EOP_EQUAL, r, c0, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                                               MakeAllNullColumnOnGpu(fn.return_type, l.row_count, state.device_id),
                                               EvalBinaryVmOp(state, TENZZA_EOP_DIVIDE, l, r, fn.return_type, odt), fn.return_type);
                    return true;
                }
                op = TENZZA_EOP_INT_DIV; chk = IsSignedIntOrDecimalType(fn.return_type); ok = l.dtype == odt && r.dtype == odt && is_idt(odt);
            } else { op = TENZZA_EOP_MOD; ok = l.dtype == odt && r.dtype == odt && (is_idt(odt) || odt == TENZZA_DTYPE_F32 || odt == TENZZA_DTYPE_F64); }
            if (ok) { out_col = EvalBinaryVmOp(state, op, l, r, fn.return_type, odt, chk ? TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW : 0u); return true; }
        }
    }
    return false;
}


bool TryExtractListOrArrayElementOnGpu(ExecRuntimeState &state, const DeviceColumn &col,
                                       int64_t idx_1based, bool idx_is_null,
                                       const LogicalType &elem_type,
                                       const DeviceColumn *parent_null_opt, DeviceColumn &out_col) {
    const LogicalTypeId cid = col.logical_type.id();
    if (cid != LogicalTypeId::ARRAY && cid != LogicalTypeId::LIST) return false;
    const LogicalType &col_elem_t =
        (cid == LogicalTypeId::ARRAY) ? ArrayType::GetChildType(col.logical_type)
                                      : ListType::GetChildType(col.logical_type);
    if (col_elem_t.IsNested() || col_elem_t != elem_type) return false;
    const uint64_t rows = col.row_count;
    const int32_t dev = state.device_id;
    if (rows == 0ULL) {
        TenzzaDType edt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(elem_type, edt)) return false;
        out_col = AllocateDeviceColumn(elem_type, edt, 0ULL, 0ULL, true, dev);
        return true;
    }
    if (idx_is_null || idx_1based == 0LL || idx_1based == std::numeric_limits<int64_t>::min()) {
        out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev);
        return true;
    }
    const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    const bool has_pnull = col.has_nulls && col.ValidBitsPtr() != nullptr;
    DeviceColumn local_pnull;
    const DeviceColumn *pnull = nullptr;
    if (has_pnull) {
        if (parent_null_opt != nullptr) {
            pnull = parent_null_opt;
        } else {
            local_pnull = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            pnull = &local_pnull;
        }
    }

    if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        if (cid != LogicalTypeId::ARRAY) return false;
        const uint64_t dim = static_cast<uint64_t>(ArrayType::GetSize(col.logical_type));
        if (dim == 0ULL) return false;
        const uint64_t abs_k = static_cast<uint64_t>(idx_1based > 0LL ? idx_1based : -idx_1based);
        if (abs_k > dim) {
            out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev);
            return true;
        }
        const int64_t idx0 = (idx_1based > 0LL) ? (idx_1based - 1LL) : (static_cast<int64_t>(dim) + idx_1based);
        if (rows > max_i32 / dim) return false;
        const uint64_t elem_bytes = DTypeElementBytes(col.fixed_vec_elem_dtype);
        if (elem_bytes == 0ULL || col.data.Empty() || col.data.SizeBytes() < rows * dim * elem_bytes) return false;
        DeviceColumn flat_view;
        flat_view.logical_type = elem_type;
        flat_view.dtype = col.fixed_vec_elem_dtype;
        flat_view.row_count = rows * dim;
        flat_view.device_id = dev;
        flat_view.storage_kind = TENZZA_STORAGE_FLAT;
        flat_view.data = col.data.Share();
        if (!col.nested_children.empty() && col.nested_children[0].has_nulls &&
            col.nested_children[0].ValidBitsPtr() != nullptr &&
            col.nested_children[0].row_count == rows * dim) {
            flat_view.has_nulls = true;
            flat_view.valid_bits = col.nested_children[0].valid_bits.Share();
            flat_view.borrowed_valid_bits = col.nested_children[0].borrowed_valid_bits;
        }
        DeviceColumn arange_col;
        arange_col.logical_type = LogicalType::INTEGER;
        arange_col.dtype = TENZZA_DTYPE_I32;
        arange_col.row_count = rows;
        arange_col.has_nulls = false;
        arange_col.device_id = dev;
        arange_col.storage_kind = TENZZA_STORAGE_FLAT;
        arange_col.data = MakeArangeI32OnGpu(0LL, rows, dev);
        DeviceColumn idx_col;
        if (pnull != nullptr) {
            fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I32);
            const uint8_t r0 = b.Col(0u, 0u, TENZZA_DTYPE_I32);
            const uint8_t r1 = b.Col(1u, 1u, TENZZA_DTYPE_BOOL);
            const uint8_t r2 = b.ConstI64(2u, TENZZA_DTYPE_I32, static_cast<int64_t>(dim));
            const uint8_t r3 = b.Emit(TENZZA_EOP_MULTIPLY, 3u, r0, r2, 0u, TENZZA_DTYPE_I32);
            const uint8_t r4 = b.ConstI64(4u, TENZZA_DTYPE_I32, idx0);
            const uint8_t r5 = b.Emit(TENZZA_EOP_ADD, 5u, r3, r4, 0u, TENZZA_DTYPE_I32);
            const uint8_t r6 = b.ConstI64(6u, TENZZA_DTYPE_I32, -1LL);
            b.Emit(TENZZA_EOP_CASE_WHEN, 7u, r1, r6, r5, TENZZA_DTYPE_I32);
            idx_col = RunCompiledProgramOnGpu(state, b.prog, {&arange_col, pnull}, LogicalType::INTEGER);
        } else {
            fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I32);
            const uint8_t r0 = b.Col(0u, 0u, TENZZA_DTYPE_I32);
            const uint8_t r1 = b.ConstI64(1u, TENZZA_DTYPE_I32, static_cast<int64_t>(dim));
            const uint8_t r2 = b.Emit(TENZZA_EOP_MULTIPLY, 2u, r0, r1, 0u, TENZZA_DTYPE_I32);
            const uint8_t r3 = b.ConstI64(3u, TENZZA_DTYPE_I32, idx0);
            b.Emit(TENZZA_EOP_ADD, 4u, r2, r3, 0u, TENZZA_DTYPE_I32);
            idx_col = RunCompiledProgramOnGpu(state, b.prog, {&arange_col}, LogicalType::INTEGER);
        }
        out_col = GatherColumn(flat_view, idx_col.data.As<int32_t>(), rows, true, dev);
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    if (col.storage_kind == TENZZA_STORAGE_NESTED_LIST) {
        if (col.nested_children.empty()) {
            out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev);
            return true;
        }
        const DeviceColumn &child = col.nested_children[0];
        if (child.row_count == 0ULL) {
            out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev);
            return true;
        }
        const uint64_t abs_k = static_cast<uint64_t>(idx_1based > 0LL ? idx_1based : -idx_1based);
        if (abs_k > child.row_count) {
            out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev);
            return true;
        }
        if (child.row_count > max_i32 || col.offsets.Empty() ||
            col.offsets.SizeBytes() < (rows + 1ULL) * sizeof(uint32_t)) {
            return false;
        }
        std::shared_ptr<DeviceBuffer> offs_owner(new DeviceBuffer(col.offsets.Share()));
        DeviceColumn offs_start;
        offs_start.logical_type = LogicalType::INTEGER;
        offs_start.dtype = TENZZA_DTYPE_I32;
        offs_start.row_count = rows;
        offs_start.has_nulls = false;
        offs_start.device_id = dev;
        offs_start.storage_kind = TENZZA_STORAGE_FLAT;
        offs_start.data = DeviceBuffer::Borrow(offs_owner->As<uint32_t>(), rows * sizeof(uint32_t), dev, offs_owner);

        DeviceColumn offs_end;
        offs_end.logical_type = LogicalType::INTEGER;
        offs_end.dtype = TENZZA_DTYPE_I32;
        offs_end.row_count = rows;
        offs_end.has_nulls = false;
        offs_end.device_id = dev;
        offs_end.storage_kind = TENZZA_STORAGE_FLAT;
        offs_end.data = DeviceBuffer::Borrow(offs_owner->As<uint32_t>() + 1u, rows * sizeof(uint32_t), dev, offs_owner);

        const uint8_t n_in = (pnull != nullptr) ? 3u : 2u;
        fused_stage_op::ExprProgBuilder b(n_in, TENZZA_DTYPE_I32);
        const uint8_t r_st = b.Col(0u, 0u, TENZZA_DTYPE_I32);
        const uint8_t r_en = b.Col(1u, 1u, TENZZA_DTYPE_I32);
        const uint8_t r_len = b.Emit(TENZZA_EOP_SUBTRACT, 2u, r_en, r_st, 0u, TENZZA_DTYPE_I32);
        const uint8_t r_ak = b.ConstI64(3u, TENZZA_DTYPE_I32, static_cast<int64_t>(abs_k));
        const uint8_t r_ib = b.Emit(TENZZA_EOP_LESS_THAN_OR_EQUAL, 4u, r_ak, r_len, 0u, TENZZA_DTYPE_BOOL);
        const uint8_t r_off = b.ConstI64(5u, TENZZA_DTYPE_I32, idx_1based > 0LL ? (idx_1based - 1LL) : idx_1based);
        const uint8_t r_tgt = b.Emit(TENZZA_EOP_ADD, 6u, idx_1based > 0LL ? r_st : r_en, r_off, 0u, TENZZA_DTYPE_I32);
        const uint8_t r_neg1 = b.ConstI64(7u, TENZZA_DTYPE_I32, -1LL);
        const uint8_t r_sel = b.Emit(TENZZA_EOP_CASE_WHEN, 8u, r_ib, r_tgt, r_neg1, TENZZA_DTYPE_I32);
        std::vector<const DeviceColumn *> ins = {&offs_start, &offs_end};
        if (pnull != nullptr) {
            const uint8_t r_pn = b.Col(9u, 2u, TENZZA_DTYPE_BOOL);
            b.Emit(TENZZA_EOP_CASE_WHEN, 10u, r_pn, r_neg1, r_sel, TENZZA_DTYPE_I32);
            ins.push_back(pnull);
        }
        DeviceColumn idx_col = RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::INTEGER);
        out_col = GatherColumn(child, idx_col.data.As<int32_t>(), rows, true, dev);
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    return false;
}

bool TryEvalListOrArrayExtractOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundFunctionExpression &fn, const std::string &lname,
                                    ExprLoweringSite site, DeviceColumn &out_col) {
    if ((lname != "array_extract" && lname != "list_extract") || fn.children.size() != 2u ||
        !fn.children[0] || !fn.children[1]) {
        return false;
    }
    const Expression *src_expr = plan::detail::UnwrapFixedArrayArg(*fn.children[0]);
    if (src_expr == nullptr) src_expr = fn.children[0].get();
    const LogicalType &arg_t = src_expr->return_type;
    LogicalType elem_t;
    if (arg_t.id() == LogicalTypeId::ARRAY) {
        if (ArrayType::GetSize(arg_t) == 0u) return false;
        elem_t = ArrayType::GetChildType(arg_t);
    } else if (arg_t.id() == LogicalTypeId::LIST) {
        elem_t = ListType::GetChildType(arg_t);
    } else {
        return false;
    }
    if (elem_t.IsNested() || fn.return_type != elem_t) return false;
    bool idx_null = false;
    int64_t idx_val = 0LL;
    if (fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) {
        idx_null = true;
    } else if (!TryExtractConstInt64Value(*fn.children[1], idx_null, idx_val)) {
        return false;
    }
    if (src_expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &lv = src_expr->Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(lv) == "list_value") {
            const int64_t n = static_cast<int64_t>(lv.children.size());
            const int64_t pos = idx_null ? -1LL : (idx_val > 0LL ? (idx_val - 1LL) : (idx_val < 0LL ? (n + idx_val) : -1LL));
            if (pos < 0LL || pos >= n || !lv.children[static_cast<size_t>(pos)]) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
            }
            out_col = EvaluateExprOnGpu(state, input, *lv.children[static_cast<size_t>(pos)], site);
            if (out_col.logical_type != fn.return_type) out_col = CastColumnOnGpu(state, out_col, fn.return_type);
            return true;
        }
    }
    DeviceColumn col = EvaluateExprOnGpu(state, input, *src_expr, site);
    return TryExtractListOrArrayElementOnGpu(state, col, idx_val, idx_null, elem_t, nullptr, out_col);
}

bool TryCastFixedArrayToListOnGpu(ExecRuntimeState &state, const DeviceColumn &arr,
                                  const LogicalType &dst, DeviceColumn &out_col) {
    if (arr.logical_type.id() != LogicalTypeId::ARRAY || dst.id() != LogicalTypeId::LIST) return false;
    const uint64_t dim = static_cast<uint64_t>(ArrayType::GetSize(arr.logical_type));
    const LogicalType &elem_t = ArrayType::GetChildType(arr.logical_type);
    if (dim == 0ULL || elem_t.IsNested() || elem_t != ListType::GetChildType(dst)) return false;
    const uint64_t rows = arr.row_count;
    const int32_t dev = state.device_id;
    if (arr.storage_kind == TENZZA_STORAGE_NESTED_LIST) {
        DeviceColumn res = ShareColumn(arr);
        res.logical_type = dst;
        res.dtype = TENZZA_DTYPE_LIST;
        res.nested_schema_hash = ComputeNestedSchemaHash(dst);
        out_col = std::move(res);
        return true;
    }
    if (arr.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        if (rows > max_i32 / dim) return false;
        const uint64_t elem_bytes = DTypeElementBytes(arr.fixed_vec_elem_dtype);
        if (rows > 0ULL && (elem_bytes == 0ULL || arr.data.Empty() || arr.data.SizeBytes() < rows * dim * elem_bytes)) {
            return false;
        }
        DeviceColumn res;
        res.logical_type = dst;
        res.dtype = TENZZA_DTYPE_LIST;
        res.row_count = rows;
        res.has_nulls = arr.has_nulls;
        res.device_id = dev;
        res.storage_kind = TENZZA_STORAGE_NESTED_LIST;
        res.nested_schema_hash = ComputeNestedSchemaHash(dst);
        if (arr.has_nulls) {
            res.valid_bits = arr.valid_bits.Share();
            res.borrowed_valid_bits = arr.borrowed_valid_bits;
        }
        if (rows == 0ULL) {
            res.offsets.Allocate(sizeof(uint32_t), dev);
            res.offsets.Memset(0, sizeof(uint32_t));
            res.nested_children.push_back(AllocateDeviceColumn(elem_t, arr.fixed_vec_elem_dtype, 0ULL, 0ULL, true, dev));
            out_col = std::move(res);
            return true;
        }
        DeviceColumn arange_col;
        arange_col.logical_type = LogicalType::INTEGER;
        arange_col.dtype = TENZZA_DTYPE_I32;
        arange_col.row_count = rows + 1ULL;
        arange_col.has_nulls = false;
        arange_col.device_id = dev;
        arange_col.storage_kind = TENZZA_STORAGE_FLAT;
        arange_col.data = MakeArangeI32OnGpu(0LL, rows + 1ULL, dev);
        fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I32);
        const uint8_t r0 = b.Col(0u, 0u, TENZZA_DTYPE_I32);
        const uint8_t r1 = b.ConstI64(1u, TENZZA_DTYPE_I32, static_cast<int64_t>(dim));
        b.Emit(TENZZA_EOP_MULTIPLY, 2u, r0, r1, 0u, TENZZA_DTYPE_I32);
        DeviceColumn offs_i32 = RunCompiledProgramOnGpu(state, b.prog, {&arange_col}, LogicalType::INTEGER);
        res.offsets = std::move(offs_i32.data);

        DeviceColumn child;
        child.logical_type = elem_t;
        child.dtype = arr.fixed_vec_elem_dtype;
        child.row_count = rows * dim;
        child.device_id = dev;
        child.storage_kind = TENZZA_STORAGE_FLAT;
        child.data = arr.data.Share();
        if (!arr.nested_children.empty() && arr.nested_children[0].has_nulls &&
            arr.nested_children[0].ValidBitsPtr() != nullptr &&
            arr.nested_children[0].row_count == rows * dim) {
            child.has_nulls = true;
            child.valid_bits = arr.nested_children[0].valid_bits.Share();
            child.borrowed_valid_bits = arr.nested_children[0].borrowed_valid_bits;
        }
        res.nested_children.push_back(std::move(child));
        out_col = std::move(res);
        return true;
    }
    return false;
}

bool TryCastFixedArrayToVarcharOnGpu(ExecRuntimeState &state, const DeviceColumn &arr,
                                     const LogicalType &target_type, DeviceColumn &out_col) {
    if (arr.logical_type.id() != LogicalTypeId::ARRAY || target_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    const uint64_t dim = static_cast<uint64_t>(ArrayType::GetSize(arr.logical_type));
    const LogicalType &elem_t = ArrayType::GetChildType(arr.logical_type);
    if (dim < 1ULL || dim > 16ULL || elem_t.IsNested() ||
        elem_t.id() == LogicalTypeId::VARCHAR || elem_t.id() == LogicalTypeId::BLOB ||
        elem_t.id() == LogicalTypeId::INTERVAL ||
        !plan::detail::IsNativeGpuCastPair(elem_t, target_type)) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || !sapi.string_concat) return false;
    const int32_t dev = state.device_id;
    if (arr.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, dev);
        return true;
    }
    const bool has_pnull = arr.has_nulls && arr.ValidBitsPtr() != nullptr;
    DeviceColumn parent_null;
    if (has_pnull) {
        parent_null = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, arr, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    std::vector<DeviceColumn> elem_strs;
    elem_strs.reserve(static_cast<size_t>(dim));
    for (uint64_t j = 0ULL; j < dim; ++j) {
        DeviceColumn elem;
        if (!TryExtractListOrArrayElementOnGpu(state, arr, static_cast<int64_t>(j + 1ULL), false, elem_t,
                                               has_pnull ? &parent_null : nullptr, elem)) {
            return false;
        }
        DeviceColumn estr;
        if (!TryFormatTextOnGpu(state, elem, LogicalType::VARCHAR, estr)) return false;
        if (estr.IsIndexedStoreRef() || estr.IsTransientDict()) EnsureFlatOnGpu(estr, dev);
        if (estr.has_nulls || estr.IsStoreRef()) {
            DeviceColumn en = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, estr, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            estr = EvalCaseWhenVarcharLitVmOp(state, en, &estr, true, false, "NULL",
                                              false, false, std::string(), LogicalType::VARCHAR);
        }
        elem_strs.push_back(std::move(estr));
    }
    DeviceColumn inner;
    if (dim == 1ULL) {
        inner = std::move(elem_strs[0]);
    } else {
        std::vector<TenzzaColumnView> ivs;
        ivs.reserve(elem_strs.size());
        for (size_t j = 0u; j < elem_strs.size(); ++j) ivs.push_back(elem_strs[j].MakeView());
        fused_stage_op::ScopedRawViewGuard irg(dev);
        const int32_t irc = sapi.string_concat(ivs.data(), static_cast<uint32_t>(ivs.size()), 2u,
                                               ", ", 2u, 0u, &irg.view, dev);
        if (irc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: array cast output exceeds 32-bit offset limit");
        }
        if (irc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(irc, "tenzza_string_concat(array_inner)");
        inner = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(irg, LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, dev);
        state.RecordKernelLaunch(1ULL);
    }
    DeviceColumn lb = MakeConstantColumnOnGpu(Value("["), LogicalType::VARCHAR, 1ULL, dev);
    DeviceColumn rb = MakeConstantColumnOnGpu(Value("]"), LogicalType::VARCHAR, 1ULL, dev);
    TenzzaColumnView wvs[3] = {lb.MakeView(), inner.MakeView(), rb.MakeView()};
    fused_stage_op::ScopedRawViewGuard wrg(dev);
    const int32_t wrc = sapi.string_concat(wvs, 3u, 0u, nullptr, 0u, 0u, &wrg.view, dev);
    if (wrc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: array cast output exceeds 32-bit offset limit");
    }
    if (wrc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(wrc, "tenzza_string_concat(array_wrap)");
    DeviceColumn wrapped = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(wrg, target_type, TENZZA_DTYPE_VARCHAR, dev);
    state.RecordVariant("str.concat", "string_concat");
    state.RecordKernelLaunch(1ULL);
    if (has_pnull) {
        wrapped = EvalCaseWhenVarcharLitVmOp(state, parent_null, &wrapped, true, true, std::string(),
                                             false, false, std::string(), target_type);
    }
    out_col = std::move(wrapped);
    return true;
}

DeviceColumn UnpackIntervalMicrosOnGpu(ExecRuntimeState &state, const DeviceColumn &iv_in) {
    DeviceColumn iv = ShareColumn(iv_in);
    EnsureFlatOnGpu(iv, state.device_id);
    const uint64_t n = iv.row_count;
    if (n == 0ULL) return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
    DeviceColumn flat_i64;
    flat_i64.logical_type = LogicalType::BIGINT;
    flat_i64.dtype = TENZZA_DTYPE_I64;
    flat_i64.row_count = n * 2ULL;
    flat_i64.byte_count = n * 2ULL * sizeof(int64_t);
    flat_i64.device_id = state.device_id;
    flat_i64.data = iv.data.Share();
    DeviceColumn arange = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, state.device_id);
    arange.data = MakeArangeI32OnGpu(0LL, n, state.device_id);
    DeviceColumn c2 = MakeConstantColumnOnGpu(Value::INTEGER(2), LogicalType::INTEGER, n, state.device_id);
    DeviceColumn even_ids = EvalBinaryVmOp(state, TENZZA_EOP_MULTIPLY, arange, c2, LogicalType::INTEGER, TENZZA_DTYPE_I32);
    DeviceColumn lo_col = GatherColumn(flat_i64, even_ids.data.As<int32_t>(), n, false, state.device_id);
    if (iv.has_nulls && !iv.valid_bits.Empty()) {
        lo_col.has_nulls = true;
        lo_col.valid_bits = iv.valid_bits.Share();
    }
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
    b.Col(0, 0, TENZZA_DTYPE_I64);
    b.ConstI64(1, TENZZA_DTYPE_I64, std::numeric_limits<int64_t>::min());
    b.Emit(TENZZA_EOP_BIT_XOR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
    return RunCompiledProgramOnGpu(state, b.prog, {&lo_col}, LogicalType::BIGINT);
}

std::string NormalizeTimeTzUnit(const std::string &raw) {
    const std::string lu = StringUtil::Lower(raw);
    if (lu == "hours") return "hour";
    if (lu == "minutes") return "minute";
    if (lu == "seconds") return "second";
    if (lu == "msecs" || lu == "msec") return "millisecond";
    if (lu == "usecs" || lu == "usec") return "microsecond";
    return lu;
}

bool TryEvalTimeTzOrTstzUnitOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const BoundFunctionExpression &fn, const std::string &lname,
                                  ExprLoweringSite site, DeviceColumn &out_col) {
    if (fn.return_type.IsNested()) return false;
    std::string unit;
    const Expression *src_e = nullptr;
    if (fn.children.size() == 1u && fn.children[0]) {
        unit = NormalizeTimeTzUnit(lname);
        src_e = fn.children[0].get();
    } else if ((lname == "extract" || lname == "date_part" || lname == "datepart") &&
               fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
               fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool un = false; std::string us;
        if (!TryExtractConstString(*fn.children[0], un, us)) return false;
        if (un) {
            if (fn.children[1]->return_type.id() == LogicalTypeId::TIME_TZ) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            return false;
        }
        unit = NormalizeTimeTzUnit(us);
        src_e = fn.children[1].get();
    } else {
        return false;
    }
    const LogicalTypeId sid = src_e->return_type.id();
    if (sid == LogicalTypeId::TIMESTAMP_TZ &&
        (unit == "timezone" || unit == "timezone_hour" || unit == "timezone_minute")) {
        if (input.has_filter_bitmask && !input.filter_bitmask.Empty() && input.row_count > 0ULL) {
            DeviceBuffer owned_ids; const uint32_t *ids_ptr = nullptr; uint64_t surv = input.row_count;
            if (ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surv) && surv < input.row_count) {
                if (surv == 0ULL) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
                DeviceTable sub; sub.row_count = surv; sub.device_id = state.device_id; sub.bindings = input.bindings;
                sub.columns.reserve(input.columns.size());
                for (size_t ci = 0u; ci < input.columns.size(); ++ci) {
                    sub.columns.push_back(GatherColumn(input.columns[ci], reinterpret_cast<const int32_t *>(ids_ptr), surv, false, state.device_id));
                }
                state.RecordKernelLaunch(1ULL); owned_ids.Reset();
                DeviceColumn sub_out;
                if (!TryEvalTimeTzOrTstzUnitOnGpu(state, sub, fn, lname, site, sub_out)) return false;
                out_col = ScatterCompactedColumnToMaskOnGpu(state, sub_out, input.filter_bitmask, input.row_count);
                return true;
            }
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *src_e, site);
        const int64_t kMaxInf = std::numeric_limits<int64_t>::max();
        const int64_t kMinInf = -std::numeric_limits<int64_t>::max();
        const int64_t kShiftUs = 3LL * 86400000000LL;
        DeviceColumn safe_src;
        {
            fused_stage_op::ExprProgBuilder sb(1u, TENZZA_DTYPE_I64);
            sb.Col(0, 0, TENZZA_DTYPE_I64);
            sb.ConstI64(1, TENZZA_DTYPE_I64, kMaxInf);
            sb.ConstI64(2, TENZZA_DTYPE_I64, kMinInf);
            sb.Emit(TENZZA_EOP_EQUAL, 3, 0, 1, 0, TENZZA_DTYPE_BOOL);
            sb.Emit(TENZZA_EOP_EQUAL, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
            sb.Emit(TENZZA_EOP_OR, 5, 3, 4, 0, TENZZA_DTYPE_BOOL);
            sb.ConstI64(6, TENZZA_DTYPE_I64, 0LL);
            sb.Emit(TENZZA_EOP_CASE_WHEN, 7, 5, 6, 0, TENZZA_DTYPE_I64);
            sb.ConstI64(8, TENZZA_DTYPE_I64, kMaxInf - kShiftUs);
            sb.ConstI64(9, TENZZA_DTYPE_I64, kMinInf + kShiftUs);
            sb.ConstI64(10, TENZZA_DTYPE_I64, kShiftUs);
            sb.Emit(TENZZA_EOP_GREATER_THAN, 11, 7, 8, 0, TENZZA_DTYPE_BOOL);
            sb.Emit(TENZZA_EOP_SUBTRACT, 12, 7, 10, 0, TENZZA_DTYPE_I64);
            sb.Emit(TENZZA_EOP_CASE_WHEN, 13, 11, 12, 7, TENZZA_DTYPE_I64);
            sb.Emit(TENZZA_EOP_LESS_THAN, 14, 13, 9, 0, TENZZA_DTYPE_BOOL);
            sb.Emit(TENZZA_EOP_ADD, 15, 13, 10, 0, TENZZA_DTYPE_I64);
            sb.Emit(TENZZA_EOP_CASE_WHEN, 16, 14, 15, 13, TENZZA_DTYPE_I64);
            safe_src = RunCompiledProgramOnGpu(state, sb.prog, {&src}, LogicalType::TIMESTAMP_TZ);
        }
        DeviceColumn local_ts;
        if (!dyn_dispatch::TryEvalExtendedCastOnGpu(state, input, safe_src, LogicalType::TIMESTAMP, false, local_ts)) {
            return false;
        }
        fused_stage_op::ExprProgBuilder b(3u, TENZZA_DTYPE_I64);
        b.Col(0, 0, TENZZA_DTYPE_I64);
        b.Col(1, 1, TENZZA_DTYPE_I64);
        b.Col(2, 2, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, kMaxInf);
        b.ConstI64(4, TENZZA_DTYPE_I64, kMinInf);
        b.Emit(TENZZA_EOP_EQUAL, 5, 0, 3, 0, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_EQUAL, 6, 0, 4, 0, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_OR, 7, 5, 6, 0, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_SUBTRACT, 8, 2, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(9, TENZZA_DTYPE_I64, 1000000LL);
        b.Emit(TENZZA_EOP_DIVIDE, 10, 8, 9, 0, TENZZA_DTYPE_I64);
        uint8_t val_reg = 10u;
        if (unit == "timezone_hour") {
            b.ConstI64(11, TENZZA_DTYPE_I64, 3600LL);
            b.Emit(TENZZA_EOP_DIVIDE, 12, 10, 11, 0, TENZZA_DTYPE_I64);
            val_reg = 12u;
        } else if (unit == "timezone_minute") {
            b.ConstI64(11, TENZZA_DTYPE_I64, 3600LL);
            b.Emit(TENZZA_EOP_MOD, 12, 10, 11, 0, TENZZA_DTYPE_I64);
            b.ConstI64(13, TENZZA_DTYPE_I64, 60LL);
            b.Emit(TENZZA_EOP_DIVIDE, 14, 12, 13, 0, TENZZA_DTYPE_I64);
            val_reg = 14u;
        }
        const uint8_t nreg = static_cast<uint8_t>(val_reg + 1u);
        const uint8_t oreg = static_cast<uint8_t>(val_reg + 2u);
        b.ConstI64(nreg, TENZZA_DTYPE_I64, 0LL, TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
        b.Emit(TENZZA_EOP_CASE_WHEN, oreg, 7, nreg, val_reg, TENZZA_DTYPE_I64);
        DeviceColumn res = RunCompiledProgramOnGpu(state, b.prog, {&src, &safe_src, &local_ts}, LogicalType::BIGINT);
        out_col = (fn.return_type == LogicalType::BIGINT) ? std::move(res) : CastColumnOnGpu(state, res, fn.return_type);
        return true;
    }
    if (sid != LogicalTypeId::TIME_TZ) return false;
    const bool is_tz = (unit == "timezone" || unit == "timezone_hour" || unit == "timezone_minute");
    const bool is_time = (unit == "hour" || unit == "minute" || unit == "second" ||
                          unit == "millisecond" || unit == "milliseconds" ||
                          unit == "microsecond" || unit == "microseconds" || unit == "epoch");
    if (!is_tz && !is_time) return false;
    DeviceColumn src = EvaluateExprOnGpu(state, input, *src_e, site);
    if (unit == "epoch") {
        fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_F64);
        b.Col(0, 0, TENZZA_DTYPE_I64);
        b.ConstI64(1, TENZZA_DTYPE_I64, 24LL);
        b.Emit(TENZZA_EOP_BIT_SHR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, 0xFFFFFFFFFFLL);
        b.Emit(TENZZA_EOP_BIT_AND, 4, 2, 3, 0, TENZZA_DTYPE_I64);
        b.Emit(TENZZA_EOP_CAST, 5, 4, 0, 0, TENZZA_DTYPE_F64);
        b.ConstF64(6, 1000000.0);
        b.Emit(TENZZA_EOP_DIVIDE, 7, 5, 6, 0, TENZZA_DTYPE_F64);
        DeviceColumn res = RunCompiledProgramOnGpu(state, b.prog, {&src}, LogicalType::DOUBLE);
        out_col = (fn.return_type == LogicalType::DOUBLE) ? std::move(res) : CastColumnOnGpu(state, res, fn.return_type);
        return true;
    }
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
    b.Col(0, 0, TENZZA_DTYPE_I64);
    if (is_tz) {
        b.ConstI64(1, TENZZA_DTYPE_I64, 0xFFFFFFLL);
        b.Emit(TENZZA_EOP_BIT_AND, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, 57599LL);
        b.Emit(TENZZA_EOP_SUBTRACT, 4, 3, 2, 0, TENZZA_DTYPE_I64);
        if (unit == "timezone_hour") {
            b.ConstI64(5, TENZZA_DTYPE_I64, 3600LL);
            b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64);
        } else if (unit == "timezone_minute") {
            b.ConstI64(5, TENZZA_DTYPE_I64, 3600LL);
            b.Emit(TENZZA_EOP_MOD, 6, 4, 5, 0, TENZZA_DTYPE_I64);
            b.ConstI64(7, TENZZA_DTYPE_I64, 60LL);
            b.Emit(TENZZA_EOP_DIVIDE, 8, 6, 7, 0, TENZZA_DTYPE_I64);
        }
    } else {
        b.ConstI64(1, TENZZA_DTYPE_I64, 24LL);
        b.Emit(TENZZA_EOP_BIT_SHR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        b.ConstI64(3, TENZZA_DTYPE_I64, 0xFFFFFFFFFFLL);
        b.Emit(TENZZA_EOP_BIT_AND, 4, 2, 3, 0, TENZZA_DTYPE_I64);
        if (unit == "hour") {
            b.ConstI64(5, TENZZA_DTYPE_I64, 3600000000LL);
            b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64);
        } else if (unit == "minute") {
            b.ConstI64(5, TENZZA_DTYPE_I64, 60000000LL);
            b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64);
            b.ConstI64(7, TENZZA_DTYPE_I64, 60LL);
            b.Emit(TENZZA_EOP_MOD, 8, 6, 7, 0, TENZZA_DTYPE_I64);
        } else if (unit == "second") {
            b.ConstI64(5, TENZZA_DTYPE_I64, 1000000LL);
            b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64);
            b.ConstI64(7, TENZZA_DTYPE_I64, 60LL);
            b.Emit(TENZZA_EOP_MOD, 8, 6, 7, 0, TENZZA_DTYPE_I64);
        } else if (unit == "millisecond" || unit == "milliseconds") {
            b.ConstI64(5, TENZZA_DTYPE_I64, 1000LL);
            b.Emit(TENZZA_EOP_DIVIDE, 6, 4, 5, 0, TENZZA_DTYPE_I64);
            b.ConstI64(7, TENZZA_DTYPE_I64, 60000LL);
            b.Emit(TENZZA_EOP_MOD, 8, 6, 7, 0, TENZZA_DTYPE_I64);
        } else {
            b.ConstI64(5, TENZZA_DTYPE_I64, 60000000LL);
            b.Emit(TENZZA_EOP_MOD, 6, 4, 5, 0, TENZZA_DTYPE_I64);
        }
    }
    DeviceColumn res = RunCompiledProgramOnGpu(state, b.prog, {&src}, LogicalType::BIGINT);
    out_col = (fn.return_type == LogicalType::BIGINT) ? std::move(res) : CastColumnOnGpu(state, res, fn.return_type);
    return true;
}

bool TryEvalKeyEncodedExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, const std::string &lname,
                               ExprLoweringSite site, DeviceColumn &out_col) {
    if (lname == "abs" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::UHUGEINT &&
        fn.return_type.id() == LogicalTypeId::UHUGEINT) {
        out_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        return true;
    }
    if ((lname == "-" || lname == "negate") && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        vector<unique_ptr<Expression>> ch;
        interval_t zero_iv; zero_iv.months = 0; zero_iv.days = 0; zero_iv.micros = 0LL;
        ch.push_back(make_uniq<BoundConstantExpression>(Value::INTERVAL(zero_iv)));
        ch.push_back(fn.children[0]->Copy());
        BoundFunctionExpression synth(fn.return_type, fn.function, std::move(ch), nullptr, true);
        return TryEvalExtendedTemporalFunctionOnGpu(state, input, synth, "-", site, out_col);
    }
    if ((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        (fn.return_type.id() == LogicalTypeId::TIME || fn.return_type.id() == LogicalTypeId::TIME_TZ)) {
        const LogicalTypeId rid = fn.return_type.id();
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        const LogicalTypeId id1 = fn.children[1]->return_type.id();
        const Expression *te = nullptr, *ive = nullptr;
        if (id0 == rid && id1 == LogicalTypeId::INTERVAL) { te = fn.children[0].get(); ive = fn.children[1].get(); }
        else if (lname == "+" && id0 == LogicalTypeId::INTERVAL && id1 == rid) { te = fn.children[1].get(); ive = fn.children[0].get(); }
        if (te && ive) {
            DeviceColumn tcol = EvaluateExprOnGpu(state, input, *te, site);
            DeviceColumn iv_us = UnpackIntervalMicrosOnGpu(state, EvaluateExprOnGpu(state, input, *ive, site));
            const int64_t kDayUs = 86400000000LL;
            fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I64);
            b.Col(0, 0, TENZZA_DTYPE_I64);
            b.Col(1, 1, TENZZA_DTYPE_I64);
            b.ConstI64(2, TENZZA_DTYPE_I64, kDayUs);
            uint8_t tus_reg = 0u;
            if (rid == LogicalTypeId::TIME_TZ) {
                b.ConstI64(3, TENZZA_DTYPE_I64, 24LL);
                b.Emit(TENZZA_EOP_BIT_SHR, 4, 0, 3, 0, TENZZA_DTYPE_I64);
                b.ConstI64(5, TENZZA_DTYPE_I64, 0xFFFFFFFFFFLL);
                b.Emit(TENZZA_EOP_BIT_AND, 6, 4, 5, 0, TENZZA_DTYPE_I64);
                tus_reg = 6u;
            }
            b.Emit(TENZZA_EOP_MOD, 7, tus_reg, 2, 0, TENZZA_DTYPE_I64);
            b.Emit(TENZZA_EOP_MOD, 8, 1, 2, 0, TENZZA_DTYPE_I64);
            b.Emit(lname == "+" ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT, 9, 7, 8, 0, TENZZA_DTYPE_I64);
            b.Emit(TENZZA_EOP_ADD, 10, 9, 2, 0, TENZZA_DTYPE_I64);
            b.Emit(TENZZA_EOP_MOD, 11, 10, 2, 0, TENZZA_DTYPE_I64);
            if (rid == LogicalTypeId::TIME_TZ) {
                b.Emit(TENZZA_EOP_BIT_SHL, 12, 11, 3, 0, TENZZA_DTYPE_I64);
                b.ConstI64(13, TENZZA_DTYPE_I64, 0xFFFFFFLL);
                b.Emit(TENZZA_EOP_BIT_AND, 14, 0, 13, 0, TENZZA_DTYPE_I64);
                b.Emit(TENZZA_EOP_BIT_OR, 15, 12, 14, 0, TENZZA_DTYPE_I64);
            }
            out_col = RunCompiledProgramOnGpu(state, b.prog, {&tcol, &iv_us}, fn.return_type);
            return true;
        }
    }
    if ((lname == "greatest" || lname == "least") && fn.children.size() >= 2u && fn.children.size() <= 255u) {
        const LogicalType &rt = fn.return_type;
        const LogicalTypeId rid = rt.id();
        const bool is_least = (lname == "least");
        if (rid == LogicalTypeId::BLOB) {
            std::vector<DeviceColumn> owned; owned.reserve(fn.children.size());
            std::vector<const DeviceColumn *> args; args.reserve(fn.children.size());
            bool any_nn = false;
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i]) return false;
                if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) { args.push_back(nullptr); continue; }
                if (fn.children[i]->return_type.id() != LogicalTypeId::BLOB) return false;
                owned.push_back(EvaluateExprOnGpu(state, input, *fn.children[i], site));
                args.push_back(&owned.back()); any_nn = true;
            }
            if (!any_nn) { out_col = MakeAllNullColumnOnGpu(rt, input.row_count, state.device_id); return true; }
            return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_GREATEST_LEAST_STR),
                                    args, nullptr, is_least ? 1u : 0u, rt, TENZZA_DTYPE_VARCHAR,
                                    "str.greatest_least", out_col);
        }
        if (rid == LogicalTypeId::UHUGEINT || rid == LogicalTypeId::UUID ||
            rid == LogicalTypeId::TIME_TZ || rid == LogicalTypeId::INTERVAL) {
            // DuckDB 1.3.0 SortKeyLeastGreatest compares TIME_TZ by raw uint64_t dtime_tz_t.bits
            // and INTERVAL by raw unnormalized (months, days, micros) I128.
            const bool need_key = (rid == LogicalTypeId::TIME_TZ);
            auto make_temp_key = [&](const DeviceColumn &col) -> DeviceColumn {
                DeviceColumn k = col.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(col, state.device_id) : ShareColumn(col);
                k.dtype = TENZZA_DTYPE_U64; k.logical_type = LogicalType::UBIGINT;
                return k;
            };
            bool have_acc = false; DeviceColumn acc, acc_k;
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i]) return false;
                if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) continue;
                if (fn.children[i]->return_type != rt) return false;
                DeviceColumn cur = EvaluateExprOnGpu(state, input, *fn.children[i], site);
                DeviceColumn cur_k = need_key ? make_temp_key(cur) : ShareColumn(cur);
                if (!have_acc) { acc = std::move(cur); acc_k = std::move(cur_k); have_acc = true; continue; }
                DeviceColumn acc_null = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, acc, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceColumn cmp = EvalBinaryVmOp(state, is_least ? TENZZA_EOP_LESS_THAN : TENZZA_EOP_GREATER_THAN,
                                                  cur_k, acc_k, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceColumn take_cur = EvalBinaryVmOp(state, TENZZA_EOP_OR, acc_null, cmp, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                acc = EvalCaseWhenVmOp(state, take_cur, cur, acc, rt);
                if (need_key) acc_k = EvalCaseWhenVmOp(state, take_cur, cur_k, acc_k, acc_k.logical_type);
                else acc_k = ShareColumn(acc);
            }
            out_col = have_acc ? std::move(acc) : MakeAllNullColumnOnGpu(rt, input.row_count, state.device_id);
            return true;
        }
    }
    return TryEvalTimeTzOrTstzUnitOnGpu(state, input, fn, lname, site, out_col);
}

bool IsPostKeyEncodedNativeGpuFunc(const BoundFunctionExpression &fn, const std::string &lname) {
    if (lname == "sign" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::UHUGEINT) return true;
    if ((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        const LogicalTypeId id1 = fn.children[1]->return_type.id();
        const LogicalTypeId rid = fn.return_type.id();
        if (id0 == LogicalTypeId::INTERVAL && id1 == LogicalTypeId::INTERVAL && rid == LogicalTypeId::INTERVAL) return true;
        if (lname == "+" && rid == LogicalTypeId::TIMESTAMP_TZ &&
            ((id0 == LogicalTypeId::DATE && id1 == LogicalTypeId::TIME_TZ) ||
             (id0 == LogicalTypeId::TIME_TZ && id1 == LogicalTypeId::DATE))) return true;
        if ((rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP) &&
            ((id1 == LogicalTypeId::INTERVAL && fn.children[1]->IsFoldable()) ||
             (lname == "+" && id0 == LogicalTypeId::INTERVAL && fn.children[0]->IsFoldable()))) return true;
    }
    if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) return true;
    if (lname == "time_bucket" && (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL &&
        (fn.return_type.id() == LogicalTypeId::DATE ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ)) return true;
    if (plan::detail::IsKeyEncodedPrintfOrFormatHandledNatively(fn, lname)) return true;
    if ((lname == "concat" || lname == "||" || lname == "concat_ws") &&
        !fn.children.empty() && fn.children.size() <= 255u &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            const LogicalType &ct = fn.children[i]->return_type;
            if (ResolveColumnType(ct).UsesKeyEncoding() &&
                ct.id() != LogicalTypeId::INTERVAL && ct.id() != LogicalTypeId::UUID &&
                ct.id() != LogicalTypeId::BLOB && ct.id() != LogicalTypeId::UHUGEINT) return false;
        }
        return true;
    }
    return false;
}

uint32_t BoundListSortFlags(ClientContext &client, const BoundFunctionExpression &fn) {
    for (bool desc : {false, true}) {
        for (bool first : {false, true}) {
            auto func = fn.function;
            vector<unique_ptr<Expression>> args;
            args.push_back(make_uniq<BoundReferenceExpression>(fn.return_type, 0));
            args.push_back(make_uniq<BoundConstantExpression>(Value(desc ? "DESC" : "ASC")));
            args.push_back(make_uniq<BoundConstantExpression>(Value(first ? "NULLS_FIRST" : "NULLS_LAST")));
            auto candidate = func.bind(client, func, args);
            if (candidate && fn.bind_info->Equals(*candidate)) return gpu_micro::EncodeSortFlags(desc, first);
        }
    }
    throw NotImplementedException("Unsupported bound list_sort ordering");
}

DeviceColumn EvalListSortOnGpu(ExecRuntimeState &state, DeviceColumn lists, uint32_t flags) {
    const auto dev = state.device_id;
    gpu_micro::EnsureFlatIfRef(lists, dev);
    if (!lists.row_count) return lists;
    if (lists.storage_kind != TENZZA_STORAGE_NESTED_LIST || lists.nested_children.size() != 1u ||
        lists.row_count > INT32_MAX || lists.offsets.SizeBytes() < (lists.row_count + 1ULL) * sizeof(uint32_t))
        throw NotImplementedException("list_sort requires native list offsets");
    auto &child = lists.nested_children[0];
    const auto count = child.row_count;
    if (count < 2ULL) return lists;
    if (count > INT32_MAX) throw OutOfRangeException("list_sort exceeds GPU gather index range");
    gpu_micro::EnsureFlatIfRef(child, dev);
    auto starts = gpu_micro::WrapI32Buf(lists.offsets.Share(), lists.row_count, dev);
    auto positions = gpu_micro::MakeArangeI32(state, count);
    auto segments = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, count, 0ULL, false, dev);
    auto offsets = starts.MakeView(), indices = positions.MakeView();
    const auto search = GetPrimitivesApi().binary_search;
    if (!search || search(&offsets, &indices, TENZZA_BSEARCH_UPPER_BOUND, segments.data.As<uint32_t>(), dev) != TENZZA_PRIM_OK)
        throw InternalException("GPU list_sort segment lookup failed");
    state.RecordKernelLaunch(1ULL);
    std::vector<DeviceColumn> keys;
    keys.push_back(std::move(segments));
    keys.push_back(ShareColumn(child));
    uint64_t sorted = 0ULL;
    gpu_micro::SortKeysToPerm(state, keys, {0u, flags}, count, positions.data.As<uint32_t>(), sorted);
    if (sorted != count) throw InternalException("GPU list_sort permutation length mismatch");
    child = GatherColumn(child, positions.data.As<int32_t>(), count, false, dev);
    state.RecordKernelLaunch(1ULL);
    return lists;
}

DeviceColumn EvaluateFunctionRecursiveOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                            const BoundFunctionExpression &fn, ExprLoweringSite site) {
    const std::string lname = CanonicalFuncName(fn);
    const fused_stage_op::FusedStageExecContext sc(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(sc);
    auto eval_c = [&](size_t i) { return EvaluateExprOnGpu(state, input, *fn.children[i], site); };
    auto null_ret = [&]() { return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); };
    idx_t nested_field = 0;
    if (plan::detail::NativeNestedExtract(fn, lname, nested_field)) {
        auto parent = eval_c(0);
        if (lname == "struct_extract") return nested_expr::Extract(state, std::move(parent), nested_field, nullptr);
        auto lookup = eval_c(1);
        return nested_expr::Extract(state, std::move(parent), 0, &lookup);
    }

    if (plan::detail::IsNativeListSort(fn, lname)) {
        const auto flags = BoundListSortFlags(state.exec_ctx.client, fn);
        return EvalListSortOnGpu(state, eval_c(0u), flags);
    }
    uint64_t key = 0u;
    if (fn.children.size() == 1u && fn.children[0] &&
        PlanTemporalKey(lname, fn.children[0]->return_type.id(), fn.return_type.id(), key)) {
        return EvalUnaryVmOp(state, TENZZA_EOP_CAST, eval_c(0u), fn.return_type,
                             fn.return_type.id() == LogicalTypeId::INTERVAL ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_U64,
                             expr_cast::kLogicalCast, 0u, key);
    }
    if (lname == "constant_or_null" && fn.children.size() >= 2u && fn.children[0]) {
        if (fn.return_type.id() == LogicalTypeId::SQLNULL) return null_ret();
        DeviceColumn val = (fn.children[0]->return_type.id() == LogicalTypeId::SQLNULL) ? null_ret() : eval_c(0u);
        if (val.logical_type != fn.return_type) val = CastColumnOnGpu(state, val, fn.return_type);
        bool has_an = false; DeviceColumn any_n;
        for (size_t i = 1u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) continue;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) return null_ret();
            DeviceColumn arg = eval_c(i);
            if (!arg.IsStoreRef() && !arg.has_nulls) continue;
            if (arg.IsStoreRef() && arg.dtype == TENZZA_DTYPE_VARCHAR) {
                LoweredStringOp sop; sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES; arg = EvaluateStringOpOnGpu(state, sop, arg);
            }
            DeviceColumn is_n = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, arg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            any_n = has_an ? EvalBinaryVmOp(state, TENZZA_EOP_OR, any_n, is_n, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL) : std::move(is_n);
            has_an = true;
        }
        return has_an ? EvalCaseWhenVmOp(state, any_n, null_ret(), val, fn.return_type) : std::move(val);
    }
    if (lname == "nullif" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        !fn.return_type.IsNested()) {
        DeviceColumn l = eval_c(0u), r = eval_c(1u);
        if (l.logical_type.id() == LogicalTypeId::SQLNULL) return null_ret();
        if (l.logical_type != fn.return_type) l = CastColumnOnGpu(state, l, fn.return_type);
        if (r.logical_type.id() == LogicalTypeId::SQLNULL) return l;
        if (r.logical_type != fn.return_type) r = CastColumnOnGpu(state, r, fn.return_type);
        return EvalBinaryVmOp(state, TENZZA_EOP_NULLIF, l, r, fn.return_type, l.dtype);
    }
    if (lname == "octet_length" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::BLOB && fn.return_type.id() == LogicalTypeId::BIGINT) {
        LoweredStringOp op; op.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
        return EvaluateStringOpOnGpu(state, op, eval_c(0u));
    }
    {
        DeviceColumn r;
        if (TryEvalM6VectorOnGpu(state, input, fn, site, r) ||
            TryEvalTsDiffExtractOnGpu(state, input, fn, lname, site, r) ||
            dyn_dispatch::TryEvalPreKeyEncodedScalarExtOnGpu(state, input, fn, lname, site, r) ||
            TryEvalKeyEncodedExtOnGpu(state, input, fn, lname, site, r) ||
            TryEvalListOrArrayExtractOnGpu(state, input, fn, lname, site, r)) return r;
    }
    if (!IsPostKeyEncodedNativeGpuFunc(fn, lname)) {
        for (const auto &arg : fn.children) {
            if (!arg || !ResolveColumnType(arg->return_type).UsesKeyEncoding()) continue;
            return EvaluateBoundFunctionLeaf(state, input, fn, site);
        }
        if (ResolveColumnType(fn.return_type).UsesKeyEncoding()) return EvaluateBoundFunctionLeaf(state, input, fn, site);
    }
    {
        DeviceColumn r;
        if ((sp.allow_transient_dict && TryEvalTransientDictStringChainOnGpu(state, input, fn, site, r)) ||
            (sp.allow_fused_string_chain && TryEvalFusedStringChainOnGpu(state, input, fn, site, r))) return r;
    }

    if ((lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*" ||
         lname == "prefix" || lname == "suffix" || lname == "contains") &&
        (fn.children.size() == 2u ||
         (lname == "contains" && fn.children.size() == 3u && fn.children[2] &&
          fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR)) &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool rn = false; std::string pat;
        if (TryExtractConstString(*fn.children[1], rn, pat)) {
            if (rn) return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
            DeviceColumn hay = eval_c(0u); LoweredStringOp sop;
            if (lname[0] == '~' || lname[0] == '!') {
                const bool neg = (lname[0] == '!'), ci = (lname.back() == '*');
                DeviceColumn ur;
                if (ci && PatternHasNonAsciiBytes(pat) && TryEvalNonAsciiIlikeOnGpu(state, hay, pat, neg, ur)) return ur;
                int32_t pf = 0; std::string pe;
                if (ExprProgramLowerer::ParseLikePattern(pat, neg, false, sop, pf, pe, ci)) return EvaluateStringOpOnGpu(state, sop, hay);
            } else {
                const bool pfx = (lname == "prefix"), sfx = (lname == "suffix");
                sop.op_kind = pfx ? TENZZA_STR_OP_PREFIX : (sfx ? TENZZA_STR_OP_SUFFIX : TENZZA_STR_OP_CONTAINS);
                sop.has_like_desc = true; sop.pattern_storage.assign(pat.begin(), pat.end());
                sop.like_desc = MakeSingleSegPatternDesc(pat, pfx, sfx); sop.SyncPointers();
                return EvaluateStringOpOnGpu(state, sop, hay);
            }
        } else if ((lname == "prefix" || lname == "suffix" || lname == "contains") &&
                   fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::BOOLEAN) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
            CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
            DeviceColumn hay = eval_c(0u), ndl = eval_c(1u), res;
            const uint8_t dm = static_cast<uint8_t>(lname == "prefix" ? TENZZA_STR_DYN_PREFIX_2COL : (lname == "suffix" ? TENZZA_STR_DYN_SUFFIX_2COL : TENZZA_STR_DYN_CONTAINS_2COL));
            if (TryRunDynOpOnGpu(state, input, dm, {&hay, &ndl}, nullptr, 0u, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, "str.dynamic_2col_pred", res)) return res;
        }
        DeviceColumn dl;
        if (TryEvalDynamicLikeOnGpu(state, input, fn, lname, site, dl)) return dl;
    }
    if ((lname == "like_escape" || lname == "not_like_escape" || lname == "ilike_escape" || lname == "not_ilike_escape") && fn.children.size() == 3u) {
        DeviceColumn r; if (TryEvalDynamicLikeOnGpu(state, input, fn, lname, site, r)) return r;
    }
    if ((lname == "strlen" || lname == "octet_length" || lname == "length") && fn.children.size() == 1u &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        LoweredStringOp sop; sop.op_kind = (lname != "length") ? TENZZA_STR_OP_STRLEN_BYTES : TENZZA_STR_OP_LENGTH_UTF8;
        DeviceColumn r = EvaluateStringOpOnGpu(state, sop, eval_c(0u)); r.logical_type = fn.return_type; return r;
    }
    if (lname == "substring" && (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool sn = false, ln = false; int64_t pos = 1LL, len = -1LL;
        const bool os = TryExtractConstInt64Value(*fn.children[1], sn, pos);
        const bool ol = fn.children.size() == 2u || TryExtractConstInt64Value(*fn.children[2], ln, len);
        if ((os && sn) || (fn.children.size() == 3u && ol && ln)) return null_ret();
        if (os && ol && pos >= -4294967296LL && pos <= 4294967295LL && (fn.children.size() == 2u || (len >= 0LL && len <= 4294967295LL))) {
            LoweredStringOp sop; sop.op_kind = TENZZA_STR_OP_SUBSTRING_UTF8; sop.has_slice_desc = true;
            sop.slice_desc.start_pos = pos; sop.slice_desc.slice_len = fn.children.size() == 2u ? -1LL : len; sop.slice_desc.is_utf8 = 1u;
            DeviceColumn r = EvaluateStringOpOnGpu(state, sop, eval_c(0u)); r.logical_type = fn.return_type; return r;
        }
        if (IsDynamicIntArgType(fn.children[1]->return_type) && (fn.children.size() == 2u || IsDynamicIntArgType(fn.children[2]->return_type))) {
            DeviceColumn h = eval_c(0u), s = eval_c(1u), l, r;
            std::vector<const DeviceColumn *> args = {&h, &s};
            if (fn.children.size() == 3u) { l = eval_c(2u); args.push_back(&l); }
            if (TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_SUBSTRING_UTF8), args, nullptr, 0u,
                                 fn.return_type, TENZZA_DTYPE_VARCHAR, "str.dynamic_substring", r)) return r;
        }
    }
    if ((lname == "left" || lname == "right") && fn.children.size() == 2u &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool nn = false; int64_t nv = 0LL; const bool cn = TryExtractConstInt64Value(*fn.children[1], nn, nv);
        if (cn && nn) return null_ret();
        if (cn || IsDynamicIntArgType(fn.children[1]->return_type)) {
            DeviceColumn h = eval_c(0u), r;
            if (cn) {
                TenzzaStringSliceDesc sd; std::memset(&sd, 0, sizeof(sd)); sd.slice_len = nv; sd.is_utf8 = 1u;
                if (TryEvalExtendedStringTransformOnGpu(state, lname == "left" ? TENZZA_STR_OP_LEFT_UTF8 : TENZZA_STR_OP_RIGHT_UTF8,
                                                        lname.c_str(), h, nullptr, &sd, fn.return_type, r)) {
                    r.logical_type = fn.return_type; return r;
                }
            }
            DeviceColumn nc = eval_c(1u);
            if (TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(lname == "left" ? TENZZA_STR_DYN_LEFT_UTF8 : TENZZA_STR_DYN_RIGHT_UTF8),
                                 {&h, &nc}, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.dynamic_left_right", r)) return r;
            if (cn) return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, {&h, &nc}, {fn.children[0]->return_type, fn.children[1]->return_type});
        }
    }
    if (lname == "reverse" && fn.children.size() == 1u &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        return EvalReverseWithPerRowFallbackOnGpu(state, input, fn, eval_c(0u));
    }
    if ((lname == "lower" || lname == "upper") && fn.children.size() == 1u &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn h = eval_c(0u), r; const bool u = (lname == "upper");
        if ((sp.force_unicode_case_2pass && dyn_dispatch::TryEvalUnicodeCase2PassMaskedOnGpu(state, input, h, u, fn.return_type, r)) ||
            TryEvalExtendedStringTransformOnGpu(state, u ? TENZZA_STR_OP_UPPER_UTF8_BMP : TENZZA_STR_OP_LOWER_UTF8_BMP,
                                                lname.c_str(), h, nullptr, nullptr, fn.return_type, r) ||
            dyn_dispatch::TryEvalUnicodeCase2PassMaskedOnGpu(state, input, h, u, fn.return_type, r)) {
            r.logical_type = fn.return_type; return r;
        }
        return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, {&h}, {fn.children[0]->return_type});
    }
    if ((lname == "trim" || lname == "ltrim" || lname == "rtrim") && (fn.children.size() == 1u || fn.children.size() == 2u) &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        if (fn.children.size() == 1u) {
            DeviceColumn h = eval_c(0u), r;
            const int32_t op = lname == "trim" ? kStrOpTrimWs : (lname == "ltrim" ? kStrOpLtrimWs : kStrOpRtrimWs);
            if (TryEvaluateExtendedStringOpOnGpu(state, op, h, nullptr, fn.return_type, TENZZA_DTYPE_VARCHAR, r) ||
                TryRunDynOpOnGpu(state, input, TrimDynModeFromName(lname), {&h}, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.dynamic_trim_ws", r)) {
                r.logical_type = fn.return_type; return r;
            }
            return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, {&h}, {fn.children[0]->return_type});
        }
        if (fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
            bool cn = false; std::string chars;
            if (TryExtractConstString(*fn.children[1], cn, chars)) {
                if (cn) return null_ret();
                DeviceColumn h = eval_c(0u), r;
                TenzzaLikePatternDesc pd = MakeSingleSegPatternDesc(chars, false, false);
                const int32_t op = lname == "trim" ? TENZZA_STR_OP_TRIM_CHARS : (lname == "ltrim" ? TENZZA_STR_OP_LTRIM_CHARS : TENZZA_STR_OP_RTRIM_CHARS);
                if (TryEvalExtendedStringTransformOnGpu(state, op, lname.c_str(), h, &pd, nullptr, fn.return_type, r)) {
                    r.logical_type = fn.return_type; return r;
                }
                DeviceColumn cl = MakeConstantColumnOnGpu(Value(chars), fn.children[1]->return_type, 1ULL, state.device_id);
                if (TryRunDynOpOnGpu(state, input, TrimDynModeFromName(lname), {&h, &cl}, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.dynamic_trim_chars", r)) return r;
                DeviceColumn cc = eval_c(1u);
                return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, {&h, &cc}, {fn.children[0]->return_type, fn.children[1]->return_type});
            }
        }
    }
    {
        DeviceColumn r;
        if (TryEvalM6JsonOnGpu(state, input, fn, site, r) || TryEvalM6TzdbOnGpu(state, input, fn, site, r) ||
            (lname == "strftime" && fn.children.size() == 2u && TryEvalStrftimeOnGpu(state, input, fn, site, r)) ||
            ((lname == "concat" || lname == "||" || lname == "concat_ws") && TryEvalStringConcatOnGpu(state, input, fn, site, r)) ||
            (lname == "replace" && fn.children.size() == 3u && TryEvalStringReplaceOnGpu(state, input, fn, site, r)) ||
            (lname == "split_part" && fn.children.size() == 3u && TryEvalSplitPartFuncOnGpu(state, input, fn, site, r)) ||
            ((lname == "regexp_matches" || lname == "regexp_full_match" || lname == "regexp_extract") && TryEvalStringRegexpOnGpu(state, input, fn, site, r))) {
            return r;
        }
    }
    if (lname == "strpos" && fn.children.size() == 2u &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        auto fin = [&](DeviceColumn &r) -> DeviceColumn {
            if (fn.return_type != LogicalType::BIGINT) return CastColumnOnGpu(state, r, fn.return_type);
            r.logical_type = fn.return_type; return std::move(r);
        };
        bool rn = false; std::string ndl; const bool c_ndl = TryExtractConstString(*fn.children[1], rn, ndl);
        if (c_ndl && rn) return null_ret();
        DeviceColumn h = eval_c(0u), r;
        if (c_ndl) {
            TenzzaLikePatternDesc pd = MakeSingleSegPatternDesc(ndl, false, false);
            if (TryEvaluateExtendedStringOpOnGpu(state, kStrOpStrpos, h, &pd, LogicalType::BIGINT, TENZZA_DTYPE_I64, r)) return fin(r);
        }
        DeviceColumn nc = c_ndl ? MakeConstantColumnOnGpu(Value(ndl), fn.children[1]->return_type, 1ULL, state.device_id) : eval_c(1u);
        if (TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_STRPOS_2COL), {&h, &nc}, nullptr, 0u,
                             LogicalType::BIGINT, TENZZA_DTYPE_I64, c_ndl ? "str.dynamic_const_strpos" : "str.dynamic_2col_strpos", r)) return fin(r);
        if (c_ndl) { nc = eval_c(1u); return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, {&h, &nc}, {fn.children[0]->return_type, fn.children[1]->return_type}); }
    }
    if (lname == "regexp_replace") {
        DeviceColumn r;
        if (sp.force_regex_nfa && GetStringRegexNfaEvalFn() && TryEvalRegexNfaOnGpu(state, input, fn, site, r)) return r;
        if (fn.children.size() == 3u && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type); CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
            bool pn = false, rn = false; std::string pat, rep; TenzzaDelimitedCaptureSpec cs;
            if (sp.allow_anchored_delim_capture && TryExtractConstString(*fn.children[1], pn, pat) &&
                TryExtractConstString(*fn.children[2], rn, rep) && !pn && !rn && ParseAnchoredDelimitedCapture(pat, rep, cs)) {
                LoweredStringOp sop; sop.op_kind = TENZZA_STR_OP_HOST_EXTRACT; sop.has_capture_spec = true; sop.capture_spec = cs;
                DeviceColumn res = EvaluateStringOpOnGpu(state, sop, eval_c(0u)); res.logical_type = fn.return_type; return res;
            }
        }
        if ((sp.allow_literal_regexp_replace && TryEvalStringReplaceOnGpu(state, input, fn, site, r)) ||
            TryEvalGeneralRegexpReplaceOnGpu(state, input, fn, site, r) ||
            TryEvalRegexNfaOnGpu(state, input, fn, site, r) ||
            dyn_dispatch::TryEvalUniRegexFallbackOnGpu(state, input, fn, site, r)) return r;
        throw NotImplementedException("UNSUPPORTED_REGEXP_REPLACE: unsupported pattern or rewrite");
    }
    if (fn.children.size() == 1u && fn.children[0] && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        struct CS { const char *n; LogicalTypeId lid; TenzzaDType dt; };
        static const CS kS[] = {
            {"__internal_compress_string_utinyint", LogicalTypeId::UTINYINT, TENZZA_DTYPE_U8},
            {"__internal_compress_string_usmallint", LogicalTypeId::USMALLINT, TENZZA_DTYPE_U16},
            {"__internal_compress_string_uinteger", LogicalTypeId::UINTEGER, TENZZA_DTYPE_U32},
            {"__internal_compress_string_ubigint", LogicalTypeId::UBIGINT, TENZZA_DTYPE_U64}};
        for (size_t i = 0u; i < 4u; ++i) {
            if (lname != kS[i].n || fn.return_type.id() != kS[i].lid) continue;
            CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
            DeviceColumn src = eval_c(0u), comp;
            if (src.row_count == input.row_count && input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
                DeviceBuffer surv_ids; const uint32_t *surv_ptr = nullptr; uint64_t surv = input.row_count;
                if (ResolveFilterSurvivingRowsOnGpu(state, input, surv_ids, surv_ptr, surv) && surv < input.row_count) {
                    if (surv == 0ULL) {
                        state.RecordVariant("str.compress_string", "compress_string");
                        return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                    }
                    DeviceColumn csrc = GatherColumn(src, reinterpret_cast<const int32_t *>(surv_ptr),
                                                     surv, false, state.device_id);
                    surv_ids.Reset();
                    if (csrc.IsIndexedStoreRef() || csrc.IsStoreRef() || csrc.IsTransientDict()) {
                        csrc = MaterializeStoreRefToFlatOnGpu(csrc, state.device_id);
                    }
                    if (TryCompressStringColumnOnGpu(csrc, fn.return_type, kS[i].dt, state.device_id, comp)) {
                        state.RecordVariant("str.compress_string", "compress_string");
                        state.RecordKernelLaunch(1ULL);
                        return ScatterCompactedColumnToMaskOnGpu(state, comp, input.filter_bitmask, input.row_count);
                    }
                    return ScatterCompactedColumnToMaskOnGpu(
                        state, EvaluateLeafNodeViaDuckDB(state, fn, {&csrc}, {fn.children[0]->return_type}),
                        input.filter_bitmask, input.row_count);
                }
            }
            if (src.IsIndexedStoreRef()) src = MaterializeStoreRefToFlatOnGpu(src, state.device_id);
            if (TryCompressStringColumnOnGpu(src, fn.return_type, kS[i].dt, state.device_id, comp)) {
                state.RecordVariant("str.compress_string", "compress_string"); state.RecordKernelLaunch(1ULL); return comp;
            }
            return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, {&src}, {fn.children[0]->return_type});
        }
    }
    {
        DeviceColumn r;
        if (dyn_dispatch::TryEvalPostKeyEncodedScalarExtOnGpu(state, input, fn, lname, site, r) ||
            TryEvalExtendedTemporalFunctionOnGpu(state, input, fn, lname, site, r) ||
            ((lname == "date_sub" || lname == "datesub") && fn.children.size() == 3u && TryEvalSingleLevelLoweredFnOnGpu(state, input, fn, site, 1u, r)) ||
            (IsSingleLevelLowerableFn(lname) && TryEvalSingleLevelLoweredFnOnGpu(state, input, fn, site, 0u, r)) ||
            TryEvalExtractOrTruncFallbackOnGpu(state, input, fn, lname, site, r)) return r;
    }
    if (lname == "epoch_ms" && fn.children.size() == 1u && fn.children[0] && fn.return_type.id() == LogicalTypeId::TIMESTAMP) {
        DeviceColumn ch = eval_c(0u);
        if (ch.dtype >= TENZZA_DTYPE_I8 && ch.dtype <= TENZZA_DTYPE_U64) {
            return EvalUnaryVmOp(state, TENZZA_EOP_EPOCH_MS, ch, fn.return_type, TENZZA_DTYPE_I64, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        }
    }
    if (lname == "make_date" && fn.children.size() == 3u && fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.return_type.id() == LogicalTypeId::DATE) {
        DeviceColumn y = eval_c(0u), m = eval_c(1u), d = eval_c(2u);
        if (y.dtype >= TENZZA_DTYPE_I8 && y.dtype <= TENZZA_DTYPE_U64 && m.dtype >= TENZZA_DTYPE_I8 && m.dtype <= TENZZA_DTYPE_U64 &&
            d.dtype >= TENZZA_DTYPE_I8 && d.dtype <= TENZZA_DTYPE_U64) {
            fused_stage_op::ExprProgBuilder b(3u, TENZZA_DTYPE_I32);
            b.Col(0u, 0u, static_cast<uint8_t>(y.dtype)); b.Col(1u, 1u, static_cast<uint8_t>(m.dtype)); b.Col(2u, 2u, static_cast<uint8_t>(d.dtype));
            b.Emit(TENZZA_EOP_MAKE_DATE, 3u, 0u, 1u, 2u, TENZZA_DTYPE_I32, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            return RunCompiledProgramOnGpu(state, b.prog, {&y, &m, &d}, fn.return_type);
        }
    }
    if ((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        (fn.return_type.id() == LogicalTypeId::DATE || fn.return_type.id() == LogicalTypeId::TIMESTAMP)) {
        const LogicalTypeId lid = fn.children[0]->return_type.id(), rid = fn.children[1]->return_type.id();
        const Expression *te = nullptr, *ive = nullptr;
        if ((lid == LogicalTypeId::DATE || lid == LogicalTypeId::TIMESTAMP) && rid == LogicalTypeId::INTERVAL) { te = fn.children[0].get(); ive = fn.children[1].get(); }
        else if (lname == "+" && lid == LogicalTypeId::INTERVAL && (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) { te = fn.children[1].get(); ive = fn.children[0].get(); }
        Value iv_val;
        if (te && ive && IsSupportedConstantIntervalExpr(*ive) && ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *ive, iv_val)) {
            if (iv_val.IsNull()) return null_ret();
            return EvalFusedDateIntervalOnGpu(state, EvaluateExprOnGpu(state, input, *te, site), IntervalValue::Get(iv_val), lname == "+", fn.return_type);
        }
    }
    if ((lname == "round" || lname == "trunc") && (fn.children.size() == 1u || fn.children.size() == 2u) &&
        fn.children[0] && fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL && fn.return_type.id() == LogicalTypeId::DECIMAL) {
        DeviceColumn sd = eval_c(0u); TenzzaDType odt = TENZZA_DTYPE_I64; bool dn = false; int64_t dv = 0LL;
        if ((fn.children.size() == 1u || (fn.children[1] && TryExtractConstInt64Value(*fn.children[1], dn, dv))) &&
            TryMapLogicalTypeToBridgeDType(fn.return_type, odt) && sd.dtype == odt) {
            if (dn) return null_ret();
            fused_stage_op::ExprProgBuilder b(1u, odt, odt == TENZZA_DTYPE_I128 ? TENZZA_EXPR_PROG_FLAG_USES_INT128 : 0u);
            b.Col(0u, 0u, static_cast<uint8_t>(sd.dtype));
            b.Emit(static_cast<uint8_t>(lname == "round" ? TENZZA_EOP_DECIMAL_ROUND : TENZZA_EOP_DECIMAL_TRUNC),
                   1u, 0u, 0xFFu, 0u, static_cast<uint8_t>(odt), TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW,
                   DecimalType::GetWidth(fn.return_type), dv,
                   static_cast<uint64_t>(DecimalType::GetScale(fn.children[0]->return_type)) |
                       (static_cast<uint64_t>(DecimalType::GetScale(fn.return_type) + 1u) << 32u));
            return RunCompiledProgramOnGpu(state, b.prog, {&sd}, fn.return_type);
        }
    }
    DeviceColumn ar;
    if (TryEvalNumericArithOnGpu(state, input, fn, lname, site, ar)) return ar;
    return EvaluateBoundFunctionLeaf(state, input, fn, site);
}

bool ExprCanThrowInCaseBranch(const Expression &expr) {
    if (expr.CanThrow()) return true;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string n = CanonicalFuncName(fn);
        static const char *const kT[] = {
            "error", "like_escape", "not_like_escape", "ilike_escape", "not_ilike_escape", "chr", "lpad",
            "rpad", "log2", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "degrees", "radians", "epoch_ms"};
        for (size_t i = 0u; i < sizeof(kT) / sizeof(kT[0]); ++i) if (n == kT[i]) return true;
        if (n == "-" && (fn.return_type.id() == LogicalTypeId::INTERVAL || fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
                         fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ)) return true;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION || cls == ExpressionClass::BOUND_CAST || cls == ExpressionClass::BOUND_CASE ||
        cls == ExpressionClass::BOUND_OPERATOR || cls == ExpressionClass::BOUND_COMPARISON ||
        cls == ExpressionClass::BOUND_CONJUNCTION || cls == ExpressionClass::BOUND_BETWEEN) {
        bool found = false;
        ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (!found && ExprCanThrowInCaseBranch(c)) found = true; });
        return found;
    }
    return false;
}

DeviceColumn EvaluateSelectedBranch(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr,
                                    const DeviceColumn &selected, const LogicalType &target, ExprLoweringSite site) {
    const uint64_t n = input.row_count;
    if (n > static_cast<uint64_t>(INT32_MAX)) throw OutOfRangeException("Conditional expression exceeds the row index range");
    const PrimitivesApiTable &api = GetPrimitivesApi();
    const int32_t dev = state.device_id;
    DeviceColumn mask = (selected.IsStoreRef() || selected.has_nulls)
                            ? EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, selected, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL)
                            : ShareColumn(selected);
    if (input.has_filter_bitmask) {
        mask.valid_bits = input.filter_bitmask.Share(); mask.has_nulls = true;
        mask = EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, mask, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    uint64_t count = 0ULL; DeviceBuffer ids(n * sizeof(uint32_t), dev);
    CheckPrimStatus(api.select_nonzero(mask.data.As<uint8_t>(), nullptr, n, ids.As<uint32_t>(), &count, dev), "conditional branch selection");
    state.RecordKernelLaunch(1ULL);
    if (!count) return MakeAllNullColumnOnGpu(target, n, dev);
    auto eval = [&](const DeviceTable &tbl) {
        DeviceColumn v = EvaluateExprOnGpu(state, tbl, expr, site);
        return (v.logical_type != target) ? CastColumnOnGpu(state, v, target) : std::move(v);
    };
    if (count == n) return eval(input);
    DeviceColumn values;
    {
        std::vector<uint8_t> needed(input.columns.size(), 0u); bool res = true;
        CollectReferencedInputCols(expr, input, needed, res);
        if (!res) throw InternalException("Missing input binding in conditional expression");
        DeviceTable compact = fused_stage_op::GatherCompactTableSubset(input, needed, ids.As<int32_t>(), count, false, dev, &state);
        ids.Reset(); values = eval(compact);
    }
    DeviceColumn flags = CastColumnOnGpu(state, mask, LogicalType::INTEGER);
    DeviceColumn rank = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, n, 0ULL, false, dev);
    TenzzaColumnView in = flags.MakeView(), out = rank.MakeMutableView();
    CheckPrimStatus(api.prefix_sum(&in, nullptr, 1u, &out, dev), "conditional branch ranks");
    state.RecordKernelLaunch(1ULL); rank.has_nulls = false;
    DeviceColumn index = EvalFusedSelectedBranchIndexOnGpu(state, mask, rank);
    return GatherColumn(values, index.data.As<int32_t>(), n, true, dev);
}

ExprLoweringSite DowngradeFilterSite(ExprLoweringSite s) {
    return (s == ExprLoweringSite::WHERE_FILTER || s == ExprLoweringSite::HAVING_FILTER ||
            s == ExprLoweringSite::AGG_FILTER || s == ExprLoweringSite::JOIN_RESIDUAL) ? ExprLoweringSite::PROJECTION : s;
}

bool TryMapStandardCompareOp(ExpressionType et, TenzzaExprOp &op_out) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL:              op_out = TENZZA_EOP_EQUAL; return true;
    case ExpressionType::COMPARE_NOTEQUAL:           op_out = TENZZA_EOP_NOT_EQUAL; return true;
    case ExpressionType::COMPARE_LESSTHAN:           op_out = TENZZA_EOP_LESS_THAN; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:  op_out = TENZZA_EOP_LESS_THAN_OR_EQUAL; return true;
    case ExpressionType::COMPARE_GREATERTHAN:        op_out = TENZZA_EOP_GREATER_THAN; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op_out = TENZZA_EOP_GREATER_THAN_OR_EQUAL; return true;
    default: return false;
    }
}

DeviceColumn EvalCaseVarcharArm(ExecRuntimeState &state, const DeviceTable &input, const Expression &arm_e,
                                const LogicalType &rt, const DeviceColumn &cond, bool inv, ExprLoweringSite csite) {
    DeviceColumn v = EvaluateExprOnGpu(state, input, arm_e, csite);
    if (v.logical_type != rt) v = CastColumnOnGpu(state, v, rt);
    return (v.IsStoreRef() && v.dtype == TENZZA_DTYPE_VARCHAR)
               ? SelectiveGatherStoreRefVarcharForCase(state, v, cond, inv, input) : std::move(v);
}

DeviceColumn EvaluateExprRecursiveOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const Expression &expr, ExprLoweringSite site) {
    const ExprLoweringSite csite = DowngradeFilterSite(site);
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF: {
        size_t slot = 0u;
        if (!fused_stage_op::ResolveBoundColSlot(input, expr, slot)) throw InternalException("Column reference not found in GPU table");
        DeviceColumn res = ShareColumn(input.columns[slot]); res.logical_type = expr.return_type; return res;
    }
    case ExpressionClass::BOUND_CONSTANT:
        return MakeConstantColumnOnGpu(expr.Cast<BoundConstantExpression>().value, expr.return_type, input.row_count, state.device_id);
    case ExpressionClass::BOUND_CAST: {
        const Expression *md5_arg = nullptr; bool md5_low = false;
        if (MatchMd5NumberHalfBitMacro(expr, md5_arg, md5_low)) {
            DeviceColumn ms = EvaluateExprOnGpu(state, input, *md5_arg, csite), mo;
            if (TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MD5_NUMBER), {&ms}, nullptr,
                                 md5_low ? 1u : 2u, LogicalType::UBIGINT, TENZZA_DTYPE_U64, "str.md5_number", mo)) return mo;
        }
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        DeviceColumn ch = EvaluateExprOnGpu(state, input, *ce.child, csite), r;
        const LogicalType &src = ce.child->return_type, &dst = ce.return_type;
        if (src == dst) return ch;
        if (src.id() == LogicalTypeId::SQLNULL) return MakeAllNullColumnOnGpu(dst, input.row_count, state.device_id);
        if (dst.id() == LogicalTypeId::VARCHAR && plan::detail::IsNativeNestedText(src))
            return nested_expr::Format(state, std::move(ch));
        if ((src.id() == LogicalTypeId::VARCHAR && dyn_dispatch::TryEvalCastOrTryCastVarcharOnGpu(state, input, ch, dst, ce.try_cast, r)) ||
            dyn_dispatch::TryEvalExtendedCastOnGpu(state, input, ch, dst, ce.try_cast, r)) return r;
        if (src.id() == LogicalTypeId::TIME_TZ && dst.id() == LogicalTypeId::TIME) {
            fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
            b.Col(0, 0, TENZZA_DTYPE_I64);
            b.ConstI64(1, TENZZA_DTYPE_I64, 24LL);
            b.Emit(TENZZA_EOP_BIT_SHR, 2, 0, 1, 0, TENZZA_DTYPE_I64);
            b.ConstI64(3, TENZZA_DTYPE_I64, 0xFFFFFFFFFFLL);
            b.Emit(TENZZA_EOP_BIT_AND, 4, 2, 3, 0, TENZZA_DTYPE_I64);
            return RunCompiledProgramOnGpu(state, b.prog, {&ch}, dst);
        }
        if (src.id() == LogicalTypeId::TIME && dst.id() == LogicalTypeId::TIME_TZ) {
            fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
            b.Col(0, 0, TENZZA_DTYPE_I64);
            b.ConstI64(1, TENZZA_DTYPE_I64, 24LL);
            b.Emit(TENZZA_EOP_BIT_SHL, 2, 0, 1, 0, TENZZA_DTYPE_I64);
            b.ConstI64(3, TENZZA_DTYPE_I64, 57599LL);
            b.Emit(TENZZA_EOP_BIT_OR, 4, 2, 3, 0, TENZZA_DTYPE_I64);
            return RunCompiledProgramOnGpu(state, b.prog, {&ch}, dst);
        }
        if ((src.id() == LogicalTypeId::TIMESTAMP_SEC || src.id() == LogicalTypeId::TIMESTAMP_MS ||
             src.id() == LogicalTypeId::TIMESTAMP_NS) && dst.id() == LogicalTypeId::TIMESTAMP_TZ) {
            uint64_t ts_meta = 0u;
            if (PlanGpuCast(src, LogicalType::TIMESTAMP, ts_meta)) {
                const uint8_t tfl = (ts_meta ? expr_cast::kLogicalCast : 0u) |
                                    (ce.try_cast ? 0u : TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                DeviceColumn as_ts = EvalUnaryVmOp(state, ce.try_cast ? TENZZA_EOP_TRY_CAST : TENZZA_EOP_CAST,
                                                   ch, LogicalType::TIMESTAMP, TENZZA_DTYPE_I64, tfl, 0u, ts_meta);
                if (dyn_dispatch::TryEvalExtendedCastOnGpu(state, input, as_ts, dst, ce.try_cast, r)) return r;
            }
        }
        uint64_t meta = 0u; TenzzaDType dst_dt = TENZZA_DTYPE_I64;
        if (PlanGpuCast(src, dst, meta) && TryMapLogicalTypeToBridgeDType(dst, dst_dt)) {
            const uint8_t fl = (meta ? expr_cast::kLogicalCast : 0u) | (ce.try_cast ? 0u : TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            return EvalUnaryVmOp(state, ce.try_cast ? TENZZA_EOP_TRY_CAST : TENZZA_EOP_CAST, ch, dst, dst_dt, fl, 0u, meta);
        }
        if (src.id() == LogicalTypeId::ARRAY && dst.id() == LogicalTypeId::LIST &&
            TryCastFixedArrayToListOnGpu(state, ch, dst, r)) return r;
        if (src.id() == LogicalTypeId::ARRAY && dst.id() == LogicalTypeId::VARCHAR &&
            TryCastFixedArrayToVarcharOnGpu(state, ch, dst, r)) return r;
        if (dst.id() == LogicalTypeId::VARCHAR && TryFormatTextOnGpu(state, ch, dst, r)) return r;
        return EvaluateLeafNodeViaDuckDBMasked(state, input, ce, {&ch}, {src});
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        const TenzzaExprOp op = conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND ? TENZZA_EOP_AND : TENZZA_EOP_OR;
        if (conj.children.empty()) return MakeConstantColumnOnGpu(Value::BOOLEAN(op == TENZZA_EOP_AND), LogicalType::BOOLEAN, input.row_count, state.device_id);
        DeviceColumn acc = CoerceToBoolColumn(state, EvaluateExprOnGpu(state, input, *conj.children[0], site), input.row_count);
        const bool mask_and = op == TENZZA_EOP_AND && conj.children.size() > 1u && input.row_count > 0ULL &&
                              input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
                              (site == ExprLoweringSite::WHERE_FILTER || site == ExprLoweringSite::HAVING_FILTER || site == ExprLoweringSite::AGG_FILTER);
        for (size_t i = 1u; i < conj.children.size(); ++i) {
            DeviceColumn rhs = mask_and ? EvaluateExprOnGpu(state, dyn_dispatch::MakeMaskedTableViewOnGpu(input, acc, state.device_id), *conj.children[i], site)
                                        : EvaluateExprOnGpu(state, input, *conj.children[i], site);
            acc = EvalBinaryVmOp(state, op, acc, CoerceToBoolColumn(state, std::move(rhs), input.row_count), LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
        return acc;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1u) {
            return EvalUnaryVmOp(state, TENZZA_EOP_NOT, CoerceToBoolColumn(state, EvaluateExprOnGpu(state, input, *op.children[0], csite), input.row_count),
                                 LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
        if (et == ExpressionType::OPERATOR_NULLIF && op.children.size() == 2u) {
            DeviceColumn l = EvaluateExprOnGpu(state, input, *op.children[0], csite), r = EvaluateExprOnGpu(state, input, *op.children[1], csite);
            if (l.logical_type.id() == LogicalTypeId::SQLNULL) return MakeAllNullColumnOnGpu(op.return_type, input.row_count, state.device_id);
            if (l.logical_type != op.return_type) l = CastColumnOnGpu(state, l, op.return_type);
            if (r.logical_type.id() == LogicalTypeId::SQLNULL) return l;
            if (r.logical_type != op.return_type) r = CastColumnOnGpu(state, r, op.return_type);
            return EvalBinaryVmOp(state, TENZZA_EOP_NULLIF, l, r, op.return_type, l.dtype);
        }
        if ((et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) && op.children.size() == 1u) {
            DeviceColumn c = EvaluateExprOnGpu(state, input, *op.children[0], csite);
            if (c.IsStoreRef() && c.dtype == TENZZA_DTYPE_VARCHAR) { LoweredStringOp sop; sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES; c = EvaluateStringOpOnGpu(state, sop, c); }
            return EvalUnaryVmOp(state, et == ExpressionType::OPERATOR_IS_NULL ? TENZZA_EOP_IS_NULL : TENZZA_EOP_IS_NOT_NULL, c, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
        if (et == ExpressionType::OPERATOR_COALESCE && !op.children.empty()) {
            DeviceColumn sp_res;
            if (TryEvalSplitPartCoalesceOnGpu(state, input, op, csite, sp_res)) return sp_res;
            DeviceColumn acc = EvaluateExprOnGpu(state, input, *op.children[0], csite);
            if (acc.logical_type != op.return_type) acc = CastColumnOnGpu(state, acc, op.return_type);
            for (size_t i = 1u; i < op.children.size() && (acc.IsStoreRef() || acc.has_nulls); ++i) {
                DeviceColumn miss = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, acc, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceColumn nxt = EvaluateSelectedBranch(state, input, *op.children[i], miss, op.return_type, csite);
                acc = EvalBinaryVmOp(state, TENZZA_EOP_COALESCE, acc, nxt, op.return_type, acc.dtype);
            }
            return acc;
        }
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) && !op.children.empty()) {
            DeviceColumn r; if (TryEvalInListOnGpu(state, input, op, csite, r)) return r;
            const bool not_in = et == ExpressionType::COMPARE_NOT_IN;
            if (op.children.size() < 2u) return MakeConstantColumnOnGpu(Value::BOOLEAN(not_in), LogicalType::BOOLEAN, input.row_count, state.device_id);
            DeviceColumn lhs = EvaluateExprOnGpu(state, input, *op.children[0], csite), acc;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                DeviceColumn ri = EvaluateExprOnGpu(state, input, *op.children[i], csite);
                if (ri.dtype != lhs.dtype) ri = CastColumnOnGpu(state, ri, lhs.logical_type);
                DeviceColumn t = EvalBinaryVmOp(state, not_in ? TENZZA_EOP_NOT_EQUAL : TENZZA_EOP_EQUAL, lhs, ri, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                acc = (i == 1u) ? std::move(t) : EvalBinaryVmOp(state, not_in ? TENZZA_EOP_AND : TENZZA_EOP_OR, acc, t, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            }
            return acc;
        }
        if (et == ExpressionType::OPERATOR_TRY && op.children.size() == 1u) {
            plan::ExprCapabilityOptions to; to.reject_volatile = false;
            const bool allow_th = op.children[0] &&
                                  plan::ClassifyExprGpuCapability(*op.children[0], nullptr, to) == plan::ExprGpuCapability::UNSUPPORTED &&
                                  plan::ClassifyExprGpuCapability(op, nullptr, to) == plan::ExprGpuCapability::ALLOWED_MASKED_HOST;
            dyn_dispatch::ScopedAllowMaskedTryHostGuard g(state, allow_th);
            return TryEvalBoundOperatorTryOnGpu(state, input, op, csite);
        }
        throw NotImplementedException("Unsupported BoundOperatorExpression: " + op.ToString());
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        DeviceColumn fast_c;
        if (TryEvalTsDiffIntervalCmpOnGpu(state, input, cmp, csite, fast_c) ||
            TryEvalFusedStringComparisonOnGpu(state, input, cmp, csite, fast_c)) return fast_c;
        const fused_stage_op::FusedStageExecContext sc(state);
        TenzzaExprOp sop = TENZZA_EOP_EQUAL;
        if (fused_stage_op::ResolveStringExecPolicy(sc).allow_transient_dict && cmp.left && cmp.right &&
            cmp.left->return_type.id() == LogicalTypeId::VARCHAR && cmp.right->return_type.id() == LogicalTypeId::VARCHAR &&
            TryMapStandardCompareOp(et, sop)) {
            auto try_td = [&](const Expression &ce, const Expression &le, bool col_lhs, DeviceColumn &oc) -> bool {
                bool cn = false; std::string cs;
                if (!TryExtractConstString(le, cn, cs) || ExprContainsColumnOrBoundRef(le)) return false;
                DeviceColumn cc = EvaluateExprOnGpu(state, input, ce, csite);
                const Value cv = cn ? Value(LogicalType::VARCHAR) : Value(cs);
                if (TryEvalStringCmpConstOnTransientDict(state, cc, sop, cv, col_lhs, oc)) return true;
                DeviceColumn lc = MakeConstantColumnOnGpu(cv, le.return_type, input.row_count, state.device_id);
                oc = EvalBinaryVmOp(state, sop, col_lhs ? cc : lc, col_lhs ? lc : cc, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                return true;
            };
            if (try_td(*cmp.left, *cmp.right, true, fast_c) || try_td(*cmp.right, *cmp.left, false, fast_c)) return fast_c;
        }
        if (ops_detail::TryEvalDirect2ColVarcharCmpOnGpu(state, input, cmp, fast_c)) return fast_c;
        DeviceColumn l = EvaluateExprOnGpu(state, input, *cmp.left, csite), r = EvaluateExprOnGpu(state, input, *cmp.right, csite);
        const bool is_dist = et == ExpressionType::COMPARE_DISTINCT_FROM || et == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        if (l.logical_type.id() == LogicalTypeId::SQLNULL || r.logical_type.id() == LogicalTypeId::SQLNULL) {
            if (!is_dist) return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
            DeviceColumn both = EvalBinaryVmOp(state, TENZZA_EOP_AND,
                                               EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, l, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                                               EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                                               LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            return et == ExpressionType::COMPARE_DISTINCT_FROM ? EvalUnaryVmOp(state, TENZZA_EOP_NOT, both, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL) : std::move(both);
        }
        if (l.dtype != r.dtype) r = CastColumnOnGpu(state, r, l.logical_type);
        if (is_dist) {
            DeviceColumn ln = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, l, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn rn = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn bv = EvalBinaryVmOp(state, TENZZA_EOP_AND, EvalUnaryVmOp(state, TENZZA_EOP_NOT, ln, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                                             EvalUnaryVmOp(state, TENZZA_EOP_NOT, rn, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL), LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn nd = EvalBinaryVmOp(state, TENZZA_EOP_OR, EvalBinaryVmOp(state, TENZZA_EOP_AND, ln, rn, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                                             EvalBinaryVmOp(state, TENZZA_EOP_AND, bv, EvalBinaryVmOp(state, TENZZA_EOP_EQUAL, l, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL), LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                                             LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            return et == ExpressionType::COMPARE_DISTINCT_FROM ? EvalUnaryVmOp(state, TENZZA_EOP_NOT, nd, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL) : std::move(nd);
        }
        if (!TryMapStandardCompareOp(et, sop)) throw NotImplementedException("Unsupported comparison expression: " + cmp.ToString());
        return EvalBinaryVmOp(state, sop, l, r, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        DeviceColumn x = EvaluateExprOnGpu(state, input, *b.input, csite);
        if (x.logical_type.id() == LogicalTypeId::SQLNULL) return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        auto eb = [&](const Expression &e) {
            DeviceColumn c = EvaluateExprOnGpu(state, input, e, csite);
            if (c.logical_type.id() == LogicalTypeId::SQLNULL) return MakeAllNullColumnOnGpu(x.logical_type, input.row_count, state.device_id);
            return (c.dtype != x.dtype) ? CastColumnOnGpu(state, c, x.logical_type) : std::move(c);
        };
        return EvalBinaryVmOp(
            state, TENZZA_EOP_AND,
            EvalBinaryVmOp(state, b.lower_inclusive ? TENZZA_EOP_GREATER_THAN_OR_EQUAL : TENZZA_EOP_GREATER_THAN, x, eb(*b.lower), LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
            EvalBinaryVmOp(state, b.upper_inclusive ? TENZZA_EOP_LESS_THAN_OR_EQUAL : TENZZA_EOP_LESS_THAN, x, eb(*b.upper), LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
            LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        bool sel = ce.IsVolatile() || (ce.else_expr && (ContainsErrorFunction(*ce.else_expr) || ExprCanThrowInCaseBranch(*ce.else_expr)));
        for (size_t i = 0u; !sel && i < ce.case_checks.size(); ++i) {
            const BoundCaseCheck &chk = ce.case_checks[i];
            if ((chk.then_expr && (ContainsErrorFunction(*chk.then_expr) || ExprCanThrowInCaseBranch(*chk.then_expr))) ||
                ((i > 0u || input.has_filter_bitmask) && chk.when_expr && ExprCanThrowInCaseBranch(*chk.when_expr))) sel = true;
        }
        if (sel) {
            DeviceColumn rem = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count, state.device_id);
            DeviceColumn acc = MakeAllNullColumnOnGpu(ce.return_type, input.row_count, state.device_id);
            for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
                const BoundCaseCheck &chk = ce.case_checks[i];
                DeviceColumn cond = (i == 0u && !input.has_filter_bitmask)
                                        ? EvaluateExprOnGpu(state, input, *chk.when_expr, csite)
                                        : EvaluateSelectedBranch(state, input, *chk.when_expr, rem, LogicalType::BOOLEAN, csite);
                if (cond.dtype != TENZZA_DTYPE_BOOL) cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
                DeviceColumn act = EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, cond, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                acc = EvalCaseWhenVmOp(state, act, EvaluateSelectedBranch(state, input, *chk.then_expr, act, ce.return_type, csite), acc, ce.return_type);
                rem = EvalBinaryVmOp(state, TENZZA_EOP_AND, rem, EvalUnaryVmOp(state, TENZZA_EOP_NOT, act, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL), LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            }
            return ce.else_expr ? EvalCaseWhenVmOp(state, rem, EvaluateSelectedBranch(state, input, *ce.else_expr, rem, ce.return_type, csite), acc, ce.return_type) : std::move(acc);
        }
        if (ce.return_type.id() == LogicalTypeId::VARCHAR && (ce.case_checks.size() >= 2u || !input.has_filter_bitmask)) {
            DeviceColumn cr; if (TryEvalVarcharCaseWhenOnGpu(state, input, ce, csite, cr)) return cr;
        }
        if (ce.return_type.id() == LogicalTypeId::VARCHAR && ce.case_checks.size() == 1u) {
            const BoundCaseCheck &chk = ce.case_checks[0];
            DeviceColumn cond = EvaluateExprOnGpu(state, input, *chk.when_expr, csite);
            if (cond.dtype != TENZZA_DTYPE_BOOL) cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            bool tn = false, en = true; std::string tl, el;
            const bool t_lit = TryExtractConstString(*chk.then_expr, tn, tl) && (tn || tl.size() <= TENZZA_EXPR_CONST_STRING_POOL_BYTES);
            const bool e_lit = !ce.else_expr || (TryExtractConstString(*ce.else_expr, en, el) && (en || el.size() <= TENZZA_EXPR_CONST_STRING_POOL_BYTES));
            if (t_lit && e_lit && ((tn ? 0u : tl.size()) + (en ? 0u : el.size()) <= TENZZA_EXPR_CONST_STRING_POOL_BYTES)) {
                return EvalCaseWhenVarcharLitVmOp(state, cond, nullptr, true, tn, tl, true, en, el, ce.return_type);
            }
            if (!t_lit && e_lit) {
                DeviceColumn tv = EvalCaseVarcharArm(state, input, *chk.then_expr, ce.return_type, cond, false, csite);
                return EvalCaseWhenVarcharLitVmOp(state, cond, &tv, false, en, el, false, false, std::string(), ce.return_type);
            }
            if (t_lit && !e_lit) {
                DeviceColumn ev = EvalCaseVarcharArm(state, input, *ce.else_expr, ce.return_type, cond, true, csite);
                return EvalCaseWhenVarcharLitVmOp(state, cond, &ev, true, tn, tl, false, false, std::string(), ce.return_type);
            }
            DeviceColumn tv = EvalCaseVarcharArm(state, input, *chk.then_expr, ce.return_type, cond, false, csite);
            DeviceColumn ev = EvalCaseVarcharArm(state, input, *ce.else_expr, ce.return_type, cond, true, csite);
            return EvalCaseWhenVmOp(state, cond, tv, ev, ce.return_type);
        }
        DeviceColumn acc = ce.else_expr ? EvaluateExprOnGpu(state, input, *ce.else_expr, csite)
                                        : MakeAllNullColumnOnGpu(ce.return_type, input.row_count, state.device_id);
        if (acc.logical_type != ce.return_type) acc = CastColumnOnGpu(state, acc, ce.return_type);
        for (size_t rev = ce.case_checks.size(); rev > 0u; --rev) {
            const BoundCaseCheck &chk = ce.case_checks[rev - 1u];
            DeviceColumn cond = EvaluateExprOnGpu(state, input, *chk.when_expr, csite);
            if (cond.dtype != TENZZA_DTYPE_BOOL) cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            acc = EvalCaseWhenVmOp(state, cond, EvalCaseVarcharArm(state, input, *chk.then_expr, ce.return_type, cond, false, csite), acc, ce.return_type);
        }
        return acc;
    }
    case ExpressionClass::BOUND_FUNCTION:
        return EvaluateFunctionRecursiveOnGpu(state, input, expr.Cast<BoundFunctionExpression>(), csite);
    default:
        throw NotImplementedException("Unsupported expression class in GPU evaluator: " + expr.ToString());
    }
}

} // namespace

using namespace expr_eval_detail;

bool TryEvalDictCaseIn(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr, ExprLoweringSite site, DeviceColumn &out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        (expr.GetExpressionType() != ExpressionType::COMPARE_IN && expr.GetExpressionType() != ExpressionType::COMPARE_NOT_IN)) return false;
    const auto &op = expr.Cast<BoundOperatorExpression>();
    if (op.children.size() < 2u || !op.children[0] || op.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = op.children[0]->Cast<BoundFunctionExpression>();
    const auto name = CanonicalFuncName(fn); size_t slot = 0u;
    if ((name != "lower" && name != "upper") || fn.children.size() != 1u || !fn.children[0] ||
        !fused_stage_op::ResolveBoundColSlot(input, *fn.children[0], slot) || !input.columns[slot].IsDirectStoreRef()) return false;
    for (size_t idx = 1u; idx < op.children.size(); ++idx) if (!op.children[idx] || op.children[idx]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    DeviceColumn dict;
    return TryEvalTransientDictStringChainOnGpu(state, input, fn, site, dict) && dict.IsTransientDict() &&
           TryEvalInListOnGpu(state, input, op, site, out, &dict);
}

DeviceColumn EvaluateExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const Expression &expr, ExprLoweringSite site) {
    CheckNonBinaryCollationOrThrow(expr);
    dyn_dispatch::ScopedActiveFilterMaskGuard active_mask_guard(state, input);
    if (input.row_count == 0ULL) {
        TenzzaDType odt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(expr.return_type, odt)) {
            throw NotImplementedException("Unsupported expression output type: " + expr.return_type.ToString());
        }
        return AllocateDeviceColumn(expr.return_type, odt, 0ULL, 0ULL, true, state.device_id);
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_CONSTANT) {
        return EvaluateExprRecursiveOnGpu(state, input, expr, site);
    }
    if (state.forced_variant != "expr.e3_bytecode_vm" && state.forced_variant != "expr.e4_microtile" &&
        state.forced_variant != "expr.e5_jit") {
        TenzzaDType fdt = TENZZA_DTYPE_I64; Value fv;
        if (expr.IsFoldable() && expr.IsScalar() && !expr.IsVolatile() && !expr.HasParameter() && !expr.HasSubquery() &&
            !ContainsErrorFunction(expr) && !ExprContainsColumnOrBoundRef(expr) &&
            (expr.return_type.id() == LogicalTypeId::SQLNULL || TryMapLogicalTypeToBridgeDType(expr.return_type, fdt)) &&
            ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, expr, fv)) {
            DeviceColumn fc = MakeConstantColumnOnGpu(fv, expr.return_type, input.row_count, state.device_id);
            state.RecordKernelLaunch(1ULL); return fc;
        }
    }
    DeviceColumn cr;
    if (TryEvalChunkedFixedExprOnGpu(state, input, expr, site, cr)) return cr;
    try {
        DeviceColumn fr;
        if (TryEvalViaExprProgramLowerer(state, input, expr, site, fr)) return fr;
        return EvaluateExprRecursiveOnGpu(state, input, expr, site);
    } catch (const FlatVarcharOverflowException &) {
        if (TryEvalChunkedFixedExprOnGpuFallback(state, input, expr, site, cr)) return cr;
        throw;
    }
}

} // namespace tenzza
} // namespace duckdb
