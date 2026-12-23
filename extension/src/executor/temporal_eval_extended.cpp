// SPDX-License-Identifier: Apache-2.0
// Extended temporal expression validation and recursive GPU evaluation helpers.
// Strict -std=c++11.

#include "executor/temporal_eval_extended.hpp"

#include "abi/m6_longtail_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval_internal.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <limits>

namespace duckdb {
namespace tenzza {

namespace {

bool IsTemporalExtractOrTruncFuncName(const std::string &lname, size_t arity) {
    if (arity == 1u) {
        const std::string nu = expr_lower_detail::NormalizeDatePartUnit(lname);
        return nu == "year" || nu == "quarter" || nu == "month" || nu == "day" ||
               nu == "hour" || nu == "minute" || nu == "second" || nu == "millisecond" ||
               nu == "microsecond" || nu == "dow" || nu == "isodow" || nu == "doy" ||
               nu == "week" || nu == "isoyear" || nu == "yearweek" || nu == "decade" ||
               nu == "century" || nu == "millennium" || nu == "epoch" || nu == "julian" ||
               nu == "era" || lname == "last_day";
    }
    if (arity == 2u) {
        return lname == "date_part" || lname == "datepart" || lname == "extract" ||
               lname == "date_trunc" || lname == "datetrunc" || lname == "time_bucket" ||
               lname == "+" || lname == "-";
    }
    if (arity == 3u) {
        return lname == "date_diff" || lname == "datediff" || lname == "time_bucket";
    }
    return false;
}

} // namespace

bool ValidateDateTruncForExec(const BoundFunctionExpression &fn, std::string &fail_reason) {
    bool supported = false;
    if (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        (fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP ||
         fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
         fn.children[1]->return_type.id() == LogicalTypeId::DATE)) {
        bool unit_null = false;
        std::string unit_str;
        if (expr_lower_detail::TryExtractConstVarchar(*fn.children[0], unit_null, unit_str)) {
            const LogicalTypeId rid = fn.return_type.id();
            const LogicalTypeId arg_id = fn.children[1]->return_type.id();
            if (unit_null) {
                supported = (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP ||
                             rid == LogicalTypeId::TIMESTAMP_TZ);
            } else {
                const std::string lu = expr_lower_detail::NormalizeDatePartUnit(unit_str);
                const bool sub_sec = (lu == "microsecond" || lu == "millisecond");
                const bool sub_day = (lu == "second" || lu == "minute" || lu == "hour");
                const bool day_to_year =
                    (lu == "day" || lu == "week" || lu == "month" || lu == "quarter" ||
                     lu == "year");
                const bool multi_year =
                    (lu == "decade" || lu == "century" || lu == "millennium");
                if (arg_id == LogicalTypeId::TIMESTAMP_TZ) {
                    if (sub_sec && rid == LogicalTypeId::TIMESTAMP_TZ) {
                        supported = true;
                    } else if ((sub_day || day_to_year || multi_year) &&
                               rid == LogicalTypeId::TIMESTAMP_TZ &&
                               GetM6LongTailApi().eval_tzdb_zone != nullptr) {
                        supported = true;
                    }
                } else if (sub_sec) {
                    supported =
                        (arg_id == LogicalTypeId::TIMESTAMP && rid == LogicalTypeId::TIMESTAMP) ||
                        (arg_id == LogicalTypeId::DATE &&
                         (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP));
                } else if (sub_day && rid == LogicalTypeId::TIMESTAMP) {
                    supported = true;
                } else if ((day_to_year || multi_year) &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    supported = true;
                }
            }
        }
    }
    if (!supported) {
        fail_reason =
            "UNSUPPORTED_DATE_TRUNC: unsupported DATE_TRUNC unit or argument/return type";
        return false;
    }
    return true;
}

bool ValidateTimeBucketForExec(const BoundFunctionExpression &fn, bool &matched,
                               std::vector<size_t> &child_indices_to_validate,
                               std::string &fail_reason) {
    matched = false;
    child_indices_to_validate.clear();
    if ((fn.children.size() != 2u && fn.children.size() != 3u) ||
        !fn.children[0] || !fn.children[1]) {
        return true;
    }
    const LogicalTypeId sid = fn.children[1]->return_type.id();
    const LogicalTypeId rid = fn.return_type.id();
    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP) || rid != sid) {
        return true;
    }
    bool iv_null = false;
    interval_t iv;
    if (!expr_lower_detail::TryExtractConstInterval(*fn.children[0], iv_null, iv)) {
        return true;
    }
    if (!iv_null) {
        int64_t bucket_us = 0LL;
        const bool is_micros =
            (iv.months == 0 && expr_lower_detail::TryIntervalFixedMicros(iv.days, iv.micros, bucket_us) &&
             bucket_us > 0LL);
        const bool is_months = (iv.months > 0 && iv.days == 0 && iv.micros == 0);
        if (!is_micros && !is_months) {
            fail_reason = "UNSUPPORTED_TIME_BUCKET: bucket interval must be positive pure-micros or pure-months";
            return false;
        }
    }

    child_indices_to_validate.push_back(1u);
    if (fn.children.size() == 3u && fn.children[2]) {
        const LogicalTypeId id2 = fn.children[2]->return_type.id();
        if (id2 == LogicalTypeId::INTERVAL) {
            bool off_null = false;
            interval_t off_iv;
            int64_t off_us = 0LL;
            if (!expr_lower_detail::TryExtractConstInterval(*fn.children[2], off_null, off_iv)) {
                return true;
            }
            if (!off_null) {
                if (!expr_lower_detail::TryIntervalFixedMicros(off_iv.days, off_iv.micros, off_us)) {
                    return true;
                }
                if (!iv_null && iv.months > 0 && sid == LogicalTypeId::DATE &&
                    off_iv.micros != 0LL) {
                    return true;
                }
            }
        } else if (id2 == sid) {
            child_indices_to_validate.push_back(2u);
        } else {
            return true;
        }
    }
    matched = true;
    return true;
}

namespace {

bool RunTzdbConvertOnGpu(ExecRuntimeState &state, const DeviceColumn &src, int32_t op_kind,
                         const std::string &zone, const LogicalType &out_type,
                         DeviceColumn &out_col) {
    const auto evaluate = GetM6LongTailApi().eval_tzdb_zone;
    if (!evaluate || !GetPrimitivesApi().device_free || src.host_source ||
        src.dtype != TENZZA_DTYPE_I64 || !src.IsFlat()) {
        return false;
    }
    TenzzaTzdbEvalSpec spec = {};
    spec.op_kind = op_kind;
    spec.h_tz_name = zone.c_str();
    spec.tz_name_len = static_cast<uint32_t>(zone.size());
    const TenzzaColumnView view = src.MakeView();
    DeviceColumn result = AllocateDeviceColumn(out_type, TENZZA_DTYPE_I64, src.row_count, 0ULL,
                                               view.d_valid_bits != nullptr, state.device_id);
    TenzzaColumnView dst = result.MakeMutableView();
    const int32_t status = evaluate(&view, &spec, &dst, state.device_id);
    if (status == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return false;
    }
    if (status != TENZZA_EXPR_OK) {
        if (state.exec_ctx.client.interrupted) {
            throw InterruptException();
        }
        throw InvalidInputException("tzdb_zone failed (engine status %d)", status);
    }
    if (dst.row_count != src.row_count || (dst.has_nulls && !dst.d_valid_bits)) {
        throw InternalException("Invalid column returned by tzdb_zone");
    }
    result.has_nulls = (dst.has_nulls != 0);
    result.byte_count = dst.byte_count;
    out_col = std::move(result);
    return true;
}

bool TryEvalMultiYearTimestamptzDateTruncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                               const BoundFunctionExpression &fn,
                                               ExprLoweringSite site, DeviceColumn &out_col) {
    ClientContext &client = state.exec_ctx.client;
    Value setting;
    if (!client.TryGetCurrentSetting("TimeZone", setting) || setting.IsNull()) {
        return false;
    }
    const std::string zone = setting.GetValue<std::string>();
    if (zone.empty() || zone.size() > std::numeric_limits<uint32_t>::max() ||
        zone.find('\0') != std::string::npos) {
        return false;
    }
    if (client.TryGetCurrentSetting("Calendar", setting) && !setting.IsNull() &&
        StringUtil::Lower(setting.GetValue<std::string>()) != "gregorian") {
        return false;
    }
    if (!GetM6LongTailApi().eval_tzdb_zone || !GetPrimitivesApi().device_free) {
        return false;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    if (src.host_source || src.dtype != TENZZA_DTYPE_I64) {
        return false;
    }
    if (src.IsGpuColumnStoreRef()) {
        src = MaterializeStoreRefToFlatOnGpu(src, state.device_id);
    }
    if (!src.IsFlat() || src.row_count != input.row_count) {
        return false;
    }
    DeviceColumn local_ts;
    if (!RunTzdbConvertOnGpu(state, src, TENZZA_TZ_TO_LOCAL_TS, zone, LogicalType::TIMESTAMP,
                             local_ts)) {
        return false;
    }
    vector<unique_ptr<Expression>> local_children;
    local_children.reserve(2u);
    local_children.push_back(fn.children[0]->Copy());
    local_children.push_back(make_uniq<BoundReferenceExpression>(LogicalType::TIMESTAMP, 0u));
    unique_ptr<FunctionData> bind_copy = fn.bind_info ? fn.bind_info->Copy() : nullptr;
    BoundFunctionExpression local_fn(LogicalType::TIMESTAMP, fn.function,
                                     std::move(local_children), std::move(bind_copy),
                                     fn.is_operator);
    ExprLoweringOptions opts;
    opts.site = site;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(local_fn, opts);
    if (!lowered.ok || !lowered.string_ops.empty() || lowered.inputs.size() != 1u ||
        !lowered.inputs[0].is_bound_ref || lowered.inputs[0].ref_index != 0u) {
        return false;
    }
    std::vector<const DeviceColumn *> local_ptrs(1u, &local_ts);
    DeviceColumn trunc_local =
        RunCompiledProgramOnGpu(state, lowered.program, local_ptrs, LogicalType::TIMESTAMP);
    if (trunc_local.IsGpuColumnStoreRef()) {
        trunc_local = MaterializeStoreRefToFlatOnGpu(trunc_local, state.device_id);
    }
    if (!RunTzdbConvertOnGpu(state, trunc_local, TENZZA_TZ_FROM_LOCAL_TS, zone, fn.return_type,
                             out_col)) {
        return false;
    }
    state.RecordVariant("tzdb_zone", "expr");
    state.RecordKernelLaunch(2ULL);
    return true;
}

} // namespace

bool TryEvalExtendedTemporalFunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const BoundFunctionExpression &fn,
                                          const std::string &lname, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    if (!IsTemporalExtractOrTruncFuncName(lname, fn.children.size())) {
        return false;
    }
    // Handle DATE_TRUNC('decade'/'century'/'millennium', TIMESTAMPTZ) -> TIMESTAMPTZ via
    // GPU tzdb TO_LOCAL_TS -> GPU calendar multi-year truncate -> GPU tzdb FROM_LOCAL_TS.
    if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ &&
        fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        bool u_null = false;
        std::string u_str;
        if (expr_lower_detail::TryExtractConstVarchar(*fn.children[0], u_null, u_str) && !u_null) {
            const std::string lu = expr_lower_detail::NormalizeDatePartUnit(u_str);
            if (lu == "decade" || lu == "century" || lu == "millennium") {
                return TryEvalMultiYearTimestamptzDateTruncOnGpu(state, input, fn, site, out_col);
            }
        }
    }
    // Restrict '+' / '-' here strictly to DATE-DATE, DATE +/- signed integer, and
    // DATE|TIMESTAMP +/- const INTERVAL so normal numeric arithmetic stays on its existing path.
    if (lname == "+" || lname == "-") {
        if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
        const LogicalTypeId l_id = fn.children[0]->return_type.id();
        const LogicalTypeId r_id = fn.children[1]->return_type.id();
        const LogicalTypeId ret_id = fn.return_type.id();
        const bool is_date_sub_date =
            (lname == "-" && l_id == LogicalTypeId::DATE && r_id == LogicalTypeId::DATE &&
             ret_id == LogicalTypeId::BIGINT);
        const bool is_date_int =
            (ret_id == LogicalTypeId::DATE &&
             ((l_id == LogicalTypeId::DATE && fn.children[1]->return_type.IsIntegral()) ||
              (lname == "+" && r_id == LogicalTypeId::DATE &&
               fn.children[0]->return_type.IsIntegral())));
        bool is_temporal_const_interval = false;
        if (ret_id == LogicalTypeId::TIMESTAMP || ret_id == LogicalTypeId::DATE) {
            const Expression *t_arg = nullptr;
            const Expression *iv_arg = nullptr;
            if ((l_id == LogicalTypeId::DATE || l_id == LogicalTypeId::TIMESTAMP) &&
                r_id == LogicalTypeId::INTERVAL) {
                t_arg = fn.children[0].get();
                iv_arg = fn.children[1].get();
            } else if (lname == "+" && l_id == LogicalTypeId::INTERVAL &&
                       (r_id == LogicalTypeId::DATE || r_id == LogicalTypeId::TIMESTAMP)) {
                t_arg = fn.children[1].get();
                iv_arg = fn.children[0].get();
            }
            if (t_arg != nullptr && iv_arg != nullptr) {
                bool iv_null = false;
                interval_t iv;
                int64_t total_us = 0LL;
                if (expr_lower_detail::TryExtractConstInterval(*iv_arg, iv_null, iv) &&
                    (iv_null ||
                     (expr_lower_detail::TryIntervalFixedMicros(iv.days, iv.micros, total_us) &&
                      (ret_id == LogicalTypeId::TIMESTAMP ||
                       (t_arg->return_type.id() == LogicalTypeId::DATE && iv.micros == 0LL))))) {
                    is_temporal_const_interval = true;
                }
            }
        }
        if (!is_date_sub_date && !is_date_int && !is_temporal_const_interval) {
            return false;
        }
    }

    // Build a 1-level synthetic BoundFunctionExpression where constant unit / INTERVAL children
    // remain copied constants and runtime children become BoundReferenceExpressions over already
    // evaluated GPU DeviceColumns.
    vector<unique_ptr<Expression>> synth_children;
    std::vector<DeviceColumn> eval_cols;
    synth_children.reserve(fn.children.size());
    eval_cols.reserve(fn.children.size());

    for (size_t i = 0; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        const Expression &child = *fn.children[i];
        bool keep_const = false;
        if (i == 0u &&
            (lname == "date_part" || lname == "datepart" || lname == "extract" ||
             lname == "date_trunc" || lname == "datetrunc" ||
             lname == "date_diff" || lname == "datediff")) {
            bool u_null = false;
            std::string u_str;
            if (!expr_lower_detail::TryExtractConstVarchar(child, u_null, u_str)) {
                return false;
            }
            keep_const = true;
        } else if ((lname == "time_bucket" && (i == 0u || i == 2u) &&
                    child.return_type.id() == LogicalTypeId::INTERVAL) ||
                   ((lname == "+" || lname == "-") &&
                    child.return_type.id() == LogicalTypeId::INTERVAL)) {
            bool iv_null = false;
            interval_t iv;
            if (!expr_lower_detail::TryExtractConstInterval(child, iv_null, iv)) {
                return false;
            }
            keep_const = true;
        }

        if (keep_const) {
            synth_children.push_back(child.Copy());
        } else {
            const idx_t ref_idx = static_cast<idx_t>(eval_cols.size());
            eval_cols.push_back(EvaluateExprOnGpu(state, input, child, site));
            synth_children.push_back(make_uniq<BoundReferenceExpression>(child.return_type, ref_idx));
        }
    }

    unique_ptr<FunctionData> bind_copy = fn.bind_info ? fn.bind_info->Copy() : nullptr;
    BoundFunctionExpression synth_fn(fn.return_type, fn.function, std::move(synth_children),
                                     std::move(bind_copy), fn.is_operator);

    ExprLoweringOptions opts;
    opts.site = site;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(synth_fn, opts);
    if (!lowered.ok || !lowered.string_ops.empty()) {
        return false;
    }

    std::vector<const DeviceColumn *> col_ptrs;
    col_ptrs.reserve(lowered.inputs.size());
    for (size_t i = 0; i < lowered.inputs.size(); ++i) {
        if (!lowered.inputs[i].is_bound_ref || lowered.inputs[i].ref_index >= eval_cols.size()) {
            return false;
        }
        col_ptrs.push_back(&eval_cols[lowered.inputs[i].ref_index]);
    }
    out_col = RunCompiledProgramOnGpu(state, lowered.program, col_ptrs, fn.return_type);
    return true;
}

} // namespace tenzza
} // namespace duckdb
