// SPDX-License-Identifier: Apache-2.0
// Extended temporal expression validation and recursive GPU evaluation helpers.
// Strict -std=c++11.

#include "executor/temporal_eval_extended.hpp"

#include "abi/m6_longtail_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval_internal.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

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
                    } else if ((sub_day || day_to_year) && rid == LogicalTypeId::TIMESTAMP_TZ &&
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

bool TryEvalExtendedTemporalFunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const BoundFunctionExpression &fn,
                                          const std::string &lname, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    if (!IsTemporalExtractOrTruncFuncName(lname, fn.children.size())) {
        return false;
    }
    // Restrict '+' / '-' here strictly to DATE-DATE and DATE +/- signed integer so normal numeric
    // or interval arithmetic continues through its existing path cleanly.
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
        if (!is_date_sub_date && !is_date_int) {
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
        } else if (lname == "time_bucket" && (i == 0u || i == 2u) &&
                   child.return_type.id() == LogicalTypeId::INTERVAL) {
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
