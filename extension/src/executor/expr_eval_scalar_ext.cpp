// SPDX-License-Identifier: Apache-2.0
// Compiled GPU scalar, string, temporal, format, cast, and regex extension
// evaluator (table-driven DynScalarOpSpec dispatch; replaces inline R7/R8 headers).
// Strict -std=c++11.

#include "executor/expr_eval_dyn_dispatch.hpp"

#include "abi/column_bridge.hpp"
#include "abi/m6_longtail_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace expr_eval_detail {
bool TryEvalDynamicScalarFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, const std::string &lname,
                                   ExprLoweringSite site, DeviceColumn &out_col);
bool TryEvalSimilarToOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                           const BoundFunctionExpression &fn, const std::string &lname,
                           ExprLoweringSite site, DeviceColumn &out_col);
} // namespace expr_eval_detail

namespace dyn_dispatch {

using namespace expr_eval_detail;
using fused_stage_op::AdoptRawViewToOwnedColumnOnGpu;
using fused_stage_op::ScopedRawViewGuard;
using fused_stage_op::TryExtractConstVarcharOpt;

namespace {

enum MathExtSubOp : uint32_t {
    kMathSinh = 1u, kMathCosh = 2u, kMathTanh = 3u, kMathAsinh = 4u, kMathAcosh = 5u,
    kMathAtanh = 6u, kMathCot = 7u, kMathEven = 8u, kMathGamma = 9u, kMathLgamma = 10u,
    kMathSignbit = 11u, kMathNextafter = 12u, kMathFdiv = 13u, kMathRoundFloatDyn = 14u,
    kMathFactorial = 15u, kMathGcd = 16u, kMathLcm = 17u, kMathRoundIntDyn = 18u,
    kMathSignAny = 19u, kMathDecFloor = 20u, kMathDecCeil = 21u, kMathDecTrunc = 22u,
    kMathDecRound = 23u, kMathTemporalIsFinite = 24u, kMathTemporalIsInf = 25u,
    kMathIntervalExtract = 26u, kMathTsAddDynInterval = 27u
};

template <typename V>
struct StateSlotMap {
    std::atomic<uint32_t> active;
    std::mutex mu;
    std::vector<std::pair<const ExecRuntimeState *, V>> entries;
    StateSlotMap() : active(0u) {}
    V Get(const ExecRuntimeState &s, V empty_v) {
        if (active.load(std::memory_order_acquire) == 0u) return empty_v;
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0u; i < entries.size(); ++i) if (entries[i].first == &s) return entries[i].second;
        return empty_v;
    }
    V Swap(const ExecRuntimeState &s, V next_v, V empty_v) {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0u; i < entries.size(); ++i) {
            if (entries[i].first != &s) continue;
            V prev = entries[i].second;
            if (next_v == empty_v) { entries[i] = entries.back(); entries.pop_back(); active.fetch_sub(1u, std::memory_order_release); }
            else entries[i].second = next_v;
            return prev;
        }
        if (next_v != empty_v) { entries.push_back(std::make_pair(&s, next_v)); active.fetch_add(1u, std::memory_order_release); }
        return empty_v;
    }
    void AddDelta(const ExecRuntimeState &s, int delta) {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0u; i < entries.size(); ++i) {
            if (entries[i].first != &s) continue;
            if ((entries[i].second += delta) <= 0) { entries[i] = entries.back(); entries.pop_back(); active.fetch_sub(1u, std::memory_order_release); }
            return;
        }
        if (delta > 0) { entries.push_back(std::make_pair(&s, delta)); active.fetch_add(1u, std::memory_order_release); }
    }
};

StateSlotMap<const DeviceTable *> g_active_masks;
StateSlotMap<int> g_try_host_depths;

bool FinishCastIfNeeded(ExecRuntimeState &state, DeviceColumn &res, const LogicalType &target,
                        DeviceColumn &out_col) {
    out_col = (res.logical_type == target) ? std::move(res) : CastColumnOnGpu(state, res, target);
    return true;
}

bool CheckDynArgType(const LogicalType &ct, const LogicalType &rt, uint8_t kind) {
    const LogicalTypeId id = ct.id();
    switch (static_cast<DynArgKind>(kind)) {
    case DYN_ARG_NONE: case DYN_ARG_ANY_TO_F64: case DYN_ARG_ANY_PASSTHROUGH: return true;
    case DYN_ARG_VARCHAR: return id == LogicalTypeId::VARCHAR;
    case DYN_ARG_VARCHAR_OR_BLOB: return id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BLOB;
    case DYN_ARG_BLOB: return id == LogicalTypeId::BLOB;
    case DYN_ARG_DYN_INT: return IsDynamicIntArgType(ct);
    case DYN_ARG_INT_ANY: case DYN_ARG_INT_TO_I32_OR_I64: return ct.IsIntegral();
    case DYN_ARG_INT_OR_HUGE: return IsIntOrHugeIntLogicalType(id);
    case DYN_ARG_UINT_OR_HUGE:
        return id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
               id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT ||
               id == LogicalTypeId::HUGEINT || id == LogicalTypeId::UHUGEINT;
    case DYN_ARG_INT_NO_HUGE:
        return ct.IsIntegral() && id != LogicalTypeId::HUGEINT && id != LogicalTypeId::UHUGEINT;
    case DYN_ARG_F64: return id == LogicalTypeId::DOUBLE;
    case DYN_ARG_FLOAT_OR_F64: return id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE;
    case DYN_ARG_SAME_AS_RET: return ct == rt;
    case DYN_ARG_SIGN_ANY:
        return id == LogicalTypeId::DECIMAL || id == LogicalTypeId::HUGEINT ||
               id == LogicalTypeId::UHUGEINT || ct.IsIntegral() ||
               id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE;
    case DYN_ARG_TEMPORAL_FINITE:
        return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
               id == LogicalTypeId::TIMESTAMP_TZ;
    default: return false;
    }
}

bool ResolveDynRetType(const LogicalType &rt, uint8_t ret_kind, LogicalType &gpu_ltype_out,
                       TenzzaDType &gpu_dt_out) {
    const LogicalTypeId rid = rt.id();
    struct FixedRet { uint8_t rk; LogicalTypeId lid; TenzzaDType dt; };
    static const FixedRet kFixed[] = {
        {DYN_RET_VARCHAR, LogicalTypeId::VARCHAR, TENZZA_DTYPE_VARCHAR},
        {DYN_RET_BLOB, LogicalTypeId::BLOB, TENZZA_DTYPE_VARCHAR},
        {DYN_RET_BOOL, LogicalTypeId::BOOLEAN, TENZZA_DTYPE_BOOL},
        {DYN_RET_I8, LogicalTypeId::TINYINT, TENZZA_DTYPE_I8},
        {DYN_RET_I32, LogicalTypeId::INTEGER, TENZZA_DTYPE_I32},
        {DYN_RET_U64, LogicalTypeId::UBIGINT, TENZZA_DTYPE_U64},
        {DYN_RET_U128, LogicalTypeId::UHUGEINT, TENZZA_DTYPE_I128},
        {DYN_RET_I128, LogicalTypeId::HUGEINT, TENZZA_DTYPE_I128},
        {DYN_RET_F64, LogicalTypeId::DOUBLE, TENZZA_DTYPE_F64},
        {DYN_RET_TIME, LogicalTypeId::TIME, TENZZA_DTYPE_I64},
        {DYN_RET_TS_NS, LogicalTypeId::TIMESTAMP_NS, TENZZA_DTYPE_I64},
        {DYN_RET_TS_TZ, LogicalTypeId::TIMESTAMP_TZ, TENZZA_DTYPE_I64}};
    for (size_t i = 0u; i < sizeof(kFixed) / sizeof(kFixed[0]); ++i) {
        if (ret_kind == kFixed[i].rk) {
            if (rid != kFixed[i].lid) return false;
            gpu_ltype_out = rt;
            gpu_dt_out = kFixed[i].dt;
            return true;
        }
    }
    if (ret_kind == DYN_RET_I64_CAST_INT || ret_kind == DYN_RET_INT_NO_HUGE_I64) {
        if (!rt.IsIntegral() || (ret_kind == DYN_RET_INT_NO_HUGE_I64 &&
                                 (rid == LogicalTypeId::HUGEINT || rid == LogicalTypeId::UHUGEINT))) {
            return false;
        }
        gpu_ltype_out = LogicalType::BIGINT;
        gpu_dt_out = TENZZA_DTYPE_I64;
        return true;
    }
    if (ret_kind == DYN_RET_FLOAT_OR_F64) {
        if (rid != LogicalTypeId::FLOAT && rid != LogicalTypeId::DOUBLE) return false;
        gpu_ltype_out = rt;
        gpu_dt_out = (rid == LogicalTypeId::FLOAT) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
        return true;
    }
    if (ret_kind == DYN_RET_ROUND_DYN_TYPE) {
        if (rid != LogicalTypeId::FLOAT && rid != LogicalTypeId::DOUBLE &&
            rid != LogicalTypeId::TINYINT && rid != LogicalTypeId::SMALLINT &&
            rid != LogicalTypeId::INTEGER && rid != LogicalTypeId::BIGINT) {
            return false;
        }
        gpu_ltype_out = rt;
        return TryMapLogicalTypeToBridgeDType(rt, gpu_dt_out);
    }
    return false;
}

enum TemporalUnitDomain : uint8_t {
    TUNIT_INTERVAL = 0, TUNIT_TIME = 1, TUNIT_TS_RES = 2, TUNIT_DATE_DIFF = 3
};

uint8_t ResolveTemporalUnitCode(const std::string &u_raw, TemporalUnitDomain domain) {
    const std::string u = StringUtil::Lower(u_raw);
    struct UnitEntry { const char *canon; uint8_t c[4]; };
    static const UnitEntry kUnits[] = {
        {"year", {1, 0, 1, 1}}, {"month", {2, 0, 2, 2}}, {"quarter", {3, 0, 7, 3}},
        {"decade", {4, 0, 4, 0}}, {"century", {5, 0, 5, 0}}, {"millennium", {6, 0, 6, 0}},
        {"day", {7, 0, 3, 5}}, {"dayofmonth", {7, 0, 3, 0}}, {"week", {0, 0, 11, 4}},
        {"dow", {0, 0, 8, 0}}, {"isodow", {0, 0, 9, 0}}, {"doy", {0, 0, 10, 0}},
        {"isoyear", {0, 0, 12, 0}}, {"hour", {8, 1, 13, 6}}, {"minute", {9, 2, 14, 7}},
        {"second", {10, 3, 15, 8}}, {"millisecond", {11, 4, 16, 9}},
        {"microsecond", {12, 5, 17, 10}}, {"nanosecond", {13, 0, 0, 0}},
        {"epoch", {14, 6, 18, 0}}, {"epoch_ms", {15, 0, 19, 0}},
        {"epoch_us", {16, 0, 20, 0}}, {"epoch_ns", {17, 0, 21, 0}}};
    struct AliasEntry { const char *a, *c; };
    static const AliasEntry kAliases[] = {
        {"years", "year"}, {"y", "year"}, {"yr", "year"}, {"yrs", "year"},
        {"months", "month"}, {"mon", "month"}, {"mons", "month"}, {"quarters", "quarter"},
        {"decades", "decade"}, {"centuries", "century"}, {"millennia", "millennium"},
        {"millenniums", "millennium"}, {"days", "day"}, {"d", "day"}, {"weeks", "week"},
        {"dayofweek", "dow"}, {"dayofyear", "doy"}, {"hours", "hour"}, {"h", "hour"},
        {"hr", "hour"}, {"hrs", "hour"}, {"minutes", "minute"}, {"min", "minute"},
        {"mins", "minute"}, {"seconds", "second"}, {"s", "second"}, {"sec", "second"},
        {"secs", "second"}, {"milliseconds", "millisecond"}, {"ms", "millisecond"},
        {"msec", "millisecond"}, {"msecs", "millisecond"}, {"microseconds", "microsecond"},
        {"us", "microsecond"}, {"usec", "microsecond"}, {"usecs", "microsecond"},
        {"nanoseconds", "nanosecond"}, {"ns", "nanosecond"}, {"nsec", "nanosecond"},
        {"nsecs", "nanosecond"}, {"milliseconds_since_epoch", "epoch_ms"},
        {"microseconds_since_epoch", "epoch_us"}, {"nanoseconds_since_epoch", "epoch_ns"}};
    const char *key = u.c_str();
    for (size_t i = 0u; i < sizeof(kAliases) / sizeof(kAliases[0]); ++i) {
        if (u == kAliases[i].a) { key = kAliases[i].c; break; }
    }
    for (size_t i = 0u; i < sizeof(kUnits) / sizeof(kUnits[0]); ++i) {
        if (std::strcmp(key, kUnits[i].canon) == 0) return kUnits[i].c[domain];
    }
    return 0u;
}

uint8_t MapToIntervalUnit(const std::string &fn_name, int64_t *year_scale_out = nullptr) {
    if (year_scale_out) *year_scale_out = 1LL;
    const std::string s = CanonicalizeDuckDbFuncName(fn_name);
    if (s == "to_decades") { if (year_scale_out) *year_scale_out = 10LL; return 1u; }
    if (s == "to_centuries") { if (year_scale_out) *year_scale_out = 100LL; return 1u; }
    if (s == "to_millennia") { if (year_scale_out) *year_scale_out = 1000LL; return 1u; }
    static const char *const kNames[] = {
        "to_years", "to_months", "to_quarters", "to_weeks", "to_days",
        "to_hours", "to_minutes", "to_seconds", "to_milliseconds", "to_microseconds"};
    for (uint8_t i = 0u; i < 10u; ++i) {
        if (s == kNames[i]) return static_cast<uint8_t>(i + 1u);
    }
    return 0u;
}

DeviceColumn ScaleIntervalCountIfNeeded(ExecRuntimeState &state, const DeviceTable &input, DeviceColumn nc, int64_t scale) {
    if (scale <= 1LL) return nc;
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty() && nc.row_count > 0ULL && nc.row_count == input.row_count) {
        if (nc.IsStoreRef() || nc.IsTransientDict()) EnsureFlatOnGpu(nc, state.device_id);
        nc.valid_bits = (nc.has_nulls && !nc.valid_bits.Empty())
                            ? IntersectBitmasksOnGpu(nc.valid_bits, input.filter_bitmask, nc.row_count, state.device_id)
                            : input.filter_bitmask.Share();
        nc.has_nulls = true;
    }
    if (nc.dtype == TENZZA_DTYPE_F64)
        return EvalBinaryVmOp(state, TENZZA_EOP_MULTIPLY, nc, MakeConstantColumnOnGpu(Value::DOUBLE(static_cast<double>(scale)), LogicalType::DOUBLE, nc.row_count, state.device_id), LogicalType::DOUBLE, TENZZA_DTYPE_F64);
    if (nc.dtype != TENZZA_DTYPE_I64) nc = CastColumnOnGpu(state, nc, LogicalType::BIGINT);
    return EvalBinaryVmOp(state, TENZZA_EOP_MULTIPLY, nc, MakeConstantColumnOnGpu(Value::BIGINT(scale), LogicalType::BIGINT, nc.row_count, state.device_id), LogicalType::BIGINT, TENZZA_DTYPE_I64, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
}

uint8_t MapTsResKind(LogicalTypeId id) {
    return (id == LogicalTypeId::TIMESTAMP_SEC)
               ? 1u
               : ((id == LogicalTypeId::TIMESTAMP_MS) ? 2u
                                                      : ((id == LogicalTypeId::TIMESTAMP_NS) ? 3u : 0u));
}

bool TryParsePathSepKind(ClientContext &client, const Expression &sep_expr, uint32_t &sep_kind_out) {
    if (sep_expr.return_type.id() == LogicalTypeId::SQLNULL) { sep_kind_out = 0u; return true; }
    bool sn = false; std::string sep;
    if (!TryExtractConstVarcharOpt(&client, sep_expr, sn, sep)) return false;
    sep_kind_out = sn ? 0u : ((sep == "system" || sep == "forward_slash") ? 1u : (sep == "backslash" ? 2u : 0u));
    return true;
}

bool MatchStringSplitExpr(const Expression &expr, const Expression *&src_out, const Expression *&delim_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &sp = expr.Cast<BoundFunctionExpression>();
    const std::string spn = CanonicalizeDuckDbFuncName(sp.function.name);
    if ((spn != "string_split" && spn != "str_split" && spn != "string_to_array" && spn != "split") ||
        sp.children.size() != 2u || !sp.children[0] || !sp.children[1] ||
        sp.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        sp.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(sp.children[0]->return_type).empty() ||
        !StringType::GetCollation(sp.children[1]->return_type).empty()) {
        return false;
    }
    src_out = sp.children[0].get();
    delim_out = sp.children[1].get();
    return true;
}

bool MatchListFirstOrLastExpr(const BoundFunctionExpression &fn, const std::string &lname,
                              const Expression *&list_arg_out, bool &is_last_out) {
    if ((lname == "list_first" || lname == "list_last") && fn.children.size() == 1u &&
        fn.children[0] && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        list_arg_out = fn.children[0].get(); is_last_out = (lname == "list_last"); return true;
    }
    if ((lname == "list_aggr" || lname == "list_aggregate" || lname == "array_aggr" ||
         lname == "array_aggregate") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &v = fn.children[1]->Cast<BoundConstantExpression>().value;
        if (!v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR) {
            const std::string ag = StringUtil::Lower(StringValue::Get(v));
            if (ag == "first" || ag == "last") {
                list_arg_out = fn.children[0].get(); is_last_out = (ag == "last"); return true;
            }
        }
    }
    return false;
}

bool IsEmptyListSliceBound(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    return !v.IsNull() && v.type().id() == LogicalTypeId::LIST && ListValue::GetChildren(v).empty();
}

// ---------------------------------------------------------------------------
// Table 1 (Pre-Key-Encoded) & Table 2 (Post-Key-Encoded) Dynamic Scalar Ops
// Note: edit distance (levenshtein) is intentionally excluded (CPU sentinel).
// ---------------------------------------------------------------------------

#define DYN_OP(nm, mn, mx, md, rk, a0, a1, a2, sk, so, fl, tag) \
    {nm, mn, mx, md, rk, {a0, a1, a2}, sk, so, fl, tag}

static const DynScalarOpSpec kPreKeyDynOps[] = {
    DYN_OP("__internal_decompress_string", 1, 1, TENZZA_STR_DYN_DECOMPRESS_STRING, DYN_RET_VARCHAR, DYN_ARG_UINT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_0_1, 0u, DYN_FLAG_NONE, "str.decompress_string"),
    DYN_OP("__internal_compress_string_hugeint", 1, 1, TENZZA_STR_DYN_CAST_EXT, DYN_RET_I128, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 10u, DYN_FLAG_NONE, "str.compress_hugeint"),
    DYN_OP("decode", 1, 1, TENZZA_STR_DYN_DECODE_UTF8, DYN_RET_VARCHAR, DYN_ARG_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.decode_utf8"),
    DYN_OP("md5", 1, 1, TENZZA_STR_DYN_MD5, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.md5"),
    DYN_OP("md5_number", 1, 1, TENZZA_STR_DYN_MD5_NUMBER, DYN_RET_U128, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.md5_number"),
    DYN_OP("md5_number_lower", 1, 1, TENZZA_STR_DYN_MD5_NUMBER, DYN_RET_U64, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NONE, "str.md5_number"),
    DYN_OP("md5_number_upper", 1, 1, TENZZA_STR_DYN_MD5_NUMBER, DYN_RET_U64, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 2u, DYN_FLAG_NONE, "str.md5_number"),
    DYN_OP("sha256", 1, 1, TENZZA_STR_DYN_SHA256, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.sha256"),
    DYN_OP("sha1", 1, 1, TENZZA_STR_DYN_SHA1, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.sha1"),
    DYN_OP("hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.hex"),
    DYN_OP("to_hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.hex"),
    DYN_OP("hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_INT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_1_2, 0u, DYN_FLAG_NONE, "str.to_hex"),
    DYN_OP("to_hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_INT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_1_2, 0u, DYN_FLAG_NONE, "str.to_hex"),
    DYN_OP("from_hex", 1, 1, TENZZA_STR_DYN_UNHEX, DYN_RET_BLOB, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.from_hex"),
    DYN_OP("base64", 1, 1, TENZZA_STR_DYN_BASE64_ENC, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.base64"),
    DYN_OP("from_base64", 1, 1, TENZZA_STR_DYN_BASE64_DEC, DYN_RET_BLOB, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.from_base64"),
    DYN_OP("bin", 1, 1, TENZZA_STR_DYN_BIN, DYN_RET_VARCHAR, DYN_ARG_INT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_1_2, 0u, DYN_FLAG_NONE, "str.bin"),
    DYN_OP("unbin", 1, 1, TENZZA_STR_DYN_UNBIN, DYN_RET_BLOB, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.unbin"),
    DYN_OP("url_encode", 1, 1, TENZZA_STR_DYN_URL_ENCODE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.url_codec"),
    DYN_OP("url_decode", 1, 1, TENZZA_STR_DYN_URL_DECODE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.url_codec"),
    DYN_OP("regexp_escape", 1, 1, TENZZA_STR_DYN_REGEXP_ESCAPE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.regexp_escape"),
    DYN_OP("to_base", 2, 3, TENZZA_STR_DYN_TO_BASE, DYN_RET_VARCHAR, DYN_ARG_DYN_INT, DYN_ARG_DYN_INT, DYN_ARG_DYN_INT, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.to_base"),
    DYN_OP("array_extract", 2, 2, TENZZA_STR_DYN_ARRAY_EXTRACT_STR, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.array_extract"),
    DYN_OP("list_extract", 2, 2, TENZZA_STR_DYN_ARRAY_EXTRACT_STR, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.array_extract"),
    DYN_OP("hamming", 2, 2, TENZZA_STR_DYN_SIMILARITY, DYN_RET_I64_CAST_INT, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.similarity"),
    DYN_OP("jaccard", 2, 2, TENZZA_STR_DYN_SIMILARITY, DYN_RET_F64, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NONE, "str.similarity"),
    DYN_OP("jaro_similarity", 2, 3, TENZZA_STR_DYN_SIMILARITY, DYN_RET_F64, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_ANY_TO_F64, DYN_SUBOP_CONST, 2u, DYN_FLAG_NULL_SC, "str.similarity"),
    DYN_OP("jaro_winkler_similarity", 2, 3, TENZZA_STR_DYN_SIMILARITY, DYN_RET_F64, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_ANY_TO_F64, DYN_SUBOP_CONST, 3u, DYN_FLAG_NULL_SC, "str.similarity"),
    DYN_OP("make_time", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_TIME, DYN_ARG_ANY_PASSTHROUGH, DYN_ARG_ANY_PASSTHROUGH, DYN_ARG_ANY_TO_F64, DYN_SUBOP_CONST, 2u, DYN_FLAG_NONE, "temporal.make_time"),
    DYN_OP("make_timestamp_ns", 1, 1, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_TS_NS, DYN_ARG_INT_ANY, 0, 0, DYN_SUBOP_CONST, 3u, DYN_FLAG_NONE, "temporal.make_ts_ns"),
    DYN_OP("make_timestamptz", 1, 1, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_TS_TZ, DYN_ARG_INT_ANY, 0, 0, DYN_SUBOP_CONST, 3u, DYN_FLAG_NONE, "temporal.make_tstz_us"),
};

static const DynScalarOpSpec kPostKeyDynOps[] = {
    DYN_OP("length_grapheme", 1, 1, TENZZA_STR_DYN_LENGTH_GRAPHEME, DYN_RET_I64_CAST_INT, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.length_grapheme"),
    DYN_OP("left_grapheme", 2, 2, TENZZA_STR_DYN_LEFT_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.slice_grapheme"),
    DYN_OP("right_grapheme", 2, 2, TENZZA_STR_DYN_RIGHT_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.slice_grapheme"),
    DYN_OP("substring_grapheme", 2, 3, TENZZA_STR_DYN_SUBSTRING_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.substring_grapheme"),
    DYN_OP("substr_grapheme", 2, 3, TENZZA_STR_DYN_SUBSTRING_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.substring_grapheme"),
    DYN_OP("glob", 2, 2, TENZZA_STR_DYN_GLOB, DYN_RET_BOOL, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.glob"),
    DYN_OP("~~~", 2, 2, TENZZA_STR_DYN_GLOB, DYN_RET_BOOL, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.glob"),
    DYN_OP("!~~~", 2, 2, TENZZA_STR_DYN_GLOB, DYN_RET_BOOL, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NONE, "str.glob"),
    DYN_OP("strip_accents", 1, 1, TENZZA_STR_DYN_STRIP_ACCENTS, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.strip_accents"),
    DYN_OP("repeat", 2, 2, TENZZA_STR_DYN_REPEAT, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.repeat"),
    DYN_OP("trim", 1, 2, TENZZA_STR_DYN_TRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("btrim", 1, 2, TENZZA_STR_DYN_TRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("ltrim", 1, 2, TENZZA_STR_DYN_LTRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("rtrim", 1, 2, TENZZA_STR_DYN_RTRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("lpad", 3, 3, TENZZA_STR_DYN_LPAD, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, DYN_ARG_VARCHAR, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_pad"),
    DYN_OP("rpad", 3, 3, TENZZA_STR_DYN_RPAD, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, DYN_ARG_VARCHAR, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_pad"),
    DYN_OP("translate", 3, 3, TENZZA_STR_DYN_TRANSLATE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_translate"),
    DYN_OP("ascii", 1, 1, TENZZA_STR_DYN_ASCII, DYN_RET_I32, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_ascii_unicode"),
    DYN_OP("unicode", 1, 1, TENZZA_STR_DYN_UNICODE, DYN_RET_I32, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_ascii_unicode"),
    DYN_OP("chr", 1, 1, TENZZA_STR_DYN_CHR, DYN_RET_VARCHAR, DYN_ARG_DYN_INT, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_chr"),
    DYN_OP("sinh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathSinh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("cosh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathCosh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("tanh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathTanh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("asinh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathAsinh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("acosh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathAcosh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("atanh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathAtanh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("cot", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathCot, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("even", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathEven, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("gamma", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathGamma, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("lgamma", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathLgamma, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("signbit", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_BOOL, DYN_ARG_FLOAT_OR_F64, 0, 0, DYN_SUBOP_CONST, kMathSignbit, DYN_FLAG_NULL_SC, "math.signbit"),
    DYN_OP("factorial", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_I128, DYN_ARG_INT_TO_I32_OR_I64, 0, 0, DYN_SUBOP_CONST, kMathFactorial, DYN_FLAG_NULL_SC, "math.factorial"),
    DYN_OP("!", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_I128, DYN_ARG_INT_TO_I32_OR_I64, 0, 0, DYN_SUBOP_CONST, kMathFactorial, DYN_FLAG_NULL_SC, "math.factorial"),
    DYN_OP("nextafter", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_FLOAT_OR_F64, DYN_ARG_SAME_AS_RET, DYN_ARG_SAME_AS_RET, 0, DYN_SUBOP_CONST, kMathNextafter, DYN_FLAG_NONE, "math.nextafter"),
    DYN_OP("fdiv", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, DYN_ARG_F64, 0, DYN_SUBOP_CONST, kMathFdiv, DYN_FLAG_NONE, "math.fdiv"),
    DYN_OP("gcd", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, kMathGcd, DYN_FLAG_COERCE_ARGS_I64, "math.gcd_lcm"),
    DYN_OP("lcm", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, kMathLcm, DYN_FLAG_COERCE_ARGS_I64, "math.gcd_lcm"),
    DYN_OP("round", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_ROUND_DYN_TYPE, DYN_ARG_SAME_AS_RET, DYN_ARG_INT_ANY, 0, DYN_SUBOP_ROUND_DYN, 0u, DYN_FLAG_COERCE_ARG1_I32, "math.round_dyn"),
    DYN_OP("sign", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_I8, DYN_ARG_SIGN_ANY, 0, 0, DYN_SUBOP_PARAM0_UHUGE_0_1, kMathSignAny, DYN_FLAG_NULL_SC, "math.sign_any"),
    DYN_OP("isfinite", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_BOOL, DYN_ARG_TEMPORAL_FINITE, 0, 0, DYN_SUBOP_CONST, kMathTemporalIsFinite, DYN_FLAG_NONE, "temporal.isfinite_isinf"),
    DYN_OP("isinf", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_BOOL, DYN_ARG_TEMPORAL_FINITE, 0, 0, DYN_SUBOP_CONST, kMathTemporalIsInf, DYN_FLAG_NONE, "temporal.isfinite_isinf"),
    DYN_OP("log2", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("cbrt", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 2u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("sin", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 3u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("cos", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 4u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("tan", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 5u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("asin", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 6u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("acos", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 7u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("atan", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 8u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("atan2", 2, 2, TENZZA_STR_DYN_MATH_BINARY_F64, DYN_RET_F64, DYN_ARG_F64, DYN_ARG_F64, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NULL_SC, "math.dynamic_binary_f64"),
    DYN_OP("log", 2, 2, TENZZA_STR_DYN_MATH_BINARY_F64, DYN_RET_F64, DYN_ARG_F64, DYN_ARG_F64, 0, DYN_SUBOP_CONST, 2u, DYN_FLAG_NULL_SC, "math.dynamic_binary_f64"),
};

#undef DYN_OP

// ---------------------------------------------------------------------------
// Specialized Multi-Arg, List-Fusion, Temporal, Format, Cast & Regex Helpers
// ---------------------------------------------------------------------------

bool TryGetHashArgTag(const LogicalType &t, uint8_t &tag_out) {
    switch (t.id()) {
    case LogicalTypeId::SQLNULL: tag_out = 4u; return true;
    case LogicalTypeId::VARCHAR: if (!StringType::GetCollation(t).empty()) return false; tag_out = 1u; return true;
    case LogicalTypeId::BLOB:     tag_out = 1u; return true;
    case LogicalTypeId::UHUGEINT: tag_out = 2u; return true;
    case LogicalTypeId::INTERVAL: tag_out = 3u; return true;
    case LogicalTypeId::DECIMAL:  { const uint8_t w = DecimalType::GetWidth(t); tag_out = (w <= 4u) ? 5u : ((w <= 9u) ? 6u : 0u); return true; }
    case LogicalTypeId::BOOLEAN:  case LogicalTypeId::TINYINT:  case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:  case LogicalTypeId::BIGINT:   case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:case LogicalTypeId::UINTEGER: case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:    case LogicalTypeId::DOUBLE:   case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:     case LogicalTypeId::TIME_TZ:  case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC: case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:  case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::HUGEINT:  case LogicalTypeId::UUID:
        tag_out = 0u; return true;
    default: return false;
    }
}

bool TryEvalGeneralHashOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                             const BoundFunctionExpression &fn, const std::string &lname,
                             ExprLoweringSite site, DeviceColumn &out_col) {
    if (lname != "hash" || fn.children.empty() || fn.children.size() > 32u ||
        fn.return_type.id() != LogicalTypeId::UBIGINT) return false;
    char tags[32];
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        uint8_t tag = 0u;
        if (!fn.children[i] || !TryGetHashArgTag(fn.children[i]->return_type, tag)) return false;
        tags[i] = static_cast<char>(tag);
    }
    std::vector<DeviceColumn> owned; owned.reserve(fn.children.size());
    std::vector<const DeviceColumn *> args; args.reserve(fn.children.size());
    bool any_nn = false;
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) args.push_back(nullptr);
        else { owned.push_back(EvaluateExprOnGpu(state, input, *fn.children[i], site)); args.push_back(&owned.back()); any_nn = true; }
    }
    if (!any_nn) {
        uint64_t h = 0xbf58476d1ce4e5b9ULL;
        for (size_t i = 1u; i < args.size(); ++i) { h ^= h >> 32u; h *= 0xd6e8feb86659fd93ULL; h ^= 0xbf58476d1ce4e5b9ULL; }
        out_col = MakeConstantColumnOnGpu(Value::UBIGINT(h), fn.return_type, input.row_count, state.device_id);
        return true;
    }
    return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), args,
                            tags, static_cast<uint32_t>(fn.children.size()), fn.return_type,
                            TENZZA_DTYPE_U64, "expr.hash_multi", out_col);
}

bool TryEvalBitLenEncodeSliceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, const std::string &lname,
                                   ExprLoweringSite site, DeviceColumn &out_col) {
    if (fn.children.size() == 1u && fn.children[0]) {
        const LogicalType &ct = fn.children[0]->return_type;
        const LogicalTypeId cid = ct.id();
        if (lname == "bit_length" && (cid == LogicalTypeId::VARCHAR || cid == LogicalTypeId::BLOB) &&
            fn.return_type.IsIntegral()) {
            if (cid == LogicalTypeId::VARCHAR) CheckNonBinaryCollationInTypeOrThrow(ct);
            LoweredStringOp sop; sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
            DeviceColumn blen = EvaluateStringOpOnGpu(state, sop, EvaluateExprOnGpu(state, input, *fn.children[0], site));
            DeviceColumn c8 = MakeConstantColumnOnGpu(Value::BIGINT(8LL), LogicalType::BIGINT, blen.row_count, state.device_id);
            DeviceColumn bits = EvalBinaryVmOp(state, TENZZA_EOP_MULTIPLY, blen, c8, LogicalType::BIGINT, TENZZA_DTYPE_I64);
            return FinishCastIfNeeded(state, bits, fn.return_type, out_col);
        }
        if (lname == "encode" && cid == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::BLOB) {
            CheckNonBinaryCollationInTypeOrThrow(ct);
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            if (src.IsStoreRef() || src.IsTransientDict()) EnsureFlatOnGpu(src, state.device_id);
            out_col = std::move(src); out_col.logical_type = fn.return_type;
            return true;
        }
    }
    if ((lname == "array_slice" || lname == "list_slice") && fn.children.size() == 3u &&
        fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        const bool be = IsEmptyListSliceBound(*fn.children[1]), ee = IsEmptyListSliceBound(*fn.children[2]);
        if ((!be && fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) ||
            (!ee && fn.children[2]->return_type.id() == LogicalTypeId::SQLNULL)) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if ((!be && !IsDynamicIntArgType(fn.children[1]->return_type)) ||
            (!ee && !IsDynamicIntArgType(fn.children[2]->return_type))) return false;
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn bc = be ? MakeConstantColumnOnGpu(Value::BIGINT(1LL), LogicalType::BIGINT, 1ULL, state.device_id)
                             : EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn ec = ee ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT, 1ULL, state.device_id)
                             : EvaluateExprOnGpu(state, input, *fn.children[2], site);
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_ARRAY_SLICE_STR),
                                {&src, &bc, &ec}, nullptr, (be ? 1u : 0u) | (ee ? 2u : 0u),
                                fn.return_type, TENZZA_DTYPE_VARCHAR, "str.array_slice", out_col);
    }
    return false;
}

bool TryEvalListProducerFusionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundFunctionExpression &fn, const std::string &lname,
                                    ExprLoweringSite site, DeviceColumn &out_col) {
    uint8_t ckind = 0u; // 1=len, 2=extract(idx), 3=first, 4=last, 5=contains, 6=position
    const Expression *prod_e = nullptr, *extra_arg = nullptr;
    if ((lname == "length" || lname == "array_length" || lname == "list_count") &&
        (fn.children.size() == 1u || fn.children.size() == 2u) && fn.children[0] &&
        fn.return_type.IsIntegral()) {
        bool dn = false; int64_t dv = 1LL;
        if (fn.children.size() == 2u &&
            (!fn.children[1] || !TryExtractConstInt64Value(*fn.children[1], dn, dv) || dn || dv != 1LL)) {
            return false;
        }
        ckind = 1u; prod_e = fn.children[0].get();
    } else if (fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        if ((lname == "list_extract" || lname == "array_extract") &&
            fn.return_type.id() == LogicalTypeId::VARCHAR && fn.children[1]->return_type.IsIntegral()) {
            ckind = 2u;
        } else if ((lname == "list_contains" || lname == "array_contains" || lname == "list_has") &&
                   fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                   fn.return_type.id() == LogicalTypeId::BOOLEAN) {
            ckind = 5u;
        } else if ((lname == "list_position" || lname == "array_position" ||
                    lname == "list_indexof" || lname == "array_indexof") &&
                   fn.return_type.IsIntegral()) {
            ckind = 6u;
        }
        if (ckind != 0u) { prod_e = fn.children[0].get(); extra_arg = fn.children[1].get(); }
    }
    if (ckind == 0u) {
        const Expression *larg = nullptr; bool is_last = false;
        if (MatchListFirstOrLastExpr(fn, lname, larg, is_last)) { ckind = is_last ? 4u : 3u; prod_e = larg; }
    }
    if (ckind == 0u || !prod_e || prod_e->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;

    const Expression *sp_src = nullptr, *sp_delim = nullptr;
    if (MatchStringSplitExpr(*prod_e, sp_src, sp_delim)) {
        if (ckind == 6u) {
            if (extra_arg->return_type.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
            }
            if (extra_arg->return_type.id() != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(extra_arg->return_type);
        } else if (ckind == 5u) CheckNonBinaryCollationInTypeOrThrow(extra_arg->return_type);
        else if (ckind != 1u) CheckNonBinaryCollationInTypeOrThrow(fn.return_type);

        DeviceColumn src = EvaluateExprOnGpu(state, input, *sp_src, site);
        DeviceColumn delim = EvaluateExprOnGpu(state, input, *sp_delim, site), third;
        std::vector<const DeviceColumn *> args = {&src, &delim};
        if (ckind == 2u || ckind == 5u || ckind == 6u) {
            third = EvaluateExprOnGpu(state, input, *extra_arg, site); args.push_back(&third);
        } else if (ckind == 3u || ckind == 4u) {
            third = MakeConstantColumnOnGpu(Value::BIGINT(ckind == 4u ? -1LL : 1LL), LogicalType::BIGINT, 1ULL, state.device_id);
            args.push_back(&third);
        }
        if (ckind == 1u || ckind == 6u) {
            DeviceColumn res;
            return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(ckind == 1u ? TENZZA_STR_DYN_SPLIT_LENGTH : TENZZA_STR_DYN_SPLIT_POSITION),
                                    args, nullptr, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                    ckind == 1u ? "str.split_length" : "str.split_position", res) &&
                   FinishCastIfNeeded(state, res, fn.return_type, out_col);
        }
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(ckind == 5u ? TENZZA_STR_DYN_SPLIT_CONTAINS : TENZZA_STR_DYN_SPLIT_EXTRACT),
                                args, nullptr, 0u, ckind == 5u ? LogicalType::BOOLEAN : fn.return_type,
                                ckind == 5u ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_VARCHAR,
                                ckind == 5u ? "str.split_contains" : (ckind == 2u ? "str.split_extract" : "str.split_first_last"),
                                out_col);
    }

    if (ckind > 4u || (ckind == 2u && !IsDynamicIntArgType(extra_arg->return_type))) return false;
    const BoundFunctionExpression &prod = prod_e->Cast<BoundFunctionExpression>();
    const std::string pn = CanonicalizeDuckDbFuncName(prod.function.name);

    if (pn == "parse_path" && (prod.children.size() == 1u || prod.children.size() == 2u) &&
        prod.children[0] && prod.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(prod.children[0]->return_type);
        uint32_t sep_k = 0u;
        if (prod.children.size() == 2u &&
            (!prod.children[1] || !TryParsePathSepKind(state.exec_ctx.client, *prod.children[1], sep_k))) return false;
        DeviceColumn src = EvaluateExprOnGpu(state, input, *prod.children[0], site), idx_h;
        std::vector<const DeviceColumn *> args(1u, &src);
        if (ckind == 2u) { idx_h = EvaluateExprOnGpu(state, input, *extra_arg, site); args.push_back(&idx_h); }
        const uint32_t submode = static_cast<uint32_t>(ckind - 1u) | (sep_k << 2u);
        if (ckind == 1u) {
            DeviceColumn res;
            return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PARSE_PATH_LIST_OP),
                                    args, nullptr, submode, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                    "str.parse_path_len", res) &&
                   FinishCastIfNeeded(state, res, fn.return_type, out_col);
        }
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PARSE_PATH_LIST_OP),
                                args, nullptr, submode, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                "str.parse_path_extract", out_col);
    }

    const bool is_ext_all = (pn == "regexp_extract_all");
    const bool is_sp_re = (pn == "string_split_regex" || pn == "str_split_regex" || pn == "regexp_split_to_array");
    const size_t max_ch = is_ext_all ? 4u : 3u;
    if ((!is_ext_all && !is_sp_re) || prod.children.size() < 2u || prod.children.size() > max_ch ||
        !prod.children[0] || !prod.children[1] ||
        prod.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        prod.children[1]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationInTypeOrThrow(prod.children[0]->return_type);
    bool pat_n = false, g_n = false, opt_n = false; std::string pat, opts; int64_t grp = 0LL;
    if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, *prod.children[1], pat_n, pat)) return false;
    if (is_ext_all && prod.children.size() >= 3u) {
        if (!prod.children[2] || !prod.children[2]->return_type.IsIntegral() ||
            !TryExtractConstInt64Value(*prod.children[2], g_n, grp) || (!g_n && (grp < 0LL || grp > 9LL))) return false;
    }
    if (prod.children.size() == max_ch &&
        (!prod.children[max_ch - 1u] || prod.children[max_ch - 1u]->return_type.id() != LogicalTypeId::VARCHAR ||
         !TryExtractConstVarcharOpt(&state.exec_ctx.client, *prod.children[max_ch - 1u], opt_n, opts))) return false;
    if (pat_n || g_n || opt_n) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *prod.children[0], site), idx_h;
    if (ckind == 1u) {
        DeviceColumn res;
        return TryRunUniRegexOnGpu(state, input, is_ext_all ? 4u : 6u, 0u, static_cast<uint8_t>(grp), pat, opts,
                                   std::string(), src, nullptr, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                   "str.regex_list_len", res) &&
               FinishCastIfNeeded(state, res, fn.return_type, out_col);
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    if (ckind == 2u) idx_h = EvaluateExprOnGpu(state, input, *extra_arg, site);
    return TryRunUniRegexOnGpu(state, input, is_ext_all ? 5u : 7u, static_cast<uint8_t>(ckind - 2u),
                               static_cast<uint8_t>(grp), pat, opts, std::string(), src,
                               ckind == 2u ? &idx_h : nullptr, fn.return_type, TENZZA_DTYPE_VARCHAR,
                               "str.regex_list_extract", out_col);
}

bool TryEvalTsAddDynIntervalOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const BoundFunctionExpression &fn, const std::string &lname,
                                  ExprLoweringSite site, DeviceColumn &out_col) {
    if ((lname != "+" && lname != "-") || fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
        (fn.return_type.id() != LogicalTypeId::TIMESTAMP && fn.return_type.id() != LogicalTypeId::TIMESTAMP_TZ)) {
        return false;
    }
    auto is_dt = [](LogicalTypeId id) {
        return id == LogicalTypeId::TIMESTAMP || id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP_TZ;
    };
    const Expression *te = nullptr, *ive = nullptr;
    const LogicalTypeId lid = fn.children[0]->return_type.id(), rid = fn.children[1]->return_type.id();
    if (is_dt(lid) && rid == LogicalTypeId::INTERVAL) { te = fn.children[0].get(); ive = fn.children[1].get(); }
    else if (lname == "+" && lid == LogicalTypeId::INTERVAL && is_dt(rid)) { te = fn.children[1].get(); ive = fn.children[0].get(); }
    else return false;
    if (ive->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &iv_fn = ive->Cast<BoundFunctionExpression>();
    if (iv_fn.children.size() != 1u || !iv_fn.children[0]) return false;
    int64_t year_scale = 1LL;
    const uint8_t uc = MapToIntervalUnit(CanonicalFuncName(iv_fn), &year_scale);
    const LogicalTypeId tid = te->return_type.id();
    if (uc == 0u || (tid == LogicalTypeId::TIMESTAMP_TZ && uc < 6u)) return false;
    const LogicalType &at = iv_fn.children[0]->return_type;
    if (at.id() == LogicalTypeId::SQLNULL) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
    }
    if (!at.IsIntegral() && at.id() != LogicalTypeId::DOUBLE && at.id() != LogicalTypeId::FLOAT) return false;
    DeviceColumn tc = EvaluateExprOnGpu(state, input, *te, site);
    DeviceColumn nc = EvaluateExprOnGpu(state, input, *iv_fn.children[0], site);
    if (nc.dtype == TENZZA_DTYPE_F32) nc = CastColumnOnGpu(state, nc, LogicalType::DOUBLE);
    else if (nc.dtype != TENZZA_DTYPE_I32 && nc.dtype != TENZZA_DTYPE_I64 && nc.dtype != TENZZA_DTYPE_F64) {
        if (nc.dtype == TENZZA_DTYPE_I8 || nc.dtype == TENZZA_DTYPE_I16 || nc.dtype == TENZZA_DTYPE_U8 ||
            nc.dtype == TENZZA_DTYPE_U16 || nc.dtype == TENZZA_DTYPE_U32) {
            nc = CastColumnOnGpu(state, nc, LogicalType::BIGINT);
        } else return false;
    }
    nc = ScaleIntervalCountIfNeeded(state, input, std::move(nc), year_scale);
    char params[3] = {static_cast<char>(uc), static_cast<char>(lname == "-" ? 1 : 0),
                      static_cast<char>(tid == LogicalTypeId::DATE ? 1 : 0)};
    return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT), {&tc, &nc},
                            params, kMathTsAddDynInterval, fn.return_type, TENZZA_DTYPE_I64,
                            "temporal.ts_add_dyn_interval", out_col);
}

bool TryShiftTimestampMicrosByMinutesOnGpu(ExecRuntimeState &state, const DeviceColumn &src_ts,
                                           int32_t offset_min, bool subtract,
                                           const LogicalType &dst_type, DeviceColumn &out_col) {
    if (offset_min == 0) { out_col = ShareColumn(src_ts); out_col.logical_type = dst_type; return true; }
    DeviceTable dummy; dummy.row_count = src_ts.row_count; dummy.device_id = state.device_id;
    DeviceColumn off = MakeConstantColumnOnGpu(Value::BIGINT(offset_min), LogicalType::BIGINT, 1ULL, state.device_id);
    char params[3] = {7, static_cast<char>(subtract ? 1 : 0), 0};
    return TryRunDynOpOnGpu(state, dummy, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT), {&src_ts, &off},
                            params, kMathTsAddDynInterval, dst_type, TENZZA_DTYPE_I64,
                            "temporal.tstz_shift", out_col);
}

bool TryRunSessionTzdbCastShiftOnGpu(ExecRuntimeState &state, const DeviceColumn &src_ts,
                                     int32_t op_kind, const LogicalType &dst_type, DeviceColumn &out_col) {
    Value cal_val, tz_val;
    if (state.exec_ctx.client.TryGetCurrentSetting("Calendar", cal_val) && !cal_val.IsNull() &&
        StringUtil::Lower(cal_val.ToString()) != "gregorian") return false;
    if (!state.exec_ctx.client.TryGetCurrentSetting("TimeZone", tz_val) || tz_val.IsNull()) return false;
    const std::string zone = tz_val.ToString();
    if (zone.empty() || zone.find('\0') != std::string::npos ||
        !RunTzdbZoneEvalOnGpu(state, src_ts, op_kind, zone, dst_type, out_col, 0, false)) return false;
    state.RecordVariant("temporal.tzdb_cast", "expr_tzdb_zone");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalTimestamptzCastOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                                 const LogicalType &dst_type, DeviceColumn &out_col) {
    const LogicalTypeId sid = src.logical_type.id(), did = dst_type.id();
    if (sid != LogicalTypeId::TIMESTAMP_TZ && did != LogicalTypeId::TIMESTAMP_TZ) return false;
    int32_t off_min = 0; uint8_t tz_id = 0u; std::string tz_name;
    const bool fixed = TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name);
    auto shift = [&](const DeviceColumn &c, bool to_loc, const LogicalType &dt, DeviceColumn &dst) {
        return fixed ? TryShiftTimestampMicrosByMinutesOnGpu(state, c, off_min, !to_loc, dt, dst)
                     : TryRunSessionTzdbCastShiftOnGpu(state, c, to_loc ? TENZZA_TZ_TO_LOCAL_TS : TENZZA_TZ_FROM_LOCAL_TS, dt, dst);
    };
    if (sid == LogicalTypeId::TIMESTAMP_TZ && did == LogicalTypeId::TIMESTAMP) return shift(src, true, dst_type, out_col);
    if (sid == LogicalTypeId::TIMESTAMP && did == LogicalTypeId::TIMESTAMP_TZ) return shift(src, false, dst_type, out_col);
    uint64_t meta = 0u;
    if (sid == LogicalTypeId::TIMESTAMP_TZ && did == LogicalTypeId::DATE) {
        DeviceColumn local_ts;
        if (!shift(src, true, LogicalType::TIMESTAMP, local_ts) || !PlanGpuCast(LogicalType::TIMESTAMP, LogicalType::DATE, meta)) return false;
        out_col = EvalUnaryVmOp(state, TENZZA_EOP_CAST, local_ts, dst_type, TENZZA_DTYPE_I32,
                                TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW | (meta ? expr_cast::kLogicalCast : 0u), 0u, meta);
        return true;
    }
    if (sid == LogicalTypeId::DATE && did == LogicalTypeId::TIMESTAMP_TZ &&
        PlanGpuCast(LogicalType::DATE, LogicalType::TIMESTAMP, meta)) {
        DeviceColumn local_ts = EvalUnaryVmOp(state, TENZZA_EOP_CAST, src, LogicalType::TIMESTAMP, TENZZA_DTYPE_I64,
                                              TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW | (meta ? expr_cast::kLogicalCast : 0u), 0u, meta);
        return shift(local_ts, false, dst_type, out_col);
    }
    return false;
}

bool TryEvalTemporalExtractUnifiedOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const BoundFunctionExpression &fn, const std::string &lname,
                                        ExprLoweringSite site, bool interval_only, DeviceColumn &out_col) {
    const Expression *arg_e = nullptr;
    std::string u_str;
    if (fn.children.size() == 1u && fn.children[0]) {
        arg_e = fn.children[0].get(); u_str = lname;
    } else if ((lname == "extract" || lname == "date_part" || lname == "datepart") &&
               fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        const LogicalTypeId cid = fn.children[1]->return_type.id();
        if (cid == LogicalTypeId::INTERVAL || (!interval_only && (cid == LogicalTypeId::TIME || MapTsResKind(cid) != 0u))) {
            bool un = false;
            if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[0], un, u_str)) return false;
            if (un) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
            arg_e = fn.children[1].get();
        }
    }
    if (!arg_e) return false;
    const LogicalTypeId cid = arg_e->return_type.id();
    const bool is_iv = (cid == LogicalTypeId::INTERVAL);
    const bool is_tm = (!interval_only && cid == LogicalTypeId::TIME);
    const uint8_t rk = interval_only ? 0u : MapTsResKind(cid);
    if (!is_iv && !is_tm && rk == 0u) return false;
    const uint8_t uc = ResolveTemporalUnitCode(u_str, is_iv ? TUNIT_INTERVAL : (is_tm ? TUNIT_TIME : TUNIT_TS_RES));
    if (uc == 0u) return false;
    const bool is_f64 = is_iv ? (uc == 14u) : (is_tm ? (uc == 6u) : (uc == 18u));
    if ((is_f64 && fn.return_type.id() != LogicalTypeId::DOUBLE) || (!is_f64 && !fn.return_type.IsIntegral())) return false;
    DeviceColumn c = EvaluateExprOnGpu(state, input, *arg_e, site);
    if (is_iv && c.dtype != TENZZA_DTYPE_I128) return false;
    char params[3] = {static_cast<char>(uc), static_cast<char>(rk), 0};
    DeviceColumn res;
    if (!TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(is_iv ? TENZZA_STR_DYN_MATH_EXT : TENZZA_STR_DYN_TEMPORAL_EXT),
                          {&c}, params, is_iv ? kMathIntervalExtract : (is_tm ? 7u : 8u),
                          is_f64 ? LogicalType::DOUBLE : LogicalType::BIGINT,
                          is_f64 ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64,
                          is_iv ? "temporal.interval_extract" : (is_tm ? "temporal.extract_time" : "temporal.extract_ts_res"), res)) {
        return false;
    }
    return FinishCastIfNeeded(state, res, fn.return_type, out_col);
}

bool TryEvalTemporalExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                             const BoundFunctionExpression &fn, const std::string &lname,
                             ExprLoweringSite site, DeviceColumn &out_col) {
    auto run_te = [&](const std::vector<const DeviceColumn *> &args, const char *p, uint32_t sub,
                      const LogicalType &lt, TenzzaDType dt, const char *tag, DeviceColumn &out) {
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT),
                                args, p, sub, lt, dt, tag, out);
    };

    // 1. age(ts1, ts2) -> INTERVAL
    if (lname == "age" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        if ((id0 == LogicalTypeId::TIMESTAMP || id0 == LogicalTypeId::TIMESTAMP_TZ) &&
            id0 == fn.children[1]->return_type.id()) {
            DeviceColumn t0 = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn t1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (id0 == LogicalTypeId::TIMESTAMP_TZ) {
                DeviceColumn l0, l1;
                if (!TryEvalTimestamptzCastOnGpu(state, t0, LogicalType::TIMESTAMP, l0) ||
                    !TryEvalTimestamptzCastOnGpu(state, t1, LogicalType::TIMESTAMP, l1)) return false;
                t0 = std::move(l0); t1 = std::move(l1);
            }
            return run_te({&t0, &t1}, nullptr, 1u, fn.return_type, TENZZA_DTYPE_I128, "temporal.age", out_col);
        }
    }

    // 2. TIMESTAMP_SEC|MS|NS - TIMESTAMP_SEC|MS|NS -> INTERVAL
    if (lname == "-" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        if (MapTsResKind(id0) != 0u && id0 == fn.children[1]->return_type.id()) {
            DeviceColumn t0 = CastColumnOnGpu(state, EvaluateExprOnGpu(state, input, *fn.children[0], site), LogicalType::TIMESTAMP);
            DeviceColumn t1 = CastColumnOnGpu(state, EvaluateExprOnGpu(state, input, *fn.children[1], site), LogicalType::TIMESTAMP);
            DeviceColumn diff_us = EvalBinaryVmOp(state, TENZZA_EOP_SUBTRACT, t0, t1, LogicalType::BIGINT,
                                                  TENZZA_DTYPE_I64, TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TS_DIFF_INTERVAL),
                                    {&diff_us}, nullptr, 0u, fn.return_type, TENZZA_DTYPE_I128,
                                    "temporal.ts_res_diff_interval", out_col);
        }
    }

    // 3. make_timestamptz(y, m, d, H, M, S[, tz]) -> TIMESTAMP_TZ
    if (lname == "make_timestamptz" && fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ &&
        (fn.children.size() == 6u || fn.children.size() == 7u)) {
        int32_t off_min = 0; uint8_t tz_id = 0u; std::string tz_name;
        bool fixed_ok = false;
        if (fn.children.size() == 6u) fixed_ok = TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name);
        else {
            bool tn = false;
            if (!fn.children[6] || !TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[6], tn, tz_name)) return false;
            if (tn) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
            fixed_ok = TryResolveFixedTzName(tz_name, off_min, tz_id);
        }
        const bool bad_tz =
            !fixed_ok && (GetM6LongTailApi().eval_tzdb_zone == nullptr || tz_name.empty() ||
                          tz_name.find('\0') != std::string::npos || tz_name[0] == '+' || tz_name[0] == '-' ||
                          StringUtil::Lower(tz_name) == "z" ||
                          (tz_name.size() == 10u && StringUtil::Lower(tz_name.substr(0u, 7u)) == "etc/gmt" &&
                           (tz_name[7] == '+' || tz_name[7] == '-') && tz_name[8] == '0'));
        if (!bad_tz) {
            std::vector<DeviceColumn> cols; cols.reserve(6u);
            std::vector<const DeviceColumn *> args; args.reserve(6u);
            for (size_t i = 0u; i < 6u; ++i) {
                if (!fn.children[i]) return false;
                DeviceColumn c = EvaluateExprOnGpu(state, input, *fn.children[i], site);
                if (i < 5u && c.dtype != TENZZA_DTYPE_I64) c = CastColumnOnGpu(state, c, LogicalType::BIGINT);
                if (i == 5u && c.dtype != TENZZA_DTYPE_F64) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
                cols.push_back(std::move(c)); args.push_back(&cols.back());
            }
            const int32_t eff_off = fixed_ok ? off_min : 0;
            char pbuf[4]; std::memcpy(pbuf, &eff_off, sizeof(eff_off));
            if (fixed_ok) return run_te(args, pbuf, 4u, fn.return_type, TENZZA_DTYPE_I64, "temporal.make_tstz6", out_col);
            DeviceColumn local_ts;
            if (run_te(args, pbuf, 4u, LogicalType::TIMESTAMP, TENZZA_DTYPE_I64, "temporal.make_tstz6_local", local_ts) &&
                RunTzdbZoneEvalOnGpu(state, local_ts, TENZZA_TZ_FROM_LOCAL_TS, tz_name, fn.return_type, out_col)) {
                state.RecordVariant("temporal.make_tstz6_tzdb", "expr_tzdb_zone");
                state.RecordKernelLaunch(1ULL);
                return true;
            }
        }
    }

    // 4. Standalone to_years..to_microseconds / to_decades / to_centuries / to_millennia(col) -> INTERVAL
    if (fn.children.size() == 1u && fn.children[0] && fn.return_type.id() == LogicalTypeId::INTERVAL) {
        int64_t year_scale = 1LL;
        const uint8_t uc = MapToIntervalUnit(lname, &year_scale);
        if (uc != 0u) {
            const LogicalType &at = fn.children[0]->return_type;
            if (at.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
            }
            if (at.IsIntegral() || at.id() == LogicalTypeId::FLOAT || at.id() == LogicalTypeId::DOUBLE) {
                DeviceColumn nc = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                if (nc.dtype == TENZZA_DTYPE_F32) nc = CastColumnOnGpu(state, nc, LogicalType::DOUBLE);
                nc = ScaleIntervalCountIfNeeded(state, input, std::move(nc), year_scale);
                char params[3] = {static_cast<char>(uc), 0, 0};
                return run_te({&nc}, params, 5u, fn.return_type, TENZZA_DTYPE_I128, "temporal.to_interval", out_col);
            }
        }
    }

    // 5. Dynamic (DATE | TIMESTAMP | TIMESTAMP_TZ) +/- INTERVAL_col
    if ((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        (fn.return_type.id() == LogicalTypeId::TIMESTAMP || fn.return_type.id() == LogicalTypeId::DATE ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ)) {
        auto is_dt = [](LogicalTypeId id) {
            return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP || id == LogicalTypeId::TIMESTAMP_TZ;
        };
        const LogicalTypeId lid = fn.children[0]->return_type.id(), rid = fn.children[1]->return_type.id();
        const Expression *te = nullptr, *ive = nullptr;
        if (is_dt(lid) && rid == LogicalTypeId::INTERVAL) { te = fn.children[0].get(); ive = fn.children[1].get(); }
        else if (lname == "+" && lid == LogicalTypeId::INTERVAL && is_dt(rid)) { te = fn.children[1].get(); ive = fn.children[0].get(); }
        if (te && ive) {
            const LogicalTypeId tid = te->return_type.id();
            DeviceColumn tc = EvaluateExprOnGpu(state, input, *te, site);
            DeviceColumn ivc = EvaluateExprOnGpu(state, input, *ive, site);
            const char sub_b = (lname == "-") ? 1 : 0;
            if (tid == LogicalTypeId::TIMESTAMP_TZ) {
                int32_t off_min = 0; uint8_t tz_id = 0u; std::string tz_name;
                const bool utc = TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name) && off_min == 0;
                bool only_us = false;
                if (!utc && ive->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    const Value &cv = ive->Cast<BoundConstantExpression>().value;
                    if (!cv.IsNull() && cv.type().id() == LogicalTypeId::INTERVAL) {
                        const interval_t iv = cv.GetValue<interval_t>();
                        only_us = (iv.months == 0 && iv.days == 0);
                    }
                }
                if (utc || only_us) {
                    char p[3] = {static_cast<char>(sub_b | (only_us ? 4 : 0)), 0, 0};
                    return run_te({&tc, &ivc}, p, 6u, fn.return_type, TENZZA_DTYPE_I64, "temporal.add_interval_col", out_col);
                }
                // Match DuckDB 1.3.0 ICUCalendarAdd::Operation (pre-UTC neg us -> local md -> post-UTC pos us).
                DeviceColumn t_pre, loc_ts, loc_md, utc_md;
                char p1[3] = {static_cast<char>(sub_b | 8), 0, 0}, p2[3] = {static_cast<char>(sub_b | 2), 0, 0},
                     p3[3] = {static_cast<char>(sub_b | 16), 0, 0};
                return run_te({&tc, &ivc}, p1, 6u, fn.return_type, TENZZA_DTYPE_I64, "temporal.add_interval_col_pre_us", t_pre) &&
                       TryEvalTimestamptzCastOnGpu(state, t_pre, LogicalType::TIMESTAMP, loc_ts) &&
                       run_te({&loc_ts, &ivc}, p2, 6u, LogicalType::TIMESTAMP, TENZZA_DTYPE_I64, "temporal.add_interval_col_md", loc_md) &&
                       TryEvalTimestamptzCastOnGpu(state, loc_md, fn.return_type, utc_md) &&
                       run_te({&utc_md, &ivc, &t_pre}, p3, 6u, fn.return_type, TENZZA_DTYPE_I64, "temporal.add_interval_col_post_us", out_col);
            }
            const bool out_d = (fn.return_type.id() == LogicalTypeId::DATE);
            char p[3] = {sub_b, static_cast<char>(tid == LogicalTypeId::DATE ? 1 : 0), static_cast<char>(out_d ? 1 : 0)};
            return run_te({&tc, &ivc}, p, 6u, fn.return_type, out_d ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64,
                          "temporal.add_interval_col", out_col);
        }
    }

    // 6. EXTRACT / DATE_PART on TIME and TIMESTAMP_SEC|MS|NS
    if (TryEvalTemporalExtractUnifiedOnGpu(state, input, fn, lname, site, false, out_col)) return true;

    // 7. DATE_DIFF / DATE_SUB on TIME, TIMESTAMP_SEC|MS|NS, TIMESTAMPTZ
    if ((lname == "date_diff" || lname == "datediff" || lname == "date_sub" || lname == "datesub") &&
        fn.children.size() == 3u && fn.children[0] && fn.children[1] && fn.children[2] && fn.return_type.IsIntegral()) {
        const LogicalTypeId id1 = fn.children[1]->return_type.id(), id2 = fn.children[2]->return_type.id();
        const bool is_sub = (lname == "date_sub" || lname == "datesub");
        bool un = false; std::string ustr;
        if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[0], un, ustr)) return false;
        if (un) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
        if (id1 == LogicalTypeId::TIME && id2 == LogicalTypeId::TIME) {
            const uint8_t tu = ResolveTemporalUnitCode(ustr, TUNIT_TIME);
            if (tu >= 1u && tu <= 5u) {
                DeviceColumn c1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                DeviceColumn c2 = EvaluateExprOnGpu(state, input, *fn.children[2], site), res;
                char p[3] = {static_cast<char>(tu), static_cast<char>(is_sub ? 1 : 0), 0};
                return run_te({&c1, &c2}, p, 9u, LogicalType::BIGINT, TENZZA_DTYPE_I64, "temporal.datediff_time", res) &&
                       FinishCastIfNeeded(state, res, fn.return_type, out_col);
            }
        }
        auto is_ts_ext = [](LogicalTypeId id) { return id == LogicalTypeId::TIMESTAMP_TZ || MapTsResKind(id) != 0u; };
        const uint8_t du = (is_ts_ext(id1) && is_ts_ext(id2)) ? ResolveTemporalUnitCode(ustr, TUNIT_DATE_DIFF) : 0u;
        if (du != 0u) {
            DeviceColumn c1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            DeviceColumn c2 = EvaluateExprOnGpu(state, input, *fn.children[2], site), res;
            uint8_t rk1 = MapTsResKind(id1), rk2 = MapTsResKind(id2);
            bool eff_sub = is_sub;
            const bool both_tz = (id1 == LogicalTypeId::TIMESTAMP_TZ && id2 == LogicalTypeId::TIMESTAMP_TZ);
            const bool utc_dir = both_tz && ((is_sub && du >= 6u) || (!is_sub && du >= 7u));
            if (both_tz && !is_sub && du == 6u) {
                int32_t off_min = 0; uint8_t tz_id = 0u; std::string tz_name;
                if (TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name) && (off_min % 60 == 0)) {
                    rk1 = rk2 = 0u;
                } else {
                    DeviceColumn t1, t2;
                    if (tz_name.empty() ||
                        !RunTzdbZoneEvalOnGpu(state, c1, TENZZA_TZ_DATE_TRUNC, tz_name, LogicalType::TIMESTAMP_TZ, t1, TENZZA_TZ_PART_HOUR) ||
                        !RunTzdbZoneEvalOnGpu(state, c2, TENZZA_TZ_DATE_TRUNC, tz_name, LogicalType::TIMESTAMP_TZ, t2, TENZZA_TZ_PART_HOUR)) {
                        return false;
                    }
                    state.RecordKernelLaunch(2ULL);
                    c1 = std::move(t1); c2 = std::move(t2); rk1 = rk2 = 0u; eff_sub = true;
                }
            } else if (!utc_dir) {
                if (id1 == LogicalTypeId::TIMESTAMP_TZ) {
                    DeviceColumn l1;
                    if (!TryEvalTimestamptzCastOnGpu(state, c1, LogicalType::TIMESTAMP, l1)) return false;
                    c1 = std::move(l1); rk1 = 0u;
                }
                if (id2 == LogicalTypeId::TIMESTAMP_TZ) {
                    DeviceColumn l2;
                    if (!TryEvalTimestamptzCastOnGpu(state, c2, LogicalType::TIMESTAMP, l2)) return false;
                    c2 = std::move(l2); rk2 = 0u;
                }
            } else { rk1 = rk2 = 0u; }
            char p[3] = {static_cast<char>(du), static_cast<char>(eff_sub ? 1 : 0), static_cast<char>(rk1 | (rk2 << 2u))};
            return run_te({&c1, &c2}, p, 10u, LogicalType::BIGINT, TENZZA_DTYPE_I64, "temporal.datediff_ts_res", res) &&
                   FinishCastIfNeeded(state, res, fn.return_type, out_col);
        }
    }
    return false;
}

bool TryEvalDecimalHugeintModDivOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, const std::string &lname,
                                      ExprLoweringSite site, DeviceColumn &out_col) {
    const LogicalTypeId rid = fn.return_type.id();
    if (rid == LogicalTypeId::HUGEINT && fn.children.size() == 1u && fn.children[0] && (lname == "~" || lname == "round")) {
        const LogicalTypeId c0 = fn.children[0]->return_type.id();
        if (c0 == LogicalTypeId::SQLNULL) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
        if (c0 == LogicalTypeId::HUGEINT) {
            DeviceColumn a = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            out_col = (lname == "round") ? std::move(a) : EvalUnaryVmOp(state, TENZZA_EOP_BIT_NOT, a, fn.return_type, TENZZA_DTYPE_I128);
            return true;
        }
    }
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
    if (rid == LogicalTypeId::HUGEINT) {
        const LogicalTypeId c0 = fn.children[0]->return_type.id(), c1 = fn.children[1]->return_type.id();
        TenzzaExprOp op = TENZZA_EOP_ROUND;
        const bool is_rnd = (lname == "round") && (c1 == LogicalTypeId::SQLNULL || (fn.children[1]->return_type.IsIntegral() && c1 != LogicalTypeId::UHUGEINT));
        const bool is_bit = !is_rnd && (c1 == LogicalTypeId::HUGEINT || c1 == LogicalTypeId::SQLNULL) &&
            ((lname == "&" && ((op = TENZZA_EOP_BIT_AND), true)) || (lname == "|" && ((op = TENZZA_EOP_BIT_OR), true)) ||
             ((lname == "xor" || lname == "#") && ((op = TENZZA_EOP_BIT_XOR), true)) ||
             (lname == "<<" && ((op = TENZZA_EOP_BIT_SHL), true)) || (lname == ">>" && ((op = TENZZA_EOP_BIT_SHR), true)));
        if ((is_rnd || is_bit) && (c0 == LogicalTypeId::HUGEINT || c0 == LogicalTypeId::SQLNULL)) {
            if (c0 == LogicalTypeId::SQLNULL || c1 == LogicalTypeId::SQLNULL) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
            DeviceColumn l = EvaluateExprOnGpu(state, input, *fn.children[0], site), r = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (op == TENZZA_EOP_BIT_SHL && input.has_filter_bitmask && !input.filter_bitmask.Empty() && l.row_count > 0ULL && l.row_count == input.row_count) {
                if (l.IsStoreRef() || l.IsTransientDict()) EnsureFlatOnGpu(l, state.device_id);
                l.valid_bits = (l.has_nulls && !l.valid_bits.Empty()) ? IntersectBitmasksOnGpu(l.valid_bits, input.filter_bitmask, l.row_count, state.device_id) : input.filter_bitmask.Share();
                l.borrowed_valid_bits = nullptr; l.has_nulls = true;
            }
            out_col = EvalBinaryVmOp(state, op, l, r, fn.return_type, TENZZA_DTYPE_I128, (op == TENZZA_EOP_BIT_SHL) ? TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW : 0u);
            return true;
        }
    }
    const bool dec_mod = (lname == "%" || lname == "mod") && rid == LogicalTypeId::DECIMAL &&
                         fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                         fn.children[1]->return_type.id() == LogicalTypeId::DECIMAL;
    const bool huge_op = (lname == "//" || lname == "%" || lname == "mod") && rid == LogicalTypeId::HUGEINT &&
                         fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT &&
                         fn.children[1]->return_type.id() == LogicalTypeId::HUGEINT;
    if (!dec_mod && !huge_op) return false;
    TenzzaDType odt = TENZZA_DTYPE_I128;
    if (dec_mod && !TryMapLogicalTypeToBridgeDType(fn.return_type, odt)) return false;
    DeviceColumn l = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    DeviceColumn r = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    if (dec_mod && l.logical_type != fn.return_type) l = CastColumnOnGpu(state, l, fn.return_type);
    if (dec_mod && r.logical_type != fn.return_type) r = CastColumnOnGpu(state, r, fn.return_type);
    char params[3] = {static_cast<char>((huge_op && lname != "//") ? 1 : 0), 0, static_cast<char>(odt)};
    return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), {&l, &r},
                            params, dec_mod ? 8u : 9u, fn.return_type, odt,
                            dec_mod ? "math.decimal_mod" : "math.hugeint_div_mod", out_col);
}

bool TryEvalGreatestLeastExtendedOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                       const BoundFunctionExpression &fn, const std::string &lname,
                                       ExprLoweringSite site, DeviceColumn &out_col) {
    if ((lname != "greatest" && lname != "least") || fn.children.size() < 2u || fn.children.size() > 255u) return false;
    const bool is_least = (lname == "least");
    const LogicalType &rt = fn.return_type;
    if (rt.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(rt);
        std::vector<DeviceColumn> owned; owned.reserve(fn.children.size());
        std::vector<const DeviceColumn *> args; args.reserve(fn.children.size());
        bool any_nn = false;
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) { args.push_back(nullptr); continue; }
            if (fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
            owned.push_back(EvaluateExprOnGpu(state, input, *fn.children[i], site));
            args.push_back(&owned.back()); any_nn = true;
        }
        if (!any_nn) { out_col = MakeAllNullColumnOnGpu(rt, input.row_count, state.device_id); return true; }
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_GREATEST_LEAST_STR),
                                args, nullptr, is_least ? 1u : 0u, rt, TENZZA_DTYPE_VARCHAR,
                                "str.greatest_least", out_col);
    }
    if (rt.id() == LogicalTypeId::HUGEINT ||
        (rt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(rt) > 18u)) {
        bool have_acc = false; DeviceColumn acc;
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) continue;
            if (fn.children[i]->return_type != rt) return false;
            DeviceColumn cur = EvaluateExprOnGpu(state, input, *fn.children[i], site);
            if (!have_acc) { acc = std::move(cur); have_acc = true; continue; }
            DeviceColumn acc_null = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, acc, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn cmp = EvalBinaryVmOp(state, is_least ? TENZZA_EOP_LESS_THAN : TENZZA_EOP_GREATER_THAN,
                                              cur, acc, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            acc = EvalCaseWhenVmOp(state, EvalBinaryVmOp(state, TENZZA_EOP_OR, acc_null, cmp, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                                   cur, acc, rt);
        }
        out_col = have_acc ? std::move(acc) : MakeAllNullColumnOnGpu(rt, input.row_count, state.device_id);
        return true;
    }
    return false;
}

bool TryEvalPathStrptimeConcatWsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, const std::string &lname,
                                      ExprLoweringSite site, DeviceColumn &out_col) {
    if ((lname == "parse_dirname" || lname == "parse_dirpath" || lname == "parse_filename") &&
        !fn.children.empty() && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        uint32_t op_k = (lname == "parse_dirname") ? 0u : ((lname == "parse_dirpath") ? 1u : 2u), sep_k = 0u;
        if (op_k < 2u) {
            if (fn.children.size() > 2u ||
                (fn.children.size() == 2u && (!fn.children[1] || !TryParsePathSepKind(state.exec_ctx.client, *fn.children[1], sep_k)))) {
                return false;
            }
        } else {
            if (fn.children.size() > 3u) return false;
            if (fn.children.size() >= 2u && fn.children[1]) {
                const LogicalTypeId id1 = fn.children[1]->return_type.id();
                if (id1 == LogicalTypeId::BOOLEAN) {
                    Value bv;
                    if (!fn.children[1]->IsFoldable() ||
                        !ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *fn.children[1], bv)) return false;
                    if (!bv.IsNull() && BooleanValue::Get(bv)) op_k = 3u;
                } else if (id1 == LogicalTypeId::VARCHAR && fn.children.size() == 2u) {
                    if (!TryParsePathSepKind(state.exec_ctx.client, *fn.children[1], sep_k)) return false;
                } else if (id1 != LogicalTypeId::SQLNULL) return false;
            }
            if (fn.children.size() == 3u && (!fn.children[2] || !TryParsePathSepKind(state.exec_ctx.client, *fn.children[2], sep_k))) {
                return false;
            }
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PARSE_PATH), {&src},
                                nullptr, op_k | (sep_k << 2u), fn.return_type, TENZZA_DTYPE_VARCHAR,
                                "str.parse_path", out_col);
    }

    if ((lname == "strptime" || lname == "try_strptime" || lname == "__tenzza_try_op_strptime") &&
        fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        (fn.return_type.id() == LogicalTypeId::TIMESTAMP || fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS)) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        bool fmt_null = false; std::string fmt;
        if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[1], fmt_null, fmt)) return false;
        if (fmt_null) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        const uint64_t mf = ((lname == "try_strptime") ? 1ULL : 0ULL) |
                            ((fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS) ? 2ULL : 0ULL) |
                            ((lname == "__tenzza_try_op_strptime") ? 4ULL : 0ULL);
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_STRPTIME), {&src},
                                fmt.empty() ? nullptr : fmt.data(), static_cast<uint32_t>(fmt.size()),
                                fn.return_type, TENZZA_DTYPE_I64, "str.strptime", out_col, true, mf);
    }

    if (lname == "concat_ws" && fn.children.size() >= 2u && fn.children.size() <= 255u &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        std::vector<DeviceColumn> owned; owned.reserve(fn.children.size());
        std::vector<const DeviceColumn *> args; args.reserve(fn.children.size());
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                if (i == 0u) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
                args.push_back(nullptr); continue;
            }
            DeviceColumn col = EvaluateExprOnGpu(state, input, *fn.children[i], site);
            if (col.logical_type.id() != LogicalTypeId::VARCHAR) col = CastColumnOnGpu(state, col, LogicalType::VARCHAR);
            owned.push_back(std::move(col)); args.push_back(&owned.back());
        }
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_CONCAT_WS_DYN), args,
                                nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.concat_ws_dyn", out_col);
    }
    return false;
}

bool IsPrintfStringArgType(LogicalTypeId id) {
    return id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BOOLEAN || id == LogicalTypeId::DATE ||
           id == LogicalTypeId::TIME || id == LogicalTypeId::TIME_TZ || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_SEC || id == LogicalTypeId::TIMESTAMP_MS ||
           id == LogicalTypeId::TIMESTAMP_NS || id == LogicalTypeId::TIMESTAMP_TZ ||
           id == LogicalTypeId::HUGEINT || id == LogicalTypeId::UHUGEINT ||
           id == LogicalTypeId::INTERVAL || id == LogicalTypeId::UUID || id == LogicalTypeId::BLOB;
}

bool ParseWidthAndPrec(const std::string &s, size_t &pos, uint8_t &flags, uint32_t &w, uint32_t &p) {
    w = p = 0u;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        w = w * 10u + static_cast<uint32_t>(s[pos++] - '0');
        if (w > 255u) return false;
    }
    if (pos < s.size() && s[pos] == '.') {
        ++pos; flags |= 16u;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            p = p * 10u + static_cast<uint32_t>(s[pos++] - '0');
            if (p > 64u) return false;
        }
    }
    return true;
}

bool TryEvalPrintfOrFormatOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const BoundFunctionExpression &fn, const std::string &lname,
                                ExprLoweringSite site, DeviceColumn &out_col) {
    if ((lname != "printf" && lname != "format") || fn.children.empty() || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    bool fmt_null = false; std::string fmt;
    if (!sapi.library_loaded || !sapi.string_concat ||
        !TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[0], fmt_null, fmt)) return false;
    if (fmt_null) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }

    struct Piece {
        bool is_lit, has_fmt_spec;
        std::string lit;
        size_t arg_idx;
        uint8_t sb[8];
        Piece() : is_lit(true), has_fmt_spec(false), arg_idx(0u) { std::memset(sb, 0, sizeof(sb)); }
    };
    std::vector<Piece> pieces;
    const size_t num_args = fn.children.size() - 1u;
    std::vector<bool> arg_used(num_args, false), arg_re_i64(num_args, false);
    auto push_lit = [&](std::string &s) {
        if (s.empty()) return;
        if (!pieces.empty() && pieces.back().is_lit) pieces.back().lit.append(s);
        else { Piece p; p.lit = s; pieces.push_back(p); }
        s.clear();
    };
    auto set_spec = [](Piece &p, uint8_t kind, char conv, uint8_t al, uint8_t fill, uint8_t fl, uint32_t w, uint32_t pr) {
        p.has_fmt_spec = true;
        p.sb[0] = kind; p.sb[1] = static_cast<uint8_t>(conv); p.sb[2] = al; p.sb[3] = fill;
        p.sb[4] = fl; p.sb[5] = static_cast<uint8_t>(w); p.sb[6] = static_cast<uint8_t>(pr); p.sb[7] = 0u;
    };
    auto is_flt = [](char ch) { return ch == 'f' || ch == 'F' || ch == 'e' || ch == 'E' || ch == 'g' || ch == 'G'; };
    auto is_sint = [](const LogicalType &t) {
        return t.IsIntegral() && t.id() != LogicalTypeId::HUGEINT && t.id() != LogicalTypeId::UHUGEINT;
    };
    auto is_fdec = [](const LogicalType &t) {
        return t.id() == LogicalTypeId::FLOAT || t.id() == LogicalTypeId::DOUBLE || t.id() == LogicalTypeId::DECIMAL;
    };

    std::string cur_lit;
    if (lname == "printf") {
        size_t next_arg = 0u;
        for (size_t i = 0u; i < fmt.size(); ++i) {
            if (fmt[i] != '%') { cur_lit.push_back(fmt[i]); continue; }
            if (i + 1u >= fmt.size()) return false;
            if (fmt[i + 1u] == '%') { cur_lit.push_back('%'); ++i; continue; }
            size_t j = i + 1u; uint8_t fl = 0u, al = 0u;
            while (j < fmt.size()) {
                const char fc = fmt[j];
                if (fc == '-') { al = 1u; ++j; } else if (fc == '+') { fl |= 2u; ++j; }
                else if (fc == ' ') { fl |= 4u; ++j; } else if (fc == '0') { fl |= 1u; ++j; }
                else if (fc == '#') { fl |= 8u; ++j; } else break;
            }
            uint32_t w = 0u, pr = 0u;
            if (!ParseWidthAndPrec(fmt, j, fl, w, pr)) return false;
            const size_t ls = j; while (j < fmt.size() && fmt[j] == 'l') ++j;
            if (j >= fmt.size() || j - ls > 2u || next_arg >= num_args || !fn.children[1u + next_arg]) return false;
            const char sp = fmt[j];
            const bool is_isp = (sp == 'd' || sp == 'i' || sp == 'u' || sp == 'x' || sp == 'X' || sp == 'o');
            if (sp != 's' && !is_isp && !is_flt(sp)) return false;
            const LogicalType &at = fn.children[1u + next_arg]->return_type;
            if (at.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
            }
            if ((sp == 's' && (j != ls || !IsPrintfStringArgType(at.id()))) ||
                (is_isp && !is_sint(at)) || (is_flt(sp) && !is_fdec(at))) return false;
            const bool is_u = (at.id() == LogicalTypeId::UTINYINT || at.id() == LogicalTypeId::USMALLINT ||
                               at.id() == LogicalTypeId::UINTEGER || at.id() == LogicalTypeId::UBIGINT);
            const bool plain = (fl == 0u && al == 0u && w == 0u &&
                                (sp == 's' || sp == 'd' || sp == 'i' || (sp == 'u' && is_u)));
            if (plain && (sp == 'd' || sp == 'i') && at.id() == LogicalTypeId::UBIGINT) arg_re_i64[next_arg] = true;
            push_lit(cur_lit);
            Piece p; p.is_lit = false; p.arg_idx = 1u + next_arg;
            if (!plain) set_spec(p, 0u, (sp == 'i') ? 'd' : sp, al, ' ', fl, w, pr);
            pieces.push_back(p); arg_used[next_arg++] = true; i = j;
        }
    } else {
        size_t auto_idx = 0u; bool saw_auto = false, saw_man = false;
        for (size_t i = 0u; i < fmt.size(); ++i) {
            const char c = fmt[i];
            if (c == '{') {
                if (i + 1u < fmt.size() && fmt[i + 1u] == '{') { cur_lit.push_back('{'); ++i; continue; }
                const size_t close = fmt.find('}', i + 1u);
                if (close == std::string::npos) return false;
                const std::string in = fmt.substr(i + 1u, close - i - 1u);
                const size_t col = in.find(':');
                const std::string ip = (col == std::string::npos) ? in : in.substr(0u, col);
                const std::string sp = (col == std::string::npos) ? std::string() : in.substr(col + 1u);
                size_t idx = 0u;
                if (ip.empty()) { if (saw_man) return false; saw_auto = true; idx = auto_idx++; }
                else {
                    if (saw_auto) return false; saw_man = true;
                    for (size_t k = 0u; k < ip.size(); ++k) if (ip[k] < '0' || ip[k] > '9') return false;
                    idx = static_cast<size_t>(std::strtoull(ip.c_str(), nullptr, 10));
                }
                if (idx >= num_args || !fn.children[1u + idx]) return false;
                const LogicalType &at = fn.children[1u + idx]->return_type;
                if (at.id() == LogicalTypeId::SQLNULL) {
                    out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true;
                }
                Piece p; p.is_lit = false; p.arg_idx = 1u + idx;
                if (col != std::string::npos && !sp.empty()) {
                    size_t k = 0u; uint8_t fill = ' ', al = 0u, fl = 0u;
                    auto map_al = [](char ch) -> uint8_t { return ch == '<' ? 1u : (ch == '>' ? 2u : (ch == '^' ? 3u : 0u)); };
                    if (sp.size() >= 2u && map_al(sp[1]) != 0u) {
                        if (static_cast<unsigned char>(sp[0]) >= 0x80u) return false;
                        fill = static_cast<uint8_t>(sp[0]); al = map_al(sp[1]); k = 2u;
                    } else if (map_al(sp[0]) != 0u) { al = map_al(sp[0]); k = 1u; }
                    if (k < sp.size() && (sp[k] == '+' || sp[k] == '-' || sp[k] == ' ')) {
                        if (sp[k] == '+') fl |= 2u; else if (sp[k] == ' ') fl |= 4u; ++k;
                    }
                    if (k < sp.size() && sp[k] == '#') { fl |= 8u; ++k; }
                    if (k < sp.size() && sp[k] == '0') { fl |= 1u; ++k; }
                    uint32_t w = 0u, pr = 0u;
                    if (!ParseWidthAndPrec(sp, k, fl, w, pr)) return false;
                    char cv = (k < sp.size()) ? sp[k++] : 0;
                    if (k != sp.size()) return false;
                    if (cv == 0) { if (is_sint(at)) cv = 'd'; else if (is_fdec(at)) return false; else cv = 's'; }
                    const bool is_ic = (cv == 'd' || cv == 'b' || cv == 'o' || cv == 'x' || cv == 'X');
                    if ((!is_ic && !is_flt(cv) && cv != 's') || (cv == 's' && !IsPrintfStringArgType(at.id())) ||
                        (is_ic && ((fl & 16u) || !is_sint(at))) || (is_flt(cv) && !is_fdec(at))) return false;
                    set_spec(p, 1u, cv, al, fill, fl, w, pr);
                }
                push_lit(cur_lit); pieces.push_back(p); arg_used[idx] = true; i = close;
            } else if (c == '}') {
                if (i + 1u < fmt.size() && fmt[i + 1u] == '}') { cur_lit.push_back('}'); ++i; continue; }
                return false;
            } else cur_lit.push_back(c);
        }
    }
    push_lit(cur_lit);

    bool has_unused_null = false; DeviceColumn unused_null_mask;
    for (size_t a = 0u; a < num_args; ++a) {
        if (arg_used[a]) continue;
        if (!fn.children[1u + a] || fn.children[1u + a]->return_type.IsNested()) return false;
        if (fn.children[1u + a]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            if (fn.children[1u + a]->Cast<BoundConstantExpression>().value.IsNull()) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
            continue;
        }
        if (input.row_count == 0ULL) continue;
        DeviceColumn ua = EvaluateExprOnGpu(state, input, *fn.children[1u + a], site);
        if (ua.IsStoreRef() || ua.has_nulls) {
            if (ua.IsStoreRef() && ua.dtype == TENZZA_DTYPE_VARCHAR) { LoweredStringOp sop; sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES; ua = EvaluateStringOpOnGpu(state, sop, ua); }
            DeviceColumn isn = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, ua, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            unused_null_mask = has_unused_null ? EvalBinaryVmOp(state, TENZZA_EOP_OR, unused_null_mask, isn, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL) : std::move(isn);
            has_unused_null = true;
        }
    }
    auto apply_unused_null = [&](DeviceColumn col) {
        return has_unused_null ? EvalCaseWhenVmOp(state, unused_null_mask, MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id), col, fn.return_type) : std::move(col);
    };
    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true;
    }
    if (pieces.empty()) {
        out_col = apply_unused_null(MakeConstantColumnOnGpu(Value(""), fn.return_type, input.row_count, state.device_id)); return true;
    }
    auto format_to_str = [&](const DeviceColumn &col, DeviceColumn &dst) {
        return TryFormatTextOnGpu(state, col, LogicalType::VARCHAR, dst) ||
               TryEvalExtendedCastOnGpu(state, input, col, LogicalType::VARCHAR, false, dst);
    };
    std::vector<DeviceColumn> raw_args(num_args), pcols(pieces.size());
    for (size_t i = 0u; i < num_args; ++i) if (arg_used[i]) raw_args[i] = EvaluateExprOnGpu(state, input, *fn.children[1u + i], site);

    std::vector<const DeviceColumn *> seq; seq.reserve(pieces.size());
    bool any_full = false;
    for (size_t pi = 0u; pi < pieces.size(); ++pi) {
        const Piece &p = pieces[pi];
        if (p.is_lit) {
            pcols[pi] = MakeConstantColumnOnGpu(Value(p.lit), LogicalType::VARCHAR, 1ULL, state.device_id);
            seq.push_back(&pcols[pi]); continue;
        }
        const size_t aidx = p.arg_idx - 1u;
        DeviceColumn c = ShareColumn(raw_args[aidx]);
        if (p.has_fmt_spec) {
            const char cv = static_cast<char>(p.sb[1]);
            if (cv == 's' && c.logical_type.id() != LogicalTypeId::VARCHAR) {
                DeviceColumn txt; if (!format_to_str(c, txt)) return false;
                c = std::move(txt);
            } else if (is_flt(cv) && c.logical_type.id() != LogicalTypeId::DOUBLE) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
            if ((c.IsStoreRef() || c.IsIndexedStoreRef() || c.IsTransientDict()) && c.dtype != TENZZA_DTYPE_VARCHAR) {
                c = MaterializeStoreRefToFlatOnGpu(c, state.device_id);
            }
            DeviceColumn formatted;
            if (!TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PRINTF_FMT), {&c},
                                  reinterpret_cast<const char *>(p.sb), 8u, LogicalType::VARCHAR,
                                  TENZZA_DTYPE_VARCHAR, "str.printf_fmt_spec", formatted)) return false;
            c = std::move(formatted);
        } else {
            if (lname == "format" && c.logical_type.id() == LogicalTypeId::DECIMAL) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
            if (arg_re_i64[aidx]) {
                if (c.IsStoreRef() || c.IsIndexedStoreRef()) c = MaterializeStoreRefToFlatOnGpu(c, state.device_id);
                if (c.dtype != TENZZA_DTYPE_U64) return false;
                c.dtype = TENZZA_DTYPE_I64; c.logical_type = LogicalType::BIGINT;
            }
            if (c.logical_type.id() != LogicalTypeId::VARCHAR) {
                DeviceColumn txt; if (!format_to_str(c, txt)) return false;
                c = std::move(txt);
            }
            if (c.IsIndexedStoreRef() || c.IsTransientDict()) EnsureFlatOnGpu(c, state.device_id);
        }
        if (c.row_count == input.row_count) any_full = true;
        pcols[pi] = std::move(c); seq.push_back(&pcols[pi]);
    }
    if (pieces.size() == 1u) {
        out_col = pieces[0].is_lit
                      ? MakeConstantColumnOnGpu(Value(pieces[0].lit), fn.return_type, input.row_count, state.device_id)
                      : std::move(pcols[0]);
        out_col.logical_type = fn.return_type;
        out_col = apply_unused_null(std::move(out_col));
        return true;
    }
    DeviceColumn first_exp;
    if (!any_full && input.row_count > 1ULL && pieces[0].is_lit) {
        first_exp = MakeConstantColumnOnGpu(Value(pieces[0].lit), LogicalType::VARCHAR, input.row_count, state.device_id);
        seq[0] = &first_exp;
    }
    size_t pos = 0u; DeviceColumn acc; bool have_acc = false;
    while (pos < seq.size()) {
        std::vector<TenzzaColumnView> views; views.reserve(16u);
        if (have_acc) views.push_back(acc.MakeView());
        while (pos < seq.size() && views.size() < 16u) views.push_back(seq[pos++]->MakeView());
        ScopedRawViewGuard rg(state.device_id);
        const int32_t rc = sapi.string_concat(views.data(), static_cast<uint32_t>(views.size()), 1u,
                                              nullptr, 0u, 0u, &rg.view, state.device_id);
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: printf/format output exceeds 32-bit offset limit");
        }
        if (rc != TENZZA_STRING_OK) return false;
        acc = AdoptRawViewToOwnedColumnOnGpu(rg, fn.return_type, TENZZA_DTYPE_VARCHAR, state.device_id);
        have_acc = true;
        state.RecordVariant("str.printf_format", "string_concat");
        state.RecordKernelLaunch(1ULL);
    }
    out_col = apply_unused_null(std::move(acc));
    return true;
}

bool TryEvalDayMonthPiDecimalRoundOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const BoundFunctionExpression &fn, const std::string &lname,
                                        ExprLoweringSite site, DeviceColumn &out_col) {
    if ((lname == "dayname" || lname == "monthname") && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP && cid != LogicalTypeId::TIMESTAMP_TZ) return false;
        DeviceColumn tc = EvaluateExprOnGpu(state, input, *fn.children[0], site), raw, fin;
        if (!TryRunSingleStrftimeOnGpu(state, tc, lname == "dayname" ? "%A" : "%B", fn.return_type, raw)) return false;
        if (raw.row_count == 0ULL) { out_col = std::move(raw); return true; }
        const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
        if (!sapi.library_loaded || !sapi.string_case_when ||
            !TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT), {&tc},
                              nullptr, kMathTemporalIsFinite, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                              "temporal.isfinite_daymonth", fin)) return false;
        const TenzzaColumnView cv = fin.MakeView(), tv = raw.MakeView();
        ScopedRawViewGuard rg(state.device_id);
        if (sapi.string_case_when(&cv, &tv, 1u, nullptr, raw.row_count, &rg.view, state.device_id) != TENZZA_STRING_OK) return false;
        out_col = AdoptRawViewToOwnedColumnOnGpu(rg, fn.return_type, TENZZA_DTYPE_VARCHAR, state.device_id);
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (lname == "pi" && fn.children.empty() && fn.return_type.id() == LogicalTypeId::DOUBLE) {
        out_col = MakeConstantColumnOnGpu(Value::DOUBLE(3.14159265358979323846), fn.return_type,
                                          input.row_count, state.device_id);
        return true;
    }
    if ((lname == "floor" || lname == "ceil" || lname == "trunc" || lname == "round") &&
        (fn.children.size() == 1u || (lname == "round" && fn.children.size() == 2u)) && fn.children[0]) {
        if (fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL && fn.return_type.id() == LogicalTypeId::DECIMAL) {
            const uint8_t in_w = DecimalType::GetWidth(fn.children[0]->return_type), in_s = DecimalType::GetScale(fn.children[0]->return_type);
            const uint8_t out_w = DecimalType::GetWidth(fn.return_type), out_s = DecimalType::GetScale(fn.return_type);
            const TenzzaDType odt = (out_w <= 18u) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128;
            if (odt == ((in_w <= 18u) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128)) {
                int64_t digits = 0LL;
                if (fn.children.size() == 2u) {
                    bool dn = false;
                    if (!fn.children[1] || !TryExtractConstInt64Value(*fn.children[1], dn, digits)) return false;
                    if (dn) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
                    if (digits < -38LL || digits > 38LL) return false;
                }
                const uint8_t exp_s = (lname == "round" && digits > 0LL)
                                          ? static_cast<uint8_t>(std::min<int64_t>(digits, static_cast<int64_t>(in_s)))
                                          : 0u;
                if (out_s == exp_s) {
                    DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                    const uint32_t sub = (lname == "ceil") ? kMathDecCeil
                                                           : ((lname == "trunc") ? kMathDecTrunc
                                                                                 : ((lname == "round") ? kMathDecRound : kMathDecFloor));
                    char p[3] = {static_cast<char>(in_s), static_cast<char>(static_cast<int8_t>(digits)), 0};
                    return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MATH_EXT),
                                            {&x}, p, sub, fn.return_type, odt, "math.dec_round_floor", out_col);
                }
            }
        }
        if (fn.children.size() == 1u && fn.children[0]->return_type.IsIntegral()) {
            DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            return FinishCastIfNeeded(state, x, fn.return_type, out_col);
        }
    }
    return false;
}

} // namespace

// ============================================================================
// Public dyn_dispatch Implementation
// ============================================================================

const DeviceTable *PushActiveFilterMask(const ExecRuntimeState &s, const DeviceTable &t) { return g_active_masks.Swap(s, &t, nullptr); }
void PopActiveFilterMask(const ExecRuntimeState &s, const DeviceTable *prev) { (void)g_active_masks.Swap(s, prev, nullptr); }
const DeviceTable *GetActiveFilterMaskTable(const ExecRuntimeState &s) { return g_active_masks.Get(s, nullptr); }
void EnterAllowedMaskedTryHostScope(const ExecRuntimeState &s) { g_try_host_depths.AddDelta(s, 1); }
void LeaveAllowedMaskedTryHostScope(const ExecRuntimeState &s) { g_try_host_depths.AddDelta(s, -1); }
bool IsInsideAllowedMaskedTryHostScope(const ExecRuntimeState &s) { return g_try_host_depths.Get(s, 0) > 0; }

bool IsDynamicIntArgType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT || id == LogicalTypeId::INTEGER ||
           id == LogicalTypeId::BIGINT || id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}
bool IsIntOrHugeIntLogicalType(LogicalTypeId id) {
    return id == LogicalTypeId::HUGEINT || id == LogicalTypeId::UHUGEINT ||
           id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT || id == LogicalTypeId::INTEGER ||
           id == LogicalTypeId::BIGINT || id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

void MapDynInvalidArgOrThrow(int32_t rc, const TenzzaColumnView &view) {
    if (rc != TENZZA_STRING_ERR_INVALID_ARG) return;
    switch (view.has_nulls) {
    case 7u: throw ConversionException("Value cannot be converted to the requested SQL type");
    case 6u: throw ConversionException("Failure in decode: could not convert blob to UTF8 string, the blob contained invalid UTF8 characters");
    case 5u: throw InvalidInputException("Failed to decode string using URL decoding - decoded value is invalid UTF8");
    case 4u: throw SyntaxException("Invalid pattern syntax in GPU scalar function");
    case 3u: throw InvalidInputException("Invalid input argument in GPU scalar function");
    case 2u: throw OutOfRangeException("Scalar argument out of range");
    default: break;
    }
}

bool TryRunDynOpOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t mode,
                      const std::vector<const DeviceColumn *> &arg_cols, const char *h_sep_or_null,
                      uint32_t sep_len, const LogicalType &out_ltype, TenzzaDType out_dtype,
                      const char *variant_tag, DeviceColumn &out_col, bool allow_store_ref_retry,
                      uint64_t dst_reserved_m2_init) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || !sapi.string_concat) return false;
    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id); return true;
    }
    for (int pass = 0; pass < 2; ++pass) {
        ScopedRawViewGuard guard(state.device_id);
        guard.view._reserved_m2 = dst_reserved_m2_init;
        std::vector<DeviceColumn> mat; mat.reserve(arg_cols.size());
        std::vector<TenzzaColumnView> views; views.reserve(arg_cols.size() + 1u);
        for (size_t i = 0u; i < arg_cols.size(); ++i) {
            const DeviceColumn *col = arg_cols[i];
            if (!col) {
                TenzzaColumnView nv; std::memset(&nv, 0, sizeof(nv));
                nv.dtype = TENZZA_DTYPE_VARCHAR; nv.storage_kind = TENZZA_STORAGE_FLAT;
                nv.row_count = 1ULL; nv.has_nulls = 1u;
                views.push_back(nv); continue;
            }
            const bool need_flat = (col->dtype != TENZZA_DTYPE_VARCHAR && col->IsStoreRef()) ||
                                   col->IsIndexedStoreRef() ||
                                   (pass == 1 && col->dtype == TENZZA_DTYPE_VARCHAR &&
                                    (col->IsStoreRef() || col->IsTransientDict()));
            if (need_flat) { mat.push_back(MaterializeStoreRefToFlatOnGpu(*col, state.device_id)); col = &mat.back(); }
            views.push_back(col->MakeView());
        }
        const bool use_mask = input.has_filter_bitmask && !input.filter_bitmask.Empty();
        if (use_mask) {
            TenzzaColumnView mv; std::memset(&mv, 0, sizeof(mv));
            mv.dtype = TENZZA_DTYPE_BOOL; mv.storage_kind = TENZZA_STORAGE_FLAT;
            mv.row_count = input.row_count; mv.has_nulls = 1u;
            mv.d_valid_bits = input.filter_bitmask.As<uint64_t>();
            views.push_back(mv);
        }
        const int32_t rc = sapi.string_concat(views.data(), static_cast<uint32_t>(views.size()), mode,
                                              h_sep_or_null, sep_len, use_mask ? 1u : 0u, &guard.view,
                                              state.device_id);
        if (rc == TENZZA_STRING_OK) {
            out_col = AdoptRawViewToOwnedColumnOnGpu(guard, out_ltype, out_dtype, state.device_id);
            state.RecordVariant(variant_tag, "string_dynamic");
            state.RecordKernelLaunch(1ULL);
            return true;
        }
        if (pass == 0 && allow_store_ref_retry && rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
            bool any_comp = false;
            for (size_t i = 0u; i < arg_cols.size(); ++i)
                if (arg_cols[i] && arg_cols[i]->dtype == TENZZA_DTYPE_VARCHAR && (arg_cols[i]->IsStoreRef() || arg_cols[i]->IsTransientDict())) { any_comp = true; break; }
            if (any_comp) {
                TenzzaMemoryArbitratorStats arb{};
                if (input.row_count > 4000000ULL && IsPrimitivesEngineLoadedNow() && GetPrimitivesApi().mem_arbitrator_stats &&
                    GetPrimitivesApi().mem_arbitrator_stats(state.device_id, &arb) == TENZZA_PRIM_OK && arb.effective_budget_bytes > 0ULL) {
                    const uint64_t live = arb.store_live_bytes + arb.query_live_bytes + arb.scratch_live_bytes;
                    const uint64_t avail = (arb.effective_budget_bytes > live) ? (arb.effective_budget_bytes - live) : 0ULL;
                    if (avail < std::max<uint64_t>(input.row_count * 48ULL, arb.effective_budget_bytes / 4ULL)) {
                        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: dynamic string flat retry skipped under tight VRAM headroom");
                    }
                }
                continue;
            }
        }
        MapDynInvalidArgOrThrow(rc, guard.view);
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: dynamic scalar op output exceeds 32-bit offset limit");
        }
        MapStringEngineStatusToDuckDBException(rc, variant_tag);
    }
    return false;
}

bool TryDispatchDynScalarOpTableOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, const std::string &lname,
                                      ExprLoweringSite site, const DynScalarOpSpec *table,
                                      size_t count, DeviceColumn &out_col) {
    const size_t arity = fn.children.size();
    for (size_t i = 0u; i < count; ++i) {
        const DynScalarOpSpec &sp = table[i];
        if (arity < sp.min_args || arity > sp.max_args || lname != sp.name) continue;
        LogicalType gpu_lt; TenzzaDType gpu_dt = TENZZA_DTYPE_I64;
        if (!ResolveDynRetType(fn.return_type, sp.ret_kind, gpu_lt, gpu_dt)) continue;
        bool match = true, any_null = false;
        for (size_t a = 0u; a < arity; ++a) {
            if (!fn.children[a]) { match = false; break; }
            const LogicalType &ct = fn.children[a]->return_type;
            if (ct.id() == LogicalTypeId::SQLNULL) {
                if ((sp.flags & DYN_FLAG_NULL_SC) != 0u) { any_null = true; continue; }
                match = false; break;
            }
            if (!CheckDynArgType(ct, fn.return_type, sp.arg_kinds[a])) { match = false; break; }
        }
        if (!match) continue;
        if (fn.return_type.id() == LogicalTypeId::VARCHAR) CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        for (size_t a = 0u; a < arity; ++a) {
            if (fn.children[a]->return_type.id() == LogicalTypeId::VARCHAR) {
                CheckNonBinaryCollationInTypeOrThrow(fn.children[a]->return_type);
            }
        }
        if (any_null) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }

        const bool is_sim = (sp.mode == static_cast<uint8_t>(TENZZA_STR_DYN_SIMILARITY));
        bool sn[3] = {false, false, false}, sc[3] = {false, false, false};
        for (size_t a = 0u; is_sim && a < arity && a < 3u; ++a) {
            if (fn.children[a]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) continue;
            const auto &ce = fn.children[a]->Cast<BoundConstantExpression>();
            if (ce.value.IsNull()) sn[a] = true; else sc[a] = (a >= 2u || ce.return_type.id() == LogicalTypeId::VARCHAR);
        }
        if (sn[0] || sn[1] || sn[2]) { out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id); return true; }
        std::vector<DeviceColumn> owned; owned.reserve(arity);
        std::vector<const DeviceColumn *> args; args.reserve(arity);
        for (size_t a = 0u; a < arity; ++a) {
            const bool use_1row = is_sim && input.row_count > 1ULL &&
                ((a < 2u && sc[0] != sc[1] && sc[a]) || (a == 2u && sc[2] && !(sc[0] && sc[1])));
            DeviceColumn c = use_1row ? MakeConstantColumnOnGpu(fn.children[a]->Cast<BoundConstantExpression>().value, fn.children[a]->return_type, 1ULL, state.device_id)
                                      : EvaluateExprOnGpu(state, input, *fn.children[a], site);
            const DynArgKind ak = static_cast<DynArgKind>(sp.arg_kinds[a]);
            if (ak == DYN_ARG_ANY_TO_F64 && c.dtype != TENZZA_DTYPE_F64) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
            else if (ak == DYN_ARG_INT_TO_I32_OR_I64 && c.dtype != TENZZA_DTYPE_I32 && c.dtype != TENZZA_DTYPE_I64) c = CastColumnOnGpu(state, c, LogicalType::BIGINT);
            else if ((sp.flags & DYN_FLAG_COERCE_ARGS_I64) && c.dtype != TENZZA_DTYPE_I64) c = CastColumnOnGpu(state, c, LogicalType::BIGINT);
            else if ((sp.flags & DYN_FLAG_COERCE_ARG1_I32) && a == 1u && c.dtype != TENZZA_DTYPE_I32) c = CastColumnOnGpu(state, c, LogicalType::INTEGER);
            else if ((sp.flags & DYN_FLAG_COERCE_LAST_F64) && a + 1u == arity && c.dtype != TENZZA_DTYPE_F64) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
            owned.push_back(std::move(c)); args.push_back(&owned.back());
        }

        char params[3] = {0, 0, 0}; const char *h_sep = nullptr; uint32_t sep_len = sp.sub_op;
        const LogicalTypeId id0 = (arity > 0u) ? fn.children[0]->return_type.id() : LogicalTypeId::INVALID;
        if (sp.sub_op_kind == DYN_SUBOP_UHUGE_FLAG_0_1) sep_len = (id0 == LogicalTypeId::UHUGEINT) ? 1u : 0u;
        else if (sp.sub_op_kind == DYN_SUBOP_UHUGE_FLAG_1_2) sep_len = (id0 == LogicalTypeId::UHUGEINT) ? 2u : 1u;
        else if (sp.sub_op_kind == DYN_SUBOP_PARAM0_UHUGE_0_1) {
            params[0] = static_cast<char>((id0 == LogicalTypeId::UHUGEINT) ? 1 : 0); h_sep = params;
        } else if (sp.sub_op_kind == DYN_SUBOP_ROUND_DYN) {
            sep_len = (fn.return_type.id() == LogicalTypeId::FLOAT || fn.return_type.id() == LogicalTypeId::DOUBLE)
                          ? kMathRoundFloatDyn : kMathRoundIntDyn;
        }

        DeviceColumn res;
        return TryRunDynOpOnGpu(state, input, sp.mode, args, h_sep, sep_len, gpu_lt, gpu_dt,
                                sp.variant_tag, res) &&
               FinishCastIfNeeded(state, res, fn.return_type, out_col);
    }
    return false;
}

bool TryQueryFixedSessionTz(ClientContext &client, int32_t &offset_min_out, uint8_t &tz_id_out,
                            std::string &tz_name_out) {
    offset_min_out = 0; tz_id_out = 0u; tz_name_out.clear();
    Value tz_val;
    if (!client.TryGetCurrentSetting("TimeZone", tz_val) || tz_val.IsNull()) {
        tz_name_out = "UTC"; tz_id_out = 1u; return true;
    }
    tz_name_out = tz_val.ToString();
    return TryResolveFixedTzName(tz_name_out, offset_min_out, tz_id_out);
}

bool RunTzdbZoneEvalOnGpu(ExecRuntimeState &state, const DeviceColumn &src, int32_t op_kind,
                          const std::string &zone, const LogicalType &out_type,
                          DeviceColumn &out_col, int32_t date_part, bool throw_on_err) {
    const auto eval_tz = GetM6LongTailApi().eval_tzdb_zone;
    if (!eval_tz || !GetPrimitivesApi().device_free || src.host_source) return false;
    DeviceColumn flat = src.IsFlat() ? ShareColumn(src) : MaterializeStoreRefToFlatOnGpu(src, state.device_id);
    if (flat.dtype != TENZZA_DTYPE_I64 || !flat.IsFlat()) return false;
    TenzzaTzdbEvalSpec spec; std::memset(&spec, 0, sizeof(spec));
    spec.op_kind = op_kind; spec.date_part = date_part;
    spec.h_tz_name = zone.c_str(); spec.tz_name_len = static_cast<uint32_t>(zone.size());
    const TenzzaColumnView sv = flat.MakeView();
    DeviceColumn dst = AllocateDeviceColumn(out_type, TENZZA_DTYPE_I64, flat.row_count, 0ULL,
                                            sv.d_valid_bits != nullptr, state.device_id);
    TenzzaColumnView dv = dst.MakeMutableView();
    const int32_t rc = eval_tz(&sv, &spec, &dv, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
    if (rc != TENZZA_EXPR_OK) {
        if (!throw_on_err) return false;
        if (state.exec_ctx.client.interrupted) throw InterruptException();
        throw InvalidInputException("tzdb_zone failed (engine status %d)", rc);
    }
    if (throw_on_err && (dv.row_count != flat.row_count || (dv.has_nulls && !dv.d_valid_bits))) {
        throw InternalException("Invalid column returned by tzdb_zone");
    }
    dst.row_count = dv.row_count; dst.has_nulls = (dv.has_nulls != 0u); dst.byte_count = dv.byte_count;
    out_col = std::move(dst);
    return true;
}

bool TryEvalCastOrTryCastVarcharOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const DeviceColumn &src_col, const LogicalType &target_type,
                                      bool try_cast, DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (target_type.id() == LogicalTypeId::VARCHAR) {
        out_col = ShareColumn(src_col); out_col.logical_type = target_type; return true;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || !api.expr_eval_try_cast_varchar) return false;

    int32_t kind = 0, dec_w = 0, dec_s = 0;
    TenzzaDType phys_dt = TENZZA_DTYPE_I64;
    struct SimpleMap { LogicalTypeId id; int32_t k; TenzzaDType dt; };
    static const SimpleMap kMap[] = {
        {LogicalTypeId::TINYINT, TENZZA_TRYCAST_I8, TENZZA_DTYPE_I8},
        {LogicalTypeId::SMALLINT, TENZZA_TRYCAST_I16, TENZZA_DTYPE_I16},
        {LogicalTypeId::INTEGER, TENZZA_TRYCAST_I32, TENZZA_DTYPE_I32},
        {LogicalTypeId::BIGINT, TENZZA_TRYCAST_I64, TENZZA_DTYPE_I64},
        {LogicalTypeId::UTINYINT, TENZZA_TRYCAST_U8, TENZZA_DTYPE_U8},
        {LogicalTypeId::USMALLINT, TENZZA_TRYCAST_U16, TENZZA_DTYPE_U16},
        {LogicalTypeId::UINTEGER, TENZZA_TRYCAST_U32, TENZZA_DTYPE_U32},
        {LogicalTypeId::UBIGINT, TENZZA_TRYCAST_U64, TENZZA_DTYPE_U64},
        {LogicalTypeId::FLOAT, TENZZA_TRYCAST_F32, TENZZA_DTYPE_F32},
        {LogicalTypeId::DOUBLE, TENZZA_TRYCAST_F64, TENZZA_DTYPE_F64},
        {LogicalTypeId::BOOLEAN, TENZZA_TRYCAST_BOOL, TENZZA_DTYPE_BOOL},
        {LogicalTypeId::DATE, TENZZA_TRYCAST_DATE, TENZZA_DTYPE_I32},
        {LogicalTypeId::TIMESTAMP, TENZZA_TRYCAST_TIMESTAMP, TENZZA_DTYPE_I64},
        {LogicalTypeId::HUGEINT, 14, TENZZA_DTYPE_I128}};
    bool matched = false;
    for (size_t i = 0u; i < sizeof(kMap) / sizeof(kMap[0]); ++i) {
        if (target_type.id() == kMap[i].id) { kind = kMap[i].k; phys_dt = kMap[i].dt; matched = true; break; }
    }
    if (!matched && target_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        int32_t off_min = 0; uint8_t tz_id = 0u; std::string tz_name;
        if (!TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name)) return false;
        const uint16_t enc = EncodeFixedTzOffsetMin(off_min);
        kind = static_cast<int32_t>(TENZZA_TRYCAST_TIMESTAMP) | 0x200;
        dec_w = static_cast<int32_t>(enc & 0xFFu); dec_s = static_cast<int32_t>((enc >> 8u) & 0xFFu);
        matched = true;
    } else if (!matched && target_type.id() == LogicalTypeId::DECIMAL) {
        dec_w = DecimalType::GetWidth(target_type); dec_s = DecimalType::GetScale(target_type);
        if (dec_w >= 1 && dec_w <= 18) { kind = TENZZA_TRYCAST_DECIMAL64; matched = TryMapLogicalTypeToBridgeDType(target_type, phys_dt); }
        else if (dec_w >= 19 && dec_w <= 38) { kind = 14; phys_dt = TENZZA_DTYPE_I128; matched = true; }
    }
    if (!matched) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(target_type, phys_dt, 0ULL, 0ULL, true, state.device_id); return true;
    }
    if (!try_cast) kind |= 0x100;
    const DeviceColumn *eff = &src_col; DeviceColumn flat_h;
    if (src_col.IsIndexedStoreRef()) {
        flat_h = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id); eff = &flat_h;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(target_type, phys_dt, eff->row_count, 0ULL, true, state.device_id);
        TenzzaColumnView sv = eff->MakeView(), dv = dst.MakeMutableView();
        if (input.has_filter_bitmask && !input.filter_bitmask.Empty() && input.row_count == eff->row_count) {
            sv._reserved_m2 = reinterpret_cast<uint64_t>(input.filter_bitmask.As<uint64_t>());
        }
        const int32_t rc = api.expr_eval_try_cast_varchar(&sv, kind, dec_w, dec_s, &dv, state.device_id);
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
            if ((dv._reserved_m2 & 3ULL) != 0ULL) return false;
            if (attempt == 0 && (eff->IsStoreRef() || eff->IsTransientDict())) { flat_h = MaterializeStoreRefToFlatOnGpu(*eff, state.device_id); eff = &flat_h; continue; }
            return false;
        }
        if (rc != TENZZA_EXPR_OK) MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_try_cast_varchar");
        dst.row_count = dv.row_count; dst.has_nulls = (dv.has_nulls != 0u);
        state.RecordVariant(try_cast ? "expr.try_cast_varchar" : "expr.cast_varchar", "expr_try_cast_varchar");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

bool TryEvalExtendedCastOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const DeviceColumn &src, const LogicalType &dst_type, bool try_cast,
                              DeviceColumn &out_col) {
    const LogicalTypeId sid = src.logical_type.id(), did = dst_type.id();
    if (sid == LogicalTypeId::INTERVAL && did == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(dst_type);
        return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), {&src},
                                nullptr, 1u, dst_type, TENZZA_DTYPE_VARCHAR, "cast.interval_to_str", out_col);
    }
    if (sid == LogicalTypeId::TIME_TZ && did == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(dst_type);
        const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
        if (!sapi.library_loaded || !sapi.string_concat) return false;
        if (src.row_count == 0ULL) { out_col = AllocateDeviceColumn(dst_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true; }
        auto ci64 = [&](int64_t v) { return MakeConstantColumnOnGpu(Value::BIGINT(v), LogicalType::BIGINT, src.row_count, state.device_id); };
        DeviceColumn c0 = ci64(0LL), c3600 = ci64(3600LL), c60 = ci64(60LL);
        DeviceColumn t_us = EvalBinaryVmOp(state, TENZZA_EOP_BIT_AND, EvalBinaryVmOp(state, TENZZA_EOP_BIT_SHR, src, ci64(24LL), LogicalType::BIGINT, TENZZA_DTYPE_I64), ci64(0xFFFFFFFFFFLL), LogicalType::TIME, TENZZA_DTYPE_I64);
        DeviceColumn t_str; if (!TryFormatTextOnGpu(state, t_us, LogicalType::VARCHAR, t_str)) return false;
        DeviceColumn off_s = EvalBinaryVmOp(state, TENZZA_EOP_SUBTRACT, ci64(57599LL), EvalBinaryVmOp(state, TENZZA_EOP_BIT_AND, src, ci64(0xFFFFFFLL), LogicalType::BIGINT, TENZZA_DTYPE_I64), LogicalType::BIGINT, TENZZA_DTYPE_I64);
        DeviceColumn sign_s = EvalCaseWhenVarcharLitVmOp(state, EvalBinaryVmOp(state, TENZZA_EOP_LESS_THAN, off_s, c0, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL), nullptr, true, false, "-", true, false, "+", LogicalType::VARCHAR);
        DeviceColumn ab = EvalUnaryVmOp(state, TENZZA_EOP_ABS, off_s, LogicalType::BIGINT, TENZZA_DTYPE_I64);
        DeviceColumn hh = EvalBinaryVmOp(state, TENZZA_EOP_INT_DIV, ab, c3600, LogicalType::BIGINT, TENZZA_DTYPE_I64);
        DeviceColumn rem = EvalBinaryVmOp(state, TENZZA_EOP_MOD, ab, c3600, LogicalType::BIGINT, TENZZA_DTYPE_I64);
        DeviceColumn mm = EvalBinaryVmOp(state, TENZZA_EOP_INT_DIV, rem, c60, LogicalType::BIGINT, TENZZA_DTYPE_I64);
        DeviceColumn ss = EvalBinaryVmOp(state, TENZZA_EOP_MOD, rem, c60, LogicalType::BIGINT, TENZZA_DTYPE_I64);
        const char sp2[8] = {0, 'd', 0, ' ', 1, 2, 0, 0}; DeviceColumn hh_s, mm_s, ss_s;
        if (!TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PRINTF_FMT), {&hh}, sp2, 8u, LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, "cast.timetz_to_str", hh_s) ||
            !TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PRINTF_FMT), {&mm}, sp2, 8u, LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, "cast.timetz_to_str", mm_s) ||
            !TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PRINTF_FMT), {&ss}, sp2, 8u, LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, "cast.timetz_to_str", ss_s)) return false;
        DeviceColumn col_lit = MakeConstantColumnOnGpu(Value(":"), LogicalType::VARCHAR, 1ULL, state.device_id), mm_opt, ss_opt;
        auto opt_part = [&](const DeviceColumn &v, const DeviceColumn &vs, DeviceColumn &po) -> bool {
            TenzzaColumnView cv[2] = {col_lit.MakeView(), vs.MakeView()}; ScopedRawViewGuard rg(state.device_id);
            if (sapi.string_concat(cv, 2u, 1u, nullptr, 0u, 0u, &rg.view, state.device_id) != TENZZA_STRING_OK) return false;
            DeviceColumn p = AdoptRawViewToOwnedColumnOnGpu(rg, LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, state.device_id);
            po = EvalCaseWhenVarcharLitVmOp(state, EvalBinaryVmOp(state, TENZZA_EOP_NOT_EQUAL, v, c0, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL), &p, false, false, "", false, false, "", LogicalType::VARCHAR);
            return true;
        };
        if (!opt_part(mm, mm_s, mm_opt) || !opt_part(ss, ss_s, ss_opt)) return false;
        TenzzaColumnView all_v[5] = {t_str.MakeView(), sign_s.MakeView(), hh_s.MakeView(), mm_opt.MakeView(), ss_opt.MakeView()}; ScopedRawViewGuard rg(state.device_id);
        if (sapi.string_concat(all_v, 5u, 1u, nullptr, 0u, 0u, &rg.view, state.device_id) != TENZZA_STRING_OK) return false;
        out_col = AdoptRawViewToOwnedColumnOnGpu(rg, dst_type, TENZZA_DTYPE_VARCHAR, state.device_id);
        state.RecordVariant("cast.timetz_to_str", "string_concat"); state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (sid == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(src.logical_type);
        uint32_t sub = 0u; uint8_t rk = MapTsResKind(did); TenzzaDType odt = TENZZA_DTYPE_I64;
        if (did == LogicalTypeId::TIME) sub = 2u;
        else if (did == LogicalTypeId::UUID) { sub = 3u; odt = TENZZA_DTYPE_I128; }
        else if (did == LogicalTypeId::BLOB) { sub = 4u; odt = TENZZA_DTYPE_VARCHAR; }
        else if (did == LogicalTypeId::UHUGEINT) { sub = 5u; odt = TENZZA_DTYPE_I128; }
        else if (rk != 0u) sub = 6u;
        if (sub != 0u) {
            char p[3] = {static_cast<char>(try_cast ? 1 : 0), static_cast<char>(rk), 0};
            return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), {&src},
                                    p, sub, dst_type, odt, "cast.str_ext", out_col);
        }
    }
    if ((sid == LogicalTypeId::UHUGEINT || did == LogicalTypeId::UHUGEINT) && sid != did) {
        const LogicalType &o = (sid == LogicalTypeId::UHUGEINT) ? dst_type : src.logical_type;
        TenzzaDType odt = TENZZA_DTYPE_I128;
        if ((o.IsIntegral() || o.id() == LogicalTypeId::FLOAT || o.id() == LogicalTypeId::DOUBLE ||
             o.id() == LogicalTypeId::BOOLEAN) && TryMapLogicalTypeToBridgeDType(dst_type, odt)) {
            char p[3] = {static_cast<char>(try_cast ? 1 : 0), static_cast<char>(did == LogicalTypeId::UHUGEINT ? 1 : 0),
                         static_cast<char>(odt)};
            return TryRunDynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), {&src},
                                    p, 7u, dst_type, odt, "cast.uhugeint_num", out_col);
        }
    }
    return (sid == LogicalTypeId::TIMESTAMP_TZ || did == LogicalTypeId::TIMESTAMP_TZ) &&
           TryEvalTimestamptzCastOnGpu(state, src, dst_type, out_col);
}

bool TryRunSingleStrftimeOnGpu(ExecRuntimeState &state, const DeviceColumn &temporal_in,
                               const std::string &fmt_str, const LogicalType &out_ltype, DeviceColumn &out_col) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    std::string fmt_err;
    if (!api.library_loaded || !api.expr_eval_strftime || !ValidateExtendedStrftimeFormat(fmt_str, fmt_err)) return false;
    const LogicalTypeId tid = temporal_in.logical_type.id();
    uint64_t meta = 0ULL;
    DeviceColumn work = ShareColumn(temporal_in);
    if (tid == LogicalTypeId::TIMESTAMP_TZ) {
        int32_t off_min = 0; uint8_t tz_id = 0u; std::string tz_name;
        if (TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name)) {
            if (tz_id == 0u && fmt_str.find("%Z") != std::string::npos) return false;
            if (off_min != 0) {
                DeviceColumn sh;
                if (!TryShiftTimestampMicrosByMinutesOnGpu(state, work, off_min, false, LogicalType::TIMESTAMP, sh)) return false;
                work = std::move(sh);
            }
            meta = 0x10ULL | (static_cast<uint64_t>(EncodeFixedTzOffsetMin(off_min)) << 8u) |
                   (static_cast<uint64_t>(tz_id) << 24u);
        } else {
            if (fmt_str.find("%z") != std::string::npos || fmt_str.find("%Z") != std::string::npos) return false;
            DeviceColumn sh;
            if (!TryRunSessionTzdbCastShiftOnGpu(state, work, TENZZA_TZ_TO_LOCAL_TS, LogicalType::TIMESTAMP, sh)) return false;
            work = std::move(sh);
        }
    } else if (tid == LogicalTypeId::TIME) meta = 1ULL;
    else if (MapTsResKind(tid) != 0u) meta = static_cast<uint64_t>(MapTsResKind(tid) + 1u);
    else if (tid != LogicalTypeId::DATE && tid != LogicalTypeId::TIMESTAMP) return false;

    if (work.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true;
    }
    if (work.IsStoreRef() || work.IsIndexedStoreRef() || work.IsTransientDict()) {
        work = MaterializeStoreRefToFlatOnGpu(work, state.device_id);
    }
    const uint64_t est = std::max<uint64_t>(16ULL, static_cast<uint64_t>(fmt_str.size()) + 16ULL);
    uint64_t cap = std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(64ULL, work.row_count * est));
    for (int a = 0; a < 3; ++a) {
        DeviceColumn dst = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, work.row_count, cap, true, state.device_id);
        TenzzaColumnView sv = work.MakeView(), dv = dst.MakeMutableView();
        sv._reserved_m2 = meta;
        const int32_t rc = api.expr_eval_strftime(&sv, fmt_str.data(), static_cast<uint32_t>(fmt_str.size()), &dv, state.device_id);
        if (rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL && a < 2) {
            uint64_t nc = std::max<uint64_t>(dv.byte_count, cap * 2ULL);
            if (nc > 0xF0000000ULL && dv.byte_count <= 0xF0000000ULL) nc = dv.byte_count;
            if (nc > cap) { cap = nc; continue; }
        }
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
        if (rc != TENZZA_EXPR_OK) MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_strftime");
        dst.row_count = dv.row_count; dst.byte_count = dv.byte_count; dst.has_nulls = (dv.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime"); state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst); return true;
    }
    return false;
}

bool TryEvalDynamicStrftimeOnGpu(ExecRuntimeState &state, const DeviceColumn &temporal_col,
                                 const DeviceColumn &fmt_col, const LogicalType &out_ltype, DeviceColumn &out_col) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t n = temporal_col.row_count;
    if (!sapi.library_loaded || !sapi.string_case_when || !sapi.expr_eval_strftime || !papi.memcpy_d2h) return false;
    if (n == 0ULL) { out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true; }
    if (fmt_col.row_count != n && fmt_col.row_count != 1ULL) return false;
    DeviceColumn ffmt = (fmt_col.IsStoreRef() || fmt_col.IsIndexedStoreRef() || fmt_col.IsTransientDict())
                            ? MaterializeStoreRefToFlatOnGpu(fmt_col, state.device_id) : ShareColumn(fmt_col);
    if (ffmt.byte_count > (16ULL << 20)) return false;

    std::vector<uint32_t> ho(ffmt.row_count + 1ULL, 0u);
    std::vector<uint8_t> hc(std::max<uint64_t>(1ULL, ffmt.byte_count), 0u);
    std::vector<uint64_t> hv;
    if (papi.memcpy_d2h(ho.data(), ffmt.offsets.Data(), (ffmt.row_count + 1ULL) * sizeof(uint32_t), state.device_id) != 0 ||
        (ffmt.byte_count > 0ULL && papi.memcpy_d2h(hc.data(), ffmt.data.Data(), ffmt.byte_count, state.device_id) != 0)) return false;
    if (ffmt.has_nulls && !ffmt.valid_bits.Empty()) {
        hv.resize(BitmaskWordCount(ffmt.row_count), 0ULL);
        if (papi.memcpy_d2h(hv.data(), ffmt.valid_bits.Data(), hv.size() * sizeof(uint64_t), state.device_id) != 0) return false;
    }
    std::vector<std::string> ufmts; std::unordered_map<std::string, size_t> seen;
    for (uint64_t r = 0ULL; r < ffmt.row_count; ++r) {
        if (!hv.empty() && ((hv[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) continue;
        const uint32_t s = ho[r], e = ho[r + 1ULL];
        if (e < s || e > ffmt.byte_count) return false;
        std::string f(reinterpret_cast<const char *>(hc.data() + s), e - s);
        if (seen.find(f) == seen.end()) {
            std::string err;
            if (!ValidateExtendedStrftimeFormat(f, err) || ufmts.size() >= 64u) return false;
            seen[f] = ufmts.size(); ufmts.push_back(f);
        }
    }
    if (ufmts.empty()) { out_col = MakeAllNullColumnOnGpu(out_ltype, n, state.device_id); return true; }
    if (ufmts.size() == 1u && !ffmt.has_nulls) return TryRunSingleStrftimeOnGpu(state, temporal_col, ufmts[0], out_ltype, out_col);

    std::vector<DeviceColumn> conds, thens; conds.reserve(ufmts.size()); thens.reserve(ufmts.size());
    std::vector<TenzzaColumnView> cv(ufmts.size()), tv(ufmts.size());
    for (size_t k = 0u; k < ufmts.size(); ++k) {
        DeviceColumn rk;
        if (!TryRunSingleStrftimeOnGpu(state, temporal_col, ufmts[k], out_ltype, rk)) return false;
        LoweredStringOp eq; eq.op_kind = TENZZA_STR_OP_EQ; eq.has_like_desc = true;
        eq.pattern_storage.assign(ufmts[k].begin(), ufmts[k].end());
        eq.like_desc.num_segments = ufmts[k].empty() ? 0u : 1u;
        eq.like_desc.seg_lengths[0] = static_cast<uint32_t>(ufmts[k].size());
        eq.like_desc.anchored_start = eq.like_desc.anchored_end = 1u;
        eq.SyncPointers();
        DeviceColumn ck = EvaluateStringOpOnGpu(state, eq, ffmt);
        if (ck.row_count == 1ULL && n > 1ULL) ck = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, n, state.device_id);
        conds.push_back(std::move(ck)); thens.push_back(std::move(rk));
        cv[k] = conds.back().MakeView(); tv[k] = thens.back().MakeView();
    }
    ScopedRawViewGuard rg(state.device_id);
    if (sapi.string_case_when(cv.data(), tv.data(), static_cast<uint32_t>(ufmts.size()), nullptr, n, &rg.view, state.device_id) != TENZZA_STRING_OK) return false;
    out_col = AdoptRawViewToOwnedColumnOnGpu(rg, out_ltype, TENZZA_DTYPE_VARCHAR, state.device_id);
    state.RecordVariant("expr.strftime_dyn", "expr_strftime"); state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalIntervalExtractAllUnitsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn, const std::string &lname,
                                         ExprLoweringSite site, DeviceColumn &out_col) {
    return TryEvalTemporalExtractUnifiedOnGpu(state, input, fn, lname, site, true, out_col);
}

bool TryEvalPreKeyEncodedScalarExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const BoundFunctionExpression &fn, const std::string &lname,
                                        ExprLoweringSite site, DeviceColumn &out_col) {
    return TryEvalListProducerFusionOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalBitLenEncodeSliceOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalIntervalExtractAllUnitsOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalTsAddDynIntervalOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalGeneralHashOnGpu(state, input, fn, lname, site, out_col) ||
           TryDispatchDynScalarOpTableOnGpu(state, input, fn, lname, site, kPreKeyDynOps,
                                            sizeof(kPreKeyDynOps) / sizeof(kPreKeyDynOps[0]), out_col) ||
           TryEvalTemporalExtOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalDecimalHugeintModDivOnGpu(state, input, fn, lname, site, out_col);
}

bool TryEvalPostKeyEncodedScalarExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn, const std::string &lname,
                                         ExprLoweringSite site, DeviceColumn &out_col) {
    return TryDispatchDynScalarOpTableOnGpu(state, input, fn, lname, site, kPostKeyDynOps,
                                            sizeof(kPostKeyDynOps) / sizeof(kPostKeyDynOps[0]), out_col) ||
           expr_eval_detail::TryEvalSimilarToOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalGreatestLeastExtendedOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalPathStrptimeConcatWsOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalPrintfOrFormatOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalDayMonthPiDecimalRoundOnGpu(state, input, fn, lname, site, out_col) ||
           expr_eval_detail::TryEvalDynamicScalarFuncOnGpu(state, input, fn, lname, site, out_col);
}

} // namespace dyn_dispatch
} // namespace tenzza
} // namespace duckdb
