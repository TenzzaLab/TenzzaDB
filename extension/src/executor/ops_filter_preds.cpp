// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Checked predicate mask-preservation changes: MITNAR-1.0, TenzzaLab 2026. Original terms retained.
// Cost-ordered predicate classification, shared filter/conjunction helpers, StoreRef empty-string
// predicates, and staged conjunction evaluation. Strict -std=c++11; ZERO static estimates (SC-19b);
// ZERO non-alias Try* defs (SC-19a).

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_cast_policy.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

using fused_stage_op::SaturatingAddU64;
using fused_stage_op::SaturatingMulU64;

TenzzaColumnView MakeFlatView(void *data, uint64_t *valid, uint64_t rows, TenzzaDType dt,
                              bool has_nulls = false) {
    TenzzaColumnView v; std::memset(&v, 0, sizeof(v));
    v.d_data = data; v.d_valid_bits = valid; v.row_count = rows;
    v.dtype = dt; v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = has_nulls ? 1u : 0u;
    return v;
}

bool IsPositiveStringPatternFn(const std::string &n) {
    return n == "~~" || n == "~~*" || n == "like_escape" || n == "ilike_escape" ||
           n == "contains" || n == "prefix" || n == "suffix" || n == "regexp_matches" || n == "regexp_full_match";
}
bool IsNegatedStringPatternFn(const std::string &n) {
    return n == "!~~" || n == "!~~*" || n == "not_like_escape" || n == "not_ilike_escape";
}

bool ExprHasRegexOrUnicodeCaseOrIlike(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const std::string n = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        static const char *const kH[] = {
            "~~*", "!~~*", "ilike_escape", "not_ilike_escape", "regexp_matches", "regexp_full_match",
            "regexp_extract", "regexp_extract_all", "regexp_replace", "regexp_split_to_array",
            "lower", "upper", "nfc_normalize", "strip_accents"};
        for (size_t i = 0u; i < sizeof(kH) / sizeof(kH[0]); ++i) if (n == kH[i]) return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) {
        if (!found && ExprHasRegexOrUnicodeCaseOrIlike(c)) found = true;
    });
    return found;
}

bool PredMayThrowAtRuntime(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
        if (!bc.child) return true;
        const LogicalType &src = bc.child->return_type, &dst = bc.return_type;
        return TryCastMayThrow(src, dst) ||
               (!bc.try_cast && src != dst && !ast_analysis::IsLosslessIntWidening(src, dst, true) &&
                !(dst.id() == LogicalTypeId::DOUBLE && (src.id() == LogicalTypeId::FLOAT || ast_analysis::IsIntegralTypeId(src.id())))) ||
               PredMayThrowAtRuntime(*bc.child);
    }
    if (expr.CanThrow()) return true;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string n = CanonicalFuncName(fn);
        static const char *const kR[] = {
            "/", "//", "%", "div", "mod", "fdiv", "fmod", "pow", "power", "sqrt", "ln", "log",
            "log2", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "acosh", "atanh",
            "degrees", "radians", "factorial", "strptime", "epoch_ms", "date_diff", "datediff", "date_sub", "datesub",
            "list_extract", "array_extract", "element_at", "json_extract", "chr", "lpad", "rpad",
            "like_escape", "not_like_escape", "ilike_escape", "not_ilike_escape",
            "error", "assert_true"};
        for (size_t i = 0u; i < sizeof(kR) / sizeof(kR[0]); ++i) if (n == kR[i]) return true;
        if ((n == "date_part" || n == "datepart" || n == "extract" || n == "date_trunc" || n == "datetrunc") &&
            (fn.children.empty() || !fn.children[0] || fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT)) return true;
        const LogicalTypeId rt = fn.return_type.id();
        if (n == "-" && (rt == LogicalTypeId::INTERVAL || rt == LogicalTypeId::TIMESTAMP || rt == LogicalTypeId::TIMESTAMP_TZ)) return true;
        if ((n == "+" || n == "-" || n == "*" || n == "abs") && (fn.return_type.IsIntegral() || rt == LogicalTypeId::DECIMAL)) return true;
        if ((n == "regexp_matches" || n == "regexp_full_match" || n == "regexp_extract" || n == "regexp_replace") &&
            fn.children.size() >= 2u && fn.children[1] && fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return true;
    }
    bool risky = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) {
        if (!risky && PredMayThrowAtRuntime(c)) risky = true;
    });
    return risky;
}

std::atomic<uint32_t> g_enc_hints_active(0u);
std::mutex g_enc_hints_mu;
std::vector<std::pair<std::thread::id, const std::vector<uint8_t> *>> g_enc_hints_slots;

const std::vector<uint8_t> *GetFilterColEncHintsCurrent() {
    if (g_enc_hints_active.load(std::memory_order_acquire) == 0u) return nullptr;
    const std::thread::id tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lk(g_enc_hints_mu);
    for (size_t i = 0u; i < g_enc_hints_slots.size(); ++i) {
        if (g_enc_hints_slots[i].first == tid) return g_enc_hints_slots[i].second;
    }
    return nullptr;
}

enum FilterColEncLocal : uint8_t {
    FENC_UNKNOWN = 0u, FENC_FIXED_CONST_RLE = 1u, FENC_FIXED_BITPACKED = 2u,
    FENC_FIXED_FLAT = 3u, FENC_VARCHAR_DICT = 4u, FENC_VARCHAR_RAW_FSST = 5u
};

uint8_t ResolveFilterSlotEncoding(size_t slot, const DeviceTable &input, const std::vector<uint64_t> &col_est_bytes) {
    const std::vector<uint8_t> *hints = GetFilterColEncHintsCurrent();
    if (hints && slot < hints->size() && (*hints)[slot] != FENC_UNKNOWN) return (*hints)[slot];
    if (slot >= input.columns.size()) return FENC_UNKNOWN;
    const DeviceColumn &col = input.columns[slot];
    const uint64_t sb = (slot < col_est_bytes.size()) ? col_est_bytes[slot] : 0ULL;
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        return (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT ||
                (col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && col.IsDirectStoreRef() &&
                 sb > 0ULL && input.row_count > 0ULL && sb <= SaturatingMulU64(input.row_count, 4ULL)))
                   ? FENC_VARCHAR_DICT : FENC_VARCHAR_RAW_FSST;
    }
    if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        const uint64_t flat_b = SaturatingMulU64(input.row_count, DTypeElementBytes(col.dtype));
        return (sb > 0ULL && flat_b > 0ULL && SaturatingMulU64(sb, 16ULL) <= flat_b) ? FENC_FIXED_CONST_RLE : FENC_FIXED_BITPACKED;
    }
    return FENC_FIXED_FLAT;
}

struct CostOrderedPred {
    int hw_cost_x10, tier, sub_rank;
    uint64_t est_bytes;
    size_t orig_idx;
    bool touches_varchar, has_compressed_varchar, may_throw;
    const Expression *expr;
    std::vector<size_t> ref_slots;
    CostOrderedPred()
        : hw_cost_x10(12), tier(2), sub_rank(0), est_bytes(0ULL), orig_idx(0u),
          touches_varchar(false), has_compressed_varchar(false), may_throw(false), expr(nullptr) {}
};

CostOrderedPred ClassifyCostOrderedPred(const Expression &expr, size_t orig_idx, const DeviceTable &input,
                                        const std::vector<uint64_t> &col_est_bytes,
                                        const std::vector<size_t> &ref_slots) {
    CostOrderedPred r;
    r.orig_idx = orig_idx; r.expr = &expr; r.ref_slots = ref_slots;
    r.may_throw = PredMayThrowAtRuntime(expr);
    bool touches_vc = dyn_dispatch::ExprTouchesVarcharType(expr), has_comp_vc = false;
    uint64_t vc_b = 0ULL, fx_b = 0ULL;
    uint8_t worst_fx = FENC_FIXED_CONST_RLE;
    bool any_fx = false, all_vc_dict = true, any_vc = false;
    for (size_t i = 0u; i < ref_slots.size(); ++i) {
        const size_t s = ref_slots[i];
        const uint64_t sb = (s < col_est_bytes.size()) ? col_est_bytes[s] : 0ULL;
        const uint8_t enc = ResolveFilterSlotEncoding(s, input, col_est_bytes);
        if (s < input.columns.size() && input.columns[s].dtype == TENZZA_DTYPE_VARCHAR) {
            touches_vc = any_vc = true;
            const TenzzaColumnStorageKind sk = input.columns[s].storage_kind;
            if (input.columns[s].IsDirectStoreRef() &&
                (sk == TENZZA_STORAGE_VARCHAR_NATIVE_REF || sk == TENZZA_STORAGE_VARCHAR_DICT_REF)) has_comp_vc = true;
            if (enc != FENC_VARCHAR_DICT) all_vc_dict = false;
            vc_b = SaturatingAddU64(vc_b, sb);
        } else {
            any_fx = true;
            if (enc == FENC_FIXED_FLAT) worst_fx = FENC_FIXED_FLAT;
            else if (enc == FENC_FIXED_BITPACKED && worst_fx < FENC_FIXED_BITPACKED) worst_fx = FENC_FIXED_BITPACKED;
            fx_b = SaturatingAddU64(fx_b, sb);
        }
    }
    if (!any_fx) worst_fx = FENC_FIXED_FLAT;
    if (!any_vc) all_vc_dict = false;
    r.touches_varchar = touches_vc; r.has_compressed_varchar = has_comp_vc;
    r.est_bytes = touches_vc ? vc_b : fx_b;

    const ExpressionClass cls = expr.GetExpressionClass();
    if (touches_vc) {
        const bool heavy = ExprHasRegexOrUnicodeCaseOrIlike(expr);
        if (!heavy && cls == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right &&
                ((UnwrapStrictColArg(*cmp.left) && dyn_dispatch::IsNonNullBoundConst(*cmp.right)) ||
                 (UnwrapStrictColArg(*cmp.right) && dyn_dispatch::IsNonNullBoundConst(*cmp.left)))) {
                r.tier = 3; r.hw_cost_x10 = all_vc_dict ? 20 : 60;
                const ExpressionType et = cmp.GetExpressionType();
                r.sub_rank = (et == ExpressionType::COMPARE_EQUAL) ? 0 : ((et == ExpressionType::COMPARE_NOTEQUAL) ? 1 : 2);
                return r;
            }
        }
        if (!heavy && cls == ExpressionClass::BOUND_OPERATOR &&
            (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
             expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL)) {
            const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] && UnwrapStrictColArg(*op.children[0])) {
                r.tier = 3; r.hw_cost_x10 = all_vc_dict ? 20 : 50; r.sub_rank = 2; return r;
            }
        }
        r.tier = heavy ? 5 : 4;
        r.hw_cost_x10 = heavy ? (all_vc_dict ? 140 : 150) : (all_vc_dict ? 25 : 80);
        r.sub_rank = 2;
        if (cls == ExpressionClass::BOUND_FUNCTION) {
            const std::string n = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
            r.sub_rank = IsPositiveStringPatternFn(n) ? 0 : (IsNegatedStringPatternFn(n) ? 1 : 2);
        } else if (cls == ExpressionClass::BOUND_OPERATOR && expr.GetExpressionType() == ExpressionType::OPERATOR_NOT) {
            const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] && op.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const std::string n = CanonicalFuncName(op.children[0]->Cast<BoundFunctionExpression>());
                r.sub_rank = IsPositiveStringPatternFn(n) ? 1 : (IsNegatedStringPatternFn(n) ? 0 : 2);
            }
        }
        return r;
    }
    const int base_fx = (worst_fx == FENC_FIXED_CONST_RLE) ? 5 : ((worst_fx == FENC_FIXED_BITPACKED) ? 10 : 12);
    dyn_dispatch::ClassifyFixedPredTierAndRank(expr, false, r.tier, r.sub_rank);
    r.hw_cost_x10 = (r.tier == 2) ? (base_fx + 2) : base_fx;
    return r;
}

enum StoreVarcharZeroLenPredKind { SVZ_NONE = 0, SVZ_NONEMPTY = 1, SVZ_EMPTY = 2, SVZ_IS_NOT_NULL = 3, SVZ_IS_NULL = 4 };
struct StoreVarcharZeroLenPredSpec { StoreVarcharZeroLenPredKind kind; size_t slot; StoreVarcharZeroLenPredSpec() : kind(SVZ_NONE), slot(0u) {} };

bool MatchStoreVarcharZeroLenOrNullPred(const Expression &expr, const DeviceTable &input,
                                        const std::unordered_map<uint64_t, size_t> *b2s,
                                        bool req_direct_vnative, StoreVarcharZeroLenPredSpec &out) {
    out = StoreVarcharZeroLenPredSpec();
    auto res_slot = [&](const Expression &ex, size_t &slot_out) -> bool {
        size_t slot = 0u;
        if (b2s) {
            const ExpressionClass c = ex.GetExpressionClass();
            if (c == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = ex.Cast<BoundColumnRefExpression>();
                auto it = (cr.depth == 0) ? b2s->find(PackBindingKey(cr.binding)) : b2s->end();
                if (it == b2s->end()) return false;
                slot = it->second;
            } else if (c == ExpressionClass::BOUND_REF) slot = static_cast<size_t>(ex.Cast<BoundReferenceExpression>().index);
            else return false;
            if (slot >= input.columns.size()) return false;
        } else if (!fused_stage_op::ResolveBoundColSlot(input, ex, slot)) return false;
        const DeviceColumn &col = input.columns[slot];
        if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsStoreRef() ||
            col.logical_type != ex.return_type || col.logical_type.id() != LogicalTypeId::VARCHAR) return false;
        if (req_direct_vnative && (!col.IsDirectStoreRef() || col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                                   col.row_count != input.row_count)) return false;
        slot_out = slot; return true;
    };
    auto is_empty_vc = [](const Expression &ex) {
        if (ex.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &v = ex.Cast<BoundConstantExpression>().value;
        return !v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty();
    };
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) return false;
        const ExpressionType et = cmp.GetExpressionType();
        size_t slot = 0u; bool left_col = false;
        if (res_slot(*cmp.left, slot) && is_empty_vc(*cmp.right)) left_col = true;
        else if (!is_empty_vc(*cmp.left) || !res_slot(*cmp.right, slot)) return false;
        if (et == ExpressionType::COMPARE_NOTEQUAL ||
            et == (left_col ? ExpressionType::COMPARE_GREATERTHAN : ExpressionType::COMPARE_LESSTHAN)) {
            out.kind = SVZ_NONEMPTY; out.slot = slot; return true;
        }
        if (et == ExpressionType::COMPARE_EQUAL ||
            et == (left_col ? ExpressionType::COMPARE_LESSTHANOREQUALTO : ExpressionType::COMPARE_GREATERTHANOREQUALTO)) {
            out.kind = SVZ_EMPTY; out.slot = slot; return true;
        }
        return false;
    }
    if (!req_direct_vnative && cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        size_t slot = 0u;
        if (op.children.size() == 1u && op.children[0] &&
            (et == ExpressionType::OPERATOR_IS_NOT_NULL || et == ExpressionType::OPERATOR_IS_NULL) &&
            res_slot(*op.children[0], slot)) {
            out.kind = (et == ExpressionType::OPERATOR_IS_NOT_NULL) ? SVZ_IS_NOT_NULL : SVZ_IS_NULL;
            out.slot = slot; return true;
        }
    }
    return false;
}

template <typename Fn>
bool RunCatchingOverflowOrConv(Fn &&fn) {
    try { return fn(); }
    catch (const OutOfRangeException &) { return false; }
    catch (const ConversionException &) { return false; }
}

bool EvalVNativeEmptyPredCore(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr,
                              const std::unordered_map<uint64_t, size_t> *b2s, DeviceBuffer &bitmask_out) {
    StoreVarcharZeroLenPredSpec svz;
    if (!MatchStoreVarcharZeroLenOrNullPred(expr, input, b2s, true, svz)) return false;
    CheckNonBinaryCollationOrThrow(expr);
    CheckNonBinaryCollationInTypeOrThrow(input.columns[svz.slot].logical_type);
    if (!EvalVNativeEmptyPredToBitmaskOnGpu(input.columns[svz.slot], svz.kind == SVZ_NONEMPTY,
                                               state.device_id, bitmask_out)) return false;
    state.RecordVariant("str.s1_compressed", "filtered_string_contains_count");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool EvalIndexedStoreVarcharZeroLenOrNullPred(ExecRuntimeState &state, const DeviceColumn &col,
                                              StoreVarcharZeroLenPredKind kind,
                                              DeviceBuffer &cur_ids, uint64_t &cur_surv) {
    if (cur_surv == 0ULL) return true;
    if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef() || cur_ids.Empty()) return false;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceBuffer d_lens(SaturatingMulU64(cur_surv, sizeof(uint32_t)), state.device_id);
    const uint64_t words = BitmaskWordCount(cur_surv);
    DeviceBuffer d_valid(SaturatingMulU64(words, sizeof(uint64_t)), state.device_id);
    const TenzzaColumnView sv = col.MakeView();
    TenzzaColumnView pv = MakeFlatView(nullptr, d_valid.As<uint64_t>(), cur_surv, TENZZA_DTYPE_VARCHAR);
    pv.d_lens = d_lens.As<uint32_t>();
    if (papi.gather(&sv, cur_ids.As<int32_t>(), cur_surv, 0u, &pv, state.device_id) != TENZZA_PRIM_OK) return false;
    state.RecordKernelLaunch(1ULL);
    const bool has_nulls = (pv.has_nulls != 0u);
    if (kind == SVZ_IS_NOT_NULL || kind == SVZ_IS_NULL) {
        if (!has_nulls) { if (kind == SVZ_IS_NULL) { cur_ids.Reset(); cur_surv = 0ULL; } return true; }
        DeviceBuffer d_inv; const uint64_t *bits = d_valid.As<uint64_t>();
        if (kind == SVZ_IS_NULL) {
            d_inv.Allocate(SaturatingMulU64(words, sizeof(uint64_t)), state.device_id);
            TenzzaColumnView vi = MakeFlatView(nullptr, d_valid.As<uint64_t>(), cur_surv, TENZZA_DTYPE_U8, true);
            TenzzaColumnView vo = MakeFlatView(nullptr, d_inv.As<uint64_t>(), cur_surv, TENZZA_DTYPE_U8, true);
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_NOT, nullptr, &vi, nullptr, 0LL, 0LL, &vo, state.device_id),
                            "CostOrderedConj:svz_validity_not");
            state.RecordKernelLaunch(1ULL);
            bits = d_inv.As<uint64_t>();
        }
        dyn_dispatch::SelectNonzeroAndRemapRowIdsOnGpu(
            state, cur_ids, cur_surv, nullptr, bits,
            kind == SVZ_IS_NULL ? "CostOrderedConj:svz_is_null" : "CostOrderedConj:svz_is_not_null",
            "CostOrderedConj:svz_map_sub_ids");
        return true;
    }
    if (kind == SVZ_NONEMPTY && pv.byte_count == 0ULL) { cur_ids.Reset(); cur_surv = 0ULL; return true; }
    if (kind == SVZ_EMPTY && !has_nulls && pv.byte_count == 0ULL) return true;
    DeviceColumn lcol;
    lcol.logical_type = LogicalType::UINTEGER; lcol.dtype = TENZZA_DTYPE_U32;
    lcol.row_count = cur_surv; lcol.device_id = state.device_id; lcol.data = std::move(d_lens);
    if (kind == SVZ_EMPTY && has_nulls) { lcol.valid_bits = std::move(d_valid); lcol.has_nulls = true; }
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_BOOL);
    b.Col(0u, 0u, TENZZA_DTYPE_U32); b.ConstI64(1u, TENZZA_DTYPE_U32, 0LL);
    b.Emit(static_cast<uint8_t>((kind == SVZ_NONEMPTY) ? TENZZA_EOP_NOT_EQUAL : TENZZA_EOP_EQUAL), 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    DeviceColumn sm = RunCompiledProgramOnGpu(state, b.prog, {&lcol}, LogicalType::BOOLEAN);
    dyn_dispatch::SelectNonzeroAndRemapRowIdsOnGpu(
        state, cur_ids, cur_surv, sm.data.As<uint8_t>(), sm.has_nulls ? sm.valid_bits.As<uint64_t>() : nullptr,
        "CostOrderedConj:svz_select_nonzero", "CostOrderedConj:svz_map_sub_ids");
    return true;
}

} // namespace

namespace ops_detail {

bool EvalSingleVNativeEmptyPredToBitmask(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr, DeviceBuffer &bitmask_out) {
    const fused_stage_op::FusedStageExecContext sc(state);
    return input.row_count > 0ULL && fused_stage_op::ResolveStringExecPolicy(sc).allow_compressed_empty_bitmask &&
           EvalVNativeEmptyPredCore(state, input, expr, nullptr, bitmask_out);
}

bool EvalSingleVNativeEmptyPredListToBitmask(ExecRuntimeState &state, const DeviceTable &input, const vector<unique_ptr<Expression>> &predicates, DeviceBuffer &bitmask_out) {
    if (input.row_count == 0ULL || predicates.empty()) return false;
    std::vector<const Expression *> flat; flat.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) { if (!predicates[i]) return false; FlattenConjunctionAndExprs(*predicates[i], flat); }
    return flat.size() == 1u && flat[0] && EvalSingleVNativeEmptyPredToBitmask(state, input, *flat[0], bitmask_out);
}

const std::vector<uint8_t> *SwapFilterColEncHintsTls(const std::vector<uint8_t> *next) {
    const std::thread::id tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lk(g_enc_hints_mu);
    for (size_t i = 0u; i < g_enc_hints_slots.size(); ++i) {
        if (g_enc_hints_slots[i].first == tid) {
            const std::vector<uint8_t> *prev = g_enc_hints_slots[i].second;
            if (!next) {
                g_enc_hints_slots[i] = g_enc_hints_slots.back(); g_enc_hints_slots.pop_back();
                g_enc_hints_active.fetch_sub(1u, std::memory_order_release);
            } else g_enc_hints_slots[i].second = next;
            return prev;
        }
    }
    if (next) {
        g_enc_hints_slots.push_back(std::make_pair(tid, next));
        g_enc_hints_active.fetch_add(1u, std::memory_order_release);
    }
    return nullptr;
}

CostOrderedConjResult EvalCostOrderedConjunctionOnGpu(
    ExecRuntimeState &state, const DeviceTable &input, const vector<unique_ptr<Expression>> &predicates,
    ExprLoweringSite site, const std::vector<uint64_t> &col_est_bytes,
    const DeviceBuffer *d_init_ids_or_null, uint64_t init_ids_count,
    const DeviceBuffer *init_bitmask_or_null, bool has_init_bitmask_surv, uint64_t init_bitmask_surv,
    const DeviceBuffer *init_cached_ids_or_null, bool skip_final_popcnt) {
    CostOrderedConjResult result;
    const uint64_t n = input.row_count;
    if (!state.forced_variant.empty() || n < 131072ULL ||
        n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || predicates.empty()) return result;
    auto make_empty = []() {
        CostOrderedConjResult e; e.handled = e.is_row_ids = e.has_surviving = true; return e;
    };
    std::vector<const Expression *> flat_preds; flat_preds.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) if (predicates[i]) FlattenConjunctionAndExprs(*predicates[i], flat_preds);
    const bool has_init_ids = (d_init_ids_or_null != nullptr);
    const bool has_init_bits = (!has_init_ids && init_bitmask_or_null && !init_bitmask_or_null->Empty());
    if (flat_preds.empty()) return result;

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(input.bindings.size());
    for (size_t i = 0u; i < input.bindings.size() && i < input.columns.size(); ++i) {
        bind_to_slot[PackBindingKey(input.bindings[i])] = i;
    }

    std::vector<CostOrderedPred> ranked; ranked.reserve(flat_preds.size());
    for (size_t i = 0u; i < flat_preds.size(); ++i) {
        const Expression *pe = flat_preds[i];
        if (!pe) return result;
        CheckNonBinaryCollationOrThrow(*pe);
        if (pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) return result;
        std::unordered_set<uint64_t> pbinds; std::unordered_set<idx_t> prefs; bool bad = false;
        if (!CollectExprRefsRecursive(*pe, pbinds, prefs, bad) || bad) return result;
        std::unordered_set<size_t> ss;
        for (auto it = pbinds.begin(); it != pbinds.end(); ++it) {
            auto sit = bind_to_slot.find(*it);
            if (sit == bind_to_slot.end() || sit->second >= input.columns.size()) return result;
            ss.insert(sit->second);
        }
        for (auto it = prefs.begin(); it != prefs.end(); ++it) {
            if (*it >= input.columns.size()) return result;
            ss.insert(static_cast<size_t>(*it));
        }
        std::vector<size_t> ref_slots(ss.begin(), ss.end());
        std::sort(ref_slots.begin(), ref_slots.end());
        ranked.push_back(ClassifyCostOrderedPred(*pe, i, input, col_est_bytes, ref_slots));
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const CostOrderedPred &a, const CostOrderedPred &b) {
        if (a.may_throw != b.may_throw) return !a.may_throw;
        if (a.may_throw) return a.orig_idx < b.orig_idx;
        if (a.hw_cost_x10 != b.hw_cost_x10) return a.hw_cost_x10 < b.hw_cost_x10;
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.tier == 3 && a.est_bytes != b.est_bytes) return a.est_bytes < b.est_bytes;
        if (a.sub_rank != b.sub_rank) return a.sub_rank < b.sub_rank;
        return (a.est_bytes != b.est_bytes) ? (a.est_bytes < b.est_bytes) : (a.orig_idx < b.orig_idx);
    });

    struct StageUnit {
        int tier, sub_rank;
        bool touches_varchar, has_compressed_varchar, has_fused_str_ops, has_bitmask_tree, may_throw;
        size_t str_slot;
        std::vector<LoweredStringOp> str_ops;
        bitmask_filter::BitmaskFilterNode bitmask_tree;
        std::vector<const Expression *> preds;
        std::vector<size_t> ref_slots;
        StageUnit() : tier(2), sub_rank(0), touches_varchar(false), has_compressed_varchar(false),
                      has_fused_str_ops(false), has_bitmask_tree(false), may_throw(false), str_slot(0u) {}
    };
    auto merge_slots = [](std::vector<size_t> &dst, const std::vector<size_t> &src) {
        for (size_t i = 0u; i < src.size(); ++i)
            if (std::find(dst.begin(), dst.end(), src[i]) == dst.end()) dst.push_back(src[i]);
    };

    std::vector<StageUnit> units;
    size_t idx = 0u;
    {
        StageUnit cheap_u, extra_u;
        while (idx < ranked.size() && !ranked[idx].may_throw && !ranked[idx].touches_varchar) {
            StageUnit &du = pruner_helpers::IsCheapFusableFixedPred(*ranked[idx].expr) ? cheap_u : extra_u;
            if (ranked[idx].tier < du.tier) du.tier = ranked[idx].tier;
            du.preds.push_back(ranked[idx].expr); merge_slots(du.ref_slots, ranked[idx].ref_slots);
            ++idx;
        }
        if (!cheap_u.preds.empty()) units.push_back(std::move(cheap_u));
        if (!extra_u.preds.empty()) units.push_back(std::move(extra_u));
    }
    while (idx < ranked.size()) {
        const CostOrderedPred &rp = ranked[idx++];
        size_t s_slot = 0u; LoweredStringOp s_op;
        if (!rp.may_throw && pruner_helpers::ExtractDirectStringPredOp(*rp.expr, input, bind_to_slot, s_slot, s_op)) {
            size_t mu_i = units.size();
            for (size_t ui = 0u; ui < units.size(); ++ui) {
                if (units[ui].has_fused_str_ops && !units[ui].may_throw && units[ui].str_slot == s_slot &&
                    units[ui].str_ops.size() < TENZZA_STRING_MASK_PRED_MAX_OPS) { mu_i = ui; break; }
            }
            if (mu_i < units.size()) {
                StageUnit &mu = units[mu_i];
                mu.preds.push_back(rp.expr); merge_slots(mu.ref_slots, rp.ref_slots);
                const bool npos = (s_op.op_kind != TENZZA_STR_OP_NEQ && s_op.like_desc.negated == 0u);
                const bool fneg = !mu.str_ops.empty() && (mu.str_ops[0].op_kind == TENZZA_STR_OP_NEQ || mu.str_ops[0].like_desc.negated != 0u);
                mu.str_ops.push_back(std::move(s_op));
                if (npos && fneg) std::swap(mu.str_ops[0], mu.str_ops.back());
                continue;
            }
            StageUnit vu; vu.tier = rp.tier; vu.sub_rank = rp.sub_rank; vu.touches_varchar = true;
            vu.has_compressed_varchar = rp.has_compressed_varchar; vu.has_fused_str_ops = true; vu.str_slot = s_slot;
            vu.str_ops.push_back(std::move(s_op)); vu.preds.push_back(rp.expr); vu.ref_slots = rp.ref_slots;
            units.push_back(std::move(vu)); continue;
        }
        StageUnit vu; vu.tier = rp.tier; vu.sub_rank = rp.sub_rank;
        vu.touches_varchar = rp.may_throw ? rp.touches_varchar : true;
        vu.has_compressed_varchar = rp.has_compressed_varchar; vu.may_throw = rp.may_throw;
        vu.preds.push_back(rp.expr); vu.ref_slots = rp.ref_slots;
        if (!rp.may_throw) vu.has_bitmask_tree = pruner_helpers::BuildBitmaskFilterTreeForTable(*rp.expr, input, bind_to_slot, site, vu.bitmask_tree);
        units.push_back(std::move(vu));
    }

    bool single_direct_ok = false;
    if (units.size() == 1u && !units[0].may_throw) {
        if (units[0].has_fused_str_ops || units[0].has_bitmask_tree) single_direct_ok = true;
        else if (!units[0].touches_varchar && !units[0].preds.empty()) {
            single_direct_ok = true;
            for (size_t i = 0u; i < units[0].preds.size(); ++i)
                if (!units[0].preds[i] || !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*units[0].preds[i])) {
                    single_direct_ok = false; break;
                }
        }
    }
    if (units.empty() || (!has_init_ids && !has_init_bits && units.size() < 2u && !single_direct_ok)) return result;

    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(stage_ctx);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    enum ActiveMode { MODE_NONE = 0, MODE_BITMASK = 1, MODE_ROW_IDS = 2 };
    ActiveMode cur_mode = MODE_NONE;
    DeviceBuffer cur_bits, cur_ids;
    bool have_cur_surv = true; uint64_t cur_surv = n;
    const DeviceBuffer *avail_cached_ids = nullptr;

    if (has_init_ids) {
        if (init_ids_count == 0ULL) return make_empty();
        cur_mode = MODE_ROW_IDS; cur_ids = d_init_ids_or_null->Share(); cur_surv = init_ids_count;
    } else if (has_init_bits) {
        cur_mode = MODE_BITMASK; cur_bits = init_bitmask_or_null->Share();
        have_cur_surv = has_init_bitmask_surv && init_bitmask_surv <= n;
        cur_surv = have_cur_surv ? init_bitmask_surv : n;
        if ((have_cur_surv && cur_surv == 0ULL) ||
            (!have_cur_surv && CountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv) && ((have_cur_surv = true), cur_surv == 0ULL))) {
            return make_empty();
        }
        if (have_cur_surv && init_cached_ids_or_null && !init_cached_ids_or_null->Empty() &&
            SaturatingMulU64(cur_surv, sizeof(uint32_t)) <= init_cached_ids_or_null->SizeBytes()) {
            avail_cached_ids = init_cached_ids_or_null;
        }
    }

    auto should_subset = [&](const StageUnit &u, uint64_t surv) {
        if (surv == 0ULL || surv >= n) return false;
        if (!u.touches_varchar) return surv <= 8000000ULL && SaturatingMulU64(surv, 8ULL) < n;
        if (u.has_compressed_varchar) {
            return (u.tier >= 4 ? (surv <= 1500000ULL) : (surv <= kDirectVarcharPredMinFixedRows)) && SaturatingMulU64(surv, 50ULL) < n;
        }
        return surv <= 300000ULL && SaturatingMulU64(surv, 8ULL) < n;
    };
    auto can_svz = [&](const StageUnit &u, uint64_t surv, StoreVarcharZeroLenPredSpec &svz_out) {
        return u.preds.size() == 1u && u.has_compressed_varchar && surv > 0ULL && surv <= 16000000ULL &&
               SaturatingMulU64(surv, 4ULL) < n && MatchStoreVarcharZeroLenOrNullPred(*u.preds[0], input, &bind_to_slot, false, svz_out);
    };
    auto eval_empty_bits = [&](const StageUnit &u, DeviceBuffer &bo) {
        return sp.allow_compressed_empty_bitmask && u.preds.size() == 1u && u.has_compressed_varchar && u.preds[0] &&
               EvalVNativeEmptyPredCore(state, input, *u.preds[0], &bind_to_slot, bo);
    };
    auto eval_unit = [&](const DeviceTable &tbl, const StageUnit &u) -> DeviceColumn {
        DeviceColumn m;
        if (u.preds.size() == 1u) m = EvaluateExprOnGpu(state, tbl, *u.preds[0], site);
        else {
            vector<unique_ptr<Expression>> cp; cp.reserve(u.preds.size());
            for (size_t i = 0u; i < u.preds.size(); ++i) cp.push_back(u.preds[i]->Copy());
            m = EvaluateConjunctionOnGpu(state, tbl, cp, site);
        }
        if (m.IsStoreRef()) EnsureFlatOnGpu(m, state.device_id);
        return (m.dtype != TENZZA_DTYPE_BOOL) ? CastColumnOnGpu(state, m, LogicalType::BOOLEAN) : std::move(m);
    };
    auto to_ids = [&]() {
        if (cur_mode != MODE_BITMASK) return;
        if (avail_cached_ids && have_cur_surv) {
            cur_ids = avail_cached_ids->Share(); avail_cached_ids = nullptr; cur_bits.Reset(); cur_mode = MODE_ROW_IDS; return;
        }
        const uint64_t alloc_n = (have_cur_surv && cur_surv <= n) ? std::max<uint64_t>(1ULL, cur_surv) : n;
        cur_ids.Allocate(SaturatingMulU64(alloc_n, sizeof(uint32_t)), state.device_id);
        uint64_t sel = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, cur_bits.As<uint64_t>(), n, cur_ids.As<uint32_t>(), &sel, state.device_id),
                        "CostOrderedConj:bitmask_to_ids");
        state.RecordKernelLaunch(1ULL);
        cur_bits.Reset(); avail_cached_ids = nullptr; cur_surv = sel; have_cur_surv = true; cur_mode = MODE_ROW_IDS;
    };
    auto compact_sub = [&](const DeviceColumn &sm) {
        dyn_dispatch::SelectNonzeroAndRemapRowIdsOnGpu(
            state, cur_ids, cur_surv, sm.data.As<uint8_t>(), sm.has_nulls ? sm.valid_bits.As<uint64_t>() : nullptr,
            "CostOrderedConj:sub_select_nonzero", "CostOrderedConj:map_sub_ids");
        have_cur_surv = true;
    };
    auto eval_subset_ids = [&](const StageUnit &u) -> bool {
        std::vector<uint8_t> needed(input.columns.size(), 0u);
        for (size_t i = 0u; i < u.ref_slots.size(); ++i) needed[u.ref_slots[i]] = 1u;
        DeviceTable sub;
        try { sub = fused_stage_op::GatherCompactTableSubset(input, needed, cur_ids.As<int32_t>(), cur_surv, false, state.device_id, &state); }
        catch (const OutOfRangeException &) { return false; }
        compact_sub(eval_unit(sub, u)); return true;
    };
    auto eval_subset_ids_chunked = [&](const StageUnit &u) {
        std::vector<uint8_t> needed(input.columns.size(), 0u); uint64_t max_b = 0ULL;
        for (size_t i = 0u; i < u.ref_slots.size(); ++i) {
            needed[u.ref_slots[i]] = 1u;
            if (u.ref_slots[i] < col_est_bytes.size()) max_b = std::max(max_b, col_est_bytes[u.ref_slots[i]]);
        }
        const uint64_t avg_b = (max_b > 0ULL && n > 0ULL) ? std::max<uint64_t>(1ULL, max_b / n) : 1ULL;
        const uint64_t step = std::max<uint64_t>(1ULL, std::min<uint64_t>(cur_surv > 1ULL ? (cur_surv / 2ULL) : 1ULL, std::min<uint64_t>(std::max<uint64_t>(1ULL, (256ULL << 20) / avg_b), 65536ULL)));
        DeviceColumn flags = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, cur_surv, 0ULL, false, state.device_id);
        for (uint64_t pos = 0ULL; pos < cur_surv; pos += step) {
            CheckQueryCancelled(state.exec_ctx.client);
            const uint64_t cn = std::min<uint64_t>(step, cur_surv - pos);
            DeviceTable sub = fused_stage_op::GatherCompactTableSubset(input, needed, cur_ids.As<int32_t>() + pos, cn, false, state.device_id, &state);
            DeviceColumn cm = eval_unit(sub, u);
            if (cm.has_nulls) cm = expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_IS_TRUE, cm, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            CheckPrimStatus(DeviceMemcpyD2D(papi, flags.data.As<uint8_t>() + pos, cm.data.Data(), cn, state.device_id), "CostOrderedConj:chunk_bool_d2d");
        }
        compact_sub(flags);
    };
    auto finish_bits = [&](bool is_last, bool have_pop, uint64_t pop, bool reset_full) -> int {
        avail_cached_ids = nullptr;
        if (is_last && skip_final_popcnt) { have_cur_surv = false; return 1; }
        if (have_pop || CountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
            if (have_pop) cur_surv = pop;
            have_cur_surv = true;
            if (cur_surv == 0ULL) return 2;
            if (reset_full && cur_surv == n) { cur_bits.Reset(); cur_mode = MODE_NONE; }
            return 0;
        }
        have_cur_surv = false; to_ids();
        if (cur_surv == 0ULL) return 2;
        if (reset_full && cur_surv == n) { cur_ids.Reset(); cur_mode = MODE_NONE; }
        return 0;
    };

    for (size_t u_idx = 0u; u_idx < units.size(); ++u_idx) {
        const StageUnit &u = units[u_idx];
        const bool is_last = (u_idx + 1u == units.size());
        if (cur_mode == MODE_NONE) {
            DeviceBuffer dbits; uint64_t dpop = 0ULL; bool hdpop = false;
            const bool want_pop = !(is_last && skip_final_popcnt);
            if (eval_empty_bits(u, dbits) ||
                (u.has_fused_str_ops && pruner_helpers::EvalMaskedStringPredsOnGpu(state, input.columns[u.str_slot], u.str_ops, nullptr, dbits, 0u)) ||
                (u.has_bitmask_tree && pruner_helpers::EvalBitmaskFilterTreeOnGpu(state, input, u.bitmask_tree, site, nullptr, dbits, want_pop ? &dpop : nullptr, want_pop ? &hdpop : nullptr)) ||
                (!u.touches_varchar && pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(
                                           state, input, u.preds, site, dbits, nullptr, want_pop ? &dpop : nullptr, want_pop ? &hdpop : nullptr))) {
                cur_bits = std::move(dbits);
            } else {
                DeviceColumn mask = eval_unit(input, u);
                if (!is_last && u.tier == 0) {
                    uint64_t cnt = 0ULL;
                    if (CountBoolTrueOnGpu(state, mask, cnt)) {
                        if (cnt == 0ULL) return make_empty();
                        if (cnt == n) { cur_mode = MODE_NONE; cur_surv = n; have_cur_surv = true; continue; }
                        StoreVarcharZeroLenPredSpec nsvz;
                        if (should_subset(units[u_idx + 1u], cnt) || can_svz(units[u_idx + 1u], cnt, nsvz)) {
                            cur_ids.Allocate(SaturatingMulU64(cnt, sizeof(uint32_t)), state.device_id);
                            uint64_t sel = 0ULL;
                            CheckPrimStatus(papi.select_nonzero(mask.data.As<uint8_t>(), mask.has_nulls ? mask.valid_bits.As<uint64_t>() : nullptr,
                                                                n, cur_ids.As<uint32_t>(), &sel, state.device_id),
                                            "CostOrderedConj:tier0_direct_select_nonzero");
                            state.RecordKernelLaunch(1ULL);
                            cur_surv = sel; have_cur_surv = true; avail_cached_ids = nullptr; cur_mode = MODE_ROW_IDS;
                            if (cur_surv == 0ULL) return make_empty();
                            continue;
                        }
                        cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id); state.RecordKernelLaunch(1ULL);
                        cur_mode = MODE_BITMASK; cur_surv = cnt; have_cur_surv = true; avail_cached_ids = nullptr; continue;
                    }
                }
                cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id); state.RecordKernelLaunch(1ULL);
            }
            cur_mode = MODE_BITMASK;
            if (!is_last && u.tier == 3 && u.sub_rank >= 1 && units[u_idx + 1u].has_compressed_varchar) {
                avail_cached_ids = nullptr; have_cur_surv = false; continue;
            }
            const int act = finish_bits(is_last, hdpop, dpop, true);
            if (act == 2) return make_empty();
            if (act == 1) break;
            continue;
        }

        bool tried_svz = false;
        if (cur_mode == MODE_BITMASK) {
            if (u.may_throw) {
                if (!have_cur_surv && CountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) have_cur_surv = true;
                if (have_cur_surv && cur_surv == 0ULL) return make_empty();
                if (have_cur_surv && cur_surv == n) {
                    DeviceColumn mask = eval_unit(input, u);
                    cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id); state.RecordKernelLaunch(1ULL);
                    const int act = finish_bits(is_last, false, 0ULL, true);
                    if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                }
                to_ids(); if (cur_surv == 0ULL) return make_empty();
                goto mode_row_ids_eval;
            }
            if (u.has_fused_str_ops &&
                pruner_helpers::EvalMaskedStringPredsOnGpu(state, input.columns[u.str_slot], u.str_ops, &cur_bits, cur_bits, 1u)) {
                const int act = finish_bits(is_last, false, 0ULL, false);
                if (act == 2) return make_empty(); else if (act == 1) break; else continue;
            }
            if (u.has_bitmask_tree) {
                DeviceBuffer obits; uint64_t opop = 0ULL; bool hopop = false; const bool wp = !(is_last && skip_final_popcnt);
                if (pruner_helpers::EvalBitmaskFilterTreeOnGpu(state, input, u.bitmask_tree, site, &cur_bits, obits, wp ? &opop : nullptr, wp ? &hopop : nullptr)) {
                    cur_bits = std::move(obits); const int act = finish_bits(is_last, hopop, opop, false);
                    if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                }
            }
            StoreVarcharZeroLenPredSpec svz;
            const bool allow_svz = have_cur_surv && can_svz(u, cur_surv, svz) &&
                                   (!(svz.kind == SVZ_NONEMPTY || svz.kind == SVZ_EMPTY) ||
                                    !input.columns[svz.slot].IsDirectStoreRef() ||
                                    input.columns[svz.slot].storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                                    cur_surv <= 1000000ULL);
            if (allow_svz) {
                tried_svz = true; to_ids(); if (cur_surv == 0ULL) return make_empty();
                if (EvalIndexedStoreVarcharZeroLenOrNullPred(state, input.columns[svz.slot], svz.kind, cur_ids, cur_surv)) {
                    have_cur_surv = true; if (cur_surv == 0ULL) return make_empty(); continue;
                }
            } else if (have_cur_surv && should_subset(u, cur_surv)) {
                to_ids(); if (cur_surv == 0ULL) return make_empty();
                if (eval_subset_ids(u)) { if (cur_surv == 0ULL) return make_empty(); continue; }
            } else {
                DeviceBuffer ubits;
                if (eval_empty_bits(u, ubits)) {
                    cur_bits = IntersectBitmasksOnGpu(cur_bits, ubits, n, state.device_id); state.RecordKernelLaunch(1ULL);
                    const int act = finish_bits(is_last, false, 0ULL, false);
                    if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                }
                if (!u.touches_varchar) {
                    DeviceBuffer obits; uint64_t opop = 0ULL; bool hopop = false, fx_ok = false, fx_threw = false;
                    const bool wp = !(is_last && skip_final_popcnt);
                    if (!RunCatchingOverflowOrConv([&]() {
                            fx_ok = pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(
                                state, input, u.preds, site, obits, &cur_bits, wp ? &opop : nullptr, wp ? &hopop : nullptr);
                            return true;
                        })) { fx_threw = true; }
                    if (fx_ok) {
                        cur_bits = std::move(obits);
                        const int act = finish_bits(is_last, hopop, opop, false);
                        if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                    }
                    if (fx_threw) { to_ids(); if (cur_surv == 0ULL) return make_empty(); goto mode_row_ids_eval; }
                }
                DeviceTable mi = ShareTable(input);
                mi.has_filter_bitmask = true; mi.filter_bitmask = cur_bits.Share();
                mi.has_filter_surviving_count = have_cur_surv; mi.filter_surviving_count = have_cur_surv ? cur_surv : 0ULL;
                if (avail_cached_ids && have_cur_surv) mi.filter_surviving_row_ids = avail_cached_ids->Share();
                else mi.filter_surviving_row_ids.Reset();
                DeviceColumn mask;
                if (RunCatchingOverflowOrConv([&]() { mask = eval_unit(mi, u); return true; })) {
                    cur_bits = PackAndIntersectBoolWithBitmaskOnGpu(state, mask, cur_bits);
                    const int act = finish_bits(is_last, false, 0ULL, false);
                    if (act == 2) return make_empty(); else if (act == 1) break; else continue;
                }
                to_ids(); if (cur_surv == 0ULL) return make_empty();
            }
        }

    mode_row_ids_eval:
        if (!tried_svz && !u.may_throw) {
            StoreVarcharZeroLenPredSpec svz;
            if (can_svz(u, cur_surv, svz) &&
                EvalIndexedStoreVarcharZeroLenOrNullPred(state, input.columns[svz.slot], svz.kind, cur_ids, cur_surv)) {
                have_cur_surv = true; if (cur_surv == 0ULL) return make_empty(); continue;
            }
        }
        if (!u.may_throw && u.has_compressed_varchar && !should_subset(u, cur_surv)) {
            DeviceColumn fm;
            if (RunCatchingOverflowOrConv([&]() { fm = eval_unit(input, u); return true; })) {
                DeviceColumn sm = GatherColumn(fm, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
                state.RecordKernelLaunch(1ULL); compact_sub(sm);
                if (cur_surv == 0ULL) return make_empty();
                continue;
            }
        }
        if (cur_surv == n) {
            DeviceColumn fm = eval_unit(input, u);
            DeviceColumn sm = GatherColumn(fm, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
            state.RecordKernelLaunch(1ULL); compact_sub(sm);
        } else if (!eval_subset_ids(u)) {
            eval_subset_ids_chunked(u);
        }
        if (cur_surv == 0ULL) return make_empty();
    }

    result.handled = true;
    if (cur_mode == MODE_NONE) { result.is_row_ids = result.has_surviving = true; result.surviving = n; }
    else if (cur_mode == MODE_ROW_IDS) { result.is_row_ids = result.has_surviving = true; result.surviving = cur_surv; result.d_row_ids = std::move(cur_ids); }
    else { result.is_row_ids = false; result.has_surviving = have_cur_surv; result.surviving = have_cur_surv ? cur_surv : n; result.bitmask = std::move(cur_bits); }
    return result;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
