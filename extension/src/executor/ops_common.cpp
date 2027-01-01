// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// IS NOT NULL cast-unwrapping safety changes: MITNAR-1.0, TenzzaLab 2026. Original terms retained.
// Shared operator runtime helpers, lazy native API loaders, and grouped-agg retry driver (Slice S-4D).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tokens; ZERO SC-08 violations.

#include "executor/ops_internal.hpp"
#include "executor/ops_agg_ext.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/composite_keys.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/gpu_cost_model.hpp"
#include "tenzza_types.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

static const uint64_t kMaxFlatVarcharOutCap = 0xF0000000ULL;

void *OpenEngineSharedLibHandle() {
#if !defined(_WIN32)
    auto try_open = [](const std::string &p) -> void * {
        if (p.empty()) return nullptr;
        void *h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        return h ? h : dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
    };
    const auto &ana = GetNativeAnalyticalApi(); if (ana.library_loaded) if (void *h = try_open(ana.library_path)) return h;
    const auto &sapi = GetStringExprEngineApi(); if (sapi.library_loaded) if (void *h = try_open(sapi.library_path)) return h;
    const auto &papi = GetPrimitivesApi(); if (papi.library_loaded) if (void *h = try_open(papi.library_path)) return h;
#ifdef TENZZA_PACKED_VARCHAR_130
    const TenzzaColumnStoreAPI *store_api = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (store_api && store_api->has_col) {
        Dl_info info{}; void *fa = nullptr; std::memcpy(&fa, &store_api->has_col, sizeof(fa));
        if (dladdr(fa, &info) && info.dli_fname) if (void *h = try_open(info.dli_fname)) return h;
    }
#endif
#endif
    return nullptr;
}

uint64_t EstimateFixedDTypeOutBytes(TenzzaDType dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 2ULL;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 3ULL;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 5ULL;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 9ULL;
    case TENZZA_DTYPE_I128: return 17ULL;
    default: return 128ULL;
    }
}

uint64_t ComputeVarcharOutCapForAgg(uint64_t cap_groups, uint64_t vboost, const DeviceColumn *src_opt, uint64_t exp_cap) {
    static const uint64_t kInitCap = 256ULL << 20;
    const bool src_exact = (src_opt && !src_opt->IsStoreRef() && !src_opt->IsTransientDict() && src_opt->byte_count > 0ULL);
    uint64_t est = (cap_groups <= kMaxFlatVarcharOutCap / 128ULL) ? std::max<uint64_t>(1048576ULL, cap_groups * 128ULL) : kMaxFlatVarcharOutCap;
    const uint64_t bcap = (vboost <= kMaxFlatVarcharOutCap / kInitCap) ? (kInitCap * vboost) : kMaxFlatVarcharOutCap;
    if (vboost == 1ULL) { if (est > kInitCap) est = kInitCap; }
    else est = std::min<uint64_t>((est <= kMaxFlatVarcharOutCap / vboost) ? (est * vboost) : kMaxFlatVarcharOutCap, bcap);
    if (src_exact) {
        const uint64_t sb = std::min<uint64_t>(kMaxFlatVarcharOutCap, src_opt->byte_count);
        if (est > sb && (vboost == 1ULL || sb >= bcap)) est = std::max<uint64_t>(4096ULL, sb);
    } else if (exp_cap > 0ULL && exp_cap < kMaxFlatVarcharOutCap && vboost == 1ULL) {
        est = std::min<uint64_t>(est, std::max<uint64_t>(4096ULL, exp_cap));
    }
    return std::max<uint64_t>(16ULL, std::min<uint64_t>(kMaxFlatVarcharOutCap, est));
}

bool RunSingleColUngroupedA0Reduce(ExecRuntimeState &state, const TenzzaColumnView &iv, uint64_t rows,
                                   TenzzaAggOpKind op, const LogicalType &olt, TenzzaDType odt, uint64_t &cnt_out) {
    cnt_out = 0ULL; const auto &api = GetNativeAnalyticalApi(); if (!api.HasGroupedAgg()) return false;
    TenzzaTableDesc td{}; td.num_cols = 1u; td.row_count = rows; td.cols = &iv;
    TenzzaAggSpec as{}; as.agg_op = static_cast<int32_t>(op); as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
    TenzzaAggPlanDesc pl{}; pl.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE; pl.num_aggs = 1u;
    pl.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); pl.aggs = &as;
    DeviceColumn oc = AllocateDeviceColumn(olt, odt, 1ULL, 0ULL, true, state.device_id); TenzzaColumnView ov = oc.MakeMutableView();
    DeviceBuffer dr(sizeof(uint32_t), state.device_id);
    TenzzaAggResultDesc rd{}; rd.capacity_groups = 1ULL; rd.d_rep_row_ids_out = dr.As<uint32_t>(); rd.out_agg_cols = &ov;
    if (api.agg_eval(&td, &pl, &rd, state.device_id) != TENZZA_AGG_OK || rd.out_num_groups != 1ULL) return false;
    state.RecordKernelLaunch(1ULL);
    if (ov.has_nulls != 0u) return true;
    if (odt == TENZZA_DTYPE_I128) { TenzzaI128 v{}; oc.data.CopyToHost(&v, sizeof(v)); cnt_out = v.lo; }
    else { int64_t v = 0LL; oc.data.CopyToHost(&v, sizeof(v)); cnt_out = (v > 0LL) ? static_cast<uint64_t>(v) : 0ULL; }
    return true;
}

inline uint64_t EffectiveTableRowsFast(const DeviceTable &t) {
    return (t.has_filter_bitmask && t.has_filter_surviving_count && t.filter_surviving_count <= t.row_count) ? t.filter_surviving_count : t.row_count;
}

bool ResolveDirectColKey(const Expression &e, const std::unordered_map<uint64_t, uint64_t> &b2k,
                            const std::vector<uint64_t> &s2k, uint64_t &kout) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = e.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        auto it = b2k.find(PackBindingKey(cr.binding)); if (it == b2k.end()) return false;
        kout = it->second; return true;
    }
    if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t i = e.Cast<BoundReferenceExpression>().index; if (i >= s2k.size()) return false;
        kout = s2k[i]; return true;
    }
    return false;
}

void CollectStrictNullRejectingColKeys(const Expression &expr, const std::unordered_map<uint64_t, uint64_t> &b2k,
                                       const std::vector<uint64_t> &s2k, std::unordered_set<uint64_t> &sk, bool allow_not) {
    auto add = [&](const Expression *a) {
        const Expression *b = a ? UnwrapStrictColArg(*a) : nullptr; uint64_t k = 0ULL;
        if (b && ResolveDirectColKey(*b, b2k, s2k, k)) sk.insert(k);
    };
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION && expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND && allow_not) {
        const auto &c = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < c.children.size(); ++i) if (c.children[i]) CollectStrictNullRejectingColKeys(*c.children[i], b2k, s2k, sk, true);
    } else if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>(); const ExpressionType et = cmp.GetExpressionType();
        if (et == ExpressionType::COMPARE_EQUAL || et == ExpressionType::COMPARE_NOTEQUAL || et == ExpressionType::COMPARE_LESSTHAN ||
            et == ExpressionType::COMPARE_GREATERTHAN || et == ExpressionType::COMPARE_LESSTHANOREQUALTO || et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            add(cmp.left.get()); add(cmp.right.get());
        }
    } else if (cls == ExpressionClass::BOUND_BETWEEN) {
        const auto &bw = expr.Cast<BoundBetweenExpression>(); add(bw.input.get());
        if (allow_not) { add(bw.lower.get()); add(bw.upper.get()); }
    } else if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>(); const ExpressionType et = op.GetExpressionType();
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) && op.children.size() >= 2u) add(op.children[0].get());
        else if (et == ExpressionType::OPERATOR_NOT && allow_not && op.children.size() == 1u && op.children[0])
            CollectStrictNullRejectingColKeys(*op.children[0], b2k, s2k, sk, false);
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn);
        if (c == "~~" || c == "!~~" || c == "~~*" || c == "!~~*" || c == "like" || c == "not_like" || c == "ilike" ||
            c == "not_ilike" || c == "contains" || c == "prefix" || c == "suffix" || c == "regexp_matches" || c == "regexp_full_match")
            for (size_t i = 0u; i < fn.children.size(); ++i) add(fn.children[i].get());
    }
}

} // namespace

namespace ops_detail {
uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows, uint64_t estimated_ndv,
                                     bool has_limit, uint32_t num_keys, uint32_t num_aggs, bool all_fixed_keys_and_aggs,
                                     uint64_t bytes_per_group, uint64_t default_cap, uint64_t initial_floor);
} // namespace ops_detail

namespace agg_sink_detail {

static bool PrepareWorkTableViewsImpl(ExecRuntimeState &state, const DeviceTable &wtbl, const std::vector<TenzzaAggKeySpec> *ks_opt,
                                      const std::vector<TenzzaAggSpec> &as, const std::vector<TenzzaAggExtSpec> *es_opt, bool allow_nested,
                                      bool force_flat_idx, bool flat_all_dict, std::vector<DeviceColumn> &mh, std::vector<uint8_t> &enc,
                                      std::vector<const DeviceColumn *> &ec, std::vector<TenzzaColumnView> &wv) {
    const size_t n = wtbl.columns.size(); std::vector<uint8_t> nonkey(n, 0u), cnt_only(n, 0u);
    for (size_t a = 0u; a < as.size(); ++a) {
        if (as[a].agg_op == TENZZA_AGG_OP_COUNT_STAR || as[a].value_col_idx >= n) continue;
        if (ks_opt && !force_flat_idx && as[a].agg_op == TENZZA_AGG_OP_COUNT && as[a].has_expr_input == 0u && as[a].val_transform == TENZZA_AGG_VAL_IDENTITY) cnt_only[as[a].value_col_idx] = 1u;
        else nonkey[as[a].value_col_idx] = 1u;
    }
    if (ks_opt) for (size_t k = 0u; k < ks_opt->size(); ++k) if ((*ks_opt)[k].is_expr == 0u && (*ks_opt)[k].col_idx < n) cnt_only[(*ks_opt)[k].col_idx] = 0u;
    if (es_opt) for (size_t a = 0u; a < es_opt->size(); ++a) if ((*es_opt)[a].order_col_idx < n) nonkey[(*es_opt)[a].order_col_idx] = 1u;
    auto mk_valid_u8 = [](const void *data_ptr, const uint64_t *vbits, uint64_t rc, bool hn) {
        TenzzaColumnView v; std::memset(&v, 0, sizeof(v));
        v.d_data = const_cast<void *>(data_ptr); v.d_valid_bits = const_cast<uint64_t *>(vbits);
        v.row_count = rc; v.dtype = TENZZA_DTYPE_U8; v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = hn ? 1u : 0u;
        return v;
    };
    mh.clear(); mh.resize(n); enc.assign(n, 0u); ec.assign(n, nullptr); wv.clear(); wv.reserve(n);
    std::vector<uint8_t> flat_idx_mask(n, 0u);
    size_t flat_idx_cnt = 0u;
    for (size_t c = 0u; c < n; ++c) {
        const DeviceColumn &col = wtbl.columns[c];
        if (col.IsNativeNested()) {
            if (!allow_nested) return false;
            continue;
        }
        if (col.IsTransientDict()) continue;
        const bool is_cnt_only = (cnt_only[c] != 0u && nonkey[c] == 0u);
        if (col.IsIndexedStoreRef() && is_cnt_only && !force_flat_idx && !col.has_nulls &&
            !col.indexed_allow_null_sentinel && !col.indexed_row_ids.Empty()) continue;
        if (col.IsIndexedStoreRef() && (force_flat_idx || nonkey[c] || !col.CanUseIndexedFlexStr())) {
            flat_idx_mask[c] = 1u;
            ++flat_idx_cnt;
        }
    }
    if (flat_idx_cnt > 0u) {
        MaterializeSelectedColsToFlatOnGpu(wtbl, flat_idx_mask, state.device_id, mh);
    }
    for (size_t c = 0u; c < n; ++c) {
        const DeviceColumn &col = wtbl.columns[c];
        const bool is_cnt_only = (cnt_only[c] != 0u && nonkey[c] == 0u);
        if (col.IsNativeNested()) {
            if (!allow_nested) return false;
            mh[c] = EncodeNativeNestedSortKeyOnGpu(col, state.device_id); enc[c] = 1u; ec[c] = &mh[c]; wv.push_back(mh[c].MakeView());
        } else if (col.IsTransientDict()) {
            if (is_cnt_only && !col.has_nulls && col.dict_valid_bits.Empty() && col.DictCodesPtr() != nullptr) {
                ec[c] = &col; wv.push_back(mk_valid_u8(col.DictCodesPtr(), nullptr, col.row_count, false));
            } else if (is_cnt_only && col.row_count > 0ULL && col.dict_valid_bits.Empty() && !col.dict_codes.Empty() && (col.borrowed_valid_bits == nullptr || !col.valid_bits.Empty())) {
                DeviceColumn u; u.logical_type = LogicalType::UINTEGER; u.dtype = TENZZA_DTYPE_U32; u.row_count = col.row_count; u.device_id = state.device_id; u.storage_kind = TENZZA_STORAGE_FLAT; u.data = col.dict_codes.Share(); u.valid_bits = col.valid_bits.Share(); u.has_nulls = !col.valid_bits.Empty();
                DeviceColumn lim = MakeConstantColumnOnGpu(Value::UINTEGER(col.dict_cardinality), LogicalType::UINTEGER, col.row_count, state.device_id);
                mh[c].valid_bits = PackBoolColumnToBitmaskOnGpu(expr_eval_detail::EvalBinaryVmOp(state, TENZZA_EOP_LESS_THAN, u, lim, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL), state.device_id);
                ec[c] = &col; wv.push_back(mk_valid_u8(col.DictCodesPtr(), mh[c].valid_bits.As<uint64_t>(), col.row_count, true));
            } else if (nonkey[c] || is_cnt_only || (flat_all_dict && (force_flat_idx || !col.dict_is_canonical))) { mh[c] = MaterializeTransientDictToFlatOnGpu(col, state.device_id); ec[c] = &mh[c]; wv.push_back(mh[c].MakeView()); }
            else if (!col.dict_is_canonical) { mh[c] = CanonicalizeTransientDictOnGpu(col, state.device_id); ec[c] = &mh[c]; wv.push_back(mh[c].MakeView()); }
            else { ec[c] = &col; wv.push_back(col.MakeView()); }
        } else if (col.IsIndexedStoreRef() && is_cnt_only && !force_flat_idx && !col.has_nulls && !col.indexed_allow_null_sentinel && !col.indexed_row_ids.Empty()) {
            ec[c] = &col; wv.push_back(mk_valid_u8(col.indexed_row_ids.Data(), nullptr, col.row_count, false));
        } else if (flat_idx_mask[c] != 0u) {
            ec[c] = &mh[c]; wv.push_back(mh[c].MakeView());
        } else { ec[c] = &col; wv.push_back(col.MakeViewAllowIndexed()); }
    }
    return true;
}
bool PrepareWorkTableViews(ExecRuntimeState &state, const DeviceTable &wtbl, const std::vector<TenzzaAggSpec> &as,
                           const std::vector<TenzzaAggExtSpec> *es_opt, bool allow_nested, bool force_flat_idx,
                           bool flat_all_dict, std::vector<DeviceColumn> &mh, std::vector<uint8_t> &enc,
                           std::vector<const DeviceColumn *> &ec, std::vector<TenzzaColumnView> &wv) {
    return PrepareWorkTableViewsImpl(state, wtbl, nullptr, as, es_opt, allow_nested, force_flat_idx, flat_all_dict, mh, enc, ec, wv);
}

uint64_t ComputeInitialAggGroupCap(int32_t device_id, uint64_t eff_rows, uint64_t ndv, bool has_limit, uint64_t lim_k,
                                   bool force_single, bool mat_keys, bool need_rep_base,
                                   const std::vector<TenzzaAggKeySpec> &eks, const std::vector<TenzzaAggKeySpec> &oks,
                                   const std::vector<uint8_t> &enc, const std::vector<const DeviceColumn *> &ec,
                                   const std::vector<TenzzaDType> &oad, const TenzzaAggFusedExprInput *fused,
                                   const std::vector<TenzzaDType> *fkd, uint64_t init_floor, bool allow_6m,
                                   bool &need_rep_out, uint64_t &bpg_out, bool lim_bounds) {
    bool any_enc = false, all_fixed = true; uint64_t bpg = 0ULL;
    const uint32_t nk = static_cast<uint32_t>(eks.size()), na = static_cast<uint32_t>(oad.size());
    for (uint32_t k = 0u; k < nk; ++k) {
        if (k < oks.size() && oks[k].col_idx < enc.size() && enc[oks[k].col_idx]) any_enc = true;
        if (mat_keys) {
            const bool ik = fused && fused->key_progs_or_null && fused->key_progs_or_null[k];
            const TenzzaDType kdt = ik ? ((fkd && k < fkd->size()) ? (*fkd)[k] : static_cast<TenzzaDType>(fused->key_progs_or_null[k]->output_dtype)) : ec[eks[k].col_idx]->dtype;
            if (kdt == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(kdt)) all_fixed = false;
            bpg += EstimateFixedDTypeOutBytes(kdt);
        }
    }
    for (uint32_t a = 0u; a < na; ++a) {
        if (oad[a] == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(oad[a])) all_fixed = false;
        bpg += EstimateFixedDTypeOutBytes(oad[a]);
    }
    need_rep_out = need_rep_base || !mat_keys || any_enc; if (need_rep_out) bpg += sizeof(uint32_t); bpg_out = bpg;
    if (!nk || force_single) return 1ULL;
    const uint64_t mg = std::max<uint64_t>(1ULL, eff_rows);
    if (lim_bounds && lim_k > 0ULL) return std::min<uint64_t>(mg, lim_k);
    const uint64_t def_cap = (allow_6m && eff_rows >= 10000000ULL && all_fixed) ? 6291456ULL : ((eff_rows >= 2000000ULL) ? 4194304ULL : 1048576ULL);
    return ops_detail::ComputeSafeHighCardGroupCap(device_id, eff_rows, ndv, has_limit, nk, na, all_fixed, bpg, def_cap, init_floor);
}

void AllocateAggOutputCols(int32_t dev, uint64_t cap, uint64_t vboost, bool mat_keys, const std::vector<TenzzaAggKeySpec> &ks,
                           const std::vector<TenzzaAggSpec> &as, const std::vector<const DeviceColumn *> &ec,
                           const std::vector<LogicalType> &oat, const std::vector<TenzzaDType> &oad, const std::vector<uint64_t> &oavc,
                           const TenzzaAggFusedExprInput *fused, const std::vector<LogicalType> *fkt, const std::vector<TenzzaDType> *fkd,
                           std::vector<DeviceColumn> &okc, std::vector<TenzzaColumnView> &okv,
                           std::vector<DeviceColumn> &oac, std::vector<TenzzaColumnView> &oav, bool &any_v, uint64_t &max_vc,
                           const std::vector<uint64_t> *min_key_vcaps_or_null,
                           const std::vector<uint64_t> *min_agg_vcaps_or_null) {
    any_v = false; max_vc = 0ULL; okc.clear(); okv.clear();
    if (mat_keys && !ks.empty()) {
        okc.reserve(ks.size()); okv.reserve(ks.size());
        for (size_t k = 0u; k < ks.size(); ++k) {
            if (fused && fused->key_progs_or_null && fused->key_progs_or_null[k]) {
                const LogicalType &kl = (fkt && k < fkt->size()) ? (*fkt)[k] : LogicalType::BIGINT;
                const TenzzaDType kdt = (fkd && k < fkd->size()) ? (*fkd)[k] : static_cast<TenzzaDType>(fused->key_progs_or_null[k]->output_dtype);
                okc.push_back(AllocateDeviceColumn(kl, kdt, cap, 0ULL, true, dev));
            } else {
                const DeviceColumn &sk = *ec[ks[k].col_idx]; uint64_t vc = 0ULL;
                if (sk.dtype == TENZZA_DTYPE_VARCHAR) {
                    any_v = true; vc = ComputeVarcharOutCapForAgg(cap, vboost, &sk, 0ULL);
                    if (min_key_vcaps_or_null && k < min_key_vcaps_or_null->size() && (*min_key_vcaps_or_null)[k] > vc) {
                        vc = std::min<uint64_t>(kMaxFlatVarcharOutCap, (*min_key_vcaps_or_null)[k]);
                    }
                    max_vc = std::max(max_vc, vc);
                }
                okc.push_back(AllocateDeviceColumn(sk.logical_type, sk.dtype, cap, vc, true, dev));
            }
            okv.push_back(okc.back().MakeMutableView());
        }
    }
    oac.clear(); oav.clear(); oac.reserve(as.size()); oav.reserve(as.size());
    for (size_t a = 0u; a < as.size(); ++a) {
        uint64_t vc = 0ULL;
        if (oad[a] == TENZZA_DTYPE_VARCHAR) {
            any_v = true;
            const bool ia = fused && fused->agg_progs_or_null && fused->agg_progs_or_null[a];
            const DeviceColumn *sa = (!ia && as[a].agg_op != TENZZA_AGG_OP_COUNT_STAR && as[a].value_col_idx < ec.size()) ? ec[as[a].value_col_idx] : nullptr;
            vc = ComputeVarcharOutCapForAgg(cap, vboost, sa, oavc[a]);
            if (min_agg_vcaps_or_null && a < min_agg_vcaps_or_null->size() && (*min_agg_vcaps_or_null)[a] > vc) {
                vc = std::min<uint64_t>(kMaxFlatVarcharOutCap, (*min_agg_vcaps_or_null)[a]);
            }
            max_vc = std::max(max_vc, vc);
        }
        oac.push_back(AllocateDeviceColumn(oat[a], oad[a], cap, vc, true, dev)); oav.push_back(oac.back().MakeMutableView());
    }
}

bool HandleAggBufferTooSmall(uint64_t og, uint64_t max_g, bool any_v, uint64_t max_vc, bool throw_ov,
                             uint64_t &cap, uint64_t &vboost, bool lim_bounds,
                             const std::vector<TenzzaColumnView> *out_key_views_or_null,
                             const std::vector<TenzzaColumnView> *out_agg_views_or_null,
                             const std::vector<uint64_t> *alloc_key_vcaps_or_null,
                             const std::vector<uint64_t> *alloc_agg_vcaps_or_null,
                             std::vector<uint64_t> *min_key_vcaps_io,
                             std::vector<uint64_t> *min_agg_vcaps_io) {
    bool any_hint_grown = false;
    auto apply_hints = [&](const std::vector<TenzzaColumnView> *views,
                           const std::vector<uint64_t> *alloc_caps,
                           std::vector<uint64_t> *min_caps) -> bool {
        if (!views || !alloc_caps || !min_caps) return true;
        if (min_caps->size() < views->size()) min_caps->resize(views->size(), 0ULL);
        for (size_t i = 0u; i < views->size() && i < alloc_caps->size(); ++i) {
            if ((*views)[i].dtype != TENZZA_DTYPE_VARCHAR) continue;
            const uint64_t alloc_c = (*alloc_caps)[i];
            const uint64_t rep_c = (*views)[i].byte_count;
            if (rep_c > alloc_c) {
                if (rep_c > kMaxFlatVarcharOutCap) return false;
                const uint64_t headroom = rep_c / 8ULL;
                const uint64_t target = (rep_c <= kMaxFlatVarcharOutCap - headroom) ? (rep_c + headroom) : kMaxFlatVarcharOutCap;
                const uint64_t clamped = std::min<uint64_t>(kMaxFlatVarcharOutCap, std::max<uint64_t>(4096ULL, target));
                if (clamped > (*min_caps)[i]) { (*min_caps)[i] = clamped; any_hint_grown = true; }
            }
        }
        return true;
    };
    if (!apply_hints(out_key_views_or_null, alloc_key_vcaps_or_null, min_key_vcaps_io) ||
        !apply_hints(out_agg_views_or_null, alloc_agg_vcaps_or_null, min_agg_vcaps_io)) {
        if (!throw_ov) return false;
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded 32-bit offset capacity");
    }
    if (any_hint_grown) {
        if (og > cap) {
            uint64_t nxt = std::max<uint64_t>(cap * 2ULL, og);
            if (nxt > max_g) nxt = max_g;
            if (nxt > cap) cap = nxt;
        }
        return true;
    }
    const bool vshort = any_v && ((og > 0ULL && og <= cap) || lim_bounds);
    if (vshort && max_vc < kMaxFlatVarcharOutCap && vboost < 4096ULL) { vboost *= 4ULL; return true; }
    if (vshort && max_vc >= kMaxFlatVarcharOutCap) {
        if (!throw_ov) return false;
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded 32-bit offset capacity");
    }
    uint64_t nxt = std::max<uint64_t>(cap * 2ULL, og);
    if (nxt > max_g) nxt = max_g;
    if (nxt <= cap) {
        if (any_v && max_vc < kMaxFlatVarcharOutCap && vboost < 4096ULL) { vboost *= 4ULL; return true; }
        if (!throw_ov) return false;
        if (any_v) throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded buffer capacity");
        throw InternalException("Grouped aggregation output capacity overflow");
    }
    cap = nxt; return true;
}

void FinalizeOutColsBasic(std::vector<DeviceColumn> &cols, const std::vector<TenzzaColumnView> &views, uint64_t out_n, int32_t dev) {
    for (size_t i = 0u; i < cols.size(); ++i) {
        cols[i].row_count = out_n; cols[i].byte_count = views[i].byte_count; cols[i].has_nulls = (views[i].has_nulls != 0u);
        if (cols[i].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(cols[i], dev);
    }
}

void RunMultiBatchAggSplit(ExecRuntimeState &state, const DeviceTable &work_table,
                           const std::vector<TenzzaAggKeySpec> &key_specs,
                           const std::vector<TenzzaAggSpec> &agg_specs,
                           const std::vector<LogicalType> &out_agg_types,
                           const std::vector<TenzzaDType> &out_agg_dtypes,
                           const std::vector<uint64_t> &out_agg_vcaps,
                           int32_t variant_hint, const GroupedAggExecOptions &eff_opts,
                           bool *vt_ptr, std::vector<DeviceColumn> &out_key_cols,
                           std::vector<DeviceColumn> &out_agg_cols, TenzzaAggResultDesc &res_desc,
                           DeviceBuffer *d_rep_out) {
    const size_t num_keys = key_specs.size();
    GroupedAggExecOptions bopts = eff_opts;
    if (num_keys > 0u) ClearAggLimitOptions(bopts);
    std::vector<TenzzaSortKeySpec> aks;
    const TenzzaSortPlanDesc aplan = BuildAscAlignSortPlan(num_keys, aks);

    out_agg_cols.reserve(agg_specs.size());
    uint64_t expected_g = 0ULL;
    DeviceTable gid_work; std::vector<TenzzaAggKeySpec> gid_kspecs; DeviceColumn gid_arange; bool use_gid = false;
    for (size_t off = 0u; off < agg_specs.size(); off += TENZZA_AGG_MAX_AGGS) {
        CheckQueryCancelled(state.exec_ctx.client);
        const size_t end = std::min(off + static_cast<size_t>(TENZZA_AGG_MAX_AGGS), agg_specs.size());
        std::vector<TenzzaAggSpec> ss(agg_specs.begin() + off, agg_specs.begin() + end);
        std::vector<LogicalType> st(out_agg_types.begin() + off, out_agg_types.begin() + end);
        std::vector<TenzzaDType> sd(out_agg_dtypes.begin() + off, out_agg_dtypes.begin() + end);
        std::vector<uint64_t> sv(out_agg_vcaps.begin() + off, out_agg_vcaps.begin() + end);
        const bool need_rep0 = (d_rep_out != nullptr && off == 0u && num_keys > 0u), tail_gid = (off > 0u && use_gid);
        DeviceBuffer srep; std::vector<DeviceColumn> skc, sac; TenzzaAggResultDesc sdesc;
        RunGroupedAggWithRetry(state, tail_gid ? gid_work : work_table, tail_gid ? gid_kspecs : key_specs, ss, st, sd, sv,
                               variant_hint, !need_rep0 && !(off > 0u && expected_g <= 1ULL), &bopts, srep, skc, sac, sdesc,
                               nullptr, nullptr, nullptr, vt_ptr);
        if (vt_ptr && *vt_ptr) return;
        if (num_keys == 0u) { res_desc = sdesc; for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i])); continue; }
        if (off == 0u) {
            expected_g = sdesc.out_num_groups; res_desc = sdesc; bopts.estimated_ndv = std::max<uint64_t>(1ULL, expected_g);
            if (expected_g == 0ULL && std::none_of(out_agg_types.begin() + end, out_agg_types.end(), [](const LogicalType &t) { return t.IsNested(); })) {
                if (need_rep0) *d_rep_out = std::move(srep); else out_key_cols = std::move(skc);
                for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i]));
                for (size_t i = end; i < agg_specs.size(); ++i) out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[i], out_agg_dtypes[i], 0ULL, 0ULL, true, state.device_id));
                break;
            }
            if (expected_g >= 1ULL) {
                std::vector<DeviceColumn> b0k;
                if (need_rep0 && expected_g > 1ULL) { b0k.reserve(num_keys); for (size_t k = 0u; k < num_keys; ++k) b0k.push_back(GatherColumn(work_table.columns[key_specs[k].col_idx], srep.As<int32_t>(), expected_g, false, state.device_id)); }
                use_gid = PrepareDenseGidFollowupTable(state, work_table, key_specs, (need_rep0 && expected_g > 1ULL) ? b0k : skc, expected_g, agg_specs, nullptr, end, gid_work, gid_kspecs);
                if (use_gid) { if (need_rep0) *d_rep_out = std::move(srep); else out_key_cols = std::move(skc); for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i])); continue; }
            }
        } else {
            if (sdesc.out_num_groups != expected_g) throw InternalException("Multi-batch grouped agg group count mismatch");
            if (use_gid && expected_g > 1ULL) { AlignAndAppendDenseGidBatch(state, skc[0], expected_g, gid_arange, sac, out_agg_cols); continue; }
        }
        if (expected_g <= 1ULL) {
            if (off == 0u) { if (need_rep0) *d_rep_out = std::move(srep); else out_key_cols = std::move(skc); }
            for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(std::move(sac[i]));
            continue;
        }
        DeviceTable skt; skt.row_count = expected_g; skt.device_id = state.device_id;
        for (size_t k = 0u; k < num_keys; ++k)
            skt.columns.push_back(need_rep0 ? GatherColumn(work_table.columns[key_specs[k].col_idx], srep.As<int32_t>(), expected_g, false, state.device_id) : ShareColumn(skc[k]));
        std::vector<TenzzaColumnView> skv; const TenzzaTableDesc skd = BuildSortOrKeyTableDescFlexSafe(skt, state.device_id, skv);
        DeviceBuffer doids(expected_g * sizeof(uint32_t), state.device_id); uint64_t scnt = 0ULL;
        DispatchSortMultiKey(skd, aplan, doids.As<uint32_t>(), &scnt, state.device_id); state.RecordKernelLaunch(1ULL);
        if (scnt != expected_g) throw InternalException("Multi-batch grouped agg key alignment failed");
        if (off == 0u && need_rep0) {
            DeviceColumn ids = gpu_micro::WrapI32Buf(std::move(srep), expected_g, state.device_id);
            ids.dtype = TENZZA_DTYPE_U32; ids.logical_type = LogicalType::UINTEGER;
            *d_rep_out = std::move(GatherColumn(ids, doids.As<int32_t>(), expected_g, false, state.device_id).data);
        } else if (off == 0u) {
            for (size_t k = 0u; k < num_keys; ++k) out_key_cols.push_back(GatherColumn(skc[k], doids.As<int32_t>(), expected_g, false, state.device_id));
        }
        for (size_t i = 0u; i < sac.size(); ++i) out_agg_cols.push_back(GatherColumn(sac[i], doids.As<int32_t>(), expected_g, false, state.device_id));
    }
}

bool ParseStandardAggOp(const BoundAggregateExpression &agg, bool allow_distinct, bool allow_var,
                        PreparedAggItem &item_out, std::string *err_out, bool typed_avg) {
    const std::string c = CanonicalFuncName(agg);
    const bool dist = agg.IsDistinct();
    item_out = PreparedAggItem();
    item_out.return_type = agg.return_type;
    if (c == "count_star" || (c == "count" && agg.children.empty())) {
        if (dist) { if (err_out) *err_out = "COUNT(*) DISTINCT unsupported"; return false; }
        item_out.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        item_out.kernel_out_dtype = TENZZA_DTYPE_I64;
        return true;
    }
    if (c == "count") {
        if (dist && !allow_distinct) { if (err_out) *err_out = "COUNT(DISTINCT) unsupported on this path"; return false; }
        item_out.agg_op = dist ? TENZZA_AGG_OP_COUNT_DISTINCT : TENZZA_AGG_OP_COUNT;
        item_out.has_value_col = true;
        item_out.kernel_out_dtype = TENZZA_DTYPE_I64;
        return true;
    }
    if (c == "sum" || c == "sum_no_overflow") {
        if (dist) { if (err_out) *err_out = "SUM(DISTINCT) is unsupported on GPU"; return false; }
        const bool flt = (agg.return_type.id() == LogicalTypeId::DOUBLE || agg.return_type.id() == LogicalTypeId::FLOAT);
        item_out.has_value_col = true;
        item_out.agg_op = flt ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128;
        item_out.kernel_out_dtype = flt ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
        return true;
    }
    if (c == "avg") {
        if (!typed_avg && !agg.children.empty() && NeedsTypedAvg(agg.children[0]->return_type)) return false;
        if (dist) { if (err_out) *err_out = "AVG(DISTINCT) is unsupported on GPU"; return false; }
        item_out.agg_op = TENZZA_AGG_OP_AVG;
        item_out.has_value_col = true;
        item_out.kernel_out_dtype = TENZZA_DTYPE_F64;
        return true;
    }
    if (c == "min" || c == "max") {
        item_out.agg_op = (c == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
        item_out.has_value_col = true;
        if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item_out.kernel_out_dtype)) {
            if (err_out) *err_out = "Unsupported MIN/MAX return type: " + agg.return_type.ToString();
            return false;
        }
        return true;
    }
    if (allow_var && (c == "var_samp" || c == "variance" || c == "var_pop" ||
                      c == "stddev_samp" || c == "stddev" || c == "stddev_pop")) {
        item_out.agg_op = (c == "var_samp" || c == "variance") ? TENZZA_AGG_OP_VAR_SAMP
                          : (c == "var_pop" ? TENZZA_AGG_OP_VAR_POP
                             : ((c == "stddev_samp" || c == "stddev") ? TENZZA_AGG_OP_STDDEV_SAMP : TENZZA_AGG_OP_STDDEV_POP));
        item_out.has_value_col = true;
        item_out.kernel_out_dtype = TENZZA_DTYPE_F64;
        return true;
    }
    if (err_out) *err_out = "Unsupported GPU aggregate function: " + agg.function.name;
    return false;
}

} // namespace agg_sink_detail

namespace ops_detail {

const SortV2FilteredApi &GetSortV2FilteredApi() {
    static std::mutex mu; static SortV2FilteredApi api; std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) return api;
#if !defined(_WIN32)
    if (void *h = OpenEngineSharedLibHandle()) {
        if (void *p = dlsym(h, "tenzza_sort_multi_key_filtered")) std::memcpy(&api.multi_key_filtered, &p, sizeof(api.multi_key_filtered));
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

const S1LocalDictAggApi &GetS1LocalDictAggApi() {
    static std::mutex mu; static S1LocalDictAggApi api; std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) return api;
#if !defined(_WIN32)
    if (void *h = OpenEngineSharedLibHandle()) {
        if (void *p1 = dlsym(h, "tenzza_string_local_dict_count_pred")) std::memcpy(&api.count_pred, &p1, sizeof(api.count_pred));
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

DeviceTable MakeEmptyTableFromSchema(const vector<LogicalType> &types, const vector<ColumnBinding> &bindings, int32_t device_id) {
    return gpu_micro::MakeEmptySchemaTable(types, bindings, device_id, true);
}

bool ParseForcedAggVariant(const std::string &f, int32_t &out_hint) {
    static const struct { const char *n; int32_t c; } kM[] = {
        {"agg.a0_tree_rle", TENZZA_AGG_VARIANT_A0_TREE_RLE}, {"agg.a1_smem_direct", TENZZA_AGG_VARIANT_A1_SMEM_DIRECT},
        {"agg.a2_smem_spill", TENZZA_AGG_VARIANT_A2_SMEM_SPILL}, {"agg.a3_compressed_preagg", TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG},
        {"agg.a4_global_hash", TENZZA_AGG_VARIANT_A4_GLOBAL_HASH}, {"agg.a5_radix_partitioned", TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED},
        {"agg.a6_sort_radix257", TENZZA_AGG_VARIANT_A6_SORT_RADIX257}, {"agg.a7_bloom_topk", TENZZA_AGG_VARIANT_A7_BLOOM_TOPK},
        {"agg.a8_unordered_limit", TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT}, {"agg.l2_radix", TENZZA_AGG_VARIANT_L2_RADIX},
        {"agg.l2_radix_bitmask_distinct", TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT},
    };
    for (size_t i = 0u; i < sizeof(kM) / sizeof(kM[0]); ++i) if (f == kM[i].n) { out_hint = kM[i].c; return true; }
    return false;
}

bool IsAggOpEligibleForVarcharLenTransform(TenzzaAggOpKind op) {
    return op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG ||
           op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_VAR_SAMP ||
           op == TENZZA_AGG_OP_VAR_POP || op == TENZZA_AGG_OP_STDDEV_SAMP || op == TENZZA_AGG_OP_STDDEV_POP || op == TENZZA_AGG_OP_COUNT;
}

bool ExtractVarcharLenAggInput(const Expression &expr, const vector<ColumnBinding> &in_bindings,
                                  const std::vector<LogicalType> &in_types, uint32_t &src_col_idx_out, uint8_t &val_transform_out) {
    const Expression *cur = &expr;
    for (int d = 0; d < 4 && cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
        const auto &bc = cur->Cast<BoundCastExpression>(); if (bc.try_cast || !bc.child) return false;
        const LogicalTypeId s = bc.child->return_type.id(), dst = bc.return_type.id();
        const bool safe = (s == LogicalTypeId::INTEGER && (dst == LogicalTypeId::INTEGER || dst == LogicalTypeId::BIGINT || dst == LogicalTypeId::HUGEINT || dst == LogicalTypeId::DOUBLE)) ||
                          (s == LogicalTypeId::BIGINT && (dst == LogicalTypeId::BIGINT || dst == LogicalTypeId::HUGEINT || dst == LogicalTypeId::DOUBLE)) ||
                          (s == LogicalTypeId::HUGEINT && (dst == LogicalTypeId::HUGEINT || dst == LogicalTypeId::DOUBLE));
        if (!safe) { return false; } cur = bc.child.get();
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = cur->Cast<BoundFunctionExpression>();
    if (fn.children.size() != 1u || !fn.children[0] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        (fn.return_type.id() != LogicalTypeId::BIGINT && fn.return_type.id() != LogicalTypeId::INTEGER)) return false;
    const std::string c = CanonicalFuncName(fn);
    uint8_t vt = (c == "strlen" || c == "octet_length") ? static_cast<uint8_t>(TENZZA_AGG_VAL_VARCHAR_OCTET_LEN)
               : ((c == "length" || c == "len" || c == "char_length" || c == "character_length") ? static_cast<uint8_t>(TENZZA_AGG_VAL_VARCHAR_CHAR_LEN) : 0u);
    size_t sl = 0u;
    if (!vt || !ast_analysis::ResolveExprColSlotAst(*fn.children[0], in_bindings, in_types.size(), sl) || in_types[sl].id() != LogicalTypeId::VARCHAR) return false;
    src_col_idx_out = static_cast<uint32_t>(sl); val_transform_out = vt; return true;
}

bool CountBoolTrueOnGpu(ExecRuntimeState &state, const DeviceColumn &bc, uint64_t &cnt_out) {
    cnt_out = 0ULL;
    if (bc.dtype != TENZZA_DTYPE_BOOL || !bc.IsFlat()) return false;
    if (!bc.row_count || bc.data.Empty()) return true;
    if (bc.row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    DeviceColumn fl; const DeviceColumn *eff = &bc;
    if (bc.IsIndexedStoreRef()) { fl = MaterializeStoreRefToFlatOnGpu(bc, state.device_id); eff = &fl; }
    TenzzaColumnView iv = eff->MakeView(); if (!bc.has_nulls) iv.d_valid_bits = nullptr;
    return RunSingleColUngroupedA0Reduce(state, iv, bc.row_count, TENZZA_AGG_OP_SUM_I128, LogicalType::HUGEINT, TENZZA_DTYPE_I128, cnt_out);
}

bool CountBitmaskSetBitsOnGpu(ExecRuntimeState &state, const DeviceBuffer &bm, uint64_t rows, uint64_t &cnt_out) {
    cnt_out = 0ULL; if (!rows || bm.Empty()) return true;
    if (rows >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    TenzzaColumnView iv{}; iv.d_data = bm.Data(); iv.d_valid_bits = bm.As<uint64_t>(); iv.row_count = rows;
    iv.dtype = TENZZA_DTYPE_U8; iv.storage_kind = TENZZA_STORAGE_FLAT; iv.has_nulls = 1u;
    return RunSingleColUngroupedA0Reduce(state, iv, rows, TENZZA_AGG_OP_COUNT, LogicalType::BIGINT, TENZZA_DTYPE_I64, cnt_out);
}

DeviceBuffer PackAndIntersectBoolWithBitmaskOnGpu(ExecRuntimeState &state, const DeviceColumn &bc, const DeviceBuffer &existing) {
    DeviceBuffer cur = PackBoolColumnToBitmaskOnGpu(bc, state.device_id);
    if (existing.Empty() || !bc.row_count) return cur;
    DeviceColumn a, b; a.logical_type = b.logical_type = LogicalType::UBIGINT; a.dtype = b.dtype = TENZZA_DTYPE_U64;
    a.row_count = b.row_count = BitmaskWordCount(bc.row_count); a.device_id = b.device_id = state.device_id;
    a.data = existing.Share(); b.data = cur.Share();
    return std::move(gpu_micro::EvalBinaryOp(state, a, b, TENZZA_EOP_BIT_AND, TENZZA_DTYPE_U64, LogicalType::UBIGINT).data);
}

DeviceColumn BuildRowIdI32ColumnOnGpu(uint64_t row_count, int32_t device_id) {
    return gpu_micro::WrapI32Buf(row_count ? MakeArangeI32OnGpu(0LL, row_count, device_id) : DeviceBuffer(), row_count, device_id);
}

DeviceColumn GatherNestedAggWinnerOnGpu(ExecRuntimeState &state, const DeviceColumn &orig, const DeviceColumn &wids, uint64_t out_n) {
    if (!out_n) return AllocateDeviceColumn(orig.logical_type, orig.dtype, 0ULL, 0ULL, true, state.device_id);
    if (wids.has_nulls && !wids.valid_bits.Empty()) {
        DeviceColumn m = gpu_micro::CoalesceNullToNegOneI32(state, wids);
        return GatherColumn(orig, m.data.As<int32_t>(), out_n, true, state.device_id);
    }
    return GatherColumn(orig, wids.data.As<int32_t>(), out_n, false, state.device_id);
}

void PrepareNestedExtAggRewrite(ExecRuntimeState &state, const DeviceTable &wtbl, const std::vector<uint8_t> &enc,
                                std::vector<TenzzaColumnView> &wv, std::vector<TenzzaAggSpec> &eas, std::vector<TenzzaAggExtSpec> &ees,
                                std::vector<LogicalType> &eot, std::vector<TenzzaDType> &eod, std::vector<int32_t> &norig,
                                std::vector<DeviceColumn> &nrids, bool &eff_ext) {
    norig.assign(eas.size(), -1);
    for (size_t a = 0u; a < eas.size(); ++a) {
        const uint32_t vc = eas[a].value_col_idx; const int32_t op = eas[a].agg_op;
        if (vc < enc.size() && enc[vc] && (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_FIRST ||
            op == TENZZA_AGG_OP_LAST || op == TENZZA_AGG_OP_ANY_VALUE || op == TENZZA_AGG_OP_ARG_MIN ||
            op == TENZZA_AGG_OP_ARG_MAX || op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL)) {
            norig[a] = static_cast<int32_t>(vc); eff_ext = true;
        }
    }
    if (!eff_ext) return;
    const size_t ps = ees.size();
    if (ps < eas.size()) {
        ees.resize(eas.size());
        for (size_t a = ps; a < ees.size(); ++a) { ees[a] = TenzzaAggExtSpec{}; ees[a].order_col_idx = std::numeric_limits<uint32_t>::max(); }
    }
    DeviceColumn brid;
    for (size_t a = 0u; a < eas.size(); ++a) {
        if (norig[a] < 0) continue;
        if (brid.data.Empty() && wtbl.row_count > 0ULL) brid = BuildRowIdI32ColumnOnGpu(wtbl.row_count, state.device_id);
        const uint32_t oc = static_cast<uint32_t>(norig[a]); const DeviceColumn &ocol = wtbl.columns[oc];
        DeviceColumn rc = ShareColumn(brid);
        if (ocol.has_nulls && !ocol.valid_bits.Empty()) { rc.valid_bits = ocol.valid_bits.Share(); rc.has_nulls = true; }
        const uint32_t ridx = static_cast<uint32_t>(wv.size()); nrids.push_back(std::move(rc)); wv.push_back(nrids.back().MakeView());
        if (eas[a].agg_op == TENZZA_AGG_OP_MIN || eas[a].agg_op == TENZZA_AGG_OP_MAX) {
            ees[a].order_col_idx = oc; eas[a].agg_op = (eas[a].agg_op == TENZZA_AGG_OP_MIN) ? TENZZA_AGG_OP_ARG_MIN : TENZZA_AGG_OP_ARG_MAX;
        }
        eas[a].value_col_idx = ridx; eot[a] = LogicalType::INTEGER; eod[a] = TENZZA_DTYPE_I32;
    }
}

uint64_t ComputeSafeHighCardGroupCap(int32_t dev, uint64_t eff_rows, uint64_t ndv, bool has_lim, uint32_t nk,
                                     uint32_t na, bool all_fixed, uint64_t bpg, uint64_t def_cap, uint64_t init_floor) {
    const uint64_t max_p = std::max<uint64_t>(1ULL, eff_rows);
    uint64_t eff_fl = (eff_rows >= 1000000ULL && nk > 0u && !has_lim && all_fixed) ? std::max<uint64_t>(init_floor, std::min<uint64_t>(eff_rows, 16384ULL)) : init_floor;
    uint64_t fv = QueryLiveArbitratorHeadroomBytes(dev);
    if (fv == plan::MemoryBoundedPolicy::kHeadroomUnknown) fv = 0ULL;
    if (!fv) { TenzzaDeviceInfo di{}; if (NativeEngineBackend::QueryDeviceInfo(dev, di) && di.total_vram_bytes) fv = (di.total_vram_bytes * 60ULL) / 100ULL; }
    const uint64_t vb = fv ? std::min<uint64_t>(2684354560ULL, (fv * 15ULL) / 100ULL) : (256ULL << 20);
    const uint64_t ceil = std::min<uint64_t>(29360128ULL, std::max<uint64_t>(eff_fl, vb / std::max<uint64_t>(16ULL, bpg)));
    const bool hrc = all_fixed && !has_lim && eff_rows >= 20000000ULL && nk >= 1u && nk <= 2u && na >= 1u && na <= 2u;
    uint64_t tgt = def_cap;
    if (ndv > 0ULL) {
        const uint64_t um = std::numeric_limits<uint64_t>::max();
        const uint64_t wh = hrc ? (ndv <= um / 4ULL ? ndv * 4ULL : max_p)
                          : ((nk >= 2u || (all_fixed && eff_rows >= 2000000ULL)) ? (ndv <= um / 2ULL ? ndv * 2ULL : max_p)
                             : (ndv <= (um / 3ULL) * 2ULL ? ndv + (ndv >> 1u) : max_p));
        tgt = std::min<uint64_t>(wh, ceil);
        if (all_fixed && !has_lim && eff_rows >= 2000000ULL && ndv >= 131072ULL) tgt = std::max<uint64_t>(tgt, std::min<uint64_t>(eff_rows, std::min<uint64_t>(def_cap, ceil)));
    } else tgt = hrc ? std::min<uint64_t>(ceil, std::max<uint64_t>(def_cap, 20971520ULL)) : std::min<uint64_t>(def_cap, ceil);
    return std::max<uint64_t>(eff_fl, std::min<uint64_t>(max_p, tgt));
}

void RunGroupedAggWithRetry(ExecRuntimeState &state, const DeviceTable &wtbl, const std::vector<TenzzaAggKeySpec> &ks,
                            const std::vector<TenzzaAggSpec> &as, const std::vector<LogicalType> &oat,
                            const std::vector<TenzzaDType> &oad, const std::vector<uint64_t> &oavc, int32_t vhint,
                            bool mat_keys, const GroupedAggExecOptions *opts_opt, DeviceBuffer &d_rep_out,
                            std::vector<DeviceColumn> &okc, std::vector<DeviceColumn> &oac, TenzzaAggResultDesc &fres,
                            const TenzzaAggFusedExprInput *fused, const std::vector<LogicalType> *fkt,
                            const std::vector<TenzzaDType> *fkd, bool *unsup_out) {
    if (unsup_out) *unsup_out = false;
    const auto &api = GetNativeAnalyticalApi();
    if (fused && !api.HasGroupedAggFused()) throw NotImplementedException("Native GPU agg_eval_fused symbol unavailable");
    if (!fused && !api.HasGroupedAgg()) throw NotImplementedException("Native GPU grouped_agg_v2 symbol unavailable");
    const bool t1 = agg_sink_detail::IsAggTier1Base(state);
    const GroupedAggExecOptions def_opts, &opts = opts_opt ? *opts_opt : def_opts;

    std::vector<DeviceColumn> mh, nrids; std::vector<uint8_t> enc; std::vector<const DeviceColumn *> ec; std::vector<TenzzaColumnView> wv;
    agg_sink_detail::PrepareWorkTableViewsImpl(state, wtbl, &ks, as, nullptr, true, fused != nullptr, false, mh, enc, ec, wv);
    bool has_td = false; for (size_t c = 0u; c < wtbl.columns.size(); ++c) if (ec[c] && ec[c]->IsTransientDict()) { has_td = true; break; }

    std::vector<TenzzaAggSpec> eas = as; std::vector<TenzzaAggExtSpec> nes; std::vector<LogicalType> eot = oat; std::vector<TenzzaDType> eod = oad;
    for (size_t a = 0u; a < eas.size(); ++a) {
        if (eas[a].agg_op == TENZZA_AGG_OP_COUNT && eas[a].has_expr_input == 0u && eas[a].val_transform == TENZZA_AGG_VAL_IDENTITY &&
            !(fused != nullptr && fused->agg_progs_or_null != nullptr && fused->agg_progs_or_null[a] != nullptr) && eas[a].value_col_idx < wtbl.columns.size()) {
            const DeviceColumn &vc = wtbl.columns[eas[a].value_col_idx];
            if (!vc.has_nulls && (!vc.IsIndexedStoreRef() || !vc.indexed_allow_null_sentinel) &&
                (!vc.IsTransientDict() || vc.dict_valid_bits.Empty())) {
                eas[a].agg_op = TENZZA_AGG_OP_COUNT_STAR;
            }
        }
    }
    std::vector<int32_t> norig; bool use_next = false;
    PrepareNestedExtAggRewrite(state, wtbl, enc, wv, eas, nes, eot, eod, norig, nrids, use_next);
    if (use_next) {
        if (fused || !api.HasGroupedAggExt()) throw NotImplementedException("Nested MIN/MAX requires extended GPU aggregation API");
        for (size_t i = 0u; i < nrids.size(); ++i) ec.push_back(&nrids[i]);
    }
    const bool dummy_a4 = t1 && ks.empty() && wtbl.row_count > 0ULL && !fused && state.forced_variant != "agg.u4_ungrouped";
    DeviceColumn dkey; std::vector<TenzzaAggKeySpec> eks = ks;
    if (dummy_a4) {
        dkey = MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, wtbl.row_count, state.device_id);
        TenzzaAggKeySpec dks{}; dks.col_idx = static_cast<uint32_t>(wv.size()); wv.push_back(dkey.MakeView()); ec.push_back(&dkey); eks.push_back(dks);
    }
    TenzzaTableDesc wd{}; wd.num_cols = static_cast<uint32_t>(wv.size()); wd.row_count = wtbl.row_count; wd.cols = wv.empty() ? nullptr : &wv[0];

    int32_t evh = vhint;
    if (dummy_a4) evh = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    else if (eks.empty()) { if (evh != TENZZA_AGG_VARIANT_AUTO && evh != TENZZA_AGG_VARIANT_A0_TREE_RLE) evh = TENZZA_AGG_VARIANT_AUTO; }
    else if (t1 && evh != TENZZA_AGG_VARIANT_A4_GLOBAL_HASH && evh != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED)
        evh = ((opts.estimated_ndv >= 2000000ULL) || (!opts.estimated_ndv && wtbl.row_count >= 8000000ULL)) ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    const bool ehlim = opts.has_limit && !t1;

    TenzzaAggPlanDesc plan{}; plan.variant_hint = evh; plan.num_keys = static_cast<uint32_t>(eks.size()); plan.num_aggs = static_cast<uint32_t>(as.size());
    plan.has_limit = ehlim ? 1u : 0u; plan.limit_k = ehlim ? opts.limit_k : 0ULL; plan.offset_m = ehlim ? opts.offset_m : 0ULL;
    plan.order_by_agg_idx = ehlim ? opts.order_by_agg_idx : std::numeric_limits<uint32_t>::max(); plan.order_desc = (ehlim && opts.order_desc) ? 1u : 0u;
    plan._pad[0] = ehlim ? opts.sec_tiebreak_flags : 0u; plan._pad[1] = ehlim ? opts.sec_tiebreak_key_idx : 0u;
    plan.d_global_filter_bitmask_or_null = wtbl.has_filter_bitmask ? wtbl.filter_bitmask.As<uint64_t>() : nullptr;
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (agg_sink_detail::IsHeadroomKnown(live_hr)) plan.vram_budget_bytes = live_hr;
    plan.keys = eks.empty() ? nullptr : &eks[0]; plan.aggs = eas.empty() ? nullptr : &eas[0];

    const uint64_t eff_r = EffectiveTableRowsFast(wtbl), max_g = (!plan.num_keys || dummy_a4) ? 1ULL : std::max<uint64_t>(1ULL, eff_r);
    const bool lbo = ehlim && opts.limit_k > 0ULL && (evh == TENZZA_AGG_VARIANT_AUTO || evh == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK || evh == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT);
    bool nrep = false; uint64_t obpg = 0ULL;
    uint64_t cap = agg_sink_detail::ComputeInitialAggGroupCap(state.device_id, eff_r, opts.estimated_ndv, ehlim, opts.limit_k, dummy_a4, mat_keys, false, eks, ks, enc, ec, eod, fused, fkd, 64ULL, true, nrep, obpg, lbo);
    if (plan.num_keys > 0u && !dummy_a4 && eff_r >= 262144ULL && plan.partition_bits == 0u) {
        const auto hw = QueryGpuHardwareCostProfile(state.device_id);
        if (hw.unified_memory || hw.l2_cache_bytes <= (32ULL << 20)) {
            const uint64_t eg = opts.estimated_ndv ? opts.estimated_ndv : cap;
            const uint32_t sb = static_cast<uint32_t>(std::max<uint64_t>(24ULL, obpg + 16ULL));
            if (ShouldUseL2RadixAgg(hw, eg, sb)) plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, eg, sb, 4u, 8u);
        }
    }
    uint64_t vboost = 1ULL; bool saw_v = false;
    std::vector<uint64_t> min_kvc, min_avc;
    for (int att = 0; att < 24; ++att) {
        plan.ndv_hint = (att > 0) ? cap : (opts.estimated_ndv ? std::min<uint64_t>(max_g, opts.estimated_ndv) : 0ULL);
        if (nrep) d_rep_out.Allocate(cap * sizeof(uint32_t), state.device_id); else d_rep_out.Reset();
        std::vector<TenzzaColumnView> okv, oav; bool any_v = false; uint64_t max_vc = 0ULL;
        agg_sink_detail::AllocateAggOutputCols(state.device_id, cap, vboost, mat_keys, eks, eas, ec, eot, eod, oavc, fused, fkt, fkd, okc, okv, oac, oav, any_v, max_vc, &min_kvc, &min_avc);
        std::vector<uint64_t> alloc_kvc(okv.size(), 0ULL), alloc_avc(oav.size(), 0ULL);
        for (size_t k = 0u; k < okv.size(); ++k) alloc_kvc[k] = okv[k].byte_count;
        for (size_t a = 0u; a < oav.size(); ++a) alloc_avc[a] = oav[a].byte_count;
        fres = TenzzaAggResultDesc{}; fres.capacity_groups = cap; fres.d_rep_row_ids_out = nrep ? d_rep_out.As<uint32_t>() : nullptr;
        fres.out_key_cols = okv.empty() ? nullptr : &okv[0]; fres.out_agg_cols = oav.empty() ? nullptr : &oav[0];
        const int32_t rc = use_next ? api.agg_eval_ext(&wd, &plan, &nes[0], &fres, state.device_id)
                                    : (fused ? api.agg_eval_fused(&wd, &plan, fused, &fres, state.device_id) : api.agg_eval(&wd, &plan, &fres, state.device_id));
        if (any_v) saw_v = true;
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            agg_sink_detail::HandleAggBufferTooSmall(fres.out_num_groups, max_g, any_v, max_vc, true, cap, vboost, lbo, &okv, &oav, &alloc_kvc, &alloc_avc, &min_kvc, &min_avc);
            okc.clear(); oac.clear(); d_rep_out.Reset(); continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && has_td) {
            for (size_t c = 0u; c < wtbl.columns.size(); ++c) if (ec[c] && ec[c]->IsTransientDict()) { mh[c] = MaterializeTransientDictToFlatOnGpu(*ec[c], state.device_id); ec[c] = &mh[c]; wv[c] = mh[c].MakeView(); }
            has_td = false; continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && plan.variant_hint == TENZZA_AGG_VARIANT_L2_RADIX && state.forced_variant.empty()) { plan.variant_hint = TENZZA_AGG_VARIANT_AUTO; continue; }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && unsup_out) { *unsup_out = true; return; }
        if (rc != TENZZA_AGG_OK) ThrowOnAggStatus(rc);

        const uint64_t out_n = fres.out_num_groups;
        auto fin_aggs = [&]() {
            for (size_t a = 0u; a < oac.size(); ++a) {
                oac[a].row_count = out_n; oac[a].byte_count = oav[a].byte_count; oac[a].has_nulls = (oav[a].has_nulls != 0u);
                if (use_next && a < norig.size() && norig[a] >= 0) oac[a] = GatherNestedAggWinnerOnGpu(state, wtbl.columns[static_cast<uint32_t>(norig[a])], oac[a], out_n);
                else if (oac[a].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(oac[a], state.device_id);
            }
        };
        if (dummy_a4) {
            okc.clear();
            if (!out_n) {
                fres.out_num_groups = 1ULL;
                for (size_t a = 0u; a < oac.size(); ++a) {
                    const int32_t op = eas[a].agg_op;
                    oac[a] = (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT || op == TENZZA_AGG_OP_COUNT_DISTINCT)
                                 ? MakeConstantColumnOnGpu(Value::BIGINT(0), eot[a], 1ULL, state.device_id)
                                 : (IsNativeNestedDType(oad[a]) ? MakeAllNullNativeNestedColumnOnGpu(oat[a], 1ULL, state.device_id) : MakeAllNullColumnOnGpu(oat[a], 1ULL, state.device_id));
                }
            } else fin_aggs();
            if (state.profiler) state.profiler->RecordNdvOnActiveNode(1ULL, 1ULL);
            state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan"); state.RecordKernelLaunch(1ULL); return;
        }
        for (size_t k = 0u; k < okc.size(); ++k) {
            if (k < ks.size() && ks[k].col_idx < enc.size() && enc[ks[k].col_idx])
                okc[k] = GatherColumn(wtbl.columns[ks[k].col_idx], d_rep_out.As<int32_t>(), out_n, false, state.device_id);
            else { okc[k].row_count = out_n; okc[k].byte_count = okv[k].byte_count; okc[k].has_nulls = (okv[k].has_nulls != 0u); if (okc[k].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(okc[k], state.device_id); }
        }
        fin_aggs();
        if (state.profiler) state.profiler->RecordNdvOnActiveNode(opts.estimated_ndv, out_n);
        if (fres.spill_triggered) state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        if (t1 && ks.empty() && state.forced_variant != "agg.u4_ungrouped") state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
        else agg_sink_detail::RecordExecutedAggVariantCode(state, fres.executed_variant);
        state.RecordKernelLaunch(1ULL); return;
    }
    if (saw_v) throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded maximum resize attempts");
    throw InternalException("Grouped aggregation exceeded maximum buffer resize attempts");
}

bool CollectExprRefsRecursive(const Expression &expr, std::unordered_set<uint64_t> &b, std::unordered_set<idx_t> &r, bool &bad) {
    return ast_analysis::CollectExprRefsAst(expr, b, r, bad);
}

bool RemapBoundRefsInPlace(Expression &expr, const std::unordered_map<idx_t, idx_t> &remap) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        auto &br = expr.Cast<BoundReferenceExpression>(); auto it = remap.find(br.index);
        if (it == remap.end()) { return false; } br.index = it->second; return true;
    }
    bool ok = true; ExpressionIterator::EnumerateChildren(expr, [&](Expression &ch) { if (ok && !RemapBoundRefsInPlace(ch, remap)) ok = false; });
    return ok;
}

bool IsTableFilterGpuExprSafe(const TableFilter &tf, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND || tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const auto &ch = (tf.filter_type == TableFilterType::CONJUNCTION_OR) ? tf.Cast<ConjunctionOrFilter>().child_filters : tf.Cast<ConjunctionAndFilter>().child_filters;
        for (size_t i = 0u; i < ch.size(); ++i) if (ch[i] && !IsTableFilterGpuExprSafe(*ch[i], depth + 1)) return false;
        return true;
    }
    const auto ft = tf.filter_type;
    return ft == TableFilterType::CONSTANT_COMPARISON || ft == TableFilterType::IS_NULL || ft == TableFilterType::IS_NOT_NULL ||
           ft == TableFilterType::IN_FILTER || ft == TableFilterType::EXPRESSION_FILTER || ft == TableFilterType::OPTIONAL_FILTER || ft == TableFilterType::DYNAMIC_FILTER;
}

bool IsTableFilterNoOpOptional(const TableFilter &tf, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER || tf.filter_type == TableFilterType::DYNAMIC_FILTER) return true;
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND || tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const bool is_or = (tf.filter_type == TableFilterType::CONJUNCTION_OR);
        const auto &ch = is_or ? tf.Cast<ConjunctionOrFilter>().child_filters : tf.Cast<ConjunctionAndFilter>().child_filters;
        for (size_t i = 0u; i < ch.size(); ++i) if (ch[i]) { const bool np = IsTableFilterNoOpOptional(*ch[i], depth + 1); if (is_or && np) return true; if (!is_or && !np) return false; }
        return !is_or;
    }
    return false;
}

unique_ptr<Expression> TableFilterToGpuExpression(const TableFilter &tf, const Expression &col_ref, int depth, bool &noop_out) {
    noop_out = false; if (depth > 8) return nullptr;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER || tf.filter_type == TableFilterType::DYNAMIC_FILTER) { noop_out = true; return nullptr; }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND || tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const bool is_or = (tf.filter_type == TableFilterType::CONJUNCTION_OR);
        const auto &ch = is_or ? tf.Cast<ConjunctionOrFilter>().child_filters : tf.Cast<ConjunctionAndFilter>().child_filters;
        if (is_or && ch.empty()) return tf.ToExpression(col_ref);
        vector<unique_ptr<Expression>> kept; kept.reserve(ch.size());
        for (size_t i = 0u; i < ch.size(); ++i) {
            if (!ch[i]) continue;
            bool cn = false; unique_ptr<Expression> ce = TableFilterToGpuExpression(*ch[i], col_ref, depth + 1, cn);
            if (cn) { if (is_or) { noop_out = true; return nullptr; } continue; }
            if (!ce) { return nullptr; } kept.push_back(std::move(ce));
        }
        if (kept.empty()) { if (is_or) return tf.ToExpression(col_ref); noop_out = true; return nullptr; }
        if (kept.size() == 1u) return std::move(kept[0]);
        auto out = make_uniq<BoundConjunctionExpression>(is_or ? ExpressionType::CONJUNCTION_OR : ExpressionType::CONJUNCTION_AND);
        out->children = std::move(kept); return unique_ptr<Expression>(std::move(out));
    }
    return tf.ToExpression(col_ref);
}

void FlattenConjunctionAndExprs(const Expression &expr, std::vector<const Expression *> &out) { ast_analysis::FlattenConjunctionAnd(expr, out); }

const Expression *UnwrapStrictColArg(const Expression &expr) {
    const Expression *cur = &expr;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &bc = cur->Cast<BoundCastExpression>();
        if (!bc.child) return nullptr;
        const LogicalType &s = bc.child->return_type, &d = bc.return_type;
        if (s != d && !ast_analysis::IsLosslessIntWidening(s, d, true) &&
            !(d.id() == LogicalTypeId::DOUBLE && (s.id() == LogicalTypeId::FLOAT || ast_analysis::IsIntegralTypeId(s.id())))) return nullptr;
        cur = bc.child.get();
    }
    return (cur && ast_analysis::IsBareColOrBoundRef(*cur)) ? cur : nullptr;
}

void PruneRedundantIsNotNullPreds(vector<unique_ptr<Expression>> &preds_io, const std::unordered_map<uint64_t, uint64_t> &b2k,
                                  const std::vector<uint64_t> &s2k, const std::unordered_set<uint64_t> &all_valid) {
    if (preds_io.empty()) return;
    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < preds_io.size(); ++i) if (preds_io[i]) ast_analysis::FlattenConjunctionAnd(*preds_io[i], flat);
    if (flat.empty()) return;
    bool any_inn = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*flat[i]);
        if (flat[i]->IsVolatile() || flat[i]->HasSubquery() || ExprContainsErrorFunction(*flat[i])) return;
        if (flat[i]->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR && flat[i]->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) any_inn = true;
    }
    if (!any_inn) return;
    std::unordered_set<uint64_t> sk, kinn;
    for (size_t i = 0u; i < flat.size(); ++i)
        if (!(flat[i]->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR && flat[i]->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL))
            CollectStrictNullRejectingColKeys(*flat[i], b2k, s2k, sk, true);
    std::vector<const Expression *> kept; bool pruned = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR && e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            const auto &op = e->Cast<BoundOperatorExpression>();
            const Expression *base = (op.children.size() == 1u && op.children[0]) ? UnwrapStrictColArg(*op.children[0]) : nullptr; uint64_t k = 0ULL;
            if (base && ResolveDirectColKey(*base, b2k, s2k, k)) { if (sk.count(k) || all_valid.count(k) || kinn.count(k)) { pruned = true; continue; } kinn.insert(k); }
        }
        kept.push_back(e);
    }
    if (!pruned) return;
    vector<unique_ptr<Expression>> reb; reb.reserve(kept.size());
    for (size_t i = 0u; i < kept.size(); ++i) reb.push_back(kept[i]->Copy());
    preds_io = std::move(reb);
}

void RecordEmptyGroupedAggVariant(ExecRuntimeState &state, const GroupedAggExecOptions *o) {
    if (!state.forced_variant.empty()) return;
    if (agg_sink_detail::IsAggTier1Base(state)) { state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan"); return; }
    if (o && o->has_limit && o->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) state.RecordVariant("agg.a7_bloom_topk", "grouped_agg_bloom_topk");
    else if (o && o->has_limit) state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
    else state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
}

} // namespace ops_detail

DeviceTable DeduplicateTableOnGpu(ExecRuntimeState &state, const DeviceTable &in, const std::vector<idx_t> &kidx) {
    auto mk_emp = [&]() { vector<LogicalType> ts; for (size_t c = 0u; c < in.columns.size(); ++c) ts.push_back(in.columns[c].logical_type); return MakeEmptyTableFromSchema(ts, in.bindings, state.device_id); };
    if (!in.row_count) return mk_emp();
    if (kidx.empty()) {
        if (in.has_filter_bitmask) {
            DeviceBuffer ids(in.row_count * sizeof(uint32_t), state.device_id); uint64_t s = 0ULL;
            CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, in.filter_bitmask.As<uint64_t>(), in.row_count, ids.As<uint32_t>(), &s, state.device_id), "DeduplicateTableOnGpu:empty_keys_select_nonzero");
            state.RecordKernelLaunch(1ULL); return !s ? mk_emp() : GatherTable(in, ids.As<int32_t>(), 1ULL, false, state.device_id);
        }
        return SliceTable(in, 0ULL, 1ULL, state.device_id);
    }
    DeviceTable keys; keys.row_count = in.row_count; keys.device_id = state.device_id; ShareFilterBitmaskMeta(in, keys);
    for (size_t i = 0u; i < kidx.size(); ++i) {
        if (kidx[i] >= in.columns.size()) throw InternalException("Invalid DISTINCT input");
        CheckNonBinaryCollationInTypeOrThrow(in.columns[kidx[i]].logical_type);
        keys.columns.push_back(MakeTemporalComparisonKey(state, in.columns[kidx[i]]));
    }
    if (keys.columns.size() > TENZZA_AGG_MAX_KEYS) { DeviceColumn rk = AssignCompositeGroupIdsHash(state, keys.columns); keys.columns.clear(); keys.columns.push_back(std::move(rk)); }
    std::vector<TenzzaAggKeySpec> ks(keys.columns.size()); for (size_t i = 0u; i < ks.size(); ++i) { ks[i] = TenzzaAggKeySpec{}; ks[i].col_idx = static_cast<uint32_t>(i); }
    std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec)); as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> at(1u, LogicalType::BIGINT); std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64); std::vector<uint64_t> av(1u, 0ULL);
    DeviceBuffer dr; std::vector<DeviceColumn> okc, oac; TenzzaAggResultDesc rd{};
    RunGroupedAggWithRetry(state, keys, ks, as, at, ad, av, TENZZA_AGG_VARIANT_AUTO, false, nullptr, dr, okc, oac, rd);
    return GatherTable(in, dr.As<int32_t>(), rd.out_num_groups, false, state.device_id);
}

namespace ops_detail {

DeviceTable ApplyProjectionOnTable(ExecRuntimeState &state, const ExecNode &pn, const DeviceTable &in) {
    if (IsHostBackedTable(in)) {
        if (auto ic = GetHostBackedCollection(state, in)) {
            auto oc = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, pn.output_types);
            if (ExecuteHostProjectionOnCollection(state, pn, *ic, in.bindings, *oc)) return MakeHostBackedTable(state, oc, pn.output_bindings);
        }
    }
    DeviceTable out; out.row_count = in.row_count; out.device_id = state.device_id; out.bindings = pn.output_bindings;
    ShareFilterBitmaskMeta(in, out); out.columns.reserve(pn.expressions.size());
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
    for (size_t i = 0u; i < pn.expressions.size(); ++i) {
        const Expression &e = *pn.expressions[i]; size_t sl = 0u;
        if (fused_stage_op::ResolveBoundColSlot(in, e, sl) && in.columns[sl].logical_type == e.return_type) {
            CheckNonBinaryCollationOrThrow(e); DeviceColumn sh = ShareColumn(in.columns[sl]); sh.logical_type = e.return_type;
            out.columns.push_back(std::move(sh)); continue;
        }
        const bool ok = IsExprEligibleForCse(e); auto cit = ok ? cse.find(&e) : cse.end();
        if (cit != cse.end()) { out.columns.push_back(ShareColumn(out.columns[cit->second])); continue; }
        const size_t oi = out.columns.size(); out.columns.push_back(EvaluateExprOnGpu(state, in, e, ExprLoweringSite::PROJECTION));
        if (ok) cse[&e] = oi;
    }
    return out;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
