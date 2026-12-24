// SPDX-License-Identifier: Apache-2.0
// Shared operator runtime helpers, lazy native API loaders, and grouped-agg retry driver (Slice S-4D).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tokens; ZERO SC-08 violations.

#include "executor/ops_internal.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/fragment_executor.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/gpu_cost_model.hpp"
#include "tenzza_types.h"

#include "duckdb/common/exception.hpp"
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
    auto try_open = [](const std::string &path) -> void * {
        if (path.empty()) return nullptr;
        void *h = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        return h ? h : dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    };
    const NativeAnalyticalApiTable &ana = GetNativeAnalyticalApi();
    if (ana.library_loaded) { if (void *h = try_open(ana.library_path)) return h; }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (sapi.library_loaded) { if (void *h = try_open(sapi.library_path)) return h; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.library_loaded) { if (void *h = try_open(papi.library_path)) return h; }
#ifdef TENZZA_PACKED_VARCHAR_130
    const TenzzaColumnStoreAPI *store_api = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (store_api && store_api->has_col) {
        Dl_info info; std::memset(&info, 0, sizeof(info));
        void *fn_addr = nullptr; std::memcpy(&fn_addr, &store_api->has_col, sizeof(fn_addr));
        if (dladdr(fn_addr, &info) && info.dli_fname) { if (void *h = try_open(info.dli_fname)) return h; }
    }
#endif
#endif
    return nullptr;
}

typedef int32_t (*TenzzaStringPackShortKey128AccessorFn)(const TenzzaColumnView *,
                                                         const uint64_t *, uint64_t *, uint64_t *,
                                                         uint8_t *, int32_t);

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

uint64_t ComputeVarcharOutCapForAgg(uint64_t cap_groups, uint64_t varchar_out_boost,
                                    const DeviceColumn *src_col_or_null, uint64_t explicit_cap) {
    static const uint64_t kInitCap = 256ULL << 20;
    const bool src_exact = (src_col_or_null && !src_col_or_null->IsStoreRef() && src_col_or_null->byte_count > 0ULL);
    uint64_t est = (cap_groups <= kMaxFlatVarcharOutCap / 128ULL)
                       ? std::max<uint64_t>(1048576ULL, cap_groups * 128ULL) : kMaxFlatVarcharOutCap;
    const uint64_t boost_cap = (varchar_out_boost <= kMaxFlatVarcharOutCap / kInitCap)
                                   ? (kInitCap * varchar_out_boost) : kMaxFlatVarcharOutCap;
    if (varchar_out_boost == 1ULL) {
        if (est > kInitCap) est = kInitCap;
    } else {
        const uint64_t scaled = (est <= kMaxFlatVarcharOutCap / varchar_out_boost)
                                    ? (est * varchar_out_boost) : kMaxFlatVarcharOutCap;
        est = std::max<uint64_t>(scaled, boost_cap);
    }
    if (src_exact) {
        const uint64_t sb = std::min<uint64_t>(kMaxFlatVarcharOutCap, src_col_or_null->byte_count);
        if (est > sb && (varchar_out_boost == 1ULL || sb >= boost_cap)) est = std::max<uint64_t>(4096ULL, sb);
    } else if (explicit_cap > 0ULL && explicit_cap < kMaxFlatVarcharOutCap && varchar_out_boost == 1ULL) {
        est = std::min<uint64_t>(est, std::max<uint64_t>(4096ULL, explicit_cap));
    }
    return std::max<uint64_t>(16ULL, std::min<uint64_t>(kMaxFlatVarcharOutCap, est));
}

bool RunSingleColUngroupedA0Reduce(ExecRuntimeState &state, const TenzzaColumnView &in_view,
                                   uint64_t row_count, TenzzaAggOpKind agg_op,
                                   const LogicalType &out_ltype, TenzzaDType out_dtype,
                                   uint64_t &count_out) {
    count_out = 0ULL;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) return false;
    TenzzaTableDesc in_desc; std::memset(&in_desc, 0, sizeof(in_desc));
    in_desc.num_cols = 1u; in_desc.row_count = row_count; in_desc.cols = &in_view;
    TenzzaAggSpec as; std::memset(&as, 0, sizeof(as));
    as.agg_op = static_cast<int32_t>(agg_op); as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
    TenzzaAggPlanDesc plan; std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE; plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); plan.aggs = &as;
    DeviceColumn out_col = AllocateDeviceColumn(out_ltype, out_dtype, 1ULL, 0ULL, true, state.device_id);
    TenzzaColumnView out_view = out_col.MakeMutableView();
    DeviceBuffer d_rep(sizeof(uint32_t), state.device_id);
    TenzzaAggResultDesc rd; std::memset(&rd, 0, sizeof(rd));
    rd.capacity_groups = 1ULL; rd.d_rep_row_ids_out = d_rep.As<uint32_t>(); rd.out_agg_cols = &out_view;
    if (api.agg_eval(&in_desc, &plan, &rd, state.device_id) != TENZZA_AGG_OK || rd.out_num_groups != 1ULL) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);
    if (out_view.has_nulls != 0u) { count_out = 0ULL; return true; }
    if (out_dtype == TENZZA_DTYPE_I128) {
        TenzzaI128 v; std::memset(&v, 0, sizeof(v)); out_col.data.CopyToHost(&v, sizeof(v)); count_out = v.lo;
    } else {
        int64_t v = 0LL; out_col.data.CopyToHost(&v, sizeof(v));
        count_out = (v > 0LL) ? static_cast<uint64_t>(v) : 0ULL;
    }
    return true;
}

inline uint64_t EffectiveTableRowsFast(const DeviceTable &tbl) {
    return (tbl.has_filter_bitmask && tbl.has_filter_surviving_count &&
            tbl.filter_surviving_count <= tbl.row_count)
               ? tbl.filter_surviving_count : tbl.row_count;
}

bool TryResolveDirectColKey(const Expression &col_expr,
                            const std::unordered_map<uint64_t, uint64_t> &bind_to_key,
                            const std::vector<uint64_t> &slot_to_key, uint64_t &key_out) {
    const ExpressionClass cls = col_expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = col_expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        auto it = bind_to_key.find(PackBindingKey(cr.binding));
        if (it == bind_to_key.end()) return false;
        key_out = it->second; return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = col_expr.Cast<BoundReferenceExpression>().index;
        if (idx >= slot_to_key.size()) return false;
        key_out = slot_to_key[idx]; return true;
    }
    return false;
}

void CollectStrictNullRejectingColKeys(const Expression &expr,
                                       const std::unordered_map<uint64_t, uint64_t> &bind_to_key,
                                       const std::vector<uint64_t> &slot_to_key,
                                       std::unordered_set<uint64_t> &strict_keys, bool allow_not_unwrap) {
    auto add_col = [&](const Expression *arg) {
        const Expression *base = arg ? UnwrapStrictColArg(*arg) : nullptr;
        uint64_t key = 0ULL;
        if (base && TryResolveDirectColKey(*base, bind_to_key, slot_to_key, key)) strict_keys.insert(key);
    };
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND && allow_not_unwrap) {
            for (size_t i = 0u; i < conj.children.size(); ++i)
                if (conj.children[i]) CollectStrictNullRejectingColKeys(*conj.children[i], bind_to_key, slot_to_key, strict_keys, true);
        }
    } else if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        if (et == ExpressionType::COMPARE_EQUAL || et == ExpressionType::COMPARE_NOTEQUAL ||
            et == ExpressionType::COMPARE_LESSTHAN || et == ExpressionType::COMPARE_GREATERTHAN ||
            et == ExpressionType::COMPARE_LESSTHANOREQUALTO || et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            add_col(cmp.left.get()); add_col(cmp.right.get());
        }
    } else if (cls == ExpressionClass::BOUND_BETWEEN) {
        const auto &btw = expr.Cast<BoundBetweenExpression>();
        add_col(btw.input.get()); add_col(btw.lower.get()); add_col(btw.upper.get());
    } else if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) && op.children.size() >= 2u) add_col(op.children[0].get());
        else if (et == ExpressionType::OPERATOR_NOT && allow_not_unwrap && op.children.size() == 1u && op.children[0])
            CollectStrictNullRejectingColKeys(*op.children[0], bind_to_key, slot_to_key, strict_keys, false);
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string c = CanonicalFuncName(fn);
        if (c == "~~" || c == "!~~" || c == "~~*" || c == "!~~*" || c == "like" || c == "not_like" ||
            c == "ilike" || c == "not_ilike" || c == "contains" || c == "prefix" || c == "suffix" ||
            c == "regexp_matches" || c == "regexp_full_match") {
            for (size_t i = 0u; i < fn.children.size(); ++i) add_col(fn.children[i].get());
        }
    }
}

} // namespace

namespace ops_detail {
uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows, uint64_t estimated_ndv,
                                     bool has_limit, uint32_t num_keys, uint32_t num_aggs,
                                     bool all_fixed_keys_and_aggs, uint64_t bytes_per_group,
                                     uint64_t default_cap, uint64_t initial_floor);
} // namespace ops_detail

namespace agg_sink_detail {

bool PrepareWorkTableViews(ExecRuntimeState &state, const DeviceTable &work_table,
                           const std::vector<TenzzaAggSpec> &agg_specs,
                           const std::vector<TenzzaAggExtSpec> *ext_specs_opt, bool allow_nested,
                           bool force_flat_indexed, bool flat_all_dict,
                           std::vector<DeviceColumn> &mat_holders,
                           std::vector<uint8_t> &encoded_nested_col,
                           std::vector<const DeviceColumn *> &eff_cols,
                           std::vector<TenzzaColumnView> &work_views) {
    const size_t n = work_table.columns.size();
    std::vector<uint8_t> nonkey_col(n, 0u);
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        if (agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR && agg_specs[a].value_col_idx < n) {
            nonkey_col[agg_specs[a].value_col_idx] = 1u;
        }
    }
    if (ext_specs_opt) {
        for (size_t a = 0u; a < ext_specs_opt->size(); ++a) {
            if ((*ext_specs_opt)[a].order_col_idx < n) nonkey_col[(*ext_specs_opt)[a].order_col_idx] = 1u;
        }
    }
    mat_holders.clear(); mat_holders.resize(n);
    encoded_nested_col.assign(n, 0u); eff_cols.assign(n, nullptr);
    work_views.clear(); work_views.reserve(n);
    for (size_t c = 0u; c < n; ++c) {
        const DeviceColumn &col = work_table.columns[c];
        if (col.IsNativeNested()) {
            if (!allow_nested) return false;
            mat_holders[c] = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
            encoded_nested_col[c] = 1u; eff_cols[c] = &mat_holders[c];
            work_views.push_back(mat_holders[c].MakeView());
        } else if (col.IsTransientDict()) {
            if (nonkey_col[c] || (flat_all_dict && (force_flat_indexed || !col.dict_is_canonical))) {
                mat_holders[c] = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
                eff_cols[c] = &mat_holders[c]; work_views.push_back(mat_holders[c].MakeView());
            } else if (!col.dict_is_canonical) {
                mat_holders[c] = CanonicalizeTransientDictOnGpu(col, state.device_id);
                eff_cols[c] = &mat_holders[c]; work_views.push_back(mat_holders[c].MakeView());
            } else {
                eff_cols[c] = &col; work_views.push_back(col.MakeView());
            }
        } else if (col.IsIndexedStoreRef() &&
                   (force_flat_indexed || nonkey_col[c] || !col.CanUseIndexedFlexStr())) {
            mat_holders[c] = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
            eff_cols[c] = &mat_holders[c]; work_views.push_back(mat_holders[c].MakeView());
        } else {
            eff_cols[c] = &col; work_views.push_back(col.MakeViewAllowIndexed());
        }
    }
    return true;
}

uint64_t ComputeInitialAggGroupCap(int32_t device_id, uint64_t eff_rows, uint64_t estimated_ndv,
                                   bool has_limit, uint64_t limit_k, bool force_single_group,
                                   bool materialize_keys, bool need_rep_base,
                                   const std::vector<TenzzaAggKeySpec> &eff_key_specs,
                                   const std::vector<TenzzaAggKeySpec> &orig_key_specs,
                                   const std::vector<uint8_t> &encoded_nested_col,
                                   const std::vector<const DeviceColumn *> &eff_cols,
                                   const std::vector<TenzzaDType> &eff_out_agg_dtypes,
                                   const TenzzaAggFusedExprInput *fused_or_null,
                                   const std::vector<TenzzaDType> *fused_kdtypes,
                                   uint64_t initial_floor, bool allow_6m_fixed_cap,
                                   bool &need_rep_out, uint64_t &out_bpg_out,
                                   bool limit_bounds_output) {
    bool any_enc = false, all_fixed = true;
    uint64_t bpg = 0ULL;
    const uint32_t nk = static_cast<uint32_t>(eff_key_specs.size());
    const uint32_t na = static_cast<uint32_t>(eff_out_agg_dtypes.size());
    for (uint32_t k = 0u; k < nk; ++k) {
        if (k < orig_key_specs.size() && orig_key_specs[k].col_idx < encoded_nested_col.size() &&
            encoded_nested_col[orig_key_specs[k].col_idx]) any_enc = true;
        if (materialize_keys) {
            const bool ik = (fused_or_null && fused_or_null->key_progs_or_null &&
                             fused_or_null->key_progs_or_null[k] != nullptr);
            const TenzzaDType kdt = ik ? ((fused_kdtypes && k < fused_kdtypes->size())
                                              ? (*fused_kdtypes)[k]
                                              : static_cast<TenzzaDType>(fused_or_null->key_progs_or_null[k]->output_dtype))
                                       : eff_cols[eff_key_specs[k].col_idx]->dtype;
            if (kdt == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(kdt)) all_fixed = false;
            bpg += EstimateFixedDTypeOutBytes(kdt);
        }
    }
    for (uint32_t a = 0u; a < na; ++a) {
        if (eff_out_agg_dtypes[a] == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(eff_out_agg_dtypes[a])) all_fixed = false;
        bpg += EstimateFixedDTypeOutBytes(eff_out_agg_dtypes[a]);
    }
    need_rep_out = need_rep_base || !materialize_keys || any_enc;
    if (need_rep_out) bpg += sizeof(uint32_t);
    out_bpg_out = bpg;
    if (nk == 0u || force_single_group) return 1ULL;
    const uint64_t max_g = std::max<uint64_t>(1ULL, eff_rows);
    if (limit_bounds_output && limit_k > 0ULL) return std::min<uint64_t>(max_g, limit_k);
    const uint64_t def_cap = (allow_6m_fixed_cap && eff_rows >= 10000000ULL && all_fixed)
                                 ? 6291456ULL : ((eff_rows >= 2000000ULL) ? 4194304ULL : 1048576ULL);
    return ops_detail::ComputeSafeHighCardGroupCap(device_id, eff_rows, estimated_ndv, has_limit,
                                                   nk, na, all_fixed, bpg, def_cap, initial_floor);
}

void AllocateAggOutputCols(int32_t device_id, uint64_t cap_groups, uint64_t varchar_out_boost,
                           bool materialize_keys, const std::vector<TenzzaAggKeySpec> &key_specs,
                           const std::vector<TenzzaAggSpec> &agg_specs,
                           const std::vector<const DeviceColumn *> &eff_cols,
                           const std::vector<LogicalType> &out_agg_types,
                           const std::vector<TenzzaDType> &out_agg_dtypes,
                           const std::vector<uint64_t> &out_agg_vcaps,
                           const TenzzaAggFusedExprInput *fused_or_null,
                           const std::vector<LogicalType> *fused_ktypes,
                           const std::vector<TenzzaDType> *fused_kdtypes,
                           std::vector<DeviceColumn> &out_key_cols,
                           std::vector<TenzzaColumnView> &out_key_views,
                           std::vector<DeviceColumn> &out_agg_cols,
                           std::vector<TenzzaColumnView> &out_agg_views,
                           bool &any_out_varchar_out, uint64_t &max_vcap_out) {
    any_out_varchar_out = false; max_vcap_out = 0ULL;
    out_key_cols.clear(); out_key_views.clear();
    if (materialize_keys && !key_specs.empty()) {
        out_key_cols.reserve(key_specs.size()); out_key_views.reserve(key_specs.size());
        for (size_t k = 0u; k < key_specs.size(); ++k) {
            const bool inline_k = (fused_or_null && fused_or_null->key_progs_or_null &&
                                   fused_or_null->key_progs_or_null[k] != nullptr);
            if (inline_k) {
                const LogicalType &kl = (fused_ktypes && k < fused_ktypes->size())
                                            ? (*fused_ktypes)[k] : LogicalType::BIGINT;
                const TenzzaDType kdt = (fused_kdtypes && k < fused_kdtypes->size())
                                            ? (*fused_kdtypes)[k]
                                            : static_cast<TenzzaDType>(fused_or_null->key_progs_or_null[k]->output_dtype);
                out_key_cols.push_back(AllocateDeviceColumn(kl, kdt, cap_groups, 0ULL, true, device_id));
            } else {
                const DeviceColumn &sk = *eff_cols[key_specs[k].col_idx];
                uint64_t vc = 0ULL;
                if (sk.dtype == TENZZA_DTYPE_VARCHAR) {
                    any_out_varchar_out = true;
                    vc = ComputeVarcharOutCapForAgg(cap_groups, varchar_out_boost, &sk, 0ULL);
                    if (vc > max_vcap_out) max_vcap_out = vc;
                }
                out_key_cols.push_back(AllocateDeviceColumn(sk.logical_type, sk.dtype, cap_groups, vc, true, device_id));
            }
            out_key_views.push_back(out_key_cols.back().MakeMutableView());
        }
    }
    out_agg_cols.clear(); out_agg_views.clear();
    out_agg_cols.reserve(agg_specs.size()); out_agg_views.reserve(agg_specs.size());
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        uint64_t vc = 0ULL;
        if (out_agg_dtypes[a] == TENZZA_DTYPE_VARCHAR) {
            any_out_varchar_out = true;
            const bool inline_a = (fused_or_null && fused_or_null->agg_progs_or_null &&
                                   fused_or_null->agg_progs_or_null[a] != nullptr);
            const DeviceColumn *sa = (!inline_a && agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                                      agg_specs[a].value_col_idx < eff_cols.size())
                                         ? eff_cols[agg_specs[a].value_col_idx] : nullptr;
            vc = ComputeVarcharOutCapForAgg(cap_groups, varchar_out_boost, sa, out_agg_vcaps[a]);
            if (vc > max_vcap_out) max_vcap_out = vc;
        }
        out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a],
                                                    cap_groups, vc, true, device_id));
        out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
    }
}

bool HandleAggBufferTooSmall(uint64_t out_num_groups, uint64_t max_possible_groups,
                             bool any_out_varchar, uint64_t max_vcap_alloc, bool throw_on_overflow,
                             uint64_t &cap_groups, uint64_t &varchar_out_boost,
                             bool limit_bounds_output) {
    const bool vshort = any_out_varchar &&
                        ((out_num_groups > 0ULL && out_num_groups <= cap_groups) || limit_bounds_output);
    if (vshort && max_vcap_alloc < kMaxFlatVarcharOutCap && varchar_out_boost < 4096ULL) {
        varchar_out_boost *= 4ULL;
        return true;
    }
    if (vshort && max_vcap_alloc >= kMaxFlatVarcharOutCap) {
        if (!throw_on_overflow) return false;
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded 32-bit offset capacity");
    }
    uint64_t next_cap = std::max<uint64_t>(cap_groups * 2ULL, out_num_groups);
    if (next_cap > max_possible_groups && max_possible_groups > cap_groups) next_cap = max_possible_groups;
    if (next_cap <= cap_groups) {
        if (any_out_varchar && max_vcap_alloc < kMaxFlatVarcharOutCap && varchar_out_boost < 4096ULL) {
            varchar_out_boost *= 4ULL;
            return true;
        }
        if (!throw_on_overflow) return false;
        if (any_out_varchar) {
            throw FlatVarcharOverflowException(
                "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded buffer capacity");
        }
        throw InternalException("Grouped aggregation output capacity overflow");
    }
    cap_groups = next_cap;
    return true;
}

void FinalizeOutColsBasic(std::vector<DeviceColumn> &cols,
                          const std::vector<TenzzaColumnView> &views, uint64_t out_n,
                          int32_t device_id) {
    for (size_t i = 0u; i < cols.size(); ++i) {
        cols[i].row_count = out_n; cols[i].byte_count = views[i].byte_count;
        cols[i].has_nulls = (views[i].has_nulls != 0u);
        if (cols[i].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(cols[i], device_id);
    }
}

} // namespace agg_sink_detail

namespace ops_detail {

const SortV2FilteredApi &GetSortV2FilteredApi() {
    static std::mutex mu; static SortV2FilteredApi api;
    std::lock_guard<std::mutex> lk(mu);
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
    static std::mutex mu; static S1LocalDictAggApi api;
    std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) return api;
#if !defined(_WIN32)
    if (void *h = OpenEngineSharedLibHandle()) {
        if (void *p0 = dlsym(h, "tenzza_string_local_dict_slice_group_agg")) std::memcpy(&api.slice_group_agg, &p0, sizeof(api.slice_group_agg));
        if (void *p1 = dlsym(h, "tenzza_string_local_dict_count_pred")) std::memcpy(&api.count_pred, &p1, sizeof(api.count_pred));
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

DeviceTable MakeEmptyTableFromSchema(const vector<LogicalType> &types,
                                     const vector<ColumnBinding> &bindings, int32_t device_id) {
    DeviceTable tbl; tbl.row_count = 0ULL; tbl.device_id = device_id; tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " + types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

bool TryParseForcedAggVariant(const std::string &f, int32_t &out_hint) {
    static const struct { const char *name; int32_t code; } kMap[] = {
        {"agg.a0_tree_rle", TENZZA_AGG_VARIANT_A0_TREE_RLE}, {"agg.a1_smem_direct", TENZZA_AGG_VARIANT_A1_SMEM_DIRECT},
        {"agg.a2_smem_spill", TENZZA_AGG_VARIANT_A2_SMEM_SPILL}, {"agg.a3_compressed_preagg", TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG},
        {"agg.a4_global_hash", TENZZA_AGG_VARIANT_A4_GLOBAL_HASH}, {"agg.a5_radix_partitioned", TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED},
        {"agg.a6_sort_radix257", TENZZA_AGG_VARIANT_A6_SORT_RADIX257}, {"agg.a7_bloom_topk", TENZZA_AGG_VARIANT_A7_BLOOM_TOPK},
        {"agg.a8_unordered_limit", TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT}, {"agg.l2_radix", TENZZA_AGG_VARIANT_L2_RADIX},
        {"agg.l2_radix_bitmask_distinct", TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT},
    };
    for (size_t i = 0u; i < sizeof(kMap) / sizeof(kMap[0]); ++i) {
        if (f == kMap[i].name) { out_hint = kMap[i].code; return true; }
    }
    return false;
}

bool IsAggOpEligibleForVarcharLenTransform(TenzzaAggOpKind op) {
    return op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG ||
           op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_VAR_SAMP ||
           op == TENZZA_AGG_OP_VAR_POP || op == TENZZA_AGG_OP_STDDEV_SAMP ||
           op == TENZZA_AGG_OP_STDDEV_POP || op == TENZZA_AGG_OP_COUNT;
}

bool TryExtractVarcharLenAggInput(const Expression &expr, const vector<ColumnBinding> &in_bindings,
                                  const std::vector<LogicalType> &in_types,
                                  uint32_t &src_col_idx_out, uint8_t &val_transform_out) {
    const Expression *cur = &expr;
    for (int d = 0; d < 4 && cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
        const auto &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) return false;
        const LogicalTypeId s = bc.child->return_type.id(), dst = bc.return_type.id();
        const bool safe =
            (s == LogicalTypeId::INTEGER && (dst == LogicalTypeId::INTEGER || dst == LogicalTypeId::BIGINT ||
                                             dst == LogicalTypeId::HUGEINT || dst == LogicalTypeId::DOUBLE)) ||
            (s == LogicalTypeId::BIGINT && (dst == LogicalTypeId::BIGINT || dst == LogicalTypeId::HUGEINT ||
                                            dst == LogicalTypeId::DOUBLE)) ||
            (s == LogicalTypeId::HUGEINT && (dst == LogicalTypeId::HUGEINT || dst == LogicalTypeId::DOUBLE));
        if (!safe) return false;
        cur = bc.child.get();
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = cur->Cast<BoundFunctionExpression>();
    if (fn.children.size() != 1u || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    if (fn.return_type.id() != LogicalTypeId::BIGINT && fn.return_type.id() != LogicalTypeId::INTEGER) return false;
    const std::string c = CanonicalFuncName(fn);
    uint8_t vt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
    if (c == "strlen" || c == "octet_length") vt = static_cast<uint8_t>(TENZZA_AGG_VAL_VARCHAR_OCTET_LEN);
    else if (c == "length" || c == "len" || c == "char_length" || c == "character_length") {
        vt = static_cast<uint8_t>(TENZZA_AGG_VAL_VARCHAR_CHAR_LEN);
    } else return false;
    size_t slot = 0u;
    if (!agg_sink_detail::ResolveExprColSlot(*fn.children[0], in_bindings, in_types.size(), slot) ||
        in_types[slot].id() != LogicalTypeId::VARCHAR) return false;
    src_col_idx_out = static_cast<uint32_t>(slot);
    val_transform_out = vt;
    return true;
}

bool TryCountBoolTrueOnGpu(ExecRuntimeState &state, const DeviceColumn &bool_col, uint64_t &count_out) {
    count_out = 0ULL;
    if (bool_col.dtype != TENZZA_DTYPE_BOOL || !bool_col.IsFlat()) return false;
    if (bool_col.row_count == 0ULL || bool_col.data.Empty()) return true;
    if (bool_col.row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    DeviceColumn flat;
    const DeviceColumn *eff = &bool_col;
    if (bool_col.IsIndexedStoreRef()) { flat = MaterializeStoreRefToFlatOnGpu(bool_col, state.device_id); eff = &flat; }
    TenzzaColumnView in_view = eff->MakeView();
    if (!bool_col.has_nulls) in_view.d_valid_bits = nullptr;
    return RunSingleColUngroupedA0Reduce(state, in_view, bool_col.row_count, TENZZA_AGG_OP_SUM_I128,
                                         LogicalType::HUGEINT, TENZZA_DTYPE_I128, count_out);
}

bool TryCountBitmaskSetBitsOnGpu(ExecRuntimeState &state, const DeviceBuffer &bitmask,
                                 uint64_t row_count, uint64_t &count_out) {
    count_out = 0ULL;
    if (row_count == 0ULL || bitmask.Empty()) return true;
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    TenzzaColumnView iv; std::memset(&iv, 0, sizeof(iv));
    iv.d_data = bitmask.Data(); iv.d_valid_bits = bitmask.As<uint64_t>();
    iv.row_count = row_count; iv.dtype = TENZZA_DTYPE_U8;
    iv.storage_kind = TENZZA_STORAGE_FLAT; iv.has_nulls = 1u;
    return RunSingleColUngroupedA0Reduce(state, iv, row_count, TENZZA_AGG_OP_COUNT,
                                         LogicalType::BIGINT, TENZZA_DTYPE_I64, count_out);
}

DeviceBuffer PackAndIntersectBoolWithBitmaskOnGpu(ExecRuntimeState &state,
                                                  const DeviceColumn &bool_col,
                                                  const DeviceBuffer &existing_bits) {
    DeviceBuffer cur_bits = PackBoolColumnToBitmaskOnGpu(bool_col, state.device_id);
    if (existing_bits.Empty() || bool_col.row_count == 0ULL) return cur_bits;
    DeviceColumn a_col, b_col;
    a_col.logical_type = b_col.logical_type = LogicalType::UBIGINT;
    a_col.dtype = b_col.dtype = TENZZA_DTYPE_U64;
    a_col.row_count = b_col.row_count = BitmaskWordCount(bool_col.row_count);
    a_col.device_id = b_col.device_id = state.device_id;
    a_col.data = existing_bits.Share(); b_col.data = cur_bits.Share();
    return std::move(expr_eval_detail::EvalBinaryVmOp(
        state, TENZZA_EOP_BIT_AND, a_col, b_col, LogicalType::UBIGINT, TENZZA_DTYPE_U64).data);
}

DeviceColumn BuildRowIdI32ColumnOnGpu(uint64_t row_count, int32_t device_id) {
    DeviceColumn col = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, row_count, 0ULL, false, device_id);
    if (row_count > 0ULL) {
        const uint32_t s0 = 0u, o0 = 0u, l0 = static_cast<uint32_t>(row_count);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.fill_spans_u32 ||
            papi.fill_spans_u32(&s0, &o0, &l0, 1u, row_count, col.data.As<uint32_t>(), device_id) != TENZZA_PRIM_OK) {
            throw InternalException("Failed to build GPU row-id column for nested aggregate");
        }
    }
    return col;
}

DeviceColumn GatherNestedAggWinnerOnGpu(ExecRuntimeState &state, const DeviceColumn &orig_nested,
                                        const DeviceColumn &win_ids_col, uint64_t out_n) {
    if (out_n == 0ULL) {
        return AllocateDeviceColumn(orig_nested.logical_type, orig_nested.dtype, 0ULL, 0ULL, true, state.device_id);
    }
    if (win_ids_col.has_nulls && !win_ids_col.valid_bits.Empty()) {
        DeviceColumn neg1 = MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, out_n, state.device_id);
        DeviceColumn masked = expr_eval_detail::EvalBinaryVmOp(
            state, TENZZA_EOP_COALESCE, win_ids_col, neg1, LogicalType::INTEGER, TENZZA_DTYPE_I32);
        return GatherColumn(orig_nested, masked.data.As<int32_t>(), out_n, true, state.device_id);
    }
    return GatherColumn(orig_nested, win_ids_col.data.As<int32_t>(), out_n, false, state.device_id);
}

void PrepareNestedExtAggRewrite(ExecRuntimeState &state, const DeviceTable &work_table,
                                const std::vector<uint8_t> &encoded_nested_col,
                                std::vector<TenzzaColumnView> &work_views,
                                std::vector<TenzzaAggSpec> &eff_agg_specs,
                                std::vector<TenzzaAggExtSpec> &eff_ext_specs,
                                std::vector<LogicalType> &eff_out_agg_types,
                                std::vector<TenzzaDType> &eff_out_agg_dtypes,
                                std::vector<int32_t> &nested_agg_orig_col,
                                std::vector<DeviceColumn> &nested_row_id_holders,
                                bool &eff_batch_has_ext) {
    nested_agg_orig_col.assign(eff_agg_specs.size(), -1);
    for (size_t a = 0u; a < eff_agg_specs.size(); ++a) {
        const uint32_t vc = eff_agg_specs[a].value_col_idx;
        const int32_t op = eff_agg_specs[a].agg_op;
        if (vc < encoded_nested_col.size() && encoded_nested_col[vc] != 0u &&
            (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_FIRST ||
             op == TENZZA_AGG_OP_LAST || op == TENZZA_AGG_OP_ANY_VALUE ||
             op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
             op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL)) {
            nested_agg_orig_col[a] = static_cast<int32_t>(vc);
            eff_batch_has_ext = true;
        }
    }
    if (!eff_batch_has_ext) return;
    const size_t prev_sz = eff_ext_specs.size();
    if (prev_sz < eff_agg_specs.size()) {
        eff_ext_specs.resize(eff_agg_specs.size());
        for (size_t a = prev_sz; a < eff_ext_specs.size(); ++a) {
            std::memset(&eff_ext_specs[a], 0, sizeof(TenzzaAggExtSpec));
            eff_ext_specs[a].order_col_idx = std::numeric_limits<uint32_t>::max();
        }
    }
    DeviceColumn base_rid;
    for (size_t a = 0u; a < eff_agg_specs.size(); ++a) {
        if (nested_agg_orig_col[a] < 0) continue;
        if (base_rid.data.Empty() && work_table.row_count > 0ULL) {
            base_rid = BuildRowIdI32ColumnOnGpu(work_table.row_count, state.device_id);
        }
        const uint32_t orig_c = static_cast<uint32_t>(nested_agg_orig_col[a]);
        const DeviceColumn &orig_col = work_table.columns[orig_c];
        DeviceColumn rid_col = ShareColumn(base_rid);
        if (orig_col.has_nulls && !orig_col.valid_bits.Empty()) {
            rid_col.valid_bits = orig_col.valid_bits.Share(); rid_col.has_nulls = true;
        }
        const uint32_t rid_idx = static_cast<uint32_t>(work_views.size());
        nested_row_id_holders.push_back(std::move(rid_col));
        work_views.push_back(nested_row_id_holders.back().MakeView());
        if (eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MIN || eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MAX) {
            eff_ext_specs[a].order_col_idx = orig_c;
            eff_agg_specs[a].agg_op = (eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MIN)
                                          ? TENZZA_AGG_OP_ARG_MIN : TENZZA_AGG_OP_ARG_MAX;
        }
        eff_agg_specs[a].value_col_idx = rid_idx;
        eff_out_agg_types[a] = LogicalType::INTEGER;
        eff_out_agg_dtypes[a] = TENZZA_DTYPE_I32;
    }
}

uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows,
                                     uint64_t estimated_ndv, bool has_limit, uint32_t num_keys,
                                     uint32_t num_aggs, bool all_fixed_keys_and_aggs,
                                     uint64_t bytes_per_group, uint64_t default_cap,
                                     uint64_t initial_floor) {
    const uint64_t max_possible = std::max<uint64_t>(1ULL, eff_input_rows);
    uint64_t eff_floor = initial_floor;
    if (eff_input_rows >= 1000000ULL && num_keys > 0u && !has_limit && all_fixed_keys_and_aggs) {
        eff_floor = std::max<uint64_t>(eff_floor, std::min<uint64_t>(eff_input_rows, 16384ULL));
    }
    uint64_t free_vram = QueryLiveArbitratorHeadroomBytes(device_id);
    if (free_vram == plan::MemoryBoundedPolicy::kHeadroomUnknown) free_vram = 0ULL;
    if (free_vram == 0ULL) {
        TenzzaDeviceInfo di; std::memset(&di, 0, sizeof(di));
        if (NativeEngineBackend::QueryDeviceInfo(device_id, di) && di.total_vram_bytes > 0ULL) {
            free_vram = (di.total_vram_bytes * 60ULL) / 100ULL;
        }
    }
    const uint64_t vram_budget = (free_vram > 0ULL)
                                     ? std::min<uint64_t>(2684354560ULL, (free_vram * 15ULL) / 100ULL)
                                     : (256ULL << 20);
    const uint64_t safe_ceiling = std::min<uint64_t>(
        29360128ULL, std::max<uint64_t>(eff_floor, vram_budget / std::max<uint64_t>(16ULL, bytes_per_group)));
    const bool high_row_compact = all_fixed_keys_and_aggs && !has_limit && eff_input_rows >= 20000000ULL &&
                                  num_keys >= 1u && num_keys <= 2u && num_aggs >= 1u && num_aggs <= 2u;
    uint64_t target = default_cap;
    if (estimated_ndv > 0ULL) {
        const uint64_t um = std::numeric_limits<uint64_t>::max();
        uint64_t wh = max_possible;
        if (high_row_compact) wh = (estimated_ndv <= um / 4ULL) ? (estimated_ndv * 4ULL) : max_possible;
        else if (num_keys >= 2u || (all_fixed_keys_and_aggs && eff_input_rows >= 2000000ULL)) {
            wh = (estimated_ndv <= um / 2ULL) ? (estimated_ndv * 2ULL) : max_possible;
        } else {
            wh = (estimated_ndv <= (um / 3ULL) * 2ULL) ? (estimated_ndv + (estimated_ndv >> 1u)) : max_possible;
        }
        target = std::min<uint64_t>(wh, safe_ceiling);
        if (all_fixed_keys_and_aggs && !has_limit && eff_input_rows >= 2000000ULL && estimated_ndv >= 131072ULL) {
            target = std::max<uint64_t>(target, std::min<uint64_t>(eff_input_rows, std::min<uint64_t>(default_cap, safe_ceiling)));
        }
    } else if (high_row_compact) {
        target = std::min<uint64_t>(safe_ceiling, std::max<uint64_t>(default_cap, 20971520ULL));
    } else {
        target = std::min<uint64_t>(default_cap, safe_ceiling);
    }
    return std::max<uint64_t>(eff_floor, std::min<uint64_t>(max_possible, target));
}

void RunGroupedAggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table,
                            const std::vector<TenzzaAggKeySpec> &key_specs,
                            const std::vector<TenzzaAggSpec> &agg_specs,
                            const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TenzzaDType> &out_agg_dtypes,
                            const std::vector<uint64_t> &out_agg_varchar_caps,
                            int32_t variant_hint, bool materialize_keys,
                            const GroupedAggExecOptions *opts_or_null,
                            DeviceBuffer &d_rep_row_ids_out,
                            std::vector<DeviceColumn> &out_key_cols,
                            std::vector<DeviceColumn> &out_agg_cols,
                            TenzzaAggResultDesc &final_res,
                            const TenzzaAggFusedExprInput *fused_expr_or_null,
                            const std::vector<LogicalType> *fused_key_types_or_null,
                            const std::vector<TenzzaDType> *fused_key_dtypes_or_null,
                            bool *unsupported_out) {
    if (unsupported_out) *unsupported_out = false;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (fused_expr_or_null && !api.HasGroupedAggFused()) throw NotImplementedException("Native GPU agg_eval_fused symbol unavailable");
    if (!fused_expr_or_null && !api.HasGroupedAgg()) throw NotImplementedException("Native GPU grouped_agg_v2 symbol unavailable");

    const bool is_tier1 = agg_sink_detail::IsAggTier1Base(state);
    const GroupedAggExecOptions default_opts;
    const GroupedAggExecOptions &opts = opts_or_null ? *opts_or_null : default_opts;

    std::vector<DeviceColumn> mat_holders, nested_rid_holders;
    std::vector<uint8_t> encoded_nested_col;
    std::vector<const DeviceColumn *> eff_cols;
    std::vector<TenzzaColumnView> work_views;
    agg_sink_detail::PrepareWorkTableViews(state, work_table, agg_specs, nullptr, true,
                                           fused_expr_or_null != nullptr, false, mat_holders,
                                           encoded_nested_col, eff_cols, work_views);
    bool has_transient_dict_key = false;
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        if (eff_cols[c] != nullptr && eff_cols[c]->IsTransientDict()) { has_transient_dict_key = true; break; }
    }

    std::vector<TenzzaAggSpec> eff_agg_specs = agg_specs;
    std::vector<TenzzaAggExtSpec> nested_ext_specs;
    std::vector<LogicalType> eff_out_agg_types = out_agg_types;
    std::vector<TenzzaDType> eff_out_agg_dtypes = out_agg_dtypes;
    std::vector<int32_t> nested_agg_orig_col;
    bool use_nested_ext_agg = false;
    PrepareNestedExtAggRewrite(state, work_table, encoded_nested_col, work_views, eff_agg_specs,
                               nested_ext_specs, eff_out_agg_types, eff_out_agg_dtypes,
                               nested_agg_orig_col, nested_rid_holders, use_nested_ext_agg);
    if (use_nested_ext_agg) {
        if (fused_expr_or_null || !api.HasGroupedAggExt()) {
            throw NotImplementedException("Nested MIN/MAX requires extended GPU aggregation API");
        }
        for (size_t i = 0u; i < nested_rid_holders.size(); ++i) eff_cols.push_back(&nested_rid_holders[i]);
    }

    // Under Tier1Base, route ungrouped aggregates through general A4_GLOBAL_HASH via 1-value INT32 key.
    const bool use_dummy_a4 = is_tier1 && key_specs.empty() && work_table.row_count > 0ULL && !fused_expr_or_null && state.forced_variant != "agg.u4_ungrouped";
    DeviceColumn dummy_key_col;
    std::vector<TenzzaAggKeySpec> eff_key_specs = key_specs;
    if (use_dummy_a4) {
        dummy_key_col = MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, work_table.row_count, state.device_id);
        TenzzaAggKeySpec dks; std::memset(&dks, 0, sizeof(dks));
        dks.col_idx = static_cast<uint32_t>(work_views.size());
        work_views.push_back(dummy_key_col.MakeView()); eff_cols.push_back(&dummy_key_col);
        eff_key_specs.push_back(dks);
    }

    TenzzaTableDesc work_desc; std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = work_views.empty() ? nullptr : &work_views[0];

    int32_t eff_vhint = variant_hint;
    if (use_dummy_a4) eff_vhint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    else if (eff_key_specs.empty()) {
        if (eff_vhint != TENZZA_AGG_VARIANT_AUTO && eff_vhint != TENZZA_AGG_VARIANT_A0_TREE_RLE) eff_vhint = TENZZA_AGG_VARIANT_AUTO;
    } else if (is_tier1 && eff_vhint != TENZZA_AGG_VARIANT_A4_GLOBAL_HASH && eff_vhint != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) {
        const bool p5 = (opts.estimated_ndv >= 2000000ULL) || (opts.estimated_ndv == 0ULL && work_table.row_count >= 8000000ULL);
        eff_vhint = p5 ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    }
    const bool eff_has_limit = opts.has_limit && !is_tier1;

    TenzzaAggPlanDesc plan; std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = eff_vhint;
    plan.num_keys = static_cast<uint32_t>(eff_key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.has_limit = eff_has_limit ? 1u : 0u;
    plan.limit_k = eff_has_limit ? opts.limit_k : 0ULL;
    plan.offset_m = eff_has_limit ? opts.offset_m : 0ULL;
    plan.order_by_agg_idx = eff_has_limit ? opts.order_by_agg_idx : std::numeric_limits<uint32_t>::max();
    plan.order_desc = (eff_has_limit && opts.order_desc) ? 1u : 0u;
    plan._pad[0] = eff_has_limit ? opts.sec_tiebreak_flags : 0u;
    plan._pad[1] = eff_has_limit ? opts.sec_tiebreak_key_idx : 0u;
    plan.d_global_filter_bitmask_or_null = work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
    plan.keys = eff_key_specs.empty() ? nullptr : &eff_key_specs[0];
    plan.aggs = eff_agg_specs.empty() ? nullptr : &eff_agg_specs[0];

    const uint64_t eff_rows = EffectiveTableRowsFast(work_table);
    const uint64_t max_groups = (plan.num_keys == 0u || use_dummy_a4) ? 1ULL : std::max<uint64_t>(1ULL, eff_rows);
    const bool limit_bounds_output =
        eff_has_limit && opts.limit_k > 0ULL &&
        (eff_vhint == TENZZA_AGG_VARIANT_AUTO || eff_vhint == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK ||
         eff_vhint == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT);

    bool need_rep = false;
    uint64_t out_bpg = 0ULL;
    uint64_t cap_groups = agg_sink_detail::ComputeInitialAggGroupCap(
        state.device_id, eff_rows, opts.estimated_ndv, eff_has_limit, opts.limit_k, use_dummy_a4,
        materialize_keys, false, eff_key_specs, key_specs, encoded_nested_col, eff_cols,
        eff_out_agg_dtypes, fused_expr_or_null, fused_key_dtypes_or_null, 64ULL, true, need_rep, out_bpg,
        limit_bounds_output);
    if (plan.num_keys > 0u && !use_dummy_a4 && eff_rows >= 262144ULL && plan.partition_bits == 0u) {
        const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
        if (hw.unified_memory || hw.l2_cache_bytes <= (32ULL << 20)) {
            const uint64_t eg = (opts.estimated_ndv > 0ULL) ? opts.estimated_ndv : cap_groups;
            const uint32_t sb = static_cast<uint32_t>(std::max<uint64_t>(24ULL, out_bpg + 16ULL));
            if (ShouldUseL2RadixAgg(hw, eg, sb)) plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, eg, sb, 4u, 8u);
        }
    }

    uint64_t varchar_out_boost = 1ULL;
    bool saw_out_v = false;
    for (int attempt = 0; attempt < 24; ++attempt) {
        plan.ndv_hint = (attempt > 0) ? cap_groups
                                      : ((opts.estimated_ndv > 0ULL) ? std::min<uint64_t>(max_groups, opts.estimated_ndv) : 0ULL);
        if (need_rep) d_rep_row_ids_out.Allocate(cap_groups * sizeof(uint32_t), state.device_id);
        else d_rep_row_ids_out.Reset();

        std::vector<TenzzaColumnView> okv, oav;
        bool any_out_v = false; uint64_t max_vcap = 0ULL;
        agg_sink_detail::AllocateAggOutputCols(state.device_id, cap_groups, varchar_out_boost, materialize_keys,
                                               eff_key_specs, eff_agg_specs, eff_cols, eff_out_agg_types,
                                               eff_out_agg_dtypes, out_agg_varchar_caps, fused_expr_or_null,
                                               fused_key_types_or_null, fused_key_dtypes_or_null, out_key_cols, okv,
                                               out_agg_cols, oav, any_out_v, max_vcap);
        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.d_rep_row_ids_out = need_rep ? d_rep_row_ids_out.As<uint32_t>() : nullptr;
        final_res.out_key_cols = okv.empty() ? nullptr : &okv[0];
        final_res.out_agg_cols = oav.empty() ? nullptr : &oav[0];

        const int32_t rc =
            use_nested_ext_agg ? api.agg_eval_ext(&work_desc, &plan, &nested_ext_specs[0], &final_res, state.device_id)
                               : (fused_expr_or_null
                                      ? api.agg_eval_fused(&work_desc, &plan, fused_expr_or_null, &final_res, state.device_id)
                                      : api.agg_eval(&work_desc, &plan, &final_res, state.device_id));
        if (any_out_v) saw_out_v = true;
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            agg_sink_detail::HandleAggBufferTooSmall(final_res.out_num_groups, max_groups, any_out_v,
                                                     max_vcap, true, cap_groups, varchar_out_boost,
                                                     limit_bounds_output);
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && has_transient_dict_key) {
            for (size_t c = 0u; c < work_table.columns.size(); ++c) {
                if (eff_cols[c] != nullptr && eff_cols[c]->IsTransientDict()) {
                    mat_holders[c] = MaterializeTransientDictToFlatOnGpu(*eff_cols[c], state.device_id);
                    eff_cols[c] = &mat_holders[c];
                    work_views[c] = mat_holders[c].MakeView();
                }
            }
            has_transient_dict_key = false;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && plan.variant_hint == TENZZA_AGG_VARIANT_L2_RADIX &&
            state.forced_variant.empty()) {
            plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && unsupported_out) { *unsupported_out = true; return; }
        if (rc != TENZZA_AGG_OK) ThrowOnAggStatus(rc);

        const uint64_t out_n = final_res.out_num_groups;
        auto finalize_agg_cols = [&]() {
            for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
                out_agg_cols[a].row_count = out_n; out_agg_cols[a].byte_count = oav[a].byte_count;
                out_agg_cols[a].has_nulls = (oav[a].has_nulls != 0u);
                if (use_nested_ext_agg && a < nested_agg_orig_col.size() && nested_agg_orig_col[a] >= 0) {
                    out_agg_cols[a] = GatherNestedAggWinnerOnGpu(
                        state, work_table.columns[static_cast<uint32_t>(nested_agg_orig_col[a])],
                        out_agg_cols[a], out_n);
                } else if (out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) {
                    EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
                }
            }
        };
        if (use_dummy_a4) {
            out_key_cols.clear();
            if (out_n == 0ULL) {
                final_res.out_num_groups = 1ULL;
                for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
                    const int32_t op = eff_agg_specs[a].agg_op;
                    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT || op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                        out_agg_cols[a] = MakeConstantColumnOnGpu(Value::BIGINT(0), eff_out_agg_types[a], 1ULL, state.device_id);
                    } else if (IsNativeNestedDType(out_agg_dtypes[a])) {
                        out_agg_cols[a] = MakeAllNullNativeNestedColumnOnGpu(out_agg_types[a], 1ULL, state.device_id);
                    } else {
                        out_agg_cols[a] = MakeAllNullColumnOnGpu(out_agg_types[a], 1ULL, state.device_id);
                    }
                }
            } else {
                finalize_agg_cols();
            }
            if (state.profiler) state.profiler->RecordNdvOnActiveNode(1ULL, 1ULL);
            state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
            state.RecordKernelLaunch(1ULL);
            return;
        }
        for (size_t k = 0u; k < out_key_cols.size(); ++k) {
            if (k < key_specs.size() && key_specs[k].col_idx < encoded_nested_col.size() &&
                encoded_nested_col[key_specs[k].col_idx] != 0u) {
                out_key_cols[k] = GatherColumn(work_table.columns[key_specs[k].col_idx],
                                               d_rep_row_ids_out.As<int32_t>(), out_n, false, state.device_id);
            } else {
                out_key_cols[k].row_count = out_n; out_key_cols[k].byte_count = okv[k].byte_count;
                out_key_cols[k].has_nulls = (okv[k].has_nulls != 0u);
                if (out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(out_key_cols[k], state.device_id);
            }
        }
        finalize_agg_cols();
        if (state.profiler) state.profiler->RecordNdvOnActiveNode(opts.estimated_ndv, out_n);
        if (final_res.spill_triggered != 0u) state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        if (is_tier1 && key_specs.empty() && state.forced_variant != "agg.u4_ungrouped") state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
        else agg_sink_detail::RecordExecutedAggVariantCode(state, final_res.executed_variant);
        state.RecordKernelLaunch(1ULL);
        return;
    }
    if (saw_out_v) {
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded maximum resize attempts");
    }
    throw InternalException("Grouped aggregation exceeded maximum buffer resize attempts");
}

bool CollectExprRefsRecursive(const Expression &expr, std::unordered_set<uint64_t> &bindings_out,
                              std::unordered_set<idx_t> &ref_indices_out, bool &has_outer_or_bad_ref) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) { has_outer_or_bad_ref = true; return false; }
        bindings_out.insert(PackBindingKey(cr.binding)); return true;
    }
    if (cls == ExpressionClass::BOUND_REF) { ref_indices_out.insert(expr.Cast<BoundReferenceExpression>().index); return true; }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_DEFAULT) { has_outer_or_bad_ref = true; return false; }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        if (ok && !CollectExprRefsRecursive(ch, bindings_out, ref_indices_out, has_outer_or_bad_ref)) ok = false;
    });
    return ok;
}

bool RemapBoundRefsInPlace(Expression &expr, const std::unordered_map<idx_t, idx_t> &ref_remap) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        auto &br = expr.Cast<BoundReferenceExpression>();
        auto it = ref_remap.find(br.index);
        if (it == ref_remap.end()) return false;
        br.index = it->second; return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](Expression &ch) {
        if (ok && !RemapBoundRefsInPlace(ch, ref_remap)) ok = false;
    });
    return ok;
}

bool IsTableFilterGpuExprSafe(const TableFilter &tf, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND || tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const auto &ch = (tf.filter_type == TableFilterType::CONJUNCTION_OR)
                             ? tf.Cast<ConjunctionOrFilter>().child_filters : tf.Cast<ConjunctionAndFilter>().child_filters;
        for (size_t i = 0u; i < ch.size(); ++i) if (ch[i] && !IsTableFilterGpuExprSafe(*ch[i], depth + 1)) return false;
        return true;
    }
    switch (tf.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: case TableFilterType::IS_NULL: case TableFilterType::IS_NOT_NULL:
    case TableFilterType::IN_FILTER: case TableFilterType::EXPRESSION_FILTER:
    case TableFilterType::OPTIONAL_FILTER: case TableFilterType::DYNAMIC_FILTER: return true;
    default: return false;
    }
}

bool IsTableFilterNoOpOptional(const TableFilter &tf, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER || tf.filter_type == TableFilterType::DYNAMIC_FILTER) return true;
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND || tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const bool is_or = (tf.filter_type == TableFilterType::CONJUNCTION_OR);
        const auto &ch = is_or ? tf.Cast<ConjunctionOrFilter>().child_filters : tf.Cast<ConjunctionAndFilter>().child_filters;
        for (size_t i = 0u; i < ch.size(); ++i) {
            if (!ch[i]) continue;
            const bool noop = IsTableFilterNoOpOptional(*ch[i], depth + 1);
            if (is_or && noop) return true;
            if (!is_or && !noop) return false;
        }
        return !is_or;
    }
    return false;
}

unique_ptr<Expression> TableFilterToGpuExpression(const TableFilter &tf, const Expression &col_ref,
                                                  int depth, bool &is_noop_out) {
    is_noop_out = false;
    if (depth > 8) return nullptr;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER || tf.filter_type == TableFilterType::DYNAMIC_FILTER) {
        is_noop_out = true; return nullptr;
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND || tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const bool is_or = (tf.filter_type == TableFilterType::CONJUNCTION_OR);
        const auto &ch = is_or ? tf.Cast<ConjunctionOrFilter>().child_filters
                               : tf.Cast<ConjunctionAndFilter>().child_filters;
        if (is_or && ch.empty()) return tf.ToExpression(col_ref);
        vector<unique_ptr<Expression>> kept; kept.reserve(ch.size());
        for (size_t i = 0u; i < ch.size(); ++i) {
            if (!ch[i]) continue;
            bool cnoop = false;
            unique_ptr<Expression> ce = TableFilterToGpuExpression(*ch[i], col_ref, depth + 1, cnoop);
            if (cnoop) { if (is_or) { is_noop_out = true; return nullptr; } continue; }
            if (!ce) return nullptr;
            kept.push_back(std::move(ce));
        }
        if (kept.empty()) { if (is_or) return tf.ToExpression(col_ref); is_noop_out = true; return nullptr; }
        if (kept.size() == 1u) return std::move(kept[0]);
        auto out = make_uniq<BoundConjunctionExpression>(is_or ? ExpressionType::CONJUNCTION_OR : ExpressionType::CONJUNCTION_AND);
        out->children = std::move(kept);
        return unique_ptr<Expression>(std::move(out));
    }
    return tf.ToExpression(col_ref);
}

void FlattenConjunctionAndExprs(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) FlattenConjunctionAndExprs(*conj.children[i], out);
        }
        return;
    }
    out.push_back(&expr);
}

void FlattenAndExprsForPrune(const Expression &expr, std::vector<const Expression *> &out) {
    FlattenConjunctionAndExprs(expr, out);
}

const Expression *UnwrapStrictColArg(const Expression &expr) {
    const Expression *cur = &expr;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        cur = cur->Cast<BoundCastExpression>().child.get();
    }
    if (cur && (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
                cur->GetExpressionClass() == ExpressionClass::BOUND_REF)) return cur;
    return nullptr;
}

void PruneRedundantIsNotNullPreds(vector<unique_ptr<Expression>> &preds_io,
                                  const std::unordered_map<uint64_t, uint64_t> &bind_to_key,
                                  const std::vector<uint64_t> &slot_to_key,
                                  const std::unordered_set<uint64_t> &all_valid_keys) {
    if (preds_io.empty()) return;
    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < preds_io.size(); ++i) if (preds_io[i]) FlattenConjunctionAndExprs(*preds_io[i], flat);
    if (flat.empty()) return;
    bool any_inn = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*flat[i]);
        if (flat[i]->IsVolatile() || flat[i]->HasSubquery() || ExprContainsErrorFunction(*flat[i])) return;
        if (flat[i]->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            flat[i]->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) any_inn = true;
    }
    if (!any_inn) return;

    std::unordered_set<uint64_t> strict_keys, kept_inn;
    for (size_t i = 0u; i < flat.size(); ++i) {
        if (flat[i]->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            flat[i]->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) continue;
        CollectStrictNullRejectingColKeys(*flat[i], bind_to_key, slot_to_key, strict_keys, true);
    }
    std::vector<const Expression *> kept;
    bool pruned = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            const auto &op = e->Cast<BoundOperatorExpression>();
            const Expression *base = (op.children.size() == 1u && op.children[0]) ? UnwrapStrictColArg(*op.children[0]) : nullptr;
            uint64_t key = 0ULL;
            if (base && TryResolveDirectColKey(*base, bind_to_key, slot_to_key, key)) {
                if (strict_keys.count(key) || all_valid_keys.count(key) || kept_inn.count(key)) { pruned = true; continue; }
                kept_inn.insert(key);
            }
        }
        kept.push_back(e);
    }
    if (!pruned) return;
    vector<unique_ptr<Expression>> rebuilt; rebuilt.reserve(kept.size());
    for (size_t i = 0u; i < kept.size(); ++i) rebuilt.push_back(kept[i]->Copy());
    preds_io = std::move(rebuilt);
}

ExpressionType FlipGpuComparisonType(ExpressionType et) {
    switch (et) {
    case ExpressionType::COMPARE_LESSTHAN: return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN: return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default: return et;
    }
}

void RecordEmptyGroupedAggVariant(ExecRuntimeState &state, const GroupedAggExecOptions *override_opts) {
    if (!state.forced_variant.empty()) return;
    if (agg_sink_detail::IsAggTier1Base(state)) { state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan"); return; }
    if (override_opts && override_opts->has_limit && override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
        state.RecordVariant("agg.a7_bloom_topk", "grouped_agg_bloom_topk");
    } else if (override_opts && override_opts->has_limit) {
        state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
    } else {
        state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
    }
}

} // namespace ops_detail

DeviceTable DeduplicateTableOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const std::vector<idx_t> &key_col_indices) {
    auto make_empty = [&]() -> DeviceTable {
        vector<LogicalType> ts; ts.reserve(input.columns.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) ts.push_back(input.columns[c].logical_type);
        return MakeEmptyTableFromSchema(ts, input.bindings, state.device_id);
    };
    if (input.row_count == 0ULL) return make_empty();
    if (key_col_indices.empty()) {
        if (input.has_filter_bitmask) {
            DeviceBuffer d_ids(input.row_count * sizeof(uint32_t), state.device_id);
            uint64_t surv = 0ULL;
            CheckPrimStatus(GetPrimitivesApi().select_nonzero(
                                nullptr, input.filter_bitmask.As<uint64_t>(), input.row_count,
                                d_ids.As<uint32_t>(), &surv, state.device_id),
                            "DeduplicateTableOnGpu:empty_keys_select_nonzero");
            state.RecordKernelLaunch(1ULL);
            return (surv == 0ULL) ? make_empty() : GatherTable(input, d_ids.As<int32_t>(), 1ULL, false, state.device_id);
        }
        return SliceTable(input, 0ULL, 1ULL, state.device_id);
    }
    DeviceTable keys; keys.row_count = input.row_count; keys.device_id = state.device_id;
    ShareFilterBitmaskMeta(input, keys);
    for (size_t i = 0u; i < key_col_indices.size(); ++i) {
        const idx_t idx = key_col_indices[i];
        if (idx >= input.columns.size()) throw InternalException("Invalid DISTINCT input");
        CheckNonBinaryCollationInTypeOrThrow(input.columns[idx].logical_type);
        keys.columns.push_back(MakeTemporalComparisonKey(state, input.columns[idx]));
    }
    if (keys.columns.size() > TENZZA_AGG_MAX_KEYS) {
        DeviceColumn rank = AssignCompositeGroupIdsHash(state, keys.columns);
        keys.columns.clear(); keys.columns.push_back(std::move(rank));
    }
    std::vector<TenzzaAggKeySpec> ks(keys.columns.size());
    for (size_t i = 0u; i < ks.size(); ++i) ks[i].col_idx = static_cast<uint32_t>(i);
    std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec));
    as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> at(1u, LogicalType::BIGINT);
    std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64);
    std::vector<uint64_t> av(1u, 0ULL);
    DeviceBuffer d_rep; std::vector<DeviceColumn> okc, oac; TenzzaAggResultDesc rd;
    RunGroupedAggWithRetry(state, keys, ks, as, at, ad, av, TENZZA_AGG_VARIANT_AUTO, false,
                           nullptr, d_rep, okc, oac, rd);
    return GatherTable(input, d_rep.As<int32_t>(), rd.out_num_groups, false, state.device_id);
}

namespace ops_detail {

DeviceTable ApplyProjectionOnTable(ExecRuntimeState &state, const ExecNode &proj_node,
                                   const DeviceTable &input) {
    if (IsHostBackedTable(input)) {
        shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
        if (in_coll) {
            auto out_coll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, proj_node.output_types);
            if (TryExecuteHostProjectionOnCollection(state, proj_node, *in_coll, input.bindings, *out_coll)) {
                return MakeHostBackedTable(state, out_coll, proj_node.output_bindings);
            }
        }
    }
    DeviceTable out; out.row_count = input.row_count; out.device_id = state.device_id;
    out.bindings = proj_node.output_bindings;
    ShareFilterBitmaskMeta(input, out);
    out.columns.reserve(proj_node.expressions.size());
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
    for (size_t i = 0u; i < proj_node.expressions.size(); ++i) {
        const Expression &e = *proj_node.expressions[i];
        size_t slot = 0u;
        if (fused_stage_op::ResolveBoundColSlot(input, e, slot) &&
            input.columns[slot].logical_type == e.return_type) {
            CheckNonBinaryCollationOrThrow(e);
            DeviceColumn sh = ShareColumn(input.columns[slot]); sh.logical_type = e.return_type;
            out.columns.push_back(std::move(sh));
            continue;
        }
        const bool cse_ok = IsExprEligibleForCse(e);
        auto cit = cse_ok ? cse.find(&e) : cse.end();
        if (cit != cse.end()) { out.columns.push_back(ShareColumn(out.columns[cit->second])); continue; }
        const size_t oi = out.columns.size();
        out.columns.push_back(EvaluateExprOnGpu(state, input, e, ExprLoweringSite::PROJECTION));
        if (cse_ok) cse[&e] = oi;
    }
    return out;
}

bool TryRunL2RadixBitmaskAggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table,
                                      const std::vector<TenzzaAggKeySpec> &key_specs,
                                      const std::vector<TenzzaAggSpec> &agg_specs,
                                      const std::vector<LogicalType> &out_agg_types,
                                      const std::vector<TenzzaDType> &out_agg_dtypes,
                                      const std::vector<uint64_t> &out_agg_varchar_caps,
                                      const std::vector<TenzzaBitmaskDistinctHint> &hints,
                                      const GroupedAggExecOptions &opts,
                                      DeviceBuffer &d_rep_row_ids_out,
                                      std::vector<DeviceColumn> &out_key_cols,
                                      std::vector<DeviceColumn> &out_agg_cols,
                                      TenzzaAggResultDesc &final_res) {
    if (agg_sink_detail::IsAggTier1Base(state) || hints.empty() || work_table.columns.empty() ||
        key_specs.size() > TENZZA_AGG_MAX_KEYS || agg_specs.empty() || agg_specs.size() > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggL2RadixBitmask()) return false;

    std::vector<DeviceColumn> mat_holders; std::vector<uint8_t> enc;
    std::vector<const DeviceColumn *> eff_cols; std::vector<TenzzaColumnView> work_views;
    if (!agg_sink_detail::PrepareWorkTableViews(state, work_table, agg_specs, nullptr, false, false,
                                                false, mat_holders, enc, eff_cols, work_views)) {
        return false;
    }
    TenzzaTableDesc wd; std::memset(&wd, 0, sizeof(wd));
    wd.num_cols = static_cast<uint32_t>(work_views.size()); wd.row_count = work_table.row_count; wd.cols = &work_views[0];
    TenzzaAggPlanDesc plan; std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.d_global_filter_bitmask_or_null = work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0]; plan.aggs = &agg_specs[0];

    const uint64_t eff_rows = EffectiveTableRowsFast(work_table);
    const uint64_t max_g = (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_rows);
    bool dummy_rep = false; uint64_t dummy_bpg = 0ULL;
    uint64_t cap_groups = agg_sink_detail::ComputeInitialAggGroupCap(
        state.device_id, eff_rows, opts.estimated_ndv, false, 0ULL, false, true, false,
        key_specs, key_specs, enc, eff_cols, out_agg_dtypes, nullptr, nullptr, 64ULL, false,
        dummy_rep, dummy_bpg);
    uint64_t vboost = 1ULL;
    d_rep_row_ids_out.Reset();
    for (int attempt = 0; attempt < 16; ++attempt) {
        plan.ndv_hint = (attempt > 0) ? cap_groups : ((opts.estimated_ndv > 0ULL) ? std::min<uint64_t>(max_g, opts.estimated_ndv) : 0ULL);
        std::vector<TenzzaColumnView> okv, oav;
        bool any_v = false; uint64_t max_vc = 0ULL;
        agg_sink_detail::AllocateAggOutputCols(
            state.device_id, cap_groups, vboost, true, key_specs, agg_specs, eff_cols, out_agg_types,
            out_agg_dtypes, out_agg_varchar_caps, nullptr, nullptr, nullptr, out_key_cols, okv,
            out_agg_cols, oav, any_v, max_vc);
        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.out_key_cols = okv.empty() ? nullptr : &okv[0];
        final_res.out_agg_cols = &oav[0];
        const int32_t rc = api.agg_l2_radix_bitmask_eval(
            &wd, &plan, &hints[0], static_cast<uint32_t>(hints.size()), &final_res, state.device_id);
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED) { out_key_cols.clear(); out_agg_cols.clear(); return false; }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            if (!agg_sink_detail::HandleAggBufferTooSmall(final_res.out_num_groups, max_g, any_v, max_vc, false, cap_groups, vboost)) return false;
            continue;
        }
        if (rc != TENZZA_AGG_OK) ThrowOnAggStatus(rc);
        agg_sink_detail::FinalizeOutColsBasic(out_key_cols, okv, final_res.out_num_groups, state.device_id);
        agg_sink_detail::FinalizeOutColsBasic(out_agg_cols, oav, final_res.out_num_groups, state.device_id);
        if (state.profiler) state.profiler->RecordNdvOnActiveNode(opts.estimated_ndv, final_res.out_num_groups);
        const int32_t ev = (final_res.executed_variant != TENZZA_AGG_VARIANT_AUTO)
                               ? final_res.executed_variant : static_cast<int32_t>(TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT);
        agg_sink_detail::RecordExecutedAggVariantCode(state, ev);
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    return false;
}

bool TryPackShortStringKey128OnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const uint64_t *d_filter_bits_or_null,
                                   DeviceColumn &out_hi_col, DeviceColumn &out_lo_col) {
    if (agg_sink_detail::IsAggTier1Base(state) || str_col.dtype != TENZZA_DTYPE_VARCHAR ||
        str_col.row_count == 0ULL || str_col.IsIndexedStoreRef() || str_col.IsTransientDict()) return false;
    const TenzzaStringPackShortKey128AccessorFn pack_fn = GetStringPackShortKey128Fn();
    if (!pack_fn) return false;
    CheckNonBinaryCollationInTypeOrThrow(str_col.logical_type);
    if (!d_filter_bits_or_null && !str_col.IsStoreRef() && str_col.byte_count > str_col.row_count * 15ULL) return false;
    DeviceColumn hi = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, str_col.row_count, 0ULL, false, state.device_id);
    DeviceColumn lo = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, str_col.row_count, 0ULL, false, state.device_id);
    const TenzzaColumnView sv = str_col.MakeView();
    uint8_t all_short = 0u;
    if (pack_fn(&sv, d_filter_bits_or_null, hi.data.As<uint64_t>(), lo.data.As<uint64_t>(),
                &all_short, state.device_id) != TENZZA_OK || all_short == 0u) return false;
    hi.has_nulls = lo.has_nulls = false;
    state.RecordVariant("str.short_key128", "string_short_key128");
    state.RecordKernelLaunch(1ULL);
    out_hi_col = std::move(hi); out_lo_col = std::move(lo);
    return true;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
