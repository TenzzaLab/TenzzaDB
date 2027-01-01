// SPDX-License-Identifier: Apache-2.0
// Partition mask and precomputed window scratch-bound changes are licensed under LicenseRef-MITNAR-1.0.
// Hash-partitioned memory-bounded GPU WINDOW execution (and QUALIFY filter-in-partition)
// driven via `AqeReason::LiveVramHeadroom` and explicit `partition_depth` (ZERO TLS / statics).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO SC-07/SC-08 hits.
#pragma once

#include "../../../engine/common/semantics/partition_mask.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "abi/window_mapped_spill.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "tenzza_sort_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

struct ScopedSuppressDagCseGuard {
    ExecRuntimeState &st;
    DagCteCache *prev;
    explicit ScopedSuppressDagCseGuard(ExecRuntimeState &s) : st(s), prev(s.dag_cte_cache) { st.dag_cte_cache = nullptr; }
    ~ScopedSuppressDagCseGuard() { st.dag_cte_cache = prev; }
    ScopedSuppressDagCseGuard(const ScopedSuppressDagCseGuard &) = delete;
    ScopedSuppressDagCseGuard &operator=(const ScopedSuppressDagCseGuard &) = delete;
};

struct ScopedStoreRefPinGuard {
    std::vector<std::pair<uint64_t, uint32_t>> pinned_cols;
    const TenzzaColumnStoreAPI *api;
    ScopedStoreRefPinGuard(const DeviceTable &tbl, const std::vector<uint8_t> *u = nullptr) : api(nullptr) { PinUsed(tbl, u); }
    ScopedStoreRefPinGuard(const DeviceTable &tbl, const std::vector<uint8_t> &u) : api(nullptr) { PinUsed(tbl, &u); }
    ~ScopedStoreRefPinGuard() {
        if (!api || !api->set_table_pinned) return;
        for (size_t i = pinned_cols.size(); i > 0u; --i) { const uint32_t cid = pinned_cols[i - 1u].second; (void)api->set_table_pinned(pinned_cols[i - 1u].first, &cid, 1u, -2, nullptr); }
    }
    ScopedStoreRefPinGuard(const ScopedStoreRefPinGuard &) = delete;
    ScopedStoreRefPinGuard &operator=(const ScopedStoreRefPinGuard &) = delete;
private:
    void PinUsed(const DeviceTable &tbl, const std::vector<uint8_t> *u) {
#ifdef TENZZA_PACKED_VARCHAR_130
        api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (!api || !api->set_table_pinned) { api = nullptr; return; }
        pinned_cols.reserve(tbl.columns.size());
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            const bool pinnable = tbl.columns[c].IsGpuColumnStoreRef() ||
                                  (tbl.columns[c].IsTransientDict() && tbl.columns[c].ref_table_hash != 0ULL);
            if ((u && c < u->size() && !(*u)[c]) || !pinnable) continue;
            const uint32_t cid = tbl.columns[c].ref_col_idx;
            const std::pair<uint64_t, uint32_t> key(tbl.columns[c].ref_table_hash, cid);
            if (std::find(pinned_cols.begin(), pinned_cols.end(), key) != pinned_cols.end()) continue;
            if (api->set_table_pinned(key.first, &cid, 1u, 2, nullptr) == 1) pinned_cols.push_back(key);
        }
#else
        (void)tbl; (void)u;
#endif
    }
};

inline bool ExprTouchesVarcharWin(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        if (!found && ExprTouchesVarcharWin(ch)) found = true;
    });
    return found;
}

struct WindowScratchBounds {
    uint64_t candidate_bytes;
    uint64_t sort_bytes;

    WindowScratchBounds() : candidate_bytes(0ULL), sort_bytes(0ULL) {}
};

inline bool IsWinHashFastPartKeyLive(const WindowExprScratchFacts &facts, const DeviceTable *in_opt) {
    switch (facts.hash_part_key_role) {
    case WindowHashPartKeyRole::FIXED_FAST:
        return true;
    case WindowHashPartKeyRole::SINGLE_VARCHAR_COL_REF: {
        if (!in_opt) return false;
        idx_t sl = in_opt->columns.size();
        if (!in_opt->FindColumnByBinding(facts.hash_part_varchar_binding, sl) || sl >= in_opt->columns.size()) {
            return false;
        }
        const auto &c = in_opt->columns[sl];
        return (c.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) &&
               (c.IsDirectStoreRef() || c.CanUseIndexedFlexStr());
    }
    case WindowHashPartKeyRole::SINGLE_VARCHAR_BOUND_REF: {
        if (!in_opt || facts.hash_part_varchar_ref_idx >= in_opt->columns.size()) return false;
        const auto &c = in_opt->columns[facts.hash_part_varchar_ref_idx];
        return (c.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) &&
               (c.IsDirectStoreRef() || c.CanUseIndexedFlexStr());
    }
    case WindowHashPartKeyRole::NONE:
    default:
        return false;
    }
}

inline DeviceTable GatherPartitionSliceTableOnGpu(const DeviceTable &in, const std::vector<uint8_t> &used,
                                                  const int32_t *d_rids, uint64_t pn, int32_t dev) {
    DeviceTable sl; sl.row_count = pn; sl.device_id = dev; sl.bindings = in.bindings; sl.columns.reserve(in.columns.size());
    for (size_t c = 0u; c < in.columns.size(); ++c)
        sl.columns.push_back(used[c] ? GatherColumn(in.columns[c], d_rids, pn, false, dev)
                                     : AllocateDeviceColumn(in.columns[c].logical_type, in.columns[c].dtype, 0ULL, 0ULL, false, dev));
    return sl;
}

inline WindowScratchBounds ComputeWindowScratchBounds(const ExecNode &node, const DeviceTable *input_opt,
                                                      const std::vector<uint8_t> *win_needed_or_null,
                                                      uint64_t row_count, bool is_qualify_top1 = false,
                                                      bool is_tier1 = false) {
    const WindowLoweringDesc &wl = node.window_lowering;
    if (!wl.has_scratch_facts || wl.expr_scratch_facts.size() != node.expressions.size()) {
        throw InternalException(
            std::string(OwnerTag(OwnerComponent::PlannerLower)) +
            " WINDOW node missing precomputed WindowExprScratchFacts");
    }
    bool any_vkey = false, any_vval = false, any_heavy = false, any_i128 = false;
    bool all_unord_fast = true;
    size_t active_wins = 0u;
    const WindowExprScratchFacts *first_facts = nullptr;

    for (size_t w = 0u; w < wl.expr_scratch_facts.size(); ++w) {
        if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) continue;
        const WindowExprScratchFacts &f = wl.expr_scratch_facts[w];
        if (!f.valid_window) continue;
        ++active_wins;
        if (!first_facts) first_facts = &f;
        any_i128 = any_i128 || f.return_is_i128;
        any_vkey = any_vkey || f.touches_varchar_key;
        any_vval = any_vval || f.touches_varchar_val;
        any_heavy = any_heavy || f.is_heavy_frame;
        if (all_unord_fast &&
            (!f.is_unord_fast_agg_shape || f.touches_varchar_val ||
             !IsWinHashFastPartKeyLive(f, input_opt))) {
            all_unord_fast = false;
        }
    }

    uint64_t bpr = any_i128 ? 96ULL : 64ULL;
    if (any_vkey) bpr = std::max<uint64_t>(bpr, 160ULL);
    if (any_heavy) bpr = std::max<uint64_t>(bpr, any_vval ? 224ULL : 160ULL);
    if (any_vval) bpr += 64ULL;
    if (active_wins > 1u) bpr += static_cast<uint64_t>(active_wins - 1u) * 24ULL;
    if (wl.expr_scratch_facts.size() > active_wins && active_wins >= 1u) bpr += 32ULL;

    WindowScratchBounds bounds;
    bounds.sort_bytes = window_sort_setop_detail::SaturatingMulU64(row_count, bpr);
    bounds.candidate_bytes = bounds.sort_bytes;

    if (!is_tier1) {
        if (is_qualify_top1 && active_wins == 1u && first_facts &&
            first_facts->qualify_top1_shape_ok && IsWinHashFastPartKeyLive(*first_facts, input_opt)) {
            bounds.candidate_bytes = std::min<uint64_t>(
                any_vkey ? (1024ULL << 20) : (512ULL << 20),
                window_sort_setop_detail::SaturatingMulU64(row_count, any_vkey ? 24ULL : 16ULL));
        } else if (all_unord_fast && active_wins >= 1u) {
            bounds.candidate_bytes = std::min<uint64_t>(
                512ULL << 20, window_sort_setop_detail::SaturatingMulU64(row_count, 16ULL));
        }
    }
    return bounds;
}

inline uint64_t EstimateWindowScratchBytes(const ExecNode &node, const DeviceTable *input_opt,
                                           const std::vector<uint8_t> *win_needed_or_null,
                                           uint64_t row_count, bool is_qualify_top1 = false,
                                           bool is_tier1 = false) {
    return ComputeWindowScratchBounds(node, input_opt, win_needed_or_null, row_count,
                                      is_qualify_top1, is_tier1).candidate_bytes;
}

inline void CollectWinInputColsLocal(const DeviceTable &input, const Expression &expr, std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        idx_t ci = 0; if (input.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci) && ci < used.size()) used[ci] = 1u;
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) { const idx_t ci = expr.Cast<BoundReferenceExpression>().index; if (ci < used.size()) used[ci] = 1u; return; }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { CollectWinInputColsLocal(input, ch, used); });
}

inline void CollectBoundWindowAllRefsLocal(const DeviceTable &input, const BoundWindowExpression &w, std::vector<uint8_t> &used) {
    for (size_t i = 0u; i < w.partitions.size(); ++i) if (w.partitions[i]) CollectWinInputColsLocal(input, *w.partitions[i], used);
    for (size_t i = 0u; i < w.orders.size(); ++i) if (w.orders[i].expression) CollectWinInputColsLocal(input, *w.orders[i].expression, used);
    for (size_t i = 0u; i < w.arg_orders.size(); ++i) if (w.arg_orders[i].expression) CollectWinInputColsLocal(input, *w.arg_orders[i].expression, used);
    for (size_t i = 0u; i < w.children.size(); ++i) if (w.children[i]) CollectWinInputColsLocal(input, *w.children[i], used);
    const Expression *opts[5] = {w.filter_expr.get(), w.offset_expr.get(), w.default_expr.get(), w.start_expr.get(), w.end_expr.get()};
    for (int i = 0; i < 5; ++i) if (opts[i]) CollectWinInputColsLocal(input, *opts[i], used);
}

inline bool ExtractSharedPartitionKeyExprs(const ExecNode &win_node, const std::vector<uint8_t> *win_needed_or_null,
                                           std::vector<const Expression *> &part_exprs_out) {
    part_exprs_out.clear();
    if (win_node.expressions.empty()) return false;
    bool found = false;
    for (size_t w = 0u; w < win_node.expressions.size(); ++w) {
        if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) continue;
        if (!win_node.expressions[w] || win_node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) return false;
        const auto &wexpr = win_node.expressions[w]->Cast<BoundWindowExpression>();
        if (wexpr.partitions.empty() || wexpr.partitions.size() > 32u) return false;
        for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
            if (!wexpr.partitions[p] || wexpr.partitions[p]->IsVolatile() || wexpr.partitions[p]->HasSubquery() ||
                ExprContainsErrorFunction(*wexpr.partitions[p])) return false;
            CheckNonBinaryCollationOrThrow(*wexpr.partitions[p]);
        }
        if (!found) {
            found = true; part_exprs_out.reserve(wexpr.partitions.size());
            for (size_t p = 0u; p < wexpr.partitions.size(); ++p) part_exprs_out.push_back(wexpr.partitions[p].get());
        } else {
            if (wexpr.partitions.size() != part_exprs_out.size()) return false;
            for (size_t p = 0u; p < wexpr.partitions.size(); ++p) if (!wexpr.partitions[p]->Equals(*part_exprs_out[p])) return false;
        }
    }
    return found && !part_exprs_out.empty();
}

inline bool ComputeChunkedPartitionIdsU8OnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                              const std::vector<const Expression *> &key_exprs, uint32_t num_parts, DeviceColumn &part_u8_out) {
    const auto &sapi = GetStringExprEngineApi(); const auto &papi = GetPrimitivesApi();
    const uint64_t n = input.row_count;
    if (!sapi.library_loaded || !sapi.string_concat || !papi.library_loaded || !papi.elementwise_where ||
        key_exprs.empty() || key_exprs.size() > 32u || num_parts < 2u || num_parts > 255u ||
        !n || n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<uint8_t> key_used(input.columns.size(), 0u);
    for (size_t k = 0u; k < key_exprs.size(); ++k) CollectWinInputColsLocal(input, *key_exprs[k], key_used);
    DeviceColumn out_u8 = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, n, 0ULL, false, state.device_id);
    out_u8.has_nulls = false;
    for (uint64_t pos = 0ULL; pos < n;) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t want = std::min<uint64_t>(2097152ULL, n - pos);
        DeviceTable slice; slice.row_count = want; slice.device_id = state.device_id; slice.bindings = input.bindings; slice.columns.reserve(input.columns.size());
        DeviceBuffer d_ar; if (!(pos == 0ULL && want == n)) d_ar = MakeArangeI32OnGpu(static_cast<int64_t>(pos), want, state.device_id);
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            if (!key_used[c]) slice.columns.push_back(AllocateDeviceColumn(input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, false, state.device_id));
            else if (pos == 0ULL && want == n) slice.columns.push_back(ShareColumn(input.columns[c]));
            else { DeviceColumn gc = GatherColumn(input.columns[c], d_ar.As<int32_t>(), want, false, state.device_id); if (gc.IsIndexedStoreRef()) EnsureFlatOnGpu(gc, state.device_id); slice.columns.push_back(std::move(gc)); }
        }
        std::vector<DeviceColumn> eval_keys, flats; std::vector<TenzzaColumnView> views; char tags[32];
        eval_keys.reserve(key_exprs.size()); flats.reserve(key_exprs.size()); views.reserve(key_exprs.size());
        for (size_t k = 0u; k < key_exprs.size(); ++k) {
            eval_keys.push_back(EvaluateExprOnGpu(state, slice, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
            const DeviceColumn *c = &eval_keys.back(); const LogicalTypeId lid = c->logical_type.id(); uint8_t tag = 0u;
            if (lid == LogicalTypeId::VARCHAR || lid == LogicalTypeId::BLOB) tag = 1u;
            else if (lid == LogicalTypeId::UHUGEINT) tag = 2u;
            else if (lid == LogicalTypeId::INTERVAL) tag = 3u;
            else if (lid == LogicalTypeId::DECIMAL) { const uint8_t ww = DecimalType::GetWidth(c->logical_type); tag = (ww <= 4u) ? 5u : ((ww <= 9u) ? 6u : 0u); }
            tags[k] = static_cast<char>(tag);
            if (c->IsStoreRef() || c->IsTransientDict()) { flats.push_back(MaterializeStoreRefToFlatOnGpu(*c, state.device_id)); c = &flats.back(); }
            views.push_back(c->MakeView());
        }
        TenzzaColumnView raw{};
        if (sapi.string_concat(views.data(), static_cast<uint32_t>(views.size()), static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), tags, static_cast<uint32_t>(key_exprs.size()), 0u, &raw, state.device_id) != TENZZA_STRING_OK || !raw.d_data) return false;
        DeviceColumn hcol; hcol.logical_type = LogicalType::UBIGINT; hcol.dtype = TENZZA_DTYPE_U64; hcol.row_count = raw.row_count; hcol.device_id = state.device_id; hcol.storage_kind = TENZZA_STORAGE_FLAT; hcol.has_nulls = false;
        hcol.data = DeviceBuffer::Adopt(raw.d_data, raw.row_count * sizeof(uint64_t), state.device_id);
        if (raw.d_offs) (void)papi.device_free(raw.d_offs, state.device_id);
        if (raw.d_lens) (void)papi.device_free(raw.d_lens, state.device_id);
        if (raw.d_valid_bits) (void)papi.device_free(raw.d_valid_bits, state.device_id);
        gpu_micro::GpuProg prog; const uint8_t idx_r = prog.Bin(TENZZA_EOP_MOD, prog.In(hcol), prog.U64(num_parts), TENZZA_DTYPE_U64);
        DeviceColumn p_u8 = prog.Run(state, prog.Cast(idx_r, TENZZA_DTYPE_U8), TENZZA_DTYPE_U8, LogicalType::UTINYINT, true);
        CheckPrimStatus(DeviceMemcpyD2D(papi, out_u8.data.As<uint8_t>() + pos, p_u8.data.Data(), want, state.device_id), "ComputeChunkedPartitionIdsU8:copy_chunk");
        pos += want;
    }
    part_u8_out = std::move(out_u8); return true;
}

// Keep only one bit per input row during selection. The count and
// mask come from the same pass, so skew never changes the output bound.
// Windows can append directly into the final permutation.
inline uint64_t SelectPartitionRowIdsReuseOnGpu(ExecRuntimeState &state, const DeviceColumn &part_u8, uint32_t part_id,
                                                uint64_t n, DeviceBuffer &ids, const char *tag,
                                                const uint64_t *append_offset = nullptr) {
    namespace mask = ::tenzza::common::partition_mask;
    const auto &api = GetPrimitivesApi();
    if (!api.elementwise_where || !api.select_nonzero || n != part_u8.row_count ||
        n > static_cast<uint64_t>(INT32_MAX) || part_id > UINT8_MAX || part_u8.data.SizeBytes() < n)
        throw InternalException("[OWNER:EXECUTOR_EXEC] Invalid partition ID input");
    if (!append_offset) ids.Reset();
    if (!n) return 0ULL;
    const TenzzaColumnView src = part_u8.MakeView();
    TenzzaColumnView dst{};
    dst.dtype = TENZZA_DTYPE_U64; dst.storage_kind = TENZZA_STORAGE_FLAT;
    dst.row_count = mask::WordCount(n);
    DeviceBuffer packed(dst.row_count * sizeof(uint64_t), state.device_id);
    dst.d_data = packed.Data();
    CheckPrimStatus(api.elementwise_where(mask::kPackEqualU8, nullptr, &src, nullptr, part_id, 0,
                                          &dst, state.device_id), tag);
    state.RecordKernelLaunch(1ULL);
    uint64_t count = 0;
    packed.CopyToHost(&count, sizeof(count));
    if (count > n) throw InternalException("[OWNER:ENGINE_KERNEL] Invalid partition cardinality");
    if (!count) return 0ULL;
    if (!append_offset) ids.Allocate(count * sizeof(uint32_t), state.device_id);
    const uint64_t start = append_offset ? *append_offset : 0ULL, capacity = ids.SizeBytes() / sizeof(uint32_t);
    if (!ids.IsUnique() || start > capacity || count > capacity - start)
        throw InternalException("[OWNER:EXECUTOR_EXEC] Partition output exceeds writable row-ID capacity");
    uint64_t produced = 0;
    CheckPrimStatus(api.select_nonzero(nullptr, packed.As<uint64_t>() + 1u, n,
                                        ids.As<uint32_t>() + start, &produced, state.device_id), tag);
    state.RecordKernelLaunch(1ULL);
    if (produced != count) throw InternalException("[OWNER:ENGINE_KERNEL] Partition selection cardinality mismatch");
    return produced;
}

// Grouped kernels reserve capacity before the group count is known.
// Retaining that capacity across slices can exhaust the live budget even
// if the actual outputs are small. Trim only measured, reclaimable slack
// and require space for the temporary copy before touching the source.
inline void RetainPartitionResult(ExecRuntimeState &state, std::vector<DeviceTable> &parts, DeviceTable &&part) {
    parts.push_back(std::move(part));
    const auto size = [](const DeviceColumn &c) -> uint64_t {
        if (!c.IsFlat() || !c.data.IsUnique() || !c.row_count) return 0;
        const uint64_t width = DTypeElementBytes(c.dtype);
        if (!width || c.row_count > (c.data.SizeBytes() / width) / 2ULL) return 0;
        return c.row_count * width;
    };
    uint64_t slack = 0;
    for (const auto &table : parts) for (const auto &c : table.columns) {
        const uint64_t bytes = size(c);
        if (bytes) slack = window_sort_setop_detail::SaturatingAddU64(slack, c.data.SizeBytes() - bytes);
    }
    if (!slack) return;
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (headroom == plan::MemoryBoundedPolicy::kHeadroomUnknown || slack <= headroom / 8ULL) return;
    const auto &api = GetPrimitivesApi();
    for (auto &table : parts) for (auto &c : table.columns) {
        const uint64_t bytes = size(c);
        if (!bytes || bytes > headroom / 2ULL) continue;
        auto compact = [&](DeviceBuffer &buffer, uint64_t used) {
            DeviceBuffer exact(used, state.device_id);
            CheckPrimStatus(DeviceMemcpyD2D(api, exact.Data(), buffer.Data(), used, state.device_id),
                            "RetainPartitionResult:compact");
            buffer = std::move(exact);
        };
        compact(c.data, bytes);
        const uint64_t validity = BitmaskWordCount(c.row_count) * sizeof(uint64_t);
        if (!c.has_nulls) c.valid_bits.Reset();
        else if (c.valid_bits.IsUnique() && validity < c.valid_bits.SizeBytes() && validity <= headroom / 2ULL)
            compact(c.valid_bits, validity);
    }
}

inline void RecordPartitionedWinAqe(ExecRuntimeState &state, uint32_t stage_id, const char *from_s, const char *to_s,
                                    uint64_t rows, uint32_t num_parts) {
    window_sort_setop_detail::EmitWssAqeTrigger(state.profiler, stage_id, "LiveVramHeadroom", from_s, to_s,
                                                rows, "AqeReason::LiveVramHeadroom (parts=" + std::to_string(num_parts) + ")");
}

template <typename ExecWinSliceFn>
inline bool ExecutePartitionedWindowOnPreparedInput(
    ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
    const std::vector<uint8_t> *win_needed_or_null, bool share_input_cols,
    ExecWinSliceFn exec_slice_fn, DeviceTable &out_table, int partition_depth = 0,
    bool retry_sort = false, const PhysicalNodePlan *plan_opt = nullptr, bool force_partitioned = false) {
    if (partition_depth > 0 || input.row_count < 4096ULL || input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<const Expression *> part_exprs;
    if (!ExtractSharedPartitionKeyExprs(node, win_needed_or_null, part_exprs)) return false;
    const auto &papi = GetPrimitivesApi();
    if (!papi.library_loaded || !papi.select_nonzero) return false;
    const PhysicalNodePlan &phys_plan = plan_opt ? *plan_opt : node.phys_plan;
    const bool is_t1 = window_sort_setop_detail::IsWssTier1Base(state, &phys_plan);
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_known = (headroom != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const WindowScratchBounds bounds =
        ComputeWindowScratchBounds(node, &input, win_needed_or_null, input.row_count, false, is_t1 || retry_sort);
    const uint64_t est_scratch = bounds.candidate_bytes;
    const bool fast_fits = hr_known && headroom > 0ULL && est_scratch <= (1024ULL << 20) && est_scratch <= headroom;
    const bool planner_part = force_partitioned || (!fast_fits && phys_plan.cost_selected &&
                              (phys_plan.window_strategy == WindowStrategy::ScratchPartitioned ||
                               phys_plan.window_dispatch == WindowDispatchKind::PartitionedWindow));
    const uint64_t total_n = input.row_count;
    const auto &scratch_facts = node.window_lowering.expr_scratch_facts;
    const size_t n_win = scratch_facts.size();
    std::vector<uint8_t> is_fixed_win(n_win, 0u);
    uint64_t fixed_win_bpr = 0ULL;
    for (size_t w = 0u; w < n_win; ++w) {
        if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) continue;
        if (scratch_facts[w].is_fixed_width_output) {
            is_fixed_win[w] = 1u;
            fixed_win_bpr += std::max<uint64_t>(8ULL, static_cast<uint64_t>(scratch_facts[w].fixed_output_elem_bytes)) * 2ULL + 1ULL;
        }
    }
#if defined(__linux__)
    const uint64_t full_out_bytes = window_sort_setop_detail::SaturatingMulU64(total_n, 9ULL + fixed_win_bpr);
    const uint64_t half_fixed_bytes = window_sort_setop_detail::SaturatingMulU64(total_n, fixed_win_bpr / 2ULL);
    const bool spill = hr_known && fixed_win_bpr && full_out_bytes > headroom / 2ULL &&
                       (WindowMappedSpill::BudgetBytes(state.device_id) >= half_fixed_bytes || full_out_bytes > headroom);
#else
    const bool spill = false;
#endif
    const uint64_t harness_bytes = window_sort_setop_detail::SaturatingMulU64(total_n, spill ? (12ULL + n_win) : (9ULL + fixed_win_bpr));
    // A partition cannot recursively retry if the hash path declines.
    // Once partitioning is required, size each slice using the conservative
    // sort/frame bound computed from precomputed planner facts.
    const bool slices = spill || planner_part || (hr_known && est_scratch > headroom);
    const uint64_t slice_scratch = slices ? bounds.sort_bytes : est_scratch;
    const AqePartitionModeDecision aqe_dec = AqeRuntimeDriver::SelectAqeWindowMode(
        total_n, slice_scratch, headroom, harness_bytes, planner_part, retry_sort, spill,
        phys_plan.pipeline_stage_id, nullptr);
    if (!aqe_dec.use_partitioned) return false;
    const uint32_t num_parts = aqe_dec.num_partitions;

    std::vector<uint8_t> win_used(input.columns.size(), 0u);
    for (size_t w = 0u; w < node.expressions.size(); ++w)
        if (!win_needed_or_null || w >= win_needed_or_null->size() || (*win_needed_or_null)[w])
            CollectBoundWindowAllRefsLocal(input, node.expressions[w]->Cast<BoundWindowExpression>(), win_used);
    ScopedStoreRefPinGuard pin_guard(input, &win_used);
    ScopedSuppressDagCseGuard no_cse_guard(state);

    DeviceColumn part_u8;
    if (!ComputeChunkedPartitionIdsU8OnGpu(state, input, part_exprs, num_parts, part_u8)) return false;
    if (!force_partitioned) RecordPartitionedWinAqe(state, phys_plan.pipeline_stage_id, "GeneralPartitioned", "ScratchPartitioned", input.row_count, num_parts);

    DeviceBuffer d_all_rids(total_n * sizeof(uint32_t), state.device_id);
    std::vector<DeviceColumn> concat_fixed(n_win), concat_valid_u8(n_win);
    std::vector<std::shared_ptr<WindowMappedSpill>> staging(n_win);
    std::vector<std::vector<DeviceTable>> win_col_tables(n_win);
    for (size_t w = 0u; w < n_win; ++w) if (!is_fixed_win[w]) win_col_tables[w].reserve(num_parts);

    uint64_t row_off = 0ULL;
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t part_n = SelectPartitionRowIdsReuseOnGpu(
            state, part_u8, p, total_n, d_all_rids, "ExecutePartitionedWindow:select_nonzero", &row_off);
        if (!part_n) continue;
        DeviceTable part_in = GatherPartitionSliceTableOnGpu(
            input, win_used, d_all_rids.As<int32_t>() + row_off, part_n, state.device_id);
        DeviceTable part_win = exec_slice_fn(part_in, partition_depth + 1);
        part_in = DeviceTable();
        for (size_t w = 0u; w < n_win; ++w) {
            if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) continue;
            if (is_fixed_win[w]) {
                DeviceColumn &pwc = part_win.columns[w];
                if (pwc.IsStoreRef()) EnsureFlatOnGpu(pwc, state.device_id);
                const uint64_t eb = DTypeElementBytes(pwc.dtype);
                auto &cat = concat_fixed[w];
                if (!row_off) {
                    cat = AllocateDeviceColumn(pwc.logical_type, pwc.dtype, spill ? 0ULL : total_n, 0ULL, false, state.device_id);
                    cat.row_count = total_n; cat.has_nulls = false;
                    if (spill) staging[w] = WindowMappedSpill::Allocate(total_n * eb, state.device_id);
                }
                if (spill) staging[w]->Store(pwc.data, row_off * eb, part_n * eb);
                else CheckPrimStatus(DeviceMemcpyD2D(papi, cat.data.As<uint8_t>() + row_off * eb, pwc.data.Data(), part_n * eb, state.device_id), "ExecutePartitionedWindow:copy_fixed_out");
                if (pwc.has_nulls && !pwc.valid_bits.Empty()) {
                    if (concat_valid_u8[w].data.Empty()) {
                        concat_valid_u8[w] = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, total_n, 0ULL, false, state.device_id);
                        CheckPrimStatus(papi.device_memset(concat_valid_u8[w].data.Data(), 1, total_n, state.device_id),
                                        "ExecutePartitionedWindow:init_valid_u8");
                    }
                    DeviceColumn v_u8 = gpu_micro::EvalUnaryOp(state, pwc, TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
                    CheckPrimStatus(DeviceMemcpyD2D(papi, concat_valid_u8[w].data.As<uint8_t>() + row_off, v_u8.data.Data(), part_n, state.device_id),
                                    "ExecutePartitionedWindow:copy_valid_u8");
                }
                pwc = DeviceColumn();
            } else {
                DeviceTable wt; wt.row_count = part_n; wt.device_id = state.device_id; wt.bindings.push_back(ColumnBinding(0, 0)); wt.columns.push_back(std::move(part_win.columns[w]));
                win_col_tables[w].push_back(std::move(wt));
            }
        }
        row_off += part_n;
    }
    if (row_off != total_n) throw InternalException("[OWNER:EXECUTOR_EXEC] Incomplete window partition permutation");
    part_u8 = DeviceColumn();
    DeviceBuffer d_inv(total_n * sizeof(uint32_t), state.device_id);
    if (papi.histogram_scatter) {
        DeviceBuffer arange = MakeArangeI32OnGpu(0LL, total_n, state.device_id);
        TenzzaColumnView wv{}; wv.dtype = TENZZA_DTYPE_U32; wv.row_count = total_n; wv.d_data = arange.Data();
        TenzzaColumnView iv = wv; iv.d_data = d_inv.Data();
        CheckPrimStatus(papi.histogram_scatter(d_all_rids.As<uint32_t>(), &wv, total_n, static_cast<uint32_t>(total_n), &iv, state.device_id), "ExecutePartitionedWindow:inv_perm_scatter");
        state.RecordKernelLaunch(1ULL);
    } else {
        DeviceColumn rcol; rcol.logical_type = LogicalType::UINTEGER; rcol.dtype = TENZZA_DTYPE_U32; rcol.row_count = total_n; rcol.device_id = state.device_id; rcol.has_nulls = false; rcol.data = std::move(d_all_rids);
        TenzzaColumnView rview = rcol.MakeView(); TenzzaTableDesc rtdesc{}; rtdesc.num_cols = 1u; rtdesc.row_count = total_n; rtdesc.cols = &rview;
        TenzzaSortKeySpec rspec{}; rspec.col_idx = 0u; rspec.order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
        TenzzaSortPlanDesc rplan{}; rplan.num_keys = 1u; rplan.keys = &rspec; uint64_t sorted_n = 0ULL;
        DispatchSortMultiKey(rtdesc, rplan, d_inv.As<uint32_t>(), &sorted_n, state.device_id); state.RecordKernelLaunch(1ULL);
    }
    d_all_rids.Reset();
    DeviceTable out; out.row_count = total_n; out.device_id = state.device_id;
    if (share_input_cols) { out.bindings = node.output_bindings; out.columns.reserve(input.columns.size() + n_win); for (size_t c = 0u; c < input.columns.size(); ++c) out.columns.push_back(ShareColumn(input.columns[c])); }
    else out.columns.reserve(n_win);
    for (size_t w = 0u; w < n_win; ++w) {
        if (win_needed_or_null && w < win_needed_or_null->size() && !(*win_needed_or_null)[w]) { out.columns.push_back(DeviceColumn()); continue; }
        if (is_fixed_win[w]) {
            if (!concat_valid_u8[w].data.Empty()) { concat_fixed[w].valid_bits = PackBoolColumnToBitmaskOnGpu(concat_valid_u8[w], state.device_id); concat_fixed[w].has_nulls = true; concat_valid_u8[w] = DeviceColumn(); }
            if (spill) concat_fixed[w].data = WindowMappedSpill::View(staging[w], state.device_id);
            auto ordered = GatherColumn(concat_fixed[w], d_inv.As<int32_t>(), total_n, false, state.device_id);
            if (spill) { concat_fixed[w].data.Reset(); staging[w]->Store(ordered.data, 0, total_n * DTypeElementBytes(ordered.dtype)); ordered.data = WindowMappedSpill::View(staging[w], state.device_id); }
            out.columns.push_back(std::move(ordered)); concat_fixed[w] = DeviceColumn();
        } else {
            DeviceTable cat_w = ConcatDeviceTablesOnGpu(state, win_col_tables[w], vector<LogicalType>(1u, win_col_tables[w][0].columns[0].logical_type), vector<ColumnBinding>(1u, ColumnBinding(0, 0)));
            win_col_tables[w].clear(); out.columns.push_back(GatherColumn(cat_w.columns[0], d_inv.As<int32_t>(), total_n, false, state.device_id));
        }
    }
    out_table = std::move(out); return true;
}

inline void CollectBindsQualLocal(const Expression &e, std::unordered_set<uint64_t> &ob, std::unordered_set<idx_t> &orr) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &r = e.Cast<BoundColumnRefExpression>();
        if (r.depth == 0) ob.insert(PackBindingKey(r.binding));
        return;
    }
    if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) { orr.insert(e.Cast<BoundReferenceExpression>().index); return; }
    ExpressionIterator::EnumerateChildren(e, [&](const Expression &ch) { CollectBindsQualLocal(ch, ob, orr); });
}

template <typename ExecWinSliceFn>
inline bool ExecutePartitionedQualifyFilter(ExecRuntimeState &state, const ExecNode &filter_node,
                                            const std::vector<const ExecNode *> &peeled_projs,
                                            const ExecNode &win_node, ExecWinSliceFn exec_slice_fn,
                                            DeviceTable &out_table, int partition_depth = 0,
                                            DeviceTable *pre_in_or_null = nullptr,
                                            bool slice_already_filtered = false, bool retry_sort = false) {
    if (partition_depth > 0 || filter_node.expressions.empty() || win_node.children.size() != 1u || !win_node.children[0] || win_node.expressions.empty()) return false;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi] || ExprContainsErrorFunction(*filter_node.expressions[fi])) return false;
        CheckNonBinaryCollationOrThrow(*filter_node.expressions[fi]);
    }
    std::vector<const Expression *> part_exprs;
    const bool has_shared_part_keys = ExtractSharedPartitionKeyExprs(win_node, nullptr, part_exprs);
    const size_t bc = pre_in_or_null ? pre_in_or_null->columns.size() : win_node.children[0]->output_bindings.size(), nw = win_node.expressions.size(), np = peeled_projs.size();
    std::vector<uint8_t> early_cols(bc, 0u); std::vector<std::vector<uint8_t>> proj_filter_need(np);
    bool can_late_mat = !slice_already_filtered && (win_node.output_bindings.size() == bc + nw);
    if (can_late_mat) {
        DeviceTable bmeta; bmeta.bindings = pre_in_or_null ? pre_in_or_null->bindings : win_node.children[0]->output_bindings; bmeta.columns.resize(bc);
        for (size_t w = 0u; w < nw; ++w) CollectBoundWindowAllRefsLocal(bmeta, win_node.expressions[w]->Cast<BoundWindowExpression>(), early_cols);
        std::unordered_set<uint64_t> fb; std::unordered_set<idx_t> fr;
        for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) if (filter_node.expressions[fi]) CollectBindsQualLocal(*filter_node.expressions[fi], fb, fr);
        auto mark_set = [&](const std::unordered_set<uint64_t> &lb, const std::unordered_set<idx_t> &lr, const vector<ColumnBinding> &binds, size_t cnt, std::vector<uint8_t> &dst) {
            for (size_t i = 0u; i < cnt && i < binds.size(); ++i) if (lr.count(static_cast<idx_t>(i)) || lb.count(PackBindingKey(binds[i]))) dst[i] = 1u;
        };
        if (np == 0u) mark_set(fb, fr, win_node.output_bindings, bc, early_cols);
        else {
            for (size_t p = 0u; p < np; ++p) proj_filter_need[p].assign(peeled_projs[p]->expressions.size(), 0u);
            mark_set(fb, fr, peeled_projs[0]->output_bindings, peeled_projs[0]->expressions.size(), proj_filter_need[0]);
            for (size_t p = 0u; p < np; ++p) {
                std::unordered_set<uint64_t> lb; std::unordered_set<idx_t> lr;
                for (size_t i = 0u; i < peeled_projs[p]->expressions.size(); ++i) {
                    if (proj_filter_need[p][i] && peeled_projs[p]->expressions[i]) CollectBindsQualLocal(*peeled_projs[p]->expressions[i], lb, lr);
                    else if (peeled_projs[p]->expressions[i] && !pruner_helpers::IsNonThrowingPayloadExpr(*peeled_projs[p]->expressions[i])) can_late_mat = false;
                }
                if (p + 1u < np) mark_set(lb, lr, peeled_projs[p + 1u]->output_bindings, peeled_projs[p + 1u]->expressions.size(), proj_filter_need[p + 1u]);
                else mark_set(lb, lr, win_node.output_bindings, bc, early_cols);
            }
        }
        bool any_late = false; for (size_t c = 0u; c < bc; ++c) if (!early_cols[c]) { any_late = true; break; }
        if (!any_late) can_late_mat = false;
    }
    if (!has_shared_part_keys && !can_late_mat) return false;

    DeviceTable base_in; bool use_cold_store = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    window_sort_setop_detail::ColdStoreDeferredState cold_cs;
    if (!pre_in_or_null && can_late_mat) {
        std::vector<uint8_t> out_need(bc, 1u);
        if (np == 0u && !filter_node.projection_map.empty()) { out_need.assign(bc, 0u); for (auto m : filter_node.projection_map) if (m < bc) out_need[m] = 1u; }
        bool cold_empty = false;
        if (window_sort_setop_detail::PrepareColdStoreKeyTable(state, *win_node.children[0], early_cols, &out_need, cold_cs, base_in, cold_empty)) {
            if (cold_empty) { out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }
            use_cold_store = true;
        }
    }
#endif
    if (!use_cold_store) {
        if (pre_in_or_null) base_in = ShareTable(*pre_in_or_null);
        else { window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, nullptr); base_in = ExecuteExecNode(state, *win_node.children[0]); }
        EnsureHostTableUploadedToGpu(state, base_in); EnsureCompactedOnGpu(base_in, state.device_id);
    }
    if (base_in.row_count == 0ULL) { out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }
    if (base_in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    if (base_in.columns.size() != bc) can_late_mat = false;

    const auto &papi = GetPrimitivesApi(); if (!papi.library_loaded || !papi.select_nonzero) return false;
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_known = (headroom != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    uint32_t num_parts = 1u;
    if (has_shared_part_keys && hr_known) {
        const WindowScratchBounds bounds = ComputeWindowScratchBounds(win_node, &base_in, nullptr, base_in.row_count, false, window_sort_setop_detail::IsWssTier1Base(state, &win_node.phys_plan) || retry_sort);
        const AqePartitionModeDecision qdec = AqeRuntimeDriver::SelectAqeWindowMode(
            base_in.row_count, (retry_sort || bounds.candidate_bytes > headroom) ? bounds.sort_bytes : bounds.candidate_bytes,
            headroom, window_sort_setop_detail::SaturatingMulU64(base_in.row_count, 5ULL), false, retry_sort, false, win_node.phys_plan.pipeline_stage_id, nullptr);
        if (qdec.use_partitioned) num_parts = qdec.num_partitions;
    }

    ScopedStoreRefPinGuard pin_guard(base_in, nullptr);
    ScopedSuppressDagCseGuard no_cse_guard(state);
    DeviceColumn part_u8;
    if (num_parts > 1u) {
        bool part_ok = false;
        { window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, nullptr); part_ok = ComputeChunkedPartitionIdsU8OnGpu(state, base_in, part_exprs, num_parts, part_u8); }
        if (!part_ok) return false;
        RecordPartitionedWinAqe(state, win_node.phys_plan.pipeline_stage_id, "QualifyTopK", "PartitionedQualify", base_in.row_count, num_parts);
    }

    DeviceBuffer d_rids;
    std::vector<DeviceTable> surv_parts; surv_parts.reserve(num_parts);
    // A selective predicate can retain every row. Keep room for the next
    // slice and the final concatenation by staging fixed payloads as needed.
    auto types = filter_node.output_types;
    std::vector<std::shared_ptr<WindowMappedSpill>> stage(types.size());
    std::vector<DeviceColumn> staged(types.size());
    uint64_t retained = 0, rows = 0;
    auto retain = [&](DeviceTable part) {
        if (part.columns.size() < types.size()) throw InternalException("Incomplete QUALIFY output");
        for (const auto &c : part.columns) retained += c.data.SizeBytes();
        surv_parts.push_back(std::move(part));
        for (size_t i = 0; num_parts > 1u && hr_known && i < types.size(); ++i) {
            if (!stage[i] && retained <= headroom / 2) continue;
            const auto &lt = filter_node.output_types[i]; TenzzaDType dt{};
            if (!TryMapLogicalTypeToBridgeDType(lt, dt) || lt.IsNested() || DTypeElementBytes(dt) <= 1u) continue;
            const uint64_t width = DTypeElementBytes(dt), capacity = window_sort_setop_detail::SaturatingMulU64(base_in.row_count, width);
            size_t first = surv_parts.size() - 1; uint64_t off = rows;
            auto plain = [&](const DeviceTable &t) {
                const auto &c = t.columns[i];
                return c.IsFlat() && !c.data.IsReadOnly() && c.dtype == dt && c.logical_type == lt && c.row_count == t.row_count;
            };
            if (!stage[i]) {
                if (capacity > WindowMappedSpill::BudgetBytes(state.device_id) || !std::all_of(surv_parts.begin(), surv_parts.end(), plain)) continue;
                stage[i] = WindowMappedSpill::Allocate(capacity, state.device_id);
                staged[i] = AllocateDeviceColumn(lt, dt, 0, 0, false, state.device_id);
                types[i] = LogicalType::BOOLEAN; first = 0; off = 0;
            } else if (!plain(surv_parts.back())) throw InternalException("Inconsistent QUALIFY output storage");
            for (size_t j = first; j < surv_parts.size(); ++j) {
                auto &c = surv_parts[j].columns[i]; retained -= c.data.SizeBytes();
                stage[i]->Store(c.data, off * width, c.row_count * width);
                off += c.row_count; staged[i].has_nulls |= c.has_nulls;
                c = gpu_micro::EvalUnaryOp(state, c, TENZZA_EOP_IS_NOT_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
                retained += c.data.SizeBytes();
            }
        }
        rows += surv_parts.back().row_count;
    };
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        DeviceTable slice_in;
        uint64_t part_n = base_in.row_count;
        if (num_parts == 1u) {
            if (can_late_mat) {
                slice_in.row_count = part_n; slice_in.device_id = state.device_id; slice_in.bindings = base_in.bindings;
                slice_in.columns.reserve(bc);
                for (size_t c = 0u; c < bc; ++c)
                    slice_in.columns.push_back(early_cols[c] ? ShareColumn(base_in.columns[c])
                                                             : AllocateDeviceColumn(base_in.columns[c].logical_type, base_in.columns[c].dtype, 0ULL, 0ULL, false, state.device_id));
            } else slice_in = std::move(base_in);
        } else {
            part_n = SelectPartitionRowIdsReuseOnGpu(state, part_u8, p, base_in.row_count, d_rids, "ExecutePartitionedQualifyFilter:part_select");
            if (part_n == 0ULL) continue;
            if (can_late_mat) slice_in = GatherPartitionSliceTableOnGpu(base_in, early_cols, d_rids.As<int32_t>(), part_n, state.device_id);
            else slice_in = GatherTable(base_in, d_rids.As<int32_t>(), part_n, false, state.device_id);
        }
        if (!can_late_mat && hr_known && d_rids.SizeBytes() > headroom / 8ULL) d_rids.Reset();
        DeviceTable win_stage;
        { window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, nullptr); win_stage = exec_slice_fn(slice_in, partition_depth + 1); }
        slice_in = DeviceTable();
        if (slice_already_filtered) {
            if (win_stage.row_count > 0ULL) retain(std::move(win_stage));
            continue;
        }

        DeviceTable eval_stage = can_late_mat ? ShareTable(win_stage) : std::move(win_stage);
        for (size_t pi = np; pi > 0u; --pi) {
            const ExecNode *pr = peeled_projs[pi - 1u];
            window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, pr->phys_plan.cost_selected ? &pr->phys_plan : nullptr);
            if (can_late_mat) {
                DeviceTable nxt; nxt.row_count = eval_stage.row_count; nxt.device_id = state.device_id; nxt.bindings = pr->output_bindings; nxt.columns.resize(pr->expressions.size());
                for (size_t i = 0u; i < pr->expressions.size(); ++i) {
                    if (!proj_filter_need[pi - 1u][i]) continue;
                    DeviceColumn ec = EvaluateExprOnGpu(state, eval_stage, *pr->expressions[i], ExprLoweringSite::PROJECTION);
                    if (i < pr->output_types.size() && ec.logical_type != pr->output_types[i]) ec = CastColumnOnGpu(state, ec, pr->output_types[i]);
                    nxt.columns[i] = std::move(ec);
                }
                eval_stage = std::move(nxt);
            } else eval_stage = ExecuteProjectionNodeWithInput(state, *pr, std::move(eval_stage));
        }

        DeviceColumn pred = EvaluateConjunctionOnGpu(state, eval_stage, filter_node.expressions, ExprLoweringSite::WHERE_FILTER);
        DeviceBuffer d_keep;
        const uint64_t keep_n = window_sort_setop_detail::SelectNonZeroRowIds(state, pred, eval_stage.row_count, d_keep, "ExecutePartitionedQualifyFilter:qualify_select");
        pred = DeviceColumn();
        if (keep_n == 0ULL) continue;

        if (can_late_mat) {
            eval_stage = DeviceTable();
            DeviceColumn bk_col; const int32_t *bk_ptr = d_keep.As<int32_t>(); const DeviceBuffer *bk_buf = &d_keep;
            if (num_parts > 1u) { bk_col = GatherColumn(gpu_micro::WrapI32Buf(d_rids.Share(), part_n, state.device_id), d_keep.As<int32_t>(), keep_n, false, state.device_id); bk_ptr = bk_col.data.As<int32_t>(); bk_buf = &bk_col.data; }
            const bool dpm = (np == 0u && !filter_node.projection_map.empty()), fmat = (keep_n <= 4096ULL) || (num_parts > 1u) || use_cold_store || (hr_known && headroom < (256ULL << 20));
            const size_t tout = dpm ? filter_node.projection_map.size() : (bc + nw);
            vector<idx_t> lpm, epm; std::vector<size_t> lpos, epos, lslots;
            for (size_t oi = 0u; oi < tout; ++oi) {
                const idx_t sl = dpm ? filter_node.projection_map[oi] : static_cast<idx_t>(oi);
                if (sl < bc && !early_cols[sl]) { lpm.push_back(sl); lslots.push_back(static_cast<size_t>(sl)); lpos.push_back(oi); } else { epm.push_back(sl); epos.push_back(oi); }
            }
            std::vector<DeviceColumn> lcols;
#ifdef TENZZA_PACKED_VARCHAR_130
            if (use_cold_store && !lslots.empty()) { if (!window_sort_setop_detail::MaterializeColdStoreSelectedCols(state, cold_cs, lslots, bk_buf, bk_ptr, keep_n, true, lcols)) throw NotImplementedException("Cold-store QUALIFY payload materialization failed"); } else
#endif
            if (!lpm.empty()) lcols = std::move(GatherTableProjected(base_in, lpm, bk_buf, bk_ptr, keep_n, false, state.device_id, fmat).columns);
            DeviceTable et = epm.empty() ? DeviceTable() : GatherTableProjected(win_stage, epm, &d_keep, d_keep.As<int32_t>(), keep_n, false, state.device_id, fmat);
            win_stage = DeviceTable();
            DeviceTable sw; sw.row_count = keep_n; sw.device_id = state.device_id; sw.bindings = dpm ? filter_node.output_bindings : win_node.output_bindings; sw.columns.resize(tout);
            for (size_t i = 0u; i < lpos.size(); ++i) sw.columns[lpos[i]] = std::move(lcols[i]);
            for (size_t i = 0u; i < epos.size(); ++i) sw.columns[epos[i]] = std::move(et.columns[i]);
            if (dpm) retain(std::move(sw));
            else {
                for (size_t pi = np; pi > 0u; --pi) sw = window_sort_setop_detail::ExecuteWssProjWithInput(state, *peeled_projs[pi - 1u], std::move(sw));
                if (filter_node.projection_map.empty()) { sw.bindings = filter_node.output_bindings; retain(std::move(sw)); }
                else { DeviceTable kept; kept.row_count = keep_n; kept.device_id = state.device_id; kept.bindings = filter_node.output_bindings; AppendProjectedClonedCols(sw, filter_node.projection_map, state.device_id, kept); retain(std::move(kept)); }
            }
        } else {
            retain(window_sort_setop_detail::GatherProjectedTable(eval_stage, d_keep.As<int32_t>(), keep_n,
                       filter_node.projection_map, filter_node.output_bindings, state.device_id));
        }
    }
    part_u8 = DeviceColumn(); d_rids.Reset();
    if (surv_parts.empty()) out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id);
    else if (surv_parts.size() == 1u) out_table = std::move(surv_parts[0]);
    else out_table = ConcatDeviceTablesOnGpu(state, surv_parts, types, filter_node.output_bindings);
    for (size_t i = 0; i < stage.size(); ++i) if (stage[i]) {
        auto &c = staged[i]; c.row_count = rows;
        c.data = DeviceBuffer::Borrow(WindowMappedSpill::View(stage[i], state.device_id).Data(), rows * DTypeElementBytes(c.dtype), state.device_id, stage[i]);
        if (c.has_nulls) c.valid_bits = PackBoolColumnToBitmaskOnGpu(out_table.columns[i], state.device_id);
        out_table.columns[i] = std::move(c);
    }
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
