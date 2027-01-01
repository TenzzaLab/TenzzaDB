// SPDX-License-Identifier: Apache-2.0
// RAII ABI bridge for compressed-domain weighted extraction over resident
// LOCAL_DICT VARCHAR columns (single-shot and streaming chunked modes) and
// dictionary-coded VARCHAR_DICT_REF / VARCHAR_DICT_TRANSIENT columns.
// Strict -std=c++11; SC-12 pure (ZERO executor/ or optimizer/ includes).

#include "abi/local_dict_weights_bridge.hpp"

#include "abi/column_bridge_internal.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"

#include "duckdb/common/types/string_type.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kDefaultStreamChunkBytes = 384ULL << 20;
static const uint64_t kMaxFlatVarcharOffsetBytes = 0xF0000000ULL;
static const uint32_t kNullDictCodeU32 = 0xFFFFFFFFu;

bool HasBinaryCollationLocal(const LogicalType &lt) {
    return lt.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(lt).empty();
}

uint64_t QueryLiveArbitratorHeadroomLocal(int32_t device_id) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    TenzzaMemoryArbitratorStats st;
    std::memset(&st, 0, sizeof(st));
    if (!papi.library_loaded || !papi.mem_arbitrator_stats ||
        papi.mem_arbitrator_stats(device_id, &st) != TENZZA_PRIM_OK ||
        st.effective_budget_bytes == 0ULL) {
        return std::numeric_limits<uint64_t>::max();
    }
    uint64_t used = st.store_live_bytes;
    used = (st.query_live_bytes > std::numeric_limits<uint64_t>::max() - used)
               ? std::numeric_limits<uint64_t>::max()
               : (used + st.query_live_bytes);
    used = (st.scratch_live_bytes > std::numeric_limits<uint64_t>::max() - used)
               ? std::numeric_limits<uint64_t>::max()
               : (used + st.scratch_live_bytes);
    return (st.effective_budget_bytes > used) ? (st.effective_budget_bytes - used) : 0ULL;
}

// Local RAII column pin guard for resident store references (zero executor/ dependency).
class ScopedResidentColPin {
public:
    ScopedResidentColPin() : api_(nullptr), table_hash_(0ULL), col_idx_(0u), pinned_(false) {}

    void PinIfStoreRef(const DeviceColumn &col) {
        Reset();
        if (!col.IsGpuColumnStoreRef() || col.ref_table_hash == 0ULL) {
            return;
        }
        const TenzzaColumnStoreAPI *api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (!api || !api->set_table_pinned) {
            return;
        }
        const uint32_t cid = col.ref_col_idx;
        if (api->set_table_pinned(col.ref_table_hash, &cid, 1u, 2, nullptr) == 1) {
            api_ = api;
            table_hash_ = col.ref_table_hash;
            col_idx_ = cid;
            pinned_ = true;
        }
    }

    ~ScopedResidentColPin() noexcept { Reset(); }

    ScopedResidentColPin(const ScopedResidentColPin &) = delete;
    ScopedResidentColPin &operator=(const ScopedResidentColPin &) = delete;

private:
    void Reset() noexcept {
        if (pinned_ && api_ != nullptr && api_->set_table_pinned != nullptr) {
            const uint32_t cid = col_idx_;
            (void)api_->set_table_pinned(table_hash_, &cid, 1u, -2, nullptr);
        }
        api_ = nullptr;
        table_hash_ = 0ULL;
        col_idx_ = 0u;
        pinned_ = false;
    }

    const TenzzaColumnStoreAPI *api_;
    uint64_t table_hash_;
    uint32_t col_idx_;
    bool pinned_;
};

WeightedDomainChunk MakeEmptyWeightedChunk(const LogicalType &logical_type, int32_t device_id) {
    WeightedDomainChunk empty;
    empty.values =
        AllocateDeviceColumn(logical_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, device_id);
    empty.weights =
        AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, device_id);
    empty.row_count = 0ULL;
    empty.has_nulls = false;
    return empty;
}

bool MaterializeWeightedChunkBuffersOnGpu(const ScopedLocalDictWeightsHandle &handle,
                                          const LogicalType &logical_type,
                                          uint64_t chunk_rows,
                                          uint64_t chunk_bytes,
                                          bool chunk_has_nulls,
                                          int32_t device_id,
                                          WeightedDomainChunk &out) {
    if (!handle || !handle.Api() || handle.Api()->materialize == nullptr) {
        return false;
    }
    if (chunk_bytes > kMaxFlatVarcharOffsetBytes) {
        return false;
    }
    if (chunk_rows == 0ULL) {
        out = MakeEmptyWeightedChunk(logical_type, device_id);
        return true;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.HasDeviceMemoryApi()) {
        return false;
    }
    // Fail closed before allocating when live MemoryArbitrator headroom cannot fit this flat chunk.
    const uint64_t live_hr = QueryLiveArbitratorHeadroomLocal(device_id);
    if (live_hr != std::numeric_limits<uint64_t>::max()) {
        const uint64_t safe_hr = (live_hr * 3ULL) / 4ULL;
        const uint64_t val_bytes =
            chunk_has_nulls ? (BitmaskWordCount(chunk_rows) * sizeof(uint64_t)) : 0ULL;
        const uint64_t per_row_meta =
            (chunk_rows > (std::numeric_limits<uint64_t>::max() / 16ULL - 1ULL))
                ? std::numeric_limits<uint64_t>::max()
                : ((chunk_rows + 1ULL) * sizeof(uint32_t) + chunk_rows * sizeof(uint32_t) +
                   chunk_rows * sizeof(int64_t));
        const uint64_t meta_bytes =
            (val_bytes > std::numeric_limits<uint64_t>::max() - per_row_meta)
                ? std::numeric_limits<uint64_t>::max()
                : (per_row_meta + val_bytes);
        const uint64_t need_bytes =
            (chunk_bytes > std::numeric_limits<uint64_t>::max() - meta_bytes)
                ? std::numeric_limits<uint64_t>::max()
                : (chunk_bytes + meta_bytes);
        if (need_bytes > safe_hr) {
            return false;
        }
    }

    DeviceColumn vals = AllocateDeviceColumn(logical_type, TENZZA_DTYPE_VARCHAR, chunk_rows,
                                             chunk_bytes, chunk_has_nulls, device_id);
    DeviceColumn wts =
        AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, chunk_rows, 0ULL, false,
                             device_id);

    void *d_bytes = (chunk_bytes > 0ULL) ? vals.data.Data() : nullptr;
    uint32_t *d_offs = vals.offsets.As<uint32_t>();
    uint32_t *d_lens = vals.lengths.As<uint32_t>();
    uint64_t *d_valid = chunk_has_nulls ? vals.valid_bits.As<uint64_t>() : nullptr;
    int64_t *d_weights = wts.data.As<int64_t>();

    const int32_t rc = handle.Api()->materialize(handle.Get(), d_bytes, d_offs, d_lens, d_valid,
                                                 d_weights, device_id);
    if (rc != 0) {
        return false;
    }

    // Defensively populate the trailing offset sentinel offsets[chunk_rows] = chunk_bytes
    // on every backend (required for Metal parity where materialize writes chunk_rows offsets).
    const uint32_t end_off = static_cast<uint32_t>(chunk_bytes);
    CheckPrimStatus(papi.memcpy_h2d(d_offs + chunk_rows, &end_off, sizeof(uint32_t), device_id),
                    "LocalDictWeights:write_end_offset_sentinel");

    vals.row_count = chunk_rows;
    vals.byte_count = chunk_bytes;
    vals.has_nulls = chunk_has_nulls;
    wts.row_count = chunk_rows;
    wts.has_nulls = false;

    out.values = std::move(vals);
    out.weights = std::move(wts);
    out.row_count = chunk_rows;
    out.has_nulls = chunk_has_nulls;
    return true;
}

bool LiftDictRefToIdentityTransientOnGpu(const DeviceColumn &src, int32_t device_id,
                                         DeviceColumn &dst_out) {
    if (src.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF || src.dtype != TENZZA_DTYPE_VARCHAR ||
        src.device_id != device_id || device_id != 0) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) {
        return false;
    }
    TenzzaTransientDictOpDesc id_op;
    std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = TENZZA_TDICT_OP_IDENTITY;
    const TenzzaColumnView src_view = src.MakeViewAllowIndexed();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    uint8_t owns_codes = 0u;
    const int32_t rc = sapi.expr_eval_transient_dict_string(&src_view, &id_op, 1u, 0u, &dst_view,
                                                            &owns_codes, device_id);
    if (rc != TENZZA_EXPR_OK) {
        return false;
    }
    return AdoptIdentityTransientDictView(src, src_view, dst_view, owns_codes, src.row_count,
                                          device_id, dst_out);
}

bool NormalizeDictCodesToSentinelU32OnGpu(const DeviceColumn &td, int32_t device_id,
                                          DeviceColumn &norm_out) {
    if (!td.IsTransientDict() || td.DictCodesPtr() == nullptr || td.row_count == 0ULL) {
        return false;
    }
    const uint64_t n = td.row_count;
    const uint32_t m = td.dict_cardinality;

    TenzzaColumnView raw_in;
    std::memset(&raw_in, 0, sizeof(raw_in));
    raw_in.d_data = const_cast<uint32_t *>(td.DictCodesPtr());
    raw_in.d_valid_bits = (td.has_nulls && td.ValidBitsPtr() != nullptr)
                              ? const_cast<uint64_t *>(td.ValidBitsPtr())
                              : nullptr;
    raw_in.row_count = n;
    raw_in.dtype = TENZZA_DTYPE_U32;
    raw_in.storage_kind = TENZZA_STORAGE_FLAT;
    raw_in.has_nulls = (raw_in.d_valid_bits != nullptr) ? 1u : 0u;

    // CASE WHEN (code < M) THEN code ELSE 0xFFFFFFFFu END (non-null U32 output).
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 5u;
    prog.output_reg = 4u;
    prog.output_dtype = TENZZA_DTYPE_U32;
    prog.num_inputs = 1u;
    prog.max_live_regs = 5u;
    InitInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
    InitInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
    prog.instructions[1].imm_i64 = static_cast<int64_t>(m);
    prog.instructions[1].imm_u64 = static_cast<uint64_t>(m);
    InitInstr(prog.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    InitInstr(prog.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
    prog.instructions[3].imm_i64 = static_cast<int64_t>(kNullDictCodeU32);
    prog.instructions[3].imm_u64 = static_cast<uint64_t>(kNullDictCodeU32);
    InitInstr(prog.instructions[4], TENZZA_EOP_CASE_WHEN, 4u, 2u, 0u, 3u, TENZZA_DTYPE_U32);

    DeviceColumn out_col =
        AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, n, 0ULL, false, device_id);
    TenzzaColumnView dst_view = out_col.MakeMutableView();
    dst_view.d_valid_bits = nullptr;
    dst_view.has_nulls = 0u;
    RunInternalExprVm(prog, &raw_in, 1u, dst_view, device_id);
    out_col.row_count = n;
    out_col.has_nulls = false;
    norm_out = std::move(out_col);
    return true;
}

} // namespace

bool PrepareLocalDictWeightsOnGpu(const DeviceColumn &src_col,
                                  const uint64_t *d_filter_bitmask_or_null,
                                  uint64_t row_count,
                                  uint64_t max_entries_cap,
                                  bool allow_streaming,
                                  uint64_t stream_chunk_bytes,
                                  TenzzaLocalDictWeightsPlan &plan_out,
                                  ScopedLocalDictWeightsHandle &handle_out,
                                  int32_t device_id) {
    handle_out.Reset();
    std::memset(&plan_out, 0, sizeof(plan_out));

    if (device_id != 0 || src_col.device_id != 0 || src_col.dtype != TENZZA_DTYPE_VARCHAR ||
        src_col.host_source || !src_col.IsDirectStoreRef() ||
        src_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        !HasBinaryCollationLocal(src_col.logical_type) || src_col.ref_table_rows != row_count ||
        row_count == 0ULL || max_entries_cap == 0ULL) {
        return false;
    }

    const TenzzaLocalDictWeightsAPI *api = NativeEngineBackend::LocalDictWeightsAPI();
    if (!api || !api->Complete()) {
        return false;
    }

    if (allow_streaming) {
        uint64_t eff_chunk =
            (stream_chunk_bytes > 0ULL) ? stream_chunk_bytes : kDefaultStreamChunkBytes;
        const uint64_t live_hr = QueryLiveArbitratorHeadroomLocal(device_id);
        if (live_hr != std::numeric_limits<uint64_t>::max()) {
            const uint64_t safe_hr = (live_hr * 3ULL) / 4ULL;
            const uint64_t chunk_cap = std::max<uint64_t>(64ULL << 10, safe_hr / 2ULL);
            if (chunk_cap < eff_chunk) eff_chunk = chunk_cap;
        }
        plan_out._pad[0] = 1u;
        plan_out.out_bytes = eff_chunk;
    }

    void *raw_handle = nullptr;
    const int32_t rc =
        api->prepare(src_col.ref_table_hash, src_col.ref_table_rows, src_col.ref_col_idx,
                     d_filter_bitmask_or_null, row_count, max_entries_cap, &plan_out, &raw_handle,
                     device_id);
    // Always wrap raw_handle immediately so even non-zero rc or out_rows == 0 destroys cleanly.
    ScopedLocalDictWeightsHandle scoped(api, raw_handle);
    if (rc != 0) {
        scoped.Reset();
        std::memset(&plan_out, 0, sizeof(plan_out));
        return false;
    }
    handle_out = std::move(scoped);
    return true;
}

bool MaterializeLocalDictWeightsSingleShotOnGpu(const ScopedLocalDictWeightsHandle &handle,
                                                const TenzzaLocalDictWeightsPlan &plan,
                                                const LogicalType &logical_type,
                                                int32_t device_id,
                                                WeightedDomainChunk &out) {
    if (plan._pad[0] != 0u) {
        return false;
    }
    if (plan.out_rows == 0ULL) {
        out = MakeEmptyWeightedChunk(logical_type, device_id);
        return true;
    }
    return MaterializeWeightedChunkBuffersOnGpu(handle, logical_type, plan.out_rows, plan.out_bytes,
                                                plan.out_has_nulls != 0u, device_id, out);
}

int32_t NextLocalDictWeightsStreamChunkOnGpu(const ScopedLocalDictWeightsHandle &handle,
                                             const LogicalType &logical_type,
                                             int32_t device_id,
                                             WeightedDomainChunk &out) {
    if (!handle || !handle.Api() || handle.Api()->materialize == nullptr) {
        return -1;
    }
    uint64_t h_meta[3] = {0ULL, 0ULL, 0ULL};
    const int32_t qrc = handle.Api()->materialize(handle.Get(), nullptr, nullptr, nullptr, nullptr,
                                                  reinterpret_cast<int64_t *>(h_meta), device_id);
    if (qrc == 1) {
        return 1;
    }
    if (qrc != 0) {
        return -1;
    }
    const uint64_t chunk_rows = h_meta[0];
    const uint64_t chunk_bytes = h_meta[1];
    const bool chunk_has_nulls = (h_meta[2] != 0ULL);
    if (chunk_rows == 0ULL) {
        return 1;
    }
    if (!MaterializeWeightedChunkBuffersOnGpu(handle, logical_type, chunk_rows, chunk_bytes,
                                              chunk_has_nulls, device_id, out)) {
        return -1;
    }
    return 0;
}

bool ExtractDictCodedWeightedDomainOnGpu(const DeviceColumn &src_col,
                                         const uint64_t *d_filter_bitmask_or_null,
                                         uint64_t effective_rows,
                                         uint32_t max_dict_card,
                                         int32_t device_id,
                                         WeightedDomainChunk &out) {
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR || src_col.host_source ||
        src_col.IsIndexedStoreRef() || src_col.device_id != device_id || src_col.row_count == 0ULL ||
        !HasBinaryCollationLocal(src_col.logical_type)) {
        return false;
    }
    const bool is_ref = (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    const bool is_td = (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
    if (!is_ref && !is_td) {
        return false;
    }
    if (effective_rows == 0ULL) {
        out = MakeEmptyWeightedChunk(src_col.logical_type, device_id);
        return true;
    }
    const NativeAnalyticalApiTable &aapi = GetNativeAnalyticalApi();
    if (!aapi.HasGroupedAgg()) {
        return false;
    }

    ScopedResidentColPin pin_guard;
    DeviceColumn td;
    if (is_ref) {
        pin_guard.PinIfStoreRef(src_col);
        if (!LiftDictRefToIdentityTransientOnGpu(src_col, device_id, td)) {
            return false;
        }
    } else {
        td = ShareColumn(src_col);
    }

    const uint32_t effective_max_card = std::min<uint32_t>(max_dict_card, 0x7FFFFFFEu);
    if (!td.IsTransientDict() || td.DictCodesPtr() == nullptr || td.dict_cardinality == 0u ||
        td.dict_cardinality > effective_max_card ||
        effective_rows <= static_cast<uint64_t>(td.dict_cardinality) * 4ULL) {
        return false;
    }

    if (!td.dict_is_canonical || !td.dict_valid_bits.Empty() || td.dict_codes.Empty() ||
        (td.valid_bits.Empty() && td.borrowed_valid_bits != nullptr)) {
        td.dict_is_canonical = false;
        td = CanonicalizeTransientDictOnGpu(td, device_id);
        if (!td.IsTransientDict() || td.DictCodesPtr() == nullptr ||
            td.dict_cardinality > effective_max_card ||
            (td.dict_cardinality > 0u &&
             effective_rows <= static_cast<uint64_t>(td.dict_cardinality) * 4ULL)) {
            return false;
        }
    }

    DeviceColumn norm_codes;
    if (!NormalizeDictCodesToSentinelU32OnGpu(td, device_id, norm_codes)) {
        return false;
    }

    const uint32_t m = td.dict_cardinality;
    const uint64_t cap = static_cast<uint64_t>(m) + 1ULL;

    const TenzzaColumnView in_view = norm_codes.MakeView();
    TenzzaTableDesc in_desc;
    std::memset(&in_desc, 0, sizeof(in_desc));
    in_desc.num_cols = 1u;
    in_desc.row_count = norm_codes.row_count;
    in_desc.cols = &in_view;

    TenzzaAggKeySpec ks;
    std::memset(&ks, 0, sizeof(ks));
    ks.col_idx = 0u;

    TenzzaAggSpec as;
    std::memset(&as, 0, sizeof(as));
    as.agg_op = TENZZA_AGG_OP_COUNT_STAR;
    as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = 1u;
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.ndv_hint = cap;
    plan.keys = &ks;
    plan.aggs = &as;
    plan.d_global_filter_bitmask_or_null = d_filter_bitmask_or_null;

    DeviceColumn out_keys =
        AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, cap, 0ULL, true, device_id);
    DeviceColumn out_weights =
        AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true, device_id);
    TenzzaColumnView okv = out_keys.MakeMutableView();
    TenzzaColumnView oav = out_weights.MakeMutableView();

    TenzzaAggResultDesc res;
    std::memset(&res, 0, sizeof(res));
    res.capacity_groups = cap;
    res.out_key_cols = &okv;
    res.out_agg_cols = &oav;

    const int32_t rc = aapi.agg_eval(&in_desc, &plan, &res, device_id);
    if (rc != TENZZA_AGG_OK) {
        return false;
    }

    const uint64_t g = res.out_num_groups;
    if (g == 0ULL) {
        out = MakeEmptyWeightedChunk(src_col.logical_type, device_id);
        return true;
    }

    DeviceColumn vals;
    if (m == 0u) {
        vals = MakeAllNullColumnOnGpu(src_col.logical_type, g, device_id);
    } else {
        DeviceColumn dict_flat;
        dict_flat.logical_type = td.logical_type;
        dict_flat.dtype = TENZZA_DTYPE_VARCHAR;
        dict_flat.row_count = static_cast<uint64_t>(m);
        dict_flat.byte_count = td.byte_count;
        dict_flat.has_nulls = !td.dict_valid_bits.Empty();
        dict_flat.device_id = device_id;
        dict_flat.storage_kind = TENZZA_STORAGE_FLAT;
        dict_flat.data = td.data.Share();
        dict_flat.offsets = td.offsets.Share();
        dict_flat.lengths = td.lengths.Share();
        if (!td.dict_valid_bits.Empty()) {
            dict_flat.valid_bits = td.dict_valid_bits.Share();
        }
        if (dict_flat.lengths.Empty() && !dict_flat.offsets.Empty()) {
            EnsureVarcharLengthsOnGpu(dict_flat, device_id);
        }
        vals = GatherColumn(dict_flat, reinterpret_cast<const int32_t *>(out_keys.data.As<uint32_t>()),
                            g, /*allow_null_sentinel=*/true, device_id);
    }

    out_weights.row_count = g;
    out_weights.valid_bits.Reset();
    out_weights.has_nulls = false;

    out.values = std::move(vals);
    out.weights = std::move(out_weights);
    out.row_count = g;
    out.has_nulls = out.values.has_nulls;
    return true;
}

} // namespace tenzza
} // namespace duckdb
