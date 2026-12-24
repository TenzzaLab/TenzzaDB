// SPDX-License-Identifier: Apache-2.0
// Fast Pinned D2H DataChunk result materialization & SC-18c Capped Direct DuckDB
// `DictionaryVector` emission (`kMaxDictVectorEntries = 65536`, `kMaxDictVectorBytes = 4 MiB`)
// with over-cap flat pinned double-buffered D2H fallback and telemetry accounting.
// Strict -std=c++11; ZERO optimizer/ includes.

#include "executor/result_emit.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/operators/scan_source.hpp"
#include "planner/column_type.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kFastPinnedD2HMinRows = 4096ULL;
static const uint64_t kEmitSlabRows = 65536ULL;
static const uint32_t kMaxDictVectorEntries = 65536u;
static const uint64_t kMaxDictVectorBytes = 4ULL << 20; // 4 MiB

thread_local DictVectorEmitTelemetry *g_tl_dict_emit_observer = nullptr;
thread_local DirectResultEmitCursor *g_tl_direct_emit_cursor = nullptr;
thread_local bool *g_tl_direct_emit_active = nullptr;

void RecordDictMetric(DictVectorEmitTelemetry *target_opt, bool overcap) {
    auto inc = [&](DictVectorEmitTelemetry *t) {
        if (!t) return;
        if (overcap) ++t->dict_vector_overcap_fallbacks;
        else ++t->dict_vector_cols_emitted;
    };
    inc(target_opt);
    if (g_tl_dict_emit_observer != target_opt) inc(g_tl_dict_emit_observer);
}

void ThrowIfD2HCancelled(const ClientContext &ctx, uint64_t cancel_tok, const PrimitivesApiTable &papi) {
    if (ctx.interrupted ||
        (cancel_tok != 0ULL && papi.cancel_token_is_cancelled && papi.cancel_token_is_cancelled(cancel_tok) != 0)) {
        throw InterruptException();
    }
}

void CopyBatchD2H(const PrimitivesApiTable &papi, int32_t device_id, uint64_t cancel_tok,
                  std::vector<void *> &h_dsts, std::vector<const void *> &d_srcs,
                  std::vector<uint64_t> &bytes_arr, const char *label) {
    if (h_dsts.empty()) return;
    if (papi.HasPinnedD2HBatchApi()) {
        const int32_t rc = papi.memcpy_d2h_pinned_batch(device_id, &h_dsts[0], &d_srcs[0], &bytes_arr[0],
                                                        static_cast<uint32_t>(h_dsts.size()), cancel_tok);
        if (rc == TENZZA_PRIM_ERR_CANCELLED) throw InterruptException();
        CheckPrimStatus(rc, label);
        return;
    }
    for (size_t i = 0u; i < h_dsts.size(); ++i) {
        CheckPrimStatus(papi.memcpy_d2h(h_dsts[i], d_srcs[i], bytes_arr[i], device_id), label);
    }
}

bool IsTransientDictEligibleUnderCap(const DeviceColumn &col, const LogicalType &dst_type) {
    if (!col.IsTransientDict() || col.dtype != TENZZA_DTYPE_VARCHAR ||
        col.logical_type != dst_type || dst_type.id() != LogicalTypeId::VARCHAR ||
        !col.indexed_row_ids.Empty() || col.dict_cardinality == 0u ||
        col.dict_cardinality > kMaxDictVectorEntries ||
        col.byte_count > kMaxDictVectorBytes || col.DictCodesPtr() == nullptr ||
        col.offsets.Empty()) {
        return false;
    }
    const uint64_t card = static_cast<uint64_t>(col.dict_cardinality);
    const uint64_t need_offs = (card + (col.lengths.Empty() ? 1ULL : 0ULL)) * sizeof(uint32_t);
    if (col.offsets.SizeBytes() < need_offs) return false;
    if (!col.lengths.Empty() && col.lengths.SizeBytes() < card * sizeof(uint32_t)) return false;
    if (col.byte_count > 0ULL && (col.data.Empty() || col.data.SizeBytes() < col.byte_count)) return false;
    return true;
}

bool IsTransientDictOverCap(const DeviceColumn &col) {
    return col.IsTransientDict() && col.dtype == TENZZA_DTYPE_VARCHAR &&
           (col.dict_cardinality > kMaxDictVectorEntries || col.byte_count > kMaxDictVectorBytes);
}

bool IsFlatColumnSupportedForPinnedD2H(const DeviceColumn &col, const LogicalType &dst_type, uint64_t expected_rows) {
    if (!col.IsFlat() || col.IsNativeNested() || col.row_count != expected_rows ||
        col.logical_type != dst_type || dst_type.id() == LogicalTypeId::SQLNULL) return false;
    const ColumnTypeInfo info = ResolveColumnType(col.logical_type);
    if (!info.Supported() || info.dtype != col.dtype || info.encoding == ColumnValueEncoding::NESTED) return false;
    if (col.dtype == TENZZA_DTYPE_VARCHAR) return col.byte_count == 0ULL || (!col.offsets.Empty() && !col.data.Empty());
    return DTypeElementBytes(col.dtype) > 0ULL && !col.data.Empty();
}

const DeviceColumn &GetEffectiveCursorColumn(const DirectResultEmitCursor &cur, size_t c) {
    return (c < cur.has_override.size() && cur.has_override[c]) ? cur.materialized_overrides[c] : cur.table.columns[c];
}

void PopulateDictVectorCache(const PrimitivesApiTable &papi, int32_t device_id, uint64_t cancel_tok,
                             size_t col_idx, const DeviceColumn &col, DirectDictColumnCache &dc) {
    const uint32_t card = col.dict_cardinality;
    const bool has_dval = !col.dict_valid_bits.Empty();
    const bool has_lens = !col.lengths.Empty();
    const bool needs_null = true;
    const uint32_t dict_size = card + 1u;

    std::vector<uint32_t> h_offs(static_cast<size_t>(card) + 1u, 0u);
    std::vector<uint32_t> h_lens;
    std::vector<char> h_chars(static_cast<size_t>(col.byte_count));
    std::vector<uint64_t> h_dval;
    std::vector<void *> hd; std::vector<const void *> ds; std::vector<uint64_t> bs;
    auto push = [&](void *h, const void *d, uint64_t b) { hd.push_back(h); ds.push_back(d); bs.push_back(b); };
    const uint64_t off_bytes = (static_cast<uint64_t>(card) + (has_lens ? 0ULL : 1ULL)) * sizeof(uint32_t);
    push(h_offs.data(), col.offsets.As<uint32_t>(), off_bytes);
    if (has_lens) {
        h_lens.resize(static_cast<size_t>(card), 0u);
        push(h_lens.data(), col.lengths.As<uint32_t>(), static_cast<uint64_t>(card) * sizeof(uint32_t));
    }
    if (col.byte_count > 0ULL) push(h_chars.data(), col.data.As<uint8_t>(), col.byte_count);
    if (has_dval) {
        const uint64_t dw = BitmaskWordCount(card);
        h_dval.resize(static_cast<size_t>(dw), ~0ULL);
        push(h_dval.data(), col.dict_valid_bits.As<uint64_t>(), dw * sizeof(uint64_t));
    }
    CopyBatchD2H(papi, device_id, cancel_tok, hd, ds, bs, "EmitDictVector:dict_payload");

    auto dict_vec = make_uniq<Vector>(col.logical_type, static_cast<idx_t>(dict_size));
    string_t *dst_strs = FlatVector::GetData<string_t>(*dict_vec);
    ValidityMask &dict_vm = FlatVector::Validity(*dict_vec);
    for (uint32_t k = 0u; k < card; ++k) {
        if (has_dval && ((h_dval[k >> 6u] >> (k & 63u)) & 1ULL) == 0ULL) {
            dst_strs[k] = string_t();
            dict_vm.SetInvalid(static_cast<idx_t>(k)); continue;
        }
        const uint32_t ss = std::min<uint32_t>(h_offs[k], static_cast<uint32_t>(col.byte_count));
        const uint32_t raw_len = has_lens
                                     ? h_lens[k]
                                     : ((h_offs[k + 1u] >= ss && h_offs[k + 1u] <= col.byte_count) ? (h_offs[k + 1u] - ss) : 0u);
        const uint32_t len = std::min<uint32_t>(raw_len, static_cast<uint32_t>(col.byte_count) - ss);
        dst_strs[k] = len ? StringVector::AddString(*dict_vec, h_chars.data() + ss, len)
                          : StringVector::AddString(*dict_vec, "", 0u);
    }
    dst_strs[card] = string_t();
    dict_vm.SetInvalid(static_cast<idx_t>(card));

    dc.is_dict_emitted = true; dc.dict_cardinality = card; dc.dict_size = dict_size;
    dc.null_slot = card; dc.needs_null_slot = needs_null;
    dc.dict_id = "tenzza_dict_" + std::to_string(col.offsets.AllocId()) + "_" + std::to_string(col_idx);
    dc.dict_vec = std::move(dict_vec);
}

void RefillPinnedEmitSlab(ClientContext &ctx, DirectResultEmitCursor &cur) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    ThrowIfD2HCancelled(ctx, cur.cancel_token_handle, papi);
    const uint64_t slab_off = cur.slab_base_row + cur.slab_row_count;
    if (slab_off >= cur.total_rows) {
        cur.slab_base_row = cur.total_rows; cur.slab_row_count = 0ULL; cur.slab_local_pos = 0ULL; return;
    }
    const uint64_t slab_rows = std::min<uint64_t>(kEmitSlabRows, cur.total_rows - slab_off);
    const size_t ncols = cur.table.columns.size();
    const int32_t dev_i32 = static_cast<int32_t>(cur.device_id);
    std::vector<void *> hd; std::vector<const void *> ds; std::vector<uint64_t> bs;
    auto push = [&](void *h, const void *d, uint64_t b) { hd.push_back(h); ds.push_back(d); bs.push_back(b); };

    for (size_t c = 0u; c < ncols; ++c) {
        const DeviceColumn &col = GetEffectiveCursorColumn(cur, c);
        HostColumnSlab &sl = cur.slabs[c];
        DirectDictColumnCache &dc = cur.dict_caches[c];
        sl.logical_type = col.logical_type; sl.dtype = col.dtype; sl.row_count = slab_rows;
        sl.slab_base_row = slab_off; sl.is_sqlnull = false; sl.is_native_nested = false;
        sl.storage_kind = TENZZA_STORAGE_FLAT;
        sl.is_varchar = (!dc.is_dict_emitted && col.dtype == TENZZA_DTYPE_VARCHAR);

        const uint64_t *d_vbits = col.has_nulls ? col.ValidBitsPtr() : nullptr;
        sl.check_valid = (d_vbits != nullptr);
        if (sl.check_valid) {
            sl.first_valid_word = slab_off >> 6u;
            const uint64_t nw = ((slab_off + slab_rows - 1ULL) >> 6u) - sl.first_valid_word + 1ULL;
            sl.valid_bits.resize(static_cast<size_t>(nw));
            push(sl.valid_bits.data(), d_vbits + sl.first_valid_word, nw * sizeof(uint64_t));
        } else sl.valid_bits.clear();

        if (dc.is_dict_emitted) {
            dc.slab_codes.resize(static_cast<size_t>(slab_rows));
            push(dc.slab_codes.data(), col.DictCodesPtr() + slab_off, slab_rows * sizeof(uint32_t));
        } else if (sl.is_varchar) {
            sl.raw_bytes.clear();
            if (col.byte_count > 0ULL && !col.offsets.Empty()) {
                sl.varchar_offsets.resize(static_cast<size_t>(slab_rows + 1ULL));
                push(sl.varchar_offsets.data(), col.offsets.As<uint32_t>() + slab_off, (slab_rows + 1ULL) * sizeof(uint32_t));
            } else { sl.varchar_offsets.clear(); sl.varchar_chars.clear(); }
        } else {
            sl.varchar_offsets.clear(); sl.varchar_chars.clear();
            const uint64_t esz = DTypeElementBytes(col.dtype), blen = slab_rows * esz;
            sl.raw_bytes.resize(static_cast<size_t>(blen));
            push(sl.raw_bytes.data(), col.data.As<uint8_t>() + (slab_off * esz), blen);
        }
    }
    CopyBatchD2H(papi, dev_i32, cur.cancel_token_handle, hd, ds, bs, "EmitDeviceTableMorsel:phase1");

    hd.clear(); ds.clear(); bs.clear();
    for (size_t c = 0u; c < ncols; ++c) {
        HostColumnSlab &sl = cur.slabs[c];
        if (!sl.is_varchar || sl.varchar_offsets.empty()) continue;
        sl.varchar_base_off = sl.varchar_offsets[0];
        const uint32_t end_off = sl.varchar_offsets[static_cast<size_t>(slab_rows)];
        const uint32_t span = (end_off >= sl.varchar_base_off) ? (end_off - sl.varchar_base_off) : 0u;
        sl.varchar_chars.resize(span);
        if (span > 0u) push(sl.varchar_chars.data(), GetEffectiveCursorColumn(cur, c).data.As<uint8_t>() + sl.varchar_base_off, span);
    }
    CopyBatchD2H(papi, dev_i32, cur.cancel_token_handle, hd, ds, bs, "EmitDeviceTableMorsel:phase2");
    cur.slab_base_row = slab_off; cur.slab_row_count = slab_rows; cur.slab_local_pos = 0ULL;
}

} // namespace

ScopedDictVectorEmitObserver::ScopedDictVectorEmitObserver(DictVectorEmitTelemetry *target)
    : prev_(g_tl_dict_emit_observer) { g_tl_dict_emit_observer = target; }
ScopedDictVectorEmitObserver::~ScopedDictVectorEmitObserver() { g_tl_dict_emit_observer = prev_; }

ScopedDirectEmitCursorTarget::ScopedDirectEmitCursorTarget(DirectResultEmitCursor *cursor_target, bool *active_flag)
    : prev_cursor_(g_tl_direct_emit_cursor), prev_active_(g_tl_direct_emit_active) {
    g_tl_direct_emit_cursor = cursor_target;
    g_tl_direct_emit_active = active_flag;
}
ScopedDirectEmitCursorTarget::~ScopedDirectEmitCursorTarget() {
    g_tl_direct_emit_cursor = prev_cursor_;
    g_tl_direct_emit_active = prev_active_;
}

void InitializeDirectResultEmitCursor(ClientContext &ctx, DeviceTable &&table, DeviceId device_id,
                                      uint64_t cancel_tok, const vector<LogicalType> &out_types,
                                      DirectResultEmitCursor &cur, DictVectorEmitTelemetry *tel_opt) {
    cur = DirectResultEmitCursor();
    cur.device_id = device_id; cur.cancel_token_handle = cancel_tok; cur.out_types = out_types;
    const int32_t dev_i32 = static_cast<int32_t>(device_id);
    if (table.has_filter_bitmask) table = CompactFilteredTableOnGpu(table, dev_i32);
    cur.total_rows = table.row_count; cur.table = std::move(table); cur.active = true;
    const size_t ncols = cur.table.columns.size();
    if (cur.total_rows == 0ULL || ncols == 0u || out_types.size() != ncols) {
        cur.use_fast_pinned = false; return;
    }
    cur.materialized_overrides.resize(ncols);
    cur.has_override.assign(ncols, 0u);
    cur.dict_caches.resize(ncols);
    cur.slabs.resize(ncols);

    bool any_dict = false, all_fast = true;
    for (size_t c = 0u; c < ncols; ++c) {
        const DeviceColumn &col = cur.table.columns[c];
        if (col.row_count != cur.total_rows) { all_fast = false; break; }
        if (col.IsTransientDict()) {
            any_dict = true;
            if (!IsTransientDictEligibleUnderCap(col, out_types[c])) {
                if (IsTransientDictOverCap(col)) RecordDictMetric(tel_opt, true);
                cur.materialized_overrides[c] = MaterializeTransientDictToFlatOnGpu(col, dev_i32);
                cur.has_override[c] = 1u;
                if (!IsFlatColumnSupportedForPinnedD2H(cur.materialized_overrides[c], out_types[c], cur.total_rows)) {
                    all_fast = false;
                }
            }
        } else if (!IsFlatColumnSupportedForPinnedD2H(col, out_types[c], cur.total_rows)) {
            all_fast = false;
        }
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    cur.use_fast_pinned = all_fast && (any_dict || (papi.HasPinnedD2HBatchApi() && cur.total_rows >= kFastPinnedD2HMinRows));
    if (!cur.use_fast_pinned) return;
    ThrowIfD2HCancelled(ctx, cancel_tok, papi);
    for (size_t c = 0u; c < ncols; ++c) {
        if (!cur.has_override[c] && IsTransientDictEligibleUnderCap(cur.table.columns[c], out_types[c])) {
            PopulateDictVectorCache(papi, dev_i32, cancel_tok, c, cur.table.columns[c], cur.dict_caches[c]);
            RecordDictMetric(tel_opt, false);
        }
    }
}

bool EmitDeviceTableMorselToDataChunk(ClientContext &ctx, DirectResultEmitCursor &cur, DataChunk &out_chunk) {
    if (!cur.active || cur.total_rows == 0ULL) { out_chunk.SetCardinality(0); return false; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t bcap = STANDARD_VECTOR_SIZE;
    const size_t ncols = cur.table.columns.size();

    if (!cur.use_fast_pinned) {
        if (cur.fallback_row_pos >= cur.total_rows) { out_chunk.SetCardinality(0); return false; }
        if ((cur.chunk_counter++ & 7u) == 0u) ThrowIfD2HCancelled(ctx, cur.cancel_token_handle, papi);
        const uint64_t batch = std::min<uint64_t>(bcap, cur.total_rows - cur.fallback_row_pos);
        out_chunk.Reset();
        for (size_t c = 0u; c < ncols; ++c) {
            DownloadColumnToVector(GetEffectiveCursorColumn(cur, c), cur.fallback_row_pos, batch,
                                   static_cast<int32_t>(cur.device_id), out_chunk.data[c]);
        }
        cur.fallback_row_pos += batch;
        out_chunk.SetCardinality(static_cast<idx_t>(batch));
        return true;
    }
    if (cur.slab_local_pos >= cur.slab_row_count) {
        RefillPinnedEmitSlab(ctx, cur);
        if (cur.slab_row_count == 0ULL) { out_chunk.SetCardinality(0); return false; }
    }
    if ((cur.chunk_counter++ & 7u) == 0u) ThrowIfD2HCancelled(ctx, cur.cancel_token_handle, papi);
    const uint64_t loff = cur.slab_local_pos;
    const uint64_t batch = std::min<uint64_t>(bcap, cur.slab_row_count - loff);
    out_chunk.Reset();
    for (size_t c = 0u; c < ncols; ++c) {
        const DirectDictColumnCache &dc = cur.dict_caches[c];
        if (dc.is_dict_emitted && dc.dict_vec) {
            const HostColumnSlab &sl = cur.slabs[c];
            SelectionVector sel(static_cast<idx_t>(batch));
            for (uint64_t r = 0ULL; r < batch; ++r) {
                const uint64_t sidx = loff + r;
                bool valid = true;
                if (sl.check_valid) {
                    const uint64_t gr = sl.slab_base_row + sidx;
                    valid = ((sl.valid_bits[(gr >> 6u) - sl.first_valid_word] >> (gr & 63u)) & 1ULL) != 0ULL;
                }
                const uint32_t code = dc.slab_codes[static_cast<size_t>(sidx)];
                sel.set_index(static_cast<idx_t>(r),
                              (!valid || code >= dc.dict_cardinality)
                                  ? static_cast<sel_t>(dc.needs_null_slot ? dc.null_slot : 0u)
                                  : static_cast<sel_t>(code));
            }
            out_chunk.data[c].Dictionary(*dc.dict_vec, static_cast<idx_t>(dc.dict_size), sel, static_cast<idx_t>(batch));
            DictionaryVector::SetDictionaryId(out_chunk.data[c], dc.dict_id);
        } else {
            CopyHostSlabToVector(cur.slabs[c], loff, batch, out_chunk.data[c]);
        }
    }
    cur.slab_local_pos += batch;
    out_chunk.SetCardinality(static_cast<idx_t>(batch));
    return true;
}

void FastDownloadTableToCollection(ClientContext &ctx, const DeviceTable &src, int32_t device_id,
                                   uint64_t cancel_tok, ColumnDataCollection &out_collection) {
    if (src.row_count == 0ULL) return;
    const vector<LogicalType> &dst_types = out_collection.Types();
    if (dst_types.size() != src.columns.size() || src.has_filter_bitmask || src.columns.empty()) {
        DownloadTableToCollection(ctx, src, device_id, out_collection); return;
    }
    bool any_dict = false, eligible = true;
    for (size_t c = 0u; eligible && c < src.columns.size(); ++c) {
        const DeviceColumn &col = src.columns[c];
        if (col.row_count != src.row_count) { eligible = false; break; }
        if (col.IsTransientDict()) {
            any_dict = true;
            if (col.logical_type != dst_types[c] || dst_types[c].id() != LogicalTypeId::VARCHAR) eligible = false;
        } else if (!IsFlatColumnSupportedForPinnedD2H(col, dst_types[c], src.row_count)) {
            eligible = false;
        }
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!eligible || (!any_dict && (!papi.HasPinnedD2HBatchApi() || src.row_count < kFastPinnedD2HMinRows))) {
        DownloadTableToCollection(ctx, src, device_id, out_collection); return;
    }
    if (g_tl_direct_emit_cursor != nullptr && g_tl_direct_emit_active != nullptr) {
        // Hand off GPU DeviceTable directly as a live streaming DirectResultEmitCursor
        // (zero intermediate ColumnDataCollection copy; GetData streams live DictionaryVectors).
        // Pass cancel_tok = 0ULL because GetData runs after ScopedGpuCancelBridge exits and checks ctx.interrupted.
        InitializeDirectResultEmitCursor(ctx, ShareTable(src), static_cast<DeviceId>(device_id),
                                         0ULL, dst_types, *g_tl_direct_emit_cursor, nullptr);
        *g_tl_direct_emit_active = true;
        return;
    }
    DirectResultEmitCursor cursor;
    InitializeDirectResultEmitCursor(ctx, ShareTable(src), static_cast<DeviceId>(device_id),
                                     cancel_tok, dst_types, cursor, nullptr);
    DataChunk chunk; chunk.Initialize(Allocator::Get(ctx), dst_types);
    ColumnDataAppendState app; out_collection.InitializeAppend(app);
    while (EmitDeviceTableMorselToDataChunk(ctx, cursor, chunk)) out_collection.Append(app, chunk);
}

} // namespace tenzza
} // namespace duckdb
