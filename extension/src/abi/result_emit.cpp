// SPDX-License-Identifier: Apache-2.0
// Polymorphic per-column SC-18c Capped Direct DuckDB `DictionaryVector` emission
// (`kMaxDictVectorEntries = 65536`, `kMaxDictVectorBytes = 4 MiB`) and lazy 64K-slab
// pinned D2H streaming over flat, StoreRef, DeferredLineage, and filtered DeviceTables.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes.

#include "abi/result_emit.hpp"

#include "abi/native_backend.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "plan/column_type.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kEmitSlabRows = 65536ULL;
static const uint32_t kMaxDictVectorEntries = 65536u;
static const uint64_t kMaxDictVectorBytes = 4ULL << 20; // 4 MiB

thread_local DictVectorEmitTelemetry *g_tl_dict_emit_observer = nullptr;
thread_local DirectResultEmitCursor *g_tl_direct_emit_cursor = nullptr;
thread_local bool *g_tl_direct_emit_active = nullptr;

uint64_t NextDictEmitSerial() {
    static std::atomic<uint64_t> counter(1ULL);
    return counter.fetch_add(1ULL, std::memory_order_relaxed);
}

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
    uint64_t total_bytes = 0ULL;
    for (size_t i = 0u; i < bytes_arr.size(); ++i) total_bytes += bytes_arr[i];
    if (total_bytes < (64ULL << 10) && cancel_tok == 0ULL && device_id == 0) {
        if (h_dsts.size() == 1u) {
            CheckPrimStatus(papi.memcpy_d2h(h_dsts[0], d_srcs[0], bytes_arr[0], device_id), label);
            return;
        }
        if (papi.memcpy_d2h_batch != nullptr && h_dsts.size() <= 128u) {
            TenzzaD2HSpan spans[128];
            for (size_t i = 0u; i < h_dsts.size(); ++i) {
                spans[i].host_dst = h_dsts[i];
                spans[i].device_src = d_srcs[i];
                spans[i].bytes = bytes_arr[i];
            }
            CheckPrimStatus(
                papi.memcpy_d2h_batch(spans, static_cast<uint32_t>(h_dsts.size()), device_id), label);
            return;
        }
    }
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

struct SlabComposeKey {
    uint64_t prev_ids_alloc_id;
    uint64_t prev_rows;
    bool prev_sentinel;
    bool operator==(const SlabComposeKey &o) const {
        return prev_ids_alloc_id == o.prev_ids_alloc_id && prev_rows == o.prev_rows &&
               prev_sentinel == o.prev_sentinel;
    }
};

struct SlabComposeKeyHash {
    size_t operator()(const SlabComposeKey &k) const {
        uint64_t h = k.prev_ids_alloc_id ^ (k.prev_rows * 0x9E3779B97F4A7C15ULL);
        if (k.prev_sentinel) h ^= 0x517CC1B727220A95ULL;
        return static_cast<size_t>(h ^ (h >> 32u));
    }
};

typedef std::unordered_map<SlabComposeKey, DeviceBuffer, SlabComposeKeyHash> SlabComposeCache;

const int32_t *ResolveStoreRefRowIdsForSlab(const PrimitivesApiTable &papi, const DeviceColumn &col,
                                            uint64_t slab_off, uint64_t slab_rows,
                                            bool has_filter_ids, const int32_t *slab_filter_ids,
                                            DeviceBuffer &shared_arange, SlabComposeCache &compose_cache,
                                            int32_t dev_i32, bool &allow_sentinel_out, bool &ok_out) {
    ok_out = true;
    if (!has_filter_ids) {
        if (col.IsIndexedStoreRef()) {
            allow_sentinel_out = col.indexed_allow_null_sentinel;
            return col.indexed_row_ids.As<int32_t>() + slab_off;
        }
        allow_sentinel_out = false;
        if (slab_off == 0ULL) return nullptr;
        if (shared_arange.Empty()) {
            shared_arange = MakeArangeI32OnGpu(static_cast<int64_t>(slab_off), slab_rows, dev_i32);
        }
        return shared_arange.As<int32_t>();
    }
    if (!col.IsIndexedStoreRef()) {
        allow_sentinel_out = false;
        return slab_filter_ids;
    }
    allow_sentinel_out = col.indexed_allow_null_sentinel;
    SlabComposeKey key;
    key.prev_ids_alloc_id = col.indexed_row_ids.AllocId();
    key.prev_rows = col.row_count;
    key.prev_sentinel = col.indexed_allow_null_sentinel;
    SlabComposeCache::iterator it = compose_cache.find(key);
    if (it != compose_cache.end()) {
        return it->second.As<int32_t>();
    }
    if (papi.compose_row_ids == nullptr) {
        ok_out = false;
        return nullptr;
    }
    DeviceBuffer composed(slab_rows * sizeof(int32_t), dev_i32);
    CheckPrimStatus(
        papi.compose_row_ids(col.indexed_row_ids.As<int32_t>(), col.row_count, slab_filter_ids,
                             slab_rows, 0u, composed.As<int32_t>(), dev_i32),
        "DirectResultEmitCursor:compose_row_ids");
    auto ins = compose_cache.emplace(key, std::move(composed));
    return ins.first->second.As<int32_t>();
}

typedef int32_t (*TenzzaEmitTransientDictFn)(const TenzzaColumnView *,
                                             const TenzzaTransientDictOpDesc *, uint32_t, uint8_t,
                                             TenzzaColumnView *, uint8_t *, int32_t);

TenzzaEmitTransientDictFn ResolveEmitTransientDictFn() {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.library_path.empty()) return nullptr;
#if !defined(_WIN32)
    static std::mutex mu;
    static std::string cached_path;
    static TenzzaEmitTransientDictFn cached_fn = nullptr;
    std::lock_guard<std::mutex> guard(mu);
    if (cached_path != papi.library_path) {
        cached_path = papi.library_path;
        cached_fn = nullptr;
        void *h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (h != nullptr) {
            void *raw = dlsym(h, "tenzza_expr_eval_transient_dict_string");
            if (raw != nullptr) std::memcpy(&cached_fn, &raw, sizeof(cached_fn));
            (void)dlclose(h);
        } else {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (h != nullptr) {
                void *raw = dlsym(h, "tenzza_expr_eval_transient_dict_string");
                if (raw != nullptr) std::memcpy(&cached_fn, &raw, sizeof(cached_fn));
            }
        }
    }
    return cached_fn;
#else
    return nullptr;
#endif
}

bool LiftStoreRefSlabToTransientDict(const DeviceColumn &col, const int32_t *d_ids,
                                     uint64_t slab_rows, bool allow_sentinel, int32_t dev_i32,
                                     DeviceColumn &out_td, int32_t &rc_out,
                                     bool &api_available_out) {
    api_available_out = false;
    rc_out = TENZZA_EXPR_ERR_UNSUPPORTED;
    if (dev_i32 != 0 || col.device_id != 0 || slab_rows == 0ULL || col.IsDeferredLineage() ||
        col.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    const bool is_dict_ref = (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    const bool is_native_ref = (col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF);
    if (!is_dict_ref && !is_native_ref) return false;

    const TenzzaEmitTransientDictFn eval_td_fn = ResolveEmitTransientDictFn();
    if (eval_td_fn == nullptr) return false;
    api_available_out = true;

    TenzzaColumnView src_view = col.MakeBaseStoreView();
    src_view.row_count = slab_rows;
    src_view.d_indexed_row_ids = d_ids;
    src_view.indexed_allow_null_sentinel = allow_sentinel ? 1u : 0u;

    TenzzaTransientDictOpDesc id_op;
    std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = TENZZA_TDICT_OP_IDENTITY;
    id_op.param0 = static_cast<int64_t>(kMaxDictVectorEntries);

    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    uint8_t owns_codes = 0u;
    rc_out = eval_td_fn(&src_view, &id_op, 1u, 0u, &dst_view, &owns_codes, dev_i32);
    if (rc_out != TENZZA_EXPR_OK) return false;
    return AdoptIdentityTransientDictView(col, src_view, dst_view, owns_codes, slab_rows, dev_i32,
                                          out_td);
}

void CollectStoreRefColsRecursive(const DeviceColumn &col,
                                  std::vector<std::pair<uint64_t, uint32_t>> &out) {
    if (col.IsGpuColumnStoreRef() && col.ref_table_hash != 0ULL) {
        out.push_back(std::make_pair(col.ref_table_hash, col.ref_col_idx));
    }
    for (size_t i = 0u; i < col.nested_children.size(); ++i) {
        CollectStoreRefColsRecursive(col.nested_children[i], out);
    }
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
    std::vector<void *> hd;
    std::vector<const void *> ds;
    std::vector<uint64_t> bs;
    auto push = [&](void *h, const void *d, uint64_t b) {
        if (b == 0ULL) return;
        hd.push_back(h);
        ds.push_back(d);
        bs.push_back(b);
    };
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
            dict_vm.SetInvalid(static_cast<idx_t>(k));
            continue;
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

    dc.is_dict_emitted = true;
    dc.dict_cardinality = card;
    dc.dict_size = dict_size;
    dc.null_slot = card;
    dc.needs_null_slot = needs_null;
    dc.dict_id = "tenzza_dict_" + std::to_string(NextDictEmitSerial()) + "_" + std::to_string(col_idx);
    dc.dict_vec = std::move(dict_vec);
}

bool IsTableEligibleForDirectCursor(const DeviceTable &src, const vector<LogicalType> &dst_types) {
    const size_t ncols = src.columns.size();
    if (ncols == 0u || dst_types.size() != ncols) return false;
    for (size_t c = 0u; c < ncols; ++c) {
        const DeviceColumn &col = src.columns[c];
        if (col.host_source != nullptr || col.row_count != src.row_count ||
            col.logical_type != dst_types[c]) {
            return false;
        }
    }
    return true;
}

void RefillPinnedEmitSlab(ClientContext &ctx, DirectResultEmitCursor &cur) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    ThrowIfD2HCancelled(ctx, cur.cancel_token_handle, papi);
    const uint64_t slab_off = cur.slab_base_row + cur.slab_row_count;
    if (slab_off >= cur.total_rows) {
        cur.slab_base_row = cur.total_rows;
        cur.slab_row_count = 0ULL;
        cur.slab_local_pos = 0ULL;
        return;
    }
    const uint64_t slab_rows = std::min<uint64_t>(kEmitSlabRows, cur.total_rows - slab_off);
    const size_t ncols = cur.table.columns.size();
    const int32_t dev_i32 = static_cast<int32_t>(cur.device_id);
    const int32_t *slab_filter_ids =
        cur.has_filter_ids ? (cur.filter_row_ids.As<int32_t>() + slab_off) : nullptr;

    // 1. Batch-materialize all SLAB_MATERIALIZE columns for THIS 64K slab ONCE on GPU.
    DeviceTable mat_slab;
    std::vector<int32_t> col_to_mat_slot(ncols, -1);
    if (!cur.slab_mat_cols.empty()) {
        if (cur.has_filter_ids) {
            mat_slab = GatherTableProjected(cur.table, cur.slab_mat_cols, nullptr, slab_filter_ids,
                                            slab_rows, false, dev_i32, /*force_materialize=*/true);
            for (size_t k = 0u; k < cur.slab_mat_cols.size(); ++k) {
                col_to_mat_slot[static_cast<size_t>(cur.slab_mat_cols[k])] = static_cast<int32_t>(k);
                if (mat_slab.columns[k].IsTransientDict()) {
                    mat_slab.columns[k] =
                        MaterializeTransientDictToFlatOnGpu(mat_slab.columns[k], dev_i32);
                }
            }
        } else {
            DeviceTable sub;
            sub.row_count = cur.table.row_count;
            sub.device_id = dev_i32;
            sub.columns.reserve(cur.slab_mat_cols.size());
            for (size_t k = 0u; k < cur.slab_mat_cols.size(); ++k) {
                const size_t c = static_cast<size_t>(cur.slab_mat_cols[k]);
                col_to_mat_slot[c] = static_cast<int32_t>(k);
                sub.columns.push_back(ShareColumn(cur.table.columns[c]));
            }
            mat_slab = MaterializeTableSliceOnGpu(sub, slab_off, slab_rows, dev_i32, nullptr);
        }
    }

    // 2. Keep all per-slab GPU buffers alive until AFTER CopyBatchD2H phase 1 & 2.
    std::vector<DeviceColumn> dict_slab_tmps(ncols);
    DeviceBuffer shared_arange;
    SlabComposeCache compose_cache;
    std::vector<const DeviceColumn *> src_cols(ncols, nullptr);

    std::vector<void *> hd;
    std::vector<const void *> ds;
    std::vector<uint64_t> bs;
    auto push = [&](void *h, const void *d, uint64_t b) {
        if (b == 0ULL) return;
        hd.push_back(h);
        ds.push_back(d);
        bs.push_back(b);
    };

    for (size_t c = 0u; c < ncols; ++c) {
        const ResultEmitColumnMode mode = cur.col_modes[c];
        const DeviceColumn &orig_col = cur.table.columns[c];
        HostColumnSlab &sl = cur.slabs[c];
        DirectDictColumnCache &dc = cur.dict_caches[c];

        if (mode == ResultEmitColumnMode::SQLNULL) {
            sl.logical_type = orig_col.logical_type;
            sl.dtype = orig_col.dtype;
            sl.row_count = slab_rows;
            sl.slab_base_row = 0ULL;
            sl.first_valid_word = 0ULL;
            sl.check_valid = false;
            sl.is_sqlnull = true;
            sl.is_varchar = false;
            sl.is_native_nested = false;
            sl.storage_kind = TENZZA_STORAGE_FLAT;
            sl.valid_bits.clear();
            sl.raw_bytes.clear();
            sl.varchar_offsets.clear();
            sl.varchar_chars.clear();
            continue;
        }
        if (mode == ResultEmitColumnMode::NATIVE_NESTED ||
            mode == ResultEmitColumnMode::FALLBACK_DIRECT) {
            if (cur.has_filter_ids) {
                DeviceColumn gathered =
                    GatherColumn(orig_col, slab_filter_ids, slab_rows, false, dev_i32);
                DownloadColumnSlabToHost(gathered, 0ULL, slab_rows, dev_i32, sl);
            } else {
                DownloadColumnSlabToHost(orig_col, slab_off, slab_rows, dev_i32, sl);
            }
            continue;
        }

        const DeviceColumn *eff_col = nullptr;
        uint64_t col_off = 0ULL;
        if (mode == ResultEmitColumnMode::FLAT_PINNED) {
            eff_col = &orig_col;
            col_off = slab_off;
        } else if (mode == ResultEmitColumnMode::SLAB_MATERIALIZE) {
            eff_col = &mat_slab.columns[static_cast<size_t>(col_to_mat_slot[c])];
            col_off = 0ULL;
        } else if (mode == ResultEmitColumnMode::DICT_TRANSIENT) {
            if (cur.has_filter_ids) {
                dict_slab_tmps[c] = GatherTransientDictColumnOnGpu(
                    orig_col, slab_filter_ids, slab_rows, false, dev_i32);
                eff_col = &dict_slab_tmps[c];
                col_off = 0ULL;
            } else {
                eff_col = &orig_col;
                col_off = slab_off;
            }
        } else if (mode == ResultEmitColumnMode::DICT_STORE_REF) {
            if (slab_off == 0ULL && !dc.prelifted_slab0.dict_codes.Empty()) {
                dict_slab_tmps[c] = std::move(dc.prelifted_slab0);
                dc.prelifted_slab0 = DeviceColumn();
            } else {
                bool allow_sent = false;
                bool row_ids_ok = false;
                const int32_t *d_ids = ResolveStoreRefRowIdsForSlab(
                    papi, orig_col, slab_off, slab_rows, cur.has_filter_ids, slab_filter_ids,
                    shared_arange, compose_cache, dev_i32, allow_sent, row_ids_ok);
                if (!row_ids_ok) {
                    throw InternalException(
                        "DirectResultEmitCursor: compose_row_ids unavailable for filtered indexed DICT_STORE_REF slab");
                }
                int32_t lift_rc = 0;
                bool lift_api_avail = false;
                if (!LiftStoreRefSlabToTransientDict(orig_col, d_ids, slab_rows, allow_sent,
                                                     dev_i32, dict_slab_tmps[c], lift_rc,
                                                     lift_api_avail) ||
                    dict_slab_tmps[c].dict_cardinality != dc.dict_cardinality) {
                    throw InternalException(
                        "DirectResultEmitCursor: DICT_STORE_REF slab lift failed (rc=" +
                        std::to_string(lift_rc) + ")");
                }
            }
            eff_col = &dict_slab_tmps[c];
            col_off = 0ULL;
        }

        src_cols[c] = eff_col;
        sl.logical_type = eff_col->logical_type;
        sl.dtype = eff_col->dtype;
        sl.row_count = slab_rows;
        sl.slab_base_row = col_off;
        sl.first_valid_word = 0ULL;
        sl.is_sqlnull = false;
        sl.is_native_nested = false;
        sl.storage_kind = TENZZA_STORAGE_FLAT;
        sl.is_varchar = (!dc.is_dict_emitted && eff_col->dtype == TENZZA_DTYPE_VARCHAR);

        const uint64_t *d_vbits = eff_col->has_nulls ? eff_col->ValidBitsPtr() : nullptr;
        sl.check_valid = (d_vbits != nullptr);
        if (sl.check_valid) {
            sl.first_valid_word = col_off >> 6u;
            const uint64_t nw = ((col_off + slab_rows - 1ULL) >> 6u) - sl.first_valid_word + 1ULL;
            sl.valid_bits.resize(static_cast<size_t>(nw));
            push(sl.valid_bits.data(), d_vbits + sl.first_valid_word, nw * sizeof(uint64_t));
        } else {
            sl.valid_bits.clear();
        }

        if (dc.is_dict_emitted) {
            dc.slab_codes.resize(static_cast<size_t>(slab_rows));
            push(dc.slab_codes.data(), eff_col->DictCodesPtr() + col_off,
                 slab_rows * sizeof(uint32_t));
        } else if (sl.is_varchar) {
            sl.raw_bytes.clear();
            if (eff_col->byte_count > 0ULL && !eff_col->offsets.Empty()) {
                sl.varchar_offsets.resize(static_cast<size_t>(slab_rows + 1ULL));
                push(sl.varchar_offsets.data(), eff_col->offsets.As<uint32_t>() + col_off,
                     (slab_rows + 1ULL) * sizeof(uint32_t));
            } else {
                sl.varchar_offsets.clear();
                sl.varchar_chars.clear();
            }
        } else {
            sl.varchar_offsets.clear();
            sl.varchar_chars.clear();
            const uint64_t esz = DTypeElementBytes(eff_col->dtype);
            const uint64_t blen = slab_rows * esz;
            sl.raw_bytes.resize(static_cast<size_t>(blen));
            push(sl.raw_bytes.data(), eff_col->data.As<uint8_t>() + (col_off * esz), blen);
        }
    }
    CopyBatchD2H(papi, dev_i32, cur.cancel_token_handle, hd, ds, bs, "EmitDeviceTableMorsel:phase1");

    hd.clear();
    ds.clear();
    bs.clear();
    for (size_t c = 0u; c < ncols; ++c) {
        HostColumnSlab &sl = cur.slabs[c];
        if (!sl.is_varchar || sl.varchar_offsets.empty() || src_cols[c] == nullptr) continue;
        sl.varchar_base_off = sl.varchar_offsets[0];
        const uint32_t end_off = sl.varchar_offsets[static_cast<size_t>(slab_rows)];
        const uint32_t span =
            (end_off >= sl.varchar_base_off) ? (end_off - sl.varchar_base_off) : 0u;
        sl.varchar_chars.resize(span);
        if (span > 0u) {
            push(sl.varchar_chars.data(), src_cols[c]->data.As<uint8_t>() + sl.varchar_base_off,
                 span);
        }
    }
    CopyBatchD2H(papi, dev_i32, cur.cancel_token_handle, hd, ds, bs, "EmitDeviceTableMorsel:phase2");
    cur.slab_base_row = slab_off;
    cur.slab_row_count = slab_rows;
    cur.slab_local_pos = 0ULL;
}

} // namespace

DirectEmitStorePinGuard::DirectEmitStorePinGuard() : pinned_cols_() {}

DirectEmitStorePinGuard::~DirectEmitStorePinGuard() noexcept {
    Reset();
}

DirectEmitStorePinGuard::DirectEmitStorePinGuard(DirectEmitStorePinGuard &&other) noexcept
    : pinned_cols_(std::move(other.pinned_cols_)) {
    other.pinned_cols_.clear();
}

DirectEmitStorePinGuard &DirectEmitStorePinGuard::operator=(
    DirectEmitStorePinGuard &&other) noexcept {
    if (this != &other) {
        Reset();
        pinned_cols_ = std::move(other.pinned_cols_);
        other.pinned_cols_.clear();
    }
    return *this;
}

void DirectEmitStorePinGuard::PinTableStoreRefs(const DeviceTable &table) {
    Reset();
    std::vector<std::pair<uint64_t, uint32_t>> refs;
    refs.reserve(table.columns.size());
    for (size_t c = 0u; c < table.columns.size(); ++c) {
        CollectStoreRefColsRecursive(table.columns[c], refs);
    }
    if (refs.empty()) return;
    std::sort(refs.begin(), refs.end());
    refs.erase(std::unique(refs.begin(), refs.end()), refs.end());

    const TenzzaColumnStoreAPI *api = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (!api || !api->set_table_pinned || !api->pinned_bytes) return;
    pinned_cols_.reserve(refs.size());
    for (size_t i = 0u; i < refs.size(); ++i) {
        const uint64_t before = api->pinned_bytes();
        uint64_t after = before;
        const uint32_t cid = refs[i].second;
        if (api->set_table_pinned(refs[i].first, &cid, 1u, 1, &after) == 0 && after > before) {
            pinned_cols_.push_back(refs[i]);
        }
    }
}

void DirectEmitStorePinGuard::Reset() noexcept {
    if (!pinned_cols_.empty()) {
        const TenzzaColumnStoreAPI *api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (api != nullptr && api->set_table_pinned != nullptr) {
            for (size_t i = pinned_cols_.size(); i > 0u; --i) {
                const uint32_t cid = pinned_cols_[i - 1u].second;
                (void)api->set_table_pinned(pinned_cols_[i - 1u].first, &cid, 1u, 0, nullptr);
            }
        }
        pinned_cols_.clear();
    }
}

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
    cur.device_id = device_id;
    cur.cancel_token_handle = cancel_tok;
    cur.out_types = out_types;
    cur.active = true;

    const int32_t dev_i32 = static_cast<int32_t>(device_id);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    ThrowIfD2HCancelled(ctx, cancel_tok, papi);

    if (table.row_count == 0ULL || table.columns.empty() || out_types.size() != table.columns.size()) {
        cur.total_rows = 0ULL;
        cur.use_fast_pinned = false;
        return;
    }

    // Lazy filter_bitmask resolution: compute surviving row IDs ONCE without full-table compaction.
    uint64_t visible_rows = table.row_count;
    if (table.has_filter_bitmask) {
        if (table.has_filter_surviving_count && table.filter_surviving_count == 0ULL) {
            cur.total_rows = 0ULL;
            cur.use_fast_pinned = false;
            return;
        }
        const bool reuse_cached_ids =
            table.device_id == dev_i32 && table.has_filter_surviving_count &&
            !table.filter_surviving_row_ids.Empty() &&
            table.filter_surviving_count <= table.row_count &&
            table.filter_surviving_count * sizeof(uint32_t) <=
                table.filter_surviving_row_ids.SizeBytes();
        if (reuse_cached_ids) {
            visible_rows = table.filter_surviving_count;
            if (visible_rows < table.row_count) {
                cur.filter_row_ids = table.filter_surviving_row_ids.Share();
                cur.has_filter_ids = true;
            }
        } else {
            const uint64_t ids_cap =
                (table.has_filter_surviving_count && table.filter_surviving_count <= table.row_count)
                    ? std::max<uint64_t>(1ULL, table.filter_surviving_count)
                    : table.row_count;
            DeviceBuffer d_ids(ids_cap * sizeof(uint32_t), dev_i32);
            uint64_t surviving = 0ULL;
            CheckPrimStatus(
                papi.select_nonzero(nullptr, table.filter_bitmask.As<uint64_t>(), table.row_count,
                                    d_ids.As<uint32_t>(), &surviving, dev_i32),
                "InitializeDirectResultEmitCursor:select_nonzero");
            visible_rows = surviving;
            if (surviving == 0ULL) {
                cur.total_rows = 0ULL;
                cur.use_fast_pinned = false;
                return;
            }
            if (surviving < table.row_count) {
                cur.filter_row_ids = std::move(d_ids);
                cur.has_filter_ids = true;
            }
        }
    }

    cur.total_rows = visible_rows;
    cur.table = std::move(table);
    // Pin all resident StoreRef columns before any slab-0 lift / compaction allocation, and keep
    // them pinned across lazy 64K-slab GetData pulls until EOF, Reset(), or cursor destruction.
    cur.store_pin_guard.PinTableStoreRefs(cur.table);
    const size_t ncols = cur.table.columns.size();
    if (!IsTableEligibleForDirectCursor(cur.table, out_types)) {
        if (cur.has_filter_ids) {
            cur.table = CompactFilteredTableOnGpu(cur.table, dev_i32);
            cur.filter_row_ids.Reset();
            cur.has_filter_ids = false;
            cur.total_rows = cur.table.row_count;
        }
        cur.use_fast_pinned = false;
        return;
    }

    cur.col_modes.assign(ncols, ResultEmitColumnMode::SLAB_MATERIALIZE);
    cur.dict_caches.resize(ncols);
    cur.slabs.resize(ncols);
    cur.slab_mat_cols.clear();
    cur.use_fast_pinned = true;

    const uint64_t first_slab_rows = std::min<uint64_t>(kEmitSlabRows, cur.total_rows);
    const int32_t *slab0_filter_ids = cur.has_filter_ids ? cur.filter_row_ids.As<int32_t>() : nullptr;
    DeviceBuffer slab0_arange;
    SlabComposeCache slab0_compose_cache;

    // Polymorphic per-column classification: each column independently chooses dict emission,
    // flat pinned D2H, 64K-slab GPU materialization, SQLNULL, or native nested streaming.
    for (size_t c = 0u; c < ncols; ++c) {
        const DeviceColumn &col = cur.table.columns[c];
        const LogicalType &dst_type = out_types[c];

        if (dst_type.id() == LogicalTypeId::SQLNULL) {
            cur.col_modes[c] = ResultEmitColumnMode::SQLNULL;
            continue;
        }
        if (col.IsNativeNested()) {
            cur.col_modes[c] = ResultEmitColumnMode::NATIVE_NESTED;
            continue;
        }
        if (col.IsTransientDict()) {
            if (IsTransientDictEligibleUnderCap(col, dst_type)) {
                ThrowIfD2HCancelled(ctx, cancel_tok, papi);
                PopulateDictVectorCache(papi, dev_i32, cancel_tok, c, col, cur.dict_caches[c]);
                RecordDictMetric(tel_opt, false);
                cur.col_modes[c] = ResultEmitColumnMode::DICT_TRANSIENT;
            } else {
                if (IsTransientDictOverCap(col)) RecordDictMetric(tel_opt, true);
                cur.col_modes[c] = ResultEmitColumnMode::SLAB_MATERIALIZE;
                cur.slab_mat_cols.push_back(static_cast<idx_t>(c));
            }
            continue;
        }
        if (!col.IsDeferredLineage() && col.dtype == TENZZA_DTYPE_VARCHAR &&
            dst_type.id() == LogicalTypeId::VARCHAR &&
            (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
             col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) &&
            dev_i32 == 0) {
            bool allow_sent = false;
            bool row_ids_ok = false;
            const int32_t *d_ids = ResolveStoreRefRowIdsForSlab(
                papi, col, 0ULL, first_slab_rows, cur.has_filter_ids, slab0_filter_ids,
                slab0_arange, slab0_compose_cache, dev_i32, allow_sent, row_ids_ok);
            if (!row_ids_ok) {
                cur.col_modes[c] = ResultEmitColumnMode::SLAB_MATERIALIZE;
                cur.slab_mat_cols.push_back(static_cast<idx_t>(c));
                continue;
            }
            DeviceColumn lifted;
            int32_t lift_rc = 0;
            bool lift_api_avail = false;
            const bool lifted_ok = LiftStoreRefSlabToTransientDict(
                col, d_ids, first_slab_rows, allow_sent, dev_i32, lifted, lift_rc,
                lift_api_avail);
            if (lifted_ok && IsTransientDictEligibleUnderCap(lifted, dst_type)) {
                ThrowIfD2HCancelled(ctx, cancel_tok, papi);
                PopulateDictVectorCache(papi, dev_i32, cancel_tok, c, lifted, cur.dict_caches[c]);
                RecordDictMetric(tel_opt, false);
                // Release dictionary string payload on GPU (already cached in host dict_vec),
                // keeping only the <= 64K slab-0 dict codes + valid_bits until slab 0 D2H completes.
                lifted.data.Reset();
                lifted.offsets.Reset();
                lifted.lengths.Reset();
                lifted.dict_valid_bits.Reset();
                cur.dict_caches[c].prelifted_slab0 = std::move(lifted);
                cur.col_modes[c] = ResultEmitColumnMode::DICT_STORE_REF;
                continue;
            }
            if (lift_api_avail) {
                if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
                    const bool overcap_ok =
                        lifted_ok && (lifted.dict_cardinality > kMaxDictVectorEntries ||
                                      lifted.byte_count > kMaxDictVectorBytes);
                    if (overcap_ok || lift_rc == TENZZA_EXPR_ERR_UNSUPPORTED ||
                        lift_rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
                        RecordDictMetric(tel_opt, true);
                    }
                } else if (lifted_ok && lifted.dict_cardinality > 0u &&
                           (lifted.dict_cardinality > kMaxDictVectorEntries ||
                            lifted.byte_count > kMaxDictVectorBytes)) {
                    RecordDictMetric(tel_opt, true);
                }
            }
            cur.col_modes[c] = ResultEmitColumnMode::SLAB_MATERIALIZE;
            cur.slab_mat_cols.push_back(static_cast<idx_t>(c));
            continue;
        }
        if (col.IsFlat()) {
            if (IsFlatColumnSupportedForPinnedD2H(col, dst_type, cur.table.row_count)) {
                if (cur.has_filter_ids) {
                    cur.col_modes[c] = ResultEmitColumnMode::SLAB_MATERIALIZE;
                    cur.slab_mat_cols.push_back(static_cast<idx_t>(c));
                } else {
                    cur.col_modes[c] = ResultEmitColumnMode::FLAT_PINNED;
                }
            } else {
                cur.col_modes[c] = ResultEmitColumnMode::FALLBACK_DIRECT;
            }
            continue;
        }
        // DeferredLineage, FIXED_COMP_REF, IndexedStoreRef, or non-dict VARCHAR_NATIVE_REF.
        cur.col_modes[c] = ResultEmitColumnMode::SLAB_MATERIALIZE;
        cur.slab_mat_cols.push_back(static_cast<idx_t>(c));
    }
}

bool EmitDeviceTableMorselToDataChunk(ClientContext &ctx, DirectResultEmitCursor &cur, DataChunk &out_chunk) {
    if (!cur.active || cur.total_rows == 0ULL) {
        out_chunk.SetCardinality(0);
        return false;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t bcap = STANDARD_VECTOR_SIZE;
    const size_t ncols = cur.table.columns.size();

    if (!cur.use_fast_pinned) {
        if (cur.fallback_row_pos >= cur.total_rows) {
            cur.Reset();
            out_chunk.SetCardinality(0);
            return false;
        }
        if ((cur.chunk_counter++ & 7u) == 0u) ThrowIfD2HCancelled(ctx, cur.cancel_token_handle, papi);
        const uint64_t batch = std::min<uint64_t>(bcap, cur.total_rows - cur.fallback_row_pos);
        out_chunk.Reset();
        for (size_t c = 0u; c < ncols; ++c) {
            DownloadColumnToVector(cur.table.columns[c], cur.fallback_row_pos, batch,
                                   static_cast<int32_t>(cur.device_id), out_chunk.data[c]);
        }
        cur.fallback_row_pos += batch;
        out_chunk.SetCardinality(static_cast<idx_t>(batch));
        return true;
    }

    if (cur.slab_local_pos >= cur.slab_row_count) {
        RefillPinnedEmitSlab(ctx, cur);
        if (cur.slab_row_count == 0ULL) {
            cur.Reset();
            out_chunk.SetCardinality(0);
            return false;
        }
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
    if (!IsTableEligibleForDirectCursor(src, dst_types)) {
        DownloadTableToCollection(ctx, src, device_id, out_collection);
        return;
    }
    if (g_tl_direct_emit_cursor != nullptr && g_tl_direct_emit_active != nullptr) {
        // Hand off GPU DeviceTable directly as a live 64K-slab streaming DirectResultEmitCursor
        // (zero intermediate ColumnDataCollection copy; GetData streams live DictionaryVectors
        // and lazily materializes 64K slabs over filtered/StoreRef/DeferredLineage columns).
        // Pass cancel_tok = 0ULL because GetData runs after ScopedGpuCancelBridge exits and checks ctx.interrupted.
        InitializeDirectResultEmitCursor(ctx, ShareTable(src), static_cast<DeviceId>(device_id),
                                         0ULL, dst_types, *g_tl_direct_emit_cursor, nullptr);
        *g_tl_direct_emit_active = true;
        return;
    }
    DirectResultEmitCursor cursor;
    InitializeDirectResultEmitCursor(ctx, ShareTable(src), static_cast<DeviceId>(device_id),
                                     cancel_tok, dst_types, cursor, nullptr);
    DataChunk chunk;
    chunk.Initialize(Allocator::Get(ctx), dst_types);
    ColumnDataAppendState app;
    out_collection.InitializeAppend(app);
    while (EmitDeviceTableMorselToDataChunk(ctx, cursor, chunk)) {
        out_collection.Append(app, chunk);
    }
}

} // namespace tenzza
} // namespace duckdb
