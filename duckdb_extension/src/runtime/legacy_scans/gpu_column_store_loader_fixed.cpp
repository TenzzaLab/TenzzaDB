// SPDX-License-Identifier: Apache-2.0
// Parallel DuckDB -> GPU Resident Column Store loader (fixed-width, mixed, and sparse RG paths).
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "tqex/execution/storage_workers.hpp"
#include "planner/tcr_type.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

// Copy the physical lane, preserving NaN payloads, signed zeros and the
// storage unit of temporal values. Selection and validity use the same index.
template <size_t Width>
static void CopyFixedChunk(const UnifiedVectorFormat &f, idx_t n, idx_t abs_row,
                           bool all_valid, uint8_t *raw, std::vector<uint8_t> &valid) {
    const auto *src = static_cast<const uint8_t *>(f.data);
    uint8_t *dst = raw + abs_row * Width;
    if (all_valid && !f.sel->IsSet()) {
        std::memcpy(dst, src, n * Width);
        return;
    }
    for (idx_t i = 0; i < n; ++i) {
        const auto j = f.sel->get_index(i);
        if (all_valid || f.validity.RowIsValid(j)) {
            std::memcpy(dst + i * Width, src + j * Width, Width);
        } else {
            valid[abs_row + i] = 0u; // Raw bytes were initialized to zero.
        }
    }
}

// Integer range narrowing can discard the bits of zeros and subnormals.
// Use the raw segment representation used for floating columns in TZDB.
static bool UploadRawFixedBits(const tqex_gpu_store::GpuColumnStoreAPI *store,
                               const tqex_gpu_store::ColKey &key, uint64_t rows, uint8_t width, bool is_float,
                               const std::vector<uint8_t> &raw, const std::vector<uint8_t> &valid) {
    using namespace tqex_gpu_store;
    if (!store || !store->upload_fixed_comp || !width || width > 8u ||
        !rows || rows > (1ULL << 30) || raw.size() != rows * width ||
        (!valid.empty() && valid.size() != rows)) return false;
    // Full segments end on both validity-word and GPU payload boundaries.
    const uint64_t segment_rows = 65536u;
    std::vector<TqexFixedCompSegInput> segs((rows + segment_rows - 1u) / segment_rows);
    std::vector<uint64_t> masks(valid.empty() ? 0u : (rows + 63u) / 64u, 0u);
    bool any_null = false;
    for (size_t s = 0; s < segs.size(); ++s) {
        TqexFixedCompSegInput &seg = segs[s];
        seg.row_start = s * segment_rows;
        seg.row_count = static_cast<uint32_t>(std::min<uint64_t>(segment_rows, rows - seg.row_start));
        seg.src_width = width;
        // Raw float lanes keep their original width. Unsigned integers
        // use the regular zero-extending decoder.
        seg.is_signed = is_float ? 1u : 0u;
        seg.has_minmax = 0;
        seg.encoding = TQEX_FIXED_SEG_UNCOMPRESSED;
        seg.valid_kind = TQEX_VALID_ALL_VALID;
        seg.payload_bytes = seg.row_count * width;
        seg.payload_ptr = raw.data() + seg.row_start * width;
        if (valid.empty()) continue;
        uint64_t *words = masks.data() + seg.row_start / 64u;
        const uint8_t *flags = valid.data() + seg.row_start;
        uint32_t count = 0u;
        for (uint32_t i = 0u; i < seg.row_count; ++i) {
            if (flags[i]) {
                words[i >> 6u] |= 1ULL << (i & 63u);
                ++count;
            }
        }
        if (count == seg.row_count) continue;
        any_null = true;
        seg.seg_has_null = 1u;
        if (!count) {
            seg.encoding = TQEX_FIXED_SEG_CONST_ALL_NULL;
            seg.valid_kind = TQEX_VALID_ALL_NULL;
            seg.payload_bytes = 0u;
            seg.payload_ptr = nullptr;
        } else {
            seg.valid_kind = TQEX_VALID_BITMASK;
            seg.valid_bytes = ((seg.row_count + 63u) / 64u) * 8u;
            seg.valid_bits_ptr = words;
        }
    }
    if (store->upload_fixed_comp(key, segs.data(), static_cast<uint32_t>(segs.size()),
                                 rows, width, is_float ? 1 : 0, any_null ? 1 : 0) != 0) return false;
    SetStorageColLayout(COL_FIXED_COMP);
    return true;
}

struct TzdbFixedStreamWaveCtx {
    const TzdbTableHandle *tz;
    uint32_t cidx;
    PreReadTzdbWaveCache *pre;
};

static int TzdbFixedWaveReadCallback(void *ctx, uint32_t rg_begin, uint32_t rg_end,
                                     uint8_t *dst_pinned_4k, size_t dst_cap,
                                     TzdbFixedDecodeChunkDesc *wave_descs,
                                     size_t *out_bytes_written) {
    auto *wctx = static_cast<TzdbFixedStreamWaveCtx *>(ctx);
    std::vector<uint64_t> offs;
    std::vector<uint8_t> codecs;
    std::vector<uint32_t> cbytes;
    std::string err;
    size_t written = 0u;
    if (!ServeTzdbWaveFromPreReadOrDisk(*wctx->tz, wctx->cidx, wctx->pre, rg_begin, rg_end,
                                        dst_pinned_4k, dst_cap, offs, codecs, cbytes, written,
                                        err)) {
        return -1;
    }
    const uint32_t wn = rg_end - rg_begin;
    for (uint32_t k = 0u; k < wn; ++k) {
        wave_descs[k].src_offset = offs[k];
        wave_descs[k].outer_codec = codecs[k];
        wave_descs[k].compressed_bytes = cbytes[k];
    }
    if (out_bytes_written) *out_bytes_written = written;
    return 0;
}

static bool UploadTzdbFixedColumnWithPreReadUnlocked(const TzdbTableHandle &tz,
                                                     const tqex_gpu_store::ColKey &key,
                                                     uint32_t cidx, uint64_t total_rows,
                                                     PreReadTzdbWaveCache *pre,
                                                     const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || (!store->upload_tzdb_fixed_stream && !store->upload_tzdb_fixed_col) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    const int32_t recheck = store->has_col(key);
    if (recheck == tqex_gpu_store::COL_FIXED_COMP || recheck == tqex_gpu_store::COL_FIXED) {
        if (pre) pre->Clear();
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(recheck);
        return true;
    }
    const uint32_t num_rgs = tz.rg_count();
    if (num_rgs == 0u || tz.total_rows() != total_rows) {
        return false;
    }
    const TzdbColSchema &sc = tz.col_schema(cidx);
    if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.type_width == 0u || sc.type_width > 8u) {
        return false;
    }
    std::vector<TzdbFixedDecodeChunkDesc> descs(num_rgs);
    bool any_null = false;
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        tz.FillGpuFixedChunkDesc(cidx, rg, descs[rg], false);
        if (descs[rg].validity_mode != TZDB_VAL_ALL_VALID) {
            any_null = true;
        }
    }
    int rc = -1;
    if (store->upload_tzdb_fixed_stream) {
        TzdbFixedStreamWaveCtx wctx{&tz, cidx, pre};
        rc = store->upload_tzdb_fixed_stream(key, descs.data(), num_rgs, total_rows,
                                             any_null ? 1 : 0,
                                             static_cast<int32_t>(sc.logical_type),
                                             TzdbFixedWaveReadCallback, &wctx);
    } else {
        std::vector<uint8_t> raw_buf;
        std::vector<uint64_t> chunk_offs;
        std::vector<uint8_t> chunk_codecs;
        std::vector<uint32_t> chunk_cbytes;
        std::string err;
        if (!tz.ReadColumnChunksForGpu(cidx, nullptr, 0u, raw_buf, chunk_offs, chunk_codecs,
                                       chunk_cbytes, err) ||
            chunk_offs.size() != static_cast<size_t>(num_rgs)) {
            return false;
        }
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            descs[rg].src_offset = chunk_offs[rg];
            descs[rg].outer_codec = chunk_codecs[rg];
            descs[rg].compressed_bytes = chunk_cbytes[rg];
        }
        rc = store->upload_tzdb_fixed_col(
            key, descs.data(), num_rgs, raw_buf.empty() ? nullptr : raw_buf.data(), raw_buf.size(),
            total_rows, any_null ? 1 : 0, static_cast<int32_t>(sc.logical_type));
    }
    if (pre) pre->Clear();
    if (rc != 0) {
        return false;
    }
    tqex::SetStorageBackend("tzdb");
    tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
    const int32_t loaded_layout = store->has_col(key);
    tqex::SetStorageColLayout(loaded_layout != tqex_gpu_store::COL_ABSENT
                                  ? loaded_layout
                                  : tqex_gpu_store::COL_FIXED_COMP);
    tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(num_rgs));
    return true;
}

static bool UploadTzdbFixedColumnUnlocked(const TzdbTableHandle &tz,
                                          const tqex_gpu_store::ColKey &key, uint32_t cidx,
                                          uint64_t total_rows,
                                          const tqex_gpu_store::GpuColumnStoreAPI *store) {
    return UploadTzdbFixedColumnWithPreReadUnlocked(tz, key, cidx, total_rows, nullptr, store);
}

static const size_t kColdTzdbPreReadMemBudgetBytes = 192ULL << 20;

} // namespace

bool PreReadTzdbColumnWavesWhileGpuInit(const TzdbTableHandle &tz, uint32_t cidx,
                                        uint64_t expected_rows, size_t max_bytes,
                                        PreReadTzdbWaveCache &out) {
    out.Clear();
    if (max_bytes == 0u || cidx >= tz.num_cols() || tz.total_rows() != expected_rows) {
        return true;
    }
    const uint32_t num_rgs = tz.rg_count();
    if (num_rgs == 0u || NativeAggregateBackend::IsFastScanReadyNow()) {
        return true;
    }
    out.cidx = cidx;
    out.rg_loc.assign(num_rgs, std::make_pair(UINT32_MAX, UINT32_MAX));
    const size_t kPreWaveTargetBytes = 56ULL << 20;
    const size_t kPreWaveHardCapBytes = 60ULL << 20;
    uint32_t rg = 0u;
    while (rg < num_rgs && out.total_bytes < max_bytes &&
           !NativeAggregateBackend::IsFastScanReadyNow()) {
        const uint32_t rg_b = rg;
        size_t est = 0u;
        while (rg < num_rgs) {
            const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
            const size_t cb =
                (cd.validity_mode == TZDB_VAL_ALL_NULL)
                    ? 0u
                    : static_cast<size_t>(tzdb_align_up_u64(
                          std::max<uint64_t>(cd.uncompressed_bytes, cd.compressed_bytes), 8u));
            if (rg > rg_b && est + cb > kPreWaveTargetBytes) {
                break;
            }
            est += cb;
            ++rg;
            if (est >= kPreWaveTargetBytes) {
                break;
            }
        }
        const uint32_t rg_e = rg;
        if (est == 0u) {
            PreReadTzdbWaveSlab slab;
            slab.rg_begin = rg_b;
            slab.rg_end = rg_e;
            slab.offs.assign(rg_e - rg_b, 0ULL);
            slab.codecs.assign(rg_e - rg_b, static_cast<uint8_t>(TQEX_CODEC_NONE));
            slab.cbytes.assign(rg_e - rg_b, 0u);
            const uint32_t sidx = static_cast<uint32_t>(out.slabs.size());
            for (uint32_t k = 0u; k < rg_e - rg_b; ++k) {
                out.rg_loc[rg_b + k] = std::make_pair(sidx, k);
            }
            out.slabs.push_back(std::move(slab));
            out.pre_end_rg = rg_e;
            continue;
        }
        const size_t cap = static_cast<size_t>(
            tzdb_align_up_u64(std::max<size_t>(est + (1ULL << 20), kPreWaveHardCapBytes), 4096u));
        void *raw = nullptr;
        if (::posix_memalign(&raw, 4096u, cap) != 0 || !raw) {
            break;
        }
        PreReadTzdbWaveSlab slab;
        slab.rg_begin = rg_b;
        slab.rg_end = rg_e;
        slab.buf = static_cast<uint8_t *>(raw);
        slab.cap = cap;
        std::string err;
        if (!tz.ReadColumnWaveIntoPinned(cidx, rg_b, rg_e, slab.buf, slab.cap, slab.offs,
                                         slab.codecs, slab.cbytes, slab.written, err)) {
            break;
        }
        const uint32_t sidx = static_cast<uint32_t>(out.slabs.size());
        for (uint32_t k = 0u; k < rg_e - rg_b; ++k) {
            out.rg_loc[rg_b + k] = std::make_pair(sidx, k);
        }
        out.total_bytes += slab.written;
        out.slabs.push_back(std::move(slab));
        out.pre_end_rg = rg_e;
    }
    return true;
}

bool ServeTzdbWaveFromPreReadOrDisk(const TzdbTableHandle &tz, uint32_t cidx,
                                    PreReadTzdbWaveCache *pre, uint32_t rg_begin, uint32_t rg_end,
                                    uint8_t *dst_pinned_4k, size_t dst_cap,
                                    std::vector<uint64_t> &out_offs,
                                    std::vector<uint8_t> &out_codecs,
                                    std::vector<uint32_t> &out_cbytes,
                                    size_t &out_written, std::string &err) {
    if (!pre || pre->pre_end_rg == 0u || rg_begin >= pre->pre_end_rg) {
        return tz.ReadColumnWaveIntoPinned(cidx, rg_begin, rg_end, dst_pinned_4k, dst_cap,
                                           out_offs, out_codecs, out_cbytes, out_written, err);
    }
    const uint32_t wn = rg_end - rg_begin;
    out_offs.assign(wn, 0ULL);
    out_codecs.assign(wn, static_cast<uint8_t>(TQEX_CODEC_NONE));
    out_cbytes.assign(wn, 0u);
    out_written = 0u;
    if (wn == 0u) return true;

    const uint32_t pre_hi = std::min<uint32_t>(rg_end, pre->pre_end_rg);
    size_t cursor = 0u;
    bool copy_ok = true;
    for (uint32_t rg = rg_begin; rg < pre_hi;) {
        const std::pair<uint32_t, uint32_t> loc = pre->rg_loc[rg];
        if (loc.first >= pre->slabs.size()) {
            copy_ok = false;
            break;
        }
        PreReadTzdbWaveSlab &slab = pre->slabs[loc.first];
        // Fast path: bulk-copy an entire pre-read slab in a single contiguous memcpy when
        // [rg..pre_hi) spans the full slab, avoiding per-RG memcpy overhead and mid-stream frees.
        if (loc.second == 0u && slab.rg_end <= pre_hi) {
            cursor = static_cast<size_t>(tzdb_align_up_u64(cursor, 8u));
            if (slab.written > 0u) {
                if (!slab.buf || cursor + slab.written > dst_cap) {
                    copy_ok = false;
                    break;
                }
                std::memcpy(dst_pinned_4k + cursor, slab.buf, slab.written);
            }
            const uint32_t sn = slab.rg_end - slab.rg_begin;
            for (uint32_t lk = 0u; lk < sn; ++lk) {
                const uint32_t k = (rg - rg_begin) + lk;
                const uint32_t nb = slab.cbytes[lk];
                out_offs[k] = (nb > 0u) ? (cursor + slab.offs[lk]) : 0ULL;
                out_codecs[k] = slab.codecs[lk];
                out_cbytes[k] = nb;
            }
            cursor += slab.written;
            rg = slab.rg_end;
            continue;
        }
        const uint32_t k = rg - rg_begin;
        const uint32_t lk = loc.second;
        const uint32_t nb = slab.cbytes[lk];
        if (nb > 0u) {
            cursor = static_cast<size_t>(tzdb_align_up_u64(cursor, 8u));
            if (!slab.buf || cursor + nb > dst_cap) {
                copy_ok = false;
                break;
            }
            std::memcpy(dst_pinned_4k + cursor, slab.buf + slab.offs[lk], nb);
            out_offs[k] = cursor;
            out_codecs[k] = slab.codecs[lk];
            out_cbytes[k] = nb;
            cursor += nb;
        }
        ++rg;
    }
    if (!copy_ok) {
        return tz.ReadColumnWaveIntoPinned(cidx, rg_begin, rg_end, dst_pinned_4k, dst_cap,
                                           out_offs, out_codecs, out_cbytes, out_written, err);
    }
    if (pre_hi == rg_end) {
        out_written = cursor;
        return true;
    }
    const size_t cursor_4k = static_cast<size_t>(tzdb_align_up_u64(cursor, 4096u));
    if (cursor_4k < dst_cap) {
        std::vector<uint64_t> rem_offs;
        std::vector<uint8_t> rem_codecs;
        std::vector<uint32_t> rem_cbytes;
        size_t rem_written = 0u;
        std::string rerr;
        if (tz.ReadColumnWaveIntoPinned(cidx, pre_hi, rg_end, dst_pinned_4k + cursor_4k,
                                        dst_cap - cursor_4k, rem_offs, rem_codecs, rem_cbytes,
                                        rem_written, rerr)) {
            const uint32_t rem_n = rg_end - pre_hi;
            for (uint32_t j = 0u; j < rem_n; ++j) {
                const uint32_t k = (pre_hi - rg_begin) + j;
                out_offs[k] = rem_offs[j] + cursor_4k;
                out_codecs[k] = rem_codecs[j];
                out_cbytes[k] = rem_cbytes[j];
            }
            out_written = cursor_4k + rem_written;
            return true;
        }
    }
    return tz.ReadColumnWaveIntoPinned(cidx, rg_begin, rg_end, dst_pinned_4k, dst_cap, out_offs,
                                       out_codecs, out_cbytes, out_written, err);
}

bool EnsureGpuTzdbFixedCompColumnLazyStore(const TzdbTableHandle &tz, uint64_t table_hash,
                                           uint32_t cidx) {
    const uint64_t total_rows = tz.total_rows();
    if (!TqexGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    if (NativeAggregateBackend::IsFastScanReadyNow()) {
        const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        return EnsureGpuTzdbFixedCompColumn(tz, table_hash, cidx, store);
    }
    if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
        return false;
    }
    const TzdbColSchema &sc = tz.col_schema(cidx);
    if (tz.rg_count() == 0u || sc.logical_type == TZDB_TYPE_VARCHAR || sc.type_width == 0u ||
        sc.type_width > 8u) {
        return false;
    }

    // Strictly in-query bounded streaming overlap: pre-read prefix waves while GPU initializes,
    // stopping the instant GPU init completes, then feed into upload_tzdb_fixed_stream!
    NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
    PreReadTzdbWaveCache pre;
    PreReadTzdbColumnWavesWhileGpuInit(tz, cidx, total_rows, kColdTzdbPreReadMemBudgetBytes, pre);

    const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store) {
        return false;
    }
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    return UploadTzdbFixedColumnWithPreReadUnlocked(tz, key, cidx, total_rows, &pre, store);
}

bool PrefetchTzdbFixedColumnAndWaitGpu(const TzdbTableHandle &tz, uint64_t table_hash,
                                       uint32_t cidx,
                                       const tqex_gpu_store::GpuColumnStoreAPI **out_store) {
    if (out_store) {
        *out_store = nullptr;
    }
    const bool ok = EnsureGpuTzdbFixedCompColumnLazyStore(tz, table_hash, cidx);
    if (ok && out_store) {
        *out_store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    }
    return ok;
}

bool EnsureGpuTzdbFixedCompColumn(const TzdbTableHandle &tz, uint64_t table_hash, uint32_t cidx,
                                  const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store) {
        return EnsureGpuTzdbFixedCompColumnLazyStore(tz, table_hash, cidx);
    }
    const uint64_t total_rows = tz.total_rows();
    if (!TqexGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const int32_t recheck = store->has_col(key);
    if (recheck == tqex_gpu_store::COL_FIXED_COMP || recheck == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(recheck);
        return true;
    }
    return UploadTzdbFixedColumnUnlocked(tz, key, cidx, total_rows, store);
}

bool TqexGpuStoreEnabled() {
    const char *env = std::getenv("TQEX_GPU_COLUMN_STORE");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

uint64_t TqexGpuTableHash(DuckTableEntry &dt) {
    return ComputeVersionedGpuTableHash(dt);
}

unsigned TqexGpuStoreWorkers(ClientContext &ctx, uint64_t total_rows) {
    return static_cast<unsigned>(storage_workers::ForRows(ctx, total_rows));
}

bool EnsureGpuFixedColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                         uint64_t total_rows, StorageIndex col_idx,
                                         const LogicalType &col_type, unsigned workers,
                                         const tqex_gpu_store::GpuColumnStoreAPI *store) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED || cur == tqex_gpu_store::COL_FIXED_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
        return UploadTzdbFixedColumnUnlocked(*tz, key, cidx, total_rows, store);
    }

    const auto info = ResolveTcrType(col_type);
    const auto layout = info.ResidentLayout();
    if (layout != TcrResidentLayout::INTEGER && layout != TcrResidentLayout::RAW_BITS) return false;
    const auto src_w = GetTypeIdSize(col_type.InternalType());
    auto copy_chunk = &CopyFixedChunk<8>;
    switch (src_w) {
    case 1u: copy_chunk = &CopyFixedChunk<1>; break;
    case 2u: copy_chunk = &CopyFixedChunk<2>; break;
    case 4u: copy_chunk = &CopyFixedChunk<4>; break;
    case 8u: break;
    default: return false;
    }

    std::vector<uint8_t> raw(size_t(total_rows) * src_w);
    std::vector<uint8_t> valid;
    std::atomic<bool> has_null{false};
    std::atomic<bool> failed{false};
    std::mutex valid_mu;

    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);

    auto worker_fn = [&](unsigned) {
        try {
            TableScanState st;
            st.Initialize({col_idx}, ctx, nullptr);
            DataChunk chunk;
            chunk.Initialize(ctx, {col_type});
            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) break;
                auto &ts = st.table_state;
                RowGroup *rg = ts.row_group;
                if (!rg || rg->GetCommittedRowCount() != rg->count) {
                    failed.store(true);
                    return;
                }
                idx_t abs_row = rg->start + ts.vector_index * STANDARD_VECTOR_SIZE;
                for (;;) {
                    chunk.Reset();
                    rg->Scan(tx, ts, chunk);
                    const idx_t n = chunk.size();
                    if (!n) break;
                    if (abs_row + n > total_rows) {
                        failed.store(true);
                        return;
                    }
                    UnifiedVectorFormat f;
                    chunk.data[0].ToUnifiedFormat(n, f);
                    const bool all_valid = f.validity.AllValid();
                    if (!all_valid) {
                        std::lock_guard<std::mutex> lk(valid_mu);
                        if (valid.empty()) valid.assign(size_t(total_rows), 1u);
                        has_null.store(true, std::memory_order_release);
                    }
                    copy_chunk(f, n, abs_row, all_valid, raw.data(), valid);
                    abs_row += n;
                }
            }
        } catch (...) {
            failed.store(true);
        }
    };

    const unsigned nw = std::max(1u, std::min(workers, TqexGpuStoreWorkers(ctx, total_rows)));
    if (!storage_workers::Run(nw, failed, worker_fn)) return false;

    if (layout == TcrResidentLayout::RAW_BITS) {
        const bool is_float = info.dtype == TQEX_TCR_F32 || info.dtype == TQEX_TCR_F64;
        return UploadRawFixedBits(store, key, total_rows, static_cast<uint8_t>(src_w), is_float, raw, valid);
    }
    const bool hn = has_null.load(std::memory_order_acquire);
    if (store->upload_fixed(key, raw.data(), src_w, hn ? valid.data() : nullptr,
                            total_rows, hn ? 1 : 0) != 0) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED);
    return true;
}

bool EnsureGpuFixedColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                 const LogicalType &col_type, unsigned workers,
                                 const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) return false;
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    const uint64_t th = TqexGpuTableHash(dt);
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED || cur == tqex_gpu_store::COL_FIXED_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(th, cidx);
    return EnsureGpuFixedColumnUnlocked(ctx, dt, th, total_rows, col_idx, col_type, workers, store);
}

bool EnsureGpuFixedCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                             uint64_t table_hash, uint64_t total_rows,
                                             StorageIndex col_idx, const LogicalType &col_type,
                                             const tqex_gpu_store::GpuColumnStoreAPI *store,
                                             bool allow_fallback, unsigned fallback_workers,
                                             size_t read_threads) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
        return UploadTzdbFixedColumnUnlocked(*tz, key, cidx, total_rows, store);
    }

    if (store->upload_fixed_comp) {
        tqex::FixedCompSegmentBatch batch;
        if (tqex::ReadPersistentFixedColumnSegmentsParallel(ctx, dt, col_idx, col_type, batch,
                                                            read_threads) &&
            !batch.segs.empty() && batch.total_rows == total_rows) {
            if (store->upload_fixed_comp(
                    key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()), total_rows,
                    static_cast<int32_t>(batch.src_width), static_cast<int32_t>(batch.is_signed),
                    batch.has_null ? 1 : 0) == 0) {
                tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
                return true;
            }
        }
    }

    tqex::AddStorageRgScanFallback(1);
    if (!allow_fallback) {
        return false;
    }
    return EnsureGpuFixedColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                        fallback_workers, store);
}

bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                     uint64_t total_rows, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                     bool allow_fallback) {
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    if (!store) {
        if (!NativeAggregateBackend::IsFastScanReadyNow()) {
            if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                if (tz->total_rows() == total_rows) {
                    return EnsureGpuTzdbFixedCompColumnLazyStore(*tz, table_hash, cidx);
                }
            }
            NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (!store) {
            return false;
        }
    }
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const unsigned fb_workers = TqexGpuStoreWorkers(ctx, total_rows);
    return EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                            store, allow_fallback, fb_workers, fb_workers);
}

bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                     bool allow_fallback) {
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumn(ctx, dt, TqexGpuTableHash(dt), total_rows, col_idx, col_type,
                                    store, allow_fallback);
}

bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    if (!store) {
        if (!NativeAggregateBackend::IsFastScanReadyNow()) {
            if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                if (tz->total_rows() == total_rows) {
                    std::vector<GpuFixedCompColSpec> uniq_cols;
                    std::vector<uint32_t> uniq_cidxs;
                    std::unordered_set<uint32_t> seen_u;
                    uniq_cols.reserve(cols.size());
                    uniq_cidxs.reserve(cols.size());
                    for (size_t i = 0; i < cols.size(); ++i) {
                        const uint32_t cidx = static_cast<uint32_t>(cols[i].col_idx.GetPrimaryIndex());
                        if (seen_u.insert(cidx).second) {
                            uniq_cols.push_back(cols[i]);
                            uniq_cidxs.push_back(cidx);
                        }
                    }
                    if (uniq_cols.size() == 1u) {
                        return EnsureGpuTzdbFixedCompColumnLazyStore(*tz, table_hash, uniq_cidxs[0]);
                    }
                    // LPT ordering: schedule heaviest .tzdb columns first across up to 4 concurrent
                    // workers to overlap buffered pread+Zstd with GPU H2D+decode across the 4-slot
                    // pinned staging ring.
                    std::sort(uniq_cidxs.begin(), uniq_cidxs.end(),
                              [&](uint32_t a, uint32_t b) {
                                  const uint64_t ba = tz->ColumnCompressedBytes(a);
                                  const uint64_t bb = tz->ColumnCompressedBytes(b);
                                  if (ba != bb) return ba > bb;
                                  return a < b;
                              });
                    NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
                    std::vector<PreReadTzdbWaveCache> pre_cols(uniq_cidxs.size());
                    size_t pre_bytes = 0u;
                    for (size_t i = 0; i < uniq_cidxs.size(); ++i) {
                        if (NativeAggregateBackend::IsFastScanReadyNow() ||
                            pre_bytes >= kColdTzdbPreReadMemBudgetBytes) {
                            break;
                        }
                        PreReadTzdbColumnWavesWhileGpuInit(
                            *tz, uniq_cidxs[i], total_rows,
                            kColdTzdbPreReadMemBudgetBytes - pre_bytes, pre_cols[i]);
                        pre_bytes += pre_cols[i].total_bytes;
                    }
                    store = NativeAggregateBackend::FastGpuColumnStoreAPI();
                    if (!store) {
                        return false;
                    }
                    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, uniq_cidxs);
                    const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), uniq_cidxs.size());
                    std::atomic<size_t> next_idx(0u);
                    std::atomic<bool> failed(false);
                    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
                    auto cold_worker = [&](size_t) {
                        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
                        try {
                            for (;;) {
                                if (failed.load(std::memory_order_relaxed)) {
                                    return;
                                }
                                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                                if (idx >= uniq_cols.size()) {
                                    return;
                                }
                                const uint32_t cidx = uniq_cidxs[idx];
                                const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
                                const bool ok = UploadTzdbFixedColumnWithPreReadUnlocked(
                                    *tz, key, cidx, total_rows,
                                    pre_cols[idx].pre_end_rg > 0u ? &pre_cols[idx] : nullptr,
                                    store);
                                if (!ok) {
                                    failed.store(true, std::memory_order_release);
                                    return;
                                }
                            }
                        } catch (...) {
                            failed.store(true, std::memory_order_release);
                        }
                    };
                    return storage_workers::Run(team, failed, cold_worker);
                }
            }
            NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (!store) {
            return false;
        }
    }

    std::vector<GpuFixedCompColSpec> missing;
    std::vector<uint32_t> missing_cidxs;
    std::unordered_set<uint32_t> seen;
    missing.reserve(cols.size());
    missing_cidxs.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(cols[i].col_idx.GetPrimaryIndex());
        if (!seen.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing.push_back(cols[i]);
        missing_cidxs.push_back(cidx);
    }
    if (missing.empty()) {
        return true;
    }
    if (missing.size() == 1u) {
        return EnsureGpuFixedCompColumn(ctx, dt, table_hash, total_rows, missing[0].col_idx,
                                        missing[0].col_type, store, allow_fallback);
    }

    // Acquire all required stripes once in ascending global order. For .tzdb columns, sort
    // descending by compressed size (LPT) and run up to 4 concurrent column workers across
    // the 4-slot pinned staging ring for full CPU/DMA/GPU overlap on multi-column cold loads.
    std::shared_ptr<TzdbTableHandle> tz_fixed = FindTzdbForDuckTable(ctx, dt);
    if (tz_fixed && tz_fixed->total_rows() == total_rows) {
        std::sort(missing.begin(), missing.end(),
                  [&](const GpuFixedCompColSpec &a, const GpuFixedCompColSpec &b) {
                      const uint32_t ca = static_cast<uint32_t>(a.col_idx.GetPrimaryIndex());
                      const uint32_t cb = static_cast<uint32_t>(b.col_idx.GetPrimaryIndex());
                      const uint64_t ba = tz_fixed->ColumnCompressedBytes(ca);
                      const uint64_t bb = tz_fixed->ColumnCompressedBytes(cb);
                      if (ba != bb) return ba > bb;
                      return ca < cb;
                  });
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, missing_cidxs);
    const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), missing.size());

    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&](size_t worker) {
        const unsigned readers = static_cast<unsigned>(team.Share(worker));
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing.size()) {
                    return;
                }
                if (!EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                      missing[idx].col_idx, missing[idx].col_type,
                                                      store, allow_fallback, readers, readers)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    return storage_workers::Run(team, failed, worker_fn);
}

bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                      const std::vector<GpuFixedCompColSpec> &cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumns(ctx, dt, TqexGpuTableHash(dt), total_rows, cols, store,
                                     allow_fallback);
}

// Concurrently loads missing fixed and VARCHAR native compressed columns under one ascending-order
// ScopedGpuUploadStripes acquisition (bounded by PinnedRingPool slots and BufferManager memory).
bool EnsureGpuMixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &fixed_cols,
                                      const std::vector<StorageIndex> &str_cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (fixed_cols.empty() && str_cols.empty()) {
        return true;
    }
    if (!TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    if (!store) {
        if (!NativeAggregateBackend::IsFastScanReadyNow()) {
            if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                if (tz->total_rows() == total_rows) {
                    struct ColdMixedTask {
                        bool is_str;
                        StorageIndex col_idx;
                        LogicalType col_type;
                        uint32_t cidx;
                    };
                    std::vector<ColdMixedTask> tasks;
                    std::vector<uint32_t> all_cidxs;
                    std::unordered_set<uint32_t> seen_str;
                    std::unordered_set<uint32_t> seen_fixed;
                    tasks.reserve(str_cols.size() + fixed_cols.size());
                    all_cidxs.reserve(str_cols.size() + fixed_cols.size());
                    for (size_t i = 0; i < str_cols.size(); ++i) {
                        const uint32_t cidx = static_cast<uint32_t>(str_cols[i].GetPrimaryIndex());
                        if (!seen_str.insert(cidx).second) {
                            continue;
                        }
                        ColdMixedTask t;
                        t.is_str = true;
                        t.col_idx = str_cols[i];
                        t.col_type = LogicalType::VARCHAR;
                        t.cidx = cidx;
                        tasks.push_back(t);
                        all_cidxs.push_back(cidx);
                    }
                    for (size_t i = 0; i < fixed_cols.size(); ++i) {
                        const uint32_t cidx =
                            static_cast<uint32_t>(fixed_cols[i].col_idx.GetPrimaryIndex());
                        if (!seen_fixed.insert(cidx).second) {
                            continue;
                        }
                        ColdMixedTask t;
                        t.is_str = false;
                        t.col_idx = fixed_cols[i].col_idx;
                        t.col_type = fixed_cols[i].col_type;
                        t.cidx = cidx;
                        tasks.push_back(t);
                        all_cidxs.push_back(cidx);
                    }
                    if (!tasks.empty()) {
                        std::sort(tasks.begin(), tasks.end(),
                                  [&](const ColdMixedTask &a, const ColdMixedTask &b) {
                                      const uint64_t ba = tz->ColumnCompressedBytes(a.cidx);
                                      const uint64_t bb = tz->ColumnCompressedBytes(b.cidx);
                                      if (ba != bb) return ba > bb;
                                      return a.cidx < b.cidx;
                                  });
                        NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
                        std::vector<PreReadTzdbWaveCache> pre_waves(tasks.size());
                        size_t pre_bytes = 0u;
                        for (size_t i = 0; i < tasks.size(); ++i) {
                            if (NativeAggregateBackend::IsFastScanReadyNow() ||
                                pre_bytes >= kColdTzdbPreReadMemBudgetBytes) {
                                break;
                            }
                            PreReadTzdbColumnWavesWhileGpuInit(
                                *tz, tasks[i].cidx, total_rows,
                                kColdTzdbPreReadMemBudgetBytes - pre_bytes, pre_waves[i]);
                            pre_bytes += pre_waves[i].total_bytes;
                        }
                        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
                        if (!store) {
                            return false;
                        }
                        tqex::ScopedGpuUploadStripes stripe_lock(table_hash, all_cidxs);
                        const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), tasks.size());
                        const size_t max_concurrent_str = storage_workers::kVarcharWaveSlots;
                        std::mutex str_perm_mu;
                        std::condition_variable str_perm_cv;
                        size_t str_active = 0u;
                        std::atomic<size_t> next_idx(0u);
                        std::atomic<bool> failed(false);
                        tqex::TqexStorageStatsState *parent_stats =
                            tqex::CurrentStorageStatsState();
                        auto cold_worker = [&](size_t worker) {
                            const unsigned readers = static_cast<unsigned>(team.Share(worker));
                            tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
                            try {
                                for (;;) {
                                    if (failed.load(std::memory_order_relaxed)) {
                                        return;
                                    }
                                    const size_t idx =
                                        next_idx.fetch_add(1u, std::memory_order_relaxed);
                                    if (idx >= tasks.size()) {
                                        return;
                                    }
                                    const ColdMixedTask &task = tasks[idx];
                                    const tqex_gpu_store::ColKey key{table_hash, total_rows,
                                                                     task.cidx, 0u};
                                    PreReadTzdbWaveCache *pw =
                                        (pre_waves[idx].pre_end_rg > 0u) ? &pre_waves[idx]
                                                                         : nullptr;
                                    bool ok = false;
                                    if (task.is_str) {
                                        struct StrPermitGuard {
                                            std::mutex &mu;
                                            std::condition_variable &cv;
                                            size_t &active;
                                            StrPermitGuard(std::mutex &m,
                                                           std::condition_variable &c, size_t &a,
                                                           size_t cap)
                                                : mu(m), cv(c), active(a) {
                                                std::unique_lock<std::mutex> lk(mu);
                                                cv.wait(lk, [&]() { return active < cap; });
                                                ++active;
                                            }
                                            ~StrPermitGuard() {
                                                {
                                                    std::lock_guard<std::mutex> lk(mu);
                                                    --active;
                                                }
                                                cv.notify_one();
                                            }
                                        } str_guard(str_perm_mu, str_perm_cv, str_active,
                                                    max_concurrent_str);
                                        ok = UploadTzdbVarcharColumnWithPreReadUnlocked(
                                            *tz, key, task.cidx, total_rows, pw, store,
                                            allow_fallback);
                                        if (!ok) {
                                            ok = EnsureGpuVarcharNativeCompColumnUnlocked(
                                                ctx, dt, table_hash, total_rows, task.col_idx,
                                                store, allow_fallback, readers, readers);
                                        }
                                    } else {
                                        ok = UploadTzdbFixedColumnWithPreReadUnlocked(
                                            *tz, key, task.cidx, total_rows, pw, store);
                                        if (!ok) {
                                            ok = EnsureGpuFixedCompColumnUnlocked(
                                                ctx, dt, table_hash, total_rows, task.col_idx,
                                                task.col_type, store, allow_fallback, readers, readers);
                                        }
                                    }
                                    if (!ok) {
                                        failed.store(true, std::memory_order_release);
                                        return;
                                    }
                                }
                            } catch (...) {
                                failed.store(true, std::memory_order_release);
                            }
                        };
                        if (!storage_workers::Run(team, failed, cold_worker)) return false;
                        if (!str_cols.empty()) {
                            const uint32_t last_scidx =
                                static_cast<uint32_t>(str_cols.back().GetPrimaryIndex());
                            const tqex_gpu_store::ColKey skey{table_hash, total_rows, last_scidx,
                                                              0u};
                            const int32_t slayout = store->has_col(skey);
                            if (slayout != tqex_gpu_store::COL_ABSENT) {
                                tqex::SetStorageColLayout(slayout);
                            }
                        }
                        return true;
                    }
                }
            }
            NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (!store) {
            return false;
        }
    }

    std::vector<GpuFixedCompColSpec> missing_fixed;
    std::vector<StorageIndex> missing_str;
    std::vector<uint32_t> all_cidxs;
    std::unordered_set<uint32_t> seen_fixed;
    std::unordered_set<uint32_t> seen_str;

    for (size_t i = 0; i < fixed_cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(fixed_cols[i].col_idx.GetPrimaryIndex());
        if (!seen_fixed.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing_fixed.push_back(fixed_cols[i]);
        all_cidxs.push_back(cidx);
    }
    for (size_t i = 0; i < str_cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(str_cols[i].GetPrimaryIndex());
        if (!seen_str.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        if (allow_fallback && (cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                               cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                               cur == tqex_gpu_store::COL_VARCHAR_COMP)) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing_str.push_back(str_cols[i]);
        all_cidxs.push_back(cidx);
    }

    if (missing_str.empty() && missing_fixed.empty()) {
        return true;
    }
    if (missing_str.empty()) {
        const bool ok = EnsureGpuFixedCompColumns(ctx, dt, table_hash, total_rows, missing_fixed,
                                                  store, allow_fallback);
        if (ok && !str_cols.empty()) {
            const uint32_t last_scidx = static_cast<uint32_t>(str_cols.back().GetPrimaryIndex());
            const tqex_gpu_store::ColKey skey{table_hash, total_rows, last_scidx, 0};
            const int32_t slayout = store->has_col(skey);
            if (slayout != tqex_gpu_store::COL_ABSENT) {
                tqex::SetStorageColLayout(slayout);
            }
        }
        return ok;
    }
    if (missing_fixed.empty()) {
        return EnsureGpuVarcharNativeCompColumns(ctx, dt, table_hash, total_rows, missing_str,
                                                 store, allow_fallback);
    }

    struct MixedColTask {
        bool is_str;
        StorageIndex col_idx;
        LogicalType col_type;
    };
    std::vector<MixedColTask> tasks;
    tasks.reserve(missing_str.size() + missing_fixed.size());
    for (size_t i = 0; i < missing_str.size(); ++i) {
        MixedColTask t;
        t.is_str = true;
        t.col_idx = missing_str[i];
        t.col_type = LogicalType::VARCHAR;
        tasks.push_back(t);
    }
    for (size_t i = 0; i < missing_fixed.size(); ++i) {
        MixedColTask t;
        t.is_str = false;
        t.col_idx = missing_fixed[i].col_idx;
        t.col_type = missing_fixed[i].col_type;
        tasks.push_back(t);
    }

    std::shared_ptr<TzdbTableHandle> tz_mixed = FindTzdbForDuckTable(ctx, dt);
    if (tz_mixed && tz_mixed->total_rows() == total_rows) {
        std::sort(tasks.begin(), tasks.end(),
                  [&](const MixedColTask &a, const MixedColTask &b) {
                      const uint32_t ca = static_cast<uint32_t>(a.col_idx.GetPrimaryIndex());
                      const uint32_t cb = static_cast<uint32_t>(b.col_idx.GetPrimaryIndex());
                      const uint64_t ba = tz_mixed->ColumnCompressedBytes(ca);
                      const uint64_t bb = tz_mixed->ColumnCompressedBytes(cb);
                      if (ba != bb) return ba > bb;
                      return ca < cb;
                  });
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, all_cidxs);
    const size_t str_mem_cap = std::max<size_t>(
        1u, GpuVarcharConcurrentMemCap(ctx, dt, total_rows, missing_str.size()));
    const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows),
                                     missing_fixed.size() + str_mem_cap);

    std::mutex str_perm_mu;
    std::condition_variable str_perm_cv;
    size_t str_active = 0u;
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&](size_t worker) {
        const unsigned readers = static_cast<unsigned>(team.Share(worker));
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= tasks.size()) {
                    return;
                }
                const MixedColTask &task = tasks[idx];
                bool ok = false;
                if (task.is_str) {
                    struct StrPermitGuard {
                        std::mutex &mu;
                        std::condition_variable &cv;
                        size_t &active;
                        StrPermitGuard(std::mutex &m, std::condition_variable &c, size_t &a,
                                       size_t cap)
                            : mu(m), cv(c), active(a) {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&]() { return active < cap; });
                            ++active;
                        }
                        ~StrPermitGuard() {
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                --active;
                            }
                            cv.notify_one();
                        }
                    } str_guard(str_perm_mu, str_perm_cv, str_active, str_mem_cap);
                    ok = EnsureGpuVarcharNativeCompColumnUnlocked(
                        ctx, dt, table_hash, total_rows, task.col_idx, store, allow_fallback,
                        readers, readers);
                } else {
                    ok = EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                          task.col_idx, task.col_type, store,
                                                          allow_fallback, readers, readers);
                }
                if (!ok) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    if (!storage_workers::Run(team, failed, worker_fn)) return false;
    if (!missing_str.empty()) {
        const uint32_t last_scidx = static_cast<uint32_t>(missing_str.back().GetPrimaryIndex());
        const tqex_gpu_store::ColKey skey{table_hash, total_rows, last_scidx, 0};
        const int32_t slayout = store->has_col(skey);
        if (slayout != tqex_gpu_store::COL_ABSENT) {
            tqex::SetStorageColLayout(slayout);
        }
    }
    return true;
}

bool EnsureGpuSparseRgFixed(ClientContext &ctx, RowGroupCollection &coll,
                                   uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                                   const LogicalType &col_type,
                                   const std::vector<tqex::RowGroupInfo> &surviving,
                                   const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (surviving.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !store->has_sparse_rg ||
        !store->upload_sparse_rg_fixed || total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    bool any_missing = false;
    for (size_t i = 0; i < surviving.size(); ++i) {
        if (surviving[i].row_count == 0u) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, surviving[i].rg_idx) !=
            tqex_gpu_store::COL_FIXED_COMP) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    std::vector<tqex::RowGroupInfo> missing_rgs;
    std::unordered_set<uint32_t> seen_rgs;
    missing_rgs.reserve(surviving.size());
    for (size_t i = 0; i < surviving.size(); ++i) {
        const tqex::RowGroupInfo &rg = surviving[i];
        if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
            tqex_gpu_store::COL_FIXED_COMP) {
            continue;
        }
        missing_rgs.push_back(rg);
    }
    if (missing_rgs.empty()) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    if (missing_rgs.size() < 2u) {
        tqex::FixedCompSegmentBatch batch;
        for (size_t i = 0; i < missing_rgs.size(); ++i) {
            const tqex::RowGroupInfo &rg = missing_rgs[i];
            if (!tqex::ReadPersistentFixedRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, col_type,
                                                        true, batch) ||
                batch.segs.empty() || batch.total_rows != rg.row_count) {
                tqex::AddStorageRgScanFallback(1);
                return false;
            }
            if (store->upload_sparse_rg_fixed(
                    table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                    batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                    static_cast<int32_t>(batch.src_width), static_cast<int32_t>(batch.is_signed),
                    batch.has_null ? 1 : 0) != 0) {
                return false;
            }
            tqex::AddStorageRgLoaded(1);
            tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
        }
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    const auto team = storage_workers::ForSparse(ctx, missing_rgs.size());
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&](size_t) {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            tqex::FixedCompSegmentBatch batch;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing_rgs.size()) {
                    return;
                }
                const tqex::RowGroupInfo &rg = missing_rgs[idx];
                if (!tqex::ReadPersistentFixedRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, col_type,
                                                            true, batch) ||
                    batch.segs.empty() || batch.total_rows != rg.row_count) {
                    tqex::AddStorageRgScanFallback(1);
                    failed.store(true, std::memory_order_release);
                    return;
                }
                if (store->upload_sparse_rg_fixed(
                        table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                        batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                        static_cast<int32_t>(batch.src_width),
                        static_cast<int32_t>(batch.is_signed), batch.has_null ? 1 : 0) != 0) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                tqex::AddStorageRgLoaded(1);
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
                batch.Clear();
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    if (!storage_workers::Run(team, failed, worker_fn)) return false;
    tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
    return true;
}

bool EnsureGpuSparseRgFixed(ClientContext &ctx, const tqex::RowGroupCollectionView &rg_view,
                            uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                            const LogicalType &col_type,
                            const std::vector<tqex::RowGroupInfo> &surviving,
                            const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (surviving.empty()) {
        return true;
    }
    if (!rg_view.IsTzdb()) {
        if (!rg_view.Collection()) {
            return false;
        }
        if (!store) {
            if (!NativeAggregateBackend::IsFastScanReadyNow() &&
                !NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            store = NativeAggregateBackend::FastGpuColumnStoreAPI();
        }
        return EnsureGpuSparseRgFixed(ctx, *rg_view.Collection(), table_hash, total_rows, col_idx,
                                      col_type, surviving, store);
    }
    const TzdbTableHandle &tz = *rg_view.Tzdb();
    if (!TqexGpuStoreEnabled() || total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    if (cidx >= tz.num_cols()) {
        return false;
    }
    const TzdbColSchema &sc = tz.col_schema(cidx);
    if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.type_width == 0u || sc.type_width > 8u) {
        return false;
    }

    if (!store) {
        if (!NativeAggregateBackend::IsFastScanReadyNow()) {
            if (!NativeAggregateBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            std::vector<tqex::RowGroupInfo> cand_rgs;
            std::vector<uint32_t> cand_rg_ids;
            std::unordered_set<uint32_t> seen_rgs;
            cand_rgs.reserve(surviving.size());
            cand_rg_ids.reserve(surviving.size());
            for (size_t i = 0; i < surviving.size(); ++i) {
                const tqex::RowGroupInfo &rg = surviving[i];
                if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
                    continue;
                }
                if (rg.rg_idx >= tz.rg_count()) {
                    return false;
                }
                cand_rgs.push_back(rg);
                cand_rg_ids.push_back(rg.rg_idx);
            }
            if (cand_rgs.empty()) {
                tqex::SetStorageBackend("tzdb");
                tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
                tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
                return true;
            }
            NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
            std::vector<uint8_t> raw_buf;
            std::vector<uint64_t> chunk_offs;
            std::vector<uint8_t> chunk_codecs;
            std::vector<uint32_t> chunk_cbytes;
            std::string err;
            if (!tz.ReadColumnChunksForGpu(cidx, cand_rg_ids.data(),
                                           static_cast<uint32_t>(cand_rg_ids.size()), raw_buf,
                                           chunk_offs, chunk_codecs, chunk_cbytes, err) ||
                chunk_offs.size() != cand_rgs.size()) {
                return false;
            }
            store = NativeAggregateBackend::FastGpuColumnStoreAPI();
            if (!store || !store->has_sparse_rg || !store->upload_tzdb_fixed_sparse_rg) {
                return false;
            }
            tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
            const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
            for (size_t i = 0; i < cand_rgs.size(); ++i) {
                const tqex::RowGroupInfo &rg = cand_rgs[i];
                if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
                    tqex_gpu_store::COL_FIXED_COMP) {
                    continue;
                }
                TzdbFixedDecodeChunkDesc desc;
                tz.FillGpuFixedChunkDesc(cidx, rg.rg_idx, desc, true);
                desc.compressed_bytes = chunk_cbytes[i];
                desc.outer_codec = chunk_codecs[i];
                const uint8_t *rg_src =
                    (chunk_cbytes[i] > 0u) ? (raw_buf.data() + chunk_offs[i]) : nullptr;
                const int rc = store->upload_tzdb_fixed_sparse_rg(
                    key, rg.rg_idx, rg.row_start, rg.row_count, &desc, rg_src,
                    static_cast<size_t>(chunk_cbytes[i]),
                    (desc.validity_mode != TZDB_VAL_ALL_VALID) ? 1 : 0,
                    static_cast<int32_t>(sc.logical_type));
                if (rc != 0) {
                    return false;
                }
                tqex::AddStorageRgLoaded(1);
                tqex::AddStorageCompressedSegsLoaded(1);
            }
            tqex::SetStorageBackend("tzdb");
            tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
            tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
            return true;
        }
        store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    }
    if (!store || !store->has_sparse_rg || !store->upload_tzdb_fixed_sparse_rg) {
        return false;
    }

    bool any_missing = false;
    for (size_t i = 0; i < surviving.size(); ++i) {
        if (surviving[i].row_count == 0u) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, surviving[i].rg_idx) !=
            tqex_gpu_store::COL_FIXED_COMP) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    std::vector<tqex::RowGroupInfo> missing_rgs;
    std::vector<uint32_t> missing_rg_ids;
    std::unordered_set<uint32_t> seen_rgs;
    missing_rgs.reserve(surviving.size());
    missing_rg_ids.reserve(surviving.size());
    for (size_t i = 0; i < surviving.size(); ++i) {
        const tqex::RowGroupInfo &rg = surviving[i];
        if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
            tqex_gpu_store::COL_FIXED_COMP) {
            continue;
        }
        if (rg.rg_idx >= tz.rg_count()) {
            return false;
        }
        missing_rgs.push_back(rg);
        missing_rg_ids.push_back(rg.rg_idx);
    }
    if (missing_rgs.empty()) {
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    std::vector<uint8_t> raw_buf;
    std::vector<uint64_t> chunk_offs;
    std::vector<uint8_t> chunk_codecs;
    std::vector<uint32_t> chunk_cbytes;
    std::string err;
    if (!tz.ReadColumnChunksForGpu(cidx, missing_rg_ids.data(),
                                   static_cast<uint32_t>(missing_rg_ids.size()), raw_buf,
                                   chunk_offs, chunk_codecs, chunk_cbytes, err) ||
        chunk_offs.size() != missing_rgs.size()) {
        return false;
    }

    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
    for (size_t i = 0; i < missing_rgs.size(); ++i) {
        const tqex::RowGroupInfo &rg = missing_rgs[i];
        TzdbFixedDecodeChunkDesc desc;
        tz.FillGpuFixedChunkDesc(cidx, rg.rg_idx, desc, true);
        desc.compressed_bytes = chunk_cbytes[i];
        desc.outer_codec = chunk_codecs[i];
        const uint8_t *rg_src =
            (chunk_cbytes[i] > 0u) ? (raw_buf.data() + chunk_offs[i]) : nullptr;
        const int rc = store->upload_tzdb_fixed_sparse_rg(
            key, rg.rg_idx, rg.row_start, rg.row_count, &desc, rg_src,
            static_cast<size_t>(chunk_cbytes[i]),
            (desc.validity_mode != TZDB_VAL_ALL_VALID) ? 1 : 0,
            static_cast<int32_t>(sc.logical_type));
        if (rc != 0) {
            return false;
        }
        tqex::AddStorageRgLoaded(1);
        tqex::AddStorageCompressedSegsLoaded(1);
    }
    tqex::SetStorageBackend("tzdb");
    tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz.transport_kind()));
    tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
    return true;
}

bool TqexExtractIntConstant(const Value &v, int64_t &out) {
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: out = v.GetValue<int32_t>(); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::DATE: out = v.GetValue<date_t>().days; return true;
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: out = BigIntValue::Get(v); return true;
    default: return false;
    }
}

bool TqexExtractSingleIntFilter(const TableFilter &tf, int32_t &pred_op_out, int64_t &val_out) {
    using namespace tqex_tcr_fused;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && TqexExtractSingleIntFilter(*opt.child_filter, pred_op_out, val_out);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        const TableFilter *found = nullptr;
        for (const auto &ch : conj.child_filters) {
            if (!ch) continue;
            if (ch->filter_type == TableFilterType::IS_NOT_NULL) continue;
            if (found) return false;
            found = ch.get();
        }
        return found && TqexExtractSingleIntFilter(*found, pred_op_out, val_out);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    int64_t c = 0;
    if (!TqexExtractIntConstant(cmp.constant, c)) return false;
    switch (cmp.comparison_type) {
    case ExpressionType::COMPARE_NOTEQUAL:
        pred_op_out = PRED_NE;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_EQUAL:
        pred_op_out = PRED_EQ;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        pred_op_out = PRED_GT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        pred_op_out = PRED_LT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::min()) return false;
        pred_op_out = PRED_GT;
        val_out = c - 1LL;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::max()) return false;
        pred_op_out = PRED_LT;
        val_out = c + 1LL;
        return true;
    default:
        return false;
    }
}

#else

bool TqexGpuStoreEnabled() { return false; }
uint64_t TqexGpuTableHash(DuckTableEntry &) { return 0ULL; }
unsigned TqexGpuStoreWorkers(ClientContext &, uint64_t) { return 1u; }
bool EnsureGpuTzdbFixedCompColumnLazyStore(const TzdbTableHandle &, uint64_t, uint32_t) {
    return false;
}
bool PrefetchTzdbFixedColumnAndWaitGpu(const TzdbTableHandle &, uint64_t, uint32_t,
                                       const tqex_gpu_store::GpuColumnStoreAPI **out_store) {
    if (out_store) {
        *out_store = nullptr;
    }
    return false;
}
bool EnsureGpuTzdbFixedCompColumn(const TzdbTableHandle &, uint64_t, uint32_t,
                                  const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}
bool EnsureGpuFixedColumn(ClientContext &, DuckTableEntry &, StorageIndex,
                          const LogicalType &, unsigned,
                          const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}
bool EnsureGpuFixedCompColumn(ClientContext &, DuckTableEntry &, uint64_t, uint64_t, StorageIndex,
                              const LogicalType &, const tqex_gpu_store::GpuColumnStoreAPI *,
                              bool) {
    return false;
}
bool EnsureGpuFixedCompColumn(ClientContext &, DuckTableEntry &, StorageIndex,
                              const LogicalType &, const tqex_gpu_store::GpuColumnStoreAPI *,
                              bool) {
    return false;
}
bool EnsureGpuFixedCompColumns(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                               const std::vector<GpuFixedCompColSpec> &,
                               const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuFixedCompColumns(ClientContext &, DuckTableEntry &,
                               const std::vector<GpuFixedCompColSpec> &,
                               const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuMixedCompColumns(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                               const std::vector<GpuFixedCompColSpec> &,
                               const std::vector<StorageIndex> &,
                               const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuSparseRgFixed(ClientContext &, RowGroupCollection &, uint64_t, uint64_t,
                            StorageIndex, const LogicalType &,
                            const std::vector<tqex::RowGroupInfo> &,
                            const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}
bool EnsureGpuSparseRgFixed(ClientContext &, const tqex::RowGroupCollectionView &, uint64_t,
                            uint64_t, StorageIndex, const LogicalType &,
                            const std::vector<tqex::RowGroupInfo> &,
                            const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
