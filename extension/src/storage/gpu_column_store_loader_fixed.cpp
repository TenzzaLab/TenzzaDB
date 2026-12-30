// SPDX-License-Identifier: Apache-2.0
// Parallel DuckDB -> GPU Resident Column Store loader (fixed-width, mixed, and sparse RG paths).
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/storage_workers.hpp"
#include "planner/column_type.hpp"
#include "storage/packed_varchar_reader.hpp"
#include "tenzza_types.h"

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
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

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
static bool UploadRawFixedBits(const TenzzaColumnStoreAPI *store,
                               const TenzzaColKey &key, uint64_t rows, uint8_t width, bool is_float,
                               const std::vector<uint8_t> &raw, const std::vector<uint8_t> &valid) {
    if (!store || !store->upload_fixed_comp || !width || width > 8u ||
        !rows || rows > (1ULL << 30) || raw.size() != rows * width ||
        (!valid.empty() && valid.size() != rows)) return false;
    // Full segments end on both validity-word and GPU payload boundaries.
    const uint64_t segment_rows = 65536u;
    std::vector<TenzzaFixedCompSegInput> segs((rows + segment_rows - 1u) / segment_rows);
    std::vector<uint64_t> masks(valid.empty() ? 0u : (rows + 63u) / 64u, 0u);
    bool any_null = false;
    for (size_t s = 0; s < segs.size(); ++s) {
        TenzzaFixedCompSegInput &seg = segs[s];
        seg.row_start = s * segment_rows;
        seg.row_count = static_cast<uint32_t>(std::min<uint64_t>(segment_rows, rows - seg.row_start));
        seg.src_width = width;
        // Raw float lanes keep their original width. Unsigned integers
        // use the regular zero-extending decoder.
        seg.is_signed = is_float ? 1u : 0u;
        seg.has_minmax = 0;
        seg.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
        seg.valid_kind = TENZZA_VALID_ALL_VALID;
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
            seg.encoding = TENZZA_FIXED_SEG_CONST_ALL_NULL;
            seg.valid_kind = TENZZA_VALID_ALL_NULL;
            seg.payload_bytes = 0u;
            seg.payload_ptr = nullptr;
        } else {
            seg.valid_kind = TENZZA_VALID_BITMASK;
            seg.valid_bytes = ((seg.row_count + 63u) / 64u) * 8u;
            seg.valid_bits_ptr = words;
        }
    }
    if (store->upload_fixed_comp(key, segs.data(), static_cast<uint32_t>(segs.size()),
                                 rows, width, is_float ? 1 : 0, any_null ? 1 : 0) != 0) return false;
    SetStorageColLayout(TENZZA_COL_FIXED_COMP);
    return true;
}

struct TzdbFixedStreamWaveCtx {
    const TzdbTableHandle *tz;
    uint32_t cidx;
    PreReadTzdbWaveCache *pre;
    const std::vector<bool> *active_rgs_or_null;
    uint64_t pruned_sentinel_raw_u64;
    bool pruned_use_all_null;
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
    const bool ok =
        (wctx->active_rgs_or_null != nullptr)
            ? wctx->tz->ReadColumnWaveIntoPinnedFiltered(
                  wctx->cidx, rg_begin, rg_end, wctx->active_rgs_or_null, dst_pinned_4k, dst_cap,
                  offs, codecs, cbytes, written, err)
            : ServeTzdbWaveFromPreReadOrDisk(*wctx->tz, wctx->cidx, wctx->pre, rg_begin, rg_end,
                                             dst_pinned_4k, dst_cap, offs, codecs, cbytes, written,
                                             err);
    if (!ok) {
        return -1;
    }
    const uint32_t wn = rg_end - rg_begin;
    bool wave_has_pruned = false;
    for (uint32_t k = 0u; k < wn; ++k) {
        const uint32_t rg = rg_begin + k;
        if (wctx->active_rgs_or_null != nullptr &&
            (rg >= wctx->active_rgs_or_null->size() || !(*wctx->active_rgs_or_null)[rg])) {
            wave_has_pruned = true;
            continue;
        }
        wave_descs[k].src_offset = offs[k];
        wave_descs[k].outer_codec = codecs[k];
        wave_descs[k].compressed_bytes = cbytes[k];
    }
    if (wave_has_pruned) {
        if (wctx->pruned_use_all_null) {
            for (uint32_t k = 0u; k < wn; ++k) {
                const uint32_t rg = rg_begin + k;
                if (rg >= wctx->active_rgs_or_null->size() || !(*wctx->active_rgs_or_null)[rg]) {
                    wave_descs[k].src_offset = 0u;
                    wave_descs[k].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                    wave_descs[k].compressed_bytes = 0u;
                    wave_descs[k].uncompressed_bytes = 0u;
                }
            }
        } else {
            const size_t pad_off = static_cast<size_t>(tzdb_align_up_u64(written, 8u));
            if (pad_off + 8u > dst_cap) {
                return -1;
            }
            std::memcpy(dst_pinned_4k + pad_off, &wctx->pruned_sentinel_raw_u64, 8u);
            written = pad_off + 8u;
            for (uint32_t k = 0u; k < wn; ++k) {
                const uint32_t rg = rg_begin + k;
                if (rg >= wctx->active_rgs_or_null->size() || !(*wctx->active_rgs_or_null)[rg]) {
                    wave_descs[k].src_offset = pad_off;
                    wave_descs[k].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                    wave_descs[k].compressed_bytes = 8u;
                    wave_descs[k].uncompressed_bytes = 8u;
                }
            }
        }
    }
    if (out_bytes_written) *out_bytes_written = written;
    return 0;
}

static bool UploadTzdbFixedColumnWithPreReadUnlocked(
    const TzdbTableHandle &tz, const TenzzaColKey &key, uint32_t cidx, uint64_t total_rows,
    PreReadTzdbWaveCache *pre, const TenzzaColumnStoreAPI *store,
    const std::vector<bool> *active_rgs_or_null = nullptr) {
    if (!store || (!store->upload_tzdb_fixed_stream && !store->upload_tzdb_fixed_col) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    const int32_t recheck = store->has_col(key);
    if (recheck == TENZZA_COL_FIXED_COMP || recheck == TENZZA_COL_FIXED) {
        if (pre) pre->Clear();
        tenzza::SetStorageBackend("tzdb");
        tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz.transport_kind()));
        tenzza::SetStorageColLayout(recheck);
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
    const bool int_i64_safe =
        (sc.logical_type != TZDB_TYPE_FLOAT && sc.logical_type != TZDB_TYPE_DOUBLE &&
         sc.logical_type != TZDB_TYPE_UINT64);
    bool has_int_sentinel = false;
    int64_t int_sentinel = 0;
    std::vector<TzdbFixedDecodeChunkDesc> descs(num_rgs);
    bool any_null = false;
    bool any_pruned = false;
    uint32_t loaded_rgs = 0u;
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        tz.FillGpuFixedChunkDesc(cidx, rg, descs[rg], false);
        if (active_rgs_or_null != nullptr &&
            (rg >= active_rgs_or_null->size() || !(*active_rgs_or_null)[rg])) {
            any_pruned = true;
            continue;
        }
        ++loaded_rgs;
        if (descs[rg].validity_mode != TZDB_VAL_ALL_VALID) {
            any_null = true;
        }
        if (int_i64_safe && !has_int_sentinel &&
            descs[rg].validity_mode != TZDB_VAL_ALL_NULL &&
            descs[rg].has_minmax != 0u && descs[rg].min_val <= descs[rg].max_val) {
            int_sentinel = descs[rg].min_val;
            has_int_sentinel = true;
        }
    }
    const bool pruned_use_all_null = any_null;
    const uint64_t pruned_sentinel_raw_u64 =
        (!pruned_use_all_null && has_int_sentinel) ? static_cast<uint64_t>(int_sentinel) : 0ULL;
    if (any_pruned) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            if (rg < active_rgs_or_null->size() && (*active_rgs_or_null)[rg]) continue;
            if (pruned_use_all_null) {
                // Nullable column already has any_null == true: keep pruned RGs as
                // TZDB_VAL_ALL_NULL to avoid synthesizing phantom [0, 0] MinMax bounds or
                // writing sentinel bytes.
                descs[rg].validity_mode = TZDB_VAL_ALL_NULL;
                descs[rg].inner_codec = TZDB_INNER_CONSTANT;
                descs[rg].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                descs[rg].compressed_bytes = 0u;
                descs[rg].uncompressed_bytes = 0u;
                descs[rg].has_minmax = 0u;
                descs[rg].min_val = 0;
                descs[rg].max_val = 0;
            } else {
                // Pruned RGs are masked out by filter_bitmask; use a zero-VRAM non-null constant
                // placeholder so NOT-NULL .tzdb columns preserve col->has_null == false and exact
                // surviving-RG [min_val, max_val] bounds instead of poisoning with TZDB_VAL_ALL_NULL.
                descs[rg].validity_mode = TZDB_VAL_ALL_VALID;
                descs[rg].inner_codec = TZDB_INNER_CONSTANT;
                descs[rg].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                descs[rg].compressed_bytes = 8u;
                descs[rg].uncompressed_bytes = 8u;
                if (has_int_sentinel) {
                    descs[rg].has_minmax = 1u;
                    descs[rg].min_val = int_sentinel;
                    descs[rg].max_val = int_sentinel;
                } else {
                    descs[rg].has_minmax = 0u;
                    descs[rg].min_val = 0;
                    descs[rg].max_val = 0;
                }
            }
        }
    }
    int rc = -1;
    if (store->upload_tzdb_fixed_stream) {
        TzdbFixedStreamWaveCtx wctx{&tz, cidx, pre, active_rgs_or_null, pruned_sentinel_raw_u64,
                                    pruned_use_all_null};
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
        if (!tz.ReadColumnChunksForGpuFiltered(cidx, active_rgs_or_null, raw_buf, chunk_offs,
                                               chunk_codecs, chunk_cbytes, err) ||
            chunk_offs.size() != static_cast<size_t>(num_rgs)) {
            return false;
        }
        size_t pad_off = 0u;
        if (any_pruned && !pruned_use_all_null) {
            pad_off = static_cast<size_t>(tzdb_align_up_u64(raw_buf.size(), 8u));
            raw_buf.resize(pad_off + 8u, 0u);
            std::memcpy(raw_buf.data() + pad_off, &pruned_sentinel_raw_u64, 8u);
        }
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            if (any_pruned &&
                (rg >= active_rgs_or_null->size() || !(*active_rgs_or_null)[rg])) {
                descs[rg].src_offset = pruned_use_all_null ? 0u : pad_off;
                descs[rg].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                descs[rg].compressed_bytes = pruned_use_all_null ? 0u : 8u;
                descs[rg].uncompressed_bytes = pruned_use_all_null ? 0u : 8u;
                continue;
            }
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
    tenzza::SetStorageBackend("tzdb");
    tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz.transport_kind()));
    const int32_t loaded_layout = store->has_col(key);
    tenzza::SetStorageColLayout(loaded_layout != TENZZA_COL_ABSENT
                                  ? loaded_layout
                                  : TENZZA_COL_FIXED_COMP);
    tenzza::AddStorageCompressedSegsLoaded(static_cast<int64_t>(loaded_rgs));
    return true;
}

static bool UploadTzdbFixedColumnUnlocked(const TzdbTableHandle &tz,
                                          const TenzzaColKey &key, uint32_t cidx,
                                          uint64_t total_rows,
                                          const TenzzaColumnStoreAPI *store) {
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
    if (num_rgs == 0u || NativeEngineBackend::IsFastScanReadyNow()) {
        return true;
    }
    out.cidx = cidx;
    out.rg_loc.assign(num_rgs, std::make_pair(UINT32_MAX, UINT32_MAX));
    const size_t kPreWaveTargetBytes = 56ULL << 20;
    const size_t kPreWaveHardCapBytes = 60ULL << 20;
    uint32_t rg = 0u;
    while (rg < num_rgs && out.total_bytes < max_bytes &&
           !NativeEngineBackend::IsFastScanReadyNow()) {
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
            slab.codecs.assign(rg_e - rg_b, static_cast<uint8_t>(TENZZA_CODEC_NONE));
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
    out_codecs.assign(wn, static_cast<uint8_t>(TENZZA_CODEC_NONE));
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
    if (!TenzzaGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    if (NativeEngineBackend::IsFastScanReadyNow()) {
        const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI();
        return EnsureGpuTzdbFixedCompColumn(tz, table_hash, cidx, store);
    }
    if (!NativeEngineBackend::HasFastGpuDeviceNode()) {
        return false;
    }
    const TzdbColSchema &sc = tz.col_schema(cidx);
    if (tz.rg_count() == 0u || sc.logical_type == TZDB_TYPE_VARCHAR || sc.type_width == 0u ||
        sc.type_width > 8u) {
        return false;
    }

    // Strictly in-query bounded streaming overlap: pre-read prefix waves while GPU initializes,
    // stopping the instant GPU init completes, then feed into upload_tzdb_fixed_stream!
    NativeEngineBackend::KickoffAsyncWarmFastScan(0);
    PreReadTzdbWaveCache pre;
    PreReadTzdbColumnWavesWhileGpuInit(tz, cidx, total_rows, kColdTzdbPreReadMemBudgetBytes, pre);

    const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (!store) {
        return false;
    }
    const TenzzaColKey key{table_hash, total_rows, cidx, 0u};
    const int32_t cur = store->has_col(key);
    if (cur == TENZZA_COL_FIXED_COMP || cur == TENZZA_COL_FIXED) {
        tenzza::SetStorageBackend("tzdb");
        tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz.transport_kind()));
        tenzza::SetStorageColLayout(cur);
        return true;
    }
    tenzza::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    return UploadTzdbFixedColumnWithPreReadUnlocked(tz, key, cidx, total_rows, &pre, store);
}

bool PrefetchTzdbFixedColumnAndWaitGpu(const TzdbTableHandle &tz, uint64_t table_hash,
                                       uint32_t cidx,
                                       const TenzzaColumnStoreAPI **out_store) {
    if (out_store) {
        *out_store = nullptr;
    }
    const bool ok = EnsureGpuTzdbFixedCompColumnLazyStore(tz, table_hash, cidx);
    if (ok && out_store) {
        *out_store = NativeEngineBackend::FastGpuColumnStoreAPI();
    }
    return ok;
}

bool EnsureGpuTzdbFixedCompColumn(const TzdbTableHandle &tz, uint64_t table_hash, uint32_t cidx,
                                  const TenzzaColumnStoreAPI *store) {
    if (!store) {
        return EnsureGpuTzdbFixedCompColumnLazyStore(tz, table_hash, cidx);
    }
    const uint64_t total_rows = tz.total_rows();
    if (!TenzzaGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols()) {
        return false;
    }
    const TenzzaColKey key{table_hash, total_rows, cidx, 0u};
    const int32_t cur = store->has_col(key);
    if (cur == TENZZA_COL_FIXED_COMP || cur == TENZZA_COL_FIXED) {
        tenzza::SetStorageBackend("tzdb");
        tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz.transport_kind()));
        tenzza::SetStorageColLayout(cur);
        return true;
    }
    tenzza::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const int32_t recheck = store->has_col(key);
    if (recheck == TENZZA_COL_FIXED_COMP || recheck == TENZZA_COL_FIXED) {
        tenzza::SetStorageBackend("tzdb");
        tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz.transport_kind()));
        tenzza::SetStorageColLayout(recheck);
        return true;
    }
    return UploadTzdbFixedColumnUnlocked(tz, key, cidx, total_rows, store);
}

bool EnsureGpuTzdbFixedCompColumnFiltered(const TzdbTableHandle &tz,
                                          const TenzzaColKey &filtered_key, uint32_t cidx,
                                          const std::vector<bool> *active_rgs_or_null,
                                          const TenzzaColumnStoreAPI *store) {
    if (active_rgs_or_null == nullptr) {
        return EnsureGpuTzdbFixedCompColumn(tz, filtered_key.table_hash, cidx, store);
    }
    if (!store) {
        store = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (!store) return false;
    }
    const uint64_t total_rows = tz.total_rows();
    if (!TenzzaGpuStoreEnabled() || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        cidx >= tz.num_cols() || filtered_key.row_count != total_rows) {
        return false;
    }
    const int32_t cur = store->has_col(filtered_key);
    if (cur == TENZZA_COL_FIXED_COMP || cur == TENZZA_COL_FIXED) {
        tenzza::SetStorageBackend("tzdb");
        tenzza::SetStorageIoTransport(tenzza::IoTransportKindToName(tz.transport_kind()));
        tenzza::SetStorageColLayout(cur);
        return true;
    }
    tenzza::ScopedGpuUploadStripes stripe_lock(filtered_key.table_hash, cidx);
    return UploadTzdbFixedColumnWithPreReadUnlocked(tz, filtered_key, cidx, total_rows, nullptr,
                                                    store, active_rgs_or_null);
}

bool TenzzaGpuStoreEnabled() {
    const char *env = std::getenv("TENZZA_GPU_COLUMN_STORE");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

uint64_t TenzzaGpuTableHash(DuckTableEntry &dt) {
    return ComputeVersionedGpuTableHash(dt);
}

unsigned TenzzaGpuStoreWorkers(ClientContext &ctx, uint64_t total_rows) {
    return static_cast<unsigned>(storage_workers::ForRows(ctx, total_rows));
}

bool EnsureGpuFixedColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                         uint64_t total_rows, StorageIndex col_idx,
                                         const LogicalType &col_type, unsigned workers,
                                         const TenzzaColumnStoreAPI *store) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const TenzzaColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == TENZZA_COL_FIXED || cur == TENZZA_COL_FIXED_COMP) {
        tenzza::SetStorageColLayout(cur);
        return true;
    }

    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
        return UploadTzdbFixedColumnUnlocked(*tz, key, cidx, total_rows, store);
    }

    const auto info = ResolveColumnType(col_type);
    const auto layout = info.ResidentLayout();
    if (layout != ResidentLayout::INTEGER && layout != ResidentLayout::RAW_BITS) return false;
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

    const unsigned nw = std::max(1u, std::min(workers, TenzzaGpuStoreWorkers(ctx, total_rows)));
    if (!storage_workers::Run(nw, failed, worker_fn)) return false;

    if (layout == ResidentLayout::RAW_BITS) {
        const bool is_float = info.dtype == TENZZA_DTYPE_F32 || info.dtype == TENZZA_DTYPE_F64;
        return UploadRawFixedBits(store, key, total_rows, static_cast<uint8_t>(src_w), is_float, raw, valid);
    }
    const bool hn = has_null.load(std::memory_order_acquire);
    if (store->upload_fixed(key, raw.data(), src_w, hn ? valid.data() : nullptr,
                            total_rows, hn ? 1 : 0) != 0) {
        return false;
    }
    tenzza::SetStorageColLayout(TENZZA_COL_FIXED);
    return true;
}

bool EnsureGpuFixedColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                 const LogicalType &col_type, unsigned workers,
                                 const TenzzaColumnStoreAPI *store) {
    if (!store || !TenzzaGpuStoreEnabled() || !TenzzaIsReadOnlyCheckpointedTable(ctx, dt)) return false;
    const uint64_t total_rows = TenzzaGetTableTotalRows(ctx, dt);
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    const uint64_t th = TenzzaGpuTableHash(dt);
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const TenzzaColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == TENZZA_COL_FIXED || cur == TENZZA_COL_FIXED_COMP) {
        tenzza::SetStorageColLayout(cur);
        return true;
    }
    tenzza::ScopedGpuUploadStripes stripe_lock(th, cidx);
    return EnsureGpuFixedColumnUnlocked(ctx, dt, th, total_rows, col_idx, col_type, workers, store);
}

bool EnsureGpuFixedCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                             uint64_t table_hash, uint64_t total_rows,
                                             StorageIndex col_idx, const LogicalType &col_type,
                                             const TenzzaColumnStoreAPI *store,
                                             bool allow_fallback, unsigned fallback_workers,
                                             size_t read_threads) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const TenzzaColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == TENZZA_COL_FIXED_COMP || cur == TENZZA_COL_FIXED) {
        tenzza::SetStorageColLayout(cur);
        return true;
    }

    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
        return UploadTzdbFixedColumnUnlocked(*tz, key, cidx, total_rows, store);
    }

    if (store->upload_fixed_comp) {
        tenzza::FixedCompSegmentBatch batch;
        if (tenzza::ReadPersistentFixedColumnSegmentsParallel(ctx, dt, col_idx, col_type, batch,
                                                            read_threads) &&
            !batch.segs.empty() && batch.total_rows == total_rows) {
            if (store->upload_fixed_comp(
                    key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()), total_rows,
                    static_cast<int32_t>(batch.src_width), static_cast<int32_t>(batch.is_signed),
                    batch.has_null ? 1 : 0) == 0) {
                tenzza::SetStorageColLayout(TENZZA_COL_FIXED_COMP);
                tenzza::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
                return true;
            }
        }
    }

    tenzza::AddStorageRgScanFallback(1);
    if (!allow_fallback) {
        return false;
    }
    return EnsureGpuFixedColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                        fallback_workers, store);
}

bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                     uint64_t total_rows, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const TenzzaColumnStoreAPI *store,
                                     bool allow_fallback) {
    if (!TenzzaGpuStoreEnabled() || !TenzzaIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    if (!store) {
        if (!NativeEngineBackend::IsFastScanReadyNow()) {
            if (!NativeEngineBackend::HasFastGpuDeviceNode()) {
                return false;
            }
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                if (tz->total_rows() == total_rows) {
                    return EnsureGpuTzdbFixedCompColumnLazyStore(*tz, table_hash, cidx);
                }
            }
            NativeEngineBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (!store) {
            return false;
        }
    }
    const TenzzaColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == TENZZA_COL_FIXED_COMP || cur == TENZZA_COL_FIXED) {
        tenzza::SetStorageColLayout(cur);
        return true;
    }
    tenzza::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const unsigned fb_workers = TenzzaGpuStoreWorkers(ctx, total_rows);
    return EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                            store, allow_fallback, fb_workers, fb_workers);
}

bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const TenzzaColumnStoreAPI *store,
                                     bool allow_fallback) {
    if (!TenzzaGpuStoreEnabled() || !TenzzaIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TenzzaGetTableTotalRows(ctx, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumn(ctx, dt, TenzzaGpuTableHash(dt), total_rows, col_idx, col_type,
                                    store, allow_fallback);
}

bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &cols,
                                      const TenzzaColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!TenzzaGpuStoreEnabled() || !TenzzaIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    if (!store) {
        if (!NativeEngineBackend::IsFastScanReadyNow()) {
            if (!NativeEngineBackend::HasFastGpuDeviceNode()) {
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
                    NativeEngineBackend::KickoffAsyncWarmFastScan(0);
                    std::vector<PreReadTzdbWaveCache> pre_cols(uniq_cidxs.size());
                    size_t pre_bytes = 0u;
                    for (size_t i = 0; i < uniq_cidxs.size(); ++i) {
                        if (NativeEngineBackend::IsFastScanReadyNow() ||
                            pre_bytes >= kColdTzdbPreReadMemBudgetBytes) {
                            break;
                        }
                        PreReadTzdbColumnWavesWhileGpuInit(
                            *tz, uniq_cidxs[i], total_rows,
                            kColdTzdbPreReadMemBudgetBytes - pre_bytes, pre_cols[i]);
                        pre_bytes += pre_cols[i].total_bytes;
                    }
                    store = NativeEngineBackend::FastGpuColumnStoreAPI();
                    if (!store) {
                        return false;
                    }
                    tenzza::ScopedGpuUploadStripes stripe_lock(table_hash, uniq_cidxs);
                    const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), uniq_cidxs.size());
                    std::atomic<size_t> next_idx(0u);
                    std::atomic<bool> failed(false);
                    tenzza::TenzzaStorageStatsState *parent_stats = tenzza::CurrentStorageStatsState();
                    auto cold_worker = [&](size_t) {
                        tenzza::ScopedStorageStatsContext worker_stats_guard(parent_stats);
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
                                const TenzzaColKey key{table_hash, total_rows, cidx, 0u};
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
            NativeEngineBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeEngineBackend::FastGpuColumnStoreAPI();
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
        const TenzzaColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == TENZZA_COL_FIXED_COMP || cur == TENZZA_COL_FIXED) {
            tenzza::SetStorageColLayout(cur);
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
    tenzza::ScopedGpuUploadStripes stripe_lock(table_hash, missing_cidxs);
    const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), missing.size());

    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tenzza::TenzzaStorageStatsState *parent_stats = tenzza::CurrentStorageStatsState();
    auto worker_fn = [&](size_t worker) {
        const unsigned readers = static_cast<unsigned>(team.Share(worker));
        tenzza::ScopedStorageStatsContext worker_stats_guard(parent_stats);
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
                                      const TenzzaColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!TenzzaGpuStoreEnabled() || !TenzzaIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = TenzzaGetTableTotalRows(ctx, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumns(ctx, dt, TenzzaGpuTableHash(dt), total_rows, cols, store,
                                     allow_fallback);
}

// Concurrently loads missing fixed and VARCHAR native compressed columns under one ascending-order
// ScopedGpuUploadStripes acquisition (bounded by PinnedRingPool slots and BufferManager memory).
bool EnsureGpuMixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &fixed_cols,
                                      const std::vector<StorageIndex> &str_cols,
                                      const TenzzaColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (fixed_cols.empty() && str_cols.empty()) {
        return true;
    }
    if (!TenzzaGpuStoreEnabled() || !TenzzaIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    if (!store) {
        if (!NativeEngineBackend::IsFastScanReadyNow()) {
            if (!NativeEngineBackend::HasFastGpuDeviceNode()) {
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
                        NativeEngineBackend::KickoffAsyncWarmFastScan(0);
                        std::vector<PreReadTzdbWaveCache> pre_waves(tasks.size());
                        size_t pre_bytes = 0u;
                        for (size_t i = 0; i < tasks.size(); ++i) {
                            if (NativeEngineBackend::IsFastScanReadyNow() ||
                                pre_bytes >= kColdTzdbPreReadMemBudgetBytes) {
                                break;
                            }
                            PreReadTzdbColumnWavesWhileGpuInit(
                                *tz, tasks[i].cidx, total_rows,
                                kColdTzdbPreReadMemBudgetBytes - pre_bytes, pre_waves[i]);
                            pre_bytes += pre_waves[i].total_bytes;
                        }
                        store = NativeEngineBackend::FastGpuColumnStoreAPI();
                        if (!store) {
                            return false;
                        }
                        tenzza::ScopedGpuUploadStripes stripe_lock(table_hash, all_cidxs);
                        const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows), tasks.size());
                        const size_t max_concurrent_str = storage_workers::kVarcharWaveSlots;
                        std::mutex str_perm_mu;
                        std::condition_variable str_perm_cv;
                        size_t str_active = 0u;
                        std::atomic<size_t> next_idx(0u);
                        std::atomic<bool> failed(false);
                        tenzza::TenzzaStorageStatsState *parent_stats =
                            tenzza::CurrentStorageStatsState();
                        auto cold_worker = [&](size_t worker) {
                            const unsigned readers = static_cast<unsigned>(team.Share(worker));
                            tenzza::ScopedStorageStatsContext worker_stats_guard(parent_stats);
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
                                    const TenzzaColKey key{table_hash, total_rows,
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
                            const TenzzaColKey skey{table_hash, total_rows, last_scidx,
                                                              0u};
                            const int32_t slayout = store->has_col(skey);
                            if (slayout != TENZZA_COL_ABSENT) {
                                tenzza::SetStorageColLayout(slayout);
                            }
                        }
                        return true;
                    }
                }
            }
            NativeEngineBackend::KickoffAsyncWarmFastScan(0);
        }
        store = NativeEngineBackend::FastGpuColumnStoreAPI();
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
        const TenzzaColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == TENZZA_COL_FIXED_COMP || cur == TENZZA_COL_FIXED) {
            tenzza::SetStorageColLayout(cur);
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
        const TenzzaColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == TENZZA_COL_VARCHAR_NATIVE_COMP) {
            tenzza::SetStorageColLayout(cur);
            continue;
        }
        if (allow_fallback && (cur == TENZZA_COL_VARCHAR_DICT ||
                               cur == TENZZA_COL_VARCHAR_FLAT ||
                               cur == TENZZA_COL_VARCHAR_COMP)) {
            tenzza::SetStorageColLayout(cur);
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
            const TenzzaColKey skey{table_hash, total_rows, last_scidx, 0};
            const int32_t slayout = store->has_col(skey);
            if (slayout != TENZZA_COL_ABSENT) {
                tenzza::SetStorageColLayout(slayout);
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
    tenzza::ScopedGpuUploadStripes stripe_lock(table_hash, all_cidxs);
    const size_t str_mem_cap = std::max<size_t>(
        1u, GpuVarcharConcurrentMemCap(ctx, dt, total_rows, missing_str.size()));
    const storage_workers::Team team(storage_workers::ForRows(ctx, total_rows),
                                     missing_fixed.size() + str_mem_cap);

    std::mutex str_perm_mu;
    std::condition_variable str_perm_cv;
    size_t str_active = 0u;
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tenzza::TenzzaStorageStatsState *parent_stats = tenzza::CurrentStorageStatsState();
    auto worker_fn = [&](size_t worker) {
        const unsigned readers = static_cast<unsigned>(team.Share(worker));
        tenzza::ScopedStorageStatsContext worker_stats_guard(parent_stats);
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
        const TenzzaColKey skey{table_hash, total_rows, last_scidx, 0};
        const int32_t slayout = store->has_col(skey);
        if (slayout != TENZZA_COL_ABSENT) {
            tenzza::SetStorageColLayout(slayout);
        }
    }
    return true;
}

bool TenzzaExtractIntConstant(const Value &v, int64_t &out) {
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

bool TenzzaExtractSingleIntFilter(const TableFilter &tf, int32_t &pred_op_out, int64_t &val_out) {
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && TenzzaExtractSingleIntFilter(*opt.child_filter, pred_op_out, val_out);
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
        return found && TenzzaExtractSingleIntFilter(*found, pred_op_out, val_out);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    int64_t c = 0;
    if (!TenzzaExtractIntConstant(cmp.constant, c)) return false;
    switch (cmp.comparison_type) {
    case ExpressionType::COMPARE_NOTEQUAL:
        pred_op_out = TENZZA_PRED_NE;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_EQUAL:
        pred_op_out = TENZZA_PRED_EQ;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        pred_op_out = TENZZA_PRED_GT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        pred_op_out = TENZZA_PRED_LT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::min()) return false;
        pred_op_out = TENZZA_PRED_GT;
        val_out = c - 1LL;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::max()) return false;
        pred_op_out = TENZZA_PRED_LT;
        val_out = c + 1LL;
        return true;
    default:
        return false;
    }
}

#else

bool TenzzaGpuStoreEnabled() { return false; }
uint64_t TenzzaGpuTableHash(DuckTableEntry &) { return 0ULL; }
unsigned TenzzaGpuStoreWorkers(ClientContext &, uint64_t) { return 1u; }
bool EnsureGpuTzdbFixedCompColumnLazyStore(const TzdbTableHandle &, uint64_t, uint32_t) {
    return false;
}
bool PrefetchTzdbFixedColumnAndWaitGpu(const TzdbTableHandle &, uint64_t, uint32_t,
                                       const TenzzaColumnStoreAPI **out_store) {
    if (out_store) {
        *out_store = nullptr;
    }
    return false;
}
bool EnsureGpuTzdbFixedCompColumn(const TzdbTableHandle &, uint64_t, uint32_t,
                                  const TenzzaColumnStoreAPI *) {
    return false;
}
bool EnsureGpuTzdbFixedCompColumnFiltered(const TzdbTableHandle &, const TenzzaColKey &, uint32_t,
                                          const std::vector<bool> *,
                                          const TenzzaColumnStoreAPI *) {
    return false;
}
bool EnsureGpuFixedColumn(ClientContext &, DuckTableEntry &, StorageIndex,
                          const LogicalType &, unsigned,
                          const TenzzaColumnStoreAPI *) {
    return false;
}
bool EnsureGpuFixedCompColumn(ClientContext &, DuckTableEntry &, uint64_t, uint64_t, StorageIndex,
                              const LogicalType &, const TenzzaColumnStoreAPI *,
                              bool) {
    return false;
}
bool EnsureGpuFixedCompColumn(ClientContext &, DuckTableEntry &, StorageIndex,
                              const LogicalType &, const TenzzaColumnStoreAPI *,
                              bool) {
    return false;
}
bool EnsureGpuFixedCompColumns(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                               const std::vector<GpuFixedCompColSpec> &,
                               const TenzzaColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuFixedCompColumns(ClientContext &, DuckTableEntry &,
                               const std::vector<GpuFixedCompColSpec> &,
                               const TenzzaColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuMixedCompColumns(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                               const std::vector<GpuFixedCompColSpec> &,
                               const std::vector<StorageIndex> &,
                               const TenzzaColumnStoreAPI *, bool) {
    return false;
}

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
