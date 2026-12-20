// SPDX-License-Identifier: Apache-2.0
// TzdbTableHandle point-row lookup and multi-column row-ID gather paths.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

bool TzdbTableHandle::FetchRowsByIds(const std::vector<uint32_t> &row_ids,
                                     const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                                     std::string &err) const {
    std::vector<uint64_t> ids64(row_ids.size());
    for (size_t i = 0; i < row_ids.size(); ++i) {
        ids64[i] = static_cast<uint64_t>(row_ids[i]);
    }
    return FetchRowsByIds64(ids64, col_ids, out_chunk, err);
}

std::shared_ptr<const std::vector<uint8_t>> TzdbTableHandle::GetOrLoadInnerChunkCached(
    uint32_t col_idx, uint32_t rg_idx, std::string &err) const {
    const uint64_t key = (static_cast<uint64_t>(col_idx) << 32u) | static_cast<uint64_t>(rg_idx);
    {
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        auto it = point_cache_map_.find(key);
        if (it != point_cache_map_.end()) {
            point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_, it->second);
            return it->second->inner_bytes;
        }
    }

    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return nullptr;
    }
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    auto inner = std::make_shared<std::vector<uint8_t>>();
    if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.uncompressed_bytes > 0u &&
        cd.compressed_bytes > 0u) {
        std::vector<uint8_t> comp_buf;
        std::vector<uint64_t> comp_offs;
        if (!ReadColumnChunks(col_idx, &rg_idx, 1u, comp_buf, comp_offs, err,
                              /*prefer_direct=*/false)) {
            return nullptr;
        }
        const uint8_t *src = comp_buf.data() + comp_offs[0];
        if (cd.outer_codec == TENZZA_CODEC_NONE) {
            inner->assign(src, src + cd.compressed_bytes);
        } else {
            inner->resize(cd.uncompressed_bytes);
            if (!DecompressTzdbOuterCpu(cd.outer_codec, src, cd.compressed_bytes, inner->data(),
                                        cd.uncompressed_bytes, err,
                                        /*allow_parallel_blocks=*/false)) {
                return nullptr;
            }
        }
    }

    constexpr size_t kMaxPointCacheBytes = 512ULL << 20;
    const size_t entry_bytes = inner->size();
    if (entry_bytes <= (kMaxPointCacheBytes >> 2u)) {
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        auto it = point_cache_map_.find(key);
        if (it != point_cache_map_.end()) {
            point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_, it->second);
            return it->second->inner_bytes;
        }
        while (point_cache_bytes_ + entry_bytes > kMaxPointCacheBytes && !point_cache_lru_.empty()) {
            const auto &back = point_cache_lru_.back();
            point_cache_bytes_ -= back.inner_bytes ? back.inner_bytes->size() : 0u;
            point_cache_map_.erase(back.key);
            point_cache_lru_.pop_back();
        }
        point_cache_lru_.push_front(PointChunkCacheEntry{key, inner});
        point_cache_map_[key] = point_cache_lru_.begin();
        point_cache_bytes_ += entry_bytes;
    }
    return inner;
}

bool TzdbTableHandle::GatherPointRowsForUniqueCols(const std::vector<uint32_t> &unique_cols,
                                                   const std::vector<uint64_t> &row_ids,
                                                   std::vector<GatheredPointCol> &gathered_out,
                                                   std::string &err) const {
    gathered_out.clear();
    if (row_ids.empty()) {
        gathered_out.resize(unique_cols.size());
        return true;
    }

    // Map each row_id to (rg_idx, row_in_rg) via binary search over rg_row_starts_, and validate
    // every row_id against total_rows() even when unique_cols is empty (e.g. rowid-only reads).
    struct RowLoc {
        uint32_t touched_slot;
        uint32_t row_in_rg;
    };
    std::vector<uint32_t> row_rgs(row_ids.size());
    std::vector<uint32_t> row_in_rgs(row_ids.size());
    std::vector<uint32_t> touched_rgs;
    touched_rgs.reserve(row_ids.size());

    for (size_t i = 0; i < row_ids.size(); ++i) {
        const uint64_t rid = row_ids[i];
        if (rid >= total_rows() || rg_row_starts_.empty()) {
            err = "Tzdb point-lookup row_id " + std::to_string(rid) +
                  " out of range (total_rows=" + std::to_string(total_rows()) + ")";
            return false;
        }
        std::vector<uint64_t>::const_iterator it =
            std::upper_bound(rg_row_starts_.begin(), rg_row_starts_.end(), rid);
        if (it == rg_row_starts_.begin()) {
            err = "Tzdb point-lookup row_id preceded first row-group";
            return false;
        }
        const uint32_t rg = static_cast<uint32_t>((it - rg_row_starts_.begin()) - 1);
        const uint64_t in_rg = rid - rg_row_starts_[rg];
        if (in_rg >= rg_row_counts_[rg]) {
            err = "Tzdb point-lookup row_id fell outside row-group span";
            return false;
        }
        row_rgs[i] = rg;
        row_in_rgs[i] = static_cast<uint32_t>(in_rg);
        touched_rgs.push_back(rg);
    }

    if (unique_cols.empty()) {
        return true;
    }

    // Lazily pre-load chunk descriptors only for the requested physical columns (in parallel
    // across <= 8 bounded point-read threads for wide projections) before launching worker tasks.
    {
        std::vector<uint32_t> unloaded_cols;
        unloaded_cols.reserve(unique_cols.size());
        for (size_t i = 0u; i < unique_cols.size(); ++i) {
            const uint32_t c = unique_cols[i];
            if (col_chunks_loaded_[c].load(std::memory_order_acquire) == 0u) {
                unloaded_cols.push_back(c);
            }
        }
        if (unloaded_cols.size() < 4u) {
            for (size_t i = 0u; i < unloaded_cols.size(); ++i) {
                if (!EnsureColumnChunksLoaded(unloaded_cols[i], err)) {
                    return false;
                }
            }
        } else {
            std::atomic<bool> load_failed(false);
            std::mutex load_err_mu;
            std::string load_first_err;
            TzdbPointReadPool().ParallelFor(unloaded_cols.size(), [&](size_t idx) {
                if (load_failed.load(std::memory_order_acquire)) return;
                std::string lerr;
                if (!EnsureColumnChunksLoaded(unloaded_cols[idx], lerr)) {
                    if (!load_failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(load_err_mu);
                        load_first_err = lerr;
                    }
                }
            });
            if (load_failed.load(std::memory_order_acquire)) {
                err = load_first_err;
                return false;
            }
        }
    }

    std::sort(touched_rgs.begin(), touched_rgs.end());
    touched_rgs.erase(std::unique(touched_rgs.begin(), touched_rgs.end()), touched_rgs.end());

    const size_t n_touched = touched_rgs.size();
    std::vector<RowLoc> locs(row_ids.size());
    std::vector<uint32_t> rg_hit_counts(n_touched, 0u);
    for (size_t i = 0; i < row_ids.size(); ++i) {
        std::vector<uint32_t>::const_iterator it =
            std::lower_bound(touched_rgs.begin(), touched_rgs.end(), row_rgs[i]);
        const uint32_t slot = static_cast<uint32_t>(it - touched_rgs.begin());
        locs[i].touched_slot = slot;
        locs[i].row_in_rg = row_in_rgs[i];
        ++rg_hit_counts[slot];
    }

    const size_t n_ucols = unique_cols.size();
    gathered_out.resize(n_ucols);
    const uint32_t out_vwords = (static_cast<uint32_t>(row_ids.size()) + 63u) / 64u;

    // Single-lock fast cache-hit pre-pass (immutable during parallel execution -> 100% race-free).
    // Hot full-chunk hits resolve with zero disk I/O and zero decompression; large multi-block
    // misses use lock-free selective micro-block reading via sharded PointBlockCache, skipping
    // 90-95% of outer Zstd decompression & I/O on wide columns.
    const size_t total_chunk_tasks = n_ucols * n_touched;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> cached_inner_chunks(total_chunk_tasks);
    {
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        if (!point_cache_map_.empty()) {
            for (size_t uc = 0u; uc < n_ucols; ++uc) {
                const uint32_t cidx = unique_cols[uc];
                const uint64_t col_hi = static_cast<uint64_t>(cidx) << 32u;
                const size_t row_base = uc * n_touched;
                for (size_t t = 0u; t < n_touched; ++t) {
                    const uint64_t key = col_hi | static_cast<uint64_t>(touched_rgs[t]);
                    auto it = point_cache_map_.find(key);
                    if (it != point_cache_map_.end()) {
                        point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_,
                                                it->second);
                        cached_inner_chunks[row_base + t] = it->second->inner_bytes;
                    }
                }
            }
        }
    }

    // LPT column ordering by descending total compressed bytes across touched RGs so the
    // heaviest wide columns start first on dedicated threads (eliminates straggler skew).
    std::vector<size_t> col_order(n_ucols);
    std::vector<uint64_t> col_work(n_ucols, 0ULL);
    for (size_t uc = 0u; uc < n_ucols; ++uc) {
        col_order[uc] = uc;
        const uint32_t cidx = unique_cols[uc];
        uint64_t w = 0ULL;
        const size_t row_base = uc * n_touched;
        for (size_t t = 0u; t < n_touched; ++t) {
            if (!cached_inner_chunks[row_base + t]) {
                w += static_cast<uint64_t>(chunk(cidx, touched_rgs[t]).compressed_bytes);
            }
        }
        col_work[uc] = w;
    }
    if (n_ucols >= 2u) {
        std::sort(col_order.begin(), col_order.end(), [&](size_t a, size_t b) {
            if (col_work[a] != col_work[b]) return col_work[a] > col_work[b];
            return a < b;
        });
    }

    // Immutable O(1) lookup for base columns already hit in `cached_inner_chunks`.
    std::vector<int32_t> col_to_uc(num_cols(), -1);
    for (size_t uc = 0u; uc < n_ucols; ++uc) {
        col_to_uc[unique_cols[uc]] = static_cast<int32_t>(uc);
    }

    struct NewFullCacheItem {
        uint64_t key;
        std::shared_ptr<const std::vector<uint8_t>> inner;
    };
    std::vector<std::vector<NewFullCacheItem>> per_col_new_cache(n_ucols);

    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;

    auto record_error = [&](const std::string &msg) {
        if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = msg;
        }
    };

    auto load_full_chunk_lockfree = [&](uint32_t cidx, uint32_t rg, std::string &lerr)
        -> std::shared_ptr<const std::vector<uint8_t>> {
        const TzdbChunkDesc &cd = chunk(cidx, rg);
        auto inner = std::make_shared<std::vector<uint8_t>>();
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.uncompressed_bytes == 0u ||
            cd.compressed_bytes == 0u) {
            return inner;
        }
        if (fd_buffered_ >= 0) {
            if (cd.file_offset > file_size_ ||
                static_cast<uint64_t>(cd.compressed_bytes) > file_size_ - cd.file_offset) {
                lerr = "tzdb chunk file offset out of bounds";
                return nullptr;
            }
            if (cd.outer_codec == TENZZA_CODEC_NONE) {
                inner->resize(cd.compressed_bytes);
                if (!PreadAll(fd_buffered_, inner->data(), static_cast<size_t>(cd.compressed_bytes),
                              cd.file_offset, lerr)) {
                    return nullptr;
                }
                return inner;
            }
            RawPodBuf<uint8_t> &comp_buf = GetThreadLocalZstdCtx().point_comp_scratch;
            comp_buf.resize_uninit(static_cast<size_t>(cd.compressed_bytes));
            if (!PreadAll(fd_buffered_, comp_buf.data(), static_cast<size_t>(cd.compressed_bytes),
                          cd.file_offset, lerr)) {
                return nullptr;
            }
            inner->resize(cd.uncompressed_bytes);
            if (!DecompressTzdbOuterCpu(cd.outer_codec, comp_buf.data(), cd.compressed_bytes,
                                        inner->data(), cd.uncompressed_bytes, lerr,
                                        /*allow_parallel_blocks=*/false)) {
                return nullptr;
            }
            return inner;
        }
        std::vector<uint8_t> comp_vec;
        std::vector<uint64_t> comp_offs;
        if (!ReadColumnChunks(cidx, &rg, 1u, comp_vec, comp_offs, lerr,
                              /*prefer_direct=*/false)) {
            return nullptr;
        }
        const uint8_t *src = comp_vec.data() + comp_offs[0];
        if (cd.outer_codec == TENZZA_CODEC_NONE) {
            inner->assign(src, src + cd.compressed_bytes);
        } else {
            inner->resize(cd.uncompressed_bytes);
            if (!DecompressTzdbOuterCpu(cd.outer_codec, src, cd.compressed_bytes, inner->data(),
                                        cd.uncompressed_bytes, lerr,
                                        /*allow_parallel_blocks=*/false)) {
                return nullptr;
            }
        }
        return inner;
    };

    auto resolve_ref_inner = [&](uint32_t ref_col_idx, uint32_t ts,
                                 std::vector<std::shared_ptr<const std::vector<uint8_t>>> &local_ref)
        -> std::shared_ptr<const std::vector<uint8_t>> {
        const int32_t ruc = col_to_uc[ref_col_idx];
        if (ruc >= 0) {
            const auto &hit = cached_inner_chunks[static_cast<size_t>(ruc) * n_touched + ts];
            if (hit) return hit;
        }
        if (local_ref.empty()) {
            local_ref.resize(n_touched);
        }
        if (!local_ref[ts]) {
            std::string ref_err;
            local_ref[ts] = GetOrLoadInnerChunkCached(ref_col_idx, touched_rgs[ts], ref_err);
        }
        return local_ref[ts];
    };

    auto is_block_selective_eligible = [&](const TzdbChunkDesc &cd, uint32_t hits) -> bool {
        if (fd_buffered_ < 0 || cd.outer_codec == TENZZA_CODEC_NONE ||
            cd.uncompressed_bytes <= 131072u || hits > 16u) {
            return false;
        }
        return cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
               cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
               cd.inner_codec == TZDB_INNER_VARCHAR_RAW ||
               cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
               cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK ||
               cd.inner_codec == TZDB_INNER_RAW_FIXED || cd.inner_codec == TZDB_INNER_CONSTANT ||
               cd.inner_codec == TZDB_INNER_BYTE_SPLIT ||
               cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
               cd.inner_codec == TZDB_INNER_FOR_BP || cd.inner_codec == TZDB_INNER_DICT_BP;
    };

    auto fetch_col_fn = [&](size_t uc) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t col_idx = unique_cols[uc];
        const TzdbColSchema &sc = col_schemas_[col_idx];
        GatheredPointCol &gc = gathered_out[uc];
        gc.is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
        gc.valid_bits.assign(out_vwords, 0ULL);

        std::string lerr;
        const std::shared_ptr<const std::vector<uint8_t>> *pre_chunks =
            cached_inner_chunks.data() + uc * n_touched;
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> local_full(n_touched);
        std::vector<std::unique_ptr<PointOuterBlockReader>> local_br;
        std::vector<uint8_t> br_tried;
        std::vector<NewFullCacheItem> &new_cache = per_col_new_cache[uc];

        auto get_or_init_br = [&](uint32_t ts, const TzdbChunkDesc &cd,
                                  bool &io_failed) -> PointOuterBlockReader * {
            io_failed = false;
            if (local_br.empty()) {
                local_br.resize(n_touched);
                br_tried.assign(n_touched, 0u);
            }
            if (!br_tried[ts]) {
                br_tried[ts] = 1u;
                std::unique_ptr<PointOuterBlockReader> br(new PointOuterBlockReader());
                if (br->Init(fd_buffered_, file_size_, table_hash_, col_idx, touched_rgs[ts], cd,
                             lerr, io_failed)) {
                    local_br[ts] = std::move(br);
                }
            }
            return local_br[ts].get();
        };

        auto ensure_full_chunk = [&](uint32_t ts) -> const std::vector<uint8_t> * {
            if (pre_chunks[ts]) return pre_chunks[ts].get();
            if (!local_full[ts]) {
                auto loaded = load_full_chunk_lockfree(col_idx, touched_rgs[ts], lerr);
                if (!loaded) {
                    record_error(lerr);
                    return nullptr;
                }
                const uint64_t key = (static_cast<uint64_t>(col_idx) << 32u) |
                                     static_cast<uint64_t>(touched_rgs[ts]);
                new_cache.push_back(NewFullCacheItem{key, loaded});
                local_full[ts] = std::move(loaded);
            }
            return local_full[ts].get();
        };

        if (!gc.is_varchar) {
            const uint32_t eb = sc.type_width;
            gc.fixed_vals.assign(row_ids.size() * eb, 0u);
            std::vector<std::vector<uint8_t>> dec_vals;
            std::vector<std::vector<uint64_t>> dec_valids;
            std::vector<uint8_t> decoded_full;
            std::vector<std::shared_ptr<const std::vector<uint8_t>>> ref_inner_cache;
            for (size_t r = 0; r < row_ids.size(); ++r) {
                const uint32_t ts = locs[r].touched_slot;
                const uint32_t ir = locs[r].row_in_rg;
                const TzdbChunkDesc &cd = chunk(col_idx, touched_rgs[ts]);
                if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
                    continue;
                }
                if (decoded_full.empty() || !decoded_full[ts]) {
                    // Fast selective micro-block extraction on cache-missed large multi-block RGs.
                    if (!pre_chunks[ts] && !local_full[ts] &&
                        is_block_selective_eligible(cd, rg_hit_counts[ts])) {
                        bool io_failed = false;
                        PointOuterBlockReader *br = get_or_init_br(ts, cd, io_failed);
                        if (io_failed) {
                            record_error(lerr);
                            return;
                        }
                        if (br != nullptr) {
                            bool is_valid = false;
                            if (TryPointExtractFixedBlockWise(*br, cd, sc, ir,
                                                              gc.fixed_vals.data() + r * eb,
                                                              is_valid, lerr, io_failed)) {
                                if (is_valid) {
                                    gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                }
                                continue;
                            }
                            if (io_failed) {
                                record_error(lerr);
                                return;
                            }
                        }
                    }

                    const std::vector<uint8_t> *in_ptr = ensure_full_chunk(ts);
                    if (!in_ptr) return;
                    const auto &in_vec = *in_ptr;
                    bool allow_point = true;
                    if (cd.inner_codec == TZDB_INNER_RLE && rg_hit_counts[ts] > 16u) {
                        allow_point = false;
                    } else if (cd.inner_codec == TZDB_INNER_DELTA_FOR_BP &&
                               rg_hit_counts[ts] > 8u) {
                        allow_point = false;
                    } else if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT && rg_hit_counts[ts] > 8u &&
                               in_vec.size() >= sizeof(TzdbInnerByteSplitHeader)) {
                        TzdbInnerByteSplitHeader bsh;
                        std::memcpy(&bsh, in_vec.data(), sizeof(bsh));
                        if ((bsh.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
                            allow_point = false;
                        }
                    }
                    bool is_valid = false;
                    if (allow_point &&
                        TryPointExtractFixedInner(cd, sc, in_vec.empty() ? nullptr : in_vec.data(),
                                                  in_vec.size(), ir,
                                                  gc.fixed_vals.data() + r * eb, is_valid)) {
                        if (is_valid) {
                            gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                        }
                        continue;
                    }
                    // O(1) / zero-alloc point extraction for FIXED_REF_DELTA using cached inner
                    // chunks or selective micro-block reads on the base column.
                    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && rg_hit_counts[ts] <= 64u &&
                        (eb == 1u || eb == 2u || eb == 4u || eb == 8u)) {
                        const uint32_t vbytes = (cd.validity_mode == TZDB_VAL_BITMASK)
                                                    ? tzdb_valid_bitmask_bytes(cd.row_count)
                                                    : 0u;
                        if (in_vec.size() >= sizeof(TzdbInnerFixedRefDeltaHeader) + vbytes) {
                            bool row_valid = true;
                            if (vbytes > 0u) {
                                const uint64_t *vbits = reinterpret_cast<const uint64_t *>(
                                    in_vec.data() + (in_vec.size() - vbytes));
                                row_valid = BitValid(vbits, ir);
                            }
                            if (!row_valid) {
                                continue;
                            }
                            TzdbInnerFixedRefDeltaHeader hdr;
                            std::memcpy(&hdr, in_vec.data(), sizeof(hdr));
                            if (hdr.num_rows == cd.row_count && hdr.elem_bytes == eb &&
                                hdr.ref_col_idx < num_cols() && hdr.ref_col_idx != col_idx &&
                                col_schemas_[hdr.ref_col_idx].type_width == eb &&
                                sizeof(hdr) + hdr.residual_bytes + vbytes <= in_vec.size()) {
                                TzdbChunkDesc res_cd;
                                std::memset(&res_cd, 0, sizeof(res_cd));
                                res_cd.row_count = cd.row_count;
                                res_cd.inner_codec = hdr.residual_codec;
                                res_cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                                res_cd.validity_mode = hdr.residual_val_mode;
                                res_cd.compressed_bytes = hdr.residual_bytes;
                                res_cd.uncompressed_bytes = hdr.residual_bytes;
                                TzdbColSchema res_sc = sc;
                                if (eb == 1u) res_sc.logical_type = TZDB_TYPE_INT8;
                                else if (eb == 2u) res_sc.logical_type = TZDB_TYPE_INT16;
                                else if (eb == 4u) res_sc.logical_type = TZDB_TYPE_INT32;
                                else res_sc.logical_type = TZDB_TYPE_INT64;
                                uint8_t res_buf[8] = {0};
                                uint8_t base_buf[8] = {0};
                                bool res_valid = false;
                                bool base_valid = false;
                                bool got_base = false;
                                if (TryPointExtractFixedInner(res_cd, res_sc,
                                                              in_vec.data() + sizeof(hdr),
                                                              hdr.residual_bytes, ir, res_buf,
                                                              res_valid) &&
                                    res_valid) {
                                    std::string rload_err;
                                    if (EnsureColumnChunksLoaded(hdr.ref_col_idx, rload_err)) {
                                        const TzdbChunkDesc &ref_cd =
                                            chunk(hdr.ref_col_idx, touched_rgs[ts]);
                                        const int32_t ruc = col_to_uc[hdr.ref_col_idx];
                                        const bool ref_in_full_cache =
                                            (ruc >= 0 &&
                                             cached_inner_chunks[static_cast<size_t>(ruc) *
                                                                     n_touched +
                                                                 ts] != nullptr);
                                        if (!ref_in_full_cache &&
                                            is_block_selective_eligible(ref_cd,
                                                                        rg_hit_counts[ts])) {
                                            PointOuterBlockReader ref_br;
                                            bool ref_io_fail = false;
                                            if (ref_br.Init(fd_buffered_, file_size_, table_hash_,
                                                            hdr.ref_col_idx, touched_rgs[ts],
                                                            ref_cd, rload_err, ref_io_fail) &&
                                                TryPointExtractFixedBlockWise(
                                                    ref_br, ref_cd, col_schemas_[hdr.ref_col_idx],
                                                    ir, base_buf, base_valid, rload_err,
                                                    ref_io_fail)) {
                                                got_base = true;
                                            }
                                        }
                                        if (!got_base) {
                                            auto ref_ptr = resolve_ref_inner(hdr.ref_col_idx, ts,
                                                                             ref_inner_cache);
                                            if (ref_ptr) {
                                                const auto &ref_vec = *ref_ptr;
                                                if (TryPointExtractFixedInner(
                                                        ref_cd, col_schemas_[hdr.ref_col_idx],
                                                        ref_vec.empty() ? nullptr : ref_vec.data(),
                                                        ref_vec.size(), ir, base_buf, base_valid)) {
                                                    got_base = true;
                                                }
                                            }
                                        }
                                    }
                                    if (got_base && base_valid) {
                                        if (eb == 1u) {
                                            const uint8_t v =
                                                static_cast<uint8_t>(base_buf[0] + res_buf[0]);
                                            gc.fixed_vals[r] = v;
                                        } else if (eb == 2u) {
                                            uint16_t bv = 0u, rv = 0u;
                                            std::memcpy(&bv, base_buf, 2u);
                                            std::memcpy(&rv, res_buf, 2u);
                                            const uint16_t v = static_cast<uint16_t>(bv + rv);
                                            std::memcpy(gc.fixed_vals.data() + r * 2u, &v, 2u);
                                        } else if (eb == 4u) {
                                            uint32_t bv = 0u, rv = 0u;
                                            std::memcpy(&bv, base_buf, 4u);
                                            std::memcpy(&rv, res_buf, 4u);
                                            const uint32_t v = bv + rv;
                                            std::memcpy(gc.fixed_vals.data() + r * 4u, &v, 4u);
                                        } else {
                                            uint64_t bv = 0ULL, rv = 0ULL;
                                            std::memcpy(&bv, base_buf, 8u);
                                            std::memcpy(&rv, res_buf, 8u);
                                            const uint64_t v = bv + rv;
                                            std::memcpy(gc.fixed_vals.data() + r * 8u, &v, 8u);
                                        }
                                        gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if (decoded_full.empty()) {
                        dec_vals.resize(n_touched);
                        dec_valids.resize(n_touched);
                        decoded_full.assign(n_touched, 0u);
                    }
                    dec_vals[ts].resize(static_cast<size_t>(cd.row_count) * eb);
                    dec_valids[ts].resize((cd.row_count + 63u) / 64u, 0ULL);
                    bool ok = false;
                    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
                        ok = DecodeFixedRgCpu(
                            col_idx, touched_rgs[ts], dec_vals[ts].data(),
                            dec_valids[ts].empty() ? nullptr : dec_valids[ts].data(), lerr,
                            /*prefer_direct=*/false, /*allow_parallel_blocks=*/false);
                    } else {
                        TzdbChunkDesc cd_none = cd;
                        cd_none.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                        cd_none.compressed_bytes = static_cast<uint32_t>(in_vec.size());
                        ok = DecodeTzdbFixedChunkCpu(
                            cd_none, sc, in_vec.empty() ? nullptr : in_vec.data(),
                            dec_vals[ts].data(),
                            dec_valids[ts].empty() ? nullptr : dec_valids[ts].data(), lerr,
                            /*allow_parallel_blocks=*/false);
                    }
                    if (!ok) {
                        record_error(lerr);
                        return;
                    }
                    decoded_full[ts] = 1u;
                }
                if (BitValid(dec_valids[ts].data(), ir)) {
                    gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                    std::memcpy(gc.fixed_vals.data() + r * eb,
                                dec_vals[ts].data() + static_cast<size_t>(ir) * eb, eb);
                }
            }
        } else {
            std::vector<std::vector<uint32_t>> dec_offs;
            std::vector<std::vector<uint8_t>> dec_bytes;
            std::vector<std::vector<uint64_t>> dec_valids;
            std::vector<uint8_t> decoded_full;
            std::vector<std::shared_ptr<const std::vector<uint8_t>>> ref_inner_cache;
            std::vector<std::vector<uint32_t>> sub_dict_ends;
            std::string fc_scratch;
            std::vector<uint8_t> blk_str_scratch;
            gc.str_offs.resize(row_ids.size() + 1u, 0u);
            for (size_t r = 0; r < row_ids.size(); ++r) {
                const uint32_t ts = locs[r].touched_slot;
                const uint32_t ir = locs[r].row_in_rg;
                const TzdbChunkDesc &cd = chunk(col_idx, touched_rgs[ts]);
                if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
                    gc.str_offs[r + 1u] = static_cast<uint32_t>(gc.str_bytes.size());
                    continue;
                }
                if (decoded_full.empty() || !decoded_full[ts]) {
                    // Fast selective micro-block extraction on cache-missed large VARCHAR RGs:
                    // reads & decompresses ONLY the touched code/ends/dict micro-blocks!
                    if (!pre_chunks[ts] && !local_full[ts] &&
                        is_block_selective_eligible(cd, rg_hit_counts[ts])) {
                        bool io_failed = false;
                        PointOuterBlockReader *br = get_or_init_br(ts, cd, io_failed);
                        if (io_failed) {
                            record_error(lerr);
                            return;
                        }
                        if (br != nullptr) {
                            if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                                // Fast Block-0 selector probe: skips 100% of exception payload
                                // when the hit row is NULL (0), matches base col (1), or empty (2).
                                TzdbInnerVarcharRefMaskHeader hdr;
                                if (br->uncompressed_bytes() >= sizeof(hdr) &&
                                    br->ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                                                  reinterpret_cast<uint8_t *>(&hdr), lerr,
                                                  io_failed)) {
                                    const uint32_t sel_padded =
                                        tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
                                    if (hdr.num_rows == cd.row_count &&
                                        hdr.ref_col_idx < num_cols() &&
                                        hdr.ref_col_idx != col_idx &&
                                        col_schemas_[hdr.ref_col_idx].logical_type ==
                                            TZDB_TYPE_VARCHAR &&
                                        sizeof(hdr) + sel_padded + hdr.exc_inner_bytes <=
                                            br->uncompressed_bytes()) {
                                        uint8_t sel_byte = 0u;
                                        if (br->ReadByte(static_cast<uint32_t>(sizeof(hdr)) +
                                                             (ir >> 2u),
                                                         sel_byte, lerr, io_failed)) {
                                            const uint8_t code =
                                                (sel_byte >> ((ir & 3u) * 2u)) & 3u;
                                            if (code == 0u) {
                                                gc.str_offs[r + 1u] =
                                                    static_cast<uint32_t>(gc.str_bytes.size());
                                                continue;
                                            }
                                            if (code == 2u) {
                                                gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                                gc.str_offs[r + 1u] =
                                                    static_cast<uint32_t>(gc.str_bytes.size());
                                                continue;
                                            }
                                            if (code == 1u) {
                                                std::string rload_err;
                                                bool got_ref = false;
                                                bool ref_valid = false;
                                                const uint8_t *ref_p = nullptr;
                                                uint32_t ref_len = 0u;
                                                if (EnsureColumnChunksLoaded(hdr.ref_col_idx,
                                                                             rload_err)) {
                                                    const TzdbChunkDesc &ref_cd =
                                                        chunk(hdr.ref_col_idx, touched_rgs[ts]);
                                                    const int32_t ruc = col_to_uc[hdr.ref_col_idx];
                                                    const bool ref_in_full_cache =
                                                        (ruc >= 0 &&
                                                         cached_inner_chunks
                                                                 [static_cast<size_t>(ruc) *
                                                                      n_touched +
                                                                  ts] != nullptr);
                                                    if (!ref_in_full_cache &&
                                                        is_block_selective_eligible(
                                                            ref_cd, rg_hit_counts[ts])) {
                                                        PointOuterBlockReader ref_br;
                                                        bool ref_io_fail = false;
                                                        if (ref_br.Init(fd_buffered_, file_size_,
                                                                        table_hash_,
                                                                        hdr.ref_col_idx,
                                                                        touched_rgs[ts], ref_cd,
                                                                        rload_err, ref_io_fail) &&
                                                            TryPointExtractVarcharBlockWise(
                                                                ref_br, ref_cd, ir, blk_str_scratch,
                                                                ref_len, ref_valid, rload_err,
                                                                ref_io_fail)) {
                                                            got_ref = true;
                                                            ref_p = (ref_len > 0u)
                                                                        ? blk_str_scratch.data()
                                                                        : nullptr;
                                                        }
                                                    }
                                                    if (!got_ref) {
                                                        auto ref_ptr = resolve_ref_inner(
                                                            hdr.ref_col_idx, ts, ref_inner_cache);
                                                        if (ref_ptr) {
                                                            const auto &ref_vec = *ref_ptr;
                                                            if (TryPointExtractVarcharInner(
                                                                    ref_cd,
                                                                    ref_vec.empty()
                                                                        ? nullptr
                                                                        : ref_vec.data(),
                                                                    ref_vec.size(), ir, ref_p,
                                                                    ref_len, ref_valid,
                                                                    fc_scratch)) {
                                                                got_ref = true;
                                                            }
                                                        }
                                                    }
                                                }
                                                if (got_ref) {
                                                    if (ref_valid) {
                                                        if (static_cast<uint64_t>(
                                                                gc.str_bytes.size()) +
                                                                static_cast<uint64_t>(ref_len) >
                                                            0xFFFFFFFFULL) {
                                                            record_error(
                                                                "Tzdb point-lookup VARCHAR "
                                                                "payload exceeded 4 GiB");
                                                            return;
                                                        }
                                                        gc.valid_bits[r >> 6u] |=
                                                            (1ULL << (r & 63u));
                                                        if (ref_len > 0u) {
                                                            gc.str_bytes.insert(gc.str_bytes.end(),
                                                                                ref_p,
                                                                                ref_p + ref_len);
                                                        }
                                                    }
                                                    gc.str_offs[r + 1u] =
                                                        static_cast<uint32_t>(gc.str_bytes.size());
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                if (io_failed) {
                                    record_error(lerr);
                                    return;
                                }
                            } else {
                                uint32_t slen = 0u;
                                bool is_valid = false;
                                if (TryPointExtractVarcharBlockWise(*br, cd, ir, blk_str_scratch,
                                                                    slen, is_valid, lerr,
                                                                    io_failed)) {
                                    if (is_valid) {
                                        if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                                static_cast<uint64_t>(slen) >
                                            0xFFFFFFFFULL) {
                                            record_error(
                                                "Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                                            return;
                                        }
                                        gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                        if (slen > 0u) {
                                            gc.str_bytes.insert(gc.str_bytes.end(),
                                                                blk_str_scratch.data(),
                                                                blk_str_scratch.data() + slen);
                                        }
                                    }
                                    gc.str_offs[r + 1u] =
                                        static_cast<uint32_t>(gc.str_bytes.size());
                                    continue;
                                }
                                if (io_failed) {
                                    record_error(lerr);
                                    return;
                                }
                            }
                        }
                    }

                    const std::vector<uint8_t> *in_ptr = ensure_full_chunk(ts);
                    if (!in_ptr) return;
                    const auto &in_vec = *in_ptr;
                    // O(dict_entries) one-time prefix-sum per touched RG for ends_mode == 1
                    // (16-bit lengths) so multi-hit point reads stay O(1)/row without decoding
                    // all 122,880 rows in the chunk.
                    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
                        rg_hit_counts[ts] > 2u &&
                        in_vec.size() >= sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
                        TzdbInnerVarcharDictSubstreamHeader sh;
                        std::memcpy(&sh, in_vec.data(), sizeof(sh));
                        if (sh.ends_mode == 1u && sh.num_rows == cd.row_count &&
                            sh.dict_entries > 0u && sh.code_bytes >= 1u && sh.code_bytes <= 3u) {
                            const size_t off_ends = sizeof(sh);
                            const uint32_t exp_ends_bytes = sh.dict_entries * 2u;
                            const size_t off_bytes =
                                off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
                            const size_t off_codes =
                                off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
                            const uint64_t codes_bytes =
                                static_cast<uint64_t>(sh.code_bytes) * cd.row_count;
                            if (sh.ends_bytes == exp_ends_bytes &&
                                off_codes + codes_bytes <= in_vec.size()) {
                                if (sub_dict_ends.empty()) {
                                    sub_dict_ends.resize(n_touched);
                                }
                                std::vector<uint32_t> &ends_vec = sub_dict_ends[ts];
                                bool ends_ok = !ends_vec.empty();
                                if (!ends_ok) {
                                    ends_vec.resize(sh.dict_entries);
                                    const uint8_t *ep = in_vec.data() + off_ends;
                                    uint32_t acc = 0u;
                                    ends_ok = true;
                                    for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                                        const uint32_t ln = static_cast<uint32_t>(
                                            ReadU16Le(ep + static_cast<size_t>(e) * 2u));
                                        if (ln > sh.total_dict_bytes - acc) {
                                            ends_ok = false;
                                            ends_vec.clear();
                                            break;
                                        }
                                        acc += ln;
                                        ends_vec[e] = acc;
                                    }
                                }
                                if (ends_ok) {
                                    const uint8_t *cp = in_vec.data() + off_codes;
                                    uint32_t code = static_cast<uint32_t>(cp[ir]);
                                    if (sh.code_bytes >= 2u) {
                                        code |= static_cast<uint32_t>(
                                                    cp[static_cast<size_t>(cd.row_count) + ir])
                                                << 8u;
                                    }
                                    if (sh.code_bytes >= 3u) {
                                        code |= static_cast<uint32_t>(
                                                    cp[static_cast<size_t>(cd.row_count) * 2u + ir])
                                                << 16u;
                                    }
                                    if (code < sh.dict_entries) {
                                        if (code > 0u) {
                                            const uint32_t e0 = ends_vec[code - 1u];
                                            const uint32_t e1 = ends_vec[code];
                                            const uint32_t slen = e1 - e0;
                                            if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                                    static_cast<uint64_t>(slen) >
                                                0xFFFFFFFFULL) {
                                                record_error(
                                                    "Tzdb point-lookup VARCHAR payload exceeded "
                                                    "4 GiB");
                                                return;
                                            }
                                            gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                            if (slen > 0u) {
                                                const uint8_t *db = in_vec.data() + off_bytes;
                                                const uint8_t *sp_fast =
                                                    (sh.bytes_backwards != 0u)
                                                        ? (db + (sh.total_dict_bytes - e1))
                                                        : (db + e0);
                                                gc.str_bytes.insert(gc.str_bytes.end(), sp_fast,
                                                                    sp_fast + slen);
                                            }
                                        }
                                        gc.str_offs[r + 1u] =
                                            static_cast<uint32_t>(gc.str_bytes.size());
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    const uint8_t *sp = nullptr;
                    uint32_t slen = 0u;
                    bool is_valid = false;
                    if (TryPointExtractVarcharInner(cd, in_vec.empty() ? nullptr : in_vec.data(),
                                                    in_vec.size(), ir, sp, slen, is_valid,
                                                    fc_scratch)) {
                        if (is_valid) {
                            if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                    static_cast<uint64_t>(slen) >
                                0xFFFFFFFFULL) {
                                record_error("Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                                return;
                            }
                            gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                            if (slen > 0u) {
                                gc.str_bytes.insert(gc.str_bytes.end(), sp, sp + slen);
                            }
                        }
                        gc.str_offs[r + 1u] = static_cast<uint32_t>(gc.str_bytes.size());
                        continue;
                    }
                    // O(1) point extraction for VARCHAR_REF_MASK using cached inner chunks or
                    // selective block reads on the base column.
                    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK && rg_hit_counts[ts] <= 64u) {
                        if (in_vec.size() >= sizeof(TzdbInnerVarcharRefMaskHeader)) {
                            TzdbInnerVarcharRefMaskHeader hdr;
                            std::memcpy(&hdr, in_vec.data(), sizeof(hdr));
                            const uint32_t sel_padded =
                                tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
                            if (hdr.num_rows == cd.row_count && hdr.ref_col_idx < num_cols() &&
                                hdr.ref_col_idx != col_idx &&
                                col_schemas_[hdr.ref_col_idx].logical_type == TZDB_TYPE_VARCHAR &&
                                sizeof(hdr) + sel_padded + hdr.exc_inner_bytes <= in_vec.size()) {
                                const uint8_t *sel = in_vec.data() + sizeof(hdr);
                                const uint8_t code = (sel[ir >> 2u] >> ((ir & 3u) * 2u)) & 3u;
                                bool rm_handled = false;
                                bool rm_valid = false;
                                const uint8_t *rm_ptr = nullptr;
                                uint32_t rm_len = 0u;
                                if (code == 0u) {
                                    rm_handled = true;
                                    rm_valid = false;
                                } else if (code == 2u) {
                                    rm_handled = true;
                                    rm_valid = true;
                                } else if (code == 1u) {
                                    std::string rload_err;
                                    if (EnsureColumnChunksLoaded(hdr.ref_col_idx, rload_err)) {
                                        const TzdbChunkDesc &ref_cd =
                                            chunk(hdr.ref_col_idx, touched_rgs[ts]);
                                        const int32_t ruc = col_to_uc[hdr.ref_col_idx];
                                        const bool ref_in_full_cache =
                                            (ruc >= 0 &&
                                             cached_inner_chunks[static_cast<size_t>(ruc) *
                                                                     n_touched +
                                                                 ts] != nullptr);
                                        if (!ref_in_full_cache &&
                                            is_block_selective_eligible(ref_cd,
                                                                        rg_hit_counts[ts])) {
                                            PointOuterBlockReader ref_br;
                                            bool ref_io_fail = false;
                                            if (ref_br.Init(fd_buffered_, file_size_, table_hash_,
                                                            hdr.ref_col_idx, touched_rgs[ts],
                                                            ref_cd, rload_err, ref_io_fail) &&
                                                TryPointExtractVarcharBlockWise(
                                                    ref_br, ref_cd, ir, blk_str_scratch, rm_len,
                                                    rm_valid, rload_err, ref_io_fail)) {
                                                rm_handled = true;
                                                rm_ptr =
                                                    (rm_len > 0u) ? blk_str_scratch.data() : nullptr;
                                            }
                                        }
                                        if (!rm_handled) {
                                            auto ref_ptr = resolve_ref_inner(hdr.ref_col_idx, ts,
                                                                             ref_inner_cache);
                                            if (ref_ptr) {
                                                const auto &ref_vec = *ref_ptr;
                                                if (TryPointExtractVarcharInner(
                                                        ref_cd,
                                                        ref_vec.empty() ? nullptr : ref_vec.data(),
                                                        ref_vec.size(), ir, rm_ptr, rm_len,
                                                        rm_valid, fc_scratch)) {
                                                    rm_handled = true;
                                                }
                                            }
                                        }
                                    }
                                } else if (code == 3u && hdr.num_exceptions > 0u) {
                                    const uint32_t exc_idx = CountRefMaskExceptionsBefore(sel, ir);
                                    if (exc_idx < hdr.num_exceptions) {
                                        TzdbChunkDesc exc_cd;
                                        std::memset(&exc_cd, 0, sizeof(exc_cd));
                                        exc_cd.row_count = hdr.num_exceptions;
                                        exc_cd.inner_codec = hdr.exc_inner_codec;
                                        exc_cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                                        exc_cd.validity_mode = hdr.exc_val_mode;
                                        exc_cd.compressed_bytes = hdr.exc_inner_bytes;
                                        exc_cd.uncompressed_bytes = hdr.exc_inner_bytes;
                                        bool exc_valid = false;
                                        if (TryPointExtractVarcharInner(
                                                exc_cd, in_vec.data() + sizeof(hdr) + sel_padded,
                                                hdr.exc_inner_bytes, exc_idx, rm_ptr, rm_len,
                                                exc_valid, fc_scratch)) {
                                            rm_handled = true;
                                            rm_valid = true;
                                        }
                                    }
                                }
                                if (rm_handled) {
                                    if (rm_valid) {
                                        if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                                static_cast<uint64_t>(rm_len) >
                                            0xFFFFFFFFULL) {
                                            record_error(
                                                "Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                                            return;
                                        }
                                        gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                        if (rm_len > 0u) {
                                            gc.str_bytes.insert(gc.str_bytes.end(), rm_ptr,
                                                                rm_ptr + rm_len);
                                        }
                                    }
                                    gc.str_offs[r + 1u] =
                                        static_cast<uint32_t>(gc.str_bytes.size());
                                    continue;
                                }
                            }
                        }
                    }
                    if (decoded_full.empty()) {
                        dec_offs.resize(n_touched);
                        dec_bytes.resize(n_touched);
                        dec_valids.resize(n_touched);
                        decoded_full.assign(n_touched, 0u);
                    }
                    bool ok = false;
                    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                        ok = DecodeVarcharRgCpu(col_idx, touched_rgs[ts], dec_offs[ts],
                                                dec_bytes[ts], dec_valids[ts], lerr,
                                                /*prefer_direct=*/false,
                                                /*allow_parallel_blocks=*/false);
                    } else {
                        TzdbChunkDesc cd_none = cd;
                        cd_none.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                        cd_none.compressed_bytes = static_cast<uint32_t>(in_vec.size());
                        ok = DecodeTzdbVarcharChunkCpu(cd_none,
                                                       in_vec.empty() ? nullptr : in_vec.data(),
                                                       dec_offs[ts], dec_bytes[ts], dec_valids[ts],
                                                       lerr, /*allow_parallel_blocks=*/false);
                    }
                    if (!ok) {
                        record_error(lerr);
                        return;
                    }
                    decoded_full[ts] = 1u;
                }
                if (BitValid(dec_valids[ts].data(), ir)) {
                    const uint32_t b0 = dec_offs[ts][ir];
                    const uint32_t b1 = dec_offs[ts][ir + 1u];
                    const uint32_t slen = (b1 >= b0) ? (b1 - b0) : 0u;
                    if (static_cast<uint64_t>(gc.str_bytes.size()) + static_cast<uint64_t>(slen) >
                        0xFFFFFFFFULL) {
                        record_error("Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                        return;
                    }
                    gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                    if (slen > 0u) {
                        gc.str_bytes.insert(gc.str_bytes.end(), dec_bytes[ts].data() + b0,
                                            dec_bytes[ts].data() + b1);
                    }
                }
                gc.str_offs[r + 1u] = static_cast<uint32_t>(gc.str_bytes.size());
            }
        }
    };

    // Dynamic LPT per-column parallel decode across strictly <= 8 concurrent threads
    // (calling thread + <= 7 persistent TzdbPointReadPool workers).
    if ((n_ucols >= 8u || (n_ucols >= 2u && (n_touched >= 4u || row_ids.size() >= 64u))) &&
        !row_ids.empty()) {
        TzdbPointReadPool().ParallelFor(n_ucols, [&](size_t slot) {
            if (failed.load(std::memory_order_acquire)) return;
            fetch_col_fn(col_order[slot]);
        });
    } else {
        for (size_t slot = 0u; slot < n_ucols && !failed.load(std::memory_order_acquire); ++slot) {
            fetch_col_fn(col_order[slot]);
        }
    }

    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }

    // Single bulk cache insertion under one lock for any full chunks loaded on miss.
    bool any_new_full = false;
    for (size_t uc = 0u; uc < n_ucols; ++uc) {
        if (!per_col_new_cache[uc].empty()) {
            any_new_full = true;
            break;
        }
    }
    if (any_new_full) {
        constexpr size_t kMaxPointCacheBytes = 512ULL << 20;
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        for (size_t uc = 0u; uc < n_ucols; ++uc) {
            const auto &items = per_col_new_cache[uc];
            for (size_t k = 0u; k < items.size(); ++k) {
                const auto &inner = items[k].inner;
                if (!inner) continue;
                const size_t entry_bytes = inner->size();
                if (entry_bytes > (kMaxPointCacheBytes >> 2u)) continue;
                const uint64_t key = items[k].key;
                auto it = point_cache_map_.find(key);
                if (it != point_cache_map_.end()) {
                    point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_, it->second);
                    continue;
                }
                while (point_cache_bytes_ + entry_bytes > kMaxPointCacheBytes &&
                       !point_cache_lru_.empty()) {
                    const auto &back = point_cache_lru_.back();
                    point_cache_bytes_ -= back.inner_bytes ? back.inner_bytes->size() : 0u;
                    point_cache_map_.erase(back.key);
                    point_cache_lru_.pop_back();
                }
                point_cache_lru_.push_front(PointChunkCacheEntry{key, inner});
                point_cache_map_[key] = point_cache_lru_.begin();
                point_cache_bytes_ += entry_bytes;
            }
        }
    }
    return true;
}

bool TzdbTableHandle::FetchRowsByIds64(const std::vector<uint64_t> &row_ids,
                                       const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                                       std::string &err) const {
    const size_t n_cols = col_ids.size();
    vector<LogicalType> out_types;
    out_types.reserve(n_cols);
    std::vector<uint32_t> unique_cols;
    unique_cols.reserve(n_cols);
    std::vector<size_t> out_to_ucol(n_cols, 0u);
    std::unordered_map<uint32_t, size_t> col_to_slot;
    col_to_slot.reserve(n_cols);
    for (size_t i = 0; i < n_cols; ++i) {
        if (col_ids[i] >= num_cols()) {
            err = "FetchRowsByIds column index out of range";
            return false;
        }
        out_types.push_back(duckdb_types_[col_ids[i]]);
        auto ins = col_to_slot.emplace(col_ids[i], unique_cols.size());
        if (ins.second) {
            unique_cols.push_back(col_ids[i]);
        }
        out_to_ucol[i] = ins.first->second;
    }

    const idx_t need_cap =
        std::max<idx_t>(static_cast<idx_t>(STANDARD_VECTOR_SIZE), static_cast<idx_t>(row_ids.size()));
    bool need_init = (out_chunk.ColumnCount() != n_cols);
    if (!need_init) {
        for (size_t i = 0; i < n_cols; ++i) {
            if (out_chunk.data[i].GetType() != out_types[i]) {
                need_init = true;
                break;
            }
        }
    }
    if (need_init || row_ids.size() > STANDARD_VECTOR_SIZE) {
        out_chunk.Initialize(Allocator::DefaultAllocator(), out_types, need_cap);
    } else {
        out_chunk.Reset();
    }

    if (row_ids.empty()) {
        out_chunk.SetCardinality(0);
        return true;
    }

    std::vector<GatheredPointCol> gathered;
    if (!GatherPointRowsForUniqueCols(unique_cols, row_ids, gathered, err)) {
        return false;
    }

    const idx_t out_cnt = static_cast<idx_t>(row_ids.size());
    for (size_t out_c = 0; out_c < n_cols; ++out_c) {
        const GatheredPointCol &gc = gathered[out_to_ucol[out_c]];
        if (!gc.is_varchar) {
            WriteTzdbFixedSliceToVector(col_schemas_[col_ids[out_c]], gc.fixed_vals.data(),
                                        gc.valid_bits.data(), 0u, out_cnt, out_chunk.data[out_c]);
        } else {
            WriteTzdbVarcharSliceToVector(gc.str_offs.data(), gc.str_bytes.data(),
                                          gc.valid_bits.data(), 0u, out_cnt, out_chunk.data[out_c]);
        }
    }
    out_chunk.SetCardinality(out_cnt);
    return true;
}

bool TzdbTableHandle::ReadRowsByRowIds(const std::vector<uint32_t> &col_indices,
                                       const std::vector<LogicalType> &col_types,
                                       const std::vector<uint64_t> &row_ids,
                                       ColumnDataCollection &out_collection,
                                       std::string &error_out) const {
    const size_t n_cols = col_indices.size();
    if (col_types.size() != n_cols) {
        error_out = "ReadRowsByRowIds column index/type count mismatch";
        return false;
    }
    const vector<LogicalType> &coll_types = out_collection.Types();
    if (coll_types.size() != n_cols) {
        error_out = "ReadRowsByRowIds output collection column count mismatch";
        return false;
    }
    for (size_t i = 0; i < n_cols; ++i) {
        if (coll_types[i] != col_types[i]) {
            error_out = "ReadRowsByRowIds output collection column type mismatch";
            return false;
        }
    }

    std::vector<uint32_t> unique_cols;
    unique_cols.reserve(n_cols);
    std::vector<size_t> out_to_ucol(n_cols, 0u);
    std::unordered_map<uint32_t, size_t> col_to_slot;
    col_to_slot.reserve(n_cols);

    for (size_t i = 0; i < n_cols; ++i) {
        const uint32_t cid = col_indices[i];
        if (cid == kRowIdColSentinel) {
            if (col_types[i].id() != LogicalTypeId::BIGINT &&
                col_types[i].id() != LogicalTypeId::UBIGINT) {
                error_out = "ReadRowsByRowIds rowid column requires BIGINT or UBIGINT type";
                return false;
            }
            continue;
        }
        if (cid == kEmptyColSentinel) {
            continue;
        }
        if (cid >= num_cols()) {
            error_out = "ReadRowsByRowIds column index out of range";
            return false;
        }
        if (col_types[i].InternalType() != duckdb_types_[cid].InternalType()) {
            error_out = "ReadRowsByRowIds column physical type mismatch";
            return false;
        }
        auto ins = col_to_slot.emplace(cid, unique_cols.size());
        if (ins.second) {
            unique_cols.push_back(cid);
        }
        out_to_ucol[i] = ins.first->second;
    }

    if (row_ids.empty()) {
        return true;
    }
    if (n_cols == 0u) {
        error_out = "ReadRowsByRowIds cannot emit rows for 0-column projection";
        return false;
    }

    std::vector<GatheredPointCol> gathered;
    if (!GatherPointRowsForUniqueCols(unique_cols, row_ids, gathered, error_out)) {
        return false;
    }

    const size_t total = row_ids.size();
    const idx_t chunk_cap = std::max<idx_t>(
        1u, std::min<idx_t>(static_cast<idx_t>(STANDARD_VECTOR_SIZE), static_cast<idx_t>(total)));
    vector<LogicalType> chunk_types(col_types.begin(), col_types.end());
    DataChunk chunk;
    chunk.Initialize(Allocator::DefaultAllocator(), chunk_types, chunk_cap);
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    for (size_t offset = 0u; offset < total; offset += static_cast<size_t>(chunk_cap)) {
        const idx_t cnt =
            static_cast<idx_t>(std::min<size_t>(static_cast<size_t>(chunk_cap), total - offset));
        chunk.Reset();
        for (size_t out_c = 0u; out_c < n_cols; ++out_c) {
            const uint32_t cid = col_indices[out_c];
            if (cid == kRowIdColSentinel) {
                Vector &vec = chunk.data[out_c];
                FlatVector::Validity(vec).Reset(chunk_cap);
                if (col_types[out_c].id() == LogicalTypeId::UBIGINT) {
                    uint64_t *dst = FlatVector::GetData<uint64_t>(vec);
                    for (idx_t r = 0; r < cnt; ++r) {
                        dst[r] = row_ids[offset + static_cast<size_t>(r)];
                    }
                } else {
                    int64_t *dst = FlatVector::GetData<int64_t>(vec);
                    for (idx_t r = 0; r < cnt; ++r) {
                        dst[r] = static_cast<int64_t>(row_ids[offset + static_cast<size_t>(r)]);
                    }
                }
            } else if (cid == kEmptyColSentinel) {
                Vector &vec = chunk.data[out_c];
                auto &val = FlatVector::Validity(vec);
                val.Reset(chunk_cap);
                for (idx_t r = 0; r < cnt; ++r) {
                    val.SetInvalid(r);
                }
            } else {
                const GatheredPointCol &gc = gathered[out_to_ucol[out_c]];
                if (!gc.is_varchar) {
                    WriteTzdbFixedSliceToVector(col_schemas_[cid], gc.fixed_vals.data(),
                                                gc.valid_bits.data(),
                                                static_cast<uint32_t>(offset), cnt,
                                                chunk.data[out_c]);
                } else {
                    WriteTzdbVarcharSliceToVector(gc.str_offs.data(), gc.str_bytes.data(),
                                                  gc.valid_bits.data(),
                                                  static_cast<uint32_t>(offset), cnt,
                                                  chunk.data[out_c]);
                }
            }
        }
        chunk.SetCardinality(cnt);
        out_collection.Append(append_state, chunk);
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
