// SPDX-License-Identifier: Apache-2.0
// Parallel outer-block wave decompressors, ref-column wave materialization, and GPU descriptors.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

namespace {

struct OuterBlockDecompTask {
    const uint8_t *src;
    uint32_t src_bytes;
    uint8_t *dst;
    uint32_t dst_bytes;
    uint8_t codec;
};

bool DecompressChunksParallelIntoBuffer(const TzdbTableHandle &handle, uint32_t col_idx,
                                        const uint32_t *rg_ids, uint32_t num_rgs,
                                        const uint8_t *comp_base,
                                        const std::vector<uint64_t> &comp_offs,
                                        bool gpu_supports_zstd, uint8_t *dst_buf, size_t dst_cap,
                                        std::vector<uint64_t> &out_offsets,
                                        std::vector<uint8_t> &out_outer_codecs,
                                        std::vector<uint32_t> &out_comp_bytes,
                                        size_t &out_bytes_written, std::string &err,
                                        bool dst_is_uncached_wc = true) {
    out_offsets.assign(num_rgs, 0ULL);
    out_outer_codecs.assign(num_rgs, static_cast<uint8_t>(TENZZA_CODEC_NONE));
    out_comp_bytes.assign(num_rgs, 0u);
    out_bytes_written = 0u;

    std::vector<OuterBlockDecompTask> tasks;
    tasks.reserve(static_cast<size_t>(num_rgs) * 4u);

    uint64_t cursor = 0ULL;
    uint64_t total_decomp_bytes = 0ULL;
    uint32_t min_task_bytes = UINT32_MAX;
    uint32_t max_task_bytes = 0u;
    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.uncompressed_bytes == 0u ||
            cd.compressed_bytes == 0u) {
            out_offsets[i] = 0ULL;
            out_outer_codecs[i] = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            out_comp_bytes[i] = 0u;
            continue;
        }
        cursor = tzdb_align_up_u64(cursor, 8u);
        const uint8_t *csrc = comp_base + comp_offs[i];

        if (cd.outer_codec == TENZZA_CODEC_ZSTD && !gpu_supports_zstd) {
            if (cursor + cd.uncompressed_bytes > dst_cap) {
                err = "pinned wave buffer capacity exceeded during parallel Zstd decode";
                return false;
            }
            if (cd.compressed_bytes < sizeof(TzdbOuterFrameHeader)) {
                err = "tzdb Zstd outer frame truncated";
                return false;
            }
            TzdbOuterFrameHeader fhdr;
            std::memcpy(&fhdr, csrc, sizeof(fhdr));
            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                fhdr.uncompressed_bytes != cd.uncompressed_bytes) {
                err = "tzdb Zstd outer frame header invalid";
                return false;
            }
            const uint64_t hdr_total =
                sizeof(TzdbOuterFrameHeader) +
                static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
            if (hdr_total > cd.compressed_bytes) {
                err = "tzdb Zstd outer block table truncated";
                return false;
            }
            const uint8_t *pay_base = csrc + hdr_total;
            const uint64_t pay_avail = static_cast<uint64_t>(cd.compressed_bytes) - hdr_total;
            uint32_t dst_rel = 0u;
            for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
                TzdbOuterBlockDesc bd;
                std::memcpy(&bd, csrc + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd),
                            sizeof(bd));
                if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                    static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                    bd.uncompressed_bytes > cd.uncompressed_bytes - dst_rel) {
                    err = "tzdb Zstd micro-block out of bounds";
                    return false;
                }
                OuterBlockDecompTask tk;
                tk.src = pay_base + bd.payload_offset;
                tk.src_bytes = bd.compressed_bytes;
                tk.dst = dst_buf + cursor + dst_rel;
                tk.dst_bytes = bd.uncompressed_bytes;
                tk.codec = bd.codec;
                tasks.push_back(tk);
                total_decomp_bytes += bd.uncompressed_bytes;
                if (bd.uncompressed_bytes < min_task_bytes) min_task_bytes = bd.uncompressed_bytes;
                if (bd.uncompressed_bytes > max_task_bytes) max_task_bytes = bd.uncompressed_bytes;
                dst_rel += bd.uncompressed_bytes;
            }
            if (dst_rel != cd.uncompressed_bytes) {
                err = "tzdb Zstd micro-block size sum mismatch";
                return false;
            }
            out_offsets[i] = cursor;
            out_outer_codecs[i] = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            out_comp_bytes[i] = cd.uncompressed_bytes;
            cursor += cd.uncompressed_bytes;
        } else {
            if (cursor + cd.compressed_bytes > dst_cap) {
                err = "pinned wave buffer capacity exceeded for passthrough chunk";
                return false;
            }
            OuterBlockDecompTask tk;
            tk.src = csrc;
            tk.src_bytes = cd.compressed_bytes;
            tk.dst = dst_buf + cursor;
            tk.dst_bytes = cd.compressed_bytes;
            tk.codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            tasks.push_back(tk);
            total_decomp_bytes += cd.compressed_bytes;
            if (cd.compressed_bytes < min_task_bytes) min_task_bytes = cd.compressed_bytes;
            if (cd.compressed_bytes > max_task_bytes) max_task_bytes = cd.compressed_bytes;
            out_offsets[i] = cursor;
            out_outer_codecs[i] = cd.outer_codec;
            out_comp_bytes[i] = cd.compressed_bytes;
            cursor += cd.compressed_bytes;
        }
    }

    if (!tasks.empty()) {
        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;

        auto run_one = [&](size_t idx) {
            if (failed.load(std::memory_order_acquire)) return;
            const OuterBlockDecompTask &tk = tasks[idx];
            if (tk.codec == TENZZA_CODEC_NONE) {
                if (tk.src_bytes != tk.dst_bytes) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "passthrough wave block length mismatch";
                    }
                    return;
                }
                if (tk.dst_bytes > 0u) {
                    std::memcpy(tk.dst, tk.src, tk.dst_bytes);
                }
                return;
            }
            if (!dst_is_uncached_wc) {
                // Destination is regular cacheable host RAM: decompress directly with zero memcpy!
                const int32_t rc = FallbackCpuBlockDecompress(static_cast<int32_t>(tk.codec),
                                                              tk.src, tk.src_bytes, tk.dst,
                                                              tk.dst_bytes);
                if (rc != TENZZA_CODEC_OK) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err =
                            "parallel Zstd wave decompress failed with status " + std::to_string(rc);
                    }
                }
                return;
            }
            // Decompress into L1/L2-cached thread_local buffer first so LZ77/Zstd match readbacks
            // NEVER hit uncached write-combining (hipHostMallocNonCoherent) pinned memory, then
            // perform a single sequential streaming memcpy into tk.dst!
            ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
            if (tl.decomp_cached_buf.size() < tk.dst_bytes) {
                tl.decomp_cached_buf.resize(std::max<size_t>(tk.dst_bytes, TZDB_MICROBLOCK_BYTES));
            }
            const int32_t rc = FallbackCpuBlockDecompress(static_cast<int32_t>(tk.codec), tk.src,
                                                          tk.src_bytes,
                                                          tl.decomp_cached_buf.data(),
                                                          tk.dst_bytes);
            if (rc != TENZZA_CODEC_OK) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err =
                        "parallel Zstd wave decompress failed with status " + std::to_string(rc);
                }
                return;
            }
            if (tk.dst_bytes > 0u) {
                std::memcpy(tk.dst, tl.decomp_cached_buf.data(), tk.dst_bytes);
            }
        };

        if (tasks.size() < 2u || total_decomp_bytes < 32768ULL) {
            for (size_t i = 0u; i < tasks.size(); ++i) run_one(i);
        } else if (tasks.size() >= 4u && max_task_bytes > min_task_bytes + (min_task_bytes >> 1u)) {
            // Longest-Processing-Time-First dispatch avoids straggler tails on mixed block sizes.
            std::vector<size_t> order(tasks.size());
            for (size_t i = 0u; i < tasks.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return tasks[a].dst_bytes > tasks[b].dst_bytes;
            });
            TzdbDecompPool().ParallelFor(tasks.size(), [&](size_t slot) { run_one(order[slot]); });
        } else {
            TzdbDecompPool().ParallelFor(tasks.size(), run_one);
        }
        if (failed.load(std::memory_order_acquire)) {
            err = first_err;
            return false;
        }
    }

    out_bytes_written = static_cast<size_t>(cursor);
    return true;
}

} // namespace

// Coalesced parallel materialization for waves containing FIXED_REF_DELTA or VARCHAR_REF_MASK
// chunks: issues 1 coalesced bulk read for col_idx + 1 combined multi-column batched read across
// all referenced base columns instead of serial per-group loops.
bool TzdbTableHandle::MaterializeRefColumnWave(uint32_t col_idx, const uint32_t *rg_ids,
                                               uint32_t num_rgs,
                                               std::vector<std::vector<uint8_t>> &out_mat_chunks,
                                               std::string &err) const {
    const TzdbTableHandle &handle = *this;
    out_mat_chunks.clear();
    out_mat_chunks.resize(num_rgs);
    if (num_rgs == 0u) return true;

    const TzdbColSchema &sc = handle.col_schema(col_idx);

    // Phase 1: Single coalesced O_DIRECT read for all requested RGs of `col_idx`.
    const size_t main_est = handle.EstimateColumnContiguousBytes(col_idx, rg_ids, num_rgs);
    AlignedBuffer main_comp;
    std::vector<uint64_t> main_offs;
    if (main_est > 0u) {
        if (!main_comp.Allocate(main_est, TZDB_BLOCK_ALIGN)) {
            err = "failed to allocate coalesced read buffer for ref column wave";
            return false;
        }
        uint64_t base_off = 0ULL;
        size_t total_read = 0u;
        if (!handle.ReadColumnContiguousInto(col_idx, main_comp.ptr, main_est, base_off, total_read,
                                             main_offs, err, rg_ids, num_rgs)) {
            return false;
        }
    } else {
        main_offs.assign(num_rgs, 0ULL);
    }

    // Phase 2: Parallel outer decompression of all `col_idx` chunks in RAM.
    std::vector<std::vector<uint8_t>> main_inners(num_rgs);
    {
        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;
        const bool allow_inner_par = (num_rgs < 4u);
        auto decomp_one = [&](size_t i) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
            const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u ||
                cd.uncompressed_bytes == 0u) {
                return;
            }
            std::vector<uint8_t> inner(cd.uncompressed_bytes);
            const uint8_t *src =
                (cd.compressed_bytes > 0u && main_comp.ptr != nullptr)
                    ? (main_comp.ptr + main_offs[i])
                    : nullptr;
            std::string lerr;
            if (!DecompressTzdbOuterCpu(cd.outer_codec, src, cd.compressed_bytes, inner.data(),
                                        cd.uncompressed_bytes, lerr, allow_inner_par)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            main_inners[i].swap(inner);
        };
        if (num_rgs < 2u) {
            for (size_t i = 0u; i < num_rgs; ++i) decomp_one(i);
        } else {
            TzdbDecompPool().ParallelFor(num_rgs, decomp_one);
        }
        if (failed.load(std::memory_order_acquire)) {
            err = first_err;
            return false;
        }
    }
    main_comp.Free();

    // Phase 3: Inspect headers of ref chunks to batch-plan coalesced base-column reads.
    struct RefColGroup {
        uint32_t ref_col_idx;
        std::vector<uint32_t> rg_ids;
        AlignedBuffer comp_buf;
        std::vector<uint64_t> comp_offs;
    };
    std::vector<int32_t> col_to_group(handle.num_cols(), -1);
    std::vector<RefColGroup> ref_groups;
    // >=0: index into ref_groups; -1: non-ref; -2: depth>1 fallback
    std::vector<int32_t> slot_ref_group(num_rgs, -1);
    std::vector<uint32_t> slot_ref_pos(num_rgs, 0u);

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) continue;
        if (cd.inner_codec != TZDB_INNER_FIXED_REF_DELTA &&
            cd.inner_codec != TZDB_INNER_VARCHAR_REF_MASK) {
            continue;
        }
        uint32_t ref_col = UINT32_MAX;
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            if (main_inners[i].size() < sizeof(TzdbInnerFixedRefDeltaHeader) + vbytes) {
                err = "tzdb FIXED_REF_DELTA chunk truncated";
                return false;
            }
            TzdbInnerFixedRefDeltaHeader hdr;
            std::memcpy(&hdr, main_inners[i].data(), sizeof(hdr));
            if (hdr.num_rows != cd.row_count || hdr.elem_bytes != sc.type_width ||
                hdr.ref_col_idx >= handle.num_cols() || hdr.ref_col_idx == col_idx ||
                handle.col_schema(hdr.ref_col_idx).type_width != sc.type_width ||
                sizeof(hdr) + hdr.residual_bytes + vbytes > main_inners[i].size()) {
                err = "tzdb FIXED_REF_DELTA header invalid";
                return false;
            }
            ref_col = hdr.ref_col_idx;
        } else {
            if (main_inners[i].size() < sizeof(TzdbInnerVarcharRefMaskHeader)) {
                err = "tzdb VARCHAR_REF_MASK chunk truncated";
                return false;
            }
            TzdbInnerVarcharRefMaskHeader hdr;
            std::memcpy(&hdr, main_inners[i].data(), sizeof(hdr));
            const uint32_t sel_padded = tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
            if (hdr.num_rows != cd.row_count || hdr.ref_col_idx >= handle.num_cols() ||
                hdr.ref_col_idx == col_idx ||
                handle.col_schema(hdr.ref_col_idx).logical_type != TZDB_TYPE_VARCHAR ||
                sizeof(hdr) + sel_padded + hdr.exc_inner_bytes > main_inners[i].size()) {
                err = "tzdb VARCHAR_REF_MASK header invalid";
                return false;
            }
            ref_col = hdr.ref_col_idx;
        }

        if (!EnsureColumnChunksLoaded(ref_col, err)) {
            return false;
        }
        const TzdbChunkDesc &ref_cd = handle.chunk(ref_col, rg);
        if (ref_cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
            ref_cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
            slot_ref_group[i] = -2;
            continue;
        }
        int32_t gidx = col_to_group[ref_col];
        if (gidx < 0) {
            gidx = static_cast<int32_t>(ref_groups.size());
            col_to_group[ref_col] = gidx;
            ref_groups.push_back(RefColGroup());
            ref_groups.back().ref_col_idx = ref_col;
        }
        slot_ref_group[i] = gidx;
        slot_ref_pos[i] = static_cast<uint32_t>(ref_groups[gidx].rg_ids.size());
        ref_groups[gidx].rg_ids.push_back(rg);
    }

    // Phase 4: Single batched read across all referenced base columns via ExecuteAlignedReadSpans
    // (dispatched in one AsyncIoTransport::ReadBatch call instead of serial per-group reads).
    if (!ref_groups.empty()) {
        std::vector<uint64_t> all_foffs;
        std::vector<uint64_t> all_flens;
        std::vector<void *> all_dptrs;
        for (size_t g = 0u; g < ref_groups.size(); ++g) {
            RefColGroup &grp = ref_groups[g];
            const uint32_t n = static_cast<uint32_t>(grp.rg_ids.size());
            grp.comp_offs.assign(n, 0ULL);
            std::vector<ChunkReadItem> g_items;
            std::vector<CoalescedSpan> g_spans;
            uint32_t eff_count = 0u;
            if (!PlanCoalescedSpans(handle, grp.ref_col_idx, grp.rg_ids.data(), n, g_items, g_spans,
                                    eff_count, err)) {
                return false;
            }
            if (g_items.empty()) {
                continue;
            }
            size_t total_aligned = 0u;
            std::vector<size_t> span_offs(g_spans.size(), 0u);
            for (size_t s = 0u; s < g_spans.size(); ++s) {
                total_aligned =
                    static_cast<size_t>(tzdb_align_up_u64(total_aligned, TZDB_BLOCK_ALIGN));
                span_offs[s] = total_aligned;
                total_aligned += static_cast<size_t>(g_spans[s].aligned_len);
            }
            if (!grp.comp_buf.Allocate(total_aligned, TZDB_BLOCK_ALIGN)) {
                err = "failed to allocate coalesced read buffer for ref base column";
                return false;
            }
            for (size_t s = 0u; s < g_spans.size(); ++s) {
                all_foffs.push_back(g_spans[s].aligned_off);
                all_flens.push_back(g_spans[s].aligned_len);
                all_dptrs.push_back(grp.comp_buf.ptr + span_offs[s]);
                for (size_t k = g_spans[s].item_begin; k < g_spans[s].item_end; ++k) {
                    const ChunkReadItem &it = g_items[k];
                    grp.comp_offs[it.req_slot] =
                        static_cast<uint64_t>(span_offs[s]) +
                        (it.file_offset - g_spans[s].aligned_off);
                }
            }
        }
        if (!all_foffs.empty() &&
            !ExecuteAlignedReadSpans(all_foffs, all_flens, all_dptrs, true, err)) {
            return false;
        }
    }

    // Phase 5: Parallel in-RAM reconstruction across all worker cores (0 disk I/O!).
    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;
    const bool allow_inner_par = (num_rgs < 4u);

    auto recon_one = [&](size_t i) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) return;

        if (slot_ref_group[i] == -1) {
            out_mat_chunks[i].swap(main_inners[i]);
            return;
        }

        std::string lerr;
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            const uint32_t eb = sc.type_width;
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t data_bytes =
                static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader)) + cd.row_count * eb;
            const uint32_t total =
                (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
            std::vector<uint8_t> buf(total, 0u);
            TzdbInnerRawFixedHeader rhdr;
            std::memset(&rhdr, 0, sizeof(rhdr));
            rhdr.num_rows = cd.row_count;
            rhdr.elem_bytes = eb;
            std::memcpy(buf.data(), &rhdr, sizeof(rhdr));
            uint64_t *vptr = (vbytes > 0u)
                                 ? reinterpret_cast<uint64_t *>(
                                       buf.data() + tzdb_align_up_u32(data_bytes, 8u))
                                 : nullptr;

            if (slot_ref_group[i] == -2) {
                if (!handle.DecodeFixedRgCpu(col_idx, rg, buf.data() + sizeof(rhdr), vptr, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                out_mat_chunks[i].swap(buf);
                return;
            }

            const std::vector<uint8_t> &inner = main_inners[i];
            TzdbInnerFixedRefDeltaHeader hdr;
            std::memcpy(&hdr, inner.data(), sizeof(hdr));
            const RefColGroup &grp = ref_groups[slot_ref_group[i]];
            const TzdbColSchema &ref_sc = handle.col_schema(hdr.ref_col_idx);
            const TzdbChunkDesc &ref_cd = handle.chunk(hdr.ref_col_idx, rg);

            std::vector<uint8_t> base_vals(static_cast<size_t>(cd.row_count) * eb, 0u);
            if (ref_cd.validity_mode != TZDB_VAL_ALL_NULL && ref_cd.row_count > 0u) {
                const uint8_t *rsrc =
                    (ref_cd.compressed_bytes > 0u && grp.comp_buf.ptr != nullptr)
                        ? (grp.comp_buf.ptr + grp.comp_offs[slot_ref_pos[i]])
                        : nullptr;
                if (!DecodeTzdbFixedChunkCpu(ref_cd, ref_sc, rsrc, base_vals.data(), nullptr, lerr,
                                             allow_inner_par)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            }

            TzdbChunkDesc res_cd;
            std::memset(&res_cd, 0, sizeof(res_cd));
            res_cd.row_count = cd.row_count;
            res_cd.inner_codec = hdr.residual_codec;
            res_cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            res_cd.validity_mode = hdr.residual_val_mode;
            res_cd.compressed_bytes = hdr.residual_bytes;
            res_cd.uncompressed_bytes = hdr.residual_bytes;
            TzdbColSchema res_sc = sc;
            res_sc.logical_type = (eb == 4u) ? TZDB_TYPE_INT32 : TZDB_TYPE_INT64;
            uint8_t *out = buf.data() + sizeof(rhdr);
            if (!DecodeTzdbFixedChunkCpu(res_cd, res_sc, inner.data() + sizeof(hdr), out, nullptr,
                                         lerr, allow_inner_par)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            if (eb == 4u) {
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    uint32_t bv = 0u, rv = 0u;
                    std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 4u, 4u);
                    std::memcpy(&rv, out + static_cast<size_t>(r) * 4u, 4u);
                    const uint32_t v = bv + rv;
                    std::memcpy(out + static_cast<size_t>(r) * 4u, &v, 4u);
                }
            } else if (eb == 8u) {
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    uint64_t bv = 0ULL, rv = 0ULL;
                    std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 8u, 8u);
                    std::memcpy(&rv, out + static_cast<size_t>(r) * 8u, 8u);
                    const uint64_t v = bv + rv;
                    std::memcpy(out + static_cast<size_t>(r) * 8u, &v, 8u);
                }
            }
            if (vptr != nullptr) {
                const uint8_t *sv = inner.data() + inner.size() - vbytes;
                WriteValidMaskFallback(vptr, cd.row_count, cd.validity_mode, sv);
            }
            out_mat_chunks[i].swap(buf);
        } else if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
            std::vector<uint32_t> offs;
            std::vector<uint8_t> bytes;
            std::vector<uint64_t> vbits;

            if (slot_ref_group[i] == -2) {
                if (!handle.DecodeVarcharRgCpu(col_idx, rg, offs, bytes, vbits, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            } else {
                const std::vector<uint8_t> &inner = main_inners[i];
                TzdbInnerVarcharRefMaskHeader hdr;
                std::memcpy(&hdr, inner.data(), sizeof(hdr));
                const uint32_t sel_padded = tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
                const RefColGroup &grp = ref_groups[slot_ref_group[i]];
                const TzdbChunkDesc &ref_cd = handle.chunk(hdr.ref_col_idx, rg);

                std::vector<uint32_t> ref_offs;
                std::vector<uint8_t> ref_bytes;
                std::vector<uint64_t> ref_valid;
                if (ref_cd.validity_mode == TZDB_VAL_ALL_NULL) {
                    ref_offs.assign(static_cast<size_t>(cd.row_count) + 1u, 0u);
                    ref_valid.assign((cd.row_count + 63u) / 64u, 0ULL);
                } else {
                    const uint8_t *rsrc =
                        (ref_cd.compressed_bytes > 0u && grp.comp_buf.ptr != nullptr)
                            ? (grp.comp_buf.ptr + grp.comp_offs[slot_ref_pos[i]])
                            : nullptr;
                    if (!DecodeTzdbVarcharChunkCpu(ref_cd, rsrc, ref_offs, ref_bytes, ref_valid,
                                                   lerr, allow_inner_par)) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = lerr;
                        }
                        return;
                    }
                }

                std::vector<uint32_t> exc_offs;
                std::vector<uint8_t> exc_bytes;
                std::vector<uint64_t> exc_valid;
                if (hdr.num_exceptions > 0u) {
                    TzdbChunkDesc exc_cd;
                    std::memset(&exc_cd, 0, sizeof(exc_cd));
                    exc_cd.row_count = hdr.num_exceptions;
                    exc_cd.inner_codec = hdr.exc_inner_codec;
                    exc_cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                    exc_cd.validity_mode = hdr.exc_val_mode;
                    exc_cd.compressed_bytes = hdr.exc_inner_bytes;
                    exc_cd.uncompressed_bytes = hdr.exc_inner_bytes;
                    if (!DecodeTzdbVarcharChunkCpu(exc_cd, inner.data() + sizeof(hdr) + sel_padded,
                                                   exc_offs, exc_bytes, exc_valid, lerr,
                                                   allow_inner_par)) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = lerr;
                        }
                        return;
                    }
                }

                const uint8_t *sel = inner.data() + sizeof(hdr);
                offs.resize(static_cast<size_t>(cd.row_count) + 1u);
                offs[0] = 0u;
                bytes.reserve(hdr.total_raw_bytes);
                vbits.assign((cd.row_count + 63u) / 64u, 0ULL);

                uint32_t exc_cur = 0u;
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    const uint8_t code = (sel[r >> 2u] >> ((r & 3u) * 2u)) & 3u;
                    if (code == 1u) {
                        if (BitValid(ref_valid.data(), r)) {
                            vbits[r >> 6u] |= (1ULL << (r & 63u));
                            const uint32_t b0 = ref_offs[r];
                            const uint32_t b1 = ref_offs[r + 1u];
                            if (b1 > b0) {
                                bytes.insert(bytes.end(), ref_bytes.data() + b0,
                                             ref_bytes.data() + b1);
                            }
                        }
                    } else if (code == 2u) {
                        vbits[r >> 6u] |= (1ULL << (r & 63u));
                    } else if (code == 3u) {
                        if (exc_cur >= hdr.num_exceptions) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = "tzdb VARCHAR_REF_MASK exception cursor overflow";
                            }
                            return;
                        }
                        vbits[r >> 6u] |= (1ULL << (r & 63u));
                        const uint32_t b0 = exc_offs[exc_cur];
                        const uint32_t b1 = exc_offs[exc_cur + 1u];
                        if (b1 > b0) {
                            bytes.insert(bytes.end(), exc_bytes.data() + b0, exc_bytes.data() + b1);
                        }
                        ++exc_cur;
                    }
                    offs[r + 1u] = static_cast<uint32_t>(bytes.size());
                }
            }

            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t off_bytes = (cd.row_count + 1u) * 4u;
            const uint32_t data_bytes = static_cast<uint32_t>(sizeof(TzdbInnerVarcharRawHeader)) +
                                        off_bytes + static_cast<uint32_t>(bytes.size());
            const uint32_t total =
                (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
            std::vector<uint8_t> buf(total, 0u);
            TzdbInnerVarcharRawHeader vhdr;
            std::memset(&vhdr, 0, sizeof(vhdr));
            vhdr.num_rows = cd.row_count;
            vhdr.total_bytes = static_cast<uint32_t>(bytes.size());
            std::memcpy(buf.data(), &vhdr, sizeof(vhdr));
            std::memcpy(buf.data() + sizeof(vhdr), offs.data(), off_bytes);
            if (!bytes.empty()) {
                std::memcpy(buf.data() + sizeof(vhdr) + off_bytes, bytes.data(), bytes.size());
            }
            if (vbytes > 0u) {
                std::memcpy(buf.data() + tzdb_align_up_u32(data_bytes, 8u), vbits.data(), vbytes);
            }
            out_mat_chunks[i].swap(buf);
        }
    };

    if (num_rgs < 2u) {
        for (size_t i = 0u; i < num_rgs; ++i) recon_one(i);
    } else {
        TzdbDecompPool().ParallelFor(num_rgs, recon_one);
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }
    return true;
}

void TzdbTableHandle::FillGpuFixedChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                                            TzdbFixedDecodeChunkDesc &d, bool sparse_local) const {
    const TzdbColSchema &sc = col_schemas_[col_idx];
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.dst_row_offset = sparse_local ? 0ULL : cd.row_start;
    d.row_count = cd.row_count;
    d.elem_bytes = sc.type_width;
    d.validity_mode = cd.validity_mode;
    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && cd.validity_mode != TZDB_VAL_ALL_NULL) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
        const uint32_t data_bytes =
            static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader)) + cd.row_count * sc.type_width;
        const uint32_t total =
            (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        d.inner_codec = TZDB_INNER_RAW_FIXED;
        d.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        d.uncompressed_bytes = total;
        d.compressed_bytes = total;
    } else {
        d.compressed_bytes = cd.compressed_bytes;
        d.uncompressed_bytes = cd.uncompressed_bytes;
        d.inner_codec = cd.inner_codec;
        d.outer_codec = cd.outer_codec;
    }
    if (cd.zone_map.has_min_max != 0u && cd.zone_map.is_floating == 0u &&
        cd.validity_mode != TZDB_VAL_ALL_NULL) {
        const bool u64_ovf =
            (cd.zone_map.is_unsigned != 0u && sc.type_width == 8u &&
             (static_cast<uint64_t>(cd.zone_map.max_i64) >> 63u) != 0ULL);
        if (!u64_ovf && cd.zone_map.min_i64 <= cd.zone_map.max_i64) {
            d.has_minmax = 1u;
            d.min_val = cd.zone_map.min_i64;
            d.max_val = cd.zone_map.max_i64;
        }
    }
}

void TzdbTableHandle::FillGpuVarcharChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                                              TzdbVarcharDecodeChunkDesc &d) const {
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.row_start = cd.row_start;
    d.row_count = cd.row_count;
    d.validity_mode = cd.validity_mode;
    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK && cd.validity_mode != TZDB_VAL_ALL_NULL) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
        const uint32_t off_bytes = (cd.row_count + 1u) * 4u;
        const uint32_t raw_str_bytes = cd.extra_u32_1;
        const uint32_t data_bytes =
            static_cast<uint32_t>(sizeof(TzdbInnerVarcharRawHeader)) + off_bytes + raw_str_bytes;
        const uint32_t total =
            (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        d.inner_codec = TZDB_INNER_VARCHAR_RAW;
        d.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        d.dict_entries = cd.row_count + 1u;
        d.total_dict_bytes = raw_str_bytes;
        d.uncompressed_bytes = total;
        d.compressed_bytes = total;
    } else {
        d.compressed_bytes = cd.compressed_bytes;
        d.uncompressed_bytes = cd.uncompressed_bytes;
        d.dict_entries = cd.extra_u32_0;
        d.total_dict_bytes = cd.extra_u32_1;
        d.inner_codec = cd.inner_codec;
        d.outer_codec = cd.outer_codec;
    }
}

bool TzdbTableHandle::DecodeFixedRgCpu(uint32_t col_idx, uint32_t rg_idx, void *dst_values,
                                       uint64_t *dst_valid_bits, std::string &err,
                                       bool prefer_direct, bool allow_parallel_blocks) const {
    if (col_idx >= num_cols() || rg_idx >= total_rgs_) {
        err = "DecodeFixedRgCpu out-of-range index";
        return false;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    const TzdbColSchema &sc = col_schemas_[col_idx];
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    if (cd.row_count == 0u) return true;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_values, 0, static_cast<size_t>(cd.row_count) * sc.type_width);
        if (dst_valid_bits) {
            std::memset(dst_valid_bits, 0, tzdb_valid_bitmask_bytes(cd.row_count));
        }
        return true;
    }

    std::vector<uint8_t> comp_buf;
    std::vector<uint64_t> comp_offs;
    if (!ReadColumnChunks(col_idx, &rg_idx, 1u, comp_buf, comp_offs, err, prefer_direct)) {
        return false;
    }
    const uint8_t *csrc = (cd.compressed_bytes > 0u) ? (comp_buf.data() + comp_offs[0]) : nullptr;
    if (cd.inner_codec != TZDB_INNER_FIXED_REF_DELTA) {
        return DecodeTzdbFixedChunkCpu(cd, sc, csrc, dst_values, dst_valid_bits, err,
                                       allow_parallel_blocks);
    }

    std::vector<uint8_t> inner(cd.uncompressed_bytes);
    if (!DecompressTzdbOuterCpu(cd.outer_codec, csrc, cd.compressed_bytes, inner.data(),
                                cd.uncompressed_bytes, err, allow_parallel_blocks)) {
        return false;
    }
    const uint32_t vbytes =
        (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
    if (inner.size() < sizeof(TzdbInnerFixedRefDeltaHeader) + vbytes) {
        err = "tzdb FIXED_REF_DELTA chunk truncated";
        return false;
    }
    TzdbInnerFixedRefDeltaHeader hdr;
    std::memcpy(&hdr, inner.data(), sizeof(hdr));
    if (hdr.num_rows != cd.row_count || hdr.elem_bytes != sc.type_width ||
        hdr.ref_col_idx >= num_cols() || hdr.ref_col_idx == col_idx ||
        col_schemas_[hdr.ref_col_idx].type_width != sc.type_width ||
        sizeof(hdr) + hdr.residual_bytes + vbytes > inner.size()) {
        err = "tzdb FIXED_REF_DELTA header invalid";
        return false;
    }

    // Decode base column (depth-1 guaranteed non-ref).
    std::vector<uint8_t> base_vals(static_cast<size_t>(cd.row_count) * sc.type_width);
    if (!DecodeFixedRgCpu(hdr.ref_col_idx, rg_idx, base_vals.data(), nullptr, err, prefer_direct,
                          allow_parallel_blocks)) {
        return false;
    }

    // Decode nested residual inner payload (outer == NONE, validity == ALL_VALID).
    TzdbChunkDesc res_cd;
    std::memset(&res_cd, 0, sizeof(res_cd));
    res_cd.row_count = cd.row_count;
    res_cd.inner_codec = hdr.residual_codec;
    res_cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    res_cd.validity_mode = hdr.residual_val_mode;
    res_cd.compressed_bytes = hdr.residual_bytes;
    res_cd.uncompressed_bytes = hdr.residual_bytes;
    TzdbColSchema res_sc = sc;
    res_sc.logical_type = (sc.type_width == 4u) ? TZDB_TYPE_INT32 : TZDB_TYPE_INT64;
    if (!DecodeTzdbFixedChunkCpu(res_cd, res_sc, inner.data() + sizeof(hdr), dst_values, nullptr,
                                 err, allow_parallel_blocks)) {
        return false;
    }

    // Reconstruct val[r] = base[r] + residual[r] (mod 2^(8*eb)).
    uint8_t *out = static_cast<uint8_t *>(dst_values);
    if (sc.type_width == 4u) {
        for (uint32_t r = 0u; r < cd.row_count; ++r) {
            uint32_t bv = 0u, rv = 0u;
            std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&rv, out + static_cast<size_t>(r) * 4u, 4u);
            const uint32_t v = bv + rv;
            std::memcpy(out + static_cast<size_t>(r) * 4u, &v, 4u);
        }
    } else if (sc.type_width == 8u) {
        for (uint32_t r = 0u; r < cd.row_count; ++r) {
            uint64_t bv = 0ULL, rv = 0ULL;
            std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 8u, 8u);
            std::memcpy(&rv, out + static_cast<size_t>(r) * 8u, 8u);
            const uint64_t v = bv + rv;
            std::memcpy(out + static_cast<size_t>(r) * 8u, &v, 8u);
        }
    }

    if (dst_valid_bits) {
        const uint8_t *vptr =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? (inner.data() + inner.size() - vbytes) : nullptr;
        WriteValidMaskFallback(dst_valid_bits, cd.row_count, cd.validity_mode, vptr);
    }
    return true;
}

bool TzdbTableHandle::DecodeVarcharRgCpu(uint32_t col_idx, uint32_t rg_idx,
                                         std::vector<uint32_t> &dst_offsets,
                                         std::vector<uint8_t> &dst_bytes,
                                         std::vector<uint64_t> &dst_valid_bits,
                                         std::string &err, bool prefer_direct,
                                         bool allow_parallel_blocks) const {
    if (col_idx >= num_cols() || rg_idx >= total_rgs_) {
        err = "DecodeVarcharRgCpu out-of-range index";
        return false;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    if (cd.row_count == 0u) {
        dst_offsets.assign(1u, 0u);
        dst_bytes.clear();
        dst_valid_bits.clear();
        return true;
    }
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        dst_offsets.assign(static_cast<size_t>(cd.row_count) + 1u, 0u);
        dst_bytes.clear();
        dst_valid_bits.assign((cd.row_count + 63u) / 64u, 0ULL);
        return true;
    }

    std::vector<uint8_t> comp_buf;
    std::vector<uint64_t> comp_offs;
    if (!ReadColumnChunks(col_idx, &rg_idx, 1u, comp_buf, comp_offs, err, prefer_direct)) {
        return false;
    }
    const uint8_t *csrc = (cd.compressed_bytes > 0u) ? (comp_buf.data() + comp_offs[0]) : nullptr;
    if (cd.inner_codec != TZDB_INNER_VARCHAR_REF_MASK) {
        return DecodeTzdbVarcharChunkCpu(cd, csrc, dst_offsets, dst_bytes, dst_valid_bits, err,
                                         allow_parallel_blocks);
    }

    std::vector<uint8_t> inner(cd.uncompressed_bytes);
    if (!DecompressTzdbOuterCpu(cd.outer_codec, csrc, cd.compressed_bytes, inner.data(),
                                cd.uncompressed_bytes, err, allow_parallel_blocks)) {
        return false;
    }
    if (inner.size() < sizeof(TzdbInnerVarcharRefMaskHeader)) {
        err = "tzdb VARCHAR_REF_MASK chunk truncated";
        return false;
    }
    TzdbInnerVarcharRefMaskHeader hdr;
    std::memcpy(&hdr, inner.data(), sizeof(hdr));
    const uint32_t sel_padded = tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
    if (hdr.num_rows != cd.row_count || hdr.ref_col_idx >= num_cols() ||
        hdr.ref_col_idx == col_idx || col_schemas_[hdr.ref_col_idx].logical_type != TZDB_TYPE_VARCHAR ||
        sizeof(hdr) + sel_padded + hdr.exc_inner_bytes > inner.size()) {
        err = "tzdb VARCHAR_REF_MASK header invalid";
        return false;
    }

    std::vector<uint32_t> ref_offs;
    std::vector<uint8_t> ref_bytes;
    std::vector<uint64_t> ref_valid;
    if (!DecodeVarcharRgCpu(hdr.ref_col_idx, rg_idx, ref_offs, ref_bytes, ref_valid, err,
                            prefer_direct, allow_parallel_blocks)) {
        return false;
    }

    std::vector<uint32_t> exc_offs;
    std::vector<uint8_t> exc_bytes;
    std::vector<uint64_t> exc_valid;
    if (hdr.num_exceptions > 0u) {
        TzdbChunkDesc exc_cd;
        std::memset(&exc_cd, 0, sizeof(exc_cd));
        exc_cd.row_count = hdr.num_exceptions;
        exc_cd.inner_codec = hdr.exc_inner_codec;
        exc_cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        exc_cd.validity_mode = hdr.exc_val_mode;
        exc_cd.compressed_bytes = hdr.exc_inner_bytes;
        exc_cd.uncompressed_bytes = hdr.exc_inner_bytes;
        if (!DecodeTzdbVarcharChunkCpu(exc_cd, inner.data() + sizeof(hdr) + sel_padded, exc_offs,
                                       exc_bytes, exc_valid, err, allow_parallel_blocks)) {
            return false;
        }
    }

    const uint8_t *sel = inner.data() + sizeof(hdr);
    dst_offsets.resize(static_cast<size_t>(cd.row_count) + 1u);
    dst_offsets[0] = 0u;
    dst_bytes.clear();
    dst_bytes.reserve(hdr.total_raw_bytes);
    dst_valid_bits.assign((cd.row_count + 63u) / 64u, 0ULL);

    uint32_t exc_cur = 0u;
    for (uint32_t r = 0u; r < cd.row_count; ++r) {
        const uint8_t code = (sel[r >> 2u] >> ((r & 3u) * 2u)) & 3u;
        if (code == 1u) {
            if (BitValid(ref_valid.data(), r)) {
                dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t b0 = ref_offs[r];
                const uint32_t b1 = ref_offs[r + 1u];
                if (b1 > b0) {
                    dst_bytes.insert(dst_bytes.end(), ref_bytes.data() + b0, ref_bytes.data() + b1);
                }
            }
        } else if (code == 2u) {
            dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
        } else if (code == 3u) {
            if (exc_cur >= hdr.num_exceptions) {
                err = "tzdb VARCHAR_REF_MASK exception cursor overflow";
                return false;
            }
            dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
            const uint32_t b0 = exc_offs[exc_cur];
            const uint32_t b1 = exc_offs[exc_cur + 1u];
            if (b1 > b0) {
                dst_bytes.insert(dst_bytes.end(), exc_bytes.data() + b0, exc_bytes.data() + b1);
            }
            ++exc_cur;
        }
        dst_offsets[r + 1u] = static_cast<uint32_t>(dst_bytes.size());
    }
    return true;
}

bool TzdbTableHandle::ReadColumnWaveIntoPinned(uint32_t col_idx, uint32_t rg_begin, uint32_t rg_end,
                                               uint8_t *dst_pinned_4k, size_t dst_cap,
                                               std::vector<uint64_t> &out_offsets,
                                               std::vector<uint8_t> &out_outer_codecs,
                                               std::vector<uint32_t> &out_comp_bytes,
                                               size_t &out_bytes_written, std::string &err) const {
    return ReadColumnWaveIntoPinnedFiltered(col_idx, rg_begin, rg_end, nullptr, dst_pinned_4k,
                                            dst_cap, out_offsets, out_outer_codecs, out_comp_bytes,
                                            out_bytes_written, err);
}

bool TzdbTableHandle::ReadColumnWaveIntoPinnedFiltered(
    uint32_t col_idx, uint32_t rg_begin, uint32_t rg_end,
    const std::vector<bool> *active_rgs_or_null, uint8_t *dst_pinned_4k, size_t dst_cap,
    std::vector<uint64_t> &out_offsets, std::vector<uint8_t> &out_outer_codecs,
    std::vector<uint32_t> &out_comp_bytes, size_t &out_bytes_written, std::string &err) const {
    out_bytes_written = 0u;
    if (col_idx >= num_cols() || rg_begin > rg_end || rg_end > total_rgs_) {
        err = "ReadColumnWaveIntoPinned out-of-range arguments";
        return false;
    }
    const uint32_t wn = rg_end - rg_begin;
    out_offsets.assign(wn, 0ULL);
    out_outer_codecs.assign(wn, static_cast<uint8_t>(TENZZA_CODEC_NONE));
    out_comp_bytes.assign(wn, 0u);
    if (wn == 0u) return true;
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }

    std::vector<uint32_t> rg_ids;
    std::vector<uint32_t> slot_ids;
    rg_ids.reserve(wn);
    slot_ids.reserve(wn);
    const bool gpu_zstd = TzdbGpuSupportsZstd();
    bool need_cpu_zstd = false;
    bool has_ref = false;
    for (uint32_t k = 0u; k < wn; ++k) {
        const uint32_t rg = rg_begin + k;
        if (active_rgs_or_null != nullptr &&
            (rg >= active_rgs_or_null->size() || !(*active_rgs_or_null)[rg])) {
            continue;
        }
        rg_ids.push_back(rg);
        slot_ids.push_back(k);
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.uncompressed_bytes > 0u) {
            if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                has_ref = true;
            }
            if (cd.outer_codec == TENZZA_CODEC_ZSTD && !gpu_zstd) {
                need_cpu_zstd = true;
            }
        }
    }
    const uint32_t an = static_cast<uint32_t>(rg_ids.size());
    if (an == 0u) {
        return true;
    }

    if (has_ref) {
        std::vector<std::vector<uint8_t>> mat_chunks;
        if (!MaterializeRefColumnWave(col_idx, rg_ids.data(), an, mat_chunks, err)) {
            return false;
        }
        size_t cursor = 0u;
        for (uint32_t i = 0u; i < an; ++i) {
            if (mat_chunks[i].empty()) continue;
            cursor = static_cast<size_t>(tzdb_align_up_u64(cursor, 8u));
            if (cursor + mat_chunks[i].size() > dst_cap) {
                err = "pinned wave buffer capacity exceeded during ref-chunk materialization";
                return false;
            }
            std::memcpy(dst_pinned_4k + cursor, mat_chunks[i].data(), mat_chunks[i].size());
            const uint32_t k = slot_ids[i];
            out_offsets[k] = cursor;
            out_outer_codecs[k] = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            out_comp_bytes[k] = static_cast<uint32_t>(mat_chunks[i].size());
            cursor += mat_chunks[i].size();
        }
        out_bytes_written = cursor;
        return true;
    }

    // Plan coalesced O_DIRECT spans ONCE (only for active non-pruned RGs).
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids.data(), an, items, spans, eff_count, err)) {
        return false;
    }
    if (items.empty()) {
        return true;
    }

    size_t est_comp = 0u;
    std::vector<size_t> span_dst_offs(spans.size(), 0u);
    for (size_t s = 0u; s < spans.size(); ++s) {
        est_comp = static_cast<size_t>(tzdb_align_up_u64(est_comp, TZDB_BLOCK_ALIGN));
        span_dst_offs[s] = est_comp;
        est_comp += static_cast<size_t>(spans[s].aligned_len);
    }

    if (!need_cpu_zstd && est_comp <= dst_cap) {
        // Zero-copy O_DIRECT / io_uring read directly into the 4 KiB-aligned pinned ring!
        const bool is_4k = (reinterpret_cast<uintptr_t>(dst_pinned_4k) & (TZDB_BLOCK_ALIGN - 1u)) == 0u;
        std::vector<uint64_t> foffs(spans.size());
        std::vector<uint64_t> flens(spans.size());
        std::vector<void *> dptrs(spans.size());
        for (size_t s = 0u; s < spans.size(); ++s) {
            foffs[s] = spans[s].aligned_off;
            flens[s] = spans[s].aligned_len;
            dptrs[s] = dst_pinned_4k + span_dst_offs[s];
            for (size_t j = spans[s].item_begin; j < spans[s].item_end; ++j) {
                const ChunkReadItem &it = items[j];
                out_offsets[slot_ids[it.req_slot]] =
                    static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
            }
        }
        if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, is_4k, err, TzdbShouldUseDirectIo(file_size_))) {
            return false;
        }
        for (uint32_t i = 0u; i < an; ++i) {
            const uint32_t k = slot_ids[i];
            const TzdbChunkDesc &cd = chunk(col_idx, rg_ids[i]);
            out_outer_codecs[k] = cd.outer_codec;
            out_comp_bytes[k] = cd.compressed_bytes;
        }
        out_bytes_written = est_comp;
        return true;
    }

    // Zstd without GPU Zstd (or coalesced read spans wider than dst_cap): O_DIRECT read compressed
    // wave into thread-local reusable aligned staging, then persistent-pool parallel
    // L1/L2-cached ZSTD_decompressDCtx directly into the 4 KiB-aligned pinned ring!
    thread_local AlignedBuffer tl_comp_aligned;
    if (!tl_comp_aligned.EnsureCapacity(est_comp, TZDB_BLOCK_ALIGN)) {
        err = "failed to allocate O_DIRECT compressed wave buffer";
        return false;
    }
    std::vector<uint64_t> comp_offs(an, 0ULL);
    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0u; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = tl_comp_aligned.ptr + span_dst_offs[s];
        for (size_t j = spans[s].item_begin; j < spans[s].item_end; ++j) {
            const ChunkReadItem &it = items[j];
            comp_offs[it.req_slot] =
                static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
        }
    }
    if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, true, err, TzdbShouldUseDirectIo(file_size_))) {
        return false;
    }

    if (an == wn) {
        return DecompressChunksParallelIntoBuffer(*this, col_idx, rg_ids.data(), an,
                                                  tl_comp_aligned.ptr, comp_offs, gpu_zstd,
                                                  dst_pinned_4k, dst_cap, out_offsets,
                                                  out_outer_codecs, out_comp_bytes,
                                                  out_bytes_written, err,
                                                  /*dst_is_uncached_wc=*/false);
    }
    std::vector<uint64_t> sub_offs;
    std::vector<uint8_t> sub_codecs;
    std::vector<uint32_t> sub_cbytes;
    if (!DecompressChunksParallelIntoBuffer(*this, col_idx, rg_ids.data(), an, tl_comp_aligned.ptr,
                                            comp_offs, gpu_zstd, dst_pinned_4k, dst_cap, sub_offs,
                                            sub_codecs, sub_cbytes, out_bytes_written, err,
                                            /*dst_is_uncached_wc=*/false)) {
        return false;
    }
    for (uint32_t i = 0u; i < an; ++i) {
        const uint32_t k = slot_ids[i];
        out_offsets[k] = sub_offs[i];
        out_outer_codecs[k] = sub_codecs[i];
        out_comp_bytes[k] = sub_cbytes[i];
    }
    return true;
}

bool TzdbTableHandle::ReadColumnChunksForGpu(uint32_t col_idx, const uint32_t *rg_ids,
                                             uint32_t num_rgs, std::vector<uint8_t> &out_buf,
                                             std::vector<uint64_t> &out_offsets,
                                             std::vector<uint8_t> &out_outer_codecs,
                                             std::vector<uint32_t> &out_comp_bytes,
                                             std::string &err) const {
    if (col_idx >= num_cols()) {
        err = "ReadColumnChunksForGpu column index out of bounds";
        return false;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    const bool gpu_zstd = TzdbGpuSupportsZstd();
    bool need_cpu_zstd = false;
    bool has_ref = false;
    size_t need_dst = 0u;
    const TzdbColSchema &sc = col_schemas_[col_idx];
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadColumnChunksForGpu RG index out of bounds";
            return false;
        }
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.uncompressed_bytes == 0u) continue;
        need_dst = static_cast<size_t>(tzdb_align_up_u64(need_dst, 8u));
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            has_ref = true;
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t db =
                static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader)) + cd.row_count * sc.type_width;
            need_dst += (vbytes > 0u) ? (tzdb_align_up_u32(db, 8u) + vbytes) : db;
        } else if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
            has_ref = true;
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t db = static_cast<uint32_t>(sizeof(TzdbInnerVarcharRawHeader)) +
                                (cd.row_count + 1u) * 4u + cd.extra_u32_1;
            need_dst += (vbytes > 0u) ? (tzdb_align_up_u32(db, 8u) + vbytes) : db;
        } else if (cd.outer_codec == TENZZA_CODEC_ZSTD && !gpu_zstd) {
            need_cpu_zstd = true;
            need_dst += cd.uncompressed_bytes;
        } else {
            need_dst += cd.compressed_bytes;
        }
    }

    if (has_ref) {
        out_offsets.assign(eff_n, 0ULL);
        out_outer_codecs.assign(eff_n, static_cast<uint8_t>(TENZZA_CODEC_NONE));
        out_comp_bytes.assign(eff_n, 0u);
        std::vector<std::vector<uint8_t>> mat_chunks;
        if (!MaterializeRefColumnWave(col_idx, rg_ids, eff_n, mat_chunks, err)) {
            return false;
        }
        out_buf.clear();
        out_buf.reserve(need_dst);
        for (uint32_t i = 0u; i < eff_n; ++i) {
            if (mat_chunks[i].empty()) continue;
            const size_t aligned = static_cast<size_t>(tzdb_align_up_u64(out_buf.size(), 8u));
            out_buf.resize(aligned, 0u);
            out_offsets[i] = out_buf.size();
            out_outer_codecs[i] = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            out_comp_bytes[i] = static_cast<uint32_t>(mat_chunks[i].size());
            out_buf.insert(out_buf.end(), mat_chunks[i].begin(), mat_chunks[i].end());
        }
        return true;
    }

    if (!need_cpu_zstd) {
        if (!ReadColumnChunks(col_idx, rg_ids, num_rgs, out_buf, out_offsets, err)) return false;
        out_outer_codecs.resize(eff_n);
        out_comp_bytes.resize(eff_n);
        for (uint32_t i = 0u; i < eff_n; ++i) {
            const uint32_t rg = rg_ids ? rg_ids[i] : i;
            const TzdbChunkDesc &cd = chunk(col_idx, rg);
            out_outer_codecs[i] = cd.outer_codec;
            out_comp_bytes[i] = cd.compressed_bytes;
        }
        return true;
    }

    // Coalesced O_DIRECT read into reusable aligned buffer -> parallel direct Zstd decompress
    // straight into cacheable `out_buf` (eliminates intermediate `comp_buf` + `decomp_cached_buf` copies!).
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, err)) {
        return false;
    }
    if (items.empty()) {
        out_buf.clear();
        out_offsets.assign(eff_n, 0ULL);
        out_outer_codecs.assign(eff_n, static_cast<uint8_t>(TENZZA_CODEC_NONE));
        out_comp_bytes.assign(eff_n, 0u);
        return true;
    }

    size_t est_comp = 0u;
    std::vector<size_t> span_dst_offs(spans.size(), 0u);
    for (size_t s = 0u; s < spans.size(); ++s) {
        est_comp = static_cast<size_t>(tzdb_align_up_u64(est_comp, TZDB_BLOCK_ALIGN));
        span_dst_offs[s] = est_comp;
        est_comp += static_cast<size_t>(spans[s].aligned_len);
    }

    const size_t kMaxTlCompBytes = 64u * 1024u * 1024u;
    thread_local AlignedBuffer tl_comp_aligned;
    AlignedBuffer local_comp_aligned;
    AlignedBuffer &comp_aligned =
        (est_comp <= kMaxTlCompBytes) ? tl_comp_aligned : local_comp_aligned;
    if (!comp_aligned.EnsureCapacity(est_comp, TZDB_BLOCK_ALIGN)) {
        err = "failed to allocate O_DIRECT compressed column buffer";
        return false;
    }

    std::vector<uint64_t> comp_offs(eff_n, 0ULL);
    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0u; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = comp_aligned.ptr + span_dst_offs[s];
        for (size_t k = spans[s].item_begin; k < spans[s].item_end; ++k) {
            const ChunkReadItem &it = items[k];
            comp_offs[it.req_slot] =
                static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
        }
    }
    if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, true, err)) {
        return false;
    }

    out_buf.resize(need_dst);
    size_t written = 0u;
    if (!DecompressChunksParallelIntoBuffer(*this, col_idx, rg_ids, eff_n, comp_aligned.ptr,
                                            comp_offs, gpu_zstd,
                                            out_buf.empty() ? nullptr : out_buf.data(),
                                            out_buf.size(), out_offsets, out_outer_codecs,
                                            out_comp_bytes, written, err,
                                            /*dst_is_uncached_wc=*/false)) {
        return false;
    }
    out_buf.resize(written);
    return true;
}

bool TzdbTableHandle::ReadColumnChunksForGpuFiltered(uint32_t col_idx,
                                                     const std::vector<bool> *active_rgs_or_null,
                                                     std::vector<uint8_t> &out_buf,
                                                     std::vector<uint64_t> &out_offsets,
                                                     std::vector<uint8_t> &out_outer_codecs,
                                                     std::vector<uint32_t> &out_comp_bytes,
                                                     std::string &err) const {
    if (active_rgs_or_null == nullptr) {
        return ReadColumnChunksForGpu(col_idx, nullptr, 0u, out_buf, out_offsets, out_outer_codecs,
                                      out_comp_bytes, err);
    }
    if (col_idx >= num_cols()) {
        err = "ReadColumnChunksForGpuFiltered column index out of bounds";
        return false;
    }
    out_buf.clear();
    out_offsets.assign(total_rgs_, 0ULL);
    out_outer_codecs.assign(total_rgs_, static_cast<uint8_t>(TENZZA_CODEC_NONE));
    out_comp_bytes.assign(total_rgs_, 0u);
    if (total_rgs_ == 0u) {
        return true;
    }

    std::vector<uint32_t> active_rg_ids;
    active_rg_ids.reserve(total_rgs_);
    for (uint32_t rg = 0u; rg < total_rgs_; ++rg) {
        if (rg < active_rgs_or_null->size() && (*active_rgs_or_null)[rg]) {
            active_rg_ids.push_back(rg);
        }
    }
    if (active_rg_ids.empty()) {
        return true;
    }
    if (active_rg_ids.size() == static_cast<size_t>(total_rgs_)) {
        return ReadColumnChunksForGpu(col_idx, nullptr, 0u, out_buf, out_offsets, out_outer_codecs,
                                      out_comp_bytes, err);
    }

    std::vector<uint64_t> sub_offs;
    std::vector<uint8_t> sub_codecs;
    std::vector<uint32_t> sub_cbytes;
    if (!ReadColumnChunksForGpu(col_idx, active_rg_ids.data(),
                                static_cast<uint32_t>(active_rg_ids.size()), out_buf, sub_offs,
                                sub_codecs, sub_cbytes, err)) {
        return false;
    }
    for (size_t i = 0u; i < active_rg_ids.size(); ++i) {
        const uint32_t rg = active_rg_ids[i];
        out_offsets[rg] = sub_offs[i];
        out_outer_codecs[rg] = sub_codecs[i];
        out_comp_bytes[rg] = sub_cbytes[i];
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
