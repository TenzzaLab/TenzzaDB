// SPDX-License-Identifier: Apache-2.0
// Zero-per-wave-sync async GPU `.tzdb` VARCHAR batch decoder (direct to LOCAL_DICT).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/tzdb_codec_internal.hpp"

namespace tenzza::storage::internal {

// ============================================================================
// Internal Zero-Per-Wave-Sync Async Batch Decoders (VARCHAR Bitpacked & Fixed)
// ============================================================================

namespace {

constexpr uint32_t kVarcharAsyncSlots = 4u;

inline tenzza::storage::tzdb::ReusableDevBuf<uint8_t> &
VarcharAsyncInnerSlotBuf(tenzza::storage::tzdb::TzdbEncodeWorkspaceSlot &ws, uint32_t slot) {
    switch (slot & 3u) {
        case 0u: return ws.d_inner;
        case 1u: return ws.d_outer_cand;
        case 2u: return ws.d_outer_compact;
        default: return ws.d_in;
    }
}

inline tenzza::storage::tzdb::ReusableDevBuf<uint32_t> &
VarcharAsyncMetaSlotBuf(tenzza::storage::tzdb::TzdbEncodeWorkspaceSlot &ws, uint32_t slot) {
    switch (slot & 3u) {
        case 0u: return ws.d_vbatch_meta;
        case 1u: return ws.d_fc_a;
        case 2u: return ws.d_fc_b;
        default: return ws.d_fc_c;
    }
}

} // namespace

struct TzdbVarcharAsyncSession {
    tenzza::storage::tzdb::TzdbEncodeWorkspaceLease lease;
    hipEvent_t slot_done[kVarcharAsyncSlots]{};
    bool slot_pending[kVarcharAsyncSlots]{};
    size_t job_stride = 0u;
    size_t job_slot_bytes = 0u;
    size_t meta_slot_bytes = 0u;
    std::vector<tenzza::storage::tzdb::VarcharBatchJob> sub_jobs;
    std::vector<tenzza::storage::tzdb::VarcharBatchJob> const_jobs;
    std::vector<tenzza::storage::tzdb::VarcharBatchJob> raw_jobs;
    std::vector<tenzza::storage::tzdb::VarcharBatchJob> fc_jobs;
    std::vector<tenzza::storage::tzdb::VarcharBatchJob> all_jobs;

    ~TzdbVarcharAsyncSession() {
        // Release lease first so any dirty stream work completes before destroying events.
        lease.Release();
        for (uint32_t s = 0u; s < kVarcharAsyncSlots; ++s) {
            if (slot_done[s] != nullptr) {
                (void)hipEventDestroy(slot_done[s]);
                slot_done[s] = nullptr;
            }
            slot_pending[s] = false;
        }
        (void)hipGetLastError();
    }

    bool WaitSlotIdle(uint32_t slot) {
        if (!slot_pending[slot] || slot_done[slot] == nullptr) return true;
        const hipError_t q = hipEventQuery(slot_done[slot]);
        if (q == hipSuccess) {
            slot_pending[slot] = false;
            return true;
        }
        if (q == hipErrorNotReady) {
            if (hipEventSynchronize(slot_done[slot]) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            slot_pending[slot] = false;
            return true;
        }
        (void)hipGetLastError();
        return false;
    }

    void ClearAllPending() {
        for (uint32_t s = 0u; s < kVarcharAsyncSlots; ++s) {
            slot_pending[s] = false;
        }
    }
};

void *TzdbVarcharAsyncBegin(uint32_t max_wave_chunks, void *stream_opaque) {
    using namespace tenzza::storage::tzdb;
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return nullptr;
    auto *sess = new TzdbVarcharAsyncSession();
    if (!sess->lease.Acquire(dev, stream_opaque)) {
        delete sess;
        return nullptr;
    }
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();
    const size_t stride = std::max<size_t>(16u, static_cast<size_t>(max_wave_chunks));
    const size_t slot_bytes = AlignUp64(stride * sizeof(VarcharBatchJob));
    const size_t meta_bytes = AlignUp64((4u + stride * 4u) * sizeof(uint32_t));
    if (!ws.d_varchar_jobs.Ensure(static_cast<size_t>(kVarcharAsyncSlots) * stride) ||
        !ws.h_pinned_in.Ensure(static_cast<size_t>(kVarcharAsyncSlots) * slot_bytes) ||
        !ws.d_err.Ensure(1u) ||
        hipMemsetAsync(ws.d_err.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        (void)hipGetLastError();
        delete sess;
        return nullptr;
    }
    if (static_cast<size_t>(kVarcharAsyncSlots) * meta_bytes <= kMaxPinnedStageBytes) {
        if (ws.h_pinned_valid.Ensure(static_cast<size_t>(kVarcharAsyncSlots) * meta_bytes)) {
            sess->meta_slot_bytes = meta_bytes;
        }
    }
    for (uint32_t s = 0u; s < kVarcharAsyncSlots; ++s) {
        if (hipEventCreateWithFlags(&sess->slot_done[s], hipEventDisableTiming) != hipSuccess) {
            (void)hipGetLastError();
            delete sess;
            return nullptr;
        }
        sess->slot_pending[s] = false;
    }
    sess->lease.MarkStreamDirty();
    sess->job_stride = stride;
    sess->job_slot_bytes = slot_bytes;
    sess->sub_jobs.reserve(stride);
    sess->const_jobs.reserve(stride);
    sess->raw_jobs.reserve(stride);
    sess->fc_jobs.reserve(stride);
    sess->all_jobs.reserve(stride);
    return static_cast<void *>(sess);
}

uint32_t *TzdbVarcharAsyncErrDevPtr(void *session_opaque) {
    if (!session_opaque) return nullptr;
    auto *sess = static_cast<TzdbVarcharAsyncSession *>(session_opaque);
    return sess->lease.ws().d_err.ptr;
}

void TzdbVarcharAsyncMarkSynced(void *session_opaque) {
    if (!session_opaque) return;
    auto *sess = static_cast<TzdbVarcharAsyncSession *>(session_opaque);
    sess->ClearAllPending();
    sess->lease.ClearStreamDirty();
}

void TzdbVarcharAsyncDestroy(void *session_opaque) {
    if (!session_opaque) return;
    delete static_cast<TzdbVarcharAsyncSession *>(session_opaque);
}

int32_t TzdbVarcharAsyncEnqueueWave(void *session_opaque, int ring_slot,
                                    const ::TzdbVarcharDecodeChunkDesc *chunks,
                                    uint32_t num_chunks, const uint8_t *d_src_buf,
                                    const uint8_t *h_src_buf, size_t src_total_bytes,
                                    const uint8_t *seg_bw, const uint64_t *seg_packed_off,
                                    uint8_t *d_bytes, size_t bytes_cap, uint32_t *d_dict_ends,
                                    size_t dict_ends_cap, uint8_t *d_packed_base,
                                    uint32_t *d_dict_weights, ::TzdbVarcharDecodedRgMeta *out_rg_meta,
                                    bool weights_prezeroed, bool *out_did_sync) {
    using namespace tenzza::storage::tzdb;
    if (out_did_sync) *out_did_sync = false;
    if (!session_opaque || !chunks || !seg_bw || !seg_packed_off || !out_rg_meta ||
        ring_slot < 0) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (num_chunks == 0u) return TENZZA_CODEC_OK;

    auto *sess = static_cast<TzdbVarcharAsyncSession *>(session_opaque);
    if (static_cast<size_t>(num_chunks) > sess->job_stride) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    const uint32_t slot = static_cast<uint32_t>(ring_slot) % kVarcharAsyncSlots;
    hipStream_t stream = sess->lease.stream();
    TzdbEncodeWorkspaceSlot &ws = sess->lease.ws();

    // Wait only on this ring slot's prior wave event before reusing its staging/inner buffers.
    if (!sess->WaitSlotIdle(slot)) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    bool all_outer_none = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].validity_mode != TZDB_VAL_ALL_NULL &&
            chunks[i].uncompressed_bytes > 0u &&
            chunks[i].outer_codec != TENZZA_CODEC_NONE) {
            all_outer_none = false;
            break;
        }
    }

    std::vector<uint64_t> inner_offsets(num_chunks, 0ULL);
    const uint8_t *inner_dev_base = nullptr;
    bool host_hdr_ready = false;

    if (all_outer_none) {
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            if (c.validity_mode == TZDB_VAL_ALL_NULL || c.uncompressed_bytes == 0u) continue;
            if (c.compressed_bytes != c.uncompressed_bytes ||
                c.src_offset > src_total_bytes ||
                c.compressed_bytes > src_total_bytes - c.src_offset) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            inner_offsets[i] = c.src_offset;
        }
        inner_dev_base = d_src_buf;
        host_hdr_ready = (h_src_buf != nullptr);
    } else {
        auto &d_inner_slot = VarcharAsyncInnerSlotBuf(ws, slot);
        std::vector<ChunkOuterMeta> outer_meta(num_chunks);
        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                           c.outer_codec, c.validity_mode};
        }
        const int32_t outer_rc = DecompressOuterChunksToDevice(
            outer_meta, d_src_buf, src_total_bytes, /*src_is_device=*/true, stream, ws,
            d_inner_slot, inner_offsets, /*host_src_hint=*/h_src_buf);
        if (outer_rc != TENZZA_CODEC_OK) return outer_rc;
        if (h_src_buf == nullptr) {
            sess->ClearAllPending();
        }
        sess->lease.MarkStreamDirty();
        inner_dev_base = d_inner_slot.ptr;
        host_hdr_ready = false;
    }

    auto launch_wave = [&](bool host_parse, bool skip_hdr,
                           const std::vector<uint8_t> *h_all_hdrs,
                           uint32_t *wave_err_ptr,
                           VarcharBatchMetaOut *d_vmeta_out) -> int32_t {
        uint64_t total_bytes = 0ULL;
        uint64_t total_dict_entries = 0ULL;
        uint64_t total_rows = 0ULL;

        sess->sub_jobs.clear();
        sess->const_jobs.clear();
        sess->raw_jobs.clear();
        sess->fc_jobs.clear();
        uint32_t sub_row_tiles = 0u;
        uint32_t sub_byte_tiles = 0u;
        uint32_t const_row_tiles = 0u;
        uint32_t raw_row_tiles = 0u;
        uint32_t fc_row_tiles = 0u;
        uint32_t fc_group_tiles = 0u;

        for (uint32_t i = 0u; i < num_chunks; ++i) {
            const auto &c = chunks[i];
            const uint8_t bw = seg_bw[i];
            const uint64_t p_off = seg_packed_off[i];
            if ((p_off & 3ULL) != 0ULL) return TENZZA_CODEC_ERR_INVALID_ARG;

            TzdbVarcharDecodedRgMeta &meta = out_rg_meta[i];
            std::memset(&meta, 0, sizeof(meta));
            meta.row_start = c.row_start;
            meta.row_count = c.row_count;
            meta.bytes_off = total_bytes;
            meta.dict_ends_off = total_dict_entries;
            meta.codes_off = total_rows;
            meta.empty_code = TZDB_NO_EMPTY_CODE;

            const uint32_t bp_flags = 0x200u | (static_cast<uint32_t>(bw) << 16u);
            if (c.validity_mode == TZDB_VAL_ALL_NULL) {
                meta.dict_entries = 1u;
                meta.has_null = (c.row_count > 0u) ? 1u : 0u;
                meta.bytes_len = 0u;
                meta.bit_width = 0u;

                VarcharBatchJob job{};
                job.in_off = 0ULL;
                job.bytes_off = meta.bytes_off;
                job.dict_ends_off = meta.dict_ends_off;
                job.codes_off = p_off >> 2u;
                job.row_count = c.row_count;
                job.in_len = 0u;
                job.dict_entries = 1u;
                job.bytes_len = 0u;
                job.orig_idx = i;
                job.flags = static_cast<uint32_t>(TZDB_VAL_ALL_NULL) | bp_flags;
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                sess->const_jobs.push_back(job);

                total_dict_entries += 1u;
                total_rows += c.row_count;
                continue;
            }

            const uint32_t in_len = c.uncompressed_bytes;
            const uint8_t *h_hdr = nullptr;
            if (host_parse) {
                h_hdr = h_src_buf + inner_offsets[i];
            } else if (!skip_hdr && h_all_hdrs != nullptr) {
                h_hdr = h_all_hdrs->data() + static_cast<size_t>(i) * 32u;
            }
            uint32_t fc_ng = 0u;

            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharDictSubstreamHeader sh{};
                    std::memcpy(&sh, h_hdr, sizeof(sh));
                    const uint64_t codes_bytes =
                        static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(c.row_count);
                    if (sh.num_rows != c.row_count || sh.dict_entries == 0u ||
                        sh.code_bytes < 1u || sh.code_bytes > 3u) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    if (sh.ends_mode == 2u) {
                        const uint32_t ng =
                            (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                        const uint32_t exp_ends_bytes = ng * 8u;
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t fc_padded = tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
                        if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + fc_padded + codes_bytes > in_len) {
                            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        }
                    } else {
                        const uint32_t exp_ends_bytes =
                            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
                        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
                        const uint64_t bytes_padded = tzdb_align_up_u64(sh.total_dict_bytes, 8u);
                        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) ||
                            sh.ends_bytes != exp_ends_bytes ||
                            sizeof(sh) + ends_padded + bytes_padded + codes_bytes > in_len) {
                            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        }
                    }
                    meta.dict_entries = sh.dict_entries;
                    meta.empty_code = sh.empty_code;
                    meta.has_null = sh.has_null;
                    meta.bit_width = sh.code_bytes * 8u;
                    meta.bytes_len = sh.total_dict_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                if (skip_hdr) {
                    meta.dict_entries = 2u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharConstHeader ch{};
                    std::memcpy(&ch, h_hdr, sizeof(ch));
                    if (ch.num_rows != c.row_count || sizeof(ch) + ch.str_len + vbytes > in_len) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = 2u;
                    meta.empty_code = (ch.str_len == 0u) ? 1u : TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = 1u;
                    meta.bytes_len = ch.str_len;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                if (skip_hdr) {
                    meta.dict_entries = c.row_count + 1u;
                    meta.bytes_len = c.total_dict_bytes;
                } else {
                    const uint32_t vbytes = (c.validity_mode == TZDB_VAL_BITMASK)
                                                ? tzdb_valid_bitmask_bytes(c.row_count)
                                                : 0u;
                    if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharRawHeader rh{};
                    std::memcpy(&rh, h_hdr, sizeof(rh));
                    const uint64_t need =
                        sizeof(rh) + (static_cast<uint64_t>(c.row_count) + 1ULL) * 4ULL +
                        rh.total_bytes;
                    if (rh.num_rows != c.row_count || need + vbytes > in_len) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = c.row_count + 1u;
                    meta.empty_code = TZDB_NO_EMPTY_CODE;
                    meta.has_null = (c.validity_mode == TZDB_VAL_BITMASK) ? 1u : 0u;
                    meta.bit_width = tzdb_bits_required_u64(c.row_count);
                    meta.bytes_len = rh.total_bytes;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
                if (skip_hdr) {
                    meta.dict_entries = c.dict_entries;
                    meta.bytes_len = c.total_dict_bytes;
                    fc_ng = (c.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) /
                            TZDB_FC_RESTART_INTERVAL;
                } else {
                    if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    TzdbInnerVarcharFcDictHeader fh{};
                    std::memcpy(&fh, h_hdr, sizeof(fh));
                    if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    fc_ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
                    const uint64_t need = sizeof(fh) + static_cast<uint64_t>(fc_ng) * 8ULL +
                                          tzdb_align_up_u64(fh.fc_stream_bytes, 4u) +
                                          fh.codes_bytes;
                    if (need > in_len ||
                        fh.codes_bytes < tzdb_bitpack_bytes_u32(c.row_count, fh.bit_width)) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    meta.dict_entries = fh.dict_entries;
                    meta.empty_code = fh.empty_code;
                    meta.has_null = fh.has_null;
                    meta.bit_width = fh.bit_width;
                    meta.bytes_len = fh.total_dict_bytes;
                }
            } else {
                return TENZZA_CODEC_ERR_UNSUPPORTED;
            }

            const uint64_t max_allowed_entries =
                (bw == 0u) ? 1ULL : ((bw >= 32u) ? (1ULL << 32u) : (1ULL << bw));
            if (static_cast<uint64_t>(meta.dict_entries) > max_allowed_entries) {
                return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
            }

            VarcharBatchJob job{};
            job.in_off = inner_offsets[i];
            job.bytes_off = meta.bytes_off;
            job.dict_ends_off = meta.dict_ends_off;
            job.codes_off = p_off >> 2u;
            job.row_count = c.row_count;
            job.in_len = in_len;
            job.dict_entries = meta.dict_entries;
            job.bytes_len = meta.bytes_len;
            job.orig_idx = i;
            job.flags = static_cast<uint32_t>(c.validity_mode) | (skip_hdr ? 0x100u : 0u) | bp_flags;

            if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                const uint32_t rtiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t btiles =
                    (meta.bytes_len > 0u)
                        ? ((meta.bytes_len + kCopyTileBytes - 1u) / kCopyTileBytes)
                        : 0u;
                sub_row_tiles += rtiles;
                sub_byte_tiles += btiles;
                job.row_tile_end = sub_row_tiles;
                job.byte_tile_end = sub_byte_tiles;
                job.entry_tile_end = 0u;
                sess->sub_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                const_row_tiles += rtiles;
                job.row_tile_end = const_row_tiles;
                sess->const_jobs.push_back(job);
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                const uint32_t rtiles =
                    (c.row_count > 0u) ? ((c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows)
                                       : 1u;
                raw_row_tiles += rtiles;
                job.row_tile_end = raw_row_tiles;
                sess->raw_jobs.push_back(job);
            } else {
                const uint32_t rtiles = (c.row_count + kDecodeTileRows - 1u) / kDecodeTileRows;
                const uint32_t gtiles =
                    (fc_ng > 0u) ? ((fc_ng + kBlockThreads - 1u) / kBlockThreads) : 1u;
                fc_row_tiles += rtiles;
                fc_group_tiles += gtiles;
                job.row_tile_end = fc_row_tiles;
                job.group_tile_end = fc_group_tiles;
                sess->fc_jobs.push_back(job);
            }

            total_bytes = tzdb_align_up_u64(total_bytes + meta.bytes_len, 16u);
            total_dict_entries += meta.dict_entries;
            total_rows += c.row_count;
        }

        if (total_bytes > bytes_cap || total_dict_entries > dict_ends_cap) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        if (!weights_prezeroed && d_dict_weights != nullptr && total_dict_entries > 0u) {
            if (hipMemsetAsync(d_dict_weights, 0,
                               static_cast<size_t>(total_dict_entries) * sizeof(uint32_t),
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }

        sess->all_jobs.clear();
        auto append_vgroup = [&](const std::vector<VarcharBatchJob> &g) -> size_t {
            const size_t off = sess->all_jobs.size();
            sess->all_jobs.insert(sess->all_jobs.end(), g.begin(), g.end());
            return off;
        };
        const size_t off_sub = append_vgroup(sess->sub_jobs);
        const size_t off_const = append_vgroup(sess->const_jobs);
        const size_t off_raw = append_vgroup(sess->raw_jobs);
        const size_t off_fc = append_vgroup(sess->fc_jobs);

        VarcharBatchJob *d_slot_jobs =
            ws.d_varchar_jobs.ptr + static_cast<size_t>(slot) * sess->job_stride;
        if (!sess->all_jobs.empty()) {
            const size_t jobs_bytes = sess->all_jobs.size() * sizeof(VarcharBatchJob);
            uint8_t *h_slot =
                ws.h_pinned_in.ptr + static_cast<size_t>(slot) * sess->job_slot_bytes;
            std::memcpy(h_slot, sess->all_jobs.data(), jobs_bytes);
            if (hipMemcpyAsync(d_slot_jobs, h_slot, jobs_bytes, hipMemcpyHostToDevice, stream) !=
                hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
        }
        sess->lease.MarkStreamDirty();

        auto *d_packed_u32 = reinterpret_cast<uint32_t *>(d_packed_base);
        return LaunchVarcharAsyncWaveKernels(
            d_slot_jobs, off_sub, static_cast<uint32_t>(sess->sub_jobs.size()), sub_byte_tiles,
            sub_row_tiles, off_const, static_cast<uint32_t>(sess->const_jobs.size()),
            const_row_tiles, off_raw, static_cast<uint32_t>(sess->raw_jobs.size()), raw_row_tiles,
            off_fc, static_cast<uint32_t>(sess->fc_jobs.size()), fc_group_tiles, fc_row_tiles,
            inner_dev_base, d_bytes, d_dict_ends, d_packed_u32, d_dict_weights, d_vmeta_out,
            wave_err_ptr, stream);
    };

    if (host_hdr_ready) {
        // Fast async path: zero per-wave hipStreamSynchronize; track slot completion via event.
        const int32_t lrc =
            launch_wave(/*host_parse=*/true, /*skip_hdr=*/false, nullptr, ws.d_err.ptr, nullptr);
        if (lrc != TENZZA_CODEC_OK) return lrc;
        if (hipEventRecord(sess->slot_done[slot], stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        sess->slot_pending[slot] = true;
        return TENZZA_CODEC_OK;
    }

    // Compressed-outer path (e.g., GPU Zstd / LZ4): per-slot inner/meta buffers + per-stream event
    // synchronization (isolated to this non-blocking stream, zero cross-stream stalls).
    bool can_skip_hdr = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if (c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
            c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
            if (c.dict_entries == 0u || (c.dict_entries > 2u && c.total_dict_bytes == 0u)) {
                can_skip_hdr = false;
                break;
            }
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            if (c.dict_entries != 2u || c.total_dict_bytes > c.uncompressed_bytes) {
                can_skip_hdr = false;
                break;
            }
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            if (c.dict_entries != c.row_count + 1u || c.total_dict_bytes > c.uncompressed_bytes) {
                can_skip_hdr = false;
                break;
            }
        } else {
            return TENZZA_CODEC_ERR_UNSUPPORTED;
        }
    }

    std::vector<ChunkOuterMeta> outer_meta(num_chunks);
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        outer_meta[i] = ChunkOuterMeta{c.src_offset, c.compressed_bytes, c.uncompressed_bytes,
                                       c.outer_codec, c.validity_mode};
    }

    auto &d_vmeta_slot = VarcharAsyncMetaSlotBuf(ws, slot);
    const int max_passes = can_skip_hdr ? 2 : 1;
    std::vector<uint8_t> h_all_hdrs;
    std::vector<uint32_t> h_vmeta_raw;
    for (int pass = 0; pass < max_passes; ++pass) {
        const bool skip_hdr = (pass == 0 && can_skip_hdr);
        if (!skip_hdr) {
            h_all_hdrs.clear();
            if (!GatherBatch32BHeaders(outer_meta, inner_dev_base, inner_offsets, nullptr, stream,
                                       ws, h_all_hdrs)) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
            sess->ClearAllPending();
            sess->lease.ClearStreamDirty();
        }
        const size_t meta_u32_count =
            4u + (skip_hdr ? (static_cast<size_t>(num_chunks) * 4u) : 0u);
        if (!d_vmeta_slot.Ensure(meta_u32_count) ||
            hipMemsetAsync(d_vmeta_slot.ptr, 0, meta_u32_count * sizeof(uint32_t), stream) !=
                hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        uint32_t *d_wave_err = d_vmeta_slot.ptr;
        VarcharBatchMetaOut *d_vmeta_out =
            skip_hdr ? reinterpret_cast<VarcharBatchMetaOut *>(d_vmeta_slot.ptr + 4u) : nullptr;

        const int32_t lrc = launch_wave(/*host_parse=*/false, skip_hdr,
                                        skip_hdr ? nullptr : &h_all_hdrs, d_wave_err, d_vmeta_out);
        if (lrc != TENZZA_CODEC_OK) {
            if (skip_hdr && lrc == TENZZA_CODEC_ERR_OUTPUT_OVERFLOW) continue;
            return lrc;
        }

        const size_t meta_bytes = meta_u32_count * sizeof(uint32_t);
        const uint32_t *h_vmeta_ptr = nullptr;
        uint8_t *h_pinned_slot = nullptr;
        if (sess->meta_slot_bytes >= meta_bytes && ws.h_pinned_valid.ptr != nullptr) {
            h_pinned_slot =
                ws.h_pinned_valid.ptr + static_cast<size_t>(slot) * sess->meta_slot_bytes;
        } else if (meta_bytes <= kMaxPinnedStageBytes && ws.h_pinned_valid.Ensure(meta_bytes)) {
            h_pinned_slot = ws.h_pinned_valid.ptr;
        }

        if (h_pinned_slot != nullptr) {
            if (hipMemcpyAsync(h_pinned_slot, d_vmeta_slot.ptr, meta_bytes, hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipEventRecord(sess->slot_done[slot], stream) != hipSuccess ||
                hipEventSynchronize(sess->slot_done[slot]) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = reinterpret_cast<const uint32_t *>(h_pinned_slot);
        } else {
            h_vmeta_raw.resize(meta_u32_count);
            if (hipMemcpyAsync(h_vmeta_raw.data(), d_vmeta_slot.ptr, meta_bytes,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipEventRecord(sess->slot_done[slot], stream) != hipSuccess ||
                hipEventSynchronize(sess->slot_done[slot]) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            h_vmeta_ptr = h_vmeta_raw.data();
        }
        sess->ClearAllPending();
        sess->lease.ClearStreamDirty();
        if (out_did_sync) *out_did_sync = true;

        const uint32_t h_err = h_vmeta_ptr[0];
        if ((h_err & 1u) != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        if ((h_err & 2u) != 0u) {
            if (skip_hdr) continue;
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (skip_hdr) {
            const auto *h_vmeta =
                reinterpret_cast<const VarcharBatchMetaOut *>(h_vmeta_ptr + 4u);
            for (uint32_t i = 0u; i < num_chunks; ++i) {
                out_rg_meta[i].empty_code = h_vmeta[i].empty_code;
                out_rg_meta[i].has_null = static_cast<uint8_t>(h_vmeta[i].has_null);
                out_rg_meta[i].bit_width = h_vmeta[i].bit_width;
            }
        }
        return TENZZA_CODEC_OK;
    }
    return TENZZA_CODEC_ERR_CORRUPT_INPUT;
}

} // namespace tenzza::storage::internal
