// SPDX-License-Identifier: Apache-2.0
// GPU `.tzdb` (`TZDB0001`) pooled encoder/decoder workspaces, parallel prefix scan,
// outer micro-block framing (compress/decompress/staging), and module warmup/drain.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/tzdb_codec_internal.hpp"

namespace tenzza::storage::tzdb {

TzdbEncodeWorkspacePool &TzdbEncodeWorkspacePool::Instance() {
    // Immortal singleton avoids teardown ordering hazards with GPU runtime exit.
    static TzdbEncodeWorkspacePool *inst = new TzdbEncodeWorkspacePool();
    return *inst;
}

namespace {

// ============================================================================
// Portable Wave32/Wave64 Parallel Prefix Scan (Shared-Memory Hillis-Steele)
// ============================================================================

template <typename T>
__global__ void InclusiveBlockScan256Kernel(const T *in, T *out, T *block_sums, uint32_t n) {
    __shared__ T s[2][kBlockThreads];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + tid;

    int cur = 0;
    s[0][tid] = (idx < n) ? in[idx] : static_cast<T>(0);
    __syncthreads();

    for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
        const T v = s[cur][tid];
        s[1 - cur][tid] = (tid >= off) ? static_cast<T>(v + s[cur][tid - off]) : v;
        cur = 1 - cur;
        __syncthreads();
    }

    if (idx < n) {
        out[idx] = s[cur][tid];
    }
    if (tid == kBlockThreads - 1u && block_sums != nullptr) {
        block_sums[blockIdx.x] = s[cur][kBlockThreads - 1u];
    }
}

template <typename T>
__global__ void AddScannedBlockSumsKernel(T *data, const T *block_sums, uint32_t n) {
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b == 0u) return;
    const uint32_t idx = b * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx < n) {
        data[idx] = static_cast<T>(data[idx] + block_sums[b - 1u]);
    }
}

template <typename T>
__global__ void InclusiveToExclusiveKernel(const T *in_orig, const T *inc, T *exc, uint32_t n) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (idx < n) {
        exc[idx] = static_cast<T>(inc[idx] - in_orig[idx]);
    }
}

__global__ void ScatterCopyRegionsKernel(const CopyRegionDesc *regions, uint32_t num_regions,
                                         const uint8_t *src_base, uint8_t *dst_base) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t r = static_cast<uint32_t>(blockIdx.x); r < num_regions;
         r += static_cast<uint32_t>(gridDim.x)) {
        const CopyRegionDesc desc = regions[r];
        const uint8_t *s = src_base + desc.src_off;
        uint8_t *d = dst_base + desc.dst_off;
        if (desc.len >= 16u &&
            ((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 3u) == 0u) {
            const uint32_t words = desc.len >> 2u;
            const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s);
            uint32_t *d32 = reinterpret_cast<uint32_t *>(d);
            for (uint32_t w = tid; w < words; w += kBlockThreads) {
                d32[w] = s32[w];
            }
            const uint32_t tail = words << 2u;
            for (uint32_t i = tail + tid; i < desc.len; i += kBlockThreads) {
                d[i] = s[i];
            }
        } else {
            for (uint32_t i = tid; i < desc.len; i += kBlockThreads) {
                d[i] = s[i];
            }
        }
    }
}

__global__ void WriteU32PrefixesKernel(const U32PrefixWriteDesc *descs, uint32_t n,
                                       uint8_t *base) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * kBlockThreads + static_cast<uint32_t>(threadIdx.x);
    if (i >= n) return;
    const U32PrefixWriteDesc d = descs[i];
    uint8_t *p = base + d.byte_offset;
    p[0] = static_cast<uint8_t>(d.value & 0xFFu);
    p[1] = static_cast<uint8_t>((d.value >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((d.value >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((d.value >> 24u) & 0xFFu);
}

} // namespace

// Fully asynchronous workspace-backed inclusive scan (zero hipMalloc, zero intermediate syncs).
// Caller should ensure `d_scratch` has >= ComputeScanScratchElems(n) before launching a pipelined loop.
template <typename T>
bool RunGpuInclusiveScanAsync(const T *d_in, T *d_out, uint32_t n, ReusableDevBuf<T> &d_scratch,
                              hipStream_t stream) {
    if (n == 0u) return true;
    const uint32_t b0 = (n + kBlockThreads - 1u) / kBlockThreads;
    if (b0 == 1u) {
        InclusiveBlockScan256Kernel<T><<<1u, kBlockThreads, 0, stream>>>(d_in, d_out, nullptr, n);
        return hipGetLastError() == hipSuccess;
    }

    uint32_t lv_blocks[6];
    size_t lv_sum_off[6];
    size_t lv_scan_off[6];
    uint32_t num_levels = 0u;
    size_t cursor = 0u;
    uint32_t cur = n;
    while (cur > kBlockThreads && num_levels < 6u) {
        const uint32_t nb = (cur + kBlockThreads - 1u) / kBlockThreads;
        lv_blocks[num_levels] = nb;
        lv_sum_off[num_levels] = cursor;
        cursor += AlignUp64(static_cast<size_t>(nb));
        lv_scan_off[num_levels] = cursor;
        cursor += AlignUp64(static_cast<size_t>(nb));
        ++num_levels;
        cur = nb;
    }
    if (!d_scratch.Ensure(cursor)) return false;

    // Up-sweep: per-block inclusive scan + extract block totals.
    InclusiveBlockScan256Kernel<T><<<lv_blocks[0], kBlockThreads, 0, stream>>>(
        d_in, d_out, d_scratch.ptr + lv_sum_off[0], n);
    if (hipGetLastError() != hipSuccess) return false;

    for (uint32_t lv = 1u; lv < num_levels; ++lv) {
        InclusiveBlockScan256Kernel<T><<<lv_blocks[lv], kBlockThreads, 0, stream>>>(
            d_scratch.ptr + lv_sum_off[lv - 1u], d_scratch.ptr + lv_scan_off[lv - 1u],
            d_scratch.ptr + lv_sum_off[lv], lv_blocks[lv - 1u]);
        if (hipGetLastError() != hipSuccess) return false;
    }

    // Top level fits in 1 block (<= 256 elements).
    InclusiveBlockScan256Kernel<T><<<1u, kBlockThreads, 0, stream>>>(
        d_scratch.ptr + lv_sum_off[num_levels - 1u],
        d_scratch.ptr + lv_scan_off[num_levels - 1u], nullptr, lv_blocks[num_levels - 1u]);
    if (hipGetLastError() != hipSuccess) return false;

    // Down-sweep: propagate scanned block sums back to finer levels.
    for (int lv = static_cast<int>(num_levels) - 1; lv >= 1; --lv) {
        AddScannedBlockSumsKernel<T><<<lv_blocks[lv], kBlockThreads, 0, stream>>>(
            d_scratch.ptr + lv_scan_off[lv - 1u], d_scratch.ptr + lv_scan_off[lv],
            lv_blocks[lv - 1u]);
        if (hipGetLastError() != hipSuccess) return false;
    }
    AddScannedBlockSumsKernel<T><<<lv_blocks[0], kBlockThreads, 0, stream>>>(
        d_out, d_scratch.ptr + lv_scan_off[0], n);
    return hipGetLastError() == hipSuccess;
}

template <typename T>
bool RunGpuExclusiveScanAsync(const T *d_in, T *d_exc, T *d_inc_tmp, uint32_t n,
                              ReusableDevBuf<T> &d_scratch, hipStream_t stream) {
    if (n == 0u) return true;
    if (!RunGpuInclusiveScanAsync<T>(d_in, d_inc_tmp, n, d_scratch, stream)) return false;
    const uint32_t blocks = (n + kBlockThreads - 1u) / kBlockThreads;
    InclusiveToExclusiveKernel<T><<<blocks, kBlockThreads, 0, stream>>>(d_in, d_inc_tmp, d_exc, n);
    return hipGetLastError() == hipSuccess;
}

template bool RunGpuInclusiveScanAsync<uint32_t>(const uint32_t *d_in, uint32_t *d_out, uint32_t n,
                                                 ReusableDevBuf<uint32_t> &d_scratch,
                                                 hipStream_t stream);
template bool RunGpuExclusiveScanAsync<uint32_t>(const uint32_t *d_in, uint32_t *d_exc,
                                                 uint32_t *d_inc_tmp, uint32_t n,
                                                 ReusableDevBuf<uint32_t> &d_scratch,
                                                 hipStream_t stream);

void LaunchScatterCopyRegions(uint32_t grid, const CopyRegionDesc *regions, uint32_t num_regions,
                              const uint8_t *src_base, uint8_t *dst_base, hipStream_t stream) {
    ScatterCopyRegionsKernel<<<grid, kBlockThreads, 0, stream>>>(regions, num_regions, src_base,
                                                                 dst_base);
}

// Compresses one or more contiguous device inner payloads into outer-framed (or raw NONE)
// chunks in `h_out_buf` using 16 KiB parallel micro-blocks and single-pass AUTO compression.
int32_t CompressOuterChunksFromDevice(const uint8_t *d_inner_base, size_t d_inner_total_bytes,
                                      const std::vector<OuterChunkSlice> &slices,
                                      uint32_t outer_codec_pref, hipStream_t stream,
                                      TzdbEncodeWorkspaceSlot &ws,
                                      std::vector<uint8_t> &h_out_buf,
                                      std::vector<OuterChunkResult> &out_results) {
    const uint32_t num_chunks = static_cast<uint32_t>(slices.size());
    out_results.assign(num_chunks, OuterChunkResult{static_cast<uint8_t>(TENZZA_CODEC_NONE), 0u, 0u});
    h_out_buf.clear();

    if (num_chunks == 0u) return TENZZA_CODEC_OK;

    if (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE) {
        size_t total = 0u;
        uint32_t nonempty_cnt = 0u;
        uint32_t last_nonempty = 0u;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            out_results[c].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            out_results[c].compressed_bytes = slices[c].inner_bytes;
            out_results[c].dst_offset = total;
            total += slices[c].inner_bytes;
            if (slices[c].inner_bytes > 0u) {
                ++nonempty_cnt;
                last_nonempty = c;
            }
        }
        h_out_buf.resize(total);
        if (total == 0u) return TENZZA_CODEC_OK;
        if (nonempty_cnt == 1u) {
            if (hipMemcpyAsync(h_out_buf.data(), d_inner_base + slices[last_nonempty].inner_offset,
                               total, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            return TENZZA_CODEC_OK;
        }
        // Coalesce multiple chunks on GPU into one contiguous buffer, then single D2H.
        const size_t regs_bytes = static_cast<size_t>(nonempty_cnt) * sizeof(CopyRegionDesc);
        if (!ws.d_copy_regs.Ensure(nonempty_cnt) || !ws.d_outer_compact.Ensure(total) ||
            !ws.h_pinned.Ensure(regs_bytes)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        auto *h_regs = reinterpret_cast<CopyRegionDesc *>(ws.h_pinned.ptr);
        uint32_t ri = 0u;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            if (slices[c].inner_bytes == 0u) continue;
            h_regs[ri++] = CopyRegionDesc{slices[c].inner_offset, out_results[c].dst_offset,
                                          slices[c].inner_bytes, 0u};
        }
        if (hipMemcpyAsync(ws.d_copy_regs.ptr, h_regs, regs_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        const uint32_t gblocks = std::min<uint32_t>(nonempty_cnt, kMaxGridBlocks);
        ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
            ws.d_copy_regs.ptr, nonempty_cnt, d_inner_base, ws.d_outer_compact.ptr);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out_buf.data(), ws.d_outer_compact.ptr, total, hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        return TENZZA_CODEC_OK;
    }

    const bool is_auto = (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_AUTO);
    if (!is_auto && outer_codec_pref != TENZZA_TZDB_OUTER_PREF_LZ4_RAW &&
        outer_codec_pref != TENZZA_TZDB_OUTER_PREF_RANS_32 &&
        outer_codec_pref != TENZZA_TZDB_OUTER_PREF_LZ4_RANS) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }

    constexpr uint32_t kMinFrameOverhead =
        static_cast<uint32_t>(sizeof(TzdbOuterFrameHeader) + sizeof(TzdbOuterBlockDesc));

    // Build 16 KiB micro-block list across all eligible chunks.
    struct MbInfo {
        uint32_t chunk_idx;
        uint64_t src_off;
        uint32_t raw_len;
        bool rans_only;
    };
    std::vector<MbInfo> mbs;
    std::vector<uint32_t> chunk_mb_start(num_chunks, 0u);
    std::vector<uint32_t> chunk_mb_count(num_chunks, 0u);
    std::vector<uint32_t> lz4_mbs;
    std::vector<uint32_t> direct_rans_mbs;
    std::vector<uint32_t> explicit_mbs;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        chunk_mb_start[c] = static_cast<uint32_t>(mbs.size());
        const uint32_t in_bytes = slices[c].inner_bytes;
        if (in_bytes == 0u) continue;

        if (is_auto) {
            if (in_bytes < kOuterAutoMinBytes) continue;
            const uint8_t ic = slices[c].inner_codec;
            const bool rans_only = (ic == TZDB_INNER_FOR_BP || ic == TZDB_INNER_DELTA_FOR_BP ||
                                    ic == TZDB_INNER_DICT_BP);
            if (rans_only && in_bytes <= TZDB_RANS32_HEADER_BYTES + kMinFrameOverhead) {
                continue;
            }
            uint32_t rem = in_bytes;
            uint64_t off = slices[c].inner_offset;
            while (rem > 0u) {
                const uint32_t take = (rem > kOuterMicroblockBytes) ? kOuterMicroblockBytes : rem;
                const uint32_t mb_idx = static_cast<uint32_t>(mbs.size());
                mbs.push_back(MbInfo{c, off, take, rans_only});
                if (!rans_only) {
                    if (take > kMinFrameOverhead) {
                        lz4_mbs.push_back(mb_idx);
                    }
                } else {
                    if (take > TZDB_RANS32_HEADER_BYTES) {
                        direct_rans_mbs.push_back(mb_idx);
                    }
                }
                off += take;
                rem -= take;
            }
        } else {
            const uint32_t min_chunk =
                (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_LZ4_RAW)
                    ? kMinFrameOverhead
                    : (TZDB_RANS32_HEADER_BYTES + kMinFrameOverhead);
            if (in_bytes <= min_chunk) continue;
            const uint32_t min_mb =
                (outer_codec_pref == TENZZA_TZDB_OUTER_PREF_LZ4_RAW) ? 32u : TZDB_RANS32_HEADER_BYTES;
            uint32_t rem = in_bytes;
            uint64_t off = slices[c].inner_offset;
            while (rem > 0u) {
                const uint32_t take = (rem > kOuterMicroblockBytes) ? kOuterMicroblockBytes : rem;
                const uint32_t mb_idx = static_cast<uint32_t>(mbs.size());
                mbs.push_back(MbInfo{c, off, take, false});
                if (take > min_mb) {
                    explicit_mbs.push_back(mb_idx);
                }
                off += take;
                rem -= take;
            }
        }
        chunk_mb_count[c] = static_cast<uint32_t>(mbs.size()) - chunk_mb_start[c];
    }

    const uint32_t num_mbs = static_cast<uint32_t>(mbs.size());

    struct MbWin {
        uint8_t codec;
        uint32_t comp_len;
        bool from_cand;
        uint64_t src_off; // in ws.d_outer_cand if from_cand, else in d_inner_base
    };
    std::vector<MbWin> winners(num_mbs);
    for (uint32_t m = 0u; m < num_mbs; ++m) {
        winners[m] = MbWin{static_cast<uint8_t>(TENZZA_CODEC_NONE), mbs[m].raw_len, false, mbs[m].src_off};
    }

    if (is_auto && num_mbs > 0u) {
        // Pre-size single candidate arena so LZ4 outputs and RANS/LZ4_RANS outputs stay valid together.
        uint64_t lz4_arena_bytes = 0u;
        std::vector<uint64_t> lz4_slot_offs(lz4_mbs.size(), 0u);
        for (size_t k = 0u; k < lz4_mbs.size(); ++k) {
            lz4_slot_offs[k] = lz4_arena_bytes;
            lz4_arena_bytes += AlignUp64(4u + mbs[lz4_mbs[k]].raw_len);
        }
        uint64_t rans_arena_bytes = 0u;
        for (uint32_t m = 0u; m < num_mbs; ++m) {
            rans_arena_bytes += AlignUp64(mbs[m].raw_len);
        }
        const uint64_t total_cand_bytes = lz4_arena_bytes + rans_arena_bytes;
        if (total_cand_bytes > 0u && !ws.d_outer_cand.Ensure(static_cast<size_t>(total_cand_bytes))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }

        struct Lz4RansJob {
            uint32_t mb_idx;
            uint64_t lz4_slot_off;
            uint32_t lz4_len;
        };
        std::vector<Lz4RansJob> lz4_rans_jobs;

        // Pass 1: Run LZ4_RAW ONCE on LZ4-eligible micro-blocks (writing at slot_off + 4).
        if (!lz4_mbs.empty()) {
            const uint32_t nl = static_cast<uint32_t>(lz4_mbs.size());
            std::vector<TenzzaCodecCompressPageDesc> lz4_pages(nl);
            for (uint32_t k = 0u; k < nl; ++k) {
                const uint32_t m = lz4_mbs[k];
                lz4_pages[k].src_offset = mbs[m].src_off;
                lz4_pages[k].dst_offset = lz4_slot_offs[k] + 4u;
                lz4_pages[k].uncompressed_bytes = mbs[m].raw_len;
                lz4_pages[k].max_compressed_bytes = mbs[m].raw_len - 1u;
                lz4_pages[k].codec = TENZZA_CODEC_LZ4_RAW;
                lz4_pages[k].flags = 0u;
            }
            std::vector<uint32_t> comp_lens(nl, 0u);
            std::vector<int32_t> comp_stats(nl, TENZZA_CODEC_OK);
            const int32_t rc = tenzza_codec_compress_batch(
                lz4_pages.data(), nl, d_inner_base, d_inner_total_bytes, ws.d_outer_cand.ptr,
                static_cast<size_t>(lz4_arena_bytes),
                TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
                reinterpret_cast<void *>(stream), comp_lens.data(), comp_stats.data());
            if (rc == TENZZA_CODEC_ERR_DEVICE || rc == TENZZA_CODEC_ERR_INVALID_ARG ||
                rc == TENZZA_CODEC_ERR_UNSUPPORTED) {
                return rc;
            }

            lz4_rans_jobs.reserve(nl);
            for (uint32_t k = 0u; k < nl; ++k) {
                const uint32_t m = lz4_mbs[k];
                if (comp_stats[k] == TENZZA_CODEC_OK && comp_lens[k] < winners[m].comp_len) {
                    winners[m].codec = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);
                    winners[m].comp_len = comp_lens[k];
                    winners[m].from_cand = true;
                    winners[m].src_off = lz4_slot_offs[k] + 4u;
                    if (4u + comp_lens[k] > TZDB_RANS32_HEADER_BYTES && comp_lens[k] > 1u) {
                        lz4_rans_jobs.push_back(Lz4RansJob{m, lz4_slot_offs[k], comp_lens[k]});
                    }
                } else if (mbs[m].raw_len > TZDB_RANS32_HEADER_BYTES) {
                    // LZ4 found no savings; still give RANS_32 a single pass on raw bytes.
                    direct_rans_mbs.push_back(m);
                }
            }
        }

        uint64_t rans_cursor = 0u;
        uint8_t *d_rans_base = ws.d_outer_cand.ptr + lz4_arena_bytes;

        // Pass 2a: Run RANS_32 ONCE on the already-computed LZ4 outputs -> exact LZ4_RANS wire format!
        if (!lz4_rans_jobs.empty()) {
            const uint32_t nj = static_cast<uint32_t>(lz4_rans_jobs.size());
            const size_t pbytes = static_cast<size_t>(nj) * sizeof(U32PrefixWriteDesc);
            if (!ws.d_prefix_descs.Ensure(nj) || !ws.h_pinned.Ensure(pbytes)) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
            auto *h_pdesc = reinterpret_cast<U32PrefixWriteDesc *>(ws.h_pinned.ptr);
            std::vector<TenzzaCodecCompressPageDesc> lr_pages(nj);
            for (uint32_t j = 0u; j < nj; ++j) {
                const auto &job = lz4_rans_jobs[j];
                h_pdesc[j] = U32PrefixWriteDesc{job.lz4_slot_off, job.lz4_len, 0u};
                lr_pages[j].src_offset = job.lz4_slot_off;
                lr_pages[j].dst_offset = rans_cursor;
                lr_pages[j].uncompressed_bytes = 4u + job.lz4_len;
                lr_pages[j].max_compressed_bytes = job.lz4_len - 1u;
                lr_pages[j].codec = TENZZA_CODEC_RANS_32;
                lr_pages[j].flags = 0u;
                rans_cursor += AlignUp64(job.lz4_len);
            }
            if (hipMemcpyAsync(ws.d_prefix_descs.ptr, h_pdesc, pbytes, hipMemcpyHostToDevice,
                               stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            const uint32_t pblocks = (nj + kBlockThreads - 1u) / kBlockThreads;
            WriteU32PrefixesKernel<<<pblocks, kBlockThreads, 0, stream>>>(
                ws.d_prefix_descs.ptr, nj, ws.d_outer_cand.ptr);
            if (hipGetLastError() != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }

            std::vector<uint32_t> lr_lens(nj, 0u);
            std::vector<int32_t> lr_stats(nj, TENZZA_CODEC_OK);
            const int32_t rc = tenzza_codec_compress_batch(
                lr_pages.data(), nj, ws.d_outer_cand.ptr, static_cast<size_t>(lz4_arena_bytes),
                d_rans_base, static_cast<size_t>(rans_arena_bytes),
                TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
                reinterpret_cast<void *>(stream), lr_lens.data(), lr_stats.data());
            if (rc == TENZZA_CODEC_ERR_DEVICE || rc == TENZZA_CODEC_ERR_INVALID_ARG ||
                rc == TENZZA_CODEC_ERR_UNSUPPORTED) {
                return rc;
            }

            for (uint32_t j = 0u; j < nj; ++j) {
                const uint32_t m = lz4_rans_jobs[j].mb_idx;
                if (lr_stats[j] == TENZZA_CODEC_OK && lr_lens[j] < winners[m].comp_len) {
                    winners[m].codec = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RANS);
                    winners[m].comp_len = lr_lens[j];
                    winners[m].from_cand = true;
                    winners[m].src_off = lz4_arena_bytes + lr_pages[j].dst_offset;
                }
            }
        }

        // Pass 2b: Run RANS_32 ONCE on bitpacked integer micro-blocks (+ LZ4-overflowed micro-blocks).
        if (!direct_rans_mbs.empty()) {
            const uint32_t nr = static_cast<uint32_t>(direct_rans_mbs.size());
            std::vector<TenzzaCodecCompressPageDesc> dr_pages(nr);
            for (uint32_t j = 0u; j < nr; ++j) {
                const uint32_t m = direct_rans_mbs[j];
                dr_pages[j].src_offset = mbs[m].src_off;
                dr_pages[j].dst_offset = rans_cursor;
                dr_pages[j].uncompressed_bytes = mbs[m].raw_len;
                dr_pages[j].max_compressed_bytes = mbs[m].raw_len - 1u;
                dr_pages[j].codec = TENZZA_CODEC_RANS_32;
                dr_pages[j].flags = 0u;
                rans_cursor += AlignUp64(mbs[m].raw_len);
            }
            std::vector<uint32_t> dr_lens(nr, 0u);
            std::vector<int32_t> dr_stats(nr, TENZZA_CODEC_OK);
            const int32_t rc = tenzza_codec_compress_batch(
                dr_pages.data(), nr, d_inner_base, d_inner_total_bytes, d_rans_base,
                static_cast<size_t>(rans_arena_bytes),
                TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
                reinterpret_cast<void *>(stream), dr_lens.data(), dr_stats.data());
            if (rc == TENZZA_CODEC_ERR_DEVICE || rc == TENZZA_CODEC_ERR_INVALID_ARG ||
                rc == TENZZA_CODEC_ERR_UNSUPPORTED) {
                return rc;
            }
            for (uint32_t j = 0u; j < nr; ++j) {
                const uint32_t m = direct_rans_mbs[j];
                if (dr_stats[j] == TENZZA_CODEC_OK && dr_lens[j] < winners[m].comp_len) {
                    winners[m].codec = static_cast<uint8_t>(TENZZA_CODEC_RANS_32);
                    winners[m].comp_len = dr_lens[j];
                    winners[m].from_cand = true;
                    winners[m].src_off = lz4_arena_bytes + dr_pages[j].dst_offset;
                }
            }
        }
    } else if (!is_auto && !explicit_mbs.empty()) {
        const uint32_t ne = static_cast<uint32_t>(explicit_mbs.size());
        std::vector<TenzzaCodecCompressPageDesc> pages(ne);
        uint64_t cand_cursor = 0u;
        for (uint32_t k = 0u; k < ne; ++k) {
            const uint32_t m = explicit_mbs[k];
            pages[k].src_offset = mbs[m].src_off;
            pages[k].dst_offset = cand_cursor;
            pages[k].uncompressed_bytes = mbs[m].raw_len;
            pages[k].max_compressed_bytes = mbs[m].raw_len - 1u;
            pages[k].codec = static_cast<int32_t>(outer_codec_pref);
            pages[k].flags = 0u;
            cand_cursor += AlignUp64(mbs[m].raw_len);
        }
        if (!ws.d_outer_cand.Ensure(static_cast<size_t>(cand_cursor))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        std::vector<uint32_t> comp_lens(ne, 0u);
        std::vector<int32_t> comp_stats(ne, TENZZA_CODEC_OK);
        const int32_t rc = tenzza_codec_compress_batch(
            pages.data(), ne, d_inner_base, d_inner_total_bytes, ws.d_outer_cand.ptr,
            static_cast<size_t>(cand_cursor),
            TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE,
            reinterpret_cast<void *>(stream), comp_lens.data(), comp_stats.data());
        if (rc == TENZZA_CODEC_ERR_DEVICE || rc == TENZZA_CODEC_ERR_INVALID_ARG ||
            rc == TENZZA_CODEC_ERR_UNSUPPORTED) {
            return rc;
        }
        for (uint32_t k = 0u; k < ne; ++k) {
            const uint32_t m = explicit_mbs[k];
            if (comp_stats[k] == TENZZA_CODEC_OK && comp_lens[k] < winners[m].comp_len) {
                winners[m].codec = static_cast<uint8_t>(outer_codec_pref);
                winners[m].comp_len = comp_lens[k];
                winners[m].from_cand = true;
                winners[m].src_off = pages[k].dst_offset;
            }
        }
    }

    // Compute final chunk sizes and pack output buffer (single GPU gather + single D2H).
    size_t total_out_bytes = 0u;
    std::vector<bool> chunk_framed(num_chunks, false);
    std::vector<CopyRegionDesc> cand_copies;
    std::vector<CopyRegionDesc> raw_copies;
    uint64_t compact_cand_len = 0u;
    uint64_t compact_raw_len = 0u;

    struct PatchEntry {
        bool from_cand;
        uint64_t compact_off;
        uint64_t out_off;
        uint32_t len;
    };
    std::vector<PatchEntry> patches;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        out_results[c].dst_offset = total_out_bytes;
        const uint32_t raw_bytes = slices[c].inner_bytes;
        if (raw_bytes == 0u) {
            out_results[c].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            out_results[c].compressed_bytes = 0u;
            continue;
        }
        const uint32_t mb0 = chunk_mb_start[c];
        const uint32_t mbn = chunk_mb_count[c];
        uint64_t payload_sum = 0u;
        uint8_t dom_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        for (uint32_t j = 0u; j < mbn; ++j) {
            const MbWin &w = winners[mb0 + j];
            payload_sum += w.comp_len;
            if (w.codec == TENZZA_CODEC_LZ4_RANS) {
                dom_codec = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RANS);
            } else if (w.codec == TENZZA_CODEC_RANS_32 && dom_codec != TENZZA_CODEC_LZ4_RANS) {
                dom_codec = static_cast<uint8_t>(TENZZA_CODEC_RANS_32);
            } else if (w.codec == TENZZA_CODEC_LZ4_RAW && dom_codec == TENZZA_CODEC_NONE) {
                dom_codec = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);
            }
        }
        const uint64_t hdr_bytes =
            sizeof(TzdbOuterFrameHeader) + static_cast<uint64_t>(mbn) * sizeof(TzdbOuterBlockDesc);
        const uint64_t framed_total = hdr_bytes + payload_sum;

        if (mbn > 0u && dom_codec != TENZZA_CODEC_NONE &&
            framed_total < static_cast<uint64_t>(raw_bytes)) {
            chunk_framed[c] = true;
            out_results[c].outer_codec = dom_codec;
            out_results[c].compressed_bytes = static_cast<uint32_t>(framed_total);
            uint64_t out_pay_cursor = total_out_bytes + hdr_bytes;
            for (uint32_t j = 0u; j < mbn; ++j) {
                const MbWin &w = winners[mb0 + j];
                if (w.comp_len > 0u) {
                    if (w.from_cand) {
                        cand_copies.push_back(CopyRegionDesc{w.src_off, compact_cand_len, w.comp_len, 0u});
                        patches.push_back(PatchEntry{true, compact_cand_len, out_pay_cursor, w.comp_len});
                        compact_cand_len += w.comp_len;
                    } else {
                        raw_copies.push_back(CopyRegionDesc{w.src_off, compact_raw_len, w.comp_len, 0u});
                        patches.push_back(PatchEntry{false, compact_raw_len, out_pay_cursor, w.comp_len});
                        compact_raw_len += w.comp_len;
                    }
                    out_pay_cursor += w.comp_len;
                }
            }
            total_out_bytes += static_cast<size_t>(framed_total);
        } else {
            chunk_framed[c] = false;
            out_results[c].outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
            out_results[c].compressed_bytes = raw_bytes;
            raw_copies.push_back(
                CopyRegionDesc{slices[c].inner_offset, compact_raw_len, raw_bytes, 0u});
            patches.push_back(PatchEntry{false, compact_raw_len, total_out_bytes, raw_bytes});
            compact_raw_len += raw_bytes;
            total_out_bytes += static_cast<size_t>(raw_bytes);
        }
    }

    h_out_buf.assign(total_out_bytes, 0u);

    // Write frame headers on host.
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        if (!chunk_framed[c]) continue;
        const uint32_t mb0 = chunk_mb_start[c];
        const uint32_t mbn = chunk_mb_count[c];
        uint8_t *dst = h_out_buf.data() + out_results[c].dst_offset;

        TzdbOuterFrameHeader fhdr{};
        fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
        fhdr.num_blocks = mbn;
        fhdr.block_size = kOuterMicroblockBytes;
        fhdr.uncompressed_bytes = slices[c].inner_bytes;
        std::memcpy(dst, &fhdr, sizeof(fhdr));

        uint32_t pay_off = 0u;
        for (uint32_t j = 0u; j < mbn; ++j) {
            const MbWin &w = winners[mb0 + j];
            TzdbOuterBlockDesc bd{};
            bd.payload_offset = pay_off;
            bd.compressed_bytes = w.comp_len;
            bd.uncompressed_bytes = mbs[mb0 + j].raw_len;
            bd.codec = w.codec;
            std::memcpy(dst + sizeof(fhdr) + static_cast<size_t>(j) * sizeof(bd), &bd, sizeof(bd));
            pay_off += w.comp_len;
        }
    }

    // Gather both candidate and raw winning payloads into one compact buffer, then single D2H + sync.
    const uint64_t compact_total = compact_cand_len + compact_raw_len;
    if (compact_total > 0u) {
        const size_t n_cand = cand_copies.size();
        const size_t n_raw = raw_copies.size();
        const size_t n_all = n_cand + n_raw;
        const size_t regs_bytes = n_all * sizeof(CopyRegionDesc);
        if (!ws.d_copy_regs.Ensure(n_all) ||
            !ws.d_outer_compact.Ensure(static_cast<size_t>(compact_total)) ||
            !ws.h_pinned.Ensure(regs_bytes)) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        auto *h_regs = reinterpret_cast<CopyRegionDesc *>(ws.h_pinned.ptr);
        if (n_cand > 0u) {
            std::memcpy(h_regs, cand_copies.data(), n_cand * sizeof(CopyRegionDesc));
        }
        for (size_t i = 0u; i < n_raw; ++i) {
            CopyRegionDesc d = raw_copies[i];
            d.dst_off += compact_cand_len;
            h_regs[n_cand + i] = d;
        }
        if (hipMemcpyAsync(ws.d_copy_regs.ptr, h_regs, regs_bytes, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        if (n_cand > 0u) {
            const uint32_t gblocks = std::min<uint32_t>(static_cast<uint32_t>(n_cand), kMaxGridBlocks);
            ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                ws.d_copy_regs.ptr, static_cast<uint32_t>(n_cand), ws.d_outer_cand.ptr,
                ws.d_outer_compact.ptr);
        }
        if (n_raw > 0u) {
            const uint32_t gblocks = std::min<uint32_t>(static_cast<uint32_t>(n_raw), kMaxGridBlocks);
            ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
                ws.d_copy_regs.ptr + n_cand, static_cast<uint32_t>(n_raw), d_inner_base,
                ws.d_outer_compact.ptr);
        }
        if (hipGetLastError() != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }

        std::vector<uint8_t> h_compact_vec;
        uint8_t *h_compact_ptr = nullptr;
        if (compact_total <= (4ULL << 20) && ws.h_pinned_in.Ensure(static_cast<size_t>(compact_total))) {
            h_compact_ptr = ws.h_pinned_in.ptr;
        } else {
            h_compact_vec.resize(static_cast<size_t>(compact_total));
            h_compact_ptr = h_compact_vec.data();
        }
        if (hipMemcpyAsync(h_compact_ptr, ws.d_outer_compact.ptr,
                           static_cast<size_t>(compact_total), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }

        const uint8_t *cand_ptr = h_compact_ptr;
        const uint8_t *raw_ptr = h_compact_ptr + compact_cand_len;
        for (const auto &pe : patches) {
            const uint8_t *src =
                pe.from_cand ? (cand_ptr + pe.compact_off) : (raw_ptr + pe.compact_off);
            std::memcpy(h_out_buf.data() + pe.out_off, src, pe.len);
        }
    }

    return TENZZA_CODEC_OK;
}


// Batched 32-byte header gather: eliminates N per-RG synchronous D2H copies during GPU decode!
// If all non-empty chunks are already outer_codec==NONE on host, reads directly with 0 GPU syncs.
bool GatherBatch32BHeaders(const std::vector<ChunkOuterMeta> &chunks,
                           const uint8_t *inner_dev_base,
                           const std::vector<uint64_t> &inner_offsets,
                           const uint8_t *host_src_if_none,
                           hipStream_t stream,
                           TzdbEncodeWorkspaceSlot &ws,
                           std::vector<uint8_t> &h_hdrs_out) {
    const uint32_t n = static_cast<uint32_t>(chunks.size());
    h_hdrs_out.assign(static_cast<size_t>(n) * 32u, 0u);
    if (n == 0u) return true;

    if (host_src_if_none != nullptr) {
        for (uint32_t i = 0u; i < n; ++i) {
            const auto &ch = chunks[i];
            if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
            const uint32_t cn = (ch.uncompressed_bytes < 32u) ? ch.uncompressed_bytes : 32u;
            std::memcpy(h_hdrs_out.data() + static_cast<size_t>(i) * 32u,
                        host_src_if_none + ch.src_offset, cn);
        }
        return true;
    }

    std::vector<CopyRegionDesc> regs;
    regs.reserve(n);
    bool need_zero_stage = false;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) {
            need_zero_stage = true;
            continue;
        }
        const uint32_t cn = (ch.uncompressed_bytes < 32u) ? ch.uncompressed_bytes : 32u;
        if (cn < 32u) need_zero_stage = true;
        regs.push_back(CopyRegionDesc{inner_offsets[i], static_cast<uint64_t>(i) * 32ULL, cn, 0u});
    }
    if (regs.empty()) return true;

    const size_t total_hdr_bytes = static_cast<size_t>(n) * 32u;
    const size_t regs_bytes = regs.size() * sizeof(CopyRegionDesc);
    if (!ws.d_copy_regs.Ensure(regs.size()) || !ws.d_hdr_stage.Ensure(total_hdr_bytes) ||
        !ws.h_pinned.Ensure(std::max<size_t>(regs_bytes, total_hdr_bytes))) {
        return false;
    }
    std::memcpy(ws.h_pinned.ptr, regs.data(), regs_bytes);
    if ((need_zero_stage &&
         hipMemsetAsync(ws.d_hdr_stage.ptr, 0, total_hdr_bytes, stream) != hipSuccess) ||
        hipMemcpyAsync(ws.d_copy_regs.ptr, ws.h_pinned.ptr, regs_bytes, hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    const uint32_t gblocks = std::min<uint32_t>(static_cast<uint32_t>(regs.size()), kMaxGridBlocks);
    ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
        ws.d_copy_regs.ptr, static_cast<uint32_t>(regs.size()), inner_dev_base, ws.d_hdr_stage.ptr);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(ws.h_pinned.ptr, ws.d_hdr_stage.ptr, total_hdr_bytes, hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    std::memcpy(h_hdrs_out.data(), ws.h_pinned.ptr, total_hdr_bytes);
    return true;
}

int32_t DecompressOuterChunksToDevice(const std::vector<ChunkOuterMeta> &chunks,
                                      const uint8_t *src_buf, size_t src_total_bytes,
                                      bool src_is_device, hipStream_t stream,
                                      TzdbEncodeWorkspaceSlot &ws,
                                      ReusableDevBuf<uint8_t> &d_inner_out,
                                      std::vector<uint64_t> &out_inner_offsets,
                                      const uint8_t *host_src_hint) {
    const uint32_t n = static_cast<uint32_t>(chunks.size());
    out_inner_offsets.assign(n, 0u);

    uint64_t total_inner = 0u;
    std::vector<uint32_t> comp_indices;
    comp_indices.reserve(n);
    for (uint32_t i = 0u; i < n; ++i) {
        out_inner_offsets[i] = total_inner;
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) {
            continue;
        }
        if (ch.src_offset > src_total_bytes ||
            ch.compressed_bytes > src_total_bytes - ch.src_offset) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (ch.outer_codec == TENZZA_CODEC_NONE) {
            if (ch.compressed_bytes != ch.uncompressed_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
        } else {
            if (ch.compressed_bytes < sizeof(TzdbOuterFrameHeader)) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            comp_indices.push_back(i);
        }
        total_inner += AlignUp64(ch.uncompressed_bytes);
    }

    if (total_inner == 0u) return TENZZA_CODEC_OK;
    if (!d_inner_out.Ensure(static_cast<size_t>(total_inner))) {
        return TENZZA_CODEC_ERR_DEVICE;
    }

    // Batched outer-frame header & block-table gather when src is device-resident:
    // eliminates 2*N per-chunk synchronous D2H stalls (1 single D2H sync for <= 31 blocks/chunk,
    // plus at most 1 batched overflow gather for rare > 2 MiB chunks).
    constexpr uint32_t kInlineHdrBytes = 512u; // 16B header + up to 31 x 16B TzdbOuterBlockDesc
    std::vector<uint8_t> h_inline_hdrs;
    std::vector<int32_t> chunk_to_comp(n, -1);
    std::vector<TzdbOuterFrameHeader> comp_fhdrs(comp_indices.size());
    std::vector<uint8_t> h_ovf_tables;
    std::vector<uint64_t> comp_ovf_off(comp_indices.size(), UINT64_MAX);

    if (src_is_device && host_src_hint == nullptr && !comp_indices.empty()) {
        const uint32_t num_comp = static_cast<uint32_t>(comp_indices.size());
        std::vector<CopyRegionDesc> regs;
        regs.reserve(num_comp);
        for (uint32_t c = 0u; c < num_comp; ++c) {
            const uint32_t idx = comp_indices[c];
            chunk_to_comp[idx] = static_cast<int32_t>(c);
            const auto &ch = chunks[idx];
            const uint32_t take =
                (ch.compressed_bytes < kInlineHdrBytes) ? ch.compressed_bytes : kInlineHdrBytes;
            regs.push_back(CopyRegionDesc{
                ch.src_offset, static_cast<uint64_t>(c) * static_cast<uint64_t>(kInlineHdrBytes),
                take, 0u});
        }
        const size_t inline_total =
            static_cast<size_t>(num_comp) * static_cast<size_t>(kInlineHdrBytes);
        const size_t regs_bytes = regs.size() * sizeof(CopyRegionDesc);
        if (!ws.d_copy_regs.Ensure(regs.size()) || !ws.d_hdr_stage.Ensure(inline_total) ||
            !ws.h_pinned.Ensure(std::max<size_t>(regs_bytes, inline_total))) {
            return TENZZA_CODEC_ERR_DEVICE;
        }
        std::memcpy(ws.h_pinned.ptr, regs.data(), regs_bytes);
        if (hipMemcpyAsync(ws.d_copy_regs.ptr, ws.h_pinned.ptr, regs_bytes, hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        const uint32_t gblocks = std::min<uint32_t>(num_comp, kMaxGridBlocks);
        ScatterCopyRegionsKernel<<<gblocks, kBlockThreads, 0, stream>>>(
            ws.d_copy_regs.ptr, num_comp, src_buf, ws.d_hdr_stage.ptr);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(ws.h_pinned.ptr, ws.d_hdr_stage.ptr, inline_total,
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        h_inline_hdrs.resize(inline_total);
        std::memcpy(h_inline_hdrs.data(), ws.h_pinned.ptr, inline_total);

        std::vector<CopyRegionDesc> ovf_regs;
        uint64_t ovf_total = 0ULL;
        for (uint32_t c = 0u; c < num_comp; ++c) {
            const uint32_t idx = comp_indices[c];
            const auto &ch = chunks[idx];
            TzdbOuterFrameHeader fhdr{};
            std::memcpy(&fhdr,
                        h_inline_hdrs.data() +
                            static_cast<size_t>(c) * static_cast<size_t>(kInlineHdrBytes),
                        sizeof(fhdr));
            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                fhdr.uncompressed_bytes != ch.uncompressed_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            const uint64_t table_bytes =
                static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
            const uint64_t hdr_total = sizeof(TzdbOuterFrameHeader) + table_bytes;
            if (hdr_total > static_cast<uint64_t>(ch.compressed_bytes)) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            comp_fhdrs[c] = fhdr;
            if (hdr_total > static_cast<uint64_t>(kInlineHdrBytes)) {
                comp_ovf_off[c] = ovf_total;
                ovf_regs.push_back(CopyRegionDesc{
                    ch.src_offset + sizeof(TzdbOuterFrameHeader), ovf_total,
                    static_cast<uint32_t>(table_bytes), 0u});
                ovf_total += table_bytes;
            }
        }

        if (!ovf_regs.empty()) {
            const size_t ovf_regs_bytes = ovf_regs.size() * sizeof(CopyRegionDesc);
            const size_t ovf_total_sz = static_cast<size_t>(ovf_total);
            if (!ws.d_copy_regs.Ensure(ovf_regs.size()) || !ws.d_hdr_stage.Ensure(ovf_total_sz) ||
                !ws.h_pinned.Ensure(std::max<size_t>(ovf_regs_bytes, ovf_total_sz))) {
                return TENZZA_CODEC_ERR_DEVICE;
            }
            std::memcpy(ws.h_pinned.ptr, ovf_regs.data(), ovf_regs_bytes);
            if (hipMemcpyAsync(ws.d_copy_regs.ptr, ws.h_pinned.ptr, ovf_regs_bytes,
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            const uint32_t ovf_n = static_cast<uint32_t>(ovf_regs.size());
            const uint32_t ovf_grid = std::min<uint32_t>(ovf_n, kMaxGridBlocks);
            ScatterCopyRegionsKernel<<<ovf_grid, kBlockThreads, 0, stream>>>(
                ws.d_copy_regs.ptr, ovf_n, src_buf, ws.d_hdr_stage.ptr);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(ws.h_pinned.ptr, ws.d_hdr_stage.ptr, ovf_total_sz,
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                (void)hipGetLastError();
                return TENZZA_CODEC_ERR_DEVICE;
            }
            h_ovf_tables.resize(ovf_total_sz);
            std::memcpy(h_ovf_tables.data(), ws.h_pinned.ptr, ovf_total_sz);
        }
    }

    std::vector<TenzzaCodecPageDesc> pages;
    pages.reserve(n * 4u);

    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) {
            continue;
        }
        if (ch.outer_codec == TENZZA_CODEC_NONE) {
            TenzzaCodecPageDesc pd{};
            pd.src_offset = ch.src_offset;
            pd.dst_offset = out_inner_offsets[i];
            pd.compressed_bytes = ch.compressed_bytes;
            pd.expected_uncompressed_bytes = ch.uncompressed_bytes;
            pd.codec = TENZZA_CODEC_NONE;
            pd.flags = 0u;
            pages.push_back(pd);
            continue;
        }

        TzdbOuterFrameHeader fhdr{};
        const uint8_t *blocks_bytes = nullptr;
        if (src_is_device && host_src_hint == nullptr) {
            const uint32_t c = static_cast<uint32_t>(chunk_to_comp[i]);
            fhdr = comp_fhdrs[c];
            if (comp_ovf_off[c] != UINT64_MAX) {
                blocks_bytes = h_ovf_tables.data() + comp_ovf_off[c];
            } else {
                blocks_bytes = h_inline_hdrs.data() +
                               static_cast<size_t>(c) * static_cast<size_t>(kInlineHdrBytes) +
                               sizeof(TzdbOuterFrameHeader);
            }
        } else {
            const uint8_t *hdr_src = src_is_device ? host_src_hint : src_buf;
            std::memcpy(&fhdr, hdr_src + ch.src_offset, sizeof(fhdr));
            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                fhdr.uncompressed_bytes != ch.uncompressed_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            const uint64_t table_bytes =
                static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
            if (sizeof(TzdbOuterFrameHeader) + table_bytes >
                static_cast<uint64_t>(ch.compressed_bytes)) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            blocks_bytes = hdr_src + ch.src_offset + sizeof(TzdbOuterFrameHeader);
        }

        const uint64_t table_bytes =
            static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        const uint64_t hdr_total = sizeof(TzdbOuterFrameHeader) + table_bytes;
        const uint64_t pay_base = ch.src_offset + hdr_total;
        const uint64_t pay_avail = static_cast<uint64_t>(ch.compressed_bytes) - hdr_total;
        uint64_t dst_cursor = out_inner_offsets[i];
        uint64_t sum_uncomp = 0u;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd{};
            std::memcpy(&bd, blocks_bytes + static_cast<size_t>(b) * sizeof(TzdbOuterBlockDesc),
                        sizeof(bd));
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                static_cast<uint64_t>(bd.uncompressed_bytes) >
                    static_cast<uint64_t>(ch.uncompressed_bytes) - sum_uncomp) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            TenzzaCodecPageDesc pd{};
            pd.src_offset = pay_base + bd.payload_offset;
            pd.dst_offset = dst_cursor;
            pd.compressed_bytes = bd.compressed_bytes;
            pd.expected_uncompressed_bytes = bd.uncompressed_bytes;
            pd.codec = static_cast<int32_t>(bd.codec);
            pd.flags = 0u;
            pages.push_back(pd);
            dst_cursor += bd.uncompressed_bytes;
            sum_uncomp += bd.uncompressed_bytes;
        }
        if (sum_uncomp != static_cast<uint64_t>(ch.uncompressed_bytes)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
    }

    if (pages.empty()) return TENZZA_CODEC_OK;

    const uint32_t dec_flags =
        (src_is_device ? static_cast<uint32_t>(TENZZA_CODEC_FLAG_SRC_DEVICE) : 0u) | static_cast<uint32_t>(TENZZA_CODEC_FLAG_DST_DEVICE);
    return tenzza_codec_decompress_batch(pages.data(), static_cast<uint32_t>(pages.size()), src_buf,
                                        src_total_bytes, d_inner_out.ptr,
                                        static_cast<size_t>(total_inner), dec_flags,
                                        reinterpret_cast<void *>(stream), nullptr, nullptr);
}

// Single-H2D contiguous host staging when all non-empty chunks already have outer_codec == NONE
// on host: bypasses `tenzza_codec_decompress_batch` (zero extra kernels, zero intermediate sync).
int32_t StageAllNoneHostToDevice(const std::vector<ChunkOuterMeta> &chunks, const uint8_t *src_buf,
                                 size_t src_total_bytes, hipStream_t stream,
                                 TzdbEncodeWorkspaceSlot &ws, ReusableDevBuf<uint8_t> &d_inner_out,
                                 std::vector<uint8_t> &h_stage_fallback,
                                 std::vector<uint64_t> &out_inner_offsets) {
    const uint32_t n = static_cast<uint32_t>(chunks.size());
    out_inner_offsets.assign(n, 0ULL);

    uint64_t min_off = UINT64_MAX;
    uint64_t max_end = 0ULL;
    uint64_t sum_bytes = 0ULL;
    uint64_t packed_total = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
        if (ch.compressed_bytes != ch.uncompressed_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        if (ch.src_offset > src_total_bytes ||
            ch.compressed_bytes > src_total_bytes - ch.src_offset) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        if (ch.src_offset < min_off) min_off = ch.src_offset;
        const uint64_t end = ch.src_offset + static_cast<uint64_t>(ch.compressed_bytes);
        if (end > max_end) max_end = end;
        sum_bytes += static_cast<uint64_t>(ch.compressed_bytes);
        packed_total = tzdb_align_up_u64(packed_total, 8u) + static_cast<uint64_t>(ch.compressed_bytes);
    }

    if (sum_bytes == 0ULL) return TENZZA_CODEC_OK;
    if (src_buf == nullptr) return TENZZA_CODEC_ERR_INVALID_ARG;

    const uint64_t span = max_end - min_off;
    if (span <= sum_bytes + (64ULL << 10)) {
        const size_t span_sz = static_cast<size_t>(span);
        if (!d_inner_out.Ensure(span_sz)) return TENZZA_CODEC_ERR_DEVICE;
        const uint8_t *h_ptr = src_buf + min_off;
        if (span_sz <= kMaxPinnedStageBytes && ws.h_pinned_in.Ensure(span_sz)) {
            std::memcpy(ws.h_pinned_in.ptr, h_ptr, span_sz);
            h_ptr = ws.h_pinned_in.ptr;
        }
        if (hipMemcpyAsync(d_inner_out.ptr, h_ptr, span_sz, hipMemcpyHostToDevice, stream) !=
            hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_CODEC_ERR_DEVICE;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            const auto &ch = chunks[i];
            if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
            out_inner_offsets[i] = ch.src_offset - min_off;
        }
        return TENZZA_CODEC_OK;
    }

    const size_t packed_sz = static_cast<size_t>(packed_total);
    if (!d_inner_out.Ensure(packed_sz)) return TENZZA_CODEC_ERR_DEVICE;
    uint8_t *dst_stage = nullptr;
    if (packed_sz <= kMaxPinnedStageBytes && ws.h_pinned_in.Ensure(packed_sz)) {
        dst_stage = ws.h_pinned_in.ptr;
    } else {
        h_stage_fallback.resize(packed_sz);
        dst_stage = h_stage_fallback.data();
    }
    uint64_t cursor = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto &ch = chunks[i];
        if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.uncompressed_bytes == 0u) continue;
        cursor = tzdb_align_up_u64(cursor, 8u);
        out_inner_offsets[i] = cursor;
        std::memcpy(dst_stage + cursor, src_buf + ch.src_offset, ch.compressed_bytes);
        cursor += static_cast<uint64_t>(ch.compressed_bytes);
    }
    if (hipMemcpyAsync(d_inner_out.ptr, dst_stage, packed_sz, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    return TENZZA_CODEC_OK;
}

} // namespace tenzza::storage::tzdb

// ============================================================================
// Exported C API Implementation: GPU `.tzdb` Encoders & Decoders
// ============================================================================

extern "C" int32_t tenzza_tzdb_compress_outer_blob(const uint8_t *src_host,
                                                        uint32_t src_bytes,
                                                        uint32_t outer_codec_pref,
                                                        void *stream_opaque,
                                                        uint8_t *dst_host,
                                                        size_t dst_cap,
                                                        uint8_t *out_outer_codec,
                                                        uint32_t *out_compressed_bytes) {
    using namespace tenzza::storage::tzdb;
    if ((src_bytes > 0u && src_host == nullptr) || !out_outer_codec || !out_compressed_bytes) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (src_bytes == 0u) {
        *out_outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        *out_compressed_bytes = 0u;
        return TENZZA_CODEC_OK;
    }
    int dev = 0;
    if (!EnsureActiveDevice(&dev)) return TENZZA_CODEC_ERR_DEVICE;
    TzdbEncodeWorkspaceLease lease;
    if (!lease.Acquire(dev, stream_opaque)) return TENZZA_CODEC_ERR_DEVICE;
    hipStream_t stream = lease.stream();
    TzdbEncodeWorkspaceSlot &ws = lease.ws();

    if (!ws.d_in.Ensure(src_bytes)) return TENZZA_CODEC_ERR_DEVICE;
    if (hipMemcpyAsync(ws.d_in.ptr, src_host, src_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_CODEC_ERR_DEVICE;
    }
    lease.MarkStreamDirty();

    std::vector<OuterChunkSlice> slices = {OuterChunkSlice{0u, src_bytes, 0xFFu}};
    std::vector<uint8_t> h_out;
    std::vector<OuterChunkResult> results;
    const int32_t rc = CompressOuterChunksFromDevice(ws.d_in.ptr, src_bytes, slices,
                                                     outer_codec_pref, stream, ws, h_out, results);
    if (rc != TENZZA_CODEC_OK) return rc;
    lease.ClearStreamDirty();

    *out_outer_codec = results[0].outer_codec;
    *out_compressed_bytes = results[0].compressed_bytes;
    if (dst_host == nullptr || dst_cap < results[0].compressed_bytes) {
        return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    }
    if (results[0].compressed_bytes > 0u) {
        std::memcpy(dst_host, h_out.data(), results[0].compressed_bytes);
    }
    return TENZZA_CODEC_OK;
}

namespace tenzza::storage::internal {
namespace {
__global__ void WarmupTzdbCodecNoopKernel() {}
} // namespace
void WarmupTzdbCodecModule(hipStream_t stream) {
    WarmupTzdbCodecNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
    tenzza::storage::tzdb::WarmupTzdbDecodeFixedModule(stream);
    tenzza::storage::tzdb::WarmupTzdbDecodeVarcharModule(stream);
}

void DrainIdleTzdbCodecWorkspaces() {
    auto &pool = tenzza::storage::tzdb::TzdbEncodeWorkspacePool::Instance();
    uint32_t claimed_mask = 0u;
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        for (uint32_t i = 0u; i < tenzza::storage::tzdb::kTzdbPoolSlots; ++i) {
            if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id >= 0) {
                pool.busy_mask |= (1u << i);
                claimed_mask |= (1u << i);
            }
        }
    }
    if (claimed_mask == 0u) return;
    int saved_dev = -1;
    const bool had_dev = (hipGetDevice(&saved_dev) == hipSuccess);
    for (uint32_t i = 0u; i < tenzza::storage::tzdb::kTzdbPoolSlots; ++i) {
        if ((claimed_mask & (1u << i)) == 0u) continue;
        const int slot_dev = pool.slots[i].device_id;
        if (slot_dev >= 0) {
            int cur_dev = -1;
            if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev != slot_dev) {
                (void)hipSetDevice(slot_dev);
            }
            pool.slots[i].FreeDeviceWorkspaces();
        }
    }
    if (had_dev && saved_dev >= 0) {
        (void)hipSetDevice(saved_dev);
    }
    (void)hipGetLastError();
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        pool.busy_mask &= ~claimed_mask;
    }
}

} // namespace tenzza::storage::internal
