// SPDX-License-Identifier: Apache-2.0
// Apple Silicon Metal UMA Backend for TenzzaDB GPU-Based Scheduler (7 C ABI exports).
// Supports all 12 standalone `.tzdb` inner codecs, all 6 TzdbSubPageLayoutKind layouts,
// compressed outer frames (LZ4_RAW/RANS_32/LZ4_RANS/ZSTD), optional E3 predicates,
// DuckDB 1.3.0 exact aggregates, and deterministic Top-N (`limit_k > 0`) sorting.
// Uses MTLResourceStorageModeShared zero-DMA buffers with mandatory m8::flush() UMA fence.
// Strictly zero CUDA, HIP, Linux io_uring, syscall, cuFile, or gpu_compat includes.

#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {
using namespace tenzza::pipeline::gpu_sched;
constexpr uint32_t kMetalMaxFilterCols = 16u;
constexpr uint32_t kMetalMaxPayloadCols = 16u;
constexpr uint32_t kMetalMaxPreds = 32u;
constexpr uint32_t kMetalMaxGroupKeys = 4u;
constexpr uint32_t kMetalMaxAggs = 16u;

struct MetalSchedHandle {
    int32_t device_id = 0;
    TenzzaGpuSchedulerConfig cfg{};
    std::mutex mu;
    TenzzaGpuSchedulerStats last_stats{};
};

struct MetalSchedRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<MetalSchedHandle>> handles;
};

MetalSchedRegistry &GetMetalSchedRegistry() {
    static auto *reg = new MetalSchedRegistry();
    return *reg;
}

std::shared_ptr<MetalSchedHandle> LookupMetalHandle(uint64_t handle) {
    if (handle == 0ULL) return nullptr;
    auto &reg = GetMetalSchedRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.handles.find(handle);
    return (it == reg.handles.end()) ? nullptr : it->second;
}

bool IsUmaCancelled(uint64_t cancel_token_handle) noexcept {
    if (cancel_token_handle != 0ULL) {
        return tenzza_cancel_token_is_cancelled(cancel_token_handle) != 0;
    }
    return m8::cancelled();
}

bool PreadExact(int fd, uint64_t offset, uint64_t len, uint8_t *dst) noexcept {
    if (fd < 0) return false;
    uint64_t done = 0ULL;
    while (done < len) {
        const ssize_t n = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<uint64_t>(n);
    }
    return true;
}

struct MetalZstdFns {
    using DecompressFn = size_t (*)(void *, size_t, const void *, size_t);
    using IsErrorFn = unsigned (*)(size_t);
    DecompressFn decompress = nullptr;
    IsErrorFn is_error = nullptr;
};

const MetalZstdFns &GetMetalZstdFns() {
    static const MetalZstdFns fns = []() {
        MetalZstdFns r{};
        auto try_load = [&](void *h) -> bool {
            if (!h) return false;
            auto d = reinterpret_cast<MetalZstdFns::DecompressFn>(dlsym(h, "ZSTD_decompress"));
            auto e = reinterpret_cast<MetalZstdFns::IsErrorFn>(dlsym(h, "ZSTD_isError"));
            if (d && e) {
                r.decompress = d;
                r.is_error = e;
                return true;
            }
            return false;
        };
        if (try_load(RTLD_DEFAULT)) return r;
        const char *libs[] = {"libzstd.dylib", "libzstd.1.dylib", "libzstd.so.1", "libzstd.so"};
        for (const char *name : libs) {
            if (try_load(dlopen(name, RTLD_LAZY | RTLD_LOCAL))) return r;
        }
        return r;
    }();
    return fns;
}

bool DecompressOuterBlockUma(uint8_t outer_codec,
                             const uint8_t *src, uint32_t src_bytes,
                             uint8_t *dst, uint32_t expected_dst_bytes) {
    if (expected_dst_bytes == 0u) return src_bytes == 0u;
    if (outer_codec == TENZZA_CODEC_NONE) {
        if (src_bytes != expected_dst_bytes) return false;
        std::memcpy(dst, src, expected_dst_bytes);
        return true;
    }
    if (outer_codec == TENZZA_CODEC_SNAPPY || outer_codec == TENZZA_CODEC_LZ4_RAW ||
        outer_codec == TENZZA_CODEC_RANS_32 || outer_codec == TENZZA_CODEC_LZ4_RANS) {
        uint32_t actual = 0u;
        const int32_t rc = tenzza_cpu_block_decompress(
            static_cast<int32_t>(outer_codec), src, src_bytes, dst, expected_dst_bytes, &actual);
        return rc == TENZZA_CODEC_OK && actual == expected_dst_bytes;
    }
    if (outer_codec == TENZZA_CODEC_ZSTD) {
        const auto &z = GetMetalZstdFns();
        if (z.decompress && z.is_error) {
            const size_t r = z.decompress(dst, expected_dst_bytes, src, src_bytes);
            if (!z.is_error(r) && r == expected_dst_bytes) return true;
        }
        TenzzaCodecPageDesc pd{};
        pd.compressed_bytes = src_bytes;
        pd.expected_uncompressed_bytes = expected_dst_bytes;
        pd.codec = TENZZA_CODEC_ZSTD;
        uint32_t actual = 0u;
        int32_t st = 0;
        const int32_t rc = tenzza_codec_decompress_batch(
            &pd, 1u, src, src_bytes, dst, expected_dst_bytes,
            TENZZA_CODEC_FLAG_HOST_IO, nullptr, &actual, &st);
        return rc == TENZZA_CODEC_OK && st == TENZZA_CODEC_OK && actual == expected_dst_bytes;
    }
    return false;
}

struct MetalOuterFrameInfo {
    TzdbOuterFrameHeader hdr{};
    std::vector<TzdbOuterBlockDesc> blocks;
    std::vector<uint32_t> block_uncomp_offs;
    uint64_t data_base_off = 0ULL;
};

bool ParseOuterFrameHeaderUma(const TenzzaGpuSchedColChunkMeta &m, MetalOuterFrameInfo &out) {
    if (m.compressed_bytes < sizeof(TzdbOuterFrameHeader)) return false;
    if (!PreadExact(m.fd, m.file_offset, sizeof(TzdbOuterFrameHeader),
                    reinterpret_cast<uint8_t *>(&out.hdr))) {
        return false;
    }
    if (out.hdr.magic != TZDB_OUTER_FRAME_MAGIC || out.hdr.num_blocks == 0u ||
        out.hdr.num_blocks > 4096u) {
        return false;
    }
    const uint64_t desc_bytes =
        static_cast<uint64_t>(out.hdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    const uint64_t hdr_total = sizeof(TzdbOuterFrameHeader) + desc_bytes;
    if (hdr_total > m.compressed_bytes) return false;
    out.blocks.resize(out.hdr.num_blocks);
    if (!PreadExact(m.fd, m.file_offset + sizeof(TzdbOuterFrameHeader), desc_bytes,
                    reinterpret_cast<uint8_t *>(out.blocks.data()))) {
        return false;
    }
    if (!ValidateOuterFrameBlocks(out.hdr, out.blocks, m.compressed_bytes, m.uncompressed_bytes,
                                  hdr_total)) {
        return false;
    }
    out.block_uncomp_offs.resize(out.hdr.num_blocks, 0u);
    uint64_t acc = 0ULL;
    for (uint32_t b = 0u; b < out.hdr.num_blocks; ++b) {
        out.block_uncomp_offs[b] = static_cast<uint32_t>(acc);
        acc += out.blocks[b].uncompressed_bytes;
    }
    out.data_base_off = m.file_offset + hdr_total;
    return true;
}

bool ReadOuterBlockUma(const TenzzaGpuSchedColChunkMeta &m, const MetalOuterFrameInfo &fi,
                       uint32_t blk_idx, uint8_t *dst) {
    if (blk_idx >= fi.blocks.size()) return false;
    const TzdbOuterBlockDesc &bd = fi.blocks[blk_idx];
    if (bd.compressed_bytes == 0u && bd.uncompressed_bytes == 0u) return true;
    std::vector<uint8_t> comp(bd.compressed_bytes);
    if (!PreadExact(m.fd, fi.data_base_off + bd.payload_offset, bd.compressed_bytes,
                    comp.data())) {
        return false;
    }
    return DecompressOuterBlockUma(bd.codec, comp.data(), bd.compressed_bytes,
                                   dst, bd.uncompressed_bytes);
}

bool ReadAndDecodeWholeRgUma(const TenzzaGpuSchedColChunkMeta &m,
                             std::vector<uint8_t> &raw_out) {
    if (m.validity_mode == TZDB_VAL_ALL_NULL) {
        raw_out.assign(16u, 0u);
        return true;
    }
    if (m.outer_codec == TENZZA_CODEC_NONE) {
        raw_out.resize(m.compressed_bytes);
        if (!PreadExact(m.fd, m.file_offset, m.compressed_bytes, raw_out.data())) return false;
    } else {
        MetalOuterFrameInfo fi{};
        if (!ParseOuterFrameHeaderUma(m, fi)) return false;
        raw_out.assign(fi.hdr.uncompressed_bytes, 0u);
        for (uint32_t b = 0u; b < fi.hdr.num_blocks; ++b) {
            const uint32_t uoff = fi.block_uncomp_offs[b];
            const TzdbOuterBlockDesc &bd = fi.blocks[b];
            if (static_cast<uint64_t>(uoff) + bd.uncompressed_bytes > raw_out.size()) {
                return false;
            }
            if (!ReadOuterBlockUma(m, fi, b, raw_out.data() + uoff)) {
                return false;
            }
        }
    }
    return PreprocessWholeRgInPlace(raw_out, m.inner_codec, m.validity_mode, m.row_count,
                                    m.elem_bytes);
}

struct MetalSubPageCache {
    uint8_t eff_layout = TZDB_SP_LAYOUT_WHOLE_RG;
    bool prepared = false;
    MetalOuterFrameInfo outer_frame{};
    std::vector<uint8_t> cached_hdr;
    std::vector<uint8_t> cached_val_rg;
    uint32_t first_sp_blk = 0u;
    uint32_t plane_count = 0u;
};

bool PrepareSubPageCacheUma(const TenzzaGpuSchedColChunkMeta &m, uint8_t eff_layout,
                            uint32_t nsp, MetalSubPageCache &cache) {
    cache.eff_layout = eff_layout;
    cache.prepared = true;
    if (eff_layout == TZDB_SP_LAYOUT_WHOLE_RG) return true;

    const TzdbRgSubPageEntry &sp = m.subpage_entry;
    if (eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER ||
        eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
        cache.plane_count =
            (eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) ? ((sp.flags >> 8u) & 0xFFu) : 0u;
        const uint32_t hbytes =
            (m.inner_codec == TZDB_INNER_RAW_FIXED) ? 0u : sp.header_bytes;
        if (hbytes > 0u) {
            if (hbytes > m.compressed_bytes) return false;
            cache.cached_hdr.resize(hbytes);
            if (!PreadExact(m.fd, m.file_offset, hbytes, cache.cached_hdr.data())) return false;
            if (m.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
                !ExpandVarcharDictSubstreamHeaderIfNeeded(cache.cached_hdr)) {
                return false;
            }
        }
        return true;
    }

    if (eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && m.outer_codec == TENZZA_CODEC_NONE) {
        return true;
    }

    // Outer-compressed layouts: ALIGNED_OUTER_BLOCKS, ALIGNED_OUTER_PLANAR, VARCHAR_RAW_SPLIT.
    if (!ParseOuterFrameHeaderUma(m, cache.outer_frame)) return false;
    cache.first_sp_blk = sp.aux_u32;
    cache.plane_count =
        (eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) ? ((sp.flags >> 8u) & 0xFFu) : 1u;
    const uint32_t need_sp_blocks =
        (eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) ? (2u * nsp) : (cache.plane_count * nsp);
    if (cache.first_sp_blk + need_sp_blocks > cache.outer_frame.hdr.num_blocks) return false;

    if (eff_layout != TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && cache.first_sp_blk > 0u) {
        uint64_t hdr_end = 0ULL;
        for (uint32_t b = 0u; b < cache.first_sp_blk; ++b) {
            const uint32_t uoff = cache.outer_frame.block_uncomp_offs[b];
            const auto &bd = cache.outer_frame.blocks[b];
            hdr_end = std::max<uint64_t>(
                hdr_end, static_cast<uint64_t>(uoff) + bd.uncompressed_bytes);
        }
        cache.cached_hdr.assign(static_cast<size_t>(hdr_end), 0u);
        for (uint32_t b = 0u; b < cache.first_sp_blk; ++b) {
            const uint32_t uoff = cache.outer_frame.block_uncomp_offs[b];
            if (!ReadOuterBlockUma(m, cache.outer_frame, b, cache.cached_hdr.data() + uoff)) {
                return false;
            }
        }
        if (sp.header_bytes > 0u && sp.header_bytes < cache.cached_hdr.size()) {
            cache.cached_hdr.resize(sp.header_bytes);
        }
        if (m.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
            !ExpandVarcharDictSubstreamHeaderIfNeeded(cache.cached_hdr)) {
            return false;
        }
    }

    if (CodecHasTrailingValidityBitmask(m.inner_codec, m.validity_mode) &&
        (sp.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u) {
        const uint32_t vblk = cache.outer_frame.hdr.num_blocks - 1u;
        if (vblk < cache.first_sp_blk + need_sp_blocks) return false;
        const auto &vbd = cache.outer_frame.blocks[vblk];
        const uint32_t rg_val_bytes = tzdb_valid_bitmask_bytes(m.row_count);
        if (vbd.uncompressed_bytes < rg_val_bytes) return false;
        std::vector<uint8_t> tmp(vbd.uncompressed_bytes);
        if (!ReadOuterBlockUma(m, cache.outer_frame, vblk, tmp.data())) return false;
        const size_t tail_start = static_cast<size_t>(vbd.uncompressed_bytes - rg_val_bytes);
        cache.cached_val_rg.assign(tmp.begin() + static_cast<std::ptrdiff_t>(tail_start),
                                   tmp.end());
    }
    return true;
}

bool AssembleSubPageIntoUma(const TenzzaGpuSchedColChunkMeta &m, const MetalSubPageCache &cache,
                            uint32_t sp_local, uint32_t nsp, uint32_t rows_per_sp,
                            uint32_t rg_rows, uint8_t *dst, uint64_t dst_cap,
                            uint64_t &bytes_written_out) {
    const uint32_t r0 = sp_local * rows_per_sp;
    const uint32_t r1 = (sp_local + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
    const uint32_t sp_rows = (r1 > r0) ? (r1 - r0) : 0u;
    const TzdbRgSubPageEntry &sp = m.subpage_entry;
    const uint32_t vlen = CodecHasTrailingValidityBitmask(m.inner_codec, m.validity_mode)
                              ? SpValidBitmaskBytes(sp_rows)
                              : 0u;

    auto copy_outer_val = [&](uint32_t val_off) -> bool {
        if (vlen == 0u) return true;
        const size_t byte_off = static_cast<size_t>((sp_local * rows_per_sp) / 8u);
        if (byte_off + vlen > cache.cached_val_rg.size()) return false;
        std::memcpy(dst + val_off, cache.cached_val_rg.data() + byte_off, vlen);
        return true;
    };
    auto read_inner_val = [&](uint32_t val_off) -> bool {
        if (vlen == 0u) return true;
        const uint64_t foff =
            m.file_offset + sp.valid_offset + (static_cast<uint64_t>(sp_local) * rows_per_sp) / 8ULL;
        return PreadExact(m.fd, foff, vlen, dst + val_off);
    };

    AssembledSubPageHeader ah{};
    ah.magic = kAssembledSpMagic;
    ah.sp_rows = sp_rows;

    if (cache.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
        const uint32_t hlen = static_cast<uint32_t>(cache.cached_hdr.size());
        const uint32_t dlen = sp.sp_offsets[sp_local + 1u] - sp.sp_offsets[sp_local];
        if (!ValidateAssembledSubPage(m.inner_codec, m.elem_bytes, m.row_count, sp_rows,
                                      cache.cached_hdr.empty() ? nullptr : cache.cached_hdr.data(),
                                      hlen, dlen, sp_rows)) {
            return false;
        }
        const uint32_t doff = 32u + SpAlignUp8(hlen);
        const uint32_t voff = (vlen > 0u) ? SpAlignUp8(doff + dlen) : 0u;
        const uint64_t total = (vlen > 0u) ? (voff + vlen) : (doff + dlen);
        if (total > dst_cap) return false;
        ah.header_bytes = hlen;
        ah.data_offset = doff;
        ah.data_bytes = dlen;
        ah.valid_offset = voff;
        ah.aux_bytes = sp_rows;
        std::memcpy(dst, &ah, 32u);
        if (hlen > 0u) std::memcpy(dst + 32u, cache.cached_hdr.data(), hlen);
        if (dlen > 0u &&
            !PreadExact(m.fd, m.file_offset + sp.sp_offsets[sp_local], dlen, dst + doff)) {
            return false;
        }
        if (!read_inner_val(voff)) return false;
        bytes_written_out = total;
        return true;
    }

    if (cache.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
        const uint32_t blk_idx = cache.first_sp_blk + sp_local;
        const auto &bd = cache.outer_frame.blocks[blk_idx];
        const uint32_t hlen = static_cast<uint32_t>(cache.cached_hdr.size());
        const uint32_t dlen = bd.uncompressed_bytes;
        if (!ValidateAssembledSubPage(m.inner_codec, m.elem_bytes, m.row_count, sp_rows,
                                      cache.cached_hdr.empty() ? nullptr : cache.cached_hdr.data(),
                                      hlen, dlen, sp_rows)) {
            return false;
        }
        const uint32_t doff = 32u + SpAlignUp8(hlen);
        const uint32_t voff = (vlen > 0u) ? SpAlignUp8(doff + dlen) : 0u;
        const uint64_t total = (vlen > 0u) ? (voff + vlen) : (doff + dlen);
        if (total > dst_cap) return false;
        ah.header_bytes = hlen;
        ah.data_offset = doff;
        ah.data_bytes = dlen;
        ah.valid_offset = voff;
        ah.aux_bytes = sp_rows;
        std::memcpy(dst, &ah, 32u);
        if (hlen > 0u) std::memcpy(dst + 32u, cache.cached_hdr.data(), hlen);
        if (!ReadOuterBlockUma(m, cache.outer_frame, blk_idx, dst + doff)) return false;
        if (!copy_outer_val(voff)) return false;
        bytes_written_out = total;
        return true;
    }

    if (cache.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER) {
        const uint32_t hlen = static_cast<uint32_t>(cache.cached_hdr.size());
        const uint32_t dlen = cache.plane_count * sp_rows;
        if (!ValidateAssembledSubPage(m.inner_codec, m.elem_bytes, m.row_count, sp_rows,
                                      cache.cached_hdr.empty() ? nullptr : cache.cached_hdr.data(),
                                      hlen, dlen, sp_rows)) {
            return false;
        }
        const uint32_t doff = 32u + SpAlignUp8(hlen);
        const uint32_t voff = (vlen > 0u) ? SpAlignUp8(doff + dlen) : 0u;
        const uint64_t total = (vlen > 0u) ? (voff + vlen) : (doff + dlen);
        if (total > dst_cap) return false;
        ah.header_bytes = hlen;
        ah.data_offset = doff;
        ah.data_bytes = dlen;
        ah.valid_offset = voff;
        ah.aux_bytes = sp_rows;
        std::memcpy(dst, &ah, 32u);
        if (hlen > 0u) std::memcpy(dst + 32u, cache.cached_hdr.data(), hlen);
        for (uint32_t p = 0u; p < cache.plane_count; ++p) {
            const uint64_t p_off = m.file_offset + sp.sp_offsets[0] +
                                   static_cast<uint64_t>(p) * m.row_count + r0;
            if (!PreadExact(m.fd, p_off, sp_rows, dst + doff + p * sp_rows)) return false;
        }
        if (!read_inner_val(voff)) return false;
        bytes_written_out = total;
        return true;
    }

    if (cache.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
        const uint32_t hlen = static_cast<uint32_t>(cache.cached_hdr.size());
        const uint32_t dlen = cache.plane_count * sp_rows;
        if (!ValidateAssembledSubPage(m.inner_codec, m.elem_bytes, m.row_count, sp_rows,
                                      cache.cached_hdr.empty() ? nullptr : cache.cached_hdr.data(),
                                      hlen, dlen, sp_rows)) {
            return false;
        }
        const uint32_t doff = 32u + SpAlignUp8(hlen);
        const uint32_t voff = (vlen > 0u) ? SpAlignUp8(doff + dlen) : 0u;
        const uint64_t total = (vlen > 0u) ? (voff + vlen) : (doff + dlen);
        if (total > dst_cap) return false;
        ah.header_bytes = hlen;
        ah.data_offset = doff;
        ah.data_bytes = dlen;
        ah.valid_offset = voff;
        ah.aux_bytes = sp_rows;
        std::memcpy(dst, &ah, 32u);
        if (hlen > 0u) std::memcpy(dst + 32u, cache.cached_hdr.data(), hlen);
        for (uint32_t p = 0u; p < cache.plane_count; ++p) {
            const uint32_t blk_idx = cache.first_sp_blk + p * nsp + sp_local;
            if (cache.outer_frame.blocks[blk_idx].uncompressed_bytes != sp_rows) return false;
            if (!ReadOuterBlockUma(m, cache.outer_frame, blk_idx, dst + doff + p * sp_rows)) {
                return false;
            }
        }
        if (!copy_outer_val(voff)) return false;
        bytes_written_out = total;
        return true;
    }

    if (cache.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
        const uint32_t offs_bytes = (sp_rows + 1u) * 4u;
        if (!ValidateAssembledSubPage(m.inner_codec, m.elem_bytes, m.row_count, sp_rows,
                                      nullptr, 0u, offs_bytes, 0u)) {
            return false;
        }
        const uint32_t doff = 32u;
        if (m.outer_codec == TENZZA_CODEC_NONE) {
            const uint32_t slen = sp.sp_offsets[sp_local + 1u] - sp.sp_offsets[sp_local];
            const uint32_t soff = SpAlignUp8(doff + offs_bytes);
            const uint32_t voff = (vlen > 0u) ? SpAlignUp8(soff + slen) : 0u;
            const uint64_t total = (vlen > 0u) ? (voff + vlen) : (soff + slen);
            if (total > dst_cap) return false;
            ah.data_offset = doff;
            ah.data_bytes = offs_bytes;
            ah.aux_offset = soff;
            ah.aux_bytes = slen;
            ah.valid_offset = voff;
            std::memcpy(dst, &ah, 32u);
            if (!PreadExact(m.fd, m.file_offset + 16ULL + static_cast<uint64_t>(r0) * 4ULL,
                            offs_bytes, dst + doff)) {
                return false;
            }
            if (slen > 0u &&
                !PreadExact(m.fd, m.file_offset + sp.sp_offsets[sp_local], slen, dst + soff)) {
                return false;
            }
            if (!read_inner_val(voff)) return false;
            bytes_written_out = total;
            return true;
        }
        const uint32_t ob_idx = cache.first_sp_blk + sp_local;
        const uint32_t sb_idx = cache.first_sp_blk + nsp + sp_local;
        const auto &obd = cache.outer_frame.blocks[ob_idx];
        const auto &sbd = cache.outer_frame.blocks[sb_idx];
        if (obd.uncompressed_bytes != sp_rows * 4u &&
            obd.uncompressed_bytes != (sp_rows + 1u) * 4u) {
            return false;
        }
        const uint32_t slen = sbd.uncompressed_bytes;
        const uint32_t soff = SpAlignUp8(doff + offs_bytes);
        const uint32_t voff = (vlen > 0u) ? SpAlignUp8(soff + slen) : 0u;
        const uint64_t total = (vlen > 0u) ? (voff + vlen) : (soff + slen);
        if (total > dst_cap) return false;
        ah.data_offset = doff;
        ah.data_bytes = offs_bytes;
        ah.aux_offset = soff;
        ah.aux_bytes = slen;
        ah.valid_offset = voff;
        std::memcpy(dst, &ah, 32u);
        if (!ReadOuterBlockUma(m, cache.outer_frame, ob_idx, dst + doff)) return false;
        if (obd.uncompressed_bytes == sp_rows * 4u) {
            const uint32_t base_off = (sp_rows > 0u) ? SpReadU32Le(dst + doff) : 0u;
            SpWriteU32Le(dst + doff + static_cast<size_t>(sp_rows) * 4u, base_off + slen);
        }
        if (slen > 0u && !ReadOuterBlockUma(m, cache.outer_frame, sb_idx, dst + soff)) {
            return false;
        }
        if (!copy_outer_val(voff)) return false;
        bytes_written_out = total;
        return true;
    }

    return false;
}

CodecDecodeMeta MakeDecodeMetaUma(const TenzzaGpuSchedColChunkMeta &m, uint8_t eff_layout) noexcept {
    CodecDecodeMeta dm{};
    dm.row_count = m.row_count;
    dm.inner_codec = m.inner_codec;
    dm.validity_mode = m.validity_mode;
    dm.elem_bytes = m.elem_bytes;
    dm.is_signed = m.is_signed;
    dm.is_floating = m.is_floating;
    dm.layout_kind = eff_layout;
    return dm;
}

bool RgZoneMapMayMatchUma(const TenzzaGpuSchedScanAggDesc *desc, uint32_t rg) noexcept {
    for (uint32_t p = 0u; p < desc->num_preds; ++p) {
        const auto &pred = desc->preds[p];
        if (pred.e3_prog_or_null != nullptr) continue;
        const auto &fm = desc->filter_chunks[pred.col_slot * desc->num_rgs + rg];
        if (IsVarcharInnerCodec(fm.inner_codec)) {
            if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL &&
                fm.validity_mode == TZDB_VAL_ALL_NULL) {
                return false;
            }
            if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL &&
                fm.validity_mode == TZDB_VAL_ALL_VALID) {
                return false;
            }
            continue;
        }
        if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) {
            if (fm.validity_mode == TZDB_VAL_ALL_VALID ||
                (fm.has_zone_map != 0u && fm.null_count == 0ULL)) {
                return false;
            }
            continue;
        }
        if (fm.validity_mode == TZDB_VAL_ALL_NULL) return false;
        if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) continue;
        if (fm.has_zone_map == 0u) continue;
        const bool is_float = (pred.flags & kPredFlagIsFloat) != 0u;
        const bool is_uns = (pred.flags & kPredFlagIsUnsigned) != 0u;
        if (is_float) {
            if (tenzza::common::semantics::IsNaNF64(fm.min_f64) ||
                tenzza::common::semantics::IsNaNF64(fm.max_f64) ||
                tenzza::common::semantics::IsNaNF64(pred.lo_f64) ||
                (pred.op == TENZZA_GPUSCHED_PRED_BETWEEN &&
                 tenzza::common::semantics::IsNaNF64(pred.hi_f64))) {
                continue;
            }
            const uint64_t rmin = tenzza::common::semantics::DoubleTotalOrderKey(fm.min_f64);
            const uint64_t rmax = tenzza::common::semantics::DoubleTotalOrderKey(fm.max_f64);
            const uint64_t lok = tenzza::common::semantics::DoubleTotalOrderKey(pred.lo_f64);
            const uint64_t hik = tenzza::common::semantics::DoubleTotalOrderKey(pred.hi_f64);
            // Note: .tzdb float ZoneMaps exclude NaN from min_f64/max_f64 while DuckDB 1.3.0
            // orders NaN > +Inf, so GT and GE must NOT prune via max_f64!
            switch (pred.op) {
                case TENZZA_GPUSCHED_PRED_EQ: if (lok < rmin || lok > rmax) return false; break;
                case TENZZA_GPUSCHED_PRED_LT: if (rmin >= lok) return false; break;
                case TENZZA_GPUSCHED_PRED_LE: if (rmin > lok) return false; break;
                case TENZZA_GPUSCHED_PRED_BETWEEN: if (rmax < lok || rmin > hik) return false; break;
                default: break;
            }
        } else if (is_uns) {
            const uint64_t rmin = static_cast<uint64_t>(fm.min_i64);
            const uint64_t rmax = static_cast<uint64_t>(fm.max_i64);
            const uint64_t ulo = static_cast<uint64_t>(pred.lo_i64);
            const uint64_t uhi = static_cast<uint64_t>(pred.hi_i64);
            switch (pred.op) {
                case TENZZA_GPUSCHED_PRED_EQ: if (ulo < rmin || ulo > rmax) return false; break;
                case TENZZA_GPUSCHED_PRED_LT: if (rmin >= ulo) return false; break;
                case TENZZA_GPUSCHED_PRED_LE: if (rmin > ulo) return false; break;
                case TENZZA_GPUSCHED_PRED_GT: if (rmax <= ulo) return false; break;
                case TENZZA_GPUSCHED_PRED_GE: if (rmax < ulo) return false; break;
                case TENZZA_GPUSCHED_PRED_BETWEEN: if (rmax < ulo || rmin > uhi) return false; break;
                default: break;
            }
        } else {
            switch (pred.op) {
                case TENZZA_GPUSCHED_PRED_EQ:
                    if (pred.lo_i64 < fm.min_i64 || pred.lo_i64 > fm.max_i64) return false;
                    break;
                case TENZZA_GPUSCHED_PRED_LT: if (fm.min_i64 >= pred.lo_i64) return false; break;
                case TENZZA_GPUSCHED_PRED_LE: if (fm.min_i64 > pred.lo_i64) return false; break;
                case TENZZA_GPUSCHED_PRED_GT: if (fm.max_i64 <= pred.lo_i64) return false; break;
                case TENZZA_GPUSCHED_PRED_GE: if (fm.max_i64 < pred.lo_i64) return false; break;
                case TENZZA_GPUSCHED_PRED_BETWEEN:
                    if (fm.max_i64 < pred.lo_i64 || fm.min_i64 > pred.hi_i64) return false;
                    break;
                default: break;
            }
        }
    }
    return true;
}

bool EvalPredUma(const TenzzaGpuSchedPredSpec &pred, bool valid, int64_t iv, double fv,
                 uint64_t v_prefix8, bool is_varchar) noexcept {
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) return !valid;
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return valid;
    if (!valid) return false;
    const bool is_float = (pred.flags & kPredFlagIsFloat) != 0u;
    const bool is_uns = (pred.flags & kPredFlagIsUnsigned) != 0u;
    const bool use_pfx8 = is_varchar && ((pred.flags & kPredFlagVarcharPrefix8) != 0u);
    if (is_float && !is_varchar) {
        const uint64_t vk = tenzza::common::semantics::DoubleTotalOrderKey(fv);
        const uint64_t lok = tenzza::common::semantics::DoubleTotalOrderKey(pred.lo_f64);
        const uint64_t hik = tenzza::common::semantics::DoubleTotalOrderKey(pred.hi_f64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return vk == lok;
            case TENZZA_GPUSCHED_PRED_NE: return vk != lok;
            case TENZZA_GPUSCHED_PRED_LT: return vk < lok;
            case TENZZA_GPUSCHED_PRED_LE: return vk <= lok;
            case TENZZA_GPUSCHED_PRED_GT: return vk > lok;
            case TENZZA_GPUSCHED_PRED_GE: return vk >= lok;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return vk >= lok && vk <= hik;
            default: return false;
        }
    }
    if (is_uns || is_varchar) {
        const uint64_t uv = use_pfx8 ? v_prefix8 : static_cast<uint64_t>(iv);
        const uint64_t ulo = static_cast<uint64_t>(pred.lo_i64);
        const uint64_t uhi = static_cast<uint64_t>(pred.hi_i64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return uv == ulo;
            case TENZZA_GPUSCHED_PRED_NE: return uv != ulo;
            case TENZZA_GPUSCHED_PRED_LT: return uv < ulo;
            case TENZZA_GPUSCHED_PRED_LE: return uv <= ulo;
            case TENZZA_GPUSCHED_PRED_GT: return uv > ulo;
            case TENZZA_GPUSCHED_PRED_GE: return uv >= ulo;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return uv >= ulo && uv <= uhi;
            case TENZZA_GPUSCHED_PRED_IN_SET:
                for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
                    if (uv == static_cast<uint64_t>(pred.in_set_vals[i])) return true;
                }
                return false;
            default: return false;
        }
    }
    switch (pred.op) {
        case TENZZA_GPUSCHED_PRED_EQ: return iv == pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_NE: return iv != pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_LT: return iv < pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_LE: return iv <= pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_GT: return iv > pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_GE: return iv >= pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_BETWEEN: return iv >= pred.lo_i64 && iv <= pred.hi_i64;
        case TENZZA_GPUSCHED_PRED_IN_SET:
            for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
                if (iv == pred.in_set_vals[i]) return true;
            }
            return false;
        default: return false;
    }
}

int32_t InferMetalDType(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (m.is_floating != 0u) {
        return (m.elem_bytes == 4u) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
    }
    if (m.is_signed != 0u) {
        if (m.elem_bytes == 1u) return TENZZA_DTYPE_I8;
        if (m.elem_bytes == 2u) return TENZZA_DTYPE_I16;
        if (m.elem_bytes == 4u) return TENZZA_DTYPE_I32;
        return TENZZA_DTYPE_I64;
    }
    if (m.elem_bytes == 1u) return TENZZA_DTYPE_U8;
    if (m.elem_bytes == 2u) return TENZZA_DTYPE_U16;
    if (m.elem_bytes == 4u) return TENZZA_DTYPE_U32;
    return TENZZA_DTYPE_U64;
}

int32_t EvalE3PredMaskUma(const TenzzaExprProgramDesc *prog,
                          const TenzzaGpuSchedScanAggDesc *desc,
                          uint32_t rg, uint32_t rg_rows,
                          const std::vector<uint8_t *> &filter_ptrs,
                          std::vector<uint8_t> &row_mask) {
    const uint32_t n_in = prog->num_inputs;
    if (n_in > desc->num_filter_cols) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint32_t vwords = (rg_rows + 63u) / 64u;
    const size_t vbytes = static_cast<size_t>(vwords) * 8u;

    std::vector<void *> allocs;
    auto free_allocs = [&]() {
        for (void *p : allocs) {
            if (p != nullptr) tenzza_device_free(p, 0);
        }
        allocs.clear();
    };
    auto alloc_uma = [&](size_t bytes) -> void * {
        void *p = nullptr;
        if (tenzza_device_alloc(std::max<size_t>(bytes, 16u), &p, 0) != TENZZA_OK || !p) {
            return nullptr;
        }
        allocs.push_back(p);
        return p;
    };

    std::vector<TenzzaColumnView> views(n_in);
    for (uint32_t i = 0u; i < n_in; ++i) {
        const auto &fm = desc->filter_chunks[i * desc->num_rgs + rg];
        if (IsVarcharInnerCodec(fm.inner_codec)) {
            free_allocs();
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        const uint32_t eb = fm.elem_bytes;
        void *d_data = alloc_uma(static_cast<size_t>(rg_rows) * eb);
        void *d_val = alloc_uma(vbytes);
        if (!d_data || !d_val) {
            free_allocs();
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        std::memset(d_val, 0, vbytes);
        auto *val_bits = static_cast<uint64_t *>(d_val);
        auto *dst_bytes = static_cast<uint8_t *>(d_data);
        const CodecDecodeMeta dm = MakeDecodeMetaUma(fm, TZDB_SP_LAYOUT_WHOLE_RG);
        for (uint32_t r = 0u; r < rg_rows; ++r) {
            int64_t iv = 0LL;
            double fv = 0.0;
            uint64_t raw = 0ULL;
            if (DecodeSlotValue(filter_ptrs[i], dm, r, r, iv, fv, &raw, nullptr)) {
                val_bits[r >> 6u] |= (1ULL << (r & 63u));
                std::memcpy(dst_bytes + static_cast<size_t>(r) * eb, &raw, eb);
            } else {
                std::memset(dst_bytes + static_cast<size_t>(r) * eb, 0, eb);
            }
        }
        TenzzaColumnView v{};
        v.d_data = d_data;
        v.d_valid_bits = val_bits;
        v.row_count = rg_rows;
        v.dtype = InferMetalDType(fm);
        v.null_count = fm.null_count;
        views[i] = v;
    }

    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog->instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < n_in &&
            ins.result_type == TENZZA_DTYPE_BOOL) {
            const auto &fm = desc->filter_chunks[static_cast<size_t>(ins.src0_reg) * desc->num_rgs + rg];
            if (fm.elem_bytes == 1u && fm.is_floating == 0u && !IsVarcharInnerCodec(fm.inner_codec)) {
                views[ins.src0_reg].dtype = TENZZA_DTYPE_BOOL;
            }
        }
    }

    void *d_out_data = alloc_uma(rg_rows);
    void *d_out_val = alloc_uma(vbytes);
    if (!d_out_data || !d_out_val) {
        free_allocs();
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    TenzzaColumnView dst{};
    dst.d_data = d_out_data;
    dst.d_valid_bits = static_cast<uint64_t *>(d_out_val);
    dst.row_count = rg_rows;
    dst.dtype = TENZZA_DTYPE_BOOL;

    const int32_t rc = tenzza_expr_eval_vm(prog, views.data(), n_in, nullptr, 0u, &dst, 0);
    if (rc != TENZZA_EXPR_OK || !m8::flush()) {
        free_allocs();
        if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) return TENZZA_PRIM_ERR_OVERFLOW;
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED || rc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION ||
            rc == TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE) {
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        if (rc == TENZZA_EXPR_ERR_INVALID_ARG) return TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    const auto *out_b = static_cast<const uint8_t *>(d_out_data);
    const auto *out_v = static_cast<const uint64_t *>(d_out_val);
    for (uint32_t r = 0u; r < rg_rows; ++r) {
        const bool ok = (((out_v[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL) && (out_b[r] != 0u);
        if (!ok) row_mask[r] = 0u;
    }
    free_allocs();
    return TENZZA_PRIM_OK;
}

struct UmaGroupKey {
    uint32_t valid_mask = 0u;
    int64_t keys[kMetalMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};

    bool operator==(const UmaGroupKey &o) const noexcept {
        return valid_mask == o.valid_mask &&
               keys[0] == o.keys[0] && keys[1] == o.keys[1] &&
               keys[2] == o.keys[2] && keys[3] == o.keys[3];
    }
};

struct UmaGroupKeyHash {
    size_t operator()(const UmaGroupKey &k) const noexcept {
        uint64_t h = tzdb_mix64(k.valid_mask ^ 0x9E3779B97F4A7C15ULL);
        for (uint32_t i = 0u; i < kMetalMaxGroupKeys; ++i) {
            h = tzdb_mix64(h ^ static_cast<uint64_t>(k.keys[i]));
        }
        return static_cast<size_t>(h);
    }
};

struct UmaAggState {
    uint64_t lo = 0ULL;
    int64_t hi = 0LL;
    uint32_t non_null = 0u;
};

} // namespace

extern "C" {

int32_t tenzza_gpu_scheduler_probe(int32_t device_id, TenzzaGpuSchedulerCaps *caps_out) {
    if (caps_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(caps_out, 0, sizeof(*caps_out));
    if (device_id != 0) return TENZZA_PRIM_ERR_INVALID_ARG;
    id<MTLDevice> dev = m8::device();
    if (dev == nil) return TENZZA_PRIM_ERR_INVALID_ARG;

    caps_out->abi_version = TENZZA_PRIMITIVES_ABI_VERSION;
    caps_out->transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    caps_out->available = 1u;
    caps_out->mapped_ring_ok = 1u;
    caps_out->io_uring_ok = 0u;
    caps_out->uma_zero_dma = 1u;
    caps_out->gds_ok = 0u;
    const uint64_t rec = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]) / 4ULL;
    caps_out->recommended_pool_bytes = std::min<uint64_t>(rec, 512ULL << 20);
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_create(int32_t device_id,
                                    const TenzzaGpuSchedulerConfig *cfg,
                                    uint64_t *handle_out) {
    if (handle_out == nullptr || device_id != 0 || m8::device() == nil) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    *handle_out = 0ULL;
    auto inst = std::make_shared<MetalSchedHandle>();
    inst->device_id = device_id;
    if (cfg != nullptr) {
        inst->cfg = *cfg;
    } else {
        inst->cfg.enable_coalescing = 1u;
        inst->cfg.wave_budget_ms = 3u;
    }
    inst->last_stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;

    auto &reg = GetMetalSchedRegistry();
    const uint64_t h = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.handles[h] = std::move(inst);
    }
    *handle_out = h;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_destroy(uint64_t handle) {
    if (handle == 0ULL) return TENZZA_PRIM_OK;
    auto &reg = GetMetalSchedRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.handles.erase(handle);
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_stats(uint64_t handle, TenzzaGpuSchedulerStats *stats_out) {
    if (stats_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->mu);
    *stats_out = inst->last_stats;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_exec_sip_probe(uint64_t handle,
                                            const TenzzaGpuSchedSipProbeDesc *desc,
                                            TenzzaGpuSchedSipProbeResult *result_out) {
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

int32_t tenzza_gpu_scheduler_exec_spill_agg(uint64_t handle,
                                            const TenzzaGpuSchedSpillAggDesc *desc,
                                            TenzzaGpuSchedSpillAggResult *result_out) {
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

int32_t tenzza_gpu_scheduler_exec_scan_agg(uint64_t handle,
                                           const TenzzaGpuSchedScanAggDesc *desc,
                                           TenzzaGpuSchedScanAggResult *result_out) {
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    auto inst = LookupMetalHandle(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(inst->mu);
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;

    if (desc->max_groups == 0u || desc->max_groups > (1u << 26) ||
        desc->num_filter_cols > kMetalMaxFilterCols ||
        desc->num_payload_cols > kMetalMaxPayloadCols || desc->num_preds > kMetalMaxPreds ||
        desc->num_group_keys > kMetalMaxGroupKeys || desc->num_aggs == 0u ||
        desc->num_aggs > kMetalMaxAggs ||
        (desc->limit_k > 0u && desc->order_agg_slot >= desc->num_aggs) ||
        (desc->num_rgs > 0u && desc->num_filter_cols == 0u && desc->num_payload_cols == 0u)) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if ((desc->num_filter_cols > 0u && desc->filter_chunks == nullptr) ||
        (desc->num_payload_cols > 0u && desc->payload_chunks == nullptr) ||
        (desc->num_preds > 0u && desc->preds == nullptr) ||
        (desc->num_group_keys > 0u &&
         (desc->group_key_payload_slots == nullptr || desc->out_group_keys == nullptr)) ||
        desc->aggs == nullptr || desc->out_agg_lo == nullptr) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        if (desc->group_key_payload_slots[k] >= desc->num_payload_cols ||
            desc->out_group_keys[k] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    uint32_t dst_slot_mask = 0u;
    uint32_t order_agg_idx = 0u;
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        const uint32_t dslot = desc->aggs[a].dst_slot;
        if (dslot >= desc->num_aggs || ((dst_slot_mask >> dslot) & 1u) != 0u ||
            desc->out_agg_lo[dslot] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        dst_slot_mask |= (1u << dslot);
        if (dslot == desc->order_agg_slot) order_agg_idx = a;
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR &&
            desc->aggs[a].payload_col_slot >= desc->num_payload_cols) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    for (uint32_t p = 0u; p < desc->num_preds; ++p) {
        if (desc->preds[p].e3_prog_or_null != nullptr) {
            const auto *prog =
                static_cast<const TenzzaExprProgramDesc *>(desc->preds[p].e3_prog_or_null);
            if (prog->collation_is_non_binary != 0u || prog->num_instructions == 0u ||
                prog->output_dtype != TENZZA_DTYPE_BOOL ||
                prog->num_inputs > desc->num_filter_cols) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            continue;
        }
        if (desc->preds[p].col_slot >= desc->num_filter_cols) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (desc->preds[p].op == TENZZA_GPUSCHED_PRED_IN_SET &&
            desc->preds[p].in_set_count > 0u && desc->preds[p].in_set_vals == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }

    if (IsUmaCancelled(desc->cancel_token_handle)) {
        result_out->status = TENZZA_PRIM_ERR_CANCELLED;
        return TENZZA_PRIM_ERR_CANCELLED;
    }

    // Mandatory UMA coherence fence before inspecting shared Metal memory.
    if (!m8::flush()) {
        result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    // Empty input fast path (0 RGs).
    if (desc->num_rgs == 0u) {
        if (desc->num_group_keys == 0u) {
            result_out->out_group_count = 1ULL;
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                const uint32_t dslot = desc->aggs[a].dst_slot;
                const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                     desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
                desc->out_agg_lo[dslot][0] = 0ULL;
                if (desc->out_agg_hi != nullptr && desc->out_agg_hi[dslot] != nullptr) {
                    desc->out_agg_hi[dslot][0] = 0LL;
                }
                if (desc->out_agg_valid != nullptr && desc->out_agg_valid[dslot] != nullptr) {
                    desc->out_agg_valid[dslot][0] = is_cnt ? 1u : 0u;
                }
            }
        }
        result_out->status = TENZZA_PRIM_OK;
        return TENZZA_PRIM_OK;
    }

    auto resolve_rg_sp_layout = [&](uint32_t rg, uint32_t &rg_rows_out, uint32_t &rows_per_sp_out,
                                    uint32_t &nsp_out) {
        const TenzzaGpuSchedColChunkMeta &ref_m =
            (desc->num_filter_cols > 0u) ? desc->filter_chunks[rg] : desc->payload_chunks[rg];
        const TenzzaGpuSchedColChunkMeta *sp_ref_ptr = &ref_m;
        uint32_t best_nsp =
            (ref_m.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                ? static_cast<uint32_t>(ref_m.subpage_entry.num_subpages)
                : 0u;
        for (uint32_t pc = 0u; pc < desc->num_payload_cols; ++pc) {
            const auto &cand = desc->payload_chunks[pc * desc->num_rgs + rg];
            const uint32_t cn = cand.subpage_entry.num_subpages;
            if (cn > best_nsp && cn <= TZDB_SUBPAGES_PER_RG) {
                best_nsp = cn;
                sp_ref_ptr = &cand;
            }
        }
        rg_rows_out = ref_m.row_count;
        rows_per_sp_out = (sp_ref_ptr->subpage_entry.rows_per_sp > 0u)
                              ? sp_ref_ptr->subpage_entry.rows_per_sp
                              : TZDB_SUBPAGE_ROWS;
        nsp_out = (sp_ref_ptr->subpage_entry.num_subpages > 0u &&
                   sp_ref_ptr->subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                      ? sp_ref_ptr->subpage_entry.num_subpages
                      : std::min<uint32_t>(
                            TZDB_SUBPAGES_PER_RG,
                            std::max<uint32_t>(1u, (rg_rows_out + rows_per_sp_out - 1u) / rows_per_sp_out));
    };

    // Codec validation, effective layout resolution, and Oversized Chunk Pre-Check.
    uint64_t pool_need = 4096ULL;
    uint64_t max_single_io_bytes = 0ULL;
    std::vector<uint8_t> eff_payload_layouts(
        static_cast<size_t>(desc->num_payload_cols) * desc->num_rgs, TZDB_SP_LAYOUT_WHOLE_RG);

    for (uint32_t rg = 0u; rg < desc->num_rgs; ++rg) {
        uint32_t rg_rows = 0u;
        uint32_t rows_per_sp = TZDB_SUBPAGE_ROWS;
        uint32_t nsp = 1u;
        resolve_rg_sp_layout(rg, rg_rows, rows_per_sp, nsp);
        const uint32_t last_r0 = (nsp > 0u) ? (nsp - 1u) * rows_per_sp : 0u;
        const uint32_t last_rem = (last_r0 < rg_rows) ? (rg_rows - last_r0) : 0u;
        const uint32_t max_sp_rows =
            (nsp > 0u) ? std::max<uint32_t>(rows_per_sp, last_rem) : rg_rows;

        uint64_t rg_need = 0ULL;
        for (uint32_t fc = 0u; fc < desc->num_filter_cols; ++fc) {
            const auto &m = desc->filter_chunks[fc * desc->num_rgs + rg];
            if (!IsSupportedScanAggChunk(m)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            const uint64_t need = ComputeWholeRgSlotUpperBound(m);
            rg_need = tzdb_align_up_u64(rg_need + need, 16ULL);
            max_single_io_bytes = std::max<uint64_t>(max_single_io_bytes, need);
        }
        for (uint32_t pc = 0u; pc < desc->num_payload_cols; ++pc) {
            const auto &m = desc->payload_chunks[pc * desc->num_rgs + rg];
            if (!IsSupportedScanAggChunk(m)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            const uint8_t eff = ResolveEffectivePayloadLayout(m, nsp, rows_per_sp);
            eff_payload_layouts[pc * desc->num_rgs + rg] = eff;
            const uint64_t sp_slot = ComputeSubPageSlotUpperBound(m, eff, nsp, max_sp_rows);
            const uint64_t whole_slot = ComputeWholeRgSlotUpperBound(m);
            const uint64_t col_need =
                (eff == TZDB_SP_LAYOUT_WHOLE_RG)
                    ? whole_slot
                    : std::max<uint64_t>(whole_slot, sp_slot * static_cast<uint64_t>(nsp));
            rg_need = tzdb_align_up_u64(rg_need + col_need, 16ULL);
            max_single_io_bytes = std::max<uint64_t>(max_single_io_bytes, sp_slot);
        }
        pool_need = std::max<uint64_t>(pool_need, rg_need);
    }

    if (max_single_io_bytes > (60ULL << 20) ||
        (inst->cfg.vram_pool_budget_bytes > 0ULL && pool_need > inst->cfg.vram_pool_budget_bytes)) {
        result_out->status = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

    // Direct zero-DMA shared UMA MTLBuffer (MTLResourceStorageModeShared).
    id<MTLBuffer> shared_uma_buf =
        [m8::device() newBufferWithLength:static_cast<NSUInteger>(pool_need)
                                  options:MTLResourceStorageModeShared];
    if (shared_uma_buf == nil) {
        result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    uint8_t *uma_ptr = static_cast<uint8_t *>([shared_uma_buf contents]);

    std::vector<bool> agg_is_u64(desc->num_aggs, false);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR && desc->num_rgs > 0u) {
            const auto &pm0 = desc->payload_chunks[desc->aggs[a].payload_col_slot * desc->num_rgs];
            agg_is_u64[a] = (pm0.is_signed == 0u && pm0.is_floating == 0u && pm0.elem_bytes == 8u);
        }
    }

    std::unordered_map<UmaGroupKey, std::vector<UmaAggState>, UmaGroupKeyHash> groups;
    auto init_group_states = [&]() {
        std::vector<UmaAggState> s(desc->num_aggs);
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) {
                s[a].lo = agg_is_u64[a]
                              ? std::numeric_limits<uint64_t>::max()
                              : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            } else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) {
                s[a].lo = agg_is_u64[a]
                              ? 0ULL
                              : static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
            } else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 ||
                       desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64) {
                s[a].lo = kUnusedF64Sentinel;
            }
        }
        return s;
    };

    if (desc->num_group_keys == 0u) {
        groups.emplace(UmaGroupKey{}, init_group_states());
    }

    TenzzaGpuSchedulerStats qstats{};
    qstats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    qstats.vram_pool_bytes = pool_need;
    uint64_t matched_rows = 0ULL;

    auto finish_err = [&](int32_t code) -> int32_t {
        inst->last_stats = qstats;
        result_out->stats = qstats;
        result_out->status = code;
        return code;
    };

    for (uint32_t rg = 0u; rg < desc->num_rgs; ++rg) {
        if (IsUmaCancelled(desc->cancel_token_handle)) {
            return finish_err(TENZZA_PRIM_ERR_CANCELLED);
        }
        ++qstats.waves_executed;

        uint32_t rg_rows = 0u;
        uint32_t rows_per_sp = TZDB_SUBPAGE_ROWS;
        uint32_t nsp = 1u;
        resolve_rg_sp_layout(rg, rg_rows, rows_per_sp, nsp);

        if (desc->num_preds > 0u && !RgZoneMapMayMatchUma(desc, rg)) {
            qstats.subpages_skipped += nsp;
            continue;
        }

        std::vector<uint8_t *> filter_ptrs(desc->num_filter_cols, nullptr);
        uint64_t cursor = 0ULL;
        for (uint32_t fc = 0u; fc < desc->num_filter_cols; ++fc) {
            const auto &fm = desc->filter_chunks[fc * desc->num_rgs + rg];
            std::vector<uint8_t> decoded_rg;
            if (!ReadAndDecodeWholeRgUma(fm, decoded_rg)) {
                ++qstats.io_error_count;
                return finish_err(TENZZA_PRIM_ERR_IO);
            }
            if (cursor + decoded_rg.size() > pool_need) {
                return finish_err(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
            }
            filter_ptrs[fc] = uma_ptr + cursor;
            if (!decoded_rg.empty()) {
                std::memcpy(filter_ptrs[fc], decoded_rg.data(), decoded_rg.size());
            }
            cursor = tzdb_align_up_u64(cursor + decoded_rg.size(), 16ULL);
        }

        std::vector<uint8_t> row_mask(rg_rows, 1u);
        for (uint32_t p = 0u; p < desc->num_preds; ++p) {
            const auto &pred = desc->preds[p];
            if (pred.e3_prog_or_null != nullptr) {
                const auto *prog =
                    static_cast<const TenzzaExprProgramDesc *>(pred.e3_prog_or_null);
                const int32_t erc =
                    EvalE3PredMaskUma(prog, desc, rg, rg_rows, filter_ptrs, row_mask);
                if (erc != TENZZA_PRIM_OK) return finish_err(erc);
                continue;
            }
            const auto &fm = desc->filter_chunks[pred.col_slot * desc->num_rgs + rg];
            const CodecDecodeMeta fdm = MakeDecodeMetaUma(fm, TZDB_SP_LAYOUT_WHOLE_RG);
            const bool is_vc = IsVarcharInnerCodec(fm.inner_codec);
            for (uint32_t r = 0u; r < rg_rows; ++r) {
                if (row_mask[r] == 0u) continue;
                int64_t iv = 0LL;
                double fv = 0.0;
                uint64_t pfx8 = 0ULL;
                const bool v = DecodeSlotValue(filter_ptrs[pred.col_slot], fdm, r, r, iv, fv,
                                               nullptr, &pfx8);
                if (!EvalPredUma(pred, v, iv, fv, pfx8, is_vc)) {
                    row_mask[r] = 0u;
                }
            }
        }

        std::vector<uint32_t> hit_sps;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * rows_per_sp;
            const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
            uint32_t hits = 0u;
            for (uint32_t r = r0; r < r1; ++r) hits += row_mask[r];
            matched_rows += hits;
            if (hits == 0u) {
                ++qstats.subpages_skipped;
            } else {
                hit_sps.push_back(s);
            }
        }

        if (hit_sps.empty()) continue;
        if (desc->num_payload_cols == 0u && desc->num_group_keys == 0u) {
            auto &st = groups[UmaGroupKey{}];
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                    st[a].lo = matched_rows;
                }
            }
            continue;
        }

        qstats.subpages_read += hit_sps.size();
        if (inst->cfg.enable_coalescing != 0u && hit_sps.size() >= 2u) {
            for (size_t i = 1u; i < hit_sps.size(); ++i) {
                if (hit_sps[i] == hit_sps[i - 1u] + 1u) {
                    qstats.coalesced_ios += desc->num_payload_cols;
                }
            }
        }

        std::vector<std::vector<uint8_t *>> sp_col_ptrs(desc->num_payload_cols);
        std::vector<CodecDecodeMeta> payload_dms(desc->num_payload_cols);
        for (uint32_t pc = 0u; pc < desc->num_payload_cols; ++pc) {
            const auto &pm = desc->payload_chunks[pc * desc->num_rgs + rg];
            const uint8_t eff = eff_payload_layouts[pc * desc->num_rgs + rg];
            sp_col_ptrs[pc].resize(hit_sps.size(), nullptr);
            if (eff == TZDB_SP_LAYOUT_WHOLE_RG) {
                std::vector<uint8_t> decoded_rg;
                if (!ReadAndDecodeWholeRgUma(pm, decoded_rg)) {
                    ++qstats.io_error_count;
                    return finish_err(TENZZA_PRIM_ERR_IO);
                }
                if (cursor + decoded_rg.size() > pool_need) {
                    return finish_err(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
                }
                uint8_t *dst = uma_ptr + cursor;
                if (!decoded_rg.empty()) std::memcpy(dst, decoded_rg.data(), decoded_rg.size());
                cursor = tzdb_align_up_u64(cursor + decoded_rg.size(), 16ULL);
                for (size_t hi = 0u; hi < hit_sps.size(); ++hi) sp_col_ptrs[pc][hi] = dst;
                payload_dms[pc] = MakeDecodeMetaUma(pm, TZDB_SP_LAYOUT_WHOLE_RG);
            } else {
                MetalSubPageCache cache{};
                if (!PrepareSubPageCacheUma(pm, eff, nsp, cache)) {
                    ++qstats.io_error_count;
                    return finish_err(TENZZA_PRIM_ERR_IO);
                }
                payload_dms[pc] = MakeDecodeMetaUma(pm, eff);
                for (size_t hi = 0u; hi < hit_sps.size(); ++hi) {
                    uint8_t *dst = uma_ptr + cursor;
                    uint64_t written = 0ULL;
                    if (!AssembleSubPageIntoUma(pm, cache, hit_sps[hi], nsp, rows_per_sp, rg_rows,
                                                dst, pool_need - cursor, written)) {
                        ++qstats.io_error_count;
                        return finish_err(TENZZA_PRIM_ERR_IO);
                    }
                    sp_col_ptrs[pc][hi] = dst;
                    cursor = tzdb_align_up_u64(cursor + written, 16ULL);
                }
            }
        }

        for (size_t hi = 0u; hi < hit_sps.size(); ++hi) {
            const uint32_t s = hit_sps[hi];
            const uint32_t r0 = s * rows_per_sp;
            const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
            for (uint32_t r = r0; r < r1; ++r) {
                if (row_mask[r] == 0u) continue;
                UmaGroupKey gk{};
                for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
                    const uint32_t pc = desc->group_key_payload_slots[k];
                    int64_t kv = 0LL;
                    double kfv = 0.0;
                    if (DecodeSlotValue(sp_col_ptrs[pc][hi], payload_dms[pc], r, r - r0, kv, kfv)) {
                        gk.keys[k] = kv;
                        gk.valid_mask |= (1u << k);
                    }
                }
                auto it = groups.find(gk);
                if (it == groups.end()) {
                    if (groups.size() >= desc->max_groups) {
                        return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
                    }
                    it = groups.emplace(gk, init_group_states()).first;
                }
                auto &ag = it->second;
                for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                    const auto &as = desc->aggs[a];
                    if (as.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                        ++ag[a].lo;
                        continue;
                    }
                    const uint32_t pc = as.payload_col_slot;
                    const auto &pm = desc->payload_chunks[pc * desc->num_rgs + rg];
                    int64_t iv = 0LL;
                    double fv = 0.0;
                    if (!DecodeSlotValue(sp_col_ptrs[pc][hi], payload_dms[pc], r, r - r0, iv, fv)) {
                        continue;
                    }
                    ++ag[a].non_null;
                    switch (as.agg_op) {
                        case TENZZA_GPUSCHED_AGG_COUNT_COL:
                            ++ag[a].lo;
                            break;
                        case TENZZA_GPUSCHED_AGG_SUM_I128: {
                            const uint64_t prev = ag[a].lo;
                            const uint64_t add = static_cast<uint64_t>(iv);
                            ag[a].lo += add;
                            if (ag[a].lo < prev) ++ag[a].hi;
                            if (pm.is_signed != 0u && iv < 0LL) --ag[a].hi;
                            break;
                        }
                        case TENZZA_GPUSCHED_AGG_SUM_F64: {
                            const double next = tenzza::common::semantics::CanonicalizeNaNF64(
                                tenzza::common::semantics::BitsToDouble(ag[a].lo) + fv);
                            ag[a].lo = tenzza::common::semantics::DoubleToBits(next);
                            break;
                        }
                        case TENZZA_GPUSCHED_AGG_MIN_I64:
                            if (agg_is_u64[a]) {
                                if (static_cast<uint64_t>(iv) < ag[a].lo) {
                                    ag[a].lo = static_cast<uint64_t>(iv);
                                }
                            } else if (iv < static_cast<int64_t>(ag[a].lo)) {
                                ag[a].lo = static_cast<uint64_t>(iv);
                            }
                            break;
                        case TENZZA_GPUSCHED_AGG_MAX_I64:
                            if (agg_is_u64[a]) {
                                if (static_cast<uint64_t>(iv) > ag[a].lo) {
                                    ag[a].lo = static_cast<uint64_t>(iv);
                                }
                            } else if (iv > static_cast<int64_t>(ag[a].lo)) {
                                ag[a].lo = static_cast<uint64_t>(iv);
                            }
                            break;
                        case TENZZA_GPUSCHED_AGG_MIN_F64:
                        case TENZZA_GPUSCHED_AGG_MAX_F64: {
                            const double canon = tenzza::common::semantics::CanonicalizeNaNF64(fv);
                            const uint64_t nb = tenzza::common::semantics::DoubleToBits(canon);
                            if (ag[a].lo == kUnusedF64Sentinel) {
                                ag[a].lo = nb;
                            } else {
                                const uint64_t nk =
                                    tenzza::common::semantics::DoubleSignPreservingOrderKey(canon);
                                const uint64_t ck =
                                    tenzza::common::semantics::DoubleSignPreservingOrderKey(
                                        tenzza::common::semantics::BitsToDouble(ag[a].lo));
                                const bool is_max = (as.agg_op == TENZZA_GPUSCHED_AGG_MAX_F64);
                                if (is_max ? (nk > ck) : (nk < ck)) ag[a].lo = nb;
                            }
                            break;
                        }
                        default:
                            break;
                    }
                }
            }
        }
    }

    // Mandatory UMA coherence fence before publishing results.
    if (!m8::flush()) {
        return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    }

    // Materialize flat group rows, applying deterministic DuckDB 1.3.0 Top-N if limit_k > 0.
    std::vector<const std::pair<const UmaGroupKey, std::vector<UmaAggState>> *> flat;
    flat.reserve(groups.size());
    for (const auto &entry : groups) flat.push_back(&entry);

    std::vector<uint32_t> emit_order(flat.size());
    for (size_t i = 0u; i < flat.size(); ++i) emit_order[i] = static_cast<uint32_t>(i);

    if (desc->limit_k > 0u && !flat.empty()) {
        const auto &ord_spec = desc->aggs[order_agg_idx];
        const bool ord_is_cnt = (ord_spec.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                 ord_spec.agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
        bool ord_signed = true;
        bool ord_u64 = false;
        if (!ord_is_cnt && desc->num_rgs > 0u) {
            const auto &pm0 = desc->payload_chunks[ord_spec.payload_col_slot * desc->num_rgs];
            ord_signed = (pm0.is_signed != 0u);
            ord_u64 = (pm0.is_signed == 0u && pm0.is_floating == 0u && pm0.elem_bytes == 8u);
        }
        TopNKeyTypeInfo key_types[4]{};
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            const auto &km0 =
                desc->payload_chunks[desc->group_key_payload_slots[k] * desc->num_rgs];
            key_types[k].is_signed =
                IsVarcharInnerCodec(km0.inner_codec) ? 0u : km0.is_signed;
            key_types[k].is_floating =
                IsVarcharInnerCodec(km0.inner_codec) ? 0u : km0.is_floating;
            key_types[k].elem_bytes =
                IsVarcharInnerCodec(km0.inner_codec) ? 8u : km0.elem_bytes;
        }
        std::vector<TopNGroupRow> rows(flat.size());
        for (size_t i = 0u; i < flat.size(); ++i) {
            const auto &entry = *flat[i];
            TopNGroupRow &tr = rows[i];
            tr.orig_index = static_cast<uint32_t>(i);
            tr.key_valid_mask = entry.first.valid_mask;
            for (uint32_t k = 0u; k < desc->num_group_keys; ++k) tr.keys[k] = entry.first.keys[k];
            const auto &st = entry.second[order_agg_idx];
            const bool ov = ord_is_cnt || (st.non_null > 0u);
            tr.order_valid = ov ? 1u : 0u;
            tr.order_lo = ov ? st.lo : 0ULL;
            tr.order_hi = ov ? st.hi : 0LL;
        }
        SortAndTruncateTopN(rows, desc->limit_k, desc->order_desc != 0u, ord_spec.agg_op,
                            ord_signed, ord_u64, desc->num_group_keys, key_types);
        emit_order.resize(rows.size());
        for (size_t i = 0u; i < rows.size(); ++i) emit_order[i] = rows[i].orig_index;
    }

    for (size_t idx = 0u; idx < emit_order.size(); ++idx) {
        const auto &entry = *flat[emit_order[idx]];
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            desc->out_group_keys[k][idx] = entry.first.keys[k];
            if (desc->out_group_key_valid != nullptr && desc->out_group_key_valid[k] != nullptr) {
                desc->out_group_key_valid[k][idx] = ((entry.first.valid_mask >> k) & 1u) ? 1u : 0u;
            }
        }
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const uint32_t dslot = desc->aggs[a].dst_slot;
            const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                 desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
            const bool valid = is_cnt || (entry.second[a].non_null > 0u);
            desc->out_agg_lo[dslot][idx] = valid ? entry.second[a].lo : 0ULL;
            if (desc->out_agg_hi != nullptr && desc->out_agg_hi[dslot] != nullptr) {
                desc->out_agg_hi[dslot][idx] = valid ? entry.second[a].hi : 0LL;
            }
            if (desc->out_agg_valid != nullptr && desc->out_agg_valid[dslot] != nullptr) {
                desc->out_agg_valid[dslot][idx] = valid ? 1u : 0u;
            }
        }
    }

    inst->last_stats = qstats;
    result_out->out_group_count = static_cast<uint64_t>(emit_order.size());
    result_out->matched_rows = matched_rows;
    result_out->stats = qstats;
    result_out->status = TENZZA_PRIM_OK;
    return TENZZA_PRIM_OK;
}

} // extern "C"
