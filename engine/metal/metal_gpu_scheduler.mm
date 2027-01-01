// SPDX-License-Identifier: Apache-2.0
// Apple Silicon Metal UMA Backend for TenzzaDB GPU-Based Scheduler (8 C ABI exports).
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
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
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

bool SipBloomMayContainUma(const uint64_t *bloom_bits, uint64_t bloom_mask, uint64_t seed,
                           int64_t key) noexcept {
    if (bloom_bits == nullptr || bloom_mask == 0ULL) return true;
    const uint64_t h1 = tzdb_mix64(static_cast<uint64_t>(key) ^ seed);
    const uint64_t h2 = tzdb_mix64(h1 ^ 0x9E3779B97F4A7C15ULL);
    const uint64_t b0 = h1 & bloom_mask;
    const uint64_t b1 = h2 & bloom_mask;
    const uint64_t b2 = (h1 + h2) & bloom_mask;
    return (((bloom_bits[b0 >> 6u] >> (b0 & 63u)) & 1ULL) != 0ULL) &&
           (((bloom_bits[b1 >> 6u] >> (b1 & 63u)) & 1ULL) != 0ULL) &&
           (((bloom_bits[b2 >> 6u] >> (b2 & 63u)) & 1ULL) != 0ULL);
}

bool SipBuildHtHasMatchUma(const TenzzaGpuSchedSipProbeDesc *desc, int64_t key) noexcept {
    if (desc->ht_slot_count == 0ULL) return false;
    const uint64_t mask = desc->ht_slot_count - 1ULL;
    const uint64_t start = tzdb_mix64(static_cast<uint64_t>(key) ^ desc->bloom_hash_seed) & mask;
    for (uint64_t p = 0ULL; p < desc->ht_slot_count; ++p) {
        const uint64_t slot = (start + p) & mask;
        if (desc->d_ht_occupied[slot] == 0u) return false;
        if (desc->d_ht_keys[slot] == key) return true;
    }
    return false;
}

void UpdateUmaAggVal(UmaAggState &ag, uint32_t agg_op, bool is_signed, bool is_u64,
                     int64_t iv, double fv) noexcept {
    ++ag.non_null;
    switch (agg_op) {
        case TENZZA_GPUSCHED_AGG_COUNT_COL:
            ++ag.lo;
            break;
        case TENZZA_GPUSCHED_AGG_SUM_I128: {
            const uint64_t prev = ag.lo;
            const uint64_t add = static_cast<uint64_t>(iv);
            ag.lo += add;
            if (ag.lo < prev) ++ag.hi;
            if (is_signed && iv < 0LL) --ag.hi;
            break;
        }
        case TENZZA_GPUSCHED_AGG_SUM_F64: {
            const double next = tenzza::common::semantics::CanonicalizeNaNF64(
                tenzza::common::semantics::BitsToDouble(ag.lo) + fv);
            ag.lo = tenzza::common::semantics::DoubleToBits(next);
            break;
        }
        case TENZZA_GPUSCHED_AGG_MIN_I64:
            if (is_u64) {
                if (static_cast<uint64_t>(iv) < ag.lo) ag.lo = static_cast<uint64_t>(iv);
            } else if (iv < static_cast<int64_t>(ag.lo)) {
                ag.lo = static_cast<uint64_t>(iv);
            }
            break;
        case TENZZA_GPUSCHED_AGG_MAX_I64:
            if (is_u64) {
                if (static_cast<uint64_t>(iv) > ag.lo) ag.lo = static_cast<uint64_t>(iv);
            } else if (iv > static_cast<int64_t>(ag.lo)) {
                ag.lo = static_cast<uint64_t>(iv);
            }
            break;
        case TENZZA_GPUSCHED_AGG_MIN_F64:
        case TENZZA_GPUSCHED_AGG_MAX_F64: {
            const double canon = tenzza::common::semantics::CanonicalizeNaNF64(fv);
            const uint64_t nb = tenzza::common::semantics::DoubleToBits(canon);
            if (ag.lo == kUnusedF64Sentinel) {
                ag.lo = nb;
            } else {
                const uint64_t nk = tenzza::common::semantics::DoubleSignPreservingOrderKey(canon);
                const uint64_t ck = tenzza::common::semantics::DoubleSignPreservingOrderKey(
                    tenzza::common::semantics::BitsToDouble(ag.lo));
                const bool is_max = (agg_op == TENZZA_GPUSCHED_AGG_MAX_F64);
                if (is_max ? (nk > ck) : (nk < ck)) ag.lo = nb;
            }
            break;
        }
        default:
            break;
    }
}

bool DecodeResidentRowUma(const TenzzaColumnView &v, uint64_t row,
                          int64_t &key_out, uint64_t &val_bits_out) noexcept {
    if (v.d_valid_bits != nullptr && (((v.d_valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) == 0ULL)) {
        return false;
    }
    switch (v.dtype) {
        case TENZZA_DTYPE_I8:
            key_out = static_cast<int64_t>(static_cast<const int8_t *>(v.d_data)[row]);
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_I16:
            key_out = static_cast<int64_t>(static_cast<const int16_t *>(v.d_data)[row]);
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_I32:
            key_out = static_cast<int64_t>(static_cast<const int32_t *>(v.d_data)[row]);
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_I64:
            key_out = static_cast<const int64_t *>(v.d_data)[row];
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_U8:
            key_out = static_cast<int64_t>(static_cast<const uint8_t *>(v.d_data)[row]);
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_BOOL:
            key_out = (static_cast<const uint8_t *>(v.d_data)[row] != 0u) ? 1LL : 0LL;
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_U16:
            key_out = static_cast<int64_t>(static_cast<const uint16_t *>(v.d_data)[row]);
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_U32:
            key_out = static_cast<int64_t>(static_cast<const uint32_t *>(v.d_data)[row]);
            val_bits_out = static_cast<uint64_t>(key_out);
            return true;
        case TENZZA_DTYPE_U64:
            val_bits_out = static_cast<const uint64_t *>(v.d_data)[row];
            key_out = static_cast<int64_t>(val_bits_out);
            return true;
        case TENZZA_DTYPE_F32: {
            const float f = static_cast<const float *>(v.d_data)[row];
            const float cf = tenzza::common::semantics::CanonicalizeF32(f);
            key_out = static_cast<int64_t>(
                static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(cf)));
            val_bits_out = tenzza::common::semantics::DoubleToBits(static_cast<double>(f));
            return true;
        }
        case TENZZA_DTYPE_F64: {
            const double d = static_cast<const double *>(v.d_data)[row];
            const double cd = tenzza::common::semantics::CanonicalizeF64(d);
            key_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(cd));
            val_bits_out = tenzza::common::semantics::DoubleToBits(d);
            return true;
        }
        case TENZZA_DTYPE_VARCHAR: {
            const uint32_t o0 = v.d_offs[row];
            const uint32_t o1 = v.d_offs[row + 1u];
            const uint64_t h = SpHashTwoPieceBytes64(
                static_cast<const uint8_t *>(v.d_data) + o0, o1 - o0, nullptr, 0u);
            key_out = static_cast<int64_t>(h);
            val_bits_out = h;
            return true;
        }
        default:
            return false;
    }
}

bool IsSupportedResidentDTypeUma(int32_t dt) noexcept {
    switch (dt) {
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_I64:
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_U16:
        case TENZZA_DTYPE_U32:
        case TENZZA_DTYPE_U64:
        case TENZZA_DTYPE_F32:
        case TENZZA_DTYPE_F64:
        case TENZZA_DTYPE_BOOL:
        case TENZZA_DTYPE_VARCHAR:
            return true;
        default:
            return false;
    }
}

uint32_t NextPow2Uma(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

bool PwriteExactFd(int fd, uint64_t offset, const uint8_t *src, size_t len) noexcept {
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, src + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

struct UmaSpillSlabRecord {
    uint64_t bytes = 0ULL;
    uint64_t tmp_offset = 0ULL;
    std::vector<uint8_t> mem;
    bool on_disk = false;
};

std::vector<UmaAggState> InitUmaGroupStates(const TenzzaGpuSchedAggSpec *aggs, uint32_t num_aggs,
                                            const std::vector<bool> &agg_is_u64) {
    std::vector<UmaAggState> s(num_aggs);
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        if (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) {
            s[a].lo = agg_is_u64[a] ? std::numeric_limits<uint64_t>::max()
                                    : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        } else if (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) {
            s[a].lo = agg_is_u64[a] ? 0ULL
                                    : static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
        } else if (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 ||
                   aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64) {
            s[a].lo = kUnusedF64Sentinel;
        }
    }
    return s;
}

void WriteEmptyScalarOutputsUma(uint32_t num_aggs, const TenzzaGpuSchedAggSpec *aggs,
                                uint64_t *const *out_lo, int64_t *const *out_hi,
                                uint8_t *const *out_val) noexcept {
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const uint32_t ds = aggs[a].dst_slot;
        const bool is_cnt = (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                             aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
        out_lo[ds][0] = 0ULL;
        if (out_hi != nullptr && out_hi[ds] != nullptr) out_hi[ds][0] = 0LL;
        if (out_val != nullptr && out_val[ds] != nullptr) out_val[ds][0] = is_cnt ? 1u : 0u;
    }
}

void WriteUmaGroupRow(size_t idx, uint32_t num_group_keys, uint32_t num_aggs,
                      const TenzzaGpuSchedAggSpec *aggs,
                      const std::pair<const UmaGroupKey, std::vector<UmaAggState>> &entry,
                      int64_t *const *out_gk, uint8_t *const *out_gkv,
                      uint64_t *const *out_lo, int64_t *const *out_hi,
                      uint8_t *const *out_val) noexcept {
    for (uint32_t k = 0u; k < num_group_keys; ++k) {
        out_gk[k][idx] = entry.first.keys[k];
        if (out_gkv != nullptr && out_gkv[k] != nullptr) {
            out_gkv[k][idx] = ((entry.first.valid_mask >> k) & 1u) ? 1u : 0u;
        }
    }
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const uint32_t ds = aggs[a].dst_slot;
        const bool is_cnt = (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                             aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
        const bool valid = is_cnt || (entry.second[a].non_null > 0u);
        out_lo[ds][idx] = valid ? entry.second[a].lo : 0ULL;
        if (out_hi != nullptr && out_hi[ds] != nullptr) out_hi[ds][idx] = valid ? entry.second[a].hi : 0LL;
        if (out_val != nullptr && out_val[ds] != nullptr) out_val[ds][idx] = valid ? 1u : 0u;
    }
}

void ResolveRgSpLayoutUma(const TenzzaGpuSchedColChunkMeta &ref_m,
                          const TenzzaGpuSchedColChunkMeta *payload_chunks,
                          uint32_t num_rgs, uint32_t num_payload_cols, uint32_t rg,
                          uint32_t &rg_rows_out, uint32_t &rps_out, uint32_t &nsp_out) noexcept {
    const TenzzaGpuSchedColChunkMeta *sp_ref = &ref_m;
    uint32_t best_nsp =
        (ref_m.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) ? ref_m.subpage_entry.num_subpages : 0u;
    for (uint32_t pc = 0u; pc < num_payload_cols; ++pc) {
        const auto &cand = payload_chunks[pc * num_rgs + rg];
        if (cand.subpage_entry.num_subpages > best_nsp &&
            cand.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) {
            best_nsp = cand.subpage_entry.num_subpages;
            sp_ref = &cand;
        }
    }
    rg_rows_out = ref_m.row_count;
    rps_out = (sp_ref->subpage_entry.rows_per_sp > 0u) ? sp_ref->subpage_entry.rows_per_sp : TZDB_SUBPAGE_ROWS;
    nsp_out = (sp_ref->subpage_entry.num_subpages > 0u &&
               sp_ref->subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                  ? sp_ref->subpage_entry.num_subpages
                  : std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
                                       std::max<uint32_t>(1u, (rg_rows_out + rps_out - 1u) / rps_out));
}

int32_t LoadPayloadSubPagesUma(const TenzzaGpuSchedColChunkMeta *payload_chunks,
                               const std::vector<uint8_t> &eff_layouts,
                               uint32_t num_rgs, uint32_t num_payload_cols, uint32_t rg,
                               uint32_t rg_rows, uint32_t rps, uint32_t nsp,
                               const std::vector<uint32_t> &hit_sps,
                               uint8_t *uma_ptr, uint64_t pool_need, uint64_t &cursor,
                               std::vector<std::vector<uint8_t *>> &sp_col_ptrs,
                               std::vector<CodecDecodeMeta> &payload_dms,
                               TenzzaGpuSchedulerStats &qstats) {
    for (uint32_t pc = 0u; pc < num_payload_cols; ++pc) {
        const auto &pm = payload_chunks[pc * num_rgs + rg];
        const uint8_t eff = eff_layouts[pc * num_rgs + rg];
        sp_col_ptrs[pc].resize(hit_sps.size(), nullptr);
        if (eff == TZDB_SP_LAYOUT_WHOLE_RG) {
            std::vector<uint8_t> dec;
            if (!ReadAndDecodeWholeRgUma(pm, dec)) { ++qstats.io_error_count; return TENZZA_PRIM_ERR_IO; }
            if (cursor + dec.size() > pool_need) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
            uint8_t *dst = uma_ptr + cursor;
            if (!dec.empty()) std::memcpy(dst, dec.data(), dec.size());
            cursor = tzdb_align_up_u64(cursor + dec.size(), 16ULL);
            for (size_t hi = 0u; hi < hit_sps.size(); ++hi) sp_col_ptrs[pc][hi] = dst;
            payload_dms[pc] = MakeDecodeMetaUma(pm, TZDB_SP_LAYOUT_WHOLE_RG);
        } else {
            MetalSubPageCache cache{};
            if (!PrepareSubPageCacheUma(pm, eff, nsp, cache)) { ++qstats.io_error_count; return TENZZA_PRIM_ERR_IO; }
            payload_dms[pc] = MakeDecodeMetaUma(pm, eff);
            for (size_t hi = 0u; hi < hit_sps.size(); ++hi) {
                uint8_t *dst = uma_ptr + cursor;
                uint64_t written = 0ULL;
                if (!AssembleSubPageIntoUma(pm, cache, hit_sps[hi], nsp, rps, rg_rows, dst,
                                            pool_need - cursor, written)) {
                    ++qstats.io_error_count;
                    return TENZZA_PRIM_ERR_IO;
                }
                sp_col_ptrs[pc][hi] = dst;
                cursor = tzdb_align_up_u64(cursor + written, 16ULL);
            }
        }
    }
    return TENZZA_PRIM_OK;
}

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
    std::memset(result_out, 0, sizeof(*result_out));
    auto inst = LookupMetalHandle(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(inst->mu);
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;

    const bool pair_mode = (desc->num_aggs == 0u && desc->num_group_keys == 0u);
    const bool bloom_enabled = (desc->d_bloom_bits != nullptr && desc->bloom_num_bits > 0ULL);
    if (desc->join_kind > TENZZA_GPUSCHED_JOIN_LEFT ||
        desc->max_groups == 0u || desc->max_groups > (1u << 26) ||
        desc->num_probe_key_cols > kMetalMaxFilterCols ||
        desc->num_probe_payload_cols > kMetalMaxPayloadCols ||
        desc->num_probe_preds > kMetalMaxPreds ||
        desc->num_group_keys > kMetalMaxGroupKeys ||
        desc->num_aggs > kMetalMaxAggs ||
        (desc->num_aggs == 0u && desc->num_group_keys > 0u) ||
        (desc->num_rgs > 0u && (desc->num_probe_key_cols == 0u || desc->probe_key_chunks == nullptr)) ||
        (desc->num_rgs > 0u && desc->num_probe_payload_cols > 0u && desc->probe_payload_chunks == nullptr) ||
        (desc->num_probe_preds > 0u && desc->probe_preds == nullptr) ||
        (desc->d_bloom_bits == nullptr && desc->bloom_num_bits > 0ULL) ||
        (bloom_enabled && (desc->bloom_num_bits < 64ULL ||
                           (desc->bloom_num_bits & (desc->bloom_num_bits - 1ULL)) != 0ULL)) ||
        (desc->ht_slot_count > 0ULL &&
         ((desc->ht_slot_count & (desc->ht_slot_count - 1ULL)) != 0ULL ||
          desc->d_ht_keys == nullptr || desc->d_ht_occupied == nullptr))) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (!pair_mode) {
        if ((desc->num_group_keys > 0u &&
             (desc->group_key_payload_slots == nullptr || desc->out_group_keys == nullptr)) ||
            desc->aggs == nullptr || desc->out_agg_lo == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            const uint32_t s = desc->group_key_payload_slots[k];
            if ((s >= desc->num_probe_payload_cols &&
                 !(s == TENZZA_NO_COL && desc->d_ht_payloads != nullptr)) ||
                desc->out_group_keys[k] == nullptr) {
                result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
        }
        uint32_t dst_mask = 0u;
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const uint32_t ds = desc->aggs[a].dst_slot;
            if (desc->aggs[a].agg_op > TENZZA_GPUSCHED_AGG_MAX_F64 ||
                ds >= desc->num_aggs || ((dst_mask >> ds) & 1u) != 0u ||
                desc->out_agg_lo[ds] == nullptr) {
                result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
            dst_mask |= (1u << ds);
            if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                const uint32_t ps = desc->aggs[a].payload_col_slot;
                if (ps >= desc->num_probe_payload_cols &&
                    !(ps == TENZZA_NO_COL && desc->d_ht_payloads != nullptr)) {
                    result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
                    return TENZZA_PRIM_ERR_INVALID_ARG;
                }
            }
        }
    }
    for (uint32_t p = 0u; p < desc->num_probe_preds; ++p) {
        if (desc->probe_preds[p].e3_prog_or_null != nullptr) {
            const auto *prog =
                static_cast<const TenzzaExprProgramDesc *>(desc->probe_preds[p].e3_prog_or_null);
            if (prog->collation_is_non_binary != 0u || prog->num_instructions == 0u ||
                prog->output_dtype != TENZZA_DTYPE_BOOL ||
                prog->num_inputs > desc->num_probe_key_cols) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
        } else if (desc->probe_preds[p].op > TENZZA_GPUSCHED_PRED_IN_SET ||
                   desc->probe_preds[p].col_slot >= desc->num_probe_key_cols ||
                   (desc->probe_preds[p].op == TENZZA_GPUSCHED_PRED_IN_SET &&
                    desc->probe_preds[p].in_set_count > 0u &&
                    desc->probe_preds[p].in_set_vals == nullptr)) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }

    if (IsUmaCancelled(desc->cancel_token_handle)) {
        result_out->status = TENZZA_PRIM_ERR_CANCELLED;
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    if (!m8::flush()) {
        result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    if (desc->num_rgs == 0u) {
        if (!pair_mode && desc->num_group_keys == 0u) {
            result_out->out_row_or_group_count = 1ULL;
            WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo,
                                       desc->out_agg_hi, desc->out_agg_valid);
        }
        result_out->status = TENZZA_PRIM_OK;
        return TENZZA_PRIM_OK;
    }

    const uint32_t num_rgs = desc->num_rgs;
    const uint32_t K = desc->num_probe_key_cols;
    const uint32_t P = desc->num_probe_payload_cols;

    uint64_t pool_need = 4096ULL;
    uint64_t max_single_io = 0ULL;
    std::vector<uint8_t> eff_layouts(static_cast<size_t>(P) * num_rgs, TZDB_SP_LAYOUT_WHOLE_RG);

    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        uint32_t rg_rows = 0u, rps = TZDB_SUBPAGE_ROWS, nsp = 1u;
        ResolveRgSpLayoutUma(desc->probe_key_chunks[rg], desc->probe_payload_chunks, num_rgs, P, rg,
                             rg_rows, rps, nsp);
        const uint32_t last_r0 = (nsp > 0u) ? (nsp - 1u) * rps : 0u;
        const uint32_t max_sp_rows =
            (nsp > 0u) ? std::max<uint32_t>(rps, (last_r0 < rg_rows) ? (rg_rows - last_r0) : 0u) : rg_rows;
        uint64_t rg_need = 0ULL;
        for (uint32_t kc = 0u; kc < K; ++kc) {
            const auto &m = desc->probe_key_chunks[kc * num_rgs + rg];
            if (m.row_count != rg_rows) { result_out->status = TENZZA_PRIM_ERR_INVALID_ARG; return TENZZA_PRIM_ERR_INVALID_ARG; }
            if (!IsSupportedScanAggChunk(m)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            const uint64_t need = ComputeWholeRgSlotUpperBound(m);
            rg_need = tzdb_align_up_u64(rg_need + need, 16ULL);
            max_single_io = std::max<uint64_t>(max_single_io, need);
        }
        for (uint32_t pc = 0u; pc < P; ++pc) {
            const auto &m = desc->probe_payload_chunks[pc * num_rgs + rg];
            if (m.row_count != rg_rows) { result_out->status = TENZZA_PRIM_ERR_INVALID_ARG; return TENZZA_PRIM_ERR_INVALID_ARG; }
            if (!IsSupportedScanAggChunk(m)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            const uint8_t eff = ResolveEffectivePayloadLayout(m, nsp, rps);
            eff_layouts[pc * num_rgs + rg] = eff;
            const uint64_t sp_slot = ComputeSubPageSlotUpperBound(m, eff, nsp, max_sp_rows);
            const uint64_t whole_slot = ComputeWholeRgSlotUpperBound(m);
            const uint64_t col_need = (eff == TZDB_SP_LAYOUT_WHOLE_RG)
                                          ? whole_slot
                                          : std::max<uint64_t>(whole_slot, sp_slot * static_cast<uint64_t>(nsp));
            rg_need = tzdb_align_up_u64(rg_need + col_need, 16ULL);
            max_single_io = std::max<uint64_t>(max_single_io, sp_slot);
        }
        pool_need = std::max<uint64_t>(pool_need, rg_need);
    }

    if (max_single_io > (60ULL << 20) ||
        (inst->cfg.vram_pool_budget_bytes > 0ULL && pool_need > inst->cfg.vram_pool_budget_bytes)) {
        result_out->status = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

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
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR &&
            desc->aggs[a].payload_col_slot != TENZZA_NO_COL && P > 0u) {
            const auto &pm0 = desc->probe_payload_chunks[desc->aggs[a].payload_col_slot * num_rgs];
            agg_is_u64[a] = (!IsVarcharInnerCodec(pm0.inner_codec) && pm0.is_signed == 0u &&
                             pm0.is_floating == 0u && pm0.elem_bytes == 8u);
        }
    }

    std::unordered_map<UmaGroupKey, std::vector<UmaAggState>, UmaGroupKeyHash> groups;
    if (!pair_mode && desc->num_group_keys == 0u) {
        groups.emplace(UmaGroupKey{}, InitUmaGroupStates(desc->aggs, desc->num_aggs, agg_is_u64));
    }

    std::vector<int64_t> out_pair_rids;
    std::vector<uint64_t> out_pair_bpay;
    std::vector<uint8_t> out_pair_bval;
    TenzzaGpuSchedulerStats qstats{};
    qstats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    qstats.vram_pool_bytes = pool_need;
    uint64_t matched_rows = 0ULL;
    uint64_t bloom_pruned_sps = 0ULL;
    const uint64_t bloom_mask = bloom_enabled ? (desc->bloom_num_bits - 1ULL) : 0ULL;

    auto finish_err = [&](int32_t code) -> int32_t {
        inst->last_stats = qstats;
        result_out->stats = qstats;
        result_out->bloom_pruned_subpages = bloom_pruned_sps;
        result_out->status = code;
        return code;
    };

    TenzzaGpuSchedScanAggDesc fake_scan_desc{};
    fake_scan_desc.num_rgs = num_rgs;
    fake_scan_desc.num_filter_cols = K;
    fake_scan_desc.num_preds = desc->num_probe_preds;
    fake_scan_desc.filter_chunks = desc->probe_key_chunks;
    fake_scan_desc.preds = desc->probe_preds;

    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        if (IsUmaCancelled(desc->cancel_token_handle)) return finish_err(TENZZA_PRIM_ERR_CANCELLED);
        ++qstats.waves_executed;
        uint32_t rg_rows = 0u, rps = TZDB_SUBPAGE_ROWS, nsp = 1u;
        ResolveRgSpLayoutUma(desc->probe_key_chunks[rg], desc->probe_payload_chunks, num_rgs, P, rg,
                             rg_rows, rps, nsp);
        if (desc->num_probe_preds > 0u && !RgZoneMapMayMatchUma(&fake_scan_desc, rg)) {
            qstats.subpages_skipped += nsp;
            continue;
        }

        std::vector<uint8_t *> key_ptrs(K, nullptr);
        uint64_t cursor = 0ULL;
        for (uint32_t kc = 0u; kc < K; ++kc) {
            const auto &km = desc->probe_key_chunks[kc * num_rgs + rg];
            std::vector<uint8_t> dec;
            if (!ReadAndDecodeWholeRgUma(km, dec)) {
                ++qstats.io_error_count;
                return finish_err(TENZZA_PRIM_ERR_IO);
            }
            if (cursor + dec.size() > pool_need) return finish_err(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
            key_ptrs[kc] = uma_ptr + cursor;
            if (!dec.empty()) std::memcpy(key_ptrs[kc], dec.data(), dec.size());
            cursor = tzdb_align_up_u64(cursor + dec.size(), 16ULL);
        }

        std::vector<uint8_t> row_mask(rg_rows, 1u);
        for (uint32_t p = 0u; p < desc->num_probe_preds; ++p) {
            const auto &pred = desc->probe_preds[p];
            if (pred.e3_prog_or_null != nullptr) {
                const int32_t erc = EvalE3PredMaskUma(
                    static_cast<const TenzzaExprProgramDesc *>(pred.e3_prog_or_null),
                    &fake_scan_desc, rg, rg_rows, key_ptrs, row_mask);
                if (erc != TENZZA_PRIM_OK) return finish_err(erc);
                continue;
            }
            const auto &fm = desc->probe_key_chunks[pred.col_slot * num_rgs + rg];
            const CodecDecodeMeta fdm = MakeDecodeMetaUma(fm, TZDB_SP_LAYOUT_WHOLE_RG);
            const bool is_vc = IsVarcharInnerCodec(fm.inner_codec);
            for (uint32_t r = 0u; r < rg_rows; ++r) {
                if (!row_mask[r]) continue;
                int64_t iv = 0LL;
                double fv = 0.0;
                uint64_t pfx8 = 0ULL;
                const bool v = DecodeSlotValue(key_ptrs[pred.col_slot], fdm, r, r, iv, fv, nullptr, &pfx8);
                if (!EvalPredUma(pred, v, iv, fv, pfx8, is_vc)) row_mask[r] = 0u;
            }
        }

        const auto &km0 = desc->probe_key_chunks[rg];
        const CodecDecodeMeta kdm0 = MakeDecodeMetaUma(km0, TZDB_SP_LAYOUT_WHOLE_RG);
        std::vector<uint32_t> hit_sps;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * rps;
            const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rps);
            uint32_t pred_cnt = 0u, bloom_cnt = 0u, surv_cnt = 0u;
            for (uint32_t r = r0; r < r1; ++r) {
                if (!row_mask[r]) continue;
                ++pred_cnt;
                if (desc->join_kind == TENZZA_GPUSCHED_JOIN_LEFT) {
                    ++surv_cnt;
                    continue;
                }
                int64_t jk = 0LL;
                double jfv = 0.0;
                const bool kv = DecodeSlotValue(key_ptrs[0], kdm0, r, r, jk, jfv);
                bool keep = false;
                if (desc->join_kind == TENZZA_GPUSCHED_JOIN_ANTI) {
                    if (!kv || desc->ht_slot_count == 0ULL) keep = true;
                    else if (bloom_enabled && !SipBloomMayContainUma(desc->d_bloom_bits, bloom_mask, desc->bloom_hash_seed, jk)) keep = true;
                    else keep = !SipBuildHtHasMatchUma(desc, jk);
                } else {
                    if (kv) {
                        if (!bloom_enabled || SipBloomMayContainUma(desc->d_bloom_bits, bloom_mask, desc->bloom_hash_seed, jk)) {
                            ++bloom_cnt;
                            if (SipBuildHtHasMatchUma(desc, jk)) keep = true;
                        }
                    }
                }
                if (keep) ++surv_cnt;
                else row_mask[r] = 0u;
            }
            if (surv_cnt == 0u) {
                ++qstats.subpages_skipped;
                if (bloom_enabled &&
                    (desc->join_kind == TENZZA_GPUSCHED_JOIN_INNER ||
                     desc->join_kind == TENZZA_GPUSCHED_JOIN_SEMI) &&
                    pred_cnt > 0u && bloom_cnt == 0u) {
                    ++bloom_pruned_sps;
                }
            } else {
                hit_sps.push_back(s);
            }
        }
        if (hit_sps.empty()) continue;

        std::vector<std::vector<uint8_t *>> sp_col_ptrs(P);
        std::vector<CodecDecodeMeta> payload_dms(P);
        if (P > 0u) {
            qstats.subpages_read += hit_sps.size();
            if (inst->cfg.enable_coalescing != 0u && hit_sps.size() >= 2u) {
                for (size_t i = 1u; i < hit_sps.size(); ++i) {
                    if (hit_sps[i] == hit_sps[i - 1u] + 1u) qstats.coalesced_ios += P;
                }
            }
            const int32_t lrc = LoadPayloadSubPagesUma(
                desc->probe_payload_chunks, eff_layouts, num_rgs, P, rg, rg_rows, rps, nsp, hit_sps,
                uma_ptr, pool_need, cursor, sp_col_ptrs, payload_dms, qstats);
            if (lrc != TENZZA_PRIM_OK) return finish_err(lrc);
        }

        auto emit_row = [&](size_t hi, uint32_t r, uint32_t r_in_sp, bool bvalid, int64_t bpay) -> int32_t {
            ++matched_rows;
            if (pair_mode) {
                if (out_pair_rids.size() >= desc->max_groups) return TENZZA_PRIM_ERR_OVERFLOW;
                out_pair_rids.push_back(static_cast<int64_t>(km0.row_start + r));
                out_pair_bpay.push_back(bvalid ? static_cast<uint64_t>(bpay) : 0ULL);
                out_pair_bval.push_back(bvalid ? 1u : 0u);
                return TENZZA_PRIM_OK;
            }
            UmaGroupKey gk{};
            for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
                const uint32_t pc = desc->group_key_payload_slots[k];
                if (pc == TENZZA_NO_COL) {
                    if (bvalid) { gk.keys[k] = bpay; gk.valid_mask |= (1u << k); }
                } else {
                    int64_t kv = 0LL; double kfv = 0.0;
                    if (DecodeSlotValue(sp_col_ptrs[pc][hi], payload_dms[pc], r, r_in_sp, kv, kfv)) {
                        gk.keys[k] = kv; gk.valid_mask |= (1u << k);
                    }
                }
            }
            auto it = groups.find(gk);
            if (it == groups.end()) {
                if (groups.size() >= desc->max_groups) return TENZZA_PRIM_ERR_OVERFLOW;
                it = groups.emplace(gk, InitUmaGroupStates(desc->aggs, desc->num_aggs, agg_is_u64)).first;
            }
            auto &ag = it->second;
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                const auto &as = desc->aggs[a];
                if (as.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) { ++ag[a].lo; continue; }
                int64_t iv = 0LL; double fv = 0.0; bool valid = false; bool is_signed = true;
                if (as.payload_col_slot == TENZZA_NO_COL) {
                    valid = bvalid; iv = bpay; fv = static_cast<double>(bpay);
                } else {
                    const uint32_t pc = as.payload_col_slot;
                    const auto &pm = desc->probe_payload_chunks[pc * num_rgs + rg];
                    valid = DecodeSlotValue(sp_col_ptrs[pc][hi], payload_dms[pc], r, r_in_sp, iv, fv);
                    is_signed = (pm.is_signed != 0u);
                }
                if (valid) UpdateUmaAggVal(ag[a], as.agg_op, is_signed, agg_is_u64[a], iv, fv);
            }
            return TENZZA_PRIM_OK;
        };

        for (size_t hi = 0u; hi < hit_sps.size(); ++hi) {
            const uint32_t s = hit_sps[hi];
            const uint32_t r0 = s * rps;
            const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rps);
            for (uint32_t r = r0; r < r1; ++r) {
                if (!row_mask[r]) continue;
                if (desc->join_kind == TENZZA_GPUSCHED_JOIN_ANTI) {
                    const int32_t rc = emit_row(hi, r, r - r0, false, 0LL);
                    if (rc != TENZZA_PRIM_OK) return finish_err(rc);
                    continue;
                }
                int64_t jk = 0LL; double jfv = 0.0;
                const bool kv = DecodeSlotValue(key_ptrs[0], kdm0, r, r, jk, jfv);
                if (!kv || desc->ht_slot_count == 0ULL ||
                    (bloom_enabled && !SipBloomMayContainUma(desc->d_bloom_bits, bloom_mask, desc->bloom_hash_seed, jk))) {
                    if (desc->join_kind == TENZZA_GPUSCHED_JOIN_LEFT) {
                        const int32_t rc = emit_row(hi, r, r - r0, false, 0LL);
                        if (rc != TENZZA_PRIM_OK) return finish_err(rc);
                    }
                    continue;
                }
                const uint64_t ht_mask = desc->ht_slot_count - 1ULL;
                const uint64_t start = tzdb_mix64(static_cast<uint64_t>(jk) ^ desc->bloom_hash_seed) & ht_mask;
                uint32_t hits = 0u;
                for (uint64_t p = 0ULL; p < desc->ht_slot_count; ++p) {
                    const uint64_t slot = (start + p) & ht_mask;
                    if (desc->d_ht_occupied[slot] == 0u) break;
                    if (desc->d_ht_keys[slot] == jk) {
                        const int64_t bpay = (desc->d_ht_payloads != nullptr) ? desc->d_ht_payloads[slot] : 0LL;
                        const int32_t rc = emit_row(hi, r, r - r0, true, bpay);
                        if (rc != TENZZA_PRIM_OK) return finish_err(rc);
                        ++hits;
                        if (desc->join_kind == TENZZA_GPUSCHED_JOIN_SEMI) break;
                    }
                }
                if (hits == 0u && desc->join_kind == TENZZA_GPUSCHED_JOIN_LEFT) {
                    const int32_t rc = emit_row(hi, r, r - r0, false, 0LL);
                    if (rc != TENZZA_PRIM_OK) return finish_err(rc);
                }
            }
        }
    }

    if (!m8::flush()) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);

    if (pair_mode) {
        const size_t n = out_pair_rids.size();
        if (n > 0u) {
            if (desc->out_group_keys != nullptr && desc->out_group_keys[0] != nullptr) {
                std::memcpy(desc->out_group_keys[0], out_pair_rids.data(), n * sizeof(int64_t));
            }
            if (desc->out_agg_lo != nullptr && desc->out_agg_lo[0] != nullptr) {
                std::memcpy(desc->out_agg_lo[0], out_pair_bpay.data(), n * sizeof(uint64_t));
            }
            if (desc->out_agg_valid != nullptr && desc->out_agg_valid[0] != nullptr) {
                std::memcpy(desc->out_agg_valid[0], out_pair_bval.data(), n * sizeof(uint8_t));
            }
        }
        result_out->out_row_or_group_count = static_cast<uint64_t>(n);
    } else {
        size_t idx = 0u;
        for (const auto &entry : groups) {
            WriteUmaGroupRow(idx++, desc->num_group_keys, desc->num_aggs, desc->aggs, entry,
                             desc->out_group_keys, desc->out_group_key_valid, desc->out_agg_lo,
                             desc->out_agg_hi, desc->out_agg_valid);
        }
        result_out->out_row_or_group_count = static_cast<uint64_t>(idx);
    }

    inst->last_stats = qstats;
    result_out->matched_rows = matched_rows;
    result_out->bloom_pruned_subpages = bloom_pruned_sps;
    result_out->stats = qstats;
    result_out->status = TENZZA_PRIM_OK;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_exec_spill_agg(uint64_t handle,
                                            const TenzzaGpuSchedSpillAggDesc *desc,
                                            TenzzaGpuSchedSpillAggResult *result_out) {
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
        desc->num_input_cols > kMetalMaxPayloadCols ||
        desc->num_group_keys > kMetalMaxGroupKeys ||
        desc->num_aggs == 0u || desc->num_aggs > kMetalMaxAggs ||
        (desc->input_chunks != nullptr && desc->resident_cols != nullptr) ||
        (desc->num_group_keys > 0u &&
         (desc->group_key_col_slots == nullptr || desc->out_group_keys == nullptr)) ||
        desc->aggs == nullptr || desc->out_agg_lo == nullptr) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    const bool is_resident = (desc->resident_cols != nullptr);
    if ((!is_resident && desc->num_rgs > 0u && (desc->input_chunks == nullptr || desc->num_input_cols == 0u)) ||
        (is_resident && desc->num_input_cols == 0u)) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        if (desc->group_key_col_slots[k] >= desc->num_input_cols ||
            desc->out_group_keys[k] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    uint32_t dst_mask = 0u;
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        const uint32_t ds = desc->aggs[a].dst_slot;
        if (desc->aggs[a].agg_op > TENZZA_GPUSCHED_AGG_MAX_F64 ||
            ds >= desc->num_aggs || ((dst_mask >> ds) & 1u) != 0u ||
            desc->out_agg_lo[ds] == nullptr ||
            (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR &&
             desc->aggs[a].payload_col_slot >= desc->num_input_cols)) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        dst_mask |= (1u << ds);
    }

    uint64_t resident_rows = 0ULL;
    if (is_resident) {
        resident_rows = desc->resident_cols[0].row_count;
        for (uint32_t c = 0u; c < desc->num_input_cols; ++c) {
            const auto &v = desc->resident_cols[c];
            if (v.storage_kind != TENZZA_STORAGE_FLAT || !IsSupportedResidentDTypeUma(v.dtype)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            if (v.row_count != resident_rows ||
                (resident_rows > 0ULL && v.d_data == nullptr) ||
                (resident_rows > 0ULL && v.dtype == TENZZA_DTYPE_VARCHAR && v.d_offs == nullptr)) {
                result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
        }
    }
    if (IsUmaCancelled(desc->cancel_token_handle)) {
        result_out->status = TENZZA_PRIM_ERR_CANCELLED;
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    if (!m8::flush()) {
        result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const bool is_empty = is_resident ? (resident_rows == 0ULL) : (desc->num_rgs == 0u);
    if (is_empty) {
        if (desc->num_group_keys == 0u) {
            result_out->out_group_count = 1ULL;
            WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo,
                                       desc->out_agg_hi, desc->out_agg_valid);
        }
        result_out->status = TENZZA_PRIM_OK;
        return TENZZA_PRIM_OK;
    }

    const uint32_t K = desc->num_group_keys;
    const uint32_t C = desc->num_input_cols;
    const uint32_t num_rgs = is_resident ? 0u : desc->num_rgs;
    uint32_t P = (K == 0u) ? 1u : NextPow2Uma(desc->num_radix_partitions == 0u ? 32u : desc->num_radix_partitions);
    if (K > 0u) P = std::max<uint32_t>(4u, std::min<uint32_t>(256u, P));

    std::vector<uint32_t> val_cols;
    std::vector<uint32_t> agg_val_idx(desc->num_aggs, 0u);
    std::vector<bool> agg_is_u64(desc->num_aggs, false), agg_is_signed(desc->num_aggs, false), agg_is_float(desc->num_aggs, false);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) continue;
        const uint32_t cs = desc->aggs[a].payload_col_slot;
        uint32_t u = static_cast<uint32_t>(val_cols.size());
        for (uint32_t j = 0u; j < val_cols.size(); ++j) { if (val_cols[j] == cs) { u = j; break; } }
        if (u == val_cols.size()) val_cols.push_back(cs);
        agg_val_idx[a] = u;
        if (is_resident) {
            const int32_t dt = desc->resident_cols[cs].dtype;
            agg_is_u64[a] = (dt == TENZZA_DTYPE_U64);
            agg_is_signed[a] = (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64);
            agg_is_float[a] = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
        } else {
            const auto &m0 = desc->input_chunks[cs * num_rgs];
            agg_is_u64[a] = (!IsVarcharInnerCodec(m0.inner_codec) && !m0.is_floating && !m0.is_signed && m0.elem_bytes == 8u);
            agg_is_signed[a] = (!IsVarcharInnerCodec(m0.inner_codec) && !m0.is_floating && m0.is_signed != 0u);
            agg_is_float[a] = (!IsVarcharInnerCodec(m0.inner_codec) && m0.is_floating != 0u);
        }
    }
    const uint32_t U = static_cast<uint32_t>(val_cols.size()), rec_stride = 8u + (K + U) * 8u;

    uint64_t rg_need_max = 0ULL;
    if (!is_resident) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const uint32_t rg_rows = desc->input_chunks[rg].row_count;
            uint64_t rn = 0ULL;
            for (uint32_t c = 0u; c < C; ++c) {
                const auto &m = desc->input_chunks[c * num_rgs + rg];
                if (m.row_count != rg_rows) { result_out->status = TENZZA_PRIM_ERR_INVALID_ARG; return TENZZA_PRIM_ERR_INVALID_ARG; }
                if (!IsSupportedScanAggChunk(m)) { result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED; return TENZZA_PRIM_ERR_UNSUPPORTED; }
                rn = tzdb_align_up_u64(rn + ComputeWholeRgSlotUpperBound(m), 16ULL);
            }
            rg_need_max = std::max<uint64_t>(rg_need_max, rn);
        }
    }

    const uint64_t budget = (desc->vram_budget_bytes > 0ULL) ? desc->vram_budget_bytes
        : ((inst->cfg.vram_pool_budget_bytes > 0ULL) ? inst->cfg.vram_pool_budget_bytes : (256ULL << 20));
    const uint64_t min_slabs = static_cast<uint64_t>(P) * 8192ULL;
    if (rg_need_max + min_slabs + 4096ULL > budget) {
        result_out->status = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }
    uint64_t slab_bytes = ((budget - rg_need_max - 4096ULL) / P) & ~4095ULL;
    slab_bytes = std::max<uint64_t>(8192ULL, std::min<uint64_t>(131072ULL, slab_bytes));
    const uint32_t slab_cap_rows = static_cast<uint32_t>((slab_bytes - 16ULL) / rec_stride);
    const uint64_t uma_pool_bytes = rg_need_max + static_cast<uint64_t>(P) * slab_bytes;

    id<MTLBuffer> shared_uma_buf =
        [m8::device() newBufferWithLength:static_cast<NSUInteger>(std::max<uint64_t>(uma_pool_bytes, 4096ULL))
                                  options:MTLResourceStorageModeShared];
    if (shared_uma_buf == nil) { result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC; return TENZZA_PRIM_ERR_DEVICE_ALLOC; }
    uint8_t *uma_ptr = static_cast<uint8_t *>([shared_uma_buf contents]);
    uint8_t *slabs_base = uma_ptr + rg_need_max;

    const uint64_t host_cap = (inst->cfg.host_spill_cap_bytes > 0ULL) ? inst->cfg.host_spill_cap_bytes : (256ULL << 20);
    const char *env_dir = std::getenv("TENZZA_SPILL_DIR");
    std::string spill_dir = (inst->cfg.spill_temp_dir && inst->cfg.spill_temp_dir[0] != '\0')
                                ? inst->cfg.spill_temp_dir
                                : ((env_dir != nullptr && env_dir[0] != '\0') ? env_dir : "/tmp");
    uint64_t host_used = 0ULL, spill_tmp_next_off = 0ULL;
    int spill_tmp_fd = -1;
    std::vector<uint32_t> part_rows(P, 0u);
    std::vector<std::vector<UmaSpillSlabRecord>> spilled(P);
    TenzzaGpuSchedulerStats qstats{};
    qstats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    qstats.vram_pool_bytes = uma_pool_bytes;

    auto cleanup_spills = [&]() {
        if (spill_tmp_fd >= 0) { ::close(spill_tmp_fd); spill_tmp_fd = -1; }
        spill_tmp_next_off = 0ULL;
        for (auto &vec : spilled) vec.clear();
    };
    auto finish_err = [&](int32_t code) -> int32_t {
        cleanup_spills(); inst->last_stats = qstats; result_out->stats = qstats; result_out->status = code; return code;
    };

    auto flush_part_slab = [&](uint32_t p) -> bool {
        if (part_rows[p] == 0u) return true;
        uint8_t *sptr = slabs_base + static_cast<size_t>(p) * slab_bytes;
        const uint32_t n = part_rows[p];
        SpWriteU32Le(sptr + 0u, n); SpWriteU32Le(sptr + 4u, p);
        SpWriteU32Le(sptr + 8u, static_cast<uint32_t>(spilled[p].size())); SpWriteU32Le(sptr + 12u, rec_stride);
        const uint64_t bytes = 16ULL + static_cast<uint64_t>(n) * rec_stride;
        UmaSpillSlabRecord rec{};
        rec.bytes = bytes;
        if (bytes <= host_cap && host_used <= host_cap - bytes) {
            rec.mem.assign(sptr, sptr + bytes);
            host_used += bytes;
        } else {
            if (spill_tmp_fd < 0) {
                std::string tmpl = spill_dir + "/tenzza_metal_spill_XXXXXX";
                std::vector<char> pbuf(tmpl.begin(), tmpl.end()); pbuf.push_back('\0');
                spill_tmp_fd = ::mkstemp(pbuf.data());
                if (spill_tmp_fd < 0) { ++qstats.io_error_count; return false; }
                (void)::unlink(pbuf.data());
                spill_tmp_next_off = 0ULL;
            }
            const uint64_t aligned_b = tzdb_align_up_u64(bytes, 4096ULL);
            const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
            if (aligned_b < bytes || aligned_b > max_off || spill_tmp_next_off > max_off - aligned_b ||
                !PwriteExactFd(spill_tmp_fd, spill_tmp_next_off, sptr, static_cast<size_t>(bytes))) {
                ++qstats.io_error_count; return false;
            }
            rec.tmp_offset = spill_tmp_next_off; rec.on_disk = true;
            spill_tmp_next_off += aligned_b;
        }
        spilled[p].push_back(std::move(rec));
        part_rows[p] = 0u;
        qstats.spill_bytes += bytes;
        return true;
    };

    auto append_row = [&](const int64_t gkeys[4], uint32_t gvalid, const uint64_t vals[16], uint32_t vvalid) -> bool {
        uint32_t part = 0u;
        if (K > 0u) {
            uint64_t h = tzdb_mix64(static_cast<uint64_t>(gvalid) ^ 0x9E3779B97F4A7C15ULL);
            for (uint32_t k = 0u; k < K; ++k) {
                h = tzdb_mix64(h ^ tzdb_mix64(static_cast<uint64_t>(gkeys[k]) +
                                              (static_cast<uint64_t>(k) + 1ULL) * 0xBF58476D1CE4E5B9ULL));
            }
            part = static_cast<uint32_t>(h >> 32u) & (P - 1u);
        }
        if (part_rows[part] >= slab_cap_rows && !flush_part_slab(part)) return false;
        uint8_t *dst = slabs_base + static_cast<size_t>(part) * slab_bytes + 16u +
                       static_cast<size_t>(part_rows[part]) * rec_stride;
        SpWriteU32Le(dst + 0u, gvalid);
        SpWriteU32Le(dst + 4u, vvalid);
        for (uint32_t k = 0u; k < K; ++k) SpWriteU64Le(dst + 8u + k * 8u, static_cast<uint64_t>(gkeys[k]));
        for (uint32_t u = 0u; u < U; ++u) SpWriteU64Le(dst + 8u + (K + u) * 8u, vals[u]);
        ++part_rows[part];
        return true;
    };

    // Phase A: Partition & Spill
    if (is_resident) {
        ++qstats.waves_executed;
        for (uint64_t r = 0ULL; r < resident_rows; ++r) {
            if ((r & 4095ULL) == 0ULL && IsUmaCancelled(desc->cancel_token_handle)) {
                return finish_err(TENZZA_PRIM_ERR_CANCELLED);
            }
            int64_t gkeys[4] = {0LL, 0LL, 0LL, 0LL};
            uint32_t gvalid = 0u;
            for (uint32_t k = 0u; k < K; ++k) {
                uint64_t vb = 0ULL;
                if (DecodeResidentRowUma(desc->resident_cols[desc->group_key_col_slots[k]], r, gkeys[k], vb)) {
                    gvalid |= (1u << k);
                }
            }
            uint64_t vals[16]{};
            uint32_t vvalid = 0u;
            for (uint32_t u = 0u; u < U; ++u) {
                int64_t kv = 0LL;
                if (DecodeResidentRowUma(desc->resident_cols[val_cols[u]], r, kv, vals[u])) {
                    vvalid |= (1u << u);
                }
            }
            if (!append_row(gkeys, gvalid, vals, vvalid)) return finish_err(TENZZA_PRIM_ERR_IO);
        }
    } else {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            if (IsUmaCancelled(desc->cancel_token_handle)) return finish_err(TENZZA_PRIM_ERR_CANCELLED);
            ++qstats.waves_executed;
            ++qstats.subpages_read;
            std::vector<uint8_t *> col_ptrs(C, nullptr);
            std::vector<CodecDecodeMeta> col_dms(C);
            uint64_t cursor = 0ULL;
            for (uint32_t c = 0u; c < C; ++c) {
                const auto &m = desc->input_chunks[c * num_rgs + rg];
                std::vector<uint8_t> dec;
                if (!ReadAndDecodeWholeRgUma(m, dec)) {
                    ++qstats.io_error_count;
                    return finish_err(TENZZA_PRIM_ERR_IO);
                }
                if (cursor + dec.size() > rg_need_max) return finish_err(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
                col_ptrs[c] = uma_ptr + cursor;
                if (!dec.empty()) std::memcpy(col_ptrs[c], dec.data(), dec.size());
                cursor = tzdb_align_up_u64(cursor + dec.size(), 16ULL);
                col_dms[c] = MakeDecodeMetaUma(m, TZDB_SP_LAYOUT_WHOLE_RG);
            }
            const uint32_t rg_rows = desc->input_chunks[rg].row_count;
            for (uint32_t r = 0u; r < rg_rows; ++r) {
                int64_t gkeys[4] = {0LL, 0LL, 0LL, 0LL};
                uint32_t gvalid = 0u;
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint32_t cs = desc->group_key_col_slots[k];
                    double fv = 0.0;
                    if (DecodeSlotValue(col_ptrs[cs], col_dms[cs], r, r, gkeys[k], fv)) gvalid |= (1u << k);
                }
                uint64_t vals[16]{};
                uint32_t vvalid = 0u;
                for (uint32_t u = 0u; u < U; ++u) {
                    const uint32_t cs = val_cols[u];
                    int64_t iv = 0LL; double fv = 0.0;
                    if (DecodeSlotValue(col_ptrs[cs], col_dms[cs], r, r, iv, fv)) {
                        vals[u] = (col_dms[cs].is_floating != 0u && !IsVarcharInnerCodec(col_dms[cs].inner_codec))
                                      ? tenzza::common::semantics::DoubleToBits(fv)
                                      : static_cast<uint64_t>(iv);
                        vvalid |= (1u << u);
                    }
                }
                if (!append_row(gkeys, gvalid, vals, vvalid)) return finish_err(TENZZA_PRIM_ERR_IO);
            }
        }
    }
    for (uint32_t p = 0u; p < P; ++p) {
        if (!flush_part_slab(p)) return finish_err(TENZZA_PRIM_ERR_IO);
    }

    // Phase B: Per-Partition Unspill & Exact Merge
    uint32_t partitions_spilled = 0u;
    size_t out_idx = 0u;
    std::vector<uint8_t> unspill_buf(static_cast<size_t>(slab_bytes), 0u);

    for (uint32_t p = 0u; p < P; ++p) {
        if (spilled[p].empty()) continue;
        ++partitions_spilled;
        ++qstats.waves_executed;
        if (IsUmaCancelled(desc->cancel_token_handle)) return finish_err(TENZZA_PRIM_ERR_CANCELLED);

        std::unordered_map<UmaGroupKey, std::vector<UmaAggState>, UmaGroupKeyHash> pgroups;
        if (K == 0u) pgroups.emplace(UmaGroupKey{}, InitUmaGroupStates(desc->aggs, desc->num_aggs, agg_is_u64));

        for (auto &rec : spilled[p]) {
            const uint8_t *src = nullptr;
            if (!rec.mem.empty()) {
                src = rec.mem.data();
            } else if (rec.on_disk && spill_tmp_fd >= 0) {
                if (!PreadExact(spill_tmp_fd, rec.tmp_offset, rec.bytes, unspill_buf.data())) {
                    ++qstats.io_error_count;
                    return finish_err(TENZZA_PRIM_ERR_IO);
                }
                src = unspill_buf.data();
            } else {
                ++qstats.io_error_count;
                return finish_err(TENZZA_PRIM_ERR_IO);
            }
            qstats.unspill_bytes += rec.bytes;
            const uint32_t n = SpReadU32Le(src + 0u);
            for (uint32_t i = 0u; i < n; ++i) {
                const uint8_t *row_p = src + 16u + static_cast<size_t>(i) * rec_stride;
                UmaGroupKey gk{};
                gk.valid_mask = SpReadU32Le(row_p + 0u);
                const uint32_t vvalid = SpReadU32Le(row_p + 4u);
                for (uint32_t k = 0u; k < K; ++k) {
                    gk.keys[k] = static_cast<int64_t>(SpReadU64Le(row_p + 8u + k * 8u));
                }
                auto it = pgroups.find(gk);
                if (it == pgroups.end()) {
                    if (out_idx + pgroups.size() >= desc->max_groups) {
                        return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
                    }
                    it = pgroups.emplace(gk, InitUmaGroupStates(desc->aggs, desc->num_aggs, agg_is_u64)).first;
                }
                auto &ag = it->second;
                for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                    const auto &as = desc->aggs[a];
                    if (as.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) { ++ag[a].lo; continue; }
                    const uint32_t u = agg_val_idx[a];
                    if (((vvalid >> u) & 1u) == 0u) continue;
                    const uint64_t vb = SpReadU64Le(row_p + 8u + (K + u) * 8u);
                    const double fv = agg_is_float[a]
                        ? tenzza::common::semantics::BitsToDouble(vb)
                        : (agg_is_u64[a] ? static_cast<double>(vb) : static_cast<double>(static_cast<int64_t>(vb)));
                    UpdateUmaAggVal(ag[a], as.agg_op, agg_is_signed[a], agg_is_u64[a], static_cast<int64_t>(vb), fv);
                }
            }
            rec.mem.clear();
        }
        spilled[p].clear();

        for (const auto &entry : pgroups) {
            WriteUmaGroupRow(out_idx++, K, desc->num_aggs, desc->aggs, entry, desc->out_group_keys,
                             desc->out_group_key_valid, desc->out_agg_lo, desc->out_agg_hi,
                             desc->out_agg_valid);
        }
    }
    cleanup_spills();

    if (K == 0u && out_idx == 0u) {
        WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo,
                                   desc->out_agg_hi, desc->out_agg_valid);
        out_idx = 1u;
    }

    if (!m8::flush()) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    inst->last_stats = qstats;
    result_out->out_group_count = static_cast<uint64_t>(out_idx);
    result_out->partitions_spilled = partitions_spilled;
    result_out->stats = qstats;
    result_out->status = TENZZA_PRIM_OK;
    return TENZZA_PRIM_OK;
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
            WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo,
                                       desc->out_agg_hi, desc->out_agg_valid);
        }
        result_out->status = TENZZA_PRIM_OK;
        return TENZZA_PRIM_OK;
    }

    // Codec validation, effective layout resolution, and Oversized Chunk Pre-Check.
    uint64_t pool_need = 4096ULL;
    uint64_t max_single_io_bytes = 0ULL;
    std::vector<uint8_t> eff_payload_layouts(
        static_cast<size_t>(desc->num_payload_cols) * desc->num_rgs, TZDB_SP_LAYOUT_WHOLE_RG);

    for (uint32_t rg = 0u; rg < desc->num_rgs; ++rg) {
        uint32_t rg_rows = 0u, rows_per_sp = TZDB_SUBPAGE_ROWS, nsp = 1u;
        const auto &ref_m = (desc->num_filter_cols > 0u) ? desc->filter_chunks[rg] : desc->payload_chunks[rg];
        ResolveRgSpLayoutUma(ref_m, desc->payload_chunks, desc->num_rgs, desc->num_payload_cols, rg,
                             rg_rows, rows_per_sp, nsp);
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
    if (desc->num_group_keys == 0u) {
        groups.emplace(UmaGroupKey{}, InitUmaGroupStates(desc->aggs, desc->num_aggs, agg_is_u64));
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

        uint32_t rg_rows = 0u, rows_per_sp = TZDB_SUBPAGE_ROWS, nsp = 1u;
        const auto &ref_m = (desc->num_filter_cols > 0u) ? desc->filter_chunks[rg] : desc->payload_chunks[rg];
        ResolveRgSpLayoutUma(ref_m, desc->payload_chunks, desc->num_rgs, desc->num_payload_cols, rg,
                             rg_rows, rows_per_sp, nsp);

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
        const int32_t lrc = LoadPayloadSubPagesUma(
            desc->payload_chunks, eff_payload_layouts, desc->num_rgs, desc->num_payload_cols, rg,
            rg_rows, rows_per_sp, nsp, hit_sps, uma_ptr, pool_need, cursor, sp_col_ptrs,
            payload_dms, qstats);
        if (lrc != TENZZA_PRIM_OK) return finish_err(lrc);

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
                    if (groups.size() >= desc->max_groups) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
                    it = groups.emplace(gk, InitUmaGroupStates(desc->aggs, desc->num_aggs, agg_is_u64)).first;
                }
                auto &ag = it->second;
                for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                    const auto &as = desc->aggs[a];
                    if (as.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) { ++ag[a].lo; continue; }
                    const uint32_t pc = as.payload_col_slot;
                    const auto &pm = desc->payload_chunks[pc * desc->num_rgs + rg];
                    int64_t iv = 0LL;
                    double fv = 0.0;
                    if (!DecodeSlotValue(sp_col_ptrs[pc][hi], payload_dms[pc], r, r - r0, iv, fv)) continue;
                    UpdateUmaAggVal(ag[a], as.agg_op, pm.is_signed != 0u, agg_is_u64[a], iv, fv);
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
        WriteUmaGroupRow(idx, desc->num_group_keys, desc->num_aggs, desc->aggs,
                         *flat[emit_order[idx]], desc->out_group_keys, desc->out_group_key_valid,
                         desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid);
    }

    inst->last_stats = qstats;
    result_out->out_group_count = static_cast<uint64_t>(emit_order.size());
    result_out->matched_rows = matched_rows;
    result_out->stats = qstats;
    result_out->status = TENZZA_PRIM_OK;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_exec_stage(uint64_t handle,
                                        const TenzzaGpuSchedulerStageReq *req,
                                        TenzzaGpuSchedulerStageResult *out) {
    if (out != nullptr) {
        std::memset(out, 0, sizeof(*out));
        out->struct_size = static_cast<uint32_t>(sizeof(*out));
    }
    if (req == nullptr || out == nullptr) {
        if (out != nullptr) out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    (void)handle;
    out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

} // extern "C"
