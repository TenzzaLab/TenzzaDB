// SPDX-License-Identifier: Apache-2.0
// Pure-C11-ABI host test driver for TenzzaDB GPU-Based Scheduler (compute-sanitizer
// memcheck & synccheck target). Links only libtenzza_engine.so via engine/include/.

#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"
#include "tenzza_version.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct TempChunkStore {
    int fd = -1;
    std::string path;
    uint64_t write_cursor = 0ULL;

    TempChunkStore() {
        char tmpl[] = "/tmp/tenzza_gpusched_test_XXXXXX";
        fd = ::mkstemp(tmpl);
        CHECK(fd >= 0, "mkstemp failed");
        path = tmpl;
    }

    ~TempChunkStore() {
        if (fd >= 0) ::close(fd);
        if (!path.empty()) ::unlink(path.c_str());
    }

    uint64_t AppendAligned(const std::vector<uint8_t> &bytes) {
        write_cursor = tzdb_align_up_u64(write_cursor, 4096ULL);
        const uint64_t off = write_cursor;
        size_t written = 0u;
        while (written < bytes.size()) {
            const ssize_t n = ::pwrite(fd, bytes.data() + written, bytes.size() - written,
                                       static_cast<off_t>(off + written));
            CHECK(n > 0, "pwrite failed");
            written += static_cast<size_t>(n);
        }
        write_cursor = off + bytes.size();
        return off;
    }
};

void WriteU32Le(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void WriteU64Le(uint8_t *p, uint64_t v) {
    WriteU32Le(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    WriteU32Le(p + 4u, static_cast<uint32_t>(v >> 32u));
}

bool RunningUnderGpuSanitizer() {
    if (const char *s = std::getenv("TENZZA_UNDER_SANITIZER")) {
        if (s[0] != '\0' && std::strcmp(s, "0") != 0) return true;
    }
    for (const char *env_name : {"CUDA_INJECTION64_PATH", "NVTX_INJECTION64_PATH",
                                 "NV_SANITIZER_INJECTION_PORT_BASE"}) {
        if (const char *v = std::getenv(env_name)) {
            if (v[0] != '\0') return true;
        }
    }
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find("libsanitizer") != std::string::npos ||
            line.find("compute-sanitizer/") != std::string::npos ||
            line.find("libcuda-injection") != std::string::npos ||
            line.find("libInterceptorInjectionTarget") != std::string::npos) {
            return true;
        }
    }
    return false;
}

void PackBitsU32(std::vector<uint8_t> &out, const std::vector<uint64_t> &deltas, uint32_t bw) {
    const uint32_t bytes = tzdb_bitpack_bytes_u64(static_cast<uint32_t>(deltas.size()), bw);
    const size_t base = out.size();
    out.resize(base + bytes, 0u);
    if (bw == 0u) return;
    if (bw <= 32u) {
        for (size_t i = 0u; i < deltas.size(); ++i) {
            const uint64_t bit_pos = static_cast<uint64_t>(i) * bw;
            const uint64_t widx = bit_pos >> 5u;
            const uint32_t boff = static_cast<uint32_t>(bit_pos & 31ULL);
            const uint32_t v = static_cast<uint32_t>(deltas[i] & ((bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL)));
            uint32_t w0 = tzdb_read_u32_le(out.data() + base + (widx << 2u));
            w0 |= (v << boff);
            WriteU32Le(out.data() + base + (widx << 2u), w0);
            if (boff + bw > 32u) {
                uint32_t w1 = tzdb_read_u32_le(out.data() + base + ((widx + 1ULL) << 2u));
                w1 |= (v >> (32u - boff));
                WriteU32Le(out.data() + base + ((widx + 1ULL) << 2u), w1);
            }
        }
    } else {
        for (size_t i = 0u; i < deltas.size(); ++i) {
            const uint64_t bit_pos = static_cast<uint64_t>(i) * bw;
            const uint64_t widx = bit_pos >> 6u;
            const uint32_t boff = static_cast<uint32_t>(bit_pos & 63ULL);
            const uint64_t v = (bw == 64u) ? deltas[i] : (deltas[i] & ((1ULL << bw) - 1ULL));
            uint64_t w0 = tzdb_read_u64_le(out.data() + base + (widx << 3u));
            w0 |= (v << boff);
            WriteU64Le(out.data() + base + (widx << 3u), w0);
            if (boff + bw > 64u) {
                uint64_t w1 = tzdb_read_u64_le(out.data() + base + ((widx + 1ULL) << 3u));
                w1 |= (v >> (64u - boff));
                WriteU64Le(out.data() + base + ((widx + 1ULL) << 3u), w1);
            }
        }
    }
}

template <typename T>
TenzzaGpuSchedColChunkMeta WriteRawFixedChunk(TempChunkStore &store,
                                              const std::vector<T> &vals,
                                              const std::vector<uint8_t> *valid_flags,
                                              uint64_t row_start,
                                              bool is_signed,
                                              bool is_floating) {
    const uint32_t n = static_cast<uint32_t>(vals.size());
    const uint32_t elem_b = static_cast<uint32_t>(sizeof(T));
    const uint32_t nsp = std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
                                            (n + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);

    std::vector<uint8_t> buf(16u + static_cast<size_t>(n) * elem_b, 0u);
    TzdbInnerRawFixedHeader hdr{n, elem_b, 0u, 0u};
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + 16u, vals.data(), static_cast<size_t>(n) * elem_b);

    uint32_t val_off = 0u;
    uint32_t val_bytes = 0u;
    uint64_t null_cnt = 0ULL;
    uint8_t val_mode = TZDB_VAL_ALL_VALID;
    if (valid_flags != nullptr) {
        val_mode = TZDB_VAL_BITMASK;
        val_off = tzdb_align_up_u32(static_cast<uint32_t>(buf.size()), 8u);
        val_bytes = tzdb_valid_bitmask_bytes(n);
        buf.resize(val_off + val_bytes, 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            if ((*valid_flags)[i]) {
                buf[val_off + (i >> 3u)] |= static_cast<uint8_t>(1u << (i & 7u));
            } else {
                ++null_cnt;
            }
        }
    }

    const uint64_t foff = store.AppendAligned(buf);
    TenzzaGpuSchedColChunkMeta meta{};
    meta.fd = store.fd;
    meta.file_offset = foff;
    meta.compressed_bytes = static_cast<uint32_t>(buf.size());
    meta.uncompressed_bytes = static_cast<uint32_t>(buf.size());
    meta.row_start = row_start;
    meta.row_count = n;
    meta.inner_codec = TZDB_INNER_RAW_FIXED;
    meta.outer_codec = 0u;
    meta.validity_mode = val_mode;
    meta.elem_bytes = static_cast<uint8_t>(elem_b);
    meta.is_signed = is_signed ? 1u : 0u;
    meta.is_floating = is_floating ? 1u : 0u;
    meta.null_count = null_cnt;
    meta.has_zone_map = 0u;
    meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
    meta.subpage_entry.num_subpages = static_cast<uint8_t>(nsp);
    meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
    meta.subpage_entry.header_bytes = 16u;
    meta.subpage_entry.valid_offset = val_off;
    meta.subpage_entry.valid_bytes = val_bytes;
    for (uint32_t s = 0u; s <= nsp; ++s) {
        const uint32_t r = std::min<uint32_t>(n, s * TZDB_SUBPAGE_ROWS);
        meta.subpage_entry.sp_offsets[s] = 16u + r * elem_b;
    }
    return meta;
}

TenzzaGpuSchedColChunkMeta WriteForBpChunkI64(TempChunkStore &store,
                                              const std::vector<int64_t> &vals,
                                              const std::vector<uint8_t> *valid_flags,
                                              uint64_t row_start,
                                              uint32_t elem_b) {
    const uint32_t n = static_cast<uint32_t>(vals.size());
    const uint32_t nsp = std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
                                            (n + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);
    int64_t min_v = vals[0];
    int64_t max_v = vals[0];
    for (uint32_t i = 0u; i < n; ++i) {
        if (valid_flags != nullptr && !(*valid_flags)[i]) continue;
        if (vals[i] < min_v) min_v = vals[i];
        if (vals[i] > max_v) max_v = vals[i];
    }
    const uint64_t span = static_cast<uint64_t>(max_v - min_v);
    const uint32_t bw = std::max<uint32_t>(1u, tzdb_bits_required_u64(span));

    std::vector<uint64_t> deltas(n, 0ULL);
    for (uint32_t i = 0u; i < n; ++i) {
        const int64_t v = (valid_flags != nullptr && !(*valid_flags)[i]) ? min_v : vals[i];
        deltas[i] = static_cast<uint64_t>(v - min_v);
    }

    std::vector<uint8_t> buf(24u, 0u);
    TzdbInnerForBpHeader hdr{};
    hdr.base_val = min_v;
    hdr.bit_width = bw;
    hdr.num_rows = n;
    hdr.elem_bytes = elem_b;
    hdr.flags = 0u;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    PackBitsU32(buf, deltas, bw);

    uint32_t val_off = 0u;
    uint32_t val_bytes = 0u;
    uint64_t null_cnt = 0ULL;
    uint8_t val_mode = TZDB_VAL_ALL_VALID;
    if (valid_flags != nullptr) {
        val_mode = TZDB_VAL_BITMASK;
        val_off = tzdb_align_up_u32(static_cast<uint32_t>(buf.size()), 8u);
        val_bytes = tzdb_valid_bitmask_bytes(n);
        buf.resize(val_off + val_bytes, 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            if ((*valid_flags)[i]) {
                buf[val_off + (i >> 3u)] |= static_cast<uint8_t>(1u << (i & 7u));
            } else {
                ++null_cnt;
            }
        }
    }

    const uint64_t foff = store.AppendAligned(buf);
    TenzzaGpuSchedColChunkMeta meta{};
    meta.fd = store.fd;
    meta.file_offset = foff;
    meta.compressed_bytes = static_cast<uint32_t>(buf.size());
    meta.uncompressed_bytes = static_cast<uint32_t>(buf.size());
    meta.row_start = row_start;
    meta.row_count = n;
    meta.min_i64 = min_v;
    meta.max_i64 = max_v;
    meta.null_count = null_cnt;
    meta.inner_codec = TZDB_INNER_FOR_BP;
    meta.outer_codec = 0u;
    meta.validity_mode = val_mode;
    meta.elem_bytes = static_cast<uint8_t>(elem_b);
    meta.is_signed = 1u;
    meta.is_floating = 0u;
    meta.has_zone_map = 1u;
    meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
    meta.subpage_entry.num_subpages = static_cast<uint8_t>(nsp);
    meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
    meta.subpage_entry.header_bytes = 24u;
    meta.subpage_entry.valid_offset = val_off;
    meta.subpage_entry.valid_bytes = val_bytes;
    meta.subpage_entry.aux_u32 = bw;
    // 7680 * bw is always a multiple of 64 bits (8 bytes), so every sub-page starts byte-aligned.
    for (uint32_t s = 0u; s <= nsp; ++s) {
        const uint32_t r = std::min<uint32_t>(n, s * TZDB_SUBPAGE_ROWS);
        meta.subpage_entry.sp_offsets[s] = 24u + tzdb_bitpack_bytes_u64(r, bw);
    }
    return meta;
}

void WriteU16Le(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void AppendBitmask(std::vector<uint8_t> &buf, const std::vector<uint8_t> *valid_flags, uint32_t n,
                   uint32_t &val_off_out, uint32_t &val_bytes_out, uint64_t &null_cnt_out,
                   uint8_t &val_mode_out) {
    val_off_out = 0u;
    val_bytes_out = 0u;
    null_cnt_out = 0ULL;
    val_mode_out = TZDB_VAL_ALL_VALID;
    if (valid_flags == nullptr) return;
    val_mode_out = TZDB_VAL_BITMASK;
    val_off_out = tzdb_align_up_u32(static_cast<uint32_t>(buf.size()), 8u);
    val_bytes_out = tzdb_valid_bitmask_bytes(n);
    buf.resize(val_off_out + val_bytes_out, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        if ((*valid_flags)[i]) {
            buf[val_off_out + (i >> 3u)] |= static_cast<uint8_t>(1u << (i & 7u));
        } else {
            ++null_cnt_out;
        }
    }
}

std::vector<uint8_t> EncodeZstdRawFrame(const uint8_t *src, size_t len) {
    std::vector<uint8_t> out;
    out.reserve(len + 16u);
    const uint8_t hdr[5] = {0x28u, 0xB5u, 0x2Fu, 0xFDu, 0xA0u}; // Magic + FHD (4B FCS, SingleSeg)
    out.insert(out.end(), hdr, hdr + 5u);
    uint8_t fcs[4]{};
    WriteU32Le(fcs, static_cast<uint32_t>(len));
    out.insert(out.end(), fcs, fcs + 4u);
    if (len == 0u) {
        out.push_back(1u);
        out.push_back(0u);
        out.push_back(0u);
        return out;
    }
    size_t pos = 0u;
    while (pos < len) {
        const size_t blk = std::min<size_t>(65536u, len - pos);
        const bool is_last = (pos + blk == len);
        const uint32_t bh = (static_cast<uint32_t>(blk) << 3u) | (is_last ? 1u : 0u);
        out.push_back(static_cast<uint8_t>(bh & 0xFFu));
        out.push_back(static_cast<uint8_t>((bh >> 8u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((bh >> 16u) & 0xFFu));
        out.insert(out.end(), src + pos, src + pos + blk);
        pos += blk;
    }
    return out;
}

std::vector<uint8_t> CompressOuterBlock(const uint8_t *src, uint32_t len, uint8_t codec,
                                        uint8_t &used_codec_out) {
    used_codec_out = codec;
    if (len == 0u || codec == TENZZA_CODEC_NONE) {
        used_codec_out = TENZZA_CODEC_NONE;
        return std::vector<uint8_t>(src, src + len);
    }
    if (codec == TENZZA_CODEC_ZSTD) {
        return EncodeZstdRawFrame(src, len);
    }
    const uint32_t max_comp = len * 2u + 4096u;
    std::vector<uint8_t> dst(max_comp, 0u);
    TenzzaCodecCompressPageDesc pd{};
    pd.uncompressed_bytes = len;
    pd.max_compressed_bytes = max_comp;
    pd.codec = static_cast<int32_t>(codec);
    uint32_t comp_bytes = 0u;
    int32_t pstatus = 0;
    const int32_t rc = tenzza_codec_compress_batch(
        &pd, 1u, src, len, dst.data(), dst.size(), TENZZA_CODEC_FLAG_HOST_IO, nullptr,
        &comp_bytes, &pstatus);
    if (rc == TENZZA_CODEC_OK && pstatus == TENZZA_CODEC_OK && comp_bytes > 0u) {
        dst.resize(comp_bytes);
        return dst;
    }
    used_codec_out = TENZZA_CODEC_NONE;
    return std::vector<uint8_t>(src, src + len);
}

// Wraps explicit uncompressed block slices into a TZMB outer frame and returns file-relative
// payload offsets of every block (`block_file_offs_out[b]`, with end sentinel at `[num_blocks]`).
std::vector<uint8_t> BuildOuterFrame(const std::vector<std::vector<uint8_t>> &blocks,
                                     uint8_t outer_codec,
                                     std::vector<uint32_t> &block_file_offs_out,
                                     uint32_t &total_uncomp_out) {
    const uint32_t nb = static_cast<uint32_t>(blocks.size());
    std::vector<TzdbOuterBlockDesc> descs(nb);
    std::vector<uint8_t> pay;
    uint32_t total_uncomp = 0u;
    for (uint32_t b = 0u; b < nb; ++b) {
        uint8_t used_c = outer_codec;
        std::vector<uint8_t> cb = CompressOuterBlock(
            blocks[b].data(), static_cast<uint32_t>(blocks[b].size()), outer_codec, used_c);
        descs[b].payload_offset = static_cast<uint32_t>(pay.size());
        descs[b].compressed_bytes = static_cast<uint32_t>(cb.size());
        descs[b].uncompressed_bytes = static_cast<uint32_t>(blocks[b].size());
        descs[b].codec = used_c;
        pay.insert(pay.end(), cb.begin(), cb.end());
        total_uncomp += static_cast<uint32_t>(blocks[b].size());
    }
    total_uncomp_out = total_uncomp;
    const uint32_t hdr_bytes =
        static_cast<uint32_t>(sizeof(TzdbOuterFrameHeader) + nb * sizeof(TzdbOuterBlockDesc));
    TzdbOuterFrameHeader fhdr{TZDB_OUTER_FRAME_MAGIC, nb, 65536u, total_uncomp};
    std::vector<uint8_t> frame(hdr_bytes + pay.size(), 0u);
    std::memcpy(frame.data(), &fhdr, sizeof(fhdr));
    std::memcpy(frame.data() + sizeof(fhdr), descs.data(), nb * sizeof(TzdbOuterBlockDesc));
    if (!pay.empty()) std::memcpy(frame.data() + hdr_bytes, pay.data(), pay.size());
    block_file_offs_out.resize(nb + 1u);
    for (uint32_t b = 0u; b < nb; ++b) block_file_offs_out[b] = hdr_bytes + descs[b].payload_offset;
    block_file_offs_out[nb] = hdr_bytes + static_cast<uint32_t>(pay.size());
    return frame;
}

TenzzaGpuSchedColChunkMeta FinalizeWholeRgMeta(TempChunkStore &store, const std::vector<uint8_t> &inner,
                                               uint32_t n, uint8_t inner_codec, uint8_t outer_codec,
                                               uint8_t vmode, uint8_t elem_b, uint8_t is_signed,
                                               uint64_t ncnt) {
    std::vector<uint8_t> disk = inner;
    if (outer_codec != TENZZA_CODEC_NONE) {
        std::vector<uint32_t> bo;
        uint32_t tu = 0u;
        disk = BuildOuterFrame({inner}, outer_codec, bo, tu);
    }
    TenzzaGpuSchedColChunkMeta m{};
    m.fd = store.fd;
    m.file_offset = store.AppendAligned(disk);
    m.compressed_bytes = static_cast<uint32_t>(disk.size());
    m.uncompressed_bytes = static_cast<uint32_t>(inner.size());
    m.row_count = n;
    m.inner_codec = inner_codec;
    m.outer_codec = outer_codec;
    m.validity_mode = vmode;
    m.elem_bytes = elem_b;
    m.is_signed = is_signed;
    m.null_count = ncnt;
    m.subpage_entry.layout_kind = TZDB_SP_LAYOUT_WHOLE_RG;
    return m;
}

TenzzaGpuSchedColChunkMeta FinalizePlanarMeta(TempChunkStore &store, const std::vector<uint8_t> &hdr_buf,
                                              const std::vector<uint8_t> &planes,
                                              const std::vector<uint8_t> &inner,
                                              uint32_t n, uint32_t num_planes, uint8_t inner_codec,
                                              uint8_t outer_codec, uint8_t vmode, uint8_t elem_b,
                                              uint8_t is_signed, uint64_t ncnt, uint32_t voff,
                                              uint32_t vbytes, bool has_trailing_val) {
    const uint32_t hdr_bytes = static_cast<uint32_t>(hdr_buf.size());
    const uint32_t nsp =
        std::min<uint32_t>(TZDB_SUBPAGES_PER_RG, (n + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);
    TenzzaGpuSchedColChunkMeta m{};
    m.fd = store.fd;
    m.row_count = n;
    m.inner_codec = inner_codec;
    m.outer_codec = outer_codec;
    m.validity_mode = vmode;
    m.elem_bytes = elem_b;
    m.is_signed = is_signed;
    m.null_count = ncnt;
    m.uncompressed_bytes = static_cast<uint32_t>(inner.size());
    m.subpage_entry.num_subpages = static_cast<uint8_t>(nsp);
    m.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
    m.subpage_entry.header_bytes = hdr_bytes;
    m.subpage_entry.valid_offset = voff;
    m.subpage_entry.valid_bytes = vbytes;
    if (outer_codec == TENZZA_CODEC_NONE) {
        m.file_offset = store.AppendAligned(inner);
        m.compressed_bytes = static_cast<uint32_t>(inner.size());
        if (num_planes == 1u) {
            m.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
            for (uint32_t s = 0u; s <= nsp; ++s) {
                m.subpage_entry.sp_offsets[s] = hdr_bytes + std::min<uint32_t>(n, s * TZDB_SUBPAGE_ROWS);
            }
        } else {
            m.subpage_entry.layout_kind = TZDB_SP_LAYOUT_PLANAR_INNER;
            m.subpage_entry.flags = (num_planes << 8u);
            m.subpage_entry.sp_offsets[0] = hdr_bytes;
        }
    } else {
        std::vector<std::vector<uint8_t>> blks;
        blks.push_back(hdr_buf);
        for (uint32_t p = 0u; p < num_planes; ++p) {
            for (uint32_t s = 0u; s < nsp; ++s) {
                const uint32_t r0 = s * TZDB_SUBPAGE_ROWS;
                const uint32_t r1 = std::min<uint32_t>(n, r0 + TZDB_SUBPAGE_ROWS);
                blks.emplace_back(planes.begin() + static_cast<size_t>(p) * n + r0,
                                  planes.begin() + static_cast<size_t>(p) * n + r1);
            }
        }
        if (has_trailing_val) blks.emplace_back(inner.begin() + hdr_bytes + planes.size(), inner.end());
        std::vector<uint32_t> bo;
        uint32_t tu = 0u;
        std::vector<uint8_t> frame = BuildOuterFrame(blks, outer_codec, bo, tu);
        m.file_offset = store.AppendAligned(frame);
        m.compressed_bytes = static_cast<uint32_t>(frame.size());
        m.subpage_entry.layout_kind = TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR;
        m.subpage_entry.aux_u32 = 1u;
        m.subpage_entry.flags =
            (num_planes << 8u) | (has_trailing_val ? TZDB_SP_FLAG_OUTER_VAL_BLOCK : 0u);
        m.subpage_entry.sp_offsets[0] = bo[1u];
    }
    return m;
}

TenzzaGpuSchedColChunkMeta FinalizeBitpackSpMeta(TempChunkStore &store, const std::vector<uint8_t> &hdr_buf,
                                                 const std::vector<uint8_t> &inner, uint32_t n,
                                                 uint32_t bw, uint8_t inner_codec, uint8_t outer_codec,
                                                 uint8_t vmode, uint8_t elem_b, uint8_t is_signed,
                                                 uint64_t ncnt, uint32_t voff, uint32_t vbytes,
                                                 bool has_trailing_val) {
    const uint32_t hdr_bytes = static_cast<uint32_t>(hdr_buf.size());
    const uint32_t nsp =
        std::min<uint32_t>(TZDB_SUBPAGES_PER_RG, (n + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);
    TenzzaGpuSchedColChunkMeta m{};
    m.fd = store.fd;
    m.row_count = n;
    m.inner_codec = inner_codec;
    m.outer_codec = outer_codec;
    m.validity_mode = vmode;
    m.elem_bytes = elem_b;
    m.is_signed = is_signed;
    m.null_count = ncnt;
    m.uncompressed_bytes = static_cast<uint32_t>(inner.size());
    m.subpage_entry.num_subpages = static_cast<uint8_t>(nsp);
    m.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
    m.subpage_entry.header_bytes = hdr_bytes;
    m.subpage_entry.valid_offset = voff;
    m.subpage_entry.valid_bytes = vbytes;
    if (outer_codec == TENZZA_CODEC_NONE) {
        m.file_offset = store.AppendAligned(inner);
        m.compressed_bytes = static_cast<uint32_t>(inner.size());
        m.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
        m.subpage_entry.aux_u32 = bw;
        for (uint32_t s = 0u; s <= nsp; ++s) {
            m.subpage_entry.sp_offsets[s] =
                hdr_bytes + tzdb_bitpack_bytes_u32(std::min<uint32_t>(n, s * TZDB_SUBPAGE_ROWS), bw);
        }
    } else {
        std::vector<std::vector<uint8_t>> blks;
        blks.push_back(hdr_buf);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * TZDB_SUBPAGE_ROWS;
            const uint32_t r1 = std::min<uint32_t>(n, r0 + TZDB_SUBPAGE_ROWS);
            blks.emplace_back(inner.begin() + hdr_bytes + tzdb_bitpack_bytes_u32(r0, bw),
                              inner.begin() + hdr_bytes + tzdb_bitpack_bytes_u32(r1, bw));
        }
        if (has_trailing_val) {
            blks.emplace_back(inner.begin() + hdr_bytes + tzdb_bitpack_bytes_u32(n, bw), inner.end());
            m.subpage_entry.flags = TZDB_SP_FLAG_OUTER_VAL_BLOCK;
        }
        std::vector<uint32_t> bo;
        uint32_t tu = 0u;
        std::vector<uint8_t> frame = BuildOuterFrame(blks, outer_codec, bo, tu);
        m.file_offset = store.AppendAligned(frame);
        m.compressed_bytes = static_cast<uint32_t>(frame.size());
        m.subpage_entry.layout_kind = TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS;
        m.subpage_entry.aux_u32 = 1u;
        for (uint32_t s = 0u; s <= nsp; ++s) m.subpage_entry.sp_offsets[s] = bo[1u + s];
    }
    return m;
}

TenzzaGpuSchedColChunkMeta WriteConstantChunkI64(TempChunkStore &store, int64_t val, uint32_t n,
                                                 const std::vector<uint8_t> *valid_flags,
                                                 uint8_t outer_codec) {
    std::vector<uint8_t> inner(8u, 0u);
    WriteU64Le(inner.data(), static_cast<uint64_t>(val));
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);
    return FinalizeWholeRgMeta(store, inner, n, TZDB_INNER_CONSTANT, outer_codec, vmode, 8u, 1u, ncnt);
}

TenzzaGpuSchedColChunkMeta WriteRleChunkI32(TempChunkStore &store, const std::vector<int32_t> &vals,
                                            const std::vector<uint8_t> *valid_flags,
                                            uint8_t outer_codec) {
    const uint32_t n = static_cast<uint32_t>(vals.size());
    std::vector<int32_t> rvals;
    std::vector<uint32_t> rlens;
    for (uint32_t i = 0u; i < n; ) {
        uint32_t j = i + 1u;
        while (j < n && vals[j] == vals[i]) ++j;
        rvals.push_back(vals[i]);
        rlens.push_back(j - i);
        i = j;
    }
    const uint32_t nr = static_cast<uint32_t>(rvals.size());
    const uint32_t vp = tzdb_align_up_u32(nr * 4u, 4u);
    std::vector<uint8_t> inner(16u + vp + nr * 4u, 0u);
    TzdbInnerRleHeader hdr{nr, 4u, n, 0u};
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + 16u, rvals.data(), nr * 4u);
    std::memcpy(inner.data() + 16u + vp, rlens.data(), nr * 4u);
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);
    return FinalizeWholeRgMeta(store, inner, n, TZDB_INNER_RLE, outer_codec, vmode, 4u, 1u, ncnt);
}

TenzzaGpuSchedColChunkMeta WriteDeltaForBpChunkI64(TempChunkStore &store,
                                                   const std::vector<int64_t> &vals,
                                                   const std::vector<uint8_t> *valid_flags) {
    const uint32_t n = static_cast<uint32_t>(vals.size());
    int64_t min_d = std::numeric_limits<int64_t>::max(), max_d = std::numeric_limits<int64_t>::min();
    for (uint32_t i = 1u; i < n; ++i) {
        min_d = std::min(min_d, vals[i] - vals[i - 1u]);
        max_d = std::max(max_d, vals[i] - vals[i - 1u]);
    }
    const uint32_t bw = std::max<uint32_t>(1u, tzdb_bits_required_u64(static_cast<uint64_t>(max_d - min_d)));
    std::vector<uint64_t> adj(n > 1u ? n - 1u : 0u, 0ULL);
    for (uint32_t i = 1u; i < n; ++i) adj[i - 1u] = static_cast<uint64_t>((vals[i] - vals[i - 1u]) - min_d);
    std::vector<uint8_t> inner(32u, 0u);
    TzdbInnerDeltaForBpHeader hdr{vals[0], min_d, bw, n, 8u, 0u};
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    PackBitsU32(inner, adj, bw);
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);
    return FinalizeWholeRgMeta(store, inner, n, TZDB_INNER_DELTA_FOR_BP, 0u, vmode, 8u, 1u, ncnt);
}

TenzzaGpuSchedColChunkMeta WriteDictBpChunkI64(TempChunkStore &store, const std::vector<int64_t> &dict,
                                               const std::vector<uint32_t> &codes,
                                               const std::vector<uint8_t> *valid_flags, uint8_t outer_codec) {
    const uint32_t n = static_cast<uint32_t>(codes.size()), nd = static_cast<uint32_t>(dict.size());
    const uint32_t bw = std::max<uint32_t>(1u, tzdb_bits_required_u64(nd > 1u ? nd - 1u : 0u));
    std::vector<uint8_t> hdr_buf(24u + tzdb_align_up_u32(nd * 8u, 4u), 0u);
    TzdbInnerDictBpHeader hdr{nd, 8u, bw, n, 0u, 0u};
    std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_buf.data() + 24u, dict.data(), nd * 8u);
    std::vector<uint8_t> inner = hdr_buf;
    PackBitsU32(inner, std::vector<uint64_t>(codes.begin(), codes.end()), bw);
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);
    return FinalizeBitpackSpMeta(store, hdr_buf, inner, n, bw, TZDB_INNER_DICT_BP, outer_codec,
                                 vmode, 8u, 1u, ncnt, voff, vbytes, vmode == TZDB_VAL_BITMASK);
}

TenzzaGpuSchedColChunkMeta WriteByteSplitChunkI64(TempChunkStore &store, const std::vector<int64_t> &vals,
                                                  const std::vector<uint8_t> *valid_flags,
                                                  uint32_t active_bytes, uint32_t bs_flags,
                                                  uint64_t scale_factor, uint8_t outer_codec,
                                                  bool planar_subpages) {
    const uint32_t n = static_cast<uint32_t>(vals.size());
    const uint64_t scale = ((bs_flags & TZDB_BS_FLAG_SCALED) && scale_factor > 1ULL) ? scale_factor : 1ULL;
    uint64_t base_val = static_cast<uint64_t>(vals[0]);
    if ((bs_flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u) {
        int64_t mn = std::numeric_limits<int64_t>::max();
        for (uint32_t i = 0u; i < n; ++i) if (!valid_flags || (*valid_flags)[i]) mn = std::min(mn, vals[i]);
        base_val = static_cast<uint64_t>(mn);
    }
    std::vector<uint8_t> hdr_buf(32u, 0u);
    TzdbInnerByteSplitHeader hdr{base_val, n, 8u, active_bytes, bs_flags, scale_factor};
    std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
    std::vector<uint8_t> planes(static_cast<size_t>(active_bytes) * n, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        uint64_t enc = 0ULL;
        if (bs_flags & TZDB_BS_FLAG_ZIGZAG_DELTA) {
            if (i > 0u) {
                const int64_t sd = (vals[i] - vals[i - 1u]) / static_cast<int64_t>(scale);
                enc = (static_cast<uint64_t>(sd) << 1u) ^ static_cast<uint64_t>(sd >> 63u);
            }
        } else {
            const int64_t v = (valid_flags && !(*valid_flags)[i]) ? static_cast<int64_t>(base_val) : vals[i];
            enc = static_cast<uint64_t>(v - static_cast<int64_t>(base_val)) / scale;
        }
        for (uint32_t b = 0u; b < active_bytes; ++b) {
            planes[static_cast<size_t>(b) * n + i] = static_cast<uint8_t>((enc >> (b * 8u)) & 0xFFu);
        }
    }
    std::vector<uint8_t> inner = hdr_buf;
    inner.insert(inner.end(), planes.begin(), planes.end());
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);
    if (!planar_subpages) {
        return FinalizeWholeRgMeta(store, inner, n, TZDB_INNER_BYTE_SPLIT, outer_codec, vmode, 8u, 1u, ncnt);
    }
    return FinalizePlanarMeta(store, hdr_buf, planes, inner, n, active_bytes, TZDB_INNER_BYTE_SPLIT,
                              outer_codec, vmode, 8u, 1u, ncnt, voff, vbytes, vmode == TZDB_VAL_BITMASK);
}

TenzzaGpuSchedColChunkMeta WriteDictBsChunkI64(TempChunkStore &store, const std::vector<int64_t> &dict,
                                               const std::vector<uint32_t> &codes,
                                               const std::vector<uint8_t> *valid_flags,
                                               uint32_t code_bytes, uint8_t outer_codec) {
    const uint32_t n = static_cast<uint32_t>(codes.size()), nd = static_cast<uint32_t>(dict.size());
    std::vector<uint8_t> hdr_buf(32u + tzdb_align_up_u32(nd * 8u, 8u), 0u);
    TzdbInnerDictBsHeader hdr{nd, 8u, code_bytes, n, 0u, {0u, 0u, 0u}};
    std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_buf.data() + 32u, dict.data(), nd * 8u);
    std::vector<uint8_t> planes(static_cast<size_t>(code_bytes) * n, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        planes[i] = static_cast<uint8_t>(codes[i] & 0xFFu);
        if (code_bytes == 2u) planes[n + i] = static_cast<uint8_t>((codes[i] >> 8u) & 0xFFu);
    }
    std::vector<uint8_t> inner = hdr_buf;
    inner.insert(inner.end(), planes.begin(), planes.end());
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);
    return FinalizePlanarMeta(store, hdr_buf, planes, inner, n, code_bytes, TZDB_INNER_DICT_BYTE_SPLIT,
                              outer_codec, vmode, 8u, 1u, ncnt, voff, vbytes, vmode == TZDB_VAL_BITMASK);
}

TenzzaGpuSchedColChunkMeta WriteVarcharConstChunk(TempChunkStore &store, const std::string &str,
                                                  uint32_t n, const std::vector<uint8_t> *valid_flags) {
    std::vector<uint8_t> inner(16u + str.size(), 0u);
    TzdbInnerVarcharConstHeader hdr{n, static_cast<uint32_t>(str.size()), 0u, 0u};
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    if (!str.empty()) std::memcpy(inner.data() + 16u, str.data(), str.size());
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);
    return FinalizeWholeRgMeta(store, inner, n, TZDB_INNER_VARCHAR_CONSTANT, 0u, vmode, 0u, 0u, ncnt);
}

TenzzaGpuSchedColChunkMeta WriteVarcharRawSplitChunk(TempChunkStore &store,
                                                     const std::vector<std::string> &strs,
                                                     const std::vector<uint8_t> *valid_flags,
                                                     uint8_t outer_codec) {
    const uint32_t n = static_cast<uint32_t>(strs.size());
    const uint32_t nsp = std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
                                            (n + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);
    std::vector<uint32_t> offs(n + 1u, 0u);
    std::vector<uint8_t> sbytes;
    for (uint32_t i = 0u; i < n; ++i) {
        offs[i] = static_cast<uint32_t>(sbytes.size());
        if (!valid_flags || (*valid_flags)[i]) {
            sbytes.insert(sbytes.end(), strs[i].begin(), strs[i].end());
        }
    }
    offs[n] = static_cast<uint32_t>(sbytes.size());
    std::vector<uint8_t> hdr_buf(16u, 0u);
    TzdbInnerVarcharRawHeader hdr{n, static_cast<uint32_t>(sbytes.size()), 0u, 0u};
    std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
    const uint32_t bytes_off = 16u + (n + 1u) * 4u;
    std::vector<uint8_t> inner(bytes_off + sbytes.size(), 0u);
    std::memcpy(inner.data(), hdr_buf.data(), 16u);
    std::memcpy(inner.data() + 16u, offs.data(), (n + 1u) * 4u);
    if (!sbytes.empty()) std::memcpy(inner.data() + bytes_off, sbytes.data(), sbytes.size());
    uint32_t voff = 0u, vbytes = 0u;
    uint64_t ncnt = 0ULL;
    uint8_t vmode = TZDB_VAL_ALL_VALID;
    AppendBitmask(inner, valid_flags, n, voff, vbytes, ncnt, vmode);

    TenzzaGpuSchedColChunkMeta m{};
    m.fd = store.fd;
    m.row_count = n;
    m.inner_codec = TZDB_INNER_VARCHAR_RAW;
    m.outer_codec = outer_codec;
    m.validity_mode = vmode;
    m.null_count = ncnt;
    m.uncompressed_bytes = static_cast<uint32_t>(inner.size());
    m.subpage_entry.layout_kind = TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT;
    m.subpage_entry.num_subpages = static_cast<uint8_t>(nsp);
    m.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
    m.subpage_entry.header_bytes = 16u;
    m.subpage_entry.valid_offset = voff;
    m.subpage_entry.valid_bytes = vbytes;

    if (outer_codec == TENZZA_CODEC_NONE) {
        m.file_offset = store.AppendAligned(inner);
        m.compressed_bytes = static_cast<uint32_t>(inner.size());
        for (uint32_t s = 0u; s <= nsp; ++s) {
            const uint32_t r = std::min<uint32_t>(n, s * TZDB_SUBPAGE_ROWS);
            m.subpage_entry.sp_offsets[s] = bytes_off + offs[r];
        }
    } else {
        // Non-overlapping offsets blocks (s < nsp-1 has sp_rows entries; last has sp_rows+1)!
        std::vector<std::vector<uint8_t>> blks;
        blks.push_back(hdr_buf);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * TZDB_SUBPAGE_ROWS;
            const uint32_t r1 = std::min<uint32_t>(n, r0 + TZDB_SUBPAGE_ROWS);
            const uint32_t cnt = (s + 1u == nsp) ? (r1 - r0 + 1u) : (r1 - r0);
            const uint8_t *p = reinterpret_cast<const uint8_t *>(offs.data() + r0);
            blks.emplace_back(p, p + cnt * 4u);
        }
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * TZDB_SUBPAGE_ROWS;
            const uint32_t r1 = std::min<uint32_t>(n, r0 + TZDB_SUBPAGE_ROWS);
            blks.emplace_back(sbytes.begin() + offs[r0], sbytes.begin() + offs[r1]);
        }
        if (vmode == TZDB_VAL_BITMASK) {
            blks.emplace_back(inner.begin() + bytes_off + sbytes.size(), inner.end());
            m.subpage_entry.flags = TZDB_SP_FLAG_OUTER_VAL_BLOCK;
        }
        std::vector<uint32_t> bo;
        uint32_t tu = 0u;
        std::vector<uint8_t> frame = BuildOuterFrame(blks, outer_codec, bo, tu);
        m.file_offset = store.AppendAligned(frame);
        m.compressed_bytes = static_cast<uint32_t>(frame.size());
        m.subpage_entry.aux_u32 = 1u;
        m.subpage_entry.sp_offsets[0] = bo[1u];
    }
    return m;
}

void EncodeFcStream(const std::vector<std::string> &dict, std::vector<uint32_t> &ro_out,
                    std::vector<uint32_t> &roo_out, std::vector<uint8_t> &fc_out,
                    uint32_t &total_bytes_out) {
    const uint32_t nd = static_cast<uint32_t>(dict.size());
    const uint32_t ng = (nd + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
    ro_out.assign(ng, 0u);
    roo_out.assign(ng, 0u);
    fc_out.clear();
    uint32_t opos = 0u;
    for (uint32_t g = 0u; g < ng; ++g) {
        ro_out[g] = static_cast<uint32_t>(fc_out.size());
        roo_out[g] = opos;
        const uint32_t eb = g * TZDB_FC_RESTART_INTERVAL;
        const uint32_t ee = std::min<uint32_t>(eb + TZDB_FC_RESTART_INTERVAL, nd);
        for (uint32_t e = eb; e < ee; ++e) {
            uint32_t lcp = 0u;
            if (e > eb) {
                const auto &prev = dict[e - 1u];
                const auto &cur = dict[e];
                const uint32_t lim = std::min<uint32_t>(255u, static_cast<uint32_t>(std::min(prev.size(), cur.size())));
                while (lcp < lim && prev[lcp] == cur[lcp]) ++lcp;
            }
            const uint32_t slen = static_cast<uint32_t>(dict[e].size()) - lcp;
            fc_out.push_back(static_cast<uint8_t>(lcp));
            if (slen < 255u) {
                fc_out.push_back(static_cast<uint8_t>(slen));
            } else {
                fc_out.push_back(255u);
                uint8_t b4[4]{};
                WriteU32Le(b4, slen);
                fc_out.insert(fc_out.end(), b4, b4 + 4u);
            }
            fc_out.insert(fc_out.end(), dict[e].begin() + lcp, dict[e].end());
            opos += static_cast<uint32_t>(dict[e].size());
        }
    }
    total_bytes_out = opos;
}

TenzzaGpuSchedColChunkMeta WriteVarcharFcDictChunk(TempChunkStore &store,
                                                   const std::vector<std::string> &dict,
                                                   const std::vector<uint32_t> &codes,
                                                   uint8_t outer_codec) {
    const uint32_t n = static_cast<uint32_t>(codes.size());
    const uint32_t nd = static_cast<uint32_t>(dict.size());
    const uint32_t bw = std::max<uint32_t>(1u, tzdb_bits_required_u64(nd > 1u ? nd - 1u : 0u));
    const uint32_t cbytes = tzdb_bitpack_bytes_u32(n, bw);
    std::vector<uint32_t> ro, roo;
    std::vector<uint8_t> fc;
    uint32_t total_db = 0u;
    EncodeFcStream(dict, ro, roo, fc, total_db);
    const uint32_t ng = static_cast<uint32_t>(ro.size());
    const uint32_t fc_pad = tzdb_align_up_u32(static_cast<uint32_t>(fc.size()), 4u);
    const uint32_t hdr_bytes = 32u + ng * 8u + fc_pad;
    uint64_t ncnt = 0ULL;
    for (uint32_t c : codes) if (c == 0u) ++ncnt;

    std::vector<uint8_t> hdr_buf(hdr_bytes, 0u);
    TzdbInnerVarcharFcDictHeader hdr{nd, ncnt > 0ULL ? 1u : 0u, TZDB_NO_EMPTY_CODE, total_db,
                                     static_cast<uint32_t>(fc.size()), bw, cbytes,
                                     TZDB_FC_RESTART_INTERVAL};
    std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(hdr_buf.data() + 32u, ro.data(), ng * 4u);
    std::memcpy(hdr_buf.data() + 32u + ng * 4u, roo.data(), ng * 4u);
    if (!fc.empty()) std::memcpy(hdr_buf.data() + 32u + ng * 8u, fc.data(), fc.size());

    std::vector<uint8_t> inner = hdr_buf;
    PackBitsU32(inner, std::vector<uint64_t>(codes.begin(), codes.end()), bw);
    // Realistic .tzdb metadata: nullable FC dict sets validity_mode=TZDB_VAL_BITMASK (no trailing mask).
    const uint8_t vmode = (ncnt > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    return FinalizeBitpackSpMeta(store, hdr_buf, inner, n, bw, TZDB_INNER_VARCHAR_SORTED_FC_DICT,
                                 outer_codec, vmode, 0u, 0u, ncnt, 0u, 0u, false);
}

TenzzaGpuSchedColChunkMeta WriteVarcharDictSubstreamChunk(TempChunkStore &store,
                                                          const std::vector<std::string> &dict,
                                                          const std::vector<uint32_t> &codes,
                                                          uint32_t code_bytes, uint8_t ends_mode,
                                                          uint8_t bytes_backwards,
                                                          uint8_t outer_codec) {
    const uint32_t n = static_cast<uint32_t>(codes.size()), nd = static_cast<uint32_t>(dict.size());
    uint64_t ncnt = 0ULL;
    for (uint32_t c : codes) if (c == 0u) ++ncnt;
    std::vector<uint8_t> hdr_buf;
    TzdbInnerVarcharDictSubstreamHeader hdr{};
    hdr.num_rows = n;
    hdr.dict_entries = nd;
    hdr.empty_code = TZDB_NO_EMPTY_CODE;
    hdr.code_bytes = code_bytes;
    hdr.has_null = ncnt > 0ULL ? 1u : 0u;
    hdr.bytes_backwards = bytes_backwards;
    hdr.ends_mode = ends_mode;
    if (ends_mode == 2u) {
        std::vector<uint32_t> ro, roo;
        std::vector<uint8_t> fc;
        uint32_t total_db = 0u;
        EncodeFcStream(dict, ro, roo, fc, total_db);
        const uint32_t ng = static_cast<uint32_t>(ro.size());
        hdr.total_dict_bytes = total_db;
        hdr.ends_bytes = ng * 8u;
        hdr.fc_stream_bytes = static_cast<uint32_t>(fc.size());
        const uint32_t ep = tzdb_align_up_u32(hdr.ends_bytes, 8u);
        hdr_buf.assign(32u + ep + tzdb_align_up_u32(hdr.fc_stream_bytes, 8u), 0u);
        std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
        std::memcpy(hdr_buf.data() + 32u, ro.data(), ng * 4u);
        std::memcpy(hdr_buf.data() + 32u + ng * 4u, roo.data(), ng * 4u);
        if (!fc.empty()) std::memcpy(hdr_buf.data() + 32u + ep, fc.data(), fc.size());
    } else {
        uint32_t total_db = 0u;
        for (const auto &s : dict) total_db += static_cast<uint32_t>(s.size());
        hdr.total_dict_bytes = total_db;
        hdr.ends_bytes = (ends_mode == 1u) ? (nd * 2u) : (nd * 4u);
        const uint32_t ep = tzdb_align_up_u32(hdr.ends_bytes, 8u);
        hdr_buf.assign(32u + ep + tzdb_align_up_u32(total_db, 8u), 0u);
        std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));
        uint32_t acc = 0u;
        for (uint32_t e = 0u; e < nd; ++e) {
            const uint32_t ln = static_cast<uint32_t>(dict[e].size());
            acc += ln;
            if (ends_mode == 1u) WriteU16Le(hdr_buf.data() + 32u + e * 2u, static_cast<uint16_t>(ln));
            else WriteU32Le(hdr_buf.data() + 32u + e * 4u, acc);
            if (ln > 0u) {
                const uint32_t off = (bytes_backwards != 0u) ? (total_db - acc) : (acc - ln);
                std::memcpy(hdr_buf.data() + 32u + ep + off, dict[e].data(), ln);
            }
        }
    }
    std::vector<uint8_t> planes(static_cast<size_t>(code_bytes) * n, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        planes[i] = static_cast<uint8_t>(codes[i] & 0xFFu);
        if (code_bytes >= 2u) planes[n + i] = static_cast<uint8_t>((codes[i] >> 8u) & 0xFFu);
    }
    std::vector<uint8_t> inner = hdr_buf;
    inner.insert(inner.end(), planes.begin(), planes.end());
    // Realistic .tzdb metadata: nullable dict-substream sets validity_mode=TZDB_VAL_BITMASK (no trailing mask).
    const uint8_t vmode = (ncnt > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    return FinalizePlanarMeta(store, hdr_buf, planes, inner, n, code_bytes,
                              TZDB_INNER_VARCHAR_DICT_SUBSTREAM, outer_codec, vmode, 0u, 0u, ncnt,
                              0u, 0u, false);
}

uint64_t QueryLiveBytes(int32_t dev) {
    TenzzaMemoryArbitratorStats st{};
    CHECK(tenzza_mem_arbitrator_stats(dev, &st) == TENZZA_PRIM_OK, "arbitrator stats failed");
    return st.query_live_bytes;
}

struct RefGroup {
    uint64_t cnt_star = 0ULL;
    uint64_t cnt_col = 0ULL;
    __int128 sum_i128 = 0;
    double sum_f64 = 0.0;
    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    double min_f64 = std::numeric_limits<double>::infinity();
    double max_f64 = -std::numeric_limits<double>::infinity();
    uint64_t valid_i64 = 0ULL;
    uint64_t valid_f64 = 0ULL;
};

} // namespace

int main() {
    int32_t dev_count = 0;
    CHECK(tenzza_device_count(&dev_count) == TENZZA_OK && dev_count > 0, "no GPU device");
    const int32_t dev = 0;

    // 1. Probe
    TenzzaGpuSchedulerCaps caps{};
    CHECK(tenzza_gpu_scheduler_probe(dev, &caps) == TENZZA_PRIM_OK, "probe failed");
    CHECK(caps.abi_version == 1u, "abi_version != 1");
    CHECK(caps.available == 1u && caps.mapped_ring_ok == 1u, "scheduler unavailable");
    CHECK(caps.transport_kind != TENZZA_GPUSCHED_TRANSPORT_NONE, "transport_kind NONE");
    std::printf("[TEST] probe OK (transport=%u, io_uring=%u, rec_pool=%llu MiB, sanitizer=%u)\n",
                caps.transport_kind, caps.io_uring_ok,
                static_cast<unsigned long long>(caps.recommended_pool_bytes >> 20),
                RunningUnderGpuSanitizer() ? 1u : 0u);

    // 2. Create -> verify 0 bytes idle GPU VRAM!
    CHECK(QueryLiveBytes(dev) == 0ULL, "pre-create query_live_bytes != 0");
    TenzzaGpuSchedulerConfig cfg{};
    cfg.vram_pool_budget_bytes = 64ULL << 20;
    cfg.host_spill_cap_bytes = 32ULL << 20;
    cfg.sq_ring_capacity = 1024u;
    cfg.wave_budget_ms = 2u;
    cfg.max_in_flight_ios = 64u;
    cfg.enable_coalescing = 1u;
    cfg.prefer_o_direct = 1u;

    uint64_t sched = 0ULL;
    CHECK(tenzza_gpu_scheduler_create(dev, &cfg, &sched) == TENZZA_PRIM_OK && sched != 0ULL,
          "create failed");
    CHECK(QueryLiveBytes(dev) == 0ULL, "create leaked idle GPU VRAM");
    std::printf("[TEST] create OK (idle query_live_bytes == 0)\n");

    // 3. Build 4-RG (491,520 rows = 64 sub-pages) RAW_FIXED sparse + FOR_BP dense fixtures.
    constexpr uint32_t kRGs = 4u;
    constexpr uint32_t kRgRows = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS; // 122,880
    constexpr uint32_t kNumGroups = 32u;
    TempChunkStore store;

    std::vector<TenzzaGpuSchedColChunkMeta> raw_flt(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> raw_grp(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> raw_val_i64(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> raw_val_f64(kRGs);

    std::vector<TenzzaGpuSchedColChunkMeta> bp_flt(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> bp_grp(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> bp_val(kRGs);

    std::map<int64_t, RefGroup> sparse_ref;
    std::map<int64_t, RefGroup> dense_ref;
    uint64_t sparse_expected_matches = 0ULL;
    uint64_t dense_expected_matches = 0ULL;

    for (uint32_t rg = 0u; rg < kRGs; ++rg) {
        std::vector<int32_t> flt_v(kRgRows, 0);
        std::vector<uint8_t> flt_ok(kRgRows, 1u);
        std::vector<int32_t> grp_v(kRgRows, 0);
        std::vector<int64_t> vi64(kRgRows, 0LL);
        std::vector<uint8_t> val_ok(kRgRows, 1u);
        std::vector<double> vf64(kRgRows, 0.0);

        std::vector<int64_t> bp_f(kRgRows, 0LL);
        std::vector<int64_t> bp_g(kRgRows, 0LL);
        std::vector<int64_t> bp_x(kRgRows, 0LL);
        std::vector<uint8_t> bp_ok(kRgRows, 1u);

        const uint32_t active_sp = (rg * 3u + 2u) % TZDB_SUBPAGES_PER_RG;
        for (uint32_t sp = 0u; sp < TZDB_SUBPAGES_PER_RG; ++sp) {
            for (uint32_t lr = 0u; lr < TZDB_SUBPAGE_ROWS; ++lr) {
                const uint32_t r = sp * TZDB_SUBPAGE_ROWS + lr;
                // Sparse RAW_FIXED: only sub-page `active_sp` has matching key 777777
                if (sp == active_sp && (lr % 32u == 5u)) {
                    flt_v[r] = 777777;
                } else {
                    flt_v[r] = static_cast<int32_t>((r + rg * 13u) % 50000u);
                }
                if (lr % 97u == 0u) flt_ok[r] = 0u;

                const int32_t g = static_cast<int32_t>((rg * 7u + lr) % kNumGroups);
                grp_v[r] = g;
                const int64_t x = ((lr & 1u) ? -1LL : 1LL) * static_cast<int64_t>(1000LL + (lr % 500u) + rg * 10u);
                vi64[r] = x;
                vf64[r] = static_cast<double>(x) * 0.25;
                if (lr % 11u == 0u) val_ok[r] = 0u;

                if (flt_ok[r] && flt_v[r] == 777777) {
                    ++sparse_expected_matches;
                    RefGroup &ref = sparse_ref[static_cast<int64_t>(g)];
                    ++ref.cnt_star;
                    if (val_ok[r]) {
                        ++ref.cnt_col;
                        ref.sum_i128 += x;
                        ref.sum_f64 += vf64[r];
                        ref.min_i64 = std::min(ref.min_i64, x);
                        ref.max_i64 = std::max(ref.max_i64, x);
                        ref.min_f64 = std::min(ref.min_f64, vf64[r]);
                        ref.max_f64 = std::max(ref.max_f64, vf64[r]);
                        ++ref.valid_i64;
                        ++ref.valid_f64;
                    }
                }

                // Dense FOR_BP: ~50% of all rows in every sub-page match `bp_f BETWEEN 1000 AND 1999`
                const int64_t bf = 1000LL + static_cast<int64_t>((r + rg) % 2000u);
                const int64_t bg = static_cast<int64_t>((sp * 5u + lr) % kNumGroups);
                const int64_t bx = -500LL + static_cast<int64_t>((r * 3u + rg) % 4096u);
                bp_f[r] = bf;
                bp_g[r] = bg;
                bp_x[r] = bx;
                if (lr % 19u == 0u) bp_ok[r] = 0u;

                if (bf >= 1000LL && bf <= 1999LL) {
                    ++dense_expected_matches;
                    RefGroup &dref = dense_ref[bg];
                    ++dref.cnt_star;
                    if (bp_ok[r]) {
                        ++dref.cnt_col;
                        dref.sum_i128 += bx;
                        dref.min_i64 = std::min(dref.min_i64, bx);
                        dref.max_i64 = std::max(dref.max_i64, bx);
                        ++dref.valid_i64;
                    }
                }
            }
        }

        const uint64_t rs = static_cast<uint64_t>(rg) * kRgRows;
        raw_flt[rg] = WriteRawFixedChunk<int32_t>(store, flt_v, &flt_ok, rs, true, false);
        raw_grp[rg] = WriteRawFixedChunk<int32_t>(store, grp_v, nullptr, rs, true, false);
        raw_val_i64[rg] = WriteRawFixedChunk<int64_t>(store, vi64, &val_ok, rs, true, false);
        raw_val_f64[rg] = WriteRawFixedChunk<double>(store, vf64, &val_ok, rs, false, true);

        bp_flt[rg] = WriteForBpChunkI64(store, bp_f, nullptr, rs, 4u);
        bp_grp[rg] = WriteForBpChunkI64(store, bp_g, nullptr, rs, 4u);
        bp_val[rg] = WriteForBpChunkI64(store, bp_x, &bp_ok, rs, 8u);
    }

    // 4. Test A: Sparse RAW_FIXED grouped scan+agg (verifies 16-way Sub-Page pruning & bit-exact aggs)
    {
        std::vector<TenzzaGpuSchedColChunkMeta> pay_chunks;
        pay_chunks.insert(pay_chunks.end(), raw_grp.begin(), raw_grp.end());
        pay_chunks.insert(pay_chunks.end(), raw_val_i64.begin(), raw_val_i64.end());
        pay_chunks.insert(pay_chunks.end(), raw_val_f64.begin(), raw_val_f64.end());

        TenzzaGpuSchedPredSpec pred{};
        pred.col_slot = 0u;
        pred.op = TENZZA_GPUSCHED_PRED_EQ;
        pred.lo_i64 = 777777LL;

        const uint32_t gkey_slots[1] = {0u};
        TenzzaGpuSchedAggSpec aggs[8]{};
        aggs[0] = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        aggs[1] = {TENZZA_GPUSCHED_AGG_COUNT_COL, 1u, 1u, 0u};
        aggs[2] = {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 2u, 0u};
        aggs[3] = {TENZZA_GPUSCHED_AGG_SUM_F64, 2u, 3u, 0u};
        aggs[4] = {TENZZA_GPUSCHED_AGG_MIN_I64, 1u, 4u, 0u};
        aggs[5] = {TENZZA_GPUSCHED_AGG_MAX_I64, 1u, 5u, 0u};
        aggs[6] = {TENZZA_GPUSCHED_AGG_MIN_F64, 2u, 6u, 0u};
        aggs[7] = {TENZZA_GPUSCHED_AGG_MAX_F64, 2u, 7u, 0u};

        std::vector<int64_t> out_gk(64u, 0LL);
        std::vector<uint8_t> out_gkv(64u, 0u);
        std::vector<std::vector<uint64_t>> out_lo(8u, std::vector<uint64_t>(64u, 0ULL));
        std::vector<std::vector<int64_t>> out_hi(8u, std::vector<int64_t>(64u, 0LL));
        std::vector<std::vector<uint8_t>> out_val(8u, std::vector<uint8_t>(64u, 0u));

        int64_t *gk_ptrs[1] = {out_gk.data()};
        uint8_t *gkv_ptrs[1] = {out_gkv.data()};
        uint64_t *lo_ptrs[8];
        int64_t *hi_ptrs[8];
        uint8_t *val_ptrs[8];
        for (int a = 0; a < 8; ++a) {
            lo_ptrs[a] = out_lo[a].data();
            hi_ptrs[a] = out_hi[a].data();
            val_ptrs[a] = out_val[a].data();
        }

        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = kRGs;
        desc.num_filter_cols = 1u;
        desc.num_payload_cols = 3u;
        desc.num_preds = 1u;
        desc.num_group_keys = 1u;
        desc.num_aggs = 8u;
        desc.max_groups = 64u;
        desc.filter_chunks = raw_flt.data();
        desc.payload_chunks = pay_chunks.data();
        desc.preds = &pred;
        desc.group_key_payload_slots = gkey_slots;
        desc.aggs = aggs;
        desc.out_group_keys = gk_ptrs;
        desc.out_group_key_valid = gkv_ptrs;
        desc.out_agg_lo = lo_ptrs;
        desc.out_agg_hi = hi_ptrs;
        desc.out_agg_valid = val_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
              "sparse RAW_FIXED exec failed");
        CHECK(QueryLiveBytes(dev) == 0ULL, "sparse exec leaked VRAM");
        CHECK(res.matched_rows == sparse_expected_matches, "sparse matched_rows mismatch");
        CHECK(res.out_group_count == sparse_ref.size(), "sparse group count mismatch");
        CHECK(res.stats.waves_executed > 0ULL, "sparse waves_executed == 0");
        CHECK(res.stats.subpages_read == kRGs, "sparse subpages_read != 4");
        CHECK(res.stats.subpages_skipped == kRGs * (TZDB_SUBPAGES_PER_RG - 1u),
              "sparse subpages_skipped mismatch");

        for (uint64_t i = 0ULL; i < res.out_group_count; ++i) {
            CHECK(out_gkv[i] == 1u, "group key should be valid");
            auto it = sparse_ref.find(out_gk[i]);
            CHECK(it != sparse_ref.end(), "unexpected group key");
            const RefGroup &ref = it->second;
            CHECK(out_lo[0][i] == ref.cnt_star, "COUNT(*) mismatch");
            CHECK(out_lo[1][i] == ref.cnt_col, "COUNT(col) mismatch");
            const __int128 got_sum =
                (static_cast<__int128>(out_hi[2][i]) << 64) | static_cast<__int128>(out_lo[2][i]);
            CHECK(got_sum == ref.sum_i128, "SUM_I128 mismatch");
            double got_f64 = 0.0;
            std::memcpy(&got_f64, &out_lo[3][i], sizeof(double));
            CHECK(std::fabs(got_f64 - ref.sum_f64) < 1e-6, "SUM_F64 mismatch");
            CHECK(static_cast<int64_t>(out_lo[4][i]) == ref.min_i64, "MIN_I64 mismatch");
            CHECK(static_cast<int64_t>(out_lo[5][i]) == ref.max_i64, "MAX_I64 mismatch");
            double got_min_f = 0.0, got_max_f = 0.0;
            std::memcpy(&got_min_f, &out_lo[6][i], sizeof(double));
            std::memcpy(&got_max_f, &out_lo[7][i], sizeof(double));
            CHECK(got_min_f == ref.min_f64 && got_max_f == ref.max_f64, "MIN/MAX_F64 mismatch");
        }
        std::printf("[TEST] Sparse RAW_FIXED PASS (waves=%llu, sp_read=%llu, sp_skipped=%llu)\n",
                    static_cast<unsigned long long>(res.stats.waves_executed),
                    static_cast<unsigned long long>(res.stats.subpages_read),
                    static_cast<unsigned long long>(res.stats.subpages_skipped));
    }

    // 5. Test B: Dense FOR_BP grouped scan+agg (verifies FOR_BP sub-page decode + coalesced_ios > 0)
    {
        std::vector<TenzzaGpuSchedColChunkMeta> pay_chunks;
        pay_chunks.insert(pay_chunks.end(), bp_grp.begin(), bp_grp.end());
        pay_chunks.insert(pay_chunks.end(), bp_val.begin(), bp_val.end());

        TenzzaGpuSchedPredSpec pred{};
        pred.col_slot = 0u;
        pred.op = TENZZA_GPUSCHED_PRED_BETWEEN;
        pred.lo_i64 = 1000LL;
        pred.hi_i64 = 1999LL;

        const uint32_t gkey_slots[1] = {0u};
        TenzzaGpuSchedAggSpec aggs[5]{};
        aggs[0] = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        aggs[1] = {TENZZA_GPUSCHED_AGG_COUNT_COL, 1u, 1u, 0u};
        aggs[2] = {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 2u, 0u};
        aggs[3] = {TENZZA_GPUSCHED_AGG_MIN_I64, 1u, 3u, 0u};
        aggs[4] = {TENZZA_GPUSCHED_AGG_MAX_I64, 1u, 4u, 0u};

        std::vector<int64_t> out_gk(64u, 0LL);
        std::vector<std::vector<uint64_t>> out_lo(5u, std::vector<uint64_t>(64u, 0ULL));
        std::vector<std::vector<int64_t>> out_hi(5u, std::vector<int64_t>(64u, 0LL));
        int64_t *gk_ptrs[1] = {out_gk.data()};
        uint64_t *lo_ptrs[5];
        int64_t *hi_ptrs[5];
        for (int a = 0; a < 5; ++a) {
            lo_ptrs[a] = out_lo[a].data();
            hi_ptrs[a] = out_hi[a].data();
        }

        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = kRGs;
        desc.num_filter_cols = 1u;
        desc.num_payload_cols = 2u;
        desc.num_preds = 1u;
        desc.num_group_keys = 1u;
        desc.num_aggs = 5u;
        desc.max_groups = 64u;
        desc.filter_chunks = bp_flt.data();
        desc.payload_chunks = pay_chunks.data();
        desc.preds = &pred;
        desc.group_key_payload_slots = gkey_slots;
        desc.aggs = aggs;
        desc.out_group_keys = gk_ptrs;
        desc.out_agg_lo = lo_ptrs;
        desc.out_agg_hi = hi_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
              "dense FOR_BP exec failed");
        CHECK(QueryLiveBytes(dev) == 0ULL, "dense exec leaked VRAM");
        CHECK(res.matched_rows == dense_expected_matches, "dense matched_rows mismatch");
        CHECK(res.out_group_count == dense_ref.size(), "dense group count mismatch");
        CHECK(res.stats.waves_executed > 0ULL, "dense waves_executed == 0");
        CHECK(res.stats.subpages_read == kRGs * TZDB_SUBPAGES_PER_RG, "dense subpages_read mismatch");
        CHECK(res.stats.coalesced_ios > 0ULL, "dense coalesced_ios == 0");

        for (uint64_t i = 0ULL; i < res.out_group_count; ++i) {
            auto it = dense_ref.find(out_gk[i]);
            CHECK(it != dense_ref.end(), "unexpected dense group key");
            const RefGroup &ref = it->second;
            CHECK(out_lo[0][i] == ref.cnt_star, "dense COUNT(*) mismatch");
            CHECK(out_lo[1][i] == ref.cnt_col, "dense COUNT(col) mismatch");
            const __int128 got_sum =
                (static_cast<__int128>(out_hi[2][i]) << 64) | static_cast<__int128>(out_lo[2][i]);
            CHECK(got_sum == ref.sum_i128, "dense SUM_I128 mismatch");
            CHECK(static_cast<int64_t>(out_lo[3][i]) == ref.min_i64, "dense MIN_I64 mismatch");
            CHECK(static_cast<int64_t>(out_lo[4][i]) == ref.max_i64, "dense MAX_I64 mismatch");
        }
        std::printf("[TEST] Dense FOR_BP PASS (waves=%llu, sp_read=%llu, coalesced_ios=%llu)\n",
                    static_cast<unsigned long long>(res.stats.waves_executed),
                    static_cast<unsigned long long>(res.stats.subpages_read),
                    static_cast<unsigned long long>(res.stats.coalesced_ios));
    }

    // 6. Test C: Oversized Chunk Pre-Check -> TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS cleanly!
    {
        TenzzaGpuSchedulerConfig tiny_cfg = cfg; tiny_cfg.vram_pool_budget_bytes = 65536ULL;
        uint64_t tiny_sched = 0ULL; CHECK(tenzza_gpu_scheduler_create(dev, &tiny_cfg, &tiny_sched) == TENZZA_PRIM_OK, "tiny create");
        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t out_cnt = 0ULL, *lo_ptrs[1] = {&out_cnt};
        TenzzaGpuSchedScanAggDesc desc{}; desc.num_rgs = kRGs; desc.num_filter_cols = 1u; desc.num_aggs = 1u; desc.max_groups = 1u;
        desc.filter_chunks = raw_flt.data(); desc.aggs = &agg; desc.out_agg_lo = lo_ptrs;
        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(tiny_sched, &desc, &res) == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS &&
              res.status == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS && QueryLiveBytes(dev) == 0ULL &&
              tenzza_gpu_scheduler_destroy(tiny_sched) == TENZZA_PRIM_OK, "oversized pre-check");
        std::printf("[TEST] Oversized Chunk Pre-Check PASS\n");
    }

    // 7. Test D: Injected bad fd / EIO aborts in <100ms & recovers cleanly on next valid query!
    {
        std::vector<TenzzaGpuSchedColChunkMeta> bad_flt = raw_flt; bad_flt[1].fd = -1;
        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t out_cnt = 0ULL, *lo_ptrs[1] = {&out_cnt};
        TenzzaGpuSchedScanAggDesc desc{}; desc.num_rgs = kRGs; desc.num_filter_cols = 1u; desc.num_aggs = 1u; desc.max_groups = 1u;
        desc.filter_chunks = bad_flt.data(); desc.aggs = &agg; desc.out_agg_lo = lo_ptrs;
        TenzzaGpuSchedScanAggResult res{}, rec_res{};
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double io_abort_limit_ms = RunningUnderGpuSanitizer() ? 10000.0 : 100.0;
        CHECK(rc == TENZZA_PRIM_ERR_IO && res.status == TENZZA_PRIM_ERR_IO && ms < io_abort_limit_ms && QueryLiveBytes(dev) == 0ULL, "bad fd abort");
        desc.filter_chunks = raw_flt.data();
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &rec_res) == TENZZA_PRIM_OK &&
              out_cnt == static_cast<uint64_t>(kRGs) * kRgRows && QueryLiveBytes(dev) == 0ULL, "bad fd recovery");
        std::printf("[TEST] Injected IO Error Abort (%.2f ms) + Clean Recovery PASS\n", ms);
    }

    // 8. Test E: CancellationToken mid-wave abort (<10ms) + clean recovery!
    {
        uint64_t tok = 0ULL; CHECK(tenzza_cancel_token_create(dev, &tok) == TENZZA_PRIM_OK && tok != 0ULL, "cancel create");
        constexpr uint32_t kCancelRGs = 48u;
        std::vector<TenzzaGpuSchedColChunkMeta> c_flt(kCancelRGs), c_pay(kCancelRGs * 2u);
        for (uint32_t rg = 0u; rg < kCancelRGs; ++rg) {
            c_flt[rg] = bp_flt[rg % kRGs]; c_pay[rg] = bp_grp[rg % kRGs]; c_pay[kCancelRGs + rg] = bp_val[rg % kRGs];
        }
        TenzzaGpuSchedPredSpec pred{}; pred.col_slot = 0u; pred.op = TENZZA_GPUSCHED_PRED_BETWEEN; pred.lo_i64 = 1000LL; pred.hi_i64 = 1999LL;
        const uint32_t gkey_slots[1] = {0u};
        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        std::vector<int64_t> out_gk(64u, 0LL); std::vector<uint64_t> out_cnt(64u, 0ULL);
        int64_t *gk_ptrs[1] = {out_gk.data()}; uint64_t *lo_ptrs[1] = {out_cnt.data()};
        TenzzaGpuSchedScanAggDesc desc{};
        desc.cancel_token_handle = tok; desc.num_rgs = kCancelRGs; desc.num_filter_cols = 1u; desc.num_payload_cols = 2u;
        desc.num_preds = 1u; desc.num_group_keys = 1u; desc.num_aggs = 1u; desc.max_groups = 64u;
        desc.filter_chunks = c_flt.data(); desc.payload_chunks = c_pay.data(); desc.preds = &pred;
        desc.group_key_payload_slots = gkey_slots; desc.aggs = &agg; desc.out_group_keys = gk_ptrs; desc.out_agg_lo = lo_ptrs;
        std::atomic<int64_t> trigger_ns{0};
        std::thread cancel_thr([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            trigger_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(), std::memory_order_release);
            (void)tenzza_cancel_token_trigger(tok);
        });
        TenzzaGpuSchedScanAggResult res{};
        const int32_t rc = tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res);
        const int64_t done_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        cancel_thr.join();
        const double cancel_limit_ms = RunningUnderGpuSanitizer() ? 10000.0 : 10.0;
        if (rc == TENZZA_PRIM_ERR_CANCELLED) {
            const double after_ms = static_cast<double>(done_ns - trigger_ns.load(std::memory_order_acquire)) / 1e6;
            CHECK(after_ms < cancel_limit_ms, "mid-wave cancel >= 10 ms");
            std::printf("[TEST] Mid-wave Cancellation PASS (abort=%.2f ms, waves=%llu)\n", after_ms, static_cast<unsigned long long>(res.stats.waves_executed));
        } else {
            CHECK(rc == TENZZA_PRIM_OK, "unexpected cancel race");
            const auto ct0 = std::chrono::steady_clock::now();
            const int32_t crc = tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res);
            const double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ct0).count();
            CHECK(crc == TENZZA_PRIM_ERR_CANCELLED && cms < cancel_limit_ms, "pre-triggered cancel >= 10 ms");
            std::printf("[TEST] Pre-triggered Cancellation PASS (abort=%.2f ms)\n", cms);
        }
        CHECK(QueryLiveBytes(dev) == 0ULL && tenzza_cancel_token_destroy(tok) == TENZZA_PRIM_OK, "cancel cleanup");
        uint64_t rec_cnt = 0ULL, *rec_lo[1] = {&rec_cnt};
        TenzzaGpuSchedScanAggDesc rec_desc{}; rec_desc.num_rgs = kRGs; rec_desc.num_filter_cols = 1u; rec_desc.num_aggs = 1u; rec_desc.max_groups = 1u;
        rec_desc.filter_chunks = raw_flt.data(); rec_desc.aggs = &agg; rec_desc.out_agg_lo = rec_lo;
        TenzzaGpuSchedScanAggResult rec_res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &rec_desc, &rec_res) == TENZZA_PRIM_OK &&
              rec_cnt == static_cast<uint64_t>(kRGs) * kRgRows && QueryLiveBytes(dev) == 0ULL, "post-cancel recovery");
    }

    // 9. Test G (P0-2): 16 coalesced nullable FOR_BP sub-pages exceeding naive single-run staging headroom
    {
        std::vector<int32_t> f_vals(kRgRows, 1); std::vector<int64_t> p_vals(kRgRows, 0LL); std::vector<uint8_t> p_ok(kRgRows, 1u);
        __int128 ref_sum = 0; uint64_t ref_cnt_col = 0ULL;
        int64_t ref_min = std::numeric_limits<int64_t>::max(), ref_max = std::numeric_limits<int64_t>::min();
        for (uint32_t r = 0u; r < kRgRows; ++r) {
            const int64_t v = -1000000000LL + static_cast<int64_t>((r * 17389ULL) % 2000000000ULL);
            p_vals[r] = v;
            if ((r % 13u) == 0u) p_ok[r] = 0u;
            else { ++ref_cnt_col; ref_sum += v; ref_min = std::min(ref_min, v); ref_max = std::max(ref_max, v); }
        }
        TenzzaGpuSchedColChunkMeta f_meta = WriteRawFixedChunk<int32_t>(store, f_vals, nullptr, 0ULL, true, false);
        TenzzaGpuSchedColChunkMeta p_meta = WriteForBpChunkI64(store, p_vals, &p_ok, 0ULL, 8u);
        TenzzaGpuSchedAggSpec aggs[5] = {
            {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_COUNT_COL, 0u, 1u, 0u},
            {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 2u, 0u}, {TENZZA_GPUSCHED_AGG_MIN_I64, 0u, 3u, 0u},
            {TENZZA_GPUSCHED_AGG_MAX_I64, 0u, 4u, 0u}};
        uint64_t out_lo[5]{}, *lo_ptrs[5] = {&out_lo[0], &out_lo[1], &out_lo[2], &out_lo[3], &out_lo[4]};
        int64_t out_hi[5]{}, *hi_ptrs[5] = {&out_hi[0], &out_hi[1], &out_hi[2], &out_hi[3], &out_hi[4]};
        TenzzaGpuSchedScanAggDesc desc{}; desc.num_rgs = 1u; desc.num_filter_cols = 1u; desc.num_payload_cols = 1u;
        desc.num_aggs = 5u; desc.max_groups = 1u; desc.filter_chunks = &f_meta; desc.payload_chunks = &p_meta;
        desc.aggs = aggs; desc.out_agg_lo = lo_ptrs; desc.out_agg_hi = hi_ptrs;
        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK &&
              res.stats.subpages_read == TZDB_SUBPAGES_PER_RG && res.stats.coalesced_ios > 0ULL &&
              out_lo[0] == kRgRows && out_lo[1] == ref_cnt_col &&
              ((static_cast<__int128>(out_hi[2]) << 64) | static_cast<__int128>(out_lo[2])) == ref_sum &&
              static_cast<int64_t>(out_lo[3]) == ref_min && static_cast<int64_t>(out_lo[4]) == ref_max &&
              QueryLiveBytes(dev) == 0ULL, "P0-2 coalesced nullable FOR_BP");
        std::printf("[TEST] P0-2 16 Coalesced Nullable FOR_BP Sub-Pages PASS (coalesced_ios=%llu)\n", static_cast<unsigned long long>(res.stats.coalesced_ios));
    }

    // 10. Test H (P1-4): UINT64 >= 2^63 SUM_I128 exact unsigned carry (no negative sign-extension!)
    {
        constexpr uint32_t kU64Rows = 1024u; std::vector<uint64_t> u_vals(kU64Rows, 0ULL);
        unsigned __int128 expected_u128 = 0;
        for (uint32_t r = 0u; r < kU64Rows; ++r) { u_vals[r] = (1ULL << 63) + 17ULL + static_cast<uint64_t>(r) * 1000003ULL; expected_u128 += u_vals[r]; }
        TenzzaGpuSchedColChunkMeta u_meta = WriteRawFixedChunk<uint64_t>(store, u_vals, nullptr, 0ULL, false, false);
        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 0u, 0u};
        uint64_t out_lo = 0ULL, *lo_ptrs[1] = {&out_lo}; int64_t out_hi = 0LL, *hi_ptrs[1] = {&out_hi};
        TenzzaGpuSchedScanAggDesc desc{}; desc.num_rgs = 1u; desc.num_payload_cols = 1u; desc.num_aggs = 1u; desc.max_groups = 1u;
        desc.payload_chunks = &u_meta; desc.aggs = &agg; desc.out_agg_lo = lo_ptrs; desc.out_agg_hi = hi_ptrs;
        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK, "P1-4 exec");
        const unsigned __int128 got_u128 = (static_cast<unsigned __int128>(static_cast<uint64_t>(out_hi)) << 64) | out_lo;
        CHECK(out_hi > 0LL && got_u128 == expected_u128 && QueryLiveBytes(dev) == 0ULL, "P1-4 UINT64 SUM_I128");
        std::printf("[TEST] P1-4 UINT64 >= 2^63 SUM_I128 PASS (hi=%lld, lo=%llu)\n", static_cast<long long>(out_hi), static_cast<unsigned long long>(out_lo));
    }

    // 11. Test I (P1-2): DuckDB 1.3.0 NaN & -0.0 float total-order predicates + GROUP BY merge
    {
        auto bits_to_f64 = [](uint64_t b) -> double { double d = 0.0; std::memcpy(&d, &b, sizeof(d)); return d; };
        const double neg_zero = bits_to_f64(0x8000000000000000ULL), pos_zero = 0.0;
        const double nan_a = bits_to_f64(0x7FF8000000000001ULL), nan_b = bits_to_f64(0xFFF8000000001234ULL);
        const double pos_inf = std::numeric_limits<double>::infinity(), neg_inf = -pos_inf;
        constexpr uint32_t kFRows = 800u; std::vector<double> fvals(kFRows, 0.0); std::vector<uint8_t> fvalid(kFRows, 1u);
        uint64_t exp_eq_nan = 0ULL, exp_ge_zero = 0ULL;
        for (uint32_t r = 0u; r < kFRows; ++r) {
            switch (r % 8u) {
                case 0u: fvals[r] = neg_zero; ++exp_ge_zero; break;
                case 1u: fvals[r] = pos_zero; ++exp_ge_zero; break;
                case 2u: fvals[r] = nan_a; ++exp_eq_nan; ++exp_ge_zero; break;
                case 3u: fvals[r] = nan_b; ++exp_eq_nan; ++exp_ge_zero; break;
                case 4u: fvals[r] = pos_inf; ++exp_ge_zero; break;
                case 5u: fvals[r] = neg_inf; break;
                case 6u: fvals[r] = -2.5; break;
                default: fvals[r] = 1.5; fvalid[r] = 0u; break;
            }
        }
        TenzzaGpuSchedColChunkMeta f_meta = WriteRawFixedChunk<double>(store, fvals, &fvalid, 0ULL, false, true);
        TenzzaGpuSchedAggSpec agg1 = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t out_cnt = 0ULL, *lo1[1] = {&out_cnt};
        TenzzaGpuSchedPredSpec pred{}; pred.col_slot = 0u; pred.flags = 1u;
        TenzzaGpuSchedScanAggDesc pd{}; pd.num_rgs = 1u; pd.num_filter_cols = 1u; pd.num_preds = 1u; pd.num_aggs = 1u;
        pd.max_groups = 1u; pd.filter_chunks = &f_meta; pd.preds = &pred; pd.aggs = &agg1; pd.out_agg_lo = lo1;
        TenzzaGpuSchedScanAggResult pr{};
        pred.op = TENZZA_GPUSCHED_PRED_EQ; pred.lo_f64 = bits_to_f64(0x7FF8000000000000ULL);
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &pd, &pr) == TENZZA_PRIM_OK && out_cnt == exp_eq_nan, "P1-2 EQ NaN");
        pred.op = TENZZA_GPUSCHED_PRED_GE; pred.lo_f64 = 0.0;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &pd, &pr) == TENZZA_PRIM_OK && out_cnt == exp_ge_zero, "P1-2 GE 0.0");

        const uint32_t gslots[1] = {0u};
        TenzzaGpuSchedAggSpec aggs[2] = {{TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_F64, 0u, 1u, 0u}};
        std::vector<int64_t> out_gk(16u, 0LL); std::vector<uint8_t> out_gkv(16u, 0u);
        std::vector<uint64_t> ocnt(16u, 0ULL), osum(16u, 0ULL);
        int64_t *gk_ptrs[1] = {out_gk.data()}; uint8_t *gkv_ptrs[1] = {out_gkv.data()};
        uint64_t *lo_ptrs[2] = {ocnt.data(), osum.data()};
        TenzzaGpuSchedScanAggDesc gd{}; gd.num_rgs = 1u; gd.num_payload_cols = 1u; gd.num_group_keys = 1u; gd.num_aggs = 2u;
        gd.max_groups = 16u; gd.payload_chunks = &f_meta; gd.group_key_payload_slots = gslots; gd.aggs = aggs;
        gd.out_group_keys = gk_ptrs; gd.out_group_key_valid = gkv_ptrs; gd.out_agg_lo = lo_ptrs;
        TenzzaGpuSchedScanAggResult gr{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &gd, &gr) == TENZZA_PRIM_OK && gr.out_group_count == 6ULL, "P1-2 float GROUP BY");
        bool saw_zero = false, saw_nan = false;
        for (uint64_t i = 0ULL; i < gr.out_group_count; ++i) {
            if (out_gkv[i] == 0u) CHECK(ocnt[i] == 100ULL, "P1-2 NULL grp");
            else if (static_cast<uint64_t>(out_gk[i]) == 0ULL) { saw_zero = true; CHECK(ocnt[i] == 200ULL, "P1-2 zero grp"); }
            else if (static_cast<uint64_t>(out_gk[i]) == 0x7FF8000000000000ULL) { saw_nan = true; CHECK(ocnt[i] == 200ULL && osum[i] == 0x7FF8000000000000ULL, "P1-2 NaN grp"); }
        }
        CHECK(saw_zero && saw_nan && QueryLiveBytes(dev) == 0ULL, "P1-2 complete");
        std::printf("[TEST] P1-2 DuckDB Float Total-Order Predicates & GROUP BY Merge PASS\n");
    }

    // 12. Test J (P0-6, P1-3, P1-6): Validation guards & non-64-aligned sub-page WHOLE_RG fallback
    {
        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t out_cnt = 0ULL, *lo_ptrs[1] = {&out_cnt}, *null_lo[1] = {nullptr};
        TenzzaGpuSchedScanAggResult r{};
        TenzzaGpuSchedScanAggDesc d{}; d.num_rgs = 1u; d.num_aggs = 1u; d.max_groups = 1u; d.aggs = &agg; d.out_agg_lo = lo_ptrs;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_INVALID_ARG, "P0-6 zero-col");
        d.num_filter_cols = 1u; d.filter_chunks = raw_flt.data(); d.limit_k = 10u; d.order_agg_slot = 5u;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_INVALID_ARG, "P1-6 bad order_agg_slot");
        d.limit_k = 0u; d.order_agg_slot = 0u; d.out_agg_lo = null_lo;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_INVALID_ARG, "P1-6 null out_agg_lo[0]");
        TenzzaGpuSchedAggSpec bad_agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 2u, 0u};
        d.aggs = &bad_agg; d.out_agg_lo = lo_ptrs;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_INVALID_ARG, "P2 bad dst_slot");
        std::vector<int64_t> vals(300u, 10LL); std::vector<uint8_t> valid(300u, 1u);
        for (uint32_t i = 0u; i < 300u; i += 3u) valid[i] = 0u;
        TenzzaGpuSchedColChunkMeta pm = WriteRawFixedChunk<int64_t>(store, vals, &valid, 0ULL, true, false);
        pm.subpage_entry.rows_per_sp = 100u; pm.subpage_entry.num_subpages = 3u;
        for (uint32_t s = 0u; s <= 3u; ++s) pm.subpage_entry.sp_offsets[s] = 16u + s * 100u * 8u;
        TenzzaGpuSchedAggSpec sum_agg = {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 0u, 0u};
        uint64_t s_lo = 0ULL, *s_lo_p[1] = {&s_lo}; int64_t s_hi = 0LL, *s_hi_p[1] = {&s_hi};
        TenzzaGpuSchedScanAggDesc fd{}; fd.num_rgs = 1u; fd.num_payload_cols = 1u; fd.num_aggs = 1u; fd.max_groups = 1u;
        fd.payload_chunks = &pm; fd.aggs = &sum_agg; fd.out_agg_lo = s_lo_p; fd.out_agg_hi = s_hi_p;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &fd, &r) == TENZZA_PRIM_OK && s_hi == 0LL && s_lo == 2000ULL &&
              QueryLiveBytes(dev) == 0ULL, "P1-3 non-64-aligned fallback");
        std::printf("[TEST] P0-6/P1-3/P1-6 Validation & WHOLE_RG Fallback Guards PASS\n");
    }

    // 13. Test K: All Fixed Compressed Inner Codecs (CONSTANT, RLE, DELTA_FOR_BP, DICT_BP,
    //     BYTE_SPLIT [FOR/SCALED/ZIGZAG_DELTA], DICT_BYTE_SPLIT [1B & 2B])
    {
        constexpr uint32_t kN = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS;
        std::vector<int32_t> flt_v(kN, 0);
        for (uint32_t r = 0u; r < kN; ++r) {
            if ((r / TZDB_SUBPAGE_ROWS) % 4u == 1u) flt_v[r] = 7;
        }
        TenzzaGpuSchedColChunkMeta flt_m =
            WriteRawFixedChunk<int32_t>(store, flt_v, nullptr, 0ULL, true, false);
        TenzzaGpuSchedPredSpec fpred{};
        fpred.col_slot = 0u;
        fpred.op = TENZZA_GPUSCHED_PRED_EQ;
        fpred.lo_i64 = 7LL;

        auto verify_fixed_col = [&](const char *label, const TenzzaGpuSchedColChunkMeta &pm,
                                    const std::vector<int64_t> &ref_vals,
                                    const std::vector<uint8_t> *ref_ok) {
            uint64_t exp_cnt = 0ULL;
            __int128 exp_sum = 0;
            int64_t exp_mn = std::numeric_limits<int64_t>::max();
            int64_t exp_mx = std::numeric_limits<int64_t>::min();
            for (uint32_t r = 0u; r < kN; ++r) {
                if (flt_v[r] != 7) continue;
                if (ref_ok && !(*ref_ok)[r]) continue;
                ++exp_cnt;
                exp_sum += ref_vals[r];
                exp_mn = std::min(exp_mn, ref_vals[r]);
                exp_mx = std::max(exp_mx, ref_vals[r]);
            }
            TenzzaGpuSchedAggSpec aggs[4] = {
                {TENZZA_GPUSCHED_AGG_COUNT_COL, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 1u, 0u},
                {TENZZA_GPUSCHED_AGG_MIN_I64, 0u, 2u, 0u}, {TENZZA_GPUSCHED_AGG_MAX_I64, 0u, 3u, 0u},
            };
            uint64_t olo[4]{}; int64_t ohi[4]{};
            uint64_t *lop[4] = {&olo[0], &olo[1], &olo[2], &olo[3]};
            int64_t *hip[4] = {&ohi[0], &ohi[1], &ohi[2], &ohi[3]};
            TenzzaGpuSchedScanAggDesc d{};
            d.num_rgs = 1u; d.num_filter_cols = 1u; d.num_payload_cols = 1u; d.num_preds = 1u;
            d.num_aggs = 4u; d.max_groups = 1u; d.filter_chunks = &flt_m; d.payload_chunks = &pm;
            d.preds = &fpred; d.aggs = aggs; d.out_agg_lo = lop; d.out_agg_hi = hip;
            TenzzaGpuSchedScanAggResult r{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_OK, label);
            const __int128 gsum = (static_cast<__int128>(ohi[1]) << 64) | static_cast<__int128>(olo[1]);
            CHECK(olo[0] == exp_cnt && gsum == exp_sum &&
                  static_cast<int64_t>(olo[2]) == exp_mn && static_cast<int64_t>(olo[3]) == exp_mx &&
                  QueryLiveBytes(dev) == 0ULL, label);
        };

        std::vector<uint8_t> ok_null(kN, 1u);
        for (uint32_t r = 0u; r < kN; r += 11u) ok_null[r] = 0u;
        verify_fixed_col("CONSTANT", WriteConstantChunkI64(store, -987654321LL, kN, &ok_null, 0u),
                         std::vector<int64_t>(kN, -987654321LL), &ok_null);
        std::vector<int32_t> rle32(kN, 0); std::vector<int64_t> rle64(kN, 0LL), dfv(kN, 0LL);
        dfv[0] = 500000LL;
        for (uint32_t r = 0u; r < kN; ++r) {
            rle32[r] = static_cast<int32_t>(((r / 97u) % 23u) * 100 - 1100); rle64[r] = rle32[r];
            if (r > 0u) dfv[r] = dfv[r - 1u] + static_cast<int64_t>((r % 7u) * 13) - 35LL;
        }
        verify_fixed_col("RLE", WriteRleChunkI32(store, rle32, &ok_null, 0u), rle64, &ok_null);
        verify_fixed_col("DELTA_FOR_BP", WriteDeltaForBpChunkI64(store, dfv, &ok_null), dfv, &ok_null);
        std::vector<int64_t> db_dict = {-50000LL, -7LL, 0LL, 42LL, 123456LL, 9999999LL};
        std::vector<uint32_t> db_codes(kN, 0u), c300(kN, 0u);
        std::vector<int64_t> db_ref(kN, 0LL), bs_for(kN, 0LL), bs_sc(kN, 0LL), bs_zz(kN, 0LL), r300(kN, 0LL);
        std::vector<int64_t> d300(320u, 0LL);
        for (uint32_t i = 0u; i < 320u; ++i) d300[i] = static_cast<int64_t>(i) * 10007LL - 1500000LL;
        bs_zz[0] = 10000LL;
        for (uint32_t r = 0u; r < kN; ++r) {
            db_codes[r] = (r * 5u + 1u) % static_cast<uint32_t>(db_dict.size()); db_ref[r] = db_dict[db_codes[r]];
            bs_for[r] = -1000LL + static_cast<int64_t>((r * 37u) % 40000u);
            bs_sc[r] = -500000LL + static_cast<int64_t>((r * 29u) % 50000u) * 100LL;
            if (r > 0u) bs_zz[r] = bs_zz[r - 1u] + (static_cast<int64_t>((r % 19u)) - 9LL) * 5LL;
            c300[r] = (r * 13u) % 320u; r300[r] = d300[c300[r]];
        }
        verify_fixed_col("DICT_BP", WriteDictBpChunkI64(store, db_dict, db_codes, &ok_null, 0u), db_ref, &ok_null);
        verify_fixed_col("BYTE_SPLIT_FOR", WriteByteSplitChunkI64(store, bs_for, &ok_null, 2u, 0u, 0ULL, 0u, true), bs_for, &ok_null);
        verify_fixed_col("BYTE_SPLIT_SCALED", WriteByteSplitChunkI64(store, bs_sc, &ok_null, 2u, TZDB_BS_FLAG_SCALED, 100ULL, 0u, true), bs_sc, &ok_null);
        verify_fixed_col("BYTE_SPLIT_ZIGZAG", WriteByteSplitChunkI64(store, bs_zz, &ok_null, 2u, TZDB_BS_FLAG_ZIGZAG_DELTA, 0ULL, 0u, false), bs_zz, &ok_null);
        verify_fixed_col("DICT_BS_1B", WriteDictBsChunkI64(store, db_dict, db_codes, &ok_null, 1u, 0u), db_ref, &ok_null);
        verify_fixed_col("DICT_BS_2B", WriteDictBsChunkI64(store, d300, c300, &ok_null, 2u, 0u), r300, &ok_null);
        std::printf("[TEST] K Fixed Compressed Codecs (CONSTANT/RLE/DELTA/DICT/BS/DICT_BS) PASS\n");
    }

    // 14. Test L: All 4 VARCHAR Codecs (VARCHAR_CONSTANT, VARCHAR_RAW_SPLIT NONE & LZ4_RAW,
    //     VARCHAR_SORTED_FC_DICT >256B + ALIGNED_OUTER_BLOCKS, VARCHAR_DICT_SUBSTREAM modes 0/1/2)
    {
        constexpr uint32_t kN = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS;
        std::vector<int32_t> flt_v(kN, 0);
        for (uint32_t r = 0u; r < kN; ++r) {
            if ((r / TZDB_SUBPAGE_ROWS) == 2u || (r / TZDB_SUBPAGE_ROWS) == 15u) flt_v[r] = 1;
        }
        TenzzaGpuSchedColChunkMeta flt_m =
            WriteRawFixedChunk<int32_t>(store, flt_v, nullptr, 0ULL, true, false);
        TenzzaGpuSchedPredSpec fpred{};
        fpred.col_slot = 0u;
        fpred.op = TENZZA_GPUSCHED_PRED_EQ;
        fpred.lo_i64 = 1LL;

        auto verify_vc_groupby = [&](const char *label, const TenzzaGpuSchedColChunkMeta &vc_m,
                                     const std::vector<std::string> &strs,
                                     const std::vector<uint8_t> &valid) {
            std::map<std::pair<uint8_t, int64_t>, uint64_t> ref;
            for (uint32_t r = 0u; r < kN; ++r) {
                if (flt_v[r] != 1) continue;
                if (!valid[r]) {
                    ++ref[{0u, 0LL}];
                } else {
                    const int64_t h = static_cast<int64_t>(tzdb_hash_bytes64(
                        reinterpret_cast<const uint8_t *>(strs[r].data()),
                        static_cast<uint32_t>(strs[r].size())));
                    ++ref[{1u, h}];
                }
            }
            const uint32_t gslots[1] = {0u};
            TenzzaGpuSchedAggSpec aggs[2] = {
                {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u},
                {TENZZA_GPUSCHED_AGG_COUNT_COL, 0u, 1u, 0u},
            };
            std::vector<int64_t> ogk(128u, 0LL); std::vector<uint8_t> ogkv(128u, 0u);
            std::vector<uint64_t> ocs(128u, 0ULL), occ(128u, 0ULL);
            int64_t *gkp[1] = {ogk.data()}; uint8_t *gkvp[1] = {ogkv.data()};
            uint64_t *lop[2] = {ocs.data(), occ.data()};
            TenzzaGpuSchedScanAggDesc d{};
            d.num_rgs = 1u; d.num_filter_cols = 1u; d.num_payload_cols = 1u; d.num_preds = 1u;
            d.num_group_keys = 1u; d.num_aggs = 2u; d.max_groups = 128u;
            d.filter_chunks = &flt_m; d.payload_chunks = &vc_m; d.preds = &fpred;
            d.group_key_payload_slots = gslots; d.aggs = aggs;
            d.out_group_keys = gkp; d.out_group_key_valid = gkvp; d.out_agg_lo = lop;
            TenzzaGpuSchedScanAggResult res{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &res) == TENZZA_PRIM_OK, label);
            CHECK(res.stats.subpages_skipped == TZDB_SUBPAGES_PER_RG - 2u, label);
            CHECK(res.out_group_count == ref.size(), label);
            for (uint64_t i = 0ULL; i < res.out_group_count; ++i) {
                auto it = ref.find({ogkv[i], ogk[i]});
                CHECK(it != ref.end() && ocs[i] == it->second &&
                      occ[i] == (ogkv[i] ? it->second : 0ULL), label);
            }
            CHECK(QueryLiveBytes(dev) == 0ULL, label);
        };

        // Sorted dict with >16 entries + long (>280B) strings sharing >256B prefix
        std::vector<std::string> vdict;
        vdict.push_back(""); // entry 0 = NULL sentinel
        const std::string long_pfx(270u, 'P');
        for (uint32_t i = 0u; i < 24u; ++i) {
            char tag[32];
            std::snprintf(tag, sizeof(tag), "grp_%02u_val", i);
            vdict.push_back((i >= 20u) ? (long_pfx + tag) : std::string(tag));
        }
        std::sort(vdict.begin() + 1, vdict.end());
        std::vector<uint32_t> vcodes(kN, 0u);
        std::vector<std::string> vstrs(kN);
        std::vector<uint8_t> vok(kN, 1u);
        for (uint32_t r = 0u; r < kN; ++r) {
            if ((r % 17u) == 0u) {
                vcodes[r] = 0u;
                vok[r] = 0u;
            } else {
                vcodes[r] = 1u + (r % 24u);
                vstrs[r] = vdict[vcodes[r]];
            }
        }

        // (a) VARCHAR_CONSTANT
        std::vector<std::string> cstrs(kN, "const_key_xyz");
        verify_vc_groupby("VC_CONST", WriteVarcharConstChunk(store, "const_key_xyz", kN, &vok), cstrs, vok);
        // (b) VARCHAR_RAW_SPLIT under NONE and LZ4_RAW (non-overlapping offsets!)
        verify_vc_groupby("VC_RAW_SPLIT_NONE", WriteVarcharRawSplitChunk(store, vstrs, &vok, TENZZA_CODEC_NONE), vstrs, vok);
        verify_vc_groupby("VC_RAW_SPLIT_LZ4", WriteVarcharRawSplitChunk(store, vstrs, &vok, TENZZA_CODEC_LZ4_RAW), vstrs, vok);
        // (c) VARCHAR_SORTED_FC_DICT under CONTIGUOUS_INNER and ALIGNED_OUTER_BLOCKS (LZ4_RAW)
        verify_vc_groupby("VC_FC_INNER", WriteVarcharFcDictChunk(store, vdict, vcodes, TENZZA_CODEC_NONE), vstrs, vok);
        verify_vc_groupby("VC_FC_OUTER", WriteVarcharFcDictChunk(store, vdict, vcodes, TENZZA_CODEC_LZ4_RAW), vstrs, vok);
        // (d) VARCHAR_DICT_SUBSTREAM modes 0 (backwards), 1 (u16 lens, 2B PLANAR & ALIGNED_OUTER_PLANAR), 2 (FC)
        verify_vc_groupby("VC_SUB_M0_BWD", WriteVarcharDictSubstreamChunk(store, vdict, vcodes, 1u, 0u, 1u, TENZZA_CODEC_NONE), vstrs, vok);
        verify_vc_groupby("VC_SUB_M1_2B_PLANAR", WriteVarcharDictSubstreamChunk(store, vdict, vcodes, 2u, 1u, 0u, TENZZA_CODEC_NONE), vstrs, vok);
        verify_vc_groupby("VC_SUB_M1_2B_OUTER", WriteVarcharDictSubstreamChunk(store, vdict, vcodes, 2u, 1u, 0u, TENZZA_CODEC_LZ4_RAW), vstrs, vok);
        verify_vc_groupby("VC_SUB_M2_FC", WriteVarcharDictSubstreamChunk(store, vdict, vcodes, 1u, 2u, 2u, TENZZA_CODEC_NONE), vstrs, vok);
        std::printf("[TEST] L All 4 VARCHAR Codecs & VARCHAR_RAW_SPLIT Non-Overlapping PASS\n");
    }

    // 15. Test M: Outer Codecs (LZ4_RAW, RANS_32, LZ4_RANS, ZSTD) across WHOLE_RG,
    //     ALIGNED_OUTER_BLOCKS (sparse skipping + dense coalescing), and ALIGNED_OUTER_PLANAR
    {
        constexpr uint32_t kN = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS;
        std::vector<int32_t> flt_sp(kN, 0), flt_dn(kN, 1);
        for (uint32_t r = 0u; r < kN; ++r) {
            if ((r / TZDB_SUBPAGE_ROWS) == 3u) flt_sp[r] = 1;
        }
        std::vector<uint8_t> ok_m(kN, 1u);
        for (uint32_t r = 0u; r < kN; r += 19u) ok_m[r] = 0u;
        std::vector<int64_t> dict_m = {-9000LL, -12LL, 55LL, 4321LL, 88888LL};
        std::vector<uint32_t> codes_m(kN, 0u);
        std::vector<int64_t> vals_m(kN, 0LL);
        std::vector<int64_t> bs_m(kN, 0LL);
        for (uint32_t r = 0u; r < kN; ++r) {
            codes_m[r] = (r * 3u) % static_cast<uint32_t>(dict_m.size());
            vals_m[r] = dict_m[codes_m[r]];
            bs_m[r] = -500LL + static_cast<int64_t>((r * 41u) % 30000u);
        }

        const uint8_t outer_codecs[4] = {
            TENZZA_CODEC_LZ4_RAW, TENZZA_CODEC_RANS_32, TENZZA_CODEC_LZ4_RANS, TENZZA_CODEC_ZSTD
        };
        for (uint8_t oc : outer_codecs) {
            // Compressed WHOLE_RG filter + ALIGNED_OUTER_BLOCKS payload + ALIGNED_OUTER_PLANAR payload
            TenzzaGpuSchedColChunkMeta f_sp = WriteRleChunkI32(store, flt_sp, nullptr, oc);
            TenzzaGpuSchedColChunkMeta f_dn = WriteRleChunkI32(store, flt_dn, nullptr, oc);
            TenzzaGpuSchedColChunkMeta p_aob = WriteDictBpChunkI64(store, dict_m, codes_m, &ok_m, oc);
            TenzzaGpuSchedColChunkMeta p_aop =
                WriteByteSplitChunkI64(store, bs_m, &ok_m, 2u, 0u, 0ULL, oc, true);

            for (int dense = 0; dense < 2; ++dense) {
                const auto &fv = dense ? flt_dn : flt_sp;
                __int128 exp_aob = 0, exp_aop = 0;
                for (uint32_t r = 0u; r < kN; ++r) {
                    if (fv[r] != 1 || !ok_m[r]) continue;
                    exp_aob += vals_m[r];
                    exp_aop += bs_m[r];
                }
                TenzzaGpuSchedColChunkMeta pays[2] = {p_aob, p_aop};
                TenzzaGpuSchedPredSpec pr{0u, TENZZA_GPUSCHED_PRED_EQ, 1LL, 0LL, 0.0, 0.0, nullptr, 0u, 0u, nullptr};
                TenzzaGpuSchedAggSpec aggs[2] = {
                    {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 1u, 0u},
                };
                uint64_t olo[2]{}; int64_t ohi[2]{};
                uint64_t *lop[2] = {&olo[0], &olo[1]}; int64_t *hip[2] = {&ohi[0], &ohi[1]};
                TenzzaGpuSchedScanAggDesc d{};
                d.num_rgs = 1u; d.num_filter_cols = 1u; d.num_payload_cols = 2u; d.num_preds = 1u;
                d.num_aggs = 2u; d.max_groups = 1u; d.filter_chunks = dense ? &f_dn : &f_sp;
                d.payload_chunks = pays; d.preds = &pr; d.aggs = aggs;
                d.out_agg_lo = lop; d.out_agg_hi = hip;
                TenzzaGpuSchedScanAggResult r{};
                CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_OK, "Test M outer");
                CHECK(dense ? (r.stats.subpages_read == TZDB_SUBPAGES_PER_RG && r.stats.coalesced_ios > 0ULL)
                            : (r.stats.subpages_skipped == TZDB_SUBPAGES_PER_RG - 1u), "Test M stats");
                const __int128 g0 = (static_cast<__int128>(ohi[0]) << 64) | static_cast<__int128>(olo[0]);
                const __int128 g1 = (static_cast<__int128>(ohi[1]) << 64) | static_cast<__int128>(olo[1]);
                CHECK(g0 == exp_aob && g1 == exp_aop && QueryLiveBytes(dev) == 0ULL, "Test M SUM/VRAM");
            }
        }
        std::printf("[TEST] M Outer Codecs (LZ4_RAW/RANS_32/LZ4_RANS/ZSTD) & Outer Layouts PASS\n");
    }

    // 16. Test N: Optional E3 Bytecode Predicate Hook `(col0 + col1) * 2 > 500` over compressed columns
    {
        constexpr uint32_t kN = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS;
        std::vector<int64_t> c0(kN, 0LL), c1(kN, 0LL), pay(kN, 0LL);
        std::vector<uint8_t> c0_ok(kN, 1u);
        __int128 exp_sum = 0; uint64_t exp_cnt = 0ULL;
        for (uint32_t r = 0u; r < kN; ++r) {
            const uint32_t sp = r / TZDB_SUBPAGE_ROWS;
            c0[r] = (sp == 4u || sp == 10u) ? static_cast<int64_t>((r % 300u) + 100u) : 10LL;
            c1[r] = (sp == 4u || sp == 10u) ? 100LL : 5LL;
            if ((r % 13u) == 0u) c0_ok[r] = 0u;
            pay[r] = static_cast<int64_t>(r % 1000u);
            if (c0_ok[r] && ((c0[r] + c1[r]) * 2LL > 500LL)) { ++exp_cnt; exp_sum += pay[r]; }
        }
        TenzzaGpuSchedColChunkMeta flts[2] = {
            WriteForBpChunkI64(store, c0, &c0_ok, 0ULL, 8u),
            WriteByteSplitChunkI64(store, c1, nullptr, 2u, 0u, 0ULL, TENZZA_CODEC_LZ4_RAW, false),
        };
        TenzzaGpuSchedColChunkMeta pay_m = WriteForBpChunkI64(store, pay, nullptr, 0ULL, 8u);
        TenzzaExprProgramDesc prog{};
        prog.num_instructions = 7u; prog.output_reg = 6u; prog.output_dtype = TENZZA_DTYPE_BOOL;
        prog.num_inputs = 2u; prog.max_live_regs = 7u;
        prog.instructions[0] = {TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
        prog.instructions[1] = {TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
        prog.instructions[2] = {TENZZA_EOP_ADD, 2u, 0u, 1u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
        prog.instructions[3] = {TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 2LL, 0ULL};
        prog.instructions[4] = {TENZZA_EOP_MULTIPLY, 4u, 2u, 3u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
        prog.instructions[5] = {TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 500LL, 0ULL};
        prog.instructions[6] = {TENZZA_EOP_GREATER_THAN, 6u, 4u, 5u, 0u, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
        TenzzaGpuSchedPredSpec pr{}; pr.e3_prog_or_null = &prog;
        TenzzaGpuSchedAggSpec aggs[2] = {
            {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 1u, 0u},
        };
        uint64_t olo[2]{}; int64_t ohi[2]{};
        uint64_t *lop[2] = {&olo[0], &olo[1]}; int64_t *hip[2] = {&ohi[0], &ohi[1]};
        TenzzaGpuSchedScanAggDesc d{};
        d.num_rgs = 1u; d.num_filter_cols = 2u; d.num_payload_cols = 1u; d.num_preds = 1u;
        d.num_aggs = 2u; d.max_groups = 1u; d.filter_chunks = flts; d.payload_chunks = &pay_m;
        d.preds = &pr; d.aggs = aggs; d.out_agg_lo = lop; d.out_agg_hi = hip;
        TenzzaGpuSchedScanAggResult r{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_OK, "Test N E3 failed");
        const __int128 gsum = (static_cast<__int128>(ohi[1]) << 64) | static_cast<__int128>(olo[1]);
        CHECK(r.stats.subpages_skipped == TZDB_SUBPAGES_PER_RG - 2u && olo[0] == exp_cnt &&
              gsum == exp_sum && QueryLiveBytes(dev) == 0ULL, "Test N E3 result/VRAM");
        std::printf("[TEST] N Optional Inline E3 Bytecode Predicate Hook PASS (skipped=%llu)\n",
                    static_cast<unsigned long long>(r.stats.subpages_skipped));
    }

    // 17. Test O: Top-N (`limit_k > 0`) Deterministic DuckDB 1.3.0 Ordering (Float NaN/NULLS LAST, UINT64)
    {
        auto bits_to_f64 = [](uint64_t b) -> double { double d = 0.0; std::memcpy(&d, &b, sizeof(d)); return d; };
        constexpr uint32_t kFR = 600u;
        std::vector<int32_t> fg(kFR, 0); std::vector<double> fv(kFR, 0.0); std::vector<uint8_t> fok(kFR, 1u);
        for (uint32_t r = 0u; r < kFR; ++r) {
            const uint32_t g = r % 6u; fg[r] = static_cast<int32_t>(g);
            if (g == 0u) fok[r] = 0u;
            else if (g == 1u) fv[r] = -std::numeric_limits<double>::infinity();
            else if (g == 2u) fv[r] = -1.0;
            else if (g == 3u) fv[r] = 0.0;
            else if (g == 4u) fv[r] = std::numeric_limits<double>::infinity();
            else fv[r] = bits_to_f64(0x7FF8000000000001ULL);
        }
        TenzzaGpuSchedColChunkMeta fpays[2] = {
            WriteRawFixedChunk<int32_t>(store, fg, nullptr, 0ULL, true, false),
            WriteRawFixedChunk<double>(store, fv, &fok, 0ULL, false, true),
        };
        const uint32_t gslots[1] = {0u};
        TenzzaGpuSchedAggSpec faggs[1] = {{TENZZA_GPUSCHED_AGG_SUM_F64, 1u, 0u, 0u}};
        std::vector<int64_t> ogk(16u, 0LL); std::vector<uint64_t> olo(16u, 0ULL); std::vector<uint8_t> ov(16u, 0u);
        int64_t *gkp[1] = {ogk.data()}; uint64_t *lop[1] = {olo.data()}; uint8_t *ovp[1] = {ov.data()};
        TenzzaGpuSchedScanAggDesc d{};
        d.num_rgs = 1u; d.num_payload_cols = 2u; d.num_group_keys = 1u; d.num_aggs = 1u;
        d.max_groups = 16u; d.limit_k = 6u; d.order_agg_slot = 0u; d.payload_chunks = fpays;
        d.group_key_payload_slots = gslots; d.aggs = faggs;
        d.out_group_keys = gkp; d.out_agg_lo = lop; d.out_agg_valid = ovp;
        TenzzaGpuSchedScanAggResult r{};
        d.order_desc = 1u;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_OK && r.out_group_count == 6ULL, "TopN f64 DESC");
        const int64_t exp_desc[6] = {5, 4, 3, 2, 1, 0}, exp_asc[6] = {1, 2, 3, 4, 5, 0};
        for (int i = 0; i < 6; ++i) CHECK(ogk[i] == exp_desc[i], "TopN f64 DESC order");
        CHECK(ov[5] == 0u, "TopN f64 DESC NULLS LAST");
        d.order_desc = 0u;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_OK, "TopN f64 ASC");
        for (int i = 0; i < 6; ++i) CHECK(ogk[i] == exp_asc[i], "TopN f64 ASC order");
        CHECK(ov[5] == 0u, "TopN f64 ASC NULLS LAST");

        constexpr uint32_t kUR = 800u;
        std::vector<int32_t> ug(kUR, 0); std::vector<uint64_t> uv(kUR, 0ULL);
        for (uint32_t r = 0u; r < kUR; ++r) {
            const uint32_t g = r % 8u; ug[r] = static_cast<int32_t>(g);
            uv[r] = (g >= 6u) ? ((1ULL << 63) + 9000ULL) : ((1ULL << 63) + static_cast<uint64_t>(g) * 1000ULL);
        }
        TenzzaGpuSchedColChunkMeta upays[2] = {
            WriteRawFixedChunk<int32_t>(store, ug, nullptr, 0ULL, true, false),
            WriteRawFixedChunk<uint64_t>(store, uv, nullptr, 0ULL, false, false),
        };
        TenzzaGpuSchedAggSpec uaggs[1] = {{TENZZA_GPUSCHED_AGG_MAX_I64, 1u, 0u, 0u}};
        d.limit_k = 3u; d.order_desc = 1u; d.payload_chunks = upays; d.aggs = uaggs;
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_OK && r.out_group_count == 3ULL, "TopN u64");
        CHECK(ogk[0] == 6LL && ogk[1] == 7LL && ogk[2] == 5LL &&
              olo[0] == (1ULL << 63) + 9000ULL && olo[2] == (1ULL << 63) + 5000ULL &&
              QueryLiveBytes(dev) == 0ULL, "TopN u64 order/vals/VRAM");
        std::printf("[TEST] O Top-N (limit_k > 0) Float NaN/NULLS LAST & UINT64 Tie-Break PASS\n");
    }

    // 18. Test P (Review P0-2, P0-3, P1-2, P2 #2/#4): WHOLE_RG 122880-row RG (nsp=1),
    //     Corrupt/Truncated Chunk Guards, Float ZoneMap NaN GT/GE/EQ, and E3 Mixed/Fail-Closed
    {
        // (a) P0-2: All-WHOLE_RG 122,880-row RG with num_subpages=1, rows_per_sp=7680
        constexpr uint32_t kFullRg = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS;
        std::vector<int32_t> wf(kFullRg, 1);
        std::vector<int64_t> wp(kFullRg, 0LL);
        __int128 exp_wsum = 0;
        for (uint32_t r = 0u; r < kFullRg; ++r) {
            wp[r] = static_cast<int64_t>((r % 997u) - 400);
            exp_wsum += wp[r];
        }
        TenzzaGpuSchedColChunkMeta wf_m = WriteRleChunkI32(store, wf, nullptr, 0u);
        TenzzaGpuSchedColChunkMeta wp_m = WriteDeltaForBpChunkI64(store, wp, nullptr);
        wf_m.subpage_entry.num_subpages = 1u;
        wf_m.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
        wp_m.subpage_entry.num_subpages = 1u;
        wp_m.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
        TenzzaGpuSchedPredSpec wpr{0u, TENZZA_GPUSCHED_PRED_EQ, 1LL, 0LL, 0.0, 0.0, nullptr, 0u, 0u, nullptr};
        TenzzaGpuSchedAggSpec waggs[2] = {
            {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u},
            {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 1u, 0u},
        };
        uint64_t wlo[2]{};
        int64_t whi[2]{};
        uint64_t *wlop[2] = {&wlo[0], &wlo[1]};
        int64_t *whip[2] = {&whi[0], &whi[1]};
        TenzzaGpuSchedScanAggDesc wd{};
        wd.num_rgs = 1u; wd.num_filter_cols = 1u; wd.num_payload_cols = 1u;
        wd.num_preds = 1u; wd.num_aggs = 2u; wd.max_groups = 1u;
        wd.filter_chunks = &wf_m; wd.payload_chunks = &wp_m; wd.preds = &wpr;
        wd.aggs = waggs; wd.out_agg_lo = wlop; wd.out_agg_hi = whip;
        TenzzaGpuSchedScanAggResult wr{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &wd, &wr) == TENZZA_PRIM_OK, "P0-2 WHOLE_RG nsp=1");
        const __int128 gwsum = (static_cast<__int128>(whi[1]) << 64) | static_cast<__int128>(wlo[1]);
        CHECK(wlo[0] == kFullRg && gwsum == exp_wsum, "P0-2 WHOLE_RG 122880 rows/sum mismatch");
        CHECK(QueryLiveBytes(dev) == 0ULL, "P0-2 leaked VRAM");

        // (b) P1-2: Float ZoneMap {1.0, 2.0, NaN} with min_f64=1.0, max_f64=2.0 -> GT/GE/EQ NaN NOT pruned!
        auto bits_to_f64 = [](uint64_t b) -> double {
            double d = 0.0; std::memcpy(&d, &b, sizeof(d)); return d;
        };
        std::vector<double> zf(300u, 1.0);
        for (uint32_t r = 0u; r < 300u; ++r) {
            zf[r] = (r % 3u == 0u) ? 1.0 : ((r % 3u == 1u) ? 2.0 : bits_to_f64(0x7FF8000000000001ULL));
        }
        TenzzaGpuSchedColChunkMeta zf_m = WriteRawFixedChunk<double>(store, zf, nullptr, 0ULL, false, true);
        zf_m.has_zone_map = 1u; zf_m.min_f64 = 1.0; zf_m.max_f64 = 2.0;
        const uint32_t zops[3] = {TENZZA_GPUSCHED_PRED_GT, TENZZA_GPUSCHED_PRED_GE, TENZZA_GPUSCHED_PRED_EQ};
        const double zlos[3] = {5.0, 5.0, bits_to_f64(0x7FF8000000000000ULL)};
        for (int zi = 0; zi < 3; ++zi) {
            TenzzaGpuSchedPredSpec zp{};
            zp.col_slot = 0u; zp.op = zops[zi]; zp.lo_f64 = zlos[zi]; zp.flags = 1u;
            uint64_t zcnt = 0ULL;
            uint64_t *zlp[1] = {&zcnt};
            TenzzaGpuSchedAggSpec zagg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
            TenzzaGpuSchedScanAggDesc zd{};
            zd.num_rgs = 1u; zd.num_filter_cols = 1u; zd.num_preds = 1u; zd.num_aggs = 1u; zd.max_groups = 1u;
            zd.filter_chunks = &zf_m; zd.preds = &zp; zd.aggs = &zagg; zd.out_agg_lo = zlp;
            TenzzaGpuSchedScanAggResult zr{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &zd, &zr) == TENZZA_PRIM_OK, "P1-2 ZM NaN exec");
            CHECK(zcnt == 100ULL, "P1-2 Float ZoneMap falsely pruned NaN rows");
        }

        // (c) P0-3: Truncated chunk, pre-set internal RLE magic, and corrupt outer block offset -> ERR_IO
        {
            uint64_t dummy_cnt = 0ULL;
            uint64_t *dlp[1] = {&dummy_cnt};
            TenzzaGpuSchedAggSpec dagg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
            TenzzaGpuSchedScanAggDesc cd{};
            cd.num_rgs = 1u; cd.num_filter_cols = 1u; cd.num_aggs = 1u; cd.max_groups = 1u;
            cd.aggs = &dagg; cd.out_agg_lo = dlp;
            TenzzaGpuSchedScanAggResult cr{};

            // (1) Truncated RAW_FIXED chunk (claims 1024 rows but only 64 bytes on disk)
            TenzzaGpuSchedColChunkMeta trunc_m = WriteRawFixedChunk<int32_t>(store, std::vector<int32_t>(64u, 1), nullptr, 0ULL, true, false);
            trunc_m.compressed_bytes = 40u; trunc_m.uncompressed_bytes = 40u;
            cd.filter_chunks = &trunc_m;
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &cd, &cr) == TENZZA_PRIM_ERR_IO, "P0-3 truncated chunk");
            CHECK(QueryLiveBytes(dev) == 0ULL, "P0-3 truncated leaked VRAM");

            // (2) Pre-set internal host-only kRlePrefixSumMagic in untrusted disk RLE chunk
            std::vector<uint8_t> bad_rle(32u, 0u);
            TzdbInnerRleHeader rh{1u, 4u, 64u, 0x5053554Du};
            std::memcpy(bad_rle.data(), &rh, sizeof(rh));
            TenzzaGpuSchedColChunkMeta brle_m = FinalizeWholeRgMeta(store, bad_rle, 64u, TZDB_INNER_RLE, 0u, TZDB_VAL_ALL_VALID, 4u, 1u, 0ULL);
            cd.filter_chunks = &brle_m;
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &cd, &cr) == TENZZA_PRIM_ERR_IO, "P0-3 preset RLE flag");

            // (3) Corrupt TZMB outer block payload_offset past compressed_bytes
            std::vector<uint8_t> bad_outer(48u, 0u);
            TzdbOuterFrameHeader ofh{TZDB_OUTER_FRAME_MAGIC, 1u, 65536u, 16u};
            TzdbOuterBlockDesc obd{99999u, 16u, 16u, TENZZA_CODEC_NONE, {0u, 0u, 0u}};
            std::memcpy(bad_outer.data(), &ofh, sizeof(ofh));
            std::memcpy(bad_outer.data() + 16u, &obd, sizeof(obd));
            TenzzaGpuSchedColChunkMeta bout_m{};
            bout_m.fd = store.fd; bout_m.file_offset = store.AppendAligned(bad_outer);
            bout_m.compressed_bytes = static_cast<uint32_t>(bad_outer.size());
            bout_m.uncompressed_bytes = 16u; bout_m.row_count = 64u;
            bout_m.inner_codec = TZDB_INNER_CONSTANT; bout_m.outer_codec = TENZZA_CODEC_LZ4_RAW;
            bout_m.elem_bytes = 8u; bout_m.is_signed = 1u;
            cd.filter_chunks = &bout_m;
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &cd, &cr) == TENZZA_PRIM_ERR_IO, "P0-3 corrupt outer");
            CHECK(QueryLiveBytes(dev) == 0ULL, "P0-3 corrupt outer leaked VRAM");

            // (4) Clean recovery on same scheduler handle after corrupt IO errors
            cd.filter_chunks = raw_flt.data();
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &cd, &cr) == TENZZA_PRIM_OK &&
                  dummy_cnt == kRgRows && QueryLiveBytes(dev) == 0ULL, "P0-3 recovery failed");
        }

        // (d) P2 #2 & #4: Mixed INT64-E3 + VARCHAR filter, plus E3 UNSUPPORTED & OVERFLOW fail-closed
        {
            std::vector<int64_t> e_i64(256u, std::numeric_limits<int64_t>::max());
            TenzzaGpuSchedColChunkMeta e_flts[2] = {
                WriteRawFixedChunk<int64_t>(store, e_i64, nullptr, 0ULL, true, false),
                WriteVarcharConstChunk(store, "alpha", 256u, nullptr),
            };
            uint64_t ecnt = 0ULL;
            uint64_t *elp[1] = {&ecnt};
            TenzzaGpuSchedAggSpec eagg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
            TenzzaGpuSchedScanAggDesc ed{};
            ed.num_rgs = 1u; ed.num_filter_cols = 2u; ed.num_preds = 2u; ed.num_aggs = 1u; ed.max_groups = 1u;
            ed.filter_chunks = e_flts; ed.aggs = &eagg; ed.out_agg_lo = elp;
            TenzzaGpuSchedScanAggResult er{};

            // (1) Mixed E3 on col0 (INT64) + regular IS_NOT_NULL on col1 (VARCHAR)
            TenzzaExprProgramDesc ok_p{};
            ok_p.num_instructions = 3u; ok_p.output_reg = 2u; ok_p.output_dtype = TENZZA_DTYPE_BOOL;
            ok_p.num_inputs = 1u; ok_p.max_live_regs = 3u;
            ok_p.instructions[0] = {TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
            ok_p.instructions[1] = {TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
            ok_p.instructions[2] = {TENZZA_EOP_GREATER_THAN, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
            TenzzaGpuSchedPredSpec mpreds[2]{};
            mpreds[0].e3_prog_or_null = &ok_p;
            mpreds[1].col_slot = 1u; mpreds[1].op = TENZZA_GPUSCHED_PRED_IS_NOT_NULL;
            ed.preds = mpreds;
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &ed, &er) == TENZZA_PRIM_OK && ecnt == 256ULL,
                  "P2-2 mixed INT64-E3 + VARCHAR filter failed");

            // (2) E3 non-binary collation -> TENZZA_PRIM_ERR_UNSUPPORTED
            TenzzaExprProgramDesc uns_p = ok_p;
            uns_p.collation_is_non_binary = 1u;
            mpreds[0].e3_prog_or_null = &uns_p;
            ed.num_preds = 1u;
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &ed, &er) == TENZZA_PRIM_ERR_UNSUPPORTED,
                  "P2-4 E3 non-binary did not return UNSUPPORTED");

            // (3) E3 checked INT64_MAX + 1 -> TENZZA_PRIM_ERR_OVERFLOW
            TenzzaExprProgramDesc ovf_p{};
            ovf_p.num_instructions = 4u; ovf_p.output_reg = 3u; ovf_p.output_dtype = TENZZA_DTYPE_BOOL;
            ovf_p.num_inputs = 1u; ovf_p.max_live_regs = 4u;
            ovf_p.instructions[0] = {TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
            ovf_p.instructions[1] = {TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 1LL, 0ULL};
            ovf_p.instructions[2] = {TENZZA_EOP_ADD, 2u, 0u, 1u, 0u, TENZZA_DTYPE_I64, 2u, 0u, 0LL, 0ULL};
            ovf_p.instructions[3] = {TENZZA_EOP_GREATER_THAN, 3u, 2u, 1u, 0u, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
            mpreds[0].e3_prog_or_null = &ovf_p;
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &ed, &er) == TENZZA_PRIM_ERR_OVERFLOW,
                  "P2-4 E3 checked overflow did not return OVERFLOW");
            CHECK(QueryLiveBytes(dev) == 0ULL, "P2-4 E3 negative leaked VRAM");
        }
        std::printf("[TEST] P Review Regressions (WHOLE_RG nsp=1, NaN ZM, Corrupt IO, E3 Guards) PASS\n");
    }

    // 19. Test Q: S3b SIP Bloom Join Probe (INNER/SEMI/ANTI/LEFT, skewed build, NULL keys, pair mode, zero-match)
    {
        auto hmix = [](uint64_t x) -> uint64_t {
            x ^= x >> 30u; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27u; x *= 0x94D049BB133111EBULL; return x ^ (x >> 31u);
        };
        constexpr uint32_t kSipRgs = 2u;
        constexpr uint64_t kBloomBits = 8192ULL, kBloomSeed = 0x51B10042ULL, kHtSlots = 1024ULL;
        std::vector<uint64_t> h_bloom(kBloomBits >> 6u, 0ULL);
        std::vector<int64_t> h_htk(kHtSlots, 0LL), h_htp(kHtSlots, 0LL);
        std::vector<uint8_t> h_hto(kHtSlots, 0u);
        auto insert_build = [&](int64_t k, int64_t pay) {
            const uint64_t h1 = hmix(static_cast<uint64_t>(k) ^ kBloomSeed), h2 = hmix(h1 ^ 0x9E3779B97F4A7C15ULL);
            for (uint64_t b : {h1 & (kBloomBits - 1ULL), h2 & (kBloomBits - 1ULL), (h1 + h2) & (kBloomBits - 1ULL)}) h_bloom[b >> 6u] |= (1ULL << (b & 63u));
            uint64_t sl = h1 & (kHtSlots - 1ULL);
            while (h_hto[sl] != 0u) sl = (sl + 1ULL) & (kHtSlots - 1ULL);
            h_hto[sl] = 1u; h_htk[sl] = k; h_htp[sl] = pay;
        };
        insert_build(777LL, 100LL); insert_build(777LL, 200LL); insert_build(777LL, 300LL); insert_build(888LL, 50LL);
        std::map<int64_t, std::vector<int64_t>> build_ref = {{777LL, {100LL, 200LL, 300LL}}, {888LL, {50LL}}}, exp_pairs;
        void *d_bloom = nullptr, *d_htk = nullptr, *d_hto = nullptr, *d_htp = nullptr;
        CHECK(tenzza_device_alloc(h_bloom.size() * 8u, &d_bloom, dev) == TENZZA_PRIM_OK && tenzza_device_alloc(kHtSlots * 8u, &d_htk, dev) == TENZZA_PRIM_OK &&
              tenzza_device_alloc(kHtSlots, &d_hto, dev) == TENZZA_PRIM_OK && tenzza_device_alloc(kHtSlots * 8u, &d_htp, dev) == TENZZA_PRIM_OK &&
              tenzza_memcpy_h2d(d_bloom, h_bloom.data(), h_bloom.size() * 8u, dev) == TENZZA_PRIM_OK && tenzza_memcpy_h2d(d_htk, h_htk.data(), kHtSlots * 8u, dev) == TENZZA_PRIM_OK &&
              tenzza_memcpy_h2d(d_hto, h_hto.data(), kHtSlots, dev) == TENZZA_PRIM_OK && tenzza_memcpy_h2d(d_htp, h_htp.data(), kHtSlots * 8u, dev) == TENZZA_PRIM_OK, "Q dev setup");

        std::vector<TenzzaGpuSchedColChunkMeta> pk_chunks(2u * kSipRgs), pp_chunks(2u * kSipRgs);
        std::map<int64_t, std::pair<uint64_t, int64_t>> exp_inner;
        uint64_t exp_semi_cnt = 0ULL, exp_anti_cnt = 0ULL, exp_left_all = 0ULL, exp_left_bn = 0ULL;
        int64_t exp_left_bsum = 0LL;
        for (uint32_t rg = 0u; rg < kSipRgs; ++rg) {
            std::vector<int64_t> jk(kRgRows), pgrp(kRgRows), pval(kRgRows); std::vector<int32_t> pflt(kRgRows, 0); std::vector<uint8_t> jval(kRgRows, 1u), pv_val(kRgRows, 1u);
            for (uint32_t r = 0u; r < kRgRows; ++r) {
                const uint32_t sp = r / TZDB_SUBPAGE_ROWS;
                const bool hot_sp = (rg == 0u && (sp == 1u || sp == 5u)) || (rg == 1u && sp == 12u);
                jval[r] = (r % 11u == 0u) ? 0u : 1u; pflt[r] = (sp == 1u || sp == 5u || sp == 12u) ? 1 : 0;
                jk[r] = (hot_sp && jval[r] && (r % 17u == 0u)) ? ((r % 34u == 0u) ? 777LL : 888LL) : (100000LL + static_cast<int64_t>(rg) * 500000LL + static_cast<int64_t>(r));
                pgrp[r] = static_cast<int64_t>(r % 8u); pval[r] = static_cast<int64_t>((r % 50u) + 1u); pv_val[r] = (r % 13u == 0u) ? 0u : 1u;
                auto it = jval[r] ? build_ref.find(jk[r]) : build_ref.end();
                if (it != build_ref.end()) {
                    ++exp_semi_cnt;
                    for (int64_t bp : it->second) {
                        ++exp_inner[pgrp[r]].first; if (pv_val[r]) exp_inner[pgrp[r]].second += pval[r];
                        exp_pairs[static_cast<int64_t>(static_cast<uint64_t>(rg) * kRgRows + r)].push_back(bp);
                        if (pflt[r] == 1) { ++exp_left_all; ++exp_left_bn; exp_left_bsum += bp; }
                    }
                } else if (pflt[r] == 1) { ++exp_anti_cnt; ++exp_left_all; }
            }
            const uint64_t r0 = static_cast<uint64_t>(rg) * kRgRows;
            pk_chunks[rg] = WriteRawFixedChunk<int64_t>(store, jk, &jval, r0, true, false); pk_chunks[kSipRgs + rg] = WriteRawFixedChunk<int32_t>(store, pflt, nullptr, r0, true, false);
            pp_chunks[rg] = WriteForBpChunkI64(store, pgrp, nullptr, r0, 8u); pp_chunks[kSipRgs + rg] = WriteRawFixedChunk<int64_t>(store, pval, &pv_val, r0, true, false);
        }

        TenzzaGpuSchedSipProbeDesc sd{};
        sd.d_bloom_bits = static_cast<const uint64_t *>(d_bloom); sd.bloom_num_bits = kBloomBits; sd.bloom_hash_seed = kBloomSeed;
        sd.d_ht_keys = static_cast<const int64_t *>(d_htk); sd.d_ht_occupied = static_cast<const uint8_t *>(d_hto);
        sd.d_ht_payloads = static_cast<const int64_t *>(d_htp); sd.ht_slot_count = kHtSlots;
        sd.join_kind = TENZZA_GPUSCHED_JOIN_INNER; sd.num_rgs = kSipRgs; sd.num_probe_key_cols = 2u; sd.num_probe_payload_cols = 2u;
        sd.num_group_keys = 1u; sd.num_aggs = 3u; sd.max_groups = 64u; sd.probe_key_chunks = pk_chunks.data(); sd.probe_payload_chunks = pp_chunks.data();
        uint32_t qgk_slot = 0u;
        TenzzaGpuSchedAggSpec qaggs[3] = {{TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 1u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_I128, TENZZA_NO_COL, 2u, 0u}};
        std::vector<int64_t> q_gk(64u), q_s1_hi(64u), q_s2_hi(64u); std::vector<uint64_t> q_cnt(64u), q_s1_lo(64u), q_s2_lo(64u);
        int64_t *q_gkp[1] = {q_gk.data()}, *q_hip[3] = {nullptr, q_s1_hi.data(), q_s2_hi.data()};
        uint64_t *q_lop[3] = {q_cnt.data(), q_s1_lo.data(), q_s2_lo.data()};
        sd.group_key_payload_slots = &qgk_slot; sd.aggs = qaggs; sd.out_group_keys = q_gkp; sd.out_agg_lo = q_lop; sd.out_agg_hi = q_hip;
        TenzzaGpuSchedSipProbeResult sr{};
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK &&
              sr.stats.subpages_skipped >= 29ULL && sr.bloom_pruned_subpages >= 29ULL && sr.stats.waves_executed > 0ULL &&
              sr.out_row_or_group_count == exp_inner.size(), "Q1 INNER");
        for (uint64_t i = 0u; i < sr.out_row_or_group_count; ++i) CHECK(q_cnt[i] == exp_inner[q_gk[i]].first && static_cast<int64_t>(q_s1_lo[i]) == exp_inner[q_gk[i]].second, "Q1 agg");

        TenzzaGpuSchedPredSpec qpred{}; qpred.col_slot = 1u; qpred.op = TENZZA_GPUSCHED_PRED_EQ; qpred.lo_i64 = 1LL;
        uint64_t u_lo[3]{}; int64_t u_hi[3]{}; uint64_t *u_lop[3] = {&u_lo[0], &u_lo[1], &u_lo[2]}; int64_t *u_hip[3] = {nullptr, &u_hi[1], &u_hi[2]};
        TenzzaGpuSchedAggSpec uaggs[3] = {{TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_COUNT_COL, TENZZA_NO_COL, 1u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_I128, TENZZA_NO_COL, 2u, 0u}};
        sd.num_group_keys = 0u; sd.out_group_keys = nullptr; sd.group_key_payload_slots = nullptr; sd.aggs = uaggs; sd.out_agg_lo = u_lop; sd.out_agg_hi = u_hip;
        sd.join_kind = TENZZA_GPUSCHED_JOIN_SEMI; sd.num_aggs = 1u;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK && u_lo[0] == exp_semi_cnt && sr.bloom_pruned_subpages >= 29ULL, "Q2 SEMI");
        sd.join_kind = TENZZA_GPUSCHED_JOIN_ANTI; sd.num_probe_preds = 1u; sd.probe_preds = &qpred;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK && u_lo[0] == exp_anti_cnt, "Q2 ANTI");
        sd.join_kind = TENZZA_GPUSCHED_JOIN_LEFT; sd.num_aggs = 3u;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK && u_lo[0] == exp_left_all && u_lo[1] == exp_left_bn && static_cast<int64_t>(u_lo[2]) == exp_left_bsum, "Q2 LEFT");
        std::vector<int64_t> prids(8192u); std::vector<uint64_t> pbpay(8192u); std::vector<uint8_t> pbval(8192u);
        int64_t *prp[1] = {prids.data()}; uint64_t *pbpp[1] = {pbpay.data()}; uint8_t *pbvp[1] = {pbval.data()};
        sd.join_kind = TENZZA_GPUSCHED_JOIN_INNER; sd.num_probe_preds = 0u; sd.num_aggs = 0u; sd.max_groups = 8192u;
        sd.out_group_keys = prp; sd.out_agg_lo = pbpp; sd.out_agg_valid = pbvp; sd.out_agg_hi = nullptr;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK && sr.out_row_or_group_count == sr.matched_rows && sr.matched_rows > 0ULL, "Q2 pair");
        std::map<int64_t, std::vector<int64_t>> got_pairs;
        for (uint64_t i = 0u; i < sr.out_row_or_group_count; ++i) { CHECK(pbval[i] == 1u, "Q2 pval"); got_pairs[prids[i]].push_back(static_cast<int64_t>(pbpay[i])); }
        CHECK(got_pairs.size() == exp_pairs.size(), "Q2 pkeys");
        for (auto &kv : got_pairs) { auto ev = exp_pairs[kv.first]; std::sort(kv.second.begin(), kv.second.end()); std::sort(ev.begin(), ev.end()); CHECK(kv.second == ev, "Q2 ppay"); }
        // Pair overflow + zero-match INNER/LEFT/ANTI + mismatched row_count guard
        sd.max_groups = 1u;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_ERR_OVERFLOW, "Q2 pair ovf");
        sd.max_groups = 8192u; sd.ht_slot_count = 0ULL; sd.d_bloom_bits = nullptr; sd.bloom_num_bits = 0ULL;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK && sr.out_row_or_group_count == 0ULL && sr.stats.subpages_skipped == 32ULL, "Q2 zero");
        sd.num_aggs = 1u; sd.aggs = uaggs; sd.out_agg_lo = u_lop; sd.out_agg_hi = u_hip; sd.out_group_keys = nullptr; sd.out_agg_valid = nullptr;
        sd.join_kind = TENZZA_GPUSCHED_JOIN_LEFT;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK && u_lo[0] == static_cast<uint64_t>(kSipRgs) * kRgRows, "Q2 LEFT empty");
        sd.join_kind = TENZZA_GPUSCHED_JOIN_ANTI;
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_OK && u_lo[0] == static_cast<uint64_t>(kSipRgs) * kRgRows, "Q2 ANTI empty");
        auto bad_pk = pk_chunks; bad_pk[kSipRgs].row_count = kRgRows - 1u; sd.probe_key_chunks = bad_pk.data();
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sd, &sr) == TENZZA_PRIM_ERR_INVALID_ARG, "Q2 row_count mismatch");
        CHECK(tenzza_device_free(d_bloom, dev) == TENZZA_PRIM_OK && tenzza_device_free(d_htk, dev) == TENZZA_PRIM_OK &&
              tenzza_device_free(d_hto, dev) == TENZZA_PRIM_OK && tenzza_device_free(d_htp, dev) == TENZZA_PRIM_OK && QueryLiveBytes(dev) == 0ULL, "Q cleanup");
        std::printf("[TEST] Q SIP Bloom Probe PASS\n");
    }

    // 20. Test R: S3b Out-of-Core Spill/Unspill Agg (Tier-1 Pinned + Tier-2 NVMe, .tzdb + resident, IO error & cancel)
    {
        TenzzaGpuSchedulerConfig scfg = cfg; scfg.vram_pool_budget_bytes = 4ULL << 20; scfg.host_spill_cap_bytes = 256ULL << 10;
        uint64_t ssched = 0ULL; CHECK(tenzza_gpu_scheduler_create(dev, &scfg, &ssched) == TENZZA_PRIM_OK, "R create");
        constexpr uint32_t kSpRgs = 2u, kNdv = 16384u, kMaxG = 32768u, kResRows = 131072u;
        std::vector<TenzzaGpuSchedColChunkMeta> sp_chunks(4u * kSpRgs);
        struct RRef { uint64_t cnt = 0ULL, umax = 0ULL; __int128 ssum = 0, usum = 0; double fmin = 1e300; bool fhas = false; };
        std::map<std::pair<uint8_t, int64_t>, RRef> exp_r;
        const double neg_z = std::copysign(0.0, -1.0), qnan = std::numeric_limits<double>::quiet_NaN();
        for (uint32_t rg = 0u; rg < kSpRgs; ++rg) {
            std::vector<int64_t> gk(kRgRows), sv(kRgRows); std::vector<uint64_t> uv(kRgRows); std::vector<double> fv(kRgRows); std::vector<uint8_t> gval(kRgRows, 1u);
            for (uint32_t r = 0u; r < kRgRows; ++r) {
                const uint32_t gidx = (rg * kRgRows + r) % (kNdv + 1u);
                gval[r] = (gidx == kNdv) ? 0u : 1u; gk[r] = gval[r] ? (static_cast<int64_t>(gidx) - 8000LL) : 0LL;
                sv[r] = static_cast<int64_t>((r % 101u) - 50); uv[r] = (1ULL << 63) + static_cast<uint64_t>(r % 1000u);
                fv[r] = (r % 257u == 0u) ? qnan : ((r % 19u == 0u) ? neg_z : static_cast<double>(r % 37u) * 0.5);
                auto &rf = exp_r[{gval[r], gk[r]}]; ++rf.cnt; rf.ssum += sv[r]; rf.usum += static_cast<unsigned __int128>(uv[r]);
                if (uv[r] > rf.umax) rf.umax = uv[r];
                if (!std::isnan(fv[r]) && (!rf.fhas || fv[r] < rf.fmin)) { rf.fmin = fv[r]; rf.fhas = true; }
            }
            const uint64_t r0 = static_cast<uint64_t>(rg) * kRgRows;
            sp_chunks[rg] = WriteRawFixedChunk<int64_t>(store, gk, &gval, r0, true, false);
            sp_chunks[kSpRgs + rg] = WriteRawFixedChunk<int64_t>(store, sv, nullptr, r0, true, false);
            sp_chunks[2u * kSpRgs + rg] = WriteRawFixedChunk<uint64_t>(store, uv, nullptr, r0, false, false);
            sp_chunks[3u * kSpRgs + rg] = WriteRawFixedChunk<double>(store, fv, nullptr, r0, true, true);
        }
        uint32_t rk_slot = 0u;
        TenzzaGpuSchedAggSpec raggs[8] = {
            {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 1u, 0u},
            {TENZZA_GPUSCHED_AGG_SUM_I128, 2u, 2u, 0u}, {TENZZA_GPUSCHED_AGG_MAX_I64, 2u, 3u, 0u},
            {TENZZA_GPUSCHED_AGG_MIN_F64, 3u, 4u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_F64, 1u, 5u, 0u},
            {TENZZA_GPUSCHED_AGG_MIN_F64, 1u, 6u, 0u}, {TENZZA_GPUSCHED_AGG_MAX_F64, 2u, 7u, 0u}};
        std::vector<int64_t> ogk(kMaxG), os1h(kMaxG), os2h(kMaxG); std::vector<uint8_t> ogv(kMaxG), ofv(kMaxG);
        std::vector<uint64_t> ocnt(kMaxG), os1l(kMaxG), os2l(kMaxG), oumx(kMaxG), ofmn(kMaxG), oisf(kMaxG), oimn(kMaxG), oumxf(kMaxG);
        int64_t *ogkp[1] = {ogk.data()}, *ohip[8] = {nullptr, os1h.data(), os2h.data(), nullptr, nullptr, nullptr, nullptr, nullptr};
        uint8_t *ogvp[1] = {ogv.data()}, *ovalp[8] = {nullptr, nullptr, nullptr, nullptr, ofv.data(), nullptr, nullptr, nullptr};
        uint64_t *olop[8] = {ocnt.data(), os1l.data(), os2l.data(), oumx.data(), ofmn.data(), oisf.data(), oimn.data(), oumxf.data()};
        TenzzaGpuSchedSpillAggDesc spd{};
        spd.vram_budget_bytes = 4ULL << 20; spd.num_rgs = kSpRgs; spd.num_input_cols = 4u; spd.num_group_keys = 1u; spd.num_aggs = 8u;
        spd.num_radix_partitions = 16u; spd.max_groups = kMaxG; spd.input_chunks = sp_chunks.data(); spd.group_key_col_slots = &rk_slot;
        spd.aggs = raggs; spd.out_group_keys = ogkp; spd.out_group_key_valid = ogvp; spd.out_agg_lo = olop; spd.out_agg_hi = ohip; spd.out_agg_valid = ovalp;
        TenzzaGpuSchedSpillAggResult spr{};
        CHECK(tenzza_gpu_scheduler_exec_spill_agg(ssched, &spd, &spr) == TENZZA_PRIM_OK && spr.stats.spill_bytes > (256ULL << 10) &&
              spr.stats.unspill_bytes == spr.stats.spill_bytes && spr.partitions_spilled == 16u && spr.stats.waves_executed > 0ULL && spr.out_group_count == exp_r.size(), "R1");
        for (uint64_t i = 0u; i < spr.out_group_count; ++i) {
            auto it = exp_r.find({ogv[i], ogv[i] ? ogk[i] : 0LL}); CHECK(it != exp_r.end(), "R1 key");
            const __int128 gs1 = (static_cast<__int128>(os1h[i]) << 64) | os1l[i];
            const unsigned __int128 gs2 = (static_cast<unsigned __int128>(static_cast<uint64_t>(os2h[i])) << 64) | os2l[i];
            double fgot = 0.0, sfg = 0.0, mfg = 0.0, ufg = 0.0;
            std::memcpy(&fgot, &ofmn[i], 8u); std::memcpy(&sfg, &oisf[i], 8u); std::memcpy(&mfg, &oimn[i], 8u); std::memcpy(&ufg, &oumxf[i], 8u);
            CHECK(ocnt[i] == it->second.cnt && gs1 == it->second.ssum && gs2 == static_cast<unsigned __int128>(it->second.usum) &&
                  oumx[i] == it->second.umax && ofv[i] == (it->second.fhas ? 1u : 0u) && (!it->second.fhas || fgot == it->second.fmin) &&
                  sfg == static_cast<double>(static_cast<int64_t>(it->second.ssum)) && mfg >= -50.0 && mfg <= 50.0 &&
                  ufg == static_cast<double>(it->second.umax), "R1 agg");
        }
        auto bad_sp = sp_chunks; bad_sp[kSpRgs].row_count = kRgRows - 1u; spd.input_chunks = bad_sp.data();
        CHECK(tenzza_gpu_scheduler_exec_spill_agg(ssched, &spd, &spr) == TENZZA_PRIM_ERR_INVALID_ARG, "R1 row_count mismatch");
        spd.input_chunks = sp_chunks.data();
        CHECK(QueryLiveBytes(dev) == 0ULL, "R1 VRAM");

        std::vector<int64_t> r_k(kResRows), r_v(kResRows); std::map<int64_t, std::pair<uint64_t, int64_t>> exp_res;
        for (uint32_t i = 0u; i < kResRows; ++i) { r_k[i] = i % 8192u; r_v[i] = (i % 97u) - 40; ++exp_res[r_k[i]].first; exp_res[r_k[i]].second += r_v[i]; }
        void *d_rk = nullptr, *d_rv = nullptr;
        CHECK(tenzza_device_alloc(kResRows * 8u, &d_rk, dev) == TENZZA_PRIM_OK && tenzza_device_alloc(kResRows * 8u, &d_rv, dev) == TENZZA_PRIM_OK &&
              tenzza_memcpy_h2d(d_rk, r_k.data(), kResRows * 8u, dev) == TENZZA_PRIM_OK && tenzza_memcpy_h2d(d_rv, r_v.data(), kResRows * 8u, dev) == TENZZA_PRIM_OK, "R2 dev");
        TenzzaColumnView rcols[2]{};
        rcols[0].d_data = d_rk; rcols[0].row_count = kResRows; rcols[0].dtype = TENZZA_DTYPE_I64; rcols[0].storage_kind = TENZZA_STORAGE_FLAT;
        rcols[1].d_data = d_rv; rcols[1].row_count = kResRows; rcols[1].dtype = TENZZA_DTYPE_I64; rcols[1].storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaGpuSchedSpillAggDesc rdesc = spd; rdesc.vram_budget_bytes = 2ULL << 20; rdesc.num_rgs = 1u; rdesc.num_input_cols = 2u; rdesc.num_aggs = 2u;
        rdesc.input_chunks = nullptr; rdesc.resident_cols = rcols;
        CHECK(tenzza_gpu_scheduler_exec_spill_agg(ssched, &rdesc, &spr) == TENZZA_PRIM_OK && spr.stats.spill_bytes > 0ULL &&
              spr.stats.unspill_bytes == spr.stats.spill_bytes && spr.partitions_spilled > 0u && spr.out_group_count == exp_res.size(), "R2 spill");
        for (uint64_t i = 0u; i < spr.out_group_count; ++i) CHECK(ocnt[i] == exp_res[ogk[i]].first && static_cast<int64_t>(os1l[i]) == exp_res[ogk[i]].second, "R2 agg");
        CHECK(tenzza_device_free(d_rk, dev) == TENZZA_PRIM_OK && tenzza_device_free(d_rv, dev) == TENZZA_PRIM_OK && QueryLiveBytes(dev) == 0ULL, "R2 free");

        TenzzaGpuSchedulerConfig bcfg = scfg; bcfg.host_spill_cap_bytes = 1ULL; bcfg.spill_temp_dir = "/nonexistent_tenzza_spill_dir_xyz";
        uint64_t bsched = 0ULL; CHECK(tenzza_gpu_scheduler_create(dev, &bcfg, &bsched) == TENZZA_PRIM_OK, "R3 bad");
        const auto bt0 = std::chrono::steady_clock::now();
        const int64_t r3_limit_ms = RunningUnderGpuSanitizer() ? 10000LL : 100LL;
        CHECK(tenzza_gpu_scheduler_exec_spill_agg(bsched, &spd, &spr) == TENZZA_PRIM_ERR_IO &&
              std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - bt0).count() < r3_limit_ms &&
              tenzza_gpu_scheduler_destroy(bsched) == TENZZA_PRIM_OK && QueryLiveBytes(dev) == 0ULL, "R3 IO err");
        uint64_t rtok = 0ULL;
        CHECK(tenzza_cancel_token_create(dev, &rtok) == TENZZA_PRIM_OK && tenzza_cancel_token_trigger(rtok) == TENZZA_PRIM_OK, "R3 tok");
        spd.cancel_token_handle = rtok;
        CHECK(tenzza_gpu_scheduler_exec_spill_agg(ssched, &spd, &spr) == TENZZA_PRIM_ERR_CANCELLED &&
              tenzza_cancel_token_destroy(rtok) == TENZZA_PRIM_OK && tenzza_gpu_scheduler_destroy(ssched) == TENZZA_PRIM_OK && QueryLiveBytes(dev) == 0ULL, "R3 cancel");
        TenzzaGpuSchedulerStats st{};
        CHECK(tenzza_gpu_scheduler_stats(sched, &st) == TENZZA_PRIM_OK && st.waves_executed > 0ULL && st.transport_kind != TENZZA_GPUSCHED_TRANSPORT_NONE, "stats");
        std::printf("[TEST] R Out-of-Core Spill/Unspill Agg PASS\n");
    }

    // 21. Test S (P4-2): Unified tenzza_gpu_scheduler_exec_stage (COLD_SUBPAGE, COLD_WHOLE_RG,
    //     WARM_STORE_REF 0-I/O + StageEmitter::EmitWaveKernel, HAVING, GPU TopN LIMIT+OFFSET,
    //     fd_stripped_group_indices, SIP_PROBE_AGG, and fail-closed validation)
    {
        // (a) Fail-closed checks: null, bad struct_size, bad handle/morsel_kind/op_kind, bad fd_stripped.
        TenzzaGpuSchedulerStageReq sreq{}; TenzzaGpuSchedulerStageResult sres{};
        CHECK(tenzza_gpu_scheduler_exec_stage(sched, nullptr, &sres) == TENZZA_PRIM_ERR_INVALID_ARG &&
              sres.struct_size == sizeof(sres) && sres.status == TENZZA_PRIM_ERR_INVALID_ARG, "S null req");
        CHECK(tenzza_gpu_scheduler_exec_stage(sched, &sreq, nullptr) == TENZZA_PRIM_ERR_INVALID_ARG, "S null out");
        sreq.struct_size = sizeof(sreq) - 8u;
        CHECK(tenzza_gpu_scheduler_exec_stage(sched, &sreq, &sres) == TENZZA_PRIM_ERR_INVALID_ARG, "S bad struct_size");
        sreq.struct_size = sizeof(sreq); sreq.device_id = dev;
        CHECK(tenzza_gpu_scheduler_exec_stage(0ULL, &sreq, &sres) == TENZZA_PRIM_ERR_INVALID_ARG, "S bad handle");
        sreq.morsel_kind = 99u; sreq.stage_op_kind = TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG;
        CHECK(tenzza_gpu_scheduler_exec_stage(sched, &sreq, &sres) == TENZZA_PRIM_ERR_INVALID_ARG, "S bad morsel");

        // Build expr `a * (1.0 - b)` (cols 2=a, 3=b -> F64) and HAVING `COUNT(*) >= 300` (col 0=COUNT(*)).
        auto make_comp_expr = [](uint8_t col_a, uint8_t col_b, uint8_t n_in) {
            TenzzaExprProgramDesc p{};
            p.num_instructions = 5u; p.output_reg = 4u; p.output_dtype = TENZZA_DTYPE_F64;
            p.num_inputs = n_in; p.max_live_regs = 5u;
            p.instructions[0] = {TENZZA_EOP_COLUMN, 0u, col_a, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, 0LL, 0ULL};
            p.instructions[1] = {TENZZA_EOP_COLUMN, 1u, col_b, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, 0LL, 0ULL};
            p.instructions[2] = {TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, 0x3FF0000000000000LL, 0ULL};
            p.instructions[3] = {TENZZA_EOP_SUBTRACT, 3u, 2u, 1u, 0u, TENZZA_DTYPE_F64, 0u, 0u, 0LL, 0ULL};
            p.instructions[4] = {TENZZA_EOP_MULTIPLY, 4u, 0u, 3u, 0u, TENZZA_DTYPE_F64, 0u, 0u, 0LL, 0ULL};
            return p;
        };
        auto make_having_ge = [](int64_t thr) {
            TenzzaExprProgramDesc h{};
            h.num_instructions = 3u; h.output_reg = 2u; h.output_dtype = TENZZA_DTYPE_BOOL;
            h.num_inputs = 2u; h.max_live_regs = 3u;
            h.instructions[0] = {TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, 0LL, 0ULL};
            h.instructions[1] = {TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I64, 0u, 0u, thr, 0ULL};
            h.instructions[2] = {TENZZA_EOP_GREATER_THAN_OR_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL, 0u, 0u, 0LL, 0ULL};
            return h;
        };
        struct BlobHdr { uint32_t magic, ver, has_comp, has_hav; };
        auto build_blob = [](const TenzzaExprProgramDesc &cp, const TenzzaExprProgramDesc &hp) {
            std::vector<uint8_t> b(sizeof(BlobHdr) + 2u * sizeof(TenzzaExprProgramDesc), 0u);
            BlobHdr h{0x57535A54u, 1u, 1u, 1u};
            std::memcpy(b.data(), &h, sizeof(h));
            std::memcpy(b.data() + sizeof(h), &cp, sizeof(cp));
            std::memcpy(b.data() + sizeof(h) + sizeof(cp), &hp, sizeof(hp));
            return b;
        };

        // (b) COLD_SUBPAGE & COLD_WHOLE_RG: SUM(a*(1-b)) + HAVING + GPU TopN (LIMIT=5, OFFSET=2) + fd_stripped_group_indices
        constexpr uint32_t kSRgs = 2u;
        std::vector<TenzzaGpuSchedColChunkMeta> sf_chunks(kSRgs), sp_chunks(4u * kSRgs);
        struct SRef { int64_t fd_val = 0LL; uint64_t cnt = 0ULL; double rev = 0.0; };
        std::map<int64_t, SRef> cold_ref;
        for (uint32_t rg = 0u; rg < kSRgs; ++rg) {
            std::vector<int32_t> flt(kRgRows, 0);
            std::vector<int64_t> g0(kRgRows, 0LL), g1(kRgRows, 0LL);
            std::vector<double> va(kRgRows, 0.0), vb(kRgRows, 0.0);
            for (uint32_t r = 0u; r < kRgRows; ++r) {
                const uint32_t sp = r / TZDB_SUBPAGE_ROWS;
                flt[r] = (sp % 4u == 1u) ? 1 : 0;
                const int64_t k0 = static_cast<int64_t>(r % 16u);
                g0[r] = k0; g1[r] = k0 * 100LL + 7LL; // functionally dependent on k0!
                va[r] = static_cast<double>((k0 + 1LL) * 10LL + static_cast<int64_t>(r % 7u));
                vb[r] = 0.05 * static_cast<double>(r % 5u);
                if (flt[r] == 1) {
                    auto &rf = cold_ref[k0]; rf.fd_val = g1[r]; ++rf.cnt; rf.rev += va[r] * (1.0 - vb[r]);
                }
            }
            const uint64_t r0 = static_cast<uint64_t>(rg) * kRgRows;
            sf_chunks[rg] = WriteRawFixedChunk<int32_t>(store, flt, nullptr, r0, true, false);
            sp_chunks[rg] = WriteRawFixedChunk<int64_t>(store, g0, nullptr, r0, true, false);
            sp_chunks[kSRgs + rg] = WriteRawFixedChunk<int64_t>(store, g1, nullptr, r0, true, false);
            sp_chunks[2u * kSRgs + rg] = WriteRawFixedChunk<double>(store, va, nullptr, r0, false, true);
            sp_chunks[3u * kSRgs + rg] = WriteRawFixedChunk<double>(store, vb, nullptr, r0, false, true);
        }
        std::vector<std::tuple<double, int64_t, int64_t, uint64_t>> cold_sorted;
        for (const auto &kv : cold_ref) if (kv.second.cnt >= 3000ULL) cold_sorted.emplace_back(kv.second.rev, kv.first, kv.second.fd_val, kv.second.cnt);
        std::sort(cold_sorted.begin(), cold_sorted.end(), [](const auto &x, const auto &y) {
            return std::get<0>(x) != std::get<0>(y) ? std::get<0>(x) > std::get<0>(y) : std::get<1>(x) < std::get<1>(y);
        });
        const uint32_t gslots2[2] = {0u, 1u}, fd_strip[1] = {1u};
        TenzzaGpuSchedPredSpec cpred{}; cpred.col_slot = 0u; cpred.op = TENZZA_GPUSCHED_PRED_EQ; cpred.lo_i64 = 1LL;
        TenzzaGpuSchedAggSpec caggs[2] = {{TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u}, {TENZZA_GPUSCHED_AGG_SUM_F64, TENZZA_NO_COL, 1u, 0u}};
        std::vector<int64_t> og0(32u), og1(32u); std::vector<uint64_t> ocnt(32u), orev(32u);
        int64_t *ogp[2] = {og0.data(), og1.data()}; uint64_t *olop[2] = {ocnt.data(), orev.data()};
        TenzzaGpuSchedScanAggDesc cdesc{};
        cdesc.num_rgs = kSRgs; cdesc.num_filter_cols = 1u; cdesc.num_payload_cols = 4u; cdesc.num_preds = 1u;
        cdesc.num_group_keys = 2u; cdesc.num_aggs = 2u; cdesc.max_groups = 32u; cdesc.order_desc = 1u; cdesc.order_agg_slot = 1u;
        cdesc.filter_chunks = sf_chunks.data(); cdesc.payload_chunks = sp_chunks.data(); cdesc.preds = &cpred;
        cdesc.group_key_payload_slots = gslots2; cdesc.aggs = caggs; cdesc.out_group_keys = ogp; cdesc.out_agg_lo = olop;

        const auto cold_blob = build_blob(make_comp_expr(2u, 3u, 4u), make_having_ge(3000LL));
        for (uint32_t mkind : {static_cast<uint32_t>(TENZZA_MORSEL_COLD_SUBPAGE), static_cast<uint32_t>(TENZZA_MORSEL_COLD_WHOLE_RG)}) {
            TenzzaGpuSchedulerStageReq rq{}; rq.struct_size = sizeof(rq); rq.device_id = dev; rq.morsel_kind = mkind;
            rq.stage_op_kind = TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING | TENZZA_SCHED_STAGE_OP_TOP_N;
            rq.stage_plan_desc = &cdesc; rq.stage_plan_bytes = sizeof(cdesc);
            rq.stage_ir_blob = cold_blob.data(); rq.stage_ir_blob_bytes = cold_blob.size();
            rq.fd_stripped_group_indices = fd_strip; rq.num_fd_stripped_groups = 1u;
            rq.limit_k = 5ULL; rq.offset_m = 2ULL;
            TenzzaGpuSchedulerStageResult rr{};
            CHECK(tenzza_gpu_scheduler_exec_stage(sched, &rq, &rr) == TENZZA_PRIM_OK && rr.struct_size == sizeof(rr) &&
                  rr.executed_morsel_kind == mkind && rr.out_num_groups == 5ULL && rr.rows_emitted == 5ULL &&
                  rr.stats.waves_executed > 0ULL && QueryLiveBytes(dev) == 0ULL, "S cold exec_stage");
            for (uint64_t i = 0u; i < 5u; ++i) {
                double got_rev = 0.0; std::memcpy(&got_rev, &orev[i], 8u);
                const auto &exp = cold_sorted[2u + i];
                CHECK(og0[i] == std::get<1>(exp) && og1[i] == std::get<2>(exp) && ocnt[i] == std::get<3>(exp) &&
                      std::fabs(got_rev - std::get<0>(exp)) < 1e-6, "S cold parity");
            }
        }
        // Invalid fd_stripped (all keys stripped -> INVALID_ARG)
        {
            const uint32_t bad_fd[2] = {0u, 1u};
            TenzzaGpuSchedulerStageReq rq{}; rq.struct_size = sizeof(rq); rq.device_id = dev;
            rq.morsel_kind = TENZZA_MORSEL_COLD_SUBPAGE; rq.stage_op_kind = TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG;
            rq.stage_plan_desc = &cdesc; rq.stage_plan_bytes = sizeof(cdesc);
            rq.fd_stripped_group_indices = bad_fd; rq.num_fd_stripped_groups = 2u;
            CHECK(tenzza_gpu_scheduler_exec_stage(sched, &rq, &sres) == TENZZA_PRIM_ERR_INVALID_ARG, "S all fd_stripped");
        }

        // (c) WARM_STORE_REF zero-I/O GPU morsel stage (150,000 rows -> 3 morsels via StageEmitter::EmitWaveKernel + ReadyMorselQueue!)
        constexpr uint64_t kWarmRows = 150000ULL;
        std::vector<int64_t> wg0(kWarmRows), wg1(kWarmRows); std::vector<double> wa(kWarmRows), wb(kWarmRows);
        std::vector<int32_t> wflt(kWarmRows);
        std::map<int64_t, SRef> warm_ref;
        for (uint64_t r = 0u; r < kWarmRows; ++r) {
            const int64_t k0 = static_cast<int64_t>(r % 12u);
            wg0[r] = k0; wg1[r] = k0 * 50LL + 3LL;
            wa[r] = static_cast<double>((k0 + 2LL) * 5LL + static_cast<int64_t>(r % 9u));
            wb[r] = 0.02 * static_cast<double>(r % 6u);
            wflt[r] = (r % 3u != 0u) ? 1 : 0;
            if (wflt[r] == 1) { auto &rf = warm_ref[k0]; rf.fd_val = wg1[r]; ++rf.cnt; rf.rev += wa[r] * (1.0 - wb[r]); }
        }
        std::vector<std::tuple<double, int64_t, int64_t, uint64_t>> warm_sorted;
        for (const auto &kv : warm_ref) if (kv.second.cnt >= 5000ULL) warm_sorted.emplace_back(kv.second.rev, kv.first, kv.second.fd_val, kv.second.cnt);
        std::sort(warm_sorted.begin(), warm_sorted.end(), [](const auto &x, const auto &y) {
            return std::get<0>(x) != std::get<0>(y) ? std::get<0>(x) > std::get<0>(y) : std::get<1>(x) < std::get<1>(y);
        });
        void *d_wg0 = nullptr, *d_wg1 = nullptr, *d_wa = nullptr, *d_wb = nullptr, *d_wf = nullptr;
        CHECK(tenzza_device_alloc(kWarmRows * 8u, &d_wg0, dev) == TENZZA_PRIM_OK && tenzza_device_alloc(kWarmRows * 8u, &d_wg1, dev) == TENZZA_PRIM_OK &&
              tenzza_device_alloc(kWarmRows * 8u, &d_wa, dev) == TENZZA_PRIM_OK && tenzza_device_alloc(kWarmRows * 8u, &d_wb, dev) == TENZZA_PRIM_OK &&
              tenzza_device_alloc(kWarmRows * 4u, &d_wf, dev) == TENZZA_PRIM_OK &&
              tenzza_memcpy_h2d(d_wg0, wg0.data(), kWarmRows * 8u, dev) == TENZZA_PRIM_OK && tenzza_memcpy_h2d(d_wg1, wg1.data(), kWarmRows * 8u, dev) == TENZZA_PRIM_OK &&
              tenzza_memcpy_h2d(d_wa, wa.data(), kWarmRows * 8u, dev) == TENZZA_PRIM_OK && tenzza_memcpy_h2d(d_wb, wb.data(), kWarmRows * 8u, dev) == TENZZA_PRIM_OK &&
              tenzza_memcpy_h2d(d_wf, wflt.data(), kWarmRows * 4u, dev) == TENZZA_PRIM_OK, "S warm dev");
        TenzzaColumnView wviews[5]{};
        wviews[0].d_data = d_wg0; wviews[0].row_count = kWarmRows; wviews[0].dtype = TENZZA_DTYPE_I64; wviews[0].storage_kind = TENZZA_STORAGE_FLAT;
        wviews[1].d_data = d_wg1; wviews[1].row_count = kWarmRows; wviews[1].dtype = TENZZA_DTYPE_I64; wviews[1].storage_kind = TENZZA_STORAGE_FLAT;
        wviews[2].d_data = d_wa;  wviews[2].row_count = kWarmRows; wviews[2].dtype = TENZZA_DTYPE_F64; wviews[2].storage_kind = TENZZA_STORAGE_FLAT;
        wviews[3].d_data = d_wb;  wviews[3].row_count = kWarmRows; wviews[3].dtype = TENZZA_DTYPE_F64; wviews[3].storage_kind = TENZZA_STORAGE_FLAT;
        wviews[4].d_data = d_wf;  wviews[4].row_count = kWarmRows; wviews[4].dtype = TENZZA_DTYPE_I32; wviews[4].storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaTableDesc wtab{5u, 0u, kWarmRows, wviews};
        TenzzaGpuSchedPredSpec wpred{}; wpred.col_slot = 4u; wpred.op = TENZZA_GPUSCHED_PRED_EQ; wpred.lo_i64 = 1LL;
        TenzzaGpuSchedScanAggDesc wdesc{};
        wdesc.num_rgs = 1u; wdesc.num_filter_cols = 0u; wdesc.num_payload_cols = 5u; wdesc.num_preds = 1u;
        wdesc.num_group_keys = 2u; wdesc.num_aggs = 2u; wdesc.max_groups = 32u; wdesc.order_desc = 1u; wdesc.order_agg_slot = 1u;
        wdesc.preds = &wpred; wdesc.group_key_payload_slots = gslots2; wdesc.aggs = caggs; wdesc.out_group_keys = ogp; wdesc.out_agg_lo = olop;
        const auto warm_blob = build_blob(make_comp_expr(2u, 3u, 5u), make_having_ge(5000LL));
        TenzzaGpuSchedulerStageReq wrq{}; wrq.struct_size = sizeof(wrq); wrq.device_id = dev;
        wrq.morsel_kind = TENZZA_MORSEL_WARM_STORE_REF;
        wrq.stage_op_kind = TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING | TENZZA_SCHED_STAGE_OP_TOP_N;
        wrq.stage_plan_desc = &wdesc; wrq.stage_plan_bytes = sizeof(wdesc);
        wrq.stage_ir_blob = warm_blob.data(); wrq.stage_ir_blob_bytes = warm_blob.size();
        wrq.fd_stripped_group_indices = fd_strip; wrq.num_fd_stripped_groups = 1u;
        wrq.limit_k = 4ULL; wrq.offset_m = 1ULL; wrq.aux_desc = &wtab;
        TenzzaGpuSchedulerStageResult wrr{};
        CHECK(tenzza_gpu_scheduler_exec_stage(sched, &wrq, &wrr) == TENZZA_PRIM_OK &&
              wrr.executed_morsel_kind == TENZZA_MORSEL_WARM_STORE_REF && wrr.out_num_groups == 4ULL &&
              wrr.stats.subpages_read == 0ULL && wrr.stats.coalesced_ios == 0ULL && wrr.stats.spill_bytes == 0ULL &&
              wrr.stats.waves_executed > 0ULL, "S warm exec_stage");
        for (uint64_t i = 0u; i < 4u; ++i) {
            double got_rev = 0.0; std::memcpy(&got_rev, &orev[i], 8u);
            const auto &exp = warm_sorted[1u + i];
            CHECK(og0[i] == std::get<1>(exp) && og1[i] == std::get<2>(exp) && ocnt[i] == std::get<3>(exp) &&
                  std::fabs(got_rev - std::get<0>(exp)) < 1e-5, "S warm parity");
        }
        CHECK(tenzza_device_free(d_wg0, dev) == TENZZA_PRIM_OK && tenzza_device_free(d_wg1, dev) == TENZZA_PRIM_OK &&
              tenzza_device_free(d_wa, dev) == TENZZA_PRIM_OK && tenzza_device_free(d_wb, dev) == TENZZA_PRIM_OK &&
              tenzza_device_free(d_wf, dev) == TENZZA_PRIM_OK && QueryLiveBytes(dev) == 0ULL, "S warm free");
        std::printf("[TEST] S P4-2 Unified exec_stage (COLD+WARM 0-I/O+EmitWaveKernel+HAVING+TopN+FD) PASS\n");
    }

    CHECK(tenzza_gpu_scheduler_destroy(sched) == TENZZA_PRIM_OK, "destroy failed");
    CHECK(QueryLiveBytes(dev) == 0ULL, "post-destroy query_live_bytes != 0");
    std::printf("[TEST] ALL GPU_SCHEDULER SANITIZER TESTS PASSED\n");
    return 0;
}
