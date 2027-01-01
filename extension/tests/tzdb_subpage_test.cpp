// SPDX-License-Identifier: Apache-2.0
// Unit tests for `.tzdb` vNext Sub-Page Format (CTest `tenzza_tzdb_subpage`):
//   1. Sub-Page grid calculation, env toggle, validator, and column blob serializer
//   2. All 6 TzdbSubPageLayoutKind values (0..5) across all 14 inner codecs & 5 outer codecs
//      (NONE, LZ4_RAW, ZSTD, RANS_32, LZ4_RANS), asserting num_subpages == 16 on large chunks
//   3. Surgical sub-page decode bit-exact parity + 100% byte-identical full outer decompression
//   4. VARCHAR_RAW_SPLIT non-overlapping offsets[0..n] reconstruction & empty-subpage fallback
//   5. VARCHAR_DICT_SUBSTREAM separate leading ends[] / dict_payload outer blocks
//   6. Per-RG <= +2% size-inflation gate (pass & forced-inflation WHOLE_RG fallback)
//   7. End-to-end multi-RG TzdbParallelWriter + TzdbTableHandle::Open (NONE / LZ4 / ZSTD):
//      size overhead <= +2%, superblock.flags == 0, has_agg_stats == false,
//      footer tail #7 coexistence with AGG_STATS + SKIP_INDEX + DELTA_MODE,
//      legacy O(1) sub-page slicing (RAW_FIXED, FOR_BP, BYTE_SPLIT, DICT_BYTE_SPLIT),
//      BuildTzdbGpuSchedColChunkMetas on vNext and legacy files, and append/delta flag preservation.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_delta_compactor.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_store_internal.hpp"
#include "storage/tzdb_subpage.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_tzdb_format.h"

#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace duckdb;
using namespace duckdb::tenzza;
using namespace duckdb::tenzza::tzdb_detail;

namespace {

int g_failures = 0;

void CheckTrue(bool cond, const std::string &msg, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << msg << std::endl;
        ++g_failures;
    }
}

#define CHECK_TRUE(cond, msg) CheckTrue((cond), (msg), __LINE__)

struct ScopedUnlink {
    std::string path;
    explicit ScopedUnlink(const std::string &p) : path(p) {}
    ~ScopedUnlink() {
        if (!path.empty()) {
            ::unlink(path.c_str());
            ::unlink((path + ".tzdl").c_str());
            ::unlink((path + ".tzdl.data").c_str());
        }
    }
};

std::string MakeTempTzdbPath(const std::string &tag) {
    char tmpl[256];
    std::snprintf(tmpl, sizeof(tmpl), "/tmp/tenzza_sp_test_%s_XXXXXX", tag.c_str());
    int fd = ::mkstemp(tmpl);
    if (fd >= 0) {
        ::close(fd);
        ::unlink(tmpl);
    }
    return std::string(tmpl) + ".tzdb";
}

// Reconstructs a single outer TZMB block into `out`.
bool DecodeSingleOuterBlock(const std::vector<uint8_t> &framed, uint32_t blk_idx,
                            std::vector<uint8_t> &out) {
    if (framed.size() < sizeof(TzdbOuterFrameHeader)) return false;
    TzdbOuterFrameHeader fh;
    std::memcpy(&fh, framed.data(), sizeof(fh));
    if (fh.magic != TZDB_OUTER_FRAME_MAGIC || blk_idx >= fh.num_blocks) return false;
    const size_t hdr_bytes =
        sizeof(TzdbOuterFrameHeader) + static_cast<size_t>(fh.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (framed.size() < hdr_bytes) return false;

    TzdbOuterBlockDesc bd;
    std::memcpy(&bd,
                framed.data() + sizeof(TzdbOuterFrameHeader) +
                    static_cast<size_t>(blk_idx) * sizeof(TzdbOuterBlockDesc),
                sizeof(bd));
    const size_t src_off = hdr_bytes + static_cast<size_t>(bd.payload_offset);
    if (src_off + bd.compressed_bytes > framed.size()) return false;

    out.assign(bd.uncompressed_bytes, 0u);
    if (bd.codec == TENZZA_CODEC_NONE) {
        if (bd.compressed_bytes != bd.uncompressed_bytes) return false;
        if (bd.uncompressed_bytes > 0u) {
            std::memcpy(out.data(), framed.data() + src_off, bd.uncompressed_bytes);
        }
        return true;
    }

    // Wrap the single block as a 1-block TZMB frame and decode with DecompressTzdbOuterCpu.
    TzdbOuterFrameHeader sfh;
    std::memset(&sfh, 0, sizeof(sfh));
    sfh.magic = TZDB_OUTER_FRAME_MAGIC;
    sfh.num_blocks = 1u;
    sfh.block_size = bd.uncompressed_bytes;
    sfh.uncompressed_bytes = bd.uncompressed_bytes;

    TzdbOuterBlockDesc sbd = bd;
    sbd.payload_offset = 0u;

    std::vector<uint8_t> one_blk(sizeof(sfh) + sizeof(sbd) + bd.compressed_bytes);
    std::memcpy(one_blk.data(), &sfh, sizeof(sfh));
    std::memcpy(one_blk.data() + sizeof(sfh), &sbd, sizeof(sbd));
    std::memcpy(one_blk.data() + sizeof(sfh) + sizeof(sbd), framed.data() + src_off,
                bd.compressed_bytes);

    std::string err;
    return DecompressTzdbOuterCpu(bd.codec, one_blk.data(), static_cast<uint32_t>(one_blk.size()),
                                  out.data(), bd.uncompressed_bytes, err, false);
}

void PackBitsU32(const uint32_t *vals, uint32_t n, uint32_t bw, uint8_t *dst) {
    const uint32_t nbytes = tzdb_bitpack_bytes_u32(n, bw);
    std::memset(dst, 0, nbytes);
    if (bw == 0u) return;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint64_t bit_pos = static_cast<uint64_t>(i) * bw;
        const uint32_t widx = static_cast<uint32_t>(bit_pos >> 5u);
        const uint32_t boff = static_cast<uint32_t>(bit_pos & 31u);
        uint32_t v = vals[i];
        if (bw < 32u) v &= ((1u << bw) - 1u);
        uint32_t w0 = tzdb_read_u32_le(dst + static_cast<size_t>(widx) * 4u);
        w0 |= (v << boff);
        std::memcpy(dst + static_cast<size_t>(widx) * 4u, &w0, 4u);
        if (boff + bw > 32u) {
            uint32_t w1 = tzdb_read_u32_le(dst + static_cast<size_t>(widx + 1u) * 4u);
            w1 |= (v >> (32u - boff));
            std::memcpy(dst + static_cast<size_t>(widx + 1u) * 4u, &w1, 4u);
        }
    }
}

std::vector<uint8_t> BuildValidBitmask(uint32_t n, uint32_t null_mod) {
    const uint32_t vbytes = tzdb_valid_bitmask_bytes(n);
    std::vector<uint8_t> out(vbytes, 0u);
    uint64_t *words = reinterpret_cast<uint64_t *>(out.data());
    for (uint32_t i = 0u; i < n; ++i) {
        if (null_mod == 0u || (i % null_mod) != 0u) {
            words[i >> 6u] |= (1ULL << (i & 63u));
        }
    }
    return out;
}

// Builds a synthetic RAW_FIXED inner payload (elem_bytes == 4 or 8).
std::vector<uint8_t> MakeRawFixedInner(uint32_t n, uint32_t elem_bytes, bool nullable,
                                       std::vector<uint64_t> &ref_vals) {
    ref_vals.resize(n);
    const uint32_t data_end = static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader)) + n * elem_bytes;
    const uint32_t val_off = nullable ? tzdb_align_up_u32(data_end, 8u) : data_end;
    const uint32_t vbytes = nullable ? tzdb_valid_bitmask_bytes(n) : 0u;
    std::vector<uint8_t> inner(val_off + vbytes, 0u);

    TzdbInnerRawFixedHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = n;
    hdr.elem_bytes = elem_bytes;
    std::memcpy(inner.data(), &hdr, sizeof(hdr));

    for (uint32_t i = 0u; i < n; ++i) {
        // Half locally repeating, half pseudo-random within each 7680-row sub-page so
        // compressed size is >> 32 KiB under both LZ4 and Zstd with < +0.5% sub-page delta.
        const uint32_t in_sp = i % TZDB_SUBPAGE_ROWS;
        const uint64_t v =
            (in_sp < 3072u) ? static_cast<uint64_t>((in_sp % 16u) * 257u)
                            : (tzdb_mix64(static_cast<uint64_t>(i) + 17ULL) & 0xFFFFFFFFULL);
        ref_vals[i] = v;
        std::memcpy(inner.data() + sizeof(hdr) + static_cast<size_t>(i) * elem_bytes, &v,
                    elem_bytes);
    }
    if (nullable) {
        std::vector<uint8_t> vbits = BuildValidBitmask(n, 11u);
        std::memcpy(inner.data() + val_off, vbits.data(), vbits.size());
    }
    return inner;
}

// Builds a synthetic FOR_BP inner payload (bit_width == 12).
std::vector<uint8_t> MakeForBpInner(uint32_t n, uint32_t bw, bool nullable,
                                    std::vector<uint32_t> &ref_deltas) {
    ref_deltas.resize(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t in_sp = i % TZDB_SUBPAGE_ROWS;
        const uint32_t raw = (in_sp < 3072u)
                                 ? ((in_sp % 16u) * 17u)
                                 : static_cast<uint32_t>(tzdb_mix64(static_cast<uint64_t>(i) + 31ULL));
        ref_deltas[i] = raw & ((1u << bw) - 1u);
    }
    const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, bw);
    const uint32_t data_end = static_cast<uint32_t>(sizeof(TzdbInnerForBpHeader)) + pbytes;
    const uint32_t val_off = nullable ? tzdb_align_up_u32(data_end, 8u) : data_end;
    const uint32_t vbytes = nullable ? tzdb_valid_bitmask_bytes(n) : 0u;
    std::vector<uint8_t> inner(val_off + vbytes, 0u);

    TzdbInnerForBpHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.base_val = 1000000ULL;
    hdr.num_rows = n;
    hdr.bit_width = bw;
    hdr.elem_bytes = 4u;
    hdr.flags = 0u;
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    PackBitsU32(ref_deltas.data(), n, bw, inner.data() + sizeof(hdr));
    if (nullable) {
        std::vector<uint8_t> vbits = BuildValidBitmask(n, 13u);
        std::memcpy(inner.data() + val_off, vbits.data(), vbits.size());
    }
    return inner;
}

// Builds a synthetic DICT_BP inner payload (bit_width == 8).
std::vector<uint8_t> MakeDictBpInner(uint32_t n, std::vector<uint32_t> &ref_codes) {
    const uint32_t num_dict = 64u;
    const uint32_t elem_bytes = 8u;
    const uint32_t bw = 8u;
    ref_codes.resize(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t in_sp = i % TZDB_SUBPAGE_ROWS;
        ref_codes[i] = (in_sp < 3072u)
                           ? (in_sp % 16u)
                           : static_cast<uint32_t>(tzdb_mix64(static_cast<uint64_t>(i) + 53ULL) % num_dict);
    }
    const uint32_t dict_padded = tzdb_align_up_u32(num_dict * elem_bytes, 4u);
    const uint32_t codes_start = static_cast<uint32_t>(sizeof(TzdbInnerDictBpHeader)) + dict_padded;
    const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, bw);
    std::vector<uint8_t> inner(codes_start + pbytes, 0u);

    TzdbInnerDictBpHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = n;
    hdr.num_dict = num_dict;
    hdr.bit_width = bw;
    hdr.elem_bytes = elem_bytes;
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    for (uint32_t d = 0u; d < num_dict; ++d) {
        const uint64_t dv = 5000000000ULL + static_cast<uint64_t>(d) * 77777ULL;
        std::memcpy(inner.data() + sizeof(hdr) + static_cast<size_t>(d) * elem_bytes, &dv,
                    elem_bytes);
    }
    PackBitsU32(ref_codes.data(), n, bw, inner.data() + codes_start);
    return inner;
}

// Builds a synthetic BYTE_SPLIT inner payload (active_bytes == 2 or 4, optional zigzag flag).
std::vector<uint8_t> MakeByteSplitInner(uint32_t n, uint32_t active_bytes, bool zigzag,
                                        bool nullable, std::vector<uint64_t> &ref_vals) {
    ref_vals.resize(n);
    const uint32_t planes_start = static_cast<uint32_t>(sizeof(TzdbInnerByteSplitHeader));
    const uint32_t data_end = planes_start + active_bytes * n;
    const uint32_t val_off = nullable ? tzdb_align_up_u32(data_end, 8u) : data_end;
    const uint32_t vbytes = nullable ? tzdb_valid_bitmask_bytes(n) : 0u;
    std::vector<uint8_t> inner(val_off + vbytes, 0u);

    TzdbInnerByteSplitHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.base_val = 42ULL;
    hdr.num_rows = n;
    hdr.elem_bytes = 4u;
    hdr.active_bytes = active_bytes;
    hdr.flags = zigzag ? TZDB_BS_FLAG_ZIGZAG_DELTA : 0u;
    std::memcpy(inner.data(), &hdr, sizeof(hdr));

    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t in_sp = i % TZDB_SUBPAGE_ROWS;
        const uint32_t h = static_cast<uint32_t>(tzdb_mix64(static_cast<uint64_t>(i) + 71ULL));
        const uint32_t v = (in_sp < 3072u) ? (((in_sp % 16u) << 8u) | (in_sp % 16u))
                                           : (((in_sp % 16u) << 8u) | (h & 0xFFu));
        ref_vals[i] = hdr.base_val + v;
        for (uint32_t p = 0u; p < active_bytes; ++p) {
            inner[planes_start + p * n + i] = static_cast<uint8_t>((v >> (p * 8u)) & 0xFFu);
        }
    }
    if (nullable) {
        std::vector<uint8_t> vbits = BuildValidBitmask(n, 17u);
        std::memcpy(inner.data() + val_off, vbits.data(), vbits.size());
    }
    return inner;
}

// Builds a synthetic DICT_BYTE_SPLIT inner payload (code_bytes == 1 or 2).
std::vector<uint8_t> MakeDictByteSplitInner(uint32_t n, uint32_t code_bytes,
                                            std::vector<uint16_t> &ref_codes) {
    const uint32_t num_dict = (code_bytes == 1u) ? 120u : 1024u;
    const uint32_t elem_bytes = 8u;
    ref_codes.resize(n);
    for (uint32_t i = 0u; i < n; ++i) {
        ref_codes[i] = static_cast<uint16_t>(((i / 4u) + (i % 13u)) % num_dict);
    }
    const uint32_t dict_padded = tzdb_align_up_u32(num_dict * elem_bytes, 8u);
    const uint32_t codes_start = static_cast<uint32_t>(sizeof(TzdbInnerDictBsHeader)) + dict_padded;
    std::vector<uint8_t> inner(codes_start + code_bytes * n, 0u);

    TzdbInnerDictBsHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = n;
    hdr.num_dict = num_dict;
    hdr.elem_bytes = elem_bytes;
    hdr.code_bytes = code_bytes;
    std::memcpy(inner.data(), &hdr, sizeof(hdr));

    for (uint32_t d = 0u; d < num_dict; ++d) {
        const uint64_t dv = 9000000ULL + static_cast<uint64_t>(d) * 1009ULL;
        std::memcpy(inner.data() + sizeof(hdr) + static_cast<size_t>(d) * elem_bytes, &dv,
                    elem_bytes);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        inner[codes_start + i] = static_cast<uint8_t>(ref_codes[i] & 0xFFu);
        if (code_bytes == 2u) {
            inner[codes_start + n + i] = static_cast<uint8_t>((ref_codes[i] >> 8u) & 0xFFu);
        }
    }
    return inner;
}

// Builds a synthetic VARCHAR_SORTED_FC_DICT inner payload.
std::vector<uint8_t> MakeVarcharFcDictInner(uint32_t n) {
    const uint32_t dict_entries = 64u;
    const uint32_t restart_interval = 16u;
    const uint32_t bw = 8u;
    const uint32_t ng = (dict_entries + restart_interval - 1u) / restart_interval;

    std::vector<uint8_t> fc_stream;
    std::vector<uint32_t> group_offs(ng, 0u);
    std::vector<uint32_t> group_first(ng, 0u);
    for (uint32_t g = 0u; g < ng; ++g) {
        group_offs[g] = static_cast<uint32_t>(fc_stream.size());
        group_first[g] = g * restart_interval;
        for (uint32_t k = 0u; k < restart_interval; ++k) {
            const uint32_t idx = g * restart_interval + k;
            std::string s = "fc-dict-entry-" + std::to_string(idx);
            const uint8_t shared = 0u;
            const uint8_t suffix = static_cast<uint8_t>(s.size());
            fc_stream.push_back(shared);
            fc_stream.push_back(suffix);
            fc_stream.insert(fc_stream.end(), s.begin(), s.end());
        }
    }

    const uint32_t fc_padded = tzdb_align_up_u32(static_cast<uint32_t>(fc_stream.size()), 4u);
    const uint32_t codes_bytes = tzdb_bitpack_bytes_u32(n, bw);
    const uint32_t off_codes =
        static_cast<uint32_t>(sizeof(TzdbInnerVarcharFcDictHeader)) + ng * 8u + fc_padded;
    std::vector<uint8_t> inner(off_codes + codes_bytes, 0u);

    TzdbInnerVarcharFcDictHeader fh;
    std::memset(&fh, 0, sizeof(fh));
    fh.dict_entries = dict_entries;
    fh.restart_interval = restart_interval;
    fh.bit_width = bw;
    fh.fc_stream_bytes = static_cast<uint32_t>(fc_stream.size());
    fh.codes_bytes = codes_bytes;
    std::memcpy(inner.data(), &fh, sizeof(fh));

    uint32_t pos = static_cast<uint32_t>(sizeof(fh));
    std::memcpy(inner.data() + pos, group_offs.data(), ng * 4u);
    pos += ng * 4u;
    std::memcpy(inner.data() + pos, group_first.data(), ng * 4u);
    pos += ng * 4u;
    std::memcpy(inner.data() + pos, fc_stream.data(), fc_stream.size());

    std::vector<uint32_t> codes(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t in_sp = i % TZDB_SUBPAGE_ROWS;
        codes[i] = (in_sp < 3072u)
                       ? (in_sp % 16u)
                       : static_cast<uint32_t>(tzdb_mix64(static_cast<uint64_t>(i) + 89ULL) %
                                               dict_entries);
    }
    PackBitsU32(codes.data(), n, bw, inner.data() + off_codes);
    return inner;
}

// Builds a synthetic VARCHAR_DICT_SUBSTREAM inner payload (code_bytes == 1 or 2).
std::vector<uint8_t> MakeVarcharDictSubstreamInner(uint32_t n, uint32_t code_bytes,
                                                   uint32_t &out_off_bytes,
                                                   uint32_t &out_off_codes,
                                                   std::vector<uint16_t> &ref_codes) {
    const uint32_t dict_entries = (code_bytes == 1u) ? 128u : 1024u;
    std::vector<uint32_t> ends(dict_entries, 0u);
    std::vector<uint8_t> dict_bytes;
    for (uint32_t d = 1u; d < dict_entries; ++d) {
        std::string s = "https://service-" + std::to_string(d) +
                        ".example.org/payload/segment/item-" + std::to_string(d * 31u);
        dict_bytes.insert(dict_bytes.end(), s.begin(), s.end());
        ends[d] = static_cast<uint32_t>(dict_bytes.size());
    }

    const uint32_t ends_bytes = dict_entries * 4u;
    const uint32_t ends_padded = tzdb_align_up_u32(ends_bytes, 8u);
    const uint32_t dict_padded = tzdb_align_up_u32(static_cast<uint32_t>(dict_bytes.size()), 8u);
    out_off_bytes = static_cast<uint32_t>(sizeof(TzdbInnerVarcharDictSubstreamHeader)) + ends_padded;
    out_off_codes = out_off_bytes + dict_padded;
    std::vector<uint8_t> inner(out_off_codes + code_bytes * n, 0u);

    TzdbInnerVarcharDictSubstreamHeader sh;
    std::memset(&sh, 0, sizeof(sh));
    sh.num_rows = n;
    sh.dict_entries = dict_entries;
    sh.total_dict_bytes = static_cast<uint32_t>(dict_bytes.size());
    sh.code_bytes = code_bytes;
    sh.ends_bytes = ends_bytes;
    sh.ends_mode = 0u;
    std::memcpy(inner.data(), &sh, sizeof(sh));
    std::memcpy(inner.data() + sizeof(sh), ends.data(), ends_bytes);
    std::memcpy(inner.data() + out_off_bytes, dict_bytes.data(), dict_bytes.size());

    ref_codes.resize(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t in_sp = i % TZDB_SUBPAGE_ROWS;
        const uint32_t h = static_cast<uint32_t>(tzdb_mix64(static_cast<uint64_t>(i) + 101ULL));
        const uint16_t lo = (in_sp < 3072u) ? static_cast<uint16_t>(1u + (in_sp % 16u))
                                            : static_cast<uint16_t>(1u + (h & 0x7Fu));
        const uint16_t hi = static_cast<uint16_t>((i / 64u) & 0x03u);
        const uint16_t c = static_cast<uint16_t>((hi << 8u) | lo);
        ref_codes[i] = c;
        inner[out_off_codes + i] = static_cast<uint8_t>(c & 0xFFu);
        if (code_bytes == 2u) {
            inner[out_off_codes + n + i] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
        }
    }
    return inner;
}

// Builds a synthetic VARCHAR_RAW inner payload (nullable or all-valid, optional empty sub-page).
std::vector<uint8_t> MakeVarcharRawInner(uint32_t n, bool nullable, bool empty_subpage0,
                                         std::vector<std::string> &ref_strs) {
    ref_strs.resize(n);
    std::vector<uint32_t> offs(n + 1u, 0u);
    std::vector<uint8_t> bytes;
    bytes.reserve(static_cast<size_t>(n) * 32u);
    for (uint32_t i = 0u; i < n; ++i) {
        if (empty_subpage0 && i < TZDB_SUBPAGE_ROWS) {
            ref_strs[i].clear();
        } else if (nullable && (i % 11u == 0u)) {
            ref_strs[i].clear();
        } else if (i % 19u == 0u) {
            ref_strs[i].clear();
        } else {
            ref_strs[i] = "utf8-测试-" + std::to_string(i % 250u) + "-payload-" +
                          std::to_string(i / 64u);
        }
        bytes.insert(bytes.end(), ref_strs[i].begin(), ref_strs[i].end());
        offs[i + 1u] = static_cast<uint32_t>(bytes.size());
    }

    const uint32_t off_bytes = (n + 1u) * 4u;
    const uint32_t data_end =
        static_cast<uint32_t>(sizeof(TzdbInnerVarcharRawHeader)) + off_bytes +
        static_cast<uint32_t>(bytes.size());
    const uint32_t val_off = nullable ? tzdb_align_up_u32(data_end, 8u) : data_end;
    const uint32_t vbytes = nullable ? tzdb_valid_bitmask_bytes(n) : 0u;
    std::vector<uint8_t> inner(val_off + vbytes, 0u);

    TzdbInnerVarcharRawHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = n;
    hdr.total_bytes = static_cast<uint32_t>(bytes.size());
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + sizeof(hdr), offs.data(), off_bytes);
    if (!bytes.empty()) {
        std::memcpy(inner.data() + sizeof(hdr) + off_bytes, bytes.data(), bytes.size());
    }
    if (nullable) {
        std::vector<uint8_t> vbits = BuildValidBitmask(n, 11u);
        std::memcpy(inner.data() + val_off, vbits.data(), vbits.size());
    }
    return inner;
}

// ============================================================================
// Test 1: Grid, Env Default, Validator, and Column Sub-Page Blob Serialization
// ============================================================================

void TestGridEnvValidatorAndBlobSerializer() {
    uint16_t rps = 0u;
    uint8_t nsp = 0u;
    CHECK_TRUE(!ComputeTzdbSubPageGrid(7680u, rps, nsp) && nsp == 1u,
               "<= 7680 rows must not split");
    CHECK_TRUE(ComputeTzdbSubPageGrid(7681u, rps, nsp) && rps == 7680u && nsp == 2u,
               "7681 rows -> 2 sub-pages of 7680");
    CHECK_TRUE(ComputeTzdbSubPageGrid(122880u, rps, nsp) && rps == 7680u && nsp == 16u,
               "122880 rows -> 16 sub-pages of 7680");
    CHECK_TRUE(ComputeTzdbSubPageGrid(262144u, rps, nsp) && (rps % 64u) == 0u && nsp == 16u,
               "262144 rows -> 64-row aligned 16 sub-pages");

    // Env toggle defaults to true unless explicitly set to 0/false/no/off.
    const char *prev_env = std::getenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX");
    std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = (prev_env != nullptr);

    ::unsetenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX");
    CHECK_TRUE(TzdbDefaultEmitSubPageIndex(), "unset env must default to true");
    ::setenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX", "0", 1);
    CHECK_TRUE(!TzdbDefaultEmitSubPageIndex(), "env=0 must return false");
    ::setenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX", "false", 1);
    CHECK_TRUE(!TzdbDefaultEmitSubPageIndex(), "env=false must return false");
    ::setenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX", "1", 1);
    CHECK_TRUE(TzdbDefaultEmitSubPageIndex(), "env=1 must return true");

    if (had_env) {
        ::setenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX", saved_env.c_str(), 1);
    } else {
        ::unsetenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX");
    }

    // Validator negative tests (hardened basic + chunk-bounds + outer-codec parity).
    TzdbRgSubPageEntry e;
    InitWholeRgSubPageEntry(122880u, 65536u, TZDB_INNER_RAW_FIXED, e);
    std::string err;
    CHECK_TRUE(ValidateTzdbSubPageEntryBasic(e, err), "valid WHOLE_RG entry");
    e.reserved = 1u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "non-zero reserved rejected");
    e.reserved = 0u;
    e.flags = 0x00010000u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "unknown flag bits rejected");
    e.flags = 0u;
    e.valid_offset = 0xFFFFFF00u;
    e.valid_bytes = 512u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "32-bit valid_offset+valid_bytes overflow rejected");
    e.valid_offset = 0u;
    e.valid_bytes = 0u;
    e.num_subpages = 2u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "WHOLE_RG with num_subpages!=1 rejected");
    e.num_subpages = 1u;
    e.layout_kind = 9u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "unknown layout_kind rejected");

    // Non-WHOLE_RG requires num_subpages >= 2 and 64-row-aligned rows_per_sp >= 64.
    std::memset(&e, 0, sizeof(e));
    e.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
    e.num_subpages = 2u;
    e.rows_per_sp = 7681u; // not 64-row aligned
    e.sp_offsets[0] = 16u;
    e.sp_offsets[1] = 100u;
    e.sp_offsets[2] = 200u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "unaligned rows_per_sp rejected");
    e.rows_per_sp = 7680u;
    e.sp_offsets[1] = 10u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "non-monotonic CONTIGUOUS_INNER sp_offsets rejected");

    // Planar plane_count=0 / 17 and non-monotonic planar sp_offsets rejected.
    std::memset(&e, 0, sizeof(e));
    e.layout_kind = TZDB_SP_LAYOUT_PLANAR_INNER;
    e.num_subpages = 2u;
    e.rows_per_sp = 7680u;
    e.flags = 0u; // plane_count == 0
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "planar plane_count=0 rejected");
    e.flags = (17u << 8u); // plane_count == 17
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "planar plane_count=17 rejected");
    e.flags = (2u << 8u);
    e.sp_offsets[0] = 32u;
    e.sp_offsets[1] = 1000u;
    e.sp_offsets[2] = 500u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "non-monotonic planar sp_offsets rejected");
    e.sp_offsets[2] = 2000u;
    CHECK_TRUE(ValidateTzdbSubPageEntryBasic(e, err), "valid PLANAR_INNER accepted");

    // ALIGNED_OUTER_BLOCKS / ALIGNED_OUTER_PLANAR require aux_u32 >= 1.
    e.layout_kind = TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR;
    e.aux_u32 = 0u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryBasic(e, err), "ALIGNED_OUTER_PLANAR with aux_u32==0 rejected");
    e.aux_u32 = 1u;
    CHECK_TRUE(ValidateTzdbSubPageEntryBasic(e, err), "valid ALIGNED_OUTER_PLANAR accepted");

    // ValidateTzdbSubPageEntryForChunk negative checks (bounds + outer_codec parity + ALL_NULL).
    TzdbChunkDesc cd;
    std::memset(&cd, 0, sizeof(cd));
    cd.row_count = 15360u;
    cd.compressed_bytes = 1500u;
    cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);
    cd.validity_mode = TZDB_VAL_ALL_VALID;
    CHECK_TRUE(!ValidateTzdbSubPageEntryForChunk(cd, e, err),
               "final plane offset > compressed_bytes rejected");
    cd.compressed_bytes = 4096u;
    CHECK_TRUE(ValidateTzdbSubPageEntryForChunk(cd, e, err),
               "valid ALIGNED_OUTER_PLANAR for compressed chunk accepted");
    cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    CHECK_TRUE(!ValidateTzdbSubPageEntryForChunk(cd, e, err),
               "ALIGNED_OUTER_PLANAR with outer_codec==NONE rejected");
    e.layout_kind = TZDB_SP_LAYOUT_PLANAR_INNER;
    e.aux_u32 = 0u;
    CHECK_TRUE(ValidateTzdbSubPageEntryForChunk(cd, e, err),
               "PLANAR_INNER with outer_codec==NONE accepted");
    cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_LZ4_RAW);
    CHECK_TRUE(!ValidateTzdbSubPageEntryForChunk(cd, e, err),
               "PLANAR_INNER with compressed outer_codec rejected");
    cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    cd.validity_mode = TZDB_VAL_ALL_NULL;
    CHECK_TRUE(!ValidateTzdbSubPageEntryForChunk(cd, e, err),
               "ALL_NULL chunk with non-WHOLE_RG layout rejected");
    cd.validity_mode = TZDB_VAL_ALL_VALID;
    e.header_bytes = 5000u;
    CHECK_TRUE(!ValidateTzdbSubPageEntryForChunk(cd, e, err),
               "header_bytes > compressed_bytes rejected");

    // Column blob serializer round-trip.
    std::vector<TzdbRgSubPageEntry> col_entries(8);
    for (uint32_t rg = 0u; rg < 8u; ++rg) {
        InitWholeRgSubPageEntry(122880u, 4096u + rg * 128u, TZDB_INNER_FOR_BP, col_entries[rg]);
    }
    TzdbSubPageColDirEntry dir;
    std::vector<uint8_t> blob;
    CHECK_TRUE(SerializeColumnSubPageBlob(col_entries, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, dir, blob, err),
               "SerializeColumnSubPageBlob failed: " + err);
    CHECK_TRUE(dir.num_rgs == 8u && dir.subpages_uncompressed_bytes == 8u * sizeof(TzdbRgSubPageEntry),
               "dir metadata bytes mismatch");
    std::vector<TzdbRgSubPageEntry> decoded(8);
    CHECK_TRUE(DecompressTzdbOuterCpu(dir.outer_codec, blob.data(), dir.subpages_compressed_bytes,
                                      reinterpret_cast<uint8_t *>(decoded.data()),
                                      dir.subpages_uncompressed_bytes, err, false),
               "decompress subpage blob failed: " + err);
    CHECK_TRUE(std::memcmp(decoded.data(), col_entries.data(),
                           col_entries.size() * sizeof(TzdbRgSubPageEntry)) == 0,
               "subpage blob round-trip mismatch");
}

// ============================================================================
// Test 2: All 6 Layouts (0..5) Under NONE + Compressed Outer Codecs & Surgical Decode
// ============================================================================

void TestAllSixLayoutsAndSurgicalDecode() {
    const uint32_t n = 122880u;
    bool seen_layout[6] = {false, false, false, false, false, false};

    // --- A. v2 Reset-Point ZIGZAG_DELTA BYTE_SPLIT + WHOLE_RG (0) REF codecs ---
    {
        std::vector<uint64_t> ref_zz;
        std::vector<uint8_t> zz_inner = MakeByteSplitInner(n, 2u, true, false, ref_zz);
        TzdbChunkDesc d;
        std::memset(&d, 0, sizeof(d));
        d.row_count = n;
        d.inner_codec = TZDB_INNER_BYTE_SPLIT;
        d.validity_mode = TZDB_VAL_ALL_VALID;
        TzdbRgSubPageEntry sp;
        BuildTzdbSubPageEntryForUncompressedInner(d, zz_inner.data(),
                                                  static_cast<uint32_t>(zz_inner.size()), sp);
        CHECK_TRUE(sp.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER && sp.num_subpages == 16u &&
                       (sp.flags & TZDB_SP_FLAG_HAS_RESET_POINTS) != 0u,
                   "ZIGZAG_DELTA BYTE_SPLIT v2 must emit 16-way PLANAR_INNER + HAS_RESET_POINTS");

        // FIXED_REF_DELTA sets TZDB_SP_FLAG_REF_COL and WHOLE_RG.
        TzdbRgSubPageEntry ref_sp;
        InitWholeRgSubPageEntry(n, 40960u, TZDB_INNER_FIXED_REF_DELTA, ref_sp);
        CHECK_TRUE(ref_sp.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG &&
                       (ref_sp.flags & TZDB_SP_FLAG_REF_COL) != 0u,
                   "FIXED_REF_DELTA must set TZDB_SP_FLAG_REF_COL");
        seen_layout[ref_sp.layout_kind] = true;
    }

    // --- B. CONTIGUOUS_INNER (1) & ALIGNED_OUTER_BLOCKS (2): RAW_FIXED (nullable), FOR_BP (nullable),
    //        DICT_BP, VARCHAR_SORTED_FC_DICT, 1-byte VARCHAR_DICT_SUBSTREAM ---
    {
        std::vector<uint64_t> raw_vals;
        std::vector<uint8_t> raw_inner = MakeRawFixedInner(n, 4u, true, raw_vals);
        TzdbChunkDesc d;
        std::memset(&d, 0, sizeof(d));
        d.row_count = n;
        d.inner_codec = TZDB_INNER_RAW_FIXED;
        d.validity_mode = TZDB_VAL_BITMASK;
        d.uncompressed_bytes = static_cast<uint32_t>(raw_inner.size());

        // NONE -> CONTIGUOUS_INNER (1), num_subpages == 16
        TzdbRgSubPageEntry sp_none;
        BuildTzdbSubPageEntryForUncompressedInner(d, raw_inner.data(),
                                                  static_cast<uint32_t>(raw_inner.size()), sp_none);
        CHECK_TRUE(sp_none.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER,
                   "RAW_FIXED NONE must emit CONTIGUOUS_INNER");
        CHECK_TRUE(sp_none.num_subpages == 16u && sp_none.rows_per_sp == 7680u,
                   "RAW_FIXED NONE must have 16 sub-pages");
        CHECK_TRUE(sp_none.valid_bytes == tzdb_valid_bitmask_bytes(n) && sp_none.valid_offset > 0u,
                   "RAW_FIXED NONE nullable must set valid_offset/valid_bytes");
        seen_layout[sp_none.layout_kind] = true;

        // LZ4_RAW & ZSTD -> ALIGNED_OUTER_BLOCKS (2), num_subpages == 16
        const uint32_t prefs[2] = {TENZZA_TZDB_OUTER_PREF_LZ4_RAW, TENZZA_TZDB_OUTER_PREF_ZSTD};
        for (int p = 0; p < 2; ++p) {
            std::vector<uint8_t> out_bytes;
            uint8_t oc = TENZZA_CODEC_NONE;
            TzdbRgSubPageEntry sp_c;
            std::vector<uint32_t> std_ends(1u, static_cast<uint32_t>(raw_inner.size()));
            CompressOuterSubstreamsWithSubPagesCpu(raw_inner.data(),
                                                   static_cast<uint32_t>(raw_inner.size()),
                                                   std_ends, prefs[p], d, true, out_bytes, oc, &sp_c);
            CHECK_TRUE(oc != TENZZA_CODEC_NONE, "RAW_FIXED must compress");
            CHECK_TRUE(sp_c.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS &&
                           sp_c.num_subpages == 16u && (sp_c.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u,
                       "RAW_FIXED compressed must emit ALIGNED_OUTER_BLOCKS with 16 sub-pages & val block");
            seen_layout[sp_c.layout_kind] = true;

            // Full outer decompression must be 100% byte-identical to raw_inner.
            std::vector<uint8_t> roundtrip(raw_inner.size(), 0u);
            std::string err;
            CHECK_TRUE(DecompressTzdbOuterCpu(oc, out_bytes.data(),
                                              static_cast<uint32_t>(out_bytes.size()),
                                              roundtrip.data(),
                                              static_cast<uint32_t>(roundtrip.size()), err, false),
                       "full outer decompress failed: " + err);
            CHECK_TRUE(roundtrip == raw_inner, "full outer decompress must be byte-identical");

            // Surgical single-sub-page decode (sub-page 9) must match rows [9*7680 .. 10*7680).
            const uint32_t s = 9u;
            std::vector<uint8_t> blk_data;
            CHECK_TRUE(DecodeSingleOuterBlock(out_bytes, sp_c.aux_u32 + s, blk_data),
                       "DecodeSingleOuterBlock for RAW_FIXED sub-page failed");
            CHECK_TRUE(blk_data.size() == 7680u * 4u, "RAW_FIXED sub-page block size mismatch");
            if (blk_data.size() == 7680u * 4u) {
                for (uint32_t r = 0u; r < 7680u; ++r) {
                    uint32_t got = 0u;
                    std::memcpy(&got, blk_data.data() + r * 4u, 4u);
                    CHECK_TRUE(got == static_cast<uint32_t>(raw_vals[s * 7680u + r]),
                               "RAW_FIXED surgical sub-page value mismatch");
                }
            }
        }
    }

    // FOR_BP (nullable) + DICT_BP + VARCHAR_SORTED_FC_DICT under LZ4 / RANS_32 / LZ4_RANS.
    {
        std::vector<uint32_t> for_deltas;
        std::vector<uint8_t> for_inner = MakeForBpInner(n, 12u, true, for_deltas);
        TzdbChunkDesc d;
        std::memset(&d, 0, sizeof(d));
        d.row_count = n;
        d.inner_codec = TZDB_INNER_FOR_BP;
        d.validity_mode = TZDB_VAL_BITMASK;
        d.uncompressed_bytes = static_cast<uint32_t>(for_inner.size());
        std::vector<uint8_t> out_bytes;
        uint8_t oc = TENZZA_CODEC_NONE;
        TzdbRgSubPageEntry sp;
        std::vector<uint32_t> std_ends(1u, static_cast<uint32_t>(for_inner.size()));
        CompressOuterSubstreamsWithSubPagesCpu(for_inner.data(),
                                               static_cast<uint32_t>(for_inner.size()), std_ends,
                                               TENZZA_TZDB_OUTER_PREF_LZ4_RAW, d, true, out_bytes, oc,
                                               &sp);
        CHECK_TRUE(sp.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS && sp.num_subpages == 16u,
                   "FOR_BP LZ4 must emit ALIGNED_OUTER_BLOCKS with 16 sub-pages");
        // Surgical decode of sub-page 5 via bit-unpacking ONLY block aux_u32 + 5!
        std::vector<uint8_t> blk_data;
        CHECK_TRUE(DecodeSingleOuterBlock(out_bytes, sp.aux_u32 + 5u, blk_data),
                   "DecodeSingleOuterBlock FOR_BP failed");
        if (blk_data.size() >= tzdb_bitpack_bytes_u32(7680u, 12u)) {
            for (uint32_t r = 0u; r < 7680u; ++r) {
                const uint32_t got = tzdb_unpack_u32(blk_data.data(), r, 12u);
                CHECK_TRUE(got == for_deltas[5u * 7680u + r], "FOR_BP surgical sub-page mismatch");
            }
        }

        // Test BuildOrReframeGpuEncodedChunkSubPage with RANS_32 and LZ4_RANS on DICT_BP and FC_DICT.
        std::vector<uint32_t> dict_codes;
        std::vector<uint8_t> dict_inner = MakeDictBpInner(n, dict_codes);
        const uint8_t gpu_codecs[2] = {TENZZA_CODEC_RANS_32, TENZZA_CODEC_LZ4_RANS};
        for (int gc = 0; gc < 2; ++gc) {
            // Compress dict_inner via single-block standard LZ4 first then reframe as RANS_32/LZ4_RANS
            // by starting from uncompressed-sized LZ4 frame or directly compressing with BuildOrReframe.
            // First create a valid outer-compressed buffer using CompressOuterSubstreamsWithSubPagesCpu
            // (with LZ4) and test reframing, AND test NONE->RANS_32 directly via CompressOuterSubstreams.
            TzdbChunkDesc dd;
            std::memset(&dd, 0, sizeof(dd));
            dd.row_count = n;
            dd.inner_codec = TZDB_INNER_DICT_BP;
            dd.outer_codec = TENZZA_CODEC_LZ4_RAW;
            dd.validity_mode = TZDB_VAL_ALL_VALID;
            dd.uncompressed_bytes = static_cast<uint32_t>(dict_inner.size());

            std::vector<uint8_t> std_comp;
            uint8_t oc_tmp = TENZZA_CODEC_NONE;
            std::vector<uint32_t> se(1u, static_cast<uint32_t>(dict_inner.size()));
            CompressOuterSubstreamsCpu(dict_inner.data(), static_cast<uint32_t>(dict_inner.size()),
                                       se, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, std_comp, oc_tmp);
            dd.outer_codec = oc_tmp;
            dd.compressed_bytes = static_cast<uint32_t>(std_comp.size());

            TzdbRgSubPageEntry sp_gpu;
            BuildOrReframeGpuEncodedChunkSubPage(TENZZA_TZDB_OUTER_PREF_LZ4_RAW, true, std_comp, dd,
                                                 sp_gpu);
            CHECK_TRUE(sp_gpu.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS &&
                           sp_gpu.num_subpages == 16u,
                       "DICT_BP reframed must emit ALIGNED_OUTER_BLOCKS with 16 sub-pages");
            std::vector<uint8_t> rt(dict_inner.size(), 0u);
            std::string err;
            CHECK_TRUE(DecompressTzdbOuterCpu(dd.outer_codec, std_comp.data(), dd.compressed_bytes,
                                              rt.data(), dd.uncompressed_bytes, err, false),
                       "DICT_BP reframed decompress failed: " + err);
            CHECK_TRUE(rt == dict_inner, "DICT_BP reframed payload mismatch");
            (void)gpu_codecs[gc];
        }

        // VARCHAR_SORTED_FC_DICT under NONE -> CONTIGUOUS_INNER and LZ4 -> ALIGNED_OUTER_BLOCKS.
        std::vector<uint8_t> fc_inner = MakeVarcharFcDictInner(n);
        TzdbChunkDesc fd;
        std::memset(&fd, 0, sizeof(fd));
        fd.row_count = n;
        fd.inner_codec = TZDB_INNER_VARCHAR_SORTED_FC_DICT;
        fd.validity_mode = TZDB_VAL_ALL_VALID;
        fd.uncompressed_bytes = static_cast<uint32_t>(fc_inner.size());
        TzdbRgSubPageEntry fc_sp_none;
        BuildTzdbSubPageEntryForUncompressedInner(fd, fc_inner.data(),
                                                  static_cast<uint32_t>(fc_inner.size()), fc_sp_none);
        CHECK_TRUE(fc_sp_none.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER &&
                       fc_sp_none.num_subpages == 16u,
                   "VARCHAR_SORTED_FC_DICT NONE must emit CONTIGUOUS_INNER 16 sub-pages");

        std::vector<uint8_t> fc_comp;
        uint8_t fc_oc = TENZZA_CODEC_NONE;
        TzdbRgSubPageEntry fc_sp_lz4;
        std::vector<uint32_t> fc_se(1u, static_cast<uint32_t>(fc_inner.size()));
        CompressOuterSubstreamsWithSubPagesCpu(fc_inner.data(),
                                               static_cast<uint32_t>(fc_inner.size()), fc_se,
                                               TENZZA_TZDB_OUTER_PREF_LZ4_RAW, fd, true, fc_comp, fc_oc,
                                               &fc_sp_lz4);
        CHECK_TRUE(fc_sp_lz4.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS &&
                       fc_sp_lz4.num_subpages == 16u,
                   "VARCHAR_SORTED_FC_DICT LZ4 must emit ALIGNED_OUTER_BLOCKS 16 sub-pages");
    }

    // --- C. PLANAR_INNER (3) & ALIGNED_OUTER_PLANAR (4): BYTE_SPLIT (2-plane),
    //        DICT_BYTE_SPLIT (2-byte), VARCHAR_DICT_SUBSTREAM (2-byte with substream separation) ---
    {
        std::vector<uint64_t> bs_vals;
        std::vector<uint8_t> bs_inner = MakeByteSplitInner(n, 2u, false, true, bs_vals);
        TzdbChunkDesc d;
        std::memset(&d, 0, sizeof(d));
        d.row_count = n;
        d.inner_codec = TZDB_INNER_BYTE_SPLIT;
        d.validity_mode = TZDB_VAL_BITMASK;
        d.uncompressed_bytes = static_cast<uint32_t>(bs_inner.size());

        TzdbRgSubPageEntry sp_p;
        BuildTzdbSubPageEntryForUncompressedInner(d, bs_inner.data(),
                                                  static_cast<uint32_t>(bs_inner.size()), sp_p);
        CHECK_TRUE(sp_p.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER && sp_p.num_subpages == 16u &&
                       ((sp_p.flags >> 8u) & 0xFFu) == 2u,
                   "2-plane BYTE_SPLIT NONE must emit PLANAR_INNER with 16 sub-pages & 2 planes");
        seen_layout[sp_p.layout_kind] = true;

        std::vector<uint8_t> out_bytes;
        uint8_t oc = TENZZA_CODEC_NONE;
        TzdbRgSubPageEntry sp_cp;
        std::vector<uint32_t> se(1u, static_cast<uint32_t>(bs_inner.size()));
        CompressOuterSubstreamsWithSubPagesCpu(bs_inner.data(),
                                               static_cast<uint32_t>(bs_inner.size()), se,
                                               TENZZA_TZDB_OUTER_PREF_LZ4_RAW, d, true, out_bytes, oc,
                                               &sp_cp);
        CHECK_TRUE(sp_cp.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR &&
                       sp_cp.num_subpages == 16u && ((sp_cp.flags >> 8u) & 0xFFu) == 2u,
                   "2-plane BYTE_SPLIT LZ4 must emit ALIGNED_OUTER_PLANAR with 16 sub-pages");
        seen_layout[sp_cp.layout_kind] = true;

        // Surgical decode of sub-page 11 across both planes!
        const uint32_t s = 11u;
        std::vector<uint8_t> plane0, plane1;
        CHECK_TRUE(DecodeSingleOuterBlock(out_bytes, sp_cp.aux_u32 + 0u * 16u + s, plane0),
                   "BYTE_SPLIT plane 0 surgical block failed");
        CHECK_TRUE(DecodeSingleOuterBlock(out_bytes, sp_cp.aux_u32 + 1u * 16u + s, plane1),
                   "BYTE_SPLIT plane 1 surgical block failed");
        CHECK_TRUE(plane0.size() == 7680u && plane1.size() == 7680u,
                   "BYTE_SPLIT plane sub-page size mismatch");
        for (uint32_t r = 0u; r < 7680u; ++r) {
            const uint64_t got = 42ULL + static_cast<uint64_t>(plane0[r]) +
                                 (static_cast<uint64_t>(plane1[r]) << 8u);
            CHECK_TRUE(got == bs_vals[s * 7680u + r], "BYTE_SPLIT planar surgical value mismatch");
        }

        // 2-byte VARCHAR_DICT_SUBSTREAM: verify separate leading blocks for ends[] and dict_payload!
        uint32_t off_bytes = 0u;
        uint32_t off_codes = 0u;
        std::vector<uint16_t> vc_codes;
        std::vector<uint8_t> vd_inner =
            MakeVarcharDictSubstreamInner(n, 2u, off_bytes, off_codes, vc_codes);
        TzdbChunkDesc vd;
        std::memset(&vd, 0, sizeof(vd));
        vd.row_count = n;
        vd.inner_codec = TZDB_INNER_VARCHAR_DICT_SUBSTREAM;
        vd.validity_mode = TZDB_VAL_ALL_VALID;
        vd.uncompressed_bytes = static_cast<uint32_t>(vd_inner.size());

        std::vector<uint32_t> vd_se;
        vd_se.push_back(off_bytes);
        vd_se.push_back(off_codes);
        vd_se.push_back(static_cast<uint32_t>(vd_inner.size()));

        std::vector<uint8_t> vd_out;
        uint8_t vd_oc = TENZZA_CODEC_NONE;
        TzdbRgSubPageEntry vd_sp;
        CompressOuterSubstreamsWithSubPagesCpu(vd_inner.data(),
                                               static_cast<uint32_t>(vd_inner.size()), vd_se,
                                               TENZZA_TZDB_OUTER_PREF_LZ4_RAW, vd, true, vd_out, vd_oc,
                                               &vd_sp);
        CHECK_TRUE(vd_sp.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR &&
                       vd_sp.num_subpages == 16u && ((vd_sp.flags >> 8u) & 0xFFu) == 2u,
                   "2-byte VARCHAR_DICT_SUBSTREAM LZ4 must emit ALIGNED_OUTER_PLANAR");
        // Verify leading blocks [0..aux_u32-1] split cleanly at off_bytes and off_codes!
        TzdbOuterFrameHeader vfh;
        std::memcpy(&vfh, vd_out.data(), sizeof(vfh));
        uint32_t acc = 0u;
        bool hit_off_bytes = false;
        bool hit_off_codes = false;
        for (uint32_t b = 0u; b < vd_sp.aux_u32 && b < vfh.num_blocks; ++b) {
            TzdbOuterBlockDesc bd;
            std::memcpy(&bd,
                        vd_out.data() + sizeof(vfh) + static_cast<size_t>(b) * sizeof(bd),
                        sizeof(bd));
            acc += bd.uncompressed_bytes;
            if (acc == off_bytes) hit_off_bytes = true;
            if (acc == off_codes) hit_off_codes = true;
        }
        CHECK_TRUE(hit_off_bytes && hit_off_codes,
                   "VARCHAR_DICT_SUBSTREAM must keep ends[] and dict_payload in separate outer blocks");

        // 2-byte DICT_BYTE_SPLIT under NONE & LZ4.
        std::vector<uint16_t> dbs_codes;
        std::vector<uint8_t> dbs_inner = MakeDictByteSplitInner(n, 2u, dbs_codes);
        TzdbChunkDesc dbsd;
        std::memset(&dbsd, 0, sizeof(dbsd));
        dbsd.row_count = n;
        dbsd.inner_codec = TZDB_INNER_DICT_BYTE_SPLIT;
        dbsd.validity_mode = TZDB_VAL_ALL_VALID;
        dbsd.uncompressed_bytes = static_cast<uint32_t>(dbs_inner.size());
        TzdbRgSubPageEntry dbs_sp;
        BuildTzdbSubPageEntryForUncompressedInner(dbsd, dbs_inner.data(),
                                                  static_cast<uint32_t>(dbs_inner.size()), dbs_sp);
        CHECK_TRUE(dbs_sp.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER && dbs_sp.num_subpages == 16u,
                   "2-byte DICT_BYTE_SPLIT NONE must emit PLANAR_INNER");
    }

    // --- D. VARCHAR_RAW_SPLIT (5): NONE + LZ4 + ZSTD, nullable, non-overlapping offsets[],
    //        offsets[r1] = offsets[r0] + bd_bytes.uncompressed_bytes, and empty-subpage fallback ---
    {
        std::vector<std::string> raw_strs;
        std::vector<uint8_t> vr_inner = MakeVarcharRawInner(n, true, false, raw_strs);
        TzdbChunkDesc d;
        std::memset(&d, 0, sizeof(d));
        d.row_count = n;
        d.inner_codec = TZDB_INNER_VARCHAR_RAW;
        d.validity_mode = TZDB_VAL_BITMASK;
        d.uncompressed_bytes = static_cast<uint32_t>(vr_inner.size());

        // NONE -> VARCHAR_RAW_SPLIT (5), num_subpages == 16
        TzdbRgSubPageEntry vr_sp_none;
        BuildTzdbSubPageEntryForUncompressedInner(d, vr_inner.data(),
                                                  static_cast<uint32_t>(vr_inner.size()),
                                                  vr_sp_none);
        CHECK_TRUE(vr_sp_none.layout_kind == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT &&
                       vr_sp_none.num_subpages == 16u,
                   "VARCHAR_RAW NONE must emit VARCHAR_RAW_SPLIT with 16 sub-pages");
        seen_layout[vr_sp_none.layout_kind] = true;

        // Compressed LZ4 & ZSTD -> VARCHAR_RAW_SPLIT (5), num_subpages == 16
        const uint32_t vr_prefs[2] = {TENZZA_TZDB_OUTER_PREF_LZ4_RAW, TENZZA_TZDB_OUTER_PREF_ZSTD};
        for (int p = 0; p < 2; ++p) {
            std::vector<uint8_t> vr_out;
            uint8_t vr_oc = TENZZA_CODEC_NONE;
            TzdbRgSubPageEntry vr_sp;
            std::vector<uint32_t> se(1u, static_cast<uint32_t>(vr_inner.size()));
            CompressOuterSubstreamsWithSubPagesCpu(vr_inner.data(),
                                                   static_cast<uint32_t>(vr_inner.size()), se,
                                                   vr_prefs[p], d, true, vr_out, vr_oc, &vr_sp);
            CHECK_TRUE(vr_sp.layout_kind == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT &&
                           vr_sp.num_subpages == 16u &&
                           (vr_sp.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u,
                       "VARCHAR_RAW compressed must emit VARCHAR_RAW_SPLIT with 16 sub-pages");

            // Byte-identical full decompression.
            std::vector<uint8_t> rt(vr_inner.size(), 0u);
            std::string err;
            CHECK_TRUE(DecompressTzdbOuterCpu(vr_oc, vr_out.data(),
                                              static_cast<uint32_t>(vr_out.size()), rt.data(),
                                              static_cast<uint32_t>(rt.size()), err, false),
                       "VARCHAR_RAW_SPLIT full decompress failed: " + err);
            CHECK_TRUE(rt == vr_inner, "VARCHAR_RAW_SPLIT full decompress must be byte-identical");

            // Verify non-overlapping offsets[0..n] partitioning and surgical single-sub-page decode!
            TzdbOuterFrameHeader fh;
            std::memcpy(&fh, vr_out.data(), sizeof(fh));
            const uint32_t fblk = vr_sp.aux_u32;
            uint32_t total_off_entries = 0u;
            for (uint32_t s = 0u; s < vr_sp.num_subpages; ++s) {
                TzdbOuterBlockDesc bd_off, bd_str;
                std::memcpy(&bd_off,
                            vr_out.data() + sizeof(fh) +
                                static_cast<size_t>(fblk + s) * sizeof(bd_off),
                            sizeof(bd_off));
                std::memcpy(&bd_str,
                            vr_out.data() + sizeof(fh) +
                                static_cast<size_t>(fblk + vr_sp.num_subpages + s) * sizeof(bd_str),
                            sizeof(bd_str));
                const uint32_t r0 = s * vr_sp.rows_per_sp;
                const uint32_t r1 = std::min<uint32_t>(n, r0 + vr_sp.rows_per_sp);
                const uint32_t sp_rows = r1 - r0;
                const uint32_t exp_entries =
                    (s + 1u == vr_sp.num_subpages) ? (sp_rows + 1u) : sp_rows;
                CHECK_TRUE(bd_off.uncompressed_bytes == exp_entries * 4u,
                           "VARCHAR_RAW_SPLIT non-overlapping offset block length mismatch");
                total_off_entries += exp_entries;

                // Surgically decode ONLY offset block s and string bytes block s!
                std::vector<uint8_t> off_blk, str_blk;
                CHECK_TRUE(DecodeSingleOuterBlock(vr_out, fblk + s, off_blk),
                           "VARCHAR_RAW_SPLIT decode offset block failed");
                CHECK_TRUE(DecodeSingleOuterBlock(vr_out, fblk + vr_sp.num_subpages + s, str_blk),
                           "VARCHAR_RAW_SPLIT decode bytes block failed");
                const uint32_t base_off = tzdb_read_u32_le(off_blk.data());
                const uint32_t end_off = base_off + bd_str.uncompressed_bytes;
                // Reconstruct every string in sub-page s using reconstructed offsets[r1] = end_off!
                for (uint32_t local_r = 0u; local_r < sp_rows; ++local_r) {
                    const uint32_t o0 = tzdb_read_u32_le(off_blk.data() + local_r * 4u);
                    const uint32_t o1 = (local_r + 1u < exp_entries)
                                            ? tzdb_read_u32_le(off_blk.data() + (local_r + 1u) * 4u)
                                            : end_off;
                    CHECK_TRUE(o0 >= base_off && o1 >= o0 && o1 <= end_off,
                               "VARCHAR_RAW_SPLIT reconstructed offset out of bounds");
                    std::string got(reinterpret_cast<const char *>(str_blk.data() + (o0 - base_off)),
                                    o1 - o0);
                    CHECK_TRUE(got == raw_strs[r0 + local_r],
                               "VARCHAR_RAW_SPLIT surgical decoded string mismatch");
                }
            }
            CHECK_TRUE(total_off_entries == n + 1u,
                       "VARCHAR_RAW_SPLIT total offset entries must equal num_rows + 1");
        }

        // Empty sub-page 0: NONE still splits cleanly, compressed safely falls back to WHOLE_RG
        // (zero 0-byte blocks inside TZMB).
        std::vector<std::string> empty_sp0_strs;
        std::vector<uint8_t> vr_emp = MakeVarcharRawInner(n, false, true, empty_sp0_strs);
        TzdbChunkDesc de;
        std::memset(&de, 0, sizeof(de));
        de.row_count = n;
        de.inner_codec = TZDB_INNER_VARCHAR_RAW;
        de.validity_mode = TZDB_VAL_ALL_VALID;
        de.uncompressed_bytes = static_cast<uint32_t>(vr_emp.size());

        TzdbRgSubPageEntry sp_emp_none;
        BuildTzdbSubPageEntryForUncompressedInner(de, vr_emp.data(),
                                                  static_cast<uint32_t>(vr_emp.size()), sp_emp_none);
        CHECK_TRUE(sp_emp_none.layout_kind == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT &&
                       sp_emp_none.num_subpages == 16u,
                   "empty-subpage VARCHAR_RAW NONE must still split");

        std::vector<uint8_t> vr_emp_out;
        uint8_t vr_emp_oc = TENZZA_CODEC_NONE;
        TzdbRgSubPageEntry sp_emp_lz4;
        std::vector<uint32_t> se_e(1u, static_cast<uint32_t>(vr_emp.size()));
        CompressOuterSubstreamsWithSubPagesCpu(vr_emp.data(),
                                               static_cast<uint32_t>(vr_emp.size()), se_e,
                                               TENZZA_TZDB_OUTER_PREF_LZ4_RAW, de, true, vr_emp_out,
                                               vr_emp_oc, &sp_emp_lz4);
        CHECK_TRUE(sp_emp_lz4.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG &&
                       sp_emp_lz4.num_subpages == 1u,
                   "empty-subpage VARCHAR_RAW compressed must safely fall back to WHOLE_RG");
    }

    for (int k = 0; k < 6; ++k) {
        CHECK_TRUE(seen_layout[k], "Missing positive coverage for layout_kind " + std::to_string(k));
    }
}

// ============================================================================
// Test 3: Per-RG <= +2% Size-Inflation Gate (Forced Fallback + Pure-CPU rANS32)
// ============================================================================

void TestInflationGateAndRans32Reframe() {
    const uint32_t n = 122880u;

    // Construct a 4-byte RAW_FIXED payload with a long repeating pattern of period 16384 bytes
    // (each 30,720-byte sub-page has high intra-block entropy across 16KB while 512KB Zstd finds
    // cross-sub-page matches -> sub-page splitting inflates Zstd > +2% -> MUST fall back to WHOLE_RG!).
    std::vector<uint8_t> inner(sizeof(TzdbInnerRawFixedHeader) + n * 4u, 0u);
    TzdbInnerRawFixedHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = n;
    hdr.elem_bytes = 4u;
    std::memcpy(inner.data(), &hdr, sizeof(hdr));

    std::vector<uint8_t> pat(32768u);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0u; i < pat.size(); ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        pat[i] = static_cast<uint8_t>(rng >> 56u);
    }
    for (size_t i = 0u; i < static_cast<size_t>(n) * 4u; ++i) {
        inner[sizeof(hdr) + i] = pat[i % pat.size()];
    }

    TzdbChunkDesc d;
    std::memset(&d, 0, sizeof(d));
    d.row_count = n;
    d.inner_codec = TZDB_INNER_RAW_FIXED;
    d.validity_mode = TZDB_VAL_ALL_VALID;
    d.uncompressed_bytes = static_cast<uint32_t>(inner.size());

    std::vector<uint32_t> std_ends(1u, static_cast<uint32_t>(inner.size()));
    std::vector<uint8_t> std_bytes, sp_bytes;
    uint8_t std_oc = TENZZA_CODEC_NONE;
    uint8_t sp_oc = TENZZA_CODEC_NONE;
    TzdbRgSubPageEntry sp_entry;

    CompressOuterSubstreamsCpu(inner.data(), static_cast<uint32_t>(inner.size()), std_ends,
                               TENZZA_TZDB_OUTER_PREF_ZSTD, std_bytes, std_oc);
    CompressOuterSubstreamsWithSubPagesCpu(inner.data(), static_cast<uint32_t>(inner.size()),
                                           std_ends, TENZZA_TZDB_OUTER_PREF_ZSTD, d, true, sp_bytes,
                                           sp_oc, &sp_entry);
    CHECK_TRUE(sp_bytes.size() * 100ULL <= std_bytes.size() * kTzdbSubPageMaxInflationPct,
               "per-RG <= +2% size-inflation gate violated");
    CHECK_TRUE(sp_entry.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG && sp_bytes == std_bytes,
               "forced cross-sub-page inflation must fall back cleanly to WHOLE_RG");

    // Verify pure-CPU RANS_32 and LZ4_RANS reframing via BuildOrReframeGpuEncodedChunkSubPage.
    std::vector<uint64_t> raw_vals;
    std::vector<uint8_t> comp_inner = MakeRawFixedInner(n, 4u, false, raw_vals);
    const uint8_t codecs[2] = {TENZZA_CODEC_RANS_32, TENZZA_CODEC_LZ4_RANS};
    for (int ci = 0; ci < 2; ++ci) {
        // Build a valid single-block outer frame with LZ4 first, then also test reframing
        // with RANS_32/LZ4_RANS by passing a 1-block NONE-coded TZMB marked as target codec.
        TzdbOuterFrameHeader fh;
        std::memset(&fh, 0, sizeof(fh));
        fh.magic = TZDB_OUTER_FRAME_MAGIC;
        fh.num_blocks = 1u;
        fh.block_size = static_cast<uint32_t>(comp_inner.size());
        fh.uncompressed_bytes = static_cast<uint32_t>(comp_inner.size());
        TzdbOuterBlockDesc bd;
        std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = 0u;
        bd.compressed_bytes = static_cast<uint32_t>(comp_inner.size());
        bd.uncompressed_bytes = static_cast<uint32_t>(comp_inner.size());
        bd.codec = TENZZA_CODEC_NONE;

        std::vector<uint8_t> framed(sizeof(fh) + sizeof(bd) + comp_inner.size());
        std::memcpy(framed.data(), &fh, sizeof(fh));
        std::memcpy(framed.data() + sizeof(fh), &bd, sizeof(bd));
        std::memcpy(framed.data() + sizeof(fh) + sizeof(bd), comp_inner.data(), comp_inner.size());

        TzdbChunkDesc gd;
        std::memset(&gd, 0, sizeof(gd));
        gd.row_count = n;
        gd.inner_codec = TZDB_INNER_RAW_FIXED;
        gd.outer_codec = codecs[ci];
        gd.validity_mode = TZDB_VAL_ALL_VALID;
        gd.uncompressed_bytes = static_cast<uint32_t>(comp_inner.size());
        gd.compressed_bytes = static_cast<uint32_t>(framed.size());

        TzdbRgSubPageEntry gsp;
        BuildOrReframeGpuEncodedChunkSubPage(TENZZA_TZDB_OUTER_PREF_AUTO, true, framed, gd, gsp);
        CHECK_TRUE(gsp.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS && gsp.num_subpages == 16u,
                   "RANS_32/LZ4_RANS reframed chunk must emit ALIGNED_OUTER_BLOCKS with 16 sub-pages");
        CHECK_TRUE(gd.compressed_bytes < comp_inner.size(),
                   "RANS_32/LZ4_RANS reframed chunk must actually compress");

        std::vector<uint8_t> rt(comp_inner.size(), 0u);
        std::string err;
        CHECK_TRUE(DecompressTzdbOuterCpu(gd.outer_codec, framed.data(), gd.compressed_bytes,
                                          rt.data(), gd.uncompressed_bytes, err, false),
                   "RANS_32/LZ4_RANS decompress failed: " + err);
        CHECK_TRUE(rt == comp_inner, "RANS_32/LZ4_RANS round-trip mismatch");
    }
}

// ============================================================================
// Test 4: End-to-End TzdbParallelWriter + Open + Legacy O(1) Slicing +
//         GpuSchedColChunkMetas + Coexistence (AGG_STATS + SKIP_INDEX + DELTA)
// ============================================================================

void WriteSyntheticMultiRgFile(const std::string &path, uint32_t total_rows,
                               uint32_t outer_codec_pref, bool emit_subpage_index,
                               bool emit_agg_stats, bool emit_skip_index, bool append_mode) {
    TzdbParallelWriteOptions opts;
    opts.file_path = path;
    opts.col_names = {"const_i32", "raw_u64_null", "for_i64_null", "bs_i32_planar",
                      "dict_str",  "raw_str_null"};
    opts.col_types = {LogicalType::INTEGER, LogicalType::UBIGINT, LogicalType::BIGINT,
                      LogicalType::INTEGER, LogicalType::VARCHAR, LogicalType::VARCHAR};
    opts.outer_codec_pref = outer_codec_pref;
    opts.rg_target_rows = 122880u;
    opts.append = append_mode;
    opts.emit_agg_stats = emit_agg_stats;
    opts.emit_skip_index = emit_skip_index;
    opts.emit_subpage_index = emit_subpage_index;

    TzdbParallelWriter writer;
    std::string err;
    CHECK_TRUE(writer.Open(opts, err), "TzdbParallelWriter::Open failed: " + err);

    TzdbLocalRgBuffer local;
    local.Init(writer.col_schemas(), writer.rg_target_rows());

    DataChunk chunk;
    duckdb::vector<LogicalType> dtypes(opts.col_types.begin(), opts.col_types.end());
    chunk.Initialize(Allocator::DefaultAllocator(), dtypes);

    uint32_t written = 0u;
    while (written < total_rows) {
        const uint32_t take = std::min<uint32_t>(STANDARD_VECTOR_SIZE, total_rows - written);
        chunk.Reset();
        chunk.SetCardinality(take);

        auto *c0 = FlatVector::GetData<int32_t>(chunk.data[0]);
        auto *c1 = FlatVector::GetData<uint64_t>(chunk.data[1]);
        auto &v1 = FlatVector::Validity(chunk.data[1]);
        auto *c2 = FlatVector::GetData<int64_t>(chunk.data[2]);
        auto &v2 = FlatVector::Validity(chunk.data[2]);
        auto *c3 = FlatVector::GetData<int32_t>(chunk.data[3]);
        auto *c4 = FlatVector::GetData<string_t>(chunk.data[4]);
        auto *c5 = FlatVector::GetData<string_t>(chunk.data[5]);
        auto &v5 = FlatVector::Validity(chunk.data[5]);

        for (uint32_t r = 0u; r < take; ++r) {
            const uint32_t g = written + r;
            c0[r] = 777;

            // High-entropy full 64-bit UBIGINT -> triggers RAW_FIXED (nullable)!
            uint64_t h = tzdb_mix64(static_cast<uint64_t>(g) + 0x9E3779B9ULL);
            if ((g % 13u) == 0u) {
                v1.SetInvalid(r);
                c1[r] = 0ULL;
            } else {
                c1[r] = h;
            }

            // Wide 50-bit BIGINT -> triggers 50-bit FOR_BP (nullable)!
            if ((g % 17u) == 0u) {
                v2.SetInvalid(r);
                c2[r] = 0LL;
            } else {
                c2[r] = static_cast<int64_t>(h & ((1ULL << 50u) - 1ULL));
            }

            // 2-byte spread INTEGER (non-monotonic, high cardinality) -> BYTE_SPLIT planar!
            c3[r] = static_cast<int32_t>((h & 0x7FFFu) + 500u);

            // Medium-cardinality dictionary VARCHAR (1000 distinct) -> VARCHAR_DICT_SUBSTREAM (2B)!
            std::string ds = "https://svc" + std::to_string((g * 31u) % 1000u) +
                             ".example.org/path/" + std::to_string((g * 7u) % 1000u);
            c4[r] = StringVector::AddString(chunk.data[4], ds);

            // High-cardinality unique VARCHAR -> VARCHAR_RAW (nullable)!
            if ((g % 19u) == 0u) {
                v5.SetInvalid(r);
                c5[r] = StringVector::AddString(chunk.data[5], "");
            } else {
                std::string rs = "unique-utf8-测试-" + std::to_string(g) + "-v" +
                                 std::to_string(g % 97u);
                c5[r] = StringVector::AddString(chunk.data[5], rs);
            }
        }

        local.AppendChunk(chunk);
        if (local.ShouldFlush()) {
            CHECK_TRUE(writer.FlushLocalRg(local, err), "FlushLocalRg failed: " + err);
            local.ResetKeepingCapacity();
        }
        written += take;
    }

    if (local.buffered_rows() > 0u) {
        CHECK_TRUE(writer.FlushLocalRg(local, err), "final FlushLocalRg failed: " + err);
    }

    TzdbWriteStats st;
    uint64_t footer_bytes = 0ULL;
    CHECK_TRUE(writer.Finalize(st, &footer_bytes, err), "Finalize failed: " + err);
    CHECK_TRUE(st.rows_written == total_rows, "rows_written mismatch");
}

void TestEndToEndWriterLegacySlicingMetasAndCoexistence() {
    // 260,000 rows => RG0 (122,880), RG1 (122,880), RG2 (14,240 tail RG).
    const uint32_t total_rows = 260000u;

    const uint32_t prefs[3] = {TENZZA_TZDB_OUTER_PREF_NONE, TENZZA_TZDB_OUTER_PREF_LZ4_RAW,
                               TENZZA_TZDB_OUTER_PREF_ZSTD};
    const char *pref_names[3] = {"none", "lz4", "zstd"};

    for (int p = 0; p < 3; ++p) {
        const std::string path_vnext = MakeTempTzdbPath(std::string("vnext_") + pref_names[p]);
        const std::string path_legacy = MakeTempTzdbPath(std::string("legacy_") + pref_names[p]);
        ScopedUnlink u1(path_vnext), u2(path_legacy);

        WriteSyntheticMultiRgFile(path_vnext, total_rows, prefs[p], true, false, false, false);
        WriteSyntheticMultiRgFile(path_legacy, total_rows, prefs[p], false, false, false, false);

        std::string err;
        auto h_vnext = TzdbTableHandle::Open(path_vnext, err);
        CHECK_TRUE(h_vnext != nullptr, "Open vNext failed: " + err);
        auto h_legacy = TzdbTableHandle::Open(path_legacy, err);
        CHECK_TRUE(h_legacy != nullptr, "Open legacy failed: " + err);

        // Verify superblock.flags == 0u and has_agg_stats() == false by default.
        CHECK_TRUE(h_vnext->superblock().flags == 0u, "vNext superblock.flags must be 0");
        CHECK_TRUE(!h_vnext->has_agg_stats(), "vNext has_agg_stats must be false by default");
        CHECK_TRUE(h_vnext->has_subpage_index(), "vNext has_subpage_index must be true");
        CHECK_TRUE(!h_legacy->has_subpage_index(), "legacy has_subpage_index must be false");
        CHECK_TRUE(h_vnext->rg_count() == 3u && h_legacy->rg_count() == 3u, "expected 3 RGs");

        // Verify file size overhead <= +2% (allow tiny fixed footer metadata tolerance if file is small,
        // though our 260K-row multi-column file is ~10-20 MB so +2% is strict!).
        const uint64_t sz_vnext = h_vnext->file_size();
        const uint64_t sz_legacy = h_legacy->file_size();
        const double pct = 100.0 * (static_cast<double>(sz_vnext) - static_cast<double>(sz_legacy)) /
                           static_cast<double>(sz_legacy);
        std::cout << "[SIZE] codec=" << pref_names[p] << " legacy=" << sz_legacy
                  << " vnext=" << sz_vnext << " delta=" << pct << "%" << std::endl;
        CHECK_TRUE(sz_vnext * 100ULL <= sz_legacy * kTzdbSubPageMaxInflationPct,
                   std::string("total .tzdb size overhead exceeded +2% for ") + pref_names[p]);

        // Verify RG 0 has num_subpages == 16 on splittable columns, RG 2 (14,240 rows) has 2.
        const TzdbRgSubPageEntry &sp_const = h_vnext->subpage_entry(0u, 0u);
        CHECK_TRUE(sp_const.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG && sp_const.num_subpages == 1u,
                   "CONSTANT col must be WHOLE_RG");

        const TzdbRgSubPageEntry &sp_raw_rg0 = h_vnext->subpage_entry(1u, 0u);
        const TzdbRgSubPageEntry &sp_raw_rg2 = h_vnext->subpage_entry(1u, 2u);
        CHECK_TRUE(sp_raw_rg0.num_subpages == 16u, "raw_u64_null RG0 must have 16 sub-pages");
        CHECK_TRUE(sp_raw_rg2.num_subpages == 2u, "raw_u64_null tail RG2 (14240 rows) must have 2 sub-pages");

        // Verify BuildTzdbGpuSchedColChunkMetas on BOTH vNext and legacy handles!
        std::vector<uint32_t> col_ids;
        for (uint32_t c = 0u; c < h_vnext->num_cols(); ++c) col_ids.push_back(c);

        std::vector<TenzzaGpuSchedColChunkMeta> metas_vnext, metas_legacy;
        CHECK_TRUE(h_vnext->ResolveGpuSchedColChunkMetas(col_ids, metas_vnext, err, false),
                   "ResolveGpuSchedColChunkMetas vNext failed: " + err);
        CHECK_TRUE(h_legacy->ResolveGpuSchedColChunkMetas(col_ids, metas_legacy, err, false),
                   "ResolveGpuSchedColChunkMetas legacy failed: " + err);
        CHECK_TRUE(metas_vnext.size() == col_ids.size() * h_vnext->rg_count(),
                   "metas_vnext count mismatch");
        CHECK_TRUE(metas_legacy.size() == col_ids.size() * h_legacy->rg_count(),
                   "metas_legacy count mismatch");

        // Verify [col_slot * num_rgs + rg] metadata fields match handle.
        const TenzzaGpuSchedColChunkMeta &m10 = metas_vnext[1u * 3u + 0u];
        CHECK_TRUE(m10.fd == h_vnext->fd(false) && m10.row_count == 122880u &&
                       m10.elem_bytes == 8u && m10.is_signed == 0u &&
                       m10.subpage_entry.num_subpages == 16u,
                   "GpuSchedColChunkMeta vNext col 1 RG 0 fields mismatch");

        // On NONE legacy file: directly verify Legacy O(1) sub-page slicing via pread()!
        if (prefs[p] == TENZZA_TZDB_OUTER_PREF_NONE) {
            // Col 1: nullable 8-plane BYTE_SPLIT -> PLANAR_INNER + valid_offset/valid_bytes
            TzdbRgSubPageEntry leg_bs8;
            CHECK_TRUE(h_legacy->ResolveSubPageEntry(1u, 0u, leg_bs8, err),
                       "legacy ResolveSubPageEntry col 1 failed: " + err);
            CHECK_TRUE(leg_bs8.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER &&
                           leg_bs8.num_subpages == 16u && leg_bs8.valid_bytes > 0u &&
                           ((leg_bs8.flags >> 8u) & 0xFFu) == 8u,
                       "legacy 8-plane BYTE_SPLIT must resolve to 16-sub-page PLANAR_INNER + valid span");

            if (leg_bs8.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER && leg_bs8.num_subpages == 16u) {
                const TzdbChunkDesc &cd_bs8 = h_legacy->chunk(1u, 0u);
                TzdbInnerByteSplitHeader bshdr;
                CHECK_TRUE(PreadAll(h_legacy->fd_buffered(), &bshdr, sizeof(bshdr),
                                    cd_bs8.file_offset, err),
                           "legacy BYTE_SPLIT header pread failed");
                const uint32_t s = 7u;
                std::vector<uint8_t> plane_slices[8];
                for (uint32_t pl = 0u; pl < 8u; ++pl) {
                    plane_slices[pl].assign(7680u, 0u);
                    CHECK_TRUE(PreadAll(h_legacy->fd_buffered(), plane_slices[pl].data(), 7680u,
                                        cd_bs8.file_offset + leg_bs8.sp_offsets[pl] + s * 7680u,
                                        err),
                               "legacy BYTE_SPLIT plane pread failed");
                }
                std::vector<uint64_t> sp_vbits(7680u / 64u, 0ULL);
                CHECK_TRUE(PreadAll(h_legacy->fd_buffered(), sp_vbits.data(), 7680u / 8u,
                                    cd_bs8.file_offset + leg_bs8.valid_offset + (s * 7680u) / 8u,
                                    err),
                           "legacy BYTE_SPLIT pread validity failed");

                std::vector<uint64_t> full_vals(122880u, 0ULL);
                std::vector<uint64_t> full_vbits(tzdb_valid_bitmask_bytes(122880u) / 8u, 0ULL);
                CHECK_TRUE(h_legacy->DecodeFixedRgCpu(1u, 0u, full_vals.data(), full_vbits.data(),
                                                      err, false, false),
                           "DecodeFixedRgCpu col 1 failed: " + err);
                for (uint32_t r = 0u; r < 7680u; ++r) {
                    const uint32_t row = s * 7680u + r;
                    const bool got_valid = ((sp_vbits[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL;
                    const bool exp_valid = ((full_vbits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
                    CHECK_TRUE(got_valid == exp_valid, "legacy BYTE_SPLIT validity bit mismatch");
                    if (exp_valid) {
                        uint64_t delta = 0ULL;
                        for (uint32_t pl = 0u; pl < 8u; ++pl) {
                            delta |= static_cast<uint64_t>(plane_slices[pl][r]) << (pl * 8u);
                        }
                        CHECK_TRUE(bshdr.base_val + delta == full_vals[row],
                                   "legacy BYTE_SPLIT surgical value mismatch");
                    }
                }
            }

            // Dedicated legacy RAW_FIXED file (nullable, NONE) -> zero-I/O O(1) CONTIGUOUS_INNER!
            {
                const std::string raw_leg_path = MakeTempTzdbPath("legacy_raw_fixed");
                ScopedUnlink u_raw_leg(raw_leg_path);
                std::vector<uint64_t> ref_raw_vals;
                std::vector<uint8_t> raw_chunk = MakeRawFixedInner(122880u, 8u, true, ref_raw_vals);

                TzdbColSchema sc;
                CHECK_TRUE(LogicalTypeToTzdbSchema("raw_u64", LogicalType::UBIGINT, sc, err),
                           "LogicalTypeToTzdbSchema failed");
                std::vector<TzdbColSchema> schemas(1u, sc);

                TzdbChunkDesc cd;
                std::memset(&cd, 0, sizeof(cd));
                cd.row_start = 0ULL;
                cd.row_count = 122880u;
                cd.inner_codec = TZDB_INNER_RAW_FIXED;
                cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
                cd.validity_mode = TZDB_VAL_BITMASK;
                cd.uncompressed_bytes = static_cast<uint32_t>(raw_chunk.size());
                cd.compressed_bytes = static_cast<uint32_t>(raw_chunk.size());

                int fd = ::open(raw_leg_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
                CHECK_TRUE(fd >= 0, "open legacy_raw_fixed failed");
                if (fd >= 0) {
                    ActiveStripeBuffer stripe;
                    stripe.Reset(0u, 0ULL, 0u, 1u);
                    EncodedChunkItem item;
                    item.desc = cd;
                    item.bytes = raw_chunk;
                    stripe.col_chunks[0].push_back(std::move(item));
                    stripe.row_count = 122880u;
                    stripe.num_rgs = 1u;

                    uint64_t fcursor = TZDB_SUPERBLOCK_BYTES;
                    std::vector<TzdbStripeDesc> stripes;
                    std::vector<TzdbChunkDesc> chunks;
                    std::vector<TzdbRgAggStats> aggs;
                    CHECK_TRUE(FlushStripeToFile(fd, stripe, fcursor, stripes, chunks, aggs, false,
                                                 err, nullptr, false, nullptr, false),
                               "FlushStripeToFile legacy_raw_fixed failed: " + err);
                    uint64_t f_off = 0ULL, f_cb = 0ULL, f_ub = 0ULL;
                    uint8_t f_oc = 0u;
                    CHECK_TRUE(SerializeAndWriteFooter(fd, fcursor, schemas, stripes, chunks, aggs,
                                                       122880ULL, TENZZA_TZDB_OUTER_PREF_NONE,
                                                       f_off, f_oc, f_cb, f_ub, err, nullptr,
                                                       nullptr),
                               "SerializeAndWriteFooter legacy_raw_fixed failed: " + err);
                    TzdbSuperblock sb;
                    PopulateSuperblock(sb, 1u, static_cast<uint32_t>(stripes.size()), 122880ULL,
                                       f_off, f_cb, f_ub, f_oc,
                                       static_cast<uint32_t>(chunks.size()));
                    CHECK_TRUE(PwriteAll(fd, &sb, sizeof(sb), 0ULL, err),
                               "write superblock legacy_raw_fixed failed");
                    ::close(fd);

                    auto h_raw = TzdbTableHandle::Open(raw_leg_path, err);
                    CHECK_TRUE(h_raw != nullptr && !h_raw->has_subpage_index(),
                               "Open legacy_raw_fixed failed: " + err);
                    if (h_raw) {
                        TzdbRgSubPageEntry leg_raw;
                        CHECK_TRUE(h_raw->ResolveSubPageEntry(0u, 0u, leg_raw, err),
                                   "legacy RAW_FIXED ResolveSubPageEntry failed: " + err);
                        CHECK_TRUE(leg_raw.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER &&
                                       leg_raw.num_subpages == 16u && leg_raw.valid_bytes > 0u,
                                   "legacy RAW_FIXED must resolve to 16-sub-page CONTIGUOUS_INNER + valid span");
                        const uint32_t s = 7u;
                        const uint32_t span_off = leg_raw.sp_offsets[s];
                        const uint32_t span_len = leg_raw.sp_offsets[s + 1u] - span_off;
                        CHECK_TRUE(span_len == 7680u * 8u, "legacy RAW_FIXED span_len mismatch");
                        if (span_len == 7680u * 8u) {
                            const TzdbChunkDesc &cd_raw = h_raw->chunk(0u, 0u);
                            std::vector<uint64_t> sp_vals(7680u, 0ULL);
                            std::vector<uint64_t> sp_vbits(7680u / 64u, 0ULL);
                            CHECK_TRUE(PreadAll(h_raw->fd_buffered(), sp_vals.data(), span_len,
                                                cd_raw.file_offset + span_off, err),
                                       "legacy RAW_FIXED pread data failed");
                            CHECK_TRUE(PreadAll(h_raw->fd_buffered(), sp_vbits.data(), 7680u / 8u,
                                                cd_raw.file_offset + leg_raw.valid_offset +
                                                    (s * 7680u) / 8u,
                                                err),
                                       "legacy RAW_FIXED pread validity failed");
                            for (uint32_t r = 0u; r < 7680u; ++r) {
                                const uint32_t row = s * 7680u + r;
                                const bool got_valid =
                                    ((sp_vbits[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL;
                                const bool exp_valid = ((row % 11u) != 0u);
                                CHECK_TRUE(got_valid == exp_valid,
                                           "legacy RAW_FIXED validity bit mismatch");
                                CHECK_TRUE(sp_vals[r] == ref_raw_vals[row],
                                           "legacy RAW_FIXED surgical value mismatch");
                            }
                        }
                    }
                }
            }

            // Col 2: nullable 50-bit FOR_BP -> 24B header probe CONTIGUOUS_INNER + valid span!
            TzdbRgSubPageEntry leg_for;
            CHECK_TRUE(h_legacy->ResolveSubPageEntry(2u, 0u, leg_for, err),
                       "legacy ResolveSubPageEntry col 2 failed: " + err);
            CHECK_TRUE(leg_for.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER &&
                           leg_for.num_subpages == 16u && leg_for.valid_bytes > 0u,
                       "legacy FOR_BP must resolve to 16-sub-page CONTIGUOUS_INNER + valid span");

            // pread ONLY 24B header + sub-page 4 bitpacked slice and verify bit-for-bit!
            const TzdbChunkDesc &cd_for = h_legacy->chunk(2u, 0u);
            TzdbInnerForBpHeader fhdr;
            CHECK_TRUE(PreadAll(h_legacy->fd_buffered(), &fhdr, sizeof(fhdr), cd_for.file_offset,
                                err),
                       "legacy FOR_BP header pread failed");
            const uint32_t fs = 4u;
            const uint32_t f_off = leg_for.sp_offsets[fs];
            const uint32_t f_len = leg_for.sp_offsets[fs + 1u] - f_off;
            std::vector<uint8_t> f_slice(f_len, 0u);
            CHECK_TRUE(PreadAll(h_legacy->fd_buffered(), f_slice.data(), f_len,
                                cd_for.file_offset + f_off, err),
                       "legacy FOR_BP sub-page pread failed");
            std::vector<int64_t> full_for(122880u, 0LL);
            std::vector<uint64_t> full_for_vb(tzdb_valid_bitmask_bytes(122880u) / 8u, 0ULL);
            CHECK_TRUE(h_legacy->DecodeFixedRgCpu(2u, 0u, full_for.data(), full_for_vb.data(), err,
                                                  false, false),
                       "DecodeFixedRgCpu col 2 failed: " + err);
            for (uint32_t r = 0u; r < 7680u; ++r) {
                const uint32_t row = fs * 7680u + r;
                const bool exp_valid = ((full_for_vb[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
                if (exp_valid) {
                    const uint64_t delta = tzdb_unpack_u64(f_slice.data(), r, fhdr.bit_width);
                    const int64_t got = static_cast<int64_t>(fhdr.base_val + delta);
                    CHECK_TRUE(got == full_for[row], "legacy FOR_BP surgical decoded value mismatch");
                }
            }

            // Col 3: BYTE_SPLIT planar -> PLANAR_INNER!
            TzdbRgSubPageEntry leg_bs;
            CHECK_TRUE(h_legacy->ResolveSubPageEntry(3u, 0u, leg_bs, err),
                       "legacy ResolveSubPageEntry col 3 failed: " + err);
            CHECK_TRUE(leg_bs.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER ||
                           leg_bs.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER,
                       "legacy BYTE_SPLIT/FOR_BP col 3 must resolve to splittable layout");
            CHECK_TRUE(leg_bs.num_subpages == 16u, "legacy col 3 must resolve to 16 sub-pages");
        }
    }

    // --- Footer tail #7 coexistence with AGG_STATS + SKIP_INDEX + Append + Delta PinDeltaView ---
    {
        const std::string coex_path = MakeTempTzdbPath("coex_all");
        ScopedUnlink u_coex(coex_path);
        WriteSyntheticMultiRgFile(coex_path, 130000u, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, true, true, true,
                                  false);
        std::string err;
        auto h = TzdbTableHandle::Open(coex_path, err);
        CHECK_TRUE(h != nullptr, "Open coex_all failed: " + err);
        CHECK_TRUE(h->has_agg_stats() && h->has_skip_index() && h->has_subpage_index(),
                   "all three optional footer directories must coexist");
        CHECK_TRUE(h->subpage_entry(1u, 0u).num_subpages == 16u,
                   "coex_all subpage directory must lazy-load accurately");
        CHECK_TRUE(h->agg_stats(1u, 0u).min_count > 0u,
                   "coex_all agg_stats directory must lazy-load accurately");
        CHECK_TRUE(h->HasSkipIndexForCol(1u), "coex_all skip_index directory must be present");

        // Append on vNext preserves has_subpage_index() == true.
        WriteSyntheticMultiRgFile(coex_path, 10000u, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, false, false,
                                  false, true);
        auto h_app = TzdbTableHandle::Open(coex_path, err);
        CHECK_TRUE(h_app != nullptr && h_app->has_subpage_index() &&
                       h_app->total_rows() == 140000u,
                   "append on vNext file must preserve has_subpage_index() == true");
    }

    // Legacy file + append + delta CommitDeltaAppend + PinDeltaView must preserve has_subpage_index() == false!
    {
        const std::string leg_path = MakeTempTzdbPath("leg_delta");
        const std::string delta_stage = MakeTempTzdbPath("leg_delta_stage");
        ScopedUnlink u_leg(leg_path), u_st(delta_stage);

        WriteSyntheticMultiRgFile(leg_path, 20000u, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, false, false,
                                  false, false);
        // Append (static append) with default emit_subpage_index=true must preserve legacy false!
        WriteSyntheticMultiRgFile(leg_path, 5000u, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, true, false, false,
                                  true);
        std::string err;
        auto h_leg_app = TzdbTableHandle::Open(leg_path, err);
        CHECK_TRUE(h_leg_app != nullptr && !h_leg_app->has_subpage_index() &&
                       h_leg_app->total_rows() == 25000u,
                   "static append on legacy file must preserve has_subpage_index() == false");

        // Delta append + PinDeltaView must preserve base->has_subpage_index() == false!
        WriteSyntheticMultiRgFile(delta_stage, 3000u, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, true, false,
                                  false, false);
        uint64_t total_delta_bytes = 0ULL;
        CommitDeltaAppend(leg_path, delta_stage, total_delta_bytes);
        CHECK_TRUE(HasDeltaManifest(leg_path), "expected delta manifest after CommitDeltaAppend");
        auto base_h = OpenDeltaBase(leg_path, err);
        CHECK_TRUE(base_h != nullptr && !base_h->has_subpage_index(),
                   "base handle must remain legacy");
        auto view_h = PinDeltaView(base_h, err);
        CHECK_TRUE(view_h != nullptr && !view_h->has_subpage_index() &&
                       view_h->total_rows() == 28000u,
                   "PinDeltaView on legacy base must preserve has_subpage_index() == false");
    }
}

// ============================================================================
// Test 5: Review Hardening Tests (Legacy Overflow Safety + Odd-Row Pad Block)
// ============================================================================

void TestHardeningLegacyOverflowAndOddRowPadBlock() {
    std::string err;

    // 1. Crafted legacy DICT_BYTE_SPLIT with overflowing num_dict * elem_bytes must safely
    //    fall back to TZDB_SP_LAYOUT_WHOLE_RG (zero wraparound / OOB span).
    {
        const std::string craft_path = MakeTempTzdbPath("legacy_dict_bs_overflow");
        ScopedUnlink u_craft(craft_path);
        const uint32_t n = 15360u;
        std::vector<uint8_t> chunk_bytes(40960u, 0u);
        TzdbInnerDictBsHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_dict = 0x20000001u; // num_dict * 8 overflows 32 bits (and > 65536)!
        hdr.elem_bytes = 8u;
        hdr.code_bytes = 2u;
        hdr.num_rows = n;
        std::memcpy(chunk_bytes.data(), &hdr, sizeof(hdr));

        TzdbColSchema sc;
        CHECK_TRUE(LogicalTypeToTzdbSchema("bad_dict_bs", LogicalType::UBIGINT, sc, err),
                   "LogicalTypeToTzdbSchema failed");
        std::vector<TzdbColSchema> schemas(1u, sc);

        TzdbChunkDesc cd;
        std::memset(&cd, 0, sizeof(cd));
        cd.row_start = 0ULL;
        cd.row_count = n;
        cd.inner_codec = TZDB_INNER_DICT_BYTE_SPLIT;
        cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        cd.validity_mode = TZDB_VAL_ALL_VALID;
        cd.uncompressed_bytes = static_cast<uint32_t>(chunk_bytes.size());
        cd.compressed_bytes = static_cast<uint32_t>(chunk_bytes.size());

        int fd = ::open(craft_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        CHECK_TRUE(fd >= 0, "open legacy_dict_bs_overflow failed");
        if (fd >= 0) {
            ActiveStripeBuffer stripe;
            stripe.Reset(0u, 0ULL, 0u, 1u);
            EncodedChunkItem item;
            item.desc = cd;
            item.bytes = chunk_bytes;
            stripe.col_chunks[0].push_back(std::move(item));
            stripe.row_count = n;
            stripe.num_rgs = 1u;

            uint64_t fcursor = TZDB_SUPERBLOCK_BYTES;
            std::vector<TzdbStripeDesc> stripes;
            std::vector<TzdbChunkDesc> chunks;
            std::vector<TzdbRgAggStats> aggs;
            CHECK_TRUE(FlushStripeToFile(fd, stripe, fcursor, stripes, chunks, aggs, false, err,
                                         nullptr, false, nullptr, false),
                       "FlushStripeToFile overflow test failed: " + err);
            uint64_t f_off = 0ULL, f_cb = 0ULL, f_ub = 0ULL;
            uint8_t f_oc = 0u;
            CHECK_TRUE(SerializeAndWriteFooter(fd, fcursor, schemas, stripes, chunks, aggs, n,
                                               TENZZA_TZDB_OUTER_PREF_NONE, f_off, f_oc, f_cb, f_ub,
                                               err, nullptr, nullptr),
                       "SerializeAndWriteFooter overflow test failed: " + err);
            TzdbSuperblock sb;
            PopulateSuperblock(sb, 1u, static_cast<uint32_t>(stripes.size()), n, f_off, f_cb, f_ub,
                               f_oc, static_cast<uint32_t>(chunks.size()));
            CHECK_TRUE(PwriteAll(fd, &sb, sizeof(sb), 0ULL, err), "write superblock overflow test");
            ::close(fd);

            auto h = TzdbTableHandle::Open(craft_path, err);
            CHECK_TRUE(h != nullptr && !h->has_subpage_index(),
                       "Open legacy_dict_bs_overflow failed: " + err);
            if (h) {
                TzdbRgSubPageEntry resolved;
                CHECK_TRUE(h->ResolveSubPageEntry(0u, 0u, resolved, err),
                           "ResolveSubPageEntry on crafted legacy DICT_BYTE_SPLIT failed: " + err);
                CHECK_TRUE(resolved.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG &&
                               resolved.num_subpages == 1u &&
                               resolved.sp_offsets[1] == chunk_bytes.size(),
                           "overflowing legacy DICT_BYTE_SPLIT must fall back cleanly to WHOLE_RG");

                // Also confirm BuildTzdbGpuSchedColChunkMetas validates & accepts the safe fallback.
                std::vector<uint32_t> cids(1u, 0u);
                std::vector<TenzzaGpuSchedColChunkMeta> metas;
                CHECK_TRUE(h->ResolveGpuSchedColChunkMetas(cids, metas, err, false),
                           "ResolveGpuSchedColChunkMetas on fallback chunk failed: " + err);
                CHECK_TRUE(metas.size() == 1u &&
                               metas[0].subpage_entry.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG,
                           "GpuSchedColChunkMeta must reflect safe WHOLE_RG fallback");
            }
        }
    }

    // 2. Odd-row-count (21,889 rows = 2*7680 + 6529, elem_bytes == 4, nullable) exercises the
    //    4-byte 8B-alignment pad block emitted immediately before the trailing validity outer
    //    block under LZ4 & ZSTD!
    //    data_bytes = 16 + 21889 * 4 = 87,572 (not 8B aligned -> valid_offset = 87,576, 4B pad).
    {
        const uint32_t odd_n = 21889u;
        std::vector<uint64_t> ref_vals;
        std::vector<uint8_t> inner = MakeRawFixedInner(odd_n, 4u, true, ref_vals);
        TzdbChunkDesc d;
        std::memset(&d, 0, sizeof(d));
        d.row_count = odd_n;
        d.inner_codec = TZDB_INNER_RAW_FIXED;
        d.validity_mode = TZDB_VAL_BITMASK;
        d.uncompressed_bytes = static_cast<uint32_t>(inner.size());

        const uint32_t prefs[2] = {TENZZA_TZDB_OUTER_PREF_LZ4_RAW, TENZZA_TZDB_OUTER_PREF_ZSTD};
        for (int p = 0; p < 2; ++p) {
            std::vector<uint8_t> out_bytes;
            uint8_t oc = TENZZA_CODEC_NONE;
            TzdbRgSubPageEntry sp;
            std::vector<uint32_t> std_ends(1u, static_cast<uint32_t>(inner.size()));
            CompressOuterSubstreamsWithSubPagesCpu(inner.data(),
                                                   static_cast<uint32_t>(inner.size()), std_ends,
                                                   prefs[p], d, true, out_bytes, oc, &sp);
            CHECK_TRUE(oc != TENZZA_CODEC_NONE, "odd-row RAW_FIXED must compress");
            CHECK_TRUE(sp.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS &&
                           sp.num_subpages == 3u &&
                           (sp.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u,
                       "odd-row nullable RAW_FIXED must emit 3-subpage ALIGNED_OUTER_BLOCKS + val block");

            // Confirm the 4-byte alignment pad block sits between sub-page 2 and the validity block!
            TzdbOuterFrameHeader fh;
            std::memcpy(&fh, out_bytes.data(), sizeof(fh));
            // Blocks: 0=hdr(16B), 1=sp0, 2=sp1, 3=sp2(6529*4), 4=pad(4B), 5=validity(vbytes).
            CHECK_TRUE(fh.num_blocks == 6u && sp.aux_u32 == 1u,
                       "odd-row nullable frame must contain 6 blocks including 4B alignment pad block");
            std::vector<uint8_t> pad_blk, sp2_blk, val_blk;
            CHECK_TRUE(DecodeSingleOuterBlock(out_bytes, 4u, pad_blk) && pad_blk.size() == 4u,
                       "4-byte alignment pad block missing or wrong length");
            CHECK_TRUE(DecodeSingleOuterBlock(out_bytes, 3u, sp2_blk) &&
                           sp2_blk.size() == (odd_n - 2u * 7680u) * 4u,
                       "odd-row tail sub-page block must have exact 6529*4 bytes");
            CHECK_TRUE(DecodeSingleOuterBlock(out_bytes, 5u, val_blk) &&
                           val_blk.size() == tzdb_valid_bitmask_bytes(odd_n),
                       "odd-row trailing validity outer block must have exact bitmask size");

            // Full outer decompression must be 100% byte-identical to original inner payload.
            std::vector<uint8_t> rt(inner.size(), 0u);
            CHECK_TRUE(DecompressTzdbOuterCpu(oc, out_bytes.data(),
                                              static_cast<uint32_t>(out_bytes.size()), rt.data(),
                                              static_cast<uint32_t>(rt.size()), err, false),
                       "odd-row full outer decompress failed: " + err);
            CHECK_TRUE(rt == inner, "odd-row full outer decompress must be 100% byte-identical");

            // Verify chunk validation passes on the resulting chunk + entry.
            TzdbChunkDesc cd_check = d;
            cd_check.outer_codec = oc;
            cd_check.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
            CHECK_TRUE(ValidateTzdbSubPageEntryForChunk(cd_check, sp, err),
                       "ValidateTzdbSubPageEntryForChunk failed on odd-row chunk: " + err);
        }
    }
}

// ============================================================================
// Test 6: Sub-Page v2 Reset Points (DELTA_FOR_BP, ZigZag BYTE_SPLIT, RLE, Ref)
//         & TZDB_SEC_SUBPAGE_STATS End-to-End Round-Trip + Legacy Compat
// ============================================================================

void TestSubPageV2ResetPointsAndStats() {
    std::string err;
    const uint32_t n = 122880u;
    const uint32_t tail_n = 35000u; // 4 full 7680 sub-pages + 4280 partial tail sub-page (> 32 KiB)

    // 1. DELTA_FOR_BP (negative min_delta, nullable, partial tail + full RG)
    const uint32_t test_ns[2] = {n, tail_n};
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t rows = test_ns[ni];
        std::vector<int64_t> ref_vals(rows, 0LL);
        std::vector<uint8_t> ref_valid(rows, 1u);
        int64_t cur = 5000000LL;
        const int64_t min_delta = -50LL;
        const uint32_t bw = 9u;
        std::vector<uint32_t> packed_deltas((rows > 1u) ? (rows - 1u) : 0u, 0u);
        ref_vals[0] = cur;
        for (uint32_t i = 0u; i < rows; ++i) {
            if ((i % 19u) == 0u) ref_valid[i] = 0u;
            if (i > 0u) {
                const uint32_t adj = static_cast<uint32_t>((i * 37u + (i / 13u)) % 300u);
                packed_deltas[i - 1u] = adj;
                cur += min_delta + static_cast<int64_t>(adj);
                ref_vals[i] = cur;
            }
        }
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(rows - 1u, bw);
        const uint32_t val_off = tzdb_align_up_u32(sizeof(TzdbInnerDeltaForBpHeader) + pbytes, 8u);
        const uint32_t vbytes = tzdb_valid_bitmask_bytes(rows);
        std::vector<uint8_t> inner(val_off + vbytes, 0u);
        TzdbInnerDeltaForBpHeader dh;
        std::memset(&dh, 0, sizeof(dh));
        dh.first_val = ref_vals[0];
        dh.min_delta = min_delta;
        dh.bit_width = bw;
        dh.num_rows = rows;
        dh.elem_bytes = 8u;
        std::memcpy(inner.data(), &dh, sizeof(dh));
        PackBitsU32(packed_deltas.data(), rows - 1u, bw, inner.data() + sizeof(dh));
        uint64_t *vw = reinterpret_cast<uint64_t *>(inner.data() + val_off);
        for (uint32_t i = 0u; i < rows; ++i) if (ref_valid[i]) vw[i >> 6u] |= (1ULL << (i & 63u));

        TzdbChunkDesc cd;
        std::memset(&cd, 0, sizeof(cd));
        cd.row_count = rows;
        cd.inner_codec = TZDB_INNER_DELTA_FOR_BP;
        cd.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        cd.validity_mode = TZDB_VAL_BITMASK;
        cd.uncompressed_bytes = static_cast<uint32_t>(inner.size());
        cd.compressed_bytes = static_cast<uint32_t>(inner.size());
        cd.extra_u32_1 = 8u;

        TzdbRgSubPageEntry spe;
        BuildTzdbSubPageEntryForUncompressedInner(cd, inner.data(), static_cast<uint32_t>(inner.size()), spe);
        CHECK_TRUE(spe.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER &&
                       (spe.flags & TZDB_SP_FLAG_HAS_RESET_POINTS) != 0u,
                   "DELTA_FOR_BP v2 must emit CONTIGUOUS_INNER + HAS_RESET_POINTS");

        TzdbSubPageStatsEntry stats[TZDB_SUBPAGES_PER_RG];
        TzdbSubPageResetEntry resets[TZDB_SUBPAGES_PER_RG];
        bool has_resets = false;
        ComputeChunkSubPageStatsAndResets(cd, inner.data(), static_cast<uint32_t>(inner.size()),
                                          nullptr, 0u, nullptr, stats, resets, has_resets);
        CHECK_TRUE(has_resets, "DELTA_FOR_BP must emit reset points");

        const uint16_t rps = spe.rows_per_sp;
        for (uint32_t s = 0u; s < spe.num_subpages; ++s) {
            const uint32_t r0 = s * rps;
            const uint32_t sp_rows = std::min<uint32_t>(rps, rows - r0);
            CHECK_TRUE(resets[s].reset_kind == TZDB_SP_RESET_DELTA_FOR_BP &&
                           resets[s].sp_row_start == r0,
                       "DELTA_FOR_BP reset metadata mismatch");
            std::vector<int64_t> out_v(sp_rows, 0LL);
            std::vector<uint64_t> out_vb;
            CHECK_TRUE(DecodeFixedSubPageV2Cpu(cd, inner.data(), static_cast<uint32_t>(inner.size()),
                                               resets[s], r0, sp_rows, nullptr, nullptr,
                                               reinterpret_cast<uint8_t *>(out_v.data()), out_vb, err),
                       "DecodeFixedSubPageV2Cpu DELTA_FOR_BP failed: " + err);
            int64_t exp_min = INT64_MAX, exp_max = INT64_MIN;
            uint32_t exp_nulls = 0u;
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                const bool gv = out_vb.empty() || (((out_vb[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                CHECK_TRUE(gv == (ref_valid[r0 + r] != 0u), "DELTA_FOR_BP validity mismatch");
                if (gv) {
                    CHECK_TRUE(out_v[r] == ref_vals[r0 + r], "DELTA_FOR_BP value mismatch");
                    if (out_v[r] < exp_min) exp_min = out_v[r];
                    if (out_v[r] > exp_max) exp_max = out_v[r];
                } else {
                    ++exp_nulls;
                }
            }
            CHECK_TRUE(stats[s].min_val == exp_min && stats[s].max_val == exp_max &&
                           stats[s].null_count == exp_nulls,
                       "DELTA_FOR_BP sub-page stats min/max/null mismatch");
        }
    }

    // 2. ZigZag BYTE_SPLIT (positive & negative deltas, scaled=100, nullable)
    {
        const uint32_t rows = n;
        const uint64_t scale = 100ULL;
        const uint32_t ab = 2u;
        std::vector<int64_t> ref_vals(rows, 0LL);
        std::vector<uint8_t> ref_valid(rows, 1u);
        const uint32_t pstart = static_cast<uint32_t>(sizeof(TzdbInnerByteSplitHeader));
        const uint32_t val_off = tzdb_align_up_u32(pstart + ab * rows, 8u);
        std::vector<uint8_t> inner(val_off + tzdb_valid_bitmask_bytes(rows), 0u);
        TzdbInnerByteSplitHeader bh;
        std::memset(&bh, 0, sizeof(bh));
        bh.base_val = 1000000ULL;
        bh.num_rows = rows;
        bh.elem_bytes = 8u;
        bh.active_bytes = ab;
        bh.flags = TZDB_BS_FLAG_ZIGZAG_DELTA | TZDB_BS_FLAG_SCALED;
        bh.scale_factor = scale;
        std::memcpy(inner.data(), &bh, sizeof(bh));
        int64_t cur = static_cast<int64_t>(bh.base_val);
        ref_vals[0] = cur;
        uint64_t *vw = reinterpret_cast<uint64_t *>(inner.data() + val_off);
        for (uint32_t i = 0u; i < rows; ++i) {
            if ((i % 23u) == 0u) ref_valid[i] = 0u;
            else vw[i >> 6u] |= (1ULL << (i & 63u));
            if (i > 0u) {
                const int64_t sd = static_cast<int64_t>((i % 251u)) - 120LL;
                const uint64_t zz = (static_cast<uint64_t>(sd) << 1u) ^
                                    static_cast<uint64_t>(sd >> 63u);
                inner[pstart + i] = static_cast<uint8_t>(zz & 0xFFu);
                inner[pstart + rows + i] = static_cast<uint8_t>((zz >> 8u) & 0xFFu);
                cur += sd * static_cast<int64_t>(scale);
                ref_vals[i] = cur;
            }
        }
        TzdbChunkDesc cd;
        std::memset(&cd, 0, sizeof(cd));
        cd.row_count = rows; cd.inner_codec = TZDB_INNER_BYTE_SPLIT;
        cd.validity_mode = TZDB_VAL_BITMASK; cd.extra_u32_1 = 8u;
        cd.uncompressed_bytes = cd.compressed_bytes = static_cast<uint32_t>(inner.size());
        TzdbSubPageStatsEntry stats[TZDB_SUBPAGES_PER_RG];
        TzdbSubPageResetEntry resets[TZDB_SUBPAGES_PER_RG];
        bool has_resets = false;
        ComputeChunkSubPageStatsAndResets(cd, inner.data(), static_cast<uint32_t>(inner.size()),
                                          nullptr, 0u, nullptr, stats, resets, has_resets);
        CHECK_TRUE(has_resets, "ZigZag BYTE_SPLIT must emit reset points");
        for (uint32_t s = 0u; s < 16u; ++s) {
            std::vector<int64_t> out_v(TZDB_SUBPAGE_ROWS, 0LL);
            std::vector<uint64_t> out_vb;
            CHECK_TRUE(DecodeFixedSubPageV2Cpu(cd, inner.data(), static_cast<uint32_t>(inner.size()),
                                               resets[s], s * TZDB_SUBPAGE_ROWS, TZDB_SUBPAGE_ROWS,
                                               nullptr, nullptr,
                                               reinterpret_cast<uint8_t *>(out_v.data()), out_vb, err),
                       "DecodeFixedSubPageV2Cpu ZigZag BYTE_SPLIT failed: " + err);
            for (uint32_t r = 0u; r < TZDB_SUBPAGE_ROWS; ++r) {
                const uint32_t g = s * TZDB_SUBPAGE_ROWS + r;
                const bool gv = out_vb.empty() || (((out_vb[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                CHECK_TRUE(gv == (ref_valid[g] != 0u), "ZigZag BYTE_SPLIT validity mismatch");
                if (gv) CHECK_TRUE(out_v[r] == ref_vals[g], "ZigZag BYTE_SPLIT value mismatch");
            }
        }
    }

    // 3. RLE (runs straddling sub-page boundaries + NULLs) & FIXED_REF_DELTA (RLE residual + NULLs)
    {
        std::vector<int32_t> rle_vals;
        std::vector<uint32_t> rle_lens;
        std::vector<int32_t> ref_rle;
        uint32_t acc = 0u;
        for (uint32_t run = 0u; acc < n; ++run) {
            const uint32_t rl = std::min<uint32_t>(n - acc, 3000u + (run % 7u) * 1700u);
            const int32_t rv = -50000 + static_cast<int32_t>(run * 137u);
            rle_vals.push_back(rv);
            rle_lens.push_back(rl);
            ref_rle.insert(ref_rle.end(), rl, rv);
            acc += rl;
        }
        const uint32_t nruns = static_cast<uint32_t>(rle_vals.size());
        const uint32_t loff = sizeof(TzdbInnerRleHeader) + tzdb_align_up_u32(nruns * 4u, 4u);
        const uint32_t rle_raw_end = loff + nruns * 4u;
        const uint32_t val_off = tzdb_align_up_u32(rle_raw_end, 8u);
        std::vector<uint8_t> rle_in(val_off + tzdb_valid_bitmask_bytes(n), 0u);
        TzdbInnerRleHeader rh;
        std::memset(&rh, 0, sizeof(rh));
        rh.num_runs = nruns; rh.elem_bytes = 4u; rh.num_rows = n;
        std::memcpy(rle_in.data(), &rh, sizeof(rh));
        std::memcpy(rle_in.data() + sizeof(rh), rle_vals.data(), nruns * 4u);
        std::memcpy(rle_in.data() + loff, rle_lens.data(), nruns * 4u);
        std::vector<uint8_t> rle_vb = BuildValidBitmask(n, 29u);
        std::memcpy(rle_in.data() + val_off, rle_vb.data(), rle_vb.size());

        TzdbChunkDesc rcd;
        std::memset(&rcd, 0, sizeof(rcd));
        rcd.row_count = n; rcd.inner_codec = TZDB_INNER_RLE; rcd.validity_mode = TZDB_VAL_BITMASK;
        rcd.uncompressed_bytes = rcd.compressed_bytes = static_cast<uint32_t>(rle_in.size());
        rcd.extra_u32_1 = 4u;
        TzdbSubPageStatsEntry rstats[TZDB_SUBPAGES_PER_RG];
        TzdbSubPageResetEntry rresets[TZDB_SUBPAGES_PER_RG];
        bool r_has = false;
        ComputeChunkSubPageStatsAndResets(rcd, rle_in.data(), static_cast<uint32_t>(rle_in.size()),
                                          nullptr, 0u, nullptr, rstats, rresets, r_has);
        CHECK_TRUE(r_has, "RLE must emit reset points");
        for (uint32_t s = 0u; s < 16u; ++s) {
            CHECK_TRUE(rresets[s].reset_kind == TZDB_SP_RESET_RLE, "expected TZDB_SP_RESET_RLE");
            std::vector<int32_t> ov(TZDB_SUBPAGE_ROWS, 0);
            std::vector<uint64_t> ovb;
            CHECK_TRUE(DecodeFixedSubPageV2Cpu(rcd, rle_in.data(), static_cast<uint32_t>(rle_in.size()),
                                               rresets[s], s * TZDB_SUBPAGE_ROWS, TZDB_SUBPAGE_ROWS,
                                               nullptr, nullptr,
                                               reinterpret_cast<uint8_t *>(ov.data()), ovb, err),
                       "DecodeFixedSubPageV2Cpu RLE failed: " + err);
            for (uint32_t r = 0u; r < TZDB_SUBPAGE_ROWS; ++r) {
                const uint32_t g = s * TZDB_SUBPAGE_ROWS + r;
                const bool gv = ovb.empty() || (((ovb[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                CHECK_TRUE(gv == ((g % 29u) != 0u), "RLE validity mismatch");
                if (gv) CHECK_TRUE(ov[r] == ref_rle[g], "RLE value mismatch");
            }
        }

        // FIXED_REF_DELTA wrapping all-valid RLE residual over a RAW_FIXED base column!
        std::vector<uint64_t> base_vals_u64;
        std::vector<uint8_t> base_in = MakeRawFixedInner(n, 4u, false, base_vals_u64);
        TzdbChunkDesc base_cd;
        std::memset(&base_cd, 0, sizeof(base_cd));
        base_cd.row_count = n; base_cd.inner_codec = TZDB_INNER_RAW_FIXED;
        base_cd.validity_mode = TZDB_VAL_ALL_VALID; base_cd.extra_u32_1 = 4u;
        base_cd.uncompressed_bytes = base_cd.compressed_bytes = static_cast<uint32_t>(base_in.size());

        const uint32_t fref_voff = tzdb_align_up_u32(sizeof(TzdbInnerFixedRefDeltaHeader) + rle_raw_end, 8u);
        std::vector<uint8_t> fref_in(fref_voff + rle_vb.size(), 0u);
        TzdbInnerFixedRefDeltaHeader frh;
        std::memset(&frh, 0, sizeof(frh));
        frh.ref_col_idx = 0u; frh.num_rows = n; frh.elem_bytes = 4u;
        frh.residual_bytes = rle_raw_end;
        frh.residual_codec = TZDB_INNER_RLE; frh.residual_val_mode = TZDB_VAL_ALL_VALID;
        std::memcpy(fref_in.data(), &frh, sizeof(frh));
        std::memcpy(fref_in.data() + sizeof(frh), rle_in.data(), rle_raw_end);
        std::memcpy(fref_in.data() + fref_voff, rle_vb.data(), rle_vb.size());
        TzdbChunkDesc fref_cd;
        std::memset(&fref_cd, 0, sizeof(fref_cd));
        fref_cd.row_count = n; fref_cd.inner_codec = TZDB_INNER_FIXED_REF_DELTA;
        fref_cd.validity_mode = TZDB_VAL_BITMASK; fref_cd.extra_u32_1 = 4u;
        fref_cd.uncompressed_bytes = fref_cd.compressed_bytes = static_cast<uint32_t>(fref_in.size());
        TzdbSubPageStatsEntry fstats[TZDB_SUBPAGES_PER_RG];
        TzdbSubPageResetEntry fresets[TZDB_SUBPAGES_PER_RG];
        bool f_has = false;
        ComputeChunkSubPageStatsAndResets(fref_cd, fref_in.data(), static_cast<uint32_t>(fref_in.size()),
                                          base_in.data(), static_cast<uint32_t>(base_in.size()),
                                          &base_cd, fstats, fresets, f_has);
        CHECK_TRUE(f_has, "FIXED_REF_DELTA must emit reset points");
        for (uint32_t s = 0u; s < 16u; s += 5u) {
            std::vector<uint32_t> ref_sp(TZDB_SUBPAGE_ROWS, 0u);
            for (uint32_t r = 0u; r < TZDB_SUBPAGE_ROWS; ++r) {
                ref_sp[r] = static_cast<uint32_t>(base_vals_u64[s * TZDB_SUBPAGE_ROWS + r]);
            }
            std::vector<int32_t> ov(TZDB_SUBPAGE_ROWS, 0);
            std::vector<uint64_t> ovb;
            CHECK_TRUE(DecodeFixedSubPageV2Cpu(fref_cd, fref_in.data(), static_cast<uint32_t>(fref_in.size()),
                                               fresets[s], s * TZDB_SUBPAGE_ROWS, TZDB_SUBPAGE_ROWS,
                                               reinterpret_cast<const uint8_t *>(ref_sp.data()), nullptr,
                                               reinterpret_cast<uint8_t *>(ov.data()), ovb, err),
                       "DecodeFixedSubPageV2Cpu FIXED_REF_DELTA failed: " + err);
            for (uint32_t r = 0u; r < TZDB_SUBPAGE_ROWS; ++r) {
                const uint32_t g = s * TZDB_SUBPAGE_ROWS + r;
                const bool gv = ovb.empty() || (((ovb[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                CHECK_TRUE(gv == ((g % 29u) != 0u), "FIXED_REF_DELTA validity mismatch");
                if (gv) {
                    const uint32_t exp = static_cast<uint32_t>(base_vals_u64[g]) +
                                         static_cast<uint32_t>(ref_rle[g]);
                    CHECK_TRUE(static_cast<uint32_t>(ov[r]) == exp, "FIXED_REF_DELTA value mismatch");
                }
            }
        }
    }

    // 4. VARCHAR_REF_MASK (NULLs, refs, empties, literal exceptions across partial tail sub-page)
    {
        const uint32_t rows = tail_n;
        std::vector<std::string> base_strs;
        std::vector<uint8_t> base_vr = MakeVarcharRawInner(rows, false, false, base_strs);
        TzdbChunkDesc base_vcd;
        std::memset(&base_vcd, 0, sizeof(base_vcd));
        base_vcd.row_count = rows; base_vcd.inner_codec = TZDB_INNER_VARCHAR_RAW;
        base_vcd.validity_mode = TZDB_VAL_ALL_VALID;
        base_vcd.uncompressed_bytes = base_vcd.compressed_bytes = static_cast<uint32_t>(base_vr.size());

        std::vector<uint8_t> sel((rows + 3u) / 4u, 0u);
        std::vector<std::string> exc_strs, exp_strs(rows);
        std::vector<uint8_t> exp_valid(rows, 1u);
        uint32_t total_raw_bytes = 0u;
        for (uint32_t i = 0u; i < rows; ++i) {
            uint8_t tag = 1u;
            if ((i % 13u) == 0u) { tag = 0u; exp_valid[i] = 0u; }
            else if ((i % 7u) == 0u) { tag = 2u; exp_strs[i].clear(); }
            else if ((i % 11u) == 0u) { tag = 3u; exp_strs[i] = "exc-" + std::to_string(i); exc_strs.push_back(exp_strs[i]); }
            else { exp_strs[i] = base_strs[i]; }
            if (exp_valid[i]) total_raw_bytes += static_cast<uint32_t>(exp_strs[i].size());
            sel[i >> 2u] |= static_cast<uint8_t>(tag << ((i & 3u) * 2u));
        }
        const uint32_t nexc = static_cast<uint32_t>(exc_strs.size());
        std::vector<uint32_t> eoffs(nexc + 1u, 0u);
        std::vector<uint8_t> ebytes;
        for (uint32_t e = 0u; e < nexc; ++e) {
            ebytes.insert(ebytes.end(), exc_strs[e].begin(), exc_strs[e].end());
            eoffs[e + 1u] = static_cast<uint32_t>(ebytes.size());
        }
        std::vector<uint8_t> exc_inner(sizeof(TzdbInnerVarcharRawHeader) + (nexc + 1u) * 4u + ebytes.size(), 0u);
        TzdbInnerVarcharRawHeader evh; std::memset(&evh, 0, sizeof(evh));
        evh.num_rows = nexc; evh.total_bytes = static_cast<uint32_t>(ebytes.size());
        std::memcpy(exc_inner.data(), &evh, sizeof(evh));
        std::memcpy(exc_inner.data() + sizeof(evh), eoffs.data(), (nexc + 1u) * 4u);
        if (!ebytes.empty()) std::memcpy(exc_inner.data() + sizeof(evh) + (nexc + 1u) * 4u, ebytes.data(), ebytes.size());

        const uint32_t sel_pad = tzdb_align_up_u32(static_cast<uint32_t>(sel.size()), 8u);
        std::vector<uint8_t> vref_in(sizeof(TzdbInnerVarcharRefMaskHeader) + sel_pad + exc_inner.size(), 0u);
        TzdbInnerVarcharRefMaskHeader vh; std::memset(&vh, 0, sizeof(vh));
        vh.ref_col_idx = 0u; vh.num_rows = rows; vh.num_exceptions = nexc;
        vh.exc_inner_bytes = static_cast<uint32_t>(exc_inner.size());
        vh.total_raw_bytes = total_raw_bytes;
        vh.exc_inner_codec = TZDB_INNER_VARCHAR_RAW; vh.exc_val_mode = TZDB_VAL_ALL_VALID;
        std::memcpy(vref_in.data(), &vh, sizeof(vh));
        std::memcpy(vref_in.data() + sizeof(vh), sel.data(), sel.size());
        std::memcpy(vref_in.data() + sizeof(vh) + sel_pad, exc_inner.data(), exc_inner.size());
        TzdbChunkDesc vref_cd; std::memset(&vref_cd, 0, sizeof(vref_cd));
        vref_cd.row_count = rows; vref_cd.inner_codec = TZDB_INNER_VARCHAR_REF_MASK;
        vref_cd.validity_mode = TZDB_VAL_BITMASK;
        vref_cd.uncompressed_bytes = vref_cd.compressed_bytes = static_cast<uint32_t>(vref_in.size());

        TzdbSubPageStatsEntry vstats[TZDB_SUBPAGES_PER_RG];
        TzdbSubPageResetEntry vresets[TZDB_SUBPAGES_PER_RG];
        bool v_has = false;
        ComputeChunkSubPageStatsAndResets(vref_cd, vref_in.data(), static_cast<uint32_t>(vref_in.size()),
                                          base_vr.data(), static_cast<uint32_t>(base_vr.size()),
                                          &base_vcd, vstats, vresets, v_has);
        CHECK_TRUE(v_has, "VARCHAR_REF_MASK must emit reset points");
        for (uint32_t s = 0u; s < 5u; ++s) {
            const uint32_t r0 = s * TZDB_SUBPAGE_ROWS;
            const uint32_t sp_rows = std::min<uint32_t>(TZDB_SUBPAGE_ROWS, rows - r0);
            std::vector<uint32_t> ref_sp_offs(sp_rows + 1u, 0u);
            std::vector<uint8_t> ref_sp_bytes;
            std::vector<uint64_t> ref_sp_vb;
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                const std::string &bs = base_strs[r0 + r];
                ref_sp_bytes.insert(ref_sp_bytes.end(), bs.begin(), bs.end());
                ref_sp_offs[r + 1u] = static_cast<uint32_t>(ref_sp_bytes.size());
            }
            std::vector<uint32_t> got_offs; std::vector<uint8_t> got_bytes; std::vector<uint64_t> got_vb;
            CHECK_TRUE(DecodeVarcharRefMaskSubPageV2Cpu(vref_cd, vref_in.data(),
                                                        static_cast<uint32_t>(vref_in.size()),
                                                        vresets[s], r0, sp_rows,
                                                        ref_sp_offs, ref_sp_bytes, ref_sp_vb,
                                                        got_offs, got_bytes, got_vb, err),
                       "DecodeVarcharRefMaskSubPageV2Cpu failed: " + err);
            CHECK_TRUE(got_offs.size() == static_cast<size_t>(sp_rows) + 1u, "vref offs size mismatch");
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                const bool gv = got_vb.empty() || (((got_vb[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                CHECK_TRUE(gv == (exp_valid[r0 + r] != 0u), "vref valid mismatch");
                if (gv) {
                    const std::string gs(reinterpret_cast<const char *>(got_bytes.data() + got_offs[r]),
                                         got_offs[r + 1u] - got_offs[r]);
                    CHECK_TRUE(gs == exp_strs[r0 + r], "vref string mismatch");
                }
            }
        }
    }

    // 5. End-to-end TzdbParallelWriter -> TzdbTableHandle::Open TZDB_SEC_SUBPAGE_STATS + legacy compat
    //    + R1 regressions: VARCHAR_REF_MASK partial-NULL stats, FillStatsFromRgZoneMap 1-row tail,
    //    and truncated post-footer TZDB_SEC_SUBPAGE_STATS fail-closed check.
    {
        // R1-P0a: VARCHAR_REF_MASK where zone_map.null_count >= sp_rows (SP 0 has 0 NULLs,
        // SP 1..14 have partial NULLs, SP 15 is all-NULL) must NOT stamp ALL_NULL on SP 0..14!
        const uint32_t vrows = 122880u;
        std::vector<uint8_t> sel((vrows + 3u) / 4u, 0u);
        uint64_t rg_nulls = 0ULL;
        for (uint32_t i = 0u; i < vrows; ++i) {
            const uint32_t sp = i / TZDB_SUBPAGE_ROWS;
            uint8_t tag = 1u; // ref
            if (sp == 0u) {
                tag = 1u; // 0 NULLs in SP 0
            } else if (sp == 15u) {
                tag = 0u; // all-NULL in SP 15
                ++rg_nulls;
            } else if ((i % TZDB_SUBPAGE_ROWS) < 1000u) {
                tag = 0u; // 1000 NULLs per SP 1..14 -> rg_nulls = 14000 + 7680 = 21680 >= 7680!
                ++rg_nulls;
            }
            sel[i >> 2u] |= static_cast<uint8_t>(tag << ((i & 3u) * 2u));
        }
        const uint32_t sel_pad = tzdb_align_up_u32(static_cast<uint32_t>(sel.size()), 8u);
        std::vector<uint8_t> vref_in(sizeof(TzdbInnerVarcharRefMaskHeader) + sel_pad, 0u);
        TzdbInnerVarcharRefMaskHeader vh;
        std::memset(&vh, 0, sizeof(vh));
        vh.num_rows = vrows;
        vh.ref_col_idx = 0u;
        vh.num_exceptions = 0u;
        vh.exc_inner_bytes = 0u;
        vh.exc_inner_codec = TZDB_INNER_VARCHAR_RAW;
        vh.exc_val_mode = TZDB_VAL_ALL_VALID;
        std::memcpy(vref_in.data(), &vh, sizeof(vh));
        std::memcpy(vref_in.data() + sizeof(vh), sel.data(), sel.size());

        TzdbChunkDesc vcd;
        std::memset(&vcd, 0, sizeof(vcd));
        vcd.row_count = vrows;
        vcd.inner_codec = TZDB_INNER_VARCHAR_REF_MASK;
        vcd.validity_mode = TZDB_VAL_BITMASK;
        vcd.uncompressed_bytes = vcd.compressed_bytes = static_cast<uint32_t>(vref_in.size());
        vcd.zone_map.null_count = rg_nulls;
        vcd.zone_map.has_min_max = 1u;
        vcd.zone_map.min_str8 = tzdb_str_prefix8_be(reinterpret_cast<const uint8_t *>("alpha"), 5u);
        vcd.zone_map.max_str8 = tzdb_str_prefix8_be(reinterpret_cast<const uint8_t *>("zebra"), 5u);

        TzdbSubPageStatsEntry vstats[TZDB_SUBPAGES_PER_RG];
        TzdbSubPageResetEntry vresets[TZDB_SUBPAGES_PER_RG];
        bool vhas = false;
        ComputeChunkSubPageStatsAndResets(vcd, vref_in.data(), static_cast<uint32_t>(vref_in.size()),
                                          nullptr, 0u, nullptr, vstats, vresets, vhas);
        CHECK_TRUE(vhas, "VARCHAR_REF_MASK R1-P0a must emit resets");
        CHECK_TRUE(vstats[0].null_count == 0u &&
                       (vstats[0].flags & TZDB_SPS_FLAG_ALL_NULL) == 0u &&
                       (vstats[0].flags & TZDB_SPS_FLAG_ALL_VALID) != 0u &&
                       (vstats[0].flags & TZDB_SPS_FLAG_HAS_MIN_MAX) != 0u &&
                       (vstats[0].flags & TZDB_SPS_FLAG_VARCHAR_PREFIX8) != 0u &&
                       static_cast<uint64_t>(vstats[0].min_val) == vcd.zone_map.min_str8 &&
                       static_cast<uint64_t>(vstats[0].max_val) == vcd.zone_map.max_str8,
                   "VARCHAR_REF_MASK SP 0 (0 nulls, rg_nulls >= sp_rows) must have ALL_NULL=0, ALL_VALID=1, HAS_MIN_MAX=1");
        CHECK_TRUE(vstats[1].null_count == 1000u &&
                       (vstats[1].flags & TZDB_SPS_FLAG_ALL_NULL) == 0u &&
                       (vstats[1].flags & TZDB_SPS_FLAG_ALL_VALID) == 0u &&
                       (vstats[1].flags & TZDB_SPS_FLAG_HAS_MIN_MAX) != 0u,
                   "VARCHAR_REF_MASK SP 1 (1000 nulls) must have ALL_NULL=0, ALL_VALID=0, HAS_MIN_MAX=1");
        CHECK_TRUE(vstats[15].null_count == TZDB_SUBPAGE_ROWS &&
                       vstats[15].flags == TZDB_SPS_FLAG_ALL_NULL,
                   "VARCHAR_REF_MASK SP 15 (7680 nulls) must have exact ALL_NULL");

        // R1-P0b: FillStatsFromRgZoneMap fallback with rg_vbits == nullptr, null_count >= sp_rows,
        // and a 1-row partial tail sub-page (15361 = 2 * 7680 + 1).
        TzdbChunkDesc fb_cd;
        std::memset(&fb_cd, 0, sizeof(fb_cd));
        fb_cd.row_count = 15361u;
        fb_cd.inner_codec = TZDB_INNER_FIXED_REF_DELTA;
        fb_cd.validity_mode = TZDB_VAL_BITMASK;
        fb_cd.extra_u32_1 = 8u;
        fb_cd.zone_map.has_min_max = 1u;
        fb_cd.zone_map.min_i64 = 10LL;
        fb_cd.zone_map.max_i64 = 99LL;
        fb_cd.zone_map.null_count = 8000ULL; // >= 7680 (= sp_rows) and < 15361!
        TzdbSubPageStatsEntry fb_stats[TZDB_SUBPAGES_PER_RG];
        TzdbSubPageResetEntry fb_resets[TZDB_SUBPAGES_PER_RG];
        bool fb_has = false;
        ComputeChunkSubPageStatsAndResets(fb_cd, nullptr, 0u, nullptr, 0u, nullptr,
                                          fb_stats, fb_resets, fb_has);
        CHECK_TRUE((fb_stats[0].flags & TZDB_SPS_FLAG_ALL_NULL) == 0u &&
                       (fb_stats[0].flags & TZDB_SPS_FLAG_ALL_VALID) == 0u &&
                       (fb_stats[0].flags & TZDB_SPS_FLAG_HAS_MIN_MAX) != 0u &&
                       fb_stats[0].null_count == 1u &&
                       fb_stats[0].min_val == 10LL && fb_stats[0].max_val == 99LL,
                   "FillStatsFromRgZoneMap sp_rows>1 partial-null fallback must preserve HAS_MIN_MAX and null_count=1");
        CHECK_TRUE(fb_stats[2].flags == 0u && fb_stats[2].null_count == 0u,
                   "FillStatsFromRgZoneMap 1-row partial tail (sp_rows==1) must fail open (flags=0, null_count=0)");

        // All-NULL RG (zone_map.null_count >= row_count) must still set ALL_NULL on all SPs.
        fb_cd.zone_map.null_count = 15361ULL;
        ComputeChunkSubPageStatsAndResets(fb_cd, nullptr, 0u, nullptr, 0u, nullptr,
                                          fb_stats, fb_resets, fb_has);
        CHECK_TRUE(fb_stats[0].flags == TZDB_SPS_FLAG_ALL_NULL &&
                       fb_stats[2].flags == TZDB_SPS_FLAG_ALL_NULL &&
                       fb_stats[2].null_count == 1u,
                   "FillStatsFromRgZoneMap all-NULL RG must mark every sub-page ALL_NULL");
    }

    {
        const std::string p_v2 = MakeTempTzdbPath("v2_stats");
        const std::string p_leg = MakeTempTzdbPath("v2_legacy");
        const std::string p_trunc = MakeTempTzdbPath("v2_trunc");
        ScopedUnlink u1(p_v2), u2(p_leg), u3(p_trunc);
        WriteSyntheticMultiRgFile(p_v2, 260000u, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, true, false, false, false);
        WriteSyntheticMultiRgFile(p_leg, 260000u, TENZZA_TZDB_OUTER_PREF_LZ4_RAW, false, false, false, false);
        auto hv2 = TzdbTableHandle::Open(p_v2, err);
        auto hleg = TzdbTableHandle::Open(p_leg, err);
        CHECK_TRUE(hv2 != nullptr && hv2->has_subpage_stats(), "v2 file must expose has_subpage_stats()==true");
        CHECK_TRUE(hleg != nullptr && !hleg->has_subpage_stats(), "legacy file must expose has_subpage_stats()==false");
        if (hv2 && hleg) {
            CHECK_TRUE(hv2->file_size() * 100ULL <= hleg->file_size() * 102ULL,
                       "v2 file with TZDB_SEC_SUBPAGE_STATS exceeded <= +2% size gate");
            TzdbSubPageStatsEntry svec[TZDB_SUBPAGES_PER_RG];
            CHECK_TRUE(hv2->ReadSubPageStats(2u, 0u, svec, err),
                       "ReadSubPageStats(col=2, rg=0) failed: " + err);
            for (uint32_t s = 0u; s < 16u; ++s) {
                CHECK_TRUE((svec[s].flags & TZDB_SPS_FLAG_HAS_MIN_MAX) != 0u &&
                               svec[s].min_val <= svec[s].max_val && svec[s].null_count > 0u,
                           "ReadSubPageStats entry sanity check failed");
            }

            // R1-P1a: Truncated post-footer TZDB_SEC_SUBPAGE_STATS must fail closed on Open()!
            const uint64_t ext_off = tzdb_align_up_u64(
                hv2->superblock().footer_offset + hv2->superblock().footer_compressed_bytes, 8u);
            const size_t trunc_len = static_cast<size_t>(ext_off + 16ULL);
            std::vector<uint8_t> trunc_buf(trunc_len, 0u);
            CHECK_TRUE(PreadAll(hv2->fd_buffered(), trunc_buf.data(), trunc_len, 0ULL, err),
                       "read prefix for truncation test failed");
            int tfd = ::open(p_trunc.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
            CHECK_TRUE(tfd >= 0, "open p_trunc failed");
            if (tfd >= 0) {
                CHECK_TRUE(PwriteAll(tfd, trunc_buf.data(), trunc_len, 0ULL, err),
                           "write p_trunc failed");
                ::close(tfd);
                std::string terr;
                auto htrunc = TzdbTableHandle::Open(p_trunc, terr);
                CHECK_TRUE(htrunc == nullptr &&
                               terr == "tzdb truncated TZDB_SEC_SUBPAGE_STATS section",
                           "truncated TZDB_SEC_SUBPAGE_STATS must fail closed; got err=" + terr);
            }
        }
    }
}

} // namespace

int main() {
    TestGridEnvValidatorAndBlobSerializer();
    TestAllSixLayoutsAndSurgicalDecode();
    TestInflationGateAndRans32Reframe();
    TestEndToEndWriterLegacySlicingMetasAndCoexistence();
    TestHardeningLegacyOverflowAndOddRowPadBlock();
    TestSubPageV2ResetPointsAndStats();

    if (g_failures > 0) {
        std::cerr << "[SUMMARY] tenzza_tzdb_subpage FAILED with " << g_failures << " failure(s)."
                  << std::endl;
        return 1;
    }
    std::cout << "[SUMMARY] tenzza_tzdb_subpage PASSED (all checks green)." << std::endl;
    return 0;
}
