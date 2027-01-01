// SPDX-License-Identifier: Apache-2.0
// `.tzdb` vNext Sub-Page metadata builders, per-RG <=+2% size-inflation gate,
// footer blob serializer/validator, legacy O(1) sub-page span resolver, and
// TenzzaGpuSchedColChunkMeta builder for GPU-driven execution.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_subpage.hpp"
#include "storage/tzdb_store_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

namespace {

static const uint32_t kMaxAlignedRowsPerSp = 65472u; // Largest multiple of 64 fitting in uint16_t
static const uint32_t kTzdbZstdLargeBlockBytes = 2097152u; // Matches CompressOuterSubstreamsCpu

struct TzdbInnerSubPagePlan {
    bool uncompressed_splittable;
    bool compressed_splittable;
    uint8_t uncompressed_layout_kind;
    uint8_t compressed_layout_kind;
    uint16_t rows_per_sp;
    uint8_t num_subpages;
    uint8_t plane_count;
    bool has_reset_points;
    uint32_t header_bytes;
    uint32_t valid_offset;
    uint32_t valid_bytes;
    uint32_t data_bytes_end;
    uint32_t aux_u32;
    uint32_t sp_inner_offsets[17];
    std::vector<std::pair<uint32_t, uint32_t>> leading_outer_ranges;
    std::vector<std::pair<uint32_t, uint32_t>> body_outer_ranges;

    TzdbInnerSubPagePlan()
        : uncompressed_splittable(false),
          compressed_splittable(false),
          uncompressed_layout_kind(static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)),
          compressed_layout_kind(static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)),
          rows_per_sp(0u),
          num_subpages(1u),
          plane_count(1u),
          has_reset_points(false),
          header_bytes(0u),
          valid_offset(0u),
          valid_bytes(0u),
          data_bytes_end(0u),
          aux_u32(0u) {
        std::memset(sp_inner_offsets, 0, sizeof(sp_inner_offsets));
    }
};

void AppendSplitRanges(uint32_t start, uint32_t end, uint32_t max_blk_bytes,
                       std::vector<std::pair<uint32_t, uint32_t>> &out) {
    uint32_t cur = start;
    while (cur < end) {
        const uint32_t take = std::min<uint32_t>(max_blk_bytes, end - cur);
        out.push_back(std::make_pair(cur, take));
        cur += take;
    }
}

// 32-lane interleaved order-0 rANS encoder matching FallbackCpuRans32 / TZDB_RANS32_HEADER_BYTES.
uint32_t CompressRans32Cpu(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_cap) {
    if (src_len == 0u || dst_cap <= TZDB_RANS32_HEADER_BYTES) return 0u;

    uint32_t raw_freq[256];
    std::memset(raw_freq, 0, sizeof(raw_freq));
    for (uint32_t i = 0u; i < src_len; ++i) {
        ++raw_freq[src[i]];
    }

    uint16_t freq[256];
    std::memset(freq, 0, sizeof(freq));
    uint32_t active_count = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (raw_freq[s] > 0u) ++active_count;
    }
    if (active_count == 0u) return 0u;

    uint32_t sum_freq = 0u;
    uint32_t max_sym = 0u;
    uint32_t max_raw = 0u;
    const uint64_t max_sym_freq = static_cast<uint64_t>(TZDB_RANS32_M - active_count + 1u);
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (raw_freq[s] == 0u) continue;
        uint64_t scaled = (static_cast<uint64_t>(raw_freq[s]) * TZDB_RANS32_M + (src_len >> 1u)) /
                          static_cast<uint64_t>(src_len);
        if (scaled < 1ULL) scaled = 1ULL;
        if (scaled > max_sym_freq) scaled = max_sym_freq;
        const uint16_t f = static_cast<uint16_t>(scaled);
        freq[s] = f;
        sum_freq += f;
        if (raw_freq[s] > max_raw) {
            max_raw = raw_freq[s];
            max_sym = s;
        }
    }
    while (sum_freq > TZDB_RANS32_M) {
        uint32_t pick = 256u;
        uint32_t best = 1u;
        for (uint32_t s = 0u; s < 256u; ++s) {
            if (freq[s] > best) {
                best = freq[s];
                pick = s;
            }
        }
        if (pick >= 256u) return 0u;
        --freq[pick];
        --sum_freq;
    }
    if (sum_freq < TZDB_RANS32_M) {
        freq[max_sym] = static_cast<uint16_t>(freq[max_sym] + (TZDB_RANS32_M - sum_freq));
        sum_freq = TZDB_RANS32_M;
    }

    uint16_t cdf[256];
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        cdf[s] = static_cast<uint16_t>(acc);
        acc += freq[s];
    }

    uint32_t states[TZDB_RANS32_LANES];
    uint32_t counts[TZDB_RANS32_LANES];
    std::memset(counts, 0, sizeof(counts));
    std::vector<uint16_t> lane_words[TZDB_RANS32_LANES];
    size_t total_words = 0u;

    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        uint32_t st = TZDB_RANS32_L;
        if (lane < src_len) {
            const uint32_t last_idx =
                lane + ((src_len - 1u - lane) / TZDB_RANS32_LANES) * TZDB_RANS32_LANES;
            std::vector<uint16_t> &wvec = lane_words[lane];
            wvec.reserve((src_len / TZDB_RANS32_LANES) / 2u + 8u);
            for (int64_t pos = static_cast<int64_t>(last_idx);
                 pos >= static_cast<int64_t>(lane);
                 pos -= static_cast<int64_t>(TZDB_RANS32_LANES)) {
                const uint8_t sym = src[pos];
                const uint32_t f = freq[sym];
                const uint64_t x_max = static_cast<uint64_t>(f) << 20u;
                while (static_cast<uint64_t>(st) >= x_max) {
                    wvec.push_back(static_cast<uint16_t>(st & 0xFFFFu));
                    st >>= 16u;
                }
                st = ((st / f) << TZDB_RANS32_LOG_M) + static_cast<uint32_t>(cdf[sym]) + (st % f);
            }
            std::reverse(wvec.begin(), wvec.end());
            counts[lane] = static_cast<uint32_t>(wvec.size());
            total_words += wvec.size();
        }
        states[lane] = st;
    }

    const size_t total_bytes = static_cast<size_t>(TZDB_RANS32_HEADER_BYTES) + (total_words << 1u);
    if (total_bytes > dst_cap) return 0u;

    std::memcpy(dst, &src_len, 4u);
    std::memcpy(dst + 4u, freq, 512u);
    std::memcpy(dst + 516u, states, 128u);
    std::memcpy(dst + 644u, counts, 128u);
    size_t off = TZDB_RANS32_HEADER_BYTES;
    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        if (!lane_words[lane].empty()) {
            const size_t nb = lane_words[lane].size() * 2u;
            std::memcpy(dst + off, lane_words[lane].data(), nb);
            off += nb;
        }
    }
    return static_cast<uint32_t>(total_bytes);
}

uint32_t CompressLz4RansCpu(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_cap) {
    if (src_len == 0u || dst_cap <= TZDB_RANS32_HEADER_BYTES) return 0u;
    const int bound = duckdb_lz4::LZ4_compressBound(static_cast<int>(src_len));
    if (bound <= 0) return 0u;
    std::vector<uint8_t> mid(4u + static_cast<size_t>(bound));
    const int lrc = duckdb_lz4::LZ4_compress_default(
        reinterpret_cast<const char *>(src), reinterpret_cast<char *>(mid.data() + 4u),
        static_cast<int>(src_len), bound);
    if (lrc <= 0) return 0u;
    const uint32_t lz4_len = static_cast<uint32_t>(lrc);
    std::memcpy(mid.data(), &lz4_len, 4u);
    return CompressRans32Cpu(mid.data(), 4u + lz4_len, dst, dst_cap);
}

bool BuildInnerSubPagePlan(const TzdbChunkDesc &desc, const uint8_t *inner, uint32_t inner_len,
                           uint32_t leading_max_blk_bytes, TzdbInnerSubPagePlan &plan) {
    plan = TzdbInnerSubPagePlan();
    if (!inner || inner_len < kTzdbSubPageMinChunkBytes || desc.row_count == 0u ||
        desc.validity_mode == TZDB_VAL_ALL_NULL) {
        return false;
    }

    uint16_t rps = 0u;
    uint8_t nsp = 1u;
    if (!ComputeTzdbSubPageGrid(desc.row_count, rps, nsp)) {
        return false;
    }

    const uint32_t n = desc.row_count;
    const bool need_vbits = (desc.validity_mode == TZDB_VAL_BITMASK);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;

    plan.rows_per_sp = rps;
    plan.num_subpages = nsp;

    auto finalize_tail_check = [&](uint32_t data_end) -> bool {
        plan.data_bytes_end = data_end;
        if (need_vbits) {
            const uint32_t val_off = tzdb_align_up_u32(data_end, 8u);
            if (val_off > inner_len || vbytes > inner_len - val_off ||
                val_off + vbytes != inner_len) {
                return false;
            }
            plan.valid_offset = val_off;
            plan.valid_bytes = vbytes;
        } else {
            if (data_end != inner_len) return false;
            plan.valid_offset = 0u;
            plan.valid_bytes = 0u;
        }
        return true;
    };

    switch (static_cast<TzdbInnerCodec>(desc.inner_codec)) {
    case TZDB_INNER_CONSTANT:
    case TZDB_INNER_RLE:
    case TZDB_INNER_FIXED_REF_DELTA:
    case TZDB_INNER_ALP:
    case TZDB_INNER_FIXED_128_DELTA:
    case TZDB_INNER_VARCHAR_CONSTANT:
    case TZDB_INNER_VARCHAR_REF_MASK:
    case TZDB_INNER_VARCHAR_FSST:
        return false;

    case TZDB_INNER_DELTA_FOR_BP: {
        if (inner_len < sizeof(TzdbInnerDeltaForBpHeader)) return false;
        TzdbInnerDeltaForBpHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        if (hdr.num_rows != n || hdr.bit_width == 0u || hdr.bit_width > 64u) return false;
        const uint32_t ndeltas = (n > 1u) ? (n - 1u) : 0u;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(ndeltas, hdr.bit_width);
        const uint64_t data_end64 = sizeof(hdr) + static_cast<uint64_t>(pbytes);
        if (data_end64 > inner_len || !finalize_tail_check(static_cast<uint32_t>(data_end64))) {
            return false;
        }
        plan.header_bytes = static_cast<uint32_t>(sizeof(hdr));
        plan.plane_count = 1u;
        plan.aux_u32 = hdr.bit_width;
        plan.has_reset_points = true;
        plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
        plan.compressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint64_t bit_off =
                static_cast<uint64_t>(s) * static_cast<uint64_t>(rps) * hdr.bit_width;
            plan.sp_inner_offsets[s] = static_cast<uint32_t>(sizeof(hdr) + (bit_off >> 3u));
        }
        plan.sp_inner_offsets[nsp] = static_cast<uint32_t>(data_end64);
        plan.leading_outer_ranges.push_back(std::make_pair(0u, plan.header_bytes));
        for (uint32_t s = 0u; s < nsp; ++s) {
            if (plan.sp_inner_offsets[s + 1u] <= plan.sp_inner_offsets[s]) return false;
            plan.body_outer_ranges.push_back(
                std::make_pair(plan.sp_inner_offsets[s],
                               plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s]));
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_RAW_FIXED: {
        if (inner_len < sizeof(TzdbInnerRawFixedHeader)) return false;
        TzdbInnerRawFixedHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t eb = hdr.elem_bytes;
        if (hdr.num_rows != n || (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u)) {
            return false;
        }
        const uint64_t data_end64 = sizeof(hdr) + static_cast<uint64_t>(n) * eb;
        if (data_end64 > inner_len || !finalize_tail_check(static_cast<uint32_t>(data_end64))) {
            return false;
        }
        plan.header_bytes = static_cast<uint32_t>(sizeof(hdr));
        plan.plane_count = 1u;
        plan.aux_u32 = eb;
        plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
        plan.compressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
        for (uint32_t s = 0u; s <= nsp; ++s) {
            const uint32_t r = std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
            plan.sp_inner_offsets[s] =
                static_cast<uint32_t>(sizeof(hdr) + static_cast<uint64_t>(r) * eb);
        }
        plan.leading_outer_ranges.push_back(std::make_pair(0u, plan.header_bytes));
        for (uint32_t s = 0u; s < nsp; ++s) {
            plan.body_outer_ranges.push_back(
                std::make_pair(plan.sp_inner_offsets[s],
                               plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s]));
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_FOR_BP: {
        if (inner_len < sizeof(TzdbInnerForBpHeader)) return false;
        TzdbInnerForBpHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        if (hdr.num_rows != n || hdr.bit_width == 0u || hdr.bit_width > 64u) return false;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, hdr.bit_width);
        const uint64_t data_end64 = sizeof(hdr) + static_cast<uint64_t>(pbytes);
        if (data_end64 > inner_len || !finalize_tail_check(static_cast<uint32_t>(data_end64))) {
            return false;
        }
        plan.header_bytes = static_cast<uint32_t>(sizeof(hdr));
        plan.plane_count = 1u;
        plan.aux_u32 = hdr.bit_width;
        plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
        plan.compressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint64_t bit_off =
                static_cast<uint64_t>(s) * static_cast<uint64_t>(rps) * hdr.bit_width;
            plan.sp_inner_offsets[s] = static_cast<uint32_t>(sizeof(hdr) + (bit_off >> 3u));
        }
        plan.sp_inner_offsets[nsp] = static_cast<uint32_t>(data_end64);
        plan.leading_outer_ranges.push_back(std::make_pair(0u, plan.header_bytes));
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t len = plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s];
            if (len == 0u) return false;
            plan.body_outer_ranges.push_back(std::make_pair(plan.sp_inner_offsets[s], len));
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_DICT_BP: {
        if (inner_len < sizeof(TzdbInnerDictBpHeader)) return false;
        TzdbInnerDictBpHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t eb = hdr.elem_bytes;
        if (hdr.num_rows != n || hdr.num_dict == 0u || hdr.bit_width == 0u || hdr.bit_width > 32u ||
            (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u)) {
            return false;
        }
        const uint64_t dict_padded64 =
            tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_dict) * static_cast<uint64_t>(eb), 4u);
        const uint64_t codes_start64 = static_cast<uint64_t>(sizeof(hdr)) + dict_padded64;
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, hdr.bit_width);
        if (codes_start64 > inner_len || static_cast<uint64_t>(pbytes) > inner_len - codes_start64) {
            return false;
        }
        const uint64_t data_end64 = codes_start64 + static_cast<uint64_t>(pbytes);
        if (!finalize_tail_check(static_cast<uint32_t>(data_end64))) {
            return false;
        }
        const uint32_t codes_start = static_cast<uint32_t>(codes_start64);
        plan.header_bytes = codes_start;
        plan.plane_count = 1u;
        plan.aux_u32 = hdr.bit_width;
        plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
        plan.compressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint64_t bit_off =
                static_cast<uint64_t>(s) * static_cast<uint64_t>(rps) * hdr.bit_width;
            plan.sp_inner_offsets[s] = static_cast<uint32_t>(codes_start + (bit_off >> 3u));
        }
        plan.sp_inner_offsets[nsp] = static_cast<uint32_t>(data_end64);
        AppendSplitRanges(0u, codes_start, leading_max_blk_bytes, plan.leading_outer_ranges);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t len = plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s];
            if (len == 0u) return false;
            plan.body_outer_ranges.push_back(std::make_pair(plan.sp_inner_offsets[s], len));
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_BYTE_SPLIT: {
        if (inner_len < sizeof(TzdbInnerByteSplitHeader)) return false;
        TzdbInnerByteSplitHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        if (hdr.num_rows != n || hdr.active_bytes == 0u || hdr.active_bytes > hdr.elem_bytes ||
            hdr.active_bytes > 16u) {
            return false;
        }
        plan.has_reset_points = ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u);
        const uint32_t planes_start = static_cast<uint32_t>(sizeof(hdr));
        const uint64_t data_end64 =
            planes_start + static_cast<uint64_t>(hdr.active_bytes) * static_cast<uint64_t>(n);
        if (data_end64 > inner_len || !finalize_tail_check(static_cast<uint32_t>(data_end64))) {
            return false;
        }
        plan.header_bytes = planes_start;
        plan.plane_count = static_cast<uint8_t>(hdr.active_bytes);
        plan.leading_outer_ranges.push_back(std::make_pair(0u, planes_start));

        if (hdr.active_bytes == 1u) {
            plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
            plan.compressed_layout_kind =
                static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
            for (uint32_t s = 0u; s <= nsp; ++s) {
                const uint32_t r = std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
                plan.sp_inner_offsets[s] = planes_start + r;
            }
            for (uint32_t s = 0u; s < nsp; ++s) {
                plan.body_outer_ranges.push_back(
                    std::make_pair(plan.sp_inner_offsets[s],
                                   plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s]));
            }
        } else {
            plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_PLANAR_INNER);
            plan.compressed_layout_kind =
                static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR);
            for (uint32_t p = 0u; p <= hdr.active_bytes; ++p) {
                plan.sp_inner_offsets[p] = planes_start + p * n;
            }
            for (uint32_t p = 0u; p < hdr.active_bytes; ++p) {
                const uint32_t p_base = planes_start + p * n;
                for (uint32_t s = 0u; s < nsp; ++s) {
                    const uint32_t r0 = s * static_cast<uint32_t>(rps);
                    const uint32_t r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
                    plan.body_outer_ranges.push_back(std::make_pair(p_base + r0, r1 - r0));
                }
            }
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_DICT_BYTE_SPLIT: {
        if (inner_len < sizeof(TzdbInnerDictBsHeader)) return false;
        TzdbInnerDictBsHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        const uint32_t eb = hdr.elem_bytes;
        if (hdr.num_rows != n || hdr.num_dict == 0u ||
            (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u)) {
            return false;
        }
        const uint32_t max_dict = (hdr.code_bytes == 1u) ? 256u : 65536u;
        if (hdr.num_dict > max_dict) {
            return false;
        }
        const uint64_t dict_padded64 =
            tzdb_align_up_u64(static_cast<uint64_t>(hdr.num_dict) * static_cast<uint64_t>(eb), 8u);
        const uint64_t codes_start64 = static_cast<uint64_t>(sizeof(hdr)) + dict_padded64;
        const uint64_t code_total64 =
            static_cast<uint64_t>(hdr.code_bytes) * static_cast<uint64_t>(n);
        if (codes_start64 > inner_len || code_total64 > inner_len - codes_start64) {
            return false;
        }
        const uint64_t data_end64 = codes_start64 + code_total64;
        if (!finalize_tail_check(static_cast<uint32_t>(data_end64))) {
            return false;
        }
        const uint32_t codes_start = static_cast<uint32_t>(codes_start64);
        plan.header_bytes = codes_start;
        plan.plane_count = static_cast<uint8_t>(hdr.code_bytes);
        // Preserve substream 0 ([0, codes_start)) intact for dictionary-only readers.
        AppendSplitRanges(0u, codes_start, leading_max_blk_bytes, plan.leading_outer_ranges);

        if (hdr.code_bytes == 1u) {
            plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
            plan.compressed_layout_kind =
                static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
            for (uint32_t s = 0u; s <= nsp; ++s) {
                const uint32_t r = std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
                plan.sp_inner_offsets[s] = codes_start + r;
            }
            for (uint32_t s = 0u; s < nsp; ++s) {
                plan.body_outer_ranges.push_back(
                    std::make_pair(plan.sp_inner_offsets[s],
                                   plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s]));
            }
        } else {
            plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_PLANAR_INNER);
            plan.compressed_layout_kind =
                static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR);
            for (uint32_t p = 0u; p <= hdr.code_bytes; ++p) {
                plan.sp_inner_offsets[p] = codes_start + p * n;
            }
            for (uint32_t p = 0u; p < hdr.code_bytes; ++p) {
                const uint32_t p_base = codes_start + p * n;
                for (uint32_t s = 0u; s < nsp; ++s) {
                    const uint32_t r0 = s * static_cast<uint32_t>(rps);
                    const uint32_t r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
                    plan.body_outer_ranges.push_back(std::make_pair(p_base + r0, r1 - r0));
                }
            }
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_VARCHAR_SORTED_FC_DICT: {
        if (inner_len < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
        TzdbInnerVarcharFcDictHeader fh;
        std::memcpy(&fh, inner, sizeof(fh));
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width == 0u ||
            fh.bit_width > 32u) {
            return false;
        }
        const uint64_t ng64 =
            (static_cast<uint64_t>(fh.dict_entries) + static_cast<uint64_t>(fh.restart_interval) -
             1ULL) /
            static_cast<uint64_t>(fh.restart_interval);
        const uint64_t fc_padded64 =
            tzdb_align_up_u64(static_cast<uint64_t>(fh.fc_stream_bytes), 4u);
        if (ng64 > static_cast<uint64_t>(inner_len) / 8ULL || fc_padded64 > inner_len) {
            return false;
        }
        const uint64_t off_codes64 =
            static_cast<uint64_t>(sizeof(fh)) + ng64 * 8ULL + fc_padded64;
        const uint32_t exp_codes = tzdb_bitpack_bytes_u32(n, fh.bit_width);
        if (fh.codes_bytes != exp_codes || off_codes64 > inner_len ||
            static_cast<uint64_t>(fh.codes_bytes) != static_cast<uint64_t>(inner_len) - off_codes64) {
            return false;
        }
        const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
        plan.header_bytes = off_codes;
        plan.data_bytes_end = inner_len;
        plan.valid_offset = 0u;
        plan.valid_bytes = 0u;
        plan.plane_count = 1u;
        plan.aux_u32 = fh.bit_width;
        plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
        plan.compressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint64_t bit_off =
                static_cast<uint64_t>(s) * static_cast<uint64_t>(rps) * fh.bit_width;
            plan.sp_inner_offsets[s] = static_cast<uint32_t>(off_codes + (bit_off >> 3u));
        }
        plan.sp_inner_offsets[nsp] = inner_len;
        AppendSplitRanges(0u, off_codes, leading_max_blk_bytes, plan.leading_outer_ranges);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t len = plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s];
            if (len == 0u) return false;
            plan.body_outer_ranges.push_back(std::make_pair(plan.sp_inner_offsets[s], len));
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: {
        if (inner_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, inner, sizeof(sh));
        if (sh.num_rows != n || sh.dict_entries == 0u || sh.code_bytes < 1u ||
            sh.code_bytes > 3u) {
            return false;
        }
        const uint64_t ends_padded = tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t dict_pay_raw =
            (sh.ends_mode == 2u) ? static_cast<uint64_t>(sh.fc_stream_bytes)
                                 : static_cast<uint64_t>(sh.total_dict_bytes);
        const uint64_t dict_pay_padded = tzdb_align_up_u64(dict_pay_raw, 8u);
        const uint64_t off_bytes64 = sizeof(sh) + ends_padded;
        const uint64_t off_codes64 = off_bytes64 + dict_pay_padded;
        const uint64_t codes_bytes = static_cast<uint64_t>(sh.code_bytes) * n;
        if (off_codes64 + codes_bytes != inner_len) return false;

        const uint32_t off_bytes = static_cast<uint32_t>(off_bytes64);
        const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
        plan.header_bytes = off_codes;
        plan.data_bytes_end = inner_len;
        plan.valid_offset = 0u;
        plan.valid_bytes = 0u;
        plan.plane_count = static_cast<uint8_t>(sh.code_bytes);

        // Strictly preserve separate leading outer blocks for substream 0 (hdr + ends[])
        // and substream 1 (dict_payload) so ReadVarcharLengthsOnlyCpu skips 100% of dict_payload.
        AppendSplitRanges(0u, off_bytes, leading_max_blk_bytes, plan.leading_outer_ranges);
        if (off_codes > off_bytes) {
            AppendSplitRanges(off_bytes, off_codes, leading_max_blk_bytes,
                              plan.leading_outer_ranges);
        }

        if (sh.code_bytes == 1u) {
            plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
            plan.compressed_layout_kind =
                static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS);
            for (uint32_t s = 0u; s <= nsp; ++s) {
                const uint32_t r = std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
                plan.sp_inner_offsets[s] = off_codes + r;
            }
            for (uint32_t s = 0u; s < nsp; ++s) {
                plan.body_outer_ranges.push_back(
                    std::make_pair(plan.sp_inner_offsets[s],
                                   plan.sp_inner_offsets[s + 1u] - plan.sp_inner_offsets[s]));
            }
        } else {
            plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_PLANAR_INNER);
            plan.compressed_layout_kind =
                static_cast<uint8_t>(TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR);
            for (uint32_t p = 0u; p <= sh.code_bytes; ++p) {
                plan.sp_inner_offsets[p] = off_codes + p * n;
            }
            for (uint32_t p = 0u; p < sh.code_bytes; ++p) {
                const uint32_t p_base = off_codes + p * n;
                for (uint32_t s = 0u; s < nsp; ++s) {
                    const uint32_t r0 = s * static_cast<uint32_t>(rps);
                    const uint32_t r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
                    plan.body_outer_ranges.push_back(std::make_pair(p_base + r0, r1 - r0));
                }
            }
        }
        plan.uncompressed_splittable = true;
        plan.compressed_splittable = true;
        return true;
    }

    case TZDB_INNER_VARCHAR_RAW: {
        if (inner_len < sizeof(TzdbInnerVarcharRawHeader)) return false;
        TzdbInnerVarcharRawHeader hdr;
        std::memcpy(&hdr, inner, sizeof(hdr));
        if (hdr.num_rows != n) return false;
        const uint64_t off_table_bytes = (static_cast<uint64_t>(n) + 1ULL) * 4ULL;
        const uint64_t bytes_start64 = sizeof(hdr) + off_table_bytes;
        const uint64_t data_end64 = bytes_start64 + static_cast<uint64_t>(hdr.total_bytes);
        if (data_end64 > inner_len || !finalize_tail_check(static_cast<uint32_t>(data_end64))) {
            return false;
        }
        const uint32_t bytes_start = static_cast<uint32_t>(bytes_start64);
        const uint8_t *offs_ptr = inner + sizeof(hdr);
        const uint32_t off0 = tzdb_read_u32_le(offs_ptr);
        const uint32_t off_end = tzdb_read_u32_le(offs_ptr + static_cast<size_t>(n) * 4u);
        if (off0 != 0u || off_end != hdr.total_bytes) return false;

        plan.header_bytes = static_cast<uint32_t>(sizeof(hdr));
        plan.plane_count = 1u;
        plan.uncompressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT);
        plan.compressed_layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT);

        bool all_bytes_nonempty = true;
        uint32_t prev_off = 0u;
        for (uint32_t s = 0u; s <= nsp; ++s) {
            const uint32_t r = std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
            const uint32_t cur_off = tzdb_read_u32_le(offs_ptr + static_cast<size_t>(r) * 4u);
            if (cur_off < prev_off || cur_off > hdr.total_bytes) return false;
            if (s > 0u && cur_off == prev_off) {
                all_bytes_nonempty = false;
            }
            plan.sp_inner_offsets[s] = bytes_start + cur_off;
            prev_off = cur_off;
        }

        // Leading block 0: 16B TzdbInnerVarcharRawHeader
        plan.leading_outer_ranges.push_back(std::make_pair(0u, plan.header_bytes));
        // Blocks [first_sp_blk + s]: non-overlapping offsets[0..num_rows] slices:
        // sp_rows entries for s < num_subpages-1, sp_rows + 1 entries for final sub-page.
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps);
            const uint32_t r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
            const uint32_t ent_cnt = (s + 1u == nsp) ? ((r1 - r0) + 1u) : (r1 - r0);
            const uint32_t off_pos = static_cast<uint32_t>(sizeof(hdr)) + r0 * 4u;
            plan.body_outer_ranges.push_back(std::make_pair(off_pos, ent_cnt * 4u));
        }
        // Blocks [first_sp_blk + num_subpages + s]: exact string bytes slice for sub-page s.
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t b0 = plan.sp_inner_offsets[s];
            const uint32_t b1 = plan.sp_inner_offsets[s + 1u];
            plan.body_outer_ranges.push_back(std::make_pair(b0, b1 - b0));
        }

        plan.uncompressed_splittable = true;
        // Avoid 0-length outer blocks in TZMB so block-wise readers never encounter empty blocks.
        plan.compressed_splittable = all_bytes_nonempty;
        return true;
    }

    default:
        return false;
    }
}

void FillUncompressedEntryFromPlan(const TzdbInnerSubPagePlan &plan, uint8_t inner_codec,
                                   TzdbRgSubPageEntry &out) {
    std::memset(&out, 0, sizeof(out));
    out.header_bytes = plan.header_bytes;
    out.valid_offset = plan.valid_offset;
    out.valid_bytes = plan.valid_bytes;
    out.rows_per_sp = plan.rows_per_sp;
    out.num_subpages = plan.num_subpages;
    out.layout_kind = plan.uncompressed_layout_kind;
    out.aux_u32 = plan.aux_u32;
    out.reserved = 0u;

    uint32_t flags = plan.has_reset_points ? TZDB_SP_FLAG_HAS_RESET_POINTS : 0u;
    if (plan.uncompressed_layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER ||
        inner_codec == TZDB_INNER_BYTE_SPLIT || inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
        inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        flags |= (static_cast<uint32_t>(plan.plane_count) << 8u);
    }
    out.flags = flags;

    const uint32_t copy_cnt =
        (plan.uncompressed_layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER)
            ? std::min<uint32_t>(static_cast<uint32_t>(plan.plane_count) + 1u, 17u)
            : std::min<uint32_t>(static_cast<uint32_t>(plan.num_subpages) + 1u, 17u);
    for (uint32_t i = 0u; i < copy_cnt; ++i) {
        out.sp_offsets[i] = plan.sp_inner_offsets[i];
    }
}

bool CompressSingleOuterBlockCpu(uint8_t target_codec, const uint8_t *src_p, uint32_t rlen,
                                 bool allow_large_zstd, uint8_t *dst_p, size_t dst_cap,
                                 uint32_t &out_clen, uint8_t &out_codec) {
    out_clen = rlen;
    out_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    if (rlen < 64u) return false;

    if (target_codec == TENZZA_CODEC_ZSTD) {
        ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
        static const bool has_zstd_env = []() {
            const char *env = std::getenv("BENCH_TENZZA_ZSTD_LEVEL");
            return (env && env[0] != '\0');
        }();
        const int small_lvl = has_zstd_env ? GetTzdbZstdLevel() : 3;
        const int large_lvl = has_zstd_env ? GetTzdbZstdLevel() : 11;
        duckdb_zstd::ZSTD_CCtx *cctx =
            (allow_large_zstd && rlen > TZDB_MICROBLOCK_BYTES)
                ? tl.EnsureCCtx(large_lvl, 21)
                : tl.EnsureSmallCCtx(allow_large_zstd ? large_lvl : small_lvl);
        if (!cctx) return false;
        const size_t zrc = duckdb_zstd::ZSTD_compress2(cctx, dst_p, dst_cap, src_p, rlen);
        if (!duckdb_zstd::ZSTD_isError(zrc) && zrc + 8u < static_cast<size_t>(rlen)) {
            out_clen = static_cast<uint32_t>(zrc);
            out_codec = target_codec;
            return true;
        }
        return false;
    }

    if (target_codec == TENZZA_CODEC_LZ4_RAW) {
        const int lrc = duckdb_lz4::LZ4_compress_default(
            reinterpret_cast<const char *>(src_p), reinterpret_cast<char *>(dst_p),
            static_cast<int>(rlen), static_cast<int>(dst_cap));
        if (lrc > 0 && static_cast<uint32_t>(lrc) + 8u < rlen) {
            out_clen = static_cast<uint32_t>(lrc);
            out_codec = target_codec;
            return true;
        }
        return false;
    }

    if (target_codec == TENZZA_CODEC_RANS_32) {
        if (rlen <= TZDB_RANS32_HEADER_BYTES + 16u) return false;
        const uint32_t rrc = CompressRans32Cpu(src_p, rlen, dst_p,
                                               static_cast<uint32_t>(std::min<size_t>(
                                                   dst_cap, static_cast<size_t>(rlen))));
        if (rrc > 0u && rrc + 8u < rlen) {
            out_clen = rrc;
            out_codec = target_codec;
            return true;
        }
        return false;
    }

    if (target_codec == TENZZA_CODEC_LZ4_RANS) {
        if (rlen <= TZDB_RANS32_HEADER_BYTES + 16u) return false;
        const uint32_t lrc = CompressLz4RansCpu(src_p, rlen, dst_p,
                                                static_cast<uint32_t>(std::min<size_t>(
                                                    dst_cap, static_cast<size_t>(rlen))));
        if (lrc > 0u && lrc + 8u < rlen) {
            out_clen = lrc;
            out_codec = target_codec;
            return true;
        }
        return false;
    }

    return false;
}

bool CompressSubPageAlignedOuterFrameCpu(const uint8_t *inner, uint32_t inner_len,
                                         uint8_t target_codec, uint8_t inner_codec,
                                         const TzdbInnerSubPagePlan &plan,
                                         std::vector<uint8_t> &out_bytes,
                                         TzdbRgSubPageEntry &out_entry) {
    out_bytes.clear();
    if (!plan.compressed_splittable || target_codec == TENZZA_CODEC_NONE ||
        plan.leading_outer_ranges.empty() || plan.body_outer_ranges.empty()) {
        return false;
    }

    const uint32_t first_sp_blk = static_cast<uint32_t>(plan.leading_outer_ranges.size());
    std::vector<std::pair<uint32_t, uint32_t>> all_ranges;
    all_ranges.reserve(plan.leading_outer_ranges.size() + plan.body_outer_ranges.size() + 2u);
    all_ranges.insert(all_ranges.end(), plan.leading_outer_ranges.begin(),
                      plan.leading_outer_ranges.end());
    all_ranges.insert(all_ranges.end(), plan.body_outer_ranges.begin(),
                      plan.body_outer_ranges.end());

    const bool has_outer_val = (plan.valid_bytes > 0u);
    if (has_outer_val && plan.valid_offset > plan.data_bytes_end) {
        // Tiny 1..7-byte 8B alignment gap before validity bitmask kept outside sub-page blocks
        // so every sub-page block retains exact row data length and concatenating all blocks
        // reproduces the 100% byte-identical standard inner RG payload.
        all_ranges.push_back(
            std::make_pair(plan.data_bytes_end, plan.valid_offset - plan.data_bytes_end));
    }
    uint32_t val_blk_idx = 0u;
    if (has_outer_val) {
        val_blk_idx = static_cast<uint32_t>(all_ranges.size());
        all_ranges.push_back(std::make_pair(plan.valid_offset, plan.valid_bytes));
    }

    // Strict contiguity & non-empty verification before compressing.
    uint32_t cur_pos = 0u;
    uint32_t max_blk_uncomp = 0u;
    for (size_t i = 0u; i < all_ranges.size(); ++i) {
        const uint32_t off = all_ranges[i].first;
        const uint32_t len = all_ranges[i].second;
        if (off != cur_pos || len == 0u || len > inner_len - cur_pos) {
            return false;
        }
        cur_pos += len;
        if (len > max_blk_uncomp) max_blk_uncomp = len;
    }
    if (cur_pos != inner_len) return false;

    const uint32_t num_blocks = static_cast<uint32_t>(all_ranges.size());
    const uint64_t hdr_total64 =
        sizeof(TzdbOuterFrameHeader) + static_cast<uint64_t>(num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total64 >= inner_len) return false;
    const uint32_t hdr_total = static_cast<uint32_t>(hdr_total64);

    const bool allow_large_zstd =
        (target_codec == TENZZA_CODEC_ZSTD) && (inner_len >= 262144u);
    std::vector<TzdbOuterBlockDesc> bdescs(num_blocks);
    std::vector<uint8_t> payload;
    payload.reserve(inner_len);
    std::vector<uint8_t> scratch;
    bool any_compressed = false;

    for (uint32_t b = 0u; b < num_blocks; ++b) {
        const uint32_t off = all_ranges[b].first;
        const uint32_t rlen = all_ranges[b].second;
        const uint8_t *src_p = inner + off;

        size_t need_cap = static_cast<size_t>(rlen) + 64u;
        if (target_codec == TENZZA_CODEC_ZSTD) {
            need_cap = std::max<size_t>(need_cap, duckdb_zstd::ZSTD_compressBound(rlen));
        } else if (target_codec == TENZZA_CODEC_LZ4_RAW) {
            const int lb = duckdb_lz4::LZ4_compressBound(static_cast<int>(rlen));
            if (lb > 0) need_cap = std::max<size_t>(need_cap, static_cast<size_t>(lb));
        }
        if (scratch.size() < need_cap) {
            scratch.resize(need_cap);
        }

        uint32_t clen = rlen;
        uint8_t bcodec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        if (CompressSingleOuterBlockCpu(target_codec, src_p, rlen, allow_large_zstd,
                                        scratch.data(), scratch.size(), clen, bcodec)) {
            any_compressed = true;
        } else {
            clen = rlen;
            bcodec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
        }

        TzdbOuterBlockDesc &bd = bdescs[b];
        std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = static_cast<uint32_t>(payload.size());
        bd.compressed_bytes = clen;
        bd.uncompressed_bytes = rlen;
        bd.codec = bcodec;

        if (bcodec != TENZZA_CODEC_NONE) {
            payload.insert(payload.end(), scratch.data(), scratch.data() + clen);
        } else {
            payload.insert(payload.end(), src_p, src_p + rlen);
        }
    }

    const uint64_t framed_total = static_cast<uint64_t>(hdr_total) + payload.size();
    if (!any_compressed || framed_total >= inner_len || framed_total > 0xFFFFFFFFULL) {
        return false;
    }

    TzdbOuterFrameHeader fhdr;
    std::memset(&fhdr, 0, sizeof(fhdr));
    fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
    fhdr.num_blocks = num_blocks;
    fhdr.block_size = (max_blk_uncomp > 0u) ? max_blk_uncomp : TZDB_MICROBLOCK_BYTES;
    fhdr.uncompressed_bytes = inner_len;

    out_bytes.reserve(static_cast<size_t>(framed_total));
    const uint8_t *fh_p = reinterpret_cast<const uint8_t *>(&fhdr);
    const uint8_t *bd_p = reinterpret_cast<const uint8_t *>(bdescs.data());
    out_bytes.insert(out_bytes.end(), fh_p, fh_p + sizeof(fhdr));
    out_bytes.insert(out_bytes.end(), bd_p,
                     bd_p + static_cast<size_t>(num_blocks) * sizeof(TzdbOuterBlockDesc));
    out_bytes.insert(out_bytes.end(), payload.begin(), payload.end());

    // Populate exact compressed TzdbRgSubPageEntry.
    std::memset(&out_entry, 0, sizeof(out_entry));
    out_entry.rows_per_sp = plan.rows_per_sp;
    out_entry.num_subpages = plan.num_subpages;
    out_entry.layout_kind = plan.compressed_layout_kind;
    out_entry.aux_u32 = first_sp_blk;
    out_entry.header_bytes = hdr_total + bdescs[first_sp_blk].payload_offset;
    out_entry.reserved = 0u;

    uint32_t flags = (has_outer_val ? TZDB_SP_FLAG_OUTER_VAL_BLOCK : 0u) |
                     (plan.has_reset_points ? TZDB_SP_FLAG_HAS_RESET_POINTS : 0u);
    if (plan.compressed_layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR ||
        inner_codec == TZDB_INNER_BYTE_SPLIT || inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
        inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        flags |= (static_cast<uint32_t>(plan.plane_count) << 8u);
    }
    out_entry.flags = flags;

    if (has_outer_val) {
        out_entry.valid_offset = hdr_total + bdescs[val_blk_idx].payload_offset;
        out_entry.valid_bytes = bdescs[val_blk_idx].compressed_bytes;
    }

    if (plan.compressed_layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
        for (uint32_t s = 0u; s < plan.num_subpages; ++s) {
            out_entry.sp_offsets[s] = hdr_total + bdescs[first_sp_blk + s].payload_offset;
        }
        const TzdbOuterBlockDesc &last_bd = bdescs[first_sp_blk + plan.num_subpages - 1u];
        out_entry.sp_offsets[plan.num_subpages] =
            hdr_total + last_bd.payload_offset + last_bd.compressed_bytes;
    } else if (plan.compressed_layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
        const uint32_t planes = plan.plane_count;
        for (uint32_t p = 0u; p < planes && p < 16u; ++p) {
            out_entry.sp_offsets[p] =
                hdr_total + bdescs[first_sp_blk + p * plan.num_subpages].payload_offset;
        }
        const TzdbOuterBlockDesc &last_bd =
            bdescs[first_sp_blk + planes * plan.num_subpages - 1u];
        if (planes < 17u) {
            out_entry.sp_offsets[planes] =
                hdr_total + last_bd.payload_offset + last_bd.compressed_bytes;
        }
    } else if (plan.compressed_layout_kind == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
        // sp_offsets[0] = chunk-relative offset of first_sp_blk;
        // sp_offsets[1] = start of string-bytes blocks; sp_offsets[2] = end of string-bytes blocks.
        out_entry.sp_offsets[0] = hdr_total + bdescs[first_sp_blk].payload_offset;
        out_entry.sp_offsets[1] =
            hdr_total + bdescs[first_sp_blk + plan.num_subpages].payload_offset;
        const TzdbOuterBlockDesc &last_bd =
            bdescs[first_sp_blk + 2u * plan.num_subpages - 1u];
        out_entry.sp_offsets[2] = hdr_total + last_bd.payload_offset + last_bd.compressed_bytes;
    }

    return true;
}

} // namespace

bool TzdbDefaultEmitSubPageIndex() {
    const char *env = std::getenv("TENZZA_TZDB_EMIT_SUBPAGE_INDEX");
    if (!env || env[0] == '\0') {
        return true;
    }
    const std::string v = ToLowerAscii(TrimAscii(std::string(env)));
    if (v == "0" || v == "false" || v == "no" || v == "off") {
        return false;
    }
    return true;
}

bool ComputeTzdbSubPageGrid(uint32_t row_count, uint16_t &rows_per_sp_out,
                            uint8_t &num_subpages_out) {
    if (row_count <= TZDB_SUBPAGE_ROWS) {
        rows_per_sp_out = static_cast<uint16_t>(row_count);
        num_subpages_out = 1u;
        return false;
    }
    if (row_count <= TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS) {
        rows_per_sp_out = static_cast<uint16_t>(TZDB_SUBPAGE_ROWS);
        num_subpages_out =
            static_cast<uint8_t>((row_count + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);
        return true;
    }
    uint32_t rps = (row_count + TZDB_SUBPAGES_PER_RG - 1u) / TZDB_SUBPAGES_PER_RG;
    rps = (rps + 63u) & ~63u;
    if (rps > kMaxAlignedRowsPerSp) {
        rows_per_sp_out = static_cast<uint16_t>(std::min<uint32_t>(row_count, 65535u));
        num_subpages_out = 1u;
        return false;
    }
    rows_per_sp_out = static_cast<uint16_t>(rps);
    num_subpages_out = static_cast<uint8_t>((row_count + rps - 1u) / rps);
    return (num_subpages_out >= 2u && num_subpages_out <= TZDB_SUBPAGES_PER_RG);
}

void InitWholeRgSubPageEntry(uint32_t row_count, uint32_t compressed_bytes, uint8_t inner_codec,
                             TzdbRgSubPageEntry &out) {
    std::memset(&out, 0, sizeof(out));
    out.sp_offsets[0] = 0u;
    out.sp_offsets[1] = compressed_bytes;
    out.header_bytes = 0u;
    out.valid_offset = 0u;
    out.valid_bytes = 0u;
    out.rows_per_sp = static_cast<uint16_t>(std::min<uint32_t>(row_count, 65535u));
    out.num_subpages = 1u;
    out.layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG);
    out.flags = (inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                 inner_codec == TZDB_INNER_VARCHAR_REF_MASK)
                    ? TZDB_SP_FLAG_REF_COL
                    : 0u;
    out.aux_u32 = 0u;
    out.reserved = 0u;
}

void BuildTzdbSubPageEntryForUncompressedInner(const TzdbChunkDesc &desc, const uint8_t *inner,
                                               uint32_t inner_len,
                                               TzdbRgSubPageEntry &out_entry) {
    TzdbInnerSubPagePlan plan;
    if (inner_len >= kTzdbSubPageMinChunkBytes &&
        BuildInnerSubPagePlan(desc, inner, inner_len, TZDB_MICROBLOCK_BYTES, plan) &&
        plan.uncompressed_splittable) {
        FillUncompressedEntryFromPlan(plan, desc.inner_codec, out_entry);
        return;
    }
    InitWholeRgSubPageEntry(desc.row_count, inner_len, desc.inner_codec, out_entry);
}

void CompressOuterSubstreamsWithSubPagesCpu(const uint8_t *inner, uint32_t inner_len,
                                            const std::vector<uint32_t> &std_substream_ends,
                                            uint32_t outer_codec_pref,
                                            const TzdbChunkDesc &desc_template,
                                            bool emit_subpage_index,
                                            std::vector<uint8_t> &out_bytes,
                                            uint8_t &out_outer_codec,
                                            TzdbRgSubPageEntry *out_subpage) {
    CompressOuterSubstreamsCpu(inner, inner_len, std_substream_ends, outer_codec_pref, out_bytes,
                               out_outer_codec);
    if (!emit_subpage_index || !out_subpage) {
        if (out_subpage) {
            InitWholeRgSubPageEntry(desc_template.row_count,
                                    static_cast<uint32_t>(out_bytes.size()),
                                    desc_template.inner_codec, *out_subpage);
        }
        return;
    }

    if (out_outer_codec == TENZZA_CODEC_NONE) {
        BuildTzdbSubPageEntryForUncompressedInner(desc_template, inner, inner_len, *out_subpage);
        return;
    }

    const uint32_t std_bytes = static_cast<uint32_t>(out_bytes.size());
    if (std_bytes < kTzdbSubPageMinChunkBytes || desc_template.row_count <= TZDB_SUBPAGE_ROWS) {
        InitWholeRgSubPageEntry(desc_template.row_count, std_bytes, desc_template.inner_codec,
                                *out_subpage);
        return;
    }

    const uint32_t leading_max_blk =
        (out_outer_codec == TENZZA_CODEC_ZSTD && inner_len >= 262144u) ? kTzdbZstdLargeBlockBytes
                                                                       : TZDB_MICROBLOCK_BYTES;
    TzdbInnerSubPagePlan plan;
    if (!BuildInnerSubPagePlan(desc_template, inner, inner_len, leading_max_blk, plan) ||
        !plan.compressed_splittable) {
        InitWholeRgSubPageEntry(desc_template.row_count, std_bytes, desc_template.inner_codec,
                                *out_subpage);
        return;
    }

    std::vector<uint8_t> aligned_bytes;
    TzdbRgSubPageEntry aligned_entry;
    if (CompressSubPageAlignedOuterFrameCpu(inner, inner_len, out_outer_codec,
                                            desc_template.inner_codec, plan, aligned_bytes,
                                            aligned_entry)) {
        const uint64_t aligned_sz = static_cast<uint64_t>(aligned_bytes.size());
        const uint64_t std_sz = static_cast<uint64_t>(std_bytes);
        if (aligned_sz * 100ULL <= std_sz * kTzdbSubPageMaxInflationPct) {
            out_bytes.swap(aligned_bytes);
            *out_subpage = aligned_entry;
            return;
        }
    }

    InitWholeRgSubPageEntry(desc_template.row_count, std_bytes, desc_template.inner_codec,
                            *out_subpage);
}

void BuildOrReframeGpuEncodedChunkSubPage(uint32_t outer_codec_pref, bool emit_subpage_index,
                                          std::vector<uint8_t> &io_bytes, TzdbChunkDesc &io_desc,
                                          TzdbRgSubPageEntry &out_subpage) {
    (void)outer_codec_pref;
    if (!emit_subpage_index) {
        InitWholeRgSubPageEntry(io_desc.row_count, io_desc.compressed_bytes, io_desc.inner_codec,
                                out_subpage);
        return;
    }
    if (io_desc.outer_codec == TENZZA_CODEC_NONE) {
        BuildTzdbSubPageEntryForUncompressedInner(
            io_desc, io_bytes.empty() ? nullptr : io_bytes.data(),
            static_cast<uint32_t>(io_bytes.size()), out_subpage);
        return;
    }

    const uint32_t std_bytes = static_cast<uint32_t>(io_bytes.size());
    if (std_bytes < kTzdbSubPageMinChunkBytes || io_desc.row_count <= TZDB_SUBPAGE_ROWS ||
        io_desc.uncompressed_bytes < kTzdbSubPageMinChunkBytes) {
        InitWholeRgSubPageEntry(io_desc.row_count, std_bytes, io_desc.inner_codec, out_subpage);
        return;
    }
    if (io_desc.inner_codec == TZDB_INNER_CONSTANT || io_desc.inner_codec == TZDB_INNER_RLE ||
        io_desc.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
        io_desc.inner_codec == TZDB_INNER_ALP ||
        io_desc.inner_codec == TZDB_INNER_FIXED_128_DELTA ||
        io_desc.inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
        io_desc.inner_codec == TZDB_INNER_VARCHAR_REF_MASK ||
        io_desc.inner_codec == TZDB_INNER_VARCHAR_FSST) {
        InitWholeRgSubPageEntry(io_desc.row_count, std_bytes, io_desc.inner_codec, out_subpage);
        return;
    }

    std::vector<uint8_t> inner(io_desc.uncompressed_bytes);
    std::string derr;
    if (!DecompressTzdbOuterCpuSerial(io_desc.outer_codec, io_bytes.data(), std_bytes,
                                      inner.data(), io_desc.uncompressed_bytes, derr)) {
        InitWholeRgSubPageEntry(io_desc.row_count, std_bytes, io_desc.inner_codec, out_subpage);
        return;
    }

    const uint32_t leading_max_blk =
        (io_desc.outer_codec == TENZZA_CODEC_ZSTD && io_desc.uncompressed_bytes >= 262144u)
            ? kTzdbZstdLargeBlockBytes
            : TZDB_MICROBLOCK_BYTES;
    TzdbInnerSubPagePlan plan;
    if (!BuildInnerSubPagePlan(io_desc, inner.data(), io_desc.uncompressed_bytes, leading_max_blk,
                               plan) ||
        !plan.compressed_splittable) {
        InitWholeRgSubPageEntry(io_desc.row_count, std_bytes, io_desc.inner_codec, out_subpage);
        return;
    }

    std::vector<uint8_t> aligned_bytes;
    TzdbRgSubPageEntry aligned_entry;
    if (CompressSubPageAlignedOuterFrameCpu(inner.data(), io_desc.uncompressed_bytes,
                                            io_desc.outer_codec, io_desc.inner_codec, plan,
                                            aligned_bytes, aligned_entry)) {
        const uint64_t aligned_sz = static_cast<uint64_t>(aligned_bytes.size());
        const uint64_t std_sz = static_cast<uint64_t>(std_bytes);
        if (aligned_sz * 100ULL <= std_sz * kTzdbSubPageMaxInflationPct) {
            io_bytes.swap(aligned_bytes);
            io_desc.compressed_bytes = static_cast<uint32_t>(io_bytes.size());
            out_subpage = aligned_entry;
            return;
        }
    }

    InitWholeRgSubPageEntry(io_desc.row_count, std_bytes, io_desc.inner_codec, out_subpage);
}

bool SerializeColumnSubPageBlob(const std::vector<TzdbRgSubPageEntry> &rg_entries,
                                uint32_t meta_codec_pref, TzdbSubPageColDirEntry &out_dir,
                                std::vector<uint8_t> &out_blob, std::string &err) {
    std::memset(&out_dir, 0, sizeof(out_dir));
    out_blob.clear();
    const uint32_t num_rgs = static_cast<uint32_t>(rg_entries.size());
    out_dir.num_rgs = num_rgs;
    out_dir.outer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    if (num_rgs == 0u) {
        return true;
    }

    const uint64_t raw_bytes64 = static_cast<uint64_t>(num_rgs) * sizeof(TzdbRgSubPageEntry);
    if (raw_bytes64 > 0xFFFFFFFFULL) {
        err = "SerializeColumnSubPageBlob: column sub-page blob exceeds 32-bit size limit";
        return false;
    }
    const uint32_t raw_bytes = static_cast<uint32_t>(raw_bytes64);
    const uint8_t *raw_ptr = reinterpret_cast<const uint8_t *>(rg_entries.data());
    std::vector<uint32_t> sub_ends(1u, raw_bytes);
    uint8_t codec_used = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    CompressOuterSubstreamsCpu(raw_ptr, raw_bytes, sub_ends, meta_codec_pref, out_blob, codec_used);
    if (out_blob.size() > 0xFFFFFFFFULL) {
        err = "SerializeColumnSubPageBlob: compressed sub-page blob exceeds 32-bit size limit";
        return false;
    }
    out_dir.subpages_compressed_bytes = static_cast<uint32_t>(out_blob.size());
    out_dir.subpages_uncompressed_bytes = raw_bytes;
    out_dir.outer_codec = codec_used;
    out_dir.subpage_flags = 0u;
    return true;
}

bool ValidateTzdbSubPageEntryBasic(const TzdbRgSubPageEntry &entry, std::string &err) {
    if (entry.reserved != 0u) {
        err = "tzdb sub-page entry has non-zero reserved field";
        return false;
    }
    if ((entry.flags & ~0x0000FF07u) != 0u) {
        err = "tzdb sub-page entry has unknown flags bits";
        return false;
    }
    if (static_cast<uint64_t>(entry.valid_offset) + static_cast<uint64_t>(entry.valid_bytes) >
        0xFFFFFFFFULL) {
        err = "tzdb sub-page entry validity range overflows 32 bits";
        return false;
    }
    if (entry.layout_kind > static_cast<uint8_t>(TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT)) {
        err = "tzdb sub-page entry has unknown layout_kind " + std::to_string(entry.layout_kind);
        return false;
    }
    if (entry.num_subpages == 0u || entry.num_subpages > TZDB_SUBPAGES_PER_RG) {
        err = "tzdb sub-page entry has invalid num_subpages " + std::to_string(entry.num_subpages);
        return false;
    }

    if (entry.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG) {
        if (entry.num_subpages != 1u) {
            err = "tzdb WHOLE_RG sub-page entry must have num_subpages == 1";
            return false;
        }
        if (entry.sp_offsets[1] < entry.sp_offsets[0]) {
            err = "tzdb WHOLE_RG sub-page entry has non-monotonic sp_offsets";
            return false;
        }
        return true;
    }

    if (entry.num_subpages < 2u || entry.rows_per_sp < 64u || (entry.rows_per_sp & 63u) != 0u) {
        err = "tzdb multi-sub-page entry requires num_subpages >= 2 and 64-row-aligned rows_per_sp";
        return false;
    }

    switch (static_cast<TzdbSubPageLayoutKind>(entry.layout_kind)) {
    case TZDB_SP_LAYOUT_CONTIGUOUS_INNER:
        for (uint32_t s = 0u; s < entry.num_subpages; ++s) {
            if (entry.sp_offsets[s + 1u] < entry.sp_offsets[s]) {
                err = "tzdb CONTIGUOUS_INNER entry has non-monotonic sp_offsets";
                return false;
            }
        }
        break;
    case TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS:
        if (entry.aux_u32 < 1u) {
            err = "tzdb ALIGNED_OUTER_BLOCKS entry requires aux_u32 (first_sp_blk) >= 1";
            return false;
        }
        for (uint32_t s = 0u; s < entry.num_subpages; ++s) {
            if (entry.sp_offsets[s + 1u] < entry.sp_offsets[s]) {
                err = "tzdb ALIGNED_OUTER_BLOCKS entry has non-monotonic sp_offsets";
                return false;
            }
        }
        break;
    case TZDB_SP_LAYOUT_PLANAR_INNER:
    case TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR: {
        const uint32_t planes = (entry.flags >> 8u) & 0xFFu;
        if (planes < 2u || planes > 16u) {
            err = "tzdb planar sub-page entry has invalid plane_count " + std::to_string(planes);
            return false;
        }
        if (entry.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR && entry.aux_u32 < 1u) {
            err = "tzdb ALIGNED_OUTER_PLANAR entry requires aux_u32 (first_sp_blk) >= 1";
            return false;
        }
        for (uint32_t p = 0u; p < planes; ++p) {
            if (entry.sp_offsets[p + 1u] < entry.sp_offsets[p]) {
                err = "tzdb planar sub-page entry has non-monotonic sp_offsets";
                return false;
            }
        }
        break;
    }
    case TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT: {
        const uint32_t span_cnt = (entry.aux_u32 > 0u) ? 2u : static_cast<uint32_t>(entry.num_subpages);
        for (uint32_t i = 0u; i < span_cnt; ++i) {
            if (entry.sp_offsets[i + 1u] < entry.sp_offsets[i]) {
                err = "tzdb VARCHAR_RAW_SPLIT entry has non-monotonic sp_offsets";
                return false;
            }
        }
        break;
    }
    default:
        return false;
    }
    return true;
}

bool ValidateTzdbSubPageEntryForChunk(const TzdbChunkDesc &cd, const TzdbRgSubPageEntry &entry,
                                      std::string &err) {
    if (!ValidateTzdbSubPageEntryBasic(entry, err)) {
        return false;
    }
    if (entry.header_bytes > cd.compressed_bytes) {
        err = "tzdb sub-page entry header_bytes exceeds chunk compressed_bytes";
        return false;
    }
    if (static_cast<uint64_t>(entry.valid_offset) + static_cast<uint64_t>(entry.valid_bytes) >
        static_cast<uint64_t>(cd.compressed_bytes)) {
        err = "tzdb sub-page entry validity span exceeds chunk compressed_bytes";
        return false;
    }
    if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) {
        if (entry.layout_kind != TZDB_SP_LAYOUT_WHOLE_RG || entry.num_subpages != 1u) {
            err = "tzdb empty or ALL_NULL chunk must use WHOLE_RG layout with num_subpages == 1";
            return false;
        }
    }

    const bool is_uncomp = (cd.outer_codec == TENZZA_CODEC_NONE);
    switch (static_cast<TzdbSubPageLayoutKind>(entry.layout_kind)) {
    case TZDB_SP_LAYOUT_WHOLE_RG:
        if (entry.sp_offsets[1] > cd.compressed_bytes) {
            err = "tzdb WHOLE_RG sp_offsets[1] exceeds chunk compressed_bytes";
            return false;
        }
        break;
    case TZDB_SP_LAYOUT_CONTIGUOUS_INNER:
        if (!is_uncomp || (entry.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u) {
            err = "tzdb CONTIGUOUS_INNER requires outer_codec == NONE and outer_val_block == 0";
            return false;
        }
        if (entry.sp_offsets[entry.num_subpages] > cd.compressed_bytes) {
            err = "tzdb CONTIGUOUS_INNER final sp_offset exceeds chunk compressed_bytes";
            return false;
        }
        break;
    case TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS:
        if (is_uncomp) {
            err = "tzdb ALIGNED_OUTER_BLOCKS requires compressed outer_codec";
            return false;
        }
        if (entry.sp_offsets[entry.num_subpages] > cd.compressed_bytes) {
            err = "tzdb ALIGNED_OUTER_BLOCKS final sp_offset exceeds chunk compressed_bytes";
            return false;
        }
        break;
    case TZDB_SP_LAYOUT_PLANAR_INNER: {
        const uint32_t planes = (entry.flags >> 8u) & 0xFFu;
        if (!is_uncomp || (entry.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u) {
            err = "tzdb PLANAR_INNER requires outer_codec == NONE and outer_val_block == 0";
            return false;
        }
        if (entry.sp_offsets[planes] > cd.compressed_bytes) {
            err = "tzdb PLANAR_INNER final plane offset exceeds chunk compressed_bytes";
            return false;
        }
        break;
    }
    case TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR: {
        const uint32_t planes = (entry.flags >> 8u) & 0xFFu;
        if (is_uncomp) {
            err = "tzdb ALIGNED_OUTER_PLANAR requires compressed outer_codec";
            return false;
        }
        if (entry.sp_offsets[planes] > cd.compressed_bytes) {
            err = "tzdb ALIGNED_OUTER_PLANAR final plane offset exceeds chunk compressed_bytes";
            return false;
        }
        break;
    }
    case TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT:
        if (is_uncomp) {
            if (entry.aux_u32 != 0u || (entry.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK) != 0u) {
                err = "tzdb uncompressed VARCHAR_RAW_SPLIT requires aux_u32 == 0 and outer_val_block == 0";
                return false;
            }
            if (entry.sp_offsets[entry.num_subpages] > cd.compressed_bytes) {
                err = "tzdb uncompressed VARCHAR_RAW_SPLIT final sp_offset exceeds compressed_bytes";
                return false;
            }
        } else {
            if (entry.aux_u32 < 1u) {
                err = "tzdb compressed VARCHAR_RAW_SPLIT requires aux_u32 >= 1";
                return false;
            }
            if (entry.sp_offsets[2] > cd.compressed_bytes) {
                err = "tzdb compressed VARCHAR_RAW_SPLIT sp_offsets[2] exceeds compressed_bytes";
                return false;
            }
        }
        break;
    default:
        err = "tzdb sub-page entry has unknown layout_kind";
        return false;
    }
    return true;
}

bool ResolveLegacyTzdbSubPageEntry(const TzdbTableHandle &handle, uint32_t col_idx, uint32_t rg_idx,
                                   TzdbRgSubPageEntry &out_entry, std::string &err) {
    if (col_idx >= handle.num_cols() || rg_idx >= handle.rg_count()) {
        err = "ResolveLegacyTzdbSubPageEntry: (col_idx, rg_idx) out of range";
        return false;
    }
    const TzdbChunkDesc *cd_ptr = nullptr;
    try {
        cd_ptr = &handle.chunk(col_idx, rg_idx);
    } catch (const std::exception &ex) {
        err = ex.what();
        return false;
    }
    const TzdbChunkDesc &cd = *cd_ptr;
    const TzdbColSchema &sc = handle.col_schema(col_idx);

    if (cd.outer_codec != TENZZA_CODEC_NONE || cd.row_count <= TZDB_SUBPAGE_ROWS ||
        cd.compressed_bytes < kTzdbSubPageMinChunkBytes ||
        cd.validity_mode == TZDB_VAL_ALL_NULL) {
        InitWholeRgSubPageEntry(cd.row_count, cd.compressed_bytes, cd.inner_codec, out_entry);
        return true;
    }

    uint16_t rps = 0u;
    uint8_t nsp = 1u;
    if (!ComputeTzdbSubPageGrid(cd.row_count, rps, nsp)) {
        InitWholeRgSubPageEntry(cd.row_count, cd.compressed_bytes, cd.inner_codec, out_entry);
        return true;
    }

    const uint32_t n = cd.row_count;
    const bool need_vbits = (cd.validity_mode == TZDB_VAL_BITMASK);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;

    // 1. Legacy RAW_FIXED: pure O(1) zero-I/O exact span + nullable dual-span computation.
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED) {
        const uint32_t eb = sc.type_width;
        if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) {
            InitWholeRgSubPageEntry(n, cd.compressed_bytes, cd.inner_codec, out_entry);
            return true;
        }
        const uint64_t data_end64 =
            sizeof(TzdbInnerRawFixedHeader) + static_cast<uint64_t>(n) * eb;
        const uint64_t val_off64 = need_vbits ? tzdb_align_up_u64(data_end64, 8u) : 0ULL;
        const uint64_t expected_total = need_vbits ? (val_off64 + vbytes) : data_end64;
        if (expected_total > cd.compressed_bytes) {
            InitWholeRgSubPageEntry(n, cd.compressed_bytes, cd.inner_codec, out_entry);
            return true;
        }
        std::memset(&out_entry, 0, sizeof(out_entry));
        out_entry.header_bytes = static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader));
        out_entry.valid_offset = static_cast<uint32_t>(val_off64);
        out_entry.valid_bytes = vbytes;
        out_entry.rows_per_sp = rps;
        out_entry.num_subpages = nsp;
        out_entry.layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
        out_entry.aux_u32 = eb;
        for (uint32_t s = 0u; s <= nsp; ++s) {
            const uint32_t r = std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
            out_entry.sp_offsets[s] = static_cast<uint32_t>(
                sizeof(TzdbInnerRawFixedHeader) + static_cast<uint64_t>(r) * eb);
        }
        return true;
    }

    // 2. Legacy FOR_BP: 24-byte header probe yields exact bit_width for surgical sub-page slicing.
    if (cd.inner_codec == TZDB_INNER_FOR_BP && handle.fd_buffered() >= 0 &&
        cd.compressed_bytes >= sizeof(TzdbInnerForBpHeader)) {
        TzdbInnerForBpHeader hdr;
        std::string perr;
        if (PreadAll(handle.fd_buffered(), &hdr, sizeof(hdr), cd.file_offset, perr) &&
            hdr.num_rows == n && hdr.elem_bytes == sc.type_width && hdr.bit_width >= 1u &&
            hdr.bit_width <= 64u) {
            const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, hdr.bit_width);
            const uint64_t data_end64 = sizeof(hdr) + static_cast<uint64_t>(pbytes);
            const uint64_t val_off64 = need_vbits ? tzdb_align_up_u64(data_end64, 8u) : 0ULL;
            const uint64_t expected_total = need_vbits ? (val_off64 + vbytes) : data_end64;
            if (expected_total <= cd.compressed_bytes) {
                std::memset(&out_entry, 0, sizeof(out_entry));
                out_entry.header_bytes = static_cast<uint32_t>(sizeof(hdr));
                out_entry.valid_offset = static_cast<uint32_t>(val_off64);
                out_entry.valid_bytes = vbytes;
                out_entry.rows_per_sp = rps;
                out_entry.num_subpages = nsp;
                out_entry.layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
                out_entry.aux_u32 = hdr.bit_width;
                for (uint32_t s = 0u; s < nsp; ++s) {
                    const uint64_t bit_off =
                        static_cast<uint64_t>(s) * static_cast<uint64_t>(rps) * hdr.bit_width;
                    out_entry.sp_offsets[s] = static_cast<uint32_t>(sizeof(hdr) + (bit_off >> 3u));
                }
                out_entry.sp_offsets[nsp] = static_cast<uint32_t>(data_end64);
                return true;
            }
        }
    }

    // 3. Legacy non-zigzag BYTE_SPLIT: 32-byte header probe yields planar or contiguous spans.
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT && handle.fd_buffered() >= 0 &&
        cd.compressed_bytes >= sizeof(TzdbInnerByteSplitHeader)) {
        TzdbInnerByteSplitHeader hdr;
        std::string perr;
        if (PreadAll(handle.fd_buffered(), &hdr, sizeof(hdr), cd.file_offset, perr) &&
            (hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u && hdr.num_rows == n &&
            hdr.elem_bytes == sc.type_width && hdr.active_bytes >= 1u &&
            hdr.active_bytes <= hdr.elem_bytes && hdr.active_bytes <= 16u) {
            const uint32_t planes_start = static_cast<uint32_t>(sizeof(hdr));
            const uint64_t data_end64 =
                planes_start + static_cast<uint64_t>(hdr.active_bytes) * n;
            const uint64_t val_off64 = need_vbits ? tzdb_align_up_u64(data_end64, 8u) : 0ULL;
            const uint64_t expected_total = need_vbits ? (val_off64 + vbytes) : data_end64;
            if (expected_total <= cd.compressed_bytes) {
                std::memset(&out_entry, 0, sizeof(out_entry));
                out_entry.header_bytes = planes_start;
                out_entry.valid_offset = static_cast<uint32_t>(val_off64);
                out_entry.valid_bytes = vbytes;
                out_entry.rows_per_sp = rps;
                out_entry.num_subpages = nsp;
                out_entry.flags = (static_cast<uint32_t>(hdr.active_bytes) << 8u);
                if (hdr.active_bytes == 1u) {
                    out_entry.layout_kind =
                        static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
                    for (uint32_t s = 0u; s <= nsp; ++s) {
                        const uint32_t r = std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
                        out_entry.sp_offsets[s] = planes_start + r;
                    }
                } else {
                    out_entry.layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_PLANAR_INNER);
                    for (uint32_t p = 0u; p <= hdr.active_bytes; ++p) {
                        out_entry.sp_offsets[p] = planes_start + p * n;
                    }
                }
                return true;
            }
        }
    }

    // 4. Legacy DICT_BYTE_SPLIT: 32-byte header probe yields planar or contiguous code spans.
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT && handle.fd_buffered() >= 0 &&
        cd.compressed_bytes >= sizeof(TzdbInnerDictBsHeader)) {
        TzdbInnerDictBsHeader hdr;
        std::string perr;
        if (PreadAll(handle.fd_buffered(), &hdr, sizeof(hdr), cd.file_offset, perr) &&
            hdr.num_rows == n && hdr.elem_bytes == sc.type_width && hdr.num_dict > 0u &&
            (hdr.code_bytes == 1u || hdr.code_bytes == 2u) &&
            hdr.num_dict <= (hdr.code_bytes == 1u ? 256u : 65536u)) {
            const uint64_t dict_padded64 = tzdb_align_up_u64(
                static_cast<uint64_t>(hdr.num_dict) * static_cast<uint64_t>(hdr.elem_bytes), 8u);
            const uint64_t codes_start64 = static_cast<uint64_t>(sizeof(hdr)) + dict_padded64;
            const uint64_t code_total64 =
                static_cast<uint64_t>(hdr.code_bytes) * static_cast<uint64_t>(n);
            if (codes_start64 <= cd.compressed_bytes &&
                code_total64 <= cd.compressed_bytes - codes_start64) {
                const uint64_t data_end64 = codes_start64 + code_total64;
                const uint64_t val_off64 = need_vbits ? tzdb_align_up_u64(data_end64, 8u) : 0ULL;
                const uint64_t expected_total = need_vbits ? (val_off64 + vbytes) : data_end64;
                if (expected_total <= cd.compressed_bytes) {
                    const uint32_t codes_start = static_cast<uint32_t>(codes_start64);
                    std::memset(&out_entry, 0, sizeof(out_entry));
                    out_entry.header_bytes = codes_start;
                    out_entry.valid_offset = static_cast<uint32_t>(val_off64);
                    out_entry.valid_bytes = vbytes;
                    out_entry.rows_per_sp = rps;
                    out_entry.num_subpages = nsp;
                    out_entry.flags = (static_cast<uint32_t>(hdr.code_bytes) << 8u);
                    if (hdr.code_bytes == 1u) {
                        out_entry.layout_kind =
                            static_cast<uint8_t>(TZDB_SP_LAYOUT_CONTIGUOUS_INNER);
                        for (uint32_t s = 0u; s <= nsp; ++s) {
                            const uint32_t r =
                                std::min<uint32_t>(n, s * static_cast<uint32_t>(rps));
                            out_entry.sp_offsets[s] = codes_start + r;
                        }
                    } else {
                        out_entry.layout_kind = static_cast<uint8_t>(TZDB_SP_LAYOUT_PLANAR_INNER);
                        for (uint32_t p = 0u; p <= hdr.code_bytes; ++p) {
                            out_entry.sp_offsets[p] = codes_start + p * n;
                        }
                    }
                    return true;
                }
            }
        }
    }

    // 5. All other legacy chunks: clean WHOLE_RG fallback.
    InitWholeRgSubPageEntry(n, cd.compressed_bytes, cd.inner_codec, out_entry);
    return true;
}

bool BuildTzdbGpuSchedColChunkMetas(const TzdbTableHandle &handle,
                                    const std::vector<uint32_t> &col_indices,
                                    bool prefer_direct_fd,
                                    std::vector<TenzzaGpuSchedColChunkMeta> &out_metas,
                                    std::string &err) {
    out_metas.clear();
    const uint32_t num_rgs = handle.rg_count();
    const size_t num_cols = col_indices.size();
    if (num_cols == 0u || num_rgs == 0u) {
        return true;
    }

    const int32_t fd = static_cast<int32_t>(handle.fd(prefer_direct_fd));
    if (fd < 0) {
        err = "BuildTzdbGpuSchedColChunkMetas: TzdbTableHandle has no valid open fd";
        return false;
    }

    out_metas.resize(num_cols * static_cast<size_t>(num_rgs));
    for (size_t cslot = 0u; cslot < num_cols; ++cslot) {
        const uint32_t cidx = col_indices[cslot];
        if (cidx >= handle.num_cols()) {
            err = "BuildTzdbGpuSchedColChunkMetas: column index " + std::to_string(cidx) +
                  " out of range";
            out_metas.clear();
            return false;
        }
        const TzdbColSchema &sc = handle.col_schema(cidx);
        const uint8_t is_signed = IsTzdbFixedSigned(sc.logical_type) ? 1u : 0u;
        const uint8_t is_floating = IsTzdbFixedFloating(sc.logical_type) ? 1u : 0u;
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const TzdbChunkDesc *cd_ptr = nullptr;
            try {
                cd_ptr = &handle.chunk(cidx, rg);
            } catch (const std::exception &ex) {
                err = ex.what();
                out_metas.clear();
                return false;
            }
            const TzdbChunkDesc &cd = *cd_ptr;
            TenzzaGpuSchedColChunkMeta &m = out_metas[cslot * static_cast<size_t>(num_rgs) + rg];
            std::memset(&m, 0, sizeof(m));
            m.fd = fd;
            m.compressed_bytes = cd.compressed_bytes;
            m.file_offset = cd.file_offset;
            m.row_start = cd.row_start;
            m.uncompressed_bytes = cd.uncompressed_bytes;
            m.row_count = cd.row_count;
            m.min_i64 = cd.zone_map.min_i64;
            m.max_i64 = cd.zone_map.max_i64;
            m.min_f64 = cd.zone_map.min_f64;
            m.max_f64 = cd.zone_map.max_f64;
            m.null_count = cd.zone_map.null_count;
            m.inner_codec = cd.inner_codec;
            m.outer_codec = cd.outer_codec;
            m.validity_mode = cd.validity_mode;
            m.elem_bytes = sc.type_width;
            m.is_signed = is_signed;
            m.is_floating = is_floating;
            m.has_zone_map = cd.zone_map.has_min_max;
            m._pad = 0u;
            if (!handle.ResolveSubPageEntry(cidx, rg, m.subpage_entry, err) ||
                !ValidateTzdbSubPageEntryForChunk(cd, m.subpage_entry, err)) {
                out_metas.clear();
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// Sub-Page v2 Reset Points, TZDB_SEC_SUBPAGE_STATS Builders & CPU Decoders
// ============================================================================

namespace {

inline bool SpBitValid(const uint8_t *vbits, uint32_t row) {
    if (!vbits) return true;
    const uint64_t w = tzdb_read_u64_le(vbits + static_cast<size_t>(row >> 6u) * 8u);
    return ((w >> (row & 63u)) & 1ULL) != 0ULL;
}

inline uint64_t SpLoadElemU64(const uint8_t *p, uint32_t eb) {
    if (eb == 1u) return static_cast<uint64_t>(p[0]);
    if (eb == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        return static_cast<uint64_t>(v);
    }
    if (eb == 4u) return static_cast<uint64_t>(tzdb_read_u32_le(p));
    return tzdb_read_u64_le(p);
}

inline int64_t SpSignExt(uint64_t raw, uint32_t eb, bool is_signed) {
    if (eb == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFULL))
                         : static_cast<int64_t>(raw & 0xFFULL);
    }
    if (eb == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFULL);
    }
    if (eb == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw & 0xFFFFFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFFFFFULL);
    }
    return static_cast<int64_t>(raw);
}

struct SpStatsAccum {
    bool is_floating, is_unsigned, is_varchar, has_val, has_nan, overflow_i64;
    uint32_t rows, nulls;
    int64_t min_i64, max_i64;
    uint64_t min_u64, max_u64;
    double min_f64, max_f64;

    void Reset(bool flt, bool uns, bool vc) {
        is_floating = flt; is_unsigned = uns; is_varchar = vc;
        has_val = has_nan = overflow_i64 = false;
        rows = nulls = 0u;
        min_i64 = std::numeric_limits<int64_t>::max();
        max_i64 = std::numeric_limits<int64_t>::min();
        min_u64 = std::numeric_limits<uint64_t>::max();
        max_u64 = 0ULL;
        min_f64 = max_f64 = 0.0;
    }
    void AddNull() { ++rows; ++nulls; }
    void AddFixed(uint64_t raw, uint32_t eb) {
        ++rows;
        if (is_floating) {
            double dv = 0.0;
            if (eb == 4u) {
                const uint32_t b32 = static_cast<uint32_t>(raw);
                float fv = 0.0f; std::memcpy(&fv, &b32, 4u); dv = static_cast<double>(fv);
            } else {
                std::memcpy(&dv, &raw, 8u);
            }
            if (std::isnan(dv)) { has_nan = true; return; }
            if (!has_val) { min_f64 = max_f64 = dv; has_val = true; return; }
            if (dv < min_f64 || (dv == 0.0 && min_f64 == 0.0 && std::signbit(dv) && !std::signbit(min_f64))) min_f64 = dv;
            if (dv > max_f64 || (dv == 0.0 && max_f64 == 0.0 && !std::signbit(dv) && std::signbit(max_f64))) max_f64 = dv;
            return;
        }
        if (is_unsigned) {
            const uint64_t uv = static_cast<uint64_t>(SpSignExt(raw, eb, false));
            if (!has_val) { min_u64 = max_u64 = uv; has_val = true; }
            else { if (uv < min_u64) min_u64 = uv; if (uv > max_u64) max_u64 = uv; }
        } else {
            const int64_t sv = SpSignExt(raw, eb, true);
            if (!has_val) { min_i64 = max_i64 = sv; has_val = true; }
            else { if (sv < min_i64) min_i64 = sv; if (sv > max_i64) max_i64 = sv; }
        }
    }
    void AddHugeint(const uint8_t *p16) {
        ++rows;
        uint64_t lo = 0ULL; int64_t hi = 0;
        std::memcpy(&lo, p16, 8u); std::memcpy(&hi, p16 + 8u, 8u);
        if (hi != ((static_cast<int64_t>(lo) < 0) ? -1LL : 0LL)) { overflow_i64 = true; return; }
        const int64_t sv = static_cast<int64_t>(lo);
        if (!has_val) { min_i64 = max_i64 = sv; has_val = true; }
        else { if (sv < min_i64) min_i64 = sv; if (sv > max_i64) max_i64 = sv; }
    }
    void AddPrefix8(uint64_t p8) {
        ++rows;
        if (!has_val) { min_u64 = max_u64 = p8; has_val = true; }
        else { if (p8 < min_u64) min_u64 = p8; if (p8 > max_u64) max_u64 = p8; }
    }
    void Finalize(TzdbSubPageStatsEntry &out) const {
        std::memset(&out, 0, sizeof(out));
        out.null_count = nulls;
        if (rows == 0u) return;
        if (nulls == rows) { out.flags = TZDB_SPS_FLAG_ALL_NULL; return; }
        uint32_t fl = (nulls == 0u) ? TZDB_SPS_FLAG_ALL_VALID : 0u;
        if (is_varchar) {
            fl |= TZDB_SPS_FLAG_VARCHAR_PREFIX8;
            if (has_val) { fl |= TZDB_SPS_FLAG_HAS_MIN_MAX; std::memcpy(&out.min_val, &min_u64, 8u); std::memcpy(&out.max_val, &max_u64, 8u); }
        } else if (is_floating) {
            fl |= TZDB_SPS_FLAG_IS_FLOATING | (has_nan ? TZDB_SPS_FLAG_HAS_NAN : 0u);
            if (has_val) { fl |= TZDB_SPS_FLAG_HAS_MIN_MAX; std::memcpy(&out.min_val, &min_f64, 8u); std::memcpy(&out.max_val, &max_f64, 8u); }
        } else if (is_unsigned) {
            fl |= TZDB_SPS_FLAG_IS_UNSIGNED;
            if (has_val) { fl |= TZDB_SPS_FLAG_HAS_MIN_MAX; std::memcpy(&out.min_val, &min_u64, 8u); std::memcpy(&out.max_val, &max_u64, 8u); }
        } else if (has_val && !overflow_i64) {
            fl |= TZDB_SPS_FLAG_HAS_MIN_MAX; out.min_val = min_i64; out.max_val = max_i64;
        }
        out.flags = fl;
    }
};

void FillStatsFromRgZoneMap(const TzdbChunkDesc &cd, uint32_t sp_rows,
                            const uint8_t *rg_vbits, uint32_t r0,
                            TzdbSubPageStatsEntry &out) {
    std::memset(&out, 0, sizeof(out));
    if (sp_rows == 0u) return;
    const bool is_vc = (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
                        cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                        cd.inner_codec == TZDB_INNER_VARCHAR_RAW ||
                        cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
                        cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK ||
                        cd.inner_codec == TZDB_INNER_VARCHAR_FSST);
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out.null_count = sp_rows;
        out.flags = TZDB_SPS_FLAG_ALL_NULL;
        return;
    }
    uint32_t nulls = 0u;
    bool allow_all_valid_flag = true;
    if (rg_vbits != nullptr) {
        for (uint32_t r = 0u; r < sp_rows; ++r) {
            if (!SpBitValid(rg_vbits, r0 + r)) ++nulls;
        }
    } else if (cd.validity_mode != TZDB_VAL_ALL_VALID) {
        if (cd.zone_map.null_count >= cd.row_count) {
            out.null_count = sp_rows;
            out.flags = TZDB_SPS_FLAG_ALL_NULL;
            return;
        }
        if (cd.zone_map.null_count > 0ULL) {
            if (cd.row_count == sp_rows) {
                nulls = static_cast<uint32_t>(cd.zone_map.null_count);
            } else if (sp_rows <= 1u) {
                // Unknown per-SP null distribution on 1-row partial tail: fail open (flags=0, null_count=0).
                return;
            } else {
                // Partial-NULL multi-SP RG with unknown per-SP null distribution:
                // 0 < null_count < sp_rows prevents false ALL_NULL / ALL_VALID / NE / IS_NULL pruning
                // while retaining sound RG-wide min/max bounds.
                nulls = 1u;
                allow_all_valid_flag = false;
            }
        }
    }
    out.null_count = nulls;
    if (nulls == sp_rows) {
        out.flags = TZDB_SPS_FLAG_ALL_NULL;
        return;
    }
    uint32_t fl = (allow_all_valid_flag && nulls == 0u) ? TZDB_SPS_FLAG_ALL_VALID : 0u;
    if (is_vc) {
        fl |= TZDB_SPS_FLAG_VARCHAR_PREFIX8;
        if (cd.zone_map.has_min_max) {
            fl |= TZDB_SPS_FLAG_HAS_MIN_MAX;
            std::memcpy(&out.min_val, &cd.zone_map.min_str8, 8u);
            std::memcpy(&out.max_val, &cd.zone_map.max_str8, 8u);
        }
    } else if (cd.zone_map.is_floating) {
        fl |= TZDB_SPS_FLAG_IS_FLOATING | TZDB_SPS_FLAG_HAS_NAN; // Conservative NaN flag
        if (cd.zone_map.has_min_max) {
            fl |= TZDB_SPS_FLAG_HAS_MIN_MAX;
            std::memcpy(&out.min_val, &cd.zone_map.min_f64, 8u);
            std::memcpy(&out.max_val, &cd.zone_map.max_f64, 8u);
        }
    } else if (cd.zone_map.is_unsigned) {
        fl |= TZDB_SPS_FLAG_IS_UNSIGNED;
        if (cd.zone_map.has_min_max) {
            fl |= TZDB_SPS_FLAG_HAS_MIN_MAX;
            out.min_val = cd.zone_map.min_i64;
            out.max_val = cd.zone_map.max_i64;
        }
    } else if (cd.zone_map.has_min_max) {
        fl |= TZDB_SPS_FLAG_HAS_MIN_MAX;
        out.min_val = cd.zone_map.min_i64;
        out.max_val = cd.zone_map.max_i64;
    }
    out.flags = fl;
}

void BuildFcDictPrefix8Table(const uint8_t *ro_bytes, const uint8_t *fc_stream,
                             uint32_t fc_stream_bytes, uint32_t dict_entries,
                             uint32_t restart_interval, std::vector<uint64_t> &out_p8) {
    out_p8.assign(dict_entries, 0ULL);
    if (dict_entries == 0u || restart_interval == 0u) return;
    const uint32_t ng = (dict_entries + restart_interval - 1u) / restart_interval;
    uint8_t pbuf[256];
    for (uint32_t g = 0u; g < ng; ++g) {
        uint32_t fpos = tzdb_read_u32_le(ro_bytes + static_cast<size_t>(g) * 4u);
        uint32_t prev_len = 0u;
        const uint32_t e_end = std::min<uint32_t>(dict_entries, (g + 1u) * restart_interval);
        for (uint32_t e = g * restart_interval; e < e_end; ++e) {
            if (fpos + 2u > fc_stream_bytes) return;
            const uint32_t lcp = fc_stream[fpos++];
            uint32_t slen = fc_stream[fpos++];
            if (slen == 255u) {
                if (fpos + 4u > fc_stream_bytes) return;
                slen = tzdb_read_u32_le(fc_stream + fpos);
                fpos += 4u;
            }
            if (lcp > prev_len || slen > fc_stream_bytes - fpos) return;
            uint64_t p8 = 0ULL;
            const uint32_t total = lcp + slen;
            const uint32_t take = std::min<uint32_t>(8u, total);
            for (uint32_t k = 0u; k < take; ++k) {
                const uint8_t ch = (k < lcp) ? pbuf[k] : fc_stream[fpos + (k - lcp)];
                p8 |= static_cast<uint64_t>(ch) << (56u - k * 8u);
            }
            out_p8[e] = p8;
            const uint32_t room = (lcp < 255u) ? (255u - lcp) : 0u;
            const uint32_t cp = std::min<uint32_t>(slen, room);
            if (cp > 0u) std::memcpy(pbuf + lcp, fc_stream + fpos, cp);
            prev_len = lcp + cp;
            fpos += slen;
        }
    }
}

bool ComputeFixedResetPointsOnly(const TzdbChunkDesc &cd, const uint8_t *inner, uint32_t inner_len,
                                 uint16_t rps, uint8_t nsp,
                                 TzdbSubPageResetEntry out_resets[TZDB_SUBPAGES_PER_RG]) {
    const uint32_t n = cd.row_count;
    if (cd.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
        if (inner_len < sizeof(TzdbInnerDeltaForBpHeader)) return false;
        TzdbInnerDeltaForBpHeader h;
        std::memcpy(&h, inner, sizeof(h));
        const uint32_t nd = (n > 1u) ? (n - 1u) : 0u;
        if (h.num_rows != n || h.bit_width > 64u ||
            sizeof(h) + tzdb_bitpack_bytes_u64(nd, h.bit_width) > inner_len) return false;
        const uint8_t *pk = inner + sizeof(h);
        const uint64_t first_u = static_cast<uint64_t>(h.first_val);
        const uint64_t min_du = static_cast<uint64_t>(h.min_delta);
        uint64_t sum = 0ULL;
        uint32_t k = 0u;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps);
            while (k < r0 && k < nd) { sum += tzdb_unpack_u64(pk, k, h.bit_width); ++k; }
            out_resets[s].seed_u64 = first_u + static_cast<uint64_t>(r0) * min_du + sum;
            out_resets[s].sp_row_start = r0;
            out_resets[s].reset_kind = static_cast<uint8_t>(TZDB_SP_RESET_DELTA_FOR_BP);
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT) {
        if (inner_len < sizeof(TzdbInnerByteSplitHeader)) return false;
        TzdbInnerByteSplitHeader h;
        std::memcpy(&h, inner, sizeof(h));
        if ((h.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) == 0u || h.num_rows != n ||
            h.active_bytes == 0u || h.active_bytes > 8u ||
            sizeof(h) + static_cast<uint64_t>(h.active_bytes) * n > inner_len) return false;
        const uint8_t *pl = inner + sizeof(h);
        const uint64_t scale = ((h.flags & TZDB_BS_FLAG_SCALED) != 0u && h.scale_factor > 1ULL) ? h.scale_factor : 1ULL;
        uint64_t acc = h.base_val;
        uint32_t r = 0u;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps);
            while (r < r0) {
                ++r;
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < h.active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(pl[static_cast<size_t>(b) * n + r]) << (b * 8u);
                }
                acc += ((zz >> 1u) ^ (0ULL - (zz & 1ULL))) * scale;
            }
            out_resets[s].seed_u64 = acc;
            out_resets[s].sp_row_start = r0;
            out_resets[s].reset_kind = static_cast<uint8_t>(TZDB_SP_RESET_ZIGZAG_BS);
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RLE) {
        if (inner_len < sizeof(TzdbInnerRleHeader)) return false;
        TzdbInnerRleHeader h;
        std::memcpy(&h, inner, sizeof(h));
        const uint64_t loff = sizeof(h) + tzdb_align_up_u32(h.num_runs * h.elem_bytes, 4u);
        if (h.num_runs == 0u || h.num_rows != n || loff + static_cast<uint64_t>(h.num_runs) * 4ULL > inner_len) return false;
        const uint8_t *rl = inner + loff;
        uint32_t rr = 0u, rr_start = 0u, rr_len = tzdb_read_u32_le(rl);
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps);
            const uint32_t r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
            while (rr + 1u < h.num_runs && rr_start + rr_len <= r0) {
                rr_start += rr_len; ++rr; rr_len = tzdb_read_u32_le(rl + static_cast<size_t>(rr) * 4u);
            }
            out_resets[s].aux_u32_0 = rr;
            out_resets[s].aux_u32_1 = (r0 >= rr_start) ? (r0 - rr_start) : 0u;
            out_resets[s].sp_row_start = r0;
            out_resets[s].reset_kind = static_cast<uint8_t>(TZDB_SP_RESET_RLE);
            uint32_t tr = rr, tr_start = rr_start, tr_len = rr_len, touched = 0u, r = r0;
            while (r < r1 && tr < h.num_runs) {
                ++touched;
                r += std::min<uint32_t>(r1 - r, (tr_start + tr_len) - r);
                if (r >= tr_start + tr_len && tr + 1u < h.num_runs) {
                    tr_start += tr_len; ++tr; tr_len = tzdb_read_u32_le(rl + static_cast<size_t>(tr) * 4u);
                }
            }
            out_resets[s].seed_u64 = touched;
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
        if (inner_len < sizeof(TzdbInnerFixedRefDeltaHeader)) return false;
        TzdbInnerFixedRefDeltaHeader h;
        std::memcpy(&h, inner, sizeof(h));
        if (h.num_rows != n || sizeof(h) + static_cast<uint64_t>(h.residual_bytes) > inner_len) return false;
        TzdbChunkDesc res_cd; std::memset(&res_cd, 0, sizeof(res_cd));
        res_cd.row_count = n; res_cd.inner_codec = h.residual_codec;
        res_cd.validity_mode = h.residual_val_mode; res_cd.extra_u32_1 = h.elem_bytes;
        TzdbSubPageResetEntry res_r[TZDB_SUBPAGES_PER_RG];
        std::memset(res_r, 0, sizeof(res_r));
        const bool rhas = ComputeFixedResetPointsOnly(res_cd, inner + sizeof(h), h.residual_bytes, rps, nsp, res_r);
        for (uint32_t s = 0u; s < nsp; ++s) {
            out_resets[s].sp_row_start = s * static_cast<uint32_t>(rps);
            out_resets[s].reset_kind = static_cast<uint8_t>(TZDB_SP_RESET_FIXED_REF);
            out_resets[s].aux_u32_0 = h.ref_col_idx;
            if (rhas && res_r[s].reset_kind == TZDB_SP_RESET_RLE) {
                out_resets[s].seed_u64 = static_cast<uint64_t>(res_r[s].aux_u32_0) |
                                         (static_cast<uint64_t>(res_r[s].aux_u32_1) << 32u);
                out_resets[s].aux_u32_1 = static_cast<uint32_t>(h.residual_codec) |
                                          (static_cast<uint32_t>(TZDB_SP_RESET_RLE) << 8u);
            } else if (rhas && (res_r[s].reset_kind == TZDB_SP_RESET_DELTA_FOR_BP ||
                                res_r[s].reset_kind == TZDB_SP_RESET_ZIGZAG_BS)) {
                out_resets[s].seed_u64 = res_r[s].seed_u64;
                out_resets[s].aux_u32_1 = static_cast<uint32_t>(h.residual_codec) |
                                          (static_cast<uint32_t>(res_r[s].reset_kind) << 8u);
            } else {
                out_resets[s].seed_u64 = 0ULL;
                out_resets[s].aux_u32_1 = static_cast<uint32_t>(h.residual_codec);
            }
        }
        return true;
    }
    return false;
}

inline uint32_t ExtractFixedInnerElemBytes(const TzdbChunkDesc &cd, const uint8_t *inner, uint32_t inner_len) {
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED && inner_len >= sizeof(TzdbInnerRawFixedHeader)) {
        TzdbInnerRawFixedHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    if (cd.inner_codec == TZDB_INNER_FOR_BP && inner_len >= sizeof(TzdbInnerForBpHeader)) {
        TzdbInnerForBpHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    if (cd.inner_codec == TZDB_INNER_DELTA_FOR_BP && inner_len >= sizeof(TzdbInnerDeltaForBpHeader)) {
        TzdbInnerDeltaForBpHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    if (cd.inner_codec == TZDB_INNER_RLE && inner_len >= sizeof(TzdbInnerRleHeader)) {
        TzdbInnerRleHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT && inner_len >= sizeof(TzdbInnerByteSplitHeader)) {
        TzdbInnerByteSplitHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BP && inner_len >= sizeof(TzdbInnerDictBpHeader)) {
        TzdbInnerDictBpHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT && inner_len >= sizeof(TzdbInnerDictBsHeader)) {
        TzdbInnerDictBsHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && inner_len >= sizeof(TzdbInnerFixedRefDeltaHeader)) {
        TzdbInnerFixedRefDeltaHeader h; std::memcpy(&h, inner, sizeof(h)); return h.elem_bytes;
    }
    return cd.extra_u32_1;
}

} // namespace

void ComputeChunkSubPageStatsAndResets(const TzdbChunkDesc &cd, const uint8_t *inner,
                                       uint32_t inner_len, const uint8_t *ref_inner,
                                       uint32_t ref_inner_len, const TzdbChunkDesc *ref_cd,
                                       TzdbSubPageStatsEntry out_stats[TZDB_SUBPAGES_PER_RG],
                                       TzdbSubPageResetEntry out_resets[TZDB_SUBPAGES_PER_RG],
                                       bool &out_has_resets) {
    std::memset(out_stats, 0, sizeof(TzdbSubPageStatsEntry) * TZDB_SUBPAGES_PER_RG);
    std::memset(out_resets, 0, sizeof(TzdbSubPageResetEntry) * TZDB_SUBPAGES_PER_RG);
    out_has_resets = false;
    const uint32_t n = cd.row_count;
    if (n == 0u) return;

    uint16_t rps = 0u;
    uint8_t nsp = 1u;
    (void)ComputeTzdbSubPageGrid(n, rps, nsp);
    if (nsp == 0u) nsp = 1u;

    auto fallback_all = [&](const uint8_t *vbits) {
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps);
            const uint32_t sp_rows = std::min<uint32_t>(rps, (r0 < n) ? (n - r0) : 0u);
            FillStatsFromRgZoneMap(cd, sp_rows, vbits, r0, out_stats[s]);
        }
    };

    if (cd.validity_mode == TZDB_VAL_ALL_NULL || !inner || inner_len == 0u) {
        fallback_all(nullptr);
        return;
    }

    const bool need_v = (cd.validity_mode == TZDB_VAL_BITMASK);
    const uint32_t vbytes = need_v ? tzdb_valid_bitmask_bytes(n) : 0u;
    auto get_vptr = [&](uint32_t data_end) -> const uint8_t * {
        if (!need_v) return nullptr;
        const uint32_t voff = tzdb_align_up_u32(data_end, 8u);
        return (voff <= inner_len && vbytes <= inner_len - voff) ? (inner + voff) : nullptr;
    };

    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
        fallback_all(get_vptr((cd.extra_u32_1 == 16u) ? 16u : 8u));
        return;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        if (inner_len < sizeof(TzdbInnerVarcharConstHeader)) { fallback_all(nullptr); return; }
        TzdbInnerVarcharConstHeader h; std::memcpy(&h, inner, sizeof(h));
        fallback_all(get_vptr(static_cast<uint32_t>(sizeof(h)) + h.str_len));
        return;
    }

    // Unified fixed-width codecs path: compute reset points + decode each sub-page via DecodeFixedSubPageV2Cpu.
    if (cd.inner_codec <= TZDB_INNER_FIXED_REF_DELTA) {
        out_has_resets = ComputeFixedResetPointsOnly(cd, inner, inner_len, rps, nsp, out_resets);
        const uint32_t eb = ExtractFixedInnerElemBytes(cd, inner, inner_len);
        if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) { fallback_all(nullptr); return; }
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && (!ref_inner || !ref_cd)) {
            fallback_all(nullptr);
            return;
        }
        TzdbSubPageResetEntry ref_rs[TZDB_SUBPAGES_PER_RG];
        std::memset(ref_rs, 0, sizeof(ref_rs));
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && ref_cd && ref_inner) {
            (void)ComputeFixedResetPointsOnly(*ref_cd, ref_inner, ref_inner_len, rps, nsp, ref_rs);
        }
        const bool is_flt = (cd.zone_map.is_floating != 0u);
        const bool is_uns = (cd.zone_map.is_unsigned != 0u);
        std::vector<uint8_t> sp_buf(static_cast<size_t>(rps) * eb);
        std::vector<uint8_t> ref_buf;
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) ref_buf.resize(static_cast<size_t>(rps) * eb);
        std::vector<uint64_t> sp_vb, ref_vb;
        std::string derr;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps);
            const uint32_t sp_rows = std::min<uint32_t>(rps, (r0 < n) ? (n - r0) : 0u);
            const uint8_t *rvp = nullptr;
            const uint64_t *rvb = nullptr;
            if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
                if (!DecodeFixedSubPageV2Cpu(*ref_cd, ref_inner, ref_inner_len, ref_rs[s], r0,
                                             sp_rows, nullptr, nullptr, ref_buf.data(), ref_vb, derr)) {
                    FillStatsFromRgZoneMap(cd, sp_rows, nullptr, r0, out_stats[s]);
                    continue;
                }
                rvp = ref_buf.data();
                rvb = ref_vb.empty() ? nullptr : ref_vb.data();
            }
            if (!DecodeFixedSubPageV2Cpu(cd, inner, inner_len, out_resets[s], r0, sp_rows,
                                         rvp, rvb, sp_buf.data(), sp_vb, derr)) {
                FillStatsFromRgZoneMap(cd, sp_rows, nullptr, r0, out_stats[s]);
                continue;
            }
            SpStatsAccum acc;
            acc.Reset(is_flt, is_uns, false);
            const uint8_t *vb = sp_vb.empty() ? nullptr : reinterpret_cast<const uint8_t *>(sp_vb.data());
            for (uint32_t r = 0u; r < sp_rows; ++r) {
                if (vb && !SpBitValid(vb, r)) acc.AddNull();
                else if (eb == 16u) acc.AddHugeint(sp_buf.data() + static_cast<size_t>(r) * 16u);
                else acc.AddFixed(SpLoadElemU64(sp_buf.data() + static_cast<size_t>(r) * eb, eb), eb);
            }
            acc.Finalize(out_stats[s]);
        }
        return;
    }

    if (cd.inner_codec == TZDB_INNER_VARCHAR_RAW) {
        if (inner_len < sizeof(TzdbInnerVarcharRawHeader)) { fallback_all(nullptr); return; }
        TzdbInnerVarcharRawHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint64_t bstart = sizeof(h) + (static_cast<uint64_t>(n) + 1ULL) * 4ULL;
        const uint64_t dend = bstart + static_cast<uint64_t>(h.total_bytes);
        if (h.num_rows != n || dend > inner_len) { fallback_all(nullptr); return; }
        const uint8_t *vptr = get_vptr(static_cast<uint32_t>(dend));
        const uint8_t *offs = inner + sizeof(h), *bytes = inner + bstart;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps), r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
            SpStatsAccum acc; acc.Reset(false, false, true);
            for (uint32_t r = r0; r < r1; ++r) {
                if (vptr && !SpBitValid(vptr, r)) { acc.AddNull(); continue; }
                const uint32_t o0 = tzdb_read_u32_le(offs + static_cast<size_t>(r) * 4u);
                const uint32_t o1 = tzdb_read_u32_le(offs + static_cast<size_t>(r + 1u) * 4u);
                if (o1 < o0 || o1 > h.total_bytes) acc.AddNull();
                else acc.AddPrefix8(tzdb_str_prefix8_be(bytes + o0, o1 - o0));
            }
            acc.Finalize(out_stats[s]);
        }
        return;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (inner_len < sizeof(TzdbInnerVarcharFcDictHeader)) { fallback_all(nullptr); return; }
        TzdbInnerVarcharFcDictHeader h; std::memcpy(&h, inner, sizeof(h));
        if (h.dict_entries == 0u || h.restart_interval == 0u || h.bit_width > 32u) { fallback_all(nullptr); return; }
        const uint64_t ng = (static_cast<uint64_t>(h.dict_entries) + h.restart_interval - 1ULL) / h.restart_interval;
        const uint64_t off_fc = sizeof(h) + ng * 8ULL, off_codes = off_fc + tzdb_align_up_u64(h.fc_stream_bytes, 4u);
        if (off_codes + tzdb_bitpack_bytes_u32(n, h.bit_width) > inner_len) { fallback_all(nullptr); return; }
        std::vector<uint64_t> dp8;
        BuildFcDictPrefix8Table(inner + sizeof(h), inner + off_fc, h.fc_stream_bytes, h.dict_entries, h.restart_interval, dp8);
        const uint8_t *pk = inner + off_codes;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps), r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
            SpStatsAccum acc; acc.Reset(false, false, true);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t code = tzdb_unpack_u32(pk, r, h.bit_width);
                if (code == 0u || code >= h.dict_entries) acc.AddNull(); else acc.AddPrefix8(dp8[code]);
            }
            acc.Finalize(out_stats[s]);
        }
        return;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (inner_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) { fallback_all(nullptr); return; }
        TzdbInnerVarcharDictSubstreamHeader sh; std::memcpy(&sh, inner, sizeof(sh));
        if (sh.num_rows != n || sh.dict_entries == 0u || sh.code_bytes < 1u || sh.code_bytes > 3u) { fallback_all(nullptr); return; }
        const uint64_t off_mid = sizeof(sh) + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t mraw = (sh.ends_mode == 2u) ? sh.fc_stream_bytes : sh.total_dict_bytes;
        const uint64_t off_codes = off_mid + tzdb_align_up_u64(mraw, 8u);
        if (off_codes + static_cast<uint64_t>(sh.code_bytes) * n > inner_len) { fallback_all(nullptr); return; }
        std::vector<uint64_t> dp8(sh.dict_entries, 0ULL);
        if (sh.ends_mode == 2u) {
            BuildFcDictPrefix8Table(inner + sizeof(sh), inner + off_mid, sh.fc_stream_bytes, sh.dict_entries, TZDB_FC_RESTART_INTERVAL, dp8);
        } else {
            const uint8_t *db = inner + off_mid;
            uint32_t acc_end = 0u;
            for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
                uint32_t e0 = 0u, e1 = 0u;
                if (sh.ends_mode == 0u) {
                    e0 = tzdb_read_u32_le(inner + sizeof(sh) + static_cast<size_t>(e - 1u) * 4u);
                    e1 = tzdb_read_u32_le(inner + sizeof(sh) + static_cast<size_t>(e) * 4u);
                } else {
                    if (e == 1u) { uint16_t l0 = 0u; std::memcpy(&l0, inner + sizeof(sh), 2u); acc_end = l0; }
                    uint16_t ln = 0u; std::memcpy(&ln, inner + sizeof(sh) + static_cast<size_t>(e) * 2u, 2u);
                    e0 = acc_end; e1 = acc_end + ln; acc_end = e1;
                }
                if (e1 >= e0 && e1 <= sh.total_dict_bytes) {
                    const uint8_t *sp = (sh.bytes_backwards != 0u) ? (db + (sh.total_dict_bytes - e1)) : (db + e0);
                    dp8[e] = tzdb_str_prefix8_be(sp, e1 - e0);
                }
            }
        }
        const uint8_t *cp = inner + off_codes;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps), r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
            SpStatsAccum acc; acc.Reset(false, false, true);
            for (uint32_t r = r0; r < r1; ++r) {
                uint32_t code = cp[r];
                if (sh.code_bytes >= 2u) code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + r]) << 8u;
                if (sh.code_bytes >= 3u) code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) * 2u + r]) << 16u;
                if (code == 0u || code >= sh.dict_entries) acc.AddNull(); else acc.AddPrefix8(dp8[code]);
            }
            acc.Finalize(out_stats[s]);
        }
        return;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
        if (inner_len < sizeof(TzdbInnerVarcharRefMaskHeader)) { fallback_all(nullptr); return; }
        TzdbInnerVarcharRefMaskHeader h; std::memcpy(&h, inner, sizeof(h));
        const uint32_t sel_pad = tzdb_align_up_u32((n + 3u) / 4u, 8u);
        if (h.num_rows != n || sizeof(h) + sel_pad + h.exc_inner_bytes > inner_len) { fallback_all(nullptr); return; }
        const uint8_t *sel = inner + sizeof(h);
        out_has_resets = true;
        uint32_t exc_running = 0u;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps), r1 = std::min<uint32_t>(n, r0 + static_cast<uint32_t>(rps));
            out_resets[s].sp_row_start = r0;
            out_resets[s].reset_kind = static_cast<uint8_t>(TZDB_SP_RESET_VARCHAR_REF);
            out_resets[s].aux_u32_0 = h.ref_col_idx;
            out_resets[s].aux_u32_1 = exc_running;
            uint32_t sp_exc = 0u, sp_nulls = 0u;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint8_t code = (sel[r >> 2u] >> ((r & 3u) * 2u)) & 3u;
                if (code == 0u) ++sp_nulls; else if (code == 3u) ++sp_exc;
            }
            out_resets[s].seed_u64 = sp_exc;
            exc_running += sp_exc;
            const uint32_t sp_rows = r1 - r0;
            std::memset(&out_stats[s], 0, sizeof(TzdbSubPageStatsEntry));
            out_stats[s].null_count = sp_nulls;
            if (sp_nulls == sp_rows) {
                out_stats[s].flags = TZDB_SPS_FLAG_ALL_NULL;
            } else {
                uint32_t fl = TZDB_SPS_FLAG_VARCHAR_PREFIX8 |
                              ((sp_nulls == 0u) ? TZDB_SPS_FLAG_ALL_VALID : 0u);
                if (cd.zone_map.has_min_max) {
                    fl |= TZDB_SPS_FLAG_HAS_MIN_MAX;
                    std::memcpy(&out_stats[s].min_val, &cd.zone_map.min_str8, 8u);
                    std::memcpy(&out_stats[s].max_val, &cd.zone_map.max_str8, 8u);
                }
                out_stats[s].flags = fl;
            }
        }
        return;
    }
    fallback_all(nullptr);
}

void ReframeAndComputeChunkSubPageV2(TzdbChunkDesc &io_desc, std::vector<uint8_t> &io_bytes,
                                     TzdbRgSubPageEntry &io_subpage,
                                     const TzdbChunkDesc *ref_desc,
                                     const std::vector<uint8_t> *ref_bytes,
                                     TzdbSubPageStatsEntry out_stats[TZDB_SUBPAGES_PER_RG],
                                     TzdbSubPageResetEntry out_resets[TZDB_SUBPAGES_PER_RG],
                                     bool &out_has_resets) {
    std::memset(out_stats, 0, sizeof(TzdbSubPageStatsEntry) * TZDB_SUBPAGES_PER_RG);
    std::memset(out_resets, 0, sizeof(TzdbSubPageResetEntry) * TZDB_SUBPAGES_PER_RG);
    out_has_resets = false;
    if (io_desc.row_count == 0u) return;

    // Fast O(1) path for single-subpage RGs or all-valid/all-null constant chunks (zero decompress).
    const bool is_const_simple =
        (io_desc.validity_mode == TZDB_VAL_ALL_NULL) ||
        ((io_desc.inner_codec == TZDB_INNER_CONSTANT ||
          io_desc.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) &&
         io_desc.validity_mode == TZDB_VAL_ALL_VALID);
    if (is_const_simple || io_desc.row_count <= TZDB_SUBPAGE_ROWS) {
        uint16_t rps = 0u;
        uint8_t nsp = 1u;
        (void)ComputeTzdbSubPageGrid(io_desc.row_count, rps, nsp);
        if (nsp == 0u) nsp = 1u;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * static_cast<uint32_t>(rps);
            const uint32_t sp_rows =
                std::min<uint32_t>(rps, (r0 < io_desc.row_count) ? (io_desc.row_count - r0) : 0u);
            FillStatsFromRgZoneMap(io_desc, sp_rows, nullptr, r0, out_stats[s]);
        }
        return;
    }

    // Obtain uncompressed inner payload (zero copy when outer_codec == NONE).
    std::vector<uint8_t> inner_owned;
    const uint8_t *inner_ptr = nullptr;
    uint32_t inner_len = 0u;
    if (io_desc.outer_codec == TENZZA_CODEC_NONE) {
        inner_ptr = io_bytes.empty() ? nullptr : io_bytes.data();
        inner_len = static_cast<uint32_t>(io_bytes.size());
    } else if (io_desc.uncompressed_bytes > 0u && !io_bytes.empty()) {
        inner_owned.resize(io_desc.uncompressed_bytes);
        std::string derr;
        if (DecompressTzdbOuterCpuSerial(io_desc.outer_codec, io_bytes.data(),
                                         static_cast<uint32_t>(io_bytes.size()), inner_owned.data(),
                                         io_desc.uncompressed_bytes, derr)) {
            inner_ptr = inner_owned.data();
            inner_len = io_desc.uncompressed_bytes;
        }
    }

    // Optional uncompressed reference chunk for exact FIXED_REF_DELTA sub-page stats.
    std::vector<uint8_t> ref_owned;
    const uint8_t *ref_ptr = nullptr;
    uint32_t ref_len = 0u;
    if (io_desc.inner_codec == TZDB_INNER_FIXED_REF_DELTA && ref_desc && ref_bytes &&
        !ref_bytes->empty()) {
        if (ref_desc->outer_codec == TENZZA_CODEC_NONE) {
            ref_ptr = ref_bytes->data();
            ref_len = static_cast<uint32_t>(ref_bytes->size());
        } else if (ref_desc->uncompressed_bytes > 0u) {
            ref_owned.resize(ref_desc->uncompressed_bytes);
            std::string derr;
            if (DecompressTzdbOuterCpuSerial(ref_desc->outer_codec, ref_bytes->data(),
                                             static_cast<uint32_t>(ref_bytes->size()),
                                             ref_owned.data(), ref_desc->uncompressed_bytes,
                                             derr)) {
                ref_ptr = ref_owned.data();
                ref_len = ref_desc->uncompressed_bytes;
            }
        }
    }

    ComputeChunkSubPageStatsAndResets(io_desc, inner_ptr, inner_len, ref_ptr, ref_len, ref_desc,
                                      out_stats, out_resets, out_has_resets);

    // Reframe stateful codecs (DELTA_FOR_BP & ZigZag BYTE_SPLIT) into 16-way sub-page layouts
    // under the strict <= +2% per-RG inflation gate when currently WHOLE_RG.
    const bool try_v2_split =
        (inner_ptr != nullptr && inner_len >= kTzdbSubPageMinChunkBytes &&
         io_subpage.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG &&
         (io_desc.inner_codec == TZDB_INNER_DELTA_FOR_BP ||
          io_desc.inner_codec == TZDB_INNER_BYTE_SPLIT));
    if (try_v2_split) {
        if (io_desc.outer_codec == TENZZA_CODEC_NONE) {
            TzdbRgSubPageEntry cand;
            BuildTzdbSubPageEntryForUncompressedInner(io_desc, inner_ptr, inner_len, cand);
            if (cand.layout_kind != TZDB_SP_LAYOUT_WHOLE_RG) {
                io_subpage = cand;
            }
        } else if (io_bytes.size() >= kTzdbSubPageMinChunkBytes) {
            const uint32_t lead_max =
                (io_desc.outer_codec == TENZZA_CODEC_ZSTD && inner_len >= 262144u)
                    ? kTzdbZstdLargeBlockBytes
                    : TZDB_MICROBLOCK_BYTES;
            TzdbInnerSubPagePlan plan;
            if (BuildInnerSubPagePlan(io_desc, inner_ptr, inner_len, lead_max, plan) &&
                plan.compressed_splittable) {
                std::vector<uint8_t> aligned_bytes;
                TzdbRgSubPageEntry aligned_entry;
                if (CompressSubPageAlignedOuterFrameCpu(inner_ptr, inner_len, io_desc.outer_codec,
                                                        io_desc.inner_codec, plan, aligned_bytes,
                                                        aligned_entry)) {
                    const uint64_t std_sz = static_cast<uint64_t>(io_bytes.size());
                    const uint64_t new_sz = static_cast<uint64_t>(aligned_bytes.size());
                    if (new_sz * 100ULL <= std_sz * kTzdbSubPageMaxInflationPct) {
                        io_bytes.swap(aligned_bytes);
                        io_desc.compressed_bytes = static_cast<uint32_t>(io_bytes.size());
                        io_subpage = aligned_entry;
                    }
                }
            }
        }
    }
    if (out_has_resets) {
        io_subpage.flags |= TZDB_SP_FLAG_HAS_RESET_POINTS;
    }
}

} // namespace tenzza
} // namespace duckdb
