// SPDX-License-Identifier: Apache-2.0
// `.tzdb` vNext Sub-Page metadata builders, per-RG <=+2% size-inflation gate,
// footer blob serializer/validator, legacy O(1) sub-page span resolver, and
// TenzzaGpuSchedColChunkMeta builder for GPU-driven execution.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_subpage.hpp"
#include "storage/tzdb_store_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

namespace {

static const uint32_t kMaxAlignedRowsPerSp = 65472u; // Largest multiple of 64 fitting in uint16_t
static const uint32_t kTzdbZstdLargeBlockBytes = 524288u; // Matches CompressOuterSubstreamsCpu

struct TzdbInnerSubPagePlan {
    bool uncompressed_splittable;
    bool compressed_splittable;
    uint8_t uncompressed_layout_kind;
    uint8_t compressed_layout_kind;
    uint16_t rows_per_sp;
    uint8_t num_subpages;
    uint8_t plane_count;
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
    case TZDB_INNER_DELTA_FOR_BP:
    case TZDB_INNER_FIXED_REF_DELTA:
    case TZDB_INNER_VARCHAR_CONSTANT:
    case TZDB_INNER_VARCHAR_REF_MASK:
        return false;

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
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            return false; // Stateful cross-row sequential codec -> WHOLE_RG
        }
        if (hdr.num_rows != n || hdr.active_bytes == 0u || hdr.active_bytes > hdr.elem_bytes ||
            hdr.active_bytes > 16u) {
            return false;
        }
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

    uint32_t flags = 0u;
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
        const int base_lvl = GetTzdbZstdLevel();
        duckdb_zstd::ZSTD_CCtx *cctx =
            (allow_large_zstd && rlen > TZDB_MICROBLOCK_BYTES)
                ? tl.EnsureCCtx(base_lvl, 19)
                : tl.EnsureSmallCCtx(base_lvl < 1 ? base_lvl : 1);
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

    uint32_t flags = has_outer_val ? TZDB_SP_FLAG_OUTER_VAL_BLOCK : 0u;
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
        io_desc.inner_codec == TZDB_INNER_DELTA_FOR_BP ||
        io_desc.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
        io_desc.inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
        io_desc.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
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
    if ((entry.flags & ~0x0000FF03u) != 0u) {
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

} // namespace tenzza
} // namespace duckdb
