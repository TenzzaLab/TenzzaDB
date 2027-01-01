// SPDX-License-Identifier: Apache-2.0
// `.tzdb` vNext Sub-Page metadata builders, per-RG <=+2% size-inflation gate,
// footer blob serializer/validator, legacy O(1) sub-page span resolver, and
// TenzzaGpuSchedColChunkMeta builder for GPU-driven execution.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/tzdb_store.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_tzdb_format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Minimum compressed chunk size (32 KiB) eligible for multi-sub-page slicing.
static const uint32_t kTzdbSubPageMinChunkBytes = 32768u;
// Maximum tolerated compressed size percentage (102% => <= +2% per-RG inflation gate).
static const uint64_t kTzdbSubPageMaxInflationPct = 102ULL;

// Computes a 64-row-aligned Sub-Page grid for `row_count` rows (2..16 sub-pages).
// Returns false when `row_count <= TZDB_SUBPAGE_ROWS` (7,680) or exceeds 16 * 65,472 rows.
bool ComputeTzdbSubPageGrid(uint32_t row_count, uint16_t &rows_per_sp_out,
                            uint8_t &num_subpages_out);

// Initializes a single-span TZDB_SP_LAYOUT_WHOLE_RG (0) entry covering [0, compressed_bytes).
void InitWholeRgSubPageEntry(uint32_t row_count, uint32_t compressed_bytes, uint8_t inner_codec,
                             TzdbRgSubPageEntry &out);

// Builds an exact TzdbRgSubPageEntry for an uncompressed (`outer_codec == NONE`) inner payload.
// Handles all 14 inner codecs (emits CONTIGUOUS_INNER, PLANAR_INNER, VARCHAR_RAW_SPLIT, or WHOLE_RG).
void BuildTzdbSubPageEntryForUncompressedInner(const TzdbChunkDesc &desc, const uint8_t *inner,
                                               uint32_t inner_len, TzdbRgSubPageEntry &out_entry);

// Compresses an inner RG payload with optional Sub-Page-aligned outer framing under the
// per-RG <= +2% size-inflation gate. Preserves 100% byte-identical uncompressed inner payloads
// and separate leading `ends[]` / `dict_payload` outer blocks on VARCHAR_DICT_SUBSTREAM.
void CompressOuterSubstreamsWithSubPagesCpu(const uint8_t *inner, uint32_t inner_len,
                                            const std::vector<uint32_t> &std_substream_ends,
                                            uint32_t outer_codec_pref,
                                            const TzdbChunkDesc &desc_template,
                                            bool emit_subpage_index,
                                            std::vector<uint8_t> &out_bytes,
                                            uint8_t &out_outer_codec,
                                            TzdbRgSubPageEntry *out_subpage);

// Builds (for NONE) or reframes under the <= +2% gate (for LZ4_RAW/RANS_32/LZ4_RANS/ZSTD) a
// chunk produced by the GPU batch encoder (`encode_fixed_batch` / `encode_varchar_rg`).
void BuildOrReframeGpuEncodedChunkSubPage(uint32_t outer_codec_pref, bool emit_subpage_index,
                                          std::vector<uint8_t> &io_bytes, TzdbChunkDesc &io_desc,
                                          TzdbRgSubPageEntry &out_subpage);

// Serializes and compresses per-column TzdbRgSubPageEntry[num_rgs] blobs for the column-indexed
// footer tail #7 (TzdbSubPageColDirEntry[num_cols]).
bool SerializeColumnSubPageBlob(const std::vector<TzdbRgSubPageEntry> &rg_entries,
                                uint32_t meta_codec_pref, TzdbSubPageColDirEntry &out_dir,
                                std::vector<uint8_t> &out_blob, std::string &err);

// Structural validation of a deserialized TzdbRgSubPageEntry.
bool ValidateTzdbSubPageEntryBasic(const TzdbRgSubPageEntry &entry, std::string &err);

// Full chunk-bound + outer-codec parity validation of a TzdbRgSubPageEntry against `cd`.
bool ValidateTzdbSubPageEntryForChunk(const TzdbChunkDesc &cd, const TzdbRgSubPageEntry &entry,
                                      std::string &err);

// Resolves a Sub-Page span map on legacy v1/v2 `.tzdb` files without TZDB_FOOTER_FLAG_SUBPAGE_INDEX:
//   - NONE + RAW_FIXED: O(1) zero-I/O exact span + nullable dual-span
//   - NONE + FOR_BP: 24-byte header probe + nullable dual-span
//   - NONE + non-zigzag BYTE_SPLIT / DICT_BYTE_SPLIT: 32-byte header probe
//   - All other legacy chunks: clean TZDB_SP_LAYOUT_WHOLE_RG fallback
bool ResolveLegacyTzdbSubPageEntry(const TzdbTableHandle &handle, uint32_t col_idx, uint32_t rg_idx,
                                   TzdbRgSubPageEntry &out_entry, std::string &err);

// Populates `out_metas` in [col_slot * num_rgs + rg] layout for GpuScheduler execution on
// both vNext (has_subpage_index()==true) and legacy (has_subpage_index()==false) `.tzdb` files.
bool BuildTzdbGpuSchedColChunkMetas(const TzdbTableHandle &handle,
                                    const std::vector<uint32_t> &col_indices,
                                    bool prefer_direct_fd,
                                    std::vector<TenzzaGpuSchedColChunkMeta> &out_metas,
                                    std::string &err);

// ============================================================================
// Sub-Page v2 Reset Points & TZDB_SEC_SUBPAGE_STATS Builders / CPU Decoders
// ============================================================================

// Computes per-sub-page min/max/null stats (up to 16 entries) and optional 16-way v2 reset points
// (for DELTA_FOR_BP, ZigZag BYTE_SPLIT, RLE, FIXED_REF_DELTA, and VARCHAR_REF_MASK) from an
// uncompressed inner payload. `ref_inner`/`ref_cd` are optional (used for FIXED_REF_DELTA stats).
void ComputeChunkSubPageStatsAndResets(const TzdbChunkDesc &cd, const uint8_t *inner,
                                       uint32_t inner_len, const uint8_t *ref_inner,
                                       uint32_t ref_inner_len, const TzdbChunkDesc *ref_cd,
                                       TzdbSubPageStatsEntry out_stats[TZDB_SUBPAGES_PER_RG],
                                       TzdbSubPageResetEntry out_resets[TZDB_SUBPAGES_PER_RG],
                                       bool &out_has_resets);

// Reframes stateful fixed codecs (DELTA_FOR_BP, ZigZag BYTE_SPLIT) into 16-way sub-page layouts
// under the <= +2% per-RG inflation gate and computes exact per-sub-page stats & v2 reset points.
void ReframeAndComputeChunkSubPageV2(TzdbChunkDesc &io_desc, std::vector<uint8_t> &io_bytes,
                                     TzdbRgSubPageEntry &io_subpage,
                                     const TzdbChunkDesc *ref_desc,
                                     const std::vector<uint8_t> *ref_bytes,
                                     TzdbSubPageStatsEntry out_stats[TZDB_SUBPAGES_PER_RG],
                                     TzdbSubPageResetEntry out_resets[TZDB_SUBPAGES_PER_RG],
                                     bool &out_has_resets);

// Serializes and compresses per-column TzdbSubPageStatsEntry[num_rgs * 16] and optional
// TzdbSubPageResetEntry[num_rgs * 16] blobs for the post-footer TZDB_SEC_SUBPAGE_STATS section.
bool SerializeColumnSubPageStatsBlobs(
    const std::vector<TzdbSubPageStatsEntry> &stats_entries,
    const std::vector<TzdbSubPageResetEntry> &reset_entries, bool emit_resets,
    uint32_t num_rgs, uint32_t meta_codec_pref, TzdbSubPageStatsColDirEntry &out_dir,
    std::vector<uint8_t> &out_stats_blob, std::vector<uint8_t> &out_resets_blob,
    std::string &err);

// Bit-exact random-access CPU decoder for a single sub-page `sp_local` using v2 reset points
// (DELTA_FOR_BP, ZigZag BYTE_SPLIT, RLE, FIXED_REF_DELTA, and standard fixed inner codecs).
bool DecodeFixedSubPageV2Cpu(const TzdbChunkDesc &cd, const uint8_t *inner, uint32_t inner_len,
                             const TzdbSubPageResetEntry &reset, uint32_t sp_row_start,
                             uint32_t sp_rows, const uint8_t *ref_sp_values,
                             const uint64_t *ref_sp_valid_bits, uint8_t *out_values,
                             std::vector<uint64_t> &out_valid_bits, std::string &err);

// Bit-exact random-access CPU decoder for a single sub-page `sp_local` of VARCHAR_REF_MASK
// using its TzdbSubPageResetEntry (jumping directly to `exc_offset_before_sp` with zero scan
// of prior sub-pages).
bool DecodeVarcharRefMaskSubPageV2Cpu(const TzdbChunkDesc &cd, const uint8_t *inner,
                                      uint32_t inner_len, const TzdbSubPageResetEntry &reset,
                                      uint32_t sp_row_start, uint32_t sp_rows,
                                      const std::vector<uint32_t> &ref_sp_offsets,
                                      const std::vector<uint8_t> &ref_sp_bytes,
                                      const std::vector<uint64_t> &ref_sp_valid_bits,
                                      std::vector<uint32_t> &out_offsets,
                                      std::vector<uint8_t> &out_bytes,
                                      std::vector<uint64_t> &out_valid_bits, std::string &err);

} // namespace tenzza
} // namespace duckdb
