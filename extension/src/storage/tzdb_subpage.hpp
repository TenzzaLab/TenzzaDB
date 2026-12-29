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

} // namespace tenzza
} // namespace duckdb
