// SPDX-License-Identifier: Apache-2.0
// Backward-compatible optional per-RG Split-Block Bloom & Trigram skip-index builder,
// serializer, lazy per-column loader, and predicate pruner for `.tzdb` files.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/tzdb_store.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

static const uint16_t kTzdbTrigramBytesPerRg = 2048u; // 16,384 bits per RG per plane

// Per-RG skip-index payload generated during `.tzdb` encoding when emit_skip_index is enabled.
struct TzdbRgSkipIndexData {
    // 0 bytes when constant/all-NULL/high-NDV; otherwise multiple of 32B (4 KiB..16 KiB).
    std::vector<uint8_t> bloom_bytes;
    // VARCHAR only: 2048-byte exact and ASCII-lowercased trigram bitsets (empty for fixed types).
    std::vector<uint8_t> trigram_exact;
    std::vector<uint8_t> trigram_lower;

    void Clear() {
        bloom_bytes.clear();
        trigram_exact.clear();
        trigram_lower.clear();
    }
};

// Decompressed per-column skip-index state lazy-loaded once on first query touching that column.
struct TzdbColSkipIndexLoaded {
    uint8_t flags;
    uint16_t trigram_bytes_per_rg;
    uint32_t total_rgs;
    // Bloom blob unpacked: bloom_offsets[rg]..bloom_offsets[rg+1] slices into bloom_data.
    std::vector<uint32_t> bloom_offsets;
    std::vector<uint8_t> bloom_data;
    // Trigram blob unpacked: per RG stores [exact(N bytes)][lower(N bytes)] when both planes exist,
    // or single plane when only one flag is set.
    std::vector<uint8_t> trigram_data;

    TzdbColSkipIndexLoaded() : flags(0u), trigram_bytes_per_rg(0u), total_rgs(0u) {}
};

// Builders invoked during `.tzdb` RG encoding (only when emit_skip_index is enabled).
void BuildFixedRgSkipIndex(const TzdbFixedEncodeInput &in, const TzdbChunkDesc &desc,
                           TzdbRgSkipIndexData &out);
void BuildVarcharRgSkipIndex(const TzdbVarcharEncodeInput &in, const TzdbChunkDesc &desc,
                             TzdbRgSkipIndexData &out);
void BuildVarcharConstantRgSkipIndex(bool all_null, const std::string &const_val,
                                     TzdbRgSkipIndexData &out);

// Compresses and serializes per-column skip-index blobs into TZDB_OUTER_LZ4_RAW (or NONE)
// ready to write before the footer and record in TzdbColSkipIndexEntry.
bool SerializeColumnSkipIndexBlobs(const std::vector<TzdbRgSkipIndexData> &rg_skips,
                                   bool is_varchar, uint32_t meta_codec_pref,
                                   TzdbColSkipIndexEntry &out_entry,
                                   std::vector<uint8_t> &out_bloom_blob,
                                   std::vector<uint8_t> &out_trigram_blob, std::string &err);

// Pruner integration helpers (fail-open when skip index is absent, saturated, or unsupported).
bool TzdbSkipIndexMayMatchTableFilter(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                      const TableFilter &filter, const LogicalType &col_type);
bool TzdbSkipIndexMayMatchFixedI64(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                   int64_t val);
bool TzdbSkipIndexMayMatchFixedInI64(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                     const std::vector<int64_t> &vals, bool seed_has_null,
                                     bool rg_has_null);

bool TzdbSkipIndexMayMatchStringFunc(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                                     const std::string &func_name, const std::string &pattern);

} // namespace tenzza
} // namespace duckdb
