// SPDX-License-Identifier: Apache-2.0
// Lossless semi-structured JSON subcolumn shredder, document reconstructor, and
// parallel NDJSON/query-to-`.tzdb` writer.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/tzdb_store.hpp"

#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;

namespace tqex {

// Canonicalizes simple object-member JSONPath expressions ("$.a.b", "$."a"."b"", "a.b")
// into canonical "$.a.b" form plus segment list. Fails closed (returns false) for wildcards,
// array subscripts, recursive descent, or keys with path delimiters.
bool NormalizeSimpleJsonPath(const std::string &raw_path, std::string &out_canonical,
                             std::vector<std::string> &out_segments);

// Returns true iff a single JSON object key segment is eligible for dot-separated promotion.
bool IsPromotableJsonKeySegment(const char *key, size_t len);

// Serializes the footer JSON catalog trailer matching TzdbTableHandle::Open().
std::vector<uint8_t> SerializeTzdbJsonCatalogBlob(
    const std::vector<TzdbJsonLogicalColDesc> &logical_cols,
    const std::vector<TzdbJsonSubcolDesc> &subcols,
    const std::vector<uint8_t> &per_rg_type_masks, const std::string &path_pool,
    uint32_t max_dynamic_paths, uint32_t num_rgs);

// Reconstructs a full lossless JSON document string for one row from its decoded
// remainder string and promoted subcolumn values (retains_structure = yes).
struct JsonRowSubcolValue {
    const std::vector<std::string> *path_segments;
    uint8_t logical_type; // TZDB_TYPE_BOOL / INT64 / DOUBLE / VARCHAR
    bool is_null;
    bool bool_val;
    int64_t int64_val;
    double double_val;
    const char *str_ptr;
    size_t str_len;

    JsonRowSubcolValue()
        : path_segments(nullptr),
          logical_type(TZDB_TYPE_VARCHAR),
          is_null(true),
          bool_val(false),
          int64_val(0),
          double_val(0.0),
          str_ptr(nullptr),
          str_len(0u) {}
};

bool ReconstructJsonDocumentRow(const char *remainder_ptr, size_t remainder_len,
                                bool remainder_is_null,
                                const std::vector<JsonRowSubcolValue> &subcol_vals,
                                std::string &out_json, std::string &err);

// Parallel streaming NDJSON / .json.gz direct writer into `.tzdb` with automatic
// dynamic path promotion, lossless remainder storage, and JSON catalog footer.
bool WriteNdjsonFilesToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                            const std::string &table_name,
                            const std::vector<std::string> &file_paths,
                            uint32_t outer_codec_pref, uint32_t max_dynamic_paths,
                            bool ignore_errors, TzdbWriteStats &out_stats, std::string &err);

// Writes a SQL query result containing one or more DuckDB JSON columns into `.tzdb`
// with automatic dynamic subcolumn shredding and lossless remainder storage.
bool WriteJsonQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                          const std::string &table_name, const std::string &source_sql,
                          uint32_t outer_codec_pref, uint32_t max_dynamic_paths,
                          TzdbWriteStats &out_stats, std::string &err);

} // namespace tqex
} // namespace duckdb
