// SPDX-License-Identifier: Apache-2.0
// Lossless semi-structured JSON subcolumn shredder, document reconstructor, and
// parallel NDJSON/query-to-`.tzdb` writer.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_json_codec.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/file_open_flags.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/query_result.hpp"
#include "yyjson.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

using namespace duckdb_yyjson;

namespace {

static const uint32_t kDefaultMaxDynamicPaths = 128u;
static const uint32_t kHardMaxDynamicPaths = 512u;
static const uint32_t kMaxJsonNestingDepth = 6u;
static const size_t kSampleTargetRows = 50000u;
static const size_t kNdjsonReadBufBytes = 1024u * 1024u;
static const size_t kMaxSingleJsonLineBytes = 64u * 1024u * 1024u;

struct DiscoveredPathStats {
    uint64_t total_seen;
    uint64_t null_cnt;
    uint64_t bool_cnt;
    uint64_t int64_cnt;
    uint64_t double_cnt;
    uint64_t string_cnt;
    uint64_t other_cnt;

    DiscoveredPathStats()
        : total_seen(0ULL),
          null_cnt(0ULL),
          bool_cnt(0ULL),
          int64_cnt(0ULL),
          double_cnt(0ULL),
          string_cnt(0ULL),
          other_cnt(0ULL) {}
};

struct PromotedPathSpec {
    std::string canonical_path;
    std::vector<std::string> segments;
    uint8_t tzdb_type; // TZDB_TYPE_BOOL / INT64 / DOUBLE / VARCHAR
    LogicalType duckdb_type;
    uint32_t subcol_idx;
    uint32_t phys_col_idx;

    PromotedPathSpec()
        : tzdb_type(TZDB_TYPE_VARCHAR),
          duckdb_type(LogicalType::VARCHAR),
          subcol_idx(0u),
          phys_col_idx(0u) {}
};

struct PathTrieNode {
    int32_t promoted_subcol; // -1 if not a promoted leaf
    std::unordered_map<std::string, std::unique_ptr<PathTrieNode>> children;

    PathTrieNode() : promoted_subcol(-1) {}
};

void InsertTriePath(PathTrieNode &root, const std::vector<std::string> &segments,
                    int32_t subcol_idx) {
    PathTrieNode *cur = &root;
    for (size_t i = 0; i < segments.size(); ++i) {
        auto it = cur->children.find(segments[i]);
        if (it == cur->children.end()) {
            std::unique_ptr<PathTrieNode> child(new PathTrieNode());
            PathTrieNode *raw = child.get();
            cur->children.emplace(segments[i], std::move(child));
            cur = raw;
        } else {
            cur = it->second.get();
        }
    }
    cur->promoted_subcol = subcol_idx;
}

uint32_t ClassifyJsonValMask(yyjson_val *val) {
    if (!val) return TZDB_JSON_TMASK_NULL;
    if (yyjson_is_null(val)) return TZDB_JSON_TMASK_NULL;
    if (yyjson_is_bool(val)) return TZDB_JSON_TMASK_BOOL;
    if (yyjson_is_sint(val)) return TZDB_JSON_TMASK_INT64;
    if (yyjson_is_uint(val)) {
        const uint64_t u = yyjson_get_uint(val);
        if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return TZDB_JSON_TMASK_INT64;
        }
        return TZDB_JSON_TMASK_DOUBLE;
    }
    if (yyjson_is_real(val)) return TZDB_JSON_TMASK_DOUBLE;
    if (yyjson_is_str(val)) return TZDB_JSON_TMASK_STRING;
    if (yyjson_is_obj(val)) return TZDB_JSON_TMASK_OBJECT;
    if (yyjson_is_arr(val)) return TZDB_JSON_TMASK_ARRAY;
    return TZDB_JSON_TMASK_NULL;
}

bool TryExtractInt64Exact(yyjson_val *val, int64_t &out) {
    if (yyjson_is_sint(val)) {
        out = yyjson_get_sint(val);
        return true;
    }
    if (yyjson_is_uint(val)) {
        const uint64_t u = yyjson_get_uint(val);
        if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            out = static_cast<int64_t>(u);
            return true;
        }
    }
    return false;
}

void SampleJsonObjectRecursive(yyjson_val *obj, uint32_t depth, std::string &prefix,
                               std::unordered_map<std::string, DiscoveredPathStats> &stats) {
    if (!obj || !yyjson_is_obj(obj) || depth >= kMaxJsonNestingDepth) {
        return;
    }
    size_t idx = 0u, max_idx = 0u;
    yyjson_val *key = nullptr;
    yyjson_val *val = nullptr;
    yyjson_obj_foreach(obj, idx, max_idx, key, val) {
        const char *kptr = yyjson_get_str(key);
        const size_t klen = yyjson_get_len(key);
        if (!IsPromotableJsonKeySegment(kptr, klen)) {
            continue;
        }
        const size_t old_len = prefix.size();
        prefix.push_back('.');
        prefix.append(kptr, klen);
        if (yyjson_is_obj(val)) {
            SampleJsonObjectRecursive(val, depth + 1u, prefix, stats);
        } else {
            DiscoveredPathStats &st = stats[prefix];
            ++st.total_seen;
            const uint32_t m = ClassifyJsonValMask(val);
            if (m == TZDB_JSON_TMASK_NULL) {
                ++st.null_cnt;
            } else if (m == TZDB_JSON_TMASK_BOOL) {
                ++st.bool_cnt;
            } else if (m == TZDB_JSON_TMASK_INT64) {
                ++st.int64_cnt;
            } else if (m == TZDB_JSON_TMASK_DOUBLE) {
                ++st.double_cnt;
            } else if (m == TZDB_JSON_TMASK_STRING) {
                ++st.string_cnt;
            } else {
                ++st.other_cnt;
            }
        }
        prefix.resize(old_len);
    }
}

std::vector<PromotedPathSpec> SelectPromotedPaths(
    const std::unordered_map<std::string, DiscoveredPathStats> &stats, uint64_t sampled_docs,
    uint32_t max_dynamic_paths, uint32_t first_phys_col_idx) {
    const uint32_t cap = std::min<uint32_t>(
        max_dynamic_paths == 0u ? kDefaultMaxDynamicPaths : max_dynamic_paths,
        kHardMaxDynamicPaths);
    const uint64_t min_hits =
        (sampled_docs <= 10000ULL) ? 1ULL : std::max<uint64_t>(16ULL, sampled_docs / 200ULL);

    struct Candidate {
        std::string path;
        uint64_t dom_count;
        uint8_t tzdb_type;
    };
    std::vector<Candidate> cands;
    cands.reserve(stats.size());

    for (auto it = stats.begin(); it != stats.end(); ++it) {
        const DiscoveredPathStats &st = it->second;
        const uint64_t scalar_non_null = st.bool_cnt + st.int64_cnt + st.double_cnt + st.string_cnt;
        if (scalar_non_null < min_hits) {
            continue;
        }
        uint64_t best_cnt = st.string_cnt;
        uint8_t best_type = TZDB_TYPE_VARCHAR;
        if (st.int64_cnt > best_cnt) {
            best_cnt = st.int64_cnt;
            best_type = TZDB_TYPE_INT64;
        }
        if (st.double_cnt > best_cnt) {
            best_cnt = st.double_cnt;
            best_type = TZDB_TYPE_DOUBLE;
        }
        if (st.bool_cnt > best_cnt) {
            best_cnt = st.bool_cnt;
            best_type = TZDB_TYPE_BOOL;
        }
        // Require dominant scalar type to represent >= 50% of non-null observations.
        if (best_cnt * 2ULL < scalar_non_null + st.other_cnt) {
            continue;
        }
        Candidate c;
        c.path = it->first;
        c.dom_count = best_cnt;
        c.tzdb_type = best_type;
        cands.push_back(std::move(c));
    }

    std::sort(cands.begin(), cands.end(), [](const Candidate &a, const Candidate &b) {
        if (a.dom_count != b.dom_count) {
            return a.dom_count > b.dom_count;
        }
        return a.path < b.path;
    });
    if (cands.size() > cap) {
        cands.resize(cap);
    }

    // Sort deterministically by canonical path so column order is stable across runs.
    std::sort(cands.begin(), cands.end(),
              [](const Candidate &a, const Candidate &b) { return a.path < b.path; });

    std::vector<PromotedPathSpec> out;
    out.reserve(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        std::string norm;
        std::vector<std::string> segs;
        if (!NormalizeSimpleJsonPath(cands[i].path, norm, segs)) {
            continue;
        }
        PromotedPathSpec spec;
        spec.canonical_path = std::move(norm);
        spec.segments = std::move(segs);
        spec.tzdb_type = cands[i].tzdb_type;
        switch (spec.tzdb_type) {
        case TZDB_TYPE_BOOL:
            spec.duckdb_type = LogicalType::BOOLEAN;
            break;
        case TZDB_TYPE_INT64:
            spec.duckdb_type = LogicalType::BIGINT;
            break;
        case TZDB_TYPE_DOUBLE:
            spec.duckdb_type = LogicalType::DOUBLE;
            break;
        default:
            spec.duckdb_type = LogicalType::VARCHAR;
            break;
        }
        spec.subcol_idx = static_cast<uint32_t>(out.size());
        spec.phys_col_idx = first_phys_col_idx + spec.subcol_idx;
        out.push_back(std::move(spec));
    }
    return out;
}

// Per-row scratch buffers for shredding one JSON document against `specs`.
struct RowShredResult {
    std::vector<uint8_t> present;
    std::vector<bool> bool_vals;
    std::vector<int64_t> int64_vals;
    std::vector<double> double_vals;
    std::vector<std::pair<const char *, size_t>> str_slices;
    std::string remainder_json;

    void Reset(size_t num_subcols) {
        present.assign(num_subcols, 0u);
        bool_vals.assign(num_subcols, false);
        int64_vals.assign(num_subcols, 0LL);
        double_vals.assign(num_subcols, 0.0);
        str_slices.assign(num_subcols, std::pair<const char *, size_t>(nullptr, 0u));
        remainder_json.clear();
    }
};

// Recursively shreds `obj` against `trie_node`.
// Returns a newly allocated yyjson_mut_val* object containing unpromoted/exception fields,
// or nullptr if every field under `obj` was cleanly absorbed into promoted subcolumns.
yyjson_mut_val *ShredObjectNode(yyjson_val *obj, const PathTrieNode *trie_node,
                                const std::vector<PromotedPathSpec> &specs,
                                yyjson_mut_doc *mut_doc, RowShredResult &row_out,
                                std::vector<uint8_t> &rg_type_masks) {
    const size_t orig_size = yyjson_obj_size(obj);
    if (orig_size == 0u) {
        // Preserve explicitly empty JSON objects `{}` losslessly.
        return yyjson_mut_obj(mut_doc);
    }

    yyjson_mut_val *rem_obj = nullptr;
    auto ensure_rem = [&]() -> yyjson_mut_val * {
        if (!rem_obj) {
            rem_obj = yyjson_mut_obj(mut_doc);
        }
        return rem_obj;
    };

    size_t idx = 0u, max_idx = 0u;
    yyjson_val *key = nullptr;
    yyjson_val *val = nullptr;
    yyjson_obj_foreach(obj, idx, max_idx, key, val) {
        const char *kptr = yyjson_get_str(key);
        const size_t klen = yyjson_get_len(key);

        const PathTrieNode *child_node = nullptr;
        if (trie_node != nullptr && !trie_node->children.empty()) {
            std::string kstr(kptr, klen);
            auto it = trie_node->children.find(kstr);
            if (it != trie_node->children.end()) {
                child_node = it->second.get();
            }
        }

        if (child_node != nullptr && child_node->promoted_subcol >= 0) {
            const uint32_t sc = static_cast<uint32_t>(child_node->promoted_subcol);
            const PromotedPathSpec &spec = specs[sc];
            const uint32_t tmask = ClassifyJsonValMask(val);
            rg_type_masks[sc] |= static_cast<uint8_t>(tmask & 0x7Fu);

            bool absorbed = false;
            if (row_out.present[sc] == 0u) {
                if (spec.tzdb_type == TZDB_TYPE_VARCHAR && tmask == TZDB_JSON_TMASK_STRING) {
                    row_out.present[sc] = 1u;
                    row_out.str_slices[sc] =
                        std::make_pair(yyjson_get_str(val), yyjson_get_len(val));
                    absorbed = true;
                } else if (spec.tzdb_type == TZDB_TYPE_INT64 && tmask == TZDB_JSON_TMASK_INT64) {
                    int64_t iv = 0LL;
                    if (TryExtractInt64Exact(val, iv)) {
                        row_out.present[sc] = 1u;
                        row_out.int64_vals[sc] = iv;
                        absorbed = true;
                    }
                } else if (spec.tzdb_type == TZDB_TYPE_DOUBLE &&
                           tmask == TZDB_JSON_TMASK_DOUBLE) {
                    row_out.present[sc] = 1u;
                    row_out.double_vals[sc] = yyjson_get_num(val);
                    absorbed = true;
                } else if (spec.tzdb_type == TZDB_TYPE_BOOL && tmask == TZDB_JSON_TMASK_BOOL) {
                    row_out.present[sc] = 1u;
                    row_out.bool_vals[sc] = yyjson_get_bool(val);
                    absorbed = true;
                }
            }
            if (!absorbed) {
                // Keep JSON null, secondary type, object/array, or duplicate key in remainder.
                yyjson_mut_val *mk = yyjson_mut_strn(mut_doc, kptr, klen);
                yyjson_mut_val *mv = yyjson_val_mut_copy(mut_doc, val);
                yyjson_mut_obj_add(ensure_rem(), mk, mv);
            }
            continue;
        }

        if (child_node != nullptr && !child_node->children.empty() && yyjson_is_obj(val)) {
            yyjson_mut_val *sub_rem =
                ShredObjectNode(val, child_node, specs, mut_doc, row_out, rg_type_masks);
            if (sub_rem != nullptr) {
                yyjson_mut_val *mk = yyjson_mut_strn(mut_doc, kptr, klen);
                yyjson_mut_obj_add(ensure_rem(), mk, sub_rem);
            }
            continue;
        }

        // Unpromoted key: copy verbatim into remainder.
        yyjson_mut_val *mk = yyjson_mut_strn(mut_doc, kptr, klen);
        yyjson_mut_val *mv = yyjson_val_mut_copy(mut_doc, val);
        yyjson_mut_obj_add(ensure_rem(), mk, mv);
    }

    return rem_obj;
}

bool ShredParsedDocToRow(yyjson_doc *doc, const char *raw_line, size_t raw_len,
                         const PathTrieNode &trie_root, const std::vector<PromotedPathSpec> &specs,
                         RowShredResult &row_out, std::vector<uint8_t> &rg_type_masks,
                         std::vector<uint8_t> &rg_has_missing) {
    row_out.Reset(specs.size());
    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        // Non-object root JSON document (array, scalar, null): keep verbatim in remainder.
        row_out.remainder_json.assign(raw_line, raw_len);
        for (size_t s = 0; s < specs.size(); ++s) {
            rg_has_missing[s] = 1u;
        }
        return true;
    }

    yyjson_mut_doc *mut_doc = yyjson_mut_doc_new(nullptr);
    yyjson_mut_val *rem_root =
        ShredObjectNode(root, &trie_root, specs, mut_doc, row_out, rg_type_masks);
    if (rem_root != nullptr) {
        yyjson_mut_doc_set_root(mut_doc, rem_root);
        size_t out_len = 0u;
        char *serialized = yyjson_mut_write(mut_doc, YYJSON_WRITE_NOFLAG, &out_len);
        if (serialized != nullptr) {
            row_out.remainder_json.assign(serialized, out_len);
            std::free(serialized);
        } else {
            row_out.remainder_json = "{}";
        }
    } else {
        // Empty string encodes "JSON object with zero remainder keys".
        row_out.remainder_json.clear();
    }
    yyjson_mut_doc_free(mut_doc);

    for (size_t s = 0; s < specs.size(); ++s) {
        if (row_out.present[s] == 0u) {
            rg_has_missing[s] = 1u;
        }
    }
    return true;
}

void WriteShredRowIntoChunk(const RowShredResult &row, const std::vector<PromotedPathSpec> &specs,
                            uint32_t remainder_col_idx, DataChunk &chunk, idx_t row_idx) {
    for (size_t s = 0; s < specs.size(); ++s) {
        Vector &vec = chunk.data[specs[s].phys_col_idx];
        if (row.present[s] == 0u) {
            FlatVector::SetNull(vec, row_idx, true);
            continue;
        }
        FlatVector::SetNull(vec, row_idx, false);
        switch (specs[s].tzdb_type) {
        case TZDB_TYPE_BOOL:
            FlatVector::GetData<bool>(vec)[row_idx] = row.bool_vals[s];
            break;
        case TZDB_TYPE_INT64:
            FlatVector::GetData<int64_t>(vec)[row_idx] = row.int64_vals[s];
            break;
        case TZDB_TYPE_DOUBLE:
            FlatVector::GetData<double>(vec)[row_idx] = row.double_vals[s];
            break;
        default: {
            const char *sp = row.str_slices[s].first;
            const size_t sl = row.str_slices[s].second;
            FlatVector::GetData<string_t>(vec)[row_idx] =
                StringVector::AddString(vec, sp ? sp : "", sl);
            break;
        }
        }
    }
    Vector &rvec = chunk.data[remainder_col_idx];
    FlatVector::SetNull(rvec, row_idx, false);
    FlatVector::GetData<string_t>(rvec)[row_idx] = StringVector::AddString(
        rvec, row.remainder_json.data(), row.remainder_json.size());
}

// Streams complete lines from a FileHandle (auto-detecting .gz / .zst / uncompressed).
template <typename LineCallback>
bool StreamLinesFromFile(FileSystem &fs, const std::string &path, LineCallback on_line,
                         std::string &err) {
    try {
        FileOpenFlags flags = FileFlags::FILE_FLAGS_READ | FileCompressionType::AUTO_DETECT;
        unique_ptr<FileHandle> fh = fs.OpenFile(path, flags);
        if (!fh) {
            err = "failed to open NDJSON file: " + path;
            return false;
        }
        std::vector<char> buf(kNdjsonReadBufBytes);
        std::string carry;
        carry.reserve(4096u);
        for (;;) {
            const int64_t n = fh->Read(buf.data(), static_cast<idx_t>(buf.size()));
            if (n <= 0) {
                break;
            }
            const char *p = buf.data();
            const char *end = p + n;
            while (p < end) {
                const char *nl = static_cast<const char *>(std::memchr(p, '\n', end - p));
                if (nl == nullptr) {
                    if (carry.size() + static_cast<size_t>(end - p) <= kMaxSingleJsonLineBytes) {
                        carry.append(p, static_cast<size_t>(end - p));
                    } else {
                        // Oversized corrupt line; mark carry as invalid until next newline.
                        carry.clear();
                        carry.push_back('\x01');
                    }
                    break;
                }
                const char *line_ptr = nullptr;
                size_t line_len = 0u;
                if (!carry.empty()) {
                    if (carry[0] != '\x01' &&
                        carry.size() + static_cast<size_t>(nl - p) <= kMaxSingleJsonLineBytes) {
                        carry.append(p, static_cast<size_t>(nl - p));
                        line_ptr = carry.data();
                        line_len = carry.size();
                    }
                } else {
                    line_ptr = p;
                    line_len = static_cast<size_t>(nl - p);
                }
                while (line_len > 0u && line_ptr[line_len - 1u] == '\r') {
                    --line_len;
                }
                if (line_ptr != nullptr && line_len > 0u) {
                    if (!on_line(line_ptr, line_len)) {
                        return true;
                    }
                }
                carry.clear();
                p = nl + 1;
            }
        }
        if (!carry.empty() && carry[0] != '\x01') {
            size_t len = carry.size();
            while (len > 0u && carry[len - 1u] == '\r') {
                --len;
            }
            if (len > 0u) {
                (void)on_line(carry.data(), len);
            }
        }
        return true;
    } catch (const std::exception &ex) {
        err = std::string("error reading NDJSON file '") + path + "': " + ex.what();
        return false;
    }
}

bool IsLikelyCompressedNdjsonPath(const std::string &path) {
    const std::string lower = StringUtil::Lower(path);
    return StringUtil::EndsWith(lower, ".gz") || StringUtil::EndsWith(lower, ".gzip") ||
           StringUtil::EndsWith(lower, ".zst") || StringUtil::EndsWith(lower, ".zstd") ||
           StringUtil::EndsWith(lower, ".bz2") || StringUtil::EndsWith(lower, ".xz") ||
           StringUtil::EndsWith(lower, ".lz4");
}

// Streams complete lines whose starting byte offset lies in [range_start, range_end) from an
// uncompressed seekable NDJSON file. Seeking to (range_start - 1) and skipping through the first
// '\n' guarantees an exact partition with zero duplicate or dropped lines across adjacent slices.
template <typename LineCallback>
bool StreamLinesFromFileRange(FileSystem &fs, const std::string &path, uint64_t range_start,
                              uint64_t range_end, LineCallback on_line, std::string &err) {
    if (range_start >= range_end) {
        return true;
    }
    try {
        unique_ptr<FileHandle> fh = fs.OpenFile(path, FileFlags::FILE_FLAGS_READ);
        if (!fh || !fh->CanSeek()) {
            err = "failed to open seekable NDJSON file: " + path;
            return false;
        }
        uint64_t file_pos = (range_start > 0ULL) ? (range_start - 1ULL) : 0ULL;
        fh->Seek(static_cast<idx_t>(file_pos));

        std::vector<char> buf(kNdjsonReadBufBytes);
        std::string carry;
        carry.reserve(4096u);
        bool skipping_first = (range_start > 0ULL);
        uint64_t line_start_pos = file_pos;

        for (;;) {
            const int64_t n = fh->Read(buf.data(), static_cast<idx_t>(buf.size()));
            if (n <= 0) {
                break;
            }
            const char *base = buf.data();
            const char *p = base;
            const char *end = base + n;
            const uint64_t buf_start_pos = file_pos;
            file_pos += static_cast<uint64_t>(n);

            if (skipping_first) {
                const char *nl = static_cast<const char *>(std::memchr(p, '\n', end - p));
                if (nl == nullptr) {
                    if (file_pos >= range_end) {
                        return true;
                    }
                    continue;
                }
                p = nl + 1;
                skipping_first = false;
                line_start_pos = buf_start_pos + static_cast<uint64_t>(p - base);
                if (line_start_pos >= range_end) {
                    return true;
                }
            }

            while (p < end) {
                if (carry.empty()) {
                    line_start_pos = buf_start_pos + static_cast<uint64_t>(p - base);
                    if (line_start_pos >= range_end) {
                        return true;
                    }
                }
                const char *nl = static_cast<const char *>(std::memchr(p, '\n', end - p));
                if (nl == nullptr) {
                    if (carry.size() + static_cast<size_t>(end - p) <= kMaxSingleJsonLineBytes) {
                        carry.append(p, static_cast<size_t>(end - p));
                    } else {
                        carry.clear();
                        carry.push_back('\x01');
                    }
                    break;
                }
                const char *line_ptr = nullptr;
                size_t line_len = 0u;
                if (!carry.empty()) {
                    if (carry[0] != '\x01' &&
                        carry.size() + static_cast<size_t>(nl - p) <= kMaxSingleJsonLineBytes) {
                        carry.append(p, static_cast<size_t>(nl - p));
                        line_ptr = carry.data();
                        line_len = carry.size();
                    }
                } else {
                    line_ptr = p;
                    line_len = static_cast<size_t>(nl - p);
                }
                while (line_len > 0u && line_ptr[line_len - 1u] == '\r') {
                    --line_len;
                }
                if (line_ptr != nullptr && line_len > 0u) {
                    if (!on_line(line_ptr, line_len)) {
                        return true;
                    }
                }
                carry.clear();
                p = nl + 1;
                const uint64_t next_pos = buf_start_pos + static_cast<uint64_t>(p - base);
                if (next_pos >= range_end) {
                    return true;
                }
            }
        }

        if (!skipping_first && !carry.empty() && carry[0] != '\x01' && line_start_pos < range_end) {
            size_t len = carry.size();
            while (len > 0u && carry[len - 1u] == '\r') {
                --len;
            }
            if (len > 0u) {
                (void)on_line(carry.data(), len);
            }
        }
        return true;
    } catch (const std::exception &ex) {
        err = std::string("error reading NDJSON byte range from '") + path + "': " + ex.what();
        return false;
    }
}

void CopyNameTruncated(char dst[TZDB_COL_NAME_MAX], const std::string &src) {
    std::memset(dst, 0, TZDB_COL_NAME_MAX);
    const size_t n = std::min<size_t>(src.size(), TZDB_COL_NAME_MAX - 1u);
    if (n > 0u) {
        std::memcpy(dst, src.data(), n);
    }
}

} // namespace

bool IsPromotableJsonKeySegment(const char *key, size_t len) {
    if (!key || len == 0u || len > 64u) {
        return false;
    }
    for (size_t i = 0; i < len; ++i) {
        const unsigned char ch = static_cast<unsigned char>(key[i]);
        if (ch <= 0x20u || ch == 0x7Fu || ch == '.' || ch == '"' || ch == '\'' || ch == '[' ||
            ch == ']' || ch == '\\' || ch == '*') {
            return false;
        }
    }
    return true;
}

bool NormalizeSimpleJsonPath(const std::string &raw_path, std::string &out_canonical,
                             std::vector<std::string> &out_segments) {
    out_canonical.clear();
    out_segments.clear();
    if (raw_path.empty()) {
        return false;
    }
    size_t pos = 0u;
    if (raw_path[0] == '$') {
        pos = 1u;
        if (pos >= raw_path.size() || raw_path[pos] != '.') {
            return false;
        }
        ++pos;
    }
    if (pos >= raw_path.size()) {
        return false;
    }
    std::string canonical = "$";
    while (pos < raw_path.size()) {
        std::string seg;
        if (raw_path[pos] == '"') {
            ++pos;
            const size_t start = pos;
            while (pos < raw_path.size() && raw_path[pos] != '"') {
                if (raw_path[pos] == '\\') {
                    return false;
                }
                ++pos;
            }
            if (pos >= raw_path.size()) {
                return false;
            }
            seg.assign(raw_path.data() + start, pos - start);
            ++pos;
            if (pos < raw_path.size()) {
                if (raw_path[pos] != '.') {
                    return false;
                }
                ++pos;
                if (pos >= raw_path.size()) {
                    return false;
                }
            }
        } else {
            const size_t dot = raw_path.find('.', pos);
            if (dot == std::string::npos) {
                seg.assign(raw_path.data() + pos, raw_path.size() - pos);
                pos = raw_path.size();
            } else {
                seg.assign(raw_path.data() + pos, dot - pos);
                pos = dot + 1u;
                if (pos >= raw_path.size()) {
                    return false;
                }
            }
        }
        if (!IsPromotableJsonKeySegment(seg.data(), seg.size())) {
            return false;
        }
        canonical.push_back('.');
        canonical.append(seg);
        out_segments.push_back(std::move(seg));
        if (out_segments.size() > kMaxJsonNestingDepth) {
            return false;
        }
    }
    if (out_segments.empty()) {
        return false;
    }
    out_canonical = std::move(canonical);
    return true;
}

std::vector<uint8_t> SerializeTzdbJsonCatalogBlob(
    const std::vector<TzdbJsonLogicalColDesc> &logical_cols,
    const std::vector<TzdbJsonSubcolDesc> &subcols,
    const std::vector<uint8_t> &per_rg_type_masks, const std::string &path_pool,
    uint32_t max_dynamic_paths, uint32_t num_rgs) {
    TzdbJsonCatalogHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = TZDB_JSON_CATALOG_MAGIC;
    hdr.version = TZDB_JSON_CATALOG_VERSION;
    hdr.num_logical_cols = static_cast<uint32_t>(logical_cols.size());
    hdr.num_subcols = static_cast<uint32_t>(subcols.size());
    hdr.path_bytes = static_cast<uint32_t>(path_pool.size());
    hdr.max_dynamic_paths = max_dynamic_paths;
    hdr.num_rgs = num_rgs;

    const size_t lcol_bytes = logical_cols.size() * sizeof(TzdbJsonLogicalColDesc);
    const size_t scol_bytes = subcols.size() * sizeof(TzdbJsonSubcolDesc);
    const size_t mask_raw = static_cast<size_t>(hdr.num_subcols) * static_cast<size_t>(num_rgs);
    const size_t mask_padded = static_cast<size_t>(tzdb_align_up_u64(mask_raw, 8ULL));
    const size_t pool_padded = static_cast<size_t>(tzdb_align_up_u64(path_pool.size(), 8ULL));
    const size_t total =
        sizeof(TzdbJsonCatalogHeader) + lcol_bytes + scol_bytes + mask_padded + pool_padded;

    std::vector<uint8_t> out(total, 0u);
    size_t pos = 0u;
    std::memcpy(out.data() + pos, &hdr, sizeof(hdr));
    pos += sizeof(hdr);
    if (lcol_bytes > 0u) {
        std::memcpy(out.data() + pos, logical_cols.data(), lcol_bytes);
        pos += lcol_bytes;
    }
    if (scol_bytes > 0u) {
        std::memcpy(out.data() + pos, subcols.data(), scol_bytes);
        pos += scol_bytes;
    }
    if (mask_raw > 0u && per_rg_type_masks.size() >= mask_raw) {
        std::memcpy(out.data() + pos, per_rg_type_masks.data(), mask_raw);
    }
    pos += mask_padded;
    if (!path_pool.empty()) {
        std::memcpy(out.data() + pos, path_pool.data(), path_pool.size());
    }
    return out;
}

bool ReconstructJsonDocumentRow(const char *remainder_ptr, size_t remainder_len,
                                bool remainder_is_null,
                                const std::vector<JsonRowSubcolValue> &subcol_vals,
                                std::string &out_json, std::string &err) {
    out_json.clear();
    // Non-object verbatim JSON (array, scalar, literal null).
    if (!remainder_is_null && remainder_len > 0u) {
        size_t ws = 0u;
        while (ws < remainder_len && std::isspace(static_cast<unsigned char>(remainder_ptr[ws]))) {
            ++ws;
        }
        if (ws < remainder_len && remainder_ptr[ws] != '{') {
            out_json.assign(remainder_ptr, remainder_len);
            return true;
        }
    }

    yyjson_mut_doc *mdoc = nullptr;
    yyjson_mut_val *root = nullptr;
    if (!remainder_is_null && remainder_len > 0u) {
        yyjson_doc *idoc = yyjson_read(remainder_ptr, remainder_len, YYJSON_READ_NOFLAG);
        if (!idoc) {
            err = "failed to parse stored JSON remainder chunk";
            return false;
        }
        mdoc = yyjson_doc_mut_copy(idoc, nullptr);
        yyjson_doc_free(idoc);
        if (!mdoc) {
            err = "failed to copy JSON remainder to mutable doc";
            return false;
        }
        root = yyjson_mut_doc_get_root(mdoc);
        if (!root || !yyjson_mut_is_obj(root)) {
            yyjson_mut_doc_free(mdoc);
            out_json.assign(remainder_ptr, remainder_len);
            return true;
        }
    } else {
        mdoc = yyjson_mut_doc_new(nullptr);
        root = yyjson_mut_obj(mdoc);
        yyjson_mut_doc_set_root(mdoc, root);
    }

    for (size_t i = 0; i < subcol_vals.size(); ++i) {
        const JsonRowSubcolValue &sv = subcol_vals[i];
        if (sv.is_null || !sv.path_segments || sv.path_segments->empty()) {
            continue;
        }
        const std::vector<std::string> &segs = *sv.path_segments;
        yyjson_mut_val *cur = root;
        for (size_t d = 0; d + 1u < segs.size(); ++d) {
            const std::string &seg = segs[d];
            yyjson_mut_val *next = yyjson_mut_obj_getn(cur, seg.data(), seg.size());
            if (!next || !yyjson_mut_is_obj(next)) {
                next = yyjson_mut_obj(mdoc);
                yyjson_mut_val *mk = yyjson_mut_strn(mdoc, seg.data(), seg.size());
                yyjson_mut_obj_add(cur, mk, next);
            }
            cur = next;
        }
        const std::string &leaf = segs.back();
        yyjson_mut_val *mk = yyjson_mut_strn(mdoc, leaf.data(), leaf.size());
        yyjson_mut_val *mv = nullptr;
        switch (sv.logical_type) {
        case TZDB_TYPE_BOOL:
            mv = yyjson_mut_bool(mdoc, sv.bool_val);
            break;
        case TZDB_TYPE_INT64:
            mv = yyjson_mut_sint(mdoc, sv.int64_val);
            break;
        case TZDB_TYPE_DOUBLE:
            mv = yyjson_mut_real(mdoc, sv.double_val);
            break;
        default:
            mv = yyjson_mut_strn(mdoc, sv.str_ptr ? sv.str_ptr : "", sv.str_len);
            break;
        }
        yyjson_mut_obj_add(cur, mk, mv);
    }

    size_t out_len = 0u;
    char *serialized = yyjson_mut_write(mdoc, YYJSON_WRITE_NOFLAG, &out_len);
    yyjson_mut_doc_free(mdoc);
    if (!serialized) {
        err = "yyjson_mut_write failed during JSON document reconstruction";
        return false;
    }
    out_json.assign(serialized, out_len);
    std::free(serialized);
    return true;
}

bool WriteNdjsonFilesToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                            const std::string &table_name,
                            const std::vector<std::string> &file_paths,
                            uint32_t outer_codec_pref, uint32_t max_dynamic_paths,
                            bool ignore_errors, TzdbWriteStats &out_stats, std::string &err) {
    if (file_paths.empty()) {
        err = "tqex_write_tzdb_ndjson requires at least one input file";
        return false;
    }

    FileSystem &fs = FileSystem::GetFileSystem(ctx);

    // Phase 1: Sample up to kSampleTargetRows valid documents from the first file(s)
    // to dynamically discover promoted scalar paths (zero hardcoded schema).
    std::unordered_map<std::string, DiscoveredPathStats> sample_stats;
    uint64_t sampled_docs = 0ULL;
    for (size_t fi = 0; fi < file_paths.size() && sampled_docs < kSampleTargetRows; ++fi) {
        std::string prefix = "$";
        auto sample_cb = [&](const char *line, size_t len) -> bool {
            yyjson_doc *doc = yyjson_read(line, len, YYJSON_READ_NOFLAG);
            if (!doc) {
                return true;
            }
            yyjson_val *root = yyjson_doc_get_root(doc);
            if (root && yyjson_is_obj(root)) {
                prefix = "$";
                SampleJsonObjectRecursive(root, 0u, prefix, sample_stats);
            }
            yyjson_doc_free(doc);
            ++sampled_docs;
            return sampled_docs < kSampleTargetRows;
        };
        if (!StreamLinesFromFile(fs, file_paths[fi], sample_cb, err)) {
            return false;
        }
    }

    const uint32_t effective_max_paths =
        (max_dynamic_paths == 0u) ? kDefaultMaxDynamicPaths : max_dynamic_paths;
    std::vector<PromotedPathSpec> specs =
        SelectPromotedPaths(sample_stats, sampled_docs, effective_max_paths, 0u);
    const uint32_t num_subcols = static_cast<uint32_t>(specs.size());
    const uint32_t remainder_col_idx = num_subcols;
    const uint32_t total_phys_cols = num_subcols + 1u;

    PathTrieNode trie_root;
    for (size_t s = 0; s < specs.size(); ++s) {
        InsertTriePath(trie_root, specs[s].segments, static_cast<int32_t>(s));
    }

    TzdbParallelWriteOptions wopts;
    wopts.file_path = tzdb_path;
    wopts.outer_codec_pref = outer_codec_pref;
    wopts.rg_target_rows = 122880u;
    wopts.append = false;
    wopts.emit_agg_stats = TzdbDefaultEmitAggStats();
    wopts.col_names.reserve(total_phys_cols);
    wopts.col_types.reserve(total_phys_cols);
    for (size_t s = 0; s < specs.size(); ++s) {
        wopts.col_names.push_back(specs[s].canonical_path);
        wopts.col_types.push_back(specs[s].duckdb_type);
    }
    wopts.col_names.push_back("__json_remainder");
    wopts.col_types.push_back(LogicalType::VARCHAR);

    TzdbParallelWriter writer;
    if (!writer.Open(wopts, err)) {
        return false;
    }

    const unsigned hw = std::thread::hardware_concurrency();
    size_t max_workers = std::max<size_t>(1u, std::min<size_t>(hw ? hw : 4u, 32u));
    if (const char *env_thr = std::getenv("TQEX_TZDB_LOAD_THREADS")) {
        const long parsed = std::strtol(env_thr, nullptr, 10);
        if (parsed >= 1L && parsed <= 64L) {
            max_workers = static_cast<size_t>(parsed);
        }
    }

    struct NdjsonWorkSlice {
        size_t file_idx;
        uint64_t byte_start;
        uint64_t byte_end;
        bool is_byte_range;
    };
    std::vector<NdjsonWorkSlice> work_slices;
    const uint64_t kParallelSplitThresholdBytes = 16ULL * 1024ULL * 1024ULL;
    for (size_t fi = 0; fi < file_paths.size(); ++fi) {
        bool split_done = false;
        if (max_workers > 1u && !IsLikelyCompressedNdjsonPath(file_paths[fi])) {
            try {
                unique_ptr<FileHandle> fh = fs.OpenFile(file_paths[fi], FileFlags::FILE_FLAGS_READ);
                if (fh && fh->CanSeek()) {
                    const int64_t fsz = fh->GetFileSize();
                    if (fsz >= static_cast<int64_t>(kParallelSplitThresholdBytes)) {
                        const uint64_t total_sz = static_cast<uint64_t>(fsz);
                        const uint64_t target_slices = static_cast<uint64_t>(max_workers) * 4ULL;
                        uint64_t slice_sz = (total_sz + target_slices - 1ULL) / target_slices;
                        slice_sz = std::max<uint64_t>(8ULL * 1024ULL * 1024ULL,
                                                      std::min<uint64_t>(slice_sz, 64ULL * 1024ULL * 1024ULL));
                        for (uint64_t off = 0ULL; off < total_sz; off += slice_sz) {
                            NdjsonWorkSlice sl;
                            sl.file_idx = fi;
                            sl.byte_start = off;
                            sl.byte_end = std::min<uint64_t>(off + slice_sz, total_sz);
                            sl.is_byte_range = true;
                            work_slices.push_back(sl);
                        }
                        split_done = true;
                    }
                }
            } catch (...) {
                split_done = false;
            }
        }
        if (!split_done) {
            NdjsonWorkSlice sl;
            sl.file_idx = fi;
            sl.byte_start = 0ULL;
            sl.byte_end = 0ULL;
            sl.is_byte_range = false;
            work_slices.push_back(sl);
        }
    }

    const size_t num_workers = std::min<size_t>(max_workers, work_slices.size());
    std::atomic<size_t> next_slice(0u);
    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string shared_err;

    struct RgMaskRecord {
        uint32_t rg_idx;
        std::vector<uint8_t> masks;
        std::vector<uint8_t> has_missing;
    };
    std::mutex mask_mu;
    std::vector<RgMaskRecord> rg_records;

    auto set_error = [&](const std::string &m) {
        if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            shared_err = m;
        }
    };

    auto worker_fn = [&]() {
        TzdbLocalRgBuffer local_buf;
        local_buf.Init(writer.col_schemas(), writer.rg_target_rows());
        duckdb::vector<LogicalType> dtypes(wopts.col_types.begin(), wopts.col_types.end());
        DataChunk chunk;
        chunk.Initialize(Allocator::DefaultAllocator(), dtypes);
        idx_t chunk_rows = 0u;

        RowShredResult row_res;
        std::vector<uint8_t> rg_masks(num_subcols, 0u);
        std::vector<uint8_t> rg_missing(num_subcols, 0u);

        auto flush_chunk_to_rg = [&]() -> bool {
            if (chunk_rows == 0u) {
                return true;
            }
            chunk.SetCardinality(chunk_rows);
            local_buf.AppendChunk(chunk);
            chunk.Reset();
            chunk_rows = 0u;
            if (local_buf.ShouldFlush()) {
                uint32_t assigned_rg = 0u;
                std::string lerr;
                if (!writer.FlushLocalRg(local_buf, lerr, &assigned_rg)) {
                    set_error(lerr);
                    return false;
                }
                RgMaskRecord rec;
                rec.rg_idx = assigned_rg;
                rec.masks = rg_masks;
                rec.has_missing = rg_missing;
                {
                    std::lock_guard<std::mutex> lk(mask_mu);
                    rg_records.push_back(std::move(rec));
                }
                std::fill(rg_masks.begin(), rg_masks.end(), 0u);
                std::fill(rg_missing.begin(), rg_missing.end(), 0u);
            }
            return true;
        };

        for (;;) {
            if (failed.load(std::memory_order_acquire)) {
                return;
            }
            const size_t si = next_slice.fetch_add(1u, std::memory_order_relaxed);
            if (si >= work_slices.size()) {
                break;
            }
            const NdjsonWorkSlice &slice = work_slices[si];
            const size_t fi = slice.file_idx;
            std::string lerr;
            auto on_line = [&](const char *line, size_t len) -> bool {
                if (failed.load(std::memory_order_acquire)) {
                    return false;
                }
                yyjson_doc *doc = yyjson_read(line, len, YYJSON_READ_NOFLAG);
                if (!doc) {
                    if (ignore_errors) {
                        return true;
                    }
                    set_error("invalid JSON line in " + file_paths[fi]);
                    return false;
                }
                ShredParsedDocToRow(doc, line, len, trie_root, specs, row_res, rg_masks,
                                    rg_missing);
                WriteShredRowIntoChunk(row_res, specs, remainder_col_idx, chunk, chunk_rows);
                yyjson_doc_free(doc);
                ++chunk_rows;
                if (chunk_rows >= STANDARD_VECTOR_SIZE) {
                    if (!flush_chunk_to_rg()) {
                        return false;
                    }
                }
                return true;
            };
            const bool ok =
                slice.is_byte_range
                    ? StreamLinesFromFileRange(fs, file_paths[fi], slice.byte_start,
                                               slice.byte_end, on_line, lerr)
                    : StreamLinesFromFile(fs, file_paths[fi], on_line, lerr);
            if (!ok) {
                set_error(lerr);
                return;
            }
        }

        if (!failed.load(std::memory_order_acquire)) {
            if (chunk_rows > 0u) {
                chunk.SetCardinality(chunk_rows);
                local_buf.AppendChunk(chunk);
                chunk.Reset();
                chunk_rows = 0u;
            }
            if (local_buf.buffered_rows() > 0u) {
                uint32_t assigned_rg = 0u;
                std::string lerr;
                if (!writer.FlushLocalRg(local_buf, lerr, &assigned_rg)) {
                    set_error(lerr);
                    return;
                }
                RgMaskRecord rec;
                rec.rg_idx = assigned_rg;
                rec.masks = rg_masks;
                rec.has_missing = rg_missing;
                std::lock_guard<std::mutex> lk(mask_mu);
                rg_records.push_back(std::move(rec));
            }
        }
    };

    if (num_workers == 1u) {
        worker_fn();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_workers);
        for (size_t t = 0; t < num_workers; ++t) {
            threads.push_back(std::thread(worker_fn));
        }
        for (size_t t = 0; t < threads.size(); ++t) {
            if (threads[t].joinable()) {
                threads[t].join();
            }
        }
    }

    if (failed.load(std::memory_order_acquire)) {
        err = shared_err;
        return false;
    }

    const uint32_t total_rgs = writer.num_rgs_written();
    std::vector<uint8_t> per_rg_masks(static_cast<size_t>(num_subcols) * total_rgs, 0u);
    std::vector<uint32_t> global_masks(num_subcols, 0u);
    std::vector<uint32_t> subcol_flags(num_subcols, 0u);

    for (size_t i = 0; i < rg_records.size(); ++i) {
        const uint32_t r = rg_records[i].rg_idx;
        if (r >= total_rgs) {
            continue;
        }
        for (uint32_t s = 0u; s < num_subcols; ++s) {
            const uint8_t m = rg_records[i].masks[s];
            per_rg_masks[static_cast<size_t>(s) * total_rgs + r] = m;
            global_masks[s] |= static_cast<uint32_t>(m);
            if (rg_records[i].has_missing[s] != 0u) {
                subcol_flags[s] |= TZDB_JSON_SUBCOL_HAS_MISSING;
            }
        }
    }

    std::string logical_col_name = "j";
    if (!table_name.empty()) {
        try {
            auto entry = Catalog::GetEntry<TableCatalogEntry>(
                ctx, INVALID_CATALOG, DEFAULT_SCHEMA, table_name, OnEntryNotFound::RETURN_NULL);
            if (entry && entry->GetColumns().LogicalColumnCount() == 1u) {
                const auto &col = entry->GetColumns().GetColumn(LogicalIndex(0u));
                if (!col.Name().empty()) {
                    logical_col_name = col.Name();
                }
            }
        } catch (...) {
            // Best-effort catalog lookup; keep default "j" if target table is not yet created.
        }
    }

    std::vector<TzdbJsonLogicalColDesc> lcols(1u);
    std::memset(&lcols[0], 0, sizeof(TzdbJsonLogicalColDesc));
    CopyNameTruncated(lcols[0].name, logical_col_name);
    lcols[0].logical_type = TZDB_TYPE_VARCHAR;
    lcols[0].is_json = 1u;
    lcols[0].nullable = 1u;
    lcols[0].direct_phys_col_idx = remainder_col_idx;
    lcols[0].subcol_begin = 0u;
    lcols[0].subcol_end = num_subcols;

    std::string path_pool;
    std::vector<TzdbJsonSubcolDesc> sdescs(num_subcols);
    for (uint32_t s = 0u; s < num_subcols; ++s) {
        std::memset(&sdescs[s], 0, sizeof(TzdbJsonSubcolDesc));
        sdescs[s].logical_col_idx = 0u;
        sdescs[s].path_offset = static_cast<uint32_t>(path_pool.size());
        sdescs[s].path_len = static_cast<uint32_t>(specs[s].canonical_path.size());
        path_pool.append(specs[s].canonical_path);
        sdescs[s].primary_phys_col_idx = specs[s].phys_col_idx;
        sdescs[s].tag_phys_col_idx = TZDB_JSON_NO_PHYS_COL;
        sdescs[s].overflow_phys_col_idx = TZDB_JSON_NO_PHYS_COL;
        sdescs[s].global_type_mask = global_masks[s];
        sdescs[s].flags = subcol_flags[s];
    }

    writer.SetJsonCatalogBlob(SerializeTzdbJsonCatalogBlob(
        lcols, sdescs, per_rg_masks, path_pool, effective_max_paths, total_rgs));

    uint64_t footer_bytes = 0ULL;
    if (!writer.Finalize(out_stats, &footer_bytes, err)) {
        return false;
    }

    // Register companion path if table_name was provided.
    if (!table_name.empty()) {
        TzdbRegistry::Instance().Invalidate(tzdb_path);
    }
    return true;
}

bool WriteJsonQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                          const std::string &table_name, const std::string &source_sql,
                          uint32_t outer_codec_pref, uint32_t max_dynamic_paths,
                          TzdbWriteStats &out_stats, std::string &err) {
    // Execute source_sql on an internal connection sharing the same database instance,
    // sample initial chunks for JSON column path discovery, then stream through TzdbParallelWriter.
    Connection con(*ctx.db);
    auto res = con.SendQuery(source_sql);
    if (!res || res->HasError()) {
        err = res ? res->GetError() : "failed to execute source_sql";
        return false;
    }

    const vector<string> &names = res->names;
    const vector<LogicalType> &types = res->types;
    if (names.empty()) {
        err = "source_sql returned 0 columns";
        return false;
    }

    std::vector<uint32_t> json_col_indices;
    for (size_t c = 0; c < types.size(); ++c) {
        if (types[c].IsJSONType()) {
            json_col_indices.push_back(static_cast<uint32_t>(c));
        }
    }
    if (json_col_indices.empty()) {
        uint64_t rows = 0ULL, bytes = 0ULL;
        return WriteQueryToTzdb(ctx, tzdb_path, table_name, source_sql, outer_codec_pref, rows,
                                bytes, err, &out_stats);
    }

    // Buffer initial sample chunks (up to kSampleTargetRows) for path discovery.
    std::vector<unique_ptr<DataChunk>> buffered_chunks;
    std::vector<std::unordered_map<std::string, DiscoveredPathStats>> sample_stats(types.size());
    uint64_t sampled_rows = 0ULL;
    bool stream_exhausted = false;

    while (sampled_rows < kSampleTargetRows) {
        auto chunk = res->Fetch();
        if (!chunk || chunk->size() == 0u) {
            stream_exhausted = true;
            break;
        }
        for (size_t ji = 0; ji < json_col_indices.size(); ++ji) {
            const uint32_t jc = json_col_indices[ji];
            UnifiedVectorFormat uf;
            chunk->data[jc].ToUnifiedFormat(chunk->size(), uf);
            const string_t *sdata = UnifiedVectorFormat::GetData<string_t>(uf);
            std::string prefix = "$";
            for (idx_t r = 0; r < chunk->size(); ++r) {
                const idx_t si = uf.sel->get_index(r);
                if (!uf.validity.RowIsValid(si)) {
                    continue;
                }
                const string_t &sv = sdata[si];
                yyjson_doc *doc = yyjson_read(sv.GetData(), sv.GetSize(), YYJSON_READ_NOFLAG);
                if (!doc) {
                    continue;
                }
                yyjson_val *root = yyjson_doc_get_root(doc);
                if (root && yyjson_is_obj(root)) {
                    prefix = "$";
                    SampleJsonObjectRecursive(root, 0u, prefix, sample_stats[jc]);
                }
                yyjson_doc_free(doc);
            }
        }
        sampled_rows += chunk->size();
        buffered_chunks.push_back(std::move(chunk));
    }

    const uint32_t effective_max_paths =
        (max_dynamic_paths == 0u) ? kDefaultMaxDynamicPaths : max_dynamic_paths;

    // Build physical column schema: non-JSON columns first, then per-JSON-column subcolumns + remainder.
    TzdbParallelWriteOptions wopts;
    wopts.file_path = tzdb_path;
    wopts.outer_codec_pref = outer_codec_pref;
    wopts.rg_target_rows = 122880u;
    wopts.append = false;
    wopts.emit_agg_stats = TzdbDefaultEmitAggStats();

    std::vector<TzdbJsonLogicalColDesc> lcols(types.size());
    std::vector<std::vector<PromotedPathSpec>> json_specs(types.size());
    std::vector<std::unique_ptr<PathTrieNode>> json_tries(types.size());
    std::vector<uint32_t> json_rem_phys(types.size(), TZDB_JSON_NO_PHYS_COL);

    uint32_t global_subcol_cursor = 0u;
    for (size_t c = 0; c < types.size(); ++c) {
        std::memset(&lcols[c], 0, sizeof(TzdbJsonLogicalColDesc));
        CopyNameTruncated(lcols[c].name, names[c]);
        lcols[c].nullable = 1u;
        if (!types[c].IsJSONType()) {
            TzdbColSchema tmp_sc;
            if (!LogicalTypeToTzdbSchema(names[c], types[c], tmp_sc, err)) {
                return false;
            }
            lcols[c].logical_type = tmp_sc.logical_type;
            lcols[c].is_json = 0u;
            lcols[c].type_width = tmp_sc.type_width;
            lcols[c].type_scale = tmp_sc.type_scale;
            lcols[c].type_precision = tmp_sc.type_precision;
            lcols[c].direct_phys_col_idx = static_cast<uint32_t>(wopts.col_names.size());
            lcols[c].subcol_begin = global_subcol_cursor;
            lcols[c].subcol_end = global_subcol_cursor;
            wopts.col_names.push_back(names[c]);
            wopts.col_types.push_back(types[c]);
        } else {
            lcols[c].logical_type = TZDB_TYPE_VARCHAR;
            lcols[c].is_json = 1u;
            lcols[c].subcol_begin = global_subcol_cursor;
            const uint32_t first_phys = static_cast<uint32_t>(wopts.col_names.size());
            json_specs[c] = SelectPromotedPaths(sample_stats[c], sampled_rows, effective_max_paths,
                                                first_phys);
            json_tries[c].reset(new PathTrieNode());
            for (size_t s = 0; s < json_specs[c].size(); ++s) {
                InsertTriePath(*json_tries[c], json_specs[c][s].segments, static_cast<int32_t>(s));
                wopts.col_names.push_back(names[c] + "::" + json_specs[c][s].canonical_path);
                wopts.col_types.push_back(json_specs[c][s].duckdb_type);
            }
            const uint32_t rem_phys = static_cast<uint32_t>(wopts.col_names.size());
            json_rem_phys[c] = rem_phys;
            wopts.col_names.push_back(names[c] + "::__json_remainder");
            wopts.col_types.push_back(LogicalType::VARCHAR);
            lcols[c].direct_phys_col_idx = rem_phys;
            global_subcol_cursor += static_cast<uint32_t>(json_specs[c].size());
            lcols[c].subcol_end = global_subcol_cursor;
        }
    }

    TzdbParallelWriter writer;
    if (!writer.Open(wopts, err)) {
        return false;
    }
    TzdbLocalRgBuffer local_buf;
    local_buf.Init(writer.col_schemas(), writer.rg_target_rows());

    duckdb::vector<LogicalType> dtypes(wopts.col_types.begin(), wopts.col_types.end());
    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::DefaultAllocator(), dtypes);

    const uint32_t total_subcols = global_subcol_cursor;
    std::vector<std::vector<uint8_t>> rg_masks_by_jcol(types.size());
    std::vector<std::vector<uint8_t>> rg_missing_by_jcol(types.size());
    for (size_t c = 0; c < types.size(); ++c) {
        rg_masks_by_jcol[c].assign(json_specs[c].size(), 0u);
        rg_missing_by_jcol[c].assign(json_specs[c].size(), 0u);
    }

    std::vector<std::vector<uint8_t>> all_rg_masks;
    std::vector<std::vector<uint8_t>> all_rg_missing;
    RowShredResult row_res;

    auto flush_rg_if_needed = [&](bool force) -> bool {
        if ((force && local_buf.buffered_rows() > 0u) || local_buf.ShouldFlush()) {
            uint32_t assigned_rg = 0u;
            if (!writer.FlushLocalRg(local_buf, err, &assigned_rg)) {
                return false;
            }
            if (assigned_rg >= all_rg_masks.size()) {
                all_rg_masks.resize(assigned_rg + 1u);
                all_rg_missing.resize(assigned_rg + 1u);
            }
            std::vector<uint8_t> flat_m;
            std::vector<uint8_t> flat_miss;
            flat_m.reserve(total_subcols);
            flat_miss.reserve(total_subcols);
            for (size_t c = 0; c < types.size(); ++c) {
                flat_m.insert(flat_m.end(), rg_masks_by_jcol[c].begin(), rg_masks_by_jcol[c].end());
                flat_miss.insert(flat_miss.end(), rg_missing_by_jcol[c].begin(),
                                 rg_missing_by_jcol[c].end());
                std::fill(rg_masks_by_jcol[c].begin(), rg_masks_by_jcol[c].end(), 0u);
                std::fill(rg_missing_by_jcol[c].begin(), rg_missing_by_jcol[c].end(), 0u);
            }
            all_rg_masks[assigned_rg] = std::move(flat_m);
            all_rg_missing[assigned_rg] = std::move(flat_miss);
        }
        return true;
    };

    auto process_input_chunk = [&](DataChunk &in_chunk) -> bool {
        const idx_t n = in_chunk.size();
        if (n == 0u) return true;
        out_chunk.Reset();
        for (size_t c = 0; c < types.size(); ++c) {
            if (!types[c].IsJSONType()) {
                out_chunk.data[lcols[c].direct_phys_col_idx].Reference(in_chunk.data[c]);
                continue;
            }
            UnifiedVectorFormat uf;
            in_chunk.data[c].ToUnifiedFormat(n, uf);
            const string_t *sdata = UnifiedVectorFormat::GetData<string_t>(uf);
            for (idx_t r = 0; r < n; ++r) {
                const idx_t si = uf.sel->get_index(r);
                if (!uf.validity.RowIsValid(si)) {
                    for (size_t s = 0; s < json_specs[c].size(); ++s) {
                        FlatVector::SetNull(out_chunk.data[json_specs[c][s].phys_col_idx], r, true);
                        rg_missing_by_jcol[c][s] = 1u;
                    }
                    FlatVector::SetNull(out_chunk.data[json_rem_phys[c]], r, true);
                    continue;
                }
                const string_t &sv = sdata[si];
                yyjson_doc *doc = yyjson_read(sv.GetData(), sv.GetSize(), YYJSON_READ_NOFLAG);
                if (!doc) {
                    // Malformed raw string: keep verbatim in remainder, NULL all subcols.
                    for (size_t s = 0; s < json_specs[c].size(); ++s) {
                        FlatVector::SetNull(out_chunk.data[json_specs[c][s].phys_col_idx], r, true);
                        rg_missing_by_jcol[c][s] = 1u;
                    }
                    Vector &rvec = out_chunk.data[json_rem_phys[c]];
                    FlatVector::SetNull(rvec, r, false);
                    FlatVector::GetData<string_t>(rvec)[r] =
                        StringVector::AddString(rvec, sv.GetData(), sv.GetSize());
                    continue;
                }
                ShredParsedDocToRow(doc, sv.GetData(), sv.GetSize(), *json_tries[c], json_specs[c],
                                    row_res, rg_masks_by_jcol[c], rg_missing_by_jcol[c]);
                WriteShredRowIntoChunk(row_res, json_specs[c], json_rem_phys[c], out_chunk, r);
                yyjson_doc_free(doc);
            }
        }
        out_chunk.SetCardinality(n);
        local_buf.AppendChunk(out_chunk);
        return flush_rg_if_needed(false);
    };

    for (size_t i = 0; i < buffered_chunks.size(); ++i) {
        if (!process_input_chunk(*buffered_chunks[i])) {
            return false;
        }
    }
    buffered_chunks.clear();

    while (!stream_exhausted) {
        auto chunk = res->Fetch();
        if (!chunk || chunk->size() == 0u) {
            stream_exhausted = true;
            break;
        }
        if (!process_input_chunk(*chunk)) {
            return false;
        }
    }
    if (!flush_rg_if_needed(true)) {
        return false;
    }

    const uint32_t total_rgs = writer.num_rgs_written();
    std::vector<uint8_t> per_rg_masks(static_cast<size_t>(total_subcols) * total_rgs, 0u);
    std::vector<uint32_t> global_masks(total_subcols, 0u);
    std::vector<uint32_t> subcol_flags(total_subcols, 0u);
    for (uint32_t r = 0u; r < total_rgs && r < all_rg_masks.size(); ++r) {
        for (uint32_t s = 0u; s < total_subcols && s < all_rg_masks[r].size(); ++s) {
            const uint8_t m = all_rg_masks[r][s];
            per_rg_masks[static_cast<size_t>(s) * total_rgs + r] = m;
            global_masks[s] |= static_cast<uint32_t>(m);
            if (all_rg_missing[r][s] != 0u) {
                subcol_flags[s] |= TZDB_JSON_SUBCOL_HAS_MISSING;
            }
        }
    }

    std::string path_pool;
    std::vector<TzdbJsonSubcolDesc> sdescs;
    sdescs.reserve(total_subcols);
    uint32_t flat_s = 0u;
    for (size_t c = 0; c < types.size(); ++c) {
        for (size_t k = 0; k < json_specs[c].size(); ++k) {
            TzdbJsonSubcolDesc sd;
            std::memset(&sd, 0, sizeof(sd));
            sd.logical_col_idx = static_cast<uint32_t>(c);
            sd.path_offset = static_cast<uint32_t>(path_pool.size());
            sd.path_len = static_cast<uint32_t>(json_specs[c][k].canonical_path.size());
            path_pool.append(json_specs[c][k].canonical_path);
            sd.primary_phys_col_idx = json_specs[c][k].phys_col_idx;
            sd.tag_phys_col_idx = TZDB_JSON_NO_PHYS_COL;
            sd.overflow_phys_col_idx = TZDB_JSON_NO_PHYS_COL;
            sd.global_type_mask = global_masks[flat_s];
            sd.flags = subcol_flags[flat_s];
            sdescs.push_back(sd);
            ++flat_s;
        }
    }

    writer.SetJsonCatalogBlob(SerializeTzdbJsonCatalogBlob(
        lcols, sdescs, per_rg_masks, path_pool, effective_max_paths, total_rgs));

    uint64_t footer_bytes = 0ULL;
    if (!writer.Finalize(out_stats, &footer_bytes, err)) {
        return false;
    }
    if (!table_name.empty()) {
        TzdbRegistry::Instance().Invalidate(tzdb_path);
    }
    return true;
}

} // namespace tqex
} // namespace duckdb
