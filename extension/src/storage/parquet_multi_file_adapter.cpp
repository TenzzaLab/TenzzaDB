// SPDX-License-Identifier: Apache-2.0
// Multi-file local Parquet compressed storage adapter supporting hive_partitioning,
// union_by_name, virtual multi-file block addressing, and local Iceberg Parquet backing.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/parquet_multi_file_adapter.hpp"

#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/timestamp.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static bool Fail(std::string *out, const std::string &msg) {
    if (out) { *out = msg; }
    return false;
}

static std::string ToLowerAscii(const std::string &s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0u; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

static int HexDigit(char c) {
    if (c >= '0' && c <= '9') { return c - '0'; }
    if (c >= 'a' && c <= 'f') { return 10 + (c - 'a'); }
    if (c >= 'A' && c <= 'F') { return 10 + (c - 'A'); }
    return -1;
}

static std::string UrlDecodeComponent(const std::string &in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0u; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2u < in.size()) {
            const int hi = HexDigit(in[i + 1u]);
            const int lo = HexDigit(in[i + 2u]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2u;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

static uint64_t Fnv1a64Mix(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static bool IsNestedLogicalTypeLocal(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::LIST:
    case LogicalTypeId::STRUCT:
    case LogicalTypeId::MAP:
    case LogicalTypeId::ARRAY:
    case LogicalTypeId::UNION:
        return true;
    default:
        return type.IsNested();
    }
}

static LogicalType InferLogicalTypeFromParquetInfo(const ParquetColumnInfo &col) {
    if (col.is_decimal) {
        const uint8_t p = static_cast<uint8_t>(
            (col.decimal_precision > 0 && col.decimal_precision <= 38) ? col.decimal_precision : 18);
        const uint8_t s = static_cast<uint8_t>(
            (col.decimal_scale >= 0 && col.decimal_scale <= p) ? col.decimal_scale : 0);
        return LogicalType::DECIMAL(p, s);
    }
    switch (col.physical_type) {
    case ParquetPhysicalType::BOOLEAN: return LogicalType::BOOLEAN;
    case ParquetPhysicalType::INT32:   return col.is_signed ? LogicalType::INTEGER : LogicalType::UINTEGER;
    case ParquetPhysicalType::INT64:   return col.is_signed ? LogicalType::BIGINT : LogicalType::UBIGINT;
    case ParquetPhysicalType::FLOAT:   return LogicalType::FLOAT;
    case ParquetPhysicalType::DOUBLE:  return LogicalType::DOUBLE;
    case ParquetPhysicalType::BYTE_ARRAY:
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY:
        return LogicalType::VARCHAR;
    default:
        return LogicalType::INVALID;
    }
}

static bool ArePhysicalAndLogicalTypesCompatible(const ParquetColumnInfo &col,
                                                 const LogicalType &logical_type) {
    if (logical_type.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (IsNestedLogicalTypeLocal(logical_type)) {
        return false;
    }
    const PhysicalType dst_pt = logical_type.InternalType();
    switch (col.physical_type) {
    case ParquetPhysicalType::BOOLEAN:
        return dst_pt == PhysicalType::BOOL;
    case ParquetPhysicalType::INT32:
        return dst_pt == PhysicalType::INT8 || dst_pt == PhysicalType::INT16 ||
               dst_pt == PhysicalType::INT32 || dst_pt == PhysicalType::INT64 ||
               dst_pt == PhysicalType::UINT8 || dst_pt == PhysicalType::UINT16 ||
               dst_pt == PhysicalType::UINT32 || dst_pt == PhysicalType::UINT64 ||
               dst_pt == PhysicalType::INT128;
    case ParquetPhysicalType::INT64:
        return dst_pt == PhysicalType::INT64 || dst_pt == PhysicalType::UINT64 ||
               dst_pt == PhysicalType::INT128;
    case ParquetPhysicalType::FLOAT:
        return dst_pt == PhysicalType::FLOAT || dst_pt == PhysicalType::DOUBLE;
    case ParquetPhysicalType::DOUBLE:
        return dst_pt == PhysicalType::DOUBLE;
    case ParquetPhysicalType::BYTE_ARRAY:
        if (col.is_decimal || logical_type.id() == LogicalTypeId::DECIMAL) {
            return dst_pt == PhysicalType::INT16 || dst_pt == PhysicalType::INT32 ||
                   dst_pt == PhysicalType::INT64 || dst_pt == PhysicalType::INT128;
        }
        return dst_pt == PhysicalType::VARCHAR;
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY:
        if (col.is_decimal || logical_type.id() == LogicalTypeId::DECIMAL) {
            return dst_pt == PhysicalType::INT16 || dst_pt == PhysicalType::INT32 ||
                   dst_pt == PhysicalType::INT64 || dst_pt == PhysicalType::INT128;
        }
        return dst_pt == PhysicalType::VARCHAR;
    default:
        return false;
    }
}

static bool ParseHiveValueToLogicalType(const std::string &raw_val, const LogicalType &target_type,
                                        Value &val_out, std::string *fail_reason) {
    const std::string decoded = UrlDecodeComponent(raw_val);
    const std::string low = ToLowerAscii(decoded);
    if (low == "null") {
        val_out = Value(target_type);
        return true;
    }
    if (target_type.id() == LogicalTypeId::VARCHAR || target_type.id() == LogicalTypeId::BLOB) {
        val_out = Value(decoded);
        return true;
    }
    if (decoded.empty()) {
        val_out = Value(target_type);
        return true;
    }
    try {
        val_out = Value(decoded).DefaultCastAs(target_type);
        return true;
    } catch (const std::exception &ex) {
        return Fail(fail_reason,
                    "failed to cast hive partition value '" + decoded + "' to " +
                        target_type.ToString() + ": " + ex.what());
    }
}

static bool ExtractNumericFromConstantValue(const Value &v, const LogicalType &type,
                                            bool &is_floating_out, int64_t &i64_out,
                                            double &f64_out) {
    is_floating_out = false;
    i64_out = 0;
    f64_out = 0.0;
    if (v.IsNull()) {
        return false;
    }
    switch (type.InternalType()) {
    case PhysicalType::BOOL:
        i64_out = BooleanValue::Get(v) ? 1 : 0;
        return true;
    case PhysicalType::INT8:
        i64_out = static_cast<int64_t>(TinyIntValue::Get(v));
        return true;
    case PhysicalType::INT16:
        i64_out = static_cast<int64_t>(SmallIntValue::Get(v));
        return true;
    case PhysicalType::INT32:
        i64_out = static_cast<int64_t>(IntegerValue::Get(v));
        return true;
    case PhysicalType::INT64:
        i64_out = BigIntValue::Get(v);
        return true;
    case PhysicalType::UINT8:
        i64_out = static_cast<int64_t>(UTinyIntValue::Get(v));
        return true;
    case PhysicalType::UINT16:
        i64_out = static_cast<int64_t>(USmallIntValue::Get(v));
        return true;
    case PhysicalType::UINT32:
        i64_out = static_cast<int64_t>(UIntegerValue::Get(v));
        return true;
    case PhysicalType::UINT64: {
        const uint64_t u = UBigIntValue::Get(v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        i64_out = static_cast<int64_t>(u);
        return true;
    }
    case PhysicalType::FLOAT: {
        const float f = FloatValue::Get(v);
        if (std::isnan(f)) { return false; }
        is_floating_out = true;
        f64_out = static_cast<double>(f);
        return true;
    }
    case PhysicalType::DOUBLE: {
        const double d = DoubleValue::Get(v);
        if (std::isnan(d)) { return false; }
        is_floating_out = true;
        f64_out = d;
        return true;
    }
    default:
        return false;
    }
}

struct MultiFileConstantPinGuard : public StoragePinGuard {
    std::string str_bytes;
    uint32_t str_offsets[2];
    MultiFileConstantPinGuard() {
        str_offsets[0] = 0u;
        str_offsets[1] = 0u;
    }
};

} // namespace

std::map<std::string, std::string> ParseHivePartitionsFromLocalPath(const std::string &file_path) {
    std::map<std::string, std::string> result;
    size_t seg_start = 0u;
    size_t eq_pos = std::string::npos;
    bool candidate = true;

    for (size_t i = 0u; i < file_path.size(); ++i) {
        const char ch = file_path[i];
        if (ch == '?' || ch == '\n') {
            candidate = false;
        }
        if (ch == '/' || ch == '\\') {
            if (candidate && eq_pos != std::string::npos && eq_pos > seg_start) {
                const std::string key = UrlDecodeComponent(
                    file_path.substr(seg_start, eq_pos - seg_start));
                const std::string val = file_path.substr(eq_pos + 1u, i - eq_pos - 1u);
                if (!key.empty()) {
                    // Innermost directory wins if a key repeats, matching standard Hive paths.
                    result[key] = val;
                }
            }
            seg_start = i + 1u;
            eq_pos = std::string::npos;
            candidate = true;
        } else if (ch == '=') {
            if (eq_pos != std::string::npos) {
                candidate = false;
            } else {
                eq_pos = i;
            }
        }
    }
    return result;
}

ParquetMultiFileAdapter::ParquetMultiFileAdapter()
    : backend_kind_(StorageBackendKind::PARQUET),
      table_identity_hash_(0ULL),
      total_row_count_(0ULL) {}

ParquetMultiFileAdapter::~ParquetMultiFileAdapter() {}

IoTransportKind ParquetMultiFileAdapter::TransportKind() const {
    return files_.empty() ? IoTransportKind::PREAD : files_[0]->TransportKind();
}

std::shared_ptr<ParquetDirectAdapter> ParquetMultiFileAdapter::GetFileAdapter(
    size_t file_idx) const {
    return (file_idx < files_.size()) ? files_[file_idx] : std::shared_ptr<ParquetDirectAdapter>();
}

bool ParquetMultiFileAdapter::ResolveBlockToFileRowGroup(uint32_t block_idx, size_t &file_idx_out,
                                                         uint32_t &local_rg_out) const {
    if (block_idx >= blocks_.size()) {
        return false;
    }
    file_idx_out = blocks_[block_idx].file_idx;
    local_rg_out = blocks_[block_idx].local_rg_idx;
    return true;
}

bool ParquetMultiFileAdapter::GetBlockFileRowOrigin(uint32_t block_idx, size_t &file_idx_out,
                                                    uint64_t &local_row_start_out) const {
    if (block_idx >= blocks_.size()) {
        return false;
    }
    file_idx_out = blocks_[block_idx].file_idx;
    local_row_start_out = blocks_[block_idx].local_row_start;
    return true;
}

bool ParquetMultiFileAdapter::GetColumnMapping(size_t file_idx, uint32_t logical_col_idx,
                                               MultiFileColumnMapping &out) const {
    if (file_idx >= file_col_maps_.size() || logical_col_idx >= file_col_maps_[file_idx].size()) {
        return false;
    }
    out = file_col_maps_[file_idx][logical_col_idx];
    return true;
}

std::shared_ptr<ParquetMultiFileAdapter> ParquetMultiFileAdapter::OpenWithSchema(
    const std::vector<std::string> &local_file_paths,
    const std::vector<std::string> &logical_names,
    const std::vector<LogicalType> &logical_types,
    const std::vector<bool> &is_hive_column,
    bool hive_partitioning,
    bool union_by_name,
    const std::vector<idx_t> &projected_col_ids,
    std::shared_ptr<AsyncIoTransport> transport,
    StorageBackendKind backend_kind,
    std::string *fail_reason) {
    typedef std::shared_ptr<ParquetMultiFileAdapter> Ptr;

    if (logical_names.size() != logical_types.size()) {
        Fail(fail_reason, "logical column names/types length mismatch");
        return Ptr();
    }
    for (size_t c = 0u; c < logical_types.size(); ++c) {
        if (IsNestedLogicalTypeLocal(logical_types[c])) {
            Fail(fail_reason, "nested column type is ineligible: " + logical_types[c].ToString());
            return Ptr();
        }
    }

    std::vector<bool> check_col(logical_names.size(), projected_col_ids.empty());
    for (size_t i = 0u; i < projected_col_ids.size(); ++i) {
        if (projected_col_ids[i] >= logical_names.size()) {
            Fail(fail_reason, "projected column index out of bounds");
            return Ptr();
        }
        check_col[static_cast<size_t>(projected_col_ids[i])] = true;
    }

    Ptr multi(new ParquetMultiFileAdapter());
    multi->backend_kind_ = backend_kind;
    multi->logical_names_ = logical_names;
    multi->logical_types_ = logical_types;

    std::shared_ptr<AsyncIoTransport> io = transport;
    if (!io && !local_file_paths.empty()) {
        io = CreateBestAsyncIoTransport(local_file_paths[0]);
    }

    uint64_t id_hash = 14695981039346656037ULL;
    const uint8_t bkind_u8 = static_cast<uint8_t>(backend_kind);
    const uint8_t flags_u8 =
        static_cast<uint8_t>((hive_partitioning ? 1u : 0u) | (union_by_name ? 2u : 0u));
    id_hash = Fnv1a64Mix(id_hash, &bkind_u8, sizeof(bkind_u8));
    id_hash = Fnv1a64Mix(id_hash, &flags_u8, sizeof(flags_u8));
    for (size_t c = 0u; c < logical_names.size(); ++c) {
        id_hash = Fnv1a64Mix(id_hash, logical_names[c].data(), logical_names[c].size());
    }

    multi->files_.reserve(local_file_paths.size());
    multi->file_col_maps_.resize(local_file_paths.size());

    uint64_t global_row_cursor = 0ULL;
    for (size_t fi = 0u; fi < local_file_paths.size(); ++fi) {
        if (IsRemoteOrUnsupportedParquetPath(local_file_paths[fi], fail_reason)) {
            return Ptr();
        }
        std::shared_ptr<ParquetDirectAdapter> file_adapter =
            ParquetDirectAdapter::Open(local_file_paths[fi], io, fail_reason);
        if (!file_adapter) {
            if (fail_reason && fail_reason->empty()) {
                *fail_reason = "ParquetDirectAdapter::Open failed for: " + local_file_paths[fi];
            }
            return Ptr();
        }
        multi->files_.push_back(file_adapter);

        const uint64_t fh = file_adapter->GetTableIdentityHash();
        id_hash = Fnv1a64Mix(id_hash, &fh, sizeof(fh));

        // Build name -> physical column index map (exact + case-insensitive).
        std::unordered_map<std::string, uint32_t> exact_map;
        std::unordered_map<std::string, uint32_t> lower_map;
        const uint32_t phys_cnt = file_adapter->GetColumnCount();
        for (uint32_t pc = 0u; pc < phys_cnt; ++pc) {
            const ParquetColumnInfo *ci = file_adapter->GetColumnInfo(pc);
            if (!ci) { continue; }
            exact_map[ci->name] = pc;
            const std::string low = ToLowerAscii(ci->name);
            if (lower_map.find(low) == lower_map.end()) {
                lower_map[low] = pc;
            }
        }

        // Parse Hive partition key=val map for this file path when enabled.
        std::map<std::string, std::string> hive_raw;
        std::unordered_map<std::string, std::string> hive_lower;
        if (hive_partitioning) {
            hive_raw = ParseHivePartitionsFromLocalPath(local_file_paths[fi]);
            for (std::map<std::string, std::string>::const_iterator it = hive_raw.begin();
                 it != hive_raw.end(); ++it) {
                hive_lower[ToLowerAscii(it->first)] = it->second;
            }
        }

        std::vector<MultiFileColumnMapping> &col_map = multi->file_col_maps_[fi];
        col_map.resize(logical_names.size());

        for (size_t lc = 0u; lc < logical_names.size(); ++lc) {
            const bool explicit_hive = (lc < is_hive_column.size()) && is_hive_column[lc];
            const std::string &lname = logical_names[lc];
            const std::string llow = ToLowerAscii(lname);
            const LogicalType &ltype = logical_types[lc];

            if (explicit_hive && hive_partitioning) {
                std::map<std::string, std::string>::const_iterator hit = hive_raw.find(lname);
                std::string raw_val;
                bool found_hive = false;
                if (hit != hive_raw.end()) {
                    raw_val = hit->second;
                    found_hive = true;
                } else {
                    std::unordered_map<std::string, std::string>::const_iterator hlit =
                        hive_lower.find(llow);
                    if (hlit != hive_lower.end()) {
                        raw_val = hlit->second;
                        found_hive = true;
                    }
                }
                col_map[lc].kind = MultiFileColumnSourceKind::HIVE_CONSTANT;
                if (!found_hive) {
                    col_map[lc].hive_value = Value(ltype);
                } else if (!ParseHiveValueToLogicalType(raw_val, ltype, col_map[lc].hive_value,
                                                        fail_reason)) {
                    return Ptr();
                }
                continue;
            }

            // Look up physical column in this Parquet file.
            bool found_phys = false;
            uint32_t phys_idx = 0u;
            std::unordered_map<std::string, uint32_t>::const_iterator eit = exact_map.find(lname);
            if (eit != exact_map.end()) {
                found_phys = true;
                phys_idx = eit->second;
            } else {
                std::unordered_map<std::string, uint32_t>::const_iterator lit =
                    lower_map.find(llow);
                if (lit != lower_map.end()) {
                    found_phys = true;
                    phys_idx = lit->second;
                }
            }

            if (found_phys) {
                if (check_col[lc]) {
                    if (!file_adapter->IsColumnEligible(phys_idx, fail_reason)) {
                        return Ptr();
                    }
                    const ParquetColumnInfo *ci = file_adapter->GetColumnInfo(phys_idx);
                    if (!ci || !ArePhysicalAndLogicalTypesCompatible(*ci, ltype)) {
                        Fail(fail_reason,
                             "incompatible Parquet physical type for column '" + lname + "' in " +
                                 local_file_paths[fi]);
                        return Ptr();
                    }
                }
                col_map[lc].kind = MultiFileColumnSourceKind::PHYSICAL;
                col_map[lc].phys_col_idx = phys_idx;
                continue;
            }

            // Fallback to Hive partition key if present on path and hive_partitioning enabled.
            if (hive_partitioning) {
                std::unordered_map<std::string, std::string>::const_iterator hlit =
                    hive_lower.find(llow);
                if (hlit != hive_lower.end()) {
                    col_map[lc].kind = MultiFileColumnSourceKind::HIVE_CONSTANT;
                    if (!ParseHiveValueToLogicalType(hlit->second, ltype, col_map[lc].hive_value,
                                                     fail_reason)) {
                        return Ptr();
                    }
                    continue;
                }
            }

            // Column absent in this file: synthesize ALL_NULL under union_by_name or when
            // unprojected (!check_col[lc]), matching DuckDB 1.3.0 multi-file projection rules;
            // fail closed if a projected column is missing without union_by_name.
            if (union_by_name || !check_col[lc]) {
                col_map[lc].kind = MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL;
                col_map[lc].hive_value = Value(ltype);
            } else {
                Fail(fail_reason,
                     "column '" + lname + "' missing in parquet file without union_by_name: " +
                         local_file_paths[fi]);
                return Ptr();
            }
        }

        // Register virtual blocks for every RowGroup in this file.
        const uint32_t n_rgs = file_adapter->GetBlockCount();
        for (uint32_t rg = 0u; rg < n_rgs; ++rg) {
            StorageBlockStats rg_st;
            uint64_t local_rs = 0ULL;
            uint32_t rg_rows = 0u;
            if (phys_cnt > 0u && file_adapter->GetBlockStats(rg, 0u, rg_st)) {
                local_rs = rg_st.row_start;
                rg_rows = rg_st.row_count;
            }
            VirtualBlock vb;
            vb.file_idx = fi;
            vb.local_rg_idx = rg;
            vb.global_row_start = global_row_cursor;
            vb.local_row_start = local_rs;
            vb.row_count = rg_rows;
            multi->blocks_.push_back(vb);
            global_row_cursor += static_cast<uint64_t>(rg_rows);
        }
    }

    multi->total_row_count_ = global_row_cursor;
    multi->table_identity_hash_ = id_hash;
    return multi;
}

std::shared_ptr<ParquetMultiFileAdapter> ParquetMultiFileAdapter::OpenFromMultiFileBindData(
    const MultiFileBindData &bind_data,
    const std::vector<std::string> &local_file_paths,
    const std::vector<idx_t> &projected_col_ids,
    std::shared_ptr<AsyncIoTransport> transport,
    std::string *fail_reason) {
    const size_t ncols = std::min(bind_data.names.size(), bind_data.types.size());
    std::vector<std::string> names;
    std::vector<LogicalType> types;
    names.reserve(ncols);
    types.reserve(ncols);
    for (size_t c = 0u; c < ncols; ++c) {
        names.push_back(bind_data.names[c]);
        types.push_back(bind_data.types[c]);
    }

    const bool hive = bind_data.file_options.hive_partitioning ||
                      !bind_data.reader_bind.hive_partitioning_indexes.empty();
    const bool union_name =
        bind_data.file_options.union_by_name || !bind_data.union_readers.empty();

    std::vector<bool> is_hive(ncols, false);
    for (size_t i = 0u; i < bind_data.reader_bind.hive_partitioning_indexes.size(); ++i) {
        const idx_t hidx = bind_data.reader_bind.hive_partitioning_indexes[i].index;
        if (hidx < ncols) {
            is_hive[static_cast<size_t>(hidx)] = true;
        }
    }

    return OpenWithSchema(local_file_paths, names, types, is_hive, hive, union_name,
                          projected_col_ids, transport, StorageBackendKind::PARQUET, fail_reason);
}

std::shared_ptr<ParquetMultiFileAdapter> ParquetMultiFileAdapter::OpenFiles(
    const std::vector<std::string> &local_file_paths,
    bool hive_partitioning,
    bool union_by_name,
    std::shared_ptr<AsyncIoTransport> transport,
    std::string *fail_reason) {
    typedef std::shared_ptr<ParquetMultiFileAdapter> Ptr;
    if (local_file_paths.empty()) {
        Fail(fail_reason, "no parquet files provided");
        return Ptr();
    }
    std::shared_ptr<AsyncIoTransport> io =
        transport ? transport : CreateBestAsyncIoTransport(local_file_paths[0]);

    std::vector<std::string> names;
    std::vector<LogicalType> types;
    std::vector<bool> is_hive;
    std::unordered_map<std::string, size_t> seen_lower;

    const size_t inspect_count = union_by_name ? local_file_paths.size() : 1u;
    for (size_t fi = 0u; fi < inspect_count; ++fi) {
        std::shared_ptr<ParquetDirectAdapter> ad =
            ParquetDirectAdapter::Open(local_file_paths[fi], io, fail_reason);
        if (!ad) {
            return Ptr();
        }
        const uint32_t nc = ad->GetColumnCount();
        for (uint32_t c = 0u; c < nc; ++c) {
            const ParquetColumnInfo *ci = ad->GetColumnInfo(c);
            if (!ci) { continue; }
            const std::string low = ToLowerAscii(ci->name);
            if (seen_lower.find(low) != seen_lower.end()) {
                continue;
            }
            const LogicalType lt = InferLogicalTypeFromParquetInfo(*ci);
            if (lt.id() == LogicalTypeId::INVALID) {
                Fail(fail_reason, "unsupported physical type on column: " + ci->name);
                return Ptr();
            }
            seen_lower[low] = names.size();
            names.push_back(ci->name);
            types.push_back(lt);
            is_hive.push_back(false);
        }
    }

    if (hive_partitioning) {
        std::vector<std::string> hive_keys;
        std::unordered_map<std::string, bool> hive_all_int;
        std::unordered_map<std::string, bool> hive_has_non_null;
        for (size_t fi = 0u; fi < local_file_paths.size(); ++fi) {
            const std::map<std::string, std::string> parts =
                ParseHivePartitionsFromLocalPath(local_file_paths[fi]);
            for (std::map<std::string, std::string>::const_iterator it = parts.begin();
                 it != parts.end(); ++it) {
                const std::string low = ToLowerAscii(it->first);
                if (seen_lower.find(low) == seen_lower.end()) {
                    seen_lower[low] = names.size();
                    names.push_back(it->first);
                    types.push_back(LogicalType::VARCHAR);
                    is_hive.push_back(true);
                    hive_keys.push_back(low);
                    hive_all_int[low] = true;
                    hive_has_non_null[low] = false;
                }
                if (hive_all_int.find(low) != hive_all_int.end()) {
                    const std::string decoded = UrlDecodeComponent(it->second);
                    const std::string dlow = ToLowerAscii(decoded);
                    if (dlow == "null") {
                        continue;
                    }
                    hive_has_non_null[low] = true;
                    if (hive_all_int[low]) {
                        char *endp = nullptr;
                        errno = 0;
                        (void)std::strtoll(decoded.c_str(), &endp, 10);
                        if (decoded.empty() || errno != 0 || !endp || *endp != '\0') {
                            hive_all_int[low] = false;
                        }
                    }
                }
            }
        }
        for (size_t hi = 0u; hi < hive_keys.size(); ++hi) {
            const std::string &low = hive_keys[hi];
            if (hive_all_int[low] && hive_has_non_null[low]) {
                types[seen_lower[low]] = LogicalType::BIGINT;
            }
        }
    }

    return OpenWithSchema(local_file_paths, names, types, is_hive, hive_partitioning,
                          union_by_name, std::vector<idx_t>(), io, StorageBackendKind::PARQUET,
                          fail_reason);
}

bool ParquetMultiFileAdapter::GetBlockStats(uint32_t block_idx, uint32_t col_idx,
                                            StorageBlockStats &out) const {
    out = StorageBlockStats();
    if (block_idx >= blocks_.size() || col_idx >= logical_names_.size()) {
        return false;
    }
    const VirtualBlock &vb = blocks_[block_idx];
    const MultiFileColumnMapping &m = file_col_maps_[vb.file_idx][col_idx];

    if (m.kind == MultiFileColumnSourceKind::PHYSICAL) {
        if (!files_[vb.file_idx]->GetBlockStats(vb.local_rg_idx, m.phys_col_idx, out)) {
            return false;
        }
        out.row_start = vb.global_row_start;
        return true;
    }

    out.row_start = vb.global_row_start;
    out.row_count = vb.row_count;
    out.committed_exact = true;
    const LogicalType &lt = logical_types_[col_idx];
    out.is_floating =
        (lt.InternalType() == PhysicalType::FLOAT || lt.InternalType() == PhysicalType::DOUBLE);

    if (m.kind == MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL || m.hive_value.IsNull()) {
        out.has_null = (vb.row_count > 0u);
        out.all_null = (vb.row_count > 0u);
        out.has_min_max = false;
        return true;
    }

    // HIVE_CONSTANT non-NULL value: exact single-point ZoneMap for zero-I/O partition pruning.
    out.has_null = false;
    out.all_null = false;
    bool is_flt = false;
    int64_t iv = 0;
    double fv = 0.0;
    if (ExtractNumericFromConstantValue(m.hive_value, lt, is_flt, iv, fv)) {
        out.has_min_max = true;
        out.is_floating = is_flt;
        if (is_flt) {
            out.min_f64 = fv;
            out.max_f64 = fv;
        } else {
            out.min_i64 = iv;
            out.max_i64 = iv;
        }
    }
    return true;
}

bool ParquetMultiFileAdapter::GetColumnBlockCodec(uint32_t block_idx, uint32_t col_idx,
                                                  TenzzaBlockCodecKind &codec_out,
                                                  std::string *fail_reason) const {
    codec_out = TENZZA_CODEC_NONE;
    if (block_idx >= blocks_.size() || col_idx >= logical_names_.size()) {
        return Fail(fail_reason, "multi-file parquet block or column index out of range");
    }
    const VirtualBlock &vb = blocks_[block_idx];
    const MultiFileColumnMapping &m = file_col_maps_[vb.file_idx][col_idx];
    if (m.kind != MultiFileColumnSourceKind::PHYSICAL) {
        codec_out = TENZZA_CODEC_NONE;
        return true;
    }
    return files_[vb.file_idx]->GetColumnBlockCodec(vb.local_rg_idx, m.phys_col_idx, codec_out,
                                                    fail_reason);
}

void ParquetMultiFileAdapter::BuildSyntheticChunk(const VirtualBlock &blk, uint32_t logical_col,
                                                  const MultiFileColumnMapping &mapping,
                                                  StorageChunkView &chunk) const {
    chunk = StorageChunkView();
    const LogicalType &lt = logical_types_[logical_col];
    chunk.row_start = blk.global_row_start;
    chunk.row_count = blk.row_count;
    chunk.encoding = StorageEncodingTag::CONSTANT;
    chunk.outer_codec = TENZZA_CODEC_NONE;
    chunk.is_floating =
        (lt.InternalType() == PhysicalType::FLOAT || lt.InternalType() == PhysicalType::DOUBLE);
    chunk.is_signed = !(lt.InternalType() == PhysicalType::UINT8 ||
                        lt.InternalType() == PhysicalType::UINT16 ||
                        lt.InternalType() == PhysicalType::UINT32 ||
                        lt.InternalType() == PhysicalType::UINT64 ||
                        lt.InternalType() == PhysicalType::BOOL);
    switch (lt.InternalType()) {
    case PhysicalType::BOOL:
    case PhysicalType::INT8:
    case PhysicalType::UINT8:   chunk.value_width_bytes = 1u; break;
    case PhysicalType::INT16:
    case PhysicalType::UINT16:  chunk.value_width_bytes = 2u; break;
    case PhysicalType::INT32:
    case PhysicalType::UINT32:
    case PhysicalType::FLOAT:   chunk.value_width_bytes = 4u; break;
    case PhysicalType::INT64:
    case PhysicalType::UINT64:
    case PhysicalType::DOUBLE:  chunk.value_width_bytes = 8u; break;
    case PhysicalType::INT128:  chunk.value_width_bytes = 16u; break;
    default:                    chunk.value_width_bytes = 0u; break;
    }

    if (mapping.kind == MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL ||
        mapping.hive_value.IsNull()) {
        chunk.validity.encoding = StorageValidityEncoding::ALL_NULL;
        chunk.seg_has_null = true;
        return;
    }

    chunk.validity.encoding = StorageValidityEncoding::ALL_VALID;
    chunk.seg_has_null = false;

    if (lt.InternalType() == PhysicalType::VARCHAR) {
        std::shared_ptr<MultiFileConstantPinGuard> guard(new MultiFileConstantPinGuard());
        guard->str_bytes = StringValue::Get(mapping.hive_value);
        guard->str_offsets[0] = 0u;
        guard->str_offsets[1] = static_cast<uint32_t>(guard->str_bytes.size());
        chunk.idx_ptr = guard->str_offsets;
        chunk.idx_count = 2u;
        chunk.bytes_ptr = reinterpret_cast<const uint8_t *>(guard->str_bytes.data());
        chunk.bytes_len = static_cast<uint32_t>(guard->str_bytes.size());
        chunk.data_ptr = chunk.bytes_ptr;
        chunk.data_bytes = chunk.bytes_len;
        chunk.uncompressed_bytes = chunk.bytes_len;
        chunk.pin_handle = guard;
        return;
    }

    bool is_flt = false;
    int64_t iv = 0;
    double fv = 0.0;
    if (ExtractNumericFromConstantValue(mapping.hive_value, lt, is_flt, iv, fv)) {
        if (is_flt) {
            if (lt.InternalType() == PhysicalType::FLOAT) {
                const float f32 = static_cast<float>(fv);
                uint32_t bits = 0u;
                std::memcpy(&bits, &f32, 4u);
                chunk.const_i64 = static_cast<int64_t>(bits);
            } else {
                std::memcpy(&chunk.const_i64, &fv, sizeof(int64_t));
            }
        } else {
            chunk.const_i64 = iv;
        }
    } else if (lt.InternalType() == PhysicalType::UINT64) {
        const uint64_t u = UBigIntValue::Get(mapping.hive_value);
        std::memcpy(&chunk.const_i64, &u, sizeof(int64_t));
    }
}

bool ParquetMultiFileAdapter::PinCompressedSegment(uint32_t block_idx, uint32_t col_idx,
                                                   std::vector<StorageChunkView> &out_chunks,
                                                   std::string *fail_reason) const {
    out_chunks.clear();
    std::vector<std::pair<uint32_t, uint32_t> > single;
    single.push_back(std::make_pair(block_idx, col_idx));
    std::vector<std::vector<StorageChunkView> > per_pair;
    if (!PinCompressedSegmentsBatch(single, per_pair, fail_reason)) {
        return false;
    }
    if (!per_pair.empty()) {
        out_chunks.swap(per_pair[0]);
    }
    return true;
}

bool ParquetMultiFileAdapter::PinCompressedSegmentsBatch(
    const std::vector<std::pair<uint32_t, uint32_t> > &block_col_pairs,
    std::vector<std::vector<StorageChunkView> > &out_per_pair,
    std::string *fail_reason) const {
    out_per_pair.clear();
    out_per_pair.resize(block_col_pairs.size());
    if (block_col_pairs.empty()) {
        return true;
    }

    struct PerFileBatch {
        std::vector<size_t> orig_indices;
        std::vector<uint32_t> global_blocks;
        std::vector<std::pair<uint32_t, uint32_t> > local_rg_col_pairs;
    };
    std::map<size_t, PerFileBatch> by_file;

    for (size_t i = 0u; i < block_col_pairs.size(); ++i) {
        const uint32_t blk_idx = block_col_pairs[i].first;
        const uint32_t col_idx = block_col_pairs[i].second;
        if (blk_idx >= blocks_.size() || col_idx >= logical_names_.size()) {
            out_per_pair.clear();
            return Fail(fail_reason, "multi-file parquet block or column index out of range");
        }
        const VirtualBlock &vb = blocks_[blk_idx];
        const MultiFileColumnMapping &m = file_col_maps_[vb.file_idx][col_idx];
        if (m.kind == MultiFileColumnSourceKind::PHYSICAL) {
            PerFileBatch &fb = by_file[vb.file_idx];
            fb.orig_indices.push_back(i);
            fb.global_blocks.push_back(blk_idx);
            fb.local_rg_col_pairs.push_back(std::make_pair(vb.local_rg_idx, m.phys_col_idx));
        } else {
            if (vb.row_count > 0u) {
                StorageChunkView synth;
                BuildSyntheticChunk(vb, col_idx, m, synth);
                out_per_pair[i].push_back(synth);
            }
        }
    }

    for (std::map<size_t, PerFileBatch>::const_iterator it = by_file.begin();
         it != by_file.end(); ++it) {
        const size_t fi = it->first;
        const PerFileBatch &fb = it->second;
        std::vector<std::vector<StorageChunkView> > file_out;
        if (!files_[fi]->PinCompressedSegmentsBatch(fb.local_rg_col_pairs, file_out, fail_reason)) {
            out_per_pair.clear();
            return false;
        }
        for (size_t k = 0u; k < fb.orig_indices.size(); ++k) {
            const VirtualBlock &vb = blocks_[fb.global_blocks[k]];
            std::vector<StorageChunkView> &chunks = file_out[k];
            for (size_t p = 0u; p < chunks.size(); ++p) {
                const uint64_t rel = (chunks[p].row_start >= vb.local_row_start)
                                         ? (chunks[p].row_start - vb.local_row_start)
                                         : 0ULL;
                chunks[p].row_start = vb.global_row_start + rel;
            }
            out_per_pair[fb.orig_indices[k]].swap(chunks);
        }
    }

    return true;
}

bool ParquetMultiFileAdapter::MayContainEqualityValue(uint32_t block_idx, uint32_t col_idx,
                                                      const Value &val,
                                                      const LogicalType &col_type) const {
    if (block_idx >= blocks_.size() || col_idx >= logical_names_.size()) {
        return true;
    }
    const VirtualBlock &vb = blocks_[block_idx];
    const MultiFileColumnMapping &m = file_col_maps_[vb.file_idx][col_idx];
    if (m.kind == MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL) {
        return val.IsNull();
    }
    if (m.kind == MultiFileColumnSourceKind::HIVE_CONSTANT) {
        if (val.IsNull() || m.hive_value.IsNull()) {
            return false;
        }
        try {
            const Value cast_v =
                (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
            return !cast_v.IsNull() && (cast_v == m.hive_value);
        } catch (...) {
            return true;
        }
    }
    return files_[vb.file_idx]->MayContainEqualityValue(vb.local_rg_idx, m.phys_col_idx, val,
                                                        col_type);
}

} // namespace tenzza
} // namespace duckdb
