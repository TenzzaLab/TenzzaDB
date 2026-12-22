// SPDX-License-Identifier: Apache-2.0
// Unified fail-closed StorageSourceFactory dispatching DuckDB LogicalGet operators and
// local file paths to DuckDBSegmentAdapter, ParquetDirectAdapter, ParquetMultiFileAdapter,
// VortexDirectAdapter, and local Iceberg Parquet sources.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/storage_source_factory.hpp"

#include "storage/duckdb_130_adapter.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "storage/parquet_multi_file_adapter.hpp"
#include "storage/parquet_vortex_lakehouse.hpp"
#include "storage/vortex_direct_adapter.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "parquet_reader.hpp"

#include <cctype>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

std::string ToLowerAscii(const std::string &s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool StartsWithCaseInsensitive(const std::string &s, const char *prefix) {
    const std::string p(prefix);
    if (s.size() < p.size()) {
        return false;
    }
    for (size_t i = 0; i < p.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(p[i]))) {
            return false;
        }
    }
    return true;
}

bool FailBool(std::string *reason_out, const std::string &msg) {
    if (reason_out) {
        *reason_out = msg;
    }
    return false;
}

unique_ptr<CompressedStorageSource> FailPtr(std::string *reason_out, const std::string &msg) {
    if (reason_out) {
        *reason_out = msg;
    }
    return nullptr;
}

// Validates that `path` refers to a single local file (no remote URI schemes, no glob wildcards)
// and normalizes local `file://` URIs into a POSIX path.
bool ValidateAndNormalizeLocalPath(const std::string &path, std::string &local_path_out,
                                   std::string *reason_out) {
    if (path.empty()) {
        return FailBool(reason_out, "storage file path is empty");
    }
    static const char *const kRemoteSchemes[] = {
        "s3://",   "s3a://",  "s3n://", "http://", "https://",  "gs://",   "gcs://",
        "hf://",   "abfs://", "abfss://", "az://", "r2://",     "ftp://",  "sftp://",
        "hdfs://", "webhdfs://", "oss://", "cos://",
    };
    for (size_t i = 0; i < sizeof(kRemoteSchemes) / sizeof(kRemoteSchemes[0]); ++i) {
        if (StartsWithCaseInsensitive(path, kRemoteSchemes[i])) {
            return FailBool(reason_out,
                            std::string("remote URI is ineligible for direct storage: ") +
                                kRemoteSchemes[i]);
        }
    }

    std::string local = path;
    const size_t scheme_pos = path.find("://");
    if (scheme_pos != std::string::npos) {
        const std::string scheme = ToLowerAscii(path.substr(0u, scheme_pos));
        if (scheme != "file") {
            return FailBool(reason_out, "unsupported URI scheme for direct storage: " + scheme);
        }
        local = path.substr(scheme_pos + 3u);
        if (StartsWithCaseInsensitive(local, "localhost/")) {
            local = local.substr(9u);
        }
        if (local.empty() || local[0] != '/') {
            return FailBool(reason_out, "remote or invalid file:// URI is ineligible: " + path);
        }
    }

    if (local.find('*') != std::string::npos || local.find('?') != std::string::npos) {
        return FailBool(reason_out,
                        "glob/multi-file pattern is ineligible for single-file direct storage: " +
                            path);
    }

    local_path_out = local;
    return true;
}

// Lightweight proxy exposing std::shared_ptr<CompressedStorageSource> adapters
// (DuckDBSegmentAdapter, ParquetDirectAdapter, ParquetMultiFileAdapter) through
// unique_ptr<CompressedStorageSource>, forwarding coalesced PinCompressedSegmentsBatch.
class SharedStorageSourceProxy : public CompressedStorageSource {
public:
    explicit SharedStorageSourceProxy(std::shared_ptr<CompressedStorageSource> inner)
        : inner_(std::move(inner)) {}

    StorageBackendKind BackendKind() const override { return inner_->BackendKind(); }
    IoTransportKind TransportKind() const override { return inner_->TransportKind(); }
    uint64_t GetTableIdentityHash() const override { return inner_->GetTableIdentityHash(); }
    uint64_t GetTotalRowCount() const override { return inner_->GetTotalRowCount(); }
    uint32_t GetColumnCount() const override { return inner_->GetColumnCount(); }
    uint32_t GetBlockCount() const override { return inner_->GetBlockCount(); }

    bool GetBlockStats(uint32_t block_idx, uint32_t col_idx,
                       StorageBlockStats &out) const override {
        return inner_->GetBlockStats(block_idx, col_idx, out);
    }

    bool GetColumnBlockCodec(uint32_t block_idx, uint32_t col_idx,
                             TenzzaBlockCodecKind &codec_out,
                             std::string *fail_reason = nullptr) const override {
        return inner_->GetColumnBlockCodec(block_idx, col_idx, codec_out, fail_reason);
    }

    bool PinCompressedSegment(uint32_t block_idx, uint32_t col_idx,
                              std::vector<StorageChunkView> &out_chunks,
                              std::string *fail_reason = nullptr) const override {
        return inner_->PinCompressedSegment(block_idx, col_idx, out_chunks, fail_reason);
    }

    bool PinCompressedSegmentsBatch(
        const std::vector<std::pair<uint32_t, uint32_t> > &block_col_pairs,
        std::vector<std::vector<StorageChunkView> > &out_per_pair,
        std::string *fail_reason = nullptr) const override {
        return inner_->PinCompressedSegmentsBatch(block_col_pairs, out_per_pair, fail_reason);
    }

    bool SupportsDirectGpuCompressed() const override {
        return inner_->SupportsDirectGpuCompressed();
    }

private:
    std::shared_ptr<CompressedStorageSource> inner_;
};

bool ValueIsEnabledBool(const Value &val) {
    if (val.IsNull()) {
        return false;
    }
    if (val.type().id() == LogicalTypeId::BOOLEAN) {
        return BooleanValue::Get(val);
    }
    return false;
}

bool CheckParquetNamedParameters(const LogicalGet &get, std::string *fail_reason) {
    for (named_parameter_map_t::const_iterator it = get.named_parameters.begin();
         it != get.named_parameters.end(); ++it) {
        const std::string key = ToLowerAscii(it->first);
        const Value &val = it->second;
        if (key == "encryption_config" && !val.IsNull()) {
            return FailBool(fail_reason, "encrypted parquet is ineligible");
        }
        if (key == "file_row_number" && ValueIsEnabledBool(val)) {
            return FailBool(fail_reason, "virtual column file_row_number is ineligible");
        }
        if (key == "filename" && !val.IsNull()) {
            const bool explicitly_disabled =
                (val.type().id() == LogicalTypeId::BOOLEAN && !BooleanValue::Get(val));
            if (!explicitly_disabled) {
                return FailBool(fail_reason, "virtual column filename is ineligible");
            }
        }
    }
    return true;
}

unique_ptr<CompressedStorageSource> CreateForDuckDBScan(ClientContext &ctx, const LogicalGet &get,
                                                        std::string *fail_reason) {
    if (get.extra_info.sample_options != nullptr) {
        return FailPtr(fail_reason, "sampled seq_scan is ineligible for direct storage");
    }
    if (!get.bind_data) {
        return FailPtr(fail_reason, "seq_scan LogicalGet missing bind_data");
    }
    TableScanBindData *scan_bind = dynamic_cast<TableScanBindData *>(get.bind_data.get());
    if (!scan_bind) {
        return FailPtr(fail_reason, "seq_scan LogicalGet bind_data is not TableScanBindData");
    }
    if (!scan_bind->table.IsDuckTable()) {
        return FailPtr(fail_reason, "seq_scan target table is not a DuckTableEntry");
    }
    const vector<ColumnIndex> &col_ids = get.GetColumnIds();
    for (size_t i = 0; i < col_ids.size(); ++i) {
        if (col_ids[i].HasChildren()) {
            return FailPtr(fail_reason,
                           "nested subfield projection on seq_scan is ineligible");
        }
    }
    DuckTableEntry &dt = scan_bind->table.Cast<DuckTableEntry>();
    std::shared_ptr<DuckDBSegmentAdapter> adapter =
        DuckDBSegmentAdapter::Create(ctx, dt, fail_reason);
    if (!adapter) {
        if (fail_reason && fail_reason->empty()) {
            *fail_reason = "DuckDBSegmentAdapter::Create failed";
        }
        return nullptr;
    }
    return unique_ptr<CompressedStorageSource>(new SharedStorageSourceProxy(adapter));
}

unique_ptr<CompressedStorageSource> CreateForParquetScan(const LogicalGet &get,
                                                         std::string *fail_reason) {
    if (get.extra_info.sample_options != nullptr) {
        return FailPtr(fail_reason, "sampled parquet scan is ineligible for direct storage");
    }
    if (!get.extra_info.file_filters.empty()) {
        return FailPtr(fail_reason, "parquet scan with pushed file_filters is ineligible");
    }
    if (!CheckParquetNamedParameters(get, fail_reason)) {
        return nullptr;
    }
    if (!get.bind_data) {
        return FailPtr(fail_reason, "parquet LogicalGet missing bind_data");
    }
    MultiFileBindData *mf_bind = dynamic_cast<MultiFileBindData *>(get.bind_data.get());
    if (!mf_bind) {
        return FailPtr(fail_reason, "parquet LogicalGet bind_data is not MultiFileBindData");
    }
    if (!mf_bind->file_list) {
        return FailPtr(fail_reason, "missing MultiFileList in parquet MultiFileBindData");
    }
    const vector<OpenFileInfo> all_files = mf_bind->file_list->GetAllFiles();
    if (all_files.empty()) {
        return FailPtr(fail_reason, "no parquet files provided");
    }

    std::vector<idx_t> projected_col_ids;
    const vector<ColumnIndex> &col_ids = get.GetColumnIds();
    for (size_t i = 0; i < col_ids.size(); ++i) {
        const ColumnIndex &cidx = col_ids[i];
        if (cidx.IsEmptyColumn()) {
            continue;
        }
        if (cidx.HasChildren()) {
            return FailPtr(fail_reason, "nested subfield projected in parquet LogicalGet");
        }
        const idx_t primary = cidx.GetPrimaryIndex();
        if (cidx.IsVirtualColumn()) {
            if (primary == MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX ||
                primary == MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER) {
                continue;
            }
            return FailPtr(fail_reason, "virtual column projected in parquet LogicalGet");
        }
        if (get.virtual_columns.find(primary) != get.virtual_columns.end()) {
            return FailPtr(fail_reason, "virtual column projected in parquet LogicalGet");
        }
        projected_col_ids.push_back(primary);
    }

    for (auto it = get.table_filters.filters.begin(); it != get.table_filters.filters.end(); ++it) {
        if (!it->second) {
            continue;
        }
        if (IsVirtualColumn(it->first) ||
            get.virtual_columns.find(it->first) != get.virtual_columns.end()) {
            return FailPtr(fail_reason, "virtual column table filter in parquet LogicalGet");
        }
    }

    ParquetEligibilityRequest req;
    std::vector<std::string> local_paths;
    local_paths.reserve(all_files.size());
    for (size_t i = 0u; i < all_files.size(); ++i) {
        req.file_paths.push_back(all_files[i].path);
    }
    req.hive_partitioning = mf_bind->file_options.hive_partitioning ||
                            !mf_bind->reader_bind.hive_partitioning_indexes.empty();
    req.union_by_name = mf_bind->file_options.union_by_name || !mf_bind->union_readers.empty();
    req.has_filename_column =
        mf_bind->file_options.filename ||
        (mf_bind->reader_bind.filename_idx.IsValid() &&
         mf_bind->reader_bind.filename_idx.GetIndex() < VIRTUAL_COLUMN_START);
    if (mf_bind->initial_reader) {
        const ParquetReader *pr =
            dynamic_cast<const ParquetReader *>(mf_bind->initial_reader.get());
        if (pr) {
            if (pr->parquet_options.encryption_config != nullptr) {
                req.encrypted = true;
            }
            if (pr->parquet_options.file_row_number) {
                req.has_file_row_number_column = true;
            }
        }
    }

    std::vector<idx_t> cols_to_check = projected_col_ids;
    if (cols_to_check.empty()) {
        for (idx_t c = 0; c < mf_bind->types.size(); ++c) {
            cols_to_check.push_back(c);
        }
    }
    const std::string filename_col_low = ToLowerAscii(mf_bind->file_options.filename_column);
    for (size_t i = 0; i < cols_to_check.size(); ++i) {
        const idx_t cid = cols_to_check[i];
        if (mf_bind->virtual_columns.find(cid) != mf_bind->virtual_columns.end() ||
            cid >= mf_bind->types.size()) {
            return FailPtr(fail_reason, "virtual column projected in parquet MultiFileBindData");
        }
        if (cid < mf_bind->names.size()) {
            const std::string low = ToLowerAscii(mf_bind->names[cid]);
            if (low == "file_row_number" ||
                (req.has_filename_column && low == filename_col_low)) {
                return FailPtr(fail_reason, "virtual column projected: " + mf_bind->names[cid]);
            }
            req.projected_column_names.push_back(mf_bind->names[cid]);
        }
        if (cid < mf_bind->columns.size() && !mf_bind->columns[cid].identifier.IsNull() &&
            mf_bind->columns[cid].identifier.type().id() == LogicalTypeId::INTEGER) {
            const int32_t fid = mf_bind->columns[cid].identifier.GetValue<int32_t>();
            if (fid == MultiFileReader::ORDINAL_FIELD_ID ||
                fid == MultiFileReader::FILENAME_FIELD_ID) {
                return FailPtr(fail_reason, "virtual MultiFileReader field projected");
            }
        }
        req.projected_column_types.push_back(mf_bind->types[cid]);
    }

    if (!ParquetBindEligibilityCheck(req, fail_reason)) {
        return nullptr;
    }

    for (size_t i = 0u; i < all_files.size(); ++i) {
        std::string local_path;
        if (!ValidateAndNormalizeLocalPath(all_files[i].path, local_path, fail_reason)) {
            return nullptr;
        }
        local_paths.push_back(local_path);
    }

    std::shared_ptr<AsyncIoTransport> io = CreateBestAsyncIoTransport(local_paths[0]);

    // Fast path for single local Parquet file without hive partitioning or union_by_name.
    if (local_paths.size() == 1u && !req.hive_partitioning && !req.union_by_name) {
        std::shared_ptr<ParquetDirectAdapter> adapter =
            ParquetDirectAdapter::Open(local_paths[0], io, fail_reason);
        if (!adapter) {
            if (fail_reason && fail_reason->empty()) {
                *fail_reason = "ParquetDirectAdapter::Open failed";
            }
            return nullptr;
        }
        for (size_t i = 0; i < projected_col_ids.size(); ++i) {
            const idx_t cid = projected_col_ids[i];
            if (cid >= static_cast<idx_t>(adapter->GetColumnCount())) {
                return FailPtr(fail_reason, "projected parquet column index out of bounds");
            }
            if (!adapter->IsColumnEligible(static_cast<uint32_t>(cid), fail_reason)) {
                return nullptr;
            }
        }
        return unique_ptr<CompressedStorageSource>(new SharedStorageSourceProxy(adapter));
    }

    // Multi-file, hive_partitioning, or union_by_name local Parquet path.
    std::shared_ptr<ParquetMultiFileAdapter> multi =
        ParquetMultiFileAdapter::OpenFromMultiFileBindData(*mf_bind, local_paths, projected_col_ids,
                                                           io, fail_reason);
    if (!multi) {
        if (fail_reason && fail_reason->empty()) {
            *fail_reason = "ParquetMultiFileAdapter::OpenFromMultiFileBindData failed";
        }
        return nullptr;
    }
    return unique_ptr<CompressedStorageSource>(new SharedStorageSourceProxy(multi));
}

unique_ptr<CompressedStorageSource> CreateForVortexScan(const LogicalGet &get,
                                                        std::string *fail_reason) {
    if (get.extra_info.sample_options != nullptr) {
        return FailPtr(fail_reason, "sampled read_vortex scan is ineligible for direct storage");
    }
    if (!get.extra_info.file_filters.empty()) {
        return FailPtr(fail_reason, "read_vortex scan with file_filters is ineligible");
    }
    if (get.parameters.empty()) {
        return FailPtr(fail_reason, "read_vortex LogicalGet missing path parameter");
    }
    if (get.parameters.size() > 1u) {
        return FailPtr(fail_reason, "multi-parameter read_vortex call is ineligible");
    }
    const Value &path_val = get.parameters[0];
    if (path_val.IsNull() || path_val.type().id() != LogicalTypeId::VARCHAR) {
        return FailPtr(fail_reason, "read_vortex path parameter must be a non-NULL VARCHAR");
    }

    const vector<ColumnIndex> &col_ids = get.GetColumnIds();
    for (size_t i = 0; i < col_ids.size(); ++i) {
        const ColumnIndex &cidx = col_ids[i];
        if (cidx.IsEmptyColumn()) {
            continue;
        }
        if (cidx.IsVirtualColumn() ||
            get.virtual_columns.find(cidx.GetPrimaryIndex()) != get.virtual_columns.end()) {
            return FailPtr(fail_reason, "virtual column projected in read_vortex LogicalGet");
        }
        if (cidx.HasChildren()) {
            return FailPtr(fail_reason, "nested subfield projected in read_vortex LogicalGet");
        }
    }

    std::string local_path;
    if (!ValidateAndNormalizeLocalPath(StringValue::Get(path_val), local_path, fail_reason)) {
        return nullptr;
    }

    unique_ptr<VortexDirectAdapter> adapter = make_uniq<VortexDirectAdapter>();
    if (!adapter->Open(local_path, fail_reason)) {
        if (fail_reason && fail_reason->empty()) {
            *fail_reason = "VortexDirectAdapter::Open failed";
        }
        return nullptr;
    }
    return unique_ptr<CompressedStorageSource>(adapter.release());
}

unique_ptr<CompressedStorageSource> CreateForIcebergScan(const LogicalGet &get,
                                                         std::string *fail_reason) {
    if (get.extra_info.sample_options != nullptr) {
        return FailPtr(fail_reason, "sampled read_iceberg scan is ineligible for direct storage");
    }
    if (!get.bind_data) {
        return FailPtr(fail_reason, "read_iceberg LogicalGet missing bind_data");
    }

    std::vector<idx_t> projected_col_ids;
    const vector<ColumnIndex> &col_ids = get.GetColumnIds();
    for (size_t i = 0; i < col_ids.size(); ++i) {
        const ColumnIndex &cidx = col_ids[i];
        if (cidx.IsEmptyColumn()) {
            continue;
        }
        if (cidx.IsVirtualColumn() ||
            get.virtual_columns.find(cidx.GetPrimaryIndex()) != get.virtual_columns.end()) {
            return FailPtr(fail_reason, "virtual column projected in read_iceberg LogicalGet");
        }
        if (cidx.HasChildren()) {
            return FailPtr(fail_reason, "nested subfield projected in read_iceberg LogicalGet");
        }
        projected_col_ids.push_back(cidx.GetPrimaryIndex());
    }

    IcebergResolvedLocalPlan plan;
    if (!TryResolveIcebergLocalParquetFiles(get.bind_data.get(), plan, fail_reason)) {
        return nullptr;
    }
    if (plan.has_deletes) {
        return FailPtr(
            fail_reason,
            "iceberg snapshot has active position/equality delete files requiring delete-merge scan");
    }

    std::vector<std::string> local_paths;
    local_paths.reserve(plan.data_file_paths.size());
    for (size_t i = 0u; i < plan.data_file_paths.size(); ++i) {
        std::string norm;
        if (!ValidateAndNormalizeLocalPath(plan.data_file_paths[i], norm, fail_reason)) {
            return nullptr;
        }
        local_paths.push_back(norm);
    }

    std::shared_ptr<AsyncIoTransport> io =
        local_paths.empty() ? std::shared_ptr<AsyncIoTransport>()
                            : CreateBestAsyncIoTransport(local_paths[0]);
    std::vector<bool> is_hive(plan.column_names.size(), false);
    std::shared_ptr<ParquetMultiFileAdapter> multi = ParquetMultiFileAdapter::OpenWithSchema(
        local_paths, plan.column_names, plan.column_types, is_hive, false, true,
        projected_col_ids, io, StorageBackendKind::ICEBERG, fail_reason);
    if (!multi) {
        if (fail_reason && fail_reason->empty()) {
            *fail_reason = "ParquetMultiFileAdapter::OpenWithSchema failed for Iceberg";
        }
        return nullptr;
    }
    return unique_ptr<CompressedStorageSource>(new SharedStorageSourceProxy(multi));
}

} // namespace

bool StorageSourceFactory::TryClassifyLogicalGet(const LogicalGet &get,
                                                 StorageBackendKind &kind_out,
                                                 std::string *fail_reason) {
    const std::string fn_name = ToLowerAscii(get.function.name);
    if (fn_name == "seq_scan") {
        kind_out = StorageBackendKind::DUCKDB;
        return true;
    }
    if (fn_name == "parquet_scan" || fn_name == "read_parquet") {
        kind_out = StorageBackendKind::PARQUET;
        return true;
    }
    if (fn_name == "read_vortex") {
        kind_out = StorageBackendKind::VORTEX;
        return true;
    }
    if (fn_name == "read_iceberg" || fn_name == "iceberg_scan") {
        kind_out = StorageBackendKind::ICEBERG;
        return true;
    }
    return FailBool(fail_reason,
                    "unsupported LogicalGet table function for direct storage: " +
                        get.function.name);
}

StorageBackendKind StorageSourceFactory::ClassifyLogicalGet(const LogicalGet &get) {
    StorageBackendKind kind = StorageBackendKind::DUCKDB;
    if (TryClassifyLogicalGet(get, kind, nullptr)) {
        return kind;
    }
    return StorageBackendKind::DUCKDB;
}

bool StorageSourceFactory::TryClassifyFilePath(const std::string &path,
                                               StorageBackendKind &kind_out,
                                               std::string *fail_reason) {
    std::string local_path;
    if (!ValidateAndNormalizeLocalPath(path, local_path, fail_reason)) {
        return false;
    }

    const size_t slash = local_path.find_last_of("/\\");
    const size_t dot = local_path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return FailBool(fail_reason,
                        "unknown storage file extension (missing suffix): " + path);
    }

    const std::string ext = ToLowerAscii(local_path.substr(dot));
    if (ext == ".parquet") {
        kind_out = StorageBackendKind::PARQUET;
        return true;
    }
    if (ext == ".vortex") {
        kind_out = StorageBackendKind::VORTEX;
        return true;
    }
    return FailBool(fail_reason, "unsupported storage file extension: " + ext);
}

unique_ptr<CompressedStorageSource> StorageSourceFactory::CreateForLogicalGet(
    ClientContext &ctx, const LogicalGet &get, std::string *fail_reason) {
    StorageBackendKind kind = StorageBackendKind::DUCKDB;
    if (!TryClassifyLogicalGet(get, kind, fail_reason)) {
        return nullptr;
    }
    switch (kind) {
    case StorageBackendKind::DUCKDB:
        return CreateForDuckDBScan(ctx, get, fail_reason);
    case StorageBackendKind::PARQUET:
        return CreateForParquetScan(get, fail_reason);
    case StorageBackendKind::VORTEX:
        return CreateForVortexScan(get, fail_reason);
    case StorageBackendKind::ICEBERG:
        return CreateForIcebergScan(get, fail_reason);
    default:
        return FailPtr(fail_reason, "unhandled StorageBackendKind");
    }
}

unique_ptr<CompressedStorageSource> StorageSourceFactory::CreateFromFilePath(
    ClientContext &ctx, const std::string &path, std::string *fail_reason) {
    (void)ctx;
    StorageBackendKind kind = StorageBackendKind::DUCKDB;
    if (!TryClassifyFilePath(path, kind, fail_reason)) {
        return nullptr;
    }

    std::string local_path;
    if (!ValidateAndNormalizeLocalPath(path, local_path, fail_reason)) {
        return nullptr;
    }

    if (kind == StorageBackendKind::PARQUET) {
        std::shared_ptr<AsyncIoTransport> io = CreateBestAsyncIoTransport(local_path);
        std::shared_ptr<ParquetDirectAdapter> adapter =
            ParquetDirectAdapter::Open(local_path, io, fail_reason);
        if (!adapter) {
            if (fail_reason && fail_reason->empty()) {
                *fail_reason = "ParquetDirectAdapter::Open failed";
            }
            return nullptr;
        }
        return unique_ptr<CompressedStorageSource>(new SharedStorageSourceProxy(adapter));
    }

    if (kind == StorageBackendKind::VORTEX) {
        unique_ptr<VortexDirectAdapter> adapter = make_uniq<VortexDirectAdapter>();
        if (!adapter->Open(local_path, fail_reason)) {
            if (fail_reason && fail_reason->empty()) {
                *fail_reason = "VortexDirectAdapter::Open failed";
            }
            return nullptr;
        }
        return unique_ptr<CompressedStorageSource>(adapter.release());
    }

    return FailPtr(fail_reason, "unsupported storage file backend");
}

} // namespace tenzza
} // namespace duckdb
