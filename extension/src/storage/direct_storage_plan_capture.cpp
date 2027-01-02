// SPDX-License-Identifier: Apache-2.0
// Plan-time direct external storage (Parquet / Vortex / Iceberg) scan capture,
// openability probing, and filter pushdown ([OWNER:STORAGE_IO]).
// Strict -std=c++11; ZERO executor/ includes (SC-12).

#include "storage/direct_storage_plan_capture.hpp"

#include "abi/primitives_loader.hpp"
#include "compat/duckdb_host_cast.hpp"
#include "storage/direct_storage_cpu_decode.hpp"
#include "storage/parquet_gpu_page_decoder.hpp"
#include "storage/storage_source_factory.hpp"

#include "duckdb/common/multi_file/multi_file_states.hpp"

#include <cctype>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>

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

bool FailReason(std::string &out, const std::string &msg) { out = msg; return false; }

bool ResolveLogicalGetOutputType(const LogicalGet &get, const ColumnIndex &cidx,
                                 LogicalType &out_type, std::string &fail_reason) {
    if (cidx.HasChildren()) { return FailReason(fail_reason, "nested subfield projection ineligible"); }
    if (cidx.IsVirtualColumn()) {
        auto it = get.virtual_columns.find(cidx.GetPrimaryIndex());
        if (it != get.virtual_columns.end()) { out_type = it->second.type; return true; }
        if (cidx.IsEmptyColumn()) { out_type = LogicalType::BOOLEAN; return true; }
        if (cidx.IsRowIdColumn()) { out_type = LogicalType::BIGINT; return true; }
        return FailReason(fail_reason, "unknown virtual column index in LogicalGet");
    }
    const idx_t p = cidx.GetPrimaryIndex();
    if (p >= get.returned_types.size()) { return FailReason(fail_reason, "column index OOB"); }
    out_type = get.returned_types[p];
    return true;
}

} // namespace

bool ClassifyExternalStorageFunctionName(const std::string &name, StorageBackendKind &out) {
    const std::string low = ToLowerAscii(name);
    if (low == "parquet_scan" || low == "read_parquet") { out = StorageBackendKind::PARQUET; return true; }
    if (low == "vortex_scan" || low == "read_vortex") { out = StorageBackendKind::VORTEX; return true; }
    if (low == "read_iceberg" || low == "iceberg_scan") { out = StorageBackendKind::ICEBERG; return true; }
    return false;
}

bool IsDirectExternalStorageGet(const LogicalGet &get) {
    StorageBackendKind kind = StorageBackendKind::DUCKDB;
    if (!ClassifyExternalStorageFunctionName(get.function.name, kind)) { return false; }
    return get.dynamic_filters == nullptr && get.extra_info.sample_options == nullptr &&
           get.extra_info.file_filters.empty() && get.projected_input.empty();
}

bool CaptureDirectStorageScanSpec(const LogicalGet &get, DirectStorageScanSpec &out,
                                  std::string &fail_reason) {
    out = DirectStorageScanSpec();
    fail_reason.clear();
    StorageBackendKind backend = StorageBackendKind::DUCKDB;
    if (!IsDirectExternalStorageGet(get) || !ClassifyExternalStorageFunctionName(get.function.name, backend)) {
        return FailReason(fail_reason, "LogicalGet is ineligible for direct external storage scan");
    }

    out.function_name = get.function.name;
    out.expected_backend = backend;
    out.column_ids = get.GetColumnIds();
    out.projection_ids = get.projection_ids;
    out.returned_types = get.returned_types;
    out.names = get.names;

    if (!get.types.empty()) {
        out.output_types = get.types;
    } else {
        const size_t n = out.projection_ids.empty() ? out.column_ids.size() : out.projection_ids.size();
        out.output_types.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const idx_t cid_pos = out.projection_ids.empty() ? static_cast<idx_t>(i) : out.projection_ids[i];
            if (cid_pos >= out.column_ids.size()) { return FailReason(fail_reason, "projection_id OOB"); }
            LogicalType lt;
            if (!ResolveLogicalGetOutputType(get, out.column_ids[cid_pos], lt, fail_reason)) { return false; }
            out.output_types.push_back(lt);
        }
    }
    if (!get.table_filters.filters.empty()) { out.table_filters = get.table_filters.Copy(); }

    auto cap = make_uniq<CapturedDirectStorageBindData>();
    cap->backend = backend;
    cap->function_name = get.function.name;
    cap->parameters = get.parameters;
    cap->named_parameters = get.named_parameters;
    cap->virtual_columns = get.virtual_columns;
    cap->total_files = get.extra_info.total_files;

    if (backend == StorageBackendKind::PARQUET) {
        const auto *mf = TryAsParquetMultiFileBindData(get.function.name, get.bind_data.get());
        if (!mf) { return FailReason(fail_reason, "parquet LogicalGet missing MultiFileBindData"); }
        if (mf->file_list) {
            const vector<OpenFileInfo> files = mf->file_list->GetAllFiles();
            if (files.size() == 1u) { cap->local_path_hint = files[0].path; }
        }
        try { cap->inner_bind_data = get.bind_data->Copy(); }
        catch (const std::exception &ex) {
            return FailReason(fail_reason, std::string("failed to clone parquet bind_data: ") + ex.what());
        }
    } else if (backend == StorageBackendKind::ICEBERG) {
        if (!get.bind_data) { return FailReason(fail_reason, "iceberg LogicalGet missing bind_data"); }
        try { cap->inner_bind_data = get.bind_data->Copy(); }
        catch (const std::exception &ex) {
            return FailReason(fail_reason, std::string("failed to clone iceberg bind_data: ") + ex.what());
        }
    } else if (backend == StorageBackendKind::VORTEX) {
        if (get.parameters.empty() || get.parameters[0].IsNull() ||
            get.parameters[0].type().id() != LogicalTypeId::VARCHAR) {
            return FailReason(fail_reason, "vortex LogicalGet missing non-NULL VARCHAR path");
        }
        cap->local_path_hint = StringValue::Get(get.parameters[0]);
    }
    out.bind_data = std::move(cap);
    return true;
}

bool CanOpenDirectExternalStorage(ClientContext &context, const LogicalGet &get,
                                  StorageBackendKind &backend_out, std::string &fail_reason) {
    fail_reason.clear();
    if (!IsDirectExternalStorageGet(get)) {
        return FailReason(fail_reason, "LogicalGet is ineligible for direct external storage scan");
    }
    unique_ptr<CompressedStorageSource> src;
    if (ToLowerAscii(get.function.name) == "vortex_scan") {
        TableFunction fn("read_vortex", {LogicalType::VARCHAR}, nullptr, nullptr);
        LogicalGet alias(get.table_index, fn, nullptr, get.returned_types, get.names, get.virtual_columns);
        alias.parameters = get.parameters; alias.named_parameters = get.named_parameters;
        alias.extra_info.file_filters = get.extra_info.file_filters; alias.extra_info.total_files = get.extra_info.total_files;
        vector<ColumnIndex> cids = get.GetColumnIds(); alias.SetColumnIds(std::move(cids));
        src = StorageSourceFactory::CreateForLogicalGet(context, alias, &fail_reason);
    } else {
        src = StorageSourceFactory::CreateForLogicalGet(context, get, &fail_reason);
    }
    if (!src) {
        if (fail_reason.empty()) { fail_reason = "StorageSourceFactory::CreateForLogicalGet failed"; }
        return false;
    }
    backend_out = src->BackendKind();
    // Plan-time GPU outer codec capability check (metadata-only, 0 data page reads):
    // ensures unsupported codecs (e.g. ZSTD/GZIP when optional libnvcomp.so is absent)
    // fail closed cleanly at lowering time so auto mode falls back cleanly without errors.
    if ((backend_out == StorageBackendKind::PARQUET || backend_out == StorageBackendKind::ICEBERG) && src->GetBlockCount() > 0u) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        const uint32_t caps = papi.HasGpuCodecApi() ? papi.gpu_codec_probe() : 0u;
        const vector<ColumnIndex> cids = get.GetColumnIds();
        for (size_t i = 0; i < cids.size(); ++i) {
            if (cids[i].IsRowIdColumn() || cids[i].IsVirtualColumn() || cids[i].IsEmptyColumn()) {
                continue;
            }
            const uint32_t phys = static_cast<uint32_t>(cids[i].GetPrimaryIndex());
            if (phys >= src->GetColumnCount()) { continue; }
            for (uint32_t rg = 0u; rg < src->GetBlockCount(); ++rg) {
                TenzzaBlockCodecKind codec = TENZZA_CODEC_NONE;
                if (!src->GetColumnBlockCodec(rg, phys, codec, &fail_reason)) {
                    return false;
                }
                if (codec != TENZZA_CODEC_NONE) {
                    if (!papi.HasGpuCodecApi() || (caps & DirectStorageCodecKindToCapBit(codec)) == 0u) {
                        return FailReason(fail_reason,
                                          "outer block codec unsupported by active GPU codec backend");
                    }
                }
            }
        }
    }
    return true;
}

void PushFilterExpressionsToDirectStorageScan(ExecNode &scan_node,
                                              const vector<unique_ptr<Expression>> &expressions) {
    PushExpressionsToDirectStorageTableFilters(scan_node.output_bindings, scan_node.direct_storage,
                                               expressions);
}

} // namespace tenzza
} // namespace duckdb
