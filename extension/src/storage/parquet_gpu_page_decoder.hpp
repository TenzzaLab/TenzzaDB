// SPDX-License-Identifier: Apache-2.0
// Pure-storage Parquet Thrift PageHeader parser, Bloom filter evaluator, GPU encoding mapper,
// direct-storage TableFilter expression pusher, and zero-bounce GPU page batch decoder
// producing abi/column_bridge.hpp::DeviceColumn.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12); ZERO libcufile link.
#pragma once

#include "abi/column_bridge.hpp"
#include "plan/exec_ir.hpp"
#include "storage/compressed_storage_source.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

class ParquetDirectAdapter;
class ParquetMultiFileAdapter;

struct ParquetGpuSourceRef {
    const ParquetDirectAdapter *parquet_single;
    const ParquetMultiFileAdapter *parquet_multi;

    ParquetGpuSourceRef() : parquet_single(nullptr), parquet_multi(nullptr) {}
    ParquetGpuSourceRef(const ParquetDirectAdapter *single_p,
                        const ParquetMultiFileAdapter *multi_p)
        : parquet_single(single_p), parquet_multi(multi_p) {}
};

struct ParquetGpuBatchDecodeStats {
    IoTransportKind transport;
    bool transport_updated;
    uint64_t gpu_decompressed_pages;
    bool used_gpu_codec;
    bool used_gpu_resident_decode;
    uint64_t segs_loaded;

    ParquetGpuBatchDecodeStats()
        : transport(IoTransportKind::PREAD),
          transport_updated(false),
          gpu_decompressed_pages(0ULL),
          used_gpu_codec(false),
          used_gpu_resident_decode(false),
          segs_loaded(0ULL) {}
};

class ScopedLakehouseFdReleaseSet {
public:
    ScopedLakehouseFdReleaseSet() {}
    ~ScopedLakehouseFdReleaseSet();

    ScopedLakehouseFdReleaseSet(const ScopedLakehouseFdReleaseSet &) = delete;
    ScopedLakehouseFdReleaseSet &operator=(const ScopedLakehouseFdReleaseSet &) = delete;

    void Track(int fd);

private:
    std::set<int> fds_;
};

// Resolves a global block index across single-file or multi-file Parquet adapters.
const ParquetDirectAdapter *ResolveParquetGpuFileAdapter(
    const ParquetGpuSourceRef &source, uint32_t blk, size_t &multi_fi_out,
    uint32_t &local_rg_out, std::shared_ptr<ParquetDirectAdapter> &holder_out);

// Sound Split-Block Bloom / Hive / All-Null equality check over a Parquet/Iceberg block:
// returns true = KEEP block, false = PRUNE block.
bool EvalParquetBloomOnTableFilter(const ParquetGpuSourceRef &source, uint32_t blk,
                                   uint32_t phys_col, const TableFilter &tf,
                                   const LogicalType &col_type);

// Extracts sound column-level TableFilters from filter expressions into `spec.table_filters`.
void PushExpressionsToDirectStorageTableFilters(
    const vector<ColumnBinding> &output_bindings, DirectStorageScanSpec &spec,
    const vector<unique_ptr<Expression>> &expressions);

// Builds a BIGINT row-id column [start_row, start_row + count) directly on GPU.
DeviceColumn MakeParquetRowIdColumnOnGpu(uint64_t start_row, uint64_t count, int32_t device_id);

// Decodes a batch of physical Parquet columns for one row group (or page-pruned row window)
// directly from disk/VRAM into GPU DeviceColumns (including VARCHAR_DICT_TRANSIENT).
bool DecodeParquetBatchColumnsToGpu(
    int32_t device_id, uint64_t *kernel_launches_out, const ParquetGpuSourceRef &source,
    uint32_t blk, const std::vector<uint32_t> &batch_phys_cols,
    const vector<LogicalType> &returned_types, uint32_t rg_row_count, bool has_row_window,
    uint32_t win_lo, uint32_t win_hi, uint32_t gpu_codec_caps,
    ScopedLakehouseFdReleaseSet &fd_guard, ParquetGpuBatchDecodeStats &stats_out,
    std::vector<DeviceColumn> &out_cols, std::string *fail_reason = nullptr);

} // namespace tenzza
} // namespace duckdb
