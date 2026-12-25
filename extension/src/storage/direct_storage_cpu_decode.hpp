// SPDX-License-Identifier: Apache-2.0
// Pure storage-layer CPU fallback Parquet/Vortex page decoder, ZoneMap block stats
// evaluator, and DecodedColumnBlock materializer (strict -std=c++11; zero executor/ includes).
#pragma once

#include "storage/compressed_storage_source.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/vector.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class TableFilter;
class Value;
class Vector;

namespace tenzza {

class ParquetDirectAdapter;
class ParquetMultiFileAdapter;

struct DecodedColumnBlock {
    LogicalType type;
    uint32_t row_count;
    bool all_valid;
    std::vector<uint8_t> valid;        // empty iff all_valid
    std::vector<int64_t> i64_vals;     // BOOL, INT8..64, DATE, TIME, TIMESTAMP*, DECIMAL(<=18)
    std::vector<uint64_t> u64_vals;    // UINT8..64
    std::vector<hugeint_t> i128_vals;  // HUGEINT, DECIMAL(19..38)
    std::vector<float> f32_vals;       // FLOAT
    std::vector<double> f64_vals;      // DOUBLE
    std::vector<uint32_t> str_offsets; // VARCHAR, BLOB (size row_count + 1)
    std::vector<uint8_t> str_bytes;

    DecodedColumnBlock() : type(LogicalType::INVALID), row_count(0u), all_valid(true) {}
    bool IsValid(uint32_t row) const {
        return all_valid || (row < valid.size() && valid[row] != 0u);
    }

    void Reserve(const LogicalType &lt, uint32_t n);
    void AppendNullRows(uint32_t count);
    void AppendValidityFlags(const std::vector<uint8_t> &flags);
};

bool IsSupportedDirectLogicalType(const LogicalType &lt);

void WriteDecodedRowsToVector(const DecodedColumnBlock &col, const uint32_t *sel_rows, idx_t count,
                              Vector &vec);

uint32_t DirectStorageCodecKindToCapBit(TenzzaBlockCodecKind codec);

bool ExtractDirectScaledInt64FromValue(const Value &val, const LogicalType &col_type, int64_t &out);

// Sound metadata-only ZoneMap evaluation: returns true = KEEP block, false = PRUNE block.
bool EvalStorageTableFilterOnBlockStats(const TableFilter &tf, const StorageBlockStats &st,
                                        const LogicalType &col_type);

// Decodes one Parquet/Iceberg/Vortex row-group/block for `needed_phys_cols` via CPU page decoding
// (with batched GPU outer block decompression via gpu_codec.hip when compressed).
bool DecodeDirectStorageBlockCpu(CompressedStorageSource &source, StorageBackendKind actual_backend,
                                 ParquetDirectAdapter *parquet_single,
                                 ParquetMultiFileAdapter *parquet_multi, uint32_t blk,
                                 uint32_t block_row_count,
                                 const std::vector<uint32_t> &needed_phys_cols,
                                 const vector<LogicalType> &returned_types,
                                 std::vector<DecodedColumnBlock> &decoded_cols_out,
                                 uint64_t &block_segs_out,
                                 uint64_t &gpu_decompressed_pages_inout,
                                 bool &used_gpu_codec_inout, std::string &fail_reason);

} // namespace tenzza
} // namespace duckdb
