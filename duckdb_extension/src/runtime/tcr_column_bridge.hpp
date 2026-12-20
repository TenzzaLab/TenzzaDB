// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU VRAM column bridge between DuckDB ColumnDataCollection / Vector
// and native TqexTcrColumnView / TqexTcrTableDesc managed via libtqex_rocm_fast.so.
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_primitives_api.hpp"
#include "tqex_tcr_primitives_c_api.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/storage/storage_index.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class DuckTableEntry;

namespace tqex {

// RAII ref-counted wrapper for device VRAM allocated exclusively via tqex_tcr_device_alloc_v1.
// Immutable buffers can be shared zero-copy across columns/operators via Share().
class TcrDeviceBuffer {
public:
    TcrDeviceBuffer();
    TcrDeviceBuffer(uint64_t bytes, int32_t device_id);
    ~TcrDeviceBuffer();

    TcrDeviceBuffer(TcrDeviceBuffer &&other) noexcept;
    TcrDeviceBuffer &operator=(TcrDeviceBuffer &&other) noexcept;

    TcrDeviceBuffer(const TcrDeviceBuffer &) = delete;
    TcrDeviceBuffer &operator=(const TcrDeviceBuffer &) = delete;

    // Returns a zero-copy ref-counted view sharing the same underlying GPU allocation.
    TcrDeviceBuffer Share() const;
    bool IsReadOnly() const;
    bool IsUnique() const { return !block_ || (!IsReadOnly() && block_.use_count() == 1); }
    static TcrDeviceBuffer Borrow(const void *ptr, uint64_t bytes, int32_t device_id,
                                  const std::shared_ptr<void> &owner);

    // Adopts ownership of a raw pointer allocated via tqex_tcr_device_alloc_v1 (O(1) zero-copy).
    static TcrDeviceBuffer Adopt(void *raw_ptr, uint64_t bytes, int32_t device_id);

    void Allocate(uint64_t bytes, int32_t device_id);
    void Reset();

    void CopyFromHost(const void *host_src, uint64_t copy_bytes) const;
    void CopyToHost(void *host_dst, uint64_t copy_bytes) const;
    void Memset(int32_t byte_value, uint64_t set_bytes) const;

    void *Data() const;
    template <typename T>
    T *As() const {
        return reinterpret_cast<T *>(Data());
    }
    uint64_t SizeBytes() const;
    int32_t DeviceId() const;
    bool Empty() const;

private:
    struct Block;
    explicit TcrDeviceBuffer(std::shared_ptr<Block> block);
    std::shared_ptr<Block> block_;
    int32_t device_id_;
};

// Device-resident column (flat materialized or zero-copy GpuColumnStore compressed ref)
// preserving exact DuckDB LogicalType (e.g., DECIMAL(w,s), DATE).
struct TcrDeviceColumn {
    LogicalType logical_type;
    TqexTcrDType dtype;
    uint64_t row_count;
    uint64_t byte_count;
    bool has_nulls;
    int32_t device_id;

    // Optional resident GpuColumnStore reference metadata (FLAT when storage_kind == FLAT).
    TqexTcrStorageKind storage_kind;
    uint64_t ref_table_hash;
    uint64_t ref_table_rows;
    uint32_t ref_col_idx;

    // Tiny host results keep their owner alive across projections. ref_col_idx
    // is the physical source ordinal, independent of SQL ColumnBinding.
    shared_ptr<ColumnDataCollection> host_source;
    TcrDeviceBuffer data;
    TcrDeviceBuffer offsets;    // VARCHAR: uint32_t[row_count + 1]
    TcrDeviceBuffer lengths;    // VARCHAR: uint32_t[row_count]
    TcrDeviceBuffer valid_bits; // LSB-first uint64_t[(row_count + 63) / 64]
    TcrDeviceBuffer indexed_row_ids; // Optional deferred gather int32_t[row_count] over StoreRef
    bool indexed_allow_null_sentinel;

    TcrDeviceColumn();
    TcrDeviceColumn(TcrDeviceColumn &&other) noexcept;
    TcrDeviceColumn &operator=(TcrDeviceColumn &&other) noexcept;

    TcrDeviceColumn(const TcrDeviceColumn &) = delete;
    TcrDeviceColumn &operator=(const TcrDeviceColumn &) = delete;

    bool IsFlat() const { return !host_source && storage_kind == TQEX_TCR_STORAGE_FLAT; }
    bool IsStoreRef() const { return storage_kind != TQEX_TCR_STORAGE_FLAT; }
    bool IsIndexedStoreRef() const { return IsStoreRef() && indexed_row_ids.SizeBytes() > 0ULL; }
    bool IsDirectStoreRef() const { return IsStoreRef() && indexed_row_ids.SizeBytes() == 0ULL; }
    bool CanUseIndexedFlexStr() const {
        return IsIndexedStoreRef() && storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF;
    }

    TqexTcrColumnView MakeBaseStoreView() const;
    TqexTcrColumnView MakeViewAllowIndexed() const;
    TqexTcrColumnView MakeView() const;
    TqexTcrColumnView MakeMutableView();
};

// Device-resident table carrying DuckDB column bindings alongside GPU columns
// and an optional lazy filter bitmask (1 bit/row, LSB-first) to avoid eager >4 GiB
// materialization of compressed VARCHAR store-ref columns on high-selectivity filters.
struct TcrDeviceTable {
    uint64_t row_count;
    int32_t device_id;
    std::vector<TcrDeviceColumn> columns;
    vector<ColumnBinding> bindings;
    bool has_filter_bitmask;
    TcrDeviceBuffer filter_bitmask;
    bool has_filter_surviving_count;
    uint64_t filter_surviving_count;
    TcrDeviceBuffer filter_surviving_row_ids;

    TcrDeviceTable();
    TcrDeviceTable(TcrDeviceTable &&other) noexcept;
    TcrDeviceTable &operator=(TcrDeviceTable &&other) noexcept;

    TcrDeviceTable(const TcrDeviceTable &) = delete;
    TcrDeviceTable &operator=(const TcrDeviceTable &) = delete;

    bool FindColumnByBinding(const ColumnBinding &binding, idx_t &out_idx) const;
    TqexTcrTableDesc BuildTableDesc(std::vector<TqexTcrColumnView> &views_out) const;
};

// Raised when a single flat VARCHAR column materialization exceeds 32-bit offset capacity
// (0xF0000000 bytes). Inherits from NotImplementedException so uncaught paths fail closed
// cleanly under `tqex_required=true`, while chunked GPU operators can catch and morsel-split.
class TcrFlatVarcharOverflowException : public NotImplementedException {
public:
    explicit TcrFlatVarcharOverflowException(const std::string &msg)
        : NotImplementedException(msg) {}
};

// Throws on non-OK status from TCR primitives C ABI.
void CheckTcrStatus(int32_t status, const char *op_name);

// Throws InterruptException immediately when the DuckDB ClientContext has been cancelled.
void CheckQueryCancelled(const ClientContext &client);

// Type mapping & sizing helpers.
bool TryMapLogicalTypeToBridgeDType(const LogicalType &type, TqexTcrDType &out_dtype);
uint64_t TcrDTypeElementBytes(TqexTcrDType dtype);
uint64_t BitmaskWordCount(uint64_t row_count);

// Allocates a flat TcrDeviceColumn on GPU VRAM with initialized metadata.
TcrDeviceColumn AllocateDeviceColumn(const LogicalType &logical_type, TqexTcrDType dtype,
                                     uint64_t row_count, uint64_t varchar_bytes,
                                     bool alloc_valid_bits, int32_t device_id);

// Sets all validity bits of a device column to 1 (valid) on GPU, zeroing tail bits.
void FillAllValidBitmaskOnGpu(TcrDeviceColumn &col, int32_t device_id);

// Ensures a VARCHAR device column has its `lengths[row_count]` buffer populated on GPU.
void EnsureVarcharLengthsOnGpu(TcrDeviceColumn &col, int32_t device_id);

// Creates a constant or all-NULL GPU column of length `row_count`.
TcrDeviceColumn MakeConstantColumnOnGpu(const Value &val, const LogicalType &target_type,
                                        uint64_t row_count, int32_t device_id);
TcrDeviceColumn MakeAllNullColumnOnGpu(const LogicalType &logical_type, uint64_t row_count,
                                       int32_t device_id);

// Produces an I32 sequence [start, start + 1, ..., start + count - 1] on GPU.
TcrDeviceBuffer MakeArangeI32OnGpu(int64_t start, uint64_t count, int32_t device_id);

shared_ptr<ColumnDataCollection> TryProjectHostCollectionByMap(
    ClientContext &client, const shared_ptr<ColumnDataCollection> &in_coll,
    const vector<idx_t> &proj_map, const vector<LogicalType> &expected_types);

// Bidirectional DuckDB <-> GPU VRAM converters.
TcrDeviceTable UploadCollectionToTcrTable(const ColumnDataCollection &src,
                                          const vector<ColumnBinding> &bindings,
                                          int32_t device_id);

TcrDeviceColumn UploadVectorToTcrColumn(Vector &src_vec, uint64_t count,
                                        const LogicalType &logical_type, int32_t device_id);

// Only checkpointed physical DuckDB columns in original row order may be
// published. Selected rows are a query-local result and are never retained.
bool TryLoadWideBaseColumn(ClientContext &ctx, DuckTableEntry &table, uint64_t table_hash,
                           uint64_t rows, const StorageIndex &index, const LogicalType &type,
                           int32_t device_id, TcrDeviceColumn &out,
                           const int32_t *selected_ids = nullptr, uint64_t selected_rows = 0);

struct TcrHostColumnSlab {
    LogicalType logical_type;
    TqexTcrDType dtype;
    uint64_t row_count;
    uint64_t slab_base_row;
    uint64_t first_valid_word;
    bool check_valid;
    bool is_sqlnull;
    bool is_varchar;
    uint32_t varchar_base_off;
    std::vector<uint64_t> valid_bits;
    std::vector<uint8_t> raw_bytes;
    std::vector<uint32_t> varchar_offsets;
    std::vector<char> varchar_chars;

    TcrHostColumnSlab()
        : logical_type(LogicalType::BIGINT),
          dtype(TQEX_TCR_I64),
          row_count(0ULL),
          slab_base_row(0ULL),
          first_valid_word(0ULL),
          check_valid(false),
          is_sqlnull(false),
          is_varchar(false),
          varchar_base_off(0u) {}
};

void DownloadTcrColumnSlabToHost(const TcrDeviceColumn &col, uint64_t row_offset, uint64_t count,
                                 int32_t device_id, TcrHostColumnSlab &out_slab);
void CopyHostSlabToVector(const TcrHostColumnSlab &slab, uint64_t local_offset, uint64_t count,
                          Vector &dst_vec);
void DownloadTcrColumnToVector(const TcrDeviceColumn &col, uint64_t row_offset, uint64_t count,
                               int32_t device_id, Vector &dst_vec);

void DownloadTcrTableToCollection(ClientContext &ctx, const TcrDeviceTable &src,
                                  int32_t device_id, ColumnDataCollection &dst);

// Creates a zero-copy handle referencing a resident GpuColumnStore column in VRAM.
TcrDeviceColumn MakeStoreRefColumn(const LogicalType &logical_type, TqexTcrDType dtype,
                                   TqexTcrStorageKind storage_kind, uint64_t ref_table_hash,
                                   uint64_t ref_table_rows, uint32_t ref_col_idx,
                                   bool has_nulls, int32_t device_id);

// Materializes a GpuColumnStore ref column into a flat GPU column purely on GPU (no-op share if flat).
TcrDeviceColumn MaterializeStoreRefToFlatOnGpu(const TcrDeviceColumn &src, int32_t device_id);
void EnsureFlatOnGpu(TcrDeviceColumn &col, int32_t device_id);
void EnsureTableFlatOnGpu(TcrDeviceTable &tbl, int32_t device_id);

// GPU Gather, Zero-Copy Share, Clone, Slice, and Bool-to-Bitmask conversion.
TcrDeviceColumn GatherTcrColumn(const TcrDeviceColumn &src, const int32_t *d_row_ids,
                                uint64_t out_rows, bool allow_null_sentinel, int32_t device_id);

TcrDeviceTable GatherTcrTable(const TcrDeviceTable &src, const int32_t *d_row_ids,
                              uint64_t out_rows, bool allow_null_sentinel, int32_t device_id);

// Zero-copy ref-counted column / table views (shares immutable device buffers).
TcrDeviceColumn ShareTcrColumn(const TcrDeviceColumn &src);
TcrDeviceTable ShareTcrTable(const TcrDeviceTable &src);

TcrDeviceColumn CloneTcrColumn(const TcrDeviceColumn &src, int32_t device_id);
TcrDeviceTable CloneTcrTable(const TcrDeviceTable &src, int32_t device_id);

TcrDeviceTable SliceTcrTable(const TcrDeviceTable &src, uint64_t offset, uint64_t count,
                             int32_t device_id);

// Packs a BOOL device column into an LSB-first uint64_t truth bitmask (1 iff valid && true).
TcrDeviceBuffer PackBoolColumnToBitmaskOnGpu(const TcrDeviceColumn &bool_col, int32_t device_id);

// Computes bitwise AND of two LSB-first uint64_t row bitmasks on GPU (zeroing tail bits).
TcrDeviceBuffer IntersectBitmasksOnGpu(const TcrDeviceBuffer &lhs, const TcrDeviceBuffer &rhs,
                                       uint64_t row_count, int32_t device_id);

// Compacts a masked TcrDeviceTable on demand via select_nonzero + GatherTcrTable
// (zero-copy share if unmasked or all rows survive).
TcrDeviceTable CompactFilteredTableOnGpu(const TcrDeviceTable &src, int32_t device_id);
void EnsureCompactedOnGpu(TcrDeviceTable &tbl, int32_t device_id);

// Bit-exact GPU string-to-unsigned-integer compression (__internal_compress_string_*).
// Operates directly on FLAT, VARCHAR_NATIVE_REF, and VARCHAR_DICT_REF inputs without unpacking.
// Returns false cleanly when the native symbol is unavailable or any string overflows target width.
bool TryCompressStringColumnOnGpu(const TcrDeviceColumn &src, const LogicalType &target_type,
                                  TqexTcrDType target_dtype, int32_t device_id,
                                  TcrDeviceColumn &dst_out);

// Scatters valid-and-true BOOL values from `src_bool` (length `src_count`) into an initially-zero
// all-valid BOOL column `dst_out` (length `dst_rows`) at `d_row_ids`. Returns false if unavailable.
bool TryScatterBoolMaskOnGpu(const TcrDeviceColumn &src_bool, const uint32_t *d_row_ids,
                             uint64_t src_count, uint64_t dst_rows, int32_t device_id,
                             TcrDeviceColumn &dst_out);

} // namespace tqex
} // namespace duckdb
