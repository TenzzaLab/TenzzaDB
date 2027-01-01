// SPDX-License-Identifier: Apache-2.0
// Native GPU VRAM column bridge between DuckDB ColumnDataCollection / Vector
// and native TenzzaColumnView / TenzzaTableDesc managed via libtenzza_engine.so.
// Strict -std=c++11.
#pragma once

#include "abi/primitives_loader.hpp"
#include "tenzza_primitives_api.h"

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
class DataChunk;
class DuckTableEntry;

namespace tenzza {

// RAII ref-counted wrapper for device VRAM allocated exclusively via tenzza_device_alloc.
// Immutable buffers can be shared zero-copy across columns/operators via Share().
class DeviceBuffer {
public:
    DeviceBuffer();
    DeviceBuffer(uint64_t bytes, int32_t device_id);
    ~DeviceBuffer();

    DeviceBuffer(DeviceBuffer &&other) noexcept;
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept;

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    // Returns a zero-copy ref-counted view sharing the same underlying GPU allocation.
    DeviceBuffer Share() const;
    bool IsReadOnly() const;
    bool IsUnique() const { return !block_ || (!IsReadOnly() && block_.use_count() == 1); }
    static DeviceBuffer Borrow(const void *ptr, uint64_t bytes, int32_t device_id,
                                  const std::shared_ptr<void> &owner);

    // Adopts ownership of a raw pointer allocated via tenzza_device_alloc (O(1) zero-copy).
    static DeviceBuffer Adopt(void *raw_ptr, uint64_t bytes, int32_t device_id);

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
    uint64_t AllocId() const;
    int32_t DeviceId() const;
    bool Empty() const;

private:
    struct Block;
    explicit DeviceBuffer(std::shared_ptr<Block> block);
    std::shared_ptr<Block> block_;
    int32_t device_id_;
};

struct DeviceTable;

// Ref-counted immutable base-column snapshot backing DeferredLineage columns
// (flat/computed/in-memory DuckDB columns gathered lazily across JOIN/FILTER/PROJ).
// Stores ONLY projected/referenced flat columns from one source frame so unreferenced
// parent columns are freed immediately and lineage chains stay flattened to depth 1.
struct TableLineageSource {
    uint64_t lineage_id;
    std::shared_ptr<DeviceTable> base_table;

    TableLineageSource() : lineage_id(0ULL), base_table() {}
    TableLineageSource(uint64_t id, std::shared_ptr<DeviceTable> tbl)
        : lineage_id(id), base_table(std::move(tbl)) {}
};

// Optional table-level ref-counted lineage carrier recording deferred source frames
// referenced by one or more columns of a DeviceTable.
struct TableLineage {
    struct Frame {
        std::shared_ptr<const TableLineageSource> source;
        DeviceBuffer row_ids;
        bool allow_null_sentinel;

        Frame() : source(), row_ids(), allow_null_sentinel(false) {}
    };
    std::vector<Frame> frames;
};

// Device-resident column (flat materialized, zero-copy GpuColumnStore compressed ref,
// or depth-1 DeferredLineage over an immutable flat base TableLineageSource)
// preserving exact DuckDB LogicalType (e.g., DECIMAL(w,s), DATE).
struct DeviceColumn {
    LogicalType logical_type;
    TenzzaDType dtype;
    uint64_t row_count;
    uint64_t byte_count;
    bool has_nulls;
    int32_t device_id;

    // Optional resident GpuColumnStore reference metadata (FLAT when storage_kind == FLAT).
    TenzzaColumnStorageKind storage_kind;
    uint64_t ref_table_hash;
    uint64_t ref_table_rows;
    uint32_t ref_col_idx;

    // Tiny host results keep their owner alive across projections. ref_col_idx
    // is the physical source ordinal, independent of SQL ColumnBinding.
    shared_ptr<ColumnDataCollection> host_source;
    DeviceBuffer data;
    DeviceBuffer offsets;    // VARCHAR: uint32_t[row_count + 1]
    DeviceBuffer lengths;    // VARCHAR: uint32_t[row_count]
    DeviceBuffer valid_bits; // LSB-first uint64_t[(row_count + 63) / 64]
    DeviceBuffer indexed_row_ids; // Shared deferred gather int32_t[row_count] over StoreRef or DeferredLineage
    bool indexed_allow_null_sentinel;

    // Optional deferred lineage over a flat base DeviceTable column (shares `indexed_row_ids`).
    std::shared_ptr<const TableLineageSource> deferred_source;
    uint32_t deferred_col_idx;

    // M2 VARCHAR_DICT_TRANSIENT fields:
    // - `dict_codes` holds owned/shared uint32_t[row_count] codes.
    // - `borrowed_dict_codes` / `borrowed_valid_bits` hold non-owning zero-copy pointers
    //   into resident store buffers (NEVER freed by DeviceColumn).
    DeviceBuffer dict_codes;
    const uint32_t *borrowed_dict_codes;
    const uint64_t *borrowed_valid_bits;
    DeviceBuffer dict_valid_bits;
    uint32_t dict_cardinality;
    bool dict_is_canonical;
    bool dict_is_sorted_lex;

    // M2 Native Arrow-style NESTED_{LIST,STRUCT,MAP} & FIXED_VECTOR fields:
    std::vector<DeviceColumn> nested_children;
    mutable std::vector<TenzzaColumnView> nested_child_views_cache;
    uint32_t fixed_vec_dim;
    TenzzaDType fixed_vec_elem_dtype;
    uint64_t nested_schema_hash;
    std::shared_ptr<void> native_nested_owner;

    DeviceColumn();
    DeviceColumn(DeviceColumn &&other) noexcept;
    DeviceColumn &operator=(DeviceColumn &&other) noexcept;

    DeviceColumn(const DeviceColumn &) = delete;
    DeviceColumn &operator=(const DeviceColumn &) = delete;

    bool IsDeferredLineage() const {
        return static_cast<bool>(deferred_source) && indexed_row_ids.SizeBytes() > 0ULL;
    }
    bool IsFlat() const {
        return !host_source && !IsDeferredLineage() && storage_kind == TENZZA_STORAGE_FLAT;
    }
    bool IsTransientDict() const {
        return !IsDeferredLineage() && storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    }
    bool IsFixedTransientDict() const {
        return !IsDeferredLineage() && storage_kind == TENZZA_STORAGE_FIXED_DICT_TRANSIENT;
    }
    bool IsTransientRle() const {
        return !IsDeferredLineage() && storage_kind == TENZZA_STORAGE_TRANSIENT_RLE;
    }
    bool IsTransientCompressedFixed() const {
        return IsFixedTransientDict() || IsTransientRle();
    }
    bool IsNativeNested() const {
        return !IsDeferredLineage() &&
               (storage_kind == TENZZA_STORAGE_NESTED_LIST ||
                storage_kind == TENZZA_STORAGE_NESTED_STRUCT ||
                storage_kind == TENZZA_STORAGE_NESTED_MAP ||
                storage_kind == TENZZA_STORAGE_FIXED_VECTOR);
    }
    bool IsGpuColumnStoreRef() const {
        return !IsDeferredLineage() &&
               (storage_kind == TENZZA_STORAGE_FIXED_COMP_REF ||
                storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    }
    bool IsStoreRef() const {
        return IsGpuColumnStoreRef() || IsTransientDict() || IsTransientCompressedFixed() ||
               IsDeferredLineage();
    }
    bool IsIndexedStoreRef() const {
        return (IsGpuColumnStoreRef() && indexed_row_ids.SizeBytes() > 0ULL) || IsDeferredLineage();
    }
    bool IsDirectStoreRef() const {
        return IsGpuColumnStoreRef() && indexed_row_ids.SizeBytes() == 0ULL;
    }
    bool CanUseIndexedFlexStr() const {
        return IsGpuColumnStoreRef() && indexed_row_ids.SizeBytes() > 0ULL &&
               storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF;
    }
    const uint32_t *DictCodesPtr() const {
        return !dict_codes.Empty() ? dict_codes.As<uint32_t>() : borrowed_dict_codes;
    }
    const uint64_t *ValidBitsPtr() const {
        return !valid_bits.Empty() ? valid_bits.As<uint64_t>() : borrowed_valid_bits;
    }

    TenzzaColumnView MakeBaseStoreView() const;
    TenzzaColumnView MakeViewAllowIndexed() const;
    TenzzaColumnView MakeView() const;
    TenzzaColumnView MakeMutableView();
    TenzzaColumnView ToColumnView() const {
        TenzzaColumnView v = MakeViewAllowIndexed();
        if (IsTransientCompressedFixed()) {
            v.d_dict_codes = DictCodesPtr();
            v.dict_cardinality = dict_cardinality;
            v.dict_is_canonical = dict_is_canonical ? 1u : 0u;
            v.dict_is_sorted_lex = dict_is_sorted_lex ? 1u : 0u;
            v.d_dict_valid_bits = dict_valid_bits.As<uint64_t>();
        }
        return v;
    }
};

// Device-resident table carrying DuckDB column bindings alongside GPU columns
// and an optional lazy filter bitmask (1 bit/row, LSB-first) to avoid eager >4 GiB
// materialization of compressed VARCHAR store-ref columns on high-selectivity filters.
struct DeviceTable {
    uint64_t row_count;
    int32_t device_id;
    std::vector<DeviceColumn> columns;
    vector<ColumnBinding> bindings;
    bool has_filter_bitmask;
    DeviceBuffer filter_bitmask;
    bool has_filter_surviving_count;
    uint64_t filter_surviving_count;
    DeviceBuffer filter_surviving_row_ids;
    std::shared_ptr<TableLineage> lineage;

    DeviceTable();
    DeviceTable(DeviceTable &&other) noexcept;
    DeviceTable &operator=(DeviceTable &&other) noexcept;

    DeviceTable(const DeviceTable &) = delete;
    DeviceTable &operator=(const DeviceTable &) = delete;

    bool FindColumnByBinding(const ColumnBinding &binding, idx_t &out_idx) const;
    TenzzaTableDesc BuildTableDesc(std::vector<TenzzaColumnView> &views_out) const;
};

// Raised when a single flat VARCHAR column materialization exceeds 32-bit offset capacity
// (0xF0000000 bytes). Inherits from NotImplementedException so uncaught paths fail closed
// cleanly under `tenzza_required=true`, while chunked GPU operators can catch and morsel-split.
class FlatVarcharOverflowException : public NotImplementedException {
public:
    explicit FlatVarcharOverflowException(const std::string &msg)
        : NotImplementedException(msg) {}
};

// Throws on non-OK status from native primitives C ABI.
void CheckPrimStatus(int32_t status, const char *op_name);

// Throws InterruptException immediately when the DuckDB ClientContext has been cancelled.
void CheckQueryCancelled(const ClientContext &client);

// Type mapping & sizing helpers.
bool TryMapLogicalTypeToBridgeDType(const LogicalType &type, TenzzaDType &out_dtype);
uint64_t DTypeElementBytes(TenzzaDType dtype);
uint64_t BitmaskWordCount(uint64_t row_count);

// Allocates a flat DeviceColumn on GPU VRAM with initialized metadata.
DeviceColumn AllocateDeviceColumn(const LogicalType &logical_type, TenzzaDType dtype,
                                     uint64_t row_count, uint64_t varchar_bytes,
                                     bool alloc_valid_bits, int32_t device_id);

// Sets all validity bits of a device column to 1 (valid) on GPU, zeroing tail bits.
void FillAllValidBitmaskOnGpu(DeviceColumn &col, int32_t device_id);

// Ensures a VARCHAR device column has its `lengths[row_count]` buffer populated on GPU.
void EnsureVarcharLengthsOnGpu(DeviceColumn &col, int32_t device_id);

// Creates a constant or all-NULL GPU column of length `row_count`.
DeviceColumn MakeConstantColumnOnGpu(const Value &val, const LogicalType &target_type,
                                        uint64_t row_count, int32_t device_id);
DeviceColumn MakeAllNullColumnOnGpu(const LogicalType &logical_type, uint64_t row_count,
                                       int32_t device_id);

// Produces an I32 sequence [start, start + 1, ..., start + count - 1] on GPU.
DeviceBuffer MakeArangeI32OnGpu(int64_t start, uint64_t count, int32_t device_id);

shared_ptr<ColumnDataCollection> ProjectHostCollectionByMap(
    ClientContext &client, const shared_ptr<ColumnDataCollection> &in_coll,
    const vector<idx_t> &proj_map, const vector<LogicalType> &expected_types);

// Bidirectional DuckDB <-> GPU VRAM converters.
DeviceTable UploadCollectionToTable(const ColumnDataCollection &src,
                                          const vector<ColumnBinding> &bindings,
                                          int32_t device_id);

// Incremental live-DataChunk -> GPU DeviceTable uploader preserving DuckDB
// DictionaryVector & ConstantVector VARCHAR encodings prior to ColumnDataCollection flattening.
class DataChunkTableUploader {
public:
    DataChunkTableUploader(ClientContext &client, const vector<LogicalType> &types);
    ~DataChunkTableUploader();
    DataChunkTableUploader(DataChunkTableUploader &&other) noexcept;
    DataChunkTableUploader &operator=(DataChunkTableUploader &&other) noexcept;
    DataChunkTableUploader(const DataChunkTableUploader &) = delete;
    DataChunkTableUploader &operator=(const DataChunkTableUploader &) = delete;

    void AppendChunk(DataChunk &chunk);
    uint64_t RowCount() const;
    DeviceTable Finalize(const vector<ColumnBinding> &bindings, int32_t device_id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

DeviceColumn UploadVectorToDeviceColumn(Vector &src_vec, uint64_t count,
                                        const LogicalType &logical_type, int32_t device_id);

// Only checkpointed physical DuckDB columns in original row order may be
// published. Selected rows are a query-local result and are never retained.
bool TryLoadWideBaseColumn(ClientContext &ctx, DuckTableEntry &table, uint64_t table_hash,
                           uint64_t rows, const StorageIndex &index, const LogicalType &type,
                           int32_t device_id, DeviceColumn &out,
                           const int32_t *selected_ids = nullptr, uint64_t selected_rows = 0);

struct HostColumnSlab {
    LogicalType logical_type;
    TenzzaDType dtype;
    uint64_t row_count;
    uint64_t slab_base_row;
    uint64_t first_valid_word;
    bool check_valid;
    bool is_sqlnull;
    bool is_varchar;
    bool is_native_nested;
    TenzzaColumnStorageKind storage_kind;
    uint32_t fixed_vec_dim;
    TenzzaDType fixed_vec_elem_dtype;
    uint32_t varchar_base_off;
    uint32_t nested_base_off;
    std::vector<uint64_t> valid_bits;
    std::vector<uint8_t> raw_bytes;
    std::vector<uint32_t> varchar_offsets;
    std::vector<char> varchar_chars;
    std::vector<uint32_t> nested_offsets;
    std::vector<HostColumnSlab> nested_children;

    HostColumnSlab()
        : logical_type(LogicalType::BIGINT),
          dtype(TENZZA_DTYPE_I64),
          row_count(0ULL),
          slab_base_row(0ULL),
          first_valid_word(0ULL),
          check_valid(false),
          is_sqlnull(false),
          is_varchar(false),
          is_native_nested(false),
          storage_kind(TENZZA_STORAGE_FLAT),
          fixed_vec_dim(0u),
          fixed_vec_elem_dtype(TENZZA_DTYPE_I64),
          varchar_base_off(0u),
          nested_base_off(0u) {}
};

void DownloadColumnSlabToHost(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                                 int32_t device_id, HostColumnSlab &out_slab);
void CopyHostSlabToVector(const HostColumnSlab &slab, uint64_t local_offset, uint64_t count,
                          Vector &dst_vec);
void DownloadColumnToVector(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                               int32_t device_id, Vector &dst_vec);

void DownloadTableToCollection(ClientContext &ctx, const DeviceTable &src,
                                  int32_t device_id, ColumnDataCollection &dst);

// Creates a zero-copy handle referencing a resident GpuColumnStore column in VRAM.
DeviceColumn MakeStoreRefColumn(const LogicalType &logical_type, TenzzaDType dtype,
                                   TenzzaColumnStorageKind storage_kind, uint64_t ref_table_hash,
                                   uint64_t ref_table_rows, uint32_t ref_col_idx,
                                   bool has_nulls, int32_t device_id);

// Materializes a GpuColumnStore ref column into a flat GPU column purely on GPU (no-op share if flat).
DeviceColumn MaterializeStoreRefToFlatOnGpu(const DeviceColumn &src, int32_t device_id);
void EnsureFlatOnGpu(DeviceColumn &col, int32_t device_id);
void EnsureTableFlatOnGpu(DeviceTable &tbl, int32_t device_id);

// GPU Gather, Zero-Copy Share, Clone, Slice, and Bool-to-Bitmask conversion.
struct GatherBridgeTelemetry {
    uint64_t null_free_fixed_gathers;
    uint64_t nullable_fixed_gathers;
    uint64_t table_batched_gathers;
    uint64_t table_batched_columns;
    uint64_t table_batch_syncs;
    uint64_t varchar_flat_single_pass_gathers;
    uint64_t varchar_store_ref_gathers;
    uint64_t late_mat_deferred_cols;
    uint64_t late_mat_row_id_shares;
    uint64_t late_mat_row_id_composes;
    uint64_t late_mat_payload_gather_cols;
    uint64_t late_mat_payload_gather_rows;
    uint64_t late_mat_single_col_materializes;
    uint64_t late_mat_single_col_materialize_rows;
};

GatherBridgeTelemetry GetGatherBridgeTelemetry();
void ResetGatherBridgeTelemetry();
bool IsLateMatLineageEnabled();

DeviceColumn GatherColumn(const DeviceColumn &src, const int32_t *d_row_ids,
                                uint64_t out_rows, bool allow_null_sentinel, int32_t device_id);

DeviceTable GatherTable(const DeviceTable &src, const int32_t *d_row_ids,
                              uint64_t out_rows, bool allow_null_sentinel, int32_t device_id);

DeviceTable GatherTableProjected(const DeviceTable &src,
                                 const vector<idx_t> &proj_map,
                                 const DeviceBuffer *d_row_ids_buf_or_null,
                                 const int32_t *d_row_ids,
                                 uint64_t out_rows,
                                 bool allow_null_sentinel,
                                 int32_t device_id,
                                 bool force_materialize = false);

DeviceTable MaterializeTableSliceOnGpu(const DeviceTable &src,
                                       uint64_t row_offset,
                                       uint64_t count,
                                       int32_t device_id,
                                       std::vector<uint8_t> *materialized_mask_out = nullptr);

void MaterializeSelectedColsToFlatOnGpu(const DeviceTable &src,
                                        const std::vector<uint8_t> &need_mask,
                                        int32_t device_id,
                                        std::vector<DeviceColumn> &out_cols);

// Zero-copy ref-counted column / table views (shares immutable device buffers).
DeviceColumn ShareColumn(const DeviceColumn &src);
DeviceTable ShareTable(const DeviceTable &src);

DeviceColumn CloneDeviceColumn(const DeviceColumn &src, int32_t device_id);
DeviceTable CloneDeviceTable(const DeviceTable &src, int32_t device_id);

DeviceTable SliceTable(const DeviceTable &src, uint64_t offset, uint64_t count,
                             int32_t device_id);

// Packs a BOOL device column into an LSB-first uint64_t truth bitmask (1 iff valid && true).
DeviceBuffer PackBoolColumnToBitmaskOnGpu(const DeviceColumn &bool_col, int32_t device_id);

// Computes bitwise AND of two LSB-first uint64_t row bitmasks on GPU (zeroing tail bits).
DeviceBuffer IntersectBitmasksOnGpu(const DeviceBuffer &lhs, const DeviceBuffer &rhs,
                                       uint64_t row_count, int32_t device_id);

// Compacts a masked DeviceTable on demand via select_nonzero + GatherTable
// (zero-copy share if unmasked or all rows survive).
DeviceTable CompactFilteredTableOnGpu(const DeviceTable &src, int32_t device_id);
void EnsureCompactedOnGpu(DeviceTable &tbl, int32_t device_id);

// Bit-exact GPU string-to-unsigned-integer compression (__internal_compress_string_*).
// Operates directly on FLAT, VARCHAR_NATIVE_REF, and VARCHAR_DICT_REF inputs without unpacking.
// Returns false cleanly when the native symbol is unavailable or any string overflows target width.
bool TryCompressStringColumnOnGpu(const DeviceColumn &src, const LogicalType &target_type,
                                  TenzzaDType target_dtype, int32_t device_id,
                                  DeviceColumn &dst_out);

// Scatters valid-and-true BOOL values from `src_bool` (length `src_count`) into an initially-zero
// all-valid BOOL column `dst_out` (length `dst_rows`) at `d_row_ids`. Returns false if unavailable.
bool TryScatterBoolMaskOnGpu(const DeviceColumn &src_bool, const uint32_t *d_row_ids,
                             uint64_t src_count, uint64_t dst_rows, int32_t device_id,
                             DeviceColumn &dst_out);

// Adopts an identity-transformed VARCHAR_DICT_TRANSIENT column view produced by
// the native string expression engine into an owning/borrowing DeviceColumn.
bool AdoptIdentityTransientDictView(const DeviceColumn &src, const TenzzaColumnView &src_view,
                                    const TenzzaColumnView &dst_view, uint8_t owns_codes,
                                    uint64_t out_rows, int32_t device_id, DeviceColumn &dst_out);

// Gathers a VARCHAR_DICT_REF column by `d_row_ids` into a VARCHAR_DICT_TRANSIENT column on GPU
// (preserving compressed codes and dictionary without unpacking to flat full strings).
// Returns false cleanly when unavailable so caller can fall back to IndexedStoreRef/flat gather.
bool TryGatherVarcharDictRefToTransientDictOnGpu(const DeviceColumn &src,
                                                 const int32_t *d_row_ids,
                                                 uint64_t out_rows,
                                                 bool allow_null_sentinel,
                                                 int32_t device_id,
                                                 DeviceColumn &dst_out);

} // namespace tenzza
} // namespace duckdb
