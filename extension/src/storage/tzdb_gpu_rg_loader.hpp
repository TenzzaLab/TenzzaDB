// SPDX-License-Identifier: Apache-2.0
// Cold-load budget, upper-bound footprint, and upload-pin changes are licensed under LicenseRef-MITNAR-1.0.
// Unified pure-storage TZDB row-group GPU loader, VRAM budget/metadata/ZoneMap tautology
// pruner, verified min-max metadata extractor, and reusable RG-slice GPU column loaders.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12).
#pragma once

#include "abi/column_bridge.hpp"
#include "plan/exec_ir.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {

class ClientContext;
class DuckTableEntry;

namespace tenzza {

struct TzdbGpuColSpec {
    StorageIndex storage_idx;
    uint32_t cidx;
    LogicalType logical_type;
    TenzzaDType dtype;
    bool is_varchar;
    bool is_row_id;

    TzdbGpuColSpec()
        : cidx(0u), logical_type(LogicalType::INVALID), dtype(TENZZA_DTYPE_I64),
          is_varchar(false), is_row_id(false) {}
    TzdbGpuColSpec(StorageIndex sidx_p, uint32_t cidx_p, LogicalType lt_p, TenzzaDType dt_p,
                   bool is_v_p, bool is_rid_p = false)
        : storage_idx(sidx_p), cidx(cidx_p), logical_type(std::move(lt_p)), dtype(dt_p),
          is_varchar(is_v_p), is_row_id(is_rid_p) {}
};

enum class ColdStoreArbBudgetSource : uint8_t {
    Unknown = 0,
    AutoDefault = 1,
    EnvVramOnly = 2,
    ApiExplicit = 3,
};

struct ColdStoreBudgetInput {
    uint64_t env_store_budget_bytes;
    uint64_t env_vram_budget_bytes;
    bool env_store_budget_present;
    bool has_arb_stats;
    ColdStoreArbBudgetSource arb_budget_source;
    bool arb_env_base_borrow_permitted;
    uint64_t arb_effective_budget_bytes;
    uint64_t arb_total_vram_bytes;
    uint64_t arb_store_live_bytes;
    uint64_t arb_query_live_bytes;
    uint64_t arb_scratch_live_bytes;
    uint64_t fallback_total_vram_bytes;
    uint64_t fallback_free_vram_bytes;
    bool allow_env_base_borrowing;

    ColdStoreBudgetInput()
        : env_store_budget_bytes(0ULL), env_vram_budget_bytes(0ULL),
          env_store_budget_present(false), has_arb_stats(false),
          arb_budget_source(ColdStoreArbBudgetSource::Unknown),
          arb_env_base_borrow_permitted(false), arb_effective_budget_bytes(0ULL),
          arb_total_vram_bytes(0ULL), arb_store_live_bytes(0ULL), arb_query_live_bytes(0ULL),
          arb_scratch_live_bytes(0ULL), fallback_total_vram_bytes(0ULL),
          fallback_free_vram_bytes(0ULL), allow_env_base_borrowing(false) {}
};

struct ColdStoreBudgetBounds {
    bool budget_known;
    bool borrowing_active;
    uint64_t store_share_cap_bytes;
    uint64_t effective_admission_cap_bytes;
    uint64_t borrow_reserve_bytes;

    ColdStoreBudgetBounds()
        : budget_known(false), borrowing_active(false), store_share_cap_bytes(0ULL),
          effective_admission_cap_bytes(0ULL), borrow_reserve_bytes(0ULL) {}
};

typedef bool (*ColdColUploadFn)(void *ctx, const TzdbGpuColSpec &spec);

// GPU VRAM budget, store layout mapping, and base column resident upload helpers.
void PopulateColdStoreBudgetFromArbStats(const TenzzaMemoryArbitratorStats &st,
                                         ColdStoreBudgetInput &in_io);
ColdStoreBudgetBounds ResolveColdStoreBudgetBounds(const ColdStoreBudgetInput &in);
bool EvaluateColdColVramTight(const ColdStoreBudgetInput &in, uint64_t running_resident_bytes,
                              uint64_t est_col_bytes, uint64_t explicit_budget_override = 0ULL);
bool IsVramTightForColdColStorage(uint64_t running_resident_bytes, uint64_t est_col_bytes,
                                  uint64_t budget_bytes);
bool IsVramTightForColdBaseLoadStorage(int32_t device_id, uint64_t running_resident_bytes,
                                       uint64_t est_col_bytes);
uint64_t EstimateCoordinatedStoreBudgetBytesStorage();
uint64_t GetStoreResidentBytesSafeStorage(const TenzzaColumnStoreAPI *store);
bool MapTzdbStoreLayoutToStorageKind(int32_t layout, bool is_varchar,
                                     TenzzaColumnStorageKind &out_kind);
bool EnsureStoreBaseColumnRefsWithUploader(int32_t device_id, const TenzzaColumnStoreAPI *store,
                                           uint64_t table_hash, uint64_t total_rows,
                                           const std::vector<TzdbGpuColSpec> &specs,
                                           ColdColUploadFn upload_fn, void *upload_ctx,
                                           std::unordered_map<uint32_t, DeviceColumn> &refs_out);
bool EnsureStoreBaseColumnRefsStorage(ClientContext &client, int32_t device_id,
                                      const TzdbTableHandle *tz_or_null,
                                      DuckTableEntry *dt_or_null, const TenzzaColumnStoreAPI *store,
                                      uint64_t table_hash, uint64_t total_rows,
                                      const std::vector<TzdbGpuColSpec> &specs,
                                      std::unordered_map<uint32_t, DeviceColumn> &refs_out);

// TZDB storage metadata, saturating upper-bound column GPU footprint, touched RGs, and selective fetch.
void SetTzdbStorageStatsMeta(const TzdbTableHandle &tz);
void CollectTouchedTzdbRowGroups(const TzdbTableHandle &tz, const std::vector<uint32_t> &h_rids,
                                 std::vector<uint32_t> &touched_out);
uint64_t SumTouchedTzdbUncompBytes(const TzdbTableHandle &tz, uint32_t cidx,
                                   const std::vector<uint32_t> &touched);
uint64_t BoundTzdbFixedColGpuBytesUpper(const TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
                                        uint8_t type_width, bool is_signed, bool is_floating,
                                        bool stream_upload_available = true);
uint64_t BoundTzdbVarcharColGpuBytesUpper(const TzdbVarcharDecodeChunkDesc *chunks,
                                          uint32_t num_chunks,
                                          bool stream_upload_available = true);
uint64_t EstimateTzdbFullColGpuBytesStorage(const TzdbTableHandle &tz, uint32_t cidx,
                                            bool is_varchar, bool is_row_id);
bool ShouldSelectiveFetchColdTzdbColStorage(const TzdbTableHandle &tz, uint32_t cidx,
                                            bool is_varchar, bool is_row_id, uint64_t total_rows,
                                            uint64_t surviving_rows,
                                            uint64_t running_resident_bytes,
                                            uint64_t budget_bytes, uint64_t &est_col_bytes_out);
bool SelectiveFetchColdTzdbColsOnGpu(
    ClientContext &client, int32_t device_id, const TzdbTableHandle &tz,
    const TenzzaColumnStoreAPI *store, uint64_t total_rows,
    const std::vector<TzdbGpuColSpec> &cold_specs, const int32_t *d_row_ids, uint64_t out_rows,
    std::unordered_map<uint32_t, DeviceColumn> &gathered_out,
    std::vector<uint32_t> &remaining_upload_cidxs_out);
bool TryFetchTinyTzdbRowsToHostCollection(
    ClientContext &client, int32_t device_id, const TzdbTableHandle &tz,
    const TenzzaColumnStoreAPI *store, uint64_t table_hash, uint64_t total_rows,
    const std::vector<TzdbGpuColSpec> &final_specs, const vector<LogicalType> &out_types,
    const void *d_row_ids_u32, uint64_t out_count, const char *d2h_label,
    shared_ptr<ColumnDataCollection> &host_coll_out);

// ZoneMap tautology pruner & verified min-max metadata extractor.
void PruneTautologicalTzdbPredsStorage(const TzdbTableHandle &tz,
                                       const std::vector<TzdbGpuColSpec> &col_specs,
                                       const vector<ColumnBinding> &col_bindings,
                                       vector<unique_ptr<Expression>> &preds_io);
bool TryExtractVerifiedColMinMaxMetadata(ClientContext &client, const ExecNode &agg_node,
                                         const Expression &val_expr, TenzzaDType val_dtype,
                                         const LogicalType &val_logical_type, int64_t &min_out,
                                         int64_t &max_out, bool &is_signed_out);

// Reusable RG-slice GPU loader & resident-VRAM RG span helpers (scan-limit / SIP RG-batch callers).
bool VerifyTableStoreRefsResidentStorage(const DeviceTable &tbl);
bool CheckTzdbColsResidentStorage(const TenzzaColumnStoreAPI *store, uint64_t table_hash,
                                  uint64_t total_rows, const std::vector<TzdbGpuColSpec> &specs,
                                  std::vector<TenzzaColumnStorageKind> &kinds_out);
uint64_t EstimateTzdbRgsColdGpuBytes(const TzdbTableHandle &tz,
                                     const std::vector<TzdbGpuColSpec> &specs,
                                     const std::vector<uint32_t> &rg_ids,
                                     uint64_t surviving_rows);
bool SliceResidentTzdbRgsToDeviceCols(const TzdbTableHandle &tz, const TenzzaColumnStoreAPI *store,
                                      uint64_t table_hash, uint64_t table_rows,
                                      const std::vector<TzdbGpuColSpec> &specs,
                                      const std::vector<uint32_t> &rg_ids, uint64_t surviving_rows,
                                      int32_t device_id, bool allow_lazy_bitmask,
                                      uint64_t live_headroom_bytes,
                                      std::vector<DeviceColumn> &cols_out,
                                      bool &used_lazy_bitmask_out, DeviceBuffer &bitmask_out);
void CopyTzdbRgValidityBitsRange(const uint64_t *src_bits_or_null, uint64_t src_rows,
                                 uint64_t dst_row_offset, std::vector<uint64_t> &dst_bits,
                                 bool &any_null_out);
bool LoadTzdbColumnRgsToGpu(const TzdbTableHandle &tz, const TzdbGpuColSpec &spec,
                            const std::vector<uint32_t> &rg_ids, uint64_t total_rows,
                            int32_t device_id, DeviceColumn &col_out);

} // namespace tenzza
} // namespace duckdb
