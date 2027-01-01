// SPDX-License-Identifier: Apache-2.0
// Stateless AST/filter/chunk/agg/join lowerer, SIP host Bloom+HT builder, descriptor
// filler, and DuckDB result emitter for GPU-Based Scheduler ([OWNER:PLANNER_LOWER]).
// Strict -std=c++11; ZERO executor/ or optimizer/ includes; ZERO SC-07/SC-08 violations.
#pragma once

#include "plan/exec_ir.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"

#include "duckdb/common/types/column/column_data_collection.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
class ClientContext;
namespace tenzza {

struct GpuSchedulerQuickProbe {
    std::shared_ptr<TzdbTableHandle> tz_handle;
    std::vector<uint32_t> required_tzdb_cols;
    uint64_t total_rows = 0ULL;
    GpuSchedulerRouteKind candidate_route = GpuSchedulerRouteKind::CpuOnly;
    bool is_metadata_only_agg = false;
    bool has_preds = false;
    bool has_varchar_dict_group_key = false;
    bool has_stage_ir_ext = false;
};

struct GpuSchedSipHostTables {
    uint64_t bloom_num_bits = 64ULL, bloom_hash_seed = 0x517CC1B727220A95ULL, ht_slot_count = 1ULL, build_non_null_rows = 0ULL;
    std::vector<uint64_t> bloom_bits;
    std::vector<int64_t> ht_keys, ht_payloads;
    std::vector<uint8_t> ht_occupied;
};

struct GpuSchedAggHostBufs {
    std::vector<std::vector<int64_t>> gk, ahi;
    std::vector<std::vector<uint8_t>> gv, av;
    std::vector<std::vector<uint64_t>> alo;
    std::vector<int64_t *> gkp, ahip;
    std::vector<uint8_t *> gvp, avp;
    std::vector<uint64_t *> alop;
    void Allocate(uint32_t ng, uint32_t na, uint32_t max_groups);
};

enum class GpuSchedAggOutKind : uint8_t { COUNT_STAR = 0, COUNT_COL, SUM_I128, SUM_F64, MIN_I64, MAX_I64, MIN_F64, MAX_F64, AVG_I128, AVG_F64 };

struct GpuSchedGroupKeyOutSpec {
    uint32_t payload_slot = 0u, spill_col_slot = 0u, tzdb_col_idx = 0u;
    LogicalType tzdb_type = LogicalType::BIGINT, output_type = LogicalType::BIGINT;
    bool has_shell_delta = false, is_from_build = false, is_varchar_dict = false;
    __int128 shell_delta = 0;
    std::vector<std::string> varchar_dict_strings;
};

struct GpuSchedAggOutSpec {
    GpuSchedAggOutKind kind = GpuSchedAggOutKind::COUNT_STAR;
    uint32_t primary_slot = 0u, aux_count_slot = 0xFFFFFFFFu;
    uint8_t decimal_scale = 0u;
    LogicalType input_type = LogicalType::BIGINT, output_type = LogicalType::BIGINT;
    bool has_shell_delta = false, input_is_unsigned_u64 = false;
    __int128 shell_delta = 0;
};

struct GpuSchedSipPairOutColSpec {
    bool from_probe = true, has_shell_delta = false;
    uint32_t tzdb_col_idx = 0u; size_t build_col_idx = 0u;
    LogicalType src_type = LogicalType::BIGINT, out_type = LogicalType::BIGINT;
    __int128 shell_delta = 0;
};

struct GpuSchedulerLoweredPlan {
    GpuSchedulerRouteKind route = GpuSchedulerRouteKind::CpuOnly;
    bool supports_spill = false, sip_pair_mode = false, sip_key_has_delta = false, sip_has_build_payload = false;
    bool has_topn_order = false, has_computed_agg_expr = false, has_having_expr = false, has_varchar_dict_group_key = false;
    bool warm_plan_valid = false;
    std::shared_ptr<TzdbTableHandle> tz_handle;
    uint32_t num_rgs = 0u, limit_k = 0u, order_agg_slot = 0u, sip_join_kind = TENZZA_GPUSCHED_JOIN_INNER;
    uint64_t offset_m = 0ULL;
    uint8_t order_desc = 0u;
    std::vector<uint32_t> filter_tzdb_cols, payload_tzdb_cols, spill_input_tzdb_cols;
    std::vector<TenzzaGpuSchedColChunkMeta> filter_chunks, payload_chunks, spill_input_chunks;
    std::vector<TenzzaGpuSchedPredSpec> preds;
    std::vector<uint32_t> pred_in_offsets, pred_e3_indices, group_key_payload_slots, spill_group_key_slots;
    std::vector<int64_t> in_set_pool;
    std::vector<TenzzaExprProgramDesc> e3_progs;
    std::vector<TenzzaGpuSchedAggSpec> agg_specs, spill_agg_specs;
    std::vector<GpuSchedGroupKeyOutSpec> group_key_outs;
    std::vector<GpuSchedAggOutSpec> agg_outs;
    TenzzaExprProgramDesc computed_agg_expr{}, having_expr{};
    std::vector<uint8_t> stage_ir_blob;
    std::vector<uint32_t> fd_stripped_group_indices;

    // Unified single-table column layout for TENZZA_MORSEL_WARM_STORE_REF.
    std::vector<uint32_t> warm_tzdb_cols;
    std::vector<TenzzaGpuSchedPredSpec> warm_preds;
    std::vector<uint32_t> warm_pred_in_offsets, warm_pred_e3_indices, warm_group_key_slots;
    std::vector<TenzzaExprProgramDesc> warm_e3_progs;
    std::vector<TenzzaGpuSchedAggSpec> warm_agg_specs;
    TenzzaExprProgramDesc warm_computed_agg_expr{};
    std::vector<uint8_t> warm_stage_ir_blob;

    const ExecNode *sip_build_child = nullptr, *sip_join_node = nullptr, *core_node = nullptr;
    size_t sip_build_key_col_idx = 0u, sip_build_payload_col_idx = 0u;
    LogicalType sip_join_key_type = LogicalType::BIGINT, sip_build_payload_type = LogicalType::BIGINT;
    __int128 sip_build_to_probe_key_delta = 0;
    std::vector<GpuSchedSipPairOutColSpec> sip_pair_outs;
    std::vector<const ExecNode *> post_ops_bottom_up;
    vector<ColumnBinding> core_output_bindings;
    vector<LogicalType> core_output_types, root_output_types;
    void FinalizePredPointers();
};

uint64_t ComputeTzdbColMeasuredBytes(const TzdbTableHandle &tz, uint32_t col_idx);
uint32_t ComputeSafeScanAggMaxGroups(uint64_t total_rows, uint32_t ng, uint32_t na, uint64_t live_budget_bytes);
uint32_t ComputeSafeSpillAggMaxGroups(uint64_t total_rows);

void FillGpuSchedScanAggDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok,
                             uint32_t mg, GpuSchedAggHostBufs &b, TenzzaGpuSchedScanAggDesc &out);
void FillGpuSchedWarmScanAggDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok,
                                 uint32_t mg, GpuSchedAggHostBufs &b, TenzzaGpuSchedScanAggDesc &out);
void FillGpuSchedSpillAggDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok,
                              uint64_t live_budget_bytes, uint32_t mg, GpuSchedAggHostBufs &b,
                              TenzzaGpuSchedSpillAggDesc &out);
void FillGpuSchedSipProbeDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok,
                              const GpuSchedSipHostTables &st, const uint64_t *d_bloom,
                              const int64_t *d_keys, const uint8_t *d_occ, const int64_t *d_pay,
                              uint32_t mg, GpuSchedAggHostBufs *ab, int64_t **pr, uint64_t **pb,
                              uint8_t **pv, TenzzaGpuSchedSipProbeDesc &out);

bool ProbeGpuSchedulerTzdbFootprint(ClientContext &ctx, const ExecNode &root, GpuSchedulerQuickProbe &out);
bool LowerExecTreeForGpuScheduler(ClientContext &ctx, const ExecNode &root, GpuSchedulerRouteKind target_route,
                                  bool supports_spill, bool prefer_direct_fd, GpuSchedulerLoweredPlan &out,
                                  std::string &err_out, bool allow_tier2_specializations = true);
bool BuildSipHostTables(const GpuSchedulerLoweredPlan &plan, const ColumnDataCollection &build_coll,
                        GpuSchedSipHostTables &tables_out, bool &has_null_bp, std::string &err_out);
bool EmitGpuSchedAggResultToCollection(ClientContext &ctx, const GpuSchedulerLoweredPlan &plan,
                                       uint64_t out_rows, const GpuSchedAggHostBufs &bufs,
                                       ColumnDataCollection &out_collection, std::string &err_out);
bool EmitGpuSchedSipPairsToCollection(ClientContext &ctx, const GpuSchedulerLoweredPlan &plan,
                                      const ColumnDataCollection &build_coll, uint64_t out_rows,
                                      const std::vector<int64_t> &probe_row_ids,
                                      const std::vector<uint64_t> &build_row_idxs,
                                      const std::vector<uint8_t> &build_valid,
                                      ColumnDataCollection &out_collection, std::string &err_out);

} // namespace tenzza
} // namespace duckdb
