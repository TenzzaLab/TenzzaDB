// SPDX-License-Identifier: Apache-2.0
// Pure C++23 Host ABI Canary: compiles all 12 pure-C11 TenzzaDB ABI headers under
// -std=c++23 -Wall -Wextra -Werror and statically verifies wire/ABI layout invariants.

#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"
#include "tenzza_sort_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"
#include "tenzza_types.h"
#include "tenzza_tzdb_format.h"
#include "tenzza_version.h"
#include "tenzza_window_api.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <utility>

namespace tenzza::canary {

// Exercise C++23 language/library features (uz literal, std::to_underlying, std::byteswap, if consteval).
consteval bool VerifyCoreAbiLayout() {
    constexpr auto kExpectedColumnViewBytes = 160uz;
    constexpr auto kExpectedVtableSlots = 27uz;
    if consteval {
        static_assert(TENZZA_ABI_VERSION == 1u);
        static_assert(std::to_underlying(TENZZA_BACKEND_UNKNOWN) == 0);
        static_assert(std::to_underlying(TENZZA_BACKEND_CUDA) == 1);
        static_assert(std::to_underlying(TENZZA_BACKEND_ROCM) == 2);
        static_assert(std::to_underlying(TENZZA_BACKEND_METAL) == 3);

        static_assert(sizeof(TenzzaDeviceInfo::unified_memory) == 1uz);
        static_assert(offsetof(TenzzaDeviceInfo, unified_memory) < sizeof(TenzzaDeviceInfo));
        static_assert(sizeof(TenzzaDeviceInfo::name) == 128uz);

        static_assert(std::is_same_v<TenzzaStream, void *>);
        static_assert(sizeof(TenzzaColumnView) == kExpectedColumnViewBytes);
        static_assert(offsetof(TenzzaColumnView, d_data) == 0uz);
        static_assert(offsetof(TenzzaColumnView, d_offs) == 8uz);
        static_assert(offsetof(TenzzaColumnView, d_lens) == 16uz);
        static_assert(offsetof(TenzzaColumnView, d_valid_bits) == 24uz);
        static_assert(offsetof(TenzzaColumnView, store_table_hash) == 64uz);
        static_assert(offsetof(TenzzaColumnView, store_table_rows) == 72uz);
        static_assert(offsetof(TenzzaColumnView, store_col_idx) == 80uz);
        static_assert(offsetof(TenzzaColumnView, d_indexed_row_ids) == 88uz);
        static_assert(offsetof(TenzzaColumnView, d_dict_codes) == 104uz);
        static_assert(offsetof(TenzzaColumnView, dict_cardinality) == 112uz);
        static_assert(offsetof(TenzzaColumnView, dict_is_canonical) == 116uz);
        static_assert(offsetof(TenzzaColumnView, nested_num_children) == 118uz);
        static_assert(offsetof(TenzzaColumnView, nested_children) == 120uz);
        static_assert(offsetof(TenzzaColumnView, d_dict_valid_bits) == 128uz);
        static_assert(offsetof(TenzzaColumnView, fixed_vec_dim) == 136uz);
        static_assert(offsetof(TenzzaColumnView, nested_schema_hash) == 144uz);
        static_assert(std::to_underlying(TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) == 4);
        static_assert(std::to_underlying(TENZZA_STORAGE_NESTED_LIST) == 5);
        static_assert(std::to_underlying(TENZZA_STORAGE_NESTED_STRUCT) == 6);
        static_assert(std::to_underlying(TENZZA_STORAGE_NESTED_MAP) == 7);
        static_assert(std::to_underlying(TENZZA_STORAGE_FIXED_VECTOR) == 8);
        static_assert(sizeof(TenzzaMemoryArbitratorStats) > 0uz);
        static_assert(sizeof(TenzzaSpillHandle) == 24uz);
        static_assert(sizeof(TenzzaProfilerNodeRecord) > 0uz);
        static_assert(sizeof(TenzzaTransientDictOpDesc) == 24uz);

        static_assert(std::to_underlying(TENZZA_PRED_EQ) == 0);
        static_assert(std::to_underlying(TENZZA_PRED_NE) == 1);
        static_assert(std::to_underlying(TENZZA_PRED_IN) == 6);

        static_assert(sizeof(TenzzaColumnStoreAPI) == kExpectedVtableSlots * sizeof(void (*)(void)));
        static_assert(sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES);
        static_assert(TENZZA_AGG_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_JOIN_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_SORT_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_WINDOW_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_SETOP_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_STRING_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_EXPR_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_PRIMITIVES_ABI_VERSION == TENZZA_ABI_VERSION);
        static_assert(TENZZA_ABI_MINOR >= 2u);
        static_assert(static_cast<int32_t>(TENZZA_ERR_CANCELLED) == -11);
        static_assert(static_cast<int32_t>(TENZZA_PRIM_ERR_CANCELLED) == -7);
        static_assert(sizeof(TenzzaAdmissionRequest) == 32u);
        static_assert(sizeof(TenzzaAdmissionGrant) == 32u);
        static_assert(sizeof(TenzzaAdmissionStats) == 64u);
        static_assert(sizeof(TenzzaMorselPlan) == 40u);
        static_assert(sizeof(TenzzaMorselRange) == 24u);
        static_assert(TENZZA_ABI_MINOR >= 3u);
        static_assert(TENZZA_EXPR_OPCODE_COUNT == 87u);
        static_assert(static_cast<int32_t>(TENZZA_WIN_FRAME_RANGE_BOUNDED) == 5);
        static_assert(static_cast<int32_t>(TENZZA_WIN_FRAME_GROUPS_BOUNDED) == 6);
        static_assert(static_cast<int32_t>(TENZZA_AGG_OP_MODE) == 43);
        static_assert(static_cast<int32_t>(TENZZA_JOIN_VARIANT_J8_ASOF) == 8);
        static_assert(sizeof(TenzzaRegexNfaSpec) == 48u);
        static_assert(sizeof(TenzzaWindowExtFrameSpec) == 56u);
        static_assert(sizeof(TenzzaStringListAggSpec) == 88u);
        static_assert(sizeof(TenzzaMultiQuantileModeSpec) == 56u);
        static_assert(sizeof(TenzzaAsofJoinPlanDesc) == 32u);

        // Byte-exact TZDB0001 / TZMB / TZFT wire format invariants.
        constexpr std::string_view kMagic{TZDB_MAGIC_STR, TZDB_MAGIC_BYTES};
        static_assert(kMagic == "TZDB0001");
        static_assert(TZDB_OUTER_FRAME_MAGIC == 0x424D5A54u);
        static_assert(TZDB_FOOTER_MAGIC == 0x54465A54u);
        static_assert(std::byteswap(TZDB_OUTER_FRAME_MAGIC) == 0x545A4D42u);
        static_assert(std::byteswap(TZDB_FOOTER_MAGIC) == 0x545A4654u);
        static_assert(TZDB_SUPERBLOCK_BYTES == 4096u);
        static_assert(TZDB_MICROBLOCK_BYTES == 131072u);
    }
    return true;
}

static_assert(VerifyCoreAbiLayout());

uint32_t CanaryVersionStamp() noexcept {
    TenzzaDeviceInfo info{};
    info.backend_kind = TENZZA_BACKEND_METAL;
    info.unified_memory = 1u;
    TenzzaColumnView view{};
    view.store_table_hash = TENZZA_RXREP_OUT_MODE_MAGIC;
    view.store_col_idx = TENZZA_RXREP_OUT_LENGTH_UTF8;
    return static_cast<uint32_t>(info.backend_kind) +
           static_cast<uint32_t>(info.unified_memory) +
           static_cast<uint32_t>(view.store_col_idx) + TENZZA_ABI_VERSION;
}

} // namespace tenzza::canary

// M5-M8 Unified Contract Pre-Lock layout checks
static_assert(sizeof(TzdbDeleteVecBlockHeader) == 48u);
static_assert(sizeof(TzdbDeltaRgEntry) == 48u);
static_assert(sizeof(TzdbDeltaManifestTrailer) == 80u);
static_assert(sizeof(TenzzaLakehouseIoReadReq) == 32u);
static_assert(sizeof(TenzzaJsonEvalSpec) == 24u);
static_assert(sizeof(TenzzaTzdbEvalSpec) == 32u);
static_assert(sizeof(TenzzaExprJitStats) == 64u);
static_assert(sizeof(TenzzaVectorSearchSpec) == 32u);
static_assert(sizeof(TenzzaIvfPqParams) == 24u);
static_assert(static_cast<int>(TENZZA_EXPR_VARIANT_E5_JIT) == 5);

// M5 4-Axis Fusion Contract Lock checks
static_assert(TENZZA_ABI_MINOR >= 4u);
static_assert(sizeof(TenzzaBitmaskDistinctHint) == 32u);
static_assert(static_cast<int>(TENZZA_AGG_VARIANT_L2_RADIX) == 10);
static_assert(static_cast<int>(TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT) == 11);
static_assert(TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT == 0x08u);

// GPU-Based Scheduler & .tzdb vNext Sub-Page ABI Contract Lock checks
static_assert(TZDB_FOOTER_FLAG_SUBPAGE_INDEX == 16u);
static_assert(TZDB_SUBPAGE_ROWS == 7680u);
static_assert(TZDB_SUBPAGES_PER_RG == 16u);
static_assert(TZDB_SP_FLAG_OUTER_VAL_BLOCK == 1u);
static_assert(TZDB_SP_FLAG_REF_COL == 2u);
static_assert(static_cast<int>(TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) == 5);
static_assert(sizeof(TzdbSubPageColDirEntry) == 32u);
static_assert(sizeof(TzdbRgSubPageEntry) == 96u);

// Phase 4 Slice P4-6: Additive Sub-Page v2 Reset Points + TZDB_SEC_SUBPAGE_STATS + ZoneMap flags
static_assert(TZDB_ZM_FLAG_ALL_ASCII == 1u);
static_assert(TZDB_ZM_FLAG_SORTED_ASC == 2u);
static_assert(TZDB_ZM_FLAG_SORTED_DESC == 4u);
static_assert(TZDB_ZM_FLAG_UNIQUE == 8u);
static_assert(TZDB_FOOTER_FLAG_SUBPAGE_STATS == 32u);
static_assert(TZDB_EXT_SEC_MAGIC == 0x53585A54u);
static_assert(TZDB_SEC_SUBPAGE_STATS == 1u);
static_assert(TZDB_SP_FLAG_HAS_RESET_POINTS == 4u);
static_assert(std::to_underlying(TZDB_SP_RESET_NONE) == 0);
static_assert(std::to_underlying(TZDB_SP_RESET_DELTA_FOR_BP) == 1);
static_assert(std::to_underlying(TZDB_SP_RESET_ZIGZAG_BS) == 2);
static_assert(std::to_underlying(TZDB_SP_RESET_RLE) == 3);
static_assert(std::to_underlying(TZDB_SP_RESET_FIXED_REF) == 4);
static_assert(std::to_underlying(TZDB_SP_RESET_VARCHAR_REF) == 5);
static_assert(sizeof(TzdbExtSectionHeader) == 32u);
static_assert(sizeof(TzdbSubPageStatsColDirEntry) == 40u);
static_assert(sizeof(TzdbSubPageStatsEntry) == 24u);
static_assert(sizeof(TzdbSubPageResetEntry) == 24u);

// Phase 4 Slice P4-7: Additive .tzdb vNext inner codecs (ALP, FIXED_128_DELTA, VARCHAR_FSST)
static_assert(std::to_underlying(TZDB_INNER_ALP) == 9);
static_assert(std::to_underlying(TZDB_INNER_FIXED_128_DELTA) == 15);
static_assert(std::to_underlying(TZDB_INNER_VARCHAR_FSST) == 16);
static_assert(TZDB_ALP_SUBMODE_FOR_BP == 0u);
static_assert(TZDB_ALP_SUBMODE_DELTA_FOR_BP == 1u);
static_assert(TZDB_ALP_MAX_EXP == 18u);
static_assert(TZDB_F128_SUBMODE_FOR_BP == 0u);
static_assert(TZDB_F128_SUBMODE_DELTA_FOR_BP == 1u);
static_assert(TZDB_F128_SUBMODE_BYTE_SPLIT == 2u);
static_assert(TZDB_F128_SUBMODE_DICT_BS == 3u);
static_assert(TZDB_FSST_ESCAPE_CODE == 255u);
static_assert(TZDB_FSST_TABLE_BYTES == 2304u);
static_assert(sizeof(TzdbInnerAlpHeader) == 48u);
static_assert(sizeof(TzdbInnerFixed128DeltaHeader) == 48u);
static_assert(sizeof(TzdbInnerVarcharFsstHeader) == 48u);
static_assert(sizeof(TzdbRgZoneMap) == 80u);
static_assert(sizeof(TzdbChunkDesc) == 136u);
static_assert(sizeof(TzdbRgSubPageEntry) == 96u);

static_assert(static_cast<int32_t>(TENZZA_PRIM_ERR_IO) == -8);
static_assert(static_cast<int32_t>(TENZZA_PRIM_ERR_UNSUPPORTED) == -9);
static_assert(sizeof(TenzzaGpuSchedulerCaps) == 24u);
static_assert(sizeof(TenzzaGpuSchedulerConfig) == 40u);
static_assert(sizeof(TenzzaGpuSchedulerStats) == 72u);
static_assert(sizeof(TenzzaGpuSchedColChunkMeta) == 176u);
static_assert(sizeof(TenzzaGpuSchedPredSpec) == 64u);
static_assert(sizeof(TenzzaGpuSchedAggSpec) == 16u);
static_assert(sizeof(TenzzaGpuSchedScanAggDesc) == 136u);
static_assert(sizeof(TenzzaGpuSchedScanAggResult) == 96u);
static_assert(sizeof(TenzzaGpuSchedSipProbeDesc) == 192u);
static_assert(sizeof(TenzzaGpuSchedSipProbeResult) == 104u);
static_assert(sizeof(TenzzaGpuSchedSpillAggDesc) == 128u);
static_assert(sizeof(TenzzaGpuSchedSpillAggResult) == 96u);
static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_probe),
                             int32_t (*)(int32_t, TenzzaGpuSchedulerCaps *)>);
static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_create),
                             int32_t (*)(int32_t, const TenzzaGpuSchedulerConfig *, uint64_t *)>);
static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_destroy), int32_t (*)(uint64_t)>);
static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_exec_scan_agg),
                             int32_t (*)(uint64_t, const TenzzaGpuSchedScanAggDesc *,
                                         TenzzaGpuSchedScanAggResult *)>);
static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_exec_sip_probe),
                             int32_t (*)(uint64_t, const TenzzaGpuSchedSipProbeDesc *,
                                         TenzzaGpuSchedSipProbeResult *)>);
static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_exec_spill_agg),
                             int32_t (*)(uint64_t, const TenzzaGpuSchedSpillAggDesc *,
                                         TenzzaGpuSchedSpillAggResult *)>);
static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_stats),
                             int32_t (*)(uint64_t, TenzzaGpuSchedulerStats *)>);

// Phase 4 Additive Pure-C11 ABI Contract Lock checks (191 -> 199 exports)
static_assert(sizeof(TenzzaDeviceInfo) == 168u);
static_assert(std::to_underlying(TENZZA_STORAGE_FIXED_DICT_TRANSIENT) == 9);
static_assert(std::to_underlying(TENZZA_STORAGE_TRANSIENT_RLE) == 10);

static_assert(std::to_underlying(TENZZA_MORSEL_COLD_SUBPAGE) == 0);
static_assert(std::to_underlying(TENZZA_MORSEL_COLD_WHOLE_RG) == 1);
static_assert(std::to_underlying(TENZZA_MORSEL_WARM_STORE_REF) == 2);
static_assert(std::to_underlying(TENZZA_MORSEL_SPILL_SLAB) == 3);
static_assert(static_cast<uint32_t>(TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG) == (1u << 0));
static_assert(static_cast<uint32_t>(TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG) == (1u << 1));
static_assert(static_cast<uint32_t>(TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG) == (1u << 2));
static_assert(static_cast<uint32_t>(TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE) == (1u << 3));
static_assert(static_cast<uint32_t>(TENZZA_SCHED_STAGE_OP_TOP_N) == (1u << 4));
static_assert(static_cast<uint32_t>(TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING) == (1u << 5));
static_assert(TENZZA_SCHED_STAGE_FLAG_STREAM_POPULATE == (1u << 0));
static_assert(TENZZA_SCHED_STAGE_FLAG_TRANSIENT_SUBPAGE == (1u << 1));
static_assert(TENZZA_SCHED_STAGE_FLAG_DISABLE_SPECIALIZATIONS == (1u << 2));

static_assert(sizeof(TenzzaGpuSchedulerStageReq) == 144u);
static_assert(sizeof(TenzzaGpuSchedulerStageResult) == 168u);
static_assert(sizeof(TenzzaStorageRgIngestBeginDesc) == 88u);
static_assert(sizeof(TenzzaStorageRgChunkPublishDesc) == 112u);
static_assert(sizeof(TenzzaStorageRgIngestCommitResult) == 48u);
static_assert(sizeof(TenzzaStagePostAggTopkDesc) == 152u);
static_assert(sizeof(TenzzaStagePostAggTopkResult) == 80u);
static_assert(sizeof(TenzzaStageHashBuildDesc) == 184u);
static_assert(sizeof(TenzzaStageHashBuildResult) == 80u);
static_assert(sizeof(TenzzaStageMultiSinkItem) == 72u);
static_assert(sizeof(TenzzaStageMultiSinkDesc) == 120u);
static_assert(sizeof(TenzzaStageMultiSinkResult) == 72u);

static_assert(std::is_same_v<decltype(&tenzza_gpu_scheduler_exec_stage),
                             int32_t (*)(uint64_t, const TenzzaGpuSchedulerStageReq *,
                                         TenzzaGpuSchedulerStageResult *)>);
static_assert(std::is_same_v<decltype(&tenzza_device_wrap_host_uma),
                             int32_t (*)(void *, uint64_t, int32_t, void **)>);
static_assert(std::is_same_v<decltype(&tenzza_storage_begin_rg_ingest),
                             int32_t (*)(const TenzzaStorageRgIngestBeginDesc *, uint64_t *)>);
static_assert(std::is_same_v<decltype(&tenzza_storage_publish_rg_chunk),
                             int32_t (*)(uint64_t, const TenzzaStorageRgChunkPublishDesc *)>);
static_assert(std::is_same_v<decltype(&tenzza_storage_commit_rg_ingest),
                             int32_t (*)(uint64_t, uint8_t,
                                         TenzzaStorageRgIngestCommitResult *)>);
static_assert(std::is_same_v<decltype(&tenzza_stage_exec_post_agg_topk),
                             int32_t (*)(const TenzzaStagePostAggTopkDesc *,
                                         TenzzaStagePostAggTopkResult *)>);
static_assert(std::is_same_v<decltype(&tenzza_stage_exec_hash_build),
                             int32_t (*)(const TenzzaStageHashBuildDesc *,
                                         TenzzaStageHashBuildResult *)>);
static_assert(std::is_same_v<decltype(&tenzza_stage_exec_multi_sink),
                             int32_t (*)(const TenzzaStageMultiSinkDesc *,
                                         TenzzaStageMultiSinkResult *)>);
