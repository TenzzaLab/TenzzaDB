// SPDX-License-Identifier: Apache-2.0
// Declarative 1:M Physical Kernel Registry (strict -std=c++11).
// Maps <= 10 logical relational operator classes onto specialized physical variants
// while preserving backwards-compatible operator_family telemetry names.

#include "planner/kernel_registry.hpp"

#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace duckdb {
namespace tenzza {

namespace {

double SafeRows(const KernelCostFeatures &f) {
    return f.row_count > 0 ? static_cast<double>(f.row_count) : 1.0;
}

double SafeNdv(const KernelCostFeatures &f) {
    if (f.ndv_estimate > 0) {
        return static_cast<double>(f.ndv_estimate);
    }
    const double rows = SafeRows(f);
    return rows > 10.0 ? rows * 0.1 : 1.0;
}

double SafeSelectivity(const KernelCostFeatures &f) {
    if (f.selectivity < 0.0) {
        return 0.0;
    }
    if (f.selectivity > 1.0) {
        return 1.0;
    }
    return f.selectivity;
}

double SafeAvgStrLen(const KernelCostFeatures &f) {
    return f.avg_str_len > 0.0 ? f.avg_str_len : 16.0;
}

// ---------------------------------------------------------------------------
// Eligibility predicates (strict -std=c++11 function pointers)
// ---------------------------------------------------------------------------

bool PredAlways(const KernelCostFeatures &) {
    return true;
}

bool PredGpuOnly(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredGpuEmptyPruned(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.is_compressed_storage && SafeSelectivity(f) <= 0.0;
}

bool PredNativeEmpty(const KernelCostFeatures &f) {
    return f.row_count == 0 && SafeSelectivity(f) <= 0.0;
}

bool PredScanCompressedFixed(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_string_key;
}

bool PredScanSparseRg(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredExprLift(const KernelCostFeatures &f) {
    return !f.has_complex_expr;
}

bool PredExprConstantRow(const KernelCostFeatures &f) {
    return f.row_count <= 1 && !f.has_complex_expr;
}

bool PredStrCompressed(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_distinct &&
           (f.is_compressed_storage || f.row_count == 0);
}

bool PredStrContainsGrouped(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.key_count > 0;
}

bool PredStrDistinct(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.has_distinct && f.key_count == 0;
}

bool PredStrKeyAgg(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.has_string_key && f.key_count > 0 && f.agg_count > 0;
}

bool PredStrCountTopN(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.has_string_key && f.limit_k > 0;
}

bool PredStrDistinctGroup(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.has_string_key && f.has_distinct;
}

bool PredStrLengthAvgCompressed(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.is_compressed_storage && f.key_count > 0 && f.agg_count > 0;
}

bool PredStrLengthAvgStreaming(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.key_count > 0 && f.agg_count > 0;
}

bool PredAggTreeRle(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_distinct && !f.has_string_key &&
           (f.is_compressed_storage || f.row_count == 0);
}

bool PredAggStorageMinMax(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.is_compressed_storage && !f.has_nulls &&
           !f.has_distinct && !f.has_complex_expr && SafeSelectivity(f) >= 1.0;
}

bool PredAggFixedDistinct(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.has_distinct && !f.has_string_key;
}

bool PredAggStreamingFixed(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_distinct && !f.has_string_key;
}

bool PredAggSmemDirect(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_string_key && !f.has_distinct &&
           f.ndv_estimate <= 65536ULL;
}

bool PredAggSubtreeMulti(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_string_key && f.agg_count >= 2;
}

bool PredAggSelectiveTopN(const KernelCostFeatures &f) {
    return !f.is_cpu_device && SafeSelectivity(f) < 0.2 && f.limit_k > 0;
}

bool PredAggCompositeStrTopN(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.has_string_key && f.key_count >= 2 && f.limit_k > 0;
}

bool PredAggPairStats(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_string_key && f.key_count == 2;
}

bool PredJoinBroadcast(const KernelCostFeatures &f) {
    return f.ndv_estimate <= 262144ULL;
}

bool PredJoinPersistentDecimal(const KernelCostFeatures &f) {
    return f.has_complex_expr || f.agg_count > 0;
}

bool PredSortRadixTopN(const KernelCostFeatures &f) {
    return !f.is_cpu_device && (f.limit_k == 0 || f.limit_k <= 4096ULL);
}

bool PredLimitUnorderedFast(const KernelCostFeatures &f) {
    return !f.has_order_by;
}

// ---------------------------------------------------------------------------
// Cost estimators in microseconds (strict -std=c++11 function pointers)
// ---------------------------------------------------------------------------

double CostConstantTiny(const KernelCostFeatures &) {
    return 0.5;
}

double CostStoragePrunedEmpty(const KernelCostFeatures &) {
    return 1.0;
}

double CostScanSparseRg(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double sel = SafeSelectivity(f);
    // Low fixed pruning overhead; linear in surviving RowGroups, steeper at high selectivity.
    return 4.0 + rows * (0.00008 + sel * 0.0032);
}

double CostScanCompressedFixed(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double per_row = f.is_compressed_storage ? 0.00055 : 0.0014;
    return 8.0 + rows * per_row;
}

double CostScanNativeFiltered(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double per_row = f.is_cpu_device ? 0.0085 : 0.0026;
    return 25.0 + rows * per_row;
}

double CostExprLift(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double per_row = f.is_cpu_device ? 0.0040 : 0.0006;
    return 4.0 + rows * per_row;
}

double CostExprConstantRow(const KernelCostFeatures &) {
    return 1.0;
}

double CostExprBytecodeVm(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double per_row = f.is_cpu_device ? 0.0105 : 0.0022;
    return 15.0 + rows * per_row;
}

double CostStrCompressed(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double len = SafeAvgStrLen(f);
    return 6.0 + rows * (0.0012 + len * 0.00008);
}

double CostStrFlat(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double len = SafeAvgStrLen(f);
    const double base = f.is_cpu_device ? 0.012 : 0.0035;
    return 20.0 + rows * base * (1.0 + len * 0.015);
}

double CostStrContainsGrouped(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double len = SafeAvgStrLen(f);
    return 12.0 + rows * (0.0018 + len * 0.00010);
}

double CostStrDistinct(const KernelCostFeatures &f) {
    return 10.0 + SafeRows(f) * 0.0015 + SafeNdv(f) * 0.004;
}

double CostStrKeyAgg(const KernelCostFeatures &f) {
    return 14.0 + SafeRows(f) * 0.0022 + SafeNdv(f) * 0.005;
}

double CostStrCountTopN(const KernelCostFeatures &f) {
    return 11.0 + SafeRows(f) * 0.0019 + static_cast<double>(f.limit_k) * 0.05;
}

double CostStrDistinctGroup(const KernelCostFeatures &f) {
    return 16.0 + SafeRows(f) * 0.0028 + SafeNdv(f) * 0.008;
}

double CostStrLengthAvgCompressed(const KernelCostFeatures &f) {
    return 13.0 + SafeRows(f) * 0.0017;
}

double CostStrLengthAvgStreaming(const KernelCostFeatures &f) {
    return 24.0 + SafeRows(f) * 0.0032;
}

double CostAggTreeRle(const KernelCostFeatures &f) {
    const double null_factor = f.has_nulls ? 1.8 : 1.0;
    return 4.0 + SafeRows(f) * 0.00035 * null_factor;
}

double CostAggStorageMinMax(const KernelCostFeatures &f) {
    return 5.0 + SafeRows(f) * 0.00050;
}

double CostAggFixedDistinct(const KernelCostFeatures &f) {
    return 8.0 + SafeRows(f) * 0.0012 + SafeNdv(f) * 0.003;
}

double CostAggStreamingIntSum(const KernelCostFeatures &f) {
    return 12.0 + SafeRows(f) * 0.0016;
}

double CostAggNativeUngrouped(const KernelCostFeatures &f) {
    const double per_row = f.is_cpu_device ? 0.0085 : 0.0028;
    return 25.0 + SafeRows(f) * per_row;
}

double CostAggSmemDirect(const KernelCostFeatures &f) {
    return 5.0 + SafeRows(f) * 0.0005 + SafeNdv(f) * 0.001;
}

double CostAggGlobalHash(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double ndv = SafeNdv(f);
    if (f.is_cpu_device) {
        return 30.0 + rows * 0.012 + ndv * 0.025;
    }
    const bool tight_vram =
        f.vram_budget_bytes > 0 && f.ndv_estimate > 0 &&
        f.ndv_estimate * 128ULL > f.vram_budget_bytes;
    if (!tight_vram && ndv <= 1000000.0) {
        return 15.0 + rows * 0.0018 + ndv * 0.004;
    }
    // L2 cache thrashing or tight-VRAM spill penalty on global atomic hash tables.
    return 15.0 + rows * 0.0055 + ndv * 0.015;
}

double CostAggRadixPartitioned(const KernelCostFeatures &f) {
    // Higher fixed partitioning pass overhead, linear coalesced reduction at high NDV.
    return 80.0 + SafeRows(f) * 0.0024 + SafeNdv(f) * 0.003;
}

double CostAggSubtreeMulti(const KernelCostFeatures &f) {
    const bool tight_vram =
        f.vram_budget_bytes > 0 && f.ndv_estimate > 0 &&
        f.ndv_estimate * 128ULL > f.vram_budget_bytes;
    if (tight_vram) {
        return 40.0 + SafeRows(f) * 0.0060 + SafeNdv(f) * 0.015;
    }
    return 20.0 + SafeRows(f) * 0.0020 + SafeNdv(f) * 0.005;
}

double CostAggSelectiveTopN(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double sel = SafeSelectivity(f);
    return 8.0 + rows * sel * 0.0020 + static_cast<double>(f.limit_k) * 0.05;
}

double CostAggFixedDistinctTopN(const KernelCostFeatures &f) {
    return 14.0 + SafeRows(f) * 0.0020 + SafeNdv(f) * 0.006;
}

double CostAggCompositeStrTopN(const KernelCostFeatures &f) {
    return 18.0 + SafeRows(f) * 0.0025 + static_cast<double>(f.limit_k) * 0.06;
}

double CostAggStreamingGrouped(const KernelCostFeatures &f) {
    return 35.0 + SafeRows(f) * 0.0040 + SafeNdv(f) * 0.008;
}

double CostJoinBroadcast(const KernelCostFeatures &f) {
    const double per_row = f.is_cpu_device ? 0.0090 : 0.0016;
    return 12.0 + SafeRows(f) * per_row + SafeNdv(f) * 0.004;
}

double CostJoinChained(const KernelCostFeatures &f) {
    const double per_row = f.is_cpu_device ? 0.0110 : 0.0022;
    return 45.0 + SafeRows(f) * per_row + SafeNdv(f) * 0.003;
}

double CostJoinPersistentDecimal(const KernelCostFeatures &f) {
    const double per_row = f.is_cpu_device ? 0.0100 : 0.0020;
    return 35.0 + SafeRows(f) * per_row + SafeNdv(f) * 0.0035;
}

double CostSortRadixTopN(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double k_term = f.limit_k > 0 ? static_cast<double>(f.limit_k) * 0.02
                                        : rows * 0.0015;
    return 8.0 + rows * 0.0009 + k_term;
}

double CostSortNativeOrdered(const KernelCostFeatures &f) {
    const double per_row = f.is_cpu_device ? 0.0140 : 0.0032;
    return 30.0 + SafeRows(f) * per_row;
}

double CostWindowNative(const KernelCostFeatures &f) {
    const double per_row = f.is_cpu_device ? 0.0140 : 0.0035;
    return 25.0 + SafeRows(f) * per_row;
}

double CostSetOpNative(const KernelCostFeatures &f) {
    const double per_row = f.is_cpu_device ? 0.0100 : 0.0025;
    return 20.0 + SafeRows(f) * per_row;
}

double CostLimitUnorderedFast(const KernelCostFeatures &f) {
    const double k = f.limit_k > 0 ? static_cast<double>(f.limit_k) : 1.0;
    return 2.0 + k * 0.001;
}

double CostLimitNativeSlice(const KernelCostFeatures &f) {
    const double k_term = f.limit_k > 0 ? static_cast<double>(f.limit_k) * 0.005
                                        : SafeRows(f) * 0.0005;
    return 10.0 + k_term;
}

// ---------------------------------------------------------------------------
// Internal Registry Storage
// ---------------------------------------------------------------------------

struct RegistryStorage {
    std::mutex mu;
    std::vector<PhysicalKernelDescriptor> descriptors;
    std::unordered_map<std::string, size_t> index_by_id;
    std::unordered_map<std::string, std::string> family_to_default_variant;
    std::unordered_map<std::string, int32_t> family_to_default_priority;
};

RegistryStorage &GetStorage() {
    static RegistryStorage storage;
    return storage;
}

std::once_flag &GetBuiltinOnceFlag() {
    static std::once_flag flag;
    return flag;
}

bool IsValidOpClass(LogicalOpClass cls) {
    return static_cast<size_t>(cls) < static_cast<size_t>(TENZZA_LOGICAL_OP_CLASS_COUNT);
}

bool RegisterLocked(RegistryStorage &storage, const PhysicalKernelDescriptor &desc) {
    if (desc.variant_id.empty() || !IsValidOpClass(desc.op_class)) {
        return false;
    }
    if (storage.index_by_id.find(desc.variant_id) != storage.index_by_id.end()) {
        return false;
    }
    const size_t idx = storage.descriptors.size();
    storage.descriptors.push_back(desc);
    storage.index_by_id[desc.variant_id] = idx;
    if (!desc.operator_family.empty()) {
        std::unordered_map<std::string, int32_t>::iterator fam_it =
            storage.family_to_default_priority.find(desc.operator_family);
        if (fam_it == storage.family_to_default_priority.end() ||
            desc.priority > fam_it->second) {
            storage.family_to_default_variant[desc.operator_family] = desc.variant_id;
            storage.family_to_default_priority[desc.operator_family] = desc.priority;
        }
    }
    return true;
}

bool IsGeneralFallbackVariantId(const std::string &id) {
    return id == "scan.filtered" || id == "scan.empty" ||
           id == "expr.e2_constant_row" || id == "expr.e3_bytecode_vm" ||
           id == "expr.e4_microtile" ||
           id == "str.s2_flat" || id == "str.regex_nfa" || id == "str.unicode_case_2pass" ||
           id == "agg.u4_ungrouped" || id == "agg.a4_global_hash" ||
           id == "agg.a5_radix_partitioned" || id == "agg.string_list_t1" ||
           id == "agg.multi_quantile_mode_t1" ||
           id == "join.j2_chained" || id == "join.j2_chained_probe" ||
           id == "join.j3_radix_partitioned" || id == "join.j5_range_nlj" ||
           id == "join.j6_skew_coop" || id == "join.j7_sort_merge_range" || id == "join.j8_asof" ||
           id == "sort.native_ordered_scan" || id == "sort.v2_multi_key_gpu" ||
           id == "sort.v2_topn_gpu" ||
           id == "window.native" || id == "window.native_gpu" || id == "window.general_t1" ||
           id == "setop.native" || id == "setop.native_gpu" ||
           id == "limit.slice";
}

bool InferIsSpecialization(const PhysicalKernelDescriptor &desc) {
    if (desc.is_specialization) {
        return true;
    }
    if (IsGeneralFallbackVariantId(desc.variant_id)) {
        return false;
    }
    return desc.tier == KernelTierKind::COMPRESSED_FAST ||
           desc.tier == KernelTierKind::FUSED_AOT;
}

PhysicalKernelDescriptor MakeDesc(const char *variant_id, LogicalOpClass op_class,
                                  const char *operator_family, KernelTierKind tier,
                                  int32_t priority, bool supports_cpu,
                                  bool supports_compressed, KernelPredicateFn is_eligible,
                                  KernelCostFn estimate_cost_us, const char *description,
                                  bool explicit_specialization = false) {
    PhysicalKernelDescriptor d;
    d.variant_id = variant_id;
    d.op_class = op_class;
    d.operator_family = operator_family;
    d.tier = tier;
    d.priority = priority;
    d.supports_cpu = supports_cpu;
    d.supports_compressed = supports_compressed;
    d.is_specialization = explicit_specialization;
    d.is_specialization = InferIsSpecialization(d);
    d.is_eligible = is_eligible;
    d.estimate_cost_us = estimate_cost_us;
    d.description = description;
    return d;
}

void RegisterBuiltinDescriptorsOnce() {
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);

    // 1. SCAN_FILTER
    RegisterLocked(storage, MakeDesc(
        "scan.compressed_fixed", LogicalOpClass::SCAN_FILTER, "point_select_fixed",
        KernelTierKind::COMPRESSED_FAST, 85, false, true,
        PredScanCompressedFixed, CostScanCompressedFixed,
        "Compressed fixed-width scan and point selection with block ZoneMaps"));
    RegisterLocked(storage, MakeDesc(
        "scan.sparse_rg", LogicalOpClass::SCAN_FILTER, "streaming_sparse_filtered_scan",
        KernelTierKind::COMPRESSED_FAST, 90, false, true,
        PredScanSparseRg, CostScanSparseRg,
        "RowGroup-pruned sparse slice scan over surviving storage segments"));
    RegisterLocked(storage, MakeDesc(
        "scan.storage_pruned_empty", LogicalOpClass::SCAN_FILTER, "storage_pruned_empty",
        KernelTierKind::COMPRESSED_FAST, 100, false, true,
        PredGpuEmptyPruned, CostStoragePrunedEmpty,
        "Exact O(1) storage ZoneMap empty-result pruning"));
    RegisterLocked(storage, MakeDesc(
        "scan.filtered", LogicalOpClass::SCAN_FILTER, "filtered_scan",
        KernelTierKind::NATIVE_PIPELINE, 50, true, false,
        PredAlways, CostScanNativeFiltered,
        "General native filtered scan over resident morsels"));
    RegisterLocked(storage, MakeDesc(
        "scan.empty", LogicalOpClass::SCAN_FILTER, "empty_result",
        KernelTierKind::NATIVE_PIPELINE, 95, true, true,
        PredNativeEmpty, CostConstantTiny,
        "Logically proven empty relation scan"));

    // 2. EXPR_EVAL
    RegisterLocked(storage, MakeDesc(
        "expr.e1_lift", LogicalOpClass::EXPR_EVAL, "linear_aggregate_scan",
        KernelTierKind::FUSED_AOT, 90, true, true,
        PredExprLift, CostExprLift,
        "Lifted and fused affine scalar expression evaluation"));
    RegisterLocked(storage, MakeDesc(
        "expr.e2_constant_row", LogicalOpClass::EXPR_EVAL, "constant_row",
        KernelTierKind::NATIVE_PIPELINE, 95, true, true,
        PredExprConstantRow, CostExprConstantRow,
        "Constant scalar row evaluation without base table scan"));
    RegisterLocked(storage, MakeDesc(
        "expr.e3_bytecode_vm", LogicalOpClass::EXPR_EVAL, "expression_get",
        KernelTierKind::NATIVE_PIPELINE, 60, true, false,
        PredAlways, CostExprBytecodeVm,
        "General bytecode expression VM evaluator"));

    // 3. STRING_OP
    RegisterLocked(storage, MakeDesc(
        "str.s1_compressed", LogicalOpClass::STRING_OP, "filtered_string_contains_count",
        KernelTierKind::COMPRESSED_FAST, 95, false, true,
        PredStrCompressed, CostStrCompressed,
        "Compressed LocalDict and FSST early-exit string predicate evaluation"));
    RegisterLocked(storage, MakeDesc(
        "str.s2_flat", LogicalOpClass::STRING_OP, "streaming_text_min",
        KernelTierKind::NATIVE_PIPELINE, 60, true, false,
        PredAlways, CostStrFlat,
        "Flat UTF-8 streaming and native string evaluation"));
    RegisterLocked(storage, MakeDesc(
        "str.s3_contains_grouped", LogicalOpClass::STRING_OP,
        "filtered_string_contains_grouped_agg",
        KernelTierKind::FUSED_AOT, 85, false, true,
        PredStrContainsGrouped, CostStrContainsGrouped,
        "Predicate-first substring filter fused with grouped string aggregation"));
    RegisterLocked(storage, MakeDesc(
        "str.s4_distinct", LogicalOpClass::STRING_OP, "ungrouped_string_distinct",
        KernelTierKind::COMPRESSED_FAST, 88, false, true,
        PredStrDistinct, CostStrDistinct,
        "Compressed and streaming exact ungrouped VARCHAR distinct count"));
    RegisterLocked(storage, MakeDesc(
        "str.s5_key_agg", LogicalOpClass::STRING_OP, "grouped_string_key_agg",
        KernelTierKind::FUSED_AOT, 82, false, true,
        PredStrKeyAgg, CostStrKeyAgg,
        "Fused string transform key extraction and grouped aggregation"));
    RegisterLocked(storage, MakeDesc(
        "str.s6_count_topn", LogicalOpClass::STRING_OP, "grouped_string_count_topn",
        KernelTierKind::FUSED_AOT, 84, false, true,
        PredStrCountTopN, CostStrCountTopN,
        "Blocked-Bloom compressed string group count Top-N"));
    RegisterLocked(storage, MakeDesc(
        "str.s7_distinct_group", LogicalOpClass::STRING_OP, "grouped_string_distinct_agg",
        KernelTierKind::FUSED_AOT, 80, false, true,
        PredStrDistinctGroup, CostStrDistinctGroup,
        "Grouped string key with exact distinct aggregate"));
    RegisterLocked(storage, MakeDesc(
        "str.s8_length_avg_topn", LogicalOpClass::STRING_OP, "grouped_fixed_length_avg_topn",
        KernelTierKind::COMPRESSED_FAST, 83, false, true,
        PredStrLengthAvgCompressed, CostStrLengthAvgCompressed,
        "Compressed FSST/LocalDict string length average grouped Top-N"));
    RegisterLocked(storage, MakeDesc(
        "str.s9_streaming_length_avg", LogicalOpClass::STRING_OP, "streaming_length_avg",
        KernelTierKind::FUSED_AOT, 70, false, false,
        PredStrLengthAvgStreaming, CostStrLengthAvgStreaming,
        "Streaming flat string length average grouped Top-N"));
    RegisterLocked(storage, MakeDesc(
        "str.regex_nfa", LogicalOpClass::STRING_OP, "string_regex_nfa",
        KernelTierKind::NATIVE_PIPELINE, 55, false, false,
        PredGpuOnly, CostStrFlat,
        "Unified Tier-1 GPU Thompson/PikeVM NFA regex engine with captures"));
    RegisterLocked(storage, MakeDesc(
        "str.unicode_case_2pass", LogicalOpClass::STRING_OP, "string_unicode_case",
        KernelTierKind::NATIVE_PIPELINE, 54, false, false,
        PredGpuOnly, CostStrFlat,
        "Tier-1 2-pass variable-length Unicode UPPER/LOWER transform"));

    // 4. UNGROUPED_AGG
    RegisterLocked(storage, MakeDesc(
        "agg.a0_tree_rle", LogicalOpClass::UNGROUPED_AGG, "ungrouped_fixed_aggregate",
        KernelTierKind::COMPRESSED_FAST, 95, false, true,
        PredAggTreeRle, CostAggTreeRle,
        "Compressed RLE run-weighted and tree-reduced ungrouped fixed aggregation"));
    RegisterLocked(storage, MakeDesc(
        "agg.u1_storage_minmax", LogicalOpClass::UNGROUPED_AGG, "storage_minmax",
        KernelTierKind::COMPRESSED_FAST, 90, false, true,
        PredAggStorageMinMax, CostAggStorageMinMax,
        "Exact storage ZoneMap ungrouped MIN/MAX metadata aggregation"));
    RegisterLocked(storage, MakeDesc(
        "agg.u2_fixed_distinct", LogicalOpClass::UNGROUPED_AGG, "ungrouped_fixed_distinct",
        KernelTierKind::COMPRESSED_FAST, 88, false, true,
        PredAggFixedDistinct, CostAggFixedDistinct,
        "Compressed fixed-width ungrouped COUNT(DISTINCT)"));
    RegisterLocked(storage, MakeDesc(
        "agg.u3_streaming_int_sum", LogicalOpClass::UNGROUPED_AGG,
        "streaming_fixed_integer_sum",
        KernelTierKind::FUSED_AOT, 75, false, false,
        PredAggStreamingFixed, CostAggStreamingIntSum,
        "Streaming exact 128-bit integer ungrouped sum/count/avg reduction"));
    RegisterLocked(storage, MakeDesc(
        "agg.u4_ungrouped", LogicalOpClass::UNGROUPED_AGG,
        "ungrouped_aggregate_scan",
        KernelTierKind::NATIVE_PIPELINE, 50, true, false,
        PredAlways, CostAggNativeUngrouped,
        "General native ungrouped aggregate scan (CPU and GPU)"));

    // 5. GROUPED_AGG
    RegisterLocked(storage, MakeDesc(
        "agg.a1_smem_direct", LogicalOpClass::GROUPED_AGG, "grouped_fixed_count_topn",
        KernelTierKind::COMPRESSED_FAST, 95, false, true,
        PredAggSmemDirect, CostAggSmemDirect,
        "Shared-memory direct-indexed low-cardinality fixed grouped aggregation"));
    RegisterLocked(storage, MakeDesc(
        "agg.a2_subtree_multi", LogicalOpClass::GROUPED_AGG,
        "subtree_grouped_fixed_multi_agg",
        KernelTierKind::FUSED_AOT, 85, false, true,
        PredAggSubtreeMulti, CostAggSubtreeMulti,
        "Leaf subtree pushdown multi-aggregate over compressed fixed columns"));
    RegisterLocked(storage, MakeDesc(
        "agg.a3_selective_topn", LogicalOpClass::GROUPED_AGG, "selective_grouped_topn",
        KernelTierKind::COMPRESSED_FAST, 88, false, true,
        PredAggSelectiveTopN, CostAggSelectiveTopN,
        "RowGroup-pruned selective filtered grouped Top-N"));
    RegisterLocked(storage, MakeDesc(
        "agg.a4_global_hash", LogicalOpClass::GROUPED_AGG, "grouped_aggregate_scan",
        KernelTierKind::NATIVE_PIPELINE, 70, true, false,
        PredAlways, CostAggGlobalHash,
        "General global hash-table grouped aggregation (CPU and GPU)"));
    RegisterLocked(storage, MakeDesc(
        "agg.a5_radix_partitioned", LogicalOpClass::GROUPED_AGG, "grouped_pair_heavy_agg",
        KernelTierKind::FUSED_AOT, 80, false, true,
        PredGpuOnly, CostAggRadixPartitioned,
        "High-cardinality radix-partitioned and 2-level heavy-hitter grouped aggregation"));
    RegisterLocked(storage, MakeDesc(
        "agg.g1_fixed_distinct_topn", LogicalOpClass::GROUPED_AGG,
        "grouped_fixed_distinct_topn",
        KernelTierKind::COMPRESSED_FAST, 86, false, true,
        PredAggFixedDistinct, CostAggFixedDistinctTopN,
        "Compressed RLE-aware grouped fixed COUNT(DISTINCT) Top-N"));
    RegisterLocked(storage, MakeDesc(
        "agg.g2_composite_str_topn", LogicalOpClass::GROUPED_AGG,
        "grouped_composite_string_count_topn",
        KernelTierKind::FUSED_AOT, 82, false, true,
        PredAggCompositeStrTopN, CostAggCompositeStrTopN,
        "Composite fixed+string grouped count Top-N and unordered limit"));
    RegisterLocked(storage, MakeDesc(
        "agg.g3_streaming_numeric_count", LogicalOpClass::GROUPED_AGG,
        "streaming_numeric_count",
        KernelTierKind::FUSED_AOT, 65, false, false,
        PredAggStreamingFixed, CostAggStreamingGrouped,
        "Streaming numeric grouped count Top-N"));
    RegisterLocked(storage, MakeDesc(
        "agg.g4_streaming_fixed_distinct", LogicalOpClass::GROUPED_AGG,
        "streaming_fixed_distinct",
        KernelTierKind::FUSED_AOT, 64, false, false,
        PredAggFixedDistinct, CostAggStreamingGrouped,
        "Streaming fixed grouped distinct count Top-N"));
    RegisterLocked(storage, MakeDesc(
        "agg.g5_streaming_pair_stats", LogicalOpClass::GROUPED_AGG,
        "streaming_pair_stats",
        KernelTierKind::FUSED_AOT, 63, false, false,
        PredAggPairStats, CostAggStreamingGrouped,
        "Streaming two-key fixed pair grouped statistics"));
    RegisterLocked(storage, MakeDesc(
        "agg.g6_streaming_temporal_count", LogicalOpClass::GROUPED_AGG,
        "streaming_temporal_count",
        KernelTierKind::FUSED_AOT, 62, false, false,
        PredAggStreamingFixed, CostAggStreamingGrouped,
        "Streaming temporal minute-bucket grouped count"));
    RegisterLocked(storage, MakeDesc(
        "agg.g7_streaming_sparse_count", LogicalOpClass::GROUPED_AGG,
        "streaming_sparse_fixed_count",
        KernelTierKind::FUSED_AOT, 61, false, false,
        PredAggStreamingFixed, CostAggStreamingGrouped,
        "Streaming sparse filtered fixed grouped count Top-N"));
    RegisterLocked(storage, MakeDesc(
        "agg.g8_streaming_compact_count", LogicalOpClass::GROUPED_AGG,
        "streaming_compact_count",
        KernelTierKind::FUSED_AOT, 60, false, false,
        PredGpuOnly, CostAggStreamingGrouped,
        "Streaming compact packed-key grouped count Top-N"));
    RegisterLocked(storage, MakeDesc(
        "agg.g9_streaming_compact_case", LogicalOpClass::GROUPED_AGG,
        "streaming_compact_case",
        KernelTierKind::FUSED_AOT, 59, false, false,
        PredGpuOnly, CostAggStreamingGrouped,
        "Streaming compact conditional-key grouped count Top-N"));
    RegisterLocked(storage, MakeDesc(
        "agg.string_list_t1", LogicalOpClass::GROUPED_AGG,
        "grouped_agg_string_list",
        KernelTierKind::NATIVE_PIPELINE, 65, false, false,
        PredGpuOnly, CostAggGlobalHash,
        "Tier-1 general GPU STRING_AGG / LIST_AGG / ARRAY_AGG"));
    RegisterLocked(storage, MakeDesc(
        "agg.multi_quantile_mode_t1", LogicalOpClass::GROUPED_AGG,
        "grouped_agg_multi_quantile_mode",
        KernelTierKind::NATIVE_PIPELINE, 64, false, false,
        PredGpuOnly, CostAggGlobalHash,
        "Tier-1 general GPU multi-point QUANTILE and MODE"));

    // 6. HASH_JOIN
    RegisterLocked(storage, MakeDesc(
        "join.j1_broadcast", LogicalOpClass::HASH_JOIN, "native_join_ungrouped_aggregate",
        KernelTierKind::NATIVE_PIPELINE, 90, true, false,
        PredJoinBroadcast, CostJoinBroadcast,
        "Small-build oneshot broadcast hash join", true));
    RegisterLocked(storage, MakeDesc(
        "join.j2_chained", LogicalOpClass::HASH_JOIN, "native_stage_graph",
        KernelTierKind::NATIVE_PIPELINE, 75, true, false,
        PredAlways, CostJoinChained,
        "Persistent multi-stage chained hash join and stage graph", false));
    RegisterLocked(storage, MakeDesc(
        "join.j3_persistent_decimal", LogicalOpClass::HASH_JOIN,
        "native_persistent_join_decimal_agg",
        KernelTierKind::NATIVE_PIPELINE, 80, true, false,
        PredJoinPersistentDecimal, CostJoinPersistentDecimal,
        "Persistent hash join with exact decimal affine aggregation", true));
    RegisterLocked(storage, MakeDesc(
        "join.j7_sort_merge_range", LogicalOpClass::HASH_JOIN,
        "hash_join_sort_merge_range",
        KernelTierKind::NATIVE_PIPELINE, 70, false, false,
        PredGpuOnly, CostJoinChained,
        "Tier-1 O(N log N + K) Sort-Merge Range / BETWEEN GPU Join (J7)"));
    RegisterLocked(storage, MakeDesc(
        "join.j8_asof", LogicalOpClass::HASH_JOIN,
        "hash_join_asof",
        KernelTierKind::NATIVE_PIPELINE, 69, false, false,
        PredGpuOnly, CostJoinChained,
        "Tier-1 DuckDB-exact GPU ASOF JOIN via radix sort and binary search (J8)"));

    // 7. SORT_TOPN
    RegisterLocked(storage, MakeDesc(
        "sort.radix_topn", LogicalOpClass::SORT_TOPN, "filtered_order_topn",
        KernelTierKind::COMPRESSED_FAST, 95, false, true,
        PredSortRadixTopN, CostSortRadixTopN,
        "Bounded GPU radix/heap Top-N sort with late payload materialization"));
    RegisterLocked(storage, MakeDesc(
        "sort.native_ordered_scan", LogicalOpClass::SORT_TOPN, "native_ordered_filtered_scan",
        KernelTierKind::NATIVE_PIPELINE, 60, true, false,
        PredAlways, CostSortNativeOrdered,
        "General native ordered filtered scan and Top-N"));

    // 8. WINDOW
    RegisterLocked(storage, MakeDesc(
        "window.native", LogicalOpClass::WINDOW, "native_window",
        KernelTierKind::NATIVE_PIPELINE, 80, true, false,
        PredAlways, CostWindowNative,
        "Native native partitioned window operator"));
    RegisterLocked(storage, MakeDesc(
        "window.general_t1", LogicalOpClass::WINDOW, "window_general_t1",
        KernelTierKind::NATIVE_PIPELINE, 75, false, false,
        PredGpuOnly, CostWindowNative,
        "Tier-1 general SQL window (bounded RANGE/GROUPS, EXCLUDE, IGNORE NULLS, FILTER)"));

    // 9. SET_OP
    RegisterLocked(storage, MakeDesc(
        "setop.native", LogicalOpClass::SET_OP, "native_set_op",
        KernelTierKind::NATIVE_PIPELINE, 80, true, false,
        PredAlways, CostSetOpNative,
        "Native native UNION/INTERSECT/EXCEPT set operator"));

    // 10. LIMIT_OFFSET
    RegisterLocked(storage, MakeDesc(
        "limit.unordered_fast", LogicalOpClass::LIMIT_OFFSET, "limit_unordered_fast",
        KernelTierKind::COMPRESSED_FAST, 95, true, true,
        PredLimitUnorderedFast, CostLimitUnorderedFast,
        "Fast early-stop unordered LIMIT/OFFSET slicing"));
    RegisterLocked(storage, MakeDesc(
        "limit.slice", LogicalOpClass::LIMIT_OFFSET, "limit_native_slice",
        KernelTierKind::NATIVE_PIPELINE, 60, true, false,
        PredAlways, CostLimitNativeSlice,
        "General ordered LIMIT/OFFSET slice operator"));
}

} // namespace

KernelRegistry::KernelRegistry() {
    EnsureBuiltinRegistered();
}

KernelRegistry &KernelRegistry::Instance() {
    static KernelRegistry instance;
    return instance;
}

bool KernelRegistry::Register(const PhysicalKernelDescriptor &desc) {
    EnsureBuiltinRegistered();
    PhysicalKernelDescriptor normalized = desc;
    normalized.is_specialization = InferIsSpecialization(desc);
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);
    return RegisterLocked(storage, normalized);
}

void KernelRegistry::EnsureBuiltinRegistered() {
    std::call_once(GetBuiltinOnceFlag(), RegisterBuiltinDescriptorsOnce);
}

bool KernelRegistry::FindById(const std::string &variant_id,
                              PhysicalKernelDescriptor &out) const {
    if (variant_id.empty()) {
        return false;
    }
    std::call_once(GetBuiltinOnceFlag(), RegisterBuiltinDescriptorsOnce);
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);
    std::unordered_map<std::string, size_t>::const_iterator it =
        storage.index_by_id.find(variant_id);
    if (it == storage.index_by_id.end()) {
        return false;
    }
    out = storage.descriptors[it->second];
    return true;
}

std::vector<PhysicalKernelDescriptor>
KernelRegistry::ListByClass(LogicalOpClass op_class) const {
    std::call_once(GetBuiltinOnceFlag(), RegisterBuiltinDescriptorsOnce);
    std::vector<PhysicalKernelDescriptor> result;
    if (!IsValidOpClass(op_class)) {
        return result;
    }
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);
    for (size_t i = 0; i < storage.descriptors.size(); ++i) {
        if (storage.descriptors[i].op_class == op_class) {
            result.push_back(storage.descriptors[i]);
        }
    }
    return result;
}

std::vector<PhysicalKernelDescriptor> KernelRegistry::ListAll() const {
    std::call_once(GetBuiltinOnceFlag(), RegisterBuiltinDescriptorsOnce);
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);
    return storage.descriptors;
}

size_t KernelRegistry::RegisteredClassCount() const {
    std::call_once(GetBuiltinOnceFlag(), RegisterBuiltinDescriptorsOnce);
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);
    bool seen[TENZZA_LOGICAL_OP_CLASS_COUNT];
    for (size_t i = 0; i < static_cast<size_t>(TENZZA_LOGICAL_OP_CLASS_COUNT); ++i) {
        seen[i] = false;
    }
    size_t count = 0;
    for (size_t i = 0; i < storage.descriptors.size(); ++i) {
        const size_t cls_idx = static_cast<size_t>(storage.descriptors[i].op_class);
        if (cls_idx < static_cast<size_t>(TENZZA_LOGICAL_OP_CLASS_COUNT) && !seen[cls_idx]) {
            seen[cls_idx] = true;
            ++count;
        }
    }
    return count;
}

size_t KernelRegistry::VariantCount() const {
    std::call_once(GetBuiltinOnceFlag(), RegisterBuiltinDescriptorsOnce);
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);
    return storage.descriptors.size();
}

std::string KernelRegistry::DefaultVariantForLegacyFamily(
    const std::string &operator_family) const {
    if (operator_family.empty()) {
        return std::string();
    }
    std::call_once(GetBuiltinOnceFlag(), RegisterBuiltinDescriptorsOnce);
    RegistryStorage &storage = GetStorage();
    std::lock_guard<std::mutex> lock(storage.mu);
    std::unordered_map<std::string, std::string>::const_iterator it =
        storage.family_to_default_variant.find(operator_family);
    if (it == storage.family_to_default_variant.end()) {
        return std::string();
    }
    return it->second;
}

} // namespace tenzza
} // namespace duckdb
