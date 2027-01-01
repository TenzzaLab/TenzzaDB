// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Window status handling: MITNAR-1.0, TenzzaLab 2026.
// Lazy runtime dlsym bridge for native GPU Grouped Aggregation (A0..A8),
// Hash/Range/NLJ Join (J1..J6), Multi-Key Sort/TopN, and Window/SetOps C ABIs
// in libtenzza_engine.{so,dylib}, plus idempotent KernelRegistry variant registration
// and DuckDB exception status mapping (strict -std=c++11).

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

std::atomic<bool> g_analytical_engine_loaded(false);
std::atomic<bool> g_analytical_gpu_available(false);
std::atomic<uint32_t> g_analytical_gpu_device_count(0u);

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

double SafeSel(const KernelCostFeatures &f) {
    if (f.selectivity < 0.0) {
        return 0.0;
    }
    if (f.selectivity > 1.0) {
        return 1.0;
    }
    return f.selectivity;
}

bool HasTightAggVram(const KernelCostFeatures &f) {
    return f.vram_budget_bytes > 0 && f.ndv_estimate > 0 &&
           f.ndv_estimate * 128ULL > f.vram_budget_bytes;
}

bool HasTightJoinVram(const KernelCostFeatures &f) {
    return f.vram_budget_bytes > 0 && f.ndv_estimate > 0 &&
           f.ndv_estimate * 64ULL > f.vram_budget_bytes;
}

// --- Grouped / Ungrouped Aggregation (A0..A8) ---

bool PredAggA0TreeRle(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_distinct && !f.has_string_key &&
           (f.is_compressed_storage || f.row_count == 0);
}

bool PredAggA1SmemDirect(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_string_key && !f.has_distinct &&
           f.ndv_estimate <= 65536ULL;
}

bool PredAggA2SmemSpill(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_string_key && !f.has_distinct;
}

bool PredAggA3CompressedPreagg(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_distinct && !f.has_string_key;
}

bool PredAggA4GlobalHash(const KernelCostFeatures &) {
    return true;
}

bool PredAggA5RadixPartitioned(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredAggA6SortRadix257(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredAggA7BloomTopK(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredAggA8UnorderedLimit(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

double CostAggA0TreeRle(const KernelCostFeatures &f) {
    const double null_factor = f.has_nulls ? 1.8 : 1.0;
    return 4.0 + SafeRows(f) * 0.00035 * null_factor;
}

double CostAggA1SmemDirect(const KernelCostFeatures &f) {
    return 5.0 + SafeRows(f) * 0.0005 + SafeNdv(f) * 0.001;
}

double CostAggA2SmemSpill(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double ndv = SafeNdv(f);
    if (!HasTightAggVram(f) && f.ndv_estimate > 65536ULL &&
        f.ndv_estimate <= 131072ULL) {
        return 10.0 + rows * 0.0012 + ndv * 0.003;
    }
    return 65.0 + rows * 0.0058 + ndv * 0.016;
}

double CostAggA3CompressedPreagg(const KernelCostFeatures &f) {
    if (f.is_compressed_storage && !f.has_nulls && f.key_count == 1u &&
        !HasTightAggVram(f)) {
        return 3.0 + SafeRows(f) * 0.00035 + SafeNdv(f) * 0.0008;
    }
    return 70.0 + SafeRows(f) * 0.0060 + SafeNdv(f) * 0.016;
}

double CostAggA4GlobalHash(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double ndv = SafeNdv(f);
    if (f.is_cpu_device) {
        return 30.0 + rows * 0.012 + ndv * 0.025;
    }
    if (HasTightAggVram(f) || ndv > 1000000.0) {
        return 15.0 + rows * 0.0055 + ndv * 0.015;
    }
    return 15.0 + rows * 0.0018 + ndv * 0.004;
}

double CostAggA5RadixPartitioned(const KernelCostFeatures &f) {
    return 80.0 + SafeRows(f) * 0.0024 + SafeNdv(f) * 0.003;
}

double CostAggA6SortRadix257(const KernelCostFeatures &f) {
    if (f.has_string_key && f.has_order_by && !HasTightAggVram(f)) {
        return 12.0 + SafeRows(f) * 0.0015 + SafeNdv(f) * 0.003;
    }
    return 75.0 + SafeRows(f) * 0.0062 + SafeNdv(f) * 0.016;
}

double CostAggA7BloomTopK(const KernelCostFeatures &f) {
    if (f.has_string_key && f.limit_k > 0 && f.limit_k <= 4096ULL &&
        !HasTightAggVram(f)) {
        return 9.0 + SafeRows(f) * 0.0012 + static_cast<double>(f.limit_k) * 0.03;
    }
    return 76.0 + SafeRows(f) * 0.0062 + SafeNdv(f) * 0.016;
}

double CostAggA8UnorderedLimit(const KernelCostFeatures &f) {
    if (!f.has_order_by && f.limit_k > 0 && !HasTightAggVram(f)) {
        return 3.5 + SafeRows(f) * 0.0002 + static_cast<double>(f.limit_k) * 0.02;
    }
    return 77.0 + SafeRows(f) * 0.0062 + SafeNdv(f) * 0.016;
}

// --- Hash / Range / NLJ Joins (J1..J6) ---

bool PredJoinJ1SmemBroadcast(const KernelCostFeatures &f) {
    return !f.is_cpu_device && f.ndv_estimate <= 65536ULL;
}

bool PredJoinJ2ChainedProbe(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredJoinJ3RadixPartitioned(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredJoinJ4SemiBloom(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredJoinJ5RangeNlj(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredJoinJ6SkewCoop(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

double CostJoinJ1SmemBroadcast(const KernelCostFeatures &f) {
    if (f.ndv_estimate > 0 && f.ndv_estimate <= 65536ULL && !f.has_distinct &&
        !f.has_complex_expr && !HasTightJoinVram(f)) {
        return 6.0 + SafeRows(f) * 0.0008 + SafeNdv(f) * 0.002;
    }
    return 70.0 + SafeRows(f) * 0.0038 + SafeNdv(f) * 0.005;
}

double CostJoinJ2ChainedProbe(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double ndv = SafeNdv(f);
    if (f.ndv_estimate > 65536ULL && f.ndv_estimate <= 1048576ULL &&
        !f.has_distinct && !f.has_complex_expr && !HasTightJoinVram(f)) {
        return 18.0 + rows * 0.0014 + ndv * 0.0025;
    }
    return 65.0 + rows * 0.0035 + ndv * 0.0045;
}

double CostJoinJ3RadixPartitioned(const KernelCostFeatures &f) {
    const double rows = SafeRows(f);
    const double ndv = SafeNdv(f);
    if (f.ndv_estimate > 1048576ULL || HasTightJoinVram(f)) {
        return 28.0 + rows * 0.0015 + ndv * 0.0016;
    }
    return 90.0 + rows * 0.0030 + ndv * 0.0035;
}

double CostJoinJ4SemiBloom(const KernelCostFeatures &f) {
    if (f.has_distinct || SafeSel(f) < 0.25) {
        return 4.5 + SafeRows(f) * (0.00045 + SafeSel(f) * 0.00075) +
               SafeNdv(f) * 0.0012;
    }
    return 85.0 + SafeRows(f) * 0.0038 + SafeNdv(f) * 0.0045;
}

double CostJoinJ5RangeNlj(const KernelCostFeatures &f) {
    if (f.has_complex_expr && f.key_count == 0u) {
        return 9.0 + SafeRows(f) * 0.0014 + SafeNdv(f) * 0.002;
    }
    return 95.0 + SafeRows(f) * 0.0045 + SafeNdv(f) * 0.005;
}

double CostJoinJ6SkewCoop(const KernelCostFeatures &f) {
    if (f.ndv_estimate > 65536ULL && f.row_count >= f.ndv_estimate * 1000ULL &&
        SafeSel(f) >= 0.5 && !f.has_distinct && !HasTightJoinVram(f)) {
        return 14.0 + SafeRows(f) * 0.0011 + SafeNdv(f) * 0.002;
    }
    return 88.0 + SafeRows(f) * 0.0039 + SafeNdv(f) * 0.0045;
}

// --- Multi-Key Sort / TopN, Window, SetOps ---

bool PredSortMultiKeyGpu(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredSortTopNGpu(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredGpuOnlyNative(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

double CostSortMultiKeyGpu(const KernelCostFeatures &f) {
    if (f.key_count >= 2u || f.has_string_key || f.limit_k == 0 ||
        f.limit_k > 4096ULL) {
        return 14.0 + SafeRows(f) * 0.0014;
    }
    return 60.0 + SafeRows(f) * 0.0040;
}

double CostSortTopNGpu(const KernelCostFeatures &f) {
    if (f.limit_k > 0 &&
        (f.key_count >= 2u || f.has_string_key || f.limit_k > 4096ULL)) {
        return 7.0 + SafeRows(f) * 0.0008 + static_cast<double>(f.limit_k) * 0.015;
    }
    return 65.0 + SafeRows(f) * 0.0042;
}

double CostSortTinyAluTopN(const KernelCostFeatures &f) {
    return CostSortTopNGpu(f) + 1.0;
}

double CostAggL2Radix(const KernelCostFeatures &f) {
    return CostAggA5RadixPartitioned(f) + 1.0;
}

double CostJoinPartitionedZeroMat(const KernelCostFeatures &f) {
    return CostJoinJ3RadixPartitioned(f) + 1.0;
}

double CostWindowNativeGpu(const KernelCostFeatures &f) {
    return 12.0 + SafeRows(f) * 0.0015;
}

double CostSetOpNativeGpu(const KernelCostFeatures &f) {
    return 10.0 + SafeRows(f) * 0.0012;
}

PhysicalKernelDescriptor MakeDesc(const char *variant_id, LogicalOpClass op_class,
                                  const char *operator_family, KernelTierKind tier,
                                  int32_t priority, bool supports_cpu,
                                  bool supports_compressed, KernelPredicateFn is_eligible,
                                  KernelCostFn estimate_cost_us,
                                  const char *description) {
    PhysicalKernelDescriptor d;
    d.variant_id = variant_id;
    d.op_class = op_class;
    d.operator_family = operator_family;
    d.tier = tier;
    d.priority = priority;
    d.supports_cpu = supports_cpu;
    d.supports_compressed = supports_compressed;
    d.is_eligible = is_eligible;
    d.estimate_cost_us = estimate_cost_us;
    d.description = description;
    return d;
}

void RegisterIfMissing(KernelRegistry &reg, const PhysicalKernelDescriptor &desc) {
    PhysicalKernelDescriptor existing;
    if (!reg.FindById(desc.variant_id, existing)) {
        (void)reg.Register(desc);
    }
}

struct AnalyticalApiLoaderState {
    std::mutex mu;
    bool initialized;
    void *handle;
    NativeAnalyticalApiTable table;

    AnalyticalApiLoaderState() : initialized(false), handle(nullptr) {}
};

AnalyticalApiLoaderState &GetAnalyticalLoaderState() {
    static AnalyticalApiLoaderState state;
    return state;
}

#if !defined(_WIN32)
template <typename FnPtr>
FnPtr ResolveSym(void *handle, const char *name) {
    if (handle == nullptr || name == nullptr) {
        return nullptr;
    }
    void *raw = dlsym(handle, name);
    FnPtr out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}
#endif

void LoadAnalyticalApiLocked(AnalyticalApiLoaderState &state) {
    state.table = NativeAnalyticalApiTable();
    state.initialized = true;
    g_analytical_engine_loaded.store(false, std::memory_order_release);
    g_analytical_gpu_available.store(false, std::memory_order_release);
    g_analytical_gpu_device_count.store(0u, std::memory_order_release);

#if !defined(_WIN32)
    const std::vector<std::string> candidates = BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&EnsureAnalyticalKernelVariantsRegistered), true);
    void *loaded = nullptr;
    std::string loaded_path;
    for (size_t i = 0; i < candidates.size(); ++i) {
        void *h = dlopen(candidates[i].c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            loaded = h;
            loaded_path = candidates[i];
            break;
        }
    }
    if (loaded == nullptr) {
        return;
    }

    state.handle = loaded;
    state.table.library_loaded = true;
    state.table.library_path = loaded_path;
    g_analytical_engine_loaded.store(true, std::memory_order_release);

    state.table.device_available =
        ResolveSym<TenzzaDeviceAvailableFn>(loaded, "tenzza_device_available");
    state.table.device_count =
        ResolveSym<TenzzaDeviceCountFn>(loaded, "tenzza_device_count");
    if (state.table.device_count == nullptr) {
        state.table.device_count =
            ResolveSym<TenzzaDeviceCountFn>(loaded, "hipGetDeviceCount");
    }
    if (state.table.device_count == nullptr) {
        state.table.device_count =
            ResolveSym<TenzzaDeviceCountFn>(loaded, "cudaGetDeviceCount");
    }

    // 1. Grouped Aggregation C ABI (A0..A8 + fused + ext + resident fast paths)
    state.table.agg_abi_version_fn =
        ResolveSym<TenzzaAggAbiVersionFn>(loaded, "tenzza_agg_abi_version");
    state.table.agg_eval =
        ResolveSym<TenzzaAggEvalFn>(loaded, "tenzza_agg_eval");
    state.table.agg_eval_fused =
        ResolveSym<TenzzaAggEvalFusedFn>(loaded, "tenzza_agg_eval_fused");
    state.table.agg_eval_fused_sip =
        ResolveSym<TenzzaAggEvalFusedSipFn>(loaded, "tenzza_agg_eval_fused_sip");
    state.table.agg_eval_ext =
        ResolveSym<TenzzaAggEvalExtFn>(loaded, "tenzza_agg_eval_ext");
    state.table.agg_res_fixed_multi =
        ResolveSym<TenzzaAggResFixedMultiFn>(loaded, "tenzza_agg_res_fixed_multi");
    state.table.agg_res_fixed_count_topn =
        ResolveSym<TenzzaAggResFixedCountTopNFn>(loaded, "tenzza_agg_res_fixed_count_topn");
    state.table.agg_res_distinct_i64 =
        ResolveSym<TenzzaAggResDistinctI64Fn>(loaded, "tenzza_agg_res_distinct_i64");
    state.table.agg_string_list_eval =
        ResolveSym<TenzzaAggStringListEvalFn>(loaded, "tenzza_agg_string_list_eval");
    state.table.agg_multi_quantile_mode_eval = ResolveSym<TenzzaAggMultiQuantileModeEvalFn>(
        loaded, "tenzza_agg_multi_quantile_mode_eval");
    state.table.agg_free_nested_output =
        ResolveSym<TenzzaAggFreeNestedOutputFn>(loaded, "tenzza_agg_free_nested_output");
    state.table.agg_l2_radix_bitmask_eval =
        ResolveSym<TenzzaAggL2RadixBitmaskEvalFn>(loaded, "tenzza_agg_l2_radix_bitmask_eval");
    if (state.table.agg_abi_version_fn != nullptr) {
        state.table.agg_abi_version = state.table.agg_abi_version_fn();
    }

    // 2. Hash / Range / NLJ / ASOF Join C ABI (J1..J8 + SIP Bloom + Skew Expand + M5 ZeroMat)
    state.table.join_abi_version_fn =
        ResolveSym<TenzzaJoinAbiVersionFn>(loaded, "tenzza_join_abi_version");
    state.table.join_core_eval =
        ResolveSym<TenzzaJoinCoreEvalFn>(loaded, "tenzza_join_core_eval");
    state.table.join_chained_probe =
        ResolveSym<TenzzaJoinChainedProbeFn>(loaded, "tenzza_join_chained_probe");
    state.table.join_spec_eval =
        ResolveSym<TenzzaJoinSpecEvalFn>(loaded, "tenzza_join_spec_eval");
    state.table.join_bloom_build =
        ResolveSym<TenzzaJoinBloomBuildFn>(loaded, "tenzza_join_bloom_build");
    state.table.join_bloom_destroy =
        ResolveSym<TenzzaJoinBloomDestroyFn>(loaded, "tenzza_join_bloom_destroy");
    state.table.join_bloom_probe_bitmask =
        ResolveSym<TenzzaJoinBloomProbeBitmaskFn>(loaded, "tenzza_join_bloom_probe_bitmask");
    state.table.join_range_sort_merge =
        ResolveSym<TenzzaJoinRangeSortMergeFn>(loaded, "tenzza_join_range_sort_merge");
    state.table.join_asof_eval =
        ResolveSym<TenzzaJoinAsofEvalFn>(loaded, "tenzza_join_asof_eval");
    state.table.join_skew_expand_eval =
        ResolveSym<TenzzaJoinSkewExpandEvalFn>(loaded, "tenzza_join_skew_expand_eval");
    state.table.join_partitioned_zeromat_eval = ResolveSym<TenzzaJoinPartitionedZeroMatEvalFn>(
        loaded, "tenzza_join_partitioned_zeromat_eval");
    if (state.table.join_abi_version_fn != nullptr) {
        state.table.join_abi_version = state.table.join_abi_version_fn();
    }

    // 3. Multi-Key Mixed-Type Sort / Bounded TopN C ABI
    state.table.sort_abi_version_fn =
        ResolveSym<TenzzaSortAbiVersionFn>(loaded, "tenzza_sort_abi_version");
    state.table.sort_multi_key =
        ResolveSym<TenzzaSortMultiKeyFn>(loaded, "tenzza_sort_multi_key");
    state.table.sort_multi_key_expr_filtered = ResolveSym<TenzzaSortMultiKeyExprFilteredFn>(
        loaded, "tenzza_sort_multi_key_expr_filtered");
    state.table.sort_tiny_alu_topn =
        ResolveSym<TenzzaSortTinyAluTopNFn>(loaded, "tenzza_sort_tiny_alu_topn");
    if (state.table.sort_abi_version_fn != nullptr) {
        state.table.sort_abi_version = state.table.sort_abi_version_fn();
    }

    // 4. Native Relational Algebra (Window + Bounded/QUALIFY, SetOps, Filter/Project) C ABI
    state.table.window_abi_version_fn =
        ResolveSym<TenzzaWindowAbiVersionFn>(loaded, "tenzza_window_abi_version");
    state.table.window_eval =
        ResolveSym<TenzzaWindowEvalFn>(loaded, "tenzza_window_eval");
    state.table.window_eval_batch =
        ResolveSym<TenzzaWindowEvalBatchFn>(loaded, "tenzza_window_eval_batch");
    state.table.window_eval_frames =
        ResolveSym<TenzzaWindowEvalFramesFn>(loaded, "tenzza_window_eval_frames");
    state.table.window_eval_bounded =
        ResolveSym<TenzzaWindowEvalBoundedFn>(loaded, "tenzza_window_eval_bounded");
    state.table.window_qualify_topk =
        ResolveSym<TenzzaWindowQualifyTopKFn>(loaded, "tenzza_window_qualify_topk");
    state.table.window_eval_general =
        ResolveSym<TenzzaWindowEvalGeneralFn>(loaded, "tenzza_window_eval_general");
    if (state.table.window_abi_version_fn != nullptr) {
        state.table.window_abi_version = state.table.window_abi_version_fn();
    }

    state.table.setop_abi_version_fn =
        ResolveSym<TenzzaSetOpAbiVersionFn>(loaded, "tenzza_setop_abi_version");
    state.table.setop_eval =
        ResolveSym<TenzzaSetOpEvalFn>(loaded, "tenzza_setop_eval");
    state.table.ra_filter_project =
        ResolveSym<TenzzaRaFilterProjectFn>(loaded, "tenzza_ra_filter_project");
    if (state.table.setop_abi_version_fn != nullptr) {
        state.table.setop_abi_version = state.table.setop_abi_version_fn();
    }
#endif
}

struct NativeAnalyticalVariantAutoRegistrar {
    NativeAnalyticalVariantAutoRegistrar() {
        EnsureAnalyticalKernelVariantsRegistered(KernelRegistry::Instance());
    }
};

static const NativeAnalyticalVariantAutoRegistrar g_native_analytical_auto_registrar;

} // namespace

bool IsAnalyticalEngineLoadedNow() {
    return g_analytical_engine_loaded.load(std::memory_order_acquire);
}

bool IsAnalyticalGpuAvailableNow() {
    return g_analytical_gpu_available.load(std::memory_order_acquire);
}

uint32_t CachedAnalyticalGpuDeviceCountNow() {
    return g_analytical_gpu_device_count.load(std::memory_order_acquire);
}

void EnsureAnalyticalKernelVariantsRegistered(KernelRegistry &registry) {
    registry.EnsureBuiltinRegistered();

    // 1. UNGROUPED_AGG (A0)
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a0_tree_rle", LogicalOpClass::UNGROUPED_AGG,
                 "ungrouped_fixed_aggregate", KernelTierKind::COMPRESSED_FAST, 95,
                 false, true, PredAggA0TreeRle, CostAggA0TreeRle,
                 "Compressed RLE run-weighted and tree-reduced ungrouped aggregation (A0)"));

    // 2. GROUPED_AGG (A1..A8)
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a1_smem_direct", LogicalOpClass::GROUPED_AGG,
                 "grouped_fixed_count_topn", KernelTierKind::COMPRESSED_FAST, 95,
                 false, true, PredAggA1SmemDirect, CostAggA1SmemDirect,
                 "Shared-memory direct-indexed low-cardinality grouped aggregation (A1)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a2_smem_spill", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_smem_spill", KernelTierKind::FUSED_AOT, 87, false, true,
                 PredAggA2SmemSpill, CostAggA2SmemSpill,
                 "Adaptive shared-memory hash aggregation with mid-scan global spill (A2)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a3_compressed_preagg", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_compressed_preagg", KernelTierKind::COMPRESSED_FAST, 92,
                 false, true, PredAggA3CompressedPreagg, CostAggA3CompressedPreagg,
                 "Compressed RLE and local-dictionary run-weighted pre-aggregation (A3)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a4_global_hash", LogicalOpClass::GROUPED_AGG,
                 "grouped_aggregate_scan", KernelTierKind::NATIVE_PIPELINE, 70, true,
                 false, PredAggA4GlobalHash, CostAggA4GlobalHash,
                 "General global hash-table grouped aggregation (A4)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a5_radix_partitioned", LogicalOpClass::GROUPED_AGG,
                 "grouped_pair_heavy_agg", KernelTierKind::FUSED_AOT, 80, false, true,
                 PredAggA5RadixPartitioned, CostAggA5RadixPartitioned,
                 "Streaming radix-partitioned high-cardinality and tight-VRAM aggregation (A5)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a6_sort_radix257", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_sort_radix257", KernelTierKind::FUSED_AOT, 83, false,
                 false, PredAggA6SortRadix257, CostAggA6SortRadix257,
                 "Base-257 radix sort and reduce-by-key grouped string aggregation (A6)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a7_bloom_topk", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_bloom_topk", KernelTierKind::FUSED_AOT, 86, false, true,
                 PredAggA7BloomTopK, CostAggA7BloomTopK,
                 "2-level blocked-Bloom filtered Top-K grouped aggregation (A7)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.a8_unordered_limit", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_unordered_limit", KernelTierKind::COMPRESSED_FAST, 89,
                 false, true, PredAggA8UnorderedLimit, CostAggA8UnorderedLimit,
                 "Early-stop unordered grouped LIMIT aggregation (A8)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.string_list_t1", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_string_list", KernelTierKind::NATIVE_PIPELINE, 72,
                 false, false, PredGpuOnlyNative, CostAggA4GlobalHash,
                 "Tier-1 general GPU STRING_AGG / LIST_AGG / ARRAY_AGG (ORDER BY / DISTINCT) (M4)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.multi_quantile_mode_t1", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_multi_quantile_mode", KernelTierKind::NATIVE_PIPELINE, 72,
                 false, false, PredGpuOnlyNative, CostAggA4GlobalHash,
                 "Tier-1 general GPU multi-point QUANTILE(x, [...]) and MODE(x) (M4)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.l2_radix", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_l2_radix", KernelTierKind::FUSED_AOT, 74,
                 false, true, PredGpuOnlyNative, CostAggL2Radix,
                 "L2-cache-sized radix-partitioned high-cardinality grouped aggregation (M5)"));
    RegisterIfMissing(
        registry,
        MakeDesc("agg.l2_radix_bitmask_distinct", LogicalOpClass::GROUPED_AGG,
                 "grouped_agg_l2_radix_bitmask", KernelTierKind::FUSED_AOT, 75,
                 false, true, PredGpuOnlyNative, CostAggL2Radix,
                 "Single-pass L2-radix grouped agg fused with 64b/256b bitmask COUNT(DISTINCT) (M5)"));

    // 3. HASH_JOIN (J1..J6)
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST),
                 LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST),
                 KernelTierKind::COMPRESSED_FAST, 92,
                 false, false, PredJoinJ1SmemBroadcast, CostJoinJ1SmemBroadcast,
                 "Shared-memory broadcast small-build hash join (J1)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE),
                 LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE),
                 KernelTierKind::FUSED_AOT, 88, false,
                 false, PredJoinJ2ChainedProbe, CostJoinJ2ChainedProbe,
                 "Lock-free multi-way chained hash probe with optional zero-mat agg sink (J2)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED),
                 LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED),
                 KernelTierKind::FUSED_AOT, 85, false,
                 false, PredJoinJ3RadixPartitioned, CostJoinJ3RadixPartitioned,
                 "Streaming radix-partitioned hash join for large builds and tight VRAM (J3)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM),
                 LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM),
                 KernelTierKind::COMPRESSED_FAST, 94, false,
                 false, PredJoinJ4SemiBloom, CostJoinJ4SemiBloom,
                 "SEMI/ANTI/MARK join with L2 Blocked Bloom and ZoneMap pushdown (J4)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J5_RANGE_NLJ),
                 LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TENZZA_JOIN_VARIANT_J5_RANGE_NLJ),
                 KernelTierKind::NATIVE_PIPELINE, 78, false, false,
                 PredJoinJ5RangeNlj, CostJoinJ5RangeNlj,
                 "Tiled GPU nested-loop and range/inequality join with residual ExprProgram (J5)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J6_SKEW_COOP),
                 LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TENZZA_JOIN_VARIANT_J6_SKEW_COOP),
                 KernelTierKind::FUSED_AOT, 84, false, false,
                 PredJoinJ6SkewCoop, CostJoinJ6SkewCoop,
                 "Warp-cooperative skewed heavy-key probe hash join (J6)"));
    RegisterIfMissing(
        registry,
        MakeDesc("join.j7_sort_merge_range",
                 LogicalOpClass::HASH_JOIN,
                 "hash_join_sort_merge_range",
                 KernelTierKind::NATIVE_PIPELINE, 82, false, false,
                 PredGpuOnlyNative, CostJoinJ5RangeNlj,
                 "Tier-1 O(N log N + K) Sort-Merge Range / BETWEEN GPU Join (J7)"));
    RegisterIfMissing(
        registry,
        MakeDesc("join.j8_asof",
                 LogicalOpClass::HASH_JOIN,
                 "hash_join_asof",
                 KernelTierKind::NATIVE_PIPELINE, 82, false, false,
                 PredGpuOnlyNative, CostJoinJ5RangeNlj,
                 "Tier-1 DuckDB-exact GPU ASOF JOIN via radix sort and binary search (J8)"));
    RegisterIfMissing(
        registry,
        MakeDesc("join.partitioned_zeromat",
                 LogicalOpClass::HASH_JOIN,
                 "hash_join_partitioned_zeromat",
                 KernelTierKind::FUSED_AOT, 80, false, true,
                 PredJoinJ3RadixPartitioned, CostJoinPartitionedZeroMat,
                 "Partitioned hash join fused into zero-mat grouped/ungrouped agg sink (M5)"));

    // 4. SORT_TOPN
    RegisterIfMissing(
        registry,
        MakeDesc("sort.v2_multi_key_gpu", LogicalOpClass::SORT_TOPN,
                 "sort_v2_multi_key", KernelTierKind::NATIVE_PIPELINE, 88, false, false,
                 PredSortMultiKeyGpu, CostSortMultiKeyGpu,
                 "Unbounded multi-key mixed-type GPU sort with exact NULL/NaN order"));
    RegisterIfMissing(
        registry,
        MakeDesc("sort.v2_topn_gpu", LogicalOpClass::SORT_TOPN, "sort_v2_topn",
                 KernelTierKind::COMPRESSED_FAST, 92, false, false, PredSortTopNGpu,
                 CostSortTopNGpu,
                 "Bounded multi-key mixed-type GPU Top-N sort with LIMIT/OFFSET"));
    RegisterIfMissing(
        registry,
        MakeDesc("sort.tiny_alu_topn", LogicalOpClass::SORT_TOPN, "sort_tiny_alu_topn",
                 KernelTierKind::FUSED_AOT, 86, false, true, PredSortTopNGpu,
                 CostSortTinyAluTopN,
                 "Zero-mat TinyAlu sort-key + bounded Top-N with multi-key tie-breakers (M5)"));

    // 5. WINDOW
    RegisterIfMissing(
        registry,
        MakeDesc("window.native_gpu", LogicalOpClass::WINDOW,
                 "window_native_gpu", KernelTierKind::NATIVE_PIPELINE, 85, false,
                 false, PredGpuOnlyNative, CostWindowNativeGpu,
                 "Native GPU partitioned window operator"));
    RegisterIfMissing(
        registry,
        MakeDesc("window.general_t1", LogicalOpClass::WINDOW,
                 "window_general_t1", KernelTierKind::NATIVE_PIPELINE, 80, false,
                 false, PredGpuOnlyNative, CostWindowNativeGpu,
                 "Tier-1 general SQL window (bounded RANGE/GROUPS, EXCLUDE, IGNORE NULLS, FILTER) (M4)"));

    // 6. SET_OP
    RegisterIfMissing(
        registry,
        MakeDesc("setop.native_gpu", LogicalOpClass::SET_OP,
                 "setop_native_gpu", KernelTierKind::NATIVE_PIPELINE, 85, false, false,
                 PredGpuOnlyNative, CostSetOpNativeGpu,
                 "Native GPU UNION/INTERSECT/EXCEPT [ALL] set operator"));
}

const NativeAnalyticalApiTable &GetNativeAnalyticalApi() {
    AnalyticalApiLoaderState &state = GetAnalyticalLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadAnalyticalApiLocked(state);
    }
    return state.table;
}

void ReloadNativeAnalyticalApiForTesting() {
    AnalyticalApiLoaderState &state = GetAnalyticalLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    LoadAnalyticalApiLocked(state);
}

bool IsEngineLibraryLoaded() {
    return GetNativeAnalyticalApi().library_loaded;
}

bool IsEngineRuntimeReady() {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || !api.HasAllNativeAnalyticalSymbols()) {
        return false;
    }
    int32_t count = 1;
    if (api.device_count != nullptr) {
        count = 0;
        if (api.device_count(&count) != 0 || count < 1) {
            return false;
        }
    }
    g_analytical_gpu_device_count.store(static_cast<uint32_t>(count), std::memory_order_release);
    g_analytical_gpu_available.store(true, std::memory_order_release);
    return true;
}

void ThrowOnJoinStatus(int32_t status) {
    if (status == TENZZA_ERR_CANCELLED) {
        throw InterruptException();
    }
    switch (static_cast<TenzzaJoinStatus>(status)) {
    case TENZZA_JOIN_OK:
        return;
    case TENZZA_JOIN_SINGLE_MULTI_MATCH:
        throw InvalidInputException(
            "More than one row returned by a subquery used as an expression");
    case TENZZA_JOIN_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU join execution");
    case TENZZA_JOIN_ERR_EXPR_OVERFLOW:
        throw OutOfRangeException(
            "Overflow in native GPU join residual expression evaluation");
    case TENZZA_JOIN_ERR_INVALID_ARG:
        throw InvalidInputException(
            "Invalid argument supplied to native GPU hash/range join operator");
    case TENZZA_JOIN_ERR_UNSUPPORTED:
        throw NotImplementedException(
            "Unsupported native GPU hash/range/NLJ join configuration");
    case TENZZA_JOIN_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU join execution");
    case TENZZA_JOIN_ERR_KERNEL_LAUNCH:
        throw InternalException(
            "Device kernel launch failed during native GPU join execution");
    case TENZZA_JOIN_ERR_BUFFER_TOO_SMALL:
        throw InternalException(
            "Caller output buffer too small for native GPU join matches");
    default:
        throw InternalException("Unknown native GPU join status code: " +
                                std::to_string(status));
    }
}

void ThrowOnAggStatus(int32_t status) {
    if (status == TENZZA_ERR_CANCELLED) {
        throw InterruptException();
    }
    switch (static_cast<TenzzaAggStatus>(status)) {
    case TENZZA_AGG_OK:
        return;
    case TENZZA_AGG_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU grouped aggregation");
    case TENZZA_AGG_ERR_OVERFLOW:
        throw OutOfRangeException(
            "Arithmetic overflow during native GPU grouped aggregation");
    case TENZZA_AGG_ERR_INVALID_ARG:
        throw InvalidInputException(
            "Invalid argument supplied to native GPU grouped aggregation");
    case TENZZA_AGG_ERR_UNSUPPORTED:
        throw NotImplementedException(
            "Unsupported native GPU grouped aggregation configuration");
    case TENZZA_AGG_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU grouped aggregation");
    case TENZZA_AGG_ERR_KERNEL_LAUNCH:
        throw InternalException(
            "Device kernel launch failed during native GPU grouped aggregation");
    case TENZZA_AGG_ERR_BUFFER_TOO_SMALL:
        throw InternalException(
            "Caller output buffer too small for native GPU grouped aggregation");
    default:
        throw InternalException("Unknown native GPU grouped aggregation status code: " +
                                std::to_string(status));
    }
}

void ThrowOnSortStatus(int32_t status) {
    if (status == TENZZA_ERR_CANCELLED) {
        throw InterruptException();
    }
    switch (static_cast<TenzzaSortStatus>(status)) {
    case TENZZA_SORT_OK:
        return;
    case TENZZA_SORT_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU sort");
    case TENZZA_SORT_ERR_INVALID_ARG:
        throw InvalidInputException("Invalid argument supplied to native GPU sort");
    case TENZZA_SORT_ERR_UNSUPPORTED:
        throw NotImplementedException("Unsupported native GPU sort key configuration");
    case TENZZA_SORT_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU sort");
    case TENZZA_SORT_ERR_KERNEL_LAUNCH:
        throw InternalException("Device kernel launch failed during native GPU sort");
    case TENZZA_SORT_ERR_BUFFER_TOO_SMALL:
        throw InternalException("Output buffer too small for native GPU sort");
    default:
        throw InternalException("Unknown native GPU sort status code: " +
                                std::to_string(status));
    }
}

void ThrowOnWindowStatus(int32_t status) {
    ThrowOnWindowStatus(status, nullptr, 0u);
}

void ThrowOnWindowStatus(int32_t status, const TenzzaWindowSpec *specs, uint32_t count) {
    // The frozen ABI assigns -11 to both cancellation and invalid NTILE
    // buckets. Only a batch containing NTILE can raise the latter. A real
    // interruption still takes precedence at the query cancellation bridge,
    // which checks the client and token on every exceptional pipeline exit.
    if (status == TENZZA_ERR_CANCELLED) {
        bool may_be_bucket_error = false;
        if (status == TENZZA_WIN_ERR_BUCKET_COUNT && specs) {
            for (uint32_t i = 0; i < count; ++i) {
                if (specs[i].func_kind == TENZZA_WIN_NTILE) {
                    may_be_bucket_error = true;
                    break;
                }
            }
        }
        if (!may_be_bucket_error) throw InterruptException();
    }
    switch (static_cast<TenzzaWindowStatus>(status)) {
    case TENZZA_WIN_OK:
        return;
    case TENZZA_WIN_ERR_UNSUPPORTED_FRAME:
        throw NotImplementedException(
            "Unsupported window frame or clause (GROUPS, bounded offset, EXCLUDE, IGNORE NULLS, or FILTER)");
    case TENZZA_WIN_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU window engine");
    case TENZZA_WIN_ERR_UNSUPPORTED_OP:
        throw NotImplementedException(
            "Unsupported native GPU window operation");
    case TENZZA_WIN_ERR_INVALID_ARG:
        throw InvalidInputException(
            "Invalid argument supplied to native GPU window operator");
    case TENZZA_WIN_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU window execution");
    case TENZZA_WIN_ERR_KERNEL_LAUNCH:
        throw InternalException(
            "Device kernel launch failed during native GPU window execution");
    case TENZZA_WIN_ERR_BUFFER_TOO_SMALL:
        throw InternalException(
            "Output buffer too small for native GPU window result");
    case TENZZA_WIN_ERR_OVERFLOW:
        throw OutOfRangeException("Overflow in HUGEINT addition during native GPU window evaluation");
    case TENZZA_WIN_ERR_OFFSET_OVERFLOW:
        throw OutOfRangeException("Overflow in signed BIGINT window offset");
    case TENZZA_WIN_ERR_INTERVAL_OVERFLOW:
        throw OutOfRangeException("Overflow in INTERVAL window average");
    case TENZZA_WIN_ERR_BUCKET_COUNT:
        throw InvalidInputException("Argument for ntile must be greater than zero");
    default:
        throw InternalException("Unknown native GPU window status code: " +
                                std::to_string(status));
    }
}

void ThrowOnSetOpStatus(int32_t status) {
    if (status == TENZZA_ERR_CANCELLED) {
        throw InterruptException();
    }
    switch (static_cast<TenzzaSetOpStatus>(status)) {
    case TENZZA_SETOP_OK:
        return;
    case TENZZA_SETOP_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU set-op engine");
    case TENZZA_SETOP_ERR_UNSUPPORTED_OP:
        throw NotImplementedException(
            "Unsupported native GPU set operation");
    case TENZZA_SETOP_ERR_INVALID_ARG:
        throw InvalidInputException(
            "Invalid argument supplied to native GPU relational algebra operator");
    case TENZZA_SETOP_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU set-op execution");
    case TENZZA_SETOP_ERR_KERNEL_LAUNCH:
        throw InternalException(
            "Device kernel launch failed during native GPU set-op execution");
    case TENZZA_SETOP_ERR_BUFFER_TOO_SMALL:
        throw InternalException(
            "Output buffer too small for native GPU set-op result");
    default:
        throw InternalException("Unknown native GPU set-op status code: " +
                                std::to_string(status));
    }
}

void DispatchAggEval(const TenzzaTableDesc &input_table,
                     const TenzzaAggPlanDesc &plan,
                     TenzzaAggResultDesc &result_inout,
                     int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        throw NotImplementedException(
            "Native GPU grouped aggregation symbol is unavailable in libtenzza_engine");
    }
    const int32_t status =
        api.agg_eval(&input_table, &plan, &result_inout, device_id);
    ThrowOnAggStatus(status);
}

void DispatchAggEvalFused(const TenzzaTableDesc &input_table,
                          const TenzzaAggPlanDesc &plan,
                          const TenzzaAggFusedExprInput *fused_expr_or_null,
                          TenzzaAggResultDesc &result_inout,
                          int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggFused()) {
        throw NotImplementedException(
            "Native GPU fused grouped aggregation symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.agg_eval_fused(
        &input_table, &plan, fused_expr_or_null, &result_inout, device_id);
    ThrowOnAggStatus(status);
}

int32_t DispatchAggEvalFusedSip(const TenzzaTableDesc &input_table,
                                const TenzzaAggPlanDesc &plan,
                                const TenzzaAggFusedExprInput *fused_expr_or_null,
                                const TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                uint32_t sip_key_col_idx,
                                TenzzaAggResultDesc &result_inout,
                                int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggFusedSip()) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    return api.agg_eval_fused_sip(&input_table, &plan, fused_expr_or_null,
                                  sip_bloom_or_null, sip_key_col_idx, &result_inout,
                                  device_id);
}

void DispatchAggEvalExt(const TenzzaTableDesc &input_table,
                        const TenzzaAggPlanDesc &plan,
                        const TenzzaAggExtSpec *ext_specs_or_null,
                        TenzzaAggResultDesc &result_inout,
                        int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt()) {
        throw NotImplementedException(
            "Native GPU extended grouped aggregation symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.agg_eval_ext(
        &input_table, &plan, ext_specs_or_null, &result_inout, device_id);
    ThrowOnAggStatus(status);
}

bool HasAggResFixedMultiApi() {
    return GetNativeAnalyticalApi().HasGroupedAggResFixedMulti();
}

bool HasAggResFixedCountTopNApi() {
    return GetNativeAnalyticalApi().HasGroupedAggResFixedCountTopN();
}

bool HasAggResDistinctI64Api() {
    return GetNativeAnalyticalApi().HasGroupedAggResDistinctI64();
}

int32_t DispatchAggResFixedMulti(
    uint64_t table_hash, uint64_t row_count,
    const TenzzaResAggFilter *filters, int32_t num_filters,
    const TenzzaResAggKey *keys, int32_t num_keys,
    const TenzzaResAggSpec *aggs, int32_t num_aggs,
    int64_t *out_keys, uint8_t *out_key_nulls,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int32_t max_out, int32_t *out_num_groups) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggResFixedMulti()) {
        return -2;
    }
    return api.agg_res_fixed_multi(
        table_hash, row_count, filters, num_filters, keys, num_keys, aggs, num_aggs,
        out_keys, out_key_nulls, out_agg_lo, out_agg_hi, out_agg_cnt, max_out, out_num_groups);
}

int32_t DispatchAggResFixedCountTopN(
    uint64_t table_hash, uint64_t row_count,
    uint32_t col_idx, int32_t has_filter_ne, int64_t filter_ne_val,
    uint32_t window, TenzzaFixedCountRow *out, uint32_t *written) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggResFixedCountTopN()) {
        return 1;
    }
    return api.agg_res_fixed_count_topn(
        table_hash, row_count, col_idx, has_filter_ne, filter_ne_val, window, out, written);
}

int32_t DispatchAggResDistinctI64(
    uint64_t table_hash, uint64_t row_count,
    uint32_t col_idx, uint64_t *distinct_out) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggResDistinctI64()) {
        return 1;
    }
    return api.agg_res_distinct_i64(table_hash, row_count, col_idx, distinct_out);
}

void DispatchJoinCore(const TenzzaTableDesc &build_table,
                      const TenzzaTableDesc &probe_table,
                      const TenzzaJoinPlanDesc &plan,
                      TenzzaJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.join_core_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU hash join core symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.join_core_eval(
        &build_table, &probe_table, &plan, &result_inout, device_id);
    ThrowOnJoinStatus(status);
}

void DispatchJoinChained(const TenzzaTableDesc *build_tables,
                         uint32_t num_build_tables,
                         const TenzzaTableDesc &probe_table,
                         const TenzzaJoinPlanDesc *stage_plans,
                         TenzzaJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.join_chained_probe == nullptr) {
        throw NotImplementedException(
            "Native GPU chained hash join symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.join_chained_probe(
        build_tables, num_build_tables, &probe_table, stage_plans, &result_inout,
        device_id);
    ThrowOnJoinStatus(status);
}

void DispatchJoinSpec(const TenzzaTableDesc &build_table,
                      const TenzzaTableDesc &probe_table,
                      const TenzzaJoinPlanDesc &plan,
                      TenzzaJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.join_spec_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU specialized join symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.join_spec_eval(
        &build_table, &probe_table, &plan, &result_inout, device_id);
    ThrowOnJoinStatus(status);
}

void DispatchJoinProbeBloomBitmask(const TenzzaJoinBloomFilterHandle &bloom,
                                   const TenzzaTableDesc &probe_table,
                                   const TenzzaJoinKeySpec *probe_keys,
                                   uint32_t num_keys,
                                   const uint64_t *d_in_filter_bitmask_or_null,
                                   uint64_t *d_out_bitmask,
                                   uint64_t *h_surviving_count_out,
                                   int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoinProbeBloomBitmask()) {
        throw NotImplementedException(
            "Native GPU SIP Bloom bitmask probe symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.join_bloom_probe_bitmask(
        &bloom, &probe_table, probe_keys, num_keys, d_in_filter_bitmask_or_null,
        d_out_bitmask, h_surviving_count_out, device_id);
    ThrowOnJoinStatus(status);
}

void DispatchSortMultiKey(const TenzzaTableDesc &input_table,
                          const TenzzaSortPlanDesc &plan, uint32_t *d_out_row_ids,
                          uint64_t *h_out_count, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSort()) {
        throw NotImplementedException(
            "Native GPU sort symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.sort_multi_key(&input_table, &plan, d_out_row_ids,
                                              h_out_count, device_id);
    ThrowOnSortStatus(status);
}

int32_t TryDispatchSortMultiKeyExprFiltered(
    const TenzzaTableDesc &input_table, const TenzzaSortPlanDesc &plan,
    const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null, uint32_t *d_out_row_ids,
    uint64_t *h_out_count, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSortMultiKeyExprFiltered()) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    return api.sort_multi_key_expr_filtered(&input_table, &plan, key_expr_progs_or_null,
                                            d_filter_bitmask_or_null, d_out_row_ids,
                                            h_out_count, device_id);
}

void DispatchSortMultiKeyExprFiltered(const TenzzaTableDesc &input_table,
                                      const TenzzaSortPlanDesc &plan,
                                      const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                      const uint64_t *d_filter_bitmask_or_null,
                                      uint32_t *d_out_row_ids,
                                      uint64_t *h_out_count,
                                      int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSortMultiKeyExprFiltered()) {
        throw NotImplementedException(
            "Native GPU filtered expr sort symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.sort_multi_key_expr_filtered(
        &input_table, &plan, key_expr_progs_or_null, d_filter_bitmask_or_null,
        d_out_row_ids, h_out_count, device_id);
    ThrowOnSortStatus(status);
}

void DispatchWindow(const TenzzaTableDesc &input_table,
                    const TenzzaWindowSpec &spec, TenzzaColumnView &dst_out,
                    int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.window_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU window symbol is unavailable in libtenzza_engine");
    }
    const int32_t status =
        api.window_eval(&input_table, &spec, &dst_out, device_id);
    ThrowOnWindowStatus(status, &spec);
}

void DispatchWindowBounded(const TenzzaTableDesc &input_table,
                           const TenzzaWindowSpec &spec,
                           const TenzzaWindowBoundedFrameSpec *bounds_or_null,
                           TenzzaColumnView &dst_out, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowBounded()) {
        throw NotImplementedException(
            "Native GPU bounded window symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.window_eval_bounded(
        &input_table, &spec, bounds_or_null, &dst_out, device_id);
    ThrowOnWindowStatus(status, &spec);
}

void DispatchWindowQualifyTopK(const TenzzaTableDesc &input_table,
                               const TenzzaWindowSpec &spec, int64_t qualify_k,
                               uint8_t strict_lt, uint32_t *d_out_row_ids,
                               uint64_t *h_out_count,
                               TenzzaColumnView *out_rank_col_or_null,
                               int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowQualifyTopK()) {
        throw NotImplementedException(
            "Native GPU QUALIFY Top-K symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.window_qualify_topk(
        &input_table, &spec, qualify_k, strict_lt, d_out_row_ids, h_out_count,
        out_rank_col_or_null, device_id);
    ThrowOnWindowStatus(status, &spec);
}

void DispatchSetOp(const TenzzaTableDesc &lhs_table,
                   const TenzzaTableDesc &rhs_table,
                   const TenzzaSetOpSpec &spec, TenzzaSetOpResult &result_inout,
                   int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.setop_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU set-op symbol is unavailable in libtenzza_engine");
    }
    const int32_t status =
        api.setop_eval(&lhs_table, &rhs_table, &spec, &result_inout, device_id);
    ThrowOnSetOpStatus(status);
}

void DispatchRaFilterProject(const TenzzaTableDesc &input_table,
                             const TenzzaExprProgramDesc *filter_pred_or_null,
                             const uint32_t *project_col_idxs,
                             uint32_t num_project_cols,
                             uint32_t *d_surviving_row_ids_out,
                             uint64_t *h_out_count, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.ra_filter_project == nullptr) {
        throw NotImplementedException(
            "Native GPU filter/project symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.ra_filter_project(
        &input_table, filter_pred_or_null, project_col_idxs, num_project_cols,
        d_surviving_row_ids_out, h_out_count, device_id);
    ThrowOnSetOpStatus(status);
}

void DispatchWindowGeneral(const TenzzaTableDesc &input_table,
                           const TenzzaWindowSpec &spec,
                           const TenzzaWindowExtFrameSpec &ext_frame,
                           TenzzaColumnView &dst_out, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowGeneral()) {
        throw NotImplementedException(
            "Native GPU general window symbol (tenzza_window_eval_general) is unavailable in libtenzza_engine");
    }
    const int32_t status = api.window_eval_general(
        &input_table, &spec, &ext_frame, &dst_out, device_id);
    ThrowOnWindowStatus(status, &spec);
}

void DispatchAggStringList(const TenzzaStringListAggSpec &spec,
                           TenzzaColumnView &dst_out, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggStringList()) {
        throw NotImplementedException(
            "Native GPU STRING_AGG/LIST_AGG symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.agg_string_list_eval(&spec, &dst_out, device_id);
    ThrowOnAggStatus(status);
}

void DispatchAggMultiQuantileMode(const TenzzaMultiQuantileModeSpec &spec,
                                  TenzzaColumnView &dst_out, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggMultiQuantileMode()) {
        throw NotImplementedException(
            "Native GPU multi-quantile/mode symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.agg_multi_quantile_mode_eval(&spec, &dst_out, device_id);
    ThrowOnAggStatus(status);
}

void DispatchJoinRangeSortMerge(const TenzzaTableDesc &build_table,
                                const TenzzaTableDesc &probe_table,
                                const TenzzaJoinPlanDesc &plan,
                                TenzzaJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinRangeSortMerge()) {
        throw NotImplementedException(
            "Native GPU sort-merge range join symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.join_range_sort_merge(
        &build_table, &probe_table, &plan, &result_inout, device_id);
    ThrowOnJoinStatus(status);
}

void DispatchJoinAsof(const TenzzaTableDesc &build_table,
                      const TenzzaTableDesc &probe_table,
                      const TenzzaAsofJoinPlanDesc &plan,
                      TenzzaJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinAsof()) {
        throw NotImplementedException(
            "Native GPU ASOF join symbol is unavailable in libtenzza_engine");
    }
    const int32_t status = api.join_asof_eval(
        &build_table, &probe_table, &plan, &result_inout, device_id);
    ThrowOnJoinStatus(status);
}

int32_t TryDispatchAggL2RadixBitmask(const TenzzaTableDesc &input_table,
                                     const TenzzaAggPlanDesc &plan,
                                     const TenzzaBitmaskDistinctHint *hints,
                                     uint32_t num_hints,
                                     TenzzaAggResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggL2RadixBitmask()) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    return api.agg_l2_radix_bitmask_eval(&input_table, &plan, hints, num_hints, &result_inout,
                                         device_id);
}

int32_t TryDispatchJoinPartitionedZeroMat(const TenzzaTableDesc &build_table,
                                          const TenzzaTableDesc &probe_table,
                                          const TenzzaJoinPlanDesc &join_plan,
                                          const TenzzaAggPlanDesc &agg_plan,
                                          TenzzaAggResultDesc &agg_result_inout,
                                          int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinPartitionedZeroMat()) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    return api.join_partitioned_zeromat_eval(&build_table, &probe_table, &join_plan, &agg_plan,
                                             &agg_result_inout, device_id);
}

int32_t TryDispatchSortTinyAluTopN(const TenzzaTableDesc &input_table,
                                   const TenzzaSortPlanDesc &plan,
                                   const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                   const uint64_t *d_filter_bitmask_or_null,
                                   uint32_t *d_out_row_ids, uint64_t *h_out_count,
                                   int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSortTinyAluTopN()) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    return api.sort_tiny_alu_topn(&input_table, &plan, key_expr_progs_or_null,
                                  d_filter_bitmask_or_null, d_out_row_ids, h_out_count,
                                  device_id);
}

bool HasStageExecPostAggTopk() { return GetStageExecPostAggTopkFn() != nullptr; }
bool HasStageExecHashBuild() { return GetStageExecHashBuildFn() != nullptr; }
bool HasStageExecMultiSink() { return GetStageExecMultiSinkFn() != nullptr; }

template <typename Fn, typename Desc, typename Res>
static int32_t DispatchStageExecImpl(Fn fn, const Desc &desc, Res &res) {
    if (fn != nullptr) return fn(&desc, &res);
    std::memset(&res, 0, sizeof(res));
    res.struct_size = static_cast<uint32_t>(sizeof(res));
    res.status = TENZZA_EXPR_ERR_UNSUPPORTED;
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

int32_t DispatchStagePostAggTopk(const TenzzaStagePostAggTopkDesc &desc, TenzzaStagePostAggTopkResult &res) {
    return DispatchStageExecImpl(GetStageExecPostAggTopkFn(), desc, res);
}
int32_t DispatchStageHashBuild(const TenzzaStageHashBuildDesc &desc, TenzzaStageHashBuildResult &res) {
    return DispatchStageExecImpl(GetStageExecHashBuildFn(), desc, res);
}
int32_t DispatchStageMultiSink(const TenzzaStageMultiSinkDesc &desc, TenzzaStageMultiSinkResult &res) {
    return DispatchStageExecImpl(GetStageExecMultiSinkFn(), desc, res);
}

} // namespace tenzza
} // namespace duckdb
