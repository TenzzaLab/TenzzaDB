// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym bridge for zero-LibTorch GPU Grouped Aggregation (A0..A8),
// Hash/Range/NLJ Join (J1..J6), Multi-Key Sort/TopN v2, and TCR Window/SetOps C ABIs
// in libtqex_rocm_fast.so, plus idempotent KernelRegistry variant registration,
// DuckDB exception status mapping, and GPU LibTorch retirement policy helpers.
// Strict -std=c++11; gracefully reports unavailable on CPU-only environments.

#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tqex {

namespace {

// ---------------------------------------------------------------------------
// Cost-model helpers, eligibility predicates, and cost estimators (-std=c++11)
// ---------------------------------------------------------------------------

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

// --- Multi-Key Sort / TopN v2, Window, SetOps ---

bool PredSortV2MultiKeyGpu(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredSortV2TopNGpu(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredGpuOnlyNative(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

double CostSortV2MultiKeyGpu(const KernelCostFeatures &f) {
    if (f.key_count >= 2u || f.has_string_key || f.limit_k == 0 ||
        f.limit_k > 4096ULL) {
        return 14.0 + SafeRows(f) * 0.0014;
    }
    return 60.0 + SafeRows(f) * 0.0040;
}

double CostSortV2TopNGpu(const KernelCostFeatures &f) {
    if (f.limit_k > 0 &&
        (f.key_count >= 2u || f.has_string_key || f.limit_k > 4096ULL)) {
        return 7.0 + SafeRows(f) * 0.0008 + static_cast<double>(f.limit_k) * 0.015;
    }
    return 65.0 + SafeRows(f) * 0.0042;
}

double CostWindowTcrNativeGpu(const KernelCostFeatures &f) {
    return 12.0 + SafeRows(f) * 0.0015;
}

double CostSetOpTcrNativeGpu(const KernelCostFeatures &f) {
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

// ---------------------------------------------------------------------------
// Lazy dlsym discovery for libtqex_rocm_fast.so
// ---------------------------------------------------------------------------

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

bool IsTruthyEnv(const char *raw) {
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const std::string low = StringUtil::Lower(std::string(raw));
    return low == "true" || low == "yes" || low == "on";
}

#if !defined(_WIN32)
bool EndsWithStr(const std::string &value, const std::string &suffix) {
    if (value.size() < suffix.size()) {
        return false;
    }
    return value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string CurrentModuleDirectory() {
    Dl_info info;
    std::memset(&info, 0, sizeof(info));
    if (!dladdr(reinterpret_cast<const void *>(&EnsureWave4KernelVariantsRegistered),
                &info) ||
        info.dli_fname == nullptr) {
        return std::string();
    }
    const std::string path(info.dli_fname);
    const size_t sep = path.find_last_of("/\\");
    return (sep == std::string::npos) ? std::string() : path.substr(0, sep);
}

std::vector<std::string> BuildFastLibraryCandidates() {
    std::vector<std::string> candidates;

    const char *explicit_fast = std::getenv("TQEX_ROCM_FAST_LIBRARY");
    if (explicit_fast != nullptr && explicit_fast[0] != '\0') {
        candidates.push_back(std::string(explicit_fast));
        return candidates;
    }

    const char *libtorch_override = std::getenv("TQEX_LIBTORCH_LIBRARY");
    if (libtorch_override != nullptr && libtorch_override[0] != '\0') {
        const std::string lt(libtorch_override);
        const std::string lt_name("libtqex_libtorch.so");
        if (lt == lt_name || EndsWithStr(lt, "/" + lt_name)) {
            candidates.push_back(lt.substr(0, lt.size() - lt_name.size()) +
                                 "libtqex_rocm_fast.so");
        }
    }

    const std::string mod_dir = CurrentModuleDirectory();
    if (!mod_dir.empty()) {
        candidates.push_back(mod_dir + "/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir +
                             "/../../../../../native/build/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir +
                             "/../../../../native/build/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir +
                             "/../../../native/build/libtqex_rocm_fast.so");
        candidates.push_back(mod_dir + "/../../native/build/libtqex_rocm_fast.so");
    }
    candidates.push_back("native/build/libtqex_rocm_fast.so");
    candidates.push_back("libtqex_rocm_fast.so");
    return candidates;
}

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

#if !defined(_WIN32)
    const std::vector<std::string> candidates = BuildFastLibraryCandidates();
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
        // CPU-only CI or absent libtqex_rocm_fast.so: cleanly report unavailable.
        return;
    }

    state.handle = loaded;
    state.table.library_loaded = true;
    state.table.library_path = loaded_path;

    state.table.device_available =
        ResolveSym<TqexFastDeviceAvailableFn>(loaded, "tqex_rocm_fast_device_available");
    state.table.device_count =
        ResolveSym<TqexFastDeviceCountFn>(loaded, "tqex_rocm_fast_device_count");
    if (state.table.device_count == nullptr) {
        state.table.device_count =
            ResolveSym<TqexFastDeviceCountFn>(loaded, "hipGetDeviceCount");
    }
    if (state.table.device_count == nullptr) {
        state.table.device_count =
            ResolveSym<TqexFastDeviceCountFn>(loaded, "cudaGetDeviceCount");
    }

    // 1. Grouped Aggregation v2 C ABI (A0..A8 + F1/F2 inline E3 expression fusion + extended ops 12..22)
    state.table.grouped_agg_v2_abi_version_fn =
        ResolveSym<TqexGroupedAggV2AbiVersionFn>(loaded,
                                                 "tqex_grouped_agg_v2_abi_version_v1");
    state.table.grouped_agg_v2_eval =
        ResolveSym<TqexGroupedAggV2EvalFn>(loaded, "tqex_grouped_agg_v2_eval_v1");
    state.table.grouped_agg_v2_eval_fused =
        ResolveSym<TqexGroupedAggV2EvalFusedFn>(loaded, "tqex_grouped_agg_v2_eval_fused_v1");
    state.table.grouped_agg_v2_eval_ext =
        ResolveSym<TqexGroupedAggV2EvalExtFn>(loaded, "tqex_grouped_agg_v2_eval_ext_v1");
    if (state.table.grouped_agg_v2_abi_version_fn != nullptr) {
        state.table.grouped_agg_v2_abi_version =
            state.table.grouped_agg_v2_abi_version_fn();
    }

    // 2. Hash / Range / NLJ Join v2 C ABI (J1..J6 + F5 SIP Bloom bitmask pushdown)
    state.table.hash_join_v2_abi_version_fn =
        ResolveSym<TqexHashJoinV2AbiVersionFn>(loaded,
                                               "tqex_hash_join_v2_abi_version_v1");
    state.table.hash_join_v2_core_eval =
        ResolveSym<TqexHashJoinV2CoreEvalFn>(loaded, "tqex_hash_join_v2_core_eval_v1");
    state.table.hash_join_v2_chained_probe = ResolveSym<TqexHashJoinV2ChainedProbeFn>(
        loaded, "tqex_hash_join_v2_chained_probe_v1");
    state.table.hash_join_v2_spec_eval =
        ResolveSym<TqexHashJoinV2SpecEvalFn>(loaded, "tqex_hash_join_v2_spec_eval_v1");
    state.table.hash_join_v2_build_bloom = ResolveSym<TqexHashJoinV2BuildBloomFn>(
        loaded, "tqex_hash_join_v2_build_bloom_v1");
    state.table.hash_join_v2_destroy_bloom = ResolveSym<TqexHashJoinV2DestroyBloomFn>(
        loaded, "tqex_hash_join_v2_destroy_bloom_v1");
    state.table.hash_join_v2_probe_bloom_bitmask =
        ResolveSym<TqexHashJoinV2ProbeBloomBitmaskFn>(
            loaded, "tqex_hash_join_v2_probe_bloom_bitmask_v1");
    if (state.table.hash_join_v2_abi_version_fn != nullptr) {
        state.table.hash_join_v2_abi_version =
            state.table.hash_join_v2_abi_version_fn();
    }

    // 3. Multi-Key Mixed-Type Sort / Bounded TopN v2 C ABI (+ F12 inline E3 expr sort keys)
    state.table.sort_v2_abi_version_fn =
        ResolveSym<TqexSortV2AbiVersionFn>(loaded, "tqex_sort_v2_abi_version_v1");
    state.table.sort_v2_multi_key =
        ResolveSym<TqexSortV2MultiKeyFn>(loaded, "tqex_sort_v2_multi_key_v1");
    state.table.sort_v2_multi_key_expr_filtered =
        ResolveSym<TqexSortV2MultiKeyExprFilteredFn>(
            loaded, "tqex_sort_v2_multi_key_expr_filtered_v1");
    if (state.table.sort_v2_abi_version_fn != nullptr) {
        state.table.sort_v2_abi_version = state.table.sort_v2_abi_version_fn();
    }

    // 4. Native TCR Relational Algebra (Window + Bounded/QUALIFY, SetOps, Filter/Project) C ABI
    state.table.tcr_ra_abi_version_fn =
        ResolveSym<TqexTcrRaAbiVersionFn>(loaded, "tqex_tcr_ra_abi_version_v1");
    state.table.tcr_window_eval =
        ResolveSym<TqexTcrWindowEvalFn>(loaded, "tqex_tcr_window_eval_v1");
    state.table.tcr_window_eval_batch =
        ResolveSym<TqexTcrWindowEvalBatchFn>(loaded, "tqex_tcr_window_eval_batch_v1");
    state.table.tcr_window_eval_frames =
        ResolveSym<TqexTcrWindowEvalFramesFn>(loaded, "tqex_tcr_window_eval_frames_v1");
    state.table.tcr_window_eval_bounded =
        ResolveSym<TqexTcrWindowEvalBoundedFn>(loaded, "tqex_tcr_window_eval_bounded_v1");
    state.table.tcr_window_qualify_topk =
        ResolveSym<TqexTcrWindowQualifyTopKFn>(loaded, "tqex_tcr_window_qualify_topk_v1");
    state.table.tcr_setop_eval =
        ResolveSym<TqexTcrSetOpEvalFn>(loaded, "tqex_tcr_setop_eval_v1");
    state.table.tcr_ra_filter_project =
        ResolveSym<TqexTcrRaFilterProjectFn>(loaded, "tqex_tcr_ra_filter_project_v1");
    if (state.table.tcr_ra_abi_version_fn != nullptr) {
        state.table.tcr_ra_abi_version = state.table.tcr_ra_abi_version_fn();
    }
#endif
}

struct NativeAnalyticalVariantAutoRegistrar {
    NativeAnalyticalVariantAutoRegistrar() {
        EnsureWave4KernelVariantsRegistered(KernelRegistry::Instance());
    }
};

// Automatic load-time registration of all native analytical GPU physical variants.
static const NativeAnalyticalVariantAutoRegistrar g_native_analytical_auto_registrar;

} // namespace

// ============================================================================
// Idempotent KernelRegistry Registration (<= 10 LogicalOpClasses preserved)
// ============================================================================

void EnsureWave4KernelVariantsRegistered(KernelRegistry &registry) {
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
                 "tcr_grouped_aggregate_scan", KernelTierKind::TCR_NATIVE, 70, true,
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

    // 3. HASH_JOIN (J1..J6)
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST), LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST),
                 KernelTierKind::COMPRESSED_FAST, 92,
                 false, false, PredJoinJ1SmemBroadcast, CostJoinJ1SmemBroadcast,
                 "Shared-memory broadcast small-build hash join (J1)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TQEX_JOIN_VARIANT_J2_CHAINED_PROBE), LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TQEX_JOIN_VARIANT_J2_CHAINED_PROBE),
                 KernelTierKind::FUSED_AOT, 88, false,
                 false, PredJoinJ2ChainedProbe, CostJoinJ2ChainedProbe,
                 "Lock-free multi-way chained hash probe with optional zero-mat agg sink (J2)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED), LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED),
                 KernelTierKind::FUSED_AOT, 85, false,
                 false, PredJoinJ3RadixPartitioned, CostJoinJ3RadixPartitioned,
                 "Streaming radix-partitioned hash join for large builds and tight VRAM (J3)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TQEX_JOIN_VARIANT_J4_SEMI_BLOOM), LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TQEX_JOIN_VARIANT_J4_SEMI_BLOOM),
                 KernelTierKind::COMPRESSED_FAST, 94, false,
                 false, PredJoinJ4SemiBloom, CostJoinJ4SemiBloom,
                 "SEMI/ANTI/MARK join with L2 Blocked Bloom and ZoneMap pushdown (J4)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TQEX_JOIN_VARIANT_J5_RANGE_NLJ), LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TQEX_JOIN_VARIANT_J5_RANGE_NLJ),
                 KernelTierKind::TCR_NATIVE, 78, false, false,
                 PredJoinJ5RangeNlj, CostJoinJ5RangeNlj,
                 "Tiled GPU nested-loop and range/inequality join with residual ExprProgram (J5)"));
    RegisterIfMissing(
        registry,
        MakeDesc(JoinVariantToRegistryId(TQEX_JOIN_VARIANT_J6_SKEW_COOP), LogicalOpClass::HASH_JOIN,
                 JoinVariantToFamily(TQEX_JOIN_VARIANT_J6_SKEW_COOP),
                 KernelTierKind::FUSED_AOT, 84, false, false,
                 PredJoinJ6SkewCoop, CostJoinJ6SkewCoop,
                 "Warp-cooperative skewed heavy-key probe hash join (J6)"));

    // 4. SORT_TOPN (v2 Multi-Key & Bounded TopN)
    RegisterIfMissing(
        registry,
        MakeDesc("sort.v2_multi_key_gpu", LogicalOpClass::SORT_TOPN,
                 "sort_v2_multi_key", KernelTierKind::TCR_NATIVE, 88, false, false,
                 PredSortV2MultiKeyGpu, CostSortV2MultiKeyGpu,
                 "Unbounded multi-key mixed-type GPU sort with exact NULL/NaN order"));
    RegisterIfMissing(
        registry,
        MakeDesc("sort.v2_topn_gpu", LogicalOpClass::SORT_TOPN, "sort_v2_topn",
                 KernelTierKind::COMPRESSED_FAST, 92, false, false, PredSortV2TopNGpu,
                 CostSortV2TopNGpu,
                 "Bounded multi-key mixed-type GPU Top-N sort with LIMIT/OFFSET"));

    // 5. WINDOW
    RegisterIfMissing(
        registry,
        MakeDesc("window.tcr_native_gpu", LogicalOpClass::WINDOW,
                 "window_tcr_native_gpu", KernelTierKind::TCR_NATIVE, 85, false,
                 false, PredGpuOnlyNative, CostWindowTcrNativeGpu,
                 "Zero-LibTorch native GPU partitioned window operator"));

    // 6. SET_OP
    RegisterIfMissing(
        registry,
        MakeDesc("setop.tcr_native_gpu", LogicalOpClass::SET_OP,
                 "setop_tcr_native_gpu", KernelTierKind::TCR_NATIVE, 85, false, false,
                 PredGpuOnlyNative, CostSetOpTcrNativeGpu,
                 "Zero-LibTorch native GPU UNION/INTERSECT/EXCEPT [ALL] set operator"));
}

// ============================================================================
// Lazy Runtime Bridge & GPU-Mode LibTorch Retirement Policy
// ============================================================================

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

bool IsFastLibraryLoaded() {
    return GetNativeAnalyticalApi().library_loaded;
}

bool IsFastOnlyGpuRuntimeReady() {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || !api.HasAllNativeAnalyticalSymbols()) {
        return false;
    }
    if (api.device_count != nullptr) {
        int count = 0;
        if (api.device_count(&count) != 0 || count < 1) {
            return false;
        }
    }
    return true;
}

bool ShouldUseLibTorchBridge(const std::string &device,
                             bool requires_legacy_stage_graph) {
    const std::string norm = StringUtil::Lower(device);
    // CPU execution strictly preserves the LibTorch CPU bridge.
    if (norm == "cpu") {
        return true;
    }
    // CPU-only CI environments without libtqex_rocm_fast.so fall back cleanly.
    if (!IsFastLibraryLoaded()) {
        return true;
    }
    // Explicit fast-only GPU override retires LibTorch completely on GPU.
    if (IsTruthyEnv(std::getenv("TQEX_FORCE_FAST_ONLY_GPU")) ||
        IsTruthyEnv(std::getenv("TQEX_DISABLE_LIBTORCH_FALLBACK"))) {
        return false;
    }
    // Once all native zero-LibTorch analytical v2 symbols are present on an active GPU,
    // retire libtqex_libtorch.so for GPU execution unless an unported legacy stage graph
    // is explicitly requested during incremental migration.
    if (IsFastOnlyGpuRuntimeReady() && !requires_legacy_stage_graph) {
        return false;
    }
    return requires_legacy_stage_graph;
}

// ============================================================================
// Exact DuckDB Status-to-Exception Mapping
// ============================================================================

void ThrowOnJoinV2Status(int32_t status) {
    switch (static_cast<TqexHashJoinV2Status>(status)) {
    case TQEX_JOIN_OK:
        return;
    case TQEX_JOIN_SINGLE_MULTI_MATCH:
        throw InvalidInputException(
            "More than one row returned by a subquery used as an expression");
    case TQEX_JOIN_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU join execution");
    case TQEX_JOIN_ERR_EXPR_OVERFLOW:
        throw OutOfRangeException(
            "Overflow in native GPU join residual expression evaluation");
    case TQEX_JOIN_ERR_INVALID_ARG:
        throw InvalidInputException(
            "Invalid argument supplied to native GPU hash/range join operator");
    case TQEX_JOIN_ERR_UNSUPPORTED:
        throw NotImplementedException(
            "Unsupported native GPU hash/range/NLJ join configuration");
    case TQEX_JOIN_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU join execution");
    case TQEX_JOIN_ERR_KERNEL_LAUNCH:
        throw InternalException(
            "Device kernel launch failed during native GPU join execution");
    case TQEX_JOIN_ERR_BUFFER_TOO_SMALL:
        throw InternalException(
            "Caller output buffer too small for native GPU join matches");
    default:
        throw InternalException("Unknown native GPU join status code: " +
                                std::to_string(status));
    }
}

void ThrowOnGroupedAggV2Status(int32_t status) {
    switch (static_cast<TqexGroupAggV2Status>(status)) {
    case TQEX_GAGG_OK:
        return;
    case TQEX_GAGG_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU grouped aggregation");
    case TQEX_GAGG_ERR_OVERFLOW:
        throw OutOfRangeException(
            "Arithmetic overflow during native GPU grouped aggregation");
    case TQEX_GAGG_ERR_INVALID_ARG:
        throw InvalidInputException(
            "Invalid argument supplied to native GPU grouped aggregation");
    case TQEX_GAGG_ERR_UNSUPPORTED:
        throw NotImplementedException(
            "Unsupported native GPU grouped aggregation configuration");
    case TQEX_GAGG_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU grouped aggregation");
    case TQEX_GAGG_ERR_KERNEL_LAUNCH:
        throw InternalException(
            "Device kernel launch failed during native GPU grouped aggregation");
    case TQEX_GAGG_ERR_BUFFER_TOO_SMALL:
        throw InternalException(
            "Caller output buffer too small for native GPU grouped aggregation");
    default:
        throw InternalException("Unknown native GPU grouped aggregation status code: " +
                                std::to_string(status));
    }
}

void ThrowOnSortV2Status(int32_t status) {
    switch (static_cast<TqexSortV2Status>(status)) {
    case TQEX_SORT_OK:
        return;
    case TQEX_SORT_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU sort");
    case TQEX_SORT_ERR_INVALID_ARG:
        throw InvalidInputException("Invalid argument supplied to native GPU sort");
    case TQEX_SORT_ERR_UNSUPPORTED:
        throw NotImplementedException("Unsupported native GPU sort key configuration");
    case TQEX_SORT_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU sort");
    case TQEX_SORT_ERR_KERNEL_LAUNCH:
        throw InternalException("Device kernel launch failed during native GPU sort");
    case TQEX_SORT_ERR_BUFFER_TOO_SMALL:
        throw InternalException("Output buffer too small for native GPU sort");
    default:
        throw InternalException("Unknown native GPU sort status code: " +
                                std::to_string(status));
    }
}

void ThrowOnTcrRaStatus(int32_t status) {
    switch (static_cast<TqexTcrRaStatus>(status)) {
    case TQEX_TCR_RA_OK:
        return;
    case TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME:
        throw NotImplementedException(
            "Unsupported window frame or clause (GROUPS, bounded offset, EXCLUDE, IGNORE NULLS, or FILTER)");
    case TQEX_TCR_RA_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "Non-binary VARCHAR collation is not supported by native GPU window/set-op engine");
    case TQEX_TCR_RA_ERR_UNSUPPORTED_OP:
        throw NotImplementedException(
            "Unsupported native GPU window or set operation");
    case TQEX_TCR_RA_ERR_INVALID_ARG:
        throw InvalidInputException(
            "Invalid argument supplied to native GPU relational algebra operator");
    case TQEX_TCR_RA_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException(
            "Device memory allocation failed during native GPU relational algebra execution");
    case TQEX_TCR_RA_ERR_KERNEL_LAUNCH:
        throw InternalException(
            "Device kernel launch failed during native GPU relational algebra execution");
    case TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL:
        throw InternalException(
            "Output buffer too small for native GPU relational algebra result");
    case TQEX_TCR_RA_ERR_OVERFLOW:
        throw OutOfRangeException("Overflow in HUGEINT addition during native GPU window evaluation");
    case TQEX_TCR_RA_ERR_OFFSET_OVERFLOW:
        throw OutOfRangeException("Overflow in signed BIGINT window offset");
    case TQEX_TCR_RA_ERR_INTERVAL_OVERFLOW:
        throw OutOfRangeException("Overflow in INTERVAL window average");
    case TQEX_TCR_RA_ERR_BUCKET_COUNT:
        throw InvalidInputException("Argument for ntile must be greater than zero");
    default:
        throw InternalException("Unknown native GPU relational algebra status code: " +
                                std::to_string(status));
    }
}

// ============================================================================
// Checked C ABI Dispatch Wrappers
// ============================================================================

void DispatchGroupedAggV2(const TqexTcrTableDesc &input_table,
                          const TqexGroupAggPlanDesc &plan,
                          TqexGroupAggResultDesc &result_inout,
                          int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2()) {
        throw NotImplementedException(
            "Native GPU grouped aggregation v2 symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status =
        api.grouped_agg_v2_eval(&input_table, &plan, &result_inout, device_id);
    ThrowOnGroupedAggV2Status(status);
}

void DispatchGroupedAggV2Fused(const TqexTcrTableDesc &input_table,
                               const TqexGroupAggPlanDesc &plan,
                               const TqexGroupFusedExprInput *fused_expr_or_null,
                               TqexGroupAggResultDesc &result_inout,
                               int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2Fused()) {
        throw NotImplementedException(
            "Native GPU fused grouped aggregation v2 symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.grouped_agg_v2_eval_fused(
        &input_table, &plan, fused_expr_or_null, &result_inout, device_id);
    ThrowOnGroupedAggV2Status(status);
}

void DispatchGroupedAggV2Ext(const TqexTcrTableDesc &input_table,
                             const TqexGroupAggPlanDesc &plan,
                             const TqexGroupAggExtSpec *ext_specs_or_null,
                             TqexGroupAggResultDesc &result_inout,
                             int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2Ext()) {
        throw NotImplementedException(
            "Native GPU extended grouped aggregation v2 symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.grouped_agg_v2_eval_ext(
        &input_table, &plan, ext_specs_or_null, &result_inout, device_id);
    ThrowOnGroupedAggV2Status(status);
}

void DispatchHashJoinV2Core(const TqexTcrTableDesc &build_table,
                            const TqexTcrTableDesc &probe_table,
                            const TqexJoinPlanDesc &plan,
                            TqexJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.hash_join_v2_core_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU hash join v2 core symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.hash_join_v2_core_eval(
        &build_table, &probe_table, &plan, &result_inout, device_id);
    ThrowOnJoinV2Status(status);
}

void DispatchHashJoinV2Chained(const TqexTcrTableDesc *build_tables,
                               uint32_t num_build_tables,
                               const TqexTcrTableDesc &probe_table,
                               const TqexJoinPlanDesc *stage_plans,
                               TqexJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.hash_join_v2_chained_probe == nullptr) {
        throw NotImplementedException(
            "Native GPU chained hash join v2 symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.hash_join_v2_chained_probe(
        build_tables, num_build_tables, &probe_table, stage_plans, &result_inout,
        device_id);
    ThrowOnJoinV2Status(status);
}

void DispatchHashJoinV2Spec(const TqexTcrTableDesc &build_table,
                            const TqexTcrTableDesc &probe_table,
                            const TqexJoinPlanDesc &plan,
                            TqexJoinResultDesc &result_inout, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.hash_join_v2_spec_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU specialized join v2 symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.hash_join_v2_spec_eval(
        &build_table, &probe_table, &plan, &result_inout, device_id);
    ThrowOnJoinV2Status(status);
}

void DispatchHashJoinV2ProbeBloomBitmask(const TqexJoinBloomFilterHandle &bloom,
                                         const TqexTcrTableDesc &probe_table,
                                         const TqexJoinKeySpec *probe_keys,
                                         uint32_t num_keys,
                                         const uint64_t *d_in_filter_bitmask_or_null,
                                         uint64_t *d_out_bitmask,
                                         uint64_t *h_surviving_count_out,
                                         int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoinV2ProbeBloomBitmask()) {
        throw NotImplementedException(
            "Native GPU SIP Bloom bitmask probe symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.hash_join_v2_probe_bloom_bitmask(
        &bloom, &probe_table, probe_keys, num_keys, d_in_filter_bitmask_or_null,
        d_out_bitmask, h_surviving_count_out, device_id);
    ThrowOnJoinV2Status(status);
}

void DispatchSortV2MultiKey(const TqexTcrTableDesc &input_table,
                            const TqexSortPlanDesc &plan, uint32_t *d_out_row_ids,
                            uint64_t *h_out_count, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSortV2()) {
        throw NotImplementedException(
            "Native GPU sort v2 symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.sort_v2_multi_key(&input_table, &plan, d_out_row_ids,
                                                 h_out_count, device_id);
    ThrowOnSortV2Status(status);
}

int32_t TryDispatchSortV2MultiKeyExprFiltered(
    const TqexTcrTableDesc &input_table, const TqexSortPlanDesc &plan,
    const TqexExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null, uint32_t *d_out_row_ids,
    uint64_t *h_out_count, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSortV2MultiKeyExprFiltered()) {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }
    return api.sort_v2_multi_key_expr_filtered(&input_table, &plan, key_expr_progs_or_null,
                                               d_filter_bitmask_or_null, d_out_row_ids,
                                               h_out_count, device_id);
}

void DispatchSortV2MultiKeyExprFiltered(const TqexTcrTableDesc &input_table,
                                        const TqexSortPlanDesc &plan,
                                        const TqexExprProgramDesc *const *key_expr_progs_or_null,
                                        const uint64_t *d_filter_bitmask_or_null,
                                        uint32_t *d_out_row_ids,
                                        uint64_t *h_out_count,
                                        int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSortV2MultiKeyExprFiltered()) {
        throw NotImplementedException(
            "Native GPU filtered expr sort v2 symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.sort_v2_multi_key_expr_filtered(
        &input_table, &plan, key_expr_progs_or_null, d_filter_bitmask_or_null,
        d_out_row_ids, h_out_count, device_id);
    ThrowOnSortV2Status(status);
}

void DispatchTcrWindow(const TqexTcrTableDesc &input_table,
                       const TqexTcrWindowSpec &spec, TqexTcrColumnView &dst_out,
                       int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.tcr_window_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU TCR window symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status =
        api.tcr_window_eval(&input_table, &spec, &dst_out, device_id);
    ThrowOnTcrRaStatus(status);
}

void DispatchTcrWindowBounded(const TqexTcrTableDesc &input_table,
                              const TqexTcrWindowSpec &spec,
                              const TqexTcrWindowBoundedFrameSpec *bounds_or_null,
                              TqexTcrColumnView &dst_out, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasTcrWindowBounded()) {
        throw NotImplementedException(
            "Native GPU TCR bounded window symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.tcr_window_eval_bounded(
        &input_table, &spec, bounds_or_null, &dst_out, device_id);
    ThrowOnTcrRaStatus(status);
}

void DispatchTcrWindowQualifyTopK(const TqexTcrTableDesc &input_table,
                                  const TqexTcrWindowSpec &spec, int64_t qualify_k,
                                  uint8_t strict_lt, uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count,
                                  TqexTcrColumnView *out_rank_col_or_null,
                                  int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasTcrWindowQualifyTopK()) {
        throw NotImplementedException(
            "Native GPU TCR QUALIFY Top-K symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.tcr_window_qualify_topk(
        &input_table, &spec, qualify_k, strict_lt, d_out_row_ids, h_out_count,
        out_rank_col_or_null, device_id);
    ThrowOnTcrRaStatus(status);
}

void DispatchTcrSetOp(const TqexTcrTableDesc &lhs_table,
                      const TqexTcrTableDesc &rhs_table,
                      const TqexTcrSetOpSpec &spec, TqexTcrSetOpResult &result_inout,
                      int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.tcr_setop_eval == nullptr) {
        throw NotImplementedException(
            "Native GPU TCR set-op symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status =
        api.tcr_setop_eval(&lhs_table, &rhs_table, &spec, &result_inout, device_id);
    ThrowOnTcrRaStatus(status);
}

void DispatchTcrRaFilterProject(const TqexTcrTableDesc &input_table,
                                const TqexExprProgramDesc *filter_pred_or_null,
                                const uint32_t *project_col_idxs,
                                uint32_t num_project_cols,
                                uint32_t *d_surviving_row_ids_out,
                                uint64_t *h_out_count, int32_t device_id) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || api.tcr_ra_filter_project == nullptr) {
        throw NotImplementedException(
            "Native GPU TCR filter/project symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t status = api.tcr_ra_filter_project(
        &input_table, filter_pred_or_null, project_col_idxs, num_project_cols,
        d_surviving_row_ids_out, h_out_count, device_id);
    ThrowOnTcrRaStatus(status);
}

} // namespace tqex
} // namespace duckdb
