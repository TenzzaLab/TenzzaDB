// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym bridge for GPU String Engine (S1..S5) and Expr Engine (E1..E4)
// symbols in libtqex_rocm_fast.so, plus idempotent KernelRegistry variant wiring.
// Strict -std=c++11; gracefully reports unavailable on CPU-only environments.

#include "planner/expr_program_lowerer.hpp"
#include "runtime/kernel_registry.hpp"
#include "runtime/string_expr_variants.hpp"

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
// Cost-model eligibility predicates & cost estimators (strict -std=c++11)
// ---------------------------------------------------------------------------

double SafeRowEstimate(const KernelCostFeatures &f) {
    return f.row_count > 0 ? static_cast<double>(f.row_count) : 1.0;
}

bool PredAlwaysEligible(const KernelCostFeatures &) {
    return true;
}

bool PredGpuOnlyVariant(const KernelCostFeatures &f) {
    return !f.is_cpu_device;
}

bool PredStrS1Compressed(const KernelCostFeatures &f) {
    return !f.is_cpu_device && !f.has_distinct &&
           (f.is_compressed_storage || f.row_count == 0);
}

bool PredExprE1Lift(const KernelCostFeatures &f) {
    return !f.has_complex_expr;
}

double CostStrS1Compressed(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    const double len = f.avg_str_len > 0.0 ? f.avg_str_len : 16.0;
    return 6.0 + rows * (0.0012 + len * 0.00008);
}

double CostStrS2TcrFlat(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    const double len = f.avg_str_len > 0.0 ? f.avg_str_len : 16.0;
    const double base = f.is_cpu_device ? 0.012 : 0.0035;
    return 20.0 + rows * base * (1.0 + len * 0.015);
}

double CostStrS3Radix257(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    // Preferred for ordered string comparisons/sorts; conservative otherwise so
    // compressed substring scans continue to pick str.s1_compressed.
    if (f.has_order_by) {
        return 12.0 + rows * 0.0010;
    }
    return 40.0 + rows * 0.0045;
}

double CostStrS4LexDictLut(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    if (f.is_compressed_storage && f.ndv_estimate > 0 &&
        f.ndv_estimate <= 65536ULL) {
        return 5.0 + rows * 0.0009 +
               static_cast<double>(f.ndv_estimate) * 0.002;
    }
    return 35.0 + rows * 0.0040;
}

double CostStrS5BloomTopK(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    if (f.has_string_key && f.limit_k > 0) {
        return 9.0 + rows * 0.0014 + static_cast<double>(f.limit_k) * 0.04;
    }
    return 50.0 + rows * 0.0050;
}

double CostExprE1Lift(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    const double per_row = f.is_cpu_device ? 0.0040 : 0.0006;
    return 4.0 + rows * per_row;
}

double CostExprE2TileLangAot(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    // Wins on fused aggregate/conditional-affine GPU templates; stays above
    // E1 on pure affine and above E3 on non-agg complex expressions.
    if (f.agg_count > 0) {
        return 10.0 + rows * 0.0010;
    }
    if (!f.has_complex_expr) {
        return 10.0 + rows * 0.0011;
    }
    return 20.0 + rows * 0.0025;
}

double CostExprE3BytecodeVm(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    const double per_row = f.is_cpu_device ? 0.0105 : 0.0022;
    return 15.0 + rows * per_row;
}

double CostExprE4Microtile(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    // Preferred when tight VRAM budget requires 64K-row L2 micro-tiling.
    if (f.vram_budget_bytes > 0 && f.row_count > 0 &&
        f.vram_budget_bytes < f.row_count * 64ULL) {
        return 12.0 + rows * 0.0018;
    }
    return 32.0 + rows * 0.0032;
}

PhysicalKernelDescriptor MakeVariantDescriptor(
    const char *variant_id, LogicalOpClass op_class,
    const char *operator_family, KernelTierKind tier, int32_t priority,
    bool supports_cpu, bool supports_compressed, KernelPredicateFn is_eligible,
    KernelCostFn estimate_cost_us, const char *description) {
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

void RegisterIfMissing(KernelRegistry &reg,
                       const PhysicalKernelDescriptor &desc) {
    PhysicalKernelDescriptor existing;
    if (!reg.FindById(desc.variant_id, existing)) {
        (void)reg.Register(desc);
    }
}

// ---------------------------------------------------------------------------
// Lazy dlsym discovery for libtqex_rocm_fast.so
// ---------------------------------------------------------------------------

struct ApiLoaderState {
    std::mutex mu;
    bool initialized;
    void *handle;
    StringExprEngineApiTable table;
    TqexStringRegexpReplaceV1Fn string_regexp_replace;
    TqexStringFusedChainV1Fn string_fused_chain;
    TqexStringEvalPredBitmaskV1Fn string_eval_pred_bitmask;

    ApiLoaderState()
        : initialized(false),
          handle(nullptr),
          string_regexp_replace(nullptr),
          string_fused_chain(nullptr),
          string_eval_pred_bitmask(nullptr) {}
};

ApiLoaderState &GetApiLoaderState() {
    static ApiLoaderState state;
    return state;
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
    if (!dladdr(reinterpret_cast<const void *>(&RegisterStringExprEngineVariants),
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

void LoadApiLocked(ApiLoaderState &state) {
    state.table = StringExprEngineApiTable();
    state.string_regexp_replace = nullptr;
    state.string_fused_chain = nullptr;
    state.string_eval_pred_bitmask = nullptr;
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
        // CPU-only CI or absent libtqex_rocm_fast.so: cleanly return unavailable.
        return;
    }

    state.handle = loaded;
    state.table.library_loaded = true;
    state.table.library_path = loaded_path;

    // String Engine C ABI symbols (S1..S5)
    state.table.string_abi_version_fn =
        ResolveSym<TqexStringAbiVersionFn>(loaded, "tqex_string_engine_abi_version_v1");
    state.table.string_eval_compressed =
        ResolveSym<TqexStringEvalCompressedFn>(loaded, "tqex_string_eval_compressed_v1");
    state.table.string_tcr_flat_eval =
        ResolveSym<TqexStringTcrFlatEvalFn>(loaded, "tqex_string_tcr_flat_eval_v1");
    state.table.string_radix257_keys =
        ResolveSym<TqexStringRadix257KeysFn>(loaded, "tqex_string_radix257_keys_v1");
    state.table.string_radix257_compare =
        ResolveSym<TqexStringRadix257CompareFn>(loaded, "tqex_string_radix257_compare_v1");
    state.table.string_lex_dict_eval =
        ResolveSym<TqexStringLexDictEvalFn>(loaded, "tqex_string_lex_dict_eval_v1");
    state.table.string_bloom_topk =
        ResolveSym<TqexStringBloomTopKFn>(loaded, "tqex_string_bloom_topk_v1");
    state.table.string_eval_compressed_v2 =
        ResolveSym<TqexStringEvalCompressedV2Fn>(loaded, "tqex_string_eval_compressed_v2");
    state.table.string_tcr_flat_eval_v2 =
        ResolveSym<TqexStringTcrFlatEvalV2Fn>(loaded, "tqex_string_tcr_flat_eval_v2");
    state.table.string_lex_dict_eval_v2 =
        ResolveSym<TqexStringLexDictEvalV2Fn>(loaded, "tqex_string_lex_dict_eval_v2");
    state.table.string_concat =
        ResolveSym<TqexStringConcatFn>(loaded, "tqex_string_concat_v1");
    state.table.string_replace_split =
        ResolveSym<TqexStringReplaceSplitFn>(loaded, "tqex_string_replace_split_v1");
    state.table.string_regexp =
        ResolveSym<TqexStringRegexpFn>(loaded, "tqex_string_regexp_v1");
    state.table.string_case_when =
        ResolveSym<TqexStringCaseWhenFn>(loaded, "tqex_string_case_when_v1");
    state.table.string_cast_int_to_varchar =
        ResolveSym<TqexStringCastIntToVarcharFn>(loaded, "tqex_string_cast_int_to_varchar_v1");
    state.table.string_cast_typed_to_varchar =
        ResolveSym<TqexStringCastTypedToVarcharFn>(loaded, "tqex_string_cast_typed_to_varchar_v1");
    state.string_regexp_replace =
        ResolveSym<TqexStringRegexpReplaceV1Fn>(loaded, "tqex_string_regexp_replace_v1");
    state.string_fused_chain =
        ResolveSym<TqexStringFusedChainV1Fn>(loaded, "tqex_string_fused_chain_v1");
    state.string_eval_pred_bitmask =
        ResolveSym<TqexStringEvalPredBitmaskV1Fn>(loaded, "tqex_string_eval_pred_bitmask_v1");

    if (state.table.string_abi_version_fn != nullptr) {
        state.table.string_abi_version = state.table.string_abi_version_fn();
    }

    // Expr Engine C ABI symbols (E1..E4)
    state.table.expr_abi_version_fn =
        ResolveSym<TqexExprAbiVersionFn>(loaded, "tqex_expr_engine_abi_version_v1");
    state.table.expr_eval_lift =
        ResolveSym<TqexExprEvalLiftFn>(loaded, "tqex_expr_eval_lift_v1");
    state.table.expr_eval_aot =
        ResolveSym<TqexExprEvalAotFn>(loaded, "tqex_expr_eval_aot_v1");
    state.table.expr_eval_vm =
        ResolveSym<TqexExprEvalVmFn>(loaded, "tqex_expr_eval_vm_v1");
    state.table.expr_eval_microtile =
        ResolveSym<TqexExprEvalMicrotileFn>(loaded, "tqex_expr_eval_microtile_v1");
    state.table.expr_eval_in_list =
        ResolveSym<TqexExprEvalInListFn>(loaded, "tqex_expr_eval_in_list_v1");
    state.table.expr_eval_strftime =
        ResolveSym<TqexExprEvalStrftimeFn>(loaded, "tqex_expr_eval_strftime_v1");
    state.table.expr_eval_try_cast_varchar =
        ResolveSym<TqexExprEvalTryCastVarcharFn>(loaded, "tqex_expr_eval_try_cast_varchar_v1");

    if (state.table.expr_abi_version_fn != nullptr) {
        state.table.expr_abi_version = state.table.expr_abi_version_fn();
    }
#endif
}

struct StringExprVariantAutoRegistrar {
    StringExprVariantAutoRegistrar() {
        RegisterStringExprEngineVariants();
    }
};

// Automatic load-time registration of all S1..S5 and E1..E4 descriptors.
static const StringExprVariantAutoRegistrar g_string_expr_variant_auto_registrar;

} // namespace

void RegisterStringExprEngineVariants() {
    KernelRegistry &reg = KernelRegistry::Instance();
    reg.EnsureBuiltinRegistered();

    // All 5 String Engine variants (S1..S5) under LogicalOpClass::STRING_OP
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.s1_compressed", LogicalOpClass::STRING_OP,
                 "filtered_string_contains_count", KernelTierKind::COMPRESSED_FAST,
                 95, false, true, PredStrS1Compressed, CostStrS1Compressed,
                 "Compressed LocalDict and FSST early-exit string evaluation (S1)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.s2_tcr_flat", LogicalOpClass::STRING_OP,
                 "streaming_text_min", KernelTierKind::TCR_NATIVE, 60, true, false,
                 PredAlwaysEligible, CostStrS2TcrFlat,
                 "TCR contiguous flat UTF-8 byte-stream string evaluation (S2)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.s3_radix257", LogicalOpClass::STRING_OP, "string_radix257",
                 KernelTierKind::COMPRESSED_FAST, 86, false, false,
                 PredGpuOnlyVariant, CostStrS3Radix257,
                 "Base-257 7-byte exact radix key and Prefix64 string compare (S3)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.s4_lex_dict_lut", LogicalOpClass::STRING_OP,
                 "string_lex_dict_lut", KernelTierKind::COMPRESSED_FAST, 87, false,
                 true, PredGpuOnlyVariant, CostStrS4LexDictLut,
                 "Exact-lex dictionary code predicate, transform, and CASE LUT (S4)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.s5_bloom_topk", LogicalOpClass::STRING_OP,
                 "string_bloom_topk", KernelTierKind::FUSED_AOT, 89, false, true,
                 PredGpuOnlyVariant, CostStrS5BloomTopK,
                 "2-level L2 Blocked Bloom Top-K grouped string exact verification (S5)"));

    // All 4 Expr Engine variants (E1..E4) under LogicalOpClass::EXPR_EVAL
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.e1_lift", LogicalOpClass::EXPR_EVAL,
                 "tcr_linear_aggregate_scan", KernelTierKind::FUSED_AOT, 90, true,
                 true, PredExprE1Lift, CostExprE1Lift,
                 "Algebraic linearity, guarded RLE, and dict-domain expression lift (E1)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.e2_tilelang_aot", LogicalOpClass::EXPR_EVAL,
                 "expr_tilelang_aot", KernelTierKind::FUSED_AOT, 88, false, true,
                 PredGpuOnlyVariant, CostExprE2TileLangAot,
                 "TileLang AOT fused conditional-affine, temporal, and DECIMAL templates (E2)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.e3_bytecode_vm", LogicalOpClass::EXPR_EVAL,
                 "tcr_expression_get", KernelTierKind::TCR_NATIVE, 60, true, false,
                 PredAlwaysEligible, CostExprE3BytecodeVm,
                 "64-bit register-inline bytecode expression VM evaluator (E3)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.e4_microtile", LogicalOpClass::EXPR_EVAL, "expr_microtile",
                 KernelTierKind::TCR_NATIVE, 72, false, false, PredGpuOnlyVariant,
                 CostExprE4Microtile,
                 "64K-row L2 micro-tile evaluator for INT128/DECIMAL(38,s), wide DAGs, and VARCHAR (E4)"));
}

const StringExprEngineApiTable &GetStringExprEngineApi() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.table;
}

TqexStringRegexpReplaceV1Fn GetStringRegexpReplaceV1Fn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.string_regexp_replace;
}

TqexStringFusedChainV1Fn GetStringFusedChainV1Fn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.string_fused_chain;
}

TqexStringEvalPredBitmaskV1Fn GetStringEvalPredBitmaskV1Fn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.string_eval_pred_bitmask;
}

void ReloadStringExprEngineApiForTesting() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    LoadApiLocked(state);
}

bool IsStringVariantAvailable(TqexStringVariantHint hint) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded) {
        return false;
    }
    switch (hint) {
    case TQEX_STR_VARIANT_S1_COMPRESSED:
        return api.string_eval_compressed != nullptr;
    case TQEX_STR_VARIANT_S2_TCR_FLAT:
        return api.string_tcr_flat_eval != nullptr;
    case TQEX_STR_VARIANT_S3_RADIX257:
        return api.string_radix257_keys != nullptr &&
               api.string_radix257_compare != nullptr;
    case TQEX_STR_VARIANT_S4_LEX_DICT_LUT:
        return api.string_lex_dict_eval != nullptr;
    case TQEX_STR_VARIANT_S5_BLOOM_TOPK:
        return api.string_bloom_topk != nullptr;
    default:
        return api.string_eval_compressed != nullptr ||
               api.string_tcr_flat_eval != nullptr;
    }
}

bool IsExprVariantAvailable(TqexExprVariantHint hint) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded) {
        return false;
    }
    switch (hint) {
    case TQEX_EXPR_VARIANT_E1_LIFT:
        return api.expr_eval_lift != nullptr;
    case TQEX_EXPR_VARIANT_E2_TILELANG_AOT:
        return api.expr_eval_aot != nullptr;
    case TQEX_EXPR_VARIANT_E3_BYTECODE_VM:
        return api.expr_eval_vm != nullptr;
    case TQEX_EXPR_VARIANT_E4_MICROTILE:
        return api.expr_eval_microtile != nullptr;
    default:
        return api.expr_eval_vm != nullptr || api.expr_eval_microtile != nullptr;
    }
}

} // namespace tqex
} // namespace duckdb
