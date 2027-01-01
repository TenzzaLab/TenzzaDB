// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym bridge for GPU String Engine (S1..S5) and Expr Engine (E1..E4)
// symbols in libtenzza_engine.{so,dylib}, plus idempotent KernelRegistry variant wiring.
// Strict -std=c++11; gracefully reports unavailable on CPU-only environments.

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/string_expr_loader.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/kernel_registry.hpp"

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

std::atomic<bool> g_string_expr_engine_loaded(false);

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

double CostStrS2Flat(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
    const double len = f.avg_str_len > 0.0 ? f.avg_str_len : 16.0;
    const double base = f.is_cpu_device ? 0.012 : 0.0035;
    return 20.0 + rows * base * (1.0 + len * 0.015);
}

double CostStrS3Radix257(const KernelCostFeatures &f) {
    const double rows = SafeRowEstimate(f);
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
    if (f.vram_budget_bytes > 0 && f.row_count > 0 &&
        f.vram_budget_bytes < f.row_count * 64ULL) {
        return 12.0 + rows * 0.0018;
    }
    return 32.0 + rows * 0.0032;
}

double CostExprTinyAlu(const KernelCostFeatures &f) {
    return CostExprE3BytecodeVm(f) + 1.0;
}

double CostExprE5Jit(const KernelCostFeatures &f) {
    return CostExprE3BytecodeVm(f) + 2.0;
}

double CostStrShortKey128(const KernelCostFeatures &f) {
    return CostStrS2Flat(f) + 1.0;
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

struct ApiLoaderState {
    std::mutex mu;
    bool initialized;
    void *handle;
    StringExprEngineApiTable table;
    TenzzaStringRegexpReplaceFn string_regexp_replace;
    TenzzaStringFusedChainFn string_fused_chain;
    TenzzaStringEvalPredBitmaskFn string_eval_pred_bitmask;
    TenzzaExprEvalTinyAluAccessorFn expr_eval_tiny_alu;
    TenzzaExprEvalBitmaskSipFn expr_eval_bitmask_sip;
    TenzzaExprJitEvalAccessorFn expr_jit_eval;
    TenzzaExprJitStatsAccessorFn expr_jit_stats;
    TenzzaExprJitClearCacheAccessorFn expr_jit_clear_cache;
    TenzzaStageExecPostAggTopkAccessorFn stage_exec_post_agg_topk;
    TenzzaStageExecHashBuildAccessorFn stage_exec_hash_build;
    TenzzaStageExecMultiSinkAccessorFn stage_exec_multi_sink;
    TenzzaStringPackShortKey128AccessorFn string_pack_short_key128;

    ApiLoaderState()
        : initialized(false),
          handle(nullptr),
          string_regexp_replace(nullptr),
          string_fused_chain(nullptr),
          string_eval_pred_bitmask(nullptr),
          expr_eval_tiny_alu(nullptr),
          expr_eval_bitmask_sip(nullptr),
          expr_jit_eval(nullptr),
          expr_jit_stats(nullptr),
          expr_jit_clear_cache(nullptr),
          stage_exec_post_agg_topk(nullptr),
          stage_exec_hash_build(nullptr),
          stage_exec_multi_sink(nullptr),
          string_pack_short_key128(nullptr) {}
};

ApiLoaderState &GetApiLoaderState() {
    static ApiLoaderState state;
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

void LoadApiLocked(ApiLoaderState &state) {
    state.table = StringExprEngineApiTable();
    state.string_regexp_replace = nullptr;
    state.string_fused_chain = nullptr;
    state.string_eval_pred_bitmask = nullptr;
    state.expr_eval_tiny_alu = nullptr;
    state.expr_eval_bitmask_sip = nullptr;
    state.expr_jit_eval = nullptr;
    state.expr_jit_stats = nullptr;
    state.expr_jit_clear_cache = nullptr;
    state.stage_exec_post_agg_topk = nullptr;
    state.stage_exec_hash_build = nullptr;
    state.stage_exec_multi_sink = nullptr;
    state.string_pack_short_key128 = nullptr;
    state.initialized = true;
    g_string_expr_engine_loaded.store(false, std::memory_order_release);

#if !defined(_WIN32)
    const std::vector<std::string> candidates = BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&RegisterStringExprEngineVariants), true);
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
    g_string_expr_engine_loaded.store(true, std::memory_order_release);

    // String Engine C ABI symbols (S1..S5)
    state.table.string_abi_version_fn =
        ResolveSym<TenzzaStringAbiVersionFn>(loaded, "tenzza_string_abi_version");
    state.table.string_eval_compressed =
        ResolveSym<TenzzaStringEvalCompressedFn>(loaded, "tenzza_string_eval_compressed");
    state.table.string_eval_flat =
        ResolveSym<TenzzaStringEvalFlatFn>(loaded, "tenzza_string_eval_flat");
    state.table.string_radix257_keys =
        ResolveSym<TenzzaStringRadix257KeysFn>(loaded, "tenzza_string_radix257_keys");
    state.table.string_radix257_compare =
        ResolveSym<TenzzaStringRadix257CompareFn>(loaded, "tenzza_string_radix257_compare");
    state.table.string_lex_dict_eval =
        ResolveSym<TenzzaStringLexDictEvalFn>(loaded, "tenzza_string_lex_dict_eval");
    state.table.string_bloom_topk =
        ResolveSym<TenzzaStringBloomTopKFn>(loaded, "tenzza_string_bloom_topk");
    state.table.string_eval_compressed_capture =
        ResolveSym<TenzzaStringEvalCompressedCaptureFn>(
            loaded, "tenzza_string_eval_compressed_capture");
    state.table.string_eval_flat_capture =
        ResolveSym<TenzzaStringEvalFlatCaptureFn>(loaded, "tenzza_string_eval_flat_capture");
    state.table.string_lex_dict_eval_capture =
        ResolveSym<TenzzaStringLexDictEvalCaptureFn>(
            loaded, "tenzza_string_lex_dict_eval_capture");
    state.table.string_concat =
        ResolveSym<TenzzaStringConcatFn>(loaded, "tenzza_string_concat");
    state.table.string_replace_split =
        ResolveSym<TenzzaStringReplaceSplitFn>(loaded, "tenzza_string_replace_split");
    state.table.string_regexp =
        ResolveSym<TenzzaStringRegexpFn>(loaded, "tenzza_string_regexp");
    state.table.string_case_when =
        ResolveSym<TenzzaStringCaseWhenFn>(loaded, "tenzza_string_case_when");
    state.table.string_cast_int_to_varchar =
        ResolveSym<TenzzaStringCastIntToVarcharFn>(loaded, "tenzza_string_cast_int_to_varchar");
    state.table.string_cast_typed_to_varchar =
        ResolveSym<TenzzaStringCastTypedToVarcharFn>(
            loaded, "tenzza_string_cast_typed_to_varchar");
    state.string_regexp_replace =
        ResolveSym<TenzzaStringRegexpReplaceFn>(loaded, "tenzza_string_regexp_replace");
    state.string_fused_chain =
        ResolveSym<TenzzaStringFusedChainFn>(loaded, "tenzza_string_fused_chain");
    state.string_eval_pred_bitmask =
        ResolveSym<TenzzaStringEvalPredBitmaskFn>(loaded, "tenzza_string_eval_pred_bitmask");
    state.table.string_unicode_case_2pass = ResolveSym<TenzzaStringUnicodeCase2PassFn>(
        loaded, "tenzza_string_unicode_case_2pass");
    state.table.string_regex_nfa_validate = ResolveSym<TenzzaStringRegexNfaValidateFn>(
        loaded, "tenzza_string_regex_nfa_validate");
    state.table.string_regex_nfa_eval = ResolveSym<TenzzaStringRegexNfaEvalFn>(
        loaded, "tenzza_string_regex_nfa_eval");
    state.string_pack_short_key128 = ResolveSym<TenzzaStringPackShortKey128AccessorFn>(
        loaded, "tenzza_string_pack_short_key128");

    if (state.table.string_abi_version_fn != nullptr) {
        state.table.string_abi_version = state.table.string_abi_version_fn();
    }

    // Expr Engine C ABI symbols (E1..E4)
    state.table.expr_abi_version_fn =
        ResolveSym<TenzzaExprAbiVersionFn>(loaded, "tenzza_expr_abi_version");
    state.table.expr_eval_lift =
        ResolveSym<TenzzaExprEvalLiftFn>(loaded, "tenzza_expr_eval_lift");
    state.table.expr_eval_aot =
        ResolveSym<TenzzaExprEvalAotFn>(loaded, "tenzza_expr_eval_aot");
    state.table.expr_eval_vm =
        ResolveSym<TenzzaExprEvalVmFn>(loaded, "tenzza_expr_eval_vm");
    state.table.expr_eval_microtile =
        ResolveSym<TenzzaExprEvalMicrotileFn>(loaded, "tenzza_expr_eval_microtile");
    state.table.expr_eval_in_list =
        ResolveSym<TenzzaExprEvalInListFn>(loaded, "tenzza_expr_eval_in_list");
    state.table.expr_eval_strftime =
        ResolveSym<TenzzaExprEvalStrftimeFn>(loaded, "tenzza_expr_eval_strftime");
    state.table.expr_eval_try_cast_varchar =
        ResolveSym<TenzzaExprEvalTryCastVarcharFn>(loaded, "tenzza_expr_eval_try_cast_varchar");
    state.table.expr_eval_transient_dict_string =
        ResolveSym<TenzzaExprEvalTransientDictStringFn>(
            loaded, "tenzza_expr_eval_transient_dict_string");
    state.table.dict_canonicalize =
        ResolveSym<TenzzaDictCanonicalizeFn>(loaded, "tenzza_dict_canonicalize");
    state.table.dict_materialize_flat =
        ResolveSym<TenzzaDictMaterializeFlatFn>(loaded, "tenzza_dict_materialize_flat");
    state.expr_eval_tiny_alu = ResolveSym<TenzzaExprEvalTinyAluAccessorFn>(
        loaded, "tenzza_expr_eval_tiny_alu");
    state.expr_eval_bitmask_sip = ResolveSym<TenzzaExprEvalBitmaskSipFn>(
        loaded, "tenzza_expr_eval_bitmask_sip");
    state.expr_jit_eval = ResolveSym<TenzzaExprJitEvalAccessorFn>(
        loaded, "tenzza_expr_jit_eval");
    state.expr_jit_stats = ResolveSym<TenzzaExprJitStatsAccessorFn>(
        loaded, "tenzza_expr_jit_stats");
    state.expr_jit_clear_cache = ResolveSym<TenzzaExprJitClearCacheAccessorFn>(
        loaded, "tenzza_expr_jit_clear_cache");
    state.stage_exec_post_agg_topk = ResolveSym<TenzzaStageExecPostAggTopkAccessorFn>(
        loaded, "tenzza_stage_exec_post_agg_topk");
    state.stage_exec_hash_build = ResolveSym<TenzzaStageExecHashBuildAccessorFn>(
        loaded, "tenzza_stage_exec_hash_build");
    state.stage_exec_multi_sink = ResolveSym<TenzzaStageExecMultiSinkAccessorFn>(
        loaded, "tenzza_stage_exec_multi_sink");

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

static const StringExprVariantAutoRegistrar g_string_expr_variant_auto_registrar;

} // namespace

bool IsStringExprEngineLoadedNow() {
    return g_string_expr_engine_loaded.load(std::memory_order_acquire);
}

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
                 "str.s2_flat", LogicalOpClass::STRING_OP,
                 "streaming_text_min", KernelTierKind::NATIVE_PIPELINE, 60, true, false,
                 PredAlwaysEligible, CostStrS2Flat,
                 "Contiguous flat UTF-8 byte-stream string evaluation (S2)"));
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
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.regex_nfa", LogicalOpClass::STRING_OP,
                 "string_regex_nfa", KernelTierKind::NATIVE_PIPELINE, 72, false, false,
                 PredGpuOnlyVariant, CostStrS2Flat,
                 "Unified Tier-1 GPU Thompson/PikeVM NFA regex engine with captures (M4)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.unicode_case_2pass", LogicalOpClass::STRING_OP,
                 "string_unicode_case", KernelTierKind::NATIVE_PIPELINE, 70, false, false,
                 PredGpuOnlyVariant, CostStrS2Flat,
                 "Tier-1 2-pass variable-length Unicode UPPER/LOWER string transform (M4)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "str.short_key128", LogicalOpClass::STRING_OP,
                 "string_short_key128", KernelTierKind::FUSED_AOT, 74, false, true,
                 PredGpuOnlyVariant, CostStrShortKey128,
                 "Order-preserving 15-byte inline ShortStrKey128 packing (M5)"));

    // All 4 Expr Engine variants (E1..E4) + M5 TinyAlu under LogicalOpClass::EXPR_EVAL
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.e1_lift", LogicalOpClass::EXPR_EVAL,
                 "linear_aggregate_scan", KernelTierKind::FUSED_AOT, 90, true,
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
                 "expression_get", KernelTierKind::NATIVE_PIPELINE, 60, true, false,
                 PredAlwaysEligible, CostExprE3BytecodeVm,
                 "64-bit register-inline bytecode expression VM evaluator (E3)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.e4_microtile", LogicalOpClass::EXPR_EVAL, "expr_microtile",
                 KernelTierKind::NATIVE_PIPELINE, 72, false, false, PredGpuOnlyVariant,
                 CostExprE4Microtile,
                 "64K-row L2 micro-tile evaluator for INT128/DECIMAL(38,s), wide DAGs, and VARCHAR (E4)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.tiny_alu", LogicalOpClass::EXPR_EVAL, "expression_get",
                 KernelTierKind::FUSED_AOT, 75, false, true, PredGpuOnlyVariant,
                 CostExprTinyAlu,
                 "Standalone zero-CALL TinyAlu expression evaluator with direct FIXED_COMP reads (M5)"));
    RegisterIfMissing(
        reg, MakeVariantDescriptor(
                 "expr.e5_jit", LogicalOpClass::EXPR_EVAL, "expression_get",
                 KernelTierKind::FUSED_AOT, 76, false, true, PredGpuOnlyVariant,
                 CostExprE5Jit,
                 "Non-blocking dual-backend (nvrtc/hiprtc) whole-stage expression JIT (E5 / M7)"));
}

const StringExprEngineApiTable &GetStringExprEngineApi() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.table;
}

TenzzaStringRegexpReplaceFn GetStringRegexpReplaceFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.string_regexp_replace;
}

TenzzaStringFusedChainFn GetStringFusedChainFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.string_fused_chain;
}

TenzzaStringEvalPredBitmaskFn GetStringEvalPredBitmaskFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.string_eval_pred_bitmask;
}

TenzzaStringUnicodeCase2PassAccessorFn GetStringUnicodeCase2PassFn() {
    return GetStringExprEngineApi().string_unicode_case_2pass;
}

TenzzaStringRegexNfaValidateAccessorFn GetStringRegexNfaValidateFn() {
    return GetStringExprEngineApi().string_regex_nfa_validate;
}

TenzzaStringRegexNfaEvalAccessorFn GetStringRegexNfaEvalFn() {
    return GetStringExprEngineApi().string_regex_nfa_eval;
}

TenzzaExprEvalTinyAluAccessorFn GetExprEvalTinyAluFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.expr_eval_tiny_alu;
}

TenzzaExprJitEvalAccessorFn GetExprJitEvalFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.expr_jit_eval;
}

TenzzaExprJitStatsAccessorFn GetExprJitStatsFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.expr_jit_stats;
}

TenzzaExprJitClearCacheAccessorFn GetExprJitClearCacheFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.expr_jit_clear_cache;
}

TenzzaStageExecPostAggTopkAccessorFn GetStageExecPostAggTopkFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.stage_exec_post_agg_topk;
}

TenzzaStageExecHashBuildAccessorFn GetStageExecHashBuildFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.stage_exec_hash_build;
}

TenzzaStageExecMultiSinkAccessorFn GetStageExecMultiSinkFn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.stage_exec_multi_sink;
}

TenzzaStringPackShortKey128AccessorFn GetStringPackShortKey128Fn() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.string_pack_short_key128;
}

bool HasExprEvalBitmaskSip() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.table.library_loaded && state.expr_eval_bitmask_sip != nullptr;
}

int32_t DispatchExprEvalBitmaskSip(const TenzzaExprProgramDesc &program,
                                   const TenzzaColumnView *inputs,
                                   uint32_t num_inputs,
                                   uint64_t row_count,
                                   const uint64_t *d_in_filter_bits_or_null,
                                   const TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                   uint32_t sip_key_col_idx,
                                   uint64_t *d_dst_bits,
                                   uint64_t *h_popcount_out_or_null,
                                   int32_t device_id) {
    TenzzaExprEvalBitmaskSipFn fn = nullptr;
    {
        ApiLoaderState &state = GetApiLoaderState();
        std::lock_guard<std::mutex> guard(state.mu);
        if (!state.initialized) {
            LoadApiLocked(state);
        }
        fn = state.expr_eval_bitmask_sip;
    }
    if (fn == nullptr) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    return fn(&program, inputs, num_inputs, row_count, d_in_filter_bits_or_null,
              sip_bloom_or_null, sip_key_col_idx, d_dst_bits, h_popcount_out_or_null,
              device_id);
}

void ReloadStringExprEngineApiForTesting() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    LoadApiLocked(state);
}

bool IsStringVariantAvailable(TenzzaStringVariantHint hint) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded) {
        return false;
    }
    switch (hint) {
    case TENZZA_STR_VARIANT_S1_COMPRESSED:
        return api.string_eval_compressed != nullptr;
    case TENZZA_STR_VARIANT_S2_FLAT:
        return api.string_eval_flat != nullptr;
    case TENZZA_STR_VARIANT_S3_RADIX257:
        return api.string_radix257_keys != nullptr &&
               api.string_radix257_compare != nullptr;
    case TENZZA_STR_VARIANT_S4_LEX_DICT_LUT:
        return api.string_lex_dict_eval != nullptr;
    case TENZZA_STR_VARIANT_S5_BLOOM_TOPK:
        return api.string_bloom_topk != nullptr;
    default:
        return api.string_eval_compressed != nullptr ||
               api.string_eval_flat != nullptr;
    }
}

bool IsExprVariantAvailable(TenzzaExprVariantHint hint) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded) {
        return false;
    }
    switch (hint) {
    case TENZZA_EXPR_VARIANT_E1_LIFT:
        return api.expr_eval_lift != nullptr;
    case TENZZA_EXPR_VARIANT_E2_TILELANG_AOT:
        return api.expr_eval_aot != nullptr;
    case TENZZA_EXPR_VARIANT_E3_BYTECODE_VM:
        return api.expr_eval_vm != nullptr;
    case TENZZA_EXPR_VARIANT_E4_MICROTILE:
        return api.expr_eval_microtile != nullptr;
    default:
        return api.expr_eval_vm != nullptr || api.expr_eval_microtile != nullptr;
    }
}

} // namespace tenzza
} // namespace duckdb
