// SPDX-License-Identifier: Apache-2.0
// Lazy runtime bridge for GPU String Engine (S1..S5) and Expr Engine (E1..E4)
// symbols via the central engine_loader manager, plus idempotent KernelRegistry wiring.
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

void ResetFailedStringExprLoader();

struct ApiLoaderState {
    std::mutex mu;
    bool initialized;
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
          string_pack_short_key128(nullptr) {
        RegisterEngineLoaderResetCallback(&ResetFailedStringExprLoader);
    }
};

ApiLoaderState &GetApiLoaderState() {
    static ApiLoaderState state;
    return state;
}

void ResetFailedStringExprLoader() {
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.table.library_loaded) {
        state.initialized = false;
        g_string_expr_engine_loaded.store(false, std::memory_order_release);
    }
}

void LoadApiLocked(ApiLoaderState &state) {
    state.initialized = true;
    if (ResolveEngineSymbolRaw("tenzza_device_available") == nullptr) {
        g_string_expr_engine_loaded.store(false, std::memory_order_release);
        return;
    }

    StringExprEngineApiTable tmp;
    tmp.library_loaded = true;
    tmp.library_path = GetLoadedEngineLibraryPath();

    // String Engine C ABI symbols (S1..S5)
    tmp.string_abi_version_fn =
        ResolveEngineSymbol<TenzzaStringAbiVersionFn>("tenzza_string_abi_version");
    tmp.string_eval_compressed =
        ResolveEngineSymbol<TenzzaStringEvalCompressedFn>("tenzza_string_eval_compressed");
    tmp.string_eval_flat = ResolveEngineSymbol<TenzzaStringEvalFlatFn>("tenzza_string_eval_flat");
    tmp.string_radix257_keys =
        ResolveEngineSymbol<TenzzaStringRadix257KeysFn>("tenzza_string_radix257_keys");
    tmp.string_radix257_compare =
        ResolveEngineSymbol<TenzzaStringRadix257CompareFn>("tenzza_string_radix257_compare");
    tmp.string_lex_dict_eval =
        ResolveEngineSymbol<TenzzaStringLexDictEvalFn>("tenzza_string_lex_dict_eval");
    tmp.string_bloom_topk =
        ResolveEngineSymbol<TenzzaStringBloomTopKFn>("tenzza_string_bloom_topk");
    tmp.string_eval_compressed_capture = ResolveEngineSymbol<TenzzaStringEvalCompressedCaptureFn>(
        "tenzza_string_eval_compressed_capture");
    tmp.string_eval_flat_capture =
        ResolveEngineSymbol<TenzzaStringEvalFlatCaptureFn>("tenzza_string_eval_flat_capture");
    tmp.string_lex_dict_eval_capture = ResolveEngineSymbol<TenzzaStringLexDictEvalCaptureFn>(
        "tenzza_string_lex_dict_eval_capture");
    tmp.string_concat = ResolveEngineSymbol<TenzzaStringConcatFn>("tenzza_string_concat");
    tmp.string_replace_split =
        ResolveEngineSymbol<TenzzaStringReplaceSplitFn>("tenzza_string_replace_split");
    tmp.string_regexp = ResolveEngineSymbol<TenzzaStringRegexpFn>("tenzza_string_regexp");
    tmp.string_case_when = ResolveEngineSymbol<TenzzaStringCaseWhenFn>("tenzza_string_case_when");
    tmp.string_cast_int_to_varchar =
        ResolveEngineSymbol<TenzzaStringCastIntToVarcharFn>("tenzza_string_cast_int_to_varchar");
    tmp.string_cast_typed_to_varchar = ResolveEngineSymbol<TenzzaStringCastTypedToVarcharFn>(
        "tenzza_string_cast_typed_to_varchar");
    TenzzaStringRegexpReplaceFn regexp_replace =
        ResolveEngineSymbol<TenzzaStringRegexpReplaceFn>("tenzza_string_regexp_replace");
    TenzzaStringFusedChainFn fused_chain =
        ResolveEngineSymbol<TenzzaStringFusedChainFn>("tenzza_string_fused_chain");
    TenzzaStringEvalPredBitmaskFn eval_pred_bitmask =
        ResolveEngineSymbol<TenzzaStringEvalPredBitmaskFn>("tenzza_string_eval_pred_bitmask");
    tmp.string_unicode_case_2pass = ResolveEngineSymbol<TenzzaStringUnicodeCase2PassFn>(
        "tenzza_string_unicode_case_2pass");
    tmp.string_regex_nfa_validate = ResolveEngineSymbol<TenzzaStringRegexNfaValidateFn>(
        "tenzza_string_regex_nfa_validate");
    tmp.string_regex_nfa_eval =
        ResolveEngineSymbol<TenzzaStringRegexNfaEvalFn>("tenzza_string_regex_nfa_eval");
    TenzzaStringPackShortKey128AccessorFn pack_short_key128 =
        ResolveEngineSymbol<TenzzaStringPackShortKey128AccessorFn>(
            "tenzza_string_pack_short_key128");

    if (tmp.string_abi_version_fn != nullptr) {
        tmp.string_abi_version = tmp.string_abi_version_fn();
    }

    // Expr Engine C ABI symbols (E1..E4)
    tmp.expr_abi_version_fn =
        ResolveEngineSymbol<TenzzaExprAbiVersionFn>("tenzza_expr_abi_version");
    tmp.expr_eval_lift = ResolveEngineSymbol<TenzzaExprEvalLiftFn>("tenzza_expr_eval_lift");
    tmp.expr_eval_aot = ResolveEngineSymbol<TenzzaExprEvalAotFn>("tenzza_expr_eval_aot");
    tmp.expr_eval_vm = ResolveEngineSymbol<TenzzaExprEvalVmFn>("tenzza_expr_eval_vm");
    tmp.expr_eval_microtile =
        ResolveEngineSymbol<TenzzaExprEvalMicrotileFn>("tenzza_expr_eval_microtile");
    tmp.expr_eval_in_list =
        ResolveEngineSymbol<TenzzaExprEvalInListFn>("tenzza_expr_eval_in_list");
    tmp.expr_eval_strftime =
        ResolveEngineSymbol<TenzzaExprEvalStrftimeFn>("tenzza_expr_eval_strftime");
    tmp.expr_eval_try_cast_varchar =
        ResolveEngineSymbol<TenzzaExprEvalTryCastVarcharFn>("tenzza_expr_eval_try_cast_varchar");
    tmp.expr_eval_transient_dict_string = ResolveEngineSymbol<TenzzaExprEvalTransientDictStringFn>(
        "tenzza_expr_eval_transient_dict_string");
    tmp.dict_canonicalize =
        ResolveEngineSymbol<TenzzaDictCanonicalizeFn>("tenzza_dict_canonicalize");
    tmp.dict_materialize_flat =
        ResolveEngineSymbol<TenzzaDictMaterializeFlatFn>("tenzza_dict_materialize_flat");
    TenzzaExprEvalTinyAluAccessorFn eval_tiny_alu =
        ResolveEngineSymbol<TenzzaExprEvalTinyAluAccessorFn>("tenzza_expr_eval_tiny_alu");
    TenzzaExprEvalBitmaskSipFn eval_bitmask_sip =
        ResolveEngineSymbol<TenzzaExprEvalBitmaskSipFn>("tenzza_expr_eval_bitmask_sip");
    TenzzaExprJitEvalAccessorFn jit_eval =
        ResolveEngineSymbol<TenzzaExprJitEvalAccessorFn>("tenzza_expr_jit_eval");
    TenzzaExprJitStatsAccessorFn jit_stats =
        ResolveEngineSymbol<TenzzaExprJitStatsAccessorFn>("tenzza_expr_jit_stats");
    TenzzaExprJitClearCacheAccessorFn jit_clear_cache =
        ResolveEngineSymbol<TenzzaExprJitClearCacheAccessorFn>("tenzza_expr_jit_clear_cache");
    TenzzaStageExecPostAggTopkAccessorFn stage_post_agg_topk =
        ResolveEngineSymbol<TenzzaStageExecPostAggTopkAccessorFn>(
            "tenzza_stage_exec_post_agg_topk");
    TenzzaStageExecHashBuildAccessorFn stage_hash_build =
        ResolveEngineSymbol<TenzzaStageExecHashBuildAccessorFn>("tenzza_stage_exec_hash_build");
    TenzzaStageExecMultiSinkAccessorFn stage_multi_sink =
        ResolveEngineSymbol<TenzzaStageExecMultiSinkAccessorFn>("tenzza_stage_exec_multi_sink");

    if (tmp.expr_abi_version_fn != nullptr) {
        tmp.expr_abi_version = tmp.expr_abi_version_fn();
    }

    state.table = tmp;
    state.string_regexp_replace = regexp_replace;
    state.string_fused_chain = fused_chain;
    state.string_eval_pred_bitmask = eval_pred_bitmask;
    state.expr_eval_tiny_alu = eval_tiny_alu;
    state.expr_eval_bitmask_sip = eval_bitmask_sip;
    state.expr_jit_eval = jit_eval;
    state.expr_jit_stats = jit_stats;
    state.expr_jit_clear_cache = jit_clear_cache;
    state.stage_exec_post_agg_topk = stage_post_agg_topk;
    state.stage_exec_hash_build = stage_hash_build;
    state.stage_exec_multi_sink = stage_multi_sink;
    state.string_pack_short_key128 = pack_short_key128;
    g_string_expr_engine_loaded.store(true, std::memory_order_release);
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
    static const StringExprEngineApiTable kEmptyTable;
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadApiLocked(state);
    }
    return state.table.library_loaded ? state.table : kEmptyTable;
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
    ReloadEngineLoaderForTesting();
    ApiLoaderState &state = GetApiLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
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
    state.initialized = false;
    g_string_expr_engine_loaded.store(false, std::memory_order_release);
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
