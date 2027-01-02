// SPDX-License-Identifier: Apache-2.0
// Extended accessors for GPU String Engine symbols resolved by string_expr_loader.cpp
// (`tenzza_string_regexp_replace`, `tenzza_string_fused_chain`, `tenzza_string_eval_pred_bitmask`)
// via the central engine_loader manager. Strict -std=c++11.
#pragma once

#include "tenzza_expr_api.h"
#include "tenzza_string_api.h"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

typedef int32_t (*TenzzaStringRegexpReplaceFn)(
    const TenzzaColumnView *src_col, const char *h_pattern, uint32_t pattern_len,
    const char *h_rewrite, uint32_t rewrite_len, const char *h_options_or_null,
    uint32_t options_len, uint64_t slice_row_offset, uint64_t slice_row_count,
    TenzzaColumnView *dst_out, int32_t device_id);

typedef int32_t (*TenzzaStringFusedChainFn)(const TenzzaColumnView *src_col,
                                            const TenzzaFusedStringChainDesc *desc,
                                            TenzzaColumnView *dst_out, int32_t device_id);

typedef int32_t (*TenzzaStringEvalPredBitmaskFn)(const TenzzaColumnView *str_col,
                                                 const TenzzaStringOpDesc *ops, uint32_t num_ops,
                                                 const uint64_t *d_in_mask_or_null,
                                                 uint64_t *d_out_mask, uint8_t intersect,
                                                 int32_t device_id);

typedef int32_t (*TenzzaStringUnicodeCase2PassAccessorFn)(const TenzzaColumnView *src_col,
                                                          uint8_t to_upper,
                                                          TenzzaColumnView *dst_out,
                                                          int32_t device_id);

typedef int32_t (*TenzzaStringRegexNfaValidateAccessorFn)(
    const char *h_pattern, uint32_t pattern_len, const char *h_rewrite_or_null,
    uint32_t rewrite_len, const char *h_options_or_null, uint32_t options_len,
    uint8_t op_mode, int32_t group_idx);

typedef int32_t (*TenzzaStringRegexNfaEvalAccessorFn)(const TenzzaColumnView *src_col,
                                                      const TenzzaRegexNfaSpec *spec,
                                                      TenzzaColumnView *dst_out,
                                                      int32_t device_id);

typedef int32_t (*TenzzaExprEvalTinyAluAccessorFn)(const TenzzaExprProgramDesc *program,
                                                   const TenzzaColumnView *inputs,
                                                   uint32_t num_inputs,
                                                   const uint64_t *d_filter_bits_or_null,
                                                   TenzzaColumnView *dst_out,
                                                   int32_t device_id);

typedef int32_t (*TenzzaExprJitEvalAccessorFn)(const TenzzaExprProgramDesc *program,
                                               const TenzzaColumnView *inputs,
                                               uint32_t num_inputs,
                                               const uint8_t *d_string_preds_or_null,
                                               uint32_t num_string_preds,
                                               uint8_t block_for_compile,
                                               TenzzaColumnView *dst_out,
                                               int32_t device_id);

typedef int32_t (*TenzzaExprJitStatsAccessorFn)(TenzzaExprJitStats *stats_out);
typedef void (*TenzzaExprJitClearCacheAccessorFn)(void);

typedef int32_t (*TenzzaStageExecPostAggTopkAccessorFn)(
    const TenzzaStagePostAggTopkDesc *desc,
    TenzzaStagePostAggTopkResult *result_out);
typedef int32_t (*TenzzaStageExecHashBuildAccessorFn)(
    const TenzzaStageHashBuildDesc *desc,
    TenzzaStageHashBuildResult *result_out);
typedef int32_t (*TenzzaStageExecMultiSinkAccessorFn)(
    const TenzzaStageMultiSinkDesc *desc,
    TenzzaStageMultiSinkResult *result_out);

typedef int32_t (*TenzzaStringPackShortKey128AccessorFn)(const TenzzaColumnView *str_col,
                                                         const uint64_t *d_filter_bits_or_null,
                                                         uint64_t *d_out_hi,
                                                         uint64_t *d_out_lo,
                                                         uint8_t *h_all_short_out,
                                                         int32_t device_id);

// Lock-free atomic check: true iff libtenzza_engine was already loaded via this loader.
// NEVER triggers dlopen.
bool IsStringExprEngineLoadedNow();

TenzzaStringRegexpReplaceFn GetStringRegexpReplaceFn();
TenzzaStringFusedChainFn GetStringFusedChainFn();
TenzzaStringEvalPredBitmaskFn GetStringEvalPredBitmaskFn();
TenzzaStringUnicodeCase2PassAccessorFn GetStringUnicodeCase2PassFn();
TenzzaStringRegexNfaValidateAccessorFn GetStringRegexNfaValidateFn();
TenzzaStringRegexNfaEvalAccessorFn GetStringRegexNfaEvalFn();
TenzzaExprEvalTinyAluAccessorFn GetExprEvalTinyAluFn();
TenzzaExprJitEvalAccessorFn GetExprJitEvalFn();
TenzzaExprJitStatsAccessorFn GetExprJitStatsFn();
TenzzaExprJitClearCacheAccessorFn GetExprJitClearCacheFn();
TenzzaStageExecPostAggTopkAccessorFn GetStageExecPostAggTopkFn();
TenzzaStageExecHashBuildAccessorFn GetStageExecHashBuildFn();
TenzzaStageExecMultiSinkAccessorFn GetStageExecMultiSinkFn();
TenzzaStringPackShortKey128AccessorFn GetStringPackShortKey128Fn();

inline bool ValidateRegexNfaWithEngine(const std::string &pat, const std::string *rew,
                                       const std::string &opts, TenzzaRegexNfaMode mode,
                                       int32_t group_idx) {
    TenzzaStringRegexNfaValidateAccessorFn vfn = GetStringRegexNfaValidateFn();
    if (!vfn) return false;
    return vfn(pat.empty() ? "" : pat.data(), static_cast<uint32_t>(pat.size()),
               rew ? (rew->empty() ? "" : rew->data()) : nullptr,
               rew ? static_cast<uint32_t>(rew->size()) : 0u,
               opts.empty() ? nullptr : opts.data(), static_cast<uint32_t>(opts.size()),
               static_cast<uint8_t>(mode), group_idx) == TENZZA_STRING_OK;
}

} // namespace tenzza
} // namespace duckdb
