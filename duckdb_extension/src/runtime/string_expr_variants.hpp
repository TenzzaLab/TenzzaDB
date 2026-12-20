// SPDX-License-Identifier: Apache-2.0
// Extended dlsym accessors for additive v1 GPU String Engine symbols resolved by
// string_expr_variants.cpp (`tqex_string_regexp_replace_v1`, `tqex_string_fused_chain_v1`).
// Strict -std=c++11.
#pragma once

#include "tqex_string_engine_c_api.h"

namespace duckdb {
namespace tqex {

typedef int32_t (*TqexStringRegexpReplaceV1Fn)(
    const TqexTcrColumnView *src_col, const char *h_pattern, uint32_t pattern_len,
    const char *h_rewrite, uint32_t rewrite_len, const char *h_options_or_null,
    uint32_t options_len, uint64_t slice_row_offset, uint64_t slice_row_count,
    TqexTcrColumnView *dst_out, int32_t device_id);

typedef int32_t (*TqexStringFusedChainV1Fn)(const TqexTcrColumnView *src_col,
                                            const TqexFusedStringChainDesc *desc,
                                            TqexTcrColumnView *dst_out, int32_t device_id);

typedef int32_t (*TqexStringEvalPredBitmaskV1Fn)(const TqexTcrColumnView *str_col,
                                                 const TqexStringOpDesc *ops, uint32_t num_ops,
                                                 const uint64_t *d_in_mask_or_null,
                                                 uint64_t *d_out_mask, uint8_t intersect,
                                                 int32_t device_id);

TqexStringRegexpReplaceV1Fn GetStringRegexpReplaceV1Fn();
TqexStringFusedChainV1Fn GetStringFusedChainV1Fn();
TqexStringEvalPredBitmaskV1Fn GetStringEvalPredBitmaskV1Fn();

} // namespace tqex
} // namespace duckdb
