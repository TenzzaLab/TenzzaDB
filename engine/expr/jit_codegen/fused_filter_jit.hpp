// SPDX-License-Identifier: Apache-2.0
// Internal shared codegen helpers between fused_agg_jit.cpp and fused_filter_jit.cpp.
#pragma once

#include "fused_agg_jit.hpp"

#include <string>

namespace tenzza::jit::detail {

struct ExprEmitFlags {
    bool int_arith = false;
    bool casts = false;
    bool logical_casts = false;
    bool rounding = false;
    bool decimal = false;
    bool calendar = false;
    bool compare = false;
    bool canonical = false;
    bool limits = false;
    bool magnitude = false;
    bool float_bits = false;
    bool wide = false;
};

bool EmitExprCode(const FusedExprIR &expr, const std::string &prefix, const std::string &indent,
                  ExprEmitFlags &flags, std::string &code_out, std::string &res_var_out);

void EmitColumnLoad(const FusedColDesc &cd, uint32_t cid, const std::string &indent,
                    std::string &body, bool force_const_tile = false);

bool EmitModeF0FilterKernel(const FusedAggStructuralIR &ir, const std::string &entry,
                            ExprEmitFlags &flags, std::string &ksrc);

} // namespace tenzza::jit::detail
