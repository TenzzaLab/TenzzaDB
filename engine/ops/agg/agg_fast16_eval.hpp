// SPDX-License-Identifier: Apache-2.0
// Thin compatibility shim forwarding inline expression evaluation directly to E3
// EvalFixedExprRow64Call after retirement of the overlapping Fast16 AOT evaluator.
// Portable across NVIDIA CUDA and AMD ROCm HIP.
#pragma once

#include "ops/agg/agg_tiny_alu_types.hpp"

namespace tenzza::agg {

struct CompactInlineProgSmem {
    uint32_t unused;
};

struct EmptyCompactProgSmem {
    uint32_t unused;
};

__host__ __device__ inline uint8_t ClassifyFastInlineProgram(const TenzzaExprProgramDesc &) {
    return 0u;
}

__device__ inline void LoadCompactInlineProgToShared(
    const tenzza::expr::inlined::ExprInlineProgramRef &, CompactInlineProgSmem &) {}

__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalInlineProgFastDispatch(
    uint8_t, const TenzzaExprProgramDesc &prog, const tenzza::expr::ExprProgramMeta &meta,
    const tenzza::expr::ExprDeviceCol *inputs, uint64_t row) {
    return tenzza::expr::inlined::EvalFixedExprRow64Call(&prog, &meta, inputs, row);
}

__device__ __forceinline__ tenzza::expr::inlined::InlineEvalResult64 EvalCompactInlineProg(
    const CompactInlineProgSmem &, const tenzza::expr::inlined::ExprInlineProgramRef &ref,
    uint64_t row) {
    return tenzza::expr::inlined::EvalFixedExprRow64Call(ref.d_prog, ref.d_meta, ref.d_inputs, row);
}

} // namespace tenzza::agg
