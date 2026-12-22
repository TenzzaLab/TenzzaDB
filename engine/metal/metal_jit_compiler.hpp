// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include <cstdint>

namespace m8 {

// Returns 0 on success, >0 to fall back to general interpreter/primitives, <0 on fatal error.
int jitEvalExpr(const TenzzaExprProgramDesc *prog,
                const TenzzaColumnView *inputs,
                uint32_t count,
                const uint8_t *predicates,
                uint32_t numPreds,
                const uint64_t *filterBitsOrNull,
                TenzzaColumnView *out);

// Returns 0 on success, >0 to fall back, <0 on fatal error.
int jitEvalBitmask(const TenzzaExprProgramDesc *prog,
                   const TenzzaColumnView *inputs,
                   uint32_t count,
                   uint64_t rows,
                   const uint64_t *inFilterBitsOrNull,
                   const TenzzaJoinBloomFilterHandle *sipBloomOrNull,
                   uint32_t sipKeyColIdx,
                   uint64_t *dstBits,
                   uint64_t *popcountOutOrNull);

// Returns 0 on success, >0 to fall back to general agg path, <0 on fatal error.
int jitEvalFusedAggUngrouped(const TenzzaTableDesc &table,
                             const TenzzaAggPlanDesc &plan,
                             const TenzzaAggFusedExprInput *fusion,
                             const TenzzaJoinBloomFilterHandle *sipBloomOrNull,
                             uint32_t sipKeyColIdx,
                             TenzzaAggResultDesc &out);

// Returns 0 on success, >0 to fall back to general agg path, <0 on fatal error.
int jitEvalFusedAggGrouped(const TenzzaTableDesc &table,
                           const TenzzaAggPlanDesc &plan,
                           const TenzzaAggFusedExprInput *fusion,
                           const TenzzaJoinBloomFilterHandle *sipBloomOrNull,
                           uint32_t sipKeyColIdx,
                           TenzzaAggResultDesc &out);

} // namespace m8
