// SPDX-License-Identifier: Apache-2.0
// Internal zero-include CUDA/HIP device codegen snippets for Whole-Stage E5 JIT.
#pragma once

#include <cstdint>
#include <string>

namespace tenzza::jit::detail {

struct CompEmitConfig {
    uint32_t num_comp = 0u;        // total compressed columns
    uint32_t smem_comp = 0u;       // min(num_comp, kFusedSmemCompCap) cached in SMEM
    uint32_t num_dfor = 0u;        // SMEM DELTA_FOR slots (<= 4)
    uint32_t dfor_mask = 0u;       // bitmask over 0..smem_comp-1
    bool need_const = false;
    bool need_rle = false;
    bool need_bp = false;
    bool need_dfor_slow = false;   // true iff any compressed col has DELTA_FOR (incl. c >= 12)
    bool need_uncomp = false;
    bool need_null = false;
    bool emit_const_tile = false;
};

extern const char kDevTypesBase[];
extern const char kDevWideBase[];
extern const char kDevA0Struct[];
extern const char kDevBStructs[];
extern const char kDevCellBase[];
extern const char kDevFloatBits[];
extern const char kDevCompare[];
extern const char kDevCanonical[];
extern const char kDevLimits[];
extern const char kDevMagnitude[];
extern const char kDevPower10[];
extern const char kDevNarrowRead[];
extern const char kDevBitValid[];
extern const char kDevByteValid[];
extern const char kDevOrderKeyF32[];
extern const char kDevOrderKeyF64[];
extern const char kDevHash[];
extern const char kDevSipBloom[];
extern const char kDevAtomicAddU64[];
extern const char kDevAtomicCasOr[];
extern const char kDevAtomicMinMax[];
extern const char kDevAtomicMinMaxI128[];
extern const char kDevAtomicF64[];
extern const char kDevAtomicI192[];
extern const char kDevIntArith[];
extern const char kDevCasts[];
extern const char kDevLogicalCasts[];
extern const char kDevRounding[];
extern const char kDevDecimal[];
extern const char kDevCalendar[];

void EmitCompCacheSupport(std::string &src, const CompEmitConfig &cfg);

} // namespace tenzza::jit::detail
