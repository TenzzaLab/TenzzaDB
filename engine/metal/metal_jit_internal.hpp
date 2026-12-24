// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "metal_context.hpp"
#include "metal_jit_compiler.hpp"
#include "metal_memory.hpp"
#include "metal_column_store.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_primitives_api.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace m8::jit {

using U32 = uint32_t;
using U64 = uint64_t;
using I64 = int64_t;

struct JitScratch {
    void *ptr = nullptr;
    bool alloc(size_t bytes) {
        return !tenzza_device_alloc(std::max<size_t>(bytes, 16u), &ptr, 0) && ptr;
    }
    ~JitScratch() {
        if (ptr) tenzza_device_free(ptr, 0);
    }
};

constexpr U32 kTypeWidths[] = {1, 2, 4, 8, 1, 2, 4, 8, 4, 8, 1, 0, 16};

inline bool isJitNumericType(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL;
}

inline bool isJitIntOrBool(int dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL;
}

inline bool isSignedType(int dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64;
}

inline bool isFloatType(int dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

struct Hash128 {
    U64 lo = 0xCBF29CE484222325ULL;
    U64 hi = 0x84222325CBF29CE4ULL;
    void mix(U64 v) {
        lo ^= v;
        lo *= 0x100000001B3ULL;
        hi ^= (v * 0x9E3779B97F4A7C15ULL) ^ (lo >> 29u);
        hi *= 0x100000001B3ULL;
    }
    std::string hex() const {
        char buf[36];
        std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                      static_cast<unsigned long long>(hi),
                      static_cast<unsigned long long>(lo));
        return std::string(buf);
    }
};

struct ColSlot {
    U64 data = 0;
    U64 valid = 0;
    U64 compBase = 0;
    U64 indexedIds = 0;
    U32 dtype = 0;
    U32 hasValid = 0;
    U32 compBw = 0;
    U32 compFlags = 0; // bit16=isFixedComp, bit17=hasIndexedIds, bit18=allowNullId, bits0..7=srcWidth, bit8=isSigned
};
static_assert(sizeof(ColSlot) == 48);

inline U32 colSlotCompMode(const ColSlot &sl) {
    U32 cm = 0u;
    if ((sl.compFlags & 0x10000u) != 0u) {
        cm = (sl.compBw == 0u) ? 1u : ((sl.compBw <= 31u) ? 2u : 3u);
    }
    U32 im = 0u;
    if ((sl.compFlags & 0x20000u) != 0u) {
        im = (sl.compFlags & 0x40000u) ? 2u : 1u;
    }
    return cm | (im << 2u);
}

void hashProgramStructure(Hash128 &h, const TenzzaExprProgramDesc &prog,
                          const int *colTypes, U32 numCols, const ColSlot *cols);
bool resolveNumericCol(const TenzzaColumnView &orig, ColSlot &slot,
                       std::vector<std::shared_ptr<void>> &pins);
bool canJitProgram(const TenzzaExprProgramDesc &prog, const int *colTypes, U32 numCols,
                   U32 numPreds, bool &needsSoftF64, bool &needsSoftI128);
const char *commonJitHelpersSource();
void emitTypedColLoad(std::ostringstream &os, const std::string &colsExpr, U32 colIdx, int dtype,
                      const std::string &rowExpr, const std::string &valVar, const std::string &validVar,
                      bool decl, U32 compMode);
using PreloadedColMap = std::unordered_map<U32, std::pair<std::string, std::string>>;

void emitProgramMsl(std::ostringstream &os,
                    const TenzzaExprProgramDesc &prog,
                    const int *colTypes,
                    const std::string &prefix,
                    const std::string &colsExpr,
                    const std::string &predsExpr,
                    const std::string &immExpr,
                    U32 immBase,
                    const std::string &rowExpr,
                    const std::string &errFlagExpr,
                    std::string &outValVar,
                    std::string &outValidVar,
                    const ColSlot *cols,
                    const PreloadedColMap *preloaded = nullptr);
id<MTLComputePipelineState> getOrCompileJitPipeline(const std::string &cacheKey,
                                                    const std::string &mslSource,
                                                    const char *fnName);
bool aggSpecializationsDisabled(const TenzzaAggPlanDesc &plan,
                                const TenzzaAggFusedExprInput *fusion);

} // namespace m8::jit
