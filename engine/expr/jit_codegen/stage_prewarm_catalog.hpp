// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 catalog of general, query-agnostic StageIR skeletons for offline
// seed-cache prewarming. Zero GPU runtime headers and zero benchmark/query identifiers.
#pragma once

#include "expr/jit_codegen/stage_ir.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

struct StagePrewarmSkeleton {
    std::string name;
    StageIR raw_ir;
};

struct StageCanonicalSkeleton {
    std::string name;
    StageIR canonical_ir;
    StageSignature signature;
    std::string ir_hash;
    std::string kernel_name;
};

// Atomically persists a compiled binary into an explicit cache root directory using the
// standard TZJC v1 header + FNV-1a checksum layout (implemented in jit_disk_cache.cpp).
// Independent of TENZZA_JIT_DISK_CACHE environment toggles for deterministic offline prewarming.
bool StoreJitBinaryToDir(const std::string &root_dir,
                         const std::string &gpu_arch,
                         const std::string &abi_ver,
                         const std::string &ir_hash,
                         const std::string &kernel_name,
                         const std::vector<uint8_t> &bytes);

// Returns the general, query-agnostic core StageIR skeleton catalog covering
// EXPR_PROJECT, FILTER_BITMASK, AGG_UNGROUPED, AGG_GROUPED, and TOPN_BLOCK.
std::vector<StagePrewarmSkeleton> BuildCoreStagePrewarmCatalog();

// Canonicalizes, validates, and verifies uniqueness of all core prewarm skeletons.
// Returns false with error_out populated if any skeleton fails validation or collides.
bool BuildCanonicalStagePrewarmCatalog(std::vector<StageCanonicalSkeleton> &out,
                                       std::string &error_out);

} // namespace tenzza::jit
