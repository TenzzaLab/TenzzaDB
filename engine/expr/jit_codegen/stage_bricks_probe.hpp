// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 ProbeBrick for Modular StageIR JIT (OP3 inline-key HT, direct-bucket,
// VarcharDictPreprobeDesc LUT, chained 1..6 dims, SEMI/ANTI/MARK/INNER/LEFT, bounded 1:N, COALESCE).
#pragma once

#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tenzza::jit {

// Binary-compatible 16B hash slot matching tenzza::join::codec::JoinHashSlot16.
struct alignas(16) StageHashSlot16 {
    uint64_t key_or_hash = 0ULL;
    uint32_t row_id = 0xFFFFFFFFu;
    uint32_t next = 0xFFFFFFFFu;
};
static_assert(sizeof(StageHashSlot16) == 16u && alignof(StageHashSlot16) == 16u, "StageHashSlot16 ABI");

// Device-copyable 80B probe HT descriptor matching StageProbeHT in cuda_hip_dialect.cpp bit-for-bit.
struct StageDeviceHashTableView {
    const StageHashSlot16 *d_slots = nullptr;
    const uint32_t *d_dup_next = nullptr;
    const uint64_t *d_dup_key = nullptr;
    uint64_t ht_mask = 0ULL;
    uint64_t build_rows = 0ULL;
    const uint32_t *d_dict_remap = nullptr;
    const uint32_t *d_build_has_null = nullptr;
    int64_t min_key = 0LL;
    uint32_t dict_remap_len = 0u;
    uint32_t max_chain_inline = 16u;
    uint8_t dir_bkt = 0u; // 0=OP3 open-addr, 1=zero-hash direct-bucket, 2=OP3 hashed direct-bucket
    uint8_t inline_key_mode = 0u; // 1=<=32b tagged key, 2=64b inline key + zero side-slot
    uint8_t build_has_null = 0u;
    uint8_t key_is_signed = 0u;
    uint32_t _pad = 0u;
};
static_assert(sizeof(StageDeviceHashTableView) == 80u, "StageDeviceHashTableView ABI");

void EmitCudaHipProbeDeviceHelpers(std::string &out);

using StageProbeBodyFn = std::function<bool(BrickEmitContext &, const std::string &,
                                            const std::string &, std::string &, std::string &)>;

class ProbeBrick {
public:
    static void EmitHelpersIfNeeded(BrickEmitContext &ctx, std::string &helpers_out);
    static void AppendKernelParamIfNeeded(const BrickEmitContext &ctx, std::vector<std::string> &params_out);
    static bool EmitFiltersAndProbes(BrickEmitContext &ctx, bool has_in_filt, bool allow_multi_match,
                                     const std::string &active_var, const std::string &indent,
                                     std::string &out, std::string &error_out,
                                     const StageProbeBodyFn &emit_sink_body);
};

} // namespace tenzza::jit
