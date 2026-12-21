// SPDX-License-Identifier: Apache-2.0
// L2-resident build-side deduplicated hash-set fast path for pure-equality
// SEMI / ANTI / MARK joins on 1-key or 2-key fixed integer/bool keys.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_join_api.h"
#include "ops/join/join_key_codec.hpp"

#include <cstdint>

namespace tenzza::join::dedup {

// Attempts to evaluate a pure-equality, residual-free SEMI / ANTI / MARK join
// on 1-key or 2-key fixed integer/bool keys via a build-side NDV sample and an
// L2-resident deduplicated open-addressed GPU hash set.
//
// Returns true iff this fast path handled the join completely (setting
// *status_out to TENZZA_JOIN_OK or a terminal ABI status such as
// TENZZA_JOIN_ERR_BUFFER_TOO_SMALL / TENZZA_JOIN_ERR_INVALID_ARG).
// Returns false without modifying caller output buffers to fall back cleanly
// to the standard join path (e.g., high build NDV, overflow, or ineligible plan).
bool TryExecuteSemiDedupHashSet(
    const TenzzaJoinPlanDesc *plan,
    int32_t executed_variant,
    uint64_t build_rows,
    uint64_t probe_rows,
    uint64_t max_cap,
    const tenzza::join::codec::JoinKeyColumnDevice *h_bkeys,
    const tenzza::join::codec::JoinKeyColumnDevice *h_pkeys,
    uint32_t num_keys,
    const uint64_t *d_probe_fmask,
    bool bitmask_out,
    TenzzaJoinResultDesc *result_inout,
    int32_t device_id,
    int32_t *status_out);

} // namespace tenzza::join::dedup
