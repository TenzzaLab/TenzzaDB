// SPDX-License-Identifier: Apache-2.0
// Lock-free GPU Hash SetOp fast path for UNION (DISTINCT), INTERSECT [ALL], and
// EXCEPT [ALL] across flat columns (integers, bool, float/double, I128, VARCHAR,
// arbitrary column width) with SQL IS NOT DISTINCT FROM (NULL == NULL) semantics.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_setop_api.h"

#include <cstdint>

namespace tenzza::setop::hash {

// Attempts to evaluate UNION (DISTINCT), INTERSECT [ALL], or EXCEPT [ALL] on flat
// columns via lock-free open-addressed GPU hash tables without MergeSortPairs.
//
// Returns true iff this fast path handled the set operation completely (setting
// *status_out to TENZZA_SETOP_OK or a terminal ABI error such as
// TENZZA_SETOP_ERR_BUFFER_TOO_SMALL / TENZZA_SETOP_ERR_INVALID_ARG).
// Returns false without mutating caller output buffers to fall back cleanly to
// the universal DeviceMergeSort path.
bool TryExecuteHashSetOp(const TenzzaColumnView *lhs_cols, uint64_t lhs_n,
                         const TenzzaColumnView *rhs_cols, uint64_t rhs_n,
                         uint32_t num_cols, int32_t setop_kind,
                         TenzzaSetOpResult *result_inout, int32_t device_id,
                         int32_t *status_out);

} // namespace tenzza::setop::hash
