// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_numeric_order_rank_c_api.h"

#include <ATen/ATen.h>

// Validates the complete immutable source identity using the same proof as
// matches_batch. A mismatch throws NUMERIC_RANK_SOURCE_MISMATCH. The returned
// reference is owned by rank and must not be mutated or outlive that handle.
const at::Tensor &TqexNumericOrderRankTensor(
    const tqex_numeric_order_rank *rank, const tqex_batch_state *batch,
    int32_t source_slot, int64_t &cardinality);
