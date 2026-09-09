// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_exact_code_domain_c_api.h"
#include "tqex_batch_c_api.h"
#include <ATen/ATen.h>

// Validates complete source tensor/storage identities and immutable dictionary
// scope. No synchronization or data-dependent validation is needed. A mismatch
// throws EXACT_CODE_DOMAIN_SOURCE_MISMATCH. Returned codes remain handle-owned.
const at::Tensor &TqexExactCodeDomainTensor(
    const tqex_exact_code_domain *domain, const tqex_batch_state *batch,
    int32_t source_slot, int64_t &cardinality);
