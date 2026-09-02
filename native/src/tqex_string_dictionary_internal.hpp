// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <string>

struct tqex_string_dictionary_state;

struct TqexStringDictionaryPredicateLutResult {
    at::Tensor values;
    bool cache_hit = false;
};

using TqexStringDictionaryPredicateLutBuilder =
    std::function<at::Tensor(const at::Tensor &, const at::Tensor &)>;

// Returns an undefined tensor when the finalized dictionary/domain is not
// applicable or the bounded cache rejects admission. The builder runs at most
// once for a given admitted key and publication is atomic with respect to all
// other callers on the same dictionary state.
TqexStringDictionaryPredicateLutResult
TqexStringDictionaryAcquirePredicateLut(
    tqex_string_dictionary_state *state,
    const TqexDictionaryDomain &expected_domain,
    const at::Device &expected_device, const std::string &cache_key,
    int64_t max_cache_payload_bytes,
    const TqexStringDictionaryPredicateLutBuilder &builder);
