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

struct TqexStringDictionaryTransformLutResult {
    at::Tensor values;
    bool cache_hit = false;
    // Maximum transform code plus one, computed once when the immutable LUT
    // is built. Zero means the LUT has no categories. Recomputing this from
    // the device tensor on every morsel forces a blocking device read, so the
    // value travels with the cache entry instead.
    int64_t derived_cardinality = 0;
};

struct TqexStringDictionaryCategorySnapshot {
    at::Tensor offsets;
    at::Tensor bytes;
};

using TqexStringDictionaryPredicateLutBuilder =
    std::function<at::Tensor(const at::Tensor &, const at::Tensor &)>;

using TqexStringDictionaryTransformLutBuilder =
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

// Acquires one immutable category-level transform tensor. The cache is owned
// by the authoritative dictionary so all morsels sharing its domain reuse the
// same category work. The builder must return a contiguous one-dimensional
// tensor with one value per category and the requested scalar type.
TqexStringDictionaryTransformLutResult
TqexStringDictionaryAcquireTransformLut(
    tqex_string_dictionary_state *state,
    const TqexDictionaryDomain &expected_domain,
    const at::Device &expected_device, const std::string &cache_key,
    at::ScalarType expected_scalar_type, int64_t value_width_bytes,
    int64_t max_cache_payload_bytes,
    const TqexStringDictionaryTransformLutBuilder &builder);

// Returns shallow aliases of a finalized dictionary's immutable exact-lex
// category TCR. This is a native-only preparation boundary: callers must keep
// the dictionary alive until every result retaining the aliases is destroyed.
// False means state/device/domain mismatch; no tensor payload is copied.
bool TqexStringDictionarySnapshotCategories(
    const tqex_string_dictionary_state *state,
    const TqexDictionaryDomain &expected_domain,
    const at::Device &expected_device,
    TqexStringDictionaryCategorySnapshot *snapshot);
