// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>

#include <cstddef>
#include <string>

struct tqex_string_state;

inline constexpr size_t kTqexStringPredicateLutMaxKeyBytes = 64u << 10;

const at::Device &TqexStringStateDevice(
    const tqex_string_state *state);
const std::string &TqexStringStatePredicateLutCacheKey(
    const tqex_string_state *state);
at::Tensor TqexEvaluateResidentStringPredicateValues(
    const tqex_string_state *state, const at::Tensor &offsets,
    const at::Tensor &bytes, const at::Tensor &dictionary_codes,
    const at::Tensor &active_mask = at::Tensor());
