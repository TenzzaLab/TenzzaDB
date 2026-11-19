// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

constexpr int kCountTopNBlock = 256;
constexpr int kCountTopNMaxWindow = 32;

const char *TqexRocmCountTopNPass(const int64_t *counts, const int64_t *input_ids,
                                 int64_t length, int blocks, int keep, bool descending,
                                 int64_t *output_ids, void *stream);
