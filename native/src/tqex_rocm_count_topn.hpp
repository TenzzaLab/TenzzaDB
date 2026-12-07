// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

constexpr int kCountTopNBlock = 256;
constexpr int kCountTopNMaxWindow = 32;

struct TqexRowKeyView {
    const void *values;
    const uint8_t *bytes;
    const uint8_t *valid;
    int type; // 0: int32, 1: int64, 2: binary string (int64 offsets)
    bool desc, null_first;
};
const char *TqexRocmRowWindowPass(TqexRowKeyView a, TqexRowKeyView b, int keys,
    const int64_t *ids, int64_t n, int blocks, int keep, int64_t *out, void *stream);

const char *TqexRocmCountTopNPass(const int64_t *counts, const int64_t *input_ids,
                                 int64_t length, int blocks, int keep, bool descending,
                                 int64_t *output_ids, void *stream);
