#pragma once

#include "tqex_batch_c_api.h"

#include <ATen/ATen.h>

#include <vector>
#include <utility>

struct TqexBatchColumn {
    int32_t scalar_type = 0;
    at::Tensor values;
    at::Tensor validity;
    at::Tensor offsets;
    at::Tensor bytes;
    at::Tensor dictionary_codes;
};

struct tqex_batch_state {
    tqex_batch_state(int64_t row_count_p, int32_t device_index_p, at::Device device_p)
        : row_count(row_count_p), device_index(device_index_p), device(std::move(device_p)) {
    }

    int64_t row_count;
    int32_t device_index;
    at::Device device;
    std::vector<TqexBatchColumn> columns;
    at::Tensor selection;
};
