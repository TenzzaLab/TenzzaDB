// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_filter_graph_c_api.h"
#include <ATen/ATen.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct TqexFilterGraphAdmissionMiss : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The owner is a shallow clone of compiled tensors, never borrowed host
// scalar/in-list buffers. Their lifetime exceeds every graph replay.
struct TqexFilterGraphCompiled {
    std::shared_ptr<const tqex_filter_state> owner;
    std::string semantic_key;
    at::Device device = at::Device(at::kCPU);
    int64_t clause_count = 0;
    int64_t in_value_count = 0;
    int64_t literal_storage_bytes = 0;
};
TqexFilterGraphCompiled TqexCloneFilterForGraph(const tqex_filter_state *);
bool TqexFilterGraphMatchesProgram(const TqexFilterGraphCompiled &, const tqex_filter_state *);
at::Tensor TqexEvaluateFilterForGraph(const TqexFilterGraphCompiled &,
    const std::vector<at::Tensor> &values, const std::vector<at::Tensor> &validity);
