// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "tqex_filter_graph_c_api.h"

namespace duckdb {
namespace tqex {

class NativeAggregateBackend;

// Serialized by its owner. A separate resident-ledger lease must outlive this
// program and charge ReservedBytes(), including literal/source aliases and the
// complete private graph pool. No predicate result is reused between calls.
class NativeNumericFilterGraphProgram {
public:
    NativeNumericFilterGraphProgram(
        shared_ptr<NativeAggregateBackend> backend, tqex_filter_graph_state *state,
        decltype(&tqex_filter_graph_replay) replay,
        decltype(&tqex_filter_graph_get_metrics) metrics,
        decltype(&tqex_filter_graph_destroy) destroy,
        const tqex_filter_graph_metrics &initial_metrics, int64_t budget);
    ~NativeNumericFilterGraphProgram();
    NativeNumericFilterGraphProgram(const NativeNumericFilterGraphProgram &) = delete;
    NativeNumericFilterGraphProgram &operator=(const NativeNumericFilterGraphProgram &) = delete;

    int64_t ReservedBytes() const;
    int64_t BuildEstimatedBytes() const;

private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_filter_graph_state *state;
    decltype(&tqex_filter_graph_replay) replay;
    decltype(&tqex_filter_graph_get_metrics) metrics;
    decltype(&tqex_filter_graph_destroy) destroy;
    tqex_filter_graph_metrics initial_metrics;
    int64_t budget;
};

} // namespace tqex
} // namespace duckdb
