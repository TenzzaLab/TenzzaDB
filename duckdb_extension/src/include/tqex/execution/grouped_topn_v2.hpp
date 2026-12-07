// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "tqex_grouped_topn_v2_c_api.h"

namespace duckdb {
namespace tqex {

class NativeAggregateBackend;

// Caller serializes operations and owns the matching resident-ledger lease.
// Retained bytes already include any private graph pool reported by the ABI.
class NativeGroupedTopNV2Program {
public:
    NativeGroupedTopNV2Program(
        shared_ptr<NativeAggregateBackend> backend, tqex_grouped_topn_v2_state *state,
        decltype(&tqex_grouped_topn_v2_replay) replay,
        decltype(&tqex_grouped_topn_v2_export) export_rows,
        decltype(&tqex_grouped_topn_v2_get_metrics) metrics,
        decltype(&tqex_grouped_topn_v2_destroy) destroy,
        const tqex_grouped_topn_v2_spec &spec, uint64_t snapshot_id,
        bool use_graph, int64_t reserved_bytes);
    ~NativeGroupedTopNV2Program();
    NativeGroupedTopNV2Program(const NativeGroupedTopNV2Program &) = delete;
    NativeGroupedTopNV2Program &operator=(const NativeGroupedTopNV2Program &) = delete;

    int64_t ReservedBytes() const;
    const tqex_grouped_topn_v2_spec &Spec() const;

private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_grouped_topn_v2_state *state;
    decltype(&tqex_grouped_topn_v2_replay) replay;
    decltype(&tqex_grouped_topn_v2_export) export_rows;
    decltype(&tqex_grouped_topn_v2_get_metrics) metrics;
    decltype(&tqex_grouped_topn_v2_destroy) destroy;
    tqex_grouped_topn_v2_spec spec;
    uint64_t snapshot_id;
    bool use_graph;
    int64_t reserved_bytes;
};

} // namespace tqex
} // namespace duckdb
