// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "duckdb/common/shared_ptr.hpp"
#include "tqex_row_topn_pipeline_c_api.h"

namespace duckdb {
namespace tqex {
class NativeAggregateBackend;

// Prepared immutable inputs, not cached query results. Caller serializes use
// and owns a ledger lease of ReservedBytes(), including the private Graph pool.
// STRING decoding requires a separate pinned decoder matching PayloadDomain().
class NativeRowTopNPipelineProgram {
public:
    NativeRowTopNPipelineProgram(
        shared_ptr<NativeAggregateBackend>, tqex_row_topn_pipeline_state *,
        decltype(&tqex_row_topn_pipeline_replay),
        decltype(&tqex_row_topn_pipeline_export),
        decltype(&tqex_row_topn_pipeline_get_metrics),
        decltype(&tqex_row_topn_pipeline_destroy),
        const tqex_row_topn_pipeline_spec &, uint64_t,
        const tqex_row_topn_pipeline_metrics &, const tqex_dictionary_domain &);
    ~NativeRowTopNPipelineProgram();
    NativeRowTopNPipelineProgram(const NativeRowTopNPipelineProgram &) = delete;
    NativeRowTopNPipelineProgram &operator=(const NativeRowTopNPipelineProgram &) = delete;

    int64_t ReservedBytes() const;
    const tqex_row_topn_pipeline_spec &Spec() const;
    const tqex_dictionary_domain &PayloadDomain() const;

private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_row_topn_pipeline_state *state;
    decltype(&tqex_row_topn_pipeline_replay) replay;
    decltype(&tqex_row_topn_pipeline_export) export_rows;
    decltype(&tqex_row_topn_pipeline_get_metrics) metrics;
    decltype(&tqex_row_topn_pipeline_destroy) destroy;
    tqex_row_topn_pipeline_spec spec;
    uint64_t snapshot_id;
    tqex_row_topn_pipeline_metrics admission;
    tqex_dictionary_domain payload_domain;
};
} // namespace tqex
} // namespace duckdb
