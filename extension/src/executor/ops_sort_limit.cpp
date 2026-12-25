// SPDX-License-Identifier: Apache-2.0
// Thin link-safe cross-TU Sort/TopN/Limit/Distinct forwarders into
// `GpuSortTopNSink`, `GpuLimitOp`, and `GpuDistinctSink` (Slice S-4F1).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07/SC-08 hits.

#include "executor/operators/window_sort_setop_sink.hpp"

namespace duckdb {
namespace tenzza {

namespace ops_detail {

DeviceTable ExecuteSortOrTopNOnTable(ExecRuntimeState &state, const ExecNode &node,
                                     DeviceTable input) {
    return GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, node, std::move(input));
}

} // namespace ops_detail

DeviceTable ExecuteSortOrTopNNode(ExecRuntimeState &state, const ExecNode &node) {
    return GpuSortTopNSink::ExecuteSortOrTopN(state, node, nullptr);
}

DeviceTable ExecuteLimitNode(ExecRuntimeState &state, const ExecNode &node) {
    return GpuLimitOp::ExecuteLimit(state, node, nullptr);
}

DeviceTable ExecuteDistinctNode(ExecRuntimeState &state, const ExecNode &node) {
    return GpuDistinctSink::ExecuteDistinct(state, node, nullptr);
}

DeviceTable ExecuteSortOrTopNNodeOnTable(ExecRuntimeState &state, const ExecNode &node,
                                         DeviceTable input) {
    return GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, node, std::move(input));
}

} // namespace tenzza
} // namespace duckdb
