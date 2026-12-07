// SPDX-License-Identifier: Apache-2.0
// Temporary Batch-2 compilation shim isolating the 8 Batch-2 legacy .inc files
// from physical_tqex_execution.cpp until decomposed into standalone .cpp TUs.
#include "runtime/exec_shared_types.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"
#include "tqex_compact_case_key.hpp"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/function/scalar/string_common.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/column_data.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130
#define TQEX_INSTANTIATE_FIXED_SEG_READER(T)                                                     \
    template bool ReadPersistentFixedSegment<T>(ColumnSegment *, uint64_t,                       \
                                                const BaseStatistics *, ColumnScanState &,       \
                                                SegmentPinOwner &,                               \
                                                tqex_gpu_store::TqexFixedCompSegInput &);        \
    template bool ReadPersistentFixedRowGroupSegments<T>(RowGroup *, idx_t, ColumnScanState &,   \
                                                         uint64_t, FixedCompSegmentBatch &);     \
    template bool ReadPersistentFixedColumnSegments<T>(ClientContext &, DuckTableEntry &,        \
                                                       StorageIndex, FixedCompSegmentBatch &)

TQEX_INSTANTIATE_FIXED_SEG_READER(int8_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int16_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int32_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int64_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint8_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint16_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint32_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint64_t);
#undef TQEX_INSTANTIATE_FIXED_SEG_READER
#endif // TQEX_PACKED_VARCHAR_130

uintptr_t TqexSegmentReaderPrunerCompileCheck() {
    uintptr_t acc = 0u;
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::EvalPredOnStats);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::EvalTableFilterOnStats);
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(RowGroupCollection &, const std::vector<RgFilterPred> &,
                             RowGroupPruneResult &)>(&RowGroupPruner::PruneRowGroups));
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(ClientContext &, DuckTableEntry &, const std::vector<RgFilterPred> &,
                             RowGroupCollectionView &, RowGroupPruneResult &)>(
            &RowGroupPruner::PruneRowGroups));
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::PruneRowGroupsFromTableFilters);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::OrderRowGroupsForTopK);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::CanTerminateTopKBeforeRowGroup);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::ComputeTableZoneMapSummary);
#ifdef TQEX_PACKED_VARCHAR_130
    acc ^= reinterpret_cast<uintptr_t>(&ReadValiditySegmentView);
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(RowGroup *, idx_t, const LogicalType &, ColumnScanState &, uint64_t,
                             FixedCompSegmentBatch &)>(&ReadPersistentFixedRowGroupSegments));
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(ClientContext &, DuckTableEntry &, StorageIndex, const LogicalType &,
                             FixedCompSegmentBatch &)>(&ReadPersistentFixedColumnSegments));
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentFixedRowGroupByIdx);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharSegment);
    acc ^= reinterpret_cast<uintptr_t>(&MaterializeUncompressedOverflowVarcharSegmentFlat);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharRowGroupSegments);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharColumnSegments);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharRowGroupByIdx);
#endif
    return acc;
}

namespace batch2_shim {

using TqexExecutionSourceState = duckdb::tqex::TqexExecutionSourceStateShared;
inline Value GroupedKeyValue(const LogicalType &type, int64_t group_id) {
    return duckdb::tqex::GroupedKeyValue(type, group_id);
}

// Thin adapter bridging streamed_text_min_scan.inc to ExecSmallTextWindowEligible/ExecFinishSmallTextMatches.
class NativeGroupedScanMorsel {
public:
    NativeGroupedScanMorsel(const NativePlan &plan_p, TqexExecutionSourceState & /*state_p*/)
        : plan_(plan_p), key_idx_(0), text_idx_(0) {}

    static bool SmallTextWindowEligible(const NativePlan &plan,
                                        const TqexExecutionSourceState &state) {
        return ExecSmallTextWindowEligible(plan, state);
    }

    void AppendSmallTextMatch(idx_t key, idx_t text, const Value &group, const Value &val) {
        key_idx_ = key;
        text_idx_ = text;
        if (matches_.empty()) {
            matches_.resize(1);
        }
        matches_[0].emplace_back(group, val);
    }

    bool FinishSmallTextWindow(TqexExecutionSourceState &state, DataChunk &out) {
        return ExecFinishSmallTextMatches(plan_, state, key_idx_, text_idx_, matches_, out);
    }

private:
    const NativePlan &plan_;
    idx_t key_idx_;
    idx_t text_idx_;
    vector<vector<std::pair<Value, Value>>> matches_;
};

#include "tqex/execution/compact_count_scan.inc"
#include "tqex/execution/streamed_text_min_scan.inc"
#include "tqex/execution/fused_length_avg_scan.inc"

} // namespace batch2_shim

namespace {
void CopyLayoutFromShim(const batch2_shim::CompactKeyLayout &src, CompactKeyLayout &dst) {
    dst.text = src.text;
    dst.number = src.number;
    dst.minute = src.minute;
    dst.timestamp_slot = src.timestamp_slot;
    dst.text_request = src.text_request;
    dst.case_key = src.case_key;
    dst.distinct_slot = src.distinct_slot;
    dst.numbers = src.numbers;
    dst.filtered_text = src.filtered_text;
    dst.require_fast_text = src.require_fast_text;
}
void CopyLayoutToShim(const CompactKeyLayout &src, batch2_shim::CompactKeyLayout &dst) {
    dst.text = src.text;
    dst.number = src.number;
    dst.minute = src.minute;
    dst.timestamp_slot = src.timestamp_slot;
    dst.text_request = src.text_request;
    dst.case_key = src.case_key;
    dst.distinct_slot = src.distinct_slot;
    dst.numbers = src.numbers;
    dst.filtered_text = src.filtered_text;
    dst.require_fast_text = src.require_fast_text;
}
} // namespace

bool CanPreferOwnedTextCount(const NativePlan &plan) {
    return batch2_shim::CanPreferOwnedTextCount(plan);
}
bool CompactCountAdmitted(const NativePlan &plan, const TqexExecutionSourceStateShared &state,
                          CompactKeyLayout &layout) {
    batch2_shim::CompactKeyLayout tmp;
    CopyLayoutToShim(layout, tmp);
    if (!batch2_shim::CompactCountAdmitted(plan, state, tmp)) {
        return false;
    }
    CopyLayoutFromShim(tmp, layout);
    return true;
}
bool RunCompactCount(ExecutionContext &ctx, const NativePlan &p, DataChunk &output,
                     const CompactKeyLayout &layout) {
    batch2_shim::CompactKeyLayout tmp;
    CopyLayoutToShim(layout, tmp);
    return batch2_shim::RunCompactCount(ctx, p, output, tmp);
}
bool TryStreamedTextMinScan(ExecutionContext &ctx, const NativePlan &plan,
                            TqexExecutionSourceStateShared &state, DataChunk &output) {
    return batch2_shim::TryStreamedTextMinScan(ctx, plan, state, output);
}
bool TryFusedLengths(ExecutionContext &ctx, const NativePlan &p,
                     TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch2_shim::TryFusedLengths(ctx, p, state, out);
}

} // namespace tqex
} // namespace duckdb
