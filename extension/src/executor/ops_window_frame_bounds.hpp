// SPDX-License-Identifier: Apache-2.0
// Window quantile changes are licensed under LicenseRef-MITNAR-1.0.
// Internal GPU window frame-bounds engine for framed/sliding DISTINCT & extended windows
// and calendar-month/year & wide-DECIMAL bounded RANGE windows (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "tenzza_expr_api.h"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

struct SortedWindowFrame {
    uint64_t n;
    DeviceColumn perm_i32;     // d_perm[s] = orig_row
    DeviceColumn inv_perm_i32; // d_inv_perm[orig_row] = s
    DeviceColumn s_pid;        // BIGINT dense partition id in sorted order
    DeviceColumn part_lo;      // I32 [0..N)
    DeviceColumn part_hi;      // I32 (0..N]
    DeviceColumn payload_rows; // rows in the window hash bucket, in window order
    DeviceColumn peer_lo;      // I32
    DeviceColumn peer_hi;      // I32
    DeviceColumn frame_lo;     // I32
    DeviceColumn frame_hi;     // I32
    int num_spans;             // 1, 2, or 3 disjoint spans after EXCLUDE
    DeviceColumn span_lo[3];
    DeviceColumn span_hi[3];
};

inline void InitWindowExprInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0,
                                uint8_t s1, uint8_t dtype, int64_t imm_i64 = 0LL,
                                uint8_t flags = 0u, uint8_t s2 = 0u) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = dtype;
    ins.flags = flags;
    ins.imm_i64 = imm_i64;
}

bool IsRangeOffsetBoundaryWindow(WindowBoundary b);
bool IsCoreDirectWindowAggName(const std::string &lname, size_t nargs,
                               const LogicalType &ret_type);
unique_ptr<BoundAggregateExpression> BuildWindowBoundAggExpr(const BoundWindowExpression &wexpr);
bool ValidateWindowKeysAndFrameSpec(const BoundWindowExpression &wexpr, std::string &fail_out);

DeviceColumn MakeArangeI32ColWin(ExecRuntimeState &state, uint64_t n);
DeviceColumn MakeEmptyColForWinType(const LogicalType &ltype, int32_t device_id);
DeviceColumn RunUnaryI32OpWin(ExecRuntimeState &state, const DeviceColumn &a, uint8_t op,
                              int64_t imm_i64);
DeviceColumn RunBinaryI32OpWin(ExecRuntimeState &state, const DeviceColumn &a,
                               const DeviceColumn &b, uint8_t op);
DeviceColumn RunI32SelectWin(ExecRuntimeState &state, const DeviceColumn &cond_bool,
                             const DeviceColumn &when_true, const DeviceColumn &when_false);
DeviceColumn ComputePaddedExclusivePrefixSumWin(ExecRuntimeState &state, const DeviceColumn &src,
                                                uint64_t *total_u64_out = nullptr);

DeviceColumn ComputeWindowPermutation(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundWindowExpression &wexpr, const DeviceColumn &dense_pid,
                                      std::vector<DeviceColumn> &orig_ords, std::vector<DeviceColumn> &sort_ords);
void ComputeSortedWindowFrameBounds(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundWindowExpression &wexpr,
                                    SortedWindowFrame &out_frame);
DeviceColumn EvalSpanSumFromPrefixWin(ExecRuntimeState &state, const SortedWindowFrame &frame,
                                      const DeviceColumn &psum);
DeviceColumn BuildSortedActiveFlagI64Win(ExecRuntimeState &state, const DeviceTable &input,
                                         const SortedWindowFrame &frame,
                                         const DeviceColumn *s_val_or_null,
                                         const Expression *filter_or_null);

} // namespace tenzza
} // namespace duckdb
