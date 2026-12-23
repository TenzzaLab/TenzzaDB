// SPDX-License-Identifier: Apache-2.0
// Internal GPU statistical & regression aggregate executors (SKEWNESS, KURTOSIS,
// KURTOSIS_POP, MAD, REGR_COUNT/AVGX/AVGY/SXX/SYY/SXY/SLOPE/INTERCEPT/R2) and shared
// grouped-by-dense-GID GPU helpers (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_sort_api.h"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

inline void InitRelExprInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0,
                             uint8_t s1, uint8_t dtype, int64_t imm_i64 = 0LL, uint8_t flags = 0u,
                             uint8_t s2 = 0u) {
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

inline uint32_t EncodeRelSortFlags(bool desc, bool nulls_first) {
    uint32_t f = desc ? static_cast<uint32_t>(TENZZA_ORDER_DESC)
                      : static_cast<uint32_t>(TENZZA_ORDER_ASC);
    f |= nulls_first ? static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST)
                     : static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
    return f;
}

DeviceTable MakeEmptyRelSchemaTable(const vector<LogicalType> &types,
                                    const vector<ColumnBinding> &bindings, int32_t device_id);
DeviceColumn MakeArangeI32ColRel(ExecRuntimeState &state, uint64_t n, int64_t start = 0LL);
void CompactColumnsByMaskRel(ExecRuntimeState &state, const DeviceColumn &bool_mask,
                             std::vector<DeviceColumn *> &cols, uint64_t &row_count_inout);
void CompactColumnsByNotNullRel(ExecRuntimeState &state, DeviceColumn &check_col,
                                std::vector<DeviceColumn *> &cols, uint64_t &row_count_inout);
std::vector<DeviceColumn> RunBatchedScalarAggsByDenseGidRel(
    ExecRuntimeState &state, const DeviceColumn &dense_gid, uint64_t total_groups,
    bool is_ungrouped, const std::vector<const DeviceColumn *> &val_cols,
    const std::vector<const DeviceColumn *> &ord_cols_or_null,
    const std::vector<TenzzaAggOpKind> &agg_ops, const std::vector<TenzzaAggExtSpec> &ext_specs_in,
    const std::vector<LogicalType> &out_types, const std::vector<TenzzaDType> &out_dtypes,
    const std::vector<bool> &zero_fill_flags);

DeviceColumn RunSkewOrKurtosisOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const DeviceColumn &dense_gid, uint64_t total_groups,
                                    bool is_ungrouped, const BoundAggregateExpression &ba,
                                    const std::string &lname);
DeviceColumn RunMadOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                         const DeviceColumn &dense_gid, uint64_t total_groups, bool is_ungrouped,
                         const BoundAggregateExpression &ba);
DeviceColumn RunRegressionAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const DeviceColumn &dense_gid, uint64_t total_groups,
                                   bool is_ungrouped, const BoundAggregateExpression &ba,
                                   const std::string &lname);

} // namespace tenzza
} // namespace duckdb
