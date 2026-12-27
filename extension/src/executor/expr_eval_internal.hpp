// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Shared conditional selection: MITNAR-1.0, TenzzaLab 2026.
// Shared internal declarations between expr_eval_vm.cpp, expr_eval_recursive.cpp,
// and expr_eval_conjunction.cpp. Strict -std=c++11; zero Try* declarations.
#pragma once

#include "executor/expr_eval.hpp"
#include "executor/expr_eval_ext.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace expr_eval_detail {

// Extended S1/S2 string op codes matching engine/include/tenzza_string_api.h (18..23).
static const int32_t kStrOpLowerAscii = 18;
static const int32_t kStrOpUpperAscii = 19;
static const int32_t kStrOpTrimWs = 20;
static const int32_t kStrOpLtrimWs = 21;
static const int32_t kStrOpRtrimWs = 22;
static const int32_t kStrOpStrpos = 23;

const StringExprEngineApiTable &RequireStringExprApi();

void SetInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
              uint8_t rtype, uint8_t flags = 0u, uint8_t aux_u8 = 0u, int64_t imm_i64 = 0LL,
              uint64_t imm_u64 = 0ULL);

bool IsSignedIntOrDecimalType(const LogicalType &t);
bool IsAnyIntOrDecimalType(const LogicalType &t);
bool RequiresRecursiveGpuEval(const Expression &expr);

DeviceColumn EvaluateSelectedBranch(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr,
                                    const DeviceColumn &selected, const LogicalType &target, ExprLoweringSite site,
                                    const CompiledExprNode *compiled_opt = nullptr);

DeviceColumn EvaluateStringOpOnGpu(ExecRuntimeState &state, const LoweredStringOp &op,
                                   const DeviceColumn &src_col);

bool EvalExtendedStringOpOnGpu(ExecRuntimeState &state, int32_t op_code,
                               const DeviceColumn &src_col,
                               const TenzzaLikePatternDesc *pat_ptr,
                               const LogicalType &out_ltype, TenzzaDType out_dtype,
                               DeviceColumn &out_col);

DeviceColumn EvaluateLeafNodeViaDuckDB(ExecRuntimeState &state, const Expression &orig_expr,
                                       const std::vector<const DeviceColumn *> &child_cols,
                                       const std::vector<LogicalType> &child_types,
                                       uint64_t row_count_hint = 0ULL);

DeviceColumn EvalBinaryVmOp(ExecRuntimeState &state, TenzzaExprOp op,
                            const DeviceColumn &lhs, const DeviceColumn &rhs,
                            const LogicalType &out_ltype, TenzzaDType out_dtype,
                            uint8_t flags = 0u, uint8_t aux_u8 = 0u, uint64_t imm_u64 = 0ULL,
                            int64_t imm_i64 = 0LL);

DeviceColumn EvalUnaryVmOp(ExecRuntimeState &state, TenzzaExprOp op,
                           const DeviceColumn &src, const LogicalType &out_ltype,
                           TenzzaDType out_dtype, uint8_t flags = 0u, uint8_t aux_u8 = 0u,
                           uint64_t imm_u64 = 0ULL);

DeviceColumn EvalCaseWhenVmOp(ExecRuntimeState &state, const DeviceColumn &cond_col,
                              const DeviceColumn &then_col, const DeviceColumn &else_col,
                              const LogicalType &out_ltype);

DeviceColumn EvalCaseWhenVarcharLitVmOp(ExecRuntimeState &state,
                                        const DeviceColumn &cond_col,
                                        const DeviceColumn *col_branch_or_null,
                                        bool lit_on_then, bool lit_is_null,
                                        const std::string &lit_str, bool other_is_lit,
                                        bool other_lit_is_null,
                                        const std::string &other_lit_str,
                                        const LogicalType &out_ltype);

DeviceColumn SelectiveGatherStoreRefVarcharForCase(ExecRuntimeState &state,
                                                   const DeviceColumn &src_col,
                                                   const DeviceColumn &cond_col,
                                                   bool invert_cond,
                                                   const DeviceTable &table);

bool ExecuteLoweredProgramOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const LoweredExprProgram &lowered,
                                const LogicalType &out_logical_type, DeviceColumn &out_col);

bool EvalViaExprProgramLowerer(ExecRuntimeState &state, const DeviceTable &input,
                               const Expression &expr, ExprLoweringSite site,
                               DeviceColumn &out_col, bool isolate_errors = false);

bool ExprContainsColumnOrBoundRef(const Expression &expr);
bool ContainsErrorFunction(const Expression &expr);

bool FormatTextOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                     const LogicalType &target, DeviceColumn &out);

void CollectReferencedInputCols(const Expression &expr, const DeviceTable &input,
                                std::vector<uint8_t> &col_needed, bool &all_resolved);

} // namespace expr_eval_detail
} // namespace tenzza
} // namespace duckdb
