// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Selection-mask changes: MITNAR-1.0, TenzzaLab 2026. Original terms retained.
// Native struct construction changes are licensed under MITNAR-1.0. Original terms are preserved.
// Deterministic single-pass O(N) planner pre-compiler that lowers every Expression
// inside an ExecNode tree into a complete `PhysicalExprPlan` (`CompiledExprNode` DAG)
// so executor/ can dispatch strictly via exhaustive `switch (node.kind)` with zero
// runtime AST probing or regex compilation (SC-05 < 300 us, SC-08, SC-12).
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.
#pragma once

#include "plan/exec_ir.hpp"
#include "plan/expr_exec_plan.hpp"

#include "duckdb/planner/expression.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace duckdb {
namespace tenzza {

// Bitmask flags stamped onto `CompiledExprNode::flags` during planner pre-compilation.
namespace expr_plan_flags {

static const uint32_t kNone = 0u;
static const uint32_t kTryCast = (1u << 0);
static const uint32_t kCastInvolvesTimeTz = (1u << 1);
static const uint32_t kCastInvolvesInterval = (1u << 2);
static const uint32_t kCastInvolvesHugeInt = (1u << 3);
static const uint32_t kCastInvolvesUHugeInt = (1u << 4);
static const uint32_t kCastTargetVarchar = (1u << 5);
static const uint32_t kCastSourceVarchar = (1u << 6);
static const uint32_t kCastInvolvesNested = (1u << 7);
static const uint32_t kCaseLiteralStringEnum = (1u << 8);
static const uint32_t kVmUsesInt128 = (1u << 9);
static const uint32_t kVmUsesUHugeInt = (1u << 10);
static const uint32_t kVmCheckedOverflow = (1u << 11);
static const uint32_t kDynSpecPostKey = (1u << 12);
static const uint32_t kDynSpecDirectString = (1u << 13);
static const uint32_t kRegexNegated = (1u << 14);
static const uint32_t kRegexCaseInsensitive = (1u << 15);
static const uint32_t kRegexHasNonAscii = (1u << 16);
static const uint32_t kOpIsNull = (1u << 17);
static const uint32_t kOpIsNotNull = (1u << 18);
static const uint32_t kOpNot = (1u << 19);
static const uint32_t kOpNotIn = (1u << 20);
static const uint32_t kConjunctionOr = (1u << 21);
static const uint32_t kMd5HalfBitMacro = (1u << 22);
static const uint32_t kSplitPartCoalesceMacro = (1u << 23);
static const uint32_t kListVarcharFusion = (1u << 24);
static const uint32_t kHasConstArg = (1u << 25);
static const uint32_t kAggOrWindowContainer = (1u << 26);
static const uint32_t kSimConstCutoff = (1u << 27);
static const uint32_t kSimHasNullConst = (1u << 28);
static const uint32_t kStructConstructor = (1u << 29);
static const uint32_t kNeedsActiveRows = (1u << 30);
static const uint32_t kPredicateReorderSafe = (1u << 31);

} // namespace expr_plan_flags

// Deterministically compiles a single DuckDB `Expression` subtree into a `CompiledExprNode`
// tree in a single O(N) pass with zero regex compilation.
// Never leaves `kind == ExprOpDispatchKind::Unset` for any expression admitted by
// `plan/gpu_capability_contract.hpp`.
std::shared_ptr<CompiledExprNode> CompilePhysicalExprNode(const Expression &expr,
                                                          std::string *error_out = nullptr);

// Compiles all root expressions on a single `ExecNode` (expressions, groups, join conditions,
// join predicate, orders, duplicate_eliminated_columns, expression_rows, and expression
// table_filters) in deterministic order and attaches `node.phys_plan.expr_plan`.
// Returns true iff every compiled node has `kind != ExprOpDispatchKind::Unset`.
// On failure, stamps `node.phys_plan.owner_component = OwnerComponent::PlannerLower` and
// prefixes `*error_out` with `[OWNER:PLANNER_LOWER]`.
bool CompilePhysicalExprPlanForNode(ExecNode &node, std::string *error_out = nullptr);

// Walks the entire `ExecNode` tree in a single O(N) post-order pass and stamps
// `phys_plan.expr_plan` on every `ExecNode`.
bool CompilePhysicalExprPlansForTree(ExecNode &root, std::string *error_out = nullptr);

// Indexed root lookup for O(1) access when caller knows the root slot index.
const CompiledExprNode *GetCompiledExprAt(const PhysicalExprPlan &plan, size_t root_index);

// Looks up a compiled node matching `expr` inside `plan` (root slots first, then DFS
// over child subtrees when evaluating nested subexpressions).
const CompiledExprNode *FindCompiledExpr(const PhysicalExprPlan &plan, const Expression *expr);

// Convenience wrapper querying `node.phys_plan.expr_plan`.
const CompiledExprNode *FindCompiledExprInNode(const ExecNode &node, const Expression *expr);

// Returns true iff `node` or any descendant has `kind == ExprOpDispatchKind::Unset`.
bool CompiledExprTreeHasUnset(const CompiledExprNode &node);

// Verifies that `plan.compiled == true` and zero nodes in `plan.root_exprs` have `Unset`.
bool VerifyPhysicalExprPlanComplete(const PhysicalExprPlan &plan,
                                    std::string *error_out = nullptr);

// Verifies that every `ExecNode` in `root` has a non-null, complete `phys_plan.expr_plan`.
bool VerifyExecTreePhysicalExprPlans(const ExecNode &root, std::string *error_out = nullptr);

} // namespace tenzza
} // namespace duckdb
