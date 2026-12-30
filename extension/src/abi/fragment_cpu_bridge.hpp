// SPDX-License-Identifier: Apache-2.0
// Pure DuckDB CPU streaming stage fallback and fragment label helpers extracted
// from physical_gpu_fragment.cpp.
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12).
#pragma once

#include "plan/pipeline_ir.hpp"
#include "planner/fragment_ir.hpp"
#include "storage/compressed_storage_source.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"

namespace duckdb {

class ClientContext;
class ColumnBindingResolver;
class ExecutionContext;

namespace tenzza {
namespace fragment_cpu_bridge {

bool IsTruthyEnvValue(const char *raw);

const char *OwnershipModeLabel(const shared_ptr<FragmentPlan> &plan, idx_t phys_children);

const char *BackendLabel(const shared_ptr<FragmentPlan> &plan);

StorageBackendKind PlanStorageBackend(const shared_ptr<FragmentPlan> &plan,
                                      const shared_ptr<const FragmentLeafSourceSpec> &ls);

void CopyCollection(const ColumnDataCollection &src, ColumnDataCollection &dst);

void ExecuteStreamingStages(ClientContext &ctx, const ColumnDataCollection &in,
                            const vector<FragmentStreamingStage> &stages,
                            ColumnDataCollection &final_out);

void ScanLeafSourceIntoCollection(ExecutionContext &exec_ctx, const FragmentLeafSourceSpec &ls,
                                  ColumnDataCollection &out);

void ResolveStageExpressions(ColumnBindingResolver &res, FragmentStreamingStage &st);

} // namespace fragment_cpu_bridge
} // namespace tenzza
} // namespace duckdb
