# SPDX-License-Identifier: Apache-2.0
# M3.2 GPU Cost Model, Post-DuckDB Optimizer, DAG CTE / Aggregate Subsumption & Plan-Scoped CSE.
list(
  APPEND
  EXTENSION_SOURCES
  src/planner/gpu_cost_model.cpp
  src/planner/gpu_post_optimizer.cpp
  src/planner/dag_cse.cpp
  src/executor/dag_cte_cache.cpp)
