# SPDX-License-Identifier: Apache-2.0
# Unified GPU Pipeline Fusion Boundary Planner & Rollup Aggregate Subsumption Pass.
list(
  APPEND
  EXTENSION_SOURCES
  src/planner/gpu_fusion_boundary_planner.cpp
  src/planner/dag_cse_rollup.cpp)
