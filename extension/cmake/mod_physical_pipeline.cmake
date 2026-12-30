# SPDX-License-Identifier: Apache-2.0
# Phase 2 Slices S-4B2 + S-4C2 + S-4F1: Modular 4-subdir planner (admission,
# translators, expr_compiler, pipeline_builder) + Strangler Fig pipeline executor,
# AQE runtime, and unified push-based operators (scan, agg, join, window/sort/setop).

list(
  APPEND
  EXTENSION_SOURCES
  src/abi/fragment_cpu_bridge.cpp
  src/planner/admission/gpu_admission.cpp
  src/planner/translators/operator_translators.cpp
  src/planner/expr_compiler/expr_compiler.cpp
  src/planner/pipeline_builder/pipeline_builder.cpp
  src/executor/aqe_runtime.cpp
  src/executor/operators/scan_source.cpp
  src/executor/operators/agg_sink.cpp
  src/executor/operators/join_sink_probe.cpp
  src/executor/operators/window_sort_setop_sink.cpp
  src/executor/pipeline_executor.cpp)
