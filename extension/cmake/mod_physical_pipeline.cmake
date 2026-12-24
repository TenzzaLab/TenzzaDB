# SPDX-License-Identifier: Apache-2.0
# Phase 2 Slice S-4B2: Modular 4-subdir planner (admission, translators,
# expr_compiler, pipeline_builder) + Strangler Fig pipeline executor & AQE runtime.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/admission/gpu_admission.cpp
  src/planner/translators/operator_translators.cpp
  src/planner/expr_compiler/expr_compiler.cpp
  src/planner/pipeline_builder/pipeline_builder.cpp
  src/executor/aqe_runtime.cpp
  src/executor/pipeline_executor.cpp)
