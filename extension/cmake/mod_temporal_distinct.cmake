# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for extended temporal lowering/evaluation, general DISTINCT
# aggregate deduplication, and whole-partition window DISTINCT aggregates (strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/expr_temporal_lowerer.cpp
  src/executor/temporal_eval_extended.cpp
  src/executor/ops_agg_distinct_ext.cpp
  src/executor/ops_window_distinct.cpp)
