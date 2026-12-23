# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for GPU POSITIONAL JOIN, LIMIT PERCENT, ASOF residual
# predicate filtering, statistical/regression/top-k aggregates, ordered ARG_MIN/MAX,
# descending multi-quantile, and MODE(INTERVAL) (`ops_agg_stats_regr.cpp`,
# `ops_relational_ext.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_agg_stats_regr.cpp
  src/executor/ops_relational_ext.cpp)
