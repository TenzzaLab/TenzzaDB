# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for GPU HLL (APPROX_COUNT_DISTINCT), PRODUCT, ENTROPY,
# create_sort_key ordered ARG_MIN/ARG_MAX, ordered MODE, and non-DOUBLE multi-point
# QUANTILE_CONT execution (`ops_agg_hll_ext.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_agg_hll_ext.cpp)
