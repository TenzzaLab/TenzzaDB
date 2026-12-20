# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for extended aggregate / GROUPING SETS execution
# (`ops_agg_ext.cpp`) and scan-limit early-stop & fused expr
# sort Top-N execution (`ops_scan_limit.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_agg_ext.cpp
  src/executor/ops_scan_limit.cpp)
