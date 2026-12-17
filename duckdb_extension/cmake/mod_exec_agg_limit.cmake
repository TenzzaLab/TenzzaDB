# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for extended aggregate / GROUPING SETS execution
# (`tcr_fragment_ops_agg_ext.cpp`) and F11/F12 scan-limit early-stop & fused expr
# sort Top-N execution (`tcr_fragment_ops_scan_limit.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/tcr_fragment_ops_agg_ext.cpp
  src/runtime/tcr_fragment_ops_scan_limit.cpp)
