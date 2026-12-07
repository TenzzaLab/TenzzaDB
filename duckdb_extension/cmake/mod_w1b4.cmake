# SPDX-License-Identifier: Apache-2.0
# Standalone C++11 translation units replacing inc_batch1_shim.cpp and the 11 Batch-1 .inc files.

list(REMOVE_ITEM EXTENSION_SOURCES src/runtime/legacy_scans/inc_batch1_shim.cpp)
list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/legacy_scans/gpu_column_store_loader_fixed.cpp
  src/runtime/legacy_scans/gpu_column_store_loader_varchar.cpp
  src/runtime/legacy_scans/numeric_count_scan.cpp
  src/runtime/legacy_scans/fixed_scan_reduce.cpp
  src/runtime/legacy_scans/gpu_grouped_distinct_pair_scan.cpp
  src/runtime/legacy_scans/int_distinct_scan.cpp
  src/runtime/legacy_scans/pair_stats_scan.cpp
  src/runtime/legacy_scans/tl_fused_scan_a.cpp
  src/runtime/legacy_scans/tl_fused_scan_b.cpp
  src/runtime/legacy_scans/sparse_fixed_count_scan.cpp
  src/runtime/legacy_scans/sparse_filtered_scan.cpp
  src/runtime/legacy_scans/gpu_string_grouped_scan_a.cpp
  src/runtime/legacy_scans/gpu_string_grouped_scan_b.cpp
  src/runtime/legacy_scans/gpu_string_grouped_scan_c.cpp
  src/runtime/legacy_scans/gpu_filtered_topn_grouped_scan_a.cpp
  src/runtime/legacy_scans/gpu_filtered_topn_grouped_scan_b.cpp)
