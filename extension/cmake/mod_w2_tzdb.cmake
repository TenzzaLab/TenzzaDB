# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for `.tzdb` columnar container, O_DIRECT/io_uring reader,
# standalone TzdbCpuPlan/PhysicalTzdbCpuSource, parallel GPU writer, and DuckDB SQL table functions.
if(NOT _TENZZA_MOD_W2_TZDB_INCLUDED)
  set(_TENZZA_MOD_W2_TZDB_INCLUDED ON)
  list(APPEND EXTENSION_SOURCES
      src/storage/tzdb_io_pool_decode_ref.cpp
      src/storage/tzdb_encode_fixed.cpp
      src/storage/tzdb_encode_varchar.cpp
      src/storage/tzdb_writer_stripe_footer.cpp
      src/storage/tzdb_decode_stats.cpp
      src/storage/tzdb_handle_open_read.cpp
      src/storage/tzdb_handle_substream_read.cpp
      src/storage/tzdb_handle_gpu_waves.cpp
      src/storage/tzdb_point_extract.cpp
      src/storage/tzdb_point_lookup.cpp
      src/storage/tzdb_rg_tristate_prune.cpp
      src/storage/tzdb_scan_helpers.cpp
      src/storage/tzdb_store_ops.cpp
      src/storage/tzdb_parallel_writer.cpp
      src/storage/tzdb_cpu_plan_lower_expr.cpp
      src/storage/tzdb_cpu_plan_lower_plan.cpp
      src/storage/tzdb_cpu_plan_source.cpp
      src/storage/tzdb_cpu_exec_core.cpp
      src/storage/tzdb_cpu_exec_compressed_reduce.cpp
      src/storage/tzdb_cpu_exec_ungrouped.cpp
      src/storage/tzdb_cpu_exec_grouped.cpp
      src/storage/tzdb_cpu_exec_filter_topn.cpp
      src/storage/tzdb_table_function.cpp)
endif()
