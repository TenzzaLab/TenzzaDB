# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for native GPU relational fragment executor
# (ColumnBridge, modular expr_eval_* / ops_* TUs, FragmentExecutor) and tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/abi/column_bridge_upload.cpp
  src/abi/column_bridge_download.cpp
  src/executor/expr_eval_vm.cpp
  src/executor/expr_eval_recursive.cpp
  src/executor/expr_eval_conjunction.cpp
  src/executor/ops_common.cpp
  src/executor/ops_filter_preds.cpp
  src/storage/tzdb_gpu_rg_loader.cpp
  src/executor/ops_store_materialize.cpp
  src/executor/ops_store_scan.cpp
  src/executor/ops_scan_filter_proj.cpp
  src/executor/ops_agg_fast_paths.cpp
  src/executor/ops_agg_local_dict.cpp
  src/executor/ops_agg_s1_slice.cpp
  src/executor/ops_agg_fd_strip.cpp
  src/executor/ops_agg_fused_e3.cpp
  src/executor/ops_agg_special.cpp
  src/executor/ops_agg_dispatch.cpp
  src/executor/ops_topn_agg.cpp
  src/executor/ops_topn_store_scan.cpp
  src/executor/ops_sort_limit.cpp
  src/executor/ops_join_exec.cpp
  src/executor/ops_join_delim_setop.cpp
  src/executor/fragment_executor.cpp)

add_executable(
  tenzza_fragment_executor_test
  tests/fragment_executor_test.cpp)

target_include_directories(
  tenzza_fragment_executor_test
  PRIVATE src
          ../engine/include
          ${_tenzza_duckdb_root}/extension/parquet/include
          ${_tenzza_duckdb_root}/third_party/parquet
          ${_tenzza_duckdb_root}/third_party/thrift
          ${_tenzza_duckdb_root}/third_party/snappy
          ${_tenzza_duckdb_root}/third_party/lz4)

target_compile_definitions(
  tenzza_fragment_executor_test
  PRIVATE TENZZA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tenzza_fragment_executor_test
    PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tenzza_fragment_executor_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tenzza_fragment_executor_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tenzza_fragment_executor
  COMMAND tenzza_fragment_executor_test)
