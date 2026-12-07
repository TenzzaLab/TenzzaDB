# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for extended analytical operator lowering
# (DELIM_JOIN/CTE/NLJ/COLUMN_DATA_SCAN/WINDOW/SET_OP), native zero-LibTorch
# analytical C ABI runtime bridge & variant registration, and C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/fragment_tpch_ops.cpp
  src/runtime/exec_agg_join_sort_tcr.cpp)

add_executable(
  tqex_fragment_tpch_ops_test
  test/fragment_tpch_ops_test.cpp)

target_include_directories(
  tqex_fragment_tpch_ops_test
  PRIVATE src
          src/include
          ../native/include
          ${_tqex_duckdb_root}/extension/parquet/include
          ${_tqex_duckdb_root}/third_party/parquet
          ${_tqex_duckdb_root}/third_party/thrift
          ${_tqex_duckdb_root}/third_party/snappy
          ${_tqex_duckdb_root}/third_party/lz4)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tqex_fragment_tpch_ops_test
    PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tqex_fragment_tpch_ops_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tqex_fragment_tpch_ops_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_fragment_tpch_ops
  COMMAND tqex_fragment_tpch_ops_test)
