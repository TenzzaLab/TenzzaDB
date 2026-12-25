# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for resident GPU leaf multi-aggregate & Top-N subtree
# matcher and executor (TENZZA_COL_FIXED_COMP sharing, fail-safe CPU fallback),
# plus standalone strict C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/subtree_multi_agg_match.cpp
  src/storage/subtree_column_loader.cpp
  src/executor/subtree_multi_agg_gpu.cpp
  src/executor/subtree_multi_agg_cpu.cpp)

add_executable(
  tenzza_fragment_subtree_multi_agg_test
  tests/fragment_subtree_multi_agg_test.cpp)

target_include_directories(
  tenzza_fragment_subtree_multi_agg_test
  PRIVATE src
          ../engine/include
          ${_tenzza_duckdb_root}/extension/parquet/include
          ${_tenzza_duckdb_root}/third_party/parquet
          ${_tenzza_duckdb_root}/third_party/thrift
          ${_tenzza_duckdb_root}/third_party/snappy
          ${_tenzza_duckdb_root}/third_party/lz4
          ${_tenzza_duckdb_root}/third_party/fastpforlib)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tenzza_fragment_subtree_multi_agg_test
    PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tenzza_fragment_subtree_multi_agg_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tenzza_fragment_subtree_multi_agg_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tenzza_fragment_subtree_multi_agg
  COMMAND tenzza_fragment_subtree_multi_agg_test)
