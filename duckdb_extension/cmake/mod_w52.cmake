# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for resident GPU leaf multi-aggregate & Top-N subtree
# matcher and executor (zero-LibTorch, COL_FIXED_COMP sharing, fail-safe CPU fallback),
# plus standalone strict C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/fragment_subtree_multi_agg_match.cpp
  src/runtime/fragment_subtree_multi_agg_exec.cpp)

add_executable(
  tqex_fragment_subtree_multi_agg_test
  test/fragment_subtree_multi_agg_test.cpp)

target_include_directories(
  tqex_fragment_subtree_multi_agg_test
  PRIVATE src
          src/include
          ../native/include
          ${_tqex_duckdb_root}/extension/parquet/include
          ${_tqex_duckdb_root}/third_party/parquet
          ${_tqex_duckdb_root}/third_party/thrift
          ${_tqex_duckdb_root}/third_party/snappy
          ${_tqex_duckdb_root}/third_party/lz4
          ${_tqex_duckdb_root}/third_party/fastpforlib)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tqex_fragment_subtree_multi_agg_test
    PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tqex_fragment_subtree_multi_agg_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tqex_fragment_subtree_multi_agg_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_fragment_subtree_multi_agg
  COMMAND tqex_fragment_subtree_multi_agg_test)
