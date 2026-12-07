# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for unified Fragment IR, bottom-up FragmentPushdown,
# PhysicalGpuFragment{Source,Operator}, and standalone C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/fragment_ir.cpp
  src/planner/fragment_pushdown.cpp
  src/runtime/physical_gpu_fragment.cpp)

add_executable(
  tqex_fragment_pushdown_test
  test/fragment_pushdown_test.cpp)

target_include_directories(
  tqex_fragment_pushdown_test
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
    tqex_fragment_pushdown_test
    PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

target_link_libraries(
  tqex_fragment_pushdown_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS})

set_target_properties(
  tqex_fragment_pushdown_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_fragment_pushdown
  COMMAND tqex_fragment_pushdown_test)
