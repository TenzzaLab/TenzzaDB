# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for unified Fragment IR, bottom-up FragmentPushdown,
# PhysicalGpuFragment{Source,Operator}, and standalone C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/fragment_ir.cpp
  src/planner/fragment_pushdown.cpp
  src/executor/physical_gpu_fragment.cpp)

add_executable(
  tenzza_fragment_pushdown_test
  tests/fragment_pushdown_test.cpp)

target_include_directories(
  tenzza_fragment_pushdown_test
  PRIVATE src
          ../engine/include
          ${_tenzza_duckdb_root}/extension/parquet/include
          ${_tenzza_duckdb_root}/third_party/parquet
          ${_tenzza_duckdb_root}/third_party/thrift
          ${_tenzza_duckdb_root}/third_party/snappy
          ${_tenzza_duckdb_root}/third_party/lz4)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tenzza_fragment_pushdown_test
    PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()

target_link_libraries(
  tenzza_fragment_pushdown_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS})

set_target_properties(
  tenzza_fragment_pushdown_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tenzza_fragment_pushdown
  COMMAND tenzza_fragment_pushdown_test)
