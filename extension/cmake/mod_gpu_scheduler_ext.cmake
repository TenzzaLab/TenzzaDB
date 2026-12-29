# SPDX-License-Identifier: Apache-2.0
# GPU-Based Scheduler static eligibility classifier and strict -std=c++11 CTest
# `tenzza_gpu_scheduler_routing`.

list(
  APPEND
  EXTENSION_SOURCES
  src/optimizer/physical/gpu_scheduler_eligibility.cpp
  src/planner/gpu_scheduler_lowerer.cpp
  src/executor/gpu_scheduler_adapter.cpp)

add_executable(
  tenzza_gpu_scheduler_routing_test
  tests/gpu_scheduler_routing_test.cpp)

target_include_directories(
  tenzza_gpu_scheduler_routing_test
  PRIVATE src
          ../engine/include
          ${_tenzza_duckdb_root}/extension/parquet/include
          ${_tenzza_duckdb_root}/third_party/parquet
          ${_tenzza_duckdb_root}/third_party/thrift
          ${_tenzza_duckdb_root}/third_party/snappy
          ${_tenzza_duckdb_root}/third_party/lz4
          ${_tenzza_duckdb_root}/third_party/zstd/include)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tenzza_gpu_scheduler_routing_test
    PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tenzza_gpu_scheduler_routing_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tenzza_gpu_scheduler_routing_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tenzza_gpu_scheduler_routing
  COMMAND tenzza_gpu_scheduler_routing_test)
