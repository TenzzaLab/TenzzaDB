# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for direct Parquet / Vortex GPU-assisted storage scan
# wiring StorageSourceFactory, ZoneMap pruning, and GPU block codecs.

list(
  APPEND
  EXTENSION_SOURCES
  src/storage/direct_storage_cpu_decode.cpp
  src/storage/direct_storage_plan_capture.cpp
  src/executor/direct_storage_gpu_scan.cpp)

add_executable(
  tenzza_direct_storage_gpu_scan_test
  tests/direct_storage_gpu_scan_test.cpp)

target_include_directories(
  tenzza_direct_storage_gpu_scan_test
  PRIVATE src
          ../engine/include
          ${_tenzza_duckdb_root}/extension/parquet/include
          ${_tenzza_duckdb_root}/third_party/parquet
          ${_tenzza_duckdb_root}/third_party/thrift
          ${_tenzza_duckdb_root}/third_party/snappy
          ${_tenzza_duckdb_root}/third_party/lz4)

target_compile_definitions(
  tenzza_direct_storage_gpu_scan_test
  PRIVATE TENZZA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tenzza_direct_storage_gpu_scan_test
    PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tenzza_direct_storage_gpu_scan_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tenzza_direct_storage_gpu_scan_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tenzza_direct_storage_gpu_scan
  COMMAND tenzza_direct_storage_gpu_scan_test)
