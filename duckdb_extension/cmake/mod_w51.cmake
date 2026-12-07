# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for direct Parquet / Vortex GPU-assisted storage scan
# wiring StorageSourceFactory, ZoneMap pruning, and gpu_codec.hip without LibTorch.

list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/direct_storage_gpu_scan.cpp)

add_executable(
  tqex_direct_storage_gpu_scan_test
  test/direct_storage_gpu_scan_test.cpp)

target_include_directories(
  tqex_direct_storage_gpu_scan_test
  PRIVATE src
          src/include
          ../native/include
          ${_tqex_duckdb_root}/extension/parquet/include
          ${_tqex_duckdb_root}/third_party/parquet
          ${_tqex_duckdb_root}/third_party/thrift
          ${_tqex_duckdb_root}/third_party/snappy
          ${_tqex_duckdb_root}/third_party/lz4)

target_compile_definitions(
  tqex_direct_storage_gpu_scan_test
  PRIVATE TQEX_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tqex_direct_storage_gpu_scan_test
    PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tqex_direct_storage_gpu_scan_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tqex_direct_storage_gpu_scan_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_direct_storage_gpu_scan
  COMMAND tqex_direct_storage_gpu_scan_test)
