# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for zero-decompression storage adapters (async I/O, Parquet, DuckDB 1.3.0).

list(
  APPEND
  EXTENSION_SOURCES
  src/storage/async_io_transport.cpp
  src/storage/parquet_direct_adapter.cpp
  src/storage/duckdb_130_adapter.cpp)

add_executable(
  tenzza_storage_adapters_test
  src/storage/duckdb_130_adapter.cpp)

target_include_directories(
  tenzza_storage_adapters_test
  PRIVATE src
          ../engine/include
          ${_tenzza_duckdb_root}/extension/parquet/include
          ${_tenzza_duckdb_root}/third_party/parquet
          ${_tenzza_duckdb_root}/third_party/thrift
          ${_tenzza_duckdb_root}/third_party/snappy
          ${_tenzza_duckdb_root}/third_party/lz4)

target_compile_definitions(
  tenzza_storage_adapters_test
  PRIVATE TENZZA_STORAGE_ADAPTERS_TEST_MAIN=1)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tenzza_storage_adapters_test
    PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tenzza_storage_adapters_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tenzza_storage_adapters_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tenzza_storage_adapters
  COMMAND tenzza_storage_adapters_test)
