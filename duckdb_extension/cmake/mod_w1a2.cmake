# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for zero-decompression storage adapters (async I/O, Parquet, DuckDB 1.3.0).

list(
  APPEND
  EXTENSION_SOURCES
  src/storage/async_io_transport.cpp
  src/storage/parquet_direct_adapter.cpp
  src/storage/duckdb_130_adapter.cpp)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  set_property(
    SOURCE src/storage/duckdb_130_adapter.cpp
    APPEND
    PROPERTY COMPILE_DEFINITIONS TQEX_PACKED_VARCHAR_130=1)
endif()

add_executable(
  tqex_storage_adapters_test
  src/storage/async_io_transport.cpp
  src/storage/parquet_direct_adapter.cpp
  src/storage/duckdb_130_adapter.cpp
  src/runtime/table_cache_invalidation.cpp)

target_include_directories(
  tqex_storage_adapters_test
  PRIVATE src
          src/include
          ../native/include
          ${_tqex_duckdb_root}/extension/parquet/include
          ${_tqex_duckdb_root}/third_party/parquet
          ${_tqex_duckdb_root}/third_party/thrift
          ${_tqex_duckdb_root}/third_party/snappy
          ${_tqex_duckdb_root}/third_party/lz4)

target_compile_definitions(
  tqex_storage_adapters_test
  PRIVATE TQEX_STORAGE_ADAPTERS_TEST_MAIN=1)

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tqex_storage_adapters_test
    PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

target_link_libraries(
  tqex_storage_adapters_test
  PRIVATE duckdb ${CMAKE_DL_LIBS})

set_target_properties(
  tqex_storage_adapters_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_storage_adapters
  COMMAND tqex_storage_adapters_test)
