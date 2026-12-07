# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in: retire inc_batch2_shim.cpp into standalone C++11 scan TUs
# and register StorageSourceFactory plus its standalone unit test.

list(REMOVE_ITEM EXTENSION_SOURCES src/runtime/legacy_scans/inc_batch2_shim.cpp)
list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/legacy_scans/compact_count_scan.cpp
  src/runtime/legacy_scans/streamed_text_min_scan.cpp
  src/runtime/legacy_scans/fused_length_avg_scan.cpp
  src/storage/storage_source_factory.cpp)

add_executable(
  tqex_storage_source_factory_test
  test/storage_source_factory_test.cpp
  src/storage/storage_source_factory.cpp
  src/storage/async_io_transport.cpp
  src/storage/parquet_direct_adapter.cpp
  src/storage/duckdb_130_adapter.cpp
  src/storage/vortex_direct_adapter.cpp
  src/runtime/table_cache_invalidation.cpp)

target_include_directories(
  tqex_storage_source_factory_test
  PRIVATE src
          src/include
          ../native/include
          ${_tqex_duckdb_root}/extension/parquet/include
          ${_tqex_duckdb_root}/third_party/parquet
          ${_tqex_duckdb_root}/third_party/thrift
          ${_tqex_duckdb_root}/third_party/snappy
          ${_tqex_duckdb_root}/third_party/lz4)

target_compile_definitions(
  tqex_storage_source_factory_test
  PRIVATE TQEX_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  target_compile_definitions(
    tqex_storage_source_factory_test
    PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

target_link_libraries(
  tqex_storage_source_factory_test
  PRIVATE duckdb ${CMAKE_DL_LIBS})

set_target_properties(
  tqex_storage_source_factory_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_storage_source_factory
  COMMAND tqex_storage_source_factory_test)
