# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for zero-decompression storage adapters (async I/O, Parquet, DuckDB 1.3.0).

list(
  APPEND
  EXTENSION_SOURCES
  src/storage/async_io_transport.cpp
  src/storage/parquet_direct_adapter.cpp
  src/storage/duckdb_130_adapter.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_storage_adapters_test
    src/storage/duckdb_130_adapter.cpp)

  target_include_directories(
    tenzza_storage_adapters_test
    PRIVATE src
            ../engine/include
            ${_tenzza_duckdb_include_dirs})

  target_compile_definitions(
    tenzza_storage_adapters_test
    PRIVATE TENZZA_STORAGE_ADAPTERS_TEST_MAIN=1)

  if(_tenzza_is_duckdb_130)
    target_compile_definitions(
      tenzza_storage_adapters_test
      PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_storage_adapters_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_storage_adapters_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_storage_adapters_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_storage_adapters
    COMMAND tenzza_storage_adapters_test)
endif()
