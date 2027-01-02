# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in: register StorageSourceFactory plus its standalone unit test.

list(
  APPEND
  EXTENSION_SOURCES
  src/storage/storage_source_factory.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_storage_source_factory_test
    tests/storage_source_factory_test.cpp)

  target_include_directories(
    tenzza_storage_source_factory_test
    PRIVATE src
            ../engine/include
            ${_tenzza_duckdb_include_dirs})

  target_compile_definitions(
    tenzza_storage_source_factory_test
    PRIVATE TENZZA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

  if(_tenzza_is_duckdb_130)
    target_compile_definitions(
      tenzza_storage_source_factory_test
      PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_storage_source_factory_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_storage_source_factory_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_storage_source_factory_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_storage_source_factory
    COMMAND tenzza_storage_source_factory_test)
endif()
