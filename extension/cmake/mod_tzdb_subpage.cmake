# SPDX-License-Identifier: Apache-2.0
# Modular drop-in for `.tzdb` vNext Sub-Page metadata builders, legacy O(1)
# span resolver, TenzzaGpuSchedColChunkMeta builder, and CTest `tenzza_tzdb_subpage`.

if(NOT _TENZZA_MOD_TZDB_SUBPAGE_INCLUDED)
  set(_TENZZA_MOD_TZDB_SUBPAGE_INCLUDED ON)

  list(APPEND EXTENSION_SOURCES src/storage/tzdb_subpage.cpp)

  add_executable(
    tenzza_tzdb_subpage_test
    tests/tzdb_subpage_test.cpp)

  target_include_directories(
    tenzza_tzdb_subpage_test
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
      tenzza_tzdb_subpage_test
      PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_tzdb_subpage_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_tzdb_subpage_test
    PROPERTIES CXX_STANDARD 11
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_tzdb_subpage
    COMMAND tenzza_tzdb_subpage_test)
endif()
