# SPDX-License-Identifier: Apache-2.0
# Modular drop-in for `.tzdb` vNext Sub-Page metadata builders, legacy O(1)
# span resolver, TenzzaGpuSchedColChunkMeta builder, and CTest `tenzza_tzdb_subpage`.

if(NOT _TENZZA_MOD_TZDB_SUBPAGE_INCLUDED)
  set(_TENZZA_MOD_TZDB_SUBPAGE_INCLUDED ON)

  list(APPEND EXTENSION_SOURCES src/storage/tzdb_subpage.cpp)

  if(TENZZA_BUILD_TESTS)
    add_executable(
      tenzza_tzdb_subpage_test
      tests/tzdb_subpage_test.cpp)

    target_include_directories(
      tenzza_tzdb_subpage_test
      PRIVATE src
              ../engine/include
              ${_tenzza_duckdb_include_dirs})

    if(_tenzza_is_duckdb_130)
      target_compile_definitions(
        tenzza_tzdb_subpage_test
        PRIVATE TENZZA_PACKED_VARCHAR_130=1)
    endif()
    if(_tenzza_is_duckdb_15_plus)
      target_compile_definitions(
        tenzza_tzdb_subpage_test
        PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
    endif()

    find_package(Threads REQUIRED)
    target_link_libraries(
      tenzza_tzdb_subpage_test
      PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

    set_target_properties(
      tenzza_tzdb_subpage_test
      PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
                 CXX_STANDARD_REQUIRED YES
                 CXX_EXTENSIONS NO)

    add_test(
      NAME tenzza_tzdb_subpage
      COMMAND tenzza_tzdb_subpage_test)
  endif()
endif()
