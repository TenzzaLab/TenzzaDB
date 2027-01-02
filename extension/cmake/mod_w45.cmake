# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for extended analytical operator lowering
# (DELIM_JOIN/CTE/NLJ/COLUMN_DATA_SCAN/WINDOW/SET_OP), native GPU
# analytical C ABI runtime bridge & variant registration, and C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/fragment_tpch_ops.cpp
  src/abi/ops_dispatch.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_fragment_tpch_ops_test
    tests/fragment_tpch_ops_test.cpp)

  target_include_directories(
    tenzza_fragment_tpch_ops_test
    PRIVATE src
            ../engine/include
            ${_tenzza_duckdb_include_dirs})

  if(_tenzza_is_duckdb_130)
    target_compile_definitions(
      tenzza_fragment_tpch_ops_test
      PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_fragment_tpch_ops_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_fragment_tpch_ops_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_fragment_tpch_ops_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_fragment_tpch_ops
    COMMAND tenzza_fragment_tpch_ops_test)
endif()
