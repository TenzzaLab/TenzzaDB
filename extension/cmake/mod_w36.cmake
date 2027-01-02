# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for DuckDB 1.3.0 ExprProgramLowerer, S1..S5 / E1..E4
# KernelRegistry + lazy dlsym bridge, and standalone strict C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/expr_program_lowerer.cpp
  src/abi/string_expr_loader.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_expr_program_lowerer_test
    tests/expr_program_lowerer_test.cpp)

  target_include_directories(
    tenzza_expr_program_lowerer_test
    PRIVATE src
            ../engine/include)

  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_expr_program_lowerer_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_expr_program_lowerer_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_expr_program_lowerer_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_expr_program_lowerer
    COMMAND tenzza_expr_program_lowerer_test)
endif()
