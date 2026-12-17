# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for DuckDB 1.3.0 ExprProgramLowerer, S1..S5 / E1..E4
# KernelRegistry + lazy dlsym bridge, and standalone strict C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/expr_program_lowerer.cpp
  src/runtime/string_expr_variants.cpp)

add_executable(
  tqex_expr_program_lowerer_test
  test/expr_program_lowerer_test.cpp
  src/planner/expr_program_lowerer.cpp
  src/planner/expr_program_lowerer_ext.cpp
  src/runtime/string_expr_variants.cpp
  src/runtime/kernel_registry.cpp
  src/runtime/kernel_selector.cpp)

target_include_directories(
  tqex_expr_program_lowerer_test
  PRIVATE src
          src/include
          ../native/include)

find_package(Threads REQUIRED)
target_link_libraries(
  tqex_expr_program_lowerer_test
  PRIVATE duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tqex_expr_program_lowerer_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_expr_program_lowerer
  COMMAND tqex_expr_program_lowerer_test)
