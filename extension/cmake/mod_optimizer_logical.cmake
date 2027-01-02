# SPDX-License-Identifier: Apache-2.0
# Rule-Based Logical Optimizer PassManager + 7 independent logical rewrite rules
# + Release-active VerifyLogicalPlanInvariants + standalone strict C++11 unit tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/optimizer/logical/logical_pass_manager.cpp
  src/optimizer/logical/rules/canonicalize_func_aliases.cpp
  src/optimizer/logical/rules/expand_scalar_macros.cpp
  src/optimizer/logical/rules/strip_compress_shells.cpp
  src/optimizer/logical/rules/fold_small_chunk_get_to_in.cpp
  src/optimizer/logical/rules/inline_logical_cse.cpp
  src/optimizer/logical/rules/collapse_trivial_projections.cpp
  src/optimizer/logical/rules/filter_provenance.cpp
  src/optimizer/logical/rules/outer_join_rewrites.cpp
  src/optimizer/logical/rules/fd_aggregate_strip.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_logical_optimizer_test
    tests/logical_optimizer_test.cpp)

  target_include_directories(
    tenzza_logical_optimizer_test
    PRIVATE src
            ../engine/include
            ${_tenzza_duckdb_include_dirs})

  if(_tenzza_is_duckdb_130)
    target_compile_definitions(
      tenzza_logical_optimizer_test
      PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_logical_optimizer_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_logical_optimizer_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_logical_optimizer_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_logical_optimizer
    COMMAND tenzza_logical_optimizer_test)
endif()
