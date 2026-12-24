# SPDX-License-Identifier: Apache-2.0
# Phase 2 Physical Optimizer Cost Provider, Post-GPU PhysicalPassManager,
# 4 Post-GPU physical rules, Release-active VerifyPhysicalPlanInvariants(),
# and 11th CTest `tenzza_physical_plan_selector` (strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/optimizer/cost/column_stats_provider.cpp
  src/optimizer/physical/physical_pass_manager.cpp
  src/optimizer/physical/rules/dag_cte_and_rollup_share.cpp
  src/optimizer/physical/rules/fd_strip.cpp
  src/optimizer/physical/rules/dict_propagation_rule.cpp
  src/optimizer/physical/rules/subtree_multi_agg_rule.cpp
  src/optimizer/physical/cost_selectors/join_cost_selectors.cpp
  src/optimizer/physical/cost_selectors/agg_and_fusion_selectors.cpp
  src/optimizer/physical/cost_selectors/exec_tier_and_morsel_selectors.cpp
  src/optimizer/physical/physical_plan_selector.cpp
  src/optimizer/optimizer_pipeline.cpp)

add_executable(
  tenzza_physical_plan_selector_test
  tests/physical_plan_selector_test.cpp)

target_include_directories(
  tenzza_physical_plan_selector_test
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
    tenzza_physical_plan_selector_test
    PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()

find_package(Threads REQUIRED)
target_link_libraries(
  tenzza_physical_plan_selector_test
  PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(
  tenzza_physical_plan_selector_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tenzza_physical_plan_selector
  COMMAND tenzza_physical_plan_selector_test)
