# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for native GPU relational fragment executor
# (ColumnBridge, modular expr_eval_* / ops_* TUs, FragmentExecutor) and tests.

list(
  APPEND
  EXTENSION_SOURCES
  src/abi/column_bridge_upload.cpp
  src/abi/column_bridge_download.cpp
  src/executor/expr_eval_vm.cpp
  src/executor/expr_eval_recursive.cpp
  src/executor/expr_eval_conjunction.cpp
  src/executor/ops_common.cpp
  src/executor/ops_filter_preds.cpp
  src/storage/tzdb_gpu_rg_loader.cpp
  src/executor/ops_store_materialize.cpp
  src/executor/ops_scan_filter_proj.cpp
  src/executor/ops_agg_fast_paths.cpp
  src/executor/ops_agg_fused_e3.cpp
  src/executor/ops_topn_agg.cpp
  src/executor/ops_join_exec.cpp
  src/executor/ops_join_delim_setop.cpp
  src/planner/logical_plan_lowerer.cpp
  src/executor/fragment_executor.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_fragment_executor_test
    tests/fragment_executor_test.cpp)

  target_include_directories(
    tenzza_fragment_executor_test
    PRIVATE src
            ../engine/include
            ${_tenzza_duckdb_include_dirs})

  target_compile_definitions(
    tenzza_fragment_executor_test
    PRIVATE TENZZA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

  if(_tenzza_is_duckdb_130)
    target_compile_definitions(
      tenzza_fragment_executor_test
      PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_fragment_executor_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_fragment_executor_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_fragment_executor_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_fragment_executor
    COMMAND tenzza_fragment_executor_test)
endif()
