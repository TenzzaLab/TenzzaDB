cmake_minimum_required(VERSION 3.5...3.29)

set(TARGET_NAME tqex_planner)
set(EXTENSION_NAME ${TARGET_NAME}_extension)

if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
  find_program(_tqex_compiler_launcher NAMES sccache ccache)
  if(_tqex_compiler_launcher)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${_tqex_compiler_launcher}")
    if(NOT CMAKE_C_COMPILER_LAUNCHER)
      set(CMAKE_C_COMPILER_LAUNCHER "${_tqex_compiler_launcher}")
    endif()
  endif()
endif()

project(${TARGET_NAME})

set(_tqex_is_duckdb_130 OFF)
if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  set(_tqex_is_duckdb_130 ON)
endif()

set(_tqex_duckdb_root "${CMAKE_SOURCE_DIR}")
if(NOT EXISTS "${_tqex_duckdb_root}/extension/parquet/include")
  set(_tqex_duckdb_root "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/duckdb")
endif()

include_directories(
    src
    src/include
    ../native/include
    ${_tqex_duckdb_root}/extension/parquet/include
    ${_tqex_duckdb_root}/third_party/parquet
    ${_tqex_duckdb_root}/third_party/thrift
    ${_tqex_duckdb_root}/third_party/snappy
    ${_tqex_duckdb_root}/third_party/lz4
    ${_tqex_duckdb_root}/third_party/zstd/include
    ${_tqex_duckdb_root}/third_party/yyjson/include)

set(EXTENSION_SOURCES
    src/tqex_extension.cpp
    src/tqex_execution_mode.cpp
    src/tqex_support.cpp
    src/tqex/native_aggregate_backend.cpp
    src/tqex/native_stage_graph.cpp
    src/tqex/native_plan.cpp
    src/tqex/planner/multi_key_count_shape.cpp
    src/tqex/execution/grouped_window.cpp
    src/tqex/execution/grouped_topn_v2.cpp
    src/tqex/execution/prepared_count_window.cpp
    src/tqex/execution/prepared_multi_count_window.cpp
    src/tqex/execution/prepared_multi_count_window_sql.cpp
    src/tqex/execution/prepared_multi_distinct_window.cpp
    src/tqex/execution/prepared_multi_distinct_window_sql.cpp
    src/tqex/execution/prepared_avg_window.cpp
    src/tqex/execution/prepared_avg_window_sql.cpp
    src/tqex/execution/prepared_ungrouped_aggregate.cpp
    src/tqex/execution/prepared_ungrouped_aggregate_sql.cpp
    src/tqex/execution/prepared_temporal_count_window.cpp
    src/tqex/execution/prepared_temporal_count_window_sql.cpp
    src/tqex/execution/string_case_category_cache.cpp
    src/tqex/execution/prepared_count_window_sql.cpp
    src/tqex/execution/row_topn_pipeline.cpp
    src/tqex/execution/row_topn_window.cpp
    src/tqex/execution/grouped_distinct_window.cpp
    src/tqex/execution/small_grouped_window.cpp
    src/tqex/execution/numeric_order_rank_cache.cpp
    src/tqex/execution/numeric_order_rank.cpp
    src/tqex/execution/numeric_filter_graph.cpp
    src/tqex/execution/numeric_filter_graph_cache.cpp
    src/tqex/execution/gpu_upload_lock.cpp
    src/tqex/execution/duckdb_storage_stats.cpp
    src/tqex/resident_column_page_cache.cpp
    src/tqex/resident_varchar_dictionary_cache.cpp
    src/tqex/physical_tqex_execution.cpp
    src/runtime/legacy_scans/inc_batch1_shim.cpp
    src/runtime/legacy_scans/inc_batch2_shim.cpp
    src/tqex_plan_generator.cpp
    src/tqex_optimizer_hook.cpp)

file(GLOB _tqex_ext_mod_cmakes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/mod_*.cmake")
list(SORT _tqex_ext_mod_cmakes)
foreach(_tqex_ext_mod_cmake ${_tqex_ext_mod_cmakes})
  include("${_tqex_ext_mod_cmake}")
endforeach()
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/mod_w2_tzdb.cmake")

add_library(${EXTENSION_NAME} STATIC ${EXTENSION_SOURCES})

if(_tqex_is_duckdb_130)
  target_compile_definitions(${EXTENSION_NAME} PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

# DuckDB 1.5 replaced the C++ extension Load(DuckDB &) contract and the
# loadable-extension entrypoint with ExtensionLoader.  Keep the distinction at
# the extension boundary so the migration can still be regression-tested with
# the repository's previous 1.3 checkout.
if((DUCKDB_MAJOR_VERSION GREATER 1) OR
   ((DUCKDB_MAJOR_VERSION EQUAL 1) AND (DUCKDB_MINOR_VERSION GREATER_EQUAL 5)))
  target_compile_definitions(${EXTENSION_NAME} PRIVATE TQEX_DUCKDB_EXTENSION_LOADER_API=1)
endif()

add_executable(
  tqex_stage_graph_validator_test
  test/native_stage_graph_validator_test.cpp
  src/tqex/native_stage_graph.cpp)
target_include_directories(
  tqex_stage_graph_validator_test PRIVATE src/include)
enable_testing()
add_test(
  NAME tqex_stage_graph_validator
  COMMAND tqex_stage_graph_validator_test)

add_executable(
  tqex_native_row_topn_backend_test EXCLUDE_FROM_ALL
  test/native_aggregate_backend_row_topn_test.cpp
  src/tqex/native_aggregate_backend.cpp
  ${TQEX_C_ABI_BRIDGE_SOURCES})
target_include_directories(
  tqex_native_row_topn_backend_test PRIVATE src src/include)
target_link_libraries(
  tqex_native_row_topn_backend_test PRIVATE duckdb ${CMAKE_DL_LIBS})
set_target_properties(
  tqex_native_row_topn_backend_test
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_executable(
  tqex_native_grouped_topn_pipeline_backend_test EXCLUDE_FROM_ALL
  test/native_aggregate_backend_grouped_topn_pipeline_test.cpp
  src/tqex/native_aggregate_backend.cpp
  ${TQEX_C_ABI_BRIDGE_SOURCES})
target_include_directories(
  tqex_native_grouped_topn_pipeline_backend_test PRIVATE src src/include)
target_link_libraries(
  tqex_native_grouped_topn_pipeline_backend_test PRIVATE duckdb ${CMAKE_DL_LIBS})
set_target_properties(
  tqex_native_grouped_topn_pipeline_backend_test
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_executable(
  tqex_native_string_transform_dictionary_backend_test EXCLUDE_FROM_ALL
  test/native_aggregate_backend_string_transform_dictionary_test.cpp
  src/tqex/native_aggregate_backend.cpp
  ${TQEX_C_ABI_BRIDGE_SOURCES})
target_include_directories(
  tqex_native_string_transform_dictionary_backend_test PRIVATE src src/include)
target_link_libraries(
  tqex_native_string_transform_dictionary_backend_test
  PRIVATE duckdb ${CMAKE_DL_LIBS})
set_target_properties(
  tqex_native_string_transform_dictionary_backend_test
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_executable(
  tqex_native_string_case_dictionary_backend_test EXCLUDE_FROM_ALL
  test/native_aggregate_backend_string_case_dictionary_test.cpp
  src/tqex/native_aggregate_backend.cpp
  ${TQEX_C_ABI_BRIDGE_SOURCES})
target_include_directories(
  tqex_native_string_case_dictionary_backend_test PRIVATE src src/include)
target_link_libraries(
  tqex_native_string_case_dictionary_backend_test
  PRIVATE duckdb ${CMAKE_DL_LIBS})
set_target_properties(
  tqex_native_string_case_dictionary_backend_test
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_executable(
  tqex_string_case_category_cache_test EXCLUDE_FROM_ALL
  test/string_case_category_cache_test.cpp
  src/tqex/native_aggregate_backend.cpp
  ${TQEX_C_ABI_BRIDGE_SOURCES}
  src/tqex/resident_varchar_dictionary_cache.cpp
  src/tqex/execution/string_case_category_cache.cpp)
target_include_directories(tqex_string_case_category_cache_test PRIVATE src src/include)
target_link_libraries(tqex_string_case_category_cache_test PRIVATE duckdb ${CMAKE_DL_LIBS})
set_target_properties(tqex_string_case_category_cache_test
  PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_executable(
  tqex_native_count_window_backend_test EXCLUDE_FROM_ALL
  test/native_aggregate_backend_count_window_test.cpp
  src/tqex/native_aggregate_backend.cpp
  ${TQEX_C_ABI_BRIDGE_SOURCES})
target_include_directories(
  tqex_native_count_window_backend_test PRIVATE src src/include)
target_link_libraries(
  tqex_native_count_window_backend_test PRIVATE duckdb ${CMAKE_DL_LIBS})
set_target_properties(
  tqex_native_count_window_backend_test
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_executable(
  tqex_resident_varchar_dictionary_cache_test
  src/tqex/resident_varchar_dictionary_cache.cpp)
target_include_directories(
  tqex_resident_varchar_dictionary_cache_test PRIVATE src/include)
target_compile_definitions(
  tqex_resident_varchar_dictionary_cache_test
  PRIVATE TQEX_RESIDENT_VARCHAR_DICTIONARY_CACHE_TEST_MAIN=1)
target_link_libraries(
  tqex_resident_varchar_dictionary_cache_test PRIVATE duckdb)
set_target_properties(
  tqex_resident_varchar_dictionary_cache_test
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
add_test(
  NAME tqex_resident_varchar_dictionary_cache
  COMMAND tqex_resident_varchar_dictionary_cache_test)

add_executable(
  tqex_resident_column_page_cache_test
  src/tqex/resident_column_page_cache.cpp
  src/tqex/resident_varchar_dictionary_cache.cpp)
target_include_directories(
  tqex_resident_column_page_cache_test PRIVATE src/include)
target_compile_definitions(
  tqex_resident_column_page_cache_test
  PRIVATE TQEX_RESIDENT_COLUMN_PAGE_CACHE_TEST_MAIN=1
          TQEX_RESIDENT_CACHE_LEDGER_STANDALONE=1)
target_link_libraries(
  tqex_resident_column_page_cache_test PRIVATE duckdb)
set_target_properties(
  tqex_resident_column_page_cache_test
  PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
add_test(
  NAME tqex_resident_column_page_cache
  COMMAND tqex_resident_column_page_cache_test)

add_executable(
  tqex_resident_column_page_cache_cxx23_test
  src/tqex/resident_column_page_cache.cpp
  src/tqex/resident_varchar_dictionary_cache.cpp)
target_include_directories(
  tqex_resident_column_page_cache_cxx23_test PRIVATE src/include)
target_compile_definitions(
  tqex_resident_column_page_cache_cxx23_test
  PRIVATE TQEX_RESIDENT_COLUMN_PAGE_CACHE_TEST_MAIN=1
          TQEX_RESIDENT_CACHE_LEDGER_STANDALONE=1)
target_link_libraries(
  tqex_resident_column_page_cache_cxx23_test PRIVATE duckdb)
set_target_properties(
  tqex_resident_column_page_cache_cxx23_test
  PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
add_test(
  NAME tqex_resident_column_page_cache_cxx23
  COMMAND tqex_resident_column_page_cache_cxx23_test)

set(PARAMETERS "-warnings")
build_loadable_extension(${TARGET_NAME} ${PARAMETERS} ${EXTENSION_SOURCES})

if(_tqex_is_duckdb_130)
  target_compile_definitions(${TARGET_NAME}_loadable_extension PRIVATE TQEX_PACKED_VARCHAR_130=1)
endif()

if((DUCKDB_MAJOR_VERSION GREATER 1) OR
   ((DUCKDB_MAJOR_VERSION EQUAL 1) AND (DUCKDB_MINOR_VERSION GREATER_EQUAL 5)))
  target_compile_definitions(${TARGET_NAME}_loadable_extension PRIVATE TQEX_DUCKDB_EXTENSION_LOADER_API=1)
endif()

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
