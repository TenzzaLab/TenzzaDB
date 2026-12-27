cmake_minimum_required(VERSION 3.5...3.29)

set(TARGET_NAME tenzza)
set(EXTENSION_NAME ${TARGET_NAME}_extension)

if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
  find_program(_tenzza_compiler_launcher NAMES sccache ccache)
  if(_tenzza_compiler_launcher)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${_tenzza_compiler_launcher}")
    if(NOT CMAKE_C_COMPILER_LAUNCHER)
      set(CMAKE_C_COMPILER_LAUNCHER "${_tenzza_compiler_launcher}")
    endif()
  endif()
endif()

project(${TARGET_NAME})

set(_tenzza_is_duckdb_130 OFF)
if(DUCKDB_MAJOR_VERSION EQUAL 1 AND DUCKDB_MINOR_VERSION EQUAL 3 AND DUCKDB_PATCH_VERSION EQUAL 0)
  set(_tenzza_is_duckdb_130 ON)
endif()

set(_tenzza_duckdb_root "${CMAKE_SOURCE_DIR}")
if(NOT EXISTS "${_tenzza_duckdb_root}/extension/parquet/include")
  set(_tenzza_duckdb_root "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/duckdb")
endif()

include_directories(
    src
    ../engine/include
    ${_tenzza_duckdb_root}/extension/parquet/include
    ${_tenzza_duckdb_root}/third_party/parquet
    ${_tenzza_duckdb_root}/third_party/thrift
    ${_tenzza_duckdb_root}/third_party/snappy
    ${_tenzza_duckdb_root}/third_party/lz4
    ${_tenzza_duckdb_root}/third_party/zstd/include)

set(TENZZA_ENTRY_SOURCE
    src/tenzza_extension.cpp)

set(EXTENSION_SOURCES
    src/tenzza_execution_mode.cpp
    src/tenzza_support.cpp
    src/storage/gpu_upload_lock.cpp
    src/storage/duckdb_storage_stats.cpp
    src/planner/semantic_filter_provenance.cpp
    src/planner/expr_compiler/physical_expr_planner.cpp
    src/plan/plan_json_serializer.cpp
    src/tenzza_optimizer_hook.cpp)

enable_testing()

file(GLOB _tenzza_ext_mod_cmakes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/mod_*.cmake")
list(SORT _tenzza_ext_mod_cmakes)
foreach(_tenzza_ext_mod_cmake ${_tenzza_ext_mod_cmakes})
  include("${_tenzza_ext_mod_cmake}")
endforeach()

set(TENZZA_CORE_SOURCES ${EXTENSION_SOURCES})

# DuckDB 1.5 replaced the C++ extension Load(DuckDB &) contract and the
# loadable-extension entrypoint with ExtensionLoader.  Keep the distinction at
# the extension boundary so the migration can still be regression-tested with
# the repository's previous 1.3 checkout.
set(_tenzza_is_duckdb_15_plus OFF)
if((DUCKDB_MAJOR_VERSION GREATER 1) OR
   ((DUCKDB_MAJOR_VERSION EQUAL 1) AND (DUCKDB_MINOR_VERSION GREATER_EQUAL 5)))
  set(_tenzza_is_duckdb_15_plus ON)
endif()

# Compile all core translation units once into a PIC OBJECT library shared by
# tenzza_extension (static) and tenzza_loadable_extension (.duckdb_extension).
# On POSIX, only src/tenzza_extension.cpp differs between static and loadable builds.
if(NOT WIN32)
  add_library(tenzza_core_objs OBJECT ${TENZZA_CORE_SOURCES})
  set_target_properties(tenzza_core_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(_tenzza_is_duckdb_130)
    target_compile_definitions(tenzza_core_objs PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(tenzza_core_objs PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()
  set(_tenzza_target_sources ${TENZZA_ENTRY_SOURCE} $<TARGET_OBJECTS:tenzza_core_objs>)
else()
  set(_tenzza_target_sources ${TENZZA_ENTRY_SOURCE} ${TENZZA_CORE_SOURCES})
endif()

add_library(${EXTENSION_NAME} STATIC ${_tenzza_target_sources})

if(_tenzza_is_duckdb_130)
  target_compile_definitions(${EXTENSION_NAME} PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()
if(_tenzza_is_duckdb_15_plus)
  target_compile_definitions(${EXTENSION_NAME} PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
endif()

set(PARAMETERS "-warnings")
build_loadable_extension(${TARGET_NAME} ${PARAMETERS} ${_tenzza_target_sources})

if(_tenzza_is_duckdb_130)
  target_compile_definitions(${TARGET_NAME}_loadable_extension PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()
if(_tenzza_is_duckdb_15_plus)
  target_compile_definitions(${TARGET_NAME}_loadable_extension PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
endif()

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
