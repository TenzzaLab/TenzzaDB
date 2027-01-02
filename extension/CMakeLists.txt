cmake_minimum_required(VERSION 3.5...3.29)

# Keep static extension target aligned with duckdb_extension_load(tenzza ...).
set(TARGET_NAME tenzza)
set(EXTENSION_NAME ${TARGET_NAME}_extension)

set(TENZZA_EXTENSION_NAME "tenzza" CACHE STRING "Loadable extension target/entrypoint name (tenzza or tenzza_rocm)")
if(NOT "${TENZZA_EXTENSION_NAME}" MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR "TENZZA_EXTENSION_NAME must be a valid C identifier (got '${TENZZA_EXTENSION_NAME}')")
endif()

option(TENZZA_EMBED_ENGINE "Statically embed libtenzza_engine inside the loadable extension" OFF)
option(TENZZA_DEFAULT_AUTO_DOWNLOAD "Automatically download and verify the GPU compute engine by default" ON)
option(TENZZA_BUILD_TESTS "Build internal Tenzza C++ unit/CTest executables" OFF)
set(TENZZA_ENGINE_STATIC_LIB "" CACHE FILEPATH "Path to libtenzza_engine_static.a")
set(TENZZA_EMBED_BACKEND "AUTO" CACHE STRING "Embedded backend: AUTO|CUDA|ROCM|METAL")
set_property(CACHE TENZZA_EMBED_BACKEND PROPERTY STRINGS AUTO CUDA ROCM HIP METAL)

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

if(DEFINED DUCKDB_MODULE_BASE_DIR AND EXISTS "${DUCKDB_MODULE_BASE_DIR}/src/include/duckdb.hpp")
  set(_tenzza_duckdb_root "${DUCKDB_MODULE_BASE_DIR}")
elseif(EXISTS "${CMAKE_SOURCE_DIR}/src/include/duckdb.hpp")
  set(_tenzza_duckdb_root "${CMAKE_SOURCE_DIR}")
else()
  set(_tenzza_duckdb_root "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/duckdb")
endif()

set(_tenzza_is_duckdb_130 OFF)
if(DEFINED DUCKDB_MAJOR_VERSION AND DUCKDB_MAJOR_VERSION MATCHES "^[0-9]+$" AND
   DEFINED DUCKDB_MINOR_VERSION AND DUCKDB_MINOR_VERSION MATCHES "^[0-9]+$" AND
   DEFINED DUCKDB_PATCH_VERSION AND DUCKDB_PATCH_VERSION MATCHES "^[0-9]+$" AND
   DUCKDB_MAJOR_VERSION EQUAL 1 AND
   DUCKDB_MINOR_VERSION EQUAL 3 AND
   DUCKDB_PATCH_VERSION EQUAL 0)
  set(_tenzza_is_duckdb_130 ON)
endif()

# DuckDB 1.5 replaced the C++ extension Load(DuckDB &) contract and the
# loadable-extension entrypoint with ExtensionLoader.  Keep the distinction at
# the extension boundary so the migration can still be regression-tested with
# the repository's previous 1.3 checkout.
set(_tenzza_is_duckdb_15_plus OFF)
if(DEFINED DUCKDB_MAJOR_VERSION AND DUCKDB_MAJOR_VERSION MATCHES "^[0-9]+$" AND
   ((DUCKDB_MAJOR_VERSION GREATER 1) OR
    ((DUCKDB_MAJOR_VERSION EQUAL 1) AND DEFINED DUCKDB_MINOR_VERSION AND
     DUCKDB_MINOR_VERSION MATCHES "^[0-9]+$" AND DUCKDB_MINOR_VERSION GREATER_EQUAL 5)))
  set(_tenzza_is_duckdb_15_plus ON)
elseif((NOT DEFINED DUCKDB_MAJOR_VERSION OR NOT DUCKDB_MAJOR_VERSION MATCHES "^[0-9]+$") AND
       EXISTS "${_tenzza_duckdb_root}/src/include/duckdb/main/extension/extension_loader.hpp")
  set(_tenzza_is_duckdb_15_plus ON)
endif()

# Match DuckDB's C++ language standard without ever downgrading CMAKE_CXX_STANDARD:
# - DuckDB v1.3.0 (CMAKE_CXX_STANDARD=11): strict C++11 (-std=c++11)
# - DuckDB >= 2.0 (or any build with CMAKE_CXX_STANDARD >= 17): C++17+
set(_tenzza_modern_cxx_standards 11 14 17 20 23 26)
set(_tenzza_cxx17_plus_standards 17 20 23 26)
set(_tenzza_needs_cxx17 OFF)
if(DEFINED DUCKDB_MAJOR_VERSION AND DUCKDB_MAJOR_VERSION MATCHES "^[0-9]+$" AND
   DUCKDB_MAJOR_VERSION GREATER_EQUAL 2)
  set(_tenzza_needs_cxx17 ON)
endif()
if(DEFINED CMAKE_CXX_STANDARD AND CMAKE_CXX_STANDARD IN_LIST _tenzza_modern_cxx_standards)
  if(_tenzza_needs_cxx17 AND NOT CMAKE_CXX_STANDARD IN_LIST _tenzza_cxx17_plus_standards)
    set(TENZZA_EXT_CXX_STANDARD 17)
  else()
    set(TENZZA_EXT_CXX_STANDARD "${CMAKE_CXX_STANDARD}")
  endif()
elseif(_tenzza_needs_cxx17)
  set(TENZZA_EXT_CXX_STANDARD 17)
else()
  set(TENZZA_EXT_CXX_STANDARD 11)
endif()

set(_tenzza_duckdb_include_dirs "")
foreach(_tenzza_inc_dir
    "${_tenzza_duckdb_root}/extension/parquet/include"
    "${_tenzza_duckdb_root}/third_party/mbedtls/include"
    "${_tenzza_duckdb_root}/third_party/parquet"
    "${_tenzza_duckdb_root}/third_party/thrift"
    "${_tenzza_duckdb_root}/third_party/snappy"
    "${_tenzza_duckdb_root}/third_party/lz4"
    "${_tenzza_duckdb_root}/third_party/zstd/include")
  if(EXISTS "${_tenzza_inc_dir}")
    list(APPEND _tenzza_duckdb_include_dirs "${_tenzza_inc_dir}")
  endif()
endforeach()

include_directories(
    src
    ../engine/include
    ${_tenzza_duckdb_include_dirs})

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

if(TENZZA_BUILD_TESTS)
  enable_testing()
endif()

file(GLOB _tenzza_ext_mod_cmakes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/mod_*.cmake")
list(SORT _tenzza_ext_mod_cmakes)
foreach(_tenzza_ext_mod_cmake ${_tenzza_ext_mod_cmakes})
  include("${_tenzza_ext_mod_cmake}")
endforeach()

set(TENZZA_CORE_SOURCES ${EXTENSION_SOURCES})

set(_tenzza_default_auto_download_def 0)
if(TENZZA_DEFAULT_AUTO_DOWNLOAD)
  set(_tenzza_default_auto_download_def 1)
endif()

# Compile all core translation units once into a PIC OBJECT library shared by
# tenzza_extension (static) and ${TENZZA_EXTENSION_NAME}_loadable_extension (.duckdb_extension).
# On POSIX, only src/tenzza_extension.cpp differs between static and loadable builds.
if(NOT WIN32)
  add_library(tenzza_core_objs OBJECT ${TENZZA_CORE_SOURCES})
  set_target_properties(tenzza_core_objs PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
      CXX_STANDARD_REQUIRED YES
      CXX_EXTENSIONS NO)
  target_compile_definitions(tenzza_core_objs PRIVATE
      TENZZA_DEFAULT_AUTO_DOWNLOAD=${_tenzza_default_auto_download_def})
  if(_tenzza_is_duckdb_130)
    target_compile_definitions(tenzza_core_objs PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(tenzza_core_objs PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()
  if(TENZZA_EMBED_ENGINE)
    target_compile_definitions(tenzza_core_objs PRIVATE TENZZA_EMBEDDED_ENGINE=1)
  endif()
  set(_tenzza_target_sources ${TENZZA_ENTRY_SOURCE} $<TARGET_OBJECTS:tenzza_core_objs>)
else()
  set(_tenzza_target_sources ${TENZZA_ENTRY_SOURCE} ${TENZZA_CORE_SOURCES})
endif()

add_library(${EXTENSION_NAME} STATIC ${_tenzza_target_sources})
set_target_properties(${EXTENSION_NAME} PROPERTIES
    CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO)
target_compile_definitions(${EXTENSION_NAME} PRIVATE
    TENZZA_DEFAULT_AUTO_DOWNLOAD=${_tenzza_default_auto_download_def})

if(_tenzza_is_duckdb_130)
  target_compile_definitions(${EXTENSION_NAME} PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()
if(_tenzza_is_duckdb_15_plus)
  target_compile_definitions(${EXTENSION_NAME} PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
endif()
if(TENZZA_EMBED_ENGINE)
  target_compile_definitions(${EXTENSION_NAME} PRIVATE TENZZA_EMBEDDED_ENGINE=1)
endif()
target_link_libraries(${EXTENSION_NAME} PUBLIC duckdb_mbedtls)

# Propagate DUCKDB_EXTENSION_TENZZA_EXT_VERSION when building a renamed loadable
# extension (e.g. tenzza_rocm) so DuckDB's metadata footer receives extension_version.
string(TOUPPER "${TENZZA_EXTENSION_NAME}" _tenzza_ext_upper)
if(NOT "${TENZZA_EXTENSION_NAME}" STREQUAL "${TARGET_NAME}")
  if(DEFINED DUCKDB_EXTENSION_TENZZA_EXT_VERSION AND NOT "${DUCKDB_EXTENSION_TENZZA_EXT_VERSION}" STREQUAL "" AND
     (NOT DEFINED DUCKDB_EXTENSION_${_tenzza_ext_upper}_EXT_VERSION OR "${DUCKDB_EXTENSION_${_tenzza_ext_upper}_EXT_VERSION}" STREQUAL ""))
    set(DUCKDB_EXTENSION_${_tenzza_ext_upper}_EXT_VERSION "${DUCKDB_EXTENSION_TENZZA_EXT_VERSION}")
  endif()
endif()

set(PARAMETERS "-warnings")
build_loadable_extension(${TENZZA_EXTENSION_NAME} ${PARAMETERS} ${_tenzza_target_sources})
set(_tenzza_loadable_target "${TENZZA_EXTENSION_NAME}_loadable_extension")
set_target_properties(${_tenzza_loadable_target} PROPERTIES
    CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO)

if(_tenzza_is_duckdb_130)
  target_compile_definitions(${_tenzza_loadable_target} PRIVATE TENZZA_PACKED_VARCHAR_130=1)
endif()
if(_tenzza_is_duckdb_15_plus)
  target_compile_definitions(${_tenzza_loadable_target} PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
endif()
if(TENZZA_EMBED_ENGINE)
  target_compile_definitions(${_tenzza_loadable_target} PRIVATE TENZZA_EMBEDDED_ENGINE=1)
endif()
target_compile_definitions(${_tenzza_loadable_target} PRIVATE
    TENZZA_DEFAULT_AUTO_DOWNLOAD=${_tenzza_default_auto_download_def}
    TENZZA_EXTENSION_NAME_IDENT=${TENZZA_EXTENSION_NAME}
    TENZZA_EXTENSION_NAME_STR="${TENZZA_EXTENSION_NAME}")
target_link_libraries(${_tenzza_loadable_target} duckdb_mbedtls)

# Guard GPU SDK discovery strictly inside TENZZA_EMBED_ENGINE=ON so thin
# community-extensions builds NEVER require nvcc, CUDA, or ROCm.
if(TENZZA_EMBED_ENGINE)
  string(TOUPPER "${TENZZA_EMBED_BACKEND}" _tenzza_embed_backend)
  if(_tenzza_embed_backend STREQUAL "HIP")
    set(_tenzza_embed_backend "ROCM")
  endif()
  if(_tenzza_embed_backend STREQUAL "AUTO")
    if(APPLE)
      set(_tenzza_embed_backend "METAL")
    elseif("${TENZZA_EXTENSION_NAME}" STREQUAL "tenzza_rocm")
      set(_tenzza_embed_backend "ROCM")
    else()
      find_program(_tenzza_embed_nvcc_probe NAMES nvcc
          HINTS "$ENV{CUDA_HOME}/bin" "$ENV{CUDA_PATH}/bin" /usr/local/cuda/bin)
      find_program(_tenzza_embed_hip_probe NAMES hipconfig
          HINTS "$ENV{ROCM_PATH}/bin" /opt/rocm/bin)
      if(_tenzza_embed_nvcc_probe)
        set(_tenzza_embed_backend "CUDA")
      elseif(_tenzza_embed_hip_probe)
        set(_tenzza_embed_backend "ROCM")
      else()
        set(_tenzza_embed_backend "CUDA")
      endif()
    endif()
  endif()
  if(NOT _tenzza_embed_backend STREQUAL "CUDA" AND
     NOT _tenzza_embed_backend STREQUAL "ROCM" AND
     NOT _tenzza_embed_backend STREQUAL "METAL")
    message(FATAL_ERROR "TENZZA_EMBED_BACKEND must be AUTO, CUDA, ROCM, or METAL (got '${TENZZA_EMBED_BACKEND}')")
  endif()
  message(STATUS "Tenzza embedded engine enabled (backend=${_tenzza_embed_backend}, ext=${TENZZA_EXTENSION_NAME})")

  set(_tenzza_static_lib "${TENZZA_ENGINE_STATIC_LIB}")
  if("${_tenzza_static_lib}" STREQUAL "")
    set(_tenzza_static_lib "${CMAKE_CURRENT_SOURCE_DIR}/../engine/build/libtenzza_engine_static.a")
  endif()

  # Avoid linking libtenzza_engine_static.a twice with --whole-archive when
  # EXTENSION_STATIC_BUILD=ON already pulls tenzza_extension via duckdb_static.
  set(_tenzza_loadable_links_static_ext OFF)
  if(EXTENSION_STATIC_BUILD AND NOT WASM_LOADABLE_EXTENSIONS AND TARGET duckdb_static)
    get_target_property(_tenzza_duckdb_static_libs duckdb_static INTERFACE_LINK_LIBRARIES)
    if(_tenzza_duckdb_static_libs)
      list(FIND _tenzza_duckdb_static_libs "${EXTENSION_NAME}" _tenzza_in_duckdb_static)
      if(NOT _tenzza_in_duckdb_static EQUAL -1)
        set(_tenzza_loadable_links_static_ext ON)
      endif()
    endif()
  endif()

  if(_tenzza_embed_backend STREQUAL "METAL")
    if(NOT APPLE)
      message(FATAL_ERROR "TENZZA_EMBED_BACKEND=METAL requires macOS")
    endif()
    if(EXISTS "${_tenzza_static_lib}")
      target_link_libraries(${EXTENSION_NAME} PUBLIC
          "$<BUILD_INTERFACE:-Wl,-force_load,${_tenzza_static_lib}>"
          "$<BUILD_INTERFACE:-framework Metal>"
          "$<BUILD_INTERFACE:-framework Foundation>")
      if(NOT _tenzza_loadable_links_static_ext)
        target_link_libraries(${_tenzza_loadable_target}
            "-Wl,-force_load,${_tenzza_static_lib}"
            "-framework Metal"
            "-framework Foundation")
      endif()
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/CMakeLists.txt")
      set(TENZZA_GPU_BACKEND "METAL" CACHE STRING "GPU backend" FORCE)
      add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../engine"
          "${CMAKE_CURRENT_BINARY_DIR}/tenzza_engine_metal" EXCLUDE_FROM_ALL)
      add_dependencies(${EXTENSION_NAME} tenzza_engine_static)
      target_link_libraries(${EXTENSION_NAME} PUBLIC
          "$<BUILD_INTERFACE:-Wl,-force_load,$<TARGET_FILE:tenzza_engine_static>>"
          "$<BUILD_INTERFACE:-framework Metal>"
          "$<BUILD_INTERFACE:-framework Foundation>")
      if(NOT _tenzza_loadable_links_static_ext)
        add_dependencies(${_tenzza_loadable_target} tenzza_engine_static)
        target_link_libraries(${_tenzza_loadable_target}
            "-Wl,-force_load,$<TARGET_FILE:tenzza_engine_static>"
            "-framework Metal"
            "-framework Foundation")
      endif()
    else()
      message(FATAL_ERROR
          "TENZZA_EMBED_ENGINE=ON (METAL) requires TENZZA_ENGINE_STATIC_LIB "
          "(not found at '${_tenzza_static_lib}') or the engine/ source tree.")
    endif()
  elseif(_tenzza_embed_backend STREQUAL "CUDA")
    if(NOT EXISTS "${_tenzza_static_lib}")
      message(FATAL_ERROR
          "TENZZA_EMBED_ENGINE=ON (CUDA) requires libtenzza_engine_static.a at '${_tenzza_static_lib}'. "
          "Run 'make -C engine build-static' or set -DTENZZA_ENGINE_STATIC_LIB=<path>.")
    endif()
    if(NOT DEFINED CUDAToolkit_ROOT OR "${CUDAToolkit_ROOT}" STREQUAL "")
      if(DEFINED ENV{CUDA_HOME} AND EXISTS "$ENV{CUDA_HOME}/bin/nvcc")
        set(CUDAToolkit_ROOT "$ENV{CUDA_HOME}")
      elseif(DEFINED ENV{CUDA_PATH} AND EXISTS "$ENV{CUDA_PATH}/bin/nvcc")
        set(CUDAToolkit_ROOT "$ENV{CUDA_PATH}")
      elseif(EXISTS "/usr/local/cuda/bin/nvcc")
        set(CUDAToolkit_ROOT "/usr/local/cuda")
      endif()
    endif()
    find_package(CUDAToolkit REQUIRED)
    find_package(Threads REQUIRED)
    target_link_libraries(${EXTENSION_NAME} PUBLIC
        "$<BUILD_INTERFACE:-Wl,--whole-archive,${_tenzza_static_lib},--no-whole-archive>"
        "$<BUILD_INTERFACE:CUDA::cudart_static>"
        "$<BUILD_INTERFACE:${CMAKE_DL_LIBS}>"
        "$<BUILD_INTERFACE:Threads::Threads>"
        "$<BUILD_INTERFACE:rt>")
    if(NOT _tenzza_loadable_links_static_ext)
      target_link_libraries(${_tenzza_loadable_target}
          "-Wl,--whole-archive,${_tenzza_static_lib},--no-whole-archive"
          CUDA::cudart_static
          ${CMAKE_DL_LIBS}
          Threads::Threads
          rt)
    endif()
  elseif(_tenzza_embed_backend STREQUAL "ROCM")
    if(NOT EXISTS "${_tenzza_static_lib}")
      message(FATAL_ERROR
          "TENZZA_EMBED_ENGINE=ON (ROCM) requires libtenzza_engine_static.a at '${_tenzza_static_lib}'. "
          "Run 'make -C engine build-static' or set -DTENZZA_ENGINE_STATIC_LIB=<path>.")
    endif()
    find_package(hip CONFIG REQUIRED)
    find_package(Threads REQUIRED)
    target_link_libraries(${EXTENSION_NAME} PUBLIC
        "$<BUILD_INTERFACE:-Wl,--whole-archive,${_tenzza_static_lib},--no-whole-archive>"
        "$<BUILD_INTERFACE:hip::host>"
        "$<BUILD_INTERFACE:${CMAKE_DL_LIBS}>"
        "$<BUILD_INTERFACE:Threads::Threads>")
    if(NOT _tenzza_loadable_links_static_ext)
      target_link_libraries(${_tenzza_loadable_target}
          "-Wl,--whole-archive,${_tenzza_static_lib},--no-whole-archive"
          hip::host
          ${CMAKE_DL_LIBS}
          Threads::Threads)
    endif()
    set_target_properties(${_tenzza_loadable_target} PROPERTIES
        BUILD_RPATH "$ORIGIN;/opt/rocm/lib"
        INSTALL_RPATH "$ORIGIN;/opt/rocm/lib"
        BUILD_WITH_INSTALL_RPATH ON)
  endif()
endif()

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
