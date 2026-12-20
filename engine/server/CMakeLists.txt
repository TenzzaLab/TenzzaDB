# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(tenzza_server LANGUAGES CXX)

get_filename_component(TENZZA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(TENZZA_CXX_STANDARD "20" CACHE STRING "C++ standard (20 or 23)")
set_property(CACHE TENZZA_CXX_STANDARD PROPERTY STRINGS 20 23)
if(NOT TENZZA_CXX_STANDARD STREQUAL "20" AND NOT TENZZA_CXX_STANDARD STREQUAL "23")
    message(FATAL_ERROR "TENZZA_CXX_STANDARD must be 20 or 23")
endif()

set(TENZZA_DUCKDB_INCLUDE_DIR
    "${TENZZA_REPO_ROOT}/third_party/duckdb/src/include"
    CACHE PATH "Path to DuckDB C++ public headers")
set(TENZZA_DUCKDB_LIB_DIR
    "${TENZZA_REPO_ROOT}/extension/build/release/src"
    CACHE PATH "Path to built libduckdb shared library directory")

if(NOT EXISTS "${TENZZA_DUCKDB_INCLUDE_DIR}/duckdb.hpp")
    message(FATAL_ERROR
        "DuckDB headers not found at ${TENZZA_DUCKDB_INCLUDE_DIR}/duckdb.hpp. "
        "Run `make setup` first or pass -DTENZZA_DUCKDB_INCLUDE_DIR=<path>.")
endif()

if(APPLE)
    set(_tenzza_duckdb_lib_name "libduckdb.dylib")
    set(_tenzza_rpath "@loader_path;${TENZZA_DUCKDB_LIB_DIR}")
else()
    set(_tenzza_duckdb_lib_name "libduckdb.so")
    set(_tenzza_rpath "$ORIGIN;${TENZZA_DUCKDB_LIB_DIR}")
endif()

set(TENZZA_DUCKDB_SHARED_LIB "${TENZZA_DUCKDB_LIB_DIR}/${_tenzza_duckdb_lib_name}")
if(NOT EXISTS "${TENZZA_DUCKDB_SHARED_LIB}")
    message(FATAL_ERROR
        "Shared ${_tenzza_duckdb_lib_name} not found at ${TENZZA_DUCKDB_SHARED_LIB}. "
        "Build extension first (`make -C extension`) or pass "
        "-DTENZZA_DUCKDB_LIB_DIR=<path>.")
endif()

find_package(Threads REQUIRED)

add_executable(tenzza_server
    tenzza_server.cpp)

target_include_directories(tenzza_server SYSTEM PRIVATE
    "${TENZZA_DUCKDB_INCLUDE_DIR}")

target_link_libraries(tenzza_server PRIVATE
    "${TENZZA_DUCKDB_SHARED_LIB}"
    Threads::Threads
    ${CMAKE_DL_LIBS})

# Export dynamic symbols so dynamically loaded tenzza.duckdb_extension
# resolves DuckDB symbols directly against the host libduckdb instance.
if(NOT APPLE)
    target_link_options(tenzza_server PRIVATE "-Wl,--export-dynamic")
endif()

target_compile_options(tenzza_server PRIVATE
    -O3
    -Wall
    -Wextra
    -Werror)

set_target_properties(tenzza_server PROPERTIES
    CXX_STANDARD ${TENZZA_CXX_STANDARD}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    ENABLE_EXPORTS ON
    BUILD_RPATH "${_tenzza_rpath}"
    INSTALL_RPATH "${_tenzza_rpath}")
