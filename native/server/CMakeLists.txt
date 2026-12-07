# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(tenzza_http_server LANGUAGES CXX)

get_filename_component(TENZZA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(TENZZA_DUCKDB_INCLUDE_DIR
    "${TENZZA_REPO_ROOT}/third_party/duckdb/src/include"
    CACHE PATH "Path to DuckDB C++ public headers")
set(TENZZA_DUCKDB_LIB_DIR
    "${TENZZA_REPO_ROOT}/duckdb_extension/build/release/src"
    CACHE PATH "Path to built libduckdb.so directory")

if(NOT EXISTS "${TENZZA_DUCKDB_INCLUDE_DIR}/duckdb.hpp")
    message(FATAL_ERROR
        "DuckDB headers not found at ${TENZZA_DUCKDB_INCLUDE_DIR}/duckdb.hpp. "
        "Run `make setup` first or pass -DTENZZA_DUCKDB_INCLUDE_DIR=<path>.")
endif()

set(TENZZA_DUCKDB_SHARED_LIB "${TENZZA_DUCKDB_LIB_DIR}/libduckdb.so")
if(NOT EXISTS "${TENZZA_DUCKDB_SHARED_LIB}")
    message(FATAL_ERROR
        "Shared libduckdb.so not found at ${TENZZA_DUCKDB_SHARED_LIB}. "
        "Build duckdb_extension first (`make -C duckdb_extension`) or pass "
        "-DTENZZA_DUCKDB_LIB_DIR=<path>.")
endif()

find_package(Threads REQUIRED)

add_executable(tenzza_http_server
    tenzza_http_server.cpp)

target_include_directories(tenzza_http_server PRIVATE
    "${TENZZA_DUCKDB_INCLUDE_DIR}")

target_link_libraries(tenzza_http_server PRIVATE
    "${TENZZA_DUCKDB_SHARED_LIB}"
    Threads::Threads
    ${CMAKE_DL_LIBS})

# Export dynamic symbols so dynamically loaded tqex_planner.duckdb_extension
# resolves DuckDB symbols directly against the host libduckdb.so instance.
target_link_options(tenzza_http_server PRIVATE
    "-Wl,--export-dynamic")

target_compile_options(tenzza_http_server PRIVATE
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter)

set_target_properties(tenzza_http_server PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    ENABLE_EXPORTS ON
    BUILD_RPATH "${TENZZA_DUCKDB_LIB_DIR}"
    INSTALL_RPATH "${TENZZA_DUCKDB_LIB_DIR}")
