# SPDX-License-Identifier: Apache-2.0
# GPU-Based Scheduler static eligibility classifier and strict -std=c++11 CTest
# `tenzza_gpu_scheduler_routing`.

list(
  APPEND
  EXTENSION_SOURCES
  src/optimizer/physical/gpu_scheduler_eligibility.cpp
  src/planner/gpu_scheduler_lowerer.cpp
  src/executor/gpu_scheduler_adapter.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_gpu_scheduler_routing_test
    tests/gpu_scheduler_routing_test.cpp)

  target_include_directories(
    tenzza_gpu_scheduler_routing_test
    PRIVATE src
            ../engine/include
            ${_tenzza_duckdb_include_dirs})

  if(_tenzza_is_duckdb_130)
    target_compile_definitions(
      tenzza_gpu_scheduler_routing_test
      PRIVATE TENZZA_PACKED_VARCHAR_130=1)
  endif()
  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_gpu_scheduler_routing_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(
    tenzza_gpu_scheduler_routing_test
    PRIVATE ${EXTENSION_NAME} duckdb ${CMAKE_DL_LIBS} Threads::Threads)

  set_target_properties(
    tenzza_gpu_scheduler_routing_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_gpu_scheduler_routing
    COMMAND tenzza_gpu_scheduler_routing_test)
endif()
