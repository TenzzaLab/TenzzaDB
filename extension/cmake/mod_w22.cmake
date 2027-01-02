# SPDX-License-Identifier: Apache-2.0
# Modular drop-in for declarative KernelRegistry, KernelSelector, and tenzza_status.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/kernel_registry.cpp
  src/planner/kernel_selector.cpp
  src/tenzza_status.cpp)

if(TENZZA_BUILD_TESTS)
  add_executable(
    tenzza_kernel_registry_test
    tests/kernel_registry_test.cpp)

  target_include_directories(
    tenzza_kernel_registry_test
    PRIVATE src
            ../engine/include)

  if(_tenzza_is_duckdb_15_plus)
    target_compile_definitions(
      tenzza_kernel_registry_test
      PRIVATE TENZZA_DUCKDB_EXTENSION_LOADER_API=1)
  endif()

  find_package(Threads REQUIRED)
  target_link_libraries(tenzza_kernel_registry_test PRIVATE ${EXTENSION_NAME} Threads::Threads)

  set_target_properties(
    tenzza_kernel_registry_test
    PROPERTIES CXX_STANDARD ${TENZZA_EXT_CXX_STANDARD}
               CXX_STANDARD_REQUIRED YES
               CXX_EXTENSIONS NO)

  add_test(
    NAME tenzza_kernel_registry
    COMMAND tenzza_kernel_registry_test)
endif()
