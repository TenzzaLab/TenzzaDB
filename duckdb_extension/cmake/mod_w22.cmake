# SPDX-License-Identifier: Apache-2.0
# Modular drop-in for declarative KernelRegistry, KernelSelector, and tqex_hook_status.

list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/kernel_registry.cpp
  src/runtime/kernel_selector.cpp
  src/tqex_hook_status.cpp)

add_executable(
  tqex_kernel_registry_test
  test/kernel_registry_test.cpp
  src/runtime/kernel_registry.cpp
  src/runtime/kernel_selector.cpp)

target_include_directories(
  tqex_kernel_registry_test
  PRIVATE src src/include)

find_package(Threads REQUIRED)
target_link_libraries(tqex_kernel_registry_test PRIVATE Threads::Threads)

set_target_properties(
  tqex_kernel_registry_test
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)

add_test(
  NAME tqex_kernel_registry
  COMMAND tqex_kernel_registry_test)
