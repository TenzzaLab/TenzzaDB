cmake_minimum_required(VERSION 3.5...3.29)

set(TARGET_NAME tqex_planner)
set(EXTENSION_NAME ${TARGET_NAME}_extension)

project(${TARGET_NAME})

include_directories(src/include ../native/include)

set(EXTENSION_SOURCES
    src/tqex_extension.cpp
    src/tqex_execution_mode.cpp
    src/tqex_support.cpp
    src/tqex/native_aggregate_backend.cpp
    src/tqex/native_plan.cpp
    src/tqex/physical_tqex_execution.cpp
    src/tqex_plan_generator.cpp
    src/tqex_optimizer_hook.cpp)

add_library(${EXTENSION_NAME} STATIC ${EXTENSION_SOURCES})

set(PARAMETERS "-warnings")
build_loadable_extension(${TARGET_NAME} ${PARAMETERS} ${EXTENSION_SOURCES})

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
