if(NOT APPLE)
    message(FATAL_ERROR "METAL requires macOS")
endif()
enable_language(OBJCXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
file(GLOB shaders CONFIGURE_DEPENDS metal/shaders/*.metal)
file(GLOB sources CONFIGURE_DEPENDS metal/*.mm)
set(tzdb_cpu_ref "${CMAKE_CURRENT_SOURCE_DIR}/storage/tzdb_decode_cpu_ref.hip")
set_source_files_properties("${tzdb_cpu_ref}" PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
set(embedded ${CMAKE_CURRENT_BINARY_DIR}/metal_source.hpp)
add_custom_command(OUTPUT ${embedded}
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/metal/embed_shaders.py ${embedded} ${shaders}
    DEPENDS metal/embed_shaders.py ${shaders} VERBATIM)
set(_tenzza_metal_jit_host_sources
    expr/jit_codegen/stage_ir.cpp
    expr/jit_codegen/cuda_hip_dialect.cpp
    expr/jit_codegen/metal_dialect.cpp
    expr/jit_codegen/stage_bricks_core.cpp
    expr/jit_codegen/stage_bricks_string_pred.cpp
    expr/jit_codegen/stage_bricks_probe.cpp
    expr/jit_codegen/stage_bricks_agg_sink.cpp
    expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp
    expr/jit_codegen/stage_emitter.cpp)
add_library(tenzza_engine_objs OBJECT ${sources} ${_tenzza_metal_jit_host_sources} "${tzdb_cpu_ref}" ${embedded})
set_target_properties(tenzza_engine_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tenzza_engine_objs PRIVATE include common metal ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(tenzza_engine_objs PRIVATE -std=c++20 -Wall -Wextra -Werror -fPIC
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)

add_library(tenzza_engine SHARED $<TARGET_OBJECTS:tenzza_engine_objs>)
target_link_libraries(tenzza_engine PRIVATE "-framework Foundation" "-framework Metal")
set_target_properties(tenzza_engine PROPERTIES
    INSTALL_NAME_DIR "@rpath"
    MACOSX_RPATH ON
    BUILD_RPATH "@loader_path"
    INSTALL_RPATH "@loader_path")

add_library(tenzza_engine_static STATIC $<TARGET_OBJECTS:tenzza_engine_objs>)
set_target_properties(tenzza_engine_static PROPERTIES
    OUTPUT_NAME "tenzza_engine_static"
    POSITION_INDEPENDENT_CODE ON)
target_link_libraries(tenzza_engine_static INTERFACE "-framework Foundation" "-framework Metal")
