cmake_minimum_required(VERSION 3.18)
project(json_init_ext LANGUAGES CXX)

find_package(pybind11 REQUIRED)
find_package(Threads REQUIRED)

pybind11_add_module(json_init_ext
    src/json_init_ext.cpp
)

target_compile_features(json_init_ext PRIVATE cxx_std_17)
target_compile_options(json_init_ext PRIVATE -O3)

target_link_libraries(json_init_ext
    PRIVATE
    pybind11::module
    Threads::Threads
)

set_target_properties(json_init_ext PROPERTIES
    PREFIX ""
    SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/json_init_ext
)
