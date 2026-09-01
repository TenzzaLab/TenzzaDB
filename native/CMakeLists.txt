cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(tqex_libtorch LANGUAGES CXX)

find_package(Torch REQUIRED)

add_library(tqex_libtorch SHARED
    src/filter_ops.cpp
    src/tqex_batch_c_api.cpp
    src/tqex_composite_group_key_c_api.cpp
    src/tqex_decimal_c_api.cpp
    src/tqex_expression_c_api.cpp
    src/tqex_filter_c_api.cpp
    src/tqex_fused_expression_c_api.cpp
    src/tqex_group_key_c_api.cpp
    src/tqex_grouped_aggregate_c_api.cpp
    src/tqex_grouped_string_min_c_api.cpp
    src/tqex_hash_join_c_api.cpp
    src/tqex_sort_c_api.cpp
    src/tqex_string_c_api.cpp
    src/tqex_string_case_c_api.cpp
    src/tqex_string_distinct_c_api.cpp
    src/tqex_string_transform_c_api.cpp
    src/tqex_linear_aggregate_c_api.cpp
    src/tqex_c_api.cpp
    src/tqex_aggregate_c_api.cpp)
target_include_directories(tqex_libtorch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tqex_libtorch PRIVATE "${TORCH_LIBRARIES}")
target_compile_features(tqex_libtorch PRIVATE cxx_std_17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
