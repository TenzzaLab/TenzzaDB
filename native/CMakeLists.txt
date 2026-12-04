cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(tqex_libtorch LANGUAGES CXX)

set(TQEX_CXX_STANDARD "20" CACHE STRING "C++ standard for the LibTorch backend (20 or 23)")
set_property(CACHE TQEX_CXX_STANDARD PROPERTY STRINGS 20 23)
if(NOT TQEX_CXX_STANDARD STREQUAL "20" AND
   NOT TQEX_CXX_STANDARD STREQUAL "23")
    message(FATAL_ERROR "TQEX_CXX_STANDARD must be 20 or 23")
endif()

find_package(Torch REQUIRED)

set(_tqex_rocm_default OFF)
if(TORCH_HIP_VERSION AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(_tqex_rocm_default ON)
endif()
option(TQEX_ROCM_STRING_KERNELS "Build query-local string kernels for ROCm LibTorch" ${_tqex_rocm_default})
if(TQEX_ROCM_STRING_KERNELS)
    if(CMAKE_VERSION VERSION_LESS 3.21)
        message(FATAL_ERROR "TQEX_ROCM_STRING_KERNELS requires CMake 3.21 or later")
    endif()
    if(NOT TORCH_HIP_VERSION)
        message(FATAL_ERROR "TQEX_ROCM_STRING_KERNELS requires a ROCm LibTorch build")
    endif()
    enable_language(HIP)
    find_package(hip CONFIG REQUIRED)
endif()

add_library(tqex_libtorch SHARED
    src/filter_ops.cpp
    src/tqex_batch_c_api.cpp
    src/tqex_composite_group_key_c_api.cpp
    src/tqex_decimal_c_api.cpp
    src/tqex_dense_dictionary_grouped_window_c_api.cpp
    src/tqex_dictionary_count_once_c_api.cpp
    src/tqex_expression_c_api.cpp
    src/tqex_filter_c_api.cpp
    src/tqex_filter_graph_c_api.cpp
    src/tqex_fused_expression_c_api.cpp
    src/tqex_group_key_c_api.cpp
    src/tqex_grouped_aggregate_c_api.cpp
    src/tqex_grouped_topn_pipeline_c_api.cpp
    src/tqex_grouped_topn_v2_c_api.cpp
    src/tqex_prepared_count_window_c_api.cpp
    src/tqex_prepared_multi_count_window_c_api.cpp
    src/tqex_prepared_multi_distinct_window_c_api.cpp
    src/tqex_prepared_avg_window_c_api.cpp
    src/tqex_prepared_ungrouped_aggregate_c_api.cpp
    src/tqex_row_topn_pipeline_c_api.cpp
    src/tqex_grouped_string_min_c_api.cpp
    src/tqex_hash_join_c_api.cpp
    src/tqex_sort_c_api.cpp
    src/tqex_string_c_api.cpp
    src/tqex_string_case_c_api.cpp
    src/tqex_string_case_dictionary_c_api.cpp
    src/tqex_string_distinct_c_api.cpp
    src/tqex_string_dictionary_c_api.cpp
    src/tqex_string_tcr_internal.cpp
    src/tqex_string_transform_c_api.cpp
    src/tqex_temporal_count_once_c_api.cpp
    src/tqex_prepared_temporal_count_window_c_api.cpp
    src/tqex_linear_aggregate_c_api.cpp
    src/tqex_multi_key_count_once_c_api.cpp
    src/tqex_small_grouped_window_c_api.cpp
    src/tqex_numeric_pair_count_window_c_api.cpp
    src/tqex_numeric_order_rank_c_api.cpp
    src/tqex_representative_payload_c_api.cpp
    src/tqex_c_api.cpp
    src/tqex_aggregate_c_api.cpp)
target_include_directories(tqex_libtorch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tqex_libtorch PRIVATE "${TORCH_LIBRARIES}")
if(TQEX_ROCM_STRING_KERNELS)
    add_library(tqex_rocm_fast SHARED
        src/tqex_rocm_count_topn.hip src/tqex_rocm_compact_count.hip)
    target_include_directories(tqex_rocm_fast PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(tqex_rocm_fast PRIVATE hip::host)
    target_compile_definitions(tqex_rocm_fast PRIVATE TQEX_FAST_HIP_ONLY=1)
    set_target_properties(tqex_rocm_fast PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
    add_dependencies(tqex_libtorch tqex_rocm_fast)
    target_sources(tqex_libtorch PRIVATE
        src/tqex_rocm_count_topn.hip
        src/tqex_rocm_distinct_merge.hip
        src/tqex_rocm_grouped_int128.hip
        src/tqex_rocm_compact_count.hip
        src/tqex_rocm_length_avg.hip
        src/tqex_rocm_numeric_count.hip
        src/tqex_rocm_fixed_scan_reduce.hip
        src/tqex_rocm_int_distinct.hip
        src/tqex_rocm_pair_stats.hip
        src/tqex_rocm_mask_count.hip
        src/tqex_rocm_selection_export.hip
        src/tqex_rocm_string_kernels.cpp
        src/tqex_rocm_string_kernels.hip)
    target_compile_definitions(tqex_libtorch PRIVATE TQEX_ROCM_STRING_KERNELS=1)
    target_link_libraries(tqex_libtorch PRIVATE hip::host)
    set_target_properties(tqex_libtorch PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
endif()
if(TORCH_CUDA_LIBRARIES)
    target_compile_definitions(tqex_libtorch PRIVATE TQEX_HAS_CUDA_GRAPH=1)
endif()
set_target_properties(tqex_libtorch PROPERTIES
    CXX_STANDARD ${TQEX_CXX_STANDARD}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
