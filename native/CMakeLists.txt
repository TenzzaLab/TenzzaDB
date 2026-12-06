cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(tqex_libtorch LANGUAGES CXX)

set(TQEX_CXX_STANDARD "20" CACHE STRING "C++ standard for the LibTorch backend (20 or 23)")
set_property(CACHE TQEX_CXX_STANDARD PROPERTY STRINGS 20 23)
if(NOT TQEX_CXX_STANDARD STREQUAL "20" AND
   NOT TQEX_CXX_STANDARD STREQUAL "23")
    message(FATAL_ERROR "TQEX_CXX_STANDARD must be 20 or 23")
endif()

find_package(Torch REQUIRED)

set(_tqex_gpu_default OFF)
if((TORCH_HIP_VERSION OR TORCH_CUDA_LIBRARIES) AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(_tqex_gpu_default ON)
endif()
option(TQEX_ROCM_STRING_KERNELS "Build query-local GPU kernels for ROCm/CUDA LibTorch" ${_tqex_gpu_default})
if(TQEX_ROCM_STRING_KERNELS)
    if(CMAKE_VERSION VERSION_LESS 3.21)
        message(FATAL_ERROR "TQEX_ROCM_STRING_KERNELS requires CMake 3.21 or later")
    endif()
    if(TORCH_HIP_VERSION)
        enable_language(HIP)
        find_package(hip CONFIG REQUIRED)
        set(_tqex_gpu_is_rocm ON)
    elseif(TORCH_CUDA_LIBRARIES)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(_tqex_gpu_is_cuda ON)
    else()
        message(FATAL_ERROR "TQEX_ROCM_STRING_KERNELS requires a ROCm or CUDA LibTorch build")
    endif()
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
target_include_directories(tqex_libtorch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(tqex_libtorch PRIVATE "${TORCH_LIBRARIES}")
if(TQEX_ROCM_STRING_KERNELS)
    set(_tqex_mod_fast_gpu_sources "")
    set(_tqex_mod_shared_gpu_sources "")
    set(_tqex_mod_fast_compile_defs "")
    set(_tqex_mod_shared_compile_defs "")
    file(GLOB _tqex_mod_cmakes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/mod_*.cmake")
    list(SORT _tqex_mod_cmakes)
    foreach(_tqex_mod_cmake ${_tqex_mod_cmakes})
        include("${_tqex_mod_cmake}")
    endforeach()

    if(_tqex_gpu_is_rocm)
        set(_tqex_tl_generated_src src/tqex_tl_tcr_generated_hip.hip)
    else()
        set(_tqex_tl_generated_src src/tqex_tl_tcr_generated_cuda.cu)
    endif()
    set(_tqex_fast_gpu_sources
        src/tqex_fast_pool.hip
        src/tqex_rocm_count_topn.hip
        src/tqex_rocm_compact_count.hip
        src/tqex_rocm_fixed_scan_reduce.hip
        src/tqex_rocm_int_distinct.hip
        src/tqex_rocm_length_avg.hip
        src/tqex_rocm_numeric_count.hip
        src/tqex_rocm_pair_stats.hip
        src/tqex_tcr_fused_api.hip
        src/tqex_tcr_string_fused_api.hip
        src/tqex_gpu_column_store.hip
        src/tqex_gpu_grouped_distinct_pair.hip
        src/tqex_gpu_string_grouped_agg.hip
        src/tqex_gpu_filtered_topn_grouped.hip
        src/tqex_gpu_grouped_multi_agg.hip
        src/tqex_gpu_fixed_comp.hip
        src/tqex_gpu_varchar_native.hip
        src/tqex_gpu_sparse_rg.hip
        ${_tqex_mod_shared_gpu_sources}
        ${_tqex_mod_fast_gpu_sources}
        ${_tqex_tl_generated_src})
    set(_tqex_full_gpu_sources
        src/tqex_fast_pool.hip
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
        src/tqex_rocm_string_kernels.hip
        src/tqex_tcr_fused_api.hip
        src/tqex_tcr_string_fused_api.hip
        src/tqex_gpu_column_store.hip
        src/tqex_gpu_grouped_distinct_pair.hip
        src/tqex_gpu_string_grouped_agg.hip
        src/tqex_gpu_filtered_topn_grouped.hip
        src/tqex_gpu_grouped_multi_agg.hip
        src/tqex_gpu_fixed_comp.hip
        src/tqex_gpu_varchar_native.hip
        src/tqex_gpu_sparse_rg.hip
        ${_tqex_mod_shared_gpu_sources}
        ${_tqex_tl_generated_src})
    if(_tqex_gpu_is_cuda)
        set(_tqex_hip_as_cuda_sources
            src/tqex_fast_pool.hip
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
            src/tqex_rocm_string_kernels.hip
            src/tqex_tcr_fused_api.hip
            src/tqex_tcr_string_fused_api.hip
            src/tqex_gpu_column_store.hip
            src/tqex_gpu_grouped_distinct_pair.hip
            src/tqex_gpu_string_grouped_agg.hip
            src/tqex_gpu_filtered_topn_grouped.hip
            src/tqex_gpu_grouped_multi_agg.hip
            src/tqex_gpu_fixed_comp.hip
            src/tqex_gpu_varchar_native.hip
            src/tqex_gpu_sparse_rg.hip
            ${_tqex_mod_shared_gpu_sources}
            ${_tqex_mod_fast_gpu_sources})
        set_source_files_properties(${_tqex_hip_as_cuda_sources} PROPERTIES
            LANGUAGE CUDA
            COMPILE_OPTIONS "-x;cu")
    endif()

    add_library(tqex_rocm_fast SHARED ${_tqex_fast_gpu_sources})
    target_include_directories(tqex_rocm_fast PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(tqex_rocm_fast PRIVATE
        TQEX_FAST_HIP_ONLY=1
        ${_tqex_mod_shared_compile_defs}
        ${_tqex_mod_fast_compile_defs})

    target_sources(tqex_libtorch PRIVATE
        ${_tqex_full_gpu_sources}
        src/tqex_rocm_string_kernels.cpp)
    target_compile_definitions(tqex_libtorch PRIVATE
        TQEX_ROCM_STRING_KERNELS=1
        ${_tqex_mod_shared_compile_defs})

    if(_tqex_gpu_is_rocm)
        target_link_libraries(tqex_rocm_fast PRIVATE hip::host)
        target_compile_definitions(tqex_rocm_fast PRIVATE TQEX_GPU_BACKEND_ROCM=1)
        set_target_properties(tqex_rocm_fast PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
        target_link_libraries(tqex_libtorch PRIVATE hip::host)
        target_compile_definitions(tqex_libtorch PRIVATE TQEX_GPU_BACKEND_ROCM=1)
        set_target_properties(tqex_libtorch PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
    else()
        set(_tqex_raw_cuda_archs "")
        if(DEFINED ENV{TORCH_CUDA_ARCH_LIST} AND NOT "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
            set(_tqex_raw_cuda_archs "$ENV{TORCH_CUDA_ARCH_LIST}")
        elseif(DEFINED ENV{CUDA_ARCH_LIST} AND NOT "$ENV{CUDA_ARCH_LIST}" STREQUAL "")
            set(_tqex_raw_cuda_archs "$ENV{CUDA_ARCH_LIST}")
        else()
            execute_process(
                COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _tqex_nvsmi_cap
                RESULT_VARIABLE _tqex_nvsmi_rc
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(_tqex_nvsmi_rc EQUAL 0 AND NOT "${_tqex_nvsmi_cap}" STREQUAL "")
                string(REGEX REPLACE "\r" "" _tqex_nvsmi_cap "${_tqex_nvsmi_cap}")
                string(REGEX REPLACE "\n+" ";" _tqex_raw_cuda_archs "${_tqex_nvsmi_cap}")
            endif()
        endif()
        if(NOT "${_tqex_raw_cuda_archs}" STREQUAL "")
            string(REPLACE "+PTX" "" _tqex_cuda_archs "${_tqex_raw_cuda_archs}")
            string(REPLACE "." "" _tqex_cuda_archs "${_tqex_cuda_archs}")
            string(REPLACE " " ";" _tqex_cuda_archs "${_tqex_cuda_archs}")
            string(REPLACE "," ";" _tqex_cuda_archs "${_tqex_cuda_archs}")
            string(REGEX REPLACE ";+" ";" _tqex_cuda_archs "${_tqex_cuda_archs}")
            string(REGEX REPLACE "^;|;$" "" _tqex_cuda_archs "${_tqex_cuda_archs}")
            list(REMOVE_DUPLICATES _tqex_cuda_archs)
        else()
            set(_tqex_cuda_archs "75;80;86;89;90")
        endif()
        message(STATUS "TQEX CUDA_ARCHITECTURES: ${_tqex_cuda_archs}")
        find_library(_tqex_torch_cudart
            NAMES libcudart.so.13 libcudart.so.12 cudart
            HINTS
                "${TORCH_INSTALL_PREFIX}/../nvidia/cu13/lib"
                "${TORCH_INSTALL_PREFIX}/../nvidia/cuda_runtime/lib"
            NO_DEFAULT_PATH)
        if(_tqex_torch_cudart)
            get_filename_component(_tqex_torch_cudart_dir "${_tqex_torch_cudart}" DIRECTORY)
            set(_tqex_cuda_rt_target "${_tqex_torch_cudart}")
            set(_tqex_cuda_rpath "${_tqex_torch_cudart_dir}")
        else()
            set(_tqex_cuda_rt_target CUDA::cudart)
            set(_tqex_cuda_rpath "")
        endif()
        target_link_libraries(tqex_rocm_fast PRIVATE ${_tqex_cuda_rt_target})
        target_compile_definitions(tqex_rocm_fast PRIVATE TQEX_GPU_BACKEND_CUDA=1)
        set_target_properties(tqex_rocm_fast PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${_tqex_cuda_archs}"
            BUILD_RPATH "${_tqex_cuda_rpath}")
        target_link_libraries(tqex_libtorch PRIVATE ${_tqex_cuda_rt_target})
        target_compile_definitions(tqex_libtorch PRIVATE TQEX_GPU_BACKEND_CUDA=1)
        set_target_properties(tqex_libtorch PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${_tqex_cuda_archs}"
            BUILD_RPATH "${_tqex_cuda_rpath}")
    endif()
    add_dependencies(tqex_libtorch tqex_rocm_fast)
endif()
if(TORCH_CUDA_LIBRARIES)
    target_compile_definitions(tqex_libtorch PRIVATE TQEX_HAS_CUDA_GRAPH=1)
endif()
set_target_properties(tqex_libtorch PROPERTIES
    CXX_STANDARD ${TQEX_CXX_STANDARD}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
