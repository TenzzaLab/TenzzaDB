cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(tqex_libtorch LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER OR "${CMAKE_CXX_COMPILER_LAUNCHER}" STREQUAL "")
    find_program(_tqex_compiler_cache NAMES ccache sccache)
    if(_tqex_compiler_cache)
        message(STATUS "TQEX compiler cache enabled: ${_tqex_compiler_cache}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${_tqex_compiler_cache}")
    endif()
endif()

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
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/gpu_sources.cmake")
    file(GLOB _tqex_mod_cmakes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/mod_*.cmake")
    list(SORT _tqex_mod_cmakes)
    foreach(_tqex_mod_cmake ${_tqex_mod_cmakes})
        include("${_tqex_mod_cmake}")
    endforeach()

    if(_tqex_mod_fast_gpu_sources)
        list(APPEND _tqex_fast_only_gpu_sources ${_tqex_mod_fast_gpu_sources})
    endif()
    if(_tqex_mod_shared_gpu_sources)
        list(APPEND _tqex_shared_legacy_gpu_sources ${_tqex_mod_shared_gpu_sources})
    endif()
    list(APPEND _tqex_shared_legacy_gpu_sources
        runtime/gpu_zstd.hip
        runtime/gpu_codec.hip
        src/tqex_gpu_tzdb_codec.hip)

    if(_tqex_gpu_is_rocm)
        set(_tqex_tl_generated_src src/tqex_tl_tcr_generated_hip.hip)
    else()
        set(_tqex_tl_generated_src src/tqex_tl_tcr_generated_cuda.cu)
    endif()
    set(_tqex_fast_gpu_sources
        ${_tqex_shared_legacy_gpu_sources}
        ${_tqex_fast_only_gpu_sources}
        ${_tqex_tl_generated_src})
    list(REMOVE_DUPLICATES _tqex_fast_gpu_sources)
    set(_tqex_full_gpu_sources
        ${_tqex_shared_legacy_gpu_sources}
        ${_tqex_libtorch_only_gpu_sources}
        ${_tqex_tl_generated_src})
    list(REMOVE_DUPLICATES _tqex_full_gpu_sources)
    set(_tqex_hip_as_cuda_sources
        ${_tqex_shared_legacy_gpu_sources}
        ${_tqex_libtorch_only_gpu_sources}
        ${_tqex_fast_only_gpu_sources})
    list(REMOVE_DUPLICATES _tqex_hip_as_cuda_sources)
    if(_tqex_gpu_is_cuda)
        set(_tqex_hip_files_as_cuda "")
        foreach(_tqex_gpu_src ${_tqex_hip_as_cuda_sources})
            if(_tqex_gpu_src MATCHES "\\.hip$")
                list(APPEND _tqex_hip_files_as_cuda "${_tqex_gpu_src}")
            endif()
        endforeach()
        if(_tqex_hip_files_as_cuda)
            set_source_files_properties(${_tqex_hip_files_as_cuda} PROPERTIES
                LANGUAGE CUDA
                COMPILE_OPTIONS "-x;cu")
        endif()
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

    option(TQEX_RELEASE_FATBIN "Build portable multi-SM/multi-GFX release fatbin with PTX forward compatibility" OFF)
    set(TQEX_CUDA_ARCHITECTURES "" CACHE STRING "Optional explicit semicolon-separated CUDA_ARCHITECTURES override")
    set(TQEX_HIP_ARCHITECTURES "" CACHE STRING "Optional explicit semicolon-separated HIP_ARCHITECTURES override")

    if(_tqex_gpu_is_rocm)
        set(_tqex_hip_archs "")
        if(NOT "${TQEX_HIP_ARCHITECTURES}" STREQUAL "")
            set(_tqex_hip_archs "${TQEX_HIP_ARCHITECTURES}")
        elseif(TQEX_RELEASE_FATBIN)
            set(_tqex_hip_archs "gfx90a;gfx942;gfx1100")
        elseif(DEFINED ENV{AMDGPU_TARGETS} AND NOT "$ENV{AMDGPU_TARGETS}" STREQUAL "")
            set(_tqex_hip_archs "$ENV{AMDGPU_TARGETS}")
        endif()
        target_link_libraries(tqex_rocm_fast PRIVATE hip::host)
        target_compile_definitions(tqex_rocm_fast PRIVATE TQEX_GPU_BACKEND_ROCM=1)
        set_target_properties(tqex_rocm_fast PROPERTIES
            HIP_STANDARD 17
            HIP_STANDARD_REQUIRED ON
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN")
        target_link_libraries(tqex_libtorch PRIVATE hip::host)
        target_compile_definitions(tqex_libtorch PRIVATE TQEX_GPU_BACKEND_ROCM=1)
        set_target_properties(tqex_libtorch PROPERTIES
            HIP_STANDARD 17
            HIP_STANDARD_REQUIRED ON
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN")
        if(NOT "${_tqex_hip_archs}" STREQUAL "")
            message(STATUS "TQEX HIP_ARCHITECTURES: ${_tqex_hip_archs}")
            set_target_properties(tqex_rocm_fast PROPERTIES HIP_ARCHITECTURES "${_tqex_hip_archs}")
            set_target_properties(tqex_libtorch PROPERTIES HIP_ARCHITECTURES "${_tqex_hip_archs}")
        endif()

        # Compress embedded .hip_fatbin bundles when supported by the ROCm clang/HIP toolchain
        # (shrinks libtqex_rocm_fast.so cold page-in I/O substantially with zero runtime semantics change).
        if(NOT DEFINED TQEX_HIP_OFFLOAD_COMPRESS)
            set(_tqex_oc_src "${CMAKE_CURRENT_BINARY_DIR}/_tqex_check_offload_compress.hip")
            set(_tqex_oc_obj "${CMAKE_CURRENT_BINARY_DIR}/_tqex_check_offload_compress.o")
            file(WRITE "${_tqex_oc_src}"
                "#include <hip/hip_runtime.h>\n__global__ void _tqex_oc_k(int *x){if(x)*x=1;}\n")
            set(_tqex_oc_arch_flag "")
            if(NOT "${_tqex_hip_archs}" STREQUAL "")
                list(GET _tqex_hip_archs 0 _tqex_oc_first_arch)
                set(_tqex_oc_arch_flag "--offload-arch=${_tqex_oc_first_arch}")
            elseif(DEFINED CMAKE_HIP_ARCHITECTURES AND NOT "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
                list(GET CMAKE_HIP_ARCHITECTURES 0 _tqex_oc_first_arch)
                set(_tqex_oc_arch_flag "--offload-arch=${_tqex_oc_first_arch}")
            endif()
            execute_process(
                COMMAND "${CMAKE_HIP_COMPILER}" -x hip ${_tqex_oc_arch_flag}
                        --offload-compress -O2 -fPIC -c "${_tqex_oc_src}" -o "${_tqex_oc_obj}"
                RESULT_VARIABLE _tqex_oc_rc
                OUTPUT_QUIET
                ERROR_QUIET)
            file(REMOVE "${_tqex_oc_src}" "${_tqex_oc_obj}")
            if(_tqex_oc_rc EQUAL 0)
                set(TQEX_HIP_OFFLOAD_COMPRESS ON CACHE BOOL "Enable --offload-compress for HIP fatbins")
            else()
                set(TQEX_HIP_OFFLOAD_COMPRESS OFF CACHE BOOL "Enable --offload-compress for HIP fatbins")
            endif()
        endif()
        if(TQEX_HIP_OFFLOAD_COMPRESS)
            message(STATUS "TQEX HIP --offload-compress: enabled")
            target_compile_options(tqex_rocm_fast PRIVATE $<$<COMPILE_LANGUAGE:HIP>:--offload-compress>)
            target_link_options(tqex_rocm_fast PRIVATE --offload-compress)
            target_compile_options(tqex_libtorch PRIVATE $<$<COMPILE_LANGUAGE:HIP>:--offload-compress>)
            target_link_options(tqex_libtorch PRIVATE --offload-compress)
        endif()

        # Strip non-dynamic symbol/string tables (.symtab/.strtab) in Release builds while
        # preserving .dynsym and SHF_ALLOC .hip_fatbin sections for smaller cold-load I/O.
        if(CMAKE_STRIP AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
            add_custom_command(TARGET tqex_rocm_fast POST_BUILD
                COMMAND "${CMAKE_STRIP}" --strip-unneeded "$<TARGET_FILE:tqex_rocm_fast>"
                COMMENT "Stripping non-dynamic symbols from libtqex_rocm_fast.so")
        endif()
    else()
        set(_tqex_cuda_archs "")
        if(NOT "${TQEX_CUDA_ARCHITECTURES}" STREQUAL "")
            set(_tqex_cuda_archs "${TQEX_CUDA_ARCHITECTURES}")
        elseif(TQEX_RELEASE_FATBIN)
            # Portable multi-SM release fatbin: Turing (75), Ampere (80/86), Ada (89),
            # Hopper (90-real), plus compute_90 PTX virtual target for forward compatibility.
            set(_tqex_cuda_archs "75-real;80-real;86-real;89-real;90-real;90-virtual")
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
                set(_tqex_cuda_archs "75-real;80-real;86-real;89-real;90-real;90-virtual")
            endif()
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
            set(_tqex_cuda_rpath "$ORIGIN;${_tqex_torch_cudart_dir}")
        else()
            set(_tqex_cuda_rt_target CUDA::cudart)
            set(_tqex_cuda_rpath "$ORIGIN")
        endif()
        target_link_libraries(tqex_rocm_fast PRIVATE ${_tqex_cuda_rt_target})
        target_compile_definitions(tqex_rocm_fast PRIVATE TQEX_GPU_BACKEND_CUDA=1)
        set_target_properties(tqex_rocm_fast PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${_tqex_cuda_archs}"
            BUILD_RPATH "${_tqex_cuda_rpath}"
            INSTALL_RPATH "$ORIGIN")
        target_link_libraries(tqex_libtorch PRIVATE ${_tqex_cuda_rt_target})
        target_compile_definitions(tqex_libtorch PRIVATE TQEX_GPU_BACKEND_CUDA=1)
        set_target_properties(tqex_libtorch PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${_tqex_cuda_archs}"
            BUILD_RPATH "${_tqex_cuda_rpath}"
            INSTALL_RPATH "$ORIGIN")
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
