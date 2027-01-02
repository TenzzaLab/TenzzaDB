# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(tenzza_engine LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER OR "${CMAKE_CXX_COMPILER_LAUNCHER}" STREQUAL "")
    find_program(_tenzza_compiler_cache NAMES ccache sccache)
    if(_tenzza_compiler_cache)
        message(STATUS "Tenzza compiler cache enabled: ${_tenzza_compiler_cache}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${_tenzza_compiler_cache}")
    endif()
endif()

set(TENZZA_CXX_STANDARD "20" CACHE STRING "C++ standard for host compilation (20 or 23)")
set_property(CACHE TENZZA_CXX_STANDARD PROPERTY STRINGS 20 23)
if(NOT TENZZA_CXX_STANDARD STREQUAL "20" AND
   NOT TENZZA_CXX_STANDARD STREQUAL "23")
    message(FATAL_ERROR "TENZZA_CXX_STANDARD must be 20 or 23")
endif()

set(TENZZA_GPU_BACKEND "AUTO" CACHE STRING "GPU backend (AUTO, CUDA, ROCM, or METAL)")
set_property(CACHE TENZZA_GPU_BACKEND PROPERTY STRINGS AUTO CUDA ROCM HIP METAL)
if(TENZZA_GPU_BACKEND STREQUAL "METAL" OR (APPLE AND TENZZA_GPU_BACKEND STREQUAL "AUTO"))
    include(cmake/backend_metal.cmake)
    return()
endif()
option(TENZZA_RELEASE_FATBIN "Build portable multi-SM/multi-GFX release fatbin with PTX forward compatibility" OFF)
set(TENZZA_CUDA_ARCHITECTURES "" CACHE STRING "Optional explicit semicolon-separated CUDA_ARCHITECTURES override")
set(TENZZA_HIP_ARCHITECTURES "" CACHE STRING "Optional explicit semicolon-separated HIP_ARCHITECTURES override")

function(_tenzza_normalize_cuda_archs raw_input out_var)
    set(_val "${raw_input}")
    string(REPLACE "+PTX" "" _val "${_val}")
    string(REPLACE "." "" _val "${_val}")
    string(REPLACE " " ";" _val "${_val}")
    string(REPLACE "," ";" _val "${_val}")
    string(REGEX REPLACE ";+" ";" _val "${_val}")
    string(REGEX REPLACE "^;|;$" "" _val "${_val}")
    list(REMOVE_DUPLICATES _val)
    if(NOT TENZZA_RELEASE_FATBIN)
        # Single-arch/dev builds emit native sm_XX SASS directly (<N>-real) without
        # redundant compute_XX PTX generation; TENZZA_RELEASE_FATBIN=ON retains 90-virtual.
        set(_real_val "")
        foreach(_arch ${_val})
            if(_arch MATCHES "^[0-9]+$")
                list(APPEND _real_val "${_arch}-real")
            else()
                list(APPEND _real_val "${_arch}")
            endif()
        endforeach()
        set(_val "${_real_val}")
    endif()
    set(${out_var} "${_val}" PARENT_SCOPE)
endfunction()

set(_tenzza_gpu_is_rocm OFF)
set(_tenzza_gpu_is_cuda OFF)
string(TOUPPER "${TENZZA_GPU_BACKEND}" _tenzza_gpu_backend_upper)
if(_tenzza_gpu_backend_upper STREQUAL "ROCM" OR _tenzza_gpu_backend_upper STREQUAL "HIP")
    set(_tenzza_gpu_is_rocm ON)
elseif(_tenzza_gpu_backend_upper STREQUAL "CUDA")
    set(_tenzza_gpu_is_cuda ON)
elseif(_tenzza_gpu_backend_upper STREQUAL "AUTO")
    if(DEFINED CMAKE_HIP_COMPILER AND NOT "${CMAKE_HIP_COMPILER}" STREQUAL "")
        set(_tenzza_gpu_is_rocm ON)
    elseif(DEFINED CMAKE_CUDA_COMPILER AND NOT "${CMAKE_CUDA_COMPILER}" STREQUAL "")
        set(_tenzza_gpu_is_cuda ON)
    else()
        find_program(_tenzza_nvcc_probe NAMES nvcc
            HINTS "$ENV{CUDA_HOME}/bin" "$ENV{CUDA_PATH}/bin" /usr/local/cuda/bin)
        find_program(_tenzza_hipconfig_probe NAMES hipconfig
            HINTS "$ENV{ROCM_PATH}/bin" /opt/rocm/bin)
        if(_tenzza_nvcc_probe)
            set(_tenzza_gpu_is_cuda ON)
        elseif(_tenzza_hipconfig_probe)
            set(_tenzza_gpu_is_rocm ON)
        else()
            message(FATAL_ERROR
                "No CUDA (nvcc) or ROCm (hipconfig) toolchain found. "
                "Set TENZZA_GPU_BACKEND=CUDA|ROCM or install a GPU toolkit.")
        endif()
    endif()
else()
    message(FATAL_ERROR "TENZZA_GPU_BACKEND must be AUTO, CUDA, or ROCM (got '${TENZZA_GPU_BACKEND}')")
endif()

find_package(Threads REQUIRED)

if(_tenzza_gpu_is_rocm)
    enable_language(HIP)
    find_package(hip CONFIG REQUIRED)
else()
    # Resolve target CUDA architectures before enable_language(CUDA) so CMake's
    # compiler probe uses a valid normalized SM list instead of an obsolete default.
    set(_tenzza_cuda_archs "")
    if(NOT "${TENZZA_CUDA_ARCHITECTURES}" STREQUAL "")
        _tenzza_normalize_cuda_archs("${TENZZA_CUDA_ARCHITECTURES}" _tenzza_cuda_archs)
    elseif(TENZZA_RELEASE_FATBIN)
        # Portable multi-SM release fatbin: Turing (75), Ampere (80/86), Ada (89),
        # Hopper (90-real), plus compute_90 PTX virtual target for forward compatibility.
        set(_tenzza_cuda_archs "75-real;80-real;86-real;89-real;90-real;90-virtual")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        _tenzza_normalize_cuda_archs("${CMAKE_CUDA_ARCHITECTURES}" _tenzza_cuda_archs)
    else()
        set(_tenzza_raw_cuda_archs "")
        if(DEFINED ENV{CUDA_ARCH_LIST} AND NOT "$ENV{CUDA_ARCH_LIST}" STREQUAL "")
            set(_tenzza_raw_cuda_archs "$ENV{CUDA_ARCH_LIST}")
        else()
            execute_process(
                COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _tenzza_nvsmi_cap
                RESULT_VARIABLE _tenzza_nvsmi_rc
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(_tenzza_nvsmi_rc EQUAL 0 AND NOT "${_tenzza_nvsmi_cap}" STREQUAL "")
                string(REGEX REPLACE "\r" "" _tenzza_nvsmi_cap "${_tenzza_nvsmi_cap}")
                string(REGEX REPLACE "\n+" ";" _tenzza_raw_cuda_archs "${_tenzza_nvsmi_cap}")
            endif()
        endif()
        if(NOT "${_tenzza_raw_cuda_archs}" STREQUAL "")
            _tenzza_normalize_cuda_archs("${_tenzza_raw_cuda_archs}" _tenzza_cuda_archs)
        else()
            set(_tenzza_cuda_archs "75-real;80-real;86-real;89-real;90-real;90-virtual")
        endif()
    endif()
    if(TENZZA_RELEASE_FATBIN)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
            set(CMAKE_CUDA_ARCHITECTURES "80" CACHE STRING "CUDA compiler probe architecture")
        endif()
    else()
        set(CMAKE_CUDA_ARCHITECTURES "${_tenzza_cuda_archs}" CACHE STRING "CUDA target architectures" FORCE)
    endif()
    if(NOT DEFINED CUDAToolkit_ROOT OR "${CUDAToolkit_ROOT}" STREQUAL "")
        if(DEFINED ENV{CUDA_HOME} AND EXISTS "$ENV{CUDA_HOME}/bin/nvcc")
            set(CUDAToolkit_ROOT "$ENV{CUDA_HOME}")
        elseif(DEFINED ENV{CUDA_PATH} AND EXISTS "$ENV{CUDA_PATH}/bin/nvcc")
            set(CUDAToolkit_ROOT "$ENV{CUDA_PATH}")
        elseif(EXISTS "/usr/local/cuda/bin/nvcc")
            set(CUDAToolkit_ROOT "/usr/local/cuda")
        endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

set(_tenzza_core_gpu_sources "")
set(_tenzza_mod_gpu_sources "")
set(_tenzza_mod_shared_gpu_sources "")
set(_tenzza_mod_host_sources "")
set(_tenzza_mod_compile_defs "")
set(_tenzza_mod_shared_compile_defs "")

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/gpu_sources.cmake")
file(GLOB _tenzza_mod_cmakes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/mod_*.cmake")
list(SORT _tenzza_mod_cmakes)
# Schedule the heaviest GPU kernel modules FIRST so Ninja launches the longest-running
# translation units at t = 0.0 s instead of trailing behind lightweight runtime/storage TUs.
set(_tenzza_priority_mod_names
    mod_w43.cmake
    mod_w42.cmake
    mod_window_ext.cmake
    mod_w41.cmake
    mod_agg_ext.cmake
    mod_string_ext.cmake
    mod_w35.cmake
    mod_w31.cmake
    mod_w32.cmake
    mod_w33.cmake
    mod_expr_ext.cmake
    mod_join_sip.cmake)
set(_tenzza_ordered_mod_cmakes "")
foreach(_tenzza_prio_name ${_tenzza_priority_mod_names})
    set(_tenzza_prio_path "${CMAKE_CURRENT_SOURCE_DIR}/cmake/${_tenzza_prio_name}")
    if(EXISTS "${_tenzza_prio_path}")
        list(APPEND _tenzza_ordered_mod_cmakes "${_tenzza_prio_path}")
    endif()
endforeach()
foreach(_tenzza_mod_cmake ${_tenzza_mod_cmakes})
    list(FIND _tenzza_ordered_mod_cmakes "${_tenzza_mod_cmake}" _tenzza_mod_idx)
    if(_tenzza_mod_idx EQUAL -1)
        list(APPEND _tenzza_ordered_mod_cmakes "${_tenzza_mod_cmake}")
    endif()
endforeach()
foreach(_tenzza_mod_cmake ${_tenzza_ordered_mod_cmakes})
    include("${_tenzza_mod_cmake}")
endforeach()

if(_tenzza_gpu_is_rocm)
    set(_tenzza_tl_generated_src tilelang/generated_kernels.hip)
else()
    set(_tenzza_tl_generated_src tilelang/generated_kernels.cu)
endif()

set(_tenzza_engine_gpu_sources
    ${_tenzza_mod_gpu_sources}
    ${_tenzza_mod_shared_gpu_sources}
    ${_tenzza_core_gpu_sources}
    ${_tenzza_tl_generated_src})

if(_tenzza_gpu_is_cuda)
    set(_tenzza_hip_files_as_cuda "")
    foreach(_tenzza_gpu_src ${_tenzza_engine_gpu_sources})
        if(_tenzza_gpu_src MATCHES "\.hip$")
            list(APPEND _tenzza_hip_files_as_cuda "${_tenzza_gpu_src}")
        endif()
    endforeach()
    if(_tenzza_hip_files_as_cuda)
        set_source_files_properties(${_tenzza_hip_files_as_cuda} PROPERTIES
            LANGUAGE CUDA
            COMPILE_OPTIONS "-x;cu")
    endif()
endif()

if(APPLE)
    set(_tenzza_rpath "@loader_path")
else()
    set(_tenzza_rpath "$ORIGIN")
endif()

add_library(tenzza_engine_objs OBJECT ${_tenzza_engine_gpu_sources})
target_include_directories(tenzza_engine_objs PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(tenzza_engine_objs PRIVATE
    ${_tenzza_mod_shared_compile_defs}
    ${_tenzza_mod_compile_defs})
set_target_properties(tenzza_engine_objs PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD ${TENZZA_CXX_STANDARD}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)

# Shared engine library (libtenzza_engine.so). Note: mod_jit.cmake appends
# _tenzza_mod_host_sources to tenzza_engine via cmake_language(DEFER ...).
add_library(tenzza_engine SHARED $<TARGET_OBJECTS:tenzza_engine_objs>)
target_include_directories(tenzza_engine PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(tenzza_engine PRIVATE
    ${_tenzza_mod_shared_compile_defs}
    ${_tenzza_mod_compile_defs})

set_target_properties(tenzza_engine PROPERTIES
    CXX_STANDARD ${TENZZA_CXX_STANDARD}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    BUILD_RPATH "${_tenzza_rpath}"
    INSTALL_RPATH "${_tenzza_rpath}")

# Static PIC engine archive (libtenzza_engine_static.a) for TENZZA_EMBED_ENGINE=ON builds.
# Reuses tenzza_engine_objs so heavy GPU TUs are compiled once across build + build-static.
add_library(tenzza_engine_static STATIC
    $<TARGET_OBJECTS:tenzza_engine_objs>
    ${_tenzza_mod_host_sources})
target_include_directories(tenzza_engine_static PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(tenzza_engine_static PRIVATE
    ${_tenzza_mod_shared_compile_defs}
    ${_tenzza_mod_compile_defs})

set_target_properties(tenzza_engine_static PROPERTIES
    OUTPUT_NAME "tenzza_engine_static"
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD ${TENZZA_CXX_STANDARD}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)

if(_tenzza_gpu_is_rocm)
    set(_tenzza_hip_archs "")
    if(NOT "${TENZZA_HIP_ARCHITECTURES}" STREQUAL "")
        set(_tenzza_hip_archs "${TENZZA_HIP_ARCHITECTURES}")
    elseif(TENZZA_RELEASE_FATBIN)
        set(_tenzza_hip_archs "gfx90a;gfx942;gfx1100")
    elseif(DEFINED ENV{AMDGPU_TARGETS} AND NOT "$ENV{AMDGPU_TARGETS}" STREQUAL "")
        set(_tenzza_hip_archs "$ENV{AMDGPU_TARGETS}")
    endif()
    target_link_libraries(tenzza_engine_objs PRIVATE hip::host)
    target_link_libraries(tenzza_engine PRIVATE hip::host ${CMAKE_DL_LIBS} Threads::Threads)
    target_link_libraries(tenzza_engine_static PRIVATE hip::host ${CMAKE_DL_LIBS} Threads::Threads)
    target_compile_definitions(tenzza_engine_objs PRIVATE TENZZA_GPU_BACKEND_ROCM=1)
    target_compile_definitions(tenzza_engine PRIVATE TENZZA_GPU_BACKEND_ROCM=1)
    target_compile_definitions(tenzza_engine_static PRIVATE TENZZA_GPU_BACKEND_ROCM=1)
    target_compile_options(tenzza_engine_objs PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-Wall;-Wextra;-Werror>)
    set_source_files_properties(${_tenzza_tl_generated_src} PROPERTIES
        COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-parameter>")
    set_target_properties(tenzza_engine_objs tenzza_engine tenzza_engine_static PROPERTIES
        HIP_STANDARD 20
        HIP_STANDARD_REQUIRED ON)
    if(NOT "${_tenzza_hip_archs}" STREQUAL "")
        message(STATUS "Tenzza HIP_ARCHITECTURES: ${_tenzza_hip_archs}")
        set_target_properties(tenzza_engine_objs tenzza_engine tenzza_engine_static PROPERTIES
            HIP_ARCHITECTURES "${_tenzza_hip_archs}")
    endif()

    # Compress embedded .hip_fatbin bundles when supported by the ROCm clang/HIP toolchain
    # (shrinks libtenzza_engine.so cold page-in I/O substantially with zero runtime semantics change).
    if(NOT DEFINED TENZZA_HIP_OFFLOAD_COMPRESS)
        set(_tenzza_oc_src "${CMAKE_CURRENT_BINARY_DIR}/_tenzza_check_offload_compress.hip")
        set(_tenzza_oc_obj "${CMAKE_CURRENT_BINARY_DIR}/_tenzza_check_offload_compress.o")
        file(WRITE "${_tenzza_oc_src}"
            "#include <hip/hip_runtime.h>
__global__ void _tenzza_oc_k(int *x){if(x)*x=1;}
")
        set(_tenzza_oc_arch_flag "")
        if(NOT "${_tenzza_hip_archs}" STREQUAL "")
            list(GET _tenzza_hip_archs 0 _tenzza_oc_first_arch)
            set(_tenzza_oc_arch_flag "--offload-arch=${_tenzza_oc_first_arch}")
        elseif(DEFINED CMAKE_HIP_ARCHITECTURES AND NOT "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
            list(GET CMAKE_HIP_ARCHITECTURES 0 _tenzza_oc_first_arch)
            set(_tenzza_oc_arch_flag "--offload-arch=${_tenzza_oc_first_arch}")
        endif()
        execute_process(
            COMMAND "${CMAKE_HIP_COMPILER}" -x hip ${_tenzza_oc_arch_flag}
                    --offload-compress -O2 -fPIC -c "${_tenzza_oc_src}" -o "${_tenzza_oc_obj}"
            RESULT_VARIABLE _tenzza_oc_rc
            OUTPUT_QUIET
            ERROR_QUIET)
        file(REMOVE "${_tenzza_oc_src}" "${_tenzza_oc_obj}")
        if(_tenzza_oc_rc EQUAL 0)
            set(TENZZA_HIP_OFFLOAD_COMPRESS ON CACHE BOOL "Enable --offload-compress for HIP fatbins")
        else()
            set(TENZZA_HIP_OFFLOAD_COMPRESS OFF CACHE BOOL "Enable --offload-compress for HIP fatbins")
        endif()
    endif()
    if(TENZZA_HIP_OFFLOAD_COMPRESS)
        message(STATUS "Tenzza HIP --offload-compress: enabled")
        target_compile_options(tenzza_engine_objs PRIVATE $<$<COMPILE_LANGUAGE:HIP>:--offload-compress>)
        target_link_options(tenzza_engine PRIVATE --offload-compress)
    endif()

    # Strip non-dynamic symbol/string tables (.symtab/.strtab) in Release builds while
    # preserving .dynsym and SHF_ALLOC .hip_fatbin sections for smaller cold-load I/O.
    if(CMAKE_STRIP AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_custom_command(TARGET tenzza_engine POST_BUILD
            COMMAND "${CMAKE_STRIP}" --strip-unneeded "$<TARGET_FILE:tenzza_engine>"
            COMMENT "Stripping non-dynamic symbols from libtenzza_engine.so")
    endif()
else()
    message(STATUS "Tenzza CUDA_ARCHITECTURES: ${_tenzza_cuda_archs}")

    # Probe nvcc fatbin compression support (-Xfatbin=-compress-all or --fatbin-options -compress-all)
    # to shrink .nv_fatbin storage and cold-load I/O with zero runtime semantics change.
    if(NOT DEFINED TENZZA_CUDA_FATBIN_COMPRESS)
        set(_tenzza_fc_src "${CMAKE_CURRENT_BINARY_DIR}/_tenzza_check_fatbin_compress.cu")
        set(_tenzza_fc_obj "${CMAKE_CURRENT_BINARY_DIR}/_tenzza_check_fatbin_compress.o")
        file(WRITE "${_tenzza_fc_src}"
            "__global__ void _tenzza_fc_k(int *x){if(x)*x=1;}\n")
        set(_tenzza_fc_arch_flag "")
        if(NOT "${_tenzza_cuda_archs}" STREQUAL "")
            list(GET _tenzza_cuda_archs 0 _tenzza_fc_first_arch)
            string(REGEX REPLACE "-(real|virtual)$" "" _tenzza_fc_arch_num "${_tenzza_fc_first_arch}")
            if(_tenzza_fc_arch_num MATCHES "^[0-9]+$")
                set(_tenzza_fc_arch_flag "-arch=sm_${_tenzza_fc_arch_num}")
            endif()
        endif()
        set(_tenzza_fc_ccbin_flag "")
        if(DEFINED CMAKE_CUDA_HOST_COMPILER AND NOT "${CMAKE_CUDA_HOST_COMPILER}" STREQUAL "")
            set(_tenzza_fc_ccbin_flag "-ccbin=${CMAKE_CUDA_HOST_COMPILER}")
        endif()
        execute_process(
            COMMAND "${CMAKE_CUDA_COMPILER}" ${_tenzza_fc_ccbin_flag} ${_tenzza_fc_arch_flag}
                    -Xfatbin=-compress-all -Xcompiler=-fPIC -c "${_tenzza_fc_src}" -o "${_tenzza_fc_obj}"
            RESULT_VARIABLE _tenzza_fc_rc1
            OUTPUT_QUIET
            ERROR_QUIET)
        if(_tenzza_fc_rc1 EQUAL 0)
            set(TENZZA_CUDA_FATBIN_COMPRESS ON CACHE BOOL "Enable nvcc fatbin compression")
            set(TENZZA_CUDA_FATBIN_COMPRESS_FLAGS "-Xfatbin=-compress-all" CACHE STRING "Probed nvcc fatbin compression flags")
        else()
            execute_process(
                COMMAND "${CMAKE_CUDA_COMPILER}" ${_tenzza_fc_ccbin_flag} ${_tenzza_fc_arch_flag}
                        --fatbin-options -compress-all -Xcompiler=-fPIC -c "${_tenzza_fc_src}" -o "${_tenzza_fc_obj}"
                RESULT_VARIABLE _tenzza_fc_rc2
                OUTPUT_QUIET
                ERROR_QUIET)
            if(_tenzza_fc_rc2 EQUAL 0)
                set(TENZZA_CUDA_FATBIN_COMPRESS ON CACHE BOOL "Enable nvcc fatbin compression")
                set(TENZZA_CUDA_FATBIN_COMPRESS_FLAGS "SHELL:--fatbin-options -compress-all" CACHE STRING "Probed nvcc fatbin compression flags")
            else()
                set(TENZZA_CUDA_FATBIN_COMPRESS OFF CACHE BOOL "Enable nvcc fatbin compression")
                set(TENZZA_CUDA_FATBIN_COMPRESS_FLAGS "" CACHE STRING "Probed nvcc fatbin compression flags")
            endif()
        endif()
        file(REMOVE "${_tenzza_fc_src}" "${_tenzza_fc_obj}")
    endif()

    target_include_directories(tenzza_engine_objs SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_include_directories(tenzza_engine SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_include_directories(tenzza_engine_static SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(tenzza_engine PRIVATE CUDA::cudart_static ${CMAKE_DL_LIBS} Threads::Threads rt)
    target_link_libraries(tenzza_engine_static PRIVATE CUDA::cudart_static ${CMAKE_DL_LIBS} Threads::Threads rt)
    target_compile_definitions(tenzza_engine_objs PRIVATE TENZZA_GPU_BACKEND_CUDA=1)
    target_compile_definitions(tenzza_engine PRIVATE TENZZA_GPU_BACKEND_CUDA=1)
    target_compile_definitions(tenzza_engine_static PRIVATE TENZZA_GPU_BACKEND_CUDA=1)
    target_compile_options(tenzza_engine_objs PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
    if(TENZZA_CUDA_FATBIN_COMPRESS AND NOT "${TENZZA_CUDA_FATBIN_COMPRESS_FLAGS}" STREQUAL "")
        message(STATUS "Tenzza CUDA fatbin compression: enabled (${TENZZA_CUDA_FATBIN_COMPRESS_FLAGS})")
        target_compile_options(tenzza_engine_objs PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:${TENZZA_CUDA_FATBIN_COMPRESS_FLAGS}>)
    endif()
    set_target_properties(tenzza_engine_objs tenzza_engine tenzza_engine_static PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY Static
        CUDA_ARCHITECTURES "${_tenzza_cuda_archs}")
    set_target_properties(tenzza_engine_static PROPERTIES
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)

    # Strip non-dynamic symbol/string tables (.symtab/.strtab) in Release builds while
    # preserving all 199 .dynsym exports and SHF_ALLOC .nv_fatbin sections.
    if(CMAKE_STRIP AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_custom_command(TARGET tenzza_engine POST_BUILD
            COMMAND "${CMAKE_STRIP}" --strip-unneeded "$<TARGET_FILE:tenzza_engine>"
            COMMENT "Stripping non-dynamic symbols from libtenzza_engine.so")
    endif()
endif()
