// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED declarations for AOT-compiled TileLang vector kernels.
#ifndef TENZZA_TL_GENERATED_VECTOR_KERNELS_HPP
#define TENZZA_TL_GENERATED_VECTOR_KERNELS_HPP
#pragma once
#include "tl_runtime.hpp"
#include <cstddef>
#include <cstdint>

constexpr size_t kSmem_tl_vec_l2_batch_f32 = 512;
constexpr size_t kSmem_tl_vec_cosine_ip_batch_f32 = 1536;
constexpr size_t kSmem_tl_vec_pq_adc_scan_u8 = 16384;

#ifdef TENZZA_GPU_BACKEND_ROCM
extern "C" __global__ void tl_vec_l2_batch_f32_kernel(float* __restrict__ A, float* __restrict__ B, uint64_t* __restrict__ Filter, float* __restrict__ Out, uint64_t* __restrict__ ValidA, uint64_t* __restrict__ ValidB, int Broadcast, int D, int HasFilter, int HasValidA, int HasValidB, int N, int NW);
extern "C" __global__ void tl_vec_cosine_ip_batch_f32_kernel(float* __restrict__ A, float* __restrict__ B, uint64_t* __restrict__ Filter, float* __restrict__ OutDot, float* __restrict__ OutNormA, float* __restrict__ OutNormB, uint64_t* __restrict__ ValidA, uint64_t* __restrict__ ValidB, int Broadcast, int D, int HasFilter, int HasValidA, int HasValidB, int N, int NW);
extern "C" __global__ void tl_vec_pq_adc_scan_u8_kernel(uchar* __restrict__ Codes, float* __restrict__ Lut, float* __restrict__ Out, int M, int N);
#else
extern "C" __global__ void tl_vec_l2_batch_f32_kernel(const float* __restrict__ A, const float* __restrict__ B, const uint64_t* __restrict__ Filter, float* __restrict__ Out, const uint64_t* __restrict__ ValidA, const uint64_t* __restrict__ ValidB, int Broadcast, int D, int HasFilter, int HasValidA, int HasValidB, int N, int NW);
extern "C" __global__ void tl_vec_cosine_ip_batch_f32_kernel(const float* __restrict__ A, const float* __restrict__ B, const uint64_t* __restrict__ Filter, float* __restrict__ OutDot, float* __restrict__ OutNormA, float* __restrict__ OutNormB, const uint64_t* __restrict__ ValidA, const uint64_t* __restrict__ ValidB, int Broadcast, int D, int HasFilter, int HasValidA, int HasValidB, int N, int NW);
extern "C" __global__ void tl_vec_pq_adc_scan_u8_kernel(const uchar* __restrict__ Codes, const float* __restrict__ Lut, float* __restrict__ Out, int M, int N);
#endif

#endif // TENZZA_TL_GENERATED_VECTOR_KERNELS_HPP
