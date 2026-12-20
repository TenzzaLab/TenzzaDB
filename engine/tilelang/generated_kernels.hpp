// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED declarations for AOT-compiled TileLang fused kernels.
#ifndef TENZZA_TL_GENERATED_KERNELS_HPP
#define TENZZA_TL_GENERATED_KERNELS_HPP
#pragma once
#include "tl_runtime.hpp"
#include <cstddef>
#include <cstdint>

constexpr size_t kSmem_tl_string_hash_batch = 0;
constexpr size_t kSmem_tl_res_dense_count_i8 = 1024;
constexpr size_t kSmem_tl_expr_cond_affine_f64 = 4096;
constexpr size_t kSmem_tl_expr_date_trunc_min_i64 = 0;
constexpr size_t kSmem_tl_expr_decimal_revenue_i64 = 6144;

#ifdef TENZZA_GPU_BACKEND_ROCM
extern "C" __global__ void tl_string_hash_batch_kernel(uchar* __restrict__ Bytes, uint* __restrict__ Ends, uint64_t* __restrict__ OutHash, int B, int N);
extern "C" __global__ void tl_res_dense_count_i8_kernel(uint64_t* __restrict__ OutHist, uchar* __restrict__ Valid, signed char* __restrict__ Values, int CmpVal, int FilterNe, int HasValid, int N);
extern "C" __global__ void tl_expr_cond_affine_f64_kernel(uchar* __restrict__ Cond, uint64_t* __restrict__ CondValid, int64_t* __restrict__ OutCount, double* __restrict__ OutSum, double* __restrict__ OutVals, double* __restrict__ X, uint64_t* __restrict__ XValid, double CoeffA, double CoeffB, int HasCondValid, int HasXValid, int N, int NW, int WriteOut);
extern "C" __global__ void tl_expr_date_trunc_min_i64_kernel(int64_t* __restrict__ OutTrunc, int64_t* __restrict__ Timestamps, uint64_t* __restrict__ ValidBits, int HasValid, int N, int NW);
extern "C" __global__ void tl_expr_decimal_revenue_i64_kernel(uint64_t* __restrict__ DiscValid, int64_t* __restrict__ Discount, uint* __restrict__ OutOverflow, int64_t* __restrict__ OutProd, int64_t* __restrict__ OutSum, int64_t* __restrict__ Price, uint64_t* __restrict__ PriceValid, int HasDiscValid, int HasPriceValid, int N, int NW, int64_t Scale, int WriteOut);
#else
extern "C" __global__ void tl_string_hash_batch_kernel(const uchar* __restrict__ Bytes, const uint* __restrict__ Ends, uint64_t* __restrict__ OutHash, int B, int N);
extern "C" __global__ void tl_res_dense_count_i8_kernel(uint64_t* __restrict__ OutHist, const uchar* __restrict__ Valid, const signed char* __restrict__ Values, int CmpVal, int FilterNe, int HasValid, int N);
extern "C" __global__ void tl_expr_cond_affine_f64_kernel(const uchar* __restrict__ Cond, const uint64_t* __restrict__ CondValid, int64_t* __restrict__ OutCount, double* __restrict__ OutSum, double* __restrict__ OutVals, const double* __restrict__ X, const uint64_t* __restrict__ XValid, double CoeffA, double CoeffB, int HasCondValid, int HasXValid, int N, int NW, int WriteOut);
extern "C" __global__ void tl_expr_date_trunc_min_i64_kernel(int64_t* __restrict__ OutTrunc, const int64_t* __restrict__ Timestamps, const uint64_t* __restrict__ ValidBits, int HasValid, int N, int NW);
extern "C" __global__ void tl_expr_decimal_revenue_i64_kernel(const uint64_t* __restrict__ DiscValid, const int64_t* __restrict__ Discount, uint* __restrict__ OutOverflow, int64_t* __restrict__ OutProd, int64_t* __restrict__ OutSum, const int64_t* __restrict__ Price, const uint64_t* __restrict__ PriceValid, int HasDiscValid, int HasPriceValid, int N, int NW, int64_t Scale, int WriteOut);
#endif

#endif // TENZZA_TL_GENERATED_KERNELS_HPP
