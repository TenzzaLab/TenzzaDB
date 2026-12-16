// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED declarations for AOT-compiled TileLang TCR fused kernels.
#pragma once
#include "tqex_tl_runtime.hpp"
#include <cstddef>
#include <cstdint>

constexpr size_t kSmem_tcr_fused_filter_count_i16 = 2048;
constexpr size_t kSmem_tcr_fused_reduce_1col_i16 = 4096;
constexpr size_t kSmem_tcr_fused_reduce_2col_i16 = 8192;
constexpr size_t kSmem_tcr_fused_reduce_1col_i64_exact128 = 6144;
constexpr size_t kSmem_tcr_fused_reduce_2col_i64_exact128 = 12288;
constexpr size_t kSmem_tcr_fused_minmax_i32 = 4096;
constexpr size_t kSmem_tcr_fused_distinct_insert_i64 = 0;
constexpr size_t kSmem_tcr_fused_bloom2_mark_pair = 0;
constexpr size_t kSmem_tcr_fused_string_hash_batch = 0;
constexpr size_t kSmem_tcr_fused_extract_host_and_len = 0;
constexpr size_t kSmem_tcr_fused_contains_count = 2128;
constexpr size_t kSmem_tcr_fused_contains_mask = 1104;
constexpr size_t kSmem_tcr_fused_fsst_contains_count = 4608;
constexpr size_t kSmem_tcr_fused_fsst_strlen_batch = 512;
constexpr size_t kSmem_tcr_fused_fsst_decode_batch = 2560;
constexpr size_t kSmem_tcr_res_filter_count_i8 = 2048;
constexpr size_t kSmem_tcr_res_reduce_1col_i8 = 4096;
constexpr size_t kSmem_tcr_res_reduce_2col_i8_i16 = 8192;
constexpr size_t kSmem_tcr_res_reduce_1col_i32 = 4096;
constexpr size_t kSmem_tcr_res_dense_count_i8 = 1024;
constexpr size_t kSmem_tcr_res_dense_len_avg_i32 = 0;
constexpr size_t kSmem_tcr_res_dict_count_u32 = 0;
constexpr size_t kSmem_tcr_res_dict_contains_bits = 352;
constexpr size_t kSmem_tcr_res_dict_bitmask_count = 2048;
constexpr size_t kSmem_tcr_res_fsst_contains_mask = 2432;
constexpr size_t kSmem_tl_expr_cond_affine_f64 = 4096;
constexpr size_t kSmem_tl_expr_date_trunc_min_i64 = 0;
constexpr size_t kSmem_tl_expr_decimal_revenue_i64 = 6144;

#ifdef TQEX_GPU_BACKEND_ROCM
extern "C" __global__ void tcr_fused_filter_count_i16_kernel(int64_t* __restrict__ OutCount, uchar* __restrict__ Valid, short* __restrict__ Values, int CmpVal, int HasValid, int N, int PredMode);
extern "C" __global__ void tcr_fused_reduce_1col_i16_kernel(int64_t* __restrict__ Out, uchar* __restrict__ Valid, short* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_fused_reduce_2col_i16_kernel(short* __restrict__ Col0, short* __restrict__ Col1, int64_t* __restrict__ Out, uchar* __restrict__ ValidMask, int HasValid, int N);
extern "C" __global__ void tcr_fused_reduce_1col_i64_exact128_kernel(int64_t* __restrict__ Out, uchar* __restrict__ Valid, int64_t* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_fused_reduce_2col_i64_exact128_kernel(int64_t* __restrict__ Col0, int64_t* __restrict__ Col1, int64_t* __restrict__ Out, uchar* __restrict__ Valid, int HasValid, int N);
extern "C" __global__ void tcr_fused_minmax_i32_kernel(int64_t* __restrict__ OutCount, int* __restrict__ OutMinMax, uchar* __restrict__ Valid, int* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_fused_distinct_insert_i64_kernel(uint64_t* __restrict__ OutCount, uint* __restrict__ OutRetry, uint64_t* __restrict__ Table, uchar* __restrict__ Valid, int64_t* __restrict__ Values, int Cap, uint CapMask, int HasValid, int N);
extern "C" __global__ void tcr_fused_bloom2_mark_pair_kernel(uint* __restrict__ BloomA, uint* __restrict__ BloomB, int64_t* __restrict__ K0, int64_t* __restrict__ K1, uchar* __restrict__ Valid, uint BucketMask, int HasValid, int N, int Words);
extern "C" __global__ void tcr_fused_string_hash_batch_kernel(uchar* __restrict__ Bytes, uint* __restrict__ Ends, uint64_t* __restrict__ OutHash, int B, int N);
extern "C" __global__ void tcr_fused_extract_host_and_len_kernel(uchar* __restrict__ Bytes, uchar* __restrict__ CapSpec, uint* __restrict__ Ends, uint* __restrict__ OutKeyBegin, uint* __restrict__ OutKeyEnd, uint64_t* __restrict__ OutKeyHash, uint* __restrict__ OutLen, uint64_t* __restrict__ OutMinPfx, int B, int ByteLength, int DoHostExtract, int N);
extern "C" __global__ void tcr_fused_contains_count_kernel(uchar* __restrict__ Bytes, uint* __restrict__ Ends, int64_t* __restrict__ OutCount, uchar* __restrict__ PatBytes, uchar* __restrict__ PatShift, uint* __restrict__ Weights, int B, int N, int Negate, int PatLen);
extern "C" __global__ void tcr_fused_contains_mask_kernel(uchar* __restrict__ Bytes, uint* __restrict__ Ends, uchar* __restrict__ OutFlags, int* __restrict__ OutMatchCount, uchar* __restrict__ PatBytes, uchar* __restrict__ PatShift, uchar* __restrict__ Valid, int B, int HasValid, int N, int Negate, int PatLen);
extern "C" __global__ void tcr_fused_fsst_contains_count_kernel(uint* __restrict__ BlkRowEnd, uint* __restrict__ BlkRowStart, uint* __restrict__ BlkSeg, uchar* __restrict__ CBytes, uint* __restrict__ CLens, uint* __restrict__ COffs, int64_t* __restrict__ OutCount, uchar* __restrict__ PatBytes, uchar* __restrict__ PatShift, uchar* __restrict__ SymLen, uint64_t* __restrict__ SymTable, uint* __restrict__ Weights, int B, int CB, int N, int Negate, int PatLen, int S);
extern "C" __global__ void tcr_fused_fsst_strlen_batch_kernel(uint* __restrict__ BlkRowEnd, uint* __restrict__ BlkRowStart, uint* __restrict__ BlkSeg, uchar* __restrict__ CBytes, uint* __restrict__ CLens, uint* __restrict__ COffs, uint* __restrict__ OutLens, uchar* __restrict__ SymLen, int B, int CB, int N, int S);
extern "C" __global__ void tcr_fused_fsst_decode_batch_kernel(uint* __restrict__ BlkRowEnd, uint* __restrict__ BlkRowStart, uint* __restrict__ BlkSeg, uchar* __restrict__ CBytes, uint* __restrict__ CLens, uint* __restrict__ COffs, uchar* __restrict__ OutBytes, uint* __restrict__ OutEnds, uchar* __restrict__ SymLen, uint64_t* __restrict__ SymTable, int B, int CB, int N, int OB, int S);
extern "C" __global__ void tcr_res_filter_count_i8_kernel(int64_t* __restrict__ OutCount, uchar* __restrict__ Valid, signed char* __restrict__ Values, int CmpVal, int HasValid, int N, int PredMode);
extern "C" __global__ void tcr_res_reduce_1col_i8_kernel(int64_t* __restrict__ Out, uchar* __restrict__ Valid, signed char* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_res_reduce_2col_i8_i16_kernel(signed char* __restrict__ Col0, short* __restrict__ Col1, int64_t* __restrict__ Out, uchar* __restrict__ Valid0, uchar* __restrict__ Valid1, int HasValid0, int HasValid1, int N);
extern "C" __global__ void tcr_res_reduce_1col_i32_kernel(int64_t* __restrict__ Out, uchar* __restrict__ Valid, int* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_res_dense_count_i8_kernel(uint64_t* __restrict__ OutHist, uchar* __restrict__ Valid, signed char* __restrict__ Values, int CmpVal, int FilterNe, int HasValid, int N);
extern "C" __global__ void tcr_res_dense_len_avg_i32_kernel(int* __restrict__ Keys, ushort* __restrict__ Lens, uint64_t* __restrict__ OutCount, uint64_t* __restrict__ OutLenSum, int FilterNonEmpty, int MinKey, int N, int S);
extern "C" __global__ void tcr_res_dict_count_u32_kernel(uint* __restrict__ Codes, uint* __restrict__ OutCount, int N, int U1);
extern "C" __global__ void tcr_res_dict_contains_bits_kernel(uchar* __restrict__ DictBytes, uint* __restrict__ DictLen, uint* __restrict__ DictOff, uint* __restrict__ OutBits, uchar* __restrict__ PatBytes, uchar* __restrict__ Shift256, int B, int NW, int NumUnique, int PatLen, int U1);
extern "C" __global__ void tcr_res_dict_bitmask_count_kernel(uint* __restrict__ Codes, uint* __restrict__ MatchBits, int64_t* __restrict__ OutCount, int N, int NW, int Negate);
extern "C" __global__ void tcr_res_fsst_contains_mask_kernel(uint* __restrict__ BlkRowEnd, uint* __restrict__ BlkRowStart, uint* __restrict__ BlkSeg, uchar* __restrict__ CBytes, uint* __restrict__ CLens, uint* __restrict__ COffs, uint* __restrict__ OutCount, uint* __restrict__ OutRowIds, uchar* __restrict__ PatBytes, uchar* __restrict__ PatShift, uint* __restrict__ RowIds, uchar* __restrict__ SymLen, uint64_t* __restrict__ SymTable, int B, int CB, int MO, uint MaxOut, int N, int Negate, int PatLen, int S);
extern "C" __global__ void tl_expr_cond_affine_f64_kernel(uchar* __restrict__ Cond, uint64_t* __restrict__ CondValid, int64_t* __restrict__ OutCount, double* __restrict__ OutSum, double* __restrict__ OutVals, double* __restrict__ X, uint64_t* __restrict__ XValid, double CoeffA, double CoeffB, int HasCondValid, int HasXValid, int N, int NW, int WriteOut);
extern "C" __global__ void tl_expr_date_trunc_min_i64_kernel(int64_t* __restrict__ OutTrunc, int64_t* __restrict__ Timestamps, uint64_t* __restrict__ ValidBits, int HasValid, int N, int NW);
extern "C" __global__ void tl_expr_decimal_revenue_i64_kernel(uint64_t* __restrict__ DiscValid, int64_t* __restrict__ Discount, uint* __restrict__ OutOverflow, int64_t* __restrict__ OutProd, int64_t* __restrict__ OutSum, int64_t* __restrict__ Price, uint64_t* __restrict__ PriceValid, int HasDiscValid, int HasPriceValid, int N, int NW, int64_t Scale, int WriteOut);
#else
extern "C" __global__ void tcr_fused_filter_count_i16_kernel(int64_t* __restrict__ OutCount, const uchar* __restrict__ Valid, const short* __restrict__ Values, int CmpVal, int HasValid, int N, int PredMode);
extern "C" __global__ void tcr_fused_reduce_1col_i16_kernel(int64_t* __restrict__ Out, const uchar* __restrict__ Valid, const short* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_fused_reduce_2col_i16_kernel(const short* __restrict__ Col0, const short* __restrict__ Col1, int64_t* __restrict__ Out, const uchar* __restrict__ ValidMask, int HasValid, int N);
extern "C" __global__ void tcr_fused_reduce_1col_i64_exact128_kernel(int64_t* __restrict__ Out, const uchar* __restrict__ Valid, const int64_t* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_fused_reduce_2col_i64_exact128_kernel(const int64_t* __restrict__ Col0, const int64_t* __restrict__ Col1, int64_t* __restrict__ Out, const uchar* __restrict__ Valid, int HasValid, int N);
extern "C" __global__ void tcr_fused_minmax_i32_kernel(int64_t* __restrict__ OutCount, int* __restrict__ OutMinMax, const uchar* __restrict__ Valid, const int* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_fused_distinct_insert_i64_kernel(uint64_t* __restrict__ OutCount, uint* __restrict__ OutRetry, uint64_t* __restrict__ Table, const uchar* __restrict__ Valid, const int64_t* __restrict__ Values, int Cap, uint CapMask, int HasValid, int N);
extern "C" __global__ void tcr_fused_bloom2_mark_pair_kernel(uint* __restrict__ BloomA, uint* __restrict__ BloomB, const int64_t* __restrict__ K0, const int64_t* __restrict__ K1, const uchar* __restrict__ Valid, uint BucketMask, int HasValid, int N, int Words);
extern "C" __global__ void tcr_fused_string_hash_batch_kernel(const uchar* __restrict__ Bytes, const uint* __restrict__ Ends, uint64_t* __restrict__ OutHash, int B, int N);
extern "C" __global__ void tcr_fused_extract_host_and_len_kernel(const uchar* __restrict__ Bytes, const uchar* __restrict__ CapSpec, const uint* __restrict__ Ends, uint* __restrict__ OutKeyBegin, uint* __restrict__ OutKeyEnd, uint64_t* __restrict__ OutKeyHash, uint* __restrict__ OutLen, uint64_t* __restrict__ OutMinPfx, int B, int ByteLength, int DoHostExtract, int N);
extern "C" __global__ void tcr_fused_contains_count_kernel(const uchar* __restrict__ Bytes, const uint* __restrict__ Ends, int64_t* __restrict__ OutCount, const uchar* __restrict__ PatBytes, const uchar* __restrict__ PatShift, const uint* __restrict__ Weights, int B, int N, int Negate, int PatLen);
extern "C" __global__ void tcr_fused_contains_mask_kernel(const uchar* __restrict__ Bytes, const uint* __restrict__ Ends, uchar* __restrict__ OutFlags, int* __restrict__ OutMatchCount, const uchar* __restrict__ PatBytes, const uchar* __restrict__ PatShift, const uchar* __restrict__ Valid, int B, int HasValid, int N, int Negate, int PatLen);
extern "C" __global__ void tcr_fused_fsst_contains_count_kernel(const uint* __restrict__ BlkRowEnd, const uint* __restrict__ BlkRowStart, const uint* __restrict__ BlkSeg, const uchar* __restrict__ CBytes, const uint* __restrict__ CLens, const uint* __restrict__ COffs, int64_t* __restrict__ OutCount, const uchar* __restrict__ PatBytes, const uchar* __restrict__ PatShift, const uchar* __restrict__ SymLen, const uint64_t* __restrict__ SymTable, const uint* __restrict__ Weights, int B, int CB, int N, int Negate, int PatLen, int S);
extern "C" __global__ void tcr_fused_fsst_strlen_batch_kernel(const uint* __restrict__ BlkRowEnd, const uint* __restrict__ BlkRowStart, const uint* __restrict__ BlkSeg, const uchar* __restrict__ CBytes, const uint* __restrict__ CLens, const uint* __restrict__ COffs, uint* __restrict__ OutLens, const uchar* __restrict__ SymLen, int B, int CB, int N, int S);
extern "C" __global__ void tcr_fused_fsst_decode_batch_kernel(const uint* __restrict__ BlkRowEnd, const uint* __restrict__ BlkRowStart, const uint* __restrict__ BlkSeg, const uchar* __restrict__ CBytes, const uint* __restrict__ CLens, const uint* __restrict__ COffs, uchar* __restrict__ OutBytes, const uint* __restrict__ OutEnds, const uchar* __restrict__ SymLen, const uint64_t* __restrict__ SymTable, int B, int CB, int N, int OB, int S);
extern "C" __global__ void tcr_res_filter_count_i8_kernel(int64_t* __restrict__ OutCount, const uchar* __restrict__ Valid, const signed char* __restrict__ Values, int CmpVal, int HasValid, int N, int PredMode);
extern "C" __global__ void tcr_res_reduce_1col_i8_kernel(int64_t* __restrict__ Out, const uchar* __restrict__ Valid, const signed char* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_res_reduce_2col_i8_i16_kernel(const signed char* __restrict__ Col0, const short* __restrict__ Col1, int64_t* __restrict__ Out, const uchar* __restrict__ Valid0, const uchar* __restrict__ Valid1, int HasValid0, int HasValid1, int N);
extern "C" __global__ void tcr_res_reduce_1col_i32_kernel(int64_t* __restrict__ Out, const uchar* __restrict__ Valid, const int* __restrict__ Values, int HasValid, int N);
extern "C" __global__ void tcr_res_dense_count_i8_kernel(uint64_t* __restrict__ OutHist, const uchar* __restrict__ Valid, const signed char* __restrict__ Values, int CmpVal, int FilterNe, int HasValid, int N);
extern "C" __global__ void tcr_res_dense_len_avg_i32_kernel(const int* __restrict__ Keys, const ushort* __restrict__ Lens, uint64_t* __restrict__ OutCount, uint64_t* __restrict__ OutLenSum, int FilterNonEmpty, int MinKey, int N, int S);
extern "C" __global__ void tcr_res_dict_count_u32_kernel(const uint* __restrict__ Codes, uint* __restrict__ OutCount, int N, int U1);
extern "C" __global__ void tcr_res_dict_contains_bits_kernel(const uchar* __restrict__ DictBytes, const uint* __restrict__ DictLen, const uint* __restrict__ DictOff, uint* __restrict__ OutBits, const uchar* __restrict__ PatBytes, const uchar* __restrict__ Shift256, int B, int NW, int NumUnique, int PatLen, int U1);
extern "C" __global__ void tcr_res_dict_bitmask_count_kernel(const uint* __restrict__ Codes, const uint* __restrict__ MatchBits, int64_t* __restrict__ OutCount, int N, int NW, int Negate);
extern "C" __global__ void tcr_res_fsst_contains_mask_kernel(const uint* __restrict__ BlkRowEnd, const uint* __restrict__ BlkRowStart, const uint* __restrict__ BlkSeg, const uchar* __restrict__ CBytes, const uint* __restrict__ CLens, const uint* __restrict__ COffs, uint* __restrict__ OutCount, uint* __restrict__ OutRowIds, const uchar* __restrict__ PatBytes, const uchar* __restrict__ PatShift, const uint* __restrict__ RowIds, const uchar* __restrict__ SymLen, const uint64_t* __restrict__ SymTable, int B, int CB, int MO, uint MaxOut, int N, int Negate, int PatLen, int S);
extern "C" __global__ void tl_expr_cond_affine_f64_kernel(const uchar* __restrict__ Cond, const uint64_t* __restrict__ CondValid, int64_t* __restrict__ OutCount, double* __restrict__ OutSum, double* __restrict__ OutVals, const double* __restrict__ X, const uint64_t* __restrict__ XValid, double CoeffA, double CoeffB, int HasCondValid, int HasXValid, int N, int NW, int WriteOut);
extern "C" __global__ void tl_expr_date_trunc_min_i64_kernel(int64_t* __restrict__ OutTrunc, const int64_t* __restrict__ Timestamps, const uint64_t* __restrict__ ValidBits, int HasValid, int N, int NW);
extern "C" __global__ void tl_expr_decimal_revenue_i64_kernel(const uint64_t* __restrict__ DiscValid, const int64_t* __restrict__ Discount, uint* __restrict__ OutOverflow, int64_t* __restrict__ OutProd, int64_t* __restrict__ OutSum, const int64_t* __restrict__ Price, const uint64_t* __restrict__ PriceValid, int HasDiscValid, int HasPriceValid, int N, int NW, int64_t Scale, int WriteOut);
#endif
