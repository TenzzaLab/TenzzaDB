// SPDX-License-Identifier: Apache-2.0
// Fast 4x-unrolled streaming kernels and matchers for direct flat temporal and I64-constant
// comparison programs invoked from expr_bytecode_vm.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "expr/expr_bytecode_vm.hpp"
#include "runtime/duckdb_semantics.hpp"

#include <cstdint>
#include <type_traits>

namespace tenzza::expr::vm_fast_temporal {

constexpr uint32_t kVmBlockThreads = 256u;
constexpr uint32_t kVmMaxGridBlocks = 65535u;

__device__ inline void RecordDeviceOverflow(uint32_t *d_err_flag) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    tenzza::runtime::semantics::RecordOverflowFlag(d_err_flag, 1u);
#else
    (void)d_err_flag;
#endif
}

// Wave32/wave64-safe LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        if ((word_idx << 6u) < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ int64_t FastVmLoadI64(const int64_t *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t FastVmLoadI32(const int32_t *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

template <typename OutT>
__device__ __forceinline__ OutT FastVmCastOut(uint64_t v) {
    return static_cast<OutT>(v);
}

template <>
__device__ __forceinline__ int32_t FastVmCastOut<int32_t>(uint64_t v) {
    return static_cast<int32_t>(static_cast<int64_t>(v));
}

template <>
__device__ __forceinline__ int64_t FastVmCastOut<int64_t>(uint64_t v) {
    return static_cast<int64_t>(v);
}

template <uint8_t kOp>
__device__ __forceinline__ void EvalFastTemporalOne(uint8_t src_dt, uint8_t mid_dt,
                                                    uint64_t raw_u64, uint64_t &mid_out,
                                                    bool &valid_out) {
    if constexpr (kOp == TENZZA_EOP_EXTRACT_MINUTE || kOp == TENZZA_EOP_EXTRACT_SECOND ||
                  kOp == TENZZA_EOP_EXTRACT_HOUR) {
        if (src_dt == TENZZA_DTYPE_I64) {
            const int64_t raw_i64 = static_cast<int64_t>(raw_u64);
            if (raw_i64 == INT64_MAX || raw_i64 <= -INT64_MAX) {
                valid_out = false;
                mid_out = 0ULL;
                return;
            }
            if (raw_i64 >= 0LL) {
                valid_out = true;
                const uint64_t u = static_cast<uint64_t>(raw_i64);
                uint32_t v = 0u;
                if constexpr (kOp == TENZZA_EOP_EXTRACT_MINUTE) {
                    v = static_cast<uint32_t>(u % 3600000000ULL) / 60000000u;
                } else if constexpr (kOp == TENZZA_EOP_EXTRACT_SECOND) {
                    v = static_cast<uint32_t>(u % 60000000ULL) / 1000000u;
                } else {
                    v = static_cast<uint32_t>((u % 86400000000ULL) >> 10u) / 3515625u;
                }
                mid_out = static_cast<uint64_t>(v);
                return;
            }
        }
    }
    tenzza::expr::EvalTemporal64(kOp, src_dt, mid_dt, raw_u64, mid_out, &valid_out);
}

// Direct 4x-unrolled temporal kernel for 2-op (COLUMN -> EXTRACT/DATE_TRUNC) and
// 3-op (COLUMN -> EXTRACT/DATE_TRUNC -> CAST) programs on flat columns.
template <uint8_t kOp, typename OutT>
__global__ __launch_bounds__(kVmBlockThreads) void EvalFastTemporalFixedKernel(
    tenzza::expr::ExprDeviceCol col0, uint64_t row_count, uint8_t mid_dtype, uint8_t out_dtype,
    uint8_t has_cast, OutT *__restrict__ dst_data, uint64_t *__restrict__ dst_valid,
    uint32_t *__restrict__ d_flags) {
#if !(defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
    __shared__ uint8_t s_valid[kVmBlockThreads];
#endif

    constexpr uint32_t kUnroll = 4u;
    constexpr uint64_t kIterRows = static_cast<uint64_t>(kVmBlockThreads) * kUnroll;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kIterRows;
    const uint8_t src_dt = col0.dtype;
    const bool no_in_nulls =
        (col0.has_nulls == 0u) ||
        ((col0.valid_is_u8 != 0u) ? (col0.valid_u8 == nullptr) : (col0.valid_bits == nullptr));
    const bool direct_i64 =
        (src_dt == TENZZA_DTYPE_I64) && (col0.fixed_width == 0u || col0.fixed_width == 8u);
    const bool direct_i32 =
        (src_dt == TENZZA_DTYPE_I32) && (col0.fixed_width == 0u || col0.fixed_width == 4u);
    const auto *raw_i64_ptr = static_cast<const int64_t *>(col0.data);
    const auto *raw_i32_ptr = static_cast<const int32_t *>(col0.data);
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto *dst_valid_u32 = reinterpret_cast<uint32_t *>(dst_valid);
    const uint64_t total_valid_halves = ((row_count + 63ULL) >> 6u) << 1u;
#endif

    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kIterRows; block_row < row_count;
         block_row += block_stride) {
        uint8_t vflag[kUnroll];
        #pragma unroll
        for (uint32_t u = 0u; u < kUnroll; ++u) {
            vflag[u] = 0u;
            const uint64_t row = block_row + static_cast<uint64_t>(u) * kVmBlockThreads + tid;
            if (row < row_count) {
                uint64_t raw_u64 = 0ULL;
                bool in_valid = true;
                if (no_in_nulls && direct_i64) {
                    raw_u64 = static_cast<uint64_t>(FastVmLoadI64(raw_i64_ptr + row));
                } else if (no_in_nulls && direct_i32) {
                    raw_u64 =
                        static_cast<uint64_t>(static_cast<int64_t>(FastVmLoadI32(raw_i32_ptr + row)));
                } else {
                    tenzza::expr::LoadScalar64FromCol(col0, row, raw_u64, in_valid);
                }
                if (!in_valid) {
                    dst_data[row] = static_cast<OutT>(0);
                    local_null = 1u;
                } else {
                    uint64_t mid_u64 = 0ULL;
                    bool tv = true;
                    EvalFastTemporalOne<kOp>(src_dt, mid_dtype, raw_u64, mid_u64, tv);
                    if (!tv) {
                        dst_data[row] = static_cast<OutT>(0);
                        local_null = 1u;
                    } else {
                        uint64_t out_u64 = mid_u64;
                        bool overflow = false;
                        if (has_cast != 0u) {
                            tenzza::expr::EvalCast64(mid_dtype, out_dtype, mid_u64, out_u64, overflow);
                        }
                        if (overflow) {
                            local_overflow = 1u;
                            dst_data[row] = static_cast<OutT>(0);
                        } else {
                            dst_data[row] = FastVmCastOut<OutT>(out_u64);
                            vflag[u] = 1u;
                        }
                    }
                }
            }
        }
        if (dst_valid != nullptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            #pragma unroll
            for (uint32_t u = 0u; u < kUnroll; ++u) {
                const uint32_t m32 = __ballot_sync(0xFFFFFFFFu, vflag[u] != 0u);
                if ((tid & 31u) == 0u) {
                    const uint64_t hidx =
                        ((block_row + static_cast<uint64_t>(u) * kVmBlockThreads) >> 5u) +
                        (tid >> 5u);
                    if (hidx < total_valid_halves) {
                        dst_valid_u32[hidx] = m32;
                    }
                }
            }
#else
            #pragma unroll
            for (uint32_t u = 0u; u < kUnroll; ++u) {
                const uint64_t tile_row = block_row + static_cast<uint64_t>(u) * kVmBlockThreads;
                if (tile_row < row_count) {
                    PackBlockValidBits(s_valid, vflag[u], tile_row, row_count, dst_valid);
                }
            }
#endif
        }
    }

    if (d_flags != nullptr) {
        if (local_overflow != 0u) RecordDeviceOverflow(&d_flags[0]);
        if (local_null != 0u) atomicOr(&d_flags[1], 1u);
    }
}

inline bool LaunchFastTemporalKernel(uint8_t op, const tenzza::expr::ExprDeviceCol &col0,
                                     uint64_t row_count, uint8_t mid_dtype, uint8_t out_dtype,
                                     bool has_cast, void *dst_data, uint64_t *dst_valid,
                                     uint32_t *d_flags, hipStream_t stream) {
    constexpr uint64_t kIterRows = static_cast<uint64_t>(kVmBlockThreads) * 4ULL;
    const uint64_t blocks_raw = (row_count + kIterRows - 1ULL) / kIterRows;
    const uint32_t grid = static_cast<uint32_t>(
        blocks_raw == 0ULL ? 1ULL : (blocks_raw > kVmMaxGridBlocks ? kVmMaxGridBlocks : blocks_raw));
    const uint8_t cast_u8 = has_cast ? 1u : 0u;

    auto launch_typed = [&](auto op_tag) -> bool {
        constexpr uint8_t kOp = decltype(op_tag)::value;
        if constexpr (kOp == TENZZA_EOP_DATE_TRUNC_SECOND || kOp == TENZZA_EOP_DATE_TRUNC_MINUTE ||
                      kOp == TENZZA_EOP_DATE_TRUNC_HOUR) {
            if (out_dtype != TENZZA_DTYPE_I64) return false;
            EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kVmBlockThreads, 0, stream>>>(
                col0, row_count, mid_dtype, out_dtype, cast_u8, static_cast<int64_t *>(dst_data),
                dst_valid, d_flags);
            return true;
        } else if constexpr (kOp == TENZZA_EOP_DATE_TRUNC_DAY || kOp == TENZZA_EOP_TIMESTAMP_TO_DATE ||
                             kOp == TENZZA_EOP_EXTRACT_YEAR) {
            if (out_dtype == TENZZA_DTYPE_I32) {
                EvalFastTemporalFixedKernel<kOp, int32_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int32_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TENZZA_DTYPE_I64) {
                EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int64_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            return false;
        } else if constexpr (kOp == TENZZA_EOP_EXTRACT_DOY) {
            if (out_dtype == TENZZA_DTYPE_U16) {
                EvalFastTemporalFixedKernel<kOp, uint16_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<uint16_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TENZZA_DTYPE_I32) {
                EvalFastTemporalFixedKernel<kOp, int32_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int32_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TENZZA_DTYPE_I64) {
                EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int64_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            return false;
        } else {
            if (out_dtype == TENZZA_DTYPE_U8) {
                EvalFastTemporalFixedKernel<kOp, uint8_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<uint8_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TENZZA_DTYPE_U16) {
                EvalFastTemporalFixedKernel<kOp, uint16_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<uint16_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TENZZA_DTYPE_I32) {
                EvalFastTemporalFixedKernel<kOp, int32_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int32_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TENZZA_DTYPE_I64) {
                EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kVmBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int64_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            return false;
        }
    };

    switch (op) {
    case TENZZA_EOP_EXTRACT_SECOND:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_SECOND>{});
    case TENZZA_EOP_EXTRACT_MINUTE:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_MINUTE>{});
    case TENZZA_EOP_EXTRACT_HOUR:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_HOUR>{});
    case TENZZA_EOP_EXTRACT_DAY:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_DAY>{});
    case TENZZA_EOP_EXTRACT_MONTH:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_MONTH>{});
    case TENZZA_EOP_EXTRACT_QUARTER:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_QUARTER>{});
    case TENZZA_EOP_EXTRACT_YEAR:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_YEAR>{});
    case TENZZA_EOP_EXTRACT_DOW:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_DOW>{});
    case TENZZA_EOP_EXTRACT_DOY:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_DOY>{});
    case TENZZA_EOP_EXTRACT_WEEK:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_EXTRACT_WEEK>{});
    case TENZZA_EOP_DATE_TRUNC_SECOND:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_DATE_TRUNC_SECOND>{});
    case TENZZA_EOP_DATE_TRUNC_MINUTE:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_DATE_TRUNC_MINUTE>{});
    case TENZZA_EOP_DATE_TRUNC_HOUR:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_DATE_TRUNC_HOUR>{});
    case TENZZA_EOP_DATE_TRUNC_DAY:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_DATE_TRUNC_DAY>{});
    case TENZZA_EOP_TIMESTAMP_TO_DATE:
        return launch_typed(std::integral_constant<uint8_t, TENZZA_EOP_TIMESTAMP_TO_DATE>{});
    default:
        return false;
    }
}

// Fast 4x-unrolled streaming predicate kernel for non-null 3-op (COLUMN(I64), CONSTANT,
// EQ/NEQ/LT/LE/GT/GE -> BOOL) programs.
__global__ __launch_bounds__(kVmBlockThreads) void EvalFastCmpI64ConstNoNullKernel(
    const int64_t *__restrict__ src, uint64_t row_count, uint8_t cmp_op, int64_t rhs,
    uint8_t *__restrict__ dst_bool, uint64_t *__restrict__ dst_valid) {
    constexpr uint64_t kIterRows = static_cast<uint64_t>(kVmBlockThreads) * 4ULL;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kIterRows;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kIterRows; block_row < row_count;
         block_row += block_stride) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint64_t row = block_row + static_cast<uint64_t>(u) * kVmBlockThreads + tid;
            if (row < row_count) {
                const int64_t v = FastVmLoadI64(src + row);
                bool res = false;
                switch (cmp_op) {
                case TENZZA_EOP_EQUAL: res = (v == rhs); break;
                case TENZZA_EOP_NOT_EQUAL: res = (v != rhs); break;
                case TENZZA_EOP_LESS_THAN: res = (v < rhs); break;
                case TENZZA_EOP_LESS_THAN_OR_EQUAL: res = (v <= rhs); break;
                case TENZZA_EOP_GREATER_THAN: res = (v > rhs); break;
                case TENZZA_EOP_GREATER_THAN_OR_EQUAL: res = (v >= rhs); break;
                default: break;
                }
                dst_bool[row] = res ? 1u : 0u;
            }
        }
        if (dst_valid != nullptr && tid < 16u) {
            const uint64_t word_idx = (block_row >> 6u) + tid;
            const uint64_t word_base = word_idx << 6u;
            if (word_base < row_count) {
                const uint64_t rem = row_count - word_base;
                dst_valid[word_idx] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
            }
        }
    }
}

inline bool TryMatchFastCmpI64ConstProgram(const TenzzaExprProgramDesc *prog,
                                           const tenzza::expr::ExprProgramMeta &meta,
                                           uint32_t num_inputs, uint8_t &col_idx_out,
                                           uint8_t &cmp_op_out, int64_t &rhs_out) {
    if (meta.uses_varchar != 0u || meta.uses_string_preds != 0u) return false;
    if (prog->num_instructions != 3u || prog->output_dtype != TENZZA_DTYPE_BOOL) return false;
    const TenzzaExprInstr &i0 = prog->instructions[0];
    const TenzzaExprInstr &i1 = prog->instructions[1];
    const TenzzaExprInstr &i2 = prog->instructions[2];
    if (i2.dst_reg != prog->output_reg) return false;
    const uint8_t op = i2.opcode;
    if (op != TENZZA_EOP_EQUAL && op != TENZZA_EOP_NOT_EQUAL && op != TENZZA_EOP_LESS_THAN &&
        op != TENZZA_EOP_LESS_THAN_OR_EQUAL && op != TENZZA_EOP_GREATER_THAN &&
        op != TENZZA_EOP_GREATER_THAN_OR_EQUAL) {
        return false;
    }
    const TenzzaExprInstr *col_i = nullptr;
    const TenzzaExprInstr *cst_i = nullptr;
    if (i0.opcode == TENZZA_EOP_COLUMN && i1.opcode == TENZZA_EOP_CONSTANT) {
        col_i = &i0;
        cst_i = &i1;
    } else if (i1.opcode == TENZZA_EOP_COLUMN && i0.opcode == TENZZA_EOP_CONSTANT) {
        col_i = &i1;
        cst_i = &i0;
    } else {
        return false;
    }
    if (col_i->src0_reg >= num_inputs || col_i->result_type != TENZZA_DTYPE_I64 ||
        cst_i->result_type != TENZZA_DTYPE_I64 ||
        (cst_i->flags & tenzza::expr::kInstrFlagConstNull) != 0u) {
        return false;
    }
    uint8_t eff_op = op;
    if (i2.src0_reg == col_i->dst_reg && i2.src1_reg == cst_i->dst_reg) {
        eff_op = op;
    } else if (i2.src0_reg == cst_i->dst_reg && i2.src1_reg == col_i->dst_reg) {
        if (op == TENZZA_EOP_LESS_THAN) eff_op = TENZZA_EOP_GREATER_THAN;
        else if (op == TENZZA_EOP_LESS_THAN_OR_EQUAL) eff_op = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
        else if (op == TENZZA_EOP_GREATER_THAN) eff_op = TENZZA_EOP_LESS_THAN;
        else if (op == TENZZA_EOP_GREATER_THAN_OR_EQUAL) eff_op = TENZZA_EOP_LESS_THAN_OR_EQUAL;
    } else {
        return false;
    }
    col_idx_out = col_i->src0_reg;
    cmp_op_out = eff_op;
    rhs_out = cst_i->imm_i64;
    return true;
}

inline bool TryMatchFastTemporalProgram(const TenzzaExprProgramDesc *prog,
                                        const tenzza::expr::ExprProgramMeta &meta,
                                        uint32_t num_inputs, uint8_t &col_idx_out, uint8_t &op_out,
                                        uint8_t &mid_dtype_out, uint8_t &out_dtype_out,
                                        bool &has_cast_out) {
    if (meta.uses_varchar != 0u || meta.uses_string_preds != 0u) return false;
    const uint16_t n_ins = prog->num_instructions;
    if (n_ins != 2u && n_ins != 3u && n_ins != 4u && n_ins != 5u) return false;
    const TenzzaExprInstr &ins0 = prog->instructions[0];
    const TenzzaExprInstr &ins1 = prog->instructions[1];
    if (ins0.opcode != TENZZA_EOP_COLUMN || ins0.src0_reg >= num_inputs) return false;
    if (ins0.result_type != TENZZA_DTYPE_I64 && ins0.result_type != TENZZA_DTYPE_I32) return false;
    if (ins1.src0_reg != ins0.dst_reg) return false;
    if (ins1.result_type != TENZZA_DTYPE_I32 && ins1.result_type != TENZZA_DTYPE_I64) return false;

    const uint8_t op = ins1.opcode;
    const bool op_supported =
        (op == TENZZA_EOP_EXTRACT_SECOND || op == TENZZA_EOP_EXTRACT_MINUTE ||
         op == TENZZA_EOP_EXTRACT_HOUR || op == TENZZA_EOP_EXTRACT_DAY ||
         op == TENZZA_EOP_EXTRACT_MONTH || op == TENZZA_EOP_EXTRACT_QUARTER ||
         op == TENZZA_EOP_EXTRACT_YEAR || op == TENZZA_EOP_EXTRACT_DOW ||
         op == TENZZA_EOP_EXTRACT_DOY || op == TENZZA_EOP_EXTRACT_WEEK ||
         op == TENZZA_EOP_DATE_TRUNC_SECOND || op == TENZZA_EOP_DATE_TRUNC_MINUTE ||
         op == TENZZA_EOP_DATE_TRUNC_HOUR || op == TENZZA_EOP_DATE_TRUNC_DAY ||
         op == TENZZA_EOP_TIMESTAMP_TO_DATE);
    if (!op_supported) return false;

    bool has_cast = false;
    uint8_t out_dt = ins1.result_type;
    if (n_ins == 2u) {
        if (ins1.dst_reg != prog->output_reg) return false;
    } else if (n_ins == 3u) {
        const TenzzaExprInstr &ins2 = prog->instructions[2];
        if (ins2.opcode != TENZZA_EOP_CAST || (ins2.flags & tenzza::expr::cast::kLogicalCast) ||
            ins2.src0_reg != ins1.dst_reg || ins2.dst_reg != prog->output_reg) {
            return false;
        }
        has_cast = true;
        out_dt = ins2.result_type;
    } else {
        const TenzzaExprInstr &ins2 = prog->instructions[2];
        const TenzzaExprInstr &ins3 = prog->instructions[3];
        if (ins2.opcode != TENZZA_EOP_CONSTANT ||
            (ins2.flags & tenzza::expr::kInstrFlagConstNull) != 0u ||
            ins2.result_type != ins1.result_type || ins2.imm_i64 != 0LL) {
            return false;
        }
        const bool is_sub0 = (ins3.opcode == TENZZA_EOP_SUBTRACT && ins3.src0_reg == ins1.dst_reg &&
                              ins3.src1_reg == ins2.dst_reg);
        const bool is_add0 =
            (ins3.opcode == TENZZA_EOP_ADD &&
             ((ins3.src0_reg == ins1.dst_reg && ins3.src1_reg == ins2.dst_reg) ||
              (ins3.src1_reg == ins1.dst_reg && ins3.src0_reg == ins2.dst_reg)));
        if ((!is_sub0 && !is_add0) || ins3.aux_u8 != 0u || ins3.result_type != ins1.result_type) {
            return false;
        }
        if (n_ins == 4u) {
            if (ins3.dst_reg != prog->output_reg) return false;
        } else {
            const TenzzaExprInstr &ins4 = prog->instructions[4];
            if (ins4.opcode != TENZZA_EOP_CAST || (ins4.flags & tenzza::expr::cast::kLogicalCast) ||
                ins4.src0_reg != ins3.dst_reg || ins4.dst_reg != prog->output_reg) {
                return false;
            }
            has_cast = true;
            out_dt = ins4.result_type;
        }
    }

    if (op == TENZZA_EOP_DATE_TRUNC_SECOND || op == TENZZA_EOP_DATE_TRUNC_MINUTE ||
        op == TENZZA_EOP_DATE_TRUNC_HOUR) {
        if (out_dt != TENZZA_DTYPE_I64) return false;
    } else if (op == TENZZA_EOP_DATE_TRUNC_DAY || op == TENZZA_EOP_TIMESTAMP_TO_DATE ||
               op == TENZZA_EOP_EXTRACT_YEAR) {
        if (out_dt != TENZZA_DTYPE_I32 && out_dt != TENZZA_DTYPE_I64) return false;
    } else if (op == TENZZA_EOP_EXTRACT_DOY) {
        if (out_dt != TENZZA_DTYPE_U16 && out_dt != TENZZA_DTYPE_I32 && out_dt != TENZZA_DTYPE_I64) {
            return false;
        }
    } else {
        if (out_dt != TENZZA_DTYPE_U8 && out_dt != TENZZA_DTYPE_U16 && out_dt != TENZZA_DTYPE_I32 &&
            out_dt != TENZZA_DTYPE_I64) {
            return false;
        }
    }

    col_idx_out = ins0.src0_reg;
    op_out = op;
    mid_dtype_out = ins1.result_type;
    out_dtype_out = out_dt;
    has_cast_out = has_cast;
    return true;
}

} // namespace tenzza::expr::vm_fast_temporal
