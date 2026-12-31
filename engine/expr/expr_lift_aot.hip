// SPDX-License-Identifier: Apache-2.0
// Thin E1 (algebraic/RLE/dict lift) and E2 (TileLang AOT templates) orchestrators.
// General bytecode programs forward to unified StageIR / E3 VM (zero duplicate device VM).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe), ScratchArenaPool-backed.

#include "expr/expr_bytecode_vm.hpp"
#include "expr/jit_codegen/stage_launch_gpu.hpp"
#include "expr/jit_codegen/stage_runtime.hpp"
#include "tenzza_expr_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/fixed_comp_cursor.hpp"
#include "tilelang/generated_kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::expr::lift_aot {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kReduceBlocks = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxChunkRows = 1ULL << 30;
constexpr uint32_t kMaxEvalInputs = 16u;

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) { return (n + align - 1u) & ~(align - 1u); }

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1u) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || device_id < 0 || device_id >= count) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    return HipFail(hipSetDevice(device_id)) ? TENZZA_EXPR_ERR_INVALID_ARG : TENZZA_EXPR_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamScopedDeviceBuf;

struct ScratchSession {
    DefaultStreamFence fence;
    tenzza::runtime::arena_pool::ExecSlotLease lease;
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    hipStream_t stream = nullptr;

    int32_t Open(size_t dev_bytes, size_t hmeta_bytes, int32_t device_id) {
        const size_t need = std::max<size_t>(dev_bytes, 4096u);
        lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!lease || !lease.Ensure(need, std::max<size_t>(hmeta_bytes, 256u), device_id)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
        stream = lease.stream();
        if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        base = lease.d_base();
        cap = lease.d_cap();
        off = 0u;
        return TENZZA_EXPR_OK;
    }

    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr : static_cast<T *>(AllocBytes(bytes));
    }

    template <typename T>
    T *AllocZero(size_t count) {
        T *ptr = Alloc<T>(count);
        return (!ptr || HipFail(hipMemsetAsync(ptr, 0, sizeof(T) * count, stream))) ? nullptr : ptr;
    }

    template <typename T>
    bool D2H(T *h, const T *d, size_t n = 1u) {
        return !HipFail(hipMemcpyAsync(h, d, sizeof(T) * n, hipMemcpyDeviceToHost, stream));
    }

    template <typename T>
    bool H2D(T *d, const T *h, size_t n = 1u) {
        return !HipFail(hipMemcpyAsync(d, h, sizeof(T) * n, hipMemcpyHostToDevice, stream));
    }

    bool Sync() { return !HipFail(hipStreamSynchronize(stream)); }
};

inline size_t DTypeByteWidth(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
    case TENZZA_DTYPE_I128: return 16u;
    default: return 0u;
    }
}

inline bool IsScalarNumericOrBool(int32_t dt) { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL; }

inline bool IsCodeDType(int32_t dt) {
    return dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U8;
}

inline int32_t ValidateFlatView(const TenzzaColumnView *v, bool allow_i128 = false) {
    if (!v) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (v->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!IsScalarNumericOrBool(v->dtype) && !(allow_i128 && v->dtype == TENZZA_DTYPE_I128)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    return (v->row_count > 0u && !v->d_data) ? TENZZA_EXPR_ERR_INVALID_ARG : TENZZA_EXPR_OK;
}

inline int32_t ValidateScalarInputView(const TenzzaColumnView *v) {
    if (!v) return TENZZA_EXPR_ERR_INVALID_ARG;
    const bool is_fixed_ref = (v->storage_kind == TENZZA_STORAGE_FIXED_COMP_REF);
    if (v->storage_kind != TENZZA_STORAGE_FLAT && !is_fixed_ref) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (is_fixed_ref && v->store_table_hash == 0ULL) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (!IsScalarNumericOrBool(v->dtype)) return TENZZA_EXPR_ERR_UNSUPPORTED;
    return (!is_fixed_ref && v->row_count > 0u && !v->d_data) ? TENZZA_EXPR_ERR_INVALID_ARG : TENZZA_EXPR_OK;
}

inline double BitCastI64ToDouble(int64_t raw) {
    double d = 0.0;
    std::memcpy(&d, &raw, sizeof(d));
    return d;
}

inline double SignedI128ToDouble(tenzza::runtime::semantics::SignedI128 v) {
    constexpr double kTwo64 = 18446744073709551616.0;
    if (v.hi < 0) {
        if (v.hi == INT64_MIN && v.lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        tenzza::runtime::semantics::SignedI128 neg{};
        (void)tenzza::runtime::semantics::CheckedNegI128(v, neg);
        return -(static_cast<double>(static_cast<uint64_t>(neg.hi)) * kTwo64 + static_cast<double>(neg.lo));
    }
    return static_cast<double>(static_cast<uint64_t>(v.hi)) * kTwo64 + static_cast<double>(v.lo);
}

inline bool FoldSplit128(int64_t sum_hi, int64_t sum_lo, tenzza::runtime::semantics::SignedI128 &out) {
    const uint64_t u_hi = static_cast<uint64_t>(sum_hi);
    tenzza::runtime::semantics::SignedI128 hi_shifted{
        u_hi << 32u,
        static_cast<int64_t>((u_hi >> 32u) | ((sum_hi < 0) ? (~0ULL << 32u) : 0ULL)),
    };
    return tenzza::runtime::semantics::CheckedAddI128(
        hi_shifted, tenzza::runtime::semantics::MakeI128FromI64(sum_lo), out);
}

inline int32_t FinishEmpty(TenzzaColumnView *dst_out, double *h_scalar_sum_out) {
    if (h_scalar_sum_out) *h_scalar_sum_out = 0.0;
    if (dst_out) { dst_out->row_count = 0u; dst_out->has_nulls = 0u; }
    return TENZZA_EXPR_OK;
}

inline int32_t ValidateLiftProgram(const TenzzaExprProgramDesc *prog, uint32_t avail_inputs) {
    if (!prog) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (prog->collation_is_non_binary != 0u) return TENZZA_EXPR_ERR_NON_BINARY_COLLATION;
    if (prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE;
    if (prog->num_instructions == 0u || prog->num_inputs > avail_inputs || avail_inputs > kMaxEvalInputs) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if ((prog->flags & (TENZZA_EXPR_FLAG_USES_INT128 | TENZZA_EXPR_FLAG_PRODUCES_VARCHAR)) != 0u ||
        !IsScalarNumericOrBool(prog->output_dtype)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    return TENZZA_EXPR_OK;
}

// Evaluates a general scalar bytecode program via StageIR (when eligible) or canonical E3 VM
// into a StreamScopedDeviceBuf (called strictly outside any ScratchSession ArenaPool lease).
inline int32_t EvalProgramToScopedView(const TenzzaExprProgramDesc *prog,
                                       const TenzzaColumnView *inputs, uint32_t num_inputs,
                                       uint64_t eval_rows, int32_t device_id,
                                       StreamScopedDeviceBuf &buf_out,
                                       TenzzaColumnView &view_out) {
    if (const int32_t vrc = ValidateLiftProgram(prog, num_inputs); vrc != TENZZA_EXPR_OK) return vrc;
    const int32_t out_dt = static_cast<int32_t>(prog->output_dtype);
    size_t raw_val_bytes = 0u;
    if (eval_rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() - 63u) ||
        MulOverflow(static_cast<size_t>(eval_rows), DTypeByteWidth(out_dt), &raw_val_bytes)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    const size_t val_bytes = AlignUp(std::max<size_t>(1u, raw_val_bytes));
    const size_t valid_bytes = AlignUp(std::max<size_t>(1u, static_cast<size_t>((eval_rows + 63u) >> 6u)) * sizeof(uint64_t));
    if (val_bytes > std::numeric_limits<size_t>::max() - valid_bytes ||
        !buf_out.Alloc(val_bytes + valid_bytes, device_id)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    view_out = TenzzaColumnView{};
    view_out.d_data = buf_out.ptr;
    view_out.d_valid_bits = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(buf_out.ptr) + val_bytes);
    view_out.row_count = eval_rows;
    view_out.dtype = out_dt;
    view_out.storage_kind = TENZZA_STORAGE_FLAT;
    if (eval_rows == 0ULL) return TENZZA_EXPR_OK;

    TenzzaColumnView sliced[kMaxEvalInputs]{};
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        sliced[i] = inputs[i];
        if (sliced[i].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && sliced[i].store_table_rows == 0ULL) {
            sliced[i].store_table_rows = inputs[i].row_count;
        }
        sliced[i].row_count = eval_rows;
    }

    if (!tenzza::runtime::IsSpecializationsDisabledEffective(prog) &&
        eval_rows >= tenzza::jit::StageMinRowsThreshold()) {
        const int32_t jrc = tenzza::jit::TryRunStageExprProject(
            prog, sliced, num_inputs, nullptr, nullptr, 0u, /*block_for_compile=*/false,
            &view_out, device_id);
        if (jrc == TENZZA_EXPR_JIT_HIT_EXECUTED) return TENZZA_EXPR_OK;
        if (jrc < 0 && jrc != TENZZA_EXPR_JIT_COMPILE_FAILED) return jrc;
    }
    return tenzza_expr_eval_vm(prog, sliced, num_inputs, nullptr, 0u, &view_out, device_id);
}

// ---------------------------------------------------------------------------
// Portable Wave32/Wave64-Safe Thin Lift & TileLang Adapter Kernels
// ---------------------------------------------------------------------------

struct DeviceColRef {
    const void *data = nullptr;
    const uint64_t *valid_bits = nullptr;
    const uint8_t *valid_u8 = nullptr;
    int32_t dtype = TENZZA_DTYPE_I64;
    uint8_t fixed_width = 0u;
    uint8_t valid_is_u8 = 0u;
};

__device__ inline bool ColRefValid(const DeviceColRef &col, uint64_t row) {
    if (col.valid_is_u8 != 0u) return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    return tenzza::runtime::prim::BitmaskRowValid(col.valid_bits, row);
}

__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid) {
    if (!dst_valid) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        if (word_idx < ((total_rows + 63u) >> 6u)) {
            uint64_t word = 0ULL;
            const uint32_t base = tid << 6u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

__device__ inline void BlockReduceAddF64(double *s_sum, double val, double *d_out) {
    if (!d_out) return;
    const uint32_t tid = threadIdx.x;
    s_sum[tid] = val;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0.0) AtomicAdd(d_out, s_sum[0]);
}

__device__ inline uint64_t LoadRawScalar64(const void *data, int32_t dt, uint64_t row) {
    switch (dt) {
    case TENZZA_DTYPE_I8:   return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(data)[row]));
    case TENZZA_DTYPE_I16:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(data)[row]));
    case TENZZA_DTYPE_I32:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(data)[row]));
    case TENZZA_DTYPE_I64:  return static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(static_cast<const uint8_t *>(data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(static_cast<const uint16_t *>(data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(static_cast<const uint32_t *>(data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<const uint64_t *>(data)[row];
    case TENZZA_DTYPE_F32:  return static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(data)[row]));
    case TENZZA_DTYPE_F64:  return tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(data)[row]);
    case TENZZA_DTYPE_BOOL: return static_cast<const uint8_t *>(data)[row] != 0u ? 1ULL : 0ULL;
    default:                return 0ULL;
    }
}

__device__ inline uint64_t LoadColRefToReg(const DeviceColRef &col, uint64_t row) {
    if (col.fixed_width == 0u) return LoadRawScalar64(col.data, col.dtype, row);
    if (col.dtype == TENZZA_DTYPE_F32) {
        return static_cast<uint64_t>(tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(col.data)[row]));
    }
    if (col.dtype == TENZZA_DTYPE_F64) {
        return tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(col.data)[row]);
    }
    int64_t sv = 0LL;
    if (col.fixed_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
    else if (col.fixed_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
    else if (col.fixed_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
    else sv = static_cast<const int64_t *>(col.data)[row];
    if (col.dtype == TENZZA_DTYPE_BOOL) return (sv != 0LL) ? 1ULL : 0ULL;
    if (tenzza::expr::IsUnsignedIntDType(static_cast<uint8_t>(col.dtype))) {
        return static_cast<uint64_t>(sv) & tenzza::expr::UnsignedMaxFor(static_cast<uint8_t>(col.dtype));
    }
    return static_cast<uint64_t>(sv);
}

__device__ inline double LoadColRefAsDouble(const DeviceColRef &col, uint64_t row) {
    return tenzza::expr::Scalar64ToDouble(static_cast<uint8_t>(col.dtype), LoadColRefToReg(col, row));
}

__device__ inline double LoadNumericAsDouble(const void *data, int32_t dt, uint64_t row) {
    return tenzza::expr::Scalar64ToDouble(static_cast<uint8_t>(dt), LoadRawScalar64(data, dt, row));
}

__device__ inline void StoreDoubleToDst(void *data, int32_t dst_dt, uint64_t row, double dv, bool valid) {
    if (!data) return;
    const double v = valid ? dv : 0.0;
    const int64_t iv = valid ? static_cast<int64_t>(dv) : 0LL;
    const uint64_t uv = valid ? static_cast<uint64_t>(dv) : 0ULL;
    switch (dst_dt) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(data)[row] = static_cast<int8_t>(iv); break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(data)[row] = static_cast<int16_t>(iv); break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(data)[row] = static_cast<int32_t>(iv); break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(data)[row] = iv; break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(data)[row] = static_cast<uint8_t>(uv); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(data)[row] = static_cast<uint16_t>(uv); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(data)[row] = static_cast<uint32_t>(uv); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(data)[row] = uv; break;
    case TENZZA_DTYPE_F32:  static_cast<float *>(data)[row] = static_cast<float>(v); break;
    case TENZZA_DTYPE_F64:  static_cast<double *>(data)[row] = v; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(data)[row] = (valid && dv != 0.0) ? 1u : 0u; break;
    default: break;
    }
}

__global__ void LinearSumKernel(DeviceColRef col0, DeviceColRef col1, uint32_t num_cols,
                                uint64_t row_count, double *d_sum_xy, uint64_t *d_valid_cnt) {
    __shared__ double s_x[kBlockThreads], s_y[kBlockThreads];
    __shared__ uint64_t s_c[kBlockThreads];
    double lx = 0.0, ly = 0.0;
    uint64_t lc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < row_count; idx += stride) {
        if (ColRefValid(col0, idx) && (num_cols < 2u || ColRefValid(col1, idx))) {
            lx += LoadColRefAsDouble(col0, idx);
            if (num_cols == 2u) ly += LoadColRefAsDouble(col1, idx);
            ++lc;
        }
    }
    const uint32_t tid = threadIdx.x;
    s_x[tid] = lx; s_y[tid] = ly; s_c[tid] = lc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { s_x[tid] += s_x[tid + s]; s_y[tid] += s_y[tid + s]; s_c[tid] += s_c[tid + s]; }
        __syncthreads();
    }
    if (tid == 0u && s_c[0] > 0ULL) {
        AtomicAdd(&d_sum_xy[0], s_x[0]);
        if (num_cols == 2u) AtomicAdd(&d_sum_xy[1], s_y[0]);
        AtomicAdd(d_valid_cnt, s_c[0]);
    }
}

__global__ void RleWeightReduceKernel(const void *eval_vals, const uint64_t *eval_valid,
                                      int32_t eval_dt, const uint32_t *d_run_lengths,
                                      uint64_t num_runs, void *dst_data, uint64_t *dst_valid,
                                      int32_t dst_dt, double *d_sum_out, uint32_t *d_any_null) {
    __shared__ double s_sum[kBlockThreads];
    __shared__ uint8_t s_valid[kBlockThreads];
    double local_sum = 0.0;
    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < num_runs; br += grid_stride) {
        const uint64_t r = br + threadIdx.x;
        uint8_t is_valid = 0u;
        if (r < num_runs) {
            const bool ok = tenzza::runtime::prim::BitmaskRowValid(eval_valid, r);
            const double weighted = ok ? (LoadNumericAsDouble(eval_vals, eval_dt, r) * static_cast<double>(d_run_lengths[r])) : 0.0;
            if (ok) { local_sum += weighted; is_valid = 1u; }
            else if (d_any_null) AtomicOr(d_any_null, 1u);
            if (dst_data) StoreDoubleToDst(dst_data, dst_dt, r, weighted, ok);
        }
        PackBlockValidBits(s_valid, is_valid, br, num_runs, dst_valid);
    }
    BlockReduceAddF64(s_sum, local_sum, d_sum_out);
}

__global__ void RleAffineKernel(DeviceColRef col0, DeviceColRef col1, uint32_t num_cols,
                                const uint32_t *d_run_lengths, uint64_t num_runs,
                                double a, double b, double c, void *dst_data, uint64_t *dst_valid,
                                int32_t dst_dt, double *d_sum_out, uint32_t *d_any_null) {
    __shared__ double s_sum[kBlockThreads];
    __shared__ uint8_t s_valid[kBlockThreads];
    double local_sum = 0.0;
    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < num_runs; br += grid_stride) {
        const uint64_t r = br + threadIdx.x;
        uint8_t is_valid = 0u;
        if (r < num_runs) {
            const bool ok = ColRefValid(col0, r) && (num_cols < 2u || ColRefValid(col1, r));
            double weighted = 0.0;
            if (ok) {
                const double x = LoadColRefAsDouble(col0, r);
                const double y = (num_cols >= 2u) ? LoadColRefAsDouble(col1, r) : 0.0;
                weighted = (a * x + b * y + c) * static_cast<double>(d_run_lengths[r]);
                local_sum += weighted;
                is_valid = 1u;
            } else if (d_any_null) {
                AtomicOr(d_any_null, 1u);
            }
            if (dst_data) StoreDoubleToDst(dst_data, dst_dt, r, weighted, ok);
        }
        PackBlockValidBits(s_valid, is_valid, br, num_runs, dst_valid);
    }
    BlockReduceAddF64(s_sum, local_sum, d_sum_out);
}

__global__ void DictAffineDomainKernel(DeviceColRef col0, DeviceColRef col1, uint32_t num_cols,
                                       uint64_t num_unique, double a, double b, double c,
                                       void *d_dict_out, uint64_t *d_dict_valid, int32_t out_dt) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < num_unique; br += grid_stride) {
        const uint64_t u = br + threadIdx.x;
        uint8_t is_valid = 0u;
        if (u < num_unique) {
            const bool ok = ColRefValid(col0, u) && (num_cols < 2u || ColRefValid(col1, u));
            double val = 0.0;
            if (ok) {
                const double x = LoadColRefAsDouble(col0, u);
                const double y = (num_cols >= 2u) ? LoadColRefAsDouble(col1, u) : 0.0;
                val = a * x + b * y + c;
                is_valid = 1u;
            }
            StoreDoubleToDst(d_dict_out, out_dt, u, val, ok);
        }
        PackBlockValidBits(s_valid, is_valid, br, num_unique, d_dict_valid);
    }
}

__global__ void DictMapScatterKernel(const void *d_dict_vals, const uint64_t *d_dict_valid,
                                     uint64_t num_unique, DeviceColRef codes_col, uint64_t row_count,
                                     void *dst_data, uint64_t *dst_valid, int32_t out_dt,
                                     double *d_sum_out, uint32_t *d_oob, uint32_t *d_any_null) {
    __shared__ double s_sum[kBlockThreads];
    __shared__ uint8_t s_valid[kBlockThreads];
    double local_sum = 0.0;
    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count; br += grid_stride) {
        const uint64_t r = br + threadIdx.x;
        uint8_t is_valid = 0u;
        if (r < row_count) {
            bool ok = ColRefValid(codes_col, r);
            uint32_t code = 0u;
            if (ok) {
                const uint64_t raw = LoadColRefToReg(codes_col, r);
                if (codes_col.dtype == TENZZA_DTYPE_U32) {
                    code = static_cast<uint32_t>(raw);
                    if (code == ~0u) ok = false;
                } else if (codes_col.dtype == TENZZA_DTYPE_I32) {
                    const int32_t sc = static_cast<int32_t>(static_cast<int64_t>(raw));
                    if (sc < 0) ok = false; else code = static_cast<uint32_t>(sc);
                } else if (codes_col.dtype == TENZZA_DTYPE_U16) {
                    code = static_cast<uint32_t>(raw & 0xFFFFULL);
                } else {
                    code = static_cast<uint32_t>(raw & 0xFFULL);
                }
            }
            if (ok) {
                if (static_cast<uint64_t>(code) >= num_unique) { AtomicOr(d_oob, 1u); ok = false; }
                else if (!tenzza::runtime::prim::BitmaskRowValid(d_dict_valid, code)) ok = false;
            }
            if (ok) {
                is_valid = 1u;
                const uint64_t reg = LoadRawScalar64(d_dict_vals, out_dt, code);
                if (dst_data) tenzza::expr::StoreScalar64ToCol(dst_data, static_cast<uint8_t>(out_dt), r, reg);
                if (d_sum_out) local_sum += tenzza::expr::Scalar64ToDouble(static_cast<uint8_t>(out_dt), reg);
            } else {
                if (d_any_null) AtomicOr(d_any_null, 1u);
                if (dst_data) tenzza::expr::StoreScalar64ToCol(dst_data, static_cast<uint8_t>(out_dt), r, 0ULL);
            }
        }
        PackBlockValidBits(s_valid, is_valid, br, row_count, dst_valid);
    }
    BlockReduceAddF64(s_sum, local_sum, d_sum_out);
}

__global__ void ConvertToU8BoolKernel(const void *src, int32_t dt, uint64_t n, uint8_t *dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = (LoadNumericAsDouble(src, dt, i) != 0.0) ? 1u : 0u;
    }
}

__global__ void ConvertToF64Kernel(const void *src, int32_t dt, uint64_t n, double *dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = LoadNumericAsDouble(src, dt, i);
    }
}

__global__ void CondAffineValidMaskKernel(const uint8_t *cond, const uint64_t *c_valid,
                                          const uint64_t *x_valid, uint64_t n, uint64_t *dst_valid,
                                          uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < n; br += grid_stride) {
        const uint64_t r = br + threadIdx.x;
        uint8_t is_valid = 0u;
        if (r < n) {
            const bool ok = !(tenzza::runtime::prim::BitmaskRowValid(c_valid, r) && cond[r] != 0u) ||
                            tenzza::runtime::prim::BitmaskRowValid(x_valid, r);
            is_valid = ok ? 1u : 0u;
            if (!ok && d_any_null) AtomicOr(d_any_null, 1u);
        }
        PackBlockValidBits(s_valid, is_valid, br, n, dst_valid);
    }
}

__global__ void BitmaskAndOrFillKernel(const uint64_t *a_valid, const uint64_t *b_valid, uint64_t n,
                                       uint64_t *dst_valid, uint32_t *d_any_null) {
    const uint64_t nw = (n + 63u) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < nw; w += stride) {
        const uint64_t rem = n - (w << 6u);
        const uint64_t tail = (rem >= 64u) ? ~0ULL : ((1ULL << rem) - 1ULL);
        const uint64_t res = ((a_valid ? a_valid[w] : ~0ULL) & (b_valid ? b_valid[w] : ~0ULL)) & tail;
        if (dst_valid) dst_valid[w] = res;
        if (res != tail && d_any_null) AtomicOr(d_any_null, 1u);
    }
}

__global__ void ExtractYearKernel(DeviceColRef src_col, uint8_t is_date_days, uint64_t n, void *dst,
                                  int32_t dst_dt, uint64_t *dst_valid, double *d_sum_out,
                                  uint32_t *d_any_null) {
    __shared__ double s_sum[kBlockThreads];
    __shared__ uint8_t s_valid[kBlockThreads];
    double local_sum = 0.0;
    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < n; br += grid_stride) {
        const uint64_t r = br + threadIdx.x;
        uint8_t is_valid = 0u;
        if (r < n) {
            const bool ok = ColRefValid(src_col, r);
            int64_t yr = 0;
            if (ok) {
                const int64_t raw = static_cast<int64_t>(LoadColRefToReg(src_col, r));
                is_valid = 1u;
                yr = is_date_days
                         ? tenzza::runtime::semantics::ExtractYearFromDateDays(static_cast<int32_t>(raw))
                         : tenzza::runtime::semantics::ExtractYearFromTimestampMicros(raw);
                if (d_sum_out) local_sum += static_cast<double>(yr);
            } else if (d_any_null) {
                AtomicOr(d_any_null, 1u);
            }
            if (dst) {
                if (dst_dt == TENZZA_DTYPE_I64) static_cast<int64_t *>(dst)[r] = yr;
                else static_cast<int32_t *>(dst)[r] = static_cast<int32_t>(yr);
            }
        }
        PackBlockValidBits(s_valid, is_valid, br, n, dst_valid);
    }
    BlockReduceAddF64(s_sum, local_sum, d_sum_out);
}

__global__ void ReduceI64SumF64Kernel(const int64_t *vals, const uint64_t *valid, uint64_t n, double *d_sum_out) {
    __shared__ double s_sum[kBlockThreads];
    double local_sum = 0.0;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (tenzza::runtime::prim::BitmaskRowValid(valid, i)) local_sum += static_cast<double>(vals[i]);
    }
    BlockReduceAddF64(s_sum, local_sum, d_sum_out);
}

// ---------------------------------------------------------------------------
// E1 Host Orchestrators
// ---------------------------------------------------------------------------

inline int32_t ResolveLiftColRef(const TenzzaColumnView &v, uint64_t row_count, int32_t device_id,
                                 std::vector<std::shared_ptr<void>> &pins, DeviceColRef &out) {
    tenzza::expr::ExprDeviceCol dc{};
    const int32_t rc = tenzza::expr::ResolveDeviceCol(v, row_count, device_id, pins, dc);
    if (rc != TENZZA_EXPR_OK) return rc;
    out = DeviceColRef{dc.data, dc.valid_bits, dc.valid_u8, v.dtype, dc.fixed_width, dc.valid_is_u8};
    return TENZZA_EXPR_OK;
}

__global__ void FixedCompLinearSumKernel(tenzza::storage::internal::FixedCompCursorView fc,
                                         int32_t col_dtype, double *d_sum_x, uint64_t *d_cnt) {
    __shared__ double s_sum[kBlockThreads];
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    double local_sum = 0.0;
    uint64_t local_cnt = 0ULL;
    tenzza::storage::internal::FixedCompSegmentCursor cur{};

    auto raw_to_double = [&](uint64_t raw, uint8_t sw, uint8_t is_signed) -> double {
        raw = tenzza::storage::internal::cursor_detail::MaskWidthBits(raw, sw);
        if (col_dtype == TENZZA_DTYPE_F32) {
            return static_cast<double>(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw)));
        }
        if (col_dtype == TENZZA_DTYPE_F64) return tenzza::runtime::semantics::BitsToDouble(raw);
        const int64_t ext = tenzza::common::storage_views::fixed_comp::ExtendFixedRaw(raw, sw, is_signed);
        if (col_dtype == TENZZA_DTYPE_BOOL) return (ext != 0LL) ? 1.0 : 0.0;
        if (col_dtype == TENZZA_DTYPE_U8) return static_cast<double>(static_cast<uint8_t>(ext));
        if (col_dtype == TENZZA_DTYPE_U16) return static_cast<double>(static_cast<uint16_t>(ext));
        if (col_dtype == TENZZA_DTYPE_U32) return static_cast<double>(static_cast<uint32_t>(ext));
        if (col_dtype == TENZZA_DTYPE_U64) return static_cast<double>(static_cast<uint64_t>(ext));
        return static_cast<double>(ext);
    };

    auto count_valid_local = [&](const tenzza::storage::internal::FixedCompSegDesc &seg,
                                 uint32_t lb, uint32_t le) -> uint64_t {
        if (lb >= le || seg.valid_kind == TENZZA_VALID_ALL_NULL) return 0ULL;
        if (seg.valid_kind != TENZZA_VALID_BITMASK || !fc.d_valid_bits) return static_cast<uint64_t>(le - lb);
        const uint64_t *sv = fc.d_valid_bits + (seg.valid_off >> 3u);
        const uint32_t w0 = lb >> 6u, w1 = (le - 1u) >> 6u;
        uint64_t cnt = 0ULL;
        for (uint32_t w = w0; w <= w1; ++w) {
            uint64_t m = ~0ULL;
            if (w == w0) m &= (~0ULL << (lb & 63u));
            if (w == w1) { const uint32_t eb = le & 63u; if (eb != 0u) m &= ((1ULL << eb) - 1ULL); }
            cnt += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(sv[w] & m)));
        }
        return cnt;
    };

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    for (uint32_t s = 0u; s < fc.num_segs; ++s) {
        const auto &seg = fc.d_segs[s];
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || seg.valid_kind == TENZZA_VALID_ALL_NULL) continue;
        if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            const uint32_t *pfx = fc.d_rle_prefix + seg.rle_prefix_off;
            for (uint64_t r = gtid; r < static_cast<uint64_t>(seg.entry_count); r += stride) {
                const uint64_t w = count_valid_local(seg, pfx[r], pfx[r + 1u]);
                if (w != 0ULL) {
                    const uint64_t raw = tenzza::common::storage_views::fixed_comp::ReadUnalignedRawU(
                        fc.d_payload + seg.payload_off + 8u + static_cast<size_t>(r) * seg.src_width,
                        seg.src_width);
                    local_sum += raw_to_double(raw, seg.src_width, seg.is_signed) * static_cast<double>(w);
                    local_cnt += w;
                }
            }
        } else if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            constexpr uint32_t kChunk = 65536u;
            const uint64_t nc = (static_cast<uint64_t>(seg.row_count) + kChunk - 1ULL) / kChunk;
            const double cv = raw_to_double(static_cast<uint64_t>(seg.const_val), seg.src_width, seg.is_signed);
            for (uint64_t c = gtid; c < nc; c += stride) {
                const uint64_t lb64 = c * static_cast<uint64_t>(kChunk);
                const uint32_t lb = static_cast<uint32_t>(lb64);
                const uint32_t le = (lb64 + kChunk < static_cast<uint64_t>(seg.row_count))
                                        ? static_cast<uint32_t>(lb64 + kChunk)
                                        : seg.row_count;
                const uint64_t w = count_valid_local(seg, lb, le);
                if (w != 0ULL) { local_sum += cv * static_cast<double>(w); local_cnt += w; }
            }
        } else {
            for (uint64_t lr = gtid; lr < static_cast<uint64_t>(seg.row_count); lr += stride) {
                uint64_t raw = 0ULL; uint8_t sw = seg.src_width;
                if (tenzza::storage::internal::ReadFixedCompRawWithCursor(fc, seg.row_start + lr, &cur, raw, &sw)) {
                    local_sum += raw_to_double(raw, sw, seg.is_signed);
                    local_cnt += 1ULL;
                }
            }
        }
    }
    BlockReduceAddF64(s_sum, local_sum, d_sum_x);
    s_cnt[tid] = local_cnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) {
        atomicAdd(reinterpret_cast<unsigned long long *>(d_cnt), static_cast<unsigned long long>(s_cnt[0]));
    }
}

int32_t EvalLiftLinearSum(const TenzzaExprLiftSpec *spec, const TenzzaColumnView *inputs,
                          uint32_t num_inputs, TenzzaColumnView *dst_out, double *h_scalar_sum_out,
                          int32_t device_id) {
    if (!h_scalar_sum_out || !inputs || (num_inputs != 1u && num_inputs != 2u)) return TENZZA_EXPR_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (const int32_t rc = ValidateScalarInputView(&inputs[i]); rc != TENZZA_EXPR_OK) return rc;
    }
    if (num_inputs == 2u && inputs[0].row_count != inputs[1].row_count) return TENZZA_EXPR_ERR_INVALID_ARG;
    const uint64_t n = inputs[0].row_count;
    if (n == 0u) { *h_scalar_sum_out = 0.0; return TENZZA_EXPR_OK; }

    // Zero-decode GPU RLE/CONST weighted path directly over resident FIXED_COMP_REF columns.
    if (num_inputs == 1u && device_id == 0 && inputs[0].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
        inputs[0].d_indexed_row_ids == nullptr && inputs[0].dtype != TENZZA_DTYPE_VARCHAR &&
        inputs[0].dtype != TENZZA_DTYPE_I128) {
        const uint64_t ref_rows = (inputs[0].store_table_rows != 0ULL) ? inputs[0].store_table_rows : n;
        if (ref_rows == n) {
            auto entry = tenzza::storage::internal::Store().Find(
                TenzzaColKey{inputs[0].store_table_hash, ref_rows, inputs[0].store_col_idx, 0u});
            tenzza::storage::internal::FixedCompCursorView fcv{};
            if (entry && entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp &&
                entry->fixed_comp->total_rows == n &&
                tenzza::storage::internal::TryBuildFixedCompCursorView(entry->fixed_comp, fcv, true)) {
                bool has_rle_or_const = false, width_ok = true;
                for (const auto &seg : entry->fixed_comp->h_segs) {
                    if (seg.encoding != TENZZA_FIXED_SEG_CONST_ALL_NULL &&
                        seg.valid_kind != TENZZA_VALID_ALL_NULL &&
                        ((inputs[0].dtype == TENZZA_DTYPE_F32 && seg.src_width != 4u) ||
                         (inputs[0].dtype == TENZZA_DTYPE_F64 && seg.src_width != 8u))) {
                        width_ok = false; break;
                    }
                    if (seg.encoding == TENZZA_FIXED_SEG_RLE || seg.encoding == TENZZA_FIXED_SEG_CONST_VAL ||
                        seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL) {
                        has_rle_or_const = true;
                    }
                }
                if (width_ok && has_rle_or_const) {
                    ScratchSession sess;
                    if (const int32_t orc = sess.Open(4096u, 256u, device_id); orc != TENZZA_EXPR_OK) return orc;
                    double *d_sum_x = sess.AllocZero<double>(1u);
                    uint64_t *d_cnt = sess.AllocZero<uint64_t>(1u);
                    if (!d_sum_x || !d_cnt) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
                    FixedCompLinearSumKernel<<<kReduceBlocks, kBlockThreads, 0, sess.stream>>>(
                        fcv, inputs[0].dtype, d_sum_x, d_cnt);
                    auto *h_sx = reinterpret_cast<double *>(sess.lease.h_meta());
                    auto *h_cnt = reinterpret_cast<uint64_t *>(sess.lease.h_meta() + 16u);
                    if (HipFail(hipGetLastError()) || !sess.D2H(h_sx, d_sum_x) || !sess.D2H(h_cnt, d_cnt) || !sess.Sync()) {
                        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                    }
                    *h_scalar_sum_out = spec->coeff_a * (*h_sx) + spec->coeff_c * static_cast<double>(*h_cnt);
                    if (dst_out && dst_out->d_data && dst_out->dtype == TENZZA_DTYPE_F64 && dst_out->row_count == 1u) {
                        if (!sess.H2D(static_cast<double *>(dst_out->d_data), h_scalar_sum_out) || !sess.Sync()) {
                            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                        }
                    }
                    return TENZZA_EXPR_OK;
                }
            }
        }
    }

    std::vector<std::shared_ptr<void>> pins;
    DeviceColRef c0{}, c1{};
    if (const int32_t rc = ResolveLiftColRef(inputs[0], n, device_id, pins, c0); rc != TENZZA_EXPR_OK) return rc;
    if (num_inputs == 2u) {
        if (const int32_t rc = ResolveLiftColRef(inputs[1], n, device_id, pins, c1); rc != TENZZA_EXPR_OK) return rc;
    }

    ScratchSession sess;
    if (const int32_t orc = sess.Open(4096u, 256u, device_id); orc != TENZZA_EXPR_OK) return orc;
    double *d_sum_xy = sess.AllocZero<double>(2u);
    uint64_t *d_cnt = sess.AllocZero<uint64_t>(1u);
    if (!d_sum_xy || !d_cnt) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    LinearSumKernel<<<std::min(kReduceBlocks, std::max(1u, GridBlocksFor(n))), kBlockThreads, 0, sess.stream>>>(
        c0, c1, num_inputs, n, d_sum_xy, d_cnt);
    auto *h_sum_xy = reinterpret_cast<double *>(sess.lease.h_meta());
    auto *h_cnt = reinterpret_cast<uint64_t *>(sess.lease.h_meta() + 32u);
    if (HipFail(hipGetLastError()) || !sess.D2H(h_sum_xy, d_sum_xy, 2u) || !sess.D2H(h_cnt, d_cnt) || !sess.Sync()) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    *h_scalar_sum_out = spec->coeff_a * h_sum_xy[0] + (num_inputs == 2u ? spec->coeff_b * h_sum_xy[1] : 0.0) +
                        spec->coeff_c * static_cast<double>(*h_cnt);
    if (dst_out && dst_out->d_data && dst_out->dtype == TENZZA_DTYPE_F64 && dst_out->row_count == 1u) {
        if (!sess.H2D(static_cast<double *>(dst_out->d_data), h_scalar_sum_out) || !sess.Sync()) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_EXPR_OK;
}

int32_t EvalLiftRle(const TenzzaExprProgramDesc *prog, const TenzzaExprLiftSpec *spec,
                    const TenzzaColumnView *inputs, uint32_t num_inputs,
                    TenzzaColumnView *dst_out, double *h_scalar_sum_out, int32_t device_id) {
    // STRICTLY !seg_has_null-gated: fail closed on nullable RLE segments!
    if (spec->seg_has_null != 0u) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if ((!h_scalar_sum_out && !dst_out) || !inputs || num_inputs == 0u || num_inputs > kMaxEvalInputs) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (prog) {
        if (const int32_t prc = ValidateLiftProgram(prog, num_inputs); prc != TENZZA_EXPR_OK) return prc;
    } else if (num_inputs > 2u) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const uint64_t num_runs = spec->num_runs;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (const int32_t rc = ValidateScalarInputView(&inputs[i]); rc != TENZZA_EXPR_OK) return rc;
        if (inputs[i].row_count < num_runs) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (dst_out) {
        if (const int32_t rc = ValidateFlatView(dst_out); rc != TENZZA_EXPR_OK) return rc;
        if (num_runs > 0u && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (num_runs == 0u) return FinishEmpty(dst_out, h_scalar_sum_out);
    if (!spec->d_rle_run_lengths) return TENZZA_EXPR_ERR_INVALID_ARG;

    StreamScopedDeviceBuf eval_buf(device_id);
    TenzzaColumnView eval_view{};
    std::vector<std::shared_ptr<void>> pins;
    DeviceColRef c0{}, c1{};
    if (prog) {
        const int32_t erc = EvalProgramToScopedView(prog, inputs, num_inputs, num_runs, device_id,
                                                    eval_buf, eval_view);
        if (erc != TENZZA_EXPR_OK) return erc;
    } else {
        if (const int32_t rc = ResolveLiftColRef(inputs[0], num_runs, device_id, pins, c0); rc != TENZZA_EXPR_OK) return rc;
        if (num_inputs == 2u) {
            if (const int32_t rc = ResolveLiftColRef(inputs[1], num_runs, device_id, pins, c1); rc != TENZZA_EXPR_OK) return rc;
        }
    }

    ScratchSession sess;
    if (const int32_t orc = sess.Open(4096u, 256u, device_id); orc != TENZZA_EXPR_OK) return orc;
    double *d_sum = sess.AllocZero<double>(1u);
    uint32_t *d_any_null = sess.AllocZero<uint32_t>(1u);
    if (!d_sum || !d_any_null) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    const uint32_t grid = std::max(1u, GridBlocksFor(num_runs));
    if (prog) {
        RleWeightReduceKernel<<<grid, kBlockThreads, 0, sess.stream>>>(
            eval_view.d_data, eval_view.has_nulls ? eval_view.d_valid_bits : nullptr, eval_view.dtype,
            spec->d_rle_run_lengths, num_runs, dst_out ? dst_out->d_data : nullptr,
            dst_out ? dst_out->d_valid_bits : nullptr,
            dst_out ? dst_out->dtype : static_cast<int32_t>(TENZZA_DTYPE_F64),
            h_scalar_sum_out ? d_sum : nullptr, d_any_null);
    } else {
        RleAffineKernel<<<grid, kBlockThreads, 0, sess.stream>>>(
            c0, c1, num_inputs, spec->d_rle_run_lengths, num_runs, spec->coeff_a, spec->coeff_b,
            spec->coeff_c, dst_out ? dst_out->d_data : nullptr,
            dst_out ? dst_out->d_valid_bits : nullptr,
            dst_out ? dst_out->dtype : static_cast<int32_t>(TENZZA_DTYPE_F64),
            h_scalar_sum_out ? d_sum : nullptr, d_any_null);
    }
    auto *h_sum = reinterpret_cast<double *>(sess.lease.h_meta());
    auto *h_any_null = reinterpret_cast<uint32_t *>(sess.lease.h_meta() + 16u);
    if (HipFail(hipGetLastError()) || !sess.D2H(h_sum, d_sum) || !sess.D2H(h_any_null, d_any_null) || !sess.Sync()) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_scalar_sum_out) *h_scalar_sum_out = *h_sum;
    if (dst_out) { dst_out->row_count = num_runs; dst_out->has_nulls = *h_any_null ? 1u : 0u; }
    return TENZZA_EXPR_OK;
}

int32_t EvalLiftDictDomain(const TenzzaExprProgramDesc *prog, const TenzzaExprLiftSpec *spec,
                           const TenzzaColumnView *inputs, uint32_t num_inputs,
                           TenzzaColumnView *dst_out, double *h_scalar_sum_out, int32_t device_id) {
    if (!inputs || num_inputs < 2u || num_inputs > kMaxEvalInputs + 1u || (!dst_out && !h_scalar_sum_out)) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const uint32_t num_dict_cols = num_inputs - 1u;
    const TenzzaColumnView &codes_col = inputs[num_inputs - 1u];
    for (uint32_t i = 0u; i < num_dict_cols; ++i) {
        if (const int32_t rc = ValidateScalarInputView(&inputs[i]); rc != TENZZA_EXPR_OK) return rc;
        if (inputs[i].row_count != inputs[0].row_count) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (const int32_t rc = ValidateScalarInputView(&codes_col); rc != TENZZA_EXPR_OK) return rc;
    if (!IsCodeDType(codes_col.dtype)) return TENZZA_EXPR_ERR_UNSUPPORTED;

    int32_t out_dt = dst_out ? dst_out->dtype : static_cast<int32_t>(TENZZA_DTYPE_F64);
    if (prog) {
        if (const int32_t prc = ValidateLiftProgram(prog, num_dict_cols); prc != TENZZA_EXPR_OK) return prc;
        out_dt = static_cast<int32_t>(prog->output_dtype);
        if (dst_out && dst_out->dtype != out_dt) return TENZZA_EXPR_ERR_INVALID_ARG;
    } else if (num_dict_cols > 2u) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (dst_out) {
        if (const int32_t rc = ValidateFlatView(dst_out); rc != TENZZA_EXPR_OK) return rc;
        if (codes_col.row_count > 0u && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const uint64_t num_unique = inputs[0].row_count, row_count = codes_col.row_count;
    if (row_count == 0u) return FinishEmpty(dst_out, h_scalar_sum_out);

    std::vector<std::shared_ptr<void>> pins;
    DeviceColRef c_ref{}, d0{}, d1{};
    if (const int32_t rc = ResolveLiftColRef(codes_col, row_count, device_id, pins, c_ref); rc != TENZZA_EXPR_OK) {
        return rc;
    }

    StreamScopedDeviceBuf dict_eval_buf(device_id);
    TenzzaColumnView dict_eval_view{};
    if (prog) {
        const int32_t erc = EvalProgramToScopedView(prog, inputs, num_dict_cols, num_unique,
                                                    device_id, dict_eval_buf, dict_eval_view);
        if (erc != TENZZA_EXPR_OK) return erc;
    } else if (num_unique > 0u) {
        if (const int32_t rc = ResolveLiftColRef(inputs[0], num_unique, device_id, pins, d0); rc != TENZZA_EXPR_OK) return rc;
        if (num_dict_cols == 2u) {
            if (const int32_t rc = ResolveLiftColRef(inputs[1], num_unique, device_id, pins, d1); rc != TENZZA_EXPR_OK) return rc;
        }
    }

    const size_t dict_val_bytes = prog ? 0u : AlignUp(std::max<size_t>(1u, static_cast<size_t>(num_unique) * DTypeByteWidth(out_dt)));
    const size_t dict_valid_bytes = prog ? 0u : AlignUp(std::max<size_t>(1u, static_cast<size_t>((num_unique + 63u) >> 6u)) * sizeof(uint64_t));
    ScratchSession sess;
    if (const int32_t orc = sess.Open(dict_val_bytes + dict_valid_bytes + 4096u, 256u, device_id);
        orc != TENZZA_EXPR_OK) {
        return orc;
    }

    const void *d_dict_vals = nullptr;
    const uint64_t *d_dict_valid = nullptr;
    if (prog) {
        d_dict_vals = dict_eval_view.d_data;
        d_dict_valid = dict_eval_view.has_nulls ? dict_eval_view.d_valid_bits : nullptr;
    } else {
        void *d_vals = sess.AllocBytes(dict_val_bytes);
        auto *d_valid = static_cast<uint64_t *>(sess.AllocBytes(dict_valid_bytes));
        if (!d_vals || !d_valid) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        if (num_unique > 0u) {
            DictAffineDomainKernel<<<std::max(1u, GridBlocksFor(num_unique)), kBlockThreads, 0, sess.stream>>>(
                d0, d1, num_dict_cols, num_unique, spec->coeff_a, spec->coeff_b, spec->coeff_c,
                d_vals, d_valid, out_dt);
            if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        d_dict_vals = d_vals;
        d_dict_valid = d_valid;
    }

    double *d_sum = sess.AllocZero<double>(1u);
    uint32_t *d_flags = sess.AllocZero<uint32_t>(2u);
    if (!d_sum || !d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    DictMapScatterKernel<<<std::max(1u, GridBlocksFor(row_count)), kBlockThreads, 0, sess.stream>>>(
        d_dict_vals, d_dict_valid, num_unique, c_ref, row_count, dst_out ? dst_out->d_data : nullptr,
        dst_out ? dst_out->d_valid_bits : nullptr, out_dt, h_scalar_sum_out ? d_sum : nullptr,
        &d_flags[0], &d_flags[1]);
    auto *h_sum = reinterpret_cast<double *>(sess.lease.h_meta());
    auto *h_flags = reinterpret_cast<uint32_t *>(sess.lease.h_meta() + 16u);
    if (HipFail(hipGetLastError()) || !sess.D2H(h_sum, d_sum) || !sess.D2H(h_flags, d_flags, 2u) || !sess.Sync()) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (h_scalar_sum_out) *h_scalar_sum_out = *h_sum;
    if (dst_out) { dst_out->row_count = row_count; dst_out->has_nulls = h_flags[1] ? 1u : 0u; }
    return TENZZA_EXPR_OK;
}

// ---------------------------------------------------------------------------
// E2 Host Orchestrators (TileLang AOT Fused Templates)
// ---------------------------------------------------------------------------

int32_t EvalAotCondAffineSum(const TenzzaColumnView *inputs, uint32_t num_inputs,
                             int64_t param0, int64_t param1, TenzzaColumnView *dst_out,
                             double *h_scalar_sum_out, int32_t device_id) {
    if (!inputs || num_inputs != 2u || (!dst_out && !h_scalar_sum_out)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (const int32_t rc = ValidateFlatView(&inputs[0]); rc != TENZZA_EXPR_OK) return rc;
    if (const int32_t rc = ValidateFlatView(&inputs[1]); rc != TENZZA_EXPR_OK) return rc;
    if (inputs[0].row_count != inputs[1].row_count) return TENZZA_EXPR_ERR_INVALID_ARG;

    const bool write_out = (dst_out && dst_out->d_data);
    if (dst_out) {
        if (const int32_t rc = ValidateFlatView(dst_out); rc != TENZZA_EXPR_OK) return rc;
        if (dst_out->dtype != TENZZA_DTYPE_F64) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (inputs[0].row_count > 0u && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const uint64_t n = inputs[0].row_count;
    if (n == 0u) return FinishEmpty(dst_out, h_scalar_sum_out);

    const bool cond_direct = (inputs[0].dtype == TENZZA_DTYPE_BOOL || inputs[0].dtype == TENZZA_DTYPE_U8 || inputs[0].dtype == TENZZA_DTYPE_I8);
    const bool x_direct = (inputs[1].dtype == TENZZA_DTYPE_F64);
    const size_t max_chunk = static_cast<size_t>(std::min(n, kMaxChunkRows));
    ScratchSession sess;
    if (const int32_t orc = sess.Open(
            4096u + (cond_direct ? 0u : AlignUp(max_chunk)) + (x_direct ? 0u : AlignUp(max_chunk * sizeof(double))),
            256u, device_id);
        orc != TENZZA_EXPR_OK) return orc;

    double *d_sum = sess.AllocZero<double>(1u);
    int64_t *d_cnt = sess.AllocZero<int64_t>(1u);
    uint32_t *d_any_null = sess.AllocZero<uint32_t>(1u);
    uint64_t *d_dummy_u64 = sess.Alloc<uint64_t>(1u);
    double *d_dummy_f64 = sess.Alloc<double>(1u);
    uint8_t *d_cond_conv = cond_direct ? nullptr : sess.Alloc<uint8_t>(max_chunk);
    double *d_x_conv = x_direct ? nullptr : sess.Alloc<double>(max_chunk);
    if (!d_sum || !d_cnt || !d_any_null || !d_dummy_u64 || !d_dummy_f64 ||
        (!cond_direct && !d_cond_conv) || (!x_direct && !d_x_conv)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    const double coeff_a = BitCastI64ToDouble(param0), coeff_b = BitCastI64ToDouble(param1);
    const size_t c_stride = DTypeByteWidth(inputs[0].dtype), x_stride = DTypeByteWidth(inputs[1].dtype);
    for (uint64_t off = 0u; off < n; off += kMaxChunkRows) {
        const uint64_t chunk = std::min(kMaxChunkRows, n - off);
        uint8_t *d_c = cond_direct ? (static_cast<uint8_t *>(inputs[0].d_data) + off) : d_cond_conv;
        if (!cond_direct) {
            ConvertToU8BoolKernel<<<std::max(1u, GridBlocksFor(chunk)), kBlockThreads, 0, sess.stream>>>(
                static_cast<const uint8_t *>(inputs[0].d_data) + off * c_stride, inputs[0].dtype, chunk, d_cond_conv);
        }
        double *d_x = x_direct ? (static_cast<double *>(inputs[1].d_data) + off) : d_x_conv;
        if (!x_direct) {
            ConvertToF64Kernel<<<std::max(1u, GridBlocksFor(chunk)), kBlockThreads, 0, sess.stream>>>(
                static_cast<const uint8_t *>(inputs[1].d_data) + off * x_stride, inputs[1].dtype, chunk, d_x_conv);
        }
        tl_expr_cond_affine_f64_kernel<<<kReduceBlocks, kBlockThreads,
                                         kSmem_tl_expr_cond_affine_f64, sess.stream>>>(
            d_c, inputs[0].d_valid_bits ? (inputs[0].d_valid_bits + (off >> 6u)) : d_dummy_u64,
            d_cnt, d_sum, write_out ? (static_cast<double *>(dst_out->d_data) + off) : d_dummy_f64,
            d_x, inputs[1].d_valid_bits ? (inputs[1].d_valid_bits + (off >> 6u)) : d_dummy_u64,
            coeff_a, coeff_b, inputs[0].d_valid_bits ? 1 : 0, inputs[1].d_valid_bits ? 1 : 0,
            static_cast<int>(chunk), static_cast<int>((chunk + 63u) >> 6u), write_out ? 1 : 0);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (dst_out && dst_out->d_valid_bits) {
            CondAffineValidMaskKernel<<<std::max(1u, GridBlocksFor(chunk)), kBlockThreads, 0, sess.stream>>>(
                d_c, inputs[0].d_valid_bits ? (inputs[0].d_valid_bits + (off >> 6u)) : nullptr,
                inputs[1].d_valid_bits ? (inputs[1].d_valid_bits + (off >> 6u)) : nullptr,
                chunk, dst_out->d_valid_bits + (off >> 6u), d_any_null);
            if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    auto *h_sum = reinterpret_cast<double *>(sess.lease.h_meta());
    auto *h_any_null = reinterpret_cast<uint32_t *>(sess.lease.h_meta() + 16u);
    if (!sess.D2H(h_sum, d_sum) || !sess.D2H(h_any_null, d_any_null) || !sess.Sync()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (h_scalar_sum_out) *h_scalar_sum_out = *h_sum;
    if (dst_out) { dst_out->row_count = n; dst_out->has_nulls = *h_any_null ? 1u : 0u; }
    return TENZZA_EXPR_OK;
}

int32_t EvalAotExtractYear(const TenzzaColumnView *inputs, uint32_t num_inputs, int64_t param0,
                           TenzzaColumnView *dst_out, double *h_scalar_sum_out, int32_t device_id) {
    if (!inputs || num_inputs != 1u || (!dst_out && !h_scalar_sum_out)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (const int32_t rc = ValidateScalarInputView(&inputs[0]); rc != TENZZA_EXPR_OK) return rc;
    if (inputs[0].dtype != TENZZA_DTYPE_I64 && inputs[0].dtype != TENZZA_DTYPE_I32) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (param0 < 0 || param0 > 2 || (param0 == 2 && inputs[0].dtype != TENZZA_DTYPE_I64)) return TENZZA_EXPR_ERR_INVALID_ARG;
    const uint8_t is_date_days = (param0 == 1 || (param0 == 0 && inputs[0].dtype == TENZZA_DTYPE_I32)) ? 1u : 0u;
    if (dst_out) {
        if (const int32_t rc = ValidateFlatView(dst_out); rc != TENZZA_EXPR_OK) return rc;
        if (dst_out->dtype != TENZZA_DTYPE_I64 && dst_out->dtype != TENZZA_DTYPE_I32) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (inputs[0].row_count > 0u && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    const uint64_t n = inputs[0].row_count;
    if (n == 0u) return FinishEmpty(dst_out, h_scalar_sum_out);

    std::vector<std::shared_ptr<void>> pins;
    DeviceColRef src_col{};
    if (const int32_t rc = ResolveLiftColRef(inputs[0], n, device_id, pins, src_col); rc != TENZZA_EXPR_OK) return rc;

    ScratchSession sess;
    if (const int32_t orc = sess.Open(4096u, 256u, device_id); orc != TENZZA_EXPR_OK) return orc;
    double *d_sum = sess.AllocZero<double>(1u);
    uint32_t *d_any_null = sess.AllocZero<uint32_t>(1u);
    if (!d_sum || !d_any_null) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    ExtractYearKernel<<<std::max(1u, GridBlocksFor(n)), kBlockThreads, 0, sess.stream>>>(
        src_col, is_date_days, n,
        dst_out ? dst_out->d_data : nullptr, dst_out ? dst_out->dtype : static_cast<int32_t>(TENZZA_DTYPE_I64),
        dst_out ? dst_out->d_valid_bits : nullptr, h_scalar_sum_out ? d_sum : nullptr, d_any_null);
    auto *h_sum = reinterpret_cast<double *>(sess.lease.h_meta());
    auto *h_any_null = reinterpret_cast<uint32_t *>(sess.lease.h_meta() + 16u);
    if (HipFail(hipGetLastError()) || !sess.D2H(h_sum, d_sum) || !sess.D2H(h_any_null, d_any_null) || !sess.Sync()) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_scalar_sum_out) *h_scalar_sum_out = *h_sum;
    if (dst_out) { dst_out->row_count = n; dst_out->has_nulls = *h_any_null ? 1u : 0u; }
    return TENZZA_EXPR_OK;
}

int32_t EvalAotDateTruncMin(const TenzzaColumnView *inputs, uint32_t num_inputs,
                            TenzzaColumnView *dst_out, double *h_scalar_sum_out, int32_t device_id) {
    if (!inputs || num_inputs != 1u || !dst_out) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (const int32_t rc = ValidateFlatView(&inputs[0]); rc != TENZZA_EXPR_OK) return rc;
    if (const int32_t rc = ValidateFlatView(dst_out); rc != TENZZA_EXPR_OK) return rc;
    if (inputs[0].dtype != TENZZA_DTYPE_I64 || dst_out->dtype != TENZZA_DTYPE_I64) return TENZZA_EXPR_ERR_UNSUPPORTED;
    const uint64_t n = inputs[0].row_count;
    if (n == 0u) return FinishEmpty(dst_out, h_scalar_sum_out);
    if (!dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

    ScratchSession sess;
    if (const int32_t orc = sess.Open(4096u, 256u, device_id); orc != TENZZA_EXPR_OK) return orc;
    uint64_t *d_dummy_u64 = sess.Alloc<uint64_t>(1u);
    double *d_sum = sess.AllocZero<double>(1u);
    uint32_t *d_any_null = sess.AllocZero<uint32_t>(1u);
    if (!d_dummy_u64 || !d_sum || !d_any_null) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    for (uint64_t off = 0u; off < n; off += kMaxChunkRows) {
        const uint64_t chunk = std::min(kMaxChunkRows, n - off);
        const uint32_t blocks = static_cast<uint32_t>((chunk + kBlockThreads - 1u) / kBlockThreads);
        tl_expr_date_trunc_min_i64_kernel<<<blocks, kBlockThreads, kSmem_tl_expr_date_trunc_min_i64, sess.stream>>>(
            static_cast<int64_t *>(dst_out->d_data) + off, static_cast<int64_t *>(inputs[0].d_data) + off,
            inputs[0].d_valid_bits ? (inputs[0].d_valid_bits + (off >> 6u)) : d_dummy_u64,
            inputs[0].d_valid_bits ? 1 : 0, static_cast<int>(chunk), static_cast<int>((chunk + 63u) >> 6u));
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (dst_out->d_valid_bits || inputs[0].d_valid_bits) {
        BitmaskAndOrFillKernel<<<std::max(1u, GridBlocksFor((n + 63u) >> 6u)), kBlockThreads, 0, sess.stream>>>(
            inputs[0].d_valid_bits, nullptr, n, dst_out->d_valid_bits, d_any_null);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_scalar_sum_out) {
        ReduceI64SumF64Kernel<<<std::min(kReduceBlocks, std::max(1u, GridBlocksFor(n))), kBlockThreads, 0, sess.stream>>>(
            static_cast<const int64_t *>(dst_out->d_data), inputs[0].d_valid_bits, n, d_sum);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    auto *h_sum = reinterpret_cast<double *>(sess.lease.h_meta());
    auto *h_any_null = reinterpret_cast<uint32_t *>(sess.lease.h_meta() + 16u);
    if (!sess.D2H(h_sum, d_sum) || !sess.D2H(h_any_null, d_any_null) || !sess.Sync()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    dst_out->row_count = n;
    dst_out->has_nulls = *h_any_null ? 1u : 0u;
    if (h_scalar_sum_out) *h_scalar_sum_out = *h_sum;
    return TENZZA_EXPR_OK;
}

int32_t EvalAotDecimalRevenue(const TenzzaColumnView *inputs, uint32_t num_inputs,
                              int64_t scale, int64_t dec_width, TenzzaColumnView *dst_out,
                              double *h_scalar_sum_out, int32_t device_id) {
    if (!inputs || num_inputs != 2u || (!dst_out && !h_scalar_sum_out) || dec_width < 0 || dec_width > 38) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (const int32_t rc = ValidateFlatView(&inputs[0]); rc != TENZZA_EXPR_OK) return rc;
    if (const int32_t rc = ValidateFlatView(&inputs[1]); rc != TENZZA_EXPR_OK) return rc;
    if (inputs[0].dtype != TENZZA_DTYPE_I64 || inputs[1].dtype != TENZZA_DTYPE_I64) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (inputs[0].row_count != inputs[1].row_count) return TENZZA_EXPR_ERR_INVALID_ARG;

    bool write_rows_i64 = false, write_scalar_i128 = false;
    if (dst_out) {
        if (const int32_t rc = ValidateFlatView(dst_out, true); rc != TENZZA_EXPR_OK) return rc;
        if (dst_out->dtype == TENZZA_DTYPE_I64) {
            write_rows_i64 = (dst_out->d_data != nullptr);
            if (inputs[0].row_count > 0u && !write_rows_i64) return TENZZA_EXPR_ERR_INVALID_ARG;
        } else if (dst_out->dtype == TENZZA_DTYPE_I128) {
            if (!dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;
            write_scalar_i128 = true;
        } else return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    const uint64_t n = inputs[0].row_count;
    if (n == 0u) {
        FinishEmpty(dst_out, h_scalar_sum_out);
        if (write_scalar_i128) {
            if (HipFail(hipMemset(dst_out->d_data, 0, sizeof(TenzzaI128)))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            dst_out->row_count = 1u;
        }
        return TENZZA_EXPR_OK;
    }

    ScratchSession sess;
    if (const int32_t orc = sess.Open(4096u, 256u, device_id); orc != TENZZA_EXPR_OK) return orc;
    int64_t *d_sum = sess.Alloc<int64_t>(3u);
    uint32_t *d_flags = sess.AllocZero<uint32_t>(2u);
    uint64_t *d_dummy_u64 = sess.Alloc<uint64_t>(1u);
    int64_t *d_dummy_i64 = sess.Alloc<int64_t>(1u);
    if (!d_sum || !d_flags || !d_dummy_u64 || !d_dummy_i64) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    tenzza::runtime::semantics::SignedI128 total128{0ULL, 0LL};
    auto *h_sum = reinterpret_cast<int64_t *>(sess.lease.h_meta());
    auto *h_flags = reinterpret_cast<uint32_t *>(sess.lease.h_meta() + 32u);
    for (uint64_t off = 0u; off < n; off += kMaxChunkRows) {
        const uint64_t chunk = std::min(kMaxChunkRows, n - off);
        if (HipFail(hipMemsetAsync(d_sum, 0, sizeof(int64_t) * 3u, sess.stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        tl_expr_decimal_revenue_i64_kernel<<<kReduceBlocks, kBlockThreads,
                                             kSmem_tl_expr_decimal_revenue_i64, sess.stream>>>(
            inputs[1].d_valid_bits ? (inputs[1].d_valid_bits + (off >> 6u)) : d_dummy_u64,
            static_cast<int64_t *>(inputs[1].d_data) + off, &d_flags[0],
            write_rows_i64 ? (static_cast<int64_t *>(dst_out->d_data) + off) : d_dummy_i64, d_sum,
            static_cast<int64_t *>(inputs[0].d_data) + off,
            inputs[0].d_valid_bits ? (inputs[0].d_valid_bits + (off >> 6u)) : d_dummy_u64,
            inputs[1].d_valid_bits ? 1 : 0, inputs[0].d_valid_bits ? 1 : 0,
            static_cast<int>(chunk), static_cast<int>((chunk + 63u) >> 6u), scale,
            write_rows_i64 ? 1 : 0);
        if (HipFail(hipGetLastError()) || !sess.D2H(h_sum, d_sum, 3u) || !sess.D2H(&h_flags[0], &d_flags[0]) || !sess.Sync()) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (h_flags[0] != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        tenzza::runtime::semantics::SignedI128 chunk128{};
        if (!FoldSplit128(h_sum[0], h_sum[1], chunk128) ||
            !tenzza::runtime::semantics::CheckedAddI128(total128, chunk128, total128)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
    }
    if (dec_width > 0 && !tenzza::runtime::semantics::Decimal128FitsWidth(total128, static_cast<uint32_t>(dec_width))) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    if (write_rows_i64) {
        dst_out->row_count = n;
        dst_out->has_nulls = 0u;
        if (dst_out->d_valid_bits || inputs[0].d_valid_bits || inputs[1].d_valid_bits) {
            BitmaskAndOrFillKernel<<<std::max(1u, GridBlocksFor((n + 63u) >> 6u)), kBlockThreads, 0, sess.stream>>>(
                inputs[0].d_valid_bits, inputs[1].d_valid_bits, n, dst_out->d_valid_bits, &d_flags[1]);
            if (HipFail(hipGetLastError()) || !sess.D2H(&h_flags[1], &d_flags[1]) || !sess.Sync()) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->has_nulls = h_flags[1] ? 1u : 0u;
        }
    }
    if (write_scalar_i128) {
        auto *h_out128 = reinterpret_cast<TenzzaI128 *>(sess.lease.h_meta() + 64u);
        h_out128->lo = total128.lo;
        h_out128->hi = total128.hi;
        if (!sess.H2D(static_cast<TenzzaI128 *>(dst_out->d_data), h_out128) || !sess.Sync()) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = 1u;
        dst_out->has_nulls = 0u;
    }
    if (h_scalar_sum_out) *h_scalar_sum_out = SignedI128ToDouble(total128);
    return TENZZA_EXPR_OK;
}

} // namespace
} // namespace tenzza::expr::lift_aot

extern "C" {

uint32_t tenzza_expr_abi_version(void) { return TENZZA_EXPR_ABI_VERSION; }

int32_t tenzza_expr_eval_lift(const TenzzaExprProgramDesc *program_or_null,
                              const TenzzaExprLiftSpec *lift_spec, const TenzzaColumnView *inputs,
                              uint32_t num_inputs, TenzzaColumnView *dst_out,
                              double *h_scalar_sum_out_or_null, int32_t device_id) {
    if (!lift_spec) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (const int32_t drc = tenzza::expr::lift_aot::ValidateDevice(device_id); drc != TENZZA_EXPR_OK) return drc;
    switch (lift_spec->lift_kind) {
    case TENZZA_LIFT_LINEAR_SUM:
        return tenzza::expr::lift_aot::EvalLiftLinearSum(lift_spec, inputs, num_inputs, dst_out, h_scalar_sum_out_or_null, device_id);
    case TENZZA_LIFT_RLE_EVAL:
        return tenzza::expr::lift_aot::EvalLiftRle(program_or_null, lift_spec, inputs, num_inputs, dst_out, h_scalar_sum_out_or_null, device_id);
    case TENZZA_LIFT_DICT_DOMAIN:
        return tenzza::expr::lift_aot::EvalLiftDictDomain(program_or_null, lift_spec, inputs, num_inputs, dst_out, h_scalar_sum_out_or_null, device_id);
    default: return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
}

int32_t tenzza_expr_eval_aot(int32_t aot_template, const TenzzaColumnView *inputs,
                             uint32_t num_inputs, int64_t param0, int64_t param1,
                             TenzzaColumnView *dst_out, double *h_scalar_sum_out_or_null,
                             int32_t device_id) {
    if (const int32_t drc = tenzza::expr::lift_aot::ValidateDevice(device_id); drc != TENZZA_EXPR_OK) return drc;
    switch (aot_template) {
    case TENZZA_AOT_CONDITIONAL_AFFINE_SUM:
        return tenzza::expr::lift_aot::EvalAotCondAffineSum(inputs, num_inputs, param0, param1, dst_out, h_scalar_sum_out_or_null, device_id);
    case TENZZA_AOT_TEMPORAL_EXTRACT_YEAR:
        return tenzza::expr::lift_aot::EvalAotExtractYear(inputs, num_inputs, param0, dst_out, h_scalar_sum_out_or_null, device_id);
    case TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN:
        return tenzza::expr::lift_aot::EvalAotDateTruncMin(inputs, num_inputs, dst_out, h_scalar_sum_out_or_null, device_id);
    case TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE:
        return tenzza::expr::lift_aot::EvalAotDecimalRevenue(inputs, num_inputs, param0, param1, dst_out, h_scalar_sum_out_or_null, device_id);
    default: return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
}

} // extern "C"
