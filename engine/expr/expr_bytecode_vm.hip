// SPDX-License-Identifier: Apache-2.0
// Pure native GPU GPU Expr Engine E3: 64-bit register-inline bytecode VM.
// Keeps < 2 KB TenzzaExprProgramDesc resident in __shared__ memory (0 global instruction
// fetches), uses 3-valued SQL NULL bitmask + VARCHAR slices, and reports checked overflow
// via atomic device flag -> TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe).

#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_compressed_reader.hpp"
#include "expr/expr_d128_ops.hpp"
#include "expr/expr_fast_kernels.hpp"
#include "expr/expr_logical_cast.hpp"
#include "expr/expr_row_errors.hpp"
#include "expr/expr_vm_fast_temporal.hpp"
#include "expr/expr_varchar_cmp_fast.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>

namespace tenzza::expr::vm {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;

static_assert((sizeof(TenzzaExprProgramDesc) % sizeof(uint32_t)) == 0u,
              "TenzzaExprProgramDesc must be 4-byte aligned in size");
static_assert((sizeof(tenzza::expr::ExprProgramMeta) % sizeof(uint32_t)) == 0u,
              "ExprProgramMeta must be 4-byte aligned in size");
static_assert((sizeof(tenzza::expr::ExprDeviceCol) % sizeof(uint32_t)) == 0u,
              "ExprDeviceCol must be 4-byte aligned in size");
static_assert((sizeof(tenzza::expr::CompressedFixedColDev) % sizeof(uint32_t)) == 0u,
              "CompressedFixedColDev must be 4-byte aligned in size");

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int CachedDeviceCount() {
    static std::atomic<int> cached{0};
    int c = cached.load(std::memory_order_relaxed);
    if (c <= 0) {
        int n = 0;
        if (!HipFail(hipGetDeviceCount(&n)) && n > 0) {
            cached.store(n, std::memory_order_relaxed);
            c = n;
        }
    }
    return c;
}

inline int32_t ValidateDevice(int32_t device_id) {
    if (device_id < 0) return TENZZA_EXPR_ERR_INVALID_ARG;
    const int count = CachedDeviceCount();
    if (count <= 0 || device_id >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || cur != device_id) {
        if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    return TENZZA_EXPR_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

// Immortal per-device0 pool of timing-disabled events so DefaultStreamFence avoids
// per-op hipEventCreateWithFlags/hipEventDestroy WDDM driver thunks on hot paths.
struct VmFenceEventPool {
    static constexpr size_t kMaxCachedEvents = 64u;
    std::mutex mu;
    std::vector<hipEvent_t> free_events;
};

inline VmFenceEventPool &FenceEventPool() {
    static auto *pool = new VmFenceEventPool();
    return *pool;
}

inline hipEvent_t AcquireFenceEvent(int32_t device_id) {
    if (device_id == 0) {
        auto &pool = FenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (!pool.free_events.empty()) {
            hipEvent_t ev = pool.free_events.back();
            pool.free_events.pop_back();
            return ev;
        }
    }
    hipEvent_t ev = nullptr;
    if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return nullptr;
    return ev;
}

inline void ReleaseFenceEvent(hipEvent_t ev, int32_t device_id) {
    if (ev == nullptr) return;
    if (device_id == 0 && hipEventQuery(ev) == hipSuccess) {
        auto &pool = FenceEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.free_events.size() < VmFenceEventPool::kMaxCachedEvents) {
            pool.free_events.push_back(ev);
            return;
        }
    } else {
        (void)hipGetLastError();
    }
    (void)hipEventDestroy(ev);
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    int32_t dev_id = -1;
    bool Wait(hipStream_t stream, int32_t device_id = -1) {
        if (device_id < 0) {
            int cur = -1;
            if (hipGetDevice(&cur) == hipSuccess) device_id = cur;
        }
        dev_id = device_id;
        ev = AcquireFenceEvent(dev_id);
        if (ev == nullptr) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) {
            ReleaseFenceEvent(ev, dev_id);
            ev = nullptr;
        }
    }
};

// Compact trivially-copyable POD bundle passed by value in kernel arguments for fixed-width
// E3 programs (<= 32 instructions, <= 8 distinct referenced columns, inline 64-bit constants in
// TenzzaExprInstr::imm_i64/imm_u64, <= 1.5 KiB total). Eliminates StageProgramBundle H2D copies,
// device scratch staging, and SMEM descriptor loads on both NVIDIA CUDA and AMD ROCm HIP.
constexpr uint32_t kInlineMaxInstrs = 32u;
constexpr uint32_t kInlineMaxCols = 8u;

struct VmInlineFixedCol {
    const void *data;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    uint8_t dtype;
    uint8_t has_nulls;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t _pad[4];
};
static_assert(sizeof(VmInlineFixedCol) == 32u, "VmInlineFixedCol must remain 32 bytes");
static_assert(std::is_trivially_copyable<VmInlineFixedCol>::value,
              "VmInlineFixedCol must be trivially copyable");

struct VmInlineFixedBundle {
    uint16_t num_instructions;
    uint8_t output_reg;
    uint8_t output_dtype;
    uint8_t num_cols;
    uint8_t has_conditional;
    uint8_t _pad[2];
    uint8_t src0_dtype[kInlineMaxInstrs];
    uint8_t src1_dtype[kInlineMaxInstrs];
    uint8_t src2_dtype[kInlineMaxInstrs];
    VmInlineFixedCol cols[kInlineMaxCols];
    TenzzaExprInstr instructions[kInlineMaxInstrs];
};
static_assert(std::is_trivially_copyable<VmInlineFixedBundle>::value,
              "VmInlineFixedBundle must be trivially copyable");
static_assert(sizeof(VmInlineFixedBundle) <= 1536u,
              "VmInlineFixedBundle must stay <= 1.5 KiB for CUDA/ROCm kernel params");

__device__ __forceinline__ bool InlineColRowValid(const VmInlineFixedCol &col, uint64_t row) {
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return tenzza::expr::BitmaskValid(col.valid_bits, row);
}

__device__ __forceinline__ void LoadScalar64FromInlineCol(const VmInlineFixedCol &col,
                                                          uint64_t row, uint64_t &val_out,
                                                          bool &valid_out) {
    valid_out = InlineColRowValid(col, row);
    if (!valid_out) {
        val_out = 0ULL;
        return;
    }
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) {
            val_out = tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(col.data)[row]);
            return;
        }
        if (col.dtype == TENZZA_DTYPE_F64) {
            val_out = tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(col.data)[row]);
            return;
        }
        int64_t sv = 0LL;
        if (col.fixed_width == 1u) {
            sv = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
        } else if (col.fixed_width == 2u) {
            sv = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
        } else if (col.fixed_width == 4u) {
            sv = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
        } else {
            sv = static_cast<const int64_t *>(col.data)[row];
        }
        if (col.dtype == TENZZA_DTYPE_BOOL) {
            val_out = (sv != 0LL) ? 1ULL : 0ULL;
        } else if (tenzza::expr::IsUnsignedIntDType(col.dtype)) {
            val_out = static_cast<uint64_t>(sv) & tenzza::expr::UnsignedMaxFor(col.dtype);
        } else {
            val_out = static_cast<uint64_t>(sv);
        }
        return;
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_BOOL:
        val_out = (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
        return;
    case TENZZA_DTYPE_I8:
        val_out =
            static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_I16:
        val_out = static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_I32:
        val_out = static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]));
        return;
    case TENZZA_DTYPE_I64:
        val_out = static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
        return;
    case TENZZA_DTYPE_U8:
        val_out = static_cast<const uint8_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_U16:
        val_out = static_cast<const uint16_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_U32:
        val_out = static_cast<const uint32_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_U64:
        val_out = static_cast<const uint64_t *>(col.data)[row];
        return;
    case TENZZA_DTYPE_F32:
        val_out = tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(col.data)[row]);
        return;
    case TENZZA_DTYPE_F64:
        val_out = tenzza::runtime::semantics::DoubleToBits(static_cast<const double *>(col.data)[row]);
        return;
    default:
        val_out = 0ULL;
        valid_out = false;
        return;
    }
}

__device__ __forceinline__ void LoadScalar64FromAnyCol(const tenzza::expr::ExprDeviceCol &col,
                                                       uint64_t row, uint64_t &val_out,
                                                       bool &valid_out) {
    tenzza::expr::LoadScalar64FromCol(col, row, val_out, valid_out);
}

__device__ __forceinline__ void LoadScalar64FromAnyCol(const VmInlineFixedCol &col, uint64_t row,
                                                       uint64_t &val_out, bool &valid_out) {
    LoadScalar64FromInlineCol(col, row, val_out, valid_out);
}

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity), off(0u) {}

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
};

using tenzza::expr::vm_fast_temporal::EvalFastCmpI64ConstNoNullKernel;
using tenzza::expr::vm_fast_temporal::LaunchFastTemporalKernel;
using tenzza::expr::vm_fast_temporal::PackBlockValidBits;
using tenzza::expr::vm_fast_temporal::RecordDeviceOverflow;
using tenzza::expr::vm_fast_temporal::TryMatchFastCmpI64ConstProgram;
using tenzza::expr::vm_fast_temporal::TryMatchFastTemporalProgram;

struct EmptyCompSmem {
    uint32_t dummy;
};

__device__ inline const tenzza::expr::CompressedFixedColDev *LoadCompColsToShared(
    const tenzza::expr::CompressedFixedColDev *d_comp, uint32_t num_inputs,
    tenzza::expr::CompressedFixedColDev *s_comp) {
    const uint32_t tid = threadIdx.x;
    const bool use_shared = (num_inputs <= tenzza::expr::kCompFixedMaxInputs);
    if (use_shared && num_inputs > 0u && d_comp != nullptr) {
        auto *sc = reinterpret_cast<uint32_t *>(s_comp);
        const auto *dc = reinterpret_cast<const uint32_t *>(d_comp);
        const uint32_t col_words =
            num_inputs * static_cast<uint32_t>(sizeof(tenzza::expr::CompressedFixedColDev) / 4u);
        for (uint32_t i = tid; i < col_words; i += kBlockThreads) {
            sc[i] = dc[i];
        }
    }
    __syncthreads();
    return use_shared ? s_comp : d_comp;
}

__device__ inline const tenzza::expr::ExprDeviceCol *LoadProgramToShared(
    const TenzzaExprProgramDesc *d_prog, const tenzza::expr::ExprProgramMeta *d_meta,
    const tenzza::expr::ExprDeviceCol *d_inputs, uint32_t num_inputs, TenzzaExprProgramDesc &s_prog,
    tenzza::expr::ExprProgramMeta &s_meta, tenzza::expr::ExprDeviceCol *s_inputs) {
    const uint32_t tid = threadIdx.x;
    auto *sp = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *dp = reinterpret_cast<const uint32_t *>(d_prog);
    constexpr uint32_t kProgWords = static_cast<uint32_t>(sizeof(TenzzaExprProgramDesc) / 4u);
    for (uint32_t i = tid; i < kProgWords; i += kBlockThreads) {
        sp[i] = dp[i];
    }

    auto *sm = reinterpret_cast<uint32_t *>(&s_meta);
    const auto *dm = reinterpret_cast<const uint32_t *>(d_meta);
    constexpr uint32_t kMetaWords = static_cast<uint32_t>(sizeof(tenzza::expr::ExprProgramMeta) / 4u);
    for (uint32_t i = tid; i < kMetaWords; i += kBlockThreads) {
        sm[i] = dm[i];
    }

    const bool use_shared_inputs = (num_inputs <= tenzza::expr::kExprMaxInputsInline);
    if (use_shared_inputs && num_inputs > 0u) {
        auto *si = reinterpret_cast<uint32_t *>(s_inputs);
        const auto *di = reinterpret_cast<const uint32_t *>(d_inputs);
        const uint32_t col_words =
            num_inputs * static_cast<uint32_t>(sizeof(tenzza::expr::ExprDeviceCol) / 4u);
        for (uint32_t i = tid; i < col_words; i += kBlockThreads) {
            si[i] = di[i];
        }
    }
    __syncthreads();
    return use_shared_inputs ? s_inputs : d_inputs;
}

// Keep transcendental/rounding math out-of-line so EvalVmRow stays compact and low-register
// across all 4 kernel instantiations while preserving exact DuckDB 1.3.0 semantics.
__device__ __noinline__ void EvalMathOp64(uint8_t op, uint8_t dst_dt, uint8_t src0_dt,
                                          uint8_t src1_dt, uint64_t a, uint64_t b, int64_t imm_i64,
                                          bool has_reg_b, uint64_t &out, bool &overflow) {
    tenzza::expr::EvalMathOp64Common(op, dst_dt, src0_dt, src1_dt, a, b, imm_i64, has_reg_b, out,
                                  overflow);
}

__device__ __noinline__ void EvalExtendedOp64(uint8_t op, uint8_t dst_dt, uint8_t s0_dt,
                                              uint8_t s1_dt, uint8_t s2_dt, uint8_t aux_u8,
                                              int64_t imm_i64, uint64_t imm_u64, uint64_t a,
                                              uint64_t b, uint64_t c, bool has_reg_b,
                                              uint64_t &out, bool &overflow) {
    switch (op) {
    case TENZZA_EOP_EPOCH_MS:
        tenzza::expr::EvalEpochMs64(s0_dt, a, out, overflow);
        return;
    case TENZZA_EOP_MAKE_DATE:
        tenzza::expr::EvalMakeDate64(s0_dt, s1_dt, s2_dt, dst_dt, a, b, c, out, overflow);
        return;
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        tenzza::expr::EvalAddMonths64(s0_dt, s1_dt, dst_dt, a, b, imm_i64, has_reg_b, out, overflow);
        return;
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC:
        tenzza::expr::EvalDecimalRoundTrunc64(op, dst_dt, s1_dt, aux_u8, imm_i64, imm_u64, a, b,
                                           has_reg_b, out, overflow);
        return;
    default:
        out = 0ULL;
        return;
    }
}

template <bool kHasVarchar, bool kDeferErrors = true, bool kHasCompFixed = false,
          typename ProgT, typename MetaT, typename ColT>
__device__ inline void EvalVmRow(const ProgT &prog, const MetaT &meta, const ColT *inputs,
                                 const uint8_t *d_string_preds, uint64_t total_rows, uint64_t row,
                                 const uint8_t *str_pool_base, uint64_t &out_scalar,
                                 tenzza::expr::ExprStrSlice &out_str, bool &out_valid,
                                 bool &overflow,
                                 const tenzza::expr::CompressedFixedColDev *comp_inputs = nullptr,
                                 const tenzza::expr::BlockFixedSegCache *seg_cache = nullptr,
                                 bool *need_comp_fallback = nullptr) {
    if constexpr (!kHasVarchar) {
        (void)str_pool_base;
    }
    if constexpr (!kHasCompFixed) {
        (void)comp_inputs;
        (void)seg_cache;
        (void)need_comp_fallback;
    }
    tenzza::expr::ExprVmState64 vm;
    vm.valid_mask = 0u;
    uint32_t pending = 0u;
    tenzza::expr::ExprStrSlice str_reg[kHasVarchar ? TENZZA_EXPR_MAX_REGISTERS : 1u];

    auto get_valid = [&](uint8_t r) -> bool { return ((vm.valid_mask >> r) & 1u) != 0u; };
    auto set_valid = [&](uint8_t r, bool v) {
        if (v) vm.valid_mask |= (1u << r);
        else vm.valid_mask &= ~(1u << r);
    };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;
        const uint8_t s0_dt = meta.src0_dtype[pc];
        const uint8_t s1_dt = meta.src1_dtype[pc];
        const uint8_t s2_dt = meta.src2_dtype[pc];
        uint8_t chosen = 0u;

        switch (op) {
        case TENZZA_EOP_COLUMN: {
            bool v = false;
            if constexpr (kHasVarchar) {
                if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                    tenzza::expr::ExprStrSlice sl{nullptr, 0u, 0u};
                    tenzza::expr::LoadStrSliceFromCol(inputs[s0], row, sl, v);
                    str_reg[dst] = sl;
                    set_valid(dst, v);
                    break;
                }
            }
            uint64_t val = 0ULL;
            if constexpr (kHasCompFixed) {
                if (comp_inputs != nullptr && comp_inputs[s0].is_compressed != 0u) {
                    bool fb = false;
                    tenzza::expr::LoadCompressedFixedScalar64Dev(comp_inputs[s0], s0, row,
                                                                 seg_cache, val, v, fb);
                    if (fb && need_comp_fallback != nullptr) {
                        *need_comp_fallback = true;
                        out_scalar = 0ULL;
                        out_str = tenzza::expr::ExprStrSlice{nullptr, 0u, 0u};
                        out_valid = false;
                        return;
                    }
                } else {
                    LoadScalar64FromAnyCol(inputs[s0], row, val, v);
                }
            } else {
                LoadScalar64FromAnyCol(inputs[s0], row, val, v);
            }
            vm.reg[dst] = val;
            set_valid(dst, v);
            break;
        }
        case TENZZA_EOP_CONSTANT: {
            if constexpr (kHasVarchar) {
                if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                    if ((ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u) {
                        str_reg[dst] = tenzza::expr::ExprStrSlice{nullptr, 0u, 0u};
                        set_valid(dst, false);
                    } else {
                        const TenzzaExprStringLit &lit = prog.string_lits[s0];
                        str_reg[dst] = tenzza::expr::ExprStrSlice{str_pool_base + lit.offset,
                                                               lit.length, s0};
                        set_valid(dst, true);
                    }
                    break;
                }
            }
            uint64_t val = 0ULL;
            bool v = false;
            tenzza::expr::EvalConstScalar64(ins, val, v);
            vm.reg[dst] = val;
            set_valid(dst, v);
            break;
        }
        case TENZZA_EOP_REFERENCE: {
            if constexpr (kHasVarchar) {
                if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                    str_reg[dst] = str_reg[s0];
                    set_valid(dst, get_valid(s0));
                    break;
                }
            }
            vm.reg[dst] = vm.reg[s0];
            set_valid(dst, get_valid(s0));
            break;
        }
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
        case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_DECIMAL_DIV: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tenzza::expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8, ins.imm_i64,
                                       vm.reg[s0], vm.reg[s1], res, rv, overflow);
                vm.reg[dst] = res;
                set_valid(dst, rv);
            }
            break;
        }
        case TENZZA_EOP_DECIMAL128_ADD:
        case TENZZA_EOP_DECIMAL128_SUB:
        case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_DECIMAL128_DIV: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tenzza::expr::d128::EvalDecimal128ArithTo64(
                    op, ins.aux_u8, ins.imm_i64, vm.reg[s0], vm.reg[s1], res, rv, overflow);
                vm.reg[dst] = res;
                set_valid(dst, rv);
            }
            break;
        }
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalUnary64(op, ins.result_type, vm.reg[s0], res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                bool r = false;
                if constexpr (kHasVarchar) {
                    r = (s0_dt == TENZZA_DTYPE_VARCHAR)
                            ? tenzza::expr::varchar_cmp::FastEvalCompareStr(op, str_reg[s0], str_reg[s1])
                            : tenzza::expr::EvalCompare64(op, s0_dt, vm.reg[s0], vm.reg[s1]);
                } else {
                    r = tenzza::expr::EvalCompare64(op, s0_dt, vm.reg[s0], vm.reg[s1]);
                }
                vm.reg[dst] = r ? 1ULL : 0ULL;
                set_valid(dst, true);
            }
            break;
        }
        case TENZZA_EOP_AND: {
            bool ov = false, oval = false;
            tenzza::runtime::semantics::SqlAnd(vm.reg[s0] != 0ULL, get_valid(s0), vm.reg[s1] != 0ULL,
                                   get_valid(s1), ov, oval);
            vm.reg[dst] = ov ? 1ULL : 0ULL;
            set_valid(dst, oval);
            break;
        }
        case TENZZA_EOP_OR: {
            bool ov = false, oval = false;
            tenzza::runtime::semantics::SqlOr(vm.reg[s0] != 0ULL, get_valid(s0), vm.reg[s1] != 0ULL,
                                  get_valid(s1), ov, oval);
            vm.reg[dst] = ov ? 1ULL : 0ULL;
            set_valid(dst, oval);
            break;
        }
        case TENZZA_EOP_NOT: {
            const bool av = get_valid(s0);
            vm.reg[dst] = (av && vm.reg[s0] == 0ULL) ? 1ULL : 0ULL;
            set_valid(dst, av);
            break;
        }
        case TENZZA_EOP_IS_NULL:
            vm.reg[dst] = get_valid(s0) ? 0ULL : 1ULL;
            set_valid(dst, true);
            break;
        case TENZZA_EOP_IS_NOT_NULL:
            vm.reg[dst] = get_valid(s0) ? 1ULL : 0ULL;
            set_valid(dst, true);
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else if (ins.flags & tenzza::expr::cast::kLogicalCast) {
                const auto r = tenzza::expr::cast::CastLogical64(
                    ins.imm_u64, s0_dt, ins.result_type, vm.reg[s0], op == TENZZA_EOP_TRY_CAST);
                vm.reg[dst] = r.value;
                set_valid(dst, r.valid != 0u);
                if (r.failed) overflow = true;
            } else if (op == TENZZA_EOP_TRY_CAST) {
                uint64_t res = 0ULL;
                bool tv = false;
                tenzza::expr::EvalTryCast64(s0_dt, ins.result_type, ins.aux_u8, vm.reg[s0], res, tv);
                vm.reg[dst] = res;
                set_valid(dst, tv);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalCast64(s0_dt, ins.result_type, vm.reg[s0], res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TENZZA_EOP_CASE_WHEN: {
            chosen = (get_valid(s0) && vm.reg[s0] != 0ULL) ? s1 : s2;
            if constexpr (kHasVarchar) {
                if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                    str_reg[dst] = str_reg[chosen];
                    set_valid(dst, get_valid(chosen));
                    break;
                }
            }
            vm.reg[dst] = vm.reg[chosen];
            set_valid(dst, get_valid(chosen));
            break;
        }
        case TENZZA_EOP_COALESCE: {
            chosen = get_valid(s0) ? s0 : s1;
            if constexpr (kHasVarchar) {
                if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                    str_reg[dst] = str_reg[chosen];
                    set_valid(dst, get_valid(chosen));
                    break;
                }
            }
            vm.reg[dst] = vm.reg[chosen];
            set_valid(dst, get_valid(chosen));
            break;
        }
        case TENZZA_EOP_NULLIF: {
            bool is_null_out = !get_valid(s0);
            if (!is_null_out && get_valid(s1)) {
                if constexpr (kHasVarchar) {
                    is_null_out = (ins.result_type == TENZZA_DTYPE_VARCHAR)
                                      ? tenzza::expr::varchar_cmp::FastEvalCompareStr(
                                            TENZZA_EOP_EQUAL, str_reg[s0], str_reg[s1])
                                      : tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, ins.result_type,
                                                                 vm.reg[s0], vm.reg[s1]);
                } else {
                    is_null_out = tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, ins.result_type,
                                                           vm.reg[s0], vm.reg[s1]);
                }
            }
            if constexpr (kHasVarchar) {
                if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                    str_reg[dst] =
                        is_null_out ? tenzza::expr::ExprStrSlice{nullptr, 0u, 0u} : str_reg[s0];
                    set_valid(dst, !is_null_out);
                    break;
                }
            }
            vm.reg[dst] = is_null_out ? 0ULL : vm.reg[s0];
            set_valid(dst, !is_null_out);
            break;
        }
        case TENZZA_EOP_EXTRACT_YEAR:
        case TENZZA_EOP_DATE_TRUNC_SECOND:
        case TENZZA_EOP_DATE_TRUNC_MINUTE:
        case TENZZA_EOP_DATE_TRUNC_HOUR:
        case TENZZA_EOP_DATE_TRUNC_DAY:
        case TENZZA_EOP_DATE_TRUNC_WEEK:
        case TENZZA_EOP_DATE_TRUNC_MONTH:
        case TENZZA_EOP_DATE_TRUNC_QUARTER:
        case TENZZA_EOP_DATE_TRUNC_YEAR:
        case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_EXTRACT_SECOND:
        case TENZZA_EOP_EXTRACT_HOUR:
        case TENZZA_EOP_EXTRACT_DAY:
        case TENZZA_EOP_EXTRACT_MONTH:
        case TENZZA_EOP_EXTRACT_QUARTER:
        case TENZZA_EOP_EXTRACT_DOW:
        case TENZZA_EOP_EXTRACT_DOY:
        case TENZZA_EOP_EXTRACT_WEEK:
        case TENZZA_EOP_EXTRACT_EPOCH:
        case TENZZA_EOP_TIMESTAMP_TO_DATE: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool tv = true;
                tenzza::expr::EvalTemporal64(op, s0_dt, ins.result_type, vm.reg[s0], res, &tv);
                vm.reg[dst] = res;
                set_valid(dst, tv);
            }
            break;
        }
        case TENZZA_EOP_STRING_PRED_REF: {
            const uint8_t raw = d_string_preds[static_cast<uint64_t>(s0) * total_rows + row];
            vm.reg[dst] = (raw == 1u) ? 1ULL : 0ULL;
            set_valid(dst, raw < 2u);
            break;
        }
        case TENZZA_EOP_STRING_SLICE_LIT: {
            if constexpr (kHasVarchar) {
                if ((ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u) {
                    str_reg[dst] = tenzza::expr::ExprStrSlice{nullptr, 0u, 0u};
                    set_valid(dst, false);
                } else {
                    const TenzzaExprStringLit &lit = prog.string_lits[s0];
                    str_reg[dst] =
                        tenzza::expr::ExprStrSlice{str_pool_base + lit.offset, lit.length, s0};
                    set_valid(dst, true);
                }
            }
            break;
        }
        case TENZZA_EOP_STRING_SUBSTR: {
            if constexpr (kHasVarchar) {
                const uint8_t mode = meta.substr_mode[pc];
                const bool use_rs = (mode & tenzza::expr::kSubstrModeRegStart) != 0u;
                const bool use_rl = (mode & tenzza::expr::kSubstrModeRegLen) != 0u;
                if (!get_valid(s0) || (use_rs && !get_valid(s1)) || (use_rl && !get_valid(s2))) {
                    str_reg[dst] = tenzza::expr::ExprStrSlice{nullptr, 0u, 0u};
                    set_valid(dst, false);
                } else {
                    const int64_t st = use_rs ? static_cast<int64_t>(vm.reg[s1]) : ins.imm_i64;
                    const bool to_end = !use_rl && (ins.imm_u64 == UINT64_MAX);
                    const int64_t ln = use_rl ? static_cast<int64_t>(vm.reg[s2])
                                              : (to_end ? 0LL : static_cast<int64_t>(ins.imm_u64));
                    str_reg[dst] = tenzza::expr::EvalSubstringSlice(
                        str_reg[s0], st, ln, to_end, (ins.flags & tenzza::expr::kInstrFlagUtf8) != 0u);
                    set_valid(dst, true);
                }
            }
            break;
        }
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
        case TENZZA_EOP_ROUND:
        case TENZZA_EOP_SIGN:
        case TENZZA_EOP_SQRT:
        case TENZZA_EOP_POW:
        case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10:
        case TENZZA_EOP_EXP: {
            const bool has_reg_b =
                (op == TENZZA_EOP_POW) ||
                (op == TENZZA_EOP_ROUND && s1 != tenzza::expr::kExprUnusedReg);
            if (!get_valid(s0) || (has_reg_b && !get_valid(s1))) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                EvalMathOp64(op, ins.result_type, s0_dt, s1_dt, vm.reg[s0],
                             has_reg_b ? vm.reg[s1] : 0ULL, ins.imm_i64, has_reg_b, res,
                             overflow);
                vm.reg[dst] = res;
                set_valid(dst, !overflow);
            }
            break;
        }
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST: {
            const bool v0 = get_valid(s0);
            const bool v1 = get_valid(s1);
            if (!v0 && !v1) {
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                        str_reg[dst] = tenzza::expr::ExprStrSlice{nullptr, 0u, 0u};
                        set_valid(dst, false);
                        break;
                    }
                }
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else if (v0 && !v1) {
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                        str_reg[dst] = str_reg[s0];
                        set_valid(dst, true);
                        break;
                    }
                }
                vm.reg[dst] = vm.reg[s0];
                set_valid(dst, true);
            } else if (!v0 && v1) {
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                        str_reg[dst] = str_reg[s1];
                        set_valid(dst, true);
                        break;
                    }
                }
                vm.reg[dst] = vm.reg[s1];
                set_valid(dst, true);
            } else {
                const uint8_t cmp_op = (op == TENZZA_EOP_GREATEST) ? TENZZA_EOP_GREATER_THAN
                                                                 : TENZZA_EOP_LESS_THAN;
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                        const bool take_s1 =
                            tenzza::expr::EvalCompareStr(cmp_op, str_reg[s1], str_reg[s0]);
                        str_reg[dst] = take_s1 ? str_reg[s1] : str_reg[s0];
                        set_valid(dst, true);
                        break;
                    }
                }
                const bool take_s1 =
                    tenzza::expr::EvalCompare64(cmp_op, ins.result_type, vm.reg[s1], vm.reg[s0]);
                vm.reg[dst] = take_s1 ? vm.reg[s1] : vm.reg[s0];
                set_valid(dst, true);
            }
            break;
        }
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], vm.reg[s1], res,
                                           overflow);
                vm.reg[dst] = res;
                set_valid(dst, !overflow);
            }
            break;
        }
        case TENZZA_EOP_BIT_NOT: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                tenzza::expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], 0ULL, res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = get_valid(s0);
            const bool v1 = get_valid(s1);
            bool is_eq = false;
            if (!v0 && !v1) {
                is_eq = true;
            } else if (v0 && v1) {
                if constexpr (kHasVarchar) {
                    is_eq = (s0_dt == TENZZA_DTYPE_VARCHAR)
                                ? tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL, str_reg[s0],
                                                            str_reg[s1])
                                : tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, s0_dt, vm.reg[s0],
                                                           vm.reg[s1]);
                } else {
                    is_eq = tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, s0_dt, vm.reg[s0], vm.reg[s1]);
                }
            }
            const bool res = (op == TENZZA_EOP_IS_DISTINCT_FROM) ? !is_eq : is_eq;
            vm.reg[dst] = res ? 1ULL : 0ULL;
            set_valid(dst, true);
            break;
        }
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE: {
            vm.reg[dst] = tenzza::expr::EvalIsBoolTest(op, vm.reg[s0], get_valid(s0));
            set_valid(dst, true);
            break;
        }
        case TENZZA_EOP_EPOCH_MS: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                EvalExtendedOp64(op, ins.result_type, s0_dt, 0u, 0u, ins.aux_u8, ins.imm_i64,
                                 ins.imm_u64, vm.reg[s0], 0ULL, 0ULL, false, res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, !overflow);
            }
            break;
        }
        case TENZZA_EOP_MAKE_DATE: {
            if (!get_valid(s0) || !get_valid(s1) || !get_valid(s2)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                EvalExtendedOp64(op, ins.result_type, s0_dt, s1_dt, s2_dt, ins.aux_u8, ins.imm_i64,
                                 ins.imm_u64, vm.reg[s0], vm.reg[s1], vm.reg[s2], true, res,
                                 overflow);
                vm.reg[dst] = res;
                set_valid(dst, !overflow);
            }
            break;
        }
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        case TENZZA_EOP_DECIMAL_ROUND:
        case TENZZA_EOP_DECIMAL_TRUNC: {
            const bool has_reg_b = (s1 != tenzza::expr::kExprUnusedReg);
            if (!get_valid(s0) || (has_reg_b && !get_valid(s1))) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                EvalExtendedOp64(op, ins.result_type, s0_dt, s1_dt, 0u, ins.aux_u8, ins.imm_i64,
                                 ins.imm_u64, vm.reg[s0], has_reg_b ? vm.reg[s1] : 0ULL, 0ULL,
                                 has_reg_b, res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, !overflow);
            }
            break;
        }
        default:
            break;
        }
        if constexpr (kDeferErrors) {
            if (overflow || pending != 0u) {
                uint8_t mode = 0u;
                if constexpr (kHasVarchar) mode = meta.substr_mode[pc];
                pending = tenzza::expr::PropagateRowError(pending, overflow, op, dst, s0, s1, s2,
                                                       chosen, mode);
                overflow = false;
            }
        }
    }

    const uint8_t out_r = prog.output_reg;
    if constexpr (kDeferErrors) overflow = ((pending >> out_r) & 1u) != 0u;
    out_valid = get_valid(out_r);
    if constexpr (kHasVarchar) {
        if (prog.output_dtype == TENZZA_DTYPE_VARCHAR) {
            out_str = out_valid ? str_reg[out_r] : tenzza::expr::ExprStrSlice{nullptr, 0u, 0u};
            out_scalar = 0ULL;
            return;
        }
    }
    out_scalar = out_valid ? vm.reg[out_r] : 0ULL;
    out_str = tenzza::expr::ExprStrSlice{nullptr, 0u, 0u};
}

template <bool kHasVarchar, bool kHasCompFixed = false>
__global__ __launch_bounds__(kBlockThreads) void EvalVmFixedKernel(
    const TenzzaExprProgramDesc *d_prog, const tenzza::expr::ExprProgramMeta *d_meta,
    const tenzza::expr::ExprDeviceCol *d_inputs,
    const tenzza::expr::CompressedFixedColDev *d_comp_inputs, uint32_t num_inputs,
    const uint8_t *d_string_preds, uint64_t row_count, void *dst_data, uint64_t *dst_valid,
    uint32_t *d_flags) {
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_inputs[tenzza::expr::kExprMaxInputsInline];
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ alignas(tenzza::expr::CompressedFixedColDev) uint8_t
        s_comp_raw[kHasCompFixed ? (tenzza::expr::kCompFixedMaxInputs *
                                    sizeof(tenzza::expr::CompressedFixedColDev))
                                 : 1u];
    __shared__ std::conditional_t<kHasCompFixed, tenzza::expr::BlockFixedSegCache, EmptyCompSmem>
        s_seg_cache;

    const tenzza::expr::ExprDeviceCol *inputs =
        LoadProgramToShared(d_prog, d_meta, d_inputs, num_inputs, s_prog, s_meta, s_inputs);
    const tenzza::expr::CompressedFixedColDev *comp_in = nullptr;
    if constexpr (kHasCompFixed) {
        auto *s_comp = reinterpret_cast<tenzza::expr::CompressedFixedColDev *>(s_comp_raw);
        comp_in = LoadCompColsToShared(d_comp_inputs, num_inputs, s_comp);
        tenzza::expr::InitBlockFixedSegCache(s_seg_cache);
    } else {
        (void)d_comp_inputs;
        (void)s_comp_raw;
        (void)s_seg_cache;
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t out_dtype = s_prog.output_dtype;
    const uint32_t cache_cols = (num_inputs < tenzza::expr::kCompFixedMaxInputs)
                                    ? num_inputs
                                    : tenzza::expr::kCompFixedMaxInputs;
    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;
    uint32_t local_fb = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const tenzza::expr::BlockFixedSegCache *cache_ptr = nullptr;
        if constexpr (kHasCompFixed) {
            const uint64_t block_end =
                (block_row + kBlockThreads < row_count) ? (block_row + kBlockThreads) : row_count;
            tenzza::expr::LoadBlockFixedSegCache(comp_in, cache_cols, block_row, block_end - 1ULL,
                                                 s_seg_cache);
            cache_ptr = &s_seg_cache;
        }
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < row_count) {
            uint64_t out_scalar = 0ULL;
            tenzza::expr::ExprStrSlice out_str{nullptr, 0u, 0u};
            bool out_valid = false;
            bool overflow = false;
            bool need_fb = false;
            EvalVmRow<kHasVarchar, true, kHasCompFixed>(
                s_prog, s_meta, inputs, d_string_preds, row_count, row, s_prog.string_pool,
                out_scalar, out_str, out_valid, overflow, comp_in, cache_ptr, &need_fb);
            if constexpr (kHasCompFixed) {
                if (need_fb) {
                    local_fb = 1u;
                } else {
                    if (overflow) local_overflow = 1u;
                    if (out_valid && !overflow) {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_scalar);
                        valid_flag = 1u;
                    } else {
                        tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                        if (!overflow) local_null = 1u;
                    }
                }
            } else {
                (void)need_fb;
                if (overflow) local_overflow = 1u;
                if (out_valid && !overflow) {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_scalar);
                    valid_flag = 1u;
                } else {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                    if (!overflow) local_null = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, row_count, dst_valid);
        if constexpr (kHasCompFixed) {
            if (dst_valid == nullptr) __syncthreads();
        }
    }

    if (local_overflow != 0u) RecordDeviceOverflow(&d_flags[0]);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
    if constexpr (kHasCompFixed) {
        if (local_fb != 0u) atomicOr(&d_flags[2], 1u);
    } else {
        (void)local_fb;
    }
}

// Inline-parameter fixed-width VM kernel: receives VmInlineFixedBundle directly by value in
// kernel arguments (0 H2D staging, 0 SMEM program copies). When kTrackNulls is false (provably
// non-null output and overflow-free program), writes all-valid bitmask words directly with zero
// __syncthreads(), zero SMEM, and zero d_flags atomics/D2H readback.
template <bool kTrackNulls, bool kDeferErrors = false>
__global__ __launch_bounds__(kBlockThreads) void EvalVmFixedInlineKernel(
    VmInlineFixedBundle bundle, const uint8_t *d_string_preds, uint64_t row_count, void *dst_data,
    uint64_t *dst_valid, uint32_t *d_flags) {
#if !(defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
    __shared__ uint8_t s_valid[kTrackNulls ? kBlockThreads : 1u];
    if constexpr (!kTrackNulls) {
        (void)s_valid;
    }
#endif
    if constexpr (!kTrackNulls) {
        (void)d_flags;
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t out_dtype = bundle.output_dtype;
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto *dst_valid_u32 = reinterpret_cast<uint32_t *>(dst_valid);
    const uint64_t total_valid_halves = ((row_count + 63ULL) >> 6u) << 1u;
#endif
    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < row_count) {
            uint64_t out_scalar = 0ULL;
            tenzza::expr::ExprStrSlice out_str{nullptr, 0u, 0u};
            bool out_valid = false;
            bool overflow = false;
            EvalVmRow<false, kDeferErrors>(bundle, bundle, bundle.cols, d_string_preds, row_count,
                                           row, nullptr, out_scalar, out_str, out_valid, overflow);
            if constexpr (kTrackNulls) {
                if (overflow) local_overflow = 1u;
                if (out_valid && !overflow) {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_scalar);
                    valid_flag = 1u;
                } else {
                    tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                    if (!overflow) local_null = 1u;
                }
            } else {
                tenzza::expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_scalar);
            }
        }
        if constexpr (kTrackNulls) {
            if (dst_valid != nullptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint32_t m32 = __ballot_sync(0xFFFFFFFFu, valid_flag != 0u);
                if ((tid & 31u) == 0u) {
                    const uint64_t hidx = (block_row >> 5u) + (tid >> 5u);
                    if (hidx < total_valid_halves) {
                        dst_valid_u32[hidx] = m32;
                    }
                }
#else
                PackBlockValidBits(s_valid, valid_flag, block_row, row_count, dst_valid);
#endif
            }
        } else {
            (void)valid_flag;
            if (dst_valid != nullptr && tid < 4u) {
                const uint64_t word_idx = (block_row >> 6u) + tid;
                const uint64_t word_base = word_idx << 6u;
                if (word_base < row_count) {
                    const uint64_t rem = row_count - word_base;
                    dst_valid[word_idx] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
                }
            }
        }
    }

    if constexpr (kTrackNulls) {
        if (local_overflow != 0u) RecordDeviceOverflow(&d_flags[0]);
        if (local_null != 0u) atomicOr(&d_flags[1], 1u);
    } else {
        (void)local_overflow;
        (void)local_null;
    }
}

template <bool kHasCompFixed = false>
__global__ __launch_bounds__(kBlockThreads) void EvalVmVarcharPass1Kernel(
    const TenzzaExprProgramDesc *d_prog, const tenzza::expr::ExprProgramMeta *d_meta,
    const tenzza::expr::ExprDeviceCol *d_inputs,
    const tenzza::expr::CompressedFixedColDev *d_comp_inputs, uint32_t num_inputs,
    const uint8_t *d_string_preds, uint64_t row_count, uint32_t *d_len_scratch,
    uint32_t *dst_lengths, uint64_t *dst_valid, uint32_t *d_flags,
    unsigned long long *d_total_bytes) {
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_inputs[tenzza::expr::kExprMaxInputsInline];
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ alignas(tenzza::expr::CompressedFixedColDev) uint8_t
        s_comp_raw[kHasCompFixed ? (tenzza::expr::kCompFixedMaxInputs *
                                    sizeof(tenzza::expr::CompressedFixedColDev))
                                 : 1u];
    __shared__ std::conditional_t<kHasCompFixed, tenzza::expr::BlockFixedSegCache, EmptyCompSmem>
        s_seg_cache;

    const tenzza::expr::ExprDeviceCol *inputs =
        LoadProgramToShared(d_prog, d_meta, d_inputs, num_inputs, s_prog, s_meta, s_inputs);
    const tenzza::expr::CompressedFixedColDev *comp_in = nullptr;
    if constexpr (kHasCompFixed) {
        auto *s_comp = reinterpret_cast<tenzza::expr::CompressedFixedColDev *>(s_comp_raw);
        comp_in = LoadCompColsToShared(d_comp_inputs, num_inputs, s_comp);
        tenzza::expr::InitBlockFixedSegCache(s_seg_cache);
    } else {
        (void)d_comp_inputs;
        (void)s_comp_raw;
        (void)s_seg_cache;
    }

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_len_scratch[row_count] = 0u;

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint32_t cache_cols = (num_inputs < tenzza::expr::kCompFixedMaxInputs)
                                    ? num_inputs
                                    : tenzza::expr::kCompFixedMaxInputs;
    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;
    uint32_t local_fb = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const tenzza::expr::BlockFixedSegCache *cache_ptr = nullptr;
        if constexpr (kHasCompFixed) {
            const uint64_t block_end =
                (block_row + kBlockThreads < row_count) ? (block_row + kBlockThreads) : row_count;
            tenzza::expr::LoadBlockFixedSegCache(comp_in, cache_cols, block_row, block_end - 1ULL,
                                                 s_seg_cache);
            cache_ptr = &s_seg_cache;
        }
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        uint32_t len = 0u;
        if (row < row_count) {
            uint64_t out_scalar = 0ULL;
            tenzza::expr::ExprStrSlice out_str{nullptr, 0u, 0u};
            bool out_valid = false;
            bool overflow = false;
            bool need_fb = false;
            EvalVmRow<true, true, kHasCompFixed>(s_prog, s_meta, inputs, d_string_preds, row_count,
                                                 row, s_prog.string_pool, out_scalar, out_str,
                                                 out_valid, overflow, comp_in, cache_ptr, &need_fb);
            if constexpr (kHasCompFixed) {
                if (need_fb) {
                    local_fb = 1u;
                } else {
                    if (overflow) local_overflow = 1u;
                    if (out_valid && !overflow) {
                        len = out_str.len;
                        valid_flag = 1u;
                        thread_bytes += static_cast<uint64_t>(len);
                    } else if (!overflow) {
                        local_null = 1u;
                    }
                }
            } else {
                (void)need_fb;
                if (overflow) local_overflow = 1u;
                if (out_valid && !overflow) {
                    len = out_str.len;
                    valid_flag = 1u;
                    thread_bytes += static_cast<uint64_t>(len);
                } else if (!overflow) {
                    local_null = 1u;
                }
            }
            d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, row_count, dst_valid);
        if constexpr (kHasCompFixed) {
            if (dst_valid == nullptr) __syncthreads();
        }
    }

    s_bytes[tid] = thread_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
    if (local_overflow != 0u) RecordDeviceOverflow(&d_flags[0]);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
    if constexpr (kHasCompFixed) {
        if (local_fb != 0u) atomicOr(&d_flags[2], 1u);
    } else {
        (void)local_fb;
    }
}

template <bool kHasCompFixed = false>
__global__ __launch_bounds__(kBlockThreads) void EvalVmVarcharPass2Kernel(
    const TenzzaExprProgramDesc *d_prog, const tenzza::expr::ExprProgramMeta *d_meta,
    const tenzza::expr::ExprDeviceCol *d_inputs,
    const tenzza::expr::CompressedFixedColDev *d_comp_inputs, uint32_t num_inputs,
    const uint8_t *d_string_preds, uint64_t row_count, const uint32_t *dst_offsets,
    uint8_t *dst_chars) {
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_inputs[tenzza::expr::kExprMaxInputsInline];
    __shared__ alignas(tenzza::expr::CompressedFixedColDev) uint8_t
        s_comp_raw[kHasCompFixed ? (tenzza::expr::kCompFixedMaxInputs *
                                    sizeof(tenzza::expr::CompressedFixedColDev))
                                 : 1u];
    __shared__ std::conditional_t<kHasCompFixed, tenzza::expr::BlockFixedSegCache, EmptyCompSmem>
        s_seg_cache;

    const tenzza::expr::ExprDeviceCol *inputs =
        LoadProgramToShared(d_prog, d_meta, d_inputs, num_inputs, s_prog, s_meta, s_inputs);
    const tenzza::expr::CompressedFixedColDev *comp_in = nullptr;
    if constexpr (kHasCompFixed) {
        auto *s_comp = reinterpret_cast<tenzza::expr::CompressedFixedColDev *>(s_comp_raw);
        comp_in = LoadCompColsToShared(d_comp_inputs, num_inputs, s_comp);
        tenzza::expr::InitBlockFixedSegCache(s_seg_cache);
    } else {
        (void)d_comp_inputs;
        (void)s_comp_raw;
        (void)s_seg_cache;
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint32_t cache_cols = (num_inputs < tenzza::expr::kCompFixedMaxInputs)
                                    ? num_inputs
                                    : tenzza::expr::kCompFixedMaxInputs;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const tenzza::expr::BlockFixedSegCache *cache_ptr = nullptr;
        if constexpr (kHasCompFixed) {
            const uint64_t block_end =
                (block_row + kBlockThreads < row_count) ? (block_row + kBlockThreads) : row_count;
            tenzza::expr::LoadBlockFixedSegCache(comp_in, cache_cols, block_row, block_end - 1ULL,
                                                 s_seg_cache);
            cache_ptr = &s_seg_cache;
        }
        const uint64_t row = block_row + tid;
        if (row < row_count) {
            uint64_t out_scalar = 0ULL;
            tenzza::expr::ExprStrSlice out_str{nullptr, 0u, 0u};
            bool out_valid = false;
            bool overflow = false;
            bool need_fb = false;
            EvalVmRow<true, true, kHasCompFixed>(s_prog, s_meta, inputs, d_string_preds, row_count,
                                                 row, s_prog.string_pool, out_scalar, out_str,
                                                 out_valid, overflow, comp_in, cache_ptr, &need_fb);
            if (!need_fb && out_valid && !overflow && out_str.len > 0u && out_str.ptr != nullptr) {
                uint8_t *dp = dst_chars + dst_offsets[row];
                const uint8_t *sp = out_str.ptr;
                for (uint32_t k = 0u; k < out_str.len; ++k) {
                    dp[k] = sp[k];
                }
            }
        }
        if constexpr (kHasCompFixed) {
            __syncthreads();
        }
    }
}

struct StageHeader {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
};

int32_t StageProgramBundle(const TenzzaExprProgramDesc *prog, const tenzza::expr::ExprProgramMeta &meta,
                           const TenzzaColumnView *inputs, uint32_t num_inputs, uint64_t row_count,
                           int32_t device_id, bool allow_comp_fixed,
                           std::vector<std::shared_ptr<void>> &pins, uint8_t *h_meta, BumpAlloc &ba,
                           hipStream_t stream, TenzzaExprProgramDesc **d_prog_out,
                           tenzza::expr::ExprProgramMeta **d_meta_out,
                           tenzza::expr::ExprDeviceCol **d_inputs_out,
                           tenzza::expr::CompressedFixedColDev **d_comp_out,
                           bool &any_comp_used_out) {
    any_comp_used_out = false;
    auto *d_prog = ba.Alloc<TenzzaExprProgramDesc>(1u);
    auto *d_meta = ba.Alloc<tenzza::expr::ExprProgramMeta>(1u);
    tenzza::expr::ExprDeviceCol *d_in = nullptr;
    tenzza::expr::CompressedFixedColDev *d_comp = nullptr;
    if (num_inputs > 0u) {
        d_in = ba.Alloc<tenzza::expr::ExprDeviceCol>(num_inputs);
        if (!d_in) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        if (allow_comp_fixed) {
            d_comp = ba.Alloc<tenzza::expr::CompressedFixedColDev>(num_inputs);
            if (!d_comp) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }
    }
    if (!d_prog || !d_meta) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    auto *h_hdr = reinterpret_cast<StageHeader *>(h_meta);
    std::memcpy(&h_hdr->prog, prog, sizeof(TenzzaExprProgramDesc));
    std::memcpy(&h_hdr->meta, &meta, sizeof(tenzza::expr::ExprProgramMeta));

    if (HipFail(hipMemcpyAsync(d_prog, &h_hdr->prog, sizeof(TenzzaExprProgramDesc),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_meta, &h_hdr->meta, sizeof(tenzza::expr::ExprProgramMeta),
                               hipMemcpyHostToDevice, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    if (num_inputs > 0u) {
        const size_t in_off = AlignUp(sizeof(StageHeader), 64u);
        const size_t inputs_bytes =
            static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::ExprDeviceCol);
        auto *h_in = reinterpret_cast<tenzza::expr::ExprDeviceCol *>(h_meta + in_off);
        auto *h_comp = allow_comp_fixed
                           ? reinterpret_cast<tenzza::expr::CompressedFixedColDev *>(
                                 h_meta + in_off + AlignUp(inputs_bytes, 64u))
                           : nullptr;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            if (allow_comp_fixed && inputs[i].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
                inputs[i].dtype != TENZZA_DTYPE_VARCHAR && inputs[i].dtype != TENZZA_DTYPE_I128) {
                bool used_c = false;
                const int32_t rrc = tenzza::expr::ResolveCompressedOrFlatCol(
                    inputs[i], row_count, device_id, pins, h_comp[i], used_c);
                if (rrc != TENZZA_EXPR_OK) return rrc;
                h_in[i] = tenzza::expr::ExprDeviceCol{};
                if (used_c) {
                    any_comp_used_out = true;
                } else {
                    h_in[i].data = h_comp[i].data;
                    h_in[i].valid_bits = h_comp[i].valid_bits;
                    h_in[i].valid_u8 = h_comp[i].valid_u8;
                    h_in[i].row_count = row_count;
                    h_in[i].dtype = h_comp[i].dtype;
                    h_in[i].has_nulls = h_comp[i].has_nulls;
                    h_in[i].fixed_width = h_comp[i].fixed_width;
                    h_in[i].valid_is_u8 = h_comp[i].valid_is_u8;
                }
            } else {
                const int32_t rrc =
                    tenzza::expr::ResolveDeviceCol(inputs[i], row_count, device_id, pins, h_in[i]);
                if (rrc != TENZZA_EXPR_OK) return rrc;
                if (h_comp != nullptr) {
                    h_comp[i] = tenzza::expr::CompressedFixedColDev{};
                }
            }
        }
        if (HipFail(hipMemcpyAsync(d_in, h_in, inputs_bytes, hipMemcpyHostToDevice, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (any_comp_used_out && d_comp != nullptr && h_comp != nullptr) {
            const size_t comp_bytes =
                static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::CompressedFixedColDev);
            if (HipFail(hipMemcpyAsync(d_comp, h_comp, comp_bytes, hipMemcpyHostToDevice, stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
    }

    *d_prog_out = d_prog;
    *d_meta_out = d_meta;
    *d_inputs_out = d_in;
    if (d_comp_out != nullptr) *d_comp_out = any_comp_used_out ? d_comp : nullptr;
    return TENZZA_EXPR_OK;
}

inline bool IsSafeCastNoOverflow(uint8_t src_dt, uint8_t dst_dt) {
    if (src_dt == dst_dt) return true;
    if (src_dt == TENZZA_DTYPE_F64 && dst_dt == TENZZA_DTYPE_F32) return false;
    if (dst_dt == TENZZA_DTYPE_BOOL || dst_dt == TENZZA_DTYPE_F32 || dst_dt == TENZZA_DTYPE_F64) return true;
    if (src_dt == TENZZA_DTYPE_BOOL) {
        return tenzza::expr::IsIntegerDType(dst_dt);
    }
    if (tenzza::expr::IsSignedIntDType(src_dt) && tenzza::expr::IsSignedIntDType(dst_dt)) {
        return tenzza::expr::SignedMinFor(dst_dt) <= tenzza::expr::SignedMinFor(src_dt) &&
               tenzza::expr::SignedMaxFor(dst_dt) >= tenzza::expr::SignedMaxFor(src_dt);
    }
    if (tenzza::expr::IsUnsignedIntDType(src_dt) && tenzza::expr::IsUnsignedIntDType(dst_dt)) {
        return tenzza::expr::UnsignedMaxFor(dst_dt) >= tenzza::expr::UnsignedMaxFor(src_dt);
    }
    if (tenzza::expr::IsUnsignedIntDType(src_dt) && tenzza::expr::IsSignedIntDType(dst_dt)) {
        return tenzza::expr::UnsignedMaxFor(src_dt) <=
               static_cast<uint64_t>(tenzza::expr::SignedMaxFor(dst_dt));
    }
    return false;
}

// Builds a compact by-value VmInlineFixedBundle (compacting referenced TENZZA_EOP_COLUMN indices
// into <= kInlineMaxCols slots) and performs exact register-level nullability + overflow analysis.
// Returns false if the program exceeds inline limits (caller falls back to StageProgramBundle).
bool TryBuildInlineFixedBundle(const TenzzaExprProgramDesc *prog,
                               const tenzza::expr::ExprProgramMeta &meta,
                               const TenzzaColumnView *inputs, uint32_t num_inputs,
                               uint64_t row_count, int32_t device_id,
                               std::vector<std::shared_ptr<void>> &pins,
                               VmInlineFixedBundle &bundle_out, bool &output_may_be_null_out,
                               bool &can_overflow_out, int32_t &err_rc_out) {
    err_rc_out = TENZZA_EXPR_OK;
    output_may_be_null_out = true;
    can_overflow_out = true;

    if (meta.uses_varchar != 0u || meta.produces_varchar != 0u) return false;
    if (prog->num_instructions == 0u || prog->num_instructions > kInlineMaxInstrs) return false;

    std::memset(&bundle_out, 0, sizeof(bundle_out));
    uint8_t orig_col_idx[kInlineMaxCols]{};
    uint8_t used_cols = 0u;

    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        TenzzaExprInstr ins = prog->instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.src0_reg >= num_inputs) {
                err_rc_out = TENZZA_EXPR_ERR_INVALID_ARG;
                return true;
            }
            uint8_t compact = used_cols;
            for (uint8_t c = 0u; c < used_cols; ++c) {
                if (orig_col_idx[c] == ins.src0_reg) {
                    compact = c;
                    break;
                }
            }
            if (compact == used_cols) {
                if (used_cols >= kInlineMaxCols) return false;
                orig_col_idx[used_cols] = ins.src0_reg;
                ++used_cols;
            }
            ins.src0_reg = compact;
        }
        bundle_out.instructions[pc] = ins;
        bundle_out.src0_dtype[pc] = meta.src0_dtype[pc];
        bundle_out.src1_dtype[pc] = meta.src1_dtype[pc];
        bundle_out.src2_dtype[pc] = meta.src2_dtype[pc];
    }
    bundle_out.num_instructions = prog->num_instructions;
    bundle_out.output_reg = prog->output_reg;
    bundle_out.output_dtype = prog->output_dtype;
    bundle_out.num_cols = used_cols;

    for (uint8_t c = 0u; c < used_cols; ++c) {
        tenzza::expr::ExprDeviceCol dc{};
        const int32_t rrc =
            tenzza::expr::ResolveDeviceCol(inputs[orig_col_idx[c]], row_count, device_id, pins, dc);
        if (rrc != TENZZA_EXPR_OK) {
            err_rc_out = rrc;
            return true;
        }
        VmInlineFixedCol ic{};
        ic.data = dc.data;
        ic.dtype = dc.dtype;
        ic.fixed_width = dc.fixed_width;
        if (dc.has_nulls != 0u) {
            const bool has_valid_ptr =
                (dc.valid_is_u8 != 0u) ? (dc.valid_u8 != nullptr) : (dc.valid_bits != nullptr);
            if (has_valid_ptr) {
                ic.valid_bits = dc.valid_bits;
                ic.valid_u8 = dc.valid_u8;
                ic.valid_is_u8 = dc.valid_is_u8;
                ic.has_nulls = 1u;
            }
        }
        bundle_out.cols[c] = ic;
    }

    uint8_t reg_may_null[TENZZA_EXPR_MAX_REGISTERS]{};
    bool can_overflow = false;
    for (uint16_t pc = 0u; pc < bundle_out.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = bundle_out.instructions[pc];
        const uint8_t op = ins.opcode;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;

        switch (op) {
        case TENZZA_EOP_COLUMN:
            reg_may_null[dst] = bundle_out.cols[s0].has_nulls;
            break;
        case TENZZA_EOP_CONSTANT:
            reg_may_null[dst] = ((ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u) ? 1u : 0u;
            break;
        case TENZZA_EOP_REFERENCE:
        case TENZZA_EOP_NOT:
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
        case TENZZA_EOP_SIGN:
        case TENZZA_EOP_EXP:
        case TENZZA_EOP_BIT_NOT:
        case TENZZA_EOP_DATE_TRUNC_SECOND:
        case TENZZA_EOP_DATE_TRUNC_MINUTE:
        case TENZZA_EOP_DATE_TRUNC_HOUR:
        case TENZZA_EOP_DATE_TRUNC_DAY:
        case TENZZA_EOP_DATE_TRUNC_WEEK:
        case TENZZA_EOP_DATE_TRUNC_MONTH:
        case TENZZA_EOP_DATE_TRUNC_QUARTER:
        case TENZZA_EOP_DATE_TRUNC_YEAR:
        case TENZZA_EOP_TIMESTAMP_TO_DATE:
            reg_may_null[dst] = reg_may_null[s0];
            break;
        case TENZZA_EOP_ROUND:
            reg_may_null[dst] =
                (reg_may_null[s0] != 0u ||
                 (s1 != tenzza::expr::kExprUnusedReg && reg_may_null[s1] != 0u))
                    ? 1u
                    : 0u;
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
            reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            if (tenzza::expr::IsIntegerDType(ins.result_type)) can_overflow = true;
            break;
        case TENZZA_EOP_DIVIDE:
            if (ins.result_type == TENZZA_DTYPE_F32 || ins.result_type == TENZZA_DTYPE_F64) {
                reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            } else {
                reg_may_null[dst] = 1u; // Integer div-by-zero yields SQL NULL
                if (tenzza::expr::IsSignedIntDType(ins.result_type)) can_overflow = true;
            }
            break;
        case TENZZA_EOP_INT_DIV:
            reg_may_null[dst] = 1u;
            if (tenzza::expr::IsSignedIntDType(ins.result_type)) can_overflow = true;
            break;
        case TENZZA_EOP_MOD:
            reg_may_null[dst] = 1u;
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_DECIMAL128_ADD:
        case TENZZA_EOP_DECIMAL128_SUB:
        case TENZZA_EOP_DECIMAL128_MUL:
            reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            can_overflow = true;
            break;
        case TENZZA_EOP_DECIMAL_DIV:
        case TENZZA_EOP_DECIMAL128_DIV:
            reg_may_null[dst] = 1u;
            can_overflow = true;
            break;
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
            reg_may_null[dst] = reg_may_null[s0];
            if (tenzza::expr::IsSignedIntDType(ins.result_type)) can_overflow = true;
            break;
        case TENZZA_EOP_CAST:
            reg_may_null[dst] = reg_may_null[s0];
            if ((ins.flags & tenzza::expr::cast::kLogicalCast) ||
                !IsSafeCastNoOverflow(bundle_out.src0_dtype[pc], ins.result_type)) {
                can_overflow = true;
            }
            break;
        case TENZZA_EOP_TRY_CAST: {
            if (ins.flags & tenzza::expr::cast::kLogicalCast) {
                reg_may_null[dst] = 1u;
                can_overflow = true;
                break;
            }
            const bool f64_to_f32 = (bundle_out.src0_dtype[pc] == TENZZA_DTYPE_F64 &&
                                     ins.result_type == TENZZA_DTYPE_F32);
            const bool may_fail = (ins.aux_u8 == 1u) ||
                                  (ins.aux_u8 == 0u &&
                                   (f64_to_f32 || !IsSafeCastNoOverflow(bundle_out.src0_dtype[pc],
                                                                        ins.result_type)));
            reg_may_null[dst] = (reg_may_null[s0] != 0u || may_fail) ? 1u : 0u;
            break;
        }
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR:
        case TENZZA_EOP_POW:
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHR:
            reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            break;
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            reg_may_null[dst] = 0u;
            break;
        case TENZZA_EOP_EPOCH_MS:
            reg_may_null[dst] = reg_may_null[s0];
            can_overflow = true;
            break;
        case TENZZA_EOP_MAKE_DATE:
            reg_may_null[dst] =
                (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u || reg_may_null[s2] != 0u) ? 1u
                                                                                              : 0u;
            can_overflow = true;
            break;
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        case TENZZA_EOP_DECIMAL_ROUND:
        case TENZZA_EOP_DECIMAL_TRUNC:
            reg_may_null[dst] =
                (reg_may_null[s0] != 0u ||
                 (s1 != tenzza::expr::kExprUnusedReg && reg_may_null[s1] != 0u))
                    ? 1u
                    : 0u;
            can_overflow = true;
            break;
        case TENZZA_EOP_CASE_WHEN:
            bundle_out.has_conditional = 1u;
            reg_may_null[dst] = (reg_may_null[s1] != 0u || reg_may_null[s2] != 0u) ? 1u : 0u;
            break;
        case TENZZA_EOP_COALESCE:
            bundle_out.has_conditional = 1u;
            [[fallthrough]];
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST:
            reg_may_null[dst] = (reg_may_null[s0] != 0u && reg_may_null[s1] != 0u) ? 1u : 0u;
            break;
        case TENZZA_EOP_NULLIF:
        case TENZZA_EOP_STRING_PRED_REF:
        case TENZZA_EOP_EXTRACT_YEAR:
        case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_EXTRACT_SECOND:
        case TENZZA_EOP_EXTRACT_HOUR:
        case TENZZA_EOP_EXTRACT_DAY:
        case TENZZA_EOP_EXTRACT_MONTH:
        case TENZZA_EOP_EXTRACT_QUARTER:
        case TENZZA_EOP_EXTRACT_DOW:
        case TENZZA_EOP_EXTRACT_DOY:
        case TENZZA_EOP_EXTRACT_WEEK:
        case TENZZA_EOP_EXTRACT_EPOCH:
            reg_may_null[dst] = 1u;
            break;
        case TENZZA_EOP_SQRT:
        case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10:
        case TENZZA_EOP_BIT_SHL:
            reg_may_null[dst] = 1u;
            can_overflow = true;
            break;
        default:
            reg_may_null[dst] = 1u;
            can_overflow = true;
            break;
        }
    }

    output_may_be_null_out = (reg_may_null[bundle_out.output_reg] != 0u);
    can_overflow_out = can_overflow;
    return true;
}

int32_t DispatchVmFixed(const TenzzaExprProgramDesc *prog, const tenzza::expr::ExprProgramMeta &meta,
                        const TenzzaColumnView *inputs, uint32_t num_inputs,
                        const uint8_t *d_string_preds, uint64_t row_count,
                        TenzzaColumnView *dst_out, int32_t device_id) {
    const bool direct_bitmask_bool =
        (dst_out->d_data == nullptr && prog->output_dtype == TENZZA_DTYPE_BOOL &&
         dst_out->d_valid_bits != nullptr);
    bool any_fixed_comp_ref = false;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (inputs[i].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            any_fixed_comp_ref = true;
            break;
        }
    }
    // Direct-to-bitmask BOOL predicate mode or compressed TENZZA_COL_FIXED_COMP inputs:
    // run 0-spill 8-scalar-register / __shared__-cached VM directly on compressed segments
    // (avoiding 400-800 MB EnsureFixedCompFlat unpacks). Falls back cleanly if DELTA_FOR hits.
    bool fast_comp_failed = false;
    if (meta.uses_varchar == 0u && meta.uses_int128 == 0u &&
        (direct_bitmask_bool || any_fixed_comp_ref)) {
        const int32_t frc = tenzza::expr::fast::DispatchFastVmFixed(
            prog, meta, inputs, num_inputs, d_string_preds, row_count, dst_out, device_id,
            /*allow_compressed=*/true);
        if (frc != 1) return frc;
        if (any_fixed_comp_ref) fast_comp_failed = true;
        if (direct_bitmask_bool) {
            return tenzza::expr::fast::DispatchFastVmFixed(
                prog, meta, inputs, num_inputs, d_string_preds, row_count, dst_out, device_id,
                /*allow_compressed=*/false);
        }
    }

    uint8_t fast_col_idx = 0u;
    uint8_t fast_op = 0u;
    uint8_t fast_mid_dt = 0u;
    uint8_t fast_out_dt = 0u;
    bool fast_has_cast = false;
    if (TryMatchFastTemporalProgram(prog, meta, num_inputs, fast_col_idx, fast_op, fast_mid_dt,
                                    fast_out_dt, fast_has_cast)) {
        std::vector<std::shared_ptr<void>> pins;
        tenzza::expr::ExprDeviceCol col0{};
        const int32_t rrc =
            tenzza::expr::ResolveDeviceCol(inputs[fast_col_idx], row_count, device_id, pins, col0);
        if (rrc != TENZZA_EXPR_OK) return rrc;

        const bool fast_in_nullable =
            (col0.has_nulls != 0u) &&
            ((col0.valid_is_u8 != 0u) ? (col0.valid_u8 != nullptr) : (col0.valid_bits != nullptr));
        const bool fast_op_can_null =
            (fast_op != TENZZA_EOP_DATE_TRUNC_SECOND && fast_op != TENZZA_EOP_DATE_TRUNC_MINUTE &&
             fast_op != TENZZA_EOP_DATE_TRUNC_HOUR && fast_op != TENZZA_EOP_DATE_TRUNC_DAY &&
             fast_op != TENZZA_EOP_TIMESTAMP_TO_DATE);
        const bool fast_can_overflow =
            fast_has_cast && !IsSafeCastNoOverflow(fast_mid_dt, fast_out_dt);
        const bool need_flags = fast_in_nullable || fast_op_can_null || fast_can_overflow;

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, need_flags ? kScratchAlign : 0u, device_id);
        if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        if (need_flags && !sc.Ensure(kScratchAlign, 64u, device_id)) {
            return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        }

        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        uint32_t *d_flags = nullptr;
        if (need_flags) {
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            d_flags = ba.Alloc<uint32_t>(2u);
            if (!d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
        if (LaunchFastTemporalKernel(fast_op, col0, row_count, fast_mid_dt, fast_out_dt,
                                     fast_has_cast, dst_out->d_data, dst_out->d_valid_bits, d_flags,
                                     stream)) {
            if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            if (need_flags) {
                auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u,
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                if (h_flags[0] != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
                dst_out->row_count = row_count;
                dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
            } else {
                if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                dst_out->row_count = row_count;
                dst_out->has_nulls = 0u;
            }
            return TENZZA_EXPR_OK;
        }
    }

    uint8_t cmp_col_idx = 0u;
    uint8_t cmp_op = 0u;
    int64_t cmp_rhs = 0LL;
    if (TryMatchFastCmpI64ConstProgram(prog, meta, num_inputs, cmp_col_idx, cmp_op, cmp_rhs)) {
        std::vector<std::shared_ptr<void>> pins;
        tenzza::expr::ExprDeviceCol col0{};
        const int32_t rrc =
            tenzza::expr::ResolveDeviceCol(inputs[cmp_col_idx], row_count, device_id, pins, col0);
        if (rrc != TENZZA_EXPR_OK) return rrc;
        const bool no_nulls =
            (col0.has_nulls == 0u) ||
            ((col0.valid_is_u8 != 0u) ? (col0.valid_u8 == nullptr) : (col0.valid_bits == nullptr));
        if (no_nulls && col0.dtype == TENZZA_DTYPE_I64 &&
            (col0.fixed_width == 0u || col0.fixed_width == 8u) && col0.data != nullptr) {
            DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u,
                                                           device_id);
            if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            hipStream_t stream = sc.stream();
            if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            constexpr uint64_t kIterRows = static_cast<uint64_t>(kBlockThreads) * 4ULL;
            const uint64_t blocks_raw = (row_count + kIterRows - 1ULL) / kIterRows;
            const uint32_t grid = static_cast<uint32_t>(
                blocks_raw == 0ULL ? 1ULL : (blocks_raw > kMaxGridBlocks ? kMaxGridBlocks : blocks_raw));
            EvalFastCmpI64ConstNoNullKernel<<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const int64_t *>(col0.data), row_count, cmp_op, cmp_rhs,
                static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits);
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = row_count;
            dst_out->has_nulls = 0u;
            return TENZZA_EXPR_OK;
        }
    }

    if (meta.uses_varchar == 0u && meta.produces_varchar == 0u && meta.uses_int128 == 0u) {
        const int32_t frc = tenzza::expr::fast::DispatchFastVmFixed(
            prog, meta, inputs, num_inputs, d_string_preds, row_count, dst_out, device_id,
            /*allow_compressed=*/false);
        if (frc != 1) return frc;
    }

    if (meta.uses_varchar == 0u && meta.produces_varchar == 0u && prog->num_instructions > 0u &&
        prog->num_instructions <= kInlineMaxInstrs) {
        std::vector<std::shared_ptr<void>> pins;
        VmInlineFixedBundle bundle{};
        bool output_may_be_null = true;
        bool can_overflow = true;
        int32_t build_rc = TENZZA_EXPR_OK;
        if (TryBuildInlineFixedBundle(prog, meta, inputs, num_inputs, row_count, device_id, pins,
                                      bundle, output_may_be_null, can_overflow, build_rc)) {
            if (build_rc != TENZZA_EXPR_OK) return build_rc;
            const bool need_flags = output_may_be_null || can_overflow;

            DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
                tenzza::runtime::arena_pool::ExecLane::FAST, need_flags ? kScratchAlign : 0u, device_id);
            if (!sc) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            if (need_flags && !sc.Ensure(kScratchAlign, 64u, device_id)) {
                return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            }

            hipStream_t stream = sc.stream();
            if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

            const uint32_t grid = GridBlocksFor(row_count);
            if (!need_flags) {
                EvalVmFixedInlineKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    bundle, d_string_preds, row_count, dst_out->d_data, dst_out->d_valid_bits, nullptr);
                if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
                dst_out->row_count = row_count;
                dst_out->has_nulls = 0u;
                return TENZZA_EXPR_OK;
            }

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
            if (!d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (can_overflow && bundle.has_conditional) {
                EvalVmFixedInlineKernel<true, true><<<grid, kBlockThreads, 0, stream>>>(
                    bundle, d_string_preds, row_count, dst_out->d_data, dst_out->d_valid_bits, d_flags);
            } else {
                EvalVmFixedInlineKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    bundle, d_string_preds, row_count, dst_out->d_data, dst_out->d_valid_bits, d_flags);
            }
            if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

            auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u,
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (h_flags[0] != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
            dst_out->row_count = row_count;
            dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
            return TENZZA_EXPR_OK;
        }
    }

    // General bytecode VM fallback with direct CompressedReader support for TENZZA_COL_FIXED_COMP
    // inputs (including mixed VARCHAR + FIXED_COMP expressions) without calling EnsureFixedCompFlat.
    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::ExprDeviceCol);
    const size_t comp_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::CompressedFixedColDev);
    const bool try_comp_init = any_fixed_comp_ref && !direct_bitmask_bool && !fast_comp_failed;
    for (int pass = 0; pass < 2; ++pass) {
        const bool allow_comp = (pass == 0) ? try_comp_init : false;
        if (pass == 1 && !try_comp_init) break;

        const size_t need_dev = AlignUp(sizeof(TenzzaExprProgramDesc)) +
                                AlignUp(sizeof(tenzza::expr::ExprProgramMeta)) +
                                AlignUp(inputs_bytes) +
                                (allow_comp ? AlignUp(comp_bytes) : 0u) + kScratchAlign * 2u;
        const size_t need_host = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u) +
                                 (allow_comp ? AlignUp(comp_bytes, 64u) : 0u) + 64u;

        std::vector<std::shared_ptr<void>> pins;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, need_dev, device_id);
        if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        TenzzaExprProgramDesc *d_prog = nullptr;
        tenzza::expr::ExprProgramMeta *d_meta = nullptr;
        tenzza::expr::ExprDeviceCol *d_in = nullptr;
        tenzza::expr::CompressedFixedColDev *d_comp = nullptr;
        bool any_comp_used = false;
        const int32_t st_rc = StageProgramBundle(prog, meta, inputs, num_inputs, row_count,
                                                 device_id, allow_comp, pins, sc.h_meta(), ba,
                                                 stream, &d_prog, &d_meta, &d_in, &d_comp,
                                                 any_comp_used);
        if (st_rc != TENZZA_EXPR_OK) return st_rc;

        uint32_t *d_flags = ba.Alloc<uint32_t>(3u);
        if (!d_flags) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        const uint32_t grid = GridBlocksFor(row_count);
        if (meta.uses_varchar != 0u) {
            if (any_comp_used) {
                EvalVmFixedKernel<true, true><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_in, d_comp, num_inputs, d_string_preds, row_count,
                    dst_out->d_data, dst_out->d_valid_bits, d_flags);
            } else {
                EvalVmFixedKernel<true, false><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_in, nullptr, num_inputs, d_string_preds, row_count,
                    dst_out->d_data, dst_out->d_valid_bits, d_flags);
            }
        } else {
            if (any_comp_used) {
                EvalVmFixedKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_in, d_comp, num_inputs, d_string_preds, row_count,
                    dst_out->d_data, dst_out->d_valid_bits, d_flags);
            } else {
                EvalVmFixedKernel<false, false><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_in, nullptr, num_inputs, d_string_preds, row_count,
                    dst_out->d_data, dst_out->d_valid_bits, d_flags);
            }
        }
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        const size_t flag_off = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u) +
                                (allow_comp ? AlignUp(comp_bytes, 64u) : 0u);
        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + flag_off);
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        if (any_comp_used && h_flags[2] != 0u) {
            continue; // Unknown compressed encoding encountered: cleanly retry flat path.
        }
        if (h_flags[0] != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

int32_t DispatchVmVarchar(const TenzzaExprProgramDesc *prog, const tenzza::expr::ExprProgramMeta &meta,
                          const TenzzaColumnView *inputs, uint32_t num_inputs,
                          const uint8_t *d_string_preds, uint64_t row_count,
                          TenzzaColumnView *dst_out, int32_t device_id) {
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    bool any_fixed_comp_ref = false;
    for (uint32_t i = 0u; i < num_inputs; ++i) {
        if (inputs[i].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            any_fixed_comp_ref = true;
            break;
        }
    }
    const size_t scan_count = static_cast<size_t>(row_count) + 1u;
    size_t len_bytes = 0u;
    if (MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) {
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::ExprDeviceCol);
    const size_t comp_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::CompressedFixedColDev);
    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);

    for (int pass = 0; pass < 2; ++pass) {
        const bool allow_comp = (pass == 0) ? any_fixed_comp_ref : false;
        if (pass == 1 && !any_fixed_comp_ref) break;

        const size_t meta_dev = AlignUp(sizeof(TenzzaExprProgramDesc)) +
                                AlignUp(sizeof(tenzza::expr::ExprProgramMeta)) +
                                AlignUp(inputs_bytes) +
                                (allow_comp ? AlignUp(comp_bytes) : 0u) + kScratchAlign * 3u;
        size_t need_dev = 0u;
        if (AddOverflow(meta_dev, AlignUp(len_bytes), &need_dev) ||
            AddOverflow(need_dev, temp_alloc, &need_dev)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const size_t need_host = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u) +
                                 (allow_comp ? AlignUp(comp_bytes, 64u) : 0u) + 64u;

        std::vector<std::shared_ptr<void>> pins;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev,
                                                                   device_id);
        if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        TenzzaExprProgramDesc *d_prog = nullptr;
        tenzza::expr::ExprProgramMeta *d_meta = nullptr;
        tenzza::expr::ExprDeviceCol *d_in = nullptr;
        tenzza::expr::CompressedFixedColDev *d_comp = nullptr;
        bool any_comp_used = false;
        const int32_t st_rc = StageProgramBundle(prog, meta, inputs, num_inputs, row_count,
                                                 device_id, allow_comp, pins, sc.h_meta(), ba,
                                                 stream, &d_prog, &d_meta, &d_in, &d_comp,
                                                 any_comp_used);
        if (st_rc != TENZZA_EXPR_OK) return st_rc;

        uint32_t *d_flags = ba.Alloc<uint32_t>(3u);
        auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
        uint32_t *d_len = ba.Alloc<uint32_t>(scan_count);
        void *d_temp = ba.AllocBytes(temp_alloc);
        if (!d_flags || !d_total_bytes || !d_len || !d_temp) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream)) ||
            HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        const uint32_t grid = GridBlocksFor(row_count);
        if (any_comp_used) {
            EvalVmVarcharPass1Kernel<true><<<grid, kBlockThreads, 0, stream>>>(
                d_prog, d_meta, d_in, d_comp, num_inputs, d_string_preds, row_count, d_len,
                dst_out->d_lens, dst_out->d_valid_bits, d_flags, d_total_bytes);
        } else {
            EvalVmVarcharPass1Kernel<false><<<grid, kBlockThreads, 0, stream>>>(
                d_prog, d_meta, d_in, nullptr, num_inputs, d_string_preds, row_count, d_len,
                dst_out->d_lens, dst_out->d_valid_bits, d_flags, d_total_bytes);
        }
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        struct VarcharMetaHost {
            uint32_t overflow;
            uint32_t any_null;
            uint32_t comp_fallback;
            uint32_t _pad;
            unsigned long long total_bytes;
        };
        const size_t flag_off = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u) +
                                (allow_comp ? AlignUp(comp_bytes, 64u) : 0u);
        auto *h_vm = reinterpret_cast<VarcharMetaHost *>(sc.h_meta() + flag_off);
        if (HipFail(hipMemcpyAsync(&h_vm->overflow, d_flags, sizeof(uint32_t) * 3u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_vm->total_bytes, d_total_bytes, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        if (any_comp_used && h_vm->comp_fallback != 0u) {
            continue; // Unknown compressed encoding encountered: cleanly retry flat path.
        }
        if (h_vm->overflow != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        const uint64_t total_bytes = static_cast<uint64_t>(h_vm->total_bytes);
        if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        if (total_bytes > 0ULL && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

        size_t exec_temp = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->d_offs,
                                                        scan_count, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (total_bytes > 0ULL) {
            if (any_comp_used) {
                EvalVmVarcharPass2Kernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_in, d_comp, num_inputs, d_string_preds, row_count,
                    dst_out->d_offs, static_cast<uint8_t *>(dst_out->d_data));
            } else {
                EvalVmVarcharPass2Kernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_in, nullptr, num_inputs, d_string_preds, row_count,
                    dst_out->d_offs, static_cast<uint8_t *>(dst_out->d_data));
            }
            if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        dst_out->row_count = row_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = (h_vm->any_null != 0u) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

// E3 program validator delegating to shared ValidateAndAnalyzeProgram (opcodes 1..85, <=16 regs, no I128).
int32_t ValidateAndAnalyzeVmProgram(const TenzzaExprProgramDesc *prog,
                                    const TenzzaColumnView *inputs, uint32_t num_inputs,
                                    const uint8_t *d_string_preds_or_null,
                                    uint32_t num_string_preds,
                                    const TenzzaColumnView *dst_out,
                                    tenzza::expr::ExprProgramMeta &meta, uint64_t &out_row_count) {
    return tenzza::expr::ValidateAndAnalyzeProgram(
        prog, inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out,
        tenzza::expr::kExprE3MaxRegs, /*allow_int128=*/false, meta, out_row_count);
}

} // namespace
} // namespace tenzza::expr::vm

extern "C" int32_t tenzza_expr_eval_vm(const TenzzaExprProgramDesc *program,
                                        const TenzzaColumnView *inputs, uint32_t num_inputs,
                                        const uint8_t *d_string_preds_or_null,
                                        uint32_t num_string_preds, TenzzaColumnView *dst_out,
                                        int32_t device_id) {
    tenzza::expr::TransientDictInputGuard tdict_guard(device_id);
    const TenzzaColumnView *eff_inputs = inputs;
    const int32_t trc = tdict_guard.Prepare(inputs, num_inputs, eff_inputs);
    if (trc != TENZZA_EXPR_OK) return trc;

    if (num_inputs == 2u && d_string_preds_or_null == nullptr && num_string_preds == 0u) {
        const int32_t vcmp_rc = tenzza::expr::varchar_cmp::TryDispatchFastCmp2Varchar(
            program, eff_inputs, num_inputs, dst_out, device_id);
        if (vcmp_rc != 1) return vcmp_rc;
    }

    tenzza::expr::ExprProgramMeta meta{};
    uint64_t row_count = 0ULL;
    const int32_t val_rc = tenzza::expr::vm::ValidateAndAnalyzeVmProgram(
        program, eff_inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out, meta,
        row_count);
    if (val_rc != TENZZA_EXPR_OK) return val_rc;

    const int32_t dev_rc = tenzza::expr::vm::ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        if (meta.produces_varchar != 0u) {
            dst_out->byte_count = 0ULL;
            if (dst_out->d_offs != nullptr) {
                if (tenzza::expr::vm::HipFail(hipMemset(dst_out->d_offs, 0, sizeof(uint32_t)))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
            }
        }
        return TENZZA_EXPR_OK;
    }

    if (meta.produces_varchar != 0u) {
        return tenzza::expr::vm::DispatchVmVarchar(program, meta, eff_inputs, num_inputs,
                                               d_string_preds_or_null, row_count, dst_out,
                                               device_id);
    }
    return tenzza::expr::vm::DispatchVmFixed(program, meta, eff_inputs, num_inputs, d_string_preds_or_null,
                                         row_count, dst_out, device_id);
}
