// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU Expr Engine E3: 64-bit register-inline bytecode VM.
// Keeps < 2 KB TqexExprProgramDesc resident in __shared__ memory (0 global instruction
// fetches), uses 3-valued SQL NULL bitmask + VARCHAR slices, and reports checked overflow
// via atomic device flag -> TQEX_EXPR_OVERFLOW_OUT_OF_RANGE.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe).

#include "expr_engine/expr_bytecode_vm.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tqex_expr_vm {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;

static_assert((sizeof(TqexExprProgramDesc) % sizeof(uint32_t)) == 0u,
              "TqexExprProgramDesc must be 4-byte aligned in size");
static_assert((sizeof(tqex_expr::ExprProgramMeta) % sizeof(uint32_t)) == 0u,
              "ExprProgramMeta must be 4-byte aligned in size");
static_assert((sizeof(tqex_expr::ExprDeviceCol) % sizeof(uint32_t)) == 0u,
              "ExprDeviceCol must be 4-byte aligned in size");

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

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TQEX_EXPR_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TQEX_EXPR_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TQEX_EXPR_ERR_INVALID_ARG;
    return TQEX_EXPR_OK;
}

inline tqex_arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tqex_arena_pool::kFastSlotMaxResidentBytes)
               ? tqex_arena_pool::ExecLane::FAST
               : tqex_arena_pool::ExecLane::HEAVY;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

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

__device__ inline void RecordDeviceOverflow(uint32_t *d_err_flag) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    tqex_semantics::RecordOverflowFlag(d_err_flag, 1u);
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

__device__ inline const tqex_expr::ExprDeviceCol *LoadProgramToShared(
    const TqexExprProgramDesc *d_prog, const tqex_expr::ExprProgramMeta *d_meta,
    const tqex_expr::ExprDeviceCol *d_inputs, uint32_t num_inputs, TqexExprProgramDesc &s_prog,
    tqex_expr::ExprProgramMeta &s_meta, tqex_expr::ExprDeviceCol *s_inputs) {
    const uint32_t tid = threadIdx.x;
    auto *sp = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *dp = reinterpret_cast<const uint32_t *>(d_prog);
    constexpr uint32_t kProgWords = static_cast<uint32_t>(sizeof(TqexExprProgramDesc) / 4u);
    for (uint32_t i = tid; i < kProgWords; i += kBlockThreads) {
        sp[i] = dp[i];
    }

    auto *sm = reinterpret_cast<uint32_t *>(&s_meta);
    const auto *dm = reinterpret_cast<const uint32_t *>(d_meta);
    constexpr uint32_t kMetaWords = static_cast<uint32_t>(sizeof(tqex_expr::ExprProgramMeta) / 4u);
    for (uint32_t i = tid; i < kMetaWords; i += kBlockThreads) {
        sm[i] = dm[i];
    }

    const bool use_shared_inputs = (num_inputs <= tqex_expr::kExprMaxInputsInline);
    if (use_shared_inputs && num_inputs > 0u) {
        auto *si = reinterpret_cast<uint32_t *>(s_inputs);
        const auto *di = reinterpret_cast<const uint32_t *>(d_inputs);
        const uint32_t col_words =
            num_inputs * static_cast<uint32_t>(sizeof(tqex_expr::ExprDeviceCol) / 4u);
        for (uint32_t i = tid; i < col_words; i += kBlockThreads) {
            si[i] = di[i];
        }
    }
    __syncthreads();
    return use_shared_inputs ? s_inputs : d_inputs;
}

template <bool kHasVarchar>
__device__ inline void EvalVmRow(const TqexExprProgramDesc &prog,
                                 const tqex_expr::ExprProgramMeta &meta,
                                 const tqex_expr::ExprDeviceCol *inputs,
                                 const uint8_t *d_string_preds, uint64_t total_rows, uint64_t row,
                                 const uint8_t *str_pool_base, uint64_t &out_scalar,
                                 tqex_expr::ExprStrSlice &out_str, bool &out_valid,
                                 bool &overflow) {
    tqex_expr::ExprVmState64 vm;
    vm.valid_mask = 0u;
    tqex_expr::ExprStrSlice str_reg[kHasVarchar ? TQEX_EXPR_MAX_REGISTERS : 1u];

    auto get_valid = [&](uint8_t r) -> bool { return ((vm.valid_mask >> r) & 1u) != 0u; };
    auto set_valid = [&](uint8_t r, bool v) {
        if (v) vm.valid_mask |= (1u << r);
        else vm.valid_mask &= ~(1u << r);
    };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TqexExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;
        const uint8_t s0_dt = meta.src0_dtype[pc];
        const uint8_t s1_dt = meta.src1_dtype[pc];

        switch (op) {
        case TQEX_EOP_COLUMN: {
            bool v = false;
            if constexpr (kHasVarchar) {
                if (ins.result_type == TQEX_TCR_VARCHAR) {
                    tqex_expr::ExprStrSlice sl{nullptr, 0u, 0u};
                    tqex_expr::LoadStrSliceFromCol(inputs[s0], row, sl, v);
                    str_reg[dst] = sl;
                    set_valid(dst, v);
                    break;
                }
            }
            uint64_t val = 0ULL;
            tqex_expr::LoadScalar64FromCol(inputs[s0], row, val, v);
            vm.reg[dst] = val;
            set_valid(dst, v);
            break;
        }
        case TQEX_EOP_CONSTANT: {
            if constexpr (kHasVarchar) {
                if (ins.result_type == TQEX_TCR_VARCHAR) {
                    if ((ins.flags & tqex_expr::kInstrFlagConstNull) != 0u) {
                        str_reg[dst] = tqex_expr::ExprStrSlice{nullptr, 0u, 0u};
                        set_valid(dst, false);
                    } else {
                        const TqexExprStringLit &lit = prog.string_lits[s0];
                        str_reg[dst] = tqex_expr::ExprStrSlice{str_pool_base + lit.offset,
                                                               lit.length, s0};
                        set_valid(dst, true);
                    }
                    break;
                }
            }
            uint64_t val = 0ULL;
            bool v = false;
            tqex_expr::EvalConstScalar64(ins, val, v);
            vm.reg[dst] = val;
            set_valid(dst, v);
            break;
        }
        case TQEX_EOP_REFERENCE: {
            if constexpr (kHasVarchar) {
                if (ins.result_type == TQEX_TCR_VARCHAR) {
                    str_reg[dst] = str_reg[s0];
                    set_valid(dst, get_valid(s0));
                    break;
                }
            }
            vm.reg[dst] = vm.reg[s0];
            set_valid(dst, get_valid(s0));
            break;
        }
        case TQEX_EOP_ADD:
        case TQEX_EOP_SUBTRACT:
        case TQEX_EOP_MULTIPLY:
        case TQEX_EOP_DIVIDE:
        case TQEX_EOP_INT_DIV:
        case TQEX_EOP_MOD:
        case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT:
        case TQEX_EOP_DECIMAL_MULTIPLY: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool rv = true;
                tqex_expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8, ins.imm_i64,
                                       vm.reg[s0], vm.reg[s1], res, rv, overflow);
                vm.reg[dst] = res;
                set_valid(dst, rv);
            }
            break;
        }
        case TQEX_EOP_NEG:
        case TQEX_EOP_ABS: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalUnary64(op, ins.result_type, vm.reg[s0], res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_EQUAL:
        case TQEX_EOP_NOT_EQUAL:
        case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL:
        case TQEX_EOP_GREATER_THAN:
        case TQEX_EOP_GREATER_THAN_OR_EQUAL: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                bool r = false;
                if constexpr (kHasVarchar) {
                    r = (s0_dt == TQEX_TCR_VARCHAR)
                            ? tqex_expr::EvalCompareStr(op, str_reg[s0], str_reg[s1])
                            : tqex_expr::EvalCompare64(op, s0_dt, vm.reg[s0], vm.reg[s1]);
                } else {
                    r = tqex_expr::EvalCompare64(op, s0_dt, vm.reg[s0], vm.reg[s1]);
                }
                vm.reg[dst] = r ? 1ULL : 0ULL;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_AND: {
            bool ov = false, oval = false;
            tqex_semantics::SqlAnd(vm.reg[s0] != 0ULL, get_valid(s0), vm.reg[s1] != 0ULL,
                                   get_valid(s1), ov, oval);
            vm.reg[dst] = ov ? 1ULL : 0ULL;
            set_valid(dst, oval);
            break;
        }
        case TQEX_EOP_OR: {
            bool ov = false, oval = false;
            tqex_semantics::SqlOr(vm.reg[s0] != 0ULL, get_valid(s0), vm.reg[s1] != 0ULL,
                                  get_valid(s1), ov, oval);
            vm.reg[dst] = ov ? 1ULL : 0ULL;
            set_valid(dst, oval);
            break;
        }
        case TQEX_EOP_NOT: {
            const bool av = get_valid(s0);
            vm.reg[dst] = (av && vm.reg[s0] == 0ULL) ? 1ULL : 0ULL;
            set_valid(dst, av);
            break;
        }
        case TQEX_EOP_IS_NULL:
            vm.reg[dst] = get_valid(s0) ? 0ULL : 1ULL;
            set_valid(dst, true);
            break;
        case TQEX_EOP_IS_NOT_NULL:
            vm.reg[dst] = get_valid(s0) ? 1ULL : 0ULL;
            set_valid(dst, true);
            break;
        case TQEX_EOP_CAST: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalCast64(s0_dt, ins.result_type, vm.reg[s0], res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_CASE_WHEN: {
            const uint8_t chosen = (get_valid(s0) && vm.reg[s0] != 0ULL) ? s1 : s2;
            if constexpr (kHasVarchar) {
                if (ins.result_type == TQEX_TCR_VARCHAR) {
                    str_reg[dst] = str_reg[chosen];
                    set_valid(dst, get_valid(chosen));
                    break;
                }
            }
            vm.reg[dst] = vm.reg[chosen];
            set_valid(dst, get_valid(chosen));
            break;
        }
        case TQEX_EOP_COALESCE: {
            const uint8_t chosen = get_valid(s0) ? s0 : s1;
            if constexpr (kHasVarchar) {
                if (ins.result_type == TQEX_TCR_VARCHAR) {
                    str_reg[dst] = str_reg[chosen];
                    set_valid(dst, get_valid(chosen));
                    break;
                }
            }
            vm.reg[dst] = vm.reg[chosen];
            set_valid(dst, get_valid(chosen));
            break;
        }
        case TQEX_EOP_NULLIF: {
            bool is_null_out = !get_valid(s0);
            if (!is_null_out && get_valid(s1)) {
                if constexpr (kHasVarchar) {
                    is_null_out = (ins.result_type == TQEX_TCR_VARCHAR)
                                      ? tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, str_reg[s0],
                                                                  str_reg[s1])
                                      : tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ins.result_type,
                                                                 vm.reg[s0], vm.reg[s1]);
                } else {
                    is_null_out = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ins.result_type,
                                                           vm.reg[s0], vm.reg[s1]);
                }
            }
            if constexpr (kHasVarchar) {
                if (ins.result_type == TQEX_TCR_VARCHAR) {
                    str_reg[dst] =
                        is_null_out ? tqex_expr::ExprStrSlice{nullptr, 0u, 0u} : str_reg[s0];
                    set_valid(dst, !is_null_out);
                    break;
                }
            }
            vm.reg[dst] = is_null_out ? 0ULL : vm.reg[s0];
            set_valid(dst, !is_null_out);
            break;
        }
        case TQEX_EOP_EXTRACT_YEAR:
        case TQEX_EOP_DATE_TRUNC_SECOND:
        case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR:
        case TQEX_EOP_DATE_TRUNC_DAY:
        case TQEX_EOP_EXTRACT_MINUTE: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                tqex_expr::EvalTemporal64(op, s0_dt, ins.result_type, vm.reg[s0], res);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_STRING_PRED_REF: {
            const uint8_t raw = d_string_preds[static_cast<uint64_t>(s0) * total_rows + row];
            vm.reg[dst] = (raw == 1u) ? 1ULL : 0ULL;
            set_valid(dst, raw < 2u);
            break;
        }
        case TQEX_EOP_STRING_SLICE_LIT: {
            if constexpr (kHasVarchar) {
                if ((ins.flags & tqex_expr::kInstrFlagConstNull) != 0u) {
                    str_reg[dst] = tqex_expr::ExprStrSlice{nullptr, 0u, 0u};
                    set_valid(dst, false);
                } else {
                    const TqexExprStringLit &lit = prog.string_lits[s0];
                    str_reg[dst] =
                        tqex_expr::ExprStrSlice{str_pool_base + lit.offset, lit.length, s0};
                    set_valid(dst, true);
                }
            }
            break;
        }
        case TQEX_EOP_STRING_SUBSTR: {
            if constexpr (kHasVarchar) {
                const uint8_t mode = meta.substr_mode[pc];
                const bool use_rs = (mode & tqex_expr::kSubstrModeRegStart) != 0u;
                const bool use_rl = (mode & tqex_expr::kSubstrModeRegLen) != 0u;
                if (!get_valid(s0) || (use_rs && !get_valid(s1)) || (use_rl && !get_valid(s2))) {
                    str_reg[dst] = tqex_expr::ExprStrSlice{nullptr, 0u, 0u};
                    set_valid(dst, false);
                } else {
                    const int64_t st = use_rs ? static_cast<int64_t>(vm.reg[s1]) : ins.imm_i64;
                    const bool to_end = !use_rl && (ins.imm_u64 == UINT64_MAX);
                    const int64_t ln = use_rl ? static_cast<int64_t>(vm.reg[s2])
                                              : (to_end ? 0LL : static_cast<int64_t>(ins.imm_u64));
                    str_reg[dst] = tqex_expr::EvalSubstringSlice(
                        str_reg[s0], st, ln, to_end, (ins.flags & tqex_expr::kInstrFlagUtf8) != 0u);
                    set_valid(dst, true);
                }
            }
            break;
        }
        default:
            break;
        }
    }

    const uint8_t out_r = prog.output_reg;
    out_valid = get_valid(out_r);
    if constexpr (kHasVarchar) {
        if (prog.output_dtype == TQEX_TCR_VARCHAR) {
            out_str = out_valid ? str_reg[out_r] : tqex_expr::ExprStrSlice{nullptr, 0u, 0u};
            out_scalar = 0ULL;
            return;
        }
    }
    out_scalar = out_valid ? vm.reg[out_r] : 0ULL;
    out_str = tqex_expr::ExprStrSlice{nullptr, 0u, 0u};
}

template <bool kHasVarchar>
__global__ void EvalVmFixedKernel(const TqexExprProgramDesc *d_prog,
                                  const tqex_expr::ExprProgramMeta *d_meta,
                                  const tqex_expr::ExprDeviceCol *d_inputs, uint32_t num_inputs,
                                  const uint8_t *d_string_preds, uint64_t row_count,
                                  void *dst_data, uint64_t *dst_valid, uint32_t *d_flags) {
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_inputs[tqex_expr::kExprMaxInputsInline];
    __shared__ uint8_t s_valid[kBlockThreads];

    const tqex_expr::ExprDeviceCol *inputs =
        LoadProgramToShared(d_prog, d_meta, d_inputs, num_inputs, s_prog, s_meta, s_inputs);

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t out_dtype = s_prog.output_dtype;
    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < row_count) {
            uint64_t out_scalar = 0ULL;
            tqex_expr::ExprStrSlice out_str{nullptr, 0u, 0u};
            bool out_valid = false;
            bool overflow = false;
            EvalVmRow<kHasVarchar>(s_prog, s_meta, inputs, d_string_preds, row_count, row,
                                   s_prog.string_pool, out_scalar, out_str, out_valid, overflow);
            if (overflow) local_overflow = 1u;
            if (out_valid && !overflow) {
                tqex_expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_scalar);
                valid_flag = 1u;
            } else {
                tqex_expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                if (!overflow) local_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, row_count, dst_valid);
    }

    if (local_overflow != 0u) RecordDeviceOverflow(&d_flags[0]);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void EvalVmVarcharPass1Kernel(const TqexExprProgramDesc *d_prog,
                                         const tqex_expr::ExprProgramMeta *d_meta,
                                         const tqex_expr::ExprDeviceCol *d_inputs,
                                         uint32_t num_inputs, const uint8_t *d_string_preds,
                                         uint64_t row_count, uint32_t *d_len_scratch,
                                         uint32_t *dst_lengths, uint64_t *dst_valid,
                                         uint32_t *d_flags, unsigned long long *d_total_bytes) {
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_inputs[tqex_expr::kExprMaxInputsInline];
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];

    const tqex_expr::ExprDeviceCol *inputs =
        LoadProgramToShared(d_prog, d_meta, d_inputs, num_inputs, s_prog, s_meta, s_inputs);

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_len_scratch[row_count] = 0u;

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        uint32_t len = 0u;
        if (row < row_count) {
            uint64_t out_scalar = 0ULL;
            tqex_expr::ExprStrSlice out_str{nullptr, 0u, 0u};
            bool out_valid = false;
            bool overflow = false;
            EvalVmRow<true>(s_prog, s_meta, inputs, d_string_preds, row_count, row,
                            s_prog.string_pool, out_scalar, out_str, out_valid, overflow);
            if (overflow) local_overflow = 1u;
            if (out_valid && !overflow) {
                len = out_str.len;
                valid_flag = 1u;
                thread_bytes += static_cast<uint64_t>(len);
            } else if (!overflow) {
                local_null = 1u;
            }
            d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, row_count, dst_valid);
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
}

__global__ void EvalVmVarcharPass2Kernel(const TqexExprProgramDesc *d_prog,
                                         const tqex_expr::ExprProgramMeta *d_meta,
                                         const tqex_expr::ExprDeviceCol *d_inputs,
                                         uint32_t num_inputs, const uint8_t *d_string_preds,
                                         uint64_t row_count, const uint32_t *dst_offsets,
                                         uint8_t *dst_chars) {
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_inputs[tqex_expr::kExprMaxInputsInline];

    const tqex_expr::ExprDeviceCol *inputs =
        LoadProgramToShared(d_prog, d_meta, d_inputs, num_inputs, s_prog, s_meta, s_inputs);

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         row < row_count; row += stride) {
        uint64_t out_scalar = 0ULL;
        tqex_expr::ExprStrSlice out_str{nullptr, 0u, 0u};
        bool out_valid = false;
        bool overflow = false;
        EvalVmRow<true>(s_prog, s_meta, inputs, d_string_preds, row_count, row, s_prog.string_pool,
                        out_scalar, out_str, out_valid, overflow);
        if (out_valid && !overflow && out_str.len > 0u && out_str.ptr != nullptr) {
            uint8_t *dp = dst_chars + dst_offsets[row];
            const uint8_t *sp = out_str.ptr;
            for (uint32_t k = 0u; k < out_str.len; ++k) {
                dp[k] = sp[k];
            }
        }
    }
}

struct StageHeader {
    TqexExprProgramDesc prog;
    tqex_expr::ExprProgramMeta meta;
};

int32_t StageProgramBundle(const TqexExprProgramDesc *prog, const tqex_expr::ExprProgramMeta &meta,
                           const TqexTcrColumnView *inputs, uint32_t num_inputs, uint8_t *h_meta,
                           BumpAlloc &ba, hipStream_t stream, TqexExprProgramDesc **d_prog_out,
                           tqex_expr::ExprProgramMeta **d_meta_out,
                           tqex_expr::ExprDeviceCol **d_inputs_out) {
    auto *d_prog = ba.Alloc<TqexExprProgramDesc>(1u);
    auto *d_meta = ba.Alloc<tqex_expr::ExprProgramMeta>(1u);
    tqex_expr::ExprDeviceCol *d_in = nullptr;
    if (num_inputs > 0u) {
        d_in = ba.Alloc<tqex_expr::ExprDeviceCol>(num_inputs);
        if (!d_in) return TQEX_EXPR_ERR_DEVICE_ALLOC;
    }
    if (!d_prog || !d_meta) return TQEX_EXPR_ERR_DEVICE_ALLOC;

    auto *h_hdr = reinterpret_cast<StageHeader *>(h_meta);
    std::memcpy(&h_hdr->prog, prog, sizeof(TqexExprProgramDesc));
    std::memcpy(&h_hdr->meta, &meta, sizeof(tqex_expr::ExprProgramMeta));

    if (HipFail(hipMemcpyAsync(d_prog, &h_hdr->prog, sizeof(TqexExprProgramDesc),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_meta, &h_hdr->meta, sizeof(tqex_expr::ExprProgramMeta),
                               hipMemcpyHostToDevice, stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    if (num_inputs > 0u) {
        const size_t in_off = AlignUp(sizeof(StageHeader), 64u);
        auto *h_in = reinterpret_cast<tqex_expr::ExprDeviceCol *>(h_meta + in_off);
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            h_in[i] = tqex_expr::MakeDeviceCol(inputs[i]);
        }
        if (HipFail(hipMemcpyAsync(d_in, h_in,
                                   static_cast<size_t>(num_inputs) *
                                       sizeof(tqex_expr::ExprDeviceCol),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    *d_prog_out = d_prog;
    *d_meta_out = d_meta;
    *d_inputs_out = d_in;
    return TQEX_EXPR_OK;
}

int32_t DispatchVmFixed(const TqexExprProgramDesc *prog, const tqex_expr::ExprProgramMeta &meta,
                        const TqexTcrColumnView *inputs, uint32_t num_inputs,
                        const uint8_t *d_string_preds, uint64_t row_count,
                        TqexTcrColumnView *dst_out, int32_t device_id) {
    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tqex_expr::ExprDeviceCol);
    const size_t need_dev = AlignUp(sizeof(TqexExprProgramDesc)) +
                            AlignUp(sizeof(tqex_expr::ExprProgramMeta)) +
                            AlignUp(inputs_bytes) + kScratchAlign * 2u;
    const size_t need_host = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u) + 64u;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    TqexExprProgramDesc *d_prog = nullptr;
    tqex_expr::ExprProgramMeta *d_meta = nullptr;
    tqex_expr::ExprDeviceCol *d_in = nullptr;
    const int32_t st_rc = StageProgramBundle(prog, meta, inputs, num_inputs, sc.h_meta(), ba,
                                             stream, &d_prog, &d_meta, &d_in);
    if (st_rc != TQEX_EXPR_OK) return st_rc;

    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_flags) return TQEX_EXPR_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(row_count);
    if (meta.uses_varchar != 0u) {
        EvalVmFixedKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_meta, d_in, num_inputs, d_string_preds, row_count, dst_out->data,
            dst_out->valid_bits, d_flags);
    } else {
        EvalVmFixedKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_meta, d_in, num_inputs, d_string_preds, row_count, dst_out->data,
            dst_out->valid_bits, d_flags);
    }
    if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    const size_t flag_off = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u);
    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + flag_off);
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    if (h_flags[0] != 0u) return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    dst_out->row_count = row_count;
    dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
    return TQEX_EXPR_OK;
}

int32_t DispatchVmVarchar(const TqexExprProgramDesc *prog, const tqex_expr::ExprProgramMeta &meta,
                          const TqexTcrColumnView *inputs, uint32_t num_inputs,
                          const uint8_t *d_string_preds, uint64_t row_count,
                          TqexTcrColumnView *dst_out, int32_t device_id) {
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    const size_t scan_count = static_cast<size_t>(row_count) + 1u;
    size_t len_bytes = 0u;
    if (MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) {
        return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    size_t temp_bytes = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, temp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tqex_expr::ExprDeviceCol);
    const size_t meta_dev = AlignUp(sizeof(TqexExprProgramDesc)) +
                            AlignUp(sizeof(tqex_expr::ExprProgramMeta)) +
                            AlignUp(inputs_bytes) + kScratchAlign * 3u;
    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    size_t need_dev = 0u;
    if (AddOverflow(meta_dev, AlignUp(len_bytes), &need_dev) ||
        AddOverflow(need_dev, temp_alloc, &need_dev)) {
        return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    const size_t need_host = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u) + 64u;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    TqexExprProgramDesc *d_prog = nullptr;
    tqex_expr::ExprProgramMeta *d_meta = nullptr;
    tqex_expr::ExprDeviceCol *d_in = nullptr;
    const int32_t st_rc = StageProgramBundle(prog, meta, inputs, num_inputs, sc.h_meta(), ba,
                                             stream, &d_prog, &d_meta, &d_in);
    if (st_rc != TQEX_EXPR_OK) return st_rc;

    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint32_t *d_len = ba.Alloc<uint32_t>(scan_count);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_len || !d_temp) return TQEX_EXPR_ERR_DEVICE_ALLOC;

    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(row_count);
    EvalVmVarcharPass1Kernel<<<grid, kBlockThreads, 0, stream>>>(
        d_prog, d_meta, d_in, num_inputs, d_string_preds, row_count, d_len, dst_out->lengths,
        dst_out->valid_bits, d_flags, d_total_bytes);
    if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    struct VarcharMetaHost {
        uint32_t overflow;
        uint32_t any_null;
        unsigned long long total_bytes;
    };
    const size_t flag_off = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u);
    auto *h_vm = reinterpret_cast<VarcharMetaHost *>(sc.h_meta() + flag_off);
    if (HipFail(hipMemcpyAsync(&h_vm->overflow, d_flags, sizeof(uint32_t) * 2u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_vm->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    if (h_vm->overflow != 0u) return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    const uint64_t total_bytes = static_cast<uint64_t>(h_vm->total_bytes);
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    if (total_bytes > 0ULL && !dst_out->data) return TQEX_EXPR_ERR_INVALID_ARG;

    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->offsets, scan_count,
                                            stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        EvalVmVarcharPass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_meta, d_in, num_inputs, d_string_preds, row_count, dst_out->offsets,
            static_cast<uint8_t *>(dst_out->data));
        if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_vm->any_null != 0u) ? 1u : 0u;
    return TQEX_EXPR_OK;
}

} // namespace
} // namespace tqex_expr_vm

extern "C" int32_t tqex_expr_eval_vm_v1(const TqexExprProgramDesc *program,
                                        const TqexTcrColumnView *inputs, uint32_t num_inputs,
                                        const uint8_t *d_string_preds_or_null,
                                        uint32_t num_string_preds, TqexTcrColumnView *dst_out,
                                        int32_t device_id) {
    tqex_expr::ExprProgramMeta meta{};
    uint64_t row_count = 0ULL;
    const int32_t val_rc = tqex_expr::ValidateAndAnalyzeProgram(
        program, inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out,
        tqex_expr::kExprE3MaxRegs, /*allow_int128=*/false, meta, row_count);
    if (val_rc != TQEX_EXPR_OK) return val_rc;

    const int32_t dev_rc = tqex_expr_vm::ValidateDevice(device_id);
    if (dev_rc != TQEX_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        if (meta.produces_varchar != 0u) {
            dst_out->byte_count = 0ULL;
            if (dst_out->offsets != nullptr) {
                if (tqex_expr_vm::HipFail(hipMemset(dst_out->offsets, 0, sizeof(uint32_t)))) {
                    return TQEX_EXPR_ERR_KERNEL_LAUNCH;
                }
            }
        }
        return TQEX_EXPR_OK;
    }

    if (meta.produces_varchar != 0u) {
        return tqex_expr_vm::DispatchVmVarchar(program, meta, inputs, num_inputs,
                                               d_string_preds_or_null, row_count, dst_out,
                                               device_id);
    }
    return tqex_expr_vm::DispatchVmFixed(program, meta, inputs, num_inputs, d_string_preds_or_null,
                                         row_count, dst_out, device_id);
}
