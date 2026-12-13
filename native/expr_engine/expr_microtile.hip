// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU Expr Engine E4: 64K-row L2 micro-tile evaluator (< 4 MiB VRAM
// workspace on ScratchArenaPool; zero full-table intermediates).
// Supports all opcodes 1..38 including INT128/DECIMAL(38,s), wide DAGs (up to 64 virtual
// registers in L2-resident tile register banks), and multi-stage VARCHAR streaming.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe).

#include "expr_engine/expr_bytecode_vm.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tqex_expr_microtile {
namespace {

constexpr uint32_t kMicroTileRows = 65536u;
constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr size_t kMaxWorkspaceBytes = 4ULL << 20; // Strictly < 4 MiB VRAM workspace

struct TileSlot16 {
    uint64_t lo;
    uint64_t hi;
};

static_assert(sizeof(TileSlot16) == 16u, "TileSlot16 must be 16 bytes");

struct TileBankPlan {
    uint8_t reg_slot[tqex_expr::kExprE4MaxRegs];
    uint8_t reg_is_wide[tqex_expr::kExprE4MaxRegs];
    uint8_t num_slots_8;
    uint8_t num_slots_16;
    uint8_t _pad[6];
};

static_assert((sizeof(TileBankPlan) % sizeof(uint32_t)) == 0u,
              "TileBankPlan must be 4-byte aligned in size");

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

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

__host__ __device__ inline TileSlot16 PackStrSlice(const tqex_expr::ExprStrSlice &sl) {
    TileSlot16 t{};
    t.lo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sl.ptr));
    t.hi = (static_cast<uint64_t>(sl.dict_code) << 32u) | static_cast<uint64_t>(sl.len);
    return t;
}

__host__ __device__ inline tqex_expr::ExprStrSlice UnpackStrSlice(const TileSlot16 &t) {
    tqex_expr::ExprStrSlice sl{};
    sl.ptr = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(t.lo));
    sl.len = static_cast<uint32_t>(t.hi & 0xFFFFFFFFULL);
    sl.dict_code = static_cast<uint32_t>(t.hi >> 32u);
    return sl;
}

__host__ __device__ inline TileSlot16 PackI128(tqex_semantics::SignedI128 v) {
    return TileSlot16{v.lo, static_cast<uint64_t>(v.hi)};
}

__host__ __device__ inline tqex_semantics::SignedI128 UnpackI128(const TileSlot16 &t) {
    return tqex_semantics::SignedI128{t.lo, static_cast<int64_t>(t.hi)};
}

__device__ inline void LoadI128FromCol(const tqex_expr::ExprDeviceCol &col, uint64_t row,
                                       tqex_semantics::SignedI128 &val_out, bool &valid_out) {
    valid_out = tqex_expr::BitmaskValid(col.valid_bits, row);
    if (!valid_out) {
        val_out = tqex_semantics::SignedI128{0ULL, 0LL};
        return;
    }
    const TqexTcrI128 raw = static_cast<const TqexTcrI128 *>(col.data)[row];
    val_out.lo = raw.lo;
    val_out.hi = raw.hi;
}

__device__ inline bool EvalCompareI128(uint8_t opcode, tqex_semantics::SignedI128 a,
                                       tqex_semantics::SignedI128 b) {
    return tqex_expr::ApplyCmpResult(opcode, tqex_semantics::CmpI128(a, b));
}

__device__ inline void EvalCastToI128(uint8_t src_dt, uint64_t src_val,
                                      tqex_semantics::SignedI128 &dst_val, bool &overflow) {
    if (tqex_expr::IsSignedIntDType(src_dt)) {
        dst_val = tqex_semantics::MakeI128FromI64(static_cast<int64_t>(src_val));
        return;
    }
    if (tqex_expr::IsUnsignedIntDType(src_dt) || src_dt == TQEX_TCR_BOOL) {
        dst_val = tqex_semantics::SignedI128{src_val, 0LL};
        return;
    }
    if (tqex_expr::IsFloatDType(src_dt)) {
        const double d = tqex_expr::Scalar64ToDouble(src_dt, src_val);
        if (!tqex_expr::IsFiniteF64(d)) {
            overflow = true;
            dst_val = tqex_semantics::SignedI128{0ULL, 0LL};
            return;
        }
        const double r = tqex_expr::RoundHalfAwayF64(d);
        constexpr double kPow2_127 = 170141183460469231731687303715884105728.0;
        constexpr double kPow2_64 = 18446744073709551616.0;
        if (r < -kPow2_127 || r >= kPow2_127) {
            overflow = true;
            dst_val = tqex_semantics::SignedI128{0ULL, 0LL};
            return;
        }
        const bool neg = (r < 0.0);
        const double mag = neg ? -r : r;
        const double hi_d = tqex_expr::FloorF64(mag / kPow2_64);
        const uint64_t hi_u = static_cast<uint64_t>(hi_d);
        const uint64_t lo_u = static_cast<uint64_t>(mag - hi_d * kPow2_64);
        if (neg) {
            const uint64_t r_lo = ~lo_u + 1ULL;
            const uint64_t r_hi = ~hi_u + (r_lo == 0ULL ? 1ULL : 0ULL);
            dst_val = tqex_semantics::SignedI128{r_lo, static_cast<int64_t>(r_hi)};
        } else {
            dst_val = tqex_semantics::SignedI128{lo_u, static_cast<int64_t>(hi_u)};
        }
        return;
    }
    overflow = true;
    dst_val = tqex_semantics::SignedI128{0ULL, 0LL};
}

__device__ inline void EvalCastFromI128(uint8_t dst_dt, tqex_semantics::SignedI128 v,
                                        uint64_t &dst_val, bool &overflow) {
    if (dst_dt == TQEX_TCR_BOOL) {
        dst_val = (v.hi != 0LL || v.lo != 0ULL) ? 1ULL : 0ULL;
        return;
    }
    if (dst_dt == TQEX_TCR_F64 || dst_dt == TQEX_TCR_F32) {
        constexpr double kPow2_64 = 18446744073709551616.0;
        const bool neg = (v.hi < 0LL);
        uint64_t mag_lo = v.lo;
        uint64_t mag_hi = static_cast<uint64_t>(v.hi);
        if (neg) {
            mag_lo = ~v.lo + 1ULL;
            mag_hi = static_cast<uint64_t>(~v.hi) + (mag_lo == 0ULL ? 1ULL : 0ULL);
        }
        const double mag = static_cast<double>(mag_hi) * kPow2_64 + static_cast<double>(mag_lo);
        const double d = neg ? -mag : mag;
        dst_val = (dst_dt == TQEX_TCR_F64)
                      ? tqex_semantics::DoubleToBits(d)
                      : tqex_semantics::FloatToBits(static_cast<float>(d));
        return;
    }
    if (tqex_expr::IsSignedIntDType(dst_dt)) {
        const bool fits_i64 =
            (v.hi == 0LL && (v.lo >> 63u) == 0ULL) || (v.hi == -1LL && (v.lo >> 63u) == 1ULL);
        if (!fits_i64) {
            overflow = true;
            dst_val = 0ULL;
            return;
        }
        tqex_expr::EvalCast64(TQEX_TCR_I64, dst_dt, v.lo, dst_val, overflow);
        return;
    }
    if (tqex_expr::IsUnsignedIntDType(dst_dt)) {
        if (v.hi != 0LL) {
            overflow = true;
            dst_val = 0ULL;
            return;
        }
        tqex_expr::EvalCast64(TQEX_TCR_U64, dst_dt, v.lo, dst_val, overflow);
        return;
    }
    overflow = true;
    dst_val = 0ULL;
}

__device__ inline void EvalArithI128(uint8_t opcode, uint8_t aux_u8, tqex_semantics::SignedI128 a,
                                     tqex_semantics::SignedI128 b, tqex_semantics::SignedI128 &out,
                                     bool &overflow) {
    bool ok = false;
    const bool is_dec = (opcode == TQEX_EOP_DECIMAL128_ADD || opcode == TQEX_EOP_DECIMAL128_SUB ||
                         opcode == TQEX_EOP_DECIMAL128_MUL || opcode == TQEX_EOP_DECIMAL_ADD ||
                         opcode == TQEX_EOP_DECIMAL_SUBTRACT ||
                         opcode == TQEX_EOP_DECIMAL_MULTIPLY);
    if (opcode == TQEX_EOP_ADD || opcode == TQEX_EOP_DECIMAL128_ADD ||
        opcode == TQEX_EOP_DECIMAL_ADD) {
        ok = tqex_semantics::CheckedAddI128(a, b, out);
    } else if (opcode == TQEX_EOP_SUBTRACT || opcode == TQEX_EOP_DECIMAL128_SUB ||
               opcode == TQEX_EOP_DECIMAL_SUBTRACT) {
        ok = tqex_semantics::CheckedSubI128(a, b, out);
    } else if (opcode == TQEX_EOP_MULTIPLY || opcode == TQEX_EOP_DECIMAL128_MUL ||
               opcode == TQEX_EOP_DECIMAL_MULTIPLY) {
        ok = tqex_semantics::CheckedMulI128(a, b, out);
    }
    if (!ok) {
        overflow = true;
        out = tqex_semantics::SignedI128{0ULL, 0LL};
        return;
    }
    if (is_dec) {
        const uint32_t width = (aux_u8 != 0u) ? static_cast<uint32_t>(aux_u8) : 38u;
        if (!tqex_semantics::Decimal128FitsWidth(out, width)) {
            overflow = true;
            out = tqex_semantics::SignedI128{0ULL, 0LL};
        }
    }
}

// Liveness-based physical bank compaction for up to 64 virtual registers.
void BuildTileBankPlan(const TqexExprProgramDesc &prog, const tqex_expr::ExprProgramMeta &meta,
                       TileBankPlan &plan) {
    std::memset(&plan, 0, sizeof(plan));
    uint16_t first_def[tqex_expr::kExprE4MaxRegs];
    uint16_t last_use[tqex_expr::kExprE4MaxRegs];
    uint8_t is_wide[tqex_expr::kExprE4MaxRegs];
    for (uint32_t r = 0u; r < tqex_expr::kExprE4MaxRegs; ++r) {
        first_def[r] = 0xFFFFu;
        last_use[r] = 0u;
        is_wide[r] = 0u;
    }

    auto mark_use = [&](uint8_t r, uint16_t pc) {
        if (r < tqex_expr::kExprE4MaxRegs && pc > last_use[r]) last_use[r] = pc;
    };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TqexExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode;
        switch (op) {
        case TQEX_EOP_COLUMN:
        case TQEX_EOP_CONSTANT:
        case TQEX_EOP_STRING_PRED_REF:
        case TQEX_EOP_STRING_SLICE_LIT:
            break;
        case TQEX_EOP_REFERENCE:
        case TQEX_EOP_NEG:
        case TQEX_EOP_ABS:
        case TQEX_EOP_NOT:
        case TQEX_EOP_IS_NULL:
        case TQEX_EOP_IS_NOT_NULL:
        case TQEX_EOP_CAST:
        case TQEX_EOP_EXTRACT_YEAR:
        case TQEX_EOP_DATE_TRUNC_SECOND:
        case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR:
        case TQEX_EOP_DATE_TRUNC_DAY:
        case TQEX_EOP_EXTRACT_MINUTE:
            mark_use(ins.src0_reg, pc);
            break;
        case TQEX_EOP_CASE_WHEN:
            mark_use(ins.src0_reg, pc);
            mark_use(ins.src1_reg, pc);
            mark_use(ins.src2_reg, pc);
            break;
        case TQEX_EOP_STRING_SUBSTR:
            mark_use(ins.src0_reg, pc);
            if ((meta.substr_mode[pc] & tqex_expr::kSubstrModeRegStart) != 0u) {
                mark_use(ins.src1_reg, pc);
            }
            if ((meta.substr_mode[pc] & tqex_expr::kSubstrModeRegLen) != 0u) {
                mark_use(ins.src2_reg, pc);
            }
            break;
        default:
            mark_use(ins.src0_reg, pc);
            mark_use(ins.src1_reg, pc);
            break;
        }

        const uint8_t dst = ins.dst_reg;
        if (first_def[dst] == 0xFFFFu) first_def[dst] = pc;
        if (pc > last_use[dst]) last_use[dst] = pc;
        if (tqex_expr::IsWide16DType(ins.result_type)) is_wide[dst] = 1u;
    }
    last_use[prog.output_reg] = prog.num_instructions;

    uint16_t slot8_end[tqex_expr::kExprE4MaxRegs];
    uint16_t slot16_end[tqex_expr::kExprE4MaxRegs];
    uint8_t n8 = 0u;
    uint8_t n16 = 0u;

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const uint8_t r = prog.instructions[pc].dst_reg;
        if (first_def[r] != pc) continue;
        plan.reg_is_wide[r] = is_wide[r];
        if (is_wide[r] != 0u) {
            uint8_t chosen = n16;
            for (uint8_t p = 0u; p < n16; ++p) {
                if (slot16_end[p] < first_def[r]) {
                    chosen = p;
                    break;
                }
            }
            if (chosen == n16) ++n16;
            plan.reg_slot[r] = chosen;
            slot16_end[chosen] = last_use[r];
        } else {
            uint8_t chosen = n8;
            for (uint8_t p = 0u; p < n8; ++p) {
                if (slot8_end[p] < first_def[r]) {
                    chosen = p;
                    break;
                }
            }
            if (chosen == n8) ++n8;
            plan.reg_slot[r] = chosen;
            slot8_end[chosen] = last_use[r];
        }
    }
    plan.num_slots_8 = n8;
    plan.num_slots_16 = n16;
}

__device__ inline void RecordDeviceOverflow(uint32_t *d_err_flag) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    tqex_semantics::RecordOverflowFlag(d_err_flag, 1u);
#else
    (void)d_err_flag;
#endif
}

// Wave32/wave64-safe validity packer writing into dst_valid at global_block_row (multiple of 256).
__device__ inline void PackTileBlockValidBits(uint8_t *s_valid, uint8_t valid_flag,
                                              uint64_t global_block_row, uint64_t tile_global_end,
                                              uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (global_block_row >> 6u) + tid;
        if ((word_idx << 6u) < tile_global_end) {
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

__device__ inline const tqex_expr::ExprDeviceCol *LoadTileProgramToShared(
    const TqexExprProgramDesc *d_prog, const tqex_expr::ExprProgramMeta *d_meta,
    const TileBankPlan *d_plan, const tqex_expr::ExprDeviceCol *d_inputs, uint32_t num_inputs,
    TqexExprProgramDesc &s_prog, tqex_expr::ExprProgramMeta &s_meta, TileBankPlan &s_plan,
    tqex_expr::ExprDeviceCol *s_inputs) {
    const uint32_t tid = threadIdx.x;
    auto *sp = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *dp = reinterpret_cast<const uint32_t *>(d_prog);
    constexpr uint32_t kProgWords = static_cast<uint32_t>(sizeof(TqexExprProgramDesc) / 4u);
    for (uint32_t i = tid; i < kProgWords; i += kBlockThreads) sp[i] = dp[i];

    auto *sm = reinterpret_cast<uint32_t *>(&s_meta);
    const auto *dm = reinterpret_cast<const uint32_t *>(d_meta);
    constexpr uint32_t kMetaWords = static_cast<uint32_t>(sizeof(tqex_expr::ExprProgramMeta) / 4u);
    for (uint32_t i = tid; i < kMetaWords; i += kBlockThreads) sm[i] = dm[i];

    auto *spl = reinterpret_cast<uint32_t *>(&s_plan);
    const auto *dpl = reinterpret_cast<const uint32_t *>(d_plan);
    constexpr uint32_t kPlanWords = static_cast<uint32_t>(sizeof(TileBankPlan) / 4u);
    for (uint32_t i = tid; i < kPlanWords; i += kBlockThreads) spl[i] = dpl[i];

    const bool use_shared_inputs = (num_inputs <= tqex_expr::kExprMaxInputsInline);
    if (use_shared_inputs && num_inputs > 0u) {
        auto *si = reinterpret_cast<uint32_t *>(s_inputs);
        const auto *di = reinterpret_cast<const uint32_t *>(d_inputs);
        const uint32_t col_words =
            num_inputs * static_cast<uint32_t>(sizeof(tqex_expr::ExprDeviceCol) / 4u);
        for (uint32_t i = tid; i < col_words; i += kBlockThreads) si[i] = di[i];
    }
    __syncthreads();
    return use_shared_inputs ? s_inputs : d_inputs;
}

__global__ void EvalMicroTileKernel(const TqexExprProgramDesc *d_prog,
                                    const tqex_expr::ExprProgramMeta *d_meta,
                                    const TileBankPlan *d_plan,
                                    const tqex_expr::ExprDeviceCol *d_inputs, uint32_t num_inputs,
                                    const uint8_t *d_string_preds, uint64_t total_rows,
                                    uint64_t tile_start, uint32_t tile_rows, uint32_t tile_cap_rows,
                                    uint64_t *d_bank8, TileSlot16 *d_bank16, void *dst_data,
                                    uint32_t *d_tile_len, uint32_t *dst_lengths,
                                    uint64_t *dst_valid, uint32_t *d_flags,
                                    unsigned long long *d_tile_total_bytes) {
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ TileBankPlan s_plan;
    __shared__ tqex_expr::ExprDeviceCol s_inputs[tqex_expr::kExprMaxInputsInline];
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];

    const tqex_expr::ExprDeviceCol *inputs = LoadTileProgramToShared(
        d_prog, d_meta, d_plan, d_inputs, num_inputs, s_prog, s_meta, s_plan, s_inputs);

    const uint32_t tid = threadIdx.x;
    const bool produces_varchar = (s_meta.produces_varchar != 0u);
    if (produces_varchar && blockIdx.x == 0u && tid == 0u) {
        d_tile_len[tile_rows] = 0u;
    }

    const uint8_t *const global_str_pool = d_prog->string_pool;
    const uint64_t tile_global_end = tile_start + static_cast<uint64_t>(tile_rows);
    const uint32_t block_stride = gridDim.x * kBlockThreads;
    const size_t stride_elems = static_cast<size_t>(tile_cap_rows);

    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint32_t block_local = blockIdx.x * kBlockThreads; block_local < tile_rows;
         block_local += block_stride) {
        const uint32_t local_row = block_local + tid;
        uint8_t valid_flag = 0u;

        if (local_row < tile_rows) {
            const uint64_t row = tile_start + static_cast<uint64_t>(local_row);
            uint64_t valid_mask = 0ULL;
            bool overflow = false;

            auto get_valid = [&](uint8_t r) -> bool { return ((valid_mask >> r) & 1ULL) != 0ULL; };
            auto set_valid = [&](uint8_t r, bool v) {
                if (v) valid_mask |= (1ULL << r);
                else valid_mask &= ~(1ULL << r);
            };
            auto read_u64 = [&](uint8_t r) -> uint64_t {
                const size_t idx = static_cast<size_t>(s_plan.reg_slot[r]) * stride_elems +
                                   static_cast<size_t>(local_row);
                return (s_plan.reg_is_wide[r] != 0u) ? d_bank16[idx].lo : d_bank8[idx];
            };
            auto write_u64 = [&](uint8_t r, uint64_t v) {
                const size_t idx = static_cast<size_t>(s_plan.reg_slot[r]) * stride_elems +
                                   static_cast<size_t>(local_row);
                if (s_plan.reg_is_wide[r] != 0u) d_bank16[idx].lo = v;
                else d_bank8[idx] = v;
            };
            auto read_slot16 = [&](uint8_t r) -> TileSlot16 {
                return d_bank16[static_cast<size_t>(s_plan.reg_slot[r]) * stride_elems +
                                static_cast<size_t>(local_row)];
            };
            auto write_slot16 = [&](uint8_t r, const TileSlot16 &t) {
                d_bank16[static_cast<size_t>(s_plan.reg_slot[r]) * stride_elems +
                         static_cast<size_t>(local_row)] = t;
            };
            auto read_i128_any = [&](uint8_t r, uint8_t dt) -> tqex_semantics::SignedI128 {
                if (dt == TQEX_TCR_I128) return UnpackI128(read_slot16(r));
                return tqex_semantics::MakeI128FromI64(static_cast<int64_t>(read_u64(r)));
            };

            for (uint16_t pc = 0u; pc < s_prog.num_instructions; ++pc) {
                const TqexExprInstr &ins = s_prog.instructions[pc];
                const uint8_t op = ins.opcode;
                const uint8_t dst = ins.dst_reg;
                const uint8_t s0 = ins.src0_reg;
                const uint8_t s1 = ins.src1_reg;
                const uint8_t s2 = ins.src2_reg;
                const uint8_t s0_dt = s_meta.src0_dtype[pc];
                const uint8_t s1_dt = s_meta.src1_dtype[pc];

                switch (op) {
                case TQEX_EOP_COLUMN: {
                    bool v = false;
                    if (ins.result_type == TQEX_TCR_I128) {
                        tqex_semantics::SignedI128 iv{0ULL, 0LL};
                        LoadI128FromCol(inputs[s0], row, iv, v);
                        write_slot16(dst, PackI128(iv));
                    } else if (ins.result_type == TQEX_TCR_VARCHAR) {
                        tqex_expr::ExprStrSlice sl{nullptr, 0u, 0u};
                        tqex_expr::LoadStrSliceFromCol(inputs[s0], row, sl, v);
                        write_slot16(dst, PackStrSlice(sl));
                    } else {
                        uint64_t val = 0ULL;
                        tqex_expr::LoadScalar64FromCol(inputs[s0], row, val, v);
                        write_u64(dst, val);
                    }
                    set_valid(dst, v);
                    break;
                }
                case TQEX_EOP_CONSTANT: {
                    if (ins.result_type == TQEX_TCR_I128) {
                        if ((ins.flags & tqex_expr::kInstrFlagConstNull) != 0u) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            const tqex_semantics::SignedI128 iv{static_cast<uint64_t>(ins.imm_i64),
                                                                static_cast<int64_t>(ins.imm_u64)};
                            write_slot16(dst, PackI128(iv));
                            set_valid(dst, true);
                        }
                    } else if (ins.result_type == TQEX_TCR_VARCHAR) {
                        if ((ins.flags & tqex_expr::kInstrFlagConstNull) != 0u) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            const TqexExprStringLit &lit = s_prog.string_lits[s0];
                            write_slot16(dst, PackStrSlice(tqex_expr::ExprStrSlice{
                                                  global_str_pool + lit.offset, lit.length, s0}));
                            set_valid(dst, true);
                        }
                    } else {
                        uint64_t val = 0ULL;
                        bool v = false;
                        tqex_expr::EvalConstScalar64(ins, val, v);
                        write_u64(dst, val);
                        set_valid(dst, v);
                    }
                    break;
                }
                case TQEX_EOP_REFERENCE: {
                    if (tqex_expr::IsWide16DType(ins.result_type)) {
                        write_slot16(dst, read_slot16(s0));
                    } else {
                        write_u64(dst, read_u64(s0));
                    }
                    set_valid(dst, get_valid(s0));
                    break;
                }
                case TQEX_EOP_ADD:
                case TQEX_EOP_SUBTRACT:
                case TQEX_EOP_MULTIPLY:
                case TQEX_EOP_DECIMAL_ADD:
                case TQEX_EOP_DECIMAL_SUBTRACT:
                case TQEX_EOP_DECIMAL_MULTIPLY:
                case TQEX_EOP_DECIMAL128_ADD:
                case TQEX_EOP_DECIMAL128_SUB:
                case TQEX_EOP_DECIMAL128_MUL: {
                    if (ins.result_type == TQEX_TCR_I128) {
                        if (!get_valid(s0) || !get_valid(s1)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            const auto a = read_i128_any(s0, s0_dt);
                            const auto b = read_i128_any(s1, s1_dt);
                            tqex_semantics::SignedI128 res{0ULL, 0LL};
                            EvalArithI128(op, ins.aux_u8, a, b, res, overflow);
                            write_slot16(dst, PackI128(res));
                            set_valid(dst, true);
                        }
                    } else {
                        if (!get_valid(s0) || !get_valid(s1)) {
                            write_u64(dst, 0ULL);
                            set_valid(dst, false);
                        } else {
                            uint64_t res = 0ULL;
                            bool rv = true;
                            tqex_expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8,
                                                   ins.imm_i64, read_u64(s0), read_u64(s1), res, rv,
                                                   overflow);
                            write_u64(dst, res);
                            set_valid(dst, rv);
                        }
                    }
                    break;
                }
                case TQEX_EOP_DIVIDE:
                case TQEX_EOP_INT_DIV:
                case TQEX_EOP_MOD: {
                    if (!get_valid(s0) || !get_valid(s1)) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        uint64_t res = 0ULL;
                        bool rv = true;
                        tqex_expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8,
                                               ins.imm_i64, read_u64(s0), read_u64(s1), res, rv,
                                               overflow);
                        write_u64(dst, res);
                        set_valid(dst, rv);
                    }
                    break;
                }
                case TQEX_EOP_NEG:
                case TQEX_EOP_ABS: {
                    if (ins.result_type == TQEX_TCR_I128) {
                        if (!get_valid(s0)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            auto a = UnpackI128(read_slot16(s0));
                            tqex_semantics::SignedI128 res = a;
                            if (op == TQEX_EOP_NEG || a.hi < 0LL) {
                                if (!tqex_semantics::CheckedNegI128(a, res)) {
                                    overflow = true;
                                    res = tqex_semantics::SignedI128{0ULL, 0LL};
                                }
                            }
                            write_slot16(dst, PackI128(res));
                            set_valid(dst, true);
                        }
                    } else {
                        if (!get_valid(s0)) {
                            write_u64(dst, 0ULL);
                            set_valid(dst, false);
                        } else {
                            uint64_t res = 0ULL;
                            tqex_expr::EvalUnary64(op, ins.result_type, read_u64(s0), res,
                                                   overflow);
                            write_u64(dst, res);
                            set_valid(dst, true);
                        }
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
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        bool r = false;
                        if (s0_dt == TQEX_TCR_I128) {
                            r = EvalCompareI128(op, UnpackI128(read_slot16(s0)),
                                                UnpackI128(read_slot16(s1)));
                        } else if (s0_dt == TQEX_TCR_VARCHAR) {
                            r = tqex_expr::EvalCompareStr(op, UnpackStrSlice(read_slot16(s0)),
                                                          UnpackStrSlice(read_slot16(s1)));
                        } else {
                            r = tqex_expr::EvalCompare64(op, s0_dt, read_u64(s0), read_u64(s1));
                        }
                        write_u64(dst, r ? 1ULL : 0ULL);
                        set_valid(dst, true);
                    }
                    break;
                }
                case TQEX_EOP_AND: {
                    bool ov = false, oval = false;
                    tqex_semantics::SqlAnd(read_u64(s0) != 0ULL, get_valid(s0),
                                           read_u64(s1) != 0ULL, get_valid(s1), ov, oval);
                    write_u64(dst, ov ? 1ULL : 0ULL);
                    set_valid(dst, oval);
                    break;
                }
                case TQEX_EOP_OR: {
                    bool ov = false, oval = false;
                    tqex_semantics::SqlOr(read_u64(s0) != 0ULL, get_valid(s0), read_u64(s1) != 0ULL,
                                          get_valid(s1), ov, oval);
                    write_u64(dst, ov ? 1ULL : 0ULL);
                    set_valid(dst, oval);
                    break;
                }
                case TQEX_EOP_NOT: {
                    const bool av = get_valid(s0);
                    write_u64(dst, (av && read_u64(s0) == 0ULL) ? 1ULL : 0ULL);
                    set_valid(dst, av);
                    break;
                }
                case TQEX_EOP_IS_NULL: {
                    write_u64(dst, get_valid(s0) ? 0ULL : 1ULL);
                    set_valid(dst, true);
                    break;
                }
                case TQEX_EOP_IS_NOT_NULL: {
                    write_u64(dst, get_valid(s0) ? 1ULL : 0ULL);
                    set_valid(dst, true);
                    break;
                }
                case TQEX_EOP_CAST: {
                    if (!get_valid(s0)) {
                        if (ins.result_type == TQEX_TCR_I128) write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        else write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else if (s0_dt == TQEX_TCR_I128 && ins.result_type == TQEX_TCR_I128) {
                        write_slot16(dst, read_slot16(s0));
                        set_valid(dst, true);
                    } else if (ins.result_type == TQEX_TCR_I128) {
                        tqex_semantics::SignedI128 iv{0ULL, 0LL};
                        EvalCastToI128(s0_dt, read_u64(s0), iv, overflow);
                        write_slot16(dst, PackI128(iv));
                        set_valid(dst, true);
                    } else if (s0_dt == TQEX_TCR_I128) {
                        uint64_t res = 0ULL;
                        EvalCastFromI128(ins.result_type, UnpackI128(read_slot16(s0)), res,
                                         overflow);
                        write_u64(dst, res);
                        set_valid(dst, true);
                    } else {
                        uint64_t res = 0ULL;
                        tqex_expr::EvalCast64(s0_dt, ins.result_type, read_u64(s0), res, overflow);
                        write_u64(dst, res);
                        set_valid(dst, true);
                    }
                    break;
                }
                case TQEX_EOP_CASE_WHEN: {
                    const bool take_then = get_valid(s0) && (read_u64(s0) != 0ULL);
                    const uint8_t chosen = take_then ? s1 : s2;
                    if (tqex_expr::IsWide16DType(ins.result_type)) {
                        write_slot16(dst, read_slot16(chosen));
                    } else {
                        write_u64(dst, read_u64(chosen));
                    }
                    set_valid(dst, get_valid(chosen));
                    break;
                }
                case TQEX_EOP_COALESCE: {
                    const uint8_t chosen = get_valid(s0) ? s0 : s1;
                    if (tqex_expr::IsWide16DType(ins.result_type)) {
                        write_slot16(dst, read_slot16(chosen));
                    } else {
                        write_u64(dst, read_u64(chosen));
                    }
                    set_valid(dst, get_valid(chosen));
                    break;
                }
                case TQEX_EOP_NULLIF: {
                    if (!get_valid(s0)) {
                        if (tqex_expr::IsWide16DType(ins.result_type)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        } else {
                            write_u64(dst, 0ULL);
                        }
                        set_valid(dst, false);
                    } else {
                        bool eq = false;
                        if (get_valid(s1)) {
                            if (ins.result_type == TQEX_TCR_I128) {
                                eq = EvalCompareI128(TQEX_EOP_EQUAL, UnpackI128(read_slot16(s0)),
                                                     UnpackI128(read_slot16(s1)));
                            } else if (ins.result_type == TQEX_TCR_VARCHAR) {
                                eq = tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL,
                                                               UnpackStrSlice(read_slot16(s0)),
                                                               UnpackStrSlice(read_slot16(s1)));
                            } else {
                                eq = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, ins.result_type,
                                                              read_u64(s0), read_u64(s1));
                            }
                        }
                        if (eq) {
                            if (tqex_expr::IsWide16DType(ins.result_type)) {
                                write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            } else {
                                write_u64(dst, 0ULL);
                            }
                            set_valid(dst, false);
                        } else {
                            if (tqex_expr::IsWide16DType(ins.result_type)) {
                                write_slot16(dst, read_slot16(s0));
                            } else {
                                write_u64(dst, read_u64(s0));
                            }
                            set_valid(dst, true);
                        }
                    }
                    break;
                }
                case TQEX_EOP_EXTRACT_YEAR:
                case TQEX_EOP_DATE_TRUNC_SECOND:
                case TQEX_EOP_DATE_TRUNC_MINUTE:
                case TQEX_EOP_DATE_TRUNC_HOUR:
                case TQEX_EOP_DATE_TRUNC_DAY:
                case TQEX_EOP_EXTRACT_MINUTE: {
                    if (!get_valid(s0)) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        uint64_t res = 0ULL;
                        tqex_expr::EvalTemporal64(op, s0_dt, ins.result_type, read_u64(s0), res);
                        write_u64(dst, res);
                        set_valid(dst, true);
                    }
                    break;
                }
                case TQEX_EOP_STRING_PRED_REF: {
                    const uint8_t raw =
                        d_string_preds[static_cast<uint64_t>(s0) * total_rows + row];
                    if (raw >= 2u) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        write_u64(dst, (raw != 0u) ? 1ULL : 0ULL);
                        set_valid(dst, true);
                    }
                    break;
                }
                case TQEX_EOP_STRING_SLICE_LIT: {
                    if ((ins.flags & tqex_expr::kInstrFlagConstNull) != 0u) {
                        write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        set_valid(dst, false);
                    } else {
                        const TqexExprStringLit &lit = s_prog.string_lits[s0];
                        write_slot16(dst, PackStrSlice(tqex_expr::ExprStrSlice{
                                              global_str_pool + lit.offset, lit.length, s0}));
                        set_valid(dst, true);
                    }
                    break;
                }
                case TQEX_EOP_STRING_SUBSTR: {
                    const uint8_t mode = s_meta.substr_mode[pc];
                    const bool use_reg_start = (mode & tqex_expr::kSubstrModeRegStart) != 0u;
                    const bool use_reg_len = (mode & tqex_expr::kSubstrModeRegLen) != 0u;
                    const bool ok_in = get_valid(s0) && (!use_reg_start || get_valid(s1)) &&
                                       (!use_reg_len || get_valid(s2));
                    if (!ok_in) {
                        write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        set_valid(dst, false);
                    } else {
                        const int64_t start_1idx =
                            use_reg_start ? static_cast<int64_t>(read_u64(s1)) : ins.imm_i64;
                        const bool to_end = !use_reg_len && (ins.imm_u64 == UINT64_MAX);
                        const int64_t req_len =
                            use_reg_len ? static_cast<int64_t>(read_u64(s2))
                                        : (to_end ? 0LL : static_cast<int64_t>(ins.imm_u64));
                        const bool is_utf8 = (ins.flags & tqex_expr::kInstrFlagUtf8) != 0u;
                        const auto sliced = tqex_expr::EvalSubstringSlice(
                            UnpackStrSlice(read_slot16(s0)), start_1idx, req_len, to_end, is_utf8);
                        write_slot16(dst, PackStrSlice(sliced));
                        set_valid(dst, true);
                    }
                    break;
                }
                default:
                    break;
                }
            }

            if (overflow) local_overflow = 1u;
            const uint8_t out_r = s_prog.output_reg;
            const bool out_valid = get_valid(out_r) && !overflow;
            if (out_valid) valid_flag = 1u;
            else if (!overflow) local_null = 1u;

            if (produces_varchar) {
                uint32_t out_len = 0u;
                if (out_valid) {
                    const auto sl = UnpackStrSlice(read_slot16(out_r));
                    out_len = sl.len;
                    thread_bytes += static_cast<uint64_t>(out_len);
                } else {
                    write_slot16(out_r, TileSlot16{0ULL, 0ULL});
                }
                d_tile_len[local_row] = out_len;
                if (dst_lengths != nullptr) dst_lengths[row] = out_len;
            } else if (s_prog.output_dtype == TQEX_TCR_I128) {
                auto *out_i128 = static_cast<TqexTcrI128 *>(dst_data);
                if (out_valid) {
                    const auto v = UnpackI128(read_slot16(out_r));
                    out_i128[row] = TqexTcrI128{v.lo, v.hi};
                } else {
                    out_i128[row] = TqexTcrI128{0ULL, 0LL};
                }
            } else {
                const uint64_t out_val = out_valid ? read_u64(out_r) : 0ULL;
                tqex_expr::StoreScalar64ToCol(dst_data, s_prog.output_dtype, row, out_val);
            }
        }

        PackTileBlockValidBits(s_valid, valid_flag, tile_start + static_cast<uint64_t>(block_local),
                               tile_global_end, dst_valid);
    }

    if (produces_varchar) {
        s_bytes[tid] = thread_bytes;
        __syncthreads();
        for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
            __syncthreads();
        }
        if (tid == 0u && s_bytes[0] > 0ULL) {
            atomicAdd(d_tile_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
        }
    }
    if (local_overflow != 0u) RecordDeviceOverflow(&d_flags[0]);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void EmitTileVarcharKernel(const TileSlot16 *d_out_slices, const uint32_t *d_tile_off,
                                      uint64_t tile_start, uint32_t tile_rows,
                                      uint32_t running_byte_offset, uint32_t tile_total_bytes,
                                      uint8_t is_last_tile, uint32_t *dst_offsets,
                                      uint8_t *dst_chars) {
    const uint64_t count = static_cast<uint64_t>(tile_rows) + (is_last_tile != 0u ? 1ULL : 0ULL);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         idx < count; idx += stride) {
        if (idx == static_cast<uint64_t>(tile_rows)) {
            dst_offsets[tile_start + static_cast<uint64_t>(tile_rows)] =
                running_byte_offset + tile_total_bytes;
            continue;
        }
        const uint32_t local_row = static_cast<uint32_t>(idx);
        const uint32_t out_off = running_byte_offset + d_tile_off[local_row];
        dst_offsets[tile_start + idx] = out_off;
        const auto sl = UnpackStrSlice(d_out_slices[local_row]);
        if (sl.len > 0u && sl.ptr != nullptr && dst_chars != nullptr) {
            uint8_t *dp = dst_chars + out_off;
            const uint8_t *sp = sl.ptr;
            for (uint32_t k = 0u; k < sl.len; ++k) dp[k] = sp[k];
        }
    }
}

struct MicroTileStageHeader {
    TqexExprProgramDesc prog;
    tqex_expr::ExprProgramMeta meta;
    TileBankPlan plan;
};

// Computes largest multiple-of-256 micro-tile row capacity <= 65536 fitting strictly < 4 MiB VRAM.
int32_t ComputeMicroTileWorkspace(const TileBankPlan &plan, bool produces_varchar,
                                  uint32_t num_inputs, uint64_t row_count,
                                  uint32_t &tile_cap_out, size_t &scan_temp_alloc_out,
                                  size_t &total_dev_bytes_out) {
    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tqex_expr::ExprDeviceCol);
    const size_t fixed_dev = AlignUp(sizeof(TqexExprProgramDesc)) +
                             AlignUp(sizeof(tqex_expr::ExprProgramMeta)) +
                             AlignUp(sizeof(TileBankPlan)) + AlignUp(inputs_bytes) +
                             kScratchAlign * 2u;

    const size_t per_row_bytes = static_cast<size_t>(plan.num_slots_8) * sizeof(uint64_t) +
                                 static_cast<size_t>(plan.num_slots_16) * sizeof(TileSlot16) +
                                 (produces_varchar ? (2u * sizeof(uint32_t)) : 0u);

    constexpr size_t kReserveForScan = 128ULL << 10;
    const size_t bank_budget = (kMaxWorkspaceBytes > fixed_dev + kReserveForScan)
                                   ? (kMaxWorkspaceBytes - fixed_dev - kReserveForScan)
                                   : kScratchAlign;

    uint32_t max_rows = kMicroTileRows;
    if (per_row_bytes > 0u) {
        const size_t by_budget = bank_budget / per_row_bytes;
        if (by_budget < static_cast<size_t>(max_rows)) {
            max_rows = static_cast<uint32_t>(by_budget);
        }
    }
    max_rows = (max_rows / kBlockThreads) * kBlockThreads;
    if (max_rows < kBlockThreads) max_rows = kBlockThreads;

    if (row_count < static_cast<uint64_t>(max_rows)) {
        const uint32_t rounded = static_cast<uint32_t>(
            ((row_count + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads);
        if (rounded >= kBlockThreads && rounded < max_rows) max_rows = rounded;
    }

    while (true) {
        size_t scan_temp = 0u;
        size_t scan_temp_alloc = 0u;
        size_t varchar_dev = 0u;
        if (produces_varchar) {
            const size_t scan_count = static_cast<size_t>(max_rows) + 1u;
            if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                                    static_cast<const uint32_t *>(nullptr),
                                                    static_cast<uint32_t *>(nullptr), scan_count,
                                                    nullptr))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
            scan_temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
            const size_t arr_bytes = AlignUp(scan_count * sizeof(uint32_t));
            varchar_dev = arr_bytes * 2u + scan_temp_alloc;
        }
        const size_t bank8_dev = (plan.num_slots_8 > 0u)
                                     ? AlignUp(static_cast<size_t>(plan.num_slots_8) *
                                               static_cast<size_t>(max_rows) * sizeof(uint64_t))
                                     : 0u;
        const size_t bank16_dev = (plan.num_slots_16 > 0u)
                                      ? AlignUp(static_cast<size_t>(plan.num_slots_16) *
                                                static_cast<size_t>(max_rows) * sizeof(TileSlot16))
                                      : 0u;
        const size_t total_dev = fixed_dev + bank8_dev + bank16_dev + varchar_dev;
        if (total_dev < kMaxWorkspaceBytes || max_rows <= kBlockThreads) {
            if (total_dev >= kMaxWorkspaceBytes) return TQEX_EXPR_ERR_DEVICE_ALLOC;
            tile_cap_out = max_rows;
            scan_temp_alloc_out = scan_temp_alloc;
            total_dev_bytes_out = total_dev;
            return TQEX_EXPR_OK;
        }
        max_rows -= kBlockThreads;
    }
}

int32_t DispatchMicroTile(const TqexExprProgramDesc *prog, const tqex_expr::ExprProgramMeta &meta,
                          const TqexTcrColumnView *inputs, uint32_t num_inputs,
                          const uint8_t *d_string_preds, uint64_t row_count,
                          TqexTcrColumnView *dst_out, int32_t device_id) {
    TileBankPlan plan{};
    BuildTileBankPlan(*prog, meta, plan);

    const bool produces_varchar = (meta.produces_varchar != 0u);
    uint32_t tile_cap = 0u;
    size_t scan_temp_alloc = 0u;
    size_t need_dev = 0u;
    const int32_t ws_rc = ComputeMicroTileWorkspace(plan, produces_varchar, num_inputs, row_count,
                                                    tile_cap, scan_temp_alloc, need_dev);
    if (ws_rc != TQEX_EXPR_OK) return ws_rc;

    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tqex_expr::ExprDeviceCol);
    const size_t need_host =
        AlignUp(sizeof(MicroTileStageHeader), 64u) + AlignUp(inputs_bytes, 64u) + 64u;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_prog = ba.Alloc<TqexExprProgramDesc>(1u);
    auto *d_meta = ba.Alloc<tqex_expr::ExprProgramMeta>(1u);
    auto *d_plan = ba.Alloc<TileBankPlan>(1u);
    tqex_expr::ExprDeviceCol *d_in =
        (num_inputs > 0u) ? ba.Alloc<tqex_expr::ExprDeviceCol>(num_inputs) : nullptr;
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_tile_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint64_t *d_bank8 =
        (plan.num_slots_8 > 0u)
            ? ba.Alloc<uint64_t>(static_cast<size_t>(plan.num_slots_8) * tile_cap)
            : nullptr;
    TileSlot16 *d_bank16 =
        (plan.num_slots_16 > 0u)
            ? ba.Alloc<TileSlot16>(static_cast<size_t>(plan.num_slots_16) * tile_cap)
            : nullptr;
    uint32_t *d_tile_len =
        produces_varchar ? ba.Alloc<uint32_t>(static_cast<size_t>(tile_cap) + 1u) : nullptr;
    uint32_t *d_tile_off =
        produces_varchar ? ba.Alloc<uint32_t>(static_cast<size_t>(tile_cap) + 1u) : nullptr;
    void *d_scan_temp = produces_varchar ? ba.AllocBytes(scan_temp_alloc) : nullptr;

    if (!d_prog || !d_meta || !d_plan || !d_flags || !d_tile_total_bytes ||
        (num_inputs > 0u && !d_in) || (plan.num_slots_8 > 0u && !d_bank8) ||
        (plan.num_slots_16 > 0u && !d_bank16) ||
        (produces_varchar && (!d_tile_len || !d_tile_off || !d_scan_temp))) {
        return TQEX_EXPR_ERR_DEVICE_ALLOC;
    }

    auto *h_hdr = reinterpret_cast<MicroTileStageHeader *>(sc.h_meta());
    std::memcpy(&h_hdr->prog, prog, sizeof(TqexExprProgramDesc));
    std::memcpy(&h_hdr->meta, &meta, sizeof(tqex_expr::ExprProgramMeta));
    std::memcpy(&h_hdr->plan, &plan, sizeof(TileBankPlan));

    if (HipFail(hipMemcpyAsync(d_prog, &h_hdr->prog, sizeof(TqexExprProgramDesc),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_meta, &h_hdr->meta, sizeof(tqex_expr::ExprProgramMeta),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_plan, &h_hdr->plan, sizeof(TileBankPlan), hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    if (num_inputs > 0u) {
        const size_t in_off = AlignUp(sizeof(MicroTileStageHeader), 64u);
        auto *h_in = reinterpret_cast<tqex_expr::ExprDeviceCol *>(sc.h_meta() + in_off);
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            h_in[i] = tqex_expr::MakeDeviceCol(inputs[i]);
        }
        if (HipFail(hipMemcpyAsync(d_in, h_in, inputs_bytes, hipMemcpyHostToDevice, stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    struct TileHostStatus {
        uint32_t overflow;
        uint32_t any_null;
        unsigned long long tile_bytes;
    };
    const size_t status_off =
        AlignUp(sizeof(MicroTileStageHeader), 64u) + AlignUp(inputs_bytes, 64u);
    auto *h_status = reinterpret_cast<TileHostStatus *>(sc.h_meta() + status_off);

    uint64_t running_byte_offset = 0ULL;
    uint32_t cumulative_null = 0u;
    const uint8_t out_slot = plan.reg_slot[prog->output_reg];

    for (uint64_t tile_start = 0ULL; tile_start < row_count; tile_start += tile_cap) {
        const uint64_t rem = row_count - tile_start;
        const uint32_t tile_rows =
            static_cast<uint32_t>(rem > static_cast<uint64_t>(tile_cap) ? tile_cap : rem);
        const uint32_t grid = GridBlocksFor(tile_rows);

        if (produces_varchar) {
            if (HipFail(hipMemsetAsync(d_tile_total_bytes, 0, sizeof(unsigned long long), stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
        }

        EvalMicroTileKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_prog, d_meta, d_plan, d_in, num_inputs, d_string_preds, row_count, tile_start,
            tile_rows, tile_cap, d_bank8, d_bank16, dst_out->data, d_tile_len, dst_out->lengths,
            dst_out->valid_bits, d_flags, d_tile_total_bytes);
        if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        if (produces_varchar) {
            if (HipFail(hipMemcpyAsync(&h_status->overflow, d_flags, sizeof(uint32_t) * 2u,
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(&h_status->tile_bytes, d_tile_total_bytes,
                                       sizeof(unsigned long long), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (h_status->overflow != 0u) return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
            if (h_status->any_null != 0u) cumulative_null = 1u;

            const uint64_t tile_bytes = static_cast<uint64_t>(h_status->tile_bytes);
            if (tile_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
                running_byte_offset >
                    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - tile_bytes) {
                return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
            }
            if (tile_bytes > 0ULL && !dst_out->data) return TQEX_EXPR_ERR_INVALID_ARG;

            size_t exec_temp = scan_temp_alloc;
            const size_t scan_count = static_cast<size_t>(tile_rows) + 1u;
            if (HipFail(tqex_tcr_prim::ExclusiveSum(d_scan_temp, exec_temp, d_tile_len, d_tile_off,
                                                    scan_count, stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }

            const uint8_t is_last_tile = (tile_start + tile_rows == row_count) ? 1u : 0u;
            const TileSlot16 *d_out_slices =
                d_bank16 + static_cast<size_t>(out_slot) * static_cast<size_t>(tile_cap);
            EmitTileVarcharKernel<<<GridBlocksFor(static_cast<uint64_t>(tile_rows) + is_last_tile),
                                    kBlockThreads, 0, stream>>>(
                d_out_slices, d_tile_off, tile_start, tile_rows,
                static_cast<uint32_t>(running_byte_offset), static_cast<uint32_t>(tile_bytes),
                is_last_tile, dst_out->offsets, static_cast<uint8_t *>(dst_out->data));
            if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            running_byte_offset += tile_bytes;
        }
    }

    if (produces_varchar) {
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        dst_out->row_count = row_count;
        dst_out->byte_count = running_byte_offset;
        dst_out->has_nulls = (cumulative_null != 0u) ? 1u : 0u;
        return TQEX_EXPR_OK;
    }

    if (HipFail(hipMemcpyAsync(&h_status->overflow, d_flags, sizeof(uint32_t) * 2u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_status->overflow != 0u) return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    dst_out->row_count = row_count;
    dst_out->has_nulls = (h_status->any_null != 0u) ? 1u : 0u;
    return TQEX_EXPR_OK;
}

} // namespace
} // namespace tqex_expr_microtile

extern "C" int32_t tqex_expr_eval_microtile_v1(const TqexExprProgramDesc *program,
                                               const TqexTcrColumnView *inputs, uint32_t num_inputs,
                                               const uint8_t *d_string_preds_or_null,
                                               uint32_t num_string_preds,
                                               TqexTcrColumnView *dst_out, int32_t device_id) {
    tqex_expr::ExprProgramMeta meta{};
    uint64_t row_count = 0ULL;
    const int32_t val_rc = tqex_expr::ValidateAndAnalyzeProgram(
        program, inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out,
        tqex_expr::kExprE4MaxRegs, /*allow_int128=*/true, meta, row_count);
    if (val_rc != TQEX_EXPR_OK) return val_rc;

    const int32_t dev_rc = tqex_expr_microtile::ValidateDevice(device_id);
    if (dev_rc != TQEX_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        if (meta.produces_varchar != 0u) {
            dst_out->byte_count = 0ULL;
            if (dst_out->offsets != nullptr) {
                if (tqex_expr_microtile::HipFail(hipMemset(dst_out->offsets, 0, sizeof(uint32_t)))) {
                    return TQEX_EXPR_ERR_KERNEL_LAUNCH;
                }
            }
        }
        return TQEX_EXPR_OK;
    }

    return tqex_expr_microtile::DispatchMicroTile(program, meta, inputs, num_inputs,
                                                  d_string_preds_or_null, row_count, dst_out,
                                                  device_id);
}
