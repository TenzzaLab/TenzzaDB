// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Expression error diagnostics: MITNAR-1.0, TenzzaLab 2026.
// Pure native GPU GPU Expr Engine E4: 64K-row L2 micro-tile evaluator (< 4 MiB VRAM
// workspace on ScratchArenaPool; zero full-table intermediates).
// Supports all opcodes 1..85 including INT128/DECIMAL(38,s), wide DAGs (up to 64 virtual
// registers in L2-resident tile register banks), and multi-stage VARCHAR streaming.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe).

#include "common/try_evaluation.hpp"
#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_compressed_reader.hpp"
#include "expr/expr_wide_cast.hpp"
#include "expr/expr_row_errors.hpp"
#include "common/semantics/exact_avg.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tenzza::expr::microtile {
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
    uint8_t reg_slot[tenzza::expr::kExprE4MaxRegs];
    uint8_t reg_is_wide[tenzza::expr::kExprE4MaxRegs];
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

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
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
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_ERR_INVALID_ARG;
    return TENZZA_EXPR_OK;
}

using tenzza::runtime::DefaultStreamFence;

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

__host__ __device__ inline TileSlot16 PackStrSlice(const tenzza::expr::ExprStrSlice &sl) {
    TileSlot16 t{};
    t.lo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sl.ptr));
    t.hi = (static_cast<uint64_t>(sl.dict_code) << 32u) | static_cast<uint64_t>(sl.len);
    return t;
}

__host__ __device__ inline tenzza::expr::ExprStrSlice UnpackStrSlice(const TileSlot16 &t) {
    tenzza::expr::ExprStrSlice sl{};
    sl.ptr = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(t.lo));
    sl.len = static_cast<uint32_t>(t.hi & 0xFFFFFFFFULL);
    sl.dict_code = static_cast<uint32_t>(t.hi >> 32u);
    return sl;
}

__host__ __device__ inline TileSlot16 PackI128(tenzza::runtime::semantics::SignedI128 v) {
    return TileSlot16{v.lo, static_cast<uint64_t>(v.hi)};
}

__host__ __device__ inline tenzza::runtime::semantics::SignedI128 UnpackI128(const TileSlot16 &t) {
    return tenzza::runtime::semantics::SignedI128{t.lo, static_cast<int64_t>(t.hi)};
}

__device__ inline void LoadI128FromCol(const tenzza::expr::ExprDeviceCol &col, uint64_t row,
                                       tenzza::runtime::semantics::SignedI128 &val_out, bool &valid_out) {
    valid_out = tenzza::expr::BitmaskValid(col.valid_bits, row);
    if (!valid_out) {
        val_out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
        return;
    }
    const TenzzaI128 raw = static_cast<const TenzzaI128 *>(col.data)[row];
    val_out.lo = raw.lo;
    val_out.hi = raw.hi;
}

__device__ inline bool EvalCompareI128(uint8_t opcode, tenzza::runtime::semantics::SignedI128 a,
                                       tenzza::runtime::semantics::SignedI128 b) {
    return tenzza::expr::ApplyCmpResult(opcode, tenzza::runtime::semantics::CmpI128(a, b));
}

__device__ inline void EvalDecimalDivI128(uint8_t aux_u8, int64_t scale_shift,
                                          tenzza::runtime::semantics::SignedI128 a,
                                          tenzza::runtime::semantics::SignedI128 b,
                                          tenzza::runtime::semantics::SignedI128 &out, bool &out_valid,
                                          bool &overflow) {
    if (b.lo == 0ULL && b.hi == 0LL) {
        out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
        out_valid = false;
        return;
    }
    const bool neg = (a.hi < 0LL) != (b.hi < 0LL);
    uint64_t n_lo = a.lo;
    uint64_t n_hi = static_cast<uint64_t>(a.hi);
    if (a.hi < 0LL) {
        n_lo = 0ULL - a.lo;
        n_hi = ~static_cast<uint64_t>(a.hi) + ((n_lo == 0ULL) ? 1ULL : 0ULL);
    }
    uint64_t d_lo = b.lo;
    uint64_t d_hi = static_cast<uint64_t>(b.hi);
    if (b.hi < 0LL) {
        d_lo = 0ULL - b.lo;
        d_hi = ~static_cast<uint64_t>(b.hi) + ((d_lo == 0ULL) ? 1ULL : 0ULL);
    }
    if (scale_shift > 0LL) {
        if (scale_shift > 38LL) {
            if (n_lo != 0ULL || n_hi != 0ULL) {
                overflow = true; out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = false; return;
            }
            out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = true; return;
        }
        if ((n_hi >> 63u) != 0ULL) {
            overflow = true; out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = false; return;
        }
        uint64_t p_lo = 0ULL, p_hi = 0ULL;
        tenzza::runtime::semantics::Pow10U128(static_cast<uint32_t>(scale_shift), p_lo, p_hi);
        tenzza::runtime::semantics::SignedI128 scaled{0ULL, 0LL};
        if (!tenzza::runtime::semantics::CheckedMulI128(
                tenzza::runtime::semantics::SignedI128{n_lo, static_cast<int64_t>(n_hi)},
                tenzza::runtime::semantics::SignedI128{p_lo, static_cast<int64_t>(p_hi)}, scaled)) {
            overflow = true; out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = false; return;
        }
        n_lo = scaled.lo;
        n_hi = static_cast<uint64_t>(scaled.hi);
    } else if (scale_shift < 0LL) {
        const int64_t drop = -scale_shift;
        if (drop > 38LL || (d_hi >> 63u) != 0ULL) {
            out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = true; return;
        }
        uint64_t p_lo = 0ULL, p_hi = 0ULL;
        tenzza::runtime::semantics::Pow10U128(static_cast<uint32_t>(drop), p_lo, p_hi);
        tenzza::runtime::semantics::SignedI128 scaled{0ULL, 0LL};
        if (!tenzza::runtime::semantics::CheckedMulI128(
                tenzza::runtime::semantics::SignedI128{d_lo, static_cast<int64_t>(d_hi)},
                tenzza::runtime::semantics::SignedI128{p_lo, static_cast<int64_t>(p_hi)}, scaled)) {
            out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = true; return;
        }
        d_lo = scaled.lo;
        d_hi = static_cast<uint64_t>(scaled.hi);
    }
    uint64_t q_lo = 0ULL, q_hi = 0ULL, r_lo = 0ULL, r_hi = 0ULL;
    tenzza::runtime::semantics::DivModU128(n_lo, n_hi, d_lo, d_hi, q_lo, q_hi, r_lo, r_hi);
    if ((q_hi >> 63u) != 0ULL) {
        overflow = true; out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = false; return;
    }
    tenzza::runtime::semantics::SignedI128 res{q_lo, static_cast<int64_t>(q_hi)};
    if (neg && (q_lo != 0ULL || q_hi != 0ULL)) {
        if (!tenzza::runtime::semantics::CheckedNegI128(res, res)) {
            overflow = true; out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = false; return;
        }
    }
    const uint32_t width = (aux_u8 != 0u) ? static_cast<uint32_t>(aux_u8) : 38u;
    if (!tenzza::runtime::semantics::Decimal128FitsWidth(res, width)) {
        overflow = true; out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL}; out_valid = false; return;
    }
    out = res;
    out_valid = true;
}

__device__ inline void EvalArithI128(uint8_t opcode, uint8_t aux_u8, tenzza::runtime::semantics::SignedI128 a,
                                     tenzza::runtime::semantics::SignedI128 b, tenzza::runtime::semantics::SignedI128 &out,
                                     bool &overflow) {
    bool ok = false;
    const bool is_dec = (opcode == TENZZA_EOP_DECIMAL128_ADD || opcode == TENZZA_EOP_DECIMAL128_SUB ||
                         opcode == TENZZA_EOP_DECIMAL128_MUL || opcode == TENZZA_EOP_DECIMAL_ADD ||
                         opcode == TENZZA_EOP_DECIMAL_SUBTRACT ||
                         opcode == TENZZA_EOP_DECIMAL_MULTIPLY);
    if (opcode == TENZZA_EOP_ADD || opcode == TENZZA_EOP_DECIMAL128_ADD ||
        opcode == TENZZA_EOP_DECIMAL_ADD) {
        ok = tenzza::runtime::semantics::CheckedAddI128(a, b, out);
    } else if (opcode == TENZZA_EOP_SUBTRACT || opcode == TENZZA_EOP_DECIMAL128_SUB ||
               opcode == TENZZA_EOP_DECIMAL_SUBTRACT) {
        ok = tenzza::runtime::semantics::CheckedSubI128(a, b, out);
    } else if (opcode == TENZZA_EOP_MULTIPLY || opcode == TENZZA_EOP_DECIMAL128_MUL ||
               opcode == TENZZA_EOP_DECIMAL_MULTIPLY) {
        ok = tenzza::runtime::semantics::CheckedMulI128(a, b, out);
    }
    if (!ok) {
        overflow = true;
        out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
        return;
    }
    if (is_dec) {
        const uint32_t width = (aux_u8 != 0u) ? static_cast<uint32_t>(aux_u8) : 38u;
        if (!tenzza::runtime::semantics::Decimal128FitsWidth(out, width)) {
            overflow = true;
            out = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
        }
    }
}

__device__ __noinline__ void EvalTileMathOp64(uint8_t op, uint8_t dst_dt, uint8_t src0_dt,
                                              uint8_t src1_dt, uint64_t a, uint64_t b,
                                              int64_t imm_i64, bool has_reg_b, uint64_t &out,
                                              bool &overflow) {
    tenzza::expr::EvalMathOp64Common(op, dst_dt, src0_dt, src1_dt, a, b, imm_i64, has_reg_b, out,
                                  overflow);
}

__device__ __noinline__ void EvalTileExtendedOp64(uint8_t op, uint8_t dst_dt, uint8_t s0_dt,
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

__device__ __noinline__ void EvalTileDecimalRoundTruncI128(
    uint8_t op, uint8_t s1_dt, uint8_t aux_u8, int64_t imm_i64, uint64_t imm_u64,
    tenzza::runtime::semantics::SignedI128 a, uint64_t b, bool has_reg_b, tenzza::runtime::semantics::SignedI128 &out,
    bool &overflow) {
    tenzza::expr::EvalDecimalRoundTruncI128(op, s1_dt, aux_u8, imm_i64, imm_u64, a, b, has_reg_b, out,
                                         overflow);
}

__device__ __noinline__ void EvalTileBitwiseI128(
    uint8_t op, tenzza::runtime::semantics::SignedI128 a,
    tenzza::runtime::semantics::SignedI128 b, tenzza::runtime::semantics::SignedI128 &out,
    bool &overflow) {
    tenzza::expr::EvalBitwiseOpI128(op, a, b, out, overflow);
}

__device__ __noinline__ void EvalTileRoundI128(
    uint8_t s1_dt, tenzza::runtime::semantics::SignedI128 a,
    tenzza::runtime::semantics::SignedI128 b128, uint64_t b64, int64_t imm_i64, bool has_reg_b,
    tenzza::runtime::semantics::SignedI128 &out) {
    const int64_t digits = tenzza::expr::ResolveRoundDigitsI128(s1_dt, b128, b64, imm_i64, has_reg_b);
    out = tenzza::expr::EvalRoundI128(a, digits);
}

// Liveness-based physical bank compaction for up to 64 virtual registers.
void BuildTileBankPlan(const TenzzaExprProgramDesc &prog, const tenzza::expr::ExprProgramMeta &meta,
                       TileBankPlan &plan) {
    std::memset(&plan, 0, sizeof(plan));
    uint16_t first_def[tenzza::expr::kExprE4MaxRegs];
    uint16_t last_use[tenzza::expr::kExprE4MaxRegs];
    uint8_t is_wide[tenzza::expr::kExprE4MaxRegs];
    for (uint32_t r = 0u; r < tenzza::expr::kExprE4MaxRegs; ++r) {
        first_def[r] = 0xFFFFu;
        last_use[r] = 0u;
        is_wide[r] = 0u;
    }

    auto mark_use = [&](uint8_t r, uint16_t pc) {
        if (r < tenzza::expr::kExprE4MaxRegs && pc > last_use[r]) last_use[r] = pc;
    };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode;
        const uint8_t use = tenzza::expr::RegisterOperands(op, ins.src1_reg, meta.substr_mode[pc]);
        if (use & 1u) mark_use(ins.src0_reg, pc);
        if (use & 2u) mark_use(ins.src1_reg, pc);
        if (use & 4u) mark_use(ins.src2_reg, pc);

        const uint8_t dst = ins.dst_reg;
        if (first_def[dst] == 0xFFFFu) first_def[dst] = pc;
        if (pc > last_use[dst]) last_use[dst] = pc;
        if (tenzza::expr::IsWide16DType(ins.result_type)) is_wide[dst] = 1u;
    }
    last_use[prog.output_reg] = prog.num_instructions;

    uint16_t slot8_end[tenzza::expr::kExprE4MaxRegs];
    uint16_t slot16_end[tenzza::expr::kExprE4MaxRegs];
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
    tenzza::runtime::semantics::RecordOverflowFlag(d_err_flag, 1u);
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

__device__ inline const tenzza::expr::ExprDeviceCol *LoadTileProgramToShared(
    const TenzzaExprProgramDesc *d_prog, const tenzza::expr::ExprProgramMeta *d_meta,
    const TileBankPlan *d_plan, const tenzza::expr::ExprDeviceCol *d_inputs, uint32_t num_inputs,
    TenzzaExprProgramDesc &s_prog, tenzza::expr::ExprProgramMeta &s_meta, TileBankPlan &s_plan,
    tenzza::expr::ExprDeviceCol *s_inputs) {
    const uint32_t tid = threadIdx.x;
    auto *sp = reinterpret_cast<uint32_t *>(&s_prog);
    const auto *dp = reinterpret_cast<const uint32_t *>(d_prog);
    constexpr uint32_t kProgWords = static_cast<uint32_t>(sizeof(TenzzaExprProgramDesc) / 4u);
    for (uint32_t i = tid; i < kProgWords; i += kBlockThreads) sp[i] = dp[i];

    auto *sm = reinterpret_cast<uint32_t *>(&s_meta);
    const auto *dm = reinterpret_cast<const uint32_t *>(d_meta);
    constexpr uint32_t kMetaWords = static_cast<uint32_t>(sizeof(tenzza::expr::ExprProgramMeta) / 4u);
    for (uint32_t i = tid; i < kMetaWords; i += kBlockThreads) sm[i] = dm[i];

    auto *spl = reinterpret_cast<uint32_t *>(&s_plan);
    const auto *dpl = reinterpret_cast<const uint32_t *>(d_plan);
    constexpr uint32_t kPlanWords = static_cast<uint32_t>(sizeof(TileBankPlan) / 4u);
    for (uint32_t i = tid; i < kPlanWords; i += kBlockThreads) spl[i] = dpl[i];

    const bool use_shared_inputs = (num_inputs <= tenzza::expr::kExprMaxInputsInline);
    if (use_shared_inputs && num_inputs > 0u) {
        auto *si = reinterpret_cast<uint32_t *>(s_inputs);
        const auto *di = reinterpret_cast<const uint32_t *>(d_inputs);
        const uint32_t col_words =
            num_inputs * static_cast<uint32_t>(sizeof(tenzza::expr::ExprDeviceCol) / 4u);
        for (uint32_t i = tid; i < col_words; i += kBlockThreads) si[i] = di[i];
    }
    __syncthreads();
    return use_shared_inputs ? s_inputs : d_inputs;
}

// pass_mode: 0 = fixed/I128 output, 1 = varchar pass 1 (measure lengths + valid bits + total bytes),
//            2 = varchar pass 2 (copy output bytes directly into dst_data + dst_offsets[row]).
// Single grid-stride launch across all `total_rows`:
//   - LocalRegPath == true  (<=16 8B slots && <=8 16B slots): thread-private registers, ZERO global bank!
//   - LocalRegPath == false (wide DAG >16 slots): CTA-bounded global bank indexed by persistent thread id.
// BankMode: 0 = scalar registers (<=8 8B, <=2 16B, zero local-mem spill),
//           1 = medium local regs (<=16 8B, <=8 16B), 2 = CTA-bounded global bank.
template <uint32_t BankMode, bool HasCompInputs>
__global__ void EvalMicroTileKernel(const TenzzaExprProgramDesc *d_prog,
                                    const tenzza::expr::ExprProgramMeta *d_meta,
                                    const TileBankPlan *d_plan,
                                    const tenzza::expr::ExprDeviceCol *d_inputs,
                                    const tenzza::expr::CompressedFixedColDev *d_comp_inputs,
                                    uint32_t num_inputs,
                                    const uint8_t *d_string_preds, uint64_t total_rows,
                                    uint32_t bank_stride_threads, uint8_t pass_mode,
                                    uint64_t *d_bank8, TileSlot16 *d_bank16, void *dst_data,
                                    const uint32_t *dst_offsets, uint32_t *d_all_lens,
                                    uint32_t *dst_lengths, uint64_t *dst_valid, uint32_t *d_flags,
                                    unsigned long long *d_total_bytes) {
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ TileBankPlan s_plan;
    __shared__ tenzza::expr::ExprDeviceCol s_inputs[tenzza::expr::kExprMaxInputsInline];
    __shared__ tenzza::expr::CompressedFixedColDev
        s_comp[HasCompInputs ? tenzza::expr::kCompFixedMaxInputs : 1u];
    __shared__ tenzza::expr::BlockFixedSegCache s_seg_cache;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];

    const tenzza::expr::ExprDeviceCol *inputs = LoadTileProgramToShared(
        d_prog, d_meta, d_plan, d_inputs, num_inputs, s_prog, s_meta, s_plan, s_inputs);

    const uint32_t tid = threadIdx.x;
    const uint32_t comp_n =
        (num_inputs < tenzza::expr::kCompFixedMaxInputs) ? num_inputs : tenzza::expr::kCompFixedMaxInputs;
    if constexpr (HasCompInputs) {
        if (comp_n > 0u && d_comp_inputs != nullptr) {
            const uint32_t comp_words =
                comp_n * static_cast<uint32_t>(sizeof(tenzza::expr::CompressedFixedColDev) / 4u);
            auto *sc_u = reinterpret_cast<uint32_t *>(s_comp);
            const auto *dc_u = reinterpret_cast<const uint32_t *>(d_comp_inputs);
            for (uint32_t i = tid; i < comp_words; i += kBlockThreads) sc_u[i] = dc_u[i];
        }
        tenzza::expr::InitBlockFixedSegCache(s_seg_cache);
    }

    if (pass_mode == 1u && blockIdx.x == 0u && tid == 0u) {
        d_all_lens[total_rows] = 0u;
    }

    const uint8_t *const global_str_pool = d_prog->string_pool;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const size_t stride_elems = static_cast<size_t>(bank_stride_threads);
    const size_t bank_tid = static_cast<size_t>(blockIdx.x) * kBlockThreads + tid;

    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;
    bool local_comp_fb = false;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < total_rows; block_row += block_stride) {
        if constexpr (HasCompInputs) {
            const uint64_t block_last = (block_row + kBlockThreads - 1ULL < total_rows)
                                            ? (block_row + kBlockThreads - 1ULL)
                                            : (total_rows - 1ULL);
            tenzza::expr::LoadBlockFixedSegCache(s_comp, comp_n, block_row, block_last, s_seg_cache);
        }
        const uint64_t row = block_row + static_cast<uint64_t>(tid);
        uint8_t valid_flag = 0u;

        if (row < total_rows) {
            uint64_t r8_0 = 0ULL, r8_1 = 0ULL, r8_2 = 0ULL, r8_3 = 0ULL;
            uint64_t r8_4 = 0ULL, r8_5 = 0ULL, r8_6 = 0ULL, r8_7 = 0ULL;
            TileSlot16 r16_0{0ULL, 0ULL}, r16_1{0ULL, 0ULL};
            uint64_t l_bank8[(BankMode == 1u) ? 16u : 1u]{};
            TileSlot16 l_bank16[(BankMode == 1u) ? 8u : 1u]{};
            uint64_t valid_mask = 0ULL;
            uint64_t pending = 0ULL;
            bool overflow = false;

            auto get_valid = [&](uint8_t r) -> bool { return ((valid_mask >> r) & 1ULL) != 0ULL; };
            auto set_valid = [&](uint8_t r, bool v) {
                if (v) valid_mask |= (1ULL << r);
                else valid_mask &= ~(1ULL << r);
            };
            auto read_u64 = [&](uint8_t r) -> uint64_t {
                const uint8_t sl = s_plan.reg_slot[r];
                if constexpr (BankMode == 0u) {
                    if (s_plan.reg_is_wide[r] != 0u) return (sl == 0u) ? r16_0.lo : r16_1.lo;
                    switch (sl) {
                    case 0u: return r8_0;
                    case 1u: return r8_1;
                    case 2u: return r8_2;
                    case 3u: return r8_3;
                    case 4u: return r8_4;
                    case 5u: return r8_5;
                    case 6u: return r8_6;
                    default: return r8_7;
                    }
                } else if constexpr (BankMode == 1u) {
                    return (s_plan.reg_is_wide[r] != 0u) ? l_bank16[sl].lo : l_bank8[sl];
                } else {
                    const size_t idx = static_cast<size_t>(sl) * stride_elems + bank_tid;
                    return (s_plan.reg_is_wide[r] != 0u) ? d_bank16[idx].lo : d_bank8[idx];
                }
            };
            auto write_u64 = [&](uint8_t r, uint64_t v) {
                const uint8_t sl = s_plan.reg_slot[r];
                if constexpr (BankMode == 0u) {
                    if (s_plan.reg_is_wide[r] != 0u) {
                        if (sl == 0u) r16_0.lo = v;
                        else r16_1.lo = v;
                        return;
                    }
                    switch (sl) {
                    case 0u: r8_0 = v; break;
                    case 1u: r8_1 = v; break;
                    case 2u: r8_2 = v; break;
                    case 3u: r8_3 = v; break;
                    case 4u: r8_4 = v; break;
                    case 5u: r8_5 = v; break;
                    case 6u: r8_6 = v; break;
                    default: r8_7 = v; break;
                    }
                } else if constexpr (BankMode == 1u) {
                    if (s_plan.reg_is_wide[r] != 0u) l_bank16[sl].lo = v;
                    else l_bank8[sl] = v;
                } else {
                    const size_t idx = static_cast<size_t>(sl) * stride_elems + bank_tid;
                    if (s_plan.reg_is_wide[r] != 0u) d_bank16[idx].lo = v;
                    else d_bank8[idx] = v;
                }
            };
            auto read_slot16 = [&](uint8_t r) -> TileSlot16 {
                const uint8_t sl = s_plan.reg_slot[r];
                if constexpr (BankMode == 0u) {
                    return (sl == 0u) ? r16_0 : r16_1;
                } else if constexpr (BankMode == 1u) {
                    return l_bank16[sl];
                } else {
                    return d_bank16[static_cast<size_t>(sl) * stride_elems + bank_tid];
                }
            };
            auto write_slot16 = [&](uint8_t r, const TileSlot16 &t) {
                const uint8_t sl = s_plan.reg_slot[r];
                if constexpr (BankMode == 0u) {
                    if (sl == 0u) r16_0 = t;
                    else r16_1 = t;
                } else if constexpr (BankMode == 1u) {
                    l_bank16[sl] = t;
                } else {
                    d_bank16[static_cast<size_t>(sl) * stride_elems + bank_tid] = t;
                }
            };
            auto read_i128_any = [&](uint8_t r, uint8_t dt) -> tenzza::runtime::semantics::SignedI128 {
                if (dt == TENZZA_DTYPE_I128) return UnpackI128(read_slot16(r));
                return tenzza::runtime::semantics::MakeI128FromI64(static_cast<int64_t>(read_u64(r)));
            };

            for (uint16_t pc = 0u; pc < s_prog.num_instructions; ++pc) {
                const TenzzaExprInstr &ins = s_prog.instructions[pc];
                const uint8_t op = ins.opcode;
                const uint8_t dst = ins.dst_reg;
                const uint8_t s0 = ins.src0_reg;
                const uint8_t s1 = ins.src1_reg;
                const uint8_t s2 = ins.src2_reg;
                const uint8_t s0_dt = s_meta.src0_dtype[pc];
                const uint8_t s1_dt = s_meta.src1_dtype[pc];
                const uint8_t s2_dt = s_meta.src2_dtype[pc];
                uint8_t chosen = 0u;

                switch (op) {
                case TENZZA_EOP_COLUMN: {
                    bool v = false;
                    if (ins.result_type == TENZZA_DTYPE_I128) {
                        tenzza::runtime::semantics::SignedI128 iv{0ULL, 0LL};
                        LoadI128FromCol(inputs[s0], row, iv, v);
                        write_slot16(dst, PackI128(iv));
                    } else if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                        tenzza::expr::ExprStrSlice sl{nullptr, 0u, 0u};
                        tenzza::expr::LoadStrSliceFromCol(inputs[s0], row, sl, v);
                        write_slot16(dst, PackStrSlice(sl));
                    } else {
                        uint64_t val = 0ULL;
                        if constexpr (HasCompInputs) {
                            if (s0 < comp_n && s_comp[s0].is_compressed != 0u) {
                                tenzza::expr::LoadCompressedFixedScalar64Dev(
                                    s_comp[s0], s0, row, &s_seg_cache, val, v, local_comp_fb);
                            } else {
                                tenzza::expr::LoadScalar64FromCol(inputs[s0], row, val, v);
                            }
                        } else {
                            tenzza::expr::LoadScalar64FromCol(inputs[s0], row, val, v);
                        }
                        write_u64(dst, val);
                    }
                    set_valid(dst, v);
                    break;
                }
                case TENZZA_EOP_CONSTANT: {
                    if (ins.result_type == TENZZA_DTYPE_I128) {
                        if ((ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            const tenzza::runtime::semantics::SignedI128 iv{static_cast<uint64_t>(ins.imm_i64),
                                                                static_cast<int64_t>(ins.imm_u64)};
                            write_slot16(dst, PackI128(iv));
                            set_valid(dst, true);
                        }
                    } else if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                        if ((ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            const TenzzaExprStringLit &lit = s_prog.string_lits[s0];
                            write_slot16(dst, PackStrSlice(tenzza::expr::ExprStrSlice{
                                                  global_str_pool + lit.offset, lit.length, s0}));
                            set_valid(dst, true);
                        }
                    } else {
                        uint64_t val = 0ULL;
                        bool v = false;
                        tenzza::expr::EvalConstScalar64(ins, val, v);
                        write_u64(dst, val);
                        set_valid(dst, v);
                    }
                    break;
                }
                case TENZZA_EOP_REFERENCE: {
                    if (tenzza::expr::IsWide16DType(ins.result_type)) {
                        write_slot16(dst, read_slot16(s0));
                    } else {
                        write_u64(dst, read_u64(s0));
                    }
                    set_valid(dst, get_valid(s0));
                    break;
                }
                case TENZZA_EOP_ADD:
                case TENZZA_EOP_SUBTRACT:
                case TENZZA_EOP_MULTIPLY:
                case TENZZA_EOP_DECIMAL_ADD:
                case TENZZA_EOP_DECIMAL_SUBTRACT:
                case TENZZA_EOP_DECIMAL_MULTIPLY:
                case TENZZA_EOP_DECIMAL128_ADD:
                case TENZZA_EOP_DECIMAL128_SUB:
                case TENZZA_EOP_DECIMAL128_MUL: {
                    if (ins.result_type == TENZZA_DTYPE_I128) {
                        if (!get_valid(s0) || !get_valid(s1)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            const auto a = read_i128_any(s0, s0_dt);
                            const auto b = read_i128_any(s1, s1_dt);
                            tenzza::runtime::semantics::SignedI128 res{0ULL, 0LL};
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
                            tenzza::expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8,
                                                   ins.imm_i64, read_u64(s0), read_u64(s1), res, rv,
                                                   overflow);
                            write_u64(dst, res);
                            set_valid(dst, rv);
                        }
                    }
                    break;
                }
                case TENZZA_EOP_DECIMAL_DIV:
                case TENZZA_EOP_DECIMAL128_DIV: {
                    if (ins.result_type == TENZZA_DTYPE_I128) {
                        if (!get_valid(s0) || !get_valid(s1)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            const auto a = read_i128_any(s0, s0_dt);
                            const auto b = read_i128_any(s1, s1_dt);
                            tenzza::runtime::semantics::SignedI128 res{0ULL, 0LL};
                            bool rv = true;
                            EvalDecimalDivI128(ins.aux_u8, ins.imm_i64, a, b, res, rv, overflow);
                            write_slot16(dst, PackI128(res));
                            set_valid(dst, rv);
                        }
                    } else if (!get_valid(s0) || !get_valid(s1)) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else if (op == TENZZA_EOP_DECIMAL128_DIV) {
                        const auto sum = read_i128_any(s0, s0_dt);
                        const int64_t count = static_cast<int64_t>(read_u64(s1));
                        double result = 0.0;
                        if (count > 0) {
                            result = ins.aux_u8 == 2u
                                ? static_cast<double>(static_cast<int64_t>(sum.lo)) /
                                      (static_cast<double>(count) * tenzza::runtime::semantics::BitsToDouble(ins.imm_u64))
                                : tenzza::agg::DivI128ByU64ScaleToDoubleExact(
                                      sum, static_cast<uint64_t>(count), ins.imm_u64);
                        }
                        write_u64(dst, tenzza::runtime::semantics::DoubleToBits(result));
                        set_valid(dst, count > 0);
                    } else {
                        uint64_t res = 0ULL;
                        bool rv = true;
                        tenzza::expr::EvalArith64(TENZZA_EOP_DECIMAL_DIV, ins.result_type, s0_dt, s1_dt,
                                               ins.aux_u8, ins.imm_i64, read_u64(s0), read_u64(s1),
                                               res, rv, overflow);
                        write_u64(dst, res);
                        set_valid(dst, rv);
                    }
                    break;
                }
                case TENZZA_EOP_DIVIDE:
                case TENZZA_EOP_INT_DIV:
                case TENZZA_EOP_MOD: {
                    if (!get_valid(s0) || !get_valid(s1)) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        uint64_t res = 0ULL;
                        bool rv = true;
                        tenzza::expr::EvalArith64(op, ins.result_type, s0_dt, s1_dt, ins.aux_u8,
                                               ins.imm_i64, read_u64(s0), read_u64(s1), res, rv,
                                               overflow);
                        write_u64(dst, res);
                        set_valid(dst, rv);
                    }
                    break;
                }
                case TENZZA_EOP_NEG:
                case TENZZA_EOP_ABS: {
                    if (ins.result_type == TENZZA_DTYPE_I128) {
                        if (!get_valid(s0)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            set_valid(dst, false);
                        } else {
                            auto a = UnpackI128(read_slot16(s0));
                            tenzza::runtime::semantics::SignedI128 res = a;
                            if (op == TENZZA_EOP_NEG || a.hi < 0LL) {
                                if (!tenzza::runtime::semantics::CheckedNegI128(a, res)) {
                                    overflow = true;
                                    res = tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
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
                            tenzza::expr::EvalUnary64(op, ins.result_type, read_u64(s0), res,
                                                   overflow);
                            write_u64(dst, res);
                            set_valid(dst, true);
                        }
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
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        bool r = false;
                        if (s0_dt == TENZZA_DTYPE_I128) {
                            r = EvalCompareI128(op, UnpackI128(read_slot16(s0)),
                                                UnpackI128(read_slot16(s1)));
                        } else if (s0_dt == TENZZA_DTYPE_VARCHAR) {
                            r = tenzza::expr::EvalCompareStr(op, UnpackStrSlice(read_slot16(s0)),
                                                          UnpackStrSlice(read_slot16(s1)));
                        } else {
                            r = tenzza::expr::EvalCompare64(op, s0_dt, read_u64(s0), read_u64(s1));
                        }
                        write_u64(dst, r ? 1ULL : 0ULL);
                        set_valid(dst, true);
                    }
                    break;
                }
                case TENZZA_EOP_AND: {
                    bool ov = false, oval = false;
                    tenzza::runtime::semantics::SqlAnd(read_u64(s0) != 0ULL, get_valid(s0),
                                           read_u64(s1) != 0ULL, get_valid(s1), ov, oval);
                    write_u64(dst, ov ? 1ULL : 0ULL);
                    set_valid(dst, oval);
                    break;
                }
                case TENZZA_EOP_OR: {
                    bool ov = false, oval = false;
                    tenzza::runtime::semantics::SqlOr(read_u64(s0) != 0ULL, get_valid(s0), read_u64(s1) != 0ULL,
                                          get_valid(s1), ov, oval);
                    write_u64(dst, ov ? 1ULL : 0ULL);
                    set_valid(dst, oval);
                    break;
                }
                case TENZZA_EOP_NOT: {
                    const bool av = get_valid(s0);
                    write_u64(dst, (av && read_u64(s0) == 0ULL) ? 1ULL : 0ULL);
                    set_valid(dst, av);
                    break;
                }
                case TENZZA_EOP_IS_NULL: {
                    write_u64(dst, get_valid(s0) ? 0ULL : 1ULL);
                    set_valid(dst, true);
                    break;
                }
                case TENZZA_EOP_IS_NOT_NULL: {
                    write_u64(dst, get_valid(s0) ? 1ULL : 0ULL);
                    set_valid(dst, true);
                    break;
                }
                case TENZZA_EOP_CAST:
                case TENZZA_EOP_TRY_CAST: {
                    const bool is_try = op == TENZZA_EOP_TRY_CAST;
                    const bool typed = (ins.flags & tenzza::expr::cast::kLogicalCast) != 0u;
                    const bool wide_dst = ins.result_type == TENZZA_DTYPE_I128;
                    tenzza::runtime::semantics::SignedI128 value{};
                    bool valid = get_valid(s0);
                    if (valid) {
                        if (s0_dt == TENZZA_DTYPE_I128 || wide_dst) {
                            const auto input = s0_dt == TENZZA_DTYPE_I128 ? UnpackI128(read_slot16(s0))
                                : tenzza::runtime::semantics::SignedI128{read_u64(s0), 0LL};
                            const auto spec = typed ? tenzza::expr::cast::Decode(ins.imm_u64)
                                                    : tenzza::expr::cast::Spec{};
                            valid = tenzza::expr::cast::ConvertWide(spec, s0_dt, ins.result_type,
                                                               input, value);
                            if (!valid && !is_try) overflow = true;
                        } else if (typed) {
                            const auto r = tenzza::expr::cast::CastLogical64(
                                ins.imm_u64, s0_dt, ins.result_type, read_u64(s0), is_try);
                            value.lo = r.value;
                            valid = r.valid != 0u;
                            if (r.failed) overflow = true;
                        } else if (is_try) {
                            tenzza::expr::EvalTryCast64(s0_dt, ins.result_type, ins.aux_u8,
                                                     read_u64(s0), value.lo, valid);
                        } else {
                            tenzza::expr::EvalCast64(s0_dt, ins.result_type, read_u64(s0),
                                                  value.lo, overflow);
                            valid = !overflow;
                        }
                    }
                    if (wide_dst) write_slot16(dst, valid ? PackI128(value) : TileSlot16{0ULL, 0ULL});
                    else write_u64(dst, valid ? value.lo : 0ULL);
                    set_valid(dst, valid);
                    break;
                }
                case TENZZA_EOP_CASE_WHEN: {
                    const bool take_then = get_valid(s0) && (read_u64(s0) != 0ULL);
                    chosen = take_then ? s1 : s2;
                    if (tenzza::expr::IsWide16DType(ins.result_type)) {
                        write_slot16(dst, read_slot16(chosen));
                    } else {
                        write_u64(dst, read_u64(chosen));
                    }
                    set_valid(dst, get_valid(chosen));
                    break;
                }
                case TENZZA_EOP_COALESCE: {
                    chosen = get_valid(s0) ? s0 : s1;
                    if (tenzza::expr::IsWide16DType(ins.result_type)) {
                        write_slot16(dst, read_slot16(chosen));
                    } else {
                        write_u64(dst, read_u64(chosen));
                    }
                    set_valid(dst, get_valid(chosen));
                    break;
                }
                case TENZZA_EOP_NULLIF: {
                    if (!get_valid(s0)) {
                        if (tenzza::expr::IsWide16DType(ins.result_type)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        } else {
                            write_u64(dst, 0ULL);
                        }
                        set_valid(dst, false);
                    } else {
                        bool eq = false;
                        if (get_valid(s1)) {
                            if (ins.result_type == TENZZA_DTYPE_I128) {
                                eq = EvalCompareI128(TENZZA_EOP_EQUAL, UnpackI128(read_slot16(s0)),
                                                     UnpackI128(read_slot16(s1)));
                            } else if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                                eq = tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL,
                                                               UnpackStrSlice(read_slot16(s0)),
                                                               UnpackStrSlice(read_slot16(s1)));
                            } else {
                                eq = tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, ins.result_type,
                                                              read_u64(s0), read_u64(s1));
                            }
                        }
                        if (eq) {
                            if (tenzza::expr::IsWide16DType(ins.result_type)) {
                                write_slot16(dst, TileSlot16{0ULL, 0ULL});
                            } else {
                                write_u64(dst, 0ULL);
                            }
                            set_valid(dst, false);
                        } else {
                            if (tenzza::expr::IsWide16DType(ins.result_type)) {
                                write_slot16(dst, read_slot16(s0));
                            } else {
                                write_u64(dst, read_u64(s0));
                            }
                            set_valid(dst, true);
                        }
                    }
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
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        uint64_t res = 0ULL;
                        bool tv = true;
                        tenzza::expr::EvalTemporal64(op, s0_dt, ins.result_type, read_u64(s0), res,
                                                  &tv);
                        write_u64(dst, res);
                        set_valid(dst, tv);
                    }
                    break;
                }
                case TENZZA_EOP_STRING_PRED_REF: {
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
                case TENZZA_EOP_STRING_SLICE_LIT: {
                    if ((ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u) {
                        write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        set_valid(dst, false);
                    } else {
                        const TenzzaExprStringLit &lit = s_prog.string_lits[s0];
                        write_slot16(dst, PackStrSlice(tenzza::expr::ExprStrSlice{
                                              global_str_pool + lit.offset, lit.length, s0}));
                        set_valid(dst, true);
                    }
                    break;
                }
                case TENZZA_EOP_STRING_SUBSTR: {
                    const uint8_t mode = s_meta.substr_mode[pc];
                    const bool use_reg_start = (mode & tenzza::expr::kSubstrModeRegStart) != 0u;
                    const bool use_reg_len = (mode & tenzza::expr::kSubstrModeRegLen) != 0u;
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
                        const bool is_utf8 = (ins.flags & tenzza::expr::kInstrFlagUtf8) != 0u;
                        const auto sliced = tenzza::expr::EvalSubstringSlice(
                            UnpackStrSlice(read_slot16(s0)), start_1idx, req_len, to_end, is_utf8);
                        write_slot16(dst, PackStrSlice(sliced));
                        set_valid(dst, true);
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
                        if (ins.result_type == TENZZA_DTYPE_I128) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        } else {
                            write_u64(dst, 0ULL);
                        }
                        set_valid(dst, false);
                    } else if (op == TENZZA_EOP_ROUND && ins.result_type == TENZZA_DTYPE_I128) {
                        const tenzza::runtime::semantics::SignedI128 b128 =
                            (has_reg_b && s1_dt == TENZZA_DTYPE_I128)
                                ? UnpackI128(read_slot16(s1))
                                : tenzza::runtime::semantics::SignedI128{0ULL, 0LL};
                        const uint64_t b64 =
                            (has_reg_b && s1_dt != TENZZA_DTYPE_I128) ? read_u64(s1) : 0ULL;
                        tenzza::runtime::semantics::SignedI128 res{0ULL, 0LL};
                        EvalTileRoundI128(s1_dt, UnpackI128(read_slot16(s0)), b128, b64,
                                          ins.imm_i64, has_reg_b, res);
                        write_slot16(dst, PackI128(res));
                        set_valid(dst, true);
                    } else {
                        uint64_t res = 0ULL;
                        bool ov = false;
                        uint64_t b_val = 0ULL;
                        if (has_reg_b) {
                            if (s1_dt == TENZZA_DTYPE_I128) {
                                const auto b128 = UnpackI128(read_slot16(s1));
                                b_val = static_cast<uint64_t>(
                                    (b128.hi > 0LL || (b128.hi == 0LL && b128.lo > 400ULL))
                                        ? 400LL
                                        : ((b128.hi < -1LL ||
                                            (b128.hi == -1LL &&
                                             b128.lo < static_cast<uint64_t>(-400LL)))
                                               ? -400LL
                                               : static_cast<int64_t>(b128.lo)));
                            } else {
                                b_val = read_u64(s1);
                            }
                        }
                        const uint8_t eff_s1_dt =
                            (has_reg_b && s1_dt == TENZZA_DTYPE_I128)
                                ? static_cast<uint8_t>(TENZZA_DTYPE_I64)
                                : s1_dt;
                        EvalTileMathOp64(op, ins.result_type, s0_dt, eff_s1_dt, read_u64(s0),
                                         b_val, ins.imm_i64, has_reg_b, res, ov);
                        if (ov) overflow = true;
                        write_u64(dst, res);
                        set_valid(dst, !ov);
                    }
                    break;
                }
                case TENZZA_EOP_GREATEST:
                case TENZZA_EOP_LEAST: {
                    const bool v0 = get_valid(s0);
                    const bool v1 = get_valid(s1);
                    if (!v0 && !v1) {
                        if (tenzza::expr::IsWide16DType(ins.result_type)) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        } else {
                            write_u64(dst, 0ULL);
                        }
                        set_valid(dst, false);
                    } else if (v0 && !v1) {
                        if (tenzza::expr::IsWide16DType(ins.result_type)) {
                            write_slot16(dst, read_slot16(s0));
                        } else {
                            write_u64(dst, read_u64(s0));
                        }
                        set_valid(dst, true);
                    } else if (!v0 && v1) {
                        if (tenzza::expr::IsWide16DType(ins.result_type)) {
                            write_slot16(dst, read_slot16(s1));
                        } else {
                            write_u64(dst, read_u64(s1));
                        }
                        set_valid(dst, true);
                    } else {
                        const uint8_t cmp_op = (op == TENZZA_EOP_GREATEST) ? TENZZA_EOP_GREATER_THAN
                                                                         : TENZZA_EOP_LESS_THAN;
                        bool take_s1 = false;
                        if (ins.result_type == TENZZA_DTYPE_I128) {
                            take_s1 = EvalCompareI128(cmp_op, UnpackI128(read_slot16(s1)),
                                                      UnpackI128(read_slot16(s0)));
                            write_slot16(dst, read_slot16(take_s1 ? s1 : s0));
                        } else if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                            take_s1 = tenzza::expr::EvalCompareStr(
                                cmp_op, UnpackStrSlice(read_slot16(s1)),
                                UnpackStrSlice(read_slot16(s0)));
                            write_slot16(dst, read_slot16(take_s1 ? s1 : s0));
                        } else {
                            const uint64_t a0 = read_u64(s0);
                            const uint64_t a1 = read_u64(s1);
                            take_s1 = tenzza::expr::EvalCompare64(cmp_op, ins.result_type, a1, a0);
                            write_u64(dst, take_s1 ? a1 : a0);
                        }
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
                        if (ins.result_type == TENZZA_DTYPE_I128) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        } else {
                            write_u64(dst, 0ULL);
                        }
                        set_valid(dst, false);
                    } else if (ins.result_type == TENZZA_DTYPE_I128) {
                        tenzza::runtime::semantics::SignedI128 res{0ULL, 0LL};
                        bool ov = false;
                        EvalTileBitwiseI128(op, UnpackI128(read_slot16(s0)),
                                            UnpackI128(read_slot16(s1)), res, ov);
                        if (ov) overflow = true;
                        write_slot16(dst, ov ? TileSlot16{0ULL, 0ULL} : PackI128(res));
                        set_valid(dst, !ov);
                    } else {
                        uint64_t res = 0ULL;
                        bool ov = false;
                        tenzza::expr::EvalBitwiseOp64(op, ins.result_type, read_u64(s0), read_u64(s1),
                                                   res, ov);
                        if (ov) overflow = true;
                        write_u64(dst, res);
                        set_valid(dst, !ov);
                    }
                    break;
                }
                case TENZZA_EOP_BIT_NOT: {
                    if (!get_valid(s0)) {
                        if (ins.result_type == TENZZA_DTYPE_I128) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        } else {
                            write_u64(dst, 0ULL);
                        }
                        set_valid(dst, false);
                    } else if (ins.result_type == TENZZA_DTYPE_I128) {
                        tenzza::runtime::semantics::SignedI128 res{0ULL, 0LL};
                        bool ov = false;
                        EvalTileBitwiseI128(op, UnpackI128(read_slot16(s0)),
                                            tenzza::runtime::semantics::SignedI128{0ULL, 0LL}, res,
                                            ov);
                        write_slot16(dst, PackI128(res));
                        set_valid(dst, true);
                    } else {
                        uint64_t res = 0ULL;
                        bool ov = false;
                        tenzza::expr::EvalBitwiseOp64(op, ins.result_type, read_u64(s0), 0ULL, res,
                                                   ov);
                        write_u64(dst, res);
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
                        if (s0_dt == TENZZA_DTYPE_I128) {
                            is_eq = EvalCompareI128(TENZZA_EOP_EQUAL, UnpackI128(read_slot16(s0)),
                                                    UnpackI128(read_slot16(s1)));
                        } else if (s0_dt == TENZZA_DTYPE_VARCHAR) {
                            is_eq = tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL,
                                                              UnpackStrSlice(read_slot16(s0)),
                                                              UnpackStrSlice(read_slot16(s1)));
                        } else {
                            is_eq = tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, s0_dt, read_u64(s0),
                                                             read_u64(s1));
                        }
                    }
                    const bool res = (op == TENZZA_EOP_IS_DISTINCT_FROM) ? !is_eq : is_eq;
                    write_u64(dst, res ? 1ULL : 0ULL);
                    set_valid(dst, true);
                    break;
                }
                case TENZZA_EOP_IS_TRUE:
                case TENZZA_EOP_IS_FALSE:
                case TENZZA_EOP_IS_NOT_TRUE:
                case TENZZA_EOP_IS_NOT_FALSE: {
                    write_u64(dst, tenzza::expr::EvalIsBoolTest(op, read_u64(s0), get_valid(s0)));
                    set_valid(dst, true);
                    break;
                }
                case TENZZA_EOP_EPOCH_MS: {
                    if (!get_valid(s0)) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        uint64_t res = 0ULL;
                        bool ov = false;
                        EvalTileExtendedOp64(op, ins.result_type, s0_dt, 0u, 0u, ins.aux_u8,
                                             ins.imm_i64, ins.imm_u64, read_u64(s0), 0ULL, 0ULL,
                                             false, res, ov);
                        if (ov) overflow = true;
                        write_u64(dst, res);
                        set_valid(dst, !ov);
                    }
                    break;
                }
                case TENZZA_EOP_MAKE_DATE: {
                    if (!get_valid(s0) || !get_valid(s1) || !get_valid(s2)) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        uint64_t res = 0ULL;
                        bool ov = false;
                        EvalTileExtendedOp64(op, ins.result_type, s0_dt, s1_dt, s2_dt, ins.aux_u8,
                                             ins.imm_i64, ins.imm_u64, read_u64(s0), read_u64(s1),
                                             read_u64(s2), true, res, ov);
                        if (ov) overflow = true;
                        write_u64(dst, res);
                        set_valid(dst, !ov);
                    }
                    break;
                }
                case TENZZA_EOP_ADD_MONTHS_INTERVAL: {
                    const bool has_reg_b = (s1 != tenzza::expr::kExprUnusedReg);
                    if (!get_valid(s0) || (has_reg_b && !get_valid(s1))) {
                        write_u64(dst, 0ULL);
                        set_valid(dst, false);
                    } else {
                        uint64_t res = 0ULL;
                        bool ov = false;
                        EvalTileExtendedOp64(op, ins.result_type, s0_dt, s1_dt, 0u, ins.aux_u8,
                                             ins.imm_i64, ins.imm_u64, read_u64(s0),
                                             has_reg_b ? read_u64(s1) : 0ULL, 0ULL, has_reg_b, res,
                                             ov);
                        if (ov) overflow = true;
                        write_u64(dst, res);
                        set_valid(dst, !ov);
                    }
                    break;
                }
                case TENZZA_EOP_DECIMAL_ROUND:
                case TENZZA_EOP_DECIMAL_TRUNC: {
                    const bool has_reg_b = (s1 != tenzza::expr::kExprUnusedReg);
                    if (!get_valid(s0) || (has_reg_b && !get_valid(s1))) {
                        if (ins.result_type == TENZZA_DTYPE_I128) {
                            write_slot16(dst, TileSlot16{0ULL, 0ULL});
                        } else {
                            write_u64(dst, 0ULL);
                        }
                        set_valid(dst, false);
                    } else if (ins.result_type == TENZZA_DTYPE_I128) {
                        tenzza::runtime::semantics::SignedI128 res{0ULL, 0LL};
                        bool ov = false;
                        EvalTileDecimalRoundTruncI128(op, s1_dt, ins.aux_u8, ins.imm_i64,
                                                      ins.imm_u64, UnpackI128(read_slot16(s0)),
                                                      has_reg_b ? read_u64(s1) : 0ULL, has_reg_b,
                                                      res, ov);
                        if (ov) overflow = true;
                        write_slot16(dst, ov ? TileSlot16{0ULL, 0ULL} : PackI128(res));
                        set_valid(dst, !ov);
                    } else {
                        uint64_t res = 0ULL;
                        bool ov = false;
                        EvalTileExtendedOp64(op, ins.result_type, s0_dt, s1_dt, 0u, ins.aux_u8,
                                             ins.imm_i64, ins.imm_u64, read_u64(s0),
                                             has_reg_b ? read_u64(s1) : 0ULL, 0ULL, has_reg_b, res,
                                             ov);
                        if (ov) overflow = true;
                        write_u64(dst, res);
                        set_valid(dst, !ov);
                    }
                    break;
                }
                default:
                    break;
                }
                if (overflow || pending != 0ULL) {
                    const uint32_t limit = (s_prog.flags >> try_evaluation::kExprErrorLimitShift) &
                                           try_evaluation::kExprErrorLimitMask;
                    const bool report = overflow && (limit == 0u || pc < limit);
                    pending = tenzza::expr::PropagateRowError(pending, report, op, dst, s0, s1, s2,
                                                           chosen, s_meta.substr_mode[pc]);
                    overflow = false;
                }
            }

            const uint8_t out_r = s_prog.output_reg;
            overflow = ((pending >> out_r) & 1ULL) != 0ULL;
            if (overflow) local_overflow = 1u;
            const bool out_valid = get_valid(out_r) && !overflow;
            if (out_valid) valid_flag = 1u;
            else if (!overflow) local_null = 1u;

            if (pass_mode == 1u) {
                uint32_t out_len = 0u;
                if (out_valid) {
                    const auto sl = UnpackStrSlice(read_slot16(out_r));
                    out_len = sl.len;
                    thread_bytes += static_cast<uint64_t>(out_len);
                } else {
                    write_slot16(out_r, TileSlot16{0ULL, 0ULL});
                }
                d_all_lens[row] = out_len;
                if (dst_lengths != nullptr) dst_lengths[row] = out_len;
            } else if (pass_mode == 2u) {
                if (out_valid) {
                    const auto sl = UnpackStrSlice(read_slot16(out_r));
                    if (sl.len > 0u && sl.ptr != nullptr && dst_data != nullptr) {
                        uint8_t *dp = static_cast<uint8_t *>(dst_data) + dst_offsets[row];
                        const uint8_t *sp = sl.ptr;
                        for (uint32_t k = 0u; k < sl.len; ++k) dp[k] = sp[k];
                    }
                }
            } else if (s_prog.output_dtype == TENZZA_DTYPE_I128) {
                auto *out_i128 = static_cast<TenzzaI128 *>(dst_data);
                if (out_valid) {
                    const auto v = UnpackI128(read_slot16(out_r));
                    out_i128[row] = TenzzaI128{v.lo, v.hi};
                } else {
                    out_i128[row] = TenzzaI128{0ULL, 0LL};
                }
            } else {
                const uint64_t out_val = out_valid ? read_u64(out_r) : 0ULL;
                tenzza::expr::StoreScalar64ToCol(dst_data, s_prog.output_dtype, row, out_val);
            }
        }

        if (pass_mode != 2u) {
            PackTileBlockValidBits(s_valid, valid_flag, block_row, total_rows, dst_valid);
        }
    }

    if (pass_mode == 1u) {
        s_bytes[tid] = thread_bytes;
        __syncthreads();
        for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
            __syncthreads();
        }
        if (tid == 0u && s_bytes[0] > 0ULL) {
            atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
        }
    }
    if (pass_mode != 2u) {
        if (local_overflow != 0u) RecordDeviceOverflow(&d_flags[0]);
        if (local_null != 0u) atomicOr(&d_flags[1], 1u);
        if constexpr (HasCompInputs) {
            if (local_comp_fb) atomicOr(&d_flags[2], 1u);
        }
    }
}

struct MicroTileStageHeader {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
    TileBankPlan plan;
};

// Computes largest multiple-of-256 micro-tile row capacity <= 65536 whose L2 register banks fit
// strictly < 4 MiB VRAM.
int32_t ComputeMicroTileWorkspace(const TileBankPlan &plan, uint32_t num_inputs, uint64_t row_count,
                                  uint32_t &tile_cap_out, size_t &base_dev_bytes_out) {
    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::ExprDeviceCol);
    const size_t fixed_dev = AlignUp(sizeof(TenzzaExprProgramDesc)) +
                             AlignUp(sizeof(tenzza::expr::ExprProgramMeta)) +
                             AlignUp(sizeof(TileBankPlan)) + AlignUp(inputs_bytes) +
                             kScratchAlign * 2u;

    const size_t per_row_bytes = static_cast<size_t>(plan.num_slots_8) * sizeof(uint64_t) +
                                 static_cast<size_t>(plan.num_slots_16) * sizeof(TileSlot16);

    const size_t bank_budget = (kMaxWorkspaceBytes > fixed_dev + kScratchAlign)
                                   ? (kMaxWorkspaceBytes - fixed_dev - kScratchAlign)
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
        const size_t bank8_dev = (plan.num_slots_8 > 0u)
                                     ? AlignUp(static_cast<size_t>(plan.num_slots_8) *
                                               static_cast<size_t>(max_rows) * sizeof(uint64_t))
                                     : 0u;
        const size_t bank16_dev = (plan.num_slots_16 > 0u)
                                      ? AlignUp(static_cast<size_t>(plan.num_slots_16) *
                                                static_cast<size_t>(max_rows) * sizeof(TileSlot16))
                                      : 0u;
        const size_t total_dev = fixed_dev + bank8_dev + bank16_dev;
        if (total_dev < kMaxWorkspaceBytes || max_rows <= kBlockThreads) {
            if (total_dev >= kMaxWorkspaceBytes) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
            tile_cap_out = max_rows;
            base_dev_bytes_out = total_dev;
            return TENZZA_EXPR_OK;
        }
        max_rows -= kBlockThreads;
    }
}

int32_t DispatchMicroTileImpl(const TenzzaExprProgramDesc *prog,
                              const tenzza::expr::ExprProgramMeta &meta,
                              const TenzzaColumnView *inputs, uint32_t num_inputs,
                              const uint8_t *d_string_preds, uint64_t row_count,
                              TenzzaColumnView *dst_out, int32_t device_id, bool allow_comp,
                              bool &comp_fallback_out) {
    comp_fallback_out = false;
    TileBankPlan plan{};
    BuildTileBankPlan(*prog, meta, plan);

    const bool produces_varchar = (meta.produces_varchar != 0u);
    const bool use_small_regs = (plan.num_slots_8 <= 8u && plan.num_slots_16 <= 2u);
    const bool use_local_regs = (plan.num_slots_8 <= 16u && plan.num_slots_16 <= 8u);

    const uint32_t comp_n = (allow_comp && num_inputs > 0u)
                                ? std::min<uint32_t>(num_inputs, tenzza::expr::kCompFixedMaxInputs)
                                : 0u;
    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tenzza::expr::ExprDeviceCol);
    const size_t comp_bytes =
        static_cast<size_t>(comp_n) * sizeof(tenzza::expr::CompressedFixedColDev);
    const size_t fixed_dev = AlignUp(sizeof(TenzzaExprProgramDesc)) +
                             AlignUp(sizeof(tenzza::expr::ExprProgramMeta)) +
                             AlignUp(sizeof(TileBankPlan)) + AlignUp(inputs_bytes) +
                             AlignUp(comp_bytes) + kScratchAlign * 2u;

    uint32_t grid = GridBlocksFor(row_count);
    uint32_t bank_stride_threads = 0u;
    size_t base_dev = fixed_dev;
    if (!use_local_regs) {
        uint32_t tile_cap = 0u;
        const int32_t ws_rc =
            ComputeMicroTileWorkspace(plan, num_inputs, row_count, tile_cap, base_dev);
        if (ws_rc != TENZZA_EXPR_OK) return ws_rc;
        const auto prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint32_t sm_cap_blocks = std::max<uint32_t>(1u, prof.multiprocessor_count * 4u);
        const uint32_t ws_cap_blocks = std::max<uint32_t>(1u, tile_cap / kBlockThreads);
        grid = std::min<uint32_t>(grid, std::min<uint32_t>(sm_cap_blocks, ws_cap_blocks));
        bank_stride_threads = grid * kBlockThreads;
        const size_t bank8_dev = (plan.num_slots_8 > 0u)
                                     ? AlignUp(static_cast<size_t>(plan.num_slots_8) *
                                               static_cast<size_t>(bank_stride_threads) *
                                               sizeof(uint64_t))
                                     : 0u;
        const size_t bank16_dev = (plan.num_slots_16 > 0u)
                                      ? AlignUp(static_cast<size_t>(plan.num_slots_16) *
                                                static_cast<size_t>(bank_stride_threads) *
                                                sizeof(TileSlot16))
                                      : 0u;
        base_dev = fixed_dev + bank8_dev + bank16_dev;
    }

    size_t scan_count = 0u;
    size_t scan_temp_alloc = 0u;
    size_t need_dev = base_dev;
    if (produces_varchar) {
        if (row_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        scan_count = static_cast<size_t>(row_count) + 1u;
        size_t len_bytes = 0u;
        if (MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        size_t scan_temp = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        scan_temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);
        if (AddOverflow(need_dev, AlignUp(len_bytes), &need_dev) ||
            AddOverflow(need_dev, scan_temp_alloc, &need_dev)) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
    }

    const size_t need_host = AlignUp(sizeof(MicroTileStageHeader), 64u) +
                             AlignUp(inputs_bytes, 64u) + AlignUp(comp_bytes, 64u) + 64u;

    std::vector<std::shared_ptr<void>> pins;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_prog = ba.Alloc<TenzzaExprProgramDesc>(1u);
    auto *d_meta = ba.Alloc<tenzza::expr::ExprProgramMeta>(1u);
    auto *d_plan = ba.Alloc<TileBankPlan>(1u);
    tenzza::expr::ExprDeviceCol *d_in =
        (num_inputs > 0u) ? ba.Alloc<tenzza::expr::ExprDeviceCol>(num_inputs) : nullptr;
    tenzza::expr::CompressedFixedColDev *d_comp =
        (comp_n > 0u) ? ba.Alloc<tenzza::expr::CompressedFixedColDev>(comp_n) : nullptr;
    uint32_t *d_flags = ba.Alloc<uint32_t>(3u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint64_t *d_bank8 =
        (!use_local_regs && plan.num_slots_8 > 0u)
            ? ba.Alloc<uint64_t>(static_cast<size_t>(plan.num_slots_8) * bank_stride_threads)
            : nullptr;
    TileSlot16 *d_bank16 =
        (!use_local_regs && plan.num_slots_16 > 0u)
            ? ba.Alloc<TileSlot16>(static_cast<size_t>(plan.num_slots_16) * bank_stride_threads)
            : nullptr;
    uint32_t *d_all_lens = produces_varchar ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    void *d_scan_temp = produces_varchar ? ba.AllocBytes(scan_temp_alloc) : nullptr;

    if (!d_prog || !d_meta || !d_plan || !d_flags || !d_total_bytes ||
        (num_inputs > 0u && !d_in) || (comp_n > 0u && !d_comp) ||
        (!use_local_regs && plan.num_slots_8 > 0u && !d_bank8) ||
        (!use_local_regs && plan.num_slots_16 > 0u && !d_bank16) ||
        (produces_varchar && (!d_all_lens || !d_scan_temp))) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }

    auto *h_hdr = reinterpret_cast<MicroTileStageHeader *>(sc.h_meta());
    std::memcpy(&h_hdr->prog, prog, sizeof(TenzzaExprProgramDesc));
    std::memcpy(&h_hdr->meta, &meta, sizeof(tenzza::expr::ExprProgramMeta));
    std::memcpy(&h_hdr->plan, &plan, sizeof(TileBankPlan));

    if (HipFail(hipMemcpyAsync(d_prog, &h_hdr->prog, sizeof(TenzzaExprProgramDesc),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_meta, &h_hdr->meta, sizeof(tenzza::expr::ExprProgramMeta),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_plan, &h_hdr->plan, sizeof(TileBankPlan), hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    bool any_comp = false;
    const size_t in_off = AlignUp(sizeof(MicroTileStageHeader), 64u);
    const size_t comp_off = in_off + AlignUp(inputs_bytes, 64u);
    if (num_inputs > 0u) {
        auto *h_in = reinterpret_cast<tenzza::expr::ExprDeviceCol *>(sc.h_meta() + in_off);
        auto *h_comp = (comp_n > 0u)
                           ? reinterpret_cast<tenzza::expr::CompressedFixedColDev *>(sc.h_meta() + comp_off)
                           : nullptr;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            h_in[i] = tenzza::expr::ExprDeviceCol{};
            if (i < comp_n) {
                h_comp[i] = tenzza::expr::CompressedFixedColDev{};
                if (inputs[i].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
                    inputs[i].d_indexed_row_ids == nullptr &&
                    inputs[i].dtype != TENZZA_DTYPE_VARCHAR && inputs[i].dtype != TENZZA_DTYPE_I128) {
                    bool used_comp = false;
                    const int32_t crc = tenzza::expr::ResolveCompressedOrFlatCol(
                        inputs[i], row_count, device_id, pins, h_comp[i], used_comp);
                    if (crc != TENZZA_EXPR_OK) return crc;
                    if (used_comp) {
                        any_comp = true;
                        continue;
                    }
                    h_in[i].dtype = h_comp[i].dtype;
                    h_in[i].has_nulls = h_comp[i].has_nulls;
                    h_in[i].fixed_width = h_comp[i].fixed_width;
                    h_in[i].valid_is_u8 = h_comp[i].valid_is_u8;
                    h_in[i].data = h_comp[i].data;
                    h_in[i].valid_bits = h_comp[i].valid_bits;
                    h_in[i].valid_u8 = h_comp[i].valid_u8;
                    h_comp[i].is_compressed = 0u;
                    continue;
                }
            }
            const int32_t rrc =
                tenzza::expr::ResolveDeviceCol(inputs[i], row_count, device_id, pins, h_in[i]);
            if (rrc != TENZZA_EXPR_OK) return rrc;
        }
        if (HipFail(hipMemcpyAsync(d_in, h_in, inputs_bytes, hipMemcpyHostToDevice, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (any_comp &&
            HipFail(hipMemcpyAsync(d_comp, h_comp, comp_bytes, hipMemcpyHostToDevice, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
    }

    struct TileHostStatus {
        uint32_t overflow;
        uint32_t any_null;
        uint32_t comp_fallback;
        uint32_t _pad;
        unsigned long long total_bytes;
    };
    const size_t status_off = comp_off + AlignUp(comp_bytes, 64u);
    auto *h_status = reinterpret_cast<TileHostStatus *>(sc.h_meta() + status_off);

    auto launch_single = [&](uint8_t pass_mode, void *out_data_p, const uint32_t *out_off_p,
                             uint32_t *all_lens_p, uint32_t *out_len_p, uint64_t *out_val_p,
                             uint32_t *flags_p, unsigned long long *total_b_p) {
        if (any_comp) {
            if (use_small_regs) {
                EvalMicroTileKernel<0u, true><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_plan, d_in, d_comp, num_inputs, d_string_preds, row_count, 0u,
                    pass_mode, nullptr, nullptr, out_data_p, out_off_p, all_lens_p, out_len_p,
                    out_val_p, flags_p, total_b_p);
            } else if (use_local_regs) {
                EvalMicroTileKernel<1u, true><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_plan, d_in, d_comp, num_inputs, d_string_preds, row_count, 0u,
                    pass_mode, nullptr, nullptr, out_data_p, out_off_p, all_lens_p, out_len_p,
                    out_val_p, flags_p, total_b_p);
            } else {
                EvalMicroTileKernel<2u, true><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_plan, d_in, d_comp, num_inputs, d_string_preds, row_count,
                    bank_stride_threads, pass_mode, d_bank8, d_bank16, out_data_p, out_off_p,
                    all_lens_p, out_len_p, out_val_p, flags_p, total_b_p);
            }
        } else {
            if (use_small_regs) {
                EvalMicroTileKernel<0u, false><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_plan, d_in, nullptr, num_inputs, d_string_preds, row_count, 0u,
                    pass_mode, nullptr, nullptr, out_data_p, out_off_p, all_lens_p, out_len_p,
                    out_val_p, flags_p, total_b_p);
            } else if (use_local_regs) {
                EvalMicroTileKernel<1u, false><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_plan, d_in, nullptr, num_inputs, d_string_preds, row_count, 0u,
                    pass_mode, nullptr, nullptr, out_data_p, out_off_p, all_lens_p, out_len_p,
                    out_val_p, flags_p, total_b_p);
            } else {
                EvalMicroTileKernel<2u, false><<<grid, kBlockThreads, 0, stream>>>(
                    d_prog, d_meta, d_plan, d_in, nullptr, num_inputs, d_string_preds, row_count,
                    bank_stride_threads, pass_mode, d_bank8, d_bank16, out_data_p, out_off_p,
                    all_lens_p, out_len_p, out_val_p, flags_p, total_b_p);
            }
        }
    };

    if (produces_varchar) {
        if (HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)) ||
            HipFail(hipMemsetAsync(d_all_lens + row_count, 0, sizeof(uint32_t), stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        launch_single(/*pass_mode=*/1u, nullptr, nullptr, d_all_lens, dst_out->d_lens,
                      dst_out->d_valid_bits, d_flags, d_total_bytes);
        if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

        if (HipFail(hipMemcpyAsync(&h_status->overflow, d_flags, sizeof(uint32_t) * 3u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_status->total_bytes, d_total_bytes,
                                   sizeof(unsigned long long), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }
        if (any_comp && h_status->comp_fallback != 0u) {
            comp_fallback_out = true;
            return TENZZA_EXPR_OK;
        }
        if (h_status->overflow != 0u) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;

        const uint64_t total_bytes = static_cast<uint64_t>(h_status->total_bytes);
        if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        if (total_bytes > 0ULL && !dst_out->d_data) return TENZZA_EXPR_ERR_INVALID_ARG;

        size_t exec_temp = scan_temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_temp, exec_temp, d_all_lens,
                                                dst_out->d_offs, scan_count, stream))) {
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        if (total_bytes > 0ULL) {
            launch_single(/*pass_mode=*/2u, dst_out->d_data, dst_out->d_offs, nullptr, nullptr,
                          nullptr, nullptr, nullptr);
            if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        }

        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        dst_out->row_count = row_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = (h_status->any_null != 0u) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }

    launch_single(/*pass_mode=*/0u, dst_out->d_data, nullptr, nullptr, dst_out->d_lens,
                  dst_out->d_valid_bits, d_flags, nullptr);
    if (HipFail(hipGetLastError())) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;

    if (HipFail(hipMemcpyAsync(&h_status->overflow, d_flags, sizeof(uint32_t) * 3u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (any_comp && h_status->comp_fallback != 0u) {
        comp_fallback_out = true;
        return TENZZA_EXPR_OK;
    }
    // Only a completed fixed-width pass has a full output bitmap. The kernel
    // clears validity for errors reaching the result register, including CASE
    // and COALESCE selection. All other failures retain their original status.
    const bool try_rows = (prog->flags & try_evaluation::kExprNullOnError) && dst_out->d_valid_bits;
    if (h_status->overflow && !try_rows) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    dst_out->row_count = row_count;
    dst_out->has_nulls = (h_status->any_null || h_status->overflow) ? 1u : 0u;
    return TENZZA_EXPR_OK;
}

int32_t DispatchMicroTile(const TenzzaExprProgramDesc *prog, const tenzza::expr::ExprProgramMeta &meta,
                          const TenzzaColumnView *inputs, uint32_t num_inputs,
                          const uint8_t *d_string_preds, uint64_t row_count,
                          TenzzaColumnView *dst_out, int32_t device_id) {
    bool comp_fallback = false;
    const int32_t rc = DispatchMicroTileImpl(prog, meta, inputs, num_inputs, d_string_preds,
                                             row_count, dst_out, device_id, /*allow_comp=*/true,
                                             comp_fallback);
    if (rc == TENZZA_EXPR_OK && comp_fallback) {
        bool unused_fb = false;
        return DispatchMicroTileImpl(prog, meta, inputs, num_inputs, d_string_preds, row_count,
                                     dst_out, device_id, /*allow_comp=*/false, unused_fb);
    }
    return rc;
}
} // namespace
} // namespace tenzza::expr::microtile

extern "C" int32_t tenzza_expr_eval_microtile(const TenzzaExprProgramDesc *program,
                                               const TenzzaColumnView *inputs, uint32_t num_inputs,
                                               const uint8_t *d_string_preds_or_null,
                                               uint32_t num_string_preds,
                                               TenzzaColumnView *dst_out, int32_t device_id) {
    tenzza::expr::TransientDictInputGuard tdict_guard(device_id);
    const TenzzaColumnView *eff_inputs = inputs;
    const int32_t trc = tdict_guard.Prepare(inputs, num_inputs, eff_inputs);
    if (trc != TENZZA_EXPR_OK) return trc;

    tenzza::expr::ExprProgramMeta meta{};
    uint64_t row_count = 0ULL;
    const int32_t val_rc = tenzza::expr::ValidateAndAnalyzeProgram(
        program, eff_inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out,
        tenzza::expr::kExprE4MaxRegs, /*allow_int128=*/true, meta, row_count);
    if (val_rc != TENZZA_EXPR_OK) return val_rc;

    const int32_t dev_rc = tenzza::expr::microtile::ValidateDevice(device_id);
    if (dev_rc != TENZZA_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        if (meta.produces_varchar != 0u) {
            dst_out->byte_count = 0ULL;
            if (dst_out->d_offs != nullptr) {
                if (tenzza::expr::microtile::HipFail(hipMemset(dst_out->d_offs, 0, sizeof(uint32_t)))) {
                    return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
                }
            }
        }
        return TENZZA_EXPR_OK;
    }

    return tenzza::expr::microtile::DispatchMicroTile(program, meta, eff_inputs, num_inputs,
                                                  d_string_preds_or_null, row_count, dst_out,
                                                  device_id);
}
