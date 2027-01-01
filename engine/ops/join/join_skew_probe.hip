// SPDX-License-Identifier: Apache-2.0
// Pure native GPU Specialized Hash/Range/NLJ Join Probe & Warp-Coop Skew Engine (J4, J5, J6).
// Exports ONLY:
//   - tenzza_join_spec_eval
// Key comparison convention: probe_col <cmp_op> build_col (probe = logical left, build = logical right).
// Residual ExprProgram convention: inputs[0..B-1] = build columns, inputs[B..B+P-1] = probe columns.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe) via ScratchArenaPool & prim_compat.

#include "expr/expr_bytecode_vm.hpp"
#include "tenzza_join_api.h"
#include "ops/join/join_core_common.hpp"
#include "ops/join/join_key_codec.hpp"
#include "ops/join/join_semi_dedup_hashset.hpp"
#include "ops/join/join_skew_expand.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::join::spec {

using tenzza::join::codec::JoinHashSlot16;
using tenzza::join::codec::JoinKeyColumnDevice;
constexpr uint32_t kMaxCombinedExprCols = 32u;

struct ResidualBundleDev {
    TenzzaExprProgramDesc prog;
    tenzza::expr::ExprProgramMeta meta;
    tenzza::join::core::MultiTableColDev cols[kMaxCombinedExprCols];
    uint32_t num_build_cols;
    uint32_t num_total_cols;
    uint8_t active;
    uint8_t _pad[7];
};

struct JoinKeysBundleDev {
    JoinKeyColumnDevice equi_build[TENZZA_JOIN_MAX_KEYS];
    JoinKeyColumnDevice equi_probe[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_equi;
    uint32_t equi_ndf_mask;

    JoinKeyColumnDevice non_equi_build[TENZZA_JOIN_MAX_KEYS];
    JoinKeyColumnDevice non_equi_probe[TENZZA_JOIN_MAX_KEYS];
    uint8_t non_equi_ops[TENZZA_JOIN_MAX_KEYS];
    uint8_t non_equi_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_non_equi;

    JoinKeyColumnDevice all_build[TENZZA_JOIN_MAX_KEYS];
    JoinKeyColumnDevice all_probe[TENZZA_JOIN_MAX_KEYS];
    uint8_t all_ops[TENZZA_JOIN_MAX_KEYS];
    uint8_t all_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_all;
};

struct TwoPassHostMeta {
    uint32_t flags[5]; // [0]=max_chain, [1]=multi_match, [2]=ovf, [3]=aux0, [4]=aux1
    unsigned long long pruned;
    uint64_t total_probe_out;
    uint64_t total_unm_build;
};

struct TwoPassCommonBufs {
    JoinKeysBundleDev *d_kb = nullptr;
    ResidualBundleDev *d_rb = nullptr;
    uint32_t *d_flags = nullptr;
    unsigned long long *d_pruned = nullptr;
    uint64_t *d_pcnt = nullptr;
    uint64_t *d_poff = nullptr;
    uint8_t *d_keep = nullptr;
    int32_t *d_sfirst = nullptr;
    uint32_t *d_bmatched = nullptr;
    uint64_t *d_uflags = nullptr;
    uint64_t *d_uoffs = nullptr;
    void *d_temp = nullptr;
    TwoPassHostMeta *h_meta = nullptr;
    size_t temp_alloc = 0u;
    size_t bm_words = 0u;
};

// Cross-TU spec-join build, setup & two-pass drivers defined in join_semi_bloom.hip:
int32_t ResolveSpecKeyCol(const TenzzaColumnView &v, uint64_t expected_rows,
                          uint8_t is_ndf, int32_t device_id,
                          std::vector<std::shared_ptr<void>> &pins,
                          tenzza::join::codec::JoinKeyColumnDevice &out);
int32_t PrepareResidualBundle(const TenzzaExprProgramDesc *prog,
                              const TenzzaTableDesc *build_table,
                              const TenzzaTableDesc *probe_table,
                              ResidualBundleDev &out);
int32_t BuildCsrHashTable(const JoinKeysBundleDev *d_kb, uint64_t build_rows,
                          uint64_t cap, uint64_t cap_mask, bool is_mark,
                          uint32_t *d_bkt_cnt, uint32_t *d_bkt_off, uint32_t *d_bkt_cur,
                          uint64_t *d_bhashes, tenzza::join::codec::JoinHashSlot16 *d_entries,
                          uint32_t *d_null_b, uint32_t *d_null_cnt, void *d_temp,
                          size_t temp_alloc, hipStream_t stream);
int32_t BuildSortedRangeKeys(const JoinKeysBundleDev *d_kb, uint32_t pk_u,
                             uint64_t build_rows, bool is_mark, bool global_null,
                             uint64_t *d_bkin, uint64_t *d_bks, uint32_t *d_brin, uint32_t *d_brs,
                             uint32_t *d_null_b, uint32_t *d_flags, TwoPassHostMeta *h_meta,
                             void *d_temp, size_t temp_alloc, hipStream_t stream,
                             uint32_t &n_vb_out, uint32_t &n_nb_out);
int32_t RunPrefixAndCapacityCheck(uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                                  int32_t variant, uint64_t effective_cap, bool need_build_matched,
                                  uint64_t *d_probe_counts, uint64_t *d_probe_offsets,
                                  const uint32_t *d_build_matched, uint64_t *d_unm_flags,
                                  uint64_t *d_unm_offsets, const uint32_t *d_flags,
                                  const unsigned long long *d_pruned, void *d_temp,
                                  size_t temp_alloc, TwoPassHostMeta *h_meta,
                                  TenzzaJoinResultDesc *res, hipStream_t stream);
int32_t HandleEmptySideJoin(uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                            uint64_t effective_cap, int32_t variant, TenzzaJoinResultDesc *res,
                            int32_t device_id, bool bitmask_out = false);
int32_t PrepareTwoPassCommon(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                             uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                             bool with_pruned, size_t extra_temp, size_t extra_dev,
                             tenzza::runtime::arena_pool::ExecSlotLease &sc,
                             tenzza::runtime::DefaultStreamFence &fence,
                             tenzza::join::core::BumpAlloc &ba_out, TwoPassCommonBufs &c,
                             int32_t device_id, bool probe_only = false, bool single_pass = false);
int32_t LaunchScatterSemiAnti(uint64_t probe_rows, const uint64_t *d_poff,
                              const int32_t *d_sfirst, bool is_semi,
                              int32_t *d_probe_out, int32_t *d_build_out,
                              hipStream_t stream);
int32_t FinishUnmatchedAndSync(uint64_t build_rows, bool need_bm, const TwoPassCommonBufs &c,
                               TenzzaJoinResultDesc *res, hipStream_t stream);
int32_t FinishSinglePassCheckAndUnmatched(uint64_t build_rows, int32_t join_kind, int32_t variant,
                                          uint64_t effective_cap, bool need_bm,
                                          const unsigned long long *d_write_pos,
                                          const TwoPassCommonBufs &c, TenzzaJoinResultDesc *res,
                                          hipStream_t stream);

namespace {

constexpr uint32_t kDefaultSkewThreshold = 64u;
using tenzza::join::core::AlignUp;
using tenzza::join::core::BumpAlloc;
using tenzza::join::core::DefaultStreamFence;
using tenzza::join::core::HipFail;
using tenzza::join::core::ValidateDevice;
using tenzza::join::core::kBlockThreads;
using tenzza::join::core::kScratchAlign;
using ProbeRowIterator = tenzza::runtime::prim::CountingIterator<int32_t>;

inline bool AddRegion(size_t &total, size_t cnt, size_t elem) {
    return tenzza::join::core::AddAligned(total, cnt, elem);
}
inline uint32_t GridBlocksFor(uint64_t items) { return tenzza::join::core::GridFor(items); }

// Portable Wave32 / Wave64 Subgroup Primitives & Device Atomics
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
using SubgroupMask = unsigned long long;
__device__ __forceinline__ unsigned WarpSizeRuntime() { return static_cast<unsigned>(warpSize); }
__device__ __forceinline__ unsigned LaneId() { return threadIdx.x & (WarpSizeRuntime() - 1u); }
__device__ __forceinline__ SubgroupMask WarpBallot(bool p) { return static_cast<SubgroupMask>(__ballot(p)); }
__device__ __forceinline__ unsigned WarpPopc(SubgroupMask m) { return static_cast<unsigned>(__popcll(m)); }
__device__ __forceinline__ unsigned WarpFfsZero(SubgroupMask m) {
    return static_cast<unsigned>(__ffsll(static_cast<long long>(m)) - 1);
}
__device__ __forceinline__ SubgroupMask WarpLaneLtMask(unsigned lane) {
    return (lane >= WarpSizeRuntime()) ? ~0ULL : ((1ULL << lane) - 1ULL);
}
__device__ __forceinline__ uint32_t WarpShflU32(uint32_t v, int src) {
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), src));
}
__device__ __forceinline__ uint32_t WarpInclScanU32(uint32_t v, unsigned lane, unsigned ws) {
    for (unsigned off = 1u; off < ws; off <<= 1u) {
        const uint32_t up =
            static_cast<uint32_t>(__shfl_up(static_cast<int>(v), static_cast<int>(off)));
        if (lane >= off) v += up;
    }
    return v;
}
#else
using SubgroupMask = unsigned int;
__device__ __forceinline__ unsigned WarpSizeRuntime() { return static_cast<unsigned>(warpSize); }
__device__ __forceinline__ unsigned LaneId() { return threadIdx.x & (WarpSizeRuntime() - 1u); }
__device__ __forceinline__ SubgroupMask WarpBallot(bool p) { return __ballot_sync(0xFFFFFFFFu, p); }
__device__ __forceinline__ unsigned WarpPopc(SubgroupMask m) { return static_cast<unsigned>(__popc(m)); }
__device__ __forceinline__ unsigned WarpFfsZero(SubgroupMask m) {
    return static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
}
__device__ __forceinline__ SubgroupMask WarpLaneLtMask(unsigned lane) {
    return (lane >= WarpSizeRuntime()) ? ~0u : ((1u << lane) - 1u);
}
__device__ __forceinline__ uint32_t WarpShflU32(uint32_t v, int src) {
    return __shfl_sync(0xFFFFFFFFu, v, src);
}
__device__ __forceinline__ uint32_t WarpInclScanU32(uint32_t v, unsigned lane, unsigned /*ws*/) {
    #pragma unroll
    for (unsigned off = 1u; off < 32u; off <<= 1u) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}
#endif

__device__ __forceinline__ uint64_t WarpShflU64(uint64_t v, int src) {
    return (static_cast<uint64_t>(WarpShflU32(static_cast<uint32_t>(v >> 32u), src)) << 32u) |
           static_cast<uint64_t>(WarpShflU32(static_cast<uint32_t>(v & 0xFFFFFFFFULL), src));
}

__device__ __forceinline__ void MarkBitAtomic(uint32_t *bits, uint32_t idx) {
    if (bits != nullptr) atomicOr(&bits[idx >> 5u], 1u << (idx & 31u));
}

__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag,
                                                   uint64_t block_row, uint64_t total_rows,
                                                   uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        if ((word_idx << 6u) < total_rows) {
            uint64_t word = 0ULL;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[tid * 64u + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void BlockReduceAddU64(uint64_t *s_buf, uint64_t val,
                                                  unsigned long long *d_dst) {
    const uint32_t tid = threadIdx.x;
    s_buf[tid] = val;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_buf[0] > 0ULL) atomicAdd(d_dst, static_cast<unsigned long long>(s_buf[0]));
}


__host__ __device__ inline bool IsSignedIntDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}
__host__ __device__ inline bool IsSortable64DType(int32_t dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL;
}

using tenzza::join::codec::CompareKeyPair3Val;
using tenzza::join::codec::EncodeSortableU64;
using tenzza::join::codec::LoadSignedI64;

__host__ __device__ inline int8_t SqlAnd3Val(int8_t a, int8_t b) {
    if (a == 0 || b == 0) return int8_t{0};
    return (a == 1 && b == 1) ? int8_t{1} : int8_t{-1};
}

// ---------------------------------------------------------------------------
// Inline Device Residual ExprProgram Evaluator over (build_row, probe_row)
// ---------------------------------------------------------------------------


static __device__ __noinline__ int8_t EvalWideResidualPair(const ResidualBundleDev &rb, uint64_t build_row,
                                                           uint64_t probe_row, bool &any_failure) {
    const TenzzaExprProgramDesc &prog = rb.prog;
    const tenzza::expr::ExprProgramMeta &meta = rb.meta;
    uint64_t reg[TENZZA_EXPR_MAX_REGISTERS]{};
    tenzza::runtime::semantics::SignedI128 r128[TENZZA_EXPR_MAX_REGISTERS]{};
    tenzza::expr::ExprStrSlice sreg[TENZZA_EXPR_MAX_REGISTERS]{};
    uint32_t vmask = 0u, pending = 0u;
    auto gv = [&](uint8_t r) { return ((vmask >> r) & 1u) != 0u; };
    auto sv = [&](uint8_t r, bool v) { vmask = v ? (vmask | (1u << r)) : (vmask & ~(1u << r)); };
    auto copy_reg = [&](uint8_t dt, uint8_t d, uint8_t s) {
        if (dt == TENZZA_DTYPE_VARCHAR) sreg[d] = sreg[s];
        else if (dt == TENZZA_DTYPE_I128) r128[d] = r128[s];
        else reg[d] = reg[s];
        sv(d, gv(s));
    };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        bool ovf = false;
        uint8_t chosen = 0u;
        const TenzzaExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode, dst = ins.dst_reg, s0 = ins.src0_reg, s1 = ins.src1_reg,
                      s2 = ins.src2_reg, dt = ins.result_type, s0_dt = meta.src0_dtype[pc],
                      s1_dt = meta.src1_dtype[pc];
        switch (op) {
        case TENZZA_EOP_COLUMN: {
            const uint64_t r = (s0 < rb.num_build_cols) ? build_row : probe_row;
            bool v = false;
            const auto &input = rb.cols[s0].col;
            if (dt == TENZZA_DTYPE_VARCHAR) tenzza::expr::LoadStrSliceFromCol(input, r, sreg[dst], v);
            else if (dt == TENZZA_DTYPE_I128) {
                v = tenzza::expr::ColRowValid(input, r);
                const TenzzaI128 raw = v ? static_cast<const TenzzaI128 *>(input.data)[r] : TenzzaI128{0ULL, 0LL};
                r128[dst] = {raw.lo, raw.hi};
            } else tenzza::expr::LoadScalar64FromCol(input, r, reg[dst], v);
            sv(dst, v);
            break;
        }
        case TENZZA_EOP_CONSTANT:
        case TENZZA_EOP_STRING_SLICE_LIT: {
            const bool is_null = (ins.flags & tenzza::expr::kInstrFlagConstNull) != 0u;
            if (dt == TENZZA_DTYPE_VARCHAR) {
                const TenzzaExprStringLit &lit = prog.string_lits[s0];
                sreg[dst] = is_null ? tenzza::expr::ExprStrSlice{nullptr, 0u, 0u}
                                    : tenzza::expr::ExprStrSlice{prog.string_pool + lit.offset, lit.length, s0};
                sv(dst, !is_null);
            } else if (dt == TENZZA_DTYPE_I128) {
                r128[dst] = is_null ? tenzza::runtime::semantics::SignedI128{0ULL, 0LL}
                                    : tenzza::runtime::semantics::SignedI128{static_cast<uint64_t>(ins.imm_i64), static_cast<int64_t>(ins.imm_u64)};
                sv(dst, !is_null);
            } else { bool v = false; tenzza::expr::EvalConstScalar64(ins, reg[dst], v); sv(dst, v); }
            break;
        }
        case TENZZA_EOP_REFERENCE: copy_reg(dt, dst, s0); break;
        case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY: case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD: case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT: case TENZZA_EOP_DECIMAL_MULTIPLY: {
            if (!gv(s0) || !gv(s1)) { reg[dst] = 0ULL; sv(dst, false); break; }
            if (dt == TENZZA_DTYPE_I128) {
                tenzza::runtime::semantics::SignedI128 out{0ULL, 0LL};
                const bool ok = (op == TENZZA_EOP_ADD || op == TENZZA_EOP_DECIMAL_ADD) ? tenzza::runtime::semantics::CheckedAddI128(r128[s0], r128[s1], out)
                    : ((op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_DECIMAL_SUBTRACT) ? tenzza::runtime::semantics::CheckedSubI128(r128[s0], r128[s1], out)
                                                                                     : tenzza::runtime::semantics::CheckedMulI128(r128[s0], r128[s1], out));
                if (!ok) ovf = true;
                r128[dst] = out; sv(dst, ok);
            } else {
                bool rv = true;
                tenzza::expr::EvalArith64(op, dt, s0_dt, s1_dt, ins.aux_u8, ins.imm_i64, reg[s0], reg[s1], reg[dst], rv, ovf);
                sv(dst, rv);
            }
            break;
        }
        case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB: case TENZZA_EOP_DECIMAL128_MUL: {
            if (!gv(s0) || !gv(s1)) { r128[dst] = {0ULL, 0LL}; sv(dst, false); break; }
            const auto a = (s0_dt == TENZZA_DTYPE_I128) ? r128[s0] : tenzza::runtime::semantics::MakeI128FromI64(static_cast<int64_t>(reg[s0]));
            const auto b = (s1_dt == TENZZA_DTYPE_I128) ? r128[s1] : tenzza::runtime::semantics::MakeI128FromI64(static_cast<int64_t>(reg[s1]));
            tenzza::runtime::semantics::SignedI128 out{0ULL, 0LL};
            const bool ok = (op == TENZZA_EOP_DECIMAL128_ADD) ? tenzza::runtime::semantics::CheckedAddI128(a, b, out)
                : ((op == TENZZA_EOP_DECIMAL128_SUB) ? tenzza::runtime::semantics::CheckedSubI128(a, b, out) : tenzza::runtime::semantics::CheckedMulI128(a, b, out));
            if (!ok || !tenzza::runtime::semantics::Decimal128FitsWidth(out, ins.aux_u8 ? ins.aux_u8 : 38u)) { ovf = true; sv(dst, false); }
            else { r128[dst] = out; sv(dst, true); }
            break;
        }
        case TENZZA_EOP_NEG: case TENZZA_EOP_ABS: {
            if (!gv(s0)) { reg[dst] = 0ULL; sv(dst, false); break; }
            if (dt == TENZZA_DTYPE_I128) {
                tenzza::runtime::semantics::SignedI128 out = r128[s0];
                const bool ok = (op == TENZZA_EOP_ABS && out.hi >= 0LL) || tenzza::runtime::semantics::CheckedNegI128(out, out);
                if (!ok) ovf = true;
                r128[dst] = out; sv(dst, ok);
            } else { tenzza::expr::EvalUnary64(op, dt, reg[s0], reg[dst], ovf); sv(dst, true); }
            break;
        }
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
            if (!gv(s0) || !gv(s1)) { reg[dst] = 0ULL; sv(dst, false); break; }
            const bool r = (s0_dt == TENZZA_DTYPE_VARCHAR) ? tenzza::expr::EvalCompareStr(op, sreg[s0], sreg[s1])
                : ((s0_dt == TENZZA_DTYPE_I128) ? tenzza::expr::ApplyCmpResult(op, tenzza::runtime::semantics::CmpI128(r128[s0], r128[s1]))
                                            : tenzza::expr::EvalCompare64(op, s0_dt, reg[s0], reg[s1]));
            reg[dst] = r ? 1ULL : 0ULL; sv(dst, true);
            break;
        }
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            const bool a = gv(s0), b = gv(s1);
            bool eq = !a && !b;
            if (a && b) {
                eq = (s0_dt == TENZZA_DTYPE_VARCHAR) ? tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL, sreg[s0], sreg[s1])
                    : ((s0_dt == TENZZA_DTYPE_I128) ? tenzza::runtime::semantics::CmpI128(r128[s0], r128[s1]) == 0
                                                 : tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, s0_dt, reg[s0], reg[s1]));
            }
            reg[dst] = (op == TENZZA_EOP_IS_DISTINCT_FROM ? !eq : eq) ? 1ULL : 0ULL;
            sv(dst, true);
            break;
        }
        case TENZZA_EOP_AND: case TENZZA_EOP_OR: {
            bool ov = false, oval = false;
            if (op == TENZZA_EOP_AND) tenzza::runtime::semantics::SqlAnd(reg[s0] != 0ULL, gv(s0), reg[s1] != 0ULL, gv(s1), ov, oval);
            else tenzza::runtime::semantics::SqlOr(reg[s0] != 0ULL, gv(s0), reg[s1] != 0ULL, gv(s1), ov, oval);
            reg[dst] = ov ? 1ULL : 0ULL; sv(dst, oval);
            break;
        }
        case TENZZA_EOP_NOT: reg[dst] = (gv(s0) && reg[s0] == 0ULL) ? 1ULL : 0ULL; sv(dst, gv(s0)); break;
        case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
            reg[dst] = ((op == TENZZA_EOP_IS_NULL) ? !gv(s0) : gv(s0)) ? 1ULL : 0ULL; sv(dst, true); break;
        case TENZZA_EOP_CAST:
            if (!gv(s0)) { reg[dst] = 0ULL; sv(dst, false); break; }
            if (dt == TENZZA_DTYPE_I128 && tenzza::expr::IsSignedIntDType(s0_dt)) r128[dst] = tenzza::runtime::semantics::MakeI128FromI64(static_cast<int64_t>(reg[s0]));
            else tenzza::expr::EvalCast64(s0_dt, dt, reg[s0], reg[dst], ovf);
            sv(dst, true);
            break;
        case TENZZA_EOP_CASE_WHEN: case TENZZA_EOP_COALESCE:
            chosen = op == TENZZA_EOP_CASE_WHEN ? ((gv(s0) && reg[s0] != 0ULL) ? s1 : s2) : (gv(s0) ? s0 : s1);
            copy_reg(dt, dst, chosen);
            break;
        case TENZZA_EOP_NULLIF: {
            bool null_out = !gv(s0);
            if (!null_out && gv(s1)) {
                null_out = (dt == TENZZA_DTYPE_VARCHAR) ? tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL, sreg[s0], sreg[s1])
                    : ((dt == TENZZA_DTYPE_I128) ? (tenzza::runtime::semantics::CmpI128(r128[s0], r128[s1]) == 0)
                                             : tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, dt, reg[s0], reg[s1]));
            }
            if (null_out) sv(dst, false); else copy_reg(dt, dst, s0);
            break;
        }
        case TENZZA_EOP_EXTRACT_YEAR: case TENZZA_EOP_DATE_TRUNC_SECOND: case TENZZA_EOP_DATE_TRUNC_MINUTE:
        case TENZZA_EOP_DATE_TRUNC_HOUR: case TENZZA_EOP_DATE_TRUNC_DAY: case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_DATE_TRUNC_WEEK: case TENZZA_EOP_DATE_TRUNC_MONTH:
        case TENZZA_EOP_DATE_TRUNC_QUARTER: case TENZZA_EOP_DATE_TRUNC_YEAR:
        case TENZZA_EOP_EXTRACT_SECOND: case TENZZA_EOP_EXTRACT_HOUR: case TENZZA_EOP_EXTRACT_DAY:
        case TENZZA_EOP_EXTRACT_MONTH: case TENZZA_EOP_EXTRACT_QUARTER: case TENZZA_EOP_EXTRACT_DOW:
        case TENZZA_EOP_EXTRACT_DOY: case TENZZA_EOP_EXTRACT_WEEK: case TENZZA_EOP_EXTRACT_EPOCH:
        case TENZZA_EOP_TIMESTAMP_TO_DATE:
            if (!gv(s0)) { reg[dst] = 0ULL; sv(dst, false); }
            else {
                bool tv = true;
                tenzza::expr::EvalTemporal64(op, s0_dt, dt, reg[s0], reg[dst], &tv);
                sv(dst, tv);
            }
            break;
        case TENZZA_EOP_STRING_SUBSTR: {
            const uint8_t m = meta.substr_mode[pc];
            const bool rs = (m & tenzza::expr::kSubstrModeRegStart) != 0u, rl = (m & tenzza::expr::kSubstrModeRegLen) != 0u;
            if (!gv(s0) || (rs && !gv(s1)) || (rl && !gv(s2))) { sreg[dst] = {nullptr, 0u, 0u}; sv(dst, false); }
            else {
                const int64_t st = rs ? static_cast<int64_t>(reg[s1]) : ins.imm_i64;
                const bool to_end = !rl && (ins.imm_u64 == UINT64_MAX);
                const int64_t ln = rl ? static_cast<int64_t>(reg[s2]) : (to_end ? 0LL : static_cast<int64_t>(ins.imm_u64));
                sreg[dst] = tenzza::expr::EvalSubstringSlice(sreg[s0], st, ln, to_end, (ins.flags & tenzza::expr::kInstrFlagUtf8) != 0u);
                sv(dst, true);
            }
            break;
        }
        default: any_failure = true; return int8_t{-1};
        }
        if (ovf || pending) {
            pending = tenzza::expr::PropagateRowError(pending, ovf, op, dst, s0, s1, s2, chosen, meta.substr_mode[pc]);
        }
    }
    const uint8_t out_r = prog.output_reg;
    if ((pending >> out_r) & 1u) { any_failure = true; return int8_t{-1}; }
    return !gv(out_r) ? int8_t{-1} : ((reg[out_r] != 0ULL) ? int8_t{1} : int8_t{0});
}

__device__ inline int8_t EvalResidualPair(const ResidualBundleDev &rb, uint64_t build_row,
                                          uint64_t probe_row, bool &ovf) {
    if (rb.meta.uses_int128) return EvalWideResidualPair(rb, build_row, probe_row, ovf);
    const int64_t rows[2] = {static_cast<int64_t>(build_row), static_cast<int64_t>(probe_row)};
    tenzza::expr::ExprStrSlice text{};
    uint64_t scalar = 0ULL;
    bool valid = false, failed = false;
    tenzza::join::core::EvalJoinExpr(rb.prog, rb.meta, rb.cols, rows, scalar, text, valid, failed);
    if (failed) ovf = true;
    return !valid ? int8_t{-1} : (scalar ? int8_t{1} : int8_t{0});
}


struct BloomPushdownDev {
    const uint32_t *d_bloom_words;
    uint64_t num_blocks;
    int64_t min_i64;
    int64_t max_i64;
    uint8_t has_bloom;
    uint8_t has_zonemap;
    uint8_t _pad[6];
};

__device__ inline int8_t EvalNonEquiAndResidual(const JoinKeysBundleDev &kb,
                                                const ResidualBundleDev *rb, uint64_t brow,
                                                uint64_t prow, bool &ovf) {
    int8_t acc = 1;
    for (uint32_t k = 0u; k < kb.num_non_equi; ++k) {
        acc = SqlAnd3Val(acc, CompareKeyPair3Val(kb.non_equi_build[k], brow, kb.non_equi_probe[k],
                                                 prow, kb.non_equi_ops[k], kb.non_equi_ndf[k] != 0u));
        if (acc == 0) return int8_t{0};
    }
    if (rb != nullptr && rb->active != 0u) acc = SqlAnd3Val(acc, EvalResidualPair(*rb, brow, prow, ovf));
    return acc;
}

__device__ inline int8_t EvalFullPair3Val(const JoinKeysBundleDev &kb, const ResidualBundleDev *rb,
                                          uint64_t brow, uint64_t prow, bool &ovf) {
    int8_t acc = 1;
    for (uint32_t k = 0u; k < kb.num_all; ++k) {
        acc = SqlAnd3Val(acc, CompareKeyPair3Val(kb.all_build[k], brow, kb.all_probe[k], prow,
                                                 kb.all_ops[k], kb.all_ndf[k] != 0u));
        if (acc == 0) return int8_t{0};
    }
    if (rb != nullptr && rb->active != 0u) acc = SqlAnd3Val(acc, EvalResidualPair(*rb, brow, prow, ovf));
    return acc;
}

// DuckDB's uncorrelated equality MARK gives a match precedence over NULL.
// On a non-empty build, an unmatched probe is UNKNOWN if either the probe
// key or any build key contains NULL. Correlated and residual predicates
// retain the exact pair-wise path below.
__host__ __device__ inline bool UsesGlobalMarkNull(const JoinKeysBundleDev &kb, const ResidualBundleDev *rb) {
    return kb.num_equi > 0u && kb.num_all == kb.num_equi && kb.equi_ndf_mask == 0u && (!rb || !rb->active);
}

__device__ inline bool HasAnyNullEqui(const JoinKeyColumnDevice *keys, uint32_t count, uint64_t row) {
    for (uint32_t k = 0u; k < count; ++k) {
        if (keys[k].has_nulls && !tenzza::join::codec::KeyRowIsValid(keys[k], row)) {
            return true;
        }
    }
    return false;
}

__device__ inline bool ProbeHasAnyNullEqui(const JoinKeysBundleDev &kb, uint64_t prow) {
    return HasAnyNullEqui(kb.equi_probe, kb.num_equi, prow);
}

__device__ inline bool IsBloomOrZoneMapPruned(const JoinKeysBundleDev &kb,
                                              const BloomPushdownDev &bp, uint64_t prow,
                                              uint64_t p_hash, bool has_null_equi) {
    if ((bp.has_bloom == 0u && bp.has_zonemap == 0u) || has_null_equi) return false;
    if (bp.has_zonemap != 0u && kb.num_equi == 1u && IsSignedIntDType(kb.equi_probe[0].dtype)) {
        const int64_t v = LoadSignedI64(kb.equi_probe[0], prow);
        if (v < bp.min_i64 || v > bp.max_i64) return true;
    }
    if (bp.has_bloom != 0u && bp.d_bloom_words != nullptr && bp.num_blocks > 0ULL &&
        !tenzza::join::codec::BloomBlockTest(bp.d_bloom_words, bp.num_blocks, p_hash)) {
        return true;
    }
    return false;
}


// ---------------------------------------------------------------------------
// J4 / J6 Hash Probe Kernels (MARK, Unified 2-Pass Count/Scatter, Warp-Coop Skew)
// ---------------------------------------------------------------------------

__global__ void ProbeHashMarkKernel(const JoinKeysBundleDev *kb, const ResidualBundleDev *rb,
                                    BloomPushdownDev bp, const uint32_t *d_bkt_offsets,
                                    const JoinHashSlot16 *d_entries, uint64_t cap_mask,
                                    const uint32_t *d_null_brows,
                                    uint64_t build_rows, uint64_t probe_rows,
                                    uint8_t *d_mark_vals, uint64_t *d_mark_valid,
                                    uint32_t *d_flags, unsigned long long *d_pruned) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_pruned[kBlockThreads];
    const bool global_null = UsesGlobalMarkNull(*kb, rb);
    const uint32_t null_bcnt = d_flags[3];

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t l_max_chain = 0u, l_ovf = 0u;
    uint64_t l_pruned = 0ULL;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < probe_rows;
         blk += block_stride) {
        const uint64_t p = blk + tid;
        uint8_t vflag = 0u;
        if (p < probe_rows) {
            bool matched = false, saw_unk = false, ovf = false;
            if (build_rows > 0ULL) {
                bool null_reject = false;
                const uint64_t ph = tenzza::join::codec::HashMultiKeyRow(
                    kb->equi_probe, kb->num_equi, kb->equi_ndf_mask, p, null_reject);
                if (null_reject) {
                    if (global_null) {
                        saw_unk = true;
                    } else {
                        for (uint64_t b = 0ULL; b < build_rows; ++b) {
                            const int8_t r = EvalFullPair3Val(*kb, rb, b, p, ovf);
                            if (r == 1) { matched = true; break; }
                            if (r < 0) { saw_unk = true; break; }
                        }
                    }
                } else {
                    if (IsBloomOrZoneMapPruned(*kb, bp, p, ph, ProbeHasAnyNullEqui(*kb, p))) {
                        ++l_pruned;
                    } else {
                        const uint64_t slot = ph & cap_mask;
                        const uint32_t beg = d_bkt_offsets[slot], end = d_bkt_offsets[slot + 1ULL];
                        if (end - beg > l_max_chain) l_max_chain = end - beg;
                        for (uint32_t idx = beg; idx < end; ++idx) {
                            const JoinHashSlot16 e = d_entries[idx];
                            if (e.hash64 != ph ||
                                !tenzza::join::codec::VerifyJoinRowPairExact(
                                    kb->equi_build, e.build_row_id, kb->equi_probe, p, kb->num_equi,
                                    kb->equi_ndf_mask)) {
                                continue;
                            }
                            const int8_t res = EvalNonEquiAndResidual(*kb, rb, e.build_row_id, p, ovf);
                            if (res == 1) { matched = true; break; }
                            if (res < 0) saw_unk = true;
                        }
                    }
                    if (!matched && !saw_unk && null_bcnt > 0u) {
                        if (global_null) {
                            saw_unk = true;
                        } else {
                            for (uint32_t ni = 0u; ni < null_bcnt; ++ni) {
                                const int8_t r = EvalFullPair3Val(*kb, rb, d_null_brows[ni], p, ovf);
                                if (r == 1) { matched = true; break; }
                                if (r < 0) { saw_unk = true; break; }
                            }
                        }
                    }
                }
            }
            if (ovf) l_ovf = 1u;
            d_mark_vals[p] = matched ? 1u : 0u;
            vflag = (matched || !saw_unk) ? 1u : 0u;
        }
        PackBlockValidBits(s_valid, vflag, blk, probe_rows, d_mark_valid);
    }
    BlockReduceAddU64(s_pruned, l_pruned, d_pruned);
    if (l_max_chain > 0u) atomicMax(&d_flags[0], l_max_chain);
    if (l_ovf != 0u) atomicOr(&d_flags[2], 1u);
}

// Unified 2-Pass Hash Probe Kernel (kScatter=false -> Pass 1 count, kScatter=true -> Pass 2 scatter).
template <bool kCoopSkew, bool kScatter, typename CountT>
__global__ void ProbeHashKernel(const JoinKeysBundleDev *kb, const ResidualBundleDev *rb,
                                BloomPushdownDev bp, const uint32_t *d_bkt_offsets,
                                const JoinHashSlot16 *d_entries, uint64_t cap_mask,
                                uint64_t probe_rows, int32_t join_kind, uint32_t skew_threshold,
                                CountT *d_probe_counts_or_offs, int32_t *d_semi_first,
                                uint32_t *d_build_matched, uint32_t *d_flags,
                                unsigned long long *d_pruned, int32_t *d_probe_out,
                                int32_t *d_build_out) {
    __shared__ uint64_t s_pruned[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const unsigned ws = WarpSizeRuntime();
    const unsigned lane = LaneId();
    const unsigned warps_per_blk = kBlockThreads / ws;
    const uint64_t global_warp = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + (tid / ws);
    const uint64_t total_warps = static_cast<uint64_t>(gridDim.x) * warps_per_blk;
    const uint64_t num_warps = (probe_rows + ws - 1ULL) / ws;

    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    const bool is_anti = (join_kind == TENZZA_JOIN_ANTI);
    const bool is_single = (join_kind == TENZZA_JOIN_SINGLE);
    const bool emit_unm = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL || is_single);
    constexpr bool kProbeFlags = sizeof(CountT) == sizeof(uint8_t);
    static_assert(!kProbeFlags || !kScatter, "Probe flags require a single match pass");
    const bool stop_one = kProbeFlags || ((!kScatter) && (is_semi || is_anti));

    uint32_t l_max_chain = 0u, l_multi = 0u, l_ovf = 0u;
    uint64_t l_pruned = 0ULL;

    for (uint64_t w = global_warp; w < num_warps; w += total_warps) {
        const uint64_t p = w * ws + lane;
        const bool active = (p < probe_rows);
        uint64_t ph = 0ULL, out_base = 0ULL, match_cnt = 0ULL;
        uint32_t beg = 0u, end = 0u;
        int32_t first_b = -1;
        bool is_heavy = false;

        if (active) {
            bool do_probe = true;
            if constexpr (kScatter) {
                out_base = d_probe_counts_or_offs[p];
                do_probe = (d_probe_counts_or_offs[p + 1ULL] > out_base);
            }
            if (do_probe) {
                bool null_reject = false;
                ph = tenzza::join::codec::HashMultiKeyRow(kb->equi_probe, kb->num_equi,
                                                      kb->equi_ndf_mask, p, null_reject);
                if (!null_reject) {
                    if (IsBloomOrZoneMapPruned(*kb, bp, p, ph, ProbeHasAnyNullEqui(*kb, p))) {
                        if constexpr (!kScatter) ++l_pruned;
                    } else {
                        const uint64_t slot = ph & cap_mask;
                        beg = d_bkt_offsets[slot];
                        end = d_bkt_offsets[slot + 1ULL];
                        const uint32_t clen = end - beg;
                        if constexpr (!kScatter) {
                            if (clen > l_max_chain) l_max_chain = clen;
                        }
                        if constexpr (kCoopSkew) {
                            if (clen >= skew_threshold) is_heavy = true;
                        }
                        if (!is_heavy && clen > 0u) {
                            bool ovf = false;
                            for (uint32_t idx = beg; idx < end; ++idx) {
                                const JoinHashSlot16 e = d_entries[idx];
                                if (e.hash64 != ph ||
                                    !tenzza::join::codec::VerifyJoinRowPairExact(
                                        kb->equi_build, e.build_row_id, kb->equi_probe, p,
                                        kb->num_equi, kb->equi_ndf_mask)) {
                                    continue;
                                }
                                if (EvalNonEquiAndResidual(*kb, rb, e.build_row_id, p, ovf) == 1) {
                                    if constexpr (kScatter) {
                                        d_probe_out[out_base + match_cnt] = static_cast<int32_t>(p);
                                        d_build_out[out_base + match_cnt] =
                                            static_cast<int32_t>(e.build_row_id);
                                        ++match_cnt;
                                    } else {
                                        if (match_cnt == 0ULL) first_b = static_cast<int32_t>(e.build_row_id);
                                        ++match_cnt;
                                        MarkBitAtomic(d_build_matched, e.build_row_id);
                                        if (stop_one) break;
                                        if (is_single && match_cnt > 1ULL) { l_multi = 1u; break; }
                                    }
                                }
                            }
                            if (ovf) l_ovf = 1u;
                        }
                    }
                }
                if constexpr (kScatter) {
                    if (!is_heavy && match_cnt == 0ULL && emit_unm) {
                        d_probe_out[out_base] = static_cast<int32_t>(p);
                        d_build_out[out_base] = -1;
                    }
                }
            }
        }

        if constexpr (kCoopSkew) {
            SubgroupMask hmask = WarpBallot(is_heavy);
            while (hmask != 0) {
                const unsigned sl = WarpFfsZero(hmask);
                hmask &= (hmask - 1);
                const uint64_t hp = WarpShflU64(p, static_cast<int>(sl));
                const uint64_t h_hash = WarpShflU64(ph, static_cast<int>(sl));
                const uint32_t h_beg = WarpShflU32(beg, static_cast<int>(sl));
                const uint32_t h_end = WarpShflU32(end, static_cast<int>(sl));
                const uint64_t h_out = kScatter ? WarpShflU64(out_base, static_cast<int>(sl)) : 0ULL;

                uint64_t total_m = 0ULL;
                int32_t coop_first = -1;
                bool ovf = false;
                for (uint32_t base = h_beg; base < h_end; base += ws) {
                    const uint32_t idx = base + lane;
                    bool m = false;
                    uint32_t brow = 0u;
                    if (idx < h_end) {
                        const JoinHashSlot16 e = d_entries[idx];
                        brow = e.build_row_id;
                        if (e.hash64 == h_hash &&
                            tenzza::join::codec::VerifyJoinRowPairExact(
                                kb->equi_build, brow, kb->equi_probe, hp, kb->num_equi,
                                kb->equi_ndf_mask) &&
                            EvalNonEquiAndResidual(*kb, rb, brow, hp, ovf) == 1) {
                            m = true;
                            if constexpr (!kScatter) MarkBitAtomic(d_build_matched, brow);
                        }
                    }
                    const SubgroupMask bm = WarpBallot(m);
                    if (bm != 0) {
                        if constexpr (kScatter) {
                            const unsigned loff = WarpPopc(bm & WarpLaneLtMask(lane));
                            if (m) {
                                d_probe_out[h_out + total_m + loff] = static_cast<int32_t>(hp);
                                d_build_out[h_out + total_m + loff] = static_cast<int32_t>(brow);
                            }
                            total_m += static_cast<uint64_t>(WarpPopc(bm));
                        } else {
                            if (coop_first < 0) {
                                coop_first = static_cast<int32_t>(
                                    WarpShflU32(brow, static_cast<int>(WarpFfsZero(bm))));
                            }
                            total_m += static_cast<uint64_t>(WarpPopc(bm));
                            if (stop_one) break;
                            if (is_single && total_m > 1ULL) { l_multi = 1u; break; }
                        }
                    }
                }
                if (ovf) l_ovf = 1u;
                if (lane == sl) {
                    if constexpr (kScatter) {
                        if (total_m == 0ULL && emit_unm) {
                            d_probe_out[h_out] = static_cast<int32_t>(hp);
                            d_build_out[h_out] = -1;
                        }
                    } else {
                        match_cnt = total_m;
                        first_b = coop_first;
                    }
                }
            }
        }

        if constexpr (!kScatter) {
            if (active) {
                if constexpr (kProbeFlags) {
                    d_probe_counts_or_offs[p] = static_cast<uint8_t>((match_cnt > 0ULL) == is_semi);
                } else if (is_semi) {
                    d_probe_counts_or_offs[p] = (match_cnt > 0ULL) ? 1ULL : 0ULL;
                    if (d_semi_first) d_semi_first[p] = first_b;
                } else if (is_anti) {
                    d_probe_counts_or_offs[p] = (match_cnt == 0ULL) ? 1ULL : 0ULL;
                } else {
                    d_probe_counts_or_offs[p] = (match_cnt > 0ULL) ? match_cnt : (emit_unm ? 1ULL : 0ULL);
                }
            }
        }
    }

    if constexpr (!kScatter) {
        if (blockIdx.x == 0u && tid == 0u) d_probe_counts_or_offs[probe_rows] = 0ULL;
        BlockReduceAddU64(s_pruned, l_pruned, d_pruned);
        if (l_max_chain > 0u) atomicMax(&d_flags[0], l_max_chain);
        if (l_multi != 0u) atomicOr(&d_flags[1], 1u);
        if (l_ovf != 0u) atomicOr(&d_flags[2], 1u);
    }
}


// Single-pass atomic-append hash probe kernel for J4/J6 (INNER/LEFT/RIGHT/FULL/SINGLE/SEMI/ANTI):
// Evaluates hashing, CSR probes, and EvalNonEquiAndResidual/EvalWideResidualPair strictly ONCE.
// Light rows register-buffer up to 4 matches + warp-coalesced atomic append (inline append > 4);
// heavy rows (kCoopSkew) emit warp-coalesced batches per wave chunk; exact total count even on
// capacity overflow so caller retries cleanly on TENZZA_JOIN_ERR_BUFFER_TOO_SMALL.
template <bool kCoopSkew>
__global__ void ProbeHashSinglePassKernel(const JoinKeysBundleDev *kb, const ResidualBundleDev *rb,
                                          BloomPushdownDev bp, const uint32_t *d_bkt_offsets,
                                          const JoinHashSlot16 *d_entries, uint64_t cap_mask,
                                          uint64_t probe_rows, int32_t join_kind,
                                          uint32_t skew_threshold, uint64_t write_cap,
                                          uint32_t *d_build_matched, uint32_t *d_flags,
                                          unsigned long long *d_pruned,
                                          unsigned long long *d_write_pos,
                                          int32_t *d_probe_out, int32_t *d_build_out) {
    __shared__ uint64_t s_pruned[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const unsigned ws = WarpSizeRuntime();
    const unsigned lane = LaneId();
    const unsigned warps_per_blk = kBlockThreads / ws;
    const uint64_t global_warp = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + (tid / ws);
    const uint64_t total_warps = static_cast<uint64_t>(gridDim.x) * warps_per_blk;
    const uint64_t num_warps = (probe_rows + ws - 1ULL) / ws;

    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    const bool is_anti = (join_kind == TENZZA_JOIN_ANTI);
    const bool is_single = (join_kind == TENZZA_JOIN_SINGLE);
    const bool emit_unm =
        (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL || is_single);

    uint32_t l_max_chain = 0u, l_multi = 0u, l_ovf = 0u;
    uint64_t l_pruned = 0ULL;

    for (uint64_t w = global_warp; w < num_warps; w += total_warps) {
        const uint64_t p = w * ws + lane;
        const bool active = (p < probe_rows);
        uint64_t ph = 0ULL, match_cnt = 0ULL;
        uint32_t beg = 0u, end = 0u;
        int32_t mb0 = -1, mb1 = -1, mb2 = -1, mb3 = -1;
        uint32_t reg_emit = 0u;
        bool is_heavy = false;

        if (active) {
            bool null_reject = false;
            ph = tenzza::join::codec::HashMultiKeyRow(kb->equi_probe, kb->num_equi,
                                                      kb->equi_ndf_mask, p, null_reject);
            if (!null_reject) {
                if (IsBloomOrZoneMapPruned(*kb, bp, p, ph, ProbeHasAnyNullEqui(*kb, p))) {
                    ++l_pruned;
                } else {
                    const uint64_t slot = ph & cap_mask;
                    beg = d_bkt_offsets[slot];
                    end = d_bkt_offsets[slot + 1ULL];
                    const uint32_t clen = end - beg;
                    if (clen > l_max_chain) l_max_chain = clen;
                    if constexpr (kCoopSkew) {
                        if (clen >= skew_threshold) is_heavy = true;
                    }
                    if (!is_heavy && clen > 0u) {
                        bool ovf = false;
                        for (uint32_t idx = beg; idx < end; ++idx) {
                            const JoinHashSlot16 e = d_entries[idx];
                            if (e.hash64 != ph ||
                                !tenzza::join::codec::VerifyJoinRowPairExact(
                                    kb->equi_build, e.build_row_id, kb->equi_probe, p,
                                    kb->num_equi, kb->equi_ndf_mask)) {
                                continue;
                            }
                            if (EvalNonEquiAndResidual(*kb, rb, e.build_row_id, p, ovf) == 1) {
                                MarkBitAtomic(d_build_matched, e.build_row_id);
                                if (is_semi) {
                                    mb0 = static_cast<int32_t>(e.build_row_id);
                                    match_cnt = 1ULL;
                                    break;
                                }
                                if (is_anti) {
                                    match_cnt = 1ULL;
                                    break;
                                }
                                if (is_single) {
                                    if (match_cnt >= 1ULL) {
                                        l_multi = 1u;
                                        ++match_cnt;
                                        break;
                                    }
                                    mb0 = static_cast<int32_t>(e.build_row_id);
                                    match_cnt = 1ULL;
                                } else {
                                    if (match_cnt == 0ULL) mb0 = static_cast<int32_t>(e.build_row_id);
                                    else if (match_cnt == 1ULL) mb1 = static_cast<int32_t>(e.build_row_id);
                                    else if (match_cnt == 2ULL) mb2 = static_cast<int32_t>(e.build_row_id);
                                    else if (match_cnt == 3ULL) mb3 = static_cast<int32_t>(e.build_row_id);
                                    else {
                                        const unsigned long long pos = atomicAdd(d_write_pos, 1ULL);
                                        if (pos < write_cap) {
                                            d_probe_out[pos] = static_cast<int32_t>(p);
                                            if (d_build_out) d_build_out[pos] = static_cast<int32_t>(e.build_row_id);
                                        }
                                    }
                                    ++match_cnt;
                                }
                            }
                        }
                        if (ovf) l_ovf = 1u;
                    }
                }
            }
            if (!is_heavy) {
                if (is_semi) {
                    reg_emit = (match_cnt > 0ULL) ? 1u : 0u;
                } else if (is_anti) {
                    reg_emit = (match_cnt == 0ULL) ? 1u : 0u;
                    mb0 = -1;
                } else if (is_single) {
                    if (match_cnt <= 1ULL) {
                        reg_emit = 1u;
                        if (match_cnt == 0ULL) mb0 = -1;
                    }
                } else if (match_cnt > 0ULL) {
                    reg_emit = (match_cnt < 4ULL) ? static_cast<uint32_t>(match_cnt) : 4u;
                } else if (emit_unm) {
                    reg_emit = 1u;
                    mb0 = -1;
                }
            }
        }

        if constexpr (kCoopSkew) {
            SubgroupMask hmask = WarpBallot(is_heavy);
            while (hmask != 0) {
                const unsigned sl = WarpFfsZero(hmask);
                hmask &= (hmask - 1);
                const uint64_t hp = WarpShflU64(p, static_cast<int>(sl));
                const uint64_t h_hash = WarpShflU64(ph, static_cast<int>(sl));
                const uint32_t h_beg = WarpShflU32(beg, static_cast<int>(sl));
                const uint32_t h_end = WarpShflU32(end, static_cast<int>(sl));

                uint64_t total_m = 0ULL;
                int32_t coop_first = -1;
                bool ovf = false;
                for (uint32_t base = h_beg; base < h_end; base += ws) {
                    const uint32_t idx = base + lane;
                    bool m = false;
                    uint32_t brow = 0u;
                    if (idx < h_end) {
                        const JoinHashSlot16 e = d_entries[idx];
                        brow = e.build_row_id;
                        if (e.hash64 == h_hash &&
                            tenzza::join::codec::VerifyJoinRowPairExact(
                                kb->equi_build, brow, kb->equi_probe, hp, kb->num_equi,
                                kb->equi_ndf_mask) &&
                            EvalNonEquiAndResidual(*kb, rb, brow, hp, ovf) == 1) {
                            m = true;
                            MarkBitAtomic(d_build_matched, brow);
                        }
                    }
                    const SubgroupMask bm = WarpBallot(m);
                    if (bm != 0) {
                        const unsigned cnt = WarpPopc(bm);
                        const unsigned first_l = WarpFfsZero(bm);
                        if (is_semi || is_anti) {
                            if (coop_first < 0) {
                                coop_first = static_cast<int32_t>(
                                    WarpShflU32(brow, static_cast<int>(first_l)));
                            }
                            total_m += static_cast<uint64_t>(cnt);
                            break;
                        }
                        if (is_single) {
                            if (total_m + static_cast<uint64_t>(cnt) > 1ULL) {
                                l_multi = 1u;
                                total_m += static_cast<uint64_t>(cnt);
                                break;
                            }
                            coop_first = static_cast<int32_t>(
                                WarpShflU32(brow, static_cast<int>(first_l)));
                            total_m += static_cast<uint64_t>(cnt);
                        } else {
                            unsigned long long wbase = 0ULL;
                            if (lane == first_l) {
                                wbase = atomicAdd(d_write_pos, static_cast<unsigned long long>(cnt));
                            }
                            wbase = WarpShflU64(wbase, static_cast<int>(first_l));
                            const unsigned loff = WarpPopc(bm & WarpLaneLtMask(lane));
                            if (m && (static_cast<uint64_t>(wbase) + loff) < write_cap) {
                                d_probe_out[wbase + loff] = static_cast<int32_t>(hp);
                                if (d_build_out) d_build_out[wbase + loff] = static_cast<int32_t>(brow);
                            }
                            total_m += static_cast<uint64_t>(cnt);
                        }
                    }
                }
                if (ovf) l_ovf = 1u;
                if (lane == sl) {
                    if (is_semi) {
                        if (total_m > 0ULL) { mb0 = coop_first; reg_emit = 1u; }
                    } else if (is_anti) {
                        if (total_m == 0ULL) { mb0 = -1; reg_emit = 1u; }
                    } else if (is_single) {
                        if (total_m <= 1ULL) { mb0 = (total_m == 1ULL) ? coop_first : -1; reg_emit = 1u; }
                    } else if (total_m == 0ULL && emit_unm) {
                        mb0 = -1;
                        reg_emit = 1u;
                    }
                }
            }
        }

        const uint32_t w_inc = WarpInclScanU32(reg_emit, lane, ws);
        const uint32_t w_tot = WarpShflU32(w_inc, static_cast<int>(ws - 1u));
        if (w_tot > 0u) {
            unsigned long long w_base = 0ULL;
            if (lane == 0u) w_base = atomicAdd(d_write_pos, static_cast<unsigned long long>(w_tot));
            w_base = WarpShflU64(w_base, 0);
            uint64_t pos = static_cast<uint64_t>(w_base) + static_cast<uint64_t>(w_inc - reg_emit);
            const int32_t pi = static_cast<int32_t>(p);
            if (reg_emit >= 1u) {
                if (pos < write_cap) { d_probe_out[pos] = pi; if (d_build_out) d_build_out[pos] = mb0; }
                ++pos;
            }
            if (reg_emit >= 2u) {
                if (pos < write_cap) { d_probe_out[pos] = pi; if (d_build_out) d_build_out[pos] = mb1; }
                ++pos;
            }
            if (reg_emit >= 3u) {
                if (pos < write_cap) { d_probe_out[pos] = pi; if (d_build_out) d_build_out[pos] = mb2; }
                ++pos;
            }
            if (reg_emit >= 4u) {
                if (pos < write_cap) { d_probe_out[pos] = pi; if (d_build_out) d_build_out[pos] = mb3; }
            }
        }
    }

    BlockReduceAddU64(s_pruned, l_pruned, d_pruned);
    if (l_max_chain > 0u) atomicMax(&d_flags[0], l_max_chain);
    if (l_multi != 0u) atomicOr(&d_flags[1], 1u);
    if (l_ovf != 0u) atomicOr(&d_flags[2], 1u);
}

// Single-pass direct bitmask output kernel for J4/J6 SEMI/ANTI joins (0 intermediate arrays,
// 0 ExclusiveSum, 0 SelectFlagged, ROCm wave32/wave64 portable).
template <bool kCoopSkew>
__global__ void ProbeHashBitmaskKernel(const JoinKeysBundleDev *kb, const ResidualBundleDev *rb,
                                       BloomPushdownDev bp, const uint32_t *d_bkt_offsets,
                                       const JoinHashSlot16 *d_entries, uint64_t cap_mask,
                                       uint64_t probe_rows, int32_t join_kind,
                                       uint32_t skew_threshold, uint64_t *d_bitmask_out,
                                       uint32_t *d_flags, unsigned long long *d_pruned,
                                       unsigned long long *d_out_cnt) {
    __shared__ uint32_t s_w32[8u];
    __shared__ uint64_t s_red[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const unsigned ws = WarpSizeRuntime();
    const unsigned lane = LaneId();
    const unsigned wid = tid / ws;
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    const uint64_t total_words = (probe_rows + 63ULL) >> 6u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    uint32_t l_max_chain = 0u, l_ovf = 0u;
    uint64_t l_pruned = 0ULL, l_out = 0ULL;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < probe_rows;
         blk += block_stride) {
        const uint64_t p = blk + tid;
        const bool active = (p < probe_rows);
        uint64_t ph = 0ULL;
        uint32_t beg = 0u, end = 0u;
        bool matched = false;
        bool is_heavy = false;

        if (active) {
            bool null_reject = false;
            ph = tenzza::join::codec::HashMultiKeyRow(kb->equi_probe, kb->num_equi,
                                                      kb->equi_ndf_mask, p, null_reject);
            if (!null_reject) {
                if (IsBloomOrZoneMapPruned(*kb, bp, p, ph, ProbeHasAnyNullEqui(*kb, p))) {
                    ++l_pruned;
                } else {
                    const uint64_t slot = ph & cap_mask;
                    beg = d_bkt_offsets[slot];
                    end = d_bkt_offsets[slot + 1ULL];
                    const uint32_t clen = end - beg;
                    if (clen > l_max_chain) l_max_chain = clen;
                    if constexpr (kCoopSkew) {
                        if (clen >= skew_threshold) is_heavy = true;
                    }
                    if (!is_heavy && clen > 0u) {
                        bool ovf = false;
                        for (uint32_t idx = beg; idx < end; ++idx) {
                            const JoinHashSlot16 e = d_entries[idx];
                            if (e.hash64 != ph ||
                                !tenzza::join::codec::VerifyJoinRowPairExact(
                                    kb->equi_build, e.build_row_id, kb->equi_probe, p,
                                    kb->num_equi, kb->equi_ndf_mask)) {
                                continue;
                            }
                            if (EvalNonEquiAndResidual(*kb, rb, e.build_row_id, p, ovf) == 1) {
                                matched = true;
                                break;
                            }
                        }
                        if (ovf) l_ovf = 1u;
                    }
                }
            }
        }

        if constexpr (kCoopSkew) {
            SubgroupMask hmask = WarpBallot(is_heavy);
            while (hmask != 0) {
                const unsigned sl = WarpFfsZero(hmask);
                hmask &= (hmask - 1);
                const uint64_t hp = WarpShflU64(p, static_cast<int>(sl));
                const uint64_t h_hash = WarpShflU64(ph, static_cast<int>(sl));
                const uint32_t h_beg = WarpShflU32(beg, static_cast<int>(sl));
                const uint32_t h_end = WarpShflU32(end, static_cast<int>(sl));
                bool found = false, ovf = false;
                for (uint32_t base = h_beg; base < h_end; base += ws) {
                    const uint32_t idx = base + lane;
                    bool m = false;
                    if (idx < h_end) {
                        const JoinHashSlot16 e = d_entries[idx];
                        if (e.hash64 == h_hash &&
                            tenzza::join::codec::VerifyJoinRowPairExact(
                                kb->equi_build, e.build_row_id, kb->equi_probe, hp, kb->num_equi,
                                kb->equi_ndf_mask) &&
                            EvalNonEquiAndResidual(*kb, rb, e.build_row_id, hp, ovf) == 1) {
                            m = true;
                        }
                    }
                    if (WarpBallot(m) != 0) {
                        found = true;
                        break;
                    }
                }
                if (ovf) l_ovf = 1u;
                if (lane == sl) matched = found;
            }
        }

        const bool keep = active && (matched == is_semi);
        const SubgroupMask km = WarpBallot(keep);
        if (ws == 64u) {
            if (lane == 0u) {
                const uint64_t w_idx = (blk >> 6u) + static_cast<uint64_t>(wid);
                if (w_idx < total_words) {
                    const uint64_t word = static_cast<uint64_t>(km);
                    d_bitmask_out[w_idx] = word;
                    l_out += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(word)));
                }
            }
        } else {
            if (lane == 0u) s_w32[wid] = static_cast<uint32_t>(km);
            __syncthreads();
            if (tid < 4u) {
                const uint64_t w_idx = (blk >> 6u) + static_cast<uint64_t>(tid);
                if (w_idx < total_words) {
                    const uint64_t word =
                        static_cast<uint64_t>(s_w32[tid * 2u]) |
                        (static_cast<uint64_t>(s_w32[tid * 2u + 1u]) << 32u);
                    d_bitmask_out[w_idx] = word;
                    l_out += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(word)));
                }
            }
            __syncthreads();
        }
    }

    BlockReduceAddU64(s_red, l_out, d_out_cnt);
    __syncthreads();
    BlockReduceAddU64(s_red, l_pruned, d_pruned);
    if (l_max_chain > 0u) atomicMax(&d_flags[0], l_max_chain);
    if (l_ovf != 0u) atomicOr(&d_flags[2], 1u);
}

// ---------------------------------------------------------------------------
// J5 Kernels: Sort-Range Binary Search & Bounded GPU Nested-Loop Join
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t BoundU64(const uint64_t *arr, uint32_t n, uint64_t t, bool upper) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (upper ? (arr[mid] <= t) : (arr[mid] < t)) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void ComputeRangeBounds(const uint64_t *sb, uint32_t n, uint64_t pk,
                                                   uint8_t op, uint32_t &lo0, uint32_t &hi0,
                                                   uint32_t &lo1, uint32_t &hi1) {
    lo0 = hi0 = lo1 = hi1 = 0u;
    switch (op) {
    case TENZZA_JOIN_CMP_LT:  lo0 = BoundU64(sb, n, pk, true);  hi0 = n; break;
    case TENZZA_JOIN_CMP_LE:  lo0 = BoundU64(sb, n, pk, false); hi0 = n; break;
    case TENZZA_JOIN_CMP_GT:  lo0 = 0u; hi0 = BoundU64(sb, n, pk, false); break;
    case TENZZA_JOIN_CMP_GE:  lo0 = 0u; hi0 = BoundU64(sb, n, pk, true);  break;
    case TENZZA_JOIN_CMP_EQ:  lo0 = BoundU64(sb, n, pk, false); hi0 = BoundU64(sb, n, pk, true); break;
    case TENZZA_JOIN_CMP_NEQ:
        lo0 = 0u; hi0 = BoundU64(sb, n, pk, false);
        lo1 = BoundU64(sb, n, pk, true); hi1 = n;
        break;
    default: break;
    }
}


__device__ inline int8_t EvalOtherKeysAndResidual(const JoinKeysBundleDev &kb,
                                                  const ResidualBundleDev *rb, uint32_t skip_k,
                                                  uint64_t brow, uint64_t prow, bool &ovf) {
    int8_t acc = 1;
    for (uint32_t k = 0u; k < kb.num_all; ++k) {
        if (k == skip_k) continue;
        acc = SqlAnd3Val(acc, CompareKeyPair3Val(kb.all_build[k], brow, kb.all_probe[k], prow,
                                                 kb.all_ops[k], kb.all_ndf[k] != 0u));
        if (acc == 0) return int8_t{0};
    }
    if (rb != nullptr && rb->active != 0u) acc = SqlAnd3Val(acc, EvalResidualPair(*rb, brow, prow, ovf));
    return acc;
}

template <bool kScatter>
__global__ void RangeOrNljKernel(const JoinKeysBundleDev *kb, const ResidualBundleDev *rb,
                                 bool use_range, uint32_t pkey, const uint64_t *d_sbk,
                                 const uint32_t *d_sbr, uint32_t n_vb, uint64_t build_rows,
                                 uint64_t probe_rows, int32_t join_kind, uint64_t *d_cnt_or_off,
                                 int32_t *d_semi_first, uint32_t *d_bmatched, uint32_t *d_flags,
                                 int32_t *d_p_out, int32_t *d_b_out) {
    const bool uncond = (!use_range) && (kb->num_all == 0u) && (rb == nullptr || rb->active == 0u);
    const bool simple1 = use_range && (kb->num_all == 1u) && (rb == nullptr || rb->active == 0u);
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI), is_anti = (join_kind == TENZZA_JOIN_ANTI);
    const bool is_single = (join_kind == TENZZA_JOIN_SINGLE);
    const bool emit_unm = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL || is_single);
    uint32_t l_multi = 0u, l_ovf = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride) {
        uint64_t out_base = 0ULL;
        if constexpr (kScatter) {
            out_base = d_cnt_or_off[p];
            if (d_cnt_or_off[p + 1ULL] == out_base) continue;
        }
        uint64_t mcnt = 0ULL;
        int32_t first_b = -1;
        auto on_match = [&](uint32_t brow) -> bool {
            if constexpr (kScatter) {
                d_p_out[out_base + mcnt] = static_cast<int32_t>(p);
                d_b_out[out_base + mcnt] = static_cast<int32_t>(brow);
                ++mcnt;
                return false;
            } else {
                if (mcnt == 0ULL) first_b = static_cast<int32_t>(brow);
                ++mcnt;
                MarkBitAtomic(d_bmatched, brow);
                if (is_semi || is_anti) return true;
                if (is_single && mcnt > 1ULL) { l_multi = 1u; return true; }
                return false;
            }
        };

        if (use_range) {
            const JoinKeyColumnDevice &pc = kb->all_probe[pkey];
            if (tenzza::join::codec::KeyRowIsValid(pc, p) && n_vb > 0u) {
                uint32_t lo0, hi0, lo1, hi1;
                ComputeRangeBounds(d_sbk, n_vb, EncodeSortableU64(pc, p), kb->all_ops[pkey],
                                   lo0, hi0, lo1, hi1);
                if (!kScatter && simple1 && !d_bmatched) {
                    const uint64_t c0 = hi0 - lo0, c1 = hi1 - lo1;
                    mcnt = c0 + c1;
                    if (c0 > 0ULL) first_b = static_cast<int32_t>(d_sbr[lo0]);
                    else if (c1 > 0ULL) first_b = static_cast<int32_t>(d_sbr[lo1]);
                    if (is_single && mcnt > 1ULL) l_multi = 1u;
                } else {
                    bool ovf = false;
                    auto scan = [&](uint32_t lo, uint32_t hi) {
                        for (uint32_t j = lo; j < hi; ++j) {
                            const uint32_t brow = d_sbr[j];
                            if ((simple1 || EvalOtherKeysAndResidual(*kb, rb, pkey, brow, p, ovf) == 1) &&
                                on_match(brow)) return true;
                        }
                        return false;
                    };
                    if (!scan(lo0, hi0)) (void)scan(lo1, hi1);
                    if (ovf) l_ovf = 1u;
                }
            }
        } else if (!kScatter && uncond) {
            mcnt = build_rows;
            if (build_rows > 0ULL) first_b = 0;
            if (is_single && mcnt > 1ULL) l_multi = 1u;
            if (d_bmatched && p == 0ULL) {
                for (uint64_t b = 0ULL; b < build_rows; ++b) MarkBitAtomic(d_bmatched, static_cast<uint32_t>(b));
            }
        } else {
            bool ovf = false;
            for (uint64_t b = 0ULL; b < build_rows; ++b) {
                if ((uncond || EvalFullPair3Val(*kb, rb, b, p, ovf) == 1) &&
                    on_match(static_cast<uint32_t>(b))) break;
            }
            if (ovf) l_ovf = 1u;
        }

        if constexpr (kScatter) {
            if (mcnt == 0ULL && emit_unm) { d_p_out[out_base] = static_cast<int32_t>(p); d_b_out[out_base] = -1; }
        } else {
            if (is_semi) {
                d_cnt_or_off[p] = (mcnt > 0ULL) ? 1ULL : 0ULL;
                if (d_semi_first) d_semi_first[p] = first_b;
            } else if (is_anti) {
                d_cnt_or_off[p] = (mcnt == 0ULL) ? 1ULL : 0ULL;
            } else {
                d_cnt_or_off[p] = (mcnt > 0ULL) ? mcnt : (emit_unm ? 1ULL : 0ULL);
            }
        }
    }
    if constexpr (!kScatter) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) d_cnt_or_off[probe_rows] = 0ULL;
        if (l_multi != 0u) atomicOr(&d_flags[1], 1u);
        if (l_ovf != 0u) atomicOr(&d_flags[2], 1u);
    }
}

__global__ void RangeOrNljMarkKernel(const JoinKeysBundleDev *kb, const ResidualBundleDev *rb,
                                     bool use_range, uint32_t pkey, const uint64_t *d_sbk,
                                     const uint32_t *d_sbr, uint32_t n_vb, const uint32_t *d_nbr,
                                     uint32_t n_nb, uint64_t build_rows, uint64_t probe_rows,
                                     uint8_t *d_mvals, uint64_t *d_mvalid, uint32_t *d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const bool global_null = UsesGlobalMarkNull(*kb, rb);
    const bool uncond = (kb->num_all == 0u) && (rb == nullptr || rb->active == 0u);
    const bool simple1 = use_range && (kb->num_all == 1u) && (rb == nullptr || rb->active == 0u);
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t l_ovf = 0u;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < probe_rows; blk += block_stride) {
        const uint64_t p = blk + tid;
        uint8_t vflag = 0u;
        if (p < probe_rows) {
            bool matched = false, saw_unk = false, ovf = false;
            auto scan_all_build = [&]() {
                for (uint64_t b = 0ULL; b < build_rows; ++b) {
                    if (global_null && HasAnyNullEqui(kb->equi_build, kb->num_equi, b)) {
                        saw_unk = true;
                        continue;
                    }
                    const int8_t r = EvalFullPair3Val(*kb, rb, b, p, ovf);
                    if (r == 1) { matched = true; return; }
                    if (r < 0) { saw_unk = true; if (use_range) return; }
                }
            };
            if (build_rows > 0ULL) {
                if (global_null && ProbeHasAnyNullEqui(*kb, p)) {
                    saw_unk = true;
                } else if (!use_range) {
                    if (uncond) matched = true; else scan_all_build();
                } else {
                    const JoinKeyColumnDevice &pc = kb->all_probe[pkey];
                    if (pc.has_nulls && !tenzza::join::codec::KeyRowIsValid(pc, p)) {
                        if (simple1) saw_unk = true; else scan_all_build();
                    } else {
                        if (n_vb > 0u) {
                            uint32_t lo0, hi0, lo1, hi1;
                            ComputeRangeBounds(d_sbk, n_vb, EncodeSortableU64(pc, p), kb->all_ops[pkey], lo0, hi0, lo1, hi1);
                            if (simple1) { matched = (hi0 > lo0) || (hi1 > lo1); }
                            else {
                                auto scan_m = [&](uint32_t lo, uint32_t hi) {
                                    for (uint32_t j = lo; j < hi; ++j) {
                                        const int8_t r = EvalOtherKeysAndResidual(*kb, rb, pkey, d_sbr[j], p, ovf);
                                        if (r == 1) { matched = true; return true; }
                                        if (r < 0) saw_unk = true;
                                    }
                                    return false;
                                };
                                if (!scan_m(lo0, hi0)) (void)scan_m(lo1, hi1);
                            }
                        }
                        if (!matched && !saw_unk && n_nb > 0u) {
                            if (simple1 || global_null) saw_unk = true;
                            else {
                                for (uint32_t ni = 0u; ni < n_nb; ++ni) {
                                    const int8_t r = EvalFullPair3Val(*kb, rb, d_nbr[ni], p, ovf);
                                    if (r == 1) { matched = true; break; }
                                    if (r < 0) { saw_unk = true; break; }
                                }
                            }
                        }
                    }
                }
            }
            if (ovf) l_ovf = 1u;
            d_mvals[p] = matched ? 1u : 0u;
            vflag = (matched || !saw_unk) ? 1u : 0u;
        }
        PackBlockValidBits(s_valid, vflag, blk, probe_rows, d_mvalid);
    }
    if (l_ovf != 0u) atomicOr(&d_flags[2], 1u);
}


inline uint64_t ResolveEffectiveCapacity(const TenzzaJoinPlanDesc *plan, const TenzzaJoinResultDesc *r) {
    uint64_t cap = r->capacity_pairs;
    if (plan->max_output_pairs > 0ULL && (cap == 0ULL || plan->max_output_pairs < cap)) {
        cap = plan->max_output_pairs;
    }
    return cap;
}


__device__ __forceinline__ uint64_t SpecUpperBoundU64(const uint64_t *__restrict__ arr,
                                                      uint64_t n, uint64_t target) {
    uint64_t lo = 0ULL, hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (arr[mid] <= target) lo = mid + 1ULL;
        else hi = mid;
    }
    return lo;
}

__global__ void SpecReduceMaxU32Kernel(const uint32_t *__restrict__ d_src, uint64_t n,
                                       uint32_t *__restrict__ d_max_out) {
    __shared__ uint32_t s_max[kBlockThreads];
    uint32_t local = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t v = d_src[i];
        if (v > local) local = v;
    }
    const uint32_t tid = threadIdx.x;
    s_max[tid] = local;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_max[0] > 0u) atomicMax(d_max_out, s_max[0]);
}

__global__ void SpecExtractCsrBuildIdsKernel(const JoinKeysBundleDev *kb,
                                             const uint32_t *__restrict__ d_bkt_off,
                                             const JoinHashSlot16 *__restrict__ d_entries,
                                             uint64_t cap_mask,
                                             uint32_t total_entries,
                                             bool check_coll,
                                             int32_t *__restrict__ d_csr_brows,
                                             uint32_t *__restrict__ d_any_coll) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         idx < total_entries; idx += stride) {
        const JoinHashSlot16 e = d_entries[idx];
        d_csr_brows[idx] = static_cast<int32_t>(e.build_row_id);
        if (check_coll) {
            const uint32_t beg = d_bkt_off[e.hash64 & cap_mask];
            if (static_cast<uint32_t>(idx) != beg) {
                const JoinHashSlot16 rep = d_entries[beg];
                if (rep.hash64 != e.hash64 ||
                    !tenzza::join::codec::VerifyJoinRowPairExact(
                        kb->equi_build, rep.build_row_id, kb->equi_build, e.build_row_id,
                        kb->num_equi, kb->equi_ndf_mask)) {
                    atomicOr(d_any_coll, 1u);
                }
            }
        }
    }
}

template <bool kPureEqui>
__global__ void SpecSkewCountKernel(const JoinKeysBundleDev *kb, BloomPushdownDev bp,
                                    const uint32_t *__restrict__ d_bkt_off,
                                    const JoinHashSlot16 *__restrict__ d_entries,
                                    uint64_t cap_mask, uint64_t probe_rows, int32_t join_kind,
                                    uint32_t *__restrict__ d_slot_hit_bits,
                                    unsigned long long *d_pruned,
                                    uint64_t *__restrict__ d_counts,
                                    uint32_t *__restrict__ d_start_slots) {
    __shared__ uint64_t s_pruned[kBlockThreads];
    const bool emit_unm = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL);
    uint64_t l_pruned = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride) {
        bool null_reject = false;
        const uint64_t ph = tenzza::join::codec::HashMultiKeyRow(
            kb->equi_probe, kb->num_equi, kb->equi_ndf_mask, p, null_reject);
        uint32_t beg = 0u, end = 0u;
        bool matched_slot = false;
        uint64_t slot = 0ULL;
        if (!null_reject) {
            if (IsBloomOrZoneMapPruned(*kb, bp, p, ph, ProbeHasAnyNullEqui(*kb, p))) {
                ++l_pruned;
            } else {
                slot = ph & cap_mask;
                beg = d_bkt_off[slot];
                end = d_bkt_off[slot + 1ULL];
                if (end > beg) {
                    if constexpr (kPureEqui) {
                        const JoinHashSlot16 rep = d_entries[beg];
                        matched_slot =
                            (rep.hash64 == ph) &&
                            tenzza::join::codec::VerifyJoinRowPairExact(
                                kb->equi_build, rep.build_row_id, kb->equi_probe, p,
                                kb->num_equi, kb->equi_ndf_mask);
                    } else {
                        matched_slot = true;
                    }
                }
            }
        }
        if (matched_slot) {
            d_counts[p] = static_cast<uint64_t>(end - beg);
            d_start_slots[p] = beg;
            if constexpr (kPureEqui) {
                if (d_slot_hit_bits != nullptr) {
                    const uint32_t wi = static_cast<uint32_t>(slot >> 5u);
                    const uint32_t bit = 1u << static_cast<uint32_t>(slot & 31u);
                    if ((d_slot_hit_bits[wi] & bit) == 0u) atomicOr(&d_slot_hit_bits[wi], bit);
                }
            }
        } else {
            d_counts[p] = (kPureEqui && emit_unm) ? 1ULL : 0ULL;
            d_start_slots[p] = tenzza::join::skew_expand::kNullSlotSentinel;
        }
    }
    BlockReduceAddU64(s_pruned, l_pruned, d_pruned);
}

__global__ void SpecMarkBuildMatchedFromSlotHitsKernel(const JoinHashSlot16 *__restrict__ d_entries,
                                                       uint64_t cap_mask,
                                                       uint32_t total_entries,
                                                       const uint32_t *__restrict__ d_slot_hit_bits,
                                                       uint32_t *__restrict__ d_bmatched) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         idx < total_entries; idx += stride) {
        const JoinHashSlot16 e = d_entries[idx];
        const uint64_t slot = e.hash64 & cap_mask;
        if (((d_slot_hit_bits[slot >> 5u] >> static_cast<uint32_t>(slot & 31u)) & 1u) != 0u) {
            MarkBitAtomic(d_bmatched, e.build_row_id);
        }
    }
}

__global__ void SpecSkewCandidateMergePathKernel(const JoinKeysBundleDev *kb,
                                                 const ResidualBundleDev *rb,
                                                 const JoinHashSlot16 *__restrict__ d_entries,
                                                 uint64_t probe_rows,
                                                 const uint64_t *__restrict__ d_cand_offsets,
                                                 const uint32_t *__restrict__ d_probe_start_slots,
                                                 uint64_t total_cands,
                                                 uint64_t write_cap,
                                                 uint32_t *__restrict__ d_bmatched,
                                                 uint32_t *__restrict__ d_pmatched,
                                                 uint32_t *__restrict__ d_flags,
                                                 unsigned long long *d_write_pos,
                                                 int32_t *__restrict__ d_probe_out,
                                                 int32_t *__restrict__ d_build_out) {
    constexpr uint32_t kTile = tenzza::join::skew_expand::kMergePathTileItems;
    constexpr uint32_t kSmemCap = tenzza::join::skew_expand::kMergePathSmemOffsCap;
    __shared__ uint64_t s_offs[kSmemCap];
    __shared__ uint64_t s_p_beg, s_p_end, s_base_off;
    __shared__ uint32_t s_start_slot;
    __shared__ uint32_t s_wsum[8];
    __shared__ unsigned long long s_base;

    const uint32_t tid = threadIdx.x;
    const unsigned ws = WarpSizeRuntime();
    const unsigned lane = LaneId();
    const unsigned wid = tid / ws;
    const unsigned nwarps = kBlockThreads / ws;
    uint32_t l_ovf = 0u;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kTile;

    for (uint64_t tile_beg = static_cast<uint64_t>(blockIdx.x) * kTile; tile_beg < total_cands;
         tile_beg += tile_stride) {
        const uint64_t rem = total_cands - tile_beg;
        const uint32_t tile_n = (rem < kTile) ? static_cast<uint32_t>(rem) : kTile;
        if (tid == 0u) {
            const uint64_t ub0 = SpecUpperBoundU64(d_cand_offsets, probe_rows, tile_beg);
            const uint64_t pb = (ub0 > 0ULL) ? (ub0 - 1ULL) : 0ULL;
            s_p_beg = pb;
            s_base_off = d_cand_offsets[pb];
            s_start_slot = d_probe_start_slots[pb];
        }
        if (tid == 1u) {
            const uint64_t ub1 =
                SpecUpperBoundU64(d_cand_offsets, probe_rows, tile_beg + tile_n - 1ULL);
            s_p_end = (ub1 > 0ULL) ? (ub1 - 1ULL) : 0ULL;
        }
        __syncthreads();
        const uint64_t p_beg = s_p_beg, p_end = s_p_end;
        const uint64_t span = p_end - p_beg + 1ULL;
        const bool use_smem = (p_beg < p_end) && (span <= kSmemCap);
        if (use_smem) {
            for (uint32_t j = tid; j < static_cast<uint32_t>(span); j += kBlockThreads) {
                s_offs[j] = d_cand_offsets[p_beg + j];
            }
            __syncthreads();
        }
        for (uint32_t sub = 0u; sub < tile_n; sub += kBlockThreads) {
            uint32_t my_emit = 0u;
            int32_t out_p = -1, out_b = -1;
            const uint32_t i = sub + tid;
            if (i < tile_n) {
                const uint64_t cidx = tile_beg + i;
                uint64_t prow = p_beg, local_k = 0ULL;
                uint32_t start_slot = s_start_slot;
                if (p_beg == p_end) {
                    local_k = cidx - s_base_off;
                } else if (use_smem) {
                    const uint64_t ub = SpecUpperBoundU64(s_offs, span, cidx);
                    const uint64_t lp = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    prow = p_beg + lp;
                    local_k = cidx - s_offs[lp];
                    start_slot = d_probe_start_slots[prow];
                } else {
                    const uint64_t ub = SpecUpperBoundU64(d_cand_offsets + p_beg, span, cidx);
                    const uint64_t lp = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    prow = p_beg + lp;
                    local_k = cidx - d_cand_offsets[prow];
                    start_slot = d_probe_start_slots[prow];
                }
                if (start_slot != tenzza::join::skew_expand::kNullSlotSentinel) {
                    const JoinHashSlot16 e =
                        d_entries[static_cast<uint64_t>(start_slot) + local_k];
                    bool ovf = false;
                    if (tenzza::join::codec::VerifyJoinRowPairExact(
                            kb->equi_build, e.build_row_id, kb->equi_probe, prow, kb->num_equi,
                            kb->equi_ndf_mask) &&
                        EvalNonEquiAndResidual(*kb, rb, e.build_row_id, prow, ovf) == 1) {
                        my_emit = 1u;
                        out_p = static_cast<int32_t>(prow);
                        out_b = static_cast<int32_t>(e.build_row_id);
                        MarkBitAtomic(d_bmatched, e.build_row_id);
                        if (d_pmatched != nullptr) MarkBitAtomic(d_pmatched, static_cast<uint32_t>(prow));
                    }
                    if (ovf) l_ovf = 1u;
                }
            }
            const uint32_t inc = WarpInclScanU32(my_emit, lane, ws);
            if (lane == ws - 1u) s_wsum[wid] = inc;
            __syncthreads();
            if (tid == 0u) {
                uint32_t run = 0u;
                for (unsigned w = 0u; w < nwarps; ++w) {
                    const uint32_t x = s_wsum[w];
                    s_wsum[w] = run;
                    run += x;
                }
                s_base = run ? atomicAdd(d_write_pos, static_cast<unsigned long long>(run)) : 0ULL;
            }
            __syncthreads();
            const uint64_t pos = static_cast<uint64_t>(s_base) + (inc - my_emit) + s_wsum[wid];
            if (my_emit != 0u && pos < write_cap) {
                d_probe_out[pos] = out_p;
                if (d_build_out) d_build_out[pos] = out_b;
            }
            __syncthreads();
        }
    }
    if (l_ovf != 0u) atomicOr(&d_flags[2], 1u);
}

__global__ void SpecEmitUnmatchedProbesKernel(uint64_t probe_rows,
                                              const uint32_t *__restrict__ d_pmatched,
                                              uint64_t write_cap,
                                              unsigned long long *d_write_pos,
                                              int32_t *__restrict__ d_probe_out,
                                              int32_t *__restrict__ d_build_out) {
    __shared__ uint32_t s_wsum[8];
    __shared__ unsigned long long s_base;
    const uint32_t tid = threadIdx.x;
    const unsigned ws = WarpSizeRuntime();
    const unsigned lane = LaneId();
    const unsigned wid = tid / ws;
    const unsigned nwarps = kBlockThreads / ws;
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t pb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; pb < alim;
         pb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t p = pb + tid;
        const bool um =
            (p < probe_rows) &&
            (((d_pmatched[p >> 5u] >> static_cast<uint32_t>(p & 31u)) & 1u) == 0u);
        const uint32_t v = um ? 1u : 0u;
        const uint32_t inc = WarpInclScanU32(v, lane, ws);
        if (lane == ws - 1u) s_wsum[wid] = inc;
        __syncthreads();
        if (tid == 0u) {
            uint32_t run = 0u;
            for (unsigned w = 0u; w < nwarps; ++w) {
                const uint32_t x = s_wsum[w];
                s_wsum[w] = run;
                run += x;
            }
            s_base = run ? atomicAdd(d_write_pos, static_cast<unsigned long long>(run)) : 0ULL;
        }
        __syncthreads();
        const uint64_t pos = static_cast<uint64_t>(s_base) + (inc - v) + s_wsum[wid];
        if (um && pos < write_cap) {
            d_probe_out[pos] = static_cast<int32_t>(p);
            if (d_build_out) d_build_out[pos] = -1;
        }
        __syncthreads();
    }
}

int32_t ExecuteHashSpecJoin(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                            const BloomPushdownDev &bp_h, uint64_t build_rows, uint64_t probe_rows,
                            int32_t join_kind, int32_t variant, uint32_t skew_threshold,
                            uint64_t effective_cap, uint64_t vram_budget_bytes, bool bitmask_out,
                            TenzzaJoinResultDesc *res, int32_t device_id) {
    if (build_rows > UINT32_MAX || probe_rows > UINT32_MAX) return TENZZA_JOIN_ERR_UNSUPPORTED;
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK), is_semi = (join_kind == TENZZA_JOIN_SEMI),
               is_anti = (join_kind == TENZZA_JOIN_ANTI), coop = (variant == TENZZA_JOIN_VARIANT_J6_SKEW_COOP);
    const bool track_null_rows = is_mark && !UsesGlobalMarkNull(kb_h, &rb_h);
    const bool need_bm = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    if (is_mark && !res->d_mark_values_out) return TENZZA_JOIN_ERR_INVALID_ARG;
    if (bitmask_out && !res->d_mark_valid_bits_out) return TENZZA_JOIN_ERR_INVALID_ARG;

    const uint64_t cap = tenzza::join::core::NextPow2(build_rows * 2ULL, 16ULL), cap_mask = cap - 1ULL;
    const size_t cap1 = static_cast<size_t>(cap + 1ULL);
    size_t t_bkt = 0u, extra_dev = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, t_bkt, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), cap1, nullptr))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const bool probe_only = !bitmask_out && variant == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM &&
        (is_semi || is_anti) && probe_rows <= static_cast<uint64_t>(INT32_MAX) &&
        effective_cap >= probe_rows && res->d_probe_row_ids_out && !res->d_build_row_ids_out;
    const bool use_single_pass = !is_mark && !probe_only;
    if (!AddRegion(extra_dev, cap1, sizeof(uint32_t)) || !AddRegion(extra_dev, cap1, sizeof(uint32_t)) ||
        !AddRegion(extra_dev, static_cast<size_t>(cap), sizeof(uint32_t)) ||
        !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint64_t)) ||
        !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(JoinHashSlot16)) ||
        (track_null_rows && !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t))) ||
        (use_single_pass && !AddRegion(extra_dev, 1u, sizeof(unsigned long long)))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    tenzza::runtime::arena_pool::ExecSlotLease sc;
    BumpAlloc ba(nullptr, 0u);
    TwoPassCommonBufs c{};
    const int32_t crc = PrepareTwoPassCommon(kb_h, rb_h, build_rows, probe_rows, join_kind, true,
                                             t_bkt, extra_dev, sc, fence, ba, c, device_id,
                                             probe_only, use_single_pass);
    if (crc != TENZZA_JOIN_OK) return crc;
    hipStream_t stream = sc.stream();

    auto *d_bkt_cnt = ba.Alloc<uint32_t>(cap1);
    auto *d_bkt_off = ba.Alloc<uint32_t>(cap1);
    auto *d_bkt_cur = ba.Alloc<uint32_t>(static_cast<size_t>(cap));
    auto *d_bhashes = ba.Alloc<uint64_t>(static_cast<size_t>(build_rows));
    auto *d_entries = ba.Alloc<JoinHashSlot16>(static_cast<size_t>(build_rows));
    uint32_t *d_null_b = track_null_rows ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    unsigned long long *d_write_pos = use_single_pass ? ba.Alloc<unsigned long long>(1u) : nullptr;
    if (!d_bkt_cnt || !d_bkt_off || !d_bkt_cur || !d_bhashes || !d_entries ||
        (track_null_rows && !d_null_b) || (use_single_pass && !d_write_pos)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    if (use_single_pass &&
        HipFail(hipMemsetAsync(d_write_pos, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const int32_t brc = BuildCsrHashTable(
        c.d_kb, build_rows, cap, cap_mask, is_mark, d_bkt_cnt, d_bkt_off, d_bkt_cur, d_bhashes,
        d_entries, d_null_b, &c.d_flags[3], c.d_temp, c.temp_alloc, stream);
    if (brc != TENZZA_JOIN_OK) return brc;
    const uint32_t pgrid = GridBlocksFor(probe_rows);

    if (is_mark) {
        ProbeHashMarkKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, d_null_b,
            build_rows, probe_rows, res->d_mark_values_out, res->d_mark_valid_bits_out, c.d_flags,
            c.d_pruned);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(c.h_meta->flags, c.d_flags, sizeof(uint32_t) * 5u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&c.h_meta->pruned, c.d_pruned, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        res->executed_variant = variant;
        res->max_chain_len_observed = c.h_meta->flags[0];
        res->bloom_pruned_rows = static_cast<uint64_t>(c.h_meta->pruned);
        res->out_match_count = probe_rows;
        return (c.h_meta->flags[2] != 0u) ? TENZZA_JOIN_ERR_EXPR_OVERFLOW : TENZZA_JOIN_OK;
    }

    if (bitmask_out) {
        if (coop) {
            ProbeHashBitmaskKernel<true><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                skew_threshold, res->d_mark_valid_bits_out, c.d_flags, c.d_pruned, d_write_pos);
        } else {
            ProbeHashBitmaskKernel<false><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                skew_threshold, res->d_mark_valid_bits_out, c.d_flags, c.d_pruned, d_write_pos);
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(c.h_meta->flags, c.d_flags, sizeof(uint32_t) * 5u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&c.h_meta->total_probe_out, d_write_pos,
                                   sizeof(unsigned long long), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&c.h_meta->pruned, c.d_pruned, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        res->executed_variant = variant;
        res->max_chain_len_observed = c.h_meta->flags[0];
        res->bloom_pruned_rows = static_cast<uint64_t>(c.h_meta->pruned);
        res->out_match_count = c.h_meta->total_probe_out;
        return (c.h_meta->flags[2] != 0u) ? TENZZA_JOIN_ERR_EXPR_OVERFLOW : TENZZA_JOIN_OK;
    }

    if (probe_only) {
        ProbeHashKernel<false, false><<<pgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
            skew_threshold, c.d_keep, nullptr, nullptr, c.d_flags, c.d_pruned, nullptr, nullptr);
        size_t select_bytes = c.temp_alloc;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::SelectFlagged(c.d_temp, select_bytes, ProbeRowIterator(0),
                c.d_keep, res->d_probe_row_ids_out, c.d_flags + 4u,
                static_cast<size_t>(probe_rows), stream)) ||
            HipFail(hipMemcpyAsync(c.h_meta->flags, c.d_flags, sizeof(c.h_meta->flags),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&c.h_meta->pruned, c.d_pruned, sizeof(c.h_meta->pruned),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        res->executed_variant = variant;
        res->max_chain_len_observed = c.h_meta->flags[0];
        res->bloom_pruned_rows = static_cast<uint64_t>(c.h_meta->pruned);
        res->out_match_count = c.h_meta->flags[4];
        return c.h_meta->flags[2] ? TENZZA_JOIN_ERR_EXPR_OVERFLOW : TENZZA_JOIN_OK;
    }

    const uint64_t write_cap =
        (res->d_probe_row_ids_out != nullptr &&
         (is_semi || is_anti || res->d_build_row_ids_out != nullptr))
            ? effective_cap
            : 0ULL;
    const bool eligible_merge_path =
        (join_kind == TENZZA_JOIN_INNER || join_kind == TENZZA_JOIN_LEFT ||
         join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL) &&
        build_rows > skew_threshold;
    if (eligible_merge_path) {
        SpecReduceMaxU32Kernel<<<GridBlocksFor(cap), kBlockThreads, 0, stream>>>(
            d_bkt_cnt, cap, &c.d_flags[0]);
        uint32_t h_max_bkt = 0u, h_total_entries = 0u;
        if (!HipFail(hipGetLastError()) &&
            !HipFail(hipMemcpyAsync(&h_max_bkt, &c.d_flags[0], sizeof(uint32_t),
                                    hipMemcpyDeviceToHost, stream)) &&
            !HipFail(hipMemcpyAsync(&h_total_entries, &d_bkt_off[cap], sizeof(uint32_t),
                                    hipMemcpyDeviceToHost, stream)) &&
            !HipFail(hipStreamSynchronize(stream)) && h_max_bkt > skew_threshold) {
            size_t scan_p_tb = 0u;
            if (!HipFail(tenzza::runtime::prim::ExclusiveSum(
                    nullptr, scan_p_tb, static_cast<const uint64_t *>(nullptr),
                    static_cast<uint64_t *>(nullptr), static_cast<size_t>(probe_rows + 1ULL),
                    nullptr))) {
                const size_t scan_tb = std::max<size_t>(256u, scan_p_tb);
                const bool is_left_or_full =
                    (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL);
                const uint64_t hit_w = (cap + 31ULL) >> 5u;
                const uint64_t pm_w = (probe_rows + 31ULL) >> 5u;
                const uint64_t est_sc =
                    (probe_rows + 1ULL) * 20ULL + static_cast<uint64_t>(h_total_entries) * 4ULL +
                    static_cast<uint64_t>(scan_tb) + (hit_w + pm_w) * 4ULL + 1024ULL;
                if (tenzza::join::skew_expand::CheckSkewScratchFitsBudget(
                        est_sc, vram_budget_bytes, device_id)) {
                    tenzza::runtime::StreamScopedDeviceBuf buf_pcnt(device_id, stream);
                    tenzza::runtime::StreamScopedDeviceBuf buf_poff(device_id, stream);
                    tenzza::runtime::StreamScopedDeviceBuf buf_pslot(device_id, stream);
                    tenzza::runtime::StreamScopedDeviceBuf buf_scan(device_id, stream);
                    tenzza::runtime::StreamScopedDeviceBuf buf_csrb(device_id, stream);
                    tenzza::runtime::StreamScopedDeviceBuf buf_aux(device_id, stream);
                    tenzza::runtime::StreamScopedDeviceBuf buf_coll(device_id, stream);
                    const bool try_pure = (kb_h.num_non_equi == 0u && rb_h.active == 0u);
                    const uint64_t aux_w = std::max<uint64_t>(need_bm ? hit_w : 0ULL,
                                                              is_left_or_full ? pm_w : 0ULL);
                    if (buf_pcnt.Alloc((probe_rows + 1ULL) * sizeof(uint64_t)) &&
                        buf_poff.Alloc((probe_rows + 1ULL) * sizeof(uint64_t)) &&
                        buf_pslot.Alloc(probe_rows * sizeof(uint32_t)) &&
                        buf_scan.Alloc(scan_tb) &&
                        (!try_pure || h_total_entries == 0u ||
                         buf_csrb.Alloc(static_cast<uint64_t>(h_total_entries) * sizeof(int32_t))) &&
                        (aux_w == 0ULL || buf_aux.Alloc(aux_w * sizeof(uint32_t))) &&
                        buf_coll.Alloc(sizeof(uint32_t))) {
                        auto *d_pcnt = buf_pcnt.As<uint64_t>();
                        auto *d_poff = buf_poff.As<uint64_t>();
                        auto *d_pslot = buf_pslot.As<uint32_t>();
                        auto *d_coll = buf_coll.As<uint32_t>();
                        if (HipFail(hipMemsetAsync(d_pcnt + probe_rows, 0, sizeof(uint64_t), stream)) ||
                            HipFail(hipMemsetAsync(d_coll, 0, sizeof(uint32_t), stream)) ||
                            (aux_w > 0ULL &&
                             HipFail(hipMemsetAsync(buf_aux.ptr, 0, aux_w * sizeof(uint32_t), stream)))) {
                            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        }
                        uint32_t h_coll = try_pure ? 0u : 1u;
                        if (try_pure && h_total_entries > 0u) {
                            SpecExtractCsrBuildIdsKernel
                                <<<GridBlocksFor(h_total_entries), kBlockThreads, 0, stream>>>(
                                    c.d_kb, d_bkt_off, d_entries, cap_mask, h_total_entries, true,
                                    buf_csrb.As<int32_t>(), d_coll);
                            if (HipFail(hipGetLastError()) ||
                                HipFail(hipMemcpyAsync(&h_coll, d_coll, sizeof(uint32_t),
                                                       hipMemcpyDeviceToHost, stream)) ||
                                HipFail(hipStreamSynchronize(stream))) {
                                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                            }
                        }
                        if (try_pure && h_coll == 0u) {
                            SpecSkewCountKernel<true><<<pgrid, kBlockThreads, 0, stream>>>(
                                c.d_kb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                                need_bm ? buf_aux.As<uint32_t>() : nullptr, c.d_pruned, d_pcnt,
                                d_pslot);
                            size_t exec_tb = scan_tb;
                            if (HipFail(hipGetLastError()) ||
                                HipFail(tenzza::runtime::prim::ExclusiveSum(
                                    buf_scan.ptr, exec_tb, d_pcnt, d_poff,
                                    static_cast<size_t>(probe_rows + 1ULL), stream))) {
                                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                            }
                            if (need_bm && h_total_entries > 0u) {
                                SpecMarkBuildMatchedFromSlotHitsKernel
                                    <<<GridBlocksFor(h_total_entries), kBlockThreads, 0, stream>>>(
                                        d_entries, cap_mask, h_total_entries,
                                        buf_aux.As<uint32_t>(), c.d_bmatched);
                                if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                            }
                            uint64_t h_probe_out = 0ULL;
                            if (HipFail(hipMemcpyAsync(&h_probe_out, d_poff + probe_rows,
                                                       sizeof(uint64_t), hipMemcpyDeviceToHost,
                                                       stream)) ||
                                HipFail(hipStreamSynchronize(stream))) {
                                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                            }
                            const unsigned long long wp_val =
                                static_cast<unsigned long long>(h_probe_out);
                            if (HipFail(hipMemcpyAsync(d_write_pos, &wp_val,
                                                       sizeof(unsigned long long),
                                                       hipMemcpyHostToDevice, stream))) {
                                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                            }
                            const int32_t prc = FinishSinglePassCheckAndUnmatched(
                                build_rows, join_kind, variant, effective_cap, need_bm, d_write_pos,
                                c, res, stream);
                            if (prc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
                                if (!tenzza::join::skew_expand::CheckSkewOutputVramBudget(
                                        res->out_match_count, 8ULL, vram_budget_bytes, false,
                                        device_id)) {
                                    if (vram_budget_bytes > 0ULL) {
                                        res->out_match_count = 0ULL;
                                        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                                    }
                                    return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                                }
                                return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                            }
                            if (prc != TENZZA_JOIN_OK) return prc;
                            if (vram_budget_bytes > 0ULL &&
                                !tenzza::join::skew_expand::CheckSkewOutputVramBudget(
                                    res->out_match_count, 8ULL, vram_budget_bytes, true,
                                    device_id)) {
                                res->out_match_count = 0ULL;
                                return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                            }
                            if (h_probe_out > 0ULL) {
                                const int32_t lrc = tenzza::join::skew_expand::LaunchSkewExpandSlice(
                                    d_poff, h_total_entries > 0u ? buf_csrb.As<int32_t>() : nullptr,
                                    d_pslot, probe_rows, 0ULL, h_probe_out,
                                    res->d_probe_row_ids_out, res->d_build_row_ids_out, stream,
                                    tenzza::runtime::GetActiveThreadCancelFlag());
                                if (lrc != TENZZA_JOIN_OK) return lrc;
                                if (HipFail(hipStreamSynchronize(stream))) {
                                    return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                                }
                            }
                            return TENZZA_JOIN_OK;
                        }
                        // Non-equi / residual / collision J6 path: CTA-tiled Candidate Merge-Path.
                        SpecSkewCountKernel<false><<<pgrid, kBlockThreads, 0, stream>>>(
                            c.d_kb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                            nullptr, c.d_pruned, d_pcnt, d_pslot);
                        size_t exec_tb = scan_tb;
                        if (HipFail(hipGetLastError()) ||
                            HipFail(tenzza::runtime::prim::ExclusiveSum(
                                buf_scan.ptr, exec_tb, d_pcnt, d_poff,
                                static_cast<size_t>(probe_rows + 1ULL), stream))) {
                            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        }
                        uint64_t h_cands = 0ULL;
                        if (HipFail(hipMemcpyAsync(&h_cands, d_poff + probe_rows, sizeof(uint64_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            HipFail(hipStreamSynchronize(stream))) {
                            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        }
                        if (h_cands > 0ULL) {
                            const uint32_t mp_grid =
                                tenzza::join::skew_expand::MergePathGridBlocksFor(h_cands);
                            SpecSkewCandidateMergePathKernel<<<mp_grid, kBlockThreads, 0, stream>>>(
                                c.d_kb, c.d_rb, d_entries, probe_rows, d_poff, d_pslot, h_cands,
                                write_cap, c.d_bmatched,
                                is_left_or_full ? buf_aux.As<uint32_t>() : nullptr, c.d_flags,
                                d_write_pos, res->d_probe_row_ids_out, res->d_build_row_ids_out);
                            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        }
                        if (is_left_or_full) {
                            SpecEmitUnmatchedProbesKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                                probe_rows, buf_aux.As<uint32_t>(), write_cap, d_write_pos,
                                res->d_probe_row_ids_out, res->d_build_row_ids_out);
                            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        }
                        const int32_t frc = FinishSinglePassCheckAndUnmatched(
                            build_rows, join_kind, variant, effective_cap, need_bm, d_write_pos, c,
                            res, stream);
                        if (frc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL &&
                            !tenzza::join::skew_expand::CheckSkewOutputVramBudget(
                                res->out_match_count, 8ULL, vram_budget_bytes, false, device_id)) {
                            if (vram_budget_bytes > 0ULL) {
                                res->out_match_count = 0ULL;
                                return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                            }
                            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                        }
                        return frc;
                    }
                }
            }
        }
    }
    if (coop) {
        ProbeHashSinglePassKernel<true><<<pgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
            skew_threshold, write_cap, c.d_bmatched, c.d_flags, c.d_pruned, d_write_pos,
            res->d_probe_row_ids_out, res->d_build_row_ids_out);
    } else {
        ProbeHashSinglePassKernel<false><<<pgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
            skew_threshold, write_cap, c.d_bmatched, c.d_flags, c.d_pruned, d_write_pos,
            res->d_probe_row_ids_out, res->d_build_row_ids_out);
    }
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    const int32_t frc = FinishSinglePassCheckAndUnmatched(
        build_rows, join_kind, variant, effective_cap, need_bm, d_write_pos, c, res, stream);
    if (frc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL && res->max_chain_len_observed > skew_threshold &&
        !tenzza::join::skew_expand::CheckSkewOutputVramBudget(
            res->out_match_count, (is_semi || is_anti) ? 4ULL : 8ULL, vram_budget_bytes, false,
            device_id)) {
        if (vram_budget_bytes > 0ULL) {
            res->out_match_count = 0ULL;
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    return frc;
}

int32_t ExecuteRangeOrNljJoin(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                              uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                              uint64_t effective_cap, TenzzaJoinResultDesc *res, int32_t device_id) {
    if (build_rows > UINT32_MAX || probe_rows > UINT32_MAX) return TENZZA_JOIN_ERR_UNSUPPORTED;
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK), is_semi = (join_kind == TENZZA_JOIN_SEMI),
               is_anti = (join_kind == TENZZA_JOIN_ANTI);
    const bool need_bm = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    if (is_mark && !res->d_mark_values_out) return TENZZA_JOIN_ERR_INVALID_ARG;

    int32_t pkey = -1;
    for (uint32_t k = 0u; k < kb_h.num_all; ++k) {
        if (IsSortable64DType(kb_h.all_build[k].dtype) && kb_h.all_ndf[k] == 0u) {
            const uint8_t op = kb_h.all_ops[k];
            if (op >= TENZZA_JOIN_CMP_LT && op <= TENZZA_JOIN_CMP_GE) { pkey = static_cast<int32_t>(k); break; }
            if (pkey < 0) pkey = static_cast<int32_t>(k);
        }
    }
    const bool use_range = (pkey >= 0);
    const bool global_null = is_mark && UsesGlobalMarkNull(kb_h, &rb_h);
    const bool track_null_rows = is_mark && !global_null;
    size_t t_sort = 0u, extra_dev = 0u;
    if (use_range) {
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, t_sort, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<size_t>(build_rows), false, nullptr))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (!AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint64_t)) ||
            !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint64_t)) ||
            !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t)) ||
            !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t)) ||
            (track_null_rows && !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t)))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
    }

    DefaultStreamFence fence;
    tenzza::runtime::arena_pool::ExecSlotLease sc;
    BumpAlloc ba(nullptr, 0u);
    TwoPassCommonBufs c{};
    const int32_t crc = PrepareTwoPassCommon(kb_h, rb_h, build_rows, probe_rows, join_kind, false,
                                             t_sort, extra_dev, sc, fence, ba, c, device_id);
    if (crc != TENZZA_JOIN_OK) return crc;
    hipStream_t stream = sc.stream();

    uint64_t *d_bkin = use_range ? ba.Alloc<uint64_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint64_t *d_bks = use_range ? ba.Alloc<uint64_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_brin = use_range ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_brs = use_range ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_null_b = (use_range && track_null_rows) ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    if (use_range && (!d_bkin || !d_bks || !d_brin || !d_brs || (track_null_rows && !d_null_b))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    const uint32_t pgrid = GridBlocksFor(probe_rows);
    const uint32_t pk_u = use_range ? static_cast<uint32_t>(pkey) : 0u;
    uint32_t n_vb = 0u, n_nb = 0u;
    if (use_range) {
        const int32_t brc = BuildSortedRangeKeys(
            c.d_kb, pk_u, build_rows, is_mark, global_null, d_bkin, d_bks, d_brin, d_brs, d_null_b,
            c.d_flags, c.h_meta, c.d_temp, c.temp_alloc, stream, n_vb, n_nb);
        if (brc != TENZZA_JOIN_OK) return brc;
    }

    if (is_mark) {
        RangeOrNljMarkKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, c.d_rb, use_range, pk_u, d_bks, d_brs, n_vb, d_null_b, n_nb, build_rows,
            probe_rows, res->d_mark_values_out, res->d_mark_valid_bits_out, c.d_flags);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(c.h_meta->flags, c.d_flags, sizeof(uint32_t) * 5u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        res->executed_variant = TENZZA_JOIN_VARIANT_J5_RANGE_NLJ;
        res->max_chain_len_observed = 0u;
        res->bloom_pruned_rows = 0ULL;
        res->out_match_count = probe_rows;
        return (c.h_meta->flags[2] != 0u) ? TENZZA_JOIN_ERR_EXPR_OVERFLOW : TENZZA_JOIN_OK;
    }

    RangeOrNljKernel<false><<<pgrid, kBlockThreads, 0, stream>>>(
        c.d_kb, c.d_rb, use_range, pk_u, d_bks, d_brs, n_vb, build_rows, probe_rows, join_kind,
        c.d_pcnt, c.d_sfirst, c.d_bmatched, c.d_flags, nullptr, nullptr);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    const int32_t prc = RunPrefixAndCapacityCheck(
        build_rows, probe_rows, join_kind, TENZZA_JOIN_VARIANT_J5_RANGE_NLJ, effective_cap, need_bm,
        c.d_pcnt, c.d_poff, c.d_bmatched, c.d_uflags, c.d_uoffs, c.d_flags, nullptr, c.d_temp,
        c.temp_alloc, c.h_meta, res, stream);
    if (prc <= 0) return prc;

    if (c.h_meta->total_probe_out > 0ULL) {
        if (is_semi || is_anti) {
            const int32_t src = LaunchScatterSemiAnti(
                probe_rows, c.d_poff, c.d_sfirst, is_semi, res->d_probe_row_ids_out,
                res->d_build_row_ids_out, stream);
            if (src != TENZZA_JOIN_OK) return src;
        } else {
            RangeOrNljKernel<true><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, use_range, pk_u, d_bks, d_brs, n_vb, build_rows, probe_rows,
                join_kind, c.d_poff, nullptr, nullptr, nullptr, res->d_probe_row_ids_out,
                res->d_build_row_ids_out);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    return FinishUnmatchedAndSync(build_rows, need_bm, c, res, stream);
}

} // namespace
} // namespace tenzza::join::spec

// Exported Pure-C ABI Entry Point (tenzza_join_spec_eval)
extern "C" {

int32_t tenzza_join_spec_eval(const TenzzaTableDesc *build_table,
                                       const TenzzaTableDesc *probe_table,
                                       const TenzzaJoinPlanDesc *plan,
                                       TenzzaJoinResultDesc *result_inout, int32_t device_id) {
    using namespace tenzza::join::spec;
    if (!build_table || !probe_table || !plan || !result_inout ||
        plan->join_kind < TENZZA_JOIN_INNER || plan->join_kind > TENZZA_JOIN_SINGLE ||
        plan->num_keys > TENZZA_JOIN_MAX_KEYS || (plan->num_keys > 0u && !plan->keys) ||
        (build_table->num_cols > 0u && !build_table->cols) ||
        (probe_table->num_cols > 0u && !probe_table->cols)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (plan->enable_zero_mat_agg_sink != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    const bool bitmask_out = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    if (bitmask_out &&
        (plan->join_kind != TENZZA_JOIN_SEMI && plan->join_kind != TENZZA_JOIN_ANTI)) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (bitmask_out && probe_table->row_count > 0ULL && !result_inout->d_mark_valid_bits_out) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }

    std::vector<std::shared_ptr<void>> key_pins;
    JoinKeysBundleDev kb{};
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaJoinKeySpec &ks = plan->keys[k];
        if (ks.collation_is_non_binary != 0u) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        if (ks.has_expr_key != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (ks.cmp_op > TENZZA_JOIN_CMP_NEQ || ks.build_col_idx >= build_table->num_cols ||
            ks.probe_col_idx >= probe_table->num_cols) return TENZZA_JOIN_ERR_INVALID_ARG;
        const TenzzaColumnView &bv = build_table->cols[ks.build_col_idx];
        const TenzzaColumnView &pv = probe_table->cols[ks.probe_col_idx];
        if (bv.dtype != pv.dtype) return TENZZA_JOIN_ERR_INVALID_ARG;
        const uint8_t ndf = (ks.is_not_distinct_from != 0u ||
                             tenzza::join::codec::IsNotDistinctFromBit(plan->is_not_distinct_from_mask, k)) ? 1u : 0u;
        JoinKeyColumnDevice bcol{}, pcol{};
        int32_t vrc = ResolveSpecKeyCol(bv, build_table->row_count, ndf, device_id, key_pins, bcol);
        if (vrc != TENZZA_JOIN_OK) return vrc;
        vrc = ResolveSpecKeyCol(pv, probe_table->row_count, ndf, device_id, key_pins, pcol);
        if (vrc != TENZZA_JOIN_OK) return vrc;
        kb.all_build[kb.num_all] = bcol; kb.all_probe[kb.num_all] = pcol;
        kb.all_ops[kb.num_all] = ks.cmp_op; kb.all_ndf[kb.num_all] = ndf; ++kb.num_all;
        if (ks.cmp_op == TENZZA_JOIN_CMP_EQ) {
            const uint32_t ei = kb.num_equi++;
            kb.equi_build[ei] = bcol; kb.equi_probe[ei] = pcol;
            if (ndf != 0u) kb.equi_ndf_mask |= (1u << ei);
        } else {
            const uint32_t ni = kb.num_non_equi++;
            kb.non_equi_build[ni] = bcol; kb.non_equi_probe[ni] = pcol;
            kb.non_equi_ops[ni] = ks.cmp_op; kb.non_equi_ndf[ni] = ndf;
        }
    }

    ResidualBundleDev rb{};
    const int32_t rrc = PrepareResidualBundle(plan->residual_expr_or_null, build_table, probe_table, rb);
    if (rrc != TENZZA_JOIN_OK) return rrc;

    int32_t variant = plan->variant_hint;
    if (variant == TENZZA_JOIN_VARIANT_AUTO) {
        variant = (kb.num_equi == 0u) ? TENZZA_JOIN_VARIANT_J5_RANGE_NLJ
                  : ((plan->join_kind == TENZZA_JOIN_SEMI || plan->join_kind == TENZZA_JOIN_ANTI ||
                      plan->join_kind == TENZZA_JOIN_MARK || plan->bloom_pushdown_or_null != nullptr)
                         ? TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM : TENZZA_JOIN_VARIANT_J6_SKEW_COOP);
    }
    if (variant != TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM && variant != TENZZA_JOIN_VARIANT_J5_RANGE_NLJ &&
        variant != TENZZA_JOIN_VARIANT_J6_SKEW_COOP) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (variant != TENZZA_JOIN_VARIANT_J5_RANGE_NLJ && kb.num_equi == 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (variant == TENZZA_JOIN_VARIANT_J5_RANGE_NLJ && bitmask_out) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_JOIN_OK) return drc;

    const uint64_t build_rows = build_table->row_count, probe_rows = probe_table->row_count;
    const uint64_t effective_cap = ResolveEffectiveCapacity(plan, result_inout);
    if (build_rows == 0ULL || probe_rows == 0ULL) {
        return HandleEmptySideJoin(build_rows, probe_rows, plan->join_kind, effective_cap, variant,
                                   result_inout, device_id, bitmask_out);
    }
    if (variant == TENZZA_JOIN_VARIANT_J5_RANGE_NLJ) {
        return ExecuteRangeOrNljJoin(kb, rb, build_rows, probe_rows, plan->join_kind, effective_cap, result_inout, device_id);
    }

    BloomPushdownDev bp{};
    if (plan->bloom_pushdown_or_null != nullptr) {
        const TenzzaJoinBloomFilterHandle &bh = *plan->bloom_pushdown_or_null;
        if (bh.d_bloom_words != nullptr && bh.num_blocks > 0ULL) {
            bp.d_bloom_words = static_cast<const uint32_t *>(bh.d_bloom_words);
            bp.num_blocks = bh.num_blocks; bp.has_bloom = 1u;
        }
        if (bh.has_i64_zonemap != 0u) { bp.min_i64 = bh.min_i64; bp.max_i64 = bh.max_i64; bp.has_zonemap = 1u; }
    }
    if (!bitmask_out && variant == TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM && kb.num_non_equi == 0u &&
        !rb.active && !plan->bloom_pushdown_or_null && build_rows >= 4096ULL) {
        int32_t dedup_rc = TENZZA_JOIN_OK;
        if (tenzza::join::dedup::TryExecuteSemiDedupHashSet(plan, variant, build_rows, probe_rows, effective_cap, kb.equi_build, kb.equi_probe, kb.num_equi, nullptr, false, result_inout, device_id, &dedup_rc)) return dedup_rc;
    }
    const uint32_t skew_th = (plan->skew_chain_threshold > 0u) ? plan->skew_chain_threshold : kDefaultSkewThreshold;
    return ExecuteHashSpecJoin(kb, rb, bp, build_rows, probe_rows, plan->join_kind, variant,
                               skew_th, effective_cap, plan->vram_budget_bytes, bitmask_out,
                               result_inout, device_id);
}

} // extern "C"
