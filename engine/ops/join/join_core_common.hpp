// SPDX-License-Identifier: Apache-2.0
// Shared utility, stream, and portable atomic primitives for join_build_probe_core.hip.
#pragma once

#include "tenzza_join_api.h"
#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_vm_device_eval.hpp"
#include "ops/join/join_key_codec.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#define TENZZA_HJ_CHK(cond, err) do { if (cond) return (err); } while (0)
#define TENZZA_HJ_GSTRIDE(i, lim)                                                                    \
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (lim);     \
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tenzza::join::core {


using namespace tenzza::join::codec;
using U64 = unsigned long long;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kBlockScanSmemLen = kBlockThreads + 17u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kJ1MaxBuildRows = 4096ULL;
constexpr uint32_t kJ1SmemSlots = 2048u;
constexpr uint64_t kJ1OpenAddrMaxRows = 1024ULL;
constexpr uint32_t kMaxChainStages = TENZZA_JOIN_MAX_CHAIN_DEPTH; // 8
constexpr uint32_t kMaxTablesInChain = kMaxChainStages + 1u;
constexpr uint32_t kMaxJ3PartBits = 10u;
constexpr uint32_t kZeroMatSmemCacheBytesJ1 = 4096u;
constexpr uint32_t kZeroMatSmemCacheBytesJ2 = 8192u;

// ---------------------------------------------------------------------------
// 1. Utility, Memory, Stream, & Portable Atomic Primitives
// ---------------------------------------------------------------------------

inline size_t AlignUp(size_t n, size_t a = kScratchAlign) { return (n + a - 1u) & ~(a - 1u); }
inline bool MulOvf(size_t a, size_t b, size_t *o) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *o = a * b;
    return false;
}
inline bool AddAligned(size_t &tot, size_t cnt, size_t elem) {
    size_t r = 0u;
    if (MulOvf(cnt, elem, &r)) return false;
    const size_t mr = (r == 0u) ? kScratchAlign : r;
    if (mr > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    const size_t al = AlignUp(mr);
    if (al > std::numeric_limits<size_t>::max() - tot) return false;
    tot += al;
    return true;
}
inline bool HipFail(hipError_t e) { if (e == hipSuccess) return false; (void)hipGetLastError(); return true; }

// Only immutable properties are cached. A worker switching devices refreshes
// its entry. Current workspace and concurrent query counts are read per call.
struct JoinDeviceLimits {
    int32_t device = -1;
    uint32_t processors = 0u;
    uint32_t block_threads = 0u;
    uint32_t shared_per_block = 0u;
    uint32_t l2_bytes = 0u;
};

inline const JoinDeviceLimits &JoinLimitsForDevice(int32_t device) {
    static thread_local JoinDeviceLimits limits;
    if (limits.device == device) return limits;
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device);
    limits.l2_bytes = static_cast<uint32_t>(
        std::min<uint64_t>(prof.l2_cache_bytes, std::numeric_limits<uint32_t>::max()));
    limits.processors = prof.multiprocessor_count;
    limits.shared_per_block = prof.max_shared_mem_per_block;
    int max_threads = 0;
    if (!HipFail(hipDeviceGetAttribute(&max_threads, hipDeviceAttributeMaxThreadsPerBlock, device)) &&
        max_threads > 0) {
        limits.block_threads = static_cast<uint32_t>(max_threads);
    } else {
        limits.block_threads = 1024u;
    }
    limits.device = device;
    return limits;
}

inline uint32_t GridFor(uint64_t n) {
    if (n == 0ULL) return 0u;
    const uint64_t b = (n + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(b > kMaxGridBlocks ? kMaxGridBlocks : b);
}
inline uint64_t NextPow2(uint64_t x, uint64_t lo = 64ULL) {
    uint64_t p = lo;
    while (p < x && p < (1ULL << 62u)) p <<= 1u;
    return p;
}
__host__ __device__ inline uint64_t BitWords(uint64_t n) { return (n + 63ULL) >> 6u; }
inline size_t FixedWidth(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 2u;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 4u;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 8u;
    case TENZZA_DTYPE_I128: return 16u;
    default: return 0u;
    }
}
inline int32_t ValidateDevice(int32_t dev) {
    TENZZA_HJ_CHK(tenzza::runtime::prim_core::ValidateDeviceFast(dev, true) != TENZZA_PRIM_OK,
                  TENZZA_JOIN_ERR_INVALID_ARG);
    return TENZZA_JOIN_OK;
}
inline tenzza::runtime::arena_pool::ExecLane LaneFor(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes) ? tenzza::runtime::arena_pool::ExecLane::FAST
                                                                : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}
template <typename T>
inline bool H2DAsync(T *dst, const T *src, size_t cnt, hipStream_t st) {
    return cnt == 0u || !HipFail(hipMemcpyAsync(dst, src, cnt * sizeof(T), hipMemcpyHostToDevice, st));
}
template <typename T>
inline bool ZeroAsync(T *dst, size_t cnt, hipStream_t st) {
    return cnt == 0u || !HipFail(hipMemsetAsync(dst, 0, cnt * sizeof(T), st));
}

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamSyncGuard;
struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c) {}
    void *AllocBytes(size_t b) {
        const size_t al = AlignUp(b == 0u ? kScratchAlign : b);
        if (off > cap || al > cap - off) return nullptr;
        void *out = base + off; off += al; return out;
    }
    template <typename T>
    T *Alloc(size_t n) {
        size_t b = 0u;
        return MulOvf(n, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};
struct OwnedTempPool {
    int32_t device;
    bool preparing = false;
    std::vector<void *> bufs;
    std::vector<tenzza::runtime::StreamScopedDeviceBuf> owned_bufs;
    std::vector<std::shared_ptr<const void>> pins;
    std::vector<std::shared_ptr<void>> fixed_pins;
    explicit OwnedTempPool(int32_t dev) : device(dev) {}
    OwnedTempPool(const OwnedTempPool &) = delete;
    OwnedTempPool &operator=(const OwnedTempPool &) = delete;
    ~OwnedTempPool() {
        // A normal dispatch fences the default stream once and synchronizes
        // its consuming stream. Early exits may precede that hand-off.
        if (preparing) tenzza::runtime::SyncStreamOnDevice(device, nullptr);
        for (void *p : bufs) {
            if (p != nullptr) {
                auto guard =
                    tenzza::runtime::StreamScopedDeviceBuf::AdoptOnStream(p, device, nullptr);
                if (preparing) guard.MarkSynced();
            }
        }
        bufs.clear();
        if (preparing) {
            for (auto &b : owned_bufs) b.MarkSynced();
        }
        owned_bufs.clear();
    }
    void *AllocBytes(size_t b) {
        tenzza::runtime::StreamScopedDeviceBuf buf(device, nullptr);
        if (!buf.Alloc(static_cast<uint64_t>(b ? b : 16u))) return nullptr;
        void *p = buf.ptr;
        owned_bufs.push_back(std::move(buf));
        return p;
    }
    template <typename T>
    T *Alloc(size_t n) {
        size_t b = 0u;
        return MulOvf(n, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};

__device__ inline void RecordDevOverflow(uint32_t *d_flag) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    tenzza::runtime::semantics::RecordOverflowFlag(d_flag, 1u);
#else
    (void)d_flag;
#endif
}
__device__ inline uint32_t BlockExclScan256(uint32_t v, uint32_t *s, uint32_t &tot) {
    const uint32_t t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    if (t < 16u) {
        const uint32_t base = t << 4u;
        uint32_t sum = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t x = s[base + k];
            s[base + k] = sum;
            sum += x;
        }
        s[kBlockThreads + t] = sum;
    }
    __syncthreads();
    if (t == 0u) {
        uint32_t gsum = 0u;
        #pragma unroll
        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint32_t x = s[kBlockThreads + g];
            s[kBlockThreads + g] = gsum;
            gsum += x;
        }
        s[kBlockThreads + 16u] = gsum;
    }
    __syncthreads();
    tot = s[kBlockThreads + 16u];
    const uint32_t ex = s[t] + s[kBlockThreads + (t >> 4u)];
    __syncthreads();
    return ex;
}
__device__ inline uint64_t BlockReduceSum256U64(uint64_t v, uint64_t *s) {
    const uint32_t t = threadIdx.x;
    s[t] = v; __syncthreads();
    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
        if (t < st) s[t] += s[t + st];
        __syncthreads();
    }
    const uint64_t out = s[0]; __syncthreads(); return out;
}
__device__ inline void AtomicAddSignedI128(uint64_t *lo, int64_t *hi, uint64_t alo, int64_t ahi) {
    const U64 old_lo = atomicAdd(reinterpret_cast<U64 *>(lo), static_cast<U64>(alo));
    const int64_t dhi = ahi + ((old_lo + static_cast<U64>(alo) < old_lo) ? 1LL : 0LL);
    if (dhi != 0LL) atomicAdd(reinterpret_cast<U64 *>(hi), static_cast<U64>(dhi));
}
__device__ inline void AtomicAddF64(uint64_t *bits, double v) {
    auto *p = reinterpret_cast<U64 *>(bits);
    U64 a = *p;
    for (;;) {
        const U64 c = a, d = static_cast<U64>(tenzza::runtime::semantics::DoubleToBits(
            tenzza::runtime::semantics::CanonicalizeF64(tenzza::runtime::semantics::BitsToDouble(c) + v)));
        if (d == c) break;
        if ((a = atomicCAS(p, c, d)) == c) break;
    }
}
template <bool kMin>
__device__ inline void AtomicExtremumU64(uint64_t *bits, uint64_t v) {
    auto *p = reinterpret_cast<U64 *>(bits);
    U64 a = *p;
    while (kMin ? (static_cast<uint64_t>(a) > v) : (static_cast<uint64_t>(a) < v)) {
        const U64 c = a;
        if ((a = atomicCAS(p, c, static_cast<U64>(v))) == c) break;
    }
}
__device__ inline uint32_t AtomicLoadAcqU32(const uint32_t *p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ inline uint32_t AtomicLoadRelWgU32(const uint32_t *p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ inline uint64_t AtomicLoadRelWgU64(const uint64_t *p) {
    return static_cast<uint64_t>(
        __hip_atomic_load(reinterpret_cast<const U64 *>(p), __ATOMIC_RELAXED,
                          __HIP_MEMORY_SCOPE_AGENT));
}
__device__ inline bool AtomicCasAcqRelU32(uint32_t *p, uint32_t exp, uint32_t des) {
    return __hip_atomic_compare_exchange_strong(p, &exp, des, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_AGENT);
}

struct MultiTableColDev { tenzza::expr::ExprDeviceCol col; uint8_t table_idx, _pad[7]; };

inline bool IsSupportedMultiTableOpcode(uint8_t op) {
    switch (op) {
    case TENZZA_EOP_COLUMN:
    case TENZZA_EOP_CONSTANT:
    case TENZZA_EOP_ADD:
    case TENZZA_EOP_SUBTRACT:
    case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE:
    case TENZZA_EOP_EQUAL:
    case TENZZA_EOP_NOT_EQUAL:
    case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_AND:
    case TENZZA_EOP_OR:
    case TENZZA_EOP_NOT:
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_EXTRACT_YEAR:
    case TENZZA_EOP_DATE_TRUNC_MINUTE:
    case TENZZA_EOP_EXTRACT_MINUTE:
    case TENZZA_EOP_DECIMAL_ADD:
    case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY:
    case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_COALESCE:
    case TENZZA_EOP_NULLIF:
    case TENZZA_EOP_INT_DIV:
    case TENZZA_EOP_MOD:
    case TENZZA_EOP_STRING_SLICE_LIT:
    case TENZZA_EOP_STRING_SUBSTR:
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
    case TENZZA_EOP_DATE_TRUNC_SECOND:
    case TENZZA_EOP_DATE_TRUNC_HOUR:
    case TENZZA_EOP_DATE_TRUNC_DAY:
    case TENZZA_EOP_DATE_TRUNC_WEEK:
    case TENZZA_EOP_DATE_TRUNC_MONTH:
    case TENZZA_EOP_DATE_TRUNC_QUARTER:
    case TENZZA_EOP_DATE_TRUNC_YEAR:
    case TENZZA_EOP_EXTRACT_SECOND:
    case TENZZA_EOP_EXTRACT_HOUR:
    case TENZZA_EOP_EXTRACT_DAY:
    case TENZZA_EOP_EXTRACT_MONTH:
    case TENZZA_EOP_EXTRACT_QUARTER:
    case TENZZA_EOP_EXTRACT_DOW:
    case TENZZA_EOP_EXTRACT_DOY:
    case TENZZA_EOP_EXTRACT_WEEK:
    case TENZZA_EOP_EXTRACT_EPOCH:
    case TENZZA_EOP_TIMESTAMP_TO_DATE:
    case TENZZA_EOP_FLOOR:
    case TENZZA_EOP_CEIL:
    case TENZZA_EOP_TRUNC:
    case TENZZA_EOP_ROUND:
    case TENZZA_EOP_SIGN:
    case TENZZA_EOP_SQRT:
    case TENZZA_EOP_POW:
    case TENZZA_EOP_LN:
    case TENZZA_EOP_LOG10:
    case TENZZA_EOP_EXP:
    case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
    case TENZZA_EOP_BIT_AND:
    case TENZZA_EOP_BIT_OR:
    case TENZZA_EOP_BIT_XOR:
    case TENZZA_EOP_BIT_SHL:
    case TENZZA_EOP_BIT_SHR:
    case TENZZA_EOP_BIT_NOT:
    case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
    case TENZZA_EOP_TRY_CAST:
    case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_EPOCH_MS:
    case TENZZA_EOP_MAKE_DATE:
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC:
        return true;
    default:
        return false;
    }
}

template <bool kHasStr, typename RowIndex>
__device__ inline void EvalJoinStringExpr(const TenzzaExprProgramDesc &prog,
                                          const tenzza::expr::ExprProgramMeta &meta,
                                          const MultiTableColDev *cols, const RowIndex *rids,
                                          uint64_t &out_s, tenzza::expr::ExprStrSlice &out_str,
                                          bool &out_v, bool &ovf) {
    tenzza::expr::ExprVmState64 vm{};
    uint32_t pending = 0u;
    tenzza::expr::ExprStrSlice sr[kHasStr ? TENZZA_EXPR_MAX_REGISTERS : 1u];
    auto gv = [&](uint8_t r) { return ((vm.valid_mask >> r) & 1u) != 0u; };
    auto sv = [&](uint8_t r, bool v) { if (v) vm.valid_mask |= (1u << r); else vm.valid_mask &= ~(1u << r); };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode, d = ins.dst_reg, s0 = ins.src0_reg, s1 = ins.src1_reg,
                      s2 = ins.src2_reg, dt0 = meta.src0_dtype[pc], dt1 = meta.src1_dtype[pc],
                      dt2 = meta.src2_dtype[pc];
        uint8_t chosen = 0u;
        switch (op) {
        case TENZZA_EOP_COLUMN: {
            const auto r = rids[cols[s0].table_idx]; bool v = false;
            if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                tenzza::expr::ExprStrSlice sl{};
                if (r >= 0) tenzza::expr::LoadStrSliceFromCol(cols[s0].col, static_cast<uint64_t>(r), sl, v);
                sr[d] = sl; sv(d, v); break;
            }
            uint64_t x = 0ULL;
            if (r >= 0) tenzza::expr::LoadScalar64FromCol(cols[s0].col, static_cast<uint64_t>(r), x, v);
            vm.reg[d] = x; sv(d, v); break;
        }
        case TENZZA_EOP_CONSTANT: case TENZZA_EOP_STRING_SLICE_LIT: {
            if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                if (ins.flags & tenzza::expr::kInstrFlagConstNull) { sr[d] = {}; sv(d, false); }
                else { const auto &l = prog.string_lits[s0]; sr[d] = {prog.string_pool + l.offset, l.length, s0}; sv(d, true); }
                break;
            }
            uint64_t x = 0ULL; bool v = false;
            tenzza::expr::EvalConstScalar64(ins, x, v); vm.reg[d] = x; sv(d, v); break;
        }
        case TENZZA_EOP_REFERENCE:
            if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) { sr[d] = sr[s0]; sv(d, gv(s0)); break; }
            vm.reg[d] = vm.reg[s0]; sv(d, gv(s0)); break;
        case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY: case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD: case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT: case TENZZA_EOP_DECIMAL_MULTIPLY:
            if (!gv(s0) || !gv(s1)) { vm.reg[d] = 0ULL; sv(d, false); }
            else { uint64_t res = 0ULL; bool rv = true; tenzza::expr::EvalArith64(op, ins.result_type, dt0, dt1, ins.aux_u8, ins.imm_i64, vm.reg[s0], vm.reg[s1], res, rv, ovf); vm.reg[d] = res; sv(d, rv); }
            break;
        case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else { uint64_t r = 0ULL; tenzza::expr::EvalUnary64(op, ins.result_type, vm.reg[s0], r, ovf); vm.reg[d] = r; sv(d, true); }
            break;
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
            if (!gv(s0) || !gv(s1)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                bool r = false;
                if constexpr (kHasStr) r = (dt0 == TENZZA_DTYPE_VARCHAR) ? tenzza::expr::EvalCompareStr(op, sr[s0], sr[s1]) : tenzza::expr::EvalCompare64(op, dt0, vm.reg[s0], vm.reg[s1]);
                else r = tenzza::expr::EvalCompare64(op, dt0, vm.reg[s0], vm.reg[s1]);
                vm.reg[d] = r ? 1ULL : 0ULL; sv(d, true);
            }
            break;
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = gv(s0), v1 = gv(s1);
            bool eq = false;
            if (!v0 && !v1) eq = true;
            else if (v0 && v1) {
                if constexpr (kHasStr) eq = (dt0 == TENZZA_DTYPE_VARCHAR) ? tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL, sr[s0], sr[s1]) : tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, dt0, vm.reg[s0], vm.reg[s1]);
                else eq = tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, dt0, vm.reg[s0], vm.reg[s1]);
            }
            vm.reg[d] = ((op == TENZZA_EOP_IS_DISTINCT_FROM) ? !eq : eq) ? 1ULL : 0ULL;
            sv(d, true);
            break;
        }
        case TENZZA_EOP_AND: case TENZZA_EOP_OR: {
            bool ov = false, oval = false;
            if (op == TENZZA_EOP_AND) tenzza::runtime::semantics::SqlAnd(vm.reg[s0] != 0ULL, gv(s0), vm.reg[s1] != 0ULL, gv(s1), ov, oval);
            else tenzza::runtime::semantics::SqlOr(vm.reg[s0] != 0ULL, gv(s0), vm.reg[s1] != 0ULL, gv(s1), ov, oval);
            vm.reg[d] = ov ? 1ULL : 0ULL; sv(d, oval); break;
        }
        case TENZZA_EOP_NOT: vm.reg[d] = (gv(s0) && vm.reg[s0] == 0ULL) ? 1ULL : 0ULL; sv(d, gv(s0)); break;
        case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
            vm.reg[d] = tenzza::expr::EvalIsBoolTest(op, vm.reg[s0], gv(s0)); sv(d, true); break;
        case TENZZA_EOP_IS_NULL: vm.reg[d] = gv(s0) ? 0ULL : 1ULL; sv(d, true); break;
        case TENZZA_EOP_IS_NOT_NULL: vm.reg[d] = gv(s0) ? 1ULL : 0ULL; sv(d, true); break;
        case TENZZA_EOP_CAST: case TENZZA_EOP_TRY_CAST: {
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); break; }
            if (ins.flags & tenzza::expr::cast::kLogicalCast) {
                const auto r = tenzza::expr::cast::CastLogical64(ins.imm_u64, dt0, ins.result_type, vm.reg[s0],
                                                             op == TENZZA_EOP_TRY_CAST);
                vm.reg[d] = r.value; sv(d, r.valid != 0u); ovf = r.failed;
            } else if (op == TENZZA_EOP_TRY_CAST) {
                uint64_t r = 0ULL; bool valid = false;
                tenzza::expr::EvalTryCast64(dt0, ins.result_type, ins.aux_u8, vm.reg[s0], r, valid);
                vm.reg[d] = r; sv(d, valid);
            } else {
                uint64_t r = 0ULL;
                tenzza::expr::EvalCast64(dt0, ins.result_type, vm.reg[s0], r, ovf);
                vm.reg[d] = r; sv(d, !ovf);
            }
            break;
        }
        case TENZZA_EOP_CASE_WHEN: case TENZZA_EOP_COALESCE: {
            chosen = (op == TENZZA_EOP_CASE_WHEN) ? ((gv(s0) && vm.reg[s0] != 0ULL) ? s1 : s2) : (gv(s0) ? s0 : s1);
            if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) { sr[d] = sr[chosen]; sv(d, gv(chosen)); break; }
            vm.reg[d] = vm.reg[chosen]; sv(d, gv(chosen)); break;
        }
        case TENZZA_EOP_NULLIF: {
            bool nul = !gv(s0);
            if (!nul && gv(s1)) {
                if constexpr (kHasStr) nul = (ins.result_type == TENZZA_DTYPE_VARCHAR) ? tenzza::expr::EvalCompareStr(TENZZA_EOP_EQUAL, sr[s0], sr[s1]) : tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, ins.result_type, vm.reg[s0], vm.reg[s1]);
                else nul = tenzza::expr::EvalCompare64(TENZZA_EOP_EQUAL, ins.result_type, vm.reg[s0], vm.reg[s1]);
            }
            if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) { sr[d] = nul ? tenzza::expr::ExprStrSlice{} : sr[s0]; sv(d, !nul); break; }
            vm.reg[d] = nul ? 0ULL : vm.reg[s0]; sv(d, !nul); break;
        }
        case TENZZA_EOP_GREATEST: case TENZZA_EOP_LEAST: {
            const bool v0 = gv(s0), v1 = gv(s1);
            const uint8_t cmp_op = (op == TENZZA_EOP_GREATEST) ? TENZZA_EOP_GREATER_THAN : TENZZA_EOP_LESS_THAN;
            if (!v0 && !v1) {
                if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) { sr[d] = {}; sv(d, false); break; }
                vm.reg[d] = 0ULL; sv(d, false);
            } else if (v0 && !v1) {
                if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) { sr[d] = sr[s0]; sv(d, true); break; }
                vm.reg[d] = vm.reg[s0]; sv(d, true);
            } else if (!v0 && v1) {
                if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) { sr[d] = sr[s1]; sv(d, true); break; }
                vm.reg[d] = vm.reg[s1]; sv(d, true);
            } else {
                if constexpr (kHasStr) if (ins.result_type == TENZZA_DTYPE_VARCHAR) {
                    const bool t1 = tenzza::expr::EvalCompareStr(cmp_op, sr[s1], sr[s0]);
                    sr[d] = t1 ? sr[s1] : sr[s0]; sv(d, true); break;
                }
                const bool t1 = tenzza::expr::EvalCompare64(cmp_op, ins.result_type, vm.reg[s1], vm.reg[s0]);
                vm.reg[d] = t1 ? vm.reg[s1] : vm.reg[s0]; sv(d, true);
            }
            break;
        }
        case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC: case TENZZA_EOP_ROUND:
        case TENZZA_EOP_SIGN: case TENZZA_EOP_SQRT: case TENZZA_EOP_POW: case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10: case TENZZA_EOP_EXP: {
            const bool has_b = (op == TENZZA_EOP_POW) || (op == TENZZA_EOP_ROUND && s1 != tenzza::expr::kExprUnusedReg);
            if (!gv(s0) || (has_b && !gv(s1))) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tenzza::expr::EvalMathOp64Common(op, ins.result_type, dt0, dt1, vm.reg[s0],
                                              has_b ? vm.reg[s1] : 0ULL, ins.imm_i64, has_b, r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        }
        case TENZZA_EOP_BIT_AND: case TENZZA_EOP_BIT_OR: case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL: case TENZZA_EOP_BIT_SHR:
            if (!gv(s0) || !gv(s1)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tenzza::expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], vm.reg[s1], r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        case TENZZA_EOP_BIT_NOT:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tenzza::expr::EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], 0ULL, r, lov);
                vm.reg[d] = r; sv(d, true);
            }
            break;
        case TENZZA_EOP_EPOCH_MS:
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tenzza::expr::EvalEpochMs64(dt0, vm.reg[s0], r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        case TENZZA_EOP_MAKE_DATE:
            if (!gv(s0) || !gv(s1) || !gv(s2)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                tenzza::expr::EvalMakeDate64(dt0, dt1, dt2, ins.result_type, vm.reg[s0], vm.reg[s1], vm.reg[s2], r, lov);
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
            break;
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        case TENZZA_EOP_DECIMAL_ROUND: case TENZZA_EOP_DECIMAL_TRUNC: {
            const bool has_b = (s1 != tenzza::expr::kExprUnusedReg);
            if (!gv(s0) || (has_b && !gv(s1))) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool lov = false;
                if (op == TENZZA_EOP_ADD_MONTHS_INTERVAL) {
                    tenzza::expr::EvalAddMonths64(dt0, dt1, ins.result_type, vm.reg[s0], has_b ? vm.reg[s1] : 0ULL, ins.imm_i64, has_b, r, lov);
                } else {
                    tenzza::expr::EvalDecimalRoundTrunc64(op, ins.result_type, dt1, ins.aux_u8, ins.imm_i64, ins.imm_u64, vm.reg[s0], has_b ? vm.reg[s1] : 0ULL, has_b, r, lov);
                }
                if (lov) ovf = true;
                vm.reg[d] = r; sv(d, !lov);
            }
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
            if (!gv(s0)) { vm.reg[d] = 0ULL; sv(d, false); }
            else {
                uint64_t r = 0ULL; bool tv = true;
                tenzza::expr::EvalTemporal64(op, dt0, ins.result_type, vm.reg[s0], r, &tv);
                vm.reg[d] = r; sv(d, tv);
            }
            break;
        case TENZZA_EOP_STRING_SUBSTR:
            if constexpr (kHasStr) {
                const uint8_t md = meta.substr_mode[pc];
                const bool urs = (md & tenzza::expr::kSubstrModeRegStart) != 0u, url = (md & tenzza::expr::kSubstrModeRegLen) != 0u;
                if (!gv(s0) || (urs && !gv(s1)) || (url && !gv(s2))) { sr[d] = {}; sv(d, false); }
                else {
                    const int64_t st = urs ? static_cast<int64_t>(vm.reg[s1]) : ins.imm_i64;
                    const bool toe = !url && (ins.imm_u64 == UINT64_MAX);
                    const int64_t ln = url ? static_cast<int64_t>(vm.reg[s2]) : (toe ? 0LL : static_cast<int64_t>(ins.imm_u64));
                    sr[d] = tenzza::expr::EvalSubstringSlice(sr[s0], st, ln, toe, (ins.flags & tenzza::expr::kInstrFlagUtf8) != 0u);
                    sv(d, true);
                }
            }
            break;
        default: ovf = true; out_v = false; return;
        }
        if (ovf || pending) {
            pending = tenzza::expr::PropagateRowError(pending, ovf, op, d, s0, s1, s2, chosen, meta.substr_mode[pc]);
            ovf = false;
        }
    }
    const uint8_t o = prog.output_reg;
    ovf = ((pending >> o) & 1u) != 0u;
    out_v = gv(o) && !ovf; out_s = out_v ? vm.reg[o] : 0ULL;
    if constexpr (kHasStr) out_str = (out_v && prog.output_dtype == TENZZA_DTYPE_VARCHAR) ? sr[o] : tenzza::expr::ExprStrSlice{};
    else out_str = {};
}

// Join inputs belong to different rows. Keep the common scalar VM's SQL
// semantics and instruction coverage by supplying only its column loader.
template <typename RowIndex>
static __device__ __noinline__ void EvalJoinExpr(const TenzzaExprProgramDesc &prog,
                                               const tenzza::expr::ExprProgramMeta &meta,
                                               const MultiTableColDev *cols, const RowIndex *rids,
                                               uint64_t &value, tenzza::expr::ExprStrSlice &text,
                                               bool &valid, bool &failed) {
    if (meta.uses_varchar) {
        EvalJoinStringExpr<true>(prog, meta, cols, rids, value, text, valid, failed);
        return;
    }
    auto load = [cols, rids](uint8_t index, uint64_t &v, bool &ok) {
        const auto &input = cols[index];
        const auto row = rids[input.table_idx];
        if (row < 0) { v = 0ULL; ok = false; return; }
        tenzza::expr::LoadScalar64FromCol(input.col, static_cast<uint64_t>(row), v, ok);
    };
    const auto result = tenzza::expr::inlined::EvalFixedExprWithLoader(prog, meta, load);
    value = result.val;
    valid = result.valid != 0u;
    failed = result.overflow != 0u;
    text = {};
}

// ---------------------------------------------------------------------------
// Register-Resident Single Fixed-Key View, Canonical Hash, & Cold Fallbacks
// ---------------------------------------------------------------------------

struct JoinFixedKeyView {
    const void *data;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t kind; // 0..3: i8/i16/i32/i64, 4..8: u8/u16/u32/u64/bool, 9: f32, 10: f64, 11: narrow_u
};

__host__ __device__ __forceinline__ bool IsFixed64JoinKeyDType(int32_t dt) {
    return dt != TENZZA_DTYPE_VARCHAR && dt != TENZZA_DTYPE_I128;
}

__host__ __device__ __forceinline__ JoinFixedKeyView MakeJoinFixedKeyView(
    const JoinKeyColumnDevice &col) {
    JoinFixedKeyView v{};
    v.data = col.data;
    v.valid_bits = col.valid_bits;
    v.valid_u8 = col.valid_u8;
    v.dtype = col.dtype;
    v.has_nulls = col.has_nulls;
    v.fixed_width = col.fixed_width;
    v.valid_is_u8 = col.valid_is_u8;
    if (col.dtype == TENZZA_DTYPE_I8 || col.dtype == TENZZA_DTYPE_I16 ||
        col.dtype == TENZZA_DTYPE_I32 || col.dtype == TENZZA_DTYPE_I64) {
        const uint8_t w = (col.fixed_width != 0u)
                              ? col.fixed_width
                              : (col.dtype == TENZZA_DTYPE_I8 ? 1u
                                 : (col.dtype == TENZZA_DTYPE_I16 ? 2u
                                    : (col.dtype == TENZZA_DTYPE_I32 ? 4u : 8u)));
        v.kind = (w == 1u) ? 0u : ((w == 2u) ? 1u : ((w == 4u) ? 2u : 3u));
    } else if (col.dtype == TENZZA_DTYPE_F32) {
        v.kind = 9u;
    } else if (col.dtype == TENZZA_DTYPE_F64) {
        v.kind = 10u;
    } else if (col.fixed_width != 0u) {
        v.kind = 11u;
    } else {
        switch (col.dtype) {
        case TENZZA_DTYPE_U8:   v.kind = 4u; break;
        case TENZZA_DTYPE_U16:  v.kind = 5u; break;
        case TENZZA_DTYPE_U32:  v.kind = 6u; break;
        case TENZZA_DTYPE_U64:  v.kind = 7u; break;
        case TENZZA_DTYPE_BOOL: v.kind = 8u; break;
        default:            v.kind = 7u; break;
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t LoadCanonicalFixedKey64Fast(const JoinFixedKeyView &v,
                                                                uint64_t row) {
    switch (v.kind) {
    case 0u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(v.data)[row]));
    case 1u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(v.data)[row]));
    case 2u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(v.data)[row]));
    case 3u: return static_cast<uint64_t>(static_cast<const int64_t *>(v.data)[row]);
    case 4u: return static_cast<uint64_t>(static_cast<const uint8_t *>(v.data)[row]);
    case 5u: return static_cast<uint64_t>(static_cast<const uint16_t *>(v.data)[row]);
    case 6u: return static_cast<uint64_t>(static_cast<const uint32_t *>(v.data)[row]);
    case 7u: return static_cast<const uint64_t *>(v.data)[row];
    case 8u: return (static_cast<const uint8_t *>(v.data)[row] != 0u) ? 1ULL : 0ULL;
    case 9u:
        return static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(v.data)[row]));
    case 10u:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(v.data)[row]);
    default: {
        const int64_t sv = ReadSignedNarrowI64(v.data, v.fixed_width, row);
        switch (v.dtype) {
        case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(sv) & 0xFFULL;
        case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TENZZA_DTYPE_BOOL: return (sv != 0LL) ? 1ULL : 0ULL;
        default:            return static_cast<uint64_t>(sv);
        }
    }
    }
}

__device__ __forceinline__ bool FixedKeyRowValidFast(const JoinFixedKeyView &v, uint64_t row) {
    if (v.has_nulls == 0u) return true;
    if (v.valid_is_u8 != 0u) {
        return (v.valid_u8 == nullptr) || (v.valid_u8[row] != 0u);
    }
    return RowIsValid(v.valid_bits, row);
}

__device__ __forceinline__ uint64_t ReadCanonicalFixedKey64Fast(const JoinFixedKeyView &v,
                                                                uint64_t row,
                                                                bool &is_null_out) {
    if (v.has_nulls != 0u && !FixedKeyRowValidFast(v, row)) {
        is_null_out = true;
        return 0ULL;
    }
    is_null_out = false;
    return LoadCanonicalFixedKey64Fast(v, row);
}

__device__ __forceinline__ uint64_t HashSingleFixedKey(uint64_t canon_k0) {
    const uint64_t h = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(canon_k0));
    return (h == 0ULL) ? 1ULL : h;
}

static __device__ __noinline__ uint64_t HashMultiKeyRowCold(const JoinKeyColumnDevice *keys,
                                                            uint32_t nk, uint32_t ndfm,
                                                            uint64_t row, bool &nr) {
    return HashMultiKeyRow(keys, nk, ndfm, row, nr);
}

static __device__ __noinline__ bool VerifyJoinRowPairExactCold(const JoinKeyColumnDevice *bkeys,
                                                               uint64_t brow,
                                                               const JoinKeyColumnDevice *pkeys,
                                                               uint64_t prow, uint32_t nk,
                                                               uint32_t ndfm) {
    return VerifyJoinRowPairExact(bkeys, brow, pkeys, prow, nk, ndfm);
}

}  // namespace tenzza::join::core
