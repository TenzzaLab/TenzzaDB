// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Specialized GPU Hash/Range/NLJ Join Engine (J4, J5, J6) + Blocked Bloom/ZoneMap.
// Exports ONLY:
//   - tqex_hash_join_v2_build_bloom_v1
//   - tqex_hash_join_v2_destroy_bloom_v1
//   - tqex_hash_join_v2_spec_eval_v1
// Key comparison convention: probe_col <cmp_op> build_col (probe = logical left, build = logical right).
// Residual ExprProgram convention: inputs[0..B-1] = build columns, inputs[B..B+P-1] = probe columns.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe) via ScratchArenaPool & tcr_prim_compat.

#include "expr_engine/expr_bytecode_vm.hpp"
#include "include/tqex_hash_join_v2_c_api.h"
#include "kernels/hash_join/join_core_common.hpp"
#include "kernels/hash_join/join_key_codec.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "src/tqex_gpu_column_store_internal.hpp"

#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <rocprim/iterator/counting_iterator.hpp>
#else
#include <thrust/iterator/counting_iterator.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tqex_join_spec {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint32_t kDefaultSkewThreshold = 64u;
constexpr uint32_t kMaxCombinedExprCols = 32u;

using tqex_join_codec::JoinHashSlot16;
using tqex_join_codec::JoinKeyColumnDevice;
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
using ProbeRowIterator = rocprim::counting_iterator<int32_t>;
#else
using ProbeRowIterator = thrust::counting_iterator<int32_t>;
#endif

// Portable Wave32 / Wave64 Subgroup Primitives & Device Atomics
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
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
#endif

__device__ __forceinline__ uint64_t WarpShflU64(uint64_t v, int src) {
    return (static_cast<uint64_t>(WarpShflU32(static_cast<uint32_t>(v >> 32u), src)) << 32u) |
           static_cast<uint64_t>(WarpShflU32(static_cast<uint32_t>(v & 0xFFFFFFFFULL), src));
}

__device__ __forceinline__ void BloomInsertDev(uint32_t *words, uint64_t nblocks, uint64_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    tqex_join_codec::BloomBlockInsertDevice(words, nblocks, h);
#else
    (void)words; (void)nblocks; (void)h;
#endif
}

template <bool kIsMin>
__device__ __forceinline__ void AtomicMinMaxI64(int64_t *addr, int64_t val) {
    auto *u = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_u = *u;
    while (kIsMin ? (val < static_cast<int64_t>(old_u)) : (val > static_cast<int64_t>(old_u))) {
        const unsigned long long prev = atomicCAS(u, old_u, static_cast<unsigned long long>(val));
        if (prev == old_u) return;
        old_u = prev;
    }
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

// Host Helpers, Scratch Bump Allocator & Column Validation
inline size_t AlignUp(size_t n, size_t a = kScratchAlign) { return (n + a - 1u) & ~(a - 1u); }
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
inline bool AddRegion(size_t &total, size_t cnt, size_t elem) {
    size_t b = 0u;
    return !MulOverflow(cnt, elem, &b) && !AddOverflow(total, AlignUp(b == 0u ? kScratchAlign : b), &total);
}
inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}
inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t b = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(b > kMaxGridBlocks ? kMaxGridBlocks : b);
}
inline int32_t ValidateDevice(int32_t dev) {
    int cnt = 0;
    return (HipFail(hipGetDeviceCount(&cnt)) || cnt <= 0 || dev < 0 || dev >= cnt ||
            HipFail(hipSetDevice(dev))) ? TQEX_JOIN_ERR_INVALID_ARG : TQEX_JOIN_OK;
}
inline tqex_arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tqex_arena_pool::kFastSlotMaxResidentBytes) ? tqex_arena_pool::ExecLane::FAST
                                                                : tqex_arena_pool::ExecLane::HEAVY;
}
inline uint64_t NextPow2(uint64_t v) {
    if (v <= 16ULL) return 16ULL;
    --v;
    for (uint32_t s = 1u; s <= 32u; s <<= 1u) v |= v >> s;
    return v + 1ULL;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        return !HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming)) &&
               !HipFail(hipEventRecord(ev, nullptr)) && !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() { if (ev != nullptr) (void)hipEventDestroy(ev); }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity), off(0u) {}
    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }
    template <typename T>
    T *Alloc(size_t cnt) {
        size_t b = 0u;
        return MulOverflow(cnt, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};

inline bool IsValidDType(int32_t dt) { return dt >= TQEX_TCR_I8 && dt <= TQEX_TCR_I128; }
__host__ __device__ inline bool IsSignedIntDType(int32_t dt) {
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_I64;
}
__host__ __device__ inline bool IsSortable64DType(int32_t dt) {
    return dt >= TQEX_TCR_I8 && dt <= TQEX_TCR_BOOL;
}

inline int32_t ValidateFlatColView(const TqexTcrColumnView &v, uint64_t expected_rows) {
    if (v.storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_JOIN_ERR_UNSUPPORTED;
    if (!IsValidDType(v.dtype) || v.row_count != expected_rows) return TQEX_JOIN_ERR_INVALID_ARG;
    if (expected_rows > 0ULL) {
        if (v.dtype == TQEX_TCR_VARCHAR) {
            if (!v.offsets || (v.byte_count > 0ULL && !v.data)) return TQEX_JOIN_ERR_INVALID_ARG;
        } else if (!v.data) {
            return TQEX_JOIN_ERR_INVALID_ARG;
        }
    }
    return TQEX_JOIN_OK;
}

inline JoinKeyColumnDevice MakeKeyColDevice(const TqexTcrColumnView &v, uint8_t is_ndf) {
    JoinKeyColumnDevice c{};
    c.data = v.data;
    c.valid_bits = v.valid_bits;
    c.row_count = v.row_count;
    c.dtype = v.dtype;
    c.has_nulls = (v.valid_bits != nullptr) ? 1u : 0u;
    c.is_not_distinct_from = is_ndf;
    c.str.char_arr = (v.dtype == TQEX_TCR_VARCHAR) ? static_cast<const uint8_t *>(v.data) : nullptr;
    c.str.offsets = v.offsets;
    c.str.lengths = v.lengths;
    return c;
}

inline int32_t ResolveSpecKeyCol(const TqexTcrColumnView &v, uint64_t expected_rows,
                                 uint8_t is_ndf, int32_t device_id,
                                 std::vector<std::shared_ptr<void>> &pins,
                                 JoinKeyColumnDevice &out) {
    out = JoinKeyColumnDevice{};
    if (v.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        const int32_t rc = ValidateFlatColView(v, expected_rows);
        if (rc != TQEX_JOIN_OK) return rc;
        out = MakeKeyColDevice(v, is_ndf);
        return TQEX_JOIN_OK;
    }
    if (!IsValidDType(v.dtype) ||
        (expected_rows > 0ULL && v.row_count != 0ULL && v.row_count != expected_rows)) {
        return TQEX_JOIN_ERR_INVALID_ARG;
    }
    out.row_count = expected_rows;
    out.dtype = v.dtype;
    out.is_not_distinct_from = is_ndf ? 1u : 0u;
    if (expected_rows == 0ULL) return TQEX_JOIN_OK;
    if (device_id != 0) return TQEX_JOIN_ERR_UNSUPPORTED;
    const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : expected_rows;
    tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
    auto entry = tqex_gpu_store_internal::Store().Find(ck);
    if (!entry) return TQEX_JOIN_ERR_INVALID_ARG;

    if (v.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF &&
        v.indexed_row_ids == nullptr && v.dtype != TQEX_TCR_VARCHAR && v.dtype != TQEX_TCR_I128) {
        auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows != expected_rows) return TQEX_JOIN_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TQEX_JOIN_ERR_UNSUPPORTED;
        }
        if ((v.dtype == TQEX_TCR_F32 && ff->width != 4u) ||
            (v.dtype == TQEX_TCR_F64 && ff->width != 8u)) {
            return TQEX_JOIN_ERR_UNSUPPORTED;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.has_nulls = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.valid_is_u8 = out.has_nulls;
        out.fixed_width = ff->width;
        return TQEX_JOIN_OK;
    }
    if ((v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
         v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) && v.dtype == TQEX_TCR_VARCHAR) {
        const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TQEX_JOIN_ERR_UNSUPPORTED;
        bool any_null = (v.indexed_allow_null_sentinel != 0u);
        if (flex.kind == 1) {
            if (!entry->vnative || (v.indexed_row_ids == nullptr && entry->vnative->total_rows != expected_rows)) {
                return TQEX_JOIN_ERR_INVALID_ARG;
            }
            any_null = any_null || (entry->vnative->has_null != 0u || entry->vnative->null_rows > 0ULL);
            for (uint32_t s = 0u; !any_null && s < entry->vnative->num_segs; ++s) {
                if (entry->vnative->h_segs[s].valid_kind != tqex_gpu_store::TQEX_VALID_ALL_VALID) {
                    any_null = true;
                }
            }
        } else {
            if (!entry->vdict || (v.indexed_row_ids == nullptr && entry->vdict->total_rows != expected_rows)) {
                return TQEX_JOIN_ERR_INVALID_ARG;
            }
            any_null = any_null || (entry->vdict->null_rows > 0ULL);
        }
        pins.push_back(std::move(entry));
        out.str.encoding_kind = 4u;
        out.str.flex = flex;
        out.has_nulls = any_null ? 1u : 0u;
        return TQEX_JOIN_OK;
    }
    return TQEX_JOIN_ERR_UNSUPPORTED;
}

using tqex_join_codec::CompareKeyPair3Val;
using tqex_join_codec::EncodeSortableU64;
using tqex_join_codec::LoadSignedI64;

__host__ __device__ inline int8_t SqlAnd3Val(int8_t a, int8_t b) {
    if (a == 0 || b == 0) return int8_t{0};
    return (a == 1 && b == 1) ? int8_t{1} : int8_t{-1};
}

// ---------------------------------------------------------------------------
// Inline Device Residual ExprProgram Evaluator over (build_row, probe_row)
// ---------------------------------------------------------------------------

struct ResidualBundleDev {
    TqexExprProgramDesc prog;
    tqex_expr::ExprProgramMeta meta;
    tqex_hash_join_core::MultiTableColDev cols[kMaxCombinedExprCols];
    uint32_t num_build_cols;
    uint32_t num_total_cols;
    uint8_t active;
    uint8_t _pad[7];
};

// The wide evaluator covers typed comparisons and checked arithmetic. Keep
// unsupported instructions out of the VM rather than interpreting a stale
// register. Fixed-width scalar and string plans have their own shared policy.
inline bool SupportsWideResidual(const TqexExprInstr &ins, uint8_t input_type) {
    switch (ins.opcode) {
    case TQEX_EOP_COLUMN: case TQEX_EOP_CONSTANT: case TQEX_EOP_STRING_SLICE_LIT:
    case TQEX_EOP_REFERENCE: case TQEX_EOP_EQUAL: case TQEX_EOP_NOT_EQUAL:
    case TQEX_EOP_LESS_THAN: case TQEX_EOP_LESS_THAN_OR_EQUAL:
    case TQEX_EOP_GREATER_THAN: case TQEX_EOP_GREATER_THAN_OR_EQUAL:
    case TQEX_EOP_IS_DISTINCT_FROM: case TQEX_EOP_IS_NOT_DISTINCT_FROM:
    case TQEX_EOP_AND: case TQEX_EOP_OR: case TQEX_EOP_NOT:
    case TQEX_EOP_IS_NULL: case TQEX_EOP_IS_NOT_NULL:
    case TQEX_EOP_CASE_WHEN: case TQEX_EOP_COALESCE: case TQEX_EOP_NULLIF:
    case TQEX_EOP_ADD: case TQEX_EOP_SUBTRACT: case TQEX_EOP_MULTIPLY:
    case TQEX_EOP_DECIMAL_ADD: case TQEX_EOP_DECIMAL_SUBTRACT: case TQEX_EOP_DECIMAL_MULTIPLY:
    case TQEX_EOP_DECIMAL128_ADD: case TQEX_EOP_DECIMAL128_SUB: case TQEX_EOP_DECIMAL128_MUL:
    case TQEX_EOP_NEG: case TQEX_EOP_ABS: case TQEX_EOP_STRING_SUBSTR:
        return true;
    case TQEX_EOP_DIVIDE: case TQEX_EOP_INT_DIV: case TQEX_EOP_MOD:
        return ins.result_type != TQEX_TCR_I128 && input_type != TQEX_TCR_I128;
    case TQEX_EOP_CAST:
        if (ins.flags & tqex_expr_cast::kLogicalCast) return false;
        return ins.result_type == TQEX_TCR_I128 ? tqex_expr::IsSignedIntDType(input_type)
                                                : input_type != TQEX_TCR_I128;
    default:
        return tqex_expr::IsTemporalOpcode(ins.opcode);
    }
}

inline int32_t PrepareResidualBundle(const TqexExprProgramDesc *prog,
                                     const TqexTcrTableDesc *build_table,
                                     const TqexTcrTableDesc *probe_table,
                                     ResidualBundleDev &out) {
    std::memset(&out, 0, sizeof(out));
    if (prog == nullptr) return TQEX_JOIN_OK;
    if (prog->collation_is_non_binary != 0u) return TQEX_JOIN_ERR_NON_BINARY_COLLATION;

    const uint32_t nb = build_table->num_cols;
    const uint32_t np = probe_table->num_cols;
    uint8_t original[TQEX_EXPR_MAX_INSTRUCTIONS];
    if (!tqex_join_codec::CompactJoinProgramInputs(*prog, static_cast<uint64_t>(nb) + np,
                                                   out.prog, original)) return TQEX_JOIN_ERR_INVALID_ARG;
    if (out.prog.num_inputs > kMaxCombinedExprCols) return TQEX_JOIN_ERR_UNSUPPORTED;
    TqexTcrColumnView combined[kMaxCombinedExprCols]{};
    for (uint32_t i = 0u; i < out.prog.num_inputs; ++i) {
        const uint32_t src = original[i];
        const bool build = src < nb;
        const auto &table = build ? *build_table : *probe_table;
        const auto &col = table.cols[build ? src : src - nb];
        const int32_t rc = ValidateFlatColView(col, table.row_count);
        if (rc != TQEX_JOIN_OK) return rc;
        combined[i] = col;
        combined[i].row_count = 0ULL;
        out.cols[i].col = tqex_expr::MakeDeviceCol(col);
        out.cols[i].table_idx = build ? 0u : 1u;
        if (build) ++out.num_build_cols;
    }

    TqexTcrColumnView dummy_dst{};
    dummy_dst.dtype = TQEX_TCR_BOOL;
    dummy_dst.storage_kind = TQEX_TCR_STORAGE_FLAT;
    uint64_t dummy_rows = 0ULL;
    const int32_t vrc = tqex_expr::ValidateAndAnalyzeProgram(
        &out.prog, combined, out.prog.num_inputs, nullptr, 0u, &dummy_dst, TQEX_EXPR_MAX_REGISTERS, true, out.meta,
        dummy_rows);
    if (vrc == TQEX_EXPR_ERR_NON_BINARY_COLLATION) return TQEX_JOIN_ERR_NON_BINARY_COLLATION;
    if (vrc == TQEX_EXPR_ERR_UNSUPPORTED || vrc == TQEX_EXPR_ERR_PROGRAM_TOO_LARGE) {
        return TQEX_JOIN_ERR_UNSUPPORTED;
    }
    if (vrc != TQEX_EXPR_OK) return TQEX_JOIN_ERR_INVALID_ARG;
    if (out.meta.uses_string_preds != 0u) return TQEX_JOIN_ERR_UNSUPPORTED;
    for (uint16_t pc = 0; pc < out.prog.num_instructions; ++pc) {
        const auto &ins = out.prog.instructions[pc];
        const bool supported = out.meta.uses_int128
            ? SupportsWideResidual(ins, out.meta.src0_dtype[pc])
            : tqex_hash_join_core::IsSupportedMultiTableOpcode(ins.opcode);
        if (!supported) return TQEX_JOIN_ERR_UNSUPPORTED;
    }

    out.num_total_cols = out.prog.num_inputs;
    out.active = 1u;
    return TQEX_JOIN_OK;
}

static __device__ __noinline__ int8_t EvalWideResidualPair(const ResidualBundleDev &rb, uint64_t build_row,
                                                           uint64_t probe_row, bool &any_failure) {
    const TqexExprProgramDesc &prog = rb.prog;
    const tqex_expr::ExprProgramMeta &meta = rb.meta;
    uint64_t reg[TQEX_EXPR_MAX_REGISTERS]{};
    tqex_semantics::SignedI128 r128[TQEX_EXPR_MAX_REGISTERS]{};
    tqex_expr::ExprStrSlice sreg[TQEX_EXPR_MAX_REGISTERS]{};
    uint32_t vmask = 0u, pending = 0u;
    auto gv = [&](uint8_t r) { return ((vmask >> r) & 1u) != 0u; };
    auto sv = [&](uint8_t r, bool v) { vmask = v ? (vmask | (1u << r)) : (vmask & ~(1u << r)); };
    auto copy_reg = [&](uint8_t dt, uint8_t d, uint8_t s) {
        if (dt == TQEX_TCR_VARCHAR) sreg[d] = sreg[s];
        else if (dt == TQEX_TCR_I128) r128[d] = r128[s];
        else reg[d] = reg[s];
        sv(d, gv(s));
    };

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        bool ovf = false;
        uint8_t chosen = 0u;
        const TqexExprInstr &ins = prog.instructions[pc];
        const uint8_t op = ins.opcode, dst = ins.dst_reg, s0 = ins.src0_reg, s1 = ins.src1_reg,
                      s2 = ins.src2_reg, dt = ins.result_type, s0_dt = meta.src0_dtype[pc],
                      s1_dt = meta.src1_dtype[pc];
        switch (op) {
        case TQEX_EOP_COLUMN: {
            const uint64_t r = (s0 < rb.num_build_cols) ? build_row : probe_row;
            bool v = false;
            const auto &input = rb.cols[s0].col;
            if (dt == TQEX_TCR_VARCHAR) tqex_expr::LoadStrSliceFromCol(input, r, sreg[dst], v);
            else if (dt == TQEX_TCR_I128) {
                v = tqex_expr::ColRowValid(input, r);
                const TqexTcrI128 raw = v ? static_cast<const TqexTcrI128 *>(input.data)[r] : TqexTcrI128{0ULL, 0LL};
                r128[dst] = {raw.lo, raw.hi};
            } else tqex_expr::LoadScalar64FromCol(input, r, reg[dst], v);
            sv(dst, v);
            break;
        }
        case TQEX_EOP_CONSTANT:
        case TQEX_EOP_STRING_SLICE_LIT: {
            const bool is_null = (ins.flags & tqex_expr::kInstrFlagConstNull) != 0u;
            if (dt == TQEX_TCR_VARCHAR) {
                const TqexExprStringLit &lit = prog.string_lits[s0];
                sreg[dst] = is_null ? tqex_expr::ExprStrSlice{nullptr, 0u, 0u}
                                    : tqex_expr::ExprStrSlice{prog.string_pool + lit.offset, lit.length, s0};
                sv(dst, !is_null);
            } else if (dt == TQEX_TCR_I128) {
                r128[dst] = is_null ? tqex_semantics::SignedI128{0ULL, 0LL}
                                    : tqex_semantics::SignedI128{static_cast<uint64_t>(ins.imm_i64), static_cast<int64_t>(ins.imm_u64)};
                sv(dst, !is_null);
            } else { bool v = false; tqex_expr::EvalConstScalar64(ins, reg[dst], v); sv(dst, v); }
            break;
        }
        case TQEX_EOP_REFERENCE: copy_reg(dt, dst, s0); break;
        case TQEX_EOP_ADD: case TQEX_EOP_SUBTRACT: case TQEX_EOP_MULTIPLY: case TQEX_EOP_DIVIDE:
        case TQEX_EOP_INT_DIV: case TQEX_EOP_MOD: case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT: case TQEX_EOP_DECIMAL_MULTIPLY: {
            if (!gv(s0) || !gv(s1)) { reg[dst] = 0ULL; sv(dst, false); break; }
            if (dt == TQEX_TCR_I128) {
                tqex_semantics::SignedI128 out{0ULL, 0LL};
                const bool ok = (op == TQEX_EOP_ADD || op == TQEX_EOP_DECIMAL_ADD) ? tqex_semantics::CheckedAddI128(r128[s0], r128[s1], out)
                    : ((op == TQEX_EOP_SUBTRACT || op == TQEX_EOP_DECIMAL_SUBTRACT) ? tqex_semantics::CheckedSubI128(r128[s0], r128[s1], out)
                                                                                     : tqex_semantics::CheckedMulI128(r128[s0], r128[s1], out));
                if (!ok) ovf = true;
                r128[dst] = out; sv(dst, ok);
            } else {
                bool rv = true;
                tqex_expr::EvalArith64(op, dt, s0_dt, s1_dt, ins.aux_u8, ins.imm_i64, reg[s0], reg[s1], reg[dst], rv, ovf);
                sv(dst, rv);
            }
            break;
        }
        case TQEX_EOP_DECIMAL128_ADD: case TQEX_EOP_DECIMAL128_SUB: case TQEX_EOP_DECIMAL128_MUL: {
            if (!gv(s0) || !gv(s1)) { r128[dst] = {0ULL, 0LL}; sv(dst, false); break; }
            const auto a = (s0_dt == TQEX_TCR_I128) ? r128[s0] : tqex_semantics::MakeI128FromI64(static_cast<int64_t>(reg[s0]));
            const auto b = (s1_dt == TQEX_TCR_I128) ? r128[s1] : tqex_semantics::MakeI128FromI64(static_cast<int64_t>(reg[s1]));
            tqex_semantics::SignedI128 out{0ULL, 0LL};
            const bool ok = (op == TQEX_EOP_DECIMAL128_ADD) ? tqex_semantics::CheckedAddI128(a, b, out)
                : ((op == TQEX_EOP_DECIMAL128_SUB) ? tqex_semantics::CheckedSubI128(a, b, out) : tqex_semantics::CheckedMulI128(a, b, out));
            if (!ok || !tqex_semantics::Decimal128FitsWidth(out, ins.aux_u8 ? ins.aux_u8 : 38u)) { ovf = true; sv(dst, false); }
            else { r128[dst] = out; sv(dst, true); }
            break;
        }
        case TQEX_EOP_NEG: case TQEX_EOP_ABS: {
            if (!gv(s0)) { reg[dst] = 0ULL; sv(dst, false); break; }
            if (dt == TQEX_TCR_I128) {
                tqex_semantics::SignedI128 out = r128[s0];
                const bool ok = (op == TQEX_EOP_ABS && out.hi >= 0LL) || tqex_semantics::CheckedNegI128(out, out);
                if (!ok) ovf = true;
                r128[dst] = out; sv(dst, ok);
            } else { tqex_expr::EvalUnary64(op, dt, reg[s0], reg[dst], ovf); sv(dst, true); }
            break;
        }
        case TQEX_EOP_EQUAL: case TQEX_EOP_NOT_EQUAL: case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL: case TQEX_EOP_GREATER_THAN: case TQEX_EOP_GREATER_THAN_OR_EQUAL: {
            if (!gv(s0) || !gv(s1)) { reg[dst] = 0ULL; sv(dst, false); break; }
            const bool r = (s0_dt == TQEX_TCR_VARCHAR) ? tqex_expr::EvalCompareStr(op, sreg[s0], sreg[s1])
                : ((s0_dt == TQEX_TCR_I128) ? tqex_expr::ApplyCmpResult(op, tqex_semantics::CmpI128(r128[s0], r128[s1]))
                                            : tqex_expr::EvalCompare64(op, s0_dt, reg[s0], reg[s1]));
            reg[dst] = r ? 1ULL : 0ULL; sv(dst, true);
            break;
        }
        case TQEX_EOP_IS_DISTINCT_FROM: case TQEX_EOP_IS_NOT_DISTINCT_FROM: {
            const bool a = gv(s0), b = gv(s1);
            bool eq = !a && !b;
            if (a && b) {
                eq = (s0_dt == TQEX_TCR_VARCHAR) ? tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, sreg[s0], sreg[s1])
                    : ((s0_dt == TQEX_TCR_I128) ? tqex_semantics::CmpI128(r128[s0], r128[s1]) == 0
                                                 : tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, s0_dt, reg[s0], reg[s1]));
            }
            reg[dst] = (op == TQEX_EOP_IS_DISTINCT_FROM ? !eq : eq) ? 1ULL : 0ULL;
            sv(dst, true);
            break;
        }
        case TQEX_EOP_AND: case TQEX_EOP_OR: {
            bool ov = false, oval = false;
            if (op == TQEX_EOP_AND) tqex_semantics::SqlAnd(reg[s0] != 0ULL, gv(s0), reg[s1] != 0ULL, gv(s1), ov, oval);
            else tqex_semantics::SqlOr(reg[s0] != 0ULL, gv(s0), reg[s1] != 0ULL, gv(s1), ov, oval);
            reg[dst] = ov ? 1ULL : 0ULL; sv(dst, oval);
            break;
        }
        case TQEX_EOP_NOT: reg[dst] = (gv(s0) && reg[s0] == 0ULL) ? 1ULL : 0ULL; sv(dst, gv(s0)); break;
        case TQEX_EOP_IS_NULL: case TQEX_EOP_IS_NOT_NULL:
            reg[dst] = ((op == TQEX_EOP_IS_NULL) ? !gv(s0) : gv(s0)) ? 1ULL : 0ULL; sv(dst, true); break;
        case TQEX_EOP_CAST:
            if (!gv(s0)) { reg[dst] = 0ULL; sv(dst, false); break; }
            if (dt == TQEX_TCR_I128 && tqex_expr::IsSignedIntDType(s0_dt)) r128[dst] = tqex_semantics::MakeI128FromI64(static_cast<int64_t>(reg[s0]));
            else tqex_expr::EvalCast64(s0_dt, dt, reg[s0], reg[dst], ovf);
            sv(dst, true);
            break;
        case TQEX_EOP_CASE_WHEN: case TQEX_EOP_COALESCE:
            chosen = op == TQEX_EOP_CASE_WHEN ? ((gv(s0) && reg[s0] != 0ULL) ? s1 : s2) : (gv(s0) ? s0 : s1);
            copy_reg(dt, dst, chosen);
            break;
        case TQEX_EOP_NULLIF: {
            bool null_out = !gv(s0);
            if (!null_out && gv(s1)) {
                null_out = (dt == TQEX_TCR_VARCHAR) ? tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, sreg[s0], sreg[s1])
                    : ((dt == TQEX_TCR_I128) ? (tqex_semantics::CmpI128(r128[s0], r128[s1]) == 0)
                                             : tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, dt, reg[s0], reg[s1]));
            }
            if (null_out) sv(dst, false); else copy_reg(dt, dst, s0);
            break;
        }
        case TQEX_EOP_EXTRACT_YEAR: case TQEX_EOP_DATE_TRUNC_SECOND: case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR: case TQEX_EOP_DATE_TRUNC_DAY: case TQEX_EOP_EXTRACT_MINUTE:
        case TQEX_EOP_DATE_TRUNC_WEEK: case TQEX_EOP_DATE_TRUNC_MONTH:
        case TQEX_EOP_DATE_TRUNC_QUARTER: case TQEX_EOP_DATE_TRUNC_YEAR:
        case TQEX_EOP_EXTRACT_SECOND: case TQEX_EOP_EXTRACT_HOUR: case TQEX_EOP_EXTRACT_DAY:
        case TQEX_EOP_EXTRACT_MONTH: case TQEX_EOP_EXTRACT_QUARTER: case TQEX_EOP_EXTRACT_DOW:
        case TQEX_EOP_EXTRACT_DOY: case TQEX_EOP_EXTRACT_WEEK: case TQEX_EOP_EXTRACT_EPOCH:
        case TQEX_EOP_TIMESTAMP_TO_DATE:
            if (!gv(s0)) { reg[dst] = 0ULL; sv(dst, false); }
            else {
                bool tv = true;
                tqex_expr::EvalTemporal64(op, s0_dt, dt, reg[s0], reg[dst], &tv);
                sv(dst, tv);
            }
            break;
        case TQEX_EOP_STRING_SUBSTR: {
            const uint8_t m = meta.substr_mode[pc];
            const bool rs = (m & tqex_expr::kSubstrModeRegStart) != 0u, rl = (m & tqex_expr::kSubstrModeRegLen) != 0u;
            if (!gv(s0) || (rs && !gv(s1)) || (rl && !gv(s2))) { sreg[dst] = {nullptr, 0u, 0u}; sv(dst, false); }
            else {
                const int64_t st = rs ? static_cast<int64_t>(reg[s1]) : ins.imm_i64;
                const bool to_end = !rl && (ins.imm_u64 == UINT64_MAX);
                const int64_t ln = rl ? static_cast<int64_t>(reg[s2]) : (to_end ? 0LL : static_cast<int64_t>(ins.imm_u64));
                sreg[dst] = tqex_expr::EvalSubstringSlice(sreg[s0], st, ln, to_end, (ins.flags & tqex_expr::kInstrFlagUtf8) != 0u);
                sv(dst, true);
            }
            break;
        }
        default: any_failure = true; return int8_t{-1};
        }
        if (ovf || pending) {
            pending = tqex_expr::PropagateRowError(pending, ovf, op, dst, s0, s1, s2, chosen, meta.substr_mode[pc]);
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
    tqex_expr::ExprStrSlice text{};
    uint64_t scalar = 0ULL;
    bool valid = false, failed = false;
    tqex_hash_join_core::EvalJoinExpr(rb.prog, rb.meta, rb.cols, rows, scalar, text, valid, failed);
    if (failed) ovf = true;
    return !valid ? int8_t{-1} : (scalar ? int8_t{1} : int8_t{0});
}

// ---------------------------------------------------------------------------
// Blocked Bloom Filter + Signed-Int ZoneMap Build Kernel
// ---------------------------------------------------------------------------

struct BloomBuildKeyColDev {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t is_not_distinct_from;
    uint8_t fixed_width; // 0 = flat native dtype width, else 1/2/4/8 for GpuFixedCol
    uint8_t valid_is_u8; // 1 iff valid_u8 is active instead of valid_bits
    uint8_t is_flex_str; // 1 iff flex_str (VARCHAR_NATIVE_REF / VARCHAR_DICT_REF) is active
    uint8_t _pad[3];
    tqex_gpu_store_internal::FlexStrColDev flex_str;
};

struct BloomBuildMetaDev {
    BloomBuildKeyColDev keys[TQEX_HASH_JOIN_MAX_KEYS];
    uint32_t num_keys;
    uint32_t track_zonemap;
};

__device__ __forceinline__ uint64_t BloomHashBytesFnv1a(const uint8_t *ptr, uint32_t len) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(ptr[i]);
        h *= 0x100000001B3ULL;
    }
    return tqex_join_codec::SplitMix64(h ^ (static_cast<uint64_t>(len) << 32u));
}

__device__ __forceinline__ uint64_t BloomHashFsstFnv1a(const uint8_t *cbytes, uint32_t clen,
                                                       const uint64_t *sym, const uint8_t *slen) {
    uint64_t h = 0xCBF29CE484222325ULL;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t code = cbytes[i++];
        if (code == 255u) {
            if (i < clen) {
                h ^= static_cast<uint64_t>(cbytes[i++]);
                h *= 0x100000001B3ULL;
                ++n;
            }
        } else {
            const uint8_t L = slen[code];
            uint64_t w = sym[code];
            for (uint8_t j = 0u; j < L; ++j) {
                h ^= static_cast<uint64_t>(w & 0xFFu);
                h *= 0x100000001B3ULL;
                w >>= 8u;
                ++n;
            }
        }
    }
    return tqex_join_codec::SplitMix64(h ^ (static_cast<uint64_t>(n) << 32u));
}

__device__ __forceinline__ int64_t BloomReadSignedNarrowI64(const void *data, uint8_t width,
                                                            uint64_t row) {
    if (width == 1u) return static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
    if (width == 2u) return static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
    if (width == 4u) return static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
    return static_cast<const int64_t *>(data)[row];
}

__device__ __forceinline__ void EvalBloomBuildKey(const BloomBuildKeyColDev &col, uint64_t row,
                                                  bool &valid_out, uint64_t &hash_out,
                                                  int64_t &signed_val_out) {
    signed_val_out = 0LL;
    if (col.dtype == TQEX_TCR_VARCHAR) {
        if (col.is_flex_str != 0u) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp =
                tqex_gpu_store_internal::ReadFlexStrRowDev(col.flex_str, row, sym, slen);
            if (sp.is_null != 0u) {
                valid_out = false;
                hash_out = 0ULL;
                return;
            }
            valid_out = true;
            if (sp.len == 0u) {
                hash_out = BloomHashBytesFnv1a(nullptr, 0u);
            } else if (sp.is_fsst != 0u && sym != nullptr && slen != nullptr) {
                hash_out = BloomHashFsstFnv1a(sp.ptr, sp.len, sym, slen);
            } else {
                hash_out = BloomHashBytesFnv1a(sp.ptr, sp.len);
            }
            return;
        }
        valid_out = (col.has_nulls == 0u) || tqex_join_codec::RowIsValid(col.valid_bits, row);
        if (!valid_out) {
            hash_out = 0ULL;
            return;
        }
        const uint32_t off = col.offsets[row];
        const uint32_t len =
            (col.lengths != nullptr) ? col.lengths[row] : (col.offsets[row + 1u] - off);
        const uint8_t *ptr =
            (len > 0u && col.data != nullptr) ? (static_cast<const uint8_t *>(col.data) + off)
                                              : nullptr;
        hash_out = BloomHashBytesFnv1a(ptr, len);
        return;
    }

    if (col.has_nulls == 0u) {
        valid_out = true;
    } else if (col.valid_is_u8 != 0u) {
        valid_out = (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    } else {
        valid_out = tqex_join_codec::RowIsValid(col.valid_bits, row);
    }
    if (!valid_out) {
        hash_out = 0ULL;
        return;
    }

    if (col.fixed_width != 0u) {
        if (col.dtype == TQEX_TCR_F32) {
            hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(
                tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row])));
            return;
        }
        if (col.dtype == TQEX_TCR_F64) {
            hash_out = tqex_join_codec::SplitMix64(
                tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]));
            return;
        }
        const int64_t sv = BloomReadSignedNarrowI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TQEX_TCR_I8:
        case TQEX_TCR_I16:
        case TQEX_TCR_I32:
        case TQEX_TCR_I64:
            signed_val_out = sv;
            hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(sv));
            return;
        case TQEX_TCR_U8:
            hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(sv) & 0xFFULL);
            return;
        case TQEX_TCR_U16:
            hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(sv) & 0xFFFFULL);
            return;
        case TQEX_TCR_U32:
            hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(sv) & 0xFFFFFFFFULL);
            return;
        case TQEX_TCR_U64:
            hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(sv));
            return;
        case TQEX_TCR_BOOL:
            hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(sv != 0LL));
            return;
        default:
            hash_out = 0ULL;
            return;
        }
    }

    switch (col.dtype) {
    case TQEX_TCR_I8:
        signed_val_out = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
        hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TQEX_TCR_I16:
        signed_val_out = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
        hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TQEX_TCR_I32:
        signed_val_out = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
        hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TQEX_TCR_I64:
        signed_val_out = static_cast<const int64_t *>(col.data)[row];
        hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(signed_val_out));
        return;
    case TQEX_TCR_U8:
        hash_out = tqex_join_codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]));
        return;
    case TQEX_TCR_U16:
        hash_out = tqex_join_codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]));
        return;
    case TQEX_TCR_U32:
        hash_out = tqex_join_codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]));
        return;
    case TQEX_TCR_U64:
        hash_out = tqex_join_codec::SplitMix64(static_cast<const uint64_t *>(col.data)[row]);
        return;
    case TQEX_TCR_BOOL:
        hash_out = tqex_join_codec::SplitMix64(
            static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row] != 0u));
        return;
    case TQEX_TCR_F32:
        hash_out = tqex_join_codec::SplitMix64(static_cast<uint64_t>(
            tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row])));
        return;
    case TQEX_TCR_F64:
        hash_out = tqex_join_codec::SplitMix64(
            tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]));
        return;
    case TQEX_TCR_I128: {
        const TqexTcrI128 v = static_cast<const TqexTcrI128 *>(col.data)[row];
        hash_out = tqex_join_codec::CombineHash64(
            tqex_join_codec::SplitMix64(v.lo),
            tqex_join_codec::SplitMix64(static_cast<uint64_t>(v.hi)));
        return;
    }
    default:
        hash_out = 0ULL;
        return;
    }
}

inline int32_t ResolveBloomBuildKeyCol(const TqexTcrColumnView &v, uint64_t build_rows,
                                       uint8_t is_ndf, int32_t device_id,
                                       std::vector<std::shared_ptr<void>> &pins,
                                       BloomBuildKeyColDev &out) {
    out = BloomBuildKeyColDev{};
    if (!IsValidDType(v.dtype) ||
        (build_rows > 0ULL && v.row_count != 0ULL && v.row_count != build_rows)) {
        return TQEX_JOIN_ERR_INVALID_ARG;
    }
    out.dtype = v.dtype;
    out.is_not_distinct_from = is_ndf ? 1u : 0u;

    if (v.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        if (build_rows > 0ULL) {
            if (v.dtype == TQEX_TCR_VARCHAR) {
                if (!v.offsets || (v.byte_count > 0ULL && !v.data)) return TQEX_JOIN_ERR_INVALID_ARG;
            } else if (!v.data) {
                return TQEX_JOIN_ERR_INVALID_ARG;
            }
        }
        out.data = v.data;
        out.offsets = v.offsets;
        out.lengths = v.lengths;
        out.valid_bits = v.valid_bits;
        out.has_nulls = (v.valid_bits != nullptr) ? 1u : 0u;
        return TQEX_JOIN_OK;
    }

    if (v.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF) {
        if (v.indexed_row_ids != nullptr || v.dtype == TQEX_TCR_VARCHAR || v.dtype == TQEX_TCR_I128) {
            return TQEX_JOIN_ERR_UNSUPPORTED;
        }
        if (build_rows == 0ULL) return TQEX_JOIN_OK;
        if (device_id != 0) return TQEX_JOIN_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : build_rows;
        tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_JOIN_ERR_INVALID_ARG;
        auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < build_rows) return TQEX_JOIN_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TQEX_JOIN_ERR_UNSUPPORTED;
        }
        if ((v.dtype == TQEX_TCR_F32 && ff->width != 4u) ||
            (v.dtype == TQEX_TCR_F64 && ff->width != 8u)) {
            return TQEX_JOIN_ERR_UNSUPPORTED;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.has_nulls = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.valid_is_u8 = (out.valid_u8 != nullptr) ? 1u : 0u;
        out.fixed_width = ff->width;
        return TQEX_JOIN_OK;
    }

    if (v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        if (v.dtype != TQEX_TCR_VARCHAR) return TQEX_JOIN_ERR_UNSUPPORTED;
        out.is_flex_str = 1u;
        if (build_rows == 0ULL) return TQEX_JOIN_OK;
        if (device_id != 0) return TQEX_JOIN_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : build_rows;
        tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_JOIN_ERR_INVALID_ARG;
        const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TQEX_JOIN_ERR_UNSUPPORTED;
        if (flex.kind == 1) {
            if (!entry->vnative || (v.indexed_row_ids == nullptr && entry->vnative->total_rows < build_rows)) {
                return TQEX_JOIN_ERR_INVALID_ARG;
            }
            out.has_nulls =
                (entry->vnative->has_null || entry->vnative->null_rows > 0ULL ||
                 v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        } else {
            if (!entry->vdict || (v.indexed_row_ids == nullptr && entry->vdict->total_rows < build_rows)) {
                return TQEX_JOIN_ERR_INVALID_ARG;
            }
            out.has_nulls =
                (entry->vdict->null_rows > 0ULL || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
        }
        pins.push_back(std::move(entry));
        out.flex_str = flex;
        return TQEX_JOIN_OK;
    }

    return TQEX_JOIN_ERR_UNSUPPORTED;
}

__global__ void BuildBloomAndZoneMapKernel(const BloomBuildMetaDev *meta, uint64_t build_rows,
                                           uint32_t *d_bloom_words, uint64_t num_blocks,
                                           int64_t *d_minmax_i64, uint32_t *d_has_valid_zm) {
    __shared__ int64_t s_min[kBlockThreads];
    __shared__ int64_t s_max[kBlockThreads];
    __shared__ uint8_t s_has[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint32_t num_keys = meta->num_keys;
    const bool do_zm = (meta->track_zonemap != 0u);
    int64_t lmin = INT64_MAX, lmax = INT64_MIN;
    uint8_t lhas = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; row < build_rows;
         row += stride) {
        uint64_t h = 0x243F6A8885A308D3ULL;
        bool null_reject = false;
        for (uint32_t k = 0u; k < num_keys; ++k) {
            bool valid = false;
            uint64_t kh = 0ULL;
            int64_t sv = 0LL;
            EvalBloomBuildKey(meta->keys[k], row, valid, kh, sv);
            if (!valid) {
                if (meta->keys[k].is_not_distinct_from == 0u) {
                    null_reject = true;
                    break;
                }
                h = tqex_join_codec::CombineHash64(
                    h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
            } else {
                if (do_zm && k == 0u) {
                    if (sv < lmin) lmin = sv;
                    if (sv > lmax) lmax = sv;
                    lhas = 1u;
                }
                h = tqex_join_codec::CombineHash64(h, kh);
            }
        }
        if (!null_reject) {
            if (h == 0ULL) h = 1ULL;
            BloomInsertDev(d_bloom_words, num_blocks, h);
        }
    }
    if (do_zm) {
        s_min[tid] = lmin;
        s_max[tid] = lmax;
        s_has[tid] = lhas;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s && s_has[tid + s] != 0u) {
                if (s_has[tid] == 0u || s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
                if (s_has[tid] == 0u || s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
                s_has[tid] = 1u;
            }
            __syncthreads();
        }
        if (tid == 0u && s_has[0] != 0u) {
            AtomicMinMaxI64<true>(&d_minmax_i64[0], s_min[0]);
            AtomicMinMaxI64<false>(&d_minmax_i64[1], s_max[0]);
            atomicOr(d_has_valid_zm, 1u);
        }
    }
}

__global__ void SampleBloomFillKernel(const uint32_t *d_bloom, uint64_t num_blocks,
                                      uint32_t *d_pop_out) {
    __shared__ uint32_t s_pop[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t sample_blocks = (num_blocks < 256ULL) ? num_blocks : 256ULL;
    uint32_t my_pop = 0u;
    if (tid < sample_blocks) {
        const uint64_t bidx = (static_cast<uint64_t>(tid) * num_blocks) / sample_blocks;
        const uint64_t *w64 = reinterpret_cast<const uint64_t *>(
            d_bloom + bidx * static_cast<uint64_t>(tqex_join_codec::kBloomBlockWords));
        constexpr uint32_t kU64PerBlock = tqex_join_codec::kBloomBlockWords / 2u;
        for (uint32_t i = 0u; i < kU64PerBlock; ++i) {
            my_pop += static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(w64[i])));
        }
    }
    s_pop[tid] = my_pop;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_pop[tid] += s_pop[tid + s];
        __syncthreads();
    }
    if (tid == 0u) *d_pop_out = s_pop[0];
}

// ---------------------------------------------------------------------------
// Key Bundles, Bloom Pushdown & CSR Hash Table Build Kernels (J4 / J6)
// ---------------------------------------------------------------------------

struct JoinKeysBundleDev {
    JoinKeyColumnDevice equi_build[TQEX_HASH_JOIN_MAX_KEYS];
    JoinKeyColumnDevice equi_probe[TQEX_HASH_JOIN_MAX_KEYS];
    uint32_t num_equi;
    uint32_t equi_ndf_mask;

    JoinKeyColumnDevice non_equi_build[TQEX_HASH_JOIN_MAX_KEYS];
    JoinKeyColumnDevice non_equi_probe[TQEX_HASH_JOIN_MAX_KEYS];
    uint8_t non_equi_ops[TQEX_HASH_JOIN_MAX_KEYS];
    uint8_t non_equi_ndf[TQEX_HASH_JOIN_MAX_KEYS];
    uint32_t num_non_equi;

    JoinKeyColumnDevice all_build[TQEX_HASH_JOIN_MAX_KEYS];
    JoinKeyColumnDevice all_probe[TQEX_HASH_JOIN_MAX_KEYS];
    uint8_t all_ops[TQEX_HASH_JOIN_MAX_KEYS];
    uint8_t all_ndf[TQEX_HASH_JOIN_MAX_KEYS];
    uint32_t num_all;
};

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
        if (keys[k].has_nulls && !tqex_join_codec::KeyRowIsValid(keys[k], row)) {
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
        !tqex_join_codec::BloomBlockTest(bp.d_bloom_words, bp.num_blocks, p_hash)) {
        return true;
    }
    return false;
}

__global__ void BuildCsrCountKernel(const JoinKeysBundleDev *kb, uint64_t build_rows,
                                    uint64_t cap_mask, uint32_t *d_bkt_counts,
                                    uint64_t *d_build_hashes, uint32_t *d_null_brows,
                                    uint32_t *d_null_cnt, bool track_nulls) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_rows; b += stride) {
        bool null_reject = false;
        const uint64_t h = tqex_join_codec::HashMultiKeyRow(kb->equi_build, kb->num_equi,
                                                            kb->equi_ndf_mask, b, null_reject);
        if (null_reject) {
            d_build_hashes[b] = 0ULL;
            if (track_nulls && d_null_cnt) {
                if (d_null_brows) d_null_brows[atomicAdd(d_null_cnt, 1u)] = static_cast<uint32_t>(b);
                else atomicOr(d_null_cnt, 1u);
            }
        } else {
            d_build_hashes[b] = h;
            atomicAdd(&d_bkt_counts[h & cap_mask], 1u);
        }
    }
}

__global__ void BuildCsrScatterKernel(const uint64_t *d_build_hashes, uint64_t build_rows,
                                      uint64_t cap_mask, const uint32_t *d_bkt_offsets,
                                      uint32_t *d_bkt_cursor, JoinHashSlot16 *d_entries) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_rows; b += stride) {
        const uint64_t h = d_build_hashes[b];
        if (h == 0ULL) continue;
        const uint64_t slot = h & cap_mask;
        const uint32_t pos = d_bkt_offsets[slot] + atomicAdd(&d_bkt_cursor[slot], 1u);
        const uint32_t end = d_bkt_offsets[slot + 1ULL];
        d_entries[pos] = JoinHashSlot16{
            h, static_cast<uint32_t>(b), (pos + 1u < end) ? (pos + 1u) : tqex_join_codec::kNoNextDup};
    }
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
                const uint64_t ph = tqex_join_codec::HashMultiKeyRow(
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
                                !tqex_join_codec::VerifyJoinRowPairExact(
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

    const bool is_semi = (join_kind == TQEX_JOIN_SEMI);
    const bool is_anti = (join_kind == TQEX_JOIN_ANTI);
    const bool is_single = (join_kind == TQEX_JOIN_SINGLE);
    const bool emit_unm = (join_kind == TQEX_JOIN_LEFT || join_kind == TQEX_JOIN_FULL || is_single);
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
                ph = tqex_join_codec::HashMultiKeyRow(kb->equi_probe, kb->num_equi,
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
                                    !tqex_join_codec::VerifyJoinRowPairExact(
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
                            tqex_join_codec::VerifyJoinRowPairExact(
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

__global__ void ScatterSemiAntiKernel(uint64_t n, const uint64_t *d_offs,
                                      const int32_t *d_semi_first, bool is_semi,
                                      int32_t *d_p, int32_t *d_b) {
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; p < n;
         p += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t pos = d_offs[p];
        if (d_offs[p + 1ULL] > pos) {
            d_p[pos] = static_cast<int32_t>(p);
            if (d_b) d_b[pos] = (is_semi && d_semi_first) ? d_semi_first[p] : -1;
        }
    }
}

__global__ void CountUnmatchedBuildKernel(const uint32_t *d_bits, uint64_t n, uint64_t *d_out) {
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; b < n;
         b += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        d_out[b] = (((d_bits[b >> 5u] >> (b & 31u)) & 1u) != 0u) ? 0ULL : 1ULL;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) d_out[n] = 0ULL;
}

__global__ void ScatterUnmatchedBuildKernel(uint64_t n, const uint64_t *d_offs, uint64_t base_off,
                                            int32_t *d_p, int32_t *d_b) {
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; b < n;
         b += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t pos = d_offs[b];
        if (d_offs[b + 1ULL] > pos) { d_p[base_off + pos] = -1; d_b[base_off + pos] = static_cast<int32_t>(b); }
    }
}

__global__ void FillUnmatchedSideKernel(uint64_t n, bool probe_side, int32_t *d_p, int32_t *d_b) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        if (probe_side) { d_p[i] = static_cast<int32_t>(i); if (d_b) d_b[i] = -1; }
        else { d_p[i] = -1; d_b[i] = static_cast<int32_t>(i); }
    }
}

__global__ void FillValidBitsAllOneKernel(uint64_t *d_valid, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; w < nw;
         w += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t rem = n - (w << 6u);
        d_valid[w] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }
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
    case TQEX_JOIN_CMP_LT:  lo0 = BoundU64(sb, n, pk, true);  hi0 = n; break;
    case TQEX_JOIN_CMP_LE:  lo0 = BoundU64(sb, n, pk, false); hi0 = n; break;
    case TQEX_JOIN_CMP_GT:  lo0 = 0u; hi0 = BoundU64(sb, n, pk, false); break;
    case TQEX_JOIN_CMP_GE:  lo0 = 0u; hi0 = BoundU64(sb, n, pk, true);  break;
    case TQEX_JOIN_CMP_EQ:  lo0 = BoundU64(sb, n, pk, false); hi0 = BoundU64(sb, n, pk, true); break;
    case TQEX_JOIN_CMP_NEQ:
        lo0 = 0u; hi0 = BoundU64(sb, n, pk, false);
        lo1 = BoundU64(sb, n, pk, true); hi1 = n;
        break;
    default: break;
    }
}

__global__ void ExtractValidRangeBuildKernel(const JoinKeysBundleDev *kb, uint32_t pkey,
                                             uint64_t build_rows, uint64_t *d_keys,
                                             uint32_t *d_rows, uint32_t *d_vcnt,
                                             uint32_t *d_nrows, uint32_t *d_ncnt, bool global_null) {
    const JoinKeyColumnDevice &bc = kb->all_build[pkey];
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < build_rows; b += stride) {
        if (global_null && HasAnyNullEqui(kb->equi_build, kb->num_equi, b)) {
            atomicOr(d_ncnt, 1u);
        } else if (tqex_join_codec::KeyRowIsValid(bc, b)) {
            const uint32_t pos = atomicAdd(d_vcnt, 1u);
            d_keys[pos] = EncodeSortableU64(bc, b);
            d_rows[pos] = static_cast<uint32_t>(b);
        } else if (d_nrows && d_ncnt) {
            d_nrows[atomicAdd(d_ncnt, 1u)] = static_cast<uint32_t>(b);
        }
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
    const bool is_semi = (join_kind == TQEX_JOIN_SEMI), is_anti = (join_kind == TQEX_JOIN_ANTI);
    const bool is_single = (join_kind == TQEX_JOIN_SINGLE);
    const bool emit_unm = (join_kind == TQEX_JOIN_LEFT || join_kind == TQEX_JOIN_FULL || is_single);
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
            if (tqex_join_codec::KeyRowIsValid(pc, p) && n_vb > 0u) {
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
                    if (pc.has_nulls && !tqex_join_codec::KeyRowIsValid(pc, p)) {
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

// ---------------------------------------------------------------------------
// Shared Host Drivers (Empty Side, Two-Pass Prefix/Capacity/Unmatched, J4/J6, J5)
// ---------------------------------------------------------------------------

struct TwoPassHostMeta {
    uint32_t flags[5]; // [0]=max_chain, [1]=multi_match, [2]=ovf, [3]=aux0, [4]=aux1
    unsigned long long pruned;
    uint64_t total_probe_out;
    uint64_t total_unm_build;
};

inline uint64_t ResolveEffectiveCapacity(const TqexJoinPlanDesc *plan, const TqexJoinResultDesc *r) {
    uint64_t cap = r->capacity_pairs;
    if (plan->max_output_pairs > 0ULL && (cap == 0ULL || plan->max_output_pairs < cap)) {
        cap = plan->max_output_pairs;
    }
    return cap;
}

inline int32_t UploadBundles(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                             uint8_t *h_meta, JoinKeysBundleDev *d_kb, ResidualBundleDev *d_rb,
                             hipStream_t stream) {
    std::memcpy(h_meta, &kb_h, sizeof(JoinKeysBundleDev));
    if (HipFail(hipMemcpyAsync(d_kb, h_meta, sizeof(JoinKeysBundleDev), hipMemcpyHostToDevice,
                               stream))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (rb_h.active) {
        uint8_t *h_rb = h_meta + AlignUp(sizeof(JoinKeysBundleDev), 64u);
        std::memcpy(h_rb, &rb_h, sizeof(ResidualBundleDev));
        if (HipFail(hipMemcpyAsync(d_rb, h_rb, sizeof(ResidualBundleDev), hipMemcpyHostToDevice,
                                   stream))) {
            return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    return TQEX_JOIN_OK;
}

int32_t RunPrefixAndCapacityCheck(uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                                  int32_t variant, uint64_t effective_cap, bool need_build_matched,
                                  uint64_t *d_probe_counts, uint64_t *d_probe_offsets,
                                  const uint32_t *d_build_matched, uint64_t *d_unm_flags,
                                  uint64_t *d_unm_offsets, const uint32_t *d_flags,
                                  const unsigned long long *d_pruned, void *d_temp,
                                  size_t temp_alloc, TwoPassHostMeta *h_meta,
                                  TqexJoinResultDesc *res, hipStream_t stream) {
    size_t exec_prb = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_prb, d_probe_counts, d_probe_offsets,
                                            static_cast<size_t>(probe_rows + 1ULL), stream))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (need_build_matched) {
        CountUnmatchedBuildKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, stream>>>(
            d_build_matched, build_rows, d_unm_flags);
        if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        size_t exec_unm = temp_alloc;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_unm, d_unm_flags, d_unm_offsets,
                                                static_cast<size_t>(build_rows + 1ULL), stream))) {
            return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipMemcpyAsync(&h_meta->total_unm_build, &d_unm_offsets[build_rows],
                                   sizeof(uint64_t), hipMemcpyDeviceToHost, stream))) {
            return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
    } else {
        h_meta->total_unm_build = 0ULL;
    }

    if (HipFail(hipMemcpyAsync(h_meta->flags, d_flags, sizeof(uint32_t) * 5u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_probe_out, &d_probe_offsets[probe_rows],
                               sizeof(uint64_t), hipMemcpyDeviceToHost, stream))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (d_pruned != nullptr) {
        if (HipFail(hipMemcpyAsync(&h_meta->pruned, d_pruned, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream))) {
            return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
    } else {
        h_meta->pruned = 0ULL;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_JOIN_ERR_KERNEL_LAUNCH;

    const uint64_t total_out = h_meta->total_probe_out + h_meta->total_unm_build;
    res->executed_variant = variant;
    res->max_chain_len_observed = h_meta->flags[0];
    res->bloom_pruned_rows = static_cast<uint64_t>(h_meta->pruned);
    res->out_match_count = total_out;

    if (h_meta->flags[2] != 0u) return TQEX_JOIN_ERR_EXPR_OVERFLOW;
    if (h_meta->flags[1] != 0u) return TQEX_JOIN_SINGLE_MULTI_MATCH;
    if (total_out == 0ULL) return TQEX_JOIN_OK;
    if (total_out > effective_cap) return TQEX_JOIN_ERR_BUFFER_TOO_SMALL;
    if (!res->d_probe_row_ids_out) return TQEX_JOIN_ERR_INVALID_ARG;
    if (join_kind != TQEX_JOIN_SEMI && join_kind != TQEX_JOIN_ANTI && !res->d_build_row_ids_out) {
        return TQEX_JOIN_ERR_INVALID_ARG;
    }
    return 1; // Positive sentinel: proceed to Pass 2 scatter.
}

int32_t HandleEmptySideJoin(uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                            uint64_t effective_cap, int32_t variant, TqexJoinResultDesc *res,
                            int32_t device_id) {
    res->executed_variant = variant;
    res->max_chain_len_observed = 0u;
    res->bloom_pruned_rows = 0ULL;

    auto run_fill = [&](uint64_t n, bool probe_side) -> int32_t {
        res->out_match_count = n;
        if (n == 0ULL) return TQEX_JOIN_OK;
        if (n > effective_cap) return TQEX_JOIN_ERR_BUFFER_TOO_SMALL;
        if (!res->d_probe_row_ids_out ||
            ((!probe_side || join_kind != TQEX_JOIN_ANTI) && !res->d_build_row_ids_out)) {
            return TQEX_JOIN_ERR_INVALID_ARG;
        }
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TQEX_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        FillUnmatchedSideKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            n, probe_side, res->d_probe_row_ids_out, res->d_build_row_ids_out);
        return (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
                   ? TQEX_JOIN_ERR_KERNEL_LAUNCH
                   : TQEX_JOIN_OK;
    };

    if (probe_rows == 0ULL) {
        return (join_kind == TQEX_JOIN_RIGHT || join_kind == TQEX_JOIN_FULL)
                   ? run_fill(build_rows, false)
                   : (res->out_match_count = 0ULL, TQEX_JOIN_OK);
    }
    if (join_kind == TQEX_JOIN_MARK) {
        if (!res->d_mark_values_out) return TQEX_JOIN_ERR_INVALID_ARG;
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TQEX_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream) ||
            HipFail(hipMemsetAsync(res->d_mark_values_out, 0, static_cast<size_t>(probe_rows), stream))) {
            return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (res->d_mark_valid_bits_out) {
            FillValidBitsAllOneKernel<<<GridBlocksFor((probe_rows + 63ULL) >> 6u), kBlockThreads, 0,
                                        stream>>>(res->d_mark_valid_bits_out, probe_rows);
            if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        res->out_match_count = probe_rows;
        return TQEX_JOIN_OK;
    }
    if (join_kind == TQEX_JOIN_INNER || join_kind == TQEX_JOIN_RIGHT || join_kind == TQEX_JOIN_SEMI) {
        res->out_match_count = 0ULL;
        return TQEX_JOIN_OK;
    }
    return run_fill(probe_rows, true);
}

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

int32_t PrepareTwoPassCommon(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                             uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                             bool with_pruned, size_t extra_temp, size_t extra_dev,
                             tqex_arena_pool::ExecSlotLease &sc, DefaultStreamFence &fence,
                             BumpAlloc &ba_out, TwoPassCommonBufs &c, int32_t device_id,
                             bool probe_only = false) {
    const bool is_mark = (join_kind == TQEX_JOIN_MARK);
    const bool need_offsets = !is_mark && !probe_only;
    const bool need_first = join_kind == TQEX_JOIN_SEMI && !probe_only;
    const bool need_bm = (join_kind == TQEX_JOIN_RIGHT || join_kind == TQEX_JOIN_FULL);
    const size_t prb1 = static_cast<size_t>(probe_rows + 1ULL);
    const size_t bld1 = static_cast<size_t>(build_rows + 1ULL);
    c.bm_words = static_cast<size_t>((build_rows + 31ULL) >> 5u);

    size_t t_prb = 0u, t_unm = 0u;
    if ((probe_only && HipFail(tqex_tcr_prim::SelectFlagged(
                         nullptr, t_prb, ProbeRowIterator(0), static_cast<uint8_t *>(nullptr),
                         static_cast<int32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                         static_cast<size_t>(probe_rows), nullptr))) ||
        (need_offsets && HipFail(tqex_tcr_prim::ExclusiveSum(
                         nullptr, t_prb, static_cast<const uint64_t *>(nullptr),
                         static_cast<uint64_t *>(nullptr), prb1, nullptr))) ||
        (need_bm && HipFail(tqex_tcr_prim::ExclusiveSum(
                        nullptr, t_unm, static_cast<const uint64_t *>(nullptr),
                        static_cast<uint64_t *>(nullptr), bld1, nullptr)))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    c.temp_alloc = AlignUp(std::max({extra_temp, t_prb, t_unm, kScratchAlign}));
    size_t need_dev = extra_dev + AlignUp(sizeof(JoinKeysBundleDev)) +
                      (rb_h.active ? AlignUp(sizeof(ResidualBundleDev)) : 0u) +
                      kScratchAlign * 4u + c.temp_alloc;
    if ((probe_only && !AddRegion(need_dev, prb1, sizeof(uint8_t))) ||
        (need_offsets && (!AddRegion(need_dev, prb1, sizeof(uint64_t)) ||
                      !AddRegion(need_dev, prb1, sizeof(uint64_t)))) ||
        (need_first && !AddRegion(need_dev, static_cast<size_t>(probe_rows), sizeof(int32_t))) ||
        (need_bm && (!AddRegion(need_dev, c.bm_words, sizeof(uint32_t)) ||
                     !AddRegion(need_dev, bld1, sizeof(uint64_t)) ||
                     !AddRegion(need_dev, bld1, sizeof(uint64_t))))) {
        return TQEX_JOIN_ERR_DEVICE_ALLOC;
    }
    const size_t need_host = AlignUp(sizeof(JoinKeysBundleDev), 64u) +
                             AlignUp(sizeof(ResidualBundleDev), 64u) +
                             AlignUp(sizeof(TwoPassHostMeta), 64u);
    sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_JOIN_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_JOIN_ERR_KERNEL_LAUNCH;

    ba_out = BumpAlloc(sc.d_base(), sc.d_cap());
    c.d_kb = ba_out.Alloc<JoinKeysBundleDev>(1u);
    c.d_rb = rb_h.active ? ba_out.Alloc<ResidualBundleDev>(1u) : nullptr;
    c.d_flags = ba_out.Alloc<uint32_t>(5u);
    c.d_pruned = with_pruned ? ba_out.Alloc<unsigned long long>(1u) : nullptr;
    c.d_keep = probe_only ? ba_out.Alloc<uint8_t>(prb1) : nullptr;
    c.d_pcnt = need_offsets ? ba_out.Alloc<uint64_t>(prb1) : nullptr;
    c.d_poff = need_offsets ? ba_out.Alloc<uint64_t>(prb1) : nullptr;
    c.d_sfirst = need_first ? ba_out.Alloc<int32_t>(static_cast<size_t>(probe_rows)) : nullptr;
    c.d_bmatched = need_bm ? ba_out.Alloc<uint32_t>(c.bm_words) : nullptr;
    c.d_uflags = need_bm ? ba_out.Alloc<uint64_t>(bld1) : nullptr;
    c.d_uoffs = need_bm ? ba_out.Alloc<uint64_t>(bld1) : nullptr;
    c.d_temp = ba_out.AllocBytes(c.temp_alloc);
    if (!c.d_kb || (rb_h.active && !c.d_rb) || !c.d_flags || (with_pruned && !c.d_pruned) ||
        !c.d_temp || (probe_only && !c.d_keep) || (need_offsets && (!c.d_pcnt || !c.d_poff)) ||
        (need_first && !c.d_sfirst) ||
        (need_bm && (!c.d_bmatched || !c.d_uflags || !c.d_uoffs))) {
        return TQEX_JOIN_ERR_DEVICE_ALLOC;
    }
    const int32_t urc = UploadBundles(kb_h, rb_h, sc.h_meta(), c.d_kb, c.d_rb, stream);
    if (urc != TQEX_JOIN_OK) return urc;
    if (HipFail(hipMemsetAsync(c.d_flags, 0, sizeof(uint32_t) * 5u, stream)) ||
        (with_pruned && HipFail(hipMemsetAsync(c.d_pruned, 0, sizeof(unsigned long long), stream))) ||
        (need_bm && HipFail(hipMemsetAsync(c.d_bmatched, 0, c.bm_words * sizeof(uint32_t), stream)))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    c.h_meta = reinterpret_cast<TwoPassHostMeta *>(
        sc.h_meta() + AlignUp(sizeof(JoinKeysBundleDev), 64u) + AlignUp(sizeof(ResidualBundleDev), 64u));
    return TQEX_JOIN_OK;
}

int32_t FinishUnmatchedAndSync(uint64_t build_rows, bool need_bm, const TwoPassCommonBufs &c,
                               TqexJoinResultDesc *res, hipStream_t stream) {
    if (need_bm && c.h_meta->total_unm_build > 0ULL) {
        ScatterUnmatchedBuildKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, stream>>>(
            build_rows, c.d_uoffs, c.h_meta->total_probe_out, res->d_probe_row_ids_out,
            res->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    return HipFail(hipStreamSynchronize(stream)) ? TQEX_JOIN_ERR_KERNEL_LAUNCH : TQEX_JOIN_OK;
}

int32_t ExecuteHashSpecJoin(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                            const BloomPushdownDev &bp_h, uint64_t build_rows, uint64_t probe_rows,
                            int32_t join_kind, int32_t variant, uint32_t skew_threshold,
                            uint64_t effective_cap, TqexJoinResultDesc *res, int32_t device_id) {
    if (build_rows > UINT32_MAX || probe_rows > UINT32_MAX) return TQEX_JOIN_ERR_UNSUPPORTED;
    const bool is_mark = (join_kind == TQEX_JOIN_MARK), is_semi = (join_kind == TQEX_JOIN_SEMI),
               is_anti = (join_kind == TQEX_JOIN_ANTI), coop = (variant == TQEX_JOIN_VARIANT_J6_SKEW_COOP);
    const bool track_null_rows = is_mark && !UsesGlobalMarkNull(kb_h, &rb_h);
    const bool need_bm = (join_kind == TQEX_JOIN_RIGHT || join_kind == TQEX_JOIN_FULL);
    if (is_mark && !res->d_mark_values_out) return TQEX_JOIN_ERR_INVALID_ARG;

    const uint64_t cap = NextPow2(build_rows * 2ULL), cap_mask = cap - 1ULL;
    const size_t cap1 = static_cast<size_t>(cap + 1ULL);
    size_t t_bkt = 0u, extra_dev = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, t_bkt, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), cap1, nullptr))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (!AddRegion(extra_dev, cap1, sizeof(uint32_t)) || !AddRegion(extra_dev, cap1, sizeof(uint32_t)) ||
        !AddRegion(extra_dev, static_cast<size_t>(cap), sizeof(uint32_t)) ||
        !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint64_t)) ||
        !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(JoinHashSlot16)) ||
        (track_null_rows && !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t)))) {
        return TQEX_JOIN_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    tqex_arena_pool::ExecSlotLease sc;
    BumpAlloc ba(nullptr, 0u);
    TwoPassCommonBufs c{};
    // A stable select can write directly into a full-capacity single-sided
    // result. Preserve the count-first ABI for smaller buffers and pair output.
    const bool probe_only = variant == TQEX_JOIN_VARIANT_J4_SEMI_BLOOM && (is_semi || is_anti) &&
        probe_rows <= static_cast<uint64_t>(INT32_MAX) && effective_cap >= probe_rows &&
        res->d_probe_row_ids_out && !res->d_build_row_ids_out;
    const int32_t crc = PrepareTwoPassCommon(kb_h, rb_h, build_rows, probe_rows, join_kind, true,
                                             t_bkt, extra_dev, sc, fence, ba, c, device_id, probe_only);
    if (crc != TQEX_JOIN_OK) return crc;
    hipStream_t stream = sc.stream();

    auto *d_bkt_cnt = ba.Alloc<uint32_t>(cap1);
    auto *d_bkt_off = ba.Alloc<uint32_t>(cap1);
    auto *d_bkt_cur = ba.Alloc<uint32_t>(static_cast<size_t>(cap));
    auto *d_bhashes = ba.Alloc<uint64_t>(static_cast<size_t>(build_rows));
    auto *d_entries = ba.Alloc<JoinHashSlot16>(static_cast<size_t>(build_rows));
    uint32_t *d_null_b = track_null_rows ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    if (!d_bkt_cnt || !d_bkt_off || !d_bkt_cur || !d_bhashes || !d_entries || (track_null_rows && !d_null_b)) {
        return TQEX_JOIN_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_bkt_cnt, 0, cap1 * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_bkt_cur, 0, static_cast<size_t>(cap) * sizeof(uint32_t), stream))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }

    const uint32_t bgrid = GridBlocksFor(build_rows), pgrid = GridBlocksFor(probe_rows);
    BuildCsrCountKernel<<<bgrid, kBlockThreads, 0, stream>>>(
        c.d_kb, build_rows, cap_mask, d_bkt_cnt, d_bhashes, d_null_b, &c.d_flags[3], is_mark);
    size_t exec_bkt = c.temp_alloc;
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::ExclusiveSum(c.d_temp, exec_bkt, d_bkt_cnt, d_bkt_off, cap1, stream))) {
        return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    BuildCsrScatterKernel<<<bgrid, kBlockThreads, 0, stream>>>(
        d_bhashes, build_rows, cap_mask, d_bkt_off, d_bkt_cur, d_entries);
    if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;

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
            HipFail(hipStreamSynchronize(stream))) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        res->executed_variant = variant;
        res->max_chain_len_observed = c.h_meta->flags[0];
        res->bloom_pruned_rows = static_cast<uint64_t>(c.h_meta->pruned);
        res->out_match_count = probe_rows;
        return (c.h_meta->flags[2] != 0u) ? TQEX_JOIN_ERR_EXPR_OVERFLOW : TQEX_JOIN_OK;
    }

    if (probe_only) {
        ProbeHashKernel<false, false><<<pgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
            skew_threshold, c.d_keep, nullptr, nullptr, c.d_flags, c.d_pruned, nullptr, nullptr);
        size_t select_bytes = c.temp_alloc;
        if (HipFail(hipGetLastError()) ||
            HipFail(tqex_tcr_prim::SelectFlagged(c.d_temp, select_bytes, ProbeRowIterator(0),
                c.d_keep, res->d_probe_row_ids_out, c.d_flags + 4u,
                static_cast<size_t>(probe_rows), stream)) ||
            HipFail(hipMemcpyAsync(c.h_meta->flags, c.d_flags, sizeof(c.h_meta->flags),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&c.h_meta->pruned, c.d_pruned, sizeof(c.h_meta->pruned),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        res->executed_variant = variant;
        res->max_chain_len_observed = c.h_meta->flags[0];
        res->bloom_pruned_rows = static_cast<uint64_t>(c.h_meta->pruned);
        res->out_match_count = c.h_meta->flags[4];
        return c.h_meta->flags[2] ? TQEX_JOIN_ERR_EXPR_OVERFLOW : TQEX_JOIN_OK;
    }

    auto launch_probe = [&](bool scatter) {
        uint64_t *co = scatter ? c.d_poff : c.d_pcnt;
        if (coop && !scatter) {
            ProbeHashKernel<true, false><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                skew_threshold, co, c.d_sfirst, c.d_bmatched, c.d_flags, c.d_pruned, nullptr, nullptr);
        } else if (!coop && !scatter) {
            ProbeHashKernel<false, false><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                skew_threshold, co, c.d_sfirst, c.d_bmatched, c.d_flags, c.d_pruned, nullptr, nullptr);
        } else if (coop) {
            ProbeHashKernel<true, true><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                skew_threshold, co, nullptr, nullptr, nullptr, nullptr, res->d_probe_row_ids_out,
                res->d_build_row_ids_out);
        } else {
            ProbeHashKernel<false, true><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, bp_h, d_bkt_off, d_entries, cap_mask, probe_rows, join_kind,
                skew_threshold, co, nullptr, nullptr, nullptr, nullptr, res->d_probe_row_ids_out,
                res->d_build_row_ids_out);
        }
    };

    launch_probe(false);
    if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    const int32_t prc = RunPrefixAndCapacityCheck(
        build_rows, probe_rows, join_kind, variant, effective_cap, need_bm, c.d_pcnt, c.d_poff,
        c.d_bmatched, c.d_uflags, c.d_uoffs, c.d_flags, c.d_pruned, c.d_temp, c.temp_alloc,
        c.h_meta, res, stream);
    if (prc <= 0) return prc;

    if (c.h_meta->total_probe_out > 0ULL) {
        if (is_semi || is_anti) {
            ScatterSemiAntiKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                probe_rows, c.d_poff, c.d_sfirst, is_semi, res->d_probe_row_ids_out,
                res->d_build_row_ids_out);
        } else {
            launch_probe(true);
        }
        if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    return FinishUnmatchedAndSync(build_rows, need_bm, c, res, stream);
}

int32_t ExecuteRangeOrNljJoin(const JoinKeysBundleDev &kb_h, const ResidualBundleDev &rb_h,
                              uint64_t build_rows, uint64_t probe_rows, int32_t join_kind,
                              uint64_t effective_cap, TqexJoinResultDesc *res, int32_t device_id) {
    if (build_rows > UINT32_MAX || probe_rows > UINT32_MAX) return TQEX_JOIN_ERR_UNSUPPORTED;
    const bool is_mark = (join_kind == TQEX_JOIN_MARK), is_semi = (join_kind == TQEX_JOIN_SEMI),
               is_anti = (join_kind == TQEX_JOIN_ANTI);
    const bool need_bm = (join_kind == TQEX_JOIN_RIGHT || join_kind == TQEX_JOIN_FULL);
    if (is_mark && !res->d_mark_values_out) return TQEX_JOIN_ERR_INVALID_ARG;

    int32_t pkey = -1;
    for (uint32_t k = 0u; k < kb_h.num_all; ++k) {
        if (IsSortable64DType(kb_h.all_build[k].dtype) && kb_h.all_ndf[k] == 0u) {
            const uint8_t op = kb_h.all_ops[k];
            if (op >= TQEX_JOIN_CMP_LT && op <= TQEX_JOIN_CMP_GE) { pkey = static_cast<int32_t>(k); break; }
            if (pkey < 0) pkey = static_cast<int32_t>(k);
        }
    }
    const bool use_range = (pkey >= 0);
    const bool global_null = is_mark && UsesGlobalMarkNull(kb_h, &rb_h);
    const bool track_null_rows = is_mark && !global_null;
    size_t t_sort = 0u, extra_dev = 0u;
    if (use_range) {
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                nullptr, t_sort, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<size_t>(build_rows), false, nullptr))) {
            return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (!AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint64_t)) ||
            !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint64_t)) ||
            !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t)) ||
            !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t)) ||
            (track_null_rows && !AddRegion(extra_dev, static_cast<size_t>(build_rows), sizeof(uint32_t)))) {
            return TQEX_JOIN_ERR_DEVICE_ALLOC;
        }
    }

    DefaultStreamFence fence;
    tqex_arena_pool::ExecSlotLease sc;
    BumpAlloc ba(nullptr, 0u);
    TwoPassCommonBufs c{};
    const int32_t crc = PrepareTwoPassCommon(kb_h, rb_h, build_rows, probe_rows, join_kind, false,
                                             t_sort, extra_dev, sc, fence, ba, c, device_id);
    if (crc != TQEX_JOIN_OK) return crc;
    hipStream_t stream = sc.stream();

    uint64_t *d_bkin = use_range ? ba.Alloc<uint64_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint64_t *d_bks = use_range ? ba.Alloc<uint64_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_brin = use_range ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_brs = use_range ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_null_b = (use_range && track_null_rows) ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    if (use_range && (!d_bkin || !d_bks || !d_brin || !d_brs || (track_null_rows && !d_null_b))) {
        return TQEX_JOIN_ERR_DEVICE_ALLOC;
    }

    const uint32_t bgrid = GridBlocksFor(build_rows), pgrid = GridBlocksFor(probe_rows);
    const uint32_t pk_u = use_range ? static_cast<uint32_t>(pkey) : 0u;
    uint32_t n_vb = 0u, n_nb = 0u;
    if (use_range) {
        ExtractValidRangeBuildKernel<<<bgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, pk_u, build_rows, d_bkin, d_brin, &c.d_flags[3], d_null_b,
            is_mark ? &c.d_flags[4] : nullptr, global_null);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&c.h_meta->flags[3], &c.d_flags[3], sizeof(uint32_t) * 2u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        n_vb = c.h_meta->flags[3];
        n_nb = c.h_meta->flags[4];
        if (n_vb > 0u) {
            size_t exec_sort = c.temp_alloc;
            if (HipFail(tqex_tcr_prim::RadixSortPairs(c.d_temp, exec_sort, d_bkin, d_bks, d_brin,
                                                      d_brs, static_cast<size_t>(n_vb), false,
                                                      stream))) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        }
    }

    if (is_mark) {
        RangeOrNljMarkKernel<<<pgrid, kBlockThreads, 0, stream>>>(
            c.d_kb, c.d_rb, use_range, pk_u, d_bks, d_brs, n_vb, d_null_b, n_nb, build_rows,
            probe_rows, res->d_mark_values_out, res->d_mark_valid_bits_out, c.d_flags);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(c.h_meta->flags, c.d_flags, sizeof(uint32_t) * 5u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
        res->executed_variant = TQEX_JOIN_VARIANT_J5_RANGE_NLJ;
        res->max_chain_len_observed = 0u;
        res->bloom_pruned_rows = 0ULL;
        res->out_match_count = probe_rows;
        return (c.h_meta->flags[2] != 0u) ? TQEX_JOIN_ERR_EXPR_OVERFLOW : TQEX_JOIN_OK;
    }

    RangeOrNljKernel<false><<<pgrid, kBlockThreads, 0, stream>>>(
        c.d_kb, c.d_rb, use_range, pk_u, d_bks, d_brs, n_vb, build_rows, probe_rows, join_kind,
        c.d_pcnt, c.d_sfirst, c.d_bmatched, c.d_flags, nullptr, nullptr);
    if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;

    const int32_t prc = RunPrefixAndCapacityCheck(
        build_rows, probe_rows, join_kind, TQEX_JOIN_VARIANT_J5_RANGE_NLJ, effective_cap, need_bm,
        c.d_pcnt, c.d_poff, c.d_bmatched, c.d_uflags, c.d_uoffs, c.d_flags, nullptr, c.d_temp,
        c.temp_alloc, c.h_meta, res, stream);
    if (prc <= 0) return prc;

    if (c.h_meta->total_probe_out > 0ULL) {
        if (is_semi || is_anti) {
            ScatterSemiAntiKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                probe_rows, c.d_poff, c.d_sfirst, is_semi, res->d_probe_row_ids_out,
                res->d_build_row_ids_out);
        } else {
            RangeOrNljKernel<true><<<pgrid, kBlockThreads, 0, stream>>>(
                c.d_kb, c.d_rb, use_range, pk_u, d_bks, d_brs, n_vb, build_rows, probe_rows,
                join_kind, c.d_poff, nullptr, nullptr, nullptr, res->d_probe_row_ids_out,
                res->d_build_row_ids_out);
        }
        if (HipFail(hipGetLastError())) return TQEX_JOIN_ERR_KERNEL_LAUNCH;
    }
    return FinishUnmatchedAndSync(build_rows, need_bm, c, res, stream);
}

} // namespace
} // namespace tqex_join_spec

// Exported Pure-C ABI Entry Points (ONLY build_bloom, destroy_bloom, spec_eval)
extern "C" {

int32_t tqex_hash_join_v2_build_bloom_v1(const TqexTcrTableDesc *build_table,
                                         const TqexJoinKeySpec *keys, uint32_t num_keys,
                                         TqexJoinBloomFilterHandle *bloom_out, int32_t device_id) {
    using namespace tqex_join_spec;
    if (!build_table || !keys || !bloom_out || num_keys == 0u ||
        num_keys > TQEX_HASH_JOIN_MAX_KEYS || build_table->num_cols == 0u || !build_table->cols) {
        return TQEX_JOIN_ERR_INVALID_ARG;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_JOIN_OK) return drc;

    const uint64_t build_rows = build_table->row_count;
    std::vector<std::shared_ptr<void>> pins;
    BloomBuildMetaDev meta_h{};
    uint32_t equi_cnt = 0u;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (keys[k].collation_is_non_binary != 0u) return TQEX_JOIN_ERR_NON_BINARY_COLLATION;
        if (keys[k].has_expr_key != 0u) return TQEX_JOIN_ERR_UNSUPPORTED;
        if (keys[k].build_col_idx >= build_table->num_cols) return TQEX_JOIN_ERR_INVALID_ARG;
        const TqexTcrColumnView &v = build_table->cols[keys[k].build_col_idx];
        BloomBuildKeyColDev kdev{};
        const int32_t vrc = ResolveBloomBuildKeyCol(
            v, build_rows, keys[k].is_not_distinct_from, device_id, pins, kdev);
        if (vrc != TQEX_JOIN_OK) return vrc;
        if (keys[k].cmp_op == TQEX_JOIN_CMP_EQ) meta_h.keys[equi_cnt++] = kdev;
    }
    if (equi_cnt == 0u) return TQEX_JOIN_ERR_INVALID_ARG;
    meta_h.num_keys = equi_cnt;
    meta_h.track_zonemap =
        (build_rows > 0ULL && equi_cnt == 1u && IsSignedIntDType(meta_h.keys[0].dtype)) ? 1u : 0u;

    std::memset(bloom_out, 0, sizeof(*bloom_out));
    const auto &prof = tqex_hw::GetGpuDeviceProfile(device_id);
    const uint64_t block_bytes =
        static_cast<uint64_t>(tqex_join_codec::kBloomBlockWords) * sizeof(uint32_t);
    const uint64_t max_l2_blocks = std::max<uint64_t>(16ULL, prof.SipBloomMaxBytes() / block_bytes);
    const uint64_t num_blocks =
        std::min<uint64_t>(std::max<uint64_t>(16ULL, (build_rows + 15ULL) / 16ULL), max_l2_blocks);
    size_t bloom_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(num_blocks), static_cast<size_t>(block_bytes), &bloom_bytes)) {
        return TQEX_JOIN_ERR_DEVICE_ALLOC;
    }
    uint32_t *d_bloom = nullptr;
    if (HipFail(hipMalloc(&d_bloom, bloom_bytes))) return TQEX_JOIN_ERR_DEVICE_ALLOC;
    auto fail_free = [&](int32_t rc) { (void)hipFree(d_bloom); std::memset(bloom_out, 0, sizeof(*bloom_out)); return rc; };

    const size_t need_dev = AlignUp(sizeof(BloomBuildMetaDev)) + kScratchAlign * 2u;
    const size_t need_host = AlignUp(sizeof(BloomBuildMetaDev), 64u) + 128u;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return fail_free(TQEX_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream) || HipFail(hipMemsetAsync(d_bloom, 0, bloom_bytes, stream))) {
        return fail_free(TQEX_JOIN_ERR_KERNEL_LAUNCH);
    }
    bloom_out->d_bloom_words = d_bloom;
    bloom_out->num_blocks = num_blocks;
    bloom_out->build_row_count = build_rows;
    bloom_out->device_id = device_id;
    if (build_rows == 0ULL) return HipFail(hipStreamSynchronize(stream)) ? fail_free(TQEX_JOIN_ERR_KERNEL_LAUNCH) : TQEX_JOIN_OK;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<BloomBuildMetaDev>(1u);
    auto *d_minmax = ba.Alloc<int64_t>(2u);
    auto *d_ctrl = ba.Alloc<uint32_t>(2u); // [0]=has_zm, [1]=sample_pop
    if (!d_meta || !d_minmax || !d_ctrl) return fail_free(TQEX_JOIN_ERR_DEVICE_ALLOC);

    uint8_t *h_ptr = sc.h_meta();
    std::memcpy(h_ptr, &meta_h, sizeof(BloomBuildMetaDev));
    auto *h_zm = reinterpret_cast<int64_t *>(h_ptr + AlignUp(sizeof(BloomBuildMetaDev), 64u));
    auto *h_ctrl = reinterpret_cast<uint32_t *>(h_zm + 2);
    h_zm[0] = INT64_MAX; h_zm[1] = INT64_MIN; h_ctrl[0] = 0u; h_ctrl[1] = 0u;
    if (HipFail(hipMemcpyAsync(d_meta, h_ptr, sizeof(BloomBuildMetaDev), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_minmax, h_zm, sizeof(int64_t) * 2u, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t) * 2u, stream))) {
        return fail_free(TQEX_JOIN_ERR_KERNEL_LAUNCH);
    }
    BuildBloomAndZoneMapKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, stream>>>(
        d_meta, build_rows, d_bloom, num_blocks, d_minmax, d_ctrl);
    SampleBloomFillKernel<<<1u, kBlockThreads, 0, stream>>>(d_bloom, num_blocks, d_ctrl + 1u);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_zm, d_minmax, sizeof(int64_t) * 2u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return fail_free(TQEX_JOIN_ERR_KERNEL_LAUNCH);
    }
    if (meta_h.track_zonemap != 0u && h_ctrl[0] != 0u) {
        bloom_out->has_i64_zonemap = 1u; bloom_out->min_i64 = h_zm[0]; bloom_out->max_i64 = h_zm[1];
    }
    const uint64_t sample_blocks = std::min<uint64_t>(num_blocks, 256ULL);
    const double fill = static_cast<double>(h_ctrl[1]) /
                        static_cast<double>(sample_blocks * static_cast<uint64_t>(tqex_join_codec::kBloomBlockWords) * 32ULL);
    const double fp = fill * fill * fill * fill;
    bloom_out->bloom_fp_pct = static_cast<uint8_t>(std::min<double>(100.0, fp * 100.0 + 0.5));
    return TQEX_JOIN_OK;
}

int32_t tqex_hash_join_v2_destroy_bloom_v1(TqexJoinBloomFilterHandle *bloom_inout) {
    using namespace tqex_join_spec;
    if (!bloom_inout) return TQEX_JOIN_ERR_INVALID_ARG;
    if (bloom_inout->d_bloom_words != nullptr) {
        int cnt = 0;
        if (!HipFail(hipGetDeviceCount(&cnt)) && bloom_inout->device_id >= 0 && bloom_inout->device_id < cnt) {
            (void)hipSetDevice(bloom_inout->device_id);
        }
        (void)hipFree(bloom_inout->d_bloom_words);
    }
    std::memset(bloom_inout, 0, sizeof(*bloom_inout));
    return TQEX_JOIN_OK;
}

int32_t tqex_hash_join_v2_spec_eval_v1(const TqexTcrTableDesc *build_table,
                                       const TqexTcrTableDesc *probe_table,
                                       const TqexJoinPlanDesc *plan,
                                       TqexJoinResultDesc *result_inout, int32_t device_id) {
    using namespace tqex_join_spec;
    if (!build_table || !probe_table || !plan || !result_inout ||
        plan->join_kind < TQEX_JOIN_INNER || plan->join_kind > TQEX_JOIN_SINGLE ||
        plan->num_keys > TQEX_HASH_JOIN_MAX_KEYS || (plan->num_keys > 0u && !plan->keys) ||
        (build_table->num_cols > 0u && !build_table->cols) ||
        (probe_table->num_cols > 0u && !probe_table->cols)) {
        return TQEX_JOIN_ERR_INVALID_ARG;
    }
    if (plan->enable_zero_mat_agg_sink != 0u) return TQEX_JOIN_ERR_UNSUPPORTED;

    std::vector<std::shared_ptr<void>> key_pins;
    JoinKeysBundleDev kb{};
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TqexJoinKeySpec &ks = plan->keys[k];
        if (ks.collation_is_non_binary != 0u) return TQEX_JOIN_ERR_NON_BINARY_COLLATION;
        if (ks.has_expr_key != 0u) return TQEX_JOIN_ERR_UNSUPPORTED;
        if (ks.cmp_op > TQEX_JOIN_CMP_NEQ || ks.build_col_idx >= build_table->num_cols ||
            ks.probe_col_idx >= probe_table->num_cols) return TQEX_JOIN_ERR_INVALID_ARG;
        const TqexTcrColumnView &bv = build_table->cols[ks.build_col_idx];
        const TqexTcrColumnView &pv = probe_table->cols[ks.probe_col_idx];
        if (bv.dtype != pv.dtype) return TQEX_JOIN_ERR_INVALID_ARG;
        const uint8_t ndf = (ks.is_not_distinct_from != 0u ||
                             tqex_join_codec::IsNotDistinctFromBit(plan->is_not_distinct_from_mask, k)) ? 1u : 0u;
        JoinKeyColumnDevice bcol{}, pcol{};
        int32_t vrc = ResolveSpecKeyCol(bv, build_table->row_count, ndf, device_id, key_pins, bcol);
        if (vrc != TQEX_JOIN_OK) return vrc;
        vrc = ResolveSpecKeyCol(pv, probe_table->row_count, ndf, device_id, key_pins, pcol);
        if (vrc != TQEX_JOIN_OK) return vrc;
        kb.all_build[kb.num_all] = bcol; kb.all_probe[kb.num_all] = pcol;
        kb.all_ops[kb.num_all] = ks.cmp_op; kb.all_ndf[kb.num_all] = ndf; ++kb.num_all;
        if (ks.cmp_op == TQEX_JOIN_CMP_EQ) {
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
    if (rrc != TQEX_JOIN_OK) return rrc;

    int32_t variant = plan->variant_hint;
    if (variant == TQEX_JOIN_VARIANT_AUTO) {
        variant = (kb.num_equi == 0u) ? TQEX_JOIN_VARIANT_J5_RANGE_NLJ
                  : ((plan->join_kind == TQEX_JOIN_SEMI || plan->join_kind == TQEX_JOIN_ANTI ||
                      plan->join_kind == TQEX_JOIN_MARK || plan->bloom_pushdown_or_null != nullptr)
                         ? TQEX_JOIN_VARIANT_J4_SEMI_BLOOM : TQEX_JOIN_VARIANT_J6_SKEW_COOP);
    }
    if (variant != TQEX_JOIN_VARIANT_J4_SEMI_BLOOM && variant != TQEX_JOIN_VARIANT_J5_RANGE_NLJ &&
        variant != TQEX_JOIN_VARIANT_J6_SKEW_COOP) return TQEX_JOIN_ERR_UNSUPPORTED;
    if (variant != TQEX_JOIN_VARIANT_J5_RANGE_NLJ && kb.num_equi == 0u) return TQEX_JOIN_ERR_UNSUPPORTED;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_JOIN_OK) return drc;

    const uint64_t build_rows = build_table->row_count, probe_rows = probe_table->row_count;
    const uint64_t effective_cap = ResolveEffectiveCapacity(plan, result_inout);
    if (build_rows == 0ULL || probe_rows == 0ULL) {
        return HandleEmptySideJoin(build_rows, probe_rows, plan->join_kind, effective_cap, variant, result_inout, device_id);
    }
    if (variant == TQEX_JOIN_VARIANT_J5_RANGE_NLJ) {
        return ExecuteRangeOrNljJoin(kb, rb, build_rows, probe_rows, plan->join_kind, effective_cap, result_inout, device_id);
    }

    BloomPushdownDev bp{};
    if (plan->bloom_pushdown_or_null != nullptr) {
        const TqexJoinBloomFilterHandle &bh = *plan->bloom_pushdown_or_null;
        if (bh.d_bloom_words != nullptr && bh.num_blocks > 0ULL) {
            bp.d_bloom_words = static_cast<const uint32_t *>(bh.d_bloom_words);
            bp.num_blocks = bh.num_blocks; bp.has_bloom = 1u;
        }
        if (bh.has_i64_zonemap != 0u) { bp.min_i64 = bh.min_i64; bp.max_i64 = bh.max_i64; bp.has_zonemap = 1u; }
    }
    const uint32_t skew_th = (plan->skew_chain_threshold > 0u) ? plan->skew_chain_threshold : kDefaultSkewThreshold;
    return ExecuteHashSpecJoin(kb, rb, bp, build_rows, probe_rows, plan->join_kind, variant,
                               skew_th, effective_cap, result_inout, device_id);
}

} // extern "C"
