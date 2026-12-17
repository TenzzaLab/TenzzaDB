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
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>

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
    if (device_id < 0) return TQEX_EXPR_ERR_INVALID_ARG;
    const int count = CachedDeviceCount();
    if (count <= 0 || device_id >= count) return TQEX_EXPR_ERR_INVALID_ARG;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || cur != device_id) {
        if (HipFail(hipSetDevice(device_id))) return TQEX_EXPR_ERR_INVALID_ARG;
    }
    return TQEX_EXPR_OK;
}

inline tqex_arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tqex_arena_pool::kFastSlotMaxResidentBytes)
               ? tqex_arena_pool::ExecLane::FAST
               : tqex_arena_pool::ExecLane::HEAVY;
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
// TqexExprInstr::imm_i64/imm_u64, <= 1.5 KiB total). Eliminates StageProgramBundle H2D copies,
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
    uint8_t _pad[3];
    uint8_t src0_dtype[kInlineMaxInstrs];
    uint8_t src1_dtype[kInlineMaxInstrs];
    VmInlineFixedCol cols[kInlineMaxCols];
    TqexExprInstr instructions[kInlineMaxInstrs];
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
    return tqex_expr::BitmaskValid(col.valid_bits, row);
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
        if (col.dtype == TQEX_TCR_F32) {
            val_out = tqex_semantics::FloatToBits(static_cast<const float *>(col.data)[row]);
            return;
        }
        if (col.dtype == TQEX_TCR_F64) {
            val_out = tqex_semantics::DoubleToBits(static_cast<const double *>(col.data)[row]);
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
        if (col.dtype == TQEX_TCR_BOOL) {
            val_out = (sv != 0LL) ? 1ULL : 0ULL;
        } else if (tqex_expr::IsUnsignedIntDType(col.dtype)) {
            val_out = static_cast<uint64_t>(sv) & tqex_expr::UnsignedMaxFor(col.dtype);
        } else {
            val_out = static_cast<uint64_t>(sv);
        }
        return;
    }
    switch (col.dtype) {
    case TQEX_TCR_BOOL:
        val_out = (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
        return;
    case TQEX_TCR_I8:
        val_out =
            static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]));
        return;
    case TQEX_TCR_I16:
        val_out = static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]));
        return;
    case TQEX_TCR_I32:
        val_out = static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]));
        return;
    case TQEX_TCR_I64:
        val_out = static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
        return;
    case TQEX_TCR_U8:
        val_out = static_cast<const uint8_t *>(col.data)[row];
        return;
    case TQEX_TCR_U16:
        val_out = static_cast<const uint16_t *>(col.data)[row];
        return;
    case TQEX_TCR_U32:
        val_out = static_cast<const uint32_t *>(col.data)[row];
        return;
    case TQEX_TCR_U64:
        val_out = static_cast<const uint64_t *>(col.data)[row];
        return;
    case TQEX_TCR_F32:
        val_out = tqex_semantics::FloatToBits(static_cast<const float *>(col.data)[row]);
        return;
    case TQEX_TCR_F64:
        val_out = tqex_semantics::DoubleToBits(static_cast<const double *>(col.data)[row]);
        return;
    default:
        val_out = 0ULL;
        valid_out = false;
        return;
    }
}

__device__ __forceinline__ void LoadScalar64FromAnyCol(const tqex_expr::ExprDeviceCol &col,
                                                       uint64_t row, uint64_t &val_out,
                                                       bool &valid_out) {
    tqex_expr::LoadScalar64FromCol(col, row, val_out, valid_out);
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

__device__ inline uint32_t IntBitWidth(uint8_t dt) {
    if (dt == TQEX_TCR_I8 || dt == TQEX_TCR_U8) return 8u;
    if (dt == TQEX_TCR_I16 || dt == TQEX_TCR_U16) return 16u;
    if (dt == TQEX_TCR_I32 || dt == TQEX_TCR_U32) return 32u;
    return 64u;
}

__device__ inline uint64_t MaskAndExtendInt64(uint8_t dt, uint64_t raw) {
    switch (dt) {
    case TQEX_TCR_I8:
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw)));
    case TQEX_TCR_I16:
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw)));
    case TQEX_TCR_I32:
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw)));
    case TQEX_TCR_U8:
        return raw & 0xFFULL;
    case TQEX_TCR_U16:
        return raw & 0xFFFFULL;
    case TQEX_TCR_U32:
        return raw & 0xFFFFFFFFULL;
    default:
        return raw;
    }
}

__device__ inline void EvalBitwiseOp64(uint8_t op, uint8_t dt, uint64_t a, uint64_t b,
                                       uint64_t &out, bool &overflow) {
    switch (op) {
    case TQEX_EOP_BIT_AND:
        out = MaskAndExtendInt64(dt, a & b);
        return;
    case TQEX_EOP_BIT_OR:
        out = MaskAndExtendInt64(dt, a | b);
        return;
    case TQEX_EOP_BIT_XOR:
        out = MaskAndExtendInt64(dt, a ^ b);
        return;
    case TQEX_EOP_BIT_NOT:
        out = MaskAndExtendInt64(dt, ~a);
        return;
    case TQEX_EOP_BIT_SHL: {
        const uint32_t w = IntBitWidth(dt);
        if (tqex_expr::IsSignedIntDType(dt)) {
            const int64_t sa = static_cast<int64_t>(a);
            const int64_t sb = static_cast<int64_t>(b);
            if (sa < 0LL || sb < 0LL) {
                overflow = true;
                out = 0ULL;
                return;
            }
            if (sb >= static_cast<int64_t>(w)) {
                if (sa == 0LL) {
                    out = 0ULL;
                    return;
                }
                overflow = true;
                out = 0ULL;
                return;
            }
            if (sb == 0LL) {
                out = a;
                return;
            }
            const uint64_t max_val = 1ULL << (w - 1u - static_cast<uint32_t>(sb));
            if (static_cast<uint64_t>(sa) >= max_val) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = MaskAndExtendInt64(dt, static_cast<uint64_t>(sa) << static_cast<uint32_t>(sb));
        } else {
            if (b >= static_cast<uint64_t>(w)) {
                if (a == 0ULL) {
                    out = 0ULL;
                    return;
                }
                overflow = true;
                out = 0ULL;
                return;
            }
            if (b == 0ULL) {
                out = a;
                return;
            }
            const uint64_t max_val = 1ULL << (w - static_cast<uint32_t>(b));
            if (a >= max_val) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = MaskAndExtendInt64(dt, a << static_cast<uint32_t>(b));
        }
        return;
    }
    case TQEX_EOP_BIT_SHR: {
        const uint32_t w = IntBitWidth(dt);
        if (tqex_expr::IsSignedIntDType(dt)) {
            const int64_t sa = static_cast<int64_t>(a);
            const int64_t sb = static_cast<int64_t>(b);
            out = (sb < 0LL || sb >= static_cast<int64_t>(w))
                      ? 0ULL
                      : static_cast<uint64_t>(sa >> static_cast<uint32_t>(sb));
        } else {
            out = (b >= static_cast<uint64_t>(w)) ? 0ULL : (a >> static_cast<uint32_t>(b));
        }
        return;
    }
    default:
        out = 0ULL;
        return;
    }
}

// Keep transcendental/rounding math out-of-line so EvalVmRow stays compact and low-register
// across all 4 kernel instantiations while preserving exact DuckDB 1.3.0 semantics.
__device__ __noinline__ void EvalMathOp64(uint8_t op, uint8_t dst_dt, uint8_t src0_dt,
                                          uint8_t src1_dt, uint64_t a, uint64_t b, int64_t imm_i64,
                                          bool has_reg_b, uint64_t &out, bool &overflow) {
    switch (op) {
    case TQEX_EOP_FLOOR:
        if (dst_dt == TQEX_TCR_F64) {
            out = tqex_semantics::DoubleToBits(floor(tqex_semantics::BitsToDouble(a)));
        } else if (dst_dt == TQEX_TCR_F32) {
            out = tqex_semantics::FloatToBits(
                floorf(tqex_semantics::BitsToFloat(static_cast<uint32_t>(a))));
        } else {
            out = a;
        }
        return;
    case TQEX_EOP_CEIL:
        if (dst_dt == TQEX_TCR_F64) {
            out = tqex_semantics::DoubleToBits(ceil(tqex_semantics::BitsToDouble(a)));
        } else if (dst_dt == TQEX_TCR_F32) {
            out = tqex_semantics::FloatToBits(
                ceilf(tqex_semantics::BitsToFloat(static_cast<uint32_t>(a))));
        } else {
            out = a;
        }
        return;
    case TQEX_EOP_TRUNC:
        if (dst_dt == TQEX_TCR_F64) {
            out = tqex_semantics::DoubleToBits(trunc(tqex_semantics::BitsToDouble(a)));
        } else if (dst_dt == TQEX_TCR_F32) {
            out = tqex_semantics::FloatToBits(
                truncf(tqex_semantics::BitsToFloat(static_cast<uint32_t>(a))));
        } else {
            out = a;
        }
        return;
    case TQEX_EOP_ROUND: {
        int64_t digits = imm_i64;
        if (has_reg_b) {
            if (tqex_expr::IsUnsignedIntDType(src1_dt)) {
                digits = (b > 400ULL) ? 400LL : static_cast<int64_t>(b);
            } else {
                digits = static_cast<int64_t>(b);
            }
        }
        if (dst_dt == TQEX_TCR_F64 || dst_dt == TQEX_TCR_F32) {
            const double x =
                (dst_dt == TQEX_TCR_F32)
                    ? static_cast<double>(tqex_semantics::BitsToFloat(static_cast<uint32_t>(a)))
                    : tqex_semantics::BitsToDouble(a);
            double r = x;
            if (digits == 0LL) {
                const double rv = round(x);
                r = tqex_expr::IsFiniteF64(rv) ? rv : x;
            } else if (digits < 0LL) {
                const double mod = pow(10.0, -static_cast<double>(digits));
                const double rv = round(x / mod) * mod;
                r = tqex_expr::IsFiniteF64(rv) ? rv : 0.0;
            } else {
                const double mod = pow(10.0, static_cast<double>(digits));
                const double rv = round(x * mod) / mod;
                r = tqex_expr::IsFiniteF64(rv) ? rv : x;
            }
            out = (dst_dt == TQEX_TCR_F32)
                      ? static_cast<uint64_t>(tqex_semantics::FloatToBits(static_cast<float>(r)))
                      : tqex_semantics::DoubleToBits(r);
            return;
        }
        if (tqex_expr::IsSignedIntDType(dst_dt)) {
            if (digits >= 0LL) {
                out = a;
            } else if (digits <= -19LL) {
                out = 0ULL;
            } else {
                const uint32_t exp_u = static_cast<uint32_t>(-digits);
                int64_t p10 = 1LL;
                for (uint32_t k = 0u; k < exp_u; ++k) p10 *= 10LL;
                const int64_t sa = static_cast<int64_t>(a);
                const int64_t half = p10 / 2LL;
                const int64_t adj = (sa < 0LL) ? -half : half;
                const int64_t sum =
                    static_cast<int64_t>(static_cast<uint64_t>(sa) + static_cast<uint64_t>(adj));
                const int64_t q = sum / p10;
                const uint64_t prod = static_cast<uint64_t>(q) * static_cast<uint64_t>(p10);
                out = MaskAndExtendInt64(dst_dt, prod);
            }
            return;
        }
        out = a;
        return;
    }
    case TQEX_EOP_SIGN: {
        int8_t s = 0;
        if (src0_dt == TQEX_TCR_F64) {
            const double x = tqex_semantics::BitsToDouble(a);
            s = (x == 0.0 || tqex_semantics::IsNaNF64(x)) ? 0 : (x > 0.0 ? 1 : -1);
        } else if (src0_dt == TQEX_TCR_F32) {
            const float x = tqex_semantics::BitsToFloat(static_cast<uint32_t>(a));
            s = (x == 0.0f || tqex_semantics::IsNaNF32(x)) ? 0 : (x > 0.0f ? 1 : -1);
        } else if (tqex_expr::IsSignedIntDType(src0_dt)) {
            const int64_t sa = static_cast<int64_t>(a);
            s = (sa == 0LL) ? 0 : (sa > 0LL ? 1 : -1);
        } else {
            s = (a == 0ULL) ? 0 : 1;
        }
        out = static_cast<uint64_t>(static_cast<int64_t>(s));
        return;
    }
    case TQEX_EOP_SQRT:
        if (dst_dt == TQEX_TCR_F64) {
            const double x = tqex_semantics::BitsToDouble(a);
            if (x < 0.0) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tqex_semantics::DoubleToBits(sqrt(x));
        } else {
            const float x = tqex_semantics::BitsToFloat(static_cast<uint32_t>(a));
            if (x < 0.0f) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tqex_semantics::FloatToBits(sqrtf(x));
        }
        return;
    case TQEX_EOP_POW:
        if (dst_dt == TQEX_TCR_F64) {
            out = tqex_semantics::DoubleToBits(
                pow(tqex_semantics::BitsToDouble(a), tqex_semantics::BitsToDouble(b)));
        } else {
            out = tqex_semantics::FloatToBits(
                powf(tqex_semantics::BitsToFloat(static_cast<uint32_t>(a)),
                     tqex_semantics::BitsToFloat(static_cast<uint32_t>(b))));
        }
        return;
    case TQEX_EOP_LN:
        if (dst_dt == TQEX_TCR_F64) {
            const double x = tqex_semantics::BitsToDouble(a);
            if (x <= 0.0) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tqex_semantics::DoubleToBits(log(x));
        } else {
            const float x = tqex_semantics::BitsToFloat(static_cast<uint32_t>(a));
            if (x <= 0.0f) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tqex_semantics::FloatToBits(logf(x));
        }
        return;
    case TQEX_EOP_LOG10:
        if (dst_dt == TQEX_TCR_F64) {
            const double x = tqex_semantics::BitsToDouble(a);
            if (x <= 0.0) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tqex_semantics::DoubleToBits(log10(x));
        } else {
            const float x = tqex_semantics::BitsToFloat(static_cast<uint32_t>(a));
            if (x <= 0.0f) {
                overflow = true;
                out = 0ULL;
                return;
            }
            out = tqex_semantics::FloatToBits(log10f(x));
        }
        return;
    case TQEX_EOP_EXP:
        if (dst_dt == TQEX_TCR_F64) {
            out = tqex_semantics::DoubleToBits(exp(tqex_semantics::BitsToDouble(a)));
        } else {
            out = tqex_semantics::FloatToBits(
                expf(tqex_semantics::BitsToFloat(static_cast<uint32_t>(a))));
        }
        return;
    default:
        out = 0ULL;
        return;
    }
}

template <bool kHasVarchar, typename ProgT, typename MetaT, typename ColT>
__device__ inline void EvalVmRow(const ProgT &prog, const MetaT &meta, const ColT *inputs,
                                 const uint8_t *d_string_preds, uint64_t total_rows, uint64_t row,
                                 const uint8_t *str_pool_base, uint64_t &out_scalar,
                                 tqex_expr::ExprStrSlice &out_str, bool &out_valid,
                                 bool &overflow) {
    if constexpr (!kHasVarchar) {
        (void)str_pool_base;
    }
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
            LoadScalar64FromAnyCol(inputs[s0], row, val, v);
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
        case TQEX_EOP_DATE_TRUNC_WEEK:
        case TQEX_EOP_DATE_TRUNC_MONTH:
        case TQEX_EOP_DATE_TRUNC_QUARTER:
        case TQEX_EOP_DATE_TRUNC_YEAR:
        case TQEX_EOP_EXTRACT_MINUTE:
        case TQEX_EOP_EXTRACT_SECOND:
        case TQEX_EOP_EXTRACT_HOUR:
        case TQEX_EOP_EXTRACT_DAY:
        case TQEX_EOP_EXTRACT_MONTH:
        case TQEX_EOP_EXTRACT_QUARTER:
        case TQEX_EOP_EXTRACT_DOW:
        case TQEX_EOP_EXTRACT_DOY:
        case TQEX_EOP_EXTRACT_WEEK:
        case TQEX_EOP_EXTRACT_EPOCH:
        case TQEX_EOP_TIMESTAMP_TO_DATE: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                bool tv = true;
                tqex_expr::EvalTemporal64(op, s0_dt, ins.result_type, vm.reg[s0], res, &tv);
                vm.reg[dst] = res;
                set_valid(dst, tv);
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
        case TQEX_EOP_FLOOR:
        case TQEX_EOP_CEIL:
        case TQEX_EOP_TRUNC:
        case TQEX_EOP_ROUND:
        case TQEX_EOP_SIGN:
        case TQEX_EOP_SQRT:
        case TQEX_EOP_POW:
        case TQEX_EOP_LN:
        case TQEX_EOP_LOG10:
        case TQEX_EOP_EXP: {
            const bool has_reg_b =
                (op == TQEX_EOP_POW) ||
                (op == TQEX_EOP_ROUND && s1 != tqex_expr::kExprUnusedReg);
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
        case TQEX_EOP_GREATEST:
        case TQEX_EOP_LEAST: {
            const bool v0 = get_valid(s0);
            const bool v1 = get_valid(s1);
            if (!v0 && !v1) {
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TQEX_TCR_VARCHAR) {
                        str_reg[dst] = tqex_expr::ExprStrSlice{nullptr, 0u, 0u};
                        set_valid(dst, false);
                        break;
                    }
                }
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else if (v0 && !v1) {
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TQEX_TCR_VARCHAR) {
                        str_reg[dst] = str_reg[s0];
                        set_valid(dst, true);
                        break;
                    }
                }
                vm.reg[dst] = vm.reg[s0];
                set_valid(dst, true);
            } else if (!v0 && v1) {
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TQEX_TCR_VARCHAR) {
                        str_reg[dst] = str_reg[s1];
                        set_valid(dst, true);
                        break;
                    }
                }
                vm.reg[dst] = vm.reg[s1];
                set_valid(dst, true);
            } else {
                const uint8_t cmp_op = (op == TQEX_EOP_GREATEST) ? TQEX_EOP_GREATER_THAN
                                                                 : TQEX_EOP_LESS_THAN;
                if constexpr (kHasVarchar) {
                    if (ins.result_type == TQEX_TCR_VARCHAR) {
                        const bool take_s1 =
                            tqex_expr::EvalCompareStr(cmp_op, str_reg[s1], str_reg[s0]);
                        str_reg[dst] = take_s1 ? str_reg[s1] : str_reg[s0];
                        set_valid(dst, true);
                        break;
                    }
                }
                const bool take_s1 =
                    tqex_expr::EvalCompare64(cmp_op, ins.result_type, vm.reg[s1], vm.reg[s0]);
                vm.reg[dst] = take_s1 ? vm.reg[s1] : vm.reg[s0];
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_BIT_AND:
        case TQEX_EOP_BIT_OR:
        case TQEX_EOP_BIT_XOR:
        case TQEX_EOP_BIT_SHL:
        case TQEX_EOP_BIT_SHR: {
            if (!get_valid(s0) || !get_valid(s1)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], vm.reg[s1], res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, !overflow);
            }
            break;
        }
        case TQEX_EOP_BIT_NOT: {
            if (!get_valid(s0)) {
                vm.reg[dst] = 0ULL;
                set_valid(dst, false);
            } else {
                uint64_t res = 0ULL;
                EvalBitwiseOp64(op, ins.result_type, vm.reg[s0], 0ULL, res, overflow);
                vm.reg[dst] = res;
                set_valid(dst, true);
            }
            break;
        }
        case TQEX_EOP_IS_DISTINCT_FROM:
        case TQEX_EOP_IS_NOT_DISTINCT_FROM: {
            const bool v0 = get_valid(s0);
            const bool v1 = get_valid(s1);
            bool is_eq = false;
            if (!v0 && !v1) {
                is_eq = true;
            } else if (v0 && v1) {
                if constexpr (kHasVarchar) {
                    is_eq = (s0_dt == TQEX_TCR_VARCHAR)
                                ? tqex_expr::EvalCompareStr(TQEX_EOP_EQUAL, str_reg[s0],
                                                            str_reg[s1])
                                : tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, s0_dt, vm.reg[s0],
                                                           vm.reg[s1]);
                } else {
                    is_eq = tqex_expr::EvalCompare64(TQEX_EOP_EQUAL, s0_dt, vm.reg[s0], vm.reg[s1]);
                }
            }
            const bool res = (op == TQEX_EOP_IS_DISTINCT_FROM) ? !is_eq : is_eq;
            vm.reg[dst] = res ? 1ULL : 0ULL;
            set_valid(dst, true);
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
__global__ __launch_bounds__(kBlockThreads) void EvalVmFixedKernel(
    const TqexExprProgramDesc *d_prog, const tqex_expr::ExprProgramMeta *d_meta,
    const tqex_expr::ExprDeviceCol *d_inputs, uint32_t num_inputs, const uint8_t *d_string_preds,
    uint64_t row_count, void *dst_data, uint64_t *dst_valid, uint32_t *d_flags) {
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

// Inline-parameter fixed-width VM kernel: receives VmInlineFixedBundle directly by value in
// kernel arguments (0 H2D staging, 0 SMEM program copies). When kTrackNulls is false (provably
// non-null output and overflow-free program), writes all-valid bitmask words directly with zero
// __syncthreads(), zero SMEM, and zero d_flags atomics/D2H readback.
template <bool kTrackNulls>
__global__ __launch_bounds__(kBlockThreads) void EvalVmFixedInlineKernel(
    VmInlineFixedBundle bundle, const uint8_t *d_string_preds, uint64_t row_count, void *dst_data,
    uint64_t *dst_valid, uint32_t *d_flags) {
    __shared__ uint8_t s_valid[kTrackNulls ? kBlockThreads : 1u];
    if constexpr (!kTrackNulls) {
        (void)s_valid;
        (void)d_flags;
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t out_dtype = bundle.output_dtype;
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
            EvalVmRow<false>(bundle, bundle, bundle.cols, d_string_preds, row_count, row, nullptr,
                             out_scalar, out_str, out_valid, overflow);
            if constexpr (kTrackNulls) {
                if (overflow) local_overflow = 1u;
                if (out_valid && !overflow) {
                    tqex_expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_scalar);
                    valid_flag = 1u;
                } else {
                    tqex_expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                    if (!overflow) local_null = 1u;
                }
            } else {
                tqex_expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_scalar);
            }
        }
        if constexpr (kTrackNulls) {
            PackBlockValidBits(s_valid, valid_flag, block_row, row_count, dst_valid);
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

__device__ __forceinline__ int64_t FastVmLoadI64(const int64_t *ptr) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t FastVmLoadI32(const int32_t *ptr) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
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
    if constexpr (kOp == TQEX_EOP_EXTRACT_MINUTE || kOp == TQEX_EOP_EXTRACT_SECOND ||
                  kOp == TQEX_EOP_EXTRACT_HOUR) {
        if (src_dt == TQEX_TCR_I64) {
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
                if constexpr (kOp == TQEX_EOP_EXTRACT_MINUTE) {
                    v = static_cast<uint32_t>(u % 3600000000ULL) / 60000000u;
                } else if constexpr (kOp == TQEX_EOP_EXTRACT_SECOND) {
                    v = static_cast<uint32_t>(u % 60000000ULL) / 1000000u;
                } else {
                    v = static_cast<uint32_t>((u % 86400000000ULL) >> 10u) / 3515625u;
                }
                mid_out = static_cast<uint64_t>(v);
                return;
            }
        }
    }
    tqex_expr::EvalTemporal64(kOp, src_dt, mid_dt, raw_u64, mid_out, &valid_out);
}

// Specialized 4x-unrolled direct temporal kernel for 2-op (COLUMN -> EXTRACT/DATE_TRUNC) and
// 3-op (COLUMN -> EXTRACT/DATE_TRUNC -> CAST) programs. Eliminates per-row bytecode switch,
// register-array local spills, program H2D staging, and SMEM validity-bit barrier overhead while
// preserving bit-exact DuckDB temporal, +/-infinity -> NULL, and checked-cast overflow semantics.
template <uint8_t kOp, typename OutT>
__global__ __launch_bounds__(kBlockThreads) void EvalFastTemporalFixedKernel(
    tqex_expr::ExprDeviceCol col0, uint64_t row_count, uint8_t mid_dtype, uint8_t out_dtype,
    uint8_t has_cast, OutT *__restrict__ dst_data, uint64_t *__restrict__ dst_valid,
    uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    (void)s_valid;

    constexpr uint32_t kUnroll = 4u;
    constexpr uint64_t kIterRows = static_cast<uint64_t>(kBlockThreads) * kUnroll;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kIterRows;
    const uint8_t src_dt = col0.dtype;
    const bool no_in_nulls =
        (col0.has_nulls == 0u) ||
        ((col0.valid_is_u8 != 0u) ? (col0.valid_u8 == nullptr) : (col0.valid_bits == nullptr));
    const bool direct_i64 =
        (src_dt == TQEX_TCR_I64) && (col0.fixed_width == 0u || col0.fixed_width == 8u);
    const bool direct_i32 =
        (src_dt == TQEX_TCR_I32) && (col0.fixed_width == 0u || col0.fixed_width == 4u);
    const auto *raw_i64_ptr = static_cast<const int64_t *>(col0.data);
    const auto *raw_i32_ptr = static_cast<const int32_t *>(col0.data);
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
            const uint64_t row = block_row + static_cast<uint64_t>(u) * kBlockThreads + tid;
            if (row < row_count) {
                uint64_t raw_u64 = 0ULL;
                bool in_valid = true;
                if (no_in_nulls && direct_i64) {
                    raw_u64 = static_cast<uint64_t>(FastVmLoadI64(raw_i64_ptr + row));
                } else if (no_in_nulls && direct_i32) {
                    raw_u64 =
                        static_cast<uint64_t>(static_cast<int64_t>(FastVmLoadI32(raw_i32_ptr + row)));
                } else {
                    tqex_expr::LoadScalar64FromCol(col0, row, raw_u64, in_valid);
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
                            tqex_expr::EvalCast64(mid_dtype, out_dtype, mid_u64, out_u64, overflow);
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            #pragma unroll
            for (uint32_t u = 0u; u < kUnroll; ++u) {
                const uint32_t m32 = __ballot_sync(0xFFFFFFFFu, vflag[u] != 0u);
                if ((tid & 31u) == 0u) {
                    const uint64_t hidx =
                        ((block_row + static_cast<uint64_t>(u) * kBlockThreads) >> 5u) +
                        (tid >> 5u);
                    if (hidx < total_valid_halves) {
                        dst_valid_u32[hidx] = m32;
                    }
                }
            }
#else
            #pragma unroll
            for (uint32_t u = 0u; u < kUnroll; ++u) {
                const uint64_t tile_row = block_row + static_cast<uint64_t>(u) * kBlockThreads;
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

__global__ __launch_bounds__(kBlockThreads) void EvalVmVarcharPass1Kernel(
    const TqexExprProgramDesc *d_prog, const tqex_expr::ExprProgramMeta *d_meta,
    const tqex_expr::ExprDeviceCol *d_inputs, uint32_t num_inputs, const uint8_t *d_string_preds,
    uint64_t row_count, uint32_t *d_len_scratch, uint32_t *dst_lengths, uint64_t *dst_valid,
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

__global__ __launch_bounds__(kBlockThreads) void EvalVmVarcharPass2Kernel(
    const TqexExprProgramDesc *d_prog, const tqex_expr::ExprProgramMeta *d_meta,
    const tqex_expr::ExprDeviceCol *d_inputs, uint32_t num_inputs, const uint8_t *d_string_preds,
    uint64_t row_count, const uint32_t *dst_offsets, uint8_t *dst_chars) {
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
                           const TqexTcrColumnView *inputs, uint32_t num_inputs, uint64_t row_count,
                           int32_t device_id, std::vector<std::shared_ptr<void>> &pins,
                           uint8_t *h_meta, BumpAlloc &ba, hipStream_t stream,
                           TqexExprProgramDesc **d_prog_out, tqex_expr::ExprProgramMeta **d_meta_out,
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
            const int32_t rrc =
                tqex_expr::ResolveDeviceCol(inputs[i], row_count, device_id, pins, h_in[i]);
            if (rrc != TQEX_EXPR_OK) return rrc;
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

bool LaunchFastTemporalKernel(uint8_t op, const tqex_expr::ExprDeviceCol &col0, uint64_t row_count,
                              uint8_t mid_dtype, uint8_t out_dtype, bool has_cast, void *dst_data,
                              uint64_t *dst_valid, uint32_t *d_flags, hipStream_t stream) {
    constexpr uint64_t kIterRows = static_cast<uint64_t>(kBlockThreads) * 4ULL;
    const uint64_t blocks_raw = (row_count + kIterRows - 1ULL) / kIterRows;
    const uint32_t grid = static_cast<uint32_t>(
        blocks_raw == 0ULL ? 1ULL : (blocks_raw > kMaxGridBlocks ? kMaxGridBlocks : blocks_raw));
    const uint8_t cast_u8 = has_cast ? 1u : 0u;

    auto launch_typed = [&](auto op_tag) -> bool {
        constexpr uint8_t kOp = decltype(op_tag)::value;
        if constexpr (kOp == TQEX_EOP_DATE_TRUNC_SECOND || kOp == TQEX_EOP_DATE_TRUNC_MINUTE ||
                      kOp == TQEX_EOP_DATE_TRUNC_HOUR) {
            if (out_dtype != TQEX_TCR_I64) return false;
            EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kBlockThreads, 0, stream>>>(
                col0, row_count, mid_dtype, out_dtype, cast_u8, static_cast<int64_t *>(dst_data),
                dst_valid, d_flags);
            return true;
        } else if constexpr (kOp == TQEX_EOP_DATE_TRUNC_DAY || kOp == TQEX_EOP_TIMESTAMP_TO_DATE ||
                             kOp == TQEX_EOP_EXTRACT_YEAR) {
            if (out_dtype == TQEX_TCR_I32) {
                EvalFastTemporalFixedKernel<kOp, int32_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int32_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TQEX_TCR_I64) {
                EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int64_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            return false;
        } else if constexpr (kOp == TQEX_EOP_EXTRACT_DOY) {
            if (out_dtype == TQEX_TCR_U16) {
                EvalFastTemporalFixedKernel<kOp, uint16_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<uint16_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TQEX_TCR_I32) {
                EvalFastTemporalFixedKernel<kOp, int32_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int32_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TQEX_TCR_I64) {
                EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int64_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            return false;
        } else {
            if (out_dtype == TQEX_TCR_U8) {
                EvalFastTemporalFixedKernel<kOp, uint8_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<uint8_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TQEX_TCR_U16) {
                EvalFastTemporalFixedKernel<kOp, uint16_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<uint16_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TQEX_TCR_I32) {
                EvalFastTemporalFixedKernel<kOp, int32_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int32_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            if (out_dtype == TQEX_TCR_I64) {
                EvalFastTemporalFixedKernel<kOp, int64_t><<<grid, kBlockThreads, 0, stream>>>(
                    col0, row_count, mid_dtype, out_dtype, cast_u8,
                    static_cast<int64_t *>(dst_data), dst_valid, d_flags);
                return true;
            }
            return false;
        }
    };

    switch (op) {
    case TQEX_EOP_EXTRACT_SECOND:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_SECOND>{});
    case TQEX_EOP_EXTRACT_MINUTE:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_MINUTE>{});
    case TQEX_EOP_EXTRACT_HOUR:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_HOUR>{});
    case TQEX_EOP_EXTRACT_DAY:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_DAY>{});
    case TQEX_EOP_EXTRACT_MONTH:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_MONTH>{});
    case TQEX_EOP_EXTRACT_QUARTER:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_QUARTER>{});
    case TQEX_EOP_EXTRACT_YEAR:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_YEAR>{});
    case TQEX_EOP_EXTRACT_DOW:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_DOW>{});
    case TQEX_EOP_EXTRACT_DOY:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_DOY>{});
    case TQEX_EOP_EXTRACT_WEEK:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_EXTRACT_WEEK>{});
    case TQEX_EOP_DATE_TRUNC_SECOND:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_DATE_TRUNC_SECOND>{});
    case TQEX_EOP_DATE_TRUNC_MINUTE:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_DATE_TRUNC_MINUTE>{});
    case TQEX_EOP_DATE_TRUNC_HOUR:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_DATE_TRUNC_HOUR>{});
    case TQEX_EOP_DATE_TRUNC_DAY:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_DATE_TRUNC_DAY>{});
    case TQEX_EOP_TIMESTAMP_TO_DATE:
        return launch_typed(std::integral_constant<uint8_t, TQEX_EOP_TIMESTAMP_TO_DATE>{});
    default:
        return false;
    }
}

bool TryMatchFastTemporalProgram(const TqexExprProgramDesc *prog,
                                 const tqex_expr::ExprProgramMeta &meta, uint32_t num_inputs,
                                 uint8_t &col_idx_out, uint8_t &op_out, uint8_t &mid_dtype_out,
                                 uint8_t &out_dtype_out, bool &has_cast_out) {
    if (meta.uses_varchar != 0u || meta.uses_string_preds != 0u) return false;
    if (prog->num_instructions != 2u && prog->num_instructions != 3u) return false;
    const TqexExprInstr &ins0 = prog->instructions[0];
    const TqexExprInstr &ins1 = prog->instructions[1];
    if (ins0.opcode != TQEX_EOP_COLUMN || ins0.src0_reg >= num_inputs) return false;
    if (ins0.result_type != TQEX_TCR_I64 && ins0.result_type != TQEX_TCR_I32) return false;
    if (ins1.src0_reg != ins0.dst_reg) return false;
    if (ins1.result_type != TQEX_TCR_I32 && ins1.result_type != TQEX_TCR_I64) return false;

    const uint8_t op = ins1.opcode;
    const bool op_supported =
        (op == TQEX_EOP_EXTRACT_SECOND || op == TQEX_EOP_EXTRACT_MINUTE ||
         op == TQEX_EOP_EXTRACT_HOUR || op == TQEX_EOP_EXTRACT_DAY ||
         op == TQEX_EOP_EXTRACT_MONTH || op == TQEX_EOP_EXTRACT_QUARTER ||
         op == TQEX_EOP_EXTRACT_YEAR || op == TQEX_EOP_EXTRACT_DOW ||
         op == TQEX_EOP_EXTRACT_DOY || op == TQEX_EOP_EXTRACT_WEEK ||
         op == TQEX_EOP_DATE_TRUNC_SECOND || op == TQEX_EOP_DATE_TRUNC_MINUTE ||
         op == TQEX_EOP_DATE_TRUNC_HOUR || op == TQEX_EOP_DATE_TRUNC_DAY ||
         op == TQEX_EOP_TIMESTAMP_TO_DATE);
    if (!op_supported) return false;

    bool has_cast = false;
    uint8_t out_dt = ins1.result_type;
    if (prog->num_instructions == 2u) {
        if (ins1.dst_reg != prog->output_reg) return false;
    } else {
        const TqexExprInstr &ins2 = prog->instructions[2];
        if (ins2.opcode != TQEX_EOP_CAST || ins2.src0_reg != ins1.dst_reg ||
            ins2.dst_reg != prog->output_reg) {
            return false;
        }
        has_cast = true;
        out_dt = ins2.result_type;
    }

    if (op == TQEX_EOP_DATE_TRUNC_SECOND || op == TQEX_EOP_DATE_TRUNC_MINUTE ||
        op == TQEX_EOP_DATE_TRUNC_HOUR) {
        if (out_dt != TQEX_TCR_I64) return false;
    } else if (op == TQEX_EOP_DATE_TRUNC_DAY || op == TQEX_EOP_TIMESTAMP_TO_DATE ||
               op == TQEX_EOP_EXTRACT_YEAR) {
        if (out_dt != TQEX_TCR_I32 && out_dt != TQEX_TCR_I64) return false;
    } else if (op == TQEX_EOP_EXTRACT_DOY) {
        if (out_dt != TQEX_TCR_U16 && out_dt != TQEX_TCR_I32 && out_dt != TQEX_TCR_I64) {
            return false;
        }
    } else {
        if (out_dt != TQEX_TCR_U8 && out_dt != TQEX_TCR_U16 && out_dt != TQEX_TCR_I32 &&
            out_dt != TQEX_TCR_I64) {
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

inline bool IsSafeCastNoOverflow(uint8_t src_dt, uint8_t dst_dt) {
    if (src_dt == dst_dt) return true;
    if (dst_dt == TQEX_TCR_BOOL || dst_dt == TQEX_TCR_F32 || dst_dt == TQEX_TCR_F64) return true;
    if (src_dt == TQEX_TCR_BOOL) {
        return tqex_expr::IsIntegerDType(dst_dt);
    }
    if (tqex_expr::IsSignedIntDType(src_dt) && tqex_expr::IsSignedIntDType(dst_dt)) {
        return tqex_expr::SignedMinFor(dst_dt) <= tqex_expr::SignedMinFor(src_dt) &&
               tqex_expr::SignedMaxFor(dst_dt) >= tqex_expr::SignedMaxFor(src_dt);
    }
    if (tqex_expr::IsUnsignedIntDType(src_dt) && tqex_expr::IsUnsignedIntDType(dst_dt)) {
        return tqex_expr::UnsignedMaxFor(dst_dt) >= tqex_expr::UnsignedMaxFor(src_dt);
    }
    if (tqex_expr::IsUnsignedIntDType(src_dt) && tqex_expr::IsSignedIntDType(dst_dt)) {
        return tqex_expr::UnsignedMaxFor(src_dt) <=
               static_cast<uint64_t>(tqex_expr::SignedMaxFor(dst_dt));
    }
    return false;
}

// Builds a compact by-value VmInlineFixedBundle (compacting referenced TQEX_EOP_COLUMN indices
// into <= kInlineMaxCols slots) and performs exact register-level nullability + overflow analysis.
// Returns false if the program exceeds inline limits (caller falls back to StageProgramBundle).
bool TryBuildInlineFixedBundle(const TqexExprProgramDesc *prog,
                               const tqex_expr::ExprProgramMeta &meta,
                               const TqexTcrColumnView *inputs, uint32_t num_inputs,
                               uint64_t row_count, int32_t device_id,
                               std::vector<std::shared_ptr<void>> &pins,
                               VmInlineFixedBundle &bundle_out, bool &output_may_be_null_out,
                               bool &can_overflow_out, int32_t &err_rc_out) {
    err_rc_out = TQEX_EXPR_OK;
    output_may_be_null_out = true;
    can_overflow_out = true;

    if (meta.uses_varchar != 0u || meta.produces_varchar != 0u) return false;
    if (prog->num_instructions == 0u || prog->num_instructions > kInlineMaxInstrs) return false;

    std::memset(&bundle_out, 0, sizeof(bundle_out));
    uint8_t orig_col_idx[kInlineMaxCols]{};
    uint8_t used_cols = 0u;

    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        TqexExprInstr ins = prog->instructions[pc];
        if (ins.opcode == TQEX_EOP_COLUMN) {
            if (ins.src0_reg >= num_inputs) {
                err_rc_out = TQEX_EXPR_ERR_INVALID_ARG;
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
    }
    bundle_out.num_instructions = prog->num_instructions;
    bundle_out.output_reg = prog->output_reg;
    bundle_out.output_dtype = prog->output_dtype;
    bundle_out.num_cols = used_cols;

    for (uint8_t c = 0u; c < used_cols; ++c) {
        tqex_expr::ExprDeviceCol dc{};
        const int32_t rrc =
            tqex_expr::ResolveDeviceCol(inputs[orig_col_idx[c]], row_count, device_id, pins, dc);
        if (rrc != TQEX_EXPR_OK) {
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

    uint8_t reg_may_null[TQEX_EXPR_MAX_REGISTERS]{};
    bool can_overflow = false;
    for (uint16_t pc = 0u; pc < bundle_out.num_instructions; ++pc) {
        const TqexExprInstr &ins = bundle_out.instructions[pc];
        const uint8_t op = ins.opcode;
        const uint8_t dst = ins.dst_reg;
        const uint8_t s0 = ins.src0_reg;
        const uint8_t s1 = ins.src1_reg;
        const uint8_t s2 = ins.src2_reg;

        switch (op) {
        case TQEX_EOP_COLUMN:
            reg_may_null[dst] = bundle_out.cols[s0].has_nulls;
            break;
        case TQEX_EOP_CONSTANT:
            reg_may_null[dst] = ((ins.flags & tqex_expr::kInstrFlagConstNull) != 0u) ? 1u : 0u;
            break;
        case TQEX_EOP_REFERENCE:
        case TQEX_EOP_NOT:
        case TQEX_EOP_FLOOR:
        case TQEX_EOP_CEIL:
        case TQEX_EOP_TRUNC:
        case TQEX_EOP_SIGN:
        case TQEX_EOP_EXP:
        case TQEX_EOP_BIT_NOT:
        case TQEX_EOP_DATE_TRUNC_SECOND:
        case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR:
        case TQEX_EOP_DATE_TRUNC_DAY:
        case TQEX_EOP_DATE_TRUNC_WEEK:
        case TQEX_EOP_DATE_TRUNC_MONTH:
        case TQEX_EOP_DATE_TRUNC_QUARTER:
        case TQEX_EOP_DATE_TRUNC_YEAR:
        case TQEX_EOP_TIMESTAMP_TO_DATE:
            reg_may_null[dst] = reg_may_null[s0];
            break;
        case TQEX_EOP_ROUND:
            reg_may_null[dst] =
                (reg_may_null[s0] != 0u ||
                 (s1 != tqex_expr::kExprUnusedReg && reg_may_null[s1] != 0u))
                    ? 1u
                    : 0u;
            break;
        case TQEX_EOP_ADD:
        case TQEX_EOP_SUBTRACT:
        case TQEX_EOP_MULTIPLY:
            reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            if (tqex_expr::IsIntegerDType(ins.result_type)) can_overflow = true;
            break;
        case TQEX_EOP_DIVIDE:
            if (ins.result_type == TQEX_TCR_F32 || ins.result_type == TQEX_TCR_F64) {
                reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            } else {
                reg_may_null[dst] = 1u; // Integer div-by-zero yields SQL NULL
                if (tqex_expr::IsSignedIntDType(ins.result_type)) can_overflow = true;
            }
            break;
        case TQEX_EOP_INT_DIV:
            reg_may_null[dst] = 1u;
            if (tqex_expr::IsSignedIntDType(ins.result_type)) can_overflow = true;
            break;
        case TQEX_EOP_MOD:
            reg_may_null[dst] = 1u;
            break;
        case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT:
        case TQEX_EOP_DECIMAL_MULTIPLY:
            reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            can_overflow = true;
            break;
        case TQEX_EOP_NEG:
        case TQEX_EOP_ABS:
            reg_may_null[dst] = reg_may_null[s0];
            if (tqex_expr::IsSignedIntDType(ins.result_type)) can_overflow = true;
            break;
        case TQEX_EOP_CAST:
            reg_may_null[dst] = reg_may_null[s0];
            if (!IsSafeCastNoOverflow(bundle_out.src0_dtype[pc], ins.result_type)) {
                can_overflow = true;
            }
            break;
        case TQEX_EOP_EQUAL:
        case TQEX_EOP_NOT_EQUAL:
        case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL:
        case TQEX_EOP_GREATER_THAN:
        case TQEX_EOP_GREATER_THAN_OR_EQUAL:
        case TQEX_EOP_AND:
        case TQEX_EOP_OR:
        case TQEX_EOP_POW:
        case TQEX_EOP_BIT_AND:
        case TQEX_EOP_BIT_OR:
        case TQEX_EOP_BIT_XOR:
        case TQEX_EOP_BIT_SHR:
            reg_may_null[dst] = (reg_may_null[s0] != 0u || reg_may_null[s1] != 0u) ? 1u : 0u;
            break;
        case TQEX_EOP_IS_NULL:
        case TQEX_EOP_IS_NOT_NULL:
        case TQEX_EOP_IS_DISTINCT_FROM:
        case TQEX_EOP_IS_NOT_DISTINCT_FROM:
            reg_may_null[dst] = 0u;
            break;
        case TQEX_EOP_CASE_WHEN:
            reg_may_null[dst] = (reg_may_null[s1] != 0u || reg_may_null[s2] != 0u) ? 1u : 0u;
            break;
        case TQEX_EOP_COALESCE:
        case TQEX_EOP_GREATEST:
        case TQEX_EOP_LEAST:
            reg_may_null[dst] = (reg_may_null[s0] != 0u && reg_may_null[s1] != 0u) ? 1u : 0u;
            break;
        case TQEX_EOP_NULLIF:
        case TQEX_EOP_STRING_PRED_REF:
        case TQEX_EOP_EXTRACT_YEAR:
        case TQEX_EOP_EXTRACT_MINUTE:
        case TQEX_EOP_EXTRACT_SECOND:
        case TQEX_EOP_EXTRACT_HOUR:
        case TQEX_EOP_EXTRACT_DAY:
        case TQEX_EOP_EXTRACT_MONTH:
        case TQEX_EOP_EXTRACT_QUARTER:
        case TQEX_EOP_EXTRACT_DOW:
        case TQEX_EOP_EXTRACT_DOY:
        case TQEX_EOP_EXTRACT_WEEK:
        case TQEX_EOP_EXTRACT_EPOCH:
            reg_may_null[dst] = 1u;
            break;
        case TQEX_EOP_SQRT:
        case TQEX_EOP_LN:
        case TQEX_EOP_LOG10:
        case TQEX_EOP_BIT_SHL:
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

int32_t DispatchVmFixed(const TqexExprProgramDesc *prog, const tqex_expr::ExprProgramMeta &meta,
                        const TqexTcrColumnView *inputs, uint32_t num_inputs,
                        const uint8_t *d_string_preds, uint64_t row_count,
                        TqexTcrColumnView *dst_out, int32_t device_id) {
    uint8_t fast_col_idx = 0u;
    uint8_t fast_op = 0u;
    uint8_t fast_mid_dt = 0u;
    uint8_t fast_out_dt = 0u;
    bool fast_has_cast = false;
    if (TryMatchFastTemporalProgram(prog, meta, num_inputs, fast_col_idx, fast_op, fast_mid_dt,
                                    fast_out_dt, fast_has_cast)) {
        std::vector<std::shared_ptr<void>> pins;
        tqex_expr::ExprDeviceCol col0{};
        const int32_t rrc =
            tqex_expr::ResolveDeviceCol(inputs[fast_col_idx], row_count, device_id, pins, col0);
        if (rrc != TQEX_EXPR_OK) return rrc;

        const bool fast_in_nullable =
            (col0.has_nulls != 0u) &&
            ((col0.valid_is_u8 != 0u) ? (col0.valid_u8 != nullptr) : (col0.valid_bits != nullptr));
        const bool fast_op_can_null =
            (fast_op != TQEX_EOP_DATE_TRUNC_SECOND && fast_op != TQEX_EOP_DATE_TRUNC_MINUTE &&
             fast_op != TQEX_EOP_DATE_TRUNC_HOUR && fast_op != TQEX_EOP_DATE_TRUNC_DAY &&
             fast_op != TQEX_EOP_TIMESTAMP_TO_DATE);
        const bool fast_can_overflow =
            fast_has_cast && !IsSafeCastNoOverflow(fast_mid_dt, fast_out_dt);
        const bool need_flags = fast_in_nullable || fast_op_can_null || fast_can_overflow;

        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(
            tqex_arena_pool::ExecLane::FAST, need_flags ? kScratchAlign : 0u, device_id);
        if (!sc) return TQEX_EXPR_ERR_DEVICE_ALLOC;
        if (need_flags && !sc.Ensure(kScratchAlign, 64u, device_id)) {
            return TQEX_EXPR_ERR_DEVICE_ALLOC;
        }

        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        uint32_t *d_flags = nullptr;
        if (need_flags) {
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            d_flags = ba.Alloc<uint32_t>(2u);
            if (!d_flags) return TQEX_EXPR_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
        if (LaunchFastTemporalKernel(fast_op, col0, row_count, fast_mid_dt, fast_out_dt,
                                     fast_has_cast, dst_out->data, dst_out->valid_bits, d_flags,
                                     stream)) {
            if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            if (need_flags) {
                auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u,
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TQEX_EXPR_ERR_KERNEL_LAUNCH;
                }
                if (h_flags[0] != 0u) return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
                dst_out->row_count = row_count;
                dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
            } else {
                if (HipFail(hipStreamSynchronize(stream))) return TQEX_EXPR_ERR_KERNEL_LAUNCH;
                dst_out->row_count = row_count;
                dst_out->has_nulls = 0u;
            }
            return TQEX_EXPR_OK;
        }
    }

    if (meta.uses_varchar == 0u && meta.produces_varchar == 0u && prog->num_instructions > 0u &&
        prog->num_instructions <= kInlineMaxInstrs) {
        std::vector<std::shared_ptr<void>> pins;
        VmInlineFixedBundle bundle{};
        bool output_may_be_null = true;
        bool can_overflow = true;
        int32_t build_rc = TQEX_EXPR_OK;
        if (TryBuildInlineFixedBundle(prog, meta, inputs, num_inputs, row_count, device_id, pins,
                                      bundle, output_may_be_null, can_overflow, build_rc)) {
            if (build_rc != TQEX_EXPR_OK) return build_rc;
            const bool need_flags = output_may_be_null || can_overflow;

            DefaultStreamFence fence;
            auto sc = tqex_arena_pool::ArenaPool().Acquire(
                tqex_arena_pool::ExecLane::FAST, need_flags ? kScratchAlign : 0u, device_id);
            if (!sc) return TQEX_EXPR_ERR_DEVICE_ALLOC;
            if (need_flags && !sc.Ensure(kScratchAlign, 64u, device_id)) {
                return TQEX_EXPR_ERR_DEVICE_ALLOC;
            }

            hipStream_t stream = sc.stream();
            if (!fence.Wait(stream, device_id)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

            const uint32_t grid = GridBlocksFor(row_count);
            if (!need_flags) {
                EvalVmFixedInlineKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    bundle, d_string_preds, row_count, dst_out->data, dst_out->valid_bits, nullptr);
                if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                    return TQEX_EXPR_ERR_KERNEL_LAUNCH;
                }
                dst_out->row_count = row_count;
                dst_out->has_nulls = 0u;
                return TQEX_EXPR_OK;
            }

            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
            if (!d_flags) return TQEX_EXPR_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
            EvalVmFixedInlineKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                bundle, d_string_preds, row_count, dst_out->data, dst_out->valid_bits, d_flags);
            if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

            auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u,
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
            if (h_flags[0] != 0u) return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
            dst_out->row_count = row_count;
            dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
            return TQEX_EXPR_OK;
        }
    }

    const size_t inputs_bytes =
        static_cast<size_t>(num_inputs) * sizeof(tqex_expr::ExprDeviceCol);
    const size_t need_dev = AlignUp(sizeof(TqexExprProgramDesc)) +
                            AlignUp(sizeof(tqex_expr::ExprProgramMeta)) +
                            AlignUp(inputs_bytes) + kScratchAlign * 2u;
    const size_t need_host = AlignUp(sizeof(StageHeader), 64u) + AlignUp(inputs_bytes, 64u) + 64u;

    std::vector<std::shared_ptr<void>> pins;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    TqexExprProgramDesc *d_prog = nullptr;
    tqex_expr::ExprProgramMeta *d_meta = nullptr;
    tqex_expr::ExprDeviceCol *d_in = nullptr;
    const int32_t st_rc = StageProgramBundle(prog, meta, inputs, num_inputs, row_count, device_id,
                                             pins, sc.h_meta(), ba, stream, &d_prog, &d_meta,
                                             &d_in);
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

    std::vector<std::shared_ptr<void>> pins;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    TqexExprProgramDesc *d_prog = nullptr;
    tqex_expr::ExprProgramMeta *d_meta = nullptr;
    tqex_expr::ExprDeviceCol *d_in = nullptr;
    const int32_t st_rc = StageProgramBundle(prog, meta, inputs, num_inputs, row_count, device_id,
                                             pins, sc.h_meta(), ba, stream, &d_prog, &d_meta,
                                             &d_in);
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

// Self-contained E3 program validator covering opcodes 1..75 (including math, bitwise,
// null-skipping GREATEST/LEAST, and IS [NOT] DISTINCT FROM).
int32_t ValidateAndAnalyzeVmProgram(const TqexExprProgramDesc *prog,
                                    const TqexTcrColumnView *inputs, uint32_t num_inputs,
                                    const uint8_t *d_string_preds_or_null,
                                    uint32_t num_string_preds,
                                    const TqexTcrColumnView *dst_out,
                                    tqex_expr::ExprProgramMeta &meta, uint64_t &out_row_count) {
    constexpr uint32_t max_regs = tqex_expr::kExprE3MaxRegs;
    std::memset(&meta, 0, sizeof(meta));
    out_row_count = 0ULL;
    if (!prog || !dst_out) return TQEX_EXPR_ERR_INVALID_ARG;
    if (prog->collation_is_non_binary != 0u) return TQEX_EXPR_ERR_NON_BINARY_COLLATION;
    if (prog->num_instructions == 0u) return TQEX_EXPR_ERR_INVALID_ARG;
    if (prog->num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS || prog->max_live_regs > max_regs ||
        prog->output_reg >= max_regs || prog->num_string_lits > TQEX_EXPR_MAX_CONST_STRINGS ||
        prog->string_pool_bytes > TQEX_EXPR_CONST_STRING_POOL_BYTES) {
        return TQEX_EXPR_ERR_PROGRAM_TOO_LARGE;
    }
    if (!tqex_expr::IsValidDType(prog->output_dtype) ||
        dst_out->dtype != static_cast<int32_t>(prog->output_dtype)) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    if (dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_EXPR_ERR_UNSUPPORTED;
    if ((num_inputs > 0u && !inputs) || prog->num_inputs > num_inputs ||
        (num_string_preds > 0u && !d_string_preds_or_null)) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    if ((prog->flags & tqex_expr::kProgFlagUsesInt128) != 0u ||
        prog->output_dtype == TQEX_TCR_I128) {
        return TQEX_EXPR_ERR_UNSUPPORTED;
    }
    for (uint8_t i = 0u; i < prog->num_string_lits; ++i) {
        if (static_cast<uint32_t>(prog->string_lits[i].offset) + prog->string_lits[i].length >
            prog->string_pool_bytes) {
            return TQEX_EXPR_ERR_INVALID_ARG;
        }
    }

    if (num_inputs > 0u) {
        out_row_count = inputs[0].row_count;
        for (uint32_t i = 0u; i < num_inputs; ++i) {
            const bool is_fixed_ref = (inputs[i].storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF);
            if (inputs[i].storage_kind != TQEX_TCR_STORAGE_FLAT && !is_fixed_ref) {
                return TQEX_EXPR_ERR_UNSUPPORTED;
            }
            if (inputs[i].row_count != out_row_count ||
                !tqex_expr::IsValidDType(static_cast<uint8_t>(inputs[i].dtype))) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            if (is_fixed_ref &&
                (inputs[i].dtype == TQEX_TCR_VARCHAR || inputs[i].dtype == TQEX_TCR_I128)) {
                return TQEX_EXPR_ERR_UNSUPPORTED;
            }
            if (inputs[i].dtype == TQEX_TCR_I128) return TQEX_EXPR_ERR_UNSUPPORTED;
            if (out_row_count > 0ULL && !is_fixed_ref) {
                if (inputs[i].dtype == TQEX_TCR_VARCHAR) {
                    if (!inputs[i].offsets || (inputs[i].byte_count > 0ULL && !inputs[i].data)) {
                        return TQEX_EXPR_ERR_INVALID_ARG;
                    }
                } else if (!inputs[i].data) {
                    return TQEX_EXPR_ERR_INVALID_ARG;
                }
            }
        }
        if (dst_out->row_count != 0ULL && dst_out->row_count != out_row_count) {
            return TQEX_EXPR_ERR_INVALID_ARG;
        }
    } else {
        out_row_count = dst_out->row_count;
    }

    uint8_t reg_dtype[max_regs]{};
    uint8_t reg_def[max_regs]{};
    auto has_reg = [&](uint8_t r) { return r < max_regs && reg_def[r] != 0u; };

    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        const TqexExprInstr &ins = prog->instructions[pc];
        if (ins.dst_reg >= max_regs) return TQEX_EXPR_ERR_PROGRAM_TOO_LARGE;
        if (!tqex_expr::IsValidDType(ins.result_type)) return TQEX_EXPR_ERR_INVALID_ARG;
        if (ins.dst_reg >= meta.max_reg_used) {
            meta.max_reg_used = static_cast<uint8_t>(ins.dst_reg + 1u);
        }
        if (ins.result_type == TQEX_TCR_I128) return TQEX_EXPR_ERR_UNSUPPORTED;
        if (ins.result_type == TQEX_TCR_VARCHAR) meta.uses_varchar = 1u;

        switch (ins.opcode) {
        case TQEX_EOP_COLUMN: {
            const uint32_t eff = (prog->num_inputs > 0u) ? prog->num_inputs : num_inputs;
            if (ins.src0_reg >= eff || ins.src0_reg >= num_inputs ||
                inputs[ins.src0_reg].dtype != static_cast<int32_t>(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            break;
        }
        case TQEX_EOP_CONSTANT:
            if (ins.result_type == TQEX_TCR_VARCHAR &&
                (ins.flags & tqex_expr::kInstrFlagConstNull) == 0u &&
                ins.src0_reg >= prog->num_string_lits) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            break;
        case TQEX_EOP_REFERENCE:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_ADD:
        case TQEX_EOP_SUBTRACT:
        case TQEX_EOP_MULTIPLY:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_DIVIDE:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            if (!tqex_expr::IsNumeric64DType(reg_dtype[ins.src0_reg]) ||
                !tqex_expr::IsNumeric64DType(reg_dtype[ins.src1_reg]) ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return TQEX_EXPR_ERR_UNSUPPORTED;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_INT_DIV:
        case TQEX_EOP_MOD:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            if (!tqex_expr::IsIntegerDType(ins.result_type) &&
                !(ins.opcode == TQEX_EOP_MOD && tqex_expr::IsFloatDType(ins.result_type))) {
                return TQEX_EXPR_ERR_UNSUPPORTED;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_DECIMAL_ADD:
        case TQEX_EOP_DECIMAL_SUBTRACT:
        case TQEX_EOP_DECIMAL_MULTIPLY:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            if (!((ins.result_type == TQEX_TCR_I32 && ins.aux_u8 <= 9u) ||
                  (ins.result_type == TQEX_TCR_I64 && ins.aux_u8 <= 18u))) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_DECIMAL128_ADD:
        case TQEX_EOP_DECIMAL128_SUB:
        case TQEX_EOP_DECIMAL128_MUL:
            return TQEX_EXPR_ERR_UNSUPPORTED;
        case TQEX_EOP_NEG:
        case TQEX_EOP_ABS:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type) ||
                (ins.opcode == TQEX_EOP_NEG && tqex_expr::IsUnsignedIntDType(ins.result_type))) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_EQUAL:
        case TQEX_EOP_NOT_EQUAL:
        case TQEX_EOP_LESS_THAN:
        case TQEX_EOP_LESS_THAN_OR_EQUAL:
        case TQEX_EOP_GREATER_THAN:
        case TQEX_EOP_GREATER_THAN_OR_EQUAL:
        case TQEX_EOP_IS_DISTINCT_FROM:
        case TQEX_EOP_IS_NOT_DISTINCT_FROM:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                ins.result_type != TQEX_TCR_BOOL ||
                reg_dtype[ins.src0_reg] != reg_dtype[ins.src1_reg]) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_AND:
        case TQEX_EOP_OR:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                ins.result_type != TQEX_TCR_BOOL || reg_dtype[ins.src0_reg] != TQEX_TCR_BOOL ||
                reg_dtype[ins.src1_reg] != TQEX_TCR_BOOL) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TQEX_TCR_BOOL;
            meta.src1_dtype[pc] = TQEX_TCR_BOOL;
            break;
        case TQEX_EOP_NOT:
            if (!has_reg(ins.src0_reg) || ins.result_type != TQEX_TCR_BOOL ||
                reg_dtype[ins.src0_reg] != TQEX_TCR_BOOL) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TQEX_TCR_BOOL;
            break;
        case TQEX_EOP_IS_NULL:
        case TQEX_EOP_IS_NOT_NULL:
            if (!has_reg(ins.src0_reg) || ins.result_type != TQEX_TCR_BOOL) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_CAST: {
            if (!has_reg(ins.src0_reg)) return TQEX_EXPR_ERR_INVALID_ARG;
            const uint8_t sdt = reg_dtype[ins.src0_reg];
            if (sdt == TQEX_TCR_VARCHAR || ins.result_type == TQEX_TCR_VARCHAR ||
                sdt == TQEX_TCR_I128) {
                return TQEX_EXPR_ERR_UNSUPPORTED;
            }
            meta.src0_dtype[pc] = sdt;
            break;
        }
        case TQEX_EOP_CASE_WHEN:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) || !has_reg(ins.src2_reg) ||
                reg_dtype[ins.src0_reg] != TQEX_TCR_BOOL ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                reg_dtype[ins.src2_reg] != ins.result_type) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TQEX_TCR_BOOL;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TQEX_EOP_COALESCE:
        case TQEX_EOP_NULLIF:
        case TQEX_EOP_GREATEST:
        case TQEX_EOP_LEAST:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = ins.result_type;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TQEX_EOP_DATE_TRUNC_SECOND:
        case TQEX_EOP_DATE_TRUNC_MINUTE:
        case TQEX_EOP_DATE_TRUNC_HOUR:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TQEX_TCR_I32 &&
                 reg_dtype[ins.src0_reg] != TQEX_TCR_I64) ||
                ins.result_type != TQEX_TCR_I64) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_DATE_TRUNC_DAY:
        case TQEX_EOP_DATE_TRUNC_WEEK:
        case TQEX_EOP_DATE_TRUNC_MONTH:
        case TQEX_EOP_DATE_TRUNC_QUARTER:
        case TQEX_EOP_DATE_TRUNC_YEAR:
        case TQEX_EOP_TIMESTAMP_TO_DATE:
        case TQEX_EOP_EXTRACT_YEAR:
        case TQEX_EOP_EXTRACT_MINUTE:
        case TQEX_EOP_EXTRACT_SECOND:
        case TQEX_EOP_EXTRACT_HOUR:
        case TQEX_EOP_EXTRACT_DAY:
        case TQEX_EOP_EXTRACT_MONTH:
        case TQEX_EOP_EXTRACT_QUARTER:
        case TQEX_EOP_EXTRACT_DOW:
        case TQEX_EOP_EXTRACT_DOY:
        case TQEX_EOP_EXTRACT_WEEK:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TQEX_TCR_I32 &&
                 reg_dtype[ins.src0_reg] != TQEX_TCR_I64) ||
                (ins.result_type != TQEX_TCR_I32 && ins.result_type != TQEX_TCR_I64)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_EXTRACT_EPOCH:
            if (!has_reg(ins.src0_reg) ||
                (reg_dtype[ins.src0_reg] != TQEX_TCR_I32 &&
                 reg_dtype[ins.src0_reg] != TQEX_TCR_I64) ||
                (ins.result_type != TQEX_TCR_F64 && ins.result_type != TQEX_TCR_F32)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_STRING_PRED_REF:
            if (ins.result_type != TQEX_TCR_BOOL || !d_string_preds_or_null ||
                ins.src0_reg >= num_string_preds) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.uses_string_preds = 1u;
            break;
        case TQEX_EOP_STRING_SLICE_LIT:
            if (ins.result_type != TQEX_TCR_VARCHAR ||
                ((ins.flags & tqex_expr::kInstrFlagConstNull) == 0u &&
                 ins.src0_reg >= prog->num_string_lits)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.uses_varchar = 1u;
            break;
        case TQEX_EOP_STRING_SUBSTR: {
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != TQEX_TCR_VARCHAR ||
                ins.result_type != TQEX_TCR_VARCHAR) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = TQEX_TCR_VARCHAR;
            meta.uses_varchar = 1u;
            const bool reg_start =
                (ins.imm_i64 == 0LL) && (ins.src1_reg != tqex_expr::kExprUnusedReg) &&
                has_reg(ins.src1_reg) && tqex_expr::IsIntegerDType(reg_dtype[ins.src1_reg]) &&
                (ins.imm_u64 == 0ULL || ins.src2_reg == tqex_expr::kExprUnusedReg);
            const bool reg_len =
                reg_start && (ins.imm_u64 == 0ULL) &&
                (ins.src2_reg != tqex_expr::kExprUnusedReg) && has_reg(ins.src2_reg) &&
                tqex_expr::IsIntegerDType(reg_dtype[ins.src2_reg]);
            meta.substr_mode[pc] =
                static_cast<uint8_t>((reg_start ? tqex_expr::kSubstrModeRegStart : 0u) |
                                     (reg_len ? tqex_expr::kSubstrModeRegLen : 0u));
            break;
        }
        case TQEX_EOP_FLOOR:
        case TQEX_EOP_CEIL:
        case TQEX_EOP_TRUNC:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_ROUND:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsNumeric64DType(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            if (ins.src1_reg != tqex_expr::kExprUnusedReg) {
                if (!has_reg(ins.src1_reg) || !tqex_expr::IsIntegerDType(reg_dtype[ins.src1_reg])) {
                    return TQEX_EXPR_ERR_INVALID_ARG;
                }
                meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            }
            break;
        case TQEX_EOP_SIGN:
            if (!has_reg(ins.src0_reg) || !tqex_expr::IsNumeric64DType(reg_dtype[ins.src0_reg]) ||
                (ins.result_type != TQEX_TCR_I8 && ins.result_type != TQEX_TCR_I32 &&
                 ins.result_type != TQEX_TCR_I64)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_SQRT:
        case TQEX_EOP_LN:
        case TQEX_EOP_LOG10:
        case TQEX_EOP_EXP:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsFloatDType(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            break;
        case TQEX_EOP_POW:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                !tqex_expr::IsFloatDType(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = reg_dtype[ins.src0_reg];
            meta.src1_dtype[pc] = reg_dtype[ins.src1_reg];
            break;
        case TQEX_EOP_BIT_AND:
        case TQEX_EOP_BIT_OR:
        case TQEX_EOP_BIT_XOR:
        case TQEX_EOP_BIT_SHL:
        case TQEX_EOP_BIT_SHR:
            if (!has_reg(ins.src0_reg) || !has_reg(ins.src1_reg) ||
                reg_dtype[ins.src0_reg] != ins.result_type ||
                reg_dtype[ins.src1_reg] != ins.result_type ||
                !tqex_expr::IsIntegerDType(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = ins.result_type;
            meta.src1_dtype[pc] = ins.result_type;
            break;
        case TQEX_EOP_BIT_NOT:
            if (!has_reg(ins.src0_reg) || reg_dtype[ins.src0_reg] != ins.result_type ||
                !tqex_expr::IsIntegerDType(ins.result_type)) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
            meta.src0_dtype[pc] = ins.result_type;
            break;
        default:
            return TQEX_EXPR_ERR_UNSUPPORTED;
        }

        reg_dtype[ins.dst_reg] = ins.result_type;
        reg_def[ins.dst_reg] = 1u;
    }

    if (reg_def[prog->output_reg] == 0u || reg_dtype[prog->output_reg] != prog->output_dtype) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    meta.produces_varchar = (prog->output_dtype == TQEX_TCR_VARCHAR) ? 1u : 0u;
    if (meta.produces_varchar != 0u) meta.uses_varchar = 1u;
    if (out_row_count > 0ULL) {
        if (meta.produces_varchar != 0u && !dst_out->offsets) return TQEX_EXPR_ERR_INVALID_ARG;
        if (meta.produces_varchar == 0u && !dst_out->data) return TQEX_EXPR_ERR_INVALID_ARG;
    }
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
    const int32_t val_rc = tqex_expr_vm::ValidateAndAnalyzeVmProgram(
        program, inputs, num_inputs, d_string_preds_or_null, num_string_preds, dst_out, meta,
        row_count);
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
