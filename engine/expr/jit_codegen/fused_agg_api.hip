// SPDX-License-Identifier: Apache-2.0
// GPU runtime orchestration, direct compressed-column resolution, and AOT finalization kernels
// for Whole-Stage E5 Fused Aggregation JIT (Mode A0 ungrouped & Mode B1/B2/B3 grouped).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "fused_agg_jit.hpp"
#include "rtc_loader.hpp"

#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_compressed_reader.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "storage/column_store_internal.hpp"
#include "tenzza_primitives_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenzza::jit {
namespace {

// Exact layout assertions matching kDevCompBase::FixedCompSegDesc in fused_agg_jit.cpp.
using StoreSegDesc = tenzza::storage::internal::FixedCompSegDesc;
static_assert(sizeof(StoreSegDesc) == 88u, "FixedCompSegDesc size mismatch with JIT struct");
static_assert(offsetof(StoreSegDesc, row_start) == 0u, "FixedCompSegDesc::row_start offset");
static_assert(offsetof(StoreSegDesc, row_count) == 8u, "FixedCompSegDesc::row_count offset");
static_assert(offsetof(StoreSegDesc, encoding) == 12u, "FixedCompSegDesc::encoding offset");
static_assert(offsetof(StoreSegDesc, src_width) == 16u, "FixedCompSegDesc::src_width offset");
static_assert(offsetof(StoreSegDesc, is_signed) == 17u, "FixedCompSegDesc::is_signed offset");
static_assert(offsetof(StoreSegDesc, seg_has_null) == 18u, "FixedCompSegDesc::seg_has_null offset");
static_assert(offsetof(StoreSegDesc, valid_kind) == 19u, "FixedCompSegDesc::valid_kind offset");
static_assert(offsetof(StoreSegDesc, const_val) == 24u, "FixedCompSegDesc::const_val offset");
static_assert(offsetof(StoreSegDesc, payload_off) == 48u, "FixedCompSegDesc::payload_off offset");
static_assert(offsetof(StoreSegDesc, aux_off) == 60u, "FixedCompSegDesc::aux_off offset");
static_assert(offsetof(StoreSegDesc, entry_count) == 64u, "FixedCompSegDesc::entry_count offset");
static_assert(offsetof(StoreSegDesc, rle_prefix_off) == 68u, "FixedCompSegDesc::rle_prefix_off offset");
static_assert(offsetof(StoreSegDesc, valid_off) == 72u, "FixedCompSegDesc::valid_off offset");

constexpr uint32_t kEmptyRow = 0xFFFFFFFFu;
constexpr uint64_t kEmptyKey64 = 0xFFFFFFFFFFFFFFFFULL;
constexpr size_t kAlign = 256u;

inline size_t AlignUp(size_t n, size_t a = kAlign) { return (n + a - 1u) & ~(a - 1u); }

inline bool HipFail(hipError_t e) {
    if (e == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint64_t NextPow2(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v;
    v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u; v |= v >> 32u;
    return v + 1ULL;
}

inline uint32_t GridFor(uint64_t n, uint32_t max_blocks = 65535u) {
    if (n == 0ULL) return 1u;
    const uint64_t b = (n + kFusedBlockThreads - 1ULL) / kFusedBlockThreads;
    return static_cast<uint32_t>(b > max_blocks ? max_blocks : b);
}

inline bool IsFixedScalar(int32_t dt) { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL; }

inline bool Is32BitOrLess(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_F32;
}

// ---------------------------------------------------------------------------
// Immortal Event Fence Pool & RAII Device Guards
// ---------------------------------------------------------------------------

struct FusedFenceEventPool {
    std::mutex mu;
    std::unordered_map<int, std::vector<hipEvent_t>> free_events;

    hipEvent_t Acquire(int dev) {
        {
            std::lock_guard<std::mutex> lk(mu);
            auto &v = free_events[dev];
            if (!v.empty()) {
                hipEvent_t ev = v.back();
                v.pop_back();
                return ev;
            }
        }
        hipEvent_t ev = nullptr;
        if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return nullptr;
        return ev;
    }

    void Release(int dev, hipEvent_t ev) {
        if (!ev) return;
        std::lock_guard<std::mutex> lk(mu);
        auto &v = free_events[dev];
        if (v.size() < 32u) v.push_back(ev);
        else (void)hipEventDestroy(ev);
    }
};

FusedFenceEventPool &FencePool() {
    static FusedFenceEventPool *const pool = new FusedFenceEventPool();
    return *pool;
}

struct StreamFenceGuard {
    int dev = -1;
    hipEvent_t ev_def = nullptr;
    hipEvent_t ev_caller = nullptr;

    bool Wait(hipStream_t stream, hipStream_t caller_stream, int device_id) {
        dev = device_id;
        ev_def = FencePool().Acquire(dev);
        if (!ev_def || HipFail(hipEventRecord(ev_def, nullptr)) ||
            HipFail(hipStreamWaitEvent(stream, ev_def, 0u))) {
            return false;
        }
        if (caller_stream != nullptr && caller_stream != stream) {
            ev_caller = FencePool().Acquire(dev);
            if (!ev_caller || HipFail(hipEventRecord(ev_caller, caller_stream)) ||
                HipFail(hipStreamWaitEvent(stream, ev_caller, 0u))) {
                return false;
            }
        }
        return true;
    }

    ~StreamFenceGuard() {
        if (ev_caller) FencePool().Release(dev, ev_caller);
        if (ev_def) FencePool().Release(dev, ev_def);
    }
};

struct DeviceRestoreGuard {
    int prev = -1;
    bool restore = false;
    ~DeviceRestoreGuard() {
        if (restore) (void)hipSetDevice(prev);
    }
};

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool active = false;
    void Arm(hipStream_t s) { stream = s; active = true; }
    void Disarm() { active = false; }
    ~StreamSyncGuard() {
        if (active && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

struct FusedDeviceBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    int32_t dev = 0;

    FusedDeviceBuf() = default;
    FusedDeviceBuf(const FusedDeviceBuf &) = delete;
    FusedDeviceBuf &operator=(const FusedDeviceBuf &) = delete;
    ~FusedDeviceBuf() { Reset(); }

    bool Alloc(size_t nbytes, int32_t device_id) {
        Reset();
        const size_t req = (nbytes == 0u) ? kAlign : AlignUp(nbytes);
        void *p = nullptr;
        if (tenzza_device_alloc(static_cast<uint64_t>(req), &p, device_id) != TENZZA_PRIM_OK || !p) {
            return false;
        }
        ptr = p;
        bytes = req;
        dev = device_id;
        return true;
    }

    void Reset() {
        if (ptr) {
            (void)tenzza_device_free(ptr, dev);
            ptr = nullptr;
        }
        bytes = 0u;
    }

    template <typename T>
    T *As() const { return static_cast<T *>(ptr); }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *b, size_t c) : base(b), cap(c), off(0u) {}

    template <typename T>
    T *Alloc(size_t count) {
        const size_t need = AlignUp(count * sizeof(T));
        if (need > cap - off) return nullptr;
        T *p = reinterpret_cast<T *>(base + off);
        off += need;
        return p;
    }
};

// ---------------------------------------------------------------------------
// AOT Finalization Descriptors & Portable Device Kernels (Wave32/Wave64 Safe)
// ---------------------------------------------------------------------------

struct FusedFinalAggDesc {
    uint8_t agg_op;
    uint8_t input_dtype;
    uint8_t dst_dtype;
    uint8_t is_int_avg;
    void *dst_data;
    uint64_t *dst_valid;
};

struct FusedFinalKeyDesc {
    uint8_t dtype;
    uint8_t pair_shift;
    uint8_t is_pair32;
    uint8_t _pad;
    void *dst_data;
    uint64_t *dst_valid;
};

struct FusedA0FinalPlan {
    FusedFinalAggDesc aggs[kFusedMaxUngroupedAggs];
    uint32_t num_aggs;
};

struct FusedBFinalPlan {
    FusedFinalKeyDesc keys[kFusedMaxGroupedKeys];
    FusedFinalAggDesc aggs[kFusedMaxGroupedAggs];
    FusedAggSoaDev soa;
    uint32_t num_keys;
    uint32_t num_aggs;
    uint8_t has_out_keys;
    uint8_t key_is_128;
    uint8_t _pad[2];
};

__device__ __forceinline__ double SignedI128ToDoubleDev(uint64_t lo, int64_t hi) {
    constexpr double kTwo64 = 18446744073709551616.0;
    if (hi < 0) {
        if (hi == INT64_MIN && lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        const uint64_t nlo = ~lo + 1ULL;
        const uint64_t carry = (nlo == 0ULL) ? 1ULL : 0ULL;
        const uint64_t nhi = static_cast<uint64_t>(~hi) + carry;
        return -(static_cast<double>(nhi) * kTwo64 + static_cast<double>(nlo));
    }
    return static_cast<double>(static_cast<uint64_t>(hi)) * kTwo64 + static_cast<double>(lo);
}

__device__ __forceinline__ void WriteU64IntDst(void *dst, uint8_t dt, uint64_t idx, uint64_t v) {
    switch (dt) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(v); break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(v); break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(v); break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(v); break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(v); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(v); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(v); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = v; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = (v != 0ULL) ? 1u : 0u; break;
    default: break;
    }
}

__device__ __forceinline__ void WriteF64Dst(void *dst, uint8_t dt, uint64_t idx, double v) {
    if (dt == TENZZA_DTYPE_F32) {
        static_cast<float *>(dst)[idx] = tenzza::runtime::semantics::CanonicalizeF32(static_cast<float>(v));
    } else if (dt == TENZZA_DTYPE_F64) {
        static_cast<double *>(dst)[idx] = tenzza::runtime::semantics::CanonicalizeF64(v);
    }
}

__device__ __forceinline__ void DecodeOrder64ToDst(void *dst, uint8_t dt, uint64_t idx, uint64_t key) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
        static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(static_cast<uint8_t>(key) ^ 0x80u);
        break;
    case TENZZA_DTYPE_I16:
        static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(static_cast<uint16_t>(key) ^ 0x8000u);
        break;
    case TENZZA_DTYPE_I32:
        static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(static_cast<uint32_t>(key) ^ 0x80000000u);
        break;
    case TENZZA_DTYPE_I64:
        static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(key ^ 0x8000000000000000ULL);
        break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(key); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(key); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(key); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = key; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = (key != 0ULL) ? 1u : 0u; break;
    case TENZZA_DTYPE_F32:
        static_cast<float *>(dst)[idx] =
            tenzza::runtime::prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(key));
        break;
    case TENZZA_DTYPE_F64:
        static_cast<double *>(dst)[idx] = tenzza::runtime::prim::CanonicalOrderKeyToDouble(key);
        break;
    default: break;
    }
}

__device__ __forceinline__ void PackValid256(uint8_t *s_valid, uint8_t vf, uint64_t block_row,
                                             uint64_t total, uint64_t *dst_valid,
                                             uint32_t *d_any_null) {
    const uint32_t tid = threadIdx.x;
    const uint64_t row = block_row + tid;
    if (row < total && vf == 0u && d_any_null != nullptr) atomicOr(d_any_null, 1u);
    if (dst_valid == nullptr) return;
    s_valid[tid] = (row < total) ? vf : 0u;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t widx = (block_row >> 6u) + tid;
        const uint64_t wrow = widx << 6u;
        if (wrow < total) {
            const uint32_t lim = static_cast<uint32_t>(
                (total - wrow < 64ULL) ? (total - wrow) : 64ULL);
            const uint32_t off = tid << 6u;
            uint64_t bits = 0ULL;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[off + b] != 0u) bits |= (1ULL << b);
            }
            dst_valid[widx] = bits;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint8_t FinalizeAggValueDev(
    const FusedFinalAggDesc &d, uint64_t u0, uint64_t u1, uint64_t u2, uint64_t cnt,
    double f64_sum, uint64_t dst_i, uint32_t *d_overflow) {
    switch (d.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
        WriteU64IntDst(d.dst_data, d.dst_dtype, dst_i, u0);
        return 1u;
    case TENZZA_AGG_OP_SUM_I128: {
        if (cnt > 0ULL) {
            const int64_t hi = static_cast<int64_t>(u1);
            if (u2 != ((hi < 0) ? ~0ULL : 0ULL)) atomicOr(d_overflow, 1u);
            if (d.dst_dtype == TENZZA_DTYPE_I128) {
                static_cast<TenzzaI128 *>(d.dst_data)[dst_i] = TenzzaI128{u0, hi};
            } else if (d.dst_dtype == TENZZA_DTYPE_I64) {
                if (hi != ((static_cast<int64_t>(u0) < 0) ? -1LL : 0LL)) atomicOr(d_overflow, 1u);
                static_cast<int64_t *>(d.dst_data)[dst_i] = static_cast<int64_t>(u0);
            } else if (d.dst_dtype == TENZZA_DTYPE_F64) {
                static_cast<double *>(d.dst_data)[dst_i] = SignedI128ToDoubleDev(u0, hi);
            }
            return 1u;
        }
        if (d.dst_dtype == TENZZA_DTYPE_I128) static_cast<TenzzaI128 *>(d.dst_data)[dst_i] = TenzzaI128{0ULL, 0LL};
        else if (d.dst_dtype == TENZZA_DTYPE_I64) static_cast<int64_t *>(d.dst_data)[dst_i] = 0LL;
        else if (d.dst_dtype == TENZZA_DTYPE_F64) static_cast<double *>(d.dst_data)[dst_i] = 0.0;
        return 0u;
    }
    case TENZZA_AGG_OP_SUM_F64:
        if (cnt > 0ULL) { WriteF64Dst(d.dst_data, d.dst_dtype, dst_i, f64_sum); return 1u; }
        WriteF64Dst(d.dst_data, d.dst_dtype, dst_i, 0.0);
        return 0u;
    case TENZZA_AGG_OP_AVG:
        if (cnt > 0ULL) {
            const double num = (d.is_int_avg != 0u)
                                   ? SignedI128ToDoubleDev(u0, static_cast<int64_t>(u1))
                                   : f64_sum;
            WriteF64Dst(d.dst_data, d.dst_dtype, dst_i, num / static_cast<double>(cnt));
            return 1u;
        }
        WriteF64Dst(d.dst_data, d.dst_dtype, dst_i, 0.0);
        return 0u;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        if (cnt > 0ULL) { DecodeOrder64ToDst(d.dst_data, d.dst_dtype, dst_i, u0); return 1u; }
        DecodeOrder64ToDst(d.dst_data, d.dst_dtype, dst_i, 0ULL);
        return 0u;
    default:
        return 0u;
    }
}

__device__ __forceinline__ void CombineA0PartialDev(uint8_t agg_op, uint8_t is_int_avg,
                                                    FusedA0Partial &dst, const FusedA0Partial &src) {
    if (agg_op == TENZZA_AGG_OP_COUNT_STAR || agg_op == TENZZA_AGG_OP_COUNT) {
        dst.u0 += src.u0;
        return;
    }
    if (src.u3 == 0ULL) return;
    if (agg_op == TENZZA_AGG_OP_SUM_I128 || (agg_op == TENZZA_AGG_OP_AVG && is_int_avg != 0u)) {
        const uint64_t nl = dst.u0 + src.u0;
        const uint64_t c0 = (nl < dst.u0) ? 1ULL : 0ULL;
        const uint64_t nh0 = dst.u1 + src.u1;
        const uint64_t c1a = (nh0 < dst.u1) ? 1ULL : 0ULL;
        const uint64_t nh = nh0 + c0;
        const uint64_t c1b = (nh < nh0) ? 1ULL : 0ULL;
        dst.u0 = nl;
        dst.u1 = nh;
        dst.u2 = dst.u2 + src.u2 + c1a + c1b;
        dst.u3 += src.u3;
    } else if (agg_op == TENZZA_AGG_OP_SUM_F64 || agg_op == TENZZA_AGG_OP_AVG) {
        if (dst.u3 == 0ULL) {
            dst.u0 = src.u0;
        } else {
            const double sum = tenzza::runtime::semantics::BitsToDouble(dst.u0) +
                               tenzza::runtime::semantics::BitsToDouble(src.u0);
            dst.u0 = tenzza::runtime::semantics::DoubleToBits(sum);
        }
        dst.u3 += src.u3;
    } else {
        const bool is_min = (agg_op == TENZZA_AGG_OP_MIN);
        if (dst.u3 == 0ULL || (is_min ? (src.u0 < dst.u0) : (src.u0 > dst.u0))) {
            dst.u0 = src.u0;
        }
        dst.u3 += src.u3;
    }
}

__global__ void FusedA0FinalizeKernel(const FusedA0FinalPlan *__restrict__ d_fplan,
                                      const FusedA0Partial *__restrict__ d_partials,
                                      uint32_t num_blocks, uint32_t *__restrict__ d_any_null,
                                      uint32_t *__restrict__ d_overflow) {
    __shared__ FusedA0Partial s_red[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t num_aggs = d_fplan->num_aggs;
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        const FusedFinalAggDesc desc = d_fplan->aggs[a];
        FusedA0Partial acc{0ULL, 0ULL, 0ULL, 0ULL};
        for (uint32_t b = tid; b < num_blocks; b += kFusedBlockThreads) {
            CombineA0PartialDev(desc.agg_op, desc.is_int_avg, acc,
                                d_partials[static_cast<size_t>(a) * num_blocks + b]);
        }
        s_red[tid] = acc;
        __syncthreads();
        for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) CombineA0PartialDev(desc.agg_op, desc.is_int_avg, s_red[tid], s_red[tid + s]);
            __syncthreads();
        }
        if (tid == 0u) {
            const FusedA0Partial tot = s_red[0];
            const double fsum = tenzza::runtime::semantics::BitsToDouble(tot.u0);
            const uint8_t vf = FinalizeAggValueDev(desc, tot.u0, tot.u1, tot.u2, tot.u3, fsum,
                                                   0ULL, d_overflow);
            if (desc.dst_valid != nullptr) desc.dst_valid[0] = (vf != 0u) ? 1ULL : 0ULL;
            d_any_null[a] = (vf == 0u) ? 1u : 0u;
        }
        __syncthreads();
    }
}

__global__ void FusedBCountOccupiedKernel(const uint64_t *__restrict__ d_ht_k0,
                                          const uint32_t *__restrict__ d_ht_rep, uint64_t ht_cap,
                                          uint32_t extra_slots, uint8_t key_is_128,
                                          uint32_t *__restrict__ d_count) {
    __shared__ uint32_t s_cnt[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t total = ht_cap + static_cast<uint64_t>(extra_slots);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local = 0u;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < total; sl += stride) {
        const bool occ = (key_is_128 != 0u)
                             ? (d_ht_k0[sl] != kEmptyKey64)
                             : ((sl < ht_cap) ? (d_ht_k0[sl] != kEmptyKey64)
                                              : (d_ht_rep[sl] != kEmptyRow));
        if (occ) ++local;
    }
    s_cnt[tid] = local;
    __syncthreads();
    for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_count, s_cnt[0]);
}

__global__ void FusedBCompactSlotsKernel(const uint64_t *__restrict__ d_ht_k0,
                                         const uint32_t *__restrict__ d_ht_rep, uint64_t ht_cap,
                                         uint32_t extra_slots, uint8_t key_is_128,
                                         uint32_t *__restrict__ d_occ_slots,
                                         uint32_t *__restrict__ d_cursor) {
    const uint64_t total = ht_cap + static_cast<uint64_t>(extra_slots);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < total;
         sl += stride) {
        const bool occ = (key_is_128 != 0u)
                             ? (d_ht_k0[sl] != kEmptyKey64)
                             : ((sl < ht_cap) ? (d_ht_k0[sl] != kEmptyKey64)
                                              : (d_ht_rep[sl] != kEmptyRow));
        if (!occ) continue;
        const uint32_t dst = atomicAdd(d_cursor, 1u);
        d_occ_slots[dst] = static_cast<uint32_t>(sl);
    }
}

__global__ void FusedBFinalizeFromSlotsKernel(
    const FusedBFinalPlan *__restrict__ d_fplan, const uint32_t *__restrict__ d_occ_slots,
    const uint64_t *__restrict__ d_ht_k0, const uint64_t *__restrict__ d_ht_k1,
    const uint64_t *__restrict__ d_ht_k2, const uint32_t *__restrict__ d_ht_rep,
    uint64_t ht_cap, uint64_t out_groups, uint32_t *__restrict__ d_rep_out,
    uint32_t *__restrict__ d_key_null, uint32_t *__restrict__ d_agg_null,
    uint32_t *__restrict__ d_overflow) {
    __shared__ uint8_t s_valid[kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t num_keys = d_fplan->num_keys;
    const uint32_t num_aggs = d_fplan->num_aggs;
    const bool has_keys = (d_fplan->has_out_keys != 0u);
    const bool is_128 = (d_fplan->key_is_128 != 0u);
    const uint64_t bstride = static_cast<uint64_t>(gridDim.x) * kFusedBlockThreads;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kFusedBlockThreads;
         block_row < out_groups; block_row += bstride) {
        const uint64_t i = block_row + tid;
        const bool active = (i < out_groups);
        const uint32_t sl = active ? d_occ_slots[i] : 0u;

        if (active && d_rep_out != nullptr) {
            d_rep_out[i] = is_128 ? static_cast<uint32_t>(d_ht_k0[sl] & 0xFFFFFFFFULL) : d_ht_rep[sl];
        }

        if (has_keys) {
            for (uint32_t k = 0u; k < num_keys; ++k) {
                const FusedFinalKeyDesc kd = d_fplan->keys[k];
                uint8_t vf = 0u;
                if (active) {
                    if (!is_128) {
                        if (kd.is_pair32 == 0u && static_cast<uint64_t>(sl) == ht_cap + 1ULL) {
                            DecodeOrder64ToDst(kd.dst_data, kd.dtype, i, 0ULL);
                            vf = 0u;
                        } else {
                            const uint64_t raw_k = (static_cast<uint64_t>(sl) == ht_cap)
                                                       ? kEmptyKey64
                                                       : d_ht_k0[sl];
                            const uint64_t kv = (kd.is_pair32 != 0u)
                                                    ? ((raw_k >> kd.pair_shift) & 0xFFFFFFFFULL)
                                                    : raw_k;
                            DecodeOrder64ToDst(kd.dst_data, kd.dtype, i, kv);
                            vf = 1u;
                        }
                    } else {
                        const uint64_t ent = d_ht_k0[sl];
                        const uint32_t nmask = static_cast<uint32_t>((ent >> 33u) & 3ULL);
                        if (((nmask >> k) & 1u) != 0u) {
                            DecodeOrder64ToDst(kd.dst_data, kd.dtype, i, 0ULL);
                            vf = 0u;
                        } else {
                            const uint64_t kv = (k == 0u) ? d_ht_k1[sl] : d_ht_k2[sl];
                            DecodeOrder64ToDst(kd.dst_data, kd.dtype, i, kv);
                            vf = 1u;
                        }
                    }
                }
                PackValid256(s_valid, vf, block_row, out_groups, kd.dst_valid, &d_key_null[k]);
            }
        }

        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const FusedFinalAggDesc ad = d_fplan->aggs[a];
            const FusedAggSoaSlotPtrs &sp = d_fplan->soa.ptrs[a];
            uint8_t vf = 0u;
            if (active) {
                uint64_t u0 = 0ULL, u1 = 0ULL, u2 = 0ULL, cnt = 0ULL;
                double fsum = 0.0;
                if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR || ad.agg_op == TENZZA_AGG_OP_COUNT) {
                    u0 = sp.u64_a[sl];
                } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                           (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
                    u0 = sp.u64_a[sl];
                    u1 = sp.u64_b[sl];
                    u2 = sp.u64_c[sl];
                    cnt = sp.u64_d[sl];
                } else if (ad.agg_op == TENZZA_AGG_OP_SUM_F64 || ad.agg_op == TENZZA_AGG_OP_AVG) {
                    fsum = sp.f64_a[sl];
                    cnt = sp.u64_b[sl];
                } else {
                    u0 = sp.u64_a[sl];
                    cnt = sp.u64_b[sl];
                }
                vf = FinalizeAggValueDev(ad, u0, u1, u2, cnt, fsum, i, d_overflow);
            }
            PackValid256(s_valid, vf, block_row, out_groups, ad.dst_valid, &d_agg_null[a]);
        }
    }
}

// ---------------------------------------------------------------------------
// Single-CTA 0.05ms 4096-Row Strided Key NDV Sampler (FLAT & FIXED_COMP_REF)
// ---------------------------------------------------------------------------

struct FusedSampleKeyArg {
    FusedColStorageKind storage_kind;
    uint8_t dtype;
    uint8_t has_nulls;
    uint8_t fixed_width;
    FusedFlatColArg flat;
    FusedCompColArg comp;
};

struct FusedSamplePlan {
    uint32_t num_keys;
    uint32_t _pad;
    FusedSampleKeyArg keys[kFusedMaxGroupedKeys];
};

__device__ __forceinline__ uint64_t SampleSplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t SampleReadFlatVal(const FusedSampleKeyArg &ka, uint64_t row) {
    if (ka.fixed_width != 0u && ka.dtype != TENZZA_DTYPE_F32 && ka.dtype != TENZZA_DTYPE_F64) {
        int64_t sv = 0LL;
        if (ka.fixed_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(ka.flat.data)[row]);
        else if (ka.fixed_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(ka.flat.data)[row]);
        else if (ka.fixed_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(ka.flat.data)[row]);
        else sv = static_cast<const int64_t *>(ka.flat.data)[row];
        return (ka.dtype == TENZZA_DTYPE_BOOL) ? ((sv != 0LL) ? 1ULL : 0ULL) : static_cast<uint64_t>(sv);
    }
    switch (ka.dtype) {
    case TENZZA_DTYPE_I8:   return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_I16:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_I32:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_I64:  return static_cast<uint64_t>(static_cast<const int64_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(static_cast<const uint8_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(static_cast<const uint16_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(static_cast<const uint32_t *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<const uint64_t *>(ka.flat.data)[row];
    case TENZZA_DTYPE_F32:  return static_cast<uint64_t>(tenzza::runtime::prim::FloatToCanonicalOrderKey(static_cast<const float *>(ka.flat.data)[row]));
    case TENZZA_DTYPE_F64:  return tenzza::runtime::prim::DoubleToCanonicalOrderKey(static_cast<const double *>(ka.flat.data)[row]);
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(ka.flat.data)[row] != 0u) ? 1ULL : 0ULL;
    default: return 0ULL;
    }
}

__device__ __forceinline__ bool SampleReadKeyDev(const FusedSampleKeyArg &ka, uint64_t row,
                                                 uint64_t &val_out, bool &ok_out) {
    if (ka.storage_kind == FusedColStorageKind::CompressedFixed) {
        const auto *segs = reinterpret_cast<const StoreSegDesc *>(ka.comp.d_segs);
        if (ka.comp.num_segs == 0u || segs == nullptr) return false;
        const StoreSegDesc seg = segs[tenzza::expr::CompFindSegForRow(segs, ka.comp.num_segs, row)];
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            ok_out = false;
            val_out = 0ULL;
            return true;
        }
        const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
        if (!tenzza::expr::CompSegRowValid(seg, ka.comp.d_valid, lr)) {
            ok_out = false;
            val_out = 0ULL;
            return true;
        }
        ok_out = true;
        const uint8_t w = seg.src_width;
        const uint8_t sgn = seg.is_signed;
        uint64_t raw = 0ULL;
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            raw = static_cast<uint64_t>(seg.const_val);
        } else if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            raw = tenzza::expr::CompExtendRaw(
                tenzza::expr::CompReadRawU(ka.comp.d_payload + seg.payload_off + static_cast<uint64_t>(lr) * w, w),
                w, sgn);
        } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            if (!ka.comp.d_rle_prefix || seg.entry_count == 0u) return false;
            const uint32_t rk = tenzza::expr::CompFindRleRun(
                ka.comp.d_rle_prefix + seg.rle_prefix_off, seg.entry_count, lr);
            const uint8_t *vals = ka.comp.d_payload + seg.payload_off + 8u;
            raw = tenzza::expr::CompExtendRaw(
                tenzza::expr::CompReadRawU(vals + static_cast<uint64_t>(rk) * w, w), w, sgn);
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            const uint8_t *sb = ka.comp.d_payload + seg.payload_off;
            const uint32_t g = lr / tenzza::expr::kCompBpGroupSize;
            const uint32_t gi = lr - g * tenzza::expr::kCompBpGroupSize;
            const uint32_t e = tenzza::expr::CompReadU32(sb + (seg.aux_off - (g + 1u) * 4u));
            const uint8_t mode = static_cast<uint8_t>(e >> 24u);
            const uint32_t off = e & 0x00FFFFFFu;
            const uint8_t *gp = sb + off;
            if (mode == 2u) {
                raw = tenzza::expr::CompExtendRaw(tenzza::expr::CompReadRawU(gp, w), w, sgn);
            } else if (mode == 3u) {
                raw = tenzza::expr::CompExtendRaw(
                    tenzza::expr::CompReadRawU(gp + w, w) * static_cast<uint64_t>(gi) +
                        tenzza::expr::CompReadRawU(gp, w),
                    w, sgn);
            } else if (mode == 5u) {
                uint32_t bw = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gp + w, w));
                if (bw > static_cast<uint32_t>(w) * 8u) bw = static_cast<uint32_t>(w) * 8u;
                raw = tenzza::expr::CompExtendRaw(
                    tenzza::expr::CompExtractBpU64(sb + off + 2u * w, gi, bw) +
                        tenzza::expr::CompReadRawU(gp, w),
                    w, sgn);
            } else if (mode == 4u) {
                const uint64_t f = tenzza::expr::CompReadRawU(gp, w);
                const uint64_t d = tenzza::expr::CompReadRawU(gp + 2u * w, w);
                uint32_t bw = static_cast<uint32_t>(tenzza::expr::CompReadRawU(gp + w, w));
                if (bw > static_cast<uint32_t>(w) * 8u) bw = static_cast<uint32_t>(w) * 8u;
                const uint8_t *pk = sb + off + 3u * w;
                uint64_t acc = d;
                for (uint32_t k = 0u; k <= gi; ++k) {
                    acc += f + tenzza::expr::CompExtractBpU64(pk, k, bw);
                }
                raw = tenzza::expr::CompExtendRaw(acc, w, sgn);
            } else {
                return false;
            }
        } else {
            return false;
        }
        val_out = (ka.dtype == TENZZA_DTYPE_BOOL) ? ((raw != 0ULL) ? 1ULL : 0ULL) : raw;
        return true;
    }

    ok_out = true;
    if (ka.has_nulls != 0u && ka.flat.valid != nullptr) {
        if (ka.storage_kind == FusedColStorageKind::FlatByteValid) {
            ok_out = (static_cast<const uint8_t *>(ka.flat.valid)[row] != 0u);
        } else {
            const uint64_t wv = static_cast<const uint64_t *>(ka.flat.valid)[row >> 6u];
            ok_out = (((wv >> (row & 63u)) & 1ULL) != 0ULL);
        }
    }
    val_out = ok_out ? SampleReadFlatVal(ka, row) : 0ULL;
    return true;
}

__global__ void FusedSampleKeysNdvKernel(const FusedSamplePlan *__restrict__ d_plan,
                                         const uint64_t *__restrict__ d_global_filter,
                                         uint64_t num_rows, uint32_t *__restrict__ d_out) {
    // 8192-slot 32-bit SMEM table (32 KiB): bits[31:2]=30-bit non-zero tag, bits[1:0]=sat count (1..3).
    __shared__ uint32_t s_ht[8192u];
    __shared__ uint32_t s_red[4u][kFusedBlockThreads];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 8192u; i += kFusedBlockThreads) s_ht[i] = 0u;
    __syncthreads();

    const uint32_t nkeys = d_plan->num_keys;
    const FusedSampleKeyArg k0_arg = d_plan->keys[0];
    const FusedSampleKeyArg k1_arg = (nkeys > 1u) ? d_plan->keys[1] : FusedSampleKeyArg{};
    const uint64_t target = (num_rows < 4096ULL) ? num_rows : 4096ULL;
    const uint64_t step = (target > 1ULL && num_rows > target) ? ((num_rows - 1ULL) / (target - 1ULL)) : 1ULL;

    uint32_t local_valid = 0u;
    uint32_t local_ovf = 0u;
    uint32_t local_fb = 0u;

    for (uint64_t i = tid; i < target; i += kFusedBlockThreads) {
        uint64_t row = i * step;
        if (row >= num_rows) row = num_rows - 1ULL;
        if (d_global_filter != nullptr) {
            const uint64_t w = d_global_filter[row >> 6u];
            if (((w >> (row & 63u)) & 1ULL) == 0ULL) {
                if (w == 0ULL) continue;
                const uint64_t alt = (row & ~63ULL) + static_cast<uint64_t>(__ffsll(static_cast<long long>(w)) - 1);
                if (alt >= num_rows) continue;
                row = alt;
            }
        }
        uint64_t v0 = 0ULL, v1 = 0ULL;
        bool ok0 = true, ok1 = true;
        if (!SampleReadKeyDev(k0_arg, row, v0, ok0)) { local_fb = 1u; break; }
        if (nkeys > 1u && !SampleReadKeyDev(k1_arg, row, v1, ok1)) { local_fb = 1u; break; }

        ++local_valid;
        uint64_t h = 0x243F6A8885A308D3ULL ^ (ok0 ? 0ULL : 1ULL) ^ (ok1 ? 0ULL : 2ULL);
        h = SampleSplitMix64(h ^ (ok0 ? v0 : 0ULL));
        if (nkeys > 1u) h = SampleSplitMix64(h ^ (ok1 ? v1 : 0x9E3779B97F4A7C15ULL));

        const uint32_t tag = (static_cast<uint32_t>(h >> 34u) | 1u) << 2u;
        uint32_t sl = static_cast<uint32_t>(h) & 8191u;
        bool placed = false;
        for (uint32_t st = 0u; st < 64u; ++st) {
            uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_ht[sl]);
            if (cur == 0u) {
                const uint32_t prev = atomicCAS(&s_ht[sl], 0u, tag | 1u);
                if (prev == 0u) { placed = true; break; }
                cur = prev;
            }
            if ((cur & ~3u) == tag) {
                while ((cur & 3u) < 3u) {
                    const uint32_t prev = atomicCAS(&s_ht[sl], cur, tag | ((cur & 3u) + 1u));
                    if (prev == cur) break;
                    cur = prev;
                }
                placed = true;
                break;
            }
            sl = (sl + 1u) & 8191u;
        }
        if (!placed) local_ovf = 1u;
    }
    __syncthreads();

    uint32_t dist = 0u, f1 = 0u, f2 = 0u;
    for (uint32_t i = tid; i < 8192u; i += kFusedBlockThreads) {
        const uint32_t c = s_ht[i] & 3u;
        if (c != 0u) {
            ++dist;
            if (c == 1u) ++f1;
            else if (c == 2u) ++f2;
        }
    }
    s_red[0][tid] = local_valid;
    s_red[1][tid] = dist;
    s_red[2][tid] = f1;
    s_red[3][tid] = f2;
    if (local_ovf != 0u) atomicOr(&d_out[4], 1u);
    if (local_fb != 0u) atomicOr(&d_out[5], 1u);
    __syncthreads();
    for (uint32_t s = kFusedBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_red[0][tid] += s_red[0][tid + s];
            s_red[1][tid] += s_red[1][tid + s];
            s_red[2][tid] += s_red[2][tid + s];
            s_red[3][tid] += s_red[3][tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_out[0] = s_red[0][0];
        d_out[1] = s_red[1][0];
        d_out[2] = s_red[2][0];
        d_out[3] = s_red[3][0];
    }
}

struct SampleNdvOutcome {
    bool ok = false;
    bool high_card = false;
    uint64_t est_ndv = 0ULL;
};

SampleNdvOutcome SamplePlainKeysNdv(const FusedAggStructuralIR &ir, const FusedKernelCols &h_kcols,
                                    const uint64_t *d_global_filter, uint64_t rows,
                                    hipStream_t caller_stream, int32_t device_id) {
    SampleNdvOutcome out{};
    FusedSamplePlan h_plan{};
    h_plan.num_keys = ir.num_keys;
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        const uint8_t ucol = ir.keys[k].unified_col_idx;
        if (ucol >= ir.cols.size()) return out;
        const FusedColDesc &cd = ir.cols[ucol];
        auto &ka = h_plan.keys[k];
        ka.storage_kind = cd.storage_kind;
        ka.dtype = cd.dtype;
        ka.has_nulls = cd.has_nulls;
        ka.fixed_width = cd.fixed_width;
        if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
            ka.comp = h_kcols.comp[cd.comp_slot];
        } else {
            ka.flat = h_kcols.flat[ucol];
        }
    }

    const size_t stage_bytes = AlignUp(sizeof(FusedSamplePlan)) + kAlign;
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
    if (!lease || !lease.Ensure(stage_bytes, 4096u, device_id)) return out;
    hipStream_t stream = lease.stream();
    StreamFenceGuard fence;
    if (!fence.Wait(stream, caller_stream, device_id)) return out;

    BumpAlloc ba(lease.d_base(), lease.d_cap());
    auto *d_plan = ba.Alloc<FusedSamplePlan>(1u);
    auto *d_out = ba.Alloc<uint32_t>(6u);
    if (!d_plan || !d_out) return out;

    uint8_t *h_stage = lease.h_meta();
    const size_t off_out = AlignUp(sizeof(FusedSamplePlan));
    std::memcpy(h_stage, &h_plan, sizeof(FusedSamplePlan));
    if (HipFail(hipMemcpyAsync(d_plan, h_stage, sizeof(FusedSamplePlan), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_out, 0, 6u * sizeof(uint32_t), stream))) {
        return out;
    }
    FusedSampleKeysNdvKernel<<<1u, kFusedBlockThreads, 0, stream>>>(d_plan, d_global_filter, rows, d_out);
    uint32_t h_res[6]{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_stage + off_out, d_out, sizeof(h_res), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return out;
    }
    std::memcpy(h_res, h_stage + off_out, sizeof(h_res));
    const uint32_t s_valid = h_res[0], s_dist = h_res[1], s_f1 = h_res[2], s_f2 = h_res[3];
    const uint32_t s_ovf = h_res[4], s_fb = h_res[5];
    if (s_fb != 0u) return out;
    out.ok = true;
    if (s_ovf != 0u) {
        out.high_card = true;
        return out;
    }
    if (s_valid == 0u || s_dist == 0u) {
        out.est_ndv = 64ULL;
        return out;
    }
    uint64_t chao1 = static_cast<uint64_t>(s_dist);
    if (s_f1 > 0u) {
        chao1 += (static_cast<uint64_t>(s_f1) * static_cast<uint64_t>(s_f1)) /
                 (2ULL * std::max<uint64_t>(1ULL, static_cast<uint64_t>(s_f2)));
    }
    // High-card guard: >50% unique in 4096 rows -> true NDV is millions unless strong doubleton
    // evidence proves Chao1 <= 49152 (unlocking uniform medium-card keys up to ~45K groups).
    if (s_valid >= 64u && static_cast<uint64_t>(s_dist) * 2ULL > static_cast<uint64_t>(s_valid)) {
        const uint32_t min_f2 = std::max<uint32_t>(8u, s_valid / 48u);
        const bool uniform_med_ok = (s_f2 >= min_f2) && (chao1 <= 49152ULL);
        if (!uniform_med_ok) {
            out.high_card = true;
            return out;
        }
    }
    uint64_t est = (s_f1 * 4u <= s_dist)
                       ? chao1
                       : std::max<uint64_t>(chao1, static_cast<uint64_t>(s_dist) * 4ULL);
    if (est < 1ULL) est = 1ULL;
    if (est > 65536ULL) est = 65536ULL;
    out.est_ndv = est;
    return out;
}

struct FusedFilterStatusDev {
    uint64_t popcount;
    uint32_t flags[2]; // [0]=ovf, [1]=fb
};

// ---------------------------------------------------------------------------
// Host Unified Column Resolver & CSE Deduplicator (ZERO EnsureFixedCompFlat!)
// ---------------------------------------------------------------------------

struct ResolvedColBuilder {
    uint64_t row_count = 0ULL;
    int32_t device_id = 0;
    FusedAggStructuralIR &ir;
    FusedKernelCols &kcols;
    std::vector<FusedColBounds> &bounds;
    std::vector<std::shared_ptr<void>> &pins;

    bool ResolveView(const TenzzaColumnView &v, uint8_t want_dtype, bool is_filter,
                     bool is_payload, uint8_t &unified_out) {
        if (v.d_indexed_row_ids != nullptr || v.row_count != row_count ||
            v.dtype != static_cast<int32_t>(want_dtype) || !IsFixedScalar(v.dtype)) {
            return false;
        }
        if (v.storage_kind != TENZZA_STORAGE_FLAT && v.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) {
            return false;
        }

        FusedColDesc cd{};
        cd.dtype = want_dtype;
        FusedFlatColArg flat_arg{nullptr, nullptr};
        FusedCompColArg comp_arg{nullptr, nullptr, nullptr, nullptr, 0u, 0u};
        FusedColBounds bnd{};

        if (v.storage_kind == TENZZA_STORAGE_FLAT) {
            if (row_count > 0ULL && v.d_data == nullptr) return false;
            cd.storage_kind = FusedColStorageKind::FlatBitmask;
            cd.has_nulls = (v.has_nulls != 0u && v.d_valid_bits != nullptr) ? 1u : 0u;
            cd.fixed_width = 0u;
            flat_arg.data = v.d_data;
            flat_arg.valid = cd.has_nulls ? static_cast<const void *>(v.d_valid_bits) : nullptr;
        } else {
            if (row_count > 0ULL && device_id != 0) return false;
            if (row_count == 0ULL) {
                cd.storage_kind = FusedColStorageKind::FlatBitmask;
                cd.has_nulls = (v.has_nulls != 0u) ? 1u : 0u;
            } else {
                const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
                TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
                auto entry = tenzza::storage::internal::Store().Find(ck);
                if (!entry) return false;
                if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp && !entry->fixed_comp->lazy_flat) {
                    const auto &fc = *entry->fixed_comp;
                    const uint8_t want_w = tenzza::expr::FixedDTypeByteWidth(want_dtype);
                    const bool want_sgn = tenzza::expr::IsSignedIntDType(want_dtype);
                    const bool fc_w_ok =
                        (want_dtype == TENZZA_DTYPE_BOOL)
                            ? (fc.src_width == 1u)
                            : (fc.src_width > 0u && fc.src_width <= want_w &&
                               (fc.is_signed == want_sgn ||
                                (!fc.is_signed && want_sgn && fc.src_width < want_w)));
                    if (fc.total_rows < row_count || fc.num_segs == 0u || !fc.d_segs ||
                        tenzza::expr::IsFloatDType(want_dtype) || !fc_w_ok ||
                        fc.h_segs.size() != fc.num_segs) {
                        return false;
                    }
                    uint8_t enc_mask = 0u;
                    bool any_seg_null = false;
                    uint64_t rle_rows = 0ULL, rle_runs = 0ULL;
                    for (uint32_t s = 0u; s < fc.num_segs; ++s) {
                        const auto &hs = fc.h_segs[s];
                        const uint8_t enc = static_cast<uint8_t>(hs.encoding);
                        if (enc == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
                            hs.valid_kind != TENZZA_VALID_ALL_VALID) {
                            any_seg_null = true;
                        }
                        const bool sw_ok =
                            (enc == TENZZA_FIXED_SEG_CONST_ALL_NULL) ||
                            (want_dtype == TENZZA_DTYPE_BOOL
                                 ? (hs.src_width == 1u || enc == TENZZA_FIXED_SEG_CONST_VAL)
                                 : (hs.src_width > 0u && hs.src_width <= want_w &&
                                    ((hs.is_signed != 0u) == want_sgn ||
                                     (hs.is_signed == 0u && want_sgn && hs.src_width < want_w))));
                        if (!sw_ok) return false;
                        if (enc == TENZZA_FIXED_SEG_RLE) {
                            if (!fc.d_rle_prefix) return false;
                            enc_mask |= kFusedCompEncRle;
                            rle_rows += hs.row_count;
                            rle_runs += hs.entry_count;
                        } else if (enc == TENZZA_FIXED_SEG_CONST_VAL ||
                                   enc == TENZZA_FIXED_SEG_CONST_ALL_NULL) {
                            enc_mask |= kFusedCompEncConst;
                        } else if (enc == TENZZA_FIXED_SEG_UNCOMPRESSED) {
                            enc_mask |= kFusedCompEncUncomp;
                        } else if (enc == TENZZA_FIXED_SEG_BITPACKING) {
                            enc_mask |= kFusedCompEncBp;
                        } else {
                            return false;
                        }
                    }
                    if (rle_runs > 0ULL && rle_runs * 8ULL > rle_rows) return false;
                    cd.storage_kind = FusedColStorageKind::CompressedFixed;
                    cd.has_nulls = (fc.has_null || any_seg_null) ? 1u : 0u;
                    cd.has_delta_for = fc.has_delta_for ? 1u : 0u;
                    cd.comp_enc_mask = enc_mask;
                    comp_arg.d_segs = fc.d_segs;
                    comp_arg.d_payload = fc.d_payload;
                    comp_arg.d_valid = fc.d_valid_bits;
                    comp_arg.d_rle_prefix = fc.d_rle_prefix;
                    comp_arg.num_segs = fc.num_segs;
                    if (fc.has_minmax) {
                        bnd.has_bounds = true;
                        bnd.min_val = fc.min_val;
                        bnd.max_val = fc.max_val;
                    }
                    pins.push_back(std::move(entry));
                } else if (entry->layout == TENZZA_COL_FIXED ||
                           (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp &&
                            entry->fixed_comp->lazy_flat)) {
                    // Use existing flat / already-cached lazy_flat (NEVER triggers EnsureFixedCompFlat!).
                    auto ff = (entry->layout == TENZZA_COL_FIXED) ? entry->fixed : entry->fixed_comp->lazy_flat;
                    if (!ff || !ff->d_data || ff->rows < row_count) return false;
                    if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) return false;
                    if ((want_dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
                        (want_dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
                        return false;
                    }
                    const bool hn = (ff->has_null && ff->d_valid != nullptr);
                    cd.storage_kind = hn ? FusedColStorageKind::FlatByteValid
                                         : FusedColStorageKind::FlatBitmask;
                    cd.has_nulls = hn ? 1u : 0u;
                    cd.fixed_width = ff->width;
                    flat_arg.data = ff->d_data;
                    flat_arg.valid = hn ? static_cast<const void *>(ff->d_valid) : nullptr;
                    if (ff->num_blocks > 0u && ff->min_val <= ff->max_val) {
                        bnd.has_bounds = true;
                        bnd.min_val = ff->min_val;
                        bnd.max_val = ff->max_val;
                    }
                    pins.push_back(std::move(entry));
                    pins.push_back(std::move(ff));
                } else {
                    return false;
                }
            }
        }

        // Deduplicate against already registered unified columns (cross-stage CSE!).
        for (uint32_t i = 0u; i < ir.cols.size(); ++i) {
            auto &ex = ir.cols[i];
            if (ex.storage_kind != cd.storage_kind || ex.dtype != cd.dtype ||
                ex.has_nulls != cd.has_nulls || ex.fixed_width != cd.fixed_width) {
                continue;
            }
            bool same = false;
            if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
                const auto &ec = kcols.comp[ex.comp_slot];
                same = (ec.d_segs == comp_arg.d_segs && ec.d_payload == comp_arg.d_payload &&
                        ec.d_valid == comp_arg.d_valid && ec.num_segs == comp_arg.num_segs);
            } else {
                same = (kcols.flat[i].data == flat_arg.data && kcols.flat[i].valid == flat_arg.valid);
            }
            if (same) {
                if (is_filter) ex.is_filter_col = 1u;
                if (is_payload) ex.is_payload_col = 1u;
                unified_out = static_cast<uint8_t>(i);
                return true;
            }
        }

        if (ir.cols.size() >= kFusedMaxCols) return false;
        if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
            if (ir.num_comp_cols >= kFusedMaxCompCols) return false;
            if (cd.has_delta_for != 0u) {
                if (ir.num_dfor_slots >= kFusedMaxDeltaForSlots) return false;
                ++ir.num_dfor_slots;
            }
            cd.comp_slot = ir.num_comp_cols++;
            kcols.comp[cd.comp_slot] = comp_arg;
        }
        const uint8_t uidx = static_cast<uint8_t>(ir.cols.size());
        cd.is_filter_col = is_filter ? 1u : 0u;
        cd.is_payload_col = is_payload ? 1u : 0u;
        ir.cols.push_back(cd);
        bounds.push_back(bnd);
        if (cd.storage_kind != FusedColStorageKind::CompressedFixed) {
            kcols.flat[uidx] = flat_arg;
        }
        ir.num_cols = static_cast<uint8_t>(ir.cols.size());
        unified_out = uidx;
        return true;
    }
};

struct StageColResolveCtx {
    ResolvedColBuilder *builder = nullptr;
    const TenzzaColumnView *views = nullptr;
    uint32_t num_views = 0u;
    bool is_filter = false;
    bool is_payload = false;
};

bool StageColResolveThunk(void *raw_ctx, uint32_t orig_col_idx, uint8_t want_dtype,
                          uint8_t &unified_out) {
    auto *ctx = static_cast<StageColResolveCtx *>(raw_ctx);
    if (!ctx || !ctx->builder || !ctx->views || orig_col_idx >= ctx->num_views) return false;
    return ctx->builder->ResolveView(ctx->views[orig_col_idx], want_dtype, ctx->is_filter,
                                     ctx->is_payload, unified_out);
}

bool ValidateAggOutputDType(int32_t agg_op, uint8_t input_dtype, int32_t dst_dtype) {
    switch (agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
        return tenzza::expr::IsIntegerDType(static_cast<uint8_t>(dst_dtype));
    case TENZZA_AGG_OP_SUM_I128:
        return dst_dtype == TENZZA_DTYPE_I128 || dst_dtype == TENZZA_DTYPE_I64 ||
               dst_dtype == TENZZA_DTYPE_F64;
    case TENZZA_AGG_OP_SUM_F64:
    case TENZZA_AGG_OP_AVG:
        return dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        return dst_dtype == static_cast<int32_t>(input_dtype) && IsFixedScalar(dst_dtype);
    default:
        return false;
    }
}

void PropagateExternalOverflow(hipStream_t stream, uint32_t *d_ext_ovf) {
    if (!d_ext_ovf) return;
    const uint32_t one = 1u;
    (void)hipMemcpyAsync(d_ext_ovf, &one, sizeof(uint32_t), hipMemcpyHostToDevice, stream);
    (void)hipStreamSynchronize(stream);
}

size_t EstimateModeBSoaBytes(const FusedAggStructuralIR &ir, uint64_t total_slots) {
    const size_t s = static_cast<size_t>(total_slots);
    size_t tot = 0u;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            tot += AlignUp(s * sizeof(uint64_t));
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                   (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            tot += 4u * AlignUp(s * sizeof(uint64_t));
        } else {
            tot += 2u * AlignUp(s * sizeof(uint64_t));
        }
    }
    return tot + kAlign;
}

bool AllocInitModeBSoa(const FusedAggStructuralIR &ir, uint64_t total_slots, BumpAlloc &ba,
                       hipStream_t stream, FusedAggSoaDev &soa_out) {
    soa_out = FusedAggSoaDev{};
    const size_t s = static_cast<size_t>(total_slots);
    const size_t z_start = ba.off;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        auto &p = soa_out.ptrs[a];
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            p.u64_a = ba.Alloc<uint64_t>(s);
            if (!p.u64_a) return false;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                   (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            p.u64_a = ba.Alloc<uint64_t>(s);
            p.u64_b = ba.Alloc<uint64_t>(s);
            p.u64_c = ba.Alloc<uint64_t>(s);
            p.u64_d = ba.Alloc<uint64_t>(s);
            if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d) return false;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            p.f64_a = ba.Alloc<double>(s);
            p.u64_b = ba.Alloc<uint64_t>(s);
            if (!p.f64_a || !p.u64_b) return false;
        } else {
            if (ag.agg_op == TENZZA_AGG_OP_MAX) {
                p.u64_a = ba.Alloc<uint64_t>(s);
                if (!p.u64_a) return false;
            }
            p.u64_b = ba.Alloc<uint64_t>(s);
            if (!p.u64_b) return false;
        }
    }
    const size_t z_end = ba.off;
    if (z_end > z_start && HipFail(hipMemsetAsync(ba.base + z_start, 0x00, z_end - z_start, stream))) {
        return false;
    }
    const size_t ff_start = ba.off;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        if (ir.aggs[a].agg_op == TENZZA_AGG_OP_MIN) {
            soa_out.ptrs[a].u64_a = ba.Alloc<uint64_t>(s);
            if (!soa_out.ptrs[a].u64_a) return false;
        }
    }
    const size_t ff_end = ba.off;
    if (ff_end > ff_start && HipFail(hipMemsetAsync(ba.base + ff_start, 0xFF, ff_end - ff_start, stream))) {
        return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Public C++ Internal Entrypoint
// ---------------------------------------------------------------------------

TenzzaAggStatus TryRunE5FusedAgg(
    const TenzzaTableDesc *input_table,
    const TenzzaAggPlanDesc *plan,
    const TenzzaAggFusedExprInput *fused_expr_or_null,
    TenzzaAggResultDesc *result_inout,
    int32_t device_id,
    bool *out_handled) {
    if (!out_handled) return TENZZA_AGG_ERR_INVALID_ARG;
    *out_handled = false;

    if (IsFusedAggJitDisabledByEnv() || !RtcAvailable()) return TENZZA_AGG_OK;
    if (!input_table || !plan || !result_inout || !plan->aggs || !result_inout->out_agg_cols) {
        return TENZZA_AGG_OK;
    }
    if (fused_expr_or_null != nullptr && fused_expr_or_null->flags != 0u) return TENZZA_AGG_OK;
    if (plan->has_limit != 0u || plan->num_keys > kFusedMaxGroupedKeys || plan->num_aggs == 0u) {
        return TENZZA_AGG_OK;
    }
    if (plan->num_keys == 0u) {
        if (plan->num_aggs > kFusedMaxUngroupedAggs) return TENZZA_AGG_OK;
        if (plan->variant_hint != TENZZA_AGG_VARIANT_AUTO &&
            plan->variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE) {
            return TENZZA_AGG_OK;
        }
        if (result_inout->capacity_groups < 1ULL) return TENZZA_AGG_OK;
    } else {
        if (plan->num_aggs > kFusedMaxGroupedAggs || !plan->keys) return TENZZA_AGG_OK;
        if (plan->variant_hint != TENZZA_AGG_VARIANT_AUTO) return TENZZA_AGG_OK;
        if (result_inout->d_rep_row_ids_out != nullptr && result_inout->out_key_cols == nullptr) {
            return TENZZA_AGG_OK;
        }
    }

    const uint64_t rows = input_table->row_count;
    if (rows < FusedAggMinRowsThreshold() || rows >= static_cast<uint64_t>(kEmptyRow)) {
        return TENZZA_AGG_OK;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_AGG_OK;

    int dev_count = 0;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) {
        return TENZZA_AGG_OK;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Extract effective filter / key / aggregate expression programs.
    const TenzzaExprProgramDesc *fprog =
        fused_expr_or_null ? fused_expr_or_null->filter_prog_or_null : nullptr;
    const TenzzaColumnView *fcols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->filter_cols_or_null
            : input_table->cols;
    const uint32_t fnum_cols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->num_filter_cols
            : input_table->num_cols;
    if (fprog != nullptr && (fprog->collation_is_non_binary != 0u || fprog->output_dtype != TENZZA_DTYPE_BOOL)) {
        return TENZZA_AGG_OK;
    }

    const TenzzaExprProgramDesc *kprogs[kFusedMaxGroupedKeys]{};
    const TenzzaColumnView *kcols_v[kFusedMaxGroupedKeys]{};
    uint32_t knum_cols[kFusedMaxGroupedKeys]{};
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TENZZA_AGG_OK;
        if (fused_expr_or_null && fused_expr_or_null->key_progs_or_null &&
            fused_expr_or_null->key_progs_or_null[k] != nullptr) {
            kprogs[k] = fused_expr_or_null->key_progs_or_null[k];
            const bool cust = fused_expr_or_null->key_prog_cols_or_null &&
                              fused_expr_or_null->key_prog_cols_or_null[k] != nullptr;
            kcols_v[k] = cust ? fused_expr_or_null->key_prog_cols_or_null[k] : input_table->cols;
            knum_cols[k] = (cust && fused_expr_or_null->key_prog_num_cols_or_null)
                               ? fused_expr_or_null->key_prog_num_cols_or_null[k]
                               : input_table->num_cols;
        } else if (plan->keys[k].is_expr != 0u) {
            kprogs[k] = plan->keys[k].expr_program_or_null;
            kcols_v[k] = input_table->cols;
            knum_cols[k] = input_table->num_cols;
        }
        if (kprogs[k] != nullptr && kprogs[k]->collation_is_non_binary != 0u) return TENZZA_AGG_OK;
    }

    const TenzzaExprProgramDesc *aprogs[kFusedMaxUngroupedAggs]{};
    const TenzzaColumnView *acols_v[kFusedMaxUngroupedAggs]{};
    uint32_t anum_cols[kFusedMaxUngroupedAggs]{};
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.collation_is_non_binary != 0u || as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_AGG_OK;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR && as.agg_op != TENZZA_AGG_OP_COUNT &&
            as.agg_op != TENZZA_AGG_OP_SUM_I128 && as.agg_op != TENZZA_AGG_OP_SUM_F64 &&
            as.agg_op != TENZZA_AGG_OP_AVG && as.agg_op != TENZZA_AGG_OP_MIN &&
            as.agg_op != TENZZA_AGG_OP_MAX) {
            return TENZZA_AGG_OK;
        }
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr && rows > 0ULL) {
            return TENZZA_AGG_OK;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (fused_expr_or_null && fused_expr_or_null->agg_progs_or_null &&
                fused_expr_or_null->agg_progs_or_null[a] != nullptr) {
                aprogs[a] = fused_expr_or_null->agg_progs_or_null[a];
                const bool cust = fused_expr_or_null->agg_prog_cols_or_null &&
                                  fused_expr_or_null->agg_prog_cols_or_null[a] != nullptr;
                acols_v[a] = cust ? fused_expr_or_null->agg_prog_cols_or_null[a] : input_table->cols;
                anum_cols[a] = (cust && fused_expr_or_null->agg_prog_num_cols_or_null)
                                   ? fused_expr_or_null->agg_prog_num_cols_or_null[a]
                                   : input_table->num_cols;
            } else if (as.has_expr_input != 0u) {
                aprogs[a] = as.expr_input_or_null;
                acols_v[a] = input_table->cols;
                anum_cols[a] = input_table->num_cols;
            }
            if (aprogs[a] != nullptr && aprogs[a]->collation_is_non_binary != 0u) return TENZZA_AGG_OK;
        }
    }

    // Build unified structural IR + CSE columns + literal constant pool.
    FusedAggStructuralIR ir{};
    ir.has_global_filter_bits = (plan->d_global_filter_bitmask_or_null != nullptr) ? 1u : 0u;
    ir.num_keys = static_cast<uint8_t>(plan->num_keys);
    ir.num_aggs = static_cast<uint8_t>(plan->num_aggs);

    FusedKernelCols h_kcols{};
    FusedAggLiteralPack literals{};
    std::vector<FusedColBounds> col_bounds;
    std::vector<std::shared_ptr<void>> pins;
    ResolvedColBuilder resolver{rows, device_id, ir, h_kcols, col_bounds, pins};

    if (fprog != nullptr) {
        StageColResolveCtx rctx{&resolver, fcols, fnum_cols, true, false};
        if (!LowerExprToFusedIR(*fprog, fnum_cols, true, &StageColResolveThunk, &rctx,
                                literals, ir.filter_expr)) {
            return TENZZA_AGG_OK;
        }
        ir.has_filter_prog = 1u;
    }

    uint64_t key_static_ndv[kFusedMaxGroupedKeys]{};
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        auto &ki = ir.keys[k];
        if (kprogs[k] != nullptr) {
            StageColResolveCtx rctx{&resolver, kcols_v[k], knum_cols[k], false, true};
            if (!LowerExprToFusedIR(*kprogs[k], knum_cols[k], false, &StageColResolveThunk, &rctx,
                                    literals, ki.expr)) {
                return TENZZA_AGG_OK;
            }
            ki.is_expr = 1u;
            ki.dtype = ki.expr.output_dtype;
            ki.nullable = 1u;
            key_static_ndv[k] = EstimateExprStaticDomainBound(ki.expr, ir.cols, col_bounds);
        } else {
            if (plan->keys[k].col_idx >= input_table->num_cols) return TENZZA_AGG_OK;
            const TenzzaColumnView &cv = input_table->cols[plan->keys[k].col_idx];
            if (!IsFixedScalar(cv.dtype)) return TENZZA_AGG_OK;
            uint8_t ucol = 0xFFu;
            if (!resolver.ResolveView(cv, static_cast<uint8_t>(cv.dtype), false, true, ucol)) {
                return TENZZA_AGG_OK;
            }
            ki.is_expr = 0u;
            ki.dtype = static_cast<uint8_t>(cv.dtype);
            ki.nullable = ir.cols[ucol].has_nulls;
            ki.unified_col_idx = ucol;
            if (col_bounds[ucol].has_bounds && col_bounds[ucol].max_val >= col_bounds[ucol].min_val) {
                const uint64_t sp = static_cast<uint64_t>(col_bounds[ucol].max_val) -
                                    static_cast<uint64_t>(col_bounds[ucol].min_val) + 1ULL;
                if (sp <= 65536ULL) key_static_ndv[k] = sp;
            } else if (ki.dtype == TENZZA_DTYPE_BOOL) {
                key_static_ndv[k] = 2ULL;
            } else if (ki.dtype == TENZZA_DTYPE_I8 || ki.dtype == TENZZA_DTYPE_U8) {
                key_static_ndv[k] = 256ULL;
            }
        }
        if (result_inout->out_key_cols != nullptr) {
            const TenzzaColumnView &okv = result_inout->out_key_cols[k];
            if (okv.storage_kind != TENZZA_STORAGE_FLAT || okv.dtype != static_cast<int32_t>(ki.dtype) ||
                (result_inout->capacity_groups > 0ULL && okv.d_data == nullptr)) {
                return TENZZA_AGG_OK;
            }
        }
    }

    if (plan->num_keys == 1u) {
        ir.key_is_128 = 0u;
        ir.key_has_nulls = ir.keys[0].nullable;
    } else if (plan->num_keys == 2u) {
        const bool pair32_ok = Is32BitOrLess(ir.keys[0].dtype) && Is32BitOrLess(ir.keys[1].dtype) &&
                               ir.keys[0].nullable == 0u && ir.keys[1].nullable == 0u;
        ir.key_is_128 = pair32_ok ? 0u : 1u;
        ir.key_has_nulls = (ir.keys[0].nullable != 0u || ir.keys[1].nullable != 0u) ? 1u : 0u;
    }

    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        auto &ag = ir.aggs[a];
        ag.agg_op = static_cast<uint8_t>(as.agg_op);
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) {
            ag.has_agg_filter = 1u;
            h_kcols.agg_filter[a] = as.d_filter_bitmask_or_null;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (aprogs[a] != nullptr) {
                StageColResolveCtx rctx{&resolver, acols_v[a], anum_cols[a], false, true};
                if (!LowerExprToFusedIR(*aprogs[a], anum_cols[a], false, &StageColResolveThunk, &rctx,
                                        literals, ag.expr)) {
                    return TENZZA_AGG_OK;
                }
                ag.is_expr = 1u;
                ag.input_dtype = ag.expr.output_dtype;
                ag.input_nullable = 1u;
            } else {
                if (as.value_col_idx >= input_table->num_cols) return TENZZA_AGG_OK;
                const TenzzaColumnView &cv = input_table->cols[as.value_col_idx];
                if (!IsFixedScalar(cv.dtype)) return TENZZA_AGG_OK;
                uint8_t ucol = 0xFFu;
                if (!resolver.ResolveView(cv, static_cast<uint8_t>(cv.dtype), false, true, ucol)) {
                    return TENZZA_AGG_OK;
                }
                ag.is_expr = 0u;
                ag.input_dtype = static_cast<uint8_t>(cv.dtype);
                ag.input_nullable = ir.cols[ucol].has_nulls;
                ag.unified_col_idx = ucol;
            }
            if (as.agg_op == TENZZA_AGG_OP_AVG &&
                (tenzza::expr::IsIntegerDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL)) {
                ag.is_int_avg = 1u;
            }
        }
        const TenzzaColumnView &oav = result_inout->out_agg_cols[a];
        if (oav.storage_kind != TENZZA_STORAGE_FLAT ||
            !ValidateAggOutputDType(as.agg_op, ag.input_dtype, oav.dtype) ||
            (result_inout->capacity_groups > 0ULL && oav.d_data == nullptr)) {
            return TENZZA_AGG_OK;
        }
    }

    // Switch device cleanly with RAII restore (before optional GPU NDV sampling & compilation).
    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (HipFail(hipSetDevice(device_id))) return TENZZA_AGG_OK;
    DeviceRestoreGuard restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};

    hipStream_t caller_stream =
        fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null) : nullptr;
    uint32_t *d_ext_ovf =
        fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;

    // Route Mode A0 vs Mode B1/B2/B3 (with 0.05ms GPU NDV sampler when ndv_hint is inflated/unknown)
    // and finalize literal-free structural signature.
    uint64_t est_ndv = 0ULL;
    if (plan->num_keys == 0u) {
        ir.mode = FusedAggMode::UngroupedA0;
    } else {
        uint64_t static_ndv = 0ULL;
        if (plan->num_keys == 1u) {
            static_ndv = key_static_ndv[0];
        } else if (key_static_ndv[0] > 0ULL && key_static_ndv[1] > 0ULL) {
            const uint64_t prod = key_static_ndv[0] * key_static_ndv[1];
            if (prod <= 65536ULL) static_ndv = prod;
        }
        bool all_plain_keys = true;
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (ir.keys[k].is_expr != 0u) all_plain_keys = false;
        }
        if (static_ndv > 0ULL && static_ndv <= 65536ULL) {
            est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(static_ndv, plan->ndv_hint) : static_ndv;
            est_ndv = std::min<uint64_t>(est_ndv, std::max<uint64_t>(1ULL, rows));
        } else if (plan->ndv_hint > 0ULL && plan->ndv_hint <= 65536ULL) {
            est_ndv = std::min<uint64_t>(plan->ndv_hint, std::max<uint64_t>(1ULL, rows));
        } else if (all_plain_keys && rows > 0ULL) {
            const SampleNdvOutcome samp = SamplePlainKeysNdv(
                ir, h_kcols, plan->d_global_filter_bitmask_or_null, rows, caller_stream, device_id);
            if (!samp.ok || samp.high_card) return TENZZA_AGG_OK;
            est_ndv = std::min<uint64_t>(samp.est_ndv, std::max<uint64_t>(1ULL, rows));
        } else if (!all_plain_keys) {
            if (plan->ndv_hint > 524288ULL) return TENZZA_AGG_OK;
            est_ndv = (plan->ndv_hint > 65536ULL) ? 65536ULL : 0ULL;
        } else {
            est_ndv = 1ULL;
        }
        if (est_ndv > 65536ULL) return TENZZA_AGG_OK;
        if (!PlanFusedGroupedLayout(ir, est_ndv)) return TENZZA_AGG_OK;
    }
    ir.num_const_slots = static_cast<uint16_t>(literals.words.size());
    FinalizeFusedAggIRSignature(ir);

    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{};
    if (HipFail(hipGetDeviceProperties(&prop, device_id))) return TENZZA_AGG_OK;
    arch = prop.gcnArchName;
#endif

    // Synchronous compile on first miss (permanent immortal cache; 0.002 ms on hit).
    auto module = AcquireFusedAggModuleSync(ir, device_id, arch);
    if (!module) return TENZZA_AGG_OK;

    const uint32_t *d_abort_flag =
        const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());

    const size_t const_bytes = std::max<size_t>(1u, literals.words.size()) * sizeof(uint64_t);

    // -----------------------------------------------------------------------
    // Execution Mode A0: Ungrouped Multi-Aggregate (1..16 Aggs)
    // -----------------------------------------------------------------------
    if (ir.mode == FusedAggMode::UngroupedA0) {
        const uint32_t nblocks = (rows > 0ULL) ? std::min<uint32_t>(1024u, GridFor(rows)) : 0u;
        const size_t part_bytes =
            (nblocks > 0u) ? AlignUp(static_cast<size_t>(nblocks) * ir.num_aggs * sizeof(FusedA0Partial))
                           : kAlign;
        const size_t stage_bytes = AlignUp(sizeof(FusedKernelCols)) + AlignUp(const_bytes) +
                                   AlignUp(sizeof(FusedA0FinalPlan)) + part_bytes + kAlign * 2u;
        const size_t host_meta_bytes = std::max<size_t>(4096u, AlignUp(sizeof(FusedKernelCols)) +
                                                                   AlignUp(const_bytes) +
                                                                   AlignUp(sizeof(FusedA0FinalPlan)) +
                                                                   kAlign);
        auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
        if (!lease || !lease.Ensure(stage_bytes, host_meta_bytes, device_id)) {
            return TENZZA_AGG_OK;
        }
        hipStream_t stream = lease.stream();
        StreamFenceGuard fence;
        if (!fence.Wait(stream, caller_stream, device_id)) return TENZZA_AGG_OK;

        BumpAlloc ba(lease.d_base(), lease.d_cap());
        auto *d_kcols = ba.Alloc<FusedKernelCols>(1u);
        auto *d_consts = ba.Alloc<uint64_t>(std::max<size_t>(1u, literals.words.size()));
        auto *d_fplan = ba.Alloc<FusedA0FinalPlan>(1u);
        auto *d_partials = ba.Alloc<FusedA0Partial>(std::max<size_t>(1u, static_cast<size_t>(nblocks) * ir.num_aggs));
        auto *d_flags = ba.Alloc<uint32_t>(kFusedMaxUngroupedAggs + 4u); // [0]=ovf,[1]=fb,[2..17]=any_null
        if (!d_kcols || !d_consts || !d_fplan || !d_partials || !d_flags) return TENZZA_AGG_OK;

        FusedA0FinalPlan h_fplan{};
        h_fplan.num_aggs = ir.num_aggs;
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            h_fplan.aggs[a] = FusedFinalAggDesc{
                ir.aggs[a].agg_op, ir.aggs[a].input_dtype,
                static_cast<uint8_t>(result_inout->out_agg_cols[a].dtype), ir.aggs[a].is_int_avg,
                result_inout->out_agg_cols[a].d_data, result_inout->out_agg_cols[a].d_valid_bits};
        }

        uint8_t *h_stage = lease.h_meta();
        const size_t off_kcols = 0u;
        const size_t off_consts = AlignUp(sizeof(FusedKernelCols));
        const size_t off_fplan = off_consts + AlignUp(const_bytes);
        const size_t off_flags_out = off_fplan + AlignUp(sizeof(FusedA0FinalPlan));
        std::memcpy(h_stage + off_kcols, &h_kcols, sizeof(FusedKernelCols));
        if (!literals.words.empty()) {
            std::memcpy(h_stage + off_consts, literals.words.data(), literals.words.size() * sizeof(uint64_t));
        } else {
            std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
        }
        std::memcpy(h_stage + off_fplan, &h_fplan, sizeof(FusedA0FinalPlan));

        if (HipFail(hipMemcpyAsync(d_kcols, h_stage + off_kcols, sizeof(FusedKernelCols), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_fplan, h_stage + off_fplan, sizeof(FusedA0FinalPlan), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, (kFusedMaxUngroupedAggs + 4u) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_OK;
        }

        if (nblocks > 0u) {
            const uint64_t *d_gfilt = plan->d_global_filter_bitmask_or_null;
            uint64_t num_rows_arg = rows;
            void *kargs[] = {&d_kcols, &d_consts, &d_gfilt, &num_rows_arg,
                             &d_partials, &d_flags, &d_abort_flag};
            if (!module->Launch(nblocks, kFusedBlockThreads, stream, kargs)) {
                (void)hipStreamSynchronize(stream);
                return TENZZA_AGG_OK;
            }
        }

        FusedA0FinalizeKernel<<<1u, kFusedBlockThreads, 0, stream>>>(
            d_fplan, d_partials, nblocks, &d_flags[2], &d_flags[0]);
        uint32_t h_flags[kFusedMaxUngroupedAggs + 4u]{};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_stage + off_flags_out, d_flags, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_OK;
        }
        std::memcpy(h_flags, h_stage + off_flags_out, sizeof(h_flags));
        if (h_flags[1] != 0u) return TENZZA_AGG_OK; // Compressed unknown mode -> clean fallback
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            *out_handled = true;
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (h_flags[0] != 0u) {
            PropagateExternalOverflow(stream, d_ext_ovf);
            *out_handled = true;
            return TENZZA_AGG_ERR_OVERFLOW;
        }

        result_inout->out_num_groups = 1ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = stage_bytes;
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 1ULL;
            result_inout->out_agg_cols[a].has_nulls = (h_flags[2u + a] != 0u) ? 1u : 0u;
        }
        *out_handled = true;
        return TENZZA_AGG_OK;
    }

    // -----------------------------------------------------------------------
    // Execution Mode B1/B2/B3: Grouped Low/Medium-Card Multi-Aggregate
    // -----------------------------------------------------------------------
    const size_t meta_stage_bytes = AlignUp(sizeof(FusedKernelCols)) + AlignUp(const_bytes) +
                                    AlignUp(sizeof(FusedAggSoaDev)) + AlignUp(sizeof(FusedBFinalPlan)) +
                                    kAlign * 2u;
    const size_t host_meta_bytes = std::max<size_t>(4096u, meta_stage_bytes);
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, meta_stage_bytes, device_id);
    if (!lease || !lease.Ensure(meta_stage_bytes, host_meta_bytes, device_id)) {
        return TENZZA_AGG_OK;
    }
    hipStream_t stream = lease.stream();
    StreamFenceGuard fence;
    if (!fence.Wait(stream, caller_stream, device_id)) return TENZZA_AGG_OK;

    if (rows == 0ULL) {
        result_inout->out_num_groups = 0ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        if (result_inout->out_key_cols) {
            for (uint32_t k = 0u; k < ir.num_keys; ++k) {
                result_inout->out_key_cols[k].row_count = 0ULL;
                result_inout->out_key_cols[k].has_nulls = 0u;
            }
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 0ULL;
            result_inout->out_agg_cols[a].has_nulls = 0u;
        }
        *out_handled = true;
        return TENZZA_AGG_OK;
    }

    BumpAlloc mba(lease.d_base(), lease.d_cap());
    auto *d_kcols = mba.Alloc<FusedKernelCols>(1u);
    auto *d_consts = mba.Alloc<uint64_t>(std::max<size_t>(1u, literals.words.size()));
    auto *d_soa_dev = mba.Alloc<FusedAggSoaDev>(1u);
    auto *d_fplan = mba.Alloc<FusedBFinalPlan>(1u);
    // flags: [0]=grow, [1]=ovf, [2]=fb, [3]=cnt, [4]=cursor, [5..6]=key_null, [7..14]=agg_null
    auto *d_flags = mba.Alloc<uint32_t>(16u);
    if (!d_kcols || !d_consts || !d_soa_dev || !d_fplan || !d_flags) return TENZZA_AGG_OK;

    uint8_t *h_stage = lease.h_meta();
    const size_t off_consts = AlignUp(sizeof(FusedKernelCols));
    const size_t off_soa = off_consts + AlignUp(const_bytes);
    const size_t off_fplan = off_soa + AlignUp(sizeof(FusedAggSoaDev));
    const size_t off_flags_out = off_fplan + AlignUp(sizeof(FusedBFinalPlan));
    std::memcpy(h_stage, &h_kcols, sizeof(FusedKernelCols));
    if (!literals.words.empty()) {
        std::memcpy(h_stage + off_consts, literals.words.data(), literals.words.size() * sizeof(uint64_t));
    } else {
        std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
    }
    if (HipFail(hipMemcpyAsync(d_kcols, h_stage, sizeof(FusedKernelCols), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_AGG_OK;
    }

    // Choose initial L2-resident global HT capacity based on submode (retry once up to 262144).
    constexpr uint64_t kMaxGlobalHtCap = 262144ULL;
    uint64_t ht_cap = 32768ULL;
    if (ir.mode == FusedAggMode::GroupedB2SmemBlock) {
        ht_cap = (est_ndv > 0ULL) ? std::max<uint64_t>(32768ULL, NextPow2(est_ndv * 4ULL)) : 65536ULL;
    } else if (ir.mode == FusedAggMode::GroupedB3Coalesced) {
        ht_cap = std::max<uint64_t>(65536ULL, NextPow2(est_ndv * 4ULL));
    }
    if (ht_cap > kMaxGlobalHtCap) ht_cap = kMaxGlobalHtCap;

    const bool is_128 = (ir.key_is_128 != 0u);
    const uint32_t extra_slots = is_128 ? 0u : (ir.key_has_nulls ? 2u : 1u);

    FusedDeviceBuf d_ht_buf;
    StreamSyncGuard sync_guard;
    uint64_t *d_ht_k0 = nullptr;
    uint64_t *d_ht_k1 = nullptr;
    uint64_t *d_ht_k2 = nullptr;
    uint32_t *d_ht_rep = nullptr;
    FusedAggSoaDev h_soa{};
    uint32_t out_groups = 0u;
    size_t peak_bytes = meta_stage_bytes;

    for (int attempt = 0; attempt < 2; ++attempt) {
        const uint64_t total_slots = ht_cap + static_cast<uint64_t>(extra_slots);
        const size_t key_bytes = is_128
                                     ? (3u * AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)))
                                     : (AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) +
                                        AlignUp(static_cast<size_t>(total_slots) * sizeof(uint32_t)));
        const size_t soa_bytes = EstimateModeBSoaBytes(ir, total_slots);
        const size_t need_ht = key_bytes + soa_bytes + kAlign * 2u;
        if (plan->vram_budget_bytes > 0ULL && static_cast<uint64_t>(need_ht) > plan->vram_budget_bytes) {
            return TENZZA_AGG_OK;
        }
        if (!d_ht_buf.Alloc(need_ht, device_id)) return TENZZA_AGG_OK;
        peak_bytes = std::max(peak_bytes, meta_stage_bytes + need_ht);

        BumpAlloc hba(d_ht_buf.As<uint8_t>(), d_ht_buf.bytes);
        d_ht_k0 = hba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
        if (is_128) {
            d_ht_k1 = hba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
            d_ht_k2 = hba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
            d_ht_rep = nullptr;
        } else {
            d_ht_k1 = nullptr;
            d_ht_k2 = nullptr;
            d_ht_rep = hba.Alloc<uint32_t>(static_cast<size_t>(total_slots));
        }
        if (!d_ht_k0 || (is_128 && (!d_ht_k1 || !d_ht_k2)) || (!is_128 && !d_ht_rep)) {
            return TENZZA_AGG_OK;
        }
        sync_guard.Arm(stream);
        if (!AllocInitModeBSoa(ir, total_slots, hba, stream, h_soa)) return TENZZA_AGG_OK;
        if (HipFail(hipMemsetAsync(d_ht_k0, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            (!is_128 && HipFail(hipMemsetAsync(d_ht_rep + ht_cap, 0xFF,
                                               static_cast<size_t>(extra_slots) * sizeof(uint32_t), stream))) ||
            HipFail(hipMemsetAsync(d_flags, 0, 16u * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_OK;
        }
        std::memcpy(h_stage + off_soa, &h_soa, sizeof(FusedAggSoaDev));
        if (HipFail(hipMemcpyAsync(d_soa_dev, h_stage + off_soa, sizeof(FusedAggSoaDev), hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_OK;
        }

        const uint32_t grid = std::min<uint32_t>(1024u, GridFor(rows));
        const uint64_t *d_gfilt = plan->d_global_filter_bitmask_or_null;
        uint64_t num_rows_arg = rows;
        uint64_t ht_cap_arg = ht_cap;
        void *kargs[] = {&d_kcols, &d_consts, &d_gfilt, &num_rows_arg,
                         &d_ht_k0, &d_ht_k1, &d_ht_k2, &d_ht_rep,
                         &d_soa_dev, &ht_cap_arg, &d_flags, &d_abort_flag};
        if (!module->Launch(grid, kFusedBlockThreads, stream, kargs)) {
            return TENZZA_AGG_OK;
        }
        FusedBCountOccupiedKernel<<<GridFor(total_slots), kFusedBlockThreads, 0, stream>>>(
            d_ht_k0, d_ht_rep, ht_cap, extra_slots, is_128 ? 1u : 0u, &d_flags[3]);

        uint32_t h_f[4]{};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_stage + off_flags_out, d_flags, sizeof(h_f), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_OK;
        }
        sync_guard.Disarm();
        std::memcpy(h_f, h_stage + off_flags_out, sizeof(h_f));
        if (h_f[2] != 0u) return TENZZA_AGG_OK; // Compressed fallback requested
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            *out_handled = true;
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (h_f[1] != 0u) {
            PropagateExternalOverflow(stream, d_ext_ovf);
            *out_handled = true;
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        if (h_f[0] != 0u) {
            if (ht_cap < kMaxGlobalHtCap) {
                ht_cap = kMaxGlobalHtCap;
                continue;
            }
            return TENZZA_AGG_OK; // True NDV exceeds L2 HT cap -> clean fallback to A4/L2-Radix
        }
        out_groups = h_f[3];
        break;
    }

    if (out_groups == 0u) {
        result_inout->out_num_groups = 0ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = peak_bytes;
        if (result_inout->out_key_cols) {
            for (uint32_t k = 0u; k < ir.num_keys; ++k) {
                result_inout->out_key_cols[k].row_count = 0ULL;
                result_inout->out_key_cols[k].has_nulls = 0u;
            }
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 0ULL;
            result_inout->out_agg_cols[a].has_nulls = 0u;
        }
        *out_handled = true;
        return TENZZA_AGG_OK;
    }

    // Immediately report exact out_num_groups so RunGroupedAggWithRetry resizes without fallback scan.
    if (static_cast<uint64_t>(out_groups) > result_inout->capacity_groups) {
        result_inout->out_num_groups = static_cast<uint64_t>(out_groups);
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = peak_bytes;
        *out_handled = true;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    FusedDeviceBuf d_occ_buf;
    if (!d_occ_buf.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), device_id)) {
        return TENZZA_AGG_OK;
    }
    peak_bytes += d_occ_buf.bytes;

    FusedBFinalPlan h_fplan{};
    h_fplan.soa = h_soa;
    h_fplan.num_keys = ir.num_keys;
    h_fplan.num_aggs = ir.num_aggs;
    h_fplan.has_out_keys = (result_inout->out_key_cols != nullptr) ? 1u : 0u;
    h_fplan.key_is_128 = is_128 ? 1u : 0u;
    if (result_inout->out_key_cols != nullptr) {
        const uint8_t is_p32 = (!is_128 && ir.num_keys == 2u) ? 1u : 0u;
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            h_fplan.keys[k] = FusedFinalKeyDesc{
                ir.keys[k].dtype, static_cast<uint8_t>(is_p32 ? (k == 0u ? 32u : 0u) : 0u),
                is_p32, 0u, result_inout->out_key_cols[k].d_data,
                result_inout->out_key_cols[k].d_valid_bits};
        }
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        h_fplan.aggs[a] = FusedFinalAggDesc{
            ir.aggs[a].agg_op, ir.aggs[a].input_dtype,
            static_cast<uint8_t>(result_inout->out_agg_cols[a].dtype), ir.aggs[a].is_int_avg,
            result_inout->out_agg_cols[a].d_data, result_inout->out_agg_cols[a].d_valid_bits};
    }

    std::memcpy(h_stage + off_fplan, &h_fplan, sizeof(FusedBFinalPlan));
    sync_guard.Arm(stream);
    if (HipFail(hipMemcpyAsync(d_fplan, h_stage + off_fplan, sizeof(FusedBFinalPlan), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(&d_flags[4], 0, 12u * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_OK;
    }

    const uint64_t total_slots = ht_cap + static_cast<uint64_t>(extra_slots);
    FusedBCompactSlotsKernel<<<GridFor(total_slots), kFusedBlockThreads, 0, stream>>>(
        d_ht_k0, d_ht_rep, ht_cap, extra_slots, is_128 ? 1u : 0u, d_occ_buf.As<uint32_t>(), &d_flags[4]);
    FusedBFinalizeFromSlotsKernel<<<GridFor(out_groups), kFusedBlockThreads, 0, stream>>>(
        d_fplan, d_occ_buf.As<uint32_t>(), d_ht_k0, d_ht_k1, d_ht_k2, d_ht_rep, ht_cap,
        out_groups, result_inout->d_rep_row_ids_out, &d_flags[5], &d_flags[7], &d_flags[1]);

    uint32_t h_fin[16]{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_stage + off_flags_out, d_flags, sizeof(h_fin), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_OK;
    }
    sync_guard.Disarm();
    std::memcpy(h_fin, h_stage + off_flags_out, sizeof(h_fin));

    if (h_fin[1] != 0u) {
        PropagateExternalOverflow(stream, d_ext_ovf);
        *out_handled = true;
        return TENZZA_AGG_ERR_OVERFLOW;
    }

    result_inout->out_num_groups = out_groups;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = peak_bytes;
    if (result_inout->out_key_cols != nullptr) {
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            result_inout->out_key_cols[k].row_count = out_groups;
            result_inout->out_key_cols[k].has_nulls = (h_fin[5u + k] != 0u) ? 1u : 0u;
        }
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        result_inout->out_agg_cols[a].row_count = out_groups;
        result_inout->out_agg_cols[a].has_nulls = (h_fin[7u + a] != 0u) ? 1u : 0u;
    }
    *out_handled = true;
    return TENZZA_AGG_OK;
}

TenzzaExprStatus TryRunE5BitmaskFilter(
    const TenzzaExprProgramDesc *prog,
    const TenzzaColumnView *cols,
    uint32_t num_cols,
    uint64_t row_count,
    const uint64_t *in_filter_bits_or_null,
    uint64_t *dst_bits,
    int32_t device_id,
    uint64_t *out_popcount_or_null,
    bool *out_handled) {
    if (!out_handled) return TENZZA_EXPR_ERR_INVALID_ARG;
    *out_handled = false;

    if (IsFusedAggJitDisabledByEnv() || !RtcAvailable()) return TENZZA_EXPR_OK;
    if (!prog || !dst_bits) return TENZZA_EXPR_OK;
    if (num_cols > 0u && !cols) return TENZZA_EXPR_OK;
    if (prog->collation_is_non_binary != 0u || prog->output_dtype != TENZZA_DTYPE_BOOL) {
        return TENZZA_EXPR_OK;
    }
    if (row_count < FusedAggMinRowsThreshold() || row_count >= static_cast<uint64_t>(kEmptyRow)) {
        return TENZZA_EXPR_OK;
    }

    int dev_count = 0;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) {
        return TENZZA_EXPR_OK;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (row_count == 0ULL) {
        if (out_popcount_or_null != nullptr) *out_popcount_or_null = 0ULL;
        *out_handled = true;
        return TENZZA_EXPR_OK;
    }

    FusedAggStructuralIR ir{};
    ir.mode = FusedAggMode::BitmaskFilterF0;
    ir.has_global_filter_bits = (in_filter_bits_or_null != nullptr) ? 1u : 0u;
    ir.has_filter_prog = 1u;

    FusedKernelCols h_kcols{};
    FusedAggLiteralPack literals{};
    std::vector<FusedColBounds> col_bounds;
    std::vector<std::shared_ptr<void>> pins;
    ResolvedColBuilder resolver{row_count, device_id, ir, h_kcols, col_bounds, pins};
    StageColResolveCtx rctx{&resolver, cols, num_cols, true, false};
    if (!LowerExprToFusedIR(*prog, num_cols, true, &StageColResolveThunk, &rctx,
                            literals, ir.filter_expr)) {
        return TENZZA_EXPR_OK;
    }
    ir.num_const_slots = static_cast<uint16_t>(literals.words.size());
    FinalizeFusedAggIRSignature(ir);

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_OK;
    DeviceRestoreGuard restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};

    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{};
    if (HipFail(hipGetDeviceProperties(&prop, device_id))) return TENZZA_EXPR_OK;
    arch = prop.gcnArchName;
#endif

    auto module = AcquireFusedAggModuleSync(ir, device_id, arch);
    if (!module) return TENZZA_EXPR_OK;

    const size_t const_bytes = std::max<size_t>(1u, literals.words.size()) * sizeof(uint64_t);
    const size_t stage_bytes = AlignUp(sizeof(FusedKernelCols)) + AlignUp(const_bytes) + kAlign;
    const size_t host_meta_bytes = std::max<size_t>(4096u, stage_bytes + kAlign);
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
    if (!lease || !lease.Ensure(stage_bytes, host_meta_bytes, device_id)) {
        return TENZZA_EXPR_OK;
    }
    hipStream_t stream = lease.stream();
    StreamFenceGuard fence;
    if (!fence.Wait(stream, nullptr, device_id)) return TENZZA_EXPR_OK;

    BumpAlloc ba(lease.d_base(), lease.d_cap());
    auto *d_kcols = ba.Alloc<FusedKernelCols>(1u);
    auto *d_consts = ba.Alloc<uint64_t>(std::max<size_t>(1u, literals.words.size()));
    auto *d_status = ba.Alloc<FusedFilterStatusDev>(1u);
    if (!d_kcols || !d_consts || !d_status) return TENZZA_EXPR_OK;

    uint8_t *h_stage = lease.h_meta();
    const size_t off_consts = AlignUp(sizeof(FusedKernelCols));
    const size_t off_status = off_consts + AlignUp(const_bytes);
    std::memcpy(h_stage, &h_kcols, sizeof(FusedKernelCols));
    if (!literals.words.empty()) {
        std::memcpy(h_stage + off_consts, literals.words.data(), literals.words.size() * sizeof(uint64_t));
    } else {
        std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
    }
    if (HipFail(hipMemcpyAsync(d_kcols, h_stage, sizeof(FusedKernelCols), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_status, 0, sizeof(FusedFilterStatusDev), stream))) {
        return TENZZA_EXPR_OK;
    }

    const uint32_t grid = std::min<uint32_t>(1024u, GridFor(row_count));
    const uint64_t *d_in_filt = in_filter_bits_or_null;
    uint64_t num_rows_arg = row_count;
    uint64_t *d_dst_arg = dst_bits;
    uint64_t *d_pop_ptr = &d_status->popcount;
    uint32_t *d_flags_ptr = d_status->flags;
    const uint32_t *d_abort_flag =
        const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &num_rows_arg,
                     &d_dst_arg, &d_pop_ptr, &d_flags_ptr, &d_abort_flag};
    if (!module->Launch(grid, kFusedBlockThreads, stream, kargs)) {
        (void)hipStreamSynchronize(stream);
        return TENZZA_EXPR_OK;
    }

    FusedFilterStatusDev h_status{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_stage + off_status, d_status, sizeof(FusedFilterStatusDev),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_OK;
    }
    std::memcpy(&h_status, h_stage + off_status, sizeof(FusedFilterStatusDev));
    if (h_status.flags[1] != 0u) return TENZZA_EXPR_OK; // Compressed fallback requested
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_status.flags[0] != 0u) {
        *out_handled = true;
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    if (out_popcount_or_null != nullptr) *out_popcount_or_null = h_status.popcount;
    *out_handled = true;
    return TENZZA_EXPR_OK;
}

} // namespace tenzza::jit
