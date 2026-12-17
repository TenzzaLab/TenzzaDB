// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU Extended Expression Operators:
//   1. `tqex_expr_eval_in_list_v1`: Large-list `col [NOT] IN (list_col)` with exact
//      SQL 3-valued NULL & DuckDB 1.3.0 total-order float (NaN == NaN, -0.0 == +0.0)
//      semantics across fixed-width, INT128, and FLAT/compressed VARCHAR columns.
//   2. `tqex_expr_eval_strftime_v1`: 2-pass GPU byte-synthesizing `STRFTIME(DATE|TIMESTAMP, fmt)`
//      producing FLAT VARCHAR with fail-closed specifier validation.
//   3. `tqex_expr_eval_try_cast_varchar_v1`: GPU `TRY_CAST(VARCHAR AS target)` supporting
//      FLAT, VARCHAR_NATIVE_REF (LocalDict/FSST/Uncomp/Flat), and VARCHAR_DICT_REF inputs
//      across integers, floats, bool, DATE, TIMESTAMP, and DECIMAL64.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "expr_engine/expr_bytecode_vm.hpp"
#include "include/tqex_expr_engine_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "src/tqex_gpu_column_store_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tqex_expr_ext {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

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

inline bool AddAlignedBytes(size_t &total, size_t raw) {
    const size_t eff = (raw == 0u) ? kScratchAlign : raw;
    if (eff > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    return !AddOverflow(total, AlignUp(eff), &total);
}

inline bool AddAlignedCount(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    return AddAlignedBytes(total, raw);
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

// Wave32/wave64-safe LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
// MUST be called uniformly by all threads in the block!
__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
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

// Unified device view over FLAT, VARCHAR_NATIVE_REF, and VARCHAR_DICT_REF string columns.
struct VarcharSrcDev {
    int32_t is_flex = 0; // 0 = FLAT, 1 = FlexStrColDev
    const uint8_t *flat_data = nullptr;
    const uint32_t *flat_offsets = nullptr;
    const uint32_t *flat_lengths = nullptr;
    const uint64_t *flat_valid_bits = nullptr;
    uint64_t flat_byte_count = 0ULL;
    tqex_gpu_store_internal::FlexStrColDev flex{};
};

inline int32_t ResolveVarcharSrc(const TqexTcrColumnView &v, int32_t device_id,
                                 std::vector<std::shared_ptr<void>> &pins, VarcharSrcDev &out) {
    out = VarcharSrcDev{};
    if (v.dtype != TQEX_TCR_VARCHAR) return TQEX_EXPR_ERR_INVALID_ARG;
    if (v.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        if (v.row_count > 0ULL && (!v.offsets || (v.byte_count > 0ULL && !v.data))) {
            return TQEX_EXPR_ERR_INVALID_ARG;
        }
        out.is_flex = 0;
        out.flat_data = static_cast<const uint8_t *>(v.data);
        out.flat_offsets = v.offsets;
        out.flat_lengths = v.lengths;
        out.flat_valid_bits = v.valid_bits;
        out.flat_byte_count = v.byte_count;
        return TQEX_EXPR_OK;
    }
    if (v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        if (v.row_count == 0ULL) {
            out.is_flex = 0;
            return TQEX_EXPR_OK;
        }
        if (device_id != 0) return TQEX_EXPR_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : v.row_count;
        tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_EXPR_ERR_INVALID_ARG;
        auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get());
        if (flex.kind == 0) return TQEX_EXPR_ERR_UNSUPPORTED;
        pins.push_back(std::move(entry));
        out.is_flex = 1;
        out.flex = flex;
        return TQEX_EXPR_OK;
    }
    return TQEX_EXPR_ERR_UNSUPPORTED;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVarcharSrcRowDev(
    const VarcharSrcDev &src, uint64_t row, const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    if (src.is_flex != 0) {
        return tqex_gpu_store_internal::ReadFlexStrRowDev(src.flex, row, sym_out, slen_out);
    }
    VarcharNativeRowSpan sp{};
    if (!tqex_expr::BitmaskValid(src.flat_valid_bits, row)) {
        sp.is_null = 1u;
        return sp;
    }
    const uint32_t off = src.flat_offsets[row];
    const uint32_t len = (src.flat_lengths != nullptr)
                             ? src.flat_lengths[row]
                             : ((src.flat_offsets[row + 1ULL] >= off)
                                    ? (src.flat_offsets[row + 1ULL] - off)
                                    : 0u);
    sp.len = len;
    sp.ptr = (len > 0u && src.flat_data != nullptr) ? (src.flat_data + off) : nullptr;
    return sp;
}

// Bit-exact hash matching VNativeRowHash64Dev for both flat and FSST strings.
__device__ __forceinline__ uint64_t HashFlatStr64Dev(const uint8_t *ptr, uint32_t len) {
    if (len == 0u) return 0xBF58476D1CE4E5B9ULL;
    return HashBytes64(ptr, 0u, len);
}

inline size_t NextPow2(size_t n) {
    size_t p = 64u;
    while (p < n && p < (std::numeric_limits<size_t>::max() >> 1u)) p <<= 1u;
    return p;
}

// ===========================================================================
// 1. Large-List `col [NOT] IN (list_col)` (Fixed, I128, & FLAT/Comp VARCHAR)
// ===========================================================================

__device__ __forceinline__ uint64_t EncodeInKey64(uint8_t dtype, uint64_t raw) {
    switch (dtype) {
    case TQEX_TCR_BOOL:
        return (raw != 0ULL) ? 1ULL : 0ULL;
    case TQEX_TCR_I8:
    case TQEX_TCR_I16:
    case TQEX_TCR_I32:
    case TQEX_TCR_I64:
        return raw ^ 0x8000000000000000ULL;
    case TQEX_TCR_U8:
        return raw & 0xFFULL;
    case TQEX_TCR_U16:
        return raw & 0xFFFFULL;
    case TQEX_TCR_U32:
        return raw & 0xFFFFFFFFULL;
    case TQEX_TCR_U64:
        return raw;
    case TQEX_TCR_F32:
        return static_cast<uint64_t>(
            tqex_semantics::FloatTotalOrderKey(tqex_semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    case TQEX_TCR_F64:
        return tqex_semantics::DoubleTotalOrderKey(tqex_semantics::BitsToDouble(raw));
    default:
        return raw;
    }
}

__global__ __launch_bounds__(kBlockThreads) void FillConstBoolKernel(
    uint64_t row_count, uint8_t val, uint8_t valid_flag, uint8_t *dst_bool, uint64_t *dst_valid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            dst_bool[row] = val;
            vf = valid_flag;
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
}

__global__ __launch_bounds__(kBlockThreads) void ExtractFixedListKeysKernel(
    tqex_expr::ExprDeviceCol list_col, uint64_t list_count, uint64_t *d_keys_out,
    uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        uint64_t raw = 0ULL;
        bool valid = false;
        tqex_expr::LoadScalar64FromCol(list_col, i, raw, valid);
        if (!valid) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        const uint32_t pos = atomicAdd(&d_meta[1], 1u);
        d_keys_out[pos] = EncodeInKey64(list_col.dtype, raw);
    }
}

__device__ __forceinline__ bool BinarySearchU64(const uint64_t *sorted, uint32_t count,
                                                uint64_t target) {
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t v = sorted[mid];
        if (v < target) {
            lo = mid + 1u;
        } else if (v > target) {
            hi = mid;
        } else {
            return true;
        }
    }
    return false;
}

__global__ __launch_bounds__(kBlockThreads) void EvalFixedInListKernel(
    tqex_expr::ExprDeviceCol col, uint64_t row_count, const uint64_t *d_sorted_keys,
    uint32_t num_keys, uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool,
    uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            uint64_t raw = 0ULL;
            bool in_valid = false;
            tqex_expr::LoadScalar64FromCol(col, row, raw, in_valid);
            if (!in_valid) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const uint64_t k = EncodeInKey64(col.dtype, raw);
                const bool found = BinarySearchU64(d_sorted_keys, num_keys, k);
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__device__ __forceinline__ uint64_t HashI128Dev(TqexTcrI128 v) {
    uint64_t h = v.lo ^ (static_cast<uint64_t>(v.hi) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30u;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27u;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31u);
}

__global__ __launch_bounds__(kBlockThreads) void BuildI128InHashKernel(
    const TqexTcrI128 *list_data, const uint64_t *list_valid, uint64_t list_count,
    uint32_t *d_ht_idx, size_t cap_mask, uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        if (!tqex_expr::BitmaskValid(list_valid, i)) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        atomicAdd(&d_meta[1], 1u);
        const uint64_t h = HashI128Dev(list_data[i]);
        size_t slot = static_cast<size_t>(h) & cap_mask;
        const uint32_t tag = static_cast<uint32_t>(i + 1ULL);
        for (;;) {
            const uint32_t prev = atomicCAS(&d_ht_idx[slot], 0u, tag);
            if (prev == 0u) break;
            slot = (slot + 1u) & cap_mask;
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void EvalI128InListKernel(
    const TqexTcrI128 *col_data, const uint64_t *col_valid, uint64_t row_count,
    const TqexTcrI128 *list_data, const uint32_t *d_ht_idx, size_t cap_mask,
    uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool, uint64_t *dst_valid,
    uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            if (!tqex_expr::BitmaskValid(col_valid, row)) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const TqexTcrI128 v = col_data[row];
                const uint64_t h = HashI128Dev(v);
                size_t slot = static_cast<size_t>(h) & cap_mask;
                bool found = false;
                for (;;) {
                    const uint32_t tag = d_ht_idx[slot];
                    if (tag == 0u) break;
                    const TqexTcrI128 cand = list_data[tag - 1u];
                    if (cand.lo == v.lo && cand.hi == v.hi) {
                        found = true;
                        break;
                    }
                    slot = (slot + 1u) & cap_mask;
                }
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__global__ __launch_bounds__(kBlockThreads) void BuildVarcharInHashKernel(
    const uint8_t *list_data, const uint32_t *list_offsets, const uint32_t *list_lengths,
    const uint64_t *list_valid, uint64_t list_count, uint32_t *d_ht_idx, uint64_t *d_ht_hash,
    size_t cap_mask, uint32_t *d_meta) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < list_count; i += stride) {
        if (!tqex_expr::BitmaskValid(list_valid, i)) {
            atomicOr(&d_meta[0], 1u);
            continue;
        }
        atomicAdd(&d_meta[1], 1u);
        const uint32_t off = list_offsets[i];
        const uint32_t len = (list_lengths != nullptr)
                                 ? list_lengths[i]
                                 : ((list_offsets[i + 1ULL] >= off)
                                        ? (list_offsets[i + 1ULL] - off)
                                        : 0u);
        const uint8_t *p = (len > 0u && list_data != nullptr) ? (list_data + off) : nullptr;
        const uint64_t h = HashFlatStr64Dev(p, len);
        size_t slot = static_cast<size_t>(h) & cap_mask;
        const uint32_t tag = static_cast<uint32_t>(i + 1ULL);
        for (;;) {
            const uint32_t prev = atomicCAS(&d_ht_idx[slot], 0u, tag);
            if (prev == 0u) {
                d_ht_hash[slot] = h;
                break;
            }
            slot = (slot + 1u) & cap_mask;
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void EvalVarcharInListKernel(
    VarcharSrcDev col, uint64_t row_count, const uint8_t *list_data, const uint32_t *list_offsets,
    const uint32_t *list_lengths, const uint32_t *d_ht_idx, const uint64_t *d_ht_hash,
    size_t cap_mask, uint8_t eff_list_has_null, uint8_t is_not_in, uint8_t *dst_bool,
    uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(col, row, sym, slen);
            if (sp.is_null != 0u) {
                dst_bool[row] = 0u;
                vf = 0u;
                local_null = 1u;
            } else {
                const uint64_t h = tqex_gpu_store_internal::VNativeRowHash64Dev(sp, sym, slen);
                size_t slot = static_cast<size_t>(h) & cap_mask;
                bool found = false;
                for (;;) {
                    const uint32_t tag = d_ht_idx[slot];
                    if (tag == 0u) break;
                    if (d_ht_hash[slot] == h) {
                        const uint32_t lidx = tag - 1u;
                        const uint32_t loff = list_offsets[lidx];
                        const uint32_t llen = (list_lengths != nullptr)
                                                  ? list_lengths[lidx]
                                                  : ((list_offsets[lidx + 1u] >= loff)
                                                         ? (list_offsets[lidx + 1u] - loff)
                                                         : 0u);
                        const uint8_t *lptr =
                            (llen > 0u && list_data != nullptr) ? (list_data + loff) : nullptr;
                        bool eq = false;
                        if (sp.is_fsst != 0u) {
                            eq = FsstEqualsFlat(sp.ptr, 0u, sp.len, sym, slen, lptr, llen);
                        } else {
                            eq = (sp.len == llen) &&
                                 (llen == 0u ||
                                  tqex_gpu_store_internal::BytesEqUnaligned(sp.ptr, lptr, llen));
                        }
                        if (eq) {
                            found = true;
                            break;
                        }
                    }
                    slot = (slot + 1u) & cap_mask;
                }
                if (found) {
                    dst_bool[row] = (is_not_in != 0u) ? 0u : 1u;
                    vf = 1u;
                } else if (eff_list_has_null != 0u) {
                    dst_bool[row] = 0u;
                    vf = 0u;
                    local_null = 1u;
                } else {
                    dst_bool[row] = (is_not_in != 0u) ? 1u : 0u;
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

int32_t DispatchEmptyInList(uint64_t row_count, uint8_t eff_list_has_null, uint8_t is_not_in,
                            TqexTcrColumnView *dst_out, int32_t device_id) {
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TQEX_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    const uint8_t val = (eff_list_has_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
    const uint8_t vf = (eff_list_has_null != 0u) ? 0u : 1u;
    FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
        row_count, val, vf, static_cast<uint8_t *>(dst_out->data), dst_out->valid_bits);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst_out->row_count = row_count;
    dst_out->has_nulls = (eff_list_has_null != 0u) ? 1u : 0u;
    return TQEX_EXPR_OK;
}

// ===========================================================================
// 2. 2-Pass GPU Byte-Synthesizing `STRFTIME(DATE|TIMESTAMP, fmt_utf8)`
// ===========================================================================

enum StrftimeTokKind : uint8_t {
    kFmtLit = 0u,
    kFmtYear = 1u,      // %Y
    kFmtMonth = 2u,     // %m
    kFmtDay = 3u,       // %d
    kFmtHour = 4u,      // %H
    kFmtMinute = 5u,    // %M
    kFmtSecond = 6u,    // %S
    kFmtDoy = 7u,       // %j
    kFmtDowSun0 = 8u,   // %w
    kFmtDowMon1 = 9u,   // %u
    kFmtIsoWeek = 10u,  // %V
    kFmtWdayAbbr = 11u, // %a
    kFmtWdayFull = 12u, // %A
    kFmtMonAbbr = 13u,  // %b
    kFmtMonFull = 14u,  // %B
};

constexpr uint32_t kMaxFmtBytes = 256u;
constexpr uint32_t kMaxFmtTokens = 256u;

struct StrftimeToken {
    uint8_t kind;
    uint8_t lit_off;
    uint8_t lit_len;
};

struct StrftimeProg {
    uint16_t num_tokens;
    uint8_t needs_hms;
    uint8_t needs_iso_week;
    uint8_t lit_pool[kMaxFmtBytes];
    StrftimeToken tokens[kMaxFmtTokens];
};

inline bool CompileStrftimeFormat(const char *fmt, uint32_t fmt_len, StrftimeProg &out) {
    std::memset(&out, 0, sizeof(out));
    if (fmt_len > kMaxFmtBytes) return false;
    if (fmt_len > 0u && fmt == nullptr) return false;

    uint32_t lit_pos = 0u;
    uint32_t tok_cnt = 0u;
    auto push_lit_byte = [&](uint8_t b) -> bool {
        if (tok_cnt > 0u && out.tokens[tok_cnt - 1u].kind == kFmtLit &&
            out.tokens[tok_cnt - 1u].lit_len < 255u) {
            out.lit_pool[lit_pos++] = b;
            out.tokens[tok_cnt - 1u].lit_len += 1u;
            return true;
        }
        if (tok_cnt >= kMaxFmtTokens) return false;
        out.tokens[tok_cnt].kind = kFmtLit;
        out.tokens[tok_cnt].lit_off = static_cast<uint8_t>(lit_pos);
        out.tokens[tok_cnt].lit_len = 1u;
        out.lit_pool[lit_pos++] = b;
        ++tok_cnt;
        return true;
    };

    for (uint32_t i = 0u; i < fmt_len; ++i) {
        const uint8_t c = static_cast<uint8_t>(fmt[i]);
        if (c != static_cast<uint8_t>('%')) {
            if (!push_lit_byte(c)) return false;
            continue;
        }
        if (i + 1u >= fmt_len) return false; // Fail closed on trailing bare '%'
        const char spec = fmt[++i];
        if (spec == '%') {
            if (!push_lit_byte(static_cast<uint8_t>('%'))) return false;
            continue;
        }
        uint8_t kind = 0u;
        switch (spec) {
        case 'Y': kind = kFmtYear; break;
        case 'm': kind = kFmtMonth; break;
        case 'd': kind = kFmtDay; break;
        case 'H': kind = kFmtHour; out.needs_hms = 1u; break;
        case 'M': kind = kFmtMinute; out.needs_hms = 1u; break;
        case 'S': kind = kFmtSecond; out.needs_hms = 1u; break;
        case 'j': kind = kFmtDoy; break;
        case 'w': kind = kFmtDowSun0; break;
        case 'u': kind = kFmtDowMon1; break;
        case 'V': kind = kFmtIsoWeek; out.needs_iso_week = 1u; break;
        case 'a': kind = kFmtWdayAbbr; break;
        case 'A': kind = kFmtWdayFull; break;
        case 'b': kind = kFmtMonAbbr; break;
        case 'B': kind = kFmtMonFull; break;
        default:
            return false; // Fail closed on any unsupported specifier
        }
        if (tok_cnt >= kMaxFmtTokens) return false;
        out.tokens[tok_cnt++] = StrftimeToken{kind, 0u, 0u};
    }
    out.num_tokens = static_cast<uint16_t>(tok_cnt);
    return true;
}

__device__ __forceinline__ void CopyLitDev(uint8_t *dst, uint32_t &pos, const char *s,
                                           uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) dst[pos++] = static_cast<uint8_t>(s[i]);
}

__device__ __forceinline__ void Write2DigitsDev(uint8_t *dst, uint32_t &pos, uint32_t v) {
    dst[pos++] = static_cast<uint8_t>('0' + (v / 10u));
    dst[pos++] = static_cast<uint8_t>('0' + (v % 10u));
}

__device__ __forceinline__ void Write3DigitsDev(uint8_t *dst, uint32_t &pos, uint32_t v) {
    dst[pos++] = static_cast<uint8_t>('0' + (v / 100u));
    const uint32_t rem = v % 100u;
    dst[pos++] = static_cast<uint8_t>('0' + (rem / 10u));
    dst[pos++] = static_cast<uint8_t>('0' + (rem % 10u));
}

__device__ __forceinline__ uint32_t YearStrLenDev(int64_t year) {
    if (year >= 0LL && year < 10000LL) return 4u;
    uint32_t n = 0u;
    uint64_t mag = 0ULL;
    if (year < 0LL) {
        n = 1u; // '-'
        mag = static_cast<uint64_t>(-(year + 1LL)) + 1ULL;
    } else {
        mag = static_cast<uint64_t>(year);
    }
    do {
        ++n;
        mag /= 10ULL;
    } while (mag > 0ULL);
    return n;
}

__device__ __forceinline__ void WriteYearDev(uint8_t *dst, uint32_t &pos, int64_t year) {
    if (year >= 0LL && year < 10000LL) {
        const uint32_t y = static_cast<uint32_t>(year);
        dst[pos++] = static_cast<uint8_t>('0' + (y / 1000u));
        dst[pos++] = static_cast<uint8_t>('0' + ((y / 100u) % 10u));
        dst[pos++] = static_cast<uint8_t>('0' + ((y / 10u) % 10u));
        dst[pos++] = static_cast<uint8_t>('0' + (y % 10u));
        return;
    }
    uint64_t mag = 0ULL;
    if (year < 0LL) {
        dst[pos++] = static_cast<uint8_t>('-');
        mag = static_cast<uint64_t>(-(year + 1LL)) + 1ULL;
    } else {
        mag = static_cast<uint64_t>(year);
    }
    uint8_t tmp[24];
    uint32_t k = 0u;
    do {
        tmp[k++] = static_cast<uint8_t>('0' + (mag % 10ULL));
        mag /= 10ULL;
    } while (mag > 0ULL);
    while (k > 0u) dst[pos++] = tmp[--k];
}

__device__ __forceinline__ const char *WdayAbbrName(int32_t dow, uint32_t &len_out) {
    static constexpr const char *kNames[7] = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    len_out = 3u;
    return kNames[(dow >= 0 && dow < 7) ? dow : 0];
}

__device__ __forceinline__ const char *WdayFullName(int32_t dow, uint32_t &len_out) {
    static constexpr const char *kNames[7] = {"Sunday",   "Monday", "Tuesday", "Wednesday",
                                              "Thursday", "Friday", "Saturday"};
    static constexpr uint8_t kLens[7] = {6u, 6u, 7u, 9u, 8u, 6u, 8u};
    const int32_t idx = (dow >= 0 && dow < 7) ? dow : 0;
    len_out = kLens[idx];
    return kNames[idx];
}

__device__ __forceinline__ const char *MonthAbbrName(int32_t m, uint32_t &len_out) {
    static constexpr const char *kNames[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    len_out = 3u;
    return kNames[(m >= 1 && m <= 12) ? (m - 1) : 0];
}

__device__ __forceinline__ const char *MonthFullName(int32_t m, uint32_t &len_out) {
    static constexpr const char *kNames[12] = {"January",   "February", "March",    "April",
                                               "May",       "June",     "July",     "August",
                                               "September", "October",  "November", "December"};
    static constexpr uint8_t kLens[12] = {7u, 8u, 5u, 5u, 3u, 4u, 4u, 6u, 9u, 7u, 8u, 8u};
    const int32_t idx = (m >= 1 && m <= 12) ? (m - 1) : 0;
    len_out = kLens[idx];
    return kNames[idx];
}

template <bool kWrite>
__device__ inline uint32_t FormatTemporalRowDev(const StrftimeProg &prog, bool is_date,
                                                uint64_t raw_u64, uint8_t *dst_ptr) {
    int inf_kind = 0;
    const int64_t raw_i64 = static_cast<int64_t>(raw_u64);
    const int32_t raw_i32 = static_cast<int32_t>(raw_i64);
    if (is_date) {
        if (raw_i32 == INT32_MAX) inf_kind = 1;
        else if (raw_i32 == -INT32_MAX || raw_i32 == INT32_MIN) inf_kind = -1;
    } else {
        if (raw_i64 == INT64_MAX) inf_kind = 1;
        else if (raw_i64 == -INT64_MAX || raw_i64 == INT64_MIN) inf_kind = -1;
    }
    if (inf_kind != 0) {
        if constexpr (kWrite) {
            uint32_t pos = 0u;
            if (inf_kind < 0) CopyLitDev(dst_ptr, pos, "-infinity", 9u);
            else CopyLitDev(dst_ptr, pos, "infinity", 8u);
        }
        return (inf_kind < 0) ? 9u : 8u;
    }

    const int64_t days = is_date ? static_cast<int64_t>(raw_i32)
                                 : tqex_semantics::FloorDivI64(raw_i64, tqex_semantics::kMicrosPerDay);
    const tqex_semantics::CivilDateYMD c = tqex_semantics::CivilFromDays(days);
    const int32_t dow_sun0 = static_cast<int32_t>(tqex_semantics::FloorModI64(days + 4LL, 7LL));
    const int32_t dow_mon1 = (dow_sun0 == 0) ? 7 : dow_sun0;
    const uint32_t doy =
        static_cast<uint32_t>(days - tqex_semantics::DaysFromCivil(c.year, 1, 1) + 1LL);

    uint32_t hour = 0u;
    uint32_t minute = 0u;
    uint32_t second = 0u;
    if (!is_date && prog.needs_hms != 0u) {
        const int64_t tod_sec =
            tqex_semantics::FloorModI64(raw_i64, tqex_semantics::kMicrosPerDay) / 1000000LL;
        hour = static_cast<uint32_t>(tod_sec / 3600LL);
        const uint32_t rem = static_cast<uint32_t>(tod_sec % 3600LL);
        minute = rem / 60u;
        second = rem % 60u;
    }

    uint32_t iso_week = 1u;
    if (prog.needs_iso_week != 0u) {
        const int64_t mon0 = tqex_semantics::FloorModI64(days + 3LL, 7LL);
        const int64_t thu_days = days - mon0 + 3LL;
        const int64_t iso_year = tqex_semantics::CivilFromDays(thu_days).year;
        iso_week =
            static_cast<uint32_t>((thu_days - tqex_semantics::DaysFromCivil(iso_year, 1, 1)) / 7LL +
                                  1LL);
    }

    uint32_t pos = 0u;
    for (uint16_t t = 0u; t < prog.num_tokens; ++t) {
        const StrftimeToken tok = prog.tokens[t];
        switch (tok.kind) {
        case kFmtLit:
            if constexpr (kWrite) {
                for (uint32_t j = 0u; j < tok.lit_len; ++j) {
                    dst_ptr[pos++] = prog.lit_pool[tok.lit_off + j];
                }
            } else {
                pos += tok.lit_len;
            }
            break;
        case kFmtYear:
            if constexpr (kWrite) WriteYearDev(dst_ptr, pos, c.year);
            else pos += YearStrLenDev(c.year);
            break;
        case kFmtMonth:
            if constexpr (kWrite) Write2DigitsDev(dst_ptr, pos, static_cast<uint32_t>(c.month));
            else pos += 2u;
            break;
        case kFmtDay:
            if constexpr (kWrite) Write2DigitsDev(dst_ptr, pos, static_cast<uint32_t>(c.day));
            else pos += 2u;
            break;
        case kFmtHour:
            if constexpr (kWrite) Write2DigitsDev(dst_ptr, pos, hour);
            else pos += 2u;
            break;
        case kFmtMinute:
            if constexpr (kWrite) Write2DigitsDev(dst_ptr, pos, minute);
            else pos += 2u;
            break;
        case kFmtSecond:
            if constexpr (kWrite) Write2DigitsDev(dst_ptr, pos, second);
            else pos += 2u;
            break;
        case kFmtDoy:
            if constexpr (kWrite) Write3DigitsDev(dst_ptr, pos, doy);
            else pos += 3u;
            break;
        case kFmtDowSun0:
            if constexpr (kWrite) dst_ptr[pos++] = static_cast<uint8_t>('0' + dow_sun0);
            else pos += 1u;
            break;
        case kFmtDowMon1:
            if constexpr (kWrite) dst_ptr[pos++] = static_cast<uint8_t>('0' + dow_mon1);
            else pos += 1u;
            break;
        case kFmtIsoWeek:
            if constexpr (kWrite) Write2DigitsDev(dst_ptr, pos, iso_week);
            else pos += 2u;
            break;
        case kFmtWdayAbbr: {
            uint32_t n = 0u;
            const char *s = WdayAbbrName(dow_sun0, n);
            if constexpr (kWrite) CopyLitDev(dst_ptr, pos, s, n);
            else pos += n;
            break;
        }
        case kFmtWdayFull: {
            uint32_t n = 0u;
            const char *s = WdayFullName(dow_sun0, n);
            if constexpr (kWrite) CopyLitDev(dst_ptr, pos, s, n);
            else pos += n;
            break;
        }
        case kFmtMonAbbr: {
            uint32_t n = 0u;
            const char *s = MonthAbbrName(c.month, n);
            if constexpr (kWrite) CopyLitDev(dst_ptr, pos, s, n);
            else pos += n;
            break;
        }
        case kFmtMonFull: {
            uint32_t n = 0u;
            const char *s = MonthFullName(c.month, n);
            if constexpr (kWrite) CopyLitDev(dst_ptr, pos, s, n);
            else pos += n;
            break;
        }
        default:
            break;
        }
    }
    return pos;
}

__global__ __launch_bounds__(kBlockThreads) void StrftimePass1Kernel(
    tqex_expr::ExprDeviceCol col, StrftimeProg prog, uint64_t row_count, uint32_t *d_len_scratch,
    uint32_t *dst_lengths, uint64_t *dst_valid, uint32_t *d_any_null,
    unsigned long long *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_len_scratch[row_count] = 0u;

    const bool is_date = (col.dtype == TQEX_TCR_I32);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        uint32_t len = 0u;
        if (row < row_count) {
            uint64_t raw = 0ULL;
            bool in_valid = false;
            tqex_expr::LoadScalar64FromCol(col, row, raw, in_valid);
            if (in_valid) {
                len = FormatTemporalRowDev<false>(prog, is_date, raw, nullptr);
                vf = 1u;
                thread_bytes += static_cast<uint64_t>(len);
            } else {
                local_null = 1u;
            }
            d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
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
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

__global__ __launch_bounds__(kBlockThreads) void StrftimePass2Kernel(
    tqex_expr::ExprDeviceCol col, StrftimeProg prog, uint64_t row_count,
    const uint32_t *dst_offsets, uint8_t *dst_chars) {
    const bool is_date = (col.dtype == TQEX_TCR_I32);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         row < row_count; row += stride) {
        uint64_t raw = 0ULL;
        bool in_valid = false;
        tqex_expr::LoadScalar64FromCol(col, row, raw, in_valid);
        if (in_valid) {
            (void)FormatTemporalRowDev<true>(prog, is_date, raw, dst_chars + dst_offsets[row]);
        }
    }
}

// ===========================================================================
// 3. GPU `TRY_CAST(VARCHAR AS target)` (DuckDB 1.3.0 Parsing Semantics)
// ===========================================================================

__device__ __forceinline__ bool IsAsciiSpace(uint8_t c) {
    return c == static_cast<uint8_t>(' ') ||
           (c >= static_cast<uint8_t>(0x09u) && c <= static_cast<uint8_t>(0x0Du));
}

__device__ __forceinline__ bool IsAsciiDigit(uint8_t c) {
    return c >= static_cast<uint8_t>('0') && c <= static_cast<uint8_t>('9');
}

__device__ __forceinline__ uint8_t AsciiLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

__device__ __forceinline__ bool MatchCiLiteral(const uint8_t *s, uint32_t len, uint32_t pos,
                                               const char *lit, uint32_t lit_len) {
    if (pos + lit_len > len) return false;
    for (uint32_t i = 0u; i < lit_len; ++i) {
        if (AsciiLower(s[pos + i]) != static_cast<uint8_t>(lit[i])) return false;
    }
    return true;
}

// Exact DuckDB 1.3.0 TryCastStringBool(data, len, result, strict=false): no whitespace trimming.
__device__ inline bool ParseBoolDuckDB(const uint8_t *s, uint32_t len, uint64_t &out) {
    switch (len) {
    case 1u: {
        const uint8_t c = AsciiLower(s[0]);
        if (c == 't' || c == 'y' || c == '1') {
            out = 1ULL;
            return true;
        }
        if (c == 'f' || c == 'n' || c == '0') {
            out = 0ULL;
            return true;
        }
        return false;
    }
    case 2u:
        if (AsciiLower(s[0]) == 'n' && AsciiLower(s[1]) == 'o') {
            out = 0ULL;
            return true;
        }
        return false;
    case 3u:
        if (AsciiLower(s[0]) == 'y' && AsciiLower(s[1]) == 'e' && AsciiLower(s[2]) == 's') {
            out = 1ULL;
            return true;
        }
        return false;
    case 4u:
        if (MatchCiLiteral(s, len, 0u, "true", 4u)) {
            out = 1ULL;
            return true;
        }
        return false;
    case 5u:
        if (MatchCiLiteral(s, len, 0u, "false", 5u)) {
            out = 0ULL;
            return true;
        }
        return false;
    default:
        return false;
    }
}

// Shared exact decimal-digit-stream parser used by DECIMAL64 and integer decimal fallback.
// Parses [+-]? digits [._digits]* [eE [+-]? digits] (already trimmed).
struct ParsedDecNumber {
    bool neg;
    uint8_t digs[40];
    uint32_t ndig;
    bool has_extra_nonzero;
    int64_t int_pos; // value = 0.(digs[0..ndig-1]) * 10^int_pos
};

__device__ inline bool ParseDecStream(const uint8_t *s, uint32_t len, ParsedDecNumber &out) {
    out.neg = false;
    out.ndig = 0u;
    out.has_extra_nonzero = false;
    out.int_pos = 0LL;

    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    uint32_t end = len;
    while (end > p && IsAsciiSpace(s[end - 1u])) --end;
    if (p >= end) return false;

    if (s[p] == static_cast<uint8_t>('-')) {
        out.neg = true;
        ++p;
    } else if (s[p] == static_cast<uint8_t>('+')) {
        ++p;
    }
    if (p >= end) return false;

    bool seen_digit = false;
    bool seen_dot = false;
    bool prev_underscore = false;
    bool prev_digit = false;
    int64_t int_digits = 0LL;
    int64_t leading_frac_zeros = 0LL;

    while (p < end) {
        const uint8_t c = s[p];
        if (IsAsciiDigit(c)) {
            const uint8_t d = static_cast<uint8_t>(c - static_cast<uint8_t>('0'));
            seen_digit = true;
            prev_underscore = false;
            prev_digit = true;
            if (!seen_dot) {
                if (out.ndig > 0u || d != 0u) {
                    ++int_digits;
                    if (out.ndig < 40u) {
                        out.digs[out.ndig++] = d;
                    } else if (d != 0u) {
                        out.has_extra_nonzero = true;
                    }
                }
            } else {
                if (out.ndig == 0u && d == 0u) {
                    ++leading_frac_zeros;
                } else {
                    if (out.ndig < 40u) {
                        out.digs[out.ndig++] = d;
                    } else if (d != 0u) {
                        out.has_extra_nonzero = true;
                    }
                }
            }
            ++p;
        } else if (c == static_cast<uint8_t>('_')) {
            if (!prev_digit || prev_underscore) return false;
            prev_underscore = true;
            prev_digit = false;
            ++p;
        } else if (c == static_cast<uint8_t>('.')) {
            if (seen_dot || prev_underscore) return false;
            seen_dot = true;
            prev_digit = false;
            ++p;
        } else if (c == static_cast<uint8_t>('e') || c == static_cast<uint8_t>('E')) {
            if (!seen_digit || prev_underscore) return false;
            ++p;
            break;
        } else {
            return false;
        }
    }
    if (!seen_digit || prev_underscore) return false;

    int64_t exp_val = 0LL;
    if (p < end) {
        bool exp_neg = false;
        if (s[p] == static_cast<uint8_t>('-')) {
            exp_neg = true;
            ++p;
        } else if (s[p] == static_cast<uint8_t>('+')) {
            ++p;
        }
        if (p >= end || !IsAsciiDigit(s[p])) return false;
        while (p < end && IsAsciiDigit(s[p])) {
            const int64_t d = static_cast<int64_t>(s[p] - static_cast<uint8_t>('0'));
            if (exp_val < 1000000LL) exp_val = exp_val * 10LL + d;
            ++p;
        }
        if (p != end) return false;
        if (exp_neg) exp_val = -exp_val;
    } else if (s[end - 1u] == static_cast<uint8_t>('e') ||
               s[end - 1u] == static_cast<uint8_t>('E')) {
        return false;
    }

    if (out.ndig == 0u) {
        out.int_pos = 0LL;
        return true;
    }
    out.int_pos = (int_digits > 0LL ? int_digits : -leading_frac_zeros) + exp_val;
    return true;
}

__device__ inline bool ParseDecimal64DuckDB(const uint8_t *s, uint32_t len, int32_t width,
                                            int32_t scale, uint8_t dst_dt, uint64_t &out) {
    ParsedDecNumber num{};
    if (!ParseDecStream(s, len, num)) return false;
    if (num.ndig == 0u) {
        out = 0ULL;
        return true;
    }
    const int64_t keep = num.int_pos + static_cast<int64_t>(scale);
    if (keep < 0LL) {
        out = 0ULL;
        return true;
    }
    if (keep > static_cast<int64_t>(width) + 1LL) return false;

    uint64_t acc = 0ULL;
    const uint32_t ku = static_cast<uint32_t>(keep);
    for (uint32_t i = 0u; i < ku; ++i) {
        const uint8_t d = (i < num.ndig) ? num.digs[i] : 0u;
        if (acc > (UINT64_MAX - d) / 10ULL) return false;
        acc = acc * 10ULL + static_cast<uint64_t>(d);
    }
    const uint8_t next_d = (ku < num.ndig) ? num.digs[ku] : 0u;
    if (next_d >= 5u) {
        if (acc == UINT64_MAX) return false;
        ++acc;
    }
    const uint64_t max_lim = tqex_semantics::Pow10U64(static_cast<uint32_t>(width));
    if (acc >= max_lim) return false;

    const int64_t sval = num.neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc);
    if (sval < tqex_expr::SignedMinFor(dst_dt) || sval > tqex_expr::SignedMaxFor(dst_dt)) {
        return false;
    }
    out = static_cast<uint64_t>(sval);
    return true;
}

__device__ inline bool ParseIntDuckDB(const uint8_t *s, uint32_t len, uint8_t dst_dt,
                                      uint64_t &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    uint32_t end = len;
    while (end > p && IsAsciiSpace(s[end - 1u])) --end;
    if (p >= end) return false;

    const bool is_signed = tqex_expr::IsSignedIntDType(dst_dt);
    const uint64_t umax = tqex_expr::UnsignedMaxFor(dst_dt);
    const int64_t smin = tqex_expr::SignedMinFor(dst_dt);
    const int64_t smax = tqex_expr::SignedMaxFor(dst_dt);
    const uint64_t smin_mag = static_cast<uint64_t>(-(smin + 1LL)) + 1ULL;

    bool neg = false;
    if (s[p] == static_cast<uint8_t>('-')) {
        neg = true;
        ++p;
    } else if (s[p] == static_cast<uint8_t>('+')) {
        ++p;
    }
    if (p >= end) return false;

    // Fast path for 0x / 0b integer literals.
    if (!neg && (end - p) >= 3u && s[p] == static_cast<uint8_t>('0') &&
        (s[p + 1u] == static_cast<uint8_t>('x') || s[p + 1u] == static_cast<uint8_t>('X') ||
         s[p + 1u] == static_cast<uint8_t>('b') || s[p + 1u] == static_cast<uint8_t>('B'))) {
        const bool is_hex =
            (s[p + 1u] == static_cast<uint8_t>('x') || s[p + 1u] == static_cast<uint8_t>('X'));
        const uint64_t base = is_hex ? 16ULL : 2ULL;
        const uint64_t lim = is_signed ? static_cast<uint64_t>(smax) : umax;
        p += 2u;
        uint64_t acc = 0ULL;
        bool seen = false;
        bool prev_us = false;
        for (; p < end; ++p) {
            const uint8_t c = s[p];
            if (c == static_cast<uint8_t>('_')) {
                if (!seen || prev_us) return false;
                prev_us = true;
                continue;
            }
            uint64_t d = 0ULL;
            if (IsAsciiDigit(c)) {
                d = static_cast<uint64_t>(c - static_cast<uint8_t>('0'));
            } else if (is_hex && AsciiLower(c) >= 'a' && AsciiLower(c) <= 'f') {
                d = 10ULL + static_cast<uint64_t>(AsciiLower(c) - static_cast<uint8_t>('a'));
            } else {
                return false;
            }
            if (d >= base || acc > (lim - d) / base) return false;
            acc = acc * base + d;
            seen = true;
            prev_us = false;
        }
        if (!seen || prev_us) return false;
        out = acc;
        return true;
    }

    // Fast pure-integer decimal loop; falls through to decimal-rounded parser on '.' or 'e'/'E'.
    uint32_t q = p;
    uint64_t acc = 0ULL;
    bool seen = false;
    bool prev_us = false;
    bool hit_dec_or_exp = false;
    const uint64_t lim = is_signed ? (neg ? smin_mag : static_cast<uint64_t>(smax)) : umax;
    for (; q < end; ++q) {
        const uint8_t c = s[q];
        if (IsAsciiDigit(c)) {
            const uint64_t d = static_cast<uint64_t>(c - static_cast<uint8_t>('0'));
            if (acc > (lim - d) / 10ULL) {
                hit_dec_or_exp = true;
                break;
            }
            acc = acc * 10ULL + d;
            seen = true;
            prev_us = false;
        } else if (c == static_cast<uint8_t>('_')) {
            if (!seen || prev_us) return false;
            prev_us = true;
        } else if (c == static_cast<uint8_t>('.') || c == static_cast<uint8_t>('e') ||
                   c == static_cast<uint8_t>('E')) {
            hit_dec_or_exp = true;
            break;
        } else {
            return false;
        }
    }

    if (!hit_dec_or_exp) {
        if (!seen || prev_us) return false;
        if (!is_signed) {
            if (neg && acc != 0ULL) return false;
            out = acc;
            return true;
        }
        if (neg) {
            if (acc == smin_mag) {
                out = static_cast<uint64_t>(smin);
            } else {
                out = static_cast<uint64_t>(-static_cast<int64_t>(acc));
            }
        } else {
            out = acc;
        }
        return true;
    }

    // DuckDB 1.3.0 IntegerDecimalCastOperation fallback (rounds half-away-from-zero).
    ParsedDecNumber num{};
    if (!ParseDecStream(s, len, num)) return false;
    if (!is_signed && num.neg) return false;
    if (num.ndig == 0u || num.int_pos < 0LL) {
        out = 0ULL;
        return true;
    }
    if (num.int_pos > 20LL) return false;
    uint64_t mag = 0ULL;
    const uint32_t ku = static_cast<uint32_t>(num.int_pos);
    for (uint32_t i = 0u; i < ku; ++i) {
        const uint8_t d = (i < num.ndig) ? num.digs[i] : 0u;
        if (mag > (lim - d) / 10ULL) return false;
        mag = mag * 10ULL + static_cast<uint64_t>(d);
    }
    const uint8_t next_d = (ku < num.ndig) ? num.digs[ku] : 0u;
    if (next_d >= 5u) {
        if (mag >= lim) return false;
        ++mag;
    }
    if (!is_signed) {
        if (num.neg && mag != 0ULL) return false;
        out = mag;
        return true;
    }
    if (num.neg) {
        if (mag == smin_mag) {
            out = static_cast<uint64_t>(smin);
        } else {
            out = static_cast<uint64_t>(-static_cast<int64_t>(mag));
        }
    } else {
        out = mag;
    }
    return true;
}

__device__ inline bool ParseFloatDuckDB(const uint8_t *s, uint32_t len, bool is_f32,
                                        uint64_t &out) {
    uint32_t p = 0u;
    while (p < len && IsAsciiSpace(s[p])) ++p;
    uint32_t end = len;
    while (end > p && IsAsciiSpace(s[end - 1u])) --end;
    if (p >= end) return false;

    bool neg = false;
    if (s[p] == static_cast<uint8_t>('-')) {
        neg = true;
        ++p;
    } else if (s[p] == static_cast<uint8_t>('+')) {
        ++p;
    }
    if (p >= end) return false;

    const uint32_t rem = end - p;
    if ((rem == 3u && MatchCiLiteral(s, end, p, "inf", 3u)) ||
        (rem == 8u && MatchCiLiteral(s, end, p, "infinity", 8u))) {
        if (is_f32) {
            out = neg ? 0xFF800000ULL : 0x7F800000ULL;
        } else {
            out = neg ? 0xFFF0000000000000ULL : 0x7FF0000000000000ULL;
        }
        return true;
    }
    if (rem == 3u && MatchCiLiteral(s, end, p, "nan", 3u)) {
        out = is_f32 ? 0x7FC00000ULL : 0x7FF8000000000000ULL;
        return true;
    }

    ParsedDecNumber num{};
    if (!ParseDecStream(s, len, num)) return false;
    if (num.ndig == 0u) {
        if (is_f32) out = num.neg ? 0x80000000ULL : 0ULL;
        else out = num.neg ? 0x8000000000000000ULL : 0ULL;
        return true;
    }

    if (num.int_pos > 310LL) {
        if (is_f32) out = num.neg ? 0xFF800000ULL : 0x7F800000ULL;
        else out = num.neg ? 0xFFF0000000000000ULL : 0x7FF0000000000000ULL;
        return true;
    }
    if (num.int_pos < -325LL) {
        if (is_f32) out = num.neg ? 0x80000000ULL : 0ULL;
        else out = num.neg ? 0x8000000000000000ULL : 0ULL;
        return true;
    }

    const uint32_t take = (num.ndig <= 19u) ? num.ndig : 19u;
    uint64_t mant = 0ULL;
    for (uint32_t i = 0u; i < take; ++i) {
        mant = mant * 10ULL + static_cast<uint64_t>(num.digs[i]);
    }
    if (num.ndig > 19u && num.digs[19] >= 5u && mant < UINT64_MAX) {
        ++mant;
    }

    int64_t exp10 = num.int_pos - static_cast<int64_t>(take);
    static constexpr double kExactPow10[23] = {
        1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    double val = static_cast<double>(mant);
    if (exp10 > 0LL) {
        while (exp10 > 22LL) {
            val *= 1e22;
            exp10 -= 22LL;
        }
        val *= kExactPow10[exp10];
    } else if (exp10 < 0LL) {
        int64_t e = -exp10;
        while (e > 22LL) {
            val /= 1e22;
            e -= 22LL;
        }
        val /= kExactPow10[e];
    }
    if (num.neg) val = -val;
    if (is_f32) {
        out = static_cast<uint64_t>(tqex_semantics::FloatToBits(static_cast<float>(val)));
    } else {
        out = tqex_semantics::DoubleToBits(val);
    }
    return true;
}

__device__ inline bool ParseDoubleDigitDev(const uint8_t *s, uint32_t len, uint32_t &pos,
                                           int32_t &res) {
    if (pos >= len || !IsAsciiDigit(s[pos])) return false;
    res = static_cast<int32_t>(s[pos++] - static_cast<uint8_t>('0'));
    if (pos < len && IsAsciiDigit(s[pos])) {
        res = res * 10 + static_cast<int32_t>(s[pos++] - static_cast<uint8_t>('0'));
    }
    return true;
}

// Parses DuckDB 1.3.0 date prefix; sets `special_kind` (-1=-inf, +1=+inf, 2=epoch, 0=normal).
__device__ inline bool ParseDatePrefixDuckDB(const uint8_t *s, uint32_t len, uint32_t &pos,
                                             int32_t &days_out, int &special_kind) {
    pos = 0u;
    special_kind = 0;
    while (pos < len && IsAsciiSpace(s[pos])) ++pos;
    if (pos >= len) return false;

    bool yearneg = false;
    if (s[pos] == static_cast<uint8_t>('-')) {
        yearneg = true;
        ++pos;
        if (pos >= len) return false;
    }
    if (!IsAsciiDigit(s[pos])) {
        if (MatchCiLiteral(s, len, pos, "infinity", 8u)) {
            pos += 8u;
            special_kind = yearneg ? -1 : 1;
            days_out = yearneg ? -INT32_MAX : INT32_MAX;
        } else if (!yearneg && MatchCiLiteral(s, len, pos, "epoch", 5u)) {
            pos += 5u;
            special_kind = 2;
            days_out = 0;
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(s[pos])) ++pos;
        return pos == len;
    }

    int64_t year = 0LL;
    while (pos < len && IsAsciiDigit(s[pos])) {
        if (year >= 100000000LL) return false;
        year = year * 10LL + static_cast<int64_t>(s[pos++] - static_cast<uint8_t>('0'));
    }
    if (yearneg) year = -year;
    if (pos >= len) return false;

    const uint8_t sep = s[pos++];
    if (sep != static_cast<uint8_t>('-') && sep != static_cast<uint8_t>('/') &&
        sep != static_cast<uint8_t>(' ') && sep != static_cast<uint8_t>('\\')) {
        return false;
    }
    int32_t month = 0;
    if (!ParseDoubleDigitDev(s, len, pos, month)) return false;
    if (pos >= len || s[pos++] != sep) return false;
    int32_t day = 0;
    if (!ParseDoubleDigitDev(s, len, pos, day)) return false;

    if (len - pos >= 5u && IsAsciiSpace(s[pos]) && s[pos + 1u] == static_cast<uint8_t>('(') &&
        AsciiLower(s[pos + 2u]) == 'b' && AsciiLower(s[pos + 3u]) == 'c' &&
        s[pos + 4u] == static_cast<uint8_t>(')')) {
        if (yearneg || year == 0LL) return false;
        year = -year + 1LL;
        pos += 5u;
    }
    if (pos < len && IsAsciiDigit(s[pos])) return false;

    return tqex_semantics::MakeDateChecked(year, static_cast<int64_t>(month),
                                           static_cast<int64_t>(day), days_out);
}

__device__ inline bool ParseDateDuckDB(const uint8_t *s, uint32_t len, uint64_t &out) {
    uint32_t pos = 0u;
    int32_t days = 0;
    int special = 0;
    if (!ParseDatePrefixDuckDB(s, len, pos, days, special)) return false;
    out = static_cast<uint64_t>(static_cast<int64_t>(days));
    return true;
}

__device__ inline bool ParseTimestampDuckDB(const uint8_t *s, uint32_t len, uint64_t &out) {
    uint32_t pos = 0u;
    int32_t days = 0;
    int special = 0;
    if (!ParseDatePrefixDuckDB(s, len, pos, days, special)) return false;
    if (special != 0) {
        if (special == 1) out = static_cast<uint64_t>(INT64_MAX);
        else if (special == -1) out = static_cast<uint64_t>(-INT64_MAX);
        else out = 0ULL;
        return true;
    }

    int64_t base_us = 0LL;
    if (!tqex_semantics::CheckedMulI64(static_cast<int64_t>(days), tqex_semantics::kMicrosPerDay,
                                       base_us)) {
        return false;
    }

    if (pos == len) {
        if (base_us >= INT64_MAX || base_us <= -INT64_MAX) return false;
        out = static_cast<uint64_t>(base_us);
        return true;
    }

    const uint8_t tsep = s[pos];
    if (tsep == static_cast<uint8_t>(' ') || tsep == static_cast<uint8_t>('T') ||
        tsep == static_cast<uint8_t>('t')) {
        ++pos;
        if (tsep == static_cast<uint8_t>(' ')) {
            while (pos < len && IsAsciiSpace(s[pos])) ++pos;
            if (pos == len) {
                if (base_us >= INT64_MAX || base_us <= -INT64_MAX) return false;
                out = static_cast<uint64_t>(base_us);
                return true;
            }
        }
    } else {
        while (pos < len && IsAsciiSpace(s[pos])) ++pos;
        if (pos == len) {
            if (base_us >= INT64_MAX || base_us <= -INT64_MAX) return false;
            out = static_cast<uint64_t>(base_us);
            return true;
        }
        return false;
    }

    int32_t hh = 0;
    int32_t mm = 0;
    int32_t ss = 0;
    int32_t frac_us = 0;
    if (!ParseDoubleDigitDev(s, len, pos, hh)) return false;
    if (pos >= len || s[pos++] != static_cast<uint8_t>(':')) return false;
    if (!ParseDoubleDigitDev(s, len, pos, mm)) return false;
    if (pos < len && s[pos] == static_cast<uint8_t>(':')) {
        ++pos;
        if (!ParseDoubleDigitDev(s, len, pos, ss)) return false;
        if (pos < len && s[pos] == static_cast<uint8_t>('.')) {
            ++pos;
            if (pos >= len || !IsAsciiDigit(s[pos])) return false;
            int32_t mult = 100000;
            while (pos < len && IsAsciiDigit(s[pos])) {
                const int32_t d = static_cast<int32_t>(s[pos++] - static_cast<uint8_t>('0'));
                if (mult > 0) {
                    frac_us += d * mult;
                    mult /= 10;
                }
            }
        }
    }

    int64_t time_us = 0LL;
    if (hh == 24 && mm == 0 && ss == 0 && frac_us == 0) {
        time_us = tqex_semantics::kMicrosPerDay;
    } else if (hh >= 0 && hh <= 23 && mm >= 0 && mm <= 59 && ss >= 0 && ss <= 59) {
        time_us = (static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mm) * 60LL +
                   static_cast<int64_t>(ss)) *
                      1000000LL +
                  static_cast<int64_t>(frac_us);
    } else {
        return false;
    }

    int64_t total_us = 0LL;
    if (!tqex_semantics::CheckedAddI64(base_us, time_us, total_us)) return false;

    if (pos < len) {
        if (s[pos] == static_cast<uint8_t>('Z') || s[pos] == static_cast<uint8_t>('z')) {
            ++pos;
        } else if (s[pos] == static_cast<uint8_t>('+') || s[pos] == static_cast<uint8_t>('-')) {
            const bool neg_off = (s[pos++] == static_cast<uint8_t>('-'));
            int32_t oh = 0;
            int32_t om = 0;
            int32_t os = 0;
            if (!ParseDoubleDigitDev(s, len, pos, oh) || oh > 15) return false;
            if (pos < len && s[pos] == static_cast<uint8_t>(':')) {
                ++pos;
                if (!ParseDoubleDigitDev(s, len, pos, om) || om > 59) return false;
                if (pos < len && s[pos] == static_cast<uint8_t>(':')) {
                    ++pos;
                    if (!ParseDoubleDigitDev(s, len, pos, os) || os > 59) return false;
                }
            } else if (pos + 1u < len && IsAsciiDigit(s[pos]) && IsAsciiDigit(s[pos + 1u])) {
                om = static_cast<int32_t>(s[pos] - '0') * 10 +
                     static_cast<int32_t>(s[pos + 1u] - '0');
                pos += 2u;
                if (om > 59) return false;
            }
            int64_t delta =
                (static_cast<int64_t>(oh) * 3600LL + static_cast<int64_t>(om) * 60LL +
                 static_cast<int64_t>(os)) *
                1000000LL;
            if (neg_off) delta = -delta;
            if (!tqex_semantics::CheckedSubI64(total_us, delta, total_us)) return false;
        } else if (s[pos] == static_cast<uint8_t>(' ')) {
            uint32_t sp_pos = pos;
            while (sp_pos < len && IsAsciiSpace(s[sp_pos])) ++sp_pos;
            if (sp_pos < len) {
                if (MatchCiLiteral(s, len, sp_pos, "utc", 3u)) {
                    pos = sp_pos + 3u;
                } else {
                    return false;
                }
            } else {
                pos = sp_pos;
            }
        } else {
            return false;
        }
        while (pos < len && IsAsciiSpace(s[pos])) ++pos;
        if (pos != len) return false;
    }

    if (total_us >= INT64_MAX || total_us <= -INT64_MAX) return false;
    out = static_cast<uint64_t>(total_us);
    return true;
}

// Streaming FSST decode into a bounded 192-byte stack buffer (trimming leading spaces unless
// `preserve_ws` is set for BOOL). Returns false if non-whitespace payload exceeds 192 bytes.
__device__ inline bool DecodeFsstForTryCast(const uint8_t *cbytes, uint32_t clen,
                                            const uint64_t *sym, const uint8_t *slen,
                                            bool preserve_ws, uint8_t *buf, uint32_t cap,
                                            uint32_t &out_len) {
    out_len = 0u;
    bool skipping_lead = !preserve_ws;
    bool hit_cap = false;

    auto emit_byte = [&](uint8_t b) -> bool {
        if (skipping_lead) {
            if (IsAsciiSpace(b)) return true;
            skipping_lead = false;
        }
        if (!hit_cap) {
            if (out_len < cap) {
                buf[out_len++] = b;
                return true;
            }
            hit_cap = true;
        }
        return !preserve_ws && IsAsciiSpace(b);
    };

    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (!emit_byte(cbytes[i + 1u])) return false;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                if (!emit_byte(static_cast<uint8_t>(w & 0xFFu))) return false;
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return true;
}

__device__ inline bool EvalTryCastOneStr(const uint8_t *ptr, uint32_t len, int32_t target_kind,
                                         int32_t dec_width, int32_t dec_scale, uint8_t out_dtype,
                                         uint64_t &val_out) {
    if (len == 0u || ptr == nullptr) return false;
    switch (target_kind) {
    case TQEX_TRYCAST_BOOL:
        return ParseBoolDuckDB(ptr, len, val_out);
    case TQEX_TRYCAST_I8:
    case TQEX_TRYCAST_I16:
    case TQEX_TRYCAST_I32:
    case TQEX_TRYCAST_I64:
    case TQEX_TRYCAST_U8:
    case TQEX_TRYCAST_U16:
    case TQEX_TRYCAST_U32:
    case TQEX_TRYCAST_U64:
        return ParseIntDuckDB(ptr, len, out_dtype, val_out);
    case TQEX_TRYCAST_F32:
        return ParseFloatDuckDB(ptr, len, true, val_out);
    case TQEX_TRYCAST_F64:
        return ParseFloatDuckDB(ptr, len, false, val_out);
    case TQEX_TRYCAST_DATE:
        return ParseDateDuckDB(ptr, len, val_out);
    case TQEX_TRYCAST_TIMESTAMP:
        return ParseTimestampDuckDB(ptr, len, val_out);
    case TQEX_TRYCAST_DECIMAL64:
        return ParseDecimal64DuckDB(ptr, len, dec_width, dec_scale, out_dtype, val_out);
    default:
        return false;
    }
}

__global__ __launch_bounds__(kBlockThreads) void EvalTryCastVarcharKernel(
    VarcharSrcDev src, uint64_t row_count, int32_t target_kind, int32_t dec_width,
    int32_t dec_scale, uint8_t out_dtype, void *dst_data, uint64_t *dst_valid,
    uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool preserve_ws = (target_kind == TQEX_TRYCAST_BOOL);
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVarcharSrcRowDev(src, row, sym, slen);
            uint64_t out_val = 0ULL;
            bool ok = false;
            if (sp.is_null == 0u && sp.len > 0u) {
                if (sp.is_fsst != 0u) {
                    uint8_t dec_buf[192];
                    uint32_t dec_len = 0u;
                    if (DecodeFsstForTryCast(sp.ptr, sp.len, sym, slen, preserve_ws, dec_buf,
                                             sizeof(dec_buf), dec_len)) {
                        ok = EvalTryCastOneStr(dec_buf, dec_len, target_kind, dec_width, dec_scale,
                                               out_dtype, out_val);
                    }
                } else {
                    ok = EvalTryCastOneStr(sp.ptr, sp.len, target_kind, dec_width, dec_scale,
                                           out_dtype, out_val);
                }
            }
            if (ok) {
                tqex_expr::StoreScalar64ToCol(dst_data, out_dtype, row, out_val);
                vf = 1u;
            } else {
                tqex_expr::StoreScalar64ToCol(dst_data, out_dtype, row, 0ULL);
                vf = 0u;
                local_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

} // namespace
} // namespace tqex_expr_ext

// ===========================================================================
// Pure-C Exported Entrypoints
// ===========================================================================

extern "C" int32_t tqex_expr_eval_in_list_v1(const TqexTcrColumnView *col,
                                             const TqexTcrColumnView *list_col,
                                             uint8_t list_has_null, uint8_t is_not_in,
                                             TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_expr_ext;

    if (!col || !dst_out) return TQEX_EXPR_ERR_INVALID_ARG;
    if (dst_out->dtype != TQEX_TCR_BOOL) return TQEX_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_EXPR_ERR_UNSUPPORTED;
    if (!tqex_expr::IsValidDType(static_cast<uint8_t>(col->dtype))) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    const uint64_t row_count = col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != row_count) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    if (row_count > 0ULL && !dst_out->data) return TQEX_EXPR_ERR_INVALID_ARG;

    if (list_col != nullptr) {
        if (list_col->storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_EXPR_ERR_UNSUPPORTED;
        if (list_col->dtype != col->dtype) return TQEX_EXPR_ERR_INVALID_ARG;
        if (list_col->row_count > 0ULL) {
            if (list_col->dtype == TQEX_TCR_VARCHAR) {
                if (!list_col->offsets || (list_col->byte_count > 0ULL && !list_col->data)) {
                    return TQEX_EXPR_ERR_INVALID_ARG;
                }
            } else if (!list_col->data) {
                return TQEX_EXPR_ERR_INVALID_ARG;
            }
        }
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_EXPR_OK) return dev_rc;

    if (row_count == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TQEX_EXPR_OK;
    }

    const uint64_t list_count = (list_col != nullptr) ? list_col->row_count : 0ULL;
    if (list_count == 0ULL) {
        return DispatchEmptyInList(row_count, list_has_null != 0u ? 1u : 0u, is_not_in, dst_out,
                                   device_id);
    }
    if (list_count >= kMaxU32) return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;

    // --- Path C: VARCHAR IN / NOT IN ---
    if (col->dtype == TQEX_TCR_VARCHAR) {
        std::vector<std::shared_ptr<void>> pins;
        VarcharSrcDev col_src{};
        const int32_t rrc = ResolveVarcharSrc(*col, device_id, pins, col_src);
        if (rrc != TQEX_EXPR_OK) return rrc;

        size_t cap_min = 0u;
        if (MulOverflow(static_cast<size_t>(list_count), 2u, &cap_min)) {
            return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const size_t cap = NextPow2(cap_min);
        size_t need = 0u;
        if (!AddAlignedCount(need, cap, sizeof(uint32_t)) ||
            !AddAlignedCount(need, cap, sizeof(uint64_t)) ||
            !AddAlignedBytes(need, sizeof(uint32_t) * 4u)) {
            return TQEX_EXPR_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_ht_idx = ba.Alloc<uint32_t>(cap);
        uint64_t *d_ht_hash = ba.Alloc<uint64_t>(cap);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
        if (!d_ht_idx || !d_ht_hash || !d_meta) return TQEX_EXPR_ERR_DEVICE_ALLOC;

        if (HipFail(hipMemsetAsync(d_ht_idx, 0, cap * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }

        BuildVarcharInHashKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(list_col->data), list_col->offsets, list_col->lengths,
            list_col->valid_bits, list_count, d_ht_idx, d_ht_hash, cap - 1u, d_meta);
        if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }
        const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
        const uint32_t num_non_null = h_meta[1];
        if (num_non_null == 0u) {
            const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
            const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
            FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                row_count, val, vf, static_cast<uint8_t *>(dst_out->data), dst_out->valid_bits);
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = row_count;
            dst_out->has_nulls = eff_null;
            return TQEX_EXPR_OK;
        }

        EvalVarcharInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            col_src, row_count, static_cast<const uint8_t *>(list_col->data), list_col->offsets,
            list_col->lengths, d_ht_idx, d_ht_hash, cap - 1u, eff_null, is_not_in,
            static_cast<uint8_t *>(dst_out->data), dst_out->valid_bits, &d_meta[2]);
        if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
        return TQEX_EXPR_OK;
    }

    // --- Path B: I128 IN / NOT IN ---
    if (col->dtype == TQEX_TCR_I128) {
        if (col->storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_EXPR_ERR_UNSUPPORTED;
        if (!col->data) return TQEX_EXPR_ERR_INVALID_ARG;

        size_t cap_min = 0u;
        if (MulOverflow(static_cast<size_t>(list_count), 2u, &cap_min)) {
            return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
        }
        const size_t cap = NextPow2(cap_min);
        size_t need = 0u;
        if (!AddAlignedCount(need, cap, sizeof(uint32_t)) ||
            !AddAlignedBytes(need, sizeof(uint32_t) * 4u)) {
            return TQEX_EXPR_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_ht_idx = ba.Alloc<uint32_t>(cap);
        uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
        if (!d_ht_idx || !d_meta) return TQEX_EXPR_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_ht_idx, 0, cap * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }

        BuildI128InHashKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
            static_cast<const TqexTcrI128 *>(list_col->data), list_col->valid_bits, list_count,
            d_ht_idx, cap - 1u, d_meta);
        if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }
        const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
        if (h_meta[1] == 0u) {
            const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
            const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
            FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                row_count, val, vf, static_cast<uint8_t *>(dst_out->data), dst_out->valid_bits);
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
            dst_out->row_count = row_count;
            dst_out->has_nulls = eff_null;
            return TQEX_EXPR_OK;
        }

        EvalI128InListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            static_cast<const TqexTcrI128 *>(col->data), col->valid_bits, row_count,
            static_cast<const TqexTcrI128 *>(list_col->data), d_ht_idx, cap - 1u, eff_null,
            is_not_in, static_cast<uint8_t *>(dst_out->data), dst_out->valid_bits, &d_meta[2]);
        if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

        if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
        return TQEX_EXPR_OK;
    }

    // --- Path A: Fixed-width 64-bit types (BOOL, I8..I64, U8..U64, F32, F64) ---
    std::vector<std::shared_ptr<void>> pins;
    tqex_expr::ExprDeviceCol col_dc{};
    const int32_t rrc = tqex_expr::ResolveDeviceCol(*col, row_count, device_id, pins, col_dc);
    if (rrc != TQEX_EXPR_OK) return rrc;
    if (col->storage_kind == TQEX_TCR_STORAGE_FLAT && !col->data) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    const tqex_expr::ExprDeviceCol list_dc = tqex_expr::MakeDeviceCol(*list_col);

    size_t sort_temp = 0u;
    if (HipFail(tqex_tcr_prim::RadixSortKeys(nullptr, sort_temp,
                                             static_cast<const uint64_t *>(nullptr),
                                             static_cast<uint64_t *>(nullptr),
                                             static_cast<size_t>(list_count), false, nullptr))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    const size_t sort_temp_alloc = AlignUp(sort_temp == 0u ? kScratchAlign : sort_temp);

    size_t need = 0u;
    if (!AddAlignedCount(need, static_cast<size_t>(list_count), sizeof(uint64_t)) ||
        !AddAlignedCount(need, static_cast<size_t>(list_count), sizeof(uint64_t)) ||
        !AddAlignedBytes(need, sort_temp_alloc) ||
        !AddAlignedBytes(need, sizeof(uint32_t) * 4u)) {
        return TQEX_EXPR_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_raw_keys = ba.Alloc<uint64_t>(static_cast<size_t>(list_count));
    uint64_t *d_sorted_keys = ba.Alloc<uint64_t>(static_cast<size_t>(list_count));
    void *d_sort_temp = ba.AllocBytes(sort_temp_alloc);
    uint32_t *d_meta = ba.Alloc<uint32_t>(4u);
    if (!d_raw_keys || !d_sorted_keys || !d_sort_temp || !d_meta) {
        return TQEX_EXPR_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 4u, stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    ExtractFixedListKeysKernel<<<GridBlocksFor(list_count), kBlockThreads, 0, stream>>>(
        list_dc, list_count, d_raw_keys, d_meta);
    if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    auto *h_meta = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint8_t eff_null = (list_has_null != 0u || h_meta[0] != 0u) ? 1u : 0u;
    const uint32_t num_non_null = h_meta[1];
    if (num_non_null == 0u) {
        const uint8_t val = (eff_null != 0u) ? 0u : ((is_not_in != 0u) ? 1u : 0u);
        const uint8_t vf = (eff_null != 0u) ? 0u : 1u;
        FillConstBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            row_count, val, vf, static_cast<uint8_t *>(dst_out->data), dst_out->valid_bits);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TQEX_EXPR_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = row_count;
        dst_out->has_nulls = eff_null;
        return TQEX_EXPR_OK;
    }

    size_t exec_temp = sort_temp_alloc;
    if (HipFail(tqex_tcr_prim::RadixSortKeys(d_sort_temp, exec_temp, d_raw_keys, d_sorted_keys,
                                             static_cast<size_t>(num_non_null), false, stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    EvalFixedInListKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
        col_dc, row_count, d_sorted_keys, num_non_null, eff_null, is_not_in,
        static_cast<uint8_t *>(dst_out->data), dst_out->valid_bits, &d_meta[2]);
    if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    if (HipFail(hipMemcpyAsync(&h_meta[2], &d_meta[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    dst_out->row_count = row_count;
    dst_out->has_nulls = (h_meta[2] != 0u) ? 1u : 0u;
    return TQEX_EXPR_OK;
}

extern "C" int32_t tqex_expr_eval_strftime_v1(const TqexTcrColumnView *temporal_col,
                                              const char *fmt_utf8, uint32_t fmt_len,
                                              TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_expr_ext;

    if (!temporal_col || !dst_out) return TQEX_EXPR_ERR_INVALID_ARG;
    if (temporal_col->dtype != TQEX_TCR_I32 && temporal_col->dtype != TQEX_TCR_I64) {
        return TQEX_EXPR_ERR_UNSUPPORTED;
    }
    if (dst_out->dtype != TQEX_TCR_VARCHAR) return TQEX_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_EXPR_ERR_UNSUPPORTED;

    StrftimeProg fmt_prog{};
    if (!CompileStrftimeFormat(fmt_utf8, fmt_len, fmt_prog)) {
        return TQEX_EXPR_ERR_UNSUPPORTED;
    }

    const uint64_t rows = temporal_col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != rows) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    if (rows > 0ULL && !dst_out->offsets) return TQEX_EXPR_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_EXPR_OK) return dev_rc;

    if (rows == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 0u;
        if (dst_out->offsets != nullptr) {
            if (HipFail(hipMemset(dst_out->offsets, 0, sizeof(uint32_t)))) {
                return TQEX_EXPR_ERR_KERNEL_LAUNCH;
            }
        }
        return TQEX_EXPR_OK;
    }
    if (rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    }

    std::vector<std::shared_ptr<void>> pins;
    tqex_expr::ExprDeviceCol col_dc{};
    const int32_t rrc = tqex_expr::ResolveDeviceCol(*temporal_col, rows, device_id, pins, col_dc);
    if (rrc != TQEX_EXPR_OK) return rrc;
    if (temporal_col->storage_kind == TQEX_TCR_STORAGE_FLAT && !temporal_col->data) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }

    const size_t scan_count = static_cast<size_t>(rows) + 1u;
    size_t scan_temp = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    const size_t scan_temp_alloc = AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp);

    size_t need = 0u;
    if (!AddAlignedCount(need, scan_count, sizeof(uint32_t)) ||
        !AddAlignedBytes(need, scan_temp_alloc) || !AddAlignedBytes(need, sizeof(uint32_t) * 2u) ||
        !AddAlignedBytes(need, sizeof(unsigned long long))) {
        return TQEX_EXPR_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_lens = ba.Alloc<uint32_t>(scan_count);
    void *d_scan_temp = ba.AllocBytes(scan_temp_alloc);
    uint32_t *d_any_null = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    if (!d_lens || !d_scan_temp || !d_any_null || !d_total_bytes) {
        return TQEX_EXPR_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(rows);
    StrftimePass1Kernel<<<grid, kBlockThreads, 0, stream>>>(
        col_dc, fmt_prog, rows, d_lens, dst_out->lengths, dst_out->valid_bits, d_any_null,
        d_total_bytes);
    if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    struct StrftimeMetaHost {
        uint32_t any_null;
        uint32_t _pad;
        unsigned long long total_bytes;
    };
    auto *h_meta = reinterpret_cast<StrftimeMetaHost *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&h_meta->any_null, d_any_null, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > kMaxU32) {
        dst_out->byte_count = total_bytes;
        return TQEX_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    if (total_bytes > dst_out->byte_count || (total_bytes > 0ULL && dst_out->data == nullptr)) {
        dst_out->byte_count = total_bytes;
        return TQEX_EXPR_ERR_BUFFER_TOO_SMALL;
    }

    size_t exec_temp = scan_temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_scan_temp, exec_temp, d_lens, dst_out->offsets,
                                            scan_count, stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0ULL) {
        StrftimePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            col_dc, fmt_prog, rows, dst_out->offsets, static_cast<uint8_t *>(dst_out->data));
        if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    dst_out->row_count = rows;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_meta->any_null != 0u) ? 1u : 0u;
    return TQEX_EXPR_OK;
}

extern "C" int32_t tqex_expr_eval_try_cast_varchar_v1(const TqexTcrColumnView *str_col,
                                                      int32_t dst_dtype, int32_t decimal_width,
                                                      int32_t decimal_scale,
                                                      TqexTcrColumnView *dst_out,
                                                      int32_t device_id) {
    using namespace tqex_expr_ext;

    if (!str_col || !dst_out) return TQEX_EXPR_ERR_INVALID_ARG;
    if (str_col->dtype != TQEX_TCR_VARCHAR) return TQEX_EXPR_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_EXPR_ERR_UNSUPPORTED;

    switch (dst_dtype) {
    case TQEX_TRYCAST_I8:
    case TQEX_TRYCAST_I16:
    case TQEX_TRYCAST_I32:
    case TQEX_TRYCAST_I64:
    case TQEX_TRYCAST_U8:
    case TQEX_TRYCAST_U16:
    case TQEX_TRYCAST_U32:
    case TQEX_TRYCAST_U64:
    case TQEX_TRYCAST_F32:
    case TQEX_TRYCAST_F64:
    case TQEX_TRYCAST_BOOL:
        if (dst_out->dtype != dst_dtype) return TQEX_EXPR_ERR_INVALID_ARG;
        break;
    case TQEX_TRYCAST_DATE:
        if (dst_out->dtype != TQEX_TCR_I32) return TQEX_EXPR_ERR_INVALID_ARG;
        break;
    case TQEX_TRYCAST_TIMESTAMP:
        if (dst_out->dtype != TQEX_TCR_I64) return TQEX_EXPR_ERR_INVALID_ARG;
        break;
    case TQEX_TRYCAST_DECIMAL64:
        if (decimal_width < 1 || decimal_width > 18 || decimal_scale < 0 ||
            decimal_scale > decimal_width) {
            return TQEX_EXPR_ERR_INVALID_ARG;
        }
        if (!((dst_out->dtype == TQEX_TCR_I16 && decimal_width <= 4) ||
              (dst_out->dtype == TQEX_TCR_I32 && decimal_width <= 9) ||
              (dst_out->dtype == TQEX_TCR_I64 && decimal_width <= 18))) {
            return TQEX_EXPR_ERR_INVALID_ARG;
        }
        break;
    default:
        return TQEX_EXPR_ERR_UNSUPPORTED;
    }

    const uint64_t rows = str_col->row_count;
    if (dst_out->row_count != 0ULL && dst_out->row_count != rows) {
        return TQEX_EXPR_ERR_INVALID_ARG;
    }
    if (rows > 0ULL && !dst_out->data) return TQEX_EXPR_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_EXPR_OK) return dev_rc;

    if (rows == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TQEX_EXPR_OK;
    }

    std::vector<std::shared_ptr<void>> pins;
    VarcharSrcDev src_dev{};
    const int32_t rrc = ResolveVarcharSrc(*str_col, device_id, pins, src_dev);
    if (rrc != TQEX_EXPR_OK) return rrc;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return TQEX_EXPR_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(2u);
    if (!d_any_null) return TQEX_EXPR_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    EvalTryCastVarcharKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
        src_dev, rows, dst_dtype, decimal_width, decimal_scale,
        static_cast<uint8_t>(dst_out->dtype), dst_out->data, dst_out->valid_bits, d_any_null);
    if (HipFail(hipGetLastError())) return TQEX_EXPR_ERR_KERNEL_LAUNCH;

    auto *h_any_null = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_any_null, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_EXPR_ERR_KERNEL_LAUNCH;
    }

    dst_out->row_count = rows;
    dst_out->has_nulls = (*h_any_null != 0u) ? 1u : 0u;
    return TQEX_EXPR_OK;
}
