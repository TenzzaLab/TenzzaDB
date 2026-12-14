// SPDX-License-Identifier: Apache-2.0
// Native zero-copy TCR primitives 1-5: gather, select_nonzero, prefix_sum,
// radix_sort, and merge_sort.
// Portable across NVIDIA and AMD ROCm HIP via tqex_tcr_prim and hip* wrappers.
// Wave32/wave64 safe, ScratchArenaPool-backed, zero LibTorch dependency.

#include "include/tqex_tcr_primitives_c_api.h"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "tcr/tcr_table.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace tqex_tcr_core {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint32_t kValidOrderMask =
    static_cast<uint32_t>(TQEX_TCR_ORDER_DESC) |
    static_cast<uint32_t>(TQEX_TCR_ORDER_NULLS_LAST);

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
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1u) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TQEX_TCR_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TQEX_TCR_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TQEX_TCR_ERR_INVALID_ARG;
    return TQEX_TCR_OK;
}

inline tqex_arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tqex_arena_pool::kFastSlotMaxResidentBytes)
               ? tqex_arena_pool::ExecLane::FAST
               : tqex_arena_pool::ExecLane::HEAVY;
}

// Orders a non-blocking ArenaPool stream after any pending legacy default-stream
// (stream 0) work via a GPU-side event without stalling other non-blocking slots.
// Declare before ExecSlotLease so slot teardown syncs the stream prior to destroy.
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

// ---------------------------------------------------------------------------
// Portable Random-Access Iterators & Functors (zero backend-specific types)
// ---------------------------------------------------------------------------
// Placed in named namespace tqex_tcr_core (outside anonymous namespace) so
// standard random-access iterator operators needed by rocPRIM / CUB do not
// trigger unused internal-linkage warnings.

} // namespace

struct CountingU32Iter {
    using iterator_category = std::random_access_iterator_tag;
    using value_type = uint32_t;
    using difference_type = std::ptrdiff_t;
    using pointer = const uint32_t *;
    using reference = uint32_t;

    uint32_t idx = 0u;
    __host__ __device__ CountingU32Iter() {}
    __host__ __device__ explicit CountingU32Iter(uint32_t start) : idx(start) {}

    __host__ __device__ uint32_t operator*() const { return idx; }
    __host__ __device__ uint32_t operator[](difference_type n) const {
        return static_cast<uint32_t>(static_cast<difference_type>(idx) + n);
    }
    __host__ __device__ CountingU32Iter &operator++() { ++idx; return *this; }
    __host__ __device__ CountingU32Iter operator++(int) { auto t = *this; ++idx; return t; }
    __host__ __device__ CountingU32Iter &operator--() { --idx; return *this; }
    __host__ __device__ CountingU32Iter operator--(int) { auto t = *this; --idx; return t; }
    __host__ __device__ CountingU32Iter &operator+=(difference_type n) {
        idx = static_cast<uint32_t>(static_cast<difference_type>(idx) + n);
        return *this;
    }
    __host__ __device__ CountingU32Iter &operator-=(difference_type n) {
        idx = static_cast<uint32_t>(static_cast<difference_type>(idx) - n);
        return *this;
    }
    __host__ __device__ CountingU32Iter operator+(difference_type n) const {
        return CountingU32Iter(static_cast<uint32_t>(static_cast<difference_type>(idx) + n));
    }
    __host__ __device__ CountingU32Iter operator-(difference_type n) const {
        return CountingU32Iter(static_cast<uint32_t>(static_cast<difference_type>(idx) - n));
    }
    __host__ __device__ difference_type operator-(const CountingU32Iter &o) const {
        return static_cast<difference_type>(idx) - static_cast<difference_type>(o.idx);
    }
    __host__ __device__ bool operator==(const CountingU32Iter &o) const { return idx == o.idx; }
    __host__ __device__ bool operator!=(const CountingU32Iter &o) const { return idx != o.idx; }
    __host__ __device__ bool operator<(const CountingU32Iter &o) const { return idx < o.idx; }
    __host__ __device__ bool operator<=(const CountingU32Iter &o) const { return idx <= o.idx; }
    __host__ __device__ bool operator>(const CountingU32Iter &o) const { return idx > o.idx; }
    __host__ __device__ bool operator>=(const CountingU32Iter &o) const { return idx >= o.idx; }
    __host__ __device__ friend CountingU32Iter operator+(difference_type n, const CountingU32Iter &it) {
        return it + n;
    }
};

struct PredicateFlagIter {
    using iterator_category = std::random_access_iterator_tag;
    using value_type = uint8_t;
    using difference_type = std::ptrdiff_t;
    using pointer = const uint8_t *;
    using reference = uint8_t;

    const uint8_t *flags = nullptr;
    const uint64_t *bitmask = nullptr;
    uint64_t pos = 0u;
    bool invert_bitmask = false;

    __host__ __device__ PredicateFlagIter() {}
    __host__ __device__ PredicateFlagIter(const uint8_t *f, const uint64_t *b, uint64_t p, bool inv)
        : flags(f), bitmask(b), pos(p), invert_bitmask(inv) {}

    __host__ __device__ inline uint8_t EvalAt(uint64_t i) const {
        bool keep = (flags == nullptr) || (flags[i] != 0u);
        if (keep && bitmask != nullptr) {
            const bool valid = tqex_tcr_prim::BitmaskRowValid(bitmask, i);
            keep = invert_bitmask ? !valid : valid;
        }
        return keep ? 1u : 0u;
    }
    __host__ __device__ uint8_t operator*() const { return EvalAt(pos); }
    __host__ __device__ uint8_t operator[](difference_type n) const {
        return EvalAt(static_cast<uint64_t>(static_cast<difference_type>(pos) + n));
    }
    __host__ __device__ PredicateFlagIter &operator++() { ++pos; return *this; }
    __host__ __device__ PredicateFlagIter operator++(int) { auto t = *this; ++pos; return t; }
    __host__ __device__ PredicateFlagIter &operator--() { --pos; return *this; }
    __host__ __device__ PredicateFlagIter operator--(int) { auto t = *this; --pos; return t; }
    __host__ __device__ PredicateFlagIter &operator+=(difference_type n) {
        pos = static_cast<uint64_t>(static_cast<difference_type>(pos) + n);
        return *this;
    }
    __host__ __device__ PredicateFlagIter &operator-=(difference_type n) {
        pos = static_cast<uint64_t>(static_cast<difference_type>(pos) - n);
        return *this;
    }
    __host__ __device__ PredicateFlagIter operator+(difference_type n) const {
        return PredicateFlagIter(flags, bitmask,
                                 static_cast<uint64_t>(static_cast<difference_type>(pos) + n),
                                 invert_bitmask);
    }
    __host__ __device__ PredicateFlagIter operator-(difference_type n) const {
        return PredicateFlagIter(flags, bitmask,
                                 static_cast<uint64_t>(static_cast<difference_type>(pos) - n),
                                 invert_bitmask);
    }
    __host__ __device__ difference_type operator-(const PredicateFlagIter &o) const {
        return static_cast<difference_type>(pos) - static_cast<difference_type>(o.pos);
    }
    __host__ __device__ bool operator==(const PredicateFlagIter &o) const { return pos == o.pos; }
    __host__ __device__ bool operator!=(const PredicateFlagIter &o) const { return pos != o.pos; }
    __host__ __device__ bool operator<(const PredicateFlagIter &o) const { return pos < o.pos; }
    __host__ __device__ bool operator<=(const PredicateFlagIter &o) const { return pos <= o.pos; }
    __host__ __device__ bool operator>(const PredicateFlagIter &o) const { return pos > o.pos; }
    __host__ __device__ bool operator>=(const PredicateFlagIter &o) const { return pos >= o.pos; }
    __host__ __device__ friend PredicateFlagIter operator+(difference_type n,
                                                           const PredicateFlagIter &it) {
        return it + n;
    }
};

template <typename T>
struct PortablePlus {
    __host__ __device__ inline T operator()(const T &a, const T &b) const { return a + b; }
};

namespace {

// ---------------------------------------------------------------------------
// Shared Utility Kernels & Device Helpers (wave32/wave64 safe)
// ---------------------------------------------------------------------------

// Packs 256 per-thread validity flags into 4 LSB-first uint64_t words with zero races
// and zero warp-size assumptions (safe on both wave32 and wave64).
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

__global__ void FillArangeU32Kernel(uint32_t *dst, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = static_cast<uint32_t>(i);
    }
}

__global__ void FillValidRangeBitmaskKernel(uint64_t *valid_bits, uint64_t total_rows,
                                            uint64_t valid_begin, uint64_t valid_end) {
    const uint64_t num_words = (total_rows + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
         w += stride) {
        uint64_t word = 0ULL;
        const uint64_t base = w << 6u;
        const uint64_t limit = (total_rows - base < 64ULL) ? (total_rows - base) : 64ULL;
        for (uint64_t b = 0u; b < limit; ++b) {
            const uint64_t row = base + b;
            if (row >= valid_begin && row < valid_end) word |= (1ULL << b);
        }
        valid_bits[w] = word;
    }
}

__global__ void CopyMaskedBitmaskKernel(const uint64_t *src_valid, uint64_t *dst_valid,
                                        uint64_t total_rows) {
    const uint64_t num_words = (total_rows + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
         w += stride) {
        uint64_t word = src_valid[w];
        const uint64_t rem = total_rows - (w << 6u);
        if (rem < 64ULL) word &= ((1ULL << rem) - 1ULL);
        dst_valid[w] = word;
    }
}

__global__ void GatherU32ByPosKernel(const uint32_t *src, const uint32_t *pos, uint32_t *dst,
                                     uint64_t count) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        dst[i] = src[pos[i]];
    }
}

// ---------------------------------------------------------------------------
// Primitive 1: Gather (Fixed types + gather_or_null + VARCHAR)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void GatherFixedKernel(const T *src_data, const uint64_t *src_valid, uint64_t src_rows,
                                  const int32_t *indices, uint64_t out_count,
                                  uint8_t allow_null_sentinel, T *dst_data, uint64_t *dst_valid,
                                  uint32_t *d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < out_count) {
            const int32_t idx = indices[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                dst_data[row] = T{};
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else {
                const uint64_t uidx = static_cast<uint64_t>(idx);
                if (tqex_tcr_prim::BitmaskRowValid(src_valid, uidx)) {
                    dst_data[row] = src_data[uidx];
                    valid_flag = 1u;
                } else {
                    dst_data[row] = T{};
                    local_null = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
    }

    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void GatherVarcharMetaKernel(const uint32_t *src_offsets, const uint32_t *src_lengths,
                                        const uint64_t *src_valid, uint64_t src_rows,
                                        uint64_t src_byte_count, const int32_t *indices,
                                        uint64_t out_count, uint8_t allow_null_sentinel,
                                        uint32_t *d_len_scratch, uint32_t *dst_lengths,
                                        uint64_t *dst_valid, uint32_t *d_flags,
                                        unsigned long long *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    if (blockIdx.x == 0u && tid == 0u) d_len_scratch[out_count] = 0u;

    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    uint64_t thread_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        uint32_t len = 0u;
        if (row < out_count) {
            const int32_t idx = indices[row];
            if (idx < 0 || static_cast<uint64_t>(idx) >= src_rows) {
                if (allow_null_sentinel != 0u) local_null = 1u;
                else local_oob = 1u;
            } else {
                const uint64_t uidx = static_cast<uint64_t>(idx);
                if (tqex_tcr_prim::BitmaskRowValid(src_valid, uidx)) {
                    const uint32_t off = src_offsets[uidx];
                    bool ok_span = true;
                    if (src_lengths != nullptr) {
                        len = src_lengths[uidx];
                    } else {
                        const uint32_t end_off = src_offsets[uidx + 1u];
                        if (end_off < off) ok_span = false;
                        else len = end_off - off;
                    }
                    if (ok_span && src_byte_count > 0u &&
                        static_cast<uint64_t>(off) + static_cast<uint64_t>(len) > src_byte_count) {
                        ok_span = false;
                    }
                    if (!ok_span) {
                        len = 0u;
                        local_oob = 1u;
                    } else {
                        valid_flag = 1u;
                        thread_bytes += static_cast<uint64_t>(len);
                    }
                } else {
                    local_null = 1u;
                }
            }
            d_len_scratch[row] = len;
            if (dst_lengths != nullptr) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, out_count, dst_valid);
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
    if (local_oob != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void CopyVarcharGatherKernel(const uint8_t *src_chars, const uint32_t *src_offsets,
                                        const int32_t *indices, const uint32_t *dst_offsets,
                                        const uint32_t *dst_lengths, uint64_t out_count,
                                        uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < out_count; row += stride) {
        const uint32_t len = dst_lengths[row];
        if (len == 0u) continue;
        const uint8_t *sp = src_chars + src_offsets[static_cast<uint64_t>(indices[row])];
        uint8_t *dp = dst_chars + dst_offsets[row];
        for (uint32_t k = 0u; k < len; ++k) dp[k] = sp[k];
    }
}

template <typename T>
int32_t DispatchGatherFixed(const TqexTcrColumnView *src, const int32_t *d_indices,
                            uint64_t out_count, uint8_t allow_null_sentinel,
                            TqexTcrColumnView *dst_out, int32_t device_id) {
    if (!dst_out->data || (src->row_count > 0u && !src->data)) return TQEX_TCR_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) return TQEX_TCR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_flags) return TQEX_TCR_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    GatherFixedKernel<T><<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
        static_cast<const T *>(src->data), src->valid_bits, src->row_count, d_indices, out_count,
        allow_null_sentinel, static_cast<T *>(dst_out->data), dst_out->valid_bits, d_flags);
    if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u) return TQEX_TCR_ERR_EMPTY_OR_BOUNDS;
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
    return TQEX_TCR_OK;
}

int32_t DispatchGatherVarchar(const TqexTcrColumnView *src, const int32_t *d_indices,
                              uint64_t out_count, uint8_t allow_null_sentinel,
                              TqexTcrColumnView *dst_out, int32_t device_id) {
    if (!dst_out->offsets || (src->row_count > 0u && !src->offsets)) return TQEX_TCR_ERR_INVALID_ARG;
    if (src->row_count > 0u && src->byte_count > 0u && !src->data) return TQEX_TCR_ERR_INVALID_ARG;
    if (out_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    const size_t scan_count = static_cast<size_t>(out_count) + 1u;
    size_t len_bytes = 0u;
    if (MulOverflow(scan_count, sizeof(uint32_t), &len_bytes)) return TQEX_TCR_ERR_OVERFLOW;

    size_t temp_bytes = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, temp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    size_t need = 0u;
    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (AddOverflow(AlignUp(len_bytes), temp_alloc, &need) ||
        AddOverflow(need, kScratchAlign * 2u, &need)) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_TCR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint32_t *d_len = ba.Alloc<uint32_t>(scan_count);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_len || !d_temp) return TQEX_TCR_ERR_DEVICE_ALLOC;

    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(out_count);
    GatherVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
        src->offsets, src->lengths, src->valid_bits, src->row_count, src->byte_count, d_indices,
        out_count, allow_null_sentinel, d_len, dst_out->lengths, dst_out->valid_bits, d_flags,
        d_total_bytes);
    if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;

    struct VarcharMetaHost {
        uint32_t oob;
        uint32_t any_null;
        unsigned long long total_bytes;
    };
    auto *h_meta = reinterpret_cast<VarcharMetaHost *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&h_meta->oob, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    if (h_meta->oob != 0u) return TQEX_TCR_ERR_EMPTY_OR_BOUNDS;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }
    if (total_bytes > 0u && (!dst_out->data || !src->data)) return TQEX_TCR_ERR_INVALID_ARG;

    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->offsets, scan_count,
                                            stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0u) {
        CopyVarcharGatherKernel<<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(src->data), src->offsets, d_indices, dst_out->offsets,
            d_len, out_count, static_cast<uint8_t *>(dst_out->data));
        if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_ERR_KERNEL_LAUNCH;

    dst_out->row_count = out_count;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_meta->any_null != 0u) ? 1u : 0u;
    return TQEX_TCR_OK;
}

// ---------------------------------------------------------------------------
// Primitive 3: Prefix Sum (Unsegmented & Segmented, Inclusive & Exclusive)
// ---------------------------------------------------------------------------

__global__ void NormalizeSegmentHeadsKernel(const uint8_t *heads, uint32_t *out_u32, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        out_u32[i] = (heads[i] != 0u) ? 1u : 0u;
    }
}

template <typename T>
__global__ void MaskNullInputKernel(const T *src, const uint64_t *valid_bits, T *dst,
                                    uint32_t *d_any_null, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local_null = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const bool valid = tqex_tcr_prim::BitmaskRowValid(valid_bits, i);
        dst[i] = valid ? src[i] : T{0};
        if (!valid) local_null = 1u;
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

template <typename T>
int32_t DispatchPrefixSum(const TqexTcrColumnView *src, const uint8_t *d_segment_heads,
                          uint8_t exclusive, TqexTcrColumnView *dst_out, int32_t device_id) {
    const uint64_t n = src->row_count;
    const bool segmented = (d_segment_heads != nullptr);
    const bool has_valid_mask = (src->valid_bits != nullptr);

    if (segmented && n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }
    size_t seg_bytes = 0u;
    size_t masked_bytes = 0u;
    if ((segmented && MulOverflow(static_cast<size_t>(n), sizeof(uint32_t), &seg_bytes)) ||
        (has_valid_mask && MulOverflow(static_cast<size_t>(n), sizeof(T), &masked_bytes))) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    size_t temp_heads = 0u;
    if (segmented && HipFail(tqex_tcr_prim::InclusiveSum(
                         nullptr, temp_heads, static_cast<const uint32_t *>(nullptr),
                         static_cast<uint32_t *>(nullptr), static_cast<size_t>(n), nullptr))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    size_t temp_scan = 0u;
    const hipError_t qerr =
        !segmented
            ? (exclusive == 0u
                   ? tqex_tcr_prim::InclusiveSum(nullptr, temp_scan, static_cast<const T *>(nullptr),
                                                 static_cast<T *>(nullptr), static_cast<size_t>(n),
                                                 nullptr)
                   : tqex_tcr_prim::ExclusiveSum(nullptr, temp_scan, static_cast<const T *>(nullptr),
                                                 static_cast<T *>(nullptr), static_cast<size_t>(n),
                                                 nullptr))
            : (exclusive == 0u
                   ? tqex_tcr_prim::InclusiveScanByKey(
                         nullptr, temp_scan, static_cast<const uint32_t *>(nullptr),
                         static_cast<const T *>(nullptr), static_cast<T *>(nullptr),
                         PortablePlus<T>{}, static_cast<size_t>(n), nullptr)
                   : tqex_tcr_prim::ExclusiveScanByKey(
                         nullptr, temp_scan, static_cast<const uint32_t *>(nullptr),
                         static_cast<const T *>(nullptr), static_cast<T *>(nullptr), T{0},
                         PortablePlus<T>{}, static_cast<size_t>(n), nullptr));
    if (HipFail(qerr)) return TQEX_TCR_ERR_KERNEL_LAUNCH;

    const size_t temp_max = std::max(temp_heads, temp_scan);
    const size_t temp_alloc = AlignUp(temp_max == 0u ? kScratchAlign : temp_max);
    size_t need = 0u;
    if (AddOverflow(segmented ? AlignUp(seg_bytes) : 0u,
                    has_valid_mask ? AlignUp(masked_bytes) + kScratchAlign : 0u, &need) ||
        AddOverflow(need, temp_alloc, &need)) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, has_valid_mask ? kScratchAlign : 0u, device_id)) {
        return TQEX_TCR_ERR_DEVICE_ALLOC;
    }

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_seg_ids = segmented ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_any_null = has_valid_mask ? ba.Alloc<uint32_t>(1u) : nullptr;
    T *d_masked_in = has_valid_mask ? ba.Alloc<T>(static_cast<size_t>(n)) : nullptr;
    void *d_temp = ba.AllocBytes(temp_alloc);
    if ((segmented && !d_seg_ids) || (has_valid_mask && (!d_any_null || !d_masked_in)) || !d_temp) {
        return TQEX_TCR_ERR_DEVICE_ALLOC;
    }

    const uint32_t grid = GridBlocksFor(n);
    const T *d_in_ptr = static_cast<const T *>(src->data);
    if (has_valid_mask) {
        if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
        MaskNullInputKernel<T><<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const T *>(src->data), src->valid_bits, d_masked_in, d_any_null, n);
        if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
        d_in_ptr = d_masked_in;
    }

    auto *d_out_ptr = static_cast<T *>(dst_out->data);
    if (!segmented) {
        size_t exec_temp = temp_alloc;
        const hipError_t err =
            (exclusive == 0u)
                ? tqex_tcr_prim::InclusiveSum(d_temp, exec_temp, d_in_ptr, d_out_ptr,
                                              static_cast<size_t>(n), stream)
                : tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_in_ptr, d_out_ptr,
                                              static_cast<size_t>(n), stream);
        if (HipFail(err)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    } else {
        NormalizeSegmentHeadsKernel<<<grid, kBlockThreads, 0, stream>>>(d_segment_heads, d_seg_ids,
                                                                        n);
        if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
        size_t exec_heads = temp_alloc;
        if (HipFail(tqex_tcr_prim::InclusiveSum(d_temp, exec_heads, d_seg_ids, d_seg_ids,
                                                static_cast<size_t>(n), stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
        size_t exec_scan = temp_alloc;
        const uint32_t *d_seg_keys = d_seg_ids;
        const hipError_t err =
            (exclusive == 0u)
                ? tqex_tcr_prim::InclusiveScanByKey(d_temp, exec_scan, d_seg_keys, d_in_ptr,
                                                    d_out_ptr, PortablePlus<T>{},
                                                    static_cast<size_t>(n), stream)
                : tqex_tcr_prim::ExclusiveScanByKey(d_temp, exec_scan, d_seg_keys, d_in_ptr,
                                                    d_out_ptr, T{0}, PortablePlus<T>{},
                                                    static_cast<size_t>(n), stream);
        if (HipFail(err)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    if (dst_out->valid_bits != nullptr) {
        const uint32_t wgrid = GridBlocksFor((n + 63ULL) >> 6u);
        if (src->valid_bits != nullptr) {
            CopyMaskedBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(src->valid_bits,
                                                                         dst_out->valid_bits, n);
        } else {
            FillValidRangeBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(dst_out->valid_bits, n,
                                                                             0u, n);
        }
        if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    uint32_t any_null = 0u;
    if (has_valid_mask) {
        auto *h_any_null = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_any_null, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
        any_null = *h_any_null;
    } else if (HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    dst_out->row_count = n;
    dst_out->has_nulls = (any_null != 0u) ? 1u : 0u;
    return TQEX_TCR_OK;
}

// ---------------------------------------------------------------------------
// Primitive 4: Radix Sort (Canonical Order Keys + NULL Partitioning)
// ---------------------------------------------------------------------------

template <typename T>
struct CanonKeyTraits;

template <>
struct CanonKeyTraits<int32_t> {
    using CanonT = uint32_t;
    static constexpr bool kIdentity = false;
    __host__ __device__ static inline uint32_t Encode(int32_t v) { return static_cast<uint32_t>(v) ^ 0x80000000u; }
    __host__ __device__ static inline int32_t Decode(uint32_t k) { return static_cast<int32_t>(k ^ 0x80000000u); }
};
template <>
struct CanonKeyTraits<uint32_t> {
    using CanonT = uint32_t;
    static constexpr bool kIdentity = true;
    __host__ __device__ static inline uint32_t Encode(uint32_t v) { return v; }
    __host__ __device__ static inline uint32_t Decode(uint32_t k) { return k; }
};
template <>
struct CanonKeyTraits<int64_t> {
    using CanonT = uint64_t;
    static constexpr bool kIdentity = false;
    __host__ __device__ static inline uint64_t Encode(int64_t v) { return static_cast<uint64_t>(v) ^ 0x8000000000000000ULL; }
    __host__ __device__ static inline int64_t Decode(uint64_t k) { return static_cast<int64_t>(k ^ 0x8000000000000000ULL); }
};
template <>
struct CanonKeyTraits<uint64_t> {
    using CanonT = uint64_t;
    static constexpr bool kIdentity = true;
    __host__ __device__ static inline uint64_t Encode(uint64_t v) { return v; }
    __host__ __device__ static inline uint64_t Decode(uint64_t k) { return k; }
};
template <>
struct CanonKeyTraits<float> {
    using CanonT = uint32_t;
    static constexpr bool kIdentity = false;
    __host__ __device__ static inline uint32_t Encode(float v) { return tqex_tcr_prim::FloatToCanonicalOrderKey(v); }
    __host__ __device__ static inline float Decode(uint32_t k) { return tqex_tcr_prim::CanonicalOrderKeyToFloat(k); }
};
template <>
struct CanonKeyTraits<double> {
    using CanonT = uint64_t;
    static constexpr bool kIdentity = false;
    __host__ __device__ static inline uint64_t Encode(double v) { return tqex_tcr_prim::DoubleToCanonicalOrderKey(v); }
    __host__ __device__ static inline double Decode(uint64_t k) { return tqex_tcr_prim::CanonicalOrderKeyToDouble(k); }
};

template <typename T>
__global__ void EncodeCanonAllKernel(const T *src, typename CanonKeyTraits<T>::CanonT *dst,
                                     uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = CanonKeyTraits<T>::Encode(src[i]);
    }
}

template <typename T>
__global__ void EncodeCanonByPosKernel(const T *src, const uint32_t *pos,
                                       typename CanonKeyTraits<T>::CanonT *dst, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = CanonKeyTraits<T>::Encode(src[pos[i]]);
    }
}

template <typename T>
__global__ void DecodeCanonKernel(const typename CanonKeyTraits<T>::CanonT *src, T *dst,
                                  uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = CanonKeyTraits<T>::Decode(src[i]);
    }
}

template <typename CanonT>
inline hipError_t RunRadixSort(void *d_temp, size_t &temp_bytes, const CanonT *k_in, CanonT *k_out,
                               const uint32_t *v_in, uint32_t *v_out, size_t count, bool with_vals,
                               bool desc, hipStream_t stream) {
    return with_vals
               ? tqex_tcr_prim::RadixSortPairs(d_temp, temp_bytes, k_in, k_out, v_in, v_out, count,
                                               desc, stream)
               : tqex_tcr_prim::RadixSortKeys(d_temp, temp_bytes, k_in, k_out, count, desc, stream);
}

template <typename T>
int32_t DispatchRadixSort(const TqexTcrColumnView *keys_in, const uint32_t *d_vals_in,
                          uint32_t order_flags, TqexTcrColumnView *keys_out, uint32_t *d_vals_out,
                          int32_t device_id) {
    using CanonT = typename CanonKeyTraits<T>::CanonT;
    const uint64_t n = keys_in->row_count;
    const bool desc = (order_flags & TQEX_TCR_ORDER_DESC) != 0u;
    const bool nulls_last = (order_flags & TQEX_TCR_ORDER_NULLS_LAST) != 0u;
    const bool with_vals = (d_vals_out != nullptr);
    const bool check_nulls = (keys_in->valid_bits != nullptr);

    if ((with_vals || check_nulls) &&
        n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }
    size_t canon_bytes = 0u;
    size_t u32_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(n), sizeof(CanonT), &canon_bytes) ||
        MulOverflow(static_cast<size_t>(n), sizeof(uint32_t), &u32_bytes)) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    size_t temp_select = 0u;
    if (check_nulls &&
        HipFail(tqex_tcr_prim::SelectFlagged(
            nullptr, temp_select, CountingU32Iter(0u),
            PredicateFlagIter(nullptr, keys_in->valid_bits, 0u, false),
            static_cast<uint32_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<size_t>(n), nullptr))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    size_t temp_sort = 0u;
    if (HipFail(RunRadixSort<CanonT>(nullptr, temp_sort, nullptr, nullptr, nullptr, nullptr,
                                     static_cast<size_t>(n), with_vals, desc, nullptr))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    const size_t temp_alloc = AlignUp(std::max(temp_select, temp_sort) == 0u
                                          ? kScratchAlign
                                          : std::max(temp_select, temp_sort));
    const bool direct_identity =
        !check_nulls && CanonKeyTraits<T>::kIdentity && (keys_in->data != keys_out->data);
    const bool need_val_stage =
        with_vals && (check_nulls || d_vals_in == nullptr || d_vals_in == d_vals_out);

    size_t need = 0u;
    if (AddOverflow(direct_identity ? 0u : AlignUp(canon_bytes) * 2u,
                    check_nulls ? AlignUp(u32_bytes) * 2u + kScratchAlign : 0u, &need) ||
        AddOverflow(need, need_val_stage ? AlignUp(u32_bytes) : 0u, &need) ||
        AddOverflow(need, temp_alloc, &need)) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_TCR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    CanonT *d_canon_in = direct_identity ? nullptr : ba.Alloc<CanonT>(static_cast<size_t>(n));
    CanonT *d_canon_out = direct_identity ? nullptr : ba.Alloc<CanonT>(static_cast<size_t>(n));
    uint32_t *d_valid_pos = check_nulls ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_null_pos = check_nulls ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint64_t *d_num_sel = check_nulls ? ba.Alloc<uint64_t>(1u) : nullptr;
    uint32_t *d_val_stage = need_val_stage ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    void *d_temp = ba.AllocBytes(temp_alloc);
    if ((!direct_identity && (!d_canon_in || !d_canon_out)) ||
        (check_nulls && (!d_valid_pos || !d_null_pos || !d_num_sel)) ||
        (need_val_stage && !d_val_stage) || !d_temp) {
        return TQEX_TCR_ERR_DEVICE_ALLOC;
    }

    uint64_t n_valid = n;
    if (check_nulls) {
        size_t exec_sel = temp_alloc;
        if (HipFail(tqex_tcr_prim::SelectFlagged(
                d_temp, exec_sel, CountingU32Iter(0u),
                PredicateFlagIter(nullptr, keys_in->valid_bits, 0u, false), d_valid_pos, d_num_sel,
                static_cast<size_t>(n), stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
        auto *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_cnt, d_num_sel, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
        n_valid = *h_cnt;
    }

    const uint64_t n_null = n - n_valid;
    const uint64_t valid_offset = nulls_last ? 0u : n_null;
    const uint64_t null_offset = nulls_last ? n_valid : 0u;
    auto *dst_keys = static_cast<T *>(keys_out->data);

    if (n_valid == 0u) {
        if (HipFail(hipMemsetAsync(dst_keys, 0, static_cast<size_t>(n) * sizeof(T), stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
        if (with_vals) {
            if (d_vals_in != nullptr) {
                if (d_vals_in != d_vals_out &&
                    HipFail(hipMemcpyAsync(d_vals_out, d_vals_in, u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TQEX_TCR_ERR_KERNEL_LAUNCH;
                }
            } else {
                FillArangeU32Kernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(d_vals_out, n);
                if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
            }
        }
    } else if (n_null == 0u) {
        const uint32_t *sort_vals_in = d_vals_in;
        if (with_vals) {
            if (d_vals_in == nullptr) {
                FillArangeU32Kernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(d_val_stage, n);
                if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
                sort_vals_in = d_val_stage;
            } else if (d_vals_in == d_vals_out) {
                if (HipFail(hipMemcpyAsync(d_val_stage, d_vals_in, u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TQEX_TCR_ERR_KERNEL_LAUNCH;
                }
                sort_vals_in = d_val_stage;
            }
        }
        size_t exec_sort = temp_alloc;
        if (direct_identity) {
            if (HipFail(RunRadixSort<CanonT>(d_temp, exec_sort,
                                             reinterpret_cast<const CanonT *>(keys_in->data),
                                             reinterpret_cast<CanonT *>(keys_out->data),
                                             sort_vals_in, d_vals_out, static_cast<size_t>(n),
                                             with_vals, desc, stream))) {
                return TQEX_TCR_ERR_KERNEL_LAUNCH;
            }
        } else {
            const uint32_t grid = GridBlocksFor(n);
            EncodeCanonAllKernel<T><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const T *>(keys_in->data), d_canon_in, n);
            if (HipFail(hipGetLastError()) ||
                HipFail(RunRadixSort<CanonT>(d_temp, exec_sort, d_canon_in, d_canon_out,
                                             sort_vals_in, d_vals_out, static_cast<size_t>(n),
                                             with_vals, desc, stream))) {
                return TQEX_TCR_ERR_KERNEL_LAUNCH;
            }
            DecodeCanonKernel<T><<<grid, kBlockThreads, 0, stream>>>(d_canon_out, dst_keys, n);
            if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
    } else {
        const uint32_t vgrid = GridBlocksFor(n_valid);
        EncodeCanonByPosKernel<T><<<vgrid, kBlockThreads, 0, stream>>>(
            static_cast<const T *>(keys_in->data), d_valid_pos, d_canon_in, n_valid);
        if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;

        const uint32_t *valid_vals_in = d_valid_pos;
        if (with_vals && d_vals_in != nullptr) {
            GatherU32ByPosKernel<<<vgrid, kBlockThreads, 0, stream>>>(d_vals_in, d_valid_pos,
                                                                      d_val_stage, n_valid);
            if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
            valid_vals_in = d_val_stage;
        }

        uint32_t *d_null_vals_buf = nullptr;
        if (with_vals) {
            size_t exec_sel_null = temp_alloc;
            if (HipFail(tqex_tcr_prim::SelectFlagged(
                    d_temp, exec_sel_null, CountingU32Iter(0u),
                    PredicateFlagIter(nullptr, keys_in->valid_bits, 0u, true), d_null_pos,
                    d_num_sel, static_cast<size_t>(n), stream))) {
                return TQEX_TCR_ERR_KERNEL_LAUNCH;
            }
            if (d_vals_in != nullptr && d_vals_in == d_vals_out) {
                GatherU32ByPosKernel<<<GridBlocksFor(n_null), kBlockThreads, 0, stream>>>(
                    d_vals_in, d_null_pos, d_valid_pos, n_null);
                if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
                d_null_vals_buf = d_valid_pos;
            }
        }

        size_t exec_sort = temp_alloc;
        if (HipFail(RunRadixSort<CanonT>(d_temp, exec_sort, d_canon_in, d_canon_out, valid_vals_in,
                                         d_vals_out + valid_offset, static_cast<size_t>(n_valid),
                                         with_vals, desc, stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
        DecodeCanonKernel<T><<<vgrid, kBlockThreads, 0, stream>>>(
            d_canon_out, dst_keys + valid_offset, n_valid);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemsetAsync(dst_keys + null_offset, 0, static_cast<size_t>(n_null) * sizeof(T),
                                   stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }

        if (with_vals) {
            const size_t null_u32_bytes = static_cast<size_t>(n_null) * sizeof(uint32_t);
            if (d_vals_in == nullptr) {
                if (HipFail(hipMemcpyAsync(d_vals_out + null_offset, d_null_pos, null_u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TQEX_TCR_ERR_KERNEL_LAUNCH;
                }
            } else if (d_null_vals_buf != nullptr) {
                if (HipFail(hipMemcpyAsync(d_vals_out + null_offset, d_null_vals_buf, null_u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TQEX_TCR_ERR_KERNEL_LAUNCH;
                }
            } else {
                GatherU32ByPosKernel<<<GridBlocksFor(n_null), kBlockThreads, 0, stream>>>(
                    d_vals_in, d_null_pos, d_vals_out + null_offset, n_null);
                if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (keys_out->valid_bits != nullptr) {
        FillValidRangeBitmaskKernel<<<GridBlocksFor((n + 63ULL) >> 6u), kBlockThreads, 0, stream>>>(
            keys_out->valid_bits, n, valid_offset, valid_offset + n_valid);
        if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_ERR_KERNEL_LAUNCH;

    keys_out->row_count = n;
    keys_out->has_nulls = (n_null > 0u) ? 1u : 0u;
    return TQEX_TCR_OK;
}

// ---------------------------------------------------------------------------
// Primitive 5: Merge Sort (Strict DuckDB 1.3.0 Total Order + Deterministic Ties)
// ---------------------------------------------------------------------------

template <typename T>
struct MergeKey {
    T value;
    uint32_t orig_idx;
    uint8_t is_null;
};

template <typename T>
__host__ __device__ inline int CompareDuckDbTotalOrder(T a, T b) {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}
template <>
__host__ __device__ inline int CompareDuckDbTotalOrder<float>(float a, float b) {
    const uint32_t ka = tqex_tcr_prim::FloatToCanonicalOrderKey(a);
    const uint32_t kb = tqex_tcr_prim::FloatToCanonicalOrderKey(b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}
template <>
__host__ __device__ inline int CompareDuckDbTotalOrder<double>(double a, double b) {
    const uint64_t ka = tqex_tcr_prim::DoubleToCanonicalOrderKey(a);
    const uint64_t kb = tqex_tcr_prim::DoubleToCanonicalOrderKey(b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

template <typename T>
struct DuckDbMergeCompare {
    bool descending;
    bool nulls_last;

    __host__ __device__ inline bool operator()(const MergeKey<T> &a, const MergeKey<T> &b) const {
        if (a.is_null != b.is_null) {
            return nulls_last ? (a.is_null == 0u) : (a.is_null != 0u);
        }
        if (a.is_null != 0u) return a.orig_idx < b.orig_idx;
        const int cmp = CompareDuckDbTotalOrder<T>(a.value, b.value);
        if (cmp != 0) return descending ? (cmp > 0) : (cmp < 0);
        return a.orig_idx < b.orig_idx;
    }
};

template <typename T>
__global__ void PackMergeKeysKernel(const T *src_keys, const uint64_t *src_valid,
                                    MergeKey<T> *dst_keys, uint32_t *d_any_null, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local_null = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const bool valid = tqex_tcr_prim::BitmaskRowValid(src_valid, i);
        MergeKey<T> mk{};
        mk.value = valid ? src_keys[i] : T{0};
        mk.orig_idx = static_cast<uint32_t>(i);
        mk.is_null = valid ? 0u : 1u;
        if (!valid) local_null = 1u;
        dst_keys[i] = mk;
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

template <typename T>
__global__ void UnpackMergeKeysKernel(const MergeKey<T> *src_keys, T *dst_keys, uint64_t *dst_valid,
                                      uint64_t n) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_row < n;
         block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < n) {
            const MergeKey<T> mk = src_keys[row];
            dst_keys[row] = (mk.is_null == 0u) ? mk.value : T{0};
            valid_flag = (mk.is_null == 0u) ? 1u : 0u;
        }
        PackBlockValidBits(s_valid, valid_flag, block_row, n, dst_valid);
    }
}

template <typename T>
int32_t DispatchMergeSort(const TqexTcrColumnView *keys_in, const uint32_t *d_vals_in,
                          uint32_t order_flags, TqexTcrColumnView *keys_out, uint32_t *d_vals_out,
                          int32_t device_id) {
    const uint64_t n = keys_in->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    const bool desc = (order_flags & TQEX_TCR_ORDER_DESC) != 0u;
    const bool nulls_last = (order_flags & TQEX_TCR_ORDER_NULLS_LAST) != 0u;
    const bool with_vals = (d_vals_out != nullptr);
    const DuckDbMergeCompare<T> comp{desc, nulls_last};

    size_t mk_bytes = 0u;
    size_t u32_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(n), sizeof(MergeKey<T>), &mk_bytes) ||
        MulOverflow(static_cast<size_t>(n), sizeof(uint32_t), &u32_bytes)) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    size_t temp_bytes = 0u;
    if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, temp_bytes,
                                              static_cast<MergeKey<T> *>(nullptr),
                                              static_cast<uint32_t *>(nullptr),
                                              static_cast<size_t>(n), comp, nullptr))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    size_t need = 0u;
    if (AddOverflow(AlignUp(mk_bytes), with_vals ? 0u : AlignUp(u32_bytes), &need) ||
        AddOverflow(need, temp_alloc, &need) || AddOverflow(need, kScratchAlign, &need)) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_TCR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    auto *d_mk = ba.Alloc<MergeKey<T>>(static_cast<size_t>(n));
    uint32_t *d_vals_work = with_vals ? d_vals_out : ba.Alloc<uint32_t>(static_cast<size_t>(n));
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_any_null || !d_mk || !d_vals_work || !d_temp) return TQEX_TCR_ERR_DEVICE_ALLOC;

    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(n);
    PackMergeKeysKernel<T><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const T *>(keys_in->data), keys_in->valid_bits, d_mk, d_any_null, n);
    if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;

    if (with_vals && d_vals_in != nullptr) {
        if (d_vals_in != d_vals_out &&
            HipFail(hipMemcpyAsync(d_vals_out, d_vals_in, u32_bytes, hipMemcpyDeviceToDevice,
                                   stream))) {
            return TQEX_TCR_ERR_KERNEL_LAUNCH;
        }
    } else {
        FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_vals_work, n);
        if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::MergeSortPairs(d_temp, exec_temp, d_mk, d_vals_work,
                                              static_cast<size_t>(n), comp, stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    UnpackMergeKeysKernel<T><<<grid, kBlockThreads, 0, stream>>>(
        d_mk, static_cast<T *>(keys_out->data), keys_out->valid_bits, n);
    if (HipFail(hipGetLastError())) return TQEX_TCR_ERR_KERNEL_LAUNCH;

    auto *h_any_null = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_any_null, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }

    keys_out->row_count = n;
    keys_out->has_nulls = (*h_any_null != 0u) ? 1u : 0u;
    return TQEX_TCR_OK;
}

inline int32_t ValidateSortArgs(const TqexTcrColumnView *keys_in, const uint32_t *d_vals_in,
                                uint32_t order_flags, TqexTcrColumnView *keys_out,
                                uint32_t *d_vals_out, int32_t device_id) {
    if (!keys_in || !keys_out) return TQEX_TCR_ERR_INVALID_ARG;
    if ((order_flags & ~kValidOrderMask) != 0u) return TQEX_TCR_ERR_INVALID_ARG;
    if (keys_in->storage_kind != TQEX_TCR_STORAGE_FLAT ||
        keys_out->storage_kind != TQEX_TCR_STORAGE_FLAT) {
        return TQEX_TCR_ERR_INVALID_ARG;
    }
    if (keys_in->dtype != keys_out->dtype) return TQEX_TCR_ERR_INVALID_ARG;
    if (d_vals_in != nullptr && d_vals_out == nullptr) return TQEX_TCR_ERR_INVALID_ARG;
    switch (keys_in->dtype) {
    case TQEX_TCR_I32:
    case TQEX_TCR_U32:
    case TQEX_TCR_I64:
    case TQEX_TCR_U64:
    case TQEX_TCR_F32:
    case TQEX_TCR_F64:
        break;
    default:
        return TQEX_TCR_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (keys_in->row_count > 0u && (!keys_in->data || !keys_out->data)) {
        return TQEX_TCR_ERR_INVALID_ARG;
    }
    return TQEX_TCR_OK;
}

} // namespace
} // namespace tqex_tcr_core

// ============================================================================
// Pure-C ABI Exports (Primitives 1-5 + ABI Version)
// ============================================================================

extern "C" uint32_t tqex_tcr_primitives_abi_version_v1(void) {
    return TQEX_TCR_PRIMITIVES_ABI_VERSION;
}

extern "C" int32_t tqex_tcr_gather_v1(const TqexTcrColumnView *src, const int32_t *d_indices,
                                      uint64_t out_count, uint8_t allow_null_sentinel,
                                      TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_tcr_core;
    if (!src || !dst_out) return TQEX_TCR_ERR_INVALID_ARG;
    if (src->storage_kind != TQEX_TCR_STORAGE_FLAT ||
        dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT || src->dtype != dst_out->dtype) {
        return TQEX_TCR_ERR_INVALID_ARG;
    }
    const auto dtype = static_cast<TqexTcrDType>(src->dtype);
    if (dtype != TQEX_TCR_VARCHAR &&
        (tqex_tcr::TcrDTypeByteWidth(dtype) == 0u || dtype == TQEX_TCR_I128)) {
        return TQEX_TCR_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;

    if (out_count == 0u) {
        if (dtype == TQEX_TCR_VARCHAR) {
            if (dst_out->offsets != nullptr) {
                DefaultStreamFence fence;
                auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u,
                                                               device_id);
                if (!sc) return TQEX_TCR_ERR_DEVICE_ALLOC;
                if (!fence.Wait(sc.stream()) ||
                    HipFail(hipMemsetAsync(dst_out->offsets, 0, sizeof(uint32_t), sc.stream())) ||
                    HipFail(hipStreamSynchronize(sc.stream()))) {
                    return TQEX_TCR_ERR_KERNEL_LAUNCH;
                }
            }
            dst_out->byte_count = 0u;
        }
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TQEX_TCR_OK;
    }
    if (!d_indices) return TQEX_TCR_ERR_INVALID_ARG;
    if (src->row_count == 0u && allow_null_sentinel == 0u) return TQEX_TCR_ERR_EMPTY_OR_BOUNDS;

    switch (dtype) {
    case TQEX_TCR_I8: return DispatchGatherFixed<int8_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_I16: return DispatchGatherFixed<int16_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_I32: return DispatchGatherFixed<int32_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_I64: return DispatchGatherFixed<int64_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL: return DispatchGatherFixed<uint8_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_U16: return DispatchGatherFixed<uint16_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_U32: return DispatchGatherFixed<uint32_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_U64: return DispatchGatherFixed<uint64_t>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_F32: return DispatchGatherFixed<float>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_F64: return DispatchGatherFixed<double>(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    case TQEX_TCR_VARCHAR: return DispatchGatherVarchar(src, d_indices, out_count, allow_null_sentinel, dst_out, device_id);
    default: return TQEX_TCR_ERR_UNSUPPORTED_DTYPE;
    }
}

extern "C" int32_t tqex_tcr_select_nonzero_v1(const uint8_t *d_flags_or_null,
                                              const uint64_t *d_bitmask_or_null, uint64_t row_count,
                                              uint32_t *d_out_indices, uint64_t *h_out_count,
                                              int32_t device_id) {
    using namespace tqex_tcr_core;
    if (!h_out_count) return TQEX_TCR_ERR_INVALID_ARG;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (row_count == 0u) {
        *h_out_count = 0u;
        return TQEX_TCR_OK;
    }
    if ((!d_flags_or_null && !d_bitmask_or_null) || !d_out_indices) return TQEX_TCR_ERR_INVALID_ARG;
    if (row_count > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }

    const CountingU32Iter in_it(0u);
    const PredicateFlagIter flag_it(d_flags_or_null, d_bitmask_or_null, 0u, false);

    size_t temp_bytes = 0u;
    if (HipFail(tqex_tcr_prim::SelectFlagged(nullptr, temp_bytes, in_it, flag_it, d_out_indices,
                                             static_cast<uint64_t *>(nullptr),
                                             static_cast<size_t>(row_count), nullptr))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    size_t need = 0u;
    if (AddOverflow(temp_alloc, kScratchAlign, &need)) return TQEX_TCR_ERR_OVERFLOW;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_TCR_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_num_sel = ba.Alloc<uint64_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_num_sel || !d_temp) return TQEX_TCR_ERR_DEVICE_ALLOC;

    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::SelectFlagged(d_temp, exec_temp, in_it, flag_it, d_out_indices,
                                             d_num_sel, static_cast<size_t>(row_count), stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    auto *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_cnt, d_num_sel, sizeof(uint64_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    *h_out_count = *h_cnt;
    return TQEX_TCR_OK;
}

extern "C" int32_t tqex_tcr_prefix_sum_v1(const TqexTcrColumnView *src,
                                          const uint8_t *d_segment_heads_or_null, uint8_t exclusive,
                                          TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_tcr_core;
    if (!src || !dst_out) return TQEX_TCR_ERR_INVALID_ARG;
    if (src->storage_kind != TQEX_TCR_STORAGE_FLAT ||
        dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT || src->dtype != dst_out->dtype) {
        return TQEX_TCR_ERR_INVALID_ARG;
    }
    switch (src->dtype) {
    case TQEX_TCR_I32: case TQEX_TCR_U32: case TQEX_TCR_I64: case TQEX_TCR_U64: case TQEX_TCR_F64:
        break;
    default:
        return TQEX_TCR_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (src->row_count == 0u) {
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TQEX_TCR_OK;
    }
    if (!src->data || !dst_out->data) return TQEX_TCR_ERR_INVALID_ARG;

    switch (src->dtype) {
    case TQEX_TCR_I32: return DispatchPrefixSum<int32_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TQEX_TCR_U32: return DispatchPrefixSum<uint32_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TQEX_TCR_I64: return DispatchPrefixSum<int64_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TQEX_TCR_U64: return DispatchPrefixSum<uint64_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TQEX_TCR_F64: return DispatchPrefixSum<double>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    default: return TQEX_TCR_ERR_UNSUPPORTED_DTYPE;
    }
}

extern "C" int32_t tqex_tcr_radix_sort_v1(const TqexTcrColumnView *keys_in,
                                          const uint32_t *d_vals_in_or_null, uint32_t order_flags,
                                          TqexTcrColumnView *keys_out,
                                          uint32_t *d_vals_out_or_null, int32_t device_id) {
    using namespace tqex_tcr_core;
    const int32_t rc = ValidateSortArgs(keys_in, d_vals_in_or_null, order_flags, keys_out,
                                        d_vals_out_or_null, device_id);
    if (rc != TQEX_TCR_OK) return rc;
    if (keys_in->row_count == 0u) {
        keys_out->row_count = 0u;
        keys_out->has_nulls = 0u;
        return TQEX_TCR_OK;
    }
    switch (keys_in->dtype) {
    case TQEX_TCR_I32: return DispatchRadixSort<int32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_U32: return DispatchRadixSort<uint32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_I64: return DispatchRadixSort<int64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_U64: return DispatchRadixSort<uint64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_F32: return DispatchRadixSort<float>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_F64: return DispatchRadixSort<double>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    default: return TQEX_TCR_ERR_UNSUPPORTED_DTYPE;
    }
}

extern "C" int32_t tqex_tcr_merge_sort_v1(const TqexTcrColumnView *keys_in,
                                          const uint32_t *d_vals_in_or_null, uint32_t order_flags,
                                          TqexTcrColumnView *keys_out,
                                          uint32_t *d_vals_out_or_null, int32_t device_id) {
    using namespace tqex_tcr_core;
    const int32_t rc = ValidateSortArgs(keys_in, d_vals_in_or_null, order_flags, keys_out,
                                        d_vals_out_or_null, device_id);
    if (rc != TQEX_TCR_OK) return rc;
    if (keys_in->row_count == 0u) {
        keys_out->row_count = 0u;
        keys_out->has_nulls = 0u;
        return TQEX_TCR_OK;
    }
    switch (keys_in->dtype) {
    case TQEX_TCR_I32: return DispatchMergeSort<int32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_U32: return DispatchMergeSort<uint32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_I64: return DispatchMergeSort<int64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_U64: return DispatchMergeSort<uint64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_F32: return DispatchMergeSort<float>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TQEX_TCR_F64: return DispatchMergeSort<double>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    default: return TQEX_TCR_ERR_UNSUPPORTED_DTYPE;
    }
}

namespace {

struct TcrLiveAllocMeta {
    uint64_t req_bytes = 0ULL;
    uint64_t alloc_bytes = 0ULL;
    int32_t device_id = 0;
};

struct TcrDeviceAllocTracker {
    std::mutex mu;
    std::unordered_map<void *, TcrLiveAllocMeta> allocs;
    // Per-(device_id, bucket_size) free pool eliminating synchronous hipMalloc/hipFree stalls.
    std::unordered_map<uint64_t, std::vector<void *>> free_pool;
    uint64_t live_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;
    uint64_t pooled_bytes = 0ULL;
};

TcrDeviceAllocTracker &DeviceAllocTracker() {
    static TcrDeviceAllocTracker tracker;
    return tracker;
}

uint64_t ParseEnvU64OrZero(const char *name) {
    const char *raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return 0ULL;
    char *end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (!end || *end != '\0') return 0ULL;
    return static_cast<uint64_t>(val);
}

uint64_t RoundPoolBucketBytes(uint64_t bytes) {
    uint64_t cap = 4096ULL;
    while (cap < bytes && cap < (1ULL << 30u)) {
        cap <<= 1u;
    }
    return (cap >= bytes) ? cap : bytes;
}

uint64_t PoolBucketKey(int32_t device_id, uint64_t bucket_bytes) {
    const uint64_t d = static_cast<uint64_t>(device_id >= 0 ? device_id : 0) & 0xFFULL;
    return (d << 56u) | (bucket_bytes & 0x00FFFFFFFFFFFFFFULL);
}

uint64_t EffectiveMaxPoolBytes() {
    if (ParseEnvU64OrZero("TQEX_TCR_DISABLE_POOL") != 0ULL) return 0ULL;
    if (ParseEnvU64OrZero("TQEX_TEST_FORCE_GPU_OOM_BYTES") != 0ULL) return 0ULL;
    uint64_t cap = 512ULL * 1024ULL * 1024ULL;
    const uint64_t store_budget = ParseEnvU64OrZero("TQEX_GPU_STORE_BUDGET_BYTES");
    if (store_budget > 0ULL) {
        cap = std::min<uint64_t>(cap, store_budget / 4ULL);
    }
    const uint64_t limit_mb = ParseEnvU64OrZero("TQEX_GPU_VRAM_LIMIT_MB");
    if (limit_mb > 0ULL && limit_mb < (1ULL << 40u)) {
        cap = std::min<uint64_t>(cap, (limit_mb << 20u) / 4ULL);
    }
    return cap;
}

void DrainDevicePoolUnlocked(TcrDeviceAllocTracker &tr, std::vector<void *> &to_free) {
    for (auto &kv : tr.free_pool) {
        for (void *p : kv.second) {
            if (p) to_free.push_back(p);
        }
        kv.second.clear();
    }
    tr.free_pool.clear();
    tr.pooled_bytes = 0ULL;
}

bool ExceedsConfiguredVramLimit(uint64_t live_bytes, uint64_t req_bytes) {
    const uint64_t force_oom_bytes = ParseEnvU64OrZero("TQEX_TEST_FORCE_GPU_OOM_BYTES");
    if (force_oom_bytes > 0ULL &&
        (req_bytes >= force_oom_bytes ||
         live_bytes > std::numeric_limits<uint64_t>::max() - req_bytes ||
         (live_bytes + req_bytes) >= force_oom_bytes)) {
        return true;
    }
    const uint64_t limit_mb = ParseEnvU64OrZero("TQEX_GPU_VRAM_LIMIT_MB");
    if (limit_mb > 0ULL) {
        const uint64_t limit_bytes =
            (limit_mb > (std::numeric_limits<uint64_t>::max() >> 20u))
                ? std::numeric_limits<uint64_t>::max()
                : (limit_mb << 20u);
        if (live_bytes > limit_bytes || req_bytes > (limit_bytes - live_bytes)) {
            return true;
        }
    }
    return false;
}

} // namespace

extern "C" int32_t tqex_tcr_device_alloc_v1(uint64_t bytes, void **d_ptr_out, int32_t device_id) {
    using namespace tqex_tcr_core;
    if (!d_ptr_out) return TQEX_TCR_ERR_INVALID_ARG;
    *d_ptr_out = nullptr;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (bytes == 0u) return TQEX_TCR_OK;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }
    const int32_t eff_dev = (device_id >= 0) ? device_id : 0;
    const uint64_t max_pool = EffectiveMaxPoolBytes();
    const bool poolable = (max_pool > 0ULL) && (bytes <= (256ULL * 1024ULL * 1024ULL));
    const uint64_t alloc_bytes = poolable ? RoundPoolBucketBytes(bytes) : bytes;
    const uint64_t bkey = PoolBucketKey(eff_dev, alloc_bytes);

    void *ptr = nullptr;
    {
        auto &tr = DeviceAllocTracker();
        std::lock_guard<std::mutex> lk(tr.mu);
        if (ExceedsConfiguredVramLimit(tr.live_bytes, bytes)) {
            return TQEX_TCR_ERR_DEVICE_ALLOC;
        }
        if (poolable) {
            auto pit = tr.free_pool.find(bkey);
            if (pit != tr.free_pool.end() && !pit->second.empty()) {
                ptr = pit->second.back();
                pit->second.pop_back();
                tr.pooled_bytes =
                    (alloc_bytes <= tr.pooled_bytes) ? (tr.pooled_bytes - alloc_bytes) : 0ULL;
            }
        }
        // Reserve atomically before hipMalloc so concurrent allocations cannot overshoot cap.
        tr.live_bytes += bytes;
        if (tr.live_bytes > tr.peak_bytes) {
            tr.peak_bytes = tr.live_bytes;
        }
        if (ptr) {
            tr.allocs[ptr] = TcrLiveAllocMeta{bytes, alloc_bytes, eff_dev};
            *d_ptr_out = ptr;
            return TQEX_TCR_OK;
        }
    }

    if (HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) || !ptr) {
        // Drain cached buffers outside mutex and retry once before failing closed.
        std::vector<void *> to_free;
        {
            auto &tr = DeviceAllocTracker();
            std::lock_guard<std::mutex> lk(tr.mu);
            DrainDevicePoolUnlocked(tr, to_free);
        }
        for (void *p : to_free) (void)hipFree(p);
        ptr = nullptr;
        if (HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) || !ptr) {
            auto &tr = DeviceAllocTracker();
            std::lock_guard<std::mutex> lk(tr.mu);
            tr.live_bytes = (bytes <= tr.live_bytes) ? (tr.live_bytes - bytes) : 0ULL;
            return TQEX_TCR_ERR_DEVICE_ALLOC;
        }
    }
    {
        auto &tr = DeviceAllocTracker();
        std::lock_guard<std::mutex> lk(tr.mu);
        tr.allocs[ptr] = TcrLiveAllocMeta{bytes, alloc_bytes, eff_dev};
    }
    *d_ptr_out = ptr;
    return TQEX_TCR_OK;
}

extern "C" int32_t tqex_tcr_device_free_v1(void *d_ptr, int32_t device_id) {
    using namespace tqex_tcr_core;
    if (!d_ptr) return TQEX_TCR_OK;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    bool cached = false;
    {
        auto &tr = DeviceAllocTracker();
        std::lock_guard<std::mutex> lk(tr.mu);
        auto it = tr.allocs.find(d_ptr);
        if (it != tr.allocs.end()) {
            const TcrLiveAllocMeta meta = it->second;
            tr.live_bytes =
                (meta.req_bytes <= tr.live_bytes) ? (tr.live_bytes - meta.req_bytes) : 0ULL;
            tr.allocs.erase(it);
            const uint64_t max_pool = EffectiveMaxPoolBytes();
            if (max_pool > 0ULL && meta.alloc_bytes <= (256ULL * 1024ULL * 1024ULL) &&
                tr.pooled_bytes + meta.alloc_bytes <= max_pool) {
                tr.free_pool[PoolBucketKey(meta.device_id, meta.alloc_bytes)].push_back(d_ptr);
                tr.pooled_bytes += meta.alloc_bytes;
                cached = true;
            }
        }
    }
    if (!cached) {
        if (HipFail(hipFree(d_ptr))) return TQEX_TCR_ERR_DEVICE_ALLOC;
    }
    return TQEX_TCR_OK;
}

extern "C" int32_t tqex_tcr_memcpy_h2d_v1(void *d_dst, const void *h_src, uint64_t bytes,
                                          int32_t device_id) {
    using namespace tqex_tcr_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (bytes == 0u) return TQEX_TCR_OK;
    if (!d_dst || !h_src) return TQEX_TCR_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }
    if (HipFail(hipMemcpy(d_dst, h_src, static_cast<size_t>(bytes), hipMemcpyHostToDevice))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    return TQEX_TCR_OK;
}

extern "C" int32_t tqex_tcr_memcpy_d2h_v1(void *h_dst, const void *d_src, uint64_t bytes,
                                          int32_t device_id) {
    using namespace tqex_tcr_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (bytes == 0u) return TQEX_TCR_OK;
    if (!h_dst || !d_src) return TQEX_TCR_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }
    if (HipFail(hipMemcpy(h_dst, d_src, static_cast<size_t>(bytes), hipMemcpyDeviceToHost))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    return TQEX_TCR_OK;
}

extern "C" int32_t tqex_tcr_device_memset_v1(void *d_dst, int32_t byte_value, uint64_t bytes,
                                             int32_t device_id) {
    using namespace tqex_tcr_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (bytes == 0u) return TQEX_TCR_OK;
    if (!d_dst) return TQEX_TCR_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TQEX_TCR_ERR_OVERFLOW;
    }
    if (HipFail(hipMemset(d_dst, byte_value, static_cast<size_t>(bytes)))) {
        return TQEX_TCR_ERR_KERNEL_LAUNCH;
    }
    return TQEX_TCR_OK;
}

extern "C" int32_t tqex_tcr_device_sync_v1(int32_t device_id) {
    using namespace tqex_tcr_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_OK) return dev_rc;
    if (HipFail(hipDeviceSynchronize())) return TQEX_TCR_ERR_KERNEL_LAUNCH;
    return TQEX_TCR_OK;
}

extern "C" int32_t tqex_tcr_device_vram_stats_v1(uint64_t *live_bytes_out,
                                                uint64_t *peak_bytes_out) {
    auto &tr = DeviceAllocTracker();
    std::lock_guard<std::mutex> lk(tr.mu);
    if (live_bytes_out) *live_bytes_out = tr.live_bytes;
    if (peak_bytes_out) *peak_bytes_out = tr.peak_bytes;
    return TQEX_TCR_OK;
}
