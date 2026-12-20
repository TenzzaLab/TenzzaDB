// SPDX-License-Identifier: Apache-2.0
// Native zero-copy Tenzza Primitives 2-5: select_nonzero, prefix_sum,
// radix_sort, and merge_sort.
// Portable across NVIDIA and AMD ROCm HIP via tenzza::runtime::prim and hip* wrappers.

#include "runtime/primitives_internal.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/device_table.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <type_traits>
#include <utility>

namespace tenzza::runtime::prim_core {

// ---------------------------------------------------------------------------
// Portable Random-Access Iterators & Functors (zero backend-specific types)
// ---------------------------------------------------------------------------
// Placed in named namespace tenzza::runtime::prim_core (outside anonymous namespace) so
// standard random-access iterator operators needed by rocPRIM / CUB do not
// trigger unused internal-linkage warnings.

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
            const bool valid = tenzza::runtime::prim::BitmaskRowValid(bitmask, i);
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
        const bool valid = tenzza::runtime::prim::BitmaskRowValid(valid_bits, i);
        dst[i] = valid ? src[i] : T{0};
        if (!valid) local_null = 1u;
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
}

template <typename T>
int32_t DispatchPrefixSum(const TenzzaColumnView *src, const uint8_t *d_segment_heads,
                          uint8_t exclusive, TenzzaColumnView *dst_out, int32_t device_id) {
    const uint64_t n = src->row_count;
    const bool segmented = (d_segment_heads != nullptr);
    const bool has_valid_mask = (src->d_valid_bits != nullptr);

    if (segmented && n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    size_t seg_bytes = 0u;
    size_t masked_bytes = 0u;
    if ((segmented && MulOverflow(static_cast<size_t>(n), sizeof(uint32_t), &seg_bytes)) ||
        (has_valid_mask && MulOverflow(static_cast<size_t>(n), sizeof(T), &masked_bytes))) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    size_t temp_heads = 0u;
    if (segmented && HipFail(tenzza::runtime::prim::InclusiveSum(
                         nullptr, temp_heads, static_cast<const uint32_t *>(nullptr),
                         static_cast<uint32_t *>(nullptr), static_cast<size_t>(n), nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    size_t temp_scan = 0u;
    const hipError_t qerr =
        !segmented
            ? (exclusive == 0u
                   ? tenzza::runtime::prim::InclusiveSum(nullptr, temp_scan, static_cast<const T *>(nullptr),
                                                 static_cast<T *>(nullptr), static_cast<size_t>(n),
                                                 nullptr)
                   : tenzza::runtime::prim::ExclusiveSum(nullptr, temp_scan, static_cast<const T *>(nullptr),
                                                 static_cast<T *>(nullptr), static_cast<size_t>(n),
                                                 nullptr))
            : (exclusive == 0u
                   ? tenzza::runtime::prim::InclusiveScanByKey(
                         nullptr, temp_scan, static_cast<const uint32_t *>(nullptr),
                         static_cast<const T *>(nullptr), static_cast<T *>(nullptr),
                         PortablePlus<T>{}, static_cast<size_t>(n), nullptr)
                   : tenzza::runtime::prim::ExclusiveScanByKey(
                         nullptr, temp_scan, static_cast<const uint32_t *>(nullptr),
                         static_cast<const T *>(nullptr), static_cast<T *>(nullptr), T{0},
                         PortablePlus<T>{}, static_cast<size_t>(n), nullptr));
    if (HipFail(qerr)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    const size_t temp_max = std::max(temp_heads, temp_scan);
    const size_t temp_alloc = AlignUp(temp_max == 0u ? kScratchAlign : temp_max);
    size_t need = 0u;
    if (AddOverflow(segmented ? AlignUp(seg_bytes) : 0u,
                    has_valid_mask ? AlignUp(masked_bytes) + kScratchAlign : 0u, &need) ||
        AddOverflow(need, temp_alloc, &need)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, has_valid_mask ? kScratchAlign : 0u, device_id)) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_seg_ids = segmented ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_any_null = has_valid_mask ? ba.Alloc<uint32_t>(1u) : nullptr;
    T *d_masked_in = has_valid_mask ? ba.Alloc<T>(static_cast<size_t>(n)) : nullptr;
    void *d_temp = ba.AllocBytes(temp_alloc);
    if ((segmented && !d_seg_ids) || (has_valid_mask && (!d_any_null || !d_masked_in)) || !d_temp) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    const uint32_t grid = GridBlocksFor(n);
    const T *d_in_ptr = static_cast<const T *>(src->d_data);
    if (has_valid_mask) {
        if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        MaskNullInputKernel<T><<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const T *>(src->d_data), src->d_valid_bits, d_masked_in, d_any_null, n);
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        d_in_ptr = d_masked_in;
    }

    auto *d_out_ptr = static_cast<T *>(dst_out->d_data);
    if (!segmented) {
        size_t exec_temp = temp_alloc;
        const hipError_t err =
            (exclusive == 0u)
                ? tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_in_ptr, d_out_ptr,
                                              static_cast<size_t>(n), stream)
                : tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_in_ptr, d_out_ptr,
                                              static_cast<size_t>(n), stream);
        if (HipFail(err)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    } else {
        NormalizeSegmentHeadsKernel<<<grid, kBlockThreads, 0, stream>>>(d_segment_heads, d_seg_ids,
                                                                        n);
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        size_t exec_heads = temp_alloc;
        if (HipFail(tenzza::runtime::prim::InclusiveSum(d_temp, exec_heads, d_seg_ids, d_seg_ids,
                                                static_cast<size_t>(n), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        size_t exec_scan = temp_alloc;
        const uint32_t *d_seg_keys = d_seg_ids;
        const hipError_t err =
            (exclusive == 0u)
                ? tenzza::runtime::prim::InclusiveScanByKey(d_temp, exec_scan, d_seg_keys, d_in_ptr,
                                                    d_out_ptr, PortablePlus<T>{},
                                                    static_cast<size_t>(n), stream)
                : tenzza::runtime::prim::ExclusiveScanByKey(d_temp, exec_scan, d_seg_keys, d_in_ptr,
                                                    d_out_ptr, T{0}, PortablePlus<T>{},
                                                    static_cast<size_t>(n), stream);
        if (HipFail(err)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    if (dst_out->d_valid_bits != nullptr) {
        const uint32_t wgrid = GridBlocksFor((n + 63ULL) >> 6u);
        if (src->d_valid_bits != nullptr) {
            CopyMaskedBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(src->d_valid_bits,
                                                                         dst_out->d_valid_bits, n);
        } else {
            FillValidRangeBitmaskKernel<<<wgrid, kBlockThreads, 0, stream>>>(dst_out->d_valid_bits, n,
                                                                             0u, n);
        }
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    uint32_t any_null = 0u;
    if (has_valid_mask) {
        auto *h_any_null = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_any_null, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        any_null = *h_any_null;
    }
    // ExecSlotLease teardown synchronizes `stream` before releasing the slot.

    dst_out->row_count = n;
    dst_out->has_nulls = (any_null != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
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
    __host__ __device__ static inline uint32_t Encode(float v) { return tenzza::runtime::prim::FloatToCanonicalOrderKey(v); }
    __host__ __device__ static inline float Decode(uint32_t k) { return tenzza::runtime::prim::CanonicalOrderKeyToFloat(k); }
};
template <>
struct CanonKeyTraits<double> {
    using CanonT = uint64_t;
    static constexpr bool kIdentity = false;
    __host__ __device__ static inline uint64_t Encode(double v) { return tenzza::runtime::prim::DoubleToCanonicalOrderKey(v); }
    __host__ __device__ static inline double Decode(uint64_t k) { return tenzza::runtime::prim::CanonicalOrderKeyToDouble(k); }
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
               ? tenzza::runtime::prim::RadixSortPairs(d_temp, temp_bytes, k_in, k_out, v_in, v_out, count,
                                               desc, stream)
               : tenzza::runtime::prim::RadixSortKeys(d_temp, temp_bytes, k_in, k_out, count, desc, stream);
}

template <typename T>
int32_t DispatchRadixSort(const TenzzaColumnView *keys_in, const uint32_t *d_vals_in,
                          uint32_t order_flags, TenzzaColumnView *keys_out, uint32_t *d_vals_out,
                          int32_t device_id) {
    using CanonT = typename CanonKeyTraits<T>::CanonT;
    const uint64_t n = keys_in->row_count;
    const bool desc = (order_flags & TENZZA_ORDER_DESC) != 0u;
    const bool nulls_last = (order_flags & TENZZA_ORDER_NULLS_LAST) != 0u;
    const bool with_vals = (d_vals_out != nullptr);
    const bool check_nulls = (keys_in->d_valid_bits != nullptr);

    if ((with_vals || check_nulls) &&
        n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    size_t canon_bytes = 0u;
    size_t u32_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(n), sizeof(CanonT), &canon_bytes) ||
        MulOverflow(static_cast<size_t>(n), sizeof(uint32_t), &u32_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    size_t temp_select = 0u;
    if (check_nulls &&
        HipFail(tenzza::runtime::prim::SelectFlagged(
            nullptr, temp_select, CountingU32Iter(0u),
            PredicateFlagIter(nullptr, keys_in->d_valid_bits, 0u, false),
            static_cast<uint32_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<size_t>(n), nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    size_t temp_sort = 0u;
    if (HipFail(RunRadixSort<CanonT>(nullptr, temp_sort, nullptr, nullptr, nullptr, nullptr,
                                     static_cast<size_t>(n), with_vals, desc, nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const size_t temp_alloc = AlignUp(std::max(temp_select, temp_sort) == 0u
                                          ? kScratchAlign
                                          : std::max(temp_select, temp_sort));
    const bool direct_identity =
        !check_nulls && CanonKeyTraits<T>::kIdentity && (keys_in->d_data != keys_out->d_data);
    const bool need_val_stage =
        with_vals && (check_nulls || d_vals_in == nullptr || d_vals_in == d_vals_out);

    size_t need = 0u;
    if (AddOverflow(direct_identity ? 0u : AlignUp(canon_bytes) * 2u,
                    check_nulls ? AlignUp(u32_bytes) * 2u + kScratchAlign : 0u, &need) ||
        AddOverflow(need, need_val_stage ? AlignUp(u32_bytes) : 0u, &need) ||
        AddOverflow(need, temp_alloc, &need)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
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
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    uint64_t n_valid = n;
    if (check_nulls) {
        size_t exec_sel = temp_alloc;
        if (HipFail(tenzza::runtime::prim::SelectFlagged(
                d_temp, exec_sel, CountingU32Iter(0u),
                PredicateFlagIter(nullptr, keys_in->d_valid_bits, 0u, false), d_valid_pos, d_num_sel,
                static_cast<size_t>(n), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        auto *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_cnt, d_num_sel, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        n_valid = *h_cnt;
    }

    const uint64_t n_null = n - n_valid;
    const uint64_t valid_offset = nulls_last ? 0u : n_null;
    const uint64_t null_offset = nulls_last ? n_valid : 0u;
    auto *dst_keys = static_cast<T *>(keys_out->d_data);

    if (n_valid == 0u) {
        if (HipFail(hipMemsetAsync(dst_keys, 0, static_cast<size_t>(n) * sizeof(T), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (with_vals) {
            if (d_vals_in != nullptr) {
                if (d_vals_in != d_vals_out &&
                    HipFail(hipMemcpyAsync(d_vals_out, d_vals_in, u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            } else {
                FillArangeU32Kernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(d_vals_out, n);
                if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        }
    } else if (n_null == 0u) {
        const uint32_t *sort_vals_in = d_vals_in;
        if (with_vals) {
            if (d_vals_in == nullptr) {
                FillArangeU32Kernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(d_val_stage, n);
                if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                sort_vals_in = d_val_stage;
            } else if (d_vals_in == d_vals_out) {
                if (HipFail(hipMemcpyAsync(d_val_stage, d_vals_in, u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
                sort_vals_in = d_val_stage;
            }
        }
        size_t exec_sort = temp_alloc;
        if (direct_identity) {
            if (HipFail(RunRadixSort<CanonT>(d_temp, exec_sort,
                                             reinterpret_cast<const CanonT *>(keys_in->d_data),
                                             reinterpret_cast<CanonT *>(keys_out->d_data),
                                             sort_vals_in, d_vals_out, static_cast<size_t>(n),
                                             with_vals, desc, stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        } else {
            const uint32_t grid = GridBlocksFor(n);
            EncodeCanonAllKernel<T><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const T *>(keys_in->d_data), d_canon_in, n);
            if (HipFail(hipGetLastError()) ||
                HipFail(RunRadixSort<CanonT>(d_temp, exec_sort, d_canon_in, d_canon_out,
                                             sort_vals_in, d_vals_out, static_cast<size_t>(n),
                                             with_vals, desc, stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            DecodeCanonKernel<T><<<grid, kBlockThreads, 0, stream>>>(d_canon_out, dst_keys, n);
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    } else {
        const uint32_t vgrid = GridBlocksFor(n_valid);
        EncodeCanonByPosKernel<T><<<vgrid, kBlockThreads, 0, stream>>>(
            static_cast<const T *>(keys_in->d_data), d_valid_pos, d_canon_in, n_valid);
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        const uint32_t *valid_vals_in = d_valid_pos;
        if (with_vals && d_vals_in != nullptr) {
            GatherU32ByPosKernel<<<vgrid, kBlockThreads, 0, stream>>>(d_vals_in, d_valid_pos,
                                                                      d_val_stage, n_valid);
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            valid_vals_in = d_val_stage;
        }

        uint32_t *d_null_vals_buf = nullptr;
        if (with_vals) {
            size_t exec_sel_null = temp_alloc;
            if (HipFail(tenzza::runtime::prim::SelectFlagged(
                    d_temp, exec_sel_null, CountingU32Iter(0u),
                    PredicateFlagIter(nullptr, keys_in->d_valid_bits, 0u, true), d_null_pos,
                    d_num_sel, static_cast<size_t>(n), stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            if (d_vals_in != nullptr && d_vals_in == d_vals_out) {
                GatherU32ByPosKernel<<<GridBlocksFor(n_null), kBlockThreads, 0, stream>>>(
                    d_vals_in, d_null_pos, d_valid_pos, n_null);
                if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                d_null_vals_buf = d_valid_pos;
            }
        }

        size_t exec_sort = temp_alloc;
        if (HipFail(RunRadixSort<CanonT>(d_temp, exec_sort, d_canon_in, d_canon_out, valid_vals_in,
                                         d_vals_out + valid_offset, static_cast<size_t>(n_valid),
                                         with_vals, desc, stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        DecodeCanonKernel<T><<<vgrid, kBlockThreads, 0, stream>>>(
            d_canon_out, dst_keys + valid_offset, n_valid);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemsetAsync(dst_keys + null_offset, 0, static_cast<size_t>(n_null) * sizeof(T),
                                   stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        if (with_vals) {
            const size_t null_u32_bytes = static_cast<size_t>(n_null) * sizeof(uint32_t);
            if (d_vals_in == nullptr) {
                if (HipFail(hipMemcpyAsync(d_vals_out + null_offset, d_null_pos, null_u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            } else if (d_null_vals_buf != nullptr) {
                if (HipFail(hipMemcpyAsync(d_vals_out + null_offset, d_null_vals_buf, null_u32_bytes,
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            } else {
                GatherU32ByPosKernel<<<GridBlocksFor(n_null), kBlockThreads, 0, stream>>>(
                    d_vals_in, d_null_pos, d_vals_out + null_offset, n_null);
                if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (keys_out->d_valid_bits != nullptr) {
        FillValidRangeBitmaskKernel<<<GridBlocksFor((n + 63ULL) >> 6u), kBlockThreads, 0, stream>>>(
            keys_out->d_valid_bits, n, valid_offset, valid_offset + n_valid);
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    // ExecSlotLease teardown synchronizes `stream` before releasing the slot.

    keys_out->row_count = n;
    keys_out->has_nulls = (n_null > 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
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
    const uint32_t ka = tenzza::runtime::prim::FloatToCanonicalOrderKey(a);
    const uint32_t kb = tenzza::runtime::prim::FloatToCanonicalOrderKey(b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}
template <>
__host__ __device__ inline int CompareDuckDbTotalOrder<double>(double a, double b) {
    const uint64_t ka = tenzza::runtime::prim::DoubleToCanonicalOrderKey(a);
    const uint64_t kb = tenzza::runtime::prim::DoubleToCanonicalOrderKey(b);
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
        const bool valid = tenzza::runtime::prim::BitmaskRowValid(src_valid, i);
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
int32_t DispatchMergeSort(const TenzzaColumnView *keys_in, const uint32_t *d_vals_in,
                          uint32_t order_flags, TenzzaColumnView *keys_out, uint32_t *d_vals_out,
                          int32_t device_id) {
    const uint64_t n = keys_in->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const bool desc = (order_flags & TENZZA_ORDER_DESC) != 0u;
    const bool nulls_last = (order_flags & TENZZA_ORDER_NULLS_LAST) != 0u;
    const bool with_vals = (d_vals_out != nullptr);
    const DuckDbMergeCompare<T> comp{desc, nulls_last};

    size_t mk_bytes = 0u;
    size_t u32_bytes = 0u;
    if (MulOverflow(static_cast<size_t>(n), sizeof(MergeKey<T>), &mk_bytes) ||
        MulOverflow(static_cast<size_t>(n), sizeof(uint32_t), &u32_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, temp_bytes,
                                              static_cast<MergeKey<T> *>(nullptr),
                                              static_cast<uint32_t *>(nullptr),
                                              static_cast<size_t>(n), comp, nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    size_t need = 0u;
    if (AddOverflow(AlignUp(mk_bytes), with_vals ? 0u : AlignUp(u32_bytes), &need) ||
        AddOverflow(need, temp_alloc, &need) || AddOverflow(need, kScratchAlign, &need)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    auto *d_mk = ba.Alloc<MergeKey<T>>(static_cast<size_t>(n));
    uint32_t *d_vals_work = with_vals ? d_vals_out : ba.Alloc<uint32_t>(static_cast<size_t>(n));
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_any_null || !d_mk || !d_vals_work || !d_temp) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(n);
    PackMergeKeysKernel<T><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const T *>(keys_in->d_data), keys_in->d_valid_bits, d_mk, d_any_null, n);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    if (with_vals && d_vals_in != nullptr) {
        if (d_vals_in != d_vals_out &&
            HipFail(hipMemcpyAsync(d_vals_out, d_vals_in, u32_bytes, hipMemcpyDeviceToDevice,
                                   stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    } else {
        FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_vals_work, n);
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::MergeSortPairs(d_temp, exec_temp, d_mk, d_vals_work,
                                              static_cast<size_t>(n), comp, stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    UnpackMergeKeysKernel<T><<<grid, kBlockThreads, 0, stream>>>(
        d_mk, static_cast<T *>(keys_out->d_data), keys_out->d_valid_bits, n);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto *h_any_null = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_any_null, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    keys_out->row_count = n;
    keys_out->has_nulls = (*h_any_null != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

inline int32_t ValidateSortArgs(const TenzzaColumnView *keys_in, const uint32_t *d_vals_in,
                                uint32_t order_flags, TenzzaColumnView *keys_out,
                                uint32_t *d_vals_out, int32_t device_id) {
    if (!keys_in || !keys_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    if ((order_flags & ~kValidOrderMask) != 0u) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (keys_in->storage_kind != TENZZA_STORAGE_FLAT ||
        keys_out->storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (keys_in->dtype != keys_out->dtype) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (d_vals_in != nullptr && d_vals_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    switch (keys_in->dtype) {
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F32:
    case TENZZA_DTYPE_F64:
        break;
    default:
        return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (keys_in->row_count > 0u && (!keys_in->d_data || !keys_out->d_data)) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    return TENZZA_PRIM_OK;
}

} // namespace
} // namespace tenzza::runtime::prim_core

// ============================================================================
// Pure-C ABI Exports (Primitives 2-5: Select, Prefix Sum, Radix & Merge Sort)
// ============================================================================

extern "C" int32_t tenzza_prim_select_nonzero(const uint8_t *d_flags_or_null,
                                              const uint64_t *d_bitmask_or_null, uint64_t row_count,
                                              uint32_t *d_out_indices, uint64_t *h_out_count,
                                              int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!h_out_count) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (row_count == 0u) {
        *h_out_count = 0u;
        return TENZZA_PRIM_OK;
    }
    if ((!d_flags_or_null && !d_bitmask_or_null) || !d_out_indices) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (row_count > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const CountingU32Iter in_it(0u);
    const PredicateFlagIter flag_it(d_flags_or_null, d_bitmask_or_null, 0u, false);

    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::SelectFlagged(nullptr, temp_bytes, in_it, flag_it, d_out_indices,
                                             static_cast<uint64_t *>(nullptr),
                                             static_cast<size_t>(row_count), nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    size_t need = 0u;
    if (AddOverflow(temp_alloc, kScratchAlign, &need)) return TENZZA_PRIM_ERR_OVERFLOW;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_num_sel = ba.Alloc<uint64_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_num_sel || !d_temp) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::SelectFlagged(d_temp, exec_temp, in_it, flag_it, d_out_indices,
                                             d_num_sel, static_cast<size_t>(row_count), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    auto *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_cnt, d_num_sel, sizeof(uint64_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    *h_out_count = *h_cnt;
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_prim_prefix_sum(const TenzzaColumnView *src,
                                          const uint8_t *d_segment_heads_or_null, uint8_t exclusive,
                                          TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!src || !dst_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->storage_kind != TENZZA_STORAGE_FLAT ||
        dst_out->storage_kind != TENZZA_STORAGE_FLAT || src->dtype != dst_out->dtype) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    switch (src->dtype) {
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64:
        break;
    default:
        return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (src->row_count == 0u) {
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    if (!src->d_data || !dst_out->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;

    switch (src->dtype) {
    case TENZZA_DTYPE_I32: return DispatchPrefixSum<int32_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TENZZA_DTYPE_U32: return DispatchPrefixSum<uint32_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TENZZA_DTYPE_I64: return DispatchPrefixSum<int64_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TENZZA_DTYPE_U64: return DispatchPrefixSum<uint64_t>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    case TENZZA_DTYPE_F64: return DispatchPrefixSum<double>(src, d_segment_heads_or_null, exclusive, dst_out, device_id);
    default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
}

extern "C" int32_t tenzza_prim_radix_sort(const TenzzaColumnView *keys_in,
                                          const uint32_t *d_vals_in_or_null, uint32_t order_flags,
                                          TenzzaColumnView *keys_out,
                                          uint32_t *d_vals_out_or_null, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t rc = ValidateSortArgs(keys_in, d_vals_in_or_null, order_flags, keys_out,
                                        d_vals_out_or_null, device_id);
    if (rc != TENZZA_PRIM_OK) return rc;
    if (keys_in->row_count == 0u) {
        keys_out->row_count = 0u;
        keys_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    switch (keys_in->dtype) {
    case TENZZA_DTYPE_I32: return DispatchRadixSort<int32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_U32: return DispatchRadixSort<uint32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_I64: return DispatchRadixSort<int64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_U64: return DispatchRadixSort<uint64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_F32: return DispatchRadixSort<float>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_F64: return DispatchRadixSort<double>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
}

extern "C" int32_t tenzza_prim_merge_sort(const TenzzaColumnView *keys_in,
                                          const uint32_t *d_vals_in_or_null, uint32_t order_flags,
                                          TenzzaColumnView *keys_out,
                                          uint32_t *d_vals_out_or_null, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t rc = ValidateSortArgs(keys_in, d_vals_in_or_null, order_flags, keys_out,
                                        d_vals_out_or_null, device_id);
    if (rc != TENZZA_PRIM_OK) return rc;
    if (keys_in->row_count == 0u) {
        keys_out->row_count = 0u;
        keys_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    switch (keys_in->dtype) {
    case TENZZA_DTYPE_I32: return DispatchMergeSort<int32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_U32: return DispatchMergeSort<uint32_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_I64: return DispatchMergeSort<int64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_U64: return DispatchMergeSort<uint64_t>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_F32: return DispatchMergeSort<float>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    case TENZZA_DTYPE_F64: return DispatchMergeSort<double>(keys_in, d_vals_in_or_null, order_flags, keys_out, d_vals_out_or_null, device_id);
    default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
}
