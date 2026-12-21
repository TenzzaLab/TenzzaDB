// SPDX-License-Identifier: Apache-2.0
// Branch-free skew-resilient 1:N join expansion:
//   - tenzza_join_skew_expand_eval
// One GPU thread per output match with O(log P) upper_bound over exclusive match offsets.
// Zero warp divergence even when 1 probe row fans out to 100K+ matches while peers match 0.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).

#include "ops/join/join_skew_expand.hpp"

#include <limits>

namespace tenzza::join::skew_expand {
namespace {

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || device_id < 0 || device_id >= count ||
        HipFail(hipSetDevice(device_id))) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    return TENZZA_JOIN_OK;
}

struct ScopedDevBuf {
    void *ptr = nullptr;
    int32_t device_id = 0;

    explicit ScopedDevBuf(int32_t dev) : device_id(dev) {}
    ScopedDevBuf(const ScopedDevBuf &) = delete;
    ScopedDevBuf &operator=(const ScopedDevBuf &) = delete;

    bool Alloc(uint64_t bytes) {
        Reset();
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, device_id) == TENZZA_PRIM_OK && ptr != nullptr;
    }

    void Reset() {
        if (ptr != nullptr) {
            (void)tenzza_device_free(ptr, device_id);
            ptr = nullptr;
        }
    }

    template <typename T>
    T *As() const {
        return static_cast<T *>(ptr);
    }

    ~ScopedDevBuf() { Reset(); }
};

__device__ __forceinline__ uint64_t UpperBoundU64(const uint64_t *__restrict__ arr,
                                                  uint64_t n,
                                                  uint64_t target) {
    uint64_t lo = 0ULL;
    uint64_t hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (arr[mid] <= target) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void WidenU32ToU64Kernel(const uint32_t *__restrict__ d_src,
                                    uint64_t n,
                                    uint64_t *__restrict__ d_dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_dst[i] = static_cast<uint64_t>(d_src[i]);
    }
}

__global__ void SkewExpandSliceKernel(const uint64_t *__restrict__ d_match_offsets,
                                      const int32_t *__restrict__ d_build_row_ids_by_slot,
                                      const uint32_t *__restrict__ d_probe_start_slots,
                                      uint64_t num_probe_rows,
                                      uint64_t slice_offset,
                                      uint64_t slice_count,
                                      int32_t *__restrict__ d_out_probe_ids,
                                      int32_t *__restrict__ d_out_build_ids,
                                      const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t local_idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         local_idx < slice_count; local_idx += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint64_t out_idx = slice_offset + local_idx;
        const uint64_t ub = UpperBoundU64(d_match_offsets, num_probe_rows, out_idx);
        const uint64_t probe_idx = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
        const uint64_t local_k = out_idx - d_match_offsets[probe_idx];
        const uint32_t start_slot = d_probe_start_slots[probe_idx];

        d_out_probe_ids[local_idx] = static_cast<int32_t>(probe_idx);
        if (start_slot == kNullSlotSentinel || d_build_row_ids_by_slot == nullptr) {
            d_out_build_ids[local_idx] = -1;
        } else {
            d_out_build_ids[local_idx] =
                d_build_row_ids_by_slot[static_cast<uint64_t>(start_slot) + local_k];
        }
    }
}

} // namespace

int32_t LaunchSkewExpandSlice(const uint64_t *d_match_offsets,
                              const int32_t *d_build_row_ids_by_slot,
                              const uint32_t *d_probe_start_slots,
                              uint64_t num_probe_rows,
                              uint64_t slice_offset,
                              uint64_t slice_count,
                              int32_t *d_out_probe_ids,
                              int32_t *d_out_build_ids,
                              hipStream_t stream,
                              const volatile uint32_t *d_abort_flag) {
    if (slice_count == 0ULL) return TENZZA_JOIN_OK;
    if (!d_match_offsets || !d_probe_start_slots || !d_out_probe_ids || !d_out_build_ids ||
        num_probe_rows == 0ULL) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const uint32_t grid = GridBlocksFor(slice_count);
    SkewExpandSliceKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_match_offsets, d_build_row_ids_by_slot, d_probe_start_slots, num_probe_rows,
        slice_offset, slice_count, d_out_probe_ids, d_out_build_ids, d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    return TENZZA_JOIN_OK;
}

} // namespace tenzza::join::skew_expand

extern "C" int32_t tenzza_join_skew_expand_eval(const uint32_t *d_match_counts,
                                                const uint64_t *d_match_offsets,
                                                const int32_t *d_build_row_ids_by_slot,
                                                const uint32_t *d_probe_start_slots,
                                                uint64_t num_probe_rows,
                                                uint64_t total_matches,
                                                int32_t *d_out_probe_ids,
                                                int32_t *d_out_build_ids,
                                                int32_t device_id) {
    using namespace tenzza::join::skew_expand;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_JOIN_OK) return dev_rc;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if (total_matches == 0ULL) return TENZZA_JOIN_OK;

    if (num_probe_rows == 0ULL || !d_probe_start_slots || !d_out_probe_ids || !d_out_build_ids) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (num_probe_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (!d_match_offsets && !d_match_counts) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }

    ScopedDevBuf tmp_counts_u64(device_id);
    ScopedDevBuf tmp_offs_u64(device_id);
    const uint64_t *eff_offsets = d_match_offsets;
    if (eff_offsets == nullptr) {
        if (num_probe_rows > (std::numeric_limits<uint64_t>::max() / sizeof(uint64_t))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        const uint64_t u64_bytes = num_probe_rows * sizeof(uint64_t);
        if (!tmp_counts_u64.Alloc(u64_bytes) || !tmp_offs_u64.Alloc(u64_bytes)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        WidenU32ToU64Kernel<<<GridBlocksFor(num_probe_rows), kBlockThreads, 0, nullptr>>>(
            d_match_counts, num_probe_rows, tmp_counts_u64.As<uint64_t>());
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const int32_t wrc = tenzza::runtime::WaitStreamCooperative(nullptr, 0ULL);
        if (wrc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (wrc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

        TenzzaColumnView src_v{};
        src_v.d_data = tmp_counts_u64.ptr;
        src_v.row_count = num_probe_rows;
        src_v.dtype = TENZZA_DTYPE_U64;
        src_v.storage_kind = TENZZA_STORAGE_FLAT;

        TenzzaColumnView dst_v{};
        dst_v.d_data = tmp_offs_u64.ptr;
        dst_v.row_count = num_probe_rows;
        dst_v.dtype = TENZZA_DTYPE_U64;
        dst_v.storage_kind = TENZZA_STORAGE_FLAT;

        const int32_t prc = tenzza_prim_prefix_sum(&src_v, nullptr, /*exclusive=*/1u, &dst_v,
                                                   device_id);
        if (prc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (prc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        eff_offsets = tmp_offs_u64.As<uint64_t>();
    }

    const volatile uint32_t *d_abort_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    const int32_t lrc = LaunchSkewExpandSlice(
        eff_offsets, d_build_row_ids_by_slot, d_probe_start_slots, num_probe_rows, 0ULL,
        total_matches, d_out_probe_ids, d_out_build_ids, nullptr, d_abort_flag);
    if (lrc != TENZZA_JOIN_OK) return lrc;

    const int32_t wrc = tenzza::runtime::WaitStreamCooperative(nullptr, 0ULL);
    if (wrc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (wrc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    return TENZZA_JOIN_OK;
}
