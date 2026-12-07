// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_grouped_int128.hpp"

#include <algorithm>

namespace {
__device__ int64_t WriteNormalizedDigit(int64_t value, int64_t &digit) {
    constexpr int64_t base = int64_t{1} << 32;
    digit = static_cast<uint32_t>(value);
    // Subtracting the unsigned remainder yields an exact multiple of base,
    // including for negative values and INT64_MIN.
    return (value - digit) / base;
}

enum class BatchRepresentation { None, Limbs, Signed64 };

template <BatchRepresentation Format, bool Sparse = false>
__global__ void AddInt128Limbs(TqexRocmInt128Input current, TqexRocmInt128Input batch,
                             const int64_t *signed_batch, TqexRocmInt128Output output,
                             int64_t count, int64_t high_min, int64_t high_max,
                             int32_t *overflow, const int64_t *group_ids = nullptr) {
    const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        int64_t delta[4]{};
        if constexpr (Format == BatchRepresentation::Signed64) {
            const auto partial = signed_batch[i];
            delta[0] = static_cast<uint32_t>(partial);
            delta[1] = static_cast<uint64_t>(partial) >> 32;
            delta[2] = partial < 0 ? UINT32_MAX : 0;
            delta[3] = partial < 0 ? -1 : 0;
        } else if constexpr (Format == BatchRepresentation::Limbs) {
            for (int limb = 0; limb < 4; ++limb) {
                delta[limb] = batch.limbs[limb][i];
            }
        }
        const auto group = Sparse ? group_ids[i] : i;
        int64_t carry = 0;
        for (int limb = 0; limb < 3; ++limb) {
            const auto value = current.limbs[limb][group] + delta[limb] + carry;
            carry = WriteNormalizedDigit(value, output.limbs[limb][i]);
        }
        const auto signed_high = current.limbs[3][group] + delta[3] + carry;
        output.limbs[3][i] = signed_high;
        if (signed_high < high_min || signed_high > high_max) {
            atomicExch(overflow, 1);
        }
    }
}

__global__ void WriteInt128Groups(TqexRocmInt128Input updated, TqexRocmInt128Output state,
                                  const int64_t *group_ids, int64_t count) {
    const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const auto group = group_ids[i];
        for (int limb = 0; limb < 4; ++limb) {
            state.limbs[limb][group] = updated.limbs[limb][i];
        }
    }
}

constexpr int kThreads = 256;

int BlocksForRows(int64_t count) {
    return static_cast<int>(std::min<int64_t>(1 + (count - 1) / kThreads, 65535));
}

} // namespace

hipError_t TqexRocmAddInt128Limbs(
    TqexRocmInt128Input current, TqexRocmInt128Input batch,
    TqexRocmInt128Output output, int64_t count, int64_t high_min, int64_t high_max,
    int32_t *overflow, hipStream_t stream, const int64_t *signed_batch,
    const int64_t *group_ids) {
    const auto blocks = BlocksForRows(count);
    if (group_ids) {
        AddInt128Limbs<BatchRepresentation::Signed64, true><<<blocks, kThreads, 0, stream>>>(
            current, batch, signed_batch, output, count, high_min, high_max, overflow, group_ids);
    } else if (signed_batch) {
        AddInt128Limbs<BatchRepresentation::Signed64><<<blocks, kThreads, 0, stream>>>(
            current, batch, signed_batch, output, count, high_min, high_max, overflow);
    } else if (batch.limbs[0]) {
        AddInt128Limbs<BatchRepresentation::Limbs><<<blocks, kThreads, 0, stream>>>(
            current, batch, nullptr, output, count, high_min, high_max, overflow);
    } else {
        AddInt128Limbs<BatchRepresentation::None><<<blocks, kThreads, 0, stream>>>(
            current, batch, nullptr, output, count, high_min, high_max, overflow);
    }
    return hipGetLastError();
}

hipError_t TqexRocmWriteInt128Groups(
    TqexRocmInt128Input updated, TqexRocmInt128Output state,
    const int64_t *group_ids, int64_t count, hipStream_t stream) {
    WriteInt128Groups<<<BlocksForRows(count), kThreads, 0, stream>>>(
        updated, state, group_ids, count);
    return hipGetLastError();
}
