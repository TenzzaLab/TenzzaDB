#pragma once

#include "runtime/gpu_compat.hpp"
#include <cstdint>

namespace tenzza::storage::tzdb::delta {

struct RowRange {
    uint64_t offset;
    uint64_t count;

    __host__ __device__ uint64_t Words() const {
        return count / 64u + (count % 64u != 0u);
    }

    __device__ uint64_t ValidBits(uint64_t word) const {
        const uint64_t remaining = count - word * 64u;
        return remaining >= 64u ? UINT64_MAX : (uint64_t{1} << remaining) - 1u;
    }

    __device__ uint64_t LoadShiftedDeleteWord(const uint64_t *bits, uint64_t word) const {
        const uint64_t index = offset / 64u + word;
        const unsigned shift = static_cast<unsigned>(offset % 64u);
        uint64_t deleted = bits[index] >> shift;
        if (shift != 0u && count - word * 64u > 64u - shift) {
            deleted |= bits[index + 1u] << (64u - shift);
        }
        return deleted;
    }

    __device__ uint64_t AliveWord(const uint64_t *bits, uint64_t word) const {
        return ~LoadShiftedDeleteWord(bits, word) & ValidBits(word);
    }
};

}
