// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_string_kernels.hpp"

#include <hip/hip_runtime.h>

namespace {

constexpr unsigned kThreads = 256;

unsigned Blocks(int64_t rows) {
    return static_cast<unsigned>((rows - 1) / kThreads + 1);
}

const char *LaunchError() {
    const auto status = hipGetLastError();
    return status == hipSuccess ? nullptr : hipGetErrorString(status);
}

__global__ void FingerprintRows(const int64_t *starts, const int64_t *lengths,
                                const uint8_t *bytes, int64_t rows,
                                int64_t *primary, int64_t *secondary) {
    const auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    constexpr uint64_t base1 = 1315423911;
    constexpr uint64_t base2 = 2654435761;
    constexpr int64_t width = 7;
    constexpr int64_t samples = 9;
    const auto start = starts[row];
    const auto length = lengths[row];
    const auto last_base = length > width ? length - width : 0;
    // Match the tensor encoder's sampled base-257 words and wrapping arithmetic.
    auto first = uint64_t(length) * base1;
    auto second = uint64_t(length) * base2;
    for (int64_t sample = 0; sample < samples; ++sample) {
        const auto pos = (last_base * sample) / (samples - 1);
        uint64_t word = 0;
        for (int64_t i = 0; i < width; ++i) {
            word = word * 257 + (pos + i < length ? uint64_t(bytes[start + pos + i]) + 1 : 0);
        }
        first = first * base1 + word;
        second = second * base2 + word * (sample + 1);
    }
    primary[row] = static_cast<int64_t>(first);
    secondary[row] = static_cast<int64_t>(second);
}

__global__ void CompareGroupRows(const int64_t *starts, const int64_t *lengths,
                                 const uint8_t *bytes, const int64_t *row_groups,
                                 const int64_t *group_first, int64_t rows, bool *equal) {
    const auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const auto other = group_first[row_groups[row]];
    const auto length = lengths[row];
    if (row == other || length != lengths[other]) {
        equal[row] = row == other;
        return;
    }
    const auto start = starts[row];
    const auto other_start = starts[other];
    for (int64_t i = 0; i < length; ++i) {
        if (bytes[start + i] != bytes[other_start + i]) {
            equal[row] = false;
            return;
        }
    }
    equal[row] = true;
}

__device__ int CompareStringSlices(const uint8_t *left_bytes, int64_t left_start, int64_t left_length,
                                   const uint8_t *right_bytes, int64_t right_start, int64_t right_length) {
    const auto common = left_length < right_length ? left_length : right_length;
    for (int64_t i = 0; i < common; ++i) {
        const auto l = left_bytes[left_start + i];
        const auto r = right_bytes[right_start + i];
        if (l != r) {
            return int(l) - int(r);
        }
    }
    return (left_length > right_length) - (left_length < right_length);
}

__global__ void CompareStringOrder(const int64_t *left_starts, const int64_t *left_lengths,
                                   const uint8_t *left_bytes, const int64_t *right_starts,
                                   const int64_t *right_lengths, const uint8_t *right_bytes,
                                   int64_t rows, bool *less) {
    const auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows) {
        less[row] = CompareStringSlices(left_bytes, left_starts[row], left_lengths[row],
                                        right_bytes, right_starts[row], right_lengths[row]) < 0;
    }
}

__global__ void ReduceGroupedStringMin(const int64_t *groups, const int64_t *starts,
                                       const int64_t *lengths, const uint8_t *bytes,
                                       int32_t rows, int32_t *winner_by_group) {
    const auto index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows) {
        return;
    }
    const auto row = static_cast<int32_t>(index);
    const auto start = starts[row];
    const auto length = lengths[row];
    auto *slot = winner_by_group + groups[row];
    auto previous = __hip_atomic_load(slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    // Each successful update decreases (value, row). A failed CAS supplies
    // the new winner to compare, with no lock or dependency on another lane.
    while (true) {
        if (previous != rows) {
            const auto order = CompareStringSlices(bytes, start, length,
                                                   bytes, starts[previous], lengths[previous]);
            if (order > 0 || (order == 0 && row >= previous)) {
                return;
            }
        }
        const auto observed = atomicCAS(slot, previous, row);
        if (observed == previous) {
            return;
        }
        previous = observed;
    }
}

template <bool Domain, bool Length>
__global__ void TransformRows(const int64_t *offsets, const uint8_t *bytes,
                              int64_t rows, int64_t *domain_starts,
                              int64_t *domain_lengths, int64_t *utf8_lengths) {
    const auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const auto begin = offsets[row];
    const auto end = offsets[row + 1];
    auto host = begin;
    auto host_end = end;
    if constexpr (Domain) {
        if (end - begin >= 7 && bytes[begin] == 'h' && bytes[begin + 1] == 't' &&
            bytes[begin + 2] == 't' && bytes[begin + 3] == 'p') {
            auto colon = begin + 4;
            if (bytes[colon] == 's') {
                ++colon;
            }
            if (end - colon >= 3 && bytes[colon] == ':' &&
                bytes[colon + 1] == '/' && bytes[colon + 2] == '/') {
                const auto first = colon + 3;
                auto slash = first;
                while (slash < end && bytes[slash] != '/') {
                    ++slash;
                }
                if (slash > first && slash < end) {
                    auto path = slash + 1;
                    while (path < end && bytes[path] != '\n') {
                        ++path;
                    }
                    if (path == end) {
                        host = first;
                        host_end = slash;
                        // The optional prefix can only be removed if the
                        // remaining capture is nonempty.
                        if (slash - first > 4 && bytes[first] == 'w' &&
                            bytes[first + 1] == 'w' && bytes[first + 2] == 'w' &&
                            bytes[first + 3] == '.') {
                            host += 4;
                        }
                    }
                }
            }
        }
        domain_starts[row] = host;
        domain_lengths[row] = host_end - host;
    }
    if constexpr (Length) {
        int64_t count = 0;
        for (auto pos = begin; pos < end; ++pos) {
            count += (bytes[pos] & 0xC0) != 0x80;
        }
        utf8_lengths[row] = count;
    }
}

} // namespace

const char *TqexRocmStringRows(const int64_t *offsets, const uint8_t *bytes,
                             int64_t rows, int64_t *domain_starts,
                             int64_t *domain_lengths, int64_t *utf8_lengths,
                             void *stream_handle) {
    if (rows == 0) {
        return nullptr;
    }
    const auto blocks = Blocks(rows);
    const auto stream = static_cast<hipStream_t>(stream_handle);
    if (domain_starts && utf8_lengths) {
        TransformRows<true, true><<<blocks, kThreads, 0, stream>>>(
            offsets, bytes, rows, domain_starts, domain_lengths, utf8_lengths);
    } else if (domain_starts) {
        TransformRows<true, false><<<blocks, kThreads, 0, stream>>>(
            offsets, bytes, rows, domain_starts, domain_lengths, nullptr);
    } else {
        TransformRows<false, true><<<blocks, kThreads, 0, stream>>>(
            offsets, bytes, rows, nullptr, nullptr, utf8_lengths);
    }
    return LaunchError();
}

const char *TqexRocmStringFingerprints(const int64_t *starts, const int64_t *lengths,
                                     const uint8_t *bytes, int64_t rows,
                                     int64_t *primary, int64_t *secondary, void *stream) {
    if (rows == 0) {
        return nullptr;
    }
    FingerprintRows<<<Blocks(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        starts, lengths, bytes, rows, primary, secondary);
    return LaunchError();
}

const char *TqexRocmStringGroupEquality(const int64_t *starts, const int64_t *lengths,
                                      const uint8_t *bytes, const int64_t *row_groups,
                                      const int64_t *group_first, int64_t rows,
                                      bool *equal, void *stream) {
    if (rows == 0) {
        return nullptr;
    }
    CompareGroupRows<<<Blocks(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        starts, lengths, bytes, row_groups, group_first, rows, equal);
    return LaunchError();
}

const char *TqexRocmStringLess(const int64_t *left_starts, const int64_t *left_lengths,
                             const uint8_t *left_bytes, const int64_t *right_starts,
                             const int64_t *right_lengths, const uint8_t *right_bytes,
                             int64_t rows, bool *less, void *stream) {
    if (rows == 0) {
        return nullptr;
    }
    CompareStringOrder<<<Blocks(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        left_starts, left_lengths, left_bytes, right_starts, right_lengths, right_bytes,
        rows, less);
    return LaunchError();
}

const char *TqexRocmGroupedStringMin(const int64_t *groups, const int64_t *starts,
                                   const int64_t *lengths, const uint8_t *bytes,
                                   int32_t rows, int32_t *winner_by_group, void *stream) {
    if (rows == 0) {
        return nullptr;
    }
    ReduceGroupedStringMin<<<Blocks(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        groups, starts, lengths, bytes, rows, winner_by_group);
    return LaunchError();
}
