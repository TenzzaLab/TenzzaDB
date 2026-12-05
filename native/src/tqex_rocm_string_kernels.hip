// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_string_kernels.hpp"

#include "tqex_gpu_compat.hpp"
#ifdef TQEX_GPU_BACKEND_ROCM
#include <rocprim/device/device_radix_sort.hpp>
#else
#include <cub/device/device_radix_sort.cuh>
#endif

namespace {

constexpr unsigned kThreads = 256;

__global__ void MergeRuns(RocmLookupRunInput left, RocmLookupRunInput right, RocmLookupRunOutput out) {
    const auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool from_left = row < left.size;
    const auto src = from_left ? left : right;
    const auto other = from_left ? right : left;
    const auto i = from_left ? row : row - left.size;
    if (i >= src.size) {
        return;
    }
    const auto key = src.primary[i];
    int64_t lo = 0, hi = other.size;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        // Equal keys in the left run precede equal keys in the right run.
        const auto other_key = other.primary[mid];
        if (other_key < key || (!from_left && other_key == key)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const auto dest = i + lo;
    out.primary[dest] = key;
    out.secondary[dest] = src.secondary[i];
    out.lengths[dest] = src.lengths[i];
    out.ids[dest] = src.ids[i];
}

unsigned Blocks(int64_t rows) {
    return static_cast<unsigned>((rows - 1) / kThreads + 1);
}

const char *LaunchError() {
    const auto status = hipGetLastError();
    return status == hipSuccess ? nullptr : hipGetErrorString(status);
}

// Cooperate within each row. No byte-sized owner map or offset search.
constexpr unsigned kCopyLanes = 16;
__global__ void PackStringRows(const int64_t *starts, const int64_t *offsets,
                               const uint8_t *bytes, int64_t rows, uint8_t *packed) {
    const auto row = int64_t(blockIdx.x) * (kThreads / kCopyLanes) + threadIdx.x / kCopyLanes;
    if (row >= rows) {
        return;
    }
    const auto dest = offsets[row];
    const auto length = offsets[row + 1] - dest;
    const auto src = starts[row];
    for (int64_t i = threadIdx.x % kCopyLanes; i < length; i += kCopyLanes) {
        packed[dest + i] = bytes[src + i];
    }
}

__global__ void FingerprintRows(const int64_t *starts, const int64_t *lengths,
                                const uint8_t *bytes, int64_t rows,
                                int64_t *primary, int64_t *secondary) {
    const auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const auto start = starts[row];
    const auto length = lengths[row];
    constexpr int64_t width = sizeof(uint64_t);
    constexpr uint64_t base1 = 0x9e3779b185ebca87ULL;
    constexpr uint64_t base2 = 0xc2b2ae3d27d4eb4fULL;
    // Sampled words leave gaps in long strings. Mix every byte into the
    // candidate fingerprints; the exact comparer still decides membership.
    auto first = uint64_t(length) * base1;
    auto second = uint64_t(length) * base2;
    int64_t pos = 0;
    for (; length - pos >= width; pos += width) {
        uint64_t word;
        __builtin_memcpy(&word, bytes + start + pos, sizeof(word));
        first = (first ^ word) * base1;
        second = (second + word) * base2;
    }
    uint64_t tail = 0;
    for (int64_t shift = 0; pos < length; ++pos, shift += 8) {
        tail |= uint64_t(bytes[start + pos]) << shift;
    }
    first = (first ^ tail) * base1;
    second = (second + tail) * base2;
    first ^= first >> 33;
    second ^= second >> 29;
    first *= 0xff51afd7ed558ccdULL;
    second *= 0x165667b19e3779f9ULL;
    first ^= first >> 33;
    second ^= second >> 32;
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

__global__ void EqualStringPairs(RocmIndexedStrings left, RocmIndexedStrings right, int64_t rows, bool *out) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const auto l = left.ids[i], r = right.ids[i];
    const auto a = left.offsets[l], b = right.offsets[r];
    const auto n = left.offsets[l+1] - a;
    out[i] = n == right.offsets[r+1] - b && CompareStringSlices(left.bytes, a, n, right.bytes, b, n) == 0;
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

__global__ void ExactPairLookup(const int64_t *a, const int64_t *b, int64_t n, const int64_t *ra,
                                const int64_t *rb, const int64_t *ids, int64_t m, int64_t *out) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || out[i] >= 0) return;
    const auto x = a[i], y = b[i];
    int64_t lo = 0, hi = m;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        const auto p = ra[mid];
        if (p < x || (p == x && rb[mid] < y)) lo = mid + 1;
        else hi = mid;
    }
    if (lo < m && ra[lo] == x && rb[lo] == y) out[i] = ids[lo];
}

__global__ void MarkDistinct(const int64_t *starts, const int64_t *lengths, const uint8_t *bytes,
                             const int64_t *hash, int rows, int *table, int mask, bool *winners, int *failed) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int slot = static_cast<uint64_t>(hash[row]) & mask;
    for (int step = 0; step < 128; ++step, slot = (slot + 1) & mask) {
        // The published row references immutable input. No earliest-row ordering is needed for DISTINCT.
        const int other = atomicCAS(table + slot, -1, row);
        if (other < 0) { winners[row] = true; return; }
        if (hash[row] == hash[other] && lengths[row] == lengths[other] &&
            CompareStringSlices(bytes, starts[row], lengths[row], bytes, starts[other], lengths[other]) == 0) {
            winners[row] = false;
            return;
        }
    }
    atomicExch(failed, 1);
}

__global__ void IndexLocalRows(const int64_t *starts, const int64_t *lengths,
                               const uint8_t *bytes, const int64_t *primary,
                               int rows, int *table, int mask, int *slots, int *failed) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    int slot = static_cast<uint64_t>(primary[row]) & mask;
    for (int probe = 0; probe < 64; ++probe, slot = (slot + 1) & mask) {
        const int previous = atomicCAS(table + slot, -1, row);
        if (previous < 0) {
            slots[row] = slot;
            return;
        }
        if (primary[previous] != primary[row]) {
            continue;
        }
        const auto length = lengths[row];
        if (length != lengths[previous] || CompareStringSlices(
                bytes, starts[row], length, bytes, starts[previous], length) != 0) {
            break;
        }
        // Once occupied, a slot may only change to an earlier byte-equal row.
        if (row < previous) {
            atomicMin(table + slot, row);
        }
        slots[row] = slot;
        return;
    }
    slots[row] = -1;
    atomicExch(failed, 1);
}

__global__ void ReadLocalFirstRows(const int *table, const int *slots, int rows, int64_t *first) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        first[row] = slots[row] < 0 ? -1 : table[slots[row]];
    }
}

__global__ void LookupStringRows(RocmStringLookupView q, RocmStringLookupView run,
                                 const int64_t *lengths, const int64_t *ids,
                                 int64_t *matches, int64_t *counts) {
    const auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= q.rows || matches[row] != -1) {
        return;
    }
    const auto primary = q.primary[row];
    int64_t lo = 0, hi = run.rows;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (run.primary[mid] < primary) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const auto start = q.offsets[row];
    const auto length = q.offsets[row + 1] - start;
    int64_t match = -1, candidates = 0, exact = 0;
    for (auto i = lo; i < run.rows && run.primary[i] == primary; ++i) {
        ++candidates;
        if (run.secondary[i] != q.secondary[row] || lengths[i] != length) {
            continue;
        }
        ++exact;
        const auto id = ids[i];
        const auto other = run.offsets[id];
        if (run.offsets[id + 1] - other == length &&
            CompareStringSlices(q.bytes, start, length, run.bytes, other, length) == 0) {
            // -2 signals two exact matches in one immutable run.
            match = match == -1 ? id : -2;
        }
    }
    matches[row] = match;
    if (counts && candidates) {
        atomicAdd(reinterpret_cast<unsigned long long *>(counts), candidates);
        atomicAdd(reinterpret_cast<unsigned long long *>(counts + 1), exact);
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

const char *TqexRocmRadixPairs(void *scratch, std::size_t &size, const int64_t *keys,
                              int64_t *sorted, const int64_t *indices, int64_t *order,
                              int64_t rows, void *stream) {
#ifdef TQEX_GPU_BACKEND_ROCM
    const auto status = rocprim::radix_sort_pairs(scratch, size, keys, sorted, indices, order,
                                                  rows, 0, 64, static_cast<hipStream_t>(stream));
#else
    const auto status = cub::DeviceRadixSort::SortPairs(
        scratch, size, keys, sorted, indices, order, rows, 0, 64,
        static_cast<cudaStream_t>(stream));
#endif
    return status == hipSuccess ? nullptr : hipGetErrorString(status);
}

const char *TqexRocmExactPairLookup(const int64_t *a, const int64_t *b, int64_t n, const int64_t *ra,
                                    const int64_t *rb, const int64_t *ids, int64_t m, int64_t *out, void *stream) {
    if (n == 0) return nullptr;
    ExactPairLookup<<<Blocks(n), kThreads, 0, static_cast<hipStream_t>(stream)>>>(a, b, n, ra, rb, ids, m, out);
    return LaunchError();
}

const char *TqexRocmDistinctMask(const int64_t *starts, const int64_t *lengths, const uint8_t *bytes,
                                 const int64_t *hash, int rows, int *table, int capacity,
                                 bool *winners, int *failed, void *stream) {
    MarkDistinct<<<Blocks(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        starts, lengths, bytes, hash, rows, table, capacity - 1, winners, failed);
    return LaunchError();
}

const char *TqexRocmLocalRepresentatives(const int64_t *starts, const int64_t *lengths,
                                         const uint8_t *bytes, const int64_t *primary,
                                         int rows, int *table, int capacity, int *slots,
                                         int64_t *representatives, int *failed, void *stream_handle) {
    auto stream = static_cast<hipStream_t>(stream_handle);
    IndexLocalRows<<<Blocks(rows), kThreads, 0, stream>>>(starts, lengths, bytes, primary, rows,
                                                         table, capacity - 1, slots, failed);
    if (const auto *error = LaunchError()) {
        return error;
    }
    ReadLocalFirstRows<<<Blocks(rows), kThreads, 0, stream>>>(table, slots, rows, representatives);
    return LaunchError();
}

const char *TqexRocmMergeRuns(RocmLookupRunInput left, RocmLookupRunInput right,
                              RocmLookupRunOutput out, void *stream) {
    MergeRuns<<<Blocks(left.size + right.size), kThreads, 0, static_cast<hipStream_t>(stream)>>>(left, right, out);
    return LaunchError();
}

const char *TqexRocmStringLookup(RocmStringLookupView queries, RocmStringLookupView run,
                                const int64_t *run_lengths, const int64_t *run_ids,
                                int64_t *matches, int64_t *counts, void *stream) {
    if (queries.rows && run.rows) {
        LookupStringRows<<<Blocks(queries.rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
            queries, run, run_lengths, run_ids, matches, counts);
        return LaunchError();
    }
    return nullptr;
}

const char *TqexRocmPackStrings(const int64_t *starts, const int64_t *offsets,
                               const uint8_t *bytes, int64_t rows,
                               uint8_t *packed, void *stream) {
    if (rows == 0) {
        return nullptr;
    }
    const auto blocks = static_cast<unsigned>((rows - 1) / (kThreads / kCopyLanes) + 1);
    PackStringRows<<<blocks, kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        starts, offsets, bytes, rows, packed);
    return LaunchError();
}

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

const char *TqexRocmStringPairEquality(RocmIndexedStrings left, RocmIndexedStrings right,
                                      int64_t count, bool *out, void *stream) {
    if (!count) return nullptr;
    EqualStringPairs<<<Blocks(count), kThreads, 0, static_cast<hipStream_t>(stream)>>>(left, right, count, out);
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
