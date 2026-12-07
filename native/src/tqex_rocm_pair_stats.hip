// SPDX-License-Identifier: Apache-2.0
#include "tqex_pair_stats_api.hpp"

#include <algorithm>
#include <atomic>
#include "tqex_gpu_compat.hpp"
#include <memory>

namespace {
using namespace tqex_pair_stats;
using U64 = unsigned long long;
constexpr unsigned Bins = 2048;
constexpr unsigned Block = 256;

struct Slot {
    unsigned representative;
    unsigned count;
};
struct Winner {
    unsigned slot;
    unsigned count;
    U64 sum;
    U64 avg_sum;
    unsigned sum_count;
    unsigned avg_count;
};
struct State {
    Input *rows = nullptr;
    Slot *slots = nullptr;
    unsigned *row_slots = nullptr;
    unsigned *histogram = nullptr;
    unsigned *failed = nullptr;
    unsigned *picked = nullptr;
    Winner *winners = nullptr;
    Result *result = nullptr;
    std::atomic<unsigned> row_count{0};

    ~State() {
        for (void *ptr : {(void *)rows, (void *)slots, (void *)row_slots, (void *)histogram,
                          (void *)failed, (void *)picked, (void *)winners, (void *)result}) {
            if (ptr) (void)hipFree(ptr);
        }
    }
};
constexpr unsigned SlotCount = 2 * MaxRows;

template <class T> bool allocate(T *&ptr, size_t n) {
    return hipMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)) == hipSuccess;
}

__device__ U64 mix(U64 key) {
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
}

__global__ void count_pairs(const Input *rows, unsigned size, Slot *slots,
                            unsigned *row_slots, unsigned *failed) {
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= size) return;
    const Input key = rows[row];
    const unsigned key_valid = key.valid & 3;
    const unsigned base = unsigned(mix(U64(key.wide_key)) ^
                                   mix((U64(uint32_t(key.narrow_key)) << 2) | key_valid));
    for (unsigned probe = 0; probe < 256; ++probe) {
        const unsigned slot = (base + probe) & (SlotCount - 1);
        // The representative points to immutable input that was uploaded
        // before publication. Contenders can compare the complete key immediately.
        const unsigned prior = atomicCAS(&slots[slot].representative, 0u, row + 1);
        if (prior) {
            const Input other = rows[prior - 1];
            if (other.wide_key != key.wide_key || other.narrow_key != key.narrow_key ||
                (other.valid & 3) != key_valid) continue;
        }
        atomicAdd(&slots[slot].count, 1u);
        row_slots[row] = slot;
        return;
    }
    atomicExch(failed, 1u);
}

__global__ void count_histogram(const Slot *slots, unsigned *hist) {
    __shared__ unsigned local[Bins];
    for (unsigned i = threadIdx.x; i < Bins; i += blockDim.x) local[i] = 0;
    __syncthreads();
    unsigned singletons = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < SlotCount;
         i += blockDim.x * gridDim.x) {
        const auto count = slots[i].count;
        if (count == 1) ++singletons;
        else if (count > 1) atomicAdd(local + min(count, Bins - 1), 1u);
    }
    if (singletons) atomicAdd(local + 1, singletons);
    __syncthreads();
    for (unsigned i = threadIdx.x; i < Bins; i += blockDim.x) {
        if (local[i]) atomicAdd(hist + i, local[i]);
    }
}

__global__ void pick_winners(const Slot *slots, unsigned cutoff, unsigned above,
                             unsigned limit, unsigned *picked, Winner *winners) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < SlotCount;
         i += blockDim.x * gridDim.x) {
        const auto count = slots[i].count;
        const auto bin = min(count, Bins - 1);
        if (bin < cutoff) continue;
        const unsigned index = bin > cutoff ? atomicAdd(picked, 1u)
                                             : above + atomicAdd(picked + 1, 1u);
        if (index < limit) winners[index] = {i, count, 0, 0, 0, 0};
    }
}

__global__ void sum_winners(const Input *rows, const unsigned *row_slots, unsigned size,
                            Winner *winners, unsigned count) {
    __shared__ unsigned slots[MaxWindow];
    if (threadIdx.x < count) slots[threadIdx.x] = winners[threadIdx.x].slot;
    __syncthreads();
    for (unsigned r = blockIdx.x * blockDim.x + threadIdx.x; r < size;
         r += blockDim.x * gridDim.x) {
        const auto slot = row_slots[r];
        for (unsigned i = 0; i < count; ++i) {
            if (slot != slots[i]) continue;
            const Input row = rows[r];
            if (row.valid & 4) {
                atomicAdd(&winners[i].sum, U64(int64_t(row.sum_value)));
                atomicAdd(&winners[i].sum_count, 1u);
            }
            if (row.valid & 8) {
                atomicAdd(&winners[i].avg_sum, U64(int64_t(row.avg_value)));
                atomicAdd(&winners[i].avg_count, 1u);
            }
            break;
        }
    }
}

__global__ void export_results(const Slot *slots, const Input *rows,
                               const Winner *winners, Result *output, unsigned count) {
    const auto i = threadIdx.x;
    if (i < count) {
        const auto &w = winners[i];
        output[i] = {rows[slots[w.slot].representative - 1], int64_t(w.sum),
                     int64_t(w.avg_sum), w.count, w.sum_count, w.avg_count};
    }
}

void *create(uint64_t budget) {
    constexpr size_t bytes = sizeof(Input) * MaxRows + sizeof(Slot) * SlotCount +
                             sizeof(unsigned) * (MaxRows + Bins + 3) +
                             (sizeof(Winner) + sizeof(Result)) * MaxWindow;
    if (budget < bytes) return nullptr;
    std::unique_ptr<State> s(new (std::nothrow) State);
    if (!s || !allocate(s->rows, MaxRows) || !allocate(s->slots, SlotCount) ||
        !allocate(s->row_slots, MaxRows) || !allocate(s->histogram, Bins) ||
        !allocate(s->failed, 1) || !allocate(s->picked, 2) ||
        !allocate(s->winners, MaxWindow) || !allocate(s->result, MaxWindow)) return nullptr;
    const auto stream = hipStreamPerThread;
    if (hipMemsetAsync(s->slots, 0, sizeof(Slot) * SlotCount, stream) != hipSuccess ||
        hipMemsetAsync(s->failed, 0, sizeof(unsigned), stream) != hipSuccess ||
        hipMemsetAsync(s->histogram, 0, sizeof(unsigned) * Bins, stream) != hipSuccess ||
        hipMemsetAsync(s->picked, 0, 2 * sizeof(unsigned), stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) return nullptr;
    return s.release();
}

int push(void *opaque, const Input *rows, unsigned size) {
    auto &s = *static_cast<State *>(opaque);
    if (!size || size > BatchRows) return -1;
    const auto start = s.row_count.fetch_add(size);
    if (start > MaxRows - size) return 1;
    auto stream = hipStreamPerThread;
    if (hipMemcpyAsync(s.rows + start, rows, sizeof(Input) * size,
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        return -1;
    }
    return hipStreamSynchronize(stream) == hipSuccess ? 0 : -1;
}

int finish(void *opaque, unsigned window, Result *output, unsigned *written) {
    auto &s = *static_cast<State *>(opaque);
    if (!window || window > MaxWindow) return -1;
    *written = 0;
    const auto rows = s.row_count.load();
    if (!rows) return 0;
    const auto stream = hipStreamPerThread;
    auto read = [&](void *host, const void *device, size_t bytes) {
        return hipMemcpyAsync(host, device, bytes, hipMemcpyDeviceToHost, stream) == hipSuccess &&
               hipStreamSynchronize(stream) == hipSuccess;
    };
    count_pairs<<<(rows + Block - 1) / Block, Block, 0, stream>>>(
        s.rows, rows, s.slots, s.row_slots, s.failed);
    unsigned failed;
    if (hipGetLastError() != hipSuccess || !read(&failed, s.failed, sizeof(failed))) return -1;
    if (failed) return 1;
    count_histogram<<<512, Block, 0, stream>>>(s.slots, s.histogram);
    unsigned histogram[Bins];
    if (hipGetLastError() != hipSuccess ||
        !read(histogram, s.histogram, sizeof(histogram))) return -1;
    unsigned above = 0;
    unsigned cutoff = Bins - 1;
    for (; cutoff > 1 && above + histogram[cutoff] < window; --cutoff) above += histogram[cutoff];
    // Counts in the last bin are distinct when saturated. Retry if we would
    // have to discard any of them before examining their exact counts.
    if (cutoff == Bins - 1 && histogram[cutoff] > window) return 1;
    const unsigned count = std::min(window, above + histogram[cutoff]);
    if (!count) return 0;
    pick_winners<<<512, Block, 0, stream>>>(s.slots, cutoff, above, count, s.picked, s.winners);
    if (hipGetLastError() != hipSuccess) return -1;
    sum_winners<<<512, Block, 0, stream>>>(s.rows, s.row_slots, rows, s.winners, count);
    if (hipGetLastError() != hipSuccess) return -1;
    export_results<<<1, MaxWindow, 0, stream>>>(s.slots, s.rows, s.winners, s.result, count);
    if (hipGetLastError() != hipSuccess || !read(output, s.result, sizeof(Result) * count)) return -1;
    std::sort(output, output + count, [](const Result &a, const Result &b) { return a.count > b.count; });
    *written = count;
    return 0;
}

void destroy(void *opaque) { delete static_cast<State *>(opaque); }
} // namespace

extern "C" const tqex_pair_stats::API *tqex_rocm_pair_stats_v1() {
    static const tqex_pair_stats::API api = {create, push, finish, destroy};
    return &api;
}
