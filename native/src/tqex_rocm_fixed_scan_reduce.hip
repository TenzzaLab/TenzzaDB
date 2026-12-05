// SPDX-License-Identifier: Apache-2.0
#include "tqex_fixed_scan_reduce_api.hpp"
#include "tqex_gpu_compat.hpp"
#ifdef TQEX_GPU_BACKEND_ROCM
#include <rocprim/block/block_reduce.hpp>
#else
#include <cub/block/block_reduce.cuh>
#endif
#include <memory>

namespace {
using namespace tqex_fixed_scan_reduce;
constexpr unsigned Threads = 256;
struct Partial {
    unsigned long long sum;
    unsigned long long count;
};
struct Add {
    __device__ Partial operator()(Partial a, Partial b) const {
        return {a.sum + b.sum, a.count + b.count};
    }
};

template <class T>
__global__ void ReducePacket(const T *values, const uint8_t *valid, unsigned rows,
                             Partial *result) {
    Partial partial{};
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows;
         i += blockDim.x * gridDim.x) {
        if (!valid || valid[i]) {
            partial.sum += static_cast<unsigned long long>(values[i]);
            ++partial.count;
        }
    }
#ifdef TQEX_GPU_BACKEND_ROCM
    using Reduce = rocprim::block_reduce<Partial, Threads>;
    __shared__ Reduce::storage_type storage;
    Reduce().reduce(partial, partial, storage, Add{});
#else
    using Reduce = cub::BlockReduce<Partial, Threads>;
    __shared__ typename Reduce::TempStorage storage;
    partial = Reduce(storage).Reduce(partial, Add{});
#endif
    if (!threadIdx.x) {
        atomicAdd(&result->sum, partial.sum);
        atomicAdd(&result->count, partial.count);
    }
}

struct SumState {
    unsigned workers = 0;
    unsigned input_bytes = 0;
    uint8_t *values = nullptr;
    uint8_t *valid = nullptr;
    Partial *partial = nullptr;
    ~SumState() {
        if (values) (void)hipFree(values);
        if (valid) (void)hipFree(valid);
        if (partial) (void)hipFree(partial);
    }
};

void *CreateSum(unsigned workers, unsigned input_bytes) {
    int device = -1;
    if ((input_bytes != sizeof(int16_t) && input_bytes != sizeof(int32_t)) ||
        !workers || workers > MaxWorkers || hipGetDevice(&device) != hipSuccess || device != 0)
        return nullptr;
    std::unique_ptr<SumState> state(new (std::nothrow) SumState);
    if (!state || hipMalloc(&state->values, input_bytes * workers * PacketRows) != hipSuccess ||
        hipMalloc(&state->valid, workers * PacketRows) != hipSuccess ||
        hipMalloc(&state->partial, sizeof(Partial) * workers) != hipSuccess ||
        hipMemset(state->partial, 0, sizeof(Partial) * workers) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess)
        return nullptr;
    state->workers = workers;
    state->input_bytes = input_bytes;
    return state.release();
}

int PushSum(void *raw, unsigned worker, const void *values, const uint8_t *valid,
            unsigned rows) {
    auto &state = *static_cast<SumState *>(raw);
    if (worker >= state.workers || !values || !rows || rows > PacketRows)
        return -1;
    auto *device_values = state.values + worker * PacketRows * state.input_bytes;
    auto *device_valid = state.valid + worker * PacketRows;
    auto stream = hipStreamPerThread;
    if (hipMemcpyAsync(device_values, values, state.input_bytes * rows,
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        (valid && hipMemcpyAsync(device_valid, valid, rows, hipMemcpyHostToDevice, stream) != hipSuccess)) {
        (void)hipStreamSynchronize(stream);
        return -1;
    }
    if (state.input_bytes == sizeof(int16_t)) {
        ReducePacket<<<256, Threads, 0, stream>>>(reinterpret_cast<const int16_t *>(device_values),
                                                 valid ? device_valid : nullptr, rows, state.partial + worker);
    } else {
        ReducePacket<<<256, Threads, 0, stream>>>(reinterpret_cast<const int32_t *>(device_values),
                                                 valid ? device_valid : nullptr, rows, state.partial + worker);
    }
    const auto launch = hipGetLastError();
    const auto sync = hipStreamSynchronize(stream);
    return launch == hipSuccess && sync == hipSuccess ? 0 : -1;
}

int FinishSum(void *raw, SumCount *result) {
    const auto &state = *static_cast<SumState *>(raw);
    Partial partial[MaxWorkers];
    if (hipMemcpy(partial, state.partial, state.workers * sizeof(Partial),
                  hipMemcpyDeviceToHost) != hipSuccess)
        return -1;
    unsigned long long bits = 0;
    result->count = 0;
    for (unsigned worker = 0; worker < state.workers; ++worker) {
        bits += partial[worker].sum;
        result->count += partial[worker].count;
    }
    static_assert(sizeof(bits) == sizeof(result->sum));
    __builtin_memcpy(&result->sum, &bits, sizeof(bits));
    return 0;
}

void DestroySum(void *raw) {
    delete static_cast<SumState *>(raw);
}

__global__ void AddBins(const uint32_t *values, unsigned rows, unsigned bins, uint32_t *counts) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && values[row] < bins)
        atomicAdd(counts + values[row], 1u);
}

int Histogram(const uint32_t *values, unsigned rows, unsigned bins, uint32_t *counts) {
    if (!rows || rows > MaxTemporalRows || !bins || bins > MaxTemporalBins || !values || !counts)
        return -1;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device != 0)
        return -1;
    uint32_t *buffer = nullptr;
    if (hipMalloc(&buffer, sizeof(uint32_t) * (rows + bins)) != hipSuccess)
        return -1;
    auto *device_counts = buffer + rows;
    auto rc = hipMemcpy(buffer, values, sizeof(uint32_t) * rows, hipMemcpyHostToDevice);
    if (rc == hipSuccess)
        rc = hipMemset(device_counts, 0, sizeof(uint32_t) * bins);
    if (rc == hipSuccess) {
        AddBins<<<(rows + Threads - 1) / Threads, Threads>>>(buffer, rows, bins, device_counts);
        rc = hipGetLastError();
    }
    if (rc == hipSuccess)
        rc = hipMemcpy(counts, device_counts, sizeof(uint32_t) * bins, hipMemcpyDeviceToHost);
    (void)hipFree(buffer);
    return rc == hipSuccess ? 0 : -1;
}
}

extern "C" const tqex_fixed_scan_reduce::API *tqex_rocm_fixed_scan_reduce_v1() {
    static const tqex_fixed_scan_reduce::API api{CreateSum, PushSum, FinishSum, DestroySum, Histogram};
    return &api;
}
