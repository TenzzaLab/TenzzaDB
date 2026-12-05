// SPDX-License-Identifier: Apache-2.0
#include "tqex_gpu_compat.hpp"
#include <cstdint>

namespace {
template<class T>
__global__ void SumBlocks(const T *values, unsigned n, int *out) {
    __shared__ unsigned lanes[256];
    unsigned v = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        v += static_cast<unsigned>(values[i]);
    lanes[threadIdx.x] = v;
    __syncthreads();
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride)
            lanes[threadIdx.x] += lanes[threadIdx.x + stride];
        __syncthreads();
    }
    if (!threadIdx.x)
        out[blockIdx.x] = static_cast<int>(lanes[0]);
}
}

hipError_t TqexCountBooleanMask(const bool *values, unsigned rows, int *scratch,
                                unsigned blocks, hipStream_t stream) {
    SumBlocks<<<blocks, 256, 0, stream>>>(values, rows, scratch);
    auto rc = hipGetLastError();
    if (rc != hipSuccess) return rc;
    SumBlocks<<<1, 256, 0, stream>>>(scratch, blocks, scratch + blocks);
    return hipGetLastError();
}
