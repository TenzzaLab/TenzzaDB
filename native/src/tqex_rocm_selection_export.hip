// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_selection_export.hpp"

namespace {
__global__ void Pack(const bool *mask, unsigned rows, int *out) {
    const unsigned i = threadIdx.x;
    __shared__ unsigned counts[TQEX_SMALL_SELECTION_ROWS];
    const bool keep = i < rows && mask[i];
    counts[i] = keep;
    __syncthreads();
    for (unsigned stride = 1; stride < blockDim.x; stride <<= 1) {
        const unsigned v = i < stride ? 0 : counts[i - stride];
        __syncthreads();
        counts[i] += v;
        __syncthreads();
    }
    if (i == blockDim.x - 1)
        out[0] = counts[i];
    if (keep)
        out[counts[i]] = i;
    if (i < rows && i >= counts[blockDim.x - 1])
        out[i + 1] = 0;
}
}

hipError_t TqexPackSmallSelection(const bool *mask, unsigned rows, int *out, hipStream_t stream) {
    Pack<<<1, TQEX_SMALL_SELECTION_ROWS, 0, stream>>>(mask, rows, out);
    return hipGetLastError();
}
