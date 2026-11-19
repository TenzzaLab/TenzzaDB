// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_count_topn.hpp"
#include <hip/hip_runtime.h>

namespace {
template<bool Desc>
__global__ void BlockTop(const int64_t *counts, const int64_t *input, int64_t length,
                         int keep, int64_t *output) {
    __shared__ int64_t values[kCountTopNBlock], ids[kCountTopNBlock];
    const int lane = threadIdx.x;
    const auto pos = int64_t(blockIdx.x) * kCountTopNBlock + lane;
    const auto id = pos >= length ? -1 : (input ? input[pos] : pos);
    ids[lane] = id;
    values[lane] = id < 0 ? 0 : counts[id];
    __syncthreads();
    // Local total order: valid before padding, then count, then lower dense ID.
    for (int width = 2; width <= kCountTopNBlock; width *= 2) {
        for (int distance = width / 2; distance; distance /= 2) {
            const int other = lane ^ distance;
            if (lane < other) {
                const auto a = ids[lane], b = ids[other];
                const auto x = values[lane], y = values[other];
                const bool b_first = b >= 0 && (a < 0 || (x == y ? b < a : (Desc ? y > x : y < x)));
                if (b_first != bool(lane & width)) {
                    ids[lane] = b;
                    ids[other] = a;
                    values[lane] = y;
                    values[other] = x;
                }
            }
            __syncthreads();
        }
    }
    if (lane < keep) {
        output[int64_t(blockIdx.x) * keep + lane] = ids[lane];
    }
}
} // namespace

const char *TqexRocmCountTopNPass(const int64_t *counts, const int64_t *input_ids,
                                 int64_t length, int blocks, int keep, bool descending,
                                 int64_t *output_ids, void *stream) {
    const auto s = static_cast<hipStream_t>(stream);
    if (descending) {
        BlockTop<true><<<blocks, kCountTopNBlock, 0, s>>>(counts, input_ids, length, keep, output_ids);
    } else {
        BlockTop<false><<<blocks, kCountTopNBlock, 0, s>>>(counts, input_ids, length, keep, output_ids);
    }
    const auto err = hipGetLastError();
    return err == hipSuccess ? nullptr : hipGetErrorString(err);
}
