#pragma once

#include "runtime/gpu_compat.hpp"
#include "runtime/prim_compat.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <utility>

namespace tenzza::vec {

constexpr unsigned threads = 256;
inline unsigned blocks(size_t count) { return (count + threads - 1) / threads; }

inline void require(bool condition) {
    if (!condition) throw TENZZA_SETOP_ERR_INVALID_ARG;
}

inline void check(hipError_t result) {
    if (result != hipSuccess) throw TENZZA_SETOP_ERR_KERNEL_LAUNCH;
}

inline void finish() {
    check(hipGetLastError());
    check(hipStreamSynchronize(nullptr));
}

template<class Function>
int32_t execute(int device, Function function) noexcept {
    int previous = 0;
    if (device < 0 || hipGetDevice(&previous) != hipSuccess || hipSetDevice(device) != hipSuccess)
        return TENZZA_SETOP_ERR_INVALID_ARG;
    int32_t status = TENZZA_SETOP_OK;
    try {
        function();
    } catch (TenzzaSetOpStatus error) {
        status = error;
    } catch (...) {
        status = TENZZA_SETOP_ERR_DEVICE_ALLOC;
    }
    if (previous != device) (void)hipSetDevice(previous);
    return status;
}

struct Release {
    int device;
    void operator()(void *ptr) const noexcept {
        (void)hipStreamSynchronize(nullptr);
        (void)tenzza_device_free(ptr, device);
    }
};

template<class Value>
using Buffer = std::unique_ptr<Value, Release>;

template<class Value>
Buffer<Value> allocate(int device, size_t count, const Value *host = nullptr) {
    void *ptr = nullptr;
    if (count > SIZE_MAX / sizeof(Value) ||
        (count && tenzza_device_alloc(count * sizeof(Value), &ptr, device) != 0))
        throw TENZZA_SETOP_ERR_DEVICE_ALLOC;
    Buffer<Value> buffer(static_cast<Value *>(ptr), Release{device});
    if (host && count) check(hipMemcpy(ptr, host, count * sizeof(Value), hipMemcpyHostToDevice));
    return buffer;
}

template<class Key>
void sort_pairs(int device, size_t count, Key *keys, Key *sorted, unsigned *ids, unsigned *out) {
    size_t bytes = 0;
    auto run = [&](void *temp) {
        check(runtime::prim::RadixSortPairs(temp, bytes, keys, sorted, ids, out, count, false, nullptr));
    };
    run(nullptr);
    auto temp = allocate<unsigned char>(device, bytes ? bytes : 1);
    run(temp.get());
    finish();
}

inline void validate(const TenzzaColumnView *column, unsigned dim) {
    require(column && dim && column->fixed_vec_dim == dim &&
            column->storage_kind == TENZZA_STORAGE_FIXED_VECTOR &&
            column->dtype == TENZZA_DTYPE_FIXED_VECTOR &&
            column->fixed_vec_elem_dtype == TENZZA_DTYPE_F32 &&
            (!column->has_nulls || column->d_valid_bits) && !column->d_indexed_row_ids &&
            (!column->row_count || column->d_data));
    if (dim > INT_MAX - 127u || column->row_count > (INT_MAX - 1u) / dim)
        throw TENZZA_SETOP_ERR_UNSUPPORTED_OP;
}

inline void validate_search(const TenzzaVectorSearchSpec *spec) {
    require(spec && spec->h_query_vec && spec->top_k && spec->descending <= 1 &&
            spec->metric_kind >= TENZZA_VEC_METRIC_L2 && spec->metric_kind <= TENZZA_VEC_METRIC_INNER_PROD);
}

__device__ inline bool valid(const uint64_t *mask, unsigned row) {
    return !mask || ((mask[row / 64] >> (row % 64)) & 1u);
}

unsigned scan(int device, unsigned *flags, unsigned *offsets, unsigned count);
unsigned select(int device, unsigned count, const float *scores, const unsigned *ids,
                const uint64_t *mask, unsigned limit, bool descending, unsigned *out_ids, float *out_scores);

}
