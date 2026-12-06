// SPDX-License-Identifier: Apache-2.0
// Double-buffered asynchronous GPU literal-contains runtime helper.
// Portable across NVIDIA CUDA and AMD ROCm HIP; zero LibTorch dependency.
#pragma once

#include "literal_skip.hpp"
#include "tqex_compact_count_c_api.h"
#include "tqex_gpu_compat.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <stdexcept>

namespace tqex_async_contains {

constexpr unsigned kContainsRows = 65536u;
constexpr unsigned kContainsBytes = 8u << 20;
constexpr unsigned kContainsLiteral = 64u;

struct LimitError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void CheckHip(hipError_t e) {
    if (e == hipErrorOutOfMemory) {
        throw LimitError(hipGetErrorString(e));
    }
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

template <class Input>
__global__ void LiteralContainsKernel(Input input, unsigned rows, tqex_literal::Pattern pattern,
                                      uint8_t *match) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    match[r] = 0;
    if (input.valid && !input.valid[r]) return;
    const auto begin = input.ends[r];
    const auto end = input.ends[r + 1];
    if (end > begin) {
        match[r] =
            tqex_literal::Contains(pattern, input.bytes + begin, static_cast<unsigned>(end - begin));
    }
}

struct AsyncContains {
    hipStream_t stream = nullptr;
    hipEvent_t events[2]{};
    uint8_t *host[2]{};
    uint8_t *device[2]{};
    tqex_literal::Pattern pattern{};
    bool pending[2]{};
    unsigned rows = 0;
    unsigned bytes = 0;
    unsigned length = 0;

    tqex_contains_slot view(uint8_t *p) const {
        auto *data = p + (rows + 1) * sizeof(uint32_t);
        return {data, data + bytes, data + bytes + rows, reinterpret_cast<uint32_t *>(p)};
    }

    ~AsyncContains() {
        if (stream) (void)hipStreamSynchronize(stream);
        for (int i = 0; i < 2; ++i) {
            if (events[i]) (void)hipEventDestroy(events[i]);
            if (host[i]) (void)hipHostFree(host[i]);
            if (device[i]) (void)hipFree(device[i]);
        }
        if (stream) (void)hipStreamDestroy(stream);
    }
};

template <class F>
inline int Checked(F fn, char *error) {
    try {
        fn();
        return TQEX_COMPACT_OK;
    } catch (const LimitError &) {
        return TQEX_COMPACT_RETRY;
    } catch (const std::bad_alloc &) {
        return TQEX_COMPACT_RETRY;
    } catch (const std::exception &e) {
        std::snprintf(error, 256, "%s", e.what());
        return TQEX_COMPACT_ERROR;
    }
}

inline int AsyncCreate(unsigned rows, unsigned bytes, const uint8_t *literal, unsigned length,
                       void **out, tqex_contains_slot slots[2], char *error) {
    return Checked(
        [&] {
            if (!out || !slots) throw std::invalid_argument("missing contains slots");
            *out = nullptr;
            if (!rows || rows > kContainsRows || !bytes || bytes > kContainsBytes || !literal ||
                !length || length > kContainsLiteral) {
                throw std::invalid_argument("invalid contains capacity/literal");
            }
            CheckHip(hipSetDevice(0));
            auto w = std::make_unique<AsyncContains>();
            w->rows = rows;
            w->bytes = bytes;
            w->length = length;
            const size_t size = bytes + rows * 2 + (rows + 1) * sizeof(uint32_t);
            CheckHip(hipStreamCreateWithFlags(&w->stream, hipStreamNonBlocking));
            w->pattern = tqex_literal::Prepare(literal, length);
            for (unsigned i = 0; i < 2; ++i) {
                CheckHip(hipHostMalloc(&w->host[i], size));
                CheckHip(hipMalloc(&w->device[i], size));
                CheckHip(hipEventCreateWithFlags(&w->events[i], hipEventDisableTiming));
                slots[i] = w->view(w->host[i]);
            }
            *out = w.release();
        },
        error);
}

inline int AsyncSubmit(void *worker, unsigned slot, unsigned rows, char *error) {
    return Checked(
        [&] {
            if (!worker || slot > 1) throw std::invalid_argument("invalid contains slot");
            auto &w = *static_cast<AsyncContains *>(worker);
            if (!rows || rows > w.rows || w.pending[slot]) {
                throw std::invalid_argument("contains slot not writable");
            }
            const auto h = w.view(w.host[slot]);
            const auto d = w.view(w.device[slot]);
            if (h.ends[0] || h.ends[rows] > w.bytes || !std::is_sorted(h.ends, h.ends + rows + 1)) {
                throw std::invalid_argument("invalid contains offsets");
            }
            CheckHip(hipMemcpyAsync(d.bytes, h.bytes, h.ends[rows], hipMemcpyHostToDevice, w.stream));
            CheckHip(hipMemcpyAsync(d.ends, h.ends, (rows + 1) * sizeof(uint32_t),
                                    hipMemcpyHostToDevice, w.stream));
            CheckHip(hipMemcpyAsync(d.valid, h.valid, rows, hipMemcpyHostToDevice, w.stream));
            LiteralContainsKernel<<<(rows + 255) / 256, 256, 0, w.stream>>>(d, rows, w.pattern,
                                                                            d.flags);
            CheckHip(hipGetLastError());
            CheckHip(hipMemcpyAsync(h.flags, d.flags, rows, hipMemcpyDeviceToHost, w.stream));
            CheckHip(hipEventRecord(w.events[slot], w.stream));
            w.pending[slot] = true;
        },
        error);
}

inline int AsyncWait(void *worker, unsigned slot, char *error) {
    return Checked(
        [&] {
            if (!worker || slot > 1) throw std::invalid_argument("invalid contains slot");
            auto &w = *static_cast<AsyncContains *>(worker);
            if (!w.pending[slot]) throw std::invalid_argument("contains slot not submitted");
            CheckHip(hipEventSynchronize(w.events[slot]));
            w.pending[slot] = false;
        },
        error);
}

inline void AsyncDestroy(void *worker) { delete static_cast<AsyncContains *>(worker); }

inline const tqex_async_contains_api *GetApi() {
    static const tqex_async_contains_api api{AsyncCreate, AsyncSubmit, AsyncWait, AsyncDestroy};
    return &api;
}

} // namespace tqex_async_contains
