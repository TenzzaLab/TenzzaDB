// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include "tqex_torch_gpu_guard.hpp"
#include <stdexcept>

const char *TqexRocmWriteProbe(int64_t *value, void *stream);

inline void TqexCheckRocmDevice(at::Device device) {
    const tqex_gpu::DeviceGuard guard(device.index());
    auto probe = at::empty({1}, at::TensorOptions().dtype(at::kLong).device(device));
    const auto stream = tqex_gpu::GetCurrentStream(device.index()).stream();
    if (const auto *err = TqexRocmWriteProbe(probe.data_ptr<int64_t>(), stream)) {
        throw std::runtime_error(err);
    }
    if (probe.item<int64_t>() != 1) {
        throw std::runtime_error("ROCm device probe returned an unexpected value");
    }
}
