// SPDX-License-Identifier: Apache-2.0
// Umbrella header for per-segment hybrid LocalDict + SMEM-FSST + Uncompressed +
// All-Null GPU string dispatch.
// Shared by string_dict_ops.hpp (fused chains) and string_regexp_replace.hpp (regex ops).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero warp-size assumptions).
#pragma once

#include "string/string_hybrid_seg_core.hpp"
#include "string/string_hybrid_seg_fsst.hpp"
