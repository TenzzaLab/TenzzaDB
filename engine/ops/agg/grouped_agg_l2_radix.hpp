// SPDX-License-Identifier: Apache-2.0
// Hardware-adaptive L2-resident batched GPU radix-partitioned GroupBy engine +
// shared read-only probe Pass-2 variance kernels for inline64/128 hash tables.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "ops/agg/grouped_agg_l2_part.hpp"
#include "ops/agg/grouped_agg_l2_reduce.hpp"
