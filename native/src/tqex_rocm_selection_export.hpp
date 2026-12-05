// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex_gpu_compat.hpp"

constexpr unsigned TQEX_SMALL_SELECTION_ROWS = 256;
// Output contains the count, then the selected zero-based indices in order.
hipError_t TqexPackSmallSelection(const bool *mask, unsigned rows, int *out, hipStream_t stream);
