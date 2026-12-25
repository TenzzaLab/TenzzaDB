// SPDX-License-Identifier: Apache-2.0
// Pure native GPU Universal Bivariate GPU Aggregates (CORR, COVAR_POP, COVAR_SAMP)
// and shared extended-aggregation finalization helpers.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "ops/agg/grouped_agg_covar.hpp"
#include "ops/agg/grouped_agg_regr.hpp"
