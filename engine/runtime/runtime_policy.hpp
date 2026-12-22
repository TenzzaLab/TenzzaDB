// SPDX-License-Identifier: Apache-2.0
// Host-side runtime policy helpers for disabling Tier-2/E5/TinyAlu specializations
// via environment variable, thread-local override, or per-program flag.
#pragma once

#include <cstdint>
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"

namespace tenzza::runtime {
bool IsDisableSpecializationsEnv();
bool IsSpecializationsDisabledEffective(const TenzzaExprProgramDesc *prog = nullptr);
} // namespace tenzza::runtime
