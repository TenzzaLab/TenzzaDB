// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_string_case_c_api.h"

#include <ATen/ATen.h>

// Native-only accessor shared by the raw VARCHAR and prepared dictionary
// implementations of the string CASE ABI.
const at::Device &TqexStringCaseStateDevice(
    const tqex_string_case_state *state);
