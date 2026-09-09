// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>

#include <cstdint>

namespace tqex::string_tcr {

struct ResidentStringBuffer {
    at::Tensor offsets;
    at::Tensor bytes;
};

struct ExactLexEncoding {
    // INT64 lexicographic category code for every input row.
    at::Tensor codes;
    // Input row ids for the category TCR, already in exact code order.
    at::Tensor representatives;
};

int64_t SaturatingAdd(int64_t left, int64_t right);
int64_t SaturatingMultiply(int64_t left, int64_t right);
int64_t TensorPayloadBytes(const at::Tensor &tensor);
int64_t GatherStringsWorkspaceBytes(int64_t output_bytes);
int64_t ExactLexWorkspaceBytes(int64_t row_count);

void ValidateResidentTcr(const ResidentStringBuffer &strings);

ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows);

ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows, const at::Tensor &include);

// Caller proves all row indices are in range for an immutable valid TCR.
// Enforces the output byte limit before allocation; skips redundant range
// reductions when the selected host indices have already been validated.
ResidentStringBuffer GatherValidatedStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows, const at::Tensor &include, int64_t max_output_bytes);

// Exact raw-byte dictionary encoding. Codes are dense [0, category_count) and
// strictly follow unsigned-byte binary lexicographic order. The implementation
// uses bounded tensor tiles; it never loops over rows or individual bytes.
ExactLexEncoding ExactLexEncode(const ResidentStringBuffer &strings);

} // namespace tqex::string_tcr
