// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_string_kernels.hpp"

#include <ATen/ATen.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>

#include <stdexcept>
#include <string>

void RunRocmMergeRuns(RocmLookupRunInput left, RocmLookupRunInput right,
                      RocmLookupRunOutput out, int device) {
    const c10::hip::HIPGuard guard(static_cast<c10::DeviceIndex>(device));
    if (const auto *error = TqexRocmMergeRuns(left, right, out, c10::hip::getCurrentHIPStream(device).stream())) {
        throw std::runtime_error(std::string("ROCm merge lookup runs: ") + error);
    }
}

void RunRocmStringLookup(RocmStringLookupView queries, RocmStringLookupView run,
                         const int64_t *run_lengths, const int64_t *run_ids,
                         at::Tensor &matches, at::Tensor *counts) {
    const c10::hip::HIPGuard guard(matches.get_device());
    const auto stream = c10::hip::getCurrentHIPStream(matches.get_device());
    if (const auto *error = TqexRocmStringLookup(
            queries, run, run_lengths, run_ids, matches.data_ptr<int64_t>(),
            counts ? counts->data_ptr<int64_t>() : nullptr, stream.stream())) {
        throw std::runtime_error(std::string("ROCm string lookup: ") + error);
    }
}

void RunRocmPackStrings(const at::Tensor &starts, const at::Tensor &offsets,
                        const at::Tensor &bytes, at::Tensor &packed) {
    const c10::hip::HIPGuard guard(bytes.get_device());
    const auto stream = c10::hip::getCurrentHIPStream(bytes.get_device());
    if (const auto *error = TqexRocmPackStrings(
            starts.const_data_ptr<int64_t>(), offsets.const_data_ptr<int64_t>(),
            bytes.const_data_ptr<uint8_t>(), starts.numel(),
            packed.data_ptr<uint8_t>(), stream.stream())) {
        throw std::runtime_error(std::string("ROCm pack strings: ") + error);
    }
}

void RunRocmStringRows(const at::Tensor &offsets, const at::Tensor &bytes,
                       at::Tensor *domain_starts, at::Tensor *domain_lengths,
                       at::Tensor *utf8_lengths) {
    const c10::hip::HIPGuard guard(bytes.get_device());
    const auto rows = offsets.numel() - 1;
    for (auto *output : {domain_starts, domain_lengths, utf8_lengths}) {
        if (output) {
            *output = at::empty({rows}, offsets.options());
        }
    }
    // These pointers are passed to the kernel, never dereferenced on the host.
    const auto stream = c10::hip::getCurrentHIPStream(bytes.get_device());
    if (const auto *error = TqexRocmStringRows(
            offsets.const_data_ptr<int64_t>(), bytes.const_data_ptr<uint8_t>(), rows,
            domain_starts ? domain_starts->data_ptr<int64_t>() : nullptr,
            domain_lengths ? domain_lengths->data_ptr<int64_t>() : nullptr,
            utf8_lengths ? utf8_lengths->data_ptr<int64_t>() : nullptr,
            stream.stream())) {
        throw std::runtime_error(std::string("ROCm string transform: ") + error);
    }
}

void RunRocmStringFingerprints(const at::Tensor &starts, const at::Tensor &lengths,
                               const at::Tensor &bytes, at::Tensor &primary,
                               at::Tensor &secondary) {
    const c10::hip::HIPGuard guard(bytes.get_device());
    primary = at::empty_like(starts);
    secondary = at::empty_like(starts);
    const auto stream = c10::hip::getCurrentHIPStream(bytes.get_device());
    if (const auto *error = TqexRocmStringFingerprints(
            starts.const_data_ptr<int64_t>(), lengths.const_data_ptr<int64_t>(),
            bytes.const_data_ptr<uint8_t>(), starts.numel(),
            primary.data_ptr<int64_t>(), secondary.data_ptr<int64_t>(), stream.stream())) {
        throw std::runtime_error(std::string("ROCm string fingerprints: ") + error);
    }
}

at::Tensor RunRocmStringGroupEquality(const at::Tensor &starts,
                                     const at::Tensor &lengths, const at::Tensor &bytes,
                                     const at::Tensor &row_groups,
                                     const at::Tensor &group_first) {
    const c10::hip::HIPGuard guard(bytes.get_device());
    auto equal = at::empty({starts.numel()}, starts.options().dtype(at::kBool));
    const auto stream = c10::hip::getCurrentHIPStream(bytes.get_device());
    if (const auto *error = TqexRocmStringGroupEquality(
            starts.const_data_ptr<int64_t>(), lengths.const_data_ptr<int64_t>(),
            bytes.const_data_ptr<uint8_t>(), row_groups.const_data_ptr<int64_t>(),
            group_first.const_data_ptr<int64_t>(), starts.numel(), equal.data_ptr<bool>(),
            stream.stream())) {
        throw std::runtime_error(std::string("ROCm string group equality: ") + error);
    }
    return equal;
}

at::Tensor RunRocmStringLess(const at::Tensor &left_starts, const at::Tensor &left_lengths,
                            const at::Tensor &left_bytes, const at::Tensor &right_starts,
                            const at::Tensor &right_lengths, const at::Tensor &right_bytes) {
    const c10::hip::HIPGuard guard(left_bytes.get_device());
    auto less = at::empty({left_starts.numel()}, left_starts.options().dtype(at::kBool));
    const auto stream = c10::hip::getCurrentHIPStream(left_bytes.get_device());
    if (const auto *error = TqexRocmStringLess(
            left_starts.const_data_ptr<int64_t>(), left_lengths.const_data_ptr<int64_t>(),
            left_bytes.const_data_ptr<uint8_t>(), right_starts.const_data_ptr<int64_t>(),
            right_lengths.const_data_ptr<int64_t>(), right_bytes.const_data_ptr<uint8_t>(),
            left_starts.numel(), less.data_ptr<bool>(), stream.stream())) {
        throw std::runtime_error(std::string("ROCm string ordering: ") + error);
    }
    return less;
}

at::Tensor RunRocmGroupedStringMin(const at::Tensor &groups, const at::Tensor &starts,
                                  const at::Tensor &lengths, const at::Tensor &bytes,
                                  int64_t group_capacity) {
    const c10::hip::HIPGuard guard(bytes.get_device());
    const auto rows = static_cast<int32_t>(groups.numel());
    auto winner_by_group = at::full({group_capacity}, rows, groups.options().dtype(at::kInt));
    const auto stream = c10::hip::getCurrentHIPStream(bytes.get_device());
    if (const auto *error = TqexRocmGroupedStringMin(
            groups.const_data_ptr<int64_t>(), starts.const_data_ptr<int64_t>(),
            lengths.const_data_ptr<int64_t>(), bytes.const_data_ptr<uint8_t>(),
            rows, winner_by_group.data_ptr<int32_t>(), stream.stream())) {
        throw std::runtime_error(std::string("ROCm grouped string MIN: ") + error);
    }
    auto observed_groups = winner_by_group.ne(rows).nonzero().reshape({-1});
    return winner_by_group.index_select(0, observed_groups).to(at::kLong);
}
