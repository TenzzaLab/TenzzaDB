// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_string_kernels.hpp"
#include "tqex_rocm_distinct_merge.hpp"

#include <ATen/ATen.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>

#include <stdexcept>
#include <string>

at::Tensor RunRocmStringPairEquality(const at::Tensor &left_offsets, const at::Tensor &left_bytes,
                                    const at::Tensor &left_ids, const at::Tensor &right_offsets,
                                    const at::Tensor &right_bytes, const at::Tensor &right_ids) {
    const c10::hip::HIPGuard guard(left_ids.get_device());
    const auto stream = c10::hip::getCurrentHIPStream(left_ids.get_device());
    auto out = at::empty({left_ids.numel()}, left_ids.options().dtype(at::kBool));
    if (const auto *error = TqexRocmStringPairEquality(
            {left_offsets.contiguous().const_data_ptr<int64_t>(), left_bytes.contiguous().const_data_ptr<uint8_t>(),
             left_ids.contiguous().const_data_ptr<int64_t>()},
            {right_offsets.contiguous().const_data_ptr<int64_t>(), right_bytes.contiguous().const_data_ptr<uint8_t>(),
             right_ids.contiguous().const_data_ptr<int64_t>()}, left_ids.numel(), out.data_ptr<bool>(), stream.stream()))
        throw std::runtime_error(std::string("ROCm string pair equality: ") + error);
    return out;
}

void RunRocmRunSort(const at::Tensor &keys, const at::Tensor &indices,
                    at::Tensor &sorted, at::Tensor &order) {
    const c10::hip::HIPGuard guard(keys.get_device());
    const auto stream = c10::hip::getCurrentHIPStream(keys.get_device()).stream();
    std::size_t size = 0;
    auto sort = [&](void *workspace) {
        if (const auto *error = TqexRocmRadixPairs(workspace, size, keys.const_data_ptr<int64_t>(),
                sorted.data_ptr<int64_t>(), indices.const_data_ptr<int64_t>(), order.data_ptr<int64_t>(),
                keys.numel(), stream)) {
            throw std::runtime_error(std::string("ROCm run radix sort: ") + error);
        }
    };
    sort(nullptr);
    auto scratch = at::empty({static_cast<int64_t>(size ? size : 1)}, keys.options().dtype(at::kByte));
    sort(scratch.data_ptr());
}

at::Tensor TryRocmMergePairRuns(const at::Tensor &a, const at::Tensor &b, const at::Tensor &ids,
                                const at::Tensor &x, const at::Tensor &y, const at::Tensor &other_ids) {
    const c10::hip::HIPGuard guard(a.get_device());
    const auto total = a.numel() + x.numel();
    auto cols = at::empty({3, total}, a.options());
    auto *p = cols.data_ptr<int64_t>();
    const TqexRocmPairRun left{a.const_data_ptr<int64_t>(), b.const_data_ptr<int64_t>(),
                               ids.const_data_ptr<int64_t>(), static_cast<size_t>(a.numel())};
    const TqexRocmPairRun right{x.const_data_ptr<int64_t>(), y.const_data_ptr<int64_t>(),
                                other_ids.const_data_ptr<int64_t>(), static_cast<size_t>(x.numel())};
    size_t bytes = 0;
    auto merge = [&](void *tmp) {
        auto rc = TqexRocmMergePairRuns(tmp, bytes, left, right, p, p + total, p + 2 * total,
                                       c10::hip::getCurrentHIPStream(a.get_device()).stream());
        if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
    };
    merge(nullptr);
    if (bytes > static_cast<size_t>(total) * sizeof(int64_t)) return {};
    auto tmp = at::empty({static_cast<int64_t>(bytes ? bytes : 1)}, cols.options().dtype(at::kByte));
    merge(tmp.data_ptr());
    return cols;
}

void RunRocmExactPairLookup(const at::Tensor &a, const at::Tensor &b, const at::Tensor &ra,
                            const at::Tensor &rb, const at::Tensor &ids, at::Tensor &out) {
    const c10::hip::HIPGuard guard(a.get_device());
    if (const auto *error = TqexRocmExactPairLookup(a.const_data_ptr<int64_t>(), b.const_data_ptr<int64_t>(),
            a.numel(), ra.const_data_ptr<int64_t>(), rb.const_data_ptr<int64_t>(), ids.const_data_ptr<int64_t>(),
            ra.numel(), out.data_ptr<int64_t>(), c10::hip::getCurrentHIPStream(a.get_device()).stream()))
        throw std::runtime_error(std::string("ROCm exact pair lookup: ") + error);
}

at::Tensor TryRocmDistinctMask(const at::Tensor &starts, const at::Tensor &lengths,
                               const at::Tensor &bytes, const at::Tensor &primary) {
    const auto rows = starts.numel();
    // At most 64 MiB for slots and 8 MiB for the winner mask.
    if (rows == 0 || rows > (1 << 23)) return {};
    const c10::hip::HIPGuard guard(bytes.get_device());
    int capacity = 2;
    while (capacity < rows * 2) capacity *= 2;
    auto table = at::full({capacity}, -1, starts.options().dtype(at::kInt));
    auto failed = at::zeros({1}, table.options());
    auto winners = at::empty({rows}, starts.options().dtype(at::kBool));
    if (const auto *error = TqexRocmDistinctMask(starts.const_data_ptr<int64_t>(), lengths.const_data_ptr<int64_t>(),
            bytes.const_data_ptr<uint8_t>(), primary.const_data_ptr<int64_t>(), static_cast<int>(rows),
            table.data_ptr<int>(), capacity, winners.data_ptr<bool>(), failed.data_ptr<int>(),
            c10::hip::getCurrentHIPStream(bytes.get_device()).stream()))
        throw std::runtime_error(std::string("ROCm distinct mask: ") + error);
    return failed.item<int>() ? at::Tensor() : winners;
}

at::Tensor TryRocmLocalRepresentatives(const at::Tensor &starts, const at::Tensor &lengths,
                                       const at::Tensor &bytes, const at::Tensor &primary) {
    const auto rows = starts.numel();
    // Bound scratch and keep slot arithmetic in signed 32 bits.
    if (rows == 0 || rows > (1 << 22)) {
        return {};
    }
    const c10::hip::HIPGuard guard(bytes.get_device());
    int capacity = 2;
    while (capacity < rows * 2) {
        capacity *= 2;
    }
    const auto opts = starts.options().dtype(at::kInt);
    auto table = at::full({capacity}, -1, opts);
    auto slots = at::empty({rows}, opts);
    auto representatives = at::empty_like(starts);
    auto failed = at::zeros({1}, opts);
    if (const auto *error = TqexRocmLocalRepresentatives(
            starts.const_data_ptr<int64_t>(), lengths.const_data_ptr<int64_t>(),
            bytes.const_data_ptr<uint8_t>(), primary.const_data_ptr<int64_t>(),
            static_cast<int>(rows), table.data_ptr<int>(), capacity, slots.data_ptr<int>(),
            representatives.data_ptr<int64_t>(), failed.data_ptr<int>(),
            c10::hip::getCurrentHIPStream(bytes.get_device()).stream())) {
        throw std::runtime_error(std::string("ROCm local representatives: ") + error);
    }
    return failed.item<int>() ? at::Tensor() : representatives;
}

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
