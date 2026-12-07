// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cstddef>

namespace at {
class Tensor;
}

struct RocmIndexedStrings {
    const int64_t *offsets;
    const uint8_t *bytes;
    const int64_t *ids;
};
const char *TqexRocmStringPairEquality(RocmIndexedStrings left, RocmIndexedStrings right,
                                      int64_t count, bool *out, void *stream);
at::Tensor RunRocmStringPairEquality(const at::Tensor &left_offsets, const at::Tensor &left_bytes,
                                    const at::Tensor &left_ids, const at::Tensor &right_offsets,
                                    const at::Tensor &right_bytes, const at::Tensor &right_ids);

at::Tensor TryRocmLocalRepresentatives(const at::Tensor &starts, const at::Tensor &lengths,
                                       const at::Tensor &bytes, const at::Tensor &primary);
at::Tensor TryRocmDistinctMask(const at::Tensor &starts, const at::Tensor &lengths,
                               const at::Tensor &bytes, const at::Tensor &primary);
const char *TqexRocmDistinctMask(const int64_t *starts, const int64_t *lengths, const uint8_t *bytes,
                                 const int64_t *hash, int rows, int *table, int capacity,
                                 bool *winners, int *failed, void *stream);
const char *TqexRocmLocalRepresentatives(const int64_t *starts, const int64_t *lengths,
                                         const uint8_t *bytes, const int64_t *primary,
                                         int rows, int *table, int capacity, int *slots,
                                         int64_t *representatives, int *failed, void *stream);

struct RocmStringLookupView {
    const int64_t *primary;
    const int64_t *secondary;
    const int64_t *offsets;
    const uint8_t *bytes;
    int64_t rows;
};

void RunRocmExactPairLookup(const at::Tensor &a, const at::Tensor &b, const at::Tensor &ra,
                            const at::Tensor &rb, const at::Tensor &ids, at::Tensor &out);
at::Tensor TryRocmMergePairRuns(const at::Tensor &a, const at::Tensor &b, const at::Tensor &ids,
                                const at::Tensor &x, const at::Tensor &y, const at::Tensor &other_ids);
const char *TqexRocmExactPairLookup(const int64_t *a, const int64_t *b, int64_t n, const int64_t *ra,
                                    const int64_t *rb, const int64_t *ids, int64_t m, int64_t *out, void *stream);

void RunRocmRunSort(const at::Tensor &keys, const at::Tensor &indices,
                    at::Tensor &sorted, at::Tensor &order);
const char *TqexRocmRadixPairs(void *scratch, std::size_t &size, const int64_t *keys,
                              int64_t *sorted, const int64_t *indices, int64_t *order,
                              int64_t rows, void *stream);

struct RocmLookupRunInput {
    const int64_t *primary, *secondary, *lengths, *ids;
    int64_t size;
};
struct RocmLookupRunOutput {
    int64_t *primary, *secondary, *lengths, *ids;
};
void RunRocmMergeRuns(RocmLookupRunInput left, RocmLookupRunInput right,
                      RocmLookupRunOutput out, int device);
const char *TqexRocmMergeRuns(RocmLookupRunInput left, RocmLookupRunInput right,
                              RocmLookupRunOutput out, void *stream);

void RunRocmStringLookup(RocmStringLookupView queries, RocmStringLookupView run,
                         const int64_t *run_lengths, const int64_t *run_ids,
                         at::Tensor &matches, at::Tensor *counts);
const char *TqexRocmStringLookup(RocmStringLookupView queries, RocmStringLookupView run,
                                const int64_t *run_lengths, const int64_t *run_ids,
                                int64_t *matches, int64_t *counts, void *stream);

void RunRocmPackStrings(const at::Tensor &starts, const at::Tensor &offsets,
                        const at::Tensor &bytes, at::Tensor &packed);
const char *TqexRocmPackStrings(const int64_t *starts, const int64_t *offsets,
                               const uint8_t *bytes, int64_t rows,
                               uint8_t *packed, void *stream);

void RunRocmStringRows(const at::Tensor &offsets, const at::Tensor &bytes,
                       at::Tensor *domain_starts, at::Tensor *domain_lengths,
                       at::Tensor *utf8_lengths);

void RunRocmStringFingerprints(const at::Tensor &starts, const at::Tensor &lengths,
                               const at::Tensor &bytes, at::Tensor &primary,
                               at::Tensor &secondary);
at::Tensor RunRocmStringGroupEquality(const at::Tensor &starts,
                                     const at::Tensor &lengths, const at::Tensor &bytes,
                                     const at::Tensor &row_groups,
                                     const at::Tensor &group_first);
at::Tensor RunRocmStringLess(const at::Tensor &left_starts, const at::Tensor &left_lengths,
                            const at::Tensor &left_bytes, const at::Tensor &right_starts,
                            const at::Tensor &right_lengths, const at::Tensor &right_bytes);
at::Tensor RunRocmGroupedStringMin(const at::Tensor &groups, const at::Tensor &starts,
                                  const at::Tensor &lengths, const at::Tensor &bytes,
                                  int64_t group_capacity);

// Enqueue on the caller's LibTorch stream. A null output disables that work.
const char *TqexRocmStringRows(const int64_t *offsets, const uint8_t *bytes,
                             int64_t rows, int64_t *domain_starts,
                             int64_t *domain_lengths, int64_t *utf8_lengths,
                             void *stream);
const char *TqexRocmStringFingerprints(const int64_t *starts, const int64_t *lengths,
                                     const uint8_t *bytes, int64_t rows,
                                     int64_t *primary, int64_t *secondary, void *stream);
const char *TqexRocmStringGroupEquality(const int64_t *starts, const int64_t *lengths,
                                      const uint8_t *bytes, const int64_t *row_groups,
                                      const int64_t *group_first, int64_t rows,
                                      bool *equal, void *stream);
const char *TqexRocmStringLess(const int64_t *left_starts, const int64_t *left_lengths,
                             const uint8_t *left_bytes, const int64_t *right_starts,
                             const int64_t *right_lengths, const uint8_t *right_bytes,
                             int64_t rows, bool *less, void *stream);
const char *TqexRocmGroupedStringMin(const int64_t *groups, const int64_t *starts,
                                   const int64_t *lengths, const uint8_t *bytes,
                                   int32_t rows, int32_t *winner_by_group, void *stream);
