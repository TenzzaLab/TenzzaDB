#pragma once

#include "tqex_batch_c_api.h"

#include <ATen/ATen.h>

#include <memory>
#include <string>
#include <vector>
#include <utility>

struct TqexBatchFilterGraphCache {
    virtual ~TqexBatchFilterGraphCache() = default;
    std::string key;
};

struct TqexDictionaryDomain {
    uint64_t id = 0;
    int64_t cardinality = 0;
    int32_t semantics = TQEX_DICTIONARY_SEMANTICS_NONE;
};

struct TqexBatchColumn {
    int32_t scalar_type = 0;
    at::Tensor values;
    at::Tensor validity;
    at::Tensor offsets;
    at::Tensor bytes;
    at::Tensor dictionary_codes;
    TqexDictionaryDomain dictionary_domain;
};

void TqexAttachDictionaryDomain(TqexBatchColumn &column,
                                at::Tensor dictionary_codes,
                                TqexDictionaryDomain domain);
void TqexAttachValidatedDictionaryDomain(TqexBatchColumn &column,
                                         at::Tensor dictionary_codes,
                                         TqexDictionaryDomain domain);
void TqexPropagateDictionaryDomain(const TqexBatchColumn &source,
                                   TqexBatchColumn &target,
                                   at::Tensor projected_codes);
void TqexClearDictionaryDomain(TqexBatchColumn &column);
TqexDictionaryDomain TqexQueryDictionaryDomain(
    const TqexBatchColumn &column);

struct tqex_batch_state {
    tqex_batch_state(int64_t row_count_p, int32_t device_index_p, at::Device device_p)
        : row_count(row_count_p), device_index(device_index_p), device(std::move(device_p)) {
    }

    int64_t row_count;
    int32_t device_index;
    at::Device device;
    std::vector<TqexBatchColumn> columns;
    at::Tensor selection;
    bool selection_pristine = true;
    std::shared_ptr<TqexBatchFilterGraphCache> filter_graph_cache;
};
