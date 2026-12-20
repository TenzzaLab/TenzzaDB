// SPDX-License-Identifier: Apache-2.0
// Shared internal types and declarations between subtree_multi_agg_gpu.cpp and
// subtree_multi_agg_cpu.cpp. Schema-agnostic, strict -std=c++11.
#pragma once

#include "executor/fragment_subtree_multi_agg_internal.hpp"
#include "tenzza_agg_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace subtree_multi_agg_detail {

struct SubtreeMaterializedResult {
    bool used_gpu;
    bool is_topn_result;
    size_t num_rows;
    size_t col_stride;
    std::unique_ptr<int64_t[]> keys_buf;
    std::unique_ptr<uint8_t[]> key_nulls_buf;
    std::unique_ptr<uint64_t[]> agg_lo_buf;
    std::unique_ptr<int64_t[]> agg_hi_buf;
    std::unique_ptr<int64_t[]> agg_cnt_buf;
    std::vector<TenzzaFixedCountRow> topn_rows;

    SubtreeMaterializedResult()
        : used_gpu(false), is_topn_result(false), num_rows(0), col_stride(0) {}
};

template <class Fn>
void DispatchFixedOutputType(LogicalTypeId out_tid, const Fn &fn, const char *ctx_name) {
    switch (out_tid) {
    case LogicalTypeId::TINYINT: fn.template operator()<int8_t>(); return;
    case LogicalTypeId::SMALLINT: fn.template operator()<int16_t>(); return;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: fn.template operator()<int32_t>(); return;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: fn.template operator()<int64_t>(); return;
    case LogicalTypeId::UTINYINT: fn.template operator()<uint8_t>(); return;
    case LogicalTypeId::USMALLINT: fn.template operator()<uint16_t>(); return;
    case LogicalTypeId::UINTEGER: fn.template operator()<uint32_t>(); return;
    case LogicalTypeId::UBIGINT: fn.template operator()<uint64_t>(); return;
    default:
        throw InternalException(string("Unsupported output type in ") + ctx_name);
    }
}

struct WriteIntegralScalarOp {
    Vector &vec;
    const int64_t *src_vals;
    const uint8_t *src_nulls;
    bool compress_integral;
    int64_t compress_min;
    size_t start;
    idx_t count;

    template <class DstT>
    void operator()() const {
        auto *dst = FlatVector::GetData<DstT>(vec);
        auto &validity = FlatVector::Validity(vec);
        for (idx_t r = 0; r < count; ++r) {
            const size_t idx = start + static_cast<size_t>(r);
            if (src_nulls && src_nulls[idx] != 0u) {
                validity.SetInvalid(r);
                dst[r] = DstT(0);
            } else if (compress_integral) {
                const uint64_t diff =
                    static_cast<uint64_t>(src_vals[idx]) - static_cast<uint64_t>(compress_min);
                dst[r] = static_cast<DstT>(diff);
            } else {
                dst[r] = static_cast<DstT>(src_vals[idx]);
            }
        }
    }
};

// Defined in subtree_multi_agg_gpu.cpp.
int64_t ReadUnifiedFixedHost(const UnifiedVectorFormat &f, LogicalTypeId tid, idx_t j);
void SliceTopNCountRows(std::vector<TenzzaFixedCountRow> &all_rows, uint32_t offset,
                        uint32_t limit,
                        std::vector<TenzzaFixedCountRow> &out_rows);
void WriteCaseMapKeyColumn(DataChunk &chunk, idx_t col_idx, const SubtreeMultiAggKeyOutput &k,
                           const int64_t *src_vals, const uint8_t *src_nulls,
                           size_t start, idx_t count);
void WriteAggColumn(Vector &vec, const SubtreeMultiAggAggOutput &a,
                    const uint64_t *lo, const int64_t *hi, const int64_t *cnt,
                    size_t start, idx_t count);
void MaterializeResultIntoCollection(ClientContext &ctx,
                                     const FragmentSubtreeMultiAggSpec &spec,
                                     const SubtreeMaterializedResult &res,
                                     ColumnDataCollection &out_collection);

// Defined in subtree_multi_agg_cpu.cpp.
void ExecuteCpuFallbackIntoCollection(ClientContext &ctx, DuckTableEntry &dt,
                                      const FragmentSubtreeMultiAggSpec &spec,
                                      ColumnDataCollection &out_collection);

} // namespace subtree_multi_agg_detail
} // namespace tenzza
} // namespace duckdb
