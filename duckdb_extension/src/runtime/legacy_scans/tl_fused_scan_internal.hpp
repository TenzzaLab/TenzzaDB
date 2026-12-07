// SPDX-License-Identifier: Apache-2.0
// Internal shared inline helpers across fused TCR GPU streaming scan TUs (strict -std=c++11).
#pragma once

#include "runtime/exec_shared_types.hpp"

#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <cstdint>

namespace duckdb {
namespace tqex {

inline bool TlIsIntegralType(const LogicalType &t) {
    return t == LogicalType::TINYINT || t == LogicalType::SMALLINT ||
           t == LogicalType::INTEGER || t == LogicalType::BIGINT;
}

inline bool TlTableFilterIsNonEmptyString(const TableFilter &tf) {
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && TlTableFilterIsNonEmptyString(*opt.child_filter);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        const TableFilter *found = nullptr;
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            const auto &ch = conj.child_filters[i];
            if (!ch) continue;
            if (ch->filter_type == TableFilterType::IS_NOT_NULL) continue;
            if (found) return false;
            found = ch.get();
        }
        return found && TlTableFilterIsNonEmptyString(*found);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    return cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL &&
           !cmp.constant.IsNull() && cmp.constant.type() == LogicalType::VARCHAR &&
           cmp.constant.GetValue<string>().empty();
}

inline int64_t TlReadInt(const UnifiedVectorFormat &f, const LogicalType &t, idx_t j) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
        return UnifiedVectorFormat::GetData<int8_t>(f)[j];
    case LogicalTypeId::SMALLINT:
        return UnifiedVectorFormat::GetData<int16_t>(f)[j];
    case LogicalTypeId::INTEGER:
        return UnifiedVectorFormat::GetData<int32_t>(f)[j];
    default:
        return UnifiedVectorFormat::GetData<int64_t>(f)[j];
    }
}

} // namespace tqex
} // namespace duckdb
