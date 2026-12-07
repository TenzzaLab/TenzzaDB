// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/host_column_buffer.hpp"
#include <limits>

using namespace duckdb;
using namespace duckdb::tqex;

template <class S, class T>
static bool Check(LogicalType type, int scalar) {
    NativeHostColumnBuffer output;
    output.Initialize(type.id(), scalar, 2);
    const idx_t n = STANDARD_VECTOR_SIZE + 1;
    Vector flat(type, n);
    auto *src = FlatVector::GetData<S>(flat);
    for (idx_t i = 0; i < n; ++i) {
        src[i] = i % 3 == 0 ? std::numeric_limits<S>::lowest() :
                 i % 3 == 1 ? S(1) : std::numeric_limits<S>::max();
    }
    output.Append(flat, n);
    if (output.RowCount() != n || output.Validity()) return false;
    FlatVector::Validity(flat).SetInvalid(1);
    sel_t offsets[] = {2, 1, 0, 2};
    SelectionVector sel(offsets);
    Vector subset(flat, sel, 4);
    output.Append(subset, 4);
    const auto *values = static_cast<const T *>(output.Data());
    const auto *valid = output.Validity();
    if (output.RowCount() != n + 4 || !valid) return false;
    for (idx_t i = 0; i < n + 4; ++i) {
        if (bool(valid[i]) != (i != n + 1)) return false;
        if (valid[i] && values[i] != static_cast<T>(src[i < n ? i : offsets[i - n]])) return false;
    }
    return true;
}

int main() {
    return Check<int8_t, int32_t>(LogicalType::TINYINT, TQEX_BATCH_SCALAR_INT32) &&
           Check<int16_t, int32_t>(LogicalType::SMALLINT, TQEX_BATCH_SCALAR_INT32) &&
           Check<uint8_t, int32_t>(LogicalType::UTINYINT, TQEX_BATCH_SCALAR_INT32) &&
           Check<uint16_t, int32_t>(LogicalType::USMALLINT, TQEX_BATCH_SCALAR_INT32) &&
           Check<uint32_t, int32_t>(LogicalType::UINTEGER, TQEX_BATCH_SCALAR_INT32) &&
           Check<uint64_t, int64_t>(LogicalType::UBIGINT, TQEX_BATCH_SCALAR_INT64) ? 0 : 1;
}
