// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/exception.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "tqex_batch_c_api.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace duckdb {
namespace tqex {

// Typed staging owned by the storage/execution boundary. No plan or workload
// identity is retained here; buffers may safely outlive a query's physical root.
class NativeHostColumnBuffer {
public:
    NativeHostColumnBuffer()
        : active(false), scalar_type(0), logical_type(LogicalTypeId::INVALID), row_count(0),
          all_valid(true) {}

    void Initialize(LogicalTypeId logical_type_p, int32_t scalar_type_p,
                    idx_t reserve_rows = 2ULL * 1024ULL * 1024ULL) {
        if (active) {
            if (scalar_type != scalar_type_p || logical_type != logical_type_p) {
                throw InternalException("native scan column has conflicting scalar layouts");
            }
            return;
        }
        active = true;
        logical_type = logical_type_p;
        scalar_type = scalar_type_p;
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
            int32_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_INT64:
            int64_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_FLOAT32:
            float32_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_FLOAT64:
            float64_values.reserve(reserve_rows);
            break;
        case TQEX_BATCH_SCALAR_STRING:
            string_offsets.reserve(reserve_rows + 1);
            string_offsets.push_back(0);
            break;
        default:
            throw InternalException("unsupported native scan morsel scalar type");
        }
    }

    bool Active() const {
        return active;
    }

    // Flat FSST output from a proven non-NULL segment. Build final offsets once;
    // on a budget miss leave the packet unchanged so the caller can flush and retry.
    bool TryAppendFlatText(const string_t *values, idx_t count, idx_t byte_limit) {
        auto end = string_bytes.size();
        const auto old_offsets = string_offsets.size();
        ReserveAmortized(string_offsets, count);
        for (idx_t i = 0; i < count; ++i) {
            if (end > byte_limit || values[i].GetSize() > byte_limit - end) {
                string_offsets.resize(old_offsets);
                return false;
            }
            end += values[i].GetSize();
            string_offsets.push_back(NumericCast<int64_t>(end));
        }
        string_bytes.resize(end);
        for (idx_t i = 0; i < count; ++i) {
            const auto len = values[i].GetSize();
            if (len) std::memcpy(string_bytes.data() + string_offsets[old_offsets+i-1], values[i].GetData(), len);
        }
        if (!all_valid) validity.insert(validity.end(), count, uint8_t(1));
        row_count += count;
        return true;
    }

    void Append(Vector &input, idx_t count, int64_t measured_string_bytes = -1) {
        UnifiedVectorFormat format;
        input.ToUnifiedFormat(count, format);
        const bool identity = !format.sel->IsSet();
        switch (logical_type) {
        case LogicalTypeId::TINYINT:
            AppendConverted<int8_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::SMALLINT:
            AppendConverted<int16_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::DATE:
            AppendValues<int32_t>(format, count, identity, int32_values);
            break;
        case LogicalTypeId::UTINYINT:
            AppendConverted<uint8_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::USMALLINT:
            AppendConverted<uint16_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::UINTEGER:
            AppendConverted<uint32_t, int32_t>(format, count, int32_values);
            break;
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_TZ:
            AppendValues<int64_t>(format, count, identity, int64_values);
            break;
        case LogicalTypeId::DECIMAL:
            if (scalar_type == TQEX_BATCH_SCALAR_INT32) {
                AppendValues<int32_t>(format, count, identity, int32_values);
            } else {
                AppendValues<int64_t>(format, count, identity, int64_values);
            }
            break;
        case LogicalTypeId::UBIGINT:
            AppendConverted<uint64_t, int64_t>(format, count, int64_values);
            break;
        case LogicalTypeId::FLOAT:
            AppendValues<float>(format, count, identity, float32_values);
            break;
        case LogicalTypeId::DOUBLE:
            AppendValues<double>(format, count, identity, float64_values);
            break;
        case LogicalTypeId::VARCHAR:
            AppendStrings(format, count, measured_string_bytes);
            break;
        default:
            throw InternalException("unsupported native scan morsel input type");
        }
        const bool chunk_all_valid = identity && format.validity.CheckAllValid(count);
        if (chunk_all_valid && all_valid) {
            row_count += count;
            return;
        }
        if (all_valid) {
            validity.assign(row_count, uint8_t(1));
            all_valid = false;
        }
        // Keep validity on the same amortized-growth rule as the value buffer:
        // an exact per-chunk reserve made filtered ClickBench scans copy the
        // whole validity prefix on every 2048-row chunk.
        if (chunk_all_valid) {
            ReserveAmortized(validity, count);
            validity.insert(validity.end(), count, uint8_t(1));
        } else {
            ReserveAmortized(validity, count);
            for (idx_t row = 0; row < count; row++) {
                const auto source_index = format.sel->get_index(row);
                validity.push_back(format.validity.RowIsValid(source_index) ? 1 : 0);
            }
        }
        row_count += count;
    }

    void AppendValue(const Value &value) {
        const bool value_is_valid = !value.IsNull();
        switch (logical_type) {
        case LogicalTypeId::TINYINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<int8_t>())
                                                  : 0);
            break;
        case LogicalTypeId::SMALLINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<int16_t>())
                                                  : 0);
            break;
        case LogicalTypeId::INTEGER:
            int32_values.push_back(value_is_valid ? value.GetValue<int32_t>() : 0);
            break;
        case LogicalTypeId::DATE:
            int32_values.push_back(value_is_valid ? value.GetValue<date_t>().days : 0);
            break;
        case LogicalTypeId::UTINYINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<uint8_t>())
                                                  : 0);
            break;
        case LogicalTypeId::USMALLINT:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<uint16_t>())
                                                  : 0);
            break;
        case LogicalTypeId::UINTEGER:
            int32_values.push_back(value_is_valid ? NumericCast<int32_t>(value.GetValue<uint32_t>())
                                                  : 0);
            break;
        case LogicalTypeId::BIGINT:
            int64_values.push_back(value_is_valid ? value.GetValue<int64_t>() : 0);
            break;
        case LogicalTypeId::TIMESTAMP:
            int64_values.push_back(value_is_valid ? value.GetValue<timestamp_t>().value : 0);
            break;
        case LogicalTypeId::TIMESTAMP_TZ:
            int64_values.push_back(value_is_valid ? value.GetValue<timestamp_tz_t>().value : 0);
            break;
        case LogicalTypeId::DECIMAL:
            if (scalar_type == TQEX_BATCH_SCALAR_INT32) {
                int32_values.push_back(value_is_valid ? value.GetValueUnsafe<int32_t>() : 0);
            } else {
                int64_values.push_back(value_is_valid ? value.GetValueUnsafe<int64_t>() : 0);
            }
            break;
        case LogicalTypeId::UBIGINT:
            int64_values.push_back(value_is_valid ? NumericCast<int64_t>(value.GetValue<uint64_t>())
                                                  : 0);
            break;
        case LogicalTypeId::FLOAT:
            float32_values.push_back(
                value_is_valid ? value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>() : 0.0f);
            break;
        case LogicalTypeId::DOUBLE:
            float64_values.push_back(
                value_is_valid ? value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>() : 0.0);
            break;
        case LogicalTypeId::VARCHAR: {
            if (value_is_valid) {
                const auto string_value = value.GetValue<string>();
                const auto pointer = reinterpret_cast<const uint8_t *>(string_value.data());
                string_bytes.insert(string_bytes.end(), pointer, pointer + string_value.size());
            }
            string_offsets.push_back(NumericCast<int64_t>(string_bytes.size()));
            break;
        }
        default:
            throw InternalException("unsupported native scan morsel output type");
        }

        if (value_is_valid && all_valid) {
            row_count++;
            return;
        }
        if (all_valid) {
            validity.assign(row_count, uint8_t(1));
            all_valid = false;
        }
        validity.push_back(value_is_valid ? 1 : 0);
        row_count++;
    }

    const void *Data() const {
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
            return int32_values.data();
        case TQEX_BATCH_SCALAR_INT64:
            return int64_values.data();
        case TQEX_BATCH_SCALAR_FLOAT32:
            return float32_values.data();
        case TQEX_BATCH_SCALAR_FLOAT64:
            return float64_values.data();
        default:
            throw InternalException("unsupported native scan morsel scalar type");
        }
    }

    const uint8_t *Validity() const {
        return all_valid ? nullptr : validity.data();
    }

    int32_t ScalarType() const {
        return scalar_type;
    }

    const int64_t *StringOffsets() const {
        return string_offsets.data();
    }

    const uint8_t *StringBytes() const {
        return string_bytes.data();
    }

    int64_t StringByteLength() const {
        return NumericCast<int64_t>(string_bytes.size());
    }

    idx_t StringByteSize() const {
        return string_bytes.size();
    }

    idx_t MaximumStringByteLength() const {
        if (scalar_type != TQEX_BATCH_SCALAR_STRING || string_offsets.size() != row_count + 1) {
            return 0;
        }
        idx_t maximum = 0;
        for (idx_t row = 0; row < row_count; ++row) {
            maximum = std::max<idx_t>(
                maximum, NumericCast<idx_t>(string_offsets[row + 1] - string_offsets[row]));
        }
        return maximum;
    }

    idx_t RowCount() const {
        return row_count;
    }

    idx_t ResidentByteSize() const {
        idx_t data_bytes = 0;
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
        case TQEX_BATCH_SCALAR_FLOAT32:
            data_bytes = row_count * sizeof(int32_t);
            break;
        case TQEX_BATCH_SCALAR_INT64:
        case TQEX_BATCH_SCALAR_FLOAT64:
            data_bytes = row_count * sizeof(int64_t);
            break;
        case TQEX_BATCH_SCALAR_STRING:
            data_bytes = (row_count + 1) * sizeof(int64_t) + string_bytes.size();
            break;
        default:
            throw InternalException("unsupported resident cache scalar type");
        }
        // NativeBatch materializes a dense boolean validity tensor even when
        // DuckDB reports an all-valid vector.
        return data_bytes + row_count * sizeof(uint8_t);
    }

    Value ValueAt(idx_t row, const LogicalType &type) const {
        if (row >= row_count) {
            throw InternalException("native scan morsel row index is out of range");
        }
        if (!all_valid && validity[row] == 0) {
            return Value(type);
        }
        switch (type.id()) {
        case LogicalTypeId::TINYINT:
            return Value::TINYINT(NumericCast<int8_t>(int32_values[row]));
        case LogicalTypeId::SMALLINT:
            return Value::SMALLINT(NumericCast<int16_t>(int32_values[row]));
        case LogicalTypeId::INTEGER:
            return Value::INTEGER(int32_values[row]);
        case LogicalTypeId::UTINYINT:
            return Value::UTINYINT(NumericCast<uint8_t>(int32_values[row]));
        case LogicalTypeId::USMALLINT:
            return Value::USMALLINT(NumericCast<uint16_t>(int32_values[row]));
        case LogicalTypeId::UINTEGER:
            return Value::UINTEGER(NumericCast<uint32_t>(int32_values[row]));
        case LogicalTypeId::BIGINT:
            return Value::BIGINT(int64_values[row]);
        case LogicalTypeId::UBIGINT:
            return Value::UBIGINT(NumericCast<uint64_t>(int64_values[row]));
        case LogicalTypeId::FLOAT:
            return Value::FLOAT(float32_values[row]);
        case LogicalTypeId::DOUBLE:
            return Value::DOUBLE(float64_values[row]);
        case LogicalTypeId::DATE:
            return Value::DATE(date_t(int32_values[row]));
        case LogicalTypeId::TIMESTAMP:
            return Value::TIMESTAMP(timestamp_t(int64_values[row]));
        case LogicalTypeId::TIMESTAMP_TZ:
            return Value::TIMESTAMPTZ(timestamp_tz_t(int64_values[row]));
        case LogicalTypeId::DECIMAL:
            return Value::DECIMAL(scalar_type == TQEX_BATCH_SCALAR_INT32
                                      ? int64_t(int32_values[row])
                                      : int64_values[row],
                                  DecimalType::GetWidth(type), DecimalType::GetScale(type));
        case LogicalTypeId::VARCHAR: {
            const auto start = string_offsets[row];
            const auto end = string_offsets[row + 1];
            return Value(string(reinterpret_cast<const char *>(string_bytes.data() + start),
                                NumericCast<idx_t>(end - start)));
        }
        default:
            throw InternalException("unsupported filtered scan output type");
        }
    }

    void Reset() {
        int32_values.clear();
        int64_values.clear();
        float32_values.clear();
        float64_values.clear();
        string_offsets.clear();
        string_offsets.push_back(0);
        string_bytes.clear();
        validity.clear();
        row_count = 0;
        all_valid = true;
    }

private:
    template <class T>
    void AppendValues(const UnifiedVectorFormat &format, idx_t count, bool identity,
                      vector<T> &destination) {
        const auto source = reinterpret_cast<const T *>(format.data);
        if (identity) {
            destination.insert(destination.end(), source, source + count);
            return;
        }
        // A filtered scan emits one small chunk per standard vector while the
        // morsel accumulates hundreds of thousands of rows. Reserving exactly
        // size+count on every chunk reallocates and copies the whole prefix
        // each time, which is quadratic in the morsel row count. Grow
        // geometrically so selective filters stay linear. ClickBench Q2
        // (AdvEngineID<>0) and Q11/Q12 showed the endpoint: the 64K-row
        // filtered morsel spent seconds in this copy loop.
        ReserveAmortized(destination, count);
        for (idx_t row = 0; row < count; row++) {
            destination.push_back(source[format.sel->get_index(row)]);
        }
    }

    template <class SOURCE, class TARGET>
    void AppendConverted(const UnifiedVectorFormat &format, idx_t count,
                         vector<TARGET> &destination) {
        const auto source = reinterpret_cast<const SOURCE *>(format.data);
        ReserveAmortized(destination, count);
        if (count > STANDARD_VECTOR_SIZE && !format.sel->IsSet() && format.validity.AllValid()) {
            // Widen a coalesced scan batch directly into the reserved tail.
            destination.insert(destination.end(), source, source + count);
            return;
        }
        for (idx_t row = 0; row < count; row++) {
            destination.push_back(static_cast<TARGET>(source[format.sel->get_index(row)]));
        }
    }

    template <class T>
    static void ReserveAmortized(vector<T> &destination, idx_t count) {
        if (destination.capacity() - destination.size() >= count) {
            return;
        }
        const auto required = destination.size() + count;
        const auto doubled = destination.capacity() * 2;
        destination.reserve(std::max<idx_t>(required, doubled));
    }

    void AppendStrings(const UnifiedVectorFormat &format, idx_t count, int64_t measured_bytes) {
        const auto source = reinterpret_cast<const string_t *>(format.data);
        ReserveAmortized(string_offsets, count);
        // String scans used to call vector::insert once per row. ClickBench
        // Q11/Q12/Q24-Q27 decode up to 100M VARCHARs, so the per-row capacity
        // check and short memcpy dominated the host scan. Size the payload
        // once, then copy into the known destination range.
        idx_t incoming_bytes = measured_bytes >= 0 ? idx_t(measured_bytes) : 0;
        if (measured_bytes < 0) {
            for (idx_t row = 0; row < count; row++) {
                const auto source_index = format.sel->get_index(row);
                if (format.validity.RowIsValid(source_index)) {
                    incoming_bytes += source[source_index].GetSize();
                }
            }
        }
        const auto start = string_bytes.size();
        const auto required = start + incoming_bytes;
        if (required > string_bytes.size()) {
            string_bytes.resize(required);
        }
        idx_t cursor = start;
        for (idx_t row = 0; row < count; row++) {
            const auto source_index = format.sel->get_index(row);
            if (format.validity.RowIsValid(source_index)) {
                const auto &value = source[source_index];
                const auto size = value.GetSize();
                if (size > 0) {
                    if (size > required - cursor) {
                        throw InternalException("native VARCHAR chunk exceeds its measured size");
                    }
                    std::memcpy(string_bytes.data() + cursor, value.GetData(), size);
                    cursor += size;
                }
            }
            string_offsets.push_back(NumericCast<int64_t>(cursor));
        }
        if (cursor != required) {
            throw InternalException("native VARCHAR chunk shorter than its measured size");
        }
    }

    bool active;
    int32_t scalar_type;
    LogicalTypeId logical_type;
    vector<int32_t> int32_values;
    vector<int64_t> int64_values;
    vector<float> float32_values;
    vector<double> float64_values;
    vector<int64_t> string_offsets;
    vector<uint8_t> string_bytes;
    vector<uint8_t> validity;
    idx_t row_count;
    bool all_valid;
};

} // namespace tqex
} // namespace duckdb
