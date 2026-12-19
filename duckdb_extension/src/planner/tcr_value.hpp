// SPDX-License-Identifier: Apache-2.0
// Encode a typed constant exactly as the same value in a DuckDB vector.
#pragma once

#include "planner/tcr_type.hpp"
#include "planner/tcr_temporal_key.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/uhugeint.hpp"
#include <cstring>

namespace duckdb {
namespace tqex {

inline int64_t TcrSignedBits(uint64_t v) {
    int64_t result;
    std::memcpy(&result, &v, sizeof(result));
    return result;
}

// Bias the sign bit exactly once at each bridge boundary. Signed comparisons
// of a biased key agree with unsigned order across both 64-bit limbs.
inline TqexTcrI128 PackTcrUnsigned128(uhugeint_t v) {
    return TqexTcrI128{v.lower, TcrSignedBits(v.upper ^ (1ULL << 63u))};
}

inline uhugeint_t UnpackTcrUnsigned128(TqexTcrI128 v) {
    return uhugeint_t(static_cast<uint64_t>(v.hi) ^ (1ULL << 63u), v.lo);
}

inline bool TcrFixedConstant(const Value &v, int64_t &lo, uint64_t &hi) {
    lo = 0;
    hi = 0;
    if (v.IsNull()) return false;
    switch (v.type().InternalType()) {
    case PhysicalType::BOOL: lo = BooleanValue::Get(v) ? 1 : 0; return true;
    case PhysicalType::INT8: lo = TinyIntValue::Get(v); return true;
    case PhysicalType::INT16: lo = SmallIntValue::Get(v); return true;
    case PhysicalType::INT32: lo = IntegerValue::Get(v); return true;
    case PhysicalType::INT64: lo = BigIntValue::Get(v); return true;
    case PhysicalType::UINT8: lo = UTinyIntValue::Get(v); return true;
    case PhysicalType::UINT16: lo = USmallIntValue::Get(v); return true;
    case PhysicalType::UINT32: lo = UIntegerValue::Get(v); return true;
    case PhysicalType::UINT64: lo = TcrSignedBits(UBigIntValue::Get(v)); return true;
    case PhysicalType::FLOAT: {
        const float f = FloatValue::Get(v);
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(f));
        lo = bits;
        return true;
    }
    case PhysicalType::DOUBLE: {
        const double d = DoubleValue::Get(v);
        std::memcpy(&lo, &d, sizeof(d));
        return true;
    }
    case PhysicalType::INT128: {
        const hugeint_t h = HugeIntValue::Get(v);
        lo = TcrSignedBits(h.lower);
        hi = static_cast<uint64_t>(h.upper);
        return true;
    }
    case PhysicalType::INTERVAL:
    case PhysicalType::UINT128: {
        const TqexTcrI128 bits = v.type().InternalType() == PhysicalType::INTERVAL
                                     ? PackTcrInterval(IntervalValue::Get(v))
                                     : PackTcrUnsigned128(UhugeIntValue::Get(v));
        lo = TcrSignedBits(bits.lo);
        hi = static_cast<uint64_t>(bits.hi);
        return true;
    }
    default: return false;
    }
}

} // namespace tqex
} // namespace duckdb
