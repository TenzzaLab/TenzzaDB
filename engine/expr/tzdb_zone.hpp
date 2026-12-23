#pragma once

#include "runtime/gpu_compat.hpp"
#include "expr/expr_bytecode_vm.hpp"
#include "expr/tzdb_zone_table.hpp"
#include "tenzza_expr_api.h"

namespace tenzza::expr::tzdb {

constexpr int64_t kSecondUs = 1000000;
constexpr int64_t kDayUs = 86400 * kSecondUs;

struct ZoneView {
    const Transition *entries;
    uint32_t count;
    int32_t initial;

    template<bool Local>
    __device__ int64_t OffsetUs(int64_t micros) const {
        if (!count) return initial * kSecondUs;
        const int64_t seconds = FloorDivI64(micros, kSecondUs);
        uint32_t index = 0;
        for (uint32_t width = count; width > 1; width = (width + 1) / 2) {
            const uint32_t probe = index + width / 2;
            const Transition entry = entries[probe];
            const int64_t boundary = entry.utc + (Local ? entry.offset : 0);
            index = seconds >= boundary ? probe : index;
        }
        return entries[index].offset * kSecondUs;
    }

    __device__ bool ContainsUtc(int64_t micros) const {
        return !count || (micros >= kStart * kSecondUs && micros < kEnd * kSecondUs);
    }
};

__device__ inline int64_t Monday(int64_t days) {
    return days - FloorModI64(days + 3, 7);
}

__device__ inline int64_t ExtractLocal(int64_t local, int32_t part) {
    const int64_t days = FloorDivI64(local, kDayUs);
    const int64_t seconds = FloorModI64(local, kDayUs) / kSecondUs;
    const CivilDate date = CivilFromDays(days);
    switch (part) {
    case TENZZA_TZ_PART_SECOND: return seconds % 60;
    case TENZZA_TZ_PART_MINUTE: return seconds / 60 % 60;
    case TENZZA_TZ_PART_HOUR: return seconds / 3600;
    case TENZZA_TZ_PART_DAY: return date.day;
    case TENZZA_TZ_PART_WEEK: {
        const int64_t thursday = Monday(days) + 3;
        const int64_t year = CivilFromDays(thursday).year;
        return (thursday - DaysFromCivil(year, 1, 1)) / 7 + 1;
    }
    case TENZZA_TZ_PART_MONTH: return date.month;
    case TENZZA_TZ_PART_QUARTER: return (date.month - 1) / 3 + 1;
    case TENZZA_TZ_PART_YEAR: return date.year;
    case TENZZA_TZ_PART_DOW: return FloorModI64(days + 4, 7);
    default: return days - DaysFromCivil(date.year, 1, 1) + 1;
    }
}

__device__ inline int64_t TruncateLocal(int64_t local, int32_t part) {
    if (part <= TENZZA_TZ_PART_HOUR) {
        const int64_t unit = kSecondUs * (part == TENZZA_TZ_PART_SECOND ? 1 :
                                         part == TENZZA_TZ_PART_MINUTE ? 60 : 3600);
        return local - FloorModI64(local, unit);
    }
    const int64_t days = FloorDivI64(local, kDayUs);
    if (part == TENZZA_TZ_PART_DAY) return days * kDayUs;
    if (part == TENZZA_TZ_PART_WEEK) return Monday(days) * kDayUs;
    const CivilDate date = CivilFromDays(days);
    const int32_t month = part == TENZZA_TZ_PART_MONTH ? date.month :
                          part == TENZZA_TZ_PART_QUARTER ? (date.month - 1) / 3 * 3 + 1 : 1;
    return DaysFromCivil(date.year, month, 1) * kDayUs;
}

__device__ inline bool Evaluate(ZoneView zone, int32_t op, int32_t part,
                                int64_t input, int64_t &result) {
    constexpr int64_t kTsPosInf = INT64_MAX;
    constexpr int64_t kTsNegInf = -INT64_MAX;
    if ((op == TENZZA_TZ_TO_LOCAL_TS || op == TENZZA_TZ_FROM_LOCAL_TS) &&
        (input == kTsPosInf || input == kTsNegInf)) {
        result = input;
        return true;
    }
    if (input < INT64_MIN + 370 * kDayUs || input > INT64_MAX - 2 * kDayUs) return false;
    if (op == TENZZA_TZ_FROM_LOCAL_TS) {
        result = input - zone.OffsetUs<true>(input);
        return zone.ContainsUtc(result);
    }
    if (!zone.ContainsUtc(input)) return false;
    const int64_t local = input + zone.OffsetUs<false>(input);
    if (op == TENZZA_TZ_EXTRACT) {
        result = ExtractLocal(local, part);
    } else if (op == TENZZA_TZ_DATE_TRUNC) {
        if (part <= TENZZA_TZ_PART_MINUTE) {
            const int64_t unit = kSecondUs * (part == TENZZA_TZ_PART_SECOND ? 1 : 60);
            result = input - FloorModI64(local, unit);
            return zone.ContainsUtc(result);
        }
        const int64_t truncated = TruncateLocal(local, part);
        result = truncated - zone.OffsetUs<true>(truncated);
        return zone.ContainsUtc(result);
    } else {
        result = local;
    }
    return true;
}

}
