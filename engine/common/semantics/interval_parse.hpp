// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "common/semantics/datetime_calendar.hpp"
#include "tenzza_types.h"

namespace tenzza::common::semantics {

inline constexpr int32_t kIntervalCastKind = 24;

struct IntervalParser {
    const uint8_t *data;
    uint32_t size;
    uint32_t pos = 0;
    // Ordinary syntax rejection has no error. DuckDB's TRY_CAST still
    // throws on checked numeric conversion and accumulation failures.
    calendar::TemporalStatus error = calendar::TemporalStatus::Ok;
    int64_t months = 0, days = 0, micros = 0;
    static constexpr int64_t million = 1000000;

    TENZZA_HD bool Digit() const {
        return pos < size && data[pos] >= '0' && data[pos] <= '9';
    }

    TENZZA_HD void Spaces() {
        while (pos < size && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\n')) ++pos;
    }

    TENZZA_HD int64_t Fraction() {
        if (pos == size || data[pos] != '.') return 0;
        ++pos;
        int64_t fraction = 0;
        for (int32_t place = 100000; Digit(); place /= 10) fraction += (data[pos++] - '0') * place;
        return fraction;
    }

    TENZZA_HD bool ClockField(int64_t &field) {
        if (pos == size) return true;
        if (!Digit()) return false;
        field = data[pos++] - '0';
        if (Digit()) field = field * 10 + (data[pos++] - '0');
        return field < 60;
    }

    TENZZA_HD bool Fail(calendar::TemporalStatus status) {
        error = status;
        return false;
    }

    TENZZA_HD bool Add(int64_t &field, int64_t delta, int64_t high = INT64_MAX) {
        const int64_t low = -high - 1;
        if (delta < low || delta > high) return Fail(calendar::TemporalStatus::InvalidInput);
        if ((delta > 0 && field > high - delta) || (delta < 0 && field < low - delta))
            return Fail(calendar::TemporalStatus::Range);
        field += delta;
        return true;
    }

    TENZZA_HD bool AddUnits(int64_t &field, int64_t value, int64_t scale, int64_t high) {
        int64_t product;
        if (!calendar::detail::CheckedMulI64Cal(value, scale, product))
            return Fail(calendar::TemporalStatus::Range);
        return Add(field, product, high);
    }

    TENZZA_HD bool Clock(int64_t hours, bool negative) {
        ++pos;
        int64_t minutes = 0, seconds = 0;
        if (!ClockField(minutes)) return false;
        if (pos < size && (data[pos++] != ':' || !ClockField(seconds))) return false;
        // DuckDB accumulates the terminal clock in the microsecond field
        // and applies its sign to the result. Preserve the field width.
        const auto clock = ((hours * 60 + minutes) * 60 + seconds) * million + Fraction();
        const auto total = static_cast<uint64_t>(micros) + static_cast<uint64_t>(clock);
        micros = static_cast<int64_t>(negative ? 0ULL - total : total);
        return true;
    }

    TENZZA_HD bool Unit(uint32_t start, int64_t number, int64_t fraction) {
        const auto matches = [&](const char *word) {
            for (uint32_t index = start; index < pos; ++index) {
                if ((*word == 0) || (data[index] | 32) != *word++) return false;
            }
            return *word == 0;
        };
        int64_t scale = 0;
        if (matches("year") || matches("years") || matches("yr") || matches("yrs") || matches("y")) scale = 12;
        else if (matches("decade") || matches("decades") || matches("dec") || matches("decs")) scale = 120;
        else if (matches("century") || matches("centuries") || matches("cent") || matches("c")) scale = 1200;
        else if (matches("millennium") || matches("millenniums") || matches("millennia") ||
                 matches("millenium") || matches("mil") || matches("mils")) scale = 12000;
        else if (matches("quarter") || matches("quarters")) scale = 3;
        else if (matches("month") || matches("months") || matches("mon") || matches("mons")) scale = 1;
        if (scale) {
            if (!AddUnits(months, number, scale, INT32_MAX) ||
                !Add(months, fraction * scale / million, INT32_MAX))
                return false;
            return scale > 3 || Add(days, (fraction * scale % million) * 30 / million, INT32_MAX);
        }
        if (matches("day") || matches("days") || matches("d") || matches("dayofmonth")) scale = 1;
        else if (matches("week") || matches("weeks") || matches("w") || matches("weekofyear")) scale = 7;
        if (scale) {
            return AddUnits(days, number, scale, INT32_MAX) &&
                   Add(days, fraction * scale / million, INT32_MAX) &&
                   Add(micros, (fraction * scale % million) * 86400);
        }
        if (matches("hour") || matches("hours") || matches("hr") || matches("hrs") || matches("h"))
            scale = 3600 * million;
        else if (matches("minute") || matches("minutes") || matches("min") || matches("mins") || matches("m"))
            scale = 60 * million;
        else if (matches("second") || matches("seconds") || matches("sec") ||
                 matches("secs") || matches("s")) scale = million;
        else if (matches("millisecond") || matches("milliseconds") || matches("ms") || matches("msec") ||
                 matches("msecs") || matches("msecond") || matches("mseconds")) scale = 1000;
        else if (matches("microsecond") || matches("microseconds") || matches("us") || matches("usec") ||
                 matches("usecs") || matches("usecond") || matches("useconds")) {
            const auto rounded = static_cast<uint64_t>(number) + static_cast<uint64_t>(fraction * 2 / million);
            return Add(micros, static_cast<int64_t>(rounded));
        } else return false;
        return AddUnits(micros, number, scale, INT64_MAX) &&
               Add(micros, fraction * scale / million);
    }

    TENZZA_HD bool Parse() {
        if (size && data[0] == '@') ++pos;
        bool found = false;
        for (;;) {
            Spaces();
            if (pos == size) return found;
            if (size - pos >= 3 && (data[pos] | 32) == 'a' && (data[pos + 1] | 32) == 'g' &&
                (data[pos + 2] | 32) == 'o') {
                pos += 3;
                Spaces();
                if (pos != size) return false;
                months = static_cast<int32_t>(0u - static_cast<uint32_t>(months));
                days = static_cast<int32_t>(0u - static_cast<uint32_t>(days));
                micros = static_cast<int64_t>(0ULL - static_cast<uint64_t>(micros));
                return found;
            }
            const bool negative = data[pos] == '-';
            if (negative) ++pos;
            const uint32_t start = pos;
            int64_t number = 0;
            bool overflow = false;
            while (Digit()) {
                const int digit = data[pos++] - '0';
                if (number > (INT64_MAX - digit) / 10) overflow = true;
                else number = number * 10 + digit;
            }
            if (pos == size) return found;
            if (start == pos) return false;
            if (data[pos] == ':') return pos - start <= 9 && Clock(number, negative);
            if (overflow) return Fail(calendar::TemporalStatus::InvalidInput);
            const int64_t fraction = Fraction();
            Spaces();
            const uint32_t unit = pos;
            while (pos < size && (data[pos] | 32) >= 'a' && (data[pos] | 32) <= 'z') ++pos;
            const int64_t whole = negative ? -number : number;
            const int64_t part = negative ? -fraction : fraction;
            // An empty first specifier means implicit seconds. DuckDB
            // checks the numeric value before rejecting trailing junk.
            if (!found && unit == pos)
                return AddUnits(micros, whole, million, INT64_MAX) && Add(micros, part) && pos == size;
            if (!Unit(unit, whole, part)) return false;
            found = true;
        }
    }
};

TENZZA_HD inline bool ParseIntervalDuckDB(const uint8_t *data, uint32_t size, TenzzaI128 &result,
                                           uint8_t &numeric_error) {
    IntervalParser parser{data, size};
    const bool valid = parser.Parse();
    numeric_error = static_cast<uint8_t>(parser.error);
    if (!valid) return false;
    tenzza::common::calendar::PackIntervalToWords(static_cast<int32_t>(parser.months),
        static_cast<int32_t>(parser.days), parser.micros, result.lo, result.hi);
    return true;
}

} // namespace tenzza::common::semantics
