// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Date and decimal conversion and expression error diagnostics: MITNAR-1.0, TenzzaLab 2026.
struct VmColumn {
    device const uchar *data;
    device const uchar *validity;
    device const uint *offsets;
    device const uint *lengths;
    ulong bytes;
    device const uint *codes;
    device const uchar *dictValid;
    uint type, rows;
};
struct VmInstruction {
    uchar op, dst, first, second, third, type, flags, aux;
    long imm;
    ulong extra;
};
struct VmParams {
    ushort count;
    uchar result, dtype, inputs, live, literals, collation;
    uint poolSize, flags;
    ushort2 strings[16];
    uchar pool[256];
    VmInstruction code[64];
    uint rows, base, mode, target, width, scale, output, options;
};
struct VmValue {
    MetalI128 bits;
    uint type;
    bool valid, error;
};

inline bool vmFloat(uint type) { return type == 8 || type == 9; }
inline VmValue vmInt(long number) { return VmValue{i128_from_i64(number), 3, true, false}; }
inline VmValue vmReal(SoftF64 value) { return VmValue{i128_from_u64(value.bits), 9, true, false}; }
inline SoftF64 vmDouble(VmValue value) {
    if (value.type == 9) return SoftF64{value.bits.lo};
    if (value.type == 8) return f64_from_f32(as_type<float>(uint(value.bits.lo)));
    MetalI128 mag = i128_magnitude(value.bits);
    SoftF64 result = f64_from_u64(mag.lo);
    if (mag.hi) result = f64_add(result, f64_mul(f64_from_u64(ulong(mag.hi)), SoftF64{0x43f0000000000000ul}));
    if (value.bits.hi < 0) result.bits |= 1ul << 63;
    return result;
}
inline bool vmIsFiniteF64(SoftF64 v) {
    return ((v.bits >> 52u) & 2047ul) != 2047ul;
}
inline SoftF64 vmRoundHalfAwayF64(SoftF64 number) {
    ulong mag = number.bits & 0x7FFFFFFFFFFFFFFFul;
    if (mag == 0ul) return number;
    int exponent = int((number.bits >> 52u) & 2047ul) - 1023;
    if (exponent >= 52) return number;
    ulong sign = number.bits & (1ul << 63u);
    if (exponent < 0) {
        ulong r = sign;
        if (exponent == -1) r |= 0x3FF0000000000000ul;
        return SoftF64{r};
    }
    ulong unit = 1ul << uint(52 - exponent);
    ulong frac = number.bits & (unit - 1ul);
    ulong bits = number.bits - frac;
    if (frac >= (unit >> 1u)) bits += unit;
    return SoftF64{bits};
}
inline SoftF64 vmPow10F64(uint e) {
    if (e > 308u) return SoftF64{0x7FF0000000000000ul};
    SoftF64 res = SoftF64{0x3FF0000000000000ul};
    SoftF64 base = SoftF64{0x4024000000000000ul};
    while (e > 0u) {
        if (e & 1u) res = f64_mul(res, base);
        e >>= 1u;
        if (e > 0u) base = f64_mul(base, base);
    }
    return res;
}
inline bool vmTruth(VmValue value) {
    if (vmFloat(value.type)) return (vmDouble(value).bits << 1) != 0;
    return value.bits.lo || value.bits.hi;
}
constant ulong kVmPow10U64[20] = { 1ul, 10ul, 100ul, 1000ul, 10000ul, 100000ul, 1000000ul, 10000000ul, 100000000ul, 1000000000ul, 10000000000ul, 100000000000ul, 1000000000000ul, 10000000000000ul, 100000000000000ul, 1000000000000000ul, 10000000000000000ul, 100000000000000000ul, 1000000000000000000ul, 10000000000000000000ul };
constant MetalI128 kVmPow10I128[39] = {
    {1ul, 0l},
    {10ul, 0l},
    {100ul, 0l},
    {1000ul, 0l},
    {10000ul, 0l},
    {100000ul, 0l},
    {1000000ul, 0l},
    {10000000ul, 0l},
    {100000000ul, 0l},
    {1000000000ul, 0l},
    {10000000000ul, 0l},
    {100000000000ul, 0l},
    {1000000000000ul, 0l},
    {10000000000000ul, 0l},
    {100000000000000ul, 0l},
    {1000000000000000ul, 0l},
    {10000000000000000ul, 0l},
    {100000000000000000ul, 0l},
    {1000000000000000000ul, 0l},
    {10000000000000000000ul, 0l},
    {7766279631452241920ul, 5l},
    {3875820019684212736ul, 54l},
    {1864712049423024128ul, 542l},
    {200376420520689664ul, 5421l},
    {2003764205206896640ul, 54210l},
    {1590897978359414784ul, 542101l},
    {15908979783594147840ul, 5421010l},
    {11515845246265065472ul, 54210108l},
    {4477988020393345024ul, 542101086l},
    {7886392056514347008ul, 5421010862l},
    {5076944270305263616ul, 54210108624l},
    {13875954555633532928ul, 542101086242l},
    {9632337040368467968ul, 5421010862427l},
    {4089650035136921600ul, 54210108624275l},
    {4003012203950112768ul, 542101086242752l},
    {3136633892082024448ul, 5421010862427522l},
    {12919594847110692864ul, 54210108624275221l},
    {68739955140067328ul, 542101086242752217l},
    {687399551400673280ul, 5421010862427522170l}
};
inline ulong vmPow10U64(uint digits) {
    return digits < 20u ? kVmPow10U64[digits] : 0ul;
}
inline MetalI128 vmPower(uint digits) {
    if (digits <= 38u) return kVmPow10I128[digits];
    MetalI128 result = kVmPow10I128[38];
    for (uint index = 38u; index < digits; ++index) result = i128_mul(result, i128_from_i64(10));
    return result;
}
inline bool vmFits(MetalI128 value, uint type) {
    if (type >= 8) return true;
    uint shift = 64 - (8u << (type & 3));
    if (type >= 4) return !value.hi && value.lo <= (~0ul >> shift);
    return i128_cmp(value, i128_from_i64(as_type<long>(value.lo << shift) >> shift)) == 0;
}
inline VmValue vmCast(VmValue value, uint type, int delta, uint width) {
    if (!value.valid) return value;
    bool failed = false;
    if (type == 10) value.bits = i128_from_i64(vmTruth(value));
    else if (vmFloat(type) || vmFloat(value.type)) {
        SoftF64 number = vmDouble(value);
        if (delta) {
            VmValue factor = vmInt(0);
            factor.bits = vmPower(uint(abs(delta)));
            number = delta > 0 ? f64_mul(number, vmDouble(factor)) : f64_div(number, vmDouble(factor));
        }
        if (type == 9) value.bits = i128_from_u64(number.bits);
        else if (type == 8) value.bits = i128_from_u64(as_type<uint>(f64_to_f32(number)));
        else {
            uint expBits = uint((number.bits >> 52u) & 2047u);
            if (expBits == 2047u) {
                failed = true;
                value.bits = i128_from_i64(0);
            } else if (delta == 0 && width == 0u && type < 8u) {
                // Exact DuckDB 1.3 float->int cast: half-open range check BEFORE round-half-even!
                bool isSigned = (type < 4u);
                ulong loBits = 0ul, hiBits = 0ul;
                long minSigned = 0l;
                if (type == 0u)      { loBits = 0xC060000000000000ul; hiBits = 0x4060000000000000ul; minSigned = -128l; }
                else if (type == 1u) { loBits = 0xC0E0000000000000ul; hiBits = 0x40E0000000000000ul; minSigned = -32768l; }
                else if (type == 2u) { loBits = 0xC1E0000000000000ul; hiBits = 0x41E0000000000000ul; minSigned = -2147483648l; }
                else if (type == 3u) { loBits = 0xC3E0000000000000ul; hiBits = 0x43E0000000000000ul; minSigned = (-9223372036854775807l - 1l); }
                else if (type == 4u) { loBits = 0x0000000000000000ul; hiBits = 0x4070000000000000ul; }
                else if (type == 5u) { loBits = 0x0000000000000000ul; hiBits = 0x40F0000000000000ul; }
                else if (type == 6u) { loBits = 0x0000000000000000ul; hiBits = 0x41F0000000000000ul; }
                else                 { loBits = 0x0000000000000000ul; hiBits = 0x43F0000000000000ul; }
                SoftF64 dNorm = ((number.bits << 1u) == 0ul) ? SoftF64{0ul} : number;
                if (f64_cmp_total_order(dNorm, SoftF64{loBits}) < 0 ||
                    f64_cmp_total_order(dNorm, SoftF64{hiBits}) >= 0) {
                    failed = true;
                    value.bits = i128_from_i64(0);
                } else {
                    // Round-half-to-even on IEEE-754 SoftF64
                    int exp = int(expBits) - 1023;
                    SoftF64 rounded = dNorm;
                    if (exp < 52 && (dNorm.bits << 1u) != 0ul) {
                        bool neg = (dNorm.bits >> 63u) != 0ul;
                        if (exp < 0) {
                            ulong frac = (dNorm.bits & 0x000FFFFFFFFFFFFFul);
                            rounded.bits = neg ? (1ul << 63u) : 0ul;
                            if (exp == -1 && frac > 0ul) rounded.bits |= 0x3FF0000000000000ul;
                        } else {
                            uint fbits = uint(52 - exp);
                            ulong unit = 1ul << fbits;
                            ulong mask = unit - 1ul;
                            ulong frac = dNorm.bits & mask;
                            ulong halfUnit = unit >> 1u;
                            rounded.bits = dNorm.bits - frac;
                            bool odd = ((rounded.bits & unit) != 0ul);
                            if (frac > halfUnit || (frac == halfUnit && odd)) rounded.bits += unit;
                        }
                    }
                    if (f64_cmp_total_order(rounded, SoftF64{hiBits}) >= 0) {
                        if (isSigned) value.bits = i128_from_i64(minSigned);
                        else { failed = true; value.bits = i128_from_i64(0); }
                    } else if (type == 7u) {
                        // Extract exact U64 magnitude from rounded non-negative SoftF64
                        int rexp = int((rounded.bits >> 52u) & 2047u) - 1023;
                        if ((rounded.bits << 1u) == 0ul || rexp < 0) value.bits = i128_from_u64(0ul);
                        else {
                            ulong mant = (rounded.bits & 0x000FFFFFFFFFFFFFul) | 0x0010000000000000ul;
                            ulong uv = (rexp >= 52) ? (mant << uint(rexp - 52)) : (mant >> uint(52 - rexp));
                            value.bits = i128_from_u64(uv);
                        }
                    } else {
                        value.bits = i128_from_i64(f64_to_i64(rounded, failed));
                    }
                }
            } else {
                // Float -> DECIMAL or I128: round half away from zero then convert
                int exp = int(expBits) - 1023;
                SoftF64 rounded = number;
                if (exp < 52 && (number.bits << 1u) != 0ul) {
                    bool neg = (number.bits >> 63u) != 0ul;
                    if (exp < 0) {
                        rounded.bits = neg ? (1ul << 63u) : 0ul;
                        if (exp == -1) rounded.bits |= 0x3FF0000000000000ul;
                    } else {
                        uint fbits = uint(52 - exp);
                        ulong unit = 1ul << fbits;
                        ulong frac = number.bits & (unit - 1ul);
                        rounded.bits = number.bits - frac;
                        if (frac >= (unit >> 1u)) rounded.bits += unit;
                    }
                }
                value.bits = i128_from_i64(f64_to_i64(rounded, failed));
            }
        }
    } else if (delta > 0) value.bits = i128_mul(value.bits, vmPower(uint(delta)), failed);
    else if (delta < 0) {
        MetalI128 divisor = vmPower(uint(-delta));
        MetalI128 rem = i128_magnitude(i128_mod(value.bits, divisor));
        long step = value.bits.hi < 0 ? -1 : 1;
        value.bits = i128_div(value.bits, divisor);
        if (i128_cmp(rem, i128_div(divisor, i128_from_i64(2))) >= 0)
            value.bits = i128_add(value.bits, i128_from_i64(step));
    }
    value.type = type;
    bool decOvf = false;
    if (width) {
        if (width <= 18u && value.bits.hi == (as_type<long>(value.bits.lo) >> 63)) {
            long v = as_type<long>(value.bits.lo);
            ulong mag = (v < 0l) ? (0ul - ulong(v)) : ulong(v);
            decOvf = (mag >= vmPow10U64(width));
        } else {
            decOvf = (u128_cmp(i128_magnitude(value.bits), vmPower(width)) >= 0);
        }
    }
    value.error |= failed || !vmFits(value.bits, type) || decOvf;
    return value;
}

inline VmValue vmLoad(device const VmColumn *cols, uint index, uint row, device atomic_uint *status) {
    VmColumn col = cols[index];
    VmValue value = vmInt(0);
    value.type = col.type;
    if (col.validity && !(col.validity[row >> 3] & (1u << (row & 7u)))) {
        value.valid = false;
        return value;
    }
    device const uchar *data = col.data;
    switch (col.type) {
        case 0: value.bits = i128_from_i64(as_type<char>(data[row])); break;
        case 1: value.bits = i128_from_i64(reinterpret_cast<device const short *>(data)[row]); break;
        case 2: value.bits = i128_from_i64(reinterpret_cast<device const int *>(data)[row]); break;
        case 3: value.bits = i128_from_i64(reinterpret_cast<device const long *>(data)[row]); break;
        case 4: case 10: value.bits.lo = data[row]; break;
        case 5: value.bits.lo = reinterpret_cast<device const ushort *>(data)[row]; break;
        case 6: case 8: value.bits.lo = reinterpret_cast<device const uint *>(data)[row]; break;
        case 7: case 9: value.bits.lo = reinterpret_cast<device const ulong *>(data)[row]; break;
        case 11: {
            uint idx = row;
            if (col.codes) {
                idx = col.codes[row];
                if (idx == 0xffffffffu || (col.dictValid && !(col.dictValid[idx >> 3] & (1u << (idx & 7u))))) {
                    value.valid = false;
                    break;
                }
            }
            ulong start = col.offsets[idx];
            ulong length = col.lengths ? col.lengths[idx] : col.offsets[idx + 1] - start;
            if (start > col.bytes || length > col.bytes - start) {
                atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
                value.valid = false;
            } else {
                value.bits = MetalI128{reinterpret_cast<ulong>(data) + start, long(length)};
            }
            break;
        }
        case 12: value.bits = reinterpret_cast<device const MetalI128 *>(data)[row]; break;
    }
    return value;
}
inline uchar vmByte(constant VmParams &args, MetalI128 slice, uint pos) {
    return slice.lo < 256ul ? args.pool[slice.lo + pos]
                            : reinterpret_cast<device const uchar *>(slice.lo)[pos];
}
inline int vmCompare(VmValue lhs, VmValue rhs, constant VmParams &args) {
    if (lhs.type == 11) {
        for (uint pos = 0; pos < uint(min(lhs.bits.hi, rhs.bits.hi)); ++pos) {
            int diff = int(vmByte(args, lhs.bits, pos)) - int(vmByte(args, rhs.bits, pos));
            if (diff) return diff;
        }
        return int(lhs.bits.hi > rhs.bits.hi) - int(lhs.bits.hi < rhs.bits.hi);
    }
    if (vmFloat(lhs.type) || vmFloat(rhs.type)) return f64_cmp_total_order(vmDouble(lhs), vmDouble(rhs));
    return i128_cmp(lhs.bits, rhs.bits);
}

inline long vmFloorDiv(long number, long divisor) { return number / divisor - long(number % divisor < 0); }
inline long vmDays(long year, long month, long day) {
    year -= month <= 2;
    long era = vmFloorDiv(year, 400);
    long part = year - era * 400;
    return era * 146097 + part * 365 + part / 4 - part / 100 +
           (153 * (month > 2 ? month - 3 : month + 9) + 2) / 5 + day - 719469;
}
struct VmDate { long x, y, z; };
inline VmDate vmCivil(long days) {
    days += 719468;
    long era = vmFloorDiv(days, 146097);
    long part = days - era * 146097;
    long year = (part - part / 1460 + part / 36524 - part / 146096) / 365;
    long ordinal = part - (365 * year + year / 4 - year / 100);
    long mp = (5 * ordinal + 2) / 153;
    long month = mp < 10 ? mp + 3 : mp - 9;
    return VmDate{era * 400 + year + (month <= 2), month, ordinal - (153 * mp + 2) / 5 + 1};
}
inline VmValue vmTime(uint op, VmValue src, uint type) {
    long number = as_type<long>(src.bits.lo);
    int infKind = 0;
    if (src.type == 2) {
        int d32 = int(number);
        if (d32 == 2147483647) infKind = 1;
        else if (d32 == -2147483647) infKind = -1;
        else if (d32 == (-2147483647 - 1)) infKind = -2;
    } else {
        if (number == 9223372036854775807l) infKind = 1;
        else if (number == -9223372036854775807l) infKind = -1;
        else if (number == (-9223372036854775807l - 1l)) infKind = -2;
    }
    if (infKind != 0) {
        bool isTrunc = (op == 19u || (op >= 39u && op <= 45u) || op == 55u);
        if (!isTrunc) return VmValue{};
        if (type == 2u) {
            return vmInt(long(infKind == 1 ? 2147483647 : (infKind == -1 ? -2147483647 : (-2147483647 - 1))));
        }
        return vmInt(infKind == 1 ? 9223372036854775807l : (infKind == -1 ? -9223372036854775807l : (-9223372036854775807l - 1l)));
    }
    long days = src.type == 2 ? number : vmFloorDiv(number, 86400000000l);
    long micros = src.type == 2 ? days * 86400000000l : number;
    long seconds = (vmFloorDiv(micros, 1000000) % 86400 + 86400) % 86400;
    VmDate civil = vmCivil(days);
    long monday = days - ((days + 3) % 7 + 7) % 7;
    switch (op) {
        case 18: return vmInt(civil.x);
        case 19: return vmInt(vmFloorDiv(micros, 60000000) * 60000000);
        case 20: return vmInt(seconds / 60 % 60);
        case 39: return vmInt(vmFloorDiv(micros, 1000000) * 1000000);
        case 40: return vmInt(vmFloorDiv(micros, 3600000000l) * 3600000000l);
        case 41: return vmInt(days);
        case 42: days = monday; break;
        case 43: days = vmDays(civil.x, civil.y, 1); break;
        case 44: days = vmDays(civil.x, (civil.y - 1) / 3 * 3 + 1, 1); break;
        case 45: days = vmDays(civil.x, 1, 1); break;
        case 46: return vmInt(seconds % 60);
        case 47: return vmInt(seconds / 3600);
        case 48: return vmInt(civil.z);
        case 49: return vmInt(civil.y);
        case 50: return vmInt((civil.y - 1) / 3 + 1);
        case 51: return vmInt(((days + 4) % 7 + 7) % 7);
        case 52: return vmInt(days - vmDays(civil.x, 1, 1) + 1);
        case 53: return vmInt((monday + 3 - vmDays(vmCivil(monday + 3).x, 1, 1)) / 7 + 1);
        case 54: return vmReal(f64_div(f64_from_i64(micros), f64_from_i64(1000000)));
        case 55: return vmInt(days);
        case 81: return vmInt(micros / 1000);
    }
    return vmInt(type == 2 ? days : days * 86400000000l);
}

inline int vmDigits(device const uchar *str, uint count) {
    int number = 0;
    for (uint pos = 0; pos < count; ++pos) {
        if (str[pos] < '0' || str[pos] > '9') return -1;
        number = number * 10 + str[pos] - '0';
    }
    return number;
}
// Numeric DATE casts consume a prefix, including an optional BC marker.
// The special names must consume the entire string except for whitespace.
inline bool vmCastSpace(uchar ch) { return ch == ' ' || (ch >= 9 && ch <= 13); }
inline bool vmCastDigit(uchar ch) { return ch >= '0' && ch <= '9'; }

inline VmValue vmParseDatePrefix(device const uchar *str, uint n) {
    uint p = 0;
    while (p < n && vmCastSpace(str[p])) ++p;
    const bool neg = p < n && str[p] == '-';
    if (neg) ++p;
    if (p == n) return VmValue{};
    if (!vmCastDigit(str[p])) {
        ulong word = 0;
        const uint begin = p;
        while (p < n && !vmCastSpace(str[p])) {
            uchar ch = str[p++];
            if (p - begin > 8 || !((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'))) return VmValue{};
            word = (word << 8) | (ch | 32);
        }
        while (p < n && vmCastSpace(str[p])) ++p;
        if (p != n) return VmValue{};
        if (word == 0x65706f6368ul) return vmInt(0); // epoch
        if (word == 0x696e66696e697479ul) return vmInt(neg ? -2147483647l : 2147483647l); // infinity
        return VmValue{};
    }
    long year = 0;
    while (p < n && vmCastDigit(str[p])) {
        if (year >= 100000000l) return VmValue{};
        year = year * 10 + str[p++] - '0';
    }
    if (p == n) return VmValue{};
    const uchar sep = str[p++];
    if (sep != '-' && sep != '/' && sep != '\\' && sep != ' ') return VmValue{};
    if (p == n || !vmCastDigit(str[p])) return VmValue{};
    int month = str[p++] - '0';
    if (p < n && vmCastDigit(str[p])) month = month * 10 + str[p++] - '0';
    if (p == n || str[p++] != sep || p == n || !vmCastDigit(str[p])) return VmValue{};
    int day = str[p++] - '0';
    if (p < n && vmCastDigit(str[p])) day = day * 10 + str[p++] - '0';
    if (n - p >= 5 && vmCastSpace(str[p]) && str[p + 1] == '(' &&
        (str[p + 2] | 32) == 'b' && (str[p + 3] | 32) == 'c' && str[p + 4] == ')') {
        if (neg || year == 0) return VmValue{};
        year = 1 - year;
        p += 5;
    }
    if (neg) year = -year;
    if ((p < n && vmCastDigit(str[p])) || month < 1 || month > 12 || day < 1 || day > 31) return VmValue{};
    const long days = vmDays(year, month, day);
    if (days < -2147483646l || days > 2147483646l) return VmValue{};
    const VmDate civil = vmCivil(days);
    return (civil.x == year && civil.y == month && civil.z == day) ? vmInt(days) : VmValue{};
}

inline bool vmReadExponent(device const uchar *str, uint n, thread uint &p, thread int &exponent) {
    ++p;
    const bool decrease = p < n && str[p] == '-';
    if (p < n && (decrease || str[p] == '+')) ++p;
    if (p == n) return false;
    const uint begin = p;
    while (p < n && vmCastDigit(str[p])) {
        exponent = exponent * 10 + str[p++] - '0';
        if (exponent > (decrease ? 32768 : 32767)) return false;
        if (p < n && str[p] == '_') {
            ++p;
            if (p == n || !vmCastDigit(str[p])) return false;
        }
    }
    if (p > begin && p < n && str[p] == '.') ++p;
    if (decrease) exponent = -exponent;
    return true;
}

// DuckDB separates the whole and fractional accumulators for integral
// targets. The final decimal power uses the accumulator's 64-bit width.
inline VmValue vmParseInteger(device const uchar *str, uint n, uint type) {
    uint p = 0;
    while (p < n && vmCastSpace(str[p])) ++p;
    if (p == n) return VmValue{};
    bool neg = str[p] == '-';
    const bool u64 = type == 7;
    const bool isSigned = type < 4;
    if (neg && !isSigned) {
        ++p;
        if (p == n) return VmValue{};
        while (p < n) if (str[p++] != '0') return VmValue{};
        return vmInt(0);
    }
    const uint bits = 8u << (type & 3u);
    const ulong bound = isSigned ? (1ul << (bits - 1u)) - ulong(!neg) : ~0ul >> (64u - bits);
    const ulong wholeLimit = u64 ? ~0ul : (1ul << 63u) - ulong(!neg);
    const ulong fracLimit = u64 ? ~0ul : (~0ul >> 1u);
    ulong value = 0, fraction = 0;
    ushort digits = 0;
    bool dot = false, seen = false;
    const uint marker = n - p >= 2 && str[p] == '0' ? (str[p + 1] | 32) : 0;
    const uint base = marker == 'x' ? 16u : marker == 'b' ? 2u : 10u;
    if (base != 10) p += 2;
    else if (neg || str[p] == '+') ++p;
    bool separator = false;
    while (p < n) {
        const uchar ch = str[p];
        if (!dot && !separator && base == 10 && ch == '.') { dot = true; ++p; continue; }
        uint digit = 16u;
        if (vmCastDigit(ch)) digit = ch - '0';
        else if (base == 16 && (ch | 32) >= 'a' && (ch | 32) <= 'f') digit = (ch | 32) - 'a' + 10;
        if (digit >= base) break;
        ++p;
        seen = true;
        separator = p < n && str[p] == '_';
        if (separator) ++p;
        if (dot) {
            if (fraction <= (fracLimit - digit) / 10) { fraction = fraction * 10 + digit; ++digits; }
        } else {
            if (value > (wholeLimit - digit) / base) return VmValue{};
            value = value * base + digit;
        }
    }
    if (separator || (base != 10 && (!seen || p != n))) return VmValue{};
    if (!seen && (dot || p == n || !vmCastSpace(str[p]))) return VmValue{};
    if (p < n && (str[p] | 32) == 'e') {
        int exponent = 0;
        if (!vmReadExponent(str, n, p, exponent)) return VmValue{};
        if (exponent < 0) {
            while (value && exponent++ < 0) { fraction = value % 10; value /= 10; }
            digits = 1;
        } else {
            for (int i = 0; value && i < exponent; ++i) {
                if (value > wholeLimit / 10) return VmValue{};
                value *= 10;
            }
            if (fraction) {
                const int shift = short(exponent - int(digits));
                bool subtract = false;
                ulong remainder = 0;
                if (shift < 0) {
                    if (-shift > (u64 ? 20 : 19)) fraction = 0;
                    else {
                        ulong divisor = vmPow10U64(uint(-shift - 1)) * 10ul;
                        subtract = !u64 && (divisor >> 63u);
                        if (subtract) divisor = 0ul - divisor;
                        remainder = fraction % divisor;
                        fraction /= divisor;
                    }
                } else {
                    for (int i = 0; i < shift; ++i) {
                        if (fraction > fracLimit / 10) return VmValue{};
                        fraction *= 10;
                    }
                }
                if (subtract) {
                    if (value < fraction) { value = fraction - value; neg = !neg; }
                    else value -= fraction;
                } else {
                    if (value > wholeLimit - fraction) return VmValue{};
                    value += fraction;
                }
                fraction = remainder;
                digits -= ushort(exponent);
            }
        }
    }
    while (p < n && vmCastSpace(str[p])) ++p;
    if (p != n || value > bound || (neg && !isSigned && value)) return VmValue{};
    while (fraction > 10) { fraction /= 10; --digits; }
    if (digits == 1 && fraction >= 5) {
        if (value == bound) return VmValue{};
        ++value;
    }
    VmValue result = vmInt(as_type<long>(neg ? 0ul - value : value));
    result.type = type;
    return result;
}

// Match DecimalCastOperation's ordering: retain fractional digits up to
// storage precision, finalize against the declared width, then shift zeros.
inline VmValue vmParseDecimal(device const uchar *str, uint n, constant VmParams &args) {
    uint p = 0;
    while (p < n && vmCastSpace(str[p])) ++p;
    if (p == n) return VmValue{};
    const bool neg = str[p] == '-';
    if (neg || str[p] == '+') ++p;
    if (p == n) return VmValue{};
    // Narrow DuckDB decimals are transported in widened output columns.
    const uint maxDigits = args.width <= 4u ? 4u : args.width <= 9u ? 9u : 18u;
    const uint storageBits = args.width <= 4u ? 16u : args.width <= 9u ? 32u : 64u;
    const uint integral = args.width - args.scale;
    bool dot = false, seen = false, extra = false, round = false;
    uint whole = 0, fraction = 0;
    ulong value = 0;
    while (p < n) {
        const uchar ch = str[p];
        if (!dot && ch == '.') { dot = true; ++p; continue; }
        if (!vmCastDigit(ch)) break;
        ++p;
        seen = true;
        if (p < n && str[p] == '_') {
            ++p;
            if (p == n || !vmCastDigit(str[p])) return VmValue{};
        }
        if (dot) {
            if (fraction == args.scale && !extra) { extra = true; round = ch >= '5'; }
            if (whole + fraction == maxDigits) continue;
            ++fraction;
        } else {
            if (value == 0 && ch == '0') continue;
            if (whole == integral) return VmValue{};
            ++whole;
        }
        value = value * 10 + (ch - '0');
    }
    if (!seen && (dot || p == n || !vmCastSpace(str[p]))) return VmValue{};
    int exponent = 0;
    if (p < n && (str[p] | 32) == 'e' && !vmReadExponent(str, n, p, exponent)) return VmValue{};
    while (p < n && vmCastSpace(str[p])) ++p;
    if (p != n) return VmValue{};
    const uint excess = fraction > args.scale ? fraction - args.scale : 0;
    const uint used = exponent > 0 ? min(excess, uint(exponent)) : 0;
    bool roundExcess = false;
    for (uint i = used; i < excess; ++i) {
        roundExcess = value % 10 >= 5;
        value /= 10;
    }
    if ((exponent == 0 && round) || (exponent > 0 && roundExcess)) ++value;
    if (fraction < args.scale) value *= vmPow10U64(args.scale - fraction);
    if (value >= vmPow10U64(args.width)) return VmValue{};
    if (exponent < 0) {
        bool roundDown = false;
        for (int i = 0; i < -exponent && value; ++i) {
            roundDown = value % 10 >= 5;
            value /= 10;
        }
        if (roundDown) ++value;
    } else if (value) {
        const uint zeros = uint(exponent) - used;
        const ulong bound = (1ul << (storageBits - 1u)) - (neg ? 0ul : 1ul);
        if (zeros > integral - whole || value > bound / vmPow10U64(zeros)) return VmValue{};
        value *= vmPow10U64(zeros);
    }
    VmValue result = vmInt(neg ? -long(value) : long(value));
    result.type = args.output;
    return result;
}

inline VmValue vmParse(VmValue src, constant VmParams &args) {
    if (!src.valid) return VmValue{};
    uint length = uint(src.bits.hi);
    if (!length) return VmValue{};
    device const uchar *str = reinterpret_cast<device const uchar *>(src.bits.lo);
    if (args.target < 8) return vmParseInteger(str, length, args.target);
    if (args.target == 11) return vmParseDatePrefix(str, length);
    if (args.target == 13) return vmParseDecimal(str, length, args);
    while (length && str[0] <= 32) { ++str; --length; }
    while (length && str[length - 1] <= 32) --length;
    if (!length) return VmValue{};
    if (args.target == 10) {
        ulong word = 0;
        if (length > 5) return VmValue{};
        for (uint pos = 0; pos < length; ++pos) {
            uchar ch = str[pos];
            if (ch >= 'A' && ch <= 'Z') ch += 32;
            word = (word << 8) | ch;
        }
        if (word == 't' || word == '1' || word == 0x74727565ul) return vmInt(1);
        if (word == 'f' || word == '0' || word == 0x66616c7365ul) return vmInt(0);
        return VmValue{};
    }
    if (args.target == 12) {
        if (length < 10 || str[4] != '-' || str[7] != '-') return VmValue{};
        int year = vmDigits(str, 4), month = vmDigits(str + 5, 2), day = vmDigits(str + 8, 2);
        long days = vmDays(year, month, day);
        VmDate civil = vmCivil(days);
        if (year < 0 || civil.x != year || civil.y != month || civil.z != day) return VmValue{};
        if (length == 10) return vmInt(days * 86400000000l);
        if (length < 19 || (str[10] != ' ' && str[10] != 'T') || str[13] != ':' || str[16] != ':') return VmValue{};
        int hour = vmDigits(str + 11, 2), minute = vmDigits(str + 14, 2), second = vmDigits(str + 17, 2);
        if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 59) return VmValue{};
        long micros = (days * 86400 + hour * 3600 + minute * 60 + second) * 1000000;
        if (length > 19) {
            if (str[19] != '.' || length < 21 || length > 26) return VmValue{};
            int fraction = vmDigits(str + 20, length - 20);
            if (fraction < 0) return VmValue{};
            micros += fraction * long(vmPower(26 - length).lo);
        }
        return vmInt(micros);
    }
    bool negative = *str == '-';
    if (negative || *str == '+') { ++str; --length; }
    bool decimalPoint = false, seen = false, failed = false;
    int delta = 0;
    VmValue result = vmInt(0);
    for (uint pos = 0; pos < length; ++pos) {
        uchar digit = str[pos];
        if (digit == '.' && !decimalPoint) { decimalPoint = true; continue; }
        if ((digit | 32) == 'e' && seen) {
            ++pos;
            bool decrease = pos < length && str[pos] == '-';
            if (pos < length && (decrease || str[pos] == '+')) ++pos;
            if (pos >= length || length - pos > 3) return VmValue{};
            int exponent = vmDigits(str + pos, length - pos);
            if (exponent < 0) return VmValue{};
            delta += decrease ? -exponent : exponent;
            break;
        }
        if (digit < '0' || digit > '9') return VmValue{};
        seen = true;
        result.bits = i128_mul(result.bits, i128_from_i64(10), failed);
        if (failed) return VmValue{};
        result.bits = i128_add(result.bits, i128_from_i64(digit - '0'), failed);
        if (failed) return VmValue{};
        if (decimalPoint) --delta;
    }
    if (!seen) return VmValue{};
    if (negative) result.bits = i128_neg(result.bits);
    if (vmFloat(args.output)) {
        SoftF64 number = vmDouble(result);
        if (negative && !vmTruth(result)) number.bits |= 1ul << 63;
        while (delta > 18 || delta < -18) {
            SoftF64 factor = f64_from_u64(1000000000000000000ul);
            number = delta > 0 ? f64_mul(number, factor) : f64_div(number, factor);
            delta += delta > 0 ? -18 : 18;
        }
        result = vmReal(number);
    } else if (delta < -38) return vmInt(0);
    else if (delta > 38) return VmValue{};
    result = vmCast(result, args.output, delta, 0u);
    return result.error ? VmValue{} : result;
}

template<bool ExtTemporal>
inline VmValue vmApply(VmInstruction ins, VmValue lhs, VmValue rhs, VmValue third, constant VmParams &args) {
    uint op = ins.op;
    if (op == 17) return lhs.error ? lhs : lhs.valid && vmTruth(lhs) ? rhs : third;
    if (op == 24) return lhs;
    if (op == 25) return lhs.valid || lhs.error ? lhs : rhs;
    if (lhs.error || rhs.error || third.error) return VmValue{{0,0},0,false,true};
    if (op == 35 || op == 36) return vmInt(lhs.valid == (op == 36));
    if (op >= 77 && op <= 80) return vmInt((lhs.valid && vmTruth(lhs) == bool(op & 1)) != (op >= 79));
    if (op == 13 || op == 14) {
        bool decisive = op == 14;
        if ((lhs.valid && vmTruth(lhs) == decisive) || (rhs.valid && vmTruth(rhs) == decisive)) return vmInt(decisive);
        return lhs.valid && rhs.valid ? vmInt(!decisive) : VmValue{};
    }
    if (op == 74 || op == 75) {
        bool equal = lhs.valid == rhs.valid && (!lhs.valid || !vmCompare(lhs,rhs,args));
        return vmInt(equal == (op == 75));
    }
    if (op == 66 || op == 67) {
        if (!lhs.valid) return rhs;
        if (!rhs.valid) return lhs;
        return (vmCompare(lhs,rhs,args) > 0) == (op == 66) ? lhs : rhs;
    }
    if (!lhs.valid) return VmValue{};
    if (op == 26) return rhs.valid && !vmCompare(lhs,rhs,args) ? VmValue{} : lhs;
    if (op == 15) return vmInt(!vmTruth(lhs));
    if (op == 16 || op == 76) {
        ulong spec = (ins.flags & 8) ? ins.extra : 0;
        if (ExtTemporal) {
        uint cSrc = uint(spec & 255ul), cDst = uint((spec >> 8) & 255ul);
        if (cSrc == 8u && cDst == 8u) {
            ulong b = lhs.bits.lo;
            ulong key = b + (((b & 0xFFFFFFul) * 1000000ul) << 24u);
            return VmValue{{key, 0l}, ins.type, true, false};
        }
        if (cSrc == 9u && cDst == 9u) {
            ulong upperU = as_type<ulong>(lhs.bits.hi) >> 32u;
            long months = lhs.bits.hi < 0l ? (long(upperU) - 4294967296l) : long(upperU);
            long days = long(uint(as_type<ulong>(lhs.bits.hi) & 0xFFFFFFFFul)) - 2147483648l;
            long micros = as_type<long>(lhs.bits.lo ^ (1ul << 63u));
            const long dayUs = 86400000000l;
            days += micros / dayUs;
            micros %= dayUs;
            months += days / 30l;
            days %= 30l;
            long m = months > 2147483647l ? 2147483647l : (months < -2147483648l ? -2147483648l : months);
            days += (months - m) * 30l;
            long d = days > 2147483647l ? 2147483647l : (days < -2147483648l ? -2147483648l : days);
            micros += (days - d) * dayUs;
            long biasedDays = d + 2147483648l;
            ulong outLo = as_type<ulong>(micros) ^ (1ul << 63u);
            long outHi = m * 4294967296l + biasedDays;
            return VmValue{{outLo, outHi}, ins.type, true, false};
        }
        if (cSrc >= 2u || cDst >= 2u) {
            bool pair = (cSrc == 2u) ? (cDst >= 4u)
                      : (cSrc < 4u || cDst < 2u) ? false
                      : (cDst == 2u || cDst == 3u || cDst == 6u) ? true
                      : (cSrc == 7u) ? false
                      : (cSrc == 5u) ? (cDst == 7u)
                      : true;
            bool ok = pair;
            long outVal = 0l;
            if (ok) {
                long x = as_type<long>(lhs.bits.lo);
                long inf = (cSrc == 2u) ? 2147483647l : 9223372036854775807l;
                if (x == inf || x == -inf) {
                    if (cDst == 3u || (cSrc == 5u && cDst == 2u)) ok = false;
                    else {
                        long bound = (cDst == 2u) ? 2147483647l : 9223372036854775807l;
                        outVal = x < 0l ? -bound : bound;
                    }
                } else {
                    long micros = x;
                    long factor = (cSrc == 2u) ? 86400000000l : (cSrc == 4u) ? 1000000l : (cSrc == 5u) ? 1000l : 1l;
                    if (cSrc == 7u) {
                        micros = x / 1000l;
                    } else if (factor != 1l) {
                        bool ov = false;
                        MetalI128 prod = i128_mul(i128_from_i64(x), i128_from_i64(factor), ov);
                        long signHi = (prod.lo >> 63u) ? -1l : 0l;
                        if (ov || prod.hi != signHi) ok = false;
                        else micros = as_type<long>(prod.lo);
                    }
                    if (ok) {
                        if (cDst == 2u) {
                            long q = micros / 86400000000l, r = micros % 86400000000l;
                            outVal = r < 0l ? (q - 1l) : q;
                        } else if (cDst == 3u) {
                            long r = micros % 86400000000l;
                            outVal = r < 0l ? (r + 86400000000l) : r;
                        } else if (cDst == 7u) {
                            bool ov = false;
                            MetalI128 prod = i128_mul(i128_from_i64(micros), i128_from_i64(1000l), ov);
                            long signHi = (prod.lo >> 63u) ? -1l : 0l;
                            if (ov || prod.hi != signHi) ok = false;
                            else outVal = as_type<long>(prod.lo);
                        } else if (cDst == 5u || cDst == 4u) {
                            long twice = micros / (cDst == 5u ? 500l : 500000l);
                            outVal = (twice + (twice < 0l ? -1l : 1l)) / 2l;
                        } else {
                            outVal = micros;
                        }
                    }
                }
            }
            if (!ok) {
                bool throwsOnFail = (op != 76u) || (cSrc >= 4u && pair);
                return throwsOnFail ? VmValue{{0,0}, ins.type, false, true} : VmValue{};
            }
            VmValue res = vmInt(outVal);
            res.type = ins.type;
            return res;
        }
        }
        VmValue result = vmCast(lhs, ins.type, int(uchar(spec >> 40)) - int(uchar(spec >> 24)), uchar(spec >> 32));
        return op == 76 && result.error ? VmValue{} : result;
    }
    if (op == 81) {
        if (lhs.type == 7u && lhs.bits.lo > 9223372036854775807ul) return VmValue{{0,0},0,false,true};
        long ms = as_type<long>(lhs.bits.lo);
        bool ovf = false;
        MetalI128 prod = i128_mul(i128_from_i64(ms), i128_from_i64(1000l), ovf);
        long us = as_type<long>(prod.lo);
        long signHi = (us < 0l) ? -1l : 0l;
        if (ovf || prod.hi != signHi || us == 9223372036854775807l || us <= -9223372036854775807l) {
            return VmValue{{0,0},0,false,true};
        }
        return vmInt(us);
    }
    if ((op >= 18 && op <= 20) || (op >= 39 && op <= 55)) return vmTime(op,lhs,ins.type);
    if (op == 82) {
        if (!rhs.valid || !third.valid) return VmValue{};
        VmDate date{long(lhs.bits.lo), long(rhs.bits.lo), long(third.bits.lo)};
        VmValue result = vmInt(vmDays(date.x,date.y,date.z));
        VmDate civil = vmCivil(long(result.bits.lo));
        result.error = civil.x != date.x || civil.y != date.y || civil.z != date.z;
        return result;
    }
    if (ExtTemporal && op == 83) {
        long months = ins.imm;
        if (ins.second != 255u) {
            if (!rhs.valid) return VmValue{};
            if (rhs.type == 7u && rhs.bits.lo > 9223372036854775807ul) return VmValue{{0,0},0,false,true};
            months = as_type<long>(rhs.bits.lo);
        }
        bool srcDate = (lhs.type == 2u);
        long raw = as_type<long>(lhs.bits.lo);
        if (srcDate) {
            int d = int(raw);
            if (d == 2147483647) return vmInt(ins.type == 2u ? 2147483647l : 9223372036854775807l);
            if (d == -2147483647 || d == (-2147483647 - 1)) return vmInt(ins.type == 2u ? long(d) : -9223372036854775807l);
            VmDate c = vmCivil(long(d));
            bool ovf = false;
            MetalI128 tm = i128_add(i128_from_i64(c.y - 1l), i128_from_i64(months), ovf);
            if (ovf || tm.hi != (long(tm.lo) < 0 ? -1l : 0l)) return VmValue{{0,0},0,false,true};
            long totalM = as_type<long>(tm.lo);
            long yDelta = vmFloorDiv(totalM, 12l);
            long newM = (totalM - yDelta * 12l) + 1l;
            MetalI128 ny = i128_add(i128_from_i64(c.x), i128_from_i64(yDelta), ovf);
            if (ovf || ny.hi != (long(ny.lo) < 0 ? -1l : 0l)) return VmValue{{0,0},0,false,true};
            long newY = as_type<long>(ny.lo);
            if (newY < -5877641l || newY > 5881580l) return VmValue{{0,0},0,false,true};
            bool leap = ((newY % 4l) == 0l) && (((newY % 100l) != 0l) || ((newY % 400l) == 0l));
            long maxD = (newM == 2l) ? (leap ? 29l : 28l) : ((newM == 4l || newM == 6l || newM == 9l || newM == 11l) ? 30l : 31l);
            long newD = c.z > maxD ? maxD : c.z;
            long nd = vmDays(newY, newM, newD);
            if (nd < -2147483646l || nd > 2147483646l) return VmValue{{0,0},0,false,true};
            if (ins.type == 2u) return vmInt(nd);
            MetalI128 nus = i128_mul(i128_from_i64(nd), i128_from_i64(86400000000l), ovf);
            long us = as_type<long>(nus.lo);
            if (ovf || nus.hi != (us < 0 ? -1l : 0l) || us >= 9223372036854775807l || us <= -9223372036854775807l) return VmValue{{0,0},0,false,true};
            return vmInt(us);
        } else {
            if (raw == 9223372036854775807l || raw == -9223372036854775807l || raw == (-9223372036854775807l - 1l)) {
                return vmInt(ins.type == 2u ? (raw > 0 ? 2147483647l : -2147483647l) : raw);
            }
            long days = vmFloorDiv(raw, 86400000000l);
            long tod = raw - days * 86400000000l;
            VmDate c = vmCivil(days);
            bool ovf = false;
            MetalI128 tm = i128_add(i128_from_i64(c.y - 1l), i128_from_i64(months), ovf);
            if (ovf || tm.hi != (long(tm.lo) < 0 ? -1l : 0l)) return VmValue{{0,0},0,false,true};
            long totalM = as_type<long>(tm.lo);
            long yDelta = vmFloorDiv(totalM, 12l);
            long newM = (totalM - yDelta * 12l) + 1l;
            MetalI128 ny = i128_add(i128_from_i64(c.x), i128_from_i64(yDelta), ovf);
            if (ovf || ny.hi != (long(ny.lo) < 0 ? -1l : 0l)) return VmValue{{0,0},0,false,true};
            long newY = as_type<long>(ny.lo);
            if (newY < -5877641l || newY > 5881580l) return VmValue{{0,0},0,false,true};
            bool leap = ((newY % 4l) == 0l) && (((newY % 100l) != 0l) || ((newY % 400l) == 0l));
            long maxD = (newM == 2l) ? (leap ? 29l : 28l) : ((newM == 4l || newM == 6l || newM == 9l || newM == 11l) ? 30l : 31l);
            long newD = c.z > maxD ? maxD : c.z;
            long nd = vmDays(newY, newM, newD);
            if (nd < -2147483646l || nd > 2147483646l) return VmValue{{0,0},0,false,true};
            MetalI128 baseUs = i128_mul(i128_from_i64(nd), i128_from_i64(86400000000l), ovf);
            MetalI128 totUs = i128_add(baseUs, i128_from_i64(tod), ovf);
            long us = as_type<long>(totUs.lo);
            if (ovf || totUs.hi != (us < 0 ? -1l : 0l) || us >= 9223372036854775807l || us <= -9223372036854775807l) return VmValue{{0,0},0,false,true};
            return vmInt(ins.type == 2u ? nd : us);
        }
    }
    if (ExtTemporal && (op == 84u || op == 85u)) {
        bool isRound = (op == 84u);
        long digits = ins.imm;
        if (ins.second != 255u) {
            if (!rhs.valid) return VmValue{};
            if (rhs.type >= 4u && rhs.type <= 7u) digits = (rhs.bits.lo > 64ul) ? 64l : long(rhs.bits.lo);
            else digits = as_type<long>(rhs.bits.lo);
        }
        bool is128 = (ins.type == 12u);
        uint maxW = is128 ? 38u : ((ins.type == 1u) ? 4u : ((ins.type == 2u) ? 9u : 18u));
        uint effW = (ins.aux != 0u && uint(ins.aux) <= maxW) ? uint(ins.aux) : maxW;
        uint inScale = uint(ins.extra & 0xFFFFFFFFul);
        uint hiS = uint(ins.extra >> 32u);
        uint outScale = (hiS > 0u) ? (hiS - 1u) : ((digits <= 0l) ? 0u : ((digits >= long(inScale)) ? inScale : uint(digits)));
        if (inScale > maxW || outScale > maxW) return VmValue{{0,0},0,false,true};
        if (digits < 0l && digits <= -(long(effW) - long(inScale))) {
            VmValue z = vmInt(0); z.type = ins.type; return z;
        }
        long effDigits = (digits > long(inScale)) ? long(inScale) : digits;
        long drop = long(inScale) - effDigits;
        if (drop > long(maxW)) {
            VmValue z = vmInt(0); z.type = ins.type; return z;
        }
        MetalI128 q = lhs.bits;
        bool ovf = false;
        if (drop > 0l) {
            MetalI128 divS = vmPower(uint(drop));
            MetalI128 rem = i128_mod(q, divS);
            q = i128_div(q, divS);
            if (isRound) {
                MetalI128 halfDiv = i128_div(divS, i128_from_i64(2l));
                MetalI128 magRem = i128_magnitude(rem);
                if (i128_cmp(magRem, halfDiv) >= 0) {
                    q = i128_add(q, i128_from_i64(lhs.bits.hi < 0l ? -1l : 1l), ovf);
                    if (ovf) return VmValue{{0,0},0,false,true};
                }
            }
        }
        long shift = long(outScale) - effDigits;
        if (shift > 0l) {
            if (q.lo == 0ul && q.hi == 0l) {
                VmValue z = vmInt(0); z.type = ins.type; return z;
            }
            if (shift > long(maxW)) return VmValue{{0,0},0,false,true};
            q = i128_mul(q, vmPower(uint(shift)), ovf);
            if (ovf) return VmValue{{0,0},0,false,true};
        } else if (shift < 0l) {
            if (-shift > long(maxW)) {
                VmValue z = vmInt(0); z.type = ins.type; return z;
            }
            q = i128_div(q, vmPower(uint(-shift)));
        }
        if (effW < 38u && u128_cmp(i128_magnitude(q), vmPower(effW)) >= 0) {
            return VmValue{{0,0},0,false,true};
        }
        VmValue r{q, ins.type, true, !vmFits(q, ins.type)};
        return r;
    }
    if (op == 37 || op == 38) {
        if (vmFloat(lhs.type)) {
            SoftF64 number = vmDouble(lhs);
            number.bits = op == 37 ? number.bits ^ (1ul << 63) : number.bits & ~(1ul << 63);
            return vmReal(number);
        }
        if (op == 37 || lhs.bits.hi < 0) lhs.bits = i128_sub(i128_from_i64(0), lhs.bits, lhs.error);
        return lhs;
    }
    if (op == 60) return vmInt(vmCompare(lhs,vmInt(0),args));
    if (op >= 56 && op <= 58) {
        if (!vmFloat(lhs.type)) return lhs;
        SoftF64 number = vmDouble(lhs);
        int exponent = int((number.bits >> 52) & 2047) - 1023;
        if (exponent >= 52 || !vmTruth(lhs)) return lhs;
        bool negative = (number.bits >> 63) != 0;
        ulong unit = 1ul << uint(52 - max(exponent,0));
        bool increment = (op == 56 && negative) || (op == 57 && !negative);
        if (exponent < 0) {
            number.bits &= 1ul << 63;
            if (increment) number.bits |= 0x3ff0000000000000ul;
        } else {
            ulong fraction = number.bits & (unit - 1);
            number.bits -= fraction;
            if (increment && fraction) number.bits += unit;
        }
        return vmReal(number);
    }
    if (op == 59) {
        long digits = ins.imm;
        if (ins.second != 255u) {
            if (!rhs.valid) return VmValue{};
            if (rhs.type >= 4u && rhs.type <= 7u) {
                digits = (rhs.bits.lo > 400ul) ? 400l : long(rhs.bits.lo);
            } else {
                digits = as_type<long>(rhs.bits.lo);
            }
        }
        if (vmFloat(ins.type) || vmFloat(lhs.type)) {
            SoftF64 x = vmDouble(lhs);
            SoftF64 r = x;
            if (digits == 0l) {
                SoftF64 rv = vmRoundHalfAwayF64(x);
                r = vmIsFiniteF64(rv) ? rv : x;
            } else if (digits < 0l) {
                if (digits < -308l) {
                    r = SoftF64{0ul};
                } else {
                    SoftF64 mod = vmPow10F64(uint(-digits));
                    SoftF64 rv = f64_mul(vmRoundHalfAwayF64(f64_div(x, mod)), mod);
                    r = vmIsFiniteF64(rv) ? rv : SoftF64{0ul};
                }
            } else {
                if (digits > 308l) {
                    r = x;
                } else {
                    SoftF64 mod = vmPow10F64(uint(digits));
                    SoftF64 rv = f64_div(vmRoundHalfAwayF64(f64_mul(x, mod)), mod);
                    r = vmIsFiniteF64(rv) ? rv : x;
                }
            }
            return vmReal(r);
        }
        if (ins.type <= 3u) {
            if (digits >= 0l) return lhs;
            if (digits <= -19l) {
                VmValue z = vmInt(0);
                z.type = ins.type;
                return z;
            }
            long p10 = long(vmPow10U64(uint(-digits)));
            long sa = as_type<long>(lhs.bits.lo);
            long halfStep = p10 / 2l;
            long adj = (sa < 0l) ? -halfStep : halfStep;
            long sum = as_type<long>(ulong(sa) + ulong(adj));
            long q = sum / p10;
            ulong prod = ulong(q) * ulong(p10);
            uint shift = 64u - (8u << (ins.type & 3u));
            long masked = as_type<long>(prod << shift) >> shift;
            VmValue res = vmInt(masked);
            res.type = ins.type;
            return res;
        }
        return lhs;
    }
    if (op != 73 && !rhs.valid) return VmValue{};
    if (op >= 7 && op <= 12) {
        int order = vmCompare(lhs,rhs,args);
        return vmInt(op == 7 ? order == 0 : op == 8 ? order != 0 : op == 9 ? order < 0 :
                     op == 10 ? order <= 0 : op == 11 ? order > 0 : order >= 0);
    }
    if (op >= 68 && op <= 73) {
        ulong left = lhs.bits.lo, right = rhs.bits.lo;
        ulong bits = op == 68 ? left & right : op == 69 ? left | right : op == 70 ? left ^ right :
                     op == 73 ? ~left : right >= 64 ? 0ul : op == 71 ? left << right :
                     lhs.type < 4 ? ulong(long(left) >> right) : left >> right;
        uint shift = 64 - (8u << (ins.type & 3));
        if (ins.type < 4) return vmInt(as_type<long>(bits << shift) >> shift);
        return VmValue{i128_from_u64(bits & (~0ul >> shift)), ins.type, true, false};
    }
    if (vmFloat(ins.type)) {
        SoftF64 left = vmDouble(lhs), right = vmDouble(rhs);
        if (op == 3) return vmReal(f64_add(left,right));
        if (op == 4) return vmReal(f64_sub(left,right));
        if (op == 5) return vmReal(f64_mul(left,right));
        return vmReal(f64_div(left,right));
    }
    MetalI128 left = lhs.bits, right = rhs.bits;
    VmValue result = vmInt(0);
    const bool fast64 = (left.hi == (as_type<long>(left.lo) >> 63)) &&
                        (right.hi == (as_type<long>(right.lo) >> 63));
    if (op == 3 || op == 21 || op == 29) {
        if (fast64) {
            long a = as_type<long>(left.lo), b = as_type<long>(right.lo);
            long s = as_type<long>(ulong(a) + ulong(b));
            if (((ulong(a ^ s) & ulong(b ^ s)) >> 63u) == 0ul) result.bits = i128_from_i64(s);
            else result.bits = i128_add(left, right, result.error);
        } else {
            result.bits = i128_add(left, right, result.error);
        }
    } else if (op == 4 || op == 22 || op == 30) {
        if (fast64) {
            long a = as_type<long>(left.lo), b = as_type<long>(right.lo);
            long d = as_type<long>(ulong(a) - ulong(b));
            if (((ulong(a ^ b) & ulong(a ^ d)) >> 63u) == 0ul) result.bits = i128_from_i64(d);
            else result.bits = i128_sub(left, right, result.error);
        } else {
            result.bits = i128_sub(left, right, result.error);
        }
    } else if (op == 5 || op == 23 || op == 31) {
        if (fast64) {
            long a = as_type<long>(left.lo), b = as_type<long>(right.lo);
            result.bits = MetalI128{ulong(a) * ulong(b), mulhi(a, b)};
        } else {
            result.bits = i128_mul(left, right, result.error);
        }
    } else {
        if (!vmTruth(rhs)) return VmValue{};
        bool handledDiv64 = false;
        if (fast64 && (op < 86 || (ins.imm >= -18 && ins.imm <= 18))) {
            long a = as_type<long>(left.lo), b = as_type<long>(right.lo);
            bool okScale = true;
            if (op >= 86) {
                if (ins.imm > 0) {
                    long f = long(vmPow10U64(uint(ins.imm)));
                    long lo = as_type<long>(ulong(a) * ulong(f));
                    if (mulhi(a, f) == (lo >> 63)) a = lo;
                    else okScale = false;
                } else if (ins.imm < 0) {
                    long f = long(vmPow10U64(uint(-ins.imm)));
                    long lo = as_type<long>(ulong(b) * ulong(f));
                    if (mulhi(b, f) == (lo >> 63)) b = lo;
                    else okScale = false;
                }
            }
            if (okScale && !(a == (-9223372036854775807l - 1l) && b == -1l)) {
                result.bits = i128_from_i64(op == 28 ? (a % b) : (a / b));
                handledDiv64 = true;
            }
        }
        if (!handledDiv64) {
            if (op >= 86) {
                if (ins.imm < -38) return vmInt(0);
                if (ins.imm > 38) { result.error = vmTruth(lhs); return result; }
                if (ins.imm > 0) left = i128_mul(left, vmPower(uint(ins.imm)), result.error);
                if (ins.imm < 0) right = i128_mul(right, vmPower(uint(-ins.imm)), result.error);
                if (result.error) return ins.imm < 0 ? vmInt(0) : result;
            }
            result.bits = op == 28 ? i128_mod(left, right, result.error) : i128_div(left, right, result.error);
        }
    }
    if ((op >= 21 && op <= 23) || (op >= 29 && op <= 31) || op >= 86) {
        uint defW = ins.type == 12 ? 38u : ins.type == 2 ? 9u : 18u;
        uint hiW = (op < 86) ? uint(ulong(ins.imm) >> 32u) : 0u;
        uint width = ins.aux ? uint(ins.aux) : ((hiW > 0u && hiW <= defW) ? hiW : defW);
        if (width <= 18u && result.bits.hi == (as_type<long>(result.bits.lo) >> 63)) {
            long v = as_type<long>(result.bits.lo);
            ulong mag = (v < 0l) ? (0ul - ulong(v)) : ulong(v);
            result.error |= (mag >= vmPow10U64(width));
        } else {
            result.error |= u128_cmp(i128_magnitude(result.bits), vmPower(width)) >= 0;
        }
    }
    return result;
}

template<uint Capacity, bool ExtTemporal>
inline VmValue vmExecute(device const VmColumn *cols, device const uchar *predicates, device atomic_uint *status,
                         constant VmParams &args, uint row) {
    if (args.mode == 2) return vmParse(vmLoad(cols,0,row,status),args);
    if (args.mode == 1) {
        VmValue needle = vmLoad(cols,0,row,status);
        uint count = cols[1].rows;
        bool unknown = args.options & 1, negate = args.options & 2;
        if (!needle.valid && (count || unknown)) return VmValue{};
        for (uint index = 0; index < count; ++index) {
            VmValue entry = vmLoad(cols,1,index,status);
            if (!entry.valid) unknown = true;
            else if (!vmCompare(needle,entry,args)) return vmInt(!negate);
        }
        return unknown ? VmValue{} : vmInt(negate);
    }
    VmValue regs[Capacity] = {};
    for (uint pc = 0; pc < args.count; ++pc) {
        VmInstruction ins = args.code[pc];
        uint op = ins.op;
        VmValue value = {};
        if (op == 1) value = vmLoad(cols,ins.first,row,status);
        else if (op == 2 || op == 32) {
            if (!(ins.flags & 1)) {
                value = vmInt(ins.imm);
                if (ins.type == 11) {
                    ushort2 lit = args.strings[ins.first];
                    value.bits = MetalI128{ulong(lit.x),long(lit.y)};
                } else if (ins.type == 12) value.bits.hi = as_type<long>(ins.extra);
                else if (ins.type == 7 || vmFloat(ins.type)) value.bits.hi = 0;
                value.type = ins.type;
            }
        } else if (op == 33) {
            uchar pred = predicates[ulong(ins.first) * args.rows + row];
            value = vmInt(pred == 1);
            value.valid = pred < 2;
        } else {
            bool binary = (op >= 3 && op <= 14) || op == 17 || (op >= 21 && op <= 31 && op != 24) ||
                          (op == 59 && ins.second != 255u) ||
                          (op >= 66 && op <= 75 && op != 73) || op == 82 ||
                          ((op == 83 || op == 84 || op == 85) && ins.second != 255u) || op >= 86;
            value = vmApply<ExtTemporal>(ins,regs[ins.first],binary ? regs[ins.second] : VmValue{},
                            op == 17 || op == 82 ? regs[ins.third] : VmValue{},args);
            if (value.valid && !value.error && value.type != ins.type) value = vmCast(value,ins.type,0,0);
            if (value.valid && !vmFits(value.bits,ins.type)) value.error = true;
            // Keep inherited errors, including CASE/COALESCE's selected
            // operand. Suppress only new failures past the diagnostic limit.
            uint limit = args.options >> 8u;
            if (value.error && limit && pc >= limit &&
                !regs[ins.first].error && !(binary && regs[ins.second].error) &&
                !((op == 17 || op == 82) && regs[ins.third].error)) value = VmValue{};
        }
        value.type = ins.type;
        regs[ins.dst] = value;
    }
    return regs[args.result];
}

inline void vmWriteBallot(VmValue value, bool inRange, device uchar *output, device uint *mask,
                          device atomic_uint *status, device uint *lengths, constant VmParams &args,
                          uint row, uint tid) {
    // Only the final selected error becomes a NULL in a SQL TRY.
    if ((args.options & 8u) && value.error) value = VmValue{};
    bool isErr = inRange && value.error;
    bool isNull = inRange && !value.valid;
    bool isValid = inRange && value.valid;
    uint ballot = uint(simd_vote::vote_t(simd_ballot(isValid)));
    uint laneFlags = (simd_any(isErr) ? 1u : 0u) | (simd_any(isNull) ? 2u : 0u);
    if ((tid & 31u) == 0u) {
        if ((args.options & 4u) && (row >> 5) < (((args.rows + 63u) >> 6) * 2u))
            mask[row >> 5] = ballot;
        if (laneFlags) atomic_fetch_or_explicit(status, laneFlags, memory_order_relaxed);
    }
    if (!inRange) return;
    if (!value.valid) value.bits = i128_from_i64(0);
    switch (args.output) {
        case 0: case 4: case 10: output[row] = uchar(value.bits.lo); break;
        case 1: case 5: reinterpret_cast<device ushort *>(output)[row] = ushort(value.bits.lo); break;
        case 2: case 6: case 8: reinterpret_cast<device uint *>(output)[row] = uint(value.bits.lo); break;
        case 3: case 7: case 9: reinterpret_cast<device ulong *>(output)[row] = value.bits.lo; break;
        case 11: lengths[row] = uint(value.bits.hi); reinterpret_cast<device MetalI128 *>(output)[row] = value.bits; break;
        case 12: reinterpret_cast<device MetalI128 *>(output)[row] = value.bits; break;
    }
}

inline bool vmFitsFast(long v, uint type) {
    if (type == 3 || type == 10) return true;
    uint shift = 64u - (8u << (type & 3u));
    if (type >= 4u) return ulong(v) <= (~0ul >> shift);
    return ((v << shift) >> shift) == v;
}

kernel void expr_vm8(device const VmColumn *cols [[buffer(0)]], device const uchar *predicates [[buffer(1)]],
                     device uchar *output [[buffer(2)]], device uint *mask [[buffer(3)]],
                     device atomic_uint *status [[buffer(4)]], device uint *lengths [[buffer(5)]],
                     constant VmParams &args [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint row = tid + args.base;
    bool inRange = row < args.rows;
    VmValue value = inRange ? vmExecute<8, false>(cols, predicates, status, args, row) : VmValue{};
    vmWriteBallot(value, inRange, output, mask, status, lengths, args, row, tid);
}
kernel void expr_vm(device const VmColumn *cols [[buffer(0)]], device const uchar *predicates [[buffer(1)]],
                    device uchar *output [[buffer(2)]], device uint *mask [[buffer(3)]],
                    device atomic_uint *status [[buffer(4)]], device uint *lengths [[buffer(5)]],
                    constant VmParams &args [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint row = tid + args.base;
    bool inRange = row < args.rows;
    VmValue value = inRange ? vmExecute<16, false>(cols, predicates, status, args, row) : VmValue{};
    vmWriteBallot(value, inRange, output, mask, status, lengths, args, row, tid);
}
kernel void expr_tile(device const VmColumn *cols [[buffer(0)]], device const uchar *predicates [[buffer(1)]],
                      device uchar *output [[buffer(2)]], device uint *mask [[buffer(3)]],
                      device atomic_uint *status [[buffer(4)]], device uint *lengths [[buffer(5)]],
                      constant VmParams &args [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint row = tid + args.base;
    bool inRange = row < args.rows;
    VmValue value = inRange ? vmExecute<64, false>(cols, predicates, status, args, row) : VmValue{};
    vmWriteBallot(value, inRange, output, mask, status, lengths, args, row, tid);
}
kernel void expr_vm_ext(device const VmColumn *cols [[buffer(0)]], device const uchar *predicates [[buffer(1)]],
                        device uchar *output [[buffer(2)]], device uint *mask [[buffer(3)]],
                        device atomic_uint *status [[buffer(4)]], device uint *lengths [[buffer(5)]],
                        constant VmParams &args [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint row = tid + args.base;
    bool inRange = row < args.rows;
    VmValue value = inRange ? vmExecute<64, true>(cols, predicates, status, args, row) : VmValue{};
    vmWriteBallot(value, inRange, output, mask, status, lengths, args, row, tid);
}
kernel void expr_copy(device const MetalI128 *slices [[buffer(0)]],
                      device const uint *offsets [[buffer(1)]], device uchar *output [[buffer(2)]],
                      device atomic_uint *status [[buffer(3)]], constant VmParams &args [[buffer(4)]],
                      uint row [[thread_position_in_grid]]) {
    MetalI128 slice = slices[row];
    ulong start = offsets[row];
    if (start + ulong(slice.hi) > offsets[args.rows]) {
        atomic_fetch_or_explicit(status,8u,memory_order_relaxed);
        return;
    }
    for (uint pos = 0; pos < uint(slice.hi); ++pos) output[start + pos] = vmByte(args,slice,pos);
}
