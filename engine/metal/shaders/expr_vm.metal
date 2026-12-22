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
inline bool vmTruth(VmValue value) {
    if (vmFloat(value.type)) return (vmDouble(value).bits << 1) != 0;
    return value.bits.lo || value.bits.hi;
}
inline MetalI128 vmPower(uint digits) {
    MetalI128 result = i128_from_i64(1);
    for (uint index = 0; index < digits; ++index) result = i128_mul(result, i128_from_i64(10));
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
        else value.bits = i128_from_i64(f64_to_i64(number, failed));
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
    value.error |= failed || !vmFits(value.bits, type) ||
                   (width && u128_cmp(i128_magnitude(value.bits), vmPower(width)) >= 0);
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
inline VmValue vmParse(VmValue src, constant VmParams &args) {
    if (!src.valid) return VmValue{};
    uint length = uint(src.bits.hi);
    if (!length) return VmValue{};
    device const uchar *str = reinterpret_cast<device const uchar *>(src.bits.lo);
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
    if (args.target == 11 || args.target == 12) {
        if (length < 10 || str[4] != '-' || str[7] != '-') return VmValue{};
        int year = vmDigits(str, 4), month = vmDigits(str + 5, 2), day = vmDigits(str + 8, 2);
        long days = vmDays(year, month, day);
        VmDate civil = vmCivil(days);
        if (year < 0 || civil.x != year || civil.y != month || civil.z != day) return VmValue{};
        if (args.target == 11) return length == 10 ? vmInt(days) : VmValue{};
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
    int delta = args.target == 13 ? int(args.scale) : 0;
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
    result = vmCast(result, args.output, delta, args.target == 13 ? args.width : 0u);
    return result.error ? VmValue{} : result;
}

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
        VmValue result = vmCast(lhs, ins.type, int(uchar(spec >> 40)) - int(uchar(spec >> 24)), uchar(spec >> 32));
        return op == 76 && result.error ? VmValue{} : result;
    }
    if ((op >= 18 && op <= 20) || (op >= 39 && op <= 55) || op == 81) return vmTime(op,lhs,ins.type);
    if (op == 82) {
        if (!rhs.valid || !third.valid) return VmValue{};
        VmDate date{long(lhs.bits.lo), long(rhs.bits.lo), long(third.bits.lo)};
        VmValue result = vmInt(vmDays(date.x,date.y,date.z));
        VmDate civil = vmCivil(long(result.bits.lo));
        result.error = civil.x != date.x || civil.y != date.y || civil.z != date.z;
        return result;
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
    if (op >= 56 && op <= 59) {
        if (!vmFloat(lhs.type)) return lhs;
        SoftF64 number = vmDouble(lhs);
        int exponent = int((number.bits >> 52) & 2047) - 1023;
        if (exponent >= 52 || !vmTruth(lhs)) return lhs;
        bool negative = (number.bits >> 63) != 0;
        ulong unit = 1ul << uint(52 - max(exponent,0));
        bool increment = (op == 56 && negative) || (op == 57 && !negative);
        if (exponent < 0) {
            number.bits &= 1ul << 63;
            if (increment || (op == 59 && exponent == -1)) number.bits |= 0x3ff0000000000000ul;
        } else {
            ulong fraction = number.bits & (unit - 1);
            number.bits -= fraction;
            if ((increment && fraction) || (op == 59 && fraction >= unit / 2)) number.bits += unit;
        }
        return vmReal(number);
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
    if (op == 3 || op == 21 || op == 29) result.bits = i128_add(left,right,result.error);
    else if (op == 4 || op == 22 || op == 30) result.bits = i128_sub(left,right,result.error);
    else if (op == 5 || op == 23 || op == 31) result.bits = i128_mul(left,right,result.error);
    else {
        if (!vmTruth(rhs)) return VmValue{};
        if (op >= 86) {
            if (ins.imm < -38) return vmInt(0);
            if (ins.imm > 38) { result.error = vmTruth(lhs); return result; }
            if (ins.imm > 0) left = i128_mul(left,vmPower(uint(ins.imm)),result.error);
            if (ins.imm < 0) right = i128_mul(right,vmPower(uint(-ins.imm)),result.error);
            if (result.error) return ins.imm < 0 ? vmInt(0) : result;
        }
        result.bits = op == 28 ? i128_mod(left,right,result.error) : i128_div(left,right,result.error);
    }
    if ((op >= 21 && op <= 23) || (op >= 29 && op <= 31) || op >= 86) {
        uint width = ins.aux ? uint(ins.aux) : ins.type == 12 ? 38u : ins.type == 2 ? 9u : 18u;
        result.error |= u128_cmp(i128_magnitude(result.bits), vmPower(width)) >= 0;
    }
    return result;
}

template<uint Capacity>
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
                          (op >= 66 && op <= 75 && op != 73) || op == 82 || op >= 86;
            value = vmApply(ins,regs[ins.first],binary ? regs[ins.second] : VmValue{},
                            op == 17 || op == 82 ? regs[ins.third] : VmValue{},args);
            if (value.valid && !value.error && value.type != ins.type) value = vmCast(value,ins.type,0,0);
            if (value.valid && !vmFits(value.bits,ins.type)) value.error = true;
        }
        value.type = ins.type;
        regs[ins.dst] = value;
    }
    return regs[args.result];
}

inline void vmWriteBallot(VmValue value, bool inRange, device uchar *output, device uint *mask,
                          device atomic_uint *status, device uint *lengths, constant VmParams &args,
                          uint row, uint tid) {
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

kernel void expr_vm(device const VmColumn *cols [[buffer(0)]], device const uchar *predicates [[buffer(1)]],
                    device uchar *output [[buffer(2)]], device uint *mask [[buffer(3)]],
                    device atomic_uint *status [[buffer(4)]], device uint *lengths [[buffer(5)]],
                    constant VmParams &args [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint row = tid + args.base;
    bool inRange = row < args.rows;
    VmValue value = inRange ? vmExecute<16>(cols, predicates, status, args, row) : VmValue{};
    vmWriteBallot(value, inRange, output, mask, status, lengths, args, row, tid);
}
kernel void expr_tile(device const VmColumn *cols [[buffer(0)]], device const uchar *predicates [[buffer(1)]],
                      device uchar *output [[buffer(2)]], device uint *mask [[buffer(3)]],
                      device atomic_uint *status [[buffer(4)]], device uint *lengths [[buffer(5)]],
                      constant VmParams &args [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    uint row = tid + args.base;
    bool inRange = row < args.rows;
    VmValue value = inRange ? vmExecute<64>(cols, predicates, status, args, row) : VmValue{};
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
