struct SoftF64 { ulong bits; };

constant ulong sf64_sign = 1ul << 63;
constant ulong sf64_hidden = 1ul << 52;
constant ulong sf64_inf = 0x7ff0000000000000ul;
constant ulong sf64_nan = 0x7ff8000000000000ul;

inline ulong F64ToOrderedU64(ulong bits) {
    ulong magnitude = bits & ~sf64_sign;
    if (magnitude == 0) bits = 0;
    if (magnitude > sf64_inf) bits = sf64_nan;
    return (bits & sf64_sign) ? ~bits : bits ^ sf64_sign;
}

inline int f64_cmp_total_order(SoftF64 lhs, SoftF64 rhs) {
    ulong left = F64ToOrderedU64(lhs.bits);
    ulong right = F64ToOrderedU64(rhs.bits);
    return int(left > right) - int(left < right);
}

inline int sf64_msb(ulong value) {
    uint upper = uint(value >> 32);
    return upper ? 63 - int(clz(upper)) : 31 - int(clz(uint(value)));
}

inline ulong sf64_jam(ulong value, int count) {
    if (count == 0) return value;
    if (count >= 64) return ulong(value != 0);
    return (value >> count) | ulong((value << (64 - count)) != 0);
}

inline ulong sf64_round_even(ulong extended) {
    ulong retained = extended >> 3;
    ulong tail = extended & 7ul;
    return retained + ulong(tail > 4 || (tail == 4 && (retained & 1ul)));
}

struct Sf64Finite { ulong sig; int exponent; };

inline Sf64Finite sf64_unpack(ulong magnitude) {
    int biased = int(magnitude >> 52);
    ulong fraction = magnitude & (sf64_hidden - 1ul);
    if (biased) return Sf64Finite{fraction | sf64_hidden, biased - 1023};
    int shift = 52 - sf64_msb(fraction);
    return Sf64Finite{fraction << shift, -1022 - shift};
}

inline SoftF64 sf64_pack(ulong sign, int exponent, ulong extended) {
    if (exponent < -1022) {
        extended = sf64_jam(extended, -1022 - exponent);
        exponent = -1022;
    }
    if (exponent > 1023) return SoftF64{sign | sf64_inf};
    ulong base = ulong(exponent + 1022) << 52;
    return SoftF64{sign | (base + sf64_round_even(extended))};
}

inline SoftF64 f64_add(SoftF64 lhs, SoftF64 rhs) {
    ulong left = lhs.bits & ~sf64_sign;
    ulong right = rhs.bits & ~sf64_sign;
    bool opposite = ((lhs.bits ^ rhs.bits) & sf64_sign) != 0;
    if (left > sf64_inf || right > sf64_inf) return SoftF64{sf64_nan};
    if (left == sf64_inf && right == sf64_inf && opposite) return SoftF64{sf64_nan};
    SoftF64 larger = left >= right ? lhs : rhs;
    ulong large = left >= right ? left : right;
    ulong small = left >= right ? right : left;
    if (large == sf64_inf) return larger;
    if (left == right && opposite) return SoftF64{0ul};
    if (small == 0) return larger;
    Sf64Finite major = sf64_unpack(large);
    Sf64Finite minor = sf64_unpack(small);
    ulong high = major.sig << 3;
    ulong low = sf64_jam(minor.sig << 3, major.exponent - minor.exponent);
    ulong sig = opposite ? high - low : high + low;
    int shift = 55 - sf64_msb(sig);
    sig = shift < 0 ? sf64_jam(sig, -shift) : sig << shift;
    return sf64_pack(larger.bits & sf64_sign, major.exponent - shift, sig);
}

inline SoftF64 f64_sub(SoftF64 lhs, SoftF64 rhs) {
    return f64_add(lhs, SoftF64{rhs.bits ^ sf64_sign});
}

inline SoftF64 f64_mul(SoftF64 lhs, SoftF64 rhs) {
    ulong sign = (lhs.bits ^ rhs.bits) & sf64_sign;
    ulong left = lhs.bits & ~sf64_sign;
    ulong right = rhs.bits & ~sf64_sign;
    if (left > sf64_inf || right > sf64_inf) return SoftF64{sf64_nan};
    if (left == sf64_inf || right == sf64_inf)
        return SoftF64{left == 0 || right == 0 ? sf64_nan : sign | sf64_inf};
    if (left == 0 || right == 0) return SoftF64{sign};
    Sf64Finite first = sf64_unpack(left);
    Sf64Finite second = sf64_unpack(right);
    ulong low = first.sig * second.sig;
    ulong cross = (first.sig >> 32) * ulong(uint(second.sig)) +
                  (second.sig >> 32) * ulong(uint(first.sig));
    ulong high = (first.sig >> 32) * (second.sig >> 32) + (cross >> 32) +
                 ulong(low < (cross << 32));
    int carry = int(high >> 41);
    int shift = 49 + carry;
    ulong extended = (high << (64 - shift)) | sf64_jam(low, shift);
    return sf64_pack(sign, first.exponent + second.exponent + carry, extended);
}

inline SoftF64 f64_div(SoftF64 lhs, SoftF64 rhs) {
    ulong sign = (lhs.bits ^ rhs.bits) & sf64_sign;
    ulong left = lhs.bits & ~sf64_sign;
    ulong right = rhs.bits & ~sf64_sign;
    if (left > sf64_inf || right > sf64_inf ||
        (left == right && (left == 0 || left == sf64_inf))) return SoftF64{sf64_nan};
    if (left == sf64_inf || right == 0) return SoftF64{sign | sf64_inf};
    if (left == 0 || right == sf64_inf) return SoftF64{sign};
    Sf64Finite numerator = sf64_unpack(left);
    Sf64Finite denominator = sf64_unpack(right);
    int shift = int(numerator.sig < denominator.sig);
    ulong residual = (numerator.sig << shift) - denominator.sig;
    ulong quotient = 1ul;
    for (int bit = 0; bit < 54; ++bit) {
        residual <<= 1;
        bool take = residual >= denominator.sig;
        if (take) residual -= denominator.sig;
        quotient = (quotient << 1) | ulong(take);
    }
    return sf64_pack(sign, numerator.exponent - denominator.exponent - shift,
                     (quotient << 1) | ulong(residual != 0));
}

inline SoftF64 f64_from_u64(ulong magnitude) {
    if (!magnitude) return SoftF64{0ul};
    int exponent = sf64_msb(magnitude);
    ulong sig = exponent > 55 ? sf64_jam(magnitude, exponent - 55) : magnitude << (55 - exponent);
    return sf64_pack(0ul, exponent, sig);
}

inline SoftF64 f64_from_i64(long value) {
    ulong bits = as_type<ulong>(value);
    if (value >= 0) return f64_from_u64(bits);
    return SoftF64{sf64_sign | f64_from_u64(0ul - bits).bits};
}

inline long f64_to_i64(SoftF64 value, thread bool& overflow) {
    ulong magnitude = value.bits & ~sf64_sign;
    bool negative = (value.bits & sf64_sign) != 0;
    overflow = magnitude > 0x43e0000000000000ul || (!negative && magnitude == 0x43e0000000000000ul);
    if (overflow || magnitude < 0x3fe0000000000000ul) return 0;
    Sf64Finite finiteValue = sf64_unpack(magnitude);
    int shift = finiteValue.exponent - 52;
    ulong rounded = shift >= 0 ? finiteValue.sig << shift :
                    sf64_round_even(sf64_jam(finiteValue.sig << 3, -shift));
    return as_type<long>(negative ? 0ul - rounded : rounded);
}

inline long f64_to_i64(SoftF64 value) {
    bool overflow;
    return f64_to_i64(value, overflow);
}

inline SoftF64 f64_from_f32(float value) {
    uint bits = as_type<uint>(value);
    ulong sign = ulong(bits >> 31) << 63;
    int biased = int((bits >> 23) & 255u);
    ulong fraction = bits & 0x7fffffu;
    if (biased == 255) return SoftF64{fraction ? sf64_nan : sign | sf64_inf};
    if (biased) return SoftF64{sign | (ulong(biased + 896) << 52) | (fraction << 29)};
    if (!fraction) return SoftF64{sign};
    int top = sf64_msb(fraction);
    return sf64_pack(sign, top - 149, fraction << (55 - top));
}

inline float f64_to_f32(SoftF64 value) {
    uint sign = uint(value.bits >> 32) & 0x80000000u;
    ulong magnitude = value.bits & ~sf64_sign;
    if (magnitude > sf64_inf) return as_type<float>(0x7fc00000u);
    if (magnitude == 0) return as_type<float>(sign);
    if (magnitude >= (1151ul << 52)) return as_type<float>(sign | 0x7f800000u);
    Sf64Finite finiteValue = sf64_unpack(magnitude);
    int exponent = max(-126, finiteValue.exponent);
    ulong extended = sf64_jam(finiteValue.sig, 26 + exponent - finiteValue.exponent);
    uint base = uint(exponent + 126) << 23;
    return as_type<float>(sign | (base + uint(sf64_round_even(extended))));
}
