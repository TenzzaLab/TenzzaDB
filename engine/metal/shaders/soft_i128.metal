struct MetalI128 { ulong lo; long hi; };
typedef MetalI128 SoftI128;

inline MetalI128 u128_words(ulong low, ulong high) {
    return MetalI128{low, as_type<long>(high)};
}

inline MetalI128 i128_from_i64(long value) {
    return MetalI128{as_type<ulong>(value), value < 0 ? -1l : 0l};
}

inline MetalI128 i128_from_u64(ulong value) {
    return MetalI128{value, 0l};
}

inline int i128_cmp(MetalI128 lhs, MetalI128 rhs) {
    if (lhs.hi != rhs.hi) return lhs.hi < rhs.hi ? -1 : 1;
    return int(lhs.lo > rhs.lo) - int(lhs.lo < rhs.lo);
}

inline int u128_cmp(MetalI128 lhs, MetalI128 rhs) {
    if (lhs.hi != rhs.hi) return ulong(lhs.hi) < ulong(rhs.hi) ? -1 : 1;
    return int(lhs.lo > rhs.lo) - int(lhs.lo < rhs.lo);
}

inline MetalI128 i128_neg(MetalI128 value) {
    return u128_words(0ul - value.lo, ~ulong(value.hi) + ulong(value.lo == 0));
}

inline MetalI128 i128_magnitude(MetalI128 value) {
    return value.hi < 0 ? i128_neg(value) : value;
}

inline MetalI128 i128_add(MetalI128 lhs, MetalI128 rhs) {
    ulong low = lhs.lo + rhs.lo;
    return u128_words(low, ulong(lhs.hi) + ulong(rhs.hi) + ulong(low < lhs.lo));
}

inline MetalI128 i128_sub(MetalI128 lhs, MetalI128 rhs) {
    return u128_words(lhs.lo - rhs.lo, ulong(lhs.hi) - ulong(rhs.hi) - ulong(lhs.lo < rhs.lo));
}

inline MetalI128 u128_add(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    MetalI128 result = i128_add(lhs, rhs);
    overflow = u128_cmp(result, lhs) < 0;
    return result;
}

inline MetalI128 u128_sub(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    overflow = u128_cmp(lhs, rhs) < 0;
    return i128_sub(lhs, rhs);
}

inline MetalI128 i128_add(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    MetalI128 result = i128_add(lhs, rhs);
    overflow = (lhs.hi < 0) == (rhs.hi < 0) && (lhs.hi < 0) != (result.hi < 0);
    return result;
}

inline MetalI128 i128_sub(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    MetalI128 result = i128_sub(lhs, rhs);
    overflow = (lhs.hi < 0) != (rhs.hi < 0) && (lhs.hi < 0) != (result.hi < 0);
    return result;
}

inline ulong u128_product_high(ulong lhs, ulong rhs) {
    return mulhi(lhs, rhs);
}

inline MetalI128 u128_mul(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    ulong high = mulhi(lhs.lo, rhs.lo);
    ulong left = ulong(lhs.hi);
    ulong right = ulong(rhs.hi);
    overflow = (left && right) || (left && mulhi(left, rhs.lo) != 0) ||
               (right && mulhi(right, lhs.lo) != 0);
    ulong middle = high + left * rhs.lo;
    ulong upper = middle + right * lhs.lo;
    overflow = overflow || middle < high || upper < middle;
    return u128_words(lhs.lo * rhs.lo, upper);
}

inline MetalI128 i128_mul(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    if (lhs.hi == (as_type<long>(lhs.lo) >> 63) && rhs.hi == (as_type<long>(rhs.lo) >> 63)) {
        long a = as_type<long>(lhs.lo), b = as_type<long>(rhs.lo);
        overflow = false;
        return MetalI128{ulong(a) * ulong(b), mulhi(a, b)};
    }
    bool negative = (lhs.hi < 0) != (rhs.hi < 0);
    MetalI128 product = u128_mul(i128_magnitude(lhs), i128_magnitude(rhs), overflow);
    MetalI128 bound = u128_words(0ul, 1ul << 63);
    int comparison = u128_cmp(product, bound);
    overflow = overflow || comparison > 0 || (comparison == 0 && !negative);
    return negative ? i128_neg(product) : product;
}

inline MetalI128 i128_mul(MetalI128 lhs, MetalI128 rhs) {
    bool overflow;
    return i128_mul(lhs, rhs, overflow);
}

inline MetalI128 u128_divmod(MetalI128 numerator, MetalI128 denominator,
                             thread MetalI128& residual, thread bool& overflow) {
    MetalI128 quotient = i128_from_u64(0ul);
    residual = quotient;
    overflow = denominator.hi == 0 && denominator.lo == 0;
    if (overflow) return quotient;
    for (int bit = 127; bit >= 0; --bit) {
        ulong word = bit >= 64 ? ulong(numerator.hi) : numerator.lo;
        ulong incoming = (word >> (bit & 63)) & 1ul;
        residual = u128_words((residual.lo << 1) | incoming,
                              (ulong(residual.hi) << 1) | (residual.lo >> 63));
        bool take = u128_cmp(residual, denominator) >= 0;
        if (take) residual = i128_sub(residual, denominator);
        quotient = u128_words((quotient.lo << 1) | ulong(take),
                              (ulong(quotient.hi) << 1) | (quotient.lo >> 63));
    }
    return quotient;
}

inline MetalI128 i128_div(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    if (lhs.hi == (as_type<long>(lhs.lo) >> 63) && rhs.hi == (as_type<long>(rhs.lo) >> 63)) {
        long a = as_type<long>(lhs.lo), b = as_type<long>(rhs.lo);
        if (b == 0l) { overflow = true; return MetalI128{0ul, 0l}; }
        overflow = false;
        if (a == (-9223372036854775807l - 1l) && b == -1l) return MetalI128{1ul << 63, 0l};
        return i128_from_i64(a / b);
    }
    MetalI128 residual;
    MetalI128 quotient = u128_divmod(i128_magnitude(lhs), i128_magnitude(rhs), residual, overflow);
    bool negative = (lhs.hi < 0) != (rhs.hi < 0);
    overflow = overflow || (!negative && quotient.hi < 0);
    return negative ? i128_neg(quotient) : quotient;
}

inline MetalI128 i128_mod(MetalI128 lhs, MetalI128 rhs, thread bool& overflow) {
    if (lhs.hi == (as_type<long>(lhs.lo) >> 63) && rhs.hi == (as_type<long>(rhs.lo) >> 63)) {
        long a = as_type<long>(lhs.lo), b = as_type<long>(rhs.lo);
        if (b == 0l) { overflow = true; return MetalI128{0ul, 0l}; }
        overflow = false;
        if (a == (-9223372036854775807l - 1l) && b == -1l) return MetalI128{0ul, 0l};
        return i128_from_i64(a % b);
    }
    MetalI128 residual;
    u128_divmod(i128_magnitude(lhs), i128_magnitude(rhs), residual, overflow);
    return lhs.hi < 0 ? i128_neg(residual) : residual;
}

inline MetalI128 i128_div(MetalI128 lhs, MetalI128 rhs) {
    bool overflow;
    return i128_div(lhs, rhs, overflow);
}

inline MetalI128 i128_mod(MetalI128 lhs, MetalI128 rhs) {
    bool overflow;
    return i128_mod(lhs, rhs, overflow);
}

inline void i128_report_overflow(bool overflow, device atomic_uint* flags, uint mask = 1u) {
    if (overflow && flags != nullptr) atomic_fetch_or_explicit(flags, mask, memory_order_relaxed);
}
