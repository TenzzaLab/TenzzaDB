struct WinArgs {
    uint count, func, frame, width, outputWidth, type, hasDefault, filterEnabled;
    long shift;
    ulong fallback;
    uint startKind, endKind, excludeKind, floatOffset, orderType, orderWidth, orderFlags, reserved;
    ulong startOffset, endOffset;
};

inline ulong win_read(device const uchar *data, uint row, uint width) {
    ulong bits = 0;
    for (uint byte = 0; byte < width; ++byte) bits |= ulong(data[ulong(row)*width+byte]) << (8*byte);
    return bits;
}

inline void win_write(device uchar *dst, uint row, uint width, ulong bits, ulong high) {
    for (uint byte = 0; byte < width; ++byte)
        dst[ulong(row)*width+byte] = uchar((byte < 8 ? bits : high) >> (8*(byte & 7)));
}

inline MetalI128 win_integer(ulong raw, uint type, uint width) {
    uint shift = 64 - 8 * width;
    return type < 4 ? i128_from_i64(as_type<long>(raw << shift) >> shift) : i128_from_u64(raw);
}

inline SoftF64 win_float(ulong raw, uint type) {
    return type == 9 ? SoftF64{raw} : f64_from_f32(as_type<float>(uint(raw)));
}

struct WinPosition {
    uint begin, stop, pos, peer, peerEnd;
};

inline bool win_excluded(uint index, uint kind, WinPosition part) {
    if (kind == 1) return index == part.pos;
    return kind >= 2 && index >= part.peer && index < part.peerEnd && (kind == 2 || index != part.pos);
}

inline uint win_bound(device const uint *ids, device const uchar *heads, device const uchar *keys,
                      device const ulong *keyValid, constant WinArgs &cfg, WinPosition part, bool upper) {
    uint kind = upper ? cfg.endKind : cfg.startKind;
    ulong distance = upper ? cfg.endOffset : cfg.startOffset;
    if (!kind) return part.begin;
    if (kind == 4) return part.stop;
    if (cfg.frame == 4) {
        long delta = long(min(distance, ulong(part.stop - part.begin)));
        long edge = long(part.pos) + (kind == 1 ? -delta : kind == 3 ? delta : 0L) + long(upper);
        return uint(clamp(edge, long(part.begin), long(part.stop)));
    }
    if (kind == 2 || !distance) return upper ? part.peerEnd : part.peer;
    if (cfg.frame == 6) {
        uint edge = part.peer;
        while (distance) {
            if (kind == 1) {
                if (edge == part.begin) return edge;
                --edge;
                while (edge > part.begin && !heads[edge]) --edge;
            } else {
                ++edge;
                while (edge < part.stop && !heads[edge]) ++edge;
                if (edge == part.stop) return edge;
            }
            --distance;
        }
        if (upper) {
            ++edge;
            while (edge < part.stop && !heads[edge]) ++edge;
        }
        return edge;
    }
    uint row = ids[part.pos];
    if (!js_valid(keyValid, row)) return upper ? part.peerEnd : part.peer;
    bool descending = (cfg.orderFlags & 1) != 0;
    bool subtract = (kind == 1) != descending;
    ulong base = win_read(keys, row, cfg.orderWidth);
    MetalI128 integral = i128_from_i64(0);
    SoftF64 realKey = {0};
    if (cfg.orderType >= 8) {
        SoftF64 value = win_float(base, cfg.orderType);
        SoftF64 delta = cfg.floatOffset ? SoftF64{distance} : f64_from_u64(distance);
        realKey = subtract ? f64_sub(value, delta) : f64_add(value, delta);
    } else {
        MetalI128 value = win_integer(base, cfg.orderType, cfg.orderWidth);
        MetalI128 delta = i128_from_u64(distance);
        integral = subtract ? i128_sub(value, delta) : i128_add(value, delta);
    }
    uint low = part.begin, high = part.stop;
    while (low < high) {
        uint mid = low + (high - low) / 2;
        uint source = ids[mid];
        int comparison = (cfg.orderFlags & 2) ? 1 : -1;
        if (js_valid(keyValid, source)) {
            ulong raw = win_read(keys, source, cfg.orderWidth);
            comparison = cfg.orderType >= 8 ? f64_cmp_total_order(win_float(raw, cfg.orderType), realKey) :
                         i128_cmp(win_integer(raw, cfg.orderType, cfg.orderWidth), integral);
            if (descending) comparison = -comparison;
        }
        if (comparison < 0 || (upper && !comparison)) low = mid + 1;
        else high = mid;
    }
    return low;
}

kernel void win_eval(device const uint *ids [[buffer(0)]], device const uchar *heads [[buffer(1)]],
                     device const uchar *data [[buffer(2)]], device const ulong *valid [[buffer(3)]],
                     device const ulong *filterBits [[buffer(4)]], device uchar *dst [[buffer(5)]],
                     device uchar *flags [[buffer(6)]], device const uchar *keys [[buffer(7)]],
                     device const ulong *keyValid [[buffer(8)]], constant WinArgs &cfg [[buffer(9)]],
                     uint begin [[thread_position_in_grid]]) {
    if (!(heads[begin] & 2)) return;
    uint stop = begin + 1;
    while (stop < cfg.count && !(heads[stop] & 2)) ++stop;
    uint dense = 0, peer = begin, peerEnd = begin, cursor = begin, seen = 0;
    MetalI128 total = i128_from_i64(0);
    SoftF64 sum = {0};
    ulong extreme = 0;
    uint previousLower = begin;
    uint func = cfg.func;
    for (uint pos = begin; pos < stop; ++pos) {
        if (pos == peerEnd) {
            peer = pos;
            ++dense;
            ++peerEnd;
            while (peerEnd < stop && !heads[peerEnd]) ++peerEnd;
        }
        WinPosition part = {begin, stop, pos, peer, peerEnd};
        uint row = ids[pos], lower = begin, limit = !cfg.frame ? stop : cfg.frame == 1 ? pos + 1 : peerEnd;
        if (cfg.frame >= 4 && func >= 5 && func <= 13) {
            lower = win_bound(ids, heads, keys, keyValid, cfg, part, false);
            limit = win_bound(ids, heads, keys, keyValid, cfg, part, true);
        }
        bool present = true;
        ulong bits = 0, high = 0;
        if (func <= 2) bits = func == 0 ? pos - begin + 1 : func == 1 ? peer - begin + 1 : dense;
        else if (func == 20 || func == 21) {
            uint numerator = (func == 20 ? peer : peerEnd) - begin;
            uint denominator = stop - begin - uint(func == 20);
            if (denominator) bits = f64_div(f64_from_u64(numerator), f64_from_u64(denominator)).bits;
        } else if (func == 12 || func == 13) {
            while (lower < limit && win_excluded(func == 12 ? lower : limit - 1, cfg.excludeKind, part)) {
                if (func == 12) ++lower;
                else --limit;
            }
            present = lower < limit;
            if (present) {
                uint source = ids[func == 12 ? lower : limit - 1];
                present = js_valid(valid, source);
                if (present) bits = win_read(data, source, cfg.width);
            }
        } else if (func == 3 || func == 4 || func == 14 || func == 15) {
            long target = long(pos) + ((func == 3 || func == 14) ? -cfg.shift : cfg.shift);
            if (target < long(begin) || target >= long(stop)) {
                present = cfg.hasDefault != 0;
                bits = cfg.fallback;
            } else {
                uint source = ids[target];
                present = func >= 14 || js_valid(valid, source);
                if (present) bits = func >= 14 ? source : win_read(data, source, cfg.width);
            }
        } else {
            if (cfg.excludeKind || previousLower != lower || cursor > limit) {
                previousLower = lower;
                cursor = lower;
                seen = 0;
                total = i128_from_i64(0);
                sum.bits = 0;
                extreme = 0;
            }
            while (cursor < limit) {
                if (win_excluded(cursor, cfg.excludeKind, part)) { ++cursor; continue; }
                uint source = ids[cursor++];
                if (cfg.filterEnabled && !js_valid(filterBits, source)) continue;
                if (func != 11 && !js_valid(valid, source)) continue;
                ++seen;
                if (func == 10 || func == 11) continue;
                ulong raw = win_read(data, source, cfg.width);
                if (func == 8 || func == 9) {
                    int comparison = cfg.type == 8 || cfg.type == 9 ?
                        f64_cmp_total_order(win_float(raw, cfg.type), win_float(extreme, cfg.type)) :
                        i128_cmp(win_integer(raw, cfg.type, cfg.width), win_integer(extreme, cfg.type, cfg.width));
                    if (seen == 1 || (func == 8 ? comparison < 0 : comparison > 0)) extreme = raw;
                    continue;
                }
                uint shift = 64 - 8 * cfg.width;
                long number = as_type<long>(raw << shift) >> shift;
                if (func == 5) total = i128_add(total, cfg.type < 4 ? i128_from_i64(number) : i128_from_u64(raw));
                else {
                    SoftF64 value = cfg.type == 9 ? SoftF64{raw} : cfg.type == 8 ? f64_from_f32(as_type<float>(uint(raw))) :
                                    cfg.type < 4 ? f64_from_i64(number) : f64_from_u64(raw);
                    sum = f64_add(sum, value);
                }
            }
            present = seen || func == 10 || func == 11;
            if (func == 5) { bits = total.lo; high = ulong(total.hi); }
            else if (func == 6 || func == 7) bits = func == 7 && seen ? f64_div(sum, f64_from_u64(seen)).bits : sum.bits;
            else if (func == 8 || func == 9) bits = extreme;
            else bits = seen;
        }
        flags[row] = present;
        win_write(dst, row, cfg.outputWidth, bits, high);
    }
}

kernel void win_valid(device const uchar *flags [[buffer(0)]], device ulong *valid [[buffer(1)]],
                      device atomic_uint *missing [[buffer(2)]], constant uint &count [[buffer(3)]],
                      uint word [[thread_position_in_grid]]) {
    ulong bits = 0;
    uint size = min(64u, count - word * 64);
    for (uint bit = 0; bit < size; ++bit) bits |= ulong(!flags || flags[word * 64 + bit]) << bit;
    if (valid) valid[word] = bits;
    if (bits != (~0ul >> (64 - size))) atomic_store_explicit(missing, 1u, memory_order_relaxed);
}

kernel void win_keep(device const long *ranks [[buffer(0)]], device uchar *keep [[buffer(1)]],
                     constant long &limit [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    keep[row] = ranks[row] <= limit;
}

kernel void win_compact(device const ulong *ranks [[buffer(0)]], device const uint *ids [[buffer(1)]],
                        device uchar *out [[buffer(2)]], constant uint &width [[buffer(3)]],
                        uint row [[thread_position_in_grid]]) {
    win_write(out, row, width, ranks[ids[row]], 0);
}
