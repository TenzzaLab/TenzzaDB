struct StrArgs {
    long start, count;
    uint op, width, segments, flags, base, bytes;
    uint offsets[16], lengths[16];
};

// A regex may be evaluating bytes sliced by an earlier byte capture.
// Pass invalid input through one byte at a time without matching a rune.
inline uint strDecodeImpl(device const uchar *text, uint size, thread uint &pos, bool strictRune) {
    const uint invalid = strictRune ? ~0u : 0xfffdu;
    const uint begin = pos;
    uint lead = text[pos++];
    if (lead < 128) return lead;
    uint extra = lead < 224 ? 1 : lead < 240 ? 2 : 3;
    if (lead < 194 || lead > 244 || extra > size - pos) return invalid;
    uint code = lead & (63u >> extra);
    for (uint step = 0; step < extra; ++step) {
        uint next = text[pos];
        if ((next & 192) != 128) {
            if (strictRune) pos = begin + 1u;
            return invalid;
        }
        code = (code << 6) | (next & 63);
        ++pos;
    }
    if (strictRune && ((extra == 2 && code < 0x800u) || (extra == 3 && code < 0x10000u) ||
                  (code >= 0xd800u && code <= 0xdfffu) || code > 0x10ffffu)) {
        pos = begin + 1u;
        return invalid;
    }
    return code > 0x10ffffu ? invalid : code;
}

inline uint strDecode(device const uchar *text, uint size, thread uint &pos) {
    return strDecodeImpl(text, size, pos, false);
}

inline uint strEncode(device uchar *dst, uint code) {
    uint width = code < 128 ? 1 : code < 2048 ? 2 : code < 65536 ? 3 : 4;
    if (dst) {
        for (uint index = width - 1; index; --index) {
            dst[index] = uchar(128 | (code & 63));
            code >>= 6;
        }
        dst[0] = uchar(code | (width == 1 ? 0 : width == 2 ? 192 : width == 3 ? 224 : 240));
    }
    return width;
}

inline uint strFold(uint value) {
    return value >= 65 && value <= 90 ? value + 32 : value;
}

inline int strCompare(device const uchar *text, uint size, device const uchar *pat,
                      uint length, device const uchar *wild, bool fold) {
    for (uint pos = 0; pos < min(size, length); ++pos) {
        if (wild && wild[pos]) continue;
        uint lhs = fold ? strFold(text[pos]) : text[pos];
        uint rhs = fold ? strFold(pat[pos]) : pat[pos];
        if (lhs != rhs) return lhs < rhs ? -1 : 1;
    }
    return int(size > length) - int(size < length);
}

inline uint strAdvanceUtf8Cp(device const uchar *text, uint size, uint pos) {
    ++pos;
    while (pos < size && (text[pos] & 0xC0u) == 0x80u) ++pos;
    return pos;
}

inline bool strMatchSegUtf8At(device const uchar *text, uint size, uint pos,
                              device const uchar *pat, device const uchar *wild,
                              uint segOff, uint segLen, bool fold, thread uint &endOut) {
    uint cur = pos;
    for (uint j = 0u; j < segLen; ++j) {
        if (cur >= size) return false;
        if (wild && wild[segOff + j]) {
            cur = strAdvanceUtf8Cp(text, size, cur);
        } else {
            uint lhs = fold ? strFold(text[cur]) : text[cur];
            uint rhs = fold ? strFold(pat[segOff + j]) : pat[segOff + j];
            if (lhs != rhs) return false;
            ++cur;
        }
    }
    endOut = cur;
    return true;
}

inline bool strFindEarliestSegUtf8(device const uchar *text, uint size, thread uint &pos,
                                   device const uchar *pat, device const uchar *wild,
                                   uint segOff, uint segLen, bool fold) {
    if (segLen == 0u) return true;
    if (pos > size || size - pos < segLen) return false;
    bool leadWc = (wild != nullptr && wild[segOff] != 0u);
    uint leadLit = leadWc ? 0u : (fold ? strFold(pat[segOff]) : pat[segOff]);
    for (uint p = pos; p + segLen <= size; ++p) {
        if (leadWc) {
            if (p > 0u && (text[p] & 0xC0u) == 0x80u) continue;
        } else if ((fold ? strFold(text[p]) : text[p]) != leadLit) {
            continue;
        }
        uint endPos = 0u;
        if (strMatchSegUtf8At(text, size, p, pat, wild, segOff, segLen, fold, endPos)) {
            pos = endPos;
            return true;
        }
    }
    return false;
}

inline bool strMatchAnchoredEndSegUtf8(device const uchar *text, uint size, uint minPos,
                                       device const uchar *pat, device const uchar *wild,
                                       uint segOff, uint segLen, bool fold) {
    if (segLen == 0u) return true;
    if (minPos > size || size - minPos < segLen) return false;
    bool leadWc = (wild != nullptr && wild[segOff] != 0u);
    uint leadLit = leadWc ? 0u : (fold ? strFold(pat[segOff]) : pat[segOff]);
    for (uint p = minPos; p + segLen <= size; ++p) {
        if (leadWc) {
            if (p > 0u && (text[p] & 0xC0u) == 0x80u) continue;
        } else if ((fold ? strFold(text[p]) : text[p]) != leadLit) {
            continue;
        }
        uint endPos = 0u;
        if (strMatchSegUtf8At(text, size, p, pat, wild, segOff, segLen, fold, endPos) &&
            endPos == size) {
            return true;
        }
    }
    return false;
}

inline bool strPredicate(device const uchar *text, uint size, device const uchar *pat,
                         device const uchar *wild, constant StrArgs &args) {
    bool fold = (args.flags & 4) != 0;
    if (args.op <= 5) {
        int cmp = strCompare(text, size, pat + args.offsets[0], args.lengths[0], nullptr, fold);
        switch (args.op) {
            case 0: return cmp == 0;
            case 1: return cmp != 0;
            case 2: return cmp < 0;
            case 3: return cmp <= 0;
            case 4: return cmp > 0;
            default: return cmp >= 0;
        }
    }
    if (!args.segments) return (args.flags & 3) != 3 || !size;
    if (wild) {
        uint pos = 0u;
        for (uint part = 0u; part < args.segments; ++part) {
            uint length = args.lengths[part], offset = args.offsets[part];
            bool first = (part == 0u) && ((args.flags & 1u) != 0u);
            bool last = (part + 1u == args.segments) && ((args.flags & 2u) != 0u);
            if (first && last) {
                uint endPos = 0u;
                if (!strMatchSegUtf8At(text, size, 0u, pat, wild, offset, length, fold, endPos) ||
                    endPos != size) {
                    return false;
                }
                pos = endPos;
            } else if (first) {
                uint endPos = 0u;
                if (!strMatchSegUtf8At(text, size, 0u, pat, wild, offset, length, fold, endPos)) {
                    return false;
                }
                pos = endPos;
            } else if (last) {
                if (!strMatchAnchoredEndSegUtf8(text, size, pos, pat, wild, offset, length, fold)) {
                    return false;
                }
                pos = size;
            } else {
                if (!strFindEarliestSegUtf8(text, size, pos, pat, wild, offset, length, fold)) {
                    return false;
                }
            }
        }
        return true;
    }
    if (args.segments == 1 && !wild && !fold && (args.flags & 3) == 1) {
        uint length = args.lengths[0];
        if (size < length) return false;
        device const uchar *p = pat + args.offsets[0];
        for (uint i = 0; i < length; ++i) if (text[i] != p[i]) return false;
        return true;
    }
    uint pos = 0;
    for (uint part = 0; part < args.segments; ++part) {
        uint length = args.lengths[part], offset = args.offsets[part];
        if (length > size - pos) return false;
        bool first = !part && (args.flags & 1);
        bool last = part + 1 == args.segments && (args.flags & 2);
        if (last) pos = size - length;
        if (first && pos) return false;
        if (first || last) {
            if (strCompare(text + pos, length, pat + offset, length,
                           wild ? wild + offset : nullptr, fold)) return false;
        } else if (!wild && length > 0u) {
            device const uchar *p = pat + offset;
            uchar f0 = fold ? strFold(p[0]) : p[0];
            uchar fl = fold ? strFold(p[length - 1u]) : p[length - 1u];
            uint limit = size - length;
            bool found = false;
            while (pos <= limit) {
                uchar c0 = fold ? strFold(text[pos]) : text[pos];
                if (c0 == f0) {
                    if (length == 1u) { found = true; break; }
                    uchar cl = fold ? strFold(text[pos + length - 1u]) : text[pos + length - 1u];
                    if (cl == fl && (length <= 2u || !strCompare(text + pos + 1u, length - 2u, p + 1u, length - 2u, nullptr, fold))) {
                        found = true;
                        break;
                    }
                }
                ++pos;
            }
            if (!found) return false;
        } else {
            while (strCompare(text + pos, length, pat + offset, length,
                              wild ? wild + offset : nullptr, fold)) {
                if (pos == size - length) return false;
                ++pos;
            }
        }
        pos += length;
    }
    return true;
}

inline uint strCount(device const uchar *text, uint size) {
    uint pos = 0u;
    uint count = 0u;
    ulong addr = ulong(text);
    while (pos < size && ((addr + pos) & 7ul) != 0ul) {
        count += uint((text[pos] & 0xC0u) != 0x80u);
        ++pos;
    }
    while (pos + 8u <= size) {
        ulong w = *((device const ulong *)(text + pos));
        if ((w & 0x8080808080808080ul) == 0ul) {
            count += 8u;
        } else {
            ulong cont = (w & ~((w << 1u) & 0x8080808080808080ul)) & 0x8080808080808080ul;
            count += 8u - uint(popcount(cont));
        }
        pos += 8u;
    }
    while (pos < size) {
        count += uint((text[pos] & 0xC0u) != 0x80u);
        ++pos;
    }
    return count;
}

inline uint strAdvanceUtf8Fast(device const uchar *text, uint size, uint pos, uint chars) {
    uint rem = chars;
    while (rem > 0u && pos < size) {
        uchar lead = text[pos];
        if (lead < 128u) {
            ++pos;
            --rem;
        } else {
            strDecode(text, size, pos);
            --rem;
        }
    }
    return pos;
}

inline uint strSlice(device const uchar *text, uint size, constant StrArgs &args, device uchar *dst) {
    bool utf = (args.flags & 16) != 0;
    // Fast path for SUBSTR(s, start >= 1, count >= 0) or LEFT(s, count >= 0): ZERO full-string strCount!
    if ((args.op == 12 && args.start >= 1L && args.count >= 0L) ||
        (args.op == 29 && args.count >= 0L)) {
        uint skip = (args.op == 29) ? 0u : uint(min(args.start - 1L, long(size)));
        uint take = uint(min(args.count, long(size)));
        uint left = 0u, right = 0u;
        if (!utf) {
            left = min(skip, size);
            right = min(left + take, size);
        } else {
            left = (skip == 0u) ? 0u : strAdvanceUtf8Fast(text, size, 0u, skip);
            right = strAdvanceUtf8Fast(text, size, left, take);
        }
        if (dst) for (uint pos = left; pos < right; ++pos) dst[pos - left] = text[pos];
        return right - left;
    }
    long total = utf ? strCount(text, size) : size;
    long begin = args.start < 0 ? total + args.start : args.start - 1;
    long end = args.count < 0 || begin >= total - args.count ? total : begin + args.count;
    if (args.op != 12) {
        long length = clamp(args.count < 0 ? total + args.count : args.count, 0L, total);
        begin = args.op == 29 ? 0 : total - length;
        end = begin + length;
    }
    begin = clamp(begin, 0L, total);
    end = clamp(end, begin, total);
    uint left = 0, right = 0;
    if (utf) {
        left = strAdvanceUtf8Fast(text, size, 0u, uint(begin));
        right = strAdvanceUtf8Fast(text, size, left, uint(end - begin));
    } else {
        left = uint(begin);
        right = uint(end);
    }
    if (dst) for (uint pos = left; pos < right; ++pos) dst[pos - left] = text[pos];
    return right - left;
}

inline void strAppend(device uchar *dst, thread ulong &written, device const uchar *text,
                      uint begin, uint end) {
    if (begin >= end) return;
    if (dst) for (uint pos = begin; pos < end; ++pos) dst[written + (pos - begin)] = text[pos];
    written += end - begin;
}

kernel void str_integer(device const uchar *data [[buffer(0)]], device const ulong *valid [[buffer(1)]],
                        device uchar *output [[buffer(2)]], device ulong *sizes [[buffer(3)]],
                        device const ulong *starts [[buffer(4)]], constant uint &type [[buffer(5)]],
                        uint row [[thread_position_in_grid]]) {
    if (valid && !((valid[row >> 6] >> (row & 63)) & 1ul)) {
        if (sizes) sizes[row] = 0;
        return;
    }
    if (type == 10) {
        bool truth = data[row] != 0;
        if (sizes) sizes[row] = truth ? 4 : 5;
        else {
            device uchar *dst = output + starts[row];
            dst[0] = truth ? 't' : 'f';
            dst[1] = truth ? 'r' : 'a';
            dst[2] = truth ? 'u' : 'l';
            dst[3] = truth ? 'e' : 's';
            if (!truth) dst[4] = 'e';
        }
        return;
    }
    uint width = 1u << (type & 3);
    ulong value = 0;
    for (uint pos = 0; pos < width; ++pos) value |= ulong(data[ulong(row) * width + pos]) << (pos * 8);
    bool negative = type < 4 && (value >> (width * 8 - 1));
    if (negative) value = (0ul - value) & (~0ul >> (64 - width * 8));
    uchar digits[20];
    uint count = 0;
    do {
        digits[count++] = uchar('0' + value % 10ul);
        value /= 10ul;
    } while (value);
    if (sizes) sizes[row] = count + uint(negative);
    else {
        device uchar *dst = output + starts[row];
        if (negative) *dst++ = '-';
        while (count) *dst++ = digits[--count];
    }
}

struct StrCombineArgs { uint mode, index, length, scalar, scalarCond; };

kernel void str_combine(device const uchar *data [[buffer(0)]], device const uint *offs [[buffer(1)]],
                        device const uint *lens [[buffer(2)]], device const ulong *valid [[buffer(3)]],
                        device const uchar *cond [[buffer(4)]], device const ulong *condValid [[buffer(5)]],
                        device const uchar *sep [[buffer(6)]], device uchar *seen [[buffer(7)]],
                        device uchar *live [[buffer(8)]], device ulong *cursor [[buffer(9)]],
                        device uchar *out [[buffer(10)]], device const ulong *starts [[buffer(11)]],
                        constant StrCombineArgs &args [[buffer(12)]], uint row [[thread_position_in_grid]]) {
    if (!args.index) {
        cursor[row] = 0;
        seen[row] = 0;
        if (!starts) live[row] = args.mode < 3;
    }
    if ((starts || args.mode != 4) && !live[row]) return;
    uint source = args.scalar ? 0 : row;
    bool present = !valid || ((valid[source >> 6] >> (source & 63)) & 1ul);
    if (args.mode == 4) {
        uint test = args.scalarCond ? 0 : row;
        if (seen[row] || (cond && ((condValid && !((condValid[test >> 6] >> (test & 63)) & 1ul)) || !cond[test]))) return;
        seen[row] = 1;
        live[row] = present;
    }
    if (!present) {
        if (args.mode == 1) {
            live[row] = 0;
            cursor[row] = 0;
        }
        return;
    }
    device uchar *dst = starts ? out + starts[row] : nullptr;
    ulong written = cursor[row];
    if (seen[row] && args.mode == 2) strAppend(dst, written, sep, 0, args.length);
    uint begin = offs[source];
    strAppend(dst, written, data, begin, lens ? begin + lens[source] : offs[source + 1]);
    cursor[row] = written;
    seen[row] = 1;
}

inline uint strNextDelimiter(device const uchar *text, uint size, uint pos,
                             device const uchar *needle, uint length) {
    while (length <= size - pos) {
        if (!strCompare(text + pos, length, needle, length, nullptr, false)) return pos;
        ++pos;
    }
    return size;
}

inline ulong strReplace(device const uchar *text, uint size, device const uchar *needle,
                       device const uchar *value, constant StrArgs &args, device uchar *dst) {
    uint length = args.lengths[0], mode = args.flags;
    uint pos = 0;
    ulong written = 0;
    if (mode == 1) {
        long target = args.start;
        if (!length) {
            if (target < 0) target += long(strCount(text, size)) + 1;
            if (target <= 0) return 0;
            while (pos < size && --target) strDecode(text, size, pos);
            uint begin = pos;
            if (pos < size) strDecode(text, size, pos);
            strAppend(dst, written, text, begin, pos);
            return written;
        }
        if (target < 0) {
            target += 2;
            while ((pos = strNextDelimiter(text, size, pos, needle, length)) < size) {
                ++target;
                pos += length;
            }
            pos = 0;
        }
        while (target > 0) {
            uint end = strNextDelimiter(text, size, pos, needle, length);
            if (--target == 0) strAppend(dst, written, text, pos, end);
            if (end == size) break;
            pos = end + length;
        }
        return written;
    }
    while (length && length <= size - pos) {
        uint hit = mode == 5 ? size - length : strNextDelimiter(text, size, pos, needle, length);
        if (hit == size || (mode == 4 && hit) || (mode == 6 && length != size)) break;
        if (mode == 5 && strCompare(text + hit, length, needle, length, nullptr, false)) break;
        strAppend(dst, written, text, pos, hit);
        strAppend(dst, written, value, 0, args.lengths[1]);
        pos = hit + length;
        if (mode != 0 && mode != 3) break;
    }
    strAppend(dst, written, text, pos, size);
    return written;
}

kernel void str_valid_indexed(device const int *indexedIds [[buffer(0)]],
                              device const ulong *srcValid [[buffer(1)]],
                              device ulong *dstValid [[buffer(2)]],
                              constant uint &rows [[buffer(3)]],
                              uint word [[thread_position_in_grid]]) {
    uint base = word * 64u;
    if (base >= rows) return;
    uint lim = min(64u, rows - base);
    ulong mask = 0ul;
    for (uint b = 0u; b < lim; ++b) {
        int raw = indexedIds[base + b];
        if (raw >= 0 && (!srcValid || ((srcValid[uint(raw) >> 6u] >> (uint(raw) & 63u)) & 1ul) != 0ul)) {
            mask |= (1ul << b);
        }
    }
    dstValid[word] = mask;
}

kernel void str_flat(device const uchar *data [[buffer(0)]], device const uint *offs [[buffer(1)]],
                     device const uint *lens [[buffer(2)]], device const ulong *valid [[buffer(3)]],
                     device const uchar *pat [[buffer(4)]], device const uchar *wild [[buffer(5)]],
                     device const uint *lut [[buffer(6)]], device uchar *output [[buffer(7)]],
                     device ulong *sizes [[buffer(8)]], device const ulong *starts [[buffer(9)]],
                     device const int *indexedIds [[buffer(10)]],
                     constant StrArgs &args [[buffer(11)]], uint row [[thread_position_in_grid]]) {
    int rawSrc = indexedIds ? indexedIds[row + args.base] : int(row + args.base);
    bool live = (rawSrc >= 0) && (!valid || ((valid[uint(rawSrc) >> 6] >> (uint(rawSrc) & 63)) & 1ul));
    uint source = live ? uint(rawSrc) : 0u;
    uint offset = live ? offs[source] : 0;
    uint size = live ? (lens ? lens[source] : offs[source + 1] - offset) : 0;
    device const uchar *text = data + offset;
    if (args.op <= 9) {
        output[row] = live && (strPredicate(text, size, pat, wild, args) != bool(args.flags & 8));
        return;
    }
    if (args.op == 16) {
        ulong hashValue = 0x9e3779b97f4a7c15ul ^ (ulong(size) * 0xbf58476d1ce4e5b9ul);
        ulong word = 0;
        for (uint pos = 0; pos < size; ++pos) {
            word |= ulong(text[pos]) << ((pos & 7) * 8);
            if ((pos & 7) == 7) {
                hashValue = (hashValue ^ word) * 0x9e3779b185ebca87ul;
                hashValue ^= hashValue >> 31;
                word = 0;
            }
        }
        hashValue = (hashValue ^ word) * 0xff51afd7ed558ccdul;
        hashValue = (hashValue ^ (hashValue >> 33)) * 0xc4ceb9fe1a85ec53ul;
        hashValue ^= hashValue >> 33;
        ((device ulong *)output)[row] = live ? (hashValue ? hashValue : 1ul) : 0ul;
        return;
    }
    if (args.op == 10 || args.op == 11 || args.op == 23) {
        uint value = 0u;
        if (args.op == 10) {
            value = size;
        } else if (args.op == 11 && live) {
            uint cur = offset, end = offset + size;
            while (cur < end && (cur & 7u) != 0u) { value += uint((data[cur] & 0xC0u) != 0x80u); ++cur; }
            device const ulong *d64 = (device const ulong *)data;
            while (cur + 8u <= end && cur + 8u <= args.bytes) {
                ulong w = d64[cur >> 3u];
                ulong cont = (w & ~((w << 1u) & 0x8080808080808080ul)) & 0x8080808080808080ul;
                value += 8u - uint(popcount(cont));
                cur += 8u;
            }
            while (cur < end) { value += uint((data[cur] & 0xC0u) != 0x80u); ++cur; }
        }
        if (args.op == 23) {
            value = 0;
            uint length = args.lengths[0];
            for (uint pos = 0; live && pos <= size && length <= size - pos; ++pos) {
                if (!strCompare(text + pos, length, pat + args.offsets[0], length, nullptr, false)) {
                    value = strCount(text, pos) + 1;
                    break;
                }
            }
        }
        if (args.width == 8) ((device ulong *)output)[row] = value;
        else ((device uint *)output)[row] = value;
        return;
    }
    device uchar *dst = starts ? output + starts[row] : nullptr;
    ulong written = 0;
    if (args.op == 32) {
        written = strReplace(text, size, pat, wild, args, dst);
    } else if (args.op == 12 || args.op == 29 || args.op == 30) {
        written = strSlice(text, size, args, dst);
    } else if (lut) {
        bool toLower = (args.op == 24);
        for (uint pos = 0; pos < size;) {
            uchar ch = text[pos];
            if (ch < 128u) {
                if (dst) {
                    dst[written] = toLower ? ((ch >= 65u && ch <= 90u) ? uchar(ch + 32u) : ch)
                                           : ((ch >= 97u && ch <= 122u) ? uchar(ch - 32u) : ch);
                }
                ++written;
                ++pos;
            } else {
                uint code = strDecode(text, size, pos);
                uint mapped = (code < 0x110000u) ? lut[code] : code;
                written += strEncode(dst ? dst + written : nullptr, mapped);
            }
        }
    } else {
        written = size;
        if (dst) for (uint pos = 0; pos < size; ++pos) {
            uint value = text[pos];
            dst[pos] = uchar(args.op == 18 ? strFold(value) :
                             (value >= 97 && value <= 122 ? value - 32 : value));
        }
    }
    if (!starts) sizes[row] = written;
}

kernel void str_offsets(device const ulong *sizes [[buffer(0)]], device const ulong *starts [[buffer(1)]],
                        device uint *offs [[buffer(2)]], device uint *lens [[buffer(3)]],
                        constant uint &rows [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    offs[row] = uint(starts[row]);
    if (lens && row < rows) lens[row] = uint(sizes[row]);
}

struct StrInst { uchar op, slot; ushort next, alt, pad; uint arg; };

kernel void str_radix(device const uchar *data [[buffer(0)]], device const uint *offs [[buffer(1)]],
                      device const uint *lens [[buffer(2)]], device const ulong *valid [[buffer(3)]],
                      device ulong *keys [[buffer(4)]], device ulong *prefix [[buffer(5)]],
                      device const uint *lhs [[buffer(6)]], device const uint *rhs [[buffer(7)]],
                      device char *cmp [[buffer(8)]], device atomic_uint *flags [[buffer(9)]],
                      constant uint2 &bounds [[buffer(10)]], uint index [[thread_position_in_grid]]) {
    uint left = lhs ? lhs[index] : index, right = rhs ? rhs[index] : left;
    if (left >= bounds.x || right >= bounds.x) {
        atomic_fetch_or_explicit(flags, 2u, memory_order_relaxed);
        return;
    }
    bool liveLeft = !valid || ((valid[left >> 6] >> (left & 63)) & 1ul);
    bool liveRight = !valid || ((valid[right >> 6] >> (right & 63)) & 1ul);
    if (!liveLeft || !liveRight) {
        if (cmp) cmp[index] = char(int(liveLeft) - int(liveRight));
        if (keys) keys[index] = 0;
        if (prefix) prefix[index] = 0;
        return;
    }
    uint begin = offs[left], other = offs[right];
    uint size = lens ? lens[left] : offs[left + 1] - begin;
    uint length = lens ? lens[right] : offs[right + 1] - other;
    if (begin > bounds.y || size > bounds.y - begin || other > bounds.y || length > bounds.y - other) {
        atomic_fetch_or_explicit(flags, 2u, memory_order_relaxed);
        return;
    }
    if (cmp) {
        cmp[index] = char(strCompare(data + begin, size, data + other, length, nullptr, false));
        return;
    }
    if (size > 7) atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
    ulong key = 0, sentinel = 0;
    for (uint pos = 0; pos < 8; ++pos) {
        ulong value = pos < size ? data[begin + pos] : 0;
        if (pos < 7) key = key * 257 + (pos < size ? value + 1 : 0);
        sentinel = (sentinel << 8) | value;
    }
    keys[index] = key;
    if (prefix) prefix[index] = sentinel;
}
struct StrClass { ulong low, high; uchar other, pad[7]; };
struct StrProgram {
    uint count, classes, entry, accept, groups;
    uchar full, anchored, pairIndex, pad;
    uchar filter, length, atStart, reserved, literal[32];
    StrInst code[256];
    StrClass sets[32];
};
struct StrPiece { uchar group, pairIndex; ushort offset, length, points; };
struct StrRewrite {
    uint count, pairs;
    uchar allMatches, refs, pad[2];
    uint bytes, points;
    StrPiece pieces[64];
    uchar literal[512];
};
struct StrRegexArgs { uint mode, base, sourceBase, stride, slots; };

inline bool strWord(uint code) {
    return (code >= 48 && code <= 57) || (strFold(code) >= 97 && strFold(code) <= 122) || code == 95;
}

inline bool strAnchor(uint op, device const uchar *text, uint size, uint pos) {
    if (op == 11) return pos == 0;
    if (op == 12) return pos == size;
    if (op == 13) return !pos || text[pos - 1] == 10;
    if (op == 14) return pos == size || text[pos] == 10;
    bool boundary = (pos && strWord(text[pos - 1])) != (pos < size && strWord(text[pos]));
    return boundary == (op == 15);
}

inline bool strAccept(device const StrProgram &prog, StrInst inst, uint code, device const uint *lut) {
    if (code == ~0u) return false;
    if (inst.op == 1 || inst.op == 3) return inst.arg == code;
    if (inst.op == 2) return code < 128 && strFold(code) == inst.arg;
    if (inst.op == 4) return code == inst.arg || (code < 0x110000u && lut[code] == inst.arg);
    if (inst.op == 5) return code != 10;
    if (inst.op == 6) return true;
    StrClass setBits = prog.sets[inst.arg];
    if (code >= 128) return setBits.other != 0;
    return ((code < 64 ? setBits.low : setBits.high) >> (code & 63)) & 1ul;
}

inline bool strFind(device const StrProgram &prog, device const uchar *text, uint size,
                    uint pos, device const uint *lut, device uint *scratch, uint slots,
                    thread uint *best) {
    uint width = slots + 1, capacity = prog.count * width;
    device uint *curr = scratch;
    device uint *next = curr + capacity;
    device uint *stack = next + capacity;
    bool found = false;
    uint active = 0;
    while (pos <= size) {
        uint seen[8] = {};
        uint after = pos, code = pos < size ? strDecodeImpl(text, size, after, true) : 0;
        uint queued = 0;
        bool seed = !found && (!pos || !(prog.anchored || prog.full));
        for (uint index = 0; index < active + uint(seed); ++index) {
            uint pc = index == active ? prog.entry : curr[index * width];
            uint cap[20];
            for (uint slot = 0; slot < slots; ++slot)
                cap[slot] = index == active ? ~0u : curr[index * width + 1 + slot];
            uint depth = 0;
            bool matched = false;
            while (true) {
                uint bit = 1u << (pc & 31);
                if (!(seen[pc >> 5] & bit)) {
                    seen[pc >> 5] |= bit;
                    StrInst inst = prog.code[pc];
                    if (!inst.op && (!prog.full || pos == size)) {
                        for (uint slot = 0; slot < slots; ++slot) best[slot] = cap[slot];
                        matched = true;
                        found = true;
                        break;
                    }
                    if (inst.op >= 8 && (inst.op <= 10 || strAnchor(inst.op, text, size, pos))) {
                        if (inst.op == 9) {
                            stack[depth++] = inst.alt;
                            for (uint slot = 0; slot < slots; ++slot) stack[depth++] = cap[slot];
                        }
                        if (inst.op == 10 && inst.slot < slots) cap[inst.slot] = pos;
                        pc = inst.next;
                        continue;
                    }
                    if (inst.op && inst.op <= 7 && pos < size && strAccept(prog, inst, code, lut)) {
                        next[queued++] = inst.next;
                        for (uint slot = 0; slot < slots; ++slot) next[queued++] = cap[slot];
                    }
                }
                if (!depth) break;
                depth -= width;
                pc = stack[depth];
                for (uint slot = 0; slot < slots; ++slot) cap[slot] = stack[depth + 1 + slot];
            }
            if (matched) break;
        }
        if (pos == size || (!queued && (found || prog.full || prog.anchored))) break;
        pos = after;
        active = queued / width;
        device uint *prior = curr;
        curr = next;
        next = prior;
    }
    return found;
}

kernel void str_regex(device const uchar *data [[buffer(0)]], device const uint *offs [[buffer(1)]],
                      device const uint *lens [[buffer(2)]], device const ulong *valid [[buffer(3)]],
                      device const StrProgram &prog [[buffer(4)]], device const StrRewrite &rewrite [[buffer(5)]],
                      device const uint *lut [[buffer(6)]], device uint *work [[buffer(7)]],
                      device uchar *output [[buffer(8)]], device ulong *sizes [[buffer(9)]],
                      device const ulong *starts [[buffer(10)]], constant StrRegexArgs &args [[buffer(11)]],
                      uint index [[thread_position_in_grid]]) {
    uint row = index + args.base, source = row + args.sourceBase;
    bool live = !valid || ((valid[source >> 6] >> (source & 63)) & 1ul);
    uint offset = live ? offs[source] : 0;
    uint size = live ? (lens ? lens[source] : offs[source + 1] - offset) : 0;
    device const uchar *text = data + offset;
    device uint *scratch = work + index * args.stride;
    uint cap[20] = {};
    if (live && prog.filter && prog.length) {
        bool hit = false;
        if (size >= prog.length) {
            uchar f0 = prog.literal[0];
            uchar fl = prog.literal[prog.length - 1u];
            uint maxP = (prog.filter == 2u) ? 0u : (size - prog.length);
            for (uint pos = 0u; pos <= maxP; ++pos) {
                if (text[pos] == f0 && text[pos + prog.length - 1u] == fl) {
                    if (prog.length <= 2u || !strCompare(text + pos + 1u, prog.length - 2u, prog.literal + 1u, prog.length - 2u, nullptr, false)) {
                        hit = true;
                        break;
                    }
                }
            }
        }
        live = hit;
    }
    if (args.mode < 2) {
        output[row] = live && strFind(prog, text, size, 0, lut, scratch, args.slots, cap);
        return;
    }
    device uchar *dst = starts ? output + starts[row] : nullptr;
    ulong written = 0;
    if (args.mode == 2) {
        uint slot = 2 * uint(prog.pairIndex);
        if (live && strFind(prog, text, size, 0, lut, scratch, args.slots, cap) && cap[slot + 1] <= size)
            strAppend(dst, written, text, cap[slot], cap[slot + 1]);
    } else {
        uint pos = 0, last = ~0u;
        while (live && strFind(prog, text, size, pos, lut, scratch, args.slots, cap)) {
            if (cap[0] == last && cap[1] == last) {
                if (pos == size) break;
                uint begin = pos;
                strDecodeImpl(text, size, pos, true);
                strAppend(dst, written, text, begin, pos);
                continue;
            }
            strAppend(dst, written, text, pos, cap[0]);
            for (uint part = 0; part < rewrite.count; ++part) {
                StrPiece piece = rewrite.pieces[part];
                uint slot = uint(piece.pairIndex) * 2;
                if (!piece.group) strAppend(dst, written, rewrite.literal, piece.offset, uint(piece.offset) + piece.length);
                else if (cap[slot + 1] <= size) strAppend(dst, written, text, cap[slot], cap[slot + 1]);
            }
            last = pos = cap[1];
            if (!rewrite.allMatches) break;
        }
        strAppend(dst, written, text, pos, size);
    }
    if (!starts) sizes[row] = written;
}

struct StrPack128Args { uint rows, isDict, hasLens, hasFilter; };

kernel void str_pack_short_key128(device const uchar *data [[buffer(0)]],
                                  device const uint *offs [[buffer(1)]],
                                  device const uint *lens [[buffer(2)]],
                                  device const ulong *valid [[buffer(3)]],
                                  device const uint *codes [[buffer(4)]],
                                  device const ulong *dictValid [[buffer(5)]],
                                  device const ulong *filter [[buffer(6)]],
                                  device ulong *outHi [[buffer(7)]],
                                  device ulong *outLo [[buffer(8)]],
                                  device atomic_uint *exceeded [[buffer(9)]],
                                  constant StrPack128Args &args [[buffer(10)]],
                                  uint row [[thread_position_in_grid]]) {
    if (row >= args.rows) return;
    bool active = !args.hasFilter || !filter || (((filter[row >> 6u] >> (row & 63u)) & 1ul) != 0ul);
    bool live = active && (!valid || (((valid[row >> 6u] >> (row & 63u)) & 1ul) != 0ul));
    uint idx = row;
    if (live && args.isDict) {
        idx = codes[row];
        if (idx == 0xFFFFFFFFu) live = false;
        else if (dictValid && !(((dictValid[idx >> 6u] >> (idx & 63u)) & 1ul) != 0ul)) live = false;
    }
    if (!live) {
        outHi[row] = 0xFFFFFFFFFFFFFFFFul;
        outLo[row] = 0xFFFFFFFFFFFFFFFFul;
        return;
    }
    uint beg = offs[idx];
    uint slen = args.hasLens ? lens[idx] : (offs[idx + 1u] - beg);
    if (slen > 15u) {
        atomic_store_explicit(exceeded, 1u, memory_order_relaxed);
        outHi[row] = 0ul;
        outLo[row] = 0ul;
        return;
    }
    ulong hi = 0ul;
    ulong lo = ulong(slen);
    uint nHi = min(slen, 8u);
    for (uint i = 0u; i < nHi; ++i) hi |= ulong(data[beg + i]) << (56u - i * 8u);
    for (uint i = 8u; i < slen; ++i) lo |= ulong(data[beg + i]) << (56u - (i - 8u) * 8u);
    outHi[row] = hi;
    outLo[row] = lo;
}

struct StrCaptureArgs {
    uint numPrefixes;
    uint optPrefixLen;
    uint stopChar;
    uint flags;
    uint prefixLens[4];
    uchar prefixes[4][32];
    uchar optPrefix[16];
    ulong stopLo;
    ulong stopHi;
    uint useStopSet;
    uint pad;
};

inline bool strBytesEq(device const uchar *a, constant uchar *b, uint len) {
    for (uint i = 0u; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

kernel void str_capture(device const uchar *data [[buffer(0)]],
                        device const uint *offs [[buffer(1)]],
                        device const uint *lens [[buffer(2)]],
                        device const ulong *valid [[buffer(3)]],
                        device uchar *output [[buffer(4)]],
                        device ulong *sizes [[buffer(5)]],
                        device const ulong *starts [[buffer(6)]],
                        constant StrCaptureArgs &cap [[buffer(7)]],
                        uint row [[thread_position_in_grid]]) {
    bool live = !valid || (((valid[row >> 6u] >> (row & 63u)) & 1ul) != 0ul);
    if (!live) {
        if (!starts) sizes[row] = 0ul;
        return;
    }
    uint beg = offs[row];
    uint byteLen = lens ? lens[row] : (offs[row + 1u] - beg);
    device const uchar *bytes = data + beg;
    uint relOff = 0u;
    uint outLen = byteLen;
    bool matched = false;
    for (uint p = 0u; p < cap.numPrefixes && !matched; ++p) {
        uint plen = min(cap.prefixLens[p], 32u);
        if (byteLen < plen) continue;
        if (plen > 0u && !strBytesEq(bytes, cap.prefixes[p], plen)) continue;
        uint first = plen;
        uint delim = first;
        if (!cap.useStopSet) {
            while (delim < byteLen && bytes[delim] != uchar(cap.stopChar)) ++delim;
        } else {
            while (delim < byteLen) {
                uchar b = bytes[delim];
                bool isStop = (b < 64u) ? (((cap.stopLo >> b) & 1ul) != 0ul)
                                        : ((b < 128u) && (((cap.stopHi >> (b - 64u)) & 1ul) != 0ul));
                if (isStop) break;
                ++delim;
            }
        }
        bool delimOpt = (cap.flags & 2u) != 0u;
        if (delim > first && (delim < byteLen || delimOpt)) {
            bool hasNl = false;
            uint path = (delim < byteLen) ? (delim + 1u) : byteLen;
            while (path < byteLen) {
                if (bytes[path] == uchar('\n')) { hasNl = true; break; }
                ++path;
            }
            if (!hasNl) {
                uint capBegin = first;
                if (cap.optPrefixLen > 0u && (delim - first) > cap.optPrefixLen &&
                    strBytesEq(bytes + first, cap.optPrefix, cap.optPrefixLen)) {
                    capBegin = first + cap.optPrefixLen;
                }
                relOff = capBegin;
                outLen = delim - capBegin;
                matched = true;
            }
        }
    }
    if (!starts) {
        sizes[row] = ulong(outLen);
    } else if (outLen > 0u) {
        device uchar *dst = output + starts[row];
        for (uint i = 0u; i < outLen; ++i) dst[i] = bytes[relOff + i];
    }
}
