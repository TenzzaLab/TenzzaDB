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

// ============================================================================
// Dynamic Text Compute Shaders (metal_string_dyn_text.mm -> Metal GPU)
// Fixed-output predicates/hashes/similarity + 2-pass generative VARCHAR ops
// ============================================================================
struct StrTextColDesc {
    ulong data;
    ulong offs;
    ulong lens;
    ulong valid;
    ulong codes;
    ulong dictValid;
    ulong indexedIds;
    uint isDict;
    uint dictCard;
    uint isScalar;
    uint isConstNull;
    uint hasIndexed;
    uint pad;
};

struct StrTextNumDesc {
    ulong data;
    ulong valid;
    ulong indexedIds;
    uint dtype;
    uint isScalar;
    uint isConstNull;
    uint hasIndexed;
};

struct StrTextFixedCfg {
    uint rows;
    uint op;
    uint subArg;
    uint hasFilter;
    uint hasS1;
    uint hasS2;
    uint hasNum;
    uint pad;
    StrTextColDesc s0;
    StrTextColDesc s1;
    StrTextColDesc s2;
    StrTextNumDesc n0;
};

struct StrTextGenCfg {
    uint rows;
    uint op;
    uint subArg;
    uint hasFilter;
    uint hasS1;
    uint hasS2;
    uint hasN0;
    uint hasN1;
    uint hasN2;
    uint pad;
    StrTextColDesc s0;
    StrTextColDesc s1;
    StrTextColDesc s2;
    StrTextNumDesc n0;
    StrTextNumDesc n1;
    StrTextNumDesc n2;
};

constant uint kStxtMd5K[64] = {
    0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,
    0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,
    0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,
    0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,
    0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,
    0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,
    0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,
    0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u
};
constant uchar kStxtMd5S[16] = {7u,12u,17u,22u, 5u,9u,14u,20u, 4u,11u,16u,23u, 6u,10u,15u,21u};
constant uchar kStxtHexLo[16] = {'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'};
constant uchar kStxtHexUp[16] = {'0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F'};
constant uchar kStxtBase36[36] = {
    '0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H',
    'I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z'
};
constant uchar kStxtB64[64] = {
    'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P',
    'Q','R','S','T','U','V','W','X','Y','Z','a','b','c','d','e','f',
    'g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v',
    'w','x','y','z','0','1','2','3','4','5','6','7','8','9','+','/'
};

inline uchar stxtFold(uchar c) { return (c >= 65u && c <= 90u) ? uchar(c + 32u) : c; }
inline bool stxtBit(device const ulong *bits, uint r) { return ((bits[r >> 6u] >> (r & 63u)) & 1ul) != 0ul; }

inline bool stxtReadStr(StrTextColDesc c, uint row,
                        device const uchar * thread &ptrOut, thread uint &lenOut) {
    if (c.isConstNull) return false;
    uint r = c.isScalar ? 0u : row;
    if (c.hasIndexed) {
        int m = ((device const int *)c.indexedIds)[r];
        if (m < 0) return false;
        r = uint(m);
    }
    if (c.valid && !stxtBit((device const ulong *)c.valid, r)) return false;
    uint entry = r;
    if (c.isDict) {
        uint code = ((device const uint *)c.codes)[r];
        if (code == 0xFFFFFFFFu || code >= c.dictCard) return false;
        if (c.dictValid && !stxtBit((device const ulong *)c.dictValid, code)) return false;
        entry = code;
    }
    device const uint *offs = (device const uint *)c.offs;
    uint off = offs[entry];
    uint len = c.lens ? ((device const uint *)c.lens)[entry] : (offs[entry + 1u] - off);
    if (len > 0u && !c.data) return false;
    ptrOut = (len > 0u) ? ((device const uchar *)c.data + off) : nullptr;
    lenOut = len;
    return true;
}

inline bool stxtResolveNum(StrTextNumDesc c, uint row, thread uint &idxOut) {
    if (c.isConstNull || !c.data) return false;
    uint r = c.isScalar ? 0u : row;
    if (c.hasIndexed) {
        int m = ((device const int *)c.indexedIds)[r];
        if (m < 0) return false;
        r = uint(m);
    }
    if (c.valid && !stxtBit((device const ulong *)c.valid, r)) return false;
    idxOut = r;
    return true;
}

inline bool stxtReadInt(StrTextNumDesc c, uint row, thread long &valOut, thread bool &u64Hi) {
    u64Hi = false; valOut = 0l; uint idx = 0u;
    if (!stxtResolveNum(c, row, idx)) return false;
    switch (c.dtype) {
        case 0u: valOut = long(((device const char *)c.data)[idx]); return true;
        case 1u: valOut = long(((device const short *)c.data)[idx]); return true;
        case 2u: valOut = long(((device const int *)c.data)[idx]); return true;
        case 3u: valOut = ((device const long *)c.data)[idx]; return true;
        case 4u: valOut = long(((device const uchar *)c.data)[idx]); return true;
        case 5u: valOut = long(((device const ushort *)c.data)[idx]); return true;
        case 6u: valOut = long(((device const uint *)c.data)[idx]); return true;
        case 7u: {
            ulong uv = ((device const ulong *)c.data)[idx];
            if (uv > 0x7FFFFFFFFFFFFFFFul) { u64Hi = true; valOut = 9223372036854775807l; }
            else valOut = long(uv);
            return true;
        }
        default: return false;
    }
}

inline bool stxtIsAllAscii(device const uchar *p, uint len) {
    for (uint i = 0u; i < len; ++i) if ((p[i] & 0x80u) != 0u) return false;
    return true;
}

inline bool stxtDecodeUtf8Strict(device const uchar *p, uint i, uint len,
                                 thread uint &cpOut, thread uint &szOut) {
    cpOut = 0u; szOut = 1u;
    if (!p || i >= len) return false;
    uchar b0 = p[i];
    if (b0 < 0x80u) { cpOut = uint(b0); return true; }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) return false;
        uint cp = (uint(b0 & 0x1Fu) << 6u) | uint(p[i + 1u] & 0x3Fu);
        if (cp < 0x80u) return false;
        cpOut = cp; szOut = 2u; return true;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (i + 2u >= len || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u) return false;
        uint cp = (uint(b0 & 0x0Fu) << 12u) | (uint(p[i + 1u] & 0x3Fu) << 6u) | uint(p[i + 2u] & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        cpOut = cp; szOut = 3u; return true;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (i + 3u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
            (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) return false;
        uint cp = (uint(b0 & 0x07u) << 18u) | (uint(p[i + 1u] & 0x3Fu) << 12u) |
                  (uint(p[i + 2u] & 0x3Fu) << 6u) | uint(p[i + 3u] & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return false;
        cpOut = cp; szOut = 4u; return true;
    }
    return false;
}

inline uint stxtDecodeUtf8Loose(device const uchar *p, uint i, uint len, thread uint &szOut) {
    uint cp = 0u;
    if (stxtDecodeUtf8Strict(p, i, len, cp, szOut)) return cp;
    szOut = 1u;
    return (p && i < len) ? uint(p[i]) : 0u;
}

inline bool stxtEncodeUtf8Cp(long cp, thread uchar *out, thread uint &lenOut) {
    if (cp < 0l || cp > 0x10FFFFl || (cp >= 0xD800l && cp <= 0xDFFFl)) { lenOut = 0u; return false; }
    uint u = uint(cp);
    if (u <= 0x7Fu) { out[0] = uchar(u); lenOut = 1u; }
    else if (u <= 0x7FFu) { out[0] = uchar(0xC0u | (u >> 6u)); out[1] = uchar(0x80u | (u & 0x3Fu)); lenOut = 2u; }
    else if (u <= 0xFFFFu) {
        out[0] = uchar(0xE0u | (u >> 12u)); out[1] = uchar(0x80u | ((u >> 6u) & 0x3Fu));
        out[2] = uchar(0x80u | (u & 0x3Fu)); lenOut = 3u;
    } else {
        out[0] = uchar(0xF0u | (u >> 18u)); out[1] = uchar(0x80u | ((u >> 12u) & 0x3Fu));
        out[2] = uchar(0x80u | ((u >> 6u) & 0x3Fu)); out[3] = uchar(0x80u | (u & 0x3Fu)); lenOut = 4u;
    }
    return true;
}

inline int stxtFindNeedle(device const uchar *h, uint hl, device const uchar *n, uint nl) {
    if (nl == 0u) return 0;
    if (nl > hl) return -1;
    uchar n0 = n[0]; uint lim = hl - nl;
    for (uint i = 0u; i <= lim; ++i) {
        if (h[i] != n0) continue;
        bool eq = true;
        for (uint j = 1u; j < nl; ++j) if (h[i + j] != n[j]) { eq = false; break; }
        if (eq) return int(i);
    }
    return -1;
}

inline int stxtMatchSqlLike(device const uchar *s, uint slen, device const uchar *p, uint plen,
                            bool hasEsc, uchar esc, bool ci) {
    if (ci && ((hasEsc && esc >= 0x80u) || !stxtIsAllAscii(s, slen) || !stxtIsAllAscii(p, plen))) return -2;
    uint si = 0u, pi = 0u, starP = 0xFFFFFFFFu, starS = 0u;
    while (si < slen) {
        if (pi < plen) {
            uchar pc = ci ? stxtFold(p[pi]) : p[pi];
            if (hasEsc && pc == esc) {
                if (++pi == plen) return -1;
                if ((ci ? stxtFold(s[si]) : s[si]) == (ci ? stxtFold(p[pi]) : p[pi])) { ++pi; ++si; continue; }
            } else if (pc == uchar('%')) {
                while (pi < plen && p[pi] == uchar('%')) ++pi;
                if (pi == plen) return 1;
                starP = pi; starS = si; continue;
            } else if (pc == uchar('_')) {
                ++pi; ++si;
                if (!ci) while (si < slen && (s[si] & 0xC0u) == 0x80u) ++si;
                continue;
            } else if ((ci ? stxtFold(s[si]) : s[si]) == pc) { ++pi; ++si; continue; }
        }
        if (starP != 0xFFFFFFFFu) {
            ++starS;
            if (!ci) while (starS < slen && (s[starS] & 0xC0u) == 0x80u) ++starS;
            si = starS; pi = starP; continue;
        }
        return 0;
    }
    while (pi < plen && p[pi] == uchar('%')) ++pi;
    return (pi == plen) ? 1 : 0;
}

inline bool stxtMatchGlob(device const uchar *str, uint slen, device const uchar *pat, uint plen) {
    uint sidx = 0u, pidx = 0u, starP = 0xFFFFFFFFu, starS = 0u;
    for (;;) {
        if (pidx < plen && pat[pidx] == uchar('*')) {
            while (pidx < plen && pat[pidx] == uchar('*')) ++pidx;
            if (pidx == plen) return true;
            starP = pidx; starS = sidx; continue;
        }
        bool matched = false; uint nextP = pidx;
        if (sidx < slen && pidx < plen) {
            uchar s = str[sidx], p = pat[pidx];
            if (p == uchar('?')) { matched = true; nextP = pidx + 1u; }
            else if (p == uchar('\\')) { if (pidx + 1u < plen && s == pat[pidx + 1u]) { matched = true; nextP = pidx + 2u; } }
            else if (p == uchar('[')) {
                uint q = pidx + 1u;
                if (q < plen) {
                    bool inv = (pat[q] == uchar('!')); if (inv) ++q;
                    bool found = inv, closed = false; uint st = q;
                    while (q < plen) {
                        uchar c = pat[q];
                        if (c == uchar(']') && q > st) { closed = true; ++q; break; }
                        if (q + 1u == plen) break;
                        bool hit = false;
                        if (pat[q + 1u] == uchar('-')) {
                            if (q + 2u == plen) break;
                            hit = (int(char(s)) >= int(char(c)) && int(char(s)) <= int(char(pat[q + 2u])));
                            q += 3u;
                        } else { hit = (c == s); ++q; }
                        if (found == inv && hit) found = !inv;
                    }
                    if (closed && found) { matched = true; nextP = q; }
                }
            } else if (s == p) { matched = true; nextP = pidx + 1u; }
        }
        if (matched) { ++sidx; pidx = nextP; continue; }
        if (sidx == slen && pidx == plen) return true;
        if (starP != 0xFFFFFFFFu && starS < slen) { sidx = ++starS; pidx = starP; continue; }
        while (pidx < plen && pat[pidx] == uchar('*')) ++pidx;
        return (sidx == slen && pidx == plen);
    }
}

inline ulong stxtMurmur64(ulong x) {
    x ^= x >> 32u; x *= 0xD6E8FEB86659FD93ul;
    x ^= x >> 32u; x *= 0xD6E8FEB86659FD93ul;
    return x ^ (x >> 32u);
}

inline ulong stxtDuckDbHash(device const uchar *p, uint len) {
    ulong h = 0xE17A1465ul ^ (ulong(len) * 0xC6A4A7935BD1E995ul);
    uint pos = 0u;
    for (; pos + 8u <= len; pos += 8u) {
        ulong w = ulong(p[pos]) | (ulong(p[pos + 1u]) << 8u) | (ulong(p[pos + 2u]) << 16u) |
                  (ulong(p[pos + 3u]) << 24u) | (ulong(p[pos + 4u]) << 32u) |
                  (ulong(p[pos + 5u]) << 40u) | (ulong(p[pos + 6u]) << 48u) |
                  (ulong(p[pos + 7u]) << 56u);
        h = (h ^ w) * 0xD6E8FEB86659FD93ul;
    }
    uint rem = len - pos;
    if (rem > 0u) {
        ulong hr = 0ul;
        for (uint k = 0u; k < rem; ++k) hr |= ulong(p[pos + k]) << (k << 3u);
        h = (h ^ hr) * 0xD6E8FEB86659FD93ul;
    }
    return stxtMurmur64(h);
}

inline long stxtCountSplitTokens(device const uchar *s, uint slen, bool dNull,
                                 device const uchar *d, uint dlen) {
    if (dNull || slen == 0u) return 1l;
    if (dlen == 0u) {
        long cnt = 0l;
        for (uint i = 0u; i < slen; ++i) if ((s[i] & 0xC0u) != 0x80u) ++cnt;
        return cnt > 0l ? cnt : 1l;
    }
    long cnt = 1l;
    for (uint pos = 0u; pos + dlen <= slen; ) {
        int hit = stxtFindNeedle(s + pos, slen - pos, d, dlen);
        if (hit < 0) break;
        ++cnt; pos += uint(hit) + dlen;
    }
    return cnt;
}

inline long stxtFindSplitPos(device const uchar *s, uint slen, bool dNull,
                             device const uchar *d, uint dlen,
                             device const uchar *ndl, uint nlen) {
    if (dNull) {
        if (slen != nlen) return 0l;
        for (uint i = 0u; i < slen; ++i) if (s[i] != ndl[i]) return 0l;
        return 1l;
    }
    if (dlen == 0u) {
        if (slen == 0u) return (nlen == 0u) ? 1l : 0l;
        long idx = 1l;
        for (uint pos = 0u; pos < slen; ++idx) {
            uint nx = pos + 1u;
            while (nx < slen && (s[nx] & 0xC0u) == 0x80u) ++nx;
            if (nx - pos == nlen) {
                bool eq = true;
                for (uint k = 0u; k < nlen; ++k) if (s[pos + k] != ndl[k]) { eq = false; break; }
                if (eq) return idx;
            }
            pos = nx;
        }
        return 0l;
    }
    long idx = 1l; uint pos = 0u;
    for (;; ++idx) {
        int h = (pos + dlen <= slen) ? stxtFindNeedle(s + pos, slen - pos, d, dlen) : -1;
        uint tl = (h < 0) ? (slen - pos) : uint(h);
        if (tl == nlen) {
            bool eq = true;
            for (uint k = 0u; k < tl; ++k) if (s[pos + k] != ndl[k]) { eq = false; break; }
            if (eq) return idx;
        }
        if (h < 0) return 0l;
        pos += tl + dlen;
    }
}

inline bool stxtExtractSplitToken(device const uchar *s, uint slen, bool dNull,
                                  device const uchar *d, uint dlen, long idx, bool uHi,
                                  thread uint &relOff, thread uint &outLen) {
    relOff = 0u; outLen = 0u;
    if (uHi || idx == 0l || idx == (-9223372036854775807l - 1l)) return false;
    long tgt = idx;
    if (tgt < 0l) {
        long tot = stxtCountSplitTokens(s, slen, dNull, d, dlen);
        tgt = tot + tgt + 1l;
        if (tgt < 1l || tgt > tot) return false;
    }
    if (dNull || slen == 0u) { if (tgt != 1l) return false; outLen = slen; return true; }
    if (dlen == 0u) {
        long cur = 1l;
        for (uint pos = 0u; pos < slen; ++cur) {
            uint nx = pos + 1u;
            while (nx < slen && (s[nx] & 0xC0u) == 0x80u) ++nx;
            if (cur == tgt) { relOff = pos; outLen = nx - pos; return true; }
            pos = nx;
        }
        return false;
    }
    long cur = 1l; uint pos = 0u;
    for (;; ++cur) {
        int hit = (pos + dlen <= slen) ? stxtFindNeedle(s + pos, slen - pos, d, dlen) : -1;
        uint tl = (hit < 0) ? (slen - pos) : uint(hit);
        if (cur == tgt) { relOff = pos; outLen = tl; return true; }
        if (hit < 0) return false;
        pos += tl + dlen;
    }
}

inline bool stxtIsPathSep(uchar c, uint sk) {
    return (sk == 1u) ? (c == uchar('/')) : ((sk == 2u) ? (c == uchar('\\')) : (c == uchar('/') || c == uchar('\\')));
}

inline uint stxtCountPathParts(device const uchar *p, uint len, uint sk) {
    if (len == 0u) return 0u;
    uint cnt = 0u, i = 0u;
    if (stxtIsPathSep(p[0], sk)) { cnt = 1u; while (i < len && stxtIsPathSep(p[i], sk)) ++i; }
    while (i < len) { ++cnt; while (i < len && !stxtIsPathSep(p[i], sk)) ++i; while (i < len && stxtIsPathSep(p[i], sk)) ++i; }
    return cnt;
}

inline bool stxtExtractPathPart(device const uchar *p, uint len, uint sk, long idx1,
                                thread uint &relOff, thread uint &outLen) {
    relOff = 0u; outLen = 0u;
    if (len == 0u || idx1 == 0l) return false;
    long n = long(stxtCountPathParts(p, len, sk));
    if (n == 0l) return false;
    long tgt = (idx1 > 0l) ? (idx1 <= n ? idx1 - 1l : -1l) : (idx1 >= -n ? n + idx1 : -1l);
    if (tgt < 0l || tgt >= n) return false;
    uint cur = 0u, i = 0u;
    if (stxtIsPathSep(p[0], sk)) {
        if (cur == uint(tgt)) { relOff = 0u; outLen = 1u; return true; }
        ++cur; while (i < len && stxtIsPathSep(p[i], sk)) ++i;
    }
    while (i < len) {
        uint st = i; while (i < len && !stxtIsPathSep(p[i], sk)) ++i;
        if (cur == uint(tgt)) { relOff = st; outLen = i - st; return true; }
        ++cur; while (i < len && stxtIsPathSep(p[i], sk)) ++i;
    }
    return false;
}

inline int stxtHexNib(uchar c) {
    return (c >= uchar('0') && c <= uchar('9')) ? int(c - uchar('0'))
         : ((c >= uchar('a') && c <= uchar('f')) ? int(c - uchar('a') + 10)
         : ((c >= uchar('A') && c <= uchar('F')) ? int(c - uchar('A') + 10) : -1));
}
inline int stxtB64Val(uchar c) {
    if (c >= uchar('A') && c <= uchar('Z')) return int(c - uchar('A'));
    if (c >= uchar('a') && c <= uchar('z')) return int(c - uchar('a') + 26);
    if (c >= uchar('0') && c <= uchar('9')) return int(c - uchar('0') + 52);
    return (c == uchar('+')) ? 62 : ((c == uchar('/')) ? 63 : -1);
}
inline bool stxtIsUrlUnreserved(uchar c) {
    return (c >= uchar('A') && c <= uchar('Z')) || (c >= uchar('a') && c <= uchar('z')) ||
           (c >= uchar('0') && c <= uchar('9')) || c == uchar('-') || c == uchar('_') ||
           c == uchar('.') || c == uchar('~');
}
inline bool stxtFeedUtf8(uchar b, thread uint &need, thread uchar &lead) {
    if (need == 0u) {
        if (b < 0x80u) return true;
        if (b >= 0xC2u && b <= 0xDFu) { need = 1u; lead = b; return true; }
        if (b >= 0xE0u && b <= 0xEFu) { need = 2u; lead = b; return true; }
        if (b >= 0xF0u && b <= 0xF4u) { need = 3u; lead = b; return true; }
        return false;
    }
    if ((b & 0xC0u) != 0x80u) return false;
    if (lead != 0u) {
        if ((lead == 0xE0u && b < 0xA0u) || (lead == 0xEDu && b >= 0xA0u) ||
            (lead == 0xF0u && b < 0x90u) || (lead == 0xF4u && b > 0x8Fu)) return false;
        lead = 0u;
    }
    --need; return true;
}
inline bool stxtNeedsQuoteMeta(uchar c) {
    return c < 0x80u && !((c >= uchar('a') && c <= uchar('z')) || (c >= uchar('A') && c <= uchar('Z')) ||
                          (c >= uchar('0') && c <= uchar('9')) || c == uchar('_'));
}
inline void stxtPadCountUtf8(ulong tgt, device const uchar *p, uint len,
                             thread uint &bytesOut, thread ulong &cpsOut) {
    uint nb = 0u; ulong nc = 0ul;
    while (nc < tgt && nb < len) { uint st = 1u; (void)stxtDecodeUtf8Loose(p, nb, len, st); nb += st; ++nc; }
    bytesOut = nb; cpsOut = nc;
}
inline uchar stxtTranslateLookup(uint cp, device const uchar *fp, uint fl,
                                 device const uchar *tp, uint tl,
                                 thread uint &repOff, thread uint &repLen) {
    for (uint fi = 0u, ti = 0u; fi < fl; ) {
        uint fs = 1u, ts = 0u;
        uint fcp = stxtDecodeUtf8Loose(fp, fi, fl, fs);
        if (ti < tl) (void)stxtDecodeUtf8Loose(tp, ti, tl, ts);
        if (fcp == cp) { if (ts > 0u) { repOff = ti; repLen = ts; return 1u; } return 2u; }
        fi += fs; ti += ts;
    }
    return 0u;
}
inline void stxtMd5Transform(thread uint *st, thread const uchar *b) {
    uint m[16];
    for (uint i = 0u; i < 16u; ++i) {
        uint o = i << 2u;
        m[i] = uint(b[o]) | (uint(b[o + 1u]) << 8u) | (uint(b[o + 2u]) << 16u) | (uint(b[o + 3u]) << 24u);
    }
    uint a = st[0], bv = st[1], c = st[2], d = st[3];
    for (uint i = 0u; i < 64u; ++i) {
        uint f = 0u, g = 0u;
        if (i < 16u) { f = d ^ (bv & (c ^ d)); g = i; }
        else if (i < 32u) { f = c ^ (d & (bv ^ c)); g = (5u * i + 1u) & 15u; }
        else if (i < 48u) { f = bv ^ c ^ d; g = (3u * i + 5u) & 15u; }
        else { f = c ^ (bv | ~d); g = (7u * i) & 15u; }
        uint x = a + f + kStxtMd5K[i] + m[g];
        uint s = uint(kStxtMd5S[((i >> 4u) << 2u) | (i & 3u)]);
        uint nxt = bv + ((x << s) | (x >> (32u - s)));
        a = d; d = c; c = bv; bv = nxt;
    }
    st[0] += a; st[1] += bv; st[2] += c; st[3] += d;
}
inline void stxtMd5FinishWords(device const uchar *p, uint len, thread ulong &loLe, thread ulong &hiLe) {
    uint st[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
    uchar blk[64]; uint filled = 0u;
    for (uint i = 0u; i < len; ++i) {
        blk[filled++] = p[i];
        if (filled == 64u) { stxtMd5Transform(st, blk); filled = 0u; }
    }
    ulong bits = ulong(len) << 3u;
    blk[filled++] = 0x80u;
    if (filled > 56u) { while (filled < 64u) blk[filled++] = 0u; stxtMd5Transform(st, blk); filled = 0u; }
    while (filled < 56u) blk[filled++] = 0u;
    for (uint i = 0u; i < 8u; ++i) blk[56u + i] = uchar((bits >> (i << 3u)) & 0xFFul);
    stxtMd5Transform(st, blk);
    loLe = ulong(st[0]) | (ulong(st[1]) << 32u);
    hiLe = ulong(st[2]) | (ulong(st[3]) << 32u);
}

inline ulong stxtJaroBits(device const uchar *s1, uint l1, device const uchar *s2, uint l2,
                          bool winkler, SoftF64 cutoff, thread bool &unsup) {
    if (l1 == 0u || l2 == 0u) return 0ul;
    if (l1 > 512u || l2 > 512u) { unsup = true; return 0ul; }
    bool cutIsNan = (cutoff.bits & ~sf64_sign) > sf64_inf;
    if (l1 == l2) {
        bool eq = true;
        for (uint i = 0u; i < l1; ++i) if (s1[i] != s2[i]) { eq = false; break; }
        if (eq) {
            SoftF64 one = SoftF64{0x3ff0000000000000ul};
            return (!cutIsNan && f64_cmp_total_order(one, cutoff) >= 0) ? one.bits : 0ul;
        }
    }
    uint maxL = max(l1, l2), bound = (maxL >= 2u) ? (maxL / 2u - 1u) : 0u;
    ulong f1[8] = {0ul,0ul,0ul,0ul,0ul,0ul,0ul,0ul};
    ulong f2[8] = {0ul,0ul,0ul,0ul,0ul,0ul,0ul,0ul};
    uint matches = 0u;
    for (uint i = 0u; i < l1; ++i) {
        uint lo = (i > bound) ? (i - bound) : 0u, hi = min(i + bound + 1u, l2);
        for (uint j = lo; j < hi; ++j) {
            if (((f2[j >> 6u] >> (j & 63u)) & 1ul) == 0ul && s2[j] == s1[i]) {
                f1[i >> 6u] |= (1ul << (i & 63u)); f2[j >> 6u] |= (1ul << (j & 63u));
                ++matches; break;
            }
        }
    }
    if (matches == 0u) return 0ul;
    uint halfTr = 0u, k = 0u;
    for (uint i = 0u; i < l1; ++i) {
        if (((f1[i >> 6u] >> (i & 63u)) & 1ul) == 0ul) continue;
        while (((f2[k >> 6u] >> (k & 63u)) & 1ul) == 0ul) ++k;
        if (s1[i] != s2[k]) ++halfTr;
        ++k;
    }
    SoftF64 dm = f64_from_u64(ulong(matches));
    SoftF64 t1 = f64_div(dm, f64_from_u64(ulong(l1)));
    SoftF64 t2 = f64_div(dm, f64_from_u64(ulong(l2)));
    SoftF64 t3 = f64_div(f64_sub(dm, f64_from_u64(ulong(halfTr >> 1u))), dm);
    SoftF64 sim = f64_div(f64_add(f64_add(t1, t2), t3), SoftF64{0x4008000000000000ul});
    if (winkler && f64_cmp_total_order(sim, SoftF64{0x3fe6666666666666ul}) > 0) {
        uint pfx = 0u, maxP = min(4u, min(l1, l2));
        while (pfx < maxP && s1[pfx] == s2[pfx]) ++pfx;
        SoftF64 boost = f64_mul(f64_mul(f64_from_u64(ulong(pfx)), SoftF64{0x3fb999999999999aul}),
                                f64_sub(SoftF64{0x3ff0000000000000ul}, sim));
        sim = f64_add(sim, boost);
    }
    return (!cutIsNan && f64_cmp_total_order(sim, cutoff) >= 0) ? sim.bits : 0ul;
}

kernel void str_text_fixed_eval(device const ulong *filterBits [[buffer(0)]],
                                device uchar *outData [[buffer(1)]],
                                device uint *outValidU32 [[buffer(2)]],
                                device atomic_uint *anyNullFlag [[buffer(3)]],
                                device atomic_uint *errCode [[buffer(4)]],
                                constant StrTextFixedCfg &cfg [[buffer(5)]],
                                uint r [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    bool inRange = (r < cfg.rows);
    bool act = inRange && (!cfg.hasFilter || stxtBit(filterBits, r));
    bool ok = false;
    device const uchar *p0 = nullptr; device const uchar *p1 = nullptr; device const uchar *p2 = nullptr;
    uint l0 = 0u, l1 = 0u, l2 = 0u;
    if (act && stxtReadStr(cfg.s0, r, p0, l0)) {
        if (cfg.op == 8u) {
            bool dOk = stxtReadStr(cfg.s1, r, p1, l1);
            ((device long *)outData)[r] = stxtCountSplitTokens(p0, l0, !dOk, p1, l1);
            ok = true;
        } else if (cfg.op == 9u || cfg.op == 10u) {
            if (stxtReadStr(cfg.s2, r, p2, l2)) {
                bool dOk = stxtReadStr(cfg.s1, r, p1, l1);
                long found = stxtFindSplitPos(p0, l0, !dOk, p1, l1, p2, l2);
                if (cfg.op == 9u) { outData[r] = (found > 0l) ? 1u : 0u; ok = true; }
                else if (found > 0l) { ((device long *)outData)[r] = found; ok = true; }
            }
        } else {
            bool argsOk = (!cfg.hasS1 || stxtReadStr(cfg.s1, r, p1, l1)) &&
                          (!cfg.hasS2 || stxtReadStr(cfg.s2, r, p2, l2));
            uint numIdx = 0u;
            if (argsOk && cfg.hasNum) argsOk = stxtResolveNum(cfg.n0, r, numIdx);
            if (argsOk) {
                ok = true;
                if (cfg.op <= 3u) {
                    if (cfg.hasS2 && l2 > 1u) atomic_fetch_or_explicit(&errCode[0], 2u, memory_order_relaxed);
                    else {
                        bool ci = (cfg.op == 2u || cfg.op == 3u), neg = (cfg.op == 1u || cfg.op == 3u);
                        int mr = stxtMatchSqlLike(p0, l0, p1, l1, cfg.hasS2 != 0u,
                                                  (cfg.hasS2 && l2 == 1u) ? p2[0] : 0u, ci);
                        if (mr == -1) atomic_fetch_or_explicit(&errCode[0], 2u, memory_order_relaxed);
                        else if (mr == -2) atomic_fetch_or_explicit(&errCode[0], 4u, memory_order_relaxed);
                        else outData[r] = neg ? uchar(1 - mr) : uchar(mr);
                    }
                } else if (cfg.op == 4u) {
                    bool m = stxtMatchGlob(p0, l0, p1, l1);
                    outData[r] = (cfg.subArg ? !m : m) ? 1u : 0u;
                } else if (cfg.op == 5u || cfg.op == 6u) {
                    int v = (cfg.op == 6u) ? -1 : 0;
                    if (l0 > 0u) {
                        uint cp = 0u, sz = 1u;
                        v = (p0[0] < 0x80u) ? int(p0[0]) : (stxtDecodeUtf8Strict(p0, 0u, l0, cp, sz) ? int(cp) : -1);
                    }
                    ((device int *)outData)[r] = v;
                } else if (cfg.op == 7u) {
                    ((device ulong *)outData)[r] = stxtDuckDbHash(p0, l0);
                } else if (cfg.op == 11u) {
                    ((device long *)outData)[r] = long(stxtCountPathParts(p0, l0, (cfg.subArg >> 2u) & 3u));
                } else if (cfg.op == 12u) {
                    if (l0 == 0u || l0 != l1) atomic_fetch_or_explicit(&errCode[0], 1u, memory_order_relaxed);
                    else {
                        long diff = 0l;
                        for (uint i = 0u; i < l0; ++i) if (p0[i] != p1[i]) ++diff;
                        ((device long *)outData)[r] = diff;
                    }
                } else if (cfg.op == 13u) {
                    if (l0 == 0u || l1 == 0u) atomic_fetch_or_explicit(&errCode[0], 1u, memory_order_relaxed);
                    else {
                        ulong ma[4] = {0ul,0ul,0ul,0ul}, mb[4] = {0ul,0ul,0ul,0ul};
                        for (uint i = 0u; i < l0; ++i) ma[p0[i] >> 6u] |= (1ul << (p0[i] & 63u));
                        for (uint i = 0u; i < l1; ++i) mb[p1[i] >> 6u] |= (1ul << (p1[i] & 63u));
                        uint inter = 0u, uni = 0u;
                        for (uint w = 0u; w < 4u; ++w) {
                            inter += uint(popcount(ma[w] & mb[w]));
                            uni += uint(popcount(ma[w] | mb[w]));
                        }
                        ((device ulong *)outData)[r] = uni ? f64_div(f64_from_u64(ulong(inter)), f64_from_u64(ulong(uni))).bits : 0ul;
                    }
                } else if (cfg.op == 14u || cfg.op == 15u) {
                    SoftF64 cut = cfg.hasNum ? SoftF64{((device const ulong *)cfg.n0.data)[numIdx]} : SoftF64{0ul};
                    bool unsup = false;
                    ulong res = stxtJaroBits(p0, l0, p1, l1, cfg.op == 15u, cut, unsup);
                    if (unsup) atomic_fetch_or_explicit(&errCode[0], 4u, memory_order_relaxed);
                    else ((device ulong *)outData)[r] = res;
                } else if (cfg.op == 16u) {
                    ulong lo = 0ul, hi = 0ul;
                    stxtMd5FinishWords(p0, l0, lo, hi);
                    if (cfg.subArg == 0u) ((device MetalI128 *)outData)[r] = MetalI128{lo, as_type<long>(hi ^ (1ul << 63u))};
                    else ((device ulong *)outData)[r] = (cfg.subArg == 1u) ? hi : lo;
                }
            }
        }
    }
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(ok)));
    uint nullMask = uint(simd_vote::vote_t(simd_ballot(inRange && !ok)));
    if (lane == 0u) {
        outValidU32[r >> 5u] = halfMask;
        if (nullMask != 0u) atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
    }
}

inline uint stxtIntBaseLenWrite(StrTextNumDesc c, uint idx, uint shift, bool biased, device uchar *dst) {
    ulong lo = 0ul, hi = 0ul; bool is128 = false;
    switch (c.dtype) {
        case 0u: lo = as_type<ulong>(long(((device const char *)c.data)[idx])); break;
        case 1u: lo = as_type<ulong>(long(((device const short *)c.data)[idx])); break;
        case 2u: lo = as_type<ulong>(long(((device const int *)c.data)[idx])); break;
        case 3u: lo = ((device const ulong *)c.data)[idx]; break;
        case 4u: lo = ulong(((device const uchar *)c.data)[idx]); break;
        case 5u: lo = ulong(((device const ushort *)c.data)[idx]); break;
        case 6u: lo = ulong(((device const uint *)c.data)[idx]); break;
        case 7u: lo = ((device const ulong *)c.data)[idx]; break;
        case 12u: {
            MetalI128 v = ((device const MetalI128 *)c.data)[idx];
            lo = v.lo; hi = as_type<ulong>(v.hi) ^ (biased ? (1ul << 63u) : 0ul); is128 = true; break;
        }
        default: break;
    }
    uint mask = (1u << shift) - 1u;
    if (lo == 0ul && (!is128 || hi == 0ul)) { if (dst) dst[0] = uchar('0'); return 1u; }
    uchar tmp[128]; uint n = 0u;
    if (!is128 || hi == 0ul) {
        for (ulong x = lo; x != 0ul; x >>= shift) tmp[n++] = kStxtHexUp[x & ulong(mask)];
    } else {
        ulong x = lo;
        for (uint i = 0u; i < 64u / shift; ++i) { tmp[n++] = kStxtHexUp[x & ulong(mask)]; x >>= shift; }
        for (ulong y = hi; y != 0ul; y >>= shift) tmp[n++] = kStxtHexUp[y & ulong(mask)];
    }
    if (dst) for (uint i = 0u; i < n; ++i) dst[i] = tmp[n - 1u - i];
    return n;
}

inline uint stxtDecompressLenWrite(StrTextNumDesc c, uint idx, bool biased, device uchar *dst) {
    if (c.dtype == 4u) {
        uchar v = ((device const uchar *)c.data)[idx];
        if (v == 0u) return 0u;
        if (dst) dst[0] = uchar(v - 1u);
        return 1u;
    }
    uchar raw[16]; uint w = 0u;
    if (c.dtype == 5u) {
        ushort v = ((device const ushort *)c.data)[idx];
        raw[0] = uchar(v); raw[1] = uchar(v >> 8u); w = 2u;
    } else if (c.dtype == 6u) {
        uint v = ((device const uint *)c.data)[idx];
        for (uint i = 0u; i < 4u; ++i) raw[i] = uchar(v >> (i * 8u));
        w = 4u;
    } else if (c.dtype == 7u) {
        ulong v = ((device const ulong *)c.data)[idx];
        for (uint i = 0u; i < 8u; ++i) raw[i] = uchar(v >> (i * 8u));
        w = 8u;
    } else {
        MetalI128 v = ((device const MetalI128 *)c.data)[idx];
        ulong hi = as_type<ulong>(v.hi) ^ (biased ? (1ul << 63u) : 0ul);
        for (uint i = 0u; i < 8u; ++i) { raw[i] = uchar(v.lo >> (i * 8u)); raw[8u + i] = uchar(hi >> (i * 8u)); }
        w = 16u;
    }
    uint len = (uint(raw[0]) < w) ? uint(raw[0]) : (w - 1u);
    if (dst) for (uint i = 0u; i < len; ++i) dst[i] = raw[w - 1u - i];
    return len;
}

kernel void str_text_gen_pass1(device const ulong *filterBits [[buffer(0)]],
                               device ulong *sizesOut [[buffer(1)]],
                               device uint *outValidU32 [[buffer(2)]],
                               device atomic_uint *anyNullFlag [[buffer(3)]],
                               device atomic_uint *errCode [[buffer(4)]],
                               constant StrTextGenCfg &cfg [[buffer(5)]],
                               uint r [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (r == 0u) sizesOut[cfg.rows] = 0ul;
    bool inRange = (r < cfg.rows);
    bool act = inRange && (!cfg.hasFilter || stxtBit(filterBits, r));
    bool valid = false;
    uint outLen = 0u;
    if (act) {
        if (cfg.op == 13u) {
            long cp = 0l; bool hi = false;
            if (stxtReadInt(cfg.n0, r, cp, hi)) {
                uchar tmp[4];
                if (hi || !stxtEncodeUtf8Cp(cp, tmp, outLen)) atomic_store_explicit(&errCode[0], 3u, memory_order_relaxed);
                else valid = true;
            }
        } else if (cfg.op == 15u || cfg.op == 17u) {
            uint idx = 0u;
            if (stxtResolveNum(cfg.n0, r, idx)) {
                valid = true;
                outLen = (cfg.op == 15u)
                    ? stxtIntBaseLenWrite(cfg.n0, idx, (cfg.subArg & 0xFFu), (cfg.subArg >> 8u) != 0u, nullptr)
                    : stxtDecompressLenWrite(cfg.n0, idx, cfg.subArg != 0u, nullptr);
            }
        } else if (cfg.op == 16u) {
            long num = 0l, rad = 10l, ml = 0l; bool nh = false, rh = false, mh = false;
            if (stxtReadInt(cfg.n0, r, num, nh) && stxtReadInt(cfg.n1, r, rad, rh) &&
                (!cfg.hasN2 || stxtReadInt(cfg.n2, r, ml, mh))) {
                if (nh || rh || mh || num < 0l || rad < 2l || rad > 36l || ml < 0l || ml > 64l) {
                    atomic_store_explicit(&errCode[0], 3u, memory_order_relaxed);
                } else {
                    uint nd = 0u; ulong v = ulong(num), rr = ulong(rad);
                    do { ++nd; v /= rr; } while (v > 0ul);
                    outLen = max(uint(ml), nd);
                    valid = true;
                }
            }
        } else {
            device const uchar *sp = nullptr; device const uchar *s1p = nullptr; device const uchar *s2p = nullptr;
            uint sl = 0u, s1l = 0u, s2l = 0u;
            long req = 0l; bool rHi = false;
            bool okIn = stxtReadStr(cfg.s0, r, sp, sl) &&
                        (!cfg.hasS1 || stxtReadStr(cfg.s1, r, s1p, s1l)) &&
                        (!cfg.hasS2 || stxtReadStr(cfg.s2, r, s2p, s2l)) &&
                        (!cfg.hasN0 || stxtReadInt(cfg.n0, r, req, rHi));
            if (okIn) {
                valid = true;
                if (cfg.op == 0u) {
                    if (sl == 0u || s1l == 0u) outLen = sl;
                    else {
                        ulong acc = 0ul; uint pos = 0u;
                        while (pos + s1l <= sl) {
                            int h = stxtFindNeedle(sp + pos, sl - pos, s1p, s1l);
                            if (h < 0) break;
                            acc += ulong(h) + ulong(s2l); pos += uint(h) + s1l;
                        }
                        acc += ulong(sl - pos);
                        if (acc > 0xFFFFFFFEul) atomic_store_explicit(&errCode[0], 200u, memory_order_relaxed);
                        else outLen = uint(acc);
                    }
                } else if (cfg.op == 1u) {
                    if (sl == 0u || s1l == 0u) outLen = sl;
                    else {
                        ulong acc = 0ul;
                        for (uint i = 0u; i < sl; ) {
                            uint st = 1u, ro = 0u, rl = 0u;
                            uchar a = stxtTranslateLookup(stxtDecodeUtf8Loose(sp, i, sl, st), s1p, s1l, s2p, s2l, ro, rl);
                            acc += (a == 0u) ? ulong(st) : ((a == 1u) ? ulong(rl) : 0ul);
                            i += st;
                        }
                        if (acc > 0xFFFFFFFEul) atomic_store_explicit(&errCode[0], 200u, memory_order_relaxed);
                        else outLen = uint(acc);
                    }
                } else if (cfg.op == 2u || cfg.op == 3u) {
                    if (!rHi && req <= 0l) outLen = 0u;
                    else {
                        ulong tgt = rHi ? 0x7FFFFFFFFFFFFFFFul : ulong(req);
                        uint sBytes = 0u; ulong sCps = 0ul;
                        stxtPadCountUtf8(tgt, sp, sl, sBytes, sCps);
                        ulong need = tgt - sCps;
                        if (need == 0ul) outLen = sBytes;
                        else if (s1l == 0u) atomic_store_explicit(&errCode[0], 3u, memory_order_relaxed);
                        else {
                            ulong pCps = 0ul;
                            for (uint i = 0u; i < s1l; ) { uint st = 1u; (void)stxtDecodeUtf8Loose(s1p, i, s1l, st); i += st; ++pCps; }
                            ulong reps = need / pCps; uint remB = 0u; ulong ign = 0ul;
                            stxtPadCountUtf8(need % pCps, s1p, s1l, remB, ign);
                            if (reps > 0xFFFFFFFEul / ulong(s1l) || reps * ulong(s1l) + ulong(remB) > 0xFFFFFFFEul - ulong(sBytes))
                                atomic_store_explicit(&errCode[0], 200u, memory_order_relaxed);
                            else outLen = sBytes + uint(reps * ulong(s1l) + ulong(remB));
                        }
                    }
                } else if (cfg.op == 4u) {
                    if (sl > 0x7FFFFFFFu) atomic_store_explicit(&errCode[0], 200u, memory_order_relaxed);
                    else outLen = sl << 1u;
                } else if (cfg.op == 5u) {
                    bool bad = false;
                    for (uint i = 0u; i < sl; ++i) if (stxtHexNib(sp[i]) < 0) { bad = true; break; }
                    if (bad) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                    else outLen = (sl + 1u) >> 1u;
                } else if (cfg.op == 6u) {
                    ulong n = sl ? (((ulong(sl) + 2ul) / 3ul) * 4ul) : 0ul;
                    if (n > 0xFFFFFFFEul) atomic_store_explicit(&errCode[0], 200u, memory_order_relaxed);
                    else outLen = uint(n);
                } else if (cfg.op == 7u) {
                    if (sl > 0u) {
                        if ((sl & 3u) != 0u) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                        else {
                            uint pad = (sp[sl - 1u] == uchar('=')) ? 1u : 0u;
                            if (sl >= 2u && sp[sl - 2u] == uchar('=')) ++pad;
                            bool bad = false;
                            for (uint i = 0u; i < sl - pad; ++i) if (stxtB64Val(sp[i]) < 0) { bad = true; break; }
                            if (bad) atomic_store_explicit(&errCode[0], 2u, memory_order_relaxed);
                            else outLen = (sl >> 2u) * 3u - pad;
                        }
                    }
                } else if (cfg.op == 8u) {
                    ulong n = 0ul;
                    for (uint i = 0u; i < sl; ++i) n += stxtIsUrlUnreserved(sp[i]) ? 1ul : 3ul;
                    if (n > 0xFFFFFFFEul) atomic_store_explicit(&errCode[0], 200u, memory_order_relaxed);
                    else outLen = uint(n);
                } else if (cfg.op == 9u) {
                    uint n = 0u, need = 0u; uchar lead = 0u; bool bad = false;
                    for (uint i = 0u; i < sl; ++i) {
                        uchar db = sp[i];
                        if (db == uchar('%') && i + 2u < sl) {
                            int h = stxtHexNib(sp[i + 1u]), l = stxtHexNib(sp[i + 2u]);
                            if (h >= 0 && l >= 0) { db = uchar((h << 4) | l); i += 2u; }
                        }
                        if (!stxtFeedUtf8(db, need, lead)) { bad = true; break; }
                        ++n;
                    }
                    if (bad || need != 0u) atomic_store_explicit(&errCode[0], 5u, memory_order_relaxed);
                    else outLen = n;
                } else if (cfg.op == 10u) {
                    uint need = 0u; uchar lead = 0u; bool bad = false;
                    for (uint i = 0u; i < sl; ++i) if (!stxtFeedUtf8(sp[i], need, lead)) { bad = true; break; }
                    if (bad || need != 0u) atomic_store_explicit(&errCode[0], 6u, memory_order_relaxed);
                    else outLen = sl;
                } else if (cfg.op == 11u) {
                    ulong n = 0ul;
                    for (uint i = 0u; i < sl; ++i) n += stxtNeedsQuoteMeta(sp[i]) ? 2ul : 1ul;
                    if (n > 0xFFFFFFFEul) atomic_store_explicit(&errCode[0], 200u, memory_order_relaxed);
                    else outLen = uint(n);
                } else if (cfg.op == 12u) {
                    bool bad = false;
                    for (uint i = 0u; i < sl; ++i) if (sp[i] != uchar('0') && sp[i] != uchar('1')) { bad = true; break; }
                    if (bad) atomic_store_explicit(&errCode[0], 3u, memory_order_relaxed);
                    else outLen = (sl + 7u) >> 3u;
                } else if (cfg.op == 14u) {
                    outLen = 32u;
                }
            }
        }
    }
    if (inRange) sizesOut[r] = valid ? ulong(outLen) : 0ul;
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(valid)));
    uint nullMask = uint(simd_vote::vote_t(simd_ballot(inRange && !valid)));
    if (lane == 0u) {
        outValidU32[r >> 5u] = halfMask;
        if (nullMask != 0u) atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
    }
}

kernel void str_text_gen_pass2(device const ulong *starts [[buffer(0)]],
                               device const uint *lens [[buffer(1)]],
                               device uchar *outChars [[buffer(2)]],
                               constant StrTextGenCfg &cfg [[buffer(3)]],
                               uint r [[thread_position_in_grid]]) {
    if (r >= cfg.rows) return;
    uint outLen = lens[r];
    if (outLen == 0u) return;
    device uchar *dp = outChars + starts[r];
    if (cfg.op == 13u) {
        long cp = 0l; bool hi = false; (void)stxtReadInt(cfg.n0, r, cp, hi);
        uchar tmp[4]; uint n = 0u; (void)stxtEncodeUtf8Cp(cp, tmp, n);
        for (uint i = 0u; i < n; ++i) dp[i] = tmp[i];
        return;
    }
    if (cfg.op == 15u || cfg.op == 17u) {
        uint idx = 0u; (void)stxtResolveNum(cfg.n0, r, idx);
        if (cfg.op == 15u) (void)stxtIntBaseLenWrite(cfg.n0, idx, (cfg.subArg & 0xFFu), (cfg.subArg >> 8u) != 0u, dp);
        else (void)stxtDecompressLenWrite(cfg.n0, idx, cfg.subArg != 0u, dp);
        return;
    }
    if (cfg.op == 16u) {
        long num = 0l, rad = 10l, ml = 0l; bool nh = false, rh = false, mh = false;
        (void)stxtReadInt(cfg.n0, r, num, nh); (void)stxtReadInt(cfg.n1, r, rad, rh);
        if (cfg.hasN2) (void)stxtReadInt(cfg.n2, r, ml, mh);
        uchar rev[68]; uint nd = 0u; ulong v = ulong(num), rr = ulong(rad);
        do { rev[nd++] = kStxtBase36[v % rr]; v /= rr; } while (v > 0ul);
        uint pad = (outLen > nd) ? (outLen - nd) : 0u;
        for (uint i = 0u; i < pad; ++i) dp[i] = uchar('0');
        for (uint i = 0u; i < nd; ++i) dp[pad + i] = rev[nd - 1u - i];
        return;
    }
    device const uchar *sp = nullptr; device const uchar *s1p = nullptr; device const uchar *s2p = nullptr;
    uint sl = 0u, s1l = 0u, s2l = 0u;
    (void)stxtReadStr(cfg.s0, r, sp, sl);
    if (cfg.hasS1) (void)stxtReadStr(cfg.s1, r, s1p, s1l);
    if (cfg.hasS2) (void)stxtReadStr(cfg.s2, r, s2p, s2l);
    if (cfg.op == 0u) {
        if (s1l == 0u) { for (uint i = 0u; i < sl; ++i) dp[i] = sp[i]; return; }
        uint pos = 0u, o = 0u;
        while (pos + s1l <= sl) {
            int h = stxtFindNeedle(sp + pos, sl - pos, s1p, s1l);
            if (h < 0) break;
            for (uint i = 0u; i < uint(h); ++i) dp[o++] = sp[pos + i];
            for (uint i = 0u; i < s2l; ++i) dp[o++] = s2p[i];
            pos += uint(h) + s1l;
        }
        while (pos < sl) dp[o++] = sp[pos++];
    } else if (cfg.op == 1u) {
        if (s1l == 0u) { for (uint i = 0u; i < sl; ++i) dp[i] = sp[i]; return; }
        uint o = 0u;
        for (uint i = 0u; i < sl; ) {
            uint st = 1u, ro = 0u, rl = 0u;
            uchar a = stxtTranslateLookup(stxtDecodeUtf8Loose(sp, i, sl, st), s1p, s1l, s2p, s2l, ro, rl);
            if (a == 0u) { for (uint k = 0u; k < st; ++k) dp[o++] = sp[i + k]; }
            else if (a == 1u) { for (uint k = 0u; k < rl; ++k) dp[o++] = s2p[ro + k]; }
            i += st;
        }
    } else if (cfg.op == 2u || cfg.op == 3u) {
        long req = 0l; bool rHi = false; (void)stxtReadInt(cfg.n0, r, req, rHi);
        ulong tgt = rHi ? 0x7FFFFFFFFFFFFFFFul : ulong(req);
        uint sBytes = 0u; ulong sCps = 0ul;
        stxtPadCountUtf8(tgt, sp, sl, sBytes, sCps);
        ulong need = tgt - sCps;
        uint o = 0u;
        if (cfg.op == 3u) { for (uint i = 0u; i < sBytes; ++i) dp[o++] = sp[i]; }
        if (need > 0ul && s1l > 0u) {
            ulong pCps = 0ul;
            for (uint i = 0u; i < s1l; ) { uint st = 1u; (void)stxtDecodeUtf8Loose(s1p, i, s1l, st); i += st; ++pCps; }
            ulong reps = need / pCps; uint remB = 0u; ulong ign = 0ul;
            stxtPadCountUtf8(need % pCps, s1p, s1l, remB, ign);
            for (ulong k = 0ul; k < reps; ++k) for (uint j = 0u; j < s1l; ++j) dp[o++] = s1p[j];
            for (uint j = 0u; j < remB; ++j) dp[o++] = s1p[j];
        }
        if (cfg.op == 2u) { for (uint i = 0u; i < sBytes; ++i) dp[o++] = sp[i]; }
    } else if (cfg.op == 4u) {
        for (uint i = 0u; i < sl; ++i) { dp[i << 1u] = kStxtHexUp[sp[i] >> 4u]; dp[(i << 1u) | 1u] = kStxtHexUp[sp[i] & 15u]; }
    } else if (cfg.op == 5u) {
        uint pos = 0u, o = 0u;
        if ((sl & 1u) != 0u) { dp[o++] = uchar(stxtHexNib(sp[0])); pos = 1u; }
        for (; pos < sl; pos += 2u) dp[o++] = uchar((stxtHexNib(sp[pos]) << 4) | stxtHexNib(sp[pos + 1u]));
    } else if (cfg.op == 6u) {
        uint i = 0u, o = 0u;
        for (; i + 3u <= sl; i += 3u) {
            uint v = (uint(sp[i]) << 16u) | (uint(sp[i + 1u]) << 8u) | uint(sp[i + 2u]);
            dp[o++] = kStxtB64[(v >> 18u) & 63u]; dp[o++] = kStxtB64[(v >> 12u) & 63u];
            dp[o++] = kStxtB64[(v >> 6u) & 63u];  dp[o++] = kStxtB64[v & 63u];
        }
        uint rem = sl - i;
        if (rem != 0u) {
            uint v = (uint(sp[i]) << 16u) | ((rem == 2u) ? (uint(sp[i + 1u]) << 8u) : 0u);
            dp[o++] = kStxtB64[(v >> 18u) & 63u]; dp[o++] = kStxtB64[(v >> 12u) & 63u];
            dp[o++] = (rem == 2u) ? kStxtB64[(v >> 6u) & 63u] : uchar('='); dp[o++] = uchar('=');
        }
    } else if (cfg.op == 7u) {
        for (uint i = 0u, o = 0u; i < sl; i += 4u) {
            uint a = uint(stxtB64Val(sp[i])), b = uint(stxtB64Val(sp[i + 1u]));
            dp[o++] = uchar((a << 2u) | (b >> 4u));
            if (sp[i + 2u] != uchar('=')) {
                uint c = uint(stxtB64Val(sp[i + 2u]));
                dp[o++] = uchar(((b & 15u) << 4u) | (c >> 2u));
                if (sp[i + 3u] != uchar('=')) dp[o++] = uchar(((c & 3u) << 6u) | uint(stxtB64Val(sp[i + 3u])));
            }
        }
    } else if (cfg.op == 8u) {
        for (uint i = 0u, o = 0u; i < sl; ++i) {
            if (stxtIsUrlUnreserved(sp[i])) dp[o++] = sp[i];
            else { dp[o++] = uchar('%'); dp[o++] = kStxtHexUp[sp[i] >> 4u]; dp[o++] = kStxtHexUp[sp[i] & 15u]; }
        }
    } else if (cfg.op == 9u) {
        for (uint i = 0u, o = 0u; i < sl; ++i) {
            if (sp[i] == uchar('%') && i + 2u < sl) {
                int h = stxtHexNib(sp[i + 1u]), l = stxtHexNib(sp[i + 2u]);
                if (h >= 0 && l >= 0) { dp[o++] = uchar((h << 4) | l); i += 2u; continue; }
            }
            dp[o++] = sp[i];
        }
    } else if (cfg.op == 10u) {
        for (uint i = 0u; i < sl; ++i) dp[i] = sp[i];
    } else if (cfg.op == 11u) {
        for (uint i = 0u, o = 0u; i < sl; ++i) { if (stxtNeedsQuoteMeta(sp[i])) dp[o++] = uchar('\\'); dp[o++] = sp[i]; }
    } else if (cfg.op == 12u) {
        uint o = 0u, i = 0u, rem = sl & 7u;
        if (rem != 0u) { uchar b = 0u; for (uint k = 0u; k < rem; ++k) b = uchar((b << 1u) | uint(sp[i++] == uchar('1'))); dp[o++] = b; }
        while (i + 8u <= sl) { uchar b = 0u; for (uint k = 0u; k < 8u; ++k) b = uchar((b << 1u) | uint(sp[i++] == uchar('1'))); dp[o++] = b; }
    } else if (cfg.op == 14u) {
        ulong lo = 0ul, hi = 0ul;
        stxtMd5FinishWords(sp, sl, lo, hi);
        for (uint i = 0u; i < 8u; ++i) {
            uchar b0 = uchar((lo >> (i << 3u)) & 0xFFul);
            uchar b1 = uchar((hi >> (i << 3u)) & 0xFFul);
            dp[i * 2u] = kStxtHexLo[b0 >> 4u]; dp[i * 2u + 1u] = kStxtHexLo[b0 & 15u];
            dp[16u + i * 2u] = kStxtHexLo[b1 >> 4u]; dp[16u + i * 2u + 1u] = kStxtHexLo[b1 & 15u];
        }
    }
}

// ============================================================================
// Dynamic Temporal/Cast Base Helpers, Parse-Scalar & Format-Varchar Shaders
// (metal_string_dyn_fmt_temp.mm -> Metal GPU; shared with strings_fast.metal)
// ============================================================================
constant long kSftI64Max = 9223372036854775807l;
constant long kSftI64Min = (-9223372036854775807l - 1l);
constant long kSftUsPerSec = 1000000l;
constant long kSftUsPerMin = 60000000l;
constant long kSftUsPerHour = 3600000000l;
constant long kSftUsPerDay = 86400000000l;

inline void sftUnpackInterval(MetalI128 iv, thread long &mo, thread long &da, thread long &mi) {
    long up = long(as_type<ulong>(iv.hi) >> 32u);
    mo = (iv.hi < 0l) ? (up - 4294967296l) : up;
    da = long(uint(iv.hi)) - 2147483648l;
    mi = (iv.lo >= (1ul << 63u)) ? long(iv.lo - (1ul << 63u)) : (kSftI64Min + long(iv.lo));
}

inline long sftLoadI64(StrTextNumDesc c, uint idx) {
    switch (c.dtype) {
        case 0u: return long(((device const char *)c.data)[idx]);
        case 1u: return long(((device const short *)c.data)[idx]);
        case 2u: return long(((device const int *)c.data)[idx]);
        case 3u: return ((device const long *)c.data)[idx];
        case 4u: return long(((device const uchar *)c.data)[idx]);
        case 5u: return long(((device const ushort *)c.data)[idx]);
        case 6u: return long(((device const uint *)c.data)[idx]);
        default: return as_type<long>(((device const ulong *)c.data)[idx]);
    }
}

inline MetalI128 sftLoadI128(StrTextNumDesc c, uint idx) {
    if (c.dtype == 12u) return ((device const MetalI128 *)c.data)[idx];
    if (c.dtype == 7u) return i128_from_u64(((device const ulong *)c.data)[idx]);
    return i128_from_i64(sftLoadI64(c, idx));
}

inline bool sftIsSpace(uchar c) {
    return c == uchar(' ') || c == uchar('\t') || c == uchar('\n') ||
           c == uchar('\r') || c == uchar('\v') || c == uchar('\f');
}

struct StrFtParseCfg {
    uint rows;
    uint op;
    uint tryMode;
    uint hasFilter;
    StrTextColDesc src;
    ulong byteCount;
};

struct StrFtFmtCfg {
    uint rows;
    uint op;
    uint tryMode;
    uint hasFilter;
    StrTextColDesc srcStr;
    StrTextNumDesc srcNum;
};

inline bool sftReadStrChecked(StrTextColDesc c, uint row, ulong byteCount,
                              device const uchar * thread &ptrOut, thread uint &lenOut,
                              thread bool &invalidOut) {
    invalidOut = false;
    if (c.isConstNull) return false;
    uint r = c.isScalar ? 0u : row;
    if (c.hasIndexed) {
        int m = ((device const int *)c.indexedIds)[r];
        if (m < 0) return false;
        r = uint(m);
    }
    if (c.valid && !stxtBit((device const ulong *)c.valid, r)) return false;
    uint entry = r;
    if (c.isDict) {
        uint code = ((device const uint *)c.codes)[r];
        if (code == 0xFFFFFFFFu || code >= c.dictCard) return false;
        if (c.dictValid && !stxtBit((device const ulong *)c.dictValid, code)) return false;
        entry = code;
    }
    device const uint *offs = (device const uint *)c.offs;
    uint off = offs[entry];
    uint len = c.lens ? ((device const uint *)c.lens)[entry] : (offs[entry + 1u] - off);
    if (ulong(off) > byteCount || ulong(len) > byteCount - ulong(off) || (len > 0u && !c.data)) {
        invalidOut = true;
        return false;
    }
    ptrOut = (len > 0u) ? ((device const uchar *)c.data + off) : nullptr;
    lenOut = len;
    return true;
}

kernel void str_ft_parse_scalar(device const ulong *filterBits [[buffer(0)]],
                                device uchar *outData [[buffer(1)]],
                                device uint *outValidU32 [[buffer(2)]],
                                device atomic_uint *anyNullFlag [[buffer(3)]],
                                device atomic_uint *errCode [[buffer(4)]],
                                constant StrFtParseCfg &cfg [[buffer(5)]],
                                uint r [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    bool inRange = (r < cfg.rows);
    bool act = inRange && (!cfg.hasFilter || stxtBit(filterBits, r));
    bool ok = false;
    uchar boolVal = 0u;
    device const uchar *sp = nullptr; uint sl = 0u;
    bool invalid = false;
    bool present = act && ((cfg.op == 3u) ? sftReadStrChecked(cfg.src, r, cfg.byteCount, sp, sl, invalid)
                                          : stxtReadStr(cfg.src, r, sp, sl));
    if (invalid) atomic_fetch_or_explicit(&errCode[0], 1u, memory_order_relaxed);
    if (present) {
        if (cfg.op == 0u) {
            if (sl > 0u) {
                uint st = 0u, en = sl;
                bool bracesOk = true;
                if (sp[0] == uchar('{')) { if (sp[sl - 1u] != uchar('}')) bracesOk = false; else { st = 1u; en = sl - 1u; } }
                ulong up = 0ul, lo = 0ul; uint cnt = 0u; bool bad = !bracesOk;
                for (uint i = st; !bad && i < en; ++i) {
                    if (sp[i] == uchar('-')) continue;
                    int hv = stxtHexNib(sp[i]);
                    if (cnt >= 32u || hv < 0) { bad = true; break; }
                    if (cnt < 16u) up = (up << 4u) | ulong(hv); else lo = (lo << 4u) | ulong(hv);
                    ++cnt;
                }
                if (!bad && cnt == 32u) { ((device MetalI128 *)outData)[r] = MetalI128{lo, as_type<long>(up ^ (1ul << 63u))}; ok = true; }
            }
            if (!ok && !cfg.tryMode) atomic_store_explicit(&errCode[0], 7u, memory_order_relaxed);
        } else if (cfg.op == 1u) {
            uint i = 0u, en = sl;
            while (i < en && sftIsSpace(sp[i])) ++i;
            while (en > i && sftIsSpace(sp[en - 1u])) --en;
            if (i < en) {
                if (sp[i] == uchar('-')) {
                    ++i; bool allZ = (i < en);
                    for (; allZ && i < en; ++i) if (sp[i] != uchar('0')) allZ = false;
                    if (allZ) { ((device MetalI128 *)outData)[r] = MetalI128{0ul, as_type<long>(1ul << 63u)}; ok = true; }
                } else {
                    if (sp[i] == uchar('+')) ++i;
                    if (i < en) {
                        MetalI128 acc = i128_from_u64(0ul); bool anyD = false, bad = false;
                        while (i < en) {
                            if (sp[i] < uchar('0') || sp[i] > uchar('9')) { bad = true; break; }
                            anyD = true; uint d = uint(sp[i++] - uchar('0'));
                            bool o1 = false, o2 = false;
                            acc = u128_mul(acc, i128_from_u64(10ul), o1);
                            acc = u128_add(acc, i128_from_u64(ulong(d)), o2);
                            if (o1 || o2) { bad = true; break; }
                            if (i < en && sp[i] == uchar('_')) { ++i; if (i >= en || sp[i] < uchar('0') || sp[i] > uchar('9')) { bad = true; break; } }
                        }
                        if (!bad && anyD) { ((device MetalI128 *)outData)[r] = MetalI128{acc.lo, as_type<long>(as_type<ulong>(acc.hi) ^ (1ul << 63u))}; ok = true; }
                    }
                }
            }
            if (!ok && !cfg.tryMode) atomic_store_explicit(&errCode[0], 7u, memory_order_relaxed);
        } else if (cfg.op == 2u) {
            uchar raw[16]; for (uint k = 0u; k < 16u; ++k) raw[k] = 0u;
            uint cl = min(sl, 15u); raw[0] = uchar(cl);
            for (uint k = 0u; k < cl; ++k) raw[15u - k] = sp[k];
            ulong lo = 0ul, hi = 0ul;
            for (uint k = 0u; k < 8u; ++k) { lo |= ulong(raw[k]) << (k * 8u); hi |= ulong(raw[8u + k]) << (k * 8u); }
            ((device MetalI128 *)outData)[r] = MetalI128{lo, as_type<long>(hi)}; ok = true;
        } else if (cfg.op == 3u) {
            if (sl == 1u) {
                uchar c = stxtFold(sp[0]);
                if (c == uchar('t') || c == uchar('y') || c == uchar('1')) { boolVal = 1u; ok = true; }
                else if (c == uchar('f') || c == uchar('n') || c == uchar('0')) { boolVal = 0u; ok = true; }
            } else if (sl == 2u && stxtFold(sp[0]) == uchar('n') && stxtFold(sp[1]) == uchar('o')) { boolVal = 0u; ok = true; }
            else if (sl == 3u && stxtFold(sp[0]) == uchar('y') && stxtFold(sp[1]) == uchar('e') && stxtFold(sp[2]) == uchar('s')) { boolVal = 1u; ok = true; }
            else if (sl == 4u && stxtFold(sp[0]) == uchar('t') && stxtFold(sp[1]) == uchar('r') && stxtFold(sp[2]) == uchar('u') && stxtFold(sp[3]) == uchar('e')) { boolVal = 1u; ok = true; }
            else if (sl == 5u && stxtFold(sp[0]) == uchar('f') && stxtFold(sp[1]) == uchar('a') && stxtFold(sp[2]) == uchar('l') && stxtFold(sp[3]) == uchar('s') && stxtFold(sp[4]) == uchar('e')) { boolVal = 0u; ok = true; }
        }
    }
    if (inRange && cfg.op == 3u) outData[r] = ok ? boolVal : 0u;
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(ok)));
    uint nullMask = uint(simd_vote::vote_t(simd_ballot(inRange && !ok)));
    if (lane == 0u) {
        outValidU32[r >> 5u] = halfMask;
        if (nullMask != 0u) atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
    }
}

inline void sftAppendI64(long v, thread uchar *buf, thread uint &len) {
    ulong u = as_type<ulong>(v);
    if (v < 0l) { buf[len++] = uchar('-'); u = as_type<ulong>(-(v + 1l)) + 1ul; }
    uchar rev[24]; uint nd = 0u;
    do { rev[nd++] = uchar('0' + uint(u % 10ul)); u /= 10ul; } while (u > 0ul);
    for (uint i = 0u; i < nd; ++i) buf[len++] = rev[nd - 1u - i];
}
inline void sftAppendWord(int val, uint kind, thread uchar *buf, thread uint &len) {
    if (val == 0) return;
    if (len != 0u) buf[len++] = uchar(' ');
    sftAppendI64(long(val), buf, len);
    buf[len++] = uchar(' ');
    if (kind == 0u) { buf[len++] = uchar('y'); buf[len++] = uchar('e'); buf[len++] = uchar('a'); buf[len++] = uchar('r'); }
    else if (kind == 1u) { buf[len++] = uchar('m'); buf[len++] = uchar('o'); buf[len++] = uchar('n'); buf[len++] = uchar('t'); buf[len++] = uchar('h'); }
    else { buf[len++] = uchar('d'); buf[len++] = uchar('a'); buf[len++] = uchar('y'); }
    if (val != 1 && val != -1) buf[len++] = uchar('s');
}
inline uint sftFormatInterval(MetalI128 packed, thread uchar *buf) {
    long mo64 = 0l, da64 = 0l, micros = 0l;
    sftUnpackInterval(packed, mo64, da64, micros);
    int moTot = int(mo64), days = int(da64); uint len = 0u;
    if (moTot != 0) { int yrs = moTot / 12, mos = moTot - yrs * 12; sftAppendWord(yrs, 0u, buf, len); sftAppendWord(mos, 1u, buf, len); }
    if (days != 0) sftAppendWord(days, 2u, buf, len);
    if (micros != 0l) {
        if (len != 0u) buf[len++] = uchar(' ');
        long m = micros;
        if (m < 0l) buf[len++] = uchar('-'); else m = -m;
        long hr = -(m / kSftUsPerHour); m += hr * kSftUsPerHour;
        long mn = -(m / kSftUsPerMin);  m += mn * kSftUsPerMin;
        long sc = -(m / kSftUsPerSec);  m += sc * kSftUsPerSec;
        long us = -m;
        if (hr < 10l) buf[len++] = uchar('0');
        sftAppendI64(hr, buf, len);
        buf[len++] = uchar(':'); buf[len++] = uchar('0' + uint(mn / 10l)); buf[len++] = uchar('0' + uint(mn % 10l));
        buf[len++] = uchar(':'); buf[len++] = uchar('0' + uint(sc / 10l)); buf[len++] = uchar('0' + uint(sc % 10l));
        if (us != 0l) {
            buf[len++] = uchar('.');
            uchar frac[6]; long u = us;
            for (int k = 5; k >= 0; --k) { frac[k] = uchar('0' + uint(u % 10l)); u /= 10l; }
            uint flen = 6u; while (flen > 0u && frac[flen - 1u] == uchar('0')) --flen;
            for (uint k = 0u; k < flen; ++k) buf[len++] = frac[k];
        }
    } else if (len == 0u) {
        buf[0]=uchar('0'); buf[1]=uchar('0'); buf[2]=uchar(':'); buf[3]=uchar('0');
        buf[4]=uchar('0'); buf[5]=uchar(':'); buf[6]=uchar('0'); buf[7]=uchar('0'); len = 8u;
    }
    return len;
}

kernel void str_ft_fmt_pass1(device const ulong *filterBits [[buffer(0)]],
                             device ulong *sizesOut [[buffer(1)]],
                             device uint *outValidU32 [[buffer(2)]],
                             device atomic_uint *anyNullFlag [[buffer(3)]],
                             device atomic_uint *errCode [[buffer(4)]],
                             constant StrFtFmtCfg &cfg [[buffer(5)]],
                             uint r [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (r == 0u) sizesOut[cfg.rows] = 0ul;
    bool inRange = (r < cfg.rows);
    bool act = inRange && (!cfg.hasFilter || stxtBit(filterBits, r));
    bool valid = false; uint outLen = 0u;
    if (act) {
        if (cfg.op == 0u) {
            uint s0 = 0u;
            if (stxtResolveNum(cfg.srcNum, r, s0)) {
                uchar tmp[96]; outLen = sftFormatInterval(((device const MetalI128 *)cfg.srcNum.data)[s0], tmp); valid = true;
            }
        } else {
            device const uchar *sp = nullptr; uint sl = 0u;
            if (stxtReadStr(cfg.srcStr, r, sp, sl)) {
                bool okB = true; uint n = 0u;
                for (uint i = 0u; i < sl; ++i) {
                    if (sp[i] == uchar('\\')) {
                        if (i + 3u >= sl || sp[i + 1u] != uchar('x') || stxtHexNib(sp[i + 2u]) < 0 || stxtHexNib(sp[i + 3u]) < 0) { okB = false; break; }
                        ++n; i += 3u;
                    } else if (sp[i] <= 127u) ++n;
                    else { okB = false; break; }
                }
                if (okB) { outLen = n; valid = true; }
                else if (!cfg.tryMode) atomic_store_explicit(&errCode[0], 7u, memory_order_relaxed);
            }
        }
    }
    if (inRange) sizesOut[r] = valid ? ulong(outLen) : 0ul;
    uint halfMask = uint(simd_vote::vote_t(simd_ballot(valid)));
    uint nullMask = uint(simd_vote::vote_t(simd_ballot(inRange && !valid)));
    if (lane == 0u) {
        outValidU32[r >> 5u] = halfMask;
        if (nullMask != 0u) atomic_store_explicit(&anyNullFlag[0], 1u, memory_order_relaxed);
    }
}

kernel void str_ft_fmt_pass2(device const ulong *starts [[buffer(0)]],
                             device const uint *lens [[buffer(1)]],
                             device uchar *outChars [[buffer(2)]],
                             constant StrFtFmtCfg &cfg [[buffer(3)]],
                             uint r [[thread_position_in_grid]]) {
    if (r >= cfg.rows) return;
    uint len = lens[r];
    if (len == 0u) return;
    device uchar *dp = outChars + starts[r];
    if (cfg.op == 0u) {
        uint s0 = 0u; (void)stxtResolveNum(cfg.srcNum, r, s0);
        uchar tmp[96]; uint n = sftFormatInterval(((device const MetalI128 *)cfg.srcNum.data)[s0], tmp);
        for (uint i = 0u; i < n; ++i) dp[i] = tmp[i];
    } else {
        device const uchar *sp = nullptr; uint sl = 0u; (void)stxtReadStr(cfg.srcStr, r, sp, sl);
        uint o = 0u;
        for (uint i = 0u; i < sl; ++i) {
            if (sp[i] == uchar('\\')) { dp[o++] = uchar((stxtHexNib(sp[i + 2u]) << 4) | stxtHexNib(sp[i + 3u])); i += 3u; }
            else dp[o++] = sp[i];
        }
    }
}
