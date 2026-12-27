struct WinArgs {
    uint count, func, frame, width, outputWidth, type, hasDefault, filterEnabled;
    long shift;
    ulong fallback;
    uint startKind, endKind, excludeKind, floatOffset, orderType, orderWidth, orderFlags, reserved;
    ulong startOffset, endOffset, avgScaleBits;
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

// Mirror the binary64 conversion of the signed sum used by Apple DuckDB.
inline SoftF64 win_integer_average(MetalI128 total, uint seen, ulong scaleBits) {
    SoftF64 numerator = total.hi == -1L
        ? f64_sub(SoftF64{f64_from_u64(~total.lo).bits | sf64_sign}, f64_from_u64(1ul))
        : f64_add(f64_from_u64(total.lo), f64_mul(f64_from_i64(total.hi), SoftF64{0x43f0000000000000ul}));
    SoftF64 count = f64_from_u64(seen);
    return f64_div(numerator, scaleBits ? f64_mul(count, SoftF64{scaleBits}) : count);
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
    bool integerAvg = func == 7 && cfg.type < 8;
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
                if (func == 5 || integerAvg) total = i128_add(total, cfg.type < 4 ? i128_from_i64(number) : i128_from_u64(raw));
                else {
                    SoftF64 value = cfg.type == 9 ? SoftF64{raw} : cfg.type == 8 ? f64_from_f32(as_type<float>(uint(raw))) :
                                    cfg.type < 4 ? f64_from_i64(number) : f64_from_u64(raw);
                    sum = f64_add(sum, value);
                }
            }
            present = seen || func == 10 || func == 11;
            if (func == 5) { bits = total.lo; high = ulong(total.hi); }
            else if (integerAvg && seen) bits = win_integer_average(total, seen, cfg.avgScaleBits).bits;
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

// ============================================================================
// Hash-Partitioned L2-Resident Window Ranking (ROW_NUMBER / RANK / DENSE_RANK)
// Eliminates full 64-bit multi-pass radix sorting on high-cardinality PARTITION BY!
// ============================================================================
struct WinPartCfg {
    ulong pData, pValid;
    ulong oData, oValid;
    uint rows;
    uint pDtype;
    uint oDtype;
    uint hasOrder;
    uint orderFlags;     // bit0=DESC, bit1=NULLS_LAST
    uint winFunc;        // 0=ROW_NUMBER, 1=RANK, 2=DENSE_RANK
    uint numParts;       // 256
    uint numHistBlocks;  // <= 256
    uint htCap;          // 16384 per worker (64 KB L2!)
    uint numWorkers;     // 20
    uint pad0, pad1;
};

struct WinPartTuple {
    ulong pKey;
    ulong oKey;
    uint rowId;
    uint flags; // bit0=pNull, bit1=oNull
};

inline bool winBit(ulong addr, uint row) {
    if (addr == 0ul) return true;
    device const ulong *bits = (device const ulong *)addr;
    return ((bits[row >> 6u] >> (row & 63u)) & 1ul) != 0ul;
}

inline ulong winMix64(ulong x) {
    x ^= x >> 30u;
    x *= 0xbf58476d1ce4e5b9ul;
    x ^= x >> 27u;
    x *= 0x94d049bb133111ebul;
    x ^= x >> 31u;
    return x;
}

inline ulong winLoadScalarRaw(ulong addr, uint dtype, uint row) {
    device const uchar *p = (device const uchar *)addr;
    switch (dtype) {
        case 0u: return as_type<ulong>(long(((device const char *)p)[row]));
        case 1u: return as_type<ulong>(long(((device const short *)p)[row]));
        case 2u: return as_type<ulong>(long(((device const int *)p)[row]));
        case 3u: return ((device const ulong *)p)[row];
        case 4u: case 10u: return ulong(p[row]);
        case 5u: return ulong(((device const ushort *)p)[row]);
        case 6u: return ulong(((device const uint *)p)[row]);
        case 7u: return ((device const ulong *)p)[row];
        case 8u: return ulong(((device const uint *)p)[row]);
        case 9u: return ((device const ulong *)p)[row];
        default: return 0ul;
    }
}

inline ulong winToOrderKey64(uint dtype, ulong raw) {
    switch (dtype) {
        case 0u: case 1u: case 2u: case 3u: return raw ^ 0x8000000000000000ul;
        case 4u: case 5u: case 6u: case 7u: case 10u: return raw;
        case 8u: {
            uint u = uint(raw);
            uint mag = u & 0x7FFFFFFFu;
            if (mag == 0u) return 0x80000000ul;
            if (mag > 0x7F800000u) return 0xFFFFFFFFul;
            return ulong((u & 0x80000000u) ? (0x7FFFFFFFu - mag) : (0x80000000u + mag));
        }
        case 9u: {
            ulong mag = raw & 0x7FFFFFFFFFFFFFFFul;
            if (mag == 0ul) return 0x8000000000000000ul;
            if (mag > 0x7FF0000000000000ul) return 0xFFFFFFFFFFFFFFFFul;
            return (raw & 0x8000000000000000ul) ? (0x7FFFFFFFFFFFFFFFul - mag) : (0x8000000000000000ul + mag);
        }
        default: return raw;
    }
}

inline ulong winPartHash(ulong pKey, bool pNull) {
    return pNull ? 0x517cc1b727220a95ul : winMix64(pKey);
}

kernel void win_part_hist(device uint *blockHist [[buffer(0)]],
                          constant WinPartCfg &cfg [[buffer(1)]],
                          uint bid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sHist[256];
    atomic_store_explicit(&sHist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = cfg.numHistBlocks * 256u;
    for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
        bool pNull = !winBit(cfg.pValid, row);
        ulong pKey = pNull ? 0ul : winLoadScalarRaw(cfg.pData, cfg.pDtype, row);
        uint part = uint(winPartHash(pKey, pNull) >> 56u);
        atomic_fetch_add_explicit(&sHist[part], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    blockHist[ulong(bid) * 256u + tid] = atomic_load_explicit(&sHist[tid], memory_order_relaxed);
}

kernel void win_part_prefix(device const uint *blockHist [[buffer(0)]],
                            device uint *blockOff [[buffer(1)]],
                            device uint *partOff [[buffer(2)]],
                            constant WinPartCfg &cfg [[buffer(3)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sCnt[256];
    threadgroup uint sBase[256];
    const uint B = cfg.numHistBlocks;
    uint acc = 0u;
    for (uint b = 0u; b < B; ++b) {
        uint idx = b * 256u + tid;
        blockOff[idx] = acc;
        acc += blockHist[idx];
    }
    sCnt[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint run = 0u;
        for (uint p = 0u; p < 256u; ++p) {
            sBase[p] = run;
            partOff[p] = run;
            run += sCnt[p];
        }
        partOff[256u] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = sBase[tid];
    for (uint b = 0u; b < B; ++b) {
        blockOff[b * 256u + tid] += base;
    }
}

kernel void win_part_scatter(device const uint *blockOff [[buffer(0)]],
                             device WinPartTuple *tuples [[buffer(1)]],
                             constant WinPartCfg &cfg [[buffer(2)]],
                             uint bid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sOff[256];
    atomic_store_explicit(&sOff[tid], blockOff[ulong(bid) * 256u + tid], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = cfg.numHistBlocks * 256u;
    const bool desc = (cfg.orderFlags & 1u) != 0u;
    for (uint row = bid * 256u + tid; row < cfg.rows; row += stride) {
        bool pNull = !winBit(cfg.pValid, row);
        ulong pKey = pNull ? 0ul : winLoadScalarRaw(cfg.pData, cfg.pDtype, row);
        bool oNull = false;
        ulong oKey = 0ul;
        if (cfg.hasOrder) {
            oNull = !winBit(cfg.oValid, row);
            if (!oNull) {
                oKey = winToOrderKey64(cfg.oDtype, winLoadScalarRaw(cfg.oData, cfg.oDtype, row));
                if (desc) oKey = ~oKey;
            }
        }
        uint part = uint(winPartHash(pKey, pNull) >> 56u);
        uint dst = atomic_fetch_add_explicit(&sOff[part], 1u, memory_order_relaxed);
        WinPartTuple t;
        t.pKey = pKey;
        t.oKey = oKey;
        t.rowId = row;
        t.flags = (pNull ? 1u : 0u) | (oNull ? 2u : 0u);
        tuples[dst] = t;
    }
}

inline int winPartCmpOrder(WinPartTuple a, WinPartTuple b, bool nullsLast) {
    bool an = (a.flags & 2u) != 0u;
    bool bn = (b.flags & 2u) != 0u;
    if (an != bn) {
        if (nullsLast) return an ? 1 : -1;
        return an ? -1 : 1;
    }
    if (an) return 0;
    if (a.oKey != b.oKey) return (a.oKey < b.oKey) ? -1 : 1;
    return 0;
}

kernel void win_part_rank(device const uint *partOff [[buffer(0)]],
                          device const WinPartTuple *tuples [[buffer(1)]],
                          device atomic_uint *heads [[buffer(2)]],
                          device uint *links [[buffer(3)]],
                          device atomic_uint *nextPart [[buffer(4)]],
                          device atomic_uint *overflow [[buffer(5)]],
                          device ulong *outVals [[buffer(6)]],
                          constant WinPartCfg &cfg [[buffer(7)]],
                          uint bid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sPart;
    const uint htCap = cfg.htCap;
    const uint htMask = htCap - 1u;
    device atomic_uint *wHeads = heads + ulong(bid) * htCap;
    const bool nullsLast = (cfg.orderFlags & 2u) != 0u;

    while (true) {
        if (tid == 0u) {
            uint np = cfg.numParts;
            if (atomic_load_explicit(&overflow[0], memory_order_relaxed) == 0u) {
                while (true) {
                    uint cand = atomic_fetch_add_explicit(&nextPart[0], 1u, memory_order_relaxed);
                    if (cand >= cfg.numParts || partOff[cand + 1u] > partOff[cand]) { np = cand; break; }
                }
            }
            sPart = np;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint p = sPart;
        if (p >= cfg.numParts) break;

        uint pStart = partOff[p];
        uint pEnd = partOff[p + 1u];
        uint pCnt = pEnd - pStart;

        for (uint s = tid; s < htCap; s += 256u) {
            atomic_store_explicit(&wHeads[s], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);

        // Build per-bucket L2 hash chains by pKey
        for (uint loc = tid; loc < pCnt; loc += 256u) {
            WinPartTuple t = tuples[pStart + loc];
            uint bkt = uint(winPartHash(t.pKey, (t.flags & 1u) != 0u)) & htMask;
            uint prev = atomic_exchange_explicit(&wHeads[bkt], loc + 1u, memory_order_relaxed);
            links[pStart + loc] = prev;
        }
        threadgroup_barrier(mem_flags::mem_device);

        // Rank each row in its partition chain (completely in L2 cache!)
        for (uint loc = tid; loc < pCnt; loc += 256u) {
            WinPartTuple t = tuples[pStart + loc];
            uint pNull = t.flags & 1u;
            uint bkt = uint(winPartHash(t.pKey, pNull != 0u)) & htMask;
            uint cur = atomic_load_explicit(&wHeads[bkt], memory_order_relaxed);
            uint lessCnt = 0u;
            uint chainSteps = 0u;
            bool ovf = false;

            while (cur != 0u) {
                uint oLoc = cur - 1u;
                cur = links[pStart + oLoc];
                if (++chainSteps > 128u) { ovf = true; break; }
                WinPartTuple o = tuples[pStart + oLoc];
                if ((o.flags & 1u) != pNull) continue;
                if (!pNull && o.pKey != t.pKey) continue;
                int c = cfg.hasOrder ? winPartCmpOrder(o, t, nullsLast) : 0;
                if (cfg.winFunc == 0u) {
                    // ROW_NUMBER: strictly smaller order key, tie-break deterministically by rowId
                    if (c < 0 || (c == 0 && o.rowId < t.rowId)) ++lessCnt;
                } else {
                    // RANK: strictly smaller order key
                    if (c < 0) ++lessCnt;
                }
            }
            if (ovf) {
                atomic_store_explicit(&overflow[0], 1u, memory_order_relaxed);
                break;
            }
            outVals[t.rowId] = ulong(lessCnt + 1u);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}
